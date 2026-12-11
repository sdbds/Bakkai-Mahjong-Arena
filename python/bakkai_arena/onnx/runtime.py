"""Shared-weight multi-model ONNX Runtime serving with mmap initializers and LRU sessions.

Self-contained module (standard library + NumPy + ONNX Runtime only, zero relative imports).
"""

from __future__ import annotations

import json
import math
import threading
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import onnxruntime as ort

_LEGACY_ROW_INDEPENDENT_FORMATS = frozenset({"bakkai-v51-convrot8-league-v1"})

_ORT_DTYPE_MAP = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(bool)": np.bool_,
}


@dataclass(frozen=True)
class ModelSpec:
    id: str
    pid: int
    file: Path
    temperature: float
    shared_initializers: MappingProxyType
    row_independent: bool | None = None


@dataclass
class _Slot:
    ready: Future = field(default_factory=Future)
    users: int = 0


class SharedOnnxRuntime:
    """Thread-safe multi-model ONNX Runtime session pool with read-only mmap shared initializers.

    By default (`max_batch=None, fixed_batch=False`), inputs execute as a single whole batch
    without splitting or padding. Enabling micro-batch splitting (`max_batch is not None`) or
    fixed-shape padding (`fixed_batch=True`) is only permitted for models explicitly declared
    `row_independent=True` (or known legacy `bakkai-v51-convrot8-league-v1` bundles), unless
    `allow_batch_dependent_splitting=True` is passed explicitly.
    """

    def __init__(
        self,
        manifest: Path | str,
        *,
        max_sessions: int = 4,
        intra_threads: int = 1,
        max_batch: int | None = None,
        share_initializers: bool = True,
        fixed_batch: bool = False,
        allow_batch_dependent_splitting: bool = False,
        providers: tuple[str, ...] | list[str] = ("CPUExecutionProvider",),
    ) -> None:
        for limit in (max_sessions, intra_threads):
            if type(limit) is not int or limit < 1:
                raise ValueError("session and thread limits must be positive integers")
        if max_batch is not None and (type(max_batch) is not int or max_batch < 1):
            raise ValueError("max_batch must be None or a positive integer")
        if fixed_batch and max_batch is None:
            raise ValueError("fixed_batch=True requires a positive integer max_batch")

        path = Path(manifest)
        spec = json.loads(path.read_text(encoding="utf-8-sig"))
        root = path.resolve().parent
        bundle_format = spec.get("format")
        legacy_row_indep = bundle_format in _LEGACY_ROW_INDEPENDENT_FORMATS

        self.format = bundle_format
        self.inputs = tuple(spec["inputs"])
        self.outputs = tuple(spec["outputs"])
        self._max_sessions = max_sessions
        self._threads = intra_threads
        self._batch = max_batch
        self._fixed_batch = bool(fixed_batch)
        self._allow_batch_dep = bool(allow_batch_dependent_splitting)
        self._providers = list(providers)
        self._slots: OrderedDict[str, _Slot] = OrderedDict()
        self._condition = threading.Condition()
        self._reader_users = 0
        self._aux_users = 0

        self._reader: ort.InferenceSession | None = None
        self._reader_lock = threading.Lock()
        reader_cfg = spec.get("reader")
        self._reader_file = self._resolve_bundle_file(root, reader_cfg["file"]) if reader_cfg else None
        self._reader_row_independent = (
            reader_cfg.get("row_independent") if isinstance(reader_cfg, dict) else None
        )

        self._aux_files: dict[str, tuple[Path, bool | None]] = {}
        self._aux_sessions: dict[str, ort.InferenceSession] = {}
        self._aux_lock = threading.Lock()
        for aux_name, aux_cfg in (spec.get("aux") or {}).items():
            if isinstance(aux_cfg, dict) and aux_cfg.get("file"):
                self._aux_files[aux_name] = (
                    self._resolve_bundle_file(root, aux_cfg["file"]),
                    aux_cfg.get("row_independent"),
                )

        models: dict[str, ModelSpec] = {}
        pids: set[int] = set()
        for idx, row in enumerate(spec["models"]):
            pid = int(row.get("pid", idx))
            temp = float(row.get("temperature", 1.0))
            if "row_independent" in row:
                ri = row["row_independent"]
            else:
                ri = True if legacy_row_indep else None
            model = ModelSpec(
                id=row["id"],
                pid=pid,
                file=self._resolve_bundle_file(root, row["file"]),
                temperature=temp,
                shared_initializers=MappingProxyType(dict(row.get("shared_initializers", {}))),
                row_independent=ri,
            )
            if model.id in models or model.pid in pids:
                raise ValueError(f"duplicate model id or pid: {model.id}, {model.pid}")
            models[model.id] = model
            pids.add(model.pid)
        self.models = MappingProxyType(models)

        self._shared: dict[str, tuple[np.ndarray, ort.OrtValue]] = {}
        self._mapped: np.memmap | None = None
        shared_cfg = spec.get("shared_index")
        if share_initializers and shared_cfg and shared_cfg.get("tensors"):
            shared_file = self._resolve_bundle_file(root, shared_cfg["file"])
            if shared_file.stat().st_size == 0:
                raise ValueError(f"shared initializer file is empty: {shared_file}")
            self._mapped = np.memmap(shared_file, dtype="u1", mode="r")
            try:
                for key, info in shared_cfg["tensors"].items():
                    dtype, shape = np.dtype(info["dtype"]), tuple(info["shape"])
                    offset, length = info["offset"], info["length"]
                    if (
                        dtype.kind not in "biuf"
                        or not dtype.isnative
                        or any(type(n) is not int or n < 0 for n in shape)
                        or type(offset) is not int
                        or type(length) is not int
                        or offset < 0
                        or math.prod(shape) * dtype.itemsize != length
                        or offset + length > self._mapped.nbytes
                    ):
                        raise ValueError(f"invalid shared tensor span/type: {key}")
                    view = np.ndarray(shape, dtype, buffer=self._mapped, offset=offset)
                    self._shared[key] = (view, ort.OrtValue.ortvalue_from_numpy(view))
            except BaseException:
                self._shared.clear()
                self._close_memmap()
                raise
        self._bind_shared = bool(share_initializers and shared_cfg is not None and bool(self._shared))
        self._closed = False

    @staticmethod
    def _resolve_bundle_file(root: Path, rel: Any) -> Path:
        if not isinstance(rel, str) or not rel:
            raise ValueError(f"invalid manifest file path: {rel!r}")
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise ValueError(f"unsafe manifest file path escapes bundle root: {rel!r}")
        resolved_root = root.resolve()
        candidate = (resolved_root / rel_path).resolve()
        try:
            candidate.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(f"unsafe manifest file path escapes bundle root: {rel!r}") from exc
        return candidate

    def _close_memmap(self) -> None:
        mm = self._mapped
        self._mapped = None
        if mm is not None:
            raw_mm = getattr(mm, "_mmap", None)
            if raw_mm is not None:
                raw_mm.close()

    def close(self) -> None:
        """Release cached ONNX Runtime sessions and close the read-only `shared.bin` memmap."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            while (
                any(slot.users > 0 for slot in self._slots.values())
                or self._reader_users > 0
                or self._aux_users > 0
            ):
                self._condition.wait()
            self._slots.clear()
        with self._reader_lock:
            self._reader = None
        with self._aux_lock:
            self._aux_sessions.clear()
        self._shared.clear()
        self._close_memmap()

    def __enter__(self) -> "SharedOnnxRuntime":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _load(self, path: Path, bindings: MappingProxyType | None = None) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.intra_op_num_threads = self._threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if self._bind_shared and bindings:
            for name, key in bindings.items():
                options.add_initializer(name, self._shared[key][1])
        return ort.InferenceSession(str(path), options, providers=self._providers)

    @contextmanager
    def _lease(self, model_id: str):
        model = self.models[model_id]
        with self._condition:
            if self._closed:
                raise RuntimeError("SharedOnnxRuntime is closed")
            while model_id not in self._slots and len(self._slots) >= self._max_sessions:
                idle = next((key for key, slot in self._slots.items() if not slot.users), None)
                if idle is not None:
                    del self._slots[idle]
                else:
                    self._condition.wait()
                    if self._closed:
                        raise RuntimeError("SharedOnnxRuntime is closed")
            if self._closed:
                raise RuntimeError("SharedOnnxRuntime is closed")
            creator = model_id not in self._slots
            if creator:
                self._slots[model_id] = _Slot()
            slot = self._slots[model_id]
            slot.users += 1
            self._slots.move_to_end(model_id)
        try:
            if creator:
                try:
                    session = self._load(model.file, model.shared_initializers)
                    if (
                        {v.name for v in session.get_inputs()} != set(self.inputs)
                        or {v.name for v in session.get_outputs()} != set(self.outputs)
                    ):
                        raise ValueError(f"graph ABI disagrees with manifest: {model.id}")
                    slot.ready.set_result(session)
                except BaseException as error:
                    slot.ready.set_exception(error)
                    raise
            yield slot.ready.result()
        finally:
            with self._condition:
                slot.users -= 1
                if not slot.users:
                    if (
                        slot.ready.done()
                        and not slot.ready.cancelled()
                        and slot.ready.exception() is not None
                        and self._slots.get(model_id) is slot
                    ):
                        del self._slots[model_id]
                    self._condition.notify_all()

    def _assert_splitting_allowed(self, model: ModelSpec) -> None:
        if (self._batch is not None or self._fixed_batch) and not self._allow_batch_dep:
            if model.row_independent is not True:
                raise ValueError(
                    f"Model {model.id!r} has row_independent={model.row_independent!r} and cannot be "
                    "safely micro-batched or padded. Construct SharedOnnxRuntime with "
                    "max_batch=None, fixed_batch=False (or explicitly pass allow_batch_dependent_splitting=True)."
                )

    @staticmethod
    def _row_count(feeds: dict[str, np.ndarray], required_names: tuple[str, ...] | set[str] | None = None) -> int:
        keys = [k for k in feeds if required_names is None or k in required_names]
        if not keys:
            raise ValueError("at least one required input array is needed")
        sizes = {len(feeds[k]) for k in keys if isinstance(feeds[k], np.ndarray) and feeds[k].ndim}
        if (
            any(not isinstance(feeds[k], np.ndarray) or not feeds[k].ndim for k in keys)
            or len(sizes) != 1
            or 0 in sizes
        ):
            raise ValueError("all required inputs must be NumPy arrays with the same nonempty batch axis")
        return sizes.pop()

    @staticmethod
    def _check_inputs(session: ort.InferenceSession, feeds: dict[str, np.ndarray]) -> tuple[set[str], set[str]]:
        req_args = {x.name: x for x in session.get_inputs()}
        opt_args = {x.name: x for x in session.get_overridable_initializers()}
        feed_keys = set(feeds)
        missing = set(req_args) - feed_keys
        unknown = feed_keys - (set(req_args) | set(opt_args))
        if missing or unknown:
            raise ValueError(
                f"expected graph inputs: {list(req_args)} (optional overridable: {list(opt_args)})"
            )
        for name, val in feeds.items():
            if not isinstance(val, np.ndarray):
                raise TypeError(f"{name}: expected numpy.ndarray, got {type(val).__name__}")
            arg = req_args.get(name) or opt_args[name]
            dtype = _ORT_DTYPE_MAP.get(arg.type)
            if dtype is not None and val.dtype != dtype:
                raise TypeError(f"{name}: expected {np.dtype(dtype)}, got {val.dtype}")
        return set(req_args), set(opt_args) & feed_keys

    def _batches(
        self,
        session: ort.InferenceSession,
        names: tuple[str, ...] | list[str],
        feeds: dict[str, np.ndarray],
        indices: Any,
        n: int,
        result: dict[str, np.ndarray],
        *,
        fixed: bool,
        batch_limit: int | None,
        enforce_row_output: bool,
    ) -> None:
        req_names, opt_names = self._check_inputs(session, feeds)
        step = len(indices) if batch_limit is None else batch_limit
        for start in range(0, len(indices), step):
            rows = indices[start : start + step]
            contiguous = rows[-1] - rows[0] + 1 == len(rows)
            take = slice(rows[0], rows[-1] + 1) if contiguous else rows
            only = len(rows) == n and contiguous
            pad = (batch_limit - len(rows)) if (fixed and batch_limit is not None) else 0
            expected_in_rows = len(rows) + pad
            if pad:
                padded = [*rows, *([rows[-1]] * pad)]
                batch = {
                    name: (feeds[name][padded] if name in req_names else feeds[name])
                    for name in feeds
                }
            elif only:
                batch = feeds
            else:
                batch = {
                    name: (feeds[name][take] if name in req_names else feeds[name])
                    for name in feeds
                }
            outs = session.run(list(names), batch)
            for name, out in zip(names, outs):
                if enforce_row_output or pad or not only:
                    if out.ndim < 1 or out.shape[0] != expected_in_rows:
                        raise ValueError(
                            f"Output {name!r} returned shape {out.shape}, expected leading batch size {expected_in_rows}"
                        )
                if pad:
                    out = out[: len(rows)]
                if only:
                    result[name] = out.copy() if pad else out
                else:
                    if name not in result:
                        result[name] = np.empty((n, *out.shape[1:]), dtype=out.dtype)
                    else:
                        if out.shape[1:] != result[name].shape[1:] or out.dtype != result[name].dtype:
                            raise ValueError(
                                f"Output {name!r} shape/dtype mismatch across models in run_mixed: "
                                f"got ({out.shape[1:]}, {out.dtype}), expected ({result[name].shape[1:]}, {result[name].dtype})"
                            )
                    result[name][take] = out

    def run(self, model_id: str, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run one model's batched inputs."""
        model = self.models[model_id]
        self._assert_splitting_allowed(model)
        n = self._row_count(feeds, set(self.inputs))
        result: dict[str, np.ndarray] = {}
        with self._lease(model_id) as session:
            self._batches(
                session,
                self.outputs,
                feeds,
                range(n),
                n,
                result,
                fixed=self._fixed_batch,
                batch_limit=self._batch,
                enforce_row_output=True,
            )
        return result

    def run_mixed(self, model_ids: list[str] | tuple[str, ...], feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Gather rows by model ID, execute per-model batches, and scatter back to caller row order."""
        n = self._row_count(feeds, set(self.inputs))
        if isinstance(model_ids, (str, bytes)) or len(model_ids) != n:
            raise ValueError("pass one model id per input row")
        groups: dict[str, list[int]] = {}
        for i, key in enumerate(model_ids):
            if key not in self.models:
                raise KeyError(key)
            groups.setdefault(key, []).append(i)
        for key in groups:
            self._assert_splitting_allowed(self.models[key])
        result: dict[str, np.ndarray] = {}
        for key, rows in groups.items():
            with self._lease(key) as session:
                self._batches(
                    session,
                    self.outputs,
                    feeds,
                    rows,
                    n,
                    result,
                    fixed=self._fixed_batch,
                    batch_limit=self._batch,
                    enforce_row_output=True,
                )
                del session
        return result

    def _run_unpadded_session(
        self,
        session: ort.InferenceSession,
        feeds: dict[str, np.ndarray],
        row_independent: bool | None,
    ) -> dict[str, np.ndarray]:
        req_names, _ = self._check_inputs(session, feeds)
        out_names = [x.name for x in session.get_outputs()]
        # Never inherit policy max_batch unless this aux/reader model explicitly declares row_independent=True.
        batch_limit = self._batch if (row_independent is True and self._batch is not None) else None
        if batch_limit is None:
            outs = session.run(out_names, feeds)
            return dict(zip(out_names, outs))
        n = self._row_count(feeds, req_names)
        result: dict[str, np.ndarray] = {}
        self._batches(
            session,
            out_names,
            feeds,
            range(n),
            n,
            result,
            fixed=False,
            batch_limit=batch_limit,
            enforce_row_output=False,
        )
        return result

    def run_reader(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run the optional shared reader model without batch padding or implicit splitting."""
        with self._condition:
            if self._closed:
                raise RuntimeError("SharedOnnxRuntime is closed")
            self._reader_users += 1
        try:
            with self._reader_lock:
                if self._reader_file is None:
                    raise ValueError("manifest does not declare a reader")
                if self._reader is None:
                    self._reader = self._load(self._reader_file)
                session = self._reader
            return self._run_unpadded_session(session, feeds, self._reader_row_independent)
        finally:
            with self._condition:
                self._reader_users -= 1
                if self._closed:
                    self._condition.notify_all()

    def run_aux(self, name: str, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run a named auxiliary model declared under `manifest['aux']` without padding or implicit splitting."""
        with self._condition:
            if self._closed:
                raise RuntimeError("SharedOnnxRuntime is closed")
            self._aux_users += 1
        try:
            with self._aux_lock:
                if name not in self._aux_files:
                    raise KeyError(f"manifest does not declare aux model: {name!r}")
                path, row_indep = self._aux_files[name]
                if name not in self._aux_sessions:
                    self._aux_sessions[name] = self._load(path)
                session = self._aux_sessions[name]
            return self._run_unpadded_session(session, feeds, row_indep)
        finally:
            with self._condition:
                self._aux_users -= 1
                if self._closed:
                    self._condition.notify_all()
