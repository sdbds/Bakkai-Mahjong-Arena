"""Content-addressed lossless ONNX initializer partitioning across multiple models (NumPy + ONNX only)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import threading
import uuid
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, external_data_helper, numpy_helper

from .passes import detect_batch_dependence, strip_debug_metadata, uses_ort_extensions


def sha256_file(path: Path | str) -> str:
    """Return hex SHA-256 digest of a file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_record(path: Path | str) -> dict[str, Any]:
    """Return standard manifest file metadata `{file, size_bytes, sha256}`."""
    p = Path(path)
    return {"file": p.name, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}


def _inline_hash(model: onnx.ModelProto) -> str:
    for t in model.graph.initializer:
        if t.data_location == TensorProto.DEFAULT:
            t.ClearField("data_location")
    return hashlib.sha256(model.SerializeToString(deterministic=True)).hexdigest()


def _clear_typed_data_fields(t: onnx.TensorProto) -> None:
    for field in ("float_data", "int32_data", "int64_data", "double_data", "uint64_data", "string_data"):
        if len(getattr(t, field)) > 0:
            t.ClearField(field)


def _tensor_logical_payload(
    t: onnx.TensorProto,
    min_bytes: int,
) -> tuple[str, list[int], bytes, bool] | None:
    """Extract `(dtype_str, shape, raw_bytes, used_typed_field)` if eligible for externalization.

    Zero-byte initializers (e.g. shape `(1, 0)`) are ALWAYS kept inline regardless of `min_bytes`.
    """
    effective_min = max(1, int(min_bytes))
    dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(t.data_type))
    shape = list(t.dims)
    logical_nbytes = int(math.prod(shape)) * int(dtype.itemsize)
    if logical_nbytes < effective_min:
        return None
    if t.raw_data:
        return dtype.str, shape, t.raw_data, False
    # Fallback for legal non-raw_data encodings (e.g. float_data / int32_data).
    arr = np.ascontiguousarray(numpy_helper.to_array(t), dtype=dtype.newbyteorder("<"))
    return dtype.str, shape, arr.tobytes(), True


@dataclass
class _Chunk:
    offset: int
    length: int
    dtype: str
    shape: list[int]
    owner: str | None


def _validate_written_graph(graph_path: Path, model_proto: onnx.ModelProto) -> None:
    if uses_ort_extensions(model_proto):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        ort.InferenceSession(str(graph_path), sess_options=opts, providers=["CPUExecutionProvider"])
    else:
        onnx.checker.check_model(str(graph_path))


def write_split_graphs(
    models: Iterable[tuple[str, onnx.ModelProto]],
    directory: Path | str,
    *,
    min_bytes: int = 1024,
    consume_inputs: bool = True,
    validate: bool = True,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Partition embedded ONNX initializers across models into `shared.bin` and `<stem>.patch.bin`.

    Args:
        models: Iterable of `(filename_stem, embedded_ModelProto)` pairs.
        directory: Fresh output directory.
        min_bytes: Minimum logical byte size to externalize (default `1024`). Zero-byte
            initializers are always kept inline even when `min_bytes=0`.
        consume_inputs: When `True` (streaming default), clears `raw_data` in place to minimize
            peak RAM. When `False`, deep-copies one model at a time so caller graphs stay intact.
        validate: When `True`, runs `onnx.checker.check_model` on standard graphs or an ORT
            CPU `InferenceSession` load check on graphs using ORT extensions.
    """
    directory = Path(directory)
    chunks: dict[str, _Chunk] = {}
    bindings: dict[str, dict[str, str]] = {}
    digests: dict[str, str] = {}
    allowed = {TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.INT8, TensorProto.UINT8}
    with tempfile.TemporaryDirectory(prefix=".onnx-pack-", dir=directory.parent) as temp:
        work = Path(temp)
        with (work / "spool").open("w+b") as spool:
            for stem, incoming in models:
                if not re.fullmatch(r"[a-zA-Z0-9_-]+", stem) or stem in bindings:
                    raise ValueError(f"Invalid or duplicate model stem: {stem!r}")
                model = incoming if consume_inputs else copy.deepcopy(incoming)
                strip_debug_metadata(model)
                refs = bindings[stem] = {}
                pending_external: list[tuple[onnx.TensorProto, bytes, bool]] = []
                for t in model.graph.initializer:
                    if t.data_location == TensorProto.EXTERNAL:
                        raise ValueError(f"Expected an embedded initializer: {t.name}")
                    if t.data_type not in allowed:
                        continue
                    extracted = _tensor_logical_payload(t, min_bytes)
                    if extracted is None:
                        continue
                    dtype_str, shape, payload, used_typed = extracted
                    if used_typed:
                        # Normalize typed field to raw_data before computing canonical inline digest
                        # so external-data reload matches `_inline_hash` deterministically.
                        _clear_typed_data_fields(t)
                        t.raw_data = payload
                    h = hashlib.sha256(json.dumps([dtype_str, shape], separators=(",", ":")).encode("ascii"))
                    h.update(payload)
                    key = refs[t.name] = h.hexdigest()
                    if key not in chunks:
                        chunks[key] = _Chunk(spool.tell(), len(payload), dtype_str, shape, stem)
                        spool.write(payload)
                    elif chunks[key].owner != stem:
                        chunks[key].owner = None
                    pending_external.append((t, payload, used_typed))
                digests[stem] = _inline_hash(model)
                for t, _, _ in pending_external:
                    t.ClearField("raw_data")
                (work / f"{stem}.pb").write_bytes(model.SerializeToString())
            if not bindings:
                raise ValueError("The model roster cannot be empty")

            shared_path = directory / "shared.bin"
            locations: dict[str, tuple[str, int, int]] = {}
            shared_tensors: dict[str, dict[str, Any]] = {}
            entries: dict[str, dict[str, Any]] = {}
            with ExitStack() as files:
                writers: dict[str | None, Any] = {None: files.enter_context(shared_path.open("xb"))}
                for key, chunk in chunks.items():
                    owner = chunk.owner
                    if owner not in writers:
                        writers[owner] = files.enter_context((directory / f"{owner}.patch.bin").open("xb"))
                    writer = writers[owner]
                    offset = (writer.tell() + 4095) // 4096 * 4096
                    writer.seek(offset)
                    spool.seek(chunk.offset)
                    data = spool.read(chunk.length)
                    if len(data) != chunk.length:
                        raise OSError("Incomplete weight spool")
                    writer.write(data)
                    locations[key] = (Path(writer.name).name, offset, chunk.length)
                    if owner is None:
                        shared_tensors[key] = dict(
                            dtype=chunk.dtype, shape=chunk.shape, offset=offset, length=chunk.length
                        )

        for stem, refs in bindings.items():
            model = onnx.ModelProto.FromString((work / f"{stem}.pb").read_bytes())
            for t in model.graph.initializer:
                if t.name not in refs:
                    continue
                name, offset, length = locations[refs[t.name]]
                t.raw_data = b""
                external_data_helper.set_external_data(t, name, offset=offset, length=length)
                t.ClearField("raw_data")
            graph_path = directory / f"{stem}.onnx"
            with graph_path.open("xb") as stream:
                stream.write(model.SerializeToString(deterministic=True))
            if _inline_hash(onnx.load(graph_path)) != digests[stem]:
                raise ValueError(f"{stem}: split weights do not reconstruct the inline graph")
            if validate:
                _validate_written_graph(graph_path, model)
            patch_path = directory / f"{stem}.patch.bin"
            entries[stem] = {
                **file_record(graph_path),
                "inline_sha256": digests[stem],
                "patch": file_record(patch_path) if patch_path.exists() else None,
                "shared_initializers": {name: key for name, key in refs.items() if key in shared_tensors},
            }
        return {**file_record(shared_path), "tensors": shared_tensors}, entries


def pack_onnx_bundle(
    models: Mapping[str, onnx.ModelProto] | Sequence[tuple[str, onnx.ModelProto]],
    output_dir: Path | str,
    *,
    min_bytes: int = 1024,
    consume_inputs: bool = False,
    validate: bool = True,
    row_independent: bool | None = None,
    aux_models: Mapping[str, Path | str] | None = None,
    bundle_format: str = "bakkai-onnx-shared-bundle-v1",
    extra_manifest: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Pack multiple same-ABI ONNX models into a content-addressed shared-weight directory + `manifest.json`.

    - Defaults to `consume_inputs=False` so caller-owned in-memory `ModelProto` instances stay intact.
    - Records tri-state `row_independent` per model (`False` if `DynamicQuantizeLinear` is detected,
      `True` only when explicitly declared by caller and no known batch-dependent op is detected,
      otherwise `None` meaning unknown).
    - Records only required inputs (excluding initializers) in `manifest["inputs"]`.
    """
    dest = Path(output_dir).resolve()
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Output directory already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)

    items = list(models.items()) if isinstance(models, Mapping) else list(models)
    if not items:
        raise ValueError("models cannot be empty")

    req_inputs: list[str] | None = None
    outputs: list[str] | None = None
    input_dtypes: dict[str, str] = {}
    row_indep_by_id: dict[str, bool | None] = {}

    for model_id, proto in items:
        init_names = {i.name for i in proto.graph.initializer}
        cur_inputs = [v.name for v in proto.graph.input if v.name not in init_names]
        cur_outputs = [v.name for v in proto.graph.output]
        cur_dtypes = {
            v.name: TensorProto.DataType.Name(v.type.tensor_type.elem_type).lower()
            for v in proto.graph.input
            if v.name not in init_names
        }
        if req_inputs is None:
            req_inputs, outputs, input_dtypes = cur_inputs, cur_outputs, cur_dtypes
        elif cur_inputs != req_inputs or cur_outputs != outputs or cur_dtypes != input_dtypes:
            raise ValueError(f"Model {model_id!r} ABI differs from first model in bundle")

        detected = detect_batch_dependence(proto)
        if detected is False:
            if row_independent is True:
                raise ValueError(
                    f"Model {model_id!r} contains batch-dependent op DynamicQuantizeLinear "
                    "and cannot be declared row_independent=True"
                )
            row_indep_by_id[model_id] = False
        else:
            row_indep_by_id[model_id] = True if row_independent is True else (False if row_independent is False else None)

    with tempfile.TemporaryDirectory(prefix=".onnx-bundle-", dir=dest.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        shared_index, by_stem = write_split_graphs(
            items, stage, min_bytes=min_bytes, consume_inputs=consume_inputs, validate=validate
        )
        model_entries = []
        for idx, (model_id, _) in enumerate(items):
            rec: dict[str, Any] = {"id": model_id, "pid": idx, **by_stem[model_id]}
            ri = row_indep_by_id[model_id]
            if ri is not None:
                rec["row_independent"] = ri
            model_entries.append(rec)

        manifest: dict[str, Any] = {
            "format": bundle_format,
            "inputs": req_inputs,
            "outputs": outputs,
            "input_dtypes": input_dtypes,
            "shared_index": shared_index,
            "models": model_entries,
        }
        if aux_models:
            aux_records = {}
            reserved_names = {p.name for p in stage.iterdir()} | {"manifest.json"}
            for aux_name, aux_src in aux_models.items():
                src_p = Path(aux_src).resolve(strict=True)
                if src_p.name in reserved_names:
                    raise ValueError(
                        f"aux_models entry {aux_name!r} collides with existing bundle file {src_p.name!r}"
                    )
                reserved_names.add(src_p.name)
                dst_p = stage / src_p.name
                shutil.copyfile(src_p, dst_p)
                aux_records[aux_name] = file_record(dst_p)
            manifest["aux"] = aux_records
        if extra_manifest:
            extra = dict(extra_manifest)
            reserved_manifest_keys = set(manifest.keys()) | {"aux", "reader"}
            conflicts = sorted(reserved_manifest_keys.intersection(extra.keys()))
            if conflicts:
                raise ValueError(f"extra_manifest cannot override reserved manifest keys: {conflicts}")
            manifest.update(extra)

        manifest_path = stage / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if dest.exists():
            backup = dest.parent / f".{dest.name}.bak-{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex[:8]}"
            if backup.exists():
                shutil.rmtree(backup)
            dest.rename(backup)
            try:
                stage.rename(dest)
            except BaseException:
                if not dest.exists() and backup.exists():
                    backup.rename(dest)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            stage.rename(dest)
    return dest / "manifest.json"
