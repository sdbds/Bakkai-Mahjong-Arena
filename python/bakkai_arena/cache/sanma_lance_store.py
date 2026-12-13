"""Memory-capped Lance 2.2 storage reader & builder for `CompactV5-Sanma` (`DTB5`) caches."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import threading
from typing import Any, BinaryIO, Iterable
import uuid

import numpy as np

from .sanma_codec import CompactV5SanmaCodec, iter_dtb5_packets
from .sanma_schema import (
    COMPACT_LANCE_V5_SANMA_SCHEMA,
    DEFAULT_WINDOW_SANMA,
    HEADER_V5_SANMA_BYTES,
    HEADER_V5_SANMA_DTYPE,
    ROW_ENCODINGS,
    STYLE_MODES,
    STYLE_PRIOR_SANMA_BYTES,
    STYLE_PRIOR_SANMA_DTYPE,
)


def _require_lance():
    try:
        import lance
        from lance.fragment import FragmentMetadata, write_fragments
        import pyarrow as pa

        return pa, lance, FragmentMetadata, write_fragments
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Reading or building CompactV5-Sanma Lance caches requires `pyarrow` and `pylance`."
        ) from exc


def lance_v5_sanma_schema(row_encoding: str = "zstd"):
    pa, _, _, _ = _require_lance()
    if row_encoding not in ROW_ENCODINGS:
        raise ValueError(f"row_encoding must be one of {ROW_ENCODINGS}")
    data_meta = (
        {
            b"lance-encoding:structural-encoding": b"fullzip",
            b"lance-encoding:compression": b"none",
        }
        if row_encoding == "fullzip"
        else {
            b"lance-encoding:structural-encoding": b"miniblock",
            b"lance-encoding:compression": b"zstd",
        }
    )
    meta_enc = {
        b"lance-encoding:structural-encoding": b"miniblock",
        b"lance-encoding:compression": b"zstd",
    }
    return pa.schema(
        [
            pa.field("header", pa.binary(HEADER_V5_SANMA_BYTES), nullable=False, metadata=data_meta),
            pa.field("var", pa.binary(), nullable=False, metadata=data_meta),
            pa.field("events", pa.binary(), nullable=False, metadata=data_meta),
            pa.field("style_prior", pa.binary(STYLE_PRIOR_SANMA_BYTES), nullable=False, metadata=data_meta),
            pa.field("decision_id", pa.string(), nullable=False, metadata=meta_enc),
            pa.field("group", pa.string(), nullable=False, metadata=meta_enc),
            pa.field("cheap_eligible", pa.bool_(), nullable=False, metadata=meta_enc),
            pa.field("ron_eligible", pa.bool_(), nullable=False, metadata=meta_enc),
            pa.field("inverse_probability", pa.float32(), nullable=False, metadata=meta_enc),
        ]
    )


def _fixed_size_binary_from_ndarray(pa, arr: np.ndarray, expected_width: int, label: str):
    arr_np = arr if isinstance(arr, np.ndarray) else np.asarray(arr)
    if arr_np.ndim == 0:
        raise ValueError(f"{label} must be at least 1-D, got shape {arr_np.shape}")
    if arr_np.dtype.hasobject:
        raise ValueError(f"{label} must not use object dtype")
    n_rows = int(arr_np.shape[0])
    row_bytes = arr_np.dtype.itemsize if arr_np.ndim == 1 else int(np.prod(arr_np.shape[1:])) * arr_np.dtype.itemsize
    if row_bytes != expected_width:
        raise ValueError(f"{label} row width must be {expected_width} bytes, got {row_bytes}")
    raw = np.ascontiguousarray(arr_np).ravel().view(np.uint8)
    expected_nbytes = n_rows * expected_width
    if raw.nbytes != expected_nbytes:
        raise ValueError(f"{label} contiguous byte size mismatch: expected {expected_nbytes}, got {raw.nbytes}")
    buf = pa.py_buffer(raw)
    return pa.FixedSizeBinaryArray.from_buffers(pa.binary(expected_width), n_rows, [None, buf])


def arrow_to_headers_v5_sanma(chunked_array) -> np.ndarray:
    """Zero-copy Arrow FixedSizeBinaryArray -> `HEADER_V5_SANMA_DTYPE` NumPy view."""
    if hasattr(chunked_array, "num_chunks"):
        arr = chunked_array.chunk(0) if chunked_array.num_chunks == 1 else chunked_array.combine_chunks()
    else:
        arr = chunked_array
    width = int(getattr(arr.type, "byte_width", HEADER_V5_SANMA_BYTES))
    if width != HEADER_V5_SANMA_BYTES:
        raise ValueError(f"unsupported CompactV5-Sanma header byte_width={width}")
    buf = arr.buffers()[1]
    n = len(arr)
    if n == 0:
        return np.empty((0,), dtype=HEADER_V5_SANMA_DTYPE)
    return np.frombuffer(buf, dtype=HEADER_V5_SANMA_DTYPE, count=n, offset=arr.offset * HEADER_V5_SANMA_BYTES)


def arrow_to_style_prior_v5_sanma(chunked_array) -> np.ndarray:
    """Zero-copy Arrow FixedSizeBinaryArray -> `STYLE_PRIOR_SANMA_DTYPE` NumPy view."""
    if hasattr(chunked_array, "num_chunks"):
        arr = chunked_array.chunk(0) if chunked_array.num_chunks == 1 else chunked_array.combine_chunks()
    else:
        arr = chunked_array
    width = int(getattr(arr.type, "byte_width", STYLE_PRIOR_SANMA_BYTES))
    if width != STYLE_PRIOR_SANMA_BYTES:
        raise ValueError(f"unsupported CompactV5-Sanma style_prior byte_width={width}")
    buf = arr.buffers()[1]
    n = len(arr)
    if n == 0:
        return np.empty((0,), dtype=STYLE_PRIOR_SANMA_DTYPE)
    return np.frombuffer(buf, dtype=STYLE_PRIOR_SANMA_DTYPE, count=n, offset=arr.offset * STYLE_PRIOR_SANMA_BYTES)


def _arrow_binary_views(col) -> list[memoryview]:
    chunks = col.chunks if hasattr(col, "chunks") else [col]
    views: list[memoryview] = []
    for chunk in chunks:
        bufs = chunk.buffers()
        off_dtype = np.int64 if "large" in str(chunk.type) else np.int32
        item_sz = 8 if off_dtype is np.int64 else 4
        offsets = np.frombuffer(bufs[1], dtype=off_dtype, count=len(chunk) + 1, offset=chunk.offset * item_sz)
        mv = memoryview(bufs[2]).cast("B") if bufs[2] is not None else memoryview(b"")
        for k in range(len(chunk)):
            s, e = int(offsets[k]), int(offsets[k + 1])
            views.append(mv[s:e])
    return views


def _coalesce_record_batches(pa, batch_iter: Iterable[Any], target_rows: int):
    pending = []
    pending_rows = 0
    for batch in batch_iter:
        pending.append(batch)
        pending_rows += batch.num_rows
        if pending_rows >= target_rows:
            yield pending[0] if len(pending) == 1 else pa.concat_batches(pending)
            pending.clear()
            pending_rows = 0
    if pending:
        yield pending[0] if len(pending) == 1 else pa.concat_batches(pending)
        pending.clear()


def _binary_array_from_offsets(pa, n: int, offs_u32: np.ndarray, data_bytes: bytes, label: str):
    if int(offs_u32[-1]) > 0x7FFF_FFFF:
        raise ValueError(f"{label} payload exceeds 32-bit Arrow BinaryArray limit ({int(offs_u32[-1])} bytes)")
    offs_i32 = np.ascontiguousarray(offs_u32, dtype="<i4")
    return pa.BinaryArray.from_buffers(
        pa.binary(),
        n,
        [None, pa.py_buffer(offs_i32), pa.py_buffer(data_bytes)],
    )


def write_dtb5_stream_to_lance(
    stream_or_bytes: bytes | bytearray | memoryview | BinaryIO,
    output_dir: str | Path,
    *,
    row_encoding: str = "zstd",
    rows_per_batch: int = 8192,
    max_rows_per_file: int = 1_048_576,
    max_bytes_per_file: int = 4 << 30,
) -> dict[str, Any]:
    """Stream `DTB5` packets directly into a bounded Lance 2.2 dataset directory + manifest.json."""
    if rows_per_batch < 1:
        raise ValueError(f"rows_per_batch must be >= 1, got {rows_per_batch}")
    if max_rows_per_file < 1:
        raise ValueError(f"max_rows_per_file must be >= 1, got {max_rows_per_file}")
    if max_bytes_per_file < 1:
        raise ValueError(f"max_bytes_per_file must be >= 1, got {max_bytes_per_file}")
    pa, lance, FragmentMetadata, write_fragments = _require_lance()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ds_path = out_path / "data.lance"
    manifest_path = out_path / "manifest.json"
    suffix = f"{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex[:8]}"
    tmp_ds = out_path / f".data.lance.tmp-{suffix}"
    bak_ds = out_path / f".data.lance.bak-{suffix}"
    tmp_manifest = out_path / f".manifest.json.tmp-{suffix}"
    schema = lance_v5_sanma_schema(row_encoding=row_encoding)

    total_rows = 0
    last_meta: dict[str, Any] = {}
    legacy_teacher = "native-reader-sanma-v1.0"
    seen_groups: set[str] = set()
    prev_group: str | None = None
    current_game_decisions: set[str] = set()
    consistency_keys = ("split", "window", "feature_schema", "label_schema", "mode", "packet_schema")

    def batches():
        nonlocal last_meta, total_rows, prev_group
        for pkt in iter_dtb5_packets(stream_or_bytes):
            meta = pkt["meta"]
            version = meta.get("teacher_version", legacy_teacher)
            previous = last_meta.get("teacher_version", legacy_teacher)
            if last_meta:
                if previous != version:
                    raise ValueError(
                        f"mixed DTB5 teacher_version: {previous!r} and {version!r}; "
                        "re-export or store the versions separately"
                    )
                for key in consistency_keys:
                    if last_meta.get(key) != meta.get(key):
                        raise ValueError(
                            f"mixed DTB5 {key}: {last_meta.get(key)!r} and {meta.get(key)!r}; "
                            "cannot merge incompatible Sanma DTB5 packets"
                        )
            last_meta = meta
            headers = pkt["headers"]
            n = len(headers)
            if n <= 0:
                continue
            groups = [str(g) for g in meta["groups"]]
            decisions = [str(d) for d in meta["decision_ids"]]
            for g, d in zip(groups, decisions, strict=True):
                if not d.startswith(g + ":"):
                    raise ValueError(f"decision ID missing gameplay group prefix: {d}")
                if g != prev_group:
                    if g in seen_groups:
                        raise ValueError(f"non-contiguous or duplicate gameplay group: {g}")
                    seen_groups.add(g)
                    prev_group = g
                    current_game_decisions.clear()
                if d in current_game_decisions:
                    raise ValueError(f"duplicate decision ID within game: {d}")
                current_game_decisions.add(d)

            total_rows += n
            hdr_arrow = _fixed_size_binary_from_ndarray(pa, headers, HEADER_V5_SANMA_BYTES, "header")
            var_arrow = _binary_array_from_offsets(pa, n, pkt["var_offs"], pkt["var_data"], "var")
            ev_arrow = _binary_array_from_offsets(pa, n, pkt["ev_offs"], pkt["ev_data"], "events")
            sp_arrow = _fixed_size_binary_from_ndarray(pa, pkt["style_prior"], STYLE_PRIOR_SANMA_BYTES, "style_prior")
            inv_p = np.array(headers["inverse_probability"], dtype=np.float32, copy=True)
            yield pa.RecordBatch.from_arrays(
                [
                    hdr_arrow,
                    var_arrow,
                    ev_arrow,
                    sp_arrow,
                    pa.array(decisions, type=pa.string()),
                    pa.array(groups, type=pa.string()),
                    pa.array([bool(x) for x in meta["cheap_eligible"]], type=pa.bool_()),
                    pa.array([bool(x) for x in meta["ron_eligible"]], type=pa.bool_()),
                    pa.array(inv_p, type=pa.float32()),
                ],
                schema=schema,
            )
        if not total_rows:
            raise ValueError("DTB5 stream produced zero rows")

    # Stage dataset and manifest in sibling temp paths before swapping into place.
    moved_old = False
    try:
        tmp_ds.mkdir()
        reader = pa.RecordBatchReader.from_batches(schema, _coalesce_record_batches(pa, batches(), rows_per_batch))
        try:
            fragments = write_fragments(
                reader,
                tmp_ds,
                schema=schema,
                data_storage_version="2.2",
                max_rows_per_file=int(max_rows_per_file),
                max_bytes_per_file=int(max_bytes_per_file),
                data_cache_bytes=4 << 20,
                max_page_bytes=8 << 20,
                session=lance.Session(index_cache_size_bytes=0, metadata_cache_size_bytes=0),
            )
        finally:
            reader.close()
            del reader
            gc.collect()

        if not total_rows:
            raise ValueError("DTB5 stream produced zero rows")

        ordered_fragments = [FragmentMetadata.from_json(json.dumps(f.to_json())) for f in fragments]
        written = lance.LanceDataset.commit(
            tmp_ds,
            lance.LanceOperation.Overwrite(schema, ordered_fragments),
            read_version=0,
        )
        ds_version = int(written.version)
        written_rows = int(written.count_rows())
        del written
        gc.collect()
        if written_rows != total_rows:
            raise ValueError(f"committed Lance row count mismatch: {written_rows} != {total_rows}")

        manifest = {
            "schema": COMPACT_LANCE_V5_SANMA_SCHEMA,
            "mode": "sanma",
            "rows": total_rows,
            "groups": sorted(seen_groups),
            "split": last_meta.get("split", "train"),
            "window": last_meta.get("window", DEFAULT_WINDOW_SANMA),
            "feature_schema": last_meta.get("feature_schema", "defense-sanma-v6"),
            "label_schema": last_meta.get("label_schema", "defense-reader-sanma-label-v1"),
            "packet_schema": last_meta.get("packet_schema"),
            "teacher_version": last_meta.get("teacher_version", legacy_teacher),
            "dataset_version": ds_version,
            "row_encoding": row_encoding,
        }
        payload = json.dumps(manifest, indent=2).encode("utf-8")
        with open(tmp_manifest, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        if ds_path.exists():
            os.replace(ds_path, bak_ds) if not ds_path.is_dir() else ds_path.rename(bak_ds)
            moved_old = True
        tmp_ds.rename(ds_path)
        os.replace(tmp_manifest, manifest_path)
    except BaseException:
        if moved_old and bak_ds.exists():
            if ds_path.exists():
                shutil.rmtree(ds_path, ignore_errors=True)
            try:
                bak_ds.rename(ds_path)
            except OSError:
                pass
        if tmp_ds.exists():
            shutil.rmtree(tmp_ds, ignore_errors=True)
        if tmp_manifest.exists():
            try:
                tmp_manifest.unlink()
            except OSError:
                pass
        raise
    else:
        if bak_ds.exists():
            shutil.rmtree(bak_ds, ignore_errors=True)
    return manifest


class CompactLanceV5SanmaStorage:
    """Random-access reader over a `CompactV5-Sanma` Lance 2.2 directory."""

    def __init__(self, path: str | Path, *, style_mode: str = "live") -> None:
        if style_mode not in STYLE_MODES:
            raise ValueError(f"style_mode must be in {STYLE_MODES}")
        self.root = Path(path)
        self.style_mode = style_mode
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("schema") != COMPACT_LANCE_V5_SANMA_SCHEMA:
            raise ValueError(
                f"invalid CompactV5-Sanma Lance manifest schema: "
                f"{manifest.get('schema') if isinstance(manifest, dict) else type(manifest).__name__!r}"
            )
        ds_ver = manifest.get("dataset_version")
        if ds_ver is not None and (not isinstance(ds_ver, int) or isinstance(ds_ver, bool) or ds_ver < 1):
            raise ValueError(f"invalid CompactV5-Sanma dataset_version: {ds_ver!r}")
        self.manifest = manifest
        self.rows: int | None = int(manifest["rows"]) if "rows" in manifest else None
        self.version: int | None = ds_ver
        self.window = int(manifest.get("window", DEFAULT_WINDOW_SANMA))
        self.dataset = self._open_dataset()
        self.codec = CompactV5SanmaCodec()

    def _open_dataset(self):
        _, lance, _, _ = _require_lance()
        ds_str = str(self.root / "data.lance")
        return lance.dataset(ds_str, version=self.version) if self.version is not None else lance.dataset(ds_str)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["dataset"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.dataset = self._open_dataset()

    def close(self) -> None:
        self.dataset = None

    def _require_dataset(self):
        if self.dataset is None:
            self.dataset = self._open_dataset()
        return self.dataset

    def __len__(self) -> int:
        return int(self._require_dataset().count_rows())

    def raw_batch(self, indices: list[int] | np.ndarray) -> tuple[np.ndarray, list[bytes], list[bytes], np.ndarray]:
        idx_arr = np.asarray(indices)
        n_rows_total = self.rows if self.rows is not None else len(self)
        if (
            idx_arr.ndim != 1
            or len(idx_arr) == 0
            or idx_arr.dtype.kind not in "iu"
            or bool((idx_arr < 0).any())
            or bool((idx_arr >= n_rows_total).any())
        ):
            raise IndexError("CompactV5-Sanma Lance batch indices outside dataset")

        idx_i64 = idx_arr.astype(np.int64, copy=False)
        unique, inverse = np.unique(idx_i64, return_inverse=True)
        need_gather = not (len(unique) == len(idx_i64) and np.array_equal(unique, idx_i64))
        take_list = unique.tolist() if need_gather else idx_i64.tolist()

        tbl = self._require_dataset().take(take_list, columns=["header", "var", "events", "style_prior"])
        hdr_view = arrow_to_headers_v5_sanma(tbl["header"])
        sp_view = arrow_to_style_prior_v5_sanma(tbl["style_prior"])
        var_views = _arrow_binary_views(tbl["var"])
        ev_views = _arrow_binary_views(tbl["events"])

        if need_gather:
            inv_list = inverse.tolist()
            headers = np.array(hdr_view[inverse], dtype=HEADER_V5_SANMA_DTYPE, copy=True)
            style_prior = np.array(sp_view[inverse], dtype=STYLE_PRIOR_SANMA_DTYPE, copy=True)
            var_blobs = [bytes(var_views[j]) for j in inv_list]
            ev_blobs = [bytes(ev_views[j]) for j in inv_list]
        else:
            headers = np.array(hdr_view, dtype=HEADER_V5_SANMA_DTYPE, copy=True)
            style_prior = np.array(sp_view, dtype=STYLE_PRIOR_SANMA_DTYPE, copy=True)
            var_blobs = [bytes(v) for v in var_views]
            ev_blobs = [bytes(v) for v in ev_views]
        return headers, var_blobs, ev_blobs, style_prior

    def decode_batch(self, indices: list[int] | np.ndarray, *, as_torch: bool = True) -> dict[str, Any]:
        headers, var_blobs, ev_blobs, style_prior = self.raw_batch(indices)
        return self.codec.decode(
            headers,
            var_blobs,
            ev_blobs,
            style_prior=style_prior,
            style_mode=self.style_mode,
            window=self.window,
            as_torch=as_torch,
        )
