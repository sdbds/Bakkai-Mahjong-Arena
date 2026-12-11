"""Memory-capped Lance 2.2 storage reader & builder for `CompactV4` dataset caches.

Requires optional `cache` dependencies (`pyarrow>=15.0`, `pylance>=0.14`), loaded lazily
on first use so pure-CPU battle servers never need `pyarrow` or `pylance` installed.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil
import time
from typing import Any, BinaryIO, Iterable
import uuid

import numpy as np

from .codec import (
    CompactV4Codec,
    iter_dtb4_packets,
    pack_opp_hist_21,
    unpack_dtb4_packet_blobs,
)
from .schema import (
    CACHE_LABEL_TASKS,
    CODEC_V4_VERSION,
    COMPACT_LANCE_V4_SCHEMA,
    EVENT_ENCODING_V2,
    FU_CLASSES,
    HEADER_V4_BYTES,
    HEADER_V4_DTYPE,
    HEADER_V4_LEGACY_BYTES,
    HEADER_V4_LEGACY_DTYPE,
    METADATA_COLUMNS,
    ROW_ENCODINGS,
    STYLE_MODES,
    STYLE_PRIOR_BYTES,
    STYLE_PRIOR_DTYPE,
    VARIABLE_COLUMNS,
    WAIT_SHAPES,
    YAKU,
    compact_v4_layout,
    is_legacy_fu_50plus,
)


def _require_lance():
    try:
        import lance
        from lance.fragment import FragmentMetadata, write_fragments
        import pyarrow as pa

        return pa, lance, FragmentMetadata, write_fragments
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Reading or building Lance dataset caches requires `pyarrow` and `pylance`. "
            "Install them via `pip install bakkai-mahjong-arena[cache]`."
        ) from exc


def lance_v4_schema(row_encoding: str = "zstd"):
    pa, _, _, _ = _require_lance()
    if row_encoding not in ROW_ENCODINGS:
        raise ValueError(f"row_encoding must be one of {ROW_ENCODINGS}")
    if row_encoding == "fullzip":
        data_meta = {
            b"lance-encoding:structural-encoding": b"fullzip",
            b"lance-encoding:compression": b"none",
        }
    else:
        data_meta = {
            b"lance-encoding:structural-encoding": b"miniblock",
            b"lance-encoding:compression": b"zstd",
        }
    meta_enc = {
        b"lance-encoding:structural-encoding": b"miniblock",
        b"lance-encoding:compression": b"zstd",
    }
    return pa.schema(
        [
            pa.field("header", pa.binary(HEADER_V4_BYTES), nullable=False, metadata=data_meta),
            pa.field("var", pa.binary(), nullable=False, metadata=data_meta),
            pa.field("events", pa.binary(), nullable=False, metadata=data_meta),
            pa.field("style_prior", pa.binary(STYLE_PRIOR_BYTES), nullable=False, metadata=data_meta),
            pa.field("decision_id", pa.string(), nullable=False, metadata=meta_enc),
            pa.field("group", pa.string(), nullable=False, metadata=meta_enc),
            pa.field("cheap_eligible", pa.bool_(), nullable=False, metadata=meta_enc),
            pa.field("ron_eligible", pa.bool_(), nullable=False, metadata=meta_enc),
            pa.field("reader_eligible", pa.bool_(), nullable=False, metadata=meta_enc),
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


def headers_v4_to_arrow(headers: np.ndarray):
    pa, _, _, _ = _require_lance()
    return _fixed_size_binary_from_ndarray(pa, headers, HEADER_V4_BYTES, "headers_v4")


def arrow_to_headers_v4(chunked_array) -> np.ndarray:
    arr = chunked_array.chunk(0) if chunked_array.num_chunks == 1 else chunked_array.combine_chunks()
    buf = arr.buffers()[1]
    width = int(getattr(arr.type, "byte_width", HEADER_V4_BYTES))
    n = len(arr)
    if width == HEADER_V4_BYTES:
        return np.frombuffer(buf, dtype=HEADER_V4_DTYPE, count=n, offset=arr.offset * HEADER_V4_BYTES)
    if width == HEADER_V4_LEGACY_BYTES:
        legacy = np.frombuffer(buf, dtype=HEADER_V4_LEGACY_DTYPE, count=n, offset=arr.offset * HEADER_V4_LEGACY_BYTES)
        upgraded = np.zeros(n, dtype=HEADER_V4_DTYPE)
        if n > 0:
            upgraded.view(np.uint8).reshape(n, HEADER_V4_BYTES)[:, :HEADER_V4_LEGACY_BYTES] = (
                legacy.view(np.uint8).reshape(n, HEADER_V4_LEGACY_BYTES)
            )
            upgraded["completed_hands"] = np.uint8(255)
        return upgraded
    raise ValueError(f"unsupported CompactV4 header byte_width={width}")


def style_prior_v4_to_arrow(prior_packed: np.ndarray):
    pa, _, _, _ = _require_lance()
    return _fixed_size_binary_from_ndarray(pa, prior_packed, STYLE_PRIOR_BYTES, "style_prior_v4")


def arrow_to_style_prior_v4(chunked_array) -> np.ndarray:
    arr = chunked_array.chunk(0) if chunked_array.num_chunks == 1 else chunked_array.combine_chunks()
    buf = arr.buffers()[1]
    raw = np.frombuffer(buf, dtype=STYLE_PRIOR_DTYPE, count=len(arr), offset=arr.offset * STYLE_PRIOR_BYTES)
    return raw["opp_hist_packed"]


def coalesce_record_batches(batch_iter: Iterable[Any], target_rows: int = 16384):
    """Coalesce small RecordBatches before crossing PyArrow -> Lance C-Stream FFI.

    Eliminates native allocator fragmentation across thousands of small batches.
    """
    pa, _, _, _ = _require_lance()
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


class CompactLanceV4Storage:
    """Spawn-safe Lance 2.2 reader for `CompactV4` (`defense-compact-lance-v4`) datasets.

    Compatible with existing `compact-lance-v4` datasets on disk. Supports:
    - `as_torch=False` (pure-NumPy CPU decoding, zero PyTorch required!)
    - `as_torch=True` (zero-copy stride-0 PyTorch tensor views)
    - `raw_mode=True` (packed raw `DTB4` byte tensors for GPU `decode_compact_v4_cuda`)
    """

    header_bytes = HEADER_V4_BYTES
    header_dtype = HEADER_V4_DTYPE

    def __init__(
        self,
        root: str | Path,
        manifest: dict[str, Any] | None = None,
        *,
        compact: bool = True,
        style_mode: str = "live",
        as_torch: bool = False,
    ) -> None:
        self.root = Path(root)
        if manifest is None:
            manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != COMPACT_LANCE_V4_SCHEMA:
            raise ValueError(f"invalid CompactV4 Lance schema: {manifest.get('schema')!r}")
        if manifest.get("event_encoding") != EVENT_ENCODING_V2:
            raise ValueError(f"CompactV4 Lance requires {EVENT_ENCODING_V2}")
        if style_mode not in STYLE_MODES:
            raise ValueError(f"style_mode must be one of {STYLE_MODES}, got {style_mode!r}")

        self.manifest = manifest
        self.rows = int(manifest["rows"])
        self.layout = dict(manifest["tensor_layout"])
        base_layout = compact_v4_layout()
        for k_col in ("opp_hist", "completed_hands"):
            if k_col not in self.layout and k_col in base_layout:
                self.layout[k_col] = base_layout[k_col]
        self.version = manifest["lance_dataset_version"]
        self.compact = bool(compact)
        self.style_mode = style_mode
        self.as_torch = bool(as_torch)
        self.fu_legacy_50plus = is_legacy_fu_50plus(manifest)
        self.raw_mode = False
        self.codec = CompactV4Codec()
        self.dataset = None

    def __len__(self) -> int:
        return self.rows

    def open(self):
        if self.dataset is None:
            _, lance, _, _ = _require_lance()
            self.dataset = lance.dataset(self.root / "dataset.lance", version=self.version)
        return self.dataset

    def close(self) -> None:
        self.dataset = None

    def count_rows(self) -> int:
        return int(self.open().count_rows())

    @staticmethod
    def _arrow_binary_views(col) -> list[memoryview]:
        views: list[memoryview] = []
        for chunk in col.chunks:
            bufs = chunk.buffers()
            off_dtype = np.int64 if "large" in str(chunk.type) else np.int32
            item_sz = 8 if off_dtype is np.int64 else 4
            offsets = np.frombuffer(bufs[1], dtype=off_dtype, count=len(chunk) + 1, offset=chunk.offset * item_sz)
            mv = memoryview(bufs[2]).cast("B") if bufs[2] is not None else memoryview(b"")
            for k in range(len(chunk)):
                s, e = int(offsets[k]), int(offsets[k + 1])
                views.append(mv[s:e])
        return views

    def _apply_style_mode_to_headers(self, headers: np.ndarray, row_indices_list: list[int]) -> np.ndarray:
        if self.style_mode == "live":
            return headers
        hdr_copy = np.array(headers, dtype=HEADER_V4_DTYPE, copy=True)
        if self.style_mode == "zero":
            hdr_copy["opp_hist_packed"] = np.float16(0.0)
            return hdr_copy
        prior_tbl = self.open().take(row_indices_list, columns=["style_prior"])
        hdr_copy["opp_hist_packed"] = arrow_to_style_prior_v4(prior_tbl["style_prior"])
        return hdr_copy

    def _fetch_raw_blobs(self, indices):
        indices = np.asarray(indices)
        if (
            indices.ndim != 1
            or not len(indices)
            or indices.dtype.kind not in "iu"
            or (indices < 0).any()
            or (indices >= self.rows).any()
        ):
            raise IndexError("CompactV4 Lance batch indices outside dataset")
        lance_cols = ["header", "var", "events"]
        unique, inverse = np.unique(indices.astype(np.int64, copy=False), return_inverse=True)
        has_prior_col = "style_prior" in self.open().schema.names

        if len(unique) == len(indices) and np.array_equal(unique, indices):
            idx_list = indices.tolist()
            if self.style_mode == "prior" and has_prior_col:
                table = self.open().take(idx_list, columns=["header", "var", "events", "style_prior"])
                hdrs = np.array(arrow_to_headers_v4(table["header"]), dtype=HEADER_V4_DTYPE, copy=True)
                hdrs["opp_hist_packed"] = arrow_to_style_prior_v4(table["style_prior"])
            else:
                table = self.open().take(idx_list, columns=lance_cols)
                raw_hdrs = arrow_to_headers_v4(table["header"])
                if self.style_mode == "prior" and not has_prior_col:
                    hdrs = np.array(raw_hdrs, dtype=HEADER_V4_DTYPE, copy=True)
                    hdrs["opp_hist_packed"] = np.float16(0.0)
                else:
                    hdrs = self._apply_style_mode_to_headers(raw_hdrs, idx_list)
            return (
                hdrs,
                self._arrow_binary_views(table["var"]),
                self._arrow_binary_views(table["events"]),
                None,
                None,
            )

        u_list = unique.tolist()
        if self.style_mode == "prior" and has_prior_col:
            table = self.open().take(u_list, columns=["header", "var", "events", "style_prior"])
            hdrs = np.array(arrow_to_headers_v4(table["header"]), dtype=HEADER_V4_DTYPE, copy=True)
            hdrs["opp_hist_packed"] = arrow_to_style_prior_v4(table["style_prior"])
        else:
            table = self.open().take(u_list, columns=lance_cols)
            raw_hdrs = arrow_to_headers_v4(table["header"])
            if self.style_mode == "prior" and not has_prior_col:
                hdrs = np.array(raw_hdrs, dtype=HEADER_V4_DTYPE, copy=True)
                hdrs["opp_hist_packed"] = np.float16(0.0)
            else:
                hdrs = self._apply_style_mode_to_headers(raw_hdrs, u_list)
        return (
            hdrs,
            self._arrow_binary_views(table["var"]),
            self._arrow_binary_views(table["events"]),
            unique,
            inverse,
        )

    def raw_batch(self, indices, *, as_torch: bool | None = None) -> dict[str, Any]:
        """Fetch compact raw `header[214B] + var_bytes + ev_bytes` without CPU tensor decoding."""
        from .cuda_decoder import pack_raw_v4_blobs

        use_torch = self.as_torch if as_torch is None else bool(as_torch)
        max_fu = 4 if self.fu_legacy_50plus else (len(FU_CLASSES) - 1)
        headers, var_blobs, ev_blobs, unique, inverse = self._fetch_raw_blobs(indices)
        if unique is not None and not np.array_equal(unique, indices):
            inv_list = inverse.tolist()
            headers = headers[inverse]
            var_blobs = [var_blobs[j] for j in inv_list]
            ev_blobs = [ev_blobs[j] for j in inv_list]
        return pack_raw_v4_blobs(headers, var_blobs, ev_blobs, max_fu=max_fu, as_torch=use_torch)

    def batch(
        self,
        indices,
        *,
        columns: list[str] | tuple[str, ...] | None = None,
        as_torch: bool | None = None,
    ) -> dict[str, Any]:
        if self.raw_mode:
            return self.raw_batch(indices, as_torch=as_torch)
        use_torch = self.as_torch if as_torch is None else bool(as_torch)
        selected_cols = list(self.layout) if columns is None else list(columns)
        max_fu = 4 if self.fu_legacy_50plus else (len(FU_CLASSES) - 1)
        headers, var_blobs, ev_blobs, unique, inverse = self._fetch_raw_blobs(indices)
        if unique is not None:
            inv_list = inverse.tolist()
            headers = headers[inverse]
            var_blobs = [var_blobs[j] for j in inv_list]
            ev_blobs = [ev_blobs[j] for j in inv_list]
        return self.codec.decode(
            headers,
            var_blobs,
            ev_blobs,
            compact=self.compact,
            columns=selected_cols,
            max_fu=max_fu,
            as_torch=use_torch,
        )

    def column(self, name: str) -> np.ndarray:
        if name not in METADATA_COLUMNS:
            raise ValueError(f"unknown metadata column: {name}")
        return np.array(self.open().to_table(columns=[name])[name].to_numpy(zero_copy_only=False), copy=True)

    def mleague_mask(self) -> np.ndarray:
        """Return bool array `[rows]` of M-League rows decoded from header flags bit 5."""
        out = np.empty(self.rows, dtype=bool)
        offset = 0
        for batch in self.open().to_batches(columns=["header"], batch_size=262_144):
            arr = batch.column(0)
            n = len(arr)
            buf = arr.buffers()[1]
            width = int(getattr(arr.type, "byte_width", HEADER_V4_BYTES))
            dt = HEADER_V4_LEGACY_DTYPE if width == HEADER_V4_LEGACY_BYTES else HEADER_V4_DTYPE
            hdrs = np.frombuffer(buf, dtype=dt, count=n, offset=arr.offset * width)
            out[offset : offset + n] = ((hdrs["flags"] >> 5) & 1) != 0
            offset += n
        if offset != self.rows:
            raise ValueError("CompactV4 header scan row count mismatch")
        return out

    def __getstate__(self):
        return {**self.__dict__, "dataset": None}


def open_compact_lance_v4(
    root: str | Path,
    *,
    compact: bool = True,
    style_mode: str = "live",
    as_torch: bool = False,
) -> CompactLanceV4Storage:
    """Open an existing `defense-compact-lance-v4` cache directory."""
    return CompactLanceV4Storage(root, compact=compact, style_mode=style_mode, as_torch=as_torch)


def write_dtb4_stream_to_lance(
    dtb4_stream: BinaryIO | bytes,
    output: str | Path,
    *,
    row_encoding: str = "zstd",
    max_rows_per_file: int = 1_048_576,
    verify_roundtrip: bool = True,
    readback_samples: int = 16,
    domain: str = "standard",
) -> dict[str, Any]:
    """Stream `DTB4` packets directly into a verified Lance 2.2 `CompactV4` dataset directory.

    Uses bounded Lance memory settings (`data_cache_bytes=4 MiB`, `max_page_bytes=8 MiB`,
    `lance.Session(0, 0)`, and 16,384-row `RecordBatch` coalescing) and requires **zero** PyTorch.
    """
    pa, lance, FragmentMetadata, write_fragments = _require_lance()
    if row_encoding not in ROW_ENCODINGS:
        raise ValueError(f"row_encoding must be one of {ROW_ENCODINGS}")
    output_path = Path(output).resolve()
    if output_path.exists():
        raise FileExistsError(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging = output_path.parent / f".{output_path.name}-{uuid.uuid4().hex}"
    staging.mkdir()
    lance_dir = staging / "dataset.lance"
    lance_dir.mkdir()

    started = time.monotonic()
    schema = lance_v4_schema(row_encoding)
    codec = CompactV4Codec()
    layout = codec.layout

    identity: dict[str, Any] | None = None
    rows = 0
    seen_groups: set[str] = set()
    prev_group: str | None = None
    current_game_decisions: set[str] = set()
    coverage = {name: 0 for name in CACHE_LABEL_TASKS}
    sampled_rows: dict[int, tuple[bytes, bytes, bytes]] = {}
    max_fu_seen = len(FU_CLASSES) - 1

    try:

        def batches():
            nonlocal identity, rows, prev_group, max_fu_seen
            for pkt_idx, packet in enumerate(iter_dtb4_packets(dtb4_stream)):
                cur_id = {
                    "architecture": packet["architecture"],
                    "window": packet["window"],
                    "split": packet["split"],
                    "feature_schema": packet["feature_schema"],
                    "label_schema": packet["label_schema"],
                    "event_encoding": packet["event_encoding"],
                    "teacher_version": packet["teacher_version"],
                    "fu_classes": list(packet["reader_axes"]["fu"]),
                }
                if identity is None:
                    identity = cur_id
                    max_fu_seen = int(packet["max_fu"])
                elif cur_id != identity:
                    raise ValueError("mixed packet identity in DTB4 stream")

                n = int(packet["rows"])
                if n <= 0:
                    continue
                groups = packet["groups"]
                decisions = packet["decisions"]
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

                headers = packet["headers"]
                var_offs = packet["var_offs"]
                ev_offs = packet["ev_offs"]
                var_mv = memoryview(packet["var_data_raw"])
                ev_mv = memoryview(packet["ev_data_raw"])
                hdr_mv = memoryview(packet["headers_raw"])
                cov = packet["cov_counts"]

                if verify_roundtrip and (pkt_idx == 0 or pkt_idx % 64 == 0):
                    hdrs_u, var_u, ev_u = unpack_dtb4_packet_blobs(packet)
                    dec = codec.decode(hdrs_u, var_u, ev_u, compact=True, max_fu=max_fu_seen, as_torch=False)
                    if max_fu_seen == len(FU_CLASSES) - 1:
                        h2, v2, e2 = codec.encode(dec, verify_roundtrip=False)
                        if not np.array_equal(
                            np.ascontiguousarray(hdrs_u).view(np.uint8),
                            np.ascontiguousarray(h2).view(np.uint8),
                        ):
                            raise ValueError("DTB4 header roundtrip mismatch")
                        if v2 != var_u or e2 != ev_u:
                            raise ValueError("DTB4 var/events roundtrip mismatch")

                ron_elig = ((headers["flags"] >> 1) & 1) != 0
                wins = cov[:, 2].astype(np.int64)
                coverage["count"] += n * 102
                coverage["wait"] += n * 102
                coverage["tenpai"] += n * 3
                coverage["ron"] += int(ron_elig.sum()) * 3
                coverage["shanten"] += int(cov[:, 0].astype(np.int64).sum())
                coverage["base_win"] += n * 222
                coverage["yaku"] += int((wins * len(YAKU)).sum())
                coverage["shape"] += int((cov[:, 1].astype(np.int64) * len(WAIT_SHAPES)).sum())
                coverage["han"] += int(wins.sum())
                coverage["fu"] += int(cov[:, 3].astype(np.int64).sum())

                if readback_samples > 0 and len(sampled_rows) < readback_samples:
                    for local_i in (0, n - 1):
                        global_i = rows + local_i
                        if len(sampled_rows) < readback_samples and global_i not in sampled_rows:
                            sampled_rows[global_i] = (
                                bytes(hdr_mv[local_i * HEADER_V4_BYTES : (local_i + 1) * HEADER_V4_BYTES]),
                                bytes(var_mv[int(var_offs[local_i]) : int(var_offs[local_i + 1])]),
                                bytes(ev_mv[int(ev_offs[local_i]) : int(ev_offs[local_i + 1])]),
                            )

                inv_p = np.array(headers["inverse_probability"], dtype=np.float32, copy=True)
                rows += n

                hdr_arrow = pa.FixedSizeBinaryArray.from_buffers(
                    pa.binary(HEADER_V4_BYTES), n, [None, pa.py_buffer(packet["headers_raw"])]
                )
                var_arrow = pa.BinaryArray.from_buffers(
                    pa.binary(), n, [None, pa.py_buffer(packet["var_offs_raw"]), pa.py_buffer(packet["var_data_raw"])]
                )
                ev_arrow = pa.BinaryArray.from_buffers(
                    pa.binary(), n, [None, pa.py_buffer(packet["ev_offs_raw"]), pa.py_buffer(packet["ev_data_raw"])]
                )
                prior_arrow = pa.FixedSizeBinaryArray.from_buffers(
                    pa.binary(STYLE_PRIOR_BYTES), n, [None, pa.py_buffer(packet["prior_raw"])]
                )
                ones_bool = np.ones(n, dtype=bool)
                yield pa.RecordBatch.from_arrays(
                    [
                        hdr_arrow,
                        var_arrow,
                        ev_arrow,
                        prior_arrow,
                        pa.array(decisions, type=pa.string()),
                        pa.array(groups, type=pa.string()),
                        pa.array(ones_bool, type=pa.bool_()),
                        pa.array(ron_elig, type=pa.bool_()),
                        pa.array(ones_bool, type=pa.bool_()),
                        pa.array(inv_p, type=pa.float32()),
                    ],
                    schema=schema,
                )

        reader = pa.RecordBatchReader.from_batches(schema, coalesce_record_batches(batches()))
        try:
            fragments = write_fragments(
                reader,
                lance_dir,
                schema=schema,
                data_storage_version="2.2",
                max_rows_per_file=max_rows_per_file,
                max_bytes_per_file=4 << 30,
                data_cache_bytes=4 << 20,
                max_page_bytes=8 << 20,
                session=lance.Session(index_cache_size_bytes=0, metadata_cache_size_bytes=0),
            )
        finally:
            reader.close()
            del reader
            gc.collect()

        if rows <= 0 or identity is None:
            raise ValueError("DTB4 stream produced zero rows")

        ordered_fragments = [FragmentMetadata.from_json(json.dumps(f.to_json())) for f in fragments]
        written = lance.LanceDataset.commit(
            lance_dir,
            lance.LanceOperation.Overwrite(schema, ordered_fragments),
            read_version=0,
        )
        lance_version = written.version
        written_rows = int(written.count_rows())
        del written
        gc.collect()
        if written_rows != rows:
            raise ValueError(f"committed Lance row count mismatch: {written_rows} != {rows}")

        files = [
            {"path": p.relative_to(staging).as_posix(), "bytes": p.stat().st_size}
            for p in sorted(lance_dir.rglob("*"))
            if p.is_file()
        ]
        manifest = dict(
            schema=COMPACT_LANCE_V4_SCHEMA,
            codec_version=CODEC_V4_VERSION,
            row_encoding=row_encoding,
            lance_storage_version="2.2",
            lance_version=lance.__version__,
            lance_dataset_version=lance_version,
            cache_id=uuid.uuid4().hex,
            storage_id=uuid.uuid4().hex,
            rows=rows,
            groups=sorted(seen_groups),
            columns=list(layout),
            tensor_layout=layout,
            feature_dtype="float16",
            label_coverage=coverage,
            metadata_columns=list(METADATA_COLUMNS),
            verification_mode="dtb4-roundtrip-verified" if verify_roundtrip else "domain-checked",
            domains={domain: {"rows": rows, "games": len(seen_groups), "ranges": [[0, rows]]}},
            files=files,
            input_projection="v6_factored",
            **identity,
        )
        (staging / "manifest.json").write_text(
            json.dumps(manifest, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
        )

        verified_samples = 0
        if sampled_rows:
            ordered_idx = sorted(sampled_rows)
            hdr_arr = np.frombuffer(
                b"".join(sampled_rows[i][0] for i in ordered_idx),
                dtype=HEADER_V4_DTYPE,
                count=len(ordered_idx),
            )
            expected = codec.decode(
                hdr_arr,
                [sampled_rows[i][1] for i in ordered_idx],
                [sampled_rows[i][2] for i in ordered_idx],
                compact=True,
                max_fu=max_fu_seen,
                as_torch=False,
            )
            store = CompactLanceV4Storage(staging, manifest, compact=True, as_torch=False)
            try:
                actual = store.batch(ordered_idx)
                for pos in range(len(ordered_idx)):
                    for col in layout:
                        got = np.ascontiguousarray(actual[col][pos])
                        exp = np.ascontiguousarray(expected[col][pos])
                        if col in VARIABLE_COLUMNS:
                            w = min(got.shape[0], exp.shape[0])
                            got, exp = got[:w], exp[:w]
                        if not np.array_equal(got.view(np.uint8), exp.view(np.uint8)):
                            raise ValueError(f"post-commit bitwise readback mismatch at row {ordered_idx[pos]} col {col}")
                    verified_samples += 1
            finally:
                store.close()

        staging.rename(output_path)
        return dict(
            output=str(output_path),
            rows=rows,
            games=len(seen_groups),
            bytes_per_row=round(sum(f["bytes"] for f in files) / rows, 2),
            readback_rows_verified=verified_samples,
            elapsed_seconds=round(time.monotonic() - started, 2),
        )
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
