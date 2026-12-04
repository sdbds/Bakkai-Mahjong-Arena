"""Memory-capped Lance 2.2 storage reader & builder for `CompactV5-Sanma` (`DTB5`) caches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from .sanma_codec import CompactV5SanmaCodec, iter_dtb5_packets, unpack_dtb5_packet_blobs
from .sanma_schema import (
    COMPACT_LANCE_V5_SANMA_SCHEMA,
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
        import pyarrow as pa

        return pa, lance
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Reading or building CompactV5-Sanma Lance caches requires `pyarrow` and `pylance`."
        ) from exc


def lance_v5_sanma_schema(row_encoding: str = "zstd"):
    pa, _ = _require_lance()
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


def write_dtb5_stream_to_lance(
    stream_or_bytes: bytes | bytearray | memoryview | BinaryIO,
    output_dir: str | Path,
    *,
    row_encoding: str = "zstd",
    rows_per_batch: int = 8192,
) -> dict[str, Any]:
    """Stream `DTB5` packets directly into a Lance 2.2 dataset directory + manifest.json."""
    pa, lance = _require_lance()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ds_path = out_path / "data.lance"
    schema = lance_v5_sanma_schema(row_encoding=row_encoding)

    buf_h: list[bytes] = []
    buf_v: list[bytes] = []
    buf_e: list[bytes] = []
    buf_sp: list[bytes] = []
    buf_did: list[str] = []
    buf_grp: list[str] = []
    buf_ch: list[bool] = []
    buf_rn: list[bool] = []
    buf_ipw: list[float] = []
    total_rows = 0
    last_meta: dict[str, Any] = {}
    legacy_teacher = "native-reader-sanma-v1.0"

    def take_batch():
        batch = pa.RecordBatch.from_pydict(
            {
                "header": pa.array(buf_h, type=pa.binary(HEADER_V5_SANMA_BYTES)),
                "var": pa.array(buf_v, type=pa.binary()),
                "events": pa.array(buf_e, type=pa.binary()),
                "style_prior": pa.array(buf_sp, type=pa.binary(STYLE_PRIOR_SANMA_BYTES)),
                "decision_id": pa.array(buf_did, type=pa.string()),
                "group": pa.array(buf_grp, type=pa.string()),
                "cheap_eligible": pa.array(buf_ch, type=pa.bool_()),
                "ron_eligible": pa.array(buf_rn, type=pa.bool_()),
                "inverse_probability": pa.array(buf_ipw, type=pa.float32()),
            },
            schema=schema,
        )
        buf_h.clear()
        buf_v.clear()
        buf_e.clear()
        buf_sp.clear()
        buf_did.clear()
        buf_grp.clear()
        buf_ch.clear()
        buf_rn.clear()
        buf_ipw.clear()
        return batch

    def batches():
        nonlocal last_meta, total_rows
        for pkt in iter_dtb5_packets(stream_or_bytes):
            meta = pkt["meta"]
            version = meta.get("teacher_version", legacy_teacher)
            previous = last_meta.get("teacher_version", legacy_teacher)
            if last_meta and previous != version:
                raise ValueError(
                    f"mixed DTB5 teacher_version: {previous!r} and {version!r}; "
                    "re-export or store the versions separately"
                )
            last_meta = meta
            headers, var_blobs, ev_blobs = unpack_dtb5_packet_blobs(pkt)
            sp = pkt["style_prior"]
            for i in range(len(headers)):
                buf_h.append(headers[i].tobytes())
                buf_v.append(var_blobs[i])
                buf_e.append(ev_blobs[i])
                buf_sp.append(sp[i].tobytes())
                buf_did.append(str(meta["decision_ids"][i]))
                buf_grp.append(str(meta["groups"][i]))
                buf_ch.append(bool(meta["cheap_eligible"][i]))
                buf_rn.append(bool(meta["ron_eligible"][i]))
                buf_ipw.append(float(headers[i]["inverse_probability"]))
                total_rows += 1
            if buf_h and len(buf_h) >= rows_per_batch:
                yield take_batch()
        if not total_rows:
            raise ValueError("DTB5 stream produced zero rows")
        if buf_h:
            yield take_batch()

    # One Lance commit: a later mismatched packet must not overwrite an existing dataset.
    with pa.RecordBatchReader.from_batches(schema, batches()) as reader:
        lance.write_dataset(reader, str(ds_path), mode="overwrite")

    manifest = {
        "schema": COMPACT_LANCE_V5_SANMA_SCHEMA,
        "mode": "sanma",
        "rows": total_rows,
        "split": last_meta.get("split", "train"),
        "window": last_meta.get("window", 160),
        "feature_schema": last_meta.get("feature_schema", "defense-sanma-v6"),
        "label_schema": last_meta.get("label_schema", "defense-reader-sanma-label-v1"),
        "teacher_version": last_meta.get("teacher_version", legacy_teacher),
        "row_encoding": row_encoding,
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class CompactLanceV5SanmaStorage:
    """Random-access reader over a `CompactV5-Sanma` Lance 2.2 directory."""

    def __init__(self, path: str | Path, *, style_mode: str = "live") -> None:
        if style_mode not in STYLE_MODES:
            raise ValueError(f"style_mode must be in {STYLE_MODES}")
        _, lance = _require_lance()
        self.root = Path(path)
        self.style_mode = style_mode
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.dataset = lance.dataset(str(self.root / "data.lance"))
        self.codec = CompactV5SanmaCodec()

    def __len__(self) -> int:
        return int(self.dataset.count_rows())

    def raw_batch(self, indices: list[int] | np.ndarray) -> tuple[np.ndarray, list[bytes], list[bytes], np.ndarray]:
        idx_list = [int(i) for i in indices]
        tbl = self.dataset.take(idx_list, columns=["header", "var", "events", "style_prior"])
        h_raw = b"".join(x.as_py() for x in tbl["header"])
        sp_raw = b"".join(x.as_py() for x in tbl["style_prior"])
        headers = np.frombuffer(h_raw, dtype=HEADER_V5_SANMA_DTYPE, count=len(idx_list)).copy()
        style_prior = np.frombuffer(sp_raw, dtype=STYLE_PRIOR_SANMA_DTYPE, count=len(idx_list)).copy()
        var_blobs = [x.as_py() for x in tbl["var"]]
        ev_blobs = [x.as_py() for x in tbl["events"]]
        return headers, var_blobs, ev_blobs, style_prior

    def decode_batch(self, indices: list[int] | np.ndarray, *, as_torch: bool = True) -> dict[str, Any]:
        headers, var_blobs, ev_blobs, style_prior = self.raw_batch(indices)
        return self.codec.decode(
            headers,
            var_blobs,
            ev_blobs,
            style_prior=style_prior,
            style_mode=self.style_mode,
            as_torch=as_torch,
        )
