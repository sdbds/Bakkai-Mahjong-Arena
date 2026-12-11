"""Memory-capped Lance 2.2 storage reader & builder for `CompactV5-Sanma` (`DTB5`) caches."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import threading
from typing import Any, BinaryIO
import uuid

import numpy as np

from .sanma_codec import CompactV5SanmaCodec, iter_dtb5_packets, unpack_dtb5_packet_blobs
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
    if rows_per_batch < 1:
        raise ValueError(f"rows_per_batch must be >= 1, got {rows_per_batch}")
    pa, lance = _require_lance()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ds_path = out_path / "data.lance"
    manifest_path = out_path / "manifest.json"
    suffix = f"{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex[:8]}"
    tmp_ds = out_path / f".data.lance.tmp-{suffix}"
    bak_ds = out_path / f".data.lance.bak-{suffix}"
    tmp_manifest = out_path / f".manifest.json.tmp-{suffix}"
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

    consistency_keys = ("split", "window", "feature_schema", "label_schema", "mode", "packet_schema")

    def batches():
        nonlocal last_meta, total_rows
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

    # Stage dataset and manifest in sibling temp paths before swapping into place.
    moved_old = False
    try:
        with pa.RecordBatchReader.from_batches(schema, batches()) as reader:
            ds = lance.write_dataset(reader, str(tmp_ds), mode="create")

        manifest = {
            "schema": COMPACT_LANCE_V5_SANMA_SCHEMA,
            "mode": "sanma",
            "rows": total_rows,
            "split": last_meta.get("split", "train"),
            "window": last_meta.get("window", DEFAULT_WINDOW_SANMA),
            "feature_schema": last_meta.get("feature_schema", "defense-sanma-v6"),
            "label_schema": last_meta.get("label_schema", "defense-reader-sanma-label-v1"),
            "packet_schema": last_meta.get("packet_schema"),
            "teacher_version": last_meta.get("teacher_version", legacy_teacher),
            "dataset_version": int(ds.version),
            "row_encoding": row_encoding,
        }
        del ds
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
    except Exception:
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
        self.version: int | None = ds_ver
        self.window = int(manifest.get("window", DEFAULT_WINDOW_SANMA))
        self.dataset = self._open_dataset()
        self.codec = CompactV5SanmaCodec()

    def _open_dataset(self):
        _, lance = _require_lance()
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
        idx_list = [int(i) for i in indices]
        tbl = self._require_dataset().take(idx_list, columns=["header", "var", "events", "style_prior"])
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
            window=self.window,
            as_torch=as_torch,
        )
