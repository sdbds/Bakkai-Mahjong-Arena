"""Model-agnostic `CompactV4` (`DTB4` + Lance 2.2 + optional CUDA) dataset cache subpackage."""

from __future__ import annotations

from .. import _native
from .codec import (
    CompactV4Codec,
    encode_events_v4_batch,
    iter_dtb4_packets,
    pack_opp_hist_21,
    unpack_dtb4_packet_blobs,
    unpack_opp_hist_21,
)
from .cuda_decoder import (
    cuda_decode_v4_available,
    decode_compact_v4_cuda,
    pack_raw_v4_blobs,
    verify_cuda_decode_v4_parity,
)
from .lance_store import (
    CompactLanceV4Storage,
    arrow_to_headers_v4,
    arrow_to_style_prior_v4,
    coalesce_record_batches,
    headers_v4_to_arrow,
    lance_v4_schema,
    open_compact_lance_v4,
    style_prior_v4_to_arrow,
    write_dtb4_stream_to_lance,
)
from .schema import (
    CACHE_LABEL_TASKS,
    CODEC_V4_VERSION,
    COMPACT_LANCE_V4_SCHEMA,
    COMPACT_V4_PACKET_SCHEMA,
    EVENT_ENCODING_V2,
    FEATURE_SCHEMA_V6,
    FU_CLASSES,
    FU_CLASSES_LEGACY_5,
    HEADER_V4_BYTES,
    HEADER_V4_DTYPE,
    LABEL_SCHEMA_V3,
    METADATA_COLUMNS,
    OPP_HIST_ACTIVE_COLS,
    OPP_HIST_RESERVED_COLS,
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
from .sanma_codec import (
    CompactV5SanmaCodec,
    iter_dtb5_packets,
    unpack_dtb5_packet_blobs,
    unpack_opp_hist_sanma_25,
    unpack_opp_hist_sanma_32,
)
from .sanma_cuda_decoder import (
    cuda_decode_v5_sanma_available,
    decode_compact_v5_sanma_cuda,
    verify_cuda_decode_v5_sanma_parity,
)
from .sanma_lance_store import (
    CompactLanceV5SanmaStorage,
    arrow_to_headers_v5_sanma,
    arrow_to_style_prior_v5_sanma,
    lance_v5_sanma_schema,
    write_dtb5_stream_to_lance,
)
from .sanma_schema import (
    CAND_SANMA_DIM,
    CODEC_V5_SANMA_VERSION,
    COMPACT_LANCE_V5_SANMA_SCHEMA,
    COMPACT_LANCE_V5_SANMA_SCHEMA_V3,
    COMPACT_V5_SANMA_PACKET_SCHEMA,
    COMPACT_V5_SANMA_PACKET_SCHEMA_V3,
    DEFAULT_WINDOW_SANMA,
    EVENT_ENCODING_SANMA_V3,
    EVENT_SANMA_DIM,
    FEATURE_SCHEMA_SANMA_V6,
    FEATURE_SCHEMA_SANMA_V62,
    GLOBAL_CTX_SANMA_DIM,
    GLOBAL_CTX_SANMA_V62_DIM,
    HEADER_V5_SANMA_BYTES,
    HEADER_V5_SANMA_DTYPE,
    LABEL_SCHEMA_SANMA_V1,
    OPP_COUNT_3P,
    OPP_CTX_SANMA_DIM,
    OPP_CTX_SANMA_V62_DIM,
    OPP_HIST_SANMA_ACTIVE_COLS,
    OPP_HIST_SANMA_ACTIVE_DIM,
    PREFIX_SANMA_DIM,
    SANMA27_COUNT,
    SANMA27_NORTH,
    SANMA27_TO_TILE34,
    SANMA29_COUNT,
    SANMA29_TO_SANMA27,
    SEAT_COUNT_3P,
    STYLE_PRIOR_SANMA_BYTES,
    STYLE_PRIOR_SANMA_DTYPE,
    STYLE_SCHEMA_SANMA_V2,
    STYLE_SCHEMA_SANMA_V3,
    TILE_SANMA_DIM,
)


def export_bkr_sanma_dtb5(
    game_id: str,
    bkr_bytes: bytes,
    *,
    split: str = "train",
    per_kyoku: int | None = None,
    call_response_per_kyoku: int = 2,
    discard_call_response_per_kyoku: int = 0,
    window: int = DEFAULT_WINDOW_SANMA,
    chunk_size: int = 128,
    seed: int = 42,
    format_tag: str = "compact-v5-sanma",
    schema_version: int = 2,
    importance_sample: bool = False,
) -> bytes:
    """Export one 3P `BKR1` replay buffer directly into `DTB5` (`CompactV5-Sanma`) bytes with zero JSON."""
    return bytes(
        _native.export_bkr_sanma_dtb5(
            game_id,
            bkr_bytes,
            split=split,
            per_kyoku=per_kyoku,
            call_response_per_kyoku=int(call_response_per_kyoku),
            discard_call_response_per_kyoku=int(discard_call_response_per_kyoku),
            window=int(window),
            chunk_size=int(chunk_size),
            seed=int(seed),
            format_tag=format_tag,
            schema_version=int(schema_version),
            importance_sample=bool(importance_sample),
        )
    )


def export_xml_sanma_dtb5(
    game_id: str,
    xml_text: str,
    *,
    split: str = "train",
    per_kyoku: int | None = None,
    call_response_per_kyoku: int = 2,
    discard_call_response_per_kyoku: int = 0,
    window: int = DEFAULT_WINDOW_SANMA,
    chunk_size: int = 128,
    seed: int = 42,
    format_tag: str = "compact-v5-sanma",
    schema_version: int = 2,
    importance_sample: bool = False,
) -> bytes:
    """Export one standard Hanchan Red-Dora Sanma replay XML directly into `DTB5` bytes (zero JSON/MJAI)."""
    return bytes(
        _native.export_xml_sanma_dtb5(
            game_id,
            xml_text,
            split=split,
            per_kyoku=per_kyoku,
            call_response_per_kyoku=int(call_response_per_kyoku),
            discard_call_response_per_kyoku=int(discard_call_response_per_kyoku),
            window=int(window),
            chunk_size=int(chunk_size),
            seed=int(seed),
            format_tag=format_tag,
            schema_version=int(schema_version),
            importance_sample=bool(importance_sample),
        )
    )


def _unpack_sanma_counts(raw_counts: dict | None) -> dict | None:
    if raw_counts is None:
        return None
    import numpy as np

    n = len(raw_counts["decision_id"])
    completed = np.frombuffer(raw_counts["completed_hands_bytes"], dtype=np.uint8, count=n).copy()
    out: dict = {
        "group": list(raw_counts["group"]),
        "decision_id": list(raw_counts["decision_id"]),
        "completed_hands": completed,
        "tally_dim": int(raw_counts.get("tally_dim", 29 if "live29_bytes" in raw_counts else 26)),
    }
    if "live29_bytes" in raw_counts:
        out["live29"] = np.frombuffer(raw_counts["live29_bytes"], dtype="<i8", count=n * 2 * 29).reshape(n, 2, 29).copy()
        out["prior29"] = np.frombuffer(raw_counts["prior29_bytes"], dtype="<i8", count=n * 2 * 29).reshape(n, 2, 29).copy()
    else:
        out["live26"] = np.frombuffer(raw_counts["live26_bytes"], dtype="<i8", count=n * 2 * 26).reshape(n, 2, 26).copy()
        out["prior26"] = np.frombuffer(raw_counts["prior26_bytes"], dtype="<i8", count=n * 2 * 26).reshape(n, 2, 26).copy()
    return out


def export_sanma_with_audit(
    game_id: str,
    source: str | bytes | bytearray | memoryview,
    *,
    split: str = "train",
    per_kyoku: int | None = None,
    call_response_per_kyoku: int = 64,
    discard_call_response_per_kyoku: int = 0,
    window: int = DEFAULT_WINDOW_SANMA,
    chunk_size: int = 128,
    seed: int = 42,
    format_tag: str = "compact-v5-sanma",
    include_counts: bool = False,
    schema_version: int = 2,
    importance_sample: bool = False,
) -> tuple[bytes, dict, dict | None]:
    """Export one Sanma XML string or sealed BKR1 buffer into `(dtb5_bytes, stats, optional_counts)`."""
    kwargs = dict(
        split=split,
        per_kyoku=per_kyoku,
        call_response_per_kyoku=int(call_response_per_kyoku),
        discard_call_response_per_kyoku=int(discard_call_response_per_kyoku),
        window=int(window),
        chunk_size=int(chunk_size),
        seed=int(seed),
        format_tag=format_tag,
        include_counts=bool(include_counts),
        schema_version=int(schema_version),
        importance_sample=bool(importance_sample),
    )
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        buf, stats, raw_counts = _native.export_bkr_sanma_dtb5_with_audit(game_id, raw, **kwargs)
    elif isinstance(source, str):
        buf, stats, raw_counts = _native.export_xml_sanma_dtb5_with_audit(game_id, source, **kwargs)
    else:
        raise TypeError(f"export_sanma_with_audit expects XML str or BKR1 bytes, got {type(source).__name__}")
    return bytes(buf), dict(stats), _unpack_sanma_counts(raw_counts)


def inspect_sanma_bkr(bkr_bytes: bytes | bytearray | memoryview) -> dict:
    """Verify a sealed BKR1 buffer and return status, rule match, canonical gameplay hash, and provenance."""
    return dict(_native.inspect_sanma_bkr(bytes(bkr_bytes)))


def inspect_sanma_xml(xml_text: str) -> dict:
    """Verify a Tenhou Sanma Hanchan Red-Dora XML string with the same canonical gameplay hash as BKR1."""
    return dict(_native.inspect_sanma_xml(xml_text))


def inspect_sanma_batch(items: list[tuple[bool, bytes]]) -> list[tuple[dict | None, str | None]]:
    """Inspect a batch of `(is_bkr, payload_bytes)` in parallel via Rust Rayon (GIL released)."""
    return [
        (dict(info) if info is not None else None, err)
        for info, err in _native.inspect_sanma_batch(items)
    ]


def export_sanma_batch_with_audit(
    items: list[tuple[str, bool, bytes]],
    *,
    split: str = "train",
    per_kyoku: int | None = None,
    call_response_per_kyoku: int = 64,
    discard_call_response_per_kyoku: int = 0,
    window: int = DEFAULT_WINDOW_SANMA,
    chunk_size: int = 128,
    seed: int = 42,
    format_tag: str = "compact-v5-sanma",
    schema_version: int = 2,
    importance_sample: bool = False,
) -> list[tuple[bytes | None, dict | None, str | None]]:
    """Export a batch of `(game_id, is_bkr, payload_bytes)` in parallel via Rust Rayon (GIL released)."""
    raw = _native.export_sanma_batch_with_audit(
        items,
        split=split,
        per_kyoku=per_kyoku,
        call_response_per_kyoku=int(call_response_per_kyoku),
        discard_call_response_per_kyoku=int(discard_call_response_per_kyoku),
        window=int(window),
        chunk_size=int(chunk_size),
        seed=int(seed),
        format_tag=format_tag,
        schema_version=int(schema_version),
        importance_sample=bool(importance_sample),
    )
    return [
        (bytes(buf) if buf is not None else None, dict(stats) if stats is not None else None, err)
        for buf, stats, err in raw
    ]


def scan_sanma_var_coverage(header_bytes: bytes | bytearray | memoryview, var_blobs: list[bytes]) -> dict[str, int]:
    """Scan Sanma V5 header + var blobs in native Rust and return per-task row coverage."""
    return {k: int(v) for k, v in _native.scan_sanma_var_coverage(bytes(header_bytes), var_blobs).items()}


def scan_sanma_var_coverage_csr(
    header_bytes: bytes | bytearray | memoryview,
    var_offs_bytes: bytes | bytearray | memoryview,
    var_data: bytes | bytearray | memoryview,
) -> dict[str, int]:
    """Zero-per-row-allocation CSR scanner over DTB5 `(header_bytes, var_offs_u32, var_data)`."""
    return {
        k: int(v)
        for k, v in _native.scan_sanma_var_coverage_csr(header_bytes, var_offs_bytes, var_data).items()
    }


def pack_raw_v5_sanma_blobs_native(
    var_blobs: list[bytes],
    ev_blobs: list[bytes],
    *,
    window: int | None = None,
) -> dict:
    """Pack variable-length Sanma var/events blobs and count raw/compact events natively in Rust."""
    return dict(_native.pack_raw_v5_sanma_blobs_native(var_blobs, ev_blobs, window))


def pack_raw_v5_sanma_csr_native(
    var_blobs: list[bytes],
    ev_blobs: list[bytes],
    *,
    window: int | None = None,
) -> dict:
    """Pack variable-length Sanma var/events blobs into tight flat CSR buffers natively in Rust."""
    return dict(_native.pack_raw_v5_sanma_csr_native(var_blobs, ev_blobs, window))


def scan_raw_v5_sanma_csr_counts(
    var_offs_bytes: bytes | bytearray | memoryview,
    var_data: bytes | bytearray | memoryview,
    ev_offs_bytes: bytes | bytearray | memoryview,
    ev_data: bytes | bytearray | memoryview,
    *,
    window: int | None = None,
) -> dict:
    """Zero-copy native CSR counter for `(raw_ev_counts, compact_ev_counts, cand_widths)`."""
    return dict(_native.scan_raw_v5_sanma_csr_counts(var_offs_bytes, var_data, ev_offs_bytes, ev_data, window))


def export_mjai_game_dtb4(
    game_id: str,
    mjai_jsonl: str,
    *,
    split: str = "train",
    per_kyoku: int | None = None,
    stage_per_band: int | None = None,
    stage_seed: int = 42,
    stage_slice: int = 0,
    call_response_per_kyoku: int = 0,
    window: int = 256,
    chunk_size: int = 128,
    format_tag: str = "compact-v4",
) -> bytes:
    """Export one standard 4P MJAI game JSONL directly into a `DTB4` (`CompactV4`) binary byte stream."""
    return _native.export_mjai_game_dtb4(
        game_id,
        mjai_jsonl,
        split=split,
        per_kyoku=per_kyoku,
        stage_per_band=stage_per_band,
        stage_seed=int(stage_seed),
        stage_slice=int(stage_slice),
        call_response_per_kyoku=int(call_response_per_kyoku),
        window=int(window),
        chunk_size=int(chunk_size),
        format_tag=format_tag,
    )


def export_records_dtb4(
    jsonl_text: str,
    *,
    split: str | None = None,
    window: int = 256,
    chunk_size: int = 128,
    format_tag: str = "compact-v4",
) -> bytes:
    """Export pre-labeled `reader-v3` JSONL records directly into a `DTB4` (`CompactV4`) binary byte stream."""
    return _native.export_records_dtb4(
        jsonl_text,
        split=split,
        window=int(window),
        chunk_size=int(chunk_size),
        format_tag=format_tag,
    )


__all__ = [
    "CACHE_LABEL_TASKS",
    "CAND_SANMA_DIM",
    "CODEC_V4_VERSION",
    "CODEC_V5_SANMA_VERSION",
    "COMPACT_LANCE_V4_SCHEMA",
    "COMPACT_LANCE_V5_SANMA_SCHEMA",
    "COMPACT_LANCE_V5_SANMA_SCHEMA_V3",
    "COMPACT_V4_PACKET_SCHEMA",
    "COMPACT_V5_SANMA_PACKET_SCHEMA",
    "COMPACT_V5_SANMA_PACKET_SCHEMA_V3",
    "DEFAULT_WINDOW_SANMA",
    "EVENT_ENCODING_SANMA_V3",
    "EVENT_ENCODING_V2",
    "EVENT_SANMA_DIM",
    "FEATURE_SCHEMA_SANMA_V6",
    "FEATURE_SCHEMA_SANMA_V62",
    "FEATURE_SCHEMA_V6",
    "FU_CLASSES",
    "FU_CLASSES_LEGACY_5",
    "GLOBAL_CTX_SANMA_DIM",
    "GLOBAL_CTX_SANMA_V62_DIM",
    "HEADER_V4_BYTES",
    "HEADER_V4_DTYPE",
    "HEADER_V5_SANMA_BYTES",
    "HEADER_V5_SANMA_DTYPE",
    "LABEL_SCHEMA_SANMA_V1",
    "LABEL_SCHEMA_V3",
    "METADATA_COLUMNS",
    "OPP_COUNT_3P",
    "OPP_CTX_SANMA_DIM",
    "OPP_CTX_SANMA_V62_DIM",
    "OPP_HIST_ACTIVE_COLS",
    "OPP_HIST_RESERVED_COLS",
    "OPP_HIST_SANMA_ACTIVE_COLS",
    "OPP_HIST_SANMA_ACTIVE_DIM",
    "PREFIX_SANMA_DIM",
    "ROW_ENCODINGS",
    "SANMA27_COUNT",
    "SANMA27_NORTH",
    "SANMA27_TO_TILE34",
    "SANMA29_COUNT",
    "SANMA29_TO_SANMA27",
    "SEAT_COUNT_3P",
    "STYLE_MODES",
    "STYLE_PRIOR_BYTES",
    "STYLE_PRIOR_DTYPE",
    "STYLE_PRIOR_SANMA_BYTES",
    "STYLE_PRIOR_SANMA_DTYPE",
    "STYLE_SCHEMA_SANMA_V2",
    "STYLE_SCHEMA_SANMA_V3",
    "TILE_SANMA_DIM",
    "VARIABLE_COLUMNS",
    "WAIT_SHAPES",
    "YAKU",
    "CompactLanceV4Storage",
    "CompactLanceV5SanmaStorage",
    "CompactV4Codec",
    "CompactV5SanmaCodec",
    "arrow_to_headers_v4",
    "arrow_to_headers_v5_sanma",
    "arrow_to_style_prior_v4",
    "arrow_to_style_prior_v5_sanma",
    "coalesce_record_batches",
    "compact_v4_layout",
    "cuda_decode_v4_available",
    "cuda_decode_v5_sanma_available",
    "decode_compact_v4_cuda",
    "decode_compact_v5_sanma_cuda",
    "encode_events_v4_batch",
    "export_bkr_sanma_dtb5",
    "export_mjai_game_dtb4",
    "export_records_dtb4",
    "export_sanma_batch_with_audit",
    "export_sanma_with_audit",
    "export_xml_sanma_dtb5",
    "inspect_sanma_batch",
    "inspect_sanma_bkr",
    "inspect_sanma_xml",
    "headers_v4_to_arrow",
    "is_legacy_fu_50plus",
    "iter_dtb4_packets",
    "iter_dtb5_packets",
    "lance_v4_schema",
    "lance_v5_sanma_schema",
    "open_compact_lance_v4",
    "pack_opp_hist_21",
    "pack_raw_v4_blobs",
    "pack_raw_v5_sanma_blobs_native",
    "pack_raw_v5_sanma_csr_native",
    "scan_raw_v5_sanma_csr_counts",
    "scan_sanma_var_coverage",
    "scan_sanma_var_coverage_csr",
    "style_prior_v4_to_arrow",
    "unpack_dtb4_packet_blobs",
    "unpack_dtb5_packet_blobs",
    "unpack_opp_hist_21",
    "unpack_opp_hist_sanma_25",
    "unpack_opp_hist_sanma_32",
    "verify_cuda_decode_v4_parity",
    "verify_cuda_decode_v5_sanma_parity",
    "write_dtb4_stream_to_lance",
    "write_dtb5_stream_to_lance",
]
