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
)
from .sanma_cuda_decoder import (
    cuda_decode_v5_sanma_available,
    decode_compact_v5_sanma_cuda,
    verify_cuda_decode_v5_sanma_parity,
)
from .sanma_lance_store import (
    CompactLanceV5SanmaStorage,
    lance_v5_sanma_schema,
    write_dtb5_stream_to_lance,
)
from .sanma_schema import (
    CAND_SANMA_DIM,
    CODEC_V5_SANMA_VERSION,
    COMPACT_LANCE_V5_SANMA_SCHEMA,
    COMPACT_V5_SANMA_PACKET_SCHEMA,
    DEFAULT_WINDOW_SANMA,
    EVENT_ENCODING_SANMA_V3,
    EVENT_SANMA_DIM,
    FEATURE_SCHEMA_SANMA_V6,
    GLOBAL_CTX_SANMA_DIM,
    HEADER_V5_SANMA_BYTES,
    HEADER_V5_SANMA_DTYPE,
    LABEL_SCHEMA_SANMA_V1,
    OPP_COUNT_3P,
    OPP_CTX_SANMA_DIM,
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
    TILE_SANMA_DIM,
)


def export_bkr_sanma_dtb5(
    game_id: str,
    bkr_bytes: bytes,
    *,
    split: str = "train",
    per_kyoku: int | None = None,
    call_response_per_kyoku: int = 2,
    window: int = DEFAULT_WINDOW_SANMA,
    chunk_size: int = 128,
    seed: int = 42,
    format_tag: str = "compact-v5-sanma",
) -> bytes:
    """Export one 3P `BKR1` replay buffer directly into `DTB5` (`CompactV5-Sanma`) bytes with zero JSON."""
    return bytes(
        _native.export_bkr_sanma_dtb5(
            game_id,
            bkr_bytes,
            split=split,
            per_kyoku=per_kyoku,
            call_response_per_kyoku=int(call_response_per_kyoku),
            window=int(window),
            chunk_size=int(chunk_size),
            seed=int(seed),
            format_tag=format_tag,
        )
    )


def export_xml_sanma_dtb5(
    game_id: str,
    xml_text: str,
    *,
    split: str = "train",
    per_kyoku: int | None = None,
    call_response_per_kyoku: int = 2,
    window: int = DEFAULT_WINDOW_SANMA,
    chunk_size: int = 128,
    seed: int = 42,
    format_tag: str = "compact-v5-sanma",
) -> bytes:
    """Export one standard Hanchan Red-Dora Sanma replay XML directly into `DTB5` bytes (zero JSON/MJAI)."""
    return bytes(
        _native.export_xml_sanma_dtb5(
            game_id,
            xml_text,
            split=split,
            per_kyoku=per_kyoku,
            call_response_per_kyoku=int(call_response_per_kyoku),
            window=int(window),
            chunk_size=int(chunk_size),
            seed=int(seed),
            format_tag=format_tag,
        )
    )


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
    "COMPACT_V4_PACKET_SCHEMA",
    "COMPACT_V5_SANMA_PACKET_SCHEMA",
    "DEFAULT_WINDOW_SANMA",
    "EVENT_ENCODING_SANMA_V3",
    "EVENT_ENCODING_V2",
    "EVENT_SANMA_DIM",
    "FEATURE_SCHEMA_SANMA_V6",
    "FEATURE_SCHEMA_V6",
    "FU_CLASSES",
    "FU_CLASSES_LEGACY_5",
    "GLOBAL_CTX_SANMA_DIM",
    "HEADER_V4_BYTES",
    "HEADER_V4_DTYPE",
    "HEADER_V5_SANMA_BYTES",
    "HEADER_V5_SANMA_DTYPE",
    "LABEL_SCHEMA_SANMA_V1",
    "LABEL_SCHEMA_V3",
    "METADATA_COLUMNS",
    "OPP_COUNT_3P",
    "OPP_CTX_SANMA_DIM",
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
    "TILE_SANMA_DIM",
    "VARIABLE_COLUMNS",
    "WAIT_SHAPES",
    "YAKU",
    "CompactLanceV4Storage",
    "CompactLanceV5SanmaStorage",
    "CompactV4Codec",
    "CompactV5SanmaCodec",
    "arrow_to_headers_v4",
    "arrow_to_style_prior_v4",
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
    "export_xml_sanma_dtb5",
    "headers_v4_to_arrow",
    "is_legacy_fu_50plus",
    "iter_dtb4_packets",
    "iter_dtb5_packets",
    "lance_v4_schema",
    "lance_v5_sanma_schema",
    "open_compact_lance_v4",
    "pack_opp_hist_21",
    "pack_raw_v4_blobs",
    "style_prior_v4_to_arrow",
    "unpack_dtb4_packet_blobs",
    "unpack_dtb5_packet_blobs",
    "unpack_opp_hist_21",
    "unpack_opp_hist_sanma_25",
    "verify_cuda_decode_v4_parity",
    "verify_cuda_decode_v5_sanma_parity",
    "write_dtb4_stream_to_lance",
    "write_dtb5_stream_to_lance",
]
