"""Model-agnostic schema constants and structured NumPy dtypes for `CompactV4` (`DTB4`) caches."""

from __future__ import annotations

from typing import Any
import numpy as np

COMPACT_LANCE_V4_SCHEMA = "defense-compact-lance-v4"
COMPACT_V4_PACKET_SCHEMA = "defense-compact-v4-packet-v2"
CODEC_V4_VERSION = "b4-92-v6-compact-lance-v4-style"
EVENT_ENCODING_V2 = "defense-public-events-v2"
FEATURE_SCHEMA_V6 = "defense-v6"
LABEL_SCHEMA_V3 = "defense-reader-label-v3"

ROW_ENCODINGS = ("fullzip", "zstd")
STYLE_MODES = ("live", "prior", "zero")
METADATA_COLUMNS = (
    "decision_id",
    "group",
    "cheap_eligible",
    "ron_eligible",
    "reader_eligible",
    "inverse_probability",
)
VARIABLE_COLUMNS = {
    "events",
    "event_valid",
    "candidates",
    "candidate_valid",
    "ron_target",
    "ron_valid",
}

YAKU = (
    "riichi",
    "double_riichi",
    "menzen_tsumo",
    "tanyao",
    "pinfu",
    "iipeikou",
    "haku",
    "hatsu",
    "chun",
    "seat_wind",
    "round_wind",
    "sanshoku_doujun",
    "ittsu",
    "chanta",
    "chiitoitsu",
    "toitoi",
    "sanankou",
    "honroutou",
    "sanshoku_doukou",
    "sankantsu",
    "shousangen",
    "honitsu",
    "junchan",
    "ryanpeikou",
    "chinitsu",
    "kokushi_musou",
    "suuankou",
    "daisangen",
    "shousuushii",
    "daisuushii",
    "tsuuiisou",
    "chinroutou",
    "ryuuiisou",
    "chuuren_poutou",
    "suukantsu",
)

WAIT_SHAPES = (
    "ryanmen",
    "shanpon",
    "kanchan",
    "penchan",
    "tanki",
    "kokushi_single",
    "kokushi_13",
)

FU_CLASSES = (20, 25, 30, 40, 50, 60, 70)
FU_CLASSES_LEGACY_5 = (20, 25, 30, 40, 50)
CACHE_LABEL_TASKS = ("count", "wait", "tenpai", "ron", "shanten", "base_win", "yaku", "shape", "han", "fu")

OPP_HIST_ACTIVE_COLS = (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 26, 28, 29)
OPP_HIST_RESERVED_COLS = (8, 18, 20, 21, 22, 23, 24, 25, 30, 31)

STYLE_PRIOR_DTYPE = np.dtype([("opp_hist_packed", "<f2", (3, 21))], align=False)
STYLE_PRIOR_BYTES = STYLE_PRIOR_DTYPE.itemsize  # 126 bytes

HEADER_V4_LEGACY_DTYPE = np.dtype(
    [
        ("flags", "u1"),
        ("round_info", "<u2"),
        ("honba", "u1"),
        ("riichi_sticks", "u1"),
        ("pot_bonus_norm", "<f2"),
        ("self_flags", "u1"),
        ("opp_meta", "u1", (3,)),
        ("shanten", "u1", (3,)),
        ("inverse_probability", "<f4"),
        ("own_hand_packed", "u1", (13,)),
        ("self_score_norm", "<f2"),
        ("opp_score_block", "<f2", (3, 9)),
    ],
    align=False,
)
HEADER_V4_LEGACY_BYTES = HEADER_V4_LEGACY_DTYPE.itemsize  # 87 bytes

HEADER_V4_DTYPE = np.dtype(
    [
        *HEADER_V4_LEGACY_DTYPE.descr,
        ("completed_hands", "u1"),
        ("opp_hist_packed", "<f2", (3, 21)),
    ],
    align=False,
)
HEADER_V4_BYTES = HEADER_V4_DTYPE.itemsize  # 214 bytes


def is_legacy_fu_50plus(manifest: dict[str, Any]) -> bool:
    fu_cls = manifest.get("fu_classes")
    if isinstance(fu_cls, (list, tuple)) and tuple(fu_cls) == FU_CLASSES_LEGACY_5:
        return True
    axes = manifest.get("reader_axes")
    if isinstance(axes, dict) and tuple(axes.get("fu", ())) == FU_CLASSES_LEGACY_5:
        return True
    return False


def compact_v4_layout() -> dict[str, dict[str, Any]]:
    return {
        "tiles": dict(shape=[3, 34, 92], dtype="float16", model_dtype="float32"),
        "global_ctx": dict(shape=[36], dtype="float16", model_dtype="float32"),
        "opp_ctx": dict(shape=[3, 36], dtype="float16", model_dtype="float32"),
        "opp_hist": dict(shape=[3, 32], dtype="float16", model_dtype="float32"),
        "completed_hands": dict(shape=[], dtype="uint8", model_dtype="int64"),
        "events": dict(shape=[None, 104], dtype="float16", model_dtype="float32"),
        "event_valid": dict(shape=[None], dtype="bool", model_dtype="float32"),
        "prefix": dict(shape=[519], dtype="float16", model_dtype="float32"),
        "unknown_red": dict(shape=[3], dtype="bool", model_dtype="bool"),
        "candidates": dict(shape=[None, 36], dtype="float16", model_dtype="float32"),
        "candidate_valid": dict(shape=[None], dtype="bool", model_dtype="float32"),
        "count_target": dict(shape=[3, 34], dtype="uint8", model_dtype="int64"),
        "count_support": dict(shape=[3, 34, 5], dtype="bool", model_dtype="bool"),
        "count_valid": dict(shape=[3, 34], dtype="bool", model_dtype="float32"),
        "wait_target": dict(shape=[3, 34], dtype="bool", model_dtype="float32"),
        "wait_valid": dict(shape=[3, 34], dtype="bool", model_dtype="float32"),
        "tenpai_target": dict(shape=[3], dtype="bool", model_dtype="float32"),
        "tenpai_valid": dict(shape=[3], dtype="bool", model_dtype="float32"),
        "ron_target": dict(shape=[None, 3], dtype="bool", model_dtype="float32"),
        "ron_valid": dict(shape=[None, 3], dtype="bool", model_dtype="float32"),
        "inverse_probability": dict(shape=[], dtype="float32", model_dtype="float32"),
        "shanten_target": dict(shape=[3], dtype="uint8", model_dtype="int64"),
        "shanten_valid": dict(shape=[3], dtype="bool", model_dtype="float32"),
        "base_win_target": dict(shape=[3, 37, 2], dtype="bool", model_dtype="float32"),
        "base_win_valid": dict(shape=[3, 37, 2], dtype="bool", model_dtype="float32"),
        "yaku_target": dict(shape=[3, 37, 2, len(YAKU)], dtype="bool", model_dtype="float32"),
        "yaku_valid": dict(shape=[3, 37, 2, len(YAKU)], dtype="bool", model_dtype="float32"),
        "shape_target": dict(shape=[3, 37, len(WAIT_SHAPES)], dtype="bool", model_dtype="float32"),
        "shape_valid": dict(shape=[3, 37, len(WAIT_SHAPES)], dtype="bool", model_dtype="float32"),
        "han_target": dict(shape=[3, 37, 2], dtype="uint8", model_dtype="int64"),
        "han_valid": dict(shape=[3, 37, 2], dtype="bool", model_dtype="float32"),
        "fu_target": dict(shape=[3, 37, 2], dtype="uint8", model_dtype="int64"),
        "fu_valid": dict(shape=[3, 37, 2], dtype="bool", model_dtype="float32"),
    }
