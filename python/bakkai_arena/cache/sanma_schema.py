"""Model-agnostic `CompactV5-Sanma` (`DTB5` / Lance 2.2) schema constants and binary dtypes."""

from __future__ import annotations

import numpy as np

from .schema import FU_CLASSES, ROW_ENCODINGS, STYLE_MODES, WAIT_SHAPES, YAKU

CODEC_V5_SANMA_VERSION = "compact-v5-sanma.2"
COMPACT_LANCE_V5_SANMA_SCHEMA = "defense-compact-lance-v5-sanma-v2"
COMPACT_LANCE_V5_SANMA_SCHEMA_V3 = "defense-compact-lance-v5-sanma-v3"
COMPACT_V5_SANMA_PACKET_SCHEMA = "defense-compact-v5-sanma-packet-v2"
COMPACT_V5_SANMA_PACKET_SCHEMA_V3 = "defense-compact-v5-sanma-packet-v3"
STYLE_SCHEMA_SANMA_V2 = "sanma-style32-v2"
STYLE_SCHEMA_SANMA_V3 = "sanma-style32-v3"
FEATURE_SCHEMA_SANMA_V6 = "defense-sanma-v6"
FEATURE_SCHEMA_SANMA_V62 = "defense-sanma-v6.2"
EVENT_ENCODING_SANMA_V3 = "defense-public-events-v3-sanma"
LABEL_SCHEMA_SANMA_V1 = "defense-reader-sanma-label-v1"

SANMA27_COUNT = 27
SANMA29_COUNT = 29
SANMA27_NORTH = 23
SEAT_COUNT_3P = 3
OPP_COUNT_3P = 2
DEFAULT_WINDOW_SANMA = 160

TILE_SANMA_DIM = 96
GLOBAL_CTX_SANMA_DIM = 40
GLOBAL_CTX_SANMA_V62_DIM = 48
OPP_CTX_SANMA_DIM = 40
OPP_CTX_SANMA_V62_DIM = 48
EVENT_SANMA_DIM = 84
PREFIX_SANMA_DIM = 326
CAND_SANMA_DIM = 29

HEADER_V5_SANMA_BYTES = 208
STYLE_PRIOR_SANMA_BYTES = 128

OPP_HIST_DIM = 32
OPP_HIST_SANMA_ACTIVE_DIM = 32
OPP_HIST_SANMA_ACTIVE_COLS = tuple(range(OPP_HIST_DIM))

# Canonical native Sanma27 <-> Tile34 and Face29 <-> Face37 bijections
SANMA27_TO_TILE34 = (
    9, 10, 11, 12, 13, 14, 15, 16, 17,    # 0..9:  1p..9p
    18, 19, 20, 21, 22, 23, 24, 25, 26,   # 9..18: 1s..9s
    0, 8,                                  # 18..20: 1m, 9m
    27, 28, 29, 30,                        # 20..24: E, S, W, N
    31, 32, 33,                            # 24..27: P, F, C
)
SANMA29_TO_SANMA27 = tuple(range(27)) + (4, 13)

HEADER_V5_SANMA_DTYPE = np.dtype(
    [
        ("flags", "u1"),                   # @0
        ("round_info", "<u2"),             # @1..3
        ("honba", "u1"),                   # @3
        ("riichi_sticks", "u1"),           # @4
        ("pot_bonus_norm", "<f2"),         # @5..7
        ("self_flags", "u1"),              # @7
        ("opp_meta", "u1", (2,)),          # @8..10
        ("shanten", "u1", (2,)),           # @10..12
        ("inverse_probability", "<f4"),    # @12..16
        ("own_hand_packed", "u1", (11,)),  # @16..27 (27 * 3 = 81 bits LE)
        ("self_score_norm", "<f2"),        # @27..29
        ("opp_score_block", "<f2", (2, 9)),# @29..65 (cols 15,16,17,21,22,23,24,25,26)
        ("completed_hands", "u1"),         # @65
        ("reserved", "u1", (4,)),          # @66..70
        ("opp_hist_packed", "<f2", (2, 32)), # @70..198
        ("pad", "u1", (10,)),              # @198..208
    ],
    align=False,
)
assert HEADER_V5_SANMA_DTYPE.itemsize == HEADER_V5_SANMA_BYTES

STYLE_PRIOR_SANMA_DTYPE = np.dtype(
    [("opp_hist_packed", "<f2", (2, 32))],
    align=False,
)
assert STYLE_PRIOR_SANMA_DTYPE.itemsize == STYLE_PRIOR_SANMA_BYTES

__all__ = [
    "CAND_SANMA_DIM",
    "CODEC_V5_SANMA_VERSION",
    "COMPACT_LANCE_V5_SANMA_SCHEMA",
    "COMPACT_LANCE_V5_SANMA_SCHEMA_V3",
    "COMPACT_V5_SANMA_PACKET_SCHEMA",
    "COMPACT_V5_SANMA_PACKET_SCHEMA_V3",
    "DEFAULT_WINDOW_SANMA",
    "EVENT_ENCODING_SANMA_V3",
    "EVENT_SANMA_DIM",
    "FEATURE_SCHEMA_SANMA_V6",
    "FEATURE_SCHEMA_SANMA_V62",
    "FU_CLASSES",
    "GLOBAL_CTX_SANMA_DIM",
    "GLOBAL_CTX_SANMA_V62_DIM",
    "HEADER_V5_SANMA_BYTES",
    "HEADER_V5_SANMA_DTYPE",
    "LABEL_SCHEMA_SANMA_V1",
    "OPP_COUNT_3P",
    "OPP_CTX_SANMA_DIM",
    "OPP_CTX_SANMA_V62_DIM",
    "OPP_HIST_DIM",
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
    "STYLE_PRIOR_SANMA_BYTES",
    "STYLE_PRIOR_SANMA_DTYPE",
    "STYLE_SCHEMA_SANMA_V2",
    "STYLE_SCHEMA_SANMA_V3",
    "TILE_SANMA_DIM",
    "WAIT_SHAPES",
    "YAKU",
]
