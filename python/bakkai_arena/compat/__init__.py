"""Thin drop-in compatibility layer mirroring the legacy `riichienv` top-level API.

New performance-critical code should use native `bakkai_arena` APIs (`VecEnv`,
`OnlineV5Tracker`, `bakkai_arena.lut`, `ArenaGame`) directly.
"""

from __future__ import annotations

from .. import consts, convert
from .._native import (
    Action,
    Action3P,
    ActionType,
    Conditions,
    GameRule,
    HandEvaluator,
    HandEvaluator3P,
    Kyoku,
    Meld,
    MeldType,
    MjSoulReplay,
    MjaiReplay,
    Observation,
    Observation3P,
    Phase,
    RiichiEnv,
    Score,
    WinResult,
    WinResultContext,
    Wind,
    Yaku,
    calculate_score,
    calculate_shanten,
    calculate_shanten_3p,
    check_riichi_candidates,
    get_all_yaku,
    get_yaku_by_id,
    parse_hand,
    parse_tile,
    tid_to_mjai,
)

EAST = Wind.East
SOUTH = Wind.South
WEST = Wind.West
NORTH = Wind.North

__all__ = [
    "EAST",
    "NORTH",
    "SOUTH",
    "WEST",
    "Action",
    "Action3P",
    "ActionType",
    "Conditions",
    "GameRule",
    "HandEvaluator",
    "HandEvaluator3P",
    "Kyoku",
    "Meld",
    "MeldType",
    "MjSoulReplay",
    "MjaiReplay",
    "Observation",
    "Observation3P",
    "Phase",
    "RiichiEnv",
    "Score",
    "WinResult",
    "WinResultContext",
    "Wind",
    "Yaku",
    "calculate_score",
    "calculate_shanten",
    "calculate_shanten_3p",
    "check_riichi_candidates",
    "consts",
    "convert",
    "get_all_yaku",
    "get_yaku_by_id",
    "parse_hand",
    "parse_tile",
    "tid_to_mjai",
]
