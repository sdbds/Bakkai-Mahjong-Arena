"""Common Mahjong rule presets (Tenhou, M-League, Majsoul, WRC, EMA, Sanma) and custom rule builder."""

from __future__ import annotations

from enum import IntEnum
import json
from typing import Any

from ._native import GameRule


class GameType(IntEnum):
    YON_IKKYOKU = 0   # 4-Player Single Kyoku
    YON_TONPUSEN = 1  # 4-Player East Only
    YON_HANCHAN = 2   # 4-Player East-South (Hanchan)
    SAN_IKKYOKU = 3   # 3-Player Single Kyoku
    SAN_TONPUSEN = 4  # 3-Player East Only
    SAN_HANCHAN = 5   # 3-Player East-South (Hanchan)


GAME_MODE_NAMES: dict[int, str] = {
    0: "4p-red-single",
    1: "4p-red-east",
    2: "4p-red-half",
    3: "3p-red-single",
    4: "3p-red-east",
    5: "3p-red-half",
}

PRESETS: tuple[str, ...] = tuple(GameRule.preset_names())


def preset_rule(name: str) -> GameRule:
    """Return a fresh ``GameRule`` initialized to one of the built-in common presets."""
    return GameRule.preset(name)


def custom_rule(preset: str | GameRule = "tenhou", **overrides: Any) -> GameRule:
    """Create a customized ``GameRule`` starting from ``preset`` and applying ``overrides``.

    Example::

        rule = custom_rule(
            "mleague",
            starting_score=30_000,
            aka_man=0,
            aka_pin=2,
            aka_sou=0,
            kuitan_allowed=False,
        )
    """
    base = preset_rule(preset) if isinstance(preset, str) else preset
    data = rule_to_dict(base)
    # Compact rule JSON omits this field when true, but it is always configurable.
    data["double_wind_4fu"] = base.double_wind_4fu
    unknown = set(overrides).difference(data)
    if unknown:
        raise ValueError(f"unknown GameRule fields: {sorted(unknown)}; valid fields: {sorted(data)}")
    for k, v in overrides.items():
        if k == "uma":
            uma_list = list(v)
            if len(uma_list) == 3:
                uma_list.append(0)
            if len(uma_list) != 4:
                raise ValueError("uma must have 3 or 4 integer point entries")
            data[k] = [int(x) for x in uma_list]
        else:
            data[k] = v
    return rule_from_dict(data)


def rule_to_dict(rule: GameRule) -> dict[str, Any]:
    return json.loads(rule.to_json())


def rule_from_dict(data: dict[str, Any]) -> GameRule:
    return GameRule.from_json(json.dumps(data))


__all__ = [
    "GAME_MODE_NAMES",
    "PRESETS",
    "GameRule",
    "GameType",
    "custom_rule",
    "preset_rule",
    "rule_from_dict",
    "rule_to_dict",
]
