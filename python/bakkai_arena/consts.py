"""Constants and tile / action indices for Bakkai-Mahjong-Arena."""

from __future__ import annotations

NUM_TILE_TYPES = 34
NUM_TILES_4P = 136
NUM_TILES_3P = 108

ACTION_SPACE_4P = 82
ACTION_SPACE_3P = 60
ACTION_SPACE_3P_AKA = 62

ACT_4P_DISCARD_5MR = 34
ACT_4P_DISCARD_5PR = 35
ACT_4P_DISCARD_5SR = 36
ACT_3P_DISCARD_5PR = 60
ACT_3P_DISCARD_5SR = 61

AKA_5M_TID = 16
AKA_5P_TID = 52
AKA_5S_TID = 88

MJAI_TILES_34: tuple[str, ...] = (
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
    "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
    "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
    "E", "S", "W", "N", "P", "F", "C",
)

YAOCHU_INDICES: tuple[int, ...] = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
