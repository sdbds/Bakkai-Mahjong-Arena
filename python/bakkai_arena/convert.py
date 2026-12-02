"""Tile notation converters between physical 136-id, 34-kind, MJAI, and MPSZ strings."""

from __future__ import annotations

import numpy as np

from . import _native
from .consts import AKA_5M_TID, AKA_5P_TID, AKA_5S_TID, MJAI_TILES_34


def tid_to_34(tid: int) -> int:
    if not 0 <= tid < 136:
        raise ValueError(f"tile id out of 0..135 range: {tid}")
    return tid // 4


def tid_to_mjai(tid: int, rule: Any = None) -> str:
    if not 0 <= tid < 136:
        raise ValueError(f"tile id out of 0..135 range: {tid}")
    return _native.tid_to_mjai(tid, rule=rule)


def mjai_to_tid(pai: str) -> int:
    return int(_native.parse_tile(pai))


def kind34_to_mjai(kind: int) -> str:
    if not 0 <= kind < 34:
        raise ValueError(f"tile34 out of 0..33 range: {kind}")
    return MJAI_TILES_34[kind]


def tids_to_counts34(tids: list[int] | np.ndarray) -> np.ndarray:
    counts = np.zeros(34, dtype=np.uint8)
    for tid in tids:
        t = int(tid)
        if not 0 <= t < 136:
            raise ValueError(f"tile id out of 0..135 range: {t}")
        counts[t // 4] += 1
    return counts


def mpsz_to_tids(text: str) -> list[int]:
    tiles, _ = _native.parse_hand(text)
    return [int(t) for t in tiles]


def mpsz_to_counts34(text: str) -> np.ndarray:
    return tids_to_counts34(mpsz_to_tids(text))


def counts34_to_mpsz(counts: np.ndarray | list[int], aka: tuple[bool, bool, bool] = (False, False, False)) -> str:
    parts: list[str] = []
    suits = ("m", "p", "s", "z")
    ranges = ((0, 9), (9, 18), (18, 27), (27, 34))
    for s_idx, (lo, hi) in enumerate(ranges):
        digits: list[str] = []
        used_red = False
        for k in range(lo, hi):
            c = int(counts[k])
            if c <= 0:
                continue
            rank = k - lo + 1
            for _ in range(c):
                if s_idx < 3 and rank == 5 and aka[s_idx] and not used_red:
                    digits.append("0")
                    used_red = True
                else:
                    digits.append(str(rank))
        if digits:
            parts.append("".join(digits) + suits[s_idx])
    return "".join(parts)


__all__ = [
    "AKA_5M_TID",
    "AKA_5P_TID",
    "AKA_5S_TID",
    "counts34_to_mpsz",
    "kind34_to_mjai",
    "mjai_to_tid",
    "mpsz_to_counts34",
    "mpsz_to_tids",
    "tid_to_34",
    "tid_to_mjai",
    "tids_to_counts34",
]
