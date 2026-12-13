"""Four-quadrant (四象) Mahjong playing-style analysis for Bakkai AI Arena.

Aligned with the Bakkai replay reviewer's 4-guardian taxonomy (`青龙 / 白虎 / 朱雀 / 玄武`)
across two orthogonal axes and four explicit dimensions:

- Horizontal axis `x` (门清 Menzen `-1` <-> 副露 Furo `+1`)
- Vertical axis   `y` (防守 Defense `-1` <-> 进攻 Attack `+1`)

Four quadrants:
- `x >= 0, y >= 0` (`open_attack`):    `open_speed`    · 副露速攻 · **青龙** (`dragon`)
- `x >= 0, y <  0` (`open_defense`):   `balanced`      · 鸣牌控局 · **朱雀** (`phoenix`)
- `x <  0, y >= 0` (`menzen_attack`):  `riichi_attack` · 立直强攻 · **白虎** (`tiger`)
- `x <  0, y <  0` (`menzen_defense`): `menzen_power`  · 门清重炮 · **玄武** (`tortoise`)

Evaluated over each bot's most recent `STYLE_WINDOW_MATCHES = 300` matches per arena mode
(`yonma` / `sanma`), with mode-specific baselines and empirical-Bayes smoothing for small samples.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Iterable

from ..bkr import BkrReplay

try:
    import orjson as _orjson
except Exception:  # pragma: no cover - optional fast JSON serializer
    _orjson = None  # type: ignore[assignment]

try:
    from .._native import (
        extract_match_analytics_bkr as _native_extract_analytics_bkr,
        extract_match_analytics_mjai as _native_extract_analytics_mjai,
    )
except Exception:  # pragma: no cover - standalone import without compiled extension
    _native_extract_analytics_bkr = None
    _native_extract_analytics_mjai = None

STYLE_WINDOW_MATCHES = 300
MIN_STYLE_KYOKUS = 3
MIN_STYLE_DISCARDS = 24
PROVISIONAL_MATCH_THRESHOLD = 30


@dataclass(frozen=True)
class _ModeStyleBaseline:
    furo: float
    furo_std: float
    reach: float
    reach_std: float
    agari: float
    agari_std: float
    dealin: float
    dealin_std: float
    push: float
    push_std: float
    avg_pts: float


# Yonma baseline calibrated directly to the Bakkai reviewer's 42-pro M-League career stats
# (`mleague_db.py`) and causal live-game prototypes (`replay.py`).
# Sanma baseline accounts for 3-player higher agari/riichi frequencies and no Chi calls
# (Kita / nukidora does not open a closed hand).
_MODE_BASELINES: dict[str, _ModeStyleBaseline] = {
    "yonma": _ModeStyleBaseline(
        furo=0.235,
        furo_std=0.046,
        reach=0.220,
        reach_std=0.020,
        agari=0.200,
        agari_std=0.015,
        dealin=0.110,
        dealin_std=0.0123,
        push=0.335,
        push_std=0.050,
        avg_pts=6600.0,
    ),
    "sanma": _ModeStyleBaseline(
        furo=0.215,
        furo_std=0.050,
        reach=0.260,
        reach_std=0.035,
        agari=0.280,
        agari_std=0.030,
        dealin=0.125,
        dealin_std=0.020,
        push=0.350,
        push_std=0.060,
        avg_pts=8500.0,
    ),
}

STYLE_QUADRANT_SPECS: dict[str, dict[str, Any]] = {
    "open_attack": {
        "quadrant": "open_attack",
        "archetype": "open_speed",
        "label": "副露速攻",
        "guardian": "青龙",
        "guardianKey": "dragon",
        "tone": "style-dragon",
        "axes": {"openness": "furo", "aggression": "attack"},
        "axisLabels": ["副露", "进攻"],
    },
    "open_defense": {
        "quadrant": "open_defense",
        "archetype": "balanced",
        "label": "鸣牌控局",
        "guardian": "朱雀",
        "guardianKey": "phoenix",
        "tone": "style-phoenix",
        "axes": {"openness": "furo", "aggression": "defense"},
        "axisLabels": ["副露", "防守"],
    },
    "menzen_attack": {
        "quadrant": "menzen_attack",
        "archetype": "riichi_attack",
        "label": "立直强攻",
        "guardian": "白虎",
        "guardianKey": "tiger",
        "tone": "style-tiger",
        "axes": {"openness": "menzen", "aggression": "attack"},
        "axisLabels": ["门清", "进攻"],
    },
    "menzen_defense": {
        "quadrant": "menzen_defense",
        "archetype": "menzen_power",
        "label": "门清重炮",
        "guardian": "玄武",
        "guardianKey": "tortoise",
        "tone": "style-tortoise",
        "axes": {"openness": "menzen", "aggression": "defense"},
        "axisLabels": ["门清", "防守"],
    },
}

_OBSERVING_SPEC: dict[str, Any] = {
    "quadrant": None,
    "archetype": "observing",
    "label": "风格观察中",
    "guardian": None,
    "guardianKey": None,
    "tone": "style-observing",
}


@dataclass(frozen=True)
class StyleAxisScale:
    """Linear coordinate mapping for the 4-quadrant style scatter (`x = furoRate`, `y = dealinRate`)."""

    x_center: float
    x_half_span: float
    y_center: float
    y_half_span: float
    pool_size: int = 0
    dynamic: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": {
                "metric": "furoRate",
                "min": round(max(0.0, self.x_center - self.x_half_span), 4),
                "center": round(self.x_center, 4),
                "max": round(min(1.0, self.x_center + self.x_half_span), 4),
            },
            "y": {
                "metric": "dealinRate",
                "min": round(max(0.0, self.y_center - self.y_half_span), 4),
                "center": round(self.y_center, 4),
                "max": round(min(1.0, self.y_center + self.y_half_span), 4),
            },
            "poolSize": int(self.pool_size),
            "dynamic": bool(self.dynamic),
        }


_MIN_STYLE_HALF_SPAN_X = 0.04
_MIN_STYLE_HALF_SPAN_Y = 0.015


def default_style_axis_scale(mode: str = "yonma") -> StyleAxisScale:
    """Fallback static `(furoRate, dealinRate)` axis scale when fewer than 2 active bots exist."""
    norm_mode = "sanma" if str(mode).strip().lower() == "sanma" else "yonma"
    ref = _MODE_BASELINES[norm_mode]
    return StyleAxisScale(
        x_center=ref.furo,
        x_half_span=max(_MIN_STYLE_HALF_SPAN_X, ref.furo_std * 2.5),
        y_center=ref.dealin,
        y_half_span=max(_MIN_STYLE_HALF_SPAN_Y, ref.dealin_std * 2.5),
        pool_size=0,
        dynamic=False,
    )


def compute_style_axis_scale(
    pool_rates: Iterable[tuple[float, float]],
    *,
    mode: str = "yonma",
) -> StyleAxisScale:
    """Center `(furoRate, dealinRate)` on the active mode pool mean with a symmetric linear half-span.

    For pools of 5+ bots, half-spans cap extreme single-bot outliers at `3.2 * std` so one degenerate
    bot cannot collapse the rest of the leaderboard toward the crosshairs.
    """
    pts = [(float(fx), float(dy)) for fx, dy in pool_rates if math.isfinite(fx) and math.isfinite(dy)]
    if len(pts) < 2:
        return default_style_axis_scale(mode)

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)

    def _span(vals: list[float], center: float, floor: float) -> float:
        max_dev = max(abs(v - center) for v in vals)
        if len(vals) >= 5:
            std = math.sqrt(sum((v - center) ** 2 for v in vals) / len(vals))
            if std > 1e-6:
                max_dev = min(max_dev, 3.2 * std)
        return max(floor, max_dev * 1.10)

    return StyleAxisScale(
        x_center=cx,
        x_half_span=_span(xs, cx, _MIN_STYLE_HALF_SPAN_X),
        y_center=cy,
        y_half_span=_span(ys, cy, _MIN_STYLE_HALF_SPAN_Y),
        pool_size=len(pts),
        dynamic=True,
    )


def style_quadrant_schema() -> dict[str, Any]:
    """Return machine-readable metadata for the 4-quadrant / 4-guardian taxonomy."""
    return {
        "windowMatches": STYLE_WINDOW_MATCHES,
        "axes": {
            "x": {
                "key": "openness",
                "metric": "furoRate",
                "negative": {"key": "menzen", "label": "门清"},
                "positive": {"key": "furo", "label": "副露"},
            },
            "y": {
                "key": "aggression",
                "metric": "dealinRate",
                "negative": {"key": "defense", "label": "防守"},
                "positive": {"key": "attack", "label": "进攻"},
            },
        },
        "quadrants": [dict(spec) for spec in STYLE_QUADRANT_SPECS.values()],
    }


_HONOR_NUM_TO_LETTER = {
    "1z": "E",
    "2z": "S",
    "3z": "W",
    "4z": "N",
    "5z": "P",
    "6z": "F",
    "7z": "C",
}
_NEXT_WIND = {"E": "S", "S": "W", "W": "N", "N": "E"}
_NEXT_DRAGON = {"P": "F", "F": "C", "C": "P"}


def _is_red_five(pai: Any) -> bool:
    s = str(pai or "").strip()
    return s in ("5mr", "5pr", "5sr", "0m", "0p", "0s")


def _tile_kind_34(pai: Any) -> str:
    s = str(pai or "").strip()
    if len(s) == 3 and s[2] == "r":
        s = s[:2]
    if len(s) == 2 and s[0] == "0" and s[1] in ("m", "p", "s"):
        return f"5{s[1]}"
    return _HONOR_NUM_TO_LETTER.get(s, s)


def _dora_from_indicator(indicator: Any, num_players: int = 4) -> str:
    k = _tile_kind_34(indicator)
    if len(k) == 2 and k[1] in ("m", "p", "s") and "1" <= k[0] <= "9":
        n = int(k[0])
        if num_players == 3 and k[1] == "m" and n == 1:
            return "9m"
        return f"{(n % 9) + 1}{k[1]}"
    if k in _NEXT_WIND:
        return _NEXT_WIND[k]
    if k in _NEXT_DRAGON:
        return _NEXT_DRAGON[k]
    return ""


def _ranks_from_scores(scores: list[int]) -> list[int]:
    order = sorted(range(len(scores)), key=lambda s: (-int(scores[s]), s))
    out = [len(scores)] * len(scores)
    for rk, seat_idx in enumerate(order, start=1):
        out[seat_idx] = rk
    return out


EXTENDED_STYLE_COLUMNS: tuple[str, ...] = (
    "tenpai_kyokus",
    "mangan_wins",
    "tsumo_wins",
    "dama_wins",
    "riichi_wins",
    "open_wins",
    "win_turn_sum",
    "riichi_turn_sum",
    "first_riichi",
    "ryukyoku_kyokus",
    "ryukyoku_tenpai",
    "deal_in_after_riichi",
    "deal_in_while_open",
    "max_win_pts",
    "haneman_wins",
    "yakuman_wins",
    "chi_count",
    "pon_count",
    "kan_count",
    "open_win_pts_sum",
    "riichi_win_pts_sum",
    "chase_riichi",
    "riichi_battles",
    "riichi_battle_wins",
    "push_deal_ins",
    "oras_games",
    "oras_rank_ups",
    "tsumo_hit_count",
    "tsumo_hit_pts_sum",
    "oya_kyokus",
    "oya_wins",
    "haipai_dora_sum",
    "haipai_dora3_plus",
    "ippatsu_wins",
    "ippatsu_tsumo_wins",
    "ura_eligible_wins",
    "ura_hit_wins",
    "ura_dora_sum",
    "v3_kyokus",
    "haipai_shanten_sum",
    "good_haipai_count",
    "bad_haipai_count",
    "draw_eff_trials",
    "draw_eff_hits",
    "draw_eff_exp_x10000",
    "shanten_eval_discards",
    "shanten_backtracks",
    "six_block_kyokus",
    "six_block_kept",
    "tenpai_shape_samples",
    "good_wait_tenpai",
    "yaku_tenpai_kyokus",
    "dama_tenpai_kyokus",
    "dama_to_riichi_kyokus",
    "yaku_eval_wins",
    "pinfu_wins",
    "tanpin_wins",
    "musuji_pushes",
    "musuji_deal_ins",
    "riichi_battle_exp_wins_x10000",
)


@dataclass
class MatchSeatStyleStats:
    """Per-match, per-seat raw behavior counters extracted causally from MJAI events."""

    kyokus: int = 0
    discards: int = 0
    tedashi: int = 0
    open_hands: int = 0
    open_melds: int = 0
    riichi: int = 0
    facing_riichi: int = 0
    pushes: int = 0
    folds: int = 0
    wins: int = 0
    win_pts_sum: int = 0
    deal_ins: int = 0
    deal_in_pts_sum: int = 0
    tenpai_kyokus: int = 0
    mangan_wins: int = 0
    tsumo_wins: int = 0
    dama_wins: int = 0
    riichi_wins: int = 0
    open_wins: int = 0
    win_turn_sum: int = 0
    riichi_turn_sum: int = 0
    first_riichi: int = 0
    ryukyoku_kyokus: int = 0
    ryukyoku_tenpai: int = 0
    deal_in_after_riichi: int = 0
    deal_in_while_open: int = 0
    max_win_pts: int = 0
    haneman_wins: int = 0
    yakuman_wins: int = 0
    chi_count: int = 0
    pon_count: int = 0
    kan_count: int = 0
    open_win_pts_sum: int = 0
    riichi_win_pts_sum: int = 0
    chase_riichi: int = 0
    riichi_battles: int = 0
    riichi_battle_wins: int = 0
    push_deal_ins: int = 0
    oras_games: int = 0
    oras_rank_ups: int = 0
    tsumo_hit_count: int = 0
    tsumo_hit_pts_sum: int = 0
    oya_kyokus: int = 0
    oya_wins: int = 0
    haipai_dora_sum: int = 0
    haipai_dora3_plus: int = 0
    ippatsu_wins: int = 0
    ippatsu_tsumo_wins: int = 0
    ura_eligible_wins: int = 0
    ura_hit_wins: int = 0
    ura_dora_sum: int = 0
    v3_kyokus: int = 0
    haipai_shanten_sum: int = 0
    good_haipai_count: int = 0
    bad_haipai_count: int = 0
    draw_eff_trials: int = 0
    draw_eff_hits: int = 0
    draw_eff_exp_x10000: int = 0
    shanten_eval_discards: int = 0
    shanten_backtracks: int = 0
    six_block_kyokus: int = 0
    six_block_kept: int = 0
    tenpai_shape_samples: int = 0
    good_wait_tenpai: int = 0
    yaku_tenpai_kyokus: int = 0
    dama_tenpai_kyokus: int = 0
    dama_to_riichi_kyokus: int = 0
    yaku_eval_wins: int = 0
    pinfu_wins: int = 0
    tanpin_wins: int = 0
    musuji_pushes: int = 0
    musuji_deal_ins: int = 0
    riichi_battle_exp_wins_x10000: int = 0

    def add_inplace(self, other: MatchSeatStyleStats) -> None:
        for fname in _STYLE_STAT_SUM_FIELDS:
            setattr(self, fname, getattr(self, fname) + getattr(other, fname))
        if other.max_win_pts > self.max_win_pts:
            self.max_win_pts = other.max_win_pts

    def to_raw_dict(self) -> dict[str, int]:
        return {fname: int(getattr(self, fname)) for fname in ALL_STYLE_COLUMNS}

    @classmethod
    def from_raw_dict(cls, raw: dict[str, Any]) -> MatchSeatStyleStats:
        return cls(**{fname: int(raw.get(fname) or 0) for fname in ALL_STYLE_COLUMNS})

    def to_dict(self) -> dict[str, int]:
        def _camel(name: str) -> str:
            parts = name.split("_")
            return parts[0] + "".join(p.capitalize() for p in parts[1:])

        return {_camel(fname): int(getattr(self, fname)) for fname in ALL_STYLE_COLUMNS}


ALL_STYLE_COLUMNS: tuple[str, ...] = (
    "kyokus",
    "discards",
    "tedashi",
    "open_hands",
    "open_melds",
    "riichi",
    "facing_riichi",
    "pushes",
    "folds",
    "wins",
    "win_pts_sum",
    "deal_ins",
    "deal_in_pts_sum",
    *EXTENDED_STYLE_COLUMNS,
)
_STYLE_STAT_SUM_FIELDS: tuple[str, ...] = tuple(c for c in ALL_STYLE_COLUMNS if c != "max_win_pts")


def wilson_ci95(wins: float, total: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return ``(rate, ci_low, ci_high)`` in ``[0.0, 1.0]`` using the 95% Wilson score interval."""
    n = int(total)
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = max(0.0, min(1.0, float(wins) / n))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def summarize_matchup_metrics(stats: MatchSeatStyleStats, matches_count: int) -> dict[str, Any]:
    """Compute human-facing head-to-head comparison metrics (progression, value, attack-defense index)."""
    k = max(0, int(stats.kyokus))
    wins = max(0, int(stats.wins))
    win_pts = max(0, int(stats.win_pts_sum))
    di = max(0, int(stats.deal_ins))
    di_pts = max(0, int(stats.deal_in_pts_sum))
    oh = max(0, min(k, int(stats.open_hands))) if k > 0 else max(0, int(stats.open_hands))
    rch = max(0, int(stats.riichi))
    tp = max(0, min(k, int(stats.tenpai_kyokus))) if k > 0 else max(0, int(stats.tenpai_kyokus))
    mg = max(0, min(wins, int(stats.mangan_wins))) if wins > 0 else 0
    fr = max(0, int(stats.facing_riichi))
    psh = max(0, min(fr, int(stats.pushes))) if fr > 0 else 0
    fld = max(0, min(fr, int(stats.folds))) if fr > 0 else 0

    furo_rate = round(oh / k, 4) if k > 0 else None
    reach_rate = round(rch / k, 4) if k > 0 else None
    tenpai_rate = round(tp / k, 4) if k > 0 else None
    agari_rate = round(wins / k, 4) if k > 0 else None
    dealin_rate = round(di / k, 4) if k > 0 else None
    push_rate = round(psh / fr, 4) if fr > 0 else None
    fold_rate = round(fld / fr, 4) if fr > 0 else None
    avg_win_pts = int(round(win_pts / wins)) if wins > 0 else None
    avg_dealin_pts = int(round(di_pts / di)) if di > 0 else None
    mangan_rate = round(mg / wins, 4) if wins > 0 else None
    if k > 0:
        exp_gain = win_pts / k
        exp_loss = di_pts / k
        ad_index: int | None = int(round(exp_gain - exp_loss))
    else:
        ad_index = None

    return {
        "matches": max(0, int(matches_count)),
        "kyokus": k,
        "wins": wins,
        "dealIns": di,
        "openHands": oh,
        "riichi": rch,
        "tenpaiKyokus": tp,
        "manganWins": mg,
        "facingRiichi": fr,
        "pushes": psh,
        "folds": fld,
        "furoRate": furo_rate,
        "reachRate": reach_rate,
        "tenpaiRate": tenpai_rate,
        "agariRate": agari_rate,
        "dealinRate": dealin_rate,
        "pushRate": push_rate,
        "foldRate": fold_rate,
        "avgWinPts": avg_win_pts,
        "avgDealinPts": avg_dealin_pts,
        "manganRate": mangan_rate,
        "attackDefenseIndex": ad_index,
    }


def summarize_career_stats(
    stats: MatchSeatStyleStats,
    *,
    matches_analyzed: int,
    total_games: int,
    last_place_rate: float | None,
    tobi_count: int,
) -> dict[str, Any]:
    """Compute categorized Attack / Defense / Speed career telemetry for a bot's profile."""
    k = max(0, int(stats.kyokus))
    disc = max(0, int(stats.discards))
    ted = max(0, int(stats.tedashi))
    oh = max(0, min(k, int(stats.open_hands))) if k > 0 else max(0, int(stats.open_hands))
    rch = max(0, int(stats.riichi))
    fr = max(0, int(stats.facing_riichi))
    psh = max(0, min(fr, int(stats.pushes))) if fr > 0 else 0
    fld = max(0, min(fr, int(stats.folds))) if fr > 0 else 0
    wins = max(0, int(stats.wins))
    win_pts = max(0, int(stats.win_pts_sum))
    di = max(0, int(stats.deal_ins))
    di_pts = max(0, int(stats.deal_in_pts_sum))
    rk_k = max(0, int(stats.ryukyoku_kyokus))
    rk_tp = max(0, min(rk_k, int(stats.ryukyoku_tenpai))) if rk_k > 0 else 0
    g_tot = max(0, int(total_games))
    m_cnt = max(0, int(matches_analyzed))
    tobi_denom = g_tot if g_tot > 0 else m_cnt
    has_v2 = (stats.haipai_dora_sum > 0) or (stats.oya_kyokus > 0) or (stats.tsumo_hit_count > 0)
    v3k = max(0, int(stats.v3_kyokus))
    has_v3 = v3k > 0
    rb = max(0, int(stats.riichi_battles))
    rb_exp_rate = (
        round((stats.riichi_battle_exp_wins_x10000 / 10_000.0) / rb, 4)
        if rb > 0 and has_v3 and stats.riichi_battle_exp_wins_x10000 > 0
        else None
    )
    rb_act_rate = round(stats.riichi_battle_wins / rb, 4) if rb > 0 else None
    rb_luck = (
        round((rb_act_rate - rb_exp_rate) * 100.0, 1)
        if rb_act_rate is not None and rb_exp_rate is not None
        else None
    )

    return {
        "matchesAnalyzed": m_cnt,
        "kyokus": k,
        "wins": wins,
        "dealIns": di,
        "riichi": rch,
        "openHands": oh,
        "ryukyokuKyokus": rk_k,
        "tobiCount": max(0, int(tobi_count)),
        "hanemanWins": max(0, int(stats.haneman_wins)),
        "yakumanWins": max(0, int(stats.yakuman_wins)),
        "attack": {
            "agariRate": round(wins / k, 4) if k > 0 else None,
            "avgWinPts": int(round(win_pts / wins)) if wins > 0 else None,
            "riichiRate": round(rch / k, 4) if k > 0 else None,
            "tsumoRate": round(stats.tsumo_wins / wins, 4) if wins > 0 else None,
            "damaRate": round(stats.dama_wins / wins, 4) if wins > 0 else None,
            "damaTenpaiRate": round(stats.dama_tenpai_kyokus / stats.yaku_tenpai_kyokus, 4)
            if stats.yaku_tenpai_kyokus > 0
            else None,
            "damaToRiichiRate": round(stats.dama_to_riichi_kyokus / stats.dama_tenpai_kyokus, 4)
            if stats.dama_tenpai_kyokus > 0
            else None,
            "riichiWinRate": round(stats.riichi_wins / rch, 4) if rch > 0 else None,
            "avgRiichiWinPts": int(round(stats.riichi_win_pts_sum / stats.riichi_wins))
            if stats.riichi_wins > 0 and stats.riichi_win_pts_sum > 0
            else None,
            "riichiBattleWinRate": rb_act_rate,
            "riichiBattleExpectedWinRate": rb_exp_rate,
            "chaseRiichiRate": round(stats.chase_riichi / rch, 4) if rch > 0 and has_v2 else None,
            "goodWaitRate": round(stats.good_wait_tenpai / stats.tenpai_shape_samples, 4)
            if stats.tenpai_shape_samples > 0
            else None,
            "pinfuRate": round(stats.pinfu_wins / stats.yaku_eval_wins, 4)
            if stats.yaku_eval_wins > 0
            else None,
            "tanpinRate": round(stats.tanpin_wins / stats.yaku_eval_wins, 4)
            if stats.yaku_eval_wins > 0
            else None,
            "manganRate": round(stats.mangan_wins / wins, 4) if wins > 0 else None,
            "oyaWinRate": round(stats.oya_wins / stats.oya_kyokus, 4) if stats.oya_kyokus > 0 else None,
            "maxWinPts": int(stats.max_win_pts) if stats.max_win_pts > 0 else None,
            "attackDefenseIndex": int(round((win_pts - di_pts) / k)) if k > 0 else None,
        },
        "defense": {
            "dealinRate": round(di / k, 4) if k > 0 else None,
            "avgDealinPts": int(round(di_pts / di)) if di > 0 else None,
            "avoidLastRate": round(max(0.0, 1.0 - float(last_place_rate)), 4)
            if (g_tot > 0 and last_place_rate is not None)
            else None,
            "foldRate": round(fld / fr, 4) if fr > 0 else None,
            "pushRate": round(psh / fr, 4) if fr > 0 else None,
            "pushDealinRate": round(stats.push_deal_ins / psh, 4)
            if psh > 0 and has_v2
            else None,
            "musujiPushRate": round(stats.musuji_pushes / fr, 4) if fr > 0 and has_v3 else None,
            "musujiPushDealinRate": round(stats.musuji_deal_ins / stats.musuji_pushes, 4)
            if stats.musuji_pushes > 0 and has_v3
            else None,
            "dealinWhileOpenRate": round(stats.deal_in_while_open / oh, 4) if oh > 0 else None,
            "ryukyokuRate": round(rk_k / k, 4) if k > 0 else None,
            "dealinAfterRiichiRate": round(stats.deal_in_after_riichi / rch, 4) if rch > 0 else None,
            "tsumoHitRate": round(stats.tsumo_hit_count / k, 4)
            if k > 0 and has_v2
            else None,
            "avgTsumoHitPts": int(round(stats.tsumo_hit_pts_sum / stats.tsumo_hit_count))
            if stats.tsumo_hit_count > 0
            else None,
            "tobiRate": round(max(0, int(tobi_count)) / tobi_denom, 4) if tobi_denom > 0 else None,
        },
        "speed": {
            "avgWinTurn": round(stats.win_turn_sum / wins, 2) if wins > 0 and stats.win_turn_sum > 0 else None,
            "avgRiichiTurn": round(stats.riichi_turn_sum / rch, 2) if rch > 0 and stats.riichi_turn_sum > 0 else None,
            "firstRiichiRate": round(stats.first_riichi / rch, 4) if rch > 0 else None,
            "furoRate": round(oh / k, 4) if k > 0 else None,
            "openWinRate": round(stats.open_wins / oh, 4) if oh > 0 else None,
            "avgOpenWinPts": int(round(stats.open_win_pts_sum / stats.open_wins))
            if stats.open_wins > 0 and stats.open_win_pts_sum > 0
            else None,
            "meldsPerKyoku": round(stats.open_melds / k, 2) if k > 0 else None,
            "chiRate": round(stats.chi_count / k, 4) if k > 0 and has_v2 else None,
            "ponRate": round(stats.pon_count / k, 4) if k > 0 and has_v2 else None,
            "kanRate": round(stats.kan_count / k, 4) if k > 0 and has_v2 else None,
            "menzenRate": round(max(0.0, 1.0 - oh / k), 4) if k > 0 else None,
            "shantenBacktrackRate": round(stats.shanten_backtracks / stats.shanten_eval_discards, 4)
            if stats.shanten_eval_discards > 0
            else None,
            "sixBlockRate": round(stats.six_block_kept / stats.six_block_kyokus, 4)
            if stats.six_block_kyokus > 0
            else None,
            "tenpaiRate": round(stats.tenpai_kyokus / k, 4) if k > 0 and has_v3 else None,
            "ryukyokuTenpaiRate": round(rk_tp / rk_k, 4) if rk_k > 0 else None,
            "orasRankUpRate": round(stats.oras_rank_ups / stats.oras_games, 4)
            if stats.oras_games > 0
            else None,
            "tedashiRate": round(ted / disc, 4) if disc > 0 else None,
            "tsumogiriRate": round(max(0, disc - ted) / disc, 4) if disc > 0 else None,
        },
        "luck": {
            "avgHaipaiShanten": round(stats.haipai_shanten_sum / v3k, 2) if has_v3 else None,
            "goodHaipaiRate": round(stats.good_haipai_count / v3k, 4) if has_v3 else None,
            "badHaipaiRate": round(stats.bad_haipai_count / v3k, 4) if has_v3 else None,
            "avgHaipaiDora": round(stats.haipai_dora_sum / k, 2) if k > 0 and has_v2 else None,
            "haipaiDoraBurstRate": round(stats.haipai_dora3_plus / k, 4) if k > 0 and has_v2 else None,
            "drawEfficiencyRatio": round(stats.draw_eff_hits / (stats.draw_eff_exp_x10000 / 10_000.0), 2)
            if stats.draw_eff_trials > 0 and stats.draw_eff_exp_x10000 > 0
            else None,
            "ippatsuRate": round(stats.ippatsu_wins / rch, 4)
            if rch > 0 and has_v2
            else None,
            "ippatsuTsumoRate": round(stats.ippatsu_tsumo_wins / rch, 4)
            if rch > 0 and has_v2
            else None,
            "uraHitRate": round(stats.ura_hit_wins / stats.ura_eligible_wins, 4)
            if stats.ura_eligible_wins > 0
            else None,
            "avgUraDora": round(stats.ura_dora_sum / stats.ura_hit_wins, 2)
            if stats.ura_hit_wins > 0
            else None,
            "riichiBattleLuck": rb_luck,
            "hanemanCount": max(0, int(stats.haneman_wins)) if k > 0 else None,
            "yakumanCount": max(0, int(stats.yakuman_wins)) if k > 0 else None,
        },
    }


# Metric ranking orientation for career telemetry: True = lower value ranks #1 (better/faster).
CAREER_STAT_LOWER_IS_BETTER: dict[str, bool] = {
    "avgRank": True,
    "dealinRate": True,
    "avgDealinPts": True,
    "dealinAfterRiichiRate": True,
    "dealinWhileOpenRate": True,
    "pushDealinRate": True,
    "musujiPushDealinRate": True,
    "tsumoHitRate": True,
    "avgTsumoHitPts": True,
    "tobiRate": True,
    "avgWinTurn": True,
    "avgRiichiTurn": True,
    "avgHaipaiShanten": True,
    "badHaipaiRate": True,
}


RANKING_CATEGORIES: tuple[dict[str, Any], ...] = (
    {
        "id": "placement",
        "defaultTop": 5,
        "metrics": ("avgRank", "top1Rate", "top1Count", "maxMatchScore", "avoidLastRate", "top2Rate"),
    },
    {
        "id": "hand",
        "defaultTop": 3,
        "metrics": (
            "agariRate",
            "tsumoRate",
            "avgWinPts",
            "avgRiichiTurn",
            "goodWaitRate",
            "pinfuRate",
            "tanpinRate",
            "shantenBacktrackRate",
            "sixBlockRate",
            "manganRate",
            "avgRiichiWinPts",
            "avgWinTurn",
            "maxWinPts",
            "hanemanCount",
            "yakumanCount",
        ),
    },
    {
        "id": "calling",
        "defaultTop": 3,
        "metrics": (
            "furoRate",
            "openWinRate",
            "avgOpenWinPts",
            "meldsPerKyoku",
            "chiRate",
            "ponRate",
            "kanRate",
            "dealinWhileOpenRate",
        ),
    },
    {
        "id": "pushfold",
        "defaultTop": 3,
        "metrics": (
            "riichiRate",
            "riichiWinRate",
            "riichiBattleWinRate",
            "riichiBattleExpectedWinRate",
            "firstRiichiRate",
            "chaseRiichiRate",
            "musujiPushRate",
            "musujiPushDealinRate",
            "damaTenpaiRate",
            "damaToRiichiRate",
            "orasRankUpRate",
            "pushRate",
            "foldRate",
            "pushDealinRate",
            "damaRate",
            "dealinRate",
            "avgDealinPts",
            "dealinAfterRiichiRate",
        ),
    },
    {
        "id": "control",
        "defaultTop": 3,
        "metrics": (
            "tenpaiRate",
            "ryukyokuRate",
            "ryukyokuTenpaiRate",
            "tsumogiriRate",
            "oyaWinRate",
            "tobiRate",
            "attackDefenseIndex",
        ),
    },
    {
        "id": "luck",
        "defaultTop": 3,
        "metrics": (
            "overallLuckScore",
            "luckAdjustedRankDelta",
            "haipaiLuckScore",
            "drawLuckScore",
            "avoidLuckScore",
            "avgHaipaiDora",
            "avgHaipaiShanten",
            "badHaipaiRate",
            "haipaiDoraBurstRate",
            "goodHaipaiRate",
            "drawEfficiencyRatio",
            "ippatsuRate",
            "uraHitRate",
            "avgUraDora",
            "ippatsuTsumoRate",
            "tsumoHitRate",
            "avgTsumoHitPts",
            "riichiBattleLuck",
        ),
    },
)


RANKING_METRICS: dict[str, dict[str, Any]] = {
    # Placement
    "avgRank": {"category": "placement", "fmt": "rank", "lowerIsBetter": True, "sampleUnit": "games"},
    "top1Rate": {"category": "placement", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "games"},
    "top1Count": {"category": "placement", "fmt": "count", "lowerIsBetter": False, "sampleUnit": "games"},
    "maxMatchScore": {"category": "placement", "fmt": "pts", "lowerIsBetter": False, "sampleUnit": "games"},
    "avoidLastRate": {"category": "placement", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "games"},
    "top2Rate": {"category": "placement", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "games"},
    # Hand crafting
    "agariRate": {"category": "hand", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "tsumoRate": {"category": "hand", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "wins"},
    "avgWinPts": {"category": "hand", "fmt": "pts", "lowerIsBetter": False, "sampleUnit": "wins"},
    "manganRate": {"category": "hand", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "wins"},
    "avgRiichiWinPts": {"category": "hand", "fmt": "pts", "lowerIsBetter": False, "sampleUnit": "riichiWins"},
    "avgWinTurn": {"category": "hand", "fmt": "turn", "lowerIsBetter": True, "sampleUnit": "wins"},
    "goodWaitRate": {"category": "hand", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "tenpai"},
    "pinfuRate": {"category": "hand", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "wins"},
    "tanpinRate": {"category": "hand", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "wins"},
    "shantenBacktrackRate": {"category": "hand", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "evalDiscards"},
    "sixBlockRate": {"category": "hand", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "blockKyokus"},
    "maxWinPts": {"category": "hand", "fmt": "pts", "lowerIsBetter": False, "sampleUnit": "wins"},
    "hanemanCount": {"category": "hand", "fmt": "count", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "yakumanCount": {"category": "hand", "fmt": "count", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    # Calling
    "furoRate": {"category": "calling", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "openWinRate": {"category": "calling", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "openHands"},
    "avgOpenWinPts": {"category": "calling", "fmt": "pts", "lowerIsBetter": False, "sampleUnit": "openWins"},
    "meldsPerKyoku": {"category": "calling", "fmt": "float2", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "chiRate": {"category": "calling", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "ponRate": {"category": "calling", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "kanRate": {"category": "calling", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "dealinWhileOpenRate": {"category": "calling", "fmt": "pct", "lowerIsBetter": True, "sampleUnit": "openHands"},
    # Push / Fold
    "riichiRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "riichiWinRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "riichi"},
    "riichiBattleWinRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "battles"},
    "riichiBattleExpectedWinRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "battles"},
    "firstRiichiRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "riichi"},
    "chaseRiichiRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "riichi"},
    "musujiPushRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "facingRiichi"},
    "musujiPushDealinRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": True, "sampleUnit": "musujiPushes"},
    "damaTenpaiRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "yakuTenpai"},
    "damaToRiichiRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "damaKyokus"},
    "pushRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "facingRiichi"},
    "foldRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "facingRiichi"},
    "pushDealinRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": True, "sampleUnit": "pushes"},
    "damaRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "wins"},
    "dealinRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": True, "sampleUnit": "kyokus"},
    "avgDealinPts": {"category": "pushfold", "fmt": "pts", "lowerIsBetter": True, "sampleUnit": "dealIns"},
    "dealinAfterRiichiRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": True, "sampleUnit": "riichi"},
    # Control
    "avgRiichiTurn": {"category": "hand", "fmt": "turn", "lowerIsBetter": True, "sampleUnit": "riichi"},
    "tenpaiRate": {"category": "control", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "ryukyokuRate": {"category": "control", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "ryukyokuTenpaiRate": {"category": "control", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "ryukyoku"},
    "tsumogiriRate": {"category": "control", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "discards"},
    "oyaWinRate": {"category": "control", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "oyaKyokus"},
    "orasRankUpRate": {"category": "pushfold", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "orasGames"},
    "tobiRate": {"category": "control", "fmt": "pct", "lowerIsBetter": True, "sampleUnit": "games"},
    "attackDefenseIndex": {"category": "control", "fmt": "pts_signed", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    # Luck
    "overallLuckScore": {"category": "luck", "fmt": "dev", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "luckAdjustedRankDelta": {"category": "luck", "fmt": "rank_signed", "lowerIsBetter": False, "sampleUnit": "games"},
    "haipaiLuckScore": {"category": "luck", "fmt": "dev", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "drawLuckScore": {"category": "luck", "fmt": "dev", "lowerIsBetter": False, "sampleUnit": "draws"},
    "avoidLuckScore": {"category": "luck", "fmt": "dev", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "avgHaipaiDora": {"category": "luck", "fmt": "dora", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "avgHaipaiShanten": {"category": "luck", "fmt": "float2", "lowerIsBetter": True, "sampleUnit": "kyokus"},
    "goodHaipaiRate": {"category": "luck", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "badHaipaiRate": {"category": "luck", "fmt": "pct", "lowerIsBetter": True, "sampleUnit": "kyokus"},
    "haipaiDoraBurstRate": {"category": "luck", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "kyokus"},
    "drawEfficiencyRatio": {"category": "luck", "fmt": "float2", "lowerIsBetter": False, "sampleUnit": "draws"},
    "ippatsuRate": {"category": "luck", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "riichi"},
    "ippatsuTsumoRate": {"category": "luck", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "riichi"},
    "uraHitRate": {"category": "luck", "fmt": "pct", "lowerIsBetter": False, "sampleUnit": "uraWins"},
    "avgUraDora": {"category": "luck", "fmt": "dora", "lowerIsBetter": False, "sampleUnit": "uraHits"},
    "tsumoHitRate": {"category": "luck", "fmt": "pct", "lowerIsBetter": True, "sampleUnit": "kyokus"},
    "avgTsumoHitPts": {"category": "luck", "fmt": "pts", "lowerIsBetter": True, "sampleUnit": "tsumoHits"},
    "riichiBattleLuck": {"category": "luck", "fmt": "pt_signed", "lowerIsBetter": False, "sampleUnit": "battles"},
}


def compute_flat_ranking_metrics(
    st: MatchSeatStyleStats,
    *,
    games: int,
    r1: int,
    r2: int,
    r3: int,
    r4: int,
    max_match_score: int | None,
    tobi_count: int,
    mode: str,
) -> tuple[dict[str, float | int | None], dict[str, int]]:
    """Return ``(values_by_metric, sample_size_by_metric)`` for one bot's aggregated counters."""
    g = max(0, int(games))
    is_sanma = mode == "sanma"
    last_cnt = r3 if is_sanma else r4
    rank_sum = r1 * 1 + r2 * 2 + r3 * 3 + (0 if is_sanma else r4 * 4)
    k = max(0, int(st.kyokus))
    disc = max(0, int(st.discards))
    ted = max(0, int(st.tedashi))
    oh = max(0, min(k, int(st.open_hands))) if k > 0 else 0
    rch = max(0, int(st.riichi))
    fr = max(0, int(st.facing_riichi))
    psh = max(0, min(fr, int(st.pushes))) if fr > 0 else 0
    fld = max(0, min(fr, int(st.folds))) if fr > 0 else 0
    wins = max(0, int(st.wins))
    di = max(0, int(st.deal_ins))
    rk_k = max(0, int(st.ryukyoku_kyokus))
    rk_tp = max(0, min(rk_k, int(st.ryukyoku_tenpai))) if rk_k > 0 else 0
    has_v2 = (st.haipai_dora_sum > 0) or (st.oya_kyokus > 0) or (st.tsumo_hit_count > 0)
    has_haipai = k > 0 and has_v2
    v3k = max(0, int(st.v3_kyokus))
    has_v3 = v3k > 0
    rb = max(0, int(st.riichi_battles))
    rb_act = round(st.riichi_battle_wins / rb, 4) if rb > 0 else None
    rb_exp = (
        round((st.riichi_battle_exp_wins_x10000 / 10_000.0) / rb, 4)
        if rb > 0 and has_v3 and st.riichi_battle_exp_wins_x10000 > 0
        else None
    )
    rb_luck = round((rb_act - rb_exp) * 100.0, 1) if rb_act is not None and rb_exp is not None else None

    vals: dict[str, float | int | None] = {
        "avgRank": round(rank_sum / g, 2) if g > 0 else None,
        "top1Rate": round(r1 / g, 4) if g > 0 else None,
        "top1Count": int(r1) if g > 0 else None,
        "maxMatchScore": int(max_match_score) if (g > 0 and max_match_score is not None) else None,
        "avoidLastRate": round(max(0.0, 1.0 - last_cnt / g), 4) if g > 0 else None,
        "top2Rate": round((r1 + r2) / g, 4) if g > 0 else None,
        "agariRate": round(wins / k, 4) if k > 0 else None,
        "tsumoRate": round(st.tsumo_wins / wins, 4) if wins > 0 else None,
        "avgWinPts": int(round(st.win_pts_sum / wins)) if wins > 0 else None,
        "manganRate": round(st.mangan_wins / wins, 4) if wins > 0 else None,
        "avgRiichiWinPts": int(round(st.riichi_win_pts_sum / st.riichi_wins))
        if st.riichi_wins > 0 and st.riichi_win_pts_sum > 0
        else None,
        "avgWinTurn": round(st.win_turn_sum / wins, 2) if wins > 0 and st.win_turn_sum > 0 else None,
        "goodWaitRate": round(st.good_wait_tenpai / st.tenpai_shape_samples, 4) if st.tenpai_shape_samples > 0 else None,
        "pinfuRate": round(st.pinfu_wins / st.yaku_eval_wins, 4) if st.yaku_eval_wins > 0 else None,
        "tanpinRate": round(st.tanpin_wins / st.yaku_eval_wins, 4) if st.yaku_eval_wins > 0 else None,
        "shantenBacktrackRate": round(st.shanten_backtracks / st.shanten_eval_discards, 4) if st.shanten_eval_discards > 0 else None,
        "sixBlockRate": round(st.six_block_kept / st.six_block_kyokus, 4) if st.six_block_kyokus > 0 else None,
        "maxWinPts": int(st.max_win_pts) if st.max_win_pts > 0 else None,
        "hanemanCount": int(st.haneman_wins) if k > 0 else None,
        "yakumanCount": int(st.yakuman_wins) if k > 0 else None,
        "furoRate": round(oh / k, 4) if k > 0 else None,
        "openWinRate": round(st.open_wins / oh, 4) if oh > 0 else None,
        "avgOpenWinPts": int(round(st.open_win_pts_sum / st.open_wins))
        if st.open_wins > 0 and st.open_win_pts_sum > 0
        else None,
        "meldsPerKyoku": round(st.open_melds / k, 2) if k > 0 else None,
        "chiRate": round(st.chi_count / k, 4) if k > 0 and has_v2 else None,
        "ponRate": round(st.pon_count / k, 4) if k > 0 and has_v2 else None,
        "kanRate": round(st.kan_count / k, 4) if k > 0 and has_v2 else None,
        "dealinWhileOpenRate": round(st.deal_in_while_open / oh, 4) if oh > 0 else None,
        "riichiRate": round(rch / k, 4) if k > 0 else None,
        "riichiWinRate": round(st.riichi_wins / rch, 4) if rch > 0 else None,
        "riichiBattleWinRate": rb_act,
        "riichiBattleExpectedWinRate": rb_exp,
        "firstRiichiRate": round(st.first_riichi / rch, 4) if rch > 0 else None,
        "chaseRiichiRate": round(st.chase_riichi / rch, 4) if rch > 0 and has_v2 else None,
        "musujiPushRate": round(st.musuji_pushes / fr, 4) if fr > 0 and has_v3 else None,
        "musujiPushDealinRate": round(st.musuji_deal_ins / st.musuji_pushes, 4) if st.musuji_pushes > 0 and has_v3 else None,
        "damaTenpaiRate": round(st.dama_tenpai_kyokus / st.yaku_tenpai_kyokus, 4) if st.yaku_tenpai_kyokus > 0 else None,
        "damaToRiichiRate": round(st.dama_to_riichi_kyokus / st.dama_tenpai_kyokus, 4) if st.dama_tenpai_kyokus > 0 else None,
        "pushRate": round(psh / fr, 4) if fr > 0 else None,
        "foldRate": round(fld / fr, 4) if fr > 0 else None,
        "pushDealinRate": round(st.push_deal_ins / psh, 4) if psh > 0 and has_v2 else None,
        "damaRate": round(st.dama_wins / wins, 4) if wins > 0 else None,
        "dealinRate": round(di / k, 4) if k > 0 else None,
        "avgDealinPts": int(round(st.deal_in_pts_sum / di)) if di > 0 else None,
        "dealinAfterRiichiRate": round(st.deal_in_after_riichi / rch, 4) if rch > 0 else None,
        "avgRiichiTurn": round(st.riichi_turn_sum / rch, 2) if rch > 0 and st.riichi_turn_sum > 0 else None,
        "tenpaiRate": round(st.tenpai_kyokus / k, 4) if k > 0 and has_v3 else None,
        "ryukyokuRate": round(rk_k / k, 4) if k > 0 else None,
        "ryukyokuTenpaiRate": round(rk_tp / rk_k, 4) if rk_k > 0 else None,
        "tsumogiriRate": round(max(0, disc - ted) / disc, 4) if disc > 0 else None,
        "oyaWinRate": round(st.oya_wins / st.oya_kyokus, 4) if st.oya_kyokus > 0 else None,
        "orasRankUpRate": round(st.oras_rank_ups / st.oras_games, 4) if st.oras_games > 0 else None,
        "tobiRate": round(max(0, int(tobi_count)) / g, 4) if g > 0 else None,
        "attackDefenseIndex": int(round((st.win_pts_sum - st.deal_in_pts_sum) / k)) if k > 0 else None,
        "avgHaipaiDora": round(st.haipai_dora_sum / k, 2) if has_haipai else None,
        "avgHaipaiShanten": round(st.haipai_shanten_sum / v3k, 2) if has_v3 else None,
        "goodHaipaiRate": round(st.good_haipai_count / v3k, 4) if has_v3 else None,
        "badHaipaiRate": round(st.bad_haipai_count / v3k, 4) if has_v3 else None,
        "haipaiDoraBurstRate": round(st.haipai_dora3_plus / k, 4) if has_haipai else None,
        "drawEfficiencyRatio": round(st.draw_eff_hits / (st.draw_eff_exp_x10000 / 10_000.0), 2)
        if st.draw_eff_trials > 0 and st.draw_eff_exp_x10000 > 0
        else None,
        "ippatsuRate": round(st.ippatsu_wins / rch, 4) if rch > 0 and has_v2 else None,
        "ippatsuTsumoRate": round(st.ippatsu_tsumo_wins / rch, 4) if rch > 0 and has_v2 else None,
        "uraHitRate": round(st.ura_hit_wins / st.ura_eligible_wins, 4) if st.ura_eligible_wins > 0 else None,
        "avgUraDora": round(st.ura_dora_sum / st.ura_hit_wins, 2) if st.ura_hit_wins > 0 else None,
        "tsumoHitRate": round(st.tsumo_hit_count / k, 4) if k > 0 and has_v2 else None,
        "avgTsumoHitPts": int(round(st.tsumo_hit_pts_sum / st.tsumo_hit_count)) if st.tsumo_hit_count > 0 else None,
        "riichiBattleLuck": rb_luck,
        "overallLuckScore": None,
        "luckAdjustedRankDelta": None,
        "haipaiLuckScore": None,
        "drawLuckScore": None,
        "avoidLuckScore": None,
    }
    samples: dict[str, int] = {
        "games": g,
        "kyokus": k,
        "wins": wins,
        "riichi": rch,
        "riichiWins": int(st.riichi_wins),
        "openHands": oh,
        "openWins": int(st.open_wins),
        "battles": rb,
        "facingRiichi": fr,
        "pushes": psh,
        "musujiPushes": int(st.musuji_pushes),
        "dealIns": di,
        "ryukyoku": rk_k,
        "discards": disc,
        "evalDiscards": int(st.shanten_eval_discards),
        "blockKyokus": int(st.six_block_kyokus),
        "tenpai": int(st.tenpai_shape_samples),
        "yakuTenpai": int(st.yaku_tenpai_kyokus),
        "damaKyokus": int(st.dama_tenpai_kyokus),
        "draws": int(st.draw_eff_trials) if st.draw_eff_trials > 0 else rch,
        "oyaKyokus": int(st.oya_kyokus),
        "orasGames": int(st.oras_games),
        "uraWins": int(st.ura_eligible_wins),
        "uraHits": int(st.ura_hit_wins),
        "tsumoHits": int(st.tsumo_hit_count),
    }
    return vals, samples


def attach_luck_deviation_scores(
    bot_values: dict[str, dict[str, float | int | None]],
    *,
    mode: str = "yonma",
) -> None:
    """Populate 50+10z deviation scores and shrunk-OLS luck-adjusted rank delta across eligible bots."""

    def _zmap(metric: str, *, invert: bool = False) -> dict[str, float]:
        pts = [(bid, float(v[metric])) for bid, v in bot_values.items() if v.get(metric) is not None]
        if len(pts) < 2:
            return {}
        mean = sum(x for _, x in pts) / len(pts)
        var = sum((x - mean) ** 2 for _, x in pts) / len(pts)
        std = math.sqrt(var)
        if std <= 1e-9:
            return {bid: 0.0 for bid, _ in pts}
        return {bid: ((mean - x) / std if invert else (x - mean) / std) for bid, x in pts}

    z_hdora = _zmap("avgHaipaiDora")
    z_hburst = _zmap("haipaiDoraBurstRate")
    z_hsh = _zmap("avgHaipaiShanten", invert=True)
    z_hgood = _zmap("goodHaipaiRate")
    z_hbad = _zmap("badHaipaiRate", invert=True)
    z_deff = _zmap("drawEfficiencyRatio")
    z_ipp = _zmap("ippatsuRate")
    z_ura = _zmap("uraHitRate")
    z_thit = _zmap("tsumoHitRate", invert=True)
    z_tpts = _zmap("avgTsumoHitPts", invert=True)
    z_rbl = _zmap("riichiBattleLuck")

    overall_zs: dict[str, float] = {}
    for bid, v in bot_values.items():
        hp_parts = [z[bid] for z in (z_hdora, z_hburst, z_hsh, z_hgood, z_hbad) if bid in z]
        dr_parts = [z[bid] for z in (z_deff, z_ipp, z_ura) if bid in z]
        av_parts = [z[bid] for z in (z_thit, z_tpts, z_rbl) if bid in z]
        hp_z = (sum(hp_parts) / len(hp_parts)) if hp_parts else None
        dr_z = (sum(dr_parts) / len(dr_parts)) if dr_parts else None
        av_z = (sum(av_parts) / len(av_parts)) if av_parts else None
        if hp_z is not None:
            v["haipaiLuckScore"] = round(50.0 + 10.0 * hp_z, 1)
        if dr_z is not None:
            v["drawLuckScore"] = round(50.0 + 10.0 * dr_z, 1)
        if av_z is not None:
            v["avoidLuckScore"] = round(50.0 + 10.0 * av_z, 1)
        all_parts = [x for x in (hp_z, dr_z, av_z) if x is not None]
        if all_parts:
            oz = sum(all_parts) / len(all_parts)
            overall_zs[bid] = oz
            v["overallLuckScore"] = round(50.0 + 10.0 * oz, 1)

    reg_pairs = [
        (overall_zs[bid], float(v["avgRank"]))
        for bid, v in bot_values.items()
        if bid in overall_zs and v.get("avgRank") is not None
    ]
    if len(reg_pairs) >= 2:
        zm = sum(z for z, _ in reg_pairs) / len(reg_pairs)
        rm = sum(r for _, r in reg_pairs) / len(reg_pairs)
        cov = sum((z - zm) * (r - rm) for z, r in reg_pairs)
        var = sum((z - zm) ** 2 for z, _ in reg_pairs)
        # Shrink empirical slope toward -0.08 rank per 1 SD luck so tiny rolling windows stay stable.
        slope = (cov + 20.0 * (-0.08)) / (var + 20.0)
        gain_per_sd = max(0.02, min(0.25, -slope))
        baseline = 2.0 if mode == "sanma" else 2.5
        for bid, oz in overall_zs.items():
            avg_r = bot_values[bid].get("avgRank")
            if avg_r is not None:
                luck_adjusted_rank = float(avg_r) + gain_per_sd * oz
                bot_values[bid]["luckAdjustedRankDelta"] = round(baseline - luck_adjusted_rank, 2)


def _serialize_mjai_jsonl(events: Iterable[dict[str, Any]]) -> str:
    if _orjson is not None:
        return b"\n".join(_orjson.dumps(ev) for ev in events if isinstance(ev, dict)).decode("utf-8")
    return "\n".join(
        json.dumps(ev, ensure_ascii=False, separators=(",", ":"))
        for ev in events
        if isinstance(ev, dict)
    )


def extract_match_analytics_from_mjai(
    events: Iterable[dict[str, Any]],
    *,
    num_players: int = 4,
) -> tuple[list[MatchSeatStyleStats], dict[tuple[int, int], tuple[int, int]]]:
    """Extract per-seat causal style tallies (using the compiled Rust `_native` operator when
    available, with a pure-Python fallback) plus directed Ron deal-in totals
    ``{(loser_seat, winner_seat): (count, pts_sum)}``.
    """
    np_cnt = 3 if int(num_players) == 3 else 4
    if _native_extract_analytics_mjai is not None:
        jsonl = _serialize_mjai_jsonl(events)
        if not jsonl:
            return [MatchSeatStyleStats() for _ in range(np_cnt)], {}
        raw_stats, raw_pairs = _native_extract_analytics_mjai(jsonl, np_cnt)
        stats_out = [MatchSeatStyleStats.from_raw_dict(r) for r in raw_stats]
        pairs_out = {(int(l), int(w)): (int(c), int(p)) for l, w, c, p in raw_pairs}
        return stats_out, pairs_out
    return _extract_match_analytics_from_mjai_py(events, num_players=np_cnt)


def _extract_match_analytics_from_mjai_py(
    events: Iterable[dict[str, Any]],
    *,
    num_players: int = 4,
) -> tuple[list[MatchSeatStyleStats], dict[tuple[int, int], tuple[int, int]]]:
    """Pure-Python fallback extractor used when the compiled Rust extension is unavailable."""
    np_cnt = 3 if int(num_players) == 3 else 4
    stats = [MatchSeatStyleStats() for _ in range(np_cnt)]
    pair_deal_ins: dict[tuple[int, int], list[int]] = {}

    oya = 0
    honba = 0
    kyotaku_pts = 0
    any_riichi_accepted = False
    discards_in_kyoku = [0] * np_cnt
    hand_opened = [False] * np_cnt
    riichi_abs = [False] * np_cnt
    riichi_declared = [False] * np_cnt
    riichi_active = [False] * np_cnt
    pending_reach_decl = [False] * np_cnt
    riichi_recorded = [False] * np_cnt
    tenpai_recorded = [False] * np_cnt
    ippatsu_eligible = [False] * np_cnt
    pending_kita_clear_ippatsu = False
    riichi_accepted_actors: set[int] = set()
    kyoku_winners: set[int] = set()
    seat_tiles: list[list[str]] = [[] for _ in range(np_cnt)]
    river_sets: list[set[str]] = [set() for _ in range(np_cnt)]
    passed_after_r: list[set[str]] = [set() for _ in range(np_cnt)]
    last_discard_actor: int = -1
    last_discard_pai: str = ""
    last_discard_was_push = False
    kyoku_open = False
    cur_scores = [35000 if np_cnt == 3 else 25000] * np_cnt
    oras_entered = False
    oras_start_ranks: list[int] = []

    def _flush_kyoku_battles() -> None:
        nonlocal kyoku_open
        if not kyoku_open:
            return
        if len(riichi_accepted_actors) >= 2:
            for rs in riichi_accepted_actors:
                stats[rs].riichi_battles += 1
                if rs in kyoku_winners:
                    stats[rs].riichi_battle_wins += 1
        kyoku_open = False

    for ev in events:
        if not isinstance(ev, dict):
            continue
        typ = ev.get("type")
        if pending_kita_clear_ippatsu and typ != "hora":
            ippatsu_eligible = [False] * np_cnt
            pending_kita_clear_ippatsu = False
        if typ == "start_kyoku":
            _flush_kyoku_battles()
            kyoku_open = True
            for s in range(np_cnt):
                stats[s].kyokus += 1
            raw_oya = ev.get("oya")
            oya = int(raw_oya) if isinstance(raw_oya, int) and 0 <= raw_oya < np_cnt else 0
            stats[oya].oya_kyokus += 1
            honba = max(0, int(ev.get("honba") or 0))
            kyotaku_pts = max(0, int(ev.get("kyotaku") or 0)) * 1000
            raw_scores = ev.get("scores")
            if isinstance(raw_scores, list) and len(raw_scores) >= np_cnt:
                cur_scores = [int(raw_scores[s]) for s in range(np_cnt)]
            bakaze = str(ev.get("bakaze") or "").strip().upper()
            kyoku_num = int(ev.get("kyoku") or 1)
            if not oras_entered and bakaze in ("S", "W") and kyoku_num >= np_cnt:
                oras_entered = True
                oras_start_ranks = _ranks_from_scores(cur_scores)
            open_dora = _dora_from_indicator(ev.get("dora_marker"), np_cnt)
            raw_tehais = ev.get("tehais")
            seat_tiles = [[] for _ in range(np_cnt)]
            if isinstance(raw_tehais, list):
                for s in range(min(np_cnt, len(raw_tehais))):
                    th = raw_tehais[s]
                    if isinstance(th, list) and len(th) >= 13 and "?" not in th:
                        seat_tiles[s] = [_tile_kind_34(t) for t in th]
                        d_cnt = sum(
                            (1 if open_dora and _tile_kind_34(t) == open_dora else 0)
                            + (1 if _is_red_five(t) else 0)
                            for t in th
                        )
                        stats[s].haipai_dora_sum += d_cnt
                        if d_cnt >= 3:
                            stats[s].haipai_dora3_plus += 1
            any_riichi_accepted = False
            discards_in_kyoku = [0] * np_cnt
            hand_opened = [False] * np_cnt
            riichi_abs = [False] * np_cnt
            riichi_declared = [False] * np_cnt
            riichi_active = [False] * np_cnt
            pending_reach_decl = [False] * np_cnt
            riichi_recorded = [False] * np_cnt
            tenpai_recorded = [False] * np_cnt
            ippatsu_eligible = [False] * np_cnt
            pending_kita_clear_ippatsu = False
            riichi_accepted_actors = set()
            kyoku_winners = set()
            river_sets = [set() for _ in range(np_cnt)]
            passed_after_r = [set() for _ in range(np_cnt)]
            last_discard_actor = -1
            last_discard_pai = ""
            last_discard_was_push = False
        elif typ == "end_kyoku":
            _flush_kyoku_battles()
        elif typ == "tsumo":
            actor = ev.get("actor")
            if isinstance(actor, int) and 0 <= actor < np_cnt and seat_tiles[actor]:
                tk = _tile_kind_34(ev.get("pai"))
                if tk and tk != "?":
                    seat_tiles[actor].append(tk)
            last_discard_actor = -1
            last_discard_pai = ""
            last_discard_was_push = False
        elif typ == "reach":
            actor = ev.get("actor")
            if isinstance(actor, int) and 0 <= actor < np_cnt:
                pending_reach_decl[actor] = True
        elif typ == "reach_accepted":
            actor = ev.get("actor")
            if isinstance(actor, int) and 0 <= actor < np_cnt:
                riichi_abs[actor] = True
                riichi_active[actor] = True
                pending_reach_decl[actor] = False
                kyotaku_pts += 1000
                cur_scores[actor] -= 1000
                ippatsu_eligible[actor] = True
                riichi_accepted_actors.add(actor)
                if not riichi_recorded[actor]:
                    riichi_recorded[actor] = True
                    stats[actor].riichi += 1
                    stats[actor].riichi_turn_sum += max(1, discards_in_kyoku[actor])
                    if not any_riichi_accepted:
                        stats[actor].first_riichi += 1
                    else:
                        stats[actor].chase_riichi += 1
                any_riichi_accepted = True
        elif typ == "dahai":
            actor = ev.get("actor")
            if not (isinstance(actor, int) and 0 <= actor < np_cnt):
                continue
            t34 = _tile_kind_34(ev.get("pai"))
            tsumogiri = bool(ev.get("tsumogiri", False))
            rdecl = pending_reach_decl[actor]
            other_r = sum(1 for o in range(np_cnt) if o != actor and (riichi_active[o] or riichi_declared[o]))
            safe_cnt = sum(
                1
                for o in range(np_cnt)
                if o != actor
                and (riichi_active[o] or riichi_declared[o])
                and (t34 in river_sets[o] or t34 in passed_after_r[o])
            )
            last_discard_pushed = other_r > 0 and safe_cnt < other_r
            if rdecl:
                riichi_abs[actor] = True
            facing = any(o != actor and riichi_abs[o] for o in range(np_cnt))
            own = riichi_abs[actor] and not rdecl
            is_push = rdecl or last_discard_pushed

            st = stats[actor]
            st.discards += 1
            discards_in_kyoku[actor] += 1
            if not tsumogiri:
                st.tedashi += 1
            if facing and not own:
                st.facing_riichi += 1
                if is_push:
                    st.pushes += 1
                else:
                    st.folds += 1
            if seat_tiles[actor] and t34 in seat_tiles[actor]:
                seat_tiles[actor].remove(t34)
            if not rdecl:
                ippatsu_eligible[actor] = False
            last_discard_actor = actor
            last_discard_pai = t34
            last_discard_was_push = bool(facing and not own and is_push)

            river_sets[actor].add(t34)
            for o in range(np_cnt):
                if o != actor and (riichi_active[o] or riichi_declared[o]):
                    passed_after_r[o].add(t34)
            if rdecl:
                riichi_declared[actor] = True
                pending_reach_decl[actor] = False
        elif typ in ("chi", "pon", "daiminkan"):
            ippatsu_eligible = [False] * np_cnt
            actor = ev.get("actor")
            if isinstance(actor, int) and 0 <= actor < np_cnt:
                stats[actor].open_melds += 1
                if typ == "chi":
                    stats[actor].chi_count += 1
                elif typ == "pon":
                    stats[actor].pon_count += 1
                else:
                    stats[actor].kan_count += 1
                if seat_tiles[actor]:
                    claimed = _tile_kind_34(ev.get("pai"))
                    if claimed and claimed != "?":
                        seat_tiles[actor].append(claimed)
                if not hand_opened[actor]:
                    hand_opened[actor] = True
                    stats[actor].open_hands += 1
            last_discard_actor = -1
            last_discard_pai = ""
            last_discard_was_push = False
        elif typ in ("ankan", "kakan"):
            ippatsu_eligible = [False] * np_cnt
            actor = ev.get("actor")
            if isinstance(actor, int) and 0 <= actor < np_cnt:
                stats[actor].kan_count += 1
            if typ == "kakan" and isinstance(actor, int) and 0 <= actor < np_cnt:
                last_discard_actor = actor
                last_discard_pai = _tile_kind_34(ev.get("pai"))
                last_discard_was_push = False
            else:
                last_discard_actor = -1
                last_discard_pai = ""
                last_discard_was_push = False
        elif typ in ("nukidora", "kita"):
            pending_kita_clear_ippatsu = True
            last_discard_actor = -1
            last_discard_pai = ""
            last_discard_was_push = False
        elif typ == "hora":
            actor = ev.get("actor")
            target = ev.get("target", actor)
            deltas = ev.get("deltas")
            is_tsumo = (target == actor) or bool(ev.get("tsumo", False))
            if isinstance(actor, int) and 0 <= actor < np_cnt:
                kyoku_winners.add(actor)
                stats[actor].wins += 1
                if actor == oya:
                    stats[actor].oya_wins += 1
                stats[actor].win_turn_sum += (discards_in_kyoku[actor] + 1) if is_tsumo else max(1, discards_in_kyoku[actor])
                if is_tsumo:
                    stats[actor].tsumo_wins += 1
                gain = max(0, int(deltas[actor])) if (isinstance(deltas, list) and actor < len(deltas)) else 0
                if riichi_active[actor]:
                    stats[actor].riichi_wins += 1
                    stats[actor].riichi_win_pts_sum += gain
                    if ippatsu_eligible[actor]:
                        stats[actor].ippatsu_wins += 1
                        if is_tsumo:
                            stats[actor].ippatsu_tsumo_wins += 1
                    ura_markers = ev.get("ura_markers")
                    if isinstance(ura_markers, list) and ura_markers and seat_tiles[actor]:
                        ura_doras = [_dora_from_indicator(m, np_cnt) for m in ura_markers]
                        win_tiles = list(seat_tiles[actor])
                        if not is_tsumo:
                            wp = _tile_kind_34(ev.get("pai")) or last_discard_pai
                            if wp:
                                win_tiles.append(wp)
                        ura_hits = sum(win_tiles.count(ud) for ud in ura_doras if ud)
                        stats[actor].ura_eligible_wins += 1
                        if ura_hits > 0:
                            stats[actor].ura_hit_wins += 1
                            stats[actor].ura_dora_sum += ura_hits
                elif hand_opened[actor]:
                    stats[actor].open_wins += 1
                    stats[actor].open_win_pts_sum += gain
                else:
                    stats[actor].dama_wins += 1
                if not tenpai_recorded[actor]:
                    tenpai_recorded[actor] = True
                    stats[actor].tenpai_kyokus += 1
                if isinstance(deltas, list) and actor < len(deltas):
                    stats[actor].win_pts_sum += gain
                    if gain > stats[actor].max_win_pts:
                        stats[actor].max_win_pts = gain
                    honba_bonus = honba * (np_cnt - 1) * 100
                    # Subtract kyotaku & honba sticks to classify base hand value accurately (consumed on first win).
                    if isinstance(target, int) and target != actor and 0 <= target < len(deltas):
                        loser_loss = max(0, -int(deltas[target]))
                        base_hand_pts = max(0, loser_loss - honba_bonus)
                    else:
                        base_hand_pts = max(0, gain - kyotaku_pts - honba_bonus)
                    kyotaku_pts = 0
                    honba = 0
                    if np_cnt == 3 and is_tsumo:
                        mangan_floor = 8_000 if actor == oya else 6_000
                        haneman_floor = 12_000 if actor == oya else 9_000
                        yakuman_floor = 32_000 if actor == oya else 24_000
                    else:
                        mangan_floor = 12_000 if actor == oya else 8_000
                        haneman_floor = 18_000 if actor == oya else 12_000
                        yakuman_floor = 48_000 if actor == oya else 32_000
                    if base_hand_pts >= mangan_floor:
                        stats[actor].mangan_wins += 1
                    if base_hand_pts >= haneman_floor:
                        stats[actor].haneman_wins += 1
                    if base_hand_pts >= yakuman_floor:
                        stats[actor].yakuman_wins += 1
                if is_tsumo and isinstance(deltas, list):
                    for o in range(min(np_cnt, len(deltas))):
                        if o != actor and int(deltas[o]) < 0:
                            stats[o].tsumo_hit_count += 1
                            stats[o].tsumo_hit_pts_sum += -int(deltas[o])
            if (
                isinstance(target, int)
                and 0 <= target < np_cnt
                and isinstance(actor, int)
                and 0 <= actor < np_cnt
                and target != actor
            ):
                loss = max(0, -int(deltas[target])) if (isinstance(deltas, list) and target < len(deltas)) else 0
                stats[target].deal_ins += 1
                stats[target].deal_in_pts_sum += loss
                if riichi_active[target]:
                    stats[target].deal_in_after_riichi += 1
                if hand_opened[target]:
                    stats[target].deal_in_while_open += 1
                if target == last_discard_actor and last_discard_was_push:
                    stats[target].push_deal_ins += 1
                bucket = pair_deal_ins.get((target, actor))
                if bucket is None:
                    pair_deal_ins[(target, actor)] = [1, loss]
                else:
                    bucket[0] += 1
                    bucket[1] += loss
            if isinstance(deltas, list) and len(deltas) >= np_cnt:
                for s in range(np_cnt):
                    cur_scores[s] += int(deltas[s])
        elif typ == "ryukyoku":
            reason = str(ev.get("reason") or "exhaustive_draw").strip().lower()
            deltas = ev.get("deltas")
            for s in range(np_cnt):
                stats[s].ryukyoku_kyokus += 1
            if reason in ("exhaustive_draw", "fanpai", ""):
                for s in range(np_cnt):
                    paid_tenpai = isinstance(deltas, list) and s < len(deltas) and int(deltas[s]) > 0
                    if paid_tenpai or riichi_active[s]:
                        stats[s].ryukyoku_tenpai += 1
                        if not tenpai_recorded[s]:
                            tenpai_recorded[s] = True
                            stats[s].tenpai_kyokus += 1
            if isinstance(deltas, list) and len(deltas) >= np_cnt:
                for s in range(np_cnt):
                    cur_scores[s] += int(deltas[s])
        elif typ == "end_game":
            _flush_kyoku_battles()

    _flush_kyoku_battles()
    if oras_entered and len(oras_start_ranks) == np_cnt:
        final_ranks = _ranks_from_scores(cur_scores)
        for s in range(np_cnt):
            stats[s].oras_games = 1
            if final_ranks[s] < oras_start_ranks[s]:
                stats[s].oras_rank_ups = 1

    frozen_pairs = {k: (v[0], v[1]) for k, v in pair_deal_ins.items()}
    return stats, frozen_pairs


def extract_match_style_stats_from_mjai(
    events: Iterable[dict[str, Any]],
    *,
    num_players: int = 4,
) -> list[MatchSeatStyleStats]:
    """Extract per-seat causal style tallies from a canonical MJAI event stream (3P or 4P)."""
    stats, _ = extract_match_analytics_from_mjai(events, num_players=num_players)
    return stats


def extract_match_analytics_from_bkr(
    bkr_bytes: bytes | bytearray | memoryview,
    *,
    num_players: int = 4,
) -> tuple[list[MatchSeatStyleStats], dict[tuple[int, int], tuple[int, int]]] | None:
    """Decode a `.bkr` replay and return ``(seat_stats, pair_deal_ins)``, or ``None`` if invalid."""
    if not bkr_bytes:
        return None
    np_cnt = 3 if int(num_players) == 3 else 4
    if _native_extract_analytics_bkr is not None:
        try:
            raw_stats, raw_pairs = _native_extract_analytics_bkr(bytes(bkr_bytes), np_cnt)
            stats = [MatchSeatStyleStats.from_raw_dict(r) for r in raw_stats]
            pairs = {(int(l), int(w)): (int(c), int(p)) for l, w, c, p in raw_pairs}
        except Exception:
            return None
        if all(s.kyokus == 0 and s.discards == 0 for s in stats):
            return None
        return stats, pairs
    try:
        events = BkrReplay(bkr_bytes).to_mjai()
    except Exception:
        return None
    stats, pairs = extract_match_analytics_from_mjai(events, num_players=np_cnt)
    if all(s.kyokus == 0 and s.discards == 0 for s in stats):
        return None
    return stats, pairs


def extract_match_style_stats_from_bkr(
    bkr_bytes: bytes | bytearray | memoryview,
    *,
    num_players: int = 4,
) -> list[MatchSeatStyleStats] | None:
    """Decode a `.bkr` replay and return per-seat `MatchSeatStyleStats`, or `None` if invalid."""
    res = extract_match_analytics_from_bkr(bkr_bytes, num_players=num_players)
    return None if res is None else res[0]


@dataclass(frozen=True)
class BotStyleProfile:
    """Aggregated 4-quadrant playing style profile over a bot's recent matches."""

    mode: str
    window_matches: int
    matches_analyzed: int
    archetype: str
    label: str
    guardian: str | None
    guardian_key: str | None
    quadrant: str | None
    tone: str
    x: float  # -1.0 (门清) .. +1.0 (副露)
    y: float  # -1.0 (防守) .. +1.0 (进攻)
    menzen_score: float
    furo_score: float
    attack_score: float
    defense_score: float
    provisional: bool
    confidence: float
    kyokus: int
    discards: int
    tedashi: int
    open_hands: int
    open_melds: int
    riichi: int
    facing_riichi: int
    pushes: int
    folds: int
    wins: int
    deal_ins: int
    furo_rate: float | None
    menzen_rate: float | None
    reach_rate: float | None
    agari_rate: float | None
    dealin_rate: float | None
    push_rate: float | None
    fold_rate: float | None
    tedashi_rate: float | None
    avg_win_pts: int | None
    axis_scale: StyleAxisScale | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": "arena_recent_matches",
            "mode": self.mode,
            "windowMatches": self.window_matches,
            "matchesAnalyzed": self.matches_analyzed,
            "archetype": self.archetype,
            "label": self.label,
            "guardian": self.guardian,
            "guardianKey": self.guardian_key,
            "quadrant": self.quadrant,
            "tone": self.tone,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "dimensions": {
                "menzen": round(self.menzen_score, 1),
                "furo": round(self.furo_score, 1),
                "attack": round(self.attack_score, 1),
                "defense": round(self.defense_score, 1),
            },
            "provisional": self.provisional,
            "confidence": round(self.confidence, 4),
            "kyokus": self.kyokus,
            "discards": self.discards,
            "openHands": self.open_hands,
            "openMelds": self.open_melds,
            "riichi": self.riichi,
            "facingRiichi": self.facing_riichi,
            "pushes": self.pushes,
            "folds": self.folds,
            "wins": self.wins,
            "dealIns": self.deal_ins,
            "furoRate": self.furo_rate,
            "menzenRate": self.menzen_rate,
            "reachRate": self.reach_rate,
            "agariRate": self.agari_rate,
            "dealinRate": self.dealin_rate,
            "pushRate": self.push_rate,
            "foldRate": self.fold_rate,
            "tedashiRate": self.tedashi_rate,
            "tsumogiriRate": round(max(0.0, 1.0 - self.tedashi_rate), 4)
            if self.tedashi_rate is not None
            else None,
            "avgWinPts": self.avg_win_pts,
            "axisScale": (self.axis_scale or default_style_axis_scale(self.mode)).to_dict(),
        }


def classify_bot_style(
    stats: MatchSeatStyleStats,
    *,
    matches_analyzed: int,
    mode: str = "yonma",
    window_matches: int = STYLE_WINDOW_MATCHES,
    axis_scale: StyleAxisScale | None = None,
) -> BotStyleProfile:
    """Classify aggregated recent-match stats onto the direct `(furoRate, dealinRate)` 4-quadrant plane.

    Horizontal axis `x` maps call rate (`furoRate`, menzen `-1` .. furo `+1`) and vertical axis `y`
    maps deal-in rate (`dealinRate`, defense `-1` .. attack `+1`) linearly around `axis_scale`
    (the active mode pool mean when supplied by `ArenaStore`, otherwise static mode defaults).
    """
    norm_mode = "sanma" if str(mode).strip().lower() == "sanma" else "yonma"
    scale = axis_scale if axis_scale is not None else default_style_axis_scale(norm_mode)
    win_n = max(1, int(window_matches))
    n_matches = max(0, int(matches_analyzed))

    k = max(0, int(stats.kyokus))
    disc = max(0, int(stats.discards))
    ted = max(0, int(stats.tedashi))
    oh = max(0, min(k, int(stats.open_hands))) if k > 0 else max(0, int(stats.open_hands))
    om = max(0, int(stats.open_melds))
    rch = max(0, int(stats.riichi))
    fr = max(0, int(stats.facing_riichi))
    psh = max(0, min(fr, int(stats.pushes))) if fr > 0 else 0
    fld = max(0, min(fr, int(stats.folds))) if fr > 0 else 0
    wins = max(0, int(stats.wins))
    win_pts_sum = max(0, int(stats.win_pts_sum))
    di = max(0, int(stats.deal_ins))

    furo_rate = round(oh / k, 4) if k > 0 else None
    menzen_rate = round(max(0.0, 1.0 - (oh / k)), 4) if k > 0 else None
    reach_rate = round(rch / k, 4) if k > 0 else None
    agari_rate = round(wins / k, 4) if k > 0 else None
    dealin_rate = round(di / k, 4) if k > 0 else None
    push_rate = round(psh / fr, 4) if fr > 0 else None
    fold_rate = round(fld / fr, 4) if fr > 0 else None
    tedashi_rate = round(ted / disc, 4) if disc > 0 else None
    avg_win_pts = int(round(win_pts_sum / wins)) if wins > 0 else None

    confidence = min(1.0, n_matches / float(win_n))
    provisional = n_matches < PROVISIONAL_MATCH_THRESHOLD

    if n_matches == 0 or k == 0 or (k < MIN_STYLE_KYOKUS and disc < MIN_STYLE_DISCARDS):
        return BotStyleProfile(
            mode=norm_mode,
            window_matches=win_n,
            matches_analyzed=n_matches,
            archetype=_OBSERVING_SPEC["archetype"],
            label=_OBSERVING_SPEC["label"],
            guardian=_OBSERVING_SPEC["guardian"],
            guardian_key=_OBSERVING_SPEC["guardianKey"],
            quadrant=_OBSERVING_SPEC["quadrant"],
            tone=_OBSERVING_SPEC["tone"],
            x=0.0,
            y=0.0,
            menzen_score=50.0,
            furo_score=50.0,
            attack_score=50.0,
            defense_score=50.0,
            provisional=True,
            confidence=confidence,
            kyokus=k,
            discards=disc,
            tedashi=ted,
            open_hands=oh,
            open_melds=om,
            riichi=rch,
            facing_riichi=fr,
            pushes=psh,
            folds=fld,
            wins=wins,
            deal_ins=di,
            furo_rate=furo_rate,
            menzen_rate=menzen_rate,
            reach_rate=reach_rate,
            agari_rate=agari_rate,
            dealin_rate=dealin_rate,
            push_rate=push_rate,
            fold_rate=fold_rate,
            tedashi_rate=tedashi_rate,
            avg_win_pts=avg_win_pts,
            axis_scale=scale,
        )

    # Light empirical-Bayes shrinkage toward the pool center stabilizes tiny samples while
    # strictly preserving each bot's quadrant side (`sm - center` shares sign with `raw - center`).
    k_prior = 8.0
    sm_furo = (oh + k_prior * scale.x_center) / (k + k_prior)
    sm_dealin = (di + k_prior * scale.y_center) / (k + k_prior)

    x_span = max(1e-6, float(scale.x_half_span))
    y_span = max(1e-6, float(scale.y_half_span))
    x = max(-1.0, min(1.0, (sm_furo - scale.x_center) / x_span))
    y = max(-1.0, min(1.0, (sm_dealin - scale.y_center) / y_span))

    if x >= 0.0 and y >= 0.0:
        spec = STYLE_QUADRANT_SPECS["open_attack"]
    elif x >= 0.0 and y < 0.0:
        spec = STYLE_QUADRANT_SPECS["open_defense"]
    elif x < 0.0 and y >= 0.0:
        spec = STYLE_QUADRANT_SPECS["menzen_attack"]
    else:
        spec = STYLE_QUADRANT_SPECS["menzen_defense"]

    furo_score = (x + 1.0) * 50.0
    menzen_score = (1.0 - x) * 50.0
    attack_score = (y + 1.0) * 50.0
    defense_score = (1.0 - y) * 50.0

    return BotStyleProfile(
        mode=norm_mode,
        window_matches=win_n,
        matches_analyzed=n_matches,
        archetype=spec["archetype"],
        label=spec["label"],
        guardian=spec["guardian"],
        guardian_key=spec["guardianKey"],
        quadrant=spec["quadrant"],
        tone=spec["tone"],
        x=x,
        y=y,
        menzen_score=menzen_score,
        furo_score=furo_score,
        attack_score=attack_score,
        defense_score=defense_score,
        provisional=provisional,
        confidence=confidence,
        kyokus=k,
        discards=disc,
        tedashi=ted,
        open_hands=oh,
        open_melds=om,
        riichi=rch,
        facing_riichi=fr,
        pushes=psh,
        folds=fld,
        wins=wins,
        deal_ins=di,
        furo_rate=furo_rate,
        menzen_rate=menzen_rate,
        reach_rate=reach_rate,
        agari_rate=agari_rate,
        dealin_rate=dealin_rate,
        push_rate=push_rate,
        fold_rate=fold_rate,
        tedashi_rate=tedashi_rate,
        avg_win_pts=avg_win_pts,
        axis_scale=scale,
    )


__all__ = [
    "ALL_STYLE_COLUMNS",
    "BotStyleProfile",
    "CAREER_STAT_LOWER_IS_BETTER",
    "EXTENDED_STYLE_COLUMNS",
    "MIN_STYLE_DISCARDS",
    "MIN_STYLE_KYOKUS",
    "MatchSeatStyleStats",
    "PROVISIONAL_MATCH_THRESHOLD",
    "RANKING_CATEGORIES",
    "RANKING_METRICS",
    "STYLE_QUADRANT_SPECS",
    "STYLE_WINDOW_MATCHES",
    "StyleAxisScale",
    "attach_luck_deviation_scores",
    "classify_bot_style",
    "compute_flat_ranking_metrics",
    "compute_style_axis_scale",
    "default_style_axis_scale",
    "extract_match_analytics_from_bkr",
    "extract_match_analytics_from_mjai",
    "extract_match_style_stats_from_bkr",
    "extract_match_style_stats_from_mjai",
    "style_quadrant_schema",
    "summarize_career_stats",
    "summarize_matchup_metrics",
    "wilson_ci95",
]
