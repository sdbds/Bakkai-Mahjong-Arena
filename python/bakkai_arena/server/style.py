"""Four-quadrant (四象) Mahjong playing-style analysis for Bakkai AI Arena.

Aligned with the Bakkai replay reviewer's 4-guardian taxonomy (`青龙 / 白虎 / 朱雀 / 玄武`)
across two orthogonal axes and four explicit dimensions:

- Horizontal axis `x` (门清 Menzen `-1` <-> 副露 Furo `+1`)
- Vertical axis   `y` (防守 Defense `-1` <-> 进攻 Attack `+1`)

Four quadrants:
- `x >= 0, y >= 0` (`open_attack`):    `open_speed`    · 副露速攻 · **青龙** (`dragon`)
- `x >= 0, y <  0` (`open_defense`):   `balanced`      · 攻守均衡 · **朱雀** (`phoenix`)
- `x <  0, y >= 0` (`menzen_attack`):  `riichi_attack` · 立直强攻 · **白虎** (`tiger`)
- `x <  0, y <  0` (`menzen_defense`): `menzen_power`  · 门清重炮 · **玄武** (`tortoise`)

Evaluated over each bot's most recent `STYLE_WINDOW_MATCHES = 300` matches per arena mode
(`yonma` / `sanma`), with mode-specific baselines and empirical-Bayes smoothing for small samples.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

from ..bkr import BkrReplay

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
        "label": "攻守均衡",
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


def style_quadrant_schema() -> dict[str, Any]:
    """Return machine-readable metadata for the 4-quadrant / 4-guardian taxonomy."""
    return {
        "windowMatches": STYLE_WINDOW_MATCHES,
        "axes": {
            "x": {
                "key": "openness",
                "negative": {"key": "menzen", "label": "门清"},
                "positive": {"key": "furo", "label": "副露"},
            },
            "y": {
                "key": "aggression",
                "negative": {"key": "defense", "label": "防守"},
                "positive": {"key": "attack", "label": "进攻"},
            },
        },
        "quadrants": [dict(spec) for spec in STYLE_QUADRANT_SPECS.values()],
    }


def _tile_kind_34(pai: Any) -> str:
    s = str(pai or "").strip()
    if len(s) == 3 and s[2] == "r":
        return s[:2]
    return s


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

    def add_inplace(self, other: MatchSeatStyleStats) -> None:
        self.kyokus += other.kyokus
        self.discards += other.discards
        self.tedashi += other.tedashi
        self.open_hands += other.open_hands
        self.open_melds += other.open_melds
        self.riichi += other.riichi
        self.facing_riichi += other.facing_riichi
        self.pushes += other.pushes
        self.folds += other.folds
        self.wins += other.wins
        self.win_pts_sum += other.win_pts_sum
        self.deal_ins += other.deal_ins
        self.deal_in_pts_sum += other.deal_in_pts_sum
        self.tenpai_kyokus += other.tenpai_kyokus
        self.mangan_wins += other.mangan_wins
        self.tsumo_wins += other.tsumo_wins
        self.dama_wins += other.dama_wins
        self.riichi_wins += other.riichi_wins
        self.open_wins += other.open_wins
        self.win_turn_sum += other.win_turn_sum
        self.riichi_turn_sum += other.riichi_turn_sum
        self.first_riichi += other.first_riichi
        self.ryukyoku_kyokus += other.ryukyoku_kyokus
        self.ryukyoku_tenpai += other.ryukyoku_tenpai
        self.deal_in_after_riichi += other.deal_in_after_riichi
        self.deal_in_while_open += other.deal_in_while_open
        if other.max_win_pts > self.max_win_pts:
            self.max_win_pts = other.max_win_pts
        self.haneman_wins += other.haneman_wins
        self.yakuman_wins += other.yakuman_wins

    def to_raw_dict(self) -> dict[str, int]:
        return {
            "kyokus": int(self.kyokus),
            "discards": int(self.discards),
            "tedashi": int(self.tedashi),
            "open_hands": int(self.open_hands),
            "open_melds": int(self.open_melds),
            "riichi": int(self.riichi),
            "facing_riichi": int(self.facing_riichi),
            "pushes": int(self.pushes),
            "folds": int(self.folds),
            "wins": int(self.wins),
            "win_pts_sum": int(self.win_pts_sum),
            "deal_ins": int(self.deal_ins),
            "deal_in_pts_sum": int(self.deal_in_pts_sum),
            "tenpai_kyokus": int(self.tenpai_kyokus),
            "mangan_wins": int(self.mangan_wins),
            "tsumo_wins": int(self.tsumo_wins),
            "dama_wins": int(self.dama_wins),
            "riichi_wins": int(self.riichi_wins),
            "open_wins": int(self.open_wins),
            "win_turn_sum": int(self.win_turn_sum),
            "riichi_turn_sum": int(self.riichi_turn_sum),
            "first_riichi": int(self.first_riichi),
            "ryukyoku_kyokus": int(self.ryukyoku_kyokus),
            "ryukyoku_tenpai": int(self.ryukyoku_tenpai),
            "deal_in_after_riichi": int(self.deal_in_after_riichi),
            "deal_in_while_open": int(self.deal_in_while_open),
            "max_win_pts": int(self.max_win_pts),
            "haneman_wins": int(self.haneman_wins),
            "yakuman_wins": int(self.yakuman_wins),
        }

    @classmethod
    def from_raw_dict(cls, raw: dict[str, Any]) -> MatchSeatStyleStats:
        return cls(
            kyokus=int(raw.get("kyokus") or 0),
            discards=int(raw.get("discards") or 0),
            tedashi=int(raw.get("tedashi") or 0),
            open_hands=int(raw.get("open_hands") or 0),
            open_melds=int(raw.get("open_melds") or 0),
            riichi=int(raw.get("riichi") or 0),
            facing_riichi=int(raw.get("facing_riichi") or 0),
            pushes=int(raw.get("pushes") or 0),
            folds=int(raw.get("folds") or 0),
            wins=int(raw.get("wins") or 0),
            win_pts_sum=int(raw.get("win_pts_sum") or 0),
            deal_ins=int(raw.get("deal_ins") or 0),
            deal_in_pts_sum=int(raw.get("deal_in_pts_sum") or 0),
            tenpai_kyokus=int(raw.get("tenpai_kyokus") or 0),
            mangan_wins=int(raw.get("mangan_wins") or 0),
            tsumo_wins=int(raw.get("tsumo_wins") or 0),
            dama_wins=int(raw.get("dama_wins") or 0),
            riichi_wins=int(raw.get("riichi_wins") or 0),
            open_wins=int(raw.get("open_wins") or 0),
            win_turn_sum=int(raw.get("win_turn_sum") or 0),
            riichi_turn_sum=int(raw.get("riichi_turn_sum") or 0),
            first_riichi=int(raw.get("first_riichi") or 0),
            ryukyoku_kyokus=int(raw.get("ryukyoku_kyokus") or 0),
            ryukyoku_tenpai=int(raw.get("ryukyoku_tenpai") or 0),
            deal_in_after_riichi=int(raw.get("deal_in_after_riichi") or 0),
            deal_in_while_open=int(raw.get("deal_in_while_open") or 0),
            max_win_pts=int(raw.get("max_win_pts") or 0),
            haneman_wins=int(raw.get("haneman_wins") or 0),
            yakuman_wins=int(raw.get("yakuman_wins") or 0),
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "kyokus": int(self.kyokus),
            "discards": int(self.discards),
            "tedashi": int(self.tedashi),
            "openHands": int(self.open_hands),
            "openMelds": int(self.open_melds),
            "riichi": int(self.riichi),
            "facingRiichi": int(self.facing_riichi),
            "pushes": int(self.pushes),
            "folds": int(self.folds),
            "wins": int(self.wins),
            "winPtsSum": int(self.win_pts_sum),
            "dealIns": int(self.deal_ins),
            "dealInPtsSum": int(self.deal_in_pts_sum),
            "tenpaiKyokus": int(self.tenpai_kyokus),
            "manganWins": int(self.mangan_wins),
            "tsumoWins": int(self.tsumo_wins),
            "damaWins": int(self.dama_wins),
            "riichiWins": int(self.riichi_wins),
            "openWins": int(self.open_wins),
            "winTurnSum": int(self.win_turn_sum),
            "riichiTurnSum": int(self.riichi_turn_sum),
            "firstRiichi": int(self.first_riichi),
            "ryukyokuKyokus": int(self.ryukyoku_kyokus),
            "ryukyokuTenpai": int(self.ryukyoku_tenpai),
            "dealInAfterRiichi": int(self.deal_in_after_riichi),
            "dealInWhileOpen": int(self.deal_in_while_open),
            "maxWinPts": int(self.max_win_pts),
            "hanemanWins": int(self.haneman_wins),
            "yakumanWins": int(self.yakuman_wins),
        }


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
            "riichiWinRate": round(stats.riichi_wins / rch, 4) if rch > 0 else None,
            "manganRate": round(stats.mangan_wins / wins, 4) if wins > 0 else None,
            "maxWinPts": int(stats.max_win_pts) if stats.max_win_pts > 0 else None,
        },
        "defense": {
            "dealinRate": round(di / k, 4) if k > 0 else None,
            "avgDealinPts": int(round(di_pts / di)) if di > 0 else None,
            "avoidLastRate": round(max(0.0, 1.0 - float(last_place_rate)), 4)
            if (g_tot > 0 and last_place_rate is not None)
            else None,
            "foldRate": round(fld / fr, 4) if fr > 0 else None,
            "pushRate": round(psh / fr, 4) if fr > 0 else None,
            "ryukyokuRate": round(rk_k / k, 4) if k > 0 else None,
            "dealinAfterRiichiRate": round(stats.deal_in_after_riichi / rch, 4) if rch > 0 else None,
            "tobiRate": round(max(0, int(tobi_count)) / m_cnt, 4) if m_cnt > 0 else None,
        },
        "speed": {
            "avgWinTurn": round(stats.win_turn_sum / wins, 2) if wins > 0 and stats.win_turn_sum > 0 else None,
            "avgRiichiTurn": round(stats.riichi_turn_sum / rch, 2) if rch > 0 and stats.riichi_turn_sum > 0 else None,
            "firstRiichiRate": round(stats.first_riichi / rch, 4) if rch > 0 else None,
            "furoRate": round(oh / k, 4) if k > 0 else None,
            "openWinRate": round(stats.open_wins / oh, 4) if oh > 0 else None,
            "menzenRate": round(max(0.0, 1.0 - oh / k), 4) if k > 0 else None,
            "ryukyokuTenpaiRate": round(rk_tp / rk_k, 4) if rk_k > 0 else None,
            "tedashiRate": round(ted / disc, 4) if disc > 0 else None,
            "tsumogiriRate": round(max(0, disc - ted) / disc, 4) if disc > 0 else None,
        },
    }


# Metric ranking orientation for career telemetry: True = lower value ranks #1 (better/faster).
CAREER_STAT_LOWER_IS_BETTER: dict[str, bool] = {
    "dealinRate": True,
    "avgDealinPts": True,
    "dealinAfterRiichiRate": True,
    "tobiRate": True,
    "avgWinTurn": True,
    "avgRiichiTurn": True,
}


def extract_match_analytics_from_mjai(
    events: Iterable[dict[str, Any]],
    *,
    num_players: int = 4,
) -> tuple[list[MatchSeatStyleStats], dict[tuple[int, int], tuple[int, int]]]:
    """Extract per-seat causal style tallies (including tenpai kyokus and mangan+ wins)
    plus directed Ron deal-in totals ``{(loser_seat, winner_seat): (count, pts_sum)}``.
    """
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
    riichi_active = [False] * np_cnt
    pending_reach_decl = [False] * np_cnt
    riichi_recorded = [False] * np_cnt
    tenpai_recorded = [False] * np_cnt
    river_sets: list[set[str]] = [set() for _ in range(np_cnt)]
    passed_after_r: list[set[str]] = [set() for _ in range(np_cnt)]

    for ev in events:
        if not isinstance(ev, dict):
            continue
        typ = ev.get("type")
        if typ == "start_kyoku":
            for s in range(np_cnt):
                stats[s].kyokus += 1
            raw_oya = ev.get("oya")
            oya = int(raw_oya) if isinstance(raw_oya, int) and 0 <= raw_oya < np_cnt else 0
            honba = max(0, int(ev.get("honba") or 0))
            kyotaku_pts = max(0, int(ev.get("kyotaku") or 0)) * 1000
            any_riichi_accepted = False
            discards_in_kyoku = [0] * np_cnt
            hand_opened = [False] * np_cnt
            riichi_abs = [False] * np_cnt
            riichi_active = [False] * np_cnt
            pending_reach_decl = [False] * np_cnt
            riichi_recorded = [False] * np_cnt
            tenpai_recorded = [False] * np_cnt
            river_sets = [set() for _ in range(np_cnt)]
            passed_after_r = [set() for _ in range(np_cnt)]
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
                if not riichi_recorded[actor]:
                    riichi_recorded[actor] = True
                    stats[actor].riichi += 1
                    stats[actor].riichi_turn_sum += max(1, discards_in_kyoku[actor])
                    if not any_riichi_accepted:
                        stats[actor].first_riichi += 1
                any_riichi_accepted = True
        elif typ == "dahai":
            actor = ev.get("actor")
            if not (isinstance(actor, int) and 0 <= actor < np_cnt):
                continue
            t34 = _tile_kind_34(ev.get("pai"))
            tsumogiri = bool(ev.get("tsumogiri", False))
            rdecl = pending_reach_decl[actor]
            other_r = sum(1 for o in range(np_cnt) if o != actor and riichi_active[o])
            safe_cnt = sum(
                1
                for o in range(np_cnt)
                if o != actor
                and riichi_active[o]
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

            river_sets[actor].add(t34)
            for o in range(np_cnt):
                if o != actor and riichi_active[o]:
                    passed_after_r[o].add(t34)
            if rdecl:
                riichi_active[actor] = True
        elif typ in ("chi", "pon", "daiminkan"):
            actor = ev.get("actor")
            if isinstance(actor, int) and 0 <= actor < np_cnt:
                stats[actor].open_melds += 1
                if not hand_opened[actor]:
                    hand_opened[actor] = True
                    stats[actor].open_hands += 1
        elif typ == "hora":
            actor = ev.get("actor")
            target = ev.get("target", actor)
            deltas = ev.get("deltas")
            if isinstance(actor, int) and 0 <= actor < np_cnt:
                is_tsumo = (target == actor) or bool(ev.get("tsumo", False))
                stats[actor].wins += 1
                stats[actor].win_turn_sum += (discards_in_kyoku[actor] + 1) if is_tsumo else max(1, discards_in_kyoku[actor])
                if is_tsumo:
                    stats[actor].tsumo_wins += 1
                if riichi_active[actor]:
                    stats[actor].riichi_wins += 1
                elif hand_opened[actor]:
                    stats[actor].open_wins += 1
                else:
                    stats[actor].dama_wins += 1
                if not tenpai_recorded[actor]:
                    tenpai_recorded[actor] = True
                    stats[actor].tenpai_kyokus += 1
                if isinstance(deltas, list) and actor < len(deltas):
                    gain = max(0, int(deltas[actor]))
                    stats[actor].win_pts_sum += gain
                    if gain > stats[actor].max_win_pts:
                        stats[actor].max_win_pts = gain
                    honba_bonus = honba * (np_cnt - 1) * 100
                    # Subtract kyotaku & honba sticks to classify base hand value accurately (consumed on first win).
                    if isinstance(target, int) and target != actor and target < len(deltas):
                        loser_loss = max(0, -int(deltas[target]))
                        base_hand_pts = max(0, loser_loss - honba_bonus)
                    else:
                        base_hand_pts = max(0, gain - kyotaku_pts - honba_bonus)
                    kyotaku_pts = 0
                    mangan_floor = 12_000 if actor == oya else 8_000
                    haneman_floor = 18_000 if actor == oya else 12_000
                    yakuman_floor = 48_000 if actor == oya else 32_000
                    if base_hand_pts >= mangan_floor:
                        stats[actor].mangan_wins += 1
                    if base_hand_pts >= haneman_floor:
                        stats[actor].haneman_wins += 1
                    if base_hand_pts >= yakuman_floor:
                        stats[actor].yakuman_wins += 1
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
                bucket = pair_deal_ins.get((target, actor))
                if bucket is None:
                    pair_deal_ins[(target, actor)] = [1, loss]
                else:
                    bucket[0] += 1
                    bucket[1] += loss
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
    try:
        events = BkrReplay(bkr_bytes).to_mjai()
    except Exception:
        return None
    stats, pairs = extract_match_analytics_from_mjai(events, num_players=num_players)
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
        }


def classify_bot_style(
    stats: MatchSeatStyleStats,
    *,
    matches_analyzed: int,
    mode: str = "yonma",
    window_matches: int = STYLE_WINDOW_MATCHES,
) -> BotStyleProfile:
    """Classify aggregated recent-match stats into the 4-quadrant / 4-guardian taxonomy."""
    norm_mode = "sanma" if str(mode).strip().lower() == "sanma" else "yonma"
    ref = _MODE_BASELINES[norm_mode]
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

    if n_matches == 0 or (k < MIN_STYLE_KYOKUS and disc < MIN_STYLE_DISCARDS):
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
        )

    # Empirical-Bayes smoothed rates (stabilizes small samples; vanishes across 300 matches).
    k_prior = 8.0
    f_prior = 12.0
    sm_furo = (oh + k_prior * ref.furo) / (k + k_prior)
    sm_reach = (rch + k_prior * ref.reach) / (k + k_prior)
    sm_agari = (wins + k_prior * ref.agari) / (k + k_prior)
    sm_dealin = (di + k_prior * ref.dealin) / (k + k_prior)
    sm_push = (psh + f_prior * ref.push) / (fr + f_prior)

    z_furo = (sm_furo - ref.furo) / ref.furo_std
    z_reach = (sm_reach - ref.reach) / ref.reach_std
    z_agari = (sm_agari - ref.agari) / ref.agari_std
    z_dealin = (sm_dealin - ref.dealin) / ref.dealin_std
    z_push = (sm_push - ref.push) / ref.push_std

    # Axis X: 门清 (-1) <-> 副露 (+1)
    open_raw = z_furo - 0.35 * z_reach
    x = math.tanh(0.65 * open_raw)

    # Axis Y: 防守 (-1) <-> 进攻 (+1)
    # Blends direct facing-riichi push/fold behavior with dealin, riichi, and agari intensity.
    push_w = min(1.0, fr / 20.0) * 0.45
    rem_w = 1.0 - push_w
    attack_raw = (
        push_w * z_push
        + rem_w * (0.50 * z_dealin + 0.30 * z_reach + 0.20 * z_agari)
    )
    y = math.tanh(0.65 * attack_raw)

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
    )


__all__ = [
    "BotStyleProfile",
    "CAREER_STAT_LOWER_IS_BETTER",
    "MIN_STYLE_DISCARDS",
    "MIN_STYLE_KYOKUS",
    "MatchSeatStyleStats",
    "PROVISIONAL_MATCH_THRESHOLD",
    "STYLE_QUADRANT_SPECS",
    "STYLE_WINDOW_MATCHES",
    "classify_bot_style",
    "extract_match_analytics_from_bkr",
    "extract_match_analytics_from_mjai",
    "extract_match_style_stats_from_bkr",
    "extract_match_style_stats_from_mjai",
    "style_quadrant_schema",
    "summarize_career_stats",
    "summarize_matchup_metrics",
    "wilson_ci95",
]
