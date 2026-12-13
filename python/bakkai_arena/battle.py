"""Pure-CPU non-training match-testing, duplicate-deal evaluation, and ONNX server inference harness.

Designed for lightweight server deployments (`pip install "bakkai-mahjong-arena[cpu]"`) with
**zero** PyTorch, CUDA, or training dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from pathlib import Path
import time
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from .consts import ACTION_SPACE_3P, ACTION_SPACE_3P_AKA, ACTION_SPACE_4P
from .lut import batch_shanten_3p_cpu, batch_shanten_cpu
from .rules import GameRule, preset_rule
from .vec_env import ArenaBatch, FinishedMatch, VecEnv

# 3P compact discard indices (0..26) -> 34-tile index (skipping 2m..8m = 1..7)
_COMPACT27_TO_TILE34 = np.array(
    [0, 8, *range(9, 34)],
    dtype=np.int64,
)
_TILE34_TO_COMPACT27 = np.full(34, -1, dtype=np.int64)
for _ci, _ti in enumerate(_COMPACT27_TO_TILE34.tolist()):
    _TILE34_TO_COMPACT27[_ti] = _ci

# Tie-breaking tile utility for heuristic discards: discard isolated honors/terminals before middle tiles
_ISOLATED_DISCARD_PENALTY_34 = np.array(
    [
        1, 2, 3, 4, 5, 4, 3, 2, 1,  # 1m..9m
        1, 2, 3, 4, 5, 4, 3, 2, 1,  # 1p..9p
        1, 2, 3, 4, 5, 4, 3, 2, 1,  # 1s..9s
        0, 0, 0, 0, 0, 0, 0,        # E, S, W, N, P, F, C
    ],
    dtype=np.int32,
)


class BattleAgent(Protocol):
    """Protocol for any pure-CPU (or batched) match-testing policy."""

    def select_actions(self, batch: ArenaBatch) -> np.ndarray | Sequence[int]:
        ...


AgentLike = BattleAgent | Callable[[ArenaBatch], np.ndarray | Sequence[int]]


def invoke_agent(agent: AgentLike, batch: ArenaBatch) -> np.ndarray:
    """Invoke either a `BattleAgent` object or a callable `fn(batch) -> actions` and validate legality."""
    if len(batch) == 0:
        return np.empty((0,), dtype=np.uint16)
    raw = agent.select_actions(batch) if hasattr(agent, "select_actions") else agent(batch)
    acts = np.asarray(raw, dtype=np.int64)
    if acts.shape != (len(batch),):
        raise ValueError(f"agent returned actions with shape {acts.shape}, expected ({len(batch)},)")
    a_space = batch.legal_mask.shape[1]
    if (acts < 0).any() or (acts >= a_space).any():
        raise ValueError(f"agent returned out-of-range action id for action_space={a_space}")
    ok = batch.legal_mask[np.arange(len(batch)), acts]
    if not ok.all():
        bad_row = int(np.flatnonzero(~ok)[0])
        raise ValueError(f"agent selected illegal action_id={int(acts[bad_row])} at sub-batch row {bad_row}")
    return acts.astype(np.uint16, copy=False)


def slice_arena_batch(batch: ArenaBatch, indices: np.ndarray) -> ArenaBatch:
    """Slice an `ArenaBatch` to a subset of waiting rows."""
    idx = np.asarray(indices, dtype=np.int64)
    return ArenaBatch(**{f.name: getattr(batch, f.name)[idx] for f in fields(ArenaBatch)})


def mask_illegal_logits(logits: np.ndarray, legal_mask: np.ndarray) -> np.ndarray:
    """Mask illegal action logits to `-inf` using `batch.legal_mask`."""
    arr = np.asarray(logits, dtype=np.float32)
    mask = np.asarray(legal_mask, dtype=bool)
    if arr.shape != mask.shape:
        raise ValueError(f"logits shape {arr.shape} != legal_mask shape {mask.shape}")
    if not mask.any(axis=1).all():
        raise ValueError("every row in legal_mask must have at least one legal action")
    return np.where(mask, arr, np.float32(-np.inf))


class FirstLegalAgent:
    """Deterministic minimal-overhead baseline agent (`argmax(legal_mask)`)."""

    def select_actions(self, batch: ArenaBatch) -> np.ndarray:
        return np.argmax(batch.legal_mask, axis=1).astype(np.uint16)


class RandomLegalAgent:
    """Pure-NumPy seeded uniform-random legal-action baseline agent."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))

    def select_actions(self, batch: ArenaBatch) -> np.ndarray:
        n, a = batch.legal_mask.shape
        if n == 0:
            return np.empty((0,), dtype=np.uint16)
        noise = self.rng.random((n, a), dtype=np.float32)
        scores = np.where(batch.legal_mask, noise, np.float32(-1.0))
        return np.argmax(scores, axis=1).astype(np.uint16)


class TsumogiriAgent:
    """Pure-CPU tsumogiri baseline: takes Tsumo/Ron wins, passes calls, and discards drawn tile."""

    def select_actions(self, batch: ArenaBatch) -> np.ndarray:
        n, a = batch.legal_mask.shape
        if n == 0:
            return np.empty((0,), dtype=np.uint16)
        is_3p = batch.scores.shape[1] == 3
        win_id = 56 if is_3p else 79
        pass_id = 58 if is_3p else 81

        out = np.argmax(batch.legal_mask, axis=1).astype(np.int64)
        rows = np.arange(n)

        # Pass on non-win opponent call prompts
        can_pass = batch.legal_mask[:, pass_id]
        out = np.where(can_pass, pass_id, out)

        # Discard drawn tile when in WaitAct (honor explicit aka slots when preserve_aka_actions=True,
        # including multi-aka rules and fuse_riichi_discard=True where 3P action space is 97 or 99)
        has_drawn = (batch.phase == 0) & (batch.drawn_tile >= 0)
        if has_drawn.any():
            drawn_tid = batch.drawn_tile.astype(np.int64)
            drawn_kind = np.clip(drawn_tid // 4, 0, 33)
            disc_id = _TILE34_TO_COMPACT27[drawn_kind] if is_3p else drawn_kind
            has_3p_aka_slots = is_3p and a in (ACTION_SPACE_3P_AKA, ACTION_SPACE_3P_AKA + 37)
            if has_3p_aka_slots:
                aka_slot = np.where(drawn_kind == 13, 60, np.where(drawn_kind == 22, 61, -1))
            elif not is_3p:
                aka_slot = np.where(
                    drawn_kind == 4,
                    34,
                    np.where(drawn_kind == 13, 35, np.where(drawn_kind == 22, 36, -1)),
                )
            else:
                aka_slot = np.full(n, -1, dtype=np.int64)

            # Determine exact red-five identity for arbitrary multi-aka rules (`copy < aka_suit`):
            # within concealed tiles of the same 5-kind, the lowest `hand_aka[suit]` tids are always red.
            aka_suit = np.where(drawn_kind == 4, 0, np.where(drawn_kind == 13, 1, np.where(drawn_kind == 22, 2, -1)))
            tids = batch.concealed_tids.astype(np.int64)
            has_tids = (tids >= 0).any(axis=1)
            smaller_same = ((tids >= 0) & ((tids // 4) == drawn_kind[:, None]) & (tids < drawn_tid[:, None])).sum(
                axis=1
            )
            suit_aka_cnt = batch.hand_aka[rows, np.clip(aka_suit, 0, 2)].astype(np.int64)
            drawn_is_aka = np.where(
                has_tids,
                (aka_suit >= 0) & (smaller_same < suit_aka_cnt),
                (drawn_tid == 16) | (drawn_tid == 52) | (drawn_tid == 88),
            )

            aka_slot_safe = np.clip(aka_slot, 0, a - 1)
            use_aka_exact = has_drawn & (aka_slot >= 0) & drawn_is_aka & batch.legal_mask[rows, aka_slot_safe]
            disc_id = np.where(use_aka_exact, aka_slot, disc_id)

            valid_disc = has_drawn & (disc_id >= 0)
            safe_id = np.clip(disc_id, 0, a - 1)
            legal_drawn = valid_disc & batch.legal_mask[rows, safe_id]

            # Fallback for custom multi-aka rules when only the red-five slot is legal
            use_aka_fallback = (
                has_drawn & (~legal_drawn) & (aka_slot >= 0) & batch.legal_mask[rows, aka_slot_safe]
            )
            out = np.where(legal_drawn, safe_id, np.where(use_aka_fallback, aka_slot, out))

        # Always take legal Ron / Tsumo win
        can_win = batch.legal_mask[:, win_id]
        out = np.where(can_win, win_id, out)
        return out.astype(np.uint16)


class FastShantenAgent:
    """Pure-CPU MahJax-LUT tile-efficiency agent (takes wins, declares Riichi, minimizes shanten).

    Uses Rust Rayon `batch_shanten_cpu` over the precomputed Base-5 MahJax LUTs — zero PyTorch
    or neural network dependencies, ideal for server smoke-testing and baseline rating calibration.
    """

    def __init__(self, *, declare_riichi: bool = True, extract_kita: bool = True) -> None:
        self.declare_riichi = bool(declare_riichi)
        self.extract_kita = bool(extract_kita)

    def select_actions(self, batch: ArenaBatch) -> np.ndarray:
        n, a = batch.legal_mask.shape
        if n == 0:
            return np.empty((0,), dtype=np.uint16)
        is_3p = a in (ACTION_SPACE_3P, ACTION_SPACE_3P_AKA)
        if not is_3p and a != ACTION_SPACE_4P:
            raise ValueError(f"unsupported action_space={a}")

        win_id = 56 if is_3p else 79
        riichi_id = 27 if is_3p else 37
        pass_id = 58 if is_3p else 81

        out = np.argmax(batch.legal_mask, axis=1).astype(np.int64)

        # Default pass on opponent call prompts unless win is legal
        out = np.where(batch.legal_mask[:, pass_id], pass_id, out)

        # Evaluate all legal discards (including optional preserve_aka_actions red-5 slots!)
        if is_3p:
            disc_aids = np.array([*range(27), *([60, 61] if a == ACTION_SPACE_3P_AKA else [])], dtype=np.int64)
            aid_to_k34 = np.array([*_COMPACT27_TO_TILE34.tolist(), *([13, 22] if a == ACTION_SPACE_3P_AKA else [])], dtype=np.int64)
            aka_pen = np.array([0] * 27 + ([2, 2] if a == ACTION_SPACE_3P_AKA else []), dtype=np.int32)
        else:
            disc_aids = np.arange(37, dtype=np.int64)
            aid_to_k34 = np.array([*range(34), 4, 13, 22], dtype=np.int64)
            aka_pen = np.array([0] * 34 + [2, 2, 2], dtype=np.int32)

        disc_mask = batch.legal_mask[:, disc_aids]
        cand_rows, cand_pos = np.nonzero(disc_mask)
        if len(cand_rows) > 0:
            cand_k34 = aid_to_k34[cand_pos]
            hands_after = batch.hand_counts[cand_rows].copy()
            pos_mask = hands_after[np.arange(len(cand_rows)), cand_k34] > 0
            hands_after[np.arange(len(cand_rows))[pos_mask], cand_k34[pos_mask]] -= 1
            n_melds_self = batch.meld_counts[cand_rows, 0]
            sh_fn = batch_shanten_3p_cpu if is_3p else batch_shanten_cpu
            sh_after = sh_fn(hands_after, n_melds=n_melds_self).astype(np.int32)

            # Score each discard: lower `(shanten * 16 + middle_tile_penalty + aka_discard_penalty)` is better
            cost_grid = np.full((n, len(disc_aids)), 1_000_000, dtype=np.int32)
            cost_grid[cand_rows, cand_pos] = (
                sh_after * 16 + _ISOLATED_DISCARD_PENALTY_34[cand_k34] + aka_pen[cand_pos]
            )
            best_disc = disc_aids[np.argmin(cost_grid, axis=1)]
            has_any_disc = disc_mask.any(axis=1)
            out = np.where(has_any_disc, best_disc, out)

        if is_3p and self.extract_kita:
            out = np.where(batch.legal_mask[:, 59], 59, out)
        if self.declare_riichi:
            out = np.where(batch.legal_mask[:, riichi_id], riichi_id, out)
        out = np.where(batch.legal_mask[:, win_id], win_id, out)
        return out.astype(np.uint16)


def create_cpu_onnx_session(
    model_path: str | Path,
    *,
    intra_op_threads: int = 1,
    inter_op_threads: int = 1,
    enable_mem_pattern: bool = True,
) -> Any:
    """Create a pure-CPU `onnxruntime.InferenceSession` tuned to coexist with Rayon `VecEnv` workers.

    Install optional CPU server dependencies via:
        `pip install "bakkai-mahjong-arena[cpu]"`
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Pure-CPU ONNX inference requires `onnxruntime`. "
            "Install it via `pip install \"bakkai-mahjong-arena[cpu]\"`."
        ) from exc

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(intra_op_threads))
    opts.inter_op_num_threads = max(1, int(inter_op_threads))
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_mem_pattern = bool(enable_mem_pattern)
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


class OnnxPolicyAgent:
    """Model-agnostic pure-CPU ONNX Runtime policy wrapper for server battle testing.

    Supply any custom `feature_fn(batch: ArenaBatch) -> dict[str, np.ndarray]` matching your
    exported `.onnx` graph's input names; illegal actions are automatically masked via `legal_mask`.
    """

    def __init__(
        self,
        session_or_path: Any | str | Path,
        feature_fn: Callable[[ArenaBatch], dict[str, np.ndarray]],
        *,
        logits_output: str | int = 0,
        temperature: float = 0.0,
        seed: int = 0,
        intra_op_threads: int = 1,
    ) -> None:
        if isinstance(session_or_path, (str, Path)):
            self.session = create_cpu_onnx_session(session_or_path, intra_op_threads=intra_op_threads)
        else:
            self.session = session_or_path
        self.feature_fn = feature_fn
        self.logits_output = logits_output
        self.temperature = float(temperature)
        self.rng = np.random.default_rng(int(seed))

    def select_actions(self, batch: ArenaBatch) -> np.ndarray:
        if len(batch) == 0:
            return np.empty((0,), dtype=np.uint16)
        feeds = self.feature_fn(batch)
        if isinstance(self.logits_output, str):
            raw_logits = self.session.run([self.logits_output], feeds)[0]
        else:
            raw_logits = self.session.run(None, feeds)[int(self.logits_output)]
        legal = np.asarray(batch.legal_mask, dtype=bool)
        n, act_dim = legal.shape
        logits64 = np.asarray(raw_logits, dtype=np.float64)
        if logits64.shape != legal.shape:
            raise ValueError(f"ONNX logits shape {logits64.shape} != legal_mask shape {legal.shape}")
        finite_legal = legal & np.isfinite(logits64)
        bad_rows = ~finite_legal.any(axis=1)
        if self.temperature <= 0.0:
            safe_scores = np.where(finite_legal, logits64, -np.inf)
            chosen = np.argmax(safe_scores, axis=1)
            if bad_rows.any():
                chosen = np.where(bad_rows, np.argmax(legal, axis=1), chosen)
            return chosen.astype(np.uint16)

        scaled = np.where(finite_legal, logits64 / float(self.temperature), -np.inf)
        row_max = np.where(bad_rows, 0.0, np.max(scaled, axis=1))
        exps = np.where(finite_legal, np.exp(scaled - row_max[:, None]), 0.0)
        denom = exps.sum(axis=1, keepdims=True)
        zero_or_bad = (denom[:, 0] <= 0.0) | (~np.isfinite(denom[:, 0])) | bad_rows
        probs = np.divide(exps, np.where(zero_or_bad[:, None], 1.0, denom))
        if zero_or_bad.any():
            legal_f = legal[zero_or_bad].astype(np.float64)
            legal_cnt = np.maximum(legal_f.sum(axis=1, keepdims=True), 1.0)
            probs[zero_or_bad] = legal_f / legal_cnt
        cdf = np.cumsum(probs, axis=1)
        has_any_legal = legal.any(axis=1)
        last_legal = act_dim - 1 - np.argmax(legal[:, ::-1], axis=1)
        valid_rows = np.nonzero(has_any_legal)[0]
        cdf[valid_rows, last_legal[valid_rows]] = 1.0
        u = self.rng.random((n, 1), dtype=np.float64)
        chosen = np.argmax((cdf > u) & legal, axis=1)
        return chosen.astype(np.uint16)


@dataclass(frozen=True)
class AgentStanding:
    """Aggregated battle statistics for one agent across a series."""

    agent_index: int
    name: str
    games: int
    mean_pt: float
    se_pt: float
    ci95_pt: tuple[float, float]
    mean_score: float
    mean_rank: float
    rank_rates: tuple[float, ...]


@dataclass(frozen=True)
class BattleSummary:
    """Complete result of `run_cpu_battle` or `run_duplicate_battle`."""

    num_players: int
    num_games: int
    num_deals: int
    duplicate: bool
    total_decisions: int
    elapsed_seconds: float
    standings: tuple[AgentStanding, ...]
    matches: tuple[FinishedMatch, ...]
    match_seat_agents: tuple[tuple[int, ...], ...]

    def format_table(self) -> str:
        hdr = f"{'Agent':<20} {'Games':>6} {'Mean pt':>10} {'95% CI':>18} {'AvgRank':>8} {'Top1%':>7}"
        lines = [hdr, "-" * len(hdr)]
        for st in self.standings:
            ci_str = f"[{st.ci95_pt[0]:+.1f}, {st.ci95_pt[1]:+.1f}]"
            lines.append(
                f"{st.name:<20} {st.games:>6d} {st.mean_pt:>+10.1f} {ci_str:>18} "
                f"{st.mean_rank:>8.3f} {st.rank_rates[0] * 100.0:>6.1f}%"
            )
        return "\n".join(lines)


def _summarize_series(
    *,
    num_players: int,
    names: Sequence[str],
    records: list[tuple[FinishedMatch, tuple[int, ...]]],
    duplicate: bool,
    num_deals: int,
    total_decisions: int,
    elapsed_seconds: float,
) -> BattleSummary:
    n_games = len(records)
    pts_by_agent: list[list[float]] = [[] for _ in range(num_players)]
    scores_by_agent: list[list[float]] = [[] for _ in range(num_players)]
    ranks_by_agent: list[list[int]] = [[] for _ in range(num_players)]
    frac_ranks_by_agent: list[list[float]] = [[] for _ in range(num_players)]
    deal_pts_by_agent: list[dict[int, list[float]]] = [{} for _ in range(num_players)]

    for fm, seat_agents in records:
        tie_counts: dict[int, int] = {}
        for rk0 in fm.ranks:
            tie_counts[int(rk0)] = tie_counts.get(int(rk0), 0) + 1
        for seat in range(num_players):
            ag = seat_agents[seat]
            pt = float(fm.payoffs_pt[seat])
            rk0 = int(fm.ranks[seat])
            pts_by_agent[ag].append(pt)
            scores_by_agent[ag].append(float(fm.scores[seat]))
            ranks_by_agent[ag].append(rk0 + 1)
            frac_ranks_by_agent[ag].append((rk0 + 1) + (tie_counts[rk0] - 1) / 2.0)
            deal_pts_by_agent[ag].setdefault(int(fm.seed), []).append(pt)

    standings: list[AgentStanding] = []
    for ag in range(num_players):
        pts = np.asarray(pts_by_agent[ag], dtype=np.float64)
        scs = np.asarray(scores_by_agent[ag], dtype=np.float64)
        rks = np.asarray(ranks_by_agent[ag], dtype=np.int32)
        frac_rks = np.asarray(frac_ranks_by_agent[ag], dtype=np.float64)
        mean_pt = float(pts.mean()) if len(pts) else 0.0

        if duplicate:
            # Deal-clustered SE: average across the P rotations of each deal seed first
            deal_means = np.asarray([np.mean(v) for v in deal_pts_by_agent[ag].values()], dtype=np.float64)
            se_pt = float(deal_means.std(ddof=1) / math.sqrt(len(deal_means))) if len(deal_means) > 1 else 0.0
        else:
            se_pt = float(pts.std(ddof=1) / math.sqrt(len(pts))) if len(pts) > 1 else 0.0

        ci = (mean_pt - 1.96 * se_pt, mean_pt + 1.96 * se_pt)
        rank_rates = tuple(float((rks == (r + 1)).mean()) if len(rks) else 0.0 for r in range(num_players))
        standings.append(
            AgentStanding(
                agent_index=ag,
                name=names[ag],
                games=len(pts),
                mean_pt=mean_pt,
                se_pt=se_pt,
                ci95_pt=ci,
                mean_score=float(scs.mean()) if len(scs) else 0.0,
                mean_rank=float(frac_rks.mean()) if len(frac_rks) else 0.0,
                rank_rates=rank_rates,
            )
        )

    return BattleSummary(
        num_players=num_players,
        num_games=n_games,
        num_deals=num_deals,
        duplicate=duplicate,
        total_decisions=total_decisions,
        elapsed_seconds=elapsed_seconds,
        standings=tuple(standings),
        matches=tuple(fm for fm, _ in records),
        match_seat_agents=tuple(sa for _, sa in records),
    )


def _run_vec_pass(
    agents: Sequence[AgentLike],
    *,
    target_games: int,
    num_envs: int,
    game_mode: str,
    rule: GameRule | str | None,
    base_seed: int,
    seed_stride: int,
    skip_single_action: bool,
    auto_win: bool,
    threads: int,
    fixed_rotation: int | None,
    rotate_seats: bool,
) -> tuple[list[tuple[FinishedMatch, tuple[int, ...]]], int]:
    eff_envs = max(1, min(int(num_envs), int(target_games)))
    vec = VecEnv(
        eff_envs,
        base_seed=int(base_seed),
        game_mode=game_mode,
        rule=rule,
        skip_single_action=skip_single_action,
        auto_win=auto_win,
        record_mjai_log=False,
        threads=int(threads),
        seed_stride=int(seed_stride),
        stop_on_done=True,
    )
    np_players = vec.num_players
    if len(agents) != np_players:
        raise ValueError(f"game_mode={game_mode!r} requires {np_players} agents, got {len(agents)}")

    collected: dict[int, tuple[FinishedMatch, tuple[int, ...]]] = {}
    launched = eff_envs
    decisions = 0

    def seat_map_for_gid(gid: int) -> tuple[int, ...]:
        if fixed_rotation is not None:
            rot = fixed_rotation % np_players
        elif rotate_seats:
            rot = gid % np_players
        else:
            rot = 0
        return tuple((s + rot) % np_players for s in range(np_players))

    while len(collected) < target_games:
        batch = vec.observe()
        n = len(batch)
        if n == 0:
            done_matches = vec.step([])
            if not done_matches:
                break
        else:
            actions = np.argmax(batch.legal_mask, axis=1).astype(np.uint16)

            # Query agents for active games (`stop_on_done=True` ensures no overflow slots run)
            active_mask = batch.game_id < target_games
            if active_mask.any():
                decisions += int(active_mask.sum())
                if fixed_rotation is not None:
                    rot_arr = np.full(n, fixed_rotation % np_players, dtype=np.int64)
                elif rotate_seats:
                    rot_arr = (batch.game_id % np_players).astype(np.int64)
                else:
                    rot_arr = np.zeros(n, dtype=np.int64)
                row_agent = (batch.seat.astype(np.int64) + rot_arr) % np_players

                for ag_idx in range(np_players):
                    sub_rows = np.flatnonzero(active_mask & (row_agent == ag_idx))
                    if len(sub_rows) > 0:
                        sub_batch = slice_arena_batch(batch, sub_rows)
                        actions[sub_rows] = invoke_agent(agents[ag_idx], sub_batch)

            done_matches = vec.step(actions)
        to_reset: list[int] = []
        for fm in done_matches:
            gid = int(fm.game_id)
            if gid < target_games and gid not in collected:
                collected[gid] = (fm, seat_map_for_gid(gid))
            if launched < target_games:
                to_reset.append(int(fm.env))
                launched += 1
        if to_reset:
            vec.reset_envs(to_reset)

    missing = [gid for gid in range(target_games) if gid not in collected]
    if missing:
        raise RuntimeError(
            f"vectorized battle terminated early after completing {len(collected)}/{target_games} games "
            f"(missing game IDs starting with {missing[:5]})"
        )
    ordered = [collected[gid] for gid in range(target_games)]
    return ordered, decisions


def run_cpu_battle(
    agents: Sequence[AgentLike],
    *,
    num_games: int = 64,
    num_envs: int = 32,
    game_mode: str = "4p-red-half",
    rule: GameRule | str | None = None,
    base_seed: int = 1,
    seed_stride: int = 1000,
    rotate_seats: bool = True,
    skip_single_action: bool = True,
    auto_win: bool = False,
    threads: int = 0,
    agent_names: Sequence[str] | None = None,
) -> BattleSummary:
    """Run `num_games` parallel CPU matches across `agents` with zero short-game completion bias."""
    if num_games < 1:
        raise ValueError("num_games must be >= 1")
    np_players = len(agents)
    names = tuple(agent_names) if agent_names is not None else tuple(f"agent_{i}" for i in range(np_players))
    if len(names) != np_players:
        raise ValueError("agent_names length must match agents length")

    t0 = time.monotonic()
    records, total_decisions = _run_vec_pass(
        agents,
        target_games=int(num_games),
        num_envs=int(num_envs),
        game_mode=game_mode,
        rule=rule,
        base_seed=int(base_seed),
        seed_stride=int(seed_stride),
        skip_single_action=skip_single_action,
        auto_win=auto_win,
        threads=int(threads),
        fixed_rotation=None,
        rotate_seats=rotate_seats,
    )
    elapsed = time.monotonic() - t0
    return _summarize_series(
        num_players=np_players,
        names=names,
        records=records,
        duplicate=False,
        num_deals=int(num_games),
        total_decisions=total_decisions,
        elapsed_seconds=elapsed,
    )


def run_duplicate_battle(
    agents: Sequence[AgentLike],
    *,
    num_deals: int = 16,
    num_envs: int = 32,
    game_mode: str = "4p-red-half",
    rule: GameRule | str | None = None,
    base_seed: int = 1,
    seed_stride: int = 1000,
    skip_single_action: bool = True,
    auto_win: bool = False,
    threads: int = 0,
    agent_names: Sequence[str] | None = None,
) -> BattleSummary:
    """Run variance-reduced duplicate-deal evaluation (`num_deals * P` total games).

    Every deal seed `d` (`0..num_deals-1`) is replayed `P` times across all `P` cyclic seat
    rotations so every agent experiences the exact same walls in every seat (`East/South/West/North`).
    """
    if num_deals < 1:
        raise ValueError("num_deals must be >= 1")
    np_players = len(agents)
    names = tuple(agent_names) if agent_names is not None else tuple(f"agent_{i}" for i in range(np_players))
    if len(names) != np_players:
        raise ValueError("agent_names length must match agents length")

    t0 = time.monotonic()
    all_records: list[tuple[FinishedMatch, tuple[int, ...]]] = []
    total_decisions = 0
    expected_seeds: set[int] | None = None

    for rot in range(np_players):
        recs, decs = _run_vec_pass(
            agents,
            target_games=int(num_deals),
            num_envs=int(num_envs),
            game_mode=game_mode,
            rule=rule,
            base_seed=int(base_seed),
            seed_stride=int(seed_stride),
            skip_single_action=skip_single_action,
            auto_win=auto_win,
            threads=int(threads),
            fixed_rotation=rot,
            rotate_seats=False,
        )
        rot_seeds = {int(fm.seed) for fm, _ in recs}
        if expected_seeds is None:
            expected_seeds = rot_seeds
        elif rot_seeds != expected_seeds:  # pragma: no cover
            raise RuntimeError("duplicate deal seed mismatch across rotations")
        all_records.extend(recs)
        total_decisions += decs

    elapsed = time.monotonic() - t0
    return _summarize_series(
        num_players=np_players,
        names=names,
        records=all_records,
        duplicate=True,
        num_deals=int(num_deals),
        total_decisions=total_decisions,
        elapsed_seconds=elapsed,
    )


__all__ = [
    "AgentStanding",
    "BattleAgent",
    "BattleSummary",
    "FastShantenAgent",
    "FirstLegalAgent",
    "OnnxPolicyAgent",
    "RandomLegalAgent",
    "TsumogiriAgent",
    "create_cpu_onnx_session",
    "invoke_agent",
    "mask_illegal_logits",
    "run_cpu_battle",
    "run_duplicate_battle",
    "slice_arena_batch",
]
