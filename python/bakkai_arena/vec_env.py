"""High-throughput Python wrappers for ``ArenaVecEnv``, ``ArenaRolloutPool``, and ``ArenaGame``."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
from typing import Any, Sequence

import numpy as np

from . import _native
from .lut import _unpack_v5_dict
from .rules import GameRule, preset_rule

try:
    import orjson as _orjson

    def _loads(raw: str | bytes) -> Any:
        return _orjson.loads(raw)
except Exception:  # pragma: no cover

    def _loads(raw: str | bytes) -> Any:
        return json.loads(raw)


def _unpack_dict(raw: dict[str, tuple[bytes, str, list[int]]]) -> dict[str, np.ndarray]:
    return {
        name: np.frombuffer(buf, dtype=np.dtype(dtype)).reshape(shape)
        for name, (buf, dtype, shape) in raw.items()
    }


@dataclass(frozen=True)
class ArenaBatch:
    """Model-agnostic batch of pending decisions across active tables (`N` waiting seat rows).

    All arrays are zero-copy read-only NumPy views backed by Rust-allocated bytes.
    """

    env: np.ndarray                 # [N] uint32
    seat: np.ndarray                # [N] uint8
    game_id: np.ndarray             # [N] uint64
    phase: np.ndarray               # [N] uint8 (0=WaitAct, 1=WaitResponse)
    round_wind: np.ndarray          # [N] uint8 (0=E, 1=S, 2=W, 3=N)
    kyoku: np.ndarray               # [N] uint8 (0..P-1)
    honba: np.ndarray               # [N] uint8
    riichi_sticks: np.ndarray       # [N] uint32
    oya: np.ndarray                 # [N] uint8 (viewer-relative dealer offset 0..P-1)
    wall_remaining: np.ndarray      # [N] uint8
    drawn_tile: np.ndarray          # [N] int16 (-1 or 0..135)
    last_discard: np.ndarray        # [N] int16 (-1 or 0..135)
    last_discard_seat: np.ndarray   # [N] int8 (-1 or viewer-relative 0..P-1)
    hand_counts: np.ndarray         # [N, 34] uint8
    hand_aka: np.ndarray            # [N, 3] uint8
    concealed_tids: np.ndarray      # [N, 14] int16 (-1 padded)
    shanten: np.ndarray             # [N] int8 (-1..8)
    wait_mask: np.ndarray           # [N, 34] bool
    scores: np.ndarray              # [N, P] int32 (viewer-relative)
    riichi_declared: np.ndarray     # [N, P] bool (viewer-relative)
    double_riichi: np.ndarray       # [N, P] bool (viewer-relative)
    ippatsu: np.ndarray             # [N, P] bool (viewer-relative)
    riichi_stage: np.ndarray        # [N] bool (self waiting for riichi discard)
    furiten_doujun: np.ndarray      # [N] bool
    furiten_riichi: np.ndarray      # [N] bool
    forbidden_discards: np.ndarray  # [N, 34] bool (kuikae)
    kan_mask: np.ndarray            # [N, 34] bool (legal kan tile34s)
    meld_counts: np.ndarray         # [N, P] uint8 (viewer-relative)
    melds: np.ndarray               # [N, P, 4, 5] int16
    meld_from_who: np.ndarray       # [N, P, 4] int8 (viewer-relative)
    meld_opened: np.ndarray         # [N, P, 4] bool
    meld_called_tile: np.ndarray    # [N, P, 4] int16
    kita_tiles: np.ndarray          # [N, P, 4] int16 (3P nukidora)
    discards: np.ndarray            # [N, P, 28] int16
    discard_tsumogiri: np.ndarray   # [N, P, 28] bool
    discard_riichi: np.ndarray      # [N, P, 28] bool
    dora_indicators: np.ndarray     # [N, 5] int16
    legal_mask: np.ndarray          # [N, A] bool (A=82 for 4P, 60/62 for 3P)

    def __len__(self) -> int:
        return int(self.env.shape[0])

    def to_torch(
        self,
        device: str | Any = "cpu",
        *,
        pin_memory: bool = False,
        non_blocking: bool = True,
    ) -> dict[str, Any]:
        """Convert all batch arrays into PyTorch tensors (with optional pinned H2D async streaming)."""
        import torch

        dev = torch.device(device)
        out: dict[str, torch.Tensor] = {}
        for f in fields(self):
            arr = getattr(self, f.name)
            if arr.dtype == np.uint32:
                t = torch.from_numpy(arr.astype(np.int64, copy=True))
            elif arr.dtype == np.uint64:
                t = torch.from_numpy(arr.astype(np.int64, copy=True))
            else:
                t = torch.from_numpy(arr.copy())
            if pin_memory and dev.type == "cuda":
                t = t.pin_memory()
            if dev.type != "cpu":
                t = t.to(device=dev, non_blocking=non_blocking)
            out[f.name] = t
        return out


@dataclass(frozen=True)
class MatchKyokuStats:
    """Zero-JSON per-seat match statistics accumulated directly inside Rust `ArenaVecEnv`."""

    kyokus: list[int]
    riichi: list[int]
    furo: list[int]
    wins: list[int]
    dealins: list[int]
    furo_wins: list[int]
    mangan_dealins: list[int]
    win_pts_sum: list[int]
    win_pts_cnt: list[int]
    dealin_pts_sum: list[int]
    dealin_pts_cnt: list[int]
    south_mid_kyokus: list[int]
    south_mid_dealins: list[int]
    south_4th_kyokus: list[int]
    south_4th_wins: list[int]
    south_4th_dealins: list[int]
    zero_win: list[bool]


@dataclass(frozen=True)
class V5RowPayload:
    """Per-decision payload returned by `VecEnv.observe_v5_batch`."""

    row_idx: int
    env: int
    seat: int
    immediate_action_id: int | None
    features: dict[str, Any] | None


@dataclass(frozen=True)
class FinishedMatch:
    env: int
    game_id: int
    seed: int
    scores: list[int]
    ranks: list[int]
    payoffs_pt: list[int]
    stats: MatchKyokuStats | None = None
    mjai_log: list[str] = field(default_factory=list)


def _finished_from_dict(item: dict[str, Any]) -> FinishedMatch:
    raw_stats = item.get("stats")
    stats = MatchKyokuStats(**raw_stats) if isinstance(raw_stats, dict) else raw_stats
    return FinishedMatch(
        env=int(item["env"]),
        game_id=int(item["game_id"]),
        seed=int(item["seed"]),
        scores=list(item["scores"]),
        ranks=list(item["ranks"]),
        payoffs_pt=list(item["payoffs_pt"]),
        stats=stats,
        mjai_log=list(item.get("mjai_log", [])),
    )


@dataclass(frozen=True)
class BranchOutcome:
    branch_idx: int
    viewer_seat: int
    root_action_id: int
    done: bool
    match_done: bool
    scores: list[int]
    viewer_score_delta: int
    ranks: list[int]
    payoffs_pt: list[int]


class VecEnv:
    """GIL-free Rayon-parallel vectorized Mahjong environment for RL & inference servers.

    In 4P games, all slots use the same optional sequence of 136-tile walls, one
    per hand, then resume seeded shuffling. A new match starts at the first wall.
    If no rows need decisions but `all_done` is false, call `step([])` to collect
    matches that finished automatically.
    """

    def __init__(
        self,
        num_envs: int = 1,
        *,
        base_seed: int = 1,
        game_mode: str = "4p-red-half",
        rule: GameRule | str | None = None,
        skip_single_action: bool = False,
        auto_win: bool = False,
        record_mjai_log: bool = False,
        threads: int = 0,
        seed_stride: int = 1000,
        preserve_aka_actions: bool = False,
        seeds: Sequence[int] | None = None,
        stop_on_done: bool = False,
        fuse_riichi_discard: bool = False,
        enable_v5_tracker: bool = False,
        track_kyoku_stats: bool = True,
        walls: Sequence[Sequence[int]] | None = None,
    ) -> None:
        resolved_rule = preset_rule(rule) if isinstance(rule, str) else rule
        seed_list = None if seeds is None else [int(s) for s in seeds]
        wall_list = None if walls is None else [[int(t) for t in w] for w in walls]
        eff_envs = len(seed_list) if seed_list is not None else int(num_envs)
        self._native = _native.NativeVecEnv(
            eff_envs,
            base_seed=base_seed,
            game_mode=game_mode,
            rule=resolved_rule,
            skip_single_action=skip_single_action,
            auto_win=auto_win,
            record_mjai_log=record_mjai_log,
            threads=threads,
            seed_stride=seed_stride,
            preserve_aka_actions=preserve_aka_actions,
            seeds=seed_list,
            stop_on_done=stop_on_done,
            fuse_riichi_discard=fuse_riichi_discard,
            enable_v5_tracker=enable_v5_tracker,
            track_kyoku_stats=track_kyoku_stats,
            walls=wall_list,
        )

    @property
    def num_envs(self) -> int:
        return int(self._native.num_envs())

    @property
    def num_players(self) -> int:
        return int(self._native.num_players())

    @property
    def action_space(self) -> int:
        return int(self._native.action_space())

    @property
    def games_finished(self) -> int:
        return int(self._native.games_finished())

    @property
    def illegal_action_count(self) -> int:
        return int(self._native.illegal_action_count())

    @property
    def all_done(self) -> bool:
        return bool(self._native.all_done())

    @property
    def rule(self) -> GameRule:
        return self._native.rule()

    @property
    def preserve_aka_actions(self) -> bool:
        return bool(self._native.preserve_aka_actions())

    def pending_rows(self) -> list[tuple[int, int]]:
        return [(int(e), int(s)) for e, s in self._native.pending_rows()]

    def reset_envs(
        self,
        env_indices: Sequence[int],
        seeds: Sequence[int] | None = None,
    ) -> None:
        self._native.reset_envs(
            [int(i) for i in env_indices],
            None if seeds is None else [int(s) for s in seeds],
        )

    def observe(self) -> ArenaBatch:
        return ArenaBatch(**_unpack_dict(self._native.observe()))

    def observe_v5_batch(self, row_filter: Sequence[int] | None = None) -> list[V5RowPayload]:
        rf = None if row_filter is None else [int(i) for i in row_filter]
        raw = self._native.observe_v5_batch(rf)
        return [
            V5RowPayload(
                row_idx=int(r["row_idx"]),
                env=int(r["env"]),
                seat=int(r["seat"]),
                immediate_action_id=r["immediate_action_id"],
                features=_unpack_v5_dict(r["features"]),
            )
            for r in raw
        ]

    def drain_event_words(self) -> list[list[int]]:
        return [list(w) for w in self._native.drain_event_words()]

    def drain_mjai_for_seat(self, env: int, seat: int) -> list[str]:
        return list(self._native.drain_mjai_for_seat(int(env), int(seat)))

    def drain_mjai_batch(self, targets: Sequence[tuple[int, int]]) -> list[list[str]]:
        return [
            list(lines)
            for lines in self._native.drain_mjai_batch([(int(e), int(s)) for e, s in targets])
        ]

    def raw_legal_actions(self, env: int, seat: int) -> list[_native.Action] | None:
        return self._native.raw_legal_actions(int(env), int(seat))

    def resolve_v5_action(
        self,
        env: int,
        seat: int,
        act46: int,
        kan_t34: int | None = None,
    ) -> _native.Action | None:
        return self._native.resolve_v5_action(
            int(env),
            int(seat),
            int(act46),
            None if kan_t34 is None else int(kan_t34),
        )

    def resolve_mjai_action_id(self, env: int, seat: int, mjai_json: str) -> int:
        return int(self._native.resolve_mjai_action_id(int(env), int(seat), mjai_json))

    def step(self, action_ids: np.ndarray | Sequence[int]) -> list[FinishedMatch]:
        acts = _checked_uint_list(action_ids, bits=16, name="action_ids")
        raw = self._native.step(acts)
        return [_finished_from_dict(item) for item in raw]

    def step_actions(self, actions: Sequence[_native.Action]) -> list[FinishedMatch]:
        raw = self._native.step_actions(list(actions))
        return [_finished_from_dict(item) for item in raw]

    def spawn_rollouts(
        self,
        env_idx: int,
        viewer_seats: list[int] | np.ndarray,
        root_action_ids: list[int] | np.ndarray,
        seeds: list[int] | np.ndarray,
        *,
        stop_at_kyoku_end: bool = True,
        threads: int = 0,
    ) -> "RolloutPool":
        pool = self._native.spawn_rollouts(
            int(env_idx),
            _checked_uint_list(viewer_seats, bits=8, name="viewer_seats"),
            _checked_uint_list(root_action_ids, bits=16, name="root_action_ids"),
            _checked_uint_list(seeds, bits=64, name="seeds"),
            stop_at_kyoku_end=stop_at_kyoku_end,
            threads=threads,
        )
        return RolloutPool(pool)


def _checked_uint_list(values: np.ndarray | Sequence[int], *, bits: int, name: str) -> list[int]:
    """Convert an integer array/sequence into Python ints after verifying bounds ``[0, 2**bits - 1]``."""
    max_val = (1 << bits) - 1
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {values.shape}")
        if values.dtype == np.bool_ or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{name} must contain integer values, got dtype {values.dtype}")
        if values.size == 0:
            return []
        lo = int(values.min())
        hi = int(values.max())
        if lo < 0 or hi > max_val:
            raise ValueError(f"{name} values must be in [0, {max_val}], got range [{lo}, {hi}]")
        return values.tolist()
    out: list[int] = []
    for item in values:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"{name} must contain integer values, got {type(item).__name__}")
        iv = int(item)
        if iv < 0 or iv > max_val:
            raise ValueError(f"{name} value {iv} out of range [0, {max_val}]")
        out.append(iv)
    return out


class RolloutPool:
    """Parallel counterfactual / Monte-Carlo branch simulator forked from a live game state."""

    def __init__(self, native_pool: Any) -> None:
        self._native = native_pool

    @classmethod
    def from_riichi_env(
        cls,
        env: _native.RiichiEnv,
        viewer_seats: list[int] | np.ndarray,
        root_action_ids: list[int] | np.ndarray,
        seeds: list[int] | np.ndarray,
        *,
        skip_single_action: bool = True,
        auto_win: bool = True,
        stop_at_kyoku_end: bool = True,
        threads: int = 0,
        preserve_aka_actions: bool = False,
    ) -> "RolloutPool":
        pool = _native.NativeRolloutPool.from_riichi_env(
            env,
            _checked_uint_list(viewer_seats, bits=8, name="viewer_seats"),
            _checked_uint_list(root_action_ids, bits=16, name="root_action_ids"),
            _checked_uint_list(seeds, bits=64, name="seeds"),
            skip_single_action=skip_single_action,
            auto_win=auto_win,
            stop_at_kyoku_end=stop_at_kyoku_end,
            threads=threads,
            preserve_aka_actions=preserve_aka_actions,
        )
        return cls(pool)

    @property
    def num_branches(self) -> int:
        return int(self._native.num_branches())

    @property
    def all_done(self) -> bool:
        return bool(self._native.all_done())

    def observe(self) -> ArenaBatch:
        return ArenaBatch(**_unpack_dict(self._native.observe()))

    def step(self, action_ids: np.ndarray | list[int]) -> int:
        acts = _checked_uint_list(action_ids, bits=16, name="action_ids")
        return int(self._native.step(acts))

    def outcomes(self) -> list[BranchOutcome | None]:
        return [None if item is None else BranchOutcome(**item) for item in self._native.outcomes()]


class ArenaGame:
    """Deterministic revision-guarded match engine with seat-masked views and stateless protocol."""

    def __init__(
        self,
        mode: str = "yonma",
        round_mode: str = "south",
        seed_hex: str = "0000000000000001",
        *,
        rule: GameRule | str | None = None,
        wall: list[int] | None = None,
        match_id: str | None = None,
        record_bkr: bool = True,
        record_pass_meta: bool = False,
        include_sidecar: bool = False,
        saki_table_variant: bool = False,
    ) -> None:
        resolved_rule = preset_rule(rule) if isinstance(rule, str) else rule
        self._native = _native.ArenaGame(
            mode=mode,
            round_mode=round_mode,
            seed_hex=seed_hex,
            rule=resolved_rule,
            wall=wall,
            match_id=match_id,
            record_bkr=bool(record_bkr),
            record_pass_meta=bool(record_pass_meta),
            include_sidecar=bool(include_sidecar),
            saki_table_variant=bool(saki_table_variant),
        )

    @property
    def match_id(self) -> str:
        return str(self._native.match_id())

    @property
    def revision(self) -> int:
        return int(self._native.revision())

    @property
    def active_seats(self) -> list[int]:
        return [int(s) for s in self._native.active_seats()]

    def done(self) -> bool:
        return bool(self._native.is_done())

    def snapshot(self) -> dict[str, Any]:
        return _loads(self._native.snapshot_json())

    def referee_snapshot(self) -> dict[str, Any]:
        return _loads(self._native.referee_snapshot_json())

    def seat_view(
        self,
        seat: int,
        *,
        since_event_idx: int = 0,
        include_mjai: bool = False,
        since_mjai_idx: int = 0,
    ) -> dict[str, Any]:
        return _loads(
            self._native.seat_view_json(
                int(seat),
                since_event_idx=int(since_event_idx),
                include_mjai=bool(include_mjai),
                since_mjai_idx=int(since_mjai_idx),
            )
        )

    def decision_request(
        self,
        seat: int,
        *,
        deadline_ms: int | None = None,
        since_event_idx: int = 0,
        include_mjai: bool = False,
        since_mjai_idx: int = 0,
    ) -> dict[str, Any] | None:
        raw = self._native.decision_request_json(
            int(seat),
            deadline_ms=None if deadline_ms is None else int(deadline_ms),
            since_event_idx=int(since_event_idx),
            include_mjai=bool(include_mjai),
            since_mjai_idx=int(since_mjai_idx),
        )
        return None if raw is None else _loads(raw)

    def pending_requests(
        self,
        *,
        deadline_ms: int | None = None,
        since_event_idx: int = 0,
        include_mjai: bool = False,
        since_mjai_idx: int = 0,
    ) -> list[dict[str, Any]]:
        return _loads(
            self._native.pending_requests_json(
                deadline_ms=None if deadline_ms is None else int(deadline_ms),
                since_event_idx=int(since_event_idx),
                include_mjai=bool(include_mjai),
                since_mjai_idx=int(since_mjai_idx),
            )
        )

    def binary_decision_request(
        self,
        seat: int,
        *,
        deadline_ms: int | None = None,
        max_event_window: int = 64,
    ) -> bytes | None:
        return self._native.binary_decision_request(
            int(seat),
            deadline_ms=None if deadline_ms is None else int(deadline_ms),
            max_event_window=int(max_event_window),
        )

    def submit_binary(
        self,
        action_bytes: bytes,
        *,
        expected_seat: int | None = None,
        expected_revision: int | None = None,
        expected_match_id: str | None = None,
    ) -> bytes:
        return self._native.submit_binary(
            action_bytes,
            expected_seat=None if expected_seat is None else int(expected_seat),
            expected_revision=None if expected_revision is None else int(expected_revision),
            expected_match_id=expected_match_id,
        )

    def candidates(self, seat: int) -> list[dict[str, Any]]:
        return _loads(self._native.candidates_json(int(seat)))

    def submit(
        self,
        revision: int,
        seat: int,
        candidate_id: str,
        *,
        request_id: str | None = None,
        dt_ms: int = 0,
    ) -> dict[str, Any]:
        return _loads(
            self._native.submit_json(
                int(revision),
                int(seat),
                str(candidate_id),
                request_id=request_id,
                dt_ms=int(dt_ms),
            )
        )

    def apply_timeout(self, seat: int, *, expected_revision: int | None = None) -> dict[str, Any]:
        return _loads(
            self._native.apply_timeout_json(
                int(seat),
                expected_revision=None if expected_revision is None else int(expected_revision),
            )
        )

    def export_bkr(self, *, include_sidecar: bool | None = None, ended_at_ms: int = 0) -> Any | None:
        from .bkr import BkrReplay

        raw = self._native.export_bkr_bytes(
            include_sidecar=include_sidecar,
            ended_at_ms=int(ended_at_ms),
        )
        return None if raw is None else BkrReplay(raw)


__all__ = [
    "ArenaBatch",
    "ArenaGame",
    "BranchOutcome",
    "FinishedMatch",
    "MatchKyokuStats",
    "RolloutPool",
    "V5RowPayload",
    "VecEnv",
]
