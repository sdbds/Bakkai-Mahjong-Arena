"""Tests for Phase 6 upgrades: VecEnv V5 batching, GPU ukeire shanten>=1, OnlineV5Tracker, and compat shim."""

from __future__ import annotations

import numpy as np
import pytest

import bakkai_arena as ba
from bakkai_arena import compat


def test_gpu_and_cpu_batch_ukeire_match_across_all_shanten() -> None:
    pytest.importorskip("torch")
    from bakkai_arena.gpu.evaluator import GpuHandEvaluator

    rng = np.random.default_rng(20261201)
    # Build 24 random 14-tile hands covering shanten 0..5
    hands = np.zeros((24, 34), dtype=np.uint8)
    for i in range(24):
        deck = rng.choice(136, size=14, replace=False)
        for tid in deck:
            hands[i, int(tid) // 4] += 1

    ev = GpuHandEvaluator(device="cpu", prefer_cupy=False)
    disc_sh_t, uke_t = ev.batch_ukeire(hands)
    disc_sh = disc_sh_t.numpy()
    uke = uke_t.numpy()

    # Cross-check every valid discard against Rust batch_ukeire_4p_cpu
    sub_hands = []
    sub_unseen = []
    coords = []
    for i in range(24):
        rem = 4 - hands[i]
        for k in range(34):
            if hands[i, k] > 0:
                h13 = hands[i].copy()
                h13[k] -= 1
                sub_hands.append(h13)
                sub_unseen.append(rem.copy())
                coords.append((i, k))
    sh_cpu, uke_cpu = ba.batch_ukeire_4p_cpu(
        np.asarray(sub_hands, dtype=np.uint8),
        np.asarray(sub_unseen, dtype=np.uint8),
    )
    assert (sh_cpu > 0).any(), "expected non-tenpai hands in sample"
    for idx, (i, k) in enumerate(coords):
        assert int(disc_sh[i, k]) == int(sh_cpu[idx])
        assert int(uke[i, k]) == int(uke_cpu[idx])


def test_vec_env_v5_tracker_stop_on_done_and_kyoku_stats() -> None:
    vec = ba.VecEnv(
        seeds=[101, 202, 303, 404],
        game_mode="4p-red-single",
        stop_on_done=True,
        fuse_riichi_discard=False,
        enable_v5_tracker=True,
        track_kyoku_stats=True,
        threads=2,
    )
    finished = []
    steps = 0
    while not vec.all_done:
        steps += 1
        assert steps < 5000
        pending = vec.pending_rows()
        if not pending:
            break
        batch = vec.observe()
        assert batch.concealed_tids.shape == (len(pending), 14)
        assert batch.forbidden_discards.shape == (len(pending), 34)
        assert batch.kan_mask.shape == (len(pending), 34)
        assert batch.last_discard_seat.shape == (len(pending),)

        # Split rows: seat 0 uses V5 zero-JSON tracker, seats 1..3 use lazy MJAI + action ids
        hero_rows = [i for i, (_, s) in enumerate(pending) if s == 0]
        v5_map = {}
        if hero_rows:
            for item in vec.observe_v5_batch(hero_rows):
                v5_map[item.row_idx] = item

        other_targets = [(e, s) for e, s in pending if s != 0]
        if other_targets:
            mjai_chunks = vec.drain_mjai_batch(other_targets)
            assert len(mjai_chunks) == len(other_targets)

        chosen_actions = []
        for row_idx, (e, s) in enumerate(pending):
            legals = vec.raw_legal_actions(e, s)
            assert legals
            if row_idx in v5_map:
                payload = v5_map[row_idx]
                if payload.immediate_action_id is not None:
                    act = vec.resolve_v5_action(e, s, payload.immediate_action_id)
                else:
                    feat = payload.features
                    assert feat is not None
                    assert feat["b_pre"].shape == (34, 104)
                    assert feat["g_pre"].shape == (84,)
                    assert feat["ev_seq"].shape == (64, 18)
                    assert feat["call_feat"].shape == (5, 10)
                    assert feat["r_tiles"].shape == (3, 34, 75)
                    assert feat["mask_46"].shape == (46,)
                    act46 = int(np.flatnonzero(feat["mask_46"])[0])
                    kan_t34 = int(np.flatnonzero(feat["kan_mask"])[0]) if feat["kan_mask"].any() else None
                    act = vec.resolve_v5_action(e, s, act46, kan_t34)
                chosen_actions.append(act if act is not None else legals[0])
            else:
                chosen_actions.append(legals[0])

        finished.extend(vec.step_actions(chosen_actions))

    assert len(finished) == 4
    assert {fm.seed for fm in finished} == {101, 202, 303, 404}
    for fm in finished:
        assert fm.stats is not None
        assert sum(fm.stats.kyokus) >= 4
        assert sum(fm.scores) == 100_000


def test_compat_shim_and_3p_starting_score_and_last_error() -> None:
    assert compat.EAST == compat.Wind.East
    assert compat.ActionType.DISCARD == ba.ActionType.DISCARD

    # 3P default starting score must be 35_000 (not 25_000!)
    env3 = compat.RiichiEnv(game_mode="3p-red-single", seed=7)
    obs = env3.reset()
    assert len(obs) >= 1
    assert env3.scores() == [35_000, 35_000, 35_000]
    assert env3.last_error is None
