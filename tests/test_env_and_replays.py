"""Unit tests for RiichiEnv (4P & 3P), VecEnv, RolloutPool, ArenaGame, and Replay formats."""

from __future__ import annotations

import numpy as np
import pytest

import bakkai_arena as ba


def test_riichi_env_4p_and_3p_single_kyoku_playout() -> None:
    for mode, n_players, total_pts in (("4p-red-single", 4, 100_000), ("3p-red-single", 3, 105_000)):
        env = ba.RiichiEnv(mode, seed=7)
        obs_dict = env.reset()
        steps = 0
        while not env.done() and steps < 300:
            act_map = {pid: obs.legal_actions()[0] for pid, obs in obs_dict.items() if obs.legal_actions()}
            obs_dict = env.step(act_map)
            steps += 1
        assert env.done()
        # Total points + unclaimed riichi sticks * 1000 == starting total
        assert sum(env.scores()) + env.riichi_sticks * 1000 == total_pts
        if mode.startswith("4p"):
            assert ba.replay.validate_mjai(env.mjai_log) > 10


def test_vec_env_4p_and_3p_parallel_stepping_and_rollout_pool() -> None:
    vec = ba.VecEnv(
        8,
        base_seed=100,
        game_mode="4p-red-east",
        rule="mleague",
        skip_single_action=True,
        auto_win=True,
        threads=2,
    )
    assert vec.action_space == 82
    assert vec.num_players == 4

    batch = vec.observe()
    assert len(batch) > 0
    # Spawn 4 counterfactual rollout branches from env 0's active seat
    seat0 = int(batch.seat[0])
    legal_ids = np.flatnonzero(batch.legal_mask[0])
    chosen_id = int(legal_ids[0])
    pool = vec.spawn_rollouts(
        0,
        viewer_seats=[seat0] * 4,
        root_action_ids=[chosen_id] * 4,
        seeds=[11, 22, 33, 44],
        stop_at_kyoku_end=True,
        threads=2,
    )
    for _ in range(120):
        if pool.all_done:
            break
        rb = pool.observe()
        acts = np.argmax(rb.legal_mask, axis=1)
        pool.step(acts)
    assert pool.all_done
    outcomes = pool.outcomes()
    assert len(outcomes) == 4 and all(o is not None and o.done for o in outcomes)

    # Step VecEnv until at least one East match completes
    finished_total = 0
    for _ in range(400):
        b = vec.observe()
        acts = np.argmax(b.legal_mask, axis=1)
        fin = vec.step(acts)
        finished_total += len(fin)
        if finished_total >= 2:
            break
    assert finished_total >= 1

    # Also smoke test 3-player Sanma VecEnv
    vec3 = ba.VecEnv(4, base_seed=5, game_mode="3p-red-single", skip_single_action=True, auto_win=True, threads=2)
    assert vec3.action_space == 60
    assert vec3.num_players == 3
    b3 = vec3.observe()
    vec3.step(np.argmax(b3.legal_mask, axis=1))


def test_arena_game_fixed_wall_determinism() -> None:
    wall = list(range(136))
    g1 = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="000000000000002a", wall=wall)
    g2 = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="000000000000002a", wall=wall)
    assert g1.snapshot()["players"] == g2.snapshot()["players"]
    cands = g1.candidates(0)
    assert len(cands) > 0
    out = g1.submit(0, 0, cands[0]["id"])
    assert out["accepted"] is True


def test_tenhou_xml_mjai_masking_and_chained_journal() -> None:
    # Construct a minimal valid Tenhou <mjloggm> XML snippet
    h0 = ",".join(str(i) for i in range(0, 13))
    h1 = ",".join(str(i) for i in range(13, 26))
    h2 = ",".join(str(i) for i in range(26, 39))
    h3 = ",".join(str(i) for i in range(39, 52))
    xml = (
        f'<mjloggm ver="2.3">'
        f'<INIT seed="0,0,0,0,0,52" ten="250,250,250,250" oya="0" hai0="{h0}" hai1="{h1}" hai2="{h2}" hai3="{h3}"/>'
        f'<T53/><D0/><U54/><E13/><RYUUKYOKU sc="250,0,250,0,250,0,250,0" owari="250,0,250,0,250,0,250,0"/>'
        f'</mjloggm>'
    )
    events = ba.replay.convert_tenhou_xml(xml)
    assert events[0]["type"] == "start_game"
    assert events[1]["type"] == "start_kyoku"
    assert ba.replay.validate_mjai(events) == len(events)

    fp = ba.replay.deal_fingerprint(events)
    assert fp is not None and len(fp) == 64

    masked = ba.replay.mask_mjai_for_seat(events, viewer_seat=0)
    sk = next(e for e in masked if e["type"] == "start_kyoku")
    assert sk["tehais"][0][0] != "?"
    assert all(t == "?" for t in sk["tehais"][1])

    # Chained SHA-256 ReplayJournal verification & tamper detection
    journal = ba.replay.ReplayJournal()
    journal.push({"kind": "header", "match_id": "m-001", "preset": "tenhou"})
    journal.push({"kind": "event", "seq": 0, "mjai": events[1]})
    journal.push({"kind": "complete", "result": {"scores": [25000, 25000, 25000, 25000]}})
    raw = journal.to_bytes()
    doc = ba.replay.ReplayJournal.verify(raw)
    assert doc["status"] == "completed"
    assert len(doc["rows"]) == 1

    # Flip one byte in payload -> chain hash verification must reject!
    tampered = bytearray(raw)
    idx = tampered.find(b"25000")
    tampered[idx] = ord("3")
    with pytest.raises(ValueError, match="invalid journal chain"):
        ba.replay.ReplayJournal.verify(tampered)
