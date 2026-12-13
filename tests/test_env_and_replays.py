"""Unit tests for RiichiEnv (4P & 3P), VecEnv, RolloutPool, ArenaGame, and Replay formats."""

from __future__ import annotations

import numpy as np
import pytest

import bakkai_arena as ba


@pytest.mark.parametrize("mode", ["4p-red-single", "3p-red-single"])
def test_external_mjai_keeps_referee_log_but_masks_each_seat(mode):
    live = ba.RiichiEnv(mode, seed=123)
    log = live.mjai_log[:3]
    replay = ba.RiichiEnv(mode, seed=124)
    for event in log[:2]:
        replay.apply_event(event)
    dealer = replay.observe_event(log[2], player_id=0)
    assert dealer.events == live.get_observation(0).events
    assert replay.get_observation(0).events == []

    for seat in range(1, live.num_players):
        events = replay.get_observation(seat).events
        assert events == live.get_observation(seat).events
        assert events[1]["tehais"][0] == ["?"] * 13
        assert events[2]["pai"] == "?"
    assert replay.mjai_log == log


def test_external_mjai_preserves_large_integers_and_masks_deal_seed():
    event = {"type": "start_game", "seed": (1 << 100) + 9, "names": ["a", "b", "c", "d"]}
    replay = ba.RiichiEnv()
    replay.apply_event(event)
    public = [{"type": "start_game", "names": event["names"]}]
    assert replay.get_observation(1).events == public
    assert ba.replay.mask_mjai_for_seat([event], viewer_seat=1) == public
    assert replay.mjai_log == [event]
    assert isinstance(replay.mjai_log[0]["seed"], int)


@pytest.mark.parametrize("players", [3, 4])
def test_fifth_copy_wait_is_not_tenpai_in_referee_or_style_stats(players):
    from bakkai_arena.server.style import extract_match_analytics_from_mjai

    # Closed kan of 3p, then 12p 123456s EE. The only structural wait needs a fifth 3p.
    tids = [i for i in range(136) if players == 4 or not 4 <= i < 32]
    positions = [4 * players * r + i for r in range(3) for i in range(4)]
    positions.extend([12 * players, 13 * players, len(tids) - 1])
    tiles = [44, 45, 46, 47, 36, 40, 72, 76, 80, 84, 88, 92, 108, 109, 124]
    fixed = dict(zip(positions, tiles, strict=True))
    rest = iter(sorted(set(tids) - set(tiles), reverse=True))
    wall = [fixed[i] if i in fixed else next(rest) for i in range(len(tids))]
    env = ba.RiichiEnv(f"{players}p-red-single")
    env.reset(wall=wall)
    env.step({0: ba.Action(ba.ActionType.Ankan, 44, [44, 45, 46, 47])})
    for _ in range(180):
        if env.done():
            break
        if env.drawn_tile is None:
            env.step({s: ba.Action(ba.ActionType.Pass) for s in env.active_players})
        else:
            env.step({env.current_player: ba.Action(ba.ActionType.Discard, env.drawn_tile)})
    log = env.mjai_log
    assert env.done() and log[-3]["reason"] == "exhaustive_draw"
    assert log[-3]["deltas"] == [0] * players
    stats, _ = extract_match_analytics_from_mjai(log, num_players=players)
    assert stats[0].tenpai_kyokus == stats[0].ryukyoku_tenpai == 0


@pytest.mark.parametrize("mode", ["4p-red-east", "3p-red-east"])
def test_illegal_move_penalty_survives_same_step_round_transition(mode):
    env = ba.RiichiEnv(mode, seed=1)
    assert env.step({0: ba.Action(ba.ActionType.Pass)}) == {}
    assert env.last_error and "Illegal Action" in env.last_error
    assert env.mjai_log[3]["reason"] == env.last_error
    assert not env.done()
    env.step({env.current_player: ba.Action(ba.ActionType.Discard, env.drawn_tile)})
    assert env.last_error is None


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


def test_lut_rejects_invalid_dtypes_and_modulo_256_overflow() -> None:
    """M-5 regression: CPU LUT wrappers reject floats, bools, negatives, >4, and 256 (mod-256 wrap)."""
    valid_1d = np.zeros(34, dtype=np.int32)
    valid_1d[:13] = 1
    valid_2d = valid_1d[None, :]

    for bad_1d in (
        valid_1d.astype(np.float32),
        valid_1d.astype(np.bool_),
        np.where(np.arange(34) == 0, -1, valid_1d),
        np.where(np.arange(34) == 0, 5, valid_1d),
        np.where(np.arange(34) == 0, 256, valid_1d),
    ):
        with pytest.raises(ValueError):
            ba.shanten_34(bad_1d)
        with pytest.raises(ValueError):
            ba.shanten_34_3p(bad_1d)
        with pytest.raises(ValueError):
            ba.wait_mask_34(bad_1d)
        bad_2d = bad_1d[None, :]
        with pytest.raises(ValueError):
            ba.batch_shanten_cpu(bad_2d)
        with pytest.raises(ValueError):
            ba.batch_shanten_3p_cpu(bad_2d)
        with pytest.raises(ValueError):
            ba.batch_ukeire_4p_cpu(bad_2d)

    for bad_meld in (-1, 5, 256, True):
        with pytest.raises(ValueError):
            ba.shanten_34(valid_1d, n_meld=bad_meld)
        with pytest.raises(ValueError):
            ba.batch_shanten_cpu(valid_2d, n_melds=np.array([bad_meld]))


def test_load_mjai_gzip_enforces_decompressed_byte_limit(tmp_path) -> None:
    """M-12 regression: load_mjai bounds gzip decompression size and raises ValueError when exceeded."""
    import gzip
    import json

    gz_path = tmp_path / "bounded.mjai.jsonl.gz"
    line = json.dumps({"type": "start_game", "names": ["a", "b", "c", "d"]}) + "\n"
    payload = line * 400  # ~20 KiB decompressed
    with gzip.open(gz_path, "wb") as f:
        f.write(payload.encode("utf-8"))

    events = ba.replay.load_mjai(gz_path, max_decompressed_bytes=64 * 1024)
    assert len(events) == 400

    with pytest.raises(ValueError, match="decompressed"):
        ba.replay.load_mjai(gz_path, max_decompressed_bytes=1024)


def test_vec_env_rejects_non_1d_numpy_actions() -> None:
    """L-5 regression: _checked_uint_list and VecEnv.step reject multi-dimensional NumPy arrays."""
    from bakkai_arena.vec_env import _checked_uint_list

    with pytest.raises(ValueError, match="1-D"):
        _checked_uint_list(np.zeros((1, 2), dtype=np.int64), name="actions", bits=32)

    vec = ba.VecEnv(2, base_seed=7, game_mode="4p-red-single", threads=1)
    b = vec.observe()
    bad_acts = np.zeros((1, len(b)), dtype=np.int64)
    with pytest.raises(ValueError, match="1-D"):
        vec.step(bad_acts)
