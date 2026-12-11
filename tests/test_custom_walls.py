"""Tests for multi-kyoku deterministic custom walls in `bakkai_arena.VecEnv`."""

from __future__ import annotations

import json
import pytest

import bakkai_arena as ba


def _make_wall(shift: int) -> list[int]:
    return [(i + shift) % 136 for i in range(136)]


def _expected_dealt_hands(wall: list[int], oya: int) -> list[list[int]]:
    hands = [[] for _ in range(4)]
    pos = 0
    for _ in range(3):
        for idx in range(4):
            seat = (oya + idx) % 4
            hands[seat].extend(wall[pos : pos + 4])
            pos += 4
    for idx in range(4):
        seat = (oya + idx) % 4
        hands[seat].append(wall[pos])
        pos += 1
    assert pos == 52
    return [sorted(h) for h in hands]


def test_custom_walls_exact_deal_draw_dora_and_fallback() -> None:
    wall0 = _make_wall(0)
    wall1 = _make_wall(37)
    rule = ba.preset_rule("mleague")

    env = ba.VecEnv(
        4,
        seeds=[20261205] * 4,
        rule=rule,
        walls=[wall0, wall1],
        enable_v5_tracker=True,
        record_mjai_log=True,
        stop_on_done=True,
    )

    batch0 = env.observe()
    assert len(batch0) == 4
    for r in range(4):
        assert int(batch0.dora_indicators[r, 0]) == wall0[131]
        assert int(batch0.drawn_tile[r]) == wall0[52]

    finished = []
    for _ in range(6000):
        if env.all_done:
            break
        batch = env.observe()
        v5 = env.observe_v5_batch()
        assert len(v5) == len(batch)
        acts = []
        for row_idx, row in enumerate(v5):
            if row.immediate_action_id is not None:
                acts.append(int(row.immediate_action_id))
            else:
                legal = batch.legal_mask[row_idx]
                acts.append(int(legal.argmax()))
        finished.extend(env.step(acts))

    assert env.all_done
    assert len(finished) == 4
    assert env.illegal_action_count == 0

    # All 4 slots followed identical deterministic actions on identical walls.
    first_log = finished[0].mjai_log
    assert first_log
    for fm in finished[1:]:
        assert fm.mjai_log == first_log

    events = [json.loads(line) for line in first_log]
    starts = [e for e in events if e.get("type") == "start_kyoku"]
    assert len(starts) >= 8

    # Kyoku 0: exact dealt hands, exact dora marker, exact first draw
    k0_oya = int(starts[0]["oya"])
    assert starts[0]["dora_marker"] == ba.tid_to_mjai(wall0[131], rule)
    expected_k0 = [
        sorted(ba.tid_to_mjai(t, rule) for t in h)
        for h in _expected_dealt_hands(wall0, k0_oya)
    ]
    actual_k0 = [sorted(h) for h in starts[0]["tehais"]]
    assert actual_k0 == expected_k0
    k0_first_tsumo = next(e for e in events if e.get("type") == "tsumo")
    assert k0_first_tsumo["pai"] == ba.tid_to_mjai(wall0[52], rule)

    # Kyoku 1: exact dealt hands and dora marker from wall1
    k1_oya = int(starts[1]["oya"])
    assert starts[1]["dora_marker"] == ba.tid_to_mjai(wall1[131], rule)
    expected_k1 = [
        sorted(ba.tid_to_mjai(t, rule) for t in h)
        for h in _expected_dealt_hands(wall1, k1_oya)
    ]
    actual_k1 = [sorted(h) for h in starts[1]["tehais"]]
    assert actual_k1 == expected_k1


def test_custom_walls_validation_errors() -> None:
    with pytest.raises(ValueError, match="136"):
        ba.VecEnv(1, seeds=[1], walls=[list(range(135))])

    dup = list(range(136))
    dup[10] = 0
    with pytest.raises(ValueError, match="duplicate"):
        ba.VecEnv(1, seeds=[1], walls=[dup])

    oor = list(range(136))
    oor[5] = 136
    with pytest.raises(ValueError, match="out-of-range"):
        ba.VecEnv(1, seeds=[1], walls=[oor])

    with pytest.raises(ValueError, match="4P"):
        ba.VecEnv(1, seeds=[1], game_mode="3p-red-half", walls=[list(range(136))])


def _make_dealer_tenhou_wall() -> list[int]:
    # 1m2m3m 4m5m6m 7m8m9m 1p2p3p + East pair
    win_tiles = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 108, 109]
    oya_slots = [0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35, 48, 52]
    used = set(win_tiles)
    wall: list[int] = [-1] * 136
    for slot, tid in zip(oya_slots, win_tiles):
        wall[slot] = tid
    rem = iter(t for t in range(136) if t not in used)
    for i in range(136):
        if wall[i] == -1:
            wall[i] = next(rem)
    return wall


def test_custom_wall_opening_auto_win_delivers_finished_match() -> None:
    tenhou_wall = _make_dealer_tenhou_wall()

    # stop_on_done=True: delivers FinishedMatch via step([]) and flips games_finished to 1.
    env_stop = ba.VecEnv(
        1,
        seeds=[7],
        game_mode="4p-red-single",
        walls=[tenhou_wall],
        auto_win=True,
        stop_on_done=True,
        record_mjai_log=True,
    )
    assert not env_stop.all_done
    assert len(env_stop.observe()) == 0
    assert env_stop.games_finished == 0

    finished = env_stop.step([])
    assert len(finished) == 1
    assert env_stop.games_finished == 1
    assert env_stop.all_done
    assert finished[0].env == 0
    assert finished[0].game_id == 0
    assert finished[0].seed == 7
    assert finished[0].stats is not None and finished[0].stats.wins[0] == 1
    assert any('"hora"' in line for line in finished[0].mjai_log)
    assert any('"end_game"' in line for line in finished[0].mjai_log)
    assert env_stop.step([]) == []
    assert env_stop.games_finished == 1

    # stop_on_done=False: delivers FinishedMatch and auto-starts next match on the slot.
    env_cont = ba.VecEnv(
        1,
        seeds=[100],
        game_mode="4p-red-single",
        walls=[tenhou_wall],
        auto_win=True,
        stop_on_done=False,
        record_mjai_log=True,
    )
    done1 = env_cont.step([])
    assert len(done1) == 1
    assert done1[0].game_id == 0
    assert done1[0].seed == 100
    assert env_cont.games_finished == 1

    done2 = env_cont.step([])
    assert len(done2) == 1
    assert done2[0].game_id == 1
    assert done2[0].seed == 101
    assert env_cont.games_finished == 2


def test_manual_reset_keeps_an_undelivered_opening_win() -> None:
    env = ba.VecEnv(1, seeds=[101521], game_mode="4p-red-single", auto_win=True, threads=1)
    assert len(env.observe()) == 0  # Natural dealer tsumo.
    env.reset_envs([0], seeds=[7])

    batch = env.observe()
    assert set(batch.game_id) == {1}
    finished = env.step(batch.legal_mask.argmax(axis=1))
    assert [(m.game_id, m.seed) for m in finished] == [(0, 101521)]
    assert env.games_finished == 1
    assert set(env.observe().game_id) == {1}  # The replacement must not be auto-reset a second time.


@pytest.mark.parametrize("rule, winners", [("tenhou", [1, 2]), ("mleague", [1])])
def test_auto_win_resolves_all_ron_before_pon(rule, winners):
    # Two kokushi waits on 1m and a pon in the same response window.
    missing_1m = [32, 36, 68, 72, 104, 108, 112, 116, 120, 124, 128, 132]
    hands = [
        [4, 8, 12, 24, 28, 40, 64, 84, 99, 100, 114, 118, 126],
        [*missing_1m, 110],
        [t + 1 for t in missing_1m] + [115],
        [1, 2, 5, 9, 16, 25, 41, 60, 76, 89, 97, 101, 119],
    ]
    wall = [t for i in (0, 4, 8, 12) for hand in hands for t in hand[i:i+4]] + [0]
    wall.extend(sorted(set(range(136)) - set(wall)))
    opts = dict(game_mode="4p-red-single", rule=rule, walls=[wall], stop_on_done=True, record_mjai_log=True)
    manual = ba.VecEnv(1, **opts)
    assert manual.step([0]) == []
    b = manual.observe()
    assert b.seat.tolist() == [1, 2, 3]
    assert b.legal_mask[0, 79] and b.legal_mask[1, 79] and b.legal_mask[2, 41]
    expected, = manual.step([79, 79, 81])

    auto = ba.VecEnv(1, auto_win=True, **opts)
    finished, = auto.step([0])
    assert finished.scores == expected.scores
    events = [json.loads(line) for line in finished.mjai_log]
    assert [e["actor"] for e in events if e["type"] == "hora"] == winners


def test_fused_riichi_cannot_wait_on_own_closed_kan():
    slots = [0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35, 48, 52, 135]
    tiles = [44, 45, 46, 47, 36, 40, 72, 76, 80, 84, 88, 92, 108, 109, 124]
    fixed = dict(zip(slots, tiles, strict=True))
    rest = iter(sorted(set(range(136)) - set(tiles), reverse=True))
    wall = [fixed[i] if i in fixed else next(rest) for i in range(136)]
    env = ba.VecEnv(1, game_mode="4p-red-single", walls=[wall], fuse_riichi_discard=True)
    env.step([53])  # Ankan 3p, then draw white. Discarding white would require a fifth 3p.
    b = env.observe()
    assert b.drawn_tile[0] == 124
    assert not b.legal_mask[0, 82:].any()
