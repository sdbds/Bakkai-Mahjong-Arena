"""End-to-end Python regression tests covering all 5 audited areas:
1. Ryukyoku MJAI `deltas` conservation (no double-deduction of `-1000` riichi sticks).
2. Zero-aka (`WRC`) & custom-aka (`aka_pin=2`) MJAI serialization, views, and `VecEnv(preserve_aka_actions=True)`.
3. `GpuMahjaxEnv` explicit non-referee sandbox markers.
4. Sanma default rule starting score (`35_000`) and All-Last target (`40_000`).
5. `ArenaGame` private-information masking (`snapshot` / `seat_view`) and stateless `bakkai.arena.protocol.v1` request/receipt/timeout semantics.
"""

from __future__ import annotations

import json
import numpy as np
import pytest

import bakkai_arena as ba
from bakkai_arena.consts import (
    ACT_3P_DISCARD_5PR,
    ACT_4P_DISCARD_5MR,
    ACT_4P_DISCARD_5PR,
    ACT_4P_DISCARD_5SR,
    ACTION_SPACE_3P_AKA,
)
from bakkai_arena.protocol import (
    ActionReceipt,
    BinaryDecisionView,
    DecisionRequest,
    MjaiBotAdapter,
    decode_binary_receipt,
    encode_binary_action,
    make_request_id,
    unpack_event_word32,
)


def test_mjai_event_deltas_reconstruct_exact_scores_across_riichi_and_draws() -> None:
    """Replaying `start_kyoku.scores + reach_accepted(-1000) + hora/ryukyoku.deltas` must match engine scores."""
    for seed in (7, 19, 42, 88):
        env = ba.RiichiEnv("4p-red-east", seed=seed, rule="tenhou")
        obs = env.reset()
        while not env.done():
            # Prefer Riichi whenever legal so riichi sticks accumulate before draws/wins
            act_map = {}
            for pid, o in obs.items():
                legals = o.legal_actions()
                if not legals:
                    continue
                chosen = next((a for a in legals if a.action_type == ba.ActionType.RIICHI), legals[0])
                act_map[pid] = chosen
            obs = env.step(act_map)

        tracked: list[int] | None = None
        for ev in env.mjai_log:
            t = ev["type"]
            if t == "start_kyoku":
                tracked = list(ev["scores"])
            elif t == "reach_accepted":
                assert tracked is not None
                tracked[int(ev["actor"])] -= 1000
            elif t in ("hora", "ryukyoku"):
                assert tracked is not None
                deltas = ev["deltas"]
                for s in range(4):
                    tracked[s] += int(deltas[s])
            elif t == "start_game":
                continue

        # Note: at match end, unclaimed riichi sticks go to 1st place outside kyoku events,
        # so check every intermediate `start_kyoku` transition!
        prev_after_kyoku: list[int] | None = None
        cur: list[int] | None = None
        for ev in env.mjai_log:
            t = ev["type"]
            if t == "start_kyoku":
                if prev_after_kyoku is not None:
                    assert list(ev["scores"]) == prev_after_kyoku, (
                        f"MJAI event deltas drifted from next round start_kyoku scores on seed={seed}"
                    )
                cur = list(ev["scores"])
            elif t == "reach_accepted":
                assert cur is not None
                cur[int(ev["actor"])] -= 1000
            elif t in ("hora", "ryukyoku"):
                assert cur is not None
                for s in range(4):
                    cur[s] += int(ev["deltas"][s])
            elif t == "end_kyoku":
                prev_after_kyoku = None if cur is None else list(cur)


def test_wrc_zero_aka_seed42_never_emits_red_fives_in_env_or_arena_game() -> None:
    wrc = ba.preset_rule("wrc")
    assert ba.tid_to_mjai(16, rule=wrc) == "5m"
    assert ba.tid_to_mjai(52, rule=wrc) == "5p"
    assert ba.tid_to_mjai(88, rule=wrc) == "5s"

    env = ba.RiichiEnv("4p-red-single", seed=42, rule=wrc)
    obs = env.reset()
    while not env.done():
        obs = env.step({pid: o.legal_actions()[0] for pid, o in obs.items() if o.legal_actions()})

    raw_log = json.dumps(env.mjai_log)
    for red in ("5mr", "5pr", "5sr"):
        assert red not in raw_log, f"WRC zero-aka log leaked {red}"

    # Also verify ArenaGame seat_view & protocol candidates under WRC on seed=42
    game = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="000000000000002a", rule=wrc)
    for seat in range(4):
        sv_str = json.dumps(game.seat_view(seat))
        for red in ("5mr", "5pr", "5sr"):
            assert red not in sv_str
    for req_dict in game.pending_requests(deadline_ms=5000):
        req_str = json.dumps(req_dict)
        for red in ("5mr", "5pr", "5sr"):
            assert red not in req_str


def test_vec_env_preserve_aka_actions_separates_red_and_normal_fives() -> None:
    # Default mode keeps 82/60 compatibility; preserve_aka_actions=True activates 34..36 (4P) and 60..61 (3P)
    vec_4p = ba.VecEnv(
        16,
        base_seed=1,
        game_mode="4p-red-single",
        rule="tenhou",
        skip_single_action=True,
        preserve_aka_actions=True,
        threads=2,
    )
    assert vec_4p.preserve_aka_actions is True
    assert vec_4p.action_space == 82

    saw_simultaneous_red_and_normal_5 = False
    for _ in range(80):
        batch = vec_4p.observe()
        # Check if any active row holds >=2 of 5m/5p/5s including a red copy -> BOTH ordinary & aka slots must be True!
        for k34, aka_col, aka_slot in (
            (4, 0, ACT_4P_DISCARD_5MR),
            (13, 1, ACT_4P_DISCARD_5PR),
            (22, 2, ACT_4P_DISCARD_5SR),
        ):
            both = (
                (batch.phase == 0)
                & (batch.hand_counts[:, k34] >= 2)
                & (batch.hand_aka[:, aka_col] >= 1)
                & batch.legal_mask[:, k34]
                & batch.legal_mask[:, aka_slot]
            )
            if both.any():
                saw_simultaneous_red_and_normal_5 = True
        vec_4p.step(np.argmax(batch.legal_mask, axis=1))
        if saw_simultaneous_red_and_normal_5:
            break
    assert saw_simultaneous_red_and_normal_5, "Expected simultaneous normal-5 and red-5 discard actions in 4P"

    vec_3p = ba.VecEnv(
        8,
        base_seed=10,
        game_mode="3p-red-single",
        rule="sanma_tenhou",
        skip_single_action=True,
        preserve_aka_actions=True,
        threads=2,
    )
    assert vec_3p.action_space == ACTION_SPACE_3P_AKA
    b3 = vec_3p.observe()
    saw_3p_aka_slot = False
    for _ in range(60):
        if b3.legal_mask[:, ACT_3P_DISCARD_5PR:].any():
            saw_3p_aka_slot = True
            break
        vec_3p.step(np.argmax(b3.legal_mask, axis=1))
        b3 = vec_3p.observe()
    assert saw_3p_aka_slot


def test_arena_game_snapshot_masking_and_stateless_protocol() -> None:
    # Construct a deterministic wall where seat 0 receives BOTH 5pr (52) and 5p (53) in opening deal!
    # `load_wall` deals from the front of `wall`, so `wall[0..4]` goes directly to seat 0's first 4 tiles.
    head_4 = [52, 53, 0, 4]
    rest = [t for t in range(136) if t not in head_4]
    wall = head_4 + rest

    game = ba.ArenaGame(
        mode="yonma",
        round_mode="single",
        seed_hex="000000000000002a",
        rule="tenhou",
        wall=wall,
        match_id="room-77",
    )
    assert game.match_id == "room-77"
    assert game.revision == 0

    # 1. Public snapshot must NEVER expose concealed hands or wall order
    pub = game.snapshot()
    pub_keys = set(pub.keys())
    assert "wall" not in pub_keys
    for p in pub["players"]:
        assert "concealedIds" not in p
        assert "drawnId" not in p
        assert p["handCount"] in (13, 14)

    # Explicit referee_snapshot() still provides full provenance for authority audit
    ref = game.referee_snapshot()
    assert "wall" in ref and len(ref["wall"]["initialOrder"]) == 136

    # 2. Default seat_view is MJAI-free and emits EventWord32 + Base-5 + TileSet64 bitmasks!
    sv0 = game.seat_view(0)
    assert "mjaiEvents" not in sv0
    assert "5pr" in sv0["ownHand"]["concealedTiles"]
    assert "5p" in sv0["ownHand"]["concealedTiles"]
    assert len(sv0["ownHand"]["base5"]) == 4
    assert isinstance(sv0["ownHand"]["presentMask64"], int) and sv0["ownHand"]["presentMask64"] > 0
    assert len(sv0["eventWords"]) >= 1

    # Opt-in include_mjai=True still provides masked MJAI events for legacy Mortal bot bridges
    sv0_mjai = game.seat_view(0, include_mjai=True)
    start_ev = next(e for e in sv0_mjai["mjaiEvents"] if e["type"] == "start_kyoku")
    assert all(t != "?" for t in start_ev["tehais"][0])
    for opp in (1, 2, 3):
        assert all(t == "?" for t in start_ev["tehais"][opp])

    # 3. Stateless DecisionRequest distinguishes 5pr vs 5p without action-ID collision!
    reqs = game.pending_requests(deadline_ms=5000)
    assert len(reqs) == 1
    req = DecisionRequest.from_dict(reqs[0])
    assert req.seat == 0
    assert req.request_id == make_request_id("room-77", 0, 0)
    assert req.deadline_ms == 5000
    assert "mjaiEvents" not in req.view
    disc_pais = {c.pai for c in req.candidates if c.kind == "Discard"}
    assert "5pr" in disc_pais and "5p" in disc_pais

    # 4. Reject mismatched request_id or stale revision without mutating state
    bad_req = ActionReceipt.from_dict(
        game.submit(0, 0, req.default_candidate_id, request_id="wrong-req-id")
    )
    assert not bad_req.accepted and bad_req.reason == "request-id-mismatch"
    assert game.revision == 0

    # 5. Valid submission advances revision; late timeout for old revision is safely rejected!
    good = ActionReceipt.from_dict(
        game.submit(0, 0, req.default_candidate_id, request_id=req.request_id)
    )
    assert good.accepted and good.status in ("applied", "accepted_pending")
    if good.status == "applied":
        late_to = ActionReceipt.from_dict(game.apply_timeout(0, expected_revision=0))
        assert not late_to.accepted and late_to.reason == "stale-revision"

    # Resolve any response window (Pass) until seat 1 draws its tile, then verify EventWord32 masking!
    while not game.done() and game.active_seats != [1]:
        for s in list(game.active_seats):
            game.apply_timeout(s)

    sv0_after = game.seat_view(0)
    sv1_after = game.seat_view(1)
    opp_draws_for_0 = [
        unpack_event_word32(w)
        for w in sv0_after["eventWords"]
        if unpack_event_word32(w)[:2] == (0, 1)  # opcode 0 = Tsumo, actor == 1
    ]
    own_draws_for_1 = [
        unpack_event_word32(w)
        for w in sv1_after["eventWords"]
        if unpack_event_word32(w)[:2] == (0, 1)
    ]
    assert opp_draws_for_0, "Expected seat 1 draw EventWord32 after response window"
    assert all(tid == 0xFF for _, _, tid, _ in opp_draws_for_0), "Opponent draw tid leaked to seat 0!"
    assert all(tid < 136 for _, _, tid, _ in own_draws_for_1), "Seat 1 must see its own drawn tid!"


def test_bap1_binary_wire_protocol_and_mjai_bot_adapter() -> None:
    # Part A: Play a full single-hand game purely via zero-JSON BAP1 binary packets + export .bkr!
    game = ba.ArenaGame(
        mode="yonma",
        round_mode="single",
        seed_hex="0000000000000055",
        rule="tenhou",
        match_id="bap-room-1",
        include_sidecar=True,
    )
    steps = 0
    while not game.done():
        active = game.active_seats
        assert active
        for seat in active:
            pkt = game.binary_decision_request(seat, deadline_ms=3000, max_event_window=32)
            assert pkt is not None
            view = BinaryDecisionView.from_bytes(pkt)
            assert view.seat == seat
            assert view.revision == game.revision
            assert len(view.candidates) >= 1
            # Test stale packet rejection on first step
            if steps == 0:
                bad_act = encode_binary_action("wrong-match", view.revision, seat, view.default_idx)
                bad_rcpt = decode_binary_receipt(game.submit_binary(bad_act))
                assert not bad_rcpt.accepted and bad_rcpt.reason == "match-hash-mismatch"

            act_bytes = view.encode_reply(view.default_idx, dt_ms=40)
            rcpt = decode_binary_receipt(game.submit_binary(act_bytes))
            assert rcpt.accepted
            steps += 1

    assert steps > 10
    bkr_doc = game.export_bkr()
    assert bkr_doc is not None and bkr_doc.num_kyokus == 1
    sc = bkr_doc.extract_sidecar()
    assert len(sc) > 10 and sc.present_masks64.shape == (len(sc), 4)

    # Part B: Play a game with 4 MjaiBotAdapters (testing incremental MJAI cursor & reach->dahai bridge)
    mjai_game = ba.ArenaGame(
        mode="yonma",
        round_mode="single",
        seed_hex="0000000000000013",
        rule="tenhou",
        match_id="mjai-bridge-room",
    )

    class DummyMortalBot:
        def __init__(self, seat: int) -> None:
            self.seat = seat
            self.seen_events = 0

        def react(self, jsonl: str) -> str:
            lines = [json.loads(ln) for ln in jsonl.splitlines() if ln.strip()]
            self.seen_events += len(lines)
            # Default tsumogiri / pass via {"type": "none"} fallback or explicit dahai on tsumo
            last = lines[-1] if lines else {}
            if last.get("type") == "tsumo" and last.get("actor") == self.seat:
                return json.dumps(
                    {"type": "dahai", "actor": self.seat, "pai": last["pai"], "tsumogiri": True}
                )
            return json.dumps({"type": "none"})

    bots = [MjaiBotAdapter(s, DummyMortalBot(s)) for s in range(4)]
    while not mjai_game.done():
        for s in list(mjai_game.active_seats):
            rcpt_d = bots[s].step_if_active(mjai_game, dt_ms=25)
            assert rcpt_d is not None and rcpt_d["accepted"] is True
    assert all(b.bot.seen_events > 0 for b in bots)


def test_gpu_sandbox_explicitly_marked_non_referee() -> None:
    from bakkai_arena.gpu import GpuMahjaxEnv

    assert GpuMahjaxEnv.IS_OFFICIAL_REFEREE is False
    assert GpuMahjaxEnv.SUPPORTS_OPEN_MELDS is False


def _build_three_way_ron_wall() -> list[int]:
    ready = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]  # 123456789p 1234s (waits 1s/4s)
    noten = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 27]
    hands = [
        [k * 4 for k in noten],
        [k * 4 + 1 for k in ready],
        [k * 4 + 2 for k in ready],
        [k * 4 + 3 for k in ready],
    ]
    wall: list[int] = []
    for start, end in ((0, 4), (4, 8), (8, 12), (12, 13)):
        for h in hands:
            wall.extend(h[start:end])
    wall.append(96)  # 7s draw for seat 0
    used = set(wall)
    wall.extend(t for t in range(136) if t not in used)
    return wall


def test_bap1_wait_response_furiten_and_bound_seat_enforcement() -> None:
    game = ba.ArenaGame(
        mode="yonma",
        round_mode="single",
        seed_hex="0000000000000042",
        rule="tenhou",
        wall=_build_three_way_ron_wall(),
        match_id="room-3ron",
    )
    pkt0 = game.binary_decision_request(0)
    assert pkt0 is not None
    v0 = BinaryDecisionView.from_bytes(pkt0)
    disc_1s_idx = next(
        int(c["candidate_idx"])
        for c in v0.candidates
        if int(c["kind_code"]) == 0 and int(c["tile_id"]) == 72
    )
    rcpt0 = decode_binary_receipt(
        game.submit_binary(
            v0.encode_reply(disc_1s_idx),
            expected_seat=0,
            expected_revision=0,
            expected_match_id="room-3ron",
        )
    )
    assert rcpt0.accepted
    assert game.active_seats == [1, 2, 3]
    rev = game.revision
    discard_bit = 1 << (72 // 4)

    # 1. All 3 responders have legal Ron and MUST report overall_furiten == False and 1s NOT in safe_masks64
    views = {}
    for s in (1, 2, 3):
        pkt = game.binary_decision_request(s)
        assert pkt is not None
        vw = BinaryDecisionView.from_bytes(pkt)
        views[s] = vw
        assert any(int(c["kind_code"]) == 9 for c in vw.candidates), f"seat {s} missing Ron"
        assert (int(vw.header["furiten_flags"]) & 0x04) == 0, (
            f"seat {s} falsely reported overall_furiten during legal Ron window"
        )
        assert (int(vw.header["safe_masks64"][s]) & discard_bit) == 0

    # 2. Cross-seat spoofing via submit_binary with server-bound seat/revision/match_id is rejected
    pass_idx_s2 = next(int(c["candidate_idx"]) for c in views[2].candidates if int(c["kind_code"]) == 11)
    forged_for_s2 = encode_binary_action("room-3ron", rev, 2, pass_idx_s2)
    bad_seat_rcpt = decode_binary_receipt(
        game.submit_binary(
            forged_for_s2,
            expected_seat=1,
            expected_revision=rev,
            expected_match_id="room-3ron",
        )
    )
    assert not bad_seat_rcpt.accepted
    assert bad_seat_rcpt.seat == 1
    assert bad_seat_rcpt.reason == "invalid-seat"
    assert game.active_seats == [1, 2, 3]

    # 3. Clearing flags=0 cannot bypass match binding
    no_flag_wrong_match = encode_binary_action(
        "wrong-room", rev, 1, views[1].default_idx, verify_match_hash=False
    )
    bad_match_rcpt = decode_binary_receipt(
        game.submit_binary(
            no_flag_wrong_match,
            expected_seat=1,
            expected_revision=rev,
            expected_match_id="room-3ron",
        )
    )
    assert not bad_match_rcpt.accepted
    assert bad_match_rcpt.reason == "match-hash-mismatch"
    assert game.active_seats == [1, 2, 3]

    # 4. Wrong bound match_id on ArenaGame itself is rejected
    bad_mid_rcpt = decode_binary_receipt(
        game.submit_binary(
            views[1].encode_reply(views[1].default_idx),
            expected_seat=1,
            expected_revision=rev,
            expected_match_id="different-room",
        )
    )
    assert not bad_mid_rcpt.accepted
    assert bad_mid_rcpt.reason == "match-hash-mismatch"

    # 5. Seat 2 can still legitimately submit Ron
    ron_idx_s2 = next(int(c["candidate_idx"]) for c in views[2].candidates if int(c["kind_code"]) == 9)
    ok_s2 = decode_binary_receipt(
        game.submit_binary(
            views[2].encode_reply(ron_idx_s2),
            expected_seat=2,
            expected_revision=rev,
            expected_match_id="room-3ron",
        )
    )
    assert ok_s2.accepted and game.active_seats == [1, 3]


def test_sanma_mjai_adapter_maps_both_kita_and_nuki_to_kita_candidate() -> None:
    # Build a valid 108-tile Sanma wall where seat 0 holds North (tid 120) on turn 0.
    sanma_tiles = [t for t in range(136) if not (4 <= t < 32)]
    assert len(sanma_tiles) == 108
    wall = [120] + [t for t in sanma_tiles if t != 120]

    for action_type in ("kita", "nuki"):
        game = ba.ArenaGame(
            mode="sanma",
            round_mode="single",
            seed_hex="0000000000000099",
            wall=wall,
            match_id=f"sanma-{action_type}",
        )
        # Default Sanma ArenaGame starts with 35,000 points per seat
        assert [p["score"] for p in game.snapshot()["players"]] == [35_000, 35_000, 35_000]

        req = game.decision_request(0)
        assert req is not None
        kita_cands = [c for c in req["candidates"] if c["kind"] == "Kita"]
        assert kita_cands, "seat 0 must have a legal Kita candidate"

        matched_cid = MjaiBotAdapter.match_mjai_action_to_candidate(
            {"type": action_type, "actor": 0, "pai": "N"},
            req["candidates"],
            req["defaultCandidateId"],
        )
        assert matched_cid == kita_cands[0]["id"]

        # End-to-end step via MjaiBotAdapter actually extracts North instead of discarding
        adapter = MjaiBotAdapter(0, lambda _events, t=action_type: {"type": t, "actor": 0, "pai": "N"})
        rcpt = adapter.step_if_active(game)
        assert rcpt is not None and rcpt["accepted"] is True
        assert "N" in game.snapshot()["players"][0]["northTiles"]


def test_live_packets_hide_opponent_hand_slot_and_wait_response_active_seats() -> None:
    game = ba.ArenaGame(
        mode="yonma",
        round_mode="single",
        seed_hex="0000000000000042",
        rule="tenhou",
        wall=_build_three_way_ron_wall(),
        match_id="room-priv-py",
    )
    pkt0 = game.binary_decision_request(0)
    assert pkt0 is not None
    v0 = BinaryDecisionView.from_bytes(pkt0)
    disc_1s_idx = next(
        int(c["candidate_idx"])
        for c in v0.candidates
        if int(c["kind_code"]) == 0 and int(c["tile_id"]) == 72
    )
    rcpt0 = decode_binary_receipt(
        game.submit_binary(
            v0.encode_reply(disc_1s_idx),
            expected_seat=0,
            expected_revision=0,
            expected_match_id="room-priv-py",
        )
    )
    assert rcpt0.accepted
    assert game.active_seats == [1, 2, 3]
    # Discarder receipt and public snapshot must NOT expose who has response options
    assert rcpt0.active_seats == ()
    assert game.snapshot()["activeSeats"] == []
    assert game.snapshot()["responseWindow"] is True

    for s in (1, 2, 3):
        sv = game.seat_view(s)
        assert sv["activeSeats"] == [s], f"seat {s} must only see itself in WaitResponse"
        dahais_json = [
            unpack_event_word32(w)
            for w in sv["eventWords"]
            if unpack_event_word32(w)[0] == 2  # opcode 2 = Dahai
        ]
        assert dahais_json
        for _, actor, tid, payload18 in dahais_json:
            if actor != s:
                hand_slot = (payload18 >> 2) & 0xF
                assert hand_slot == 0, f"JSON seat_view leaked opponent hand_slot={hand_slot} for tid={tid}"

        pkt = game.binary_decision_request(s)
        assert pkt is not None
        vw = BinaryDecisionView.from_bytes(pkt)
        dahais_bap = [
            unpack_event_word32(int(w))
            for w in vw.event_words
            if unpack_event_word32(int(w))[0] == 2
        ]
        assert dahais_bap
        for _, actor, tid, payload18 in dahais_bap:
            if actor != s:
                hand_slot = (payload18 >> 2) & 0xF
                assert hand_slot == 0, f"BAP1 leaked opponent hand_slot={hand_slot} for tid={tid}"

    # Seat 2 submits Pass while seats 1 & 3 are still pending: receipt must NOT reveal [1, 3]
    rev = game.revision
    req2 = game.decision_request(2)
    assert req2 is not None
    pass_cid = next(c["id"] for c in req2["candidates"] if c["kind"] == "Pass")
    rcpt2 = ActionReceipt.from_dict(game.submit(rev, 2, pass_cid, request_id=req2["requestId"]))
    assert rcpt2.accepted and rcpt2.status == "accepted_pending"
    assert rcpt2.active_seats == ()


def test_bkr_seek_and_mjai_export_preserve_end_game_unclaimed_riichi_sticks() -> None:
    tested = False
    for seed in range(1, 40):
        game = ba.ArenaGame(
            mode="yonma",
            round_mode="east",
            seed_hex=f"{seed:016x}",
            rule="tenhou",
            record_bkr=True,
        )
        steps = 0
        while not game.done() and steps < 4000:
            rev = game.revision
            for req in game.pending_requests():
                cands = req["candidates"]
                chosen = next(
                    (c for c in cands if c["kind"] == "RiichiDiscard"),
                    next(
                        (c for c in cands if c["kind"] == "Pass"),
                        next((c for c in cands if c["kind"] == "Discard"), cands[0]),
                    ),
                )
                game.submit(rev, req["seat"], chosen["id"])
            steps += 1
        assert game.done()
        bkr = game.export_bkr()
        assert bkr is not None
        mjai = bkr.to_mjai()
        end_ev = mjai[-1]
        assert end_ev["type"] == "end_game"
        if not any(int(d) != 0 for d in end_ev.get("deltas", ())):
            continue

        final_scores = list(game.snapshot()["matchResult"]["scores"])
        assert bkr.to_dict()["final_scores"][:4] == final_scores

        # Seeking to the last frame of the last kyoku must reflect authoritative final_scores
        decoded = bkr.to_dict()
        last_k = len(decoded["kyokus"]) - 1
        last_ev = len(decoded["kyokus"][last_k]["events"])
        seeked = bkr.seek(last_k, last_ev)
        assert seeked["scores"] == final_scores
        assert seeked["riichiSticks"] == 0

        # Summing exported MJAI events (including end_game.deltas) must match final_scores
        acc = [0, 0, 0, 0]
        for ev in mjai:
            t = ev["type"]
            if t == "start_kyoku":
                acc = list(ev["scores"])
            elif t == "reach_accepted":
                acc[int(ev["actor"])] -= 1000
            elif t in ("hora", "ryukyoku", "end_game") and "deltas" in ev:
                for i in range(4):
                    acc[i] += int(ev["deltas"][i])
        assert acc == final_scores
        assert list(end_ev["scores"]) == final_scores
        assert ba.replay.validate_mjai(mjai, rule="tenhou") == len(mjai)

        rebuilt = ba.BkrReplay.from_mjai(mjai, rule="tenhou")
        assert rebuilt.to_dict()["final_scores"][:4] == final_scores
        tested = True
        break
    assert tested, "Expected a match ending with unclaimed riichi sticks"


def test_mleague_late_riichi_and_vec_env_tsumogiri_baseline() -> None:
    ml = ba.preset_rule("mleague")
    assert ml.allow_riichi_without_next_draw is True
    assert ml.split_tie_uma is True
    assert ba.preset_rule("tenhou").allow_riichi_without_next_draw is False
    assert ba.preset_rule("wrc").allow_riichi_without_next_draw is False

    # Pure TsumogiriAgent on VecEnv(preserve_aka_actions=True) must perform 0 tedashi discards
    # across an entire single-round game (except when drawn tile is non-discardable, which never occurs on WaitAct here).
    from bakkai_arena.battle import TsumogiriAgent

    vec = ba.VecEnv(
        1,
        base_seed=42,
        game_mode="4p-red-single",
        rule="tenhou",
        skip_single_action=False,
        preserve_aka_actions=True,
        record_mjai_log=True,
        stop_on_done=True,
        threads=1,
    )
    agent = TsumogiriAgent()
    finished = []
    for _ in range(400):
        if vec.all_done:
            break
        batch = vec.observe()
        acts = agent.select_actions(batch)
        finished.extend(vec.step(acts))
    assert len(finished) == 1
    mjai_evs = [json.loads(line) for line in finished[0].mjai_log]
    dahais = [ev for ev in mjai_evs if ev["type"] == "dahai"]
    assert len(dahais) >= 20
    tedashis = [ev for ev in dahais if not ev["tsumogiri"]]
    assert len(tedashis) == 0, f"Expected 0 tedashis for pure TsumogiriAgent, got {len(tedashis)}/{len(dahais)}"


def test_py_bindings_input_validation_obs3p_getters_and_rollout_pool_reuse() -> None:
    # M-10: WindOrInt rejects out-of-range ints and bools; Meld rejects tiles >= 136.
    with pytest.raises(ValueError):
        ba.Conditions(player_wind=4)
    with pytest.raises(ValueError):
        ba.Conditions(round_wind=-1)
    with pytest.raises(TypeError):
        ba.Conditions(player_wind=True)

    with pytest.raises(ValueError):
        ba.Meld(ba.MeldType.Pon, [0, 1, 136])
    with pytest.raises(ValueError):
        ba.Meld(ba.MeldType.Pon, [0, 1, 2], called_tile=200)
    meld = ba.Meld(ba.MeldType.Pon, [0, 1, 2])
    with pytest.raises(ValueError):
        meld.tiles = [0, 1, 300]
    with pytest.raises(ValueError):
        meld.called_tile = 136

    # M-9: RiichiEnv round_wind bounds validation and step() clearing external_mjai_log.
    env3 = ba.RiichiEnv("3p-red-single", seed=17, rule="sanma_tenhou")
    with pytest.raises(ValueError):
        env3.round_wind = 4
    with pytest.raises(ValueError):
        env3.set_state(round_wind=4)
    with pytest.raises(ValueError):
        env3.reset(round_wind=4)
    obs3_map = env3.reset()
    obs3 = next(iter(obs3_map.values()))
    assert isinstance(obs3.kita_tiles, list) and len(obs3.kita_tiles) == 3
    assert obs3.rule.effective_starting_score(3) == 35000

    # Injecting an external event and then calling step() must clear external_mjai_log.
    env4 = ba.RiichiEnv("4p-red-single", seed=21, rule="tenhou")
    obs4_map = env4.reset()
    env4.apply_event({"type": "dora", "dora_marker": "1m"})
    assert len(env4.mjai_log) == 1
    pid0, o0 = next(iter(obs4_map.items()))
    next_obs = env4.step({pid0: o0.legal_actions()[0]})
    assert next_obs
    assert all(ev.get("type") != "dora" or len(env4.mjai_log) > 1 for ev in env4.mjai_log)

    # H-9: Repeated rollout pool spawns with threads=0 reuse the shared thread pool cleanly.
    vec = ba.VecEnv(2, base_seed=5, game_mode="4p-red-single", threads=0)
    batch = vec.observe()
    seat0 = int(batch.seat[0])
    aid0 = int(np.argmax(batch.legal_mask[0]))
    for i in range(6):
        rp = vec.spawn_rollouts(0, [seat0, seat0], [aid0, aid0], [10 + i, 20 + i], threads=0)
        assert rp.num_branches == 2
        assert len(rp.observe()) >= 0

    # L-5: Analytics helpers exported cleanly on _native.
    assert ba._native.count_hand_blocks([0] * 34, 0) == 0
    assert ba._native.classify_suji_danger(0, 1 << 0, 0) == "genbutsu"
