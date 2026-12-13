"""End-to-end Python tests for Server-less Steam P2P Anti-Cheat & Host-Disconnect Failover
(Option 1: Pure Zero-Server Architecture, ``bakkai_arena.p2p``).
"""

from __future__ import annotations

import json
import pytest

import bakkai_arena as ba


@pytest.mark.parametrize("players, rule", [(3, "sanma_tenhou"), (4, "tenhou")])
def test_p2p_east_match_extends_when_no_player_has_reached_target(players, rule):
    # This seed exhausts East at starting scores. Use a local single-peer session.
    game = ba.P2pSession("season", num_players=players, round_mode="east",
                         seed=1, human_seats=[0], rule=rule)
    for _ in range(1200):
        if game.done():
            break
        game.step_default()
    assert game.done()
    starts = [e for e in game.export_bkr().to_mjai() if e["type"] == "start_kyoku"]
    assert starts[players]["bakaze"] == "S" and starts[players]["kyoku"] == 1
    assert all(e["bakaze"] in ("E", "S") for e in starts)


def test_p2p_4p_zero_plaintext_wall_split_brain_guard_and_4_to_3_to_2_failover() -> None:
    sess = ba.P2pSession(
        "steam-4p-hanchan",
        num_players=4,
        round_mode="single",
        rule="tenhou",
        human_seats=[0, 1, 2, 3],
        seed=2026,
    )
    assert sess.has_zero_plaintext_wall is True
    assert sess.integrity_mode == "cryptographic_quorum_verified"
    assert "ML-DSA-87" in sess.crypto_suite
    assert "ML-KEM-1024" in sess.crypto_suite
    assert "NIST-P384" in sess.crypto_suite
    assert sess.quorum_threshold == 3
    assert sess.peer_private_slot_count(0) == 14
    for opp in (1, 2, 3):
        assert sess.peer_private_slot_count(opp) == 13

    for _ in range(6):
        qc = sess.step_default()
        assert len(qc["votes"]) == 4

    # 1. Network partition 2 vs 2 cannot kick Host (seat 0): requires 3-of-4 quorum!
    with pytest.raises(ValueError, match="QuorumNotMet"):
        sess.disconnect_peer(0, [2, 3])

    # 2. Host (seat 0) hard-crashes -> seats [1, 2, 3] advance epoch 0->1 and proactively reshare (3,4)->(2,3)!
    cert1 = sess.disconnect_peer(0, [1, 2, 3])
    assert cert1["new_epoch"] == 1
    assert cert1["threshold_after"] == 2
    assert sess.peer_private_slot_count(0) is None
    assert sess.has_zero_plaintext_wall is True

    for _ in range(6):
        if not sess.done():
            sess.step_default()

    # 3. Seat 1 ALSO crashes (3 -> 2) -> seats [2, 3] advance epoch 1->2 and finish cryptographically!
    cert2 = sess.disconnect_peer(1, [2, 3])
    assert cert2["new_epoch"] == 2
    assert sess.has_zero_plaintext_wall is True

    while not sess.done():
        sess.step_default()

    bkr_doc = sess.export_bkr()
    meta = bkr_doc.to_dict()["metadata"]
    assert meta["p2pIntegrity"] == "cryptographic_quorum_verified"
    assert meta["finalEpoch"] == 2
    assert bkr_doc.num_kyokus == 1


def test_p2p_option1_two_to_one_single_survivor_unrated_fallback() -> None:
    sess = ba.P2pSession(
        "steam-2h2b-friend",
        num_players=4,
        round_mode="single",
        rule="tenhou",
        human_seats=[0, 1],
        seed=888,
    )
    assert sess.has_zero_plaintext_wall is True
    assert sess.integrity_mode == "cryptographic_quorum_verified"

    for _ in range(5):
        sess.step_default()

    hand_before = [row["tid"] for row in sess.current_hand_slots(0)]

    # Seat 1 disconnects -> lone remaining human Seat 0 enters Option 1 SingleSurvivorUnrated seamlessly!
    cert = sess.disconnect_peer(1, [0])
    assert cert["new_epoch"] == 1
    assert sess.integrity_mode == "single_survivor_unrated"
    hand_after = [row["tid"] for row in sess.current_hand_slots(0)]
    assert hand_before == hand_after

    while not sess.done():
        sess.step_default()

    bkr_doc = sess.export_bkr()
    assert bkr_doc.to_dict()["metadata"]["p2pIntegrity"] == "single_survivor_unrated"


def test_p2p_cryptographic_anticheat_catches_tile_swap_and_fake_riichi() -> None:
    sess = ba.P2pSession(
        "steam-anticheat",
        num_players=4,
        round_mode="single",
        rule="tenhou",
        human_seats=[0, 1, 2, 3],
        seed=9999,
    )
    # Grab seat 0's newly drawn slot (`slot >= 52`)
    hand0 = sess.current_hand_slots(0)
    drawn = max(hand0, key=lambda r: r["slot"])
    forged_tid = 0 if drawn["tid"] == 52 else 52

    # 1. Tile-swap forgery rejected immediately with 3 witness ML-DSA-87 signatures!
    assert len(drawn["unlockScalar"]) == 48
    with pytest.raises(ValueError) as exc_info:
        sess.submit_discard(0, drawn["slot"], forged_tid, drawn["unlockScalar"], tsumogiri=True)
    err_obj = json.loads(str(exc_info.value))
    slash = err_obj["CheatDetected"]
    assert slash["culprit_seat"] == 0
    assert slash["kind"] == "InvalidTileOpening"
    assert len(slash["witness_signatures"]) == 3

    # 2. Fake concealed Riichi with non-tenpai hand caught at Post-Kyoku Cryptographic Audit:
    #    records verifiable SlashEvidence, applies Tenhou mangan chombo penalty, and completes
    #    the kyoku cleanly without deadlocking!
    sess.submit_discard(
        0,
        drawn["slot"],
        drawn["tid"],
        drawn["unlockScalar"],
        tsumogiri=True,
        declare_riichi=True,
    )
    while not sess.done():
        sess.step_default()
    assert sess.done() is True
    log = sess.slash_log()
    assert len(log) == 2
    assert log[1]["culprit_seat"] == 0
    assert log[1]["kind"] == "IllegalConcealedRiichi"
    assert len(log[1]["witness_signatures"]) == 3
    assert sum(sess.scores) == 100_000
    assert sess.scores[0] <= 12_000


def test_p2p_u8_range_validation_raises_value_error() -> None:
    with pytest.raises(ValueError, match="num_players"):
        ba.P2pSession("bad-np", num_players=-1)
    with pytest.raises(ValueError, match="num_players"):
        ba.P2pSession("bad-np", num_players=256)
    with pytest.raises(ValueError, match="human_seats"):
        ba.P2pSession("bad-hs", human_seats=[-1])
    with pytest.raises(ValueError, match="seed"):
        ba.P2pSession("bad-seed", seed=-1)

    sess = ba.P2pSession("range-check", num_players=4, human_seats=[0], seed=7)
    with pytest.raises(ValueError, match="seat"):
        sess.peer_private_slot_count(-1)
    with pytest.raises(ValueError, match="seat"):
        sess.peer_private_slot_count(256)
    with pytest.raises(ValueError, match="seat"):
        sess.current_hand_slots(-1)
    with pytest.raises(ValueError, match="seat"):
        sess.submit_discard(-1, 0, 0, bytes(48))
    with pytest.raises(ValueError, match="slot"):
        sess.submit_discard(0, 256, 0, bytes(48))
    with pytest.raises(ValueError, match="claimed_tid"):
        sess.submit_discard(0, 0, 256, bytes(48))
    with pytest.raises(ValueError, match="crashed_seat"):
        sess.disconnect_peer(-1, [0])
    with pytest.raises(ValueError, match="voter_seats"):
        sess.disconnect_peer(0, [256])
