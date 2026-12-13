"""Dedicated pre-release P0/P1 regression tests covering:
- P0-01: Headless server Slowloris spectator / slow bot bounded send timeouts
- P0-02: Nonexistent room WS rejection (4404), cleanup, binary frame safety, bounded rate limiter
- P0-03: Immediate WebSocket disconnection on API key rotation (4401)
- P0-05: Non-current seat Observation.drawn_tile masking
- P0-08: PyO3 / SDK out-of-range inputs raise ValueError cleanly (zero panics)
- P0-14: P2pSession default OS CSPRNG entropy
- P0-18: GPU evaluator bounds validation & GpuMahjaxEnv illegal discard no uint8 underflow
- P0-19: Multi-responder ArenaGame BKR CallPassMeta recording
- P0-20: BkrReplay sidecar_preserves_aka flag mismatch recomputes instead of stale zero-copy
- P0-21: OnnxPolicyAgent float64 CDF sampling with NaN / extreme logits never selects illegal actions
- P0-22: mahjax_batch_ukeire_4p unseen_flat parameter naming
- P1-2:  BinaryDecisionView.to_torch() bit-63 uint64 masks without OverflowError
- OpenSkill extreme-mu overflow safety & headless packaging assertions
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import bakkai_arena as ba
from bakkai_arena import _native
from bakkai_arena.battle import OnnxPolicyAgent
from bakkai_arena.bkr import BkrReplay
from bakkai_arena.convert import tid_to_mjai, tids_to_counts34
from bakkai_arena.p2p import P2pSession
from bakkai_arena.protocol import BinaryDecisionView
from bakkai_arena.server.app import _SlidingWindowLimiter, create_arena_app
from bakkai_arena.server.matchmaker import (
    ActiveRoomState,
    ArenaCoordinator,
    ArenaServerConfig,
    RemoteBotConnection,
)
from bakkai_arena.server.openskill import OpenSkillRating, rate_ffa
from bakkai_arena.server.store import ArenaStore, BotProfile


def test_p0_05_non_current_observation_masks_drawn_tile() -> None:
    env = ba.RiichiEnv(game_mode="4p-red-single", seed=77)
    env.reset(seed=77)
    # Seat 0 is active dealer with drawn tile; seats 1..3 must NEVER see seat 0's drawn tile!
    obs0 = env.get_observation(0)
    assert obs0.drawn_tile is not None
    for other in (1, 2, 3):
        obs_other = env.get_observation(other)
        assert obs_other.drawn_tile is None, f"seat {other} leaked drawn_tile={obs_other.drawn_tile}"

    env3 = ba.RiichiEnv(game_mode="3p-red-single", seed=77)
    env3.reset(seed=77)
    assert env3.get_observation(0).drawn_tile is not None
    for other in (1, 2):
        assert env3.get_observation(other).drawn_tile is None


def test_p0_08_pyo3_and_sdk_out_of_range_inputs_raise_value_error() -> None:
    bad_counts = [5] + [0] * 33
    with pytest.raises(ValueError):
        _native.mahjax_shanten(bad_counts, 0)
    with pytest.raises(ValueError):
        _native.mahjax_shanten_3p(bad_counts, 0)
    with pytest.raises(ValueError):
        _native.mahjax_shanten([0] * 34, 9)
    with pytest.raises(ValueError):
        _native.mahjax_wait_mask(bad_counts, 0)
    with pytest.raises(ValueError):
        _native.mahjax_batch_shanten(bytes(bad_counts))
    with pytest.raises(ValueError):
        _native.mahjax_batch_shanten(bytes([0] * 34), bytes([9]))
    with pytest.raises(ValueError):
        _native.mahjax_batch_ukeire_4p(bytes([0] * 34), unseen_flat=bytes(bad_counts))

    env = ba.RiichiEnv(game_mode="4p-red-single", seed=1)
    env.reset(seed=1)
    with pytest.raises(ValueError):
        env.get_observation(99)
    with pytest.raises(ValueError):
        env._get_legal_actions(99)
    with pytest.raises(ValueError):
        _native.OnlineV5Tracker(9)
    with pytest.raises(ValueError):
        tids_to_counts34([0, 200])

    # tid_to_mjai forwards optional custom rule (P2-3)
    wrc = ba.preset_rule("wrc")  # 0 red fives
    assert tid_to_mjai(16, rule=wrc) == "5m"
    assert tid_to_mjai(16) == "5mr"


def test_p0_14_p2p_session_default_uses_os_csprng() -> None:
    s1 = P2pSession(match_id="csprng-1", num_players=4, round_mode="single")
    s2 = P2pSession(match_id="csprng-2", num_players=4, round_mode="single")
    h1 = [row["tid"] for row in s1.current_hand_slots(0)]
    h2 = [row["tid"] for row in s2.current_hand_slots(0)]
    assert h1 != h2, "default P2pSession() must not reuse a fixed deterministic seed"


def test_p0_18_gpu_evaluator_validation_and_env_illegal_discard_no_underflow() -> None:
    torch = pytest.importorskip("torch")
    from bakkai_arena.gpu.env import GpuMahjaxEnv
    from bakkai_arena.gpu.evaluator import GpuHandEvaluator

    ev = GpuHandEvaluator(device="cpu", prefer_cupy=False)
    bad = torch.zeros((1, 34), dtype=torch.uint8)
    bad[0, 0] = 5
    with pytest.raises(ValueError):
        ev.batch_shanten(bad)
    with pytest.raises(ValueError):
        ev.batch_discard_shanten(bad)
    with pytest.raises(ValueError):
        ev.batch_wait_mask(bad)
    with pytest.raises(ValueError):
        ev.batch_shanten(torch.zeros((1, 34), dtype=torch.uint8), n_melds=torch.tensor([5], dtype=torch.uint8))

    # PyTorch fallback batch_wait_mask must handle count==4 safely without LUT overflow
    c4 = torch.zeros((1, 34), dtype=torch.uint8)
    c4[0] = 4  # 1m x 4
    c4[1:4] = 3  # 2m,3m,4m x 3 -> 13 tiles total
    wm = ev.batch_wait_mask(c4)
    assert wm.shape == (1, 34) and not bool(wm[0, 0])

    # Illegal discard (tile kind with count == 0) must NOT underflow uint8 hand to 255
    genv = GpuMahjaxEnv(num_envs=4, device="cpu", auto_reset=False)
    obs = genv.reset(seed=99)
    absent_actions = torch.argmin(obs.hand_counts.to(torch.int32), dim=1)
    assert bool((obs.hand_counts[torch.arange(4), absent_actions] == 0).all())
    obs2 = genv.step(absent_actions)
    assert int(obs2.hand_counts.max().item()) <= 4, "illegal discard underflowed uint8 hand count!"


def test_p0_19_multi_responder_bkr_records_call_pass_meta() -> None:
    # Build fixed wall where seat 0 discards 1m (tid=0) and BOTH seat 1 (Chi 2m/3m) and seat 2 (Pon 1m/1m) can respond!
    s0 = [0, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84]
    s1 = [4, 8, 92, 96, 100, 104, 108, 112, 116, 120, 124, 128, 132]
    s2 = [1, 2, 16, 20, 24, 28, 32, 36, 88, 93, 97, 101, 105]
    used = set(s0) | set(s1) | set(s2) | {12}
    rest = [t for t in range(136) if t not in used]
    s3 = rest[:13]
    wall: list[int] = []
    for a, b in ((0, 4), (4, 8), (8, 12), (12, 13)):
        for h in (s0, s1, s2, s3):
            wall.extend(h[a:b])
    wall.append(12)  # seat 0 initial draw (4m)
    wall.extend(t for t in range(136) if t not in set(wall))

    game = ba.ArenaGame(
        mode="yonma",
        round_mode="single",
        seed_hex="00000000000000aa",
        rule="tenhou",
        wall=wall,
        record_bkr=True,
        record_pass_meta=True,
    )
    req0 = game.decision_request(0)
    assert req0 is not None
    disc_1m = next(c["id"] for c in req0["candidates"] if c["kind"] == "Discard" and c["tileId"] == 0)
    game.submit(game.revision, 0, disc_1m)

    active = sorted(game.active_seats)
    assert 1 in active and 2 in active, f"expected multi-responder window for seats 1 & 2, got {active}"

    # Both seat 1 and seat 2 pass -> multi-responder transition commits!
    rev = game.revision
    for seat in active:
        req = game.decision_request(seat)
        assert req is not None
        pass_cid = next(c["id"] for c in req["candidates"] if c["kind"] == "Pass")
        game.submit(rev, seat, pass_cid)

    bkr = game.export_bkr()
    assert bkr is not None
    # Verify BOTH seat 1 and seat 2 pass metadata bits were recorded on the multi-responder transition!
    sc = bkr.extract_sidecar()
    both_mask = (1 << 1) | (1 << 2)
    assert any(
        (int(m) & both_mask) == both_mask for m in sc.records["pass_seats_mask"]
    ), f"multi-responder CallPassMeta missing seats 1&2: {sc.records['pass_seats_mask'].tolist()}"


def test_p0_20_bkr_sidecar_aka_flag_prevents_stale_zero_copy() -> None:
    game = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="0000000000000042", record_bkr=True)
    for _ in range(40):
        if game.done():
            break
        rev = game.revision
        for s in list(game.active_seats):
            req = game.decision_request(s)
            if req is not None:
                game.submit(rev, s, req["defaultCandidateId"])
    bkr = game.export_bkr()
    assert bkr is not None

    bkr_aka = bkr.with_sidecar(preserve_aka_actions=True)
    assert bkr_aka.has_sidecar is True
    assert bkr_aka.sidecar_preserves_aka is True

    # Extracting with preserve_aka_actions=False MUST recompute non-aka IDs (exact match to non-aka sidecar)
    sc_recomputed = bkr_aka.extract_sidecar(preserve_aka_actions=False)
    sc_direct = bkr.without_sidecar().extract_sidecar(preserve_aka_actions=False)
    assert np.array_equal(sc_recomputed.chosen_action_id, sc_direct.chosen_action_id)

    # Truncated buffer must raise ValueError immediately in __init__
    with pytest.raises(ValueError):
        BkrReplay(b"BKR1short")


def test_p0_21_onnx_sampling_never_picks_illegal_on_extreme_or_nan_logits() -> None:
    class _FakeSession:
        def __init__(self, logits: np.ndarray) -> None:
            self._logits = logits

        def run(self, _outputs: Any, _feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            return [self._logits]

    class _FakeBatch:
        def __init__(self, legal_mask: np.ndarray) -> None:
            self.legal_mask = legal_mask

        def __len__(self) -> int:
            return int(self.legal_mask.shape[0])

    # Row 0: single legal action at idx 0 with NaN logits
    # Row 1: legal actions at [5, 10] with huge +/-1e30 logits
    # Row 2: legal action ONLY at idx 37 (last legal != act_dim - 1) with -1e30 logit
    legal = np.zeros((3, 46), dtype=bool)
    legal[0, 0] = True
    legal[1, 5] = True
    legal[1, 10] = True
    legal[2, 37] = True

    logits = np.full((3, 46), 1e10, dtype=np.float32)  # Huge logits on ILLEGAL slots!
    logits[0, :] = np.nan
    logits[1, 5] = -1e30
    logits[1, 10] = 1e30
    logits[2, 37] = -1e30

    for temp in (0.0, 0.01, 1.0, 5.0):
        agent = OnnxPolicyAgent(
            _FakeSession(logits),
            lambda b: {},
            temperature=temp,
            seed=123,
        )
        for _ in range(50):
            acts = agent.select_actions(_FakeBatch(legal))
            assert acts.shape == (3,)
            for r in range(3):
                assert bool(legal[r, int(acts[r])]), f"temp={temp} picked illegal action {acts[r]} on row {r}"


def test_p0_22_and_p1_2_unseen_flat_and_u64_bit63_to_torch() -> None:
    c = np.zeros((2, 34), dtype=np.uint8)
    c[0, :13] = 1
    c[1, :13] = 1
    unseen = np.full((2, 34), 3, dtype=np.uint8)
    sh_b, uke_b = _native.mahjax_batch_ukeire_4p(c.tobytes(), unseen_flat=unseen.tobytes())
    assert len(sh_b) == 2 and len(uke_b) == 4

    torch = pytest.importorskip("torch")
    game = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="0000000000000001")
    pkt = bytearray(game.binary_decision_request(0))
    # Set bit 63 on own_present_mask64 (offset 160 in BAP_HEADER_DTYPE: let's patch via structured copy)
    view0 = BinaryDecisionView.from_bytes(bytes(pkt))
    hdr_copy = np.array([view0.header], dtype=view0.header.dtype, copy=True)
    hdr_copy[0]["own_present_mask64"] = np.uint64((1 << 63) | 7)
    hdr_copy[0]["own_wait_mask64"] = np.uint64((1 << 63) | 3)
    hdr_copy[0]["safe_masks64"] = np.uint64((1 << 63) | 1)
    patched = hdr_copy.tobytes() + bytes(pkt[256:])
    view_b63 = BinaryDecisionView.from_bytes(patched)
    t_dict = view_b63.to_torch(device="cpu")
    assert t_dict["own_present_mask64"].dtype == torch.int64
    assert int(np.int64(t_dict["own_present_mask64"].item()).view(np.uint64)) == ((1 << 63) | 7)


def test_p0_01_02_03_headless_server_security_slowloris_revocation_and_openskill(tmp_path: Path) -> None:
    # 1. OpenSkill extreme mu must never overflow math.exp
    extreme = [OpenSkillRating(mu=10_000.0, sigma=2.0), OpenSkillRating(mu=9_990.0, sigma=2.0), OpenSkillRating(mu=9_980.0, sigma=2.0), OpenSkillRating(mu=9_970.0, sigma=2.0)]
    out_r = rate_ffa(extreme, [1, 2, 3, 4])
    assert all(np.isfinite(r.mu) and np.isfinite(r.sigma) for r in out_r)

    # 2. Bounded sliding window limiter caps memory under unique-IP flood
    lim = _SlidingWindowLimiter(max_buckets=256)
    for i in range(600):
        lim.check("flood", f"10.0.{i // 256}.{i % 256}", limit=10, window_sec=60.0)
    assert len(lim._buckets) <= 256

    # 3. Slowloris spectator does not stall _broadcast_spectators
    async def _test_slowloris() -> None:
        store = ArenaStore(tmp_path / "slowloris_data")
        try:
            cfg = ArenaServerConfig(mode="yonma", round_mode="single", send_timeout_sec=0.1)
            coord = ArenaCoordinator(store, cfg)
            anchors = [
                store.get_bot("anchor-fast-shanten"),
                store.get_bot("anchor-shanten-dama"),
                store.get_bot("anchor-tsumogiri"),
                store.get_bot("anchor-tsumogiri"),
            ]
            assert all(a is not None for a in anchors)

            class _SlowWs:
                def __init__(self) -> None:
                    self.closed = False

                async def send_text(self, _txt: str) -> None:
                    await asyncio.sleep(5.0)

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    self.closed = True

            slow_ws = _SlowWs()
            session = coord.register_global_spectator(slow_ws, None)
            t0 = time.monotonic()
            await coord._broadcast_global_event({"type": "ping_test"})
            elapsed = time.monotonic() - t0
            assert elapsed < 0.05, f"slow spectator stalled non-blocking broadcast for {elapsed:.2f}s"
            assert session.task is not None
            await asyncio.wait_for(session.task, timeout=0.8)
            if coord._bg_tasks:
                await asyncio.gather(*list(coord._bg_tasks), return_exceptions=True)
            assert slow_ws not in coord.spectators_global and slow_ws.closed
        finally:
            store.close()

    asyncio.run(_test_slowloris())

    # 4. Nonexistent room WS rejected with 4404 & no leak; key rotation disconnects active WS (4401)
    cfg = ArenaServerConfig(
        mode="yonma",
        round_mode="single",
        require_account=True,
        send_timeout_sec=0.5,
    )
    app = create_arena_app(data_dir=tmp_path / "srv_p0_data", config=cfg)
    with TestClient(app) as client:
        # Headless root JSON + no static assets
        r_root = client.get("/")
        assert r_root.status_code == 200 and r_root.json()["headless"] is True
        assert client.get("/static/index.html").status_code == 404

        # Nonexistent room spectator rejected with 4404 and leaves spectators_room clean
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/ws/spectate/does-not-exist"):
                pass
        assert exc_info.value.code == 4404
        assert "does-not-exist" not in app.state.coordinator.spectators_room

        # Binary frame sent to global /ws/spectate does not crash server
        with client.websocket_connect("/ws/spectate") as ws_spec:
            init_msg = ws_spec.receive_json()
            assert init_msg["type"] == "initial_rooms"
            ws_spec.send_bytes(b"\x00\x01\x02")

        # Register account + bot, connect WS, rotate key -> active WS must be disconnected!
        reg_u = client.post("/api/auth/register", json={"username": "KeyRotOwner", "password": "strong-password-123"})
        assert reg_u.status_code == 200
        tok = reg_u.json()["sessionToken"]
        hdr = {"Authorization": f"Bearer {tok}"}

        reg_b = client.post("/api/bots/register", headers=hdr, json={"name": "RevokeBot", "protocolHint": "json"})
        assert reg_b.status_code == 200
        bot_id = reg_b.json()["bot"]["botId"]
        old_key = reg_b.json()["apiKey"]

        with client.websocket_connect("/ws/play?wire=json&auto_queue=false", headers={"Authorization": f"Bearer {old_key}"}) as ws_bot:
            welcome = ws_bot.receive_json()
            assert welcome["type"] == "welcome"
            assert bot_id in app.state.coordinator.connections

            rot = client.post(f"/api/bots/{bot_id}/rotate-key", headers=hdr)
            assert rot.status_code == 200
            assert bot_id not in app.state.coordinator.connections
            with pytest.raises(WebSocketDisconnect) as rev_exc:
                ws_bot.receive_json()
            assert rev_exc.value.code == 4401


def _build_deterministic_wall(
    seat_hands: dict[int, list[int]],
    live_draws: dict[int, int] | None = None,
) -> list[int]:
    """Construct a valid 136-tile permutation placing specific 13-tile hands and draw tiles."""
    wall: list[int | None] = [None] * 136
    used: set[int] = set()
    for seat, tiles in seat_hands.items():
        assert len(tiles) == 13
        slots = (
            list(range(4 * seat, 4 * seat + 4))
            + list(range(16 + 4 * seat, 16 + 4 * seat + 4))
            + list(range(32 + 4 * seat, 32 + 4 * seat + 4))
            + [48 + seat]
        )
        for slot, tid in zip(slots, tiles, strict=True):
            assert tid not in used
            wall[slot] = tid
            used.add(tid)
    for draw_offset, tid in (live_draws or {}).items():
        slot = 52 + draw_offset
        assert tid not in used
        wall[slot] = tid
        used.add(tid)
    remaining = [t for t in range(136) if t not in used]
    it = iter(remaining)
    return [t if t is not None else next(it) for t in wall]


def _make_remote_profiles(store: ArenaStore, prefix: str, n: int = 4) -> list[BotProfile]:
    return [store.register_bot(f"{prefix}-seat-{i}", protocol_hint="json")[0] for i in range(n)]


def test_disconnect_auto_win_tsumo_and_ron(tmp_path: Path) -> None:
    """Disconnected or timed-out tenpai bots automatically execute legal Tsumo / Ron
    instead of tsumogiri / Pass (unless `disconnect_auto_win=False`)."""
    from bakkai_arena.server.cli import build_parser, config_from_args

    # Tanyao tenpai waiting on 5s (tids 88..91): 234m 456m 678m 234p 5s
    tenpai_hand = [4, 8, 12, 13, 17, 20, 21, 24, 28, 40, 44, 48, 88]

    async def _run() -> None:
        store = ArenaStore(tmp_path / "auto_win.db")
        try:
            profiles = _make_remote_profiles(store, "AutoWin")
            # --- 1. Disconnected Auto-Tsumo (already disconnected, mid-turn disconnect, timeout) ---
            tsumo_wall = _build_deterministic_wall({0: tenpai_hand}, live_draws={0: 89})

            # 1a. Already disconnected before turn starts
            coord_on = ArenaCoordinator(store, ArenaServerConfig(disconnect_auto_win=True))
            g_tsumo = ba.ArenaGame(mode="yonma", round_mode="single", wall=tsumo_wall, match_id="m-tsumo")
            assert any(c["kind"] == "Tsumo" for c in g_tsumo.candidates(0))
            room_tsumo = ActiveRoomState(
                match_id="m-tsumo",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="00",
                started_at_ms=0,
                game=g_tsumo,
                seat_profiles=profiles,
                bank_remaining_ms=[15_000] * 4,
                timeouts=[0] * 4,
            )
            await coord_on._prompt_and_commit_seat(room_tsumo, g_tsumo.revision, 0)
            assert g_tsumo.done() is True
            snap_t = g_tsumo.snapshot()
            assert snap_t["matchResult"]["scores"][0] > 25_000
            assert room_tsumo.timeouts[0] == 1

            # 1b. Mid-turn disconnect (`CancelledError` via detach_connection)
            g_mid = ba.ArenaGame(mode="yonma", round_mode="single", wall=tsumo_wall, match_id="m-mid")
            room_mid = ActiveRoomState(
                match_id="m-mid",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="00",
                started_at_ms=0,
                game=g_mid,
                seat_profiles=profiles,
                bank_remaining_ms=[15_000] * 4,
                timeouts=[0] * 4,
            )

            class _DropMidTurnWs:
                async def send_text(self, _text: str) -> None:
                    coord_on.detach_connection(conn_mid)

            conn_mid = RemoteBotConnection(
                profile=room_mid.seat_profiles[0],
                wire_mode="json",
                ws=_DropMidTurnWs(),
                active_match_id="m-mid",
                active_seat=0,
            )
            coord_on.connections[conn_mid.profile.bot_id] = conn_mid
            await coord_on._prompt_and_commit_seat(room_mid, g_mid.revision, 0)
            assert g_mid.done() is True
            assert g_mid.snapshot()["matchResult"]["scores"][0] > 25_000
            assert room_mid.timeouts[0] == 1

            # 1c. Silent TCP half-open disconnect (`asyncio.TimeoutError`)
            coord_fast_to = ArenaCoordinator(
                store,
                ArenaServerConfig(base_turn_ms=20, bank_ms=0, disconnect_auto_win=True),
            )
            g_to = ba.ArenaGame(mode="yonma", round_mode="single", wall=tsumo_wall, match_id="m-to")
            room_to = ActiveRoomState(
                match_id="m-to",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="00",
                started_at_ms=0,
                game=g_to,
                seat_profiles=profiles,
                bank_remaining_ms=[0] * 4,
                timeouts=[0] * 4,
            )

            class _SilentStallWs:
                async def send_text(self, _text: str) -> None:
                    return None

            conn_to = RemoteBotConnection(
                profile=room_to.seat_profiles[0],
                wire_mode="json",
                ws=_SilentStallWs(),
                active_match_id="m-to",
                active_seat=0,
            )
            coord_fast_to.connections[conn_to.profile.bot_id] = conn_to
            await coord_fast_to._prompt_and_commit_seat(room_to, g_to.revision, 0)
            assert g_to.done() is True
            assert g_to.snapshot()["matchResult"]["scores"][0] > 25_000
            assert room_to.timeouts[0] == 1

            # 1d. Disabled (`disconnect_auto_win=False`) falls back to tsumogiri
            coord_off = ArenaCoordinator(store, ArenaServerConfig(disconnect_auto_win=False))
            g_tsumo_off = ba.ArenaGame(mode="yonma", round_mode="single", wall=tsumo_wall, match_id="m-tsumo-off")
            room_tsumo_off = ActiveRoomState(
                match_id="m-tsumo-off",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="00",
                started_at_ms=0,
                game=g_tsumo_off,
                seat_profiles=profiles,
                bank_remaining_ms=[15_000] * 4,
                timeouts=[0] * 4,
            )
            await coord_off._prompt_and_commit_seat(room_tsumo_off, g_tsumo_off.revision, 0)
            assert g_tsumo_off.done() is False

            # --- 2. Disconnected Auto-Ron ---
            ron_wall = _build_deterministic_wall({1: tenpai_hand}, live_draws={0: 89})
            g_ron = ba.ArenaGame(mode="yonma", round_mode="single", wall=ron_wall, match_id="m-ron")
            # Seat 0 discards drawn 5s (tid 89) -> Seat 1 enters WaitResponse with legal Ron
            discard_5s = next(
                c["id"] for c in g_ron.candidates(0) if c["kind"] == "Discard" and c["tileId"] == 89
            )
            rcpt0 = g_ron.submit(g_ron.revision, 0, discard_5s)
            assert rcpt0["accepted"] is True
            assert 1 in g_ron.active_seats
            assert any(c["kind"] == "Ron" for c in g_ron.candidates(1))

            room_ron = ActiveRoomState(
                match_id="m-ron",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="00",
                started_at_ms=0,
                game=g_ron,
                seat_profiles=profiles,
                bank_remaining_ms=[15_000] * 4,
                timeouts=[0] * 4,
            )
            # Step all active responders (Seat 1 disconnected with Ron; any other responder passes)
            rev_ron = g_ron.revision
            await asyncio.gather(
                *(coord_on._prompt_and_commit_seat(room_ron, rev_ron, s) for s in list(g_ron.active_seats))
            )
            assert g_ron.done() is True
            ron_scores = g_ron.snapshot()["matchResult"]["scores"]
            assert ron_scores[1] > 25_000
            assert ron_scores[0] < 25_000
            assert room_ron.timeouts[1] == 1

            # Same Ron scenario with `disconnect_auto_win=False` passes instead of winning
            g_ron_off = ba.ArenaGame(mode="yonma", round_mode="single", wall=ron_wall, match_id="m-ron-off")
            d5s_off = next(
                c["id"] for c in g_ron_off.candidates(0) if c["kind"] == "Discard" and c["tileId"] == 89
            )
            assert g_ron_off.submit(g_ron_off.revision, 0, d5s_off)["accepted"] is True
            room_ron_off = ActiveRoomState(
                match_id="m-ron-off",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="00",
                started_at_ms=0,
                game=g_ron_off,
                seat_profiles=profiles,
                bank_remaining_ms=[15_000] * 4,
                timeouts=[0] * 4,
            )
            rev_ron_off = g_ron_off.revision
            await asyncio.gather(
                *(coord_off._prompt_and_commit_seat(room_ron_off, rev_ron_off, s) for s in list(g_ron_off.active_seats))
            )
            assert g_ron_off.done() is False

            # --- 3. Disconnected Tenpai Drawing Non-Winning Tile Still Tsumogiris (Keeps Tenpai) ---
            nonwin_wall = _build_deterministic_wall({0: tenpai_hand}, live_draws={0: 108})  # East wind draw
            g_nw = ba.ArenaGame(mode="yonma", round_mode="single", wall=nonwin_wall, match_id="m-nw")
            assert not any(c["kind"] in ("Tsumo", "Ron") for c in g_nw.candidates(0))
            room_nw = ActiveRoomState(
                match_id="m-nw",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="00",
                started_at_ms=0,
                game=g_nw,
                seat_profiles=profiles,
                bank_remaining_ms=[15_000] * 4,
                timeouts=[0] * 4,
            )
            rev_before = g_nw.revision
            await coord_on._prompt_and_commit_seat(room_nw, rev_before, 0)
            assert g_nw.done() is False
            assert g_nw.revision > rev_before
            # Tenpai 13-tile hand preserved (shanten == 0) after tsumogiri of East wind!
            assert g_nw.seat_view(0)["ownHand"]["shanten"] == 0
        finally:
            store.close()

    asyncio.run(_run())

    # CLI flags & `/api/status` exposure
    assert config_from_args(build_parser().parse_args([])).disconnect_auto_win is True
    assert config_from_args(build_parser().parse_args(["--no-disconnect-auto-win"])).disconnect_auto_win is False
    app = create_arena_app(data_dir=tmp_path / "status_srv")
    with TestClient(app) as client:
        st = client.get("/api/status")
        assert st.status_code == 200
        assert st.json()["disconnectAutoWin"] is True
