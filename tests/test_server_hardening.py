"""Regression tests for P0/P1/P2 arena server reliability, security, and engineering fixes."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import bakkai_arena as ba
from bakkai_arena.server import ArenaCoordinator, ArenaServerConfig, ArenaStore, create_arena_app
from bakkai_arena.server.cli import build_parser, config_from_args
from bakkai_arena.server.matchmaker import ActiveRoomState, RemoteBotConnection


def test_spectator_per_connection_send_lock_and_empty_room_cleanup(tmp_path: Path) -> None:
    async def _run() -> None:
        store = ArenaStore(tmp_path / "spec_lock_data")
        try:
            cfg = ArenaServerConfig(mode="yonma", round_mode="single", send_timeout_sec=0.2)
            coord = ArenaCoordinator(store, cfg)

            class _ConcurrencyCheckingWs:
                def __init__(self) -> None:
                    self.in_flight = 0
                    self.max_in_flight = 0
                    self.sent: list[str] = []
                    self.closed = False

                async def send_text(self, payload: str) -> None:
                    self.in_flight += 1
                    self.max_in_flight = max(self.max_in_flight, self.in_flight)
                    try:
                        await asyncio.sleep(0.01)
                        self.sent.append(payload)
                    finally:
                        self.in_flight -= 1

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    self.closed = True

            ws_ok = _ConcurrencyCheckingWs()
            coord.register_global_spectator(ws_ok, None)
            # Fire 6 broadcasts concurrently into the bounded maxsize=4 queue: non-blocking,
            # strictly serialized by the per-spectator writer task, preserving newest frames.
            await asyncio.gather(
                *(coord._broadcast_global_event({"type": "tick", "i": i}) for i in range(6))
            )
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and (
                not ws_ok.sent or json.loads(ws_ok.sent[-1])["i"] != 5
            ):
                await asyncio.sleep(0.01)
            assert ws_ok.max_in_flight == 1, "concurrent send_text calls overlapped without per-connection writer"
            assert 1 <= len(ws_ok.sent) <= 4
            assert json.loads(ws_ok.sent[-1])["i"] == 5
            coord.unregister_global_spectator(ws_ok)
            assert ws_ok not in coord._spectator_sessions

            # Slow room spectator MUST NOT block _broadcast_spectators, and is evicted after send_timeout_sec
            class _SlowRoomWs:
                def __init__(self) -> None:
                    self.closed = False
                    self.close_code: int | None = None

                async def send_text(self, _payload: str) -> None:
                    await asyncio.sleep(5.0)

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    self.closed = True
                    self.close_code = code

            slow_ws = _SlowRoomWs()
            game = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="0000000000000001", match_id="m-spec-1")
            anchors = [
                store.get_bot("anchor-fast-shanten"),
                store.get_bot("anchor-shanten-dama"),
                store.get_bot("anchor-tsumogiri"),
                store.get_bot("anchor-tsumogiri"),
            ]
            assert all(a is not None for a in anchors)
            room = ActiveRoomState(
                match_id="m-spec-1",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="0000000000000001",
                started_at_ms=1000,
                game=game,
                seat_profiles=anchors,
                bank_remaining_ms=[5000] * 4,
                timeouts=[0] * 4,
            )
            coord.register_room_spectator("m-spec-1", slow_ws)
            t0 = time.monotonic()
            await coord._broadcast_spectators(room)
            # Non-blocking put_nowait returns immediately without waiting for slow_ws!
            assert time.monotonic() - t0 < 0.08
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and not slow_ws.closed:
                await asyncio.sleep(0.02)
            assert slow_ws.closed is True
            assert slow_ws.close_code == 1008
            assert "m-spec-1" not in coord.spectators_room
            assert slow_ws not in coord._spectator_sessions
        finally:
            await coord.stop()
            store.close()

    asyncio.run(_run())


def test_ladder_queue_not_popped_when_spawn_room_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _run() -> None:
        store = ArenaStore(tmp_path / "queue_rollback_data")
        try:
            cfg = ArenaServerConfig(
                mode="yonma",
                round_mode="single",
                anchor_fill_after_sec=0.0,
            )
            coord = ArenaCoordinator(store, cfg)

            class _DummyWs:
                async def send_text(self, _t: str) -> None:
                    pass

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    pass

            # 1. Full 4-bot table failure preserves all 4 bots in queue
            bots4 = [store.register_bot(f"QueueBot-{i}", protocol_hint="json")[0] for i in range(4)]
            for b in bots4:
                conn = RemoteBotConnection(profile=b, wire_mode="json", ws=_DummyWs(), auto_queue=True)
                await coord.attach_connection(conn)
            orig_ts = dict(coord.ladder_queues["yonma"])
            assert len(orig_ts) == 4

            async def _boom(*_args: Any, **_kwargs: Any) -> str:
                raise RuntimeError("simulated spawn_room failure")

            monkeypatch.setattr(coord, "spawn_room", _boom)
            with pytest.raises(RuntimeError, match="simulated spawn_room failure"):
                await coord._try_form_matches("yonma")
            assert coord.ladder_queues["yonma"] == orig_ts

            # 2. Anchor-fill (< 4 bots) failure also preserves queued bots
            for b in bots4[1:]:
                coord.leave_queue(b.bot_id)
            orig_single = dict(coord.ladder_queues["yonma"])
            assert len(orig_single) == 1
            with pytest.raises(RuntimeError, match="simulated spawn_room failure"):
                await coord._try_form_matches("yonma")
            assert coord.ladder_queues["yonma"] == orig_single
        finally:
            store.close()

    asyncio.run(_run())


def test_record_finished_match_failure_logs_notifies_bots_and_cleans_room(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def _run() -> None:
        store = ArenaStore(tmp_path / "persist_fail_data")
        try:
            cfg = ArenaServerConfig(
                mode="yonma",
                round_mode="single",
                base_turn_ms=25,
                bank_ms=10,
            )
            coord = ArenaCoordinator(store, cfg)
            prof, _ = store.register_bot("PersistFailBot", protocol_hint="json")
            anchors = [
                store.get_bot("anchor-fast-shanten"),
                store.get_bot("anchor-shanten-dama"),
                store.get_bot("anchor-tsumogiri"),
            ]
            assert all(a is not None for a in anchors)

            class _RecordingWs:
                def __init__(self) -> None:
                    self.sent: list[dict[str, Any]] = []

                async def send_text(self, payload: str) -> None:
                    self.sent.append(json.loads(payload))

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    pass

            ws = _RecordingWs()
            conn = RemoteBotConnection(profile=prof, wire_mode="json", ws=ws, auto_queue=False)
            await coord.attach_connection(conn)

            def _fail_record(**_kwargs: Any) -> dict[str, Any]:
                raise sqlite3.OperationalError("database is locked")

            monkeypatch.setattr(store, "record_finished_match", _fail_record)

            with caplog.at_level(logging.ERROR):
                mid = await coord.spawn_room([prof, *anchors], seed_hex="0000000000000009")
                await asyncio.wait_for(coord.room_tasks[mid], timeout=15.0)

            assert mid not in coord.active_rooms
            assert mid not in coord.room_tasks
            assert mid not in coord.spectators_room
            assert conn.active_match_id is None
            assert conn.active_seat is None
            match_ends = [m for m in ws.sent if m.get("type") == "match_end"]
            assert len(match_ends) == 1
            assert match_ends[0]["summary"].get("persisted") is False
            assert any("failed to persist finished match" in rec.message for rec in caplog.records)
        finally:
            store.close()

    asyncio.run(_run())


def test_store_calls_offloaded_off_event_loop_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = ArenaServerConfig(allow_open_registration=True)
    app = create_arena_app(data_dir=tmp_path / "thread_check", config=cfg)
    store: ArenaStore = app.state.store
    call_threads: dict[str, int] = {}

    orig_lb = store.list_leaderboard
    orig_reg = store.register_bot
    orig_matches = store.list_recent_matches

    def _wrap_lb(*a: Any, **kw: Any) -> Any:
        call_threads["list_leaderboard"] = threading.get_ident()
        return orig_lb(*a, **kw)

    def _wrap_reg(*a: Any, **kw: Any) -> Any:
        call_threads["register_bot"] = threading.get_ident()
        return orig_reg(*a, **kw)

    def _wrap_matches(*a: Any, **kw: Any) -> Any:
        call_threads["list_recent_matches"] = threading.get_ident()
        return orig_matches(*a, **kw)

    monkeypatch.setattr(store, "list_leaderboard", _wrap_lb)
    monkeypatch.setattr(store, "register_bot", _wrap_reg)
    monkeypatch.setattr(store, "list_recent_matches", _wrap_matches)

    loop_thread_id: list[int] = []

    @app.get("/_test_loop_tid")
    async def _get_tid() -> dict[str, int]:
        tid = threading.get_ident()
        loop_thread_id.append(tid)
        return {"tid": tid}

    with TestClient(app) as client:
        assert client.get("/_test_loop_tid").status_code == 200
        assert client.get("/api/leaderboard").status_code == 200
        assert client.post("/api/bots/register", json={"name": "OffLoopBot"}).status_code == 200
        assert client.get("/api/matches").status_code == 200

    assert loop_thread_id
    ev_tid = loop_thread_id[0]
    for name in ("list_leaderboard", "register_bot", "list_recent_matches"):
        assert name in call_threads
        assert call_threads[name] != ev_tid, f"{name} ran synchronously on the event-loop thread!"


def test_ws_rejects_query_token_accepts_subprotocol_and_enforces_max_size(tmp_path: Path) -> None:
    cfg = ArenaServerConfig(
        admin_token="adm-secret",
        ws_max_size=1024,
        anchor_fill_after_sec=60.0,
    )
    app = create_arena_app(data_dir=tmp_path / "ws_sec_data", config=cfg)

    with TestClient(app) as client:
        reg = client.post(
            "/api/bots/register",
            headers={"X-Admin-Token": "adm-secret"},
            json={"name": "WsSecBot", "protocolHint": "json"},
        )
        assert reg.status_code == 200
        api_key = reg.json()["apiKey"]

        # 1. Query-string ?token=... MUST be rejected with 4401 even with valid API key
        with pytest.raises(WebSocketDisconnect) as exc_q:
            with client.websocket_connect(f"/ws/play?wire=json&auto_queue=false&token={api_key}"):
                pass
        assert exc_q.value.code == 4401

        # Also rejected even if Authorization header is also supplied (prevent accidental URL leak)
        with pytest.raises(WebSocketDisconnect) as exc_both:
            with client.websocket_connect(
                f"/ws/play?wire=json&auto_queue=false&token={api_key}",
                headers={"Authorization": f"Bearer {api_key}"},
            ):
                pass
        assert exc_both.value.code == 4401

        # 2. Sec-WebSocket-Protocol bearer auth works and negotiates non-secret sibling subprotocol
        with client.websocket_connect(
            "/ws/play?wire=json&auto_queue=false",
            subprotocols=["bakkai.v1", f"bakkai.bearer.{api_key}"],
        ) as ws_sub:
            assert ws_sub.accepted_subprotocol == "bakkai.v1"
            welcome = ws_sub.receive_json()
            assert welcome["type"] == "welcome"

        # 3. Inbound frame exceeding ws_max_size (1024 B) is closed with 1009
        with client.websocket_connect(
            "/ws/play?wire=json&auto_queue=false",
            headers={"Authorization": f"Bearer {api_key}"},
        ) as ws_big:
            assert ws_big.receive_json()["type"] == "welcome"
            ws_big.send_text("x" * 2048)
            with pytest.raises(WebSocketDisconnect) as exc_big:
                ws_big.receive_json()
            assert exc_big.value.code == 1009

        # 4. Oversized frame on /ws/spectate is also rejected with 1009
        with client.websocket_connect("/ws/spectate") as ws_spec:
            assert ws_spec.receive_json()["type"] == "initial_rooms"
            ws_spec.send_bytes(b"a" * 2048)
            with pytest.raises(WebSocketDisconnect) as exc_spec_big:
                ws_spec.receive_text()
            assert exc_spec_big.value.code == 1009


def test_event_and_mjai_cursors_advance_only_after_send_and_dead_field_removed(tmp_path: Path) -> None:
    assert "mjai_cursor" not in RemoteBotConnection.__dataclass_fields__

    async def _run() -> None:
        store = ArenaStore(tmp_path / "cursor_data")
        try:
            coord = ArenaCoordinator(store, ArenaServerConfig(mode="yonma", round_mode="single"))
            p_json, _ = store.register_bot("CursorJsonBot", protocol_hint="json")
            p_mjai, _ = store.register_bot("CursorMjaiBot", protocol_hint="mjai")
            anchors = [
                store.get_bot("anchor-fast-shanten"),
                store.get_bot("anchor-shanten-dama"),
                store.get_bot("anchor-tsumogiri"),
            ]
            assert all(a is not None for a in anchors)

            class _FailingWs:
                async def send_text(self, _payload: str) -> None:
                    raise RuntimeError("broken pipe during send")

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    pass

            # JSON send failure must NOT advance room.event_cursors[0]
            g_json = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="000000000000002a", match_id="m-cur-j")
            room_j = ActiveRoomState(
                match_id="m-cur-j",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="000000000000002a",
                started_at_ms=0,
                game=g_json,
                seat_profiles=[p_json, *anchors],
                bank_remaining_ms=[5000] * 4,
                timeouts=[0] * 4,
            )
            conn_j = RemoteBotConnection(
                profile=p_json,
                wire_mode="json",
                ws=_FailingWs(),
                active_match_id="m-cur-j",
                active_seat=0,
            )
            from bakkai_arena.server.matchmaker import _BotDisconnectedError

            coord.connections[p_json.bot_id] = conn_j
            with pytest.raises(_BotDisconnectedError, match="broken pipe"):
                await coord._exchange_json(room_j, conn_j, 0, g_json.revision, deadline_ms=5000, budget_ms=1000)
            assert room_j.event_cursors[0] == 0
            assert conn_j.closed is True
            assert p_json.bot_id not in coord.connections

            # MJAI send failure must NOT advance room.mjai_cursors[0]
            g_mjai = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="000000000000002a", match_id="m-cur-m")
            room_m = ActiveRoomState(
                match_id="m-cur-m",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="000000000000002a",
                started_at_ms=0,
                game=g_mjai,
                seat_profiles=[p_mjai, *anchors],
                bank_remaining_ms=[5000] * 4,
                timeouts=[0] * 4,
            )
            conn_m = RemoteBotConnection(
                profile=p_mjai,
                wire_mode="mjai",
                ws=_FailingWs(),
                active_match_id="m-cur-m",
                active_seat=0,
            )
            coord.connections[p_mjai.bot_id] = conn_m
            with pytest.raises(_BotDisconnectedError, match="broken pipe"):
                await coord._exchange_mjai(room_m, conn_m, 0, g_mjai.revision, deadline_ms=5000, budget_ms=1000)
            assert room_m.mjai_cursors[0] == 0
            assert conn_m.closed is True
            assert p_mjai.bot_id not in coord.connections

            # Reconnect via attach_connection resets BOTH event_cursors and mjai_cursors to 0
            room_j.event_cursors[0] = 17
            room_j.mjai_cursors[0] = 23
            coord.active_rooms["m-cur-j"] = room_j
            conn_j_new = RemoteBotConnection(profile=p_json, wire_mode="json", ws=_FailingWs(), auto_queue=False)
            await coord.attach_connection(conn_j_new)
            assert conn_j_new.active_match_id == "m-cur-j"
            assert room_j.event_cursors[0] == 0
            assert room_j.mjai_cursors[0] == 0
        finally:
            store.close()

    asyncio.run(_run())


def test_cancelled_error_not_swallowed_when_room_task_cancelled(tmp_path: Path) -> None:
    async def _run() -> None:
        store = ArenaStore(tmp_path / "cancel_data")
        try:
            coord = ArenaCoordinator(
                store,
                ArenaServerConfig(mode="yonma", round_mode="single", base_turn_ms=10_000, bank_ms=10_000),
            )
            assert coord._shutdown is False
            prof, _ = store.register_bot("CancelTestBot", protocol_hint="json")
            anchors = [
                store.get_bot("anchor-fast-shanten"),
                store.get_bot("anchor-shanten-dama"),
                store.get_bot("anchor-tsumogiri"),
            ]
            assert all(a is not None for a in anchors)

            prompted = asyncio.Event()

            class _SilentWs:
                async def send_text(self, payload: str) -> None:
                    if json.loads(payload).get("type") == "decision_request":
                        prompted.set()

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    pass

            conn = RemoteBotConnection(profile=prof, wire_mode="json", ws=_SilentWs(), auto_queue=False)
            await coord.attach_connection(conn)

            game = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="000000000000002a", match_id="m-cancel")
            room = ActiveRoomState(
                match_id="m-cancel",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="000000000000002a",
                started_at_ms=0,
                game=game,
                seat_profiles=[prof, *anchors],
                bank_remaining_ms=[10_000] * 4,
                timeouts=[0] * 4,
            )
            conn.active_match_id = "m-cancel"
            conn.active_seat = 0

            task = asyncio.create_task(coord._prompt_and_commit_seat(room, game.revision, 0))
            await asyncio.wait_for(prompted.wait(), timeout=2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=1.0)
            # Must NOT have recorded a timeout or applied fallback action on cancellation
            assert room.timeouts[0] == 0
            assert game.revision == 0
        finally:
            store.close()

    asyncio.run(_run())


def test_default_registration_closed_and_open_registration_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # 1. Default config (no admin_token, no require_account, allow_open_registration=False) -> 403
    app_closed = create_arena_app(data_dir=tmp_path / "reg_closed")
    with TestClient(app_closed) as client:
        st = client.get("/api/status").json()
        assert st["registrationProtected"] is True
        assert st["openRegistration"] is False
        resp = client.post("/api/bots/register", json={"name": "UnauthBot"})
        assert resp.status_code == 403

    # 2. Explicit allow_open_registration=True -> 200 and emits startup SECURITY WARNING
    caplog.clear()
    app_open = create_arena_app(
        data_dir=tmp_path / "reg_open",
        config=ArenaServerConfig(allow_open_registration=True),
    )
    with caplog.at_level(logging.WARNING):
        with TestClient(app_open) as client:
            st = client.get("/api/status").json()
            assert st["registrationProtected"] is False
            assert st["openRegistration"] is True
            resp = client.post("/api/bots/register", json={"name": "ExplicitOpenBot"})
            assert resp.status_code == 200
    assert any("SECURITY WARNING" in rec.message for rec in caplog.records)


def test_replay_retention_age_and_total_size_limits(tmp_path: Path) -> None:
    day_ms = 86_400_000
    now_ms = int(time.time() * 1000)

    # 1. Age-based pruning removes expired .bkr files & empty day dirs while keeping DB match rows
    store_age = ArenaStore(tmp_path / "ret_age", replay_retention_days=7)
    try:
        bots = [store_age.register_bot(f"AgeBot-{i}")[0].bot_id for i in range(4)]
        old_ms = now_ms - 10 * day_ms
        fresh_ms = now_ms - 1 * day_ms

        store_age.record_finished_match(
            match_id="m-old-1",
            mode="yonma",
            round_mode="single",
            rule_preset="tenhou",
            seed_hex="0000000000000001",
            started_at_ms=old_ms - 1000,
            ended_at_ms=old_ms,
            total_steps=20,
            seat_bot_ids=bots,
            scores=[40_000, 25_000, 20_000, 15_000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[50_000, 5_000, -15_000, -40_000],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=b"BKR1-OLD-PAYLOAD",
        )
        # Recording a fresh match triggers retention pruning of the 10-day-old replay
        store_age.record_finished_match(
            match_id="m-fresh-1",
            mode="yonma",
            round_mode="single",
            rule_preset="tenhou",
            seed_hex="0000000000000002",
            started_at_ms=fresh_ms - 1000,
            ended_at_ms=fresh_ms,
            total_steps=20,
            seat_bot_ids=bots,
            scores=[40_000, 25_000, 20_000, 15_000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[50_000, 5_000, -15_000, -40_000],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=b"BKR1-FRESH-PAYLOAD",
        )

        assert store_age.get_match_bkr_bytes("m-old-1") is None
        assert store_age.get_match_bkr_bytes("m-fresh-1") == b"BKR1-FRESH-PAYLOAD"
        # Match history metadata is preserved in SQLite
        ids = [m["matchId"] for m in store_age.list_recent_matches(limit=10)]
        assert ids == ["m-fresh-1", "m-old-1"]
        # Old empty day directory was removed
        old_day = time.strftime("%Y-%m-%d", time.gmtime(old_ms / 1000.0))
        assert not (store_age.replays_dir / old_day).exists()
    finally:
        store_age.close()

    # 2. Total-size cap deletes oldest replays first until disk usage fits cap
    store_sz = ArenaStore(tmp_path / "ret_size", replay_max_total_bytes=250)
    try:
        bots = [store_sz.register_bot(f"SzBot-{i}")[0].bot_id for i in range(4)]
        for idx in range(4):
            ts = now_ms - (10 - idx) * 1000
            store_sz.record_finished_match(
                match_id=f"m-sz-{idx}",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex=f"{idx + 1:016x}",
                started_at_ms=ts - 100,
                ended_at_ms=ts,
                total_steps=10,
                seat_bot_ids=bots,
                scores=[40_000, 25_000, 20_000, 15_000],
                ranks_1based=[1, 2, 3, 4],
                payoffs_pt=[50_000, 5_000, -15_000, -40_000],
                seat_timeouts=[0, 0, 0, 0],
                bkr_bytes=(f"BKR1-{idx}-".encode() + b"x" * 93),  # 100 bytes each
            )
        # 4 * 100 B = 400 B > 250 B -> oldest 2 deleted, newest 2 (200 B <= 250 B) kept
        assert store_sz.get_match_bkr_bytes("m-sz-0") is None
        assert store_sz.get_match_bkr_bytes("m-sz-1") is None
        assert store_sz.get_match_bkr_bytes("m-sz-2") is not None
        assert store_sz.get_match_bkr_bytes("m-sz-3") is not None
    finally:
        store_sz.close()


def test_cli_flags_and_repo_engineering_files(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_key in (
        "ARENA_WS_MAX_SIZE",
        "ARENA_ALLOW_OPEN_REGISTRATION",
        "ARENA_REPLAY_RETENTION_DAYS",
        "ARENA_REPLAY_MAX_MB",
    ):
        monkeypatch.delenv(env_key, raising=False)

    cfg_default = config_from_args(build_parser().parse_args([]))
    assert cfg_default.ws_max_size == 256 * 1024
    assert cfg_default.allow_open_registration is False
    assert cfg_default.replay_retention_days == 30
    assert cfg_default.replay_max_total_bytes == 2048 * 1024 * 1024

    cfg_custom = config_from_args(
        build_parser().parse_args(
            [
                "--ws-max-size",
                "65536",
                "--allow-open-registration",
                "--replay-retention-days",
                "0",
                "--replay-max-mb",
                "512",
            ]
        )
    )
    assert cfg_custom.ws_max_size == 65536
    assert cfg_custom.allow_open_registration is True
    assert cfg_custom.replay_retention_days is None
    assert cfg_custom.replay_max_total_bytes == 512 * 1024 * 1024

    root = Path(__file__).resolve().parent.parent
    assert (root / "tests" / "conftest.py").is_file()
    assert (root / "rust-toolchain.toml").is_file()
    assert 'channel = "1.92.0"' in (root / "rust-toolchain.toml").read_text(encoding="utf-8")
    assert (root / ".github" / "workflows" / "ci.yml").is_file()
    assert (root / "CONTRIBUTING.md").is_file()
    assert (root / "SECURITY.md").is_file()

    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    assert "RUST_TOOLCHAIN=1.92.0" in dockerfile
    assert "--default-toolchain stable" not in dockerfile
    assert "orjson" not in dockerfile


def test_h1_cross_mode_ws_handshake_no_rating_write_and_enqueue_rejected(tmp_path: Path) -> None:
    app = create_arena_app(
        data_dir=tmp_path / "h1_mode_guard",
        config=ArenaServerConfig(
            mode="yonma",
            allow_open_registration=True,
            anchor_fill_after_sec=60.0,
        ),
    )
    store: ArenaStore = app.state.store
    coord: ArenaCoordinator = app.state.coordinator

    with TestClient(app) as client:
        reg = client.post(
            "/api/bots/register",
            json={"name": "SanmaOnlyBot", "protocolHint": "json", "modeHint": "sanma"},
        )
        assert reg.status_code == 200
        bot_id = reg.json()["bot"]["botId"]
        api_key = reg.json()["apiKey"]
        before_seen = store.get_bot(bot_id, mode="sanma").last_seen_ms

        # 1. Cross-mode WS handshake returns 4403 and must NOT insert a yonma bot_ratings row or bump last_seen_ms
        time.sleep(0.01)
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect(
                "/ws/play?wire=json&mode=yonma&auto_queue=false",
                headers={"Authorization": f"Bearer {api_key}"},
            ):
                pass
        assert exc_info.value.code == 4403
        with store._lock:
            yonma_row = store._conn.execute(
                "SELECT 1 FROM bot_ratings WHERE bot_id = ? AND mode = 'yonma'",
                (bot_id,),
            ).fetchone()
        assert yonma_row is None
        assert store.get_bot(bot_id, mode="sanma").last_seen_ms == before_seen

        # 2. Connecting in sanma mode and sending cross-mode enqueue is rejected without mutating mode or auto_queue
        with client.websocket_connect(
            "/ws/play?wire=json&mode=sanma&auto_queue=false",
            headers={"Authorization": f"Bearer {api_key}"},
        ) as ws:
            welcome = ws.receive_json()
            assert welcome["type"] == "welcome" and welcome["mode"] == "sanma"
            ws.send_json({"type": "enqueue", "mode": "yonma"})
            reply = ws.receive_json()
            assert reply["type"] == "enqueued"
            assert reply["queued"] is False
            assert reply["mode"] == "sanma"
            assert "sanma mode only" in reply.get("error", "")
            conn = coord.connections[bot_id]
            assert conn.mode == "sanma"
            assert conn.auto_queue is False
            assert not coord.is_queued(bot_id, "yonma")
            assert not coord.is_queued(bot_id, "sanma")
            assert coord.enqueue_bot(bot_id, mode="yonma") is False

        # 3. Direct spawn_room rejects single-mode bot in mismatched arena mode
        sanma_prof = store.get_bot(bot_id, mode="sanma")
        anchors = [
            store.get_bot("anchor-fast-shanten"),
            store.get_bot("anchor-shanten-dama"),
            store.get_bot("anchor-tsumogiri"),
        ]
        with pytest.raises(ValueError, match="sanma mode only"):
            asyncio.run(coord.spawn_room([sanma_prof, *anchors], mode="yonma"))


def test_m1_admin_token_lockout_blocks_valid_token_before_compare(tmp_path: Path) -> None:
    app = create_arena_app(
        data_dir=tmp_path / "m1_admin_rl",
        config=ArenaServerConfig(admin_token="top-secret-token"),
    )
    with TestClient(app) as client:
        for _ in range(15):
            resp = client.post(
                "/api/admin/mlai/sync",
                headers={"X-Admin-Token": "wrong-guess"},
                json={"mode": "yonma", "bots": []},
            )
            assert resp.status_code == 403
        # Once locked out, even the real admin token must receive 429
        locked_valid = client.post(
            "/api/admin/mlai/sync",
            headers={"X-Admin-Token": "top-secret-token"},
            json={"mode": "yonma", "bots": []},
        )
        assert locked_valid.status_code == 429


def test_m2_spectator_summary_masks_response_window_and_freezes_mid_kyoku_clocks(tmp_path: Path) -> None:
    store = ArenaStore(tmp_path / "m2_spec_mask")
    try:
        anchors = [
            store.get_bot("anchor-fast-shanten"),
            store.get_bot("anchor-shanten-dama"),
            store.get_bot("anchor-tsumogiri"),
            store.get_bot("anchor-tsumogiri"),
        ]
        ready = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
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
        wall.append(96)
        used = set(wall)
        wall.extend(t for t in range(136) if t not in used)

        game = ba.ArenaGame(mode="yonma", round_mode="single", wall=wall, match_id="m-spec-mask")
        room = ActiveRoomState(
            match_id="m-spec-mask",
            mode="yonma",
            round_mode="single",
            rule_preset="tenhou",
            seed_hex="0000000000000042",
            started_at_ms=1000,
            game=game,
            seat_profiles=anchors,
            bank_remaining_ms=[15_000, 15_000, 15_000, 15_000],
            timeouts=[0, 0, 0, 0],
        )
        s_before = room.spectator_summary()
        assert s_before["snapshot"]["responseWindow"] is False
        assert s_before["snapshot"]["activeSeats"] == []
        assert [s["bankMs"] for s in s_before["seats"]] == [15_000] * 4

        # Mutate mid-kyoku bank/timeouts and enter WaitResponse
        room.bank_remaining_ms[1] = 4_321
        room.timeouts[1] = 2
        c_disc = next(c for c in game.candidates(0) if c["kind"] == "Discard" and c["tileId"] == 72)
        assert game.submit(0, 0, c_disc["id"])["accepted"] is True
        assert game.snapshot()["responseWindow"] is True

        s_during = room.spectator_summary()
        assert s_during["snapshot"]["responseWindow"] is False
        assert s_during["snapshot"]["activeSeats"] == []
        assert [s["bankMs"] for s in s_during["seats"]] == [15_000] * 4
        assert [s["timeouts"] for s in s_during["seats"]] == [0] * 4

        # Fresh room queried for the very first time during WaitResponse also strips pause/seat tells
        room_cold = ActiveRoomState(
            match_id="m-spec-cold",
            mode="yonma",
            round_mode="single",
            rule_preset="tenhou",
            seed_hex="0000000000000042",
            started_at_ms=1000,
            game=game,
            seat_profiles=anchors,
            bank_remaining_ms=[15_000, 4_321, 15_000, 15_000],
            timeouts=[0, 2, 0, 0],
        )
        s_cold = room_cold.spectator_summary()
        assert s_cold["snapshot"]["responseWindow"] is False
        assert s_cold["snapshot"]["activeSeats"] == []
    finally:
        store.close()


def test_m4_forwarded_headers_require_trusted_proxy_and_use_rightmost() -> None:
    from starlette.requests import Request
    from bakkai_arena.server.app import _client_ip, _is_https_request, _resolve_public_base_url
    from bakkai_arena.server.oauth import OAuthConfig

    def _make_req(peer: str, headers: dict[str, str], scheme: str = "http") -> Request:
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/api/status",
            "query_string": b"",
            "scheme": scheme,
            "client": (peer, 12345),
            "server": ("internal.local", 8765),
            "headers": [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()],
        }
        return Request(scope)

    cfg = ArenaServerConfig(trusted_proxies=("127.0.0.1", "172.18.0.0/16"), oauth=OAuthConfig())

    untrusted = _make_req(
        "203.0.113.9",
        {
            "host": "arena.example.com",
            "x-forwarded-for": "198.51.100.7",
            "x-forwarded-proto": "https",
            "x-forwarded-host": "evil.example.com",
        },
    )
    assert _client_ip(untrusted, cfg) == "203.0.113.9"
    assert _is_https_request(untrusted, cfg) is False
    assert _resolve_public_base_url(untrusted, cfg) == "http://arena.example.com"

    trusted = _make_req(
        "172.18.0.5",
        {
            "host": "internal.local:8765",
            "x-forwarded-for": "10.0.0.1, 198.51.100.42",
            "x-forwarded-proto": "http, https",
            "x-forwarded-host": "spoof.example, real.example.com",
        },
    )
    assert _client_ip(trusted, cfg) == "198.51.100.42"
    assert _is_https_request(trusted, cfg) is True
    assert _resolve_public_base_url(trusted, cfg) == "https://real.example.com"

    bad_xfh = _make_req(
        "127.0.0.1",
        {
            "host": "safe.example.com",
            "x-forwarded-host": "evil.com@attacker.example/path",
        },
    )
    assert _resolve_public_base_url(bad_xfh, cfg) == "http://safe.example.com"


def test_m6_duplicate_bot_id_aggregates_openskill_deltas(tmp_path: Path) -> None:
    import math
    from bakkai_arena.server.openskill import OpenSkillRating, rate_ffa

    store = ArenaStore(tmp_path / "m6_dup_bot")
    try:
        b_dup, _ = store.register_bot("DupBot")
        b_o1, _ = store.register_bot("OppBot1")
        b_o2, _ = store.register_bot("OppBot2")
        pre = [OpenSkillRating(mu=b_dup.mu, sigma=b_dup.sigma) for _ in range(4)]
        post = rate_ffa(pre, [1, 2, 3, 4])
        expected_mu = pre[0].mu + (post[0].mu - pre[0].mu) + (post[3].mu - pre[0].mu)
        pre_var = pre[0].sigma ** 2
        expected_var = pre_var + (post[0].sigma ** 2 - pre_var) + (post[3].sigma ** 2 - pre_var)
        expected_sigma = min(pre[0].sigma, math.sqrt(expected_var))

        store.record_finished_match(
            match_id="m-dup-1",
            mode="yonma",
            round_mode="single",
            rule_preset="tenhou",
            seed_hex="0000000000000001",
            started_at_ms=1000,
            ended_at_ms=2000,
            total_steps=20,
            seat_bot_ids=[b_dup.bot_id, b_o1.bot_id, b_o2.bot_id, b_dup.bot_id],
            scores=[45_000, 28_000, 17_000, 10_000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[55_000, 8_000, -23_000, -40_000],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=b"",
        )
        after = store.get_bot(b_dup.bot_id, mode="yonma")
        assert after is not None
        assert after.games_played == 2
        assert after.mu == pytest.approx(expected_mu, rel=1e-9, abs=1e-9)
        assert after.sigma == pytest.approx(expected_sigma, rel=1e-9, abs=1e-9)
        assert after.mu != pytest.approx(post[3].mu, abs=1e-3)
    finally:
        store.close()


def test_m8_illegal_mjai_reach_not_echoed_and_non_dict_reply_not_disconnect(tmp_path: Path) -> None:
    async def _run() -> None:
        store = ArenaStore(tmp_path / "m8_mjai")
        try:
            coord = ArenaCoordinator(store, ArenaServerConfig(mode="yonma", round_mode="single"))
            p_bot, _ = store.register_bot("BadMjaiBot", protocol_hint="mjai")
            anchors = [
                store.get_bot("anchor-fast-shanten"),
                store.get_bot("anchor-shanten-dama"),
                store.get_bot("anchor-tsumogiri"),
            ]
            # Fixed non-tenpai opening hand so RiichiDiscard is NOT legal on turn 0
            noten = [0, 8, 16, 24, 32, 36, 44, 52, 60, 72, 80, 108, 112]
            used = set(noten) | {116}
            rest = [t for t in range(136) if t not in used]
            hands = [noten, rest[0:13], rest[13:26], rest[26:39]]
            wall: list[int] = []
            for start, end in ((0, 4), (4, 8), (8, 12), (12, 13)):
                for h in hands:
                    wall.extend(h[start:end])
            wall.append(116)
            used2 = set(wall)
            wall.extend(t for t in range(136) if t not in used2)

            game = ba.ArenaGame(mode="yonma", round_mode="single", wall=wall, match_id="m-bad-reach")
            assert not any(c["kind"] == "RiichiDiscard" for c in game.candidates(0))

            class _IllegalReachWs:
                def __init__(self, reply_text: str) -> None:
                    self.sent: list[dict[str, Any]] = []
                    self.reply_text = reply_text
                    self.conn: RemoteBotConnection | None = None

                async def send_text(self, payload: str) -> None:
                    self.sent.append(json.loads(payload))
                    assert self.conn is not None
                    if len(self.sent) == 1:
                        self.conn.deliver_reply(self.reply_text)

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    pass

            ws1 = _IllegalReachWs('{"type":"reach","actor":0}')
            conn1 = RemoteBotConnection(profile=p_bot, wire_mode="mjai", ws=ws1, active_match_id="m-bad-reach", active_seat=0)
            ws1.conn = conn1
            coord.connections[p_bot.bot_id] = conn1
            room1 = ActiveRoomState(
                match_id="m-bad-reach",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="01",
                started_at_ms=0,
                game=game,
                seat_profiles=[p_bot, *anchors],
                bank_remaining_ms=[5000] * 4,
                timeouts=[0] * 4,
            )
            await coord._prompt_and_commit_seat(room1, 0, 0)
            # Server must NOT echo a synthetic reach batch or set mjai_skip_own_reach
            assert len(ws1.sent) == 1
            assert room1.mjai_skip_own_reach[0] is False

            # Non-dict JSON reply ("[]") must raise ValueError handled as non-transport error (no AttributeError auto-win)
            seen_auto_win: list[bool] = []
            orig_fb = coord._apply_disconnect_fallback

            def _spy_fb(room: ActiveRoomState, rev: int, seat: int, *, allow_auto_win: bool = True) -> None:
                seen_auto_win.append(allow_auto_win)
                orig_fb(room, rev, seat, allow_auto_win=allow_auto_win)

            coord._apply_disconnect_fallback = _spy_fb  # type: ignore[method-assign]
            game2 = ba.ArenaGame(mode="yonma", round_mode="single", wall=wall, match_id="m-nondict")
            ws2 = _IllegalReachWs("[]")
            conn2 = RemoteBotConnection(profile=p_bot, wire_mode="mjai", ws=ws2, active_match_id="m-nondict", active_seat=0)
            ws2.conn = conn2
            coord.connections[p_bot.bot_id] = conn2
            room2 = ActiveRoomState(
                match_id="m-nondict",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="01",
                started_at_ms=0,
                game=game2,
                seat_profiles=[p_bot, *anchors],
                bank_remaining_ms=[5000] * 4,
                timeouts=[0] * 4,
            )
            await coord._prompt_and_commit_seat(room2, 0, 0)
            assert seen_auto_win == [False]
            assert room2.timeouts[0] == 1
        finally:
            store.close()

    asyncio.run(_run())


def test_l1_invalid_season_periods_return_400(tmp_path: Path) -> None:
    app = create_arena_app(data_dir=tmp_path / "l1_periods")
    with TestClient(app) as client:
        for bad in ("s0000", "s1969", "s9999", "s²⁰²⁴"):
            r1 = client.get("/api/rankings/metrics", params={"mode": "yonma", "period": bad})
            assert r1.status_code == 400, f"expected 400 for period={bad!r}, got {r1.status_code}"
            r2 = client.get("/api/rankings/metrics/avgRank", params={"mode": "yonma", "period": bad})
            assert r2.status_code == 400, f"expected 400 for single metric period={bad!r}, got {r2.status_code}"


def test_l2_require_account_coexists_with_admin_token_and_closed_auth_register(tmp_path: Path) -> None:
    # 1. Closed mode disables POST /api/auth/register (403)
    app_closed = create_arena_app(
        data_dir=tmp_path / "l2_closed",
        config=ArenaServerConfig(admin_token="adm-only", require_account=False, allow_open_registration=False),
    )
    with TestClient(app_closed) as client:
        r_auth = client.post("/api/auth/register", json={"username": "BlockedUser", "password": "strong-password-1"})
        assert r_auth.status_code == 403

    # 2. require_account=True + admin_token set lets normal signed-in users register bots without X-Admin-Token
    app_acct = create_arena_app(
        data_dir=tmp_path / "l2_acct_admin",
        config=ArenaServerConfig(admin_token="adm-secret", require_account=True),
    )
    with TestClient(app_acct) as client:
        assert client.post("/api/bots/register", json={"name": "AnonNope"}).status_code == 401
        r_user = client.post("/api/auth/register", json={"username": "RegularDev", "password": "strong-password-1"})
        assert r_user.status_code == 200
        hdr = {"Authorization": f"Bearer {r_user.json()['sessionToken']}"}

        # Signed-in user succeeds without knowing X-Admin-Token
        ok_bot = client.post("/api/bots/register", headers=hdr, json={"name": "UserOwnBot"})
        assert ok_bot.status_code == 200

        # Supplying an invalid X-Admin-Token is still rejected with 403
        bad_hdr = {**hdr, "X-Admin-Token": "wrong"}
        assert client.post("/api/bots/register", headers=bad_hdr, json={"name": "BadAdminHdrBot"}).status_code == 403

        # Validation error (description > 100 chars) returns 400, not 409
        bad_desc = client.post(
            "/api/bots/register",
            headers=hdr,
            json={"name": "LongDescSanma", "modeHint": "sanma", "description": "x" * 101},
        )
        assert bad_desc.status_code == 400


def test_disabled_bot_and_anchors_excluded_from_matchmaking_and_spawn(tmp_path: Path) -> None:
    from bakkai_arena.server.store import BUILTIN_ANCHORS

    async def _run() -> None:
        store = ArenaStore(tmp_path / "disabled_mm")
        coord = ArenaCoordinator(
            store,
            ArenaServerConfig(mode="yonma", round_mode="single", anchor_fill_after_sec=0.0),
        )
        try:
            class _DummyWs:
                async def send_text(self, _t: str) -> None:
                    pass

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    pass

            active_bot, _ = store.register_bot("ActiveBot", protocol_hint="json", mode_hint="yonma")
            await coord.attach_connection(
                RemoteBotConnection(profile=active_bot, wire_mode="json", ws=_DummyWs(), auto_queue=True)
            )
            for anchor_id, *_ in BUILTIN_ANCHORS:
                store.update_bot_profile(anchor_id, is_disabled=True, is_admin=True)

            await coord._try_form_matches("yonma")
            assert coord.active_rooms == {}
            assert active_bot.bot_id in coord.ladder_queues["yonma"]

            disabled_anchor = store.get_bot(BUILTIN_ANCHORS[0][0], mode="yonma")
            assert disabled_anchor is not None and disabled_anchor.is_disabled is True
            assert (
                await coord.spawn_room(
                    [active_bot, disabled_anchor, disabled_anchor, disabled_anchor],
                    mode="yonma",
                    require_queued=True,
                )
                is None
            )
            with pytest.raises(ValueError, match="disabled"):
                await coord.spawn_room(
                    [active_bot, disabled_anchor, disabled_anchor, disabled_anchor],
                    mode="yonma",
                    require_queued=False,
                )

            # Re-enable one anchor; disable a queued bot in the store (leaving cached conn profile stale)
            enabled_anchor = store.update_bot_profile(BUILTIN_ANCHORS[0][0], is_disabled=False, is_admin=True)
            coord.leave_queue(active_bot.bot_id)
            disabled_bot, _ = store.register_bot("DisabledBot", protocol_hint="json", mode_hint="yonma")
            await coord.attach_connection(
                RemoteBotConnection(profile=disabled_bot, wire_mode="json", ws=_DummyWs(), auto_queue=True)
            )
            store.update_bot_profile(disabled_bot.bot_id, is_disabled=True, is_admin=True)

            await coord._try_form_matches("yonma")
            assert disabled_bot.bot_id not in coord.ladder_queues["yonma"]
            assert coord.active_rooms == {}
            assert (
                await coord.spawn_room(
                    [disabled_bot, enabled_anchor, enabled_anchor, enabled_anchor],
                    mode="yonma",
                    require_queued=True,
                )
                is None
            )
            with pytest.raises(ValueError, match="disabled"):
                await coord.spawn_room(
                    [disabled_bot, enabled_anchor, enabled_anchor, enabled_anchor],
                    mode="yonma",
                    require_queued=False,
                )
        finally:
            await coord.stop()
            store.close()

    asyncio.run(_run())


def test_touch_bot_mode_does_not_mutate_disabled_bot(tmp_path: Path) -> None:
    store = ArenaStore(tmp_path / "touch_disabled")
    try:
        bot, _ = store.register_bot("DisabledTouchBot", protocol_hint="json", mode_hint="yonma")
        store.update_bot_profile(bot.bot_id, is_disabled=True, is_admin=True)
        with store._lock, store._conn:
            store._conn.execute("UPDATE bots SET last_seen_ms = ? WHERE bot_id = ?", (12345, bot.bot_id))
            sanma_before = store._conn.execute(
                "SELECT 1 FROM bot_ratings WHERE bot_id = ? AND mode = 'sanma'",
                (bot.bot_id,),
            ).fetchone()
        assert sanma_before is None
        write_gen_before = store._write_gen

        prof = store.touch_bot_mode(bot.bot_id, "sanma")
        assert prof is not None
        assert prof.is_disabled is True
        assert store._write_gen == write_gen_before
        with store._lock:
            row = store._conn.execute(
                "SELECT last_seen_ms FROM bots WHERE bot_id = ?",
                (bot.bot_id,),
            ).fetchone()
            sanma_after = store._conn.execute(
                "SELECT 1 FROM bot_ratings WHERE bot_id = ? AND mode = 'sanma'",
                (bot.bot_id,),
            ).fetchone()
        assert row is not None and int(row["last_seen_ms"]) == 12345
        assert sanma_after is None
    finally:
        store.close()


def test_upsert_oauth_user_allow_create_false_blocks_only_new_users(tmp_path: Path) -> None:
    from bakkai_arena.server.oauth import OAuthProfile

    store = ArenaStore(tmp_path / "oauth_gate")
    try:
        profile = OAuthProfile(
            provider="github",
            provider_user_id="gh-user-42",
            username="octocat42",
            display_name="Octo Cat",
        )
        with pytest.raises(PermissionError, match="account registration is disabled"):
            store.upsert_oauth_user(profile, allow_create=False)

        existing_user, _ = store.register_user("ExistingOAuth", "strong-password-1")
        linked_user, link_tok, created_link = store.upsert_oauth_user(
            profile,
            link_user_id=existing_user.user_id,
            allow_create=False,
        )
        assert linked_user.user_id == existing_user.user_id
        assert created_link is False
        assert link_tok

        signed_in_user, login_tok, created_login = store.upsert_oauth_user(
            profile,
            allow_create=False,
        )
        assert signed_in_user.user_id == existing_user.user_id
        assert created_login is False
        assert login_tok
    finally:
        store.close()


def test_read_gzip_limited_rejects_negative_max_bytes(tmp_path: Path) -> None:
    import gzip

    from bakkai_arena.bkr import _read_gzip_limited

    gz_path = tmp_path / "sample.gz"
    with gzip.open(gz_path, "wb") as fh:
        fh.write(b"hello")
    with pytest.raises(ValueError, match="non-negative"):
        _read_gzip_limited(gz_path, max_bytes=-1)


def test_split_admin_ban_vs_owner_self_pause_and_schema_migration(tmp_path: Path) -> None:
    # 1. Verify idempotent ALTER TABLE migration adds is_paused on legacy DBs lacking the column
    legacy_dir = tmp_path / "legacy_db"
    s0 = ArenaStore(legacy_dir)
    s0.close()
    raw_conn = sqlite3.connect(str(legacy_dir / "arena.db"))
    try:
        cols_before = {str(r[1]) for r in raw_conn.execute("PRAGMA table_info(bots)").fetchall()}
        assert "is_paused" in cols_before
        raw_conn.execute("ALTER TABLE bots DROP COLUMN is_paused")
        raw_conn.commit()
    finally:
        raw_conn.close()
    s1 = ArenaStore(legacy_dir)
    try:
        with s1._lock:
            cols_after = {str(r["name"]) for r in s1._conn.execute("PRAGMA table_info(bots)").fetchall()}
        assert "is_paused" in cols_after
    finally:
        s1.close()

    # 2. End-to-end API + WS semantics for admin ban (isDisabled) vs owner self-pause (isPaused)
    app = create_arena_app(
        data_dir=tmp_path / "split_ban_pause",
        config=ArenaServerConfig(
            admin_token="adm-root-secret",
            require_account=True,
            anchor_fill_after_sec=60.0,
        ),
    )
    coord: ArenaCoordinator = app.state.coordinator

    with TestClient(app) as client:
        reg_u = client.post(
            "/api/auth/register",
            json={"username": "PauseOwner", "password": "strong-password-1"},
        )
        assert reg_u.status_code == 200
        owner_hdr = {"Authorization": f"Bearer {reg_u.json()['sessionToken']}"}

        reg_b = client.post(
            "/api/bots/register",
            headers=owner_hdr,
            json={"name": "SplitStateBot", "protocolHint": "json", "modeHint": "yonma"},
        )
        assert reg_b.status_code == 200
        bot_id = reg_b.json()["bot"]["botId"]
        api_key = reg_b.json()["apiKey"]
        assert reg_b.json()["bot"]["isDisabled"] is False
        assert reg_b.json()["bot"]["isPaused"] is False

        # Non-admin owner CANNOT set or unset isDisabled (HTTP 403)
        for flag in (True, False):
            r_forbid = client.patch(
                f"/api/bots/{bot_id}",
                headers=owner_hdr,
                json={"isDisabled": flag},
            )
            assert r_forbid.status_code == 403

        # Connect bot and verify it enters queue
        with client.websocket_connect(
            "/ws/play?wire=json&mode=yonma&auto_queue=true",
            headers={"Authorization": f"Bearer {api_key}"},
        ) as ws:
            welcome = ws.receive_json()
            assert welcome["type"] == "welcome"
            assert welcome["queued"] is True
            assert coord.is_queued(bot_id, "yonma") is True

            # Owner pauses bot -> 200, dequeued immediately, WS stays OPEN, remains on leaderboard!
            r_pause = client.patch(
                f"/api/bots/{bot_id}",
                headers=owner_hdr,
                json={"isPaused": True},
            )
            assert r_pause.status_code == 200
            assert r_pause.json()["bot"]["isPaused"] is True
            assert r_pause.json()["bot"]["isDisabled"] is False
            assert coord.is_queued(bot_id, "yonma") is False
            assert bot_id in coord.connections

            lb_ids = {b["botId"] for b in client.get("/api/leaderboard?mode=yonma").json()["bots"]}
            assert bot_id in lb_ids

            # Enqueue command while paused is rejected with clear error
            ws.send_json({"type": "enqueue"})
            enq_reply = ws.receive_json()
            assert enq_reply["type"] == "enqueued"
            assert enq_reply["queued"] is False
            assert "paused" in enq_reply.get("error", "")

            # Owner unpauses bot -> auto-requeues since auto_queue=True
            r_unpause = client.patch(
                f"/api/bots/{bot_id}",
                headers=owner_hdr,
                json={"isPaused": False},
            )
            assert r_unpause.status_code == 200
            assert r_unpause.json()["bot"]["isPaused"] is False
            assert coord.is_queued(bot_id, "yonma") is True

            # Admin bans bot (isDisabled=True) -> disconnects idle WS with 4403 & hides from leaderboard
            r_ban = client.patch(
                f"/api/bots/{bot_id}",
                headers={"X-Admin-Token": "adm-root-secret"},
                json={"isDisabled": True},
            )
            assert r_ban.status_code == 200
            assert r_ban.json()["bot"]["isDisabled"] is True
            with pytest.raises(WebSocketDisconnect) as exc_ban:
                ws.receive_json()
            assert exc_ban.value.code == 4403

        lb_after_ban = {b["botId"] for b in client.get("/api/leaderboard?mode=yonma").json()["bots"]}
        assert bot_id not in lb_after_ban

        # Owner can NEVER unban an admin-disabled bot via isDisabled or isPaused!
        assert (
            client.patch(f"/api/bots/{bot_id}", headers=owner_hdr, json={"isDisabled": False}).status_code
            == 403
        )
        r_pause_banned = client.patch(
            f"/api/bots/{bot_id}", headers=owner_hdr, json={"isPaused": False}
        )
        assert r_pause_banned.status_code == 200
        assert r_pause_banned.json()["bot"]["isDisabled"] is True
        assert r_pause_banned.json()["bot"]["isPaused"] is False

        # Banned bot cannot reconnect over WS (4403)
        with pytest.raises(WebSocketDisconnect) as exc_reconn:
            with client.websocket_connect(
                "/ws/play?wire=json&mode=yonma",
                headers={"Authorization": f"Bearer {api_key}"},
            ):
                pass
        assert exc_reconn.value.code == 4403


def test_mid_match_disabled_bot_disconnected_and_paused_bot_not_requeued(tmp_path: Path) -> None:
    async def _run() -> None:
        store = ArenaStore(tmp_path / "mid_match_disable_pause")
        coord = ArenaCoordinator(
            store,
            ArenaServerConfig(mode="yonma", round_mode="single", base_turn_ms=25, bank_ms=10),
        )
        try:
            b_dis, _ = store.register_bot("MidDisableBot", protocol_hint="json")
            b_pau, _ = store.register_bot("MidPauseBot", protocol_hint="json")
            a1 = store.get_bot("anchor-fast-shanten")
            a2 = store.get_bot("anchor-tsumogiri")
            assert a1 is not None and a2 is not None

            class _TrackingWs:
                def __init__(self) -> None:
                    self.sent: list[dict[str, Any]] = []
                    self.close_calls: list[tuple[int, str]] = []

                async def send_text(self, payload: str) -> None:
                    self.sent.append(json.loads(payload))

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    self.close_calls.append((code, reason))

            ws_dis = _TrackingWs()
            ws_pau = _TrackingWs()
            conn_dis = RemoteBotConnection(profile=b_dis, wire_mode="json", ws=ws_dis, auto_queue=True)
            conn_pau = RemoteBotConnection(profile=b_pau, wire_mode="json", ws=ws_pau, auto_queue=True)
            await coord.attach_connection(conn_dis)
            await coord.attach_connection(conn_pau)

            mid = await coord.spawn_room([b_dis, b_pau, a1, a2], seed_hex="0000000000000003")
            # Disable one bot and pause the other while match is active
            await coord.disable_bot_connection(b_dis.bot_id, reason="bot is disabled")
            coord.pause_bot_connection(b_pau.bot_id)
            assert conn_dis.closed is False  # Allowed to finish active match
            assert conn_pau.closed is False

            await asyncio.wait_for(coord.room_tasks[mid], timeout=15.0)
            await asyncio.sleep(0.05)

            # Disabled bot received match_end, then immediately revoked with 4403 and NOT queued
            assert any(m.get("type") == "match_end" for m in ws_dis.sent)
            assert conn_dis.closed is True
            assert b_dis.bot_id not in coord.connections
            assert not coord.is_queued(b_dis.bot_id)
            assert any(code == 4403 for code, _ in ws_dis.close_calls)

            # Paused bot received match_end, stayed connected (NOT closed), and was NOT auto-requeued
            assert any(m.get("type") == "match_end" for m in ws_pau.sent)
            assert conn_pau.closed is False
            assert b_pau.bot_id in coord.connections
            assert not coord.is_queued(b_pau.bot_id)
            assert ws_pau.close_calls == []
        finally:
            await coord.stop()
            store.close()

    asyncio.run(_run())


def test_ws_api_key_rotation_toctou_rejected_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_arena_app(
        data_dir=tmp_path / "ws_toctou",
        config=ArenaServerConfig(require_account=True, anchor_fill_after_sec=60.0),
    )
    store: ArenaStore = app.state.store
    coord: ArenaCoordinator = app.state.coordinator

    with TestClient(app) as client:
        r_u = client.post(
            "/api/auth/register",
            json={"username": "ToctouOwner", "password": "strong-password-1"},
        )
        hdr = {"Authorization": f"Bearer {r_u.json()['sessionToken']}"}
        r_b = client.post(
            "/api/bots/register",
            headers=hdr,
            json={"name": "ToctouBot", "protocolHint": "json"},
        )
        bot_id = r_b.json()["bot"]["botId"]
        old_key = r_b.json()["apiKey"]
        owner_uid = r_u.json()["user"]["userId"]

        # Case A: Rotate key in store right between authenticate_bot and touch_bot_mode -> atomic 4401!
        orig_auth = store.authenticate_bot
        rotated_once = False

        def _auth_then_rotate(api_key: str, *, mode: str | None = None, create_rating_row: bool = True):
            nonlocal rotated_once
            res = orig_auth(api_key, mode=mode, create_rating_row=create_rating_row)
            if not rotated_once and res is not None and res.bot_id == bot_id:
                rotated_once = True
                store.rotate_bot_api_key(bot_id, owner_user_id=owner_uid)
            return res

        monkeypatch.setattr(store, "authenticate_bot", _auth_then_rotate)
        with pytest.raises(WebSocketDisconnect) as exc1:
            with client.websocket_connect(
                "/ws/play?wire=json&auto_queue=false",
                headers={"Authorization": f"Bearer {old_key}"},
            ):
                pass
        assert exc1.value.code == 4401
        assert bot_id not in coord.connections

        # Case B: Rotate key + bump _conn_gen right AFTER touch_bot_mode (simulating race during ws.accept)
        monkeypatch.setattr(store, "authenticate_bot", orig_auth)
        r_rot = client.post(f"/api/bots/{bot_id}/rotate-key", headers=hdr)
        key_v2 = r_rot.json()["apiKey"]

        orig_touch = store.touch_bot_mode
        raced_accept = False

        def _touch_then_revoke(bid: str, mode: str, **kw: Any):
            nonlocal raced_accept
            prof = orig_touch(bid, mode, **kw)
            if not raced_accept and prof is not None and bid == bot_id:
                raced_accept = True
                store.rotate_bot_api_key(bot_id, owner_user_id=owner_uid)
                coord._conn_gen_seq += 1
                coord._conn_gen[bot_id] = coord._conn_gen_seq
            return prof

        monkeypatch.setattr(store, "touch_bot_mode", _touch_then_revoke)
        with client.websocket_connect(
            "/ws/play?wire=json&auto_queue=false",
            headers={"Authorization": f"Bearer {key_v2}"},
        ) as ws_raced:
            with pytest.raises(WebSocketDisconnect) as exc2:
                ws_raced.receive_json()
            assert exc2.value.code == 4401
        assert bot_id not in coord.connections


def test_non_ascii_admin_token_and_oauth_state_do_not_500(tmp_path: Path) -> None:
    from bakkai_arena.server.oauth import OAuthConfig, OAuthProviderConfig

    app = create_arena_app(
        data_dir=tmp_path / "non_ascii_cmp",
        config=ArenaServerConfig(
            admin_token="ascii-admin-secret",
            oauth=OAuthConfig(github=OAuthProviderConfig("github", "cid", "csec")),
        ),
    )
    with TestClient(app) as client:
        # Latin-1 non-ASCII header bytes (0xe9 = 'é') must return 403, NOT HTTP 500 TypeError
        import httpx

        r_admin = client.post(
            "/api/admin/mlai/sync",
            headers=httpx.Headers([(b"x-admin-token", b"s\xe9cr\xe8t-non-ascii")]),
            json={"mode": "yonma", "bots": []},
        )
        assert r_admin.status_code == 403

        # Non-ASCII OAuth state query parameter must redirect cleanly with invalid_state (302), NOT 500
        client.cookies.set("bakkai_oauth_state", "valid-ascii-cookie")
        r_oauth = client.get(
            "/api/auth/oauth/github/callback",
            params={"code": "abc", "state": "非ASCII状態"},
            follow_redirects=False,
        )
        assert r_oauth.status_code == 302
        assert "auth_error=invalid_state" in r_oauth.headers["location"]

        r_oauth_err = client.get(
            "/api/auth/oauth/github/callback",
            params={"error": "access_denied", "state": "非ASCII状態"},
            follow_redirects=False,
        )
        assert r_oauth_err.status_code == 302
        assert "auth_error=cancelled" in r_oauth_err.headers["location"]


@pytest.mark.parametrize("wire", ["bap1", "json", "mjai"])
def test_outbound_send_timeout_preserves_bank_and_detaches_broken_socket(
    tmp_path: Path, wire: str
) -> None:
    async def _run() -> None:
        store = ArenaStore(tmp_path / f"out_to_{wire}")
        coord = ArenaCoordinator(
            store,
            ArenaServerConfig(
                mode="yonma",
                round_mode="single",
                base_turn_ms=500,
                bank_ms=10_000,
                send_timeout_sec=0.05,
            ),
        )
        try:
            prof, _ = store.register_bot(f"SlowOut-{wire}", protocol_hint=wire)
            anchors = [
                store.get_bot("anchor-fast-shanten"),
                store.get_bot("anchor-shanten-dama"),
                store.get_bot("anchor-tsumogiri"),
            ]
            assert all(a is not None for a in anchors)

            class _HangingSendWs:
                def __init__(self) -> None:
                    self.closed = False
                    self.close_code: int | None = None

                async def send_text(self, _t: str) -> None:
                    await asyncio.sleep(5.0)

                async def send_bytes(self, _b: bytes) -> None:
                    await asyncio.sleep(5.0)

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    self.closed = True
                    self.close_code = code

            ws = _HangingSendWs()
            game = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="000000000000002a", match_id=f"m-to-{wire}")
            room = ActiveRoomState(
                match_id=f"m-to-{wire}",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="000000000000002a",
                started_at_ms=0,
                game=game,
                seat_profiles=[prof, *anchors],
                bank_remaining_ms=[10_000] * 4,
                timeouts=[0] * 4,
            )
            conn = RemoteBotConnection(
                profile=prof,
                wire_mode=wire,
                ws=ws,
                active_match_id=room.match_id,
                active_seat=0,
            )
            coord.connections[prof.bot_id] = conn

            await coord._prompt_and_commit_seat(room, game.revision, 0)
            await asyncio.sleep(0.02)

            # Bank MUST be preserved (not wiped to 0), broken socket detached & closed!
            assert room.bank_remaining_ms[0] == 10_000
            assert room.timeouts[0] == 1
            assert conn.closed is True
            assert prof.bot_id not in coord.connections
            assert ws.closed is True
            assert ws.close_code == 1008
        finally:
            await coord.stop()
            store.close()

    asyncio.run(_run())


def test_spectator_per_ip_cap_and_kyoku_key_refreshes_across_kyokus(tmp_path: Path) -> None:
    app = create_arena_app(
        data_dir=tmp_path / "spec_ip_cap",
        config=ArenaServerConfig(max_spectators_per_ip=2),
    )
    with TestClient(app) as client:
        with client.websocket_connect("/ws/spectate") as ws1:
            assert ws1.receive_json()["type"] == "initial_rooms"
            with client.websocket_connect("/ws/spectate") as ws2:
                assert ws2.receive_json()["type"] == "initial_rooms"
                # 3rd concurrent spectator from same IP is rejected with 1013
                with pytest.raises(WebSocketDisconnect) as exc3:
                    with client.websocket_connect("/ws/spectate"):
                        pass
                assert exc3.value.code == 1013
        # Once previous spectators disconnect, slot is freed cleanly
        with client.websocket_connect("/ws/spectate") as ws4:
            assert ws4.receive_json()["type"] == "initial_rooms"

    # Verify kyoku_key reads snap["round"] and refreshes bank/timeouts on next kyoku
    store = ArenaStore(tmp_path / "kyoku_key_data")
    try:
        anchors = [
            store.get_bot("anchor-fast-shanten"),
            store.get_bot("anchor-shanten-dama"),
            store.get_bot("anchor-tsumogiri"),
            store.get_bot("anchor-tsumogiri"),
        ]
        game = ba.ArenaGame(mode="yonma", round_mode="south", seed_hex="0000000000000042", match_id="m-kk")
        room = ActiveRoomState(
            match_id="m-kk",
            mode="yonma",
            round_mode="south",
            rule_preset="tenhou",
            seed_hex="0000000000000042",
            started_at_ms=1000,
            game=game,
            seat_profiles=anchors,
            bank_remaining_ms=[15_000] * 4,
            timeouts=[0] * 4,
        )
        s0 = room.spectator_summary()
        r0 = s0["snapshot"]["round"]
        assert room._spec_kyoku_key == (r0["roundWind"], r0["handNumber"], r0["honba"], r0["dealerSeat"])
        # Cached JSON string returns identical object on repeated calls without state change
        j1 = room.spectator_snapshot_json()
        j2 = room.spectator_snapshot_json()
        assert j1 is j2

        # Mutate bank mid-kyoku -> stays frozen in kyoku 1
        room.bank_remaining_ms[0] = 9_500
        room.timeouts[0] = 1
        s_mid = room.spectator_summary()
        assert s_mid["seats"][0]["bankMs"] == 15_000
        assert s_mid["seats"][0]["timeouts"] == 0

        # Step until kyoku advances (round tuple changes)
        start_key = room._spec_kyoku_key
        while not game.done():
            rev = game.revision
            for s in list(game.active_seats):
                game.apply_timeout(s, expected_revision=rev)
            rnd = game.snapshot()["round"]
            cur_key = (rnd["roundWind"], rnd["handNumber"], rnd["honba"], rnd["dealerSeat"])
            if cur_key != start_key:
                break
        assert not game.done()
        s_next = room.spectator_summary()
        assert room._spec_kyoku_key != start_key
        assert s_next["seats"][0]["bankMs"] == 9_500
        assert s_next["seats"][0]["timeouts"] == 1
    finally:
        store.close()


def test_attach_connection_rebinds_before_slow_old_close(tmp_path: Path) -> None:
    async def _run() -> None:
        store = ArenaStore(tmp_path / "attach_rebind")
        coord = ArenaCoordinator(store, ArenaServerConfig(send_timeout_sec=1.5))
        try:
            bot, _ = store.register_bot("RebindBot", protocol_hint="json")
            anchors = [
                store.get_bot("anchor-fast-shanten"),
                store.get_bot("anchor-shanten-dama"),
                store.get_bot("anchor-tsumogiri"),
            ]

            class _SlowCloseWs:
                def __init__(self) -> None:
                    self.close_started = asyncio.Event()

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    self.close_started.set()
                    await asyncio.sleep(1.0)

            class _FastWs:
                async def close(self, code: int = 1000, reason: str = "") -> None:
                    pass

            game = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="0000000000000001", match_id="m-rebind")
            room = ActiveRoomState(
                match_id="m-rebind",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="0000000000000001",
                started_at_ms=0,
                game=game,
                seat_profiles=[bot, *anchors],
                bank_remaining_ms=[5000] * 4,
                timeouts=[0] * 4,
            )
            coord.active_rooms["m-rebind"] = room

            old_ws = _SlowCloseWs()
            old_conn = RemoteBotConnection(profile=bot, wire_mode="json", ws=old_ws, auto_queue=False)
            await coord.attach_connection(old_conn)
            assert old_conn.active_match_id == "m-rebind"

            new_conn = RemoteBotConnection(profile=bot, wire_mode="json", ws=_FastWs(), auto_queue=False)
            t0 = time.monotonic()
            await coord.attach_connection(new_conn)
            elapsed = time.monotonic() - t0
            assert elapsed < 0.1
            assert coord.connections[bot.bot_id] is new_conn
            assert new_conn.active_match_id == "m-rebind"
            assert new_conn.active_seat == 0
            assert old_conn.closed is True
            await asyncio.wait_for(old_ws.close_started.wait(), timeout=0.5)
        finally:
            await coord.stop()
            store.close()

    asyncio.run(_run())


def test_rate_limiter_isolation_ipv6_prefix_xff_walk_and_scrypt_semaphore(tmp_path: Path) -> None:
    from starlette.requests import Request
    from bakkai_arena.server.app import _client_ip, _normalize_rate_limit_ip
    from bakkai_arena.server.store import _SCRYPT_SEMAPHORE

    assert _SCRYPT_SEMAPHORE._value == 4  # BoundedSemaphore(4)

    # IPv6 /64 normalization and IPv4-mapped unwrapping
    assert _normalize_rate_limit_ip("2001:db8:abcd:0012::1") == "2001:db8:abcd:12::/64"
    assert _normalize_rate_limit_ip("2001:db8:abcd:0012:ffff::99") == "2001:db8:abcd:12::/64"
    assert _normalize_rate_limit_ip("::ffff:198.51.100.9") == "198.51.100.9"

    # Right-to-left XFF walk skips multiple trusted proxies
    cfg = ArenaServerConfig(trusted_proxies=("127.0.0.1", "172.18.0.0/16", "10.0.0.0/8"))

    def _req(peer: str, xff: str) -> Request:
        return Request(
            {
                "type": "http",
                "method": "GET",
                "path": "/api/status",
                "query_string": b"",
                "scheme": "http",
                "client": (peer, 12345),
                "server": ("internal", 8765),
                "headers": [(b"x-forwarded-for", xff.encode("latin-1"))],
            }
        )

    assert _client_ip(_req("127.0.0.1", "9.9.9.9, 198.51.100.77, 172.18.0.5, 10.0.0.2"), cfg) == "198.51.100.77"

    # Public limiter flood cannot evict auth_limiter admin_token_fail lockout
    app = create_arena_app(
        data_dir=tmp_path / "rl_iso",
        config=ArenaServerConfig(admin_token="secret-xyz"),
    )
    app.state.public_limiter._max_buckets = 16
    with TestClient(app) as client:
        for _ in range(15):
            assert (
                client.post(
                    "/api/admin/mlai/sync",
                    headers={"X-Admin-Token": "bad"},
                    json={"mode": "yonma", "bots": []},
                ).status_code
                == 403
            )
        # Flood public_limiter with >16 distinct buckets
        for i in range(40):
            app.state.public_limiter.check("public_analytics", f"198.51.100.{i}", limit=120, window_sec=60.0)
        # Admin lockout in auth_limiter must still be enforced!
        assert (
            client.post(
                "/api/admin/mlai/sync",
                headers={"X-Admin-Token": "secret-xyz"},
                json={"mode": "yonma", "bots": []},
            ).status_code
            == 429
        )


def test_openskill_large_spread_stability_and_mlai_mu_bounds(tmp_path: Path) -> None:
    import math
    from bakkai_arena.server.openskill import OpenSkillRating, rate_ffa

    extreme = [
        OpenSkillRating(mu=5000.0, sigma=1.0),
        OpenSkillRating(mu=25.0, sigma=1.0),
        OpenSkillRating(mu=25.0, sigma=1.0),
        OpenSkillRating(mu=25.0, sigma=1.0),
    ]
    updated = rate_ffa(extreme, [1, 2, 3, 4])
    assert len(updated) == 4
    assert all(math.isfinite(r.mu) and math.isfinite(r.sigma) and r.sigma > 0.0 for r in updated)
    # Reverse upset also remains finite with no overflow or ZeroDivisionError
    upset = rate_ffa(extreme, [4, 1, 2, 3])
    assert all(math.isfinite(r.mu) and math.isfinite(r.sigma) and r.sigma > 0.0 for r in upset)

    store = ArenaStore(tmp_path / "mlai_bounds")
    try:
        with pytest.raises(ValueError, match="mu must be within"):
            store.sync_mlai_leaderboard([{"botId": "pro_01", "mu": 1e9, "sigma": 2.0, "games": 10}])
        with pytest.raises(ValueError, match="sigma must be within"):
            store.sync_mlai_leaderboard([{"botId": "pro_01", "mu": 25.0, "sigma": 1e9, "games": 10}])
    finally:
        store.close()


def test_prune_replays_clears_db_before_unlink_and_download_handles_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArenaStore(tmp_path / "prune_order")
    try:
        bots = [store.register_bot(f"PruneOrd-{i}")[0].bot_id for i in range(4)]
        old_ms = int(time.time() * 1000) - 10 * 86_400_000
        store.record_finished_match(
            match_id="m-order-1",
            mode="yonma",
            round_mode="single",
            rule_preset="tenhou",
            seed_hex="0000000000000001",
            started_at_ms=old_ms - 1000,
            ended_at_ms=old_ms,
            total_steps=10,
            seat_bot_ids=bots,
            scores=[40_000, 25_000, 20_000, 15_000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[50_000, 5_000, -15_000, -40_000],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=b"BKR1-ORDER-TEST",
        )

        seen_relpath_at_unlink: list[str] = []
        orig_unlink = Path.unlink

        def _spy_unlink(self_path: Path, *args: Any, **kwargs: Any) -> None:
            if self_path.name == "m-order-1.bkr":
                with store._read_conn() as rconn:
                    row = rconn.execute(
                        "SELECT bkr_relpath FROM matches WHERE match_id = 'm-order-1'"
                    ).fetchone()
                seen_relpath_at_unlink.append(str(row["bkr_relpath"]))
            return orig_unlink(self_path, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", _spy_unlink)
        res = store.prune_replays(max_age_days=1)
        assert res["deletedFiles"] == 1
        assert seen_relpath_at_unlink == [""]

        # Simulate concurrent unlink right before Path.read_bytes() in get_match_bkr_bytes -> returns None
        store.record_finished_match(
            match_id="m-race-dl",
            mode="yonma",
            round_mode="single",
            rule_preset="tenhou",
            seed_hex="0000000000000002",
            started_at_ms=old_ms,
            ended_at_ms=old_ms + 1000,
            total_steps=10,
            seat_bot_ids=bots,
            scores=[40_000, 25_000, 20_000, 15_000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[50_000, 5_000, -15_000, -40_000],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=b"BKR1-RACE-DL",
        )

        def _vanished_read(_self: Path) -> bytes:
            raise FileNotFoundError("unlinked concurrently")

        monkeypatch.setattr(Path, "read_bytes", _vanished_read)
        assert store.get_match_bkr_bytes("m-race-dl") is None
    finally:
        store.close()


def test_low_hardening_oauth_nondict_client_batch_anchors_env_and_backfill_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from bakkai_arena.server.client import _feed_mjai_bot
    from bakkai_arena.server.mlai_sync import _apply_foundation_cf_analytics_locked
    from bakkai_arena.server.oauth import (
        OAuthError,
        OAuthProviderConfig,
        exchange_code_and_fetch_profile,
    )

    # 1. OAuth non-dict JSON payloads raise OAuthError (not AttributeError)
    async def _check_oauth() -> None:
        transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=["not-a-dict"]))
        for prov in ("github", "google", "x"):
            with pytest.raises(OAuthError) as exc:
                await exchange_code_and_fetch_profile(
                    OAuthProviderConfig(prov, "cid", "csec"),
                    code="c",
                    code_verifier="v" * 48,
                    redirect_uri="https://example.com/cb",
                    transport=transport,
                )
            assert exc.value.code == "exchange_failed"

    asyncio.run(_check_oauth())

    # 2. _feed_mjai_bot runs sync loop in single to_thread call and returns final event's reply only
    async def _check_mjai_feed() -> None:
        thread_calls = 0
        orig_to_thread = asyncio.to_thread

        async def _count_to_thread(fn: Any, *a: Any, **kw: Any) -> Any:
            nonlocal thread_calls
            thread_calls += 1
            return await orig_to_thread(fn, *a, **kw)

        monkeypatch.setattr(asyncio, "to_thread", _count_to_thread)

        class _Bot:
            def __init__(self) -> None:
                self.replies = ['{"type":"dahai"}', ""]
                self.idx = 0

            def react(self, _line: str) -> str:
                out = self.replies[self.idx]
                self.idx += 1
                return out

        bot = _Bot()
        out = await _feed_mjai_bot(bot, [{"type": "start_kyoku"}, {"type": "tsumo"}])
        assert thread_calls == 1
        assert out == '{"type":"none"}'

    asyncio.run(_check_mjai_feed())

    # 3. builtin_anchors_disabled checks ARENA_DISABLE_BUILTIN_ANCHORS env var
    monkeypatch.setenv("ARENA_DISABLE_BUILTIN_ANCHORS", "true")
    store_no_anc = ArenaStore(tmp_path / "no_anc_env")
    try:
        assert store_no_anc.builtin_anchors_disabled() is True
        assert store_no_anc.get_bot("anchor-fast-shanten") is None
    finally:
        store_no_anc.close()
    monkeypatch.delenv("ARENA_DISABLE_BUILTIN_ANCHORS", raising=False)

    # 4. backfill_match_styles safely skips escaping bkr_relpath; bot_ratings.last_seen_ms monotonic
    store = ArenaStore(tmp_path / "low_store")
    try:
        bots = [store.register_bot(f"LowBot-{i}")[0].bot_id for i in range(4)]
        base_ts = int(time.time() * 1000) + 100_000
        # Record newer match then older match -> bot_ratings.last_seen_ms must stay at newer timestamp
        store.record_finished_match(
            match_id="m-newer",
            mode="yonma",
            round_mode="single",
            rule_preset="tenhou",
            seed_hex="0000000000000001",
            started_at_ms=base_ts + 5000,
            ended_at_ms=base_ts + 9000,
            total_steps=10,
            seat_bot_ids=bots,
            scores=[40_000, 25_000, 20_000, 15_000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[50_000, 5_000, -15_000, -40_000],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=b"",
        )
        store.record_finished_match(
            match_id="m-older",
            mode="yonma",
            round_mode="single",
            rule_preset="tenhou",
            seed_hex="0000000000000002",
            started_at_ms=base_ts + 1000,
            ended_at_ms=base_ts + 2000,
            total_steps=10,
            seat_bot_ids=bots,
            scores=[40_000, 25_000, 20_000, 15_000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[50_000, 5_000, -15_000, -40_000],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=b"",
        )
        assert store.get_bot(bots[0], mode="yonma").last_seen_ms == base_ts + 9000

        # Malicious path traversal bkr_relpath in DB must be skipped by backfill_match_styles
        outside = tmp_path / "escape.bkr"
        outside.write_bytes(b"not-a-valid-replay")
        with store._lock, store._conn:
            store._conn.execute(
                "UPDATE matches SET bkr_relpath = '../escape.bkr' WHERE match_id = 'm-older'"
            )
        bf = store.backfill_match_styles()
        assert bf["populated"] == 0 and bf["skipped"] >= 1

        # 5. _apply_foundation_cf_analytics_locked must NOT insert duplicate pro_00 participant/style rows
        #    for an opponent fallback seat (seat=0) when target_seat=2.
        with store._lock, store._conn:
            store._conn.execute(
                """
                INSERT INTO matches (
                    match_id, mode, round_mode, rule_preset, seed_hex,
                    started_at_ms, ended_at_ms, total_steps, bkr_relpath,
                    bkr_size_bytes, bkr_sha256, seats_json, meta_json
                ) VALUES ('cf-test-avg-s2', 'yonma', 'south', 'mleague', '01', 1000, 2000, 0, '', 0, '', '[]', '{}')
                """
            )
            store._conn.execute(
                """
                INSERT INTO bot_match_participants (
                    match_id, seat, bot_id, mode, ended_at_ms,
                    score, rank, payoff_pt, ordinal_after, ordinal_delta, timeouts
                ) VALUES ('cf-test-avg-s2', 2, 'pro_00', 'yonma', 2000, 30000, 2, 10000, 10.0, 0.5, 0)
                """
            )
            ok = _apply_foundation_cf_analytics_locked(
                store,
                "cf-test-avg-s2",
                target_seat=2,
                ended_at_ms=2000,
                seats_raw=[
                    {"seat": 0, "model_id": "unknown_fallback", "is_fallback": True, "score": -5000, "rank": 4, "points": -55.0},
                    {"seat": 1, "model_id": "pro_01", "score": 28000, "rank": 2, "points": 8.0},
                    {"seat": 2, "model_id": "pro_00", "score": 35000, "rank": 1, "points": 55.0},
                    {"seat": 3, "model_id": "pro_02", "score": 22000, "rank": 3, "points": -8.0},
                ],
                seat_styles_raw=[
                    {"kyokus": 8, "discards": 80, "wins": 5},
                    {"kyokus": 8, "discards": 80, "wins": 1, "deal_ins": 3, "deal_in_pts_sum": 24000},
                    {"kyokus": 8, "discards": 80, "wins": 2, "win_pts_sum": 16000},
                    {"kyokus": 8, "discards": 80, "wins": 0},
                ],
                pair_deal_ins_raw=[[1, 0, 2, 16000], [1, 2, 1, 8000]],
            )
            assert ok is True
            pro00_parts = store._conn.execute(
                "SELECT seat, score, rank, ordinal_after FROM bot_match_participants "
                "WHERE match_id = 'cf-test-avg-s2' AND bot_id = 'pro_00'"
            ).fetchall()
            assert len(pro00_parts) == 1
            assert int(pro00_parts[0]["seat"]) == 2
            assert int(pro00_parts[0]["score"]) == 35000
            assert float(pro00_parts[0]["ordinal_after"]) == pytest.approx(10.0)
            pro00_styles = store._conn.execute(
                "SELECT seat, wins, kyokus FROM bot_match_styles "
                "WHERE match_id = 'cf-test-avg-s2' AND bot_id = 'pro_00'"
            ).fetchall()
            assert len(pro00_styles) == 1
            assert int(pro00_styles[0]["seat"]) == 2 and int(pro00_styles[0]["wins"]) == 2

        hist = store.get_bot_rating_history("pro_00", mode="yonma")
        assert len(hist) == 1
        assert hist[0]["matchId"] == "cf-test-avg-s2"
        assert hist[0]["ordinalAfter"] == pytest.approx(10.0)
        assert hist[0]["score"] == 35000
        assert hist[0]["rank"] == 1

        cf_matches, cf_total = store.list_bot_matches("pro_00", mode="yonma")
        assert cf_total == 1
        assert cf_matches[0]["botSeat"]["seat"] == 2
        assert cf_matches[0]["botSeat"]["score"] == 35000

        h2h = store.list_bot_head_to_head("pro_00", mode="yonma")
        assert h2h is not None
        by_opp = {o["botId"]: o for o in h2h["opponents"]}
        assert set(by_opp.keys()) == {"pro_01", "pro_02"}
        assert by_opp["pro_01"]["games"] == 1
        assert by_opp["pro_01"]["oppToSelfDealIns"] == 1
        assert by_opp["pro_01"]["oppToSelfDealInPts"] == 8000

        h2h_det = store.get_bot_head_to_head_detail("pro_00", "pro_01", mode="yonma")
        assert h2h_det is not None
        assert h2h_det["summary"]["games"] == 1
        assert h2h_det["recentMatches"][0]["selfSeat"]["seat"] == 2

        det_pro00 = store.get_bot_detail("pro_00", mode="yonma")
        assert det_pro00 is not None
        assert det_pro00["careerStats"]["kyokus"] == 8
        assert det_pro00["careerStats"]["wins"] == 2
        assert det_pro00["careerStats"]["tobiCount"] == 0

        agg_all = store._aggregate_bots_metrics_for_period(mode="yonma", period="all")
        assert agg_all["bots"]["pro_00"]["games"] == 1
        assert agg_all["bots"]["pro_00"]["kyokus"] == 8
    finally:
        store.close()


def test_sqlite_indexes_explain_query_plan_and_analytics_gen_and_no_dup_get_bot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_arena_app(
        data_dir=tmp_path / "perf_plan",
        config=ArenaServerConfig(require_account=True, allow_open_registration=True),
    )
    store: ArenaStore = app.state.store

    # 1. Verify EXPLAIN QUERY PLAN uses all new indexes & CROSS JOIN driving from `a`
    with store._read_conn() as conn:
        axis_plan = " ".join(
            str(r["detail"])
            for r in conn.execute(
                """
                EXPLAIN QUERY PLAN
                WITH ranked AS (
                    SELECT s.bot_id, s.kyokus, s.discards, s.open_hands, s.deal_ins,
                           ROW_NUMBER() OVER (PARTITION BY s.bot_id ORDER BY s.ended_at_ms DESC, s.match_id DESC) AS rn
                    FROM bot_match_styles s
                    JOIN bots b ON b.bot_id = s.bot_id
                    WHERE s.mode = 'yonma' AND COALESCE(b.is_disabled, 0) = 0
                )
                SELECT COUNT(*) FROM ranked WHERE rn <= 300 GROUP BY bot_id
                """
            ).fetchall()
        )
        assert "idx_bot_match_styles_mode_bot_ended" in axis_plan

        period_s_plan = " ".join(
            str(r["detail"])
            for r in conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT s.bot_id, SUM(s.kyokus)
                FROM bot_match_styles s
                JOIN bots b ON b.bot_id = s.bot_id
                WHERE s.mode = 'yonma' AND COALESCE(b.is_disabled, 0) = 0
                  AND s.ended_at_ms >= 1000 AND s.ended_at_ms <= 2000
                GROUP BY s.bot_id
                """
            ).fetchall()
        )
        assert "idx_bot_match_styles_mode_ended" in period_s_plan

        period_p_plan = " ".join(
            str(r["detail"])
            for r in conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT MIN(ended_at_ms), MAX(ended_at_ms)
                FROM bot_match_participants
                WHERE mode = 'yonma'
                """
            ).fetchall()
        )
        assert "idx_bot_match_participants_mode_ended" in period_p_plan

        bkr_plan = " ".join(
            str(r["detail"])
            for r in conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT COALESCE(SUM(bkr_size_bytes), 0)
                FROM matches
                WHERE bkr_relpath != ''
                """
            ).fetchall()
        )
        assert "idx_matches_bkr_active_bytes" in bkr_plan

        h2h_plan_rows = [
            str(r["detail"])
            for r in conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT b.bot_id, COUNT(*)
                FROM bot_match_participants a
                CROSS JOIN bot_match_participants b
                  ON b.mode = a.mode AND b.match_id = a.match_id
                 AND b.seat != a.seat AND b.bot_id != a.bot_id
                CROSS JOIN bots ob ON ob.bot_id = b.bot_id
                WHERE a.bot_id = 'pro_01' AND a.mode = 'yonma'
                GROUP BY b.bot_id
                """
            ).fetchall()
        ]
        assert h2h_plan_rows[0].startswith("SEARCH a USING INDEX")
        assert "idx_bot_match_participants_match" in h2h_plan_rows[1]

    # 2. Verify _analytics_gen is lock-free and NOT bumped by touch_bot_mode / session auth
    with TestClient(app) as client:
        r_u = client.post(
            "/api/auth/register",
            json={"username": "AnonCanManage", "password": "strong-password-1"},
        )
        hdr = {"Authorization": f"Bearer {r_u.json()['sessionToken']}"}
        assert client.patch("/api/auth/me", headers=hdr, json={"isAnonymous": True}).status_code == 200
        r_b = client.post("/api/bots/register", headers=hdr, json={"name": "AnonOwnedBot"})
        bot_id = r_b.json()["bot"]["botId"]

        ag_before = store._analytics_gen
        store.touch_bot_mode(bot_id, "yonma")
        store.authenticate_session(r_u.json()["sessionToken"])
        assert store._analytics_gen == ag_before

        # 3. GET /api/bots/{bot_id} must NOT call store.get_bot (only get_bot_detail) and still set canManage=True!
        get_bot_calls = 0
        orig_get_bot = store.get_bot

        def _spy_get_bot(*a: Any, **kw: Any) -> Any:
            nonlocal get_bot_calls
            get_bot_calls += 1
            return orig_get_bot(*a, **kw)

        monkeypatch.setattr(store, "get_bot", _spy_get_bot)
        det = client.get(f"/api/bots/{bot_id}?mode=yonma", headers=hdr)
        assert det.status_code == 200
        assert get_bot_calls == 0
        assert det.json()["canManage"] is True
        assert det.json()["bot"]["ownerUserId"] is None  # Still anonymous publicly


def test_post_commit_analytics_gen_snapshot_cache_and_reader_pool_hygiene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bakkai_arena.server.mlai_sync import import_foundation_analytics_jsonl
    from bakkai_arena.server.style import STYLE_WINDOW_MATCHES, MatchSeatStyleStats

    store = ArenaStore(tmp_path / "snap_cache_store")
    try:
        bots = [store.register_bot(f"SnapBot-{i}")[0].bot_id for i in range(4)]
        now_ms = int(time.time() * 1000)
        st_open = MatchSeatStyleStats(kyokus=12, discards=120, open_hands=6, deal_ins=1, wins=3)
        st_closed = MatchSeatStyleStats(kyokus=12, discards=120, open_hands=0, deal_ins=3, wins=1)
        store.record_finished_match(
            match_id="m-snap-1",
            mode="yonma",
            round_mode="south",
            rule_preset="tenhou",
            seed_hex="0000000000000001",
            started_at_ms=now_ms - 10_000,
            ended_at_ms=now_ms - 5_000,
            total_steps=100,
            seat_bot_ids=bots,
            scores=[40_000, 25_000, 20_000, 15_000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[50_000, 5_000, -15_000, -40_000],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=b"",
            seat_style_stats=[st_open, st_closed, st_closed, st_closed],
        )

        # 1. Post-commit _analytics_gen: rollback leaves _analytics_gen unchanged,
        #    and in-transaction callbacks observe the pre-commit generation.
        gen_before = store._analytics_gen
        with pytest.raises(ValueError):
            store.sync_mlai_leaderboard(
                [
                    {"botId": "pro_01", "games": 5, "mu": 26.0, "sigma": 5.0},
                    {"botId": "pro_02", "games": -1, "mu": 25.0, "sigma": 5.0},
                ],
                mode="yonma",
            )
        assert store._analytics_gen == gen_before

        observed_in_tx: list[tuple[int, bool]] = []
        orig_get_locked = store._get_bot_locked

        def _spy_get_locked(bid: str, mode: str = "yonma") -> Any:
            observed_in_tx.append((store._analytics_gen, store._conn.in_transaction))
            return orig_get_locked(bid, mode)

        monkeypatch.setattr(store, "_get_bot_locked", _spy_get_locked)
        store.update_bot_profile(bots[0], description="post-commit check", is_admin=True)
        monkeypatch.setattr(store, "_get_bot_locked", orig_get_locked)
        assert observed_in_tx == [(gen_before, True)]
        assert store._analytics_gen == gen_before + 1

        # Also check mlai_sync.import_foundation_analytics_jsonl bumps strictly post-commit
        with store._lock, store._conn:
            store._conn.execute(
                """
                INSERT INTO matches (
                    match_id, mode, round_mode, rule_preset, seed_hex,
                    started_at_ms, ended_at_ms, total_steps, bkr_relpath,
                    bkr_size_bytes, bkr_sha256, seats_json, meta_json
                ) VALUES ('cf-gen-avg-s0', 'yonma', 'south', 'mleague', '02', 1000, 2000, 0, '', 0, '', '[]', '{}')
                """
            )
            store._conn.execute(
                """
                INSERT INTO bot_match_participants (
                    match_id, seat, bot_id, mode, ended_at_ms,
                    score, rank, payoff_pt, ordinal_after, ordinal_delta, timeouts
                ) VALUES ('cf-gen-avg-s0', 0, 'pro_00', 'yonma', 2000, 30000, 1, 50000, 12.0, 0.2, 0)
                """
            )
        jsonl_path = tmp_path / "cf_gen.jsonl"
        jsonl_path.write_text(
            json.dumps(
                {
                    "match_id": "cf-gen-avg-s0",
                    "target_seat": 0,
                    "seats": [
                        {"seat": 0, "model_id": "pro_00", "score": 32000, "rank": 1, "points": 52.0},
                        {"seat": 1, "model_id": "pro_01", "score": 26000, "rank": 2, "points": 6.0},
                        {"seat": 2, "model_id": "pro_02", "score": 22000, "rank": 3, "points": -18.0},
                        {"seat": 3, "model_id": "pro_03", "score": 20000, "rank": 4, "points": -40.0},
                    ],
                    "seat_styles": [{"kyokus": 4}] * 4,
                    "pair_deal_ins": [],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        gen_before_cf = store._analytics_gen
        cf_in_tx: list[tuple[int, bool]] = []
        orig_insert_styles = store._insert_match_styles_locked

        def _spy_styles(*a: Any, **kw: Any) -> Any:
            cf_in_tx.append((store._analytics_gen, store._conn.in_transaction))
            return orig_insert_styles(*a, **kw)

        monkeypatch.setattr(store, "_insert_match_styles_locked", _spy_styles)
        imp = import_foundation_analytics_jsonl(store, jsonl_path)
        monkeypatch.setattr(store, "_insert_match_styles_locked", orig_insert_styles)
        assert imp["updated"] == 1
        assert cf_in_tx == [(gen_before_cf, True)]
        assert store._analytics_gen == gen_before_cf + 1

        # 2. Snapshot-pinned cache: an older pinned WAL snapshot must NEVER poison
        #    `_analytics_cache` under a newer `_analytics_gen`.
        store._analytics_cache.clear()
        with store._read_snapshot() as pinned_conn:
            # Execute a read so SQLite pins this connection's WAL read mark at gen G
            pinned_conn.execute("SELECT 1 FROM bots LIMIT 1").fetchone()
            gen_pinned = store._analytics_gen

            # Concurrent writer disables bots[0] and advances _analytics_gen to G + 1
            store.update_bot_profile(bots[0], is_disabled=True, is_admin=True)
            gen_new = store._analytics_gen
            assert gen_new == gen_pinned + 1

            # Query through the older pinned snapshot: sees bots[0], must NOT cache under gen_new!
            stale_agg = store._aggregate_bots_metrics_for_period(
                mode="yonma", period="all", conn=pinned_conn
            )
            assert bots[0] in stale_agg["bots"]
            _ = store._get_style_axis_scale_on_conn(pinned_conn, "yonma", STYLE_WINDOW_MATCHES)

        # Verify cache was NOT poisoned for gen_new
        for _k, (e_ver, _ts, _val) in store._analytics_cache.items():
            assert e_ver != gen_new

        # Fresh query at gen_new MUST exclude disabled bots[0]
        fresh_agg = store._aggregate_bots_metrics_for_period(mode="yonma", period="all")
        assert bots[0] not in fresh_agg["bots"]

        # 3. Pool hygiene: a reader left `in_transaction` (e.g. failed ROLLBACK) must be closed,
        #    NOT returned dirty to `_reader_idle`.
        with store._read_conn() as dirty_conn:
            dirty_conn.execute("BEGIN DEFERRED")
            dirty_conn.execute("SELECT 1").fetchone()
            assert dirty_conn.in_transaction is True
        assert dirty_conn not in store._reader_idle
        assert store._reader_in_use == 0
        # Subsequent snapshot acquisition succeeds cleanly
        with store._read_snapshot() as clean_conn:
            assert clean_conn.execute("SELECT 1").fetchone()[0] == 1
    finally:
        store.close()


def test_xff_duplicate_headers_percent_ip_and_mjai_sync_wrapper_awaitables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import warnings
    from starlette.requests import Request
    from bakkai_arena.server.app import _client_ip, _normalize_rate_limit_ip
    from bakkai_arena.server.client import _feed_mjai_bot

    # 1. `%zone` with empty IP prefix must normalize to "unknown", never ""
    assert _normalize_rate_limit_ip("%foo") == "unknown"
    assert _normalize_rate_limit_ip("  %eth0  ") == "unknown"
    assert _normalize_rate_limit_ip("fe80::1%eth0") == "fe80::/64"

    # 2. Duplicate X-Forwarded-For headers must be folded via getlist() so spoofed first header loses
    cfg = ArenaServerConfig(trusted_proxies=("127.0.0.1/32",))
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/health",
        "headers": [
            (b"x-forwarded-for", b"1.2.3.4"),
            (b"x-forwarded-for", b"198.51.100.7, 127.0.0.1"),
        ],
        "client": ("127.0.0.1", 54321),
    }
    req = Request(scope)
    assert _client_ip(req, cfg) == "198.51.100.7"

    # 3. _feed_mjai_bot with sync wrapper returning coroutines awaits ALL intermediate events
    async def _check_wrappers() -> None:
        seen: list[str] = []

        class _SyncCoroWrapper:
            async def _impl(self, line: str) -> str:
                await asyncio.sleep(0)
                ev = json.loads(line)
                seen.append(str(ev["type"]))
                return f'{{"type":"{ev["type"]}_ack"}}'

            def react(self, line: str) -> Any:
                return self._impl(line)

        class _HybridSyncThenAsync:
            def __init__(self) -> None:
                self.seen: list[str] = []

            async def _later(self, kind: str) -> str:
                await asyncio.sleep(0)
                self.seen.append(kind)
                return f'{{"type":"{kind}_done"}}'

            def react(self, line: str) -> Any:
                kind = str(json.loads(line)["type"])
                if kind == "start_kyoku":
                    self.seen.append(kind)
                    return ""
                return self._later(kind)

        class _LoopFutureWrapper:
            def __init__(self) -> None:
                self.seen: list[str] = []

            def react(self, line: str) -> Any:
                loop = asyncio.get_running_loop()
                fut: asyncio.Future[str] = loop.create_future()
                kind = str(json.loads(line)["type"])
                self.seen.append(kind)
                fut.set_result(f'{{"type":"{kind}_fut"}}')
                return fut

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            res1 = await _feed_mjai_bot(
                _SyncCoroWrapper(),
                [{"type": "start_kyoku"}, {"type": "tsumo"}, {"type": "dahai"}],
            )
            assert seen == ["start_kyoku", "tsumo", "dahai"]
            assert res1 == '{"type":"dahai_ack"}'

            hybrid = _HybridSyncThenAsync()
            res2 = await _feed_mjai_bot(
                hybrid,
                [{"type": "start_kyoku"}, {"type": "tsumo"}, {"type": "dahai"}],
            )
            assert hybrid.seen == ["start_kyoku", "tsumo", "dahai"]
            assert res2 == '{"type":"dahai_done"}'

            fut_bot = _LoopFutureWrapper()
            res3 = await _feed_mjai_bot(
                fut_bot,
                [{"type": "start_kyoku"}, {"type": "tsumo"}],
            )
            assert fut_bot.seen == ["start_kyoku", "tsumo"]
            assert res3 == '{"type":"tsumo_fut"}'

            unawaited = [w for w in caught if "was never awaited" in str(w.message)]
            assert not unawaited

    asyncio.run(_check_wrappers())


def test_room_end_spectator_eviction_and_stop_drains_evicted_writer_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Room lifecycle end & spawn_room rollback close room spectator WS cleanly
    async def _check_eviction_and_stop() -> None:
        store = ArenaStore(tmp_path / "spec_evict_store")
        coord = ArenaCoordinator(
            store,
            ArenaServerConfig(mode="yonma", round_mode="single", anchor_fill_after_sec=60.0),
        )
        try:
            class _CloseRecorderWS:
                def __init__(self, *, block_send: bool = False) -> None:
                    self.sent: list[str] = []
                    self.closed_calls: list[tuple[int, str]] = []
                    self.block_send = block_send
                    self.send_started = asyncio.Event()

                async def send_text(self, text: str) -> None:
                    self.send_started.set()
                    if self.block_send:
                        await asyncio.sleep(60.0)
                    self.sent.append(text)

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    self.closed_calls.append((code, reason))

            # Part A: Room finishes -> spectator evicted with code=1000 ("match finished")
            anchors = [store.get_bot(bid, mode="yonma") for bid in (
                "anchor-fast-shanten", "anchor-shanten-dama", "anchor-tsumogiri", "anchor-fast-shanten"
            )]
            assert all(a is not None for a in anchors)
            mid = await coord.spawn_room([a for a in anchors if a is not None], mode="yonma")
            assert mid is not None
            ws_fin = _CloseRecorderWS()
            coord.register_room_spectator(mid, ws_fin, client_ip="203.0.113.10")
            assert coord._spectator_ip_counts.get("203.0.113.10") == 1
            room_task = coord.room_tasks[mid]
            await asyncio.wait_for(room_task, timeout=15.0)
            # Let scheduled close task finish
            await asyncio.sleep(0.05)
            assert ws_fin not in coord._spectator_sessions
            assert "203.0.113.10" not in coord._spectator_ip_counts
            assert ws_fin.closed_calls == [(1000, "match finished")]

            # Part B: spawn_room rollback closes attached spectators with code=1011 ("room aborted")
            ws_abort = _CloseRecorderWS()
            orig_create_task = asyncio.create_task

            def _fail_room_task(coro: Any, *a: Any, **kw: Any) -> Any:
                # Attach a room spectator right before create_task fails to exercise rollback path
                for active_mid in list(coord.active_rooms.keys()):
                    coord.register_room_spectator(active_mid, ws_abort, client_ip="203.0.113.11")
                coro.close()
                raise RuntimeError("simulated spawn failure")

            monkeypatch.setattr(asyncio, "create_task", _fail_room_task)
            with pytest.raises(RuntimeError, match="simulated spawn failure"):
                await coord.spawn_room([a for a in anchors if a is not None], mode="yonma")
            monkeypatch.setattr(asyncio, "create_task", orig_create_task)
            await asyncio.sleep(0.05)
            assert ws_abort not in coord._spectator_sessions
            assert "203.0.113.11" not in coord._spectator_ip_counts
            assert ws_abort.closed_calls == [(1011, "room aborted")]

            # Part C: coordinator.stop() cancels & awaits already-evicted spectator writer tasks
            ws_stuck = _CloseRecorderWS(block_send=True)
            coord.register_room_spectator("m-evicted-writer", ws_stuck, client_ip="203.0.113.12")
            sess = coord._spectator_sessions[ws_stuck]
            writer_task = sess.task
            assert writer_task is not None
            assert writer_task in coord._bg_tasks
            coord.enqueue_spectator_text(ws_stuck, '{"type":"ping"}')
            await asyncio.wait_for(ws_stuck.send_started.wait(), timeout=2.0)
            # Evict session BEFORE stop() so it is no longer in _spectator_sessions
            coord._evict_spectator_session(sess, close_code=1000, close_reason="match finished")
            assert ws_stuck not in coord._spectator_sessions
            await coord.stop()
            assert writer_task.done()
            assert not coord._bg_tasks
        finally:
            await coord.stop()
            store.close()

    asyncio.run(_check_eviction_and_stop())


def test_is_paused_ws_handshake_toctou_both_directions_and_matchmaker_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_arena_app(
        data_dir=tmp_path / "pause_toctou",
        config=ArenaServerConfig(
            require_account=True,
            allow_open_registration=True,
            anchor_fill_after_sec=60.0,
        ),
    )
    store: ArenaStore = app.state.store
    coord: ArenaCoordinator = app.state.coordinator

    with TestClient(app) as client:
        r_u = client.post(
            "/api/auth/register",
            json={"username": "PauseRaceOwner", "password": "strong-password-1"},
        )
        owner_uid = r_u.json()["user"]["userId"]
        hdr = {"Authorization": f"Bearer {r_u.json()['sessionToken']}"}
        r_b = client.post(
            "/api/bots/register",
            headers=hdr,
            json={"name": "PauseRaceBot", "protocolHint": "json"},
        )
        bot_id = r_b.json()["bot"]["botId"]
        api_key = r_b.json()["apiKey"]

        # Direction A: pause-during-accept (bot was unpaused during touch_bot_mode,
        #              paused right before ws.accept completes -> must NOT auto-enqueue)
        orig_touch = store.touch_bot_mode
        raced_pause = False

        def _touch_then_pause(bid: str, mode: str, **kw: Any) -> Any:
            nonlocal raced_pause
            prof = orig_touch(bid, mode, **kw)
            if not raced_pause and prof is not None and bid == bot_id:
                raced_pause = True
                store.update_bot_profile(bot_id, owner_user_id=owner_uid, is_paused=True)
                coord.pause_bot_connection(bot_id)
            return prof

        monkeypatch.setattr(store, "touch_bot_mode", _touch_then_pause)
        with client.websocket_connect(
            "/ws/play?wire=json&auto_queue=true",
            headers={"Authorization": f"Bearer {api_key}"},
        ) as ws_a:
            welcome_a = ws_a.receive_json()
            assert welcome_a["type"] == "welcome"
            assert welcome_a["bot"]["isPaused"] is True
            assert welcome_a["queued"] is False
            assert coord.connections[bot_id].profile.is_paused is True
            assert not coord.is_queued(bot_id, "yonma")
        monkeypatch.setattr(store, "touch_bot_mode", orig_touch)

        # Direction B: unpause-during-accept (bot is currently paused during touch_bot_mode,
        #              unpaused right before ws.accept completes -> MUST auto-enqueue!)
        raced_unpause = False

        def _touch_then_unpause(bid: str, mode: str, **kw: Any) -> Any:
            nonlocal raced_unpause
            prof = orig_touch(bid, mode, **kw)
            if not raced_unpause and prof is not None and bid == bot_id:
                raced_unpause = True
                assert prof.is_paused is True
                store.update_bot_profile(bot_id, owner_user_id=owner_uid, is_paused=False)
                coord.unpause_bot_connection(bot_id)
            return prof

        monkeypatch.setattr(store, "touch_bot_mode", _touch_then_unpause)
        with client.websocket_connect(
            "/ws/play?wire=json&auto_queue=true",
            headers={"Authorization": f"Bearer {api_key}"},
        ) as ws_b:
            welcome_b = ws_b.receive_json()
            assert welcome_b["type"] == "welcome"
            assert welcome_b["bot"]["isPaused"] is False
            assert welcome_b["queued"] is True
            assert coord.connections[bot_id].profile.is_paused is False
            assert coord.is_queued(bot_id, "yonma")
        monkeypatch.setattr(store, "touch_bot_mode", orig_touch)

    # Direction C: _try_form_matches syncs c.profile.is_paused when DB disagrees
    async def _check_matchmaker_pause_sync() -> None:
        store2 = ArenaStore(tmp_path / "pause_sync_mm")
        coord2 = ArenaCoordinator(
            store2,
            ArenaServerConfig(mode="yonma", anchor_fill_after_sec=60.0),
        )
        try:
            prof, _k = store2.register_bot("SyncPauseBot", mode_hint="yonma")

            class _DummyWS:
                async def send_text(self, _t: str) -> None:
                    pass

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    pass

            conn = RemoteBotConnection(
                profile=prof, wire_mode="json", ws=_DummyWS(), mode="yonma", auto_queue=True
            )
            await coord2.attach_connection(conn)
            assert coord2.is_queued(prof.bot_id, "yonma")
            assert conn.profile.is_paused is False
            # Mutate DB directly without calling pause_bot_connection
            store2.update_bot_profile(prof.bot_id, is_paused=True, is_admin=True)
            await coord2._try_form_matches("yonma")
            assert not coord2.is_queued(prof.bot_id, "yonma")
            assert conn.profile.is_paused is True
        finally:
            await coord2.stop()
            store2.close()

    asyncio.run(_check_matchmaker_pause_sync())


