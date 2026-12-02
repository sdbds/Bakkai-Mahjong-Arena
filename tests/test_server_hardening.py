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
                        await asyncio.sleep(0.02)
                        self.sent.append(payload)
                    finally:
                        self.in_flight -= 1

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    self.closed = True

            ws_ok = _ConcurrencyCheckingWs()
            coord.register_global_spectator(ws_ok, None)
            await asyncio.gather(
                *(coord._broadcast_global_event({"type": "tick", "i": i}) for i in range(6))
            )
            assert ws_ok.max_in_flight == 1, "concurrent send_text calls overlapped without per-connection lock"
            assert len(ws_ok.sent) == 6
            coord.unregister_global_spectator(ws_ok)
            assert ws_ok not in coord._spectator_locks

            # Slow room spectator eviction removes empty spectators_room[match_id] entry & lock
            class _SlowRoomWs:
                def __init__(self) -> None:
                    self.closed = False

                async def send_text(self, _payload: str) -> None:
                    await asyncio.sleep(5.0)

                async def close(self, code: int = 1000, reason: str = "") -> None:
                    self.closed = True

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
            assert time.monotonic() - t0 < 1.0
            assert slow_ws.closed is True
            assert "m-spec-1" not in coord.spectators_room
            assert slow_ws not in coord._spectator_locks
        finally:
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
            coord.connections[p_json.bot_id] = conn_j
            with pytest.raises(RuntimeError, match="broken pipe"):
                await coord._exchange_json(room_j, conn_j, 0, g_json.revision, deadline_ms=5000, budget_ms=1000)
            assert room_j.event_cursors[0] == 0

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
            with pytest.raises(RuntimeError, match="broken pipe"):
                await coord._exchange_mjai(room_m, conn_m, 0, g_mjai.revision, deadline_ms=5000, budget_ms=1000)
            assert room_m.mjai_cursors[0] == 0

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
