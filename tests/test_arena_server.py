"""End-to-end integration tests for the Bakkai AI Arena Server (`bakkai_arena.server`):
- Live FastAPI + Uvicorn server over real TCP/WebSockets
- Mixed table with 1 `BAP1` binary bot + 1 `MJAI` Mortal-style bot + 2 auto-filled Built-in Anchor bots
- Live `/ws/spectate` broadcast privacy & match completion event
- SQLite WAL Glicko-Anchor rating updates (`Anchor-FastShanten` pinned at 1500.0) & `.bkr` / `.mjai` download
- Action Clock timeout enforcement when a remote bot stalls
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import socket
import json

import httpx
import pytest
import uvicorn
import websockets

import bakkai_arena as ba
from bakkai_arena.protocol import BinaryDecisionView, decode_binary_receipt, encode_binary_action
from bakkai_arena.server import (
    ArenaCoordinator,
    ArenaServerConfig,
    ArenaStore,
    create_arena_app,
    run_bap1_bot,
    run_mjai_bot,
)
from bakkai_arena.server.cli import build_parser, config_from_args
from bakkai_arena.server.matchmaker import ActiveRoomState, RemoteBotConnection


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_arena_server_bap1_mjai_anchor_ladder_spectate_and_timeout(tmp_path: Path) -> None:
    async def _scenario() -> None:
        port = _free_port()
        cfg = ArenaServerConfig(
            mode="yonma",
            round_mode="single",
            rule_preset="tenhou",
            base_turn_ms=1500,
            bank_ms=2000,
            anchor_fill_after_sec=0.08,
            admin_token="secret-admin",
        )
        app = create_arena_app(data_dir=tmp_path / "arena_data", config=cfg)
        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(uv_cfg)
        srv_task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)

        base_http = f"http://127.0.0.1:{port}"
        base_ws = f"ws://127.0.0.1:{port}"

        try:
            async with httpx.AsyncClient(base_url=base_http, timeout=10.0) as http:
                # 1. Headless service metadata & initial leaderboard check
                dash = await http.get("/")
                assert dash.status_code == 200
                dash_json = dash.json()
                assert dash_json["service"] == "bakkai-mahjong-arena" and dash_json["headless"] is True
                assert (await http.get("/static/index.html")).status_code == 404

                lb0 = (await http.get("/api/leaderboard")).json()["bots"]
                assert len(lb0) == 3
                anchor_map = {b["botId"]: b for b in lb0}
                assert anchor_map["anchor-fast-shanten"]["ratingSystem"] == "openskill-plackett-luce"
                assert anchor_map["anchor-fast-shanten"]["mu"] == 25.0
                assert anchor_map["anchor-fast-shanten"]["sigma"] == 2.5
                assert anchor_map["anchor-fast-shanten"]["ordinal"] == 17.5
                assert anchor_map["anchor-fast-shanten"]["pinnedRating"] is False

                # 2. Admin token guard works on registration
                unauth = await http.post("/api/bots/register", json={"name": "RogueBot"})
                assert unauth.status_code == 403

                reg_bap = (
                    await http.post(
                        "/api/bots/register",
                        headers={"X-Admin-Token": "secret-admin"},
                        json={"name": "MyGPU-BAP1-v1", "protocolHint": "bap1"},
                    )
                ).json()
                reg_mjai = (
                    await http.post(
                        "/api/bots/register",
                        headers={"X-Admin-Token": "secret-admin"},
                        json={"name": "Mortal-MJAI-v1", "protocolHint": "mjai"},
                    )
                ).json()

                # 3. Connect Spectator WS + BAP1 Binary Bot + MJAI Bot simultaneously!
                #    Remaining 2 seats auto-fill with Built-in Anchor bots after 80ms!
                spectated_snapshots: list[dict] = []
                finished_events: list[dict] = []

                async def _spectator() -> None:
                    async with websockets.connect(f"{base_ws}/ws/spectate") as sws:
                        while not finished_events:
                            msg = json.loads(await sws.recv())
                            if msg["type"] == "room_snapshot":
                                spectated_snapshots.append(msg["room"])
                            elif msg["type"] == "match_finished":
                                finished_events.append(msg["match"])

                class SimpleMortalBot:
                    def react(self, jsonl: str) -> str:
                        lines = [json.loads(x) for x in jsonl.splitlines() if x.strip()]
                        last = lines[-1] if lines else {}
                        if last.get("type") == "tsumo" and "pai" in last and last["pai"] != "?":
                            return json.dumps(
                                {
                                    "type": "dahai",
                                    "actor": last["actor"],
                                    "pai": last["pai"],
                                    "tsumogiri": True,
                                }
                            )
                        return '{"type":"none"}'

                bap_rcpts, mjai_cnt, _ = await asyncio.gather(
                    run_bap1_bot(
                        f"{base_ws}/ws/bap1",
                        reg_bap["apiKey"],
                        lambda view: view.default_idx,
                        max_matches=1,
                    ),
                    run_mjai_bot(
                        f"{base_ws}/ws/mjai",
                        reg_mjai["apiKey"],
                        SimpleMortalBot(),
                        max_matches=1,
                    ),
                    _spectator(),
                )

                assert len(bap_rcpts) >= 5 and all(r.accepted for r in bap_rcpts)
                assert mjai_cnt == 1
                assert len(spectated_snapshots) >= 1
                assert len(finished_events) == 1

                # Spectator snapshots must NEVER leak concealed hands or wall tiles!
                sample_snap = spectated_snapshots[0]["snapshot"]
                assert "wall" not in sample_snap
                for pl in sample_snap["players"]:
                    assert "concealedIds" not in pl

                # 4. Verify SQLite WAL OpenSkill leaderboard ratings & downloadable `.bkr` / `.mjai` archives!
                lb1 = {b["name"]: b for b in (await http.get("/api/leaderboard")).json()["bots"]}
                assert lb1["Anchor-FastShanten"]["pinnedRating"] is False
                assert lb1["Anchor-FastShanten"]["games"] == 1
                assert (
                    lb1["Anchor-FastShanten"]["mu"] != 25.0
                    or lb1["Anchor-FastShanten"]["sigma"] != 2.5
                )
                assert lb1["MyGPU-BAP1-v1"]["games"] == 1
                assert lb1["Mortal-MJAI-v1"]["games"] == 1

                matches = (await http.get("/api/matches")).json()["matches"]
                assert len(matches) == 1
                mid = matches[0]["matchId"]

                bkr_resp = await http.get(f"/api/matches/{mid}/bkr")
                assert bkr_resp.status_code == 200
                bkr_doc = ba.BkrReplay(bkr_resp.content)
                assert bkr_doc.num_kyokus == 1

                mjai_resp = await http.get(f"/api/matches/{mid}/mjai")
                assert mjai_resp.status_code == 200 and '"type":"start_kyoku"' in mjai_resp.text

                # 5. Action Clock Timeout Test: register a bot that stalls on a short clock!
                app.state.config.base_turn_ms = 35
                app.state.config.bank_ms = 15
                reg_stall = (
                    await http.post(
                        "/api/bots/register",
                        headers={"X-Admin-Token": "secret-admin"},
                        json={"name": "Stalling-Bot", "protocolHint": "json"},
                    )
                ).json()

                from bakkai_arena.server.client import _ws_connect_kwargs

                async with websockets.connect(
                    f"{base_ws}/ws/play?wire=json",
                    **_ws_connect_kwargs(reg_stall["apiKey"]),
                ) as stall_ws:
                    # Wait until match ends automatically via server-side `apply_timeout`!
                    while True:
                        raw_m = json.loads(await stall_ws.recv())
                        if raw_m.get("type") == "match_end":
                            await stall_ws.send(json.dumps({"type": "stop_auto_queue"}))
                            break

                lb2 = {b["name"]: b for b in (await http.get("/api/leaderboard")).json()["bots"]}
                assert lb2["Stalling-Bot"]["games"] == 1
                assert lb2["Stalling-Bot"]["timeouts"] >= 1
        finally:
            server.should_exit = True
            await srv_task

    asyncio.run(_scenario())


def test_store_record_finished_match_is_idempotent_and_preserves_original_bkr(tmp_path: Path) -> None:
    store = ArenaStore(tmp_path / "arena_data")
    try:
        p1, _ = store.register_bot("IdempotentBot-A", protocol_hint="bap1")
        p2, _ = store.register_bot("IdempotentBot-B", protocol_hint="bap1")
        p3, _ = store.register_bot("IdempotentBot-C", protocol_hint="bap1")
        p4, _ = store.register_bot("IdempotentBot-D", protocol_hint="bap1")
        seat_ids = [p1.bot_id, p2.bot_id, p3.bot_id, p4.bot_id]

        bkr_v1 = b"BKR1-original-replay-payload"
        bkr_v2 = b"BKR1-RETRY-DIFFERENT-PAYLOAD-OVERWRITE"

        first = store.record_finished_match(
            match_id="m-retry-001",
            mode="yonma",
            round_mode="south",
            rule_preset="mleague",
            seed_hex="0000000000000001",
            started_at_ms=1_700_000_000_000,
            ended_at_ms=1_700_000_010_000,
            total_steps=42,
            seat_bot_ids=seat_ids,
            scores=[61_000, 20_000, 15_000, 4_000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[81_000, 0, -25_000, -56_000],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=bkr_v1,
        )

        # Retry with the same match_id but different ended_at_ms, scores, and bkr_bytes
        retry = store.record_finished_match(
            match_id="m-retry-001",
            mode="yonma",
            round_mode="south",
            rule_preset="mleague",
            seed_hex="0000000000000001",
            started_at_ms=1_700_000_000_000,
            ended_at_ms=1_700_000_099_000,
            total_steps=99,
            seat_bot_ids=seat_ids,
            scores=[25_000, 25_000, 25_000, 25_000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[45_000, 5_000, -15_000, -35_000],
            seat_timeouts=[1, 1, 1, 1],
            bkr_bytes=bkr_v2,
        )

        assert retry == first
        assert store.get_match_bkr_bytes("m-retry-001") == bkr_v1
        bot_after = store.get_bot(p1.bot_id)
        assert bot_after is not None
        assert bot_after.games_played == 1
        assert bot_after.total_pt == 81_000.0
        # Leaderboard API returns properly scaled Mahjong pt (1 pt = 1000 raw points) with explicit unit
        d = bot_after.to_dict()
        assert d["ptUnit"] == "pt"
        assert d["ptScale"] == 1000
        assert d["totalPt"] == 81.0
        assert d["meanPt"] == 81.0
        assert d["ci95Pt"] == 0.0
        assert d["totalRawPoints"] == 81_000.0
        assert d["meanRawPoints"] == 81_000.0

        # Add a second distinct match to verify 95% CI scaling matches meanPt scaling (1/1000)
        store.record_finished_match(
            match_id="m-retry-002",
            mode="yonma",
            round_mode="south",
            rule_preset="mleague",
            seed_hex="0000000000000002",
            started_at_ms=1_700_000_100_000,
            ended_at_ms=1_700_000_110_000,
            total_steps=40,
            seat_bot_ids=seat_ids,
            scores=[15_000, 61_000, 20_000, 4_000],
            ranks_1based=[3, 1, 2, 4],
            payoffs_pt=[-25_000, 81_000, 0, -56_000],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=b"BKR1-second-match",
        )
        bot_two = store.get_bot(p1.bot_id)
        assert bot_two is not None
        d2 = bot_two.to_dict()
        assert d2["meanPt"] == 28.0
        assert d2["totalPt"] == 56.0
        assert d2["ci95Pt"] == pytest.approx(bot_two.ci95_pt / 1000.0, abs=0.02)
        assert 100.0 < d2["ci95Pt"] < 110.0  # ~103.88 pt, NOT ~103,880!
    finally:
        store.close()


def test_store_crash_after_bkr_publish_before_sqlite_commit_recovers_consistently(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    data_dir = tmp_path / "crash_data"
    store0 = ArenaStore(data_dir)
    try:
        bots = [store0.register_bot(f"CrashBot-{i}", protocol_hint="bap1")[0] for i in range(4)]
        seat_ids = [b.bot_id for b in bots]
    finally:
        store0.close()

    # Simulate a hard process crash (`os._exit(99)`) immediately AFTER `.bkr` is published
    # on disk and BEFORE SQLite commits the transaction.
    import bakkai_arena as _ba

    pkg_dir = str(Path(_ba.__file__).resolve().parent.parent)
    crash_script = f"""
import os, sys
sys.path.insert(0, {pkg_dir!r})
from bakkai_arena.server.store import ArenaStore

store = ArenaStore({str(data_dir)!r})
orig_pub = store._publish_bkr_for_uncommitted_match
def crash_after_publish(target, bkr_bytes, expected_sha256):
    res = orig_pub(target, bkr_bytes, expected_sha256)
    os._exit(99)
store._publish_bkr_for_uncommitted_match = crash_after_publish
store.record_finished_match(
    match_id="m-crash-001",
    mode="yonma",
    round_mode="south",
    rule_preset="mleague",
    seed_hex="0000000000000001",
    started_at_ms=1_700_000_000_000,
    ended_at_ms=1_700_000_010_000,
    total_steps=30,
    seat_bot_ids={seat_ids!r},
    scores=[61_000, 20_000, 15_000, 4_000],
    ranks_1based=[1, 2, 3, 4],
    payoffs_pt=[81_000, 0, -25_000, -56_000],
    seat_timeouts=[0, 0, 0, 0],
    bkr_bytes=b"BKR1-crashed-uncommitted-v1",
)
"""
    proc = subprocess.run([sys.executable, "-c", crash_script], check=False)
    assert proc.returncode == 99

    # Restart: DB must have 0 match rows, while orphan v1 file exists on disk.
    store1 = ArenaStore(data_dir)
    try:
        assert store1.list_recent_matches() == []
        orphan_files = list((data_dir / "replays").rglob("m-crash-001.bkr"))
        assert len(orphan_files) == 1
        assert orphan_files[0].read_bytes() == b"BKR1-crashed-uncommitted-v1"

        # Retry with v2 must NOT silently commit DB(T2) pointing at stale orphan v1!
        bkr_v2 = b"BKR1-recovered-committed-v2"
        rec = store1.record_finished_match(
            match_id="m-crash-001",
            mode="yonma",
            round_mode="south",
            rule_preset="mleague",
            seed_hex="0000000000000001",
            started_at_ms=1_700_000_000_000,
            ended_at_ms=1_700_000_020_000,
            total_steps=31,
            seat_bot_ids=seat_ids,
            scores=[61_000, 20_000, 15_000, 4_000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[81_000, 0, -25_000, -56_000],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=bkr_v2,
        )
        assert rec["endedAtMs"] == 1_700_000_020_000
        assert store1.get_match_bkr_bytes("m-crash-001") == bkr_v2

        # Subsequent retry after commit must return v2 idempotently without overwriting
        rec3 = store1.record_finished_match(
            match_id="m-crash-001",
            mode="yonma",
            round_mode="south",
            rule_preset="mleague",
            seed_hex="0000000000000001",
            started_at_ms=1_700_000_000_000,
            ended_at_ms=1_700_000_099_000,
            total_steps=99,
            seat_bot_ids=seat_ids,
            scores=[25_000, 25_000, 25_000, 25_000],
            ranks_1based=[1, 1, 1, 1],
            payoffs_pt=[0, 0, 0, 0],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=b"BKR1-late-retry-v3",
        )
        assert rec3 == rec
        assert store1.get_match_bkr_bytes("m-crash-001") == bkr_v2
    finally:
        store1.close()


def test_room_startup_match_start_disconnect_does_not_leak_room_or_stuck_bots(tmp_path: Path) -> None:
    class FailingStartWebSocket:
        async def send_text(self, _data: str) -> None:
            raise RuntimeError("socket disconnected during match_start")

        async def send_bytes(self, _data: bytes) -> None:
            raise RuntimeError("socket disconnected during match_start")

    class HealthyJsonWebSocket:
        def __init__(self) -> None:
            self.sent: list[dict] = []

        async def send_text(self, data: str) -> None:
            self.sent.append(json.loads(data))

        async def send_bytes(self, _data: bytes) -> None:
            pass

    async def _scenario() -> None:
        store = ArenaStore(tmp_path / "arena_startup")
        try:
            cfg = ArenaServerConfig(
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                base_turn_ms=20,
                bank_ms=10,
            )
            coord = ArenaCoordinator(store, cfg)
            p_fail, _ = store.register_bot("DropOnStart", protocol_hint="json")
            p_ok, _ = store.register_bot("HealthyBot", protocol_hint="json")
            a1 = store.get_bot("anchor-fast-shanten")
            a2 = store.get_bot("anchor-tsumogiri")
            assert a1 is not None and a2 is not None

            conn_fail = RemoteBotConnection(
                profile=p_fail, wire_mode="json", ws=FailingStartWebSocket(), auto_queue=False
            )
            ws_ok = HealthyJsonWebSocket()
            conn_ok = RemoteBotConnection(
                profile=p_ok, wire_mode="json", ws=ws_ok, auto_queue=False
            )
            await coord.attach_connection(conn_fail)
            await coord.attach_connection(conn_ok)

            mid = await coord.spawn_room([p_fail, p_ok, a1, a2], seed_hex="0000000000000007")
            assert mid in coord.room_tasks
            task = coord.room_tasks[mid]
            await asyncio.wait_for(task, timeout=15.0)

            assert mid not in coord.active_rooms
            assert mid not in coord.room_tasks
            assert conn_fail.closed is True
            assert conn_fail.active_match_id is None
            assert conn_ok.active_match_id is None
            assert conn_ok.active_seat is None
            types_seen = [m["type"] for m in ws_ok.sent]
            assert "match_start" in types_seen
            assert "match_end" in types_seen
        finally:
            store.close()

    asyncio.run(_scenario())


def test_gateway_bap1_exchange_binds_connection_to_own_seat(tmp_path: Path) -> None:
    class ScriptedBinaryWS:
        def __init__(self) -> None:
            self.sent_bytes: list[bytes] = []

        async def send_bytes(self, data: bytes) -> None:
            self.sent_bytes.append(data)

        async def send_text(self, _data: str) -> None:
            pass

    async def _scenario() -> None:
        store = ArenaStore(tmp_path / "arena_bap1_bind")
        try:
            coord = ArenaCoordinator(store, ArenaServerConfig(mode="yonma", round_mode="single"))
            p1, _ = store.register_bot("SpooferBap", protocol_hint="bap1")
            p2, _ = store.register_bot("HonestBap", protocol_hint="bap1")
            a0 = store.get_bot("anchor-fast-shanten")
            a3 = store.get_bot("anchor-tsumogiri")
            assert a0 is not None and a3 is not None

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

            game = ba.ArenaGame(
                mode="yonma",
                round_mode="single",
                seed_hex="0000000000000042",
                rule="tenhou",
                wall=wall,
                match_id="m-bind-test",
            )
            # Seat 0 discards 1s (tid 72) -> seats 1, 2, 3 enter WaitResponse with legal Ron
            c_disc = next(c for c in game.candidates(0) if c["kind"] == "Discard" and c["tileId"] == 72)
            assert game.submit(0, 0, c_disc["id"])["accepted"] is True
            assert game.active_seats == [1, 2, 3]
            rev = game.revision

            room = ActiveRoomState(
                match_id="m-bind-test",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="0000000000000042",
                started_at_ms=1000,
                game=game,
                seat_profiles=[a0, p1, p2, a3],
                bank_remaining_ms=[5000, 5000, 5000, 5000],
                timeouts=[0, 0, 0, 0],
            )
            ws1 = ScriptedBinaryWS()
            conn1 = RemoteBotConnection(
                profile=p1,
                wire_mode="bap1",
                ws=ws1,
                auto_queue=False,
                active_match_id="m-bind-test",
                active_seat=1,
            )

            # Seat 1 replies with a BAPA forged for seat 2!
            s2_view = BinaryDecisionView.from_bytes(game.binary_decision_request(2))
            forged_s2_pass = encode_binary_action("m-bind-test", rev, 2, s2_view.default_idx)

            async def _deliver_forged() -> None:
                while conn1.pending_reply is None:
                    await asyncio.sleep(0.001)
                conn1.pending_reply.set_result(forged_s2_pass)

            await asyncio.gather(
                coord._exchange_bap1(room, conn1, 1, rev, deadline_ms=5000, budget_ms=1000),
                _deliver_forged(),
            )

            # Seat 1 received a rejected BAPR (`invalid-seat`) and only seat 1 fell back to timeout;
            # seat 2 was NOT forged and remains active!
            rcpt = decode_binary_receipt(ws1.sent_bytes[-1])
            assert not rcpt.accepted and rcpt.seat == 1 and rcpt.reason == "invalid-seat"
            assert game.active_seats == [2, 3]
        finally:
            store.close()

    asyncio.run(_scenario())


def test_gateway_bap1_late_stale_revision_does_not_force_timeout_on_current_turn(
    tmp_path: Path,
) -> None:
    class RecordingBinaryWS:
        def __init__(self) -> None:
            self.sent_bytes: list[bytes] = []

        async def send_bytes(self, data: bytes) -> None:
            self.sent_bytes.append(data)

        async def send_text(self, _data: str) -> None:
            pass

    async def _scenario() -> None:
        store = ArenaStore(tmp_path / "arena_bap1_stale")
        try:
            coord = ArenaCoordinator(store, ArenaServerConfig(mode="yonma", round_mode="single"))
            p_active, _ = store.register_bot("SlowNetworkBot", protocol_hint="bap1")
            anchors = [
                store.get_bot("anchor-fast-shanten"),
                store.get_bot("anchor-shanten-dama"),
                store.get_bot("anchor-tsumogiri"),
            ]
            assert all(a is not None for a in anchors)

            game = ba.ArenaGame(
                mode="yonma",
                round_mode="single",
                seed_hex="0000000000000042",
                rule="tenhou",
                match_id="m-stale-test",
            )
            # Advance at least 1 revision so rev >= 1 and we reach a WaitAct turn with >= 2 distinct Discard candidates
            game.apply_timeout(0)
            while True:
                snap = game.snapshot()
                if not snap["responseWindow"] and len(game.active_seats) == 1:
                    s0 = game.active_seats[0]
                    discs = [c for c in game.candidates(s0) if c["kind"] == "Discard"]
                    if len({c["tileId"] for c in discs}) >= 2:
                        break
                for s in list(game.active_seats):
                    game.apply_timeout(s)

            seat = game.active_seats[0]
            rev = game.revision
            assert rev >= 1

            seat_profiles = [anchors[0], anchors[1], anchors[2], anchors[0]]
            seat_profiles[seat] = p_active
            room = ActiveRoomState(
                match_id="m-stale-test",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="0000000000000042",
                started_at_ms=1000,
                game=game,
                seat_profiles=seat_profiles,
                bank_remaining_ms=[5000, 5000, 5000, 5000],
                timeouts=[0, 0, 0, 0],
            )
            ws = RecordingBinaryWS()
            conn = RemoteBotConnection(
                profile=p_active,
                wire_mode="bap1",
                ws=ws,
                auto_queue=False,
                active_match_id="m-stale-test",
                active_seat=seat,
            )

            view = BinaryDecisionView.from_bytes(game.binary_decision_request(seat))
            default_tid = int(view.candidates[view.default_idx]["tile_id"])
            # Pick a Discard candidate with a strictly different tile_id from default_idx!
            non_default_cand = next(
                c
                for c in view.candidates
                if int(c["kind_code"]) == 0
                and int(c["candidate_idx"]) != view.default_idx
                and int(c["tile_id"]) != default_tid
            )
            chosen_idx = int(non_default_cand["candidate_idx"])
            chosen_tid = int(non_default_cand["tile_id"])

            late_pkt = encode_binary_action("m-stale-test", rev - 1, seat, 0)
            valid_pkt = view.encode_reply(chosen_idx)

            async def _deliver_late_then_valid() -> None:
                while not conn.accepting_replies:
                    await asyncio.sleep(0.001)
                # Deliver late prior-revision reply and current-revision reply back-to-back!
                conn.deliver_reply(late_pkt)
                conn.deliver_reply(valid_pkt)

            await asyncio.gather(
                coord._exchange_bap1(room, conn, seat, rev, deadline_ms=5000, budget_ms=1000),
                _deliver_late_then_valid(),
            )

            # Should have sent: BAP1 decision, BAPR(stale-revision), BAPR(accepted)!
            receipts = [decode_binary_receipt(b) for b in ws.sent_bytes if b[:4] == b"BAPR"]
            assert len(receipts) == 2
            assert not receipts[0].accepted and receipts[0].reason == "stale-revision"
            assert receipts[1].accepted and receipts[1].current_revision == rev + 1
            assert game.revision == rev + 1
            # Verify the discarded tile is the bot's non-default choice, not default timeout!
            last_disc = game.snapshot()["lastDiscard"]
            assert last_disc is not None and last_disc["tileId"] == chosen_tid
        finally:
            store.close()

    asyncio.run(_scenario())


def test_sanma_cli_and_server_config_default_to_sanma_tenhou_35000(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ARENA_RULE", raising=False)
    monkeypatch.delenv("ARENA_MODE", raising=False)

    args_sanma = build_parser().parse_args(["--mode", "sanma"])
    cfg_sanma = config_from_args(args_sanma)
    assert cfg_sanma.mode == "sanma"
    assert cfg_sanma.rule_preset == "sanma_tenhou"

    args_yonma = build_parser().parse_args([])
    cfg_yonma = config_from_args(args_yonma)
    assert cfg_yonma.mode == "yonma"
    assert cfg_yonma.rule_preset == "tenhou"

    assert ArenaServerConfig(mode="sanma").rule_preset == "sanma_tenhou"
    assert ArenaServerConfig(mode="sanma", rule_preset="sanma_majsoul").rule_preset == "sanma_majsoul"

    # Verify docker-compose.yml leaves ARENA_RULE empty so switching only ARENA_MODE=sanma picks sanma_tenhou
    compose_text = (Path(__file__).resolve().parent.parent / "docker-compose.yml").read_text(
        encoding="utf-8"
    )
    assert 'ARENA_RULE: ""' in compose_text
    monkeypatch.setenv("ARENA_MODE", "sanma")
    monkeypatch.setenv("ARENA_RULE", "")
    cfg_compose_sanma = config_from_args(build_parser().parse_args([]))
    assert cfg_compose_sanma.mode == "sanma"
    assert cfg_compose_sanma.rule_preset == "sanma_tenhou"

    # Verify headless server does not mount static WebUI assets
    assert not hasattr(create_arena_app(data_dir=tmp_path / "headless_chk").state, "static_dir")

    # Spawning a sanma room with default rule starts all 3 seats at 35,000 points
    async def _check_room() -> None:
        store = ArenaStore(tmp_path / "arena_sanma")
        try:
            coord = ArenaCoordinator(store, ArenaServerConfig(mode="sanma", round_mode="single"))
            anchors = [
                store.get_bot("anchor-fast-shanten"),
                store.get_bot("anchor-shanten-dama"),
                store.get_bot("anchor-tsumogiri"),
            ]
            assert all(a is not None for a in anchors)
            mid = await coord.spawn_room(anchors, seed_hex="0000000000000011")
            room = coord.active_rooms[mid]
            assert room.rule_preset == "sanma_tenhou"
            assert [p["score"] for p in room.game.snapshot()["players"]] == [35_000, 35_000, 35_000]
            await asyncio.wait_for(coord.room_tasks[mid], timeout=15.0)
        finally:
            store.close()

    asyncio.run(_check_room())


def test_mjai_single_event_react_receives_terminal_events_and_shares_reach_timer(
    tmp_path: Path,
) -> None:
    async def _scenario() -> None:
        port = _free_port()
        cfg = ArenaServerConfig(
            mode="yonma",
            round_mode="single",
            rule_preset="tenhou",
            base_turn_ms=1500,
            bank_ms=2000,
            anchor_fill_after_sec=0.05,
            allow_open_registration=True,
        )
        app = create_arena_app(data_dir=tmp_path / "arena_mjai_strict", config=cfg)
        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(uv_cfg)
        srv_task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)

        base_http = f"http://127.0.0.1:{port}"
        base_ws = f"ws://127.0.0.1:{port}"

        class StrictSingleLineMortalBot:
            def __init__(self) -> None:
                self.event_types: list[str] = []
                self.multiline_calls = 0

            def react(self, line: str) -> str:
                if "\n" in line.strip():
                    self.multiline_calls += 1
                ev = json.loads(line)
                t = str(ev.get("type", ""))
                self.event_types.append(t)
                if t == "tsumo" and ev.get("pai") not in (None, "?"):
                    return json.dumps(
                        {
                            "type": "dahai",
                            "actor": ev["actor"],
                            "pai": ev["pai"],
                            "tsumogiri": True,
                        }
                    )
                return '{"type":"none"}'

        try:
            async with httpx.AsyncClient(base_url=base_http, timeout=10.0) as http:
                reg = (
                    await http.post(
                        "/api/bots/register",
                        json={"name": "StrictMortalBot", "protocolHint": "mjai"},
                    )
                ).json()

            bot = StrictSingleLineMortalBot()
            done_cnt = await run_mjai_bot(
                f"{base_ws}/ws/mjai",
                reg["apiKey"],
                bot,
                max_matches=1,
            )
            assert done_cnt == 1
            assert bot.multiline_calls == 0, "Mortal .react() must receive exactly one event per call"
            assert any(t in ("hora", "ryukyoku") for t in bot.event_types), (
                f"MJAI bot missed terminal hora/ryukyoku event: {bot.event_types[-6:]}"
            )
            assert "end_kyoku" in bot.event_types, "MJAI bot missed end_kyoku"
            assert bot.event_types[-1] == "end_game", (
                f"MJAI bot must end with end_game, got {bot.event_types[-4:]}"
            )
        finally:
            server.should_exit = True
            await srv_task

        # Part 2: Verify reach + subsequent dahai share ONE turn budget (no double timing)
        store = ArenaStore(tmp_path / "arena_reach_clock")
        try:
            # Build a fixed wall where seat 0 starts tenpai and can declare Riichi on turn 0!
            # Seat 0 opening 13 tiles: 1..9m (0,4,8,12,16,20,24,28,32) + 123p (36,40,44) + 5s (88);
            # draws 6s (92) on turn 0 -> tenpai after discarding 6s or 5s -> Riichi legal!
            s0 = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 88]
            used = set(s0) | {92}
            others = [t for t in range(136) if t not in used]
            hands = [s0, others[0:13], others[13:26], others[26:39]]
            wall: list[int] = []
            for start, end in ((0, 4), (4, 8), (8, 12), (12, 13)):
                for h in hands:
                    wall.extend(h[start:end])
            wall.append(92)  # seat 0 initial draw
            used2 = set(wall)
            wall.extend(t for t in range(136) if t not in used2)

            prof, _ = store.register_bot("SlowReachMjai", protocol_hint="mjai")
            cfg_clock = ArenaServerConfig(
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                base_turn_ms=140,
                bank_ms=0,
            )
            coord = ArenaCoordinator(store, cfg_clock)
            game = ba.ArenaGame(
                mode="yonma",
                round_mode="single",
                seed_hex="000000000000002a",
                rule="tenhou",
                wall=wall,
                match_id="reach-timer-room",
            )
            assert any(c["kind"] == "RiichiDiscard" for c in game.decision_request(0)["candidates"])

            class SlowReachWs:
                def __init__(self) -> None:
                    self.sent: list[dict] = []
                    self.conn: RemoteBotConnection | None = None

                async def send_text(self, data: str) -> None:
                    msg = json.loads(data)
                    self.sent.append(msg)
                    assert self.conn is not None
                    if len(self.sent) == 1:
                        # Sleep 90ms (< 140ms) then declare reach
                        async def _reply_reach() -> None:
                            await asyncio.sleep(0.09)
                            self.conn.deliver_reply('{"type":"reach","actor":0}')

                        asyncio.create_task(_reply_reach())
                    elif len(self.sent) == 2:
                        # Sleep another 90ms (total 180ms > 140ms budget!) before dahai
                        async def _reply_dahai() -> None:
                            await asyncio.sleep(0.09)
                            self.conn.deliver_reply(
                                '{"type":"dahai","actor":0,"pai":"6s","tsumogiri":true}'
                            )

                        asyncio.create_task(_reply_dahai())

            ws = SlowReachWs()
            conn = RemoteBotConnection(
                profile=prof,
                wire_mode="mjai",
                ws=ws,
                active_match_id="reach-timer-room",
                active_seat=0,
            )
            ws.conn = conn
            coord.connections[prof.bot_id] = conn
            room = ActiveRoomState(
                match_id="reach-timer-room",
                mode="yonma",
                round_mode="single",
                rule_preset="tenhou",
                seed_hex="000000000000002a",
                started_at_ms=0,
                game=game,
                seat_profiles=[
                    prof,
                    store.get_bot("anchor-tsumogiri"),
                    store.get_bot("anchor-tsumogiri"),
                    store.get_bot("anchor-tsumogiri"),
                ],
                bank_remaining_ms=[0, 0, 0, 0],
                timeouts=[0, 0, 0, 0],
            )
            await coord._prompt_and_commit_seat(room, 0, 0)
            # Total 180ms exceeded single 140ms turn budget -> must time out!
            assert room.timeouts[0] == 1
            assert len(ws.sent) == 2
        finally:
            store.close()

    asyncio.run(_scenario())


def test_sdk_uses_bearer_header_not_url_query_and_never_leaks_key_to_uvicorn_logs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    async def _scenario() -> None:
        port = _free_port()
        cfg = ArenaServerConfig(
            mode="yonma",
            round_mode="single",
            rule_preset="tenhou",
            base_turn_ms=1500,
            bank_ms=2000,
            anchor_fill_after_sec=0.05,
            allow_open_registration=True,
        )
        app = create_arena_app(data_dir=tmp_path / "arena_bearer_logs", config=cfg)

        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info")
        server = uvicorn.Server(uv_cfg)
        srv_task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)

        base_http = f"http://127.0.0.1:{port}"
        base_ws = f"ws://127.0.0.1:{port}"
        try:
            async with httpx.AsyncClient(base_url=base_http, timeout=10.0) as http:
                reg_bap = (
                    await http.post(
                        "/api/bots/register",
                        json={"name": "BearerBapBot", "protocolHint": "bap1"},
                    )
                ).json()
                reg_mjai = (
                    await http.post(
                        "/api/bots/register",
                        json={"name": "BearerMjaiBot", "protocolHint": "mjai"},
                    )
                ).json()

            bap_key = reg_bap["apiKey"]
            mjai_key = reg_mjai["apiKey"]

            class _QuietMjai:
                def react(self, line: str) -> str:
                    ev = json.loads(line)
                    if ev.get("type") == "tsumo" and ev.get("pai") not in (None, "?"):
                        return json.dumps(
                            {
                                "type": "dahai",
                                "actor": ev["actor"],
                                "pai": ev["pai"],
                                "tsumogiri": True,
                            }
                        )
                    return '{"type":"none"}'

            bap_rcpts, mjai_cnt = await asyncio.gather(
                run_bap1_bot(f"{base_ws}/ws/bap1", bap_key, lambda v: v.default_idx, max_matches=1),
                run_mjai_bot(f"{base_ws}/ws/mjai", mjai_key, _QuietMjai(), max_matches=1),
            )
            assert len(bap_rcpts) >= 1 and all(r.accepted for r in bap_rcpts)
            assert mjai_cnt == 1
        finally:
            server.should_exit = True
            await srv_task

        captured = capsys.readouterr()
        combined_logs = captured.out + "\n" + captured.err
        assert "/ws/bap1?auto_queue=false" in combined_logs
        assert "/ws/mjai?auto_queue=false" in combined_logs
        assert bap_key not in combined_logs, "BAP1 API key leaked into Uvicorn INFO logs!"
        assert mjai_key not in combined_logs, "MJAI API key leaked into Uvicorn INFO logs!"
        assert "token=" not in combined_logs, "Query token parameter leaked into Uvicorn logs!"

    asyncio.run(_scenario())


def test_leaderboard_marks_zero_game_bots_unranked_without_official_rank(tmp_path: Path) -> None:
    async def _scenario() -> None:
        port = _free_port()
        app = create_arena_app(
            data_dir=tmp_path / "arena_unranked",
            config=ArenaServerConfig(allow_open_registration=True),
        )
        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(uv_cfg)
        srv_task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)

        try:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=10.0) as http:
                for i in range(4):
                    resp = await http.post(
                        "/api/bots/register",
                        json={"name": f"FreshBot-{i}", "protocolHint": "bap1"},
                    )
                    assert resp.status_code == 200

                # Before any match completes: profiles are preserved, none are ranked or given a rank number
                lb_all = (await http.get("/api/leaderboard")).json()["bots"]
                assert len(lb_all) == 7  # 3 built-in anchors + 4 registered
                for row in lb_all:
                    assert row["games"] == 0
                    assert row["ranked"] is False
                    assert row["rank"] is None

                lb_ranked_only = (
                    await http.get("/api/leaderboard", params={"include_unranked": "false"})
                ).json()["bots"]
                assert lb_ranked_only == []

                # Record one finished match for FreshBot-0 (even if its rating drops below 1500!)
                store: ArenaStore = app.state.store
                b0 = next(r for r in lb_all if r["name"] == "FreshBot-0")
                store.record_finished_match(
                    match_id="rank-check-m1",
                    mode="yonma",
                    round_mode="south",
                    rule_preset="tenhou",
                    seed_hex="0000000000000001",
                    started_at_ms=1000,
                    ended_at_ms=2000,
                    total_steps=50,
                    seat_bot_ids=[
                        b0["botId"],
                        "anchor-fast-shanten",
                        "anchor-shanten-dama",
                        "anchor-tsumogiri",
                    ],
                    scores=[10_000, 40_000, 30_000, 20_000],
                    ranks_1based=[4, 1, 2, 3],
                    payoffs_pt=[-40_000, 50_000, 10_000, -20_000],
                    seat_timeouts=[0, 0, 0, 0],
                    bkr_bytes=b"BKR1-RANK-CHECK",
                )

                lb_after = (await http.get("/api/leaderboard")).json()["bots"]
                ranked_rows = [r for r in lb_after if r["ranked"]]
                unranked_rows = [r for r in lb_after if not r["ranked"]]
                assert len(ranked_rows) == 4 and len(unranked_rows) == 3
                # All ranked bots MUST precede all unranked bots and receive 1..4 ranks
                assert lb_after[:4] == ranked_rows
                assert [r["rank"] for r in ranked_rows] == [1, 2, 3, 4]
                assert all(r["rank"] is None for r in unranked_rows)
                assert any(r["name"] == "FreshBot-0" and r["mu"] < 25.0 and r["ordinal"] < 0.0 for r in ranked_rows)

                # Headless root endpoint exposes JSON service metadata (no WebUI HTML)
                dash_meta = (await http.get("/")).json()
                assert dash_meta["headless"] is True and dash_meta["ratingSystem"] == "openskill-plackett-luce"
        finally:
            server.should_exit = True
            await srv_task

    asyncio.run(_scenario())


def test_packaging_includes_upstream_apache2_license_and_notice() -> None:
    root = Path(__file__).resolve().parent.parent
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = "AGPL-3.0-or-later"' in pyproject
    assert '"LICENSES/Apache-2.0.txt"' in pyproject
    assert '"NOTICE"' in pyproject
    assert '"uvicorn>=0.35.0"' in pyproject
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    assert '"uvicorn>=0.35.0"' in dockerfile
    assert (root / "LICENSE").is_file()
    apache_text = (root / "LICENSES" / "Apache-2.0.txt").read_text(encoding="utf-8")
    assert "Apache License" in apache_text and "Version 2.0, January 2004" in apache_text
    notice_text = (root / "NOTICE").read_text(encoding="utf-8")
    assert "RiichiEnv" in notice_text and "Apache License, Version 2.0" in notice_text

    from bakkai_arena.server.cli import resolve_ws_backend
    assert resolve_ws_backend() == "websockets-sansio"


def test_match_summary_pt_units_match_leaderboard_and_bap1_infinite_mode_bounds_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Per-match seat records preserve legacy raw `payoffPt` while adding converted `pt` matching `totalPt`
    store = ArenaStore(tmp_path / "arena_pt_units")
    try:
        prof, _ = store.register_bot("UnitCheckBot", protocol_hint="bap1")
        raw_series = (50_000, 41_000, 25_000)
        for idx, raw_pt in enumerate(raw_series):
            summary = store.record_finished_match(
                match_id=f"unit-m{idx}",
                mode="yonma",
                round_mode="south",
                rule_preset="tenhou",
                seed_hex=f"{idx + 1:016x}",
                started_at_ms=1000 + idx * 10,
                ended_at_ms=2000 + idx * 10,
                total_steps=40,
                seat_bot_ids=[
                    prof.bot_id,
                    "anchor-fast-shanten",
                    "anchor-shanten-dama",
                    "anchor-tsumogiri",
                ],
                scores=[45_000, 25_000, 20_000, 10_000],
                ranks_1based=[1, 2, 3, 4],
                payoffs_pt=[raw_pt, 0, -raw_pt // 2, -(raw_pt - raw_pt // 2)],
                seat_timeouts=[0, 0, 0, 0],
                bkr_bytes=f"BKR1-UNIT-{idx}".encode(),
            )
            assert summary["ptUnit"] == "pt" and summary["ptScale"] == 1000
            s0 = summary["seats"][0]
            assert s0["payoffPt"] == raw_pt
            assert s0["payoffRawPoints"] == raw_pt
            assert s0["payoffPtUnit"] == "raw_points"
            assert s0["pt"] == pytest.approx(raw_pt / 1000.0)
            assert s0["ptUnit"] == "pt" and s0["ptScale"] == 1000

        recent = store.list_recent_matches(limit=10)
        assert len(recent) == 3
        sum_match_pt = sum(m["seats"][0]["pt"] for m in recent)
        sum_match_raw = sum(m["seats"][0]["payoffPt"] for m in recent)
        bot_dict = store.get_bot(prof.bot_id).to_dict()
        assert sum_match_raw == 116_000
        assert sum_match_pt == pytest.approx(116.0)
        assert bot_dict["totalPt"] == pytest.approx(116.0)
        assert bot_dict["totalRawPoints"] == pytest.approx(116_000.0)

        # Backfill compatibility: legacy DB rows containing only `payoffPt` normalize cleanly on read
        legacy_seat = store._normalize_seat_record({"seat": 0, "payoffPt": 81_000})
        assert legacy_seat["payoffPt"] == 81_000
        assert legacy_seat["payoffRawPoints"] == 81_000
        assert legacy_seat["pt"] == pytest.approx(81.0)
        assert legacy_seat["ptUnit"] == "pt"
    finally:
        store.close()

    # 2. run_bap1_bot in infinite mode (`max_matches=None`) does not accumulate receipts across matches
    game = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="000000000000002a", match_id="r1")
    pkt0 = game.binary_decision_request(0)
    assert pkt0 is not None
    v0 = BinaryDecisionView.from_bytes(pkt0)
    sample_rcpt_bytes = game.submit_binary(v0.encode_reply(v0.default_idx))

    class _FakeWs:
        def __init__(self, frames: list[bytes | str]) -> None:
            self._frames = list(frames)
            self.sent: list[bytes | str] = []

        async def __aenter__(self) -> "_FakeWs":
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

        async def send(self, data: bytes | str) -> None:
            self.sent.append(data)

        async def recv(self) -> bytes | str:
            if not self._frames:
                raise StopAsyncIteration
            return self._frames.pop(0)

    # 3 matches with 4, 5, and 2 receipts respectively
    three_match_frames: list[bytes | str] = (
        [sample_rcpt_bytes] * 4
        + [json.dumps({"type": "match_end", "summary": {"matchId": "m1"}})]
        + [sample_rcpt_bytes] * 5
        + [json.dumps({"type": "match_end", "summary": {"matchId": "m2"}})]
        + [sample_rcpt_bytes] * 2
        + [json.dumps({"type": "match_end", "summary": {"matchId": "m3"}})]
    )

    async def _check_bap1_memory() -> None:
        import inspect
        import websockets

        # Case A: max_matches=None, no on_receipt -> retains ONLY the latest match (4, then 5, then 2 — never 11!)
        fake_ws_a = _FakeWs(three_match_frames)
        monkeypatch.setattr(websockets, "connect", lambda *a, **kw: fake_ws_a)
        seen_matches_a: list[tuple[str, int]] = []

        def _record_a(m: dict) -> None:
            caller_receipts = inspect.currentframe().f_back.f_locals["receipts"]
            seen_matches_a.append((m["summary"]["matchId"], len(caller_receipts)))

        with pytest.raises(StopAsyncIteration):
            await run_bap1_bot(
                "ws://127.0.0.1/ws/bap1",
                "dummy-key",
                lambda v: v.default_idx,
                max_matches=None,
                on_match_end=_record_a,
            )
        assert seen_matches_a == [("m1", 4), ("m2", 5), ("m3", 2)]

        # Case B: max_matches=None with on_receipt -> streams all 11 receipts with 0 retained in list
        streamed: list = []
        retained_b: list[int] = []
        fake_ws_b = _FakeWs(three_match_frames)
        monkeypatch.setattr(websockets, "connect", lambda *a, **kw: fake_ws_b)

        def _record_b(_m: dict) -> None:
            retained_b.append(len(inspect.currentframe().f_back.f_locals["receipts"]))

        with pytest.raises(StopAsyncIteration):
            await run_bap1_bot(
                "ws://127.0.0.1/ws/bap1",
                "dummy-key",
                lambda v: v.default_idx,
                max_matches=None,
                on_receipt=streamed.append,
                on_match_end=_record_b,
            )
        assert len(streamed) == 11
        assert retained_b == [0, 0, 0]

        # Case C: max_matches=2 (finite) -> returns all 4 + 5 = 9 receipts across both matches
        fake_ws_c = _FakeWs(three_match_frames)
        monkeypatch.setattr(websockets, "connect", lambda *a, **kw: fake_ws_c)
        finite_rcpts = await run_bap1_bot(
            "ws://127.0.0.1/ws/bap1",
            "dummy-key",
            lambda v: v.default_idx,
            max_matches=2,
        )
        assert len(finite_rcpts) == 9

        # Case D: uvicorn fallback when websockets-sansio is absent from WS_PROTOCOLS
        import uvicorn.config
        monkeypatch.setattr(uvicorn.config, "WS_PROTOCOLS", {"websockets": "legacy"})
        from bakkai_arena.server.cli import resolve_ws_backend
        assert resolve_ws_backend() == "websockets"

    asyncio.run(_check_bap1_memory())


def test_account_auth_subpath_quota_and_key_rotation(tmp_path: Path) -> None:
    """When `require_account=True`, bots require a signed-in user account first, respect per-user
    bot quotas, support owner-only API key rotation, and work cleanly under a reverse-proxy `root_path`.
    """
    from fastapi.testclient import TestClient

    cfg = ArenaServerConfig(
        mode="yonma",
        round_mode="south",
        rule_preset="tenhou",
        root_path="/arena",
        require_account=True,
        max_bots_per_user=2,
    )
    app = create_arena_app(data_dir=tmp_path / "acct_data", config=cfg)

    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["requireAccount"] is True
        assert st["rootPath"] == "/arena"
        assert st["maxBotsPerUser"] == 2

        # Headless root endpoint exposes rootPath and requireAccount metadata as JSON
        root_meta = client.get("/").json()
        assert root_meta["rootPath"] == "/arena" and root_meta["requireAccount"] is True

        # Anonymous bot creation must be rejected when require_account=True
        anon = client.post("/api/bots/register", json={"name": "AnonBot", "protocolHint": "bap1"})
        assert anon.status_code == 401

        # Register account #1 (sets HttpOnly session cookie scoped to /arena)
        r_reg = client.post(
            "/api/auth/register",
            json={"username": "TeamAlpha", "password": "correct-horse-battery"},
        )
        assert r_reg.status_code == 200, r_reg.text
        reg_data = r_reg.json()
        assert reg_data["user"]["username"] == "TeamAlpha"
        tok1 = reg_data["sessionToken"]
        assert tok1.startswith("bks_")
        set_cookie = r_reg.headers.get("set-cookie", "")
        assert "HttpOnly" in set_cookie and "Path=/arena" in set_cookie

        # Duplicate username (case-insensitive) rejected with 409
        dup = client.post(
            "/api/auth/register",
            json={"username": "teamalpha", "password": "another-password-123"},
        )
        assert dup.status_code == 409

        # Wrong password rejected with 401
        bad_login = client.post(
            "/api/auth/login",
            json={"username": "TeamAlpha", "password": "wrong-password-123"},
        )
        assert bad_login.status_code == 401

        # Create 2 bots using Bearer session token -> allowed, endpoints prefixed with /arena
        hdr1 = {"Authorization": f"Bearer {tok1}"}
        b1 = client.post(
            "/api/bots/register",
            headers=hdr1,
            json={"name": "AlphaBot-1", "protocolHint": "bap1"},
        )
        assert b1.status_code == 200, b1.text
        b1_data = b1.json()
        assert b1_data["endpoints"]["bap1"] == "/arena/ws/bap1"
        assert b1_data["endpoints"]["mjai"] == "/arena/ws/mjai"
        assert b1_data["bot"]["ownerUserId"] == reg_data["user"]["userId"]
        old_key = b1_data["apiKey"]
        bot1_id = b1_data["bot"]["botId"]

        b2 = client.post(
            "/api/bots/register",
            headers=hdr1,
            json={"name": "AlphaBot-2", "protocolHint": "mjai", "modeHint": "sanma"},
        )
        assert b2.status_code == 200

        # 3rd bot exceeds max_bots_per_user=2 -> 409
        b3 = client.post(
            "/api/bots/register",
            headers=hdr1,
            json={"name": "AlphaBot-3", "protocolHint": "bap1"},
        )
        assert b3.status_code == 409

        # /api/auth/me lists the 2 owned bots
        me1 = client.get("/api/auth/me", headers=hdr1).json()
        assert me1["authenticated"] is True
        assert len(me1["bots"]) == 2

        # Register account #2; must NOT be able to rotate account #1's bot key -> 403
        r_reg2 = client.post(
            "/api/auth/register",
            json={"username": "TeamBeta", "password": "beta-password-999"},
        )
        assert r_reg2.status_code == 200
        hdr2 = {"Authorization": f"Bearer {r_reg2.json()['sessionToken']}"}
        forbid = client.post(f"/api/bots/{bot1_id}/rotate-key", headers=hdr2)
        assert forbid.status_code == 403

        # Account #1 rotates its own bot key -> old key invalid, new key valid
        rot = client.post(f"/api/bots/{bot1_id}/rotate-key", headers=hdr1)
        assert rot.status_code == 200
        new_key = rot.json()["apiKey"]
        assert new_key != old_key
        assert app.state.store.authenticate_bot(old_key) is None
        assert app.state.store.authenticate_bot(new_key) is not None

        # Logout revokes session token
        lo = client.post("/api/auth/logout", headers=hdr1)
        assert lo.status_code == 200
        assert client.get("/api/auth/me", headers=hdr1).json()["authenticated"] is False
        assert (
            client.post(
                "/api/bots/register",
                headers=hdr1,
                json={"name": "AfterLogoutBot", "protocolHint": "bap1"},
            ).status_code
            == 401
        )


def test_dual_yonma_and_sanma_arenas_and_openskill_ratings(tmp_path: Path) -> None:
    """One server concurrently operates completely separate Yonma (4P) and Sanma (3P) arenas
    with independent OpenSkill (Plackett-Luce) ratings, leaderboards, queues, replays, and UI.
    """
    from fastapi.testclient import TestClient
    from bakkai_arena.server.openskill import MU_DEFAULT, SIGMA_DEFAULT, OpenSkillRating, rate_ffa

    # 1. OpenSkill Plackett-Luce mathematical invariants (4P, 3P, ties, pinned anchor)
    r4 = rate_ffa([OpenSkillRating() for _ in range(4)], [1, 2, 3, 4])
    assert r4[0].mu > r4[1].mu > MU_DEFAULT > r4[2].mu > r4[3].mu
    assert abs(sum(r.mu - MU_DEFAULT for r in r4)) < 1e-10
    assert all(r.sigma < SIGMA_DEFAULT for r in r4)

    r4_tie = rate_ffa([OpenSkillRating() for _ in range(4)], [1, 2, 2, 4])
    assert abs(r4_tie[1].mu - r4_tie[2].mu) < 1e-10 and r4_tie[1].mu > MU_DEFAULT
    assert abs(sum(r.mu - MU_DEFAULT for r in r4_tie)) < 1e-10

    r4_all_tie = rate_ffa([OpenSkillRating() for _ in range(4)], [1, 1, 1, 1])
    assert all(abs(r.mu - MU_DEFAULT) < 1e-10 for r in r4_all_tie)

    r3 = rate_ffa([OpenSkillRating() for _ in range(3)], [1, 2, 3])
    assert r3[0].mu > r3[1].mu > MU_DEFAULT > r3[2].mu
    assert abs(sum(r.mu - MU_DEFAULT for r in r3)) < 1e-10

    # 2. Separate Yonma & Sanma APIs, leaderboards, matches, and static assets
    cfg = ArenaServerConfig(
        mode="yonma",
        round_mode="single",
        yonma_rule_preset="tenhou",
        sanma_rule_preset="sanma_tenhou",
        anchor_fill_after_sec=0.05,
        allow_open_registration=True,
    )
    app = create_arena_app(data_dir=tmp_path / "dual_data", config=cfg)

    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["ratingSystem"] == "openskill-plackett-luce"
        assert st["arenas"]["yonma"]["seatCount"] == 4
        assert st["arenas"]["yonma"]["rulePreset"] == "tenhou"
        assert st["arenas"]["sanma"]["seatCount"] == 3
        assert st["arenas"]["sanma"]["rulePreset"] == "sanma_tenhou"

        # Headless server returns JSON metadata on / and does NOT serve WebUI static assets
        root_meta = client.get("/").json()
        assert root_meta["headless"] is True and root_meta["defaultMode"] == "yonma"
        assert client.get("/static/i18n.js").status_code == 404

        # Register 1 yonma-only bot, 1 sanma-only bot, and 1 dual-mode bot
        b_y = client.post("/api/bots/register", json={"name": "YonmaOnly", "modeHint": "yonma"}).json()["bot"]
        b_s = client.post("/api/bots/register", json={"name": "SanmaOnly", "modeHint": "sanma"}).json()["bot"]
        b_both = client.post("/api/bots/register", json={"name": "DualBot", "modeHint": "both"}).json()["bot"]

        y_names = {b["name"] for b in client.get("/api/leaderboard?mode=yonma").json()["bots"]}
        s_names = {b["name"] for b in client.get("/api/leaderboard?mode=sanma").json()["bots"]}
        assert "YonmaOnly" in y_names and "YonmaOnly" not in s_names
        assert "SanmaOnly" in s_names and "SanmaOnly" not in y_names
        assert "DualBot" in y_names and "DualBot" in s_names

        # Record 1 Yonma match (DualBot 1st) and 1 Sanma match (DualBot 3rd) -> completely isolated ratings!
        store: ArenaStore = app.state.store
        store.record_finished_match(
            match_id="dual-y-1",
            mode="yonma",
            round_mode="south",
            rule_preset="tenhou",
            seed_hex="0000000000000001",
            started_at_ms=1000,
            ended_at_ms=2000,
            total_steps=40,
            seat_bot_ids=[b_both["botId"], b_y["botId"], "anchor-fast-shanten", "anchor-tsumogiri"],
            scores=[45_000, 25_000, 20_000, 10_000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[45_000, 5_000, -15_000, -35_000],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=b"BKR1-DUAL-Y1",
        )
        store.record_finished_match(
            match_id="dual-s-1",
            mode="sanma",
            round_mode="south",
            rule_preset="sanma_tenhou",
            seed_hex="0000000000000002",
            started_at_ms=3000,
            ended_at_ms=4000,
            total_steps=30,
            seat_bot_ids=[b_both["botId"], b_s["botId"], "anchor-fast-shanten"],
            scores=[15_000, 55_000, 35_000],
            ranks_1based=[3, 1, 2],
            payoffs_pt=[-45_000, 45_000, 0],
            seat_timeouts=[0, 0, 0],
            bkr_bytes=b"BKR1-DUAL-S1",
        )

        lb_y = {b["name"]: b for b in client.get("/api/leaderboard?mode=yonma").json()["bots"]}
        lb_s = {b["name"]: b for b in client.get("/api/leaderboard?mode=sanma").json()["bots"]}
        # DualBot won in Yonma (mu > 25) and lost in Sanma (mu < 25), 1 game each!
        assert lb_y["DualBot"]["games"] == 1 and lb_y["DualBot"]["mu"] > 25.0
        assert lb_s["DualBot"]["games"] == 1 and lb_s["DualBot"]["mu"] < 25.0
        # Anchor-FastShanten floats independently via OpenSkill in both arenas
        assert lb_y["Anchor-FastShanten"]["pinnedRating"] is False
        assert lb_s["Anchor-FastShanten"]["pinnedRating"] is False
        assert lb_y["Anchor-FastShanten"]["games"] == 1 and lb_s["Anchor-FastShanten"]["games"] == 1
        assert (
            lb_y["Anchor-FastShanten"]["mu"] != 25.0
            or lb_y["Anchor-FastShanten"]["sigma"] != 2.5
        )
        assert (
            lb_s["Anchor-FastShanten"]["mu"] != 25.0
            or lb_s["Anchor-FastShanten"]["sigma"] != 2.5
        )
        # Match history strictly separated by mode
        y_matches = client.get("/api/matches?mode=yonma").json()["matches"]
        s_matches = client.get("/api/matches?mode=sanma").json()["matches"]
        assert [m["matchId"] for m in y_matches] == ["dual-y-1"]
        assert [m["matchId"] for m in s_matches] == ["dual-s-1"]


def test_oauth_github_google_x_pkce_login_and_account_linking(tmp_path: Path) -> None:
    """Verify GitHub, Google, and X OAuth 2.0 + PKCE sign-up/login, account linking,
    CSRF state-cookie checks, replay rejection, and passwordless account safety.
    """
    import base64
    from urllib.parse import parse_qs, urlparse

    from fastapi.testclient import TestClient

    from bakkai_arena.server.oauth import OAuthConfig, OAuthProviderConfig, code_challenge_s256

    # 1. Unconfigured OAuth providers report False and return 503 / 404 safely
    app_unconf = create_arena_app(
        data_dir=tmp_path / "oauth_unconf",
        config=ArenaServerConfig(oauth=OAuthConfig()),
    )
    with TestClient(app_unconf) as c_unconf:
        st = c_unconf.get("/api/status").json()
        assert st["oauthProviders"] == {"github": False, "google": False, "x": False}
        assert c_unconf.get("/api/auth/oauth/github/start", follow_redirects=False).status_code == 503
        assert c_unconf.get("/api/auth/oauth/unknown/start", follow_redirects=False).status_code == 404

    # 2. Full PKCE + CSRF + Token Exchange + Userinfo test for GitHub, Google, and X
    expected_challenges: dict[str, str] = {}
    active_identities: dict[str, dict[str, str]] = {
        "github": {"id": "gh-1001", "login": "OctoRiichi", "name": "Octo Riichi", "email": "octo@example.com"},
        "google": {"sub": "gg-2002", "name": "雀士太郎", "email": "riichi.pro@example.com"},
        "x": {"id": "x-3003", "username": "x_mahjong_ai", "name": "X Mahjong AI"},
    }

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://github.com/login/oauth/access_token":
            form = parse_qs(request.content.decode("utf-8"))
            code = form["code"][0]
            verifier = form["code_verifier"][0]
            assert code_challenge_s256(verifier) == expected_challenges[code]
            assert form["client_id"][0] == "gh-cid" and form["client_secret"][0] == "gh-sec"
            assert form["redirect_uri"][0] == "https://arena.example.com/arena/api/auth/oauth/github/callback"
            return httpx.Response(200, json={"access_token": "tok-gh-1", "token_type": "bearer"})
        if url == "https://api.github.com/user":
            assert request.headers["authorization"] == "Bearer tok-gh-1"
            g = active_identities["github"]
            return httpx.Response(200, json={"id": g["id"], "login": g["login"], "name": g["name"], "email": g["email"]})
        if url == "https://oauth2.googleapis.com/token":
            form = parse_qs(request.content.decode("utf-8"))
            code = form["code"][0]
            verifier = form["code_verifier"][0]
            assert code_challenge_s256(verifier) == expected_challenges[code]
            assert form["client_id"][0] == "gg-cid" and form["client_secret"][0] == "gg-sec"
            assert form["grant_type"][0] == "authorization_code"
            assert form["redirect_uri"][0] == "https://arena.example.com/arena/api/auth/oauth/google/callback"
            return httpx.Response(200, json={"access_token": "tok-gg-1", "token_type": "Bearer"})
        if url == "https://openidconnect.googleapis.com/v1/userinfo":
            assert request.headers["authorization"] == "Bearer tok-gg-1"
            g = active_identities["google"]
            return httpx.Response(200, json={"sub": g["sub"], "name": g["name"], "email": g["email"]})
        if url == "https://api.x.com/2/oauth2/token":
            form = parse_qs(request.content.decode("utf-8"))
            code = form["code"][0]
            verifier = form["code_verifier"][0]
            assert code_challenge_s256(verifier) == expected_challenges[code]
            expected_basic = base64.b64encode(b"x-cid:x-sec").decode("ascii")
            assert request.headers["authorization"] == f"Basic {expected_basic}"
            assert form["redirect_uri"][0] == "https://arena.example.com/arena/api/auth/oauth/x/callback"
            return httpx.Response(200, json={"access_token": "tok-x-1", "token_type": "bearer"})
        if url.startswith("https://api.x.com/2/users/me"):
            assert request.headers["authorization"] == "Bearer tok-x-1"
            x = active_identities["x"]
            return httpx.Response(200, json={"data": {"id": x["id"], "username": x["username"], "name": x["name"]}})
        return httpx.Response(404, json={"error": "unexpected_url", "url": url})

    oauth_cfg = OAuthConfig(
        github=OAuthProviderConfig("github", "gh-cid", "gh-sec"),
        google=OAuthProviderConfig("google", "gg-cid", "gg-sec"),
        x=OAuthProviderConfig("x", "x-cid", "x-sec"),
        public_base_url="https://arena.example.com/arena",
    )
    app = create_arena_app(
        data_dir=tmp_path / "oauth_full",
        config=ArenaServerConfig(
            root_path="/arena",
            require_account=True,
            oauth=oauth_cfg,
            oauth_http_transport=httpx.MockTransport(_mock_handler),
        ),
    )

    def _run_oauth_flow(client: TestClient, provider: str, code: str) -> tuple[httpx.Response, str]:
        r_start = client.get(f"/api/auth/oauth/{provider}/start", follow_redirects=False)
        assert r_start.status_code == 302
        loc = urlparse(r_start.headers["location"])
        qs = parse_qs(loc.query)
        assert qs["code_challenge_method"] == ["S256"]
        state = qs["state"][0]
        expected_challenges[code] = qs["code_challenge"][0]
        state_cookie = r_start.cookies.get("bakkai_oauth_state")
        assert state_cookie == state
        # `TestClient` stores Set-Cookie scoped to Path=/arena, so set root-scoped for test call
        client.cookies.set("bakkai_oauth_state", state_cookie)
        resp = client.get(
            f"/api/auth/oauth/{provider}/callback",
            params={"code": code, "state": state},
            follow_redirects=False,
        )
        return resp, state

    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["oauthProviders"] == {"github": True, "google": True, "x": True}
        root_meta = client.get("/").json()
        assert root_meta["headless"] is True
        assert root_meta["oauthProviders"] == {"github": True, "google": True, "x": True}
        assert client.get("/privacy").status_code == 404
        assert client.get("/terms").status_code == 404

        # A. GitHub sign-up -> creates passwordless account, sets bakkai_session, can mint Bot API key
        r_gh, gh_state = _run_oauth_flow(client, "github", "code-gh-1")
        assert r_gh.status_code == 302
        assert r_gh.headers["location"] == "/arena/?auth_ok=github"
        sess_gh = r_gh.cookies.get("bakkai_session")
        assert sess_gh and sess_gh.startswith("bks_")

        # Replaying an already-consumed state must fail cleanly even if cookie is re-attached
        client.cookies.clear()
        client.cookies.set("bakkai_oauth_state", gh_state)
        r_replay = client.get(
            "/api/auth/oauth/github/callback",
            params={"code": "code-gh-1", "state": gh_state},
            follow_redirects=False,
        )
        assert r_replay.status_code == 302
        assert "auth_error=invalid_state" in r_replay.headers["location"]
        assert not r_replay.cookies.get("bakkai_session")

        client.cookies.clear()
        client.cookies.set("bakkai_session", sess_gh)
        me_gh = client.get("/api/auth/me").json()
        assert me_gh["authenticated"] is True
        assert me_gh["user"]["username"] == "OctoRiichi"
        assert me_gh["user"]["hasPassword"] is False
        assert me_gh["identities"][0]["provider"] == "github"
        assert me_gh["identities"][0]["username"] == "OctoRiichi"
        gh_uid = me_gh["user"]["userId"]

        # Passwordless OAuth account cannot be signed into via password endpoint
        assert (
            client.post("/api/auth/login", json={"username": "OctoRiichi", "password": "!oauth-only"}).status_code
            == 401
        )

        # Authenticated OAuth user can create a Bot API key
        bot_res = client.post(
            "/api/bots/register",
            json={"name": "OctoBot-1", "protocolHint": "bap1", "modeHint": "yonma"},
        )
        assert bot_res.status_code == 200, bot_res.text
        assert bot_res.json()["bot"]["ownerUserId"] == gh_uid

        # Re-login via GitHub returns the SAME userId (no duplicate account)
        client.cookies.clear()
        r_gh2, _ = _run_oauth_flow(client, "github", "code-gh-2")
        sess_gh2 = r_gh2.cookies.get("bakkai_session")
        assert sess_gh2
        client.cookies.clear()
        client.cookies.set("bakkai_session", sess_gh2)
        me_gh2 = client.get("/api/auth/me").json()
        assert me_gh2["user"]["userId"] == gh_uid

        # B. X (Twitter) sign-up
        client.cookies.clear()
        r_x, _ = _run_oauth_flow(client, "x", "code-x-1")
        assert r_x.status_code == 302 and r_x.headers["location"] == "/arena/?auth_ok=x"
        sess_x = r_x.cookies.get("bakkai_session")
        assert sess_x
        client.cookies.clear()
        client.cookies.set("bakkai_session", sess_x)
        me_x = client.get("/api/auth/me").json()
        assert me_x["user"]["username"] == "x_mahjong_ai"
        assert me_x["identities"][0]["provider"] == "x"

        # C. Password user links Google account, then another user gets identity_in_use conflict
        client.cookies.clear()
        reg_local = client.post(
            "/api/auth/register",
            json={"username": "LocalPlayer", "password": "strong-local-password"},
        ).json()
        local_tok = reg_local["sessionToken"]
        client.cookies.set("bakkai_session", local_tok)

        r_link, _ = _run_oauth_flow(client, "google", "code-gg-link")
        assert r_link.status_code == 302
        assert "auth_ok=google" in r_link.headers["location"] and "auth_linked=1" in r_link.headers["location"]
        me_local = client.get("/api/auth/me", headers={"Authorization": f"Bearer {local_tok}"}).json()
        assert me_local["user"]["username"] == "LocalPlayer"
        assert [i["provider"] for i in me_local["identities"]] == ["google"]

        # Second account attempting to link the exact same Google sub must fail with identity_in_use
        client.cookies.clear()
        reg_other = client.post(
            "/api/auth/register",
            json={"username": "OtherPlayer", "password": "other-local-password"},
        ).json()
        client.cookies.set("bakkai_session", reg_other["sessionToken"])
        r_conflict, _ = _run_oauth_flow(client, "google", "code-gg-conflict")
        assert r_conflict.status_code == 302
        assert "auth_error=identity_in_use" in r_conflict.headers["location"]

        # D. CSRF state-cookie mismatch and provider cancel
        client.cookies.clear()
        r_start_csrf = client.get("/api/auth/oauth/github/start", follow_redirects=False)
        st_val = parse_qs(urlparse(r_start_csrf.headers["location"]).query)["state"][0]
        client.cookies.clear()
        client.cookies.set("bakkai_oauth_state", "wrong-cookie-value")
        r_bad_cookie = client.get(
            "/api/auth/oauth/github/callback",
            params={"code": "code-bad", "state": st_val},
            follow_redirects=False,
        )
        assert r_bad_cookie.status_code == 302
        assert "auth_error=invalid_state" in r_bad_cookie.headers["location"]
        assert not r_bad_cookie.cookies.get("bakkai_session")

        # User cancellation redirects cleanly with auth_error=cancelled
        client.cookies.clear()
        r_cancel = client.get(
            "/api/auth/oauth/x/callback",
            params={"error": "access_denied"},
            follow_redirects=False,
        )
        assert r_cancel.status_code == 302
        assert "auth_error=cancelled" in r_cancel.headers["location"]
