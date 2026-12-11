"""Cross-match, simulation rebuild and persistence regressions."""

import asyncio
import gzip
import json
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

import bakkai_arena as ba
from bakkai_arena.server.matchmaker import ActiveRoomState, ArenaCoordinator, RemoteBotConnection
from bakkai_arena.server.mlai_sync import sync_mleague_simulations_to_store as sync
from bakkai_arena.server.store import ArenaStore


@pytest.fixture
def store(tmp_path):
    arena = ArenaStore(tmp_path / "arena")
    try:
        yield arena
    finally:
        arena.close()


PROS = ["pro_01", "pro_02", "pro_03", "pro_04"]


def _live(store, bots=PROS, *, key="live", replay=b""):
    return store.record_finished_match(
        match_id=key, mode="yonma", round_mode="south", rule_preset="mleague",
        seed_hex="0000000000000001", started_at_ms=1, ended_at_ms=2, total_steps=1,
        seat_bot_ids=bots, scores=[40000, 30000, 20000, 10000], ranks_1based=[1, 2, 3, 4],
        payoffs_pt=[60000, 10000, -20000, -50000], seat_timeouts=[1, 0, 0, 0], bkr_bytes=replay,
    )


def _bundle(root, match_id, *, with_foundation=False):
    folder = root / match_id
    folder.mkdir(parents=True)
    seats = [
        dict(model_id=bot, seat=i, rank=i + 1, score=40000 - i * 10000, points=points)
        for i, (bot, points) in enumerate(zip(PROS, [60, 10, -20, -50]))
    ]
    doc = dict(game=dict(date="2026-01-10"), rotations=[dict(sim_id=match_id, seats=seats)])
    if with_foundation:
        doc["players"] = [dict(seat, avg_ai={"rank": 2}) for seat in seats]
    with gzip.open(folder / "bundle.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(doc, stream)


def test_failed_rebuild_preserves_preexisting_matches(store, tmp_path):
    source = tmp_path / "original"
    _bundle(source, "sim")
    sync(store, source)
    _live(store)
    old = store.get_bot("pro_01")

    broken = tmp_path / "broken"
    with pytest.raises(OSError):
        sync(store, broken, reset_mlai=True)
    broken.mkdir()
    with pytest.raises(ValueError):
        sync(store, broken, reset_mlai=True)
    _bundle(broken, "replacement")
    corrupt = broken / "bad"
    corrupt.mkdir()
    (corrupt / "bundle.json.gz").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        sync(store, broken, reset_mlai=True)

    # A real match ID collision must roll back the entire publish transaction.
    conflict = tmp_path / "conflict"
    _bundle(conflict, "live")
    with pytest.raises(sqlite3.IntegrityError):
        sync(store, conflict, reset_mlai=True)
    assert store.get_bot("pro_01") == old
    assert {m["matchId"] for m in store.list_recent_matches()} == {"live", "sim"}


@pytest.mark.parametrize("incomplete", ["empty_rotations", "missing_bundle"])
def test_one_incomplete_game_prevents_partial_rebuild(store, tmp_path, incomplete):
    source = tmp_path / "sims"
    _bundle(source, "game1")
    _bundle(source, "game2")
    assert sync(store, source)["hanchansImported"] == 2
    before = store.get_bots_batch(PROS)

    game = source / "game2"
    path = game / "bundle.json.gz"
    if incomplete == "empty_rotations":
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            json.dump({"rotations": []}, stream)
    else:
        (game / "summary.json").write_text('{"game":{"code":"game2"}}', encoding="utf-8")
        path.unlink()

    with pytest.raises(ValueError, match="incomplete import"):
        sync(store, source, reset_mlai=True)
    assert {m["matchId"] for m in store.list_recent_matches()} == {"game1", "game2"}
    assert store.get_bots_batch(PROS) == before


@pytest.mark.parametrize("with_live", [False, True])
def test_rebuild_preserves_mixed_ratings_and_totals(store, tmp_path, with_live):
    if with_live:
        _live(store, ["pro_01", "pro_05", "pro_06", "pro_07"])
        _live(store, ["pro_05", "pro_08", "pro_09", "pro_10"], key="next")
    source = tmp_path / "sims"
    _bundle(source, "sim")
    sync(store, source)
    ids = PROS + ["pro_05", "pro_08"]
    before = store.get_bots_batch(ids)
    for _ in range(2):
        sync(store, source, reset_mlai=True)
        assert store.get_bots_batch(ids) == before
        assert len(store.get_bot_rating_history("pro_01")) == 1 + int(with_live)


def test_multiseat_rating_history_uses_combined_update_once(store):
    match = _live(store, ["pro_00", "pro_01", "pro_02", "pro_00"])
    actual = round(store.get_bot("pro_00").ordinal, 2)
    assert match["seats"][0]["ordinalAfter"] == match["seats"][3]["ordinalAfter"] == actual
    assert [p["ordinalAfter"] for p in store.get_bot_rating_history("pro_00")] == [actual]


def test_rebuild_preserves_counterfactual_baseline_and_refuses_incomplete_history(store, tmp_path):
    source = tmp_path / "sims"
    _bundle(source, "sim", with_foundation=True)
    store.sync_mlai_leaderboard([dict(botId="pro_00", games=42, mu=31.0)])
    before = store.get_bot("pro_00")
    for _ in range(2):
        sync(store, source, reset_mlai=True)
        assert store.get_bot("pro_00") == before
        assert len(store.get_bot_rating_history("pro_00")) == 4

    store.sync_mlai_leaderboard([dict(botId="pro_01", games=88, mu=29.0)])
    with pytest.raises(ValueError, match="incomplete rating history for pro_01"):
        sync(store, source, reset_mlai=True)
    assert store.get_bot("pro_01").games_played == 88
    assert store.get_bot("pro_00") == before


@pytest.mark.parametrize("limits", [{"max_age_days": 1}, {"max_total_bytes": 1}])
def test_replay_pruning_retries_after_file_unlock(store, monkeypatch, limits):
    replay = b"example replay"
    _live(store, replay=replay)
    with monkeypatch.context() as ctx:
        def locked(*args, **kwargs):
            raise PermissionError("file locked")

        ctx.setattr(Path, "unlink", locked)
        stats = store.prune_replays(**limits)
        assert stats == dict(deletedFiles=0, freedBytes=0, remainingBytes=len(replay))
        assert store.get_match_bkr_bytes("live") == replay
    assert store.prune_replays(**limits) == dict(deletedFiles=1, freedBytes=len(replay), remainingBytes=0)


def test_replaced_connection_can_opt_out_of_queue(store):
    async def run():
        coord = ArenaCoordinator(store)
        bot, _ = store.register_bot("queueBot")
        await coord.attach_connection(RemoteBotConnection(bot, "json", AsyncMock()))
        assert coord.is_queued(bot.bot_id)
        await coord.attach_connection(RemoteBotConnection(bot, "json", AsyncMock(), auto_queue=False))
        assert not coord.is_queued(bot.bot_id)

    asyncio.run(run())


@pytest.mark.parametrize("wire", ["json", "bap1"])
def test_only_current_reply_is_committed_and_receipt_timeout_is_not_charged(store, wire):
    async def run():
        coord = ArenaCoordinator(store)
        bot, _ = store.register_bot("timingBot")
        game = ba.ArenaGame(match_id="current", seed_hex="0000000000000042")
        room = ActiveRoomState(
            "current", "yonma", "south", "tenhou", "0000000000000042", 0,
            game, [bot] * 4, [5000] * 4, [0] * 4,
        )
        receipts = []

        class LocalWire:
            async def send_text(self, text):
                msg = json.loads(text)
                if msg["type"] == "decision_request":
                    conn.deliver_reply(json.dumps(dict(requestId="previous:rev0:seat0", candidateId="0:0:0")))
                    conn.deliver_reply(json.dumps(dict(revision=1, candidateId="0:0:0")))
                    conn.deliver_reply(json.dumps(dict(requestId=msg["request"]["requestId"], candidateId="0:0:1")))
                else:
                    receipts.append(msg["receipt"])
                    if msg["receipt"]["accepted"]:
                        raise asyncio.TimeoutError

            async def send_bytes(self, data):
                if data.startswith(b"BAP1"):
                    conn.deliver_reply(ba.BinaryDecisionView.from_bytes(data).encode_reply(1))
                else:
                    receipts.append(ba.decode_binary_receipt(data))
                    raise asyncio.TimeoutError

        conn = RemoteBotConnection(bot, wire, LocalWire(), active_match_id="current", active_seat=0)
        coord.connections[bot.bot_id] = conn
        await coord._prompt_and_commit_seat(room, 0, 0)
        if wire == "json":
            assert [r["reason"] for r in receipts] == ["request-id-mismatch", "stale-revision", None]
            assert receipts[-1]["candidateId"] == "0:0:1"
        else:
            assert receipts[-1].accepted
        assert game.revision == 1
        assert room.timeouts[0] == 0
        assert room.bank_remaining_ms[0] == 5000

    asyncio.run(run())
