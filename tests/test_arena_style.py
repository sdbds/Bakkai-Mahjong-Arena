"""Unit and end-to-end tests for Arena 4-quadrant (青龙/白虎/朱雀/玄武) style analysis."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

import bakkai_arena as ba
from bakkai_arena.server import (
    STYLE_WINDOW_MATCHES,
    ArenaServerConfig,
    ArenaStore,
    MatchSeatStyleStats,
    classify_bot_style,
    create_arena_app,
    extract_match_style_stats_from_bkr,
    extract_match_style_stats_from_mjai,
    style_quadrant_schema,
)


def _stats_from_rates(
    *,
    kyokus: int = 2400,
    furo_r: float,
    reach_r: float,
    agari_r: float,
    dealin_r: float,
    push_r: float | None = None,
    facing_riichi: int = 600,
    avg_pts: int = 6600,
) -> MatchSeatStyleStats:
    wins = round(kyokus * agari_r)
    fr = facing_riichi if push_r is not None else 0
    pushes = round(fr * push_r) if push_r is not None else 0
    folds = fr - pushes
    return MatchSeatStyleStats(
        kyokus=kyokus,
        discards=kyokus * 11,
        tedashi=kyokus * 6,
        open_hands=round(kyokus * furo_r),
        open_melds=round(kyokus * furo_r * 1.3),
        riichi=round(kyokus * reach_r),
        facing_riichi=fr,
        pushes=pushes,
        folds=folds,
        wins=wins,
        win_pts_sum=wins * avg_pts,
        deal_ins=round(kyokus * dealin_r),
        deal_in_pts_sum=round(kyokus * dealin_r) * 5200,
    )


def test_four_quadrants_align_with_reviewer_mleague_centroids() -> None:
    # Exact 4-guardian M-League career centroids from Bakkai replay reviewer (`mleague_db.py`)
    cases = [
        ("open_speed", "open_attack", "青龙", "dragon", "副露速攻", 0.2929, 0.2215, 0.2122, 0.1128, 0.355, 6506),
        ("balanced", "open_defense", "朱雀", "phoenix", "鸣牌控局", 0.2359, 0.2073, 0.2018, 0.1026, 0.295, 6424),
        ("riichi_attack", "menzen_attack", "白虎", "tiger", "立直强攻", 0.2323, 0.2395, 0.2022, 0.1180, 0.375, 6568),
        ("menzen_power", "menzen_defense", "玄武", "tortoise", "门清重炮", 0.1774, 0.2217, 0.1855, 0.1081, 0.320, 7066),
    ]
    for arch, quad, guardian, gkey, label, fr, rr, ar, dr, pr, pts in cases:
        # Both with push/fold observations and without push/fold observations
        for use_push in (True, False):
            st = _stats_from_rates(
                kyokus=2400,
                furo_r=fr,
                reach_r=rr,
                agari_r=ar,
                dealin_r=dr,
                push_r=pr if use_push else None,
                avg_pts=pts,
            )
            prof = classify_bot_style(st, matches_analyzed=300, mode="yonma")
            assert prof.archetype == arch, f"expected {arch} (use_push={use_push}), got {prof}"
            assert prof.quadrant == quad
            assert prof.guardian == guardian
            assert prof.guardian_key == gkey
            assert prof.label == label
            assert not prof.provisional
            assert prof.confidence == pytest.approx(1.0)
            d = prof.to_dict()
            assert d["dimensions"]["menzen"] + d["dimensions"]["furo"] == pytest.approx(100.0, abs=0.2)
            assert d["dimensions"]["attack"] + d["dimensions"]["defense"] == pytest.approx(100.0, abs=0.2)
            if quad.startswith("open_"):
                assert prof.x >= 0.0 and d["dimensions"]["furo"] >= 50.0
            else:
                assert prof.x < 0.0 and d["dimensions"]["menzen"] > 50.0
            if quad.endswith("_attack"):
                assert prof.y >= 0.0 and d["dimensions"]["attack"] >= 50.0
            else:
                assert prof.y < 0.0 and d["dimensions"]["defense"] > 50.0


def test_observing_threshold_and_sanma_baselines() -> None:
    empty = MatchSeatStyleStats()
    obs = classify_bot_style(empty, matches_analyzed=0, mode="yonma")
    assert obs.archetype == "observing"
    assert obs.guardian is None
    assert obs.quadrant is None
    assert obs.provisional is True
    assert obs.confidence == 0.0

    # Sanma 4-quadrant sanity check
    sanma_dragon = _stats_from_rates(
        kyokus=1500, furo_r=0.32, reach_r=0.25, agari_r=0.31, dealin_r=0.145, push_r=0.45, avg_pts=8200
    )
    sanma_tortoise = _stats_from_rates(
        kyokus=1500, furo_r=0.10, reach_r=0.24, agari_r=0.25, dealin_r=0.090, push_r=0.22, avg_pts=9800
    )
    p_dr = classify_bot_style(sanma_dragon, matches_analyzed=200, mode="sanma")
    p_to = classify_bot_style(sanma_tortoise, matches_analyzed=200, mode="sanma")
    assert p_dr.guardian == "青龙" and p_dr.quadrant == "open_attack"
    assert p_to.guardian == "玄武" and p_to.quadrant == "menzen_defense"


def test_extract_match_style_stats_from_mjai_causal_push_fold_and_open_calls() -> None:
    events = [
        {"type": "start_game"},
        {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0, "scores": [25000] * 4},
        # Seat 0 discards 1m, then seat 1 calls pon (opens hand) and later ankan (does not double-open)
        {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
        {"type": "pon", "actor": 1, "target": 0, "pai": "1m", "consumed": ["1m", "1m"]},
        {"type": "dahai", "actor": 1, "pai": "9p", "tsumogiri": False},
        # Seat 2 declares closed ankan & seat 2 extracts nukidora: neither opens seat 2's hand!
        {"type": "ankan", "actor": 2, "consumed": ["E", "E", "E", "E"]},
        {"type": "nukidora", "actor": 2, "pai": "N"},
        # Seat 0 declares riichi discarding 5mr (5m is now genbutsu against seat 0)
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "5mr", "tsumogiri": False},
        {"type": "reach_accepted", "actor": 0},
        # Seat 1 folds by discarding genbutsu 5m (same tile34 kind as 5mr!)
        {"type": "dahai", "actor": 1, "pai": "5m", "tsumogiri": False},
        # Seat 2 pushes by discarding non-genbutsu 4p (which becomes passed_after_r for seat 0!)
        {"type": "dahai", "actor": 2, "pai": "4p", "tsumogiri": True},
        # Seat 3 folds by discarding 4p (safe via passed_after_r!)
        {"type": "dahai", "actor": 3, "pai": "4p", "tsumogiri": False},
        # Seat 0 wins ron off seat 2 for 8000
        {"type": "hora", "actor": 0, "target": 2, "deltas": [8000, 0, -8000, 0]},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]
    st = extract_match_style_stats_from_mjai(events, num_players=4)
    assert [s.kyokus for s in st] == [1, 1, 1, 1]
    assert st[0].riichi == 1 and st[0].wins == 1 and st[0].win_pts_sum == 8000
    assert st[1].open_hands == 1 and st[1].open_melds == 1
    assert st[1].facing_riichi == 1 and st[1].folds == 1 and st[1].pushes == 0
    assert st[2].open_hands == 0 and st[2].open_melds == 0  # ankan + nukidora stay menzen
    assert st[2].facing_riichi == 1 and st[2].pushes == 1 and st[2].folds == 0
    assert st[2].deal_ins == 1 and st[2].deal_in_pts_sum == 8000
    assert st[3].facing_riichi == 1 and st[3].folds == 1 and st[3].pushes == 0


def test_store_rolling_300_match_window_and_backfill(tmp_path: Path) -> None:
    store = ArenaStore(tmp_path / "arena_data")
    try:
        bots = [store.register_bot(f"StyleBot-{i}")[0] for i in range(4)]
        seat_ids = [b.bot_id for b in bots]

        # Oldest 50 matches: Bot 0 plays extreme 玄武 (menzen_defense)
        old_st = MatchSeatStyleStats(
            kyokus=10, discards=110, tedashi=50, open_hands=0, open_melds=0,
            riichi=1, facing_riichi=12, pushes=1, folds=11, wins=1, win_pts_sum=12000, deal_ins=0,
        )
        # Newest 300 matches: Bot 0 switches to extreme 青龙 (open_attack)
        new_st = MatchSeatStyleStats(
            kyokus=10, discards=110, tedashi=70, open_hands=5, open_melds=7,
            riichi=2, facing_riichi=10, pushes=7, folds=3, wins=3, win_pts_sum=18000, deal_ins=2,
        )
        other_st = MatchSeatStyleStats(
            kyokus=10, discards=110, tedashi=60, open_hands=2, open_melds=3,
            riichi=2, facing_riichi=8, pushes=3, folds=5, wins=2, win_pts_sum=13000, deal_ins=1,
        )

        base_ts = 1_700_000_000_000
        for idx in range(350):
            s0 = old_st if idx < 50 else new_st
            store.record_finished_match(
                match_id=f"m-win-{idx:04d}",
                mode="yonma",
                round_mode="south",
                rule_preset="tenhou",
                seed_hex=f"{idx:016x}",
                started_at_ms=base_ts + idx * 1000,
                ended_at_ms=base_ts + idx * 1000 + 500,
                total_steps=50,
                seat_bot_ids=seat_ids,
                scores=[35000, 25000, 22000, 18000],
                ranks_1based=[1, 2, 3, 4],
                payoffs_pt=[45000, 5000, -18000, -32000],
                seat_timeouts=[0, 0, 0, 0],
                bkr_bytes=b"synthetic-bkr",
                seat_style_stats=[s0, other_st, other_st, other_st],
            )

        prof0 = store.get_bot_style(bots[0].bot_id, mode="yonma")
        assert prof0 is not None
        assert prof0.window_matches == STYLE_WINDOW_MATCHES == 300
        assert prof0.matches_analyzed == 300
        # Purely the latest 300 matches (50% open_hands, 70% push) -> 青龙 (open_speed), 0 contamination from oldest 50!
        assert prof0.kyokus == 3000
        assert prof0.open_hands == 1500
        assert prof0.furo_rate == pytest.approx(0.5)
        assert prof0.guardian == "青龙"
        assert prof0.archetype == "open_speed"
        assert prof0.quadrant == "open_attack"
        assert not prof0.provisional

        # Batch lookup matches single lookup identically
        batch = store.get_bot_styles_batch(seat_ids, mode="yonma")
        assert batch[bots[0].bot_id].to_dict() == prof0.to_dict()

        # Sanma mode is strictly isolated (0 matches -> observing)
        prof0_sanma = store.get_bot_style(bots[0].bot_id, mode="sanma")
        assert prof0_sanma is not None
        assert prof0_sanma.matches_analyzed == 0
        assert prof0_sanma.archetype == "observing"

        # Real .bkr replay extraction + historical backfill verification
        game = ba.ArenaGame(mode="yonma", round_mode="single", seed_hex="000000000000002a", rule="tenhou")
        while not game.done():
            rev = game.revision
            for seat in list(game.active_seats):
                req = game.decision_request(seat)
                assert req is not None
                game.submit(rev, seat, req["defaultCandidateId"])
        bkr = game.export_bkr(ended_at_ms=base_ts + 999_999)
        assert bkr is not None
        bkr_bytes = bkr.to_bytes()
        extracted = extract_match_style_stats_from_bkr(bkr_bytes, num_players=4)
        assert extracted is not None and len(extracted) == 4 and all(s.kyokus == 1 for s in extracted)

        # Persist with empty style rows then delete them to simulate pre-upgrade DB and run backfill
        store.record_finished_match(
            match_id="m-backfill-001",
            mode="yonma",
            round_mode="single",
            rule_preset="tenhou",
            seed_hex="000000000000002a",
            started_at_ms=base_ts + 999_000,
            ended_at_ms=base_ts + 999_999,
            total_steps=30,
            seat_bot_ids=seat_ids,
            scores=[25000, 25000, 25000, 25000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[0, 0, 0, 0],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=bkr_bytes,
        )
        with store._lock, store._conn:
            store._conn.execute("DELETE FROM bot_match_styles WHERE match_id = 'm-backfill-001'")
        bf = store.backfill_match_styles()
        assert bf["populated"] == 1
        with store._lock:
            cnt = store._conn.execute(
                "SELECT COUNT(*) FROM bot_match_styles WHERE match_id = 'm-backfill-001'"
            ).fetchone()[0]
        assert int(cnt) == 4
    finally:
        store.close()


def test_arena_http_style_endpoints(tmp_path: Path) -> None:
    async def _run() -> None:
        cfg = ArenaServerConfig(
            mode="yonma",
            round_mode="south",
            rule_preset="tenhou",
            allow_open_registration=True,
        )
        app = create_arena_app(data_dir=tmp_path / "arena_data", config=cfg)
        store: ArenaStore = app.state.store

        # Seed 4 bots with distinct quadrant profiles
        specs = [
            ("DragonBot", _stats_from_rates(kyokus=10, furo_r=0.45, reach_r=0.20, agari_r=0.28, dealin_r=0.14, push_r=0.60, facing_riichi=10)),
            ("PhoenixBot", _stats_from_rates(kyokus=10, furo_r=0.40, reach_r=0.10, agari_r=0.20, dealin_r=0.05, push_r=0.15, facing_riichi=10)),
            ("TigerBot", _stats_from_rates(kyokus=10, furo_r=0.05, reach_r=0.35, agari_r=0.26, dealin_r=0.16, push_r=0.65, facing_riichi=10)),
            ("TortoiseBot", _stats_from_rates(kyokus=10, furo_r=0.05, reach_r=0.18, agari_r=0.16, dealin_r=0.04, push_r=0.10, facing_riichi=10)),
        ]
        profiles = [store.register_bot(name)[0] for name, _ in specs]
        seat_ids = [p.bot_id for p in profiles]
        seat_stats = [st for _, st in specs]

        for i in range(5):
            store.record_finished_match(
                match_id=f"m-api-style-{i}",
                mode="yonma",
                round_mode="south",
                rule_preset="tenhou",
                seed_hex=f"{i:016x}",
                started_at_ms=1_700_000_000_000 + i * 1000,
                ended_at_ms=1_700_000_000_500 + i * 1000,
                total_steps=40,
                seat_bot_ids=seat_ids,
                scores=[40000, 30000, 20000, 10000],
                ranks_1based=[1, 2, 3, 4],
                payoffs_pt=[50000, 10000, -20000, -40000],
                seat_timeouts=[0, 0, 0, 0],
                bkr_bytes=b"synthetic-bkr",
                seat_style_stats=seat_stats,
            )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. /api/leaderboard embeds `style` and `styleQuadrants`
            lb_resp = await client.get("/api/leaderboard?mode=yonma")
            assert lb_resp.status_code == 200
            lb_data = lb_resp.json()
            assert lb_data["styleWindowMatches"] == 300
            assert len(lb_data["styleQuadrants"]["quadrants"]) == 4
            by_name = {b["name"]: b for b in lb_data["bots"]}
            assert by_name["DragonBot"]["style"]["guardian"] == "青龙"
            assert by_name["PhoenixBot"]["style"]["guardian"] == "朱雀"
            assert by_name["TigerBot"]["style"]["guardian"] == "白虎"
            assert by_name["TortoiseBot"]["style"]["guardian"] == "玄武"
            assert by_name["Anchor-FastShanten"]["style"]["archetype"] == "observing"

            # 2. /api/styles returns 4-quadrant distribution and coordinates
            st_resp = await client.get("/api/styles?mode=yonma")
            assert st_resp.status_code == 200
            st_data = st_resp.json()
            assert st_data["windowMatches"] == 300
            assert st_data["distribution"]["byGuardian"] == {"青龙": 1, "朱雀": 1, "白虎": 1, "玄武": 1}
            assert st_data["quadrants"] == style_quadrant_schema()
            assert len(st_data["bots"]) == 4

            # 3. /api/bots/{bot_id}/style returns individual profile + 404 for unknown bot
            b_resp = await client.get(f"/api/bots/{profiles[2].bot_id}/style?mode=yonma&window=300")
            assert b_resp.status_code == 200
            b_data = b_resp.json()
            assert b_data["bot"]["name"] == "TigerBot"
            assert b_data["style"]["guardian"] == "白虎"
            assert b_data["style"]["archetype"] == "riichi_attack"
            assert b_data["style"]["matchesAnalyzed"] == 5

            miss = await client.get("/api/bots/bot-does-not-exist/style")
            assert miss.status_code == 404

        store.close()

    asyncio.run(_run())


def test_bot_detail_developer_rating_history_and_paginated_matches(tmp_path: Path) -> None:
    from bakkai_arena.server.app import _SESSION_COOKIE_NAME
    from bakkai_arena.server.oauth import OAuthProfile

    async def _run() -> None:
        cfg = ArenaServerConfig(
            mode="yonma",
            round_mode="south",
            rule_preset="tenhou",
            allow_open_registration=True,
        )
        app = create_arena_app(data_dir=tmp_path / "arena_data", config=cfg)
        store: ArenaStore = app.state.store

        # Register developer account with linked GitHub identity (must never leak email!)
        user, _tok, _created = store.upsert_oauth_user(
            OAuthProfile(
                provider="github",
                provider_user_id="gh-1001",
                username="riichi_dev",
                display_name="Riichi Dev",
                email="private@example.com",
                avatar_url="https://avatars.githubusercontent.com/u/1001",
            )
        )
        bot_a, _ = store.register_bot(
            "DevBot-Alpha",
            protocol_hint="bap1",
            mode_hint="both",
            owner_user_id=user.user_id,
        )
        bot_b, _ = store.register_bot("Unclaimed-Beta", protocol_hint="mjai")
        bot_c, _ = store.register_bot("Unclaimed-Gamma", protocol_hint="mjai")
        bot_d, _ = store.register_bot("Unclaimed-Delta", protocol_hint="mjai")
        seat_ids = [bot_a.bot_id, bot_b.bot_id, bot_c.bot_id, bot_d.bot_id]

        dragon_st = _stats_from_rates(
            kyokus=10, furo_r=0.45, reach_r=0.20, agari_r=0.28, dealin_r=0.20, push_r=0.60, facing_riichi=10
        )
        other_st = _stats_from_rates(
            kyokus=10, furo_r=0.18, reach_r=0.22, agari_r=0.19, dealin_r=0.10, push_r=0.30, facing_riichi=10
        )
        for idx in range(6):
            store.record_finished_match(
                match_id=f"m-det-{idx:03d}",
                mode="yonma",
                round_mode="south",
                rule_preset="tenhou",
                seed_hex=f"{idx + 1:016x}",
                started_at_ms=1_700_000_000_000 + idx * 10_000,
                ended_at_ms=1_700_000_005_000 + idx * 10_000,
                total_steps=40,
                seat_bot_ids=seat_ids,
                scores=[45000, 28000, 17000, 10000],
                ranks_1based=[1, 2, 3, 4],
                payoffs_pt=[55000, 8000, -23000, -40000],
                seat_timeouts=[0, 0, 0, 0],
                bkr_bytes=b"synthetic-bkr",
                seat_style_stats=[dragon_st, other_st, other_st, other_st],
            )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Full bot detail endpoint
            resp = await client.get(f"/api/bots/{bot_a.bot_id}?mode=yonma&limit=2&offset=0")
            assert resp.status_code == 200
            data = resp.json()
            assert data["bot"]["botId"] == bot_a.bot_id
            assert data["bot"]["name"] == "DevBot-Alpha"
            assert data["bot"]["ownerUsername"] == "riichi_dev"
            assert data["bot"]["rank"] == 1
            assert data["bot"]["games"] == 6
            assert data["developer"]["type"] == "user"
            assert data["developer"]["username"] == "riichi_dev"
            assert data["developer"]["displayName"] == "Riichi Dev"
            assert data["developer"]["botCount"] == 1
            assert data["developer"]["identities"][0]["profileUrl"] == "https://github.com/riichi_dev"
            assert "email" not in data["developer"]
            assert "private@example.com" not in resp.text
            assert set(data["modes"].keys()) == {"yonma", "sanma"}
            assert data["modes"]["yonma"]["games"] == 6
            assert data["modes"]["sanma"]["games"] == 0
            assert data["style"]["guardian"] == "青龙"
            assert data["style"]["tedashiRate"] is not None
            assert data["style"]["tsumogiriRate"] == pytest.approx(round(1.0 - data["style"]["tedashiRate"], 4))
            cs = data["careerStats"]
            assert cs["speed"]["tsumogiriRate"] == pytest.approx(round(1.0 - cs["speed"]["tedashiRate"], 4))
            assert cs["rankedPoolSize"] == 4
            assert cs["ranks"]["agariRate"] == {"rank": 1, "total": 4}
            assert cs["ranks"]["furoRate"] == {"rank": 1, "total": 4}
            assert cs["ranks"]["dealinRate"] == {"rank": 4, "total": 4}  # lower is better
            assert "dealinRate" in cs["lowerIsBetter"]
            assert "avgWinTurn" in cs["lowerIsBetter"]
            assert data["totalMatches"] == 6
            assert len(data["recentMatches"]) == 2
            assert data["recentMatches"][0]["matchId"] == "m-det-005"
            assert data["recentMatches"][0]["botSeat"]["botId"] == bot_a.bot_id
            assert len(data["ratingHistory"]) == 6
            assert data["ratingHistory"][0]["matchId"] == "m-det-000"
            assert data["ratingHistory"][-1]["matchId"] == "m-det-005"

            # 2. Paginated /api/bots/{bot_id}/matches & /api/matches?bot_id=...
            pg2 = (await client.get(f"/api/bots/{bot_a.bot_id}/matches?mode=yonma&limit=2&offset=2")).json()
            assert pg2["total"] == 6
            assert [m["matchId"] for m in pg2["matches"]] == ["m-det-003", "m-det-002"]

            filt = (await client.get(f"/api/matches?mode=yonma&bot_id={bot_a.bot_id}&limit=3")).json()
            assert filt["total"] == 6
            assert len(filt["matches"]) == 3

            # 3. Anchor bot shows official builtin developer card
            anc = (await client.get("/api/bots/anchor-fast-shanten?mode=yonma")).json()
            assert anc["developer"]["type"] == "builtin"
            assert anc["developer"]["username"] == "BAKKAI"

            # 4. Unknown bot returns 404
            assert (await client.get("/api/bots/bot-missing")).status_code == 404
            assert (await client.get("/api/bots/bot-missing/matches")).status_code == 404

        store.close()

    asyncio.run(_run())


def test_official_mlai_bots_occupy_pro_xx_slots_and_sync(tmp_path: Path) -> None:
    """All 57 official MLAI models (`foundation`, `pro_01`..`pro_56`) must be pre-provisioned
    as official BAKKAI bots, resolve legacy `mleague-ml-*` aliases, support admin key issuance
    and leaderboard snapshot sync, and occupy canonical `pro_xx` bot IDs on the ladder.
    """
    from bakkai_arena.server import OFFICIAL_MLAI_BOTS, resolve_official_bot_id

    assert len(OFFICIAL_MLAI_BOTS) == 58
    assert resolve_official_bot_id("mleague-ml-pro_44") == "pro_44"
    assert resolve_official_bot_id("mleague-ml-foundation") == "pro_00"
    assert resolve_official_bot_id("mleague-ml-miai-h-4p") == "miai-h-4p"
    assert resolve_official_bot_id("miai-h-4p") == "miai-h-4p"
    assert resolve_official_bot_id("foundation") == "pro_00"
    assert resolve_official_bot_id("base") == "pro_00"
    assert resolve_official_bot_id("0") == "pro_00"
    assert resolve_official_bot_id("pro_0") == "pro_00"
    assert resolve_official_bot_id("pro_1") == "pro_01"

    app = create_arena_app(
        tmp_path,
        ArenaServerConfig(mode="yonma", admin_token="secret-admin", allow_open_registration=False),
    )
    store: ArenaStore = app.state.store

    # Reserved official bot IDs cannot be registered by regular users
    with pytest.raises(ValueError, match="reserved official bot identifier"):
        store.register_bot("pro_01")
    with pytest.raises(ValueError, match="reserved official bot identifier"):
        store.register_bot("foundation")

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. /api/bots/official lists all 61 official bots (58 MLAI incl. pro_00 & miai-h-4p + 3 builtin anchors)
            off = (await client.get("/api/bots/official?mode=yonma")).json()
            assert off["count"] == 61
            ids = [b["botId"] for b in off["bots"]]
            assert ids[0] == "pro_00"
            assert ids[1] == "miai-h-4p"
            assert ids[2] == "pro_01"
            assert ids[57] == "pro_56"
            assert "anchor-fast-shanten" in ids

            # Base foundation aliases ("0", "foundation", "base") all map to canonical pro_00
            for alias in ("pro_00", "0", "foundation", "base"):
                fd = (await client.get(f"/api/bots/{alias}?mode=yonma")).json()
                assert fd["bot"]["botId"] == "pro_00"
                assert fd["bot"]["modelId"] == "pro_00"
                assert fd["bot"]["isFoundation"] is True

            # 2. Direct /api/bots/pro_44 and legacy alias /api/bots/mleague-ml-pro_44 both resolve to pro_44
            d_direct = (await client.get("/api/bots/pro_44?mode=yonma")).json()
            d_alias = (await client.get("/api/bots/mleague-ml-pro_44?mode=yonma")).json()
            assert d_direct["bot"]["botId"] == "pro_44"
            assert d_alias["bot"]["botId"] == "pro_44"
            assert d_direct["bot"]["isOfficial"] is True
            assert d_direct["bot"]["isMlModel"] is True
            assert d_direct["bot"]["names"]["ja"] == "朝倉"
            assert d_direct["developer"]["type"] == "official_mlai"
            assert d_direct["developer"]["username"] == "BAKKAI"
            assert d_direct["developer"]["botCount"] == 61

            # 3. Admin-guarded MLAI snapshot sync populates canonical pro_xx entries on the leaderboard
            assert (
                await client.post("/api/admin/mlai/sync", json={"mode": "yonma", "bots": []})
            ).status_code == 403

            sync_resp = await client.post(
                "/api/admin/mlai/sync",
                headers={"X-Admin-Token": "secret-admin"},
                json={
                    "mode": "yonma",
                    "bots": [
                        {
                            "botId": "mleague-ml-pro_44",
                            "modelId": "pro_44",
                            "mu": 31.84,
                            "sigma": 2.60,
                            "games": 76,
                            "ptUnit": "pt",
                            "ptScale": 1000,
                            "totalPt": 1347.9,
                            "ci95Pt": 9.35,
                            "rankCounts": [29, 24, 17, 6],
                        },
                        {
                            "botId": "pro_51",
                            "mu": 26.98,
                            "sigma": 1.87,
                            "games": 232,
                            "ptUnit": "pt",
                            "ptScale": 1000,
                            "totalPt": 800.8,
                            "ci95Pt": 6.0,
                            "rankCounts": [65, 55, 61, 51],
                        },
                        {
                            "botId": "mleague-ml-foundation",
                            "modelId": "base",
                            "mu": 25.0,
                            "sigma": 1.2,
                            "games": 500,
                            "ptUnit": "pt",
                            "ptScale": 1000,
                            "totalPt": 0.0,
                            "ci95Pt": 3.0,
                            "rankCounts": [125, 125, 125, 125],
                        },
                    ],
                },
            )
            assert sync_resp.status_code == 200
            sync_data = sync_resp.json()
            assert sync_data["updatedBotIds"] == ["pro_44", "pro_51", "pro_00"]

            lb = (await client.get("/api/leaderboard?mode=yonma&include_unranked=false")).json()
            ranked_ids = [b["botId"] for b in lb["bots"]]
            assert ranked_ids == ["pro_44", "pro_00", "pro_51"]
            assert lb["bots"][0]["rank"] == 1
            assert lb["bots"][0]["isOfficial"] is True
            assert lb["bots"][0]["isMlModel"] is True
            assert lb["bots"][0]["games"] == 76

            # 4. Admin can issue a WebSocket API key for pro_01 and authenticate live matches
            key_resp = await client.post(
                "/api/admin/bots/pro_01/issue-key",
                headers={"X-Admin-Token": "secret-admin"},
            )
            assert key_resp.status_code == 200
            key_data = key_resp.json()
            assert key_data["bot"]["botId"] == "pro_01"
            authed = store.authenticate_bot(key_data["apiKey"], mode="yonma")
            assert authed is not None and authed.bot_id == "pro_01"

            # Record a match using legacy alias & canonical ID seamlessly
            store.record_finished_match(
                match_id="ml-live-001",
                mode="yonma",
                round_mode="south",
                rule_preset="tenhou",
                seed_hex="aa",
                started_at_ms=10_000,
                ended_at_ms=11_000,
                total_steps=90,
                seat_bot_ids=["pro_01", "mleague-ml-pro_02", "anchor-fast-shanten", "anchor-tsumogiri"],
                scores=[42_000, 31_000, 19_000, 8_000],
                ranks_1based=[1, 2, 3, 4],
                payoffs_pt=[52_000, 11_000, -21_000, -42_000],
                seat_timeouts=[0, 0, 0, 0],
                bkr_bytes=b"BKR1-ML-LIVE",
            )
            p1_detail = (await client.get("/api/bots/pro_01?mode=yonma")).json()
            assert p1_detail["bot"]["games"] == 1
            assert p1_detail["totalMatches"] == 1
            assert p1_detail["recentMatches"][0]["seats"][1]["botId"] == "pro_02"

        store.close()

    asyncio.run(_run())


def test_head_to_head_wilson_ci_deal_ins_and_mlai_bundle_backfill(tmp_path: Path) -> None:
    """Verify tenpai/mangan extraction, directed pair deal-ins, Wilson 95% CI,
    `/head-to-head` & `/head-to-head/{opp}` comparison APIs, and gzipped bundle backfill.
    """
    import gzip
    import json

    from bakkai_arena.server import extract_match_analytics_from_mjai, wilson_ci95
    from bakkai_arena.server.mlai_sync import sync_mleague_simulations_to_store

    rate, lo, hi = wilson_ci95(17, 27)
    assert abs(rate - 17 / 27) < 0.001
    assert 0.42 < lo < rate < hi < 0.80
    assert wilson_ci95(0, 0) == (0.0, 0.0, 0.0)
    _, lo0, hi0 = wilson_ci95(0, 10)
    assert lo0 == 0.0 and 0.2 < hi0 < 0.35

    mjai_events = [
        {"type": "start_game"},
        # Kyoku 1 (oya=0, honba=0): seat 1 (ko) wins 8000 (mangan) off seat 2 via Ron
        {"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0},
        {"type": "pon", "actor": 1, "target": 0, "pai": "5z", "consumed": ["5z", "5z"]},
        {"type": "hora", "actor": 1, "target": 2, "deltas": [0, 8000, -8000, 0]},
        {"type": "end_kyoku"},
        # Kyoku 2 (oya=0, honba=0): exhaustive draw, seat 0 & seat 2 tenpai
        {"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0},
        {"type": "ryukyoku", "reason": "exhaustive_draw", "deltas": [1500, -1500, 1500, -1500]},
        {"type": "end_kyoku"},
        # Kyoku 3 (oya=0, honba=1): seat 0 (oya) wins 9600+300 off seat 1 (NOT mangan for oya!)
        {"type": "start_kyoku", "oya": 0, "honba": 1, "kyotaku": 0},
        {"type": "hora", "actor": 0, "target": 1, "deltas": [9900, -9900, 0, 0]},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]
    st, pairs = extract_match_analytics_from_mjai(mjai_events, num_players=4)
    assert st[1].kyokus == 3 and st[1].wins == 1 and st[1].mangan_wins == 1 and st[1].tenpai_kyokus == 1
    assert st[0].wins == 1 and st[0].mangan_wins == 0 and st[0].tenpai_kyokus == 2
    assert st[2].tenpai_kyokus == 1 and st[2].deal_ins == 1 and st[2].deal_in_pts_sum == 8000
    assert pairs == {(2, 1): (1, 8000), (1, 0): (1, 9900)}

    # Build two fake gzipped M-League simulation bundles and backfill
    sim_dir = tmp_path / "sims"
    for code, date_str, seats in [
        (
            "L001_TEST_01",
            "2026-12-01",
            [
                {"seat": 0, "model_id": "pro_22", "score": 38000, "rank": 1, "points": 58.0},
                {"seat": 1, "model_id": "pro_13", "score": 28000, "rank": 2, "points": 8.0},
                {"seat": 2, "model_id": "pro_01", "score": 20000, "rank": 3, "points": -20.0},
                {"seat": 3, "model_id": "pro_02", "score": 14000, "rank": 4, "points": -46.0},
            ],
        ),
        (
            "L001_TEST_02",
            "2026-12-02",
            [
                {"seat": 0, "model_id": "pro_22", "score": 35000, "rank": 1, "points": 55.0},
                {"seat": 1, "model_id": "pro_03", "score": 27000, "rank": 2, "points": 7.0},
                {"seat": 2, "model_id": "pro_01", "score": 22000, "rank": 3, "points": -18.0},
                {"seat": 3, "model_id": "pro_04", "score": 16000, "rank": 4, "points": -44.0},
            ],
        ),
    ]:
        gdir = sim_dir / code
        gdir.mkdir(parents=True)
        bundle = {
            "schema_version": 1,
            "generated_at": "2026-12-02T12:00:00Z",
            "game": {"code": code, "date": date_str, "day_game_number": 1, "wall_fingerprint": "abcd1234"},
            "model_bundle": {"rule_preset": "mleague", "preset": "V6.8-Test"},
            "rotations": [{"rotation": 0, "sim_id": f"{code}-r0", "kyokus": 3, "seats": seats, "mjai_events": mjai_events}],
        }
        (gdir / "bundle.json.gz").write_bytes(gzip.compress(json.dumps(bundle).encode("utf-8")))

    app = create_arena_app(tmp_path / "arena", ArenaServerConfig(mode="yonma"))
    store: ArenaStore = app.state.store
    r1 = sync_mleague_simulations_to_store(store, sim_dir, bundle_preset="V6.8-Test")
    assert r1["hanchansImported"] == 2
    # Idempotent second run
    r2 = sync_mleague_simulations_to_store(store, sim_dir, bundle_preset="V6.8-Test")
    assert r2["hanchansImported"] == 0

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            h2h_list = (await client.get("/api/bots/pro_22/head-to-head?mode=yonma")).json()
            assert h2h_list["ciMethod"] == "wilson-95"
            by_opp = {o["botId"]: o for o in h2h_list["opponents"]}
            assert by_opp["pro_01"]["games"] == 2 and by_opp["pro_01"]["wins"] == 2
            assert by_opp["pro_13"]["games"] == 1 and by_opp["pro_13"]["wins"] == 1
            assert by_opp["pro_13"]["oppToSelfDealIns"] == 1 and by_opp["pro_13"]["oppToSelfDealInPts"] == 9900
            assert 0.0 < by_opp["pro_01"]["winRateCi95Low"] < by_opp["pro_01"]["winRateCi95High"] <= 1.0
            assert "style" in by_opp["pro_01"]

            # Career Attack / Defense / Speed telemetry on /api/bots/{id}
            p13 = (await client.get("/api/bots/pro_13?mode=yonma")).json()
            cs = p13["careerStats"]
            assert cs["kyokus"] == 3 and cs["wins"] == 1
            assert cs["attack"]["manganRate"] == 1.0
            assert cs["attack"]["maxWinPts"] == 8000
            assert cs["defense"]["ryukyokuRate"] == round(1 / 3, 4)
            assert cs["speed"]["openWinRate"] == 1.0
            assert cs["speed"]["avgWinTurn"] >= 1.0

            # Match detail cross-matchup table + seat-wind records
            md = (await client.get("/api/matches/L001_TEST_01-r0/detail")).json()
            assert md["match"]["matchId"] == "L001_TEST_01-r0"
            assert len(md["seats"]) == 4 and len(md["matrix"]) == 4
            assert md["seats"][0]["botId"] == "pro_22"
            assert md["seats"][0]["seatRecord"]["seat"] == 0
            assert md["seats"][0]["seatRecord"]["games"] == 2
            assert md["seats"][0]["seatRecord"]["rankCounts"] == [2, 0, 0, 0]
            assert md["matrix"][0][0] is None
            assert md["matrix"][0][1]["botId"] == "pro_22"
            assert md["matrix"][0][1]["opponentId"] == "pro_13"
            assert md["matrix"][0][1]["wins"] == 1 and md["matrix"][0][1]["ptDiffTotal"] == 50.0
            assert md["matrix"][0][1]["takeDealIns"] == 1 and md["matrix"][0][1]["takeDealInPts"] == 9900
            assert len(md["matchDealIns"]) == 2
            assert (await client.get("/api/matches/missing-match/detail")).status_code == 404

            det = (await client.get("/api/bots/mleague-ml-pro_22/head-to-head/pro_13?mode=yonma")).json()
            assert det["bot"]["botId"] == "pro_22" and det["opponent"]["botId"] == "pro_13"
            assert det["summary"]["games"] == 1 and det["summary"]["wins"] == 1
            assert det["summary"]["ptDiffTotal"] == 50.0
            assert det["directDealIns"]["oppToSelfCount"] == 1
            assert det["directDealIns"]["oppToSelfPts"] == 9900
            assert det["selfComparison"]["overall"]["matches"] == 2
            assert det["selfComparison"]["headToHead"]["matches"] == 1
            assert det["opponentComparison"]["headToHead"]["manganRate"] == 1.0
            assert det["recentMatches"][0]["isMlSim"] is True
            assert "reviewUrl" in det["recentMatches"][0]

            assert (await client.get("/api/bots/pro_22/head-to-head/pro_22")).status_code == 400
            assert (await client.get("/api/bots/pro_22/head-to-head/bot-missing")).status_code == 404

        store.close()

    asyncio.run(_run())


def test_foundation_counterfactual_analytics_isolated_from_pros(tmp_path: Path) -> None:
    import gzip
    import json

    from bakkai_arena.server.mlai_sync import (
        import_foundation_analytics_jsonl,
        sync_mleague_simulations_to_store,
    )

    sim_dir = tmp_path / "sims"
    gdir = sim_dir / "L001_CF_01"
    gdir.mkdir(parents=True)
    rot_seats = [
        {"seat": 0, "model_id": "pro_22", "score": 38000, "rank": 1, "points": 58.0},
        {"seat": 1, "model_id": "pro_13", "score": 28000, "rank": 2, "points": 8.0},
        {"seat": 2, "model_id": "pro_01", "score": 20000, "rank": 3, "points": -20.0},
        {"seat": 3, "model_id": "pro_02", "score": 14000, "rank": 4, "points": -46.0},
    ]
    bundle = {
        "schema_version": 1,
        "generated_at": "2026-12-09T12:00:00Z",
        "game": {"code": "L001_CF_01", "date": "2026-12-09", "day_game_number": 1, "wall_fingerprint": "11223344"},
        "model_bundle": {"rule_preset": "mleague", "preset": "V6.8-Test"},
        "players": [
            {"seat": 0, "model_id": "pro_22", "avg_ai": {"model_id": "foundation", "score": 41000, "rank": 1, "points": 61.0, "kyokus": 8}},
            {"seat": 1, "model_id": "pro_13"},
            {"seat": 2, "model_id": "pro_01"},
            {"seat": 3, "model_id": "pro_02"},
        ],
        "rotations": [
            {
                "rotation": 0,
                "sim_id": "L001_CF_01-r0",
                "kyokus": 1,
                "seats": rot_seats,
                "mjai_events": [
                    {"type": "start_game"},
                    {"type": "start_kyoku", "oya": 0, "scores": [25000, 25000, 25000, 25000]},
                    {"type": "tsumo", "actor": 0, "pai": "1m"},
                    {"type": "hora", "actor": 0, "target": 0, "deltas": [6000, -2000, -2000, -2000]},
                    {"type": "end_kyoku"},
                    {"type": "end_game"},
                ],
            }
        ],
    }
    (gdir / "bundle.json.gz").write_bytes(gzip.compress(json.dumps(bundle).encode("utf-8")))

    app = create_arena_app(tmp_path / "arena", ArenaServerConfig(mode="yonma"))
    store: ArenaStore = app.state.store
    sync_mleague_simulations_to_store(store, sim_dir, bundle_preset="V6.8-Test")

    # Import full 4-seat analytics for pro_00's counterfactual game L001_CF_01-avg-s0
    cf_style_self = MatchSeatStyleStats(kyokus=8, discards=88, tedashi=48, wins=3, win_pts_sum=21000, riichi=2, open_hands=2).to_raw_dict()
    cf_style_opp = MatchSeatStyleStats(kyokus=8, discards=88, tedashi=50, wins=1, win_pts_sum=4000, deal_ins=2, deal_in_pts_sum=12000).to_raw_dict()
    jsonl_gz = tmp_path / "cf.jsonl.gz"
    rec = {
        "match_id": "L001_CF_01-avg-s0",
        "target_seat": 0,
        "seats": [
            {"seat": 0, "model_id": "foundation", "score": 41000, "rank": 1, "points": 61.0},
            {"seat": 1, "model_id": "pro_13", "score": 26000, "rank": 2, "points": 6.0},
            {"seat": 2, "model_id": "pro_01", "score": 19000, "rank": 3, "points": -21.0},
            {"seat": 3, "model_id": "pro_02", "score": 14000, "rank": 4, "points": -46.0},
        ],
        "seat_styles": [cf_style_self, cf_style_opp, cf_style_opp, cf_style_opp],
        "pair_deal_ins": [[1, 0, 1, 8000], [2, 1, 1, 3900]],
    }
    jsonl_gz.write_bytes(gzip.compress((json.dumps(rec) + "\n").encode("utf-8")))
    imp = import_foundation_analytics_jsonl(store, jsonl_gz)
    assert imp == {"updated": 1, "missing": 0, "invalid": 0}

    # Also test a second foundation sidecar (`miai_h_4p.json` -> `miai-h-4p`) to verify strict
    # isolation between `miai-h-4p`, `pro_00`, and regular pro bots (`pro_13`, `pro_01`, `pro_02`).
    miai_style_self = MatchSeatStyleStats(kyokus=10, discards=100, tedashi=60, wins=4, win_pts_sum=30000, riichi=3, open_hands=1).to_raw_dict()
    miai_sidecar = {
        "schema_version": 1,
        "model_id": "miai-h-4p",
        "generated_at": "2026-12-09T12:30:00Z",
        "game": bundle["game"],
        "by_seat": [
            {
                "seat": 0,
                "model_id": "miai-h-4p",
                "score": 44000,
                "rank": 1,
                "points": 64.0,
                "kyokus": 10,
                "seats": [
                    {"seat": 0, "model_id": "miai-h-4p", "score": 44000, "rank": 1, "points": 64.0},
                    {"seat": 1, "model_id": "pro_13", "score": 25000, "rank": 2, "points": 5.0},
                    {"seat": 2, "model_id": "pro_01", "score": 18000, "rank": 3, "points": -22.0},
                    {"seat": 3, "model_id": "pro_02", "score": 13000, "rank": 4, "points": -47.0},
                ],
                "seat_styles": [miai_style_self, cf_style_opp, cf_style_opp, cf_style_opp],
                "pair_deal_ins": [[1, 0, 2, 12000], [2, 1, 1, 3900]],
            }
        ],
    }
    (gdir / "summary.json").write_text(
        json.dumps({k: v for k, v in bundle.items() if k != "rotations"} | {"rotations": [{"rotation": 0, "sim_id": "L001_CF_01-r0"}]}),
        encoding="utf-8",
    )
    (gdir / "miai_h_4p.json").write_text(json.dumps(miai_sidecar), encoding="utf-8")
    res_miai = sync_mleague_simulations_to_store(store, sim_dir, bundle_preset="V6.8-Test")
    assert res_miai["foundationCounterfactualsImported"] == 1

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            f0 = (await client.get("/api/bots/pro_00?mode=yonma")).json()
            assert f0["careerStats"]["kyokus"] == 8
            assert f0["careerStats"]["wins"] == 3
            assert f0["careerStats"]["rankedPoolSize"] == 6
            assert f0["style"]["tsumogiriRate"] == pytest.approx(round(40 / 88, 4))
            assert f0["recentMatches"][0]["hasFoundationAnalytics"] is True
            assert f0["recentMatches"][0]["seats"][1]["score"] == 26000

            miai = (await client.get("/api/bots/miai-h-4p?mode=yonma")).json()
            assert miai["bot"]["isFoundation"] is True
            assert miai["totalMatches"] == 1
            assert miai["careerStats"]["kyokus"] == 10
            assert miai["careerStats"]["wins"] == 4
            assert miai["recentMatches"][0]["matchId"] == "L001_CF_01-miai-h-4p-s0"
            miai_h2h = (await client.get("/api/bots/miai-h-4p/head-to-head?mode=yonma")).json()
            miai_opps = {o["botId"]: o for o in miai_h2h["opponents"]}
            assert set(miai_opps.keys()) == {"pro_13", "pro_01", "pro_02"}
            assert miai_opps["pro_13"]["oppToSelfDealIns"] == 2
            assert miai_opps["pro_13"]["oppToSelfDealInPts"] == 12000

            f0_h2h = (await client.get("/api/bots/pro_00/head-to-head?mode=yonma")).json()
            by_opp = {o["botId"]: o for o in f0_h2h["opponents"]}
            assert set(by_opp.keys()) == {"pro_13", "pro_01", "pro_02"}
            assert by_opp["pro_13"]["oppToSelfDealIns"] == 1 and by_opp["pro_13"]["oppToSelfDealInPts"] == 8000

            md = (await client.get("/api/matches/L001_CF_01-avg-s0/detail")).json()
            assert md["seats"][0]["botId"] == "pro_00"
            assert md["seats"][0]["matchStats"]["wins"] == 3
            assert md["matrix"][0][1]["wins"] == 1

            # Pro bot's own matches, career kyokus, and pro-vs-pro H2H remain strictly isolated!
            p13 = (await client.get("/api/bots/pro_13?mode=yonma")).json()
            assert p13["totalMatches"] == 1
            assert p13["careerStats"]["kyokus"] == 1
            assert p13["careerStats"]["dealIns"] == 0
            p13_vs_p01 = (await client.get("/api/bots/pro_13/head-to-head/pro_01?mode=yonma")).json()
            assert p13_vs_p01["summary"]["games"] == 1
            assert p13_vs_p01["directDealIns"]["oppToSelfCount"] == 0
            # Pro bot vs pro_00 H2H works cleanly against pro_13's pure overall baseline
            p13_vs_f0 = (await client.get("/api/bots/pro_13/head-to-head/pro_00?mode=yonma")).json()
            assert p13_vs_f0["summary"]["games"] == 1
            assert p13_vs_f0["selfComparison"]["overall"]["kyokus"] == 1
            assert p13_vs_f0["selfComparison"]["headToHead"]["kyokus"] == 8
            # Pro bot vs miai-h-4p H2H works cleanly without leaking pro_00 or polluting pro_13
            p13_vs_miai = (await client.get("/api/bots/pro_13/head-to-head/miai-h-4p?mode=yonma")).json()
            assert p13_vs_miai["summary"]["games"] == 1
            assert p13_vs_miai["selfComparison"]["overall"]["kyokus"] == 1
            assert p13_vs_miai["selfComparison"]["headToHead"]["kyokus"] == 8
            assert p13_vs_miai["directDealIns"]["selfToOppCount"] == 2

        store.close()

    asyncio.run(_run())


def test_extended_mjai_luck_and_metric_rankings_api(tmp_path: Path) -> None:
    from bakkai_arena.server import extract_match_analytics_from_mjai

    # Synthetic 1-kyoku S4 (All-Last) hand: seat 0 deals opening 5mr + 2x 2m (ind 1m -> dora 2m) = 3 dora,
    # riichis first, seat 1 chases riichi (riichi battle) and pushes, seat 0 wins ippatsu tsumo hitting ura (ind 8p -> 9p)!
    t0 = ["2m", "2m", "5mr", "3m", "4m", "6m", "7m", "8m", "9m", "9p", "9p", "2s", "3s"]
    t1 = ["1p"] * 13
    t2 = ["2p"] * 13
    t3 = ["3p"] * 13
    evs = [
        {"type": "start_game"},
        {
            "type": "start_kyoku",
            "bakaze": "S",
            "kyoku": 4,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [22000, 26000, 26000, 26000],
            "dora_marker": "1m",
            "tehais": [t0, t1, t2, t3],
        },
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": False},
        {"type": "reach_accepted", "actor": 0},
        {"type": "reach", "actor": 1},
        {"type": "dahai", "actor": 1, "pai": "1p", "tsumogiri": False},
        {"type": "reach_accepted", "actor": 1},
        {"type": "tsumo", "actor": 0, "pai": "4s"},
        {"type": "hora", "actor": 0, "target": 0, "tsumo": True, "deltas": [13000, -4000, -4000, -4000], "ura_markers": ["8p"]},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]
    st, _pairs = extract_match_analytics_from_mjai(evs, num_players=4)
    assert st[0].haipai_dora_sum == 3 and st[0].haipai_dora3_plus == 1
    assert st[0].first_riichi == 1 and st[0].chase_riichi == 0
    assert st[1].first_riichi == 0 and st[1].chase_riichi == 1
    assert st[0].riichi_battles == 1 and st[0].riichi_battle_wins == 1
    assert st[1].riichi_battles == 1 and st[1].riichi_battle_wins == 0
    assert st[0].ippatsu_wins == 1 and st[0].ippatsu_tsumo_wins == 1
    assert st[0].ura_eligible_wins == 1 and st[0].ura_hit_wins == 1 and st[0].ura_dora_sum == 2
    assert st[0].oya_kyokus == 1 and st[0].oya_wins == 1
    assert st[1].tsumo_hit_count == 1 and st[1].tsumo_hit_pts_sum == 4000
    assert st[0].oras_games == 1 and st[0].oras_rank_ups == 1

    app = create_arena_app(tmp_path / "arena", ArenaServerConfig(mode="yonma", allow_open_registration=True))
    store: ArenaStore = app.state.store
    bots = [store.register_bot(f"RankBot-{i}")[0] for i in range(4)]
    sids = [b.bot_id for b in bots]
    # 2 matches in distinct dates so period filter can isolate them
    store.record_finished_match(
        match_id="m-rk-old",
        mode="yonma",
        round_mode="south",
        rule_preset="mleague",
        seed_hex="01",
        started_at_ms=1_730_000_000_000,  # 2024-10-27
        ended_at_ms=1_730_003_600_000,
        total_steps=10,
        seat_bot_ids=sids,
        scores=[35000, 21000, 22000, 22000],
        ranks_1based=[1, 4, 2, 3],
        payoffs_pt=[55000, -39000, 2000, -18000],
        seat_timeouts=[0, 0, 0, 0],
        bkr_bytes=b"x",
        seat_style_stats=st,
    )
    store.record_finished_match(
        match_id="m-rk-new",
        mode="yonma",
        round_mode="south",
        rule_preset="mleague",
        seed_hex="02",
        started_at_ms=1_796_000_000_000,  # 2026-11-30
        ended_at_ms=1_796_003_600_000,
        total_steps=10,
        seat_bot_ids=list(reversed(sids)),
        scores=[40000, 20000, 20000, 20000],
        ranks_1based=[1, 2, 3, 4],
        payoffs_pt=[60000, 0, -20000, -40000],
        seat_timeouts=[0, 0, 0, 0],
        bkr_bytes=b"x",
        seat_style_stats=st,
    )

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            ov = (await client.get("/api/rankings/metrics?mode=yonma&period=all")).json()
            assert [c["id"] for c in ov["categories"]] == ["placement", "hand", "calling", "pushfold", "control", "luck"]
            assert ov["poolSize"] == 4
            assert ov["leaders"]["maxMatchScore"][0]["value"] == 40000
            assert ov["leaders"]["uraHitRate"][0]["value"] == 1.0
            assert any(p["id"] == "s2026" for p in ov["availablePeriods"])

            # Time filter 30d keeps only m-rk-new (where bots[3] is seat 0 and scored 40000)
            s_new = (await client.get("/api/rankings/metrics/top1Count?mode=yonma&period=30d")).json()
            assert s_new["period"] == "30d"
            assert s_new["rows"][0]["botId"] == bots[3].bot_id
            assert s_new["rows"][0]["value"] == 1
            assert s_new["rows"][0]["matches"] == 1

            # Season filter s2024 keeps only m-rk-old (where bots[0] is seat 0)
            s_old = (await client.get("/api/rankings/metrics/avgHaipaiDora?mode=yonma&period=s2024")).json()
            assert s_old["rows"][0]["botId"] == bots[0].bot_id
            assert s_old["rows"][0]["value"] == 3.0

            assert (await client.get("/api/rankings/metrics/noSuchMetric")).status_code == 404

        store.close()

    asyncio.run(_run())


def test_v3_metrics_guard_and_luck_adjusted_rank() -> None:
    from bakkai_arena.server.style import (
        RANKING_CATEGORIES,
        RANKING_METRICS,
        MatchSeatStyleStats,
        attach_luck_deviation_scores,
        compute_flat_ranking_metrics,
    )

    cat_keys = [mk for c in RANKING_CATEGORIES for mk in c["metrics"]]
    assert len(cat_keys) == len(set(cat_keys)) == len(RANKING_METRICS) == 72

    # Legacy pre-v3 row (v3_kyokus=0) keeps all v3 hand-evaluation fields as None.
    legacy = MatchSeatStyleStats(kyokus=100, discards=1200, riichi=20, facing_riichi=50, pushes=20, wins=22)
    lv, _ = compute_flat_ranking_metrics(
        legacy, games=10, r1=3, r2=2, r3=3, r4=2, max_match_score=41000, tobi_count=0, mode="yonma"
    )
    for k in (
        "goodWaitRate",
        "pinfuRate",
        "tanpinRate",
        "shantenBacktrackRate",
        "sixBlockRate",
        "riichiBattleExpectedWinRate",
        "musujiPushRate",
        "musujiPushDealinRate",
        "damaTenpaiRate",
        "damaToRiichiRate",
        "avgHaipaiShanten",
        "goodHaipaiRate",
        "badHaipaiRate",
        "drawEfficiencyRatio",
        "riichiBattleLuck",
    ):
        assert lv[k] is None, f"expected None for legacy metric {k}, got {lv[k]}"

    rich_a = MatchSeatStyleStats(
        kyokus=100,
        discards=1200,
        riichi=22,
        riichi_battles=10,
        riichi_battle_wins=6,
        facing_riichi=50,
        pushes=20,
        wins=25,
        oya_kyokus=25,
        haipai_dora_sum=80,
        haipai_dora3_plus=5,
        v3_kyokus=100,
        haipai_shanten_sum=330,
        good_haipai_count=15,
        bad_haipai_count=8,
        draw_eff_trials=1000,
        draw_eff_hits=165,
        draw_eff_exp_x10000=1_500_000,
        shanten_eval_discards=1000,
        shanten_backtracks=82,
        six_block_kyokus=80,
        six_block_kept=36,
        tenpai_shape_samples=44,
        good_wait_tenpai=30,
        yaku_tenpai_kyokus=20,
        dama_tenpai_kyokus=8,
        dama_to_riichi_kyokus=3,
        yaku_eval_wins=25,
        pinfu_wins=9,
        tanpin_wins=4,
        musuji_pushes=10,
        musuji_deal_ins=1,
        riichi_battle_exp_wins_x10000=45_000,
    )
    rich_b = MatchSeatStyleStats.from_raw_dict(rich_a.to_raw_dict())
    rich_b.haipai_dora_sum = 40
    rich_b.haipai_shanten_sum = 390
    rich_b.draw_eff_hits = 135
    rich_b.riichi_battle_wins = 3

    va, _ = compute_flat_ranking_metrics(
        rich_a, games=20, r1=6, r2=5, r3=5, r4=4, max_match_score=55000, tobi_count=0, mode="yonma"
    )
    vb, _ = compute_flat_ranking_metrics(
        rich_b, games=20, r1=6, r2=5, r3=5, r4=4, max_match_score=52000, tobi_count=0, mode="yonma"
    )
    assert va["goodWaitRate"] == round(30 / 44, 4)
    assert va["pinfuRate"] == 0.36
    assert va["tanpinRate"] == 0.16
    assert va["shantenBacktrackRate"] == 0.082
    assert va["sixBlockRate"] == 0.45
    assert va["damaTenpaiRate"] == 0.4
    assert va["damaToRiichiRate"] == 0.375
    assert va["musujiPushRate"] == 0.2
    assert va["musujiPushDealinRate"] == 0.1
    assert va["avgHaipaiShanten"] == 3.3
    assert va["drawEfficiencyRatio"] == 1.1
    assert va["riichiBattleExpectedWinRate"] == 0.45
    assert va["riichiBattleLuck"] == 15.0

    pool = {"a": va, "b": vb}
    attach_luck_deviation_scores(pool, mode="yonma")
    assert pool["a"]["overallLuckScore"] > pool["b"]["overallLuckScore"]
    # Same raw avgRank, so the unluckier bot earns a higher luck-adjusted rank delta.
    assert pool["b"]["luckAdjustedRankDelta"] > pool["a"]["luckAdjustedRankDelta"]


def test_dynamic_style_axis_scale_centers_pool_and_preserves_order() -> None:
    from bakkai_arena.server.style import compute_style_axis_scale

    pool = [(0.16, 0.095), (0.20, 0.110), (0.22, 0.120), (0.28, 0.135)]
    scale = compute_style_axis_scale(pool, mode="yonma")
    assert scale.dynamic is True
    assert scale.pool_size == 4
    assert scale.x_center == pytest.approx(0.215)
    assert scale.y_center == pytest.approx(0.115)

    p_lo = classify_bot_style(
        _stats_from_rates(kyokus=1000, furo_r=0.16, reach_r=0.22, agari_r=0.20, dealin_r=0.095),
        matches_analyzed=100,
        mode="yonma",
        axis_scale=scale,
    )
    p_hi = classify_bot_style(
        _stats_from_rates(kyokus=1000, furo_r=0.28, reach_r=0.22, agari_r=0.20, dealin_r=0.135),
        matches_analyzed=100,
        mode="yonma",
        axis_scale=scale,
    )
    assert p_lo.guardian == "玄武" and p_lo.x < 0.0 and p_lo.y < 0.0
    assert p_hi.guardian == "青龙" and p_hi.x > 0.0 and p_hi.y > 0.0
    # Strict linear monotonicity on furoRate / dealinRate independent of reachRate or pushRate.
    p_hi_low_reach = classify_bot_style(
        _stats_from_rates(kyokus=1000, furo_r=0.28, reach_r=0.12, agari_r=0.15, dealin_r=0.135, push_r=0.10),
        matches_analyzed=100,
        mode="yonma",
        axis_scale=scale,
    )
    assert p_hi_low_reach.x == pytest.approx(p_hi.x)
    assert p_hi_low_reach.y == pytest.approx(p_hi.y)
    ax = p_hi.to_dict()["axisScale"]
    assert ax["x"]["metric"] == "furoRate" and ax["y"]["metric"] == "dealinRate"
    assert ax["x"]["min"] < ax["x"]["center"] < ax["x"]["max"]
    assert ax["y"]["min"] < ax["y"]["center"] < ax["y"]["max"]


def test_patch_auth_me_updates_display_name_and_survives_oauth_login(tmp_path: Path) -> None:
    from bakkai_arena.server.app import _SESSION_COOKIE_NAME
    from bakkai_arena.server.oauth import OAuthProfile

    async def _run() -> None:
        cfg = ArenaServerConfig(mode="yonma", round_mode="south", rule_preset="tenhou", allow_open_registration=True)
        app = create_arena_app(data_dir=tmp_path / "arena_data", config=cfg)
        store: ArenaStore = app.state.store

        oauth_prof = OAuthProfile(
            provider="google",
            provider_user_id="g-998877",
            username="",
            display_name="Google Original",
            email="g@example.com",
            avatar_url="https://example.com/a.png",
        )
        user, token, created = store.upsert_oauth_user(oauth_prof)
        assert created is True
        bot, _ = store.register_bot("OAuthBot", owner_user_id=user.user_id)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Unauthenticated rejected
            assert (await client.patch("/api/auth/me", json={"displayName": "NoAuth"})).status_code == 401

            client.cookies.set(_SESSION_COOKIE_NAME, token)
            # Whitespace-only, control chars, and >32 chars rejected
            assert (await client.patch("/api/auth/me", json={"displayName": "   "})).status_code == 400
            assert (await client.patch("/api/auth/me", json={"displayName": "bad\u202ename"})).status_code == 400
            assert (await client.patch("/api/auth/me", json={"displayName": "字" * 33})).status_code == 400

            # Unicode nickname saved cleanly with collapsed spaces
            r = await client.patch("/api/auth/me", json={"displayName": "  雀圣   小白  "})
            assert r.status_code == 200
            payload = r.json()
            assert payload["ok"] is True
            assert payload["user"]["displayName"] == "雀圣 小白"
            assert payload["user"]["username"] == user.username

            # Reflected in /api/auth/me and /api/bots/{id} developer card
            me = (await client.get("/api/auth/me")).json()
            assert me["user"]["displayName"] == "雀圣 小白"
            dev = (await client.get(f"/api/bots/{bot.bot_id}?mode=yonma")).json()["developer"]
            assert dev["displayName"] == "雀圣 小白"
            assert dev["username"] is None
            assert dev["identities"][0]["username"] == ""

            # Re-signing in via Google OAuth must not overwrite the user's chosen nickname
            oauth_updated = OAuthProfile(
                provider="google",
                provider_user_id="g-998877",
                username="",
                display_name="Google Renamed Upstream",
                email="g@example.com",
                avatar_url="https://example.com/a.png",
            )
            re_user, _, re_created = store.upsert_oauth_user(oauth_updated)
            assert re_created is False
            assert re_user.display_name == "雀圣 小白"
            dev2 = (await client.get(f"/api/bots/{bot.bot_id}?mode=yonma")).json()["developer"]
            assert dev2["displayName"] == "雀圣 小白"

        store.close()

    asyncio.run(_run())





def test_register_bot_http_sets_explicit_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import json as _json
    import urllib.request
    from bakkai_arena.server.client import DEFAULT_HTTP_USER_AGENT, register_bot_http

    captured: list[urllib.request.Request] = []

    class _DummyResp(io.BytesIO):
        def __enter__(self) -> "_DummyResp":
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 10.0) -> _DummyResp:
        captured.append(req)
        return _DummyResp(_json.dumps({"bot": {"botId": "b1"}, "apiKey": "k1"}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    out = register_bot_http("https://bakkai-mahjong.com/arena", "TestBot")
    assert out["bot"]["botId"] == "b1"
    ua0 = captured[0].get_header("User-agent")
    assert ua0 == DEFAULT_HTTP_USER_AGENT and not ua0.startswith("Python-urllib")

    register_bot_http("https://bakkai-mahjong.com/arena", "TestBot", user_agent="custom-bot/2.0")
    assert captured[1].get_header("User-agent") == "custom-bot/2.0"



def test_privacy_anonymous_bot_bio_and_per_mode_quota(tmp_path: Path) -> None:
    from bakkai_arena.server.app import _SESSION_COOKIE_NAME
    from bakkai_arena.server.oauth import OAuthProfile

    async def _run() -> None:
        cfg = ArenaServerConfig(mode="yonma", round_mode="south", rule_preset="tenhou", allow_open_registration=True)
        app = create_arena_app(data_dir=tmp_path / "arena_data", config=cfg)
        store: ArenaStore = app.state.store

        # Simulated legacy Google OAuth user whose email prefix was captured into username/provider_username
        g_prof = OAuthProfile(
            provider="google",
            provider_user_id="g-leak-1",
            username="secret.gmail.prefix",
            display_name="Public Alias",
            email="secret.gmail.prefix@gmail.com",
            avatar_url="https://example.com/g.png",
        )
        g_user, g_token, _ = store.upsert_oauth_user(g_prof)
        other_user, other_token, _ = store.upsert_oauth_user(
            OAuthProfile(
                provider="github",
                provider_user_id="gh-other-2",
                username="other_dev",
                display_name="Other Dev",
                email="",
                avatar_url="",
            )
        )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Unauthenticated /api/auth/me advertises new defaults
            anon_me = (await client.get("/api/auth/me")).json()
            assert anon_me["maxBotsPerUser"] == 2
            assert anon_me["maxBotsPerMode"] == 1
            assert (await client.patch("/api/bots/bot-missing", json={"name": "Nope"})).status_code == 401

            client.cookies.set(_SESSION_COOKIE_NAME, g_token)
            # Empty PATCH rejected
            assert (await client.patch("/api/auth/me", json={})).status_code == 400

            # Register 1 yonma bot with description
            r_y = await client.post(
                "/api/bots/register",
                json={"name": "YonmaAlpha", "modeHint": "yonma", "description": "Line 1\nLine 2 雀魂"},
            )
            assert r_y.status_code == 200
            y_bot = r_y.json()["bot"]
            assert y_bot["description"] == "Line 1\nLine 2 雀魂"

            # Google provider_username & !oauth-only username are redacted even when NOT anonymous
            me = (await client.get("/api/auth/me")).json()
            assert me["user"]["isAnonymous"] is False
            assert me["identities"][0]["provider"] == "google"
            assert me["identities"][0]["username"] == ""

            detail = (await client.get(f"/api/bots/{y_bot['botId']}?mode=yonma")).json()
            assert detail["bot"]["description"] == "Line 1\nLine 2 雀魂"
            assert detail["bot"]["ownerUsername"] is None
            assert detail["developer"]["type"] == "user"
            assert detail["developer"]["displayName"] == "Public Alias"
            assert detail["developer"]["username"] is None
            assert detail["developer"]["identities"][0]["username"] == ""

            lb = (await client.get("/api/leaderboard?mode=yonma")).json()["bots"]
            y_entry = next(e for e in lb if e["botId"] == y_bot["botId"])
            assert y_entry["ownerUsername"] is None

            # Toggle anonymous mode ON
            r_on = await client.patch("/api/auth/me", json={"isAnonymous": True})
            assert r_on.status_code == 200
            assert r_on.json()["user"]["isAnonymous"] is True

            detail_anon = (await client.get(f"/api/bots/{y_bot['botId']}?mode=yonma")).json()
            assert detail_anon["bot"]["ownerUserId"] is None
            assert detail_anon["bot"]["ownerUsername"] is None
            assert detail_anon["developer"] == {
                "type": "anonymous",
                "userId": None,
                "username": None,
                "displayName": "Anonymous Developer",
                "avatarUrl": "",
                "joinedAtMs": None,
                "botCount": None,
                "identities": [],
            }
            lb_anon = (await client.get("/api/leaderboard?mode=yonma")).json()["bots"]
            y_entry_anon = next(e for e in lb_anon if e["botId"] == y_bot["botId"])
            assert y_entry_anon["ownerUserId"] is None
            assert y_entry_anon["ownerUsername"] is None

            # Owner's private /api/auth/me still includes their bot & ownerUserId
            me_anon = (await client.get("/api/auth/me")).json()
            assert me_anon["user"]["isAnonymous"] is True
            assert me_anon["bots"][0]["ownerUserId"] == g_user.user_id

            # Toggle anonymous mode OFF restores public displayName
            assert (await client.patch("/api/auth/me", json={"isAnonymous": False})).status_code == 200
            detail_back = (await client.get(f"/api/bots/{y_bot['botId']}?mode=yonma")).json()
            assert detail_back["developer"]["type"] == "user"
            assert detail_back["developer"]["displayName"] == "Public Alias"
            assert detail_back["developer"]["username"] is None

            # Per-mode quota: 2nd yonma rejected (409), both rejected (409), 1st sanma allowed (200)
            assert (await client.post("/api/bots/register", json={"name": "YonmaBeta", "modeHint": "yonma"})).status_code == 409
            assert (await client.post("/api/bots/register", json={"name": "DualBot", "modeHint": "both"})).status_code == 409
            r_s = await client.post("/api/bots/register", json={"name": "SanmaAlpha", "modeHint": "sanma"})
            assert r_s.status_code == 200
            s_bot = r_s.json()["bot"]
            assert (await client.post("/api/bots/register", json={"name": "SanmaBeta", "modeHint": "sanma"})).status_code == 409

            # PATCH /api/bots/{bot_id}: rename, update & clear bio, validation & collision
            assert (await client.patch(f"/api/bots/{y_bot['botId']}", json={})).status_code == 400
            assert (await client.patch(f"/api/bots/{y_bot['botId']}", json={"description": "bad\u202ebio"})).status_code == 400
            assert (await client.patch(f"/api/bots/{y_bot['botId']}", json={"description": "x" * 101})).status_code == 400
            assert (await client.patch(f"/api/bots/{y_bot['botId']}", json={"description": "字" * 100})).status_code == 200
            assert (await client.patch(f"/api/bots/{y_bot['botId']}", json={"name": "SanmaAlpha"})).status_code == 409

            r_upd = await client.patch(
                f"/api/bots/{y_bot['botId']}",
                json={"name": "YonmaPrime", "description": "Updated\nbio"},
            )
            assert r_upd.status_code == 200
            assert r_upd.json()["bot"]["name"] == "YonmaPrime"
            assert r_upd.json()["bot"]["description"] == "Updated\nbio"

            r_clr = await client.patch(f"/api/bots/{y_bot['botId']}", json={"description": "   "})
            assert r_clr.status_code == 200
            assert r_clr.json()["bot"]["description"] == ""

            # Switch to another user: 403 editing someone else's bot; `both` occupies both slots
            client.cookies.set(_SESSION_COOKIE_NAME, other_token)
            assert (await client.patch(f"/api/bots/{s_bot['botId']}", json={"name": "Hijack"})).status_code == 403
            r_both = await client.post("/api/bots/register", json={"name": "OtherBoth", "modeHint": "both"})
            assert r_both.status_code == 200
            assert (await client.post("/api/bots/register", json={"name": "OtherY", "modeHint": "yonma"})).status_code == 409
            assert (await client.post("/api/bots/register", json={"name": "OtherS", "modeHint": "sanma"})).status_code == 409
            me_other = (await client.get("/api/auth/me")).json()
            assert me_other["modeQuota"]["yonma"]["used"] == 1
            assert me_other["modeQuota"]["sanma"]["used"] == 1
            assert me_other["user"]["userId"] == other_user.user_id

        store.close()

    asyncio.run(_run())


def test_m7_py_analytics_kita_ippatsu_declaration_ron_honba_and_rate_gates() -> None:
    from bakkai_arena.protocol import MjaiBotAdapter
    from bakkai_arena.server.style import (
        _extract_match_analytics_from_mjai_py,
        compute_flat_ranking_metrics,
        summarize_career_stats,
    )

    # 1. protocol.py accepts "nukidora" alias alongside "kita" and "nuki"
    cands = [{"id": "0:0:pass", "kind": "Pass"}, {"id": "0:0:kita", "kind": "Kita", "pai": "N"}]
    assert MjaiBotAdapter.match_mjai_action_to_candidate({"type": "nukidora"}, cands, "0:0:pass") == "0:0:kita"

    # 2. Robbing kita preserves ippatsu (H13); next non-hora event clears ippatsu; kakan clears immediately
    rob_kita_evs = [
        {"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [35000] * 3},
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
        {"type": "reach_accepted", "actor": 0},
        {"type": "kita", "actor": 1, "pai": "N"},
        {"type": "hora", "actor": 0, "target": 1, "deltas": [32000, -32000, 0]},
        {"type": "end_kyoku"},
    ]
    st_rob, _ = _extract_match_analytics_from_mjai_py(rob_kita_evs, num_players=3)
    assert st_rob[0].ippatsu_wins == 1

    pass_kita_evs = [
        {"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [35000] * 3},
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
        {"type": "reach_accepted", "actor": 0},
        {"type": "kita", "actor": 1, "pai": "N"},
        {"type": "tsumo", "actor": 1, "pai": "2p"},
        {"type": "dahai", "actor": 1, "pai": "2p", "tsumogiri": True},
        {"type": "hora", "actor": 0, "target": 1, "deltas": [8000, -8000, 0]},
        {"type": "end_kyoku"},
    ]
    st_pass, _ = _extract_match_analytics_from_mjai_py(pass_kita_evs, num_players=3)
    assert st_pass[0].ippatsu_wins == 0

    chankan_evs = [
        {"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [25000] * 4},
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
        {"type": "reach_accepted", "actor": 0},
        {"type": "kakan", "actor": 1, "pai": "5p"},
        {"type": "hora", "actor": 0, "target": 1, "deltas": [8000, -8000, 0, 0]},
        {"type": "end_kyoku"},
    ]
    st_chk, _ = _extract_match_analytics_from_mjai_py(chankan_evs, num_players=4)
    assert st_chk[0].ippatsu_wins == 0

    # 3. Ron on riichi declaration discard (no reach_accepted) must NOT inflate deal_in_after_riichi;
    #    second hora in multi-ron with honba=2 must NOT subtract honba_bonus twice.
    decl_ron_evs = [
        {"type": "start_kyoku", "oya": 0, "honba": 2, "kyotaku": 0, "scores": [25000] * 4},
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "4s", "tsumogiri": False},
        {"type": "hora", "actor": 1, "target": 0, "deltas": [-8600, 8600, 0, 0]},
        {"type": "hora", "actor": 2, "target": 0, "deltas": [-8000, 0, 8000, 0]},
        {"type": "end_kyoku"},
    ]
    st_decl, _ = _extract_match_analytics_from_mjai_py(decl_ron_evs, num_players=4)
    assert st_decl[0].riichi == 0
    assert st_decl[0].deal_in_after_riichi == 0
    assert st_decl[1].mangan_wins == 1
    assert st_decl[2].mangan_wins == 1

    # 4. tobiRate uses total_games denominator (<= 1.0) and v2 zero-dora stats remain 0.0 (not None)
    v2_zero_dora = MatchSeatStyleStats(kyokus=8, discards=80, riichi=2, oya_kyokus=2, haipai_dora_sum=0)
    career = summarize_career_stats(
        v2_zero_dora,
        matches_analyzed=1,
        total_games=4,
        last_place_rate=0.25,
        tobi_count=2,
    )
    assert career["defense"]["tobiRate"] == 0.5
    assert career["luck"]["avgHaipaiDora"] == 0.0
    assert career["luck"]["ippatsuRate"] == 0.0

    flat, _ = compute_flat_ranking_metrics(
        v2_zero_dora, games=4, r1=1, r2=1, r3=1, r4=1, max_match_score=32000, tobi_count=2, mode="yonma"
    )
    assert flat["avgHaipaiDora"] == 0.0
    assert flat["haipaiDoraBurstRate"] == 0.0
    assert flat["ippatsuRate"] == 0.0
    assert flat["ippatsuTsumoRate"] == 0.0


def test_py_style_fallback_3p_sanma_tsumo_floors_and_negative_target() -> None:
    from bakkai_arena.server.style import _extract_match_analytics_from_mjai_py

    # 3P Sanma Tsumo floors: Ko (6k/9k/24k), Oya (8k/12k/32k), plus negative target guard (-1)
    evs = [
        {"type": "start_game"},
        # Kyoku 1 (oya=0): ko (seat 1) tsumos 6000 (4000/2000) -> mangan!
        {"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [35000] * 3},
        {"type": "hora", "actor": 1, "target": 1, "tsumo": True, "deltas": [-4000, 6000, -2000]},
        {"type": "end_kyoku"},
        # Kyoku 2 (oya=0): ko (seat 1) tsumos 9000 (6000/3000) -> mangan + haneman!
        {"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [35000] * 3},
        {"type": "hora", "actor": 1, "target": 1, "tsumo": True, "deltas": [-6000, 9000, -3000]},
        {"type": "end_kyoku"},
        # Kyoku 3 (oya=0): ko (seat 1) tsumos 24000 (16000/8000) -> mangan + haneman + yakuman!
        {"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [35000] * 3},
        {"type": "hora", "actor": 1, "target": 1, "tsumo": True, "deltas": [-16000, 24000, -8000]},
        {"type": "end_kyoku"},
        # Kyoku 4 (oya=0): oya (seat 0) tsumos 8000 (4000 all) -> mangan!
        {"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [35000] * 3},
        {"type": "hora", "actor": 0, "target": 0, "tsumo": True, "deltas": [8000, -4000, -4000]},
        {"type": "end_kyoku"},
        # Kyoku 5 (oya=0): oya (seat 0) tsumos 12000 (6000 all) -> mangan + haneman!
        {"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [35000] * 3},
        {"type": "hora", "actor": 0, "target": 0, "tsumo": True, "deltas": [12000, -6000, -6000]},
        {"type": "end_kyoku"},
        # Kyoku 6 (oya=0): oya (seat 0) tsumos 32000 (16000 all) -> mangan + haneman + yakuman!
        {"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [35000] * 3},
        {"type": "hora", "actor": 0, "target": 0, "tsumo": True, "deltas": [32000, -16000, -16000]},
        {"type": "end_kyoku"},
        # Kyoku 7 (oya=0): malformed negative target=-1 must NOT wrap around to deltas[-1]
        {"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [35000] * 3},
        {"type": "hora", "actor": 2, "target": -1, "deltas": [0, -1000, 1000]},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]
    st, _pairs = _extract_match_analytics_from_mjai_py(evs, num_players=3)
    assert st[1].mangan_wins == 3
    assert st[1].haneman_wins == 2
    assert st[1].yakuman_wins == 1
    assert st[0].mangan_wins == 3
    assert st[0].haneman_wins == 2
    assert st[0].yakuman_wins == 1
    assert st[2].wins == 1
    assert st[2].mangan_wins == 0


def test_disabled_bot_excluded_from_style_axis_scale(tmp_path: Path) -> None:
    store = ArenaStore(tmp_path / "disabled_axis")
    try:
        normal_bots = [store.register_bot(f"NormAxis-{i}")[0] for i in range(3)]
        outlier_bot, _ = store.register_bot("OutlierDisabledBot")
        seat_ids = [b.bot_id for b in normal_bots] + [outlier_bot.bot_id]

        normal_stats = [
            _stats_from_rates(kyokus=40, furo_r=0.20, reach_r=0.20, agari_r=0.22, dealin_r=0.10),
            _stats_from_rates(kyokus=40, furo_r=0.25, reach_r=0.20, agari_r=0.22, dealin_r=0.12),
            _stats_from_rates(kyokus=40, furo_r=0.30, reach_r=0.20, agari_r=0.22, dealin_r=0.14),
        ]
        outlier_stat = _stats_from_rates(kyokus=40, furo_r=0.95, reach_r=0.05, agari_r=0.10, dealin_r=0.55)

        store.record_finished_match(
            match_id="m-axis-1",
            mode="yonma",
            round_mode="south",
            rule_preset="tenhou",
            seed_hex="0000000000000001",
            started_at_ms=1000,
            ended_at_ms=2000,
            total_steps=40,
            seat_bot_ids=seat_ids,
            scores=[40000, 30000, 20000, 10000],
            ranks_1based=[1, 2, 3, 4],
            payoffs_pt=[50000, 10000, -20000, -40000],
            seat_timeouts=[0, 0, 0, 0],
            bkr_bytes=b"",
            seat_style_stats=[*normal_stats, outlier_stat],
        )

        before = store.get_bot_style(normal_bots[0].bot_id, mode="yonma")
        assert before is not None
        ax_before = before.to_dict()["axisScale"]
        assert ax_before["poolSize"] == 4
        assert ax_before["x"]["max"] > 0.8
        assert ax_before["y"]["max"] > 0.45

        # Admin-disable the outlier bot -> excluded from style axis scale & cache invalidated!
        store.update_bot_profile(outlier_bot.bot_id, is_disabled=True, is_admin=True)
        after = store.get_bot_style(normal_bots[0].bot_id, mode="yonma")
        assert after is not None
        ax_after = after.to_dict()["axisScale"]
        assert ax_after["poolSize"] == 3
        assert ax_after["x"]["max"] < 0.45
        assert ax_after["y"]["max"] < 0.25
    finally:
        store.close()

