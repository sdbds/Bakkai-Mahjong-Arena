"""Idempotent backfill / incremental sync of M-League 4-rotation shadow simulations
(`bundle.json.gz`) into `ArenaStore` (`matches`, `bot_match_participants`,
`bot_match_styles`, `bot_match_pair_events`, and official `pro_xx` OpenSkill ratings).

Usage:
    python -m bakkai_arena.server.mlai_sync \
        --data-dir /opt/bakkai-mahjong-arena/arena_data \
        --sim-dir /var/lib/bakkai-mleague-sim/simulations \
        --web-mleague-dir /opt/bakkai-mahjong-arena-web/mahjongarena/mleague-sim \
        [--reset-mlai]
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..bkr import _read_gzip_limited
from .mlai_roster import (
    FOUNDATION_BOT_IDS,
    FOUNDATION_CF_MATCH_SUFFIXES,
    OFFICIAL_MLAI_BY_ID,
    resolve_official_bot_id,
)
from .openskill import MU_DEFAULT, SIGMA_DEFAULT, OpenSkillRating, rate_ffa
from .store import PT_SCALE, ArenaStore
from .style import MatchSeatStyleStats, extract_match_analytics_from_mjai

# Extra foundation counterfactual sidecars stored beside `summary.json` / `bundle.json.gz`.
# Tuple format: `(foundation_bot_id, match_id_suffix, sidecar_filename)`.
EXTRA_FOUNDATION_SIDECARS: tuple[tuple[str, str, str], ...] = (
    ("miai-h-4p", "-miai-h-4p-s", "miai_h_4p.json"),
)

DEFAULT_REVIEWER_BASE = "https://aisdim.xyz/mahjong/"


def _match_timestamp_ms(game: dict[str, Any], rotation: int, generated_at: str) -> int:
    date_str = str(game.get("date") or "").strip()
    day_num = max(1, int(game.get("day_game_number") or 1))
    if len(date_str) == 10:
        try:
            dt = datetime.strptime(date_str, "%Y-%m-%d").replace(
                hour=10, minute=0, second=0, tzinfo=timezone.utc
            )
            return int((dt.timestamp() + (day_num - 1) * 7200 + int(rotation) * 60) * 1000)
        except ValueError:
            pass
    if generated_at:
        try:
            dt = datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
            return int(dt.timestamp() * 1000) + int(rotation) * 1000
        except ValueError:
            pass
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def _review_url(sim_id: str, east_model_id: str, reviewer_base: str = DEFAULT_REVIEWER_BASE) -> str:
    models = (
        f"foundation,{east_model_id}"
        if east_model_id and east_model_id not in ("foundation", "pro_00")
        else "foundation"
    )
    return f"{reviewer_base}?src=bma_sim&id={sim_id}&p=0&m={models}"


def _seat_bot_id(seat: dict[str, Any]) -> str:
    if seat.get("is_fallback"):
        return "pro_00"
    raw = str(seat.get("model_id") or seat.get("botId") or "").strip()
    canon = resolve_official_bot_id(raw)
    return canon if canon in OFFICIAL_MLAI_BY_ID else "pro_00"


def _parse_cf_pair_deal_ins(raw_pairs: Any) -> dict[tuple[int, int], tuple[int, int]]:
    out: dict[tuple[int, int], tuple[int, int]] = {}
    if not isinstance(raw_pairs, list):
        return out
    for item in raw_pairs:
        if isinstance(item, dict):
            ls = int(item.get("loser_seat", item.get("loser", -1)))
            ws = int(item.get("winner_seat", item.get("winner", -1)))
            cnt = int(item.get("count", 0))
            pts = int(item.get("pts_sum", item.get("pts", 0)))
        elif isinstance(item, (list, tuple)) and len(item) >= 4:
            ls, ws, cnt, pts = int(item[0]), int(item[1]), int(item[2]), int(item[3])
        else:
            continue
        if 0 <= ls < 4 and 0 <= ws < 4 and ls != ws and cnt > 0:
            prev = out.get((ls, ws))
            out[(ls, ws)] = (cnt, pts) if prev is None else (prev[0] + cnt, prev[1] + pts)
    return out


def _apply_foundation_cf_analytics_locked(
    store: ArenaStore,
    cf_id: str,
    *,
    target_seat: int,
    ended_at_ms: int,
    seats_raw: list[dict[str, Any]],
    seat_styles_raw: list[dict[str, Any]],
    pair_deal_ins_raw: Any,
    existing_seats_json: str | None = None,
    existing_meta_json: str | None = None,
    foundation_bot_id: str = "pro_00",
) -> bool:
    """Attach full 4-seat counterfactual scores, styles, and direct Ron events to an existing
    foundation counterfactual match row without touching any bot's OpenSkill rating (`bot_ratings`).
    """
    if len(seats_raw) != 4 or len(seat_styles_raw) != 4:
        return False
    prev_by_seat: dict[int, dict[str, Any]] = {}
    if existing_seats_json:
        try:
            for s in json.loads(existing_seats_json):
                if isinstance(s, dict) and s.get("seat") is not None:
                    prev_by_seat[int(s["seat"])] = s
        except ValueError:
            prev_by_seat = {}

    ordered_seats = sorted(seats_raw, key=lambda s: int(s.get("seat", 0)))
    seat_bot_ids: list[str] = []
    seat_records: list[dict[str, Any]] = []
    opp_rows: list[tuple[Any, ...]] = []
    self_updates: list[tuple[Any, ...]] = []
    style_seat_indices: list[int] = []
    fallback_fnd_seats: set[int] = set()
    for idx, sr in enumerate(ordered_seats):
        s_num = int(sr.get("seat", idx))
        bid = foundation_bot_id if s_num == target_seat else _seat_bot_id(sr)
        spec = OFFICIAL_MLAI_BY_ID.get(bid)
        score_val = int(sr.get("score") or 0)
        rk = int(sr.get("rank") or (idx + 1))
        pt_val = float(sr.get("points") if sr.get("points") is not None else sr.get("pt") or 0.0)
        pt_raw = int(round(pt_val * PT_SCALE))
        prev = prev_by_seat.get(s_num) or {}
        rec: dict[str, Any] = {
            "seat": s_num,
            "botId": bid,
            "modelId": bid,
            "name": spec.name if spec else bid,
            "names": dict(spec.names) if spec else None,
            "isAnchor": False,
            "isOfficial": True,
            "isMlModel": True,
            "score": score_val,
            "rank": rk,
            "payoffPt": pt_raw,
            "payoffRawPoints": pt_raw,
            "payoffPtUnit": "raw_points",
            "pt": round(pt_raw / PT_SCALE, 1),
            "ptUnit": "pt",
            "ptScale": int(PT_SCALE),
        }
        if s_num == target_seat:
            rec["isFoundation"] = True
            for k in ("ordinalBefore", "ordinalAfter", "ordinalDelta"):
                if k in prev:
                    rec[k] = prev[k]
            self_updates.append((score_val, rk, pt_raw, cf_id, s_num, foundation_bot_id))
            style_seat_indices.append(idx)
        else:
            if bid in FOUNDATION_BOT_IDS:
                rec["isFoundation"] = True
                fallback_fnd_seats.add(s_num)
            else:
                opp_rows.append((cf_id, s_num, bid, int(ended_at_ms), score_val, rk, pt_raw))
                style_seat_indices.append(idx)
        seat_bot_ids.append(bid)
        seat_records.append(rec)

    meta: dict[str, Any] = {}
    if existing_meta_json:
        try:
            loaded_meta = json.loads(existing_meta_json)
            if isinstance(loaded_meta, dict):
                meta = loaded_meta
        except ValueError:
            meta = {}
    meta["hasFoundationAnalytics"] = True
    meta["isFoundationCounterfactual"] = True
    meta["foundationBotId"] = foundation_bot_id
    meta["replacedSeat"] = int(target_seat)
    styles = [MatchSeatStyleStats.from_raw_dict(x) for x in seat_styles_raw]
    if styles and styles[0].kyokus > 0:
        meta["kyokus"] = int(styles[0].kyokus)
    pair_deal_ins = _parse_cf_pair_deal_ins(pair_deal_ins_raw)
    if fallback_fnd_seats and pair_deal_ins:
        pair_deal_ins = {
            (ls, ws): val
            for (ls, ws), val in pair_deal_ins.items()
            if ls not in fallback_fnd_seats and ws not in fallback_fnd_seats
        }

    store._conn.execute(
        "UPDATE matches SET seats_json = ?, meta_json = ? WHERE match_id = ?",
        (
            json.dumps(seat_records, ensure_ascii=False),
            json.dumps(meta, ensure_ascii=False, separators=(",", ":")),
            cf_id,
        ),
    )
    store._conn.execute(
        "DELETE FROM bot_match_participants WHERE match_id = ? AND bot_id = ? AND seat != ?",
        (cf_id, foundation_bot_id, target_seat),
    )
    if self_updates:
        store._conn.executemany(
            """
            UPDATE bot_match_participants
            SET score = ?, rank = ?, payoff_pt = ?
            WHERE match_id = ? AND seat = ? AND bot_id = ?
            """,
            self_updates,
        )
    if opp_rows:
        store._conn.executemany(
            """
            INSERT OR REPLACE INTO bot_match_participants (
                match_id, seat, bot_id, mode, ended_at_ms,
                score, rank, payoff_pt, ordinal_after, ordinal_delta, timeouts
            ) VALUES (?, ?, ?, 'yonma', ?, ?, ?, ?, NULL, NULL, 0)
            """,
            opp_rows,
        )
    store._conn.execute("DELETE FROM bot_match_styles WHERE match_id = ?", (cf_id,))
    store._insert_match_styles_locked(
        match_id=cf_id,
        mode="yonma",
        ended_at_ms=ended_at_ms,
        seat_bot_ids=seat_bot_ids,
        seat_styles=styles,
        seat_indices=style_seat_indices,
    )
    store._conn.execute("DELETE FROM bot_match_pair_events WHERE match_id = ?", (cf_id,))
    if pair_deal_ins:
        store._insert_match_pair_events_locked(
            match_id=cf_id,
            mode="yonma",
            ended_at_ms=ended_at_ms,
            seat_bot_ids=seat_bot_ids,
            pair_deal_ins=pair_deal_ins,
        )
    return True


def import_foundation_analytics_jsonl(
    store: ArenaStore,
    jsonl_path: Path,
) -> dict[str, int]:
    """Import precomputed foundation counterfactual 4-seat analytics from a `.jsonl` or `.jsonl.gz` file."""
    opener = gzip.open if str(jsonl_path).endswith(".gz") else open
    updated = 0
    missing = 0
    invalid = 0
    cf_like = " OR ".join(f"match_id LIKE '%{suf}%'" for _bid, suf in FOUNDATION_CF_MATCH_SUFFIXES)
    with store._lock:
        existing_map = {
            str(r["match_id"]): (int(r["ended_at_ms"]), str(r["seats_json"] or ""), str(r["meta_json"] or ""))
            for r in store._conn.execute(
                f"SELECT match_id, ended_at_ms, seats_json, meta_json FROM matches "
                f"WHERE mode = 'yonma' AND ({cf_like})"
            ).fetchall()
        }
    with opener(jsonl_path, "rt", encoding="utf-8") as fh:
        with store._lock:
            with store._conn:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except ValueError:
                        invalid += 1
                        continue
                    cf_id = str(rec.get("match_id") or "")
                    if not cf_id or cf_id not in existing_map:
                        missing += 1
                        continue
                    ts_ms, prev_seats_json, prev_meta_json = existing_map[cf_id]
                    inferred_fnd = str(rec.get("foundation_bot_id") or "")
                    if not inferred_fnd:
                        inferred_fnd = next(
                            (bid for bid, suf in FOUNDATION_CF_MATCH_SUFFIXES if suf in cf_id),
                            "pro_00",
                        )
                    ok = _apply_foundation_cf_analytics_locked(
                        store,
                        cf_id,
                        target_seat=int(rec.get("target_seat", rec.get("seat", 0))),
                        ended_at_ms=ts_ms,
                        seats_raw=rec.get("seats") or [],
                        seat_styles_raw=rec.get("seat_styles") or [],
                        pair_deal_ins_raw=rec.get("pair_deal_ins") or [],
                        existing_seats_json=prev_seats_json,
                        existing_meta_json=prev_meta_json,
                        foundation_bot_id=inferred_fnd,
                    )
                    if ok:
                        updated += 1
                    else:
                        invalid += 1
            if updated > 0:
                store._write_gen += 1
                store._analytics_gen += 1
    return {"updated": updated, "missing": missing, "invalid": invalid}


def _step_foundation_rating(
    f_rating: OpenSkillRating,
    opp_ratings: list[OpenSkillRating],
    rank_1based: int,
) -> OpenSkillRating:
    rk = max(1, min(4, int(rank_1based)))
    sorted_opps = sorted(opp_ratings, key=lambda r: r.mu, reverse=True)
    other_ranks = [r for r in (1, 2, 3, 4) if r != rk]
    post = rate_ffa(
        [f_rating, *sorted_opps],
        [rk, *other_ranks],
        pinned=[False, True, True, True],
    )
    return post[0]


def _rerate_yonma_locked(store: ArenaStore) -> None:
    """Replay affected matches in chronological order, excluding unrated counterfactuals."""
    conn = store._conn
    matches = conn.execute(
        """
        SELECT match_id, ended_at_ms, seats_json FROM matches
        WHERE mode = 'yonma' AND meta_json NOT LIKE '%"isFoundationCounterfactual":true%'
          AND match_id IN (
              SELECT match_id FROM bot_match_participants
              WHERE mode = 'yonma' AND bot_id IN (SELECT bot_id FROM affected_bots)
          )
        ORDER BY ended_at_ms, match_id
        """
    )
    for match in matches:
        seats = json.loads(match["seats_json"])
        _, history = store._rate_match_locked(
            "yonma", match["ended_at_ms"], [s["botId"] for s in seats],
            [int(s["rank"]) for s in seats],
            [int(s.get("payoffRawPoints", s.get("payoffPt", 0))) for s in seats],
            [int(s.get("timeouts", 0)) for s in seats],
        )
        for seat, rating in zip(seats, history):
            seat.update(rating)
        conn.execute("UPDATE matches SET seats_json = ? WHERE match_id = ?",
                     (json.dumps(seats, ensure_ascii=False), match["match_id"]))
        conn.executemany(
            """UPDATE bot_match_participants SET ordinal_after = ?, ordinal_delta = ?
               WHERE match_id = ? AND seat = ?""",
            [(s["ordinalAfter"], s["ordinalDelta"], match["match_id"], s["seat"]) for s in seats],
        )


def _recompute_foundation_cf_trajectory_locked(
    store: ArenaStore,
    foundation_bot_id: str,
    match_suffix: str,
) -> int:
    """Recompute chronological (`ended_at_ms ASC, match_id ASC`) OpenSkill `ordinal_after` /
    `ordinal_delta` trajectory for one foundation bot's counterfactual matches.

    This guarantees the bot's rating-history chart stays strictly monotonic and chronologically
    accurate even when counterfactual simulations are backfilled newest-to-oldest.
    """
    conn = store._conn
    rows = conn.execute(
        """
        SELECT p.match_id, p.seat, p.rank, p.ordinal_after, p.ordinal_delta, m.seats_json
        FROM bot_match_participants p
        JOIN matches m ON m.match_id = p.match_id
        WHERE p.mode = 'yonma'
          AND p.bot_id = ?
          AND p.match_id LIKE ?
        ORDER BY p.ended_at_ms ASC, p.match_id ASC
        """,
        (foundation_bot_id, f"%{match_suffix}%"),
    ).fetchall()
    if not rows:
        return 0
    rating_map: dict[str, OpenSkillRating] = {
        str(r["bot_id"]): OpenSkillRating(mu=float(r["mu"]), sigma=float(r["sigma"]))
        for r in conn.execute("SELECT bot_id, mu, sigma FROM bot_ratings WHERE mode = 'yonma'").fetchall()
    }
    default_r = OpenSkillRating(mu=MU_DEFAULT, sigma=SIGMA_DEFAULT)
    f_rating = OpenSkillRating(mu=MU_DEFAULT, sigma=SIGMA_DEFAULT)
    part_updates: list[tuple[float, float, str, int, str]] = []
    match_updates: list[tuple[str, str]] = []
    for r in rows:
        mid = str(r["match_id"])
        seat_num = int(r["seat"])
        rk = int(r["rank"])
        try:
            seats = json.loads(str(r["seats_json"] or "[]"))
        except ValueError:
            seats = []
        opp_ids = [
            str(s.get("botId") or "")
            for s in seats
            if isinstance(s, dict) and int(s.get("seat", -1)) != seat_num
        ]
        if len(opp_ids) < 3:
            opp_ids.extend([""] * (3 - len(opp_ids)))
        opp_ratings = [rating_map.get(oid, default_r) for oid in opp_ids[:3]]
        ord_before = f_rating.ordinal
        f_rating = _step_foundation_rating(f_rating, opp_ratings, rk)
        ord_after = f_rating.ordinal
        ord_delta = ord_after - ord_before
        new_after_4 = round(ord_after, 4)
        new_delta_4 = round(ord_delta, 4)
        old_after = r["ordinal_after"]
        old_delta = r["ordinal_delta"]
        if (
            old_after is None
            or old_delta is None
            or abs(float(old_after) - new_after_4) > 1e-6
            or abs(float(old_delta) - new_delta_4) > 1e-6
        ):
            part_updates.append((new_after_4, new_delta_4, mid, seat_num, foundation_bot_id))
            changed_seats = False
            for s in seats:
                if isinstance(s, dict) and int(s.get("seat", -1)) == seat_num:
                    s["ordinalBefore"] = round(ord_before, 2)
                    s["ordinalAfter"] = round(ord_after, 2)
                    s["ordinalDelta"] = round(ord_delta, 2)
                    changed_seats = True
                    break
            if changed_seats:
                match_updates.append((json.dumps(seats, ensure_ascii=False), mid))
    if part_updates:
        conn.executemany(
            """
            UPDATE bot_match_participants
            SET ordinal_after = ?, ordinal_delta = ?
            WHERE match_id = ? AND seat = ? AND bot_id = ?
            """,
            part_updates,
        )
    if match_updates:
        conn.executemany(
            "UPDATE matches SET seats_json = ? WHERE match_id = ?",
            match_updates,
        )
    return len(part_updates)


def _publish_simulations(store: ArenaStore, staged_db: Path, result: dict[str, Any]) -> None:
    """Publish a complete replacement in a single transaction without replacing the live DB."""
    with store._lock:
        conn = store._conn
        conn.execute("ATTACH DATABASE ? AS staged", (str(staged_db),))
        try:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                # Include both departing and arriving models, then all opponents whose
                # ratings depend on theirs. Unconnected live matches stay untouched.
                sims = """mode = 'yonma' AND bkr_relpath = '' AND meta_json LIKE '%"isMlSim":true%'"""
                rated = """meta_json NOT LIKE '%"isFoundationCounterfactual":true%'"""
                conn.execute(f"""
                    CREATE TEMP TABLE affected_bots AS
                    WITH RECURSIVE linked(bot_id) AS (
                        SELECT bot_id FROM staged.bot_match_participants
                        WHERE match_id IN (SELECT match_id FROM staged.matches WHERE {rated})
                        UNION
                        SELECT bot_id FROM bot_match_participants
                        WHERE match_id IN (SELECT match_id FROM matches WHERE {sims} AND {rated})
                        UNION
                        SELECT other.bot_id FROM linked
                        JOIN bot_match_participants p ON p.bot_id = linked.bot_id AND p.mode = 'yonma'
                        JOIN matches m ON m.match_id = p.match_id AND {rated}
                        JOIN bot_match_participants other ON other.match_id = p.match_id
                    )
                    SELECT bot_id FROM linked
                """)
                synced_fnds = list(result.get("syncedFoundationBotIds") or [])
                if not synced_fnds and result.get("foundationSynced"):
                    synced_fnds = ["pro_00"]
                kept_fnds: list[str] = []
                for fid in synced_fnds:
                    has_live_fnd = conn.execute(
                        f"""
                        SELECT 1 FROM bot_match_participants WHERE mode = 'yonma' AND bot_id = ?
                        AND match_id NOT IN (SELECT match_id FROM matches WHERE {sims}) LIMIT 1
                        """,
                        (fid,),
                    ).fetchone()
                    if not has_live_fnd:
                        kept_fnds.append(fid)
                result["syncedFoundationBotIds"] = kept_fnds
                result["foundationSynced"] = bool(kept_fnds)
                # External rating snapshots are not reconstructible from a partial history.
                # Only a fresh foundation snapshot can replace that model's missing baseline.
                if kept_fnds:
                    fnd_ph = ",".join("?" for _ in kept_fnds)
                    fnd_exempt_sql = f"AND r.bot_id NOT IN ({fnd_ph})"
                    fnd_exempt_params: tuple[Any, ...] = tuple(kept_fnds)
                else:
                    fnd_exempt_sql = ""
                    fnd_exempt_params = ()
                mismatch = conn.execute(
                    f"""
                    SELECT r.bot_id FROM bot_ratings r
                    WHERE r.mode = 'yonma' AND r.bot_id IN (SELECT bot_id FROM affected_bots)
                    {fnd_exempt_sql}
                    AND r.games_played != (
                        SELECT COUNT(*) FROM bot_match_participants p JOIN matches m USING(match_id)
                        WHERE p.mode = 'yonma' AND p.bot_id = r.bot_id AND {rated}
                    ) LIMIT 1
                    """,
                    fnd_exempt_params,
                ).fetchone()
                if mismatch:
                    raise ValueError(f"Cannot rebuild incomplete rating history for {mismatch[0]}")
                # The participant, style and pair rows cascade with their match.
                conn.execute(f"DELETE FROM matches WHERE {sims}")
                has_live = conn.execute("""
                    SELECT 1 FROM bot_match_participants
                    WHERE mode = 'yonma' AND bot_id IN (SELECT bot_id FROM affected_bots)
                    LIMIT 1
                """).fetchone() is not None
                for table in ("matches", "bot_match_participants", "bot_match_styles", "bot_match_pair_events"):
                    # Earlier database versions may have added columns in a different order.
                    columns = ",".join(r["name"] for r in conn.execute(f"PRAGMA staged.table_info({table})"))
                    conn.execute(f"INSERT INTO main.{table} ({columns}) SELECT {columns} FROM staged.{table}")
                conn.execute("""
                    DELETE FROM bot_ratings WHERE mode = 'yonma' AND bot_id IN (SELECT bot_id FROM affected_bots)
                """)
                if has_live:
                    _rerate_yonma_locked(store)
                if not has_live or kept_fnds:
                    if kept_fnds:
                        fnd_ph = ",".join("?" for _ in kept_fnds)
                        fnd_cond = f"bot_id IN ({fnd_ph})"
                        fnd_params: tuple[Any, ...] = (not has_live, *kept_fnds)
                    else:
                        fnd_cond = "0"
                        fnd_params = (not has_live,)
                    conn.execute(
                        f"""
                        INSERT OR REPLACE INTO bot_ratings (
                            bot_id, mode, mu, sigma, games_played, total_pt, sum_sq_pt,
                            rank1, rank2, rank3, rank4, timeouts, last_seen_ms
                        )
                        SELECT bot_id, mode, mu, sigma, games_played, total_pt, sum_sq_pt,
                               rank1, rank2, rank3, rank4, timeouts, last_seen_ms
                        FROM staged.bot_ratings WHERE mode = 'yonma' AND (
                            (? AND bot_id IN (SELECT bot_id FROM affected_bots)) OR ({fnd_cond})
                        )
                        """,
                        fnd_params,
                    )
                conn.execute("DROP TABLE affected_bots")
            store._write_gen += 1
            store._analytics_gen += 1
        finally:
            conn.execute("DETACH DATABASE staged")


def sync_mleague_simulations_to_store(
    store: ArenaStore,
    sim_dir: Path,
    *,
    web_mleague_dir: Path | None = None,
    bundle_preset: str | None = None,
    reset_mlai: bool = False,
    refresh_styles: bool = False,
    sync_foundation_from_leaderboard: bool = True,
    reviewer_base: str = DEFAULT_REVIEWER_BASE,
) -> dict[str, Any]:
    """Import M-League 4-rotation shadow simulation bundles chronologically into `store`."""
    if reset_mlai:
        if not sim_dir.is_dir():
            raise NotADirectoryError(sim_dir)
        with TemporaryDirectory(prefix="mlai-rebuild-") as work:
            with closing(ArenaStore(work)) as staged:
                result = sync_mleague_simulations_to_store(
                    staged, sim_dir, web_mleague_dir=web_mleague_dir, bundle_preset=bundle_preset,
                    sync_foundation_from_leaderboard=sync_foundation_from_leaderboard,
                    reviewer_base=reviewer_base,
                )
            if not result["hanchansImported"] or result["errors"] or result["hanchansSkipped"]:
                raise ValueError(f"Refusing to replace simulations from an empty or incomplete import: {result}")
            _publish_simulations(store, staged.db_path, result)
            return result

    lb_payload: dict[str, Any] | None = None
    replays_dir: Path | None = None
    if web_mleague_dir is not None:
        lb_file = web_mleague_dir / "leaderboard.json"
        if lb_file.is_file():
            try:
                lb_payload = json.loads(lb_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                lb_payload = None
        cand_replays = web_mleague_dir / "replays"
        if cand_replays.is_dir():
            replays_dir = cand_replays

    target_preset = bundle_preset
    if target_preset is None and isinstance(lb_payload, dict) and lb_payload.get("bundlePreset"):
        target_preset = str(lb_payload["bundlePreset"])

    with store._lock:
        existing_ids = {
            str(r[0])
            for r in store._conn.execute("SELECT match_id FROM matches WHERE mode = 'yonma'").fetchall()
        }

    candidates: list[tuple[str, int, str, Path]] = []
    sidecar_candidates: list[tuple[str, int, str, str, str, Path, Path]] = []
    if sim_dir.is_dir():
        for game_dir in sim_dir.iterdir():
            if not game_dir.is_dir():
                continue
            bundle_gz = game_dir / "bundle.json.gz"
            summary_file = game_dir / "summary.json"
            # A summary without its bundle is an incomplete game, not an unrelated directory.
            if not bundle_gz.is_file() and not summary_file.is_file():
                continue
            date_s = ""
            day_num = 0
            code = game_dir.name
            preset = ""
            skip_bundle = False
            if summary_file.is_file():
                try:
                    sm = json.loads(summary_file.read_text(encoding="utf-8"))
                    game = sm.get("game") or {}
                    mb = sm.get("model_bundle") or {}
                    date_s = str(game.get("date") or "")
                    day_num = int(game.get("day_game_number") or 0)
                    code = str(game.get("code") or game_dir.name)
                    preset = str(mb.get("preset") or "")
                    rots = sm.get("rotations") or []
                    pls = sm.get("players") or []
                    if target_preset and preset and preset != target_preset:
                        continue
                    rots_done = bool(rots) and all(
                        str(r.get("sim_id") or f"{code}-r{r.get('rotation', 0)}") in existing_ids
                        for r in rots
                    )
                    cf_ids = [
                        f"{code}-avg-s{int(p.get('seat', i))}"
                        for i, p in enumerate(pls)
                        if isinstance(p.get("avg_ai"), dict) and p["avg_ai"].get("rank") is not None
                    ]
                    cf_done = all(cid in existing_ids for cid in cf_ids)
                    if not refresh_styles and rots_done and cf_done:
                        skip_bundle = True
                except (OSError, ValueError):
                    pass
            if not skip_bundle:
                candidates.append((date_s, day_num, code, bundle_gz))
            for f_bot_id, f_suffix, sidecar_name in EXTRA_FOUNDATION_SIDECARS:
                sidecar_path = game_dir / sidecar_name
                if not sidecar_path.is_file():
                    continue
                if refresh_styles or any(
                    f"{code}{f_suffix}{seat_i}" not in existing_ids for seat_i in range(4)
                ):
                    sidecar_candidates.append(
                        (date_s, day_num, code, f_bot_id, f_suffix, sidecar_path, summary_file)
                    )

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    sidecar_candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    games_scanned = 0
    hanchans_imported = 0
    foundation_cf_imported = 0
    hanchans_skipped = 0
    errors = 0
    f_prof0 = store.get_bot("pro_00", mode="yonma")
    f_rating = (
        OpenSkillRating(mu=f_prof0.mu, sigma=f_prof0.sigma)
        if f_prof0 is not None and f_prof0.games_played > 0
        else OpenSkillRating(mu=MU_DEFAULT, sigma=SIGMA_DEFAULT)
    )
    f_spec = OFFICIAL_MLAI_BY_ID["pro_00"]

    for _date_s, _day_num, code, bundle_gz in candidates:
        games_scanned += 1
        try:
            doc = json.loads(_read_gzip_limited(bundle_gz).decode("utf-8"))
        except Exception:
            errors += 1
            continue
        game = doc.get("game") or {}
        mb = doc.get("model_bundle") or {}
        preset = str(mb.get("preset") or "")
        if target_preset and preset and preset != target_preset:
            continue
        rule_name = str(mb.get("rule_preset") or "mleague")
        rule_label = f"{rule_name} · {preset}" if preset else rule_name
        gen_at = str(doc.get("generated_at") or "")
        seed_hex = str(game.get("wall_fingerprint") or "")[:32] or "0" * 16
        date_str = str(game.get("date") or "")

        rotations = sorted(doc.get("rotations") or [], key=lambda r: int(r.get("rotation") or 0))
        if not rotations:
            errors += 1
            continue
        for rot in rotations:
            r_idx = int(rot.get("rotation") or 0)
            sim_id = str(rot.get("sim_id") or f"{code}-r{r_idx}")
            if sim_id in existing_ids:
                if refresh_styles:
                    raw_seats = sorted(rot.get("seats") or [], key=lambda s: int(s.get("seat") or 0))
                    events = rot.get("mjai_events") or []
                    if len(raw_seats) == 4 and events:
                        seat_bot_ids = [_seat_bot_id(s) for s in raw_seats]
                        seat_styles, pair_deal_ins = extract_match_analytics_from_mjai(events, num_players=4)
                        ts_ms = _match_timestamp_ms(game, r_idx, gen_at)
                        with store._lock:
                            with store._conn:
                                store._insert_match_styles_locked(
                                    match_id=sim_id,
                                    mode="yonma",
                                    ended_at_ms=ts_ms,
                                    seat_bot_ids=seat_bot_ids,
                                    seat_styles=seat_styles,
                                )
                                if pair_deal_ins:
                                    store._insert_match_pair_events_locked(
                                        match_id=sim_id,
                                        mode="yonma",
                                        ended_at_ms=ts_ms,
                                        seat_bot_ids=seat_bot_ids,
                                        pair_deal_ins=pair_deal_ins,
                                    )
                            store._write_gen += 1
                            store._analytics_gen += 1
                        hanchans_imported += 1
                    else:
                        hanchans_skipped += 1
                else:
                    hanchans_skipped += 1
                continue
            raw_seats = sorted(rot.get("seats") or [], key=lambda s: int(s.get("seat") or 0))
            if len(raw_seats) != 4:
                hanchans_skipped += 1
                continue
            seat_bot_ids = [_seat_bot_id(s) for s in raw_seats]
            scores = [int(s.get("score") or 0) for s in raw_seats]
            ranks = [int(s.get("rank") or (i + 1)) for i, s in enumerate(raw_seats)]
            payoffs_raw = [int(round(float(s.get("points") or 0.0) * PT_SCALE)) for s in raw_seats]
            events = rot.get("mjai_events") or []
            seat_styles, pair_deal_ins = extract_match_analytics_from_mjai(events, num_players=4)
            ts_ms = _match_timestamp_ms(game, r_idx, gen_at)

            meta: dict[str, Any] = {
                "isMlSim": True,
                "code": code,
                "rotation": r_idx,
                "date": date_str,
                "kyokus": int(rot.get("kyokus") or (seat_styles[0].kyokus if seat_styles else 0)),
                "reviewUrl": _review_url(sim_id, seat_bot_ids[0], reviewer_base),
            }
            if replays_dir is not None:
                replays_root = replays_dir.resolve()
                bkr_file = (replays_dir / f"{sim_id}.bkr").resolve()
                if bkr_file.is_relative_to(replays_root) and bkr_file != replays_root and bkr_file.is_file():
                    raw_bkr = bkr_file.read_bytes()
                    meta["bkrUrl"] = f"mleague-sim/replays/{sim_id}.bkr"
                    meta["bkrSizeBytes"] = len(raw_bkr)
                    meta["bkrSha256"] = hashlib.sha256(raw_bkr).hexdigest()

            store.record_finished_match(
                match_id=sim_id,
                mode="yonma",
                round_mode="south",
                rule_preset=rule_label,
                seed_hex=seed_hex,
                started_at_ms=ts_ms - 1800_000,
                ended_at_ms=ts_ms,
                total_steps=len(events),
                seat_bot_ids=seat_bot_ids,
                scores=scores,
                ranks_1based=ranks,
                payoffs_pt=payoffs_raw,
                seat_timeouts=[0, 0, 0, 0],
                bkr_bytes=b"",
                seat_style_stats=seat_styles,
                pair_deal_ins=pair_deal_ins,
                meta=meta,
            )
            existing_ids.add(sim_id)
            hanchans_imported += 1

        # Record `pro_00` (foundation base model) counterfactual `avg_ai` trajectory rows
        # without mutating the 3 opponent pros' 4-rotation records or head-to-head standings.
        players = sorted(doc.get("players") or [], key=lambda p: int(p.get("seat") or 0))
        if len(players) == 4:
            for p_idx, p in enumerate(players):
                avg = p.get("avg_ai")
                if not isinstance(avg, dict) or avg.get("rank") is None:
                    continue
                seat_num = int(p.get("seat", p_idx))
                cf_id = f"{code}-avg-s{seat_num}"
                has_avg_analytics = isinstance(avg.get("seats"), list) and isinstance(avg.get("seat_styles"), list)
                if cf_id in existing_ids:
                    if refresh_styles and has_avg_analytics:
                        ts_ms = _match_timestamp_ms(game, 10 + seat_num, gen_at)
                        updated_cf = False
                        with store._lock:
                            with store._conn:
                                prev_row = store._conn.execute(
                                    "SELECT seats_json, meta_json FROM matches WHERE match_id = ?",
                                    (cf_id,),
                                ).fetchone()
                                if prev_row is not None:
                                    updated_cf = _apply_foundation_cf_analytics_locked(
                                        store,
                                        cf_id,
                                        target_seat=seat_num,
                                        ended_at_ms=ts_ms,
                                        seats_raw=avg["seats"],
                                        seat_styles_raw=avg["seat_styles"],
                                        pair_deal_ins_raw=avg.get("pair_deal_ins") or [],
                                        existing_seats_json=str(prev_row["seats_json"] or ""),
                                        existing_meta_json=str(prev_row["meta_json"] or ""),
                                    )
                            if updated_cf:
                                store._write_gen += 1
                                store._analytics_gen += 1
                                foundation_cf_imported += 1
                    continue
                opp_ids = [
                    _seat_bot_id(q)
                    for q_idx, q in enumerate(players)
                    if int(q.get("seat", q_idx)) != seat_num
                ]
                if len(opp_ids) != 3:
                    continue
                opp_profs = store.get_bots_batch(opp_ids, mode="yonma")
                opp_ratings = [
                    OpenSkillRating(mu=opp_profs[oid].mu, sigma=opp_profs[oid].sigma)
                    if oid in opp_profs
                    else OpenSkillRating(mu=MU_DEFAULT, sigma=SIGMA_DEFAULT)
                    for oid in opp_ids
                ]
                rk = int(avg["rank"])
                score_val = int(avg.get("score") or 0)
                pt_raw = int(round(float(avg.get("points") or 0.0) * PT_SCALE))
                ord_before = f_rating.ordinal
                f_rating = _step_foundation_rating(f_rating, opp_ratings, rk)
                ord_after = f_rating.ordinal
                ts_ms = _match_timestamp_ms(game, 10 + seat_num, gen_at)
                seat_records: list[dict[str, Any]] = [
                    {
                        "seat": seat_num,
                        "botId": "pro_00",
                        "modelId": "pro_00",
                        "name": f_spec.name,
                        "names": dict(f_spec.names),
                        "isAnchor": False,
                        "isOfficial": True,
                        "isMlModel": True,
                        "isFoundation": True,
                        "score": score_val,
                        "rank": rk,
                        "payoffPt": pt_raw,
                        "payoffRawPoints": pt_raw,
                        "payoffPtUnit": "raw_points",
                        "pt": round(pt_raw / PT_SCALE, 1),
                        "ptUnit": "pt",
                        "ptScale": int(PT_SCALE),
                        "ordinalBefore": round(ord_before, 2),
                        "ordinalAfter": round(ord_after, 2),
                        "ordinalDelta": round(ord_after - ord_before, 2),
                    }
                ]
                for q_idx, q in enumerate(players):
                    qs = int(q.get("seat", q_idx))
                    if qs == seat_num:
                        continue
                    oid = _seat_bot_id(q)
                    ospec = OFFICIAL_MLAI_BY_ID.get(oid)
                    seat_records.append(
                        {
                            "seat": qs,
                            "botId": oid,
                            "modelId": oid,
                            "name": ospec.name if ospec else oid,
                            "names": dict(ospec.names) if ospec else None,
                            "isOfficial": True,
                            "isMlModel": True,
                            "score": None,
                            "rank": 0,
                        }
                    )
                cf_meta = {
                    "isMlSim": True,
                    "isFoundationCounterfactual": True,
                    "code": code,
                    "replacedSeat": seat_num,
                    "date": date_str,
                    "kyokus": int(avg.get("kyokus") or 0),
                }
                with store._lock:
                    with store._conn:
                        store._conn.execute(
                            """
                            INSERT OR IGNORE INTO matches (
                                match_id, mode, round_mode, rule_preset, seed_hex,
                                started_at_ms, ended_at_ms, total_steps, bkr_relpath,
                                bkr_size_bytes, bkr_sha256, seats_json, meta_json
                            ) VALUES (?, 'yonma', 'south', ?, ?, ?, ?, 0, '', 0, '', ?, ?)
                            """,
                            (
                                cf_id,
                                rule_label,
                                seed_hex,
                                ts_ms - 1800_000,
                                ts_ms,
                                json.dumps(seat_records, ensure_ascii=False),
                                json.dumps(cf_meta, ensure_ascii=False, separators=(",", ":")),
                            ),
                        )
                        store._conn.execute(
                            """
                            INSERT OR IGNORE INTO bot_match_participants (
                                match_id, seat, bot_id, mode, ended_at_ms,
                                score, rank, payoff_pt, ordinal_after, ordinal_delta, timeouts
                            ) VALUES (?, ?, 'pro_00', 'yonma', ?, ?, ?, ?, ?, ?, 0)
                            """,
                            (
                                cf_id,
                                seat_num,
                                ts_ms,
                                score_val,
                                rk,
                                pt_raw,
                                round(ord_after, 4),
                                round(ord_after - ord_before, 4),
                            ),
                        )
                        if has_avg_analytics:
                            _apply_foundation_cf_analytics_locked(
                                store,
                                cf_id,
                                target_seat=seat_num,
                                ended_at_ms=ts_ms,
                                seats_raw=avg["seats"],
                                seat_styles_raw=avg["seat_styles"],
                                pair_deal_ins_raw=avg.get("pair_deal_ins") or [],
                                existing_seats_json=json.dumps(seat_records, ensure_ascii=False),
                                existing_meta_json=json.dumps(cf_meta, ensure_ascii=False, separators=(",", ":")),
                            )
                    store._write_gen += 1
                    store._analytics_gen += 1
                existing_ids.add(cf_id)
                foundation_cf_imported += 1

    # Import extra foundation baseline sidecars (e.g. `miai_h_4p.json` -> `miai-h-4p`)
    # without needing to decompress `bundle.json.gz` or mutate existing `pro_00` / pro data.
    dirty_extra_foundations: set[tuple[str, str]] = set()
    for _date_s, _day_num, code, f_bot_id, f_suffix, sidecar_path, summary_file in sidecar_candidates:
        try:
            sc_doc = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except Exception:
            errors += 1
            continue
        by_seat = sc_doc.get("by_seat")
        if not isinstance(by_seat, list) or not by_seat:
            continue
        f_spec_extra = OFFICIAL_MLAI_BY_ID.get(f_bot_id)
        if f_spec_extra is None:
            continue
        sm_doc: dict[str, Any] = {}
        if summary_file.is_file():
            try:
                sm_doc = json.loads(summary_file.read_text(encoding="utf-8"))
            except Exception:
                sm_doc = {}
        game = sc_doc.get("game") or sm_doc.get("game") or {}
        mb = sm_doc.get("model_bundle") or sc_doc.get("model_bundle") or {}
        preset = str(mb.get("preset") or "")
        if target_preset and preset and preset != target_preset:
            continue
        rule_name = str(mb.get("rule_preset") or "mleague")
        rule_label = f"{rule_name} · {preset}" if preset else rule_name
        gen_at = str(sc_doc.get("generated_at") or sm_doc.get("generated_at") or "")
        seed_hex = str(game.get("wall_fingerprint") or "")[:32] or "0" * 16
        date_str = str(game.get("date") or "")

        for idx, entry in enumerate(by_seat):
            if not isinstance(entry, dict) or entry.get("rank") is None:
                continue
            seat_num = int(entry.get("seat", idx))
            cf_id = f"{code}{f_suffix}{seat_num}"
            has_analytics = isinstance(entry.get("seats"), list) and isinstance(entry.get("seat_styles"), list)
            ts_ms = _match_timestamp_ms(game, 20 + seat_num, gen_at)
            if cf_id in existing_ids:
                if refresh_styles and has_analytics:
                    updated_cf = False
                    with store._lock:
                        with store._conn:
                            prev_row = store._conn.execute(
                                "SELECT seats_json, meta_json FROM matches WHERE match_id = ?",
                                (cf_id,),
                            ).fetchone()
                            if prev_row is not None:
                                updated_cf = _apply_foundation_cf_analytics_locked(
                                    store,
                                    cf_id,
                                    target_seat=seat_num,
                                    ended_at_ms=ts_ms,
                                    seats_raw=entry["seats"],
                                    seat_styles_raw=entry["seat_styles"],
                                    pair_deal_ins_raw=entry.get("pair_deal_ins") or [],
                                    existing_seats_json=str(prev_row["seats_json"] or ""),
                                    existing_meta_json=str(prev_row["meta_json"] or ""),
                                    foundation_bot_id=f_bot_id,
                                )
                        if updated_cf:
                            store._write_gen += 1
                            store._analytics_gen += 1
                            foundation_cf_imported += 1
                continue

            rk = int(entry["rank"])
            score_val = int(entry.get("score") or 0)
            pt_raw = int(round(float(entry.get("points") or 0.0) * PT_SCALE))
            seat_records_extra: list[dict[str, Any]] = [
                {
                    "seat": seat_num,
                    "botId": f_bot_id,
                    "modelId": f_bot_id,
                    "name": f_spec_extra.name,
                    "names": dict(f_spec_extra.names),
                    "isAnchor": False,
                    "isOfficial": True,
                    "isMlModel": True,
                    "isFoundation": True,
                    "score": score_val,
                    "rank": rk,
                    "payoffPt": pt_raw,
                    "payoffRawPoints": pt_raw,
                    "payoffPtUnit": "raw_points",
                    "pt": round(pt_raw / PT_SCALE, 1),
                    "ptUnit": "pt",
                    "ptScale": int(PT_SCALE),
                }
            ]
            raw_seats_list = entry.get("seats") if isinstance(entry.get("seats"), list) else (sm_doc.get("players") or [])
            for q_idx, q in enumerate(raw_seats_list):
                if not isinstance(q, dict):
                    continue
                qs = int(q.get("seat", q_idx))
                if qs == seat_num:
                    continue
                oid = _seat_bot_id(q)
                ospec = OFFICIAL_MLAI_BY_ID.get(oid)
                seat_records_extra.append(
                    {
                        "seat": qs,
                        "botId": oid,
                        "modelId": oid,
                        "name": ospec.name if ospec else oid,
                        "names": dict(ospec.names) if ospec else None,
                        "isOfficial": True,
                        "isMlModel": True,
                        "score": int(q["score"]) if q.get("score") is not None else None,
                        "rank": int(q.get("rank") or 0),
                    }
                )
            cf_meta_extra = {
                "isMlSim": True,
                "isFoundationCounterfactual": True,
                "foundationBotId": f_bot_id,
                "code": code,
                "replacedSeat": seat_num,
                "date": date_str,
                "kyokus": int(entry.get("kyokus") or 0),
            }
            with store._lock:
                with store._conn:
                    store._conn.execute(
                        """
                        INSERT OR IGNORE INTO matches (
                            match_id, mode, round_mode, rule_preset, seed_hex,
                            started_at_ms, ended_at_ms, total_steps, bkr_relpath,
                            bkr_size_bytes, bkr_sha256, seats_json, meta_json
                        ) VALUES (?, 'yonma', 'south', ?, ?, ?, ?, 0, '', 0, '', ?, ?)
                        """,
                        (
                            cf_id,
                            rule_label,
                            seed_hex,
                            ts_ms - 1800_000,
                            ts_ms,
                            json.dumps(seat_records_extra, ensure_ascii=False),
                            json.dumps(cf_meta_extra, ensure_ascii=False, separators=(",", ":")),
                        ),
                    )
                    store._conn.execute(
                        """
                        INSERT OR IGNORE INTO bot_match_participants (
                            match_id, seat, bot_id, mode, ended_at_ms,
                            score, rank, payoff_pt, ordinal_after, ordinal_delta, timeouts
                        ) VALUES (?, ?, ?, 'yonma', ?, ?, ?, ?, NULL, NULL, 0)
                        """,
                        (
                            cf_id,
                            seat_num,
                            f_bot_id,
                            ts_ms,
                            score_val,
                            rk,
                            pt_raw,
                        ),
                    )
                    if has_analytics:
                        _apply_foundation_cf_analytics_locked(
                            store,
                            cf_id,
                            target_seat=seat_num,
                            ended_at_ms=ts_ms,
                            seats_raw=entry["seats"],
                            seat_styles_raw=entry["seat_styles"],
                            pair_deal_ins_raw=entry.get("pair_deal_ins") or [],
                            existing_seats_json=json.dumps(seat_records_extra, ensure_ascii=False),
                            existing_meta_json=json.dumps(cf_meta_extra, ensure_ascii=False, separators=(",", ":")),
                            foundation_bot_id=f_bot_id,
                        )
                store._write_gen += 1
                store._analytics_gen += 1
            existing_ids.add(cf_id)
            foundation_cf_imported += 1
            dirty_extra_foundations.add((f_bot_id, f_suffix))

    for f_bot_id, f_suffix in sorted(dirty_extra_foundations):
        with store._lock:
            with store._conn:
                _recompute_foundation_cf_trajectory_locked(store, f_bot_id, f_suffix)
            store._write_gen += 1
            store._analytics_gen += 1

    foundation_synced = False
    synced_foundation_ids: list[str] = []
    if sync_foundation_from_leaderboard and isinstance(lb_payload, dict):
        fnd_rows = [
            b
            for b in (lb_payload.get("bots") or [])
            if resolve_official_bot_id(str(b.get("botId") or b.get("modelId") or "")) in FOUNDATION_BOT_IDS
        ]
        if fnd_rows:
            sync_res = store.sync_mlai_leaderboard(fnd_rows, mode="yonma")
            synced_foundation_ids = list(sync_res.get("updatedBotIds") or [])
            foundation_synced = bool(synced_foundation_ids)

    return {
        "targetPreset": target_preset,
        "gamesScanned": games_scanned,
        "hanchansImported": hanchans_imported,
        "foundationCounterfactualsImported": foundation_cf_imported,
        "hanchansSkipped": hanchans_skipped,
        "errors": errors,
        "foundationSynced": foundation_synced,
        "syncedFoundationBotIds": synced_foundation_ids,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill/sync M-League 4-rotation simulations into ArenaStore")
    parser.add_argument("--data-dir", required=True, help="ArenaStore data directory containing arena.db")
    parser.add_argument("--sim-dir", default="", help="Directory holding <game_code>/bundle.json.gz")
    parser.add_argument("--foundation-analytics", default="", help="Optional .jsonl or .jsonl.gz of foundation counterfactual 4-seat analytics")
    parser.add_argument("--web-mleague-dir", default="", help="Optional public mleague-sim directory (leaderboard.json + replays/)")
    parser.add_argument("--bundle-preset", default=None, help="Optional model bundle preset filter (defaults to leaderboard.json bundlePreset)")
    parser.add_argument("--all-presets", action="store_true", help="Import all bundle presets without filtering")
    parser.add_argument("--reset-mlai", action="store_true", help="Clear previously imported MLAI shadow sim matches before rebuilding")
    parser.add_argument("--refresh-styles", action="store_true", help="Re-extract extended style counters and pair deal-ins for already imported matches")
    args = parser.parse_args(argv)

    store = ArenaStore(args.data_dir)
    try:
        out: dict[str, Any] = {}
        if args.sim_dir:
            out = sync_mleague_simulations_to_store(
                store,
                Path(args.sim_dir),
                web_mleague_dir=Path(args.web_mleague_dir) if args.web_mleague_dir else None,
                bundle_preset="" if args.all_presets else args.bundle_preset,
                reset_mlai=bool(args.reset_mlai),
                refresh_styles=bool(args.refresh_styles),
            )
        if args.foundation_analytics:
            out["foundationAnalyticsImport"] = import_foundation_analytics_jsonl(
                store, Path(args.foundation_analytics)
            )
        if not args.sim_dir and not args.foundation_analytics:
            parser.error("Either --sim-dir or --foundation-analytics is required")
        print(json.dumps(out, ensure_ascii=False))
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
