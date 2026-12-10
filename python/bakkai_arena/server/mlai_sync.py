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
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from .mlai_roster import OFFICIAL_MLAI_BY_ID, resolve_official_bot_id
from .store import PT_SCALE, ArenaStore
from .style import extract_match_analytics_from_mjai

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
    models = f"foundation,{east_model_id}" if east_model_id and east_model_id != "foundation" else "foundation"
    return f"{reviewer_base}?src=bma_sim&id={sim_id}&p=0&m={models}"


def _seat_bot_id(seat: dict[str, Any]) -> str:
    if seat.get("is_fallback"):
        return "foundation"
    raw = str(seat.get("model_id") or seat.get("botId") or "").strip()
    canon = resolve_official_bot_id(raw)
    return canon if canon in OFFICIAL_MLAI_BY_ID else "foundation"


def sync_mleague_simulations_to_store(
    store: ArenaStore,
    sim_dir: Path,
    *,
    web_mleague_dir: Path | None = None,
    bundle_preset: str | None = None,
    reset_mlai: bool = False,
    sync_foundation_from_leaderboard: bool = True,
    reviewer_base: str = DEFAULT_REVIEWER_BASE,
) -> dict[str, Any]:
    """Import M-League 4-rotation shadow simulation bundles chronologically into `store`."""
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

    if reset_mlai:
        ml_ids = tuple(OFFICIAL_MLAI_BY_ID.keys())
        placeholders = ",".join("?" for _ in ml_ids)
        with store._lock, store._conn:
            # Remove only imported MLAI shadow simulation matches (preserve live Arena matches).
            ml_match_subq = (
                "SELECT match_id FROM matches "
                "WHERE mode = 'yonma' AND bkr_relpath = '' AND meta_json LIKE '%\"isMlSim\":true%'"
            )
            store._conn.execute(f"DELETE FROM bot_match_pair_events WHERE match_id IN ({ml_match_subq})")
            store._conn.execute(f"DELETE FROM bot_match_styles WHERE match_id IN ({ml_match_subq})")
            store._conn.execute(f"DELETE FROM bot_match_participants WHERE match_id IN ({ml_match_subq})")
            store._conn.execute(f"DELETE FROM matches WHERE match_id IN ({ml_match_subq})")
            store._conn.execute(
                f"""
                DELETE FROM bot_ratings
                WHERE mode = 'yonma'
                  AND bot_id IN ({placeholders})
                  AND NOT EXISTS (
                      SELECT 1 FROM bot_match_participants p
                      WHERE p.bot_id = bot_ratings.bot_id AND p.mode = 'yonma'
                  )
                """,
                ml_ids,
            )

    with store._lock:
        existing_ids = {
            str(r[0])
            for r in store._conn.execute("SELECT match_id FROM matches WHERE mode = 'yonma'").fetchall()
        }

    candidates: list[tuple[str, int, str, Path]] = []
    if sim_dir.is_dir():
        for game_dir in sim_dir.iterdir():
            if not game_dir.is_dir():
                continue
            bundle_gz = game_dir / "bundle.json.gz"
            if not bundle_gz.is_file():
                continue
            summary_file = game_dir / "summary.json"
            date_s = ""
            day_num = 0
            code = game_dir.name
            preset = ""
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
                    if target_preset and preset and preset != target_preset:
                        continue
                    if rots and all(str(r.get("sim_id") or f"{code}-r{r.get('rotation', 0)}") in existing_ids for r in rots):
                        continue
                except (OSError, ValueError):
                    pass
            candidates.append((date_s, day_num, code, bundle_gz))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    games_scanned = 0
    hanchans_imported = 0
    hanchans_skipped = 0
    errors = 0

    for _date_s, _day_num, code, bundle_gz in candidates:
        games_scanned += 1
        try:
            doc = json.loads(gzip.decompress(bundle_gz.read_bytes()).decode("utf-8"))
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
        for rot in rotations:
            r_idx = int(rot.get("rotation") or 0)
            sim_id = str(rot.get("sim_id") or f"{code}-r{r_idx}")
            if sim_id in existing_ids:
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
                bkr_file = replays_dir / f"{sim_id}.bkr"
                if bkr_file.is_file():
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

    foundation_synced = False
    if sync_foundation_from_leaderboard and isinstance(lb_payload, dict):
        fnd_rows = [
            b
            for b in (lb_payload.get("bots") or [])
            if resolve_official_bot_id(str(b.get("botId") or b.get("modelId") or "")) == "foundation"
        ]
        if fnd_rows:
            store.sync_mlai_leaderboard(fnd_rows, mode="yonma")
            foundation_synced = True

    return {
        "targetPreset": target_preset,
        "gamesScanned": games_scanned,
        "hanchansImported": hanchans_imported,
        "hanchansSkipped": hanchans_skipped,
        "errors": errors,
        "foundationSynced": foundation_synced,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill/sync M-League 4-rotation simulations into ArenaStore")
    parser.add_argument("--data-dir", required=True, help="ArenaStore data directory containing arena.db")
    parser.add_argument("--sim-dir", required=True, help="Directory holding <game_code>/bundle.json.gz")
    parser.add_argument("--web-mleague-dir", default="", help="Optional public mleague-sim directory (leaderboard.json + replays/)")
    parser.add_argument("--bundle-preset", default=None, help="Optional model bundle preset filter (defaults to leaderboard.json bundlePreset)")
    parser.add_argument("--all-presets", action="store_true", help="Import all bundle presets without filtering")
    parser.add_argument("--reset-mlai", action="store_true", help="Clear previously imported MLAI shadow sim matches before rebuilding")
    args = parser.parse_args(argv)

    store = ArenaStore(args.data_dir)
    try:
        res = sync_mleague_simulations_to_store(
            store,
            Path(args.sim_dir),
            web_mleague_dir=Path(args.web_mleague_dir) if args.web_mleague_dir else None,
            bundle_preset="" if args.all_presets else args.bundle_preset,
            reset_mlai=bool(args.reset_mlai),
        )
        print(json.dumps(res, ensure_ascii=False))
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
