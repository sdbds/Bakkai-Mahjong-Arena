//! Seat-masked public/player views and stateless RiichiLab-style match protocol (`bakkai.arena.protocol.v1`).
//!
//! Keeps room lifecycle, user authentication, action clock scheduling, and persistence in the
//! downstream game server while providing:
//! 1. `public_snapshot(game)` — spectator/broadcast-safe table snapshot (zero concealed hands or wall tiles).
//! 2. `seat_view(game, seat, since_log_idx)` — strictly masked player view (only `seat`'s own hand & masked MJAI log).
//! 3. `decision_request` / `pending_requests` — stateless action prompts with `requestId`, `revision`,
//!    optional `deadlineMs`, lossless physical/aka `candidates`, and `defaultCandidateId` timeout fallback.
//! 4. `submit_protocol` / `apply_timeout` — revision- and request-id-guarded action commits with structured receipts.

use arena_lut::action::{ActionType, Phase};
use arena_lut::parser::tid_to_mjai_with_rule;
use arena_lut::rule::GameRule;
use arena_lut::types::MeldType;
use serde_json::{Value, json};

use crate::bitpack::{SANMA_ABSENT_MASK34, compute_hand_bitmasks};
use crate::game::{Candidate, Game, with_state};
use crate::mahjax_lut::{encode34, luts};

pub const PROTOCOL_VERSION: &str = "bakkai.arena.protocol.v1";
pub const PUBLIC_SNAPSHOT_SCHEMA: &str = "bakkai.arena.public-snapshot.v1";
pub const SEAT_VIEW_SCHEMA: &str = "bakkai.arena.seat-view.v1";

#[inline]
pub fn request_id_for(match_id: &str, revision: u32, seat: u8) -> String {
    format!("{match_id}:rev{revision}:seat{seat}")
}

pub(crate) fn compute_public_unseen_and_exhausted(game: &Game) -> ([u32; 4], u64) {
    with_state!(game, s, {
        let np = s.players.len();
        let rule = s.rule;
        let mut vis34 = [0u8; 34];
        let mut vis_aka = [0u8; 3];
        if np == 3 {
            vis34[1..=7].fill(4);
        }
        let mut mark = |tid: u8| {
            let t34 = (tid >> 2) as usize;
            if t34 < 34 {
                vis34[t34] = vis34[t34].saturating_add(1).min(4);
                let g = t34 / 9;
                if rule.is_aka_tile(tid) && g < 3 {
                    vis_aka[g] = vis_aka[g].saturating_add(1);
                }
            }
        };
        for &dtid in &s.wall.dora_indicators {
            mark(dtid);
        }
        for p in &s.players {
            for &rtid in &p.discards {
                mark(rtid);
            }
            for &ktid in &p.kita_tiles {
                mark(ktid);
            }
            for m in &p.melds {
                // Note: tiles called from opponents' rivers were already counted in `p_src.discards`,
                // so only count tiles NOT equal to `m.called_tile` for open melds (all 4 for Ankan)!
                for &mtid in &m.tiles {
                    if !m.opened || m.called_tile != Some(mtid) {
                        mark(mtid);
                    }
                }
            }
        }
        let mut unseen = [0u8; 34];
        let mut exhausted = 0u64;
        for t in 0..34 {
            let rem = 4u8.saturating_sub(vis34[t]);
            unseen[t] = rem;
            if rem == 0 {
                exhausted |= 1u64 << t;
            }
        }
        let aka_cfg = [rule.aka_man, rule.aka_pin, rule.aka_sou];
        for g in 0..3 {
            if vis_aka[g] >= aka_cfg[g] {
                exhausted |= 1u64 << (37 + g);
            }
        }
        (encode34(&unseen), exhausted)
    })
}

fn public_hand_results(game: &Game, rule: &GameRule) -> Vec<Value> {
    game.hand_results
        .iter()
        .map(|res| {
            if res["type"] == "win" {
                let win_tid = res["winningTileId"].as_u64().unwrap_or(0) as u8;
                let concealed: Vec<String> = res["concealedIds"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| {
                                v.as_u64().map(|id| tid_to_mjai_with_rule(id as u8, rule))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let ura_markers: Vec<String> = res["uraIds"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| {
                                v.as_u64().map(|id| tid_to_mjai_with_rule(id as u8, rule))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                json!({
                    "type": "win",
                    "winnerSeat": res["winnerSeat"],
                    "sourceSeat": res["sourceSeat"],
                    "winningPai": tid_to_mjai_with_rule(win_tid, rule),
                    "concealedTiles": concealed,
                    "uraIndicators": ura_markers,
                    "deltas": res["deltas"],
                    "score": res["score"],
                })
            } else if res["type"] == "draw" {
                let reveals: Vec<Value> = res["reveals"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .map(|r| {
                                let tiles: Vec<String> = r["concealedIds"]
                                    .as_array()
                                    .map(|ids| {
                                        ids.iter()
                                            .filter_map(|v| {
                                                v.as_u64()
                                                    .map(|id| tid_to_mjai_with_rule(id as u8, rule))
                                            })
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                json!({"seat": r["seat"], "concealedTiles": tiles})
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                json!({
                    "type": "draw",
                    "reason": res["reason"],
                    "deltas": res["deltas"],
                    "tenpaiSeats": res["tenpaiSeats"],
                    "qualifyingSeats": res["qualifyingSeats"],
                    "reveals": reveals,
                })
            } else {
                res.clone()
            }
        })
        .collect()
}

/// Active seats visible to `viewer_seat` without leaking other seats' call/ron eligibility
/// during `Phase::WaitResponse`.
pub(crate) fn visible_active_seats(game: &Game, viewer_seat: Option<u8>) -> Vec<u8> {
    with_state!(game, s, {
        if s.is_done {
            return Vec::new();
        }
        let active = game.active_seats();
        if s.phase == Phase::WaitResponse {
            match viewer_seat {
                Some(v) if active.contains(&v) => vec![v],
                _ => Vec::new(),
            }
        } else {
            active
        }
    })
}

/// Strictly public table snapshot safe for spectator/lobby broadcast.
/// Never contains concealed hand tiles, wall order, or unrevealed ura-dora tiles.
pub fn public_snapshot(game: &Game) -> Value {
    with_state!(game, s, {
        let rule = s.rule;
        let pending_kita = s
            .pending_kan
            .as_ref()
            .filter(|(_, a)| a.action_type == ActionType::Kita)
            .and_then(|(seat, a)| a.tile.map(|t| (*seat, t)));
        let pending_added = s
            .pending_kan
            .as_ref()
            .filter(|(_, a)| a.action_type == ActionType::Kakan)
            .and_then(|(seat, a)| a.tile.map(|t| (*seat, t)));

        let players: Vec<Value> = s
            .players
            .iter()
            .enumerate()
            .map(|(seat, p)| {
                let has_drawn = seat == s.current_player as usize
                    && s.phase == Phase::WaitAct
                    && s.drawn_tile.is_some_and(|id| p.hand.contains(&id));
                let melds: Vec<Value> = p
                    .melds
                    .iter()
                    .map(|m| {
                        let proposed = pending_added
                            .filter(|(owner, tile)| *owner == seat as u8 && m.tiles.contains(tile));
                        let tiles: Vec<String> = m
                            .tiles
                            .iter()
                            .copied()
                            .filter(|id| proposed.is_none_or(|(_, tile)| *id != tile))
                            .map(|id| tid_to_mjai_with_rule(id, &rule))
                            .collect();
                        let kind = if proposed.is_some() {
                            "Pon"
                        } else {
                            match m.meld_type {
                                MeldType::Chi => "Chi",
                                MeldType::Pon => "Pon",
                                MeldType::Daiminkan => "KanOpen",
                                MeldType::Ankan => "KanClosed",
                                MeldType::Kakan => "KanAdded",
                            }
                        };
                        json!({
                            "kind": kind,
                            "tiles": tiles,
                            "calledPai": m.called_tile.map(|t| tid_to_mjai_with_rule(t, &rule)),
                            "fromSeat": if m.from_who < 0 { None } else { Some(m.from_who) },
                        })
                    })
                    .collect();

                let river: Vec<Value> = p
                    .discards
                    .iter()
                    .enumerate()
                    .map(|(idx, &tile)| {
                        let called_by = s.players.iter().enumerate().find_map(|(caller, cp)| {
                            cp.melds
                                .iter()
                                .any(|m| m.from_who == seat as i8 && m.called_tile == Some(tile))
                                .then_some(caller)
                        });
                        json!({
                            "index": idx,
                            "pai": tid_to_mjai_with_rule(tile, &rule),
                            "tsumogiri": !p.discard_from_hand.get(idx).copied().unwrap_or(false),
                            "riichiDeclaration": p.discard_is_riichi.get(idx).copied().unwrap_or(false),
                            "calledBy": called_by,
                        })
                    })
                    .collect();

                let north_tiles: Vec<String> = p
                    .kita_tiles
                    .iter()
                    .copied()
                    .filter(|&id| pending_kita != Some((seat as u8, id)))
                    .map(|id| tid_to_mjai_with_rule(id, &rule))
                    .collect();

                let melds_packed: Vec<u32> = game
                    .active_melds_packed
                    .get(seat)
                    .map(|ms| ms.iter().map(|m| m.raw()).collect())
                    .unwrap_or_default();

                json!({
                    "seat": seat,
                    "score": p.score,
                    "handCount": p.hand.len(),
                    "hasDrawn": has_drawn,
                    "melds": melds,
                    "meldsPacked": melds_packed,
                    "safeMask64": game.safe_mask64(seat),
                    "river": river,
                    "northTiles": north_tiles,
                    "riichiLevel": if p.double_riichi_declared { 2 } else if p.riichi_declared { 1 } else { 0 },
                    "riichiState": if p.riichi_stage || s.riichi_pending_acceptance == Some(seat as u8) {
                        "pending"
                    } else if p.riichi_declared {
                        "established"
                    } else {
                        "none"
                    }
                })
            })
            .collect();

        let match_result = if s.is_done {
            let scores: Vec<i32> = s.players.iter().map(|p| p.score).collect();
            let (ranks_0based, payoffs_pt) = rule.compute_ranks_and_payoffs(&scores);
            let ranks: Vec<usize> = ranks_0based.into_iter().map(|r| r + 1).collect();
            json!({"scores": scores, "ranks": ranks, "payoffsPt": payoffs_pt})
        } else {
            Value::Null
        };

        let dora_indicators: Vec<String> = s
            .wall
            .dora_indicators
            .iter()
            .map(|&id| tid_to_mjai_with_rule(id, &rule))
            .collect();
        let dora_indicator_ids: Vec<u8> = s.wall.dora_indicators.clone();
        let (public_unseen_base5, exhausted_mask64) = compute_public_unseen_and_exhausted(game);

        json!({
            "schema": PUBLIC_SNAPSHOT_SCHEMA,
            "revision": game.revision,
            "mode": game.mode,
            "phase": if s.is_done {
                "match-ended"
            } else if s.needs_initialize_next_round {
                "hand-ended"
            } else {
                "playing"
            },
            "turnSeat": s.current_player,
            "activeSeats": visible_active_seats(game, None),
            "responseWindow": s.phase == Phase::WaitResponse,
            "round": {
                "roundWind": s.round_wind,
                "handNumber": s.oya + 1,
                "dealerSeat": s.oya,
                "honba": s.honba,
                "riichiSticks": s.riichi_sticks,
            },
            "lastDiscard": s.last_discard.map(|(seat, tile)| json!({
                "seat": seat,
                "tileId": tile,
                "pai": tid_to_mjai_with_rule(tile, &rule),
            })),
            "doraIndicatorIds": dora_indicator_ids,
            "doraIndicators": dora_indicators,
            "publicUnseenBase5": public_unseen_base5,
            "exhaustedMask64": exhausted_mask64,
            "remainingDraws": s.wall.drawable_count,
            "players": players,
            "handResults": public_hand_results(game, &rule),
            "matchResult": match_result,
        })
    })
}

/// Strictly seat-masked view for `viewer_seat` using native `EventWord32` + Base-5 + `TileSet64` bitmasks
/// (zero MJAI string log serialization by default; pass `include_mjai = true` only for legacy MJAI bot bridges).
pub fn seat_view(
    game: &Game,
    viewer_seat: u8,
    since_event_idx: usize,
) -> Result<Value, &'static str> {
    seat_view_with_options(game, viewer_seat, since_event_idx, false, 0)
}

pub fn seat_view_with_options(
    game: &Game,
    viewer_seat: u8,
    since_event_idx: usize,
    include_mjai: bool,
    since_mjai_idx: usize,
) -> Result<Value, &'static str> {
    let np = game.state.num_players();
    if viewer_seat >= np {
        return Err("invalid-seat");
    }
    let mut base = public_snapshot(game);
    base["schema"] = json!(SEAT_VIEW_SCHEMA);
    base["viewerSeat"] = json!(viewer_seat);
    let viewer_active = visible_active_seats(game, Some(viewer_seat));
    base["responseWindow"] = json!(
        with_state!(game, s, s.phase == Phase::WaitResponse)
            && viewer_active.contains(&viewer_seat)
    );
    base["activeSeats"] = json!(viewer_active);

    with_state!(game, s, {
        let rule = s.rule;
        let is_sanma = np == 3;
        let v = viewer_seat as usize;
        let p = &s.players[v];
        let drawn = if v == s.current_player as usize && s.phase == Phase::WaitAct {
            s.drawn_tile.filter(|id| p.hand.contains(id))
        } else {
            None
        };
        let mut concealed = p.hand.clone();
        if let Some(dt) = drawn
            && let Some(pos) = concealed.iter().position(|&id| id == dt)
        {
            concealed.remove(pos);
        }
        let concealed_tiles: Vec<String> = concealed
            .iter()
            .map(|&id| tid_to_mjai_with_rule(id, &rule))
            .collect();

        let mut counts = [0u8; 34];
        let mut owned = [0u8; 34];
        let mut aka_pres = [false; 3];
        for &id in &p.hand {
            let k = (id / 4) as usize;
            counts[k] += 1;
            owned[k] += 1;
            if rule.is_aka_tile(id) && (k / 9) < 3 {
                aka_pres[k / 9] = true;
            }
        }
        for m in &p.melds {
            for &id in &m.tiles {
                let k = (id / 4) as usize;
                owned[k] = owned[k].saturating_add(1).min(4);
            }
        }
        let n_meld = p.melds.len();
        let codes = encode34(&counts);
        let shanten = if is_sanma {
            luts().shanten_3p(&counts, &codes, n_meld)
        } else {
            luts().shanten(&counts, &codes, n_meld)
        };
        let is_riichi = p.riichi_declared || p.riichi_stage;
        let bm = compute_hand_bitmasks(
            &counts,
            aka_pres,
            n_meld,
            is_riichi,
            rule.kuikae_forbidden,
            is_sanma,
        );

        let mut wmask = 0u64;
        let mut waits = Vec::new();
        let hand_sum: usize = counts.iter().map(|&c| c as usize).sum();
        if hand_sum + n_meld * 3 == 13 && shanten <= 0 {
            wmask = luts().wait_mask_34(&counts, &codes, n_meld, &owned);
            if is_sanma {
                wmask &= !SANMA_ABSENT_MASK34;
            }
            for k in 0..34u8 {
                if ((wmask >> k) & 1) != 0 {
                    waits.push(arena_lut::parser::tid_to_mjai_non_aka(k * 4));
                }
            }
        }
        let safe_mask = game.safe_mask64(v);

        let clamped_ev = since_event_idx.min(game.match_event_words.len());
        let event_words: Vec<u32> = game.match_event_words[clamped_ev..]
            .iter()
            .map(|w| w.mask_for_seat(viewer_seat).raw())
            .collect();

        base["ownHand"] = json!({
            "base5": codes,
            "presentMask64": bm.present.raw(),
            "waitMask64": wmask,
            "safeMask64": safe_mask,
            "ponMask64": bm.pon.raw(),
            "chiMask64": bm.chi.raw(),
            "kanMask64": bm.kan.raw(),
            "concealedIds": concealed,
            "concealedTiles": concealed_tiles,
            "drawnId": drawn,
            "drawnTile": drawn.map(|id| tid_to_mjai_with_rule(id, &rule)),
            "shanten": shanten,
            "waits": waits,
            "temporaryFuriten": p.missed_agari_doujun,
            "riichiFuriten": p.missed_agari_riichi,
        });
        base["eventWords"] = json!(event_words);
        base["nextEventIndex"] = json!(game.match_event_words.len());

        if include_mjai {
            let total_events = s.events.len();
            let clamped_start = since_mjai_idx.min(total_events);
            let mjai_events: Vec<Value> = s.events[clamped_start..]
                .iter()
                .map(|ev| {
                    let raw = ev.render_mjai(Some(viewer_seat), &rule);
                    serde_json::from_str(&raw).map_err(|_| "invalid seat mjai log")
                })
                .collect::<Result<Vec<_>, _>>()?;
            base["mjaiEvents"] = json!(mjai_events);
            base["nextLogIndex"] = json!(total_events);
        }
    });

    Ok(base)
}

fn candidate_to_protocol(game: &Game, seat: u8, c: &Candidate) -> Value {
    with_state!(game, s, {
        let rule = s.rule;
        let drawn = if seat == s.current_player && s.phase == Phase::WaitAct {
            s.drawn_tile
        } else {
            None
        };
        let is_discard = c.kind == "Discard" || c.kind == "RiichiDiscard";
        let tsumogiri = is_discard && c.tile_id.is_some() && c.tile_id == drawn;
        let consumed_strs: Vec<String> = c
            .consume_ids
            .iter()
            .map(|&id| tid_to_mjai_with_rule(id, &rule))
            .collect();
        json!({
            "id": c.id,
            "kind": c.kind,
            "tileId": c.tile_id,
            "pai": c.tile_id.map(|id| tid_to_mjai_with_rule(id, &rule)),
            "consumeIds": c.consume_ids,
            "consumed": consumed_strs,
            "sourceSeat": c.source_seat,
            "sourcePai": c.source_tile_id.map(|id| tid_to_mjai_with_rule(id, &rule)),
            "tsumogiri": tsumogiri,
            "riichi": c.kind == "RiichiDiscard",
        })
    })
}

/// Canonical fallback candidate ID when a player's action clock expires (`Pass` in `Respond`,
/// tsumogiri or last legal discard in `OwnTurn`).
pub fn default_timeout_candidate_id(game: &Game, seat: u8) -> Option<String> {
    let np = game.state.num_players();
    if seat >= np || game.pending.contains_key(&seat) {
        return None;
    }
    let menu = &game.menus[seat as usize];
    if menu.is_empty() {
        return None;
    }
    if let Some(pass) = menu.iter().find(|c| c.kind == "Pass") {
        return Some(pass.id.clone());
    }
    let drawn = with_state!(game, s, {
        if seat == s.current_player && s.phase == Phase::WaitAct {
            s.drawn_tile
        } else {
            None
        }
    });
    if let Some(dt) = drawn
        && let Some(tsumo_disc) = menu
            .iter()
            .find(|c| c.kind == "Discard" && c.tile_id == Some(dt))
    {
        return Some(tsumo_disc.id.clone());
    }
    if let Some(disc) = menu.iter().rev().find(|c| c.kind == "Discard") {
        return Some(disc.id.clone());
    }
    menu.last().map(|c| c.id.clone())
}

/// Build a RiichiLab-style stateless `DecisionRequest` envelope for `seat` (or `None` if `seat` is not currently acting).
pub fn decision_request(
    game: &Game,
    match_id: &str,
    seat: u8,
    deadline_ms: Option<u64>,
    since_event_idx: usize,
) -> Result<Option<Value>, &'static str> {
    decision_request_with_options(game, match_id, seat, deadline_ms, since_event_idx, false, 0)
}

pub fn decision_request_with_options(
    game: &Game,
    match_id: &str,
    seat: u8,
    deadline_ms: Option<u64>,
    since_event_idx: usize,
    include_mjai: bool,
    since_mjai_idx: usize,
) -> Result<Option<Value>, &'static str> {
    let np = game.state.num_players();
    if seat >= np {
        return Err("invalid-seat");
    }
    if !game.active_seats().contains(&seat) {
        return Ok(None);
    }
    let resp_window = with_state!(game, s, s.phase == Phase::WaitResponse);
    let view = seat_view_with_options(game, seat, since_event_idx, include_mjai, since_mjai_idx)?;
    let candidates: Vec<Value> = game.menus[seat as usize]
        .iter()
        .map(|c| candidate_to_protocol(game, seat, c))
        .collect();
    let default_id = default_timeout_candidate_id(game, seat)
        .ok_or("missing default candidate for active seat")?;

    Ok(Some(json!({
        "protocol": PROTOCOL_VERSION,
        "matchId": match_id,
        "requestId": request_id_for(match_id, game.revision, seat),
        "revision": game.revision,
        "seat": seat,
        "phase": if resp_window { "Respond" } else { "OwnTurn" },
        "deadlineMs": deadline_ms,
        "defaultCandidateId": default_id,
        "candidates": candidates,
        "view": view,
    })))
}

/// Build `DecisionRequest` envelopes for all currently active seats.
pub fn pending_requests(
    game: &Game,
    match_id: &str,
    deadline_ms: Option<u64>,
    since_event_idx: usize,
) -> Result<Vec<Value>, &'static str> {
    pending_requests_with_options(game, match_id, deadline_ms, since_event_idx, false, 0)
}

pub fn pending_requests_with_options(
    game: &Game,
    match_id: &str,
    deadline_ms: Option<u64>,
    since_event_idx: usize,
    include_mjai: bool,
    since_mjai_idx: usize,
) -> Result<Vec<Value>, &'static str> {
    let mut out = Vec::new();
    for seat in game.active_seats() {
        if let Some(req) = decision_request_with_options(
            game,
            match_id,
            seat,
            deadline_ms,
            since_event_idx,
            include_mjai,
            since_mjai_idx,
        )? {
            out.push(req);
        }
    }
    Ok(out)
}

/// Validate and apply a player's `ActionSubmission`, returning `(ActionReceipt, committed_internal_frames)`.
pub fn submit_protocol_with_frames(
    game: &mut Game,
    match_id: &str,
    seat: u8,
    candidate_id: &str,
    revision: u32,
    request_id: Option<&str>,
) -> Result<(Value, Vec<Value>), &'static str> {
    let np = game.state.num_players();
    let make_receipt = |g: &Game, accepted: bool, status: &str, reason: Option<&str>| {
        let match_ended = with_state!(g, s, s.is_done);
        json!({
            "protocol": PROTOCOL_VERSION,
            "matchId": match_id,
            "requestId": request_id
                .map(str::to_owned)
                .unwrap_or_else(|| request_id_for(match_id, revision, seat)),
            "seat": seat,
            "submittedRevision": revision,
            "currentRevision": g.revision,
            "accepted": accepted,
            "status": status,
            "reason": reason,
            "candidateId": candidate_id,
            "activeSeats": visible_active_seats(g, Some(seat)),
            "matchEnded": match_ended,
        })
    };

    if seat >= np {
        return Ok((
            make_receipt(game, false, "rejected", Some("invalid-seat")),
            Vec::new(),
        ));
    }
    if revision != game.revision {
        return Ok((
            make_receipt(game, false, "rejected", Some("stale-revision")),
            Vec::new(),
        ));
    }
    let expected_req = request_id_for(match_id, game.revision, seat);
    if let Some(rid) = request_id
        && rid != expected_req
    {
        return Ok((
            make_receipt(game, false, "rejected", Some("request-id-mismatch")),
            Vec::new(),
        ));
    }
    if game.pending.contains_key(&seat) {
        return Ok((
            make_receipt(game, false, "rejected", Some("already-submitted")),
            Vec::new(),
        ));
    }
    if game.menus[seat as usize].is_empty() {
        return Ok((
            make_receipt(game, false, "rejected", Some("inactive-seat")),
            Vec::new(),
        ));
    }

    let prev_rev = game.revision;
    let raw_out = game.submit(revision, seat, candidate_id)?;
    if raw_out["accepted"] != true {
        let reason = raw_out["reason"].as_str().unwrap_or("invalid-candidate");
        return Ok((
            make_receipt(game, false, "rejected", Some(reason)),
            Vec::new(),
        ));
    }
    let (status, committed_frames) = if game.revision > prev_rev {
        let fs = raw_out["frames"].as_array().cloned().unwrap_or_default();
        ("applied", fs)
    } else {
        ("accepted_pending", Vec::new())
    };
    Ok((make_receipt(game, true, status, None), committed_frames))
}

/// Validate and apply a player's `ActionSubmission`, returning a structured `ActionReceipt` with zero private leakage.
pub fn submit_protocol(
    game: &mut Game,
    match_id: &str,
    seat: u8,
    candidate_id: &str,
    revision: u32,
    request_id: Option<&str>,
) -> Result<Value, &'static str> {
    submit_protocol_with_frames(game, match_id, seat, candidate_id, revision, request_id)
        .map(|(receipt, _)| receipt)
}

/// Apply the canonical timeout fallback action for `seat` and return `(ActionReceipt, committed_internal_frames)`.
pub fn apply_timeout_with_frames(
    game: &mut Game,
    match_id: &str,
    seat: u8,
    expected_revision: Option<u32>,
) -> Result<(Value, Vec<Value>), &'static str> {
    let rev = expected_revision.unwrap_or(game.revision);
    if rev != game.revision {
        return submit_protocol_with_frames(game, match_id, seat, "", rev, None);
    }
    let Some(default_cid) = default_timeout_candidate_id(game, seat) else {
        return submit_protocol_with_frames(game, match_id, seat, "", rev, None);
    };
    submit_protocol_with_frames(game, match_id, seat, &default_cid, rev, None)
}

/// Apply the canonical timeout fallback action for `seat`, guarded against late-timer revision races.
pub fn apply_timeout(
    game: &mut Game,
    match_id: &str,
    seat: u8,
    expected_revision: Option<u32>,
) -> Result<Value, &'static str> {
    apply_timeout_with_frames(game, match_id, seat, expected_revision).map(|(receipt, _)| receipt)
}
