use std::collections::HashMap;

use arena_engine::event::EngineEvent;
use arena_engine::variant::GameStateVariant;
use arena_lut::action::{Action, Phase};
use arena_lut::lut::luts;
use serde_json::{Value, json};

use crate::bitpack::{EventWord32, MeldKindCompact, MeldPack32};
use crate::game::{Game, with_state};

fn push_game_word(game: &mut Game, word: EventWord32) {
    game.kyoku_event_words.push(word);
    game.match_event_words.push(word);
}

fn broadcast_pass_tile(game: &mut Game, actor: usize, t34: u8, np: usize) {
    if t34 >= 34 {
        return;
    }
    let bit = 1u64 << t34;
    for s in 0..np {
        if s != actor {
            game.temp_pass_mask64[s] |= bit;
            if game.tracked_riichi[s] {
                game.riichi_pass_mask64[s] |= bit;
            }
        }
    }
}

fn flush_pending_pass_tile(game: &mut Game, np: usize) {
    if let Some((actor, t34)) = game.pending_pass_tile.take() {
        broadcast_pass_tile(game, actor, t34, np);
    }
}

fn apply_event_word_tracking(
    game: &mut Game,
    ev: &EngineEvent,
    np: usize,
    rule: &arena_lut::rule::GameRule,
    sidx_hint: u8,
) -> Result<Vec<u8>, &'static str> {
    let mut physical = Vec::new();
    match ev {
        EngineEvent::StartKyoku {
            bakaze,
            honba,
            kyotaku,
            oya,
            dora_marker,
            tehais,
            ..
        } => {
            game.kyoku_event_words.clear();
            game.active_melds_packed = Default::default();
            game.own_river_mask64 = [0; 4];
            game.riichi_pass_mask64 = [0; 4];
            game.temp_pass_mask64 = [0; 4];
            game.pending_pass_tile = None;
            game.tracked_riichi = [false; 4];
            game.tracked_hands = Default::default();

            for (p, h) in tehais.iter().take(np).enumerate() {
                game.tracked_hands[p] = h.clone();
                game.tracked_hands[p].sort_unstable();
                physical.extend_from_slice(h);
            }
            push_game_word(
                game,
                EventWord32::kyoku_start(
                    *oya,
                    *dora_marker,
                    *bakaze,
                    *oya,
                    u16::from(*honba),
                    (*kyotaku).min(127) as u16,
                ),
            );
        }
        EngineEvent::Tsumo {
            actor,
            pai,
            rinshan,
        } => {
            flush_pending_pass_tile(game, np);
            if *rinshan {
                game.replacement_draws.push(*pai);
            } else {
                game.normal_draws.push(*pai);
            }
            let a = usize::from(*actor);
            game.temp_pass_mask64[a] = 0;
            game.tracked_hands[a].push(*pai);
            game.tracked_hands[a].sort_unstable();
            push_game_word(game, EventWord32::tsumo(*actor, *pai, *rinshan));
            physical.push(*pai);
        }
        EngineEvent::Dahai {
            actor,
            pai,
            tsumogiri,
            riichi,
        } => {
            let seat = usize::from(*actor);
            flush_pending_pass_tile(game, np);
            let slot = game.tracked_hands[seat]
                .iter()
                .position(|&x| x == *pai)
                .unwrap_or(0);
            if slot < game.tracked_hands[seat].len() {
                game.tracked_hands[seat].remove(slot);
            }
            game.temp_pass_mask64[seat] = 0;
            game.own_river_mask64[seat] |= 1u64 << (*pai >> 2);
            if *riichi {
                game.tracked_riichi[seat] = true;
            }
            game.pending_pass_tile = Some((seat, *pai >> 2));
            push_game_word(
                game,
                EventWord32::dahai(
                    *actor,
                    *pai,
                    *tsumogiri,
                    *riichi,
                    (slot.min(15)) as u8,
                    0,
                    0,
                ),
            );
            physical.push(*pai);
        }
        EngineEvent::ReachAccepted { actor } => {
            flush_pending_pass_tile(game, np);
            game.tracked_riichi[usize::from(*actor)] = true;
            push_game_word(game, EventWord32::riichi_accepted(*actor));
        }
        EngineEvent::Kita { actor, pai } => {
            flush_pending_pass_tile(game, np);
            let a = usize::from(*actor);
            if let Some(pos) = game.tracked_hands[a].iter().position(|&x| x == *pai) {
                game.tracked_hands[a].remove(pos);
            }
            game.pending_pass_tile = Some((a, *pai >> 2));
            push_game_word(game, EventWord32::kita(*actor, *pai, false, 0));
            physical.push(*pai);
        }
        EngineEvent::Chi {
            actor,
            target,
            pai,
            consumed,
        } => {
            flush_pending_pass_tile(game, np);
            let a = usize::from(*actor);
            game.temp_pass_mask64[a] = 0;
            for &ct in consumed {
                if let Some(p) = game.tracked_hands[a].iter().position(|&x| x == ct) {
                    game.tracked_hands[a].remove(p);
                }
            }
            let step_idx = game.kyoku_event_words.len() as u16;
            let mp = MeldPack32::pack_physical(
                MeldKindCompact::Chi,
                *actor,
                np as u8,
                Some(*target),
                Some(*pai),
                consumed,
                rule,
                step_idx,
            )?;
            game.active_melds_packed[a].push(mp);
            push_game_word(game, EventWord32::meld(*actor, *pai, mp));
            physical.extend_from_slice(consumed);
            physical.push(*pai);
        }
        EngineEvent::Pon {
            actor,
            target,
            pai,
            consumed,
        } => {
            flush_pending_pass_tile(game, np);
            let a = usize::from(*actor);
            game.temp_pass_mask64[a] = 0;
            for &ct in consumed {
                if let Some(p) = game.tracked_hands[a].iter().position(|&x| x == ct) {
                    game.tracked_hands[a].remove(p);
                }
            }
            let step_idx = game.kyoku_event_words.len() as u16;
            let mp = MeldPack32::pack_physical(
                MeldKindCompact::Pon,
                *actor,
                np as u8,
                Some(*target),
                Some(*pai),
                consumed,
                rule,
                step_idx,
            )?;
            game.active_melds_packed[a].push(mp);
            push_game_word(game, EventWord32::meld(*actor, *pai, mp));
            physical.extend_from_slice(consumed);
            physical.push(*pai);
        }
        EngineEvent::Daiminkan {
            actor,
            target,
            pai,
            consumed,
        } => {
            flush_pending_pass_tile(game, np);
            let a = usize::from(*actor);
            game.temp_pass_mask64[a] = 0;
            for &ct in consumed {
                if let Some(p) = game.tracked_hands[a].iter().position(|&x| x == ct) {
                    game.tracked_hands[a].remove(p);
                }
            }
            let step_idx = game.kyoku_event_words.len() as u16;
            let mp = MeldPack32::pack_physical(
                MeldKindCompact::Daiminkan,
                *actor,
                np as u8,
                Some(*target),
                Some(*pai),
                consumed,
                rule,
                step_idx,
            )?;
            game.active_melds_packed[a].push(mp);
            push_game_word(game, EventWord32::meld(*actor, *pai, mp));
            physical.extend_from_slice(consumed);
            physical.push(*pai);
        }
        EngineEvent::Ankan {
            actor, consumed, ..
        } => {
            flush_pending_pass_tile(game, np);
            let a = usize::from(*actor);
            game.temp_pass_mask64[a] = 0;
            for &ct in consumed {
                if let Some(p) = game.tracked_hands[a].iter().position(|&x| x == ct) {
                    game.tracked_hands[a].remove(p);
                }
            }
            let step_idx = game.kyoku_event_words.len() as u16;
            let mp = MeldPack32::pack_physical(
                MeldKindCompact::Ankan,
                *actor,
                np as u8,
                None,
                None,
                consumed,
                rule,
                step_idx,
            )?;
            game.active_melds_packed[a].push(mp);
            push_game_word(game, EventWord32::meld(*actor, consumed[0], mp));
            physical.extend_from_slice(consumed);
        }
        EngineEvent::Kakan {
            actor,
            pai,
            consumed,
            ..
        } => {
            flush_pending_pass_tile(game, np);
            let a = usize::from(*actor);
            game.temp_pass_mask64[a] = 0;
            if let Some(p) = game.tracked_hands[a].iter().position(|&x| x == *pai) {
                game.tracked_hands[a].remove(p);
            }
            let step_idx = game.kyoku_event_words.len() as u16;
            if let Some(pon_pos) = game.active_melds_packed[a]
                .iter()
                .position(|m| m.kind() == MeldKindCompact::Pon && m.base_tile34() == (*pai >> 2))
            {
                let up = game.active_melds_packed[a][pon_pos]
                    .upgrade_pon_to_kakan(*pai, rule, step_idx)?;
                game.active_melds_packed[a][pon_pos] = up;
                game.pending_pass_tile = Some((a, *pai >> 2));
                push_game_word(game, EventWord32::meld(*actor, *pai, up));
            }
            physical.extend_from_slice(consumed);
            if !physical.contains(pai) {
                physical.push(*pai);
            }
        }
        EngineEvent::Dora { dora_marker } => {
            push_game_word(game, EventWord32::dora(*dora_marker));
            physical.push(*dora_marker);
        }
        EngineEvent::Hora {
            actor, win_tile, ..
        } => {
            game.pending_pass_tile = None;
            let wtid = *win_tile;
            push_game_word(game, EventWord32::hora(*actor, wtid, sidx_hint));
            physical.push(wtid);
        }
        EngineEvent::Ryukyoku { draw_reason, .. } => {
            game.pending_pass_tile = None;
            push_game_word(game, EventWord32::ryukyoku(sidx_hint, *draw_reason));
        }
        EngineEvent::StartGame
        | EngineEvent::Reach { .. }
        | EngineEvent::EndKyoku
        | EngineEvent::EndGame { .. } => {}
    }
    Ok(physical)
}

/// Zero-JSON word & safe-mask tracker update for `Game::submit_binary_fast`.
pub fn capture_words_only(game: &mut Game, start: usize) {
    let evs: Vec<EngineEvent> =
        with_state!(game, s, s.events[start.min(s.events.len())..].to_vec());
    let rule = with_state!(game, s, s.rule);
    let np = game.state.num_players() as usize;
    let mut sidx = game.hand_results.len() as u8;
    for ev in &evs {
        let _ = apply_event_word_tracking(game, ev, np, &rule, sidx);
        if matches!(ev, EngineEvent::Hora { .. } | EngineEvent::Ryukyoku { .. }) {
            sidx = sidx.saturating_add(1);
        }
    }
    if with_state!(game, s, s.phase != Phase::WaitResponse) {
        flush_pending_pass_tile(game, np);
    }
}

pub fn capture(
    game: &mut Game,
    _before: Option<&Game>,
    _actions: &HashMap<u8, Action>,
    start: usize,
) -> Result<(), &'static str> {
    let evs: Vec<EngineEvent> =
        with_state!(game, s, s.events[start.min(s.events.len())..].to_vec());
    let hand_key = with_state!(game, s, s.wall.hand_index.to_string());
    let rule = with_state!(game, s, s.rule);
    let np = game.state.num_players() as usize;
    game.events.clear();

    for (offset, ev) in evs.iter().enumerate() {
        let index = start + offset;
        let sidx = game.hand_results.len() as u8;
        let mut physical = apply_event_word_tracking(game, ev, np, &rule, sidx)?;

        match ev {
            EngineEvent::Hora {
                actor,
                target,
                deltas,
                ura_markers,
                num_players,
                ..
            } => {
                let result = win_result(
                    game,
                    *actor,
                    *target,
                    &deltas[..usize::from(*num_players)],
                    ura_markers,
                )?;
                let wtid = result["winningTileId"]
                    .as_u64()
                    .ok_or("win result missing winningTileId")? as u8;
                physical.clear();
                physical.push(wtid);
                game.hand_results.push(result);
            }
            EngineEvent::Ryukyoku {
                reason,
                deltas,
                num_players,
                ..
            } => {
                game.hand_results.push(draw_result(
                    game,
                    reason,
                    &deltas[..usize::from(*num_players)],
                ));
            }
            _ => {}
        }

        let mjai_val: Value = if matches!(ev, EngineEvent::EndGame { .. }) {
            json!({"type": "end_game"})
        } else {
            let raw_mjai = ev.render_mjai(None, &rule);
            serde_json::from_str(&raw_mjai).map_err(|_| "engine event is invalid")?
        };
        game.events.push(json!({
            "index": index,
            "handKey": hand_key,
            "mjai": mjai_val,
            "physicalTileIds": physical,
        }));
    }

    if with_state!(game, s, s.phase != Phase::WaitResponse) {
        flush_pending_pass_tile(game, np);
    }
    Ok(())
}

fn win_result(
    game: &Game,
    winner: u8,
    target: u8,
    deltas: &[i32],
    ura_markers: &[u8],
) -> Result<Value, &'static str> {
    with_state!(game, s, {
        let score = s
            .win_results
            .get(&winner)
            .ok_or("engine win score is missing")?;
        let tile = if winner == target {
            s.drawn_tile
        } else {
            s.last_discard.map(|v| v.1)
        }
        .ok_or("engine winning tile is missing")?;
        let mut concealed = s.players[winner as usize].hand.clone();
        if let Some(index) = concealed.iter().position(|&id| id == tile) {
            concealed.remove(index);
        }
        let ura: Vec<u8> = ura_markers.to_vec();
        let player = &s.players[winner as usize];
        let held: Vec<u8> = concealed
            .iter()
            .copied()
            .chain(std::iter::once(tile))
            .chain(player.melds.iter().flat_map(|m| m.tiles.iter().copied()))
            .collect();
        let count_dora = |indicators: &[u8]| -> usize {
            indicators
                .iter()
                .map(|&indicator| {
                    let kind = if game.mode == "sanma" {
                        arena_engine::state_3p::game_mode::get_next_dora_tile(indicator / 4)
                    } else {
                        arena_lut::types::standard_next_dora_tile(indicator / 4)
                    };
                    held.iter().filter(|&&id| id / 4 == kind).count()
                        + if kind == 30 {
                            player.kita_tiles.len()
                        } else {
                            0
                        }
                })
                .sum()
        };
        let paid: i64 = deltas.iter().map(|&v| (-i64::from(v)).max(0)).sum();
        let honba = if winner == target || game.hand_results.is_empty() {
            s.honba as i64
        } else {
            0
        };
        let base_points = paid - honba * (s.rule.honba_unit as i64) * (s.players.len() as i64 - 1);
        if base_points <= 0 {
            return Err("engine base payment is invalid");
        }
        let seats = s.players.len() as u8;
        let closed: Vec<u8> = concealed
            .iter()
            .copied()
            .chain(std::iter::once(tile))
            .collect();
        let fu_parts = crate::fu::fu_parts(&crate::fu::FuHand {
            closed: &closed,
            melds: &player.melds,
            winning_tile: tile,
            tsumo: winner == target,
            round_wind: s.round_wind,
            seat_wind: (winner + seats - s.oya) % seats,
            yaku: &score.yaku,
            fu: score.fu,
        });
        Ok(json!({
            "type": "win",
            "winnerSeat": winner,
            "sourceSeat": if winner == target { None } else { Some(target) },
            "winningTileId": tile,
            "concealedIds": concealed,
            "deltas": deltas,
            "uraIds": ura,
            "score": {
                "han": score.han,
                "fu": score.fu,
                "yakuman": score.yakuman,
                "fuParts": fu_parts.map(|parts| parts.iter().map(crate::fu::FuPart::to_json).collect::<Vec<_>>()),
                "ronAgari": score.ron_agari,
                "tsumoAgariOya": score.tsumo_agari_oya,
                "tsumoAgariKo": score.tsumo_agari_ko,
                "yakuIds": score.yaku,
                "paoSeat": score.pao_payer,
                "basePoints": base_points,
                "yakuNames": score.yaku.iter().map(|&id| arena_lut::yaku::get_yaku_by_id(id)
                    .map(|y| y.name).ok_or("engine yaku name is missing")).collect::<Result<Vec<_>, _>>()?,
                "yakuUnits": score.yaku.iter().map(|&id| match id {
                    47 if s.rule.is_junsei_chuurenpoutou_double => 2,
                    48 if s.rule.is_suuankou_tanki_double => 2,
                    49 if s.rule.is_kokushi_musou_13machi_double => 2,
                    50 if s.rule.is_daisuushii_double => 2,
                    35..=50 => 1,
                    _ => 0,
                }).collect::<Vec<_>>(),
                "bonusCounts": {
                    "dora": count_dora(&s.wall.dora_indicators),
                    "ura": count_dora(&ura),
                    "aka": held.iter().filter(|&&id| s.rule.is_aka_tile(id)).count(),
                    "kita": player.kita_tiles.len(),
                }
            },
        }))
    })
}

fn draw_result(game: &Game, reason: &str, deltas: &[i32]) -> Value {
    let is_exhaustive = reason == "exhaustive_draw";
    let tenpai: Vec<usize> = if is_exhaustive {
        let lut = luts();
        match &game.state {
            GameStateVariant::FourPlayer(s) => s
                .players
                .iter()
                .enumerate()
                .filter_map(|(seat, p)| {
                    lut.is_tenpai(&p.counts34, &p.base5_codes, p.melds.len(), false)
                        .then_some(seat)
                })
                .collect(),
            GameStateVariant::ThreePlayer(s) => s
                .players
                .iter()
                .enumerate()
                .filter_map(|(seat, p)| {
                    lut.is_tenpai(&p.counts34, &p.base5_codes, p.melds.len(), true)
                        .then_some(seat)
                })
                .collect(),
        }
    } else {
        Vec::new()
    };
    let reveals: Vec<Value> = if is_exhaustive {
        with_state!(
            game,
            s,
            tenpai
                .iter()
                .map(|&seat| json!({"seat": seat, "concealedIds": s.players[seat].hand}))
                .collect()
        )
    } else {
        Vec::new()
    };
    let qualifying: Vec<usize> = if reason == "nagashimangan" {
        with_state!(
            game,
            s,
            s.players
                .iter()
                .enumerate()
                .filter_map(|(seat, p)| p.nagashi_eligible.then_some(seat))
                .collect()
        )
    } else {
        Vec::new()
    };
    json!({
        "type": "draw",
        "reason": reason,
        "deltas": deltas,
        "tenpaiSeats": tenpai,
        "reveals": reveals,
        "qualifyingSeats": qualifying,
    })
}
