use arena_lut::action::{ActionType, Phase};
use arena_lut::types::MeldType;
use serde_json::{Value, json};

use crate::game::{Game, with_state};

pub fn frame(game: &Game) -> Value {
    with_state!(game, s, {
        let pending_kita = s
            .pending_kan
            .as_ref()
            .filter(|(_, a)| a.action_type == ActionType::Kita)
            .map(|(seat, action)| (*seat, action.tile.unwrap()));
        let pending_added = s
            .pending_kan
            .as_ref()
            .filter(|(_, a)| a.action_type == ActionType::Kakan)
            .map(|(seat, action)| (*seat, action.tile.unwrap()));
        let players: Vec<Value> = s.players.iter().enumerate().map(|(seat, p)| {
            let drawn = if seat == s.current_player as usize && s.phase == Phase::WaitAct {
                s.drawn_tile.filter(|id| p.hand.contains(id))
            } else { None };
            let mut concealed = p.hand.clone();
            if let Some(tile) = drawn {
                if let Some(index) = concealed.iter().position(|&id| id == tile) {
                    concealed.remove(index);
                }
            }
            let melds: Vec<Value> = p.melds.iter().enumerate().map(|(index, m)| {
                let proposed = pending_added.filter(|(owner, tile)| *owner == seat as u8 && m.tiles.contains(tile));
                let tiles: Vec<u8> = m.tiles.iter().copied().filter(|id| proposed.is_none_or(|(_, tile)| *id != tile)).collect();
                json!({
                "id": format!("{}:{}:{}", s.wall.hand_index, seat, index),
                "kind": if proposed.is_some() { "Pon" } else { match m.meld_type { MeldType::Chi => "Chi", MeldType::Pon => "Pon",
                    MeldType::Daiminkan => "KanOpen", MeldType::Ankan => "KanClosed", MeldType::Kakan => "KanAdded" } },
                "tileIds": tiles,
                "calledTileId": m.called_tile,
                "fromSeat": if m.from_who < 0 { None } else { Some(m.from_who) },
            }) }).collect();
            let river: Vec<Value> = p.discards.iter().enumerate().map(|(index, tile)| json!({
                "index": index, "tileId": tile,
                "fromDraw": !p.discard_from_hand[index],
                "riichiDeclaration": p.discard_is_riichi[index],
                "calledBy": s.players.iter().enumerate().find_map(|(caller, p)|
                    p.melds.iter().any(|m| m.from_who == seat as i8 && m.called_tile == Some(*tile)).then_some(caller)),
            })).collect();
            json!({
                "seat": seat, "concealedIds": concealed, "drawnId": drawn,
                "melds": melds, "river": river,
                "northIds": p.kita_tiles.iter().copied().filter(|&id| pending_kita != Some((seat as u8, id))).collect::<Vec<_>>(),
                "score": p.score,
                "riichiLevel": if p.double_riichi_declared { 2 } else if p.riichi_declared { 1 } else { 0 },
                "riichiState": if p.riichi_stage || s.riichi_pending_acceptance == Some(seat as u8) { "pending" }
                    else if p.riichi_declared { "established" } else { "none" },
            })
        }).collect();
        let match_result = if s.is_done {
            let scores: Vec<i32> = s.players.iter().map(|p| p.score).collect();
            let (ranks_0based, _) = s.rule.compute_ranks_and_payoffs(&scores);
            let ranks: Vec<usize> = ranks_0based.into_iter().map(|r| r + 1).collect();
            json!({"scores": scores, "ranks": ranks})
        } else {
            Value::Null
        };
        let review = if s.is_done || s.needs_initialize_next_round {
            Value::Array(
                s.players
                    .iter()
                    .enumerate()
                    .map(|(seat, p)| {
                        let mut hand = p.hand.clone();
                        if seat == s.current_player as usize && s.phase == Phase::WaitAct {
                            if let Some(index) = s
                                .drawn_tile
                                .and_then(|id| hand.iter().position(|&t| t == id))
                            {
                                hand.remove(index);
                            }
                        }
                        let waits = if game.mode == "sanma" {
                            arena_lut::evaluator::HandEvaluator3P::with_rule(
                                hand,
                                p.melds.clone(),
                                s.rule,
                            )
                            .get_waits_u8()
                        } else {
                            arena_lut::evaluator::HandEvaluator::with_rule(
                                hand,
                                p.melds.clone(),
                                s.rule,
                            )
                            .get_waits_u8()
                        };
                        json!({"seat": seat, "waitKinds": waits})
                    })
                    .collect(),
            )
        } else {
            Value::Null
        };
        let mut value = json!({
            "schema": "bakkai.riichienv.frame.1", "revision": game.revision,
            "mode": game.mode,
            "handKey": s.wall.hand_index.to_string(),
            "phase": if s.is_done { "match-ended" } else if s.needs_initialize_next_round { "hand-ended" } else { "playing" },
            "turnSeat": s.current_player, "activeSeats": game.active_seats(),
            "responseWindow": s.phase == Phase::WaitResponse,
            "round": {"roundWind": s.round_wind, "handNumber": s.oya + 1,
                "dealerSeat": s.oya, "honba": s.honba, "riichiSticks": s.riichi_sticks},
            "lastDiscard": s.last_discard.map(|(seat, tile)| json!({"seat": seat, "tileId": tile})),
            "pendingKita": pending_kita.map(|(seat, tile)| json!({"seat": seat, "tileId": tile})),
            "pendingKan": s.pending_kan.as_ref().filter(|(_, a)| a.action_type != ActionType::Kita)
                .map(|(seat, a)| json!({"seat": seat, "kind": crate::game::kind(a.action_type), "tileId": a.tile, "consumeIds": a.consume_tiles})),
            "players": players,
            "wall": {
                "initialOrder": game.initial_order, "remainingIds": s.wall.tiles,
                "normalDrawIds": game.normal_draws, "replacementDrawIds": game.replacement_draws,
                "visibleIndicatorIds": s.wall.dora_indicators,
                "remainingDrawCount": s.wall.drawable_count,
                "replacementCount": s.wall.rinshan_draw_count,
            },
            "events": game.events, "handResults": game.hand_results, "matchResult": match_result, "review": review,
        });
        let aka = [s.rule.aka_man, s.rule.aka_pin, s.rule.aka_sou];
        let default_aka = if game.mode == "sanma" {
            [0, 1, 1]
        } else {
            [1, 1, 1]
        };
        if aka != default_aka {
            value["akaCounts"] = json!(aka);
        }
        value
    })
}
