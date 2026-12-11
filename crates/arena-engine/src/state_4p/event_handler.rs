use arena_lut::action::{Action, ActionType, Phase};
use arena_lut::evaluator::evaluate_from_tiles_and_codes;
use arena_lut::lut::luts;
use arena_lut::parser::mjai_to_tid;
use arena_lut::rule::GameRule;
use arena_lut::types::{Conditions, INITIAL_HAND_SIZE, Meld, MeldType, TILES_4P, Wind};

use crate::replay_types::{LogAction, MjaiEvent};
use crate::state_4p::GameState;
use crate::state_4p::legal_actions::GameStateLegalActions;
use crate::state_4p::player::PlayerState;

fn parse_mjai_tile(s: &str) -> Option<u8> {
    mjai_to_tid(s)
}

pub(crate) fn yakuman_fan_value(rule: &GameRule, yid: u32) -> i32 {
    match yid {
        47 if rule.is_junsei_chuurenpoutou_double => 2,
        48 if rule.is_suuankou_tanki_double => 2,
        49 if rule.is_kokushi_musou_13machi_double => 2,
        50 if rule.is_daisuushii_double => 2,
        _ => 1,
    }
}

pub(crate) fn record_pao_if_triggered(
    player: &mut PlayerState,
    called_tile: u8,
    target: usize,
    num_players: usize,
) {
    if target >= num_players {
        return;
    }
    let tile_val = called_tile / 4;
    if (31..=33).contains(&tile_val) {
        let dragon_melds = player
            .melds
            .iter()
            .filter(|m| {
                m.tiles
                    .first()
                    .is_some_and(|&t| (31..=33).contains(&(t / 4)))
                    && m.meld_type != MeldType::Chi
            })
            .count();
        if dragon_melds == 3 {
            player.pao.insert(37, target as u8);
        }
    } else if (27..=30).contains(&tile_val) {
        let wind_melds = player
            .melds
            .iter()
            .filter(|m| {
                m.tiles
                    .first()
                    .is_some_and(|&t| (27..=30).contains(&(t / 4)))
                    && m.meld_type != MeldType::Chi
            })
            .count();
        if wind_melds == 4 {
            player.pao.insert(50, target as u8);
        }
    }
}

pub trait GameStateEventHandler {
    fn apply_mjai_event(&mut self, event: MjaiEvent);
    fn apply_log_action(&mut self, action: &LogAction);
}

impl GameStateEventHandler for GameState {
    fn apply_mjai_event(&mut self, event: MjaiEvent) {
        let clears_pending_wait = matches!(
            &event,
            MjaiEvent::Tsumo { .. }
                | MjaiEvent::Dahai { .. }
                | MjaiEvent::Pon { .. }
                | MjaiEvent::Chi { .. }
                | MjaiEvent::Kan { .. }
                | MjaiEvent::Ankan { .. }
                | MjaiEvent::Kakan { .. }
                | MjaiEvent::Kita { .. }
        );
        if clears_pending_wait {
            // R5-13: Mark skipped legal Ron claims as doujun (and riichi) furiten before clearing.
            for (seat_u8, claims) in self.current_claims.drain() {
                if claims.iter().any(|a| a.action_type == ActionType::Ron)
                    && let Some(p) = self.players.get_mut(seat_u8 as usize)
                {
                    p.missed_agari_doujun = true;
                    if p.riichi_declared {
                        p.missed_agari_riichi = true;
                    }
                }
            }
            // R5-11: In pure MJAI replay (no `step(Pass)`), finalize deferred Kokushi-chankan `Ankan`.
            if let Some((pk_pid, pk_act)) = self.pending_kan.take()
                && pk_act.action_type == ActionType::Ankan
            {
                let pid = pk_pid as usize;
                if pid < self.players.len() {
                    for &t in &pk_act.consume_tiles {
                        self.players[pid].remove_hand_tile(t);
                    }
                    self.players[pid].melds.push(Meld {
                        meld_type: MeldType::Ankan,
                        tiles: pk_act.consume_tiles,
                        opened: false,
                        from_who: -1,
                        called_tile: None,
                    });
                }
            }
        }
        if matches!(
            &event,
            MjaiEvent::Pon { .. }
                | MjaiEvent::Chi { .. }
                | MjaiEvent::Kan { .. }
                | MjaiEvent::Ankan { .. }
                | MjaiEvent::Kakan { .. }
        ) {
            self.is_first_turn = false;
            // R5-12: Any open call or kan breaks every player's ippatsu cycle.
            for p in &mut self.players {
                p.ippatsu_cycle = false;
            }
        }
        match event {
            MjaiEvent::StartGame { .. } => {
                // Clear stale state from constructor's reset() so that
                // get_observation() does not return stale legal actions.
                self.current_player = u8::MAX;
                self.active_players.clear();
            }
            MjaiEvent::StartKyoku {
                bakaze,
                kyoku,
                honba,
                kyoutaku,
                scores,
                dora_marker,
                tehais,
                oya,
                ..
            } => {
                // Replay starts before the dealer's opening draw.
                // Keep a placeholder wall sized to that pre-tsumo state.
                self.honba = honba;
                self.riichi_sticks = kyoutaku as u32;
                self.round_wind = match bakaze.as_str() {
                    "E" => Wind::East as u8,
                    "S" => Wind::South as u8,
                    "W" => Wind::West as u8,
                    "N" => Wind::North as u8,
                    _ => Wind::East as u8,
                };
                self.oya = oya;
                self.kyoku_idx = kyoku.saturating_sub(1);
                self.current_player = u8::MAX; // No active player until first tsumo
                self.turn_count = 0;
                self.is_done = false;
                self.needs_tsumo = true;
                self.needs_initialize_next_round = false;
                self.pending_oya_won = false;
                self.pending_is_draw = false;
                self.phase = Phase::WaitAct;
                self.active_players.clear();
                self.last_discard = None;
                self.current_claims.clear();
                self.pending_kan = None;
                self.is_rinshan_flag = false;
                self.is_first_turn = true;
                self.riichi_pending_acceptance = None;
                self.drawn_tile = None;
                self.win_results.clear();
                self.last_win_results.clear();
                self.round_end_scores = None;
                self.last_error = None;
                self.is_after_kan = false;
                self.riichi_sutehais = [None; 4];
                self.last_tedashis = [None; 4];
                self.wall.tiles = vec![0; TILES_4P - INITIAL_HAND_SIZE * 4];
                self.wall.dora_indicators = parse_mjai_tile(&dora_marker).into_iter().collect();
                self.wall.rinshan_draw_count = 0;
                self.wall.pending_kan_dora_count = 0;
                // Match _initialize_round: 14 = dead wall (rinshan + dora stacks).
                // Without this reset, drawable_count carries over from prior rounds
                // and can fall below riichi/kan thresholds (e.g. >= 4) on replay.
                self.wall.drawable_count = (self.wall.tiles.len() as u8) - 14;
                self.wall.wall_digest.clear();
                self.wall.salt.clear();

                for p in &mut self.players {
                    p.reset_round();
                }
                self.players.iter_mut().enumerate().for_each(|(i, p)| {
                    if let Some(&sc) = scores.get(i) {
                        p.score = sc;
                    }
                });
                for (i, hand_strs) in tehais.iter().take(self.players.len()).enumerate() {
                    let mut hand = Vec::new();
                    for tile_str in hand_strs {
                        if let Some(tid) = parse_mjai_tile(tile_str) {
                            hand.push(tid);
                        }
                    }
                    hand.sort();
                    self.players[i].hand = hand;
                    self.players[i].sync_cache();
                }
            }
            MjaiEvent::Tsumo { actor, pai } => {
                if actor >= self.players.len() {
                    return;
                }
                let tile = parse_mjai_tile(&pai);
                let prev_player = self.current_player;
                self.current_player = actor as u8;
                self.drawn_tile = tile;
                // R4-11: Propagate deferred kan->tsumo rinshan status into `is_rinshan_flag`
                // only when the same seat draws (matching the `LogAction::Tsumo` path).
                self.is_rinshan_flag =
                    std::mem::replace(&mut self.is_after_kan, false) && prev_player == actor as u8;
                if let Some(t) = tile {
                    self.players[actor].add_hand_tile(t);
                    self.players[actor].hand.sort();
                }
                self.players[actor].forbidden_discards.clear();
                if !self.wall.tiles.is_empty() {
                    self.wall.tiles.pop();
                    self.wall.drawable_count = self.wall.drawable_count.saturating_sub(1);
                }
                self.phase = Phase::WaitAct;
                self.active_players = vec![actor as u8];
                self.needs_tsumo = false;
            }
            MjaiEvent::Dahai {
                actor,
                pai,
                tsumogiri,
            } => {
                if actor >= self.players.len() {
                    return;
                }
                let Some(tile) = parse_mjai_tile(&pai) else {
                    self.drawn_tile = None;
                    self.is_rinshan_flag = false;
                    self.is_after_kan = false;
                    self.turn_count += 1;
                    if self.turn_count >= self.players.len() as u32 {
                        self.is_first_turn = false;
                    }
                    self.players[actor].ippatsu_cycle = false;
                    self.players[actor].missed_agari_doujun = false;
                    self.players[actor].riichi_stage = false;
                    self.current_claims.clear();
                    self.active_players.clear();
                    self.current_player = u8::MAX;
                    self.phase = Phase::WaitAct;
                    self.needs_tsumo = true;
                    return;
                };
                self.current_player = actor as u8;
                self.players[actor].remove_hand_tile(tile);
                let riichi_stage = self.players[actor].riichi_stage;
                self.players[actor].push_discard(tile, !tsumogiri, riichi_stage);
                self.last_discard = Some((actor as u8, tile));
                if !tsumogiri {
                    self.last_tedashis[actor] = Some(tile);
                }
                self.drawn_tile = None;
                // R4-11: Clear rinshan/after-kan flags BEFORE claim evaluation so Houtei Ron is enabled.
                self.is_rinshan_flag = false;
                self.is_after_kan = false;
                let was_first_turn = self.is_first_turn;
                self.turn_count += 1;
                if self.turn_count >= self.players.len() as u32 {
                    self.is_first_turn = false;
                }

                // R5-12 + R5-13: Own discard ends actor's ippatsu window and clears doujun furiten.
                self.players[actor].ippatsu_cycle = false;
                self.players[actor].missed_agari_doujun = false;

                if self.players[actor].riichi_stage {
                    self.riichi_sutehais[actor] = Some(tile);
                    self.players[actor].riichi_declared = true;
                    if was_first_turn {
                        self.players[actor].double_riichi_declared = true;
                    }
                    self.players[actor].riichi_declaration_index =
                        Some(self.players[actor].discards.len().saturating_sub(1));
                    self.players[actor].riichi_stage = false;
                    self.riichi_pending_acceptance = Some(actor as u8);
                }

                // Populate current_claims for reaction phase (chi/pon/ron)
                let np = self.players.len() as u8;
                self.current_claims.clear();
                self.active_players.clear();
                let mut claim_active = Vec::new();
                for i in 0..np {
                    if i == actor as u8 {
                        continue;
                    }
                    let (legals, missed) = self._get_claim_actions_for_player(i, actor as u8, tile);
                    if missed {
                        self.players[i as usize].missed_agari_doujun = true;
                        if self.players[i as usize].riichi_declared {
                            self.players[i as usize].missed_agari_riichi = true;
                        }
                    }
                    if !legals.is_empty() {
                        claim_active.push(i);
                        self.current_claims.insert(i, legals);
                    }
                }
                if !claim_active.is_empty() {
                    self.phase = Phase::WaitResponse;
                    self.active_players = claim_active;
                } else {
                    self.phase = Phase::WaitAct;
                    self.active_players.clear();
                    self.current_player = u8::MAX;
                }
                self.needs_tsumo = true;
            }
            MjaiEvent::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                if actor >= self.players.len() || consumed.len() < 2 {
                    return;
                }
                let (Some(tile), Some(c1), Some(c2)) = (
                    parse_mjai_tile(&pai),
                    parse_mjai_tile(&consumed[0]),
                    parse_mjai_tile(&consumed[1]),
                ) else {
                    return;
                };
                let np = self.players.len();
                let from_who = if target < np {
                    self.players[target].nagashi_eligible = false;
                    target as i8
                } else {
                    if let Some((discarder_pid, _)) = self.last_discard {
                        self.players[discarder_pid as usize].nagashi_eligible = false;
                    }
                    -1
                };
                self.current_player = actor as u8;
                let form_tiles = vec![tile, c1, c2];

                for &t in &[c1, c2] {
                    self.players[actor].remove_hand_tile(t);
                }

                self.players[actor].melds.push(Meld {
                    meld_type: MeldType::Pon,
                    tiles: form_tiles,
                    opened: true,
                    from_who,
                    called_tile: Some(tile),
                });
                record_pao_if_triggered(&mut self.players[actor], tile, target, np);
                self.drawn_tile = None;
                self.is_rinshan_flag = false;
                self.is_after_kan = false;
                self.phase = Phase::WaitAct;
                self.active_players = vec![actor as u8];
                self.needs_tsumo = false;
                // Kuikae (swap-calling) forbidden
                self.players[actor].forbidden_discards.clear();
                if self.rule.kuikae_forbidden {
                    self.players[actor].forbidden_discards.push(tile);
                }
            }
            MjaiEvent::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                if actor >= self.players.len() || consumed.len() < 2 {
                    return;
                }
                let (Some(tile), Some(c1), Some(c2)) = (
                    parse_mjai_tile(&pai),
                    parse_mjai_tile(&consumed[0]),
                    parse_mjai_tile(&consumed[1]),
                ) else {
                    return;
                };
                let np = self.players.len();
                let from_who = if target < np {
                    self.players[target].nagashi_eligible = false;
                    target as i8
                } else {
                    if let Some((discarder_pid, _)) = self.last_discard {
                        self.players[discarder_pid as usize].nagashi_eligible = false;
                    }
                    -1
                };
                self.current_player = actor as u8;
                let form_tiles = vec![tile, c1, c2];

                for &t in &[c1, c2] {
                    self.players[actor].remove_hand_tile(t);
                }

                self.players[actor].melds.push(Meld {
                    meld_type: MeldType::Chi,
                    tiles: form_tiles,
                    opened: true,
                    from_who,
                    called_tile: Some(tile),
                });
                self.drawn_tile = None;
                self.is_rinshan_flag = false;
                self.is_after_kan = false;
                self.phase = Phase::WaitAct;
                self.active_players = vec![actor as u8];
                self.needs_tsumo = false;
                // Kuikae forbidden for chi: mirror claim-resolution logic
                self.players[actor].forbidden_discards.clear();
                if self.rule.kuikae_forbidden {
                    self.players[actor].forbidden_discards.push(tile);
                    let t34 = tile / 4;
                    let mut consumed_34 = [c1 / 4, c2 / 4];
                    consumed_34.sort();
                    if consumed_34[0] == t34 + 1 && consumed_34[1] == t34 + 2 {
                        if t34 % 9 <= 5 {
                            self.players[actor].forbidden_discards.push((t34 + 3) * 4);
                        }
                    } else if t34 >= 2
                        && consumed_34[1] == t34 - 1
                        && consumed_34[0] == t34 - 2
                        && t34 % 9 >= 3
                    {
                        self.players[actor].forbidden_discards.push((t34 - 3) * 4);
                    }
                }
            }
            MjaiEvent::Kan {
                actor,
                target,
                pai,
                consumed,
            } => {
                if actor >= self.players.len() {
                    return;
                }
                let Some(tile) = parse_mjai_tile(&pai) else {
                    return;
                };
                let Some(consumed_tids) = consumed
                    .iter()
                    .map(|c| parse_mjai_tile(c))
                    .collect::<Option<Vec<u8>>>()
                else {
                    return;
                };
                let np = self.players.len();
                let from_who = if target < np {
                    self.players[target].nagashi_eligible = false;
                    target as i8
                } else {
                    if let Some((discarder_pid, _)) = self.last_discard {
                        self.players[discarder_pid as usize].nagashi_eligible = false;
                    }
                    -1
                };
                self.current_player = actor as u8;
                let mut tiles = Vec::with_capacity(1 + consumed_tids.len());
                tiles.push(tile);
                tiles.extend_from_slice(&consumed_tids);

                for tv in consumed_tids {
                    self.players[actor].remove_hand_tile(tv);
                }

                self.players[actor].melds.push(Meld {
                    meld_type: MeldType::Daiminkan,
                    tiles,
                    opened: true,
                    from_who,
                    called_tile: Some(tile),
                });
                record_pao_if_triggered(&mut self.players[actor], tile, target, np);
                self.is_rinshan_flag = false;
                self.is_after_kan = true;
                self.drawn_tile = None;
                self.phase = Phase::WaitAct;
                self.active_players = vec![actor as u8];
                self.needs_tsumo = true;
            }
            MjaiEvent::Ankan { actor, consumed } => {
                if actor >= self.players.len() {
                    return;
                }
                let Some(tiles) = consumed
                    .iter()
                    .map(|c| parse_mjai_tile(c))
                    .collect::<Option<Vec<u8>>>()
                else {
                    return;
                };
                self.current_player = actor as u8;
                self.is_rinshan_flag = false;
                self.is_after_kan = true;
                self.drawn_tile = None;
                self.current_claims.clear();
                self.active_players.clear();
                // R5-11: Check Kokushi Musou Chankan before mutating hand/melds (mirrors `state_4p/mod.rs`).
                let mut chankan_ronners = Vec::new();
                if self.rule.allows_ron_on_ankan_for_kokushi_musou
                    && let Some(&tile) = tiles.first()
                {
                    let np = self.players.len() as u8;
                    let lut = luts();
                    let tile_class = tile / 4;
                    for i in 0..np {
                        if i == actor as u8 {
                            continue;
                        }
                        let p = &self.players[i as usize];
                        if p.missed_agari_riichi || p.missed_agari_doujun {
                            continue;
                        }
                        let wmask = lut.wait_mask_34(
                            &p.counts34,
                            &p.base5_codes,
                            p.melds.len(),
                            &p.counts34,
                        );
                        if (wmask & (1u64 << tile_class)) == 0 || (wmask & p.discard_mask34) != 0 {
                            continue;
                        }
                        let p_wind = (i + np - self.oya) % np;
                        let cond = Conditions {
                            tsumo: false,
                            riichi: p.riichi_declared,
                            chankan: true,
                            player_wind: Wind::from(p_wind),
                            round_wind: Wind::from(self.round_wind),
                            ..Default::default()
                        };
                        let res = evaluate_from_tiles_and_codes(
                            &p.hand,
                            &p.counts34,
                            &p.base5_codes,
                            &p.melds,
                            &self.rule,
                            tile,
                            &self.wall.dora_indicators,
                            &[],
                            cond,
                            false,
                        );
                        if res.is_win && (res.yaku.contains(&42) || res.yaku.contains(&49)) {
                            chankan_ronners.push(i);
                            self.current_claims.entry(i).or_default().push(Action::new(
                                ActionType::Ron,
                                Some(tile),
                                vec![],
                                Some(i),
                            ));
                        }
                    }
                    if !chankan_ronners.is_empty() {
                        let ankan_act =
                            Action::new(ActionType::Ankan, Some(tile), tiles, Some(actor as u8));
                        self.pending_kan = Some((actor as u8, ankan_act));
                        self.phase = Phase::WaitResponse;
                        self.active_players = chankan_ronners;
                        self.last_discard = Some((actor as u8, tile));
                        self.needs_tsumo = true;
                        return;
                    }
                }
                for &t in &tiles {
                    self.players[actor].remove_hand_tile(t);
                }
                self.players[actor].melds.push(Meld {
                    meld_type: MeldType::Ankan,
                    tiles,
                    opened: false,
                    from_who: -1,
                    called_tile: None,
                });
                self.phase = Phase::WaitAct;
                self.active_players = vec![actor as u8];
                self.needs_tsumo = true;
            }
            MjaiEvent::Kakan { actor, pai } => {
                if actor >= self.players.len() {
                    return;
                }
                let Some(tile) = parse_mjai_tile(&pai) else {
                    return;
                };
                self.players[actor].remove_hand_tile(tile);
                for m in self.players[actor].melds.iter_mut() {
                    if m.meld_type == MeldType::Pon
                        && !m.tiles.is_empty()
                        && m.tiles[0] / 4 == tile / 4
                    {
                        m.meld_type = MeldType::Kakan;
                        m.tiles.push(tile);
                        break;
                    }
                }
                self.current_player = actor as u8;
                self.drawn_tile = None;
                self.is_rinshan_flag = false;
                self.is_after_kan = true;
                // R4-11: Evaluate opponent Chankan (robbing a kan) Ron claims with `chankan: true`.
                let np = self.players.len() as u8;
                let tile_class = tile / 4;
                let lut = luts();
                self.current_claims.clear();
                self.active_players.clear();
                let mut chankan_ronners = Vec::new();
                for i in 0..np {
                    if i == actor as u8 {
                        continue;
                    }
                    let p = &self.players[i as usize];
                    if p.missed_agari_riichi || p.missed_agari_doujun {
                        continue;
                    }
                    let wmask =
                        lut.wait_mask_34(&p.counts34, &p.base5_codes, p.melds.len(), &p.counts34);
                    if (wmask & (1u64 << tile_class)) == 0 || (wmask & p.discard_mask34) != 0 {
                        continue;
                    }
                    let p_wind = (i + np - self.oya) % np;
                    let cond = Conditions {
                        tsumo: false,
                        riichi: p.riichi_declared,
                        double_riichi: p.double_riichi_declared,
                        ippatsu: p.ippatsu_cycle,
                        player_wind: Wind::from(p_wind),
                        round_wind: Wind::from(self.round_wind),
                        chankan: true,
                        haitei: false,
                        houtei: false,
                        rinshan: false,
                        tsumo_first_turn: false,
                        riichi_sticks: self.riichi_sticks,
                        honba: u32::from(self.honba),
                        ..Default::default()
                    };
                    let res = evaluate_from_tiles_and_codes(
                        &p.hand,
                        &p.counts34,
                        &p.base5_codes,
                        &p.melds,
                        &self.rule,
                        tile,
                        &self.wall.dora_indicators,
                        &[],
                        cond,
                        false,
                    );
                    if res.is_win && (res.yakuman || res.han >= 1) {
                        chankan_ronners.push(i);
                        self.current_claims.entry(i).or_default().push(Action::new(
                            ActionType::Ron,
                            Some(tile),
                            vec![],
                            Some(i),
                        ));
                    }
                }
                if !chankan_ronners.is_empty() {
                    // R5-11: Populate `pending_kan` so subsequent `step(Ron)` awards Chankan yaku
                    // and `step(Pass)` runs `_resolve_kan` instead of dealing a normal turn to next seat.
                    self.pending_kan = Some((
                        actor as u8,
                        Action::new(ActionType::Kakan, Some(tile), vec![], Some(actor as u8)),
                    ));
                    self.phase = Phase::WaitResponse;
                    self.active_players = chankan_ronners;
                    self.last_discard = Some((actor as u8, tile));
                } else {
                    self.pending_kan = None;
                    self.phase = Phase::WaitAct;
                    self.active_players = vec![actor as u8];
                }
                self.needs_tsumo = true;
            }
            MjaiEvent::Reach { actor } => {
                if actor < self.players.len() && !self.players[actor].riichi_declared {
                    self.players[actor].riichi_stage = true;
                }
                // Keep current_player and phase so that the agent can
                // select a riichi discard tile via legal_actions.
            }
            MjaiEvent::ReachAccepted { actor } => {
                // R5-12: Idempotent guard via `riichi_pending_acceptance` (no duplicate -1000) + track ippatsu.
                if actor < self.players.len()
                    && (self.riichi_pending_acceptance == Some(actor as u8)
                        || (self.riichi_pending_acceptance.is_none()
                            && !self.players[actor].riichi_declared))
                {
                    let had_intervening_call =
                        self.current_player != actor as u8 && self.current_player != u8::MAX;
                    self.riichi_pending_acceptance = None;
                    self.players[actor].riichi_declared = true;
                    self.players[actor].ippatsu_cycle = !had_intervening_call;
                    self.riichi_sticks += 1;
                    self.players[actor].score -= 1000;
                }
            }
            MjaiEvent::Dora { dora_marker } => {
                if let Some(tile) = parse_mjai_tile(&dora_marker)
                    && self.wall.dora_indicators.len() < 5
                {
                    self.wall.dora_indicators.push(tile);
                }
            }
            MjaiEvent::Kita { .. } => {
                // Kita is 3P only; ignored in 4P event handler
            }
            MjaiEvent::Hora { .. } | MjaiEvent::Ryukyoku { .. } | MjaiEvent::EndKyoku => {
                self.is_done = true;
            }
            MjaiEvent::EndGame { deltas, scores } => {
                if let Some(sc) = scores {
                    for (i, &v) in sc.iter().take(self.players.len()).enumerate() {
                        self.players[i].score = v;
                    }
                    self.riichi_sticks = 0;
                } else if let Some(ds) = deltas {
                    let mut any = false;
                    for (i, &d) in ds.iter().take(self.players.len()).enumerate() {
                        if d != 0 {
                            any = true;
                        }
                        self.players[i].score += d;
                    }
                    if any {
                        self.riichi_sticks = 0;
                    }
                }
                self.is_done = true;
            }
            _ => {}
        }
    }

    fn apply_log_action(&mut self, action: &LogAction) {
        match action {
            LogAction::DiscardTile {
                seat,
                tile,
                is_liqi,
                is_wliqi,
                ..
            } => {
                let s = *seat;
                let t = *tile;
                let is_tsumogiri = self.drawn_tile == Some(t) && !self.is_forced_tedashi(s as u8);

                self.players[s].remove_hand_tile(t);
                self.players[s].hand.sort();
                self.players[s].push_discard(t, !is_tsumogiri, *is_liqi || *is_wliqi);
                self.last_discard = Some((s as u8, t));
                if !is_tsumogiri {
                    self.last_tedashis[s] = Some(t);
                }
                if *is_liqi || *is_wliqi {
                    self.riichi_sutehais[s] = Some(t);
                }
                self.drawn_tile = None;
                self.is_rinshan_flag = false;
                self.players[s].ippatsu_cycle = false;
                self.players[s].missed_agari_doujun = false;
                self.players[s].nagashi_eligible &= arena_lut::types::is_terminal_tile(t);

                if *is_liqi || *is_wliqi {
                    if !self.players[s].riichi_declared {
                        self.players[s].riichi_declared = true;
                        if *is_wliqi {
                            self.players[s].double_riichi_declared = true;
                        }
                        // Defer the 1000 deposit; it gets voided if this
                        // discard is ronned, otherwise finalized on the next
                        // DealTile / ChiPengGang.
                        self.riichi_pending_acceptance = Some(s as u8);
                    }
                    self.players[s].riichi_declaration_index =
                        Some(self.players[s].discards.len().saturating_sub(1));
                }
                self.current_player = (s as u8 + 1) % 4;
                self.phase = Phase::WaitAct;
                self.active_players = vec![self.current_player];
                self.needs_tsumo = true;
                self.turn_count += 1;
                if self.turn_count >= self.players.len() as u32 {
                    self.is_first_turn = false;
                }
                self.is_after_kan = false;
            }
            LogAction::DealTile { seat, tile, .. } => {
                // Finalize pending riichi deposit (discard was not ronned)
                if let Some(rp) = self.riichi_pending_acceptance.take() {
                    self.players[rp as usize].score -= 1000;
                    self.players[rp as usize].ippatsu_cycle = true;
                    self.riichi_sticks += 1;
                }
                self.players[*seat].add_hand_tile(*tile);
                self.drawn_tile = Some(*tile);
                let prev_player = self.current_player;
                self.current_player = *seat as u8;
                self.phase = Phase::WaitAct;
                self.active_players = vec![self.current_player];
                self.is_rinshan_flag = std::mem::replace(&mut self.is_after_kan, false)
                    && *seat == prev_player as usize;
                self.needs_tsumo = false;
                self.players[*seat].hand.sort();
                if !self.wall.tiles.is_empty() {
                    self.wall.tiles.pop();
                    self.wall.drawable_count = self.wall.drawable_count.saturating_sub(1);
                }
            }
            LogAction::ChiPengGang {
                seat,
                meld_type,
                tiles,
                froms,
            } => {
                if let Some(rp) = self.riichi_pending_acceptance.take() {
                    self.players[rp as usize].score -= 1000;
                    self.riichi_sticks += 1;
                }
                for p in &mut self.players {
                    p.ippatsu_cycle = false;
                }
                if let Some((discarder_pid, _)) = self.last_discard {
                    self.players[discarder_pid as usize].nagashi_eligible = false;
                }
                for (i, t) in tiles.iter().enumerate() {
                    if i < froms.len() && froms[i] == *seat {
                        self.players[*seat].remove_hand_tile(*t);
                    }
                }
                self.players[*seat].hand.sort();

                let from_who = froms
                    .iter()
                    .find(|&&f| f != *seat)
                    .map(|&f| f as i8)
                    .unwrap_or(-1);
                let ct = tiles
                    .iter()
                    .zip(froms.iter())
                    .find(|&(_, &f)| f != *seat)
                    .map(|(&t, _)| t);
                let discarder = from_who.max(0) as u8;
                self.players[*seat].melds.push(Meld {
                    meld_type: *meld_type,
                    tiles: tiles.clone(),
                    opened: true,
                    from_who,
                    called_tile: ct,
                });

                // PAO detection: daisangen (3 dragon melds) or daisuushii (4 wind melds)
                if (*meld_type == MeldType::Pon || *meld_type == MeldType::Daiminkan)
                    && let Some(&called) = ct.as_ref()
                {
                    let tile_val = called / 4;
                    if (31..=33).contains(&tile_val) {
                        let dragon_melds = self.players[*seat]
                            .melds
                            .iter()
                            .filter(|m| {
                                let t = m.tiles[0] / 4;
                                (31..=33).contains(&t) && m.meld_type != MeldType::Chi
                            })
                            .count();
                        if dragon_melds == 3 {
                            self.players[*seat].pao.insert(37, discarder);
                        }
                    } else if (27..=30).contains(&tile_val) {
                        let wind_melds = self.players[*seat]
                            .melds
                            .iter()
                            .filter(|m| {
                                let t = m.tiles[0] / 4;
                                (27..=30).contains(&t) && m.meld_type != MeldType::Chi
                            })
                            .count();
                        if wind_melds == 4 {
                            self.players[*seat].pao.insert(50, discarder);
                        }
                    }
                }

                self.current_player = *seat as u8;
                self.phase = Phase::WaitAct;
                self.active_players = vec![self.current_player];
                let is_gang = *meld_type == MeldType::Daiminkan;
                self.needs_tsumo = is_gang;
                self.is_first_turn = false;
                self.is_after_kan = is_gang;
            }
            LogAction::AnGangAddGang {
                seat,
                meld_type,
                tiles,
                ..
            } => {
                if tiles.is_empty() {
                    return;
                }
                for p in &mut self.players {
                    p.ippatsu_cycle = false;
                }
                if *meld_type == MeldType::Ankan {
                    let t_val = tiles[0] / 4;
                    for _ in 0..4 {
                        self.players[*seat].remove_hand_tile_by_kind(t_val);
                    }
                    let mut m_tiles = vec![t_val * 4, t_val * 4 + 1, t_val * 4 + 2, t_val * 4 + 3];
                    if t_val == 4 {
                        m_tiles = vec![16, 17, 18, 19];
                    } else if t_val == 13 {
                        m_tiles = vec![52, 53, 54, 55];
                    } else if t_val == 22 {
                        m_tiles = vec![88, 89, 90, 91];
                    }

                    self.players[*seat].melds.push(Meld {
                        meld_type: *meld_type,
                        tiles: m_tiles,
                        opened: false,
                        from_who: -1,
                        called_tile: None,
                    });
                } else {
                    let tile = tiles[0];
                    self.players[*seat].remove_hand_tile(tile);
                    for m in self.players[*seat].melds.iter_mut() {
                        if m.meld_type == MeldType::Pon && m.tiles[0] / 4 == tile / 4 {
                            m.meld_type = MeldType::Kakan;
                            m.tiles.push(tile);
                            m.tiles.sort();
                            break;
                        }
                    }
                    self.last_discard = Some((*seat as u8, tile));
                }
                self.players[*seat].hand.sort();
                self.current_player = *seat as u8;
                self.phase = Phase::WaitAct;
                self.active_players = vec![self.current_player];
                self.needs_tsumo = true;
                self.is_first_turn = false;
                self.is_after_kan = true;
                // Also record ankan for kokushi chankan (kokushi can ron on closed kan)
                if *meld_type == MeldType::Ankan {
                    self.last_discard = Some((*seat as u8, tiles[0]));
                }
            }
            LogAction::Dora { dora_marker } => {
                if self.wall.dora_indicators.len() < 5 {
                    self.wall.dora_indicators.push(*dora_marker);
                }
            }
            LogAction::Hule { hules } => {
                // If a riichi deposit is pending and this is a ron, the deposit
                // is voided (MjSoul does not deduct it when the discard is ronned).
                let first_is_ron = hules.first().is_some_and(|h| !h.zimo);
                if first_is_ron {
                    self.riichi_pending_acceptance = None;
                }

                let mut order: Vec<usize> = (0..hules.len()).collect();
                if first_is_ron && let Some((discarder, _)) = self.last_discard {
                    let d = usize::from(discarder) % 4;
                    order.sort_by_key(|&idx| (hules[idx].seat % 4 + 4 - d) % 4);
                }

                let honba = self.honba;
                let honba_unit = self.rule.honba_unit as i32;
                let riichi_on_table = self.riichi_sticks;
                let mut honba_taken = false;

                for &idx in &order {
                    let h = &hules[idx];
                    let winner = h.seat;
                    let is_tsumo = h.zimo;

                    if is_tsumo {
                        let is_oya = (winner as u8) == self.oya;

                        let mut pao_payer = None;
                        let mut pao_yakuman_val: i32 = 0;
                        let mut total_yakuman_val: i32 = 0;

                        if h.yiman {
                            for &yid in &h.fans {
                                let val = yakuman_fan_value(&self.rule, yid);
                                total_yakuman_val += val;
                                if let Some(&liable) = self.players[winner].pao.get(&(yid as u8)) {
                                    pao_yakuman_val += val;
                                    pao_payer = Some(liable);
                                }
                            }
                        }

                        if pao_yakuman_val > 0 {
                            let unit: i32 = if is_oya { 48000 } else { 32000 };
                            let honba_total = honba as i32 * 3 * honba_unit;
                            if let Some(pp) = pao_payer {
                                if self.rule.yakuman_pao_is_liability_only {
                                    let pao_amt = pao_yakuman_val * unit + honba_total;
                                    let non_pao_yakuman_val = total_yakuman_val - pao_yakuman_val;
                                    self.players[pp as usize].score -= pao_amt;
                                    self.players[winner].score += pao_amt;

                                    if non_pao_yakuman_val > 0 {
                                        if is_oya {
                                            let share = non_pao_yakuman_val * 16000;
                                            for i in 0..4 {
                                                if i != winner {
                                                    self.players[i].score -= share;
                                                    self.players[winner].score += share;
                                                }
                                            }
                                        } else {
                                            let oya_pay = non_pao_yakuman_val * 16000;
                                            let ko_pay = non_pao_yakuman_val * 8000;
                                            for i in 0..4 {
                                                if i != winner {
                                                    let share = if (i as u8) == self.oya {
                                                        oya_pay
                                                    } else {
                                                        ko_pay
                                                    };
                                                    self.players[i].score -= share;
                                                    self.players[winner].score += share;
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    let full_amt = total_yakuman_val * unit + honba_total;
                                    self.players[pp as usize].score -= full_amt;
                                    self.players[winner].score += full_amt;
                                }
                            }
                        } else {
                            // Standard tsumo distribution
                            for i in 0..4 {
                                if i != winner {
                                    let base_pay = if is_oya {
                                        h.point_zimo_xian
                                    } else if (i as u8) == self.oya {
                                        h.point_zimo_qin
                                    } else {
                                        h.point_zimo_xian
                                    };
                                    let pay = base_pay as i32 + honba as i32 * honba_unit;
                                    self.players[i].score -= pay;
                                    self.players[winner].score += pay;
                                }
                            }
                        }
                    } else if let Some((discarder, _)) = self.last_discard {
                        // Only the first ron winner (in head-bump order) gets the honba bonus
                        let ron_honba = if !honba_taken {
                            honba_taken = true;
                            honba
                        } else {
                            0
                        };

                        let mut pao_payer_ron: Option<u8> = None;
                        let mut pao_yakuman_val: i32 = 0;
                        let mut total_yakuman_val: i32 = 0;
                        if h.yiman {
                            for &yid in &h.fans {
                                let val = yakuman_fan_value(&self.rule, yid);
                                total_yakuman_val += val;
                                if let Some(&liable) = self.players[winner].pao.get(&(yid as u8)) {
                                    pao_yakuman_val += val;
                                    pao_payer_ron = Some(liable);
                                }
                            }
                        }

                        let honba_pts = ron_honba as i32 * 3 * honba_unit;
                        if let Some(pp) = pao_payer_ron
                            && pao_yakuman_val > 0
                        {
                            let ron_total = h.point_rong as i32;
                            let split_base = if self.rule.yakuman_pao_is_liability_only
                                && total_yakuman_val > 0
                            {
                                ron_total * pao_yakuman_val / total_yakuman_val
                            } else {
                                ron_total
                            };
                            let pao_share = split_base / 2 + honba_pts;
                            let discarder_share = ron_total - split_base / 2;
                            self.players[pp as usize].score -= pao_share;
                            self.players[discarder as usize].score -= discarder_share;
                            self.players[winner].score += ron_total + honba_pts;
                        } else {
                            let pay = h.point_rong as i32 + honba_pts;
                            self.players[discarder as usize].score -= pay;
                            self.players[winner].score += pay;
                        }
                    }
                }

                // Distribute riichi sticks to first winner (in head-bump order for multi-ron)
                if let Some(&first_idx) = order.first() {
                    let winner = hules[first_idx].seat;
                    self.players[winner].score += riichi_on_table as i32 * 1000;
                    self.riichi_sticks = 0;
                }

                self.is_done = true;
            }
            LogAction::NoTile => {
                // Finalize pending riichi deposit (exhaustive draw, not ronned)
                if let Some(rp) = self.riichi_pending_acceptance.take() {
                    self.players[rp as usize].score -= 1000;
                    self.riichi_sticks += 1;
                }

                // Check for nagashi mangan first
                let np = 4usize;
                let mut nagashi_winners = Vec::new();
                for (i, p) in self.players.iter().enumerate() {
                    if p.nagashi_eligible {
                        nagashi_winners.push(i as u8);
                    }
                }

                if !nagashi_winners.is_empty() {
                    // Nagashi mangan: apply mangan tsumo payment (no honba)
                    for &w in &nagashi_winners {
                        let is_oya = w == self.oya;
                        let score_res =
                            arena_lut::score::calculate_score(5, 30, is_oya, true, 0, np as u8);
                        if is_oya {
                            for i in 0..np {
                                if i as u8 != w {
                                    self.players[i].score -= score_res.pay_tsumo_ko as i32;
                                    self.players[w as usize].score += score_res.pay_tsumo_ko as i32;
                                }
                            }
                        } else {
                            for i in 0..np {
                                if i as u8 != w {
                                    let pay = if i as u8 == self.oya {
                                        score_res.pay_tsumo_oya as i32
                                    } else {
                                        score_res.pay_tsumo_ko as i32
                                    };
                                    self.players[i].score -= pay;
                                    self.players[w as usize].score += pay;
                                }
                            }
                        }
                    }
                } else {
                    let lut = luts();
                    let mut tenpai = [false; 4];
                    for (i, p) in self.players.iter().enumerate() {
                        if i < 4 {
                            tenpai[i] =
                                lut.is_tenpai(&p.counts34, &p.base5_codes, p.melds.len(), false);
                        }
                    }
                    let num_tp = tenpai.iter().filter(|&&t| t).count();
                    if num_tp > 0 && num_tp < 4 {
                        let pool = self.rule.effective_tenpai_pool(np as u8);
                        let pk = pool / num_tp as i32;
                        let pn = pool / (4 - num_tp) as i32;
                        for (i, tp) in tenpai.iter().enumerate() {
                            let delta = if *tp { pk } else { -pn };
                            self.players[i].score += delta;
                        }
                    }
                }
                self.is_done = true;
            }
            LogAction::LiuJu { .. } => {
                // Finalize pending riichi deposit
                if let Some(rp) = self.riichi_pending_acceptance.take() {
                    self.players[rp as usize].score -= 1000;
                    self.riichi_sticks += 1;
                }
                // Abortive draw - no score changes
                self.is_done = true;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arena_lut::lut::encode34;

    use super::*;
    use crate::event::EngineEvent;
    use crate::replay_types::HuleData;

    fn sample_hule(
        seat: usize,
        zimo: bool,
        point_rong: u32,
        yiman: bool,
        fans: Vec<u32>,
    ) -> HuleData {
        HuleData {
            seat,
            hu_tile: 0,
            zimo,
            count: 0,
            fu: 30,
            fans,
            li_doras: None,
            yiman,
            point_rong,
            point_zimo_qin: 0,
            point_zimo_xian: 0,
        }
    }

    #[test]
    fn h9_masked_mjai_tiles_are_skipped_and_player_cache_clamps_base5() {
        let mut st = GameState::new(0, false, Some(901), 0, GameRule::default_tenhou());
        st.apply_mjai_event(MjaiEvent::StartKyoku {
            bakaze: "E".into(),
            kyoku: 1,
            honba: 0,
            kyoutaku: 0,
            oya: 0,
            scores: vec![25_000; 4],
            dora_marker: "?".into(),
            tehais: vec![vec!["?".into(); 13]; 4],
        });
        assert!(st.wall.dora_indicators.is_empty());
        assert!(st.players[0].hand.is_empty());
        assert_eq!(st.players[0].counts34[0], 0);

        st.apply_mjai_event(MjaiEvent::Tsumo {
            actor: 1,
            pai: "?".into(),
        });
        assert!(st.players[1].hand.is_empty());
        assert_eq!(st.players[1].counts34[0], 0);
        assert_eq!(st.drawn_tile, None);

        let mut ps = PlayerState::new(25_000);
        for _ in 0..6 {
            ps.add_hand_tile(0);
        }
        let mut c4 = [0u8; 34];
        c4[0] = 4;
        assert_eq!(ps.counts34[0], 6);
        assert_eq!(ps.base5_codes, encode34(&c4));
        assert!(ps.remove_hand_tile(0));
        assert!(ps.remove_hand_tile(0));
        assert_eq!(ps.counts34[0], 4);
        assert_eq!(ps.base5_codes, encode34(&c4));
        assert!(ps.remove_hand_tile(0));
        let mut c3 = [0u8; 34];
        c3[0] = 3;
        assert_eq!(ps.counts34[0], 3);
        assert_eq!(ps.base5_codes, encode34(&c3));

        ps.hand = vec![0; 6];
        ps.sync_cache();
        assert_eq!(ps.counts34[0], 6);
        assert_eq!(ps.base5_codes, encode34(&c4));
    }

    #[test]
    fn h11_north_seat_keeps_double_riichi_in_4p_mjai() {
        let mut st = GameState::new(0, false, Some(902), 0, GameRule::default_tenhou());
        st.is_first_turn = true;
        st.turn_count = 3;
        st.players[3].hand = vec![0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 44, 68, 69, 108];
        st.players[3].sync_cache();
        st.apply_mjai_event(MjaiEvent::Reach { actor: 3 });
        st.apply_mjai_event(MjaiEvent::Dahai {
            actor: 3,
            pai: "E".into(),
            tsumogiri: true,
        });
        assert!(st.players[3].double_riichi_declared);
        assert!(!st.is_first_turn);
    }

    #[test]
    fn h13_and_l21_live_kakan_clears_ippatsu_and_places_called_tile_first() {
        let mut st = GameState::new(0, false, Some(903), 0, GameRule::default_tenhou());
        st.players[0].melds = vec![Meld::new(MeldType::Pon, vec![0, 1, 2], true, 2, Some(2))];
        st.players[0].hand = vec![3, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48];
        st.players[0].sync_cache();
        st.drawn_tile = Some(3);
        st.players[1].hand = vec![4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 88, 89];
        st.players[1].sync_cache();
        st.players[1].riichi_declared = true;
        st.players[1].ippatsu_cycle = true;
        st.current_player = 0;
        st.active_players = vec![0];
        st.phase = Phase::WaitAct;
        st.events.clear();

        let mut acts = HashMap::new();
        acts.insert(
            0,
            Action::new(ActionType::Kakan, Some(3), vec![0, 1, 2], Some(0)),
        );
        st.step(&acts);
        assert_eq!(st.phase, Phase::WaitResponse);
        assert!(!st.players[1].ippatsu_cycle);
        let kakan_consumed = st.events.iter().find_map(|ev| match ev {
            EngineEvent::Kakan { consumed, .. } => Some(*consumed),
            _ => None,
        });
        assert_eq!(kakan_consumed.map(|c| c[0]), Some(2));
    }

    #[test]
    fn m20_m21_m23_log_settlement_rinshan_and_mjai_meld_metadata() {
        // M23: from_who, nagashi_eligible clearing, and Daisangen PAO tracking on MJAI Pon.
        let mut st = GameState::new(0, false, Some(904), 0, GameRule::default_tenhou());
        for (pai, target) in [("P", 1usize), ("F", 3usize), ("C", 2usize)] {
            st.apply_mjai_event(MjaiEvent::Pon {
                actor: 0,
                target,
                pai: pai.into(),
                consumed: vec![pai.into(), pai.into()],
            });
            assert!(!st.players[target].nagashi_eligible);
        }
        assert_eq!(st.players[0].melds[0].from_who, 1);
        assert_eq!(st.players[0].melds[1].from_who, 3);
        assert_eq!(st.players[0].melds[2].from_who, 2);
        assert_eq!(st.players[0].pao.get(&37), Some(&2));

        // M21: LogAction::DealTile sets is_rinshan_flag only for the kanning seat.
        st.is_after_kan = true;
        st.current_player = 0;
        st.apply_log_action(&LogAction::DealTile {
            seat: 1,
            tile: 4,
            doras: None,
            left_tile_count: None,
        });
        assert!(!st.is_rinshan_flag);
        st.is_after_kan = true;
        st.current_player = 1;
        st.apply_log_action(&LogAction::DealTile {
            seat: 1,
            tile: 8,
            doras: None,
            left_tile_count: None,
        });
        assert!(st.is_rinshan_flag);

        // M20: head-bump sorting for multi-ron + custom honba_unit + riichi_sticks.
        let rule_tenhou_custom = GameRule {
            yakuman_pao_is_liability_only: false,
            is_suuankou_tanki_double: false,
            honba_unit: 200,
            tenpai_pool: 6_000,
            ..GameRule::default_tenhou()
        };
        let mut mr = GameState::new(0, false, Some(905), 0, rule_tenhou_custom);
        for p in &mut mr.players {
            p.score = 25_000;
        }
        mr.last_discard = Some((0, 0));
        mr.honba = 1;
        mr.riichi_sticks = 2;
        mr.apply_log_action(&LogAction::Hule {
            hules: vec![
                sample_hule(3, false, 8_000, false, vec![1]),
                sample_hule(1, false, 8_000, false, vec![1]),
            ],
        });
        assert_eq!(mr.players[1].score, 35_600);
        assert_eq!(mr.players[3].score, 33_000);
        assert_eq!(mr.players[0].score, 8_400);

        // M20: PAO Ron respects yakuman_pao_is_liability_only and is_suuankou_tanki_double.
        let mut pao_full = GameState::new(0, false, Some(906), 0, rule_tenhou_custom);
        for p in &mut pao_full.players {
            p.score = 50_000;
        }
        pao_full.players[0].pao.insert(37, 2);
        pao_full.last_discard = Some((1, 132));
        pao_full.apply_log_action(&LogAction::Hule {
            hules: vec![sample_hule(0, false, 64_000, true, vec![37, 48])],
        });
        assert_eq!(pao_full.players[2].score, 18_000);
        assert_eq!(pao_full.players[1].score, 18_000);

        let rule_liab = GameRule {
            yakuman_pao_is_liability_only: true,
            ..rule_tenhou_custom
        };
        let mut pao_part = GameState::new(0, false, Some(907), 0, rule_liab);
        for p in &mut pao_part.players {
            p.score = 50_000;
        }
        pao_part.players[0].pao.insert(37, 2);
        pao_part.last_discard = Some((1, 132));
        pao_part.apply_log_action(&LogAction::Hule {
            hules: vec![sample_hule(0, false, 64_000, true, vec![37, 48])],
        });
        assert_eq!(pao_part.players[2].score, 34_000);
        assert_eq!(pao_part.players[1].score, 2_000);

        // M20: effective_tenpai_pool used on LogAction::NoTile.
        let mut nt = GameState::new(0, false, Some(908), 0, rule_tenhou_custom);
        for p in &mut nt.players {
            p.reset_round();
            p.score = 25_000;
            p.nagashi_eligible = false;
        }
        nt.players[0].hand = vec![0, 4, 8, 12, 17, 20, 24, 28, 32, 40, 44, 48, 53];
        nt.players[0].sync_cache();
        nt.apply_log_action(&LogAction::NoTile);
        assert_eq!(nt.players[0].score, 31_000);
        assert_eq!(nt.players[1].score, 23_000);
    }
}
