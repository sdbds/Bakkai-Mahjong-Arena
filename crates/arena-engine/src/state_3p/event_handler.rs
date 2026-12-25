use arena_lut::action::{Action, ActionType, Phase};
use arena_lut::evaluator::evaluate_from_tiles_and_codes;
use arena_lut::parser::mjai_to_tid;
use arena_lut::types::{Conditions, INITIAL_HAND_SIZE, Meld, MeldType, TILES_3P, Wind};

use crate::replay_types::{LogAction, MjaiEvent};
use crate::state_3p::GameState3P;
use crate::state_3p::legal_actions::GameState3PLegalActions;
use crate::state_4p::event_handler::{record_pao_if_triggered, yakuman_fan_value};

fn parse_mjai_tile(s: &str) -> Option<u8> {
    mjai_to_tid(s)
}

pub trait GameState3PEventHandler {
    fn apply_mjai_event(&mut self, event: MjaiEvent);
    fn apply_log_action(&mut self, action: &LogAction);
}

impl GameState3PEventHandler for GameState3P {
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
            // R5-11: In pure MJAI replay (no `step(Pass)`), finalize deferred Kokushi-chankan `Ankan`
            // and retire unrobbed 3P `Kita` first-turn / ippatsu windows.
            if let Some((pk_pid, pk_act)) = self.pending_kan.take() {
                if pk_act.action_type == ActionType::Ankan {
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
                } else if pk_act.action_type == ActionType::Kita {
                    self.is_first_turn = false;
                    for p in &mut self.players {
                        p.ippatsu_cycle = false;
                    }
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
            // R5-12: Any open call or kan breaks every player's ippatsu cycle immediately.
            // (3P Kita preserves ippatsu while a robbed-Kita Ron window is open.)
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
                self.riichi_sutehais = [None; 3];
                self.last_tedashis = [None; 3];
                self.wall.tiles = vec![0; TILES_3P - INITIAL_HAND_SIZE * 3];
                self.wall.dora_indicators = parse_mjai_tile(&dora_marker).into_iter().collect();
                self.wall.dora_indicator_tiles = [0; 5];
                self.wall.ura_indicator_tiles = [0; 5];
                if let Some(&first_dora) = self.wall.dora_indicators.first() {
                    self.wall.dora_indicator_tiles[0] = first_dora;
                    if !self.wall.tiles.is_empty() {
                        self.wall.tiles[0] = first_dora;
                    }
                }
                self.wall.rinshan_draw_count = 0;
                self.wall.pending_kan_dora_count = 0;
                // Match _initialize_round: 14 = dead wall (rinshan + dora stacks).
                // Without this reset, drawable_count carries over from prior rounds
                // and can fall below riichi/kan legality thresholds on replay.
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
                // R4-11: Propagate deferred kan/kita->tsumo rinshan status into `is_rinshan_flag`
                // only when the same seat draws (matching 4P and `LogAction::DealTile`).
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
                    self.players[actor].nagashi_eligible = false;
                    self.players[actor].riichi_stage = false;
                    self.current_claims.clear();
                    self.active_players.clear();
                    self.current_player = u8::MAX;
                    self.phase = Phase::WaitAct;
                    self.needs_tsumo = true;
                    return;
                };
                self.current_player = actor as u8;
                let is_riichi_discard = self.players[actor].riichi_stage;
                self.players[actor].remove_hand_tile(tile);
                self.players[actor].push_discard(tile, !tsumogiri, is_riichi_discard);
                self.players[actor].nagashi_eligible &= arena_lut::types::is_terminal_tile(tile);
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

                // Populate current_claims for reaction phase (pon/ron)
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
                    // No reactions possible; nobody should act until next tsumo
                    self.phase = Phase::WaitAct;
                    self.active_players.clear();
                    self.current_player = u8::MAX; // sentinel: no active player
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

                for t in &[c1, c2] {
                    self.players[actor].remove_hand_tile(*t);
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
                // Kuikae (swap-calling) forbidden: cannot discard the
                // same tile type that was just pon'd.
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
                // Chi shouldn't happen in 3P, but handle gracefully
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

                for t in &[c1, c2] {
                    self.players[actor].remove_hand_tile(*t);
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
                self.current_player = actor as u8;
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
                // R5-11: Check Kokushi Musou Chankan before mutating hand/melds (mirrors `state_3p/mod.rs`).
                let mut chankan_ronners = Vec::new();
                if self.rule.allows_ron_on_ankan_for_kokushi_musou
                    && let Some(&tile) = tiles.first()
                {
                    let np = self.players.len() as u8;
                    let tile_class = tile / 4;
                    for i in 0..np {
                        if i == actor as u8 {
                            continue;
                        }
                        let p = &self.players[i as usize];
                        if p.missed_agari_riichi || p.missed_agari_doujun {
                            continue;
                        }
                        let wmask = p.wait_mask(crate::TileSet::Sanma);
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
                            is_sanma: true,
                            num_players: np,
                            kita_count: p.kita_tiles.len() as u8,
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
                            true,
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
                    let wmask = p.wait_mask(crate::TileSet::Sanma);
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
                        kita_count: p.kita_tiles.len() as u8,
                        is_sanma: true,
                        num_players: np,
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
                        true,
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
                if let Some(pk_pid) = self
                    .pending_kan
                    .as_ref()
                    .filter(|(_, act)| act.action_type == ActionType::Kita)
                    .map(|(pk_pid, _)| *pk_pid)
                {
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
                    self.pending_kan = None;
                    self.is_first_turn = false;
                    for p in &mut self.players {
                        p.ippatsu_cycle = false;
                    }
                    self.phase = Phase::WaitAct;
                    self.active_players.clear();
                    self.current_player = pk_pid;
                }
                if let Some(tile) = parse_mjai_tile(&dora_marker)
                    && self.wall.dora_indicators.len() < 5
                {
                    self.wall.dora_indicators.push(tile);
                }
            }
            MjaiEvent::Kita { actor } => {
                if actor >= self.players.len() {
                    return;
                }
                let north_id = 30;
                let mut kita_tile: Option<u8> = None;
                if let Some(tile) = self.players[actor].remove_hand_tile_by_kind(north_id) {
                    self.players[actor].kita_tiles.push(tile);
                    kita_tile = Some(tile);
                }
                // Kita can be ronned; populate current_claims for reaction phase
                let np = self.players.len() as u8;
                self.current_player = actor as u8;
                self.drawn_tile = None;
                self.is_rinshan_flag = false;
                self.is_after_kan = true;
                self.is_first_turn = false;
                if self.rule.kita_breaks_ippatsu_immediately {
                    for p in &mut self.players {
                        p.ippatsu_cycle = false;
                    }
                }
                self.current_claims.clear();
                self.active_players.clear();
                if let Some(tile) = kita_tile {
                    let mut claim_active = Vec::new();
                    if self.rule.allows_ron_on_kita {
                        for i in 0..np {
                            if i == actor as u8 {
                                continue;
                            }
                            // Unified with live `handle_kita`: obeys `allows_ron_on_kita`,
                            // `kita_ron_kokushi_only`, `kita_breaks_ippatsu_immediately`, and `houtei: false`.
                            let (claim, missed) = self.kita_ron_claim(i, tile);
                            if let Some(ron) = claim {
                                claim_active.push(i);
                                self.current_claims.insert(i, vec![ron]);
                            } else if missed {
                                self.players[i as usize].missed_agari_doujun = true;
                                if self.players[i as usize].riichi_declared {
                                    self.players[i as usize].missed_agari_riichi = true;
                                }
                            }
                        }
                    }
                    if !claim_active.is_empty() {
                        // R5-11: Populate both `last_discard` and `pending_kan` (mirrors `state_3p/sanma.rs`).
                        self.pending_kan = Some((
                            actor as u8,
                            Action::new(ActionType::Kita, Some(tile), vec![], Some(actor as u8)),
                        ));
                        self.last_discard = Some((actor as u8, tile));
                        self.phase = Phase::WaitResponse;
                        self.active_players = claim_active;
                    } else {
                        self.pending_kan = None;
                        self.is_first_turn = false;
                        for p in &mut self.players {
                            p.ippatsu_cycle = false;
                        }
                        self.phase = Phase::WaitAct;
                        self.active_players.clear();
                        self.current_player = actor as u8;
                    }
                } else {
                    self.pending_kan = None;
                    self.is_first_turn = false;
                    for p in &mut self.players {
                        p.ippatsu_cycle = false;
                    }
                    self.phase = Phase::WaitAct;
                    self.active_players.clear();
                    self.current_player = actor as u8;
                }
                self.needs_tsumo = true;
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
        let np: u8 = 3;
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
                // Reset same-turn furiten after own discard.
                self.players[s].missed_agari_doujun = false;

                if *is_liqi || *is_wliqi {
                    if !self.players[s].riichi_declared {
                        self.players[s].riichi_declared = true;
                        if *is_wliqi {
                            self.players[s].double_riichi_declared = true;
                        }
                        self.riichi_pending_acceptance = Some(s as u8);
                    }
                    self.players[s].riichi_declaration_index =
                        Some(self.players[s].discards.len().saturating_sub(1));
                }
                // Track nagashi eligibility: discard must be terminal/honor
                self.players[s].nagashi_eligible &= arena_lut::types::is_terminal_tile(t);
                self.current_player = (s as u8 + 1) % np;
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
                let was_after_kan = std::mem::replace(&mut self.is_after_kan, false);
                if was_after_kan {
                    // Rinshan draw after unrobbed kan/kita clears ippatsu for all seats.
                    for p in &mut self.players {
                        p.ippatsu_cycle = false;
                    }
                }
                // Accept pending riichi deposit (discard was not ronned)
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
                self.is_rinshan_flag = was_after_kan && *seat == prev_player as usize;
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
                // Accept pending riichi deposit (discard was not ronned)
                if let Some(rp) = self.riichi_pending_acceptance.take() {
                    self.players[rp as usize].score -= 1000;
                    self.riichi_sticks += 1;
                }
                for p in &mut self.players {
                    p.ippatsu_cycle = false;
                }
                // Discard was called → discarder loses nagashi eligibility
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
                }
                self.players[*seat].hand.sort();
                self.current_player = *seat as u8;
                self.phase = Phase::WaitAct;
                self.active_players = vec![self.current_player];
                self.needs_tsumo = true;
                self.is_first_turn = false;
                self.is_after_kan = true;
                // Record as last_discard so chankan ron (Hule) can identify
                // the kan declarer as the payer (e.g. kokushi chankan on ankan).
                self.last_discard = Some((*seat as u8, tiles[0]));
            }
            LogAction::Dora { dora_marker } => {
                if self.is_after_kan {
                    for p in &mut self.players {
                        p.ippatsu_cycle = false;
                    }
                }
                if self.wall.dora_indicators.len() < 5 {
                    self.wall.dora_indicators.push(*dora_marker);
                }
            }
            LogAction::BaBei { seat, .. } => {
                // Accept pending riichi deposit (discard was not ronned); preserve ippatsu until unrobbed DealTile/Dora.
                if let Some(rp) = self.riichi_pending_acceptance.take() {
                    self.players[rp as usize].score -= 1000;
                    self.players[rp as usize].ippatsu_cycle = true;
                    self.riichi_sticks += 1;
                }
                // Remove a North tile from hand and add to kita_tiles
                let north_34: u8 = 30; // 4z = North
                if let Some(tile) = self.players[*seat].remove_hand_tile_by_kind(north_34) {
                    self.players[*seat].kita_tiles.push(tile);
                    // Record as last_discard so ron-on-kita (Hule) can identify
                    // the kita declarer as the payer.
                    self.last_discard = Some((*seat as u8, tile));
                }
                self.players[*seat].hand.sort();
                self.current_player = *seat as u8;
                self.phase = Phase::WaitAct;
                self.active_players = vec![self.current_player];
                self.needs_tsumo = true;
                self.is_first_turn = false;
                self.is_after_kan = true; // Rinshan draw follows Kita, like after Kan
            }
            LogAction::Hule { hules } => {
                // If a riichi deposit is pending and this is a ron, the deposit
                // is voided (MjSoul does not deduct it when the discard is ronned).
                // Also detect chankan-on-Kita: mjsoul marks it as zimo=true,
                // but the winner is not the current player.
                let first_is_ron = hules
                    .first()
                    .is_some_and(|h| !h.zimo || h.seat as u8 != self.current_player);
                if first_is_ron {
                    self.riichi_pending_acceptance = None;
                }

                let mut order: Vec<usize> = (0..hules.len()).collect();
                let np_usize = usize::from(np);
                if first_is_ron && let Some((discarder, _)) = self.last_discard {
                    let d = usize::from(discarder) % np_usize;
                    order
                        .sort_by_key(|&idx| (hules[idx].seat % np_usize + np_usize - d) % np_usize);
                }

                let honba = self.honba;
                let honba_unit = self.rule.honba_unit as i32;
                let riichi_on_table = self.riichi_sticks;
                let mut honba_taken = false;

                for &idx in &order {
                    let h = &hules[idx];
                    let winner = h.seat;
                    // Detect chankan-on-Kita: zimo=true but winner != current player
                    let is_tsumo = h.zimo && h.seat as u8 == self.current_player;

                    if is_tsumo {
                        let is_oya = (winner as u8) == self.oya;

                        // Check PAO (sekinin barai) for yakuman tsumo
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
                            let tsumo_total: i32 = if is_oya {
                                h.point_zimo_xian as i32 * (np as i32 - 1)
                            } else {
                                h.point_zimo_qin as i32 + h.point_zimo_xian as i32 * (np as i32 - 2)
                            };
                            let honba_total = honba as i32 * (np as i32 - 1) * honba_unit;

                            if let Some(pp) = pao_payer {
                                if self.rule.yakuman_pao_is_liability_only {
                                    let pao_amt = if total_yakuman_val > 0 {
                                        tsumo_total * pao_yakuman_val / total_yakuman_val
                                    } else {
                                        tsumo_total
                                    };
                                    let non_pao_amt = tsumo_total - pao_amt;
                                    self.players[pp as usize].score -= pao_amt + honba_total;
                                    self.players[winner].score += pao_amt + honba_total;

                                    if non_pao_amt > 0 && tsumo_total > 0 {
                                        for i in 0..np as usize {
                                            if i != winner {
                                                let share = if is_oya {
                                                    non_pao_amt / (np as i32 - 1)
                                                } else if (i as u8) == self.oya {
                                                    h.point_zimo_qin as i32 * non_pao_amt
                                                        / tsumo_total
                                                } else {
                                                    h.point_zimo_xian as i32 * non_pao_amt
                                                        / tsumo_total
                                                };
                                                self.players[i].score -= share;
                                                self.players[winner].score += share;
                                            }
                                        }
                                    }
                                } else {
                                    let full_amt = tsumo_total + honba_total;
                                    self.players[pp as usize].score -= full_amt;
                                    self.players[winner].score += full_amt;
                                }
                            }
                        } else {
                            // Standard tsumo distribution (no pao)
                            for i in 0..np as usize {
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
                        // Ron (honba goes to first winner in head-bump order)
                        let ron_honba = if !honba_taken {
                            honba_taken = true;
                            honba
                        } else {
                            0
                        };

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

                        let honba_pts = ron_honba as i32 * (np as i32 - 1) * honba_unit;
                        if let Some(pp) = pao_payer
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
                            self.players[winner].score += pao_share + discarder_share;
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
                            arena_lut::score::calculate_score(5, 30, is_oya, true, 0, np);
                        if is_oya {
                            for i in 0..np as usize {
                                if i as u8 != w {
                                    self.players[i].score -= score_res.pay_tsumo_ko as i32;
                                    self.players[w as usize].score += score_res.pay_tsumo_ko as i32;
                                }
                            }
                        } else {
                            for i in 0..np as usize {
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
                    let tenpai = self
                        .players
                        .each_ref()
                        .map(|p| p.wait_mask(crate::TileSet::Sanma) != 0);
                    let deltas = self.rule.distribute_tenpai_pool(&tenpai);
                    for (p, delta) in self.players.iter_mut().zip(deltas) {
                        p.score += delta;
                    }
                }
                self.is_done = true;
            }
            LogAction::LiuJu { .. } => {
                // R4-21: Finalize pending riichi deposit (matching `state_4p/event_handler.rs`).
                if let Some(rp) = self.riichi_pending_acceptance.take() {
                    self.players[rp as usize].score -= 1000;
                    self.riichi_sticks += 1;
                }
                self.is_done = true;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use arena_lut::rule::GameRule;

    use super::*;
    use crate::replay_types::HuleData;

    #[test]
    fn h9_h11_h13_m20_m21_l22_3p_event_handler_regressions() {
        // H9: masked tiles are omitted from hands and dora indicators.
        let mut st = GameState3P::new(0, false, Some(911), 0, GameRule::default_sanma_tenhou());
        st.apply_mjai_event(MjaiEvent::StartKyoku {
            bakaze: "E".into(),
            kyoku: 1,
            honba: 0,
            kyoutaku: 0,
            oya: 0,
            scores: vec![35_000; 3],
            dora_marker: "?".into(),
            tehais: vec![vec!["?".into(); 13]; 3],
        });
        assert!(st.wall.dora_indicators.is_empty());
        assert!(st.players[0].hand.is_empty());
        assert_eq!(st.players[0].counts34[0], 0);

        // H11: West seat (3rd discard) keeps double_riichi_declared.
        st.is_first_turn = true;
        st.turn_count = 2;
        st.players[2].hand = vec![0, 32, 36, 40, 44, 48, 52, 56, 60, 72, 76, 80, 108, 109];
        st.players[2].sync_cache();
        st.apply_mjai_event(MjaiEvent::Reach { actor: 2 });
        st.apply_mjai_event(MjaiEvent::Dahai {
            actor: 2,
            pai: "1m".into(),
            tsumogiri: true,
        });
        assert!(st.players[2].double_riichi_declared);
        assert!(!st.is_first_turn);

        // H13: unified Kita Ippatsu rule — Mahjong Soul preserves ippatsu during robbed Kita WaitResponse
        // and clears on Dora, while Tenhou Sanma breaks ippatsu immediately on Kita declaration.
        let mut sk_tenhou =
            GameState3P::new(0, false, Some(912), 0, GameRule::default_sanma_tenhou());
        sk_tenhou.players[0].hand = vec![120, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84];
        sk_tenhou.players[0].sync_cache();
        sk_tenhou.players[1].hand = vec![121, 36, 40, 44, 48, 52, 56, 72, 76, 80, 124, 125, 126];
        sk_tenhou.players[1].sync_cache();
        sk_tenhou.players[1].riichi_declared = true;
        sk_tenhou.players[1].ippatsu_cycle = true;
        sk_tenhou.apply_mjai_event(MjaiEvent::Kita { actor: 0 });
        assert_eq!(sk_tenhou.phase, Phase::WaitResponse);
        assert!(!sk_tenhou.players[1].ippatsu_cycle);
        assert!(!sk_tenhou.is_first_turn);

        let mut sk = GameState3P::new(0, false, Some(912), 0, GameRule::default_sanma_mjsoul());
        sk.players[0].hand = vec![120, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84];
        sk.players[0].sync_cache();
        sk.players[1].hand = vec![121, 36, 40, 44, 48, 52, 56, 72, 76, 80, 124, 125, 126];
        sk.players[1].sync_cache();
        sk.players[1].riichi_declared = true;
        sk.players[1].ippatsu_cycle = true;
        sk.apply_mjai_event(MjaiEvent::Kita { actor: 0 });
        assert_eq!(sk.phase, Phase::WaitResponse);
        assert!(sk.players[1].ippatsu_cycle);
        sk.apply_mjai_event(MjaiEvent::Dora {
            dora_marker: "1p".into(),
        });
        assert!(!sk.players[1].ippatsu_cycle);
        assert!(!sk.is_first_turn);

        // M21: Tsumo by a different seat after is_after_kan must not set is_rinshan_flag.
        sk.is_after_kan = true;
        sk.current_player = 0;
        sk.apply_mjai_event(MjaiEvent::Tsumo {
            actor: 1,
            pai: "1s".into(),
        });
        assert!(!sk.is_rinshan_flag);

        // M20: duplicate is_liqi DiscardTile does not re-arm riichi_pending_acceptance;
        // multi-ron head-bump order mod 3 with custom honba_unit.
        let rule = GameRule {
            honba_unit: 300,
            ..GameRule::default_sanma_tenhou()
        };
        let mut lg = GameState3P::new(0, false, Some(913), 0, rule);
        lg.players[0].riichi_declared = true;
        lg.riichi_pending_acceptance = None;
        lg.apply_log_action(&LogAction::DiscardTile {
            seat: 0,
            tile: 36,
            is_liqi: true,
            is_wliqi: false,
            doras: None,
        });
        assert_eq!(lg.riichi_pending_acceptance, None);
        for p in &mut lg.players {
            p.score = 35_000;
        }
        lg.last_discard = Some((1, 36));
        lg.honba = 1;
        lg.riichi_sticks = 1;
        lg.apply_log_action(&LogAction::Hule {
            hules: vec![
                HuleData {
                    seat: 0,
                    hu_tile: 36,
                    zimo: false,
                    count: 0,
                    fu: 30,
                    fans: vec![1],
                    li_doras: None,
                    yiman: false,
                    point_rong: 8_000,
                    point_zimo_qin: 0,
                    point_zimo_xian: 0,
                },
                HuleData {
                    seat: 2,
                    hu_tile: 36,
                    zimo: false,
                    count: 0,
                    fu: 30,
                    fans: vec![1],
                    li_doras: None,
                    yiman: false,
                    point_rong: 8_000,
                    point_zimo_qin: 0,
                    point_zimo_xian: 0,
                },
            ],
        });
        // Closest seat after discarder 1 in 3P is seat 2: gets honba (2 * 300) + riichi stick (1000).
        assert_eq!(lg.players[2].score, 44_600);
        assert_eq!(lg.players[0].score, 43_000);

        // L22: replay Dora events cap at 5 indicators and _get_ura_markers bounds length safely.
        for _ in 0..8 {
            lg.apply_mjai_event(MjaiEvent::Dora {
                dora_marker: "9p".into(),
            });
        }
        assert_eq!(lg.wall.dora_indicators.len(), 5);
        lg.wall.dora_indicators.extend_from_slice(&[0, 4, 8]);
        assert!(lg._get_ura_markers().len() <= lg.wall.ura_indicator_tiles.len());
    }
}
