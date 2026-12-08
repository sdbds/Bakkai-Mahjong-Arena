use arena_lut::action::{Action, ActionType, Phase};
use arena_lut::evaluator::evaluate_from_tiles_and_codes;
use arena_lut::lut::luts;
use arena_lut::parser::mjai_to_tid;
use arena_lut::types::{Conditions, INITIAL_HAND_SIZE, Meld, MeldType, TILES_3P, Wind};

use crate::replay_types::{LogAction, MjaiEvent};
use crate::state_3p::GameState3P;
use crate::state_3p::legal_actions::GameState3PLegalActions;

fn parse_mjai_tile(s: &str) -> u8 {
    mjai_to_tid(s).unwrap_or(0)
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
                | MjaiEvent::Kita { .. }
        ) {
            self.is_first_turn = false;
            // R5-12: Any open call, kan, or kita breaks every player's ippatsu cycle.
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
                self.wall.dora_indicators = vec![parse_mjai_tile(&dora_marker)];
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
                        hand.push(parse_mjai_tile(tile_str));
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
                self.current_player = actor as u8;
                self.drawn_tile = Some(tile);
                // R4-11: Propagate deferred kan/kita->tsumo rinshan status into `is_rinshan_flag`.
                self.is_rinshan_flag = std::mem::replace(&mut self.is_after_kan, false);
                self.players[actor].add_hand_tile(tile);
                self.players[actor].hand.sort();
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
                let tile = parse_mjai_tile(&pai);
                self.current_player = actor as u8;
                let is_riichi_discard = self.players[actor].riichi_stage;
                self.players[actor].remove_hand_tile(tile);
                self.players[actor].push_discard(tile, !tsumogiri, is_riichi_discard);
                self.last_discard = Some((actor as u8, tile));
                if !tsumogiri {
                    self.last_tedashis[actor] = Some(tile);
                }
                self.drawn_tile = None;
                // R4-11: Clear rinshan/after-kan flags BEFORE claim evaluation so Houtei Ron is enabled.
                self.is_rinshan_flag = false;
                self.is_after_kan = false;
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
                    if self.is_first_turn {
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
                pai,
                consumed,
                ..
            } => {
                if actor >= self.players.len() || consumed.len() < 2 {
                    return;
                }
                let tile = parse_mjai_tile(&pai);
                self.current_player = actor as u8;
                let c1 = parse_mjai_tile(&consumed[0]);
                let c2 = parse_mjai_tile(&consumed[1]);
                let form_tiles = vec![tile, c1, c2];

                for t in &[c1, c2] {
                    self.players[actor].remove_hand_tile(*t);
                }

                self.players[actor].melds.push(Meld {
                    meld_type: MeldType::Pon,
                    tiles: form_tiles,
                    opened: true,
                    from_who: -1,
                    called_tile: Some(tile),
                });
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
                pai,
                consumed,
                ..
            } => {
                if actor >= self.players.len() || consumed.len() < 2 {
                    return;
                }
                // Chi shouldn't happen in 3P, but handle gracefully
                let tile = parse_mjai_tile(&pai);
                self.current_player = actor as u8;
                let c1 = parse_mjai_tile(&consumed[0]);
                let c2 = parse_mjai_tile(&consumed[1]);
                let form_tiles = vec![tile, c1, c2];

                for t in &[c1, c2] {
                    self.players[actor].remove_hand_tile(*t);
                }

                self.players[actor].melds.push(Meld {
                    meld_type: MeldType::Chi,
                    tiles: form_tiles,
                    opened: true,
                    from_who: -1,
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
                pai,
                consumed,
                ..
            } => {
                if actor >= self.players.len() {
                    return;
                }
                let tile = parse_mjai_tile(&pai);
                self.current_player = actor as u8;
                let mut tiles = vec![tile];
                for c in &consumed {
                    tiles.push(parse_mjai_tile(c));
                }

                for c in &consumed {
                    let tv = parse_mjai_tile(c);
                    self.players[actor].remove_hand_tile(tv);
                }

                self.players[actor].melds.push(Meld {
                    meld_type: MeldType::Daiminkan,
                    tiles,
                    opened: true,
                    from_who: -1,
                    called_tile: Some(tile),
                });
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
                let tiles: Vec<u8> = consumed.iter().map(|c| parse_mjai_tile(c)).collect();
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
                        let wmask = lut.wait_mask_34_3p(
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
                let tile = parse_mjai_tile(&pai);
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
                    let wmask = lut.wait_mask_34_3p(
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
                let tile = parse_mjai_tile(&dora_marker);
                self.wall.dora_indicators.push(tile);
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
                self.current_claims.clear();
                self.active_players.clear();
                if let Some(tile) = kita_tile {
                    let mut claim_active = Vec::new();
                    for i in 0..np {
                        if i == actor as u8 {
                            continue;
                        }
                        // For kita, only ron is possible (no pon/kan)
                        let (legals, missed) =
                            self._get_claim_actions_for_player(i, actor as u8, tile);
                        if missed {
                            self.players[i as usize].missed_agari_doujun = true;
                            if self.players[i as usize].riichi_declared {
                                self.players[i as usize].missed_agari_riichi = true;
                            }
                        }
                        let ron_only: Vec<_> = legals
                            .into_iter()
                            .filter(|a| a.action_type == ActionType::Ron)
                            .collect();
                        if !ron_only.is_empty() {
                            claim_active.push(i);
                            self.current_claims.insert(i, ron_only);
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
                        self.phase = Phase::WaitAct;
                        self.active_players.clear();
                        self.current_player = u8::MAX;
                    }
                } else {
                    self.phase = Phase::WaitAct;
                    self.active_players.clear();
                    self.current_player = u8::MAX;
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
                // Reset same-turn furiten after own discard.
                self.players[s].missed_agari_doujun = false;

                self.players[s].riichi_declared =
                    self.players[s].riichi_declared || *is_liqi || *is_wliqi;
                if *is_wliqi {
                    self.players[s].double_riichi_declared = true;
                }
                if *is_liqi || *is_wliqi {
                    self.players[s].riichi_declaration_index =
                        Some(self.players[s].discards.len() - 1);
                    self.riichi_pending_acceptance = Some(s as u8);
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
                // Accept pending riichi deposit (discard was not ronned)
                if let Some(rp) = self.riichi_pending_acceptance.take() {
                    self.players[rp as usize].score -= 1000;
                    self.riichi_sticks += 1;
                }
                self.players[*seat].add_hand_tile(*tile);
                self.drawn_tile = Some(*tile);
                self.current_player = *seat as u8;
                self.phase = Phase::WaitAct;
                self.active_players = vec![self.current_player];
                self.is_rinshan_flag = self.is_after_kan && *seat == self.current_player as usize;
                self.needs_tsumo = false;
                self.is_after_kan = false;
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
                self.wall.dora_indicators.push(*dora_marker);
            }
            LogAction::BaBei { seat, .. } => {
                // Accept pending riichi deposit (discard was not ronned)
                if let Some(rp) = self.riichi_pending_acceptance.take() {
                    self.players[rp as usize].score -= 1000;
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

                let honba = self.honba;
                let riichi_on_table = self.riichi_sticks;
                let mut honba_taken = false;

                for h in hules {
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
                                let val: i32 = if [47, 48, 49, 50].contains(&yid) {
                                    2
                                } else {
                                    1
                                };
                                total_yakuman_val += val;
                                if let Some(&liable) = self.players[winner].pao.get(&(yid as u8)) {
                                    pao_yakuman_val += val;
                                    pao_payer = Some(liable);
                                }
                            }
                        }

                        if pao_yakuman_val > 0 {
                            // PAO tsumo: pao payer pays the full tsumo total
                            // for the liable portion.
                            let tsumo_total: i32 = if is_oya {
                                // Oya: each ko pays xian, total = xian * (np-1)
                                h.point_zimo_xian as i32 * (np as i32 - 1)
                            } else {
                                // Ko: oya pays qin, each other ko pays xian
                                h.point_zimo_qin as i32 + h.point_zimo_xian as i32 * (np as i32 - 2)
                            };
                            let pao_amt = if total_yakuman_val > 0 {
                                tsumo_total * pao_yakuman_val / total_yakuman_val
                            } else {
                                tsumo_total
                            };
                            let non_pao_amt = tsumo_total - pao_amt;

                            if let Some(pp) = pao_payer {
                                self.players[pp as usize].score -= pao_amt;
                                self.players[winner].score += pao_amt;
                            }

                            // Non-PAO part split normally
                            if non_pao_amt > 0 {
                                for i in 0..np as usize {
                                    if i != winner {
                                        let share = if is_oya {
                                            non_pao_amt / (np as i32 - 1)
                                        } else if (i as u8) == self.oya {
                                            // Approximate: qin share
                                            h.point_zimo_qin as i32 * non_pao_amt / tsumo_total
                                        } else {
                                            h.point_zimo_xian as i32 * non_pao_amt / tsumo_total
                                        };
                                        self.players[i].score -= share;
                                        self.players[winner].score += share;
                                    }
                                }
                            }

                            // Honba paid by pao payer
                            if let Some(pp) = pao_payer {
                                let honba_total = honba as i32 * (np as i32 - 1) * 100;
                                self.players[pp as usize].score -= honba_total;
                                self.players[winner].score += honba_total;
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
                                    let pay = base_pay as i32 + honba as i32 * 100;
                                    self.players[i].score -= pay;
                                    self.players[winner].score += pay;
                                }
                            }
                        }
                    } else if let Some((discarder, _)) = self.last_discard {
                        // Ron
                        let ron_honba = if !honba_taken {
                            honba_taken = true;
                            honba
                        } else {
                            0
                        };

                        // Check PAO for ron
                        let mut pao_payer = None;
                        let mut pao_yakuman_val: i32 = 0;
                        let mut total_yakuman_val: i32 = 0;

                        if h.yiman {
                            for &yid in &h.fans {
                                let val: i32 = if [47, 48, 49, 50].contains(&yid) {
                                    2
                                } else {
                                    1
                                };
                                total_yakuman_val += val;
                                if let Some(&liable) = self.players[winner].pao.get(&(yid as u8)) {
                                    pao_yakuman_val += val;
                                    pao_payer = Some(liable);
                                }
                            }
                        }

                        if pao_yakuman_val > 0 {
                            let pp = pao_payer.unwrap_or(discarder);
                            let ron_total = h.point_rong as i32;
                            let pao_amt = ron_total * pao_yakuman_val / total_yakuman_val;
                            let honba_pts = ron_honba as i32 * (np as i32 - 1) * 100;

                            // PAO ron: split between pao payer and discarder
                            let pao_share = pao_amt / 2 + honba_pts;
                            let discarder_share = ron_total - pao_amt / 2;

                            self.players[pp as usize].score -= pao_share;
                            self.players[discarder as usize].score -= discarder_share;
                            self.players[winner].score += pao_share + discarder_share;
                        } else {
                            // Standard ron
                            let pay =
                                h.point_rong as i32 + ron_honba as i32 * (np as i32 - 1) * 100;
                            self.players[discarder as usize].score -= pay;
                            self.players[winner].score += pay;
                        }
                    }
                }

                // Distribute riichi sticks to first winner
                if !hules.is_empty() {
                    let winner = hules[0].seat;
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
                    // Regular tenpai/noten payments (pool = 2000 in 3P)
                    let lut = luts();
                    let mut tenpai = [false; 3];
                    for (i, p) in self.players.iter().enumerate() {
                        if i < 3 {
                            tenpai[i] =
                                lut.is_tenpai(&p.counts34, &p.base5_codes, p.melds.len(), true);
                        }
                    }
                    let num_tp = tenpai.iter().filter(|&&t| t).count();
                    if num_tp > 0 && num_tp < 3 {
                        let pk = 2000 / num_tp as i32;
                        let pn = 2000 / (3 - num_tp) as i32;
                        for (i, tp) in tenpai.iter().enumerate() {
                            let delta = if *tp { pk } else { -pn };
                            self.players[i].score += delta;
                        }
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
