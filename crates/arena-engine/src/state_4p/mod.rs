use std::collections::HashMap;

use arena_lut::action::{Action, ActionType, Phase};
use arena_lut::bitpack::{DrawReason, EventWord32};
use arena_lut::evaluator::evaluate_from_tiles_and_codes;
use arena_lut::lut::luts;
use arena_lut::rule::GameRule;
use arena_lut::types::{Conditions, Meld, MeldType, WinResult, Wind};

use crate::event::EngineEvent;
use crate::replay_types::{LogAction, MjaiEvent};

pub mod event_handler;
pub mod game_mode;
pub mod legal_actions;
pub mod player;
pub mod wall;
use event_handler::GameStateEventHandler;
use game_mode::GameModeConfig;
use legal_actions::GameStateLegalActions;
use player::PlayerState;
use wall::WallState;

const NP: usize = 4;

#[derive(Debug, Clone)]
pub struct GameState {
    pub wall: WallState,
    pub players: [PlayerState; 4],

    pub current_player: u8,
    pub turn_count: u32,
    pub is_done: bool,
    pub needs_tsumo: bool,
    pub needs_initialize_next_round: bool,
    pub pending_oya_won: bool,
    pub pending_is_draw: bool,

    pub riichi_sticks: u32,
    pub phase: Phase,
    pub active_players: Vec<u8>,
    pub last_discard: Option<(u8, u8)>,
    pub current_claims: HashMap<u8, Vec<Action>>,
    pub pending_kan: Option<(u8, Action)>,

    pub oya: u8,
    pub honba: u8,
    pub kyoku_idx: u8,
    pub round_wind: u8,

    pub is_rinshan_flag: bool,
    pub is_first_turn: bool,
    pub riichi_pending_acceptance: Option<u8>,
    pub drawn_tile: Option<u8>,

    pub win_results: HashMap<u8, WinResult>,
    pub last_win_results: HashMap<u8, WinResult>,
    pub round_end_scores: Option<Vec<i32>>,

    pub events: Vec<EngineEvent>,
    pub event_words: Vec<EventWord32>,
    pub player_event_counts: [usize; NP],
    pub kyoku_start_event_counts: [usize; NP],

    pub mode: GameModeConfig,
    pub game_mode: u8,
    pub skip_mjai_logging: bool,
    pub seed: Option<u64>,
    pub rule: GameRule,
    pub last_error: Option<String>,
    pub is_after_kan: bool,

    pub riichi_sutehais: [Option<u8>; NP],
    pub last_tedashis: [Option<u8>; NP],
}

impl GameState {
    pub fn np(&self) -> usize {
        NP
    }

    pub fn new(
        game_mode: u8,
        skip_mjai_logging: bool,
        seed: Option<u64>,
        round_wind: u8,
        rule: GameRule,
    ) -> Self {
        Self::build_with_wall(
            game_mode,
            skip_mjai_logging,
            seed,
            round_wind,
            rule,
            WallState::new(seed),
        )
    }

    pub fn new_with_walls(
        game_mode: u8,
        skip_mjai_logging: bool,
        seed: Option<u64>,
        round_wind: u8,
        rule: GameRule,
        preset_walls: Vec<Vec<u8>>,
    ) -> Result<Self, String> {
        let mut wall = WallState::new(seed);
        if !preset_walls.is_empty() {
            wall.set_preset_walls(preset_walls)?;
        }
        Ok(Self::build_with_wall(
            game_mode,
            skip_mjai_logging,
            seed,
            round_wind,
            rule,
            wall,
        ))
    }

    fn build_with_wall(
        game_mode: u8,
        skip_mjai_logging: bool,
        seed: Option<u64>,
        round_wind: u8,
        rule: GameRule,
        wall: WallState,
    ) -> Self {
        let mode = GameModeConfig::from_game_mode(game_mode, rule);
        let players = [(); 4].map(|_| PlayerState::new(mode.starting_score()));

        let mut state = Self {
            wall,
            players,
            current_player: 0,
            turn_count: 0,
            is_done: false,
            needs_tsumo: false,
            needs_initialize_next_round: false,
            pending_oya_won: false,
            pending_is_draw: false,
            riichi_sticks: 0,
            phase: Phase::WaitAct,
            active_players: Vec::new(),
            last_discard: None,
            current_claims: HashMap::new(),
            pending_kan: None,
            oya: 0,
            honba: 0,
            kyoku_idx: 0,
            round_wind,
            is_rinshan_flag: false,
            is_first_turn: true,
            riichi_pending_acceptance: None,
            drawn_tile: None,
            win_results: HashMap::new(),
            last_win_results: HashMap::new(),
            round_end_scores: None,
            events: Vec::with_capacity(128),
            event_words: Vec::with_capacity(128),
            player_event_counts: [0; NP],
            kyoku_start_event_counts: [0; NP],
            mode,
            game_mode,
            skip_mjai_logging,
            seed,
            rule,
            last_error: None,
            is_after_kan: false,
            riichi_sutehais: [None; NP],
            last_tedashis: [None; NP],
        };

        state.push_event(EngineEvent::StartGame);
        state._initialize_round(0, round_wind, 0, 0, None, None);
        state
    }

    /// Clear logs and event counters in preparation for a new game.
    /// Call `_initialize_round()` afterwards to set up the first round.
    pub fn reset(&mut self) {
        self.wall.restart_preset_walls();
        self.events.clear();
        self.event_words.clear();
        self.player_event_counts = [0; NP];
        self.kyoku_start_event_counts = [0; NP];
        self.push_event(EngineEvent::StartGame);
    }

    /// Take index range of new `EngineEvent`s for `pid` since last consumption and advance cursor.
    pub fn take_new_event_range(&mut self, pid: u8) -> std::ops::Range<usize> {
        let p = pid as usize;
        let old = self.player_event_counts[p];
        let now = self.events.len();
        self.player_event_counts[p] = now;
        old.min(now)..now
    }

    /// Lazily render incremental MJAI lines for `pid` and advance `pid`'s event cursor.
    pub fn take_new_mjai_events(&mut self, pid: u8) -> Vec<String> {
        let range = self.take_new_event_range(pid);
        self.events[range]
            .iter()
            .map(|ev| ev.render_mjai(Some(pid), &self.rule))
            .collect()
    }

    /// Lazily render omniscient MJAI lines for the whole game.
    pub fn render_mjai_log(&self) -> Vec<String> {
        self.events
            .iter()
            .map(|ev| ev.render_mjai(None, &self.rule))
            .collect()
    }

    /// Lazily render masked MJAI lines for `pid` across the current kyoku.
    pub fn render_kyoku_mjai(&self, pid: u8) -> Vec<String> {
        let start = self.kyoku_start_event_counts[pid as usize].min(self.events.len());
        self.events[start..]
            .iter()
            .map(|ev| ev.render_mjai(Some(pid), &self.rule))
            .collect()
    }

    /// Final payoffs using rule's `compute_ranks_and_payoffs` (fixes `effective_uma`).
    pub fn payoffs(&self) -> Vec<i32> {
        let scores: Vec<i32> = self.players.iter().map(|p| p.score).collect();
        self.rule.compute_ranks_and_payoffs(&scores).1
    }

    pub fn step(&mut self, actions: &HashMap<u8, Action>) {
        if self.is_done {
            return;
        }

        if self.needs_initialize_next_round {
            self._initialize_next_round(self.pending_oya_won, self.pending_is_draw);
            return;
        }
        // Validation
        let np = NP;
        let mut normalized_kakan = None;
        for pid in 0..np {
            if let Some(act) = actions.get(&(pid as u8)) {
                let legals = self._get_legal_actions_internal(pid as u8);
                let is_valid = legals.iter().any(|l| {
                    if l.action_type != act.action_type {
                        return false;
                    }

                    if act.action_type == ActionType::Kakan {
                        normalized_kakan = act.resolve_kakan(l);
                        return normalized_kakan.is_some();
                    }

                    let tiles_match = l.tile == act.tile;
                    let consumes_match = l.consume_tiles == act.consume_tiles;

                    if tiles_match {
                        if consumes_match {
                            return true;
                        }
                        // Allow empty consume for Discard, Riichi, Tsumo, Ron, Pass
                        if act.consume_tiles.is_empty()
                            && matches!(
                                l.action_type,
                                ActionType::Discard
                                    | ActionType::Riichi
                                    | ActionType::Tsumo
                                    | ActionType::Ron
                                    | ActionType::Pass
                            )
                        {
                            return true;
                        }
                    }

                    if consumes_match && l.action_type == ActionType::Ankan {
                        return true;
                    }

                    // Allow None from python for context-implied actions
                    if act.tile.is_none() {
                        return matches!(
                            l.action_type,
                            ActionType::Tsumo
                                | ActionType::Ron
                                | ActionType::Riichi
                                | ActionType::KyushuKyuhai
                                | ActionType::Kita
                        );
                    }
                    false
                });

                if !is_valid {
                    let reason = format!("Error: Illegal Action by Player {}", pid);
                    self.last_error = Some(reason.clone());
                    self._trigger_ryukyoku(&reason);
                    return;
                }
            }
        }

        // --- Phase: WaitAct (Discards, Riichi, Tsumo, Kan) ---
        if self.phase == Phase::WaitAct {
            let pid = self.current_player;
            if let Some(act) = actions.get(&pid) {
                let act = normalized_kakan.as_ref().unwrap_or(act);
                match act.action_type {
                    ActionType::Discard => {
                        if let Some(tile) = act.tile {
                            let mut tsumogiri = false;
                            let mut valid = false;
                            if let Some(dt) = self.drawn_tile
                                && dt == tile
                            {
                                tsumogiri = true;
                                valid = true;
                            }
                            if self.players[pid as usize].remove_hand_tile(tile) {
                                self.players[pid as usize].hand.sort();
                                valid = true;
                                if let Some(dt) = self.drawn_tile
                                    && dt == tile
                                {
                                    tsumogiri = true;
                                }
                            }
                            if valid {
                                self._resolve_discard(pid, tile, tsumogiri);
                            }
                        }
                    }
                    ActionType::KyushuKyuhai => {
                        self._trigger_ryukyoku("kyushu_kyuhai");
                    }
                    ActionType::Riichi => {
                        let min_riichi_draws = if self.rule.allow_riichi_without_next_draw {
                            1
                        } else {
                            4
                        };
                        if self.players[pid as usize].score >= 1000
                            && self.wall.drawable_count >= min_riichi_draws
                            && !self.players[pid as usize].riichi_declared
                            && !self.players[pid as usize].riichi_stage
                        {
                            self.players[pid as usize].riichi_stage = true;
                            self.push_event(EngineEvent::Reach { actor: pid });
                            if let Some(t) = act.tile {
                                let mut tsumogiri = false;
                                if let Some(dt) = self.drawn_tile
                                    && dt == t
                                {
                                    tsumogiri = true;
                                }
                                if self.players[pid as usize].remove_hand_tile(t) {
                                    self.players[pid as usize].hand.sort();
                                }
                                self._resolve_discard(pid, t, tsumogiri);
                            }
                        }
                    }
                    ActionType::Ankan => {
                        // Declaring Ankan breaks first-turn and ippatsu immediately before Chankan checks
                        // (unified Tenhou / Mahjong Soul / M-League rule).
                        self.is_first_turn = false;
                        for p in &mut self.players {
                            p.ippatsu_cycle = false;
                        }
                        let tile = act.tile.or(act.consume_tiles.first().copied()).unwrap_or(0);
                        let mut chankan_ronners = Vec::new();
                        if self.rule.allows_ron_on_ankan_for_kokushi_musou {
                            for i in 0..np as u8 {
                                if i != pid
                                    && let Some(ron) = self.ankan_chankan_ron_claim(i, tile)
                                {
                                    chankan_ronners.push(i);
                                    self.current_claims.entry(i).or_default().push(ron);
                                }
                            }
                        }

                        if !chankan_ronners.is_empty() {
                            self.pending_kan = Some((pid, act.clone()));
                            self.phase = Phase::WaitResponse;
                            self.active_players = chankan_ronners;
                            self.last_discard = Some((pid, tile));
                        } else {
                            self._resolve_kan(pid, act.clone());
                        }
                    }
                    ActionType::Kakan => {
                        // Declaring Kakan breaks first-turn and ippatsu immediately before Chankan checks
                        // (unified Tenhou / Mahjong Soul / M-League rule).
                        self.is_first_turn = false;
                        for p in &mut self.players {
                            p.ippatsu_cycle = false;
                        }
                        let tile = act.tile.or(act.consume_tiles.first().copied()).unwrap_or(0);
                        let p_idx = pid as usize;

                        self.players[p_idx].remove_hand_tile(tile);
                        let mut pon_cons: Option<[u8; 3]> = None;
                        let mut pon_source: Option<u8> = None;
                        for m in self.players[p_idx].melds.iter_mut() {
                            if m.meld_type == MeldType::Pon && m.tiles[0] / 4 == tile / 4 {
                                pon_source =
                                    u8::try_from(m.from_who).ok().filter(|&s| s < np as u8);
                                let mut ordered = [0u8; 3];
                                let mut idx = 0usize;
                                if let Some(called) = m.called_tile
                                    && m.tiles.contains(&called)
                                {
                                    ordered[0] = called;
                                    idx = 1;
                                    let mut skipped_called = false;
                                    for &t in &m.tiles {
                                        if !skipped_called && t == called {
                                            skipped_called = true;
                                            continue;
                                        }
                                        if idx < 3 {
                                            ordered[idx] = t;
                                            idx += 1;
                                        }
                                    }
                                } else {
                                    for &t in m.tiles.iter().take(3) {
                                        ordered[idx] = t;
                                        idx += 1;
                                    }
                                }
                                if idx == 3 {
                                    pon_cons = Some(ordered);
                                }
                                m.meld_type = MeldType::Kakan;
                                m.tiles.push(tile);
                                m.tiles.sort();
                                break;
                            }
                        }

                        let cons3 = pon_cons.unwrap_or_else(|| {
                            let mut fallback = [0u8; 3];
                            for (ci, &ct) in act.consume_tiles.iter().take(3).enumerate() {
                                fallback[ci] = ct;
                            }
                            fallback
                        });
                        self.push_event(EngineEvent::Kakan {
                            actor: pid,
                            pai: tile,
                            consumed: cons3,
                            source_seat: pon_source,
                        });
                        // Defer draining `pending_kan_dora_count` into `_resolve_kan` so Chankan
                        // checks/wins do not observe an unflipped prior kan-dora (Tenhou timing).

                        let tile = act.tile.or(act.consume_tiles.first().copied()).unwrap_or(0);
                        let mut chankan_ronners = Vec::new();
                        for i in 0..np as u8 {
                            if i != pid
                                && let Some(ron) = self.kakan_chankan_ron_claim(i, tile)
                            {
                                chankan_ronners.push(i);
                                self.current_claims.entry(i).or_default().push(ron);
                            }
                        }

                        if !chankan_ronners.is_empty() {
                            self.pending_kan = Some((pid, act.clone()));
                            self.phase = Phase::WaitResponse;
                            self.active_players = chankan_ronners;
                            self.last_discard = Some((pid, tile));
                        } else {
                            self._resolve_kan(pid, act.clone());
                        }
                    }
                    ActionType::Tsumo => {
                        let p = &self.players[pid as usize];
                        let p_wind = (pid + np as u8 - self.oya) % np as u8;
                        let cond = Conditions {
                            tsumo: true,
                            riichi: p.riichi_declared,
                            double_riichi: p.double_riichi_declared,
                            ippatsu: p.ippatsu_cycle,
                            haitei: self.wall.drawable_count == 0 && !self.is_rinshan_flag,
                            rinshan: self.is_rinshan_flag,
                            tsumo_first_turn: self.is_first_turn
                                && self.players.iter().all(|pl| pl.melds.is_empty()),
                            player_wind: Wind::from(p_wind),
                            round_wind: Wind::from(self.round_wind),
                            riichi_sticks: self.riichi_sticks,
                            honba: u32::from(self.honba),
                            ..Default::default()
                        };
                        let win_tile = self.drawn_tile.unwrap_or(0);
                        let ura_indicators = if p.riichi_declared && self.rule.ura_dora_enabled {
                            self._get_ura_indicators()
                        } else {
                            vec![]
                        };
                        let res = evaluate_from_tiles_and_codes(
                            &p.hand,
                            &p.counts34,
                            &p.base5_codes,
                            &p.melds,
                            &self.rule,
                            win_tile,
                            &self.wall.dora_indicators,
                            &ura_indicators,
                            cond,
                            false,
                        );

                        if res.is_win {
                            let mut deltas = vec![0i32; np];
                            let mut total_win = 0;

                            // Check Pao
                            let mut pao_payer = None;
                            let mut pao_yakuman_val = 0;
                            let mut total_yakuman_val = 0;

                            if res.yakuman {
                                for &yid in &res.yaku {
                                    let val = match yid {
                                        47 if self.rule.is_junsei_chuurenpoutou_double => 2,
                                        48 if self.rule.is_suuankou_tanki_double => 2,
                                        49 if self.rule.is_kokushi_musou_13machi_double => 2,
                                        50 if self.rule.is_daisuushii_double => 2,
                                        _ => 1,
                                    };
                                    total_yakuman_val += val;
                                    if let Some(liable) =
                                        self.players[pid as usize].pao.get(&(yid as u8))
                                    {
                                        pao_yakuman_val += val;
                                        pao_payer = Some(*liable);
                                    }
                                }
                            }

                            if pao_yakuman_val > 0 {
                                let unit = if pid == self.oya { 48000 } else { 32000 };
                                let honba_total = self.honba as i32
                                    * (np as i32 - 1)
                                    * self.rule.honba_unit as i32;

                                if let Some(pp) = pao_payer {
                                    if self.rule.yakuman_pao_is_liability_only {
                                        // Majsoul: PAO pays PAO portion only, non-PAO split normally
                                        let pao_amt = pao_yakuman_val * unit + honba_total;
                                        let non_pao_yakuman_val =
                                            total_yakuman_val - pao_yakuman_val;

                                        deltas[pp as usize] -= pao_amt;
                                        total_win += pao_amt;

                                        if non_pao_yakuman_val > 0 {
                                            if pid == self.oya {
                                                let share = non_pao_yakuman_val * 16000;
                                                for i in 0..np as u8 {
                                                    if i != pid {
                                                        deltas[i as usize] -= share;
                                                        total_win += share;
                                                    }
                                                }
                                            } else {
                                                let oya_pay = non_pao_yakuman_val * 16000;
                                                let ko_pay = non_pao_yakuman_val * 8000;
                                                for i in 0..np as u8 {
                                                    if i != pid {
                                                        if i == self.oya {
                                                            deltas[i as usize] -= oya_pay;
                                                            total_win += oya_pay;
                                                        } else {
                                                            deltas[i as usize] -= ko_pay;
                                                            total_win += ko_pay;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        // Tenhou: PAO pays ALL yakuman (full amount)
                                        let full_amt = total_yakuman_val * unit + honba_total;
                                        deltas[pp as usize] -= full_amt;
                                        total_win += full_amt;
                                    }
                                }
                            } else {
                                // Standard Scoring
                                if pid == self.oya {
                                    for i in 0..np as u8 {
                                        if i != pid {
                                            deltas[i as usize] = -(res.tsumo_agari_ko as i32);
                                            total_win += res.tsumo_agari_ko as i32;
                                        }
                                    }
                                } else {
                                    for i in 0..np as u8 {
                                        if i != pid {
                                            if i == self.oya {
                                                deltas[i as usize] = -(res.tsumo_agari_oya as i32);
                                                total_win += res.tsumo_agari_oya as i32;
                                            } else {
                                                deltas[i as usize] = -(res.tsumo_agari_ko as i32);
                                                total_win += res.tsumo_agari_ko as i32;
                                            }
                                        }
                                    }
                                }
                            }

                            total_win += (self.riichi_sticks * 1000) as i32;
                            self.riichi_sticks = 0;

                            deltas[pid as usize] += total_win;

                            for (i, p) in self.players.iter_mut().enumerate() {
                                p.score += deltas[i];
                                p.score_delta += deltas[i];
                            }

                            let mut val = res;
                            for (&yid, &liable) in &self.players[pid as usize].pao {
                                if val.yaku.contains(&(yid as u32)) {
                                    val.pao_payer = Some(liable);
                                    break;
                                }
                            }
                            self.win_results.insert(pid, val);

                            let mut d4 = [0i32; 4];
                            for (i, &v) in deltas.iter().take(4).enumerate() {
                                d4[i] = v;
                            }
                            let ura_markers = if self.players[pid as usize].riichi_declared
                                && self.rule.ura_dora_enabled
                            {
                                self._get_ura_indicators()
                            } else {
                                Vec::new()
                            };
                            self.push_event(EngineEvent::Hora {
                                actor: pid,
                                target: pid,
                                win_tile,
                                tsumo: true,
                                deltas: d4,
                                ura_markers,
                                num_players: NP as u8,
                            });

                            self._initialize_next_round(pid == self.oya, false);
                        } else {
                            self.current_player = (self.current_player + 1) % np as u8;
                            self._deal_next();
                        }
                    }
                    ActionType::Kita => {
                        // Kita is only valid in 3P; handled by GameState3P
                    }
                    _ => {}
                }
            }
        } else if self.phase == Phase::WaitResponse {
            // Check Missed WinResult for all who could Ron but didn't
            for (&pid, legals) in &self.current_claims {
                if legals.iter().any(|a| a.action_type == ActionType::Ron) {
                    let mut roned = false;
                    if let Some(act) = actions.get(&pid)
                        && act.action_type == ActionType::Ron
                    {
                        roned = true;
                    }
                    if !roned {
                        self.players[pid as usize].missed_agari_doujun = true;
                        if self.players[pid as usize].riichi_declared {
                            self.players[pid as usize].missed_agari_riichi = true;
                        }
                    }
                }
            }

            let mut ron_claims = Vec::new();
            let mut call_claim: Option<(u8, Action)> = None;

            for &pid in &self.active_players {
                if let Some(act) = actions.get(&pid) {
                    if act.action_type == ActionType::Ron {
                        ron_claims.push(pid);
                    } else if act.action_type == ActionType::Pon
                        || act.action_type == ActionType::Daiminkan
                        || act.action_type == ActionType::Chi
                    {
                        if let Some((_old_pid, old_act)) = &call_claim {
                            let old_is_pon = old_act.action_type == ActionType::Pon
                                || old_act.action_type == ActionType::Daiminkan;
                            let new_is_pon = act.action_type == ActionType::Pon
                                || act.action_type == ActionType::Daiminkan;
                            if !old_is_pon && new_is_pon {
                                call_claim = Some((pid, act.clone()));
                            }
                        } else {
                            call_claim = Some((pid, act.clone()));
                        }
                    }
                }
            }

            // Retire this response's offers after recording missed wins and
            // selecting claims, before a call can open a new response window.
            self.current_claims.clear();

            if !ron_claims.is_empty() {
                // Sanchaho: all non-discarders ron → abortive draw
                if ron_claims.len() >= NP - 1 && self.rule.sanchaho_is_draw {
                    self._trigger_ryukyoku("sanchaho");
                    return;
                }

                let (target_pid, win_tile) = self.last_discard.unwrap_or((self.current_player, 0));

                ron_claims.sort_by_key(|&pid| (pid + np as u8 - target_pid) % np as u8);
                if !self.rule.double_ron_allowed && ron_claims.len() > 1 {
                    ron_claims.truncate(1);
                }

                let winners = ron_claims;

                let mut total_deltas = [0i32; NP];
                let mut oya_won = false;
                let mut deposit_taken = false;
                let mut honba_taken = false;

                for &w_pid in &winners {
                    let p_wind = (w_pid + np as u8 - self.oya) % np as u8;
                    let is_chankan = self.pending_kan.is_some();

                    // Only the first winner (closest to discarder) gets honba
                    let ron_honba = if !honba_taken {
                        honba_taken = true;
                        self.honba as u32
                    } else {
                        0
                    };

                    let cond = Conditions {
                        tsumo: false,
                        riichi: self.players[w_pid as usize].riichi_declared,
                        double_riichi: self.players[w_pid as usize].double_riichi_declared,
                        ippatsu: self.players[w_pid as usize].ippatsu_cycle,
                        haitei: false,
                        houtei: self.wall.drawable_count == 0 && !self.is_rinshan_flag,
                        rinshan: false,
                        chankan: is_chankan,
                        tsumo_first_turn: false,
                        player_wind: Wind::from(p_wind),
                        round_wind: Wind::from(self.round_wind),
                        riichi_sticks: self.riichi_sticks,
                        honba: ron_honba,
                        ..Default::default()
                    };

                    let wp = &self.players[w_pid as usize];
                    let ura_indicators = if wp.riichi_declared && self.rule.ura_dora_enabled {
                        self._get_ura_indicators()
                    } else {
                        vec![]
                    };
                    let res = evaluate_from_tiles_and_codes(
                        &wp.hand,
                        &wp.counts34,
                        &wp.base5_codes,
                        &wp.melds,
                        &self.rule,
                        win_tile,
                        &self.wall.dora_indicators,
                        &ura_indicators,
                        cond,
                        false,
                    );

                    if res.is_win {
                        let score = res.ron_agari as i32;

                        let mut pao_payer = target_pid;
                        let mut pao_amt = 0i32;

                        if res.yakuman {
                            let mut has_pao = false;
                            let mut total_yakuman_val = 0i32;
                            let mut pao_yakuman_val = 0i32;

                            for &yid in &res.yaku {
                                let val: i32 = match yid {
                                    47 if self.rule.is_junsei_chuurenpoutou_double => 2,
                                    48 if self.rule.is_suuankou_tanki_double => 2,
                                    49 if self.rule.is_kokushi_musou_13machi_double => 2,
                                    50 if self.rule.is_daisuushii_double => 2,
                                    _ => 1,
                                };
                                total_yakuman_val += val;
                                if let Some(liable) =
                                    self.players[w_pid as usize].pao.get(&(yid as u8))
                                {
                                    has_pao = true;
                                    pao_payer = *liable;
                                    pao_yakuman_val += val;
                                }
                            }

                            if has_pao {
                                let is_oya = w_pid == self.oya;
                                let unit: i32 = if is_oya { 48000 } else { 32000 };
                                let honba_ron = ron_honba as i32
                                    * (np as i32 - 1)
                                    * self.rule.honba_unit as i32;

                                // Ron with PAO: split between PAO player and deal-in player.
                                // yakuman_pao_is_liability_only controls the split base:
                                //   true  (MjSoul): only PAO-triggering yakuman portion split 50/50
                                //   false (Tenhou): total yakuman split 50/50
                                let split_base = if self.rule.yakuman_pao_is_liability_only {
                                    pao_yakuman_val * unit
                                } else {
                                    total_yakuman_val * unit
                                };
                                pao_amt = split_base / 2 + honba_ron;
                            }
                        }

                        let mut this_deltas = vec![0i32; np];
                        this_deltas[w_pid as usize] += score;
                        this_deltas[pao_payer as usize] -= pao_amt;
                        this_deltas[target_pid as usize] -= score - pao_amt;

                        total_deltas[w_pid as usize] += score;
                        total_deltas[pao_payer as usize] -= pao_amt;
                        total_deltas[target_pid as usize] -= score - pao_amt;

                        if !deposit_taken {
                            let stick_pts = (self.riichi_sticks * 1000) as i32;
                            total_deltas[w_pid as usize] += stick_pts;
                            this_deltas[w_pid as usize] += stick_pts;
                            self.riichi_sticks = 0;
                            deposit_taken = true;
                        }

                        let mut val = res;
                        for (&yid, &liable) in &self.players[w_pid as usize].pao {
                            if val.yaku.contains(&(yid as u32)) {
                                val.pao_payer = Some(liable);
                                break;
                            }
                        }
                        self.win_results.insert(w_pid, val);

                        if w_pid == self.oya {
                            oya_won = true;
                        }

                        let mut d4 = [0i32; 4];
                        for (i, &v) in this_deltas.iter().take(4).enumerate() {
                            d4[i] = v;
                        }
                        let ura_markers = if self.players[w_pid as usize].riichi_declared
                            && self.rule.ura_dora_enabled
                        {
                            self._get_ura_indicators()
                        } else {
                            Vec::new()
                        };
                        self.push_event(EngineEvent::Hora {
                            actor: w_pid,
                            target: target_pid,
                            win_tile,
                            tsumo: false,
                            deltas: d4,
                            ura_markers,
                            num_players: NP as u8,
                        });
                    }
                }

                for (i, p) in self.players.iter_mut().enumerate() {
                    p.score += total_deltas[i];
                    p.score_delta += total_deltas[i];
                }

                self._initialize_next_round(oya_won, false);
            } else if let Some((claimer, action)) = call_claim {
                self._accept_riichi();
                // Reveal deferred Daiminkan/Kakan kan-dora only after Ron response closes without Ron
                // (Tenhou MJAI timing: `dahai -> (reach_accepted) -> dora -> chi/pon/daiminkan`).
                self._drain_pending_kan_dora();
                self.is_rinshan_flag = false;
                self.is_first_turn = false;

                if let Some((discarder_pid, _)) = self.last_discard {
                    self.players[discarder_pid as usize].nagashi_eligible = false;
                }

                for p in 0..np {
                    self.players[p].ippatsu_cycle = false;
                }

                if action.action_type == ActionType::Daiminkan {
                    self.current_player = claimer;
                    self.active_players = vec![claimer];
                    self.players[claimer as usize].forbidden_discards.clear();
                    self._resolve_kan(claimer, action.clone());
                    return;
                }

                let Some((discarder, tile)) = self.last_discard else {
                    debug_assert!(false, "last_discard must be set before claim resolution");
                    return;
                };
                for &t in &action.consume_tiles {
                    self.players[claimer as usize].remove_hand_tile(t);
                }
                let mut tiles = action.consume_tiles.clone();
                tiles.push(tile);
                tiles.sort();
                let meld_type = match action.action_type {
                    ActionType::Pon => MeldType::Pon,
                    ActionType::Chi => MeldType::Chi,
                    _ => MeldType::Chi,
                };
                self.players[claimer as usize].melds.push(Meld {
                    meld_type,
                    tiles: tiles.clone(),
                    opened: true,
                    from_who: discarder as i8,
                    called_tile: Some(tile),
                });

                let mut cons2 = [0u8; 2];
                for (ci, &ct) in action.consume_tiles.iter().take(2).enumerate() {
                    cons2[ci] = ct;
                }
                match action.action_type {
                    ActionType::Pon => self.push_event(EngineEvent::Pon {
                        actor: claimer,
                        target: discarder,
                        pai: tile,
                        consumed: cons2,
                    }),
                    ActionType::Chi => self.push_event(EngineEvent::Chi {
                        actor: claimer,
                        target: discarder,
                        pai: tile,
                        consumed: cons2,
                    }),
                    _ => {}
                }

                // PAO implementation
                if meld_type == MeldType::Pon
                    || meld_type == MeldType::Daiminkan
                    || meld_type == MeldType::Kakan
                {
                    let tile_val = tile / 4;
                    if (31..=33).contains(&tile_val) {
                        let dragon_melds = self.players[claimer as usize]
                            .melds
                            .iter()
                            .filter(|m| {
                                let t = m.tiles[0] / 4;
                                (31..=33).contains(&t) && (m.meld_type != MeldType::Chi)
                            })
                            .count();
                        if dragon_melds == 3 {
                            self.players[claimer as usize].pao.insert(37, discarder);
                        }
                    } else if (27..=30).contains(&tile_val) {
                        let wind_melds = self.players[claimer as usize]
                            .melds
                            .iter()
                            .filter(|m| {
                                let t = m.tiles[0] / 4;
                                (27..=30).contains(&t) && (m.meld_type != MeldType::Chi)
                            })
                            .count();
                        if wind_melds == 4 {
                            self.players[claimer as usize].pao.insert(50, discarder);
                        }
                    }
                }

                self.current_player = claimer;
                self.phase = Phase::WaitAct;
                self.active_players = vec![claimer];
                self.players[claimer as usize].forbidden_discards.clear();

                if self.rule.kuikae_forbidden {
                    if action.action_type == ActionType::Pon {
                        self.players[claimer as usize].forbidden_discards.push(tile);
                    } else if action.action_type == ActionType::Chi {
                        self.players[claimer as usize].forbidden_discards.push(tile);
                        let t34 = tile / 4;
                        let mut consumed_34: Vec<u8> =
                            action.consume_tiles.iter().map(|&x| x / 4).collect();
                        consumed_34.sort();
                        if consumed_34[0] == t34 + 1 && consumed_34[1] == t34 + 2 {
                            if t34 % 9 <= 5 {
                                self.players[claimer as usize]
                                    .forbidden_discards
                                    .push((t34 + 3) * 4);
                            }
                        } else if t34 >= 2
                            && consumed_34[1] == t34 - 1
                            && consumed_34[0] == t34 - 2
                            && t34 % 9 >= 3
                        {
                            self.players[claimer as usize]
                                .forbidden_discards
                                .push((t34 - 3) * 4);
                        }
                    }
                }

                if action.action_type == ActionType::Daiminkan {
                    self._resolve_kan(claimer, action.clone());
                } else {
                    self.needs_tsumo = false;
                    self.drawn_tile = None;
                }
            } else {
                // All Pass
                self.active_players.clear();

                if let Some((pk_pid, pk_act)) = self.pending_kan.take() {
                    self._resolve_kan(pk_pid, pk_act);
                } else {
                    self._accept_riichi();
                    if self.check_abortive_draw() {
                        return;
                    }
                    if self.wall.drawable_count > 0 {
                        self._drain_pending_kan_dora();
                    }
                    self.turn_count += 1;
                    self.current_player = (self.current_player + 1) % np as u8;
                    self._deal_next();
                    if self.turn_count >= np as u32 {
                        self.is_first_turn = false;
                    }
                }
            }
        }
    }

    fn is_forced_tedashi(&self, pid: u8) -> bool {
        self.rule.dealer_first_discard_is_tedashi
            && pid == self.oya
            && self.is_first_turn
            && self.players[pid as usize].discards.is_empty()
    }

    fn _resolve_discard(&mut self, pid: u8, tile: u8, tsumogiri: bool) {
        let tsumogiri = tsumogiri && !self.is_forced_tedashi(pid);
        // After a discard the rinshan context is over. Clearing here ensures
        // that houtei (last-discard win) is correctly detected even when the
        // discard comes after a kan draw.
        self.is_rinshan_flag = false;

        // Clear ippatsu for the discarding player. When a riichi player discards
        // without tsumo winning, their ippatsu window is over. Note: the riichi
        // declaration discard won't wrongly clear it because _accept_riichi() runs
        // AFTER this and sets ippatsu_cycle = true.
        self.players[pid as usize].ippatsu_cycle = false;
        let riichi_stage = self.players[pid as usize].riichi_stage;
        self.players[pid as usize].push_discard(tile, !tsumogiri, riichi_stage);
        self.last_discard = Some((pid, tile));
        self.drawn_tile = None;

        // Track last tedashi (hand discard, not tsumogiri)
        if !tsumogiri {
            self.last_tedashis[pid as usize] = Some(tile);
        }

        self.needs_tsumo = true;

        if self.players[pid as usize].riichi_stage {
            self.riichi_sutehais[pid as usize] = Some(tile);
            self.players[pid as usize].riichi_declared = true;
            if self.is_first_turn {
                self.players[pid as usize].double_riichi_declared = true;
            }
            self.players[pid as usize].riichi_declaration_index =
                Some(self.players[pid as usize].discards.len() - 1);
            self.players[pid as usize].riichi_stage = false;
            self.riichi_pending_acceptance = Some(pid);
        }

        // Defer draining `pending_kan_dora_count` until WaitResponse resolves without Ron
        // (matching Tenhou rules: Rinshan-discard Ron does not flip the deferred kan-dora).
        self.push_event(EngineEvent::Dahai {
            actor: pid,
            pai: tile,
            tsumogiri,
            riichi: riichi_stage,
        });

        self.players[pid as usize].missed_agari_doujun = false;
        self.players[pid as usize].nagashi_eligible &= arena_lut::types::is_terminal_tile(tile);

        self.current_claims.clear();
        self.active_players.clear();
        let mut has_claims = false;
        let mut claim_active = Vec::new();

        // Loop players for claim actions
        let np = NP;
        for i in 0..np as u8 {
            if i == pid {
                continue;
            }
            let (legals, missed_agari) = self._get_claim_actions_for_player(i, pid, tile);
            if missed_agari {
                self.players[i as usize].missed_agari_doujun = true;
            }
            if !legals.is_empty() {
                has_claims = true;
                claim_active.push(i);
                self.current_claims.insert(i, legals);
            }
        }

        if has_claims {
            self.phase = Phase::WaitResponse;
            self.active_players = claim_active;
        } else {
            if let Some(_rp) = self.riichi_pending_acceptance {
                self._accept_riichi();
            }
            if !self.check_abortive_draw() {
                if self.wall.drawable_count > 0 {
                    self._drain_pending_kan_dora();
                }
                self.turn_count += 1;
                self.current_player = (pid + 1) % np as u8;
                self._deal_next();
                if self.turn_count >= np as u32 {
                    self.is_first_turn = false;
                }
            }
        }
    }

    fn ankan_chankan_ron_claim(&self, i: u8, tile: u8) -> Option<Action> {
        if !self.rule.allows_ron_on_ankan_for_kokushi_musou {
            return None;
        }
        let p = &self.players[i as usize];
        if p.missed_agari_riichi || p.missed_agari_doujun {
            return None;
        }
        let tile_class = tile / 4;
        let wmask = luts().wait_mask_34(&p.counts34, &p.base5_codes, p.melds.len(), &p.counts34);
        if (wmask & (1u64 << tile_class)) == 0 || (wmask & p.discard_mask34) != 0 {
            return None;
        }
        let p_wind = (i + NP as u8 - self.oya) % NP as u8;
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
            Some(Action::new(ActionType::Ron, Some(tile), vec![], Some(i)))
        } else {
            None
        }
    }

    fn kakan_chankan_ron_claim(&self, i: u8, tile: u8) -> Option<Action> {
        let p = &self.players[i as usize];
        if p.missed_agari_riichi || p.missed_agari_doujun {
            return None;
        }
        let tile_class = tile / 4;
        let wmask = luts().wait_mask_34(&p.counts34, &p.base5_codes, p.melds.len(), &p.counts34);
        if (wmask & (1u64 << tile_class)) == 0 || (wmask & p.discard_mask34) != 0 {
            return None;
        }
        let p_wind = (i + NP as u8 - self.oya) % NP as u8;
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
            Some(Action::new(ActionType::Ron, Some(tile), vec![], Some(i)))
        } else {
            None
        }
    }

    /// Recompute `current_claims` and `active_players` for every seat other than `viewer_seat`
    /// (and the acting discarder/kan declarer) during `Phase::WaitResponse`, preserving
    /// `viewer_seat`'s claims without mutating furiten flags or emitting events.
    /// Matches live play by storing only non-Pass claim actions in `current_claims`; `Pass` is
    /// appended dynamically by `_get_legal_actions_internal`.
    pub fn recompute_opponent_claims(&mut self, viewer_seat: u8) {
        if self.phase != Phase::WaitResponse {
            return;
        }
        let viewer_claims = self.current_claims.remove(&viewer_seat);
        self.current_claims.clear();
        if let Some(claims) = viewer_claims
            && !claims.is_empty()
        {
            self.current_claims.insert(viewer_seat, claims);
        }

        if let Some((actor, action_type, tile)) = self.pending_kan.as_ref().map(|(actor, act)| {
            let tile = self
                .last_discard
                .filter(|&(ld_pid, _)| ld_pid == *actor)
                .map(|(_, t)| t)
                .or(act.tile)
                .or_else(|| act.consume_tiles.first().copied())
                .unwrap_or(0);
            (*actor, act.action_type, tile)
        }) {
            for i in 0..NP as u8 {
                if i == viewer_seat || i == actor {
                    continue;
                }
                let claim = match action_type {
                    ActionType::Ankan => self.ankan_chankan_ron_claim(i, tile),
                    ActionType::Kakan => self.kakan_chankan_ron_claim(i, tile),
                    _ => None,
                };
                if let Some(ron) = claim {
                    self.current_claims.insert(i, vec![ron]);
                }
            }
        } else if let Some((discarder, tile)) = self.last_discard {
            for i in 0..NP as u8 {
                if i == viewer_seat || i == discarder {
                    continue;
                }
                let (legals, _missed_agari) =
                    self._get_claim_actions_for_player(i, discarder, tile);
                if !legals.is_empty() {
                    self.current_claims.insert(i, legals);
                }
            }
        }

        self.active_players.clear();
        for i in 0..NP as u8 {
            if self.current_claims.get(&i).is_some_and(|v| !v.is_empty()) {
                self.active_players.push(i);
            }
        }
    }

    pub fn _resolve_kan(&mut self, pid: u8, action: Action) {
        let p_idx = pid as usize;
        if action.action_type == ActionType::Kakan {
            // Hand and melds were already updated in step() to keep observations in sync
        } else {
            // Ankan / Daiminkan
            let claim_discard = if action.action_type == ActionType::Ankan {
                None
            } else {
                let Some(discard) = self.last_discard else {
                    debug_assert!(false, "last_discard must be set for Daiminkan");
                    return;
                };
                Some(discard)
            };
            for &t in &action.consume_tiles {
                self.players[p_idx].remove_hand_tile(t);
            }
            let (m_type, tiles, from_who, ct) = match claim_discard {
                None => (MeldType::Ankan, action.consume_tiles.clone(), -1i8, None),
                Some((discarder, tile)) => {
                    let mut t_vec = action.consume_tiles.clone();
                    t_vec.push(tile);
                    t_vec.sort();
                    (MeldType::Daiminkan, t_vec, discarder as i8, Some(tile))
                }
            };
            self.players[p_idx].melds.push(Meld {
                meld_type: m_type,
                tiles,
                opened: m_type == MeldType::Daiminkan,
                from_who,
                called_tile: ct,
            });

            // PAO check for Daiminkan
            if action.action_type == ActionType::Daiminkan
                && let Some((discarder, tile)) = claim_discard
            {
                let tile_val = tile / 4;
                if (31..=33).contains(&tile_val) {
                    let dragon_melds = self.players[p_idx]
                        .melds
                        .iter()
                        .filter(|m| {
                            let t = m.tiles[0] / 4;
                            (31..=33).contains(&t) && (m.meld_type != MeldType::Chi)
                        })
                        .count();
                    if dragon_melds == 3 {
                        self.players[p_idx].pao.insert(37, discarder);
                    }
                } else if (27..=30).contains(&tile_val) {
                    let wind_melds = self.players[p_idx]
                        .melds
                        .iter()
                        .filter(|m| {
                            let t = m.tiles[0] / 4;
                            (27..=30).contains(&t) && (m.meld_type != MeldType::Chi)
                        })
                        .count();
                    if wind_melds == 4 {
                        self.players[p_idx].pao.insert(50, discarder);
                    }
                }
            }
        }

        self.is_first_turn = false;
        for p in &mut self.players {
            p.ippatsu_cycle = false;
        }

        if self.wall.drawable_count > 0 {
            let t = self.wall.tiles.remove(0);
            self.wall.drawable_count -= 1;
            self.players[p_idx].add_hand_tile(t);
            self.drawn_tile = Some(t);
            self.wall.rinshan_draw_count += 1;
            self.is_rinshan_flag = true;

            match action.action_type {
                ActionType::Ankan => {
                    let tile = action.tile.unwrap_or_else(|| action.consume_tiles[0]);
                    let mut c4 = [0u8; 4];
                    for (ci, &ct) in action.consume_tiles.iter().take(4).enumerate() {
                        c4[ci] = ct;
                    }
                    self.push_event(EngineEvent::Ankan {
                        actor: pid,
                        pai: tile,
                        consumed: c4,
                    });
                }
                ActionType::Daiminkan => {
                    if let Some((target, tile)) = self.last_discard {
                        let mut c3 = [0u8; 3];
                        for (ci, &ct) in action.consume_tiles.iter().take(3).enumerate() {
                            c3[ci] = ct;
                        }
                        self.push_event(EngineEvent::Daiminkan {
                            actor: pid,
                            target,
                            pai: tile,
                            consumed: c3,
                        });
                    }
                }
                _ => {}
            }

            self._drain_pending_kan_dora();

            if action.action_type == ActionType::Ankan {
                self._reveal_kan_dora();
            } else {
                self.wall.pending_kan_dora_count += 1;
            }

            self.push_event(EngineEvent::Tsumo {
                actor: pid,
                pai: t,
                rinshan: true,
            });
            self.phase = Phase::WaitAct;
            self.active_players = vec![pid];
        }
    }

    fn _accept_riichi(&mut self) {
        if let Some(p) = self.riichi_pending_acceptance {
            self.players[p as usize].score -= 1000;
            self.players[p as usize].score_delta -= 1000;
            self.riichi_sticks += 1;
            self.players[p as usize].riichi_declared = true;
            self.players[p as usize].ippatsu_cycle = true;
            self.push_event(EngineEvent::ReachAccepted { actor: p });
            self.riichi_pending_acceptance = None;
        }
    }

    pub fn _deal_next(&mut self) {
        self.is_rinshan_flag = false;
        if self.wall.drawable_count == 0 {
            self._trigger_ryukyoku("exhaustive_draw");
            return;
        }
        if let Some(t) = self.wall.tiles.pop() {
            self.wall.drawable_count -= 1;
            let pid = self.current_player;
            self.players[pid as usize].add_hand_tile(t);
            self.drawn_tile = Some(t);
            self.needs_tsumo = false;
            self.phase = Phase::WaitAct;
            self.active_players = vec![pid];

            self.push_event(EngineEvent::Tsumo {
                actor: pid,
                pai: t,
                rinshan: false,
            });
            self.players[pid as usize].forbidden_discards.clear();
        }
    }

    pub fn _initialize_next_round(&mut self, is_renchan: bool, is_draw: bool) {
        self._advance_round(is_renchan, is_draw, false);
    }

    fn _advance_round(&mut self, is_renchan: bool, is_draw: bool, is_abortive_draw: bool) {
        if self.is_done {
            return;
        }

        let np: u8 = NP as u8;
        let min_win = self.rule.effective_min_win_score(np);

        // Tobi (bankruptcy) check: game ends if any player has negative score
        if self.rule.tobi_ends_game && self.players.iter().any(|p| p.score < 0) {
            self._process_end_game();
            return;
        }

        let dealer_score = self.players[self.oya as usize].score;
        let dealer_is_top = self.players.iter().enumerate().all(|(seat, player)| {
            seat == self.oya as usize
                || dealer_score > player.score
                || (dealer_score == player.score && self.oya as usize <= seat)
        });
        let is_all_last_or_later = match self.game_mode {
            1 | 4 => self.round_wind > 0 || self.oya == np - 1,
            2 | 5 => self.round_wind > 1 || (self.round_wind == 1 && self.oya == np - 1),
            _ => false,
        };
        // Abortive draws repeat without applying agari-yame or tenpai-yame.
        if self.rule.agari_yame
            && !is_abortive_draw
            && is_renchan
            && is_all_last_or_later
            && dealer_is_top
            && dealer_score >= min_win
        {
            self._process_end_game();
            return;
        }

        let mut next_honba = self.honba;
        let mut next_oya = self.oya;
        let mut next_round_wind = self.round_wind;

        if is_renchan {
            next_honba = next_honba.saturating_add(1);
        } else if is_draw {
            next_honba = next_honba.saturating_add(1);
            next_oya = (next_oya + 1) % np;
            if next_oya == 0 {
                next_round_wind += 1;
            }
        } else {
            next_honba = 0;
            next_oya = (next_oya + 1) % np;
            if next_oya == 0 {
                next_round_wind += 1;
            }
        }

        match self.game_mode {
            1 | 4 => {
                let max_score = self.players.iter().map(|p| p.score).max().unwrap_or(0);
                if !is_abortive_draw
                    && !is_renchan
                    && next_round_wind >= 1
                    && (!self.rule.sudden_death || max_score >= min_win || next_round_wind > 1)
                {
                    self._process_end_game();
                    return;
                }
            }
            2 | 5 => {
                let max_score = self.players.iter().map(|p| p.score).max().unwrap_or(0);
                if !is_abortive_draw
                    && !is_renchan
                    && next_round_wind >= 2
                    && (!self.rule.sudden_death || max_score >= min_win || next_round_wind > 2)
                {
                    self._process_end_game();
                    return;
                }
            }
            0 | 3 => {
                self._process_end_game();
                return;
            }
            _ => {
                if next_round_wind >= 1 {
                    self._process_end_game();
                    return;
                }
            }
        }

        self.push_event(EngineEvent::EndKyoku);

        let next_scores: Vec<i32> = self.players.iter().map(|p| p.score).collect();
        let next_sticks = self.riichi_sticks;
        self._initialize_round(
            next_oya,
            next_round_wind,
            next_honba,
            next_sticks,
            None,
            Some(next_scores),
        );
    }

    /// Initialize (or re-initialize) a single round.
    ///
    /// Used both at the start of a new game and when advancing to the next
    /// round within a game.  When `scores` is `None`, player scores are
    /// carried over from the previous round (normal round progression).
    pub fn _initialize_round(
        &mut self,
        oya: u8,
        round_wind: u8,
        honba: u8,
        kyotaku: u32,
        wall: Option<Vec<u8>>,
        scores: Option<Vec<i32>>,
    ) {
        let np = NP;
        self.oya = oya;
        self.kyoku_idx = oya;
        self.current_player = oya;
        self.honba = honba;
        self.riichi_sticks = kyotaku;
        self.round_wind = round_wind;

        for p in &mut self.players {
            p.reset_round();
        }
        self.is_done = false;
        self.current_claims = HashMap::new();
        self.pending_kan = None;
        self.is_rinshan_flag = false;
        self.wall.rinshan_draw_count = 0;
        self.wall.pending_kan_dora_count = 0;
        self.is_first_turn = true;
        self.riichi_pending_acceptance = None;
        self.turn_count = 0;
        self.needs_tsumo = true;
        self.needs_initialize_next_round = false;
        self.pending_oya_won = false;
        self.pending_is_draw = false;
        self.last_discard = None;
        self.last_error = None;
        self.win_results.clear();
        self.last_win_results.clear();
        self.round_end_scores = None;
        self.riichi_sutehais = [None; NP];
        self.last_tedashis = [None; NP];

        if let Some(s) = scores {
            for (i, &sc) in s.iter().enumerate() {
                if i < self.players.len() {
                    self.players[i].score = sc;
                }
            }
        }

        if let Some(w) = wall {
            self.wall.load_wall(w);
        } else {
            self.wall.shuffle();
        }

        // Deal logic
        for _ in 0..3 {
            for idx in 0..np {
                let p = (idx + oya as usize) % np;
                for _ in 0..4 {
                    if let Some(t) = self.wall.tiles.pop() {
                        self.players[p].hand.push(t);
                    }
                }
            }
        }
        for idx in 0..np {
            let p = (idx + oya as usize) % np;
            if let Some(t) = self.wall.tiles.pop() {
                self.players[p].hand.push(t);
            }
        }
        for p in &mut self.players {
            p.hand.sort();
            p.sync_cache();
        }

        // 14 = dead wall tiles (2 rinshan stacks + 5 dora stacks)
        self.wall.drawable_count = (self.wall.tiles.len() as u8) - 14;

        for i in 0..NP {
            self.kyoku_start_event_counts[i] = self.events.len();
        }

        let scores_arr: [i32; 4] = std::array::from_fn(|i| self.players[i].score);
        let tehais_arr: [Vec<u8>; 4] = std::array::from_fn(|i| self.players[i].hand.clone());
        self.push_event(EngineEvent::StartKyoku {
            bakaze: round_wind % 4,
            kyoku: oya + 1,
            honba,
            kyotaku,
            oya,
            dora_marker: self.wall.dora_indicators[0],
            scores: scores_arr,
            tehais: tehais_arr,
            num_players: NP as u8,
        });

        self.current_player = self.oya;
        self.phase = Phase::WaitAct;
        self.active_players = vec![self.oya];

        // Draw 14th tile for Oya
        if let Some(t) = self.wall.tiles.pop() {
            self.wall.drawable_count -= 1;
            self.players[self.oya as usize].add_hand_tile(t);
            self.drawn_tile = Some(t);
            self.needs_tsumo = false;

            self.push_event(EngineEvent::Tsumo {
                actor: self.oya,
                pai: t,
                rinshan: false,
            });
        } else {
            self.needs_tsumo = true;
            self.drawn_tile = None;
        }
    }

    pub fn _trigger_ryukyoku(&mut self, reason: &str) {
        if reason == "sanchaho" {
            self.riichi_pending_acceptance = None;
        } else {
            self._accept_riichi();
        }

        let np = NP;
        let mut tenpai = vec![false; np];
        let mut final_reason = reason.to_string();
        let mut nagashi_winners = Vec::new();
        let mut ryukyoku_deltas = vec![0i32; np];

        if reason == "exhaustive_draw" {
            let lut = luts();
            for (i, p) in self.players.iter().enumerate() {
                if lut.is_tenpai(&p.counts34, &p.base5_codes, p.melds.len(), false) {
                    tenpai[i] = true;
                }
            }
            if self.rule.nagashi_mangan {
                for (i, p) in self.players.iter().enumerate() {
                    if p.nagashi_eligible {
                        nagashi_winners.push(i as u8);
                    }
                }
            }

            if !nagashi_winners.is_empty() {
                final_reason = "nagashimangan".to_string();
                for &w in &nagashi_winners {
                    let is_oya = w == self.oya;
                    let score_res =
                        arena_lut::score::calculate_score(5, 30, is_oya, true, 0, np as u8);
                    if is_oya {
                        for i in 0..np {
                            if i as u8 != w {
                                let pay = score_res.pay_tsumo_ko as i32;
                                self.players[i].score -= pay;
                                self.players[i].score_delta -= pay;
                                ryukyoku_deltas[i] -= pay;
                                self.players[w as usize].score += pay;
                                self.players[w as usize].score_delta += pay;
                                ryukyoku_deltas[w as usize] += pay;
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
                                self.players[i].score_delta -= pay;
                                ryukyoku_deltas[i] -= pay;
                                self.players[w as usize].score += pay;
                                self.players[w as usize].score_delta += pay;
                                ryukyoku_deltas[w as usize] += pay;
                            }
                        }
                    }
                }
            } else {
                let tenpai_pool = self.rule.effective_tenpai_pool(np as u8);
                let num_tp = tenpai.iter().filter(|&&t| t).count();
                if num_tp > 0 && num_tp < np {
                    let pk = tenpai_pool / num_tp as i32;
                    let pn = tenpai_pool / (np - num_tp) as i32;
                    for (i, tp) in tenpai.iter().enumerate() {
                        let delta = if *tp { pk } else { -pn };
                        self.players[i].score += delta;
                        self.players[i].score_delta += delta;
                        ryukyoku_deltas[i] = delta;
                    }
                }
            }
        } else if let Some(stripped) = reason.strip_prefix("Error: Illegal Action by Player ")
            && let Ok(pid) = stripped.parse::<usize>()
            && pid < np
        {
            let is_offender_oya = (pid as u8) == self.oya;
            if is_offender_oya {
                let penalty = 4000 * (np as i32 - 1);
                let each_get = penalty / (np as i32 - 1);
                for (i, (p, rd)) in self
                    .players
                    .iter_mut()
                    .zip(ryukyoku_deltas.iter_mut())
                    .enumerate()
                {
                    let delta = if i == pid { -penalty } else { each_get };
                    p.score += delta;
                    p.score_delta += delta;
                    *rd = delta;
                }
            } else {
                let total_penalty = 4000 + 2000 * (np as i32 - 2);
                for (i, (p, rd)) in self
                    .players
                    .iter_mut()
                    .zip(ryukyoku_deltas.iter_mut())
                    .enumerate()
                {
                    let delta = if i == pid {
                        -total_penalty
                    } else if (i as u8) == self.oya {
                        4000
                    } else {
                        2000
                    };
                    p.score += delta;
                    p.score_delta += delta;
                    *rd = delta;
                }
            }
        }

        // Nagashi mangan replaces the payments, but renchan still depends on
        // dealer tenpai as in any other exhaustive draw.
        let is_renchan = if reason == "exhaustive_draw" {
            tenpai[self.oya as usize]
        } else {
            true
        };

        let mut d4 = [0i32; 4];
        for (i, &v) in ryukyoku_deltas.iter().take(4).enumerate() {
            d4[i] = v;
        }
        let draw_reason = match final_reason.as_str() {
            "nagashimangan" => DrawReason::NagashiMangan,
            "kyushu_kyuhai" => DrawReason::KyuushuKyuuhai,
            "sufuurenta" => DrawReason::Sufuurenta,
            "suukansansen" => DrawReason::Suukansansen,
            "suucha_riichi" => DrawReason::SuuchaRiichi,
            "sanchaho" => DrawReason::Sanchaho,
            _ => DrawReason::Exhaustive,
        };
        self.push_event(EngineEvent::Ryukyoku {
            reason: final_reason,
            draw_reason,
            deltas: d4,
            num_players: NP as u8,
        });

        self._advance_round(is_renchan, true, reason != "exhaustive_draw");
    }

    fn check_abortive_draw(&mut self) -> bool {
        if let Some(reason) = self.abortive_draw_reason() {
            self._trigger_ryukyoku(reason);
            true
        } else {
            false
        }
    }

    fn kan_counts(&self) -> [usize; NP] {
        self.players.each_ref().map(|p| {
            p.melds
                .iter()
                .filter(|m| {
                    matches!(
                        m.meld_type,
                        MeldType::Daiminkan | MeldType::Ankan | MeldType::Kakan
                    )
                })
                .count()
        })
    }

    fn abortive_draw_reason(&self) -> Option<&'static str> {
        // 1. Sufuurenta (Four Winds)
        if self.rule.sufuurenta {
            let turns_ok = self.players.iter().all(|p| p.discards.len() == 1);
            let melds_empty = self.players.iter().all(|p| p.melds.is_empty());

            if turns_ok
                && melds_empty
                && let Some(first_tile) = self.players[0].discards.first()
            {
                let first = first_tile / 4;
                if (27..=30).contains(&first)
                    && self
                        .players
                        .iter()
                        .all(|p| p.discards.first().map(|&t| t / 4) == Some(first))
                {
                    return Some("sufuurenta");
                }
            }
        }

        // 2. Suukansansen (4 Kans)
        if self.rule.suukansansen {
            let kan_counts = self.kan_counts();
            if kan_counts.iter().sum::<usize>() >= 4
                && kan_counts.iter().filter(|&&count| count > 0).count() > 1
            {
                return Some("suukansansen");
            }
        }

        // 3. Suucha Riichi (Four Riichis)
        if self.rule.suucha_riichi && self.players.iter().all(|p| p.riichi_declared) {
            return Some("suucha_riichi");
        }

        None
    }

    fn _drain_pending_kan_dora(&mut self) {
        while self.wall.pending_kan_dora_count > 0 {
            self.wall.pending_kan_dora_count -= 1;
            self._reveal_kan_dora();
        }
    }

    pub fn _reveal_kan_dora(&mut self) {
        if !self.rule.kan_dora_enabled {
            return;
        }
        let count = self.wall.dora_indicators.len();
        if count < 5 {
            // Base indices for Omote Dora are 4, 6, 8, 10, 12 in the wall
            // Since we use remove(0) for Rinshan draws, the indices shift down.
            let base_idx = (4 + 2 * count).saturating_sub(self.wall.rinshan_draw_count as usize);
            if base_idx < self.wall.tiles.len() {
                let dora_tid = self.wall.tiles[base_idx];
                self.wall.dora_indicators.push(dora_tid);
                self.push_event(EngineEvent::Dora {
                    dora_marker: dora_tid,
                });
            }
        }
    }

    pub fn _get_ura_indicators(&self) -> Vec<u8> {
        let mut indicators = Vec::new();
        for i in 0..self.wall.dora_indicators.len() {
            let idx = (5 + 2 * i).saturating_sub(self.wall.rinshan_draw_count as usize);
            if idx < self.wall.tiles.len() {
                indicators.push(self.wall.tiles[idx]);
            }
        }
        indicators
    }

    pub fn _get_ura_markers(&self) -> Vec<String> {
        self._get_ura_indicators()
            .into_iter()
            .map(|tid| self.fmt_tile(tid))
            .collect()
    }

    pub(crate) fn _process_end_game(&mut self) {
        let mut pot_deltas = [0i32; 4];
        if !matches!(self.game_mode, 0 | 3) && self.riichi_sticks > 0 {
            let cur_scores: Vec<i32> = self.players.iter().map(|p| p.score).collect();
            pot_deltas = self
                .rule
                .distribute_end_game_deposit(&cur_scores, self.riichi_sticks);
            for (seat, p) in self.players.iter_mut().enumerate() {
                let d = pot_deltas[seat];
                if d != 0 {
                    p.score += d;
                    p.score_delta += d;
                }
            }
            self.riichi_sticks = 0;
        }
        let mut final_scores = [0i32; 4];
        for (seat, p) in self.players.iter().enumerate().take(4) {
            final_scores[seat] = p.score;
        }
        self.is_done = true;
        self.push_event(EngineEvent::EndKyoku);
        self.push_event(EngineEvent::EndGame {
            deltas: pot_deltas,
            scores: final_scores,
            num_players: self.players.len() as u8,
        });
    }

    pub fn apply_mjai_event(&mut self, event: MjaiEvent) {
        <Self as GameStateEventHandler>::apply_mjai_event(self, event)
    }

    pub fn apply_log_action(&mut self, action: &LogAction) {
        <Self as GameStateEventHandler>::apply_log_action(self, action)
    }
}

impl GameState {
    #[inline]
    pub(crate) fn fmt_tile(&self, tid: u8) -> String {
        arena_lut::parser::tid_to_mjai_with_rule(tid, &self.rule)
    }

    #[inline]
    pub fn push_event(&mut self, event: EngineEvent) {
        if self.skip_mjai_logging {
            return;
        }
        if let Some(w) = event.to_event_word32(&self.rule, NP as u8) {
            self.event_words.push(w);
        }
        self.events.push(event);
    }
}
