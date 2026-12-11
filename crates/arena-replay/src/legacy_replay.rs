//! Pure-Rust (zero-PyO3) legacy replay loaders (`MjaiReplay`, `MjSoulReplay`),
//! `LogKyoku`, step iterators (`KyokuStepIter4P`, `KyokuStepIter3P`), and
//! `WinResultContextIterator` built directly on `arena-lut`, `arena-engine`, and `arena-obs`.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::sync::Arc;

use arena_engine::replay_types::{HuleData, LogAction, MjaiEvent};
use arena_engine::state_3p::{GameState3P, legal_actions::GameState3PLegalActions};
use arena_engine::state_4p::{GameState, legal_actions::GameStateLegalActions};
use arena_lut::action::{Action as EnvAction, Action3P, ActionType, Phase};
use arena_lut::evaluator::{HandEvaluator, HandEvaluator3P};
use arena_lut::parser::mjai_to_tid;
use arena_lut::rule::GameRule;
use arena_lut::types::{Conditions, Meld, MeldType, WinResult, Wind};
use arena_obs::{
    Observation, Observation3P, build_observation_3p, build_observation_4p,
    get_observation_for_replay_3p, get_observation_for_replay_4p,
};
use flate2::read::MultiGzDecoder;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum decompressed replay payload size accepted by legacy file loaders (128 MiB).
const MAX_LEGACY_REPLAY_BYTES: u64 = 128 * 1024 * 1024;

// ---------------------------------------------------------------------------
// TileConverter
// ---------------------------------------------------------------------------

pub struct TileConverter;

impl TileConverter {
    fn try_parse_tile(t: &str) -> Option<(u8, bool)> {
        if !t.is_ascii() || t.len() < 2 {
            return None;
        }
        let bytes = t.as_bytes();
        let num_byte = bytes[0];
        if !num_byte.is_ascii_digit() {
            return None;
        }
        let raw_num = num_byte - b'0';
        let suit = &t[1..];
        let is_aka = raw_num == 0 && matches!(suit, "m" | "p" | "s");
        if raw_num == 0 && !is_aka {
            return None;
        }
        let num = if is_aka { 5 } else { raw_num };

        let id_34 = match suit {
            "m" => num.saturating_sub(1),
            "p" => 9 + num.saturating_sub(1),
            "s" => 18 + num.saturating_sub(1),
            "z" if (1..=7).contains(&num) => 27 + num.saturating_sub(1),
            _ => return None,
        };
        Some((id_34.min(33), is_aka))
    }

    pub fn parse_tile(t: &str) -> (u8, bool) {
        Self::try_parse_tile(t).unwrap_or((0, false))
    }

    pub fn parse_tile_34(t: &str) -> (u8, bool) {
        Self::parse_tile(t)
    }

    pub fn parse_tile_136(t: &str) -> u8 {
        let (id_34, is_aka) = Self::parse_tile(t);
        if is_aka {
            match id_34 {
                4 => 16,
                13 => 52,
                22 => 88,
                _ => id_34 * 4,
            }
        } else if id_34 == 4 || id_34 == 13 || id_34 == 22 {
            id_34 * 4 + 1
        } else {
            id_34 * 4
        }
    }

    pub fn to_string(tile: u8) -> String {
        let t34 = tile / 4;
        let is_red = tile == 16 || tile == 52 || tile == 88;
        let suit_idx = t34 / 9;
        let num = t34 % 9 + 1;
        let suit = match suit_idx {
            0 => "m",
            1 => "p",
            2 => "s",
            3 => "z",
            _ => return "?".to_string(),
        };
        if is_red {
            return format!("0{suit}");
        }
        format!("{num}{suit}")
    }

    pub fn match_and_remove_u8(hand: &mut Vec<u8>, target: u8) -> bool {
        if let Some(pos) = hand.iter().position(|x| *x == target) {
            hand.remove(pos);
            return true;
        }
        let target_34 = target / 4;
        if let Some(pos) = hand.iter().position(|x| *x / 4 == target_34) {
            hand.remove(pos);
            return true;
        }
        false
    }
}

fn parse_mjai_tile(s: &str) -> u8 {
    mjai_to_tid(s).unwrap_or(0)
}

fn is_valid_physical_wall(wall: &[u8], expected_wall_len: usize) -> bool {
    if wall.len() != expected_wall_len {
        return false;
    }
    let is_sanma = expected_wall_len == 108;
    let mut used = [false; 136];
    for &tid in wall {
        if tid >= 136 || (is_sanma && (4..32).contains(&tid)) || used[tid as usize] {
            return false;
        }
        used[tid as usize] = true;
    }
    true
}

fn parse_paishan(s: &str, expected_wall_len: usize) -> Option<Vec<u8>> {
    if !s.is_ascii() || s.len() != expected_wall_len.checked_mul(2)? {
        return None;
    }
    let is_sanma = expected_wall_len == 108;
    let mut used = [false; 136];
    let mut wall = Vec::with_capacity(expected_wall_len);
    for chunk in s.as_bytes().chunks_exact(2) {
        let tok = std::str::from_utf8(chunk).ok()?;
        let (id_34, is_aka) = TileConverter::try_parse_tile(tok)?;
        if is_sanma && (1..=7).contains(&id_34) {
            return None;
        }
        let base = id_34.checked_mul(4)?;
        let order: [u8; 4] = if !is_aka && matches!(id_34, 4 | 13 | 22) {
            [1, 2, 3, 0]
        } else {
            [0, 1, 2, 3]
        };
        let tid = order
            .into_iter()
            .map(|offset| base + offset)
            .find(|&candidate| used.get(usize::from(candidate)) == Some(&false))?;
        used[tid as usize] = true;
        wall.push(tid);
    }
    Some(wall)
}

fn decode_paishan_wall(p: &str, expected_wall_len: usize) -> Option<Vec<u8>> {
    if let Ok(decoded) = hex::decode(p)
        && is_valid_physical_wall(&decoded, expected_wall_len)
    {
        return Some(decoded);
    }
    parse_paishan(p, expected_wall_len)
}

// ---------------------------------------------------------------------------
// LogKyoku & GRP features
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct LogKyoku {
    pub scores: Vec<i32>,
    pub doras: Vec<u8>,
    pub ura_doras: Vec<u8>,
    pub hands: Vec<Vec<u8>>,
    pub chang: u8,
    pub ju: u8,
    pub ben: u8,
    pub liqibang: u8,
    pub left_tile_count: u8,
    pub end_scores: Vec<i32>,
    pub wliqi: Vec<bool>,
    pub paishan: Option<String>,
    pub actions: Arc<[LogAction]>,
    pub rule: GameRule,
    pub game_end_scores: Option<Vec<i32>>,
}

#[derive(Clone, Debug)]
pub struct GrpFeatures {
    pub chang: u8,
    pub ju: u8,
    pub ben: u8,
    pub liqibang: u8,
    pub round_initial_scores: Vec<i32>,
    pub round_end_scores: Vec<i32>,
    pub round_delta_scores: Vec<i32>,
    pub round_initial_ranks: Vec<i32>,
    pub round_end_ranks: Vec<i32>,
    pub round_delta_ranks: Vec<i32>,
    pub final_ranks: Vec<i32>,
    pub initial_hands: Vec<Vec<u32>>,
}

fn compute_ranks_descending(scores: &[i32]) -> Vec<i32> {
    let mut indexed: Vec<(usize, i32)> = scores.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut ranks = vec![0; scores.len()];
    for (rank, (seat, _)) in indexed.into_iter().enumerate() {
        ranks[seat] = rank as i32;
    }
    ranks
}

#[expect(
    clippy::large_enum_variant,
    reason = "public iterator enum; boxing FourPlayer would be a breaking API change"
)]
pub enum KyokuStepIter {
    FourPlayer(KyokuStepIter4P),
    ThreePlayer(KyokuStepIter3P),
}

impl LogKyoku {
    pub fn is_3p(&self) -> bool {
        self.scores.len() == 3
    }

    pub fn take_win_result_contexts(&self) -> WinResultContextIterator {
        WinResultContextIterator::new(self.clone())
    }

    pub fn grp_features(&self) -> GrpFeatures {
        let initial_scores = &self.scores;
        let end_scores = if self.end_scores.is_empty() {
            initial_scores
        } else {
            &self.end_scores
        };
        let initial_ranks = compute_ranks_descending(initial_scores);
        let end_ranks = compute_ranks_descending(end_scores);
        let delta_scores: Vec<i32> = initial_scores
            .iter()
            .zip(end_scores.iter())
            .map(|(s, e)| e - s)
            .collect();
        let delta_ranks: Vec<i32> = initial_ranks
            .iter()
            .zip(end_ranks.iter())
            .map(|(s, e)| e - s)
            .collect();
        let final_ranks = self
            .game_end_scores
            .as_deref()
            .map(compute_ranks_descending)
            .unwrap_or_else(|| end_ranks.clone());
        let initial_hands = self
            .hands
            .iter()
            .map(|h| h.iter().map(|&x| u32::from(x)).collect())
            .collect();
        GrpFeatures {
            chang: self.chang,
            ju: self.ju,
            ben: self.ben,
            liqibang: self.liqibang,
            round_initial_scores: initial_scores.clone(),
            round_end_scores: end_scores.clone(),
            round_delta_scores: delta_scores,
            round_initial_ranks: initial_ranks,
            round_end_ranks: end_ranks,
            round_delta_ranks: delta_ranks,
            final_ranks,
            initial_hands,
        }
    }

    pub fn steps(
        &self,
        seat: Option<u8>,
        rule: Option<GameRule>,
        skip_single_action: bool,
    ) -> KyokuStepIter {
        let rule = rule.unwrap_or(self.rule);
        let is_3p = self.is_3p();
        let bakaze = match self.chang {
            0 => Wind::East,
            1 => Wind::South,
            2 => Wind::West,
            3 => Wind::North,
            _ => Wind::East,
        } as u8;
        let expected_wall_len = if is_3p { 108 } else { 136 };
        let wall = self
            .paishan
            .as_deref()
            .and_then(|p| decode_paishan_wall(p, expected_wall_len));
        let doras = self.doras.clone();
        let np = if is_3p { 3usize } else { 4usize };

        let mut oya_idx = (self.ju % np as u8) as usize;
        for (i, h) in self.hands.iter().take(np).enumerate() {
            if h.len() == 14 {
                oya_idx = i;
                break;
            }
        }
        let oya = oya_idx as u8;

        if is_3p {
            let mut state = GameState3P::new(0, false, None, 0, rule);
            let initial_scores: [i32; 3] = self.scores.clone().try_into().unwrap_or([35000; 3]);
            state._initialize_round(
                oya,
                bakaze,
                self.ben,
                u32::from(self.liqibang),
                wall,
                Some(initial_scores.to_vec()),
            );
            for (i, h) in self.hands.iter().enumerate() {
                if i < 3 {
                    state.players[i].hand = h.clone();
                }
            }
            if state.players[oya_idx].hand.len() == 14 {
                let mut dt = state.players[oya_idx].hand.last().copied();
                if let Some(first_action) = self.actions.first() {
                    match first_action {
                        LogAction::Hule { hules } => {
                            if let Some(h) = hules.iter().find(|h| h.seat == oya_idx && h.zimo) {
                                dt = Some(h.hu_tile);
                            }
                        }
                        LogAction::DiscardTile { seat, tile, .. } if *seat == oya_idx => {
                            dt = Some(*tile);
                        }
                        LogAction::AnGangAddGang { seat, tiles, .. } if *seat == oya_idx => {
                            dt = tiles.first().copied();
                        }
                        _ => {}
                    }
                }
                state.drawn_tile = dt;
                state.needs_tsumo = false;
            } else {
                if let Some(dt) = state.drawn_tile {
                    state.wall.tiles.push(dt);
                    state.wall.drawable_count += 1;
                }
                state.drawn_tile = None;
                state.needs_tsumo = true;
            }
            for p in &mut state.players {
                p.hand.sort();
                p.sync_cache();
            }
            state.wall.dora_indicators = doras;

            KyokuStepIter::ThreePlayer(KyokuStepIter3P {
                state,
                actions: self.actions.clone(),
                idx: 0,
                hule_sub_idx: 0,
                pending_action: None,
                filter_seat: seat,
                skip_single_action,
                pending_pass_obs: Vec::new(),
            })
        } else {
            let mut state = GameState::new(0, false, None, 0, rule);
            let initial_scores: [i32; 4] = self.scores.clone().try_into().unwrap_or([25000; 4]);
            state._initialize_round(
                oya,
                bakaze,
                self.ben,
                u32::from(self.liqibang),
                wall,
                Some(initial_scores.to_vec()),
            );
            for (i, h) in self.hands.iter().enumerate() {
                if i < 4 {
                    state.players[i].hand = h.clone();
                }
            }
            if state.players[oya_idx].hand.len() == 14 {
                let mut dt = state.players[oya_idx].hand.last().copied();
                if let Some(first_action) = self.actions.first() {
                    match first_action {
                        LogAction::Hule { hules } => {
                            if let Some(h) = hules.iter().find(|h| h.seat == oya_idx && h.zimo) {
                                dt = Some(h.hu_tile);
                            }
                        }
                        LogAction::DiscardTile { seat, tile, .. } if *seat == oya_idx => {
                            dt = Some(*tile);
                        }
                        LogAction::AnGangAddGang { seat, tiles, .. } if *seat == oya_idx => {
                            dt = tiles.first().copied();
                        }
                        LogAction::ChiPengGang {
                            seat,
                            tiles,
                            meld_type,
                            ..
                        } if *seat == oya_idx && *meld_type == MeldType::Ankan => {
                            dt = tiles.first().copied();
                        }
                        _ => {}
                    }
                }
                state.drawn_tile = dt;
                state.needs_tsumo = false;
            } else {
                if let Some(dt) = state.drawn_tile {
                    state.wall.tiles.push(dt);
                    state.wall.drawable_count += 1;
                }
                state.drawn_tile = None;
                state.needs_tsumo = true;
            }
            for p in &mut state.players {
                p.hand.sort();
                p.sync_cache();
            }
            state.wall.dora_indicators = doras;
            if state.wall.tiles.len() == 136 {
                let total_hand_tiles: usize = state.players.iter().map(|p| p.hand.len()).sum();
                for _ in 0..total_hand_tiles {
                    if !state.wall.tiles.is_empty() {
                        state.wall.tiles.pop();
                    }
                }
            }
            KyokuStepIter::FourPlayer(KyokuStepIter4P {
                state,
                actions: self.actions.clone(),
                idx: 0,
                hule_sub_idx: 0,
                pending_action: None,
                filter_seat: seat,
                skip_single_action,
                pending_pass_obs: Vec::new(),
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Step Iterators (4P & 3P)
// ---------------------------------------------------------------------------

pub struct KyokuStepIter4P {
    state: GameState,
    actions: Arc<[LogAction]>,
    idx: usize,
    hule_sub_idx: usize,
    pending_action: Option<(u8, EnvAction)>,
    pub filter_seat: Option<u8>,
    skip_single_action: bool,
    pending_pass_obs: Vec<(u8, Observation)>,
}

impl KyokuStepIter4P {
    fn collect_pass_observations(&mut self, discarder: u8, tile: u8, claimers: &[u8]) {
        let np = self.state.players.len() as u8;
        for i in 0..np {
            if i == discarder || claimers.contains(&i) {
                continue;
            }
            let (claim_actions, _missed) =
                self.state._get_claim_actions_for_player(i, discarder, tile);
            if claim_actions.is_empty() {
                continue;
            }
            let had_ron = claim_actions
                .iter()
                .any(|a| a.action_type == ActionType::Ron);

            let orig_phase = self.state.phase;
            let orig_active = self.state.active_players.clone();
            let orig_claims = self.state.current_claims.clone();

            self.state.phase = Phase::WaitResponse;
            self.state.active_players = vec![i];
            self.state.current_claims.clear();
            self.state.current_claims.insert(i, claim_actions);

            let obs = build_observation_4p(&mut self.state, i);

            self.state.phase = orig_phase;
            self.state.active_players = orig_active;
            self.state.current_claims = orig_claims;

            self.pending_pass_obs.push((i, obs));

            if had_ron {
                let iu = i as usize;
                self.state.players[iu].missed_agari_doujun = true;
                if self.state.players[iu].riichi_declared {
                    self.state.players[iu].missed_agari_riichi = true;
                }
            }
        }
    }

    fn peek_next_claimers(&self) -> Vec<u8> {
        if self.idx >= self.actions.len() {
            return Vec::new();
        }
        match &self.actions[self.idx] {
            LogAction::ChiPengGang { seat, .. } => vec![*seat as u8],
            LogAction::Hule { hules } => hules
                .iter()
                .filter(|h| !h.zimo)
                .map(|h| h.seat as u8)
                .collect(),
            _ => Vec::new(),
        }
    }

    pub fn next_step(&mut self) -> Result<Option<(u8, Observation, EnvAction)>, String> {
        let actions = self.actions.clone();
        loop {
            if let Some((pid, obs)) = self.pending_pass_obs.pop() {
                let pass_action = EnvAction::new(ActionType::Pass, None, vec![], Some(pid));
                if let Some(target) = self.filter_seat
                    && (pid != target || (self.skip_single_action && obs._legal_actions.len() <= 1))
                {
                    continue;
                }
                return Ok(Some((pid, obs, pass_action)));
            }

            if let Some((pid, action)) = self.pending_action.take() {
                if (pid as usize) >= self.state.players.len() {
                    return Err(format!("invalid pending action seat {pid}"));
                }
                let mut staged_riichi = false;
                if action.action_type == ActionType::Discard {
                    let p = &mut self.state.players[pid as usize];
                    if !p.riichi_declared && !p.riichi_stage {
                        p.riichi_stage = true;
                        staged_riichi = true;
                    }
                }
                let obs_res = get_observation_for_replay_4p(
                    &mut self.state,
                    pid,
                    &action,
                    &format!("{action:?}"),
                );
                if staged_riichi {
                    self.state.players[pid as usize].riichi_stage = false;
                }
                let obs = obs_res.map_err(|e| e.to_string())?;
                let discard_tile_for_pass = action.tile;
                let current_log_action = &actions[self.idx];
                self.state.apply_log_action(current_log_action);
                self.idx += 1;

                if action.action_type == ActionType::Discard
                    && let Some(dtile) = discard_tile_for_pass
                {
                    let claimers = self.peek_next_claimers();
                    self.collect_pass_observations(pid, dtile, &claimers);
                }

                if let Some(target) = self.filter_seat
                    && (pid != target || (self.skip_single_action && obs._legal_actions.len() <= 1))
                {
                    continue;
                }
                return Ok(Some((pid, obs, action)));
            }

            if self.idx >= actions.len() {
                return Ok(None);
            }

            let action = &actions[self.idx];
            match action {
                LogAction::DealTile { .. }
                | LogAction::Dora { .. }
                | LogAction::BaBei { .. }
                | LogAction::NoTile
                | LogAction::LiuJu { .. } => {
                    self.state.apply_log_action(action);
                    self.idx += 1;
                }
                LogAction::Other(_) => {
                    self.idx += 1;
                }
                LogAction::DiscardTile {
                    seat,
                    tile,
                    is_liqi,
                    ..
                } => {
                    if *seat >= self.state.players.len() {
                        return Err(format!("invalid DiscardTile seat {seat}"));
                    }
                    let pid = *seat as u8;
                    let env_action =
                        EnvAction::new(ActionType::Discard, Some(*tile), Vec::new(), None);
                    if *is_liqi {
                        let riichi_action =
                            EnvAction::new(ActionType::Riichi, None, Vec::new(), None);
                        let obs = get_observation_for_replay_4p(
                            &mut self.state,
                            pid,
                            &riichi_action,
                            &format!("{action:?}"),
                        )
                        .map_err(|e| e.to_string())?;
                        self.pending_action = Some((pid, env_action));
                        if let Some(target) = self.filter_seat
                            && pid != target
                        {
                            continue;
                        }
                        return Ok(Some((pid, obs, riichi_action)));
                    } else {
                        let obs = get_observation_for_replay_4p(
                            &mut self.state,
                            pid,
                            &env_action,
                            &format!("{action:?}"),
                        )
                        .map_err(|e| e.to_string())?;
                        self.state.apply_log_action(action);
                        self.idx += 1;
                        let claimers = self.peek_next_claimers();
                        self.collect_pass_observations(pid, *tile, &claimers);
                        if let Some(target) = self.filter_seat
                            && (pid != target
                                || (self.skip_single_action && obs._legal_actions.len() <= 1))
                        {
                            continue;
                        }
                        return Ok(Some((pid, obs, env_action)));
                    }
                }
                LogAction::ChiPengGang {
                    seat,
                    meld_type,
                    tiles,
                    ..
                } => {
                    if *seat >= self.state.players.len() {
                        return Err(format!("invalid ChiPengGang seat {seat}"));
                    }
                    let pid = *seat as u8;
                    let env_action_type = match meld_type {
                        MeldType::Chi => ActionType::Chi,
                        MeldType::Pon => ActionType::Pon,
                        MeldType::Daiminkan => ActionType::Daiminkan,
                        _ => ActionType::Chi,
                    };
                    let t = tiles.first().copied();
                    let env_action = EnvAction::new(env_action_type, t, tiles.to_vec(), None);
                    let obs = get_observation_for_replay_4p(
                        &mut self.state,
                        pid,
                        &env_action,
                        &format!("{action:?}"),
                    )
                    .map_err(|e| e.to_string())?;
                    self.state.apply_log_action(action);
                    self.idx += 1;
                    if let Some(target) = self.filter_seat
                        && (pid != target
                            || (self.skip_single_action && obs._legal_actions.len() <= 1))
                    {
                        continue;
                    }
                    return Ok(Some((pid, obs, env_action)));
                }
                LogAction::AnGangAddGang {
                    seat,
                    meld_type,
                    tiles,
                    ..
                } => {
                    if *seat >= self.state.players.len() || tiles.is_empty() {
                        return Err("invalid AnGangAddGang seat or empty tiles".to_owned());
                    }
                    let pid = *seat as u8;
                    let atype = match meld_type {
                        MeldType::Ankan => ActionType::Ankan,
                        MeldType::Kakan => ActionType::Kakan,
                        _ => ActionType::Ankan,
                    };
                    let env_action = match atype {
                        ActionType::Ankan => {
                            let t34 = tiles[0] / 4;
                            let lowest = t34 * 4;
                            EnvAction::new(
                                atype,
                                Some(lowest),
                                vec![lowest, lowest + 1, lowest + 2, lowest + 3],
                                None,
                            )
                        }
                        ActionType::Kakan => {
                            let t34 = tiles[0] / 4;
                            let tile = tiles[0];
                            let mut consume = Vec::new();
                            for m in &self.state.players[pid as usize].melds {
                                if m.meld_type == MeldType::Pon
                                    && !m.tiles.is_empty()
                                    && m.tiles[0] / 4 == t34
                                {
                                    consume = m.tiles.clone();
                                    break;
                                }
                            }
                            EnvAction::new(atype, Some(tile), consume, None)
                        }
                        _ => EnvAction::new(atype, tiles.first().copied(), tiles.to_vec(), None),
                    };
                    let obs = get_observation_for_replay_4p(
                        &mut self.state,
                        pid,
                        &env_action,
                        &format!("{action:?}"),
                    )
                    .map_err(|e| e.to_string())?;
                    self.state.apply_log_action(action);
                    self.idx += 1;
                    if let Some(target) = self.filter_seat
                        && (pid != target
                            || (self.skip_single_action && obs._legal_actions.len() <= 1))
                    {
                        continue;
                    }
                    return Ok(Some((pid, obs, env_action)));
                }
                LogAction::Hule { hules } => {
                    let Some(hule) = hules.get(self.hule_sub_idx) else {
                        self.hule_sub_idx = 0;
                        self.idx += 1;
                        continue;
                    };
                    if hule.seat >= self.state.players.len() {
                        return Err("invalid Hule seat".to_owned());
                    }
                    let pid = hule.seat as u8;
                    let is_actual_tsumo = hule.zimo && pid == self.state.current_player;
                    let atype = if is_actual_tsumo {
                        ActionType::Tsumo
                    } else {
                        ActionType::Ron
                    };
                    let tile = if is_actual_tsumo {
                        self.state.drawn_tile
                    } else {
                        self.state.last_discard.map(|(_, t)| t)
                    };
                    let env_action = EnvAction::new(atype, tile, Vec::new(), None);
                    let obs = get_observation_for_replay_4p(
                        &mut self.state,
                        pid,
                        &env_action,
                        &format!("{action:?}"),
                    )
                    .map_err(|e| e.to_string())?;
                    self.hule_sub_idx += 1;
                    if self.hule_sub_idx >= hules.len() {
                        self.hule_sub_idx = 0;
                        self.state.apply_log_action(action);
                        self.idx += 1;
                    }
                    if let Some(target) = self.filter_seat
                        && (pid != target
                            || (self.skip_single_action && obs._legal_actions.len() <= 1))
                    {
                        continue;
                    }
                    return Ok(Some((pid, obs, env_action)));
                }
            }
        }
    }
}

pub struct KyokuStepIter3P {
    state: GameState3P,
    actions: Arc<[LogAction]>,
    idx: usize,
    hule_sub_idx: usize,
    pending_action: Option<(u8, EnvAction)>,
    pub filter_seat: Option<u8>,
    skip_single_action: bool,
    pending_pass_obs: Vec<(u8, Observation3P)>,
}

impl KyokuStepIter3P {
    fn collect_pass_observations(&mut self, discarder: u8, tile: u8, claimers: &[u8]) {
        let np = self.state.players.len() as u8;
        for i in 0..np {
            if i == discarder || claimers.contains(&i) {
                continue;
            }
            let (claim_actions, _missed) =
                self.state._get_claim_actions_for_player(i, discarder, tile);
            if claim_actions.is_empty() {
                continue;
            }
            let had_ron = claim_actions
                .iter()
                .any(|a| a.action_type == ActionType::Ron);

            let orig_phase = self.state.phase;
            let orig_active = self.state.active_players.clone();
            let orig_claims = self.state.current_claims.clone();

            self.state.phase = Phase::WaitResponse;
            self.state.active_players = vec![i];
            self.state.current_claims.clear();
            self.state.current_claims.insert(i, claim_actions);

            let obs = build_observation_3p(&mut self.state, i);

            self.state.phase = orig_phase;
            self.state.active_players = orig_active;
            self.state.current_claims = orig_claims;

            self.pending_pass_obs.push((i, obs));

            if had_ron {
                let iu = i as usize;
                self.state.players[iu].missed_agari_doujun = true;
                if self.state.players[iu].riichi_declared {
                    self.state.players[iu].missed_agari_riichi = true;
                }
            }
        }
    }

    fn peek_next_claimers(&self) -> Vec<u8> {
        if self.idx >= self.actions.len() {
            return Vec::new();
        }
        match &self.actions[self.idx] {
            LogAction::ChiPengGang { seat, .. } => vec![*seat as u8],
            LogAction::Hule { hules } => hules
                .iter()
                .filter(|h| !h.zimo)
                .map(|h| h.seat as u8)
                .collect(),
            _ => Vec::new(),
        }
    }

    pub fn next_step(&mut self) -> Result<Option<(u8, Observation3P, Action3P)>, String> {
        let actions = self.actions.clone();
        loop {
            if let Some((pid, obs)) = self.pending_pass_obs.pop() {
                let pass_action_3p = Action3P::from_action(EnvAction::new(
                    ActionType::Pass,
                    None,
                    vec![],
                    Some(pid),
                ));
                if let Some(target) = self.filter_seat
                    && (pid != target || (self.skip_single_action && obs._legal_actions.len() <= 1))
                {
                    continue;
                }
                return Ok(Some((pid, obs, pass_action_3p)));
            }

            if let Some((pid, action)) = self.pending_action.take() {
                if (pid as usize) >= self.state.players.len() {
                    return Err(format!("invalid pending action seat {pid}"));
                }
                let mut staged_riichi = false;
                if action.action_type == ActionType::Discard {
                    let p = &mut self.state.players[pid as usize];
                    if !p.riichi_declared && !p.riichi_stage {
                        p.riichi_stage = true;
                        staged_riichi = true;
                    }
                }
                let obs_res = get_observation_for_replay_3p(
                    &mut self.state,
                    pid,
                    &action,
                    &format!("{action:?}"),
                );
                if staged_riichi {
                    self.state.players[pid as usize].riichi_stage = false;
                }
                let obs = obs_res.map_err(|e| e.to_string())?;
                let discard_tile_for_pass = action.tile;
                let current_log_action = &actions[self.idx];
                self.state.apply_log_action(current_log_action);
                self.idx += 1;

                if action.action_type == ActionType::Discard
                    && let Some(dtile) = discard_tile_for_pass
                {
                    let claimers = self.peek_next_claimers();
                    self.collect_pass_observations(pid, dtile, &claimers);
                }

                let action_3p = Action3P::from_action(action);
                if let Some(target) = self.filter_seat
                    && (pid != target || (self.skip_single_action && obs._legal_actions.len() <= 1))
                {
                    continue;
                }
                return Ok(Some((pid, obs, action_3p)));
            }

            if self.idx >= actions.len() {
                return Ok(None);
            }

            let action = &actions[self.idx];
            match action {
                LogAction::DealTile { .. }
                | LogAction::Dora { .. }
                | LogAction::NoTile
                | LogAction::LiuJu { .. } => {
                    self.state.apply_log_action(action);
                    self.idx += 1;
                }
                LogAction::Other(_) => {
                    self.idx += 1;
                }
                LogAction::BaBei { seat, .. } => {
                    if *seat >= self.state.players.len() {
                        return Err(format!("invalid BaBei seat {seat}"));
                    }
                    let pid = *seat as u8;
                    let env_action = EnvAction::new(ActionType::Kita, None, Vec::new(), None);
                    let obs = get_observation_for_replay_3p(
                        &mut self.state,
                        pid,
                        &env_action,
                        &format!("{action:?}"),
                    )
                    .map_err(|e| e.to_string())?;
                    self.state.apply_log_action(action);
                    self.idx += 1;
                    let action_3p = Action3P::from_action(env_action);
                    if let Some(target) = self.filter_seat
                        && (pid != target
                            || (self.skip_single_action && obs._legal_actions.len() <= 1))
                    {
                        continue;
                    }
                    return Ok(Some((pid, obs, action_3p)));
                }
                LogAction::DiscardTile {
                    seat,
                    tile,
                    is_liqi,
                    ..
                } => {
                    if *seat >= self.state.players.len() {
                        return Err(format!("invalid DiscardTile seat {seat}"));
                    }
                    let pid = *seat as u8;
                    let env_action =
                        EnvAction::new(ActionType::Discard, Some(*tile), Vec::new(), None);
                    if *is_liqi {
                        let riichi_action =
                            EnvAction::new(ActionType::Riichi, None, Vec::new(), None);
                        let obs = get_observation_for_replay_3p(
                            &mut self.state,
                            pid,
                            &riichi_action,
                            &format!("{action:?}"),
                        )
                        .map_err(|e| e.to_string())?;
                        self.pending_action = Some((pid, env_action));
                        let action_3p = Action3P::from_action(riichi_action);
                        if let Some(target) = self.filter_seat
                            && pid != target
                        {
                            continue;
                        }
                        return Ok(Some((pid, obs, action_3p)));
                    } else {
                        let obs = get_observation_for_replay_3p(
                            &mut self.state,
                            pid,
                            &env_action,
                            &format!("{action:?}"),
                        )
                        .map_err(|e| e.to_string())?;
                        self.state.apply_log_action(action);
                        self.idx += 1;
                        let claimers = self.peek_next_claimers();
                        self.collect_pass_observations(pid, *tile, &claimers);
                        let action_3p = Action3P::from_action(env_action);
                        if let Some(target) = self.filter_seat
                            && (pid != target
                                || (self.skip_single_action && obs._legal_actions.len() <= 1))
                        {
                            continue;
                        }
                        return Ok(Some((pid, obs, action_3p)));
                    }
                }
                LogAction::ChiPengGang {
                    seat,
                    meld_type,
                    tiles,
                    ..
                } => {
                    if *seat >= self.state.players.len() {
                        return Err(format!("invalid ChiPengGang seat {seat}"));
                    }
                    let pid = *seat as u8;
                    let env_action_type = match meld_type {
                        MeldType::Chi => ActionType::Chi,
                        MeldType::Pon => ActionType::Pon,
                        MeldType::Daiminkan => ActionType::Daiminkan,
                        _ => ActionType::Chi,
                    };
                    let env_action = EnvAction::new(
                        env_action_type,
                        tiles.first().copied(),
                        tiles.to_vec(),
                        None,
                    );
                    let obs = get_observation_for_replay_3p(
                        &mut self.state,
                        pid,
                        &env_action,
                        &format!("{action:?}"),
                    )
                    .map_err(|e| e.to_string())?;
                    self.state.apply_log_action(action);
                    self.idx += 1;
                    let action_3p = Action3P::from_action(env_action);
                    if let Some(target) = self.filter_seat
                        && (pid != target
                            || (self.skip_single_action && obs._legal_actions.len() <= 1))
                    {
                        continue;
                    }
                    return Ok(Some((pid, obs, action_3p)));
                }
                LogAction::AnGangAddGang {
                    seat,
                    meld_type,
                    tiles,
                    ..
                } => {
                    if *seat >= self.state.players.len() || tiles.is_empty() {
                        return Err("invalid AnGangAddGang seat or empty tiles".to_owned());
                    }
                    let pid = *seat as u8;
                    let atype = match meld_type {
                        MeldType::Ankan => ActionType::Ankan,
                        MeldType::Kakan => ActionType::Kakan,
                        _ => ActionType::Ankan,
                    };
                    let env_action = match atype {
                        ActionType::Ankan => {
                            let t34 = tiles[0] / 4;
                            let lowest = t34 * 4;
                            EnvAction::new(
                                atype,
                                Some(lowest),
                                vec![lowest, lowest + 1, lowest + 2, lowest + 3],
                                None,
                            )
                        }
                        ActionType::Kakan => {
                            let t34 = tiles[0] / 4;
                            let tile = tiles[0];
                            let mut consume = Vec::new();
                            for m in &self.state.players[pid as usize].melds {
                                if m.meld_type == MeldType::Pon
                                    && !m.tiles.is_empty()
                                    && m.tiles[0] / 4 == t34
                                {
                                    consume = m.tiles.clone();
                                    break;
                                }
                            }
                            EnvAction::new(atype, Some(tile), consume, None)
                        }
                        _ => EnvAction::new(atype, tiles.first().copied(), tiles.to_vec(), None),
                    };
                    let obs = get_observation_for_replay_3p(
                        &mut self.state,
                        pid,
                        &env_action,
                        &format!("{action:?}"),
                    )
                    .map_err(|e| e.to_string())?;
                    self.state.apply_log_action(action);
                    self.idx += 1;
                    let action_3p = Action3P::from_action(env_action);
                    if let Some(target) = self.filter_seat
                        && (pid != target
                            || (self.skip_single_action && obs._legal_actions.len() <= 1))
                    {
                        continue;
                    }
                    return Ok(Some((pid, obs, action_3p)));
                }
                LogAction::Hule { hules } => {
                    let Some(hule) = hules.get(self.hule_sub_idx) else {
                        self.hule_sub_idx = 0;
                        self.idx += 1;
                        continue;
                    };
                    if hule.seat >= self.state.players.len() {
                        return Err("invalid Hule seat".to_owned());
                    }
                    let pid = hule.seat as u8;
                    let is_actual_tsumo = hule.zimo && pid == self.state.current_player;
                    let atype = if is_actual_tsumo {
                        ActionType::Tsumo
                    } else {
                        ActionType::Ron
                    };
                    let tile = if is_actual_tsumo {
                        self.state.drawn_tile
                    } else {
                        self.state.last_discard.map(|(_, t)| t)
                    };
                    let env_action = EnvAction::new(atype, tile, Vec::new(), None);
                    let obs = get_observation_for_replay_3p(
                        &mut self.state,
                        pid,
                        &env_action,
                        &format!("{action:?}"),
                    )
                    .map_err(|e| e.to_string())?;
                    self.hule_sub_idx += 1;
                    if self.hule_sub_idx >= hules.len() {
                        self.hule_sub_idx = 0;
                        self.state.apply_log_action(action);
                        self.idx += 1;
                    }
                    let action_3p = Action3P::from_action(env_action);
                    if let Some(target) = self.filter_seat
                        && (pid != target
                            || (self.skip_single_action && obs._legal_actions.len() <= 1))
                    {
                        continue;
                    }
                    return Ok(Some((pid, obs, action_3p)));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// WinResultContext & WinResultContextIterator
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct WinResultContext {
    pub seat: u8,
    pub tiles: Vec<u8>,
    pub melds: Vec<Meld>,
    pub agari_tile: u8,
    pub dora_indicators: Vec<u8>,
    pub ura_indicators: Vec<u8>,
    pub conditions: Conditions,
    pub expected_yaku: Vec<u32>,
    pub expected_han: u32,
    pub expected_fu: u32,
    pub actual: WinResult,
}

impl WinResultContext {
    pub fn create_calculator(&self) -> HandEvaluator {
        HandEvaluator::new(self.tiles.clone(), self.melds.clone())
    }

    pub fn calculate(
        &self,
        calculator: &HandEvaluator,
        conditions: Option<Conditions>,
    ) -> WinResult {
        let cond = conditions.unwrap_or(self.conditions);
        calculator.calc(
            self.agari_tile,
            self.dora_indicators.clone(),
            self.ura_indicators.clone(),
            Some(cond),
        )
    }
}

pub struct WinResultContextIterator {
    kyoku: LogKyoku,
    action_index: usize,
    pending_win_results: Vec<WinResultContext>,
    melds: Vec<Vec<Meld>>,
    current_hands: Vec<Vec<u8>>,
    liqi: Vec<bool>,
    wliqi: Vec<bool>,
    ippatsu: Vec<bool>,
    rinshan: Vec<bool>,
    is_first_turn: Vec<bool>,
    last_action_was_kakan: bool,
    kakan_tile: Option<u8>,
    last_action_was_babei: bool,
    ippatsu_before_babei: Vec<bool>,
    current_doras: Vec<u8>,
    current_left_tile_count: u8,
    wall: Vec<u8>,
    dora_count: u8,
    pending_minkan_doras: u8,
    kita_counts: Vec<u8>,
}

impl WinResultContextIterator {
    pub fn new(kyoku: LogKyoku) -> Self {
        let expected_wall_len = if kyoku.is_3p() { 108 } else { 136 };
        let wall = kyoku
            .paishan
            .as_deref()
            .and_then(|p| decode_paishan_wall(p, expected_wall_len))
            .unwrap_or_default();
        Self {
            current_hands: kyoku.hands.clone(),
            current_doras: kyoku.doras.clone(),
            current_left_tile_count: kyoku.left_tile_count,
            kyoku,
            action_index: 0,
            pending_win_results: Vec::new(),
            melds: vec![Vec::new(); 4],
            liqi: vec![false; 4],
            wliqi: vec![false; 4],
            ippatsu: vec![false; 4],
            rinshan: vec![false; 4],
            is_first_turn: vec![true; 4],
            last_action_was_kakan: false,
            kakan_tile: None,
            last_action_was_babei: false,
            ippatsu_before_babei: vec![false; 4],
            wall,
            dora_count: 1,
            pending_minkan_doras: 0,
            kita_counts: vec![0; 4],
        }
    }

    fn recalc_doras(&mut self) {
        if self.wall.is_empty() {
            return;
        }
        let len = self.wall.len();
        self.current_doras.clear();
        for i in 0..self.dora_count {
            let offset = (i as usize) * 2;
            if len >= 5 + offset {
                self.current_doras.push(self.wall[len - 5 - offset]);
            }
        }
    }

    fn sync_doras_with_wall(&mut self) {
        if self.wall.is_empty() {
            return;
        }
        if self.current_doras.len() > self.dora_count as usize {
            self.dora_count = self.current_doras.len() as u8;
            self.pending_minkan_doras = 0;
        } else if (self.dora_count as usize) > self.current_doras.len() {
            self.recalc_doras();
        }
    }

    fn get_ura_indicators(&self) -> Vec<u8> {
        if self.wall.is_empty() {
            return Vec::new();
        }
        let mut uras = Vec::new();
        let len = self.wall.len();
        for i in 0..self.dora_count {
            let offset = (i as usize) * 2;
            if len >= 6 + offset {
                uras.push(self.wall[len - 6 - offset]);
            }
        }
        uras
    }

    pub fn do_next(&mut self) -> Option<WinResultContext> {
        if !self.pending_win_results.is_empty() {
            return Some(self.pending_win_results.remove(0));
        }
        while self.action_index < self.kyoku.actions.len() {
            let action = self.kyoku.actions[self.action_index].clone();
            self.action_index += 1;

            if !matches!(
                action,
                LogAction::Hule { .. } | LogAction::BaBei { .. } | LogAction::Dora { .. }
            ) {
                self.last_action_was_babei = false;
            }

            match action {
                LogAction::DiscardTile {
                    seat,
                    tile,
                    is_liqi,
                    is_wliqi,
                    doras,
                } => {
                    if seat >= self.current_hands.len() || seat >= 4 {
                        continue;
                    }
                    self.rinshan = vec![false; 4];
                    if self.last_action_was_kakan {
                        self.ippatsu = vec![false; 4];
                        self.is_first_turn = vec![false; 4];
                        self.last_action_was_kakan = false;
                        self.last_action_was_babei = false;
                        self.kakan_tile = None;
                    }
                    if is_wliqi {
                        self.wliqi[seat] = true;
                    }
                    if is_wliqi || is_liqi {
                        self.liqi[seat] = true;
                        self.ippatsu[seat] = true;
                    } else {
                        self.ippatsu[seat] = false;
                    }
                    self.is_first_turn[seat] = false;
                    TileConverter::match_and_remove_u8(&mut self.current_hands[seat], tile);
                    if let Some(d) = doras {
                        self.current_doras = d;
                    }
                    if self.pending_minkan_doras > 0 {
                        self.dora_count += self.pending_minkan_doras;
                        self.pending_minkan_doras = 0;
                    }
                    self.sync_doras_with_wall();
                }
                LogAction::DealTile {
                    seat,
                    tile,
                    doras,
                    left_tile_count,
                } => {
                    if seat >= self.current_hands.len() || seat >= 4 {
                        continue;
                    }
                    for (i, flag) in self.rinshan.iter_mut().enumerate() {
                        if i != seat {
                            *flag = false;
                        }
                    }
                    if self.last_action_was_kakan {
                        self.ippatsu = vec![false; 4];
                        self.is_first_turn = vec![false; 4];
                        self.last_action_was_kakan = false;
                        self.last_action_was_babei = false;
                        self.kakan_tile = None;
                    }
                    self.current_hands[seat].push(tile);
                    if let Some(c) = left_tile_count {
                        self.current_left_tile_count = c;
                    } else if self.current_left_tile_count > 0 {
                        self.current_left_tile_count -= 1;
                    }
                    if let Some(d) = doras {
                        self.current_doras = d;
                        self.rinshan[seat] = true;
                    }
                    self.sync_doras_with_wall();
                }
                LogAction::ChiPengGang {
                    seat,
                    meld_type,
                    tiles,
                    froms,
                } => {
                    if seat >= self.current_hands.len() || seat >= 4 {
                        continue;
                    }
                    self.rinshan = vec![false; 4];
                    self.ippatsu = vec![false; 4];
                    self.is_first_turn = vec![false; 4];
                    self.last_action_was_kakan = false;
                    self.last_action_was_babei = false;
                    self.kakan_tile = None;

                    for (i, t) in tiles.iter().enumerate() {
                        if i < froms.len() && froms[i] == seat {
                            TileConverter::match_and_remove_u8(&mut self.current_hands[seat], *t);
                        }
                    }
                    let from_who = froms
                        .iter()
                        .copied()
                        .find(|&f| f != seat)
                        .map_or(-1, |f| f as i8);
                    let ct = tiles
                        .iter()
                        .zip(froms.iter())
                        .find(|&(_, &f)| f != seat)
                        .map(|(&t, _)| t);
                    self.melds[seat].push(Meld {
                        meld_type,
                        tiles,
                        opened: true,
                        from_who,
                        called_tile: ct,
                    });
                    if meld_type == MeldType::Daiminkan {
                        self.rinshan[seat] = true;
                        if self.pending_minkan_doras > 0 {
                            self.dora_count += self.pending_minkan_doras;
                            self.pending_minkan_doras = 0;
                        }
                        self.pending_minkan_doras += 1;
                    }
                }
                LogAction::Dora { dora_marker } => {
                    if self.wall.is_empty() {
                        self.current_doras.push(dora_marker);
                    } else {
                        self.dora_count += 1;
                        if self.pending_minkan_doras > 0 {
                            self.pending_minkan_doras -= 1;
                        }
                        self.sync_doras_with_wall();
                    }
                }
                LogAction::AnGangAddGang {
                    seat,
                    meld_type,
                    tiles,
                    tile_raw_id,
                    doras,
                } => {
                    if seat >= self.current_hands.len() || seat >= 4 {
                        continue;
                    }
                    self.rinshan = vec![false; 4];
                    if let Some(d) = doras {
                        self.current_doras = d;
                    }
                    if self.pending_minkan_doras > 0 {
                        self.dora_count += self.pending_minkan_doras;
                        self.pending_minkan_doras = 0;
                    }
                    if meld_type == MeldType::Ankan {
                        self.ippatsu = vec![false; 4];
                        self.is_first_turn = vec![false; 4];
                        self.last_action_was_kakan = false;
                        self.last_action_was_babei = false;
                        self.kakan_tile = None;
                        if tile_raw_id >= 34 {
                            continue;
                        }
                        let target_34 = tile_raw_id;
                        for _ in 0..4 {
                            if let Some(pos) = self.current_hands[seat]
                                .iter()
                                .position(|x| *x / 4 == target_34)
                            {
                                self.current_hands[seat].remove(pos);
                            }
                        }
                        let m_tiles = vec![
                            target_34 * 4,
                            target_34 * 4 + 1,
                            target_34 * 4 + 2,
                            target_34 * 4 + 3,
                        ];
                        self.melds[seat].push(Meld {
                            meld_type,
                            tiles: m_tiles,
                            opened: false,
                            from_who: -1,
                            called_tile: None,
                        });
                        self.rinshan[seat] = true;
                        if !self.wall.is_empty() {
                            self.dora_count += 1;
                        }
                    } else {
                        let Some(&added_tile) = tiles.first() else {
                            continue;
                        };
                        self.ippatsu = vec![false; 4];
                        self.last_action_was_kakan = true;
                        self.kakan_tile = Some(added_tile);
                        self.rinshan[seat] = true;
                        let mut upgraded = false;
                        for m in &mut self.melds[seat] {
                            if m.meld_type == MeldType::Pon
                                && !m.tiles.is_empty()
                                && m.tiles[0] / 4 == added_tile / 4
                            {
                                m.meld_type = MeldType::Kakan;
                                m.tiles.push(added_tile);
                                upgraded = true;
                                break;
                            }
                        }
                        if !upgraded {
                            self.melds[seat].push(Meld {
                                meld_type,
                                tiles: tiles.clone(),
                                opened: true,
                                from_who: -1,
                                called_tile: None,
                            });
                        }
                        TileConverter::match_and_remove_u8(
                            &mut self.current_hands[seat],
                            added_tile,
                        );
                        self.pending_minkan_doras += 1;
                    }
                    self.sync_doras_with_wall();
                }
                LogAction::BaBei { seat, .. } => {
                    if seat >= self.current_hands.len() || seat >= 4 {
                        continue;
                    }
                    self.ippatsu_before_babei = self.ippatsu.clone();
                    self.ippatsu = vec![false; 4];
                    self.is_first_turn = vec![false; 4];
                    self.last_action_was_babei = true;
                    if let Some(pos) = self.current_hands[seat].iter().position(|x| *x / 4 == 30) {
                        self.current_hands[seat].remove(pos);
                    }
                    self.kita_counts[seat] += 1;
                    self.rinshan[seat] = true;
                }
                LogAction::Hule { hules } => {
                    for hule_data in hules {
                        let seat = hule_data.seat;
                        let num_players = self.kyoku.hands.len();
                        if seat >= self.current_hands.len() || seat >= 4 || num_players == 0 {
                            continue;
                        }
                        let win_tile = hule_data.hu_tile;
                        let is_zimo = hule_data.zimo;
                        let is_chankan = !is_zimo
                            && self.last_action_was_kakan
                            && self.kakan_tile.is_some_and(|k| k / 4 == win_tile / 4);
                        let ippatsu = if !is_zimo && self.last_action_was_babei {
                            self.ippatsu_before_babei[seat]
                        } else {
                            self.ippatsu[seat]
                        };
                        let mut hand_136 = self.current_hands[seat].clone();
                        let melds_136 = self.melds[seat].clone();
                        let is_sanma = self.kyoku.is_3p() || num_players == 3;
                        let ju = (self.kyoku.ju as usize) % num_players;
                        let conditions = Conditions {
                            tsumo: is_zimo,
                            riichi: self.liqi[seat],
                            double_riichi: self.wliqi[seat],
                            ippatsu,
                            haitei: self.current_left_tile_count == 0
                                && is_zimo
                                && !self.rinshan[seat],
                            houtei: self.current_left_tile_count == 0
                                && !is_zimo
                                && !self.rinshan[seat]
                                && !is_chankan
                                && !self.last_action_was_babei,
                            rinshan: self.rinshan[seat],
                            chankan: is_chankan,
                            tsumo_first_turn: self.is_first_turn[seat] && is_zimo,
                            player_wind: Wind::from(
                                ((seat + num_players - ju) % num_players) as u8,
                            ),
                            round_wind: Wind::from(self.kyoku.chang),
                            riichi_sticks: 0,
                            honba: 0,
                            kita_count: self.kita_counts[seat],
                            is_sanma,
                            num_players: num_players as u8,
                        };
                        if !is_zimo {
                            hand_136.push(win_tile);
                        }
                        let dora_indicators = self.current_doras.clone();
                        let ura_indicators = if self.liqi[seat] {
                            if let Some(ref li) = hule_data.li_doras {
                                li.clone()
                            } else if !self.wall.is_empty() {
                                self.get_ura_indicators()
                            } else {
                                self.kyoku.ura_doras.clone()
                            }
                        } else {
                            vec![]
                        };
                        let actual = if is_sanma {
                            HandEvaluator3P::with_rule(
                                hand_136.clone(),
                                melds_136.clone(),
                                self.kyoku.rule,
                            )
                            .calc(
                                win_tile,
                                dora_indicators.clone(),
                                ura_indicators.clone(),
                                Some(conditions),
                            )
                        } else {
                            HandEvaluator::with_rule(
                                hand_136.clone(),
                                melds_136.clone(),
                                self.kyoku.rule,
                            )
                            .calc(
                                win_tile,
                                dora_indicators.clone(),
                                ura_indicators.clone(),
                                Some(conditions),
                            )
                        };
                        self.pending_win_results.push(WinResultContext {
                            seat: seat as u8,
                            tiles: hand_136,
                            melds: melds_136,
                            agari_tile: win_tile,
                            dora_indicators,
                            ura_indicators,
                            conditions,
                            expected_yaku: hule_data.fans,
                            expected_han: hule_data.count,
                            expected_fu: hule_data.fu,
                            actual,
                        });
                    }
                    if !self.pending_win_results.is_empty() {
                        return Some(self.pending_win_results.remove(0));
                    }
                }
                _ => {}
            }
        }
        None
    }
}

impl Iterator for WinResultContextIterator {
    type Item = WinResultContext;
    fn next(&mut self) -> Option<Self::Item> {
        self.do_next()
    }
}

// ---------------------------------------------------------------------------
// MjaiReplay
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct MjaiReplay {
    pub rounds: Vec<LogKyoku>,
}

struct KyokuBuilder {
    actions: Vec<LogAction>,
    scores: Vec<i32>,
    end_scores: Vec<i32>,
    hands: Vec<Vec<u8>>,
    doras: Vec<u8>,
    chang: u8,
    ju: u8,
    ben: u8,
    liqibang: u8,
    left_tile_count: u8,
    ura_doras: Vec<u8>,
    rule: GameRule,
    liqi_flags: Vec<bool>,
    wliqi_flags: Vec<bool>,
    reach_accepted: Vec<bool>,
    reached: Vec<bool>,
    first_discard: Vec<bool>,
    has_calls: bool,
    pending_hule: Vec<HuleData>,
}

impl KyokuBuilder {
    #[expect(
        clippy::too_many_arguments,
        reason = "map start_kyoku fields directly into the legacy replay builder with its matching rule"
    )]
    fn new(
        bakaze: String,
        kyoku: u8,
        honba: u8,
        kyoutaku: u8,
        scores: Vec<i32>,
        dora_marker: String,
        tehais: Vec<Vec<String>>,
        rule: GameRule,
    ) -> Self {
        let chang = match bakaze.as_str() {
            "S" => 1,
            "W" => 2,
            "N" => 3,
            _ => 0,
        };
        let ju = kyoku.saturating_sub(1);
        let np = scores.len();
        let mut hands = vec![Vec::new(); np];
        for (i, tehai_strs) in tehais.iter().enumerate() {
            if i < np {
                hands[i] = tehai_strs.iter().map(|s| parse_mjai_tile(s)).collect();
            }
        }
        let first_dora = parse_mjai_tile(&dora_marker);
        let end_scores = scores.clone();
        let left_tile_count = if np == 3 { 55 } else { 70 };
        Self {
            actions: Vec::new(),
            scores,
            end_scores,
            hands,
            doras: vec![first_dora],
            chang,
            ju,
            ben: honba,
            liqibang: kyoutaku,
            left_tile_count,
            ura_doras: Vec::new(),
            rule,
            liqi_flags: vec![false; np],
            wliqi_flags: vec![false; np],
            reach_accepted: vec![false; np],
            reached: vec![false; np],
            first_discard: vec![true; np],
            has_calls: false,
            pending_hule: Vec::new(),
        }
    }

    fn flush_pending_hule(&mut self) {
        if !self.pending_hule.is_empty() {
            let hules = std::mem::take(&mut self.pending_hule);
            self.actions.push(LogAction::Hule { hules });
        }
    }

    fn build(mut self) -> LogKyoku {
        self.flush_pending_hule();
        LogKyoku {
            scores: self.scores,
            end_scores: self.end_scores,
            doras: self.doras,
            ura_doras: self.ura_doras,
            hands: self.hands,
            chang: self.chang,
            ju: self.ju,
            ben: self.ben,
            liqibang: self.liqibang,
            left_tile_count: self.left_tile_count,
            wliqi: self.wliqi_flags,
            paishan: None,
            actions: Arc::from(self.actions),
            rule: self.rule,
            game_end_scores: None,
        }
    }
}

impl MjaiReplay {
    pub fn from_jsonl(path: &str, rule: Option<&str>) -> Result<Self, String> {
        let game_rule = match rule {
            Some("tenhou") | None => GameRule::default_tenhou(),
            Some("mjsoul") => GameRule::default_mjsoul(),
            Some(other) => {
                return Err(format!(
                    "Unknown rule: '{other}'. Expected 'tenhou' or 'mjsoul'"
                ));
            }
        };
        let file = File::open(path).map_err(|e| format!("Failed to open file: {e}"))?;
        let mut buf_reader = BufReader::new(file);
        let is_gzip = {
            let buf = buf_reader
                .fill_buf()
                .map_err(|e| format!("Failed to peek file: {e}"))?;
            buf.len() >= 2 && buf[0] == 0x1f && buf[1] == 0x8b
        };
        let mut reader: Box<dyn BufRead> = if is_gzip {
            Box::new(BufReader::new(
                MultiGzDecoder::new(buf_reader).take(MAX_LEGACY_REPLAY_BYTES + 1),
            ))
        } else {
            Box::new(BufReader::new(buf_reader.take(MAX_LEGACY_REPLAY_BYTES + 1)))
        };

        let mut rounds = Vec::new();
        let mut builder: Option<KyokuBuilder> = None;
        let mut total_bytes: u64 = 0;
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("Read error: {e}"))?;
            if n == 0 {
                break;
            }
            total_bytes = total_bytes.saturating_add(n as u64);
            if total_bytes > MAX_LEGACY_REPLAY_BYTES {
                return Err(format!(
                    "MJAI replay exceeds maximum size limit ({MAX_LEGACY_REPLAY_BYTES} bytes)"
                ));
            }
            if line.trim().is_empty() {
                continue;
            }
            let event: MjaiEvent =
                serde_json::from_str(&line).map_err(|e| format!("Parse error: {e}"))?;
            match event {
                MjaiEvent::StartKyoku {
                    bakaze,
                    kyoku,
                    honba,
                    kyoutaku,
                    scores,
                    dora_marker,
                    tehais,
                    ..
                } => {
                    if let Some(b) = builder.take() {
                        rounds.push(b.build());
                    }
                    if (scores.len() != 3 && scores.len() != 4) || tehais.len() != scores.len() {
                        return Err(format!(
                            "unsupported player count in MJAI start_kyoku: scores={}, tehais={} (expected 3 or 4)",
                            scores.len(),
                            tehais.len()
                        ));
                    }
                    builder = Some(KyokuBuilder::new(
                        bakaze,
                        kyoku,
                        honba,
                        kyoutaku,
                        scores,
                        dora_marker,
                        tehais,
                        game_rule,
                    ));
                }
                MjaiEvent::EndKyoku => {
                    if let Some(b) = builder.take() {
                        rounds.push(b.build());
                    }
                }
                MjaiEvent::EndGame { deltas, scores } => {
                    if let Some(b) = builder.take() {
                        rounds.push(b.build());
                    }
                    if let Some(last) = rounds.last_mut() {
                        if let Some(sc) = scores {
                            last.end_scores = sc;
                        } else if let Some(ds) = deltas {
                            for (dst, d) in last.end_scores.iter_mut().zip(ds.iter()) {
                                *dst = dst.saturating_add(*d);
                            }
                        }
                    }
                }
                _ => {
                    if let Some(ref mut b) = builder {
                        Self::process_event(b, event);
                    }
                }
            }
        }
        if let Some(b) = builder.take() {
            rounds.push(b.build());
        }
        for i in 0..rounds.len().saturating_sub(1) {
            rounds[i].end_scores = rounds[i + 1].scores.clone();
        }
        Ok(Self { rounds })
    }

    pub fn num_rounds(&self) -> usize {
        self.rounds.len()
    }

    fn process_event(builder: &mut KyokuBuilder, event: MjaiEvent) {
        if !matches!(event, MjaiEvent::Hora { .. }) {
            builder.flush_pending_hule();
        }
        let np = builder.scores.len();
        match event {
            MjaiEvent::Tsumo { actor, pai } => {
                if actor >= np {
                    return;
                }
                builder.actions.push(LogAction::DealTile {
                    seat: actor,
                    tile: parse_mjai_tile(&pai),
                    doras: None,
                    left_tile_count: None,
                });
                if builder.left_tile_count > 0 {
                    builder.left_tile_count -= 1;
                }
            }
            MjaiEvent::Dahai { actor, pai, .. } => {
                if actor >= np {
                    return;
                }
                let tile = parse_mjai_tile(&pai);
                let is_liqi = builder.liqi_flags[actor];
                let is_wliqi = is_liqi && builder.first_discard[actor] && !builder.has_calls;
                if is_wliqi {
                    builder.wliqi_flags[actor] = true;
                }
                builder.actions.push(LogAction::DiscardTile {
                    seat: actor,
                    tile,
                    is_liqi,
                    is_wliqi,
                    doras: None,
                });
                builder.first_discard[actor] = false;
                if is_liqi {
                    builder.liqi_flags[actor] = false;
                }
            }
            MjaiEvent::Reach { actor } => {
                if actor < np {
                    builder.liqi_flags[actor] = true;
                    builder.reached[actor] = true;
                }
            }
            MjaiEvent::ReachAccepted { actor } => {
                if actor < np {
                    builder.reach_accepted[actor] = true;
                }
            }
            MjaiEvent::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                builder.has_calls = true;
                let mut tiles = vec![parse_mjai_tile(&pai)];
                let mut froms = vec![target];
                for c in &consumed {
                    tiles.push(parse_mjai_tile(c));
                    froms.push(actor);
                }
                builder.actions.push(LogAction::ChiPengGang {
                    seat: actor,
                    meld_type: MeldType::Chi,
                    tiles,
                    froms,
                });
            }
            MjaiEvent::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                builder.has_calls = true;
                let mut tiles = vec![parse_mjai_tile(&pai)];
                let mut froms = vec![target];
                for c in &consumed {
                    tiles.push(parse_mjai_tile(c));
                    froms.push(actor);
                }
                builder.actions.push(LogAction::ChiPengGang {
                    seat: actor,
                    meld_type: MeldType::Pon,
                    tiles,
                    froms,
                });
            }
            MjaiEvent::Kan {
                actor,
                target,
                pai,
                consumed,
            } => {
                builder.has_calls = true;
                let mut tiles = vec![parse_mjai_tile(&pai)];
                let mut froms = vec![target];
                for c in &consumed {
                    tiles.push(parse_mjai_tile(c));
                    froms.push(actor);
                }
                builder.actions.push(LogAction::ChiPengGang {
                    seat: actor,
                    meld_type: MeldType::Daiminkan,
                    tiles,
                    froms,
                });
            }
            MjaiEvent::Ankan { actor, consumed } => {
                builder.has_calls = true;
                let tiles: Vec<u8> = consumed.iter().map(|s| parse_mjai_tile(s)).collect();
                let tile_raw_id = tiles.first().map_or(0, |&t| t / 4);
                builder.actions.push(LogAction::AnGangAddGang {
                    seat: actor,
                    meld_type: MeldType::Ankan,
                    tiles,
                    tile_raw_id,
                    doras: None,
                });
            }
            MjaiEvent::Kakan { actor, pai } => {
                builder.has_calls = true;
                let tile = parse_mjai_tile(&pai);
                builder.actions.push(LogAction::AnGangAddGang {
                    seat: actor,
                    meld_type: MeldType::Kakan,
                    tiles: vec![tile],
                    tile_raw_id: tile / 4,
                    doras: None,
                });
            }
            MjaiEvent::Dora { dora_marker } => {
                let marker = parse_mjai_tile(&dora_marker);
                builder.doras.push(marker);
                builder.actions.push(LogAction::Dora {
                    dora_marker: marker,
                });
            }
            MjaiEvent::Hora {
                actor,
                target,
                pai,
                uradora_markers,
                fu,
                han,
                scores,
                delta,
                ..
            } => {
                let hu_tile_id = if let Some(p) = pai {
                    parse_mjai_tile(&p)
                } else if let Some(last_action) = builder.actions.last() {
                    match last_action {
                        LogAction::DealTile { tile, .. } | LogAction::DiscardTile { tile, .. } => {
                            *tile
                        }
                        LogAction::AnGangAddGang { tiles, .. } => {
                            tiles.first().copied().unwrap_or(0)
                        }
                        _ => 0,
                    }
                } else {
                    0
                };
                let mut hule_data = HuleData {
                    seat: actor,
                    hu_tile: hu_tile_id,
                    zimo: actor == target,
                    count: han.unwrap_or(0),
                    fu: fu.unwrap_or(0),
                    fans: Vec::new(),
                    li_doras: None,
                    yiman: false,
                    point_rong: 0,
                    point_zimo_qin: 0,
                    point_zimo_xian: 0,
                };
                if let Some(uras) = uradora_markers {
                    let ud: Vec<u8> = uras.iter().map(|s| parse_mjai_tile(s)).collect();
                    builder.ura_doras = ud.clone();
                    hule_data.li_doras = Some(ud);
                }
                if let Some(s) = scores {
                    builder.end_scores = s;
                } else if let Some(d) = delta {
                    let is_first_hora = builder.pending_hule.is_empty();
                    for (i, val) in d.iter().enumerate() {
                        if i < builder.end_scores.len() {
                            if is_first_hora {
                                let riichi_cost = if builder.reach_accepted[i] { 1000 } else { 0 };
                                builder.end_scores[i] = builder.scores[i]
                                    .saturating_add(*val)
                                    .saturating_sub(riichi_cost);
                            } else {
                                builder.end_scores[i] = builder.end_scores[i].saturating_add(*val);
                            }
                        }
                    }
                }
                builder.pending_hule.push(hule_data);
            }
            MjaiEvent::Kita { actor } => {
                builder.actions.push(LogAction::BaBei {
                    seat: actor,
                    moqie: false,
                });
            }
            MjaiEvent::Ryukyoku { delta, scores, .. } => {
                if let Some(s) = scores {
                    builder.end_scores = s;
                } else if let Some(d) = delta {
                    for (i, val) in d.iter().enumerate() {
                        if i < builder.end_scores.len() {
                            let riichi_cost = if builder.reach_accepted[i] { 1000 } else { 0 };
                            builder.end_scores[i] = builder.scores[i]
                                .saturating_add(*val)
                                .saturating_sub(riichi_cost);
                        }
                    }
                }
                builder.actions.push(LogAction::NoTile);
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// MjSoulReplay
// ---------------------------------------------------------------------------

#[derive(Deserialize, Serialize, Clone, Debug)]
#[serde(tag = "name", content = "data")]
pub enum RawAction {
    #[serde(rename = "NewRound")]
    NewRound {
        scores: Vec<i32>,
        doras: Option<Vec<String>>,
        dora_indicators: Option<Vec<String>>,
        dora_marker: Option<String>,
        tiles0: Vec<String>,
        tiles1: Vec<String>,
        tiles2: Vec<String>,
        #[serde(default)]
        tiles3: Vec<String>,
        chang: u8,
        ju: u8,
        ben: Option<u8>,
        honba: Option<u8>,
        liqibang: u8,
        left_tile_count: Option<u8>,
        ura_doras: Option<Vec<String>>,
        paishan: Option<String>,
    },
    #[serde(rename = "DiscardTile")]
    DiscardTile {
        seat: usize,
        tile: String,
        #[serde(default)]
        is_liqi: bool,
        #[serde(default)]
        is_wliqi: bool,
        #[serde(default)]
        doras: Vec<String>,
    },
    #[serde(rename = "DealTile")]
    DealTile {
        seat: usize,
        tile: String,
        #[serde(default)]
        doras: Vec<String>,
        dora_marker: Option<String>,
        left_tile_count: Option<u8>,
    },
    #[serde(rename = "ChiPengGang")]
    ChiPengGang {
        seat: usize,
        #[serde(rename = "type")]
        meld_type: u64,
        tiles: Vec<String>,
        froms: Vec<usize>,
    },
    #[serde(rename = "AnGangAddGang")]
    AnGangAddGang {
        seat: usize,
        #[serde(rename = "type")]
        meld_type: u64,
        tiles: String,
    },
    #[serde(rename = "Hule")]
    Hule { hules: Vec<HuleDataRaw> },
    #[serde(rename = "dora")]
    Dora { dora_marker: String },
    #[serde(rename = "NoTile")]
    NoTile {},
    #[serde(rename = "BaBei")]
    BaBei {
        seat: usize,
        #[serde(default)]
        moqie: bool,
        #[serde(default)]
        doras: Vec<String>,
    },
    #[serde(rename = "LiuJu")]
    LiuJu {
        #[serde(rename = "type", default)]
        lj_type: u8,
        #[serde(default)]
        seat: usize,
        #[serde(default)]
        tiles: Vec<String>,
    },
    #[serde(other)]
    Other,
}

#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct HuleDataRaw {
    pub seat: usize,
    pub hu_tile: String,
    pub zimo: bool,
    pub count: u32,
    pub fu: u32,
    pub fans: Vec<FanRaw>,
    pub hand: Vec<String>,
    pub ura_dora_indicators: Option<Vec<String>>,
    pub li_doras: Option<Vec<String>>,
    pub yiman: bool,
    pub point_rong: u32,
    pub point_zimo_qin: u32,
    pub point_zimo_xian: u32,
}

#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct FanRaw {
    pub id: u32,
    #[serde(default)]
    pub val: u32,
}

#[derive(Deserialize, Serialize)]
pub struct GameLog {
    pub rounds: Vec<Vec<RawAction>>,
}

#[derive(Clone, Debug)]
pub struct MjSoulReplay {
    pub rounds: Vec<LogKyoku>,
}

impl MjSoulReplay {
    fn validate_kyoku(kyoku: &LogKyoku) -> Result<(), String> {
        let np = kyoku.hands.len();
        if (np != 3 && np != 4) || kyoku.scores.len() != np {
            return Err(format!(
                "invalid MjSoul round player count: hands={np}, scores={}",
                kyoku.scores.len()
            ));
        }
        for action in kyoku.actions.iter() {
            match action {
                LogAction::DiscardTile { seat, .. }
                | LogAction::DealTile { seat, .. }
                | LogAction::BaBei { seat, .. }
                | LogAction::AnGangAddGang { seat, .. }
                | LogAction::LiuJu { seat, .. }
                    if *seat >= np =>
                {
                    return Err(format!("invalid MjSoul action seat {seat} for {np}P round"));
                }
                LogAction::ChiPengGang { seat, froms, .. }
                    if *seat >= np || froms.iter().any(|&f| f >= np) =>
                {
                    return Err(format!("invalid MjSoul meld seat for {np}P round"));
                }
                LogAction::Hule { hules } if hules.iter().any(|h| h.seat >= np) => {
                    return Err(format!("invalid MjSoul Hule seat for {np}P round"));
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub fn from_json(path: &str) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Failed to open file: {e}"))?;
        let reader = BufReader::with_capacity(65536, file);
        let mut decoder = MultiGzDecoder::new(reader).take(MAX_LEGACY_REPLAY_BYTES + 1);
        let mut buffer = Vec::with_capacity(128 * 1024);
        decoder
            .read_to_end(&mut buffer)
            .map_err(|e| format!("Failed to decompress: {e}"))?;
        if buffer.len() as u64 > MAX_LEGACY_REPLAY_BYTES {
            return Err(format!(
                "MjSoul replay exceeds maximum size limit ({MAX_LEGACY_REPLAY_BYTES} bytes)"
            ));
        }
        let log: GameLog =
            serde_json::from_slice(&buffer).map_err(|e| format!("Failed to parse JSON: {e}"))?;
        let mut rounds = Vec::with_capacity(log.rounds.len());
        for r_raw in log.rounds {
            let kyoku = Self::kyoku_from_raw_actions(r_raw);
            Self::validate_kyoku(&kyoku)?;
            rounds.push(kyoku);
        }
        for i in 0..rounds.len().saturating_sub(1) {
            rounds[i].end_scores = rounds[i + 1].scores.clone();
        }
        Ok(Self { rounds })
    }

    pub fn from_json_value(v: Value) -> Result<Self, String> {
        let rounds_raw: Vec<Vec<RawAction>> = if let Some(obj) = v.as_object() {
            if let Some(data) = obj.get("data") {
                serde_json::from_value(data.clone())
                    .map_err(|e| format!("Failed to parse rounds: {e}"))?
            } else {
                return Err("Invalid dict format: missing 'data'".to_owned());
            }
        } else if v.is_array() {
            serde_json::from_value(v).map_err(|e| format!("Failed to parse rounds list: {e}"))?
        } else {
            return Err("Invalid input format: expected dict or list".to_owned());
        };

        let rule = GameRule::default_mjsoul();
        let mut rounds = Vec::with_capacity(rounds_raw.len());
        for r_raw in rounds_raw {
            let mut kyoku = Self::kyoku_from_raw_actions(r_raw);
            Self::validate_kyoku(&kyoku)?;
            kyoku.rule = rule;
            rounds.push(kyoku);
        }
        for i in 0..rounds.len().saturating_sub(1) {
            rounds[i].end_scores = rounds[i + 1].scores.clone();
        }

        for r in &rounds {
            if r.scores.len() != 3 && r.scores.len() != 4 {
                return Err(format!(
                    "unsupported player count in MjSoul replay: {} (expected 3 or 4)",
                    r.scores.len()
                ));
            }
        }
        let is_3p = rounds.first().is_some_and(|r| r.scores.len() == 3);
        let game_end_scores = if let Some(last) = rounds.last_mut() {
            let bakaze = match last.chang {
                0 => Wind::East,
                1 => Wind::South,
                2 => Wind::West,
                3 => Wind::North,
                _ => Wind::East,
            } as u8;
            if is_3p {
                let mut state = GameState3P::new(0, false, None, 0, last.rule);
                let initial_scores: [i32; 3] = last.scores.clone().try_into().unwrap_or([35000; 3]);
                let oya = last.ju % 3;
                state._initialize_round(
                    oya,
                    bakaze,
                    last.ben,
                    u32::from(last.liqibang),
                    None,
                    Some(initial_scores.to_vec()),
                );
                for (i, hand) in last.hands.iter().enumerate() {
                    if i < state.players.len() {
                        state.players[i].hand = hand.clone();
                        state.players[i].hand.sort();
                        state.players[i].sync_cache();
                    }
                }
                for action in last.actions.iter() {
                    state.apply_log_action(action);
                }
                last.end_scores = state.players.iter().map(|p| p.score).collect();
                Some(last.end_scores.clone())
            } else {
                let mut state = GameState::new(0, false, None, 0, last.rule);
                let initial_scores: [i32; 4] = last.scores.clone().try_into().unwrap_or([25000; 4]);
                let oya = last.ju % 4;
                state._initialize_round(
                    oya,
                    bakaze,
                    last.ben,
                    u32::from(last.liqibang),
                    None,
                    Some(initial_scores.to_vec()),
                );
                for (i, hand) in last.hands.iter().enumerate() {
                    if i < state.players.len() {
                        state.players[i].hand = hand.clone();
                        state.players[i].hand.sort();
                        state.players[i].sync_cache();
                    }
                }
                for action in last.actions.iter() {
                    state.apply_log_action(action);
                }
                last.end_scores = state.players.iter().map(|p| p.score).collect();
                Some(last.end_scores.clone())
            }
        } else {
            None
        };

        if let Some(ges) = game_end_scores {
            for r in &mut rounds {
                r.game_end_scores = Some(ges.clone());
            }
        }
        Ok(Self { rounds })
    }

    pub fn num_rounds(&self) -> usize {
        self.rounds.len()
    }

    pub fn verify(&self) -> (usize, usize) {
        let mut total_agari = 0;
        let mut total_mismatches = 0;
        let ignored = [31u32, 32, 33];
        for kyoku in &self.rounds {
            for ctx in WinResultContextIterator::new(kyoku.clone()) {
                total_agari += 1;
                let sim_han = ctx.actual.han;
                let sim_fu = ctx.actual.fu;
                let sim_yaku = &ctx.actual.yaku;
                let exp_han = ctx.expected_han;
                let exp_fu = ctx.expected_fu;
                let exp_yaku = &ctx.expected_yaku;

                let mut sim_filtered: Vec<u32> = sim_yaku
                    .iter()
                    .copied()
                    .filter(|y| !ignored.contains(y))
                    .collect();
                let mut exp_filtered: Vec<u32> = exp_yaku
                    .iter()
                    .copied()
                    .filter(|y| !ignored.contains(y))
                    .collect();
                let mut normalized_exp_han = exp_han;
                let is_yakuman = exp_yaku.iter().any(|&y| (35..51).contains(&y));
                if is_yakuman && exp_han < 13 {
                    normalized_exp_han = exp_han * 13;
                }
                sim_filtered.sort();
                exp_filtered.sort();
                let mut mismatch = false;
                if sim_filtered != exp_filtered {
                    mismatch = true;
                } else {
                    let sim_ignored =
                        sim_yaku.iter().filter(|y| ignored.contains(y)).count() as i32;
                    let exp_ignored =
                        exp_yaku.iter().filter(|y| ignored.contains(y)).count() as i32;
                    let expected_sim_han = normalized_exp_han as i32 - exp_ignored + sim_ignored;
                    if normalized_exp_han < 13 && sim_han as i32 != expected_sim_han {
                        if sim_han != normalized_exp_han {
                            mismatch = true;
                        }
                    } else if (sim_han >= 13) != (normalized_exp_han >= 13) {
                        mismatch = true;
                    }
                    if !mismatch && normalized_exp_han < 13 && sim_fu != exp_fu {
                        mismatch = true;
                    }
                }
                if mismatch {
                    total_mismatches += 1;
                }
            }
        }
        (total_agari, total_mismatches)
    }

    fn kyoku_from_raw_actions(raw_actions: Vec<RawAction>) -> LogKyoku {
        let mut scores = Vec::new();
        let mut doras = Vec::new();
        let mut hands = vec![Vec::new(); 4];
        let mut chang = 0;
        let mut ju = 0;
        let mut ben = 0;
        let mut liqibang = 0;
        let mut left_tile_count = 70;
        let mut ura_doras = Vec::new();
        let mut paishan = None;

        if let Some(RawAction::NewRound {
            scores: s,
            doras: d_opt,
            dora_indicators,
            dora_marker,
            tiles0,
            tiles1,
            tiles2,
            tiles3,
            chang: c,
            ju: j,
            ben: b,
            honba,
            liqibang: l,
            left_tile_count: lc,
            ura_doras: ud,
            paishan: p,
        }) = raw_actions.first()
        {
            scores = s.clone();
            if let Some(da) = dora_indicators.as_ref().or(d_opt.as_ref()) {
                for v in da {
                    doras.push(TileConverter::parse_tile_136(v));
                }
            } else if let Some(dm) = dora_marker {
                doras.push(TileConverter::parse_tile_136(dm));
            }
            hands = vec![
                tiles0
                    .iter()
                    .map(|v| TileConverter::parse_tile_136(v))
                    .collect(),
                tiles1
                    .iter()
                    .map(|v| TileConverter::parse_tile_136(v))
                    .collect(),
                tiles2
                    .iter()
                    .map(|v| TileConverter::parse_tile_136(v))
                    .collect(),
            ];
            if !tiles3.is_empty() {
                hands.push(
                    tiles3
                        .iter()
                        .map(|v| TileConverter::parse_tile_136(v))
                        .collect(),
                );
            }
            chang = *c;
            ju = *j;
            ben = b.or(*honba).unwrap_or(0);
            liqibang = *l;
            left_tile_count = lc.unwrap_or(70);
            if let Some(uda) = ud {
                ura_doras = uda
                    .iter()
                    .map(|v| TileConverter::parse_tile_136(v))
                    .collect();
            }
            paishan = p.clone();
        }

        let actions: Vec<LogAction> = raw_actions
            .into_iter()
            .map(Self::parse_raw_action)
            .collect();
        let end_scores = scores.clone();
        let mut wliqi = vec![false; 4];
        for action in &actions {
            if let LogAction::DiscardTile { seat, is_wliqi, .. } = action
                && *is_wliqi
                && *seat < wliqi.len()
            {
                wliqi[*seat] = true;
            }
        }
        LogKyoku {
            scores,
            end_scores,
            doras,
            ura_doras,
            hands,
            chang,
            ju,
            ben,
            liqibang,
            left_tile_count,
            wliqi,
            paishan,
            actions: Arc::from(actions),
            rule: GameRule::default_mjsoul(),
            game_end_scores: None,
        }
    }

    fn parse_raw_action(ma: RawAction) -> LogAction {
        match ma {
            RawAction::DiscardTile {
                seat,
                tile,
                is_liqi,
                is_wliqi,
                doras,
            } => LogAction::DiscardTile {
                seat,
                tile: TileConverter::parse_tile_136(&tile),
                is_liqi,
                is_wliqi,
                doras: if doras.is_empty() {
                    None
                } else {
                    Some(
                        doras
                            .iter()
                            .map(|v| TileConverter::parse_tile_136(v))
                            .collect(),
                    )
                },
            },
            RawAction::DealTile {
                seat,
                tile,
                doras,
                dora_marker,
                left_tile_count,
            } => {
                let mut d_res = if doras.is_empty() {
                    None
                } else {
                    Some(
                        doras
                            .iter()
                            .map(|v| TileConverter::parse_tile_136(v))
                            .collect(),
                    )
                };
                if d_res.is_none()
                    && let Some(dm) = dora_marker
                {
                    d_res = Some(vec![TileConverter::parse_tile_136(&dm)]);
                }
                LogAction::DealTile {
                    seat,
                    tile: TileConverter::parse_tile_136(&tile),
                    doras: d_res,
                    left_tile_count,
                }
            }
            RawAction::ChiPengGang {
                seat,
                meld_type,
                tiles,
                froms,
            } => {
                let m_type = match meld_type {
                    0 => MeldType::Chi,
                    1 => MeldType::Pon,
                    2 => MeldType::Daiminkan,
                    3 => MeldType::Ankan,
                    _ => MeldType::Chi,
                };
                LogAction::ChiPengGang {
                    seat,
                    meld_type: m_type,
                    tiles: tiles
                        .iter()
                        .map(|v| TileConverter::parse_tile_136(v))
                        .collect(),
                    froms,
                }
            }
            RawAction::AnGangAddGang {
                seat,
                meld_type,
                tiles,
            } => {
                let m_type = if meld_type == 3 {
                    MeldType::Ankan
                } else {
                    MeldType::Kakan
                };
                let tile_raw_id = TileConverter::parse_tile_34(&tiles).0;
                LogAction::AnGangAddGang {
                    seat,
                    meld_type: m_type,
                    tiles: vec![TileConverter::parse_tile_136(&tiles)],
                    tile_raw_id,
                    doras: None,
                }
            }
            RawAction::Hule { hules } => {
                let hules_typed = hules
                    .into_iter()
                    .map(|h| HuleData {
                        seat: h.seat,
                        hu_tile: TileConverter::parse_tile_136(&h.hu_tile),
                        zimo: h.zimo,
                        count: h.count,
                        fu: h.fu,
                        fans: h.fans.iter().filter(|f| f.val > 0).map(|f| f.id).collect(),
                        li_doras: h
                            .ura_dora_indicators
                            .or(h.li_doras)
                            .map(|a| a.iter().map(|v| TileConverter::parse_tile_136(v)).collect()),
                        yiman: h.yiman,
                        point_rong: h.point_rong,
                        point_zimo_qin: h.point_zimo_qin,
                        point_zimo_xian: h.point_zimo_xian,
                    })
                    .collect();
                LogAction::Hule { hules: hules_typed }
            }
            RawAction::Dora { dora_marker } => LogAction::Dora {
                dora_marker: TileConverter::parse_tile_136(&dora_marker),
            },
            RawAction::NoTile {} => LogAction::NoTile,
            RawAction::BaBei { seat, moqie, .. } => LogAction::BaBei { seat, moqie },
            RawAction::LiuJu {
                lj_type,
                seat,
                tiles,
            } => LogAction::LiuJu {
                lj_type,
                seat,
                tiles: tiles
                    .iter()
                    .map(|v| TileConverter::parse_tile_136(v))
                    .collect(),
            },
            RawAction::Other | RawAction::NewRound { .. } => LogAction::Other("Other".to_owned()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_converter_rejects_zero_honor_tile() {
        assert_eq!(TileConverter::parse_tile("0z"), (0, false));
        assert_eq!(TileConverter::parse_tile("0m"), (4, true));
        assert_eq!(TileConverter::parse_tile("0p"), (13, true));
        assert_eq!(TileConverter::parse_tile("0s"), (22, true));
    }

    #[test]
    fn win_result_context_handles_wliqi_without_liqi_rinshan_and_large_ju() {
        let kyoku = LogKyoku {
            scores: vec![35000, 35000, 35000],
            doras: vec![108],
            ura_doras: vec![112],
            hands: vec![
                vec![36, 40, 44, 48, 53, 56, 60, 64, 68, 72, 76, 80, 32, 124],
                vec![37; 13],
                vec![38; 13],
            ],
            chang: 0,
            ju: 7, // > num_players; must reduce modulo 3 instead of underflowing
            ben: 0,
            liqibang: 0,
            left_tile_count: 10,
            end_scores: vec![35000, 35000, 35000],
            wliqi: vec![true, false, false, false],
            paishan: None,
            actions: Arc::from(vec![
                LogAction::DiscardTile {
                    seat: 0,
                    tile: 124,
                    is_liqi: false,
                    is_wliqi: true,
                    doras: None,
                },
                LogAction::DealTile {
                    seat: 0,
                    tile: 120,
                    doras: None,
                    left_tile_count: Some(9),
                },
                LogAction::BaBei {
                    seat: 0,
                    moqie: true,
                },
                LogAction::DealTile {
                    seat: 0,
                    tile: 33,
                    doras: None,
                    left_tile_count: Some(8),
                },
                LogAction::Hule {
                    hules: vec![HuleData {
                        seat: 0,
                        hu_tile: 33,
                        zimo: true,
                        count: 4,
                        fu: 30,
                        fans: vec![],
                        li_doras: Some(vec![112]),
                        yiman: false,
                        point_rong: 0,
                        point_zimo_qin: 0,
                        point_zimo_xian: 0,
                    }],
                },
            ]),
            rule: GameRule::default_sanma_tenhou(),
            game_end_scores: None,
        };
        let mut iter = WinResultContextIterator::new(kyoku);
        let ctx = iter.do_next().expect("expected win result context");
        assert!(ctx.conditions.riichi);
        assert!(ctx.conditions.double_riichi);
        assert!(ctx.conditions.rinshan);
        assert!(ctx.conditions.is_sanma);
        assert_eq!(ctx.conditions.num_players, 3);
        assert_eq!(ctx.ura_indicators, vec![112]);
        assert!(ctx.actual.is_win);
    }

    #[test]
    fn mjsoul_from_json_value_rejects_out_of_bounds_discard_seat_in_3p() {
        let val = serde_json::json!([[
            {
                "name": "NewRound",
                "data": {
                    "scores": [35000, 35000, 35000],
                    "tiles0": ["1p","2p","3p","4p","5p","6p","7p","8p","9p","1s","2s","3s","9m"],
                    "tiles1": ["1p","2p","3p","4p","5p","6p","7p","8p","9p","1s","2s","3s","9m"],
                    "tiles2": ["1p","2p","3p","4p","5p","6p","7p","8p","9p","1s","2s","3s","9m"],
                    "chang": 0,
                    "ju": 0,
                    "liqibang": 0
                }
            },
            {
                "name": "DiscardTile",
                "data": { "seat": 3, "tile": "9m" }
            }
        ]]);
        assert!(MjSoulReplay::from_json_value(val).is_err());
    }

    #[test]
    fn decode_paishan_wall_rejects_garbage_and_short_inputs() {
        assert_eq!(decode_paishan_wall("not_hex", 136), None);
        assert_eq!(decode_paishan_wall("0102", 136), None);
        assert_eq!(parse_paishan("not_hex", 136), None);
        assert_eq!(parse_paishan("0102", 136), None);
        assert_eq!(parse_paishan(&"1m".repeat(136), 136), None);
        let valid_4p: String = (0..136u8).map(TileConverter::to_string).collect();
        let wall_4p = decode_paishan_wall(&valid_4p, 136).expect("valid 4P paishan");
        assert_eq!(wall_4p.len(), 136);
        assert_eq!(decode_paishan_wall(&valid_4p, 108), None);
        let valid_3p: String = (0..4u8)
            .chain(32..136u8)
            .map(TileConverter::to_string)
            .collect();
        let wall_3p = decode_paishan_wall(&valid_3p, 108).expect("valid 3P paishan");
        assert_eq!(wall_3p.len(), 108);
    }
}
