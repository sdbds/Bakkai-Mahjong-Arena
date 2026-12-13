//! Rayon-parallel vectorized Mahjong environment supporting 4P & 3P, arbitrary `GameRule`,
//! fixed-seed paired evaluation (`stop_on_done`), optional fused Riichi+Discard, zero-JSON
//! `OnlineV5Tracker` feature batching, lazy per-seat MJAI delta rendering, and `MatchKyokuStats`.

use std::collections::HashMap;

use arena_engine::event::EngineEvent;
use arena_engine::state_3p::legal_actions::GameState3PLegalActions;
use arena_engine::state_4p::legal_actions::GameStateLegalActions;
use arena_engine::variant::GameStateVariant;
use arena_lut::action::{
    ACTION_SPACE_3P, ACTION_SPACE_3P_AKA, ACTION_SPACE_4P, Action, ActionEncoder, ActionType, Phase,
};
use arena_lut::lut::luts;
use arena_lut::rule::GameRule;
use arena_obs::mjai_select::{ParsedMjai, select_action as select_mjai_action};
use arena_obs::v5_tracker::{OnlineV5Tracker, V5DecisionPayload, V5Features};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

fn action_matches_legal(submitted: &Action, legal: &Action, seat: u8) -> bool {
    if submitted.action_type != legal.action_type || submitted.tile != legal.tile {
        return false;
    }
    if submitted.actor.is_some() && submitted.actor != Some(seat) {
        return false;
    }
    if submitted.consume_tiles.len() != legal.consume_tiles.len() {
        return false;
    }
    if submitted.consume_tiles == legal.consume_tiles {
        return true;
    }
    let mut s = submitted.consume_tiles.clone();
    let mut l = legal.consume_tiles.clone();
    s.sort_unstable();
    l.sort_unstable();
    s == l
}

pub const MAX_PLAYERS: usize = 4;
pub const MAX_MELDS: usize = 4;
pub const MELD_STRIDE: usize = 5;
pub const MAX_DISCARDS: usize = 28;
pub const MAX_DORA: usize = 5;
pub const MAX_KITA: usize = 4;
pub const MAX_CONCEALED: usize = 14;
pub const FUSED_RIICHI_SLOTS: usize = 37;
pub const MAX_ACTION_SPACE: usize = ACTION_SPACE_4P + FUSED_RIICHI_SLOTS;

const _: () = assert!(ACTION_SPACE_3P_AKA + FUSED_RIICHI_SLOTS <= MAX_ACTION_SPACE);

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ArenaEnvConfig {
    /// `0=4p-single, 1=4p-east, 2=4p-south, 3=3p-single, 4=3p-east, 5=3p-south`.
    pub game_mode: u8,
    pub rule: GameRule,
    /// Auto-advance seats that only have 1 legal action (e.g. forced post-riichi tsumogiri).
    pub skip_single_action: bool,
    /// Automatically take legal Tsumo / Ron wins when available.
    pub auto_win: bool,
    /// Render MJAI event log onto `FinishedMatch` (`false` avoids string allocation at match end).
    pub record_mjai_log: bool,
    /// Map red-five discards to distinct discrete action slots (`34..=36` in 4P, `60..=61` in 3P).
    #[serde(default)]
    pub preserve_aka_actions: bool,
    /// When `true`, completed envs stay finished instead of auto-resetting (for fixed-seed paired eval).
    #[serde(default)]
    pub stop_on_done: bool,
    /// When `true`, replace 2-step `Riichi -> Discard` with 1-step fused slots `[base..base+37]`.
    #[serde(default)]
    pub fuse_riichi_discard: bool,
    /// Maintain per-seat zero-JSON `OnlineV5Tracker` instances directly fed from `EngineEvent`s (4P).
    #[serde(default)]
    pub enable_v5_tracker: bool,
    /// Keep typed `EngineEvent` log inside `FinishedMatch` (zero JSON).
    #[serde(default)]
    pub record_events: bool,
    /// Track incremental per-kyoku statistics (`MatchKyokuStats`) on every finished match.
    #[serde(default = "default_true")]
    pub track_kyoku_stats: bool,
}

const fn default_true() -> bool {
    true
}

impl Default for ArenaEnvConfig {
    fn default() -> Self {
        Self {
            game_mode: 2,
            rule: GameRule::default_tenhou(),
            skip_single_action: false,
            auto_win: false,
            record_mjai_log: false,
            preserve_aka_actions: false,
            stop_on_done: false,
            fuse_riichi_discard: false,
            enable_v5_tracker: false,
            record_events: false,
            track_kyoku_stats: true,
        }
    }
}

impl ArenaEnvConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.game_mode > 5 {
            return Err(format!(
                "unsupported legacy game_mode {}; expected 0..=5",
                self.game_mode
            ));
        }
        Ok(())
    }

    pub const fn num_players(&self) -> usize {
        if self.game_mode >= 3 { 3 } else { 4 }
    }

    pub const fn base_action_space(&self) -> usize {
        if self.game_mode >= 3 {
            if self.preserve_aka_actions {
                ACTION_SPACE_3P_AKA
            } else {
                ACTION_SPACE_3P
            }
        } else {
            ACTION_SPACE_4P
        }
    }

    pub const fn action_space(&self) -> usize {
        let base = self.base_action_space();
        if self.fuse_riichi_discard {
            base + FUSED_RIICHI_SLOTS
        } else {
            base
        }
    }

    #[inline]
    pub(crate) const fn needs_event_log(&self) -> bool {
        self.record_mjai_log
            || self.record_events
            || self.enable_v5_tracker
            || self.track_kyoku_stats
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingSeat {
    pub env: u32,
    pub seat: u8,
}

/// Comprehensive per-seat kyoku & avoidance statistics computed directly from typed `EngineEvent`s.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatchKyokuStats {
    pub kyokus: [u32; 4],
    pub riichi: [u32; 4],
    pub furo: [u32; 4],
    pub wins: [u32; 4],
    pub dealins: [u32; 4],
    pub furo_wins: [u32; 4],
    pub mangan_dealins: [u32; 4],
    pub win_pts_sum: [i64; 4],
    pub win_pts_cnt: [u32; 4],
    pub dealin_pts_sum: [i64; 4],
    pub dealin_pts_cnt: [u32; 4],
    pub south_mid_kyokus: [u32; 4],
    pub south_mid_dealins: [u32; 4],
    pub south_4th_kyokus: [u32; 4],
    pub south_4th_wins: [u32; 4],
    pub south_4th_dealins: [u32; 4],
    pub zero_win: [bool; 4],
}

#[derive(Clone, Debug, Default)]
struct MatchStatsAccumulator {
    stats: MatchKyokuStats,
    cursor: usize,
    in_hand: bool,
    is_south: bool,
    num_players: usize,
    start_ranks: [u8; 4],
    riichi_in_hand: [bool; 4],
    furo_in_hand: [bool; 4],
    win_in_hand: [bool; 4],
    di_in_hand: [bool; 4],
    mangan_di_in_hand: [bool; 4],
}

impl MatchStatsAccumulator {
    fn new(num_players: usize) -> Self {
        Self {
            num_players,
            ..Default::default()
        }
    }

    fn flush_hand(&mut self) {
        if !self.in_hand {
            return;
        }
        let np = self.num_players.min(4);
        for s in 0..np {
            self.stats.kyokus[s] += 1;
            if self.riichi_in_hand[s] {
                self.stats.riichi[s] += 1;
            }
            if self.furo_in_hand[s] {
                self.stats.furo[s] += 1;
            }
            if self.furo_in_hand[s] && self.win_in_hand[s] {
                self.stats.furo_wins[s] += 1;
            }
            if self.mangan_di_in_hand[s] {
                self.stats.mangan_dealins[s] += 1;
            }
            if self.is_south {
                let r = self.start_ranks[s];
                if r == np as u8 {
                    self.stats.south_4th_kyokus[s] += 1;
                    if self.win_in_hand[s] {
                        self.stats.south_4th_wins[s] += 1;
                    }
                    if self.di_in_hand[s] {
                        self.stats.south_4th_dealins[s] += 1;
                    }
                } else if r == 2 || r == 3 {
                    self.stats.south_mid_kyokus[s] += 1;
                    if self.di_in_hand[s] {
                        self.stats.south_mid_dealins[s] += 1;
                    }
                }
            }
        }
        self.in_hand = false;
    }

    fn ingest(&mut self, events: &[EngineEvent]) {
        if self.cursor >= events.len() {
            return;
        }
        for ev in &events[self.cursor..] {
            match ev {
                EngineEvent::StartKyoku {
                    bakaze,
                    scores,
                    num_players,
                    ..
                } => {
                    if self.in_hand {
                        self.flush_hand();
                    }
                    self.in_hand = true;
                    self.is_south = *bakaze == 1;
                    let np = (*num_players as usize).min(4);
                    self.num_players = np;
                    for s in 0..np {
                        let my = scores[s];
                        let mut rank = 1u8;
                        for (ii, &other) in scores.iter().take(np).enumerate() {
                            if other > my || (other == my && ii < s) {
                                rank += 1;
                            }
                        }
                        self.start_ranks[s] = rank;
                    }
                    self.riichi_in_hand = [false; 4];
                    self.furo_in_hand = [false; 4];
                    self.win_in_hand = [false; 4];
                    self.di_in_hand = [false; 4];
                    self.mangan_di_in_hand = [false; 4];
                }
                EngineEvent::ReachAccepted { actor } => {
                    let a = usize::from(*actor);
                    if a < 4 {
                        self.riichi_in_hand[a] = true;
                    }
                }
                EngineEvent::Chi { actor, .. }
                | EngineEvent::Pon { actor, .. }
                | EngineEvent::Daiminkan { actor, .. } => {
                    let a = usize::from(*actor);
                    if a < 4 {
                        self.furo_in_hand[a] = true;
                    }
                }
                EngineEvent::Hora {
                    actor,
                    target,
                    deltas,
                    ..
                } => {
                    let a = usize::from(*actor);
                    let tgt = usize::from(*target);
                    if a < 4 {
                        self.win_in_hand[a] = true;
                        self.stats.wins[a] += 1;
                        self.stats.win_pts_sum[a] += i64::from(deltas[a].max(0));
                        self.stats.win_pts_cnt[a] += 1;
                    }
                    if tgt < 4 && tgt != a {
                        self.di_in_hand[tgt] = true;
                        self.stats.dealins[tgt] += 1;
                        let lost = (-deltas[tgt]).max(0);
                        self.stats.dealin_pts_sum[tgt] += i64::from(lost);
                        self.stats.dealin_pts_cnt[tgt] += 1;
                        if lost >= 8000 {
                            self.mangan_di_in_hand[tgt] = true;
                        }
                    }
                }
                EngineEvent::EndKyoku => {
                    self.flush_hand();
                }
                _ => {}
            }
        }
        self.cursor = events.len();
    }

    fn finalize(mut self) -> MatchKyokuStats {
        if self.in_hand {
            self.flush_hand();
        }
        let np = self.num_players.min(4);
        for s in 0..np {
            self.stats.zero_win[s] = self.stats.wins[s] == 0;
        }
        self.stats
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinishedMatch {
    pub env: u32,
    pub game_id: u64,
    pub seed: u64,
    pub scores: Vec<i32>,
    /// 0-based final placement (`0 = 1st`).
    pub ranks: Vec<u8>,
    /// Final settlement points including return score (`oka`) + `uma` in points.
    pub payoffs_pt: Vec<i32>,
    /// Per-seat kyoku/riichi/furo/win/dealin/avoid-4th stats computed zero-JSON.
    pub stats: MatchKyokuStats,
    /// Optional lazily rendered omniscient MJAI lines (populated only when `record_mjai_log == true`).
    pub mjai_log: Vec<String>,
    /// Optional typed `EngineEvent` log (populated only when `record_events == true`).
    pub events: Vec<EngineEvent>,
}

/// Flat row-major observation batch across all waiting `(env, seat)` rows (`N` rows total).
#[derive(Clone, Debug, Default)]
pub struct ArenaBatch {
    pub num_players: usize,
    pub action_space: usize,
    pub rows: Vec<PendingSeat>,
    pub game_id: Vec<u64>,
    pub phase: Vec<u8>,
    pub round_wind: Vec<u8>,
    pub kyoku: Vec<u8>,
    pub honba: Vec<u8>,
    pub riichi_sticks: Vec<u32>,
    pub oya: Vec<u8>,
    pub wall_remaining: Vec<u8>,
    pub drawn_tile: Vec<i16>,
    pub last_discard: Vec<i16>,
    /// `[N] i8`: viewer-relative seat of last discarder (`-1` if none).
    pub last_discard_seat: Vec<i8>,
    /// `[N, 34] u8`: viewer's concealed tile counts.
    pub hand_counts: Vec<u8>,
    /// `[N, 3] u8`: viewer's concealed red 5m/5p/5s counts.
    pub hand_aka: Vec<u8>,
    /// `[N, 14] i16`: viewer's exact physical concealed 136-ids (`-1` padded).
    pub concealed_tids: Vec<i16>,
    /// `[N] i8`: viewer's current shanten (`-1..=8`) via MahJax LUT (4P or 3P).
    pub shanten: Vec<i8>,
    /// `[N, 34] bool`: viewer's 34-tile structural tenpai wait mask (when 13-tile tenpai).
    pub wait_mask: Vec<bool>,
    /// `[N, P] i32`: viewer-relative scores (`0 = viewer, 1 = shimocha, ...`).
    pub scores: Vec<i32>,
    /// `[N, P] bool`: viewer-relative riichi declaration flags.
    pub riichi_declared: Vec<bool>,
    /// `[N, P] bool`: viewer-relative double-riichi flags.
    pub double_riichi: Vec<bool>,
    /// `[N, P] bool`: viewer-relative ippatsu active flags.
    pub ippatsu: Vec<bool>,
    /// `[N] bool`: whether viewer is in 2-step post-riichi discard sub-stage.
    pub riichi_stage: Vec<bool>,
    /// `[N] bool`: viewer same-turn (doujun) furiten flag.
    pub furiten_doujun: Vec<bool>,
    /// `[N] bool`: viewer permanent post-riichi furiten flag.
    pub furiten_riichi: Vec<bool>,
    /// `[N, 34] bool`: kuikae forbidden discard tile34 mask for viewer.
    pub forbidden_discards: Vec<bool>,
    /// `[N, 34] bool`: legal Kan (Ankan/Kakan/Daiminkan) tile34 mask for viewer.
    pub kan_mask: Vec<bool>,
    /// `[N, P] u8`: viewer-relative meld counts.
    pub meld_counts: Vec<u8>,
    /// `[N, P, 4, 5] i16`: `[meld_type, t0, t1, t2, t3]` in physical 136-ids (`-1` empty).
    pub melds: Vec<i16>,
    /// `[N, P, 4] i8`: viewer-relative meld source seat (`-1` if closed/empty).
    pub meld_from_who: Vec<i8>,
    /// `[N, P, 4] bool`: whether each meld is open.
    pub meld_opened: Vec<bool>,
    /// `[N, P, 4] i16`: called physical 136-id for each meld (`-1` if none).
    pub meld_called_tile: Vec<i16>,
    /// `[N, P, 4] i16`: extracted Kita physical 136-ids (`-1` padded), viewer-relative.
    pub kita_tiles: Vec<i16>,
    /// `[N, P, 28] i16`: physical 136-ids of river discards (`-1` padded), viewer-relative.
    pub discards: Vec<i16>,
    /// `[N, P, 28] bool`: whether each river discard was tsumogiri.
    pub discard_tsumogiri: Vec<bool>,
    /// `[N, P, 28] bool`: whether each river discard was the riichi declaration tile.
    pub discard_riichi: Vec<bool>,
    /// `[N, 5] i16`: visible dora indicator physical 136-ids (`-1` padded).
    pub dora_indicators: Vec<i16>,
    /// `[N, A] bool`: discrete legal action mask encoded by `ActionEncoder` (+ optional fused riichi slots).
    pub legal_mask: Vec<bool>,
    /// `[N]` optional engine `last_error` diagnostics per row.
    pub last_errors: Vec<Option<String>>,
}

impl ArenaBatch {
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// Output of `OnlineV5Tracker::prepare_decision` for a single pending `(env, seat)` row.
#[derive(Debug, Clone)]
pub struct V5RowPayload {
    pub row_idx: usize,
    pub env: u32,
    pub seat: u8,
    /// Immediate auto-action (`Some`) if forced single action or Tsumo/Ron win.
    pub immediate_action_id: Option<u16>,
    /// Full `V5Features` (`Some`) when neural inference is required.
    pub features: Option<V5Features>,
}

/// Rayon-parallel batched V5 feature bundle across requested pending rows.
#[derive(Debug, Clone, Default)]
pub struct V5Batch {
    pub rows: Vec<V5RowPayload>,
}

#[derive(Clone)]
pub(crate) enum EncodedChoice {
    Single(Action),
    FusedRiichiDiscard { riichi: Action, discard: Action },
}

#[derive(Clone)]
pub(crate) struct SeatDecision {
    pub seat: u8,
    pub actions_by_id: Vec<Option<EncodedChoice>>,
    pub raw_legals: Vec<Action>,
}

#[derive(Clone)]
struct EnvSlot {
    variant: GameStateVariant,
    game_id: u64,
    seed: u64,
    pending: Vec<SeatDecision>,
    result_delivered: bool,
    event_word_cursor: usize,
    mjai_cursors: [usize; 4],
    v5_trackers: Option<Box<[OnlineV5Tracker; 4]>>,
    v5_cursors: [usize; 4],
    stats_acc: Option<MatchStatsAccumulator>,
}

impl EnvSlot {
    fn sync_trackers_and_stats(&mut self) {
        if let Some(ref mut acc) = self.stats_acc {
            acc.ingest(self.variant.events());
        }
        if let Some(ref mut trackers) = self.v5_trackers {
            let events = self.variant.events();
            let rule = *self.variant.rule();
            let now = events.len();
            for s in 0..4 {
                let cur = self.v5_cursors[s];
                if cur < now {
                    trackers[s].feed_engine_events(&events[cur..now], &rule);
                    self.v5_cursors[s] = now;
                }
            }
        }
    }
}

pub(crate) fn compute_ranks_and_payoffs(scores: &[i32], rule: &GameRule) -> (Vec<u8>, Vec<i32>) {
    let (ranks_0based, payoffs) = rule.compute_ranks_and_payoffs(scores);
    let ranks = ranks_0based.into_iter().map(|r| r as u8).collect();
    (ranks, payoffs)
}

pub(crate) fn legal_actions_of(variant: &GameStateVariant, seat: u8) -> Vec<Action> {
    match variant {
        GameStateVariant::FourPlayer(s) => {
            if s.is_done {
                Vec::new()
            } else if (s.phase == Phase::WaitAct && s.current_player == seat)
                || (s.phase == Phase::WaitResponse && s.active_players.contains(&seat))
            {
                s._get_legal_actions_internal(seat)
            } else {
                Vec::new()
            }
        }
        GameStateVariant::ThreePlayer(s) => {
            if s.is_done {
                Vec::new()
            } else if (s.phase == Phase::WaitAct && s.current_player == seat)
                || (s.phase == Phase::WaitResponse && s.active_players.contains(&seat))
            {
                s._get_legal_actions_internal(seat)
            } else {
                Vec::new()
            }
        }
    }
}

pub(crate) fn is_variant_done(variant: &GameStateVariant) -> bool {
    variant.is_done()
}

pub(crate) fn step_variant(variant: &mut GameStateVariant, actions: &HashMap<u8, Action>) {
    variant.step(actions);
}

fn aka_exposure_cost(act: &Action, rule: &GameRule) -> usize {
    let disc_aka = usize::from(
        act.action_type == ActionType::Discard && act.tile.is_some_and(|t| rule.is_aka_tile(t)),
    );
    let cons_aka = act
        .consume_tiles
        .iter()
        .filter(|&&t| rule.is_aka_tile(t))
        .count();
    disc_aka + cons_aka
}

fn riichi_discard_tids_for_seat(
    variant: &GameStateVariant,
    seat: u8,
) -> impl Iterator<Item = u8> + '_ {
    let player = match variant {
        GameStateVariant::FourPlayer(s) => &s.players[usize::from(seat)],
        GameStateVariant::ThreePlayer(s) => &s.players[usize::from(seat)],
    };
    let mask = player.riichi_discard_mask(variant.tile_set());
    player
        .hand
        .iter()
        .copied()
        .filter(move |tid| mask & (1 << (tid / 4)) != 0)
}

pub(crate) fn build_seat_decisions(
    variant: &GameStateVariant,
    config: &ArenaEnvConfig,
) -> Vec<SeatDecision> {
    let np = variant.num_players();
    let encoder = ActionEncoder::from_num_players(config.num_players() as u8);
    let base_space = config.base_action_space();
    let action_space = config.action_space();
    let mut out = Vec::new();
    for seat in 0..np {
        let legals = legal_actions_of(variant, seat);
        if legals.is_empty() {
            continue;
        }
        let mut actions_by_id: Vec<Option<EncodedChoice>> = vec![None; action_space];
        let mut riichi_action: Option<Action> = None;
        let drawn_tile = match variant {
            GameStateVariant::FourPlayer(s)
                if s.phase == Phase::WaitAct && s.current_player == seat =>
            {
                s.drawn_tile
            }
            GameStateVariant::ThreePlayer(s)
                if s.phase == Phase::WaitAct && s.current_player == seat =>
            {
                s.drawn_tile
            }
            _ => None,
        };

        for act in &legals {
            if config.fuse_riichi_discard && act.action_type == ActionType::Riichi {
                riichi_action = Some(act.clone());
                continue;
            }
            if let Ok(code) =
                encoder.encode_with_rule(act, &config.rule, config.preserve_aka_actions)
            {
                let idx = code as usize;
                if idx < base_space {
                    let replace = match &actions_by_id[idx] {
                        None => true,
                        Some(EncodedChoice::Single(existing)) => {
                            let new_cost = aka_exposure_cost(act, &config.rule);
                            let old_cost = aka_exposure_cost(existing, &config.rule);
                            let new_is_drawn = act.action_type == ActionType::Discard
                                && drawn_tile.is_some()
                                && act.tile == drawn_tile;
                            let old_is_drawn = existing.action_type == ActionType::Discard
                                && drawn_tile.is_some()
                                && existing.tile == drawn_tile;
                            new_cost < old_cost
                                || (new_cost == old_cost && new_is_drawn && !old_is_drawn)
                        }
                        Some(EncodedChoice::FusedRiichiDiscard { .. }) => false,
                    };
                    if replace {
                        actions_by_id[idx] = Some(EncodedChoice::Single(act.clone()));
                    }
                }
            }
        }

        if let Some(r_act) = riichi_action {
            for tid in riichi_discard_tids_for_seat(variant, seat) {
                let disc_act = Action::new(ActionType::Discard, Some(tid), Vec::new(), Some(seat));
                let slot_offset = if config.rule.is_aka_tile(tid) {
                    match tid / 4 {
                        4 => 34,
                        13 => 35,
                        22 => 36,
                        k => usize::from(k),
                    }
                } else {
                    usize::from(tid / 4)
                };
                let fused_idx = base_space + slot_offset;
                if fused_idx < action_space {
                    let replace = match &actions_by_id[fused_idx] {
                        None => true,
                        Some(EncodedChoice::FusedRiichiDiscard { discard, .. }) => {
                            let new_cost = aka_exposure_cost(&disc_act, &config.rule);
                            let old_cost = aka_exposure_cost(discard, &config.rule);
                            let new_is_drawn = drawn_tile == Some(tid);
                            let old_is_drawn = drawn_tile.is_some() && discard.tile == drawn_tile;
                            new_cost < old_cost
                                || (new_cost == old_cost && new_is_drawn && !old_is_drawn)
                        }
                        Some(EncodedChoice::Single(_)) => false,
                    };
                    if replace {
                        actions_by_id[fused_idx] = Some(EncodedChoice::FusedRiichiDiscard {
                            riichi: r_act.clone(),
                            discard: disc_act,
                        });
                    }
                }
            }
        }

        if actions_by_id.iter().any(Option::is_some) {
            out.push(SeatDecision {
                seat,
                actions_by_id,
                raw_legals: legals,
            });
        }
    }
    out
}

pub(crate) fn automatic_wins(
    decisions: &[SeatDecision],
    config: &ArenaEnvConfig,
) -> HashMap<u8, Action> {
    let mut wins = HashMap::new();
    if config.auto_win {
        for d in decisions {
            if let Some(win) = d
                .raw_legals
                .iter()
                .find(|a| matches!(a.action_type, ActionType::Tsumo | ActionType::Ron))
            {
                wins.insert(d.seat, win.clone());
            }
        }
    }
    wins
}

pub(crate) fn advance_until_decision(variant: &mut GameStateVariant, config: &ArenaEnvConfig) {
    advance_until_decision_with_stop(variant, config, None);
}

pub(crate) fn advance_until_decision_with_stop(
    variant: &mut GameStateVariant,
    config: &ArenaEnvConfig,
    stop_at_round_key: Option<(u8, u8, u8)>,
) {
    for _ in 0..512 {
        if is_variant_done(variant) {
            return;
        }
        let (needs_next, cur_round_key) = match variant {
            GameStateVariant::FourPlayer(s) => (
                s.needs_initialize_next_round,
                (s.round_wind, s.oya, s.honba),
            ),
            GameStateVariant::ThreePlayer(s) => (
                s.needs_initialize_next_round,
                (s.round_wind, s.oya, s.honba),
            ),
        };
        if let Some(init_key) = stop_at_round_key
            && (needs_next || cur_round_key != init_key)
        {
            return;
        }
        if needs_next {
            step_variant(variant, &HashMap::new());
            continue;
        }

        if !config.auto_win && !config.skip_single_action {
            return;
        }

        let decisions = build_seat_decisions(variant, config);
        if decisions.is_empty() {
            return;
        }

        // Ron takes precedence over every meld. Submit all winners together so the
        // referee can apply head-bump, multiple-ron and abortive-draw rules.
        let mut auto_map = automatic_wins(&decisions, config);
        if auto_map.is_empty() {
            if !config.skip_single_action {
                return;
            }
            for d in &decisions {
                let mut valid = d.actions_by_id.iter().flatten();
                let (Some(EncodedChoice::Single(act)), None) = (valid.next(), valid.next()) else {
                    return;
                };
                auto_map.insert(d.seat, act.clone());
            }
        }
        step_variant(variant, &auto_map);
    }
}

/// Shared per-row snapshot packed on a Rayon worker thread (zero shared mutation).
pub(crate) struct PackedRow {
    pub pending: PendingSeat,
    pub game_id: u64,
    pub phase: u8,
    pub round_wind: u8,
    pub kyoku: u8,
    pub honba: u8,
    pub riichi_sticks: u32,
    pub oya: u8,
    pub wall_remaining: u8,
    pub drawn_tile: i16,
    pub last_discard: i16,
    pub last_discard_seat: i8,
    pub hand_counts: [u8; 34],
    pub hand_aka: [u8; 3],
    pub concealed_tids: [i16; MAX_CONCEALED],
    pub shanten: i8,
    pub wait_mask: [bool; 34],
    pub scores: [i32; MAX_PLAYERS],
    pub riichi_declared: [bool; MAX_PLAYERS],
    pub double_riichi: [bool; MAX_PLAYERS],
    pub ippatsu: [bool; MAX_PLAYERS],
    pub riichi_stage: bool,
    pub furiten_doujun: bool,
    pub furiten_riichi: bool,
    pub forbidden_discards: [bool; 34],
    pub kan_mask: [bool; 34],
    pub meld_counts: [u8; MAX_PLAYERS],
    pub melds: [i16; MAX_PLAYERS * MAX_MELDS * MELD_STRIDE],
    pub meld_from_who: [i8; MAX_PLAYERS * MAX_MELDS],
    pub meld_opened: [bool; MAX_PLAYERS * MAX_MELDS],
    pub meld_called_tile: [i16; MAX_PLAYERS * MAX_MELDS],
    pub kita_tiles: [i16; MAX_PLAYERS * MAX_KITA],
    pub discards: [i16; MAX_PLAYERS * MAX_DISCARDS],
    pub discard_tsumogiri: [bool; MAX_PLAYERS * MAX_DISCARDS],
    pub discard_riichi: [bool; MAX_PLAYERS * MAX_DISCARDS],
    pub dora_indicators: [i16; MAX_DORA],
    pub legal_mask: [bool; MAX_ACTION_SPACE],
    pub last_error: Option<String>,
}

pub(crate) fn pack_single_row(
    env_id: u32,
    game_id: u64,
    variant: &GameStateVariant,
    decision: &SeatDecision,
    np: usize,
    action_space: usize,
) -> PackedRow {
    debug_assert!(np <= MAX_PLAYERS);
    debug_assert!(action_space <= MAX_ACTION_SPACE);
    let mahjax = luts();
    let viewer = decision.seat as usize;

    let hand_counts;
    let mut hand_aka = [0u8; 3];
    let mut concealed_tids = [-1i16; MAX_CONCEALED];
    let mut wait_mask = [false; 34];
    let mut scores = [0i32; MAX_PLAYERS];
    let mut riichi_declared = [false; MAX_PLAYERS];
    let mut double_riichi = [false; MAX_PLAYERS];
    let mut ippatsu = [false; MAX_PLAYERS];
    let mut forbidden_discards = [false; 34];
    let mut kan_mask = [false; 34];
    let mut meld_counts = [0u8; MAX_PLAYERS];
    let mut melds = [-1i16; MAX_PLAYERS * MAX_MELDS * MELD_STRIDE];
    let mut meld_from_who = [-1i8; MAX_PLAYERS * MAX_MELDS];
    let mut meld_opened = [false; MAX_PLAYERS * MAX_MELDS];
    let mut meld_called_tile = [-1i16; MAX_PLAYERS * MAX_MELDS];
    let mut kita_tiles = [-1i16; MAX_PLAYERS * MAX_KITA];
    let mut discards = [-1i16; MAX_PLAYERS * MAX_DISCARDS];
    let mut discard_tsumogiri = [false; MAX_PLAYERS * MAX_DISCARDS];
    let mut discard_riichi = [false; MAX_PLAYERS * MAX_DISCARDS];
    let mut dora_indicators = [-1i16; MAX_DORA];
    let mut legal_mask = [false; MAX_ACTION_SPACE];

    for (aid, opt) in decision.actions_by_id.iter().take(action_space).enumerate() {
        if opt.is_some() {
            legal_mask[aid] = true;
        }
    }
    for act in &decision.raw_legals {
        if matches!(
            act.action_type,
            ActionType::Ankan | ActionType::Kakan | ActionType::Daiminkan
        ) && let Some(t) = act.tile.or_else(|| act.consume_tiles.first().copied())
        {
            let k = usize::from(t / 4);
            if k < 34 {
                kan_mask[k] = true;
            }
        }
    }

    macro_rules! extract_from_state {
        ($s:expr, $is_3p:expr) => {{
            let s = $s;
            let phase = s.phase as u8;
            let round_wind = s.round_wind;
            let kyoku = s.kyoku_idx;
            let honba = s.honba;
            let riichi_sticks = s.riichi_sticks;
            let oya = ((s.oya as usize + np - viewer) % np) as u8;
            let wall_remaining = s.wall.drawable_count;
            let drawn_tile = if s.current_player == decision.seat && s.phase == Phase::WaitAct {
                s.drawn_tile.map_or(-1, i16::from)
            } else {
                -1
            };
            let (last_discard, last_discard_seat) = match s.last_discard {
                Some((actor, tid)) => (i16::from(tid), ((actor as usize + np - viewer) % np) as i8),
                None => (-1, -1),
            };

            let vp = &s.players[viewer];
            hand_counts = vp.counts34;
            for (ci, &t) in vp.hand.iter().take(MAX_CONCEALED).enumerate() {
                concealed_tids[ci] = i16::from(t);
                if s.rule.is_aka_tile(t) {
                    match t / 4 {
                        4 => hand_aka[0] += 1,
                        13 => hand_aka[1] += 1,
                        22 => hand_aka[2] += 1,
                        _ => {}
                    }
                }
            }
            for &ft in &vp.forbidden_discards {
                let k = usize::from(ft / 4);
                if k < 34 {
                    forbidden_discards[k] = true;
                }
            }
            let riichi_stage = vp.riichi_stage;
            let furiten_doujun = vp.missed_agari_doujun;
            let furiten_riichi = vp.missed_agari_riichi;

            let n_meld = vp.melds.len();
            let shanten = if $is_3p {
                mahjax.shanten_3p(&vp.counts34, &vp.base5_codes, n_meld)
            } else {
                mahjax.shanten(&vp.counts34, &vp.base5_codes, n_meld)
            };
            let hand_sum: usize = vp.hand.len();
            if hand_sum + n_meld * 3 == 13 && shanten <= 0 {
                let mut rem = vp.wait_mask(variant.tile_set());
                while rem != 0 {
                    let k = rem.trailing_zeros() as usize;
                    wait_mask[k] = true;
                    rem &= rem - 1;
                }
            }

            for rel in 0..np {
                let abs = (viewer + rel) % np;
                let p = &s.players[abs];
                scores[rel] = p.score;
                riichi_declared[rel] = p.riichi_declared;
                double_riichi[rel] = p.double_riichi_declared;
                ippatsu[rel] = p.ippatsu_cycle;
                meld_counts[rel] = p.melds.len().min(MAX_MELDS) as u8;

                for (mi, m) in p.melds.iter().take(MAX_MELDS).enumerate() {
                    let slot = rel * MAX_MELDS + mi;
                    let m_base = slot * MELD_STRIDE;
                    melds[m_base] = m.meld_type as i16;
                    for (ti, &tid) in m.tiles.iter().take(4).enumerate() {
                        melds[m_base + 1 + ti] = i16::from(tid);
                    }
                    meld_from_who[slot] = if m.from_who >= 0 {
                        ((m.from_who as usize + np - viewer) % np) as i8
                    } else {
                        -1
                    };
                    meld_opened[slot] = m.opened;
                    meld_called_tile[slot] = m.called_tile.map_or(-1, i16::from);
                }

                for (ki, &kt) in p.kita_tiles.iter().take(MAX_KITA).enumerate() {
                    kita_tiles[rel * MAX_KITA + ki] = i16::from(kt);
                }

                let d_base = rel * MAX_DISCARDS;
                for (di, &tid) in p.discards.iter().take(MAX_DISCARDS).enumerate() {
                    discards[d_base + di] = i16::from(tid);
                    discard_tsumogiri[d_base + di] =
                        !p.discard_from_hand.get(di).copied().unwrap_or(false);
                    discard_riichi[d_base + di] =
                        p.discard_is_riichi.get(di).copied().unwrap_or(false);
                }
            }

            for (di, &ind) in s.wall.dora_indicators.iter().take(MAX_DORA).enumerate() {
                dora_indicators[di] = i16::from(ind);
            }

            (
                phase,
                round_wind,
                kyoku,
                honba,
                riichi_sticks,
                oya,
                wall_remaining,
                drawn_tile,
                last_discard,
                last_discard_seat,
                shanten,
                riichi_stage,
                furiten_doujun,
                furiten_riichi,
                s.last_error.clone(),
            )
        }};
    }

    let (
        phase,
        round_wind,
        kyoku,
        honba,
        riichi_sticks,
        oya,
        wall_remaining,
        drawn_tile,
        last_discard,
        last_discard_seat,
        shanten,
        riichi_stage,
        furiten_doujun,
        furiten_riichi,
        last_error,
    ) = match variant {
        GameStateVariant::FourPlayer(s) => extract_from_state!(s, false),
        GameStateVariant::ThreePlayer(s) => extract_from_state!(s, true),
    };

    PackedRow {
        pending: PendingSeat {
            env: env_id,
            seat: decision.seat,
        },
        game_id,
        phase,
        round_wind,
        kyoku,
        honba,
        riichi_sticks,
        oya,
        wall_remaining,
        drawn_tile,
        last_discard,
        last_discard_seat,
        hand_counts,
        hand_aka,
        concealed_tids,
        shanten,
        wait_mask,
        scores,
        riichi_declared,
        double_riichi,
        ippatsu,
        riichi_stage,
        furiten_doujun,
        furiten_riichi,
        forbidden_discards,
        kan_mask,
        meld_counts,
        melds,
        meld_from_who,
        meld_opened,
        meld_called_tile,
        kita_tiles,
        discards,
        discard_tsumogiri,
        discard_riichi,
        dora_indicators,
        legal_mask,
        last_error,
    }
}

pub(crate) fn assemble_batch(packed: Vec<PackedRow>, np: usize, action_space: usize) -> ArenaBatch {
    let n = packed.len();
    let mut batch = ArenaBatch {
        num_players: np,
        action_space,
        rows: Vec::with_capacity(n),
        game_id: Vec::with_capacity(n),
        phase: Vec::with_capacity(n),
        round_wind: Vec::with_capacity(n),
        kyoku: Vec::with_capacity(n),
        honba: Vec::with_capacity(n),
        riichi_sticks: Vec::with_capacity(n),
        oya: Vec::with_capacity(n),
        wall_remaining: Vec::with_capacity(n),
        drawn_tile: Vec::with_capacity(n),
        last_discard: Vec::with_capacity(n),
        last_discard_seat: Vec::with_capacity(n),
        hand_counts: Vec::with_capacity(n * 34),
        hand_aka: Vec::with_capacity(n * 3),
        concealed_tids: Vec::with_capacity(n * MAX_CONCEALED),
        shanten: Vec::with_capacity(n),
        wait_mask: Vec::with_capacity(n * 34),
        scores: Vec::with_capacity(n * np),
        riichi_declared: Vec::with_capacity(n * np),
        double_riichi: Vec::with_capacity(n * np),
        ippatsu: Vec::with_capacity(n * np),
        riichi_stage: Vec::with_capacity(n),
        furiten_doujun: Vec::with_capacity(n),
        furiten_riichi: Vec::with_capacity(n),
        forbidden_discards: Vec::with_capacity(n * 34),
        kan_mask: Vec::with_capacity(n * 34),
        meld_counts: Vec::with_capacity(n * np),
        melds: Vec::with_capacity(n * np * MAX_MELDS * MELD_STRIDE),
        meld_from_who: Vec::with_capacity(n * np * MAX_MELDS),
        meld_opened: Vec::with_capacity(n * np * MAX_MELDS),
        meld_called_tile: Vec::with_capacity(n * np * MAX_MELDS),
        kita_tiles: Vec::with_capacity(n * np * MAX_KITA),
        discards: Vec::with_capacity(n * np * MAX_DISCARDS),
        discard_tsumogiri: Vec::with_capacity(n * np * MAX_DISCARDS),
        discard_riichi: Vec::with_capacity(n * np * MAX_DISCARDS),
        dora_indicators: Vec::with_capacity(n * MAX_DORA),
        legal_mask: Vec::with_capacity(n * action_space),
        last_errors: Vec::with_capacity(n),
    };

    for row in packed {
        batch.rows.push(row.pending);
        batch.game_id.push(row.game_id);
        batch.phase.push(row.phase);
        batch.round_wind.push(row.round_wind);
        batch.kyoku.push(row.kyoku);
        batch.honba.push(row.honba);
        batch.riichi_sticks.push(row.riichi_sticks);
        batch.oya.push(row.oya);
        batch.wall_remaining.push(row.wall_remaining);
        batch.drawn_tile.push(row.drawn_tile);
        batch.last_discard.push(row.last_discard);
        batch.last_discard_seat.push(row.last_discard_seat);
        batch.hand_counts.extend_from_slice(&row.hand_counts);
        batch.hand_aka.extend_from_slice(&row.hand_aka);
        batch.concealed_tids.extend_from_slice(&row.concealed_tids);
        batch.shanten.push(row.shanten);
        batch.wait_mask.extend_from_slice(&row.wait_mask);
        batch.scores.extend_from_slice(&row.scores[..np]);
        batch
            .riichi_declared
            .extend_from_slice(&row.riichi_declared[..np]);
        batch
            .double_riichi
            .extend_from_slice(&row.double_riichi[..np]);
        batch.ippatsu.extend_from_slice(&row.ippatsu[..np]);
        batch.riichi_stage.push(row.riichi_stage);
        batch.furiten_doujun.push(row.furiten_doujun);
        batch.furiten_riichi.push(row.furiten_riichi);
        batch
            .forbidden_discards
            .extend_from_slice(&row.forbidden_discards);
        batch.kan_mask.extend_from_slice(&row.kan_mask);
        batch.meld_counts.extend_from_slice(&row.meld_counts[..np]);
        batch
            .melds
            .extend_from_slice(&row.melds[..np * MAX_MELDS * MELD_STRIDE]);
        batch
            .meld_from_who
            .extend_from_slice(&row.meld_from_who[..np * MAX_MELDS]);
        batch
            .meld_opened
            .extend_from_slice(&row.meld_opened[..np * MAX_MELDS]);
        batch
            .meld_called_tile
            .extend_from_slice(&row.meld_called_tile[..np * MAX_MELDS]);
        batch
            .kita_tiles
            .extend_from_slice(&row.kita_tiles[..np * MAX_KITA]);
        batch
            .discards
            .extend_from_slice(&row.discards[..np * MAX_DISCARDS]);
        batch
            .discard_tsumogiri
            .extend_from_slice(&row.discard_tsumogiri[..np * MAX_DISCARDS]);
        batch
            .discard_riichi
            .extend_from_slice(&row.discard_riichi[..np * MAX_DISCARDS]);
        batch
            .dora_indicators
            .extend_from_slice(&row.dora_indicators);
        batch
            .legal_mask
            .extend_from_slice(&row.legal_mask[..action_space]);
        batch.last_errors.push(row.last_error);
    }

    batch
}

fn new_slot(seed: u64, game_id: u64, config: &ArenaEnvConfig, preset_walls: &[Vec<u8>]) -> EnvSlot {
    let mut variant = if preset_walls.is_empty() {
        GameStateVariant::new(
            config.game_mode,
            !config.needs_event_log(),
            Some(seed),
            0,
            config.rule,
        )
    } else {
        GameStateVariant::try_new_with_walls(
            config.game_mode,
            !config.needs_event_log(),
            Some(seed),
            0,
            config.rule,
            preset_walls.to_vec(),
        )
        .expect("preset_walls validated at ArenaVecEnv construction")
    };
    advance_until_decision(&mut variant, config);
    let done = is_variant_done(&variant);
    let pending = if done {
        Vec::new()
    } else {
        build_seat_decisions(&variant, config)
    };
    let v5_trackers = if config.enable_v5_tracker && config.num_players() == 4 {
        Some(Box::new([
            OnlineV5Tracker::new(0),
            OnlineV5Tracker::new(1),
            OnlineV5Tracker::new(2),
            OnlineV5Tracker::new(3),
        ]))
    } else {
        None
    };
    let stats_acc = if config.track_kyoku_stats {
        Some(MatchStatsAccumulator::new(config.num_players()))
    } else {
        None
    };
    let mut slot = EnvSlot {
        variant,
        game_id,
        seed,
        pending,
        result_delivered: false,
        event_word_cursor: 0,
        mjai_cursors: [0; 4],
        v5_trackers,
        v5_cursors: [0; 4],
        stats_acc,
    };
    slot.sync_trackers_and_stats();
    slot
}

/// Resolve a V5 46-class action (`0..46`) + optional `kan_t34` against raw legal actions,
/// matching `fast_vs_mortal_v5.py` (including preferring red-5 meld consumption on ties).
pub fn resolve_v5_raw_action(
    raw_legals: &[Action],
    act46: u8,
    kan_t34: Option<u8>,
    rule: &GameRule,
) -> Option<Action> {
    let mut cands: Vec<&Action> = Vec::new();
    for act in raw_legals {
        let code = map_action_to_v5_code(act, rule);
        if code == Some(act46) {
            cands.push(act);
        }
    }
    if cands.is_empty() {
        return None;
    }
    if act46 == 42
        && cands.len() > 1
        && let Some(target_t34) = kan_t34
        && let Some(matched) = cands.iter().find(|a| {
            a.tile
                .or_else(|| a.consume_tiles.first().copied())
                .is_some_and(|t| t / 4 == target_t34)
        })
    {
        return Some((*matched).clone());
    }
    if cands.len() > 1 {
        // Prefer consuming red-5 into Chi/Pon melds so 5r isn't stranded in hand.
        cands.sort_by_key(|a| {
            std::cmp::Reverse(
                a.consume_tiles
                    .iter()
                    .filter(|&&t| rule.is_aka_tile(t))
                    .count(),
            )
        });
    }
    Some(cands[0].clone())
}

fn map_action_to_v5_code(act: &Action, rule: &GameRule) -> Option<u8> {
    match act.action_type {
        ActionType::Discard => {
            let t = act.tile?;
            if rule.is_aka_tile(t) {
                match t / 4 {
                    4 => Some(34),
                    13 => Some(35),
                    22 => Some(36),
                    k => Some(k),
                }
            } else {
                Some(t / 4)
            }
        }
        ActionType::Riichi => Some(37),
        ActionType::Chi => {
            let called_t34 = act.tile? / 4;
            let mut ks: Vec<u8> = act.consume_tiles.iter().map(|&c| c / 4).collect();
            ks.push(called_t34);
            ks.sort_unstable();
            if ks.len() == 3 {
                if called_t34 == ks[0] {
                    Some(38) // chi_low (e.g. call 1 with 2,3)
                } else if called_t34 == ks[1] {
                    Some(39) // chi_mid
                } else {
                    Some(40) // chi_high
                }
            } else {
                Some(38)
            }
        }
        ActionType::Pon => Some(41),
        ActionType::Ankan | ActionType::Kakan | ActionType::Daiminkan => Some(42),
        ActionType::Tsumo | ActionType::Ron => Some(43),
        ActionType::KyushuKyuhai => Some(44),
        ActionType::Pass => Some(45),
        _ => None,
    }
}

pub struct ArenaVecEnv {
    slots: Vec<EnvSlot>,
    config: ArenaEnvConfig,
    preset_walls: Vec<Vec<u8>>,
    finished_before_reset: Vec<FinishedMatch>,
    seed_stride: u64,
    next_seed: u64,
    next_game_id: u64,
    games_finished: u64,
    illegal_action_count: u64,
}

fn validate_preset_walls_for_config(
    walls: &[Vec<u8>],
    config: &ArenaEnvConfig,
) -> Result<(), String> {
    if walls.is_empty() {
        return Ok(());
    }
    if config.game_mode >= 3 {
        return Err("custom walls are currently supported for 4P modes only".to_owned());
    }
    for (i, w) in walls.iter().enumerate() {
        arena_engine::state_4p::wall::validate_wall_4p(w)
            .map_err(|e| format!("walls[{i}]: {e}"))?;
    }
    Ok(())
}

impl ArenaVecEnv {
    pub fn new(num_envs: usize, base_seed: u64, config: ArenaEnvConfig) -> Self {
        Self::new_with_stride(num_envs, base_seed, 1_000, config)
    }

    pub fn new_with_stride(
        num_envs: usize,
        base_seed: u64,
        seed_stride: u64,
        config: ArenaEnvConfig,
    ) -> Self {
        Self::new_with_stride_and_walls(num_envs, base_seed, seed_stride, config, Vec::new())
            .expect("empty preset_walls is always valid")
    }

    pub fn new_with_stride_and_walls(
        num_envs: usize,
        base_seed: u64,
        seed_stride: u64,
        config: ArenaEnvConfig,
        preset_walls: Vec<Vec<u8>>,
    ) -> Result<Self, String> {
        config.validate()?;
        validate_preset_walls_for_config(&preset_walls, &config)?;
        let _ = luts();
        let stride = seed_stride.max(1);
        let slots: Vec<EnvSlot> = (0..num_envs)
            .into_par_iter()
            .map(|env| {
                let seed = base_seed.wrapping_add((env as u64).wrapping_mul(stride));
                new_slot(seed, env as u64, &config, &preset_walls)
            })
            .collect();
        Ok(Self {
            slots,
            config,
            preset_walls,
            finished_before_reset: Vec::new(),
            seed_stride: stride,
            next_seed: base_seed.wrapping_add((num_envs as u64).wrapping_mul(stride)),
            next_game_id: num_envs as u64,
            games_finished: 0,
            illegal_action_count: 0,
        })
    }

    /// Construct an `ArenaVecEnv` with an explicit seed per environment slot (for paired evaluation).
    pub fn new_with_seeds(seeds: &[u64], config: ArenaEnvConfig) -> Self {
        Self::new_with_seeds_and_walls(seeds, config, Vec::new())
            .expect("empty preset_walls is always valid")
    }

    /// Construct an `ArenaVecEnv` with explicit per-slot seeds and shared per-kyoku 136-tile walls.
    pub fn new_with_seeds_and_walls(
        seeds: &[u64],
        config: ArenaEnvConfig,
        preset_walls: Vec<Vec<u8>>,
    ) -> Result<Self, String> {
        config.validate()?;
        validate_preset_walls_for_config(&preset_walls, &config)?;
        let _ = luts();
        let slots: Vec<EnvSlot> = seeds
            .par_iter()
            .enumerate()
            .map(|(env, &seed)| new_slot(seed, env as u64, &config, &preset_walls))
            .collect();
        let last_seed = seeds.last().copied().unwrap_or(0);
        Ok(Self {
            slots,
            config,
            preset_walls,
            finished_before_reset: Vec::new(),
            seed_stride: 1,
            next_seed: last_seed.wrapping_add(1),
            next_game_id: seeds.len() as u64,
            games_finished: 0,
            illegal_action_count: 0,
        })
    }

    /// Reset specific environment slots in parallel (optionally supplying exact new seeds).
    /// A completed match that has not been delivered is returned by the next step.
    pub fn reset_envs(
        &mut self,
        env_indices: &[usize],
        seeds: Option<&[u64]>,
    ) -> Result<(), String> {
        if let Some(s) = seeds
            && s.len() != env_indices.len()
        {
            return Err(format!(
                "seeds len ({}) must match env_indices len ({})",
                s.len(),
                env_indices.len()
            ));
        }
        for &idx in env_indices {
            if idx >= self.slots.len() {
                return Err(format!(
                    "env index {idx} out of range ({})",
                    self.slots.len()
                ));
            }
        }
        let mut plan: Vec<(usize, u64, u64)> = Vec::with_capacity(env_indices.len());
        for (i, &env_idx) in env_indices.iter().enumerate() {
            let seed = match seeds {
                Some(s) => s[i],
                None => {
                    let s = self.next_seed;
                    self.next_seed = self.next_seed.wrapping_add(self.seed_stride);
                    s
                }
            };
            let gid = self.next_game_id;
            self.next_game_id += 1;
            plan.push((env_idx, seed, gid));
        }
        let config = self.config;
        let preset_walls = &self.preset_walls;
        let built: Vec<(usize, EnvSlot)> = plan
            .into_par_iter()
            .map(|(env_idx, seed, gid)| (env_idx, new_slot(seed, gid, &config, preset_walls)))
            .collect();
        for (env_idx, slot) in built {
            if let Some(fm) = take_finished_match(env_idx, &mut self.slots[env_idx], &config) {
                self.finished_before_reset.push(fm);
            }
            self.slots[env_idx] = slot;
        }
        Ok(())
    }

    pub fn num_envs(&self) -> usize {
        self.slots.len()
    }

    pub const fn config(&self) -> &ArenaEnvConfig {
        &self.config
    }

    pub const fn games_finished(&self) -> u64 {
        self.games_finished
    }

    pub const fn illegal_action_count(&self) -> u64 {
        self.illegal_action_count
    }

    /// Returns `true` when every env slot has finished and its `FinishedMatch` has been delivered
    /// (meaningful when `stop_on_done == true`).
    pub fn all_done(&self) -> bool {
        self.finished_before_reset.is_empty() && self.slots.iter().all(|s| s.result_delivered)
    }

    /// Returns current pending `(env, seat)` rows in canonical order.
    pub fn pending_rows(&self) -> Vec<PendingSeat> {
        self.slots
            .iter()
            .enumerate()
            .flat_map(|(env, slot)| {
                slot.pending.iter().map(move |d| PendingSeat {
                    env: env as u32,
                    seat: d.seat,
                })
            })
            .collect()
    }

    /// Borrow a referee state, e.g. for synchronous rollout generation.
    pub fn variant(&self, env: usize) -> Option<&GameStateVariant> {
        self.slots.get(env).map(|s| &s.variant)
    }

    pub fn clone_variant(&self, env: usize) -> Option<GameStateVariant> {
        self.variant(env).cloned()
    }

    /// Drain incremental `EventWord32`s (`u32`) per env since the previous call.
    pub fn drain_event_words(&mut self) -> Vec<Vec<u32>> {
        self.slots
            .iter_mut()
            .map(|slot| {
                let words = slot.variant.event_words();
                let start = slot.event_word_cursor.min(words.len());
                let out: Vec<u32> = words[start..].iter().map(|w| w.0).collect();
                slot.event_word_cursor = words.len();
                out
            })
            .collect()
    }

    /// Lazily render masked MJAI JSON lines for `(env, seat)` since the previous drain.
    /// Ideal for mixed-seat evaluation where only external MJAI bots (e.g. Mortal) need JSON strings.
    pub fn drain_mjai_for_seat(&mut self, env: usize, seat: u8) -> Result<Vec<String>, String> {
        let np = self.config.num_players();
        let slot = self
            .slots
            .get_mut(env)
            .ok_or_else(|| format!("env index {env} out of range"))?;
        let s = usize::from(seat);
        if s >= np {
            return Err(format!("invalid seat {seat} for {np}-player env"));
        }
        let events = slot.variant.events();
        let rule = slot.variant.rule();
        let start = slot.mjai_cursors[s].min(events.len());
        let out: Vec<String> = events[start..]
            .iter()
            .map(|ev| ev.render_mjai(Some(seat), rule))
            .collect();
        slot.mjai_cursors[s] = events.len();
        Ok(out)
    }

    /// Batch-drain masked MJAI lines in parallel for a list of `(env, seat)` pairs.
    pub fn drain_mjai_batch(&mut self, targets: &[(u32, u8)]) -> Result<Vec<Vec<String>>, String> {
        let np = self.config.num_players() as u8;
        for &(env, seat) in targets {
            if (env as usize) >= self.slots.len() || seat >= np {
                return Err(format!("invalid target ({env}, {seat})"));
            }
        }
        let mut out = Vec::with_capacity(targets.len());
        for &(env, seat) in targets {
            out.push(self.drain_mjai_for_seat(env as usize, seat)?);
        }
        Ok(out)
    }

    /// Get the raw legal `Action`s for a pending `(env, seat)`.
    pub fn raw_legal_actions(&self, env: usize, seat: u8) -> Option<&[Action]> {
        let slot = self.slots.get(env)?;
        slot.pending
            .iter()
            .find(|d| d.seat == seat)
            .map(|d| d.raw_legals.as_slice())
    }

    /// Build a flat row-major observation batch across all waiting seats using Rayon parallelism.
    pub fn observe(&self) -> ArenaBatch {
        let np = self.config.num_players();
        let action_space = self.config.action_space();

        let refs: Vec<(u32, &EnvSlot, &SeatDecision)> = self
            .slots
            .iter()
            .enumerate()
            .flat_map(|(env, slot)| slot.pending.iter().map(move |d| (env as u32, slot, d)))
            .collect();

        let packed: Vec<PackedRow> = if refs.len() >= 8 {
            refs.par_iter()
                .map(|&(env_id, slot, decision)| {
                    pack_single_row(
                        env_id,
                        slot.game_id,
                        &slot.variant,
                        decision,
                        np,
                        action_space,
                    )
                })
                .collect()
        } else {
            refs.iter()
                .map(|&(env_id, slot, decision)| {
                    pack_single_row(
                        env_id,
                        slot.game_id,
                        &slot.variant,
                        decision,
                        np,
                        action_space,
                    )
                })
                .collect()
        };

        assemble_batch(packed, np, action_space)
    }

    /// Compute V5 features in parallel via Rayon for all pending rows (or only `row_filter` indices).
    /// Requires `config.enable_v5_tracker == true` on 4P environments.
    pub fn observe_v5_batch(&self, row_filter: Option<&[usize]>) -> Result<V5Batch, String> {
        if !self.config.enable_v5_tracker || self.config.num_players() != 4 {
            return Err("observe_v5_batch requires 4P env with enable_v5_tracker=true".to_owned());
        }
        let all_refs: Vec<(usize, u32, &EnvSlot, &SeatDecision)> = self
            .slots
            .iter()
            .enumerate()
            .flat_map(|(env, slot)| slot.pending.iter().map(move |d| (env as u32, slot, d)))
            .enumerate()
            .map(|(row_idx, (env, slot, d))| (row_idx, env, slot, d))
            .collect();

        let selected: Vec<(usize, u32, &EnvSlot, &SeatDecision)> = match row_filter {
            Some(indices) => {
                let mut v = Vec::with_capacity(indices.len());
                for &idx in indices {
                    let item = *all_refs.get(idx).ok_or_else(|| {
                        format!("row_filter index {idx} out of range ({})", all_refs.len())
                    })?;
                    v.push(item);
                }
                v
            }
            None => all_refs,
        };

        let encoder = ActionEncoder::FourPlayer;
        let rule = self.config.rule;
        let preserve_aka = self.config.preserve_aka_actions;

        let rows: Vec<V5RowPayload> = selected
            .par_iter()
            .map(
                |&(row_idx, env_id, slot, decision)| -> Result<V5RowPayload, String> {
                    let seat = decision.seat;
                    let trackers = slot
                        .v5_trackers
                        .as_ref()
                        .ok_or_else(|| "v5_trackers not initialized".to_owned())?;
                    let V5DecisionPayload {
                        immediate_action,
                        features,
                    } = trackers[usize::from(seat)].prepare_decision(&decision.raw_legals, &rule);

                    let immediate_action_id = immediate_action.and_then(|act| {
                        encoder
                            .encode_with_rule(&act, &rule, preserve_aka)
                            .ok()
                            .map(|c| c as u16)
                    });
                    Ok(V5RowPayload {
                        row_idx,
                        env: env_id,
                        seat,
                        immediate_action_id,
                        features,
                    })
                },
            )
            .collect::<Result<Vec<_>, String>>()?;

        Ok(V5Batch { rows })
    }

    /// Resolve a discrete MJAI JSON action string into the matching `ActionEncoder` id for `(env, seat)`.
    pub fn resolve_mjai_action_id(
        &self,
        env: usize,
        seat: u8,
        mjai_json: &str,
    ) -> Result<u16, String> {
        let slot = self
            .slots
            .get(env)
            .ok_or_else(|| format!("env {env} out of range"))?;
        let dec = slot
            .pending
            .iter()
            .find(|d| d.seat == seat)
            .ok_or_else(|| format!("env {env} seat {seat} has no pending decision"))?;
        let parsed = ParsedMjai::from_json_str(mjai_json)
            .ok_or_else(|| format!("invalid mjai json: {mjai_json}"))?;
        let drawn_tile = match &slot.variant {
            GameStateVariant::FourPlayer(s) => s.drawn_tile,
            GameStateVariant::ThreePlayer(s) => s.drawn_tile,
        };
        let act = select_mjai_action(
            &dec.raw_legals,
            &parsed,
            drawn_tile,
            slot.variant.is_three_player(),
            slot.variant.rule(),
        )
        .ok_or_else(|| format!("mjai action not legal for env {env} seat {seat}"))?;
        if self.config.fuse_riichi_discard && act.action_type == ActionType::Riichi {
            return Err(
                "cannot encode standalone MJAI 'reach' when fuse_riichi_discard=true; submit fused riichi+discard"
                    .to_owned(),
            );
        }
        let encoder = ActionEncoder::from_num_players(self.config.num_players() as u8);
        let code = encoder
            .encode_with_rule(act, &self.config.rule, self.config.preserve_aka_actions)
            .map_err(|e| e.to_string())?;
        Ok(code as u16)
    }

    /// Step all active environments in parallel given one encoded `action_id` per row in the latest `ArenaBatch`.
    /// An empty batch can still yield matches that finished automatically.
    pub fn step(&mut self, action_ids: &[u16]) -> Result<Vec<FinishedMatch>, String> {
        let total_pending: usize = self.slots.iter().map(|s| s.pending.len()).sum();
        if action_ids.len() != total_pending {
            return Err(format!(
                "expected {total_pending} action_ids for pending rows, got {}",
                action_ids.len()
            ));
        }

        let mut env_slices: Vec<(usize, &[u16])> = Vec::with_capacity(self.slots.len());
        let mut cursor = 0usize;
        for (env_idx, slot) in self.slots.iter().enumerate() {
            let k = slot.pending.len();
            env_slices.push((env_idx, &action_ids[cursor..cursor + k]));
            cursor += k;
        }

        let config = self.config;
        // Phase 1: Validate all pending action IDs atomically before mutating any environment.
        type ValidatedEnvActions = (HashMap<u8, Action>, Vec<(u8, Action)>);
        let mut validated: Vec<ValidatedEnvActions> = Vec::with_capacity(self.slots.len());
        for (slot, &(env_idx, acts)) in self.slots.iter().zip(env_slices.iter()) {
            let mut action_map: HashMap<u8, Action> = HashMap::with_capacity(acts.len());
            let mut follow_up_discards: Vec<(u8, Action)> = Vec::new();
            for (d, &aid) in slot.pending.iter().zip(acts.iter()) {
                let chosen = d
                    .actions_by_id
                    .get(aid as usize)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        format!("env {env_idx} seat {}: illegal action id {aid}", d.seat)
                    })?;
                match chosen {
                    EncodedChoice::Single(act) => {
                        action_map.insert(d.seat, act.clone());
                    }
                    EncodedChoice::FusedRiichiDiscard { riichi, discard } => {
                        action_map.insert(d.seat, riichi.clone());
                        follow_up_discards.push((d.seat, discard.clone()));
                    }
                }
            }
            validated.push((action_map, follow_up_discards));
        }

        // Phase 2: Step all active environments in parallel without partial-error corruption.
        let results: Vec<(bool, Option<FinishedMatch>)> = self
            .slots
            .par_iter_mut()
            .zip(validated.into_par_iter().enumerate())
            .map(|(slot, (env_idx, (action_map, follow_up_discards)))| {
                if action_map.is_empty() {
                    return (false, take_finished_match(env_idx, slot, &config));
                }

                step_variant(&mut slot.variant, &action_map);
                let mut had_err = slot.variant.last_error().is_some();

                for (seat, disc) in follow_up_discards {
                    if !is_variant_done(&slot.variant) {
                        let mut m = HashMap::with_capacity(1);
                        m.insert(seat, disc);
                        step_variant(&mut slot.variant, &m);
                        had_err |= slot.variant.last_error().is_some();
                    }
                }

                advance_until_decision(&mut slot.variant, &config);
                slot.sync_trackers_and_stats();

                let finished = take_finished_match(env_idx, slot, &config);
                if finished.is_none() {
                    slot.pending = build_seat_decisions(&slot.variant, &config);
                }
                (had_err, finished)
            })
            .collect();

        self.collect_finished_and_maybe_reset(results)
    }

    /// Step all active environments in parallel given one exact `Action` per pending row.
    /// Ideal for mixed-seat evaluation (e.g. V5 exact red-5 Chi/Pon/Kan selection + Mortal exact `Action`).
    pub fn step_actions(&mut self, actions: &[Action]) -> Result<Vec<FinishedMatch>, String> {
        let total_pending: usize = self.slots.iter().map(|s| s.pending.len()).sum();
        if actions.len() != total_pending {
            return Err(format!(
                "expected {total_pending} actions for pending rows, got {}",
                actions.len()
            ));
        }

        let mut env_slices: Vec<(usize, &[Action])> = Vec::with_capacity(self.slots.len());
        let mut cursor = 0usize;
        for (env_idx, slot) in self.slots.iter().enumerate() {
            let k = slot.pending.len();
            env_slices.push((env_idx, &actions[cursor..cursor + k]));
            cursor += k;
        }

        let config = self.config;
        // Phase 1: Validate all submitted actions against `raw_legals` before mutating any slot.
        let mut validated: Vec<HashMap<u8, Action>> = Vec::with_capacity(self.slots.len());
        for (slot, &(env_idx, acts)) in self.slots.iter().zip(env_slices.iter()) {
            let mut action_map: HashMap<u8, Action> = HashMap::with_capacity(acts.len());
            for (d, act) in slot.pending.iter().zip(acts.iter()) {
                let matched = d
                    .raw_legals
                    .iter()
                    .find(|legal| action_matches_legal(act, legal, d.seat))
                    .ok_or_else(|| {
                        format!("env {env_idx} seat {}: illegal action {:?}", d.seat, act)
                    })?;
                action_map.insert(d.seat, matched.clone());
            }
            validated.push(action_map);
        }

        // Phase 2: Step all active environments in parallel without partial-error corruption.
        let results: Vec<(bool, Option<FinishedMatch>)> = self
            .slots
            .par_iter_mut()
            .zip(validated.into_par_iter().enumerate())
            .map(|(slot, (env_idx, action_map))| {
                if action_map.is_empty() {
                    return (false, take_finished_match(env_idx, slot, &config));
                }
                step_variant(&mut slot.variant, &action_map);
                let had_err = slot.variant.last_error().is_some();
                advance_until_decision(&mut slot.variant, &config);
                slot.sync_trackers_and_stats();

                let finished = take_finished_match(env_idx, slot, &config);
                if finished.is_none() {
                    slot.pending = build_seat_decisions(&slot.variant, &config);
                }
                (had_err, finished)
            })
            .collect();

        self.collect_finished_and_maybe_reset(results)
    }

    fn collect_finished_and_maybe_reset(
        &mut self,
        done_list: Vec<(bool, Option<FinishedMatch>)>,
    ) -> Result<Vec<FinishedMatch>, String> {
        // These slots have already been replaced manually; only current matches need auto-reset.
        let mut finished = std::mem::take(&mut self.finished_before_reset);
        self.games_finished += finished.len() as u64;
        let mut to_reset = Vec::new();
        for (had_err, opt_fm) in done_list {
            if had_err {
                self.illegal_action_count += 1;
            }
            if let Some(fm) = opt_fm {
                let env_idx = fm.env as usize;
                self.games_finished += 1;
                if !self.config.stop_on_done {
                    let new_seed = self.next_seed;
                    self.next_seed = self.next_seed.wrapping_add(self.seed_stride);
                    let new_gid = self.next_game_id;
                    self.next_game_id += 1;
                    to_reset.push((env_idx, new_seed, new_gid));
                }
                finished.push(fm);
            }
        }
        if !to_reset.is_empty() {
            let config = self.config;
            let preset_walls = &self.preset_walls;
            let rebuilt: Vec<(usize, EnvSlot)> = to_reset
                .into_par_iter()
                .map(|(env_idx, seed, gid)| (env_idx, new_slot(seed, gid, &config, preset_walls)))
                .collect();
            for (env_idx, slot) in rebuilt {
                self.slots[env_idx] = slot;
            }
        }
        Ok(finished)
    }
}

fn take_finished_match(
    env_idx: usize,
    slot: &mut EnvSlot,
    config: &ArenaEnvConfig,
) -> Option<FinishedMatch> {
    if slot.result_delivered || !is_variant_done(&slot.variant) {
        return None;
    }
    slot.result_delivered = true;
    slot.pending.clear();
    let scores = slot.variant.scores();
    let (ranks, payoffs_pt) = compute_ranks_and_payoffs(&scores, &config.rule);
    let stats = slot
        .stats_acc
        .take()
        .map(MatchStatsAccumulator::finalize)
        .unwrap_or_default();
    let mjai_log = if config.record_mjai_log {
        slot.variant.render_mjai_log()
    } else {
        Vec::new()
    };
    let events = if config.record_events {
        slot.variant.events().to_vec()
    } else {
        Vec::new()
    };
    Some(FinishedMatch {
        env: env_idx as u32,
        game_id: slot.game_id,
        seed: slot.seed,
        scores,
        ranks,
        payoffs_pt,
        stats,
        mjai_log,
        events,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec_env_stop_on_done_and_v5_tracker_and_kyoku_stats_work() {
        let cfg = ArenaEnvConfig {
            game_mode: 0, // 4p single round for quick unit test
            rule: GameRule::default_tenhou(),
            stop_on_done: true,
            enable_v5_tracker: true,
            track_kyoku_stats: true,
            record_mjai_log: true,
            ..Default::default()
        };
        let mut env = ArenaVecEnv::new_with_seeds(&[101, 202, 303, 404], cfg);
        let mut all_finished = Vec::new();
        let mut v5_calls = 0usize;

        for _ in 0..500 {
            if env.all_done() {
                break;
            }
            let batch = env.observe();
            assert!(!batch.is_empty());
            let v5 = env.observe_v5_batch(None).unwrap();
            assert_eq!(v5.rows.len(), batch.len());
            v5_calls += v5.rows.len();

            let mut acts = Vec::with_capacity(batch.len());
            for row_idx in 0..batch.len() {
                if let Some(imm) = v5.rows[row_idx].immediate_action_id {
                    acts.push(imm);
                } else {
                    let base = row_idx * batch.action_space;
                    let aid = (0..batch.action_space)
                        .find(|&a| batch.legal_mask[base + a])
                        .unwrap() as u16;
                    acts.push(aid);
                }
            }
            all_finished.extend(env.step(&acts).unwrap());
        }

        assert!(env.all_done());
        assert_eq!(all_finished.len(), 4);
        assert_eq!(env.illegal_action_count(), 0);
        assert!(v5_calls > 40);
        for fm in &all_finished {
            assert_eq!(fm.scores.len(), 4);
            assert!(fm.stats.kyokus.iter().all(|&k| k >= 1));
            assert!(!fm.mjai_log.is_empty());
        }

        // Manual reset of 2 slots with explicit seeds
        env.reset_envs(&[0, 2], Some(&[999, 1000])).unwrap();
        assert!(!env.all_done());
        assert!(!env.observe().is_empty());
    }

    #[test]
    fn vec_env_fused_riichi_discard_and_3p_work() {
        for (mode, fused) in [(0u8, true), (3u8, false), (3u8, true)] {
            let cfg = ArenaEnvConfig {
                game_mode: mode,
                rule: GameRule::default_tenhou(),
                stop_on_done: true,
                fuse_riichi_discard: fused,
                ..Default::default()
            };
            let mut env = ArenaVecEnv::new_with_seeds(&[7, 13], cfg);
            let mut finished = Vec::new();
            for _ in 0..500 {
                if env.all_done() {
                    break;
                }
                let b = env.observe();
                let mut acts = Vec::with_capacity(b.len());
                for r in 0..b.len() {
                    let base = r * b.action_space;
                    // Prefer fused riichi discard if available to exercise the fused path!
                    let aid = if fused {
                        (cfg.base_action_space()..b.action_space)
                            .find(|&a| b.legal_mask[base + a])
                            .or_else(|| (0..b.action_space).find(|&a| b.legal_mask[base + a]))
                            .unwrap()
                    } else {
                        (0..b.action_space)
                            .find(|&a| b.legal_mask[base + a])
                            .unwrap()
                    } as u16;
                    acts.push(aid);
                }
                finished.extend(env.step(&acts).unwrap());
            }
            assert!(env.all_done(), "mode={mode} fused={fused} did not finish");
            assert_eq!(finished.len(), 2);
            assert_eq!(env.illegal_action_count(), 0);
        }
    }

    #[test]
    fn vec_env_kuikae_forbidden_discards_uses_tile34_and_tsumogiri_prefers_drawn_tile() {
        let cfg = ArenaEnvConfig {
            game_mode: 0,
            rule: GameRule::default_tenhou(),
            stop_on_done: true,
            record_mjai_log: true,
            ..Default::default()
        };
        let mut env = ArenaVecEnv::new_with_seeds(&[42], cfg);

        // 1. Force a kuikae forbidden_discards entry with physical tid >= 34 (e.g. 1p=36, 4p=48)
        if let GameStateVariant::FourPlayer(s) = &mut env.slots[0].variant {
            let p0 = &mut s.players[0];
            p0.forbidden_discards.clear();
            p0.forbidden_discards.push(36); // 1p -> tile34 = 9
            p0.forbidden_discards.push(48); // 4p -> tile34 = 12
        }
        env.slots[0].pending = build_seat_decisions(&env.slots[0].variant, &cfg);
        let b = env.observe();
        assert!(
            b.forbidden_discards[9],
            "1p (tid=36) must set forbidden_discards[9]"
        );
        assert!(
            b.forbidden_discards[12],
            "4p (tid=48) must set forbidden_discards[12]"
        );
        assert!(!b.forbidden_discards[0], "must not mark unrelated tile34");

        // 2. Duplicate tile kind in hand + drawn_tile: picking that slot must discard drawn_tile (tsumogiri=true)
        let mut env2 = ArenaVecEnv::new_with_seeds(&[7], cfg);
        if let GameStateVariant::FourPlayer(s) = &mut env2.slots[0].variant {
            let p0 = &mut s.players[0];
            // Seat 0 holds 1m copy 0 (tid=0) in hand and drew 1m copy 1 (tid=1)
            p0.hand = vec![0, 1, 8, 12, 20, 24, 36, 40, 44, 60, 72, 84, 108, 112];
            p0.sync_cache();
            s.drawn_tile = Some(1);
            s.current_player = 0;
            s.active_players = vec![0];
            s.phase = Phase::WaitAct;
        }
        env2.slots[0].pending = build_seat_decisions(&env2.slots[0].variant, &cfg);
        let b2 = env2.observe();
        assert_eq!(b2.drawn_tile[0], 1);
        assert!(b2.legal_mask[0], "discard 1m (slot 0) must be legal");
        env2.step(&[0]).unwrap();
        if let GameStateVariant::FourPlayer(s) = &env2.slots[0].variant {
            assert_eq!(
                s.players[0].discards.last().copied(),
                Some(1),
                "must discard drawn_tile tid=1"
            );
            assert_eq!(
                s.players[0].discard_from_hand.last().copied(),
                Some(false),
                "discarding drawn duplicate must be tsumogiri (discard_from_hand == false)"
            );
        }
    }

    #[test]
    fn vec_env_preset_walls_multi_kyoku_and_validation() {
        let mut wall0: Vec<u8> = (0..136u8).collect();
        let mut wall1: Vec<u8> = (0..136u8).rev().collect();
        // Put distinct known tiles at dora indicator #0 (index 131) and first live draw (index 52)
        wall0.swap(131, 135);
        wall1.swap(131, 134);

        let cfg = ArenaEnvConfig {
            game_mode: 2, // 4p hanchan
            rule: GameRule::default_mleague(),
            stop_on_done: true,
            record_mjai_log: true,
            ..Default::default()
        };

        // Validation checks
        let bad_len = vec![vec![0u8; 135]];
        assert!(ArenaVecEnv::new_with_seeds_and_walls(&[1], cfg, bad_len).is_err());

        let mut dup = (0..136u8).collect::<Vec<_>>();
        dup[135] = 0;
        assert!(ArenaVecEnv::new_with_seeds_and_walls(&[1], cfg, vec![dup]).is_err());

        let mut oor = (0..136u8).collect::<Vec<_>>();
        oor[0] = 136;
        assert!(ArenaVecEnv::new_with_seeds_and_walls(&[1], cfg, vec![oor]).is_err());

        let cfg_3p = ArenaEnvConfig {
            game_mode: 5,
            rule: GameRule::default_sanma_tenhou(),
            stop_on_done: true,
            ..Default::default()
        };
        assert!(ArenaVecEnv::new_with_seeds_and_walls(&[1], cfg_3p, vec![wall0.clone()]).is_err());

        // Two tables with identical preset walls [wall0, wall1] + fallback to seeded RNG on kyoku >= 2
        let mut env = ArenaVecEnv::new_with_seeds_and_walls(
            &[4242, 4242],
            cfg,
            vec![wall0.clone(), wall1.clone()],
        )
        .expect("valid preset walls must construct ArenaVecEnv");

        // Verify kyoku 0 opening dora indicator (#0 = wall0[131]) and dealer's first draw (wall0[52])
        let b0 = env.observe();
        assert_eq!(b0.len(), 2);
        for r in 0..2 {
            assert_eq!(b0.dora_indicators[r * MAX_DORA], i16::from(wall0[131]));
            assert_eq!(b0.drawn_tile[r], i16::from(wall0[52]));
        }

        // Play both tables to full hanchan completion (exercising kyoku 0, kyoku 1, and RNG fallback >= 2)
        let mut finished = Vec::new();
        for _ in 0..5000 {
            if env.all_done() {
                break;
            }
            let b = env.observe();
            let mut acts = Vec::with_capacity(b.len());
            for r in 0..b.len() {
                let base = r * b.action_space;
                let aid = (0..b.action_space)
                    .find(|&a| b.legal_mask[base + a])
                    .unwrap() as u16;
                acts.push(aid);
            }
            finished.extend(env.step(&acts).unwrap());
        }
        assert!(env.all_done());
        assert_eq!(finished.len(), 2);
        assert_eq!(env.illegal_action_count(), 0);

        // Both slots followed identical deterministic actions on identical walls -> identical MJAI logs!
        assert_eq!(finished[0].mjai_log, finished[1].mjai_log);
        let start_kyokus: Vec<serde_json::Value> = finished[0]
            .mjai_log
            .iter()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .filter(|v| v.get("type").and_then(|t| t.as_str()) == Some("start_kyoku"))
            .collect();
        assert!(
            start_kyokus.len() >= 8,
            "hanchan must have at least 8 kyokus, got {}",
            start_kyokus.len()
        );
        // Verify kyoku 1 used wall1[131] as its dora marker!
        let expected_dora1 = arena_lut::parser::tid_to_mjai(wall1[131]);
        assert_eq!(
            start_kyokus[1].get("dora_marker").and_then(|v| v.as_str()),
            Some(expected_dora1.as_str())
        );
    }

    fn make_dealer_tenhou_wall() -> Vec<u8> {
        // 1m2m3m 4m5m6m 7m8m9m 1p2p3p + East pair
        let win_tiles: [u8; 14] = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 108, 109];
        let oya_slots: [usize; 14] = [0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35, 48, 52];
        let mut used = [false; 136];
        let mut wall = vec![u8::MAX; 136];
        for (&slot, &tid) in oya_slots.iter().zip(win_tiles.iter()) {
            wall[slot] = tid;
            used[tid as usize] = true;
        }
        let mut rem = (0..136u8).filter(|&t| !used[t as usize]);
        for cell in &mut wall {
            if *cell == u8::MAX {
                *cell = rem.next().unwrap();
            }
        }
        wall
    }

    #[test]
    fn vec_env_opening_auto_win_delivers_finished_match_and_auto_resets() {
        let tenhou_wall = make_dealer_tenhou_wall();

        // 1. stop_on_done = true: standard loop / step(&[]) delivers FinishedMatch once and marks all_done.
        let cfg_stop = ArenaEnvConfig {
            game_mode: 0, // 4p-red-single
            rule: GameRule::default_tenhou(),
            auto_win: true,
            stop_on_done: true,
            record_mjai_log: true,
            track_kyoku_stats: true,
            ..Default::default()
        };
        let mut env_stop =
            ArenaVecEnv::new_with_seeds_and_walls(&[7], cfg_stop, vec![tenhou_wall.clone()])
                .expect("tenhou wall must be valid");
        assert!(
            !env_stop.all_done(),
            "must remain not-all-done until FinishedMatch is delivered"
        );
        assert!(env_stop.observe().is_empty());
        assert_eq!(env_stop.games_finished(), 0);

        let finished = env_stop.step(&[]).unwrap();
        assert_eq!(finished.len(), 1);
        assert_eq!(env_stop.games_finished(), 1);
        assert!(env_stop.all_done());
        assert_eq!(finished[0].env, 0);
        assert_eq!(finished[0].game_id, 0);
        assert_eq!(finished[0].seed, 7);
        assert_eq!(finished[0].stats.wins[0], 1);
        assert!(finished[0].scores[0] > 25_000);
        assert!(finished[0].mjai_log.iter().any(|l| l.contains("\"hora\"")));
        assert!(
            finished[0]
                .mjai_log
                .iter()
                .any(|l| l.contains("\"end_game\""))
        );

        // Subsequent step(&[]) must not double-deliver.
        assert!(env_stop.step(&[]).unwrap().is_empty());
        assert_eq!(env_stop.games_finished(), 1);

        // step_actions(&[]) path also delivers after reset_envs.
        env_stop.reset_envs(&[0], Some(&[8])).unwrap();
        assert!(!env_stop.all_done());
        let finished_actions = env_stop.step_actions(&[]).unwrap();
        assert_eq!(finished_actions.len(), 1);
        assert_eq!(finished_actions[0].game_id, 1);
        assert_eq!(finished_actions[0].seed, 8);
        assert_eq!(env_stop.games_finished(), 2);
        assert!(env_stop.all_done());

        // 2. stop_on_done = false: delivers FinishedMatch and auto-starts next game on the slot.
        let cfg_cont = ArenaEnvConfig {
            stop_on_done: false,
            ..cfg_stop
        };
        let mut env_cont =
            ArenaVecEnv::new_with_seeds_and_walls(&[100], cfg_cont, vec![tenhou_wall])
                .expect("tenhou wall must be valid");
        let done1 = env_cont.step(&[]).unwrap();
        assert_eq!(done1.len(), 1);
        assert_eq!(done1[0].game_id, 0);
        assert_eq!(done1[0].seed, 100);
        assert_eq!(env_cont.games_finished(), 1);
        assert!(!env_cont.all_done());

        let done2 = env_cont.step(&[]).unwrap();
        assert_eq!(done2.len(), 1);
        assert_eq!(done2[0].game_id, 1);
        assert_eq!(done2[0].seed, 101);
        assert_eq!(env_cont.games_finished(), 2);
    }

    #[test]
    fn sanma_south_last_place_counts_under_south_4th() {
        let mut acc = MatchStatsAccumulator::new(3);
        acc.in_hand = true;
        acc.is_south = true;
        acc.start_ranks = [1, 2, 3, 0];
        acc.win_in_hand = [false, false, true, false];
        acc.di_in_hand = [false, true, true, false];
        acc.flush_hand();
        assert_eq!(acc.stats.south_mid_kyokus[1], 1);
        assert_eq!(acc.stats.south_mid_dealins[1], 1);
        assert_eq!(acc.stats.south_4th_kyokus[1], 0);
        assert_eq!(acc.stats.south_4th_kyokus[2], 1);
        assert_eq!(acc.stats.south_4th_wins[2], 1);
        assert_eq!(acc.stats.south_4th_dealins[2], 1);
        assert_eq!(acc.stats.south_mid_kyokus[2], 0);
    }

    #[test]
    fn resolve_mjai_rejects_standalone_reach_when_fused_and_step_actions_is_atomic() {
        let mut tenpai_wall = make_dealer_tenhou_wall();
        let pos_east = tenpai_wall.iter().position(|&t| t == 109).unwrap();
        let pos_south = tenpai_wall.iter().position(|&t| t == 112).unwrap();
        tenpai_wall.swap(pos_east, pos_south);
        let cfg_fused = ArenaEnvConfig {
            game_mode: 0,
            rule: GameRule::default_tenhou(),
            fuse_riichi_discard: true,
            stop_on_done: true,
            ..Default::default()
        };
        let env_fused =
            ArenaVecEnv::new_with_seeds_and_walls(&[7], cfg_fused, vec![tenpai_wall]).unwrap();
        let err = env_fused
            .resolve_mjai_action_id(0, 0, r#"{"type":"reach","actor":0}"#)
            .unwrap_err();
        assert!(err.contains("fuse_riichi_discard"));

        let cfg = ArenaEnvConfig {
            game_mode: 0,
            rule: GameRule::default_tenhou(),
            stop_on_done: true,
            ..Default::default()
        };
        let mut env = ArenaVecEnv::new_with_seeds(&[7, 8], cfg);
        let mut a0 = env.slots[0].pending[0].raw_legals[0].clone();
        a0.actor = None;
        let a1 = env.slots[1].pending[0].raw_legals[0].clone();
        let illegal = Action::new(ActionType::Discard, Some(255), vec![], None);
        let before = env.observe().concealed_tids;
        assert!(env.step_actions(&[a0.clone(), illegal]).is_err());
        assert_eq!(env.observe().concealed_tids, before);
        assert!(env.step_actions(&[a0, a1]).is_ok());
    }
}
