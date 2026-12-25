//! Incremental `O(1)`-per-event V6.2 feature tracker for 3-player Sanma.
//!
//! Avoids the `O(T^2)` per-kyoku event-replay overhead of [`crate::features_v6_sanma::build_v62_sanma_features`]
//! while remaining **bit-for-bit identical** on every `DefenseFeaturesV62Sanma` tensor (`tiles`,
//! `global_ctx[48]`, `opp_ctx[2, 48]`, `events[T, 84]`, `unknown_red`, `opp_hist`) across all
//! decision windows (`OwnTurn`, `AfterCall`, `CallResponse` for discard Pon/Kan/Ron, `KitaDeclared`,
//! and `KanDeclared`).

use crate::features_v6_sanma::{
    DefenseFeaturesV62Sanma, event_payload_v6_sanma, meld_primary_face_sanma,
    seat_draws_left_sanma, seat_ranks_3p,
};
use crate::observation::{DecisionPhase, DiscardOrigin, RiichiState};
use crate::sanma_obs::{InventorySanma, MeldKindSanma, PublicEventSanma, PublicObservationSanma};
use crate::sanma_schema::{
    EVENT_SANMA_DIM, GLOBAL_CTX_SANMA_DIM, GLOBAL_CTX_SANMA_V62_DIM, OPP_COUNT_3P,
    OPP_CTX_SANMA_DIM, OPP_CTX_SANMA_V62_DIM, SANMA27_COUNT, SANMA27_NORTH, SEAT_COUNT_3P,
    TILE_SANMA_DIM, TileFace29, dora_next_sanma27, suit_bucket_sanma27,
};
use crate::schema::Result;
use crate::style_tally::OPP_HIST_DIM;

#[inline]
fn near_sanma27(t: usize, delta: isize) -> Option<usize> {
    if t >= 18 {
        return None;
    }
    let suit = t / 9;
    let rank = (t % 9) as isize + delta;
    if (0..9).contains(&rank) {
        Some(suit * 9 + rank as usize)
    } else {
        None
    }
}

#[inline]
fn fill_offset_sanma(row: &mut [f32], offset_base: usize, t: usize, anchor: Option<usize>) {
    let Some(a) = anchor else {
        return;
    };
    if t < 18 && a < 18 && t / 9 == a / 9 {
        let d = (t % 9) as isize - (a % 9) as isize;
        if (-3..=3).contains(&d) {
            row[offset_base + (d + 3) as usize] = 1.0;
        }
    } else if t >= 18 && t == a {
        row[offset_base + 3] = 1.0;
    }
}

#[inline]
fn is_turn_advancing(ev: &PublicEventSanma) -> bool {
    !matches!(
        ev,
        PublicEventSanma::Dora { .. }
            | PublicEventSanma::RiichiDeclared { .. }
            | PublicEventSanma::RiichiEstablished { .. }
    )
}

#[inline]
fn is_transient_declaration(ev: &PublicEventSanma) -> bool {
    matches!(
        ev,
        PublicEventSanma::KanDeclared { .. } | PublicEventSanma::KitaDeclared { .. }
    )
}

/// Incremental per-kyoku Sanma V6.2 public-state & event-payload tracker.
///
/// Supports two usage patterns:
/// 1. **Streaming / RL (`push_event` + `extract_v62_with_trailing` / `extract_v62_into`)**: feed each
///    committed `PublicEventSanma` once in `O(1)` as the hand progresses, and pass any transient
///    `KanDeclared` / `KitaDeclared` via `trailing_events` during `CallResponse` windows without
///    mutating committed state (works even when `obs.events` is kept empty).
/// 2. **Observation sync (`extract_v62_from_obs`)**: incrementally consumes newly appended events
///    from `obs.events` (automatically handling trailing transient declarations or kyoku resets).
#[derive(Clone, Debug)]
pub struct KyokuTrackerSanma {
    rule_kita_ron_allowed: bool,
    committed_events: Vec<PublicEventSanma>,
    ev_rows: Vec<[f32; EVENT_SANMA_DIM]>,

    disc_cnt: [u16; SEAT_COUNT_3P],
    global_discards: u16,
    river_cnt: [[u8; SANMA27_COUNT]; SEAT_COUNT_3P],
    hand_cut: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],
    draw_cut: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],
    earliest_p: [[Option<u16>; SANMA27_COUNT]; SEAT_COUNT_3P],
    latest_p: [[Option<u16>; SANMA27_COUNT]; SEAT_COUNT_3P],
    earliest_g: [[Option<u16>; SANMA27_COUNT]; SEAT_COUNT_3P],
    latest_g: [[Option<u16>; SANMA27_COUNT]; SEAT_COUNT_3P],
    after_own_riichi: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],
    passed_after_riichi: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],
    since_last: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],
    passed_hand_chg: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],
    passed_pre_riichi: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],
    before_first_meld: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],
    after_first_meld: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],
    after_last_meld: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],
    before_first_kita: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],
    after_first_kita: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],
    after_last_kita: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],
    post_kita_hand_cut: [[bool; SANMA27_COUNT]; SEAT_COUNT_3P],

    riichi_at: [Option<u16>; SEAT_COUNT_3P],
    riichi_tile: [Option<usize>; SEAT_COUNT_3P],
    riichi_tsumogiri: [bool; SEAT_COUNT_3P],
    last_hand: [Option<usize>; SEAT_COUNT_3P],
    last_meld_discard: [Option<usize>; SEAT_COUNT_3P],
    streak: [u16; SEAT_COUNT_3P],
    recent_tsumo: [[bool; 6]; SEAT_COUNT_3P],
    recent_tsumo_len: [u8; SEAT_COUNT_3P],
    recent_tsumo_head: [u8; SEAT_COUNT_3P],
    first_meld_g: [u16; SEAT_COUNT_3P],
    last_meld_g: [u16; SEAT_COUNT_3P],
    disc_since_meld: [u16; SEAT_COUNT_3P],
    has_meld: [bool; SEAT_COUNT_3P],
    first_kita_g: [u16; SEAT_COUNT_3P],
    last_kita_g: [u16; SEAT_COUNT_3P],
    disc_since_kita: [u16; SEAT_COUNT_3P],
    has_kita: [bool; SEAT_COUNT_3P],
    post_kita_pending: [bool; SEAT_COUNT_3P],
    last_meld_was_open_pending_discard: [bool; SEAT_COUNT_3P],
    pending_pon_kuikae: [Option<usize>; SEAT_COUNT_3P],

    river_red5: [[bool; 2]; SEAT_COUNT_3P],
    river_red5_hand: [[bool; 2]; SEAT_COUNT_3P],

    /// Deferred cross-seat passed-furiten update `(actor, tile)` for the most recent `Discard`.
    /// Flushed upon the next turn-advancing event, or applied virtually on read unless the read
    /// is a `CallResponse` directly triggered by this discard.
    pending_discard_pass: Option<(usize, usize)>,
}

impl KyokuTrackerSanma {
    pub fn new(rule_kita_ron_allowed: bool) -> Self {
        Self {
            rule_kita_ron_allowed,
            committed_events: Vec::with_capacity(160),
            ev_rows: Vec::with_capacity(160),
            disc_cnt: [0; SEAT_COUNT_3P],
            global_discards: 0,
            river_cnt: [[0; SANMA27_COUNT]; SEAT_COUNT_3P],
            hand_cut: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            draw_cut: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            earliest_p: [[None; SANMA27_COUNT]; SEAT_COUNT_3P],
            latest_p: [[None; SANMA27_COUNT]; SEAT_COUNT_3P],
            earliest_g: [[None; SANMA27_COUNT]; SEAT_COUNT_3P],
            latest_g: [[None; SANMA27_COUNT]; SEAT_COUNT_3P],
            after_own_riichi: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            passed_after_riichi: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            since_last: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            passed_hand_chg: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            passed_pre_riichi: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            before_first_meld: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            after_first_meld: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            after_last_meld: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            before_first_kita: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            after_first_kita: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            after_last_kita: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            post_kita_hand_cut: [[false; SANMA27_COUNT]; SEAT_COUNT_3P],
            riichi_at: [None; SEAT_COUNT_3P],
            riichi_tile: [None; SEAT_COUNT_3P],
            riichi_tsumogiri: [false; SEAT_COUNT_3P],
            last_hand: [None; SEAT_COUNT_3P],
            last_meld_discard: [None; SEAT_COUNT_3P],
            streak: [0; SEAT_COUNT_3P],
            recent_tsumo: [[false; 6]; SEAT_COUNT_3P],
            recent_tsumo_len: [0; SEAT_COUNT_3P],
            recent_tsumo_head: [0; SEAT_COUNT_3P],
            first_meld_g: [0; SEAT_COUNT_3P],
            last_meld_g: [0; SEAT_COUNT_3P],
            disc_since_meld: [0; SEAT_COUNT_3P],
            has_meld: [false; SEAT_COUNT_3P],
            first_kita_g: [0; SEAT_COUNT_3P],
            last_kita_g: [0; SEAT_COUNT_3P],
            disc_since_kita: [0; SEAT_COUNT_3P],
            has_kita: [false; SEAT_COUNT_3P],
            post_kita_pending: [false; SEAT_COUNT_3P],
            last_meld_was_open_pending_discard: [false; SEAT_COUNT_3P],
            pending_pon_kuikae: [None; SEAT_COUNT_3P],
            river_red5: [[false; 2]; SEAT_COUNT_3P],
            river_red5_hand: [[false; 2]; SEAT_COUNT_3P],
            pending_discard_pass: None,
        }
    }

    /// Reset all per-kyoku accumulators in place while retaining `committed_events` / `ev_rows`
    /// heap capacity (zero reallocations across kyoku boundaries).
    pub fn reset(&mut self, rule_kita_ron_allowed: bool) {
        self.rule_kita_ron_allowed = rule_kita_ron_allowed;
        self.committed_events.clear();
        self.ev_rows.clear();
        self.disc_cnt = [0; SEAT_COUNT_3P];
        self.global_discards = 0;
        self.river_cnt = [[0; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.hand_cut = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.draw_cut = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.earliest_p = [[None; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.latest_p = [[None; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.earliest_g = [[None; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.latest_g = [[None; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.after_own_riichi = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.passed_after_riichi = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.since_last = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.passed_hand_chg = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.passed_pre_riichi = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.before_first_meld = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.after_first_meld = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.after_last_meld = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.before_first_kita = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.after_first_kita = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.after_last_kita = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.post_kita_hand_cut = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        self.riichi_at = [None; SEAT_COUNT_3P];
        self.riichi_tile = [None; SEAT_COUNT_3P];
        self.riichi_tsumogiri = [false; SEAT_COUNT_3P];
        self.last_hand = [None; SEAT_COUNT_3P];
        self.last_meld_discard = [None; SEAT_COUNT_3P];
        self.streak = [0; SEAT_COUNT_3P];
        self.recent_tsumo = [[false; 6]; SEAT_COUNT_3P];
        self.recent_tsumo_len = [0; SEAT_COUNT_3P];
        self.recent_tsumo_head = [0; SEAT_COUNT_3P];
        self.first_meld_g = [0; SEAT_COUNT_3P];
        self.last_meld_g = [0; SEAT_COUNT_3P];
        self.disc_since_meld = [0; SEAT_COUNT_3P];
        self.has_meld = [false; SEAT_COUNT_3P];
        self.first_kita_g = [0; SEAT_COUNT_3P];
        self.last_kita_g = [0; SEAT_COUNT_3P];
        self.disc_since_kita = [0; SEAT_COUNT_3P];
        self.has_kita = [false; SEAT_COUNT_3P];
        self.post_kita_pending = [false; SEAT_COUNT_3P];
        self.last_meld_was_open_pending_discard = [false; SEAT_COUNT_3P];
        self.pending_pon_kuikae = [None; SEAT_COUNT_3P];
        self.river_red5 = [[false; 2]; SEAT_COUNT_3P];
        self.river_red5_hand = [[false; 2]; SEAT_COUNT_3P];
        self.pending_discard_pass = None;
    }

    #[inline]
    pub fn committed_len(&self) -> usize {
        self.committed_events.len()
    }

    #[inline]
    pub fn global_discards(&self) -> u16 {
        self.global_discards
    }

    #[inline]
    pub fn pending_pon_kuikae(&self) -> [Option<usize>; SEAT_COUNT_3P] {
        self.pending_pon_kuikae
    }

    #[inline]
    fn flush_pending_discard_pass(&mut self) {
        if let Some((s, t)) = self.pending_discard_pass.take() {
            for o in 0..SEAT_COUNT_3P {
                if o == s {
                    continue;
                }
                self.since_last[o][t] = true;
                self.passed_hand_chg[o][t] = true;
                if self.riichi_at[o].is_some() {
                    self.passed_after_riichi[o][t] = true;
                }
            }
        }
    }

    /// Incrementally ingest one committed public Sanma event in `O(1)`.
    ///
    /// Live transient `KanDeclared` / `KitaDeclared` events during a `CallResponse` window should
    /// be supplied via `trailing_events` in [`Self::extract_v62_with_trailing`] / [`Self::extract_v62_into`]
    /// rather than pushed here; historical declarations retained inside a replay log remain
    /// accumulator no-ops (matching `build_v62_sanma_features`) while flushing any prior discard pass.
    pub fn push_event(&mut self, ev: &PublicEventSanma) {
        if is_turn_advancing(ev) {
            self.flush_pending_discard_pass();
        }

        let mut is_disc_after_kita = false;
        match ev {
            PublicEventSanma::Draw { .. }
            | PublicEventSanma::KanDeclared { .. }
            | PublicEventSanma::KitaDeclared { .. }
            | PublicEventSanma::RiichiDeclared { .. }
            | PublicEventSanma::RiichiEstablished { .. }
            | PublicEventSanma::Dora { .. } => {}
            PublicEventSanma::Discard {
                actor,
                face,
                origin,
                declares_riichi,
            } => {
                let s = actor.index();
                let t = face.tile_type().index();
                let p_turn = self.disc_cnt[s];
                self.disc_cnt[s] += 1;
                self.global_discards += 1;
                let g_turn = self.global_discards;

                self.river_cnt[s][t] += 1;
                if *declares_riichi && self.riichi_at[s].is_none() {
                    self.passed_pre_riichi[s] = self.passed_hand_chg[s];
                }
                if *origin == DiscardOrigin::Hand {
                    self.hand_cut[s][t] = true;
                    self.last_hand[s] = Some(t);
                    self.streak[s] = 0;
                    self.passed_hand_chg[s].fill(false);
                } else if *origin == DiscardOrigin::Draw {
                    self.draw_cut[s][t] = true;
                    self.streak[s] = self.streak[s].saturating_add(1);
                } else {
                    self.streak[s] = 0;
                    self.passed_hand_chg[s].fill(false);
                }
                if self.post_kita_pending[s] {
                    is_disc_after_kita = true;
                    self.post_kita_pending[s] = false;
                    if *origin == DiscardOrigin::Hand {
                        self.post_kita_hand_cut[s][t] = true;
                    }
                }
                if self.last_meld_was_open_pending_discard[s] {
                    self.last_meld_discard[s] = Some(t);
                    self.last_meld_was_open_pending_discard[s] = false;
                }
                self.pending_pon_kuikae[s] = None;

                if self.earliest_p[s][t].is_none() {
                    self.earliest_p[s][t] = Some(p_turn);
                }
                self.latest_p[s][t] = Some(p_turn);
                if self.earliest_g[s][t].is_none() {
                    self.earliest_g[s][t] = Some(g_turn);
                }
                self.latest_g[s][t] = Some(g_turn);

                if self.riichi_at[s].is_none() {
                    let is_draw = *origin == DiscardOrigin::Draw;
                    let len = usize::from(self.recent_tsumo_len[s]);
                    if len < 6 {
                        let idx = (usize::from(self.recent_tsumo_head[s]) + len) % 6;
                        self.recent_tsumo[s][idx] = is_draw;
                        self.recent_tsumo_len[s] += 1;
                    } else {
                        let head = usize::from(self.recent_tsumo_head[s]);
                        self.recent_tsumo[s][head] = is_draw;
                        self.recent_tsumo_head[s] = ((head + 1) % 6) as u8;
                    }
                } else {
                    self.after_own_riichi[s][t] = true;
                }
                if *declares_riichi && self.riichi_at[s].is_none() {
                    self.riichi_at[s] = Some(p_turn);
                    self.riichi_tile[s] = Some(t);
                    self.riichi_tsumogiri[s] = *origin == DiscardOrigin::Draw;
                }

                if self.has_meld[s] {
                    self.after_first_meld[s][t] = true;
                    self.after_last_meld[s][t] = true;
                    self.disc_since_meld[s] += 1;
                } else {
                    self.before_first_meld[s][t] = true;
                }
                if self.has_kita[s] {
                    self.after_first_kita[s][t] = true;
                    self.after_last_kita[s][t] = true;
                    self.disc_since_kita[s] += 1;
                } else {
                    self.before_first_kita[s][t] = true;
                }

                if let Some(su) = face.red_suit() {
                    self.river_red5[s][su] = true;
                    if *origin == DiscardOrigin::Hand {
                        self.river_red5_hand[s][su] = true;
                    }
                }

                self.since_last[s].fill(false);
                self.pending_discard_pass = Some((s, t));
            }
            PublicEventSanma::Meld { actor, meld } => {
                let s = actor.index();
                if !self.has_meld[s] {
                    self.has_meld[s] = true;
                    self.first_meld_g[s] = self.global_discards.max(1);
                }
                self.last_meld_g[s] = self.global_discards.max(1);
                self.disc_since_meld[s] = 0;
                self.after_last_meld[s].fill(false);
                self.passed_hand_chg[s].fill(false);
                if meld.kind == MeldKindSanma::AddedKan
                    && let Some(&f) = meld.tiles.last()
                {
                    let t = f.tile_type().index();
                    for o in 0..SEAT_COUNT_3P {
                        if o != s {
                            if self.riichi_at[o].is_some() {
                                self.passed_after_riichi[o][t] = true;
                            }
                            self.since_last[o][t] = true;
                            self.passed_hand_chg[o][t] = true;
                        }
                    }
                }
                if meld.kind.is_open() {
                    self.last_meld_was_open_pending_discard[s] = true;
                }
                if meld.kind == MeldKindSanma::Pon {
                    self.pending_pon_kuikae[s] =
                        meld_primary_face_sanma(meld).map(|f| f.tile_type().index());
                } else {
                    self.pending_pon_kuikae[s] = None;
                }
            }
            PublicEventSanma::Kita { actor } => {
                let s = actor.index();
                if !self.has_kita[s] {
                    self.has_kita[s] = true;
                    self.first_kita_g[s] = self.global_discards.max(1);
                }
                self.last_kita_g[s] = self.global_discards.max(1);
                self.disc_since_kita[s] = 0;
                self.after_last_kita[s].fill(false);
                self.post_kita_pending[s] = true;
                self.passed_hand_chg[s].fill(false);
                if self.rule_kita_ron_allowed {
                    let nt = usize::from(SANMA27_NORTH);
                    for o in 0..SEAT_COUNT_3P {
                        if o != s {
                            if self.riichi_at[o].is_some() {
                                self.passed_after_riichi[o][nt] = true;
                            }
                            self.since_last[o][nt] = true;
                            self.passed_hand_chg[o][nt] = true;
                        }
                    }
                }
            }
        }

        self.committed_events.push(ev.clone());
        self.ev_rows
            .push(event_payload_v6_sanma(ev, is_disc_after_kita));
    }

    /// Incrementally synchronizes against `obs.events` and emits V6.2 features bit-exact with
    /// [`crate::features_v6_sanma::build_v62_sanma_features`].
    ///
    /// Trailing transient `KanDeclared` / `KitaDeclared` events (and any subsequent metadata events)
    /// are applied as a read-only suffix so committed tracker state stays valid if the declaration
    /// resolves into `Meld` / `Kita` on the next step.
    pub fn extract_v62_from_obs(
        &mut self,
        obs: &PublicObservationSanma,
        window: usize,
    ) -> Result<DefenseFeaturesV62Sanma> {
        // Split `obs.events` into committed prefix vs optional trailing transient declaration slice.
        // Only split when the LAST turn-advancing event is a transient declaration so historical
        // `KanDeclared`/`KitaDeclared` entries preceding later committed events stay in `committed_slice`.
        let transient_start = match crate::sanma_obs::last_turn_event_index(&obs.events) {
            Some(idx) if is_transient_declaration(&obs.events[idx]) => idx,
            _ => obs.events.len(),
        };
        let committed_slice = &obs.events[..transient_start];
        let trailing_slice = &obs.events[transient_start..];

        let prefix_matches = self.rule_kita_ron_allowed == obs.rule_kita_ron_allowed
            && committed_slice.len() >= self.committed_events.len()
            && committed_slice[..self.committed_events.len()] == self.committed_events[..];
        if !prefix_matches {
            self.reset(obs.rule_kita_ron_allowed);
        }
        for ev in &committed_slice[self.committed_events.len()..] {
            self.push_event(ev);
        }

        self.extract_v62_with_trailing(obs, window, trailing_slice)
    }

    /// Pure read-only extraction of V6.2 features given committed tracker state plus an optional
    /// trailing transient slice (e.g. `[KanDeclared]` or `[KitaDeclared]`).
    pub fn extract_v62_with_trailing(
        &self,
        obs: &PublicObservationSanma,
        window: usize,
        trailing_events: &[PublicEventSanma],
    ) -> Result<DefenseFeaturesV62Sanma> {
        let mut out = DefenseFeaturesV62Sanma {
            tiles: Vec::with_capacity(OPP_COUNT_3P * SANMA27_COUNT * TILE_SANMA_DIM),
            global_ctx: [0.0f32; GLOBAL_CTX_SANMA_V62_DIM],
            opp_ctx: [[0.0f32; OPP_CTX_SANMA_V62_DIM]; OPP_COUNT_3P],
            events: Vec::with_capacity((self.ev_rows.len() + trailing_events.len()).min(window)),
            unknown_red: [false; 2],
            opp_hist: [[0.0f32; OPP_HIST_DIM]; OPP_COUNT_3P],
            candidates: Vec::new(),
            window,
        };
        self.extract_v62_into(obs, window, trailing_events, &mut out)?;
        Ok(out)
    }

    /// Zero-reallocation reusable-buffer extraction of V6.2 features for high-throughput RL rollouts.
    pub fn extract_v62_into(
        &self,
        obs: &PublicObservationSanma,
        window: usize,
        trailing_events: &[PublicEventSanma],
        out: &mut DefenseFeaturesV62Sanma,
    ) -> Result<()> {
        let inv: InventorySanma = obs.validate_with_trailing(trailing_events)?;

        let mut own_hand_cnt = [0u8; SANMA27_COUNT];
        let mut own_hand_red5 = [false; 2];
        for &f in &obs.own_hand {
            own_hand_cnt[f.tile_type().index()] += 1;
            if let Some(su) = f.red_suit() {
                own_hand_red5[su] = true;
            }
        }

        let mut dora_ind_cnt = [0u8; SANMA27_COUNT];
        let mut dora_cnt = [0u8; SANMA27_COUNT];
        let mut ind_red5 = [false; 2];
        for &f in &obs.dora_indicators {
            let t = f.tile_type().index();
            dora_ind_cnt[t] += 1;
            dora_cnt[dora_next_sanma27(t)] += 1;
            if let Some(su) = f.red_suit() {
                ind_red5[su] = true;
            }
        }

        let trailing_has_turn = trailing_events.iter().any(is_turn_advancing);
        // Suppress pending discard's cross-seat pass ONLY when we are in `CallResponse` directly
        // triggered by that discard (no turn-advancing trailing declaration after it).
        let apply_pending_discard = self
            .pending_discard_pass
            .filter(|_| obs.phase != DecisionPhase::CallResponse || trailing_has_turn);

        let eff_since_last = |s: usize, t: usize| -> bool {
            self.since_last[s][t]
                || matches!(apply_pending_discard, Some((ps, pt)) if ps != s && pt == t)
        };
        let eff_passed_hand_chg = |s: usize, t: usize| -> bool {
            self.passed_hand_chg[s][t]
                || matches!(apply_pending_discard, Some((ps, pt)) if ps != s && pt == t)
        };
        let eff_passed_after_riichi = |s: usize, t: usize| -> bool {
            self.passed_after_riichi[s][t]
                || matches!(
                    apply_pending_discard,
                    Some((ps, pt)) if ps != s && pt == t && self.riichi_at[s].is_some()
                )
        };

        // Slice event window into reusable output buffer without copying dropped events.
        let total_ev = self.ev_rows.len() + trailing_events.len();
        let keep_from = total_ev.saturating_sub(window);
        out.events.clear();
        let needed_ev = total_ev.min(window);
        if out.events.capacity() < needed_ev {
            out.events.reserve(needed_ev - out.events.capacity());
        }
        if keep_from < self.ev_rows.len() {
            out.events.extend_from_slice(&self.ev_rows[keep_from..]);
        }
        for (i, ev) in trailing_events.iter().enumerate() {
            let idx = self.ev_rows.len() + i;
            if idx >= keep_from {
                out.events.push(event_payload_v6_sanma(ev, false));
            }
        }

        // Per-seat meld & red5 summaries from authoritative PublicSeatSanma.
        let mut melded_total = [[0u8; SANMA27_COUNT]; SEAT_COUNT_3P];
        let mut melded_kind = [[[0u8; SANMA27_COUNT]; 4]; SEAT_COUNT_3P];
        let mut visible_melds_table = [0u8; SANMA27_COUNT];
        let mut called_in_meld = [[0u8; SANMA27_COUNT]; SEAT_COUNT_3P];
        let mut consumed_in_meld = [[0u8; SANMA27_COUNT]; SEAT_COUNT_3P];
        let mut meld_suits = [[0u8; 4]; SEAT_COUNT_3P];
        let mut meld_red5 = [[false; 2]; SEAT_COUNT_3P];
        let mut meld_vis_dora = [0u8; SEAT_COUNT_3P];
        let mut meld_honours = [false; SEAT_COUNT_3P];
        let mut open_melds = [0u8; SEAT_COUNT_3P];
        let mut kuikae_blocked = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
        let mut unclaimed_river_red5 = [[false; 2]; SEAT_COUNT_3P];

        for (s, seat) in obs.seats.iter().enumerate() {
            for d in &seat.discards {
                if !d.claimed
                    && let Some(su) = d.face.red_suit()
                {
                    unclaimed_river_red5[s][su] = true;
                }
            }
            for m in &seat.melds {
                if m.kind.is_open() {
                    open_melds[s] += 1;
                }
                let primary = meld_primary_face_sanma(m);
                let mut marked_primary = false;
                for &f in &m.tiles {
                    let t = f.tile_type().index();
                    melded_total[s][t] += 1;
                    melded_kind[s][m.kind.index()][t] += 1;
                    visible_melds_table[t] += 1;
                    meld_suits[s][suit_bucket_sanma27(t)] += 1;
                    if t >= 20 {
                        meld_honours[s] = true;
                    }
                    meld_vis_dora[s] = meld_vis_dora[s].saturating_add(dora_cnt[t]);
                    if let Some(su) = f.red_suit() {
                        meld_red5[s][su] = true;
                        meld_vis_dora[s] = meld_vis_dora[s].saturating_add(1);
                    }
                    if !marked_primary && Some(f) == primary {
                        called_in_meld[s][t] += 1;
                        marked_primary = true;
                    } else {
                        consumed_in_meld[s][t] += 1;
                    }
                }
            }
            if let Some(kt) = self.pending_pon_kuikae[s] {
                kuikae_blocked[s][kt] = true;
            }
        }

        let last_turn_ev = trailing_events
            .iter()
            .rfind(|ev| is_turn_advancing(ev))
            .or_else(|| {
                self.committed_events
                    .iter()
                    .rfind(|ev| is_turn_advancing(ev))
            });

        if inv.pending_kan_present
            && let Some(PublicEventSanma::KanDeclared { actor, meld }) = last_turn_ev
        {
            let kan_s = actor.index();
            let mut add_pending_face = |f: TileFace29| {
                let t = f.tile_type().index();
                visible_melds_table[t] += 1;
                meld_vis_dora[kan_s] = meld_vis_dora[kan_s].saturating_add(dora_cnt[t]);
                if let Some(su) = f.red_suit() {
                    meld_red5[kan_s][su] = true;
                    meld_vis_dora[kan_s] = meld_vis_dora[kan_s].saturating_add(1);
                }
            };
            match meld.kind {
                MeldKindSanma::AddedKan => {
                    if let Some(&added) = meld.tiles.last() {
                        add_pending_face(added);
                    }
                }
                MeldKindSanma::ClosedKan => {
                    for &f in &meld.tiles {
                        add_pending_face(f);
                    }
                }
                _ => {}
            }
        }

        let scores = [obs.seats[0].score, obs.seats[1].score, obs.seats[2].score];
        let (ranks, ordered_scores) = seat_ranks_3p(&scores, obs.dealer.index(), obs.kyoku);
        let is_all_last = (obs.round_wind == 1 && obs.kyoku == 3) || obs.round_wind >= 2;
        let is_south2_plus = (obs.round_wind == 1 && obs.kyoku >= 2) || obs.round_wind >= 2;
        let under_40k_all_last = is_all_last && ordered_scores[0] < 40_000;
        let honba_ron_unit = if obs.rule_honba_200 { 200 } else { 300 };
        let pot_bonus = i32::from(obs.honba) * honba_ron_unit + i32::from(obs.riichi_sticks) * 1000;
        let table_kita_count: u8 = obs
            .seats
            .iter()
            .map(|s| s.kita_count)
            .sum::<u8>()
            .saturating_add(inv.pending_kita_count);

        // 1. global_ctx [48]
        let mut global_ctx = [0.0f32; GLOBAL_CTX_SANMA_V62_DIM];
        global_ctx[usize::from(obs.round_wind.min(2))] = 1.0;
        global_ctx[3 + usize::from(obs.kyoku.saturating_sub(1).min(2))] = 1.0;
        global_ctx[6] =
            (f32::from(obs.round_wind.min(2)) * 3.0 + f32::from(obs.kyoku.saturating_sub(1))) / 5.0;
        global_ctx[7] = f32::from(is_all_last);
        global_ctx[8] = f32::from(is_south2_plus);
        global_ctx[9] = f32::from(under_40k_all_last);
        global_ctx[10] = f32::from(obs.honba.min(10)) / 5.0;
        global_ctx[11] = f32::from(obs.riichi_sticks.min(10)) / 5.0;
        global_ctx[12] = (pot_bonus.clamp(0, 10_000) as f32) / 5000.0;
        global_ctx[13] = f32::from(obs.live_wall_remaining) / 55.0;
        global_ctx[14] = f32::from(obs.live_wall_remaining <= 12);
        global_ctx[15] = f32::from(obs.live_wall_remaining <= 6);
        global_ctx[16] = (obs.dora_indicators.len() as f32) / 5.0;
        global_ctx[17] = f32::from(obs.seats[0].kita_count) / 4.0;
        global_ctx[18] = f32::from(table_kita_count) / 4.0;
        global_ctx[19] = f32::from(obs.rule_tsumo_zon);
        global_ctx[20] = f32::from(obs.rule_honba_200);
        global_ctx[21] = f32::from(obs.rule_kita_ron_allowed);
        global_ctx[22] = f32::from(obs.domain_is_alt);
        global_ctx[23] = f32::from(obs.phase == DecisionPhase::CallResponse);
        global_ctx[24] = f32::from(obs.phase == DecisionPhase::AfterCall);
        global_ctx[25] = f32::from(obs.seats[0].riichi == RiichiState::Established);
        global_ctx[26] = f32::from(obs.seats[0].riichi == RiichiState::Pending);
        let self_since_r = self.riichi_at[0]
            .map(|r| self.disc_cnt[0].saturating_sub(r))
            .unwrap_or(0);
        global_ctx[27] = (f32::from(self_since_r) / 20.0).min(2.0);
        global_ctx[28] = (obs.seats[0].melds.len() as f32) / 4.0;
        global_ctx[29] = f32::from(open_melds[0] > 0);
        global_ctx[30] = f32::from(obs.dealer.index() == 0);
        global_ctx[31] = ((i64::from(scores[0]) - 35_000) as f32 / 35_000.0).clamp(-2.0, 2.5);
        global_ctx[32 + ranks[0]] = 1.0;
        global_ctx[35] = (f32::from(self.disc_cnt[0]) / 20.0).min(2.0);
        global_ctx[36] = f32::from(self.streak[0].min(8)) / 8.0;
        global_ctx[37] = (usize::from(meld_red5[0][0]) + usize::from(meld_red5[0][1])) as f32 / 2.0;
        global_ctx[38] = f32::from(inv.pending_kita_count > 0);
        global_ctx[39] = f32::from(inv.pending_kan_present);

        let mut unseen_dora = u16::from(inv.unknown_red[0]) + u16::from(inv.unknown_red[1]);
        let mut own_hand_dora = u16::from(own_hand_red5[0]) + u16::from(own_hand_red5[1]);
        for t in 0..SANMA27_COUNT {
            unseen_dora += u16::from(inv.unknown[t]) * u16::from(dora_cnt[t]);
            own_hand_dora += u16::from(own_hand_cnt[t]) * u16::from(dora_cnt[t]);
        }
        let nt = usize::from(SANMA27_NORTH);
        let own_kita_dora =
            u16::from(obs.seats[0].kita_count) * u16::from(1u8.saturating_add(dora_cnt[nt]));
        let actor_rel = obs.actor.raw();
        global_ctx[GLOBAL_CTX_SANMA_DIM] = (f32::from(unseen_dora) / 12.0).min(2.0);
        global_ctx[GLOBAL_CTX_SANMA_DIM + 1] = f32::from(inv.unknown[nt]) / 4.0;
        global_ctx[GLOBAL_CTX_SANMA_DIM + 2] = f32::from(dora_cnt[nt]) / 4.0;
        global_ctx[GLOBAL_CTX_SANMA_DIM + 3] =
            (f32::from(own_hand_dora + u16::from(meld_vis_dora[0]) + own_kita_dora) / 12.0)
                .min(2.0);
        global_ctx[GLOBAL_CTX_SANMA_DIM + 4] =
            ((12_000 - i64::from(scores[0])) as f32 / 12_000.0).clamp(0.0, 1.5);
        global_ctx[GLOBAL_CTX_SANMA_DIM + 5] =
            ((40_000 - i64::from(scores[0])) as f32 / 20_000.0).clamp(-2.0, 2.5);
        global_ctx[GLOBAL_CTX_SANMA_DIM + 6] =
            f32::from(seat_draws_left_sanma(obs.live_wall_remaining, actor_rel, 0)) / 19.0;
        global_ctx[GLOBAL_CTX_SANMA_DIM + 7] =
            f32::from(self.river_cnt[1][nt] > 0 || self.river_cnt[2][nt] > 0);

        let pending_kita_actor: Option<usize> = if obs.phase == DecisionPhase::CallResponse
            && let Some(PublicEventSanma::KitaDeclared { actor }) = last_turn_ev
        {
            Some(actor.index())
        } else {
            None
        };

        // 2. opp_ctx [2, 48] & tiles [2, 27, 96] (reuse `out.tiles` buffer in place)
        let mut opp_ctx = [[0.0f32; OPP_CTX_SANMA_V62_DIM]; OPP_COUNT_3P];
        let tiles_len = OPP_COUNT_3P * SANMA27_COUNT * TILE_SANMA_DIM;
        out.tiles.clear();
        out.tiles.resize(tiles_len, 0.0f32);
        let tiles = &mut out.tiles;

        for (oi, oc) in opp_ctx.iter_mut().enumerate() {
            let s = oi + 1;
            let other_opp = 3 - s;
            let seat = &obs.seats[s];
            let r_idx = match seat.riichi {
                RiichiState::None => 0,
                RiichiState::Pending => 1,
                RiichiState::Established => 2,
            };
            oc[r_idx] = 1.0;
            oc[3] = (seat.melds.len() as f32) / 4.0;
            oc[4] = f32::from(open_melds[s]) / 4.0;
            oc[5] = (f32::from(self.disc_cnt[s]) / 20.0).min(2.0);
            oc[6] = f32::from(seat.concealed_slots) / 13.0;
            let since_r = self.riichi_at[s]
                .map(|r| self.disc_cnt[s].saturating_sub(r))
                .unwrap_or(0);
            oc[7] = (f32::from(since_r) / 20.0).min(2.0);
            oc[8] = f32::from(self.streak[s].min(8)) / 8.0;
            oc[9] = f32::from(obs.dealer.index() == s);
            let other_r = (0..SEAT_COUNT_3P)
                .filter(|&o| o != s && obs.seats[o].riichi != RiichiState::None)
                .count();
            oc[10] = (other_r as f32) / 2.0;
            oc[11] = f32::from(meld_honours[s]);
            oc[12] = f32::from(self.riichi_tsumogiri[s]);
            let rlen = usize::from(self.recent_tsumo_len[s]);
            if rlen > 0 {
                let mut hits = 0usize;
                let head = usize::from(self.recent_tsumo_head[s]);
                for k in 0..rlen {
                    if self.recent_tsumo[s][(head + k) % 6] {
                        hits += 1;
                    }
                }
                oc[13] = (hits as f32) / (rlen as f32);
                oc[14] = (rlen as f32) / 6.0;
            }
            oc[15] = ((i64::from(scores[s]) - 35_000) as f32 / 35_000.0).clamp(-2.0, 2.5);
            let diff_self = i64::from(scores[s]) - i64::from(scores[0]);
            oc[16] = (diff_self as f32 / 25_000.0).clamp(-2.0, 2.0);
            oc[17] = (diff_self as f32 / 4000.0).tanh();
            let rs = ranks[s];
            oc[18 + rs] = 1.0;
            let gap_above = if rs == 0 {
                0i64
            } else {
                i64::from(ordered_scores[rs - 1]) - i64::from(scores[s])
            };
            let gap_below = if rs == 2 {
                0i64
            } else {
                i64::from(scores[s]) - i64::from(ordered_scores[rs + 1])
            };
            let gap_1st = i64::from(ordered_scores[0]) - i64::from(scores[s]);
            let gap_3rd = i64::from(scores[s]) - i64::from(ordered_scores[2]);
            oc[21] = (gap_above as f32 / 20_000.0).clamp(0.0, 2.0);
            oc[22] = (((gap_above - i64::from(pot_bonus)).max(0)) as f32 / 4000.0).tanh();
            oc[23] = (gap_below as f32 / 20_000.0).clamp(0.0, 2.0);
            oc[24] = (gap_below as f32 / 4000.0).tanh();
            oc[25] = (gap_1st as f32 / 25_000.0).clamp(0.0, 2.0);
            oc[26] = (gap_3rd as f32 / 25_000.0).clamp(0.0, 2.0);
            oc[27] =
                f32::from(is_all_last && obs.dealer.index() == s && rs == 0 && scores[s] >= 40_000);
            oc[28] = (usize::from(meld_red5[s][0]) + usize::from(meld_red5[s][1])) as f32 / 2.0;
            oc[29] = (usize::from(self.river_red5[s][0]) + usize::from(self.river_red5[s][1]))
                as f32
                / 2.0;
            oc[30] = (f32::from(meld_vis_dora[s]) / 8.0).min(2.0);
            let kita_dora_han = seat
                .kita_count
                .saturating_mul(1u8.saturating_add(dora_cnt[nt]));
            oc[31] = f32::from(seat.kita_count) / 4.0;
            oc[32] = (f32::from(kita_dora_han) / 8.0).min(2.0);
            oc[33] = (f32::from(meld_vis_dora[s].saturating_add(kita_dora_han)) / 12.0).min(2.0);
            oc[34] = (f32::from(self.first_meld_g[s]) / 55.0).min(2.0);
            oc[35] = (f32::from(self.last_meld_g[s]) / 55.0).min(2.0);
            oc[36] = (f32::from(self.disc_since_meld[s]) / 20.0).min(2.0);
            oc[37] = (f32::from(self.first_kita_g[s]) / 55.0).min(2.0);
            oc[38] = (f32::from(self.last_kita_g[s]) / 55.0).min(2.0);
            oc[39] = (f32::from(self.disc_since_kita[s]) / 20.0).min(2.0);

            oc[OPP_CTX_SANMA_DIM] =
                ((12_000 - i64::from(scores[s])) as f32 / 12_000.0).clamp(0.0, 1.5);
            oc[OPP_CTX_SANMA_DIM + 1] =
                ((40_000 - i64::from(scores[s])) as f32 / 20_000.0).clamp(-2.0, 2.5);
            oc[OPP_CTX_SANMA_DIM + 2] = f32::from(self.river_cnt[s][nt] > 0);
            oc[OPP_CTX_SANMA_DIM + 3] = f32::from(self.after_own_riichi[s][nt]);
            oc[OPP_CTX_SANMA_DIM + 4] = (f32::from(self.streak[s]) / 18.0).min(1.5);
            oc[OPP_CTX_SANMA_DIM + 5] = f32::from(seat_draws_left_sanma(
                obs.live_wall_remaining,
                actor_rel,
                s as u8,
            )) / 19.0;
            oc[OPP_CTX_SANMA_DIM + 6] =
                ((i64::from(scores[s]) - i64::from(scores[other_opp])) as f32 / 25_000.0)
                    .clamp(-2.0, 2.0);
            oc[OPP_CTX_SANMA_DIM + 7] = f32::from(pending_kita_actor == Some(s));

            let meld_tiles_sum: f32 = meld_suits[s]
                .iter()
                .map(|&c| f32::from(c))
                .sum::<f32>()
                .max(1.0);
            let mut river_suits = [0u16; 4];
            for t in 0..SANMA27_COUNT {
                river_suits[suit_bucket_sanma27(t)] += u16::from(self.river_cnt[s][t]);
            }
            let river_sum: f32 = river_suits
                .iter()
                .map(|&c| f32::from(c))
                .sum::<f32>()
                .max(1.0);

            let is_safe_tile =
                |tt: usize| -> bool { self.river_cnt[s][tt] > 0 || eff_passed_after_riichi(s, tt) };

            for t in 0..SANMA27_COUNT {
                let off = (oi * SANMA27_COUNT + t) * TILE_SANMA_DIM;
                let row = &mut tiles[off..off + TILE_SANMA_DIM];
                if t < 18 {
                    row[0] = 1.0;
                    row[2 + (t % 9)] = 1.0;
                } else if t == 18 {
                    row[1] = 1.0;
                    row[2] = 1.0;
                } else if t == 19 {
                    row[1] = 1.0;
                    row[10] = 1.0;
                } else if t < 23 {
                    row[11] = 1.0;
                } else if t == 23 {
                    row[12] = 1.0;
                } else {
                    row[13] = 1.0;
                }
                if t == 20 + usize::from(seat.wind) {
                    row[14] = 1.0;
                }
                if t == 20 + usize::from(obs.round_wind) {
                    row[15] = 1.0;
                }
                row[16] = f32::from(dora_cnt[t]) / 4.0;
                row[17] = f32::from(inv.unknown[t]) / 4.0;
                row[18] = f32::from(inv.unknown[t] == 0);
                row[19] = f32::from(inv.unknown[t] == 1);
                for (di, &d) in [-2isize, -1, 1, 2].iter().enumerate() {
                    if let Some(nt2) = near_sanma27(t, d) {
                        row[20 + di] = f32::from(inv.unknown[nt2]) / 4.0;
                        if self.river_cnt[s][nt2] > 0 {
                            row[49 + di] = 1.0;
                        }
                    }
                }
                row[24] = f32::from(own_hand_cnt[t]) / 4.0;
                let pub_vis = 4u8
                    .saturating_sub(inv.unknown[t])
                    .saturating_sub(own_hand_cnt[t]);
                row[25] = f32::from(pub_vis) / 4.0;
                row[26] = f32::from(dora_ind_cnt[t]) / 4.0;
                row[27] = f32::from(self.river_cnt[s][t]) / 4.0;
                row[28] = f32::from(self.hand_cut[s][t]);
                row[29] = f32::from(self.draw_cut[s][t]);
                if let Some(ep) = self.earliest_p[s][t] {
                    row[30] = (f32::from(ep + 1) / 20.0).min(2.0);
                    row[31] = f32::from(ep < 5);
                }
                if let Some(lp) = self.latest_p[s][t] {
                    row[32] = (f32::from(lp + 1) / 20.0).min(2.0);
                }
                if let Some(eg) = self.earliest_g[s][t] {
                    row[33] = (f32::from(eg) / 55.0).min(2.0);
                }
                if let Some(lg) = self.latest_g[s][t] {
                    row[34] = (f32::from(lg) / 55.0).min(2.0);
                }
                row[35] = f32::from(self.after_own_riichi[s][t]);
                row[36] = f32::from(eff_passed_after_riichi(s, t));
                row[37] = f32::from(eff_since_last(s, t));
                row[38] = f32::from(eff_passed_hand_chg(s, t));
                row[39] = f32::from(self.riichi_at[s].is_some() && self.passed_pre_riichi[s][t]);
                row[40] = f32::from(self.before_first_meld[s][t]);
                row[41] = f32::from(self.after_first_meld[s][t]);
                row[42] = f32::from(self.after_last_meld[s][t]);
                row[43] = f32::from(self.after_last_kita[s][t]);

                let others_river: u8 = (0..SEAT_COUNT_3P)
                    .filter(|&o| o != s)
                    .map(|o| self.river_cnt[o][t])
                    .sum();
                row[44] = f32::from(others_river) / 4.0;

                if t < 18 {
                    let mut existing = 0u8;
                    let mut hits = 0u8;
                    if let Some(m3) = near_sanma27(t, -3) {
                        existing += 1;
                        if is_safe_tile(m3) {
                            row[45] = 1.0;
                            hits += 1;
                        }
                    }
                    if let Some(p3) = near_sanma27(t, 3) {
                        existing += 1;
                        if is_safe_tile(p3) {
                            row[46] = 1.0;
                            hits += 1;
                        }
                    }
                    row[47] = f32::from(existing > 0 && hits == existing);
                    row[48] = f32::from(hits > 0 && hits < existing);
                }

                fill_offset_sanma(row, 53, t, self.riichi_tile[s]);
                fill_offset_sanma(row, 60, t, self.last_hand[s]);
                fill_offset_sanma(row, 67, t, self.last_meld_discard[s]);

                row[74] = f32::from(melded_total[s][t]) / 4.0;
                for k in 0..4 {
                    row[75 + k] = f32::from(melded_kind[s][k][t]) / 4.0;
                }
                let sb = suit_bucket_sanma27(t);
                row[79] = f32::from(meld_suits[s][sb]) / meld_tiles_sum;
                row[80] = f32::from(river_suits[sb]) / river_sum;
                row[81] = f32::from(visible_melds_table[t]) / 4.0;
                row[82] = f32::from(called_in_meld[s][t]) / 4.0;
                row[83] = f32::from(consumed_in_meld[s][t]) / 4.0;
                row[84] = f32::from(kuikae_blocked[s][t]);
                if t == nt {
                    row[85] = f32::from(seat.kita_count) / 4.0;
                    row[86] = f32::from(table_kita_count) / 4.0;
                }
                if t == 4 || t == 13 {
                    let su = if t == 4 { 0 } else { 1 };
                    row[87] = f32::from(inv.unknown_red[su]);
                    row[88] = f32::from(own_hand_red5[su]);
                    row[89] = f32::from(meld_red5[s][su]);
                    row[90] = f32::from(self.river_red5[s][su]);
                    row[91] = f32::from(self.river_red5_hand[s][su]);
                    let other_vis = ind_red5[su]
                        || (0..SEAT_COUNT_3P)
                            .any(|o| o != s && (meld_red5[o][su] || unclaimed_river_red5[o][su]));
                    row[92] = f32::from(other_vis);
                }
                row[93] = f32::from(self.after_first_kita[s][t]);
                row[94] = f32::from(self.before_first_kita[s][t]);
                row[95] = f32::from(self.post_kita_hand_cut[s][t]);
            }
        }

        let opp_hist = match obs.opp_tallies {
            Some(t) => {
                let ch = u32::from(obs.completed_hands.unwrap_or(0));
                [t[0].to_opp_hist_row_v3(ch), t[1].to_opp_hist_row_v3(ch)]
            }
            None => [[0.0f32; OPP_HIST_DIM]; OPP_COUNT_3P],
        };

        out.global_ctx = global_ctx;
        out.opp_ctx = opp_ctx;
        out.unknown_red = inv.unknown_red;
        out.opp_hist = opp_hist;
        out.candidates.clear();
        out.candidates.extend_from_slice(&obs.candidates);
        out.window = window;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features_v6_sanma::build_v62_sanma_features;
    use crate::sanma_obs::{PublicDiscardSanma, PublicMeldSanma, PublicSeatSanma};
    use crate::sanma_schema::{RelativeSeat3, Tile27};

    fn f29(idx: u8) -> TileFace29 {
        TileFace29::new(idx).expect("valid face29")
    }

    fn base_obs() -> PublicObservationSanma {
        let mk_seat = |wind: u8| PublicSeatSanma {
            wind,
            score: 35_000,
            riichi: RiichiState::None,
            concealed_slots: 13,
            kita_count: 0,
            discards: Vec::new(),
            melds: Vec::new(),
        };
        PublicObservationSanma {
            seats: [mk_seat(0), mk_seat(1), mk_seat(2)],
            own_hand: vec![
                f29(0),
                f29(1),
                f29(2),
                f29(3),
                f29(27),
                f29(5),
                f29(9),
                f29(10),
                f29(11),
                f29(18),
                f29(19),
                f29(20),
                f29(24),
            ],
            current_draw: None,
            round_wind: 0,
            kyoku: 1,
            dealer: RelativeSeat3::SELF,
            actor: RelativeSeat3::SELF,
            phase: DecisionPhase::AfterDraw,
            honba: 0,
            riichi_sticks: 0,
            live_wall_remaining: 55,
            unseen_dead_wall_slots: 13,
            dora_indicators: vec![f29(22)], // W -> N dora
            history_complete: true,
            events: Vec::new(),
            candidates: Vec::new(),
            rule_tsumo_zon: true,
            rule_honba_200: true,
            rule_kita_ron_allowed: true,
            domain_is_alt: false,
            opp_tallies: None,
            opp_prior_tallies: None,
            completed_hands: Some(0),
        }
    }

    fn assert_bit_exact(tracker: &mut KyokuTrackerSanma, obs: &PublicObservationSanma, win: usize) {
        let inc = tracker
            .extract_v62_from_obs(obs, win)
            .expect("incremental extract ok");
        let ref_feat = build_v62_sanma_features(obs, win).expect("reference build ok");
        assert_eq!(inc.global_ctx, ref_feat.global_ctx);
        assert_eq!(inc.opp_ctx, ref_feat.opp_ctx);
        assert_eq!(inc.tiles, ref_feat.tiles);
        assert_eq!(inc.events, ref_feat.events);
        assert_eq!(inc.unknown_red, ref_feat.unknown_red);
        assert_eq!(inc.opp_hist, ref_feat.opp_hist);
    }

    #[test]
    fn kyoku_tracker_sanma_bit_exact_across_kita_pon_riichi_kakan_and_call_responses() {
        let mut obs = base_obs();
        let mut tracker = KyokuTrackerSanma::new(true);

        // 1. Self draws 1p(0) -> OwnTurn
        obs.own_hand.push(f29(0));
        obs.seats[0].concealed_slots = 14;
        obs.live_wall_remaining -= 1;
        obs.events.push(PublicEventSanma::Draw {
            actor: RelativeSeat3::SELF,
        });
        assert_bit_exact(&mut tracker, &obs, 160);

        // 2. Self discards 9m(19) with RiichiDeclared
        obs.own_hand.retain(|&x| x != f29(19));
        obs.seats[0].concealed_slots = 13;
        obs.seats[0].riichi = RiichiState::Pending;
        obs.seats[0].discards.push(PublicDiscardSanma {
            face: f29(19),
            origin: DiscardOrigin::Hand,
            declares_riichi: true,
            claimed: false,
        });
        obs.events.push(PublicEventSanma::RiichiDeclared {
            actor: RelativeSeat3::SELF,
        });
        obs.events.push(PublicEventSanma::Discard {
            actor: RelativeSeat3::SELF,
            face: f29(19),
            origin: DiscardOrigin::Hand,
            declares_riichi: true,
        });
        obs.seats[0].riichi = RiichiState::Established;
        obs.seats[0].score -= 1000;
        obs.riichi_sticks += 1;
        obs.events.push(PublicEventSanma::RiichiEstablished {
            actor: RelativeSeat3::SELF,
        });

        // 3. Opp1 draws & declares Kita (transient KitaDeclared CallResponse!)
        obs.actor = RelativeSeat3::SHIMOCHA;
        obs.seats[1].concealed_slots = 14;
        obs.live_wall_remaining -= 1;
        obs.events.push(PublicEventSanma::Draw {
            actor: RelativeSeat3::SHIMOCHA,
        });
        obs.phase = DecisionPhase::CallResponse;
        obs.seats[1].concealed_slots = 13;
        obs.events.push(PublicEventSanma::KitaDeclared {
            actor: RelativeSeat3::SHIMOCHA,
        });
        assert_bit_exact(&mut tracker, &obs, 160);

        // 4. Kita commits -> Opp1 draws rinshan -> discards 5sr(28) -> CallResponse for self Pon!
        obs.events.pop(); // remove transient KitaDeclared
        obs.seats[1].kita_count = 1;
        obs.events.push(PublicEventSanma::Kita {
            actor: RelativeSeat3::SHIMOCHA,
        });
        obs.seats[1].concealed_slots = 14;
        obs.live_wall_remaining -= 1;
        obs.events.push(PublicEventSanma::Draw {
            actor: RelativeSeat3::SHIMOCHA,
        });
        obs.seats[1].concealed_slots = 13;
        obs.seats[1].discards.push(PublicDiscardSanma {
            face: f29(28),
            origin: DiscardOrigin::Hand,
            declares_riichi: false,
            claimed: false,
        });
        obs.events.push(PublicEventSanma::Discard {
            actor: RelativeSeat3::SHIMOCHA,
            face: f29(28),
            origin: DiscardOrigin::Hand,
            declares_riichi: false,
        });
        obs.phase = DecisionPhase::CallResponse;
        // CRITICAL: CallResponse directly on opp1's discard must NOT mark 5s passed yet!
        assert_bit_exact(&mut tracker, &obs, 160);

        // 5. Opp2 calls Pon on 5sr(28) -> AfterCall -> discards 4p(3) -> clears kuikae!
        obs.seats[1].discards.last_mut().expect("discard").claimed = true;
        let pon_meld = PublicMeldSanma {
            kind: MeldKindSanma::Pon,
            tiles: vec![f29(28), f29(13), f29(13)],
            source: Some(RelativeSeat3::SHIMOCHA),
            called_index: Some(0),
        };
        obs.seats[2].melds.push(pon_meld.clone());
        obs.seats[2].concealed_slots = 11;
        obs.actor = RelativeSeat3::KAMICHA;
        obs.phase = DecisionPhase::AfterCall;
        obs.events.push(PublicEventSanma::Meld {
            actor: RelativeSeat3::KAMICHA,
            meld: pon_meld,
        });
        assert_bit_exact(&mut tracker, &obs, 160);
        // Verify kuikae_blocked on 5s (tile 13) is active for seat 2 before discard.
        assert_eq!(tracker.pending_pon_kuikae()[2], Some(13));

        obs.seats[2].concealed_slots = 10;
        obs.seats[2].discards.push(PublicDiscardSanma {
            face: f29(3),
            origin: DiscardOrigin::Hand,
            declares_riichi: false,
            claimed: false,
        });
        obs.events.push(PublicEventSanma::Discard {
            actor: RelativeSeat3::KAMICHA,
            face: f29(3),
            origin: DiscardOrigin::Hand,
            declares_riichi: false,
        });
        obs.phase = DecisionPhase::CallResponse;
        assert_bit_exact(&mut tracker, &obs, 160);
        assert_eq!(tracker.pending_pon_kuikae()[2], None);

        // 6. Self draws -> AfterDraw (now opp2's 4p discard IS passed!) + verify tiny window truncation
        obs.own_hand.push(f29(14));
        obs.seats[0].concealed_slots = 14;
        obs.live_wall_remaining -= 1;
        obs.actor = RelativeSeat3::SELF;
        obs.phase = DecisionPhase::AfterDraw;
        obs.events.push(PublicEventSanma::Draw {
            actor: RelativeSeat3::SELF,
        });
        assert_bit_exact(&mut tracker, &obs, 160);
        assert_bit_exact(&mut tracker, &obs, 4);

        // 7. Opp2 draws & declares Kakan on 5s (transient KanDeclared CallResponse!)
        obs.own_hand.pop();
        obs.seats[0].concealed_slots = 13;
        obs.seats[0].discards.push(PublicDiscardSanma {
            face: f29(14),
            origin: DiscardOrigin::Draw,
            declares_riichi: false,
            claimed: false,
        });
        obs.events.push(PublicEventSanma::Discard {
            actor: RelativeSeat3::SELF,
            face: f29(14),
            origin: DiscardOrigin::Draw,
            declares_riichi: false,
        });
        obs.seats[1].concealed_slots = 14;
        obs.live_wall_remaining -= 1;
        obs.events.push(PublicEventSanma::Draw {
            actor: RelativeSeat3::SHIMOCHA,
        });
        obs.seats[1].concealed_slots = 13;
        obs.seats[1].discards.push(PublicDiscardSanma {
            face: f29(15),
            origin: DiscardOrigin::Draw,
            declares_riichi: false,
            claimed: false,
        });
        obs.events.push(PublicEventSanma::Discard {
            actor: RelativeSeat3::SHIMOCHA,
            face: f29(15),
            origin: DiscardOrigin::Draw,
            declares_riichi: false,
        });
        obs.seats[2].concealed_slots = 11;
        obs.live_wall_remaining -= 1;
        obs.events.push(PublicEventSanma::Draw {
            actor: RelativeSeat3::KAMICHA,
        });
        obs.seats[2].concealed_slots = 10;
        let kakan_meld = PublicMeldSanma {
            kind: MeldKindSanma::AddedKan,
            tiles: vec![f29(28), f29(13), f29(13), f29(13)],
            source: Some(RelativeSeat3::SHIMOCHA),
            called_index: Some(0),
        };
        obs.actor = RelativeSeat3::KAMICHA;
        obs.phase = DecisionPhase::CallResponse;
        obs.events.push(PublicEventSanma::KanDeclared {
            actor: RelativeSeat3::KAMICHA,
            meld: kakan_meld,
        });
        assert_bit_exact(&mut tracker, &obs, 160);
    }

    #[test]
    fn kyoku_tracker_sanma_bit_exact_on_exported_bkr_v62_rows() {
        use crate::labels::Split;
        use crate::sanma_bkr_export::{
            SanmaExportOptions, SanmaExportStats, export_bkr_sanma_rows,
        };
        use crate::sanma_schema::{COMPACT27_TO_SANMA27, SANMA27_TO_COMPACT27};
        use arena_replay::bkr::{BkrRecorderConfig, tenhou_xml_to_bkr_sanma_hanchan_aka};

        // Sanity-check Sanma27 <-> Compact27 bijection.
        for (s27, &c27) in SANMA27_TO_COMPACT27.iter().enumerate() {
            assert_eq!(COMPACT27_TO_SANMA27[usize::from(c27)] as usize, s27);
        }

        let xmls = [
            // Kita + Riichi + post-Kita furiten + KitaDeclared CallResponse
            r#"<mjloggm ver="2.3">
<GO type="184" lobby="0"/>
<INIT seed="0,0,0,1,2,2" ten="350,350,350,0" oya="0" hai0="0,1,32,33,36,37,40,44,52,56,60,72,120" hai1="41,45,48,53,57,61,76,80,84,88,92,96,108" hai2="38,39,68,69,73,74,104,105,112,113,116,117,124"/>
<T109/><D109/>
<U110/><REACH who="1" step="1"/><E110/><REACH who="1" step="2"/>
<V121/><N who="2" m="31008"/><V125/><F125/>
<T3/><D0/>
<U111/>
<AGARI ba="0,1" hai="41,45,48,53,57,61,76,80,84,88,92,96,108,111" machi="111" ten="30,8000,1" yaku="1,1,0,1,52,1,54,1" doraHai="2" doraHaiUra="118" who="1" fromWho="1" sc="350,-40,340,70,350,-20,0,0" owari="310,-19.0,410,31.0,330,-12.0"/>
</mjloggm>"#,
            // Ordinary discard CallResponse + Riichi-decl CallResponse + Ron
            r#"<mjloggm ver="2.3">
<GO type="184" lobby="0"/>
<INIT seed="0,0,0,1,2,2" ten="350,350,350,0" oya="0" hai0="0,1,32,33,36,37,40,44,52,56,60,72,120" hai1="41,45,48,53,57,61,76,80,84,88,92,96,108" hai2="38,39,68,69,73,74,104,105,112,113,116,117,124"/>
<T3/><D72/>
<U34/><REACH who="1" step="1"/><E34/><REACH who="1" step="2"/>
<V125/><F38/>
<T109/><D109/>
<AGARI ba="0,1" hai="41,45,48,53,57,61,76,80,84,88,92,96,108,109" machi="109" ten="30,5200,0" yaku="1,1,2,1,54,1" doraHai="2" doraHaiUra="118" who="1" fromWho="0" sc="350,-52,340,62,350,0,0,0" owari="298,-20.2,402,30.2,350,-10.0"/>
</mjloggm>"#,
        ];

        let opts = SanmaExportOptions {
            split: Split::Train,
            window: 160,
            chunk_size: 32,
            per_kyoku: None,
            call_response_per_kyoku: 64,
            discard_call_response_per_kyoku: 64,
            seed: 42,
            schema_version: 3,
            importance_sample: false,
        };

        let mut total_checked = 0usize;
        for (gi, xml) in xmls.iter().enumerate() {
            let doc =
                tenhou_xml_to_bkr_sanma_hanchan_aka(xml, BkrRecorderConfig::compact_selfplay())
                    .unwrap();
            let mut stats = SanmaExportStats::default();
            let rows =
                export_bkr_sanma_rows(&format!("trk-v62-{gi}"), &doc, opts, &mut stats).unwrap();
            assert!(!rows.is_empty());

            // Maintain one persistent KyokuTrackerSanma per viewer seat across all emitted rows!
            let mut trackers = [
                KyokuTrackerSanma::new(true),
                KyokuTrackerSanma::new(true),
                KyokuTrackerSanma::new(true),
            ];
            for row in &rows {
                let viewer = if row.decision_id.ends_with(":s0") {
                    0usize
                } else if row.decision_id.ends_with(":s1") {
                    1usize
                } else if row.decision_id.ends_with(":s2") {
                    2usize
                } else {
                    panic!("unexpected decision_id suffix: {}", row.decision_id);
                };
                let inc = trackers[viewer]
                    .extract_v62_from_obs(&row.observation, 160)
                    .expect("incremental V6.2 extraction ok");
                let ref_v62 = row
                    .features_v62
                    .as_ref()
                    .expect("schema_version=3 row must include features_v62");
                assert_eq!(
                    inc.global_ctx, ref_v62.global_ctx,
                    "global_ctx on {}",
                    row.decision_id
                );
                assert_eq!(
                    inc.opp_ctx, ref_v62.opp_ctx,
                    "opp_ctx on {}",
                    row.decision_id
                );
                assert_eq!(inc.tiles, ref_v62.tiles, "tiles on {}", row.decision_id);
                assert_eq!(inc.events, ref_v62.events, "events on {}", row.decision_id);
                assert_eq!(
                    inc.unknown_red, ref_v62.unknown_red,
                    "unknown_red on {}",
                    row.decision_id
                );
                assert_eq!(
                    inc.opp_hist, ref_v62.opp_hist,
                    "opp_hist on {}",
                    row.decision_id
                );

                // Also test truncated window extraction without polluting incremental cursor!
                assert_bit_exact(&mut trackers[viewer], &row.observation, 4);
                total_checked += 1;
            }
        }
        assert!(total_checked >= 12);
    }

    #[test]
    fn kyoku_tracker_sanma_handles_historical_transient_decls_and_empty_obs_streaming() {
        // 1) Historical `KitaDeclared` retained before later committed `Kita` + `Discard`:
        //    must stay bit-exact with `build_v62_sanma_features` (regression for H-5).
        let mut obs = base_obs();
        obs.live_wall_remaining -= 2; // 1 initial draw + 1 rinshan draw for seat 1
        obs.seats[1].kita_count = 1;
        obs.seats[1].discards.push(PublicDiscardSanma {
            face: f29(4), // 5p
            origin: DiscardOrigin::Hand,
            declares_riichi: false,
            claimed: false,
        });
        obs.events.push(PublicEventSanma::Draw {
            actor: RelativeSeat3::SHIMOCHA,
        });
        obs.events.push(PublicEventSanma::KitaDeclared {
            actor: RelativeSeat3::SHIMOCHA,
        });
        obs.events.push(PublicEventSanma::Kita {
            actor: RelativeSeat3::SHIMOCHA,
        });
        obs.events.push(PublicEventSanma::Draw {
            actor: RelativeSeat3::SHIMOCHA,
        });
        obs.events.push(PublicEventSanma::Discard {
            actor: RelativeSeat3::SHIMOCHA,
            face: f29(4),
            origin: DiscardOrigin::Hand,
            declares_riichi: false,
        });
        let mut tracker = KyokuTrackerSanma::new(true);
        assert_bit_exact(&mut tracker, &obs, 160);
        // Verify discard_after_kita bit (col 83) is set on the trailing Discard row.
        let feat = tracker.extract_v62_from_obs(&obs, 160).unwrap();
        assert_eq!(feat.events.last().unwrap()[83], 1.0);

        // 2) Pure streaming RL mode (`obs.events` empty, transient `KitaDeclared` passed only via
        //    `trailing_events`) + reusable `extract_v62_into` buffer (regression for H-6).
        let mut stream_obs = base_obs();
        stream_obs.phase = DecisionPhase::CallResponse;
        stream_obs.actor = RelativeSeat3::SHIMOCHA;
        stream_obs.live_wall_remaining -= 1; // Shimocha drew a tile, now declaring Kita (14 -> 13 concealed + 1 pending Kita)
        // Own hand stays 13; Shimocha has 13 concealed + 1 pending Kita = 14 tiles accounted for.
        let mut ref_obs = stream_obs.clone();
        ref_obs.events.push(PublicEventSanma::Draw {
            actor: RelativeSeat3::SHIMOCHA,
        });
        ref_obs.events.push(PublicEventSanma::KitaDeclared {
            actor: RelativeSeat3::SHIMOCHA,
        });

        let mut stream_tracker = KyokuTrackerSanma::new(true);
        stream_tracker.push_event(&PublicEventSanma::Draw {
            actor: RelativeSeat3::SHIMOCHA,
        });
        // `stream_obs.events` stays EMPTY!
        let mut reused = stream_tracker
            .extract_v62_with_trailing(
                &stream_obs,
                160,
                &[PublicEventSanma::KitaDeclared {
                    actor: RelativeSeat3::SHIMOCHA,
                }],
            )
            .expect("streaming validate_with_trailing must pass with empty obs.events");
        let ref_feat = build_v62_sanma_features(&ref_obs, 160).unwrap();
        assert_eq!(reused.global_ctx, ref_feat.global_ctx);
        assert_eq!(reused.opp_ctx, ref_feat.opp_ctx);
        assert_eq!(reused.tiles, ref_feat.tiles);
        assert_eq!(reused.events, ref_feat.events);
        assert_eq!(reused.unknown_red, ref_feat.unknown_red);

        // Re-extract into existing buffer (zero reallocation check).
        stream_tracker
            .extract_v62_into(
                &stream_obs,
                160,
                &[PublicEventSanma::KitaDeclared {
                    actor: RelativeSeat3::SHIMOCHA,
                }],
                &mut reused,
            )
            .unwrap();
        assert_eq!(reused.tiles, ref_feat.tiles);

        // 3) Serde deserialization rejects out-of-range Tile27 / TileFace29 / RelativeSeat3.
        assert!(serde_json::from_str::<Tile27>("27").is_err());
        assert!(serde_json::from_str::<TileFace29>("29").is_err());
        assert!(serde_json::from_str::<RelativeSeat3>("3").is_err());
    }
}
