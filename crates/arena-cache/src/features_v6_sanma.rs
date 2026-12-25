//! Native 27-tile / 2-opponent V6.1 feature extraction for 3-player Sanma.
//!
//! Strictly `S_2`-equivariant (`Pinzu <-> Souzu`): no absolute Pin/Sou suit one-hot,
//! `{1m, 9m}` modeled as isolated terminals with zero sequence/suji/neighborhood links,
//! and Kita modeled as a first-class event, tile visibility pool, and opponent context signal.

use crate::observation::{DecisionPhase, DiscardOrigin, RiichiState};
use crate::sanma_obs::{
    InventorySanma, MeldKindSanma, PublicEventSanma, PublicMeldSanma, PublicObservationSanma,
};
use crate::sanma_schema::{
    CandidateKeySanma, EVENT_SANMA_DIM, GLOBAL_CTX_SANMA_DIM, GLOBAL_CTX_SANMA_V62_DIM,
    OPP_COUNT_3P, OPP_CTX_SANMA_DIM, OPP_CTX_SANMA_V62_DIM, PREFIX_SANMA_DIM, SANMA27_COUNT,
    SANMA27_NORTH, SEAT_COUNT_3P, TILE_SANMA_DIM, TileFace29, dora_next_sanma27,
    suit_bucket_sanma27,
};
use crate::schema::Result;
use crate::style_tally::{OPP_HIST_DIM, StyleTallySanma};

#[derive(Clone, Debug, PartialEq)]
pub struct DefenseFeaturesV6Sanma {
    /// Flattened `[2, 27, 96]` (`2 * 27 * 96 = 5,184` floats).
    pub tiles: Vec<f32>,
    pub global_ctx: [f32; GLOBAL_CTX_SANMA_DIM],
    pub opp_ctx: [[f32; OPP_CTX_SANMA_DIM]; OPP_COUNT_3P],
    pub events: Vec<[f32; EVENT_SANMA_DIM]>,
    pub prefix_summary: [f32; PREFIX_SANMA_DIM],
    pub unknown_red: [bool; 2],
    pub opp_hist: [[f32; OPP_HIST_DIM]; OPP_COUNT_3P],
    pub candidates: Vec<CandidateKeySanma>,
    pub window: usize,
}

/// Native V6.2 6-input Sanma features (`global_ctx[48]`, `opp_ctx[2, 48]`, no `prefix_summary`,
/// `sanma-style32-v3`, Kita passed-furiten on North, and non-latching `kuikae_blocked`).
#[derive(Clone, Debug, PartialEq)]
pub struct DefenseFeaturesV62Sanma {
    /// Flattened `[2, 27, 96]` (`2 * 27 * 96 = 5,184` floats).
    pub tiles: Vec<f32>,
    pub global_ctx: [f32; GLOBAL_CTX_SANMA_V62_DIM],
    pub opp_ctx: [[f32; OPP_CTX_SANMA_V62_DIM]; OPP_COUNT_3P],
    pub events: Vec<[f32; EVENT_SANMA_DIM]>,
    pub unknown_red: [bool; 2],
    pub opp_hist: [[f32; OPP_HIST_DIM]; OPP_COUNT_3P],
    pub candidates: Vec<CandidateKeySanma>,
    pub window: usize,
}

/// Exact remaining draws for viewer-relative `seat` (`0..3`) given `live_wall` tiles left
/// and current acting seat `actor_rel` (`0..3`), matching Python CPU and CUDA decoders bit-for-bit.
#[inline]
pub fn seat_draws_left_sanma(live_wall: u8, actor_rel: u8, seat: u8) -> u8 {
    let next_draw = (actor_rel % 3 + 1) % 3;
    let offset = (seat % 3 + 3 - next_draw) % 3;
    if live_wall > offset {
        (live_wall - 1 - offset) / 3 + 1
    } else {
        0
    }
}

/// 3-player rank order (`0 = 1st`, `1 = 2nd`, `2 = 3rd`) breaking ties by starting-dealer (chicha) priority.
pub fn seat_ranks_3p(
    scores: &[i32; SEAT_COUNT_3P],
    dealer: usize,
    kyoku: u8,
) -> ([usize; 3], [i32; 3]) {
    let init_east = (dealer + 3 - usize::from(kyoku.saturating_sub(1)) % 3) % 3;
    let mut order = [0usize, 1, 2];
    order.sort_by_key(|&s| {
        let prio = (s + 3 - init_east) % 3;
        (std::cmp::Reverse(scores[s]), prio)
    });
    let mut ranks = [0usize; 3];
    let mut ordered_scores = [0i32; 3];
    for (r, &s) in order.iter().enumerate() {
        ranks[s] = r;
        ordered_scores[r] = scores[s];
    }
    (ranks, ordered_scores)
}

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

pub fn meld_primary_face_sanma(meld: &PublicMeldSanma) -> Option<TileFace29> {
    match meld.kind {
        MeldKindSanma::AddedKan => meld.tiles.last().copied(),
        MeldKindSanma::ClosedKan => None,
        MeldKindSanma::Pon | MeldKindSanma::OpenKan => meld
            .called_index
            .and_then(|ci| meld.tiles.get(usize::from(ci)).copied())
            .or_else(|| meld.tiles.first().copied()),
    }
}

pub fn event_payload_v6_sanma(
    ev: &PublicEventSanma,
    discard_after_kita: bool,
) -> [f32; EVENT_SANMA_DIM] {
    let mut out = [0.0f32; EVENT_SANMA_DIM];
    match ev {
        PublicEventSanma::Draw { actor } => {
            out[actor.index()] = 1.0;
            out[3] = 1.0;
        }
        PublicEventSanma::Discard {
            actor,
            face,
            origin,
            declares_riichi,
        } => {
            out[actor.index()] = 1.0;
            out[4] = 1.0;
            out[10 + face.index()] = 1.0;
            out[39 + origin.index()] = 1.0;
            if *declares_riichi {
                out[79] = 1.0;
            }
            if discard_after_kita {
                out[83] = 1.0;
            }
        }
        PublicEventSanma::Meld { actor, meld } | PublicEventSanma::KanDeclared { actor, meld } => {
            out[actor.index()] = 1.0;
            out[5] = 1.0;
            let primary = meld_primary_face_sanma(meld);
            if let Some(pf) = primary {
                out[10 + pf.index()] = 1.0;
                if pf.red_suit().is_some() {
                    out[81] = 1.0;
                }
            }
            if let Some(src) = meld.source {
                out[42 + src.index()] = 1.0;
                out[74] = 1.0;
            }
            let mut has_red = false;
            for &f in &meld.tiles {
                out[45 + f.index()] += 0.25;
                if f.red_suit().is_some() {
                    has_red = true;
                }
            }
            out[75 + meld.kind.index()] = 1.0;
            if matches!(ev, PublicEventSanma::KanDeclared { .. }) {
                out[80] = 1.0;
            }
            if has_red {
                out[82] = 1.0;
            }
        }
        PublicEventSanma::Kita { actor } | PublicEventSanma::KitaDeclared { actor } => {
            out[actor.index()] = 1.0;
            out[6] = 1.0;
            out[10 + TileFace29::NORTH.index()] = 1.0;
            if matches!(ev, PublicEventSanma::KitaDeclared { .. }) {
                out[80] = 1.0;
            }
        }
        PublicEventSanma::RiichiDeclared { actor } => {
            out[actor.index()] = 1.0;
            out[7] = 1.0;
        }
        PublicEventSanma::RiichiEstablished { actor } => {
            out[actor.index()] = 1.0;
            out[8] = 1.0;
        }
        PublicEventSanma::Dora { face } => {
            out[9] = 1.0;
            out[10 + face.index()] = 1.0;
        }
    }
    out
}

pub fn build_v6_sanma_features(
    obs: &PublicObservationSanma,
    window: usize,
) -> Result<DefenseFeaturesV6Sanma> {
    let (base, _, _) = build_v6_sanma_core(obs, window, false)?;
    Ok(base)
}

pub fn build_v62_sanma_features(
    obs: &PublicObservationSanma,
    window: usize,
) -> Result<DefenseFeaturesV62Sanma> {
    let (base, g_ext, oc_ext) = build_v6_sanma_core(obs, window, true)?;
    let mut global_ctx = [0.0f32; GLOBAL_CTX_SANMA_V62_DIM];
    global_ctx[..GLOBAL_CTX_SANMA_DIM].copy_from_slice(&base.global_ctx);
    global_ctx[GLOBAL_CTX_SANMA_DIM..].copy_from_slice(&g_ext);
    let mut opp_ctx = [[0.0f32; OPP_CTX_SANMA_V62_DIM]; OPP_COUNT_3P];
    for oi in 0..OPP_COUNT_3P {
        opp_ctx[oi][..OPP_CTX_SANMA_DIM].copy_from_slice(&base.opp_ctx[oi]);
        opp_ctx[oi][OPP_CTX_SANMA_DIM..].copy_from_slice(&oc_ext[oi]);
    }
    Ok(DefenseFeaturesV62Sanma {
        tiles: base.tiles,
        global_ctx,
        opp_ctx,
        events: base.events,
        unknown_red: base.unknown_red,
        opp_hist: base.opp_hist,
        candidates: base.candidates,
        window: base.window,
    })
}

fn build_v6_sanma_core(
    obs: &PublicObservationSanma,
    window: usize,
    v62: bool,
) -> Result<(DefenseFeaturesV6Sanma, [f32; 8], [[f32; 8]; OPP_COUNT_3P])> {
    let inv: InventorySanma = obs.validate()?;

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

    // Event replay accumulators across all 3 seats
    let mut disc_cnt = [0u16; SEAT_COUNT_3P];
    let mut global_discards = 0u16;
    let mut river_cnt = [[0u8; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut hand_cut = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut draw_cut = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut earliest_p = [[None::<u16>; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut latest_p = [[None::<u16>; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut earliest_g = [[None::<u16>; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut latest_g = [[None::<u16>; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut after_own_riichi = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut passed_after_riichi = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut since_last = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut passed_hand_chg = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut passed_pre_riichi = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut before_first_meld = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut after_first_meld = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut after_last_meld = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut before_first_kita = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut after_first_kita = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut after_last_kita = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];
    let mut post_kita_hand_cut = [[false; SANMA27_COUNT]; SEAT_COUNT_3P];

    let mut riichi_at = [None::<u16>; SEAT_COUNT_3P];
    let mut riichi_tile = [None::<usize>; SEAT_COUNT_3P];
    let mut riichi_tsumogiri = [false; SEAT_COUNT_3P];
    let mut last_hand = [None::<usize>; SEAT_COUNT_3P];
    let mut last_meld_discard = [None::<usize>; SEAT_COUNT_3P];
    let mut streak = [0u16; SEAT_COUNT_3P];
    let mut recent_tsumo: [Vec<bool>; SEAT_COUNT_3P] = Default::default();
    let mut first_meld_g = [0u16; SEAT_COUNT_3P];
    let mut last_meld_g = [0u16; SEAT_COUNT_3P];
    let mut disc_since_meld = [0u16; SEAT_COUNT_3P];
    let mut has_meld = [false; SEAT_COUNT_3P];
    let mut first_kita_g = [0u16; SEAT_COUNT_3P];
    let mut last_kita_g = [0u16; SEAT_COUNT_3P];
    let mut disc_since_kita = [0u16; SEAT_COUNT_3P];
    let mut has_kita = [false; SEAT_COUNT_3P];
    let mut post_kita_pending = [false; SEAT_COUNT_3P];
    let mut last_meld_was_open_pending_discard = [false; SEAT_COUNT_3P];
    let mut pending_pon_kuikae = [None::<usize>; SEAT_COUNT_3P];

    let mut river_red5 = [[false; 2]; SEAT_COUNT_3P];
    let mut river_red5_hand = [[false; 2]; SEAT_COUNT_3P];

    // Build event payload stream + track discard_after_kita accurately
    let total_ev = obs.events.len();
    let keep_from = total_ev.saturating_sub(window);
    let last_turn_ev_idx = crate::sanma_obs::last_turn_event_index(&obs.events);
    let mut meld_cnt_prefix = [0u8; SEAT_COUNT_3P];
    let mut ev_rows = Vec::with_capacity(total_ev.min(window));
    let mut prefix = [0.0f32; PREFIX_SANMA_DIM];

    for (idx, ev) in obs.events.iter().enumerate() {
        let mut is_disc_after_kita = false;
        match ev {
            PublicEventSanma::Draw { .. } => {}
            PublicEventSanma::Discard {
                actor,
                face,
                origin,
                declares_riichi,
            } => {
                let s = actor.index();
                let t = face.tile_type().index();
                let p_turn = disc_cnt[s];
                disc_cnt[s] += 1;
                global_discards += 1;
                let g_turn = global_discards;

                river_cnt[s][t] += 1;
                if *declares_riichi && riichi_at[s].is_none() {
                    passed_pre_riichi[s] = passed_hand_chg[s];
                }
                if *origin == DiscardOrigin::Hand {
                    hand_cut[s][t] = true;
                    last_hand[s] = Some(t);
                    streak[s] = 0;
                    passed_hand_chg[s].fill(false);
                } else if *origin == DiscardOrigin::Draw {
                    draw_cut[s][t] = true;
                    streak[s] = streak[s].saturating_add(1);
                } else {
                    streak[s] = 0;
                    passed_hand_chg[s].fill(false);
                }
                if post_kita_pending[s] {
                    is_disc_after_kita = true;
                    post_kita_pending[s] = false;
                    if *origin == DiscardOrigin::Hand {
                        post_kita_hand_cut[s][t] = true;
                    }
                }
                if last_meld_was_open_pending_discard[s] {
                    last_meld_discard[s] = Some(t);
                    last_meld_was_open_pending_discard[s] = false;
                }
                pending_pon_kuikae[s] = None;

                if earliest_p[s][t].is_none() {
                    earliest_p[s][t] = Some(p_turn);
                }
                latest_p[s][t] = Some(p_turn);
                if earliest_g[s][t].is_none() {
                    earliest_g[s][t] = Some(g_turn);
                }
                latest_g[s][t] = Some(g_turn);

                if riichi_at[s].is_none() {
                    recent_tsumo[s].push(*origin == DiscardOrigin::Draw);
                    if recent_tsumo[s].len() > 6 {
                        recent_tsumo[s].remove(0);
                    }
                } else {
                    after_own_riichi[s][t] = true;
                }
                if *declares_riichi && riichi_at[s].is_none() {
                    riichi_at[s] = Some(p_turn);
                    riichi_tile[s] = Some(t);
                    riichi_tsumogiri[s] = *origin == DiscardOrigin::Draw;
                }

                if has_meld[s] {
                    after_first_meld[s][t] = true;
                    after_last_meld[s][t] = true;
                    disc_since_meld[s] += 1;
                } else {
                    before_first_meld[s][t] = true;
                }
                if has_kita[s] {
                    after_first_kita[s][t] = true;
                    after_last_kita[s][t] = true;
                    disc_since_kita[s] += 1;
                } else {
                    before_first_kita[s][t] = true;
                }

                if let Some(su) = face.red_suit() {
                    river_red5[s][su] = true;
                    if *origin == DiscardOrigin::Hand {
                        river_red5_hand[s][su] = true;
                    }
                }

                // Update passed flags for other seats (exclude the triggering discard of CallResponse)
                since_last[s].fill(false);
                let is_unpassed_call_trigger =
                    obs.phase == DecisionPhase::CallResponse && last_turn_ev_idx == Some(idx);
                if !is_unpassed_call_trigger {
                    for o in 0..SEAT_COUNT_3P {
                        if o == s {
                            continue;
                        }
                        since_last[o][t] = true;
                        passed_hand_chg[o][t] = true;
                        if riichi_at[o].is_some() {
                            passed_after_riichi[o][t] = true;
                        }
                    }
                }

                if idx < keep_from {
                    let base = s * 98;
                    prefix[base + face.index()] += 0.25;
                    if *origin == DiscardOrigin::Hand {
                        prefix[base + 29 + face.index()] += 0.25;
                    }
                    prefix[base + 95] += 1.0 / 20.0;
                }
            }
            PublicEventSanma::Meld { actor, meld } => {
                let s = actor.index();
                if !has_meld[s] {
                    has_meld[s] = true;
                    first_meld_g[s] = global_discards.max(1);
                }
                last_meld_g[s] = global_discards.max(1);
                disc_since_meld[s] = 0;
                after_last_meld[s].fill(false);
                passed_hand_chg[s].fill(false);
                if meld.kind == MeldKindSanma::AddedKan
                    && let Some(&f) = meld.tiles.last()
                {
                    let t = f.tile_type().index();
                    for o in 0..SEAT_COUNT_3P {
                        if o != s {
                            if riichi_at[o].is_some() {
                                passed_after_riichi[o][t] = true;
                            }
                            since_last[o][t] = true;
                            passed_hand_chg[o][t] = true;
                        }
                    }
                }
                if meld.kind.is_open() {
                    last_meld_was_open_pending_discard[s] = true;
                }
                if meld.kind == MeldKindSanma::Pon {
                    pending_pon_kuikae[s] =
                        meld_primary_face_sanma(meld).map(|f| f.tile_type().index());
                } else {
                    pending_pon_kuikae[s] = None;
                }
                if idx < keep_from {
                    let base = s * 98;
                    for &f in &meld.tiles {
                        prefix[base + 58 + f.index()] += 0.25;
                    }
                    prefix[base + 87 + meld.kind.index()] += 0.25;
                    prefix[base + 96] += 0.25;
                    if meld.kind != MeldKindSanma::AddedKan {
                        meld_cnt_prefix[s] = meld_cnt_prefix[s].saturating_add(1);
                    }
                }
            }
            PublicEventSanma::KanDeclared { .. } => {}
            PublicEventSanma::Kita { actor } => {
                let s = actor.index();
                if !has_kita[s] {
                    has_kita[s] = true;
                    first_kita_g[s] = global_discards.max(1);
                }
                last_kita_g[s] = global_discards.max(1);
                disc_since_kita[s] = 0;
                after_last_kita[s].fill(false);
                post_kita_pending[s] = true;
                if v62 {
                    passed_hand_chg[s].fill(false);
                    if obs.rule_kita_ron_allowed {
                        let nt = usize::from(SANMA27_NORTH);
                        for o in 0..SEAT_COUNT_3P {
                            if o != s {
                                if riichi_at[o].is_some() {
                                    passed_after_riichi[o][nt] = true;
                                }
                                since_last[o][nt] = true;
                                passed_hand_chg[o][nt] = true;
                            }
                        }
                    }
                }
                if idx < keep_from {
                    let base = s * 98;
                    prefix[base + 91] += 0.25;
                }
            }
            PublicEventSanma::KitaDeclared { .. } => {}
            PublicEventSanma::RiichiDeclared { actor } => {
                let s = actor.index();
                if idx < keep_from {
                    let base = s * 98;
                    prefix[base + 92] = 0.0;
                    prefix[base + 93] = 1.0;
                    prefix[base + 94] = 0.0;
                }
            }
            PublicEventSanma::RiichiEstablished { actor } => {
                let s = actor.index();
                if idx < keep_from {
                    let base = s * 98;
                    prefix[base + 92] = 0.0;
                    prefix[base + 93] = 0.0;
                    prefix[base + 94] = 1.0;
                }
            }
            PublicEventSanma::Dora { face } => {
                if idx < keep_from {
                    prefix[294 + face.index()] += 0.25;
                }
            }
        }

        if idx >= keep_from {
            ev_rows.push(event_payload_v6_sanma(ev, is_disc_after_kita));
        }
    }

    if keep_from > 0 {
        for (s, &meld_cnt) in meld_cnt_prefix.iter().enumerate() {
            let base = s * 98;
            if prefix[base + 93] == 0.0 && prefix[base + 94] == 0.0 {
                prefix[base + 92] = 1.0;
            }
            let cslots_kf = 13u8.saturating_sub(meld_cnt.saturating_mul(3)).max(1);
            prefix[base + 97] = f32::from(cslots_kf) / 13.0;
        }
        prefix[323] = (keep_from as f32 / 160.0).min(2.0);
    }
    if !obs.history_complete {
        prefix[324] = 1.0;
    }

    // Per-seat meld & red5 summaries from authoritative PublicSeatSanma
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
        for (mi, m) in seat.melds.iter().enumerate() {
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
            if !v62
                && mi + 1 == seat.melds.len()
                && m.kind == MeldKindSanma::Pon
                && let Some(pf) = primary
            {
                kuikae_blocked[s][pf.tile_type().index()] = true;
            }
        }
        if v62 && let Some(kt) = pending_pon_kuikae[s] {
            kuikae_blocked[s][kt] = true;
        }
    }
    if inv.pending_kan_present
        && let Some(PublicEventSanma::KanDeclared { actor, meld }) =
            last_turn_ev_idx.and_then(|i| obs.events.get(i))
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

    // 1. global_ctx [40]
    let mut g = [0.0f32; GLOBAL_CTX_SANMA_DIM];
    g[usize::from(obs.round_wind.min(2))] = 1.0;
    g[3 + usize::from(obs.kyoku.saturating_sub(1).min(2))] = 1.0;
    g[6] = (f32::from(obs.round_wind.min(2)) * 3.0 + f32::from(obs.kyoku.saturating_sub(1))) / 5.0;
    g[7] = f32::from(is_all_last);
    g[8] = f32::from(is_south2_plus);
    g[9] = f32::from(under_40k_all_last);
    g[10] = f32::from(obs.honba.min(10)) / 5.0;
    g[11] = f32::from(obs.riichi_sticks.min(10)) / 5.0;
    g[12] = (pot_bonus.clamp(0, 10_000) as f32) / 5000.0;
    g[13] = f32::from(obs.live_wall_remaining) / 55.0;
    g[14] = f32::from(obs.live_wall_remaining <= 12);
    g[15] = f32::from(obs.live_wall_remaining <= 6);
    g[16] = (obs.dora_indicators.len() as f32) / 5.0;
    g[17] = f32::from(obs.seats[0].kita_count) / 4.0;
    g[18] = f32::from(table_kita_count) / 4.0;
    g[19] = f32::from(obs.rule_tsumo_zon);
    g[20] = f32::from(obs.rule_honba_200);
    g[21] = f32::from(obs.rule_kita_ron_allowed);
    g[22] = f32::from(obs.domain_is_alt);
    g[23] = f32::from(obs.phase == DecisionPhase::CallResponse);
    g[24] = f32::from(obs.phase == DecisionPhase::AfterCall);
    g[25] = f32::from(obs.seats[0].riichi == RiichiState::Established);
    g[26] = f32::from(obs.seats[0].riichi == RiichiState::Pending);
    let self_since_r = riichi_at[0]
        .map(|r| disc_cnt[0].saturating_sub(r))
        .unwrap_or(0);
    g[27] = (f32::from(self_since_r) / 20.0).min(2.0);
    g[28] = (obs.seats[0].melds.len() as f32) / 4.0;
    g[29] = f32::from(open_melds[0] > 0);
    g[30] = f32::from(obs.dealer.index() == 0);
    g[31] = ((i64::from(scores[0]) - 35_000) as f32 / 35_000.0).clamp(-2.0, 2.5);
    g[32 + ranks[0]] = 1.0;
    g[35] = (f32::from(disc_cnt[0]) / 20.0).min(2.0);
    g[36] = f32::from(streak[0].min(8)) / 8.0;
    g[37] = (usize::from(meld_red5[0][0]) + usize::from(meld_red5[0][1])) as f32 / 2.0;
    g[38] = f32::from(inv.pending_kita_count > 0);
    g[39] = f32::from(inv.pending_kan_present);

    // 2. opp_ctx [2, 40] & tiles [2, 27, 96]
    let mut opp_ctx = [[0.0f32; OPP_CTX_SANMA_DIM]; OPP_COUNT_3P];
    let mut tiles = vec![0.0f32; OPP_COUNT_3P * SANMA27_COUNT * TILE_SANMA_DIM];

    for (oi, oc) in opp_ctx.iter_mut().enumerate() {
        let s = oi + 1;
        let seat = &obs.seats[s];
        let r_idx = match seat.riichi {
            RiichiState::None => 0,
            RiichiState::Pending => 1,
            RiichiState::Established => 2,
        };
        oc[r_idx] = 1.0;
        oc[3] = (seat.melds.len() as f32) / 4.0;
        oc[4] = f32::from(open_melds[s]) / 4.0;
        oc[5] = (f32::from(disc_cnt[s]) / 20.0).min(2.0);
        oc[6] = f32::from(seat.concealed_slots) / 13.0;
        let since_r = riichi_at[s]
            .map(|r| disc_cnt[s].saturating_sub(r))
            .unwrap_or(0);
        oc[7] = (f32::from(since_r) / 20.0).min(2.0);
        oc[8] = f32::from(streak[s].min(8)) / 8.0;
        oc[9] = f32::from(obs.dealer.index() == s);
        let other_r = (0..SEAT_COUNT_3P)
            .filter(|&o| o != s && obs.seats[o].riichi != RiichiState::None)
            .count();
        oc[10] = (other_r as f32) / 2.0;
        oc[11] = f32::from(meld_honours[s]);
        oc[12] = f32::from(riichi_tsumogiri[s]);
        if !recent_tsumo[s].is_empty() {
            let hits = recent_tsumo[s].iter().filter(|&&b| b).count();
            oc[13] = (hits as f32) / (recent_tsumo[s].len() as f32);
            oc[14] = (recent_tsumo[s].len() as f32) / 6.0;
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
        oc[29] = (usize::from(river_red5[s][0]) + usize::from(river_red5[s][1])) as f32 / 2.0;
        oc[30] = (f32::from(meld_vis_dora[s]) / 8.0).min(2.0);
        let kita_dora_han = seat
            .kita_count
            .saturating_mul(1u8.saturating_add(dora_cnt[SANMA27_NORTH as usize]));
        oc[31] = f32::from(seat.kita_count) / 4.0;
        oc[32] = (f32::from(kita_dora_han) / 8.0).min(2.0);
        oc[33] = (f32::from(meld_vis_dora[s].saturating_add(kita_dora_han)) / 12.0).min(2.0);
        oc[34] = (f32::from(first_meld_g[s]) / 55.0).min(2.0);
        oc[35] = (f32::from(last_meld_g[s]) / 55.0).min(2.0);
        oc[36] = (f32::from(disc_since_meld[s]) / 20.0).min(2.0);
        oc[37] = (f32::from(first_kita_g[s]) / 55.0).min(2.0);
        oc[38] = (f32::from(last_kita_g[s]) / 55.0).min(2.0);
        oc[39] = (f32::from(disc_since_kita[s]) / 20.0).min(2.0);

        let meld_tiles_sum: f32 = meld_suits[s]
            .iter()
            .map(|&c| f32::from(c))
            .sum::<f32>()
            .max(1.0);
        let mut river_suits = [0u16; 4];
        for t in 0..SANMA27_COUNT {
            river_suits[suit_bucket_sanma27(t)] += u16::from(river_cnt[s][t]);
        }
        let river_sum: f32 = river_suits
            .iter()
            .map(|&c| f32::from(c))
            .sum::<f32>()
            .max(1.0);

        let is_safe_tile =
            |tt: usize| -> bool { river_cnt[s][tt] > 0 || passed_after_riichi[s][tt] };

        for t in 0..SANMA27_COUNT {
            let off = (oi * SANMA27_COUNT + t) * TILE_SANMA_DIM;
            let row = &mut tiles[off..off + TILE_SANMA_DIM];
            if t < 18 {
                row[0] = 1.0; // is_full_suit
                row[2 + (t % 9)] = 1.0;
            } else if t == 18 {
                row[1] = 1.0; // is_isolated_terminal (1m)
                row[2] = 1.0; // rank_oh[0]
            } else if t == 19 {
                row[1] = 1.0; // is_isolated_terminal (9m)
                row[10] = 1.0; // rank_oh[8]
            } else if t < 23 {
                row[11] = 1.0; // is_active_wind (E/S/W)
            } else if t == 23 {
                row[12] = 1.0; // is_north_tile (N)
            } else {
                row[13] = 1.0; // is_dragon (P/F/C)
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
                if let Some(nt) = near_sanma27(t, d) {
                    row[20 + di] = f32::from(inv.unknown[nt]) / 4.0;
                    if river_cnt[s][nt] > 0 {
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
            row[27] = f32::from(river_cnt[s][t]) / 4.0;
            row[28] = f32::from(hand_cut[s][t]);
            row[29] = f32::from(draw_cut[s][t]);
            if let Some(ep) = earliest_p[s][t] {
                row[30] = (f32::from(ep + 1) / 20.0).min(2.0);
                row[31] = f32::from(ep < 5);
            }
            if let Some(lp) = latest_p[s][t] {
                row[32] = (f32::from(lp + 1) / 20.0).min(2.0);
            }
            if let Some(eg) = earliest_g[s][t] {
                row[33] = (f32::from(eg) / 55.0).min(2.0);
            }
            if let Some(lg) = latest_g[s][t] {
                row[34] = (f32::from(lg) / 55.0).min(2.0);
            }
            row[35] = f32::from(after_own_riichi[s][t]);
            row[36] = f32::from(passed_after_riichi[s][t]);
            row[37] = f32::from(since_last[s][t]);
            row[38] = f32::from(passed_hand_chg[s][t]);
            row[39] = f32::from(riichi_at[s].is_some() && passed_pre_riichi[s][t]);
            row[40] = f32::from(before_first_meld[s][t]);
            row[41] = f32::from(after_first_meld[s][t]);
            row[42] = f32::from(after_last_meld[s][t]);
            row[43] = f32::from(after_last_kita[s][t]);

            let others_river: u8 = (0..SEAT_COUNT_3P)
                .filter(|&o| o != s)
                .map(|o| river_cnt[o][t])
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

            fill_offset_sanma(row, 53, t, riichi_tile[s]);
            fill_offset_sanma(row, 60, t, last_hand[s]);
            fill_offset_sanma(row, 67, t, last_meld_discard[s]);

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
            if t == usize::from(SANMA27_NORTH) {
                row[85] = f32::from(seat.kita_count) / 4.0;
                row[86] = f32::from(table_kita_count) / 4.0;
            }
            if t == 4 || t == 13 {
                let su = if t == 4 { 0 } else { 1 };
                row[87] = f32::from(inv.unknown_red[su]);
                row[88] = f32::from(own_hand_red5[su]);
                row[89] = f32::from(meld_red5[s][su]);
                row[90] = f32::from(river_red5[s][su]);
                row[91] = f32::from(river_red5_hand[s][su]);
                let other_vis = ind_red5[su]
                    || (0..SEAT_COUNT_3P)
                        .any(|o| o != s && (meld_red5[o][su] || unclaimed_river_red5[o][su]));
                row[92] = f32::from(other_vis);
            }
            row[93] = f32::from(after_first_kita[s][t]);
            row[94] = f32::from(before_first_kita[s][t]);
            row[95] = f32::from(post_kita_hand_cut[s][t]);
        }
    }

    let opp_hist = match obs.opp_tallies {
        Some(t) if v62 => {
            let ch = u32::from(obs.completed_hands.unwrap_or(0));
            [t[0].to_opp_hist_row_v3(ch), t[1].to_opp_hist_row_v3(ch)]
        }
        Some(t) => [t[0].to_opp_hist_row(), t[1].to_opp_hist_row()],
        None => [[0.0f32; OPP_HIST_DIM]; OPP_COUNT_3P],
    };

    let mut g_ext = [0.0f32; 8];
    let mut oc_ext = [[0.0f32; 8]; OPP_COUNT_3P];
    if v62 {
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
        g_ext[0] = (f32::from(unseen_dora) / 12.0).min(2.0);
        g_ext[1] = f32::from(inv.unknown[nt]) / 4.0;
        g_ext[2] = f32::from(dora_cnt[nt]) / 4.0;
        g_ext[3] = (f32::from(own_hand_dora + u16::from(meld_vis_dora[0]) + own_kita_dora) / 12.0)
            .min(2.0);
        g_ext[4] = ((12_000 - i64::from(scores[0])) as f32 / 12_000.0).clamp(0.0, 1.5);
        g_ext[5] = ((40_000 - i64::from(scores[0])) as f32 / 20_000.0).clamp(-2.0, 2.5);
        g_ext[6] = f32::from(seat_draws_left_sanma(obs.live_wall_remaining, actor_rel, 0)) / 19.0;
        g_ext[7] = f32::from(river_cnt[1][nt] > 0 || river_cnt[2][nt] > 0);

        let pending_kita_actor: Option<usize> = if obs.phase == DecisionPhase::CallResponse
            && let Some(PublicEventSanma::KitaDeclared { actor }) =
                last_turn_ev_idx.and_then(|i| obs.events.get(i))
        {
            Some(actor.index())
        } else {
            None
        };
        for (oi, ext) in oc_ext.iter_mut().enumerate() {
            let s = oi + 1;
            let other_opp = 3 - s;
            ext[0] = ((12_000 - i64::from(scores[s])) as f32 / 12_000.0).clamp(0.0, 1.5);
            ext[1] = ((40_000 - i64::from(scores[s])) as f32 / 20_000.0).clamp(-2.0, 2.5);
            ext[2] = f32::from(river_cnt[s][nt] > 0);
            ext[3] = f32::from(after_own_riichi[s][nt]);
            ext[4] = (f32::from(streak[s]) / 18.0).min(1.5);
            ext[5] = f32::from(seat_draws_left_sanma(
                obs.live_wall_remaining,
                actor_rel,
                s as u8,
            )) / 19.0;
            ext[6] = ((i64::from(scores[s]) - i64::from(scores[other_opp])) as f32 / 25_000.0)
                .clamp(-2.0, 2.0);
            ext[7] = f32::from(pending_kita_actor == Some(s));
        }
    }

    Ok((
        DefenseFeaturesV6Sanma {
            tiles,
            global_ctx: g,
            opp_ctx,
            events: ev_rows,
            prefix_summary: prefix,
            unknown_red: inv.unknown_red,
            opp_hist,
            candidates: obs.candidates.clone(),
            window,
        },
        g_ext,
        oc_ext,
    ))
}

/// Lightweight scalar-only feature builder for `DTB5S` export (`encode_header_v5_sanma`).
///
/// Runs full `obs.validate()` and computes the exact scalar `global_ctx` / `opp_ctx` / `unknown_red` /
/// `opp_hist` fields serialized into the 208-byte `HEADER_V5_SANMA`, skipping ~60 KB/row of dead
/// `tiles` (`[2, 27, 96]`), `events` (`[T, 84]`), `prefix_summary` (`[326]`), and event replay work.
pub fn build_v6_sanma_header_features(
    obs: &PublicObservationSanma,
    window: usize,
) -> Result<DefenseFeaturesV6Sanma> {
    build_v6_sanma_header_features_versioned(obs, window, false)
}

pub fn build_v62_sanma_header_features(
    obs: &PublicObservationSanma,
    window: usize,
) -> Result<DefenseFeaturesV6Sanma> {
    build_v6_sanma_header_features_versioned(obs, window, true)
}

fn build_v6_sanma_header_features_versioned(
    obs: &PublicObservationSanma,
    window: usize,
    v62: bool,
) -> Result<DefenseFeaturesV6Sanma> {
    let inv: InventorySanma = obs.validate()?;

    let scores = [obs.seats[0].score, obs.seats[1].score, obs.seats[2].score];
    let (ranks, ordered_scores) = seat_ranks_3p(&scores, obs.dealer.index(), obs.kyoku);
    let is_all_last = (obs.round_wind == 1 && obs.kyoku == 3) || obs.round_wind >= 2;
    let under_40k_all_last = is_all_last && ordered_scores[0] < 40_000;
    let honba_ron_unit = if obs.rule_honba_200 { 200 } else { 300 };
    let pot_bonus = i32::from(obs.honba) * honba_ron_unit + i32::from(obs.riichi_sticks) * 1000;

    let mut g = [0.0f32; GLOBAL_CTX_SANMA_DIM];
    g[9] = f32::from(under_40k_all_last);
    g[12] = (pot_bonus.clamp(0, 10_000) as f32) / 5000.0;
    g[31] = ((i64::from(scores[0]) - 35_000) as f32 / 35_000.0).clamp(-2.0, 2.5);
    g[32 + ranks[0]] = 1.0;
    g[38] = f32::from(inv.pending_kita_count > 0);
    g[39] = f32::from(inv.pending_kan_present);

    let mut opp_ctx = [[0.0f32; OPP_CTX_SANMA_DIM]; OPP_COUNT_3P];
    for (oi, oc) in opp_ctx.iter_mut().enumerate() {
        let s = oi + 1;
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
    }

    let opp_hist = match obs.opp_tallies {
        Some(t) if v62 => {
            let ch = u32::from(obs.completed_hands.unwrap_or(0));
            [t[0].to_opp_hist_row_v3(ch), t[1].to_opp_hist_row_v3(ch)]
        }
        Some(t) => [t[0].to_opp_hist_row(), t[1].to_opp_hist_row()],
        None => [[0.0f32; OPP_HIST_DIM]; OPP_COUNT_3P],
    };

    Ok(DefenseFeaturesV6Sanma {
        tiles: Vec::new(),
        global_ctx: g,
        opp_ctx,
        events: Vec::new(),
        prefix_summary: [0.0f32; PREFIX_SANMA_DIM],
        unknown_red: inv.unknown_red,
        opp_hist,
        candidates: Vec::new(),
        window,
    })
}

pub fn default_zero_tallies_sanma() -> [StyleTallySanma; OPP_COUNT_3P] {
    [StyleTallySanma::default(), StyleTallySanma::default()]
}
