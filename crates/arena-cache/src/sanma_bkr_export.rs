//! Zero-JSON / Zero-MJAI native Sanma `BKR1` (and direct replay XML) -> `DTB5S` exporter.
//!
//! Steps `BkrTableState` directly over `EventWord32` words with zero JSON parsing,
//! computes ground-truth labels via `arena_rules::reader_teacher::generate_sanma`,
//! validates 108-tile conservation & recorded Ron eligibility, and packs `DTB5` packets.

use crate::dtb5_sanma::{SanmaTrainingRow, write_compact_v5_sanma_packet_versioned};
use crate::features_v6_sanma::{
    DefenseFeaturesV6Sanma, build_v6_sanma_features, build_v6_sanma_header_features,
    build_v62_sanma_features, build_v62_sanma_header_features,
};
use crate::labels::Split;
use crate::observation::{DecisionPhase, DiscardOrigin, RiichiState};
use crate::sanma_obs::{
    MeldKindSanma, PublicDiscardSanma, PublicEventSanma, PublicMeldSanma, PublicObservationSanma,
    PublicSeatSanma,
};
use crate::sanma_schema::{
    CandidateKeySanma, DEFAULT_WINDOW_SANMA, GLOBAL_CTX_SANMA_DIM, OPP_COUNT_3P, OPP_CTX_SANMA_DIM,
    PREFIX_SANMA_DIM, RelativeSeat3, SANMA27_COUNT, SEAT_COUNT_3P, Tile27, TileFace29,
};
use crate::schema::{CacheError, Result};
use crate::style_tally::{StyleTallyTrackerSanma, TALLY_SANMA_DIM, TALLY_SANMA_V3_DIM};
use arena_lut::bitpack::{MeldKindCompact, MeldPack32};
use arena_replay::{
    BkrDocument, BkrKyoku, BkrRecorderConfig, BkrStatus, BkrTableState, EventOpcode, EventWord32,
    KyokuSettlement, TenhouGoType, xml_to_bkr_sanma_hanchan_aka,
};
use arena_rules::notation::MeldKind as RuleMeldKind;
use arena_rules::reader_teacher::{
    ReaderInput, ReaderLabelsSanma, ReaderMeld, ReaderRuleProfile, generate_sanma,
};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

pub const SANMA_COVERAGE_KEYS: [&str; 10] = [
    "ron", "count", "wait", "tenpai", "shanten", "base_win", "yaku", "shape", "han", "fu",
];

#[derive(Clone, Debug, Default)]
pub struct SanmaExportStats {
    pub games_processed: u64,
    pub kyokus_processed: u64,
    pub kyokus_rejected: u64,
    pub rows_emitted: u64,
    pub discard_rows: u64,
    pub call_response_rows: u64,
    pub kita_events: u64,
    pub kita_declared_rows: u64,
    pub kakan_declared_rows: u64,
    pub discard_call_rows: u64,
    pub call_response_rows_rejected: u64,
    pub audit_ron_not_eligible: u64,
    pub kyoku_reject_reasons: Vec<String>,
    /// Per-task row coverage (rows with >=1 valid label), ordered by `SANMA_COVERAGE_KEYS`.
    pub label_coverage: [u64; 10],
    /// Per-task valid element counts, ordered by `SANMA_COVERAGE_KEYS`.
    pub label_counts: [u64; 10],
    pub ron_eligible_rows: u64,
    pub ron_positive_labels: u64,
    pub ipw_min: f64,
    pub ipw_max: f64,
    pub ipw_sum: f64,
}

/// Post-subsampling raw opponent style counts aligned 1-to-1 with emitted DTB5 rows
/// (`26` fields for V6.1 `schema_version=2`; `29` fields for V6.2 `schema_version=3`).
#[derive(Clone, Debug, Default)]
pub struct SanmaAuditCounts {
    pub groups: Vec<String>,
    pub decision_ids: Vec<String>,
    pub completed_hands: Vec<u8>,
    pub live26: Vec<[[i64; TALLY_SANMA_DIM]; OPP_COUNT_3P]>,
    pub prior26: Vec<[[i64; TALLY_SANMA_DIM]; OPP_COUNT_3P]>,
    pub live29: Vec<[[i64; TALLY_SANMA_V3_DIM]; OPP_COUNT_3P]>,
    pub prior29: Vec<[[i64; TALLY_SANMA_V3_DIM]; OPP_COUNT_3P]>,
    pub tally_dim: usize,
}

/// Verified provenance & canonical gameplay hash extracted from a `BKR1` or Tenhou Sanma XML document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SanmaBkrInspection {
    pub status: String,
    pub is_target_rules: bool,
    pub all_kyokus_settled: bool,
    pub gameplay_hash: String,
    pub room_tier: Option<String>,
    pub is_soku: Option<bool>,
    pub started_at_ms: i64,
    pub game_id: Option<String>,
    pub kyoku_count: usize,
}

/// Native packed buffers for `decode_compact_v5_sanma_cuda` (eliminates Python byte-loop overhead).
#[derive(Clone, Debug)]
pub struct RawPackedSanmaV5 {
    pub n: usize,
    pub max_var_len: usize,
    pub max_ev_len: usize,
    pub var_lens: Vec<i32>,
    pub ev_lens: Vec<i32>,
    pub raw_ev_counts: Vec<i32>,
    pub compact_ev_counts: Vec<i32>,
    pub cand_widths: Vec<i32>,
    pub var_mat: Vec<u8>,
    pub ev_mat: Vec<u8>,
}

/// Native flat CSR packed buffers for `decode_compact_v5_sanma_cuda` (zero rectangular zero-padding).
#[derive(Clone, Debug)]
pub struct RawPackedSanmaV5Csr {
    pub n: usize,
    pub var_offs: Vec<u32>,
    pub ev_offs: Vec<u32>,
    pub raw_ev_counts: Vec<i32>,
    pub compact_ev_counts: Vec<i32>,
    pub cand_widths: Vec<i32>,
    pub var_data: Vec<u8>,
    pub ev_data: Vec<u8>,
}

/// Counts & widths extracted from already-flat CSR `var` and `events` buffers (zero blob copies).
#[derive(Clone, Debug)]
pub struct RawSanmaV5CsrCounts {
    pub n: usize,
    pub raw_ev_counts: Vec<i32>,
    pub compact_ev_counts: Vec<i32>,
    pub cand_widths: Vec<i32>,
}

#[derive(Clone, Copy, Debug)]
pub struct SanmaExportOptions {
    pub split: Split,
    pub window: usize,
    pub chunk_size: usize,
    /// If `Some(k)`, uniformly subsample up to `k` discard decisions per kyoku (`None` = keep all).
    pub per_kyoku: Option<usize>,
    /// Number of `CallResponse` samples (KitaDeclared / Kakan windows) per kyoku.
    pub call_response_per_kyoku: usize,
    /// Number of ordinary opponent-discard `CallResponse` samples (legal Pon / Daiminkan / Ron
    /// windows right after `Dahai`, `g[23]=1, g[38]=0, g[39]=0`) per kyoku (`0` = disabled).
    pub discard_call_response_per_kyoku: usize,
    pub seed: u64,
    /// Schema version: `2` = V6.1 (`defense-sanma-v6` / `sanma-style32-v2`),
    /// `3` = V6.2 (`defense-sanma-v6.2` / `sanma-style32-v3`).
    pub schema_version: u8,
    /// Enable causal exact-IPW systematic PPS importance sampling over discards when `per_kyoku` is set.
    pub importance_sample: bool,
}

impl SanmaExportOptions {
    #[inline]
    pub const fn is_v62(self) -> bool {
        self.schema_version >= 3
    }
}

impl Default for SanmaExportOptions {
    fn default() -> Self {
        Self {
            split: Split::Train,
            window: DEFAULT_WINDOW_SANMA,
            chunk_size: 128,
            per_kyoku: None,
            call_response_per_kyoku: 2,
            discard_call_response_per_kyoku: 0,
            seed: 42,
            schema_version: 2,
            importance_sample: false,
        }
    }
}

/// Solve exact PPS inclusion probabilities `p_i = min(1.0, alpha * w_i)` with `sum_i p_i == limit`.
pub fn solve_pps_probabilities(weights: &[f64], limit: usize) -> Vec<f64> {
    let n = weights.len();
    if n == 0 || limit == 0 {
        return vec![0.0; n];
    }
    if n <= limit {
        return vec![1.0; n];
    }
    let target = limit as f64;
    let mut capped = vec![false; n];
    let mut p = vec![0.0f64; n];
    loop {
        let mut n_capped = 0usize;
        let mut sum_uncapped = 0.0f64;
        for i in 0..n {
            if capped[i] {
                n_capped += 1;
            } else {
                sum_uncapped += weights[i];
            }
        }
        let rem = target - (n_capped as f64);
        if rem <= 0.0 || sum_uncapped <= 0.0 {
            for i in 0..n {
                p[i] = if capped[i] { 1.0 } else { 0.0 };
            }
            break;
        }
        let alpha = rem / sum_uncapped;
        let mut newly_capped = false;
        for i in 0..n {
            if !capped[i] && alpha * weights[i] >= 1.0 {
                capped[i] = true;
                newly_capped = true;
            }
        }
        if !newly_capped {
            for i in 0..n {
                p[i] = if capped[i] {
                    1.0
                } else {
                    (alpha * weights[i]).min(1.0)
                };
            }
            break;
        }
    }
    p
}

/// Deterministic chronological systematic PPS sample of exact size `limit` with exact `ipw = 1/p_i`.
pub fn sample_systematic_pps(
    weights: &[f64],
    limit: usize,
    seed_key: u64,
) -> (Vec<bool>, Vec<f32>) {
    let n = weights.len();
    if limit == 0 {
        return (vec![false; n], vec![1.0; n]);
    }
    if n <= limit {
        return (vec![true; n], vec![1.0; n]);
    }
    let probs = solve_pps_probabilities(weights, limit);
    let u = ((splitmix64(seed_key) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut keep = vec![false; n];
    let mut ipws = vec![1.0f32; n];
    let mut cum = 0.0f64;
    let mut next_k = 0usize;
    for i in 0..n {
        let pi = probs[i];
        ipws[i] = if pi > 0.0 { (1.0 / pi) as f32 } else { 1.0 };
        cum += pi;
        if next_k < limit {
            let thresh = u + (next_k as f64);
            if cum > thresh || (i + 1 == n && next_k < limit) {
                keep[i] = true;
                next_k += 1;
            }
        }
    }
    (keep, ipws)
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn hash_game_id(game_id: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in game_id.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Deterministic game-level split (`train / calibration / test`) with zero kyoku leakage.
pub fn split_of_sanma_game(game_id: &str, test_per_mille: u64, cal_per_mille: u64) -> Split {
    let bucket = splitmix64(hash_game_id(game_id)) % 1000;
    if bucket < test_per_mille {
        Split::Test
    } else if bucket < test_per_mille + cal_per_mille {
        Split::Calibration
    } else {
        Split::Train
    }
}

#[inline]
fn rel_seat(abs: usize, viewer: usize) -> RelativeSeat3 {
    RelativeSeat3::from_seats(abs, viewer)
}

fn meld_pack_to_public(mp: MeldPack32, owner_abs: usize, viewer: usize) -> Result<PublicMeldSanma> {
    let kind = match mp.kind() {
        MeldKindCompact::Pon => MeldKindSanma::Pon,
        MeldKindCompact::Daiminkan => MeldKindSanma::OpenKan,
        MeldKindCompact::Kakan => MeldKindSanma::AddedKan,
        MeldKindCompact::Ankan => MeldKindSanma::ClosedKan,
        other => {
            return Err(CacheError(format!(
                "unsupported meld kind in Sanma BKR: {other:?}"
            )));
        }
    };
    let (tids, len, primary_opt) = mp.unpack_tids();
    let mut tiles = Vec::with_capacity(len);
    for &tid in &tids[..len] {
        tiles.push(TileFace29::from_tid(tid)?);
    }
    let source = if mp.from_rel() == 0 || kind == MeldKindSanma::ClosedKan {
        None
    } else {
        let src_abs = (owner_abs + usize::from(mp.from_rel())) % SEAT_COUNT_3P;
        Some(rel_seat(src_abs, viewer))
    };
    let called_index = match (kind, primary_opt) {
        (MeldKindSanma::ClosedKan, _) => None,
        (MeldKindSanma::AddedKan, _) => Some((len.saturating_sub(1)) as u8),
        (_, Some(ptid)) => {
            let pf = TileFace29::from_tid(ptid)?;
            tiles.iter().position(|&f| f == pf).map(|i| i as u8)
        }
        (_, None) => Some(0),
    };
    Ok(PublicMeldSanma {
        kind,
        tiles,
        source,
        called_index,
    })
}

fn meld_pack_to_reader_meld(mp: MeldPack32) -> Result<ReaderMeld> {
    let kind = match mp.kind() {
        MeldKindCompact::Pon => RuleMeldKind::Pon,
        MeldKindCompact::Daiminkan => RuleMeldKind::KanOpen,
        MeldKindCompact::Kakan => RuleMeldKind::KanAdded,
        MeldKindCompact::Ankan => RuleMeldKind::KanClosed,
        other => {
            return Err(CacheError(format!(
                "unsupported meld kind for Sanma teacher: {other:?}"
            )));
        }
    };
    let (tids, len, _) = mp.unpack_tids();
    let mut faces = Vec::with_capacity(len);
    for &tid in &tids[..len] {
        faces.push(TileFace29::from_tid(tid)?.to_face37());
    }
    Ok(ReaderMeld { kind, faces })
}

/// Build viewer-perspective `PublicObservationSanma`, concealed count targets, Ron targets, and
/// `ReaderLabelsSanma` at the exact current `BkrTableState` snapshot.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "project one seat from borrowed replay and pending-call state without copying the table"
)]
fn build_decision_row(
    decision_id: String,
    group: String,
    split: Split,
    viewer: usize,
    phase: DecisionPhase,
    st: &BkrTableState,
    abs_events: &[AbsPublicEvent],
    claimed_rivers: &[Vec<bool>; SEAT_COUNT_3P],
    double_riichi_abs: &[bool; SEAT_COUNT_3P],
    pending_decl: Option<PendingDecl>,
    tracker: &StyleTallyTrackerSanma,
    window: usize,
    inverse_probability: f32,
) -> Result<SanmaTrainingRow> {
    build_decision_row_with_mode(
        decision_id,
        group,
        split,
        viewer,
        phase,
        st,
        abs_events,
        claimed_rivers,
        double_riichi_abs,
        pending_decl,
        tracker,
        window,
        inverse_probability,
        true,
        false,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "project one seat from borrowed replay and pending-call state without copying the table"
)]
fn build_decision_row_with_mode(
    decision_id: String,
    group: String,
    split: Split,
    viewer: usize,
    phase: DecisionPhase,
    st: &BkrTableState,
    abs_events: &[AbsPublicEvent],
    claimed_rivers: &[Vec<bool>; SEAT_COUNT_3P],
    double_riichi_abs: &[bool; SEAT_COUNT_3P],
    pending_decl: Option<PendingDecl>,
    tracker: &StyleTallyTrackerSanma,
    window: usize,
    inverse_probability: f32,
    full_features: bool,
    v62: bool,
) -> Result<SanmaTrainingRow> {
    let mut seats_vec = Vec::with_capacity(SEAT_COUNT_3P);
    for rel in 0..SEAT_COUNT_3P {
        let abs = (viewer + rel) % SEAT_COUNT_3P;
        let wind = ((abs + SEAT_COUNT_3P - usize::from(st.dealer)) % SEAT_COUNT_3P) as u8;
        let riichi = match st.riichi_state[abs] {
            0 => RiichiState::None,
            1 => RiichiState::Pending,
            _ => RiichiState::Established,
        };
        let mut discards = Vec::with_capacity(st.rivers[abs].len());
        for (di, &(tid, tsumogiri, rdecl)) in st.rivers[abs].iter().enumerate() {
            let claimed = claimed_rivers[abs].get(di).copied().unwrap_or(false);
            discards.push(PublicDiscardSanma {
                face: TileFace29::from_tid(tid)?,
                origin: if tsumogiri {
                    DiscardOrigin::Draw
                } else {
                    DiscardOrigin::Hand
                },
                declares_riichi: rdecl,
                claimed,
            });
        }
        let mut melds = Vec::with_capacity(st.meld_counts[abs] as usize);
        for mi in 0..(st.meld_counts[abs] as usize) {
            melds.push(meld_pack_to_public(st.melds[abs][mi], abs, viewer)?);
        }
        let mut concealed_slots = st.concealed_tids[abs].len() as u8;
        if let Some(pd) = pending_decl {
            match pd {
                PendingDecl::KitaDeclared { actor: p_actor } if p_actor == abs => {
                    concealed_slots = concealed_slots.saturating_sub(1);
                }
                PendingDecl::KanDeclared {
                    actor: p_actor, mp, ..
                } if p_actor == abs => {
                    let delta = if mp.kind() == MeldKindCompact::Ankan {
                        4
                    } else {
                        1
                    };
                    concealed_slots = concealed_slots.saturating_sub(delta);
                }
                _ => {}
            }
        }
        seats_vec.push(PublicSeatSanma {
            wind,
            score: st.scores[abs],
            riichi,
            concealed_slots,
            kita_count: st.kita_counts[abs],
            discards,
            melds,
        });
    }
    let seats: [PublicSeatSanma; SEAT_COUNT_3P] = seats_vec
        .try_into()
        .map_err(|_| CacheError("seat array conversion failed".into()))?;

    let mut own_hand = Vec::with_capacity(st.concealed_tids[viewer].len());
    for &tid in &st.concealed_tids[viewer] {
        own_hand.push(TileFace29::from_tid(tid)?);
    }
    let current_draw = if phase == DecisionPhase::AfterDraw {
        st.last_drawn_tid[viewer]
            .map(TileFace29::from_tid)
            .transpose()?
    } else {
        None
    };

    let mut dora_indicators = Vec::with_capacity(st.dora_count as usize);
    for i in 0..(st.dora_count as usize) {
        dora_indicators.push(TileFace29::from_tid(st.dora_indicators[i])?);
    }

    let mut events = Vec::with_capacity(abs_events.len() + usize::from(pending_decl.is_some()));
    for ev in abs_events {
        events.push(ev.to_relative(viewer)?);
    }
    if let Some(pd) = pending_decl {
        events.push(pd.to_relative_event(viewer)?);
    }

    // Legal discard/riichi candidates for viewer during AfterDraw/AfterCall (empty during CallResponse).
    let mut candidates = Vec::new();
    if matches!(phase, DecisionPhase::AfterDraw | DecisionPhase::AfterCall) {
        // Kuikae tile after Pon: cannot discard exact called kind immediately after Pon
        let kuikae_t27 = if phase == DecisionPhase::AfterCall {
            let mc = st.meld_counts[viewer] as usize;
            if mc > 0 && st.melds[viewer][mc - 1].kind() == MeldKindCompact::Pon {
                let b34 = st.melds[viewer][mc - 1].base_tile34();
                Tile27::from_tile34(b34).ok()
            } else {
                None
            }
        } else {
            None
        };
        let mut seen_face = [false; 29];
        if st.riichi_state[viewer] >= 1 {
            if let Some(draw_f) = current_draw {
                candidates.push(CandidateKeySanma {
                    face: draw_f,
                    declares_riichi: false,
                });
            }
        } else {
            let mc = st.meld_counts[viewer] as usize;
            let is_closed = (0..mc).all(|mi| st.melds[viewer][mi].kind() == MeldKindCompact::Ankan);
            let min_riichi_draws = if st.rule.allow_riichi_without_next_draw {
                1
            } else {
                3
            };
            let can_riichi_now = phase == DecisionPhase::AfterDraw
                && is_closed
                && st.scores[viewer] >= 1000
                && st.live_wall_remaining >= min_riichi_draws
                && own_hand.len() + mc * 3 == 14;
            let riichi_tenpai_mask34: u64 = if can_riichi_now {
                let mut counts = [0u8; 34];
                let mut owned = [0u8; 34];
                let mut ok = true;
                for &f in &own_hand {
                    let k = arena_lut::tactical::face37_to_t34(f.to_face37());
                    if k >= 34 || counts[k] >= 4 {
                        ok = false;
                        break;
                    }
                    counts[k] += 1;
                    owned[k] += 1;
                }
                for mi in 0..mc {
                    let (tids, mlen, _) = st.melds[viewer][mi].unpack_tids();
                    for &tid in &tids[..mlen] {
                        let k = usize::from(tid >> 2);
                        if k < 34 {
                            owned[k] = owned[k].saturating_add(1).min(4);
                        }
                    }
                }
                if ok {
                    let codes = arena_lut::lut::encode34(&counts);
                    let lut = arena_lut::lut::luts();
                    let mut mask = 0u64;
                    for k in 0..34 {
                        if counts[k] == 0 {
                            continue;
                        }
                        counts[k] -= 1;
                        owned[k] = owned[k].saturating_sub(1);
                        let mut codes_sub = codes;
                        codes_sub[(k / 9).min(3)] -= arena_lut::lut::POW34[k];
                        if lut.wait_mask_34_3p(&counts, &codes_sub, mc, &owned) != 0 {
                            mask |= 1u64 << k;
                        }
                        counts[k] += 1;
                        owned[k] = owned[k].saturating_add(1).min(4);
                    }
                    mask
                } else {
                    0
                }
            } else {
                0
            };
            for &f in &own_hand {
                if kuikae_t27 == Some(f.tile_type()) {
                    continue;
                }
                if !seen_face[f.index()] {
                    seen_face[f.index()] = true;
                    candidates.push(CandidateKeySanma {
                        face: f,
                        declares_riichi: false,
                    });
                    let k = arena_lut::tactical::face37_to_t34(f.to_face37());
                    if k < 34 && (riichi_tenpai_mask34 & (1u64 << k)) != 0 {
                        candidates.push(CandidateKeySanma {
                            face: f,
                            declares_riichi: true,
                        });
                    }
                }
            }
        }
    }

    let opp_tallies = tracker.opp_tallies(viewer);
    let opp_prior_tallies = tracker.opp_prior_tallies(viewer);

    let pending_actor = match pending_decl {
        Some(PendingDecl::KitaDeclared { actor })
        | Some(PendingDecl::KanDeclared { actor, .. }) => Some(actor),
        None if phase == DecisionPhase::CallResponse => {
            st.last_discard.map(|(a, _)| usize::from(a))
        }
        None => None,
    };
    let actor_rel = match phase {
        DecisionPhase::AfterDraw | DecisionPhase::AfterCall => rel_seat(viewer, viewer),
        DecisionPhase::CallResponse => pending_actor
            .map(|a| rel_seat(a, viewer))
            .unwrap_or_else(|| rel_seat(usize::from(st.last_actor), viewer)),
    };

    let obs = PublicObservationSanma {
        seats,
        own_hand,
        current_draw,
        round_wind: st.round_wind.min(2),
        kyoku: (st.hand_number + 1).clamp(1, 3),
        dealer: rel_seat(usize::from(st.dealer), viewer),
        actor: actor_rel,
        phase,
        honba: st.honba.min(255) as u8,
        riichi_sticks: st.riichi_sticks.min(255) as u8,
        live_wall_remaining: st.live_wall_remaining.min(55),
        unseen_dead_wall_slots: 14u8.saturating_sub(dora_indicators.len() as u8),
        dora_indicators,
        history_complete: true,
        events,
        candidates: candidates.clone(),
        // `arena_lut::rule::GameRule` stores per-non-winner tsumo honba unit (100 -> 200 on 3P ron);
        // tsumo-zon and ron-on-kita are fixed Sanma Tenhou/Majsoul semantics in the engine.
        rule_tsumo_zon: true,
        rule_honba_200: st.rule.honba_unit == 100,
        rule_kita_ron_allowed: true,
        domain_is_alt: false,
        opp_tallies,
        opp_prior_tallies,
        completed_hands: tracker.completed_hands(),
    };

    let (features, features_v62) = if v62 {
        if full_features {
            let f62 = build_v62_sanma_features(&obs, window)?;
            let mut g40 = [0.0f32; GLOBAL_CTX_SANMA_DIM];
            g40.copy_from_slice(&f62.global_ctx[..GLOBAL_CTX_SANMA_DIM]);
            let mut oc40 = [[0.0f32; OPP_CTX_SANMA_DIM]; OPP_COUNT_3P];
            for (dst, src) in oc40.iter_mut().zip(&f62.opp_ctx) {
                dst.copy_from_slice(&src[..OPP_CTX_SANMA_DIM]);
            }
            let f_compat = DefenseFeaturesV6Sanma {
                tiles: f62.tiles.clone(),
                global_ctx: g40,
                opp_ctx: oc40,
                events: f62.events.clone(),
                prefix_summary: [0.0f32; PREFIX_SANMA_DIM],
                unknown_red: f62.unknown_red,
                opp_hist: f62.opp_hist,
                candidates: f62.candidates.clone(),
                window: f62.window,
            };
            (f_compat, Some(f62))
        } else {
            (build_v62_sanma_header_features(&obs, window)?, None)
        }
    } else if full_features {
        (build_v6_sanma_features(&obs, window)?, None)
    } else {
        (build_v6_sanma_header_features(&obs, window)?, None)
    };

    // Build ground-truth concealed count_target [2, 27] and ReaderLabelsSanma [2]
    let mut count_target = [[0u8; SANMA27_COUNT]; OPP_COUNT_3P];
    let mut labels_vec = Vec::with_capacity(OPP_COUNT_3P);
    let mut opp_is_furiten = [false; OPP_COUNT_3P];

    let active_ron_face37 = match pending_decl {
        Some(PendingDecl::KitaDeclared { .. }) => Some(30u8), // North in Face37
        Some(PendingDecl::KanDeclared { added_tid, .. }) => {
            Some(TileFace29::from_tid(added_tid)?.to_face37())
        }
        None if phase == DecisionPhase::CallResponse => st
            .last_discard
            .map(|(_, dtid)| TileFace29::from_tid(dtid).map(|f| f.to_face37()))
            .transpose()?,
        None => None,
    };
    let is_ankan_window = matches!(
        pending_decl,
        Some(PendingDecl::KanDeclared { mp, .. }) if mp.kind() == MeldKindCompact::Ankan
    );
    let viewer_ron_face37_mask: u64 =
        if matches!(phase, DecisionPhase::AfterDraw | DecisionPhase::AfterCall) {
            let mut mask = 0u64;
            for &f in &obs.own_hand {
                mask |= 1u64 << f.to_face37();
            }
            mask
        } else {
            0u64
        };
    let is_kita_window = matches!(pending_decl, Some(PendingDecl::KitaDeclared { .. }));

    // Publicly spent faces outside a specific opponent's concealed hand, melds, and dora indicators:
    let dora_faces37: Vec<u8> = obs.dora_indicators.iter().map(|f| f.to_face37()).collect();

    for oi in 0..OPP_COUNT_3P {
        let abs = (viewer + oi + 1) % SEAT_COUNT_3P;
        let mut opp_tids = st.concealed_tids[abs].clone();
        if let Some(pd) = pending_decl {
            match pd {
                PendingDecl::KitaDeclared { actor: p_actor } if p_actor == abs => {
                    if let Some(pos) = opp_tids.iter().position(|&id| (120..=123).contains(&id)) {
                        opp_tids.remove(pos);
                    }
                }
                PendingDecl::KanDeclared {
                    actor: p_actor,
                    mp,
                    added_tid,
                } if p_actor == abs => {
                    if mp.kind() == MeldKindCompact::Ankan {
                        let (tids, len, _) = mp.unpack_tids();
                        for &kt in &tids[..len] {
                            if let Some(pos) = opp_tids.iter().position(|&id| id == kt) {
                                opp_tids.remove(pos);
                            }
                        }
                    } else if let Some(pos) = opp_tids.iter().position(|&id| id == added_tid) {
                        opp_tids.remove(pos);
                    }
                }
                _ => {}
            }
        }
        let mut concealed_f37 = Vec::with_capacity(opp_tids.len());
        for &tid in &opp_tids {
            let f29 = TileFace29::from_tid(tid)?;
            count_target[oi][f29.tile_type().index()] += 1;
            concealed_f37.push(f29.to_face37());
        }
        let mut rmelds = Vec::with_capacity(st.meld_counts[abs] as usize + 1);
        for mi in 0..(st.meld_counts[abs] as usize) {
            rmelds.push(meld_pack_to_reader_meld(st.melds[abs][mi])?);
        }
        if let Some(PendingDecl::KanDeclared {
            actor: p_actor, mp, ..
        }) = pending_decl
            && p_actor == abs
        {
            match mp.kind() {
                MeldKindCompact::Kakan => {
                    let target_t34 = mp.base_tile34();
                    let upgraded = meld_pack_to_reader_meld(mp)?;
                    if let Some(pon) = rmelds.iter_mut().find(|m| {
                        m.kind == RuleMeldKind::Pon
                            && m.faces.first().copied().is_some_and(|f37| {
                                TileFace29::from_face37(f37)
                                    .is_ok_and(|f| f.tile_type().to_tile34() == target_t34)
                            })
                    }) {
                        *pon = upgraded;
                    }
                }
                MeldKindCompact::Ankan => {
                    rmelds.push(meld_pack_to_reader_meld(mp)?);
                }
                _ => {}
            }
        }

        // Collect all other publicly spent faces (own_hand + all unclaimed rivers + other melds + all Kitas + pending decl)
        let mut unavailable = Vec::with_capacity(64);
        for &f in &obs.own_hand {
            unavailable.push(f.to_face37());
        }
        for s_rel in 0..SEAT_COUNT_3P {
            let s_abs = (viewer + s_rel) % SEAT_COUNT_3P;
            for d in &obs.seats[s_rel].discards {
                if !d.claimed {
                    unavailable.push(d.face.to_face37());
                }
            }
            if s_abs != abs {
                for m in &obs.seats[s_rel].melds {
                    for &f in &m.tiles {
                        unavailable.push(f.to_face37());
                    }
                }
            }
            unavailable.extend(std::iter::repeat_n(
                30u8,
                usize::from(obs.seats[s_rel].kita_count),
            )); // North
        }
        if let Some(pd) = pending_decl {
            match pd {
                PendingDecl::KitaDeclared { .. } => unavailable.push(30u8),
                PendingDecl::KanDeclared {
                    actor: p_actor,
                    mp,
                    added_tid,
                } => {
                    if p_actor != abs {
                        if mp.kind() == MeldKindCompact::Ankan {
                            let (tids, len, _) = mp.unpack_tids();
                            for &kt in &tids[..len] {
                                unavailable.push(TileFace29::from_tid(kt)?.to_face37());
                            }
                        } else {
                            unavailable.push(TileFace29::from_tid(added_tid)?.to_face37());
                        }
                    }
                }
            }
        }

        let river_f37: Vec<u8> = obs.seats[oi + 1]
            .discards
            .iter()
            .map(|d| d.face.to_face37())
            .collect();

        // Exact furiten check from BkrTableState masks (river + riichi pass + temp pass)
        let furiten_mask =
            st.own_river_mask64[abs] | st.riichi_pass_mask64[abs] | st.temp_pass_mask64[abs];
        let lut = arena_lut::lut::luts();
        let opp_wait_mask = if concealed_f37.len() + rmelds.len() * 3 == 13 {
            if pending_actor == Some(abs) {
                let mut c34 = [0u8; 34];
                let mut o34 = [0u8; 34];
                for &f37 in &concealed_f37 {
                    let t34 = TileFace29::from_face37(f37)?.tile_type().to_tile34() as usize;
                    c34[t34] += 1;
                    o34[t34] += 1;
                }
                for m in &rmelds {
                    for &f37 in &m.faces {
                        let t34 = TileFace29::from_face37(f37)?.tile_type().to_tile34() as usize;
                        o34[t34] += 1;
                    }
                }
                let codes = arena_lut::lut::encode34(&c34);
                lut.wait_mask_34_3p(&c34, &codes, rmelds.len(), &o34)
            } else {
                lut.wait_mask_34_3p(
                    &st.counts34[abs],
                    &st.hands_base5[abs],
                    rmelds.len(),
                    &st.owned34[abs],
                )
            }
        } else {
            0u64
        };
        let is_furiten = (opp_wait_mask & furiten_mask) != 0;
        opp_is_furiten[oi] = is_furiten;

        // If this opponent is currently acting (e.g., pending KitaDeclared/KanDeclared by `abs`, so has 14/13-1 tiles),
        // handle cleanly: only run 13-tile teacher when `concealed + 3*melds == 13`.
        let opp_active_ron_face37 = if pending_actor == Some(abs) {
            None
        } else {
            active_ron_face37
        };
        let opp_is_kita_window = is_kita_window && pending_actor != Some(abs);
        let opp_is_ankan_window = v62 && is_ankan_window && pending_actor != Some(abs);
        let pending_kita_add = u8::from(matches!(
            pending_decl,
            Some(PendingDecl::KitaDeclared { actor }) if actor == abs
        ));
        let rl = if concealed_f37.len() + rmelds.len() * 3 == 13 {
            let inp = ReaderInput {
                rule_profile: ReaderRuleProfile::StandardSanma,
                concealed: concealed_f37,
                melds: rmelds,
                indicators: dora_faces37.clone(),
                unavailable,
                river: river_f37,
                player_wind: ((abs + SEAT_COUNT_3P - usize::from(st.dealer)) % SEAT_COUNT_3P) as u8,
                round_wind: st.round_wind.min(2),
                riichi: st.riichi_state[abs] >= 1,
                double_riichi: double_riichi_abs[abs],
                ron_blocked: Some(is_furiten),
                active_ron_face: opp_active_ron_face37,
                kita_count: st.kita_counts[abs].saturating_add(pending_kita_add),
                is_kita_ron_window: opp_is_kita_window,
                is_ankan_ron_window: opp_is_ankan_window,
                viewer_ron_face37_mask,
            };
            generate_sanma(&inp).map_err(|e| CacheError(e.to_owned()))?
        } else {
            empty_invalid_sanma_labels()
        };
        labels_vec.push(rl);
    }

    let reader_labels: [ReaderLabelsSanma; OPP_COUNT_3P] = labels_vec
        .try_into()
        .map_err(|_| CacheError("reader_labels array conversion failed".into()))?;

    // Compute exact per-candidate legal ron_target [K][2] for the live decision state:
    // keep static `base_win_target` untouched while granting Houtei Raoyui on the final discard.
    let is_houtei = obs.live_wall_remaining == 0
        && matches!(phase, DecisionPhase::AfterDraw | DecisionPhase::AfterCall);
    let mut ron_target = Vec::with_capacity(candidates.len());
    for c in &candidates {
        let f29 = c.face.index();
        let t27 = c.face.tile_type().index();
        let r0 = reader_labels[0].base_win_target[f29 * 2]
            || (is_houtei && !opp_is_furiten[0] && reader_labels[0].waits[t27]);
        let r1 = reader_labels[1].base_win_target[f29 * 2]
            || (is_houtei && !opp_is_furiten[1] && reader_labels[1].waits[t27]);
        ron_target.push([r0, r1]);
    }
    let ron_eligible = !candidates.is_empty()
        && reader_labels
            .iter()
            .all(|rl| rl.base_win_valid.iter().any(|&v| v));

    Ok(SanmaTrainingRow {
        decision_id,
        group,
        split,
        inverse_probability,
        cheap_eligible: true,
        ron_eligible,
        observation: obs,
        features,
        features_v62,
        count_target,
        ron_target,
        reader_labels,
        prior_tallies: opp_prior_tallies,
    })
}

fn empty_invalid_sanma_labels() -> ReaderLabelsSanma {
    let n_wm = 29 * 2;
    ReaderLabelsSanma {
        shanten: 8,
        shanten_valid: false,
        waits: vec![false; SANMA27_COUNT],
        base_win_target: vec![false; n_wm],
        base_win_valid: vec![false; n_wm],
        yaku_target: vec![false; n_wm * 35],
        yaku_valid: vec![false; n_wm * 35],
        shape_target: vec![false; 29 * 7],
        shape_valid: vec![false; 29 * 7],
        han_target: vec![0.0; n_wm],
        han_valid: vec![false; n_wm],
        yakuman_target: vec![0; n_wm],
        yakuman_valid: vec![false; n_wm],
        fu_target: vec![0; n_wm],
        fu_valid: vec![false; n_wm],
    }
}

#[derive(Clone, Debug)]
enum AbsPublicEvent {
    Draw {
        actor: usize,
    },
    Discard {
        actor: usize,
        face: TileFace29,
        origin: DiscardOrigin,
        declares_riichi: bool,
    },
    Meld {
        actor: usize,
        mp: MeldPack32,
    },
    Kita {
        actor: usize,
    },
    RiichiDeclared {
        actor: usize,
    },
    RiichiEstablished {
        actor: usize,
    },
    Dora {
        face: TileFace29,
    },
}

impl AbsPublicEvent {
    fn to_relative(&self, viewer: usize) -> Result<PublicEventSanma> {
        Ok(match *self {
            Self::Draw { actor } => PublicEventSanma::Draw {
                actor: rel_seat(actor, viewer),
            },
            Self::Discard {
                actor,
                face,
                origin,
                declares_riichi,
            } => PublicEventSanma::Discard {
                actor: rel_seat(actor, viewer),
                face,
                origin,
                declares_riichi,
            },
            Self::Meld { actor, mp } => PublicEventSanma::Meld {
                actor: rel_seat(actor, viewer),
                meld: meld_pack_to_public(mp, actor, viewer)?,
            },
            Self::Kita { actor } => PublicEventSanma::Kita {
                actor: rel_seat(actor, viewer),
            },
            Self::RiichiDeclared { actor } => PublicEventSanma::RiichiDeclared {
                actor: rel_seat(actor, viewer),
            },
            Self::RiichiEstablished { actor } => PublicEventSanma::RiichiEstablished {
                actor: rel_seat(actor, viewer),
            },
            Self::Dora { face } => PublicEventSanma::Dora { face },
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum PendingDecl {
    KitaDeclared {
        actor: usize,
    },
    KanDeclared {
        actor: usize,
        mp: MeldPack32,
        added_tid: u8,
    },
}

impl PendingDecl {
    fn to_relative_event(self, viewer: usize) -> Result<PublicEventSanma> {
        match self {
            Self::KitaDeclared { actor } => Ok(PublicEventSanma::KitaDeclared {
                actor: rel_seat(actor, viewer),
            }),
            Self::KanDeclared { actor, mp, .. } => Ok(PublicEventSanma::KanDeclared {
                actor: rel_seat(actor, viewer),
                meld: meld_pack_to_public(mp, actor, viewer)?,
            }),
        }
    }
}

pub fn is_target_sanma_rule(doc: &BkrDocument) -> bool {
    doc.game_mode == 5
        && doc.num_players() == 3
        && !doc.kyokus.is_empty()
        && doc.rule.aka_man == 0
        && doc.rule.aka_pin == 1
        && doc.rule.aka_sou == 1
        && doc.rule.kuitan_allowed
        && !doc.rule.kiriage_mangan
        && doc.rule.honba_unit == 100
        && (doc.rule.starting_score == 0 || doc.rule.starting_score == 35_000)
        && (doc.rule.min_win_score == 0 || doc.rule.min_win_score == 40_000)
}

/// Enforce strict Tenhou Hanchan Red-Dora Sanma completeness & rules before DTB5 export.
pub fn validate_target_sanma_bkr(doc: &BkrDocument) -> Result<()> {
    if doc.status != BkrStatus::Completed {
        return Err(CacheError(format!(
            "export_bkr_sanma_rows requires completed BKR document, got {:?}",
            doc.status
        )));
    }
    if doc.num_players() != 3 || doc.game_mode != 5 {
        return Err(CacheError(format!(
            "export_bkr_sanma_rows requires 3P Hanchan (game_mode=5), got {}P game_mode={}",
            doc.num_players(),
            doc.game_mode
        )));
    }
    if doc.kyokus.is_empty() {
        return Err(CacheError(
            "export_bkr_sanma_rows requires at least one kyoku".into(),
        ));
    }
    if !is_target_sanma_rule(doc) {
        return Err(CacheError(
            "DTB5 requires Tenhou Sanma Hanchan rules (aka_man=0, aka_pin=1, aka_sou=1, kuitan, no kiriage, honba=100)".into(),
        ));
    }
    for (k_idx, kyoku) in doc.kyokus.iter().enumerate() {
        if kyoku.settlements.is_empty() {
            return Err(CacheError(format!(
                "export_bkr_sanma_rows rejected unsettled kyoku k{k_idx}"
            )));
        }
    }
    Ok(())
}

fn accumulate_row_stats(stats: &mut SanmaExportStats, rows: &[SanmaTrainingRow]) {
    for row in rows {
        let ipw = f64::from(row.inverse_probability);
        if stats.ipw_sum == 0.0 && stats.ipw_max == 0.0 {
            stats.ipw_min = ipw;
            stats.ipw_max = ipw;
        } else {
            if ipw < stats.ipw_min {
                stats.ipw_min = ipw;
            }
            if ipw > stats.ipw_max {
                stats.ipw_max = ipw;
            }
        }
        stats.ipw_sum += ipw;

        let ron_present = row.ron_eligible && !row.observation.candidates.is_empty();
        if ron_present {
            stats.ron_eligible_rows += 1;
            stats.label_coverage[0] += 1;
            stats.label_counts[0] += (row.observation.candidates.len() * OPP_COUNT_3P) as u64;
            for pair in &row.ron_target {
                stats.ron_positive_labels += u64::from(pair[0]) + u64::from(pair[1]);
            }
        }
        // count: always valid across [2, 27]
        stats.label_coverage[1] += 1;
        stats.label_counts[1] += (OPP_COUNT_3P * SANMA27_COUNT) as u64;

        let mut n_sv = 0u64;
        let mut n_shape = 0u64;
        let mut n_win = 0u64;
        let mut n_fu = 0u64;
        for rl in &row.reader_labels {
            if !rl.shanten_valid {
                continue;
            }
            n_sv += 1;
            for f29 in 0..29 {
                if rl.shape_valid[f29 * 7] {
                    n_shape += 1;
                }
                for m in 0..2 {
                    let idx = f29 * 2 + m;
                    if rl.base_win_target[idx] {
                        n_win += 1;
                        if rl.fu_valid[idx] && rl.fu_target[idx] < 7 {
                            n_fu += 1;
                        }
                    }
                }
            }
        }
        if n_sv > 0 {
            stats.label_coverage[2] += 1; // wait
            stats.label_coverage[3] += 1; // tenpai
            stats.label_coverage[4] += 1; // shanten
            stats.label_coverage[5] += 1; // base_win
            stats.label_counts[2] += n_sv * (SANMA27_COUNT as u64);
            stats.label_counts[3] += n_sv;
            stats.label_counts[4] += n_sv;
            stats.label_counts[5] += n_sv * 58;
        }
        if n_win > 0 {
            stats.label_coverage[6] += 1; // yaku
            stats.label_coverage[8] += 1; // han
            stats.label_counts[6] += n_win * 35;
            stats.label_counts[8] += n_win;
        }
        if n_shape > 0 {
            stats.label_coverage[7] += 1; // shape
            stats.label_counts[7] += n_shape * 7;
        }
        if n_fu > 0 {
            stats.label_coverage[9] += 1; // fu
            stats.label_counts[9] += n_fu;
        }
    }
}

/// Export all validated decision rows from a single 3P `BkrDocument` (zero JSON / zero MJAI!).
pub fn export_bkr_sanma_rows(
    game_id: &str,
    doc: &BkrDocument,
    opts: SanmaExportOptions,
    stats: &mut SanmaExportStats,
) -> Result<Vec<SanmaTrainingRow>> {
    export_bkr_sanma_rows_inner(game_id, doc, opts, stats, true)
}

fn export_bkr_sanma_rows_inner(
    game_id: &str,
    doc: &BkrDocument,
    opts: SanmaExportOptions,
    stats: &mut SanmaExportStats,
    full_features: bool,
) -> Result<Vec<SanmaTrainingRow>> {
    validate_target_sanma_bkr(doc)?;
    stats.games_processed += 1;
    let mut tracker = StyleTallyTrackerSanma::with_v3_mode(opts.is_v62());
    let mut all_rows = Vec::new();

    for (k_idx, kyoku) in doc.kyokus.iter().enumerate() {
        let mut kyoku_tracker = tracker.clone();
        let mut kyoku_stats = SanmaExportStats::default();
        let res = export_one_sanma_kyoku(
            game_id,
            k_idx,
            kyoku,
            doc,
            &mut kyoku_tracker,
            opts,
            &mut kyoku_stats,
            full_features,
        );
        stats.call_response_rows_rejected += kyoku_stats.call_response_rows_rejected;
        stats.audit_ron_not_eligible += kyoku_stats.audit_ron_not_eligible;
        match res {
            Ok(mut rows) => {
                tracker = kyoku_tracker;
                stats.kyokus_processed += 1;
                stats.rows_emitted += rows.len() as u64;
                stats.discard_rows += kyoku_stats.discard_rows;
                stats.call_response_rows += kyoku_stats.call_response_rows;
                stats.kita_events += kyoku_stats.kita_events;
                stats.kita_declared_rows += kyoku_stats.kita_declared_rows;
                stats.kakan_declared_rows += kyoku_stats.kakan_declared_rows;
                stats.discard_call_rows += kyoku_stats.discard_call_rows;
                accumulate_row_stats(stats, &rows);
                all_rows.append(&mut rows);
            }
            Err(err) => {
                stats.kyokus_rejected += 1;
                stats.kyoku_reject_reasons.push(format!("k{k_idx}: {err}"));
                tracker.invalidate();
            }
        }
    }
    Ok(all_rows)
}

#[inline]
fn following_ron_winners(rest: &[EventWord32], actor: usize) -> [Option<usize>; 2] {
    let mut winners = [None; 2];
    let mut n = 0usize;
    for &next_w in rest {
        match next_w.opcode() {
            EventOpcode::Dora | EventOpcode::CallPassMeta | EventOpcode::TimeExt => continue,
            EventOpcode::Hora => {
                let w = next_w.actor() as usize;
                if w != actor && w < SEAT_COUNT_3P && n < 2 {
                    winners[n] = Some(w);
                    n += 1;
                }
            }
            _ => break,
        }
    }
    winners
}

#[expect(
    clippy::too_many_arguments,
    reason = "kyoku export passes replay references and feature mode directly"
)]
fn export_one_sanma_kyoku(
    game_id: &str,
    k_idx: usize,
    kyoku: &BkrKyoku,
    doc: &BkrDocument,
    tracker: &mut StyleTallyTrackerSanma,
    opts: SanmaExportOptions,
    stats: &mut SanmaExportStats,
    full_features: bool,
) -> Result<Vec<SanmaTrainingRow>> {
    let kf = kyoku.build_keyframe(3, &doc.rule).map_err(CacheError)?;
    let mut st = BkrTableState::from_keyframe(3, doc.rule, k_idx as u16, &kf);
    tracker.on_kyoku_start(&kyoku.start_scores);

    // P0 optimization: pre-compute exact `per_kyoku` discard selection before invoking the teacher
    // so unsampled discards skip `build_decision_row` while preserving bit-exact DTB5 output.
    let v62 = opts.is_v62();
    let total_dahai = kyoku
        .events
        .iter()
        .filter(|w| w.opcode() == EventOpcode::Dahai)
        .count();
    let (keep_discard, discard_ipws): (Vec<bool>, Vec<f32>) = if let Some(limit) = opts.per_kyoku
        && total_dahai > limit
    {
        if limit == 0 {
            (vec![false; total_dahai], vec![1.0; total_dahai])
        } else if opts.importance_sample {
            // Causal pre-discard public weight scan (zero future leakage, O(E) scan):
            let mut lw = st.live_wall_remaining;
            let mut r_active = [false; SEAT_COUNT_3P];
            let mut k_cnt = [0u8; SEAT_COUNT_3P];
            let mut open_m = [false; SEAT_COUNT_3P];
            let mut d_cnt = [0u8; SEAT_COUNT_3P];
            let mut weights = Vec::with_capacity(total_dahai);
            for &w in &kyoku.events {
                let a = w.actor() as usize;
                match w.opcode() {
                    EventOpcode::Tsumo | EventOpcode::RinshanTsumo => {
                        lw = lw.saturating_sub(1);
                    }
                    EventOpcode::Dahai if a < SEAT_COUNT_3P => {
                        let any_opp_r = (0..SEAT_COUNT_3P).any(|o| o != a && r_active[o]);
                        let any_opp_k2 = (0..SEAT_COUNT_3P).any(|o| o != a && k_cnt[o] >= 2);
                        let any_opp_open = (0..SEAT_COUNT_3P).any(|o| o != a && open_m[o]);
                        let wt = if any_opp_r || any_opp_k2 || lw <= 12 {
                            4.0
                        } else if d_cnt[a] >= 6 || any_opp_open {
                            2.0
                        } else {
                            1.0
                        };
                        weights.push(wt);
                        d_cnt[a] = d_cnt[a].saturating_add(1);
                    }
                    EventOpcode::RiichiAccepted if a < SEAT_COUNT_3P => {
                        r_active[a] = true;
                    }
                    EventOpcode::Kita if a < SEAT_COUNT_3P => {
                        k_cnt[a] = k_cnt[a].saturating_add(1);
                    }
                    EventOpcode::Pon | EventOpcode::Daiminkan if a < SEAT_COUNT_3P => {
                        open_m[a] = true;
                    }
                    _ => {}
                }
            }
            let seed_key = opts.seed
                ^ hash_game_id(game_id)
                ^ (k_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ 0x5A11_9955;
            sample_systematic_pps(&weights, limit, seed_key)
        } else {
            let mut indices: Vec<usize> = (0..total_dahai).collect();
            let mut rng = splitmix64(
                opts.seed ^ hash_game_id(game_id) ^ (k_idx as u64).wrapping_mul(0x9E37_79B9),
            );
            for i in 0..limit {
                rng = splitmix64(rng);
                let j = i + (rng as usize) % (total_dahai - i);
                indices.swap(i, j);
            }
            let mut mask = vec![false; total_dahai];
            for &idx in &indices[..limit] {
                mask[idx] = true;
            }
            (
                mask,
                vec![(total_dahai as f32) / (limit as f32); total_dahai],
            )
        }
    } else {
        (vec![true; total_dahai], vec![1.0; total_dahai])
    };

    let mut abs_events: Vec<AbsPublicEvent> = Vec::with_capacity(kyoku.events.len() + 8);
    // Record initial dora indicator(s) from INIT keyframe so DTB5 event replay observes them.
    for i in 0..(st.dora_count as usize) {
        abs_events.push(AbsPublicEvent::Dora {
            face: TileFace29::from_tid(st.dora_indicators[i])?,
        });
    }
    let mut claimed_rivers: [Vec<bool>; SEAT_COUNT_3P] = Default::default();
    let mut double_riichi_abs = [false; SEAT_COUNT_3P];
    let mut discard_counts_abs = [0u8; SEAT_COUNT_3P];
    let mut after_call_seat: Option<usize> = None;

    let mut discard_rows: Vec<SanmaTrainingRow> =
        Vec::with_capacity(opts.per_kyoku.unwrap_or(total_dahai).min(total_dahai));
    let mut call_rows: Vec<(SanmaTrainingRow, bool)> = Vec::new();
    let mut priority_discard_call_rows: Vec<SanmaTrainingRow> = Vec::new();
    let mut normal_discard_call_rows: Vec<SanmaTrainingRow> = Vec::new();
    let group = game_id.to_owned();
    let mut dahai_idx = 0usize;

    for (ev_idx, &word) in kyoku.events.iter().enumerate() {
        let actor = word.actor() as usize;
        let tid = word.tid();
        match word.opcode() {
            EventOpcode::Dahai => {
                // Capture viewer's pre-discard decision snapshot!
                let phase = if after_call_seat == Some(actor) {
                    DecisionPhase::AfterCall
                } else {
                    DecisionPhase::AfterDraw
                };
                after_call_seat = None;
                let kept = keep_discard[dahai_idx];
                let discard_ipw = discard_ipws[dahai_idx];
                dahai_idx += 1;
                let ron_winners = following_ron_winners(&kyoku.events[ev_idx + 1..], actor);
                let has_ron = ron_winners[0].is_some();

                if kept || has_ron {
                    let dec_id = format!("{game_id}:k{k_idx}:e{ev_idx}:s{actor}");
                    let row = build_decision_row_with_mode(
                        dec_id,
                        group.clone(),
                        opts.split,
                        actor,
                        phase,
                        &st,
                        &abs_events,
                        &claimed_rivers,
                        &double_riichi_abs,
                        None,
                        tracker,
                        opts.window,
                        discard_ipw,
                        full_features,
                        v62,
                    )?;

                    if has_ron {
                        let disc_f29 = TileFace29::from_tid(tid)?;
                        for winner_abs in ron_winners.into_iter().flatten() {
                            let winner_oi =
                                (winner_abs + SEAT_COUNT_3P - actor) % SEAT_COUNT_3P - 1;
                            let cand_pos = row
                                .observation
                                .candidates
                                .iter()
                                .position(|c| {
                                    c.face == disc_f29 && c.declares_riichi == word.dahai_riichi()
                                })
                                .or_else(|| {
                                    row.observation
                                        .candidates
                                        .iter()
                                        .position(|c| c.face == disc_f29)
                                });
                            let ron_ok = cand_pos
                                .and_then(|ci| row.ron_target.get(ci))
                                .map(|r| r[winner_oi])
                                .unwrap_or_else(|| {
                                    row.reader_labels[winner_oi].base_win_target
                                        [disc_f29.index() * 2]
                                });
                            if !ron_ok {
                                stats.audit_ron_not_eligible += 1;
                            }
                        }
                        if stats.audit_ron_not_eligible > 0 {
                            return Err(CacheError(format!(
                                "Sanma ron audit failed at {game_id}:k{k_idx}:e{ev_idx}"
                            )));
                        }
                    }

                    if kept {
                        discard_rows.push(row);
                    }
                }

                // Step state forward with this discard
                if word.dahai_riichi() {
                    if !st.any_call_or_kita && discard_counts_abs[actor] == 0 {
                        double_riichi_abs[actor] = true;
                    }
                    abs_events.push(AbsPublicEvent::RiichiDeclared { actor });
                }
                let f29 = TileFace29::from_tid(tid)?;
                abs_events.push(AbsPublicEvent::Discard {
                    actor,
                    face: f29,
                    origin: if word.dahai_tsumogiri() {
                        DiscardOrigin::Draw
                    } else {
                        DiscardOrigin::Hand
                    },
                    declares_riichi: word.dahai_riichi(),
                });
                claimed_rivers[actor].push(false);
                discard_counts_abs[actor] = discard_counts_abs[actor].saturating_add(1);
                st.step_word(word, &kyoku.settlements).map_err(CacheError)?;
                tracker.observe_word(word, &kyoku.settlements, &st);

                // Emit ordinary opponent-discard CallResponse windows (Pon / Daiminkan / Ron)
                // right after `actor` discards (`phase=CallResponse`, `g[23]=1, g[38]=0, g[39]=0`).
                if opts.discard_call_response_per_kyoku > 0 {
                    let t34 = usize::from(tid >> 2);
                    let lut = arena_lut::lut::luts();
                    for oi in 0..OPP_COUNT_3P {
                        let viewer = (actor + oi + 1) % SEAT_COUNT_3P;
                        let can_pon_or_kan = st.riichi_state[viewer] == 0
                            && st.live_wall_remaining > 0
                            && t34 < 34
                            && st.counts34[viewer][t34] >= 2;
                        let is_recorded_ron = ron_winners.iter().flatten().any(|&w| w == viewer);
                        let can_ron_window = is_recorded_ron
                            || ((st.riichi_state[viewer] >= 1 || st.live_wall_remaining == 0)
                                && t34 < 34
                                && st.concealed_tids[viewer].len()
                                    + (st.meld_counts[viewer] as usize) * 3
                                    == 13
                                && {
                                    let wait_mask = lut.wait_mask_34_3p(
                                        &st.counts34[viewer],
                                        &st.hands_base5[viewer],
                                        st.meld_counts[viewer] as usize,
                                        &st.owned34[viewer],
                                    );
                                    let furiten_mask = st.own_river_mask64[viewer]
                                        | st.riichi_pass_mask64[viewer]
                                        | st.temp_pass_mask64[viewer];
                                    ((wait_mask >> t34) & 1) != 0 && (wait_mask & furiten_mask) == 0
                                });
                        if can_pon_or_kan || can_ron_window {
                            let dec_id = format!("{game_id}:k{k_idx}:e{ev_idx}:call:s{viewer}");
                            match build_decision_row_with_mode(
                                dec_id,
                                group.clone(),
                                opts.split,
                                viewer,
                                DecisionPhase::CallResponse,
                                &st,
                                &abs_events,
                                &claimed_rivers,
                                &double_riichi_abs,
                                None,
                                tracker,
                                opts.window,
                                1.0,
                                full_features,
                                v62,
                            ) {
                                Ok(crow) => {
                                    if word.dahai_riichi() || is_recorded_ron {
                                        priority_discard_call_rows.push(crow);
                                    } else {
                                        normal_discard_call_rows.push(crow);
                                    }
                                }
                                Err(_) => stats.call_response_rows_rejected += 1,
                            }
                        }
                    }
                }
            }
            EventOpcode::Kita => {
                stats.kita_events += 1;
                let ron_winners = following_ron_winners(&kyoku.events[ev_idx + 1..], actor);
                let mut built_for_viewer: [Option<SanmaTrainingRow>; SEAT_COUNT_3P] =
                    [None, None, None];
                if opts.call_response_per_kyoku > 0 {
                    for oi in 0..OPP_COUNT_3P {
                        let viewer = (actor + oi + 1) % SEAT_COUNT_3P;
                        let dec_id = format!("{game_id}:k{k_idx}:e{ev_idx}:kita:s{viewer}");
                        match build_decision_row_with_mode(
                            dec_id,
                            group.clone(),
                            opts.split,
                            viewer,
                            DecisionPhase::CallResponse,
                            &st,
                            &abs_events,
                            &claimed_rivers,
                            &double_riichi_abs,
                            Some(PendingDecl::KitaDeclared { actor }),
                            tracker,
                            opts.window,
                            1.0,
                            full_features,
                            v62,
                        ) {
                            Ok(crow) => built_for_viewer[viewer] = Some(crow),
                            Err(_) => stats.call_response_rows_rejected += 1,
                        }
                    }
                }
                // Audit robbed Kita: Tenhou gives NO Chankan yaku on Kita, so static base_win_target[North, Ron] must hold.
                for winner_abs in ron_winners.into_iter().flatten() {
                    let other_viewer = SEAT_COUNT_3P - actor - winner_abs;
                    let winner_oi = (winner_abs + SEAT_COUNT_3P - other_viewer) % SEAT_COUNT_3P - 1;
                    let check_row = if let Some(ref r) = built_for_viewer[other_viewer] {
                        Some(r)
                    } else {
                        None
                    };
                    let owned_audit = if check_row.is_none() {
                        Some(build_decision_row_with_mode(
                            format!("{game_id}:k{k_idx}:e{ev_idx}:kita-audit:s{other_viewer}"),
                            group.clone(),
                            opts.split,
                            other_viewer,
                            DecisionPhase::CallResponse,
                            &st,
                            &abs_events,
                            &claimed_rivers,
                            &double_riichi_abs,
                            Some(PendingDecl::KitaDeclared { actor }),
                            tracker,
                            opts.window,
                            1.0,
                            full_features,
                            v62,
                        )?)
                    } else {
                        None
                    };
                    let audit_row = check_row.or(owned_audit.as_ref()).ok_or_else(|| {
                        CacheError("missing audit row for robbed-Kita ron".into())
                    })?;
                    let ron_ok = audit_row.reader_labels[winner_oi].base_win_target
                        [TileFace29::NORTH.index() * 2];
                    if !ron_ok {
                        stats.audit_ron_not_eligible += 1;
                    }
                }
                if stats.audit_ron_not_eligible > 0 {
                    return Err(CacheError(format!(
                        "Sanma robbed-Kita ron audit failed at {game_id}:k{k_idx}:e{ev_idx}"
                    )));
                }
                for oi in 0..OPP_COUNT_3P {
                    let viewer = (actor + oi + 1) % SEAT_COUNT_3P;
                    if let Some(crow) = built_for_viewer[viewer].take() {
                        call_rows.push((crow, true));
                    }
                }
                abs_events.push(AbsPublicEvent::Kita { actor });
                st.step_word(word, &kyoku.settlements).map_err(CacheError)?;
                tracker.observe_word(word, &kyoku.settlements, &st);
            }
            EventOpcode::Tsumo | EventOpcode::RinshanTsumo => {
                abs_events.push(AbsPublicEvent::Draw { actor });
                st.step_word(word, &kyoku.settlements).map_err(CacheError)?;
                tracker.observe_word(word, &kyoku.settlements, &st);
            }
            EventOpcode::Pon | EventOpcode::Daiminkan | EventOpcode::Ankan | EventOpcode::Kakan => {
                let kind = match word.opcode() {
                    EventOpcode::Pon => MeldKindCompact::Pon,
                    EventOpcode::Daiminkan => MeldKindCompact::Daiminkan,
                    EventOpcode::Ankan => MeldKindCompact::Ankan,
                    _ => MeldKindCompact::Kakan,
                };
                let mp =
                    MeldPack32::from_payload18(kind, word.payload18(), &doc.rule, st.event_idx);
                if matches!(kind, MeldKindCompact::Pon | MeldKindCompact::Daiminkan)
                    && let Some((src_abs, _)) = st.last_discard
                    && let Some(last_flag) = claimed_rivers[usize::from(src_abs)].last_mut()
                {
                    *last_flag = true;
                }
                if kind == MeldKindCompact::Kakan {
                    let added_tid = mp.unpack_tids().2.unwrap_or(tid);
                    let ron_winners = following_ron_winners(&kyoku.events[ev_idx + 1..], actor);
                    let mut built_for_viewer: [Option<SanmaTrainingRow>; SEAT_COUNT_3P] =
                        [None, None, None];
                    if opts.call_response_per_kyoku > 0 {
                        for oi in 0..OPP_COUNT_3P {
                            let viewer = (actor + oi + 1) % SEAT_COUNT_3P;
                            let dec_id = format!("{game_id}:k{k_idx}:e{ev_idx}:kakan:s{viewer}");
                            match build_decision_row_with_mode(
                                dec_id,
                                group.clone(),
                                opts.split,
                                viewer,
                                DecisionPhase::CallResponse,
                                &st,
                                &abs_events,
                                &claimed_rivers,
                                &double_riichi_abs,
                                Some(PendingDecl::KanDeclared {
                                    actor,
                                    mp,
                                    added_tid,
                                }),
                                tracker,
                                opts.window,
                                1.0,
                                full_features,
                                v62,
                            ) {
                                Ok(crow) => built_for_viewer[viewer] = Some(crow),
                                Err(_) => stats.call_response_rows_rejected += 1,
                            }
                        }
                    }
                    // Audit Chankan on Kakan: Chankan grants situational +1 han, so either static base_win_target[added, Ron]
                    // OR structural wait without furiten (encoded via opp_ctx / waits) must hold.
                    if ron_winners[0].is_some() {
                        let added_f29 = TileFace29::from_tid(added_tid)?;
                        let added_t27 = added_f29.tile_type().index();
                        for winner_abs in ron_winners.into_iter().flatten() {
                            let other_viewer = SEAT_COUNT_3P - actor - winner_abs;
                            let winner_oi =
                                (winner_abs + SEAT_COUNT_3P - other_viewer) % SEAT_COUNT_3P - 1;
                            let owned_audit = if built_for_viewer[other_viewer].is_none() {
                                Some(build_decision_row_with_mode(
                                    format!(
                                        "{game_id}:k{k_idx}:e{ev_idx}:kakan-audit:s{other_viewer}"
                                    ),
                                    group.clone(),
                                    opts.split,
                                    other_viewer,
                                    DecisionPhase::CallResponse,
                                    &st,
                                    &abs_events,
                                    &claimed_rivers,
                                    &double_riichi_abs,
                                    Some(PendingDecl::KanDeclared {
                                        actor,
                                        mp,
                                        added_tid,
                                    }),
                                    tracker,
                                    opts.window,
                                    1.0,
                                    full_features,
                                    v62,
                                )?)
                            } else {
                                None
                            };
                            let audit_row = built_for_viewer[other_viewer]
                                .as_ref()
                                .or(owned_audit.as_ref())
                                .ok_or_else(|| {
                                    CacheError("missing audit row for robbed-Kan ron".into())
                                })?;
                            let rl = &audit_row.reader_labels[winner_oi];
                            let furiten_mask = st.own_river_mask64[winner_abs]
                                | st.riichi_pass_mask64[winner_abs]
                                | st.temp_pass_mask64[winner_abs];
                            let wait_mask = arena_lut::lut::luts().wait_mask_34_3p(
                                &st.counts34[winner_abs],
                                &st.hands_base5[winner_abs],
                                st.meld_counts[winner_abs] as usize,
                                &st.owned34[winner_abs],
                            );
                            let is_furiten = (wait_mask & furiten_mask) != 0;
                            let ron_ok = rl.base_win_target[added_f29.index() * 2]
                                || (rl.waits[added_t27] && !is_furiten);
                            if !ron_ok {
                                stats.audit_ron_not_eligible += 1;
                            }
                        }
                        if stats.audit_ron_not_eligible > 0 {
                            return Err(CacheError(format!(
                                "Sanma Chankan ron audit failed at {game_id}:k{k_idx}:e{ev_idx}"
                            )));
                        }
                    }
                    for oi in 0..OPP_COUNT_3P {
                        let viewer = (actor + oi + 1) % SEAT_COUNT_3P;
                        if let Some(crow) = built_for_viewer[viewer].take() {
                            call_rows.push((crow, false));
                        }
                    }
                } else if kind == MeldKindCompact::Ankan {
                    // Audit Kokushi Chankan on Ankan when a recorded Hora immediately follows Ankan.
                    let ron_winners = following_ron_winners(&kyoku.events[ev_idx + 1..], actor);
                    if ron_winners[0].is_some() {
                        let ankan_tid = mp.unpack_tids().0.first().copied().unwrap_or(tid);
                        let ankan_f29 = TileFace29::from_tid(ankan_tid)?;
                        let ankan_t27 = ankan_f29.tile_type().index();
                        let ankan_t34 = ankan_f29.tile_type().to_tile34() as usize;
                        for winner_abs in ron_winners.into_iter().flatten() {
                            let furiten_mask = st.own_river_mask64[winner_abs]
                                | st.riichi_pass_mask64[winner_abs]
                                | st.temp_pass_mask64[winner_abs];
                            let wait_mask = arena_lut::lut::luts().wait_mask_34_3p(
                                &st.counts34[winner_abs],
                                &st.hands_base5[winner_abs],
                                st.meld_counts[winner_abs] as usize,
                                &st.owned34[winner_abs],
                            );
                            let is_furiten = (wait_mask & furiten_mask) != 0;
                            let waits_on_tile = ((wait_mask >> ankan_t34) & 1) != 0;
                            let is_yaochu = ankan_t27 >= 18 || matches!(ankan_t27 % 9, 0 | 8);
                            let c = &st.counts34[winner_abs];
                            let non_yc_cnt: u8 = (0..34)
                                .filter(|&t| !matches!(t, 0 | 8 | 9 | 17 | 18 | 26 | 27..=33))
                                .map(|t| c[t])
                                .sum();
                            let yc_distinct =
                                [0usize, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
                                    .iter()
                                    .filter(|&&t| c[t] > 0)
                                    .count();
                            let is_kokushi_hand = non_yc_cnt == 0
                                && (yc_distinct == 13 || (yc_distinct == 12 && c[ankan_t34] == 0));
                            let is_kokushi_cand = st.meld_counts[winner_abs] == 0
                                && is_yaochu
                                && is_kokushi_hand
                                && waits_on_tile
                                && !is_furiten;
                            if !is_kokushi_cand {
                                stats.audit_ron_not_eligible += 1;
                            }
                        }
                        if stats.audit_ron_not_eligible > 0 {
                            return Err(CacheError(format!(
                                "Sanma Kokushi-Ankan ron audit failed at {game_id}:k{k_idx}:e{ev_idx}"
                            )));
                        }
                    }
                }
                abs_events.push(AbsPublicEvent::Meld { actor, mp });
                if kind == MeldKindCompact::Pon {
                    after_call_seat = Some(actor);
                }
                st.step_word(word, &kyoku.settlements).map_err(CacheError)?;
                tracker.observe_word(word, &kyoku.settlements, &st);
            }
            EventOpcode::RiichiAccepted => {
                abs_events.push(AbsPublicEvent::RiichiEstablished { actor });
                st.step_word(word, &kyoku.settlements).map_err(CacheError)?;
                tracker.observe_word(word, &kyoku.settlements, &st);
            }
            EventOpcode::Dora => {
                abs_events.push(AbsPublicEvent::Dora {
                    face: TileFace29::from_tid(tid)?,
                });
                st.step_word(word, &kyoku.settlements).map_err(CacheError)?;
                tracker.observe_word(word, &kyoku.settlements, &st);
            }
            EventOpcode::Hora | EventOpcode::Ryukyoku => {
                st.step_word(word, &kyoku.settlements).map_err(CacheError)?;
                tracker.observe_word(word, &kyoku.settlements, &st);
            }
            EventOpcode::Chi => {
                return Err(CacheError("illegal Chi opcode in 3P Sanma BKR".into()));
            }
            EventOpcode::KyokuStart | EventOpcode::CallPassMeta | EventOpcode::TimeExt => {
                st.step_word(word, &kyoku.settlements).map_err(CacheError)?;
            }
        }
    }
    tracker.on_kyoku_end(&st.scores);

    stats.discard_rows += discard_rows.len() as u64;
    let mut out = discard_rows;

    if opts.call_response_per_kyoku > 0 && !call_rows.is_empty() {
        let total_calls = call_rows.len();
        let keep = opts.call_response_per_kyoku.min(total_calls);
        let call_ipw = (total_calls as f32) / (keep as f32);
        stats.call_response_rows += keep as u64;
        if total_calls > keep {
            let mut indices: Vec<usize> = (0..total_calls).collect();
            let mut rng = splitmix64(
                opts.seed
                    ^ hash_game_id(game_id)
                    ^ (k_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
                    ^ 0xC411_2E59,
            );
            for i in 0..keep {
                rng = splitmix64(rng);
                let j = i + (rng as usize) % (total_calls - i);
                indices.swap(i, j);
            }
            indices.truncate(keep);
            indices.sort_unstable();
            let mut keep_pos = 0usize;
            for (idx, (mut crow, is_kita)) in call_rows.into_iter().enumerate() {
                if keep_pos < indices.len() && indices[keep_pos] == idx {
                    crow.inverse_probability = call_ipw;
                    if is_kita {
                        stats.kita_declared_rows += 1;
                    } else {
                        stats.kakan_declared_rows += 1;
                    }
                    out.push(crow);
                    keep_pos += 1;
                }
            }
        } else {
            for (mut crow, is_kita) in call_rows {
                crow.inverse_probability = 1.0;
                if is_kita {
                    stats.kita_declared_rows += 1;
                } else {
                    stats.kakan_declared_rows += 1;
                }
                out.push(crow);
            }
        }
    }

    if opts.discard_call_response_per_kyoku > 0 {
        let mut push_stratum = |rows: Vec<SanmaTrainingRow>, budget: usize, salt: u64| -> usize {
            let total = rows.len();
            let keep = budget.min(total);
            if keep == 0 {
                return 0;
            }
            let ipw = (total as f32) / (keep as f32);
            stats.discard_call_rows += keep as u64;
            stats.call_response_rows += keep as u64;
            if total > keep {
                let mut indices: Vec<usize> = (0..total).collect();
                let mut rng = splitmix64(
                    opts.seed
                        ^ hash_game_id(game_id)
                        ^ (k_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
                        ^ salt,
                );
                for i in 0..keep {
                    rng = splitmix64(rng);
                    let j = i + (rng as usize) % (total - i);
                    indices.swap(i, j);
                }
                indices.truncate(keep);
                indices.sort_unstable();
                let mut keep_pos = 0usize;
                for (idx, mut crow) in rows.into_iter().enumerate() {
                    if keep_pos < indices.len() && indices[keep_pos] == idx {
                        crow.inverse_probability = ipw;
                        out.push(crow);
                        keep_pos += 1;
                    }
                }
            } else {
                for mut crow in rows {
                    crow.inverse_probability = 1.0;
                    out.push(crow);
                }
            }
            keep
        };
        let used = push_stratum(
            priority_discard_call_rows,
            opts.discard_call_response_per_kyoku,
            0xD15C_A110_0001,
        );
        let rem = opts.discard_call_response_per_kyoku.saturating_sub(used);
        if rem > 0 {
            push_stratum(normal_discard_call_rows, rem, 0xD15C_A110_0002);
        }
    }
    Ok(out)
}

fn pack_rows_and_optional_counts(
    rows: &[SanmaTrainingRow],
    opts: SanmaExportOptions,
    format_tag: &str,
    include_counts: bool,
) -> Result<(Vec<u8>, Option<SanmaAuditCounts>)> {
    let mut out = Vec::new();
    let csz = opts.chunk_size.max(1);
    for chunk in rows.chunks(csz) {
        write_compact_v5_sanma_packet_versioned(
            &mut out,
            chunk,
            opts.window,
            opts.split,
            format_tag,
            opts.schema_version,
        )?;
    }
    let counts = if include_counts {
        let n = rows.len();
        let mut groups = Vec::with_capacity(n);
        let mut decision_ids = Vec::with_capacity(n);
        let mut completed_hands = Vec::with_capacity(n);
        if opts.is_v62() {
            let mut live29 = Vec::with_capacity(n);
            let mut prior29 = Vec::with_capacity(n);
            for row in rows {
                groups.push(row.group.clone());
                decision_ids.push(row.decision_id.clone());
                completed_hands.push(row.observation.completed_hands.unwrap_or(255));
                let live = match row.observation.opp_tallies {
                    Some([a, b]) => [a.to_i64_array_v3(), b.to_i64_array_v3()],
                    None => [[0i64; TALLY_SANMA_V3_DIM]; OPP_COUNT_3P],
                };
                let prior = match row.prior_tallies {
                    Some([a, b]) => [a.to_i64_array_v3(), b.to_i64_array_v3()],
                    None => [[0i64; TALLY_SANMA_V3_DIM]; OPP_COUNT_3P],
                };
                live29.push(live);
                prior29.push(prior);
            }
            Some(SanmaAuditCounts {
                groups,
                decision_ids,
                completed_hands,
                live26: Vec::new(),
                prior26: Vec::new(),
                live29,
                prior29,
                tally_dim: TALLY_SANMA_V3_DIM,
            })
        } else {
            let mut live26 = Vec::with_capacity(n);
            let mut prior26 = Vec::with_capacity(n);
            for row in rows {
                groups.push(row.group.clone());
                decision_ids.push(row.decision_id.clone());
                completed_hands.push(row.observation.completed_hands.unwrap_or(255));
                let live = match row.observation.opp_tallies {
                    Some([a, b]) => [a.to_i64_array(), b.to_i64_array()],
                    None => [[0i64; TALLY_SANMA_DIM]; OPP_COUNT_3P],
                };
                let prior = match row.prior_tallies {
                    Some([a, b]) => [a.to_i64_array(), b.to_i64_array()],
                    None => [[0i64; TALLY_SANMA_DIM]; OPP_COUNT_3P],
                };
                live26.push(live);
                prior26.push(prior);
            }
            Some(SanmaAuditCounts {
                groups,
                decision_ids,
                completed_hands,
                live26,
                prior26,
                live29: Vec::new(),
                prior29: Vec::new(),
                tally_dim: TALLY_SANMA_DIM,
            })
        }
    } else {
        None
    };
    Ok((out, counts))
}

/// Domain-invariant canonical gameplay hash shared identically by XML and BKR1 ingest.
/// Excludes `hand_slot`, `dt_10ms`, `CallPassMeta`, `TimeExt`, `sidecar`, `metadata`,
/// unseen wall tail, and evaluator-derived settlement fields (`han`/`fu`/`yaku_mask`/`decomp`/`pao_seat`).
pub fn canonical_bkr_gameplay_hash(doc: &BkrDocument) -> Result<String> {
    let np = usize::from(doc.num_players());
    let mut hasher = Sha256::new();
    hasher.update(b"tenhou-sanma-hanchan-aka-kuitan:v2:");
    hasher.update([doc.game_mode, doc.num_players()]);
    hasher.update(arena_rules::bitpack::pack_game_rule(&doc.rule));
    for s in &doc.final_scores[..np] {
        hasher.update(s.to_le_bytes());
    }
    for &r in &doc.final_ranks[..np] {
        hasher.update([r]);
    }
    hasher.update((doc.kyokus.len() as u32).to_le_bytes());
    for kyoku in &doc.kyokus {
        let kf = kyoku
            .build_keyframe(doc.num_players(), &doc.rule)
            .map_err(CacheError)?;
        hasher.update([kyoku.round_wind, kyoku.hand_number, kyoku.dealer]);
        hasher.update(kyoku.honba.to_le_bytes());
        hasher.update(kyoku.riichi_sticks.to_le_bytes());
        for s in &kyoku.start_scores[..np] {
            hasher.update(s.to_le_bytes());
        }
        hasher.update((kyoku.init_dora_tids.len() as u32).to_le_bytes());
        hasher.update(&kyoku.init_dora_tids);
        for seat in 0..np {
            for &word in &kf.init_hands_base5[seat] {
                hasher.update(word.to_le_bytes());
            }
        }
        hasher.update(kf.init_aka_bits.to_le_bytes());
        let mut ev_count = 0u32;
        for &word in &kyoku.events {
            let canonical = match word.opcode() {
                EventOpcode::CallPassMeta | EventOpcode::TimeExt => continue,
                EventOpcode::Dahai => EventWord32::dahai(
                    word.actor(),
                    word.tid(),
                    word.dahai_tsumogiri(),
                    word.dahai_riichi(),
                    0,
                    0,
                    0,
                ),
                EventOpcode::Kita => {
                    EventWord32::kita(word.actor(), word.tid(), (word.payload18() & 1) != 0, 0)
                }
                EventOpcode::Ankan => {
                    let mp = MeldPack32::from_payload18(
                        MeldKindCompact::Ankan,
                        word.payload18(),
                        &doc.rule,
                        0,
                    );
                    EventWord32::meld(word.actor(), word.tid() & !3, mp)
                }
                _ => word,
            };
            ev_count = ev_count.saturating_add(1);
            hasher.update(canonical.raw().to_le_bytes());
        }
        hasher.update(ev_count.to_le_bytes());
        hasher.update((kyoku.settlements.len() as u32).to_le_bytes());
        for settle in &kyoku.settlements {
            match settle {
                KyokuSettlement::Win(w) => {
                    hasher.update([1u8, w.winner, w.target, w.win_tid]);
                    hasher.update(w.ura_tids);
                    for d in &w.deltas[..np] {
                        hasher.update(d.to_le_bytes());
                    }
                }
                KyokuSettlement::Draw(d) => {
                    hasher.update([2u8, d.reason as u8, d.tenpai_mask, d.nagashi_mask]);
                    for delta in &d.deltas[..np] {
                        hasher.update(delta.to_le_bytes());
                    }
                }
            }
        }
    }
    let digest = hasher.finalize();
    let mut gameplay_hash = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut gameplay_hash, "{b:02x}");
    }
    Ok(gameplay_hash)
}

pub fn inspect_sanma_bkr_doc(doc: &BkrDocument) -> Result<SanmaBkrInspection> {
    let status = match doc.status {
        BkrStatus::Completed => "completed",
        BkrStatus::Aborted => "aborted",
        BkrStatus::Recording => "recording",
    }
    .to_owned();
    let all_kyokus_settled =
        !doc.kyokus.is_empty() && doc.kyokus.iter().all(|k| !k.settlements.is_empty());
    let is_target_rules = is_target_sanma_rule(doc);
    let gameplay_hash = canonical_bkr_gameplay_hash(doc)?;

    let mut room_tier: Option<String> = None;
    let mut is_soku: Option<bool> = None;
    let mut game_id: Option<String> = None;
    if let Some(meta) = doc.metadata.as_ref().and_then(|v| v.as_object()) {
        if let Some(gt_val) = meta.get("go_type") {
            let gt_raw = gt_val
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| CacheError("invalid BKR metadata go_type".into()))?;
            let gt = TenhouGoType::decode(gt_raw);
            room_tier = Some(gt.room_tier.as_str().to_owned());
            is_soku = Some(gt.is_soku);
        }
        if let Some(t_val) = meta.get("room_tier")
            && !t_val.is_null()
        {
            let t = t_val
                .as_str()
                .ok_or_else(|| CacheError("invalid BKR metadata room_tier".into()))?;
            room_tier = Some(t.to_owned());
        }
        if let Some(s_val) = meta.get("is_soku")
            && !s_val.is_null()
        {
            let s = s_val
                .as_bool()
                .ok_or_else(|| CacheError("invalid BKR metadata is_soku".into()))?;
            is_soku = Some(s);
        }
        if let Some(gid_val) = meta.get("game_id")
            && !gid_val.is_null()
        {
            let gid = gid_val
                .as_str()
                .ok_or_else(|| CacheError("invalid BKR metadata game_id".into()))?;
            game_id = Some(gid.to_owned());
        }
    }

    Ok(SanmaBkrInspection {
        status,
        is_target_rules,
        all_kyokus_settled,
        gameplay_hash,
        room_tier,
        is_soku,
        started_at_ms: doc.started_at_ms,
        game_id,
        kyoku_count: doc.kyokus.len(),
    })
}

/// Inspect a sealed `BKR1` buffer, validating footer SHA-256, per-kyoku CRC-32, 108-tile
/// conservation, Tenhou Sanma Hanchan Aka+Kuitan rules, and canonical gameplay hash.
pub fn inspect_sanma_bkr_bytes(bkr_bytes: &[u8]) -> Result<SanmaBkrInspection> {
    let doc = BkrDocument::from_bytes(bkr_bytes).map_err(CacheError)?;
    inspect_sanma_bkr_doc(&doc)
}

/// Inspect a Tenhou Sanma Hanchan Red-Dora XML string via `xml_to_bkr_sanma_hanchan_aka`
/// so XML and BKR1 produce bit-identical `gameplay_hash`es and provenance.
pub fn inspect_sanma_xml_str(xml_text: &str) -> Result<SanmaBkrInspection> {
    let doc = xml_to_bkr_sanma_hanchan_aka(xml_text, BkrRecorderConfig::compact_selfplay())
        .map_err(CacheError)?;
    inspect_sanma_bkr_doc(&doc)
}

/// Parallel Rayon batch inspection of mixed XML (`is_bkr=false`) and BKR1 (`is_bkr=true`) payloads.
pub fn inspect_sanma_sources_batch(
    items: &[(bool, Vec<u8>)],
) -> Vec<std::result::Result<SanmaBkrInspection, String>> {
    items
        .par_iter()
        .map(|(is_bkr, payload)| {
            if *is_bkr {
                inspect_sanma_bkr_bytes(payload).map_err(|e| e.0)
            } else {
                let text = std::str::from_utf8(payload)
                    .map_err(|e| format!("invalid utf-8 XML payload: {e}"))?;
                inspect_sanma_xml_str(text).map_err(|e| e.0)
            }
        })
        .collect()
}

/// Parallel Rayon batch export of mixed XML/BKR1 games into DTB5 packets + native stats.
pub fn export_sanma_batch_with_audit(
    items: &[(String, bool, Vec<u8>)],
    opts: SanmaExportOptions,
    format_tag: &str,
) -> Vec<std::result::Result<(Vec<u8>, SanmaExportStats), String>> {
    items
        .par_iter()
        .map(|(gid, is_bkr, payload)| {
            let res = if *is_bkr {
                export_bkr_sanma_dtb5_with_audit(gid, payload, opts, format_tag, false)
            } else {
                let text = std::str::from_utf8(payload)
                    .map_err(|e| format!("invalid utf-8 XML payload: {e}"))?;
                export_xml_sanma_dtb5_with_audit(gid, text, opts, format_tag, false)
            };
            res.map(|(buf, stats, _)| (buf, stats)).map_err(|e| e.0)
        })
        .collect()
}

#[inline]
pub fn scan_sanma_var_coverage_row(h: &[u8], vb: &[u8], cov: &mut [u64; 10]) -> Result<()> {
    if (h[0] & 0x02) != 0 {
        cov[0] += 1; // ron
    }
    // opp_flags[0..2] sit at header bytes 8..10; bit 4 (0x10) is shanten_valid.
    if ((h[8] | h[9]) & 0x10) != 0 {
        cov[2] += 1; // wait
        cov[3] += 1; // tenpai
        cov[4] += 1; // shanten
        cov[5] += 1; // base_win
    }
    if vb.is_empty() {
        return Err(CacheError("empty Sanma var_blob".into()));
    }
    let k = usize::from(vb[0]);
    let mut vp = 1 + k;
    if vp >= vb.len() {
        return Err(CacheError(
            "truncated Sanma var_blob before ron section".into(),
        ));
    }
    let nr = usize::from(vb[vp]);
    vp += 1 + nr;
    if vp + 7 > vb.len() {
        return Err(CacheError(
            "truncated Sanma var_blob before count mask".into(),
        ));
    }
    if (vb[vp + 6] & 0xC0) != 0 {
        return Err(CacheError("invalid Sanma count mask upper bits".into()));
    }
    let mut cmask = [0u8; 8];
    cmask[..7].copy_from_slice(&vb[vp..vp + 7]);
    let n_nz = u64::from_le_bytes(cmask).count_ones() as usize;
    vp += 7 + (n_nz * 2).div_ceil(8);
    if vp >= vb.len() {
        return Err(CacheError(
            "truncated Sanma var_blob before wait section".into(),
        ));
    }
    let nw = usize::from(vb[vp]);
    vp += 1 + nw;
    if vp >= vb.len() {
        return Err(CacheError(
            "truncated Sanma var_blob before shape section".into(),
        ));
    }
    let ns = usize::from(vb[vp]);
    vp += 1;
    if vp + 2 * ns > vb.len() {
        return Err(CacheError(
            "truncated Sanma var_blob inside shape section".into(),
        ));
    }
    if ns > 0 {
        cov[7] += 1; // shape
    }
    vp += 2 * ns;
    if vp >= vb.len() {
        return Err(CacheError(
            "truncated Sanma var_blob before win section".into(),
        ));
    }
    let nwin = usize::from(vb[vp]);
    vp += 1;
    let end = vp + 7 * nwin;
    if end != vb.len() {
        return Err(CacheError(
            "truncated or trailing bytes in Sanma var_blob win section".into(),
        ));
    }
    if nwin > 0 {
        cov[6] += 1; // yaku
        cov[8] += 1; // han
        let mut any_fu = false;
        for wi in 0..nwin {
            if ((vb[vp + wi * 7 + 6] >> 5) & 7) < 7 {
                any_fu = true;
                break;
            }
        }
        if any_fu {
            cov[9] += 1; // fu
        }
    }
    Ok(())
}

/// Fast native scanner matching `_scan_arena_lance_metadata` label coverage counts bit-for-bit.
pub fn scan_sanma_var_coverage(header_bytes: &[u8], var_blobs: &[&[u8]]) -> Result<[u64; 10]> {
    const HDR_BYTES: usize = crate::sanma_schema::HEADER_V5_SANMA_BYTES;
    let n = var_blobs.len();
    if header_bytes.len() != n * HDR_BYTES {
        return Err(CacheError(format!(
            "header_bytes length {} != {} * {HDR_BYTES}",
            header_bytes.len(),
            n
        )));
    }
    let mut cov = [0u64; 10];
    cov[1] = n as u64; // count always valid
    for (i, &vb) in var_blobs.iter().enumerate() {
        let h = &header_bytes[i * HDR_BYTES..(i + 1) * HDR_BYTES];
        scan_sanma_var_coverage_row(h, vb, &mut cov)?;
    }
    Ok(cov)
}

/// Zero-per-row-allocation CSR scanner operating directly on flat DTB5 `(header_bytes, var_offs, var_data)`.
pub fn scan_sanma_var_coverage_csr(
    header_bytes: &[u8],
    var_offs: &[u32],
    var_data: &[u8],
) -> Result<[u64; 10]> {
    const HDR_BYTES: usize = crate::sanma_schema::HEADER_V5_SANMA_BYTES;
    if var_offs.is_empty() {
        if !header_bytes.is_empty() {
            return Err(CacheError(
                "empty var_offs with non-empty header_bytes".into(),
            ));
        }
        return Ok([0u64; 10]);
    }
    let n = var_offs.len() - 1;
    if (var_offs[0] as usize) > var_data.len() {
        return Err(CacheError(format!(
            "invalid CSR var_offs[0]={} for var_data len {}",
            var_offs[0],
            var_data.len()
        )));
    }
    if header_bytes.len() != n * HDR_BYTES {
        return Err(CacheError(format!(
            "header_bytes length {} != {} * {HDR_BYTES}",
            header_bytes.len(),
            n
        )));
    }
    let mut cov = [0u64; 10];
    cov[1] = n as u64;
    for i in 0..n {
        let s = var_offs[i] as usize;
        let e = var_offs[i + 1] as usize;
        if s > e || e > var_data.len() {
            return Err(CacheError(format!(
                "invalid CSR var_offs[{i}]={s}..{e} for var_data len {}",
                var_data.len()
            )));
        }
        let h = &header_bytes[i * HDR_BYTES..(i + 1) * HDR_BYTES];
        scan_sanma_var_coverage_row(h, &var_data[s..e], &mut cov)?;
    }
    Ok(cov)
}

/// Zero-allocation streaming CSR scanner over little-endian `u32` offset bytes (avoids `Vec<u32>` alloc).
pub fn scan_sanma_var_coverage_csr_le(
    header_bytes: &[u8],
    var_offs_le: &[u8],
    var_data: &[u8],
) -> Result<[u64; 10]> {
    const HDR_BYTES: usize = crate::sanma_schema::HEADER_V5_SANMA_BYTES;
    if !var_offs_le.len().is_multiple_of(4) {
        return Err(CacheError(
            "var_offs_le length must be a multiple of 4".into(),
        ));
    }
    let n_offs = var_offs_le.len() / 4;
    if n_offs == 0 {
        if !header_bytes.is_empty() {
            return Err(CacheError(
                "empty var_offs with non-empty header_bytes".into(),
            ));
        }
        return Ok([0u64; 10]);
    }
    let n = n_offs - 1;
    let first = u32::from_le_bytes([
        var_offs_le[0],
        var_offs_le[1],
        var_offs_le[2],
        var_offs_le[3],
    ]) as usize;
    if first > var_data.len() {
        return Err(CacheError(format!(
            "invalid CSR var_offs[0]={first} for var_data len {}",
            var_data.len()
        )));
    }
    if header_bytes.len() != n * HDR_BYTES {
        return Err(CacheError(format!(
            "header_bytes length {} != {} * {HDR_BYTES}",
            header_bytes.len(),
            n
        )));
    }
    let mut cov = [0u64; 10];
    cov[1] = n as u64;
    let mut prev = first;
    for i in 0..n {
        let base = (i + 1) * 4;
        let next = u32::from_le_bytes([
            var_offs_le[base],
            var_offs_le[base + 1],
            var_offs_le[base + 2],
            var_offs_le[base + 3],
        ]) as usize;
        if prev > next || next > var_data.len() {
            return Err(CacheError(format!(
                "invalid CSR var_offs[{i}]={prev}..{next} for var_data len {}",
                var_data.len()
            )));
        }
        let h = &header_bytes[i * HDR_BYTES..(i + 1) * HDR_BYTES];
        scan_sanma_var_coverage_row(h, &var_data[prev..next], &mut cov)?;
        prev = next;
    }
    Ok(cov)
}

/// Pack variable-length `var` and `events` blobs into dense padded matrices and compute
/// exact `raw_ev_counts`, `compact_ev_counts` (non-Draw within optional `window`), and `cand_widths`.
pub fn pack_raw_v5_sanma_blobs_native(
    var_blobs: &[&[u8]],
    ev_blobs: &[&[u8]],
    window: Option<usize>,
) -> Result<RawPackedSanmaV5> {
    if window == Some(0) {
        return Err(CacheError("window must be >= 1".into()));
    }
    let n = var_blobs.len();
    if ev_blobs.len() != n {
        return Err(CacheError("var_blobs and ev_blobs length mismatch".into()));
    }
    let max_var_len = var_blobs.iter().map(|b| b.len()).max().unwrap_or(0).max(1);
    let max_ev_len = ev_blobs.iter().map(|b| b.len()).max().unwrap_or(0).max(1);
    let mut var_lens = Vec::with_capacity(n);
    let mut ev_lens = Vec::with_capacity(n);
    let mut raw_ev_counts = Vec::with_capacity(n);
    let mut compact_ev_counts = Vec::with_capacity(n);
    let mut cand_widths = Vec::with_capacity(n);
    let mut var_mat = vec![0u8; n * max_var_len];
    let mut ev_mat = vec![0u8; n * max_ev_len];
    let mut ev_non_draw = Vec::with_capacity(192);

    for i in 0..n {
        let vb = var_blobs[i];
        let eb = ev_blobs[i];
        let vl = vb.len();
        let el = eb.len();
        var_lens.push(vl as i32);
        ev_lens.push(el as i32);
        if vl > 0 {
            var_mat[i * max_var_len..i * max_var_len + vl].copy_from_slice(vb);
            cand_widths.push(i32::from(vb[0]));
        } else {
            cand_widths.push(0);
        }
        if el > 0 {
            ev_mat[i * max_ev_len..i * max_ev_len + el].copy_from_slice(eb);
        }
        let mut pos = 0usize;
        ev_non_draw.clear();
        while pos < el {
            let b0 = eb[pos];
            if b0 < 0x80 {
                if b0 == 3 {
                    return Err(CacheError(
                        "invalid 3P draw actor opcode 0x03 in Sanma events blob".into(),
                    ));
                }
                ev_non_draw.push(u8::from(b0 >= 3));
                pos += 1;
            } else if b0 < 0xC0 {
                ev_non_draw.push(1);
                pos += 2;
            } else {
                ev_non_draw.push(1);
                if pos + 1 >= el {
                    return Err(CacheError(
                        "truncated meld opcode in Sanma events blob".into(),
                    ));
                }
                let nt = usize::from(eb[pos + 1] & 0x0F);
                pos += 2 + nt;
            }
        }
        if pos != el {
            return Err(CacheError("truncated Sanma events blob".into()));
        }
        let total_ev = ev_non_draw.len();
        let keep_from = window.map_or(0, |w| total_ev.saturating_sub(w));
        let kept_raw = total_ev - keep_from;
        let kept_non_draw: i32 = ev_non_draw[keep_from..].iter().map(|&b| i32::from(b)).sum();
        raw_ev_counts.push(kept_raw as i32);
        compact_ev_counts.push(kept_non_draw);
    }

    Ok(RawPackedSanmaV5 {
        n,
        max_var_len,
        max_ev_len,
        var_lens,
        ev_lens,
        raw_ev_counts,
        compact_ev_counts,
        cand_widths,
        var_mat,
        ev_mat,
    })
}

/// Scan one `(var_blob, ev_blob)` row, returning `(raw_ev_count, compact_ev_count, cand_width)`.
pub fn scan_raw_v5_sanma_row_counts(
    vb: &[u8],
    eb: &[u8],
    window: Option<usize>,
    ev_non_draw: &mut Vec<u8>,
) -> Result<(i32, i32, i32)> {
    let cand_w = if vb.is_empty() { 0 } else { i32::from(vb[0]) };
    let el = eb.len();
    let mut pos = 0usize;
    ev_non_draw.clear();
    while pos < el {
        let b0 = eb[pos];
        if b0 < 0x80 {
            if b0 == 3 {
                return Err(CacheError(
                    "invalid 3P draw actor opcode 0x03 in Sanma events blob".into(),
                ));
            }
            ev_non_draw.push(u8::from(b0 >= 3));
            pos += 1;
        } else if b0 < 0xC0 {
            ev_non_draw.push(1);
            pos += 2;
        } else {
            ev_non_draw.push(1);
            if pos + 1 >= el {
                return Err(CacheError(
                    "truncated meld opcode in Sanma events blob".into(),
                ));
            }
            let nt = usize::from(eb[pos + 1] & 0x0F);
            pos += 2 + nt;
        }
    }
    if pos != el {
        return Err(CacheError("truncated Sanma events blob".into()));
    }
    let total_ev = ev_non_draw.len();
    let keep_from = window.map_or(0, |w| total_ev.saturating_sub(w));
    let kept_raw = (total_ev - keep_from) as i32;
    let kept_non_draw: i32 = ev_non_draw[keep_from..].iter().map(|&b| i32::from(b)).sum();
    Ok((kept_raw, kept_non_draw, cand_w))
}

/// Pack variable-length `var` and `events` blobs into tight flat CSR buffers (zero rectangular padding)
/// and compute exact `raw_ev_counts`, `compact_ev_counts`, and `cand_widths`.
pub fn pack_raw_v5_sanma_csr_native(
    var_blobs: &[&[u8]],
    ev_blobs: &[&[u8]],
    window: Option<usize>,
) -> Result<RawPackedSanmaV5Csr> {
    if window == Some(0) {
        return Err(CacheError("window must be >= 1".into()));
    }
    let n = var_blobs.len();
    if ev_blobs.len() != n {
        return Err(CacheError("var_blobs and ev_blobs length mismatch".into()));
    }
    let total_var: usize = var_blobs.iter().map(|b| b.len()).sum();
    let total_ev: usize = ev_blobs.iter().map(|b| b.len()).sum();
    if total_var > u32::MAX as usize || total_ev > u32::MAX as usize {
        return Err(CacheError(
            "Sanma CSR batch exceeds u32 byte offset limit".into(),
        ));
    }
    let mut var_offs = Vec::with_capacity(n + 1);
    let mut ev_offs = Vec::with_capacity(n + 1);
    var_offs.push(0u32);
    ev_offs.push(0u32);
    let mut var_data = Vec::with_capacity(total_var.max(1));
    let mut ev_data = Vec::with_capacity(total_ev.max(1));
    let mut raw_ev_counts = Vec::with_capacity(n);
    let mut compact_ev_counts = Vec::with_capacity(n);
    let mut cand_widths = Vec::with_capacity(n);
    let mut ev_non_draw = Vec::with_capacity(192);

    for i in 0..n {
        let vb = var_blobs[i];
        let eb = ev_blobs[i];
        let (rc, cc, cw) = scan_raw_v5_sanma_row_counts(vb, eb, window, &mut ev_non_draw)?;
        var_data.extend_from_slice(vb);
        ev_data.extend_from_slice(eb);
        var_offs.push(var_data.len() as u32);
        ev_offs.push(ev_data.len() as u32);
        raw_ev_counts.push(rc);
        compact_ev_counts.push(cc);
        cand_widths.push(cw);
    }
    if var_data.is_empty() {
        var_data.push(0);
    }
    if ev_data.is_empty() {
        ev_data.push(0);
    }
    Ok(RawPackedSanmaV5Csr {
        n,
        var_offs,
        ev_offs,
        raw_ev_counts,
        compact_ev_counts,
        cand_widths,
        var_data,
        ev_data,
    })
}

/// Export a 3P `BKR1` byte buffer into `DTB5` (`CompactV5-Sanma`) bytes, per-game stats, and optional raw counts.
pub fn export_bkr_sanma_dtb5_with_audit(
    game_id: &str,
    bkr_bytes: &[u8],
    opts: SanmaExportOptions,
    format_tag: &str,
    include_counts: bool,
) -> Result<(Vec<u8>, SanmaExportStats, Option<SanmaAuditCounts>)> {
    let doc = BkrDocument::from_bytes(bkr_bytes).map_err(CacheError)?;
    let mut stats = SanmaExportStats::default();
    let rows = export_bkr_sanma_rows_inner(game_id, &doc, opts, &mut stats, false)?;
    let (out, counts) = pack_rows_and_optional_counts(&rows, opts, format_tag, include_counts)?;
    Ok((out, stats, counts))
}

/// Export a raw standard Hanchan Red-Dora Sanma replay XML string into `DTB5` bytes, per-game stats, and optional raw counts.
pub fn export_xml_sanma_dtb5_with_audit(
    game_id: &str,
    xml_text: &str,
    opts: SanmaExportOptions,
    format_tag: &str,
    include_counts: bool,
) -> Result<(Vec<u8>, SanmaExportStats, Option<SanmaAuditCounts>)> {
    let doc = xml_to_bkr_sanma_hanchan_aka(xml_text, BkrRecorderConfig::compact_selfplay())
        .map_err(CacheError)?;
    let mut stats = SanmaExportStats::default();
    let rows = export_bkr_sanma_rows_inner(game_id, &doc, opts, &mut stats, false)?;
    let (out, counts) = pack_rows_and_optional_counts(&rows, opts, format_tag, include_counts)?;
    Ok((out, stats, counts))
}

/// Export a 3P `BKR1` byte buffer directly into `DTB5` (`CompactV5-Sanma`) bytes with zero JSON roundtrip.
pub fn export_bkr_sanma_dtb5_bytes(
    game_id: &str,
    bkr_bytes: &[u8],
    opts: SanmaExportOptions,
    format_tag: &str,
) -> Result<(Vec<u8>, SanmaExportStats)> {
    let (out, stats, _) =
        export_bkr_sanma_dtb5_with_audit(game_id, bkr_bytes, opts, format_tag, false)?;
    Ok((out, stats))
}

/// Export a raw standard Hanchan Red-Dora Sanma replay XML string directly into `DTB5` (`CompactV5-Sanma`) bytes
/// via zero-JSON XML -> `BKR1` -> `DTB5S`.
pub fn export_xml_sanma_dtb5_bytes(
    game_id: &str,
    xml_text: &str,
    opts: SanmaExportOptions,
    format_tag: &str,
) -> Result<(Vec<u8>, SanmaExportStats)> {
    let (out, stats, _) =
        export_xml_sanma_dtb5_with_audit(game_id, xml_text, opts, format_tag, false)?;
    Ok((out, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_sanma_xml() -> &'static str {
        r#"<mjloggm ver="2.3">
<GO type="184" lobby="0"/>
<INIT seed="0,0,0,1,2,2" ten="350,350,350,0" oya="0" hai0="0,1,32,33,36,37,40,44,52,56,60,72,120" hai1="41,45,48,53,57,61,76,80,84,88,92,96,108" hai2="38,39,68,69,73,74,104,105,112,113,116,117,124"/>
<T109/><D109/>
<U110/><REACH who="1" step="1"/><E110/><REACH who="1" step="2"/>
<V121/><N who="2" m="31008"/><V125/><F125/>
<T3/><D0/>
<U111/>
<AGARI ba="0,1" hai="41,45,48,53,57,61,76,80,84,88,92,96,108,111" machi="111" ten="30,8000,1" yaku="1,1,0,1,52,1,54,1" doraHai="2" doraHaiUra="118" who="1" fromWho="1" sc="350,-40,340,70,350,-20,0,0" owari="310,-19.0,410,31.0,330,-12.0"/>
</mjloggm>"#
    }

    #[test]
    fn sanma_xml_to_bkr_to_dtb5_zero_json_pipeline_validates_108_tiles_and_kita() {
        let opts = SanmaExportOptions {
            split: Split::Train,
            window: 160,
            chunk_size: 32,
            per_kyoku: None,
            call_response_per_kyoku: 2,
            discard_call_response_per_kyoku: 0,
            seed: 42,
            ..Default::default()
        };
        let doc =
            xml_to_bkr_sanma_hanchan_aka(sample_sanma_xml(), BkrRecorderConfig::compact_selfplay())
                .unwrap();
        let mut row_stats = SanmaExportStats::default();
        let rows = export_bkr_sanma_rows("sanma-sample-001", &doc, opts, &mut row_stats).unwrap();
        assert_eq!(row_stats.kyokus_rejected, 0);
        assert_eq!(row_stats.audit_ron_not_eligible, 0);
        assert!(rows.len() >= 5);

        // Bug 2: Initial dora indicator `1m` (tid=2 -> TileFace29 index 18) MUST be recorded in events on EVERY row!
        let init_dora = TileFace29::from_tid(2).unwrap();
        for r in &rows {
            assert_eq!(
                r.observation.events.first(),
                Some(&PublicEventSanma::Dora { face: init_dora }),
                "initial dora indicator missing from events on {}",
                r.decision_id
            );
        }

        // Bug 4: All discard rows (even all-negative Ron rows) MUST have ron_eligible=true and header flags bit 1 set!
        let discard_rows: Vec<&SanmaTrainingRow> = rows
            .iter()
            .filter(|r| !r.observation.candidates.is_empty())
            .collect();
        assert!(!discard_rows.is_empty());
        let mut saw_all_negative_discard = false;
        for r in &discard_rows {
            assert!(
                r.ron_eligible,
                "discard row {} must have ron_eligible=true",
                r.decision_id
            );
            let hdr = crate::dtb5_sanma::encode_header_v5_sanma(r).unwrap();
            assert_ne!(
                hdr[0] & 0x02,
                0,
                "header ron_present bit 1 must be set on {}",
                r.decision_id
            );
            if r.ron_target.iter().all(|pair| !pair[0] && !pair[1]) {
                saw_all_negative_discard = true;
            }
        }
        assert!(
            saw_all_negative_discard,
            "expected at least one all-negative discard row in sample"
        );

        let (dtb5, stats) = export_xml_sanma_dtb5_bytes(
            "sanma-sample-001",
            sample_sanma_xml(),
            opts,
            "compact-v5-sanma",
        )
        .unwrap();
        assert_eq!(stats.games_processed, 1);
        assert_eq!(stats.kyokus_processed, 1);
        assert_eq!(stats.kyokus_rejected, 0);
        assert_eq!(stats.audit_ron_not_eligible, 0);
        assert_eq!(stats.kita_events, 1);
        assert!(stats.kita_declared_rows >= 1);
        assert!(stats.rows_emitted >= 5);
        assert!(dtb5.starts_with(b"DTB5"));
    }

    #[test]
    fn sanma_bkr_export_houtei_only_ron_marks_ron_target_while_keeping_base_win_static() {
        let doc =
            xml_to_bkr_sanma_hanchan_aka(sample_sanma_xml(), BkrRecorderConfig::compact_selfplay())
                .unwrap();
        let kf = doc.kyokus[0].build_keyframe(3, &doc.rule).unwrap();
        let mut st = BkrTableState::from_keyframe(3, doc.rule, 0, &kf);

        // Seat 1 (opp 0 for viewer 0): open Pon of 2p (tids 40,41,42) + 3p4p5p (44,48,53) + 6p7p8p (56,60,64) + 9m9m (32,33) + 1s1s (72,73)
        // Waiting on 9m (t27=19) & 1s (t27=9) with NO static yaku!
        // Viewer (Seat 0) holds 14 tiles including 1s (tid 74), while 1s tid 75 remains unseen in dead wall / seat 2.
        st.live_wall_remaining = 0;
        st.dora_count = 1;
        st.dora_indicators[0] = 2; // 1m (tid=2)
        st.riichi_state = [0; 4];
        st.kita_counts = [0; 4];
        st.rivers = Default::default();
        st.own_river_mask64 = [0; 4];
        st.riichi_pass_mask64 = [0; 4];
        st.temp_pass_mask64 = [0; 4];
        st.meld_counts = [0; 4];

        // Seat 0 (viewer, 14 tiles): holds 1s(74), 9m(34), + 12 unrelated tiles
        let s0_tids: Vec<u8> = vec![74, 34, 0, 1, 36, 37, 38, 39, 43, 45, 46, 47, 49, 50];
        // Seat 1 (opp 0, 10 concealed + 1 open Pon of 2p = 13 tiles): 3p4p5p(44,48,53), 6p7p8p(56,60,64), 9m9m(32,33), 1s1s(72,73)
        let s1_pon_m = MeldPack32::pack_physical(
            MeldKindCompact::Pon,
            1,
            3,
            Some(0),
            Some(40),
            &[41, 42],
            &doc.rule,
            1,
        )
        .unwrap();
        let s1_tids: Vec<u8> = vec![44, 48, 53, 56, 60, 64, 32, 33, 72, 73];
        // Seat 2 (opp 1, 13 concealed tiles): disjoint non-tenpai hand (leaving tid 75 = 1s unseen in dead wall!)
        let s2_tids: Vec<u8> = vec![51, 52, 54, 55, 57, 58, 59, 61, 62, 63, 65, 66, 67];

        st.concealed_tids[0] = s0_tids;
        st.concealed_tids[1] = s1_tids;
        st.concealed_tids[2] = s2_tids;
        st.melds[1][0] = s1_pon_m;
        st.meld_counts[1] = 1;
        // Rebuild counts34, owned34, hands_base5 for all 3 seats
        for s in 0..3 {
            st.counts34[s] = [0; 34];
            st.owned34[s] = [0; 34];
            for &tid in &st.concealed_tids[s] {
                let t34 = usize::from(tid / 4);
                st.counts34[s][t34] += 1;
                st.owned34[s][t34] += 1;
            }
            for mi in 0..(st.meld_counts[s] as usize) {
                let (mtids, mlen, _) = st.melds[s][mi].unpack_tids();
                for &mtid in &mtids[..mlen] {
                    st.owned34[s][usize::from(mtid / 4)] += 1;
                }
            }
            st.hands_base5[s] = arena_lut::lut::encode34(&st.counts34[s]);
        }

        // Fill unclaimed river to satisfy 108-tile conservation:
        // own(14) + opp0(10+3) + opp1(13) + dora(1) + live_wall(0) + unseen_dead(13) = 54 -> need 54 river tiles!
        let mut used = [false; 136];
        used[2] = true; // initial dora 1m
        used[75] = true; // reserve 4th copy of 1s as unseen in dead wall so wait_target=1 & unseen(1s)=1!
        for s in 0..3 {
            for &tid in &st.concealed_tids[s] {
                used[usize::from(tid)] = true;
            }
            for mi in 0..(st.meld_counts[s] as usize) {
                let (mtids, mlen, _) = st.melds[s][mi].unpack_tids();
                for &mtid in &mtids[..mlen] {
                    used[usize::from(mtid)] = true;
                }
            }
        }
        let mut abs_events = vec![AbsPublicEvent::Dora {
            face: TileFace29::from_tid(2).unwrap(),
        }];
        let mut claimed_rivers: [Vec<bool>; SEAT_COUNT_3P] = Default::default();
        let mut added_river = 0usize;
        for tid in 0u8..136u8 {
            if added_river == 54 {
                break;
            }
            let t34 = tid / 4;
            if (1..=7).contains(&t34) || used[usize::from(tid)] {
                continue;
            }
            // Don't discard 1s (t34=18) or 9m (t34=8) into Seat 1's river so Seat 1 stays non-furiten!
            let seat = if t34 == 18 || t34 == 8 {
                2
            } else {
                added_river % 3
            };
            st.rivers[seat].push((tid, false, false));
            st.own_river_mask64[seat] |= 1u64 << t34;
            claimed_rivers[seat].push(false);
            abs_events.push(AbsPublicEvent::Discard {
                actor: seat,
                face: TileFace29::from_tid(tid).unwrap(),
                origin: DiscardOrigin::Hand,
                declares_riichi: false,
            });
            used[usize::from(tid)] = true;
            added_river += 1;
        }
        assert_eq!(added_river, 54);

        let tracker = StyleTallyTrackerSanma::new();
        let row = build_decision_row(
            "houtei-test:0".into(),
            "houtei-test".into(),
            Split::Train,
            0,
            DecisionPhase::AfterDraw,
            &st,
            &abs_events,
            &claimed_rivers,
            &[false; 3],
            None,
            &tracker,
            160,
            1.0,
        )
        .unwrap();

        let f_1s = TileFace29::from_tid(74).unwrap();
        let t_1s = f_1s.tile_type().index();
        // Static base_win_target stays FALSE (no static yaku), waits[1s] is TRUE, live Houtei ron_target is TRUE!
        assert!(row.reader_labels[0].waits[t_1s], "opp 0 must wait on 1s");
        assert!(
            !row.reader_labels[0].base_win_target[f_1s.index() * 2],
            "static base_win_target must stay false without static yaku"
        );
        let ci_1s = row
            .observation
            .candidates
            .iter()
            .position(|c| c.face == f_1s)
            .expect("1s must be a candidate");
        assert!(
            row.ron_target[ci_1s][0],
            "Houtei-only live Ron candidate must be positive on final discard"
        );
    }

    #[test]
    fn sanma_bkr_export_fourth_copy_own_hand_ron_is_positive_with_zero_unseen() {
        let doc =
            xml_to_bkr_sanma_hanchan_aka(sample_sanma_xml(), BkrRecorderConfig::compact_selfplay())
                .unwrap();
        let kf = doc.kyokus[0].build_keyframe(3, &doc.rule).unwrap();
        let mut st = BkrTableState::from_keyframe(3, doc.rule, 0, &kf);

        // Seat 2 (opp 1) has an open Pon of 3x 6p (tids 56,57,58).
        // Seat 0 (viewer) holds the 4th 6p (tid 59) in own_hand -> unseen(6p) == 0!
        // Seat 1 (opp 0) has open Pon of Haku (124,125,126) + 2p3p4p(40,44,48) + 4p5p(49,53) + 7s8s9s(96,100,104) + 2s2s(76,77)
        // -> waiting on 3p/6p with yaku (Haku)!
        st.live_wall_remaining = 54;
        st.dora_count = 1;
        st.dora_indicators[0] = 2; // 1m (tid=2)
        st.riichi_state = [0; 4];
        st.kita_counts = [0; 4];
        st.rivers = Default::default();
        st.own_river_mask64 = [0; 4];
        st.riichi_pass_mask64 = [0; 4];
        st.temp_pass_mask64 = [0; 4];
        st.meld_counts = [0; 4];

        let s1_pon_haku = MeldPack32::pack_physical(
            MeldKindCompact::Pon,
            1,
            3,
            Some(0),
            Some(124),
            &[125, 126],
            &doc.rule,
            1,
        )
        .unwrap();
        let s2_pon_6p = MeldPack32::pack_physical(
            MeldKindCompact::Pon,
            2,
            3,
            Some(0),
            Some(56),
            &[57, 58],
            &doc.rule,
            2,
        )
        .unwrap();

        st.concealed_tids[0] = vec![59, 0, 1, 32, 33, 34, 36, 37, 38, 39, 41, 42, 43, 45]; // holds 4th 6p (59)
        st.concealed_tids[1] = vec![40, 44, 48, 49, 53, 96, 100, 104, 76, 77]; // 45p wait + Haku Pon
        st.concealed_tids[2] = vec![60, 61, 62, 64, 65, 66, 68, 69, 70, 72]; // 10 tiles + 6p Pon
        st.melds[1][0] = s1_pon_haku;
        st.meld_counts[1] = 1;
        st.melds[2][0] = s2_pon_6p;
        st.meld_counts[2] = 1;
        for s in 0..3 {
            st.counts34[s] = [0; 34];
            st.owned34[s] = [0; 34];
            for &tid in &st.concealed_tids[s] {
                let t34 = usize::from(tid / 4);
                st.counts34[s][t34] += 1;
                st.owned34[s][t34] += 1;
            }
            for mi in 0..(st.meld_counts[s] as usize) {
                let (mtids, mlen, _) = st.melds[s][mi].unpack_tids();
                for &mtid in &mtids[..mlen] {
                    st.owned34[s][usize::from(mtid / 4)] += 1;
                }
            }
            st.hands_base5[s] = arena_lut::lut::encode34(&st.counts34[s]);
        }

        // Exact 108-tile conservation: own(14) + opp0(10+3) + opp1(10+3) + dora(1) + live_wall(54) + unseen_dead(13) = 108!
        let abs_events = vec![
            AbsPublicEvent::Dora {
                face: TileFace29::from_tid(2).unwrap(),
            },
            AbsPublicEvent::Meld {
                actor: 1,
                mp: s1_pon_haku,
            },
            AbsPublicEvent::Meld {
                actor: 2,
                mp: s2_pon_6p,
            },
        ];
        let claimed_rivers: [Vec<bool>; SEAT_COUNT_3P] = Default::default();
        let tracker = StyleTallyTrackerSanma::new();
        let row = build_decision_row(
            "fourth-6p:0".into(),
            "fourth-6p".into(),
            Split::Train,
            0,
            DecisionPhase::AfterDraw,
            &st,
            &abs_events,
            &claimed_rivers,
            &[false; 3],
            None,
            &tracker,
            160,
            1.0,
        )
        .unwrap();

        let f_6p = TileFace29::from_tid(59).unwrap();
        let t_6p = f_6p.tile_type().index();
        assert_eq!(
            row.features.tiles[t_6p * 96 + 17],
            0.0,
            "6p must have 0 unseen copies"
        );
        assert!(
            row.reader_labels[0].base_win_target[f_6p.index() * 2],
            "Ron on 4th 6p must be positive"
        );
        assert!(
            !row.reader_labels[0].base_win_target[f_6p.index() * 2 + 1],
            "Tsumo on 4th 6p must stay negative"
        );
        let ci_6p = row
            .observation
            .candidates
            .iter()
            .position(|c| c.face == f_6p)
            .expect("6p must be a candidate");
        assert!(
            row.ron_target[ci_6p][0],
            "Discarding 4th 6p must deal into opp 0 (ron_target=1)"
        );
        assert!(row.ron_eligible);
    }

    #[test]
    fn sanma_pending_kakan_updates_meld_vis_dora_red5_and_teacher_labels() {
        let doc =
            xml_to_bkr_sanma_hanchan_aka(sample_sanma_xml(), BkrRecorderConfig::compact_selfplay())
                .unwrap();
        let kf = doc.kyokus[0].build_keyframe(3, &doc.rule).unwrap();
        let mut st = BkrTableState::from_keyframe(3, doc.rule, 0, &kf);

        // Dora indicator = 4p (tid 48) -> 5p (Sanma27=4) is dora (+1 each).
        // Seat 1 (opp 0 relative to viewer=0) has an open Pon of 3 black 5p (tids 53,54,55 -> 3 dora),
        // and declares pending Kakan with red 0p (tid 52 -> +1 normal dora + 1 red5 = +2 dora, total 5!).
        // Concealed (after removing 52): 2p3p4p(40,44,49) + 2s4s(76,84, kanchan wait on 3s) + 6s7s8s(92,96,100) + 7p7p(60,61)
        // -> open Tanyao (1 han) + 5 dora = 6 han, Tsumo fu = 20 + 2(tsumo) + 2(kanchan) + 8(open kan 5p) = 32 -> 40 fu (bucket 3)
        //    (vs a 3-tile Pon: 4 han, 26 -> 30 fu bucket 2; fu is not labeled at 6 han).
        st.live_wall_remaining = 54;
        st.dora_count = 1;
        st.dora_indicators[0] = 48; // 4p -> 5p is dora
        st.riichi_state = [0; 4];
        st.kita_counts = [0; 4];
        st.rivers = Default::default();
        st.own_river_mask64 = [0; 4];
        st.riichi_pass_mask64 = [0; 4];
        st.temp_pass_mask64 = [0; 4];
        st.meld_counts = [0; 4];

        let s1_pon_5p = MeldPack32::pack_physical(
            MeldKindCompact::Pon,
            1,
            3,
            Some(0),
            Some(53),
            &[54, 55],
            &doc.rule,
            1,
        )
        .unwrap();
        let s1_kakan_0p = MeldPack32::pack_physical(
            MeldKindCompact::Kakan,
            1,
            3,
            Some(0),
            Some(52), // newly added red 0p
            &[53, 54, 55],
            &doc.rule,
            2,
        )
        .unwrap();

        st.concealed_tids[0] = vec![0, 1, 2, 32, 33, 34, 36, 37, 38, 39, 41, 42, 43];
        st.concealed_tids[1] = vec![52, 40, 44, 49, 76, 84, 92, 96, 100, 60, 61];
        st.concealed_tids[2] = vec![56, 57, 58, 62, 64, 65, 66, 68, 69, 70, 71, 108, 109];
        st.melds[1][0] = s1_pon_5p;
        st.meld_counts[1] = 1;
        for s in 0..3 {
            st.counts34[s] = [0; 34];
            st.owned34[s] = [0; 34];
            for &tid in &st.concealed_tids[s] {
                let t34 = usize::from(tid / 4);
                st.counts34[s][t34] += 1;
                st.owned34[s][t34] += 1;
            }
            for mi in 0..(st.meld_counts[s] as usize) {
                let (mtids, mlen, _) = st.melds[s][mi].unpack_tids();
                for &mtid in &mtids[..mlen] {
                    st.owned34[s][usize::from(mtid / 4)] += 1;
                }
            }
            st.hands_base5[s] = arena_lut::lut::encode34(&st.counts34[s]);
        }

        let abs_events = vec![
            AbsPublicEvent::Dora {
                face: TileFace29::from_tid(48).unwrap(),
            },
            AbsPublicEvent::Meld {
                actor: 1,
                mp: s1_pon_5p,
            },
        ];
        let claimed_rivers: [Vec<bool>; SEAT_COUNT_3P] = Default::default();
        let tracker = StyleTallyTrackerSanma::new();
        let row = build_decision_row(
            "pend-kakan:0".into(),
            "pend-kakan".into(),
            Split::Train,
            0,
            DecisionPhase::CallResponse,
            &st,
            &abs_events,
            &claimed_rivers,
            &[false; 3],
            Some(PendingDecl::KanDeclared {
                actor: 1,
                mp: s1_kakan_0p,
                added_tid: 52,
            }),
            &tracker,
            160,
            1.0,
        )
        .unwrap();

        // Opp 0 (Seat 1) features must include pending red-0p Kakan (+1 normal dora + 1 red5 = 5 total).
        assert!((row.features.opp_ctx[0][30] - 5.0 / 8.0).abs() < 1e-6);
        assert!((row.features.opp_ctx[0][33] - 5.0 / 12.0).abs() < 1e-6);
        assert!((row.features.opp_ctx[0][28] - 0.5).abs() < 1e-6);
        assert!((row.features.opp_ctx[0][6] - 10.0 / 13.0).abs() < 1e-6);
        assert_eq!(
            row.features.tiles[4 * 96 + 89],
            1.0,
            "opp 0 meld_red5[5p] must reflect pending red-0p Kakan"
        );
        assert_eq!(
            row.features.tiles[(27 + 4) * 96 + 92],
            1.0,
            "opp 1 other_vis_red5[5p] must reflect opp 0's pending red-0p Kakan"
        );
        assert_eq!(row.features.tiles[4 * 96 + 17], 0.0, "5p unseen must be 0");

        // Teacher labels for Opp 0 (Seat 1) on Tsumo of 3s (tid 80, Sanma27=11) must reflect upgraded KanAdded:
        // 1 han Tanyao + 4x 5p dora + 1 red 0p = 6 han (han >= 5 -> fu_valid=false).
        let f_3s = TileFace29::from_tid(80).unwrap();
        let tsu_idx = f_3s.index() * 2 + 1;
        assert!(
            row.reader_labels[0].base_win_target[tsu_idx],
            "opp 0 must legally win by Tsumo on 3s"
        );
        assert_eq!(
            row.reader_labels[0].han_target[tsu_idx], 6.0,
            "Kakan teacher han_target must include pending 0p dora+red5"
        );
        assert!(
            !row.reader_labels[0].fu_valid[tsu_idx],
            "han >= 5 must keep fu_valid=false"
        );

        // Also test a <=4-han case (dora indicator = 1m tid=3 -> 5p NOT dora, only red 0p = 1 dora -> 2 han):
        // Verify upgraded KanAdded raises Tsumo fu from 26->30 fu (bucket 2) to 32->40 fu (bucket 3)!
        st.dora_indicators[0] = 3; // 1m (disjoint from hands) -> 9m is dora, 5p is NOT dora
        // Seat 1 previously discarded its wait. The projected hand must still be tenpai, but furiten.
        st.rivers[1].push((80, false, false));
        st.own_river_mask64[1] |= 1 << (80 / 4);
        st.live_wall_remaining -= 1;
        let abs_events_low = vec![
            AbsPublicEvent::Dora {
                face: TileFace29::from_tid(3).unwrap(),
            },
            AbsPublicEvent::Meld {
                actor: 1,
                mp: s1_pon_5p,
            },
            AbsPublicEvent::Discard {
                actor: 1,
                face: f_3s,
                origin: DiscardOrigin::Hand,
                declares_riichi: false,
            },
        ];
        let row_low = build_decision_row(
            "pend-kakan-low:0".into(),
            "pend-kakan-low".into(),
            Split::Train,
            0,
            DecisionPhase::CallResponse,
            &st,
            &abs_events_low,
            &claimed_rivers,
            &[false; 3],
            Some(PendingDecl::KanDeclared {
                actor: 1,
                mp: s1_kakan_0p,
                added_tid: 52,
            }),
            &tracker,
            160,
            1.0,
        )
        .unwrap();
        assert!(
            (row_low.features.opp_ctx[0][30] - 1.0 / 8.0).abs() < 1e-6,
            "non-dora red-0p Kakan must have 1 meld_vis_dora"
        );
        assert!(
            !row_low.reader_labels[0].base_win_target[tsu_idx - 1],
            "own-river furiten must block ron on 3s"
        );
        assert!(
            row_low.reader_labels[0].base_win_target[tsu_idx],
            "own-river furiten must not block tsumo"
        );
        assert_eq!(
            row_low.reader_labels[0].han_target[tsu_idx], 2.0,
            "Tanyao(1) + red 0p(1) = 2 han"
        );
        assert!(
            row_low.reader_labels[0].fu_valid[tsu_idx],
            "2 han must have fu_valid=true"
        );
        assert_eq!(
            row_low.reader_labels[0].fu_target[tsu_idx], 3,
            "Kakan teacher fu_target must upgrade Pon(30fu) -> KanAdded(40fu)"
        );
    }

    #[test]
    fn sanma_pending_ankan_updates_meld_vis_dora_red5_slots_and_teacher_labels() {
        let doc =
            xml_to_bkr_sanma_hanchan_aka(sample_sanma_xml(), BkrRecorderConfig::compact_selfplay())
                .unwrap();
        let kf = doc.kyokus[0].build_keyframe(3, &doc.rule).unwrap();
        let mut st = BkrTableState::from_keyframe(3, doc.rule, 0, &kf);

        // Dora indicator = 4p (tid 48) -> 5p (Sanma27=4) is dora (+1 each).
        // Seat 1 (opp 0) declares pending ClosedKan (Ankan) of all 4 copies of 5p (52=0p, 53, 54, 55 -> 5 dora).
        // Remaining 10 concealed tiles: 2p3p4p(40,44,49) + 2s4s(76,84, wait 3s) + 6s7s8s(92,96,100) + 7p7p(60,61)
        // -> Menzen Tsumo(1) + Tanyao(1) + 5 dora = 7 han, concealed slots = 10.
        st.live_wall_remaining = 54;
        st.dora_count = 1;
        st.dora_indicators[0] = 48;
        st.riichi_state = [0; 4];
        st.kita_counts = [0; 4];
        st.rivers = Default::default();
        st.own_river_mask64 = [0; 4];
        st.riichi_pass_mask64 = [0; 4];
        st.temp_pass_mask64 = [0; 4];
        st.meld_counts = [0; 4];

        let s1_ankan_5p = MeldPack32::pack_physical(
            MeldKindCompact::Ankan,
            1,
            3,
            None,
            None,
            &[52, 53, 54, 55],
            &doc.rule,
            1,
        )
        .unwrap();

        st.concealed_tids[0] = vec![0, 1, 2, 32, 33, 34, 36, 37, 38, 39, 41, 42, 43];
        st.concealed_tids[1] = vec![52, 53, 54, 55, 40, 44, 49, 76, 84, 92, 96, 100, 60, 61];
        st.concealed_tids[2] = vec![56, 57, 58, 62, 64, 65, 66, 68, 69, 70, 71, 108, 109];
        for s in 0..3 {
            st.counts34[s] = [0; 34];
            st.owned34[s] = [0; 34];
            for &tid in &st.concealed_tids[s] {
                let t34 = usize::from(tid / 4);
                st.counts34[s][t34] += 1;
                st.owned34[s][t34] += 1;
            }
            st.hands_base5[s] = arena_lut::lut::encode34(&st.counts34[s]);
        }

        let abs_events = vec![AbsPublicEvent::Dora {
            face: TileFace29::from_tid(48).unwrap(),
        }];
        let claimed_rivers: [Vec<bool>; SEAT_COUNT_3P] = Default::default();
        let tracker = StyleTallyTrackerSanma::new();
        let row = build_decision_row(
            "pend-ankan:0".into(),
            "pend-ankan".into(),
            Split::Train,
            0,
            DecisionPhase::CallResponse,
            &st,
            &abs_events,
            &claimed_rivers,
            &[false; 3],
            Some(PendingDecl::KanDeclared {
                actor: 1,
                mp: s1_ankan_5p,
                added_tid: 52,
            }),
            &tracker,
            160,
            1.0,
        )
        .unwrap();

        assert!((row.features.opp_ctx[0][30] - 5.0 / 8.0).abs() < 1e-6);
        assert!((row.features.opp_ctx[0][33] - 5.0 / 12.0).abs() < 1e-6);
        assert!((row.features.opp_ctx[0][28] - 0.5).abs() < 1e-6);
        assert!((row.features.opp_ctx[0][6] - 10.0 / 13.0).abs() < 1e-6);
        assert_eq!(row.features.tiles[4 * 96 + 89], 1.0);
        assert_eq!(row.features.tiles[(27 + 4) * 96 + 92], 1.0);

        let f_3s = TileFace29::from_tid(80).unwrap();
        let tsu_idx = f_3s.index() * 2 + 1;
        assert!(row.reader_labels[0].base_win_target[tsu_idx]);
        assert_eq!(
            row.reader_labels[0].han_target[tsu_idx], 7.0,
            "Ankan teacher han_target must include MenzenTsumo+Tanyao+5 dora"
        );
    }

    #[test]
    fn sanma_xml_and_bkr_canonical_gameplay_hash_match_and_ignore_hand_slot_and_evaluator_fields() {
        let xml = sample_sanma_xml();
        let xml_info = inspect_sanma_xml_str(xml).unwrap();
        assert_eq!(xml_info.status, "completed");
        assert!(xml_info.is_target_rules);
        assert!(xml_info.all_kyokus_settled);

        let mut doc =
            xml_to_bkr_sanma_hanchan_aka(xml, BkrRecorderConfig::compact_selfplay()).unwrap();
        let bkr_bytes = doc.to_bytes().unwrap();
        let bkr_info = inspect_sanma_bkr_bytes(&bkr_bytes).unwrap();
        assert_eq!(xml_info.gameplay_hash, bkr_info.gameplay_hash);

        // Mutating hand_slot on Dahai, appending TimeExt/CallPassMeta, and mutating evaluator han/fu
        // must NOT change canonical gameplay_hash!
        for w in &mut doc.kyokus[0].events {
            if w.opcode() == EventOpcode::Dahai {
                *w = EventWord32::dahai(
                    w.actor(),
                    w.tid(),
                    w.dahai_tsumogiri(),
                    w.dahai_riichi(),
                    13,
                    2,
                    99,
                );
            }
        }
        doc.kyokus[0].events.push(EventWord32::time_ext(0, 50));
        if let Some(KyokuSettlement::Win(w)) = doc.kyokus[0].settlements.get_mut(0) {
            w.han = w.han.wrapping_add(1);
            w.fu = 70;
        }
        let mutated_info = inspect_sanma_bkr_bytes(&doc.to_bytes().unwrap()).unwrap();
        assert_eq!(xml_info.gameplay_hash, mutated_info.gameplay_hash);
    }

    #[test]
    fn sanma_export_rejects_aborted_tonpuusen_and_unsettled_kyokus() {
        let mut doc =
            xml_to_bkr_sanma_hanchan_aka(sample_sanma_xml(), BkrRecorderConfig::compact_selfplay())
                .unwrap();
        let opts = SanmaExportOptions::default();

        let mut aborted = doc.clone();
        aborted.status = BkrStatus::Aborted;
        let mut s = SanmaExportStats::default();
        assert!(export_bkr_sanma_rows("g", &aborted, opts, &mut s).is_err());

        let mut east = doc.clone();
        east.game_mode = 4;
        assert!(export_bkr_sanma_rows("g", &east, opts, &mut s).is_err());

        doc.kyokus[0].settlements.clear();
        assert!(export_bkr_sanma_rows("g", &doc, opts, &mut s).is_err());
        let info = inspect_sanma_bkr_doc(&doc).unwrap();
        assert!(!info.all_kyokus_settled);
    }

    #[test]
    fn sanma_pre_subsampling_matches_full_export_rows_and_native_coverage_matches_var_scanner() {
        let opts_sub = SanmaExportOptions {
            split: Split::Train,
            window: 160,
            chunk_size: 32,
            per_kyoku: Some(2),
            call_response_per_kyoku: 2,
            discard_call_response_per_kyoku: 0,
            seed: 42,
            ..Default::default()
        };
        let doc =
            xml_to_bkr_sanma_hanchan_aka(sample_sanma_xml(), BkrRecorderConfig::compact_selfplay())
                .unwrap();
        let mut stats = SanmaExportStats::default();
        let rows = export_bkr_sanma_rows("sub-1", &doc, opts_sub, &mut stats).unwrap();
        assert_eq!(stats.discard_rows, 2);
        assert_eq!(stats.call_response_rows, 2);
        assert_eq!(stats.rows_emitted, 4);
        assert_eq!(stats.label_coverage[0], 2); // 2 discard rows have ron_present
        assert_eq!(stats.label_coverage[1], 4); // count always valid

        // Verify scan_sanma_var_coverage on encoded header/var blobs matches stats.label_coverage bit-for-bit!
        let mut hdr_bytes = Vec::new();
        let mut var_vecs = Vec::new();
        let mut ev_vecs = Vec::new();
        for r in &rows {
            hdr_bytes.extend_from_slice(&crate::dtb5_sanma::encode_header_v5_sanma(r).unwrap());
            let mut vb = Vec::new();
            crate::dtb5_sanma::encode_var_blob_sanma(r, &mut vb).unwrap();
            var_vecs.push(vb);
            let mut eb = Vec::new();
            for e in &r.observation.events {
                crate::dtb5_sanma::encode_event_v5_sanma(e, &mut eb).unwrap();
            }
            ev_vecs.push(eb);
        }
        let var_refs: Vec<&[u8]> = var_vecs.iter().map(|v| v.as_slice()).collect();
        let ev_refs: Vec<&[u8]> = ev_vecs.iter().map(|v| v.as_slice()).collect();
        let scanned = scan_sanma_var_coverage(&hdr_bytes, &var_refs).unwrap();
        assert_eq!(scanned, stats.label_coverage);

        let packed = pack_raw_v5_sanma_blobs_native(&var_refs, &ev_refs, None).unwrap();
        assert_eq!(packed.n, rows.len());
        assert_eq!(
            packed.cand_widths[0],
            rows[0].observation.candidates.len() as i32
        );

        // Verify window truncation on pack_raw_v5_sanma_blobs_native matches suffix counts.
        let packed_w2 = pack_raw_v5_sanma_blobs_native(&var_refs, &ev_refs, Some(2)).unwrap();
        for i in 0..rows.len() {
            assert!(packed_w2.raw_ev_counts[i] <= 2);
            assert!(packed_w2.compact_ev_counts[i] <= packed_w2.raw_ev_counts[i]);
        }

        // Verify scan_sanma_var_coverage_csr matches scan_sanma_var_coverage bit-for-bit and rejects truncation.
        let mut var_offs = Vec::with_capacity(var_vecs.len() + 1);
        let mut var_data = Vec::new();
        var_offs.push(0u32);
        for v in &var_vecs {
            var_data.extend_from_slice(v);
            var_offs.push(var_data.len() as u32);
        }
        let scanned_csr = scan_sanma_var_coverage_csr(&hdr_bytes, &var_offs, &var_data).unwrap();
        assert_eq!(scanned_csr, scanned);
        let trunc = vec![1u8, 0u8]; // truncated var_blob
        assert!(
            scan_sanma_var_coverage(
                &hdr_bytes[..crate::sanma_schema::HEADER_V5_SANMA_BYTES],
                &[trunc.as_slice()]
            )
            .is_err()
        );

        // Verify following_ron_winners skips CallPassMeta & TimeExt before Hora.
        let evs = [
            EventWord32::pack(EventOpcode::CallPassMeta, 1, 0, 0),
            EventWord32::pack(EventOpcode::TimeExt, 2, 0, 0),
            EventWord32::pack(EventOpcode::Dora, 0, 4, 0),
            EventWord32::pack(EventOpcode::Hora, 2, 0, 0),
        ];
        assert_eq!(following_ron_winners(&evs, 0), [Some(2), None]);

        // Verify canonical_bkr_gameplay_hash canonicalizes Ankan tid copy bits (tid & !3).
        let mut doc_a = doc.clone();
        let mut doc_b = doc.clone();
        let mp_an = MeldPack32::pack_physical(
            MeldKindCompact::Ankan,
            0,
            3,
            None,
            None,
            &[36, 37, 38, 39],
            &doc.rule,
            0,
        )
        .unwrap();
        doc_a.kyokus[0].events.push(EventWord32::meld(0, 36, mp_an));
        doc_b.kyokus[0].events.push(EventWord32::meld(0, 39, mp_an));
        assert_eq!(
            canonical_bkr_gameplay_hash(&doc_a).unwrap(),
            canonical_bkr_gameplay_hash(&doc_b).unwrap(),
        );
    }

    #[test]
    fn sanma_pending_kita_declared_includes_plus_one_kita_in_declarer_han_target() {
        let doc =
            xml_to_bkr_sanma_hanchan_aka(sample_sanma_xml(), BkrRecorderConfig::compact_selfplay())
                .unwrap();
        let kf = doc.kyokus[0].build_keyframe(3, &doc.rule).unwrap();
        let mut st = BkrTableState::from_keyframe(3, doc.rule, 0, &kf);

        // Seat 1 (opp 0 for viewer 0) holds 14 tiles: 13-tile Tanyao tenpai waiting on 3s + 1 North (tid 120).
        // Dora indicator = 1m (tid 3 -> 9m dora, NOT North), so declaring Kita gives +1 han (from 2 han -> 3 han on Tsumo)!
        st.live_wall_remaining = 54;
        st.dora_count = 1;
        st.dora_indicators[0] = 3;
        st.riichi_state = [0; 4];
        st.kita_counts = [0; 4];
        st.rivers = Default::default();
        st.own_river_mask64 = [0; 4];
        st.riichi_pass_mask64 = [0; 4];
        st.temp_pass_mask64 = [0; 4];
        st.meld_counts = [0; 4];

        st.concealed_tids[0] = vec![0, 1, 2, 32, 33, 34, 36, 37, 38, 39, 41, 42, 43];
        st.concealed_tids[1] = vec![120, 40, 44, 48, 53, 56, 60, 64, 76, 84, 92, 96, 100, 72];
        // Wait: 2p3p4p(40,44,48) + 5p6p7p(53,56,60) + 2s4s(76,84, wait 3s) + 6s7s8s(92,96,100) + 5s5s(89,90) + North(120)
        st.concealed_tids[1] = vec![120, 40, 44, 48, 53, 56, 60, 76, 84, 92, 96, 100, 89, 90];
        st.concealed_tids[2] = vec![64, 65, 66, 68, 69, 70, 71, 72, 73, 74, 108, 109, 112];
        for s in 0..3 {
            st.counts34[s] = [0; 34];
            st.owned34[s] = [0; 34];
            for &tid in &st.concealed_tids[s] {
                let t34 = usize::from(tid / 4);
                st.counts34[s][t34] += 1;
                st.owned34[s][t34] += 1;
            }
            st.hands_base5[s] = arena_lut::lut::encode34(&st.counts34[s]);
        }

        let abs_events = vec![AbsPublicEvent::Dora {
            face: TileFace29::from_tid(3).unwrap(),
        }];
        let row = build_decision_row(
            "pend-kita:0".into(),
            "pend-kita".into(),
            Split::Train,
            0,
            DecisionPhase::CallResponse,
            &st,
            &abs_events,
            &Default::default(),
            &[false; 3],
            Some(PendingDecl::KitaDeclared { actor: 1 }),
            &StyleTallyTrackerSanma::new(),
            160,
            1.0,
        )
        .unwrap();

        let f_3s = TileFace29::from_tid(80).unwrap();
        let tsu_idx = f_3s.index() * 2 + 1;
        assert!(row.reader_labels[0].base_win_target[tsu_idx]);
        // Menzen Tsumo(1) + Tanyao(1) + pending Kita(1) = 3 han (previously 2 han!).
        assert_eq!(
            row.reader_labels[0].han_target[tsu_idx], 3.0,
            "pending KitaDeclared teacher han_target must include +1 Kita"
        );
    }

    #[test]
    fn round5_header_only_dtb5_bit_exact_csr_pack_and_per_kyoku_zero() {
        let doc =
            xml_to_bkr_sanma_hanchan_aka(sample_sanma_xml(), BkrRecorderConfig::compact_selfplay())
                .unwrap();
        let opts = SanmaExportOptions {
            split: Split::Train,
            window: 160,
            chunk_size: 32,
            per_kyoku: None,
            call_response_per_kyoku: 2,
            discard_call_response_per_kyoku: 0,
            seed: 42,
            ..Default::default()
        };
        let mut s_full = SanmaExportStats::default();
        let rows_full = export_bkr_sanma_rows_inner("g-r5", &doc, opts, &mut s_full, true).unwrap();
        let mut s_hdr = SanmaExportStats::default();
        let rows_hdr = export_bkr_sanma_rows_inner("g-r5", &doc, opts, &mut s_hdr, false).unwrap();
        assert_eq!(rows_full.len(), rows_hdr.len());
        assert!(
            rows_hdr
                .iter()
                .all(|r| r.features.tiles.is_empty() && r.features.events.is_empty())
        );

        let (dtb_full, _) =
            pack_rows_and_optional_counts(&rows_full, opts, "compact-v5-sanma", false).unwrap();
        let (dtb_hdr, _) =
            pack_rows_and_optional_counts(&rows_hdr, opts, "compact-v5-sanma", false).unwrap();
        assert_eq!(
            dtb_full, dtb_hdr,
            "P0 #1 header-only export MUST be byte-for-byte identical to full export"
        );

        // L8: per_kyoku == Some(0) emits 0 discard rows without f32::INFINITY ipw
        let opts_z = SanmaExportOptions {
            per_kyoku: Some(0),
            ..opts
        };
        let mut s_z = SanmaExportStats::default();
        let rows_z = export_bkr_sanma_rows_inner("g-r5-z", &doc, opts_z, &mut s_z, false).unwrap();
        assert_eq!(s_z.discard_rows, 0);
        assert!(rows_z.iter().all(|r| r.inverse_probability.is_finite()));

        // P0 #3: CSR packer matches dense packer counts & widths exactly
        let v0 = vec![2u8, 10, 20, 0, 0, 0, 0, 0, 0, 0];
        let v1 = vec![0u8, 0, 0, 0, 0, 0, 0, 0, 0];
        let e0 = vec![0x00u8, 0x80, 5, 0x0C];
        let e1 = vec![0x01u8, 0x88, 12];
        let dense = pack_raw_v5_sanma_blobs_native(&[&v0, &v1], &[&e0, &e1], Some(2)).unwrap();
        let csr = pack_raw_v5_sanma_csr_native(&[&v0, &v1], &[&e0, &e1], Some(2)).unwrap();
        assert_eq!(csr.raw_ev_counts, dense.raw_ev_counts);
        assert_eq!(csr.compact_ev_counts, dense.compact_ev_counts);
        assert_eq!(csr.cand_widths, dense.cand_widths);
        assert_eq!(
            csr.var_offs,
            vec![0u32, v0.len() as u32, (v0.len() + v1.len()) as u32]
        );
        assert_eq!(
            csr.ev_offs,
            vec![0u32, e0.len() as u32, (e0.len() + e1.len()) as u32]
        );
    }

    #[test]
    fn sanma_ordinary_discard_call_response_pon_riichi_ron_and_stratum_ipw() {
        // Synthetic Sanma kyoku containing:
        //   - D72 (1s) -> seat 2 has pair 73,74 (normal Pon window #1)
        //   - E34 (9m, Riichi decl by seat 1) -> seat 0 has pair 32,33 (priority Riichi-decl Pon window #1)
        //   - F38 (1p) -> seat 0 has pair 36,37 (normal Pon window #2)
        //   - D109 (East) -> seat 1 in Riichi Rons (priority recorded-Ron window #2)
        let xml = r#"<mjloggm ver="2.3">
<GO type="184" lobby="0"/>
<INIT seed="0,0,0,1,2,2" ten="350,350,350,0" oya="0" hai0="0,1,32,33,36,37,40,44,52,56,60,72,120" hai1="41,45,48,53,57,61,76,80,84,88,92,96,108" hai2="38,39,68,69,73,74,104,105,112,113,116,117,124"/>
<T3/><D72/>
<U34/><REACH who="1" step="1"/><E34/><REACH who="1" step="2"/>
<V125/><F38/>
<T109/><D109/>
<AGARI ba="0,1" hai="41,45,48,53,57,61,76,80,84,88,92,96,108,109" machi="109" ten="30,5200,0" yaku="1,1,2,1,54,1" doraHai="2" doraHaiUra="118" who="1" fromWho="0" sc="350,-52,340,62,350,0,0,0" owari="298,-20.2,402,30.2,350,-10.0"/>
</mjloggm>"#;
        let doc = xml_to_bkr_sanma_hanchan_aka(xml, BkrRecorderConfig::compact_selfplay()).unwrap();

        // 1. Default discard_call_response_per_kyoku = 0 emits 0 discard call rows.
        let opts_off = SanmaExportOptions {
            split: Split::Train,
            window: 160,
            chunk_size: 32,
            per_kyoku: None,
            call_response_per_kyoku: 64,
            discard_call_response_per_kyoku: 0,
            seed: 42,
            ..Default::default()
        };
        let mut stats_off = SanmaExportStats::default();
        let rows_off = export_bkr_sanma_rows("dc-off", &doc, opts_off, &mut stats_off).unwrap();
        assert_eq!(stats_off.discard_call_rows, 0);
        assert_eq!(stats_off.call_response_rows, 0);
        assert_eq!(rows_off.len(), 4);

        // 2. Full retention (discard_call_response_per_kyoku = 64) emits all 4 windows with IPW = 1.0.
        let opts_full = SanmaExportOptions {
            discard_call_response_per_kyoku: 64,
            ..opts_off
        };
        let mut stats_full = SanmaExportStats::default();
        let rows_full =
            export_bkr_sanma_rows_inner("dc-full", &doc, opts_full, &mut stats_full, true).unwrap();
        assert_eq!(stats_full.kyokus_rejected, 0);
        assert_eq!(stats_full.call_response_rows_rejected, 0);
        assert_eq!(stats_full.audit_ron_not_eligible, 0);
        assert_eq!(stats_full.discard_rows, 4);
        assert_eq!(stats_full.discard_call_rows, 4);
        assert_eq!(stats_full.call_response_rows, 4);
        assert_eq!(stats_full.rows_emitted, 8);

        let call_rows: Vec<&SanmaTrainingRow> = rows_full
            .iter()
            .filter(|r| r.decision_id.contains(":call:"))
            .collect();
        assert_eq!(call_rows.len(), 4);
        for cr in &call_rows {
            assert_eq!(cr.observation.phase, DecisionPhase::CallResponse);
            assert!(cr.observation.candidates.is_empty());
            assert!(cr.observation.current_draw.is_none());
            assert!(!cr.ron_eligible);
            assert_eq!(cr.inverse_probability, 1.0);
            assert_eq!(cr.features.global_ctx[23], 1.0);
            assert_eq!(cr.features.global_ctx[38], 0.0);
            assert_eq!(cr.features.global_ctx[39], 0.0);
            assert!(matches!(
                cr.observation.events.last(),
                Some(PublicEventSanma::Discard { .. })
            ));
        }

        // Verify the Riichi-decl Pon window (viewer=0 right after seat 1's E34 Riichi discard):
        // seat 1 is opp 0 (Pending Riichi), 9m (t27=19) is NOT marked passed for opp 1 (seat 2).
        let riichi_call = call_rows
            .iter()
            .find(|r| {
                matches!(
                    r.observation.events.last(),
                    Some(PublicEventSanma::Discard {
                        declares_riichi: true,
                        ..
                    })
                )
            })
            .expect("missing Riichi-decl discard CallResponse row");
        assert!(riichi_call.decision_id.ends_with(":call:s0"));
        assert_eq!(riichi_call.features.opp_ctx[0][1], 1.0); // RiichiState::Pending for seat 1
        assert_eq!(riichi_call.features.tiles[(27 + 19) * 96 + 37], 0.0); // since_last[opp1, 9m] == 0
        assert_eq!(riichi_call.features.tiles[(27 + 19) * 96 + 38], 0.0); // passed_hand_chg[opp1, 9m] == 0
        // Seat 1 (opp 0) is already tenpai waiting on East (t27=20) with Riichi yaku.
        assert!(riichi_call.reader_labels[0].waits[20]);
        assert!(riichi_call.reader_labels[0].base_win_target[20 * 2]);

        // Verify header-only fast path produces byte-for-byte identical DTB5 packets as full export!
        let mut stats_hdr = SanmaExportStats::default();
        let rows_hdr =
            export_bkr_sanma_rows_inner("dc-full", &doc, opts_full, &mut stats_hdr, false).unwrap();
        let (dtb_full, _) =
            pack_rows_and_optional_counts(&rows_full, opts_full, "compact-v5-sanma", false)
                .unwrap();
        let (dtb_hdr, _) =
            pack_rows_and_optional_counts(&rows_hdr, opts_full, "compact-v5-sanma", false).unwrap();
        assert_eq!(dtb_full, dtb_hdr);

        // 3. Budget = 3 -> keeps both priority rows (IPW=1.0) + 1 of 2 normal rows (IPW=2.0).
        let opts_b3 = SanmaExportOptions {
            discard_call_response_per_kyoku: 3,
            ..opts_off
        };
        let mut stats_b3 = SanmaExportStats::default();
        let rows_b3 = export_bkr_sanma_rows("dc-b3", &doc, opts_b3, &mut stats_b3).unwrap();
        assert_eq!(stats_b3.discard_call_rows, 3);
        let b3_calls: Vec<&SanmaTrainingRow> = rows_b3
            .iter()
            .filter(|r| r.decision_id.contains(":call:"))
            .collect();
        assert_eq!(b3_calls.len(), 3);
        let mut ipws: Vec<f32> = b3_calls.iter().map(|r| r.inverse_probability).collect();
        ipws.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(ipws, vec![1.0, 1.0, 2.0]);

        // 4. Budget = 1 -> keeps 1 of 2 priority rows with IPW=2.0 (zero normal rows).
        let opts_b1 = SanmaExportOptions {
            discard_call_response_per_kyoku: 1,
            ..opts_off
        };
        let mut stats_b1 = SanmaExportStats::default();
        let rows_b1 = export_bkr_sanma_rows("dc-b1", &doc, opts_b1, &mut stats_b1).unwrap();
        assert_eq!(stats_b1.discard_call_rows, 1);
        let b1_call = rows_b1
            .iter()
            .find(|r| r.decision_id.contains(":call:"))
            .unwrap();
        assert_eq!(b1_call.inverse_probability, 2.0);
    }

    #[test]
    fn sanma_v62_features_header_wire_kita_passed_and_unbiased_pps() {
        // 1. Verify V6.2 schema_version=3 export, header @198..205, Kita passed-furiten, and full-vs-header parity!
        let doc =
            xml_to_bkr_sanma_hanchan_aka(sample_sanma_xml(), BkrRecorderConfig::compact_selfplay())
                .unwrap();
        let opts_v62 = SanmaExportOptions {
            split: Split::Train,
            window: 160,
            chunk_size: 32,
            per_kyoku: None,
            call_response_per_kyoku: 2,
            discard_call_response_per_kyoku: 0,
            seed: 42,
            schema_version: 3,
            importance_sample: false,
        };
        let mut s_full = SanmaExportStats::default();
        let rows_full =
            export_bkr_sanma_rows_inner("v62-1", &doc, opts_v62, &mut s_full, true).unwrap();
        let mut s_hdr = SanmaExportStats::default();
        let rows_hdr =
            export_bkr_sanma_rows_inner("v62-1", &doc, opts_v62, &mut s_hdr, false).unwrap();
        assert_eq!(rows_full.len(), rows_hdr.len());

        let (dtb_full, cnt_full) =
            pack_rows_and_optional_counts(&rows_full, opts_v62, "compact-v5-sanma-v3", true)
                .unwrap();
        let (dtb_hdr, _) =
            pack_rows_and_optional_counts(&rows_hdr, opts_v62, "compact-v5-sanma-v3", false)
                .unwrap();
        assert_eq!(
            dtb_full, dtb_hdr,
            "V6.2 header-only DTB5 must match full export byte-for-byte"
        );
        let cnt = cnt_full.expect("audit counts expected");
        assert_eq!(cnt.tally_dim, TALLY_SANMA_V3_DIM);
        assert_eq!(cnt.live29.len(), rows_full.len());

        // Check packet metadata declares V6.2 schemas
        let meta_len =
            u32::from_le_bytes([dtb_full[4], dtb_full[5], dtb_full[6], dtb_full[7]]) as usize;
        let meta: serde_json::Value = serde_json::from_slice(&dtb_full[8..8 + meta_len]).unwrap();
        assert_eq!(meta["feature_schema"], "defense-sanma-v6.2");
        assert_eq!(meta["style_schema"], "sanma-style32-v3");
        assert_eq!(meta["teacher_version"], "native-reader-sanma-v1.2");
        assert_eq!(meta["packet_schema"], "defense-compact-v5-sanma-packet-v3");

        // In sample_sanma_xml():
        // Seat 1 declares Riichi (<E110/>), then Seat 2 extracts Kita (<N who="2" m="31008"/>), then Seat 0 draws <T3/> -> discard <D0/>.
        // On Seat 0's second discard (`e*:s0` after Kita): Seat 1 (opp 0) is in Riichi and PASSED Seat 2's committed Kita!
        let post_kita_s0 = rows_full
            .iter()
            .rfind(|r| r.decision_id.ends_with(":s0") && !r.decision_id.contains(":kita:"))
            .expect("missing post-Kita discard row for seat 0");
        let f62 = post_kita_s0
            .features_v62
            .as_ref()
            .expect("full V6.2 features expected");
        // Opp 0 (seat 1) passed_after_riichi[North=23] (row[36]), since_last (row[37]), passed_hand_chg (row[38]) == 1.0!
        let n_off = 23 * 96;
        assert_eq!(
            f62.tiles[n_off + 36],
            1.0,
            "V6.2 Kita must mark passed_after_riichi[North]"
        );
        assert_eq!(
            f62.tiles[n_off + 37],
            1.0,
            "V6.2 Kita must mark since_last[North]"
        );
        assert_eq!(
            f62.tiles[n_off + 38],
            1.0,
            "V6.2 Kita must mark passed_hand_chg[North]"
        );
        // Exact header @198..205 encoding
        let hdr = crate::dtb5_sanma::encode_header_v5_sanma_versioned(post_kita_s0, true).unwrap();
        let sc0 = i16::from_le_bytes([hdr[198], hdr[199]]);
        let sc1 = i16::from_le_bytes([hdr[200], hdr[201]]);
        let sc2 = i16::from_le_bytes([hdr[202], hdr[203]]);
        assert_eq!([sc0, sc1, sc2], [350, 340, 350]);
        assert_eq!(hdr[204], (1 << 2) | (1 << 3)); // actor_rel=0, has_v62_scores, is_v62_schema

        // Pending KitaDeclared CallResponse row: opp_ctx[oi][47] == 1.0 strictly for the declarer!
        let kita_row = rows_full
            .iter()
            .find(|r| r.decision_id.contains(":kita:s0"))
            .expect("missing KitaDeclared row for viewer 0");
        let kf62 = kita_row.features_v62.as_ref().unwrap();
        // Declarer is Seat 2 = opp 1 (oi=1) relative to viewer 0!
        assert_eq!(kf62.opp_ctx[0][47], 0.0);
        assert_eq!(kf62.opp_ctx[1][47], 1.0);
        let khdr = crate::dtb5_sanma::encode_header_v5_sanma_versioned(kita_row, true).unwrap();
        assert_eq!(
            khdr[204] & 0x3,
            2,
            "actor_rel for Seat 2 relative to viewer 0 must be 2"
        );

        // 2. Verify systematic PPS importance sampling exact inclusion probabilities & Horvitz-Thompson unbiasedness!
        let weights = vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 4.0, 4.0, 4.0, 4.0];
        let limit = 4usize;
        let probs = solve_pps_probabilities(&weights, limit);
        let sum_p: f64 = probs.iter().sum();
        assert!((sum_p - limit as f64).abs() < 1e-12);
        assert!(probs.iter().all(|&p| p > 0.0 && p <= 1.0));
        let trials = 20_000usize;
        let mut ht_sum = vec![0.0f64; weights.len()];
        for t in 0..trials {
            let (keep, ipws) =
                sample_systematic_pps(&weights, limit, (t as u64).wrapping_mul(1337) ^ 0xCAFE);
            let n_kept = keep.iter().filter(|&&b| b).count();
            assert_eq!(n_kept, limit, "systematic PPS must keep exact limit");
            for i in 0..weights.len() {
                if keep[i] {
                    ht_sum[i] += f64::from(ipws[i]);
                }
            }
        }
        for (i, &h) in ht_sum.iter().enumerate() {
            let mean_ht = h / (trials as f64);
            assert!(
                (mean_ht - 1.0).abs() < 0.04,
                "Horvitz-Thompson mean for item {i} drifted: {mean_ht}"
            );
        }
    }
}
