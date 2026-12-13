//! Zero-JSON / Zero-MJAI native Sanma `BKR1` (and direct replay XML) -> `DTB5S` exporter.
//!
//! Steps `BkrTableState` directly over `EventWord32` words with zero JSON parsing,
//! computes ground-truth labels via `arena_rules::reader_teacher::generate_sanma`,
//! validates 108-tile conservation & recorded Ron eligibility, and packs `DTB5` packets.

use crate::dtb5_sanma::{SanmaTrainingRow, write_compact_v5_sanma_packet};
use crate::features_v6_sanma::build_v6_sanma_features;
use crate::labels::Split;
use crate::observation::{DecisionPhase, DiscardOrigin, RiichiState};
use crate::sanma_obs::{
    MeldKindSanma, PublicDiscardSanma, PublicEventSanma, PublicMeldSanma, PublicObservationSanma,
    PublicSeatSanma,
};
use crate::sanma_schema::{
    CandidateKeySanma, DEFAULT_WINDOW_SANMA, OPP_COUNT_3P, RelativeSeat3, SANMA27_COUNT,
    SEAT_COUNT_3P, Tile27, TileFace29,
};
use crate::schema::{CacheError, Result};
use crate::style_tally::StyleTallyTrackerSanma;
use arena_lut::bitpack::{MeldKindCompact, MeldPack32};
use arena_replay::{
    BkrDocument, BkrKyoku, BkrRecorderConfig, BkrTableState, EventOpcode,
    xml_to_bkr_sanma_hanchan_aka,
};
use arena_rules::notation::MeldKind as RuleMeldKind;
use arena_rules::reader_teacher::{
    ReaderInput, ReaderLabelsSanma, ReaderMeld, ReaderRuleProfile, generate_sanma,
};

#[derive(Clone, Debug, Default)]
pub struct SanmaExportStats {
    pub games_processed: u64,
    pub kyokus_processed: u64,
    pub kyokus_rejected: u64,
    pub rows_emitted: u64,
    pub call_response_rows: u64,
    pub kita_events: u64,
    pub kita_declared_rows: u64,
    pub call_response_rows_rejected: u64,
    pub audit_ron_not_eligible: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct SanmaExportOptions {
    pub split: Split,
    pub window: usize,
    pub chunk_size: usize,
    /// If `Some(k)`, uniformly subsample up to `k` discard decisions per kyoku (`None` = keep all).
    pub per_kyoku: Option<usize>,
    /// Number of `CallResponse` samples (Ron / KitaDeclared / Kakan windows) per kyoku.
    pub call_response_per_kyoku: usize,
    pub seed: u64,
}

impl Default for SanmaExportOptions {
    fn default() -> Self {
        Self {
            split: Split::Train,
            window: DEFAULT_WINDOW_SANMA,
            chunk_size: 128,
            per_kyoku: None,
            call_response_per_kyoku: 2,
            seed: 42,
        }
    }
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
    let current_draw = st.last_drawn_tid[viewer]
        .map(TileFace29::from_tid)
        .transpose()?;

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

    let obs = PublicObservationSanma {
        seats,
        own_hand,
        current_draw,
        round_wind: st.round_wind.min(2),
        kyoku: (st.hand_number + 1).clamp(1, 3),
        dealer: rel_seat(usize::from(st.dealer), viewer),
        actor: rel_seat(usize::from(st.last_actor), viewer),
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

    let features = build_v6_sanma_features(&obs, window)?;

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
    let pending_actor = match pending_decl {
        Some(PendingDecl::KitaDeclared { actor })
        | Some(PendingDecl::KanDeclared { actor, .. }) => Some(actor),
        None if phase == DecisionPhase::CallResponse => {
            st.last_discard.map(|(a, _)| usize::from(a))
        }
        None => None,
    };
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
                kita_count: st.kita_counts[abs],
                is_kita_ron_window: opp_is_kita_window,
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

/// Export all validated decision rows from a single 3P `BkrDocument` (zero JSON / zero MJAI!).
pub fn export_bkr_sanma_rows(
    game_id: &str,
    doc: &BkrDocument,
    opts: SanmaExportOptions,
    stats: &mut SanmaExportStats,
) -> Result<Vec<SanmaTrainingRow>> {
    if doc.num_players() != 3 {
        return Err(CacheError(format!(
            "export_bkr_sanma_rows requires 3P BKR document, got {}P",
            doc.num_players()
        )));
    }
    // TileFace29 reserves tids 52 and 88 for red fives, and StandardSanma scores open tanyao.
    // A generic BKR (unlike the strict XML importer) can carry incompatible rules.
    if doc.rule.aka_pin != 1 || doc.rule.aka_sou != 1 || !doc.rule.kuitan_allowed {
        return Err(CacheError(
            "DTB5 requires one red 5p, one red 5s and open tanyao (kuitan)".into(),
        ));
    }
    stats.games_processed += 1;
    let mut tracker = StyleTallyTrackerSanma::new();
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
        );
        stats.call_response_rows_rejected += kyoku_stats.call_response_rows_rejected;
        stats.audit_ron_not_eligible += kyoku_stats.audit_ron_not_eligible;
        match res {
            Ok(mut rows) => {
                tracker = kyoku_tracker;
                stats.kyokus_processed += 1;
                stats.rows_emitted += rows.len() as u64;
                stats.call_response_rows += kyoku_stats.call_response_rows;
                stats.kita_events += kyoku_stats.kita_events;
                stats.kita_declared_rows += kyoku_stats.kita_declared_rows;
                all_rows.append(&mut rows);
            }
            Err(_) => {
                stats.kyokus_rejected += 1;
                tracker.invalidate();
            }
        }
    }
    Ok(all_rows)
}

fn export_one_sanma_kyoku(
    game_id: &str,
    k_idx: usize,
    kyoku: &BkrKyoku,
    doc: &BkrDocument,
    tracker: &mut StyleTallyTrackerSanma,
    opts: SanmaExportOptions,
    stats: &mut SanmaExportStats,
) -> Result<Vec<SanmaTrainingRow>> {
    let kf = kyoku.build_keyframe(3, &doc.rule).map_err(CacheError)?;
    let mut st = BkrTableState::from_keyframe(3, doc.rule, k_idx as u16, &kf);
    tracker.on_kyoku_start(&kyoku.start_scores);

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

    let mut discard_rows: Vec<SanmaTrainingRow> = Vec::new();
    let mut call_rows: Vec<(SanmaTrainingRow, bool)> = Vec::new();
    let group = game_id.to_owned();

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

                let dec_id = format!("{game_id}:k{k_idx}:e{ev_idx}:s{actor}");
                let row = build_decision_row(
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
                    1.0,
                )?;

                // Audit: scan forward past consecutive Hora and Dora events to verify every Ron on this discard.
                for &next_w in &kyoku.events[ev_idx + 1..] {
                    match next_w.opcode() {
                        EventOpcode::Dora => continue,
                        EventOpcode::Hora => {
                            let winner_abs = next_w.actor() as usize;
                            if winner_abs == actor || winner_abs >= SEAT_COUNT_3P {
                                continue;
                            }
                            let winner_oi =
                                (winner_abs + SEAT_COUNT_3P - actor) % SEAT_COUNT_3P - 1;
                            let disc_f29 = TileFace29::from_tid(tid)?;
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
                        _ => break,
                    }
                }
                if stats.audit_ron_not_eligible > 0 {
                    return Err(CacheError(format!(
                        "Sanma ron audit failed at {game_id}:k{k_idx}:e{ev_idx}"
                    )));
                }

                discard_rows.push(row);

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
            }
            EventOpcode::Kita => {
                stats.kita_events += 1;
                // Optional CallResponse sample on KitaDeclared window (from opponent perspectives!)
                if opts.call_response_per_kyoku > 0 {
                    for oi in 0..OPP_COUNT_3P {
                        let viewer = (actor + oi + 1) % SEAT_COUNT_3P;
                        let dec_id = format!("{game_id}:k{k_idx}:e{ev_idx}:kita:s{viewer}");
                        match build_decision_row(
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
                        ) {
                            Ok(crow) => call_rows.push((crow, true)),
                            Err(_) => stats.call_response_rows_rejected += 1,
                        }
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
                if kind == MeldKindCompact::Kakan && opts.call_response_per_kyoku > 0 {
                    let added_tid = mp.unpack_tids().2.unwrap_or(tid);
                    for oi in 0..OPP_COUNT_3P {
                        let viewer = (actor + oi + 1) % SEAT_COUNT_3P;
                        let dec_id = format!("{game_id}:k{k_idx}:e{ev_idx}:kakan:s{viewer}");
                        match build_decision_row(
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
                        ) {
                            Ok(crow) => call_rows.push((crow, false)),
                            Err(_) => stats.call_response_rows_rejected += 1,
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

    // Deterministic subsampling if `per_kyoku` is specified
    let mut out = if let Some(limit) = opts.per_kyoku
        && discard_rows.len() > limit
    {
        let n = discard_rows.len();
        let ipw = (n as f32) / (limit as f32);
        let mut indices: Vec<usize> = (0..n).collect();
        let mut rng = splitmix64(
            opts.seed ^ hash_game_id(game_id) ^ (k_idx as u64).wrapping_mul(0x9E37_79B9),
        );
        for i in 0..limit {
            rng = splitmix64(rng);
            let j = i + (rng as usize) % (n - i);
            indices.swap(i, j);
        }
        indices.truncate(limit);
        indices.sort_unstable();
        let mut keep_pos = 0usize;
        let mut kept = Vec::with_capacity(limit);
        for (idx, mut row) in discard_rows.into_iter().enumerate() {
            if keep_pos < indices.len() && indices[keep_pos] == idx {
                row.inverse_probability = ipw;
                kept.push(row);
                keep_pos += 1;
            }
        }
        kept
    } else {
        discard_rows
    };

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
                }
                out.push(crow);
            }
        }
    }
    Ok(out)
}

/// Export a 3P `BKR1` byte buffer directly into `DTB5` (`CompactV5-Sanma`) bytes with zero JSON roundtrip.
pub fn export_bkr_sanma_dtb5_bytes(
    game_id: &str,
    bkr_bytes: &[u8],
    opts: SanmaExportOptions,
    format_tag: &str,
) -> Result<(Vec<u8>, SanmaExportStats)> {
    let doc = BkrDocument::from_bytes(bkr_bytes).map_err(CacheError)?;
    let mut stats = SanmaExportStats::default();
    let rows = export_bkr_sanma_rows(game_id, &doc, opts, &mut stats)?;
    let mut out = Vec::new();
    let csz = opts.chunk_size.max(1);
    for chunk in rows.chunks(csz) {
        write_compact_v5_sanma_packet(&mut out, chunk, opts.window, opts.split, format_tag)?;
    }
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
    let doc = xml_to_bkr_sanma_hanchan_aka(xml_text, BkrRecorderConfig::compact_selfplay())
        .map_err(CacheError)?;
    let mut stats = SanmaExportStats::default();
    let rows = export_bkr_sanma_rows(game_id, &doc, opts, &mut stats)?;
    let mut out = Vec::new();
    let csz = opts.chunk_size.max(1);
    for chunk in rows.chunks(csz) {
        write_compact_v5_sanma_packet(&mut out, chunk, opts.window, opts.split, format_tag)?;
    }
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
            seed: 42,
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
}
