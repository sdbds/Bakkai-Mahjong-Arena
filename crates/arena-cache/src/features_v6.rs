//! Factored, S_3-equivariant public Mahjong state & event representations (`defense-v6`).
use crate::{features::summarize_prefix, observation::*, schema::*};

#[derive(Clone, Debug)]
pub struct DefenseFeaturesV6 {
    pub tiles: Vec<f32>,
    pub global_ctx: [f32; GLOBAL_CTX_V6_DIM],
    pub opp_ctx: [[f32; OPP_CTX_V6_DIM]; 3],
    pub events: Vec<[f32; EVENT_V6_DIM]>,
    pub prefix_summary: Vec<f32>,
    pub unknown_red: [bool; 3],
    pub opp_hist: [[f32; crate::style_tally::OPP_HIST_DIM]; 3],
    pub candidates: Vec<CandidateKey>,
    pub window: usize,
}

#[inline]
fn flag(v: bool) -> f32 {
    if v { 1.0 } else { 0.0 }
}

/// Rank of each relative seat `0..4` (`0` = 1st .. `3` = 4th) and descending `ordered_scores`.
///
/// When `tie_break_by_start_order` is `true` (standard rules), equal scores are broken by starting
/// East seat order `(s + 4 - init_east) % 4` where `init_east = (dealer + 4 - (kyoku - 1)) % 4`.
/// When `false` (M-League rules, shared ranks on tie), equal scores share the same standard
/// competition rank `r = count(o : scores[o] > scores[s])`.
pub fn seat_ranks_for_domain(
    scores: [i32; 4],
    dealer: usize,
    kyoku: u8,
    tie_break_by_start_order: bool,
) -> ([usize; 4], [i32; 4]) {
    let init_east = (dealer + 4 - usize::from(kyoku.saturating_sub(1)) % 4) % 4;
    let start_order = |s: usize| (s + 4 - init_east) % 4;
    let mut ordered_scores = scores;
    ordered_scores.sort_unstable_by(|a, b| b.cmp(a));
    let mut ranks = [0usize; 4];
    for s in 0..4 {
        ranks[s] = (0..4)
            .filter(|&o| {
                scores[o] > scores[s]
                    || (tie_break_by_start_order
                        && scores[o] == scores[s]
                        && start_order(o) < start_order(s))
            })
            .count();
    }
    (ranks, ordered_scores)
}

/// Rank of each relative seat `0..4` (`0` = 1st .. `3` = 4th), breaking ties by
/// starting East seat order `(s + 4 - init_east) % 4` where `init_east = (dealer + 4 - (kyoku - 1)) % 4`.
pub fn seat_ranks(scores: [i32; 4], dealer: usize, kyoku: u8) -> ([usize; 4], [i32; 4]) {
    seat_ranks_for_domain(scores, dealer, kyoku, true)
}

pub fn event_payload_v6(event: &PublicEvent) -> [f32; EVENT_V6_DIM] {
    let mut x = [0f32; EVENT_V6_DIM];
    let (actor, kind) = match event {
        PublicEvent::Draw { actor } => (Some(*actor), 0),
        PublicEvent::Discard { actor, .. } => (Some(*actor), 1),
        PublicEvent::Meld { actor, .. } | PublicEvent::KanDeclared { actor, .. } => {
            (Some(*actor), 2)
        }
        PublicEvent::RiichiDeclared { actor } => (Some(*actor), 3),
        PublicEvent::RiichiEstablished { actor } => (Some(*actor), 4),
        PublicEvent::Dora { .. } => (None, 5),
    };
    if let Some(a) = actor {
        x[a.index()] = 1.0;
    }
    x[4 + kind] = 1.0;
    match event {
        PublicEvent::Discard {
            face,
            origin,
            declares_riichi,
            ..
        } => {
            x[10 + face.index()] = 1.0;
            x[47 + origin.index()] = 1.0;
            x[97] = flag(*declares_riichi);
        }
        PublicEvent::Dora { face } => x[10 + face.index()] = 1.0,
        PublicEvent::Meld { meld, .. } | PublicEvent::KanDeclared { meld, .. } => {
            x[98] = flag(matches!(event, PublicEvent::KanDeclared { .. }));
            if let Some(s) = meld.source {
                x[50 + s.index()] = 1.0;
                x[91] = 1.0;
            }
            for &f in &meld.tiles {
                x[54 + f.index()] += 0.25;
                if f.red_suit().is_some() {
                    x[103] = 1.0;
                }
            }
            x[92 + meld.kind.index()] = 1.0;
            let primary = match meld.kind {
                MeldKind::AddedKan => meld.tiles.last().copied(),
                MeldKind::ClosedKan => None,
                MeldKind::Chi | MeldKind::Pon | MeldKind::OpenKan => meld
                    .called_index
                    .and_then(|ci| meld.tiles.get(usize::from(ci)).copied()),
            };
            if let Some(pf) = primary {
                x[10 + pf.index()] = 1.0;
                if pf.red_suit().is_some() {
                    x[102] = 1.0;
                }
                if meld.kind == MeldKind::Chi {
                    let min_t = meld
                        .tiles
                        .iter()
                        .map(|f| f.tile_type().index())
                        .min()
                        .unwrap_or(0);
                    let role = pf.tile_type().index().saturating_sub(min_t).min(2);
                    x[99 + role] = 1.0;
                }
            }
        }
        _ => {}
    }
    x
}

fn fill_offset(out: &mut Vec<f32>, t: usize, reference: Option<usize>) {
    let mut slot = [0f32; 7];
    if let Some(r) = reference {
        if r == t {
            slot[3] = 1.0;
        } else if t < 27 && r < 27 && t / 9 == r / 9 {
            let d = (t % 9) as isize - (r % 9) as isize;
            if d.abs() <= 3 {
                slot[(d + 3) as usize] = 1.0;
            }
        }
    }
    out.extend_from_slice(&slot);
}

#[inline]
fn near(t: usize, d: isize) -> Option<usize> {
    let r = (t % 9) as isize + d;
    (t < 27 && (0..9).contains(&r)).then(|| t - t % 9 + r as usize)
}

#[inline]
fn dora_next(t: usize) -> usize {
    match t {
        0..27 => t - t % 9 + (t % 9 + 1) % 9,
        27..31 => 27 + (t - 27 + 1) % 4,
        _ => 31 + (t - 31 + 1) % 3,
    }
}

pub fn build_v6_features(
    observation: &ValidatedObservation,
    window: usize,
) -> Result<DefenseFeaturesV6> {
    require(window > 0 && window <= 4096, "invalid event window")?;
    let p = observation.public();
    require(
        p.history_complete,
        "V6 features require a complete public prefix",
    )?;
    let kyoku = p
        .kyoku
        .ok_or_else(|| CacheError("V6 features require kyoku (1..=4)".into()))?;
    let inv = observation.inventory();
    let unseen = inv.unknown();
    let unknown_red_u8 = inv.unknown_red();

    let mut count = [[0u8; 34]; 4];
    let mut hand_cut = [[false; 34]; 4];
    let mut draw_cut = [[false; 34]; 4];
    let mut earliest_personal = [[None::<usize>; 34]; 4];
    let mut latest_personal = [[None::<usize>; 34]; 4];
    let mut earliest_global = [[None::<usize>; 34]; 4];
    let mut latest_global = [[None::<usize>; 34]; 4];
    let mut after_own_riichi = [[false; 34]; 4];
    let mut passed_after_riichi = [[false; 34]; 4];
    let mut since_last = [[false; 34]; 4];
    let mut passed_hand_chg = [[false; 34]; 4];
    let mut passed_pre_riichi = [[false; 34]; 4];
    let mut before_first_meld = [[false; 34]; 4];
    let mut after_first_meld = [[false; 34]; 4];
    let mut after_last_meld = [[false; 34]; 4];
    let mut river_red5 = [[false; 3]; 4];
    let mut river_red5_hand = [[false; 3]; 4];

    let mut discards = [0usize; 4];
    let mut global_discards = 0usize;
    let mut riichi_at = [None::<usize>; 4];
    let mut riichi_tile = [None::<usize>; 4];
    let mut riichi_tsumogiri = [false; 4];
    let mut last_hand = [None::<usize>; 4];
    let mut streak = [0usize; 4];
    let mut before_riichi: [Vec<bool>; 4] = Default::default();

    let mut committed_melds = [0usize; 4];
    let mut first_meld_global = [None::<usize>; 4];
    let mut last_meld_global = [None::<usize>; 4];
    let mut discards_since_last_meld = [0usize; 4];
    let mut post_last_meld_streak = [0usize; 4];
    let mut awaiting_post_meld_cut = [false; 4];
    let mut last_meld_discard = [None::<usize>; 4];

    let last_turn_ev_idx = p.events.iter().rposition(|ev| {
        matches!(
            ev,
            PublicEvent::Draw { .. }
                | PublicEvent::Discard { .. }
                | PublicEvent::Meld { .. }
                | PublicEvent::KanDeclared { .. }
        )
    });
    for (ev_idx, event) in p.events.iter().enumerate() {
        match event {
            PublicEvent::Discard {
                actor,
                face,
                origin,
                declares_riichi,
            } => {
                let s = actor.index();
                let t = face.tile_type().index();
                let p_idx = discards[s];
                let g_idx = global_discards;
                discards[s] += 1;
                global_discards += 1;

                count[s][t] = count[s][t].saturating_add(1);
                earliest_personal[s][t].get_or_insert(p_idx);
                latest_personal[s][t] = Some(p_idx);
                earliest_global[s][t].get_or_insert(g_idx);
                latest_global[s][t] = Some(g_idx);

                if let Some(su) = face.red_suit() {
                    river_red5[s][su] = true;
                    if *origin == DiscardOrigin::Hand {
                        river_red5_hand[s][su] = true;
                    }
                }

                if committed_melds[s] == 0 {
                    before_first_meld[s][t] = true;
                } else {
                    after_first_meld[s][t] = true;
                    after_last_meld[s][t] = true;
                    discards_since_last_meld[s] += 1;
                    if *origin == DiscardOrigin::Draw {
                        post_last_meld_streak[s] += 1;
                    } else {
                        post_last_meld_streak[s] = 0;
                    }
                }
                if awaiting_post_meld_cut[s] {
                    last_meld_discard[s] = Some(t);
                    awaiting_post_meld_cut[s] = false;
                }

                if *declares_riichi {
                    passed_pre_riichi[s] = passed_hand_chg[s];
                }

                match origin {
                    DiscardOrigin::Hand => {
                        hand_cut[s][t] = true;
                        streak[s] = 0;
                        passed_hand_chg[s] = [false; 34];
                    }
                    DiscardOrigin::Draw => {
                        draw_cut[s][t] = true;
                        streak[s] += 1;
                    }
                    DiscardOrigin::Unknown => {
                        streak[s] = 0;
                        passed_hand_chg[s] = [false; 34];
                    }
                }
                if riichi_at[s].is_some() {
                    after_own_riichi[s][t] = true;
                }
                if *declares_riichi {
                    riichi_at[s] = Some(p_idx);
                    riichi_tile[s] = Some(t);
                    riichi_tsumogiri[s] = *origin == DiscardOrigin::Draw;
                } else if riichi_at[s].is_none() {
                    if *origin == DiscardOrigin::Hand {
                        last_hand[s] = Some(t);
                    }
                    before_riichi[s].push(*origin == DiscardOrigin::Draw);
                }

                since_last[s] = [false; 34];
                let is_unpassed_call_trigger =
                    p.phase == DecisionPhase::CallResponse && last_turn_ev_idx == Some(ev_idx);
                if !is_unpassed_call_trigger {
                    for o in 0..4 {
                        if o != s {
                            if riichi_at[o].is_some() {
                                passed_after_riichi[o][t] = true;
                            }
                            since_last[o][t] = true;
                            passed_hand_chg[o][t] = true;
                        }
                    }
                }
            }
            PublicEvent::Meld { actor, meld } => {
                let s = actor.index();
                passed_hand_chg[s] = [false; 34];
                if meld.kind != MeldKind::AddedKan {
                    committed_melds[s] += 1;
                } else if let Some(&f) = meld.tiles.first() {
                    let t = f.tile_type().index();
                    for o in 0..4 {
                        if o != s {
                            if riichi_at[o].is_some() {
                                passed_after_riichi[o][t] = true;
                            }
                            since_last[o][t] = true;
                            passed_hand_chg[o][t] = true;
                        }
                    }
                }
                let g_mark = global_discards.max(1);
                first_meld_global[s].get_or_insert(g_mark);
                last_meld_global[s] = Some(g_mark);
                after_last_meld[s] = [false; 34];
                discards_since_last_meld[s] = 0;
                post_last_meld_streak[s] = 0;
                if matches!(meld.kind, MeldKind::Chi | MeldKind::Pon) {
                    awaiting_post_meld_cut[s] = true;
                }
            }
            PublicEvent::Draw { .. }
            | PublicEvent::KanDeclared { .. }
            | PublicEvent::RiichiDeclared { .. }
            | PublicEvent::RiichiEstablished { .. }
            | PublicEvent::Dora { .. } => {}
        }
    }

    let mut dora = [0u8; 34];
    let mut dora_ind = [0u8; 34];
    let mut ind_red5 = [false; 3];
    for &f in &p.dora_indicators {
        let t = f.tile_type().index();
        dora_ind[t] += 1;
        dora[dora_next(t)] += 1;
        if let Some(su) = f.red_suit() {
            ind_red5[su] = true;
        }
    }

    let mut own_hand_cnt = [0u8; 34];
    let mut own_hand_red5 = [false; 3];
    for &f in &p.own_hand {
        own_hand_cnt[f.tile_type().index()] += 1;
        if let Some(su) = f.red_suit() {
            own_hand_red5[su] = true;
        }
    }

    let mut visible_melds = [0u8; 34];
    let mut meld_red5 = [[false; 3]; 4];
    let mut unclaimed_river_red5 = [[false; 3]; 4];
    let mut meld_visible_dora = [0u8; 4];
    for (s, seat) in p.seats.iter().enumerate() {
        for d in &seat.discards {
            if !d.claimed
                && let Some(su) = d.face.red_suit()
            {
                unclaimed_river_red5[s][su] = true;
            }
        }
        for m in &seat.melds {
            for &f in &m.tiles {
                let t = f.tile_type().index();
                visible_melds[t] += 1;
                meld_visible_dora[s] += dora[t];
                if let Some(su) = f.red_suit() {
                    meld_red5[s][su] = true;
                    meld_visible_dora[s] += 1;
                }
            }
        }
    }
    if let Some((kan_s, extra_faces)) = p.pending_kan_new_faces()? {
        for f in extra_faces {
            let t = f.tile_type().index();
            visible_melds[t] += 1;
            meld_visible_dora[kan_s] += dora[t];
            if let Some(su) = f.red_suit() {
                meld_red5[kan_s][su] = true;
                meld_visible_dora[kan_s] += 1;
            }
        }
    }

    let scores = [
        p.seats[0].score,
        p.seats[1].score,
        p.seats[2].score,
        p.seats[3].score,
    ];
    let round_wind = p.round_wind.index();
    let dealer = p.dealer.index();
    let domain_is_mleague = p.rule_binding.deployment_domain.contains("mleague")
        || p.rule_binding.deployment_domain.contains("m-league");
    let (ranks, ordered_scores) = seat_ranks_for_domain(scores, dealer, kyoku, !domain_is_mleague);
    let is_all_last = (round_wind == 1 && kyoku == 4) || round_wind >= 2;
    let is_south3_plus = (round_wind == 1 && kyoku >= 3) || round_wind >= 2;
    let pot_bonus = i32::from(p.honba) * 300 + i32::from(p.riichi_sticks) * 1000;

    let mut global_ctx = [0f32; GLOBAL_CTX_V6_DIM];
    global_ctx[round_wind.min(3)] = 1.0;
    global_ctx[4 + usize::from(kyoku - 1)] = 1.0;
    global_ctx[8] = (round_wind.min(2) * 4 + usize::from(kyoku - 1)) as f32 / 7.0;
    global_ctx[9] = flag(is_all_last);
    global_ctx[10] = flag(is_south3_plus);
    global_ctx[11] = (f32::from(p.honba).min(10.0)) / 5.0;
    global_ctx[12] = (f32::from(p.riichi_sticks).min(10.0)) / 5.0;
    global_ctx[13] = (pot_bonus as f32).clamp(0.0, 10_000.0) / 5_000.0;
    global_ctx[14] = f32::from(p.live_wall_remaining) / 70.0;
    global_ctx[15] = flag(p.live_wall_remaining <= 16);
    global_ctx[16] = flag(p.live_wall_remaining <= 8);
    global_ctx[17] = p.dora_indicators.len() as f32 / 5.0;
    global_ctx[18] = flag(is_all_last && ordered_scores[0] < 30_000);
    global_ctx[19] = flag(domain_is_mleague);
    global_ctx[20] = flag(p.phase == DecisionPhase::CallResponse);
    global_ctx[21] = flag(p.phase == DecisionPhase::AfterCall);

    let self_since_riichi = riichi_at[0].map_or(0, |r| discards[0].saturating_sub(r));
    let self_open_melds = p.seats[0]
        .melds
        .iter()
        .filter(|m| m.kind != MeldKind::ClosedKan)
        .count();
    let self_meld_red5_cnt = meld_red5[0].iter().filter(|&&v| v).count();
    global_ctx[22] = flag(p.seats[0].riichi == RiichiState::Established);
    global_ctx[23] = flag(p.seats[0].riichi == RiichiState::Pending);
    global_ctx[24] = self_since_riichi as f32 / 24.0;
    global_ctx[25] = p.seats[0].melds.len() as f32 / 4.0;
    global_ctx[26] = flag(self_open_melds > 0);
    global_ctx[27] = flag(dealer == 0);
    global_ctx[28] = ((i64::from(scores[0]) - 25_000) as f32 / 30_000.0).clamp(-2.0, 2.5);
    global_ctx[29 + ranks[0]] = 1.0;
    global_ctx[33] = discards[0] as f32 / 24.0;
    global_ctx[34] = (streak[0].min(8) as f32) / 8.0;
    global_ctx[35] = self_meld_red5_cnt as f32 / 3.0;

    let mut opp_ctx = [[0f32; OPP_CTX_V6_DIM]; 3];
    let mut tiles = Vec::with_capacity(3 * 34 * TILE_V6_DIM);
    let round_wind_tile = 27 + round_wind;

    for (oi, oc) in opp_ctx.iter_mut().enumerate() {
        let s = oi + 1;
        let seat = &p.seats[s];

        let mut melded_total = [0u8; 34];
        let mut melded_kind = [[0u8; 34]; 5];
        let mut meld_suits = [0f32; 4];
        let mut meld_honours = false;
        let mut called_in_meld = [0u8; 34];
        let mut consumed_in_meld = [0u8; 34];
        let mut called_chi_pos = [[false; 34]; 3];
        let mut kuikae_blocked = [false; 34];

        for (mi, m) in seat.melds.iter().enumerate() {
            let k_idx = m.kind.index();
            let is_last = mi + 1 == seat.melds.len();
            let called_slot = if m.kind == MeldKind::ClosedKan {
                None
            } else {
                m.called_index.map(usize::from)
            };
            for (ti, &f) in m.tiles.iter().enumerate() {
                let t = f.tile_type().index();
                melded_total[t] += 1;
                melded_kind[k_idx][t] += 1;
                meld_suits[(t / 9).min(3)] += 1.0;
                meld_honours |= t >= 27;
                if called_slot == Some(ti) {
                    called_in_meld[t] += 1;
                } else {
                    consumed_in_meld[t] += 1;
                }
            }
            if let Some(ci) = called_slot
                && let Some(&cf) = m.tiles.get(ci)
            {
                let ct = cf.tile_type().index();
                if m.kind == MeldKind::Chi {
                    let min_t = m
                        .tiles
                        .iter()
                        .map(|f| f.tile_type().index())
                        .min()
                        .unwrap_or(0);
                    let role = ct.saturating_sub(min_t).min(2);
                    called_chi_pos[role][ct] = true;
                    if is_last {
                        kuikae_blocked[ct] = true;
                        if role == 0 && (min_t % 9) + 3 <= 8 {
                            kuikae_blocked[min_t + 3] = true;
                        } else if role == 2 && (min_t % 9) >= 1 {
                            kuikae_blocked[min_t - 1] = true;
                        }
                    }
                } else if m.kind == MeldKind::Pon && is_last {
                    kuikae_blocked[ct] = true;
                }
            }
        }

        let open_melds = seat
            .melds
            .iter()
            .filter(|m| m.kind != MeldKind::ClosedKan)
            .count();
        let meld_tiles_sum: f32 = meld_suits.iter().sum();
        let mut river_suits = [0f32; 4];
        for (t, &c) in count[s].iter().enumerate() {
            river_suits[(t / 9).min(3)] += f32::from(c);
        }
        let river_sum: f32 = river_suits.iter().sum();
        let since_riichi = riichi_at[s].map_or(0, |r| discards[s].saturating_sub(r));
        let other_riichi = (0..4)
            .filter(|&o| o != s && p.seats[o].riichi != RiichiState::None)
            .count();
        let recent = &before_riichi[s][before_riichi[s].len().saturating_sub(6)..];
        let recent_rate = if recent.is_empty() {
            0.0
        } else {
            recent.iter().filter(|&&d| d).count() as f32 / recent.len() as f32
        };
        let recent_fill = recent.len() as f32 / 6.0;

        let r_s = ranks[s];
        let diff_self = (i64::from(scores[s]) - i64::from(scores[0])) as f32;
        let gap_above = if r_s == 0 {
            0i64
        } else {
            (i64::from(ordered_scores[r_s - 1]) - i64::from(scores[s])).max(0)
        };
        let gap_below = if r_s == 3 {
            0i64
        } else {
            (i64::from(scores[s]) - i64::from(ordered_scores[r_s + 1])).max(0)
        };
        let gap_1st = (i64::from(ordered_scores[0]) - i64::from(scores[s])).max(0);
        let gap_4th = (i64::from(scores[s]) - i64::from(ordered_scores[3])).max(0);

        oc[seat.riichi.index()] = 1.0;
        oc[3] = seat.melds.len() as f32 / 4.0;
        oc[4] = open_melds as f32 / 4.0;
        oc[5] = discards[s] as f32 / 24.0;
        oc[6] = f32::from(seat.concealed_slots) / 13.0;
        oc[7] = since_riichi as f32 / 24.0;
        oc[8] = (streak[s].min(8) as f32) / 8.0;
        oc[9] = flag(dealer == s);
        oc[10] = other_riichi as f32 / 3.0;
        oc[11] = flag(meld_honours);
        oc[12] = flag(riichi_tsumogiri[s]);
        oc[13] = recent_rate;
        oc[14] = recent_fill;
        oc[15] = ((i64::from(scores[s]) - 25_000) as f32 / 30_000.0).clamp(-2.0, 2.5);
        oc[16] = (diff_self / 25_000.0).clamp(-2.0, 2.0);
        oc[17] = (diff_self / 4_000.0).tanh();
        oc[18 + r_s] = 1.0;
        oc[22] = (gap_above as f32 / 20_000.0).clamp(0.0, 2.0);
        oc[23] = (((gap_above - i64::from(pot_bonus)).max(0) as f32) / 4_000.0).tanh();
        oc[24] = (gap_below as f32 / 20_000.0).clamp(0.0, 2.0);
        oc[25] = (gap_below as f32 / 4_000.0).tanh();
        oc[26] = (gap_1st as f32 / 25_000.0).clamp(0.0, 2.0);
        oc[27] = (gap_4th as f32 / 25_000.0).clamp(0.0, 2.0);
        oc[28] = flag(is_all_last && dealer == s && r_s == 0);
        oc[29] = meld_red5[s].iter().filter(|&&v| v).count() as f32 / 3.0;
        oc[30] = river_red5[s].iter().filter(|&&v| v).count() as f32 / 3.0;
        oc[31] = (f32::from(meld_visible_dora[s]) / 8.0).min(2.0);
        oc[32] = first_meld_global[s].map_or(0.0, |g| g as f32 / 70.0);
        oc[33] = last_meld_global[s].map_or(0.0, |g| g as f32 / 70.0);
        oc[34] = discards_since_last_meld[s] as f32 / 24.0;
        oc[35] = (post_last_meld_streak[s].min(8) as f32) / 8.0;

        let seat_wind_tile = 27 + seat.wind.index();
        let safe = |t: usize| count[s][t] > 0 || passed_after_riichi[s][t];

        for t in 0..34 {
            let suit = (t / 9).min(3);
            tiles.push(flag(t < 27));
            let mut rank = [0f32; 9];
            if t < 27 {
                rank[t % 9] = 1.0;
            }
            tiles.extend_from_slice(&rank);
            tiles.push(flag((27..31).contains(&t)));
            tiles.push(flag(t >= 31));
            tiles.push(flag(t == seat_wind_tile));
            tiles.push(flag(t == round_wind_tile));
            tiles.push(f32::from(dora[t]) / 4.0);

            tiles.push(f32::from(unseen[t]) / 4.0);
            tiles.push(flag(unseen[t] == 0));
            tiles.push(flag(unseen[t] == 1));
            for d in [-2, -1, 1, 2] {
                tiles.push(near(t, d).map_or(0.0, |n| f32::from(unseen[n]) / 4.0));
            }
            let pub_vis = 4u8
                .saturating_sub(unseen[t])
                .saturating_sub(own_hand_cnt[t]);
            tiles.push(f32::from(own_hand_cnt[t]) / 4.0);
            tiles.push(f32::from(pub_vis) / 4.0);
            tiles.push(f32::from(dora_ind[t]) / 4.0);

            tiles.push(f32::from(count[s][t]) / 4.0);
            tiles.push(flag(hand_cut[s][t]));
            tiles.push(flag(draw_cut[s][t]));
            tiles.push(earliest_personal[s][t].map_or(0.0, |i| (i + 1) as f32 / 24.0));
            tiles.push(flag(earliest_personal[s][t].is_some_and(|i| i < 6)));
            tiles.push(latest_personal[s][t].map_or(0.0, |i| (i + 1) as f32 / 24.0));
            tiles.push(earliest_global[s][t].map_or(0.0, |i| (i + 1) as f32 / 70.0));
            tiles.push(latest_global[s][t].map_or(0.0, |i| (i + 1) as f32 / 70.0));
            tiles.push(flag(after_own_riichi[s][t]));
            tiles.push(flag(passed_after_riichi[s][t]));
            tiles.push(flag(since_last[s][t]));
            tiles.push(flag(passed_hand_chg[s][t]));
            tiles.push(flag(riichi_at[s].is_some() && passed_pre_riichi[s][t]));
            tiles.push(flag(before_first_meld[s][t]));
            tiles.push(flag(after_first_meld[s][t]));
            tiles.push(flag(after_last_meld[s][t]));
            let others: u16 = (0..4)
                .filter(|&o| o != s)
                .map(|o| u16::from(count[o][t]))
                .sum();
            tiles.push(f32::from(others) / 4.0);
            let partners = [near(t, -3), near(t, 3)];
            for n in partners {
                tiles.push(flag(n.is_some_and(safe)));
            }
            let existing = partners.iter().flatten().count();
            let hits = partners.iter().flatten().filter(|&&n| safe(n)).count();
            tiles.push(flag(t < 27 && hits == existing));
            tiles.push(flag(hits > 0 && hits < existing));

            for d in [-2, -1, 1, 2] {
                tiles.push(flag(near(t, d).is_some_and(|n| count[s][n] > 0)));
            }

            fill_offset(&mut tiles, t, riichi_tile[s]);
            fill_offset(&mut tiles, t, last_hand[s]);
            fill_offset(&mut tiles, t, last_meld_discard[s]);

            tiles.push(f32::from(melded_total[t]) / 4.0);
            for kind_counts in &melded_kind {
                tiles.push(f32::from(kind_counts[t]) / 4.0);
            }
            tiles.push(if meld_tiles_sum > 0.0 {
                meld_suits[suit] / meld_tiles_sum
            } else {
                0.0
            });
            tiles.push(if river_sum > 0.0 {
                river_suits[suit] / river_sum
            } else {
                0.0
            });
            tiles.push(f32::from(visible_melds[t]) / 4.0);
            tiles.push(f32::from(called_in_meld[t]) / 4.0);
            tiles.push(f32::from(consumed_in_meld[t]) / 4.0);
            for pos_flags in &called_chi_pos {
                tiles.push(flag(pos_flags[t]));
            }
            tiles.push(flag(kuikae_blocked[t]));

            let red_suit = match t {
                4 => Some(0usize),
                13 => Some(1usize),
                22 => Some(2usize),
                _ => None,
            };
            if let Some(su) = red_suit {
                let other_vis_r5 = ind_red5[su]
                    || (0..4).any(|o| o != s && (meld_red5[o][su] || unclaimed_river_red5[o][su]));
                tiles.push(f32::from(unknown_red_u8[su]));
                tiles.push(flag(own_hand_red5[su]));
                tiles.push(flag(meld_red5[s][su]));
                tiles.push(flag(river_red5[s][su]));
                tiles.push(flag(river_red5_hand[s][su]));
                tiles.push(flag(other_vis_r5));
            } else {
                tiles.extend_from_slice(&[0.0; 6]);
            }
        }
    }

    require(
        tiles.len() == 3 * 34 * TILE_V6_DIM,
        "V6 opponent tile schema dimension mismatch",
    )?;
    let boundary = p.events.len().saturating_sub(window);
    let prefix_summary = summarize_prefix(&p.events[..boundary], p.history_complete);
    let events = p.events[boundary..].iter().map(event_payload_v6).collect();
    Ok(DefenseFeaturesV6 {
        tiles,
        global_ctx,
        opp_ctx,
        events,
        prefix_summary,
        unknown_red: unknown_red_u8.map(|v| v != 0),
        opp_hist: p.opp_hist(),
        candidates: p.candidates.clone(),
        window,
    })
}
