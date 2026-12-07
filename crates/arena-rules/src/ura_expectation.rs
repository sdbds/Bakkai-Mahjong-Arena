//! Exact analytical Ura-dora expectation integration (`UraDistribution` + `UraExpectation`),
//! ported from `Epsilon`.
//!
//! When a kyoku ends in a riichi win (single Tsumo/Ron or Double-Ron), instead of using a
//! single noisy realization of the hidden ura-dora indicators, we compute the **exact
//! multivariate hypergeometric distribution** over all `(k_1, k_2)` ura-dora hit counts
//! conditioned on the round-end unseen tile pool (unseen live + dead wall including the
//! revealed ura indicators, excluding unrevealed future kan-dora? — all unseen tiles outside
//! hands/melds/discards/revealed omote indicators are exchangeable!).
//!
//! Distinct `(scores_after, ended_hanchan, next_macro)` settlement groups are merged so
//! Python's `MacroGRPNet` evaluates each distinct outcome only once.

use arena_lut::score::calculate_score;

use crate::agari_order::{
    derive_init_east, rank_with_init_east, win_finishes_hanchan_for_rule_kyoku,
};
use crate::agari_order::SettlementRule;
use arena_lut::lut::dora_next_kind;

const TILES: usize = 34;

/// Compact kyoku-boundary macro state (bakaze, kyoku, honba, kyotaku, oya, 4P scores).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KyokuMacroState {
    pub bakaze_idx: u8,
    pub kyoku: u8,
    pub honba: u32,
    pub kyotaku: u32,
    pub oya: u8,
    pub scores: [i32; 4],
}

pub const MAX_URA_INDICATORS: usize = 5;
pub const MAX_URA_HITS: usize = 20;

/// Exact integer binomial table `C(n, k)` for `n <= 136, k <= 5` (stored as `f64`, exact up to `2^53`).
fn binom_f64(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    if k == 0 || k == n {
        return 1.0;
    }
    let k = k.min(n - k);
    let mut num = 1.0f64;
    let mut den = 1.0f64;
    for i in 0..k {
        num *= (n - i) as f64;
        den *= (i + 1) as f64;
    }
    num / den
}

/// Exact single-winner hypergeometric distribution over total ura-dora hits `k in 0..=max_k`.
pub fn ura_distribution_single(
    unseen_pool34: &[u8; TILES],
    winner_owned34: &[u8; TILES],
    draws: usize,
) -> Vec<f64> {
    if draws == 0 {
        return vec![1.0];
    }
    let draws = draws.min(MAX_URA_INDICATORS);
    let mut grouped = [0usize; 5];
    let mut total = 0usize;
    for ind_kind in 0..TILES {
        let tiles = unseen_pool34[ind_kind] as usize;
        if tiles > 0 {
            let v = (winner_owned34[dora_next_kind(ind_kind as u8)] as usize).min(4);
            grouped[v] += tiles;
            total += tiles;
        }
    }
    if total < draws {
        return vec![1.0];
    }
    let max_k = 4 * draws;
    let mut ways = [[0.0f64; 21]; 6];
    ways[0][0] = 1.0;
    for (v, &tiles) in grouped.iter().enumerate() {
        if tiles == 0 {
            continue;
        }
        for d in (1..=draws).rev() {
            let most = d.min(tiles);
            for j in 1..=most {
                let c_tj = binom_f64(tiles, j);
                let shift = j * v;
                for k in shift..=max_k {
                    let prev = ways[d - j][k - shift];
                    if prev != 0.0 {
                        ways[d][k] += prev * c_tj;
                    }
                }
            }
        }
    }
    let denom = binom_f64(total, draws);
    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
    let mut probs: Vec<f64> = ways[draws][..=max_k].iter().map(|&w| w * inv).collect();
    while probs.len() > 1 && *probs.last().unwrap_or(&0.0) == 0.0 {
        probs.pop();
    }
    probs
}

/// Exact joint double-winner hypergeometric distribution over `(k1, k2)` ura hits.
/// Returns flattened `(max_k1 + 1, max_k2 + 1)` row-major matrix and `(max_k1, max_k2)`.
pub fn ura_distribution_double(
    unseen_pool34: &[u8; TILES],
    owned1: &[u8; TILES],
    owned2: &[u8; TILES],
    draws: usize,
) -> (Vec<f64>, usize, usize) {
    if draws == 0 {
        return (vec![1.0], 0, 0);
    }
    let draws = draws.min(MAX_URA_INDICATORS);
    let mut grouped = [0usize; 25];
    let mut total = 0usize;
    for ind_kind in 0..TILES {
        let tiles = unseen_pool34[ind_kind] as usize;
        if tiles > 0 {
            let dora = dora_next_kind(ind_kind as u8);
            let v1 = (owned1[dora] as usize).min(4);
            let v2 = (owned2[dora] as usize).min(4);
            grouped[v1 * 5 + v2] += tiles;
            total += tiles;
        }
    }
    if total < draws {
        return (vec![1.0], 0, 0);
    }
    let max_k = 4 * draws;
    let stride = max_k + 1;
    let mut ways = [[0.0f64; 441]; 6];
    ways[0][0] = 1.0;

    for v1 in 0..5 {
        for v2 in 0..5 {
            let tiles = grouped[v1 * 5 + v2];
            if tiles == 0 {
                continue;
            }
            for d in (1..=draws).rev() {
                let most = d.min(tiles);
                for j in 1..=most {
                    let c_tj = binom_f64(tiles, j);
                    let s1 = j * v1;
                    let s2 = j * v2;
                    for k1 in s1..=max_k {
                        let dst_row = k1 * stride;
                        let src_row = (k1 - s1) * stride;
                        for k2 in s2..=max_k {
                            let prev = ways[d - j][src_row + (k2 - s2)];
                            if prev != 0.0 {
                                ways[d][dst_row + k2] += prev * c_tj;
                            }
                        }
                    }
                }
            }
        }
    }
    let denom = binom_f64(total, draws);
    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
    let mut max_k1 = 0usize;
    let mut max_k2 = 0usize;
    for k1 in 0..=max_k {
        for k2 in 0..=max_k {
            if ways[draws][k1 * stride + k2] > 0.0 {
                max_k1 = max_k1.max(k1);
                max_k2 = max_k2.max(k2);
            }
        }
    }
    let out_stride = max_k2 + 1;
    let mut probs = vec![0.0f64; (max_k1 + 1) * out_stride];
    for k1 in 0..=max_k1 {
        for k2 in 0..=max_k2 {
            probs[k1 * out_stride + k2] = ways[draws][k1 * stride + k2] * inv;
        }
    }
    (probs, max_k1, max_k2)
}

/// One merged post-settlement outcome group under exact ura-dora integration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UraOutcomeGroup {
    pub prob: f64,
    pub ended_hanchan: bool,
    pub end_macro: KyokuMacroState,
    pub final_scores: [i32; 4],
    pub final_ranks: [u8; 4],
    pub hero_score_delta: i32,
    pub hero_dealin_pts: i32,
}

/// Winner metadata at round end before ura-dora is applied.
#[derive(Clone, Copy, Debug)]
pub struct RiichiWinnerInfo {
    pub seat: usize,
    pub han_no_ura: u8,
    pub fu: u8,
    pub is_yakuman: bool,
    pub yakuman_mult: u8,
    pub ura_eligible: bool,
    pub owned34: [u8; TILES],
    /// Optional Tenhou Yakuman Pao (責任払い) responsible seat (`0..4`), if applicable.
    pub pao_seat: Option<usize>,
}

/// Round-end context for exact ura-dora expectation settlement.
#[derive(Clone, Debug)]
pub struct UraRoundEndContext {
    pub start_macro: KyokuMacroState,
    /// Pre-settlement live scores (after all `reach_accepted` 1000-pt deposits in this hand).
    pub pre_settle_scores: [i32; 4],
    pub pre_settle_kyotaku: u32,
    pub hero_seat: usize,
    pub is_tsumo: bool,
    /// Discarder seat (`0..4`) when `is_tsumo == false`.
    pub loser: usize,
    /// Winners ordered by Tenhou atamahane (counter-clockwise from `loser`, so `winners[0]`
    /// receives honba and kyotaku in double-ron). Length 1 or 2.
    pub winners: Vec<RiichiWinnerInfo>,
    pub ura_draws: usize,
    /// All tiles unseen at round end (remaining live wall + dead wall including ura slots,
    /// excluding revealed omote dora, all 4 hands, all melds, all discards).
    pub unseen_pool34: [u8; TILES],
}

fn settle_winner_pay(
    w: &RiichiWinnerInfo,
    extra_ura: u8,
    is_oya: bool,
    is_tsumo: bool,
    honba_for_winner: u32,
) -> (i32, i32, i32) {
    if w.is_yakuman {
        let mult = i32::from(w.yakuman_mult.max(1));
        if is_oya {
            (
                48_000 * mult + 300 * honba_for_winner as i32,
                0,
                16_000 * mult + 100 * honba_for_winner as i32,
            )
        } else {
            (
                32_000 * mult + 300 * honba_for_winner as i32,
                16_000 * mult + 100 * honba_for_winner as i32,
                8_000 * mult + 100 * honba_for_winner as i32,
            )
        }
    } else {
        // NOTE: `ura_expectation.rs` models Tenhou 4P RL settlement (`SettlementRule::standard_rank()`:
        // no kiriage mangan, Kazoe yakuman at 13 han, Tobi & West round enabled, Chicha tiebreak).
        let eff_han = w.han_no_ura.saturating_add(extra_ura).min(13);
        let sc = calculate_score(eff_han, w.fu, is_oya, is_tsumo, honba_for_winner, 4);
        (
            sc.pay_ron as i32,
            sc.pay_tsumo_oya as i32,
            sc.pay_tsumo_ko as i32,
        )
    }
}

fn build_group_outcome(ctx: &UraRoundEndContext, ura_hits: &[u8]) -> (bool, KyokuMacroState, [i32; 4], [u8; 4], i32, i32) {
    let mut scores = ctx.pre_settle_scores;
    let oya = ctx.start_macro.oya as usize;
    let mut hero_dealin_pts = 0i32;

    for (idx, w) in ctx.winners.iter().enumerate() {
        let extra_ura = if w.ura_eligible && !w.is_yakuman {
            ura_hits[idx]
        } else {
            0
        };
        // In Tenhou double-ron, only the atamahane winner (`idx == 0`) gets honba & kyotaku.
        let honba_w = if idx == 0 { ctx.start_macro.honba } else { 0 };
        let kyotaku_w = if idx == 0 {
            ctx.pre_settle_kyotaku as i32 * 1000
        } else {
            0
        };
        let is_oya = w.seat == oya;
        let (pay_ron, pay_oya, pay_ko) =
            settle_winner_pay(w, extra_ura, is_oya, ctx.is_tsumo, honba_w);
        if ctx.is_tsumo {
            if w.is_yakuman
                && let Some(pao) = w.pao_seat
                && pao < 4
                && pao != w.seat
            {
                // Tenhou Yakuman Tsumo Pao: responsible player pays full Ron equivalent + honba.
                scores[pao] -= pay_ron;
                scores[w.seat] += pay_ron + kyotaku_w;
            } else {
                for other in 0..4 {
                    if other == w.seat {
                        continue;
                    }
                    let pay = if is_oya {
                        pay_ko
                    } else if other == oya {
                        pay_oya
                    } else {
                        pay_ko
                    };
                    scores[other] -= pay;
                    scores[w.seat] += pay;
                }
                scores[w.seat] += kyotaku_w;
            }
        } else if w.is_yakuman
            && let Some(pao) = w.pao_seat
            && pao < 4
            && pao != w.seat
            && pao != ctx.loser
        {
            // Tenhou Yakuman Ron Pao: base yakuman split 50/50 between discarder & pao seat,
            // pao seat pays full honba (`300 * honba_w`) per Tenhou / arena-engine settlement.
            let honba_pts = 300 * honba_w as i32;
            let base_ron = pay_ron - honba_pts;
            let half = base_ron / 2;
            let pao_pay = half + honba_pts;
            let loser_pay = base_ron - half;
            scores[ctx.loser] -= loser_pay;
            scores[pao] -= pao_pay;
            scores[w.seat] += pay_ron + kyotaku_w;
            if ctx.loser == ctx.hero_seat {
                hero_dealin_pts += loser_pay;
            } else if pao == ctx.hero_seat {
                hero_dealin_pts += pao_pay;
            }
        } else {
            scores[ctx.loser] -= pay_ron;
            scores[w.seat] += pay_ron + kyotaku_w;
            if ctx.loser == ctx.hero_seat {
                hero_dealin_pts += pay_ron;
            }
        }
    }

    let is_renchan = ctx.winners.iter().any(|w| w.seat == oya);
    let init_east = derive_init_east(oya, ctx.start_macro.kyoku);
    let ended = win_finishes_hanchan_for_rule_kyoku(
        ctx.start_macro.bakaze_idx,
        ctx.start_macro.kyoku,
        oya,
        is_renchan,
        &scores,
        &SettlementRule::standard_rank(),
    );
    let ranks: [u8; 4] = std::array::from_fn(|s| rank_with_init_east(&scores, s, init_east) as u8);

    let (next_bakaze, next_kyoku, next_honba, next_oya) = if ended {
        (
            ctx.start_macro.bakaze_idx,
            ctx.start_macro.kyoku,
            ctx.start_macro.honba,
            ctx.start_macro.oya,
        )
    } else if is_renchan {
        (
            ctx.start_macro.bakaze_idx,
            ctx.start_macro.kyoku,
            ctx.start_macro.honba + 1,
            ctx.start_macro.oya,
        )
    } else {
        let no = ((oya + 1) % 4) as u8;
        let (nb, nk) = if ctx.start_macro.kyoku >= 4 {
            (ctx.start_macro.bakaze_idx + 1, 1)
        } else {
            (ctx.start_macro.bakaze_idx, ctx.start_macro.kyoku + 1)
        };
        (nb, nk, 0, no)
    };
    let end_macro = KyokuMacroState {
        bakaze_idx: next_bakaze,
        kyoku: next_kyoku,
        honba: next_honba,
        kyotaku: 0, // Winner claimed all riichi sticks.
        oya: next_oya,
        scores,
    };
    let hero_delta = scores[ctx.hero_seat] - ctx.start_macro.scores[ctx.hero_seat];
    (ended, end_macro, scores, ranks, hero_delta, hero_dealin_pts)
}

/// Compute exact merged [`UraOutcomeGroup`]s for a round ending in 1 or 2 wins.
///
/// Returns `None` if no winner is ura-eligible (non-yakuman riichi) or `ura_draws == 0`,
/// signalling callers to keep the realized outcome unchanged.
pub fn compute_ura_outcome_groups(ctx: &UraRoundEndContext) -> Option<Vec<UraOutcomeGroup>> {
    if ctx.ura_draws == 0 || ctx.winners.is_empty() || ctx.winners.len() > 2 {
        return None;
    }
    let varying: Vec<usize> = ctx
        .winners
        .iter()
        .enumerate()
        .filter(|(_, w)| w.ura_eligible && !w.is_yakuman && w.han_no_ura < 13)
        .map(|(i, _)| i)
        .collect();
    if varying.is_empty() {
        return None;
    }

    let mut groups: Vec<UraOutcomeGroup> = Vec::new();
    let mut push_or_merge = |prob: f64, ura_hits: &[u8]| {
        if prob <= 0.0 {
            return;
        }
        let (ended, end_macro, final_scores, final_ranks, hero_score_delta, hero_dealin_pts) =
            build_group_outcome(ctx, ura_hits);
        if let Some(existing) = groups.iter_mut().find(|g| {
            g.ended_hanchan == ended
                && g.final_scores == final_scores
                && g.end_macro == end_macro
                && g.hero_dealin_pts == hero_dealin_pts
        }) {
            existing.prob += prob;
        } else {
            groups.push(UraOutcomeGroup {
                prob,
                ended_hanchan: ended,
                end_macro,
                final_scores,
                final_ranks,
                hero_score_delta,
                hero_dealin_pts,
            });
        }
    };

    if varying.len() == 1 {
        let v_idx = varying[0];
        let dist = ura_distribution_single(
            &ctx.unseen_pool34,
            &ctx.winners[v_idx].owned34,
            ctx.ura_draws,
        );
        let mut hits = vec![0u8; ctx.winners.len()];
        for (k, &p) in dist.iter().enumerate() {
            hits[v_idx] = k as u8;
            push_or_merge(p, &hits);
        }
    } else {
        let (dist, max_k1, max_k2) = ura_distribution_double(
            &ctx.unseen_pool34,
            &ctx.winners[0].owned34,
            &ctx.winners[1].owned34,
            ctx.ura_draws,
        );
        let stride = max_k2 + 1;
        for k1 in 0..=max_k1 {
            for k2 in 0..=max_k2 {
                let p = dist[k1 * stride + k2];
                if p > 0.0 {
                    push_or_merge(p, &[k1 as u8, k2 as u8]);
                }
            }
        }
    }

    if groups.is_empty() {
        None
    } else {
        Some(groups)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_ura_distribution_matches_exact_hypergeometric() {
        // Pool has 10 unseen tiles: 4 tiles give +2 ura, 6 tiles give 0 ura.
        // Drawing 2 indicators without replacement:
        // P(0 hits) = C(6,2)/C(10,2) = 15/45 = 1/3
        // P(2 hits) = C(4,1)*C(6,1)/45 = 24/45 = 8/15
        // P(4 hits) = C(4,2)/45 = 6/45 = 2/15
        let mut pool = [0u8; TILES];
        pool[0] = 4; // 1m -> dora is 2m (kind 1)
        pool[10] = 4;
        pool[11] = 2;
        let mut owned = [0u8; TILES];
        owned[1] = 2; // 2 copies of 2m
        let dist = ura_distribution_single(&pool, &owned, 2);
        assert_eq!(dist.len(), 5);
        assert!((dist[0] - 15.0 / 45.0).abs() < 1e-12);
        assert!(dist[1].abs() < 1e-12);
        assert!((dist[2] - 24.0 / 45.0).abs() < 1e-12);
        assert!(dist[3].abs() < 1e-12);
        assert!((dist[4] - 6.0 / 45.0).abs() < 1e-12);
        assert!((dist.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn double_ura_distribution_marginals_match_single() {
        let mut pool = [2u8; TILES];
        pool[0] = 3;
        pool[1] = 3;
        let mut owned1 = [0u8; TILES];
        owned1[1] = 3;
        owned1[2] = 1;
        let mut owned2 = [0u8; TILES];
        owned2[2] = 2;
        owned2[3] = 2;

        let (joint, mk1, mk2) = ura_distribution_double(&pool, &owned1, &owned2, 2);
        let m1_exact = ura_distribution_single(&pool, &owned1, 2);
        let m2_exact = ura_distribution_single(&pool, &owned2, 2);

        let stride = mk2 + 1;
        let mut total = 0.0;
        for k1 in 0..=mk1 {
            let s1: f64 = (0..=mk2).map(|k2| joint[k1 * stride + k2]).sum();
            total += s1;
            let expected = m1_exact.get(k1).copied().unwrap_or(0.0);
            assert!((s1 - expected).abs() < 1e-12, "k1={k1}: {s1} vs {expected}");
        }
        for k2 in 0..=mk2 {
            let s2: f64 = (0..=mk1).map(|k1| joint[k1 * stride + k2]).sum();
            let expected = m2_exact.get(k2).copied().unwrap_or(0.0);
            assert!((s2 - expected).abs() < 1e-12, "k2={k2}: {s2} vs {expected}");
        }
        assert!((total - 1.0).abs() < 1e-12);
    }

    #[test]
    fn outcome_groups_merge_identical_mangan_tiers() {
        // 4 han 40 fu = Mangan (8000); 5 han = Mangan (8000); 6 han = Haneman (12000).
        let mut pool = [2u8; TILES];
        pool[0] = 4; // indicator 1m -> 2m
        let mut owned = [0u8; TILES];
        owned[1] = 2; // 2 copies of 2m -> 0 or 2 ura hits on 1 draw
        let ctx = UraRoundEndContext {
            start_macro: KyokuMacroState {
                bakaze_idx: 0,
                kyoku: 1,
                honba: 0,
                kyotaku: 0,
                oya: 0,
                scores: [25_000; 4],
            },
            pre_settle_scores: [25_000, 24_000, 25_000, 25_000],
            pre_settle_kyotaku: 1,
            hero_seat: 1,
            is_tsumo: false,
            loser: 2,
            winners: vec![RiichiWinnerInfo {
                seat: 1,
                han_no_ura: 4,
                fu: 40,
                is_yakuman: false,
                yakuman_mult: 1,
                ura_eligible: true,
                owned34: owned,
                pao_seat: None,
            }],
            ura_draws: 1,
            unseen_pool34: pool,
        };
        let groups = compute_ura_outcome_groups(&ctx).unwrap();
        assert_eq!(groups.len(), 2); // 0 ura -> 8000, 2 ura -> 12000
        let sum_p: f64 = groups.iter().map(|g| g.prob).sum();
        assert!((sum_p - 1.0).abs() < 1e-12);
    }

    #[test]
    fn p3_4_yakuman_pao_tsumo_and_ron_settlement_matches_tenhou() {
        let pool = [2u8; TILES];
        let owned = [0u8; TILES];

        // 1) Tsumo Yakuman Pao: seat 1 (ko) wins 1x Yakuman, seat 3 is Pao, 1 honba, 1 kyotaku.
        // Seat 3 pays 32000 + 300 = 32300; seat 1 gains 32300 + 1000 = 33300; seats 0 & 2 unchanged.
        let ctx_tsumo = UraRoundEndContext {
            start_macro: KyokuMacroState {
                bakaze_idx: 0,
                kyoku: 1,
                honba: 1,
                kyotaku: 1,
                oya: 0,
                scores: [25_000; 4],
            },
            pre_settle_scores: [25_000, 24_000, 25_000, 25_000],
            pre_settle_kyotaku: 1,
            hero_seat: 3,
            is_tsumo: true,
            loser: 1,
            winners: vec![RiichiWinnerInfo {
                seat: 1,
                han_no_ura: 13,
                fu: 30,
                is_yakuman: true,
                yakuman_mult: 1,
                ura_eligible: false,
                owned34: owned,
                pao_seat: Some(3),
            }],
            ura_draws: 1,
            unseen_pool34: pool,
        };
        let (_ended, end_macro_t, scores_t, _ranks_t, _delta_t, _di_t) =
            build_group_outcome(&ctx_tsumo, &[0]);
        assert_eq!(scores_t, [25_000, 57_300, 25_000, -7_300]);
        assert_eq!(end_macro_t.scores, [25_000, 57_300, 25_000, -7_300]);

        // 2) Double-Ron where winner 0 (seat 1, ko) wins 1x Yakuman off seat 2 with seat 3 as Pao
        //    (2 honba, 0 kyotaku), and winner 1 (seat 0, oya) wins Riichi 4-han 30-fu off seat 2.
        //    Per Tenhou / arena-engine:
        //    - Winner 0 (atamahane, gets honba): pao (seat 3) pays 16000 + 600 = 16600,
        //      discarder (seat 2) pays 16000, winner 0 (seat 1) gains 32600.
        //    - Winner 1 (seat 0, oya, 4-han 30-fu = 11600 at 0 ura): seat 2 pays 11600, seat 0 gains 11600.
        let mut owned0 = [0u8; TILES];
        owned0[1] = 1; // 1 copy of 2m -> 0 or 1 ura hit
        let ctx_ron = UraRoundEndContext {
            start_macro: KyokuMacroState {
                bakaze_idx: 0,
                kyoku: 1,
                honba: 2,
                kyotaku: 0,
                oya: 0,
                scores: [25_000; 4],
            },
            pre_settle_scores: [25_000; 4],
            pre_settle_kyotaku: 0,
            hero_seat: 3,
            is_tsumo: false,
            loser: 2,
            winners: vec![
                RiichiWinnerInfo {
                    seat: 1,
                    han_no_ura: 13,
                    fu: 30,
                    is_yakuman: true,
                    yakuman_mult: 1,
                    ura_eligible: false,
                    owned34: owned,
                    pao_seat: Some(3),
                },
                RiichiWinnerInfo {
                    seat: 0,
                    han_no_ura: 4,
                    fu: 30,
                    is_yakuman: false,
                    yakuman_mult: 1,
                    ura_eligible: true,
                    owned34: owned0,
                    pao_seat: None,
                },
            ],
            ura_draws: 1,
            unseen_pool34: pool,
        };
        let g_ron = compute_ura_outcome_groups(&ctx_ron).unwrap();
        // 0 ura -> seat 0 wins 11600; 1 ura -> seat 0 wins 12000 (Mangan oya)
        assert_eq!(g_ron.len(), 2);
        let g0 = g_ron.iter().find(|g| g.final_scores[0] == 36_600).unwrap();
        assert_eq!(g0.final_scores, [36_600, 57_600, -2_600, 8_400]);
        assert_eq!(g0.hero_dealin_pts, 16_600);
        let g1 = g_ron.iter().find(|g| g.final_scores[0] == 37_000).unwrap();
        assert_eq!(g1.final_scores, [37_000, 57_600, -3_000, 8_400]);
        assert_eq!(g1.hero_dealin_pts, 16_600);
    }
}
