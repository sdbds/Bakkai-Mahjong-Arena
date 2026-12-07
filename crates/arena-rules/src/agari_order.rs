//! Provable terminal win-order certification (`AgariOrder`), ported from `Epsilon`.
//!
//! Uses **only** public table observations plus the acting player's own concealed hand
//! (zero dead-wall or opponent private-hand leakage) to mathematically prove whether a
//! legal `Tsumo` or `Ron` action:
//!
//! * [`AgariOrderKind::CertTop`]: **Always** ends the half-game in 1st place across every
//!   combinatorially reachable ura-dora count `k` on the public unseen tile pool
//!   (dominates all other actions; applies to both Tsumo and Ron).
//! * [`AgariOrderKind::CertBottom`]: **Tsumo only** — **Always** ends the half-game in
//!   4th place across every reachable ura-dora count `k` (dominated by all other actions;
//!   never asserted for Ron because double-ron can bust the discarder and lift the winner
//!   above 4th).
//! * [`AgariOrderKind::CertMid`]: Always ends the half-game, but rank is intermediate,
//!   depends on ura-dora, or is a sole-Ron 4th place.
//! * [`AgariOrderKind::None`]: Does not guarantee ending the half-game (or no win legal).
//!
//! Also provides:
//! * [`clamp_scores_f32`]: exact inference-time FP32 logit/score clamping (`next_up`/`next_down`).
//! * [`project_targets_f32`]: closed-form KKT L2 projection onto the star-DAG order cone
//!   for counterfactual training labels (`OracleQ`).

#[cfg(test)]
use arena_lut::score::calculate_score;
use arena_lut::score::calculate_score_with_options;

use arena_lut::lut::dora_next_kind;

const TILES: usize = 34;

/// Minimal hanchan settlement & objective parameters for terminal rank certification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SettlementRule {
    /// `true` if `4-han 30-fu` and `3-han 60-fu` round up to Mangan (`8000 / 12000`).
    pub is_kiriage_mangan: bool,
    /// `true` if dropping `< 0` immediately ends the half-game (`Tobi`).
    pub is_tobi_enabled: bool,
    /// `true` if dealer can stop in All-Last when 1st (`Agariyame / Tenpaiyame`).
    pub is_agariyame_enabled: bool,
    /// Objective blend (`1.0` = pure ordinal rank utility, `0.0` = linear pt + uma, `0.5` = hybrid).
    pub rank_vs_pt_weight: f32,
}

impl SettlementRule {
    /// Standard ordinal-rank 4P rules (kiriage off, tobi on, agariyame on, `rank_vs_pt_weight = 1.0`).
    pub const fn standard_rank() -> Self {
        Self {
            is_kiriage_mangan: false,
            is_tobi_enabled: true,
            is_agariyame_enabled: true,
            rank_vs_pt_weight: 1.0,
        }
    }

    /// Standard 4P rules with hybrid rank/point objective (`rank_vs_pt_weight = 0.5`).
    pub const fn standard_hybrid() -> Self {
        Self {
            is_kiriage_mangan: false,
            is_tobi_enabled: true,
            is_agariyame_enabled: true,
            rank_vs_pt_weight: 0.5,
        }
    }

    /// M-League rules (kiriage on, no tobi, no agariyame, pure point objective `0.0`).
    pub const fn m_league() -> Self {
        Self {
            is_kiriage_mangan: true,
            is_tobi_enabled: false,
            is_agariyame_enabled: false,
            rank_vs_pt_weight: 0.0,
        }
    }

    #[inline]
    pub const fn is_mleague_domain(self) -> bool {
        self.is_kiriage_mangan && !self.is_tobi_enabled && !self.is_agariyame_enabled
    }
}

/// Maximum ura-dora indicators in standard 4-player Riichi Mahjong (1 initial + 4 kans).
pub const MAX_URA_INDICATORS: usize = 5;

/// Classification of a provable terminal win action.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i8)]
pub enum AgariOrderKind {
    /// Does not provably terminate the half-game (or no legal win).
    #[default]
    None = 0,
    /// Provably terminates the half-game in 1st place regardless of ura-dora (`WIN >= all`).
    CertTop = 1,
    /// Provably terminates the half-game in 4th place via Tsumo regardless of ura-dora (`all >= WIN`).
    CertBottom = -1,
    /// Provably terminates the half-game, but creates no dominance edge.
    CertMid = 2,
}

impl AgariOrderKind {
    #[inline]
    pub const fn has_edge(self) -> bool {
        matches!(self, Self::CertTop | Self::CertBottom)
    }

    #[inline]
    pub const fn is_top(self) -> bool {
        matches!(self, Self::CertTop)
    }

    /// Compact signed code for Python/shard serialization: `+1=CertTop, -1=CertBottom, 0=none/mid`.
    #[inline]
    pub const fn edge_code(self) -> i8 {
        match self {
            Self::CertTop => 1,
            Self::CertBottom => -1,
            Self::None | Self::CertMid => 0,
        }
    }
}

/// Certification result for one decision's win action.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AgariCertification {
    pub kind: AgariOrderKind,
    /// Best achievable final rank (`0..=3`), or `-1` if `None`.
    pub best_rank: i8,
    /// Worst achievable final rank (`0..=3`), or `-1` if `None`.
    pub worst_rank: i8,
    pub is_tsumo: bool,
}

impl AgariCertification {
    pub const NONE: Self = Self {
        kind: AgariOrderKind::None,
        best_rank: -1,
        worst_rank: -1,
        is_tsumo: false,
    };

    #[inline]
    pub const fn has_edge(self) -> bool {
        self.kind.has_edge()
    }
}

/// Publicly observable inputs needed to certify a legal win without private-state leakage.
#[derive(Clone, Copy, Debug)]
pub struct PublicWinCertInput {
    pub bakaze_idx: u8,
    pub kyoku: u8,
    pub oya: usize,
    pub honba: u32,
    pub kyotaku: u32,
    pub scores: [i32; 4],
    pub winner: usize,
    /// Ron discarder (`0..4`), ignored when `is_tsumo == true`.
    pub loser: usize,
    pub is_tsumo: bool,
    /// Base han **excluding** hidden ura-dora (from `HandEvaluator::calc(..., vec![], ...)`).
    pub han_no_ura: u8,
    pub fu: u8,
    /// True if hand is a yakuman (ura-dora cannot increase yakuman value).
    pub is_yakuman: bool,
    /// Stacked yakuman multiplier (`>= 1` when `is_yakuman == true`).
    pub yakuman_mult: u8,
    /// True if winner declared riichi and is eligible for ura-dora.
    pub ura_eligible: bool,
    /// Number of active dora/ura indicator pairs (`1..=5`).
    pub ura_draws: usize,
    /// Public unseen tile counts per 34-tile kind (`0..=4`), strictly excluding
    /// winner's own hand, all discards, all open/closed melds, and revealed omote dora indicators.
    pub public_pool34: [u8; TILES],
    /// Winner's total owned tile counts per 34-tile kind (`hand + melds + win_tile`),
    /// used to compute `ura_hits[indicator_kind] = winner_owned[DORA_NEXT[indicator_kind]]`.
    pub winner_owned34: [u8; TILES],
}

/// Bitmask DP returning all combinatorially reachable total ura-dora hit counts `k` (`0..=20`)
/// when drawing `draws` (`<= 5`) indicators without replacement from `public_pool34`.
///
/// Bit `k` (`(mask >> k) & 1 != 0`) is set iff `k` ura-dora hits has nonzero probability.
pub fn reachable_ura_mask(
    public_pool34: &[u8; TILES],
    winner_owned34: &[u8; TILES],
    draws: usize,
) -> u32 {
    if draws == 0 {
        return 1;
    }
    let draws = draws.min(MAX_URA_INDICATORS);
    let mut grouped = [0usize; 5];
    for ind_kind in 0..TILES {
        let tiles = public_pool34[ind_kind] as usize;
        if tiles > 0 {
            let dora_kind = dora_next_kind(ind_kind as u8);
            let v = (winner_owned34[dora_kind] as usize).min(4);
            grouped[v] += tiles;
        }
    }
    if draws == 1 {
        let mut mask = 0u32;
        for (v, &cnt) in grouped.iter().enumerate() {
            if cnt > 0 {
                mask |= 1u32 << v;
            }
        }
        return mask;
    }
    let mut reach = [0u32; MAX_URA_INDICATORS + 1];
    reach[0] = 1;
    for (v, &tiles) in grouped.iter().enumerate() {
        if tiles == 0 {
            continue;
        }
        for d in (1..=draws).rev() {
            let most = d.min(tiles);
            let mut mask = reach[d];
            for j in 1..=most {
                mask |= reach[d - j] << (j * v);
            }
            reach[d] = mask;
        }
    }
    reach[draws]
}

/// Settle a single-winner Tenhou 4P hand for `(han, fu, is_yakuman, yakuman_mult)` and return
/// post-settlement absolute scores (including honba and kyotaku).
pub fn settle_single_win_scores(
    inp: &PublicWinCertInput,
    han: u8,
    fu: u8,
    is_yakuman: bool,
    yakuman_mult: u8,
) -> [i32; 4] {
    settle_single_win_scores_for_rule(
        inp,
        han,
        fu,
        is_yakuman,
        yakuman_mult,
        &SettlementRule::standard_rank(),
    )
}

/// Rule-aware single-winner settlement honoring `is_kiriage_mangan` and M-League's no-Kazoe cap
/// (`R3-BUG-01`).
pub fn settle_single_win_scores_for_rule(
    inp: &PublicWinCertInput,
    han: u8,
    fu: u8,
    is_yakuman: bool,
    yakuman_mult: u8,
    rule: &SettlementRule,
) -> [i32; 4] {
    let mut out = inp.scores;
    let is_oya = inp.winner == inp.oya;
    let kyotaku_pts = (inp.kyotaku as i32) * 1000;

    let (pay_ron, pay_tsumo_oya, pay_tsumo_ko) = if is_yakuman {
        let mult = i32::from(yakuman_mult.max(1));
        if is_oya {
            (
                48_000 * mult + 300 * inp.honba as i32,
                0,
                16_000 * mult + 100 * inp.honba as i32,
            )
        } else {
            (
                32_000 * mult + 300 * inp.honba as i32,
                16_000 * mult + 100 * inp.honba as i32,
                8_000 * mult + 100 * inp.honba as i32,
            )
        }
    } else {
        // Tenhou caps non-yakuman han at 13 (single Kazoe Yakuman); M-League caps at 12 (Sanbaiman).
        let max_han = if rule.is_mleague_domain() { 12 } else { 13 };
        let eff_han = han.min(max_han);
        let sc = calculate_score_with_options(
            eff_han,
            fu,
            is_oya,
            inp.is_tsumo,
            inp.honba,
            4,
            rule.is_kiriage_mangan,
            100,
        );
        (
            sc.pay_ron as i32,
            sc.pay_tsumo_oya as i32,
            sc.pay_tsumo_ko as i32,
        )
    };

    if inp.is_tsumo {
        for other in 0..4 {
            if other == inp.winner {
                continue;
            }
            let pay = if is_oya {
                pay_tsumo_ko
            } else if other == inp.oya {
                pay_tsumo_oya
            } else {
                pay_tsumo_ko
            };
            out[other] -= pay;
            out[inp.winner] += pay;
        }
        out[inp.winner] += kyotaku_pts;
    } else {
        out[inp.loser] -= pay_ron;
        out[inp.winner] += pay_ron + kyotaku_pts;
    }
    out
}

/// Exact `riichienv-core` Tenhou 4P half-game (`game_mode == 2`) termination rule after a win.
///
/// Matches `riichienv-core/src/state/mod.rs::_advance_round` line-for-line:
/// 1. Any player `< 0` (tobi) ends the game immediately.
/// 2. In South-4 or West (`bakaze_idx > 1 || (bakaze_idx == 1 && oya == 3)`):
///    * Dealer win (renchan): ends iff dealer is strictly top (incl. seat tie-break) AND `>= 30_000` (agari-yame).
///    * Non-dealer win: advances round; ends iff `max_score >= 30_000` OR `next_round_wind > 2` (West-4 end).
pub fn win_finishes_hanchan(
    bakaze_idx: u8,
    oya: usize,
    winner_is_dealer: bool,
    scores_after: &[i32; 4],
) -> bool {
    win_finishes_hanchan_for_rule(
        bakaze_idx,
        oya,
        winner_is_dealer,
        scores_after,
        &SettlementRule::standard_rank(),
    )
}

/// Tenhou seat-order rank (`0..=3`) using Chicha (`init_east`) tie-breaking (`R4-BUG-01`).
#[inline]
pub fn rank_with_init_east(scores: &[i32; 4], seat: usize, init_east: usize) -> usize {
    let s = seat & 3;
    let ie = init_east & 3;
    let my_sc = scores[s];
    let my_tie = (s + 4 - ie) & 3;
    let mut rank = 0usize;
    for other in 0..4usize {
        if other == s {
            continue;
        }
        let osc = scores[other];
        let otie = (other + 4 - ie) & 3;
        if osc > my_sc || (osc == my_sc && otie < my_tie) {
            rank += 1;
        }
    }
    rank
}

#[inline]
pub fn derive_init_east(oya: usize, kyoku: u8) -> usize {
    let k = if kyoku == 0 {
        (oya & 3) + 1
    } else {
        usize::from(kyoku)
    };
    ((oya & 3) + 4 - ((k.saturating_sub(1)) & 3)) & 3
}

/// Rule-aware half-game termination check honoring `kyoku` (`1..=4`), `init_east` Chicha tie-breaking,
/// `is_tobi_enabled`, `is_agariyame_enabled`, and M-League's no-West-round South-4 termination (`R3-BUG-01`, `R4-BUG-01`).
pub fn win_finishes_hanchan_for_rule_kyoku(
    bakaze_idx: u8,
    kyoku: u8,
    oya: usize,
    winner_is_dealer: bool,
    scores_after: &[i32; 4],
    rule: &SettlementRule,
) -> bool {
    if rule.is_tobi_enabled && scores_after.iter().any(|&s| s < 0) {
        return true;
    }
    let oya_m = oya & 3;
    let kyoku_eff = if kyoku == 0 {
        (oya_m + 1) as u8
    } else {
        kyoku
    };
    let is_south4 = bakaze_idx == 1 && kyoku_eff >= 4;
    let is_all_last_or_later = bakaze_idx > 1 || is_south4;
    if rule.is_mleague_domain() {
        // M-League: ends immediately after South-4 non-dealer win; no Tobi, no Agariyame, no sudden-death West.
        return is_south4 && !winner_is_dealer;
    }
    if winner_is_dealer {
        if !is_all_last_or_later || !rule.is_agariyame_enabled {
            return false;
        }
        let dealer_score = scores_after[oya_m];
        let init_east = derive_init_east(oya_m, kyoku_eff);
        let dealer_is_top = rank_with_init_east(scores_after, oya_m, init_east) == 0;
        return dealer_is_top && dealer_score >= 30_000;
    }
    let next_round_wind = if kyoku_eff >= 4 {
        bakaze_idx.saturating_add(1)
    } else {
        bakaze_idx
    };
    let max_score = scores_after.iter().copied().max().unwrap_or(0);
    next_round_wind >= 2 && (max_score >= 30_000 || next_round_wind > 2)
}

/// Rule-aware half-game termination check (legacy wrapper assuming `init_east == 0`, `kyoku = oya + 1`).
pub fn win_finishes_hanchan_for_rule(
    bakaze_idx: u8,
    oya: usize,
    winner_is_dealer: bool,
    scores_after: &[i32; 4],
    rule: &SettlementRule,
) -> bool {
    let kyoku = ((oya & 3) + 1) as u8;
    win_finishes_hanchan_for_rule_kyoku(bakaze_idx, kyoku, oya, winner_is_dealer, scores_after, rule)
}

#[inline]
fn rank_bounds_for_rule(
    scores: &[i32; 4],
    winner: usize,
    init_east: usize,
    rule: &SettlementRule,
) -> (i8, i8) {
    if !rule.is_mleague_domain() {
        let r = rank_with_init_east(scores, winner, init_east) as i8;
        return (r, r);
    }
    // M-League shares placement uma equally among tied players:
    // sole 1st requires strictly beating all 3 opponents (`(0, 0)`), and sole 4th requires strictly
    // trailing all 3 opponents (`(3, 3)`). Tied 1st yields `(0, >=1)` and is NOT `CertTop`.
    let w = winner & 3;
    let my_sc = scores[w];
    let strictly_above = scores.iter().filter(|&&sc| sc > my_sc).count() as i8;
    let at_least = scores
        .iter()
        .enumerate()
        .filter(|&(i, &sc)| i != w && sc >= my_sc)
        .count() as i8;
    (strictly_above, at_least)
}

/// Settle scores from a precomputed `Score` result (avoids duplicate `calculate_score` calls).
///
/// NOTE: `arena_lut::score::calculate_score(..., inp.honba, 4)` already folds `honba` into
/// `sc.pay_ron`, `sc.pay_tsumo_oya`, and `sc.pay_tsumo_ko`, AND for dealer Tsumo (`is_dealer`)
/// stores each child's payment in `sc.pay_tsumo_ko` while leaving `sc.pay_tsumo_oya == honba*100`.
fn settle_from_score_result(
    inp: &PublicWinCertInput,
    is_dealer: bool,
    sc: &arena_lut::score::Score,
) -> [i32; 4] {
    let mut scores = inp.scores;
    let w = inp.winner;
    let kyotaku_pts = (inp.kyotaku as i32) * 1000;
    if inp.is_tsumo {
        let mut total_gain = kyotaku_pts;
        for seat in 0..4 {
            if seat == w {
                continue;
            }
            let pay = if is_dealer {
                sc.pay_tsumo_ko as i32
            } else if seat == inp.oya {
                sc.pay_tsumo_oya as i32
            } else {
                sc.pay_tsumo_ko as i32
            };
            scores[seat] -= pay;
            total_gain += pay;
        }
        scores[w] += total_gain;
    } else {
        let pay = sc.pay_ron as i32;
        scores[inp.loser] -= pay;
        scores[w] += pay + kyotaku_pts;
    }
    scores
}

/// Certify a legal win action strictly from public observations + own hand (Tenhou 4P default).
pub fn certify_win_from_public(inp: &PublicWinCertInput) -> AgariCertification {
    certify_win_from_public_with_rule(inp, &SettlementRule::standard_rank())
}

/// Rule-aware certification of a legal win action strictly from public observations + own hand
/// (`R3-BUG-01`: honors M-League no-Tobi / no-Agariyame / Kiriage Mangan / no-Kazoe / shared ties).
pub fn certify_win_from_public_with_rule(
    inp: &PublicWinCertInput,
    rule: &SettlementRule,
) -> AgariCertification {
    let is_dealer = inp.winner == inp.oya;
    let max_non_yakuman_han: u8 = if rule.is_mleague_domain() { 12 } else { 13 };
    let scores0 = settle_single_win_scores_for_rule(
        inp,
        inp.han_no_ura,
        inp.fu,
        inp.is_yakuman,
        inp.yakuman_mult,
        rule,
    );
    let init_east = derive_init_east(inp.oya, inp.kyoku);
    let finishes0 = win_finishes_hanchan_for_rule_kyoku(
        inp.bakaze_idx,
        inp.kyoku,
        inp.oya,
        is_dealer,
        &scores0,
        rule,
    );
    let (r0_best, r0_worst) = rank_bounds_for_rule(&scores0, inp.winner, init_east, rule);

    // R4-P1-2 fix: `CertBottom` dominance holds ONLY when terminal utility depends solely on
    // discrete placement rank (`rank_vs_pt_weight == 1.0`). Under raw-score / pt-weighted rules
    // (M-League, Meijin-sen, Tenhou Proxy), declining a 4th-place Tsumo forfeits guaranteed `+pt`.
    let allow_cert_bottom = rule.rank_vs_pt_weight >= 1.0 - 1e-6;
    let kind_of = |best: i8, worst: i8, is_tsumo: bool| -> AgariOrderKind {
        if is_tsumo && best == 0 && worst == 0 {
            AgariOrderKind::CertTop
        } else if allow_cert_bottom && is_tsumo && best == 3 && worst == 3 {
            AgariOrderKind::CertBottom
        } else {
            AgariOrderKind::CertMid
        }
    };

    if !inp.ura_eligible || inp.is_yakuman || inp.ura_draws == 0 {
        if !finishes0 {
            return AgariCertification::NONE;
        }
        return AgariCertification {
            kind: kind_of(r0_best, r0_worst, inp.is_tsumo),
            best_rank: r0_best,
            worst_rank: r0_worst,
            is_tsumo: inp.is_tsumo,
        };
    }

    // Fast path: 0-ura Tsumo already ends the game in sole 1st place; adding ura-dora can only
    // increase winner's score and decrease opponents' scores, so sole 1st & termination remain guaranteed.
    if inp.is_tsumo && finishes0 && r0_best == 0 && r0_worst == 0 {
        return AgariCertification {
            kind: AgariOrderKind::CertTop,
            best_rank: 0,
            worst_rank: 0,
            is_tsumo: true,
        };
    }

    // Fast path: already at non-yakuman cap (`13` Tenhou / `12` M-League) -> ura-dora cannot change base points.
    if inp.han_no_ura >= max_non_yakuman_han {
        if !finishes0 {
            return AgariCertification::NONE;
        }
        return AgariCertification {
            kind: kind_of(r0_best, r0_worst, inp.is_tsumo),
            best_rank: r0_best,
            worst_rank: r0_worst,
            is_tsumo: inp.is_tsumo,
        };
    }

    let pool_sum: usize = inp.public_pool34.iter().map(|&c| c as usize).sum();
    if pool_sum < inp.ura_draws {
        return AgariCertification::NONE;
    }

    let mask = reachable_ura_mask(&inp.public_pool34, &inp.winner_owned34, inp.ura_draws);
    if mask == 0 {
        return AgariCertification::NONE;
    }

    let mut best_rank = 3i8;
    let mut worst_rank = 0i8;
    let mut prev_pay: Option<(i32, i32, i32)> = None;
    let mut m = mask;
    while m != 0 {
        let k = m.trailing_zeros() as u8;
        m &= m - 1;
        let eff_han = inp.han_no_ura.saturating_add(k).min(max_non_yakuman_han);
        let sc = calculate_score_with_options(
            eff_han,
            inp.fu,
            is_dealer,
            inp.is_tsumo,
            inp.honba,
            4,
            rule.is_kiriage_mangan,
            100,
        );
        let pay_key = (
            sc.pay_ron as i32,
            sc.pay_tsumo_oya as i32,
            sc.pay_tsumo_ko as i32,
        );
        if prev_pay == Some(pay_key) {
            continue;
        }
        prev_pay = Some(pay_key);
        let scores_k = if k == 0 {
            scores0
        } else {
            settle_from_score_result(inp, is_dealer, &sc)
        };
        if !win_finishes_hanchan_for_rule_kyoku(
            inp.bakaze_idx,
            inp.kyoku,
            inp.oya,
            is_dealer,
            &scores_k,
            rule,
        ) {
            return AgariCertification::NONE;
        }
        let (rk_best, rk_worst) = rank_bounds_for_rule(&scores_k, inp.winner, init_east, rule);
        if rk_best < best_rank {
            best_rank = rk_best;
        }
        if rk_worst > worst_rank {
            worst_rank = rk_worst;
        }
    }

    AgariCertification {
        kind: kind_of(best_rank, worst_rank, inp.is_tsumo),
        best_rank,
        worst_rank,
        is_tsumo: inp.is_tsumo,
    }
}

/// Exact inference-time FP32 score clamp (`AgariOrder.clamp`):
/// * `is_top == true`: enforces `scores[win_action] >= next_up(max_{a != win, legal} scores[a])`.
/// * `is_top == false`: enforces `scores[win_action] <= next_down(min_{a != win, legal} scores[a])`.
///
/// Returns `true` iff `scores[win_action]` was modified.
pub fn clamp_scores_f32(
    scores: &mut [f32],
    legal_mask: &[bool],
    win_action: usize,
    is_top: bool,
) -> bool {
    if win_action >= scores.len() || scores.len() != legal_mask.len() || !legal_mask[win_action] {
        return false;
    }
    let mut other_count = 0usize;
    if is_top {
        let mut peak = f32::NEG_INFINITY;
        for a in 0..scores.len() {
            if a == win_action || !legal_mask[a] {
                continue;
            }
            if !scores[a].is_finite() {
                continue;
            }
            other_count += 1;
            if scores[a] > peak {
                peak = scores[a];
            }
        }
        if other_count == 0 {
            return false;
        }
        let mut bound = peak.next_up();
        if !bound.is_finite() {
            bound = peak;
        }
        if !scores[win_action].is_finite() || scores[win_action] < bound {
            scores[win_action] = bound;
            return true;
        }
        false
    } else {
        let mut floor = f32::INFINITY;
        for a in 0..scores.len() {
            if a == win_action || !legal_mask[a] {
                continue;
            }
            if !scores[a].is_finite() {
                continue;
            }
            other_count += 1;
            if scores[a] < floor {
                floor = scores[a];
            }
        }
        if other_count == 0 {
            return false;
        }
        let mut bound = floor.next_down();
        if !bound.is_finite() {
            bound = floor;
        }
        if !scores[win_action].is_finite() || scores[win_action] > bound {
            scores[win_action] = bound;
            return true;
        }
        false
    }
}

/// Closed-form KKT L2 projection onto the star-DAG order cone (`AgariOrder.project`):
/// * `is_top == true`: minimizes `||v' - v||_2^2` subject to `v'[win_action] >= v'[a]` for all measured `a`.
/// * `is_top == false`: minimizes `||v' - v||_2^2` subject to `v'[win_action] <= v'[a]` for all measured `a`.
///
/// Unmeasured (`NaN`) entries are left untouched. Returns `true` iff any entry changed.
pub fn project_targets_f32(values: &mut [f32], win_action: usize, is_top: bool) -> bool {
    if win_action >= values.len() {
        return false;
    }
    let win = values[win_action];
    if win.is_nan() || !win.is_finite() {
        return false;
    }
    let mut violators: Vec<f64> = Vec::new();
    for (a, &v) in values.iter().enumerate() {
        if a == win_action || v.is_nan() || !v.is_finite() {
            continue;
        }
        if if is_top { v > win } else { v < win } {
            violators.push(f64::from(v));
        }
    }
    if violators.is_empty() {
        return false;
    }
    violators.sort_by(|a, b| a.total_cmp(b));
    let m = violators.len();
    let mut sum = f64::from(win);
    let mut mu = sum;
    if is_top {
        for k in 1..=m {
            sum += violators[m - k];
            mu = sum / ((k + 1) as f64);
            if k == m || mu >= violators[m - k - 1] {
                break;
            }
        }
        let level = mu as f32;
        values[win_action] = level;
        for (a, v) in values.iter_mut().enumerate() {
            if a != win_action && v.is_finite() && *v > level {
                *v = level;
            }
        }
        for a in 0..values.len() {
            if a != win_action && values[a].is_finite() && values[win_action] < values[a] {
                values[win_action] = values[win_action].next_up().max(values[a]);
            }
        }
    } else {
        for k in 1..=m {
            sum += violators[k - 1];
            mu = sum / ((k + 1) as f64);
            if k == m || mu <= violators[k] {
                break;
            }
        }
        let level = mu as f32;
        values[win_action] = level;
        for (a, v) in values.iter_mut().enumerate() {
            if a != win_action && v.is_finite() && *v < level {
                *v = level;
            }
        }
        for a in 0..values.len() {
            if a != win_action && values[a].is_finite() && values[win_action] > values[a] {
                values[win_action] = values[win_action].next_down().min(values[a]);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_input() -> PublicWinCertInput {
        let mut pool = [3u8; TILES];
        pool[0] = 2;
        PublicWinCertInput {
            bakaze_idx: 1,
            kyoku: 4,
            oya: 3,
            honba: 0,
            kyotaku: 0,
            scores: [34_000, 26_000, 22_000, 18_000],
            winner: 0,
            loser: 1,
            is_tsumo: true,
            han_no_ura: 2,
            fu: 30,
            is_yakuman: false,
            yakuman_mult: 1,
            ura_eligible: false,
            ura_draws: 1,
            public_pool34: pool,
            winner_owned34: [0u8; TILES],
        }
    }

    #[test]
    fn south4_non_dealer_already_top_is_cert_top_for_tsumo_and_mid_for_ron() {
        let mut inp = base_input();
        let cert = certify_win_from_public(&inp);
        assert_eq!(cert.kind, AgariOrderKind::CertTop);
        assert_eq!(cert.best_rank, 0);
        assert_eq!(cert.worst_rank, 0);

        // Under Tenhou 4P (Sanchaho + Double-Ron), Ron must NEVER be CertTop.
        inp.is_tsumo = false;
        let cert_ron = certify_win_from_public(&inp);
        assert_eq!(cert_ron.kind, AgariOrderKind::CertMid);
    }

    #[test]
    fn south4_tsumo_always_4th_is_cert_bottom_but_ron_is_cert_mid() {
        let mut inp = base_input();
        // Seat 2 (non-dealer) is far behind in 4th with 11000; 1 han 30 fu tsumo (~1100 pts) leaves 4th even with 0 ura.
        inp.scores = [42_000, 25_000, 11_000, 22_000];
        inp.winner = 2;
        inp.han_no_ura = 1;
        inp.fu = 30;
        inp.ura_eligible = false;
        let cert_tsumo = certify_win_from_public(&inp);
        assert_eq!(cert_tsumo.kind, AgariOrderKind::CertBottom);

        // Same hand via Ron must NOT be CertBottom (double-ron can bust discarder!).
        inp.is_tsumo = false;
        inp.loser = 1;
        let cert_ron = certify_win_from_public(&inp);
        assert_eq!(cert_ron.kind, AgariOrderKind::CertMid);
    }

    #[test]
    fn ura_can_lift_4th_to_3rd_so_not_cert_bottom() {
        let mut inp = base_input();
        // Winner seat 2 has 18_000 vs seat 3 (oya) 24_000. 1 han 30 fu tsumo = 300/500 leaves 4th,
        // but 3 ura hits (mangan 2000/4000) puts seat 2 at 26_000 > seat 3 (20_000) -> 3rd!
        inp.scores = [35_000, 23_000, 18_000, 24_000];
        inp.winner = 2;
        inp.han_no_ura = 2;
        inp.fu = 30;
        inp.ura_eligible = true;
        inp.ura_draws = 1;
        // Winner holds 3 copies of 2m (kind 1), whose indicator is 1m (kind 0) which is in pool.
        inp.winner_owned34[1] = 3;
        let cert = certify_win_from_public(&inp);
        assert_eq!(cert.kind, AgariOrderKind::CertMid);
        assert_eq!(cert.best_rank, 1); // 26k > 23k-2k=21k and 24k-4k=20k -> 2nd place!
        assert_eq!(cert.worst_rank, 3);
    }

    #[test]
    fn clamp_and_star_dag_projection_are_exact() {
        let mut scores = [1.5f32, 2.0, -0.5, 0.0];
        let mask = [true, true, true, false];
        assert!(clamp_scores_f32(&mut scores, &mask, 2, true));
        assert!(scores[2] > scores[1]);

        let mut vals = [5.0f32, 3.0, 1.0, f32::NAN];
        // CertTop on index 2: 5.0 and 3.0 violate `v[2] >= v[a]`.
        // Optimal KKT solution pools {1.0, 5.0, 3.0} -> mean = 3.0!
        assert!(project_targets_f32(&mut vals, 2, true));
        assert!((vals[2] - 3.0).abs() < 1e-5);
        assert!((vals[0] - 3.0).abs() < 1e-5);
        assert!((vals[1] - 3.0).abs() < 1e-5);
        assert!(vals[3].is_nan());
    }

    #[test]
    fn clamp_scores_f32_repairs_non_finite_win_action() {
        // P2-4: NaN/Inf on the certified win action must not short-circuit clamping.
        let mut s_top = [1.0f32, 3.0, f32::NAN, 0.0];
        let mask = [true, true, true, false];
        assert!(clamp_scores_f32(&mut s_top, &mask, 2, true));
        assert!(s_top[2].is_finite() && s_top[2] > 3.0);

        let mut s_bot = [1.0f32, -2.0, f32::INFINITY, 0.0];
        assert!(clamp_scores_f32(&mut s_bot, &mask, 2, false));
        assert!(s_bot[2].is_finite() && s_bot[2] < -2.0);
    }

    #[test]
    fn settle_from_score_result_matches_single_win_for_dealer_tsumo_and_honba() {
        // Regression for P0-1: dealer Riichi Tsumo with k>=1 reachable ura AND honba > 0
        // must pay `sc.pay_tsumo_ko` per child (not 0) and must NOT double-count honba.
        let mut inp = base_input();
        inp.oya = 3;
        inp.winner = 3; // Dealer Tsumo!
        inp.honba = 3;
        inp.kyotaku = 1;
        inp.scores = [31_000, 26_000, 22_000, 20_000];
        inp.han_no_ura = 3;
        inp.fu = 30;
        inp.ura_eligible = true;
        inp.ura_draws = 1;
        inp.winner_owned34[1] = 2; // 2 copies of 2m -> k=0 (3h30f=2000 all) or k=2 (5h=4000 all)

        for k in [0u8, 2u8] {
            let eff_han = inp.han_no_ura + k;
            let sc = calculate_score(eff_han, inp.fu, true, true, inp.honba, 4);
            let fast = settle_from_score_result(&inp, true, &sc);
            let exact = settle_single_win_scores(&inp, eff_han, inp.fu, false, 1);
            assert_eq!(fast, exact, "dealer Tsumo settle mismatch at k={k} honba={}", inp.honba);
        }

        // Also verify non-dealer Ron & Tsumo with honba > 0:
        inp.winner = 2;
        inp.loser = 1;
        for is_tsumo in [true, false] {
            inp.is_tsumo = is_tsumo;
            let sc = calculate_score(5, 30, false, is_tsumo, inp.honba, 4);
            let fast = settle_from_score_result(&inp, false, &sc);
            let exact = settle_single_win_scores(&inp, 5, 30, false, 1);
            assert_eq!(fast, exact, "child settle mismatch is_tsumo={is_tsumo} honba={}", inp.honba);
        }

        // South-4 dealer (seat 3, 25_000) vs 1st (seat 0, 31_000), 2 honba, 0 kyotaku:
        // 3h30f dealer tsumo = 2000+200 all (+6600 -> 31_600 vs 28_800, 1st & >=30k -> ends!);
        // 5h dealer tsumo = 4000+200 all (+12_600 -> 37_600 vs 26_800, 1st & >=30k -> ends!).
        // Check a case where k=0 does NOT take fast path (rank0 == 1, finishes0 == true via Tobi):
        // seat 3 (dealer, 20_000) vs seat 0 (35_000), seat 1 (2_000 -> busted by 2000+200!), seat 2 (43_000).
        // At k=0 (3h30f=2200 all): scores=[32_800, -200, 40_800, 26_600] -> finishes0=true, rank=2 (3rd).
        // At k=2 (5h=4200 all): scores=[30_800, -2_200, 38_800, 32_600] -> finishes=true, rank=1 (2nd)!
        let mut d_inp = base_input();
        d_inp.oya = 3;
        d_inp.winner = 3;
        d_inp.is_tsumo = true;
        d_inp.honba = 2;
        d_inp.kyotaku = 0;
        d_inp.scores = [35_000, 2_000, 43_000, 20_000];
        d_inp.han_no_ura = 3;
        d_inp.fu = 30;
        d_inp.ura_eligible = true;
        d_inp.ura_draws = 1;
        d_inp.winner_owned34[1] = 2;
        let cert = certify_win_from_public(&d_inp);
        assert_eq!(cert.kind, AgariOrderKind::CertMid);
        assert_eq!(cert.best_rank, 1, "k=2 dealer tsumo must lift dealer from 3rd to 2nd!");
        assert_eq!(cert.worst_rank, 2);
    }

    #[test]
    fn r4_p1_2_cert_bottom_disabled_under_pt_weighted_rules() {
        let mut inp = base_input();
        // South-4 trailing 4th child with Mangan Tsumo (+8,000 pts) that still finishes sole 4th:
        inp.scores = [45_000, 30_000, 3_000, 22_000];
        inp.winner = 2;
        inp.han_no_ura = 5;
        inp.fu = 30;
        inp.ura_eligible = false;
        // Pure-rank Tenhou 7-dan (`rank_vs_pt_weight == 1.0`): CertBottom holds
        assert_eq!(
            certify_win_from_public_with_rule(&inp, &SettlementRule::standard_rank()).kind,
            AgariOrderKind::CertBottom
        );
        // Raw-score / pt-weighted rules (`rank_vs_pt_weight < 1.0`): MUST NOT emit CertBottom!
        assert_eq!(
            certify_win_from_public_with_rule(&inp, &SettlementRule::m_league()).kind,
            AgariOrderKind::CertMid
        );
        assert_eq!(
            certify_win_from_public_with_rule(&inp, &SettlementRule::standard_hybrid()).kind,
            AgariOrderKind::CertMid
        );
    }

    #[test]
    fn r4_bug_01_nonzero_init_east_south2_south4_west4_and_chicha_tiebreak() {
        // R4-BUG-01: When Chicha (`init_east`) != 0 (e.g. `init_east = 2`):
        // 1) South-2 (`bakaze_idx = 1, kyoku = 2, oya = 3`) is NOT All-Last, so 4th-place child Tsumo
        //    MUST return `AgariOrderKind::None` (previously misclassified as South-4 because `oya == 3`!).
        let mut s2 = base_input();
        s2.bakaze_idx = 1;
        s2.kyoku = 2;
        s2.oya = 3; // init_east = (3 + 4 - 1) & 3 = 2
        s2.scores = [45_000, 30_000, 3_000, 22_000];
        s2.winner = 2;
        s2.han_no_ura = 1;
        s2.fu = 30;
        let cert_s2 = certify_win_from_public_with_rule(&s2, &SettlementRule::standard_rank());
        assert_eq!(
            cert_s2.kind,
            AgariOrderKind::None,
            "R4-BUG-01: South-2 (kyoku=2, oya=3) must NOT certify All-Last!"
        );

        // 2) Real South-4 (`bakaze_idx = 1, kyoku = 4, oya = 1`, `init_east = 2`):
        //    4th-place child Tsumo with huge deficit MUST certify `CertBottom` under Tenhou 7-dan,
        //    and 1st-place child Tsumo with >=30k MUST certify `CertTop`!
        let mut s4 = base_input();
        s4.bakaze_idx = 1;
        s4.kyoku = 4;
        s4.oya = 1; // init_east = (1 + 4 - 3) & 3 = 2
        s4.scores = [45_000, 22_000, 3_000, 30_000];
        s4.winner = 2;
        s4.han_no_ura = 1;
        s4.fu = 30;
        assert_eq!(
            certify_win_from_public_with_rule(&s4, &SettlementRule::standard_rank()).kind,
            AgariOrderKind::CertBottom,
            "R4-BUG-01: real South-4 (kyoku=4, oya=1) must certify CertBottom"
        );
        s4.winner = 0; // seat 0 has 45k -> 1st & >=30k
        assert_eq!(
            certify_win_from_public_with_rule(&s4, &SettlementRule::standard_rank()).kind,
            AgariOrderKind::CertTop,
            "R4-BUG-01: real South-4 (kyoku=4, oya=1) must certify CertTop"
        );

        // 3) West-4 (`bakaze_idx = 2, kyoku = 4, oya = 1`, `init_east = 2`) where top stays < 30_000:
        //    Game ends unconditionally on West-4 non-dealer win even when top < 30k!
        let mut w4 = base_input();
        w4.bakaze_idx = 2;
        w4.kyoku = 4;
        w4.oya = 1;
        w4.scores = [27_000, 25_000, 26_000, 22_000];
        w4.winner = 0; // 1h30f tsumo (+1100 -> 28_100 < 30k, still clear 1st!)
        w4.han_no_ura = 1;
        w4.fu = 30;
        assert_eq!(
            certify_win_from_public_with_rule(&w4, &SettlementRule::standard_rank()).kind,
            AgariOrderKind::CertTop,
            "R4-BUG-01: West-4 (kyoku=4, oya=1) sub-30k non-dealer win must finish and certify CertTop"
        );

        // 4) Chicha tie-breaking (`init_east = 2`):
        //    South-4 (`kyoku = 4, oya = 1`): seat 2 (Chicha, order 0) vs seat 0 (order 2) tied at 30_000.
        //    Seat 2 Tsumo 1h30f (+1100: -300 from seat 0, -500 from oya 1, -300 from seat 3):
        //    Start: seat 0 = 31_400, seat 1 = 22_000, seat 2 = 30_000, seat 3 = 16_600 ->
        //    After seat 2 Tsumo (300/500): seat 0 = 31_100, seat 2 = 31_100 (EXACT TIE!).
        //    With `init_east = 2`, seat 2 wins the Chicha tiebreak over seat 0 -> rank 0 (`CertTop`)!
        let mut tie = base_input();
        tie.bakaze_idx = 1;
        tie.kyoku = 4;
        tie.oya = 1; // init_east = 2!
        tie.scores = [31_400, 22_000, 30_000, 16_600];
        tie.winner = 2;
        tie.han_no_ura = 1;
        tie.fu = 30;
        let cert_tie = certify_win_from_public_with_rule(&tie, &SettlementRule::standard_rank());
        assert_eq!(
            cert_tie.kind,
            AgariOrderKind::CertTop,
            "R4-BUG-01: Chicha seat=2 must win tiebreak over seat=0 when init_east=2 (got {:?})",
            cert_tie
        );
        assert_eq!(cert_tie.best_rank, 0);
        assert_eq!(cert_tie.worst_rank, 0);
    }
}
