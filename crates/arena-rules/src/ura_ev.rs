//! Exact ura-dora hypergeometric distributions and hand-close EV integration
//! for standard four-player Riichi Mahjong.

use std::collections::HashMap;

use arena_lut::lut::dora_next_kind;
use arena_lut::score::calculate_score;

use crate::rank_cert::{MatchPolicy, match_ends_on_win, seat_place_tiebreak, starting_east_seat};

/// Maximum number of dora / ura-dora indicator pairs in a standard hand (1 initial + 4 kans).
pub const MAX_INDICATOR_PAIRS: usize = 5;

/// Maximum possible ura-dora hits for one hand (`MAX_INDICATOR_PAIRS * 4`).
pub const MAX_URA_TOTAL: usize = 20;

const NUM_SEATS: usize = 4;
const MAX_COPIES_PER_KIND: usize = 4;
const BIN_COUNT: usize = MAX_COPIES_PER_KIND + 1;
const KAZOE_YAKUMAN_HAN: u8 = 13;
const DEPOSIT_STICK_POINTS: i32 = 1_000;

/// Round and score state at the boundary of a hand.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HandBoundary {
    pub round_wind: u8,
    pub hand_number: u8,
    pub repeat_counter: u32,
    pub deposit_sticks: u32,
    pub dealer_seat: u8,
    pub seat_points: [i32; 4],
}

/// Flattened row-major joint PMF over `(k1, k2)` ura-dora hits.
///
/// Dimensions are `(max_first + 1) * (max_second + 1)`, with entry `(k1, k2)`
/// stored at index `k1 * (max_second + 1) + k2`.
#[derive(Clone, Debug, PartialEq)]
pub struct JointPmf {
    pub weights: Vec<f64>,
    pub max_first: usize,
    pub max_second: usize,
}

/// Scoring descriptor for a single winning hand at hand close.
#[derive(Clone, Copy, Debug)]
pub struct HandWinner {
    pub seat: usize,
    pub base_han: u8,
    pub base_fu: u8,
    pub yakuman: bool,
    pub yakuman_factor: u8,
    pub has_ura: bool,
    pub held_kinds: [u8; 34],
    pub liability_seat: Option<usize>,
}

/// Inputs describing a winning hand close prior to revealing ura-dora indicators.
#[derive(Clone, Debug)]
pub struct HandCloseInput {
    pub opening: HandBoundary,
    pub pre_payout_points: [i32; 4],
    pub pre_payout_deposits: u32,
    pub observer_seat: usize,
    pub self_draw: bool,
    pub discard_seat: usize,
    pub winners: Vec<HandWinner>,
    pub indicator_count: usize,
    pub unseen_kinds: [u8; 34],
}

/// Post-settlement outcome branch aggregated across ura-dora counts yielding
/// identical match state and observer Ron payment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MergedBranch {
    pub probability: f64,
    pub match_finished: bool,
    pub next_boundary: HandBoundary,
    pub post_points: [i32; 4],
    pub post_places: [u8; 4],
    pub observer_net_change: i32,
    pub observer_paid_ron: i32,
}

#[derive(Clone, Copy, Debug)]
struct Payout {
    pay_ron: i32,
    pay_tsumo_oya: i32,
    pay_tsumo_ko: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct BranchKey {
    match_finished: bool,
    post_points: [i32; NUM_SEATS],
    round_wind: u8,
    hand_number: u8,
    repeat_counter: u32,
    deposit_sticks: u32,
    dealer_seat: u8,
    boundary_points: [i32; NUM_SEATS],
    observer_paid_ron: i32,
}

impl BranchKey {
    const fn from_branch(branch: &MergedBranch) -> Self {
        Self {
            match_finished: branch.match_finished,
            post_points: branch.post_points,
            round_wind: branch.next_boundary.round_wind,
            hand_number: branch.next_boundary.hand_number,
            repeat_counter: branch.next_boundary.repeat_counter,
            deposit_sticks: branch.next_boundary.deposit_sticks,
            dealer_seat: branch.next_boundary.dealer_seat,
            boundary_points: branch.next_boundary.seat_points,
            observer_paid_ron: branch.observer_paid_ron,
        }
    }
}

/// Exact binomial coefficient `C(n, k)` in `u128`.
///
/// For `n <= 34 * 255 = 8670` and `k <= 5`, intermediate products stay below
/// `2.1e18`, far within `u128::MAX`.
fn binom_u128(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut acc: u128 = 1;
    for i in 1..=k {
        // After step `i`, `acc == C(n - k + i, i)`, so each division is exact.
        acc = acc * (n - k + i) as u128 / i as u128;
    }
    acc
}

const fn is_ura_varying(winner: &HandWinner) -> bool {
    winner.has_ura && !winner.yakuman && winner.base_han < KAZOE_YAKUMAN_HAN
}

const fn head_bump_distance(seat: usize, discard_seat: usize) -> usize {
    (seat + NUM_SEATS - discard_seat) % NUM_SEATS
}

/// Computes the exact hypergeometric PMF over total ura-dora hits when drawing
/// `d = min(indicator_count, MAX_INDICATOR_PAIRS)` indicators uniformly without
/// replacement from `unseen_kinds`.
///
/// Returns `vec![1.0]` when `d == 0` or the total unseen tile count is less than `d`.
/// Trailing exact `0.0` probabilities are trimmed while preserving length `>= 1`.
pub fn single_ura_pmf(
    unseen_kinds: &[u8; 34],
    held_kinds: &[u8; 34],
    indicator_count: usize,
) -> Vec<f64> {
    let d = indicator_count.min(MAX_INDICATOR_PAIRS);
    if d == 0 {
        return vec![1.0];
    }

    let mut bins = [0usize; BIN_COUNT];
    let mut total = 0usize;
    for (kind, &unseen) in unseen_kinds.iter().enumerate() {
        let count = usize::from(unseen);
        if count == 0 {
            continue;
        }
        let dora_kind = dora_next_kind(kind as u8);
        let value = usize::from(held_kinds[dora_kind].min(MAX_COPIES_PER_KIND as u8));
        bins[value] += count;
        total += count;
    }

    if total < d {
        return vec![1.0];
    }

    let cap_sum = d * MAX_COPIES_PER_KIND;
    let mut dp = [[0u128; MAX_URA_TOTAL + 1]; MAX_INDICATOR_PAIRS + 1];
    dp[0][0] = 1;
    let mut max_drawn = 0usize;
    let mut max_sum = 0usize;

    for (value, &count) in bins.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let max_take = count.min(d);
        let mut ways = [0u128; MAX_INDICATOR_PAIRS + 1];
        for (c, slot) in ways.iter_mut().enumerate().take(max_take + 1).skip(1) {
            *slot = binom_u128(count, c);
        }

        for drawn in (0..=max_drawn).rev() {
            let limit_c = max_take.min(d - drawn);
            if limit_c == 0 {
                continue;
            }
            for sum in 0..=max_sum {
                let base = dp[drawn][sum];
                if base == 0 {
                    continue;
                }
                for (c, &w) in ways.iter().enumerate().take(limit_c + 1).skip(1) {
                    dp[drawn + c][sum + c * value] += base * w;
                }
            }
        }

        max_drawn = (max_drawn + count).min(d);
        max_sum = (max_sum + max_take * value).min(cap_sum);
    }

    let denom_f64 = binom_u128(total, d) as f64;
    let mut pmf = Vec::with_capacity(max_sum + 1);
    for &cnt in dp[d].iter().take(max_sum + 1) {
        pmf.push(cnt as f64 / denom_f64);
    }
    while pmf.len() > 1 && pmf.last().is_some_and(|&p| p == 0.0) {
        pmf.pop();
    }
    pmf
}

/// Computes the exact joint multivariate hypergeometric PMF over `(k1, k2)`
/// ura-dora hits for two winning hands when drawing
/// `d = min(indicator_count, MAX_INDICATOR_PAIRS)` indicators uniformly without
/// replacement from `unseen_kinds`.
///
/// Returns a 1x1 unit mass at `(0, 0)` when `d == 0` or total unseen `< d`.
/// The returned table is cropped tightly to `(max_first, max_second)` with nonzero probability.
pub fn double_ura_pmf(
    unseen_kinds: &[u8; 34],
    first_held: &[u8; 34],
    second_held: &[u8; 34],
    indicator_count: usize,
) -> JointPmf {
    let d = indicator_count.min(MAX_INDICATOR_PAIRS);
    if d == 0 {
        return JointPmf {
            weights: vec![1.0],
            max_first: 0,
            max_second: 0,
        };
    }

    let mut bins = [[0usize; BIN_COUNT]; BIN_COUNT];
    let mut total = 0usize;
    for (kind, &unseen) in unseen_kinds.iter().enumerate() {
        let count = usize::from(unseen);
        if count == 0 {
            continue;
        }
        let dora_kind = dora_next_kind(kind as u8);
        let v1 = usize::from(first_held[dora_kind].min(MAX_COPIES_PER_KIND as u8));
        let v2 = usize::from(second_held[dora_kind].min(MAX_COPIES_PER_KIND as u8));
        bins[v1][v2] += count;
        total += count;
    }

    if total < d {
        return JointPmf {
            weights: vec![1.0],
            max_first: 0,
            max_second: 0,
        };
    }

    let cap_sum = d * MAX_COPIES_PER_KIND;
    let stride = cap_sum + 1;
    let plane = stride * stride;
    let mut dp = vec![0u128; (d + 1) * plane];
    dp[0] = 1;

    let mut max_drawn = 0usize;
    let mut max_s1 = 0usize;
    let mut max_s2 = 0usize;

    for (v1, row) in bins.iter().enumerate() {
        for (v2, &count) in row.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let max_take = count.min(d);
            let mut ways = [0u128; MAX_INDICATOR_PAIRS + 1];
            for (c, slot) in ways.iter_mut().enumerate().take(max_take + 1).skip(1) {
                *slot = binom_u128(count, c);
            }

            for drawn in (0..=max_drawn).rev() {
                let limit_c = max_take.min(d - drawn);
                if limit_c == 0 {
                    continue;
                }
                let src_plane = drawn * plane;
                for s1 in 0..=max_s1 {
                    let src_row = src_plane + s1 * stride;
                    for s2 in 0..=max_s2 {
                        let base = dp[src_row + s2];
                        if base == 0 {
                            continue;
                        }
                        for (c, &w) in ways.iter().enumerate().take(limit_c + 1).skip(1) {
                            let dst = (drawn + c) * plane + (s1 + c * v1) * stride + (s2 + c * v2);
                            dp[dst] += base * w;
                        }
                    }
                }
            }

            max_drawn = (max_drawn + count).min(d);
            max_s1 = (max_s1 + max_take * v1).min(cap_sum);
            max_s2 = (max_s2 + max_take * v2).min(cap_sum);
        }
    }

    let denom_f64 = binom_u128(total, d) as f64;
    let final_plane = d * plane;
    let mut max_first = 0usize;
    let mut max_second = 0usize;
    for s1 in 0..=max_s1 {
        let row_off = final_plane + s1 * stride;
        for (s2, &cnt) in dp[row_off..=row_off + max_s2].iter().enumerate() {
            if cnt != 0 && (cnt as f64 / denom_f64) != 0.0 {
                max_first = max_first.max(s1);
                max_second = max_second.max(s2);
            }
        }
    }

    let cols = max_second + 1;
    let mut weights = Vec::with_capacity((max_first + 1) * cols);
    for s1 in 0..=max_first {
        let row_off = final_plane + s1 * stride;
        for &cnt in &dp[row_off..=row_off + max_second] {
            weights.push(cnt as f64 / denom_f64);
        }
    }

    JointPmf {
        weights,
        max_first,
        max_second,
    }
}

fn compute_payout(
    winner: &HandWinner,
    extra_ura: u8,
    is_dealer: bool,
    self_draw: bool,
    repeat_counter: u32,
) -> Payout {
    if winner.yakuman {
        let factor = i32::from(winner.yakuman_factor.max(1));
        let r = i32::try_from(repeat_counter).unwrap_or(i32::MAX);
        let repeat_ron = 300i32.saturating_mul(r);
        let repeat_tsumo = 100i32.saturating_mul(r);
        if is_dealer {
            Payout {
                pay_ron: 48_000i32.saturating_mul(factor).saturating_add(repeat_ron),
                pay_tsumo_oya: 0,
                pay_tsumo_ko: 16_000i32
                    .saturating_mul(factor)
                    .saturating_add(repeat_tsumo),
            }
        } else {
            Payout {
                pay_ron: 32_000i32.saturating_mul(factor).saturating_add(repeat_ron),
                pay_tsumo_oya: 16_000i32
                    .saturating_mul(factor)
                    .saturating_add(repeat_tsumo),
                pay_tsumo_ko: 8_000i32.saturating_mul(factor).saturating_add(repeat_tsumo),
            }
        }
    } else {
        let applied_ura = if winner.has_ura { extra_ura } else { 0 };
        let eff_han = winner
            .base_han
            .saturating_add(applied_ura)
            .min(KAZOE_YAKUMAN_HAN);
        let score = calculate_score(
            eff_han,
            winner.base_fu,
            is_dealer,
            self_draw,
            repeat_counter,
            NUM_SEATS as u8,
        );
        Payout {
            pay_ron: i32::try_from(score.pay_ron).unwrap_or(i32::MAX),
            pay_tsumo_oya: i32::try_from(score.pay_tsumo_oya).unwrap_or(i32::MAX),
            pay_tsumo_ko: i32::try_from(score.pay_tsumo_ko).unwrap_or(i32::MAX),
        }
    }
}

fn settle_outcome(
    input: &HandCloseInput,
    ordered: &[&HandWinner],
    extra_ura: &[u8],
    probability: f64,
    policy: &MatchPolicy,
) -> MergedBranch {
    let opening = input.opening;
    let dealer = usize::from(opening.dealer_seat);
    let mut post_points = input.pre_payout_points;
    let mut observer_paid_ron = 0i32;

    for (idx, (&winner, &ura_hits)) in ordered.iter().zip(extra_ura.iter()).enumerate() {
        let repeat_counter = if idx == 0 { opening.repeat_counter } else { 0 };
        let deposit_pts = if idx == 0 {
            i32::try_from(input.pre_payout_deposits)
                .unwrap_or(i32::MAX)
                .saturating_mul(DEPOSIT_STICK_POINTS)
        } else {
            0
        };
        let is_dealer = winner.seat == dealer;
        let payout = compute_payout(winner, ura_hits, is_dealer, input.self_draw, repeat_counter);
        let liable_seat = if winner.yakuman {
            winner
                .liability_seat
                .filter(|&p| p < NUM_SEATS && p != winner.seat)
        } else {
            None
        };

        if input.self_draw {
            if let Some(liable) = liable_seat {
                post_points[liable] = post_points[liable].saturating_sub(payout.pay_ron);
                post_points[winner.seat] = post_points[winner.seat]
                    .saturating_add(payout.pay_ron.saturating_add(deposit_pts));
            } else {
                let mut collected = 0i32;
                for (seat, pts) in post_points.iter_mut().enumerate() {
                    if seat == winner.seat {
                        continue;
                    }
                    let payment = if is_dealer {
                        payout.pay_tsumo_ko
                    } else if seat == dealer {
                        payout.pay_tsumo_oya
                    } else {
                        payout.pay_tsumo_ko
                    };
                    *pts = pts.saturating_sub(payment);
                    collected = collected.saturating_add(payment);
                }
                post_points[winner.seat] =
                    post_points[winner.seat].saturating_add(collected.saturating_add(deposit_pts));
            }
        } else if let Some(liable) = liable_seat.filter(|&p| p != input.discard_seat) {
            let repeat_i32 = i32::try_from(repeat_counter).unwrap_or(i32::MAX);
            let repeat_pts = 300i32.saturating_mul(repeat_i32);
            let base_ron = payout.pay_ron.saturating_sub(repeat_pts);
            let half = base_ron / 2;
            let liable_pay = half.saturating_add(repeat_pts);
            let discard_pay = base_ron.saturating_sub(half);
            post_points[liable] = post_points[liable].saturating_sub(liable_pay);
            post_points[input.discard_seat] =
                post_points[input.discard_seat].saturating_sub(discard_pay);
            post_points[winner.seat] =
                post_points[winner.seat].saturating_add(payout.pay_ron.saturating_add(deposit_pts));
            if input.observer_seat == input.discard_seat {
                observer_paid_ron = observer_paid_ron.saturating_add(discard_pay);
            } else if input.observer_seat == liable {
                observer_paid_ron = observer_paid_ron.saturating_add(liable_pay);
            }
        } else {
            post_points[input.discard_seat] =
                post_points[input.discard_seat].saturating_sub(payout.pay_ron);
            post_points[winner.seat] =
                post_points[winner.seat].saturating_add(payout.pay_ron.saturating_add(deposit_pts));
            if input.observer_seat == input.discard_seat {
                observer_paid_ron = observer_paid_ron.saturating_add(payout.pay_ron);
            }
        }
    }

    let dealer_repeat = ordered.iter().any(|w| w.seat == dealer);
    let match_finished = match_ends_on_win(
        opening.round_wind,
        opening.hand_number,
        dealer,
        dealer_repeat,
        &post_points,
        policy,
    );
    let init_east = starting_east_seat(dealer, opening.hand_number);
    let mut post_places = [0u8; NUM_SEATS];
    for (seat, slot) in post_places.iter_mut().enumerate() {
        *slot = seat_place_tiebreak(&post_points, seat, init_east) as u8;
    }

    let next_boundary = if match_finished {
        HandBoundary {
            round_wind: opening.round_wind,
            hand_number: opening.hand_number,
            repeat_counter: opening.repeat_counter,
            deposit_sticks: 0,
            dealer_seat: opening.dealer_seat,
            seat_points: post_points,
        }
    } else if dealer_repeat {
        HandBoundary {
            round_wind: opening.round_wind,
            hand_number: opening.hand_number,
            repeat_counter: opening.repeat_counter.saturating_add(1),
            deposit_sticks: 0,
            dealer_seat: opening.dealer_seat,
            seat_points: post_points,
        }
    } else {
        let eff_hand_number = if opening.hand_number == 0 {
            (opening.dealer_seat & 3) + 1
        } else {
            opening.hand_number
        };
        let (next_round_wind, next_hand_number) = if eff_hand_number >= 4 {
            (opening.round_wind.saturating_add(1), 1)
        } else {
            (opening.round_wind, eff_hand_number.saturating_add(1))
        };
        HandBoundary {
            round_wind: next_round_wind,
            hand_number: next_hand_number,
            repeat_counter: 0,
            deposit_sticks: 0,
            dealer_seat: ((dealer + 1) % NUM_SEATS) as u8,
            seat_points: post_points,
        }
    };

    let observer_net_change =
        post_points[input.observer_seat].saturating_sub(opening.seat_points[input.observer_seat]);

    MergedBranch {
        probability,
        match_finished,
        next_boundary,
        post_points,
        post_places,
        observer_net_change,
        observer_paid_ron,
    }
}

fn record_branch(
    branches: &mut Vec<MergedBranch>,
    index: &mut HashMap<BranchKey, usize>,
    branch: MergedBranch,
) {
    let key = BranchKey::from_branch(&branch);
    if let Some(&slot) = index.get(&key) {
        branches[slot].probability += branch.probability;
    } else {
        index.insert(key, branches.len());
        branches.push(branch);
    }
}

/// Integrates exact post-settlement outcomes over the hidden ura-dora distribution
/// for standard four-player rules (`MatchPolicy::ordinal_standard()`, non-yakuman
/// han capped at `13`).
///
/// Returns `None` if `indicator_count == 0`, `winners` is empty or has more than 2
/// entries, `self_draw` has `winners.len() != 1`, two winners share the same `seat`,
/// no winner has varying ura-dora (`has_ura && !yakuman && base_han < 13`),
/// any required seat index is out of range (`>= 4`), or no nonzero branch exists.
pub fn integrate_hand_close(input: &HandCloseInput) -> Option<Vec<MergedBranch>> {
    if input.indicator_count == 0
        || input.winners.is_empty()
        || input.winners.len() > 2
        || (input.self_draw && input.winners.len() != 1)
        || (input.winners.len() == 2 && input.winners[0].seat == input.winners[1].seat)
    {
        return None;
    }
    let dealer = usize::from(input.opening.dealer_seat);
    if dealer >= NUM_SEATS
        || input.observer_seat >= NUM_SEATS
        || (!input.self_draw && input.discard_seat >= NUM_SEATS)
        || input.winners.iter().any(|w| w.seat >= NUM_SEATS)
    {
        return None;
    }

    let policy = MatchPolicy::ordinal_standard();
    let mut branches = Vec::new();
    let mut index = HashMap::new();

    match input.winners.as_slice() {
        [only] => {
            if !is_ura_varying(only) {
                return None;
            }
            let ordered = [only];
            let pmf = single_ura_pmf(&input.unseen_kinds, &only.held_kinds, input.indicator_count);
            for (k, &prob) in pmf.iter().enumerate() {
                if prob == 0.0 {
                    continue;
                }
                let branch = settle_outcome(input, &ordered, &[k as u8], prob, &policy);
                record_branch(&mut branches, &mut index, branch);
            }
        }
        [w0, w1] => {
            let ordered = if !input.self_draw
                && head_bump_distance(w1.seat, input.discard_seat)
                    < head_bump_distance(w0.seat, input.discard_seat)
            {
                [w1, w0]
            } else {
                [w0, w1]
            };
            let v0 = is_ura_varying(ordered[0]);
            let v1 = is_ura_varying(ordered[1]);
            match (v0, v1) {
                (false, false) => return None,
                (true, false) => {
                    let pmf = single_ura_pmf(
                        &input.unseen_kinds,
                        &ordered[0].held_kinds,
                        input.indicator_count,
                    );
                    for (k0, &prob) in pmf.iter().enumerate() {
                        if prob == 0.0 {
                            continue;
                        }
                        let branch = settle_outcome(input, &ordered, &[k0 as u8, 0], prob, &policy);
                        record_branch(&mut branches, &mut index, branch);
                    }
                }
                (false, true) => {
                    let pmf = single_ura_pmf(
                        &input.unseen_kinds,
                        &ordered[1].held_kinds,
                        input.indicator_count,
                    );
                    for (k1, &prob) in pmf.iter().enumerate() {
                        if prob == 0.0 {
                            continue;
                        }
                        let branch = settle_outcome(input, &ordered, &[0, k1 as u8], prob, &policy);
                        record_branch(&mut branches, &mut index, branch);
                    }
                }
                (true, true) => {
                    let joint = double_ura_pmf(
                        &input.unseen_kinds,
                        &ordered[0].held_kinds,
                        &ordered[1].held_kinds,
                        input.indicator_count,
                    );
                    let cols = joint.max_second + 1;
                    for k0 in 0..=joint.max_first {
                        let row = k0 * cols;
                        for (k1, &prob) in joint.weights[row..row + cols].iter().enumerate() {
                            if prob == 0.0 {
                                continue;
                            }
                            let branch = settle_outcome(
                                input,
                                &ordered,
                                &[k0 as u8, k1 as u8],
                                prob,
                                &policy,
                            );
                            record_branch(&mut branches, &mut index, branch);
                        }
                    }
                }
            }
        }
        _ => return None,
    }

    if branches.is_empty() {
        None
    } else {
        Some(branches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "expected {expected:.16}, got {actual:.16} (diff {diff:.3e} > tol {tol:.3e})"
        );
    }

    fn make_winner(
        seat: usize,
        base_han: u8,
        base_fu: u8,
        has_ura: bool,
        held_kinds: [u8; 34],
    ) -> HandWinner {
        HandWinner {
            seat,
            base_han,
            base_fu,
            yakuman: false,
            yakuman_factor: 0,
            has_ura,
            held_kinds,
            liability_seat: None,
        }
    }

    fn find_branch(branches: &[MergedBranch], post_points: [i32; 4]) -> &MergedBranch {
        branches
            .iter()
            .find(|b| b.post_points == post_points)
            .unwrap_or_else(|| panic!("missing branch with post_points {post_points:?}"))
    }

    fn brute_force_single_pmf(bins: &[usize; BIN_COUNT], d: usize) -> Vec<f64> {
        let total: usize = bins.iter().sum();
        let denom = binom_u128(total, d) as f64;
        let mut counts = vec![0u128; d * MAX_COPIES_PER_KIND + 1];

        for c0 in 0..=bins[0].min(d) {
            let w0 = binom_u128(bins[0], c0);
            let rem1 = d - c0;
            for c1 in 0..=bins[1].min(rem1) {
                let w1 = w0 * binom_u128(bins[1], c1);
                let rem2 = rem1 - c1;
                for c2 in 0..=bins[2].min(rem2) {
                    let w2 = w1 * binom_u128(bins[2], c2);
                    let rem3 = rem2 - c2;
                    for c3 in 0..=bins[3].min(rem3) {
                        let c4 = rem3 - c3;
                        if c4 > bins[4] {
                            continue;
                        }
                        let ways = w2 * binom_u128(bins[3], c3) * binom_u128(bins[4], c4);
                        let hits = c1 + 2 * c2 + 3 * c3 + 4 * c4;
                        counts[hits] += ways;
                    }
                }
            }
        }

        let mut pmf: Vec<f64> = counts.into_iter().map(|c| c as f64 / denom).collect();
        while pmf.len() > 1 && pmf.last().is_some_and(|&p| p == 0.0) {
            pmf.pop();
        }
        pmf
    }

    #[test]
    fn binom_u128_identities_and_full_deck() {
        assert_eq!(binom_u128(0, 0), 1);
        assert_eq!(binom_u128(5, 0), 1);
        assert_eq!(binom_u128(5, 5), 1);
        assert_eq!(binom_u128(5, 6), 0);
        assert_eq!(binom_u128(136, 5), 359_933_112);

        for n in 0..=15 {
            for k in 0..=n {
                assert_eq!(binom_u128(n, k), binom_u128(n, n - k));
            }
        }
        for n in 1..=20 {
            for k in 1..=n {
                assert_eq!(
                    binom_u128(n, k),
                    binom_u128(n - 1, k - 1) + binom_u128(n - 1, k)
                );
            }
        }

        let max_synthetic_n = 34 * usize::from(u8::MAX);
        let expected = 8670u128 * 8669 * 8668 * 8667 * 8666 / 120;
        assert_eq!(binom_u128(max_synthetic_n, 5), expected);
    }

    #[test]
    fn single_ura_pmf_degenerate_clamping_and_trimming() {
        let empty = [0u8; 34];
        assert_eq!(single_ura_pmf(&empty, &empty, 0), vec![1.0]);
        assert_eq!(single_ura_pmf(&empty, &empty, 1), vec![1.0]);

        let mut unseen = [0u8; 34];
        unseen[0] = 2;
        let mut held = [0u8; 34];
        held[dora_next_kind(0)] = 3;
        assert_eq!(single_ura_pmf(&unseen, &held, 0), vec![1.0]);
        assert_eq!(single_ura_pmf(&unseen, &held, 3), vec![1.0]);

        // All zero held counts collapse to a single unit mass at k = 0.
        unseen[1] = 10;
        assert_eq!(single_ura_pmf(&unseen, &empty, 3), vec![1.0]);

        // Indicator count above MAX_INDICATOR_PAIRS clamps to 5 -> max total 20.
        let mut max_unseen = [0u8; 34];
        let mut max_held = [0u8; 34];
        max_unseen[0] = 4;
        max_unseen[3] = 1;
        max_held[dora_next_kind(0)] = 4;
        max_held[dora_next_kind(3)] = 4;
        let pmf_max = single_ura_pmf(&max_unseen, &max_held, 9);
        assert_eq!(pmf_max.len(), MAX_URA_TOTAL + 1);
        assert_eq!(pmf_max[MAX_URA_TOTAL], 1.0);
        assert!(pmf_max[..MAX_URA_TOTAL].iter().all(|&p| p == 0.0));

        // Held count above 4 clamps to 4 per indicator.
        let mut over_unseen = [0u8; 34];
        let mut over_held = [0u8; 34];
        over_unseen[0] = 2;
        over_held[dora_next_kind(0)] = 7;
        let pmf_over = single_ura_pmf(&over_unseen, &over_held, 2);
        assert_eq!(pmf_over.len(), 9);
        assert_eq!(pmf_over[8], 1.0);

        // Trailing zeros beyond the actual reachable maximum (6, not 8) are trimmed.
        let mut trim_unseen = [0u8; 34];
        let mut trim_held = [0u8; 34];
        trim_unseen[0] = 2;
        trim_unseen[2] = 1;
        trim_held[dora_next_kind(0)] = 2;
        trim_held[dora_next_kind(2)] = 4;
        let pmf_trim = single_ura_pmf(&trim_unseen, &trim_held, 2);
        assert_eq!(pmf_trim.len(), 7);
        assert_close(pmf_trim[4], 1.0 / 3.0, 1e-15);
        assert_close(pmf_trim[6], 2.0 / 3.0, 1e-15);
        assert_eq!(pmf_trim[0], 0.0);
        assert_eq!(pmf_trim[5], 0.0);

        // Maximum u8 unseen counts do not overflow and still sum to 1.
        let huge_unseen = [u8::MAX; 34];
        let pmf_huge = single_ura_pmf(&huge_unseen, &trim_held, 5);
        let sum_huge: f64 = pmf_huge.iter().sum();
        assert_close(sum_huge, 1.0, 1e-13);
    }

    #[test]
    fn single_ura_pmf_matches_closed_form_and_moments() {
        // Two-bin hypergeometric: 3 triplet indicators (v = 3), 7 misses (v = 0), draw 3.
        let mut unseen = [0u8; 34];
        let mut held = [0u8; 34];
        unseen[0] = 3;
        unseen[5] = 7;
        held[dora_next_kind(0)] = 3;
        let pmf = single_ura_pmf(&unseen, &held, 3);
        assert_eq!(pmf.len(), 10);
        assert_eq!(pmf[0], 35.0 / 120.0);
        assert_eq!(pmf[3], 63.0 / 120.0);
        assert_eq!(pmf[6], 21.0 / 120.0);
        assert_eq!(pmf[9], 1.0 / 120.0);
        for k in [1usize, 2, 4, 5, 7, 8] {
            assert_eq!(pmf[k], 0.0);
        }

        // Five-bin multivariate hypergeometric including terminal wrap-around (kind 8).
        let mut mv_unseen = [0u8; 34];
        let mut mv_held = [0u8; 34];
        let indicators = [
            (0usize, 0u8, 4u8),
            (1, 1, 3),
            (2, 2, 2),
            (3, 3, 4),
            (8, 4, 2),
        ];
        for (ind, copies, cnt) in indicators {
            mv_unseen[ind] = cnt;
            mv_held[dora_next_kind(ind as u8)] = copies;
        }
        mv_unseen[27] = 3;
        mv_unseen[28] = 3;
        let bins = [10usize, 3, 2, 4, 2];
        let total = 21.0f64;

        let mean_x: f64 = bins
            .iter()
            .enumerate()
            .map(|(v, &c)| (v as f64) * (c as f64))
            .sum::<f64>()
            / total;
        let var_x: f64 = bins
            .iter()
            .enumerate()
            .map(|(v, &c)| {
                let diff = (v as f64) - mean_x;
                diff * diff * (c as f64)
            })
            .sum::<f64>()
            / total;

        for d in 1..=MAX_INDICATOR_PAIRS {
            let actual = single_ura_pmf(&mv_unseen, &mv_held, d);
            let expected = brute_force_single_pmf(&bins, d);
            assert_eq!(actual.len(), expected.len());
            for (a, e) in actual.iter().zip(expected.iter()) {
                assert_eq!(*a, *e);
            }
            let sum: f64 = actual.iter().sum();
            assert_close(sum, 1.0, 1e-14);

            // Finite-population mean and variance identities (sampling without replacement).
            let d_f = d as f64;
            let sample_mean: f64 = actual
                .iter()
                .enumerate()
                .map(|(k, &p)| (k as f64) * p)
                .sum();
            let sample_var: f64 = actual
                .iter()
                .enumerate()
                .map(|(k, &p)| {
                    let diff = (k as f64) - sample_mean;
                    diff * diff * p
                })
                .sum();
            let expected_mean = d_f * mean_x;
            let expected_var = d_f * var_x * (total - d_f) / (total - 1.0);
            assert_close(sample_mean, expected_mean, 1e-13);
            assert_close(sample_var, expected_var, 1e-12);
        }
    }

    #[test]
    fn double_ura_pmf_closed_form_marginals_symmetry_and_covariance() {
        let empty = [0u8; 34];
        let deg = double_ura_pmf(&empty, &empty, &empty, 0);
        assert_eq!(
            deg,
            JointPmf {
                weights: vec![1.0],
                max_first: 0,
                max_second: 0,
            }
        );

        let mut tiny = [0u8; 34];
        tiny[0] = 2;
        assert_eq!(double_ura_pmf(&tiny, &empty, &empty, 3), deg);

        // Exact closed-form 3-indicator pool (total = 6, d = 2, C(6, 2) = 15).
        let mut small_unseen = [0u8; 34];
        let mut s_h1 = [0u8; 34];
        let mut s_h2 = [0u8; 34];
        small_unseen[0] = 2;
        small_unseen[1] = 2;
        small_unseen[2] = 2;
        s_h1[dora_next_kind(0)] = 1;
        s_h2[dora_next_kind(0)] = 2;
        s_h1[dora_next_kind(1)] = 3;
        s_h2[dora_next_kind(2)] = 1;

        let small_joint = double_ura_pmf(&small_unseen, &s_h1, &s_h2, 2);
        assert_eq!(small_joint.max_first, 6);
        assert_eq!(small_joint.max_second, 4);
        let s_cols = small_joint.max_second + 1;
        assert_eq!(small_joint.weights.len(), 7 * 5);
        assert_eq!(small_joint.weights[2 * s_cols + 4], 1.0 / 15.0);
        assert_eq!(small_joint.weights[6 * s_cols], 1.0 / 15.0);
        assert_eq!(small_joint.weights[2], 1.0 / 15.0);
        assert_eq!(small_joint.weights[4 * s_cols + 2], 4.0 / 15.0);
        assert_eq!(small_joint.weights[s_cols + 3], 4.0 / 15.0);
        assert_eq!(small_joint.weights[3 * s_cols + 1], 4.0 / 15.0);
        assert_close(small_joint.weights.iter().sum(), 1.0, 1e-14);

        // Rich multi-bin pool with shared and disjoint indicators across all d in 1..=5.
        let mut unseen = [0u8; 34];
        let mut h1 = [0u8; 34];
        let mut h2 = [0u8; 34];
        let specs = [
            (0usize, 3u8, 1u8, 2u8),
            (1, 2, 3, 1),
            (2, 2, 4, 0),
            (8, 3, 0, 3),
            (17, 1, 2, 2),
            (27, 4, 0, 0),
            (31, 2, 2, 1),
            (33, 3, 0, 0),
        ];
        let mut total_n = 0usize;
        let mut sum_x1 = 0.0f64;
        let mut sum_x2 = 0.0f64;
        let mut sum_x12 = 0.0f64;
        for (ind, cnt, v1, v2) in specs {
            unseen[ind] = cnt;
            let dora = dora_next_kind(ind as u8);
            h1[dora] = v1;
            h2[dora] = v2;
            total_n += usize::from(cnt);
            let c_f = f64::from(cnt);
            sum_x1 += c_f * f64::from(v1);
            sum_x2 += c_f * f64::from(v2);
            sum_x12 += c_f * f64::from(v1) * f64::from(v2);
        }
        let n_f = total_n as f64;
        let mu1 = sum_x1 / n_f;
        let mu2 = sum_x2 / n_f;
        let cov_pop = sum_x12 / n_f - mu1 * mu2;

        for d in 1..=MAX_INDICATOR_PAIRS {
            let joint = double_ura_pmf(&unseen, &h1, &h2, d);
            let swapped = double_ura_pmf(&unseen, &h2, &h1, d);
            let m1_expected = single_ura_pmf(&unseen, &h1, d);
            let m2_expected = single_ura_pmf(&unseen, &h2, d);

            let cols = joint.max_second + 1;
            assert_eq!(joint.weights.len(), (joint.max_first + 1) * cols);
            assert_eq!(joint.max_first + 1, m1_expected.len());
            assert_eq!(joint.max_second + 1, m2_expected.len());
            assert_eq!(swapped.max_first, joint.max_second);
            assert_eq!(swapped.max_second, joint.max_first);

            // Tight crop invariant: last row and last column both contain nonzero mass.
            assert!(
                joint.weights[joint.max_first * cols..(joint.max_first + 1) * cols]
                    .iter()
                    .any(|&p| p > 0.0)
            );
            assert!(
                (0..=joint.max_first).any(|k1| joint.weights[k1 * cols + joint.max_second] > 0.0)
            );

            let mut total_prob = 0.0f64;
            let mut m1 = vec![0.0f64; joint.max_first + 1];
            let mut m2 = vec![0.0f64; joint.max_second + 1];
            let mut e_k1 = 0.0f64;
            let mut e_k2 = 0.0f64;
            let mut e_k12 = 0.0f64;
            let sw_cols = swapped.max_second + 1;

            for (k1, (row, m1_slot)) in joint
                .weights
                .chunks_exact(cols)
                .zip(m1.iter_mut())
                .enumerate()
            {
                for (k2, (&p, m2_slot)) in row.iter().zip(m2.iter_mut()).enumerate() {
                    assert!(p >= 0.0);
                    assert_eq!(p, swapped.weights[k2 * sw_cols + k1]);
                    total_prob += p;
                    *m1_slot += p;
                    *m2_slot += p;
                    e_k1 += (k1 as f64) * p;
                    e_k2 += (k2 as f64) * p;
                    e_k12 += (k1 as f64) * (k2 as f64) * p;
                }
            }

            assert_close(total_prob, 1.0, 1e-14);
            for (a, e) in m1.iter().zip(m1_expected.iter()) {
                assert_close(*a, *e, 1e-14);
            }
            for (a, e) in m2.iter().zip(m2_expected.iter()) {
                assert_close(*a, *e, 1e-14);
            }

            // Finite-population covariance identity without replacement.
            let d_f = d as f64;
            let sample_cov = e_k12 - e_k1 * e_k2;
            let expected_cov = d_f * cov_pop * (n_f - d_f) / (n_f - 1.0);
            assert_close(sample_cov, expected_cov, 1e-12);
        }

        // Identical hands produce a strictly diagonal joint PMF matching single_ura_pmf.
        let diag = double_ura_pmf(&unseen, &h1, &h1, 3);
        let single = single_ura_pmf(&unseen, &h1, 3);
        assert_eq!(diag.max_first, diag.max_second);
        assert_eq!(diag.max_first + 1, single.len());
        let d_cols = diag.max_second + 1;
        for (k1, &single_p) in single.iter().enumerate() {
            for (k2, &p) in diag.weights[k1 * d_cols..(k1 + 1) * d_cols]
                .iter()
                .enumerate()
            {
                if k1 == k2 {
                    assert_eq!(p, single_p);
                } else {
                    assert_eq!(p, 0.0);
                }
            }
        }
    }

    #[test]
    fn integrate_hand_close_none_guards() {
        let opening = HandBoundary {
            round_wind: 0,
            hand_number: 1,
            repeat_counter: 0,
            deposit_sticks: 0,
            dealer_seat: 0,
            seat_points: [25_000; 4],
        };
        let mut unseen = [0u8; 34];
        unseen[0] = 4;
        let base_input = HandCloseInput {
            opening,
            pre_payout_points: [25_000; 4],
            pre_payout_deposits: 0,
            observer_seat: 0,
            self_draw: false,
            discard_seat: 0,
            winners: vec![make_winner(1, 2, 30, true, [0u8; 34])],
            indicator_count: 1,
            unseen_kinds: unseen,
        };

        // Zero indicators.
        let mut no_ind = base_input.clone();
        no_ind.indicator_count = 0;
        assert!(integrate_hand_close(&no_ind).is_none());

        // Empty winners.
        let mut no_win = base_input.clone();
        no_win.winners.clear();
        assert!(integrate_hand_close(&no_win).is_none());

        // Triple ron (> 2 winners).
        let mut triple = base_input.clone();
        triple.winners = vec![
            make_winner(1, 2, 30, true, [0u8; 34]),
            make_winner(2, 2, 30, true, [0u8; 34]),
            make_winner(3, 2, 30, true, [0u8; 34]),
        ];
        assert!(integrate_hand_close(&triple).is_none());

        // Non-riichi (no ura).
        let mut no_ura = base_input.clone();
        no_ura.winners[0].has_ura = false;
        assert!(integrate_hand_close(&no_ura).is_none());

        // Yakuman winner.
        let mut yakuman = base_input.clone();
        yakuman.winners[0].yakuman = true;
        yakuman.winners[0].yakuman_factor = 1;
        assert!(integrate_hand_close(&yakuman).is_none());

        // Already at kazoe-yakuman cap (base_han == 13).
        let mut capped = base_input.clone();
        capped.winners[0].base_han = 13;
        assert!(integrate_hand_close(&capped).is_none());

        // Two non-varying winners.
        let mut two_fixed = base_input.clone();
        let mut yw = make_winner(2, 13, 30, true, [0u8; 34]);
        yw.yakuman = true;
        yw.yakuman_factor = 1;
        two_fixed.winners = vec![make_winner(1, 3, 30, false, [0u8; 34]), yw];
        assert!(integrate_hand_close(&two_fixed).is_none());

        // Fewer unseen tiles than indicators yields single k = 0 branch with p = 1.0.
        let mut short_unseen = base_input;
        short_unseen.indicator_count = 3;
        short_unseen.unseen_kinds = [0u8; 34];
        short_unseen.unseen_kinds[0] = 1;
        let branches = integrate_hand_close(&short_unseen).expect("expected deterministic branch");
        assert_eq!(branches.len(), 1);
        assert_eq!(branches[0].probability, 1.0);
    }

    #[test]
    fn integrate_hand_close_merges_mangan_and_haneman_tiers() {
        let opening = HandBoundary {
            round_wind: 0,
            hand_number: 1,
            repeat_counter: 1,
            deposit_sticks: 1,
            dealer_seat: 0,
            seat_points: [25_000, 25_000, 25_000, 24_000],
        };
        let mut unseen = [0u8; 34];
        unseen[0] = 3;
        unseen[1] = 7;
        let mut held = [0u8; 34];
        held[dora_next_kind(0)] = 1;

        // Seat 1 declared riichi (-1000) and won a 4-han 40-fu Ron off seat 3.
        // k = 0 (35/120) and k = 1 (63/120) both yield Mangan (8000 + 300 = 8300).
        // k = 2 (21/120) and k = 3 (1/120) both yield Haneman (12000 + 300 = 12300).
        let input = HandCloseInput {
            opening,
            pre_payout_points: [25_000, 24_000, 25_000, 24_000],
            pre_payout_deposits: 2,
            observer_seat: 3,
            self_draw: false,
            discard_seat: 3,
            winners: vec![make_winner(1, 4, 40, true, held)],
            indicator_count: 3,
            unseen_kinds: unseen,
        };

        let branches = integrate_hand_close(&input).expect("expected merged branches");
        assert_eq!(branches.len(), 2);
        assert_close(branches.iter().map(|b| b.probability).sum(), 1.0, 1e-14);

        let init_east = starting_east_seat(0, 1);

        let mangan = find_branch(&branches, [25_000, 34_300, 25_000, 15_700]);
        assert_close(mangan.probability, 98.0 / 120.0, 1e-14);
        assert!(!mangan.match_finished);
        assert_eq!(mangan.observer_paid_ron, 8_300);
        assert_eq!(mangan.observer_net_change, -8_300);
        assert_eq!(
            mangan.next_boundary,
            HandBoundary {
                round_wind: 0,
                hand_number: 2,
                repeat_counter: 0,
                deposit_sticks: 0,
                dealer_seat: 1,
                seat_points: [25_000, 34_300, 25_000, 15_700],
            }
        );
        for (s, &place) in mangan.post_places.iter().enumerate() {
            assert_eq!(
                place,
                seat_place_tiebreak(&mangan.post_points, s, init_east) as u8
            );
        }

        let haneman = find_branch(&branches, [25_000, 38_300, 25_000, 11_700]);
        assert_close(haneman.probability, 22.0 / 120.0, 1e-14);
        assert!(!haneman.match_finished);
        assert_eq!(haneman.observer_paid_ron, 12_300);
        assert_eq!(haneman.observer_net_change, -12_300);

        // From the riichi winner's perspective, net change reflects the opening stack.
        let mut as_winner = input;
        as_winner.observer_seat = 1;
        let w_branches = integrate_hand_close(&as_winner).expect("expected merged branches");
        let w_mangan = find_branch(&w_branches, [25_000, 34_300, 25_000, 15_700]);
        assert_eq!(w_mangan.observer_paid_ron, 0);
        assert_eq!(w_mangan.observer_net_change, 9_300);
    }

    #[test]
    fn integrate_hand_close_kazoe_cap_and_dealer_tsumo_repeat() {
        let opening = HandBoundary {
            round_wind: 0,
            hand_number: 3,
            repeat_counter: 2,
            deposit_sticks: 0,
            dealer_seat: 2,
            seat_points: [40_000; 4],
        };
        let mut unseen = [0u8; 34];
        unseen[0] = 2;
        unseen[1] = 2;
        let mut held = [0u8; 34];
        held[dora_next_kind(0)] = 2;

        // Dealer wins 12-han 30-fu Tsumo; k = 2 (14 -> 13) and k = 4 (16 -> 13) merge.
        let input = HandCloseInput {
            opening,
            pre_payout_points: [40_000, 40_000, 39_000, 40_000],
            pre_payout_deposits: 1,
            observer_seat: 0,
            self_draw: true,
            discard_seat: usize::MAX,
            winners: vec![make_winner(2, 12, 30, true, held)],
            indicator_count: 2,
            unseen_kinds: unseen,
        };

        let branches = integrate_hand_close(&input).expect("expected branches");
        assert_eq!(branches.len(), 2);

        let sanbaiman = find_branch(&branches, [27_800, 27_800, 76_600, 27_800]);
        assert_close(sanbaiman.probability, 1.0 / 6.0, 1e-14);
        assert!(!sanbaiman.match_finished);
        assert_eq!(sanbaiman.observer_paid_ron, 0);
        assert_eq!(sanbaiman.observer_net_change, -12_200);
        assert_eq!(
            sanbaiman.next_boundary,
            HandBoundary {
                round_wind: 0,
                hand_number: 3,
                repeat_counter: 3,
                deposit_sticks: 0,
                dealer_seat: 2,
                seat_points: [27_800, 27_800, 76_600, 27_800],
            }
        );

        let kazoe = find_branch(&branches, [23_800, 23_800, 88_600, 23_800]);
        assert_close(kazoe.probability, 5.0 / 6.0, 1e-14);
        assert_eq!(kazoe.observer_paid_ron, 0);
        assert_eq!(kazoe.observer_net_change, -16_200);
        assert_eq!(kazoe.next_boundary.repeat_counter, 3);
        assert_eq!(kazoe.next_boundary.dealer_seat, 2);
    }

    #[test]
    fn integrate_hand_close_round_wind_wrap_and_match_finish() {
        let mut unseen = [0u8; 34];
        unseen[0] = 2;
        unseen[1] = 2;
        let mut held = [0u8; 34];
        held[dora_next_kind(0)] = 1;

        // Hand 4 non-dealer win with all scores < 30_000 advances (round_wind + 1, 1).
        let wrap_opening = HandBoundary {
            round_wind: 0,
            hand_number: 4,
            repeat_counter: 1,
            deposit_sticks: 0,
            dealer_seat: 3,
            seat_points: [20_000, 26_000, 27_000, 27_000],
        };
        let wrap_input = HandCloseInput {
            opening: wrap_opening,
            pre_payout_points: [19_000, 26_000, 27_000, 27_000],
            pre_payout_deposits: 1,
            observer_seat: 0,
            self_draw: false,
            discard_seat: 2,
            winners: vec![make_winner(0, 2, 30, true, held)],
            indicator_count: 1,
            unseen_kinds: unseen,
        };
        let wrap_branches = integrate_hand_close(&wrap_input).expect("expected branches");
        assert_eq!(wrap_branches.len(), 2);
        for branch in &wrap_branches {
            assert!(!branch.match_finished);
            assert_eq!(branch.next_boundary.round_wind, 1);
            assert_eq!(branch.next_boundary.hand_number, 1);
            assert_eq!(branch.next_boundary.dealer_seat, 0);
            assert_eq!(branch.next_boundary.repeat_counter, 0);
            assert_eq!(branch.next_boundary.deposit_sticks, 0);
        }

        // Terminal hand: match_finished preserves opening (round_wind, hand_number, repeat, dealer).
        let policy = MatchPolicy::ordinal_standard();
        let finish_points_low = [48_600, 20_000, 11_400, 20_000];
        let final_wind = [1u8, 2, 3, 0, 28, 29]
            .into_iter()
            .find(|&rw| match_ends_on_win(rw, 4, 3, false, &finish_points_low, &policy))
            .expect("standard policy must terminate on a final-round child win above 30k");

        let mut held2 = [0u8; 34];
        held2[dora_next_kind(0)] = 2;
        let finish_opening = HandBoundary {
            round_wind: final_wind,
            hand_number: 4,
            repeat_counter: 2,
            deposit_sticks: 0,
            dealer_seat: 3,
            seat_points: [40_000, 20_000, 20_000, 20_000],
        };
        let finish_input = HandCloseInput {
            opening: finish_opening,
            pre_payout_points: [39_000, 20_000, 20_000, 20_000],
            pre_payout_deposits: 1,
            observer_seat: 0,
            self_draw: false,
            discard_seat: 2,
            winners: vec![make_winner(0, 4, 40, true, held2)],
            indicator_count: 1,
            unseen_kinds: unseen,
        };
        let finish_branches = integrate_hand_close(&finish_input).expect("expected branches");
        assert_eq!(finish_branches.len(), 2);
        for branch in &finish_branches {
            assert!(branch.match_finished);
            assert_eq!(branch.next_boundary.round_wind, final_wind);
            assert_eq!(branch.next_boundary.hand_number, 4);
            assert_eq!(branch.next_boundary.repeat_counter, 2);
            assert_eq!(branch.next_boundary.dealer_seat, 3);
            assert_eq!(branch.next_boundary.deposit_sticks, 0);
            assert_eq!(branch.next_boundary.seat_points, branch.post_points);
        }
    }

    #[test]
    fn integrate_hand_close_double_ron_head_bump_and_ron_yakuman_liability() {
        let opening = HandBoundary {
            round_wind: 0,
            hand_number: 2,
            repeat_counter: 2,
            deposit_sticks: 2,
            dealer_seat: 1,
            seat_points: [50_000; 4],
        };
        let mut unseen = [0u8; 34];
        unseen[0] = 2;
        unseen[1] = 2;
        let mut held0 = [0u8; 34];
        held0[dora_next_kind(0)] = 2;

        // Discarder is seat 2. Pass winners in seat order [0, 3]; head-bump counter-clockwise
        // from seat 2 gives priority to seat 3 (distance 1) over seat 0 (distance 2).
        let w_ura = make_winner(0, 4, 40, true, held0);
        let w_yakuman = HandWinner {
            seat: 3,
            base_han: 13,
            base_fu: 30,
            yakuman: true,
            yakuman_factor: 0, // Must default to factor 1.
            has_ura: false,
            held_kinds: [0u8; 34],
            liability_seat: Some(1),
        };

        let input = HandCloseInput {
            opening,
            pre_payout_points: [49_000, 50_000, 50_000, 50_000],
            pre_payout_deposits: 3,
            observer_seat: 2,
            self_draw: false,
            discard_seat: 2,
            winners: vec![w_ura, w_yakuman],
            indicator_count: 1,
            unseen_kinds: unseen,
        };

        // Seat 3 collects yakuman (32_000 + 600 honba + 3_000 deposits = +35_600).
        // Liability splits 32_000 50/50: liable seat 1 pays 16_000 + 600 = 16_600,
        // discarder seat 2 pays 16_000.
        // Seat 0 collects 0 honba, 0 deposits: 8_000 (k = 0) or 12_000 (k = 2) from seat 2.
        let branches = integrate_hand_close(&input).expect("expected branches");
        assert_eq!(branches.len(), 2);

        let b_low = find_branch(&branches, [57_000, 33_400, 26_000, 85_600]);
        assert_close(b_low.probability, 0.5, 1e-15);
        assert_eq!(b_low.observer_paid_ron, 24_000);
        assert_eq!(b_low.observer_net_change, -24_000);
        assert_eq!(b_low.next_boundary.dealer_seat, 2);
        assert_eq!(b_low.next_boundary.hand_number, 3);
        assert_eq!(b_low.next_boundary.repeat_counter, 0);

        let b_high = find_branch(&branches, [61_000, 33_400, 22_000, 85_600]);
        assert_close(b_high.probability, 0.5, 1e-15);
        assert_eq!(b_high.observer_paid_ron, 28_000);
        assert_eq!(b_high.observer_net_change, -28_000);

        // From the liable seat's perspective, observer_paid_ron equals half + repeat bonus.
        let mut as_liable = input.clone();
        as_liable.observer_seat = 1;
        let l_branches = integrate_hand_close(&as_liable).expect("expected branches");
        for branch in &l_branches {
            assert_eq!(branch.observer_paid_ron, 16_600);
            assert_eq!(branch.observer_net_change, -16_600);
        }

        // If liable seat IS the discarder, discarder pays the full yakuman + repeat bonus.
        let mut self_pao = input.clone();
        self_pao.winners[1].liability_seat = Some(2);
        let sp_branches = integrate_hand_close(&self_pao).expect("expected branches");
        let sp_low = find_branch(&sp_branches, [57_000, 50_000, 9_400, 85_600]);
        assert_eq!(sp_low.observer_paid_ron, 40_600);

        // Liable seat can also be the second Ron winner simultaneously.
        let mut pao_on_other_winner = input;
        pao_on_other_winner.winners[1].liability_seat = Some(0);
        pao_on_other_winner.observer_seat = 0;
        let pow_branches = integrate_hand_close(&pao_on_other_winner).expect("expected branches");
        let pow_low = find_branch(&pow_branches, [40_400, 50_000, 26_000, 85_600]);
        assert_eq!(pow_low.observer_paid_ron, 16_600);
        assert_eq!(pow_low.observer_net_change, -9_600);
        assert_eq!(pow_low.post_points.iter().sum::<i32>(), 202_000);
    }

    #[test]
    fn integrate_hand_close_double_ron_both_varying_merges_and_dealer_repeats() {
        let opening = HandBoundary {
            round_wind: 0,
            hand_number: 3,
            repeat_counter: 1,
            deposit_sticks: 0,
            dealer_seat: 2,
            seat_points: [60_000; 4],
        };
        let mut unseen = [0u8; 34];
        unseen[0] = 2;
        unseen[1] = 2;
        unseen[2] = 2;
        let mut held1 = [0u8; 34];
        let mut held2 = [0u8; 34];
        held1[dora_next_kind(0)] = 1;
        held2[dora_next_kind(1)] = 1;

        // Seat 1 (idx 0, child) gets 300 honba + 2000 deposits; seat 2 (idx 1, dealer) gets 0
        // honba/deposits, yet dealer_repeat is true because seat 2 is among the winners.
        // Outcomes (0,0),(1,0),(0,1),(1,1) merge into Mangan + Mangan with probability 13/15.
        let input = HandCloseInput {
            opening,
            pre_payout_points: [60_000, 59_000, 59_000, 60_000],
            pre_payout_deposits: 2,
            observer_seat: 0,
            self_draw: false,
            discard_seat: 0,
            winners: vec![
                make_winner(1, 4, 40, true, held1),
                make_winner(2, 4, 40, true, held2),
            ],
            indicator_count: 2,
            unseen_kinds: unseen,
        };

        let branches = integrate_hand_close(&input).expect("expected merged branches");
        assert_eq!(branches.len(), 3);
        assert_close(branches.iter().map(|b| b.probability).sum(), 1.0, 1e-14);

        let mm = find_branch(&branches, [39_700, 69_300, 71_000, 60_000]);
        assert_close(mm.probability, 13.0 / 15.0, 1e-14);
        assert_eq!(mm.observer_paid_ron, 20_300);

        let hm = find_branch(&branches, [35_700, 73_300, 71_000, 60_000]);
        assert_close(hm.probability, 1.0 / 15.0, 1e-14);
        assert_eq!(hm.observer_paid_ron, 24_300);

        let mh = find_branch(&branches, [33_700, 69_300, 77_000, 60_000]);
        assert_close(mh.probability, 1.0 / 15.0, 1e-14);
        assert_eq!(mh.observer_paid_ron, 26_300);

        for branch in &branches {
            assert!(!branch.match_finished);
            assert_eq!(branch.next_boundary.dealer_seat, 2);
            assert_eq!(branch.next_boundary.repeat_counter, 2);
            assert_eq!(branch.next_boundary.deposit_sticks, 0);
            assert_eq!(branch.post_points.iter().sum::<i32>(), 240_000);
        }
    }

    #[test]
    fn yakuman_tsumo_liability_full_payment_and_fallbacks() {
        let policy = MatchPolicy::ordinal_standard();

        // Non-dealer single yakuman Tsumo with liability on seat 1: pays full 32_600.
        let child_opening = HandBoundary {
            round_wind: 0,
            hand_number: 1,
            repeat_counter: 2,
            deposit_sticks: 1,
            dealer_seat: 0,
            seat_points: [50_000; 4],
        };
        let child_yakuman = HandWinner {
            seat: 2,
            base_han: 13,
            base_fu: 30,
            yakuman: true,
            yakuman_factor: 1,
            has_ura: false,
            held_kinds: [0u8; 34],
            liability_seat: Some(1),
        };
        let child_input = HandCloseInput {
            opening: child_opening,
            pre_payout_points: [50_000; 4],
            pre_payout_deposits: 1,
            observer_seat: 1,
            self_draw: true,
            discard_seat: usize::MAX,
            winners: vec![child_yakuman],
            indicator_count: 1,
            unseen_kinds: [0u8; 34],
        };
        assert!(integrate_hand_close(&child_input).is_none());

        let settled_child = settle_outcome(&child_input, &[&child_yakuman], &[0], 1.0, &policy);
        assert_eq!(settled_child.post_points, [50_000, 17_400, 83_600, 50_000]);
        assert_eq!(settled_child.observer_paid_ron, 0);
        assert_eq!(settled_child.observer_net_change, -32_600);

        // Invalid liability seat (self or >= 4) falls back to normal yakuman Tsumo split.
        for bad_liable in [Some(2), Some(4)] {
            let mut fallback_w = child_yakuman;
            fallback_w.liability_seat = bad_liable;
            let mut fallback_in = child_input.clone();
            fallback_in.pre_payout_deposits = 0;
            fallback_in.winners = vec![fallback_w];
            let settled = settle_outcome(&fallback_in, &[&fallback_w], &[0], 1.0, &policy);
            assert_eq!(settled.post_points, [33_800, 41_800, 82_600, 41_800]);
        }

        // Dealer double yakuman Tsumo with liability on seat 3: pays full 96_300.
        let dealer_opening = HandBoundary {
            round_wind: 0,
            hand_number: 1,
            repeat_counter: 1,
            deposit_sticks: 0,
            dealer_seat: 0,
            seat_points: [100_000; 4],
        };
        let dealer_yakuman = HandWinner {
            seat: 0,
            base_han: 26,
            base_fu: 30,
            yakuman: true,
            yakuman_factor: 2,
            has_ura: false,
            held_kinds: [0u8; 34],
            liability_seat: Some(3),
        };
        let dealer_input = HandCloseInput {
            opening: dealer_opening,
            pre_payout_points: [100_000; 4],
            pre_payout_deposits: 0,
            observer_seat: 3,
            self_draw: true,
            discard_seat: usize::MAX,
            winners: vec![dealer_yakuman],
            indicator_count: 1,
            unseen_kinds: [0u8; 34],
        };
        let settled_dealer = settle_outcome(&dealer_input, &[&dealer_yakuman], &[0], 1.0, &policy);
        assert_eq!(
            settled_dealer.post_points,
            [196_300, 100_000, 100_000, 3_700]
        );
        assert_eq!(settled_dealer.observer_paid_ron, 0);
        assert_eq!(settled_dealer.observer_net_change, -96_300);

        // Dealer double yakuman Ron liability: 96_000 split 48_000 / 48_000 + 300 on liable seat.
        let mut dealer_ron = dealer_input;
        dealer_ron.self_draw = false;
        dealer_ron.discard_seat = 1;
        let settled_ron = settle_outcome(&dealer_ron, &[&dealer_yakuman], &[0], 1.0, &policy);
        assert_eq!(settled_ron.post_points, [196_300, 52_000, 100_000, 51_700]);
        assert_eq!(settled_ron.observer_paid_ron, 48_300);

        // Impossible multi-winner self-draw and duplicate winner seats must return None.
        let mut unseen = [0u8; 34];
        unseen[0] = 2;
        unseen[1] = 2;
        let mut held3 = [0u8; 34];
        held3[dora_next_kind(0)] = 2;
        let combined = HandCloseInput {
            opening: child_opening,
            pre_payout_points: [50_000; 4],
            pre_payout_deposits: 1,
            observer_seat: 1,
            self_draw: true,
            discard_seat: usize::MAX,
            winners: vec![child_yakuman, make_winner(3, 4, 40, true, held3)],
            indicator_count: 1,
            unseen_kinds: unseen,
        };
        assert!(integrate_hand_close(&combined).is_none());

        let mut dup_ron = combined.clone();
        dup_ron.self_draw = false;
        dup_ron.discard_seat = 1;
        dup_ron.winners[1].seat = dup_ron.winners[0].seat;
        assert!(integrate_hand_close(&dup_ron).is_none());

        // Single-winner self-draw yakuman liability paired through settle_outcome matches
        // direct settlement, while a single varying self-draw integrates cleanly into 2 branches.
        let mut single_tsumo = combined;
        single_tsumo.winners = vec![make_winner(3, 4, 40, true, held3)];
        let c_branches = integrate_hand_close(&single_tsumo).expect("expected branches");
        assert_eq!(c_branches.len(), 2);
        assert_close(c_branches[0].probability, 0.5, 1e-15);
        assert_close(c_branches[1].probability, 0.5, 1e-15);
        assert_eq!(c_branches[0].observer_paid_ron, 0);
        assert_eq!(c_branches[1].observer_paid_ron, 0);
    }
}
