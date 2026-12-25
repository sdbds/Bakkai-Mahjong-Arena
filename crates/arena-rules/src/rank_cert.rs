//! Terminal placement dominance certification for four-player Riichi Mahjong.
//!
//! Certifies whether declaring a single win guarantees first or last place across
//! every feasible ura-dora outcome under public information, and provides exact
//! logit-margin enforcement and Euclidean star-isotonic projection helpers.

use arena_lut::lut::{dora_next_kind, dora_next_kind_sanma};
use arena_lut::score::{Score, calculate_score_with_options};

/// Number of distinct tile kinds in standard Riichi Mahjong (9m, 9p, 9s, 7z).
pub const TILE_KINDS: usize = 34;

/// Maximum number of dora / ura-dora indicator pairs in a four-player hand.
pub const MAX_INDICATOR_PAIRS: usize = 5;

/// Number of seats in three-player Sanma.
pub const SANMA_NUM_SEATS: usize = 3;
/// Target return / endgame score line in standard Tenhou three-player Sanma.
pub const SANMA_TARGET_RETURN_POINTS: i32 = 40_000;

const NUM_SEATS: usize = 4;
const NUM_PLAYERS_U8: u8 = 4;
const SANMA_NUM_PLAYERS_U8: u8 = 3;
const SANMA_NORTH_KIND: usize = 30;
const HONBA_UNIT: u32 = 100;
const RIICHI_DEPOSIT_POINTS: i32 = 1_000;
const TARGET_RETURN_POINTS: i32 = 30_000;
const MAX_COPIES_PER_KIND: u8 = 4;
const MAX_HAN_STANDARD: u8 = 13;
const MAX_HAN_LEAGUE: u8 = 12;
const ORDINAL_PURE_EPS: f32 = 1e-6;

/// Match-level scoring, termination, and objective rules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchPolicy {
    pub round_up_mangan: bool,
    pub bust_ends_match: bool,
    pub dealer_top_stop: bool,
    pub ordinal_weight: f32,
}

impl MatchPolicy {
    /// Standard four-player rules with pure ordinal placement objective.
    pub const fn ordinal_standard() -> Self {
        Self {
            round_up_mangan: false,
            bust_ends_match: true,
            dealer_top_stop: true,
            ordinal_weight: 1.0,
        }
    }

    /// Standard four-player rules with blended placement and point objective.
    pub const fn blended_standard() -> Self {
        Self {
            round_up_mangan: false,
            bust_ends_match: true,
            dealer_top_stop: true,
            ordinal_weight: 0.5,
        }
    }

    /// Point-weighted league rules (kiriage mangan, no bust-out, no dealer top-stop,
    /// shared ties, no sudden-death West round, no counted yakuman).
    pub const fn point_league() -> Self {
        Self {
            round_up_mangan: true,
            bust_ends_match: false,
            dealer_top_stop: false,
            ordinal_weight: 0.0,
        }
    }

    /// Returns `true` when equal final scores split placement instead of breaking ties
    /// by initial seating order.
    pub const fn uses_shared_ties(self) -> bool {
        self.round_up_mangan && !self.bust_ends_match && !self.dealer_top_stop
    }
}

/// Explicit three-player Sanma match-level rules (decoupled from the 4P M-League heuristic).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SanmaMatchPolicy {
    pub round_up_mangan: bool,
    pub bust_ends_match: bool,
    pub dealer_top_stop: bool,
    pub west_extension: bool,
    pub shared_ties: bool,
    pub kazoe_yakuman: bool,
    pub is_tonpuu: bool,
    pub target_return_points: i32,
    pub honba_per_payer: u32,
    pub ordinal_weight: f32,
}

impl SanmaMatchPolicy {
    /// Standard Tenhou Sanma Hanchan (`35k/40k`, 200-pt honba = 100/payer, Tobi, Agariyame, West extension, pure ordinal).
    pub const fn tenhou_ordinal() -> Self {
        Self {
            round_up_mangan: false,
            bust_ends_match: true,
            dealer_top_stop: true,
            west_extension: true,
            shared_ties: false,
            kazoe_yakuman: true,
            is_tonpuu: false,
            target_return_points: SANMA_TARGET_RETURN_POINTS,
            honba_per_payer: HONBA_UNIT,
            ordinal_weight: 1.0,
        }
    }

    /// Standard Tenhou Sanma Hanchan with blended proxy Pt objective (`ordinal_weight = 0.5`).
    pub const fn tenhou_proxy() -> Self {
        Self {
            ordinal_weight: 0.5,
            ..Self::tenhou_ordinal()
        }
    }

    /// Standard Mahjong Soul Sanma Hanchan (`35k/40k`, 200-pt honba, Tobi, Agariyame, West extension).
    pub const fn mjsoul_ordinal() -> Self {
        Self::tenhou_ordinal()
    }

    /// Convert a legacy 4P `MatchPolicy` into a Sanma policy without triggering the 4P M-League
    /// West-round short-circuit bug.
    pub const fn from_match_policy(policy: &MatchPolicy) -> Self {
        let shared = policy.uses_shared_ties();
        Self {
            round_up_mangan: policy.round_up_mangan,
            bust_ends_match: policy.bust_ends_match,
            dealer_top_stop: policy.dealer_top_stop,
            west_extension: !shared,
            shared_ties: shared,
            kazoe_yakuman: !shared,
            is_tonpuu: false,
            target_return_points: SANMA_TARGET_RETURN_POINTS,
            honba_per_payer: HONBA_UNIT,
            ordinal_weight: policy.ordinal_weight,
        }
    }

    #[inline]
    pub const fn max_non_yakuman_han(self) -> u8 {
        if self.kazoe_yakuman {
            MAX_HAN_STANDARD
        } else {
            MAX_HAN_LEAGUE
        }
    }
}

/// Certification status for a candidate winning declaration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i8)]
pub enum TerminalDominance {
    #[default]
    Uncertified = 0,
    GuaranteedFirst = 1,
    GuaranteedLast = -1,
    TerminalUndominated = 2,
}

impl TerminalDominance {
    /// Returns `true` for strictly dominant terminal classifications
    /// (`GuaranteedFirst` or `GuaranteedLast`).
    pub const fn is_dominant(self) -> bool {
        matches!(self, Self::GuaranteedFirst | Self::GuaranteedLast)
    }

    /// Returns `true` iff the win strictly guarantees sole first place.
    pub const fn is_guaranteed_first(self) -> bool {
        matches!(self, Self::GuaranteedFirst)
    }

    /// Returns `+1` for `GuaranteedFirst`, `-1` for `GuaranteedLast`, and `0` otherwise.
    pub const fn signed_signal(self) -> i8 {
        match self {
            Self::GuaranteedFirst => 1,
            Self::GuaranteedLast => -1,
            Self::Uncertified | Self::TerminalUndominated => 0,
        }
    }
}

/// Exact certified terminal placement interval and dominance tag for a candidate win.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankCertificate {
    pub dominance: TerminalDominance,
    pub min_place: i8,
    pub max_place: i8,
    pub self_draw: bool,
}

impl RankCertificate {
    /// Sentinel value indicating termination or ura-dora feasibility could not be certified.
    pub const UNCERTIFIED: Self = Self {
        dominance: TerminalDominance::Uncertified,
        min_place: -1,
        max_place: -1,
        self_draw: false,
    };

    /// Returns `true` iff `self.dominance` is `GuaranteedFirst` or `GuaranteedLast`.
    pub const fn is_dominant(self) -> bool {
        self.dominance.is_dominant()
    }
}

/// Public state and winning-hand parameters required to evaluate terminal dominance.
#[derive(Clone, Copy, Debug)]
pub struct WinQuery {
    pub round_wind: u8,
    pub hand_number: u8,
    pub dealer_seat: usize,
    pub repeat_counter: u32,
    pub deposit_sticks: u32,
    pub seat_points: [i32; 4],
    pub winning_seat: usize,
    pub discard_seat: usize,
    pub self_draw: bool,
    pub base_han: u8,
    pub base_fu: u8,
    pub yakuman: bool,
    pub yakuman_factor: u8,
    pub has_ura: bool,
    pub indicator_count: usize,
    pub unseen_kinds: [u8; TILE_KINDS],
    pub winner_kinds: [u8; TILE_KINDS],
}

#[inline]
const fn effective_hand_number(dealer_seat: usize, hand_number: u8) -> u8 {
    if hand_number == 0 {
        ((dealer_seat & 3) as u8) + 1
    } else {
        hand_number
    }
}

#[inline]
const fn max_non_yakuman_han(policy: &MatchPolicy) -> u8 {
    if policy.uses_shared_ties() {
        MAX_HAN_LEAGUE
    } else {
        MAX_HAN_STANDARD
    }
}

#[inline]
fn u32_to_i32_sat(value: u32) -> i32 {
    i32::try_from(value).unwrap_or(i32::MAX)
}

/// Recovers the seat index (`0..=3`) that started the match as initial East.
///
/// `hand_number` is 1-based (`1..=4`); `0` is treated as legacy shorthand for
/// `(dealer_seat % 4) + 1`.
pub fn starting_east_seat(dealer_seat: usize, hand_number: u8) -> usize {
    let dealer = dealer_seat & 3;
    let eff_hand = usize::from(effective_hand_number(dealer, hand_number));
    (dealer + NUM_SEATS - ((eff_hand - 1) & 3)) & 3
}

/// Returns the `0..=3` placement (`0` = 1st) of `seat` with clockwise distance from
/// `starting_east` breaking equal-score ties.
pub fn seat_place_tiebreak(seat_points: &[i32; 4], seat: usize, starting_east: usize) -> usize {
    let target = seat & 3;
    let origin = starting_east & 3;
    let target_score = seat_points[target];
    let target_order = (target + NUM_SEATS - origin) & 3;

    let mut better = 0usize;
    for (other, &other_score) in seat_points.iter().enumerate() {
        if other == target {
            continue;
        }
        let other_order = (other + NUM_SEATS - origin) & 3;
        if other_score > target_score || (other_score == target_score && other_order < target_order)
        {
            better += 1;
        }
    }
    better
}

/// Computes an exact `u32` bitmask of feasible total ura-dora hit counts (`0..=20`)
/// when drawing `min(indicator_count, MAX_INDICATOR_PAIRS)` indicators without
/// replacement from `unseen_kinds`.
///
/// Returns `1` when `indicator_count == 0`, and `0` when fewer unseen tiles exist than
/// required draws.
pub fn feasible_ura_bitset(
    unseen_kinds: &[u8; TILE_KINDS],
    winner_kinds: &[u8; TILE_KINDS],
    indicator_count: usize,
) -> u32 {
    if indicator_count == 0 {
        return 1;
    }

    let draws = indicator_count.min(MAX_INDICATOR_PAIRS);
    let mut value_counts = [0usize; 5];
    let mut total_unseen = 0usize;

    for (kind, &copies) in unseen_kinds.iter().enumerate() {
        if copies == 0 {
            continue;
        }
        let count = usize::from(copies);
        total_unseen = total_unseen.saturating_add(count);
        let dora_kind = dora_next_kind(kind as u8);
        let value = usize::from(winner_kinds[dora_kind].min(MAX_COPIES_PER_KIND));
        value_counts[value] = value_counts[value].saturating_add(count);
    }

    if total_unseen < draws {
        return 0;
    }

    // `dp[d]` sets bit `k` iff choosing `d` unseen tiles without replacement can total `k` hits.
    // Maximum bit index is `MAX_INDICATOR_PAIRS * MAX_COPIES_PER_KIND = 20 < 32`.
    let mut dp = [0u32; MAX_INDICATOR_PAIRS + 1];
    dp[0] = 1;
    for (value, &available) in value_counts.iter().enumerate() {
        let usable = available.min(draws);
        for _ in 0..usable {
            for d in (1..=draws).rev() {
                dp[d] |= dp[d - 1] << value;
            }
        }
    }
    dp[draws]
}

/// Applies standard four-player single-winner settlement starting from `query.seat_points`,
/// using the supplied `(han, fu, yakuman, yakuman_factor)` and `policy`.
pub fn apply_single_win(
    query: &WinQuery,
    han: u8,
    fu: u8,
    yakuman: bool,
    yakuman_factor: u8,
    policy: &MatchPolicy,
) -> [i32; 4] {
    let mut points = query.seat_points;
    let winner = query.winning_seat & 3;
    let dealer = query.dealer_seat & 3;
    let discarder = query.discard_seat & 3;
    let is_dealer = winner == dealer;

    let (pay_ron, pay_tsumo_oya, pay_tsumo_ko) = if yakuman {
        let mult = i32::from(yakuman_factor.max(1));
        let repeat = u32_to_i32_sat(query.repeat_counter);
        let honba_each = repeat.saturating_mul(100);
        let honba_ron = repeat.saturating_mul(300);
        if is_dealer {
            let ko = 16_000_i32.saturating_mul(mult).saturating_add(honba_each);
            let ron = 48_000_i32.saturating_mul(mult).saturating_add(honba_ron);
            (ron, 0, ko)
        } else {
            let oya = 16_000_i32.saturating_mul(mult).saturating_add(honba_each);
            let ko = 8_000_i32.saturating_mul(mult).saturating_add(honba_each);
            let ron = 32_000_i32.saturating_mul(mult).saturating_add(honba_ron);
            (ron, oya, ko)
        }
    } else {
        let capped_han = han.min(max_non_yakuman_han(policy));
        let score: Score = calculate_score_with_options(
            capped_han,
            fu,
            is_dealer,
            query.self_draw,
            query.repeat_counter,
            NUM_PLAYERS_U8,
            policy.round_up_mangan,
            HONBA_UNIT,
        );
        (
            u32_to_i32_sat(score.pay_ron),
            u32_to_i32_sat(score.pay_tsumo_oya),
            u32_to_i32_sat(score.pay_tsumo_ko),
        )
    };

    if query.self_draw {
        let mut gained = 0_i32;
        for (seat, pts) in points.iter_mut().enumerate() {
            if seat == winner {
                continue;
            }
            let payment = if is_dealer || seat != dealer {
                pay_tsumo_ko
            } else {
                pay_tsumo_oya
            };
            *pts = pts.saturating_sub(payment);
            gained = gained.saturating_add(payment);
        }
        points[winner] = points[winner].saturating_add(gained);
    } else if discarder != winner {
        points[discarder] = points[discarder].saturating_sub(pay_ron);
        points[winner] = points[winner].saturating_add(pay_ron);
    }

    let deposit_bonus = u32_to_i32_sat(query.deposit_sticks).saturating_mul(RIICHI_DEPOSIT_POINTS);
    points[winner] = points[winner].saturating_add(deposit_bonus);
    points
}

/// Determines whether the match immediately concludes after settling a win with
/// `updated_points`.
pub fn match_ends_on_win(
    round_wind: u8,
    hand_number: u8,
    dealer_seat: usize,
    dealer_won: bool,
    updated_points: &[i32; 4],
    policy: &MatchPolicy,
) -> bool {
    if policy.bust_ends_match && updated_points.iter().any(|&pts| pts < 0) {
        return true;
    }

    let dealer = dealer_seat & 3;
    let eff_hand = effective_hand_number(dealer, hand_number);
    let is_south4 = round_wind == 1 && eff_hand >= 4;

    if policy.uses_shared_ties() {
        return is_south4 && !dealer_won;
    }

    if dealer_won {
        if !(round_wind > 1 || is_south4) || !policy.dealer_top_stop {
            return false;
        }
        let start_east = starting_east_seat(dealer, eff_hand);
        updated_points[dealer] >= TARGET_RETURN_POINTS
            && seat_place_tiebreak(updated_points, dealer, start_east) == 0
    } else {
        let next_wind = if eff_hand >= 4 {
            round_wind.saturating_add(1)
        } else {
            round_wind
        };
        let max_score = updated_points.iter().copied().max().unwrap_or(i32::MIN);
        next_wind >= 2 && (max_score >= TARGET_RETURN_POINTS || next_wind > 2)
    }
}

fn rank_interval(
    seat_points: &[i32; 4],
    seat: usize,
    starting_east: usize,
    policy: &MatchPolicy,
) -> (i8, i8) {
    let target = seat & 3;
    if policy.uses_shared_ties() {
        let mine = seat_points[target];
        let mut strictly_above = 0_i8;
        let mut at_least = 0_i8;
        for (other, &score) in seat_points.iter().enumerate() {
            if other == target {
                continue;
            }
            if score > mine {
                strictly_above += 1;
                at_least += 1;
            } else if score == mine {
                at_least += 1;
            }
        }
        (strictly_above, at_least)
    } else {
        let place = seat_place_tiebreak(seat_points, target, starting_east) as i8;
        (place, place)
    }
}

#[inline]
fn classify_dominance(
    min_place: i8,
    max_place: i8,
    self_draw: bool,
    policy: &MatchPolicy,
) -> TerminalDominance {
    // Discard wins are never dominant under public-only information because other players
    // may declare simultaneous double-ron or triple-ron abortive draw.
    if !self_draw {
        return TerminalDominance::TerminalUndominated;
    }
    if min_place == 0 && max_place == 0 {
        TerminalDominance::GuaranteedFirst
    } else if policy.ordinal_weight >= 1.0 - ORDINAL_PURE_EPS && min_place == 3 && max_place == 3 {
        TerminalDominance::GuaranteedLast
    } else {
        TerminalDominance::TerminalUndominated
    }
}

/// Evaluates terminal placement dominance across all feasible ura-dora outcomes for a
/// candidate win under `policy`.
pub fn evaluate_win_dominance(query: &WinQuery, policy: &MatchPolicy) -> RankCertificate {
    let winner = query.winning_seat & 3;
    let dealer = query.dealer_seat & 3;
    let dealer_won = winner == dealer;
    let start_east = starting_east_seat(dealer, query.hand_number);
    let max_han = max_non_yakuman_han(policy);

    let evaluate_single = |han: u8, yakuman: bool| -> Option<(i8, i8)> {
        let updated = apply_single_win(
            query,
            han,
            query.base_fu,
            yakuman,
            query.yakuman_factor,
            policy,
        );
        if !match_ends_on_win(
            query.round_wind,
            query.hand_number,
            dealer,
            dealer_won,
            &updated,
            policy,
        ) {
            return None;
        }
        Some(rank_interval(&updated, winner, start_east, policy))
    };

    if !query.has_ura || query.yakuman || query.indicator_count == 0 || query.base_han >= max_han {
        let Some((min_place, max_place)) = evaluate_single(query.base_han, query.yakuman) else {
            return RankCertificate::UNCERTIFIED;
        };
        return RankCertificate {
            dominance: classify_dominance(min_place, max_place, query.self_draw, policy),
            min_place,
            max_place,
            self_draw: query.self_draw,
        };
    }

    // Fast path: for a self-draw, additional ura hits can only raise the winner's score
    // and lower every opponent's score, preserving both match termination and sole 1st.
    if query.self_draw && evaluate_single(query.base_han, false) == Some((0, 0)) {
        return RankCertificate {
            dominance: TerminalDominance::GuaranteedFirst,
            min_place: 0,
            max_place: 0,
            self_draw: true,
        };
    }

    let mut ura_mask = feasible_ura_bitset(
        &query.unseen_kinds,
        &query.winner_kinds,
        query.indicator_count,
    );
    if ura_mask == 0 {
        return RankCertificate::UNCERTIFIED;
    }

    let mut min_place = i8::MAX;
    let mut max_place = i8::MIN;
    let mut seen_han_mask = 0u32;
    while ura_mask != 0 {
        let ura_hits = ura_mask.trailing_zeros() as u8;
        ura_mask &= ura_mask - 1;
        let total_han = query.base_han.saturating_add(ura_hits).min(max_han);
        let bit = 1u32 << u32::from(total_han);
        if (seen_han_mask & bit) != 0 {
            continue;
        }
        seen_han_mask |= bit;
        let Some((lo, hi)) = evaluate_single(total_han, false) else {
            return RankCertificate::UNCERTIFIED;
        };
        min_place = min_place.min(lo);
        max_place = max_place.max(hi);
    }

    RankCertificate {
        dominance: classify_dominance(min_place, max_place, query.self_draw, policy),
        min_place,
        max_place,
        self_draw: query.self_draw,
    }
}

/// Public state and winning-hand parameters required to evaluate terminal dominance in 3-player Sanma.
#[derive(Clone, Copy, Debug)]
pub struct WinQuerySanma {
    /// Round wind (`0` = East, `1` = South, `2` = West, `3` = North).
    pub round_wind: u8,
    /// **1-based** hand number within the round (`1..=3`: e.g. South-3 All-Last is `round_wind = 1, hand_number = 3`).
    /// Passing `0` invokes the legacy `starting_east == 0` shorthand `(dealer_seat % 3) + 1`.
    pub hand_number: u8,
    /// Current dealer seat (`0..=2`).
    pub dealer_seat: usize,
    pub repeat_counter: u32,
    pub deposit_sticks: u32,
    pub seat_points: [i32; SANMA_NUM_SEATS],
    /// Winning seat (`0..=2`).
    pub winning_seat: usize,
    /// Discarding seat (`0..=2`); ignored when `self_draw == true`, must differ from `winning_seat` on Ron.
    pub discard_seat: usize,
    pub self_draw: bool,
    pub base_han: u8,
    pub base_fu: u8,
    pub yakuman: bool,
    pub yakuman_factor: u8,
    pub has_ura: bool,
    pub indicator_count: usize,
    /// Number of extracted Kitas belonging to `winning_seat` (`0..=4`).
    /// When West (`29`) is drawn as an ura-dora indicator, North (`30`) becomes ura-dora and
    /// each extracted Kita adds `+1` ura-dora han alongside any Norths in `winner_kinds[30]`.
    pub winner_kita_count: u8,
    /// Unseen tile counts in 34-tile indexing (`1..=7` are ignored for Sanma).
    pub unseen_kinds: [u8; TILE_KINDS],
    /// Winner hand + meld tile counts in 34-tile indexing (**MUST exclude extracted Kitas**,
    /// which are accounted for separately via `winner_kita_count`).
    pub winner_kinds: [u8; TILE_KINDS],
}

#[inline]
const fn effective_hand_number_sanma(dealer_seat: usize, hand_number: u8) -> u8 {
    if hand_number == 0 {
        ((dealer_seat % SANMA_NUM_SEATS) as u8) + 1
    } else {
        hand_number
    }
}

/// Recovers the seat index (`0..=2`) that started the Sanma match as initial East.
pub fn starting_east_seat_sanma(dealer_seat: usize, hand_number: u8) -> usize {
    let dealer = dealer_seat % SANMA_NUM_SEATS;
    let eff_hand = usize::from(effective_hand_number_sanma(dealer, hand_number));
    (dealer + SANMA_NUM_SEATS - ((eff_hand - 1) % SANMA_NUM_SEATS)) % SANMA_NUM_SEATS
}

/// Returns the `0..=2` placement (`0` = 1st) of `seat` in 3-player Sanma, breaking equal-score
/// ties by clockwise distance from `starting_east`.
pub fn seat_place_tiebreak_sanma(
    seat_points: &[i32; SANMA_NUM_SEATS],
    seat: usize,
    starting_east: usize,
) -> usize {
    let target = seat % SANMA_NUM_SEATS;
    let origin = starting_east % SANMA_NUM_SEATS;
    let target_score = seat_points[target];
    let target_order = (target + SANMA_NUM_SEATS - origin) % SANMA_NUM_SEATS;

    let mut better = 0usize;
    for (other, &other_score) in seat_points.iter().enumerate() {
        if other == target {
            continue;
        }
        let other_order = (other + SANMA_NUM_SEATS - origin) % SANMA_NUM_SEATS;
        if other_score > target_score || (other_score == target_score && other_order < target_order)
        {
            better += 1;
        }
    }
    better
}

/// Computes an exact `u32` bitmask of feasible total ura-dora hit counts (`0..=20`) in 3-player Sanma:
/// - excludes absent Manzu `2m..8m` (`1..=7`),
/// - wraps `1m -> 9m` and `9m -> 1m` via [`dora_next_kind_sanma`],
/// - counts `winner_kinds[30] + winner_kita_count` (capped at 4) whenever West (`29`) flips North (`30`).
pub fn feasible_ura_bitset_sanma(
    unseen_kinds: &[u8; TILE_KINDS],
    winner_kinds: &[u8; TILE_KINDS],
    winner_kita_count: u8,
    indicator_count: usize,
) -> u32 {
    if indicator_count == 0 {
        return 1;
    }
    if indicator_count > MAX_INDICATOR_PAIRS {
        return 0;
    }

    let draws = indicator_count;
    let mut value_counts = [0usize; 5];
    let mut total_unseen = 0usize;

    for (kind, &copies) in unseen_kinds.iter().enumerate() {
        if copies == 0 || (1..=7).contains(&kind) {
            continue;
        }
        let count = usize::from(copies);
        total_unseen = total_unseen.saturating_add(count);
        let dora_kind = dora_next_kind_sanma(kind as u8);
        let raw_hits = if dora_kind == SANMA_NORTH_KIND {
            winner_kinds[SANMA_NORTH_KIND].saturating_add(winner_kita_count)
        } else {
            winner_kinds[dora_kind]
        };
        let value = usize::from(raw_hits.min(MAX_COPIES_PER_KIND));
        value_counts[value] = value_counts[value].saturating_add(count);
    }

    if total_unseen < draws {
        return 0;
    }

    let mut dp = [0u32; MAX_INDICATOR_PAIRS + 1];
    dp[0] = 1;
    for (value, &available) in value_counts.iter().enumerate() {
        let usable = available.min(draws);
        for _ in 0..usable {
            for d in (1..=draws).rev() {
                dp[d] |= dp[d - 1] << value;
            }
        }
    }
    dp[draws]
}

/// Applies three-player Sanma (tsumo-loss + configurable honba) single-winner settlement
/// using an explicit [`SanmaMatchPolicy`].
pub fn apply_single_win_sanma_with_policy(
    query: &WinQuerySanma,
    han: u8,
    fu: u8,
    yakuman: bool,
    yakuman_factor: u8,
    policy: &SanmaMatchPolicy,
) -> [i32; SANMA_NUM_SEATS] {
    let mut points = query.seat_points;
    let winner = query.winning_seat % SANMA_NUM_SEATS;
    let dealer = query.dealer_seat % SANMA_NUM_SEATS;
    let discarder = query.discard_seat % SANMA_NUM_SEATS;
    let is_dealer = winner == dealer;

    let (pay_ron, pay_tsumo_oya, pay_tsumo_ko) = if yakuman {
        let mult = i32::from(yakuman_factor.max(1));
        let repeat = u32_to_i32_sat(query.repeat_counter);
        let honba_unit = u32_to_i32_sat(policy.honba_per_payer);
        let honba_each = repeat.saturating_mul(honba_unit);
        let honba_ron = honba_each.saturating_mul(2);
        if is_dealer {
            let ko = 16_000_i32.saturating_mul(mult).saturating_add(honba_each);
            let ron = 48_000_i32.saturating_mul(mult).saturating_add(honba_ron);
            (ron, 0, ko)
        } else {
            let oya = 16_000_i32.saturating_mul(mult).saturating_add(honba_each);
            let ko = 8_000_i32.saturating_mul(mult).saturating_add(honba_each);
            let ron = 32_000_i32.saturating_mul(mult).saturating_add(honba_ron);
            (ron, oya, ko)
        }
    } else {
        let capped_han = han.min(policy.max_non_yakuman_han());
        let score: Score = calculate_score_with_options(
            capped_han,
            fu,
            is_dealer,
            query.self_draw,
            query.repeat_counter,
            SANMA_NUM_PLAYERS_U8,
            policy.round_up_mangan,
            policy.honba_per_payer,
        );
        (
            u32_to_i32_sat(score.pay_ron),
            u32_to_i32_sat(score.pay_tsumo_oya),
            u32_to_i32_sat(score.pay_tsumo_ko),
        )
    };

    if query.self_draw {
        let mut gained = 0_i32;
        for (seat, pts) in points.iter_mut().enumerate() {
            if seat == winner {
                continue;
            }
            let payment = if is_dealer || seat != dealer {
                pay_tsumo_ko
            } else {
                pay_tsumo_oya
            };
            *pts = pts.saturating_sub(payment);
            gained = gained.saturating_add(payment);
        }
        points[winner] = points[winner].saturating_add(gained);
    } else if discarder != winner {
        points[discarder] = points[discarder].saturating_sub(pay_ron);
        points[winner] = points[winner].saturating_add(pay_ron);
    }

    let deposit_bonus = u32_to_i32_sat(query.deposit_sticks).saturating_mul(RIICHI_DEPOSIT_POINTS);
    points[winner] = points[winner].saturating_add(deposit_bonus);
    points
}

/// Applies standard three-player Sanma (tsumo-loss + 200-pt honba) single-winner settlement.
pub fn apply_single_win_sanma(
    query: &WinQuerySanma,
    han: u8,
    fu: u8,
    yakuman: bool,
    yakuman_factor: u8,
    policy: &MatchPolicy,
) -> [i32; SANMA_NUM_SEATS] {
    apply_single_win_sanma_with_policy(
        query,
        han,
        fu,
        yakuman,
        yakuman_factor,
        &SanmaMatchPolicy::from_match_policy(policy),
    )
}

/// Determines whether a three-player Sanma match immediately concludes after settling a win
/// using an explicit [`SanmaMatchPolicy`] (supports Hanchan `S3` / Tonpuu `E3`, custom return
/// score, optional West sudden death, bust-out, and dealer top-stop).
pub fn match_ends_on_win_sanma_with_policy(
    round_wind: u8,
    hand_number: u8,
    dealer_seat: usize,
    dealer_won: bool,
    updated_points: &[i32; SANMA_NUM_SEATS],
    policy: &SanmaMatchPolicy,
) -> bool {
    if policy.bust_ends_match && updated_points.iter().any(|&pts| pts < 0) {
        return true;
    }

    let dealer = dealer_seat % SANMA_NUM_SEATS;
    let eff_hand = effective_hand_number_sanma(dealer, hand_number);
    let last_wind: u8 = if policy.is_tonpuu { 0 } else { 1 };
    let is_all_last = round_wind == last_wind && eff_hand >= 3;
    let in_extension = round_wind > last_wind;

    if !policy.west_extension {
        if dealer_won {
            if !(in_extension || is_all_last) || !policy.dealer_top_stop {
                return false;
            }
            let start_east = starting_east_seat_sanma(dealer, eff_hand);
            return updated_points[dealer] >= policy.target_return_points
                && seat_place_tiebreak_sanma(updated_points, dealer, start_east) == 0;
        }
        return in_extension || is_all_last;
    }

    if dealer_won {
        if !(in_extension || is_all_last) || !policy.dealer_top_stop {
            return false;
        }
        let start_east = starting_east_seat_sanma(dealer, eff_hand);
        updated_points[dealer] >= policy.target_return_points
            && seat_place_tiebreak_sanma(updated_points, dealer, start_east) == 0
    } else {
        let next_wind = if eff_hand >= 3 {
            round_wind.saturating_add(1)
        } else {
            round_wind
        };
        let max_score = updated_points.iter().copied().max().unwrap_or(i32::MIN);
        let ext_wind = last_wind.saturating_add(1);
        next_wind >= ext_wind && (max_score >= policy.target_return_points || next_wind > ext_wind)
    }
}

/// Determines whether a three-player Sanma hanchan immediately concludes after settling a win
/// (`S3` All-Last, `40,000` return line, West sudden death, bust-out, dealer top-stop).
pub fn match_ends_on_win_sanma(
    round_wind: u8,
    hand_number: u8,
    dealer_seat: usize,
    dealer_won: bool,
    updated_points: &[i32; SANMA_NUM_SEATS],
    policy: &MatchPolicy,
) -> bool {
    match_ends_on_win_sanma_with_policy(
        round_wind,
        hand_number,
        dealer_seat,
        dealer_won,
        updated_points,
        &SanmaMatchPolicy::from_match_policy(policy),
    )
}

fn rank_interval_sanma_with_policy(
    seat_points: &[i32; SANMA_NUM_SEATS],
    seat: usize,
    starting_east: usize,
    policy: &SanmaMatchPolicy,
) -> (i8, i8) {
    let target = seat % SANMA_NUM_SEATS;
    if policy.shared_ties {
        let mine = seat_points[target];
        let mut strictly_above = 0_i8;
        let mut at_least = 0_i8;
        for (other, &score) in seat_points.iter().enumerate() {
            if other == target {
                continue;
            }
            if score > mine {
                strictly_above += 1;
                at_least += 1;
            } else if score == mine {
                at_least += 1;
            }
        }
        (strictly_above, at_least)
    } else {
        let place = seat_place_tiebreak_sanma(seat_points, target, starting_east) as i8;
        (place, place)
    }
}

#[inline]
fn classify_dominance_sanma_with_policy(
    min_place: i8,
    max_place: i8,
    self_draw: bool,
    policy: &SanmaMatchPolicy,
) -> TerminalDominance {
    if !self_draw {
        return TerminalDominance::TerminalUndominated;
    }
    if min_place == 0 && max_place == 0 {
        TerminalDominance::GuaranteedFirst
    } else if policy.ordinal_weight >= 1.0 - ORDINAL_PURE_EPS && min_place == 2 && max_place == 2 {
        TerminalDominance::GuaranteedLast
    } else {
        TerminalDominance::TerminalUndominated
    }
}

/// Evaluates terminal placement dominance across all feasible Sanma ura-dora outcomes
/// using an explicit [`SanmaMatchPolicy`].
pub fn evaluate_win_dominance_sanma_with_policy(
    query: &WinQuerySanma,
    policy: &SanmaMatchPolicy,
) -> RankCertificate {
    if query.winning_seat >= SANMA_NUM_SEATS
        || query.dealer_seat >= SANMA_NUM_SEATS
        || (!query.self_draw
            && (query.discard_seat >= SANMA_NUM_SEATS || query.winning_seat == query.discard_seat))
    {
        return RankCertificate::UNCERTIFIED;
    }
    let winner = query.winning_seat;
    let dealer = query.dealer_seat;
    let dealer_won = winner == dealer;
    let start_east = starting_east_seat_sanma(dealer, query.hand_number);
    let max_han = policy.max_non_yakuman_han();

    let evaluate_single = |han: u8, yakuman: bool| -> Option<(i8, i8)> {
        let updated = apply_single_win_sanma_with_policy(
            query,
            han,
            query.base_fu,
            yakuman,
            query.yakuman_factor,
            policy,
        );
        if !match_ends_on_win_sanma_with_policy(
            query.round_wind,
            query.hand_number,
            dealer,
            dealer_won,
            &updated,
            policy,
        ) {
            return None;
        }
        Some(rank_interval_sanma_with_policy(
            &updated, winner, start_east, policy,
        ))
    };

    if !query.has_ura || query.yakuman || query.indicator_count == 0 || query.base_han >= max_han {
        let Some((min_place, max_place)) = evaluate_single(query.base_han, query.yakuman) else {
            return RankCertificate::UNCERTIFIED;
        };
        return RankCertificate {
            dominance: classify_dominance_sanma_with_policy(
                min_place,
                max_place,
                query.self_draw,
                policy,
            ),
            min_place,
            max_place,
            self_draw: query.self_draw,
        };
    }

    if query.indicator_count > MAX_INDICATOR_PAIRS {
        return RankCertificate::UNCERTIFIED;
    }

    let mut ura_mask = feasible_ura_bitset_sanma(
        &query.unseen_kinds,
        &query.winner_kinds,
        query.winner_kita_count,
        query.indicator_count,
    );
    if ura_mask == 0 {
        return RankCertificate::UNCERTIFIED;
    }

    if query.self_draw && evaluate_single(query.base_han, false) == Some((0, 0)) {
        return RankCertificate {
            dominance: TerminalDominance::GuaranteedFirst,
            min_place: 0,
            max_place: 0,
            self_draw: true,
        };
    }

    let mut min_place = i8::MAX;
    let mut max_place = i8::MIN;
    let mut seen_han_mask = 0u32;
    while ura_mask != 0 {
        let ura_hits = ura_mask.trailing_zeros() as u8;
        ura_mask &= ura_mask - 1;
        let total_han = query.base_han.saturating_add(ura_hits).min(max_han);
        let bit = 1u32 << u32::from(total_han);
        if (seen_han_mask & bit) != 0 {
            continue;
        }
        seen_han_mask |= bit;
        let Some((lo, hi)) = evaluate_single(total_han, false) else {
            return RankCertificate::UNCERTIFIED;
        };
        min_place = min_place.min(lo);
        max_place = max_place.max(hi);
    }

    RankCertificate {
        dominance: classify_dominance_sanma_with_policy(
            min_place,
            max_place,
            query.self_draw,
            policy,
        ),
        min_place,
        max_place,
        self_draw: query.self_draw,
    }
}

/// Evaluates terminal placement dominance across all feasible Sanma ura-dora outcomes
/// (including `1m <-> 9m` wrapping and `West -> North` Kita ura-dora amplification).
pub fn evaluate_win_dominance_sanma(
    query: &WinQuerySanma,
    policy: &MatchPolicy,
) -> RankCertificate {
    evaluate_win_dominance_sanma_with_policy(query, &SanmaMatchPolicy::from_match_policy(policy))
}

/// Adjusts `logits[pivot_idx]` by at most the minimal 1-ULP margin above the maximum
/// (if `require_max`) or below the minimum (if `!require_max`) finite allowed alternative.
///
/// Returns `true` iff `logits[pivot_idx]` was modified.
pub fn enforce_logit_margin(
    logits: &mut [f32],
    allowed: &[bool],
    pivot_idx: usize,
    require_max: bool,
) -> bool {
    if pivot_idx >= logits.len() || logits.len() != allowed.len() || !allowed[pivot_idx] {
        return false;
    }

    let mut extreme: Option<f32> = None;
    for (idx, (&val, &is_allowed)) in logits.iter().zip(allowed.iter()).enumerate() {
        if idx == pivot_idx || !is_allowed || !val.is_finite() {
            continue;
        }
        extreme = Some(match extreme {
            None => val,
            Some(cur) if require_max => cur.max(val),
            Some(cur) => cur.min(val),
        });
    }

    let Some(bound) = extreme else {
        return false;
    };

    let pivot = logits[pivot_idx];
    if require_max {
        let candidate = bound.next_up();
        let target = if candidate.is_finite() {
            candidate
        } else {
            bound
        };
        if !pivot.is_finite() || pivot < target {
            logits[pivot_idx] = target;
            true
        } else {
            false
        }
    } else {
        let candidate = bound.next_down();
        let target = if candidate.is_finite() {
            candidate
        } else {
            bound
        };
        if !pivot.is_finite() || pivot > target {
            logits[pivot_idx] = target;
            true
        } else {
            false
        }
    }
}

/// Computes the exact Euclidean (L2) projection of the finite entries of `targets` onto
/// the star-isotonic cone `{ x : x[pivot_idx] >= x[i] }` (when `pivot_is_max`) or
/// `{ x : x[pivot_idx] <= x[i] }` (when `!pivot_is_max`), leaving non-finite entries untouched.
///
/// Returns `true` iff at least one constraint was violated and `targets` was updated.
pub fn project_star_isotonic(targets: &mut [f32], pivot_idx: usize, pivot_is_max: bool) -> bool {
    if pivot_idx >= targets.len() {
        return false;
    }
    let pivot = targets[pivot_idx];
    if !pivot.is_finite() {
        return false;
    }

    let mut violating: Vec<f64> = Vec::new();
    for (idx, &val) in targets.iter().enumerate() {
        if idx == pivot_idx || !val.is_finite() {
            continue;
        }
        if (pivot_is_max && val > pivot) || (!pivot_is_max && val < pivot) {
            violating.push(f64::from(val));
        }
    }
    if violating.is_empty() {
        return false;
    }

    if pivot_is_max {
        violating.sort_by(|a, b| b.total_cmp(a));
    } else {
        violating.sort_by(f64::total_cmp);
    }

    let mut sum = f64::from(pivot);
    let mut count = 1usize;
    let mut mean = sum;
    for &val in &violating {
        let should_pool = if pivot_is_max { val > mean } else { val < mean };
        if should_pool {
            sum += val;
            count += 1;
            mean = sum / (count as f64);
        } else {
            break;
        }
    }

    let level = (mean as f32).clamp(f32::MIN, f32::MAX);
    targets[pivot_idx] = level;
    for (idx, val) in targets.iter_mut().enumerate() {
        if idx == pivot_idx || !val.is_finite() {
            continue;
        }
        if (pivot_is_max && *val > level) || (!pivot_is_max && *val < level) {
            *val = level;
        }
    }

    if pivot_is_max {
        let still_violated = targets
            .iter()
            .enumerate()
            .any(|(idx, &val)| idx != pivot_idx && val.is_finite() && val > targets[pivot_idx]);
        if still_violated {
            let bumped = targets[pivot_idx].next_up();
            if bumped.is_finite() {
                targets[pivot_idx] = bumped;
            }
        }
    } else {
        let still_violated = targets
            .iter()
            .enumerate()
            .any(|(idx, &val)| idx != pivot_idx && val.is_finite() && val < targets[pivot_idx]);
        if still_violated {
            let bumped = targets[pivot_idx].next_down();
            if bumped.is_finite() {
                targets[pivot_idx] = bumped;
            }
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u32(state: &mut u32) -> u32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *state = x;
        x
    }

    fn base_query() -> WinQuery {
        WinQuery {
            round_wind: 1,
            hand_number: 4,
            dealer_seat: 3,
            repeat_counter: 0,
            deposit_sticks: 0,
            seat_points: [25_000; 4],
            winning_seat: 0,
            discard_seat: 1,
            self_draw: true,
            base_han: 1,
            base_fu: 30,
            yakuman: false,
            yakuman_factor: 1,
            has_ura: false,
            indicator_count: 1,
            unseen_kinds: [0; TILE_KINDS],
            winner_kinds: [0; TILE_KINDS],
        }
    }

    fn brute_force_ura_mask(
        unseen_kinds: &[u8; TILE_KINDS],
        winner_kinds: &[u8; TILE_KINDS],
        indicator_count: usize,
    ) -> u32 {
        if indicator_count == 0 {
            return 1;
        }
        let draws = indicator_count.min(MAX_INDICATOR_PAIRS);
        let mut pool = Vec::new();
        for (kind, &copies) in unseen_kinds.iter().enumerate() {
            let dora = dora_next_kind(kind as u8);
            let value = winner_kinds[dora].min(4);
            for _ in 0..copies {
                pool.push(value);
            }
        }
        if pool.len() < draws {
            return 0;
        }

        fn dfs(pool: &[u8], start: usize, remaining: usize, acc: u32, mask: &mut u32) {
            if remaining == 0 {
                *mask |= 1u32 << acc;
                return;
            }
            let end = pool.len() - remaining;
            for (offset, &val) in pool[start..=end].iter().enumerate() {
                dfs(
                    pool,
                    start + offset + 1,
                    remaining - 1,
                    acc + u32::from(val),
                    mask,
                );
            }
        }

        let mut mask = 0u32;
        dfs(&pool, 0, draws, 0, &mut mask);
        mask
    }

    fn sq_dist_finite(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .filter(|&(x, y)| x.is_finite() && y.is_finite())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum()
    }

    fn assert_star_kkt(orig: &[f32], proj: &[f32], pivot_idx: usize, pivot_is_max: bool) {
        assert_eq!(orig.len(), proj.len());
        let pivot_x = proj[pivot_idx];
        assert!(pivot_x.is_finite());

        let mut finite_count = 0usize;
        let mut max_abs = 1.0_f64;
        for (&y, &x) in orig.iter().zip(proj.iter()) {
            if y.is_nan() {
                assert!(x.is_nan());
            } else if !y.is_finite() {
                assert_eq!(x.to_bits(), y.to_bits());
            } else {
                assert!(x.is_finite());
                finite_count += 1;
                max_abs = max_abs.max(f64::from(y).abs());
            }
        }

        let lin_tol = 1e-6 * max_abs * (finite_count as f64);
        let quad_tol = 2e-6 * max_abs * max_abs * (finite_count as f64);

        let mut sum_lambda = 0.0_f64;
        for (idx, (&y, &x)) in orig.iter().zip(proj.iter()).enumerate() {
            if idx == pivot_idx || !y.is_finite() {
                continue;
            }
            let lambda = if pivot_is_max {
                assert!(x <= pivot_x, "primal violation at {idx}: {x} > {pivot_x}");
                f64::from(y) - f64::from(x)
            } else {
                assert!(x >= pivot_x, "primal violation at {idx}: {x} < {pivot_x}");
                f64::from(x) - f64::from(y)
            };
            assert!(
                lambda >= -lin_tol,
                "dual violation at {idx}: lambda = {lambda}"
            );
            let gap = f64::from(x) - f64::from(pivot_x);
            assert!(
                (lambda * gap).abs() <= quad_tol,
                "complementary slackness violation at {idx}: lambda={lambda}, gap={gap}"
            );
            sum_lambda += lambda;
        }

        let stationarity = if pivot_is_max {
            (f64::from(pivot_x) - f64::from(orig[pivot_idx])) - sum_lambda
        } else {
            (f64::from(orig[pivot_idx]) - f64::from(pivot_x)) - sum_lambda
        };
        assert!(
            stationarity.abs() <= lin_tol,
            "stationarity violation: residual = {stationarity}, tol = {lin_tol}"
        );

        let mut reprojected = proj.to_vec();
        assert!(!project_star_isotonic(
            &mut reprojected,
            pivot_idx,
            pivot_is_max
        ));
    }

    #[test]
    fn policy_presets_and_shared_ties() {
        let ord = MatchPolicy::ordinal_standard();
        assert!(!ord.round_up_mangan);
        assert!(ord.bust_ends_match);
        assert!(ord.dealer_top_stop);
        assert_eq!(ord.ordinal_weight.to_bits(), 1.0_f32.to_bits());
        assert!(!ord.uses_shared_ties());

        let blend = MatchPolicy::blended_standard();
        assert!(!blend.round_up_mangan);
        assert!(blend.bust_ends_match);
        assert!(blend.dealer_top_stop);
        assert_eq!(blend.ordinal_weight.to_bits(), 0.5_f32.to_bits());
        assert!(!blend.uses_shared_ties());

        let league = MatchPolicy::point_league();
        assert!(league.round_up_mangan);
        assert!(!league.bust_ends_match);
        assert!(!league.dealer_top_stop);
        assert_eq!(league.ordinal_weight.to_bits(), 0.0_f32.to_bits());
        assert!(league.uses_shared_ties());

        for bits in 0u8..8 {
            let p = MatchPolicy {
                round_up_mangan: (bits & 1) != 0,
                bust_ends_match: (bits & 2) != 0,
                dealer_top_stop: (bits & 4) != 0,
                ordinal_weight: 0.25,
            };
            assert_eq!(p.uses_shared_ties(), bits == 1);
        }
    }

    #[test]
    fn dominance_and_certificate_helpers() {
        assert_eq!(TerminalDominance::default(), TerminalDominance::Uncertified);
        assert_eq!(TerminalDominance::Uncertified as i8, 0);
        assert_eq!(TerminalDominance::GuaranteedFirst as i8, 1);
        assert_eq!(TerminalDominance::GuaranteedLast as i8, -1);
        assert_eq!(TerminalDominance::TerminalUndominated as i8, 2);

        assert!(!TerminalDominance::Uncertified.is_dominant());
        assert!(TerminalDominance::GuaranteedFirst.is_dominant());
        assert!(TerminalDominance::GuaranteedLast.is_dominant());
        assert!(!TerminalDominance::TerminalUndominated.is_dominant());

        assert!(TerminalDominance::GuaranteedFirst.is_guaranteed_first());
        assert!(!TerminalDominance::GuaranteedLast.is_guaranteed_first());
        assert!(!TerminalDominance::Uncertified.is_guaranteed_first());
        assert!(!TerminalDominance::TerminalUndominated.is_guaranteed_first());

        assert_eq!(TerminalDominance::GuaranteedFirst.signed_signal(), 1);
        assert_eq!(TerminalDominance::GuaranteedLast.signed_signal(), -1);
        assert_eq!(TerminalDominance::Uncertified.signed_signal(), 0);
        assert_eq!(TerminalDominance::TerminalUndominated.signed_signal(), 0);

        let unc = RankCertificate::UNCERTIFIED;
        assert_eq!(unc.dominance, TerminalDominance::Uncertified);
        assert_eq!(unc.min_place, -1);
        assert_eq!(unc.max_place, -1);
        assert!(!unc.self_draw);
        assert!(!unc.is_dominant());

        let first = RankCertificate {
            dominance: TerminalDominance::GuaranteedFirst,
            min_place: 0,
            max_place: 0,
            self_draw: true,
        };
        assert!(first.is_dominant());
    }

    #[test]
    fn starting_east_and_tiebreak_invariants() {
        for dealer in 0..8 {
            assert_eq!(starting_east_seat(dealer, 0), 0);
        }

        for origin in 0..4 {
            for hand in 1u8..=4 {
                let dealer = (origin + usize::from(hand - 1)) % 4;
                assert_eq!(starting_east_seat(dealer, hand), origin);
                assert_eq!(starting_east_seat(dealer + 4, hand), origin);
            }
        }

        // Non-zero starting East (seat 2) in South-2 (dealer 3) and South-4/West-4 (dealer 1).
        assert_eq!(starting_east_seat(3, 2), 2);
        assert_eq!(starting_east_seat(1, 4), 2);

        let tied = [25_000; 4];
        assert_eq!(seat_place_tiebreak(&tied, 2, 2), 0);
        assert_eq!(seat_place_tiebreak(&tied, 3, 2), 1);
        assert_eq!(seat_place_tiebreak(&tied, 0, 2), 2);
        assert_eq!(seat_place_tiebreak(&tied, 1, 2), 3);
        assert_eq!(seat_place_tiebreak(&tied, 6, 10), 0);

        let samples = [
            [25_000, 25_000, 25_000, 25_000],
            [40_000, 30_000, 30_000, 0],
            [-5_000, 35_000, 35_000, 35_000],
            [10_000, 20_000, 30_000, 40_000],
        ];
        for pts in &samples {
            for origin in 0..4 {
                let mut seen = [false; 4];
                for seat in 0..4 {
                    let place = seat_place_tiebreak(pts, seat, origin);
                    assert!(place < 4);
                    seen[place] = true;
                }
                assert_eq!(seen, [true; 4]);
            }
        }
    }

    #[test]
    fn feasible_ura_bitset_matches_bruteforce_and_boundaries() {
        let mut unseen = [0u8; TILE_KINDS];
        let mut winner = [0u8; TILE_KINDS];
        assert_eq!(feasible_ura_bitset(&unseen, &winner, 0), 1);
        assert_eq!(feasible_ura_bitset(&unseen, &winner, 1), 0);

        // 5 unseen indicators all pointing to >= 4 winner copies -> bit 20 only.
        winner[dora_next_kind(0)] = 4;
        winner[dora_next_kind(1)] = 6; // Clamped to 4.
        unseen[0] = 4;
        unseen[1] = 1;
        assert_eq!(feasible_ura_bitset(&unseen, &winner, 5), 1u32 << 20);
        assert_eq!(feasible_ura_bitset(&unseen, &winner, 7), 1u32 << 20);

        unseen[0] = 2; // Total unseen = 3 < 4 draws.
        assert_eq!(feasible_ura_bitset(&unseen, &winner, 4), 0);

        let mut seed = 0x9E37_79B9_u32;
        for _ in 0..60 {
            let mut u = [0u8; TILE_KINDS];
            let mut w = [0u8; TILE_KINDS];
            let pool_size = (next_u32(&mut seed) % 12) as usize;
            for _ in 0..pool_size {
                let k = (next_u32(&mut seed) as usize) % TILE_KINDS;
                u[k] = u[k].saturating_add(1);
            }
            for entry in &mut w {
                *entry = (next_u32(&mut seed) % 6) as u8; // Includes 5 to test clamp-to-4.
            }
            for draws in 0..=6 {
                let got = feasible_ura_bitset(&u, &w, draws);
                let expected = brute_force_ura_mask(&u, &w, draws);
                assert_eq!(
                    got, expected,
                    "mismatch for draws={draws}, pool={pool_size}"
                );
            }
        }
    }

    #[test]
    fn apply_single_win_standard_league_and_yakuman() {
        let ord = MatchPolicy::ordinal_standard();
        let league = MatchPolicy::point_league();

        // Non-dealer 4 han 30 fu Ron: 7700 (standard) vs 8000 (kiriage mangan), +1000 deposit.
        let mut q = base_query();
        q.dealer_seat = 0;
        q.winning_seat = 1;
        q.discard_seat = 2;
        q.self_draw = false;
        q.deposit_sticks = 1;
        // Intentionally set different query.base_han/yakuman to verify explicit params govern.
        q.base_han = 1;
        q.yakuman = true;

        let p_ord = apply_single_win(&q, 4, 30, false, 1, &ord);
        assert_eq!(p_ord, [25_000, 33_700, 17_300, 25_000]);
        assert_eq!(p_ord.iter().sum::<i32>(), 101_000);

        let p_league = apply_single_win(&q, 4, 30, false, 1, &league);
        assert_eq!(p_league, [25_000, 34_000, 17_000, 25_000]);
        assert_eq!(p_league.iter().sum::<i32>(), 101_000);

        // Non-yakuman han cap: 13 (kazoe yakuman, 32000) vs 12 (sanbaiman, 24000) + 1 honba (300).
        q.discard_seat = 3;
        q.deposit_sticks = 0;
        q.repeat_counter = 1;
        let cap_ord = apply_single_win(&q, 15, 30, false, 1, &ord);
        assert_eq!(cap_ord, apply_single_win(&q, 13, 30, false, 1, &ord));
        assert_eq!(cap_ord, [25_000, 57_300, 25_000, -7_300]);

        let cap_league = apply_single_win(&q, 15, 30, false, 1, &league);
        assert_eq!(cap_league, apply_single_win(&q, 12, 30, false, 1, &league));
        assert_eq!(cap_league, [25_000, 49_300, 25_000, 700]);

        // Dealer mangan Tsumo (4000 all + 200 honba each) + 1000 deposit.
        q.dealer_seat = 2;
        q.winning_seat = 2;
        q.self_draw = true;
        q.repeat_counter = 2;
        q.deposit_sticks = 1;
        let d_tsumo = apply_single_win(&q, 5, 30, false, 1, &ord);
        assert_eq!(d_tsumo, [20_800, 20_800, 38_600, 20_800]);
        assert_eq!(d_tsumo.iter().sum::<i32>(), 101_000);

        // Non-dealer mangan Tsumo (4000/2000 + 100 honba each).
        q.winning_seat = 0;
        q.repeat_counter = 1;
        q.deposit_sticks = 0;
        let k_tsumo = apply_single_win(&q, 5, 30, false, 1, &ord);
        assert_eq!(k_tsumo, [33_300, 22_900, 20_900, 22_900]);
        assert_eq!(k_tsumo.iter().sum::<i32>(), 100_000);

        // Dealer double yakuman Ron + 2 honba + 3 deposits.
        q.dealer_seat = 1;
        q.winning_seat = 1;
        q.discard_seat = 0;
        q.self_draw = false;
        q.repeat_counter = 2;
        q.deposit_sticks = 3;
        let dy_ron = apply_single_win(&q, 13, 30, true, 2, &ord);
        assert_eq!(dy_ron, [-71_600, 124_600, 25_000, 25_000]);

        // Dealer yakuman Tsumo with factor 0 clamped to 1 + 1 honba.
        q.dealer_seat = 3;
        q.winning_seat = 3;
        q.self_draw = true;
        q.repeat_counter = 1;
        q.deposit_sticks = 0;
        let dy_tsumo = apply_single_win(&q, 13, 30, true, 0, &ord);
        assert_eq!(dy_tsumo, [8_900, 8_900, 8_900, 73_300]);

        // Non-dealer single yakuman Ron + 3 honba + 1 deposit.
        q.dealer_seat = 0;
        q.winning_seat = 2;
        q.discard_seat = 1;
        q.self_draw = false;
        q.repeat_counter = 3;
        q.deposit_sticks = 1;
        let ky_ron = apply_single_win(&q, 13, 30, true, 1, &ord);
        assert_eq!(ky_ron, [25_000, -7_900, 58_900, 25_000]);

        // Non-dealer double yakuman Tsumo + 1 honba + 2 deposits.
        q.dealer_seat = 1;
        q.winning_seat = 3;
        q.self_draw = true;
        q.repeat_counter = 1;
        q.deposit_sticks = 2;
        let ky_tsumo = apply_single_win(&q, 13, 30, true, 2, &ord);
        assert_eq!(ky_tsumo, [8_900, -7_100, 8_900, 91_300]);
        assert_eq!(ky_tsumo.iter().sum::<i32>(), 102_000);
    }

    #[test]
    fn match_termination_standard_vs_league_and_nonzero_east() {
        let ord = MatchPolicy::ordinal_standard();
        let league = MatchPolicy::point_league();
        let mut no_top_stop = ord;
        no_top_stop.dealer_top_stop = false;

        // Bust check: strictly < 0 ends standard match, 0 does not; league ignores bust.
        let busted = [40_000, 35_000, 26_000, -1_000];
        assert!(match_ends_on_win(0, 1, 0, false, &busted, &ord));
        assert!(!match_ends_on_win(0, 1, 0, false, &busted, &league));
        let zero_pts = [40_000, 35_000, 25_000, 0];
        assert!(!match_ends_on_win(0, 1, 0, false, &zero_pts, &ord));

        // Non-zero starting East = seat 2.
        // South-2 (hand 2, dealer 3): never ends without bust.
        let high_top = [45_000, 25_000, 20_000, 10_000];
        assert!(!match_ends_on_win(1, 2, 3, false, &high_top, &ord));
        assert!(!match_ends_on_win(1, 2, 3, false, &high_top, &league));

        // South-4 (hand 4, dealer 1, starting East = seat 2).
        let dealer_sole_first = [24_000, 30_000, 23_000, 23_000];
        assert!(match_ends_on_win(1, 4, 1, true, &dealer_sole_first, &ord));
        assert!(!match_ends_on_win(
            1,
            4,
            1,
            true,
            &dealer_sole_first,
            &no_top_stop
        ));
        assert!(!match_ends_on_win(
            1,
            4,
            1,
            true,
            &dealer_sole_first,
            &league
        ));

        let dealer_below_30k = [24_000, 29_900, 23_100, 23_000];
        assert!(!match_ends_on_win(1, 4, 1, true, &dealer_below_30k, &ord));

        // Dealer (seat 1) tied with starting East (seat 2) at 32k -> dealer is 2nd, no top-stop.
        let tied_with_origin = [18_000, 32_000, 32_000, 18_000];
        assert!(!match_ends_on_win(1, 4, 1, true, &tied_with_origin, &ord));

        // Non-dealer win in South-4 with all < 30k: enters West in standard, ends in league.
        let sub_30k = [29_000, 24_000, 24_000, 23_000];
        assert!(!match_ends_on_win(1, 4, 1, false, &sub_30k, &ord));
        assert!(match_ends_on_win(1, 4, 1, false, &sub_30k, &league));

        let at_30k = [30_000, 24_000, 23_000, 23_000];
        assert!(match_ends_on_win(1, 4, 1, false, &at_30k, &ord));
        assert!(match_ends_on_win(1, 4, 1, false, &at_30k, &league));

        // West-1 (hand 1, dealer 2 == starting East): tied at 31k grants dealer top-stop.
        let west1_tie = [31_000, 19_000, 31_000, 19_000];
        assert!(match_ends_on_win(2, 1, 2, true, &west1_tie, &ord));

        // West-4 (hand 4, dealer 1, starting East = seat 2): non-dealer win ends even < 30k.
        let west4_low = [26_000, 25_000, 25_000, 24_000];
        assert!(match_ends_on_win(2, 4, 1, false, &west4_low, &ord));
        assert!(!match_ends_on_win(2, 4, 1, true, &west4_low, &ord));

        // Legacy hand_number = 0 with dealer = 3 defaults to South-4 (starting East = seat 0).
        assert!(match_ends_on_win(1, 0, 3, false, &at_30k, &ord));
        assert!(match_ends_on_win(1, 0, 3, false, &at_30k, &league));
    }

    #[test]
    fn evaluate_win_dominance_ron_ties_ordinal_and_ura() {
        let ord = MatchPolicy::ordinal_standard();
        let blend = MatchPolicy::blended_standard();
        let league = MatchPolicy::point_league();

        // South-4 with non-zero starting East = seat 2 (dealer = seat 1).
        // Seat 2 wins mangan (5 han 30 fu) Tsumo -> +8000, tying seat 0 at 34,000.
        let mut tie_q = base_query();
        tie_q.round_wind = 1;
        tie_q.hand_number = 4;
        tie_q.dealer_seat = 1;
        tie_q.winning_seat = 2;
        tie_q.self_draw = true;
        tie_q.base_han = 5;
        tie_q.base_fu = 30;
        tie_q.seat_points = [36_000, 20_000, 26_000, 18_000];

        // Standard tiebreak gives starting East (seat 2) sole 1st -> GuaranteedFirst.
        let cert_ord = evaluate_win_dominance(&tie_q, &ord);
        assert_eq!(
            cert_ord,
            RankCertificate {
                dominance: TerminalDominance::GuaranteedFirst,
                min_place: 0,
                max_place: 0,
                self_draw: true,
            }
        );

        // League shares the tie for 1st -> interval (0, 1), NOT GuaranteedFirst.
        let cert_league = evaluate_win_dominance(&tie_q, &league);
        assert_eq!(
            cert_league,
            RankCertificate {
                dominance: TerminalDominance::TerminalUndominated,
                min_place: 0,
                max_place: 1,
                self_draw: true,
            }
        );

        // Discard win (Ron) is NEVER dominant, even when sole 1st or sole 4th.
        let mut ron_first = base_query();
        ron_first.self_draw = false;
        ron_first.winning_seat = 0;
        ron_first.discard_seat = 1;
        ron_first.base_han = 5;
        ron_first.base_fu = 30;
        ron_first.seat_points = [35_000, 25_000, 20_000, 20_000];
        let rf_cert = evaluate_win_dominance(&ron_first, &ord);
        assert_eq!(rf_cert.dominance, TerminalDominance::TerminalUndominated);
        assert_eq!((rf_cert.min_place, rf_cert.max_place), (0, 0));
        assert!(!rf_cert.self_draw);
        assert!(!rf_cert.is_dominant());

        // Ordinal vs blended vs league for sole 4th-place self-draw (2 han 30 fu = 500/1000).
        let mut last_q = base_query();
        last_q.dealer_seat = 1;
        last_q.winning_seat = 3;
        last_q.self_draw = true;
        last_q.base_han = 2;
        last_q.base_fu = 30;
        last_q.seat_points = [35_000, 30_000, 25_000, 10_000];
        assert_eq!(
            evaluate_win_dominance(&last_q, &ord),
            RankCertificate {
                dominance: TerminalDominance::GuaranteedLast,
                min_place: 3,
                max_place: 3,
                self_draw: true,
            }
        );
        assert_eq!(
            evaluate_win_dominance(&last_q, &blend),
            RankCertificate {
                dominance: TerminalDominance::TerminalUndominated,
                min_place: 3,
                max_place: 3,
                self_draw: true,
            }
        );
        assert_eq!(
            evaluate_win_dominance(&last_q, &league),
            RankCertificate {
                dominance: TerminalDominance::TerminalUndominated,
                min_place: 3,
                max_place: 3,
                self_draw: true,
            }
        );

        // Same sole 4th-place hand won by Ron is TerminalUndominated even under pure ordinal.
        let mut ron_last = last_q;
        ron_last.self_draw = false;
        ron_last.discard_seat = 0;
        assert_eq!(
            evaluate_win_dominance(&ron_last, &ord),
            RankCertificate {
                dominance: TerminalDominance::TerminalUndominated,
                min_place: 3,
                max_place: 3,
                self_draw: false,
            }
        );

        // Ura-dora check (South-4, dealer = 0 -> starting East = 1; winner = seat 3).
        // 0 ura (4 han 30 fu, 3900/2000): [32100, 28000, 20000, 19900] -> place 3.
        // 1 ura (5 han, 4000/2000):       [32000, 28000, 20000, 20000] -> seat 2 wins tie -> place 3.
        // 2 ura (6 han, 6000/3000):       [30000, 27000, 19000, 24000] -> place 2.
        let mut ura_q = base_query();
        ura_q.round_wind = 1;
        ura_q.hand_number = 4;
        ura_q.dealer_seat = 0;
        ura_q.winning_seat = 3;
        ura_q.self_draw = true;
        ura_q.base_han = 4;
        ura_q.base_fu = 30;
        ura_q.has_ura = true;
        ura_q.indicator_count = 1;
        ura_q.seat_points = [36_000, 30_000, 22_000, 12_000];
        ura_q.winner_kinds[dora_next_kind(1)] = 1;
        ura_q.winner_kinds[dora_next_kind(2)] = 2;

        // Insufficient unseen tiles -> UNCERTIFIED.
        assert_eq!(
            evaluate_win_dominance(&ura_q, &ord),
            RankCertificate::UNCERTIFIED
        );

        // Feasible ura in {0, 1}: both give place 3 -> GuaranteedLast.
        ura_q.unseen_kinds[0] = 1;
        ura_q.unseen_kinds[1] = 1;
        assert_eq!(
            evaluate_win_dominance(&ura_q, &ord),
            RankCertificate {
                dominance: TerminalDominance::GuaranteedLast,
                min_place: 3,
                max_place: 3,
                self_draw: true,
            }
        );

        // Feasible ura in {0, 2}: interval widens to (2, 3) -> TerminalUndominated.
        ura_q.unseen_kinds[1] = 0;
        ura_q.unseen_kinds[2] = 1;
        assert_eq!(
            evaluate_win_dominance(&ura_q, &ord),
            RankCertificate {
                dominance: TerminalDominance::TerminalUndominated,
                min_place: 2,
                max_place: 3,
                self_draw: true,
            }
        );

        // Partial termination across ura: 0 ura ends at 29,900 (no end), 1 ura hits 30,000 (1st).
        let mut term_q = base_query();
        term_q.round_wind = 1;
        term_q.hand_number = 4;
        term_q.dealer_seat = 3;
        term_q.winning_seat = 0;
        term_q.self_draw = true;
        term_q.base_han = 4;
        term_q.base_fu = 30;
        term_q.has_ura = true;
        term_q.indicator_count = 1;
        term_q.seat_points = [22_000, 26_000, 26_000, 26_000];
        term_q.winner_kinds[dora_next_kind(1)] = 1;
        term_q.unseen_kinds[0] = 1;
        term_q.unseen_kinds[1] = 1;
        assert_eq!(
            evaluate_win_dominance(&term_q, &ord),
            RankCertificate::UNCERTIFIED
        );

        // When every unseen indicator guarantees 1 ura hit, termination and 1st are certified.
        term_q.unseen_kinds[0] = 0;
        assert_eq!(
            evaluate_win_dominance(&term_q, &ord),
            RankCertificate {
                dominance: TerminalDominance::GuaranteedFirst,
                min_place: 0,
                max_place: 0,
                self_draw: true,
            }
        );

        // Fast path: 0-ura self-draw sole 1st certifies GuaranteedFirst without scanning unseen.
        let mut fast_q = tie_q;
        fast_q.has_ura = true;
        fast_q.indicator_count = 1;
        fast_q.unseen_kinds = [0; TILE_KINDS];
        assert_eq!(
            evaluate_win_dominance(&fast_q, &ord).dominance,
            TerminalDominance::GuaranteedFirst
        );

        // Yakuman and base_han >= max_non_yakuman_han bypass ura unseen checks.
        let mut cap_q = base_query();
        cap_q.dealer_seat = 0;
        cap_q.winning_seat = 2;
        cap_q.discard_seat = 1;
        cap_q.self_draw = false;
        cap_q.has_ura = true;
        cap_q.indicator_count = 2;
        cap_q.seat_points = [30_000, 30_000, 15_000, 25_000];
        cap_q.base_han = 12;
        cap_q.base_fu = 30;
        // League caps non-yakuman at 12 -> bypasses empty unseen pool.
        assert_eq!(
            evaluate_win_dominance(&cap_q, &league),
            RankCertificate {
                dominance: TerminalDominance::TerminalUndominated,
                min_place: 0,
                max_place: 0,
                self_draw: false,
            }
        );
        // Standard caps at 13 -> 12 han still inspects unseen pool (empty -> UNCERTIFIED).
        assert_eq!(
            evaluate_win_dominance(&cap_q, &ord),
            RankCertificate::UNCERTIFIED
        );
        // At 13 han, standard bypasses unseen pool.
        cap_q.base_han = 13;
        assert_eq!(
            evaluate_win_dominance(&cap_q, &ord),
            RankCertificate {
                dominance: TerminalDominance::TerminalUndominated,
                min_place: 0,
                max_place: 0,
                self_draw: false,
            }
        );

        // Explicit yakuman bypasses unseen pool.
        cap_q.self_draw = true;
        cap_q.base_han = 1;
        cap_q.yakuman = true;
        cap_q.yakuman_factor = 1;
        assert_eq!(
            evaluate_win_dominance(&cap_q, &ord),
            RankCertificate {
                dominance: TerminalDominance::GuaranteedFirst,
                min_place: 0,
                max_place: 0,
                self_draw: true,
            }
        );
    }

    #[test]
    fn enforce_logit_margin_handles_ties_masks_extremes_and_nonfinite() {
        let mut empty: [f32; 0] = [];
        assert!(!enforce_logit_margin(&mut empty, &[], 0, true));

        let mut mismatch = [1.0, 2.0];
        assert!(!enforce_logit_margin(&mut mismatch, &[true], 0, true));
        assert!(!enforce_logit_margin(&mut mismatch, &[true, true], 2, true));
        assert!(!enforce_logit_margin(
            &mut mismatch,
            &[false, true],
            0,
            true
        ));

        // No other finite allowed logits.
        let mut only_pivot = [f32::NAN, f32::INFINITY, 10.0, f32::NEG_INFINITY];
        let mask = [true, true, false, true];
        assert!(!enforce_logit_margin(&mut only_pivot, &mask, 0, true));
        assert!(only_pivot[0].is_nan());

        // require_max = true: ignores disallowed larger logit, breaks tie by 1 ULP, idempotent.
        let mut logits = [1.5, 1.5, 99.0, -3.0];
        let allowed = [true, true, false, true];
        assert!(enforce_logit_margin(&mut logits, &allowed, 0, true));
        assert_eq!(logits[0].to_bits(), 1.5_f32.next_up().to_bits());
        assert!(!enforce_logit_margin(&mut logits, &allowed, 0, true));

        // Non-finite pivots under require_max = true.
        for bad in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
            let mut v = [bad, 2.0, -1.0];
            assert!(enforce_logit_margin(&mut v, &[true, true, true], 0, true));
            assert_eq!(v[0].to_bits(), 2.0_f32.next_up().to_bits());
        }

        // Saturation at f32::MAX fallback.
        let mut at_max = [1.0, f32::MAX];
        assert!(enforce_logit_margin(&mut at_max, &[true, true], 0, true));
        assert_eq!(at_max[0].to_bits(), f32::MAX.to_bits());
        assert!(!enforce_logit_margin(&mut at_max, &[true, true], 0, true));

        // require_max = false: lowers strictly below min allowed finite logit.
        let mut low = [0.0, -2.5, -100.0, 4.0];
        let low_allowed = [true, true, false, true];
        assert!(enforce_logit_margin(&mut low, &low_allowed, 0, false));
        assert_eq!(low[0].to_bits(), (-2.5_f32).next_down().to_bits());
        assert!(!enforce_logit_margin(&mut low, &low_allowed, 0, false));

        // Non-finite pivots under require_max = false.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut v = [-4.0, bad, 3.0];
            assert!(enforce_logit_margin(&mut v, &[true, true, true], 1, false));
            assert_eq!(v[1].to_bits(), (-4.0_f32).next_down().to_bits());
        }

        // Saturation at f32::MIN fallback.
        let mut at_min = [0.0, f32::MIN];
        assert!(enforce_logit_margin(&mut at_min, &[true, true], 0, false));
        assert_eq!(at_min[0].to_bits(), f32::MIN.to_bits());
        assert!(!enforce_logit_margin(&mut at_min, &[true, true], 0, false));
    }

    #[test]
    fn project_star_isotonic_kkt_and_edge_cases() {
        // Out-of-bounds and non-finite pivots leave slice untouched.
        let mut oob = [1.0, 2.0];
        assert!(!project_star_isotonic(&mut oob, 2, true));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut v = [bad, 5.0, -5.0];
            assert!(!project_star_isotonic(&mut v, 0, true));
            assert!(!project_star_isotonic(&mut v, 0, false));
            assert_eq!(v[1].to_bits(), 5.0_f32.to_bits());
            assert_eq!(v[2].to_bits(), (-5.0_f32).to_bits());
        }

        // Already-feasible slices (including ties and non-finite bystanders) return false.
        let mut ok_max = [3.0, 3.0, -1.0, f32::NAN, f32::INFINITY];
        assert!(!project_star_isotonic(&mut ok_max, 0, true));
        let mut ok_min = [-2.0, -2.0, 5.0, f32::NAN, f32::NEG_INFINITY];
        assert!(!project_star_isotonic(&mut ok_min, 0, false));

        // Exact analytical examples.
        let mut ex1 = [0.0, 2.0, 0.5, f32::NAN, f32::INFINITY];
        let ex1_orig = ex1;
        assert!(project_star_isotonic(&mut ex1, 0, true));
        assert_eq!(ex1[0].to_bits(), 1.0_f32.to_bits());
        assert_eq!(ex1[1].to_bits(), 1.0_f32.to_bits());
        assert_eq!(ex1[2].to_bits(), 0.5_f32.to_bits());
        assert_star_kkt(&ex1_orig, &ex1, 0, true);

        let mut ex2 = [1.0, -2.0, 0.2, f32::NEG_INFINITY];
        let ex2_orig = ex2;
        assert!(project_star_isotonic(&mut ex2, 0, false));
        assert_eq!(ex2[0].to_bits(), (-0.5_f32).to_bits());
        assert_eq!(ex2[1].to_bits(), (-0.5_f32).to_bits());
        assert_eq!(ex2[2].to_bits(), 0.2_f32.to_bits());
        assert_star_kkt(&ex2_orig, &ex2, 0, false);

        // 1-ULP midpoint rounding (even and odd LSB).
        let a = 1.0_f32;
        let b = a.next_up();
        let c = b.next_up();
        for (pair, is_max) in [
            ([a, b], true),
            ([b, c], true),
            ([b, a], false),
            ([c, b], false),
        ] {
            let mut v = pair;
            assert!(project_star_isotonic(&mut v, 0, is_max));
            assert_star_kkt(&pair, &v, 0, is_max);
        }

        // Randomized KKT and local-optimality verification with mixed finite/non-finite entries.
        let mut seed = 0x1357_9BDF_u32;
        for case in 0..120 {
            let len = 1 + ((next_u32(&mut seed) as usize) % 16);
            let pivot_idx = (next_u32(&mut seed) as usize) % len;
            let pivot_is_max = (case & 1) == 0;

            let mut orig = Vec::with_capacity(len);
            for i in 0..len {
                let tag = next_u32(&mut seed) % 20;
                if i != pivot_idx && tag == 0 {
                    orig.push(f32::NAN);
                } else if i != pivot_idx && tag == 1 {
                    orig.push(f32::INFINITY);
                } else if i != pivot_idx && tag == 2 {
                    orig.push(f32::NEG_INFINITY);
                } else {
                    let raw = (next_u32(&mut seed) % 10_001) as f32;
                    orig.push((raw / 100.0) - 50.0);
                }
            }

            let mut proj = orig.clone();
            let had_violation = orig.iter().enumerate().any(|(i, &v)| {
                i != pivot_idx
                    && v.is_finite()
                    && ((pivot_is_max && v > orig[pivot_idx])
                        || (!pivot_is_max && v < orig[pivot_idx]))
            });
            let changed = project_star_isotonic(&mut proj, pivot_idx, pivot_is_max);
            assert_eq!(changed, had_violation);
            assert_star_kkt(&orig, &proj, pivot_idx, pivot_is_max);

            // Verify no feasible single-coordinate perturbation beats the L2 distance.
            let base_dist = sq_dist_finite(&orig, &proj);
            let eps = 2e-6 * 50.0 * 50.0 * (len as f64);
            let shift = if pivot_is_max { 0.25_f32 } else { -0.25_f32 };

            let mut cand = proj.clone();
            cand[pivot_idx] += shift;
            assert!(base_dist <= sq_dist_finite(&orig, &cand) + eps);

            for i in 0..len {
                if i == pivot_idx || !proj[i].is_finite() {
                    continue;
                }
                let mut inner = proj.clone();
                inner[i] -= shift;
                assert!(base_dist <= sq_dist_finite(&orig, &inner) + eps);
            }
        }
    }

    #[test]
    fn feasible_ura_bitset_sanma_wraps_1m_9m_and_counts_kita_on_west() {
        // Case 1: Only unseen tiles are 1m (kind 0, 2 copies) and 2p (kind 10, 1 copy).
        // Winner holds 3 copies of 9m (kind 8). In Sanma, 1m wraps to 9m (+3 hits per 1m indicator!).
        let mut unseen = [0u8; TILE_KINDS];
        let mut winner = [0u8; TILE_KINDS];
        unseen[0] = 2; // 1m -> dora 9m
        unseen[10] = 1; // 2p -> dora 3p (0 hits)
        unseen[2] = 4; // absent 3m must be ignored even if passed non-zero
        winner[8] = 3; // 9m
        winner[3] = 4; // absent 4m must not match absent 3m
        // Drawing 1 indicator: either 2p (0 hits) or 1m (3 hits).
        assert_eq!(
            feasible_ura_bitset_sanma(&unseen, &winner, 0, 1),
            (1 << 0) | (1 << 3)
        );
        // Drawing 2 indicators: (1m, 2p) -> 3 hits or (1m, 1m) -> 6 hits.
        assert_eq!(
            feasible_ura_bitset_sanma(&unseen, &winner, 0, 2),
            (1 << 3) | (1 << 6)
        );

        // Case 2: West indicator (kind 29) flips North (kind 30); winner has 1 North in hand + 2 extracted Kitas = 3 hits!
        let mut unseen2 = [0u8; TILE_KINDS];
        let mut winner2 = [0u8; TILE_KINDS];
        unseen2[29] = 2; // West -> North
        unseen2[31] = 1; // Haku -> Hatsu (0 hits)
        winner2[30] = 1; // 1 concealed North
        // 2 extracted Kitas -> total 3 hits per West indicator.
        assert_eq!(
            feasible_ura_bitset_sanma(&unseen2, &winner2, 2, 1),
            (1 << 0) | (1 << 3)
        );
        assert_eq!(
            feasible_ura_bitset_sanma(&unseen2, &winner2, 2, 2),
            (1 << 3) | (1 << 6)
        );
    }

    #[test]
    fn evaluate_win_dominance_sanma_tsumozon_40k_s3_and_kita_ura_certification() {
        let policy = MatchPolicy::ordinal_standard();

        // South-3 All-Last: dealer = seat 2, winner = seat 0 (child), scores [29_000, 38_000, 38_000].
        // Child mangan tsumo in Sanma pays 4000/2000 = +6_000 (NOT +8_000 like 4P!):
        // seat 0 -> 35_000, seat 1 -> 36_000, seat 2 (dealer) -> 34_000 -> max score 36_000 < 40_000 -> West extension!
        let mut unseen = [0u8; TILE_KINDS];
        unseen[29] = 1; // West -> North
        unseen[31] = 3; // blank
        let winner_kinds = [0u8; TILE_KINDS];
        let mut q = WinQuerySanma {
            round_wind: 1,
            hand_number: 3,
            dealer_seat: 2,
            repeat_counter: 0,
            deposit_sticks: 0,
            seat_points: [29_000, 38_000, 38_000],
            winning_seat: 0,
            discard_seat: 0,
            self_draw: true,
            base_han: 5, // Mangan
            base_fu: 30,
            yakuman: false,
            yakuman_factor: 1,
            has_ura: false,
            indicator_count: 1,
            winner_kita_count: 3,
            unseen_kinds: unseen,
            winner_kinds,
        };
        let post_mangan = apply_single_win_sanma(&q, 5, 30, false, 1, &policy);
        assert_eq!(post_mangan, [35_000, 36_000, 34_000]);
        assert!(!match_ends_on_win_sanma(
            1,
            3,
            2,
            false,
            &post_mangan,
            &policy
        ));
        assert_eq!(
            evaluate_win_dominance_sanma(&q, &policy),
            RankCertificate::UNCERTIFIED
        );

        // Now seat 1 has 42_000 and seat 2 (dealer) has 42_000, seat 0 has 21_000 (3rd).
        // Base 4 han 30 fu child tsumo (2000/3900 = +5900 -> 26_900, 40_000, 38_100 -> max 40_000, 3rd guaranteed!).
        // With `has_ura=true` and `winner_kita_count=3`, if West flips North (+3 ura -> 7 han haneman 3000/6000 = +9000 -> 30_000, 39_000, 36_000),
        // max score drops below 40_000 -> enters West (not guaranteed last!).
        q.seat_points = [21_000, 42_000, 42_000];
        q.base_han = 4;
        q.has_ura = false;
        let cert_no_ura = evaluate_win_dominance_sanma(&q, &policy);
        assert_eq!(cert_no_ura.dominance, TerminalDominance::GuaranteedLast);
        assert_eq!((cert_no_ura.min_place, cert_no_ura.max_place), (2, 2));

        // Enabling ura with 3 Kitas detects the West->North Haneman jump that drops seat 1 below 40k!
        q.has_ura = true;
        assert_eq!(
            evaluate_win_dominance_sanma(&q, &policy),
            RankCertificate::UNCERTIFIED
        );

        // Now seat 0 has 36_000, seat 1 has 34_000, seat 2 has 35_000, 5 han tsumo -> [42_000, 32_000, 31_000] -> GuaranteedFirst!
        q.seat_points = [36_000, 34_000, 35_000];
        q.base_han = 5;
        let cert_first = evaluate_win_dominance_sanma(&q, &policy);
        assert_eq!(cert_first.dominance, TerminalDominance::GuaranteedFirst);
        assert_eq!((cert_first.min_place, cert_first.max_place), (0, 0));

        // Guard rails: indicator_count > MAX_INDICATOR_PAIRS, invalid seat, Ron winner == discarder, and extreme honba.
        let mut q_bad = q;
        q_bad.has_ura = true;
        q_bad.base_han = 3;
        q_bad.indicator_count = MAX_INDICATOR_PAIRS + 1;
        assert_eq!(
            evaluate_win_dominance_sanma(&q_bad, &policy),
            RankCertificate::UNCERTIFIED
        );
        assert_eq!(feasible_ura_bitset_sanma(&unseen, &winner_kinds, 0, 6), 0);

        let mut q_oob = q;
        q_oob.winning_seat = 3;
        assert_eq!(
            evaluate_win_dominance_sanma(&q_oob, &policy),
            RankCertificate::UNCERTIFIED
        );

        let mut q_self_ron = q;
        q_self_ron.self_draw = false;
        q_self_ron.discard_seat = q_self_ron.winning_seat;
        assert_eq!(
            evaluate_win_dominance_sanma(&q_self_ron, &policy),
            RankCertificate::UNCERTIFIED
        );

        let mut q_huge_honba = q;
        q_huge_honba.repeat_counter = u32::MAX;
        let settled_huge = apply_single_win_sanma(&q_huge_honba, 3, 30, false, 1, &policy);
        assert!(settled_huge[0] >= q_huge_honba.seat_points[0]);

        // SanmaMatchPolicy West-round termination when west_extension = false and Tonpuu support.
        let mut no_west = SanmaMatchPolicy::tenhou_ordinal();
        no_west.west_extension = false;
        assert!(match_ends_on_win_sanma_with_policy(
            2,
            1,
            0,
            false,
            &[35_000, 35_000, 35_000],
            &no_west
        ));
        let mut tonpuu = SanmaMatchPolicy::tenhou_ordinal();
        tonpuu.is_tonpuu = true;
        assert!(match_ends_on_win_sanma_with_policy(
            0,
            3,
            2,
            false,
            &[42_000, 33_000, 30_000],
            &tonpuu
        ));
    }
}
