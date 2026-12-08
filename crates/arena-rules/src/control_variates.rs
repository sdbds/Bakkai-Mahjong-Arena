//! Pre-event conditional zero-mean control variates for single-hand rollouts.
//!
//! Each observation records a martingale difference increment
//! `delta_t = X_t - E[X_t | F_{t-}]` conditioned on the strictly pre-event
//! unseen tile pool, so `E[delta_t | F_{t-}] = 0` and therefore
//! `E[sum_t delta_t] = 0` across adaptive multi-step trajectories. Downstream
//! ridge regression can use these six exogenous components to cancel draw and
//! dora luck variance without introducing bias.

use arena_lut::lut::dora_next_kind;

const TILE_KINDS: usize = 34;
const SEAT_COUNT: usize = 4;
const TILE_BITSET_MASK: u64 = (1_u64 << TILE_KINDS) - 1;

/// Number of control variate components tracked per hand rollout.
pub const VARIATE_COUNT: usize = 6;

/// Fixed slot index for each exogenous control variate component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum VariateSlot {
    KanDoraSelf = 0,
    KanDoraOthers = 1,
    TsumoSelf = 2,
    TsumoOthers = 3,
    HandAdvanceSelf = 4,
    UraResidual = 5,
}

impl VariateSlot {
    /// Returns the array index corresponding to this control variate slot.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Canonical labels aligned with [`VariateSlot`].
pub const VARIATE_LABELS: [&str; VARIATE_COUNT] = [
    "kan_dora_self",
    "kan_dora_others",
    "tsumo_self",
    "tsumo_others",
    "hand_advance_self",
    "ura_residual",
];

/// Six-component `f64` accumulator of strictly pre-event conditional zero-mean
/// control variates over a single hand rollout.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RolloutControlVariates {
    totals: [f64; VARIATE_COUNT],
}

impl RolloutControlVariates {
    /// Creates an accumulator with all components initialized to `0.0`.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            totals: [0.0; VARIATE_COUNT],
        }
    }

    /// Returns a shared reference to the accumulated `f64` totals.
    #[inline]
    #[must_use]
    pub const fn totals(&self) -> &[f64; VARIATE_COUNT] {
        &self.totals
    }

    /// Returns a mutable reference to the accumulated `f64` totals.
    #[inline]
    pub fn totals_mut(&mut self) -> &mut [f64; VARIATE_COUNT] {
        &mut self.totals
    }

    /// Converts the accumulated `f64` totals into `f32`.
    #[inline]
    #[must_use]
    pub fn to_f32(&self) -> [f32; VARIATE_COUNT] {
        self.totals.map(|value| value as f32)
    }

    /// Records the centered dora-hit shock from revealing a kan-dora indicator
    /// sampled uniformly from `unseen_before`.
    ///
    /// Accumulates `self_hits(revealed) - E[self_hits(U)]` into
    /// [`VariateSlot::KanDoraSelf`] and `other_hits(revealed) - E[other_hits(U)]`
    /// into [`VariateSlot::KanDoraOthers`]. Acts as a no-op if
    /// `revealed_indicator >= 34`, `observer_seat >= 4`, or `unseen_before` is
    /// empty.
    pub fn observe_kan_dora(
        &mut self,
        unseen_before: &[u8; 34],
        seat_holdings: &[[u8; 34]; 4],
        observer_seat: usize,
        revealed_indicator: usize,
    ) {
        if revealed_indicator >= TILE_KINDS || observer_seat >= SEAT_COUNT {
            return;
        }

        let mut total_unseen = 0_u64;
        let mut weighted_self_hits = 0_u64;
        let mut weighted_other_hits = 0_u64;

        for (kind, &count) in unseen_before.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let count_u64 = u64::from(count);
            total_unseen += count_u64;
            let dora_kind = dora_next_kind(kind as u8);
            let (self_hits, other_hits) = split_seat_hits(seat_holdings, observer_seat, dora_kind);
            weighted_self_hits += count_u64 * self_hits;
            weighted_other_hits += count_u64 * other_hits;
        }

        if total_unseen == 0 {
            return;
        }

        let revealed_dora = dora_next_kind(revealed_indicator as u8);
        let (realized_self, realized_other) =
            split_seat_hits(seat_holdings, observer_seat, revealed_dora);

        let denom = total_unseen as f64;
        let expected_self = (weighted_self_hits as f64) / denom;
        let expected_other = (weighted_other_hits as f64) / denom;

        self.totals[VariateSlot::KanDoraSelf.index()] += (realized_self as f64) - expected_self;
        self.totals[VariateSlot::KanDoraOthers.index()] += (realized_other as f64) - expected_other;
    }

    /// Records the centered Bernoulli draw indicator for whether the observer's
    /// draw advances shanten, accumulating into [`VariateSlot::HandAdvanceSelf`].
    ///
    /// Acts as a no-op if `drawn_kind >= 34`, `improving_bitset == 0` (or has
    /// no bits set in `0..34`), or `unseen_before` is empty.
    pub fn observe_shanten_draw(
        &mut self,
        unseen_before: &[u8; 34],
        improving_bitset: u64,
        drawn_kind: usize,
    ) {
        let Some(residual) = centered_bernoulli_draw(unseen_before, improving_bitset, drawn_kind)
        else {
            return;
        };
        self.totals[VariateSlot::HandAdvanceSelf.index()] += residual;
    }

    /// Records a scaled, centered Bernoulli self-draw winning indicator into
    /// [`VariateSlot::TsumoSelf`] if `is_observer` is `true`, or
    /// [`VariateSlot::TsumoOthers`] otherwise.
    ///
    /// Acts as a no-op if `drawn_kind >= 34`, `win_bitset == 0` (or has no bits
    /// set in `0..34`), `scale == 0.0`, or `unseen_before` is empty.
    pub fn observe_win_draw(
        &mut self,
        unseen_before: &[u8; 34],
        win_bitset: u64,
        drawn_kind: usize,
        is_observer: bool,
        scale: f64,
    ) {
        if scale == 0.0 {
            return;
        }
        let Some(residual) = centered_bernoulli_draw(unseen_before, win_bitset, drawn_kind) else {
            return;
        };
        let slot = if is_observer {
            VariateSlot::TsumoSelf
        } else {
            VariateSlot::TsumoOthers
        };
        self.totals[slot.index()] += scale * residual;
    }

    /// Records the weighted ura-dora hit residual for `indicator_count`
    /// indicators revealed from `unseen_pool` into [`VariateSlot::UraResidual`].
    ///
    /// By linearity of expectation, `E[total_hits | F_{t-}]` equals
    /// `indicator_count * (1 / N) * sum_k unseen_pool[k] * winner_holdings[dora_next_kind(k)]`
    /// even when multiple indicators are sampled without replacement.
    ///
    /// Acts as a no-op if `indicator_count == 0`, `weight == 0.0`, or
    /// `unseen_pool` is empty.
    pub fn observe_ura_residual(
        &mut self,
        unseen_pool: &[u8; 34],
        winner_holdings: &[u8; 34],
        indicator_count: usize,
        realized_hits: usize,
        weight: f64,
    ) {
        if indicator_count == 0 || weight == 0.0 {
            return;
        }

        let mut total_unseen = 0_u64;
        let mut weighted_hits = 0_u64;
        for (kind, &count) in unseen_pool.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let count_u64 = u64::from(count);
            total_unseen += count_u64;
            let dora_kind = dora_next_kind(kind as u8);
            weighted_hits += count_u64 * u64::from(winner_holdings[dora_kind]);
        }

        if total_unseen == 0 {
            return;
        }

        let expected_total =
            ((indicator_count as f64) * (weighted_hits as f64)) / (total_unseen as f64);
        self.totals[VariateSlot::UraResidual.index()] +=
            weight * ((realized_hits as f64) - expected_total);
    }
}

#[inline]
fn split_seat_hits(
    seat_holdings: &[[u8; TILE_KINDS]; SEAT_COUNT],
    observer_seat: usize,
    tile_kind: usize,
) -> (u64, u64) {
    let mut all_hits = 0_u64;
    for holdings in seat_holdings {
        all_hits += u64::from(holdings[tile_kind]);
    }
    let self_hits = u64::from(seat_holdings[observer_seat][tile_kind]);
    (self_hits, all_hits - self_hits)
}

#[inline]
fn centered_bernoulli_draw(
    unseen_before: &[u8; TILE_KINDS],
    target_bitset: u64,
    drawn_kind: usize,
) -> Option<f64> {
    let valid_bitset = target_bitset & TILE_BITSET_MASK;
    if drawn_kind >= TILE_KINDS || valid_bitset == 0 {
        return None;
    }

    let mut total_unseen = 0_u64;
    let mut hits_in_pool = 0_u64;
    for (kind, &count) in unseen_before.iter().enumerate() {
        let count_u64 = u64::from(count);
        total_unseen += count_u64;
        if (valid_bitset & (1_u64 << kind)) != 0 {
            hits_in_pool += count_u64;
        }
    }

    if total_unseen == 0 {
        return None;
    }

    let indicator = if (valid_bitset & (1_u64 << drawn_kind)) != 0 {
        1.0
    } else {
        0.0
    };
    Some(indicator - (hits_in_pool as f64) / (total_unseen as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-12;

    fn expand_pool(pool: &[u8; TILE_KINDS]) -> Vec<usize> {
        let mut tiles = Vec::new();
        for (kind, &count) in pool.iter().enumerate() {
            for _ in 0..count {
                tiles.push(kind);
            }
        }
        tiles
    }

    fn population_variance(values: &[f64]) -> f64 {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        values
            .iter()
            .map(|&value| (value - mean) * (value - mean))
            .sum::<f64>()
            / n
    }

    #[test]
    fn slot_indices_labels_and_accessors() {
        const ZERO: RolloutControlVariates = RolloutControlVariates::new();
        const ZERO_TOTALS: &[f64; VARIATE_COUNT] = ZERO.totals();
        const KAN_SELF_IDX: usize = VariateSlot::KanDoraSelf.index();

        assert_eq!(VARIATE_COUNT, 6);
        assert_eq!(KAN_SELF_IDX, 0);
        assert_eq!(ZERO, RolloutControlVariates::default());
        assert_eq!(
            ZERO_TOTALS.map(f64::to_bits),
            [0.0_f64; VARIATE_COUNT].map(f64::to_bits)
        );

        let expected = [
            (VariateSlot::KanDoraSelf, 0, "kan_dora_self"),
            (VariateSlot::KanDoraOthers, 1, "kan_dora_others"),
            (VariateSlot::TsumoSelf, 2, "tsumo_self"),
            (VariateSlot::TsumoOthers, 3, "tsumo_others"),
            (VariateSlot::HandAdvanceSelf, 4, "hand_advance_self"),
            (VariateSlot::UraResidual, 5, "ura_residual"),
        ];

        for (slot, idx, label) in expected {
            assert_eq!(slot.index(), idx);
            assert_eq!(slot as usize, idx);
            assert_eq!(VARIATE_LABELS[idx], label);
        }

        let mut cv = RolloutControlVariates::new();
        let values = [0.25, -1.5, 2.75, -3.125, 4.5, -0.0625];
        *cv.totals_mut() = values;
        assert_eq!(cv.totals().map(f64::to_bits), values.map(f64::to_bits));
        assert_eq!(
            cv.to_f32().map(f32::to_bits),
            values.map(|v| (v as f32).to_bits())
        );
    }

    #[test]
    fn kan_dora_zero_conditional_expectation_all_seats() {
        let mut unseen_before = [0_u8; 34];
        unseen_before[0] = 2;
        unseen_before[3] = 4;
        unseen_before[8] = 1;
        unseen_before[13] = 3;
        unseen_before[17] = 2;
        unseen_before[22] = 1;
        unseen_before[26] = 3;
        unseen_before[27] = 2;
        unseen_before[30] = 4;
        unseen_before[31] = 1;
        unseen_before[33] = 2;

        let total_unseen: u64 = unseen_before.iter().map(|&c| u64::from(c)).sum();
        assert_eq!(total_unseen, 25);

        let mut seat_holdings = [[0_u8; 34]; 4];
        seat_holdings[0][dora_next_kind(0)] = 2;
        seat_holdings[0][dora_next_kind(8)] = 1;
        seat_holdings[0][dora_next_kind(26)] = 3;
        seat_holdings[0][dora_next_kind(33)] = 1;

        seat_holdings[1][dora_next_kind(0)] = 1;
        seat_holdings[1][dora_next_kind(3)] = 4;
        seat_holdings[1][dora_next_kind(17)] = 2;
        seat_holdings[1][dora_next_kind(30)] = 2;

        seat_holdings[2][dora_next_kind(13)] = 2;
        seat_holdings[2][dora_next_kind(17)] = 1;
        seat_holdings[2][dora_next_kind(22)] = 3;
        seat_holdings[2][dora_next_kind(31)] = 2;

        seat_holdings[3][dora_next_kind(8)] = 1;
        seat_holdings[3][dora_next_kind(13)] = 2;
        seat_holdings[3][dora_next_kind(27)] = 4;
        seat_holdings[3][dora_next_kind(33)] = 2;

        let zero_bits = 0.0_f64.to_bits();
        for observer_seat in 0..SEAT_COUNT {
            let mut sum_self = 0.0;
            let mut sum_others = 0.0;
            let mut sq_self = 0.0;
            let mut sq_others = 0.0;

            for (indicator, &count) in unseen_before.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                let mut cv = RolloutControlVariates::new();
                cv.observe_kan_dora(&unseen_before, &seat_holdings, observer_seat, indicator);
                let totals = cv.totals();

                let ds = totals[VariateSlot::KanDoraSelf.index()];
                let do_ = totals[VariateSlot::KanDoraOthers.index()];
                let weight = f64::from(count);
                sum_self += weight * ds;
                sum_others += weight * do_;
                sq_self += weight * ds * ds;
                sq_others += weight * do_ * do_;

                assert_eq!(totals[VariateSlot::TsumoSelf.index()].to_bits(), zero_bits);
                assert_eq!(
                    totals[VariateSlot::TsumoOthers.index()].to_bits(),
                    zero_bits
                );
                assert_eq!(
                    totals[VariateSlot::HandAdvanceSelf.index()].to_bits(),
                    zero_bits
                );
                assert_eq!(
                    totals[VariateSlot::UraResidual.index()].to_bits(),
                    zero_bits
                );
            }

            let mean_self = sum_self / (total_unseen as f64);
            let mean_others = sum_others / (total_unseen as f64);
            assert!(
                mean_self.abs() < TOL,
                "seat {observer_seat} KanDoraSelf mean = {mean_self}"
            );
            assert!(
                mean_others.abs() < TOL,
                "seat {observer_seat} KanDoraOthers mean = {mean_others}"
            );
            assert!(sq_self > 0.0);
            assert!(sq_others > 0.0);
        }

        // Cross-seat invariance: self + others equals table-wide dora residual.
        for (indicator, &count) in unseen_before.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let mut base_sum = 0.0;
            for observer_seat in 0..SEAT_COUNT {
                let mut cv = RolloutControlVariates::new();
                cv.observe_kan_dora(&unseen_before, &seat_holdings, observer_seat, indicator);
                let combined = cv.totals()[VariateSlot::KanDoraSelf.index()]
                    + cv.totals()[VariateSlot::KanDoraOthers.index()];
                if observer_seat == 0 {
                    base_sum = combined;
                } else {
                    assert!((combined - base_sum).abs() < TOL);
                }
            }
        }
    }

    #[test]
    fn kan_dora_exact_values_and_deterministic_pool() {
        let d0 = dora_next_kind(0);
        let d1 = dora_next_kind(1);
        assert_ne!(d0, d1);

        let mut unseen = [0_u8; 34];
        unseen[0] = 1;
        unseen[1] = 3;

        let mut holdings = [[0_u8; 34]; 4];
        holdings[1][d0] = 3;
        holdings[1][d1] = 1;
        holdings[0][d0] = 1;
        holdings[2][d1] = 2;
        holdings[3][d1] = 1;

        let mut cv0 = RolloutControlVariates::new();
        cv0.observe_kan_dora(&unseen, &holdings, 1, 0);
        assert!((cv0.totals()[VariateSlot::KanDoraSelf.index()] - 1.5).abs() < TOL);
        assert!((cv0.totals()[VariateSlot::KanDoraOthers.index()] - (-1.5)).abs() < TOL);

        let mut cv1 = RolloutControlVariates::new();
        cv1.observe_kan_dora(&unseen, &holdings, 1, 1);
        assert!((cv1.totals()[VariateSlot::KanDoraSelf.index()] - (-0.5)).abs() < TOL);
        assert!((cv1.totals()[VariateSlot::KanDoraOthers.index()] - 0.5).abs() < TOL);

        let mut balanced = RolloutControlVariates::new();
        balanced.observe_kan_dora(&unseen, &holdings, 1, 0);
        for _ in 0..3 {
            balanced.observe_kan_dora(&unseen, &holdings, 1, 1);
        }
        assert!(balanced.totals()[VariateSlot::KanDoraSelf.index()].abs() < TOL);
        assert!(balanced.totals()[VariateSlot::KanDoraOthers.index()].abs() < TOL);

        let mut single = [0_u8; 34];
        single[0] = 2;
        let mut det = RolloutControlVariates::new();
        det.observe_kan_dora(&single, &holdings, 1, 0);
        assert_eq!(
            det.totals()[VariateSlot::KanDoraSelf.index()].to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            det.totals()[VariateSlot::KanDoraOthers.index()].to_bits(),
            0.0_f64.to_bits()
        );
    }

    #[test]
    fn shanten_draw_zero_expectation_variance_and_high_bit_masking() {
        let mut unseen = [0_u8; 34];
        unseen[0] = 2;
        unseen[1] = 3;
        unseen[5] = 1;
        unseen[7] = 1;
        unseen[15] = 4;
        unseen[24] = 2;
        unseen[32] = 1;
        unseen[33] = 3;
        let total_unseen = 17.0_f64;

        // Includes bit 0, bit 33, and bit 10 (absent from pool).
        let improving = (1_u64 << 0) | (1_u64 << 10) | (1_u64 << 15) | (1_u64 << 33);
        let p = (2.0 + 4.0 + 3.0) / total_unseen;

        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        let zero_bits = 0.0_f64.to_bits();

        for (drawn, &count) in unseen.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let mut cv = RolloutControlVariates::new();
            cv.observe_shanten_draw(&unseen, improving, drawn);
            let delta = cv.totals()[VariateSlot::HandAdvanceSelf.index()];

            let expected_delta = if (improving & (1_u64 << drawn)) != 0 {
                1.0 - p
            } else {
                -p
            };
            assert!((delta - expected_delta).abs() < TOL);

            // Upper bits >= 34 must not affect residuals.
            let mut polluted = RolloutControlVariates::new();
            polluted.observe_shanten_draw(
                &unseen,
                improving | (1_u64 << 34) | (1_u64 << 63),
                drawn,
            );
            assert_eq!(
                polluted.totals()[VariateSlot::HandAdvanceSelf.index()].to_bits(),
                delta.to_bits()
            );

            for (slot, &val) in cv.totals().iter().enumerate() {
                if slot != VariateSlot::HandAdvanceSelf.index() {
                    assert_eq!(val.to_bits(), zero_bits);
                }
            }

            let weight = f64::from(count);
            sum += weight * delta;
            sum_sq += weight * delta * delta;
        }

        let mean = sum / total_unseen;
        let variance = sum_sq / total_unseen;
        assert!(mean.abs() < TOL, "HandAdvanceSelf mean = {mean}");
        assert!((variance - p * (1.0 - p)).abs() < TOL);
    }

    #[test]
    fn win_draw_zero_expectation_and_variance_self_and_others() {
        let mut unseen = [0_u8; 34];
        unseen[2] = 3;
        unseen[6] = 1;
        unseen[9] = 4;
        unseen[18] = 2;
        unseen[25] = 3;
        unseen[29] = 4;
        unseen[33] = 2;
        let total_unseen = 19.0_f64;

        let win_bitset = (1_u64 << 6) | (1_u64 << 18) | (1_u64 << 33);
        let p = (1.0 + 2.0 + 2.0) / total_unseen;
        let zero_bits = 0.0_f64.to_bits();

        for (is_observer, target_slot) in [
            (true, VariateSlot::TsumoSelf),
            (false, VariateSlot::TsumoOthers),
        ] {
            for scale in [1.0_f64, 2.75, -0.5, -12.3] {
                let mut sum = 0.0;
                let mut sum_sq = 0.0;

                for (drawn, &count) in unseen.iter().enumerate() {
                    if count == 0 {
                        continue;
                    }
                    let mut cv = RolloutControlVariates::new();
                    cv.observe_win_draw(&unseen, win_bitset, drawn, is_observer, scale);
                    let delta = cv.totals()[target_slot.index()];

                    for (slot, &val) in cv.totals().iter().enumerate() {
                        if slot != target_slot.index() {
                            assert_eq!(val.to_bits(), zero_bits);
                        }
                    }

                    let weight = f64::from(count);
                    sum += weight * delta;
                    sum_sq += weight * delta * delta;
                }

                let mean = sum / total_unseen;
                let variance = sum_sq / total_unseen;
                let expected_var = scale * scale * p * (1.0 - p);
                assert!(
                    mean.abs() < TOL,
                    "slot {:?} scale {scale} mean = {mean}",
                    target_slot
                );
                assert!((variance - expected_var).abs() < TOL);
            }
        }
    }

    #[test]
    fn ura_residual_zero_expectation_single_and_pairs_without_replacement() {
        let mut unseen_pool = [0_u8; 34];
        unseen_pool[0] = 3;
        unseen_pool[4] = 2;
        unseen_pool[8] = 4;
        unseen_pool[11] = 1;
        unseen_pool[17] = 2;
        unseen_pool[20] = 3;
        unseen_pool[26] = 1;
        unseen_pool[30] = 2;
        unseen_pool[33] = 2;

        let mut winner_holdings = [0_u8; 34];
        winner_holdings[dora_next_kind(0)] = 2;
        winner_holdings[dora_next_kind(4)] = 3;
        winner_holdings[dora_next_kind(8)] = 1;
        winner_holdings[dora_next_kind(11)] = 4;
        winner_holdings[dora_next_kind(20)] = 2;
        winner_holdings[dora_next_kind(30)] = 1;
        winner_holdings[dora_next_kind(33)] = 1;

        let tiles = expand_pool(&unseen_pool);
        let n = tiles.len();
        assert_eq!(n, 20);

        let tile_hits: Vec<usize> = tiles
            .iter()
            .map(|&kind| usize::from(winner_holdings[dora_next_kind(kind as u8)]))
            .collect();
        let tile_hits_f64: Vec<f64> = tile_hits.iter().map(|&h| h as f64).collect();
        let sigma_sq = population_variance(&tile_hits_f64);
        assert!(sigma_sq > 0.0);

        let zero_bits = 0.0_f64.to_bits();

        for weight in [1.0_f64, -0.25, 3.5] {
            // d = 1 over all individual tiles.
            let mut sum_single = 0.0;
            let mut sq_single = 0.0;
            for &hits in &tile_hits {
                let mut cv = RolloutControlVariates::new();
                cv.observe_ura_residual(&unseen_pool, &winner_holdings, 1, hits, weight);
                let delta = cv.totals()[VariateSlot::UraResidual.index()];
                sum_single += delta;
                sq_single += delta * delta;
            }
            assert!((sum_single / (n as f64)).abs() < TOL);
            assert!((sq_single / (n as f64) - weight * weight * sigma_sq).abs() < TOL);

            // d = 2 sampled WITHOUT replacement over all N * (N - 1) ordered pairs.
            let mut sum_pair = 0.0;
            let mut sq_pair = 0.0;
            let mut pair_count = 0_usize;
            for (i, &h1) in tile_hits.iter().enumerate() {
                for (j, &h2) in tile_hits.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let mut cv = RolloutControlVariates::new();
                    cv.observe_ura_residual(&unseen_pool, &winner_holdings, 2, h1 + h2, weight);
                    let delta = cv.totals()[VariateSlot::UraResidual.index()];

                    for (slot, &val) in cv.totals().iter().enumerate() {
                        if slot != VariateSlot::UraResidual.index() {
                            assert_eq!(val.to_bits(), zero_bits);
                        }
                    }

                    sum_pair += delta;
                    sq_pair += delta * delta;
                    pair_count += 1;
                }
            }
            assert_eq!(pair_count, n * (n - 1));

            let mean_pair = sum_pair / (pair_count as f64);
            let var_pair = sq_pair / (pair_count as f64);
            let with_replacement_var = weight * weight * 2.0 * sigma_sq;
            let expected_srswor_var = with_replacement_var * ((n - 2) as f64) / ((n - 1) as f64);
            assert!(
                mean_pair.abs() < TOL,
                "d=2 weight={weight} mean = {mean_pair}"
            );
            assert!((var_pair - expected_srswor_var).abs() < TOL);
            assert!(var_pair < with_replacement_var);

            // d = N (revealing the entire pool) must have zero residual.
            let all_hits: usize = tile_hits.iter().sum();
            let mut full = RolloutControlVariates::new();
            full.observe_ura_residual(&unseen_pool, &winner_holdings, n, all_hits, weight);
            assert!(full.totals()[VariateSlot::UraResidual.index()].abs() < TOL);
        }
    }

    #[test]
    fn ura_residual_zero_expectation_triples_without_replacement() {
        let mut unseen_pool = [0_u8; 34];
        unseen_pool[0] = 2;
        unseen_pool[5] = 3;
        unseen_pool[12] = 1;
        unseen_pool[27] = 2;
        unseen_pool[33] = 2;

        let mut winner_holdings = [0_u8; 34];
        winner_holdings[dora_next_kind(0)] = 2;
        winner_holdings[dora_next_kind(5)] = 1;
        winner_holdings[dora_next_kind(12)] = 4;
        winner_holdings[dora_next_kind(33)] = 3;

        let tiles = expand_pool(&unseen_pool);
        let n = tiles.len();
        assert_eq!(n, 10);

        let tile_hits: Vec<usize> = tiles
            .iter()
            .map(|&kind| usize::from(winner_holdings[dora_next_kind(kind as u8)]))
            .collect();
        let tile_hits_f64: Vec<f64> = tile_hits.iter().map(|&h| h as f64).collect();
        let sigma_sq = population_variance(&tile_hits_f64);

        let weight = -1.5_f64;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        let mut triple_count = 0_usize;

        for (i, &h1) in tile_hits.iter().enumerate() {
            for (j, &h2) in tile_hits.iter().enumerate() {
                if i == j {
                    continue;
                }
                for (l, &h3) in tile_hits.iter().enumerate() {
                    if l == i || l == j {
                        continue;
                    }
                    let mut cv = RolloutControlVariates::new();
                    cv.observe_ura_residual(
                        &unseen_pool,
                        &winner_holdings,
                        3,
                        h1 + h2 + h3,
                        weight,
                    );
                    let delta = cv.totals()[VariateSlot::UraResidual.index()];
                    sum += delta;
                    sum_sq += delta * delta;
                    triple_count += 1;
                }
            }
        }

        assert_eq!(triple_count, n * (n - 1) * (n - 2));
        let mean = sum / (triple_count as f64);
        let variance = sum_sq / (triple_count as f64);
        let expected_var = weight * weight * 3.0 * sigma_sq * ((n - 3) as f64) / ((n - 1) as f64);
        assert!(mean.abs() < TOL, "d=3 mean = {mean}");
        assert!((variance - expected_var).abs() < TOL);

        // Single-division cancellation: indicator_count == N avoids 1/N rounding drift.
        let mut pool49 = [0_u8; 34];
        pool49[0] = 1;
        pool49[1] = 48;
        let mut single_hit = [0_u8; 34];
        single_hit[dora_next_kind(0)] = 1;
        let mut exact = RolloutControlVariates::new();
        exact.observe_ura_residual(&pool49, &single_hit, 49, 1, 1.0);
        assert_eq!(
            exact.totals()[VariateSlot::UraResidual.index()].to_bits(),
            0.0_f64.to_bits()
        );
    }

    #[test]
    fn martingale_tower_property_across_adaptive_rollout() {
        let mut pool_0 = [0_u8; 34];
        pool_0[0] = 2;
        pool_0[1] = 3;
        pool_0[2] = 2;
        pool_0[3] = 2;
        let n0 = 9_u64;
        let n1 = 8_u64;
        let n2 = 7_u64;
        let n3 = 6_u64;
        let expected_total_weight = n0 * n1 * n2 * n3;

        let improving_mask = (1_u64 << 0) | (1_u64 << 2);
        let win_mask = (1_u64 << 1) | (1_u64 << 3);

        let mut seat_holdings = [[0_u8; 34]; 4];
        seat_holdings[0][dora_next_kind(0)] = 2;
        seat_holdings[0][dora_next_kind(1)] = 1;
        seat_holdings[1][dora_next_kind(2)] = 3;
        seat_holdings[2][dora_next_kind(3)] = 2;

        let mut total_weight = 0_u64;
        let mut weighted_sum = [0.0_f64; VARIATE_COUNT];
        let mut weighted_sq = [0.0_f64; VARIATE_COUNT];

        let mut record = |cv: &RolloutControlVariates, weight: u64| {
            let wf = weight as f64;
            total_weight += weight;
            for ((sum, sq), &val) in weighted_sum
                .iter_mut()
                .zip(weighted_sq.iter_mut())
                .zip(cv.totals().iter())
            {
                *sum += wf * val;
                *sq += wf * val * val;
            }
        };

        for (k1, &raw_c1) in pool_0.iter().enumerate() {
            if raw_c1 == 0 {
                continue;
            }
            let c1 = u64::from(raw_c1);
            let mut cv1 = RolloutControlVariates::new();
            cv1.observe_shanten_draw(&pool_0, improving_mask, k1);

            let mut pool_1 = pool_0;
            pool_1[k1] -= 1;
            let improved = (improving_mask & (1_u64 << k1)) != 0;

            for (k2, &raw_c2) in pool_1.iter().enumerate() {
                if raw_c2 == 0 {
                    continue;
                }
                let c2 = u64::from(raw_c2);
                let mut cv2 = cv1;
                if improved {
                    cv2.observe_kan_dora(&pool_1, &seat_holdings, 0, k2);
                } else {
                    cv2.observe_shanten_draw(&pool_1, improving_mask, k2);
                }

                let mut pool_2 = pool_1;
                pool_2[k2] -= 1;

                for (k3, &raw_c3) in pool_2.iter().enumerate() {
                    if raw_c3 == 0 {
                        continue;
                    }
                    let c3 = u64::from(raw_c3);
                    let mut cv3 = cv2;
                    if improved {
                        cv3.observe_win_draw(&pool_2, win_mask, k3, true, 1.5);
                    } else {
                        cv3.observe_win_draw(&pool_2, win_mask, k3, false, -0.8);
                    }

                    let observer_won = improved && ((win_mask & (1_u64 << k3)) != 0);
                    if observer_won {
                        let mut pool_3 = pool_2;
                        pool_3[k3] -= 1;
                        for (k4, &raw_c4) in pool_3.iter().enumerate() {
                            if raw_c4 == 0 {
                                continue;
                            }
                            let c4 = u64::from(raw_c4);
                            let mut cv4 = cv3;
                            let ura_hits = usize::from(seat_holdings[0][dora_next_kind(k4 as u8)]);
                            cv4.observe_ura_residual(&pool_3, &seat_holdings[0], 1, ura_hits, 1.25);
                            record(&cv4, c1 * c2 * c3 * c4);
                        }
                    } else {
                        record(&cv3, c1 * c2 * c3 * n3);
                    }
                }
            }
        }

        assert_eq!(total_weight, expected_total_weight);
        let denom = expected_total_weight as f64;
        for (slot, (&sum, &sq)) in weighted_sum.iter().zip(weighted_sq.iter()).enumerate() {
            let mean = sum / denom;
            let variance = sq / denom;
            assert!(
                mean.abs() < TOL,
                "slot {slot} ({}) expected zero mean, got {mean}",
                VARIATE_LABELS[slot],
            );
            assert!(
                variance > 0.0,
                "slot {slot} ({}) should have strictly positive variance",
                VARIATE_LABELS[slot],
            );
        }
    }

    #[test]
    fn noop_guards_leave_totals_unchanged() {
        let sentinel = [1.25_f64, -2.5, 3.75, -4.0, 5.125, -6.25];
        let sentinel_bits = sentinel.map(f64::to_bits);

        let empty = [0_u8; 34];
        let mut nonempty = [0_u8; 34];
        nonempty[0] = 4;
        nonempty[33] = 2;

        let mut holdings = [[0_u8; 34]; 4];
        holdings[0][dora_next_kind(0)] = 2;
        holdings[1][dora_next_kind(33)] = 3;

        let upper_only_mask = u64::MAX ^ TILE_BITSET_MASK;

        let mut cv = RolloutControlVariates::new();
        *cv.totals_mut() = sentinel;

        // observe_kan_dora guards.
        cv.observe_kan_dora(&nonempty, &holdings, 0, 34);
        cv.observe_kan_dora(&nonempty, &holdings, 0, usize::MAX);
        cv.observe_kan_dora(&nonempty, &holdings, 4, 0);
        cv.observe_kan_dora(&nonempty, &holdings, usize::MAX, 0);
        cv.observe_kan_dora(&empty, &holdings, 0, 0);

        // observe_shanten_draw guards.
        cv.observe_shanten_draw(&nonempty, 1_u64 << 0, 34);
        cv.observe_shanten_draw(&nonempty, 1_u64 << 0, usize::MAX);
        cv.observe_shanten_draw(&nonempty, 0, 0);
        cv.observe_shanten_draw(&nonempty, 1_u64 << 34, 0);
        cv.observe_shanten_draw(&nonempty, upper_only_mask, 0);
        cv.observe_shanten_draw(&empty, 1_u64 << 0, 0);

        // observe_win_draw guards.
        for is_observer in [true, false] {
            cv.observe_win_draw(&nonempty, 1_u64 << 0, 34, is_observer, 1.0);
            cv.observe_win_draw(&nonempty, 1_u64 << 0, usize::MAX, is_observer, 1.0);
            cv.observe_win_draw(&nonempty, 0, 0, is_observer, 1.0);
            cv.observe_win_draw(&nonempty, 1_u64 << 63, 0, is_observer, 1.0);
            cv.observe_win_draw(&nonempty, upper_only_mask, 0, is_observer, 1.0);
            cv.observe_win_draw(&nonempty, 1_u64 << 0, 0, is_observer, 0.0);
            cv.observe_win_draw(&nonempty, 1_u64 << 0, 0, is_observer, -0.0);
            cv.observe_win_draw(&empty, 1_u64 << 0, 0, is_observer, 1.0);
        }

        // observe_ura_residual guards.
        cv.observe_ura_residual(&nonempty, &holdings[0], 0, 2, 1.0);
        cv.observe_ura_residual(&nonempty, &holdings[0], 2, 2, 0.0);
        cv.observe_ura_residual(&nonempty, &holdings[0], 2, 2, -0.0);
        cv.observe_ura_residual(&empty, &holdings[0], 2, 2, 1.0);

        assert_eq!(cv.totals().map(f64::to_bits), sentinel_bits);
    }

    #[test]
    fn large_u8_counts_accumulate_without_overflow() {
        let unseen = [u8::MAX; 34];
        let holdings = [[u8::MAX; 34]; 4];

        let mut cv = RolloutControlVariates::new();
        cv.observe_kan_dora(&unseen, &holdings, 2, 15);
        cv.observe_shanten_draw(&unseen, (1_u64 << 0) | (1_u64 << 17), 0);
        cv.observe_win_draw(&unseen, 1_u64 << 33, 0, true, 1.0);
        cv.observe_win_draw(&unseen, 1_u64 << 33, 33, false, 2.0);
        cv.observe_ura_residual(&unseen, &holdings[0], 4, 4 * usize::from(u8::MAX), 1.5);

        let expected = [0.0, 0.0, -1.0 / 34.0, 33.0 / 17.0, 16.0 / 17.0, 0.0];
        for (&actual, &want) in cv.totals().iter().zip(expected.iter()) {
            assert!((actual - want).abs() < TOL);
        }

        let as_f32 = cv.to_f32();
        for (&actual_f32, &actual_f64) in as_f32.iter().zip(cv.totals().iter()) {
            assert_eq!(actual_f32.to_bits(), (actual_f64 as f32).to_bits());
        }
    }
}
