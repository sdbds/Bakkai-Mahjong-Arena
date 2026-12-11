//! OpenSkill Plackett-Luce rating update kernel specialized to one player per team
//! and unique finish ranks (`order[rank] = seat_index`).
//!
//! Sorted left-to-right sums preserve exact floating-point rounding order. Callers that
//! require deterministic cross-platform `libm` rounding can pass `libm::sqrt` and `libm::exp`
//! via [`update_with_math`].

/// Default prior skill mean (`25.0`).
pub const DEFAULT_MU: f64 = 25.0;
/// Default prior skill standard deviation (`25.0 / 3.0`).
pub const DEFAULT_SIGMA: f64 = 25.0 / 3.0;
/// Dynamics factor added per rated match.
pub const TAU: f64 = 0.3;
/// Skill variance scale (`DEFAULT_SIGMA / 2`).
pub const BETA: f64 = 25.0 / 6.0;
/// Lower variance retention floor preventing degenerate zero sigma.
pub const KAPPA: f64 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rating {
    pub mu: f64,
    pub sigma: f64,
}

impl Default for Rating {
    fn default() -> Self {
        Self {
            mu: DEFAULT_MU,
            sigma: DEFAULT_SIGMA,
        }
    }
}

/// Conservative display rating (`1500 + 20 * (mu - 3 * sigma)`).
#[inline]
pub fn display_rating(rating: Rating) -> f64 {
    1500.0 + 20.0 * (rating.mu - 3.0 * rating.sigma)
}

/// Update ratings using standard-library `f64::sqrt` and `f64::exp`.
pub fn update(players: &[Rating], order: &[usize]) -> Result<Vec<Rating>, &'static str> {
    update_with_math(players, order, f64::sqrt, f64::exp)
}

/// Update ratings using caller-supplied `sqrt` and `exp` implementations (e.g. `libm`).
///
/// `order` must be a permutation of `0..players.len()` ordered from 1st place to last place.
pub fn update_with_math(
    players: &[Rating],
    order: &[usize],
    sqrt: impl Fn(f64) -> f64,
    exp_fn: impl Fn(f64) -> f64,
) -> Result<Vec<Rating>, &'static str> {
    if order.len() != players.len() || players.is_empty() {
        return Err("invalid rating permutation");
    }
    let mut seen = vec![false; players.len()];
    for &seat in order {
        if seat >= players.len() || seen[seat] {
            return Err("invalid rating permutation");
        }
        seen[seat] = true;
    }
    let sorted: Vec<_> = order
        .iter()
        .map(|&seat| Rating {
            mu: players[seat].mu,
            sigma: sqrt(players[seat].sigma * players[seat].sigma + TAU * TAU),
        })
        .collect();
    let variance: Vec<_> = sorted
        .iter()
        .map(|rating| rating.sigma * rating.sigma)
        .collect();
    let c = sqrt(variance.iter().map(|v| v + BETA * BETA).sum());
    if !c.is_finite() || c <= 0.0 {
        return Err("nonfinite rating update");
    }
    if sorted.iter().any(|p| !(p.mu / c).is_finite()) {
        return Err("nonfinite rating update");
    }
    let max_q: Vec<f64> = (0..players.len())
        .map(|q| {
            sorted[q..]
                .iter()
                .map(|p| p.mu / c)
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect();
    if max_q.iter().any(|m| !m.is_finite()) {
        return Err("nonfinite rating update");
    }
    let sum_q: Vec<f64> = (0..players.len())
        .map(|q| {
            sorted[q..]
                .iter()
                .map(|p| exp_fn(p.mu / c - max_q[q]))
                .sum()
        })
        .collect();
    let mut updated = players.to_vec();
    for (i, player) in sorted.iter().enumerate() {
        let mut omega = 0.0;
        let mut delta = 0.0;
        for (q, denominator) in sum_q[..=i].iter().enumerate() {
            let quotient = exp_fn(player.mu / c - max_q[q]) / denominator;
            omega += if i == q { 1.0 - quotient } else { -quotient };
            delta += quotient * (1.0 - quotient);
        }
        let i_omega = omega * (variance[i] / c);
        let i_delta = delta * (variance[i] / (c * c)) * (sqrt(variance[i]) / c);
        let posterior = Rating {
            mu: player.mu + i_omega,
            sigma: player.sigma * sqrt((1.0 - i_delta).max(KAPPA)),
        };
        if !posterior.mu.is_finite() || !posterior.sigma.is_finite() || posterior.sigma <= 0.0 {
            return Err("nonfinite rating update");
        }
        updated[order[i]] = posterior;
    }
    Ok(updated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plackett_luce_orders_equal_prior_posteriors_and_rejects_bad_order() {
        let players = [Rating::default(); 4];
        let order = [2, 0, 3, 1];
        let post = update(&players, &order).unwrap();
        assert!(post[2].mu > post[0].mu);
        assert!(post[0].mu > post[3].mu);
        assert!(post[3].mu > post[1].mu);
        assert!(
            post.iter()
                .all(|r| r.sigma > 0.0 && r.sigma < DEFAULT_SIGMA)
        );
        assert!(update(&players, &[0, 0, 1, 2]).is_err());

        let high = [Rating {
            mu: 13_000.0,
            sigma: DEFAULT_SIGMA,
        }; 4];
        let post_high = update(&high, &order).unwrap();
        assert!(
            post_high
                .iter()
                .all(|r| r.mu.is_finite() && r.sigma.is_finite())
        );
        assert!(post_high[2].mu > post_high[1].mu);
        assert!(update(&players, &[0, 1, 2]).is_err());
    }

    #[test]
    fn plackett_luce_handles_extreme_rating_gap_without_nan() {
        let players = [
            Rating {
                mu: 15_000.0,
                sigma: DEFAULT_SIGMA,
            },
            Rating::default(),
            Rating::default(),
            Rating::default(),
        ];
        let post = update(&players, &[0, 1, 2, 3]).unwrap();
        assert!(
            post.iter()
                .all(|r| r.mu.is_finite() && r.sigma.is_finite() && r.sigma > 0.0)
        );
        assert!(post[1].mu > post[2].mu);
        assert!(post[2].mu > post[3].mu);
    }
}
