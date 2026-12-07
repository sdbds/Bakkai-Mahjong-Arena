//! Lightweight zero-mean exogenous control-variate tracker (`LedgerTracker`),
//! inspired by `Epsilon`'s `epsilon-prism/luck/LedgerTracker.java`.
//!
//! Tracks strictly pre-event zero-mean increments (`E[delta | pre-event state] == 0`)
//! during `BranchPool` single-kyoku rollouts so downstream parity cross-fit ridge regression
//! (`ParityRidgeLedger` in `training/rl/luck_control.py`) can cancel exogenous draw, kan-dora,
//! tsumo, and ura-dora variance from counterfactual `OracleQ` targets with **zero bias**.

use arena_lut::lut::dora_next_kind;

const TILES: usize = 34;

/// Number of compact exogenous ledger columns tracked per branch rollout.
pub const LEDGER_DIM: usize = 6;

pub const COL_DORA_SELF: usize = 0;
pub const COL_DORA_OPP: usize = 1;
pub const COL_OWN_TSUMO: usize = 2;
pub const COL_OPP_TSUMO: usize = 3;
pub const COL_OWN_IMPROVE: usize = 4;
pub const COL_URA_SELF: usize = 5;

pub const LEDGER_COLUMN_NAMES: [&str; LEDGER_DIM] = [
    "dora_self",
    "dora_opp",
    "own_tsumo",
    "opp_tsumo",
    "own_improve",
    "ura_self",
];

/// Accumulated zero-mean exogenous control variates for one branch rollout.
#[derive(Clone, Copy, Debug, Default)]
pub struct LedgerTracker {
    pub terms: [f64; LEDGER_DIM],
}

impl LedgerTracker {
    pub const fn new() -> Self {
        Self {
            terms: [0.0; LEDGER_DIM],
        }
    }

    pub fn as_f32(&self) -> [f32; LEDGER_DIM] {
        std::array::from_fn(|i| self.terms[i] as f32)
    }

    /// Record a newly revealed kan-dora indicator `revealed_ind_t34` drawn uniformly from
    /// `unseen_pool34` (which MUST include `revealed_ind_t34` as it stood immediately BEFORE
    /// the reveal).
    ///
    /// Exact zero-mean increment:
    /// `delta_seat = owned_seat[DORA_NEXT[u]] - (1/N) * sum_k pool[k] * owned_seat[DORA_NEXT[k]]`.
    pub fn record_kan_dora(
        &mut self,
        unseen_pool34: &[u8; TILES],
        owned_by_seat: &[[u8; TILES]; 4],
        hero_seat: usize,
        revealed_ind_t34: usize,
    ) {
        if revealed_ind_t34 >= TILES || hero_seat >= 4 {
            return;
        }
        let total: usize = unseen_pool34.iter().map(|&c| c as usize).sum();
        if total == 0 {
            return;
        }
        let inv_n = 1.0 / (total as f64);
        let dora_rev = dora_next_kind(revealed_ind_t34 as u8);

        let mut exp_self = 0.0f64;
        let mut exp_opp = 0.0f64;
        for ind_k in 0..TILES {
            let cnt = unseen_pool34[ind_k] as f64;
            if cnt == 0.0 {
                continue;
            }
            let dk = dora_next_kind(ind_k as u8);
            exp_self += cnt * f64::from(owned_by_seat[hero_seat][dk]);
            let mut opp_sum = 0u32;
            for s in 0..4 {
                if s != hero_seat {
                    opp_sum += u32::from(owned_by_seat[s][dk]);
                }
            }
            exp_opp += cnt * f64::from(opp_sum);
        }
        exp_self *= inv_n;
        exp_opp *= inv_n;

        let act_self = f64::from(owned_by_seat[hero_seat][dora_rev]);
        let mut act_opp = 0u32;
        for s in 0..4 {
            if s != hero_seat {
                act_opp += u32::from(owned_by_seat[s][dora_rev]);
            }
        }
        self.terms[COL_DORA_SELF] += act_self - exp_self;
        self.terms[COL_DORA_OPP] += f64::from(act_opp) - exp_opp;
    }

    /// Record a hero draw from `unseen_pool34` (immediately BEFORE the draw) where
    /// `accepting_mask` marks the 34-tile kinds that strictly reduce hero's shanten
    /// (for non-tenpai hands with `shanten >= 1`).
    ///
    /// Exact zero-mean indicator increment: `I[drawn in accepting] - (1/N) * sum_{k in accepting} pool[k]`.
    pub fn record_own_improve(
        &mut self,
        unseen_pool34: &[u8; TILES],
        accepting_mask: u64,
        drawn_t34: usize,
    ) {
        if drawn_t34 >= TILES || accepting_mask == 0 {
            return;
        }
        let total: usize = unseen_pool34.iter().map(|&c| c as usize).sum();
        if total == 0 {
            return;
        }
        let mut acc_tiles = 0usize;
        for k in 0..TILES {
            if ((accepting_mask >> k) & 1) != 0 {
                acc_tiles += unseen_pool34[k] as usize;
            }
        }
        let exp = (acc_tiles as f64) / (total as f64);
        let hit = if ((accepting_mask >> drawn_t34) & 1) != 0 {
            1.0
        } else {
            0.0
        };
        self.terms[COL_OWN_IMPROVE] += hit - exp;
    }

    /// Record a tsumo-capable draw by `drawer` from `unseen_pool34` (immediately BEFORE the draw),
    /// where `tsumo_win_mask` marks the 34-tile kinds that immediately give `drawer` a legal tsumo.
    ///
    /// Uses indicator (or optional `value_k` scale, default `1.0`) centered over `unseen_pool34`:
    /// `val(drawn) - (1/N) * sum_k pool[k] * val(k)`.
    pub fn record_tsumo_chance(
        &mut self,
        unseen_pool34: &[u8; TILES],
        tsumo_win_mask: u64,
        drawn_t34: usize,
        drawer_is_hero: bool,
        scale: f64,
    ) {
        if drawn_t34 >= TILES || tsumo_win_mask == 0 || scale == 0.0 {
            return;
        }
        let total: usize = unseen_pool34.iter().map(|&c| c as usize).sum();
        if total == 0 {
            return;
        }
        let mut win_tiles = 0usize;
        for k in 0..TILES {
            if ((tsumo_win_mask >> k) & 1) != 0 {
                win_tiles += unseen_pool34[k] as usize;
            }
        }
        let exp = (win_tiles as f64) / (total as f64);
        let hit = if ((tsumo_win_mask >> drawn_t34) & 1) != 0 {
            1.0
        } else {
            0.0
        };
        let col = if drawer_is_hero {
            COL_OWN_TSUMO
        } else {
            COL_OPP_TSUMO
        };
        self.terms[col] += scale * (hit - exp);
    }

    /// Record realized ura-dora hit deviation at round end (ONLY when analytical `UraExpectation`
    /// is NOT already replacing the label, avoiding double-averaging).
    ///
    /// `weight`: `+1.0` if hero won, `-1.0` if hero dealt into ron, `-hero_paid / total_paid`
    /// for opponent tsumo.
    pub fn record_ura_hand_end(
        &mut self,
        unseen_pool34: &[u8; TILES],
        winner_owned34: &[u8; TILES],
        ura_draws: usize,
        realized_ura_hits: usize,
        weight: f64,
    ) {
        if ura_draws == 0 || weight == 0.0 {
            return;
        }
        let total: usize = unseen_pool34.iter().map(|&c| c as usize).sum();
        if total == 0 {
            return;
        }
        let mut expected_per_draw = 0.0f64;
        for ind_k in 0..TILES {
            let cnt = unseen_pool34[ind_k] as f64;
            if cnt > 0.0 {
                expected_per_draw += cnt * f64::from(winner_owned34[dora_next_kind(ind_k as u8)]);
            }
        }
        expected_per_draw /= total as f64;
        let expected_total = (ura_draws as f64) * expected_per_draw;
        self.terms[COL_URA_SELF] += weight * ((realized_ura_hits as f64) - expected_total);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_ledger_increment_has_exact_zero_expectation() {
        let mut pool = [0u8; TILES];
        pool[0] = 3;
        pool[1] = 2;
        pool[2] = 4;
        pool[3] = 1; // total = 10
        let total: usize = pool.iter().map(|&c| c as usize).sum();

        // 1. Kan-dora zero-mean check
        let mut owned = [[0u8; TILES]; 4];
        owned[0][1] = 2; // 2m (ind 1m=0)
        owned[1][2] = 3; // 3m (ind 2m=1)
        owned[2][3] = 1; // 4m (ind 3m=2)
        let mut sum_self = 0.0;
        let mut sum_opp = 0.0;
        for k in 0..TILES {
            if pool[k] == 0 {
                continue;
            }
            let mut tr = LedgerTracker::new();
            tr.record_kan_dora(&pool, &owned, 0, k);
            sum_self += f64::from(pool[k]) * tr.terms[COL_DORA_SELF];
            sum_opp += f64::from(pool[k]) * tr.terms[COL_DORA_OPP];
        }
        assert!((sum_self / total as f64).abs() < 1e-12);
        assert!((sum_opp / total as f64).abs() < 1e-12);

        // 2. Own improve & tsumo zero-mean check
        let mask = (1u64 << 0) | (1u64 << 2);
        let mut sum_imp = 0.0;
        let mut sum_ts = 0.0;
        for k in 0..TILES {
            if pool[k] == 0 {
                continue;
            }
            let mut tr = LedgerTracker::new();
            tr.record_own_improve(&pool, mask, k);
            tr.record_tsumo_chance(&pool, mask, k, true, 1.0);
            sum_imp += f64::from(pool[k]) * tr.terms[COL_OWN_IMPROVE];
            sum_ts += f64::from(pool[k]) * tr.terms[COL_OWN_TSUMO];
        }
        assert!((sum_imp / total as f64).abs() < 1e-12);
        assert!((sum_ts / total as f64).abs() < 1e-12);

        // 3. Ura hand-end zero-mean check (1 draw)
        let mut sum_ura = 0.0;
        for k in 0..TILES {
            if pool[k] == 0 {
                continue;
            }
            let mut tr = LedgerTracker::new();
            let realized = owned[0][dora_next_kind(k as u8)] as usize;
            tr.record_ura_hand_end(&pool, &owned[0], 1, realized, 1.0);
            sum_ura += f64::from(pool[k]) * tr.terms[COL_URA_SELF];
        }
        assert!((sum_ura / total as f64).abs() < 1e-12);
    }
}
