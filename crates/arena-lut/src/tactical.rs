//! High-speed Rust tactical solvers for online inference acceleration:
//! - `batch_shanten_4p` / `batch_shanten_3p`
//! - `batch_ukeire_4p` (supports ALL shanten levels `>= 0`, not just tenpai!)
//! - `compute_deep_self_features` (bit-exact Rust port of `extract_route_b.py`: 12x34 + 28 features)
//! - `compute_call_lookahead` (bit-exact Rust port of `call_lookahead_v5.py`: 5x10 call lookahead)

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::evaluator::HandEvaluator;
use crate::lut::{CompactMeld, POW34, encode34, fast_score_14, luts};
use crate::rule::GameRule;
use crate::score::calculate_score;
use crate::types::{Conditions, Meld, MeldType, Wind};
use crate::yaku::{ID_PINFU, ID_TANYAO};

const IS_SIMPLE_34: [bool; 34] = [
    false, true, true, true, true, true, true, true, false, // man
    false, true, true, true, true, true, true, true, false, // pin
    false, true, true, true, true, true, true, true, false, // sou
    false, false, false, false, false, false, false, // honors
];

/// Compact meld description using face37 (`0..33` normal, `34=5mr, 35=5pr, 36=5sr`), matching Python trackers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TacticalMeld {
    /// `0=Chi, 1=Pon, 2=OpenKan, 3=ClosedKan, 4=AddedKan`
    pub kind: u8,
    pub len: u8,
    pub faces37: [u8; 4],
}

impl TacticalMeld {
    #[inline]
    pub fn is_open(&self) -> bool {
        self.kind != 3
    }

    pub fn from_core_meld(m: &Meld, rule: &GameRule) -> Self {
        let kind = match m.meld_type {
            MeldType::Chi => 0,
            MeldType::Pon => 1,
            MeldType::Daiminkan => 2,
            MeldType::Ankan => 3,
            MeldType::Kakan => 4,
        };
        let mut faces37 = [0u8; 4];
        let len = m.tiles.len().min(4);
        for (i, &tid) in m.tiles.iter().take(4).enumerate() {
            faces37[i] = tid_to_face37(tid, rule);
        }
        Self {
            kind,
            len: len as u8,
            faces37,
        }
    }
}

#[inline]
pub fn face37_to_t34(f37: u8) -> usize {
    match f37 {
        34 => 4,
        35 => 13,
        36 => 22,
        t => usize::from(t),
    }
}

#[inline]
pub fn tid_to_face37(tid: u8, rule: &GameRule) -> u8 {
    let t34 = tid / 4;
    if rule.is_aka_tile(tid) {
        match t34 {
            4 => 34,
            13 => 35,
            22 => 36,
            _ => t34,
        }
    } else {
        t34
    }
}

/// Convert `counts34` + `aka_hand` (`[5mr, 5pr, 5sr]`) into physical 136-tile IDs matching `counts_aka_to_tiles136`.
pub fn counts_aka_to_tiles136(counts34: &[u8; 34], aka_hand: [bool; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(14);
    for (t, &c) in counts34.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let base = (t * 4) as u8;
        let red_slot = match t {
            4 => Some(0usize),
            13 => Some(1usize),
            22 => Some(2usize),
            _ => None,
        };
        if let Some(si) = red_slot {
            if aka_hand[si] {
                out.push(base); // copy 0 is red 5
                for i in 1..c {
                    out.push(base + i);
                }
            } else {
                for i in 0..c {
                    // pick non-red copies 1,2,3 first, fallback 0 if all 4
                    let off = if i < 3 { i + 1 } else { 0 };
                    out.push(base + off);
                }
            }
        } else {
            for i in 0..c {
                out.push(base + i);
            }
        }
    }
    out
}

fn tactical_melds_to_core(melds: &[TacticalMeld]) -> Vec<Meld> {
    let mut used = [0u8; 34];
    let mut out = Vec::with_capacity(melds.len());
    for m in melds {
        let mtype = match m.kind {
            0 => MeldType::Chi,
            1 => MeldType::Pon,
            2 => MeldType::Daiminkan,
            3 => MeldType::Ankan,
            _ => MeldType::Kakan,
        };
        let mut t136 = Vec::with_capacity(usize::from(m.len));
        for &f37 in &m.faces37[..usize::from(m.len)] {
            let t34 = face37_to_t34(f37);
            if f37 >= 34 {
                t136.push((t34 * 4) as u8);
                used[t34] |= 1;
            } else {
                let offs: [u8; 4] = if t34 == 4 || t34 == 13 || t34 == 22 {
                    [1, 2, 3, 0]
                } else {
                    [0, 1, 2, 3]
                };
                let mut picked = (t34 * 4) as u8 + offs[0];
                for off in offs {
                    if (used[t34] & (1u8 << off)) == 0 {
                        picked = (t34 * 4) as u8 + off;
                        used[t34] |= 1u8 << off;
                        break;
                    }
                }
                t136.push(picked);
            }
        }
        out.push(Meld::new(mtype, t136, m.is_open(), -1, None));
    }
    out
}

#[inline]
fn is_green_f37(f37: u8) -> bool {
    matches!(f37, 19 | 20 | 21 | 23 | 25 | 32)
}

#[inline]
fn tactical_melds_to_compact(melds: &[TacticalMeld]) -> ([CompactMeld; 4], usize) {
    let mut out = [CompactMeld {
        kind: 0,
        tile_kind: 0,
        has_red: false,
        non_green_or_red5s: false,
    }; 4];
    let n = melds.len().min(4);
    for (i, m) in melds.iter().take(n).enumerate() {
        let len = usize::from(m.len).min(4);
        let mut min_t34 = 33u8;
        let mut has_red = false;
        let mut non_green = false;
        for &f37 in &m.faces37[..len] {
            let t34 = face37_to_t34(f37) as u8;
            if t34 < min_t34 {
                min_t34 = t34;
            }
            if f37 >= 34 {
                has_red = true;
            }
            if !is_green_f37(f37) {
                non_green = true;
            }
        }
        out[i] = CompactMeld {
            kind: m.kind,
            tile_kind: if len > 0 { min_t34 } else { 0 },
            has_red,
            non_green_or_red5s: non_green,
        };
    }
    (out, n)
}

#[inline]
fn add_melds_to_owned(counts34: &[u8; 34], melds: &[TacticalMeld]) -> [u8; 34] {
    let mut owned = *counts34;
    for m in melds {
        let len = usize::from(m.len).min(4);
        for &f37 in &m.faces37[..len] {
            let t = face37_to_t34(f37);
            if t < 34 {
                owned[t] = owned[t].saturating_add(1).min(4);
            }
        }
    }
    owned
}

/// Exact unseen ukeire (and tenpai wait bitmask if `cur_sh <= 0`) for ANY shanten level (`cur_sh >= 0`).
pub fn exact_ukeire_4p(
    counts34: &[u8; 34],
    codes: &[u32; 4],
    n_meld: usize,
    cur_sh: i8,
    unseen34: &[u8; 34],
) -> (u32, u64) {
    exact_ukeire_4p_owned(counts34, codes, n_meld, cur_sh, counts34, unseen34)
}

/// Exact unseen ukeire using full `owned34` (concealed + melds) so 5th-copy pseudo-waits are excluded,
/// accelerated by [`crate::lut::SingleSuitShantenCache`].
pub fn exact_ukeire_4p_owned(
    counts34: &[u8; 34],
    codes: &[u32; 4],
    n_meld: usize,
    cur_sh: i8,
    owned34: &[u8; 34],
    unseen34: &[u8; 34],
) -> (u32, u64) {
    let lut = luts();
    if cur_sh <= 0 {
        let wmask = lut.wait_mask_34(counts34, codes, n_meld, owned34);
        let mut uk = 0u32;
        let mut rem = wmask;
        while rem != 0 {
            let w = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            uk += u32::from(unseen34[w]);
        }
        return (uk, wmask);
    }

    let cache = lut.shanten_cache(counts34, codes, n_meld);
    let mut uk = 0u32;
    for dt in 0..34 {
        let rem = unseen34[dt];
        if rem == 0 || counts34[dt] >= 4 || owned34[dt] >= 4 {
            continue;
        }
        if cache.shanten_after_add(lut, counts34, codes, dt) < cur_sh {
            uk += u32::from(rem);
        }
    }
    (uk, 0)
}

/// Exact unseen 3-player Sanma ukeire (and tenpai wait bitmask if `cur_sh <= 0`), excluding `2m..8m`
/// and treating `1m`/`9m` as isolated terminals.
pub fn exact_ukeire_3p(
    counts34: &[u8; 34],
    codes: &[u32; 4],
    n_meld: usize,
    cur_sh: i8,
    unseen34: &[u8; 34],
) -> (u32, u64) {
    exact_ukeire_3p_owned(counts34, codes, n_meld, cur_sh, counts34, unseen34)
}

/// Exact unseen 3-player Sanma ukeire using full `owned34` (concealed + melds) so 5th-copy pseudo-waits
/// are excluded, accelerated by [`crate::lut::SingleSuitShantenCache3P`].
pub fn exact_ukeire_3p_owned(
    counts34: &[u8; 34],
    codes: &[u32; 4],
    n_meld: usize,
    cur_sh: i8,
    owned34: &[u8; 34],
    unseen34: &[u8; 34],
) -> (u32, u64) {
    let lut = luts();
    if cur_sh <= 0 {
        let wmask = lut.wait_mask_34_3p(counts34, codes, n_meld, owned34);
        let mut uk = 0u32;
        let mut rem = wmask;
        while rem != 0 {
            let w = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            uk += u32::from(unseen34[w]);
        }
        return (uk, wmask);
    }

    let cache = lut.shanten_cache_3p(counts34, codes, n_meld);
    let mut uk = 0u32;
    for dt in 0..34 {
        if (1..=7).contains(&dt) {
            continue;
        }
        let rem = unseen34[dt];
        if rem == 0 || counts34[dt] >= 4 || owned34[dt] >= 4 {
            continue;
        }
        if cache.shanten_after_add(lut, counts34, codes, dt) < cur_sh {
            uk += u32::from(rem);
        }
    }
    (uk, 0)
}

/// Batch 4P shanten across `B` hands (`counts_b34` flat `[B * 34]`, optional `n_melds [B]`).
pub fn batch_shanten_4p(counts_b34: &[u8], n_melds: Option<&[u8]>) -> Vec<i8> {
    let b = counts_b34.len() / 34;
    let lut = luts();
    let compute = |i: usize| -> i8 {
        let mut c = [0u8; 34];
        for (dst, &src) in c.iter_mut().zip(&counts_b34[i * 34..(i + 1) * 34]) {
            *dst = src.min(4);
        }
        let codes = encode34(&c);
        let nm = n_melds
            .and_then(|m| m.get(i).copied())
            .map(|v| usize::from(v.min(4)))
            .unwrap_or_else(|| {
                4usize.saturating_sub(c.iter().map(|&x| usize::from(x)).sum::<usize>() / 3)
            });
        lut.shanten(&c, &codes, nm)
    };
    #[cfg(feature = "parallel")]
    if b >= 32 {
        return (0..b).into_par_iter().map(compute).collect();
    }
    (0..b).map(compute).collect()
}

/// Batch 3P Sanma shanten across `B` hands (`counts_b34` flat `[B * 34]`, optional `n_melds [B]`).
pub fn batch_shanten_3p(counts_b34: &[u8], n_melds: Option<&[u8]>) -> Vec<i8> {
    let b = counts_b34.len() / 34;
    let lut = luts();
    let compute = |i: usize| -> i8 {
        let mut c = [0u8; 34];
        for (k, (dst, &src)) in c
            .iter_mut()
            .zip(&counts_b34[i * 34..(i + 1) * 34])
            .enumerate()
        {
            *dst = if (1..=7).contains(&k) { 0 } else { src.min(4) };
        }
        let codes = encode34(&c);
        let nm = n_melds
            .and_then(|m| m.get(i).copied())
            .map(|v| usize::from(v.min(4)))
            .unwrap_or_else(|| {
                4usize.saturating_sub(c.iter().map(|&x| usize::from(x)).sum::<usize>() / 3)
            });
        lut.shanten_3p(&c, &codes, nm)
    };
    #[cfg(feature = "parallel")]
    if b >= 32 {
        return (0..b).into_par_iter().map(compute).collect();
    }
    (0..b).map(compute).collect()
}

/// Batch 4P ukeire for ALL shanten levels (`shanten >= 0`) over `B` standing hands (`3k+1` tiles).
pub fn batch_ukeire_4p(
    counts_b34: &[u8],
    unseen_b34: &[u8],
    n_melds: Option<&[u8]>,
) -> (Vec<i8>, Vec<u16>) {
    let b = (counts_b34.len() / 34).min(unseen_b34.len() / 34);
    let lut = luts();
    let compute = |i: usize| -> (i8, u16) {
        let mut c = [0u8; 34];
        for (dst, &src) in c.iter_mut().zip(&counts_b34[i * 34..(i + 1) * 34]) {
            *dst = src.min(4);
        }
        let mut u = [0u8; 34];
        for (dst, &src) in u.iter_mut().zip(&unseen_b34[i * 34..(i + 1) * 34]) {
            *dst = src.min(4);
        }
        let codes = encode34(&c);
        let nm = n_melds
            .and_then(|m| m.get(i).copied())
            .map(|v| usize::from(v.min(4)))
            .unwrap_or_else(|| {
                4usize.saturating_sub(c.iter().map(|&x| usize::from(x)).sum::<usize>() / 3)
            });
        let sh = lut.shanten(&c, &codes, nm);
        let (uk, _) = exact_ukeire_4p(&c, &codes, nm, sh, &u);
        (sh, uk.min(u32::from(u16::MAX)) as u16)
    };
    #[cfg(feature = "parallel")]
    let pairs: Vec<(i8, u16)> = if b >= 16 {
        (0..b).into_par_iter().map(compute).collect()
    } else {
        (0..b).map(compute).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let pairs: Vec<(i8, u16)> = (0..b).map(compute).collect();

    let mut shs = Vec::with_capacity(b);
    let mut uks = Vec::with_capacity(b);
    for (s, u) in pairs {
        shs.push(s);
        uks.push(u);
    }
    (shs, uks)
}

/// Batch 3-player Sanma ukeire for ALL shanten levels (`shanten >= 0`) over `B` standing hands (`3k+1` tiles).
pub fn batch_ukeire_3p(
    counts_b34: &[u8],
    unseen_b34: &[u8],
    n_melds: Option<&[u8]>,
) -> (Vec<i8>, Vec<u16>) {
    let b = (counts_b34.len() / 34).min(unseen_b34.len() / 34);
    let lut = luts();
    let compute = |i: usize| -> (i8, u16) {
        let mut c = [0u8; 34];
        for (k, (dst, &src)) in c
            .iter_mut()
            .zip(&counts_b34[i * 34..(i + 1) * 34])
            .enumerate()
        {
            *dst = if (1..=7).contains(&k) { 0 } else { src.min(4) };
        }
        let mut u = [0u8; 34];
        for (k, (dst, &src)) in u
            .iter_mut()
            .zip(&unseen_b34[i * 34..(i + 1) * 34])
            .enumerate()
        {
            *dst = if (1..=7).contains(&k) { 0 } else { src.min(4) };
        }
        let codes = encode34(&c);
        let nm = n_melds
            .and_then(|m| m.get(i).copied())
            .map(|v| usize::from(v.min(4)))
            .unwrap_or_else(|| {
                4usize.saturating_sub(c.iter().map(|&x| usize::from(x)).sum::<usize>() / 3)
            });
        let sh = lut.shanten_3p(&c, &codes, nm);
        let (uk, _) = exact_ukeire_3p(&c, &codes, nm, sh, &u);
        (sh, uk.min(u32::from(u16::MAX)) as u16)
    };
    #[cfg(feature = "parallel")]
    let pairs: Vec<(i8, u16)> = if b >= 16 {
        (0..b).into_par_iter().map(compute).collect()
    } else {
        (0..b).map(compute).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let pairs: Vec<(i8, u16)> = (0..b).map(compute).collect();

    let mut shs = Vec::with_capacity(b);
    let mut uks = Vec::with_capacity(b);
    for (s, u) in pairs {
        shs.push(s);
        uks.push(u);
    }
    (shs, uks)
}

/// Input bundle for `compute_deep_self_features` (matches `extract_route_b.py::compute_deep_self_features`).
#[derive(Debug, Clone)]
pub struct DeepSelfInput {
    pub counts34: [u8; 34],
    pub aka_hand: [bool; 3],
    pub own_melds: Vec<TacticalMeld>,
    pub unseen34: [u8; 34],
    pub dora_inds37: Vec<u8>,
    pub dora_mult: [u8; 34],
    pub legal_disc34: [bool; 34],
    pub own_river_mask34: u64,
    pub seat: u8,
    pub oya: u8,
    pub bakaze_idx: u8,
    pub kyoku: u8,
    pub scores: [i32; 4],
    pub cur_sh: i8,
    pub own_mid_tedashi: u8,
    pub own_early_honors: u8,
}

/// Compute `[12, 34]` tile tactical channels + `[28]` global rank-flip/shape features.
/// Bit-exact Rust port of `extract_route_b.py::compute_deep_self_features` using O(1) `MahjaxLuts`.
pub fn compute_deep_self_features(inp: &DeepSelfInput) -> ([[f32; 34]; 12], [f32; 28]) {
    let mut tile_f = [[0.0f32; 34]; 12];
    let mut glob_f = [0.0f32; 28];

    let lut = luts();
    let n_tiles: usize = inp.counts34.iter().map(|&c| usize::from(c)).sum();
    let n_meld = inp.own_melds.len();
    let own_open_melds = inp.own_melds.iter().filter(|m| m.is_open()).count();
    let meld_tile_total: usize = inp.own_melds.iter().map(|m| usize::from(m.len)).sum();
    let total_hand = n_tiles + meld_tile_total;

    let p_wind = (inp.seat + 4 - inp.oya) % 4;
    let r_wind = inp.bakaze_idx;
    let dora_ind_136: Vec<u8> = inp
        .dora_inds37
        .iter()
        .map(|&f| {
            let t34 = face37_to_t34(f) as u8;
            t34 * 4 + if f >= 34 { 0 } else { 1 }
        })
        .collect();
    let r_melds = tactical_melds_to_core(&inp.own_melds);
    let cond_dama = Conditions {
        tsumo: false,
        riichi: false,
        player_wind: Wind::from(p_wind),
        round_wind: Wind::from(r_wind),
        ..Default::default()
    };
    let cond_riichi = Conditions {
        tsumo: false,
        riichi: true,
        player_wind: Wind::from(p_wind),
        round_wind: Wind::from(r_wind),
        ..Default::default()
    };

    let yakuhai_mask: u64 = (1u64 << 31)
        | (1u64 << 32)
        | (1u64 << 33)
        | (1u64 << (27 + usize::from(r_wind)))
        | (1u64 << (27 + usize::from(p_wind)));

    let mut meld_non_simple = 0usize;
    let mut meld_suit_cnt = [0usize; 4];
    let mut meld_has_yakuhai = false;
    for m in &inp.own_melds {
        let t0 = face37_to_t34(m.faces37[0]);
        if m.kind != 0 && (yakuhai_mask & (1u64 << t0)) != 0 {
            meld_has_yakuhai = true;
        }
        for &f37 in &m.faces37[..usize::from(m.len)] {
            let tt = face37_to_t34(f37);
            if !IS_SIMPLE_34[tt] {
                meld_non_simple += 1;
            }
            meld_suit_cnt[(tt / 9).min(3)] += 1;
        }
    }

    let mut suit_cnt = meld_suit_cnt;
    let mut non_simple_cnt = meld_non_simple;
    let mut pair_cnt = 0usize;
    let mut trip_cnt = 0usize;
    let mut yakuhai_pairs = 0usize;
    for t in 0..34 {
        let c = usize::from(inp.counts34[t]);
        if c > 0 {
            suit_cnt[(t / 9).min(3)] += c;
            if !IS_SIMPLE_34[t] {
                non_simple_cnt += c;
            }
            if c >= 2 {
                pair_cnt += 1;
                if (yakuhai_mask & (1u64 << t)) != 0 {
                    yakuhai_pairs += 1;
                }
            }
            if c >= 3 {
                trip_cnt += 1;
            }
        }
    }

    let mut dora_near = [0.0f32; 34];
    for (t, dn) in dora_near.iter_mut().enumerate() {
        let is_d = inp.dora_mult[t] > 0
            || (t == 4 && inp.aka_hand[0])
            || (t == 13 && inp.aka_hand[1])
            || (t == 22 && inp.aka_hand[2]);
        if is_d {
            *dn = 1.0;
        } else if t < 27 {
            let r = t % 9;
            let b = t - r;
            if (r >= 1 && inp.dora_mult[b + r - 1] > 0)
                || (r <= 7 && inp.dora_mult[b + r + 1] > 0)
                || ((r == 3 || r == 5) && inp.aka_hand[t / 9])
            {
                *dn = 0.65;
            }
        }
    }

    let mut best_live_waits = 0u32;
    let mut best_dama_score = 0u32;
    let mut best_riichi_score = 0u32;
    let mut any_dama_yaku = 0.0f32;
    let mut any_dama_mangan = 0.0f32;
    let mut any_furiten_tenpai = 0.0f32;
    let mut best_post_sh = 99i8;

    let base_codes = encode34(&inp.counts34);

    if n_tiles % 3 == 2 {
        let mut c_work = inp.counts34;
        let mut codes_work = base_codes;
        let mut post_sh = [99i8; 34];

        for t in 0..34 {
            if !inp.legal_disc34[t] || c_work[t] == 0 {
                continue;
            }
            c_work[t] -= 1;
            let st = (t / 9).min(3);
            codes_work[st] -= POW34[t];
            let sh = lut.shanten(&c_work, &codes_work, n_meld);
            post_sh[t] = sh;
            if sh < best_post_sh {
                best_post_sh = sh;
            }
            c_work[t] += 1;
            codes_work[st] += POW34[t];
        }

        for t in 0..34 {
            if !inp.legal_disc34[t] || c_work[t] == 0 {
                continue;
            }
            // Route compatibility channels (local 8..11)
            let rem_non_simple = non_simple_cnt - usize::from(!IS_SIMPLE_34[t]);
            tile_f[8][t] = if rem_non_simple == 0 {
                1.0
            } else {
                (1.0 - (rem_non_simple as f32) / 6.0).max(0.0)
            };
            let s_t = (t / 9).min(3);
            suit_cnt[s_t] -= 1;
            let dom_suit = suit_cnt[0].max(suit_cnt[1]).max(suit_cnt[2]);
            tile_f[9][t] =
                ((dom_suit + suit_cnt[3]) as f32) / (total_hand.saturating_sub(1).max(1) as f32);
            suit_cnt[s_t] += 1;
            let p_after = pair_cnt - usize::from(c_work[t] == 2);
            tile_f[10][t] = ((p_after as f32) / 6.0).min(1.0);

            let conn = if c_work[t] >= 2 {
                0.45f32
            } else if t < 27 {
                let r = t % 9;
                let b = t - r;
                if (r >= 1 && c_work[b + r - 1] > 0) || (r <= 7 && c_work[b + r + 1] > 0) {
                    0.40
                } else if (r >= 2 && c_work[b + r - 2] > 0) || (r <= 6 && c_work[b + r + 2] > 0) {
                    0.25
                } else {
                    0.0
                }
            } else {
                0.0
            };
            tile_f[11][t] = dora_near[t].max(conn);

            let st = (t / 9).min(3);
            if post_sh[t] == 0 {
                c_work[t] -= 1;
                codes_work[st] -= POW34[t];
                let mut aka_after = inp.aka_hand;
                if t == 4 && c_work[4] == 0 {
                    aka_after[0] = false;
                } else if t == 13 && c_work[13] == 0 {
                    aka_after[1] = false;
                } else if t == 22 && c_work[22] == 0 {
                    aka_after[2] = false;
                }

                let owned_after = add_melds_to_owned(&c_work, &inp.own_melds);
                let wmask = lut.wait_mask_34(&c_work, &codes_work, n_meld, &owned_after);
                let mut live_w = 0u32;
                let n_waits = wmask.count_ones();
                let is_furi = (wmask & inp.own_river_mask34) != 0 || ((wmask >> t) & 1) != 0;

                let t136 = counts_aka_to_tiles136(&c_work, aka_after);
                let he = HandEvaluator::new(t136, r_melds.clone());

                let mut max_dama = 0u32;
                let mut max_riichi = 0u32;
                let mut has_dama_yaku = 0.0f32;
                let mut has_pinfu_tanyao = 0.0f32;

                let mut rem = wmask;
                while rem != 0 {
                    let w = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    live_w += u32::from(inp.unseen34[w]);

                    let w136 = (w * 4) as u8 + u8::from(w == 4 || w == 13 || w == 22);
                    let res_d = he.calc_ref(w136, &dora_ind_136, &[], cond_dama);
                    if res_d.is_win {
                        has_dama_yaku = 1.0;
                        if res_d.ron_agari > max_dama {
                            max_dama = res_d.ron_agari;
                        }
                        if res_d.yaku.contains(&ID_TANYAO) || res_d.yaku.contains(&ID_PINFU) {
                            has_pinfu_tanyao = 1.0;
                        }
                    }
                    if own_open_melds == 0 {
                        let res_r = he.calc_ref(w136, &dora_ind_136, &[], cond_riichi);
                        if res_r.is_win && res_r.ron_agari > max_riichi {
                            max_riichi = res_r.ron_agari;
                        }
                    } else {
                        max_riichi = max_dama;
                    }
                }

                let good_w = if live_w >= 5 && n_waits >= 2 {
                    1.0
                } else if live_w >= 5 {
                    0.5
                } else {
                    0.0
                };

                tile_f[0][t] = ((live_w as f32) / 12.0).min(1.0);
                tile_f[1][t] = ((live_w as f32) / 16.0).min(1.0);
                tile_f[2][t] = good_w;
                tile_f[3][t] = if is_furi { 1.0 } else { 0.0 };
                tile_f[4][t] = has_dama_yaku;
                tile_f[5][t] = ((max_dama as f32) / 16000.0).min(1.0);
                tile_f[6][t] = ((max_riichi as f32) / 16000.0).min(1.0);
                tile_f[7][t] = has_pinfu_tanyao;

                best_live_waits = best_live_waits.max(live_w);
                best_dama_score = best_dama_score.max(max_dama);
                best_riichi_score = best_riichi_score.max(max_riichi);
                if has_dama_yaku > 0.0 {
                    any_dama_yaku = 1.0;
                }
                if max_dama >= 7700 {
                    any_dama_mangan = 1.0;
                }
                if is_furi {
                    any_furiten_tenpai = 1.0;
                }

                c_work[t] += 1;
                codes_work[st] += POW34[t];
            } else if post_sh[t] == 1 && best_post_sh == 1 {
                // 2-step good-wait ukeire for 1-shanten hands (O(1) Base-5 LUT!)
                c_work[t] -= 1;
                codes_work[st] -= POW34[t];
                let mut owned_work = add_melds_to_owned(&c_work, &inp.own_melds);
                let sh_cache_1 = lut.shanten_cache(&c_work, &codes_work, n_meld);
                let mut good_2step = 0.0f32;
                for draw_t in 0..34 {
                    let rem = inp.unseen34[draw_t];
                    if rem == 0 || c_work[draw_t] >= 4 || owned_work[draw_t] >= 4 {
                        continue;
                    }
                    if sh_cache_1.shanten_after_add(lut, &c_work, &codes_work, draw_t) == 0 {
                        c_work[draw_t] += 1;
                        owned_work[draw_t] += 1;
                        let sd = (draw_t / 9).min(3);
                        codes_work[sd] += POW34[draw_t];
                        let mut best_w2 = 0u32;
                        for t2 in 0..34 {
                            if c_work[t2] == 0 {
                                continue;
                            }
                            c_work[t2] -= 1;
                            owned_work[t2] -= 1;
                            let s2 = (t2 / 9).min(3);
                            codes_work[s2] -= POW34[t2];
                            let wm2 = lut.wait_mask_34(&c_work, &codes_work, n_meld, &owned_work);
                            if wm2 != 0 {
                                let mut lw2 = 0u32;
                                let mut r2 = wm2;
                                while r2 != 0 {
                                    let w = r2.trailing_zeros() as usize;
                                    r2 &= r2 - 1;
                                    lw2 += u32::from(inp.unseen34[w]);
                                }
                                best_w2 = best_w2.max(lw2);
                            }
                            c_work[t2] += 1;
                            owned_work[t2] += 1;
                            codes_work[s2] += POW34[t2];
                        }
                        if best_w2 >= 5 {
                            good_2step += f32::from(rem);
                        } else if best_w2 >= 1 {
                            good_2step += f32::from(rem) * 0.35;
                        }
                        c_work[draw_t] -= 1;
                        owned_work[draw_t] -= 1;
                        codes_work[sd] -= POW34[draw_t];
                    }
                }
                tile_f[0][t] = (good_2step / 28.0).min(1.0);
                c_work[t] += 1;
                codes_work[st] += POW34[t];
            }
        }
    } else {
        // 13-tile standing hand (call response window)
        best_post_sh = inp.cur_sh.max(0);
        if inp.cur_sh == 0 {
            let owned_stand = add_melds_to_owned(&inp.counts34, &inp.own_melds);
            let wmask = lut.wait_mask_34(&inp.counts34, &base_codes, n_meld, &owned_stand);
            let mut lw = 0u32;
            let mut rem = wmask;
            while rem != 0 {
                let w = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                lw += u32::from(inp.unseen34[w]);
            }
            best_live_waits = lw;
            any_furiten_tenpai = if (wmask & inp.own_river_mask34) != 0 {
                1.0
            } else {
                0.0
            };
            let t136 = counts_aka_to_tiles136(&inp.counts34, inp.aka_hand);
            let he = HandEvaluator::new(t136, r_melds);
            let mut rem2 = wmask;
            while rem2 != 0 {
                let w = rem2.trailing_zeros() as usize;
                rem2 &= rem2 - 1;
                let w136 = (w * 4) as u8 + u8::from(w == 4 || w == 13 || w == 22);
                let res_d = he.calc_ref(w136, &dora_ind_136, &[], cond_dama);
                if res_d.is_win {
                    any_dama_yaku = 1.0;
                    if res_d.ron_agari > best_dama_score {
                        best_dama_score = res_d.ron_agari;
                    }
                }
                if best_dama_score >= 7700 {
                    any_dama_mangan = 1.0;
                }
            }
        }
    }

    // Global 28 dims
    let seat_us = usize::from(inp.seat);
    let my_sc = inp.scores[seat_us];
    let mut sorted_sc = inp.scores;
    sorted_sc.sort_unstable_by(|a, b| b.cmp(a));
    let my_rank = (0..4)
        .filter(|&i| inp.scores[i] > my_sc || (inp.scores[i] == my_sc && i < seat_us))
        .count();
    let gap_to_1st = (sorted_sc[0] - my_sc).max(0);
    let gap_to_above = if my_rank > 0 {
        (sorted_sc[my_rank - 1] - my_sc).max(0)
    } else {
        0
    };
    let gap_to_below = if my_rank < 3 {
        (my_sc - sorted_sc[my_rank + 1]).max(0)
    } else {
        0
    };
    let gap_to_3rd = if my_rank == 3 {
        (sorted_sc[2] - my_sc).max(0)
    } else {
        0
    };
    let is_late_game = if inp.bakaze_idx >= 2 || (inp.bakaze_idx == 1 && inp.kyoku >= 3) {
        1.0
    } else {
        0.0
    };
    let is_all_last = if inp.bakaze_idx >= 2 || (inp.bakaze_idx == 1 && inp.kyoku == 4) {
        1.0
    } else {
        0.0
    };

    glob_f[0] = ((gap_to_1st as f32) / 20000.0).min(2.0);
    glob_f[1] = ((gap_to_above as f32) / 20000.0).min(2.0);
    glob_f[2] = ((gap_to_below as f32) / 20000.0).min(2.0);
    glob_f[3] = ((gap_to_3rd as f32) / 20000.0).min(2.0);
    glob_f[4] = is_late_game;
    glob_f[5] = is_all_last;
    glob_f[6] = if my_rank > 0 && gap_to_above <= 2000 {
        1.0
    } else {
        0.0
    };
    glob_f[7] = if my_rank > 0 && gap_to_above <= 3900 {
        1.0
    } else {
        0.0
    };
    glob_f[8] = if my_rank > 0 && gap_to_above <= 5200 {
        1.0
    } else {
        0.0
    };
    glob_f[9] = if my_rank > 0 && gap_to_above <= 8000 {
        1.0
    } else {
        0.0
    };
    glob_f[10] = if my_rank > 0 && gap_to_above <= 12000 {
        1.0
    } else {
        0.0
    };
    glob_f[11] = if my_rank == 3 && gap_to_3rd <= 8000 {
        1.0
    } else {
        0.0
    };

    let eff_sh = if best_post_sh < 99 {
        best_post_sh
    } else {
        inp.cur_sh
    };
    glob_f[12] = ((f32::from(eff_sh.max(0))) / 6.0).min(1.0);
    glob_f[13] = ((best_live_waits as f32) / 16.0).min(1.0);
    glob_f[14] = ((best_dama_score as f32) / 16000.0).min(1.0);
    glob_f[15] = ((best_riichi_score as f32) / 16000.0).min(1.0);
    glob_f[16] = any_dama_yaku;
    glob_f[17] = any_dama_mangan;
    glob_f[18] = any_furiten_tenpai;
    glob_f[19] = if meld_has_yakuhai { 1.0 } else { 0.0 };

    let th = total_hand.max(1) as f32;
    glob_f[20] = ((pair_cnt as f32) / 6.0).min(1.0);
    glob_f[21] = ((trip_cnt as f32) / 4.0).min(1.0);
    glob_f[22] = 1.0 - (non_simple_cnt as f32) / th;
    glob_f[23] = ((suit_cnt[0].max(suit_cnt[1]).max(suit_cnt[2]) + suit_cnt[3]) as f32) / th;
    glob_f[24] = (suit_cnt[3] as f32) / th;
    glob_f[25] = ((yakuhai_pairs as f32) / 3.0).min(1.0);
    glob_f[26] = (f32::from(inp.own_mid_tedashi) / 6.0).min(1.0);
    glob_f[27] = f32::from(inp.own_early_honors) / 4.0;

    (tile_f, glob_f)
}

/// Input bundle for `compute_call_lookahead` (matches `call_lookahead_v5.py::compute_call_feat`).
#[derive(Debug, Clone)]
pub struct CallLookaheadInput {
    pub counts34: [u8; 34],
    pub aka_hand: [bool; 3],
    pub own_melds: Vec<TacticalMeld>,
    pub unseen34: [u8; 34],
    pub dora_inds37: Vec<u8>,
    pub dora_mult: [u8; 34],
    pub mask46: [bool; 46],
    pub is_call_response: bool,
    pub offered_t34: Option<u8>,
    pub offered_is_red: bool,
    pub seat: u8,
    pub oya: u8,
    pub bakaze_idx: u8,
    pub cur_sh: i8,
    pub kan_mask: Option<[bool; 34]>,
    pub is_riichi: bool,
}

fn open_yaku_score(
    counts34: &[u8; 34],
    melds_all: &[TacticalMeld],
    yakuhai_mask: u64,
    is_open: bool,
    tenpai_has_yaku: bool,
) -> f32 {
    if tenpai_has_yaku || !is_open {
        return 1.0;
    }
    for m in melds_all {
        if m.kind != 0 {
            let t0 = face37_to_t34(m.faces37[0]);
            if (yakuhai_mask & (1u64 << t0)) != 0 {
                return 1.0;
            }
        }
    }
    let mut non_simple = 0usize;
    let mut suit_flags = [false; 3];
    let mut has_yh_pair = false;
    for t in 0..34 {
        let c = usize::from(counts34[t]);
        if c > 0 {
            if !IS_SIMPLE_34[t] {
                non_simple += c;
            }
            if t < 27 {
                suit_flags[t / 9] = true;
            } else if (yakuhai_mask & (1u64 << t)) != 0 && c >= 2 {
                has_yh_pair = true;
            }
        }
    }
    for m in melds_all {
        for &f37 in &m.faces37[..usize::from(m.len)] {
            let t = face37_to_t34(f37);
            if !IS_SIMPLE_34[t] {
                non_simple += 1;
            }
            if t < 27 {
                suit_flags[t / 9] = true;
            }
        }
    }
    if non_simple == 0 {
        return 1.0;
    }
    if usize::from(suit_flags[0]) + usize::from(suit_flags[1]) + usize::from(suit_flags[2]) <= 1 {
        return 1.0;
    }
    if has_yh_pair || non_simple <= 1 {
        return 0.5;
    }
    0.0
}

fn total_dora(
    counts34: &[u8; 34],
    aka_hand: [bool; 3],
    melds_all: &[TacticalMeld],
    dora_mult: &[u8; 34],
) -> u32 {
    let mut tot = 0u32;
    for t in 0..34 {
        tot += u32::from(counts34[t]) * u32::from(dora_mult[t]);
    }
    for &a in &aka_hand {
        if a {
            tot += 1;
        }
    }
    for m in melds_all {
        for &f37 in &m.faces37[..usize::from(m.len)] {
            tot += u32::from(dora_mult[face37_to_t34(f37)]);
            if f37 >= 34 {
                tot += 1;
            }
        }
    }
    tot
}

#[expect(
    clippy::too_many_arguments,
    reason = "reuse precomputed visibility and dora tables across standing hand evaluations"
)]
fn eval_standing_hand(
    c_hand: &[u8; 34],
    aka_h: [bool; 3],
    melds_all: &[TacticalMeld],
    is_open: bool,
    unseen34: &[u8; 34],
    dora_ind_136: &[u8],
    dora_mult: &[u8; 34],
    cond: Conditions,
    yakuhai_mask: u64,
) -> (i8, u32, f32, u32, u32, u32) {
    let lut = luts();
    let codes = encode34(c_hand);
    let n_meld = melds_all.len();
    let owned = add_melds_to_owned(c_hand, melds_all);
    let post_sh = lut.shanten(c_hand, &codes, n_meld);
    let (uk, wmask) = exact_ukeire_4p_owned(c_hand, &codes, n_meld, post_sh, &owned, unseen34);

    let mut live_waits = 0u32;
    let mut max_pts = 0u32;
    let mut tenpai_has_yaku = false;
    if post_sh <= 0 && wmask != 0 {
        live_waits = uk;
        let (cmelds, cm_len) = tactical_melds_to_compact(melds_all);
        let concealed_reds = u8::from(aka_h[0]) + u8::from(aka_h[1]) + u8::from(aka_h[2]);
        let p_wind = cond.player_wind as u8;
        let r_wind = cond.round_wind as u8;
        let is_oya = p_wind == 0;
        let _ = dora_ind_136;
        let mut rem = wmask;
        while rem != 0 {
            let w = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let out = fast_score_14(
                lut,
                c_hand,
                &codes,
                concealed_reds,
                aka_h[2],
                &cmelds[..cm_len],
                w as u8,
                false,
                dora_mult,
                cond.tsumo,
                cond.riichi,
                cond.double_riichi,
                p_wind,
                r_wind,
            );
            if out.is_win {
                tenpai_has_yaku = true;
                let eff_han = if out.yakuman_mult > 0 {
                    out.yakuman_mult.saturating_mul(13)
                } else {
                    out.han
                };
                let sc = calculate_score(eff_han, out.fu as u8, is_oya, cond.tsumo, 0, 4);
                max_pts = max_pts.max(sc.total);
            }
        }
    }
    let oy = open_yaku_score(c_hand, melds_all, yakuhai_mask, is_open, tenpai_has_yaku);
    let dtot = total_dora(c_hand, aka_h, melds_all, dora_mult);
    (post_sh, uk, oy, live_waits, max_pts, dtot)
}

#[expect(
    clippy::too_many_arguments,
    reason = "reuse shared scoring tables while varying the post-call hand and kuikae mask"
)]
fn eval_call_with_discard(
    c_after: &[u8; 34],
    aka_after: [bool; 3],
    melds_after: &[TacticalMeld],
    kuikae_mask: u64,
    unseen34: &[u8; 34],
    dora_ind_136: &[u8],
    dora_mult: &[u8; 34],
    cond: Conditions,
    yakuhai_mask: u64,
) -> (i8, u32, f32, u32, u32, u32) {
    let lut = luts();
    let n_meld = melds_after.len();
    let codes_after = encode34(c_after);
    let cache = lut.shanten_cache(c_after, &codes_after, n_meld);
    let mut disc_sh = [99i8; 34];
    let mut best_sh = 99i8;
    let mut any = false;

    for d in 0..34 {
        if c_after[d] == 0 || ((kuikae_mask >> d) & 1) != 0 {
            continue;
        }
        any = true;
        let sh = cache.shanten_after_sub(lut, c_after, &codes_after, d);
        disc_sh[d] = sh;
        best_sh = best_sh.min(sh);
    }

    if !any {
        return (6, 0, 0.0, 0, 0, 0);
    }

    let mut best_key = (-999i32, -1i32, -1i32, -1i32, -1i32);
    let mut best_res = (best_sh, 0, 0.0, 0, 0, 0);
    for d in 0..34 {
        if disc_sh[d] != best_sh {
            continue;
        }
        let mut c_d = *c_after;
        c_d[d] -= 1;
        let mut aka_d = aka_after;
        if d == 4 && aka_d[0] && c_d[4] == 0 {
            aka_d[0] = false;
        } else if d == 13 && aka_d[1] && c_d[13] == 0 {
            aka_d[1] = false;
        } else if d == 22 && aka_d[2] && c_d[22] == 0 {
            aka_d[2] = false;
        }
        let res = eval_standing_hand(
            &c_d,
            aka_d,
            melds_after,
            true,
            unseen34,
            dora_ind_136,
            dora_mult,
            cond,
            yakuhai_mask,
        );
        let (post_sh, uk, oy, _lw, mpts, dtot) = res;
        let key = (
            -i32::from(post_sh),
            i32::from(post_sh <= 0 && mpts > 0),
            uk as i32,
            (oy * 10.0) as i32,
            (mpts + dtot * 500) as i32,
        );
        if key > best_key {
            best_key = key;
            best_res = res;
        }
    }
    best_res
}

fn consume_tiles(
    c_base: &[u8; 34],
    aka_base: [bool; 3],
    consumed: &[usize],
    off_t34: usize,
    off_red: bool,
) -> ([u8; 34], [bool; 3], [u8; 4], u8, bool) {
    let mut c_new = *c_base;
    let mut aka_new = aka_base;
    let mut faces = [0u8; 4];
    let mut len = 0usize;
    let off_f37 = if off_red && (off_t34 == 4 || off_t34 == 13 || off_t34 == 22) {
        34 + (off_t34 / 9) as u8
    } else {
        off_t34 as u8
    };
    faces[len] = off_f37;
    len += 1;
    let mut uses_r5 = off_red;

    for &ct in consumed {
        c_new[ct] = c_new[ct].saturating_sub(1);
        let f37 = if ct == 4 || ct == 13 || ct == 22 {
            let si = ct / 9;
            if aka_new[si] {
                aka_new[si] = false;
                uses_r5 = true;
                34 + si as u8
            } else {
                ct as u8
            }
        } else {
            ct as u8
        };
        if len < 4 {
            faces[len] = f37;
            len += 1;
        }
    }
    (c_new, aka_new, faces, len as u8, uses_r5)
}

/// Compute `[5, 10]` post-call lookahead features matching `call_lookahead_v5.py::compute_call_feat`.
pub fn compute_call_lookahead(inp: &CallLookaheadInput) -> [[f32; 10]; 5] {
    let mut out = [[0.0f32; 10]; 5];
    if !(inp.mask46[38] || inp.mask46[39] || inp.mask46[40] || inp.mask46[41] || inp.mask46[42]) {
        return out;
    }

    let lut = luts();
    let dora_ind_136: Vec<u8> = inp
        .dora_inds37
        .iter()
        .map(|&f| {
            let t34 = face37_to_t34(f) as u8;
            t34 * 4
                + if f >= 34 {
                    0
                } else if t34 == 4 || t34 == 13 || t34 == 22 {
                    1
                } else {
                    0
                }
        })
        .collect();
    let p_wind = (inp.seat + 4 - inp.oya) % 4;
    let r_wind = inp.bakaze_idx;
    let cond_open = Conditions {
        tsumo: false,
        riichi: false,
        player_wind: Wind::from(p_wind),
        round_wind: Wind::from(r_wind),
        ..Default::default()
    };
    let cond_ankan = Conditions {
        tsumo: false,
        riichi: inp.is_riichi,
        player_wind: Wind::from(p_wind),
        round_wind: Wind::from(r_wind),
        ..Default::default()
    };
    let yakuhai_mask: u64 = (1u64 << 31)
        | (1u64 << 32)
        | (1u64 << 33)
        | (1u64 << (27 + usize::from(r_wind)))
        | (1u64 << (27 + usize::from(p_wind)));

    let n_meld = inp.own_melds.len();
    let own_open_melds = inp.own_melds.iter().filter(|m| m.is_open()).count();

    let base_owned = add_melds_to_owned(&inp.counts34, &inp.own_melds);
    // Baseline current hand ukeire
    let mut cur_sh = inp.cur_sh;
    let cur_uk: u32 = if inp.is_call_response {
        let codes = encode34(&inp.counts34);
        exact_ukeire_4p_owned(
            &inp.counts34,
            &codes,
            n_meld,
            cur_sh.max(0),
            &base_owned,
            &inp.unseen34,
        )
        .0
    } else {
        let mut legal_disc = [false; 34];
        legal_disc.copy_from_slice(&inp.mask46[..34]);
        if inp.mask46[34] {
            legal_disc[4] = true;
        }
        if inp.mask46[35] {
            legal_disc[13] = true;
        }
        if inp.mask46[36] {
            legal_disc[22] = true;
        }
        let has_legal = (0..34).any(|d| legal_disc[d] && inp.counts34[d] > 0);

        let codes_base = encode34(&inp.counts34);
        let cache = lut.shanten_cache(&inp.counts34, &codes_base, n_meld);
        let mut d_shs = [99i8; 34];
        let mut best_d_sh = 99i8;
        for d in 0..34 {
            if inp.counts34[d] > 0 && (!has_legal || legal_disc[d]) {
                let sh_d = cache.shanten_after_sub(lut, &inp.counts34, &codes_base, d);
                d_shs[d] = sh_d;
                best_d_sh = best_d_sh.min(sh_d);
            }
        }
        let mut c_work = inp.counts34;
        let mut owned_work = base_owned;
        let mut codes_work = codes_base;
        let mut best_uk = 1u32;
        for d in 0..34 {
            if d_shs[d] == best_d_sh {
                c_work[d] -= 1;
                owned_work[d] = owned_work[d].saturating_sub(1);
                let sd = (d / 9).min(3);
                codes_work[sd] -= POW34[d];
                let (uk_d, _) = exact_ukeire_4p_owned(
                    &c_work,
                    &codes_work,
                    n_meld,
                    best_d_sh.max(0),
                    &owned_work,
                    &inp.unseen34,
                );
                best_uk = best_uk.max(uk_d);
                c_work[d] += 1;
                owned_work[d] = base_owned[d];
                codes_work[sd] += POW34[d];
            }
        }
        if best_d_sh < 99 {
            cur_sh = best_d_sh;
        }
        best_uk
    };
    let denom_uk = cur_uk.max(1) as f32;

    let mut fill_row = |row_idx: usize,
                        post_sh: i8,
                        uk: u32,
                        oy: f32,
                        lw: u32,
                        mpts: u32,
                        uses_red: bool,
                        dtot: u32| {
        let sh_drop = (f32::from(cur_sh - post_sh) / 2.0).clamp(-0.5, 1.0);
        out[row_idx][0] = 1.0;
        out[row_idx][1] = sh_drop;
        out[row_idx][2] = (f32::from(post_sh) / 6.0).clamp(0.0, 1.0);
        out[row_idx][3] = ((uk as f32) / 40.0).clamp(0.0, 1.0);
        out[row_idx][4] = ((uk as f32) / denom_uk).clamp(0.0, 2.0) / 2.0;
        out[row_idx][5] = oy;
        out[row_idx][6] = if post_sh <= 0 {
            ((lw as f32) / 16.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out[row_idx][7] = if post_sh <= 0 {
            ((mpts as f32) / 16000.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out[row_idx][8] = if uses_red { 1.0 } else { 0.0 };
        out[row_idx][9] = ((dtot as f32) / 8.0).clamp(0.0, 1.0);
    };

    // Slots 0..2: Chi-L / Chi-M / Chi-H
    if let Some(off_u8) = inp.offered_t34
        && off_u8 < 27
    {
        let off = usize::from(off_u8);
        let r = off % 9;
        let b = off - r;
        type ChiSpec = (usize, usize, Option<(usize, usize)>, u64);
        let chi_specs: [ChiSpec; 3] = [
            (
                0,
                38,
                if r <= 6 {
                    Some((b + r + 1, b + r + 2))
                } else {
                    None
                },
                (1u64 << off) | if r <= 5 { 1u64 << (b + r + 3) } else { 0 },
            ),
            (
                1,
                39,
                if (1..=7).contains(&r) {
                    Some((b + r - 1, b + r + 1))
                } else {
                    None
                },
                1u64 << off,
            ),
            (
                2,
                40,
                if r >= 2 {
                    Some((b + r - 2, b + r - 1))
                } else {
                    None
                },
                (1u64 << off) | if r >= 3 { 1u64 << (b + r - 3) } else { 0 },
            ),
        ];
        for (row_idx, act_id, pair_opt, kuikae) in chi_specs {
            if !inp.mask46[act_id] {
                continue;
            }
            let Some((p0, p1)) = pair_opt else { continue };
            if inp.counts34[p0] == 0 || inp.counts34[p1] == 0 {
                continue;
            }
            let (c_a, aka_a, faces, len, ur5) = consume_tiles(
                &inp.counts34,
                inp.aka_hand,
                &[p0, p1],
                off,
                inp.offered_is_red,
            );
            let mut m_after = inp.own_melds.clone();
            m_after.push(TacticalMeld {
                kind: 0,
                len,
                faces37: faces,
            });
            let (post_sh, uk, oy, lw, mpts, dtot) = eval_call_with_discard(
                &c_a,
                aka_a,
                &m_after,
                kuikae,
                &inp.unseen34,
                &dora_ind_136,
                &inp.dora_mult,
                cond_open,
                yakuhai_mask,
            );
            fill_row(row_idx, post_sh, uk, oy, lw, mpts, ur5, dtot);
        }
    }

    // Slot 3: Pon (action 41)
    if inp.mask46[41]
        && let Some(off_u8) = inp.offered_t34
    {
        let off = usize::from(off_u8);
        if off < 34 && inp.counts34[off] >= 2 {
            let (c_a, aka_a, faces, len, ur5) = consume_tiles(
                &inp.counts34,
                inp.aka_hand,
                &[off, off],
                off,
                inp.offered_is_red,
            );
            let mut m_after = inp.own_melds.clone();
            m_after.push(TacticalMeld {
                kind: 1,
                len,
                faces37: faces,
            });
            let (post_sh, uk, oy, lw, mpts, dtot) = eval_call_with_discard(
                &c_a,
                aka_a,
                &m_after,
                1u64 << off,
                &inp.unseen34,
                &dora_ind_136,
                &inp.dora_mult,
                cond_open,
                yakuhai_mask,
            );
            fill_row(3, post_sh, uk, oy, lw, mpts, ur5, dtot);
        }
    }

    // Slot 4: Kan (action 42)
    if inp.mask46[42] {
        if inp.is_call_response {
            if let Some(off_u8) = inp.offered_t34 {
                let off = usize::from(off_u8);
                if off < 34 && inp.counts34[off] >= 3 {
                    let (c_a, aka_a, faces, len, ur5) = consume_tiles(
                        &inp.counts34,
                        inp.aka_hand,
                        &[off, off, off],
                        off,
                        inp.offered_is_red,
                    );
                    let mut m_after = inp.own_melds.clone();
                    m_after.push(TacticalMeld {
                        kind: 2,
                        len,
                        faces37: faces,
                    });
                    let (post_sh, uk, oy, lw, mpts, dtot) = eval_standing_hand(
                        &c_a,
                        aka_a,
                        &m_after,
                        true,
                        &inp.unseen34,
                        &dora_ind_136,
                        &inp.dora_mult,
                        cond_open,
                        yakuhai_mask,
                    );
                    fill_row(4, post_sh, uk, oy, lw, mpts, ur5, dtot);
                }
            }
        } else {
            let mut kan_bits = 0u64;
            if let Some(km) = inp.kan_mask {
                for (t, &ok) in km.iter().enumerate() {
                    if ok {
                        kan_bits |= 1u64 << t;
                    }
                }
            } else {
                for t in 0..34 {
                    if inp.counts34[t] == 4 {
                        kan_bits |= 1u64 << t;
                    }
                }
                for m in &inp.own_melds {
                    if m.kind == 1 {
                        let t0 = face37_to_t34(m.faces37[0]);
                        if inp.counts34[t0] > 0 {
                            kan_bits |= 1u64 << t0;
                        }
                    }
                }
            }

            let mut best_key = (-999i32, -1i32, -1i32, -1i32);
            let mut best_vals: Option<(i8, u32, f32, u32, u32, bool, u32)> = None;
            let mut rem = kan_bits;
            while rem != 0 {
                let kt = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let (res, ur5) = if inp.counts34[kt] == 4 {
                    let mut c_a = inp.counts34;
                    c_a[kt] = 0;
                    let mut aka_a = inp.aka_hand;
                    let mut ur5 = false;
                    let mut faces = [kt as u8; 4];
                    if kt == 4 || kt == 13 || kt == 22 {
                        let si = kt / 9;
                        if aka_a[si] {
                            aka_a[si] = false;
                            faces[0] = 34 + si as u8;
                            ur5 = true;
                        }
                    }
                    let mut m_after = inp.own_melds.clone();
                    m_after.push(TacticalMeld {
                        kind: 3,
                        len: 4,
                        faces37: faces,
                    });
                    let r = eval_standing_hand(
                        &c_a,
                        aka_a,
                        &m_after,
                        own_open_melds > 0,
                        &inp.unseen34,
                        &dora_ind_136,
                        &inp.dora_mult,
                        cond_ankan,
                        yakuhai_mask,
                    );
                    (r, ur5)
                } else if inp.counts34[kt] > 0 {
                    let mut c_a = inp.counts34;
                    c_a[kt] -= 1;
                    let mut aka_a = inp.aka_hand;
                    let mut ur5 = false;
                    let mut add_f = kt as u8;
                    if kt == 4 || kt == 13 || kt == 22 {
                        let si = kt / 9;
                        if aka_a[si] && c_a[kt] == 0 {
                            aka_a[si] = false;
                            add_f = 34 + si as u8;
                            ur5 = true;
                        }
                    }
                    let mut m_after = Vec::with_capacity(inp.own_melds.len());
                    let mut upgraded = false;
                    for m in &inp.own_melds {
                        if !upgraded && m.kind == 1 && face37_to_t34(m.faces37[0]) == kt {
                            let mut faces = m.faces37;
                            faces[3] = add_f;
                            m_after.push(TacticalMeld {
                                kind: 4,
                                len: 4,
                                faces37: faces,
                            });
                            upgraded = true;
                        } else {
                            m_after.push(*m);
                        }
                    }
                    let r = eval_standing_hand(
                        &c_a,
                        aka_a,
                        &m_after,
                        true,
                        &inp.unseen34,
                        &dora_ind_136,
                        &inp.dora_mult,
                        cond_open,
                        yakuhai_mask,
                    );
                    (r, ur5)
                } else {
                    continue;
                };
                let (post_sh, uk, oy, lw, mpts, dtot) = res;
                let key = (
                    -i32::from(post_sh),
                    uk as i32,
                    (oy * 10.0) as i32,
                    (mpts + dtot * 500) as i32,
                );
                if key > best_key {
                    best_key = key;
                    best_vals = Some((post_sh, uk, oy, lw, mpts, ur5, dtot));
                }
            }
            if let Some((post_sh, uk, oy, lw, mpts, ur5, dtot)) = best_vals {
                fill_row(4, post_sh, uk, oy, lw, mpts, ur5, dtot);
            }
        }
    }

    out
}

/// Rayon-parallel batch `compute_deep_self_features`.
pub fn compute_deep_self_features_batch(
    inputs: &[DeepSelfInput],
) -> Vec<([[f32; 34]; 12], [f32; 28])> {
    #[cfg(feature = "parallel")]
    if inputs.len() >= 4 {
        return inputs.par_iter().map(compute_deep_self_features).collect();
    }
    inputs.iter().map(compute_deep_self_features).collect()
}

/// Rayon-parallel batch `compute_call_lookahead`.
pub fn compute_call_lookahead_batch(inputs: &[CallLookaheadInput]) -> Vec<[[f32; 10]; 5]> {
    #[cfg(feature = "parallel")]
    if inputs.len() >= 4 {
        return inputs.par_iter().map(compute_call_lookahead).collect();
    }
    inputs.iter().map(compute_call_lookahead).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_ukeire_4p_includes_missing_yaochuu_for_sub10_kokushi_hand() {
        // 8 distinct terminals/honors (no pair) + 5 isolated non-terminals: kokushi shanten = 5.
        let mut counts = [0u8; 34];
        for k in [0, 8, 9, 17, 18, 26, 27, 28, 3, 12, 21, 5, 15] {
            counts[k] = 1;
        }
        let codes = encode34(&counts);
        let lut = luts();
        let cur_sh = lut.shanten(&counts, &codes, 0);
        let mut unseen = [0u8; 34];
        for i in 0..34 {
            unseen[i] = 4 - counts[i];
        }
        let mut brute_uk = 0u32;
        for dt in 0..34 {
            if unseen[dt] == 0 {
                continue;
            }
            let mut c2 = counts;
            let mut codes2 = codes;
            c2[dt] += 1;
            codes2[(dt / 9).min(3)] += POW34[dt];
            if lut.shanten(&c2, &codes2, 0) < cur_sh {
                brute_uk += u32::from(unseen[dt]);
            }
        }
        let (uk, _) = exact_ukeire_4p(&counts, &codes, 0, cur_sh, &unseen);
        assert_eq!(uk, brute_uk);
    }

    #[test]
    fn exact_ukeire_3p_excludes_absent_manzu_and_matches_bruteforce() {
        // Hand with 1m, 9m, pinzu, souzu, honors (no 2m..8m) at shanten >= 1.
        let mut counts = [0u8; 34];
        for k in [0, 8, 9, 10, 12, 13, 18, 19, 21, 22, 27, 28, 30] {
            counts[k] = 1;
        }
        let codes = encode34(&counts);
        let lut = luts();
        let cur_sh = lut.shanten_3p(&counts, &codes, 0);
        assert!(cur_sh >= 1);
        let mut unseen = [0u8; 34];
        for i in 0..34 {
            unseen[i] = if (1..=7).contains(&i) {
                0
            } else {
                4 - counts[i]
            };
        }
        let mut brute_uk = 0u32;
        for dt in 0..34 {
            if (1..=7).contains(&dt) || unseen[dt] == 0 {
                continue;
            }
            let mut c2 = counts;
            let mut codes2 = codes;
            c2[dt] += 1;
            codes2[(dt / 9).min(3)] += POW34[dt];
            if lut.shanten_3p(&c2, &codes2, 0) < cur_sh {
                brute_uk += u32::from(unseen[dt]);
            }
        }
        let (uk, _) = exact_ukeire_3p(&counts, &codes, 0, cur_sh, &unseen);
        assert_eq!(uk, brute_uk);
        let (shs, uks) = batch_ukeire_3p(&counts, &unseen, Some(&[0]));
        assert_eq!(shs, vec![cur_sh]);
        assert_eq!(uks, vec![brute_uk as u16]);
    }

    #[test]
    fn exact_ukeire_3p_and_4p_do_not_drop_chiitoi_or_locked_quad_draws() {
        let lut = luts();
        // 1) Chiitoitsu 1-triplet + 5-pairs (kinds = 6 < 7): any of the 21 absent valid 3P kinds (84 tiles)
        // drops shanten 1 -> 0!
        let mut chiitoi = [0u8; 34];
        chiitoi[0] = 3; // 1m x3
        chiitoi[8] = 2; // 9m x2
        chiitoi[27] = 2;
        chiitoi[28] = 2;
        chiitoi[29] = 2;
        chiitoi[30] = 2;
        let c_codes = encode34(&chiitoi);
        let mut unseen_3p = [0u8; 34];
        let mut unseen_4p = [0u8; 34];
        for i in 0..34 {
            unseen_4p[i] = 4 - chiitoi[i];
            unseen_3p[i] = if (1..=7).contains(&i) {
                0
            } else {
                4 - chiitoi[i]
            };
        }
        assert_eq!(lut.shanten_3p(&chiitoi, &c_codes, 0), 1);
        let (uk3, _) = exact_ukeire_3p(&chiitoi, &c_codes, 0, 1, &unseen_3p);
        assert_eq!(uk3, 84);
        assert_eq!(lut.shanten(&chiitoi, &c_codes, 0), 1);
        let (uk4, _) = exact_ukeire_4p(&chiitoi, &c_codes, 0, 1, &unseen_4p);
        assert_eq!(uk4, 112);

        // 2) Locked quad 1m x4 with 3 open melds (n_meld = 3): any other valid tile supplies the tanki pair!
        let mut quad3 = [0u8; 34];
        quad3[0] = 4;
        let q_codes = encode34(&quad3);
        let mut u3_quad = [4u8; 34];
        u3_quad[0] = 0;
        for u in &mut u3_quad[1..=7] {
            *u = 0;
        }
        assert_eq!(lut.shanten_3p(&quad3, &q_codes, 3), 1);
        let (uk_q3, _) = exact_ukeire_3p(&quad3, &q_codes, 3, 1, &u3_quad);
        assert_eq!(uk_q3, 104);

        // 3) Closed 1m x4 + 1p x3 + 9p x3 + 1s x3 (cur_sh = 1): any non-1m valid Sanma tile drops shanten -> 0.
        let mut closed_q = [0u8; 34];
        closed_q[0] = 4;
        closed_q[9] = 3;
        closed_q[17] = 3;
        closed_q[18] = 3;
        let cq_codes = encode34(&closed_q);
        let mut cq_unseen = [0u8; 34];
        for i in 0..34 {
            cq_unseen[i] = if (1..=7).contains(&i) {
                0
            } else {
                4 - closed_q[i]
            };
        }
        let mut brute = 0u32;
        for dt in 0..34 {
            if (1..=7).contains(&dt) || cq_unseen[dt] == 0 || closed_q[dt] >= 4 {
                continue;
            }
            let mut c2 = closed_q;
            let mut cd2 = cq_codes;
            c2[dt] += 1;
            cd2[(dt / 9).min(3)] += POW34[dt];
            if lut.shanten_3p(&c2, &cd2, 0) < 1 {
                brute += u32::from(cq_unseen[dt]);
            }
        }
        assert_eq!(brute, 92);
        let (uk_cq, _) = exact_ukeire_3p(&closed_q, &cq_codes, 0, 1, &cq_unseen);
        assert_eq!(uk_cq, 92);
    }
}
