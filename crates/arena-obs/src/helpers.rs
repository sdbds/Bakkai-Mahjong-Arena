//! Shared tile-plane, dora-next, and red-five helpers for 4P and 3P observation encoders.

use arena_lut::rule::GameRule;

/// Compact tile dimension for 3-player mahjong (sanma):
/// 27 valid tile types: 1m, 9m, 1-9p, 1-9s, 4 winds, 3 dragons (no 2m-8m).
pub const TILE_DIM_3P: usize = 27;

/// Map tile34 index (`0..34`) to compact 27-tile sanma index.
#[inline]
pub fn tile34_to_compact(tile34: usize) -> Option<usize> {
    match tile34 {
        0 => Some(0),
        1..=7 => None,
        8..=33 => Some(tile34 - 7),
        _ => None,
    }
}

/// Write a scalar value broadcast across `width` tile positions into a flat channel-major buffer.
#[inline]
pub fn broadcast_scalar(buf: &mut [f32], width: usize, ch_offset: usize, ch: usize, val: f32) {
    let start = (ch_offset + ch) * width;
    buf[start..start + width].fill(val);
}

#[inline]
pub fn set_val(buf: &mut [f32], width: usize, ch_offset: usize, ch: usize, tile: usize, val: f32) {
    buf[(ch_offset + ch) * width + tile] = val;
}

#[inline]
pub fn add_val(buf: &mut [f32], width: usize, ch_offset: usize, ch: usize, tile: usize, val: f32) {
    buf[(ch_offset + ch) * width + tile] += val;
}

/// Next tile in 4P dora sequence (returns first physical ID `t34 * 4`).
#[inline]
pub fn get_next_tile(tile: u32) -> u8 {
    let t34 = tile / 4;
    let suit = t34 / 9;
    let rank = t34 % 9;
    if suit < 3 {
        let next_rank = if rank == 8 { 0 } else { rank + 1 };
        ((suit * 9 + next_rank) * 4) as u8
    } else if (27..31).contains(&t34) {
        ((27 + (t34 - 27 + 1) % 4) * 4) as u8
    } else if (31..34).contains(&t34) {
        ((31 + (t34 - 31 + 1) % 3) * 4) as u8
    } else {
        tile as u8
    }
}

/// Next tile in 3P Sanma dora sequence (`1m <-> 9m`, skips `2m..8m`).
#[inline]
pub fn get_next_tile_sanma(tile: u32) -> u8 {
    match tile / 4 {
        0 => 32, // 1m -> 9m
        8 => 0,  // 9m -> 1m
        1..=7 => tile as u8,
        _ => get_next_tile(tile),
    }
}

/// Rule-aware red-five check for `u32` physical tile IDs (`0..136`).
#[inline]
pub fn is_aka_u32(tid: u32, rule: &GameRule) -> bool {
    tid < 136 && rule.is_aka_tile(tid as u8)
}

/// Calculate 4P shanten + effective discard count + best ukeire in O(1) LUT time.
pub fn shanten_efficiency_4p(hand: &[u32], visible: &[u32]) -> (i8, usize, usize) {
    use arena_lut::lut::{POW34, encode34, luts};
    let lut = luts();
    let mut counts = [0u8; 34];
    for &t in hand {
        let k = (t / 4) as usize;
        if k < 34 {
            counts[k] = counts[k].saturating_add(1);
        }
    }
    let n_tiles: usize = counts.iter().map(|&c| usize::from(c)).sum();
    let n_meld = 4usize.saturating_sub(n_tiles / 3);
    let codes = encode34(&counts);
    let cur_sh = lut.shanten(&counts, &codes, n_meld);

    let mut vis = counts;
    for &t in visible {
        let k = (t / 4) as usize;
        if k < 34 {
            vis[k] = vis[k].saturating_add(1);
        }
    }
    let mut unseen = [0u8; 34];
    for i in 0..34 {
        unseen[i] = 4u8.saturating_sub(vis[i]);
    }

    if n_tiles % 3 == 2 {
        let mut best_ukeire = 0usize;
        let mut eff_mask = 0u64;
        for disc in 0..34 {
            if counts[disc] == 0 {
                continue;
            }
            let mut c = counts;
            let mut cd = codes;
            c[disc] -= 1;
            cd[(disc / 9).min(3)] -= POW34[disc];
            let sh = lut.shanten(&c, &cd, n_meld);
            if sh == cur_sh {
                let (uk, mask) = arena_lut::tactical::exact_ukeire_4p(&c, &cd, n_meld, sh, &unseen);
                eff_mask |= mask;
                best_ukeire = best_ukeire.max(uk as usize);
            }
        }
        (cur_sh, eff_mask.count_ones() as usize, best_ukeire)
    } else {
        let (uk, mask) =
            arena_lut::tactical::exact_ukeire_4p(&counts, &codes, n_meld, cur_sh, &unseen);
        (cur_sh, mask.count_ones() as usize, uk as usize)
    }
}

/// Calculate 3P shanten + effective count + best ukeire in O(1) LUT time.
pub fn shanten_efficiency_3p(hand: &[u32], visible: &[u32]) -> (i8, usize, usize) {
    use arena_lut::lut::{POW34, encode34, luts};
    use arena_lut::types::SANMA_VALID_TILE_TYPES;
    let lut = luts();
    let mut counts = [0u8; 34];
    for &t in hand {
        let k = (t / 4) as usize;
        if k < 34 {
            counts[k] = counts[k].saturating_add(1);
        }
    }
    let n_tiles: usize = counts.iter().map(|&c| usize::from(c)).sum();
    let n_meld = 4usize.saturating_sub(n_tiles / 3);
    let codes = encode34(&counts);
    let cur_sh = lut.shanten_3p(&counts, &codes, n_meld);

    let mut vis = counts;
    for &t in visible {
        let k = (t / 4) as usize;
        if k < 34 {
            vis[k] = vis[k].saturating_add(1);
        }
    }
    let mut unseen = [0u8; 34];
    for &i in &SANMA_VALID_TILE_TYPES {
        let k = usize::from(i);
        unseen[k] = 4u8.saturating_sub(vis[k]);
    }

    let ukeire_3p = |c: &[u8; 34], cd: &[u32; 4], sh: i8| -> (usize, u64) {
        let mut uk = 0usize;
        let mut mask = 0u64;
        if sh < 0 {
            return (0, 0);
        }
        let mut c2 = *c;
        let mut cd2 = *cd;
        for &k8 in &SANMA_VALID_TILE_TYPES {
            let k = usize::from(k8);
            if c2[k] >= 4 {
                continue;
            }
            c2[k] += 1;
            cd2[(k / 9).min(3)] += POW34[k];
            if lut.shanten_3p(&c2, &cd2, n_meld) < sh {
                mask |= 1u64 << k;
                uk += usize::from(unseen[k]);
            }
            c2[k] -= 1;
            cd2[(k / 9).min(3)] -= POW34[k];
        }
        (uk, mask)
    };

    if n_tiles % 3 == 2 {
        let mut best_uk = 0usize;
        let mut eff_mask = 0u64;
        for &k8 in &SANMA_VALID_TILE_TYPES {
            let disc = usize::from(k8);
            if counts[disc] == 0 {
                continue;
            }
            let mut c = counts;
            let mut cd = codes;
            c[disc] -= 1;
            cd[(disc / 9).min(3)] -= POW34[disc];
            let sh = lut.shanten_3p(&c, &cd, n_meld);
            if sh == cur_sh {
                let (uk, mask) = ukeire_3p(&c, &cd, sh);
                eff_mask |= mask;
                best_uk = best_uk.max(uk);
            }
        }
        (cur_sh, eff_mask.count_ones() as usize, best_uk)
    } else {
        let (uk, mask) = ukeire_3p(&counts, &codes, cur_sh);
        (cur_sh, mask.count_ones() as usize, uk)
    }
}
