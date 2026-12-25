//! MahJax-inspired bit-packed primitives (`TileSet64`, `DecompPack32`, `MeldPack32`, `YakuMask64`)
//! and lossless fixed-width `GameRule` binary serialization (`40 B`).
//!
//! Designed for 100% safe Rust (`#![forbid(unsafe_code)]`), SIMD/GPU register alignment,
//! and zero-allocation replay & training pipelines.

use crate::rule::GameRule;
use crate::types::{Meld, MeldType};
use serde::{Deserialize, Serialize};

use crate::lut::{SuitPattern, encode_suit9, luts};

/// Bitmask covering the 34 base tile types (`bits 0..33`).
pub const TILE34_MASK: u64 = (1u64 << 34) - 1;
/// Bitmask covering the 37 physical tile faces (`bits 0..33` + `34..36` red `5m/5p/5s`).
pub const TILE37_MASK: u64 = (1u64 << 37) - 1;
/// Sanma excluded manzu middle tiles (`2m..8m`, `tile34 = 1..=7`).
pub const SANMA_ABSENT_MASK34: u64 = 0xFE;

/// Native 27-tile Sanma suit-first layout (`S_2`-equivariant Pinzu/Souzu contiguous):
/// `0..9 = 1p..9p`, `9..18 = 1s..9s`, `18 = 1m`, `19 = 9m`, `20..24 = E,S,W,N`, `24..27 = P,F,C`.
pub const SANMA27_COUNT: usize = 27;
/// Native 29-face Sanma winning face layout (`0..27` ordinary + `27 = 0p`, `28 = 0s`).
pub const SANMA29_COUNT: usize = 29;
pub const SANMA27_NORTH: u8 = 23;

pub const SANMA27_TO_TILE34: [u8; SANMA27_COUNT] = [
    9, 10, 11, 12, 13, 14, 15, 16, 17, // 0..9:  1p..9p
    18, 19, 20, 21, 22, 23, 24, 25, 26, // 9..18: 1s..9s
    0, 8, // 18..20: 1m, 9m
    27, 28, 29, 30, // 20..24: E, S, W, N
    31, 32, 33, // 24..27: P, F, C
];

pub const TILE34_TO_SANMA27: [Option<u8>; 34] = [
    Some(18), // 0: 1m
    None,
    None,
    None,
    None,
    None,
    None,
    None,     // 1..8: 2m..8m absent
    Some(19), // 8: 9m
    Some(0),
    Some(1),
    Some(2),
    Some(3),
    Some(4),
    Some(5),
    Some(6),
    Some(7),
    Some(8), // 9..18: 1p..9p
    Some(9),
    Some(10),
    Some(11),
    Some(12),
    Some(13),
    Some(14),
    Some(15),
    Some(16),
    Some(17), // 18..27: 1s..9s
    Some(20),
    Some(21),
    Some(22),
    Some(23), // 27..31: E, S, W, N
    Some(24),
    Some(25),
    Some(26), // 31..34: P, F, C
];

pub const SANMA29_TO_FACE37: [u8; SANMA29_COUNT] = [
    9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 0, 8, 27, 28, 29, 30,
    31, 32, 33, 35, 36, // 27: 0p (5pr), 28: 0s (5sr)
];

pub const FACE37_TO_SANMA29: [Option<u8>; 37] = [
    Some(18),
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    Some(19),
    Some(0),
    Some(1),
    Some(2),
    Some(3),
    Some(4),
    Some(5),
    Some(6),
    Some(7),
    Some(8),
    Some(9),
    Some(10),
    Some(11),
    Some(12),
    Some(13),
    Some(14),
    Some(15),
    Some(16),
    Some(17),
    Some(20),
    Some(21),
    Some(22),
    Some(23),
    Some(24),
    Some(25),
    Some(26),
    None,     // 34: 0m absent
    Some(27), // 35: 0p
    Some(28), // 36: 0s
];

#[inline]
pub const fn sanma29_to_sanma27(face29: u8) -> Option<u8> {
    match face29 {
        0..=26 => Some(face29),
        27 => Some(4),  // 0p -> 5p
        28 => Some(13), // 0s -> 5s
        _ => None,
    }
}

#[inline]
pub const fn tid_to_sanma29(tid: u8) -> Option<u8> {
    if tid >= 136 || (tid >= 4 && tid < 32) {
        return None;
    }
    if tid == 52 {
        return Some(27);
    }
    if tid == 88 {
        return Some(28);
    }
    TILE34_TO_SANMA27[(tid >> 2) as usize]
}

/// Synthetic yaku bit index in `YakuMask64` for `Nagashi Mangan` (`riichienv-core` uses `1..=50` for standard yaku).
pub const ID_NAGASHI_MANGAN: u32 = 51;

/// `u64` bitset representing a set of Mahjong tiles (`bits 0..33` for 34 base tile kinds,
/// `bits 34..36` for red `5m/5p/5s` presence, `bits 37..39` for red `5m/5p/5s` exhaustion).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct TileSet64(pub u64);

impl TileSet64 {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn types_mask34(self) -> u64 {
        self.0 & TILE34_MASK
    }

    #[inline]
    pub const fn faces_mask37(self) -> u64 {
        self.0 & TILE37_MASK
    }

    #[inline]
    pub const fn from_tile34(tile34: u8) -> Self {
        if tile34 < 34 {
            Self(1u64 << tile34)
        } else {
            Self(0)
        }
    }

    #[inline]
    pub fn from_tid(tid: u8, rule: &GameRule) -> Self {
        let t34 = tid >> 2;
        if t34 >= 34 {
            return Self::EMPTY;
        }
        let mut bits = 1u64 << t34;
        if rule.is_aka_tile(tid) {
            let suit = (t34 / 9) as usize;
            if suit < 3 {
                bits |= 1u64 << (34 + suit);
            }
        }
        Self(bits)
    }

    #[inline]
    pub fn insert_tile34(&mut self, tile34: u8) {
        if tile34 < 34 {
            self.0 |= 1u64 << tile34;
        }
    }

    #[inline]
    pub fn remove_tile34(&mut self, tile34: u8) {
        if tile34 < 34 {
            self.0 &= !(1u64 << tile34);
        }
    }

    #[inline]
    pub const fn contains_tile34(self, tile34: u8) -> bool {
        tile34 < 34 && ((self.0 >> tile34) & 1) != 0
    }

    #[inline]
    pub const fn has_aka(self, suit: usize) -> bool {
        suit < 3 && ((self.0 >> (34 + suit)) & 1) != 0
    }

    #[inline]
    pub fn set_aka(&mut self, suit: usize, present: bool) {
        if suit < 3 {
            let bit = 1u64 << (34 + suit);
            if present {
                self.0 |= bit;
            } else {
                self.0 &= !bit;
            }
        }
    }

    #[inline]
    pub const fn is_aka_exhausted(self, suit: usize) -> bool {
        suit < 3 && ((self.0 >> (37 + suit)) & 1) != 0
    }

    #[inline]
    pub fn set_aka_exhausted(&mut self, suit: usize, exhausted: bool) {
        if suit < 3 {
            let bit = 1u64 << (37 + suit);
            if exhausted {
                self.0 |= bit;
            } else {
                self.0 &= !bit;
            }
        }
    }

    /// Single-instruction intersection test on the 34 base tile types.
    #[inline]
    pub const fn intersects34(self, other: Self) -> bool {
        (self.0 & other.0 & TILE34_MASK) != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn difference34(self, excluded: Self) -> Self {
        Self((self.0 & TILE34_MASK) & !(excluded.0 & TILE34_MASK))
    }

    #[inline]
    pub const fn count_types34(self) -> u32 {
        (self.0 & TILE34_MASK).count_ones()
    }
}

/// Complete per-seat legal/presence bitset bundle computed in O(1) bitwise ops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HandBitmasks {
    /// Concealed tile types (`bits 0..33`) + concealed red fives (`bits 34..36`).
    pub present: TileSet64,
    /// Tile types (`bits 0..33`) with concealed count `>= 2` (eligible for Pon).
    pub pon: TileSet64,
    /// Tile types (`bits 0..33`) with concealed count `>= 3` (eligible for Daiminkan when `n_melds < 4`).
    pub kan: TileSet64,
    /// Tile types (`bits 0..26`) eligible for Chi from kamicha (`0` in Sanma or riichi).
    pub chi: TileSet64,
}

/// Fast bitwise 9-bit per-suit Chi candidacy mask (`bits 0..26`), ignoring kuikae.
#[inline]
pub const fn raw_chi_mask34(present_mask34: u64) -> u64 {
    let mut out = 0u64;
    let mut s = 0usize;
    while s < 3 {
        let m = (present_mask34 >> (s * 9)) & 0x1FF;
        // Hold (r+1, r+2) -> can Chi r (r in 0..=6)
        let low = (m >> 1) & (m >> 2) & 0x07F;
        // Hold (r-1, r+1) -> can Chi r (r in 1..=7)
        let mid = ((m << 1) & (m >> 1)) & 0x0FE;
        // Hold (r-2, r-1) -> can Chi r (r in 2..=8)
        let high = ((m << 2) & (m << 1)) & 0x1FC;
        out |= (low | mid | high) << (s * 9);
        s += 1;
    }
    out
}

/// Compute `present`, `pon`, `kan`, and exact kuikae-aware `chi` bitsets for a concealed hand.
pub fn compute_hand_bitmasks(
    counts: &[u8; 34],
    aka_present: [bool; 3],
    n_melds: usize,
    is_riichi: bool,
    kuikae_forbidden: bool,
    is_sanma: bool,
) -> HandBitmasks {
    let mut present = 0u64;
    let mut pon = 0u64;
    let mut kan = 0u64;
    let mut total_tiles = 0u8;

    for (t, &c) in counts.iter().enumerate() {
        if c > 0 {
            present |= 1u64 << t;
            total_tiles = total_tiles.saturating_add(c);
            if c >= 2 {
                pon |= 1u64 << t;
            }
            if c >= 3 {
                kan |= 1u64 << t;
            }
        }
    }
    for (s, &has) in aka_present.iter().enumerate() {
        if has {
            present |= 1u64 << (34 + s);
        }
    }

    if is_riichi || n_melds >= 4 {
        return HandBitmasks {
            present: TileSet64(present),
            pon: TileSet64::EMPTY,
            kan: TileSet64::EMPTY,
            chi: TileSet64::EMPTY,
        };
    }

    // Filter Pon if kuikae_forbidden would leave zero legal discards (only possible if all remaining tiles == t).
    if kuikae_forbidden && pon != 0 {
        let mut p_iter = pon;
        while p_iter != 0 {
            let t = p_iter.trailing_zeros() as usize;
            p_iter &= p_iter - 1;
            let rem_after_pon = total_tiles.saturating_sub(2);
            let same_rem = counts[t].saturating_sub(2);
            if rem_after_pon <= same_rem {
                pon &= !(1u64 << t);
            }
        }
    }

    let mut chi = if is_sanma { 0 } else { raw_chi_mask34(present) };
    if kuikae_forbidden && chi != 0 {
        let mut c_iter = chi;
        while c_iter != 0 {
            let t = c_iter.trailing_zeros() as usize;
            c_iter &= c_iter - 1;
            let suit_base = (t / 9) * 9;
            let r = t - suit_base;
            let rem_after_chi = total_tiles.saturating_sub(2);
            let mut any_valid_pattern = false;

            // Pattern A: called r with held (r+1, r+2); forbidden discards are r and r+3 (if r+3 < 9)
            if r <= 6 && counts[suit_base + r + 1] > 0 && counts[suit_base + r + 2] > 0 {
                let mut forbidden = counts[t];
                if r + 3 < 9 {
                    forbidden = forbidden.saturating_add(counts[suit_base + r + 3]);
                }
                if rem_after_chi > forbidden {
                    any_valid_pattern = true;
                }
            }
            // Pattern B: called r with held (r-1, r+1); only r itself is forbidden (kanchan has no opposite suji)
            if !any_valid_pattern
                && (1..=7).contains(&r)
                && counts[suit_base + r - 1] > 0
                && counts[suit_base + r + 1] > 0
                && rem_after_chi > counts[t]
            {
                any_valid_pattern = true;
            }
            // Pattern C: called r with held (r-2, r-1); forbidden discards are r and r-3 (if r >= 3)
            if !any_valid_pattern
                && r >= 2
                && counts[suit_base + r - 2] > 0
                && counts[suit_base + r - 1] > 0
            {
                let mut forbidden = counts[t];
                if r >= 3 {
                    forbidden = forbidden.saturating_add(counts[suit_base + r - 3]);
                }
                if rem_after_chi > forbidden {
                    any_valid_pattern = true;
                }
            }
            if !any_valid_pattern {
                chi &= !(1u64 << t);
            }
        }
    }

    HandBitmasks {
        present: TileSet64(present),
        pon: TileSet64(pon),
        kan: TileSet64(kan),
        chi: TileSet64(chi),
    }
}

/// Wait-shape tag stored in `DecompPack32` bits `29..31`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WaitShapeKind {
    Ryanmen = 0,
    Kanchan = 1,
    Penchan = 2,
    Shanpon = 3,
    Tanki = 4,
    Chiitoitsu = 5,
    Kokushi = 6,
    NoneInSuit = 7,
}

impl WaitShapeKind {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v & 7 {
            0 => Self::Ryanmen,
            1 => Self::Kanchan,
            2 => Self::Penchan,
            3 => Self::Shanpon,
            4 => Self::Tanki,
            5 => Self::Chiitoitsu,
            6 => Self::Kokushi,
            _ => Self::NoneInSuit,
        }
    }
}

/// MahJax Yaku-Cache style 32-bit decomposition bitfield (`4 B`) for a single suit or honor group:
/// - `bits 0..3` (`4b`): `head` (`0..8` pair rank, `0xF` if none)
/// - `bits 4..10` (`7b`): `chow_mask` (`bit r = 1` if sequence `r, r+1, r+2` present)
/// - `bits 11..19` (`9b`): `pung_mask` (`bit r = 1` if triplet/quad `r` present)
/// - `bits 20..22` (`3b`): `n_pung` (`0..4`)
/// - `bits 23..24` (`2b`): `peikou` (`0`=none, `1`=iipeikou, `2`=ryanpeikou)
/// - `bit 25` (`1b`): `all_outside`
/// - `bit 26` (`1b`): `all_simples`
/// - `bits 27..28` (`2b`): `chuuren` (`0`=none, `1`=chuuren, `2`=junsei 9-wait)
/// - `bits 29..31` (`3b`): `wait_shape` (`WaitShapeKind`)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct DecompPack32(pub u32);

impl DecompPack32 {
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "each parameter maps to a field of the public 32-bit decomposition format"
    )]
    pub const fn pack(
        head: u8,
        chow_mask: u8,
        pung_mask: u16,
        n_pung: u8,
        peikou: u8,
        all_outside: bool,
        all_simples: bool,
        chuuren: u8,
        wait_shape: WaitShapeKind,
    ) -> Self {
        let h = (head & 0xF) as u32;
        let cm = ((chow_mask & 0x7F) as u32) << 4;
        let pm = ((pung_mask & 0x1FF) as u32) << 11;
        let np = ((n_pung & 0x7) as u32) << 20;
        let pk = ((peikou & 0x3) as u32) << 23;
        let out = (all_outside as u32) << 25;
        let sim = (all_simples as u32) << 26;
        let ch = ((chuuren & 0x3) as u32) << 27;
        let ws = ((wait_shape as u32) & 0x7) << 29;
        Self(h | cm | pm | np | pk | out | sim | ch | ws)
    }

    #[inline]
    pub const fn head(self) -> Option<u8> {
        let h = (self.0 & 0xF) as u8;
        if h < 9 { Some(h) } else { None }
    }

    #[inline]
    pub const fn chow_mask(self) -> u8 {
        ((self.0 >> 4) & 0x7F) as u8
    }

    #[inline]
    pub const fn pung_mask(self) -> u16 {
        ((self.0 >> 11) & 0x1FF) as u16
    }

    #[inline]
    pub const fn n_pung(self) -> u8 {
        ((self.0 >> 20) & 0x7) as u8
    }

    #[inline]
    pub const fn peikou(self) -> u8 {
        ((self.0 >> 23) & 0x3) as u8
    }

    #[inline]
    pub const fn all_outside(self) -> bool {
        ((self.0 >> 25) & 1) != 0
    }

    #[inline]
    pub const fn all_simples(self) -> bool {
        ((self.0 >> 26) & 1) != 0
    }

    #[inline]
    pub const fn chuuren(self) -> u8 {
        ((self.0 >> 27) & 0x3) as u8
    }

    #[inline]
    pub const fn wait_shape(self) -> WaitShapeKind {
        WaitShapeKind::from_u8(((self.0 >> 29) & 0x7) as u8)
    }
}

fn infer_suit_wait_shape(pat: SuitPattern, win_rank: u8) -> WaitShapeKind {
    // Prefer widest interpretation (Ryanmen > Shanpon > Tanki > Kanchan > Penchan) when ambiguous
    let r = win_rank as usize;
    // Check sequence waits containing `r`
    let mut has_ryanmen = false;
    let mut has_kanchan = false;
    let mut has_penchan = false;
    for start in 0..7 {
        if pat.chow_count(start) > 0 && r >= start && r <= start + 2 {
            let pos = r - start;
            if pos == 1 {
                has_kanchan = true;
            } else if (start == 0 && pos == 2) || (start == 6 && pos == 0) {
                has_penchan = true;
            } else {
                has_ryanmen = true;
            }
        }
    }
    if has_ryanmen {
        return WaitShapeKind::Ryanmen;
    }
    if (pat.pung_mask & (1u16 << r)) != 0 {
        return WaitShapeKind::Shanpon;
    }
    if pat.head == win_rank {
        return WaitShapeKind::Tanki;
    }
    if has_kanchan {
        return WaitShapeKind::Kanchan;
    }
    if has_penchan {
        return WaitShapeKind::Penchan;
    }
    WaitShapeKind::Tanki
}

/// Pack the 14-tile winning hand (`closed_counts` INCLUDES `win_tile34`) + `melds` into `[DecompPack32; 4]`
/// using `MahjaxLuts` with zero heap allocation.
pub fn pack_winning_decomp(
    closed_counts: &[u8; 34],
    melds: &[MeldPack32],
    win_tile34: u8,
) -> [DecompPack32; 4] {
    let lut = luts();
    let active_melds = melds.iter().filter(|m| m.is_standard_meld()).count();

    // Check Kokushi / Chiitoitsu first when `active_melds == 0`
    if active_melds == 0 {
        let yaochu: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
        if yaochu.iter().all(|&i| closed_counts[i] >= 1)
            && yaochu.iter().map(|&i| closed_counts[i]).sum::<u8>() == 14
        {
            let ws = WaitShapeKind::Kokushi;
            return [
                DecompPack32::pack(0xF, 0, 0, 0, 0, true, false, 0, ws),
                DecompPack32::pack(0xF, 0, 0, 0, 0, true, false, 0, ws),
                DecompPack32::pack(0xF, 0, 0, 0, 0, true, false, 0, ws),
                DecompPack32::pack(0xF, 0, 0, 0, 0, true, false, 0, ws),
            ];
        }
    }

    // Standard decomposition across 3 suits + honors (including open melds folded into chow/pung masks)
    let mut open_chow = [0u8; 3];
    let mut open_pung = [0u16; 4];
    let mut open_npung = [0u8; 4];
    for m in melds {
        if !m.is_standard_meld() {
            continue;
        }
        let b = m.base_tile34() as usize;
        let g = b / 9;
        let r = b % 9;
        if m.kind() == MeldKindCompact::Chi {
            if g < 3 && r < 7 {
                open_chow[g] |= 1u8 << r;
            }
        } else if g < 4 {
            open_pung[g] |= 1u16 << r;
            open_npung[g] += 1;
        }
    }

    let win_group = (win_tile34 / 9) as usize;
    let win_rank = win_tile34 % 9;

    let mut h_head = 0xFu8;
    let mut h_pung = open_pung[3];
    let mut h_npung = open_npung[3];
    let mut honors_ok = true;
    for r in 0..7 {
        match closed_counts[27 + r] {
            0 => {}
            2 => {
                if h_head != 0xF {
                    honors_ok = false;
                }
                h_head = r as u8;
            }
            3 => {
                h_pung |= 1u16 << r;
                h_npung += 1;
            }
            _ => honors_ok = false,
        }
    }

    if honors_ok {
        let honor_heads = u8::from(h_head != 0xF);
        let suit_slices: [&[u8]; 3] = [
            &closed_counts[0..9],
            &closed_counts[9..18],
            &closed_counts[18..27],
        ];
        let mut suit_pats: [Option<&[SuitPattern]>; 3] = [None; 3];
        let mut suits_have_candidates = true;
        for s in 0..3 {
            let slice = suit_slices[s];
            if slice.iter().any(|&x| x > 4) {
                suits_have_candidates = false;
                break;
            }
            if slice.iter().all(|&x| x == 0) {
                suit_pats[s] = None;
            } else {
                let pats = lut.patterns_of(encode_suit9(slice));
                if pats.is_empty() {
                    suits_have_candidates = false;
                    break;
                }
                suit_pats[s] = Some(pats);
            }
        }

        let mut chosen: Option<[Option<SuitPattern>; 3]> = None;
        if suits_have_candidates {
            let n0 = suit_pats[0].map_or(1, |p| p.len());
            let n1 = suit_pats[1].map_or(1, |p| p.len());
            let n2 = suit_pats[2].map_or(1, |p| p.len());
            'search: for i0 in 0..n0 {
                let p0 = suit_pats[0].map(|pats| pats[i0]);
                let hd0 = u8::from(p0.is_some_and(|p| p.head < 9));
                for i1 in 0..n1 {
                    let p1 = suit_pats[1].map(|pats| pats[i1]);
                    let hd1 = u8::from(p1.is_some_and(|p| p.head < 9));
                    for i2 in 0..n2 {
                        let p2 = suit_pats[2].map(|pats| pats[i2]);
                        let hd2 = u8::from(p2.is_some_and(|p| p.head < 9));
                        if hd0 + hd1 + hd2 + honor_heads == 1 {
                            chosen = Some([p0, p1, p2]);
                            break 'search;
                        }
                    }
                }
            }
        }

        if let Some(chosen_pats) = chosen {
            let mut out = [DecompPack32::default(); 4];
            for s in 0..3 {
                let slice = suit_slices[s];
                if let Some(pat) = chosen_pats[s] {
                    let cm = (pat.chow_mask7() as u8) | open_chow[s];
                    let pm = pat.pung_mask | open_pung[s];
                    let np = pat.n_pung + open_npung[s];
                    let head = if pat.head < 9 { pat.head } else { 0xF };

                    // Check Chuuren when menzen and all 14 tiles are in suit `s`
                    let mut chuuren = 0u8;
                    if active_melds == 0
                        && slice.iter().sum::<u8>() == 14
                        && slice[0] >= 3
                        && slice[8] >= 3
                        && (1..8).all(|r| slice[r] >= 1)
                    {
                        let mut pre = [0u8; 9];
                        pre.copy_from_slice(slice);
                        if win_group == s && pre[win_rank as usize] > 0 {
                            pre[win_rank as usize] -= 1;
                        }
                        let is_junsei = pre == [3, 1, 1, 1, 1, 1, 1, 1, 3];
                        chuuren = if is_junsei { 2 } else { 1 };
                    }

                    let all_simples = slice[0] == 0
                        && slice[8] == 0
                        && (cm & ((1 << 0) | (1 << 6))) == 0
                        && (pm & ((1 << 0) | (1 << 8))) == 0;
                    let open_outside = (open_chow[s] & !((1 << 0) | (1 << 6))) == 0
                        && (open_pung[s] & !((1 << 0) | (1 << 8))) == 0;
                    let all_outside = pat.all_outside() && open_outside;
                    let ws = if win_group == s {
                        infer_suit_wait_shape(pat, win_rank)
                    } else {
                        WaitShapeKind::NoneInSuit
                    };
                    out[s] = DecompPack32::pack(
                        head,
                        cm,
                        pm,
                        np,
                        pat.peikou_pairs,
                        all_outside,
                        all_simples,
                        chuuren,
                        ws,
                    );
                } else {
                    let cm = open_chow[s];
                    let pm = open_pung[s];
                    let np = open_npung[s];
                    let all_simples =
                        (cm & ((1 << 0) | (1 << 6))) == 0 && (pm & ((1 << 0) | (1 << 8))) == 0;
                    let all_outside =
                        (cm & !((1 << 0) | (1 << 6))) == 0 && (pm & !((1 << 0) | (1 << 8))) == 0;
                    out[s] = DecompPack32::pack(
                        0xF,
                        cm,
                        pm,
                        np,
                        0,
                        all_outside,
                        all_simples,
                        0,
                        WaitShapeKind::NoneInSuit,
                    );
                }
            }
            let ws = if win_group == 3 {
                if h_head == win_rank {
                    WaitShapeKind::Tanki
                } else {
                    WaitShapeKind::Shanpon
                }
            } else {
                WaitShapeKind::NoneInSuit
            };
            let any_honor = h_head != 0xF || h_pung != 0;
            out[3] = DecompPack32::pack(h_head, 0, h_pung, h_npung, 0, true, !any_honor, 0, ws);
            return out;
        }
    }

    // Fallback to Chiitoitsu (`7` distinct pairs)
    let ws = WaitShapeKind::Chiitoitsu;
    [
        DecompPack32::pack(0xF, 0, 0, 0, 0, false, false, 0, ws),
        DecompPack32::pack(0xF, 0, 0, 0, 0, false, false, 0, ws),
        DecompPack32::pack(0xF, 0, 0, 0, 0, false, false, 0, ws),
        DecompPack32::pack(0xF, 0, 0, 0, 0, false, false, 0, ws),
    ]
}

/// Compact meld kind (`3 bits` in `MeldPack32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum MeldKindCompact {
    Empty = 0,
    Chi = 1,
    Pon = 2,
    Daiminkan = 3,
    Ankan = 4,
    Kakan = 5,
    Kita = 6,
}

impl MeldKindCompact {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v & 7 {
            1 => Self::Chi,
            2 => Self::Pon,
            3 => Self::Daiminkan,
            4 => Self::Ankan,
            5 => Self::Kakan,
            6 => Self::Kita,
            _ => Self::Empty,
        }
    }
}

/// Lossless 32-bit physical meld bitfield (`4 B`):
/// - `bits 0..2` (`3b`): `kind` (`MeldKindCompact`)
/// - `bits 3..4` (`2b`): `from_rel` (`0`=self, `1`=shimocha, `2`=toimen, `3`=kamicha)
/// - `bits 5..10` (`6b`): `base_tile34` (`0..33`)
/// - `bits 11..12` (`2b`): `called_pos` (`0..3`)
/// - `bits 13..16` (`4b`): `aka_flags` (red-five indicator per meld slot)
/// - `bits 17..24` (`8b`): `copy_perm` (`4 × 2b` physical copy offsets `tid & 3`)
/// - `bits 25..31` (`7b`): `step_idx_lo` (low 7 bits of kyoku event index)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct MeldPack32(pub u32);

impl MeldPack32 {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn kind(self) -> MeldKindCompact {
        MeldKindCompact::from_u8((self.0 & 0x7) as u8)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        (self.0 & 0x7) == 0
    }

    #[inline]
    pub const fn is_standard_meld(self) -> bool {
        matches!(
            self.kind(),
            MeldKindCompact::Chi
                | MeldKindCompact::Pon
                | MeldKindCompact::Daiminkan
                | MeldKindCompact::Ankan
                | MeldKindCompact::Kakan
        )
    }

    #[inline]
    pub const fn is_open_call(self) -> bool {
        matches!(
            self.kind(),
            MeldKindCompact::Chi
                | MeldKindCompact::Pon
                | MeldKindCompact::Daiminkan
                | MeldKindCompact::Kakan
        )
    }

    #[inline]
    pub const fn from_rel(self) -> u8 {
        ((self.0 >> 3) & 0x3) as u8
    }

    #[inline]
    pub const fn base_tile34(self) -> u8 {
        ((self.0 >> 5) & 0x3F) as u8
    }

    #[inline]
    pub const fn called_pos(self) -> u8 {
        ((self.0 >> 11) & 0x3) as u8
    }

    #[inline]
    pub const fn aka_flags(self) -> u8 {
        ((self.0 >> 13) & 0xF) as u8
    }

    #[inline]
    pub const fn aka_count(self) -> u32 {
        ((self.0 >> 13) & 0xF).count_ones()
    }

    #[inline]
    pub const fn copy_perm(self) -> u8 {
        ((self.0 >> 17) & 0xFF) as u8
    }

    #[inline]
    pub const fn step_idx_lo(self) -> u8 {
        ((self.0 >> 25) & 0x7F) as u8
    }

    /// Encode the 18-bit payload (`from_rel | base_tile34 | called_pos | copy_perm`) shared with `EventWord32`.
    #[inline]
    pub const fn payload18(self) -> u32 {
        let fr = (self.from_rel() as u32) & 0x3;
        let bt = ((self.base_tile34() as u32) & 0x3F) << 2;
        let cp = ((self.called_pos() as u32) & 0x3) << 8;
        let perm = ((self.copy_perm() as u32) & 0xFF) << 10;
        fr | bt | cp | perm
    }

    /// Reconstruct `MeldPack32` from `kind`, `payload18` (`EventWord32` bits `14..31`), `rule`, and `step_idx`.
    pub fn from_payload18(
        kind: MeldKindCompact,
        payload18: u32,
        rule: &GameRule,
        step_idx: u16,
    ) -> Self {
        let from_rel = (payload18 & 0x3) as u8;
        let base_tile34 = ((payload18 >> 2) & 0x3F) as u8;
        let called_pos = ((payload18 >> 8) & 0x3) as u8;
        let copy_perm = ((payload18 >> 10) & 0xFF) as u8;
        let temp = Self::raw_pack(
            kind,
            from_rel,
            base_tile34,
            called_pos,
            0,
            copy_perm,
            step_idx,
        );
        let (tids, len, _) = temp.unpack_tids();
        let mut aka_flags = 0u8;
        for (i, &tid) in tids[..len].iter().enumerate() {
            if rule.is_aka_tile(tid) {
                aka_flags |= 1u8 << i;
            }
        }
        Self::raw_pack(
            kind,
            from_rel,
            base_tile34,
            called_pos,
            aka_flags,
            copy_perm,
            step_idx,
        )
    }

    #[inline]
    pub const fn raw_pack(
        kind: MeldKindCompact,
        from_rel: u8,
        base_tile34: u8,
        called_pos: u8,
        aka_flags: u8,
        copy_perm: u8,
        step_idx: u16,
    ) -> Self {
        let k = (kind as u32) & 0x7;
        let fr = ((from_rel & 0x3) as u32) << 3;
        let bt = ((base_tile34 & 0x3F) as u32) << 5;
        let cp = ((called_pos & 0x3) as u32) << 11;
        let af = ((aka_flags & 0xF) as u32) << 13;
        let perm = (copy_perm as u32) << 17;
        let st = ((step_idx & 0x7F) as u32) << 25;
        Self(k | fr | bt | cp | af | perm | st)
    }

    /// Pack a physical call / kan / kita into `MeldPack32` with 100% lossless physical `tid (0..135)` preservation.
    #[expect(
        clippy::too_many_arguments,
        reason = "public bitpack API; preserving existing signature"
    )]
    pub fn pack_physical(
        kind: MeldKindCompact,
        actor: u8,
        num_players: u8,
        source_seat: Option<u8>,
        called_or_added_tid: Option<u8>,
        consumed_tids: &[u8],
        rule: &GameRule,
        step_idx: u16,
    ) -> Result<Self, &'static str> {
        let from_rel = match source_seat {
            Some(src) if src != actor && num_players > 0 => {
                (src + num_players - actor) % num_players
            }
            _ => 0,
        };

        match kind {
            MeldKindCompact::Empty => Ok(Self::EMPTY),
            MeldKindCompact::Kita => {
                let tid = called_or_added_tid
                    .or_else(|| consumed_tids.first().copied())
                    .ok_or("Kita missing physical tile")?;
                let base_t = tid >> 2;
                let c0 = tid & 3;
                let aka = u8::from(rule.is_aka_tile(tid));
                Ok(Self::raw_pack(kind, 0, base_t, 0, aka, c0, step_idx))
            }
            MeldKindCompact::Chi => {
                let called = called_or_added_tid.ok_or("Chi missing called tile")?;
                if consumed_tids.len() != 2 {
                    return Err("Chi requires 2 consumed tiles");
                }
                let mut all = [called, consumed_tids[0], consumed_tids[1]];
                all.sort_unstable_by_key(|&id| id >> 2);
                let b0 = all[0] >> 2;
                let b1 = all[1] >> 2;
                let b2 = all[2] >> 2;
                if b0 >= 27 || b0 / 9 != b2 / 9 || b1 != b0 + 1 || b2 != b0 + 2 {
                    return Err("Chi tiles do not form a valid sequence");
                }
                let called_pos = ((called >> 2) - b0) & 3;
                let copy_perm = (all[0] & 3) | ((all[1] & 3) << 2) | ((all[2] & 3) << 4);
                let mut aka = 0u8;
                for (i, &t) in all.iter().enumerate() {
                    if rule.is_aka_tile(t) {
                        aka |= 1u8 << i;
                    }
                }
                Ok(Self::raw_pack(
                    kind, from_rel, b0, called_pos, aka, copy_perm, step_idx,
                ))
            }
            MeldKindCompact::Pon => {
                let called = called_or_added_tid.ok_or("Pon missing called tile")?;
                if consumed_tids.len() != 2 {
                    return Err("Pon requires 2 consumed tiles");
                }
                let b = called >> 2;
                let mut cons = [consumed_tids[0], consumed_tids[1]];
                cons.sort_unstable();
                if (cons[0] >> 2) != b || (cons[1] >> 2) != b {
                    return Err("Pon tiles do not match base type");
                }
                let all = [called, cons[0], cons[1]];
                let copy_perm = (all[0] & 3) | ((all[1] & 3) << 2) | ((all[2] & 3) << 4);
                let called_pos = match from_rel {
                    3 => 0, // kamicha -> left
                    2 => 1, // toimen -> middle
                    1 => 2, // shimocha -> right
                    _ => 0,
                };
                let mut aka = 0u8;
                for (i, &t) in all.iter().enumerate() {
                    if rule.is_aka_tile(t) {
                        aka |= 1u8 << i;
                    }
                }
                Ok(Self::raw_pack(
                    kind, from_rel, b, called_pos, aka, copy_perm, step_idx,
                ))
            }
            MeldKindCompact::Daiminkan => {
                let called = called_or_added_tid.ok_or("Daiminkan missing called tile")?;
                if consumed_tids.len() != 3 {
                    return Err("Daiminkan requires 3 consumed tiles");
                }
                let b = called >> 2;
                let mut cons = [consumed_tids[0], consumed_tids[1], consumed_tids[2]];
                cons.sort_unstable();
                if cons.iter().any(|&id| (id >> 2) != b) {
                    return Err("Daiminkan tiles do not match base type");
                }
                let all = [called, cons[0], cons[1], cons[2]];
                let copy_perm =
                    (all[0] & 3) | ((all[1] & 3) << 2) | ((all[2] & 3) << 4) | ((all[3] & 3) << 6);
                let called_pos = match from_rel {
                    3 => 0,
                    2 => 1,
                    1 => 3,
                    _ => 0,
                };
                let mut aka = 0u8;
                for (i, &t) in all.iter().enumerate() {
                    if rule.is_aka_tile(t) {
                        aka |= 1u8 << i;
                    }
                }
                Ok(Self::raw_pack(
                    kind, from_rel, b, called_pos, aka, copy_perm, step_idx,
                ))
            }
            MeldKindCompact::Ankan => {
                let mut all_vec: Vec<u8> = consumed_tids.to_vec();
                if let Some(t) = called_or_added_tid
                    && !all_vec.contains(&t)
                {
                    all_vec.push(t);
                }
                if all_vec.len() != 4 {
                    return Err("Ankan requires 4 tiles");
                }
                all_vec.sort_unstable();
                let b = all_vec[0] >> 2;
                if all_vec.iter().any(|&id| (id >> 2) != b) {
                    return Err("Ankan tiles do not match base type");
                }
                let copy_perm = (all_vec[0] & 3)
                    | ((all_vec[1] & 3) << 2)
                    | ((all_vec[2] & 3) << 4)
                    | ((all_vec[3] & 3) << 6);
                let mut aka = 0u8;
                for (i, &t) in all_vec.iter().enumerate() {
                    if rule.is_aka_tile(t) {
                        aka |= 1u8 << i;
                    }
                }
                Ok(Self::raw_pack(kind, 0, b, 0, aka, copy_perm, step_idx))
            }
            MeldKindCompact::Kakan => {
                let added = called_or_added_tid.ok_or("Kakan missing added tile")?;
                if consumed_tids.len() != 3 {
                    return Err("Kakan requires the 3 existing Pon tiles `[called, c1, c2]`");
                }
                let b = added >> 2;
                let all = [consumed_tids[0], consumed_tids[1], consumed_tids[2], added];
                if all.iter().any(|&id| (id >> 2) != b) {
                    return Err("Kakan tiles do not match base type");
                }
                let copy_perm =
                    (all[0] & 3) | ((all[1] & 3) << 2) | ((all[2] & 3) << 4) | ((all[3] & 3) << 6);
                let called_pos = match from_rel {
                    3 => 0,
                    2 => 1,
                    1 => 2,
                    _ => 0,
                };
                let mut aka = 0u8;
                for (i, &t) in all.iter().enumerate() {
                    if rule.is_aka_tile(t) {
                        aka |= 1u8 << i;
                    }
                }
                Ok(Self::raw_pack(
                    kind, from_rel, b, called_pos, aka, copy_perm, step_idx,
                ))
            }
        }
    }

    /// Upgrade an existing `Pon` `MeldPack32` into `Kakan` when adding `added_tid`.
    pub fn upgrade_pon_to_kakan(
        self,
        added_tid: u8,
        rule: &GameRule,
        step_idx: u16,
    ) -> Result<Self, &'static str> {
        if self.kind() != MeldKindCompact::Pon {
            return Err("only Pon can be upgraded to Kakan");
        }
        let b = self.base_tile34();
        if (added_tid >> 2) != b {
            return Err("Kakan tile does not match Pon base tile");
        }
        let perm = (self.copy_perm() & 0x3F) | ((added_tid & 3) << 6);
        let mut aka = self.aka_flags() & 0x7;
        if rule.is_aka_tile(added_tid) {
            aka |= 1u8 << 3;
        }
        Ok(Self::raw_pack(
            MeldKindCompact::Kakan,
            self.from_rel(),
            b,
            self.called_pos(),
            aka,
            perm,
            step_idx,
        ))
    }

    /// Unpack exact physical `tid (0..135)` array, tile count (`0/1/3/4`), and primary called/added `tid`.
    pub const fn unpack_tids(self) -> ([u8; 4], usize, Option<u8>) {
        let b = self.base_tile34();
        if b >= 34 {
            return ([0xFF; 4], 0, None);
        }
        let perm = self.copy_perm();
        let c0 = perm & 3;
        let c1 = (perm >> 2) & 3;
        let c2 = (perm >> 4) & 3;
        let c3 = (perm >> 6) & 3;
        match self.kind() {
            MeldKindCompact::Empty => ([0xFF; 4], 0, None),
            MeldKindCompact::Kita => {
                let t0 = b * 4 + c0;
                ([t0, 0xFF, 0xFF, 0xFF], 1, Some(t0))
            }
            MeldKindCompact::Chi => {
                if b >= 27 || (b % 9) > 6 {
                    return ([0xFF; 4], 0, None);
                }
                let t0 = b * 4 + c0;
                let t1 = (b + 1) * 4 + c1;
                let t2 = (b + 2) * 4 + c2;
                let arr = [t0, t1, t2, 0xFF];
                let cp = (self.called_pos() & 3) as usize;
                let called = if cp < 3 { Some(arr[cp]) } else { Some(t0) };
                (arr, 3, called)
            }
            MeldKindCompact::Pon => {
                let t0 = b * 4 + c0;
                let t1 = b * 4 + c1;
                let t2 = b * 4 + c2;
                ([t0, t1, t2, 0xFF], 3, Some(t0))
            }
            MeldKindCompact::Daiminkan => {
                let t0 = b * 4 + c0;
                let t1 = b * 4 + c1;
                let t2 = b * 4 + c2;
                let t3 = b * 4 + c3;
                ([t0, t1, t2, t3], 4, Some(t0))
            }
            MeldKindCompact::Ankan => {
                let t0 = b * 4 + c0;
                let t1 = b * 4 + c1;
                let t2 = b * 4 + c2;
                let t3 = b * 4 + c3;
                ([t0, t1, t2, t3], 4, None)
            }
            MeldKindCompact::Kakan => {
                let t0 = b * 4 + c0;
                let t1 = b * 4 + c1;
                let t2 = b * 4 + c2;
                let t3 = b * 4 + c3;
                ([t0, t1, t2, t3], 4, Some(t3))
            }
        }
    }

    /// Convert into `riichienv_core::types::Meld` for direct referee/scoring interoperability.
    pub fn to_core_meld(self, owner_seat: u8, num_players: u8) -> Option<Meld> {
        let (tids, len, called_or_added) = self.unpack_tids();
        let mt = match self.kind() {
            MeldKindCompact::Chi => MeldType::Chi,
            MeldKindCompact::Pon => MeldType::Pon,
            MeldKindCompact::Daiminkan => MeldType::Daiminkan,
            MeldKindCompact::Ankan => MeldType::Ankan,
            MeldKindCompact::Kakan => MeldType::Kakan,
            _ => return None,
        };
        let from_who = if self.from_rel() == 0 || num_players == 0 {
            -1
        } else {
            ((owner_seat + self.from_rel()) % num_players) as i8
        };
        let mut tiles: Vec<u8> = tids[..len].to_vec();
        tiles.sort_unstable();
        let called_tile = match self.kind() {
            MeldKindCompact::Kakan => Some(tids[0]),
            _ => called_or_added,
        };
        Some(Meld {
            meld_type: mt,
            tiles,
            opened: self.kind() != MeldKindCompact::Ankan,
            from_who,
            called_tile,
        })
    }
}

/// `u64` bitmask packing all `riichienv_core::yaku` IDs (`1..=50`) plus `Nagashi Mangan` (`bit 51`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct YakuMask64(pub u64);

impl YakuMask64 {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub fn from_yaku_ids(ids: &[u32]) -> Self {
        let mut mask = 0u64;
        for &id in ids {
            if id < 64 {
                mask |= 1u64 << id;
            }
        }
        Self(mask)
    }

    #[inline]
    pub const fn contains_id(self, id: u32) -> bool {
        id < 64 && ((self.0 >> id) & 1) != 0
    }

    #[inline]
    pub fn insert_id(&mut self, id: u32) {
        if id < 64 {
            self.0 |= 1u64 << id;
        }
    }

    #[inline]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    pub fn to_yaku_ids(self) -> Vec<u32> {
        let mut ids = Vec::with_capacity(self.0.count_ones() as usize);
        let mut rem = self.0;
        while rem != 0 {
            let id = rem.trailing_zeros();
            ids.push(id);
            rem &= rem - 1;
        }
        ids
    }
}

/// Pack all 31 fields of `GameRule` into a deterministic 40-byte little-endian binary block.
pub fn pack_game_rule(rule: &GameRule) -> [u8; 40] {
    let mut out = [0u8; 40];
    let mut flags = 0u32;
    let bools = [
        rule.allows_ron_on_ankan_for_kokushi_musou, // 0
        rule.is_kokushi_musou_13machi_double,       // 1
        rule.is_suuankou_tanki_double,              // 2
        rule.is_junsei_chuurenpoutou_double,        // 3
        rule.is_daisuushii_double,                  // 4
        rule.yakuman_pao_is_liability_only,         // 5
        rule.sanchaho_is_draw,                      // 6
        rule.kuikae_forbidden,                      // 7
        rule.dealer_first_discard_is_tedashi,       // 8
        rule.kuitan_allowed,                        // 9
        rule.kiriage_mangan,                        // 10
        rule.kazoe_yakuman,                         // 11
        rule.ura_dora_enabled,                      // 12
        rule.kan_dora_enabled,                      // 13
        rule.double_ron_allowed,                    // 14
        rule.tobi_ends_game,                        // 15
        rule.agari_yame,                            // 16
        rule.sudden_death,                          // 17
        rule.kyuushu_kyuuhai,                       // 18
        rule.sufuurenta,                            // 19
        rule.suukansansen,                          // 20
        rule.suucha_riichi,                         // 21
        rule.nagashi_mangan,                        // 22
        rule.split_tie_uma,                         // 23
        rule.allow_riichi_without_next_draw,        // 24
        !rule.double_wind_4fu,                      // 25 (inverted: 0 = legacy 4 fu, 1 = 2 fu)
        !rule.allows_ron_on_kita,                   // 26 (inverted: 0 = true, 1 = false)
        rule.kita_ron_kokushi_only,                 // 27 (0 = any yaku, 1 = kokushi only)
        !rule.kita_breaks_ippatsu_immediately, // 28 (inverted: 0 = Tenhou immediate break, 1 = Majsoul)
    ];
    for (bit, &b) in bools.iter().enumerate() {
        if b {
            flags |= 1u32 << bit;
        }
    }
    out[0..4].copy_from_slice(&flags.to_le_bytes());
    out[4] = rule.aka_man;
    out[5] = rule.aka_pin;
    out[6] = rule.aka_sou;
    out[7] = 0; // reserved
    out[8..12].copy_from_slice(&rule.starting_score.to_le_bytes());
    out[12..16].copy_from_slice(&rule.min_win_score.to_le_bytes());
    out[16..20].copy_from_slice(&rule.tenpai_pool.to_le_bytes());
    out[20..24].copy_from_slice(&rule.honba_unit.to_le_bytes());
    for (i, &u) in rule.uma.iter().enumerate() {
        let off = 24 + i * 4;
        out[off..off + 4].copy_from_slice(&u.to_le_bytes());
    }
    out
}

/// Unpack a 40-byte binary block back into `GameRule`.
pub fn unpack_game_rule(bytes: &[u8; 40]) -> Result<GameRule, &'static str> {
    let flags = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if (flags >> 29) != 0 {
        return Err("unsupported future GameRule flag bits");
    }
    let aka_man = bytes[4];
    let aka_pin = bytes[5];
    let aka_sou = bytes[6];
    if aka_man > 4 || aka_pin > 4 || aka_sou > 4 {
        return Err("invalid GameRule aka count (> 4)");
    }
    let bit = |i: u32| ((flags >> i) & 1) != 0;
    let i32_at =
        |o: usize| i32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    let u32_at =
        |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);

    Ok(GameRule {
        allows_ron_on_ankan_for_kokushi_musou: bit(0),
        is_kokushi_musou_13machi_double: bit(1),
        is_suuankou_tanki_double: bit(2),
        is_junsei_chuurenpoutou_double: bit(3),
        is_daisuushii_double: bit(4),
        yakuman_pao_is_liability_only: bit(5),
        sanchaho_is_draw: bit(6),
        kuikae_forbidden: bit(7),
        dealer_first_discard_is_tedashi: bit(8),
        kuitan_allowed: bit(9),
        kiriage_mangan: bit(10),
        kazoe_yakuman: bit(11),
        ura_dora_enabled: bit(12),
        kan_dora_enabled: bit(13),
        double_ron_allowed: bit(14),
        tobi_ends_game: bit(15),
        agari_yame: bit(16),
        sudden_death: bit(17),
        kyuushu_kyuuhai: bit(18),
        sufuurenta: bit(19),
        suukansansen: bit(20),
        suucha_riichi: bit(21),
        nagashi_mangan: bit(22),
        split_tie_uma: bit(23),
        allow_riichi_without_next_draw: bit(24),
        double_wind_4fu: !bit(25),
        allows_ron_on_kita: !bit(26),
        kita_ron_kokushi_only: bit(27),
        kita_breaks_ippatsu_immediately: !bit(28),
        aka_man,
        aka_pin,
        aka_sou,
        starting_score: i32_at(8),
        min_win_score: i32_at(12),
        tenpai_pool: i32_at(16),
        honba_unit: u32_at(20),
        uma: [i32_at(24), i32_at(28), i32_at(32), i32_at(36)],
    })
}

/// 4-bit opcode of `EventWord32` (`bits 0..3`), shared between `.bkr` replays and live Arena protocols.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum EventOpcode {
    Tsumo = 0,
    RinshanTsumo = 1,
    Dahai = 2,
    Chi = 3,
    Pon = 4,
    Daiminkan = 5,
    Ankan = 6,
    Kakan = 7,
    Kita = 8,
    Dora = 9,
    RiichiAccepted = 10,
    Hora = 11,
    Ryukyoku = 12,
    CallPassMeta = 13,
    TimeExt = 14,
    KyokuStart = 15,
}

impl EventOpcode {
    pub const RESERVED: Self = Self::KyokuStart;

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v & 0xF {
            0 => Self::Tsumo,
            1 => Self::RinshanTsumo,
            2 => Self::Dahai,
            3 => Self::Chi,
            4 => Self::Pon,
            5 => Self::Daiminkan,
            6 => Self::Ankan,
            7 => Self::Kakan,
            8 => Self::Kita,
            9 => Self::Dora,
            10 => Self::RiichiAccepted,
            11 => Self::Hora,
            12 => Self::Ryukyoku,
            13 => Self::CallPassMeta,
            14 => Self::TimeExt,
            _ => Self::KyokuStart,
        }
    }
}

/// Exhaustive or abortive draw classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum DrawReason {
    Exhaustive = 0,
    NagashiMangan = 1,
    KyuushuKyuuhai = 2,
    Sufuurenta = 3,
    Suukansansen = 4,
    SuuchaRiichi = 5,
    Sanchaho = 6,
}

impl DrawReason {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::NagashiMangan,
            2 => Self::KyuushuKyuuhai,
            3 => Self::Sufuurenta,
            4 => Self::Suukansansen,
            5 => Self::SuuchaRiichi,
            6 => Self::Sanchaho,
            _ => Self::Exhaustive,
        }
    }

    pub fn from_mjai_reason(reason: Option<&str>) -> Self {
        match reason.unwrap_or("") {
            "nm" | "nagashi_mangan" | "nagashimangan" => Self::NagashiMangan,
            "yao9" | "kyuushu_kyuuhai" | "kyushukyuhai" | "kyushu_kyuhai" => Self::KyuushuKyuuhai,
            "kaze4" | "sufuurenta" | "sufurenta" => Self::Sufuurenta,
            "kan4" | "suukansansen" | "sukansansen" => Self::Suukansansen,
            "reach4" | "suucha_riichi" | "suchariichi" => Self::SuuchaRiichi,
            "ron3" | "sanchaho" => Self::Sanchaho,
            _ => Self::Exhaustive,
        }
    }

    pub const fn to_mjai_reason(self) -> Option<&'static str> {
        match self {
            Self::Exhaustive => None,
            Self::NagashiMangan => Some("nm"),
            Self::KyuushuKyuuhai => Some("yao9"),
            Self::Sufuurenta => Some("kaze4"),
            Self::Suukansansen => Some("kan4"),
            Self::SuuchaRiichi => Some("reach4"),
            Self::Sanchaho => Some("ron3"),
        }
    }
}

/// Fixed 32-bit (`4 B`) aligned event instruction word (`opcode (4b) | actor (2b) | tid (8b) | payload18 (18b)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct EventWord32(pub u32);

impl EventWord32 {
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn pack(op: EventOpcode, actor: u8, tid: u8, payload18: u32) -> Self {
        let o = (op as u32) & 0xF;
        let a = ((actor & 0x3) as u32) << 4;
        let t = (tid as u32) << 6;
        let p = (payload18 & 0x3_FFFF) << 14;
        Self(o | a | t | p)
    }

    #[inline]
    pub const fn opcode(self) -> EventOpcode {
        EventOpcode::from_u8((self.0 & 0xF) as u8)
    }

    #[inline]
    pub const fn actor(self) -> u8 {
        ((self.0 >> 4) & 0x3) as u8
    }

    #[inline]
    pub const fn tid(self) -> u8 {
        ((self.0 >> 6) & 0xFF) as u8
    }

    #[inline]
    pub const fn payload18(self) -> u32 {
        (self.0 >> 14) & 0x3_FFFF
    }

    /// Mask private opponent information for `viewer_seat` (`0..3`, or `0xFF` for public spectator!).
    ///
    /// - Opponent `Tsumo` / `RinshanTsumo`: hides drawn `tid` (`0xFF`).
    /// - Opponent `Dahai`: strips concealed `hand_slot`, `input_source`, and `dt_10ms`,
    ///   retaining only public `(actor, tid, tsumogiri, declares_riichi)`.
    /// - Opponent `Kita` / `TimeExt`: zeroes opponent think timing metadata.
    /// - `CallPassMeta`: keeps only `viewer_seat`'s own pass bits so other seats' call/ron options never leak.
    #[inline]
    pub const fn mask_for_seat(self, viewer_seat: u8) -> Self {
        match self.opcode() {
            EventOpcode::Tsumo | EventOpcode::RinshanTsumo if self.actor() != viewer_seat => {
                Self::pack(self.opcode(), self.actor(), 0xFF, 0)
            }
            EventOpcode::Dahai if self.actor() != viewer_seat => Self::dahai(
                self.actor(),
                self.tid(),
                self.dahai_tsumogiri(),
                self.dahai_riichi(),
                0,
                0,
                0,
            ),
            EventOpcode::Kita if self.actor() != viewer_seat => {
                Self::kita(self.actor(), self.tid(), (self.payload18() & 1) != 0, 0)
            }
            EventOpcode::CallPassMeta => {
                let bit = if viewer_seat < 4 {
                    1u8 << viewer_seat
                } else {
                    0
                };
                let own_ron = self.pass_ron_mask() & bit;
                let own_meld = self.pass_meld_mask() & bit;
                let dt = if own_ron != 0 || own_meld != 0 {
                    ((self.payload18() >> 8) & 0x3FF) as u16
                } else {
                    0
                };
                Self::call_pass_meta(self.actor(), self.tid(), own_ron, own_meld, dt)
            }
            EventOpcode::TimeExt if self.actor() != viewer_seat => Self::time_ext(self.actor(), 0),
            _ => self,
        }
    }

    #[inline]
    pub const fn kyoku_start(
        dealer: u8,
        init_dora_tid: u8,
        round_wind: u8,
        hand_number: u8,
        honba: u16,
        riichi_sticks: u16,
    ) -> Self {
        let hb = if honba > 127 { 127 } else { honba as u32 };
        let rs = if riichi_sticks > 127 {
            127
        } else {
            riichi_sticks as u32
        };
        let p = ((round_wind as u32) & 0x3)
            | (((hand_number as u32) & 0x3) << 2)
            | (hb << 4)
            | (rs << 11);
        Self::pack(EventOpcode::KyokuStart, dealer, init_dora_tid, p)
    }

    #[inline]
    pub const fn tsumo(actor: u8, tid: u8, rinshan: bool) -> Self {
        Self::pack(
            if rinshan {
                EventOpcode::RinshanTsumo
            } else {
                EventOpcode::Tsumo
            },
            actor,
            tid,
            0,
        )
    }

    #[inline]
    pub const fn dahai(
        actor: u8,
        tid: u8,
        tsumogiri: bool,
        declares_riichi: bool,
        hand_slot: u8,
        input_source: u8,
        dt_10ms: u16,
    ) -> Self {
        let clamped_dt = if dt_10ms > 1023 { 1023 } else { dt_10ms };
        let p = (tsumogiri as u32)
            | ((declares_riichi as u32) << 1)
            | (((hand_slot & 0xF) as u32) << 2)
            | (((input_source & 0x3) as u32) << 6)
            | ((clamped_dt as u32) << 8);
        Self::pack(EventOpcode::Dahai, actor, tid, p)
    }

    #[inline]
    pub const fn dahai_tsumogiri(self) -> bool {
        (self.payload18() & 1) != 0
    }

    #[inline]
    pub const fn dahai_riichi(self) -> bool {
        ((self.payload18() >> 1) & 1) != 0
    }

    #[inline]
    pub const fn dahai_hand_slot(self) -> u8 {
        ((self.payload18() >> 2) & 0xF) as u8
    }

    #[inline]
    pub const fn dahai_input_source(self) -> u8 {
        ((self.payload18() >> 6) & 0x3) as u8
    }

    #[inline]
    pub const fn dahai_dt_10ms(self) -> u16 {
        ((self.payload18() >> 8) & 0x3FF) as u16
    }

    #[inline]
    pub const fn meld(actor: u8, primary_tid: u8, meld_pack: MeldPack32) -> Self {
        let op = match meld_pack.kind() {
            MeldKindCompact::Chi => EventOpcode::Chi,
            MeldKindCompact::Pon => EventOpcode::Pon,
            MeldKindCompact::Daiminkan => EventOpcode::Daiminkan,
            MeldKindCompact::Ankan => EventOpcode::Ankan,
            MeldKindCompact::Kakan => EventOpcode::Kakan,
            MeldKindCompact::Kita => EventOpcode::Kita,
            MeldKindCompact::Empty => EventOpcode::KyokuStart,
        };
        Self::pack(op, actor, primary_tid, meld_pack.payload18())
    }

    #[inline]
    pub const fn kita(actor: u8, tid: u8, robbed: bool, dt_10ms: u16) -> Self {
        let p = (robbed as u32) | ((dt_10ms as u32) << 2);
        Self::pack(EventOpcode::Kita, actor, tid, p)
    }

    #[inline]
    pub const fn dora(indicator_tid: u8) -> Self {
        Self::pack(EventOpcode::Dora, 0, indicator_tid, 0)
    }

    #[inline]
    pub const fn riichi_accepted(actor: u8) -> Self {
        Self::pack(EventOpcode::RiichiAccepted, actor, 0xFF, 0)
    }

    #[inline]
    pub const fn hora(winner: u8, win_tid: u8, settlement_idx: u8) -> Self {
        Self::pack(EventOpcode::Hora, winner, win_tid, settlement_idx as u32)
    }

    #[inline]
    pub const fn ryukyoku(settlement_idx: u8, reason: DrawReason) -> Self {
        let p = (settlement_idx as u32) | (((reason as u32) & 0xF) << 8);
        Self::pack(EventOpcode::Ryukyoku, 0, 0xFF, p)
    }

    #[inline]
    pub const fn call_pass_meta(
        discarder: u8,
        discard_tid: u8,
        passed_ron_seats_mask: u8,
        passed_meld_seats_mask: u8,
        max_dt_10ms: u16,
    ) -> Self {
        let clamped_dt = if max_dt_10ms > 1023 {
            1023
        } else {
            max_dt_10ms
        };
        let p = ((passed_ron_seats_mask & 0xF) as u32)
            | (((passed_meld_seats_mask & 0xF) as u32) << 4)
            | ((clamped_dt as u32) << 8);
        Self::pack(EventOpcode::CallPassMeta, discarder, discard_tid, p)
    }

    #[inline]
    pub const fn pass_ron_mask(self) -> u8 {
        (self.payload18() & 0xF) as u8
    }

    #[inline]
    pub const fn pass_meld_mask(self) -> u8 {
        ((self.payload18() >> 4) & 0xF) as u8
    }

    #[inline]
    pub const fn time_ext(actor: u8, full_dt_ms: u32) -> Self {
        let low8 = (full_dt_ms & 0xFF) as u8;
        let high18 = (full_dt_ms >> 8) & 0x3_FFFF;
        Self::pack(EventOpcode::TimeExt, actor, low8, high18)
    }

    #[inline]
    pub const fn time_ext_ms(self) -> u32 {
        (self.tid() as u32) | (self.payload18() << 8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_set64_and_chi_pon_kuikae_masks_are_exact() {
        let mut counts = [0u8; 34];
        // Hold 1m,1m,2m,3m,4m,4m,4m (7 tiles, 2 melds): kamicha discards 1m!
        // Consuming 2m+3m leaves [1m,1m,4m,4m,4m] — ALL remaining tiles are kuikae-forbidden (1m and suji 4m)!
        counts[0] = 2; // 1m
        counts[1] = 1; // 2m
        counts[2] = 1; // 3m
        counts[3] = 3; // 4m

        let bm_forbidden = compute_hand_bitmasks(&counts, [false; 3], 2, false, true, false);
        assert!(
            !bm_forbidden.chi.contains_tile34(0),
            "1m Chi must be masked out under kuikae_forbidden when only 1m/4m remain"
        );
        // 4m (`tile34 = 3`) CAN be Chi'd with 2m+3m because remaining [1m,1m,4m,4m,4m] has 1m, wait:
        // Wait! For 4m Chi with 2m+3m (`r=3`, Pattern C `r-2, r-1`), forbidden discards are `4m` (`r=3`) and `1m` (`r-3 = 0`)!!
        // Remaining tiles are ALSO `[1m,1m,4m,4m,4m]` — ALSO 100% kuikae-forbidden!
        assert!(!bm_forbidden.chi.contains_tile34(3));
        // Meanwhile 5m (`tile34 = 4`, Pattern C with 3m+4m) leaves `[1m,1m,2m,4m,4m]`; forbidden are `5m` and `2m`, leaving `1m` & `4m` legal!
        assert!(bm_forbidden.chi.contains_tile34(4));

        // When kuikae_forbidden = false, both 1m and 4m become legal Chi targets!
        let bm_allowed =
            compute_hand_bitmasks(&counts, [true, false, false], 2, false, false, false);
        assert!(bm_allowed.chi.contains_tile34(0));
        assert!(bm_allowed.chi.contains_tile34(3));
        assert!(bm_allowed.present.has_aka(0));
        assert!(bm_allowed.pon.contains_tile34(0));
        assert!(bm_allowed.kan.contains_tile34(3));

        // Sanma disables Chi completely
        let bm_sanma = compute_hand_bitmasks(&counts, [false; 3], 0, false, true, true);
        assert_eq!(bm_sanma.chi, TileSet64::EMPTY);
    }

    #[test]
    fn meld_pack32_roundtrips_all_meld_kinds_and_multi_aka_losslessly() {
        let mut rule = GameRule::default_tenhou();
        rule.aka_pin = 2; // two red 5p (`tid = 52` and `tid = 53`)

        // Chi with red 5p (`tid = 53`, copy 1) called from kamicha (`seat 3` -> `actor 0`)
        let chi = MeldPack32::pack_physical(
            MeldKindCompact::Chi,
            0,
            4,
            Some(3),
            Some(53),
            &[49, 58], // 4p (copy 1), 6p (copy 2)
            &rule,
            19,
        )
        .unwrap();
        assert_eq!(chi.kind(), MeldKindCompact::Chi);
        assert_eq!(chi.from_rel(), 3);
        assert_eq!(chi.aka_count(), 1);
        let (tids, len, called) = chi.unpack_tids();
        assert_eq!(len, 3);
        assert_eq!(called, Some(53));
        assert_eq!(&tids[..3], &[49, 53, 58]);

        // Pon upgraded to Kakan with both red 5p copies (`52` and `53`)
        let pon = MeldPack32::pack_physical(
            MeldKindCompact::Pon,
            1,
            4,
            Some(3), // toimen (`from_rel = 2`)
            Some(52),
            &[54, 55],
            &rule,
            24,
        )
        .unwrap();
        assert_eq!(pon.aka_count(), 1);
        let kakan = pon.upgrade_pon_to_kakan(53, &rule, 41).unwrap();
        assert_eq!(kakan.kind(), MeldKindCompact::Kakan);
        assert_eq!(kakan.aka_count(), 2);
        let (ktids, klen, kadded) = kakan.unpack_tids();
        assert_eq!(klen, 4);
        assert_eq!(kadded, Some(53));
        assert_eq!(ktids, [52, 54, 55, 53]);

        // Payload18 roundtrip
        let rebuilt =
            MeldPack32::from_payload18(MeldKindCompact::Kakan, kakan.payload18(), &rule, 41);
        assert_eq!(rebuilt, kakan);
    }

    #[test]
    fn game_rule_and_yaku_mask_roundtrip_all_presets() {
        for name in GameRule::PRESET_NAMES {
            let r = GameRule::from_preset(name).unwrap();
            let packed = pack_game_rule(&r);
            let unpacked = unpack_game_rule(&packed).unwrap();
            assert_eq!(r, unpacked, "preset {name} mismatch");
        }
        let ids = vec![1, 2, 12, 14, 30, 32, 48, ID_NAGASHI_MANGAN];
        let mask = YakuMask64::from_yaku_ids(&ids);
        assert_eq!(mask.count(), 8);
        assert_eq!(mask.to_yaku_ids(), ids);
    }

    #[test]
    fn decomp_pack32_packs_junsei_chuuren_and_standard_waits() {
        let mut counts = [0u8; 34];
        // 1112345678999m + 5m (`tile34 = 4`) -> Junsei Chuuren (`chuuren == 2`)
        counts[0] = 3;
        counts[1..8].fill(1);
        counts[4] += 1;
        counts[8] = 3;
        let dec = pack_winning_decomp(&counts, &[], 4);
        assert_eq!(dec[0].chuuren(), 2);
        assert_eq!(dec[1].wait_shape(), WaitShapeKind::NoneInSuit);
    }

    #[test]
    fn event_word_mask_for_seat_hides_opponent_hand_slot_and_pass_meta() {
        let opp_dahai = EventWord32::dahai(2, 72, false, true, 9, 1, 420);
        // Viewer 0 must not see opponent's hand_slot, input_source, or dt_10ms
        let masked_for_0 = opp_dahai.mask_for_seat(0);
        assert_eq!(masked_for_0.actor(), 2);
        assert_eq!(masked_for_0.tid(), 72);
        assert!(!masked_for_0.dahai_tsumogiri());
        assert!(masked_for_0.dahai_riichi());
        assert_eq!(masked_for_0.dahai_hand_slot(), 0);
        assert_eq!(masked_for_0.dahai_input_source(), 0);
        assert_eq!(masked_for_0.dahai_dt_10ms(), 0);

        // Viewer 2 (actor itself) keeps its own hand_slot
        let masked_for_self = opp_dahai.mask_for_seat(2);
        assert_eq!(masked_for_self.dahai_hand_slot(), 9);

        // CallPassMeta keeps only viewer's own pass bits
        let cpm = EventWord32::call_pass_meta(0, 72, 0b1010, 0b0110, 300);
        let cpm_for_1 = cpm.mask_for_seat(1);
        assert_eq!(cpm_for_1.pass_ron_mask(), 0b0010);
        assert_eq!(cpm_for_1.pass_meld_mask(), 0b0010);
        let cpm_for_0 = cpm.mask_for_seat(0);
        assert_eq!(cpm_for_0.pass_ron_mask(), 0);
        assert_eq!(cpm_for_0.pass_meld_mask(), 0);
        assert_eq!((cpm_for_0.payload18() >> 8) & 0x3FF, 0);
    }

    #[test]
    fn mleague_deposit_split_and_late_riichi_flag_roundtrip() {
        let ml = GameRule::default_mleague();
        assert!(ml.allow_riichi_without_next_draw);
        assert!(ml.split_tie_uma);
        assert!(!GameRule::default_tenhou().allow_riichi_without_next_draw);
        assert!(!GameRule::default_wrc().allow_riichi_without_next_draw);

        assert_eq!(
            ml.distribute_end_game_deposit(&[29_500, 29_500, 20_000, 20_000], 1),
            [500, 500, 0, 0]
        );
        assert_eq!(
            ml.distribute_end_game_deposit(&[29_000, 29_000, 20_000, 20_000], 2),
            [1000, 1000, 0, 0]
        );
        assert_eq!(
            ml.distribute_end_game_deposit(&[29_000, 29_000, 29_000, 12_000], 1),
            [400, 300, 300, 0]
        );
        assert_eq!(
            ml.distribute_end_game_deposit(&[29_000, 29_000, 29_000, 11_000], 2),
            [800, 600, 600, 0]
        );
        assert_eq!(
            GameRule::default_tenhou()
                .distribute_end_game_deposit(&[29_000, 29_000, 20_000, 20_000], 2),
            [2000, 0, 0, 0]
        );
    }

    #[test]
    fn pack_winning_decomp_requires_single_total_head_for_chiitoitsu_fallback() {
        // 11223344m 55p 66s 77z: every group individually matches a head pattern,
        // so without total_heads == 1 it would falsely pack as standard instead of Chiitoitsu.
        let mut counts = [0u8; 34];
        for k in [0, 1, 2, 3, 13, 23, 33] {
            counts[k] = 2;
        }
        let packed = pack_winning_decomp(&counts, &[], 33);
        for g in packed {
            assert_eq!(g.wait_shape(), WaitShapeKind::Chiitoitsu);
        }
    }

    #[test]
    fn draw_reason_from_mjai_accepts_additional_aliases() {
        assert_eq!(
            DrawReason::from_mjai_reason(Some("nagashimangan")),
            DrawReason::NagashiMangan
        );
        assert_eq!(
            DrawReason::from_mjai_reason(Some("kyushu_kyuhai")),
            DrawReason::KyuushuKyuuhai
        );
    }
}
