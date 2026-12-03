//! MahJax-style Base-5 incremental hand encoding, O(1) capacity & shanten LUTs,
//! and zero-allocation suit-decomposition yaku/fu/wait-shape evaluation.
//!
//! Designed for 100% safe Rust (`#![forbid(unsafe_code)]`) and exact parity with
//! `riichienv-core` across standard Riichi Mahjong rulesets.

use std::sync::OnceLock;

/// Number of base-5 states for a 9-tile suit (`5^9 = 1,953,125`).
pub const SUIT_SIZE: usize = 1_953_125;
/// Number of base-5 states for the 7 honor tiles (`5^7 = 78,125`).
pub const HONOR_SIZE: usize = 78_125;
/// Total rows in `SHANTEN_LUT` (`5^9 + 5^7 = 2,031,250`).
pub const TOTAL_LUT_ROWS: usize = SUIT_SIZE + HONOR_SIZE;
/// Sentinel value for absent tiles in `detailed_discard_shanten` (clears max 13 of kokushi/chiitoi).
pub const NOT_IN_HAND_SHANTEN: i8 = 14;

/// Place weights for a 9-rank suit (`5^8 .. 5^0`), MSB at rank 0 (`1m/1p/1s`).
pub const POW9: [u32; 9] = [390_625, 78_125, 15_625, 3_125, 625, 125, 25, 5, 1];

/// Place weights for all 34 tile kinds (`0..27` suited, `27..34` honors using `5^6 .. 5^0`).
pub const POW34: [u32; 34] = [
    390_625, 78_125, 15_625, 3_125, 625, 125, 25, 5, 1, // man
    390_625, 78_125, 15_625, 3_125, 625, 125, 25, 5, 1, // pin
    390_625, 78_125, 15_625, 3_125, 625, 125, 25, 5, 1, // sou
    15_625, 3_125, 625, 125, 25, 5, 1, // honors
];

const YAOCHU_INDICES: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
const GREEN_MASK_34: u64 =
    (1u64 << 19) | (1u64 << 20) | (1u64 << 21) | (1u64 << 23) | (1u64 << 25) | (1u64 << 32);
const TERMINAL_MASK_34: u64 =
    (1u64 << 0) | (1u64 << 8) | (1u64 << 9) | (1u64 << 17) | (1u64 << 18) | (1u64 << 26);
const HONOR_MASK_34: u64 = 0x7Fu64 << 27;
const YAOCHU_MASK_34: u64 = TERMINAL_MASK_34 | HONOR_MASK_34;

/// Encode 34 tile counts (`0..=4` each) into `[man_code, pin_code, sou_code, honor_code + SUIT_SIZE]`.
#[inline]
pub fn encode34(counts: &[u8; 34]) -> [u32; 4] {
    let mut c = [0u32, 0u32, 0u32, SUIT_SIZE as u32];
    for s in 0..3 {
        let base = s * 9;
        let mut acc = 0u32;
        for r in 0..9 {
            acc = acc * 5 + u32::from(counts[base + r].min(4));
        }
        c[s] = acc;
    }
    let mut h_acc = 0u32;
    for r in 0..7 {
        h_acc = h_acc * 5 + u32::from(counts[27 + r].min(4));
    }
    c[3] += h_acc;
    c
}

/// Encode a single 9-tile suit slice (`0..=4` each) into `0..SUIT_SIZE`.
#[inline]
pub fn encode_suit9(suit: &[u8]) -> u32 {
    let mut acc = 0u32;
    for &x in &suit[..9] {
        acc = acc * 5 + u32::from(x.min(4));
    }
    acc
}

/// One valid standard decomposition of a single 9-tile suit (`0..=4` melds + `0..=1` pair).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuitPattern {
    /// `0..9` if this suit supplies the pair, else `0xFF`.
    pub head: u8,
    /// Multiplicity (`0..=4`) of each sequence start `0..7` packed 3 bits each (`21` bits).
    pub chow_counts_packed: u32,
    /// Bitmask (`0..9`) of triplets `Koutsu(r)` present in this suit decomposition.
    pub pung_mask: u16,
    /// Number of triplets (`0..=4`) in this suit decomposition.
    pub n_pung: u8,
    /// Number of identical sequence pairs (`0`, `1`, or `2`; `111122223333` gives `2`).
    pub peikou_pairs: u8,
    /// Bit 0: all sets & pair in this suit contain rank `0` or `8` (outside / terminal).
    pub flags: u8,
}

impl SuitPattern {
    #[inline]
    pub fn chow_count(self, r: usize) -> u8 {
        ((self.chow_counts_packed >> (r * 3)) & 7) as u8
    }

    #[inline]
    pub fn chow_mask7(self) -> u32 {
        let mut m = 0u32;
        for r in 0..7 {
            if self.chow_count(r) > 0 {
                m |= 1u32 << r;
            }
        }
        m
    }

    #[inline]
    pub fn all_outside(self) -> bool {
        (self.flags & 1) != 0
    }
}

/// Unified precomputed LUT bundle initialized once via exact 9D separable DP + meld enumeration.
pub struct MahjaxLuts {
    /// `61,036 * u32` (`238.4 KiB`) bit-packed standard agari validity for a 9-tile suit.
    pub hand_lut: Box<[u32; 61_036]>,
    /// Popcount prefix sum of `hand_lut` (`61,037 * u16`) mapping valid suit code -> dense rank.
    pub hand_rank_blocks: Box<[u16; 61_037]>,
    /// Offsets into `suit_patterns` for each valid suit rank (`len = num_valid_suits + 1`).
    pub pattern_offsets: Vec<u16>,
    /// Exact list of all valid decompositions for every valid suit code (`len < 16,000`).
    pub suit_patterns: Vec<SuitPattern>,
    /// `1.86 MiB` O(1) capacity feasibility LUT: `u_no | ((u_yes + 1) << 3)` over `0..5^9`.
    pub suit_cap_lut: Box<[u8]>,
    /// `17.43 MiB` marginal-cost shanten LUT (`[no_1..4, pair_0, yes_1..4]`) over `5^9 + 5^7`.
    pub shanten_lut: Box<[[i8; 9]]>,
}

static LUTS: OnceLock<MahjaxLuts> = OnceLock::new();

pub fn luts() -> &'static MahjaxLuts {
    LUTS.get_or_init(build_all_luts)
}

/// Apply exact 1D separable min-convolution `g[c] = min_t (h[t] + max(0, t - c))` along all `dims` base-5 axes.
fn min_convolve_base5(grid: &mut [u8], dims: usize) {
    let total = grid.len();
    let mut stride = 1usize;
    for _ in 0..dims {
        let block = stride * 5;
        let mut base = 0usize;
        while base < total {
            for offset in 0..stride {
                let i0 = base + offset;
                let i1 = i0 + stride;
                let i2 = i1 + stride;
                let i3 = i2 + stride;
                let i4 = i3 + stride;

                let mut v0 = grid[i0];
                let mut v1 = grid[i1].min(v0);
                let mut v2 = grid[i2].min(v1);
                let mut v3 = grid[i3].min(v2);
                let v4 = grid[i4].min(v3);

                v3 = v3.min(v4.saturating_add(1));
                v2 = v2.min(v3.saturating_add(1));
                v1 = v1.min(v2.saturating_add(1));
                v0 = v0.min(v1.saturating_add(1));

                grid[i0] = v0;
                grid[i1] = v1;
                grid[i2] = v2;
                grid[i3] = v3;
                grid[i4] = v4;
            }
            base += block;
        }
        stride = block;
    }
}

fn enumerate_suit_melds(
    start_meld: usize,
    melds_left: usize,
    counts: &mut [u8; 9],
    chow_cnt: &mut [u8; 7],
    pung_mask: u16,
    n_pung: u8,
    out_raw: &mut Vec<(u32, u8, SuitPattern)>,
) {
    if melds_left == 0 {
        let code = encode_suit9(counts);
        let mut packed_chows = 0u32;
        let mut peikou = 0u8;
        let mut outside = true;
        for (r, &cc) in chow_cnt.iter().enumerate() {
            packed_chows |= u32::from(cc) << (r * 3);
            peikou += cc / 2;
            if cc > 0 && r != 0 && r != 6 {
                outside = false;
            }
        }
        for r in 0..9 {
            if (pung_mask & (1u16 << r)) != 0 && r != 0 && r != 8 {
                outside = false;
            }
        }
        // Pure meld decomposition (no pair)
        out_raw.push((
            code,
            n_pung
                + chow_cnt.iter().sum::<u8>(),
            SuitPattern {
                head: 0xFF,
                chow_counts_packed: packed_chows,
                pung_mask,
                n_pung,
                peikou_pairs: peikou,
                flags: u8::from(outside),
            },
        ));
        // Add 1 pair at each legal rank 0..9 (total tiles <= 14)
        let total_tiles: u8 = counts.iter().sum();
        if total_tiles + 2 <= 14 {
            for h in 0..9 {
                if counts[h] + 2 <= 4 {
                    let h_code = code + 2 * POW9[h];
                    let h_outside = outside && (h == 0 || h == 8);
                    out_raw.push((
                        h_code,
                        n_pung + chow_cnt.iter().sum::<u8>(),
                        SuitPattern {
                            head: h as u8,
                            chow_counts_packed: packed_chows,
                            pung_mask,
                            n_pung,
                            peikou_pairs: peikou,
                            flags: u8::from(h_outside),
                        },
                    ));
                }
            }
        }
        return;
    }

    // 16 meld types in a 9-tile suit: 0..9 = Koutsu(0..9), 9..16 = Shuntsu(0..7)
    for m_type in start_meld..16 {
        if m_type < 9 {
            let r = m_type;
            if counts[r] + 3 <= 4 {
                counts[r] += 3;
                enumerate_suit_melds(
                    m_type + 1, // At most 1 koutsu per rank since 3 + 3 > 4
                    melds_left - 1,
                    counts,
                    chow_cnt,
                    pung_mask | (1u16 << r),
                    n_pung + 1,
                    out_raw,
                );
                counts[r] -= 3;
            }
        } else {
            let r = m_type - 9;
            if counts[r] < 4 && counts[r + 1] < 4 && counts[r + 2] < 4 {
                counts[r] += 1;
                counts[r + 1] += 1;
                counts[r + 2] += 1;
                chow_cnt[r] += 1;
                enumerate_suit_melds(
                    m_type, // Sequences may repeat up to 4 times
                    melds_left - 1,
                    counts,
                    chow_cnt,
                    pung_mask,
                    n_pung,
                    out_raw,
                );
                chow_cnt[r] -= 1;
                counts[r] -= 1;
                counts[r + 1] -= 1;
                counts[r + 2] -= 1;
            }
        }
    }
}

fn enumerate_honor_melds(
    start_rank: usize,
    melds_left: usize,
    counts: &mut [u8; 7],
    no_pair_seeds: &mut [Vec<u32>; 5],
    with_pair_seeds: &mut [Vec<u32>; 5],
    total_melds: usize,
) {
    if melds_left == 0 {
        let mut code = 0u32;
        for &x in counts.iter() {
            code = code * 5 + u32::from(x);
        }
        no_pair_seeds[total_melds].push(code);
        if total_melds * 3 + 2 <= 14 {
            for h in 0..7 {
                if counts[h] + 2 <= 4 {
                    with_pair_seeds[total_melds].push(code + 2 * POW34[27 + h]);
                }
            }
        }
        return;
    }
    for r in start_rank..7 {
        if counts[r] + 3 <= 4 {
            counts[r] += 3;
            enumerate_honor_melds(
                r + 1,
                melds_left - 1,
                counts,
                no_pair_seeds,
                with_pair_seeds,
                total_melds,
            );
            counts[r] -= 3;
        }
    }
}

fn build_all_luts() -> MahjaxLuts {
    // 1. Enumerate all valid 9-tile suit decompositions (0..=4 melds, 0..=1 pair).
    let mut raw = Vec::with_capacity(16_384);
    let mut counts9 = [0u8; 9];
    let mut chow_cnt = [0u8; 7];
    for n_melds in 0..=4 {
        enumerate_suit_melds(0, n_melds, &mut counts9, &mut chow_cnt, 0, 0, &mut raw);
    }
    raw.sort_unstable_by_key(|&(code, _, _)| code);

    let mut hand_lut = Box::new([0u32; 61_036]);
    let mut suit_no_seeds: [Vec<u32>; 5] = Default::default();
    let mut suit_yes_seeds: [Vec<u32>; 5] = Default::default();

    for &(code, m_cnt, pat) in &raw {
        let m = usize::from(m_cnt);
        if pat.head == 0xFF {
            suit_no_seeds[m].push(code);
        } else {
            suit_yes_seeds[m].push(code);
        }
        hand_lut[(code as usize) >> 5] |= 1u32 << (code & 31);
    }

    let mut hand_rank_blocks = Box::new([0u16; 61_037]);
    let mut running = 0u16;
    for w in 0..61_036 {
        hand_rank_blocks[w] = running;
        running += hand_lut[w].count_ones() as u16;
    }
    hand_rank_blocks[61_036] = running;
    let num_valid = usize::from(running);

    let mut pattern_offsets = vec![0u16; num_valid + 1];
    let mut suit_patterns = Vec::with_capacity(raw.len());
    let mut rank_idx = 0usize;
    let mut i = 0usize;
    while i < raw.len() {
        let code = raw[i].0;
        pattern_offsets[rank_idx] = suit_patterns.len() as u16;
        while i < raw.len() && raw[i].0 == code {
            suit_patterns.push(raw[i].2);
            i += 1;
        }
        rank_idx += 1;
    }
    debug_assert_eq!(rank_idx, num_valid);
    pattern_offsets[num_valid] = suit_patterns.len() as u16;

    // 2. Build exact 9-column marginal-cost SHANTEN_LUT and 1-byte SUIT_CAP_LUT via 9D min-convolution.
    const INF: u8 = 50;
    let mut shanten_lut = vec![[0i8; 9]; TOTAL_LUT_ROWS].into_boxed_slice();
    let mut suit_cap_lut = vec![0u8; SUIT_SIZE].into_boxed_slice();

    let mut prev_no = vec![0u8; SUIT_SIZE];
    let mut cur = vec![INF; SUIT_SIZE];
    let mut max_no = vec![0u8; SUIT_SIZE];
    let mut max_yes_p1 = vec![0u8; SUIT_SIZE];

    for m in 1..=4 {
        cur.fill(INF);
        for &c in &suit_no_seeds[m] {
            cur[c as usize] = 0;
        }
        min_convolve_base5(&mut cur, 9);
        for idx in 0..SUIT_SIZE {
            if cur[idx] == 0 {
                max_no[idx] = m as u8;
            }
            shanten_lut[idx][m - 1] = (cur[idx] as i8) - (prev_no[idx] as i8);
            prev_no[idx] = cur[idx];
        }
    }

    let mut prev_yes = vec![0u8; SUIT_SIZE];
    for m in 0..=4 {
        cur.fill(INF);
        for &c in &suit_yes_seeds[m] {
            cur[c as usize] = 0;
        }
        min_convolve_base5(&mut cur, 9);
        for idx in 0..SUIT_SIZE {
            if cur[idx] == 0 {
                max_yes_p1[idx] = (m + 1) as u8;
            }
            if m == 0 {
                shanten_lut[idx][4] = cur[idx] as i8;
            } else {
                shanten_lut[idx][4 + m] = (cur[idx] as i8) - (prev_yes[idx] as i8);
            }
            prev_yes[idx] = cur[idx];
        }
    }

    for idx in 0..SUIT_SIZE {
        suit_cap_lut[idx] = max_no[idx] | (max_yes_p1[idx] << 3);
    }

    // 3. Honor rows (`SUIT_SIZE .. SUIT_SIZE + HONOR_SIZE`) via 7D min-convolution.
    let mut honor_no_seeds: [Vec<u32>; 5] = Default::default();
    let mut honor_yes_seeds: [Vec<u32>; 5] = Default::default();
    let mut counts7 = [0u8; 7];
    for m in 0..=4 {
        enumerate_honor_melds(
            0,
            m,
            &mut counts7,
            &mut honor_no_seeds,
            &mut honor_yes_seeds,
            m,
        );
    }

    let mut h_prev_no = vec![0u8; HONOR_SIZE];
    let mut h_cur = vec![INF; HONOR_SIZE];
    for m in 1..=4 {
        h_cur.fill(INF);
        for &c in &honor_no_seeds[m] {
            h_cur[c as usize] = 0;
        }
        min_convolve_base5(&mut h_cur, 7);
        for idx in 0..HONOR_SIZE {
            shanten_lut[SUIT_SIZE + idx][m - 1] = (h_cur[idx] as i8) - (h_prev_no[idx] as i8);
            h_prev_no[idx] = h_cur[idx];
        }
    }

    let mut h_prev_yes = vec![0u8; HONOR_SIZE];
    for m in 0..=4 {
        h_cur.fill(INF);
        for &c in &honor_yes_seeds[m] {
            h_cur[c as usize] = 0;
        }
        min_convolve_base5(&mut h_cur, 7);
        for idx in 0..HONOR_SIZE {
            if m == 0 {
                shanten_lut[SUIT_SIZE + idx][4] = h_cur[idx] as i8;
            } else {
                shanten_lut[SUIT_SIZE + idx][4 + m] = (h_cur[idx] as i8) - (h_prev_yes[idx] as i8);
            }
            h_prev_yes[idx] = h_cur[idx];
        }
    }

    MahjaxLuts {
        hand_lut,
        hand_rank_blocks,
        pattern_offsets,
        suit_patterns,
        suit_cap_lut,
        shanten_lut,
    }
}

impl MahjaxLuts {
    /// Export `shanten_lut` (`[TOTAL_LUT_ROWS, 9]` `i8`) as contiguous raw bytes (`18,281,250` bytes) for GPU upload.
    pub fn shanten_lut_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.shanten_lut.len() * 9);
        for row in self.shanten_lut.iter() {
            for &v in row {
                out.push(v as u8);
            }
        }
        out
    }

    /// Borrow `suit_cap_lut` (`[SUIT_SIZE]` `u8`: `u_no | ((u_yes + 1) << 3)`) for GPU upload.
    pub fn suit_cap_lut_bytes(&self) -> &[u8] {
        &self.suit_cap_lut
    }

    /// Export `hand_lut` (`[61_036]` `u32` bitset) as little-endian bytes (`244,144` bytes) for GPU upload.
    pub fn hand_lut_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.hand_lut.len() * 4);
        for &word in self.hand_lut.iter() {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out
    }

    /// O(1) lookup whether `suit_code` (`0..5^9`) is a valid standard suit (melds or melds + 1 pair).
    #[inline]
    pub fn is_valid_suit(&self, suit_code: u32) -> bool {
        let w = (suit_code as usize) >> 5;
        let b = suit_code & 31;
        ((self.hand_lut[w] >> b) & 1) != 0
    }

    /// Return all valid decompositions for `suit_code` (`0..5^9`), or `&[]` if invalid.
    #[inline]
    pub fn patterns_of(&self, suit_code: u32) -> &[SuitPattern] {
        let w = (suit_code as usize) >> 5;
        let b = suit_code & 31;
        let word = self.hand_lut[w];
        if ((word >> b) & 1) == 0 {
            return &[];
        }
        let lower_mask = (1u32 << b) - 1;
        let rank = usize::from(self.hand_rank_blocks[w]) + (word & lower_mask).count_ones() as usize;
        let start = usize::from(self.pattern_offsets[rank]);
        let end = usize::from(self.pattern_offsets[rank + 1]);
        &self.suit_patterns[start..end]
    }

    /// Standard-hand raw cost (`shanten + 1`) for pre-encoded `codes` needing `need` (`0..=4`) melds + 1 pair.
    #[inline]
    pub fn ordinary_cost(&self, codes: &[u32; 4], need: usize) -> i32 {
        let mut no = [[0i32; 5]; 4];
        let mut yes = [[0i32; 5]; 4];
        for s in 0..4 {
            let row = &self.shanten_lut[codes[s] as usize];
            yes[s][0] = i32::from(row[4]);
            for m in 1..=need {
                no[s][m] = no[s][m - 1] + i32::from(row[m - 1]);
                yes[s][m] = yes[s][m - 1] + i32::from(row[4 + m]);
            }
        }
        // 4-suit min-plus DP over (melds_used in 0..=need, has_pair in false/true): 20 tiny updates vs 35-way nested loop.
        let mut dp_no = [1_000i32; 5];
        let mut dp_yes = [1_000i32; 5];
        dp_no[0] = 0;
        for s in 0..4 {
            let mut next_no = [1_000i32; 5];
            let mut next_yes = [1_000i32; 5];
            for used in 0..=need {
                let base_no = dp_no[used];
                let base_yes = dp_yes[used];
                for add in 0..=(need - used) {
                    let c_no = no[s][add];
                    let c_yes = yes[s][add];
                    let tot = used + add;
                    next_no[tot] = next_no[tot].min(base_no + c_no);
                    next_yes[tot] = next_yes[tot].min((base_yes + c_no).min(base_no + c_yes));
                }
            }
            dp_no = next_no;
            dp_yes = next_yes;
        }
        dp_yes[need]
    }

    /// Exact shanten (`-1..=8`) for 4P hand `counts` with `n_meld` (`0..=4`) fixed melds (`need = 4 - n_meld`).
    #[inline]
    pub fn shanten(&self, counts: &[u8; 34], codes: &[u32; 4], n_meld: usize) -> i8 {
        let need = 4usize.saturating_sub(n_meld);
        let mut best = self.ordinary_cost(codes, need);
        if n_meld == 0 {
            let mut kinds = 0i32;
            let mut pairs = 0i32;
            for &n in counts.iter() {
                if n > 0 {
                    kinds += 1;
                }
                if n >= 2 {
                    pairs += 1;
                }
            }
            let chiitoi = 7 - pairs + (7 - kinds).max(0);
            let mut o_kinds = 0i32;
            let mut o_pair = 0i32;
            for &idx in &YAOCHU_INDICES {
                let n = counts[idx];
                if n > 0 {
                    o_kinds += 1;
                }
                if n >= 2 {
                    o_pair = 1;
                }
            }
            let kokushi = 14 - o_kinds - o_pair;
            best = best.min(chiitoi.min(kokushi));
        }
        (best - 1) as i8
    }

    /// O(1) standard agari check on 14-tile (`3 * (4 - n_meld) + 2`) concealed `counts` + `codes`.
    #[inline]
    pub fn is_standard_agari(&self, counts: &[u8; 34], codes: &[u32; 4]) -> bool {
        let mut heads = 0u8;
        for s in 0..3 {
            let sum: u8 = counts[s * 9..s * 9 + 9].iter().sum();
            let rem = sum % 3;
            if rem == 1 {
                return false;
            }
            if rem == 2 {
                heads += 1;
            }
            if !self.is_valid_suit(codes[s]) {
                return false;
            }
        }
        for &c in &counts[27..34] {
            if c == 1 || c == 4 {
                return false;
            }
            if c == 2 {
                heads += 1;
            }
        }
        heads == 1
    }

    /// Compute the 34-bit structural `wait_mask` for a 13-tile (`3 * (4 - n_meld) + 1`) hand.
    /// Excludes fifth-copy pseudo-waits (`owned[k] >= 4`), matching `bakkai_rules::analysis::analyze`.
    pub fn wait_mask_34(
        &self,
        counts: &[u8; 34],
        codes: &[u32; 4],
        n_meld: usize,
        owned: &[u8; 34],
    ) -> u64 {
        let mut mask = 0u64;

        // 1. Standard (4 - n_meld) melds + 1 pair waits:
        // Adding 1 tile puts `sum % 3`: only suits where current `sum % 3` allows reaching valid `(0,0,0,2)` mod 3!
        let mut suit_rem = [0u8; 4];
        for s in 0..3 {
            suit_rem[s] = counts[s * 9..s * 9 + 9].iter().sum::<u8>() % 3;
        }
        suit_rem[3] = counts[27..34].iter().sum::<u8>() % 3;

        // Current total is `3 * need + 1` -> `sum(suit_rem) % 3 == 1`.
        // Either suit_rem has one `1` and three `0`s (the wait MUST be in the `1`-suit to make it `2`, AND the other 3 suits must ALREADY be valid!),
        // OR suit_rem has two `2`s and two `0`s (the wait MUST be in one of the two `2`-suits to turn it into `0`, while the other `2`-suit has the pair!).
        let mut base_suit_ok = [false; 4];
        for s in 0..3 {
            base_suit_ok[s] = suit_rem[s] != 1 && self.is_valid_suit(codes[s]);
        }
        {
            let mut h_pairs = 0u8;
            let mut h_bad = false;
            for &c in &counts[27..34] {
                if c == 1 || c == 4 {
                    h_bad = true;
                } else if c == 2 {
                    h_pairs += 1;
                }
            }
            base_suit_ok[3] =
                !h_bad && ((suit_rem[3] == 0 && h_pairs == 0) || (suit_rem[3] == 2 && h_pairs == 1));
        }

        for target_s in 0..4 {
            let new_rem = (suit_rem[target_s] + 1) % 3;
            if new_rem == 1 {
                continue;
            }
            let mut others_ok = true;
            let mut pair_count = u8::from(new_rem == 2);
            for other_s in 0..4 {
                if other_s != target_s {
                    if !base_suit_ok[other_s] {
                        others_ok = false;
                        break;
                    }
                    if suit_rem[other_s] == 2 {
                        pair_count += 1;
                    }
                }
            }
            if !others_ok || pair_count != 1 {
                continue;
            }
            if target_s < 3 {
                let start = target_s * 9;
                for r in 0..9 {
                    let k = start + r;
                    if owned[k] >= 4 || counts[k] >= 4 {
                        continue;
                    }
                    if self.is_valid_suit(codes[target_s] + POW9[r]) {
                        mask |= 1u64 << k;
                    }
                }
            } else {
                for r in 0..7 {
                    let k = 27 + r;
                    if owned[k] >= 4 || counts[k] >= 4 {
                        continue;
                    }
                    // Adding 1 to counts[k] must make honors have 0 ones/fours and `pair_count_in_honors == (new_rem == 2)`.
                    let mut h_pairs = 0u8;
                    let mut h_ok = true;
                    for hr in 0..7 {
                        let nc = counts[27 + hr] + u8::from(hr == r);
                        if nc == 1 || nc == 4 {
                            h_ok = false;
                            break;
                        }
                        if nc == 2 {
                            h_pairs += 1;
                        }
                    }
                    if h_ok && h_pairs == u8::from(new_rem == 2) {
                        mask |= 1u64 << k;
                    }
                }
            }
        }

        // 2. Closed special families (`n_meld == 0`): Chiitoitsu and Kokushi Musou.
        if n_meld == 0 {
            let mut pairs = 0u8;
            let mut single_tile = 0xFFusize;
            let mut valid_chiitoi = true;
            for (k, &c) in counts.iter().enumerate() {
                if c == 2 {
                    pairs += 1;
                } else if c == 1 {
                    if single_tile == 0xFF {
                        single_tile = k;
                    } else {
                        valid_chiitoi = false;
                        break;
                    }
                } else if c != 0 {
                    valid_chiitoi = false;
                    break;
                }
            }
            if valid_chiitoi && pairs == 6 && single_tile < 34 && owned[single_tile] < 4 {
                mask |= 1u64 << single_tile;
            }

            let yaochu_sum: u8 = YAOCHU_INDICES.iter().map(|&k| counts[k]).sum();
            if yaochu_sum == 13 {
                let mut missing = 0xFFusize;
                let mut missing_cnt = 0u8;
                let mut has_pair = false;
                for &k in &YAOCHU_INDICES {
                    let c = counts[k];
                    if c == 0 {
                        missing = k;
                        missing_cnt += 1;
                    } else if c == 2 {
                        has_pair = true;
                    }
                }
                if missing_cnt == 0 {
                    // 13-way kokushi wait!
                    for &k in &YAOCHU_INDICES {
                        if owned[k] < 4 {
                            mask |= 1u64 << k;
                        }
                    }
                } else if missing_cnt == 1 && has_pair && owned[missing] < 4 {
                    mask |= 1u64 << missing;
                }
            }
        }

        mask
    }

    /// O(1) capacity check: can `cap` (`0..=4` available copies per kind) form `need` disjoint melds (no pair)?
    #[inline]
    pub fn cap_can_melds_no_pair(&self, suit_codes: &[u32; 3], honors: &[u8; 7], need: u8) -> bool {
        let mut total = 0u8;
        for &sc in suit_codes {
            total += self.suit_cap_lut[sc as usize] & 7;
        }
        for &z in honors {
            if z >= 3 {
                total += 1;
            }
        }
        total >= need
    }

    /// O(1) capacity check: can `cap` form `need` disjoint melds + 1 disjoint pair?
    #[inline]
    pub fn cap_can_melds_with_pair(
        &self,
        suit_codes: &[u32; 3],
        honors: &[u8; 7],
        need: u8,
    ) -> bool {
        let mut u_no = [0u8; 4];
        let mut u_yes_p1 = [0u8; 4];
        for s in 0..3 {
            let v = self.suit_cap_lut[suit_codes[s] as usize];
            u_no[s] = v & 7;
            u_yes_p1[s] = v >> 3;
        }
        let mut h_triplets = 0u8;
        let mut h_exact2 = false;
        let mut h_ge2 = false;
        for &z in honors {
            if z >= 3 {
                h_triplets += 1;
                h_ge2 = true;
            } else if z == 2 {
                h_exact2 = true;
                h_ge2 = true;
            }
        }
        u_no[3] = h_triplets;
        u_yes_p1[3] = if !h_ge2 {
            0
        } else if h_exact2 {
            h_triplets + 1
        } else {
            h_triplets // using one 3-copy honor as the pair reduces honor triplets by 1
        };

        let sum_no = u_no[0] + u_no[1] + u_no[2] + u_no[3];
        for p in 0..4 {
            if u_yes_p1[p] > 0 {
                let total_melds = sum_no - u_no[p] + (u_yes_p1[p] - 1);
                if total_melds >= need {
                    return true;
                }
            }
        }
        false
    }
}

/// Compact pre-parsed meld representation for zero-allocation teacher evaluation.
#[derive(Clone, Copy, Debug)]
pub struct CompactMeld {
    /// `0=Chi, 1=Pon, 2=KanOpen, 3=KanClosed, 4=KanAdded`
    pub kind: u8,
    /// Lowest tile kind (`0..34`) in the meld (`start` for Chi, `tile_kind` for Pon/Kan).
    pub tile_kind: u8,
    pub has_red: bool,
    pub non_green_or_red5s: bool,
}

/// Zero-allocation result for one `(face, method)` completion in `reader_teacher`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FastScoreOutcome {
    pub is_win: bool,
    pub yakuman_mult: u8,
    pub han: u8,
    pub fu: u32,
    pub yaku_mask_35: u64,
}

#[inline]
pub fn dora_next_kind(t: u8) -> usize {
    match t {
        0..=26 => usize::from(t - t % 9 + (t % 9 + 1) % 9),
        27..=30 => usize::from(27 + (t - 27 + 1) % 4),
        _ => usize::from(31 + (t - 31 + 1) % 3),
    }
}

/// Sanma dora successor in 34-kind encoding (`1m (0) <-> 9m (8)` directly).
#[inline]
pub fn dora_next_kind_sanma(t: u8) -> usize {
    match t {
        0 => 8,
        8 => 0,
        _ => dora_next_kind(t),
    }
}

/// Compute exact `wait_shapes [bool; 7]` for a 13-tile hand + `win_kind` (`0..34`) with zero heap allocations.
pub fn fast_wait_shapes(
    luts: &MahjaxLuts,
    counts13: &[u8; 34],
    codes13: &[u32; 4],
    meld_count: usize,
    win_kind: u8,
) -> [bool; 7] {
    let w = usize::from(win_kind);
    let mut c14 = *counts13;
    c14[w] += 1;
    let mut codes14 = *codes13;
    codes14[(w / 9).min(3)] += POW34[w];

    let mut result = [false; 7];
    if meld_count == 0 {
        let mut pairs = 0u8;
        let mut all_even = true;
        for &n in &c14 {
            if n == 2 {
                pairs += 1;
            } else if n != 0 {
                all_even = false;
            }
        }
        if all_even && pairs == 7 {
            result[4] = true;
        }
        let y_sum: u8 = YAOCHU_INDICES.iter().map(|&k| c14[k]).sum();
        if y_sum == 14 && YAOCHU_INDICES.iter().all(|&k| c14[k] >= 1) {
            result[if c14[w] == 2 { 6 } else { 5 }] = true;
        }
    }

    if luts.is_standard_agari(&c14, &codes14) {
        if w >= 27 {
            if c14[w] == 2 {
                result[4] = true;
            } else if c14[w] == 3 {
                result[1] = true;
            }
        } else {
            let suit = w / 9;
            let rel = (w % 9) as u8;
            for pat in luts.patterns_of(codes14[suit]) {
                if pat.head == rel {
                    result[4] = true;
                }
                if (pat.pung_mask & (1u16 << rel)) != 0 {
                    result[1] = true;
                }
                for start in 0..7u8 {
                    if pat.chow_count(usize::from(start)) > 0 && (start..=start + 2).contains(&rel)
                    {
                        let shape = if rel == start + 1 {
                            2
                        } else if (start == 0 && rel == 2) || (start == 6 && rel == 6) {
                            3
                        } else {
                            0
                        };
                        result[shape] = true;
                    }
                }
            }
        }
    }

    result
}

/// Zero-allocation exact Tenhou/M-League single-yakuman scorer matching `bakkai_rules::hand_analysis::score_hand_with_rule`
/// for `reader_teacher` (`ippatsu=false, haitei=false, houtei=false, rinshan=false, chankan=false, ura=[]`).
#[allow(clippy::too_many_arguments)]
pub fn fast_score_14(
    luts: &MahjaxLuts,
    counts13: &[u8; 34],
    codes13: &[u32; 4],
    concealed_reds: u8,
    concealed_has_red5s: bool,
    melds: &[CompactMeld],
    win_kind: u8,
    win_is_red: bool,
    dora_per_kind: &[u8; 34],
    is_tsumo: bool,
    riichi: bool,
    double_riichi: bool,
    player_wind: u8,
    round_wind: u8,
) -> FastScoreOutcome {
    let w = usize::from(win_kind);
    let mut c14 = *counts13;
    c14[w] += 1;
    let mut codes14 = *codes13;
    codes14[(w / 9).min(3)] += POW34[w];

    let n_meld = melds.len();
    let is_menzen = melds.iter().all(|m| m.kind == 3); // 3 = KanClosed
    let is_standard = luts.is_standard_agari(&c14, &codes14);

    let is_chiitoi = if n_meld == 0 {
        let mut p = 0u8;
        let mut ok = true;
        for &n in &c14 {
            if n == 2 {
                p += 1;
            } else if n != 0 {
                ok = false;
                break;
            }
        }
        ok && p == 7
    } else {
        false
    };

    let is_kokushi = if n_meld == 0 {
        let y_sum: u8 = YAOCHU_INDICES.iter().map(|&k| c14[k]).sum();
        y_sum == 14 && YAOCHU_INDICES.iter().all(|&k| c14[k] >= 1)
    } else {
        false
    };

    if !is_standard && !is_chiitoi && !is_kokushi {
        return FastScoreOutcome::default();
    }

    // Flatten total tile counts (including 4 copies for Kans) and presence bitmask.
    let mut flat = c14;
    let mut meld_reds = 0u8;
    let mut any_non_green_meld = false;
    let mut n_kan = 0u8;
    let mut n_closed_kan = 0u8;
    let mut meld_chow_27 = 0u32;
    let mut meld_pung_34 = 0u64;
    let mut any_meld_chi = false;
    let mut all_melds_outside = true;
    let mut meld_base_fu = 0u32;

    for m in melds {
        if m.has_red {
            meld_reds += 1;
        }
        if m.non_green_or_red5s {
            any_non_green_meld = true;
        }
        let tk = usize::from(m.tile_kind);
        match m.kind {
            0 => {
                // Chi
                any_meld_chi = true;
                flat[tk] += 1;
                flat[tk + 1] += 1;
                flat[tk + 2] += 1;
                meld_chow_27 |= 1u32 << tk;
                let rel = tk % 9;
                if rel != 0 && rel != 6 {
                    all_melds_outside = false;
                }
            }
            1 => {
                // Pon
                flat[tk] += 3;
                meld_pung_34 |= 1u64 << tk;
                let term = (YAOCHU_MASK_34 & (1u64 << tk)) != 0;
                if !term {
                    all_melds_outside = false;
                }
                meld_base_fu += if term { 4 } else { 2 };
            }
            2 | 4 => {
                // KanOpen | KanAdded
                n_kan += 1;
                flat[tk] += 4;
                meld_pung_34 |= 1u64 << tk;
                let term = (YAOCHU_MASK_34 & (1u64 << tk)) != 0;
                if !term {
                    all_melds_outside = false;
                }
                meld_base_fu += if term { 16 } else { 8 };
            }
            3 => {
                // KanClosed
                n_kan += 1;
                n_closed_kan += 1;
                flat[tk] += 4;
                meld_pung_34 |= 1u64 << tk;
                let term = (YAOCHU_MASK_34 & (1u64 << tk)) != 0;
                if !term {
                    all_melds_outside = false;
                }
                meld_base_fu += if term { 32 } else { 16 };
            }
            _ => {}
        }
    }

    let mut present_mask = 0u64;
    for (k, &cnt) in flat.iter().enumerate() {
        if cnt > 0 {
            present_mask |= 1u64 << k;
        }
    }

    // 1. Check Yakuman (`25..=34`) — single-variant 13 han each in Tenhou & M-League profiles.
    let mut yakuman_mask = 0u64;
    if is_kokushi {
        yakuman_mask |= 1u64 << 25; // kokushi_musou
    }
    if (present_mask & !HONOR_MASK_34) == 0 && (is_standard || is_chiitoi) {
        yakuman_mask |= 1u64 << 30; // tsuuiisou (includes 7-pair all-honors)
    }
    if is_standard {
        if (present_mask & !TERMINAL_MASK_34) == 0 && !any_meld_chi {
            yakuman_mask |= 1u64 << 31; // chinroutou
        }
        let win_red5s = win_is_red && win_kind == 22;
        if (present_mask & !GREEN_MASK_34) == 0
            && !any_non_green_meld
            && !concealed_has_red5s
            && !win_red5s
        {
            yakuman_mask |= 1u64 << 32; // ryuuiisou (red 5s excluded!)
        }
        if n_kan == 4 {
            yakuman_mask |= 1u64 << 34; // suukantsu
        }
        // Dragons & Winds triplets/kans: in any standard hand, honors >= 3 are uniquely triplets/kans!
        let dragon_sets =
            u8::from(flat[31] >= 3) + u8::from(flat[32] >= 3) + u8::from(flat[33] >= 3);
        if dragon_sets == 3 {
            yakuman_mask |= 1u64 << 27; // daisangen
        }
        let wind_sets = u8::from(flat[27] >= 3)
            + u8::from(flat[28] >= 3)
            + u8::from(flat[29] >= 3)
            + u8::from(flat[30] >= 3);
        let wind_pairs = u8::from(flat[27] == 2)
            + u8::from(flat[28] == 2)
            + u8::from(flat[29] == 2)
            + u8::from(flat[30] == 2);
        if wind_sets == 4 {
            yakuman_mask |= 1u64 << 29; // daisuushii
        } else if wind_sets == 3 && wind_pairs == 1 {
            yakuman_mask |= 1u64 << 28; // shousuushii
        }
        // Chuuren poutou: closed, no melds/ankan, single suit with >= [3,1,1,1,1,1,1,1,3]
        if n_meld == 0 && (present_mask & HONOR_MASK_34) == 0 {
            for s in 0..3 {
                let sl = &c14[s * 9..s * 9 + 9];
                if sl.iter().sum::<u8>() == 14
                    && sl[0] >= 3
                    && sl[8] >= 3
                    && sl[1..8].iter().all(|&x| x >= 1)
                {
                    yakuman_mask |= 1u64 << 33; // chuuren_poutou
                }
            }
        }
        // Suuankou: menzen (closed + optional Ankan), 4 concealed triplets in some valid decomposition
        // where either `is_tsumo` OR `head == win_kind` (suuankou tanki).
        if is_menzen && !any_meld_chi {
            let honor_ankou: u8 = (27..34)
                .map(|k| u8::from(c14[k] >= 3 && (is_tsumo || k != w)))
                .sum();
            let mut max_ankou = n_closed_kan + honor_ankou;
            for s in 0..3 {
                let mut best_s = 0u8;
                for pat in luts.patterns_of(codes14[s]) {
                    if pat.chow_counts_packed == 0 {
                        let ron_loss = u8::from(
                            !is_tsumo
                                && w / 9 == s
                                && (pat.pung_mask & (1u16 << (w % 9))) != 0
                                && pat.head != (w % 9) as u8,
                        );
                        best_s = best_s.max(pat.n_pung.saturating_sub(ron_loss));
                    }
                }
                max_ankou += best_s;
            }
            if max_ankou == 4 {
                yakuman_mask |= 1u64 << 26; // suuankou
            }
        }
    }

    if yakuman_mask != 0 {
        let mult = yakuman_mask.count_ones() as u8;
        return FastScoreOutcome {
            is_win: true,
            yakuman_mult: mult,
            han: mult * 13,
            fu: 0,
            yaku_mask_35: yakuman_mask,
        };
    }

    // 2. Non-yakuman yaku & fu evaluation across standard decompositions and (if n_meld == 0) Chiitoitsu.
    let dora_han: u8 = flat
        .iter()
        .enumerate()
        .map(|(k, &cnt)| cnt * dora_per_kind[k])
        .sum::<u8>()
        + concealed_reds
        + meld_reds
        + u8::from(win_is_red);

    let seat_wind_kind = 27 + usize::from(player_wind);
    let round_wind_kind = 27 + usize::from(round_wind);
    let is_dealer = player_wind == 0;

    let has_honor = (present_mask & HONOR_MASK_34) != 0;
    let has_yaochu = (present_mask & YAOCHU_MASK_34) != 0;
    let has_tanyao_tile = (present_mask & !YAOCHU_MASK_34) != 0;
    let suits_present = u8::from((present_mask & 0x1FF) != 0)
        + u8::from(((present_mask >> 9) & 0x1FF) != 0)
        + u8::from(((present_mask >> 18) & 0x1FF) != 0);

    let mut common_yaku = 0u64;
    let mut common_han = 0u8;
    if is_menzen {
        if double_riichi {
            common_yaku |= 1u64 << 1;
            common_han += 2;
        } else if riichi {
            common_yaku |= 1u64 << 0;
            common_han += 1;
        }
        if is_tsumo {
            common_yaku |= 1u64 << 2;
            common_han += 1;
        }
    }
    if !has_yaochu {
        common_yaku |= 1u64 << 3; // tanyao
        common_han += 1;
    }
    if suits_present == 1 {
        if has_honor {
            common_yaku |= 1u64 << 21; // honitsu
            common_han += if is_menzen { 3 } else { 2 };
        } else {
            common_yaku |= 1u64 << 24; // chinitsu
            common_han += if is_menzen { 6 } else { 5 };
        }
    }
    if !has_tanyao_tile && has_honor {
        common_yaku |= 1u64 << 17; // honroutou (valid on both standard & chiitoitsu)
        common_han += 2;
    }

    let mut best_pts = 0u32;
    let mut best_han = 0u8;
    let mut best_fu = 0u32;
    let mut best_mask = 0u64;

    // Candidate A: Chiitoitsu (`25` fu)
    if is_chiitoi {
        let y_mask = common_yaku | (1u64 << 14);
        let y_han = common_han + 2;
        let total_han = y_han + dora_han;
        let pts = crate::score::calculate_score(
            total_han.min(13),
            25,
            is_dealer,
            is_tsumo,
            0,
            4,
        )
        .total;
        best_pts = pts;
        best_han = total_han;
        best_fu = 25;
        best_mask = y_mask;
    }

    // Candidate B: Standard decompositions (Cartesian over the 3 suits; mathematically <= 1 suit has >1 pattern!)
    if is_standard {
        const DUMMY_EMPTY: [SuitPattern; 1] = [SuitPattern {
            head: 0xFF,
            chow_counts_packed: 0,
            pung_mask: 0,
            n_pung: 0,
            peikou_pairs: 0,
            flags: 1,
        }];
        let p0 = if c14[0..9].iter().all(|&x| x == 0) {
            &DUMMY_EMPTY[..]
        } else {
            luts.patterns_of(codes14[0])
        };
        let p1 = if c14[9..18].iter().all(|&x| x == 0) {
            &DUMMY_EMPTY[..]
        } else {
            luts.patterns_of(codes14[1])
        };
        let p2 = if c14[18..27].iter().all(|&x| x == 0) {
            &DUMMY_EMPTY[..]
        } else {
            luts.patterns_of(codes14[2])
        };

        let mut honor_head = 0xFFu8;
        let mut honor_pung_mask = 0u64;
        let mut honor_closed_fu = 0u32;
        let mut honor_ankou = 0u8;
        for hr in 0..7 {
            let k = 27 + hr;
            if c14[k] == 2 {
                honor_head = k as u8;
            } else if c14[k] == 3 {
                honor_pung_mask |= 1u64 << k;
                let ron_hit = !is_tsumo && w == k;
                honor_closed_fu += if ron_hit { 4 } else { 8 };
                if !ron_hit {
                    honor_ankou += 1;
                }
            }
        }

        // Fixed honor/kan yaku common to all standard decompositions:
        let mut std_fixed_mask = common_yaku;
        let mut std_fixed_han = common_han;
        if flat[31] >= 3 {
            std_fixed_mask |= 1u64 << 6;
            std_fixed_han += 1;
        }
        if flat[32] >= 3 {
            std_fixed_mask |= 1u64 << 7;
            std_fixed_han += 1;
        }
        if flat[33] >= 3 {
            std_fixed_mask |= 1u64 << 8;
            std_fixed_han += 1;
        }
        if flat[seat_wind_kind] >= 3 {
            std_fixed_mask |= 1u64 << 9;
            std_fixed_han += 1;
        }
        if flat[round_wind_kind] >= 3 {
            std_fixed_mask |= 1u64 << 10;
            std_fixed_han += 1;
        }
        if u8::from(flat[31] >= 3) + u8::from(flat[32] >= 3) + u8::from(flat[33] >= 3) == 2
            && (flat[31] == 2 || flat[32] == 2 || flat[33] == 2)
        {
            std_fixed_mask |= 1u64 << 20; // shousangen
            std_fixed_han += 2;
        }
        if n_kan == 3 {
            std_fixed_mask |= 1u64 << 19; // sankantsu
            std_fixed_han += 2;
        }

        for &s0 in p0 {
            for &s1 in p1 {
                for &s2 in p2 {
                    let pats = [s0, s1, s2];
                    let mut head_kind = honor_head;
                    for (si, sp) in pats.iter().enumerate() {
                        if sp.head != 0xFF {
                            head_kind = (si * 9) as u8 + sp.head;
                        }
                    }

                    let all_chow = meld_chow_27
                        | s0.chow_mask7()
                        | (s1.chow_mask7() << 9)
                        | (s2.chow_mask7() << 18);
                    let all_pung = meld_pung_34
                        | honor_pung_mask
                        | u64::from(s0.pung_mask)
                        | (u64::from(s1.pung_mask) << 9)
                        | (u64::from(s2.pung_mask) << 18);

                    let total_peikou = s0.peikou_pairs + s1.peikou_pairs + s2.peikou_pairs;
                    let all_outside = all_melds_outside
                        && s0.all_outside()
                        && s1.all_outside()
                        && s2.all_outside()
                        && (honor_head == 0xFF || honor_head >= 27);
                    let no_chows = !any_meld_chi && all_chow == 0;

                    let mut base_yaku = std_fixed_mask;
                    let mut base_han = std_fixed_han;

                    // Sanshoku doujun
                    let mut sanshoku_chow = false;
                    for r in 0..7 {
                        let pat = (1u32 << r) | (1u32 << (9 + r)) | (1u32 << (18 + r));
                        if (all_chow & pat) == pat {
                            sanshoku_chow = true;
                            break;
                        }
                    }
                    if sanshoku_chow {
                        base_yaku |= 1u64 << 11;
                        base_han += if is_menzen { 2 } else { 1 };
                    }

                    // Ittsu
                    let ittsu = ((all_chow & 0b1001001) == 0b1001001)
                        || (((all_chow >> 9) & 0b1001001) == 0b1001001)
                        || (((all_chow >> 18) & 0b1001001) == 0b1001001);
                    if ittsu {
                        base_yaku |= 1u64 << 12;
                        base_han += if is_menzen { 2 } else { 1 };
                    }

                    // Chanta / Junchan (require at least 1 sequence; all-triplet yaochu is honroutou/chinroutou)
                    if all_outside && !no_chows {
                        if has_honor {
                            base_yaku |= 1u64 << 13; // chanta
                            base_han += if is_menzen { 2 } else { 1 };
                        } else {
                            base_yaku |= 1u64 << 22; // junchan
                            base_han += if is_menzen { 3 } else { 2 };
                        }
                    }

                    if no_chows {
                        base_yaku |= 1u64 << 15; // toitoi
                        base_han += 2;
                    }

                    // Sanshoku doukou
                    let mut sanshoku_pung = false;
                    for r in 0..9 {
                        let pat = (1u64 << r) | (1u64 << (9 + r)) | (1u64 << (18 + r));
                        if (all_pung & pat) == pat {
                            sanshoku_pung = true;
                            break;
                        }
                    }
                    if sanshoku_pung {
                        base_yaku |= 1u64 << 18;
                        base_han += 2;
                    }

                    // Ryanpeikou / Iipeikou
                    if n_meld == 0 && total_peikou == 2 {
                        base_yaku |= 1u64 << 23; // ryanpeikou
                        base_han += 3;
                    } else if is_menzen && total_peikou == 1 {
                        base_yaku |= 1u64 << 5; // iipeikou (allowed with Ankan!)
                        base_han += 1;
                    }

                    // Base fu from concealed suited triplets (assuming all concealed before Ron adjustment)
                    let mut suited_closed_pung_fu = 0u32;
                    for (si, sp) in pats.iter().enumerate() {
                        for r in 0..9 {
                            if (sp.pung_mask & (1u16 << r)) != 0 {
                                suited_closed_pung_fu += if r == 0 || r == 8 { 8 } else { 4 };
                            }
                        }
                        let _ = si;
                    }
                    let base_ankou =
                        n_closed_kan + honor_ankou + s0.n_pung + s1.n_pung + s2.n_pung;

                    let hk = usize::from(head_kind);
                    let pair_fu = (u32::from(hk == round_wind_kind)
                        + u32::from(hk == seat_wind_kind)
                        + u32::from(hk >= 31))
                        * 2;

                    // Enumerate legal wait roles of `w` in this decomposition (`<= 4` distinct roles)
                    // Role 0: head (`head_kind == w`)
                    // Role 1: koutsu (`w` in concealed koutsu)
                    // Role 2: ryanmen shuntsu (`wait_fu = 0`)
                    // Role 3: kanchan/penchan shuntsu (`wait_fu = 2`)
                    let mut role_flags = [false; 4];
                    if hk == w {
                        role_flags[0] = true;
                    }
                    if w >= 27 {
                        if c14[w] == 3 {
                            role_flags[1] = true;
                        }
                    } else {
                        let ws = w / 9;
                        let wr = (w % 9) as u8;
                        let wp = pats[ws];
                        if (wp.pung_mask & (1u16 << wr)) != 0 {
                            role_flags[1] = true;
                        }
                        for st in 0..7u8 {
                            if wp.chow_count(usize::from(st)) > 0 && (st..=st + 2).contains(&wr) {
                                if wr == st + 1
                                    || (st == 0 && wr == 2)
                                    || (st == 6 && wr == 6)
                                {
                                    role_flags[3] = true;
                                } else {
                                    role_flags[2] = true;
                                }
                            }
                        }
                    }

                    for (role_id, &present) in role_flags.iter().enumerate() {
                        if !present {
                            continue;
                        }
                        let mut y_mask = base_yaku;
                        let mut y_han = base_han;

                        // Concealed triplets: only role 1 (winning on a suited koutsu by Ron) loses 1 ankou & halves triplet fu!
                        // (Note: honor Ron triplet loss was already accounted in `honor_ankou` / `honor_closed_fu`.)
                        let suited_ron_pung = !is_tsumo && role_id == 1 && w < 27;
                        let ankou = base_ankou - u8::from(suited_ron_pung);
                        if ankou == 3 {
                            y_mask |= 1u64 << 16; // sanankou
                            y_han += 2;
                        }

                        let is_pinfu = role_id == 2
                            && is_menzen
                            && n_meld == 0
                            && (s0.n_pung + s1.n_pung + s2.n_pung == 0)
                            && honor_pung_mask == 0
                            && pair_fu == 0;
                        if is_pinfu {
                            y_mask |= 1u64 << 4; // pinfu
                            y_han += 1;
                        }

                        if y_han == 0 {
                            continue; // Dora alone does not make a valid win!
                        }

                        let fu = if is_pinfu {
                            if is_tsumo { 20 } else { 30 }
                        } else {
                            let wait_fu = if role_id == 0 || role_id == 3 { 2 } else { 0 };
                            let ron_pung_deduct = if suited_ron_pung {
                                if w % 9 == 0 || w % 9 == 8 { 4 } else { 2 }
                            } else {
                                0
                            };
                            let mut raw_fu = 20
                                + if is_tsumo {
                                    2
                                } else if is_menzen {
                                    10
                                } else {
                                    0
                                }
                                + meld_base_fu
                                + honor_closed_fu
                                + suited_closed_pung_fu
                                - ron_pung_deduct
                                + pair_fu
                                + wait_fu;
                            if raw_fu == 20 && !is_tsumo {
                                raw_fu = 30; // Open pinfu-like Ron minimum 30 fu
                            }
                            raw_fu.div_ceil(10) * 10
                        };

                        let total_han = y_han + dora_han;
                        let pts = crate::score::calculate_score(
                            total_han.min(13),
                            fu as u8,
                            is_dealer,
                            is_tsumo,
                            0,
                            4,
                        )
                        .total;

                        if (pts, total_han, fu) > (best_pts, best_han, best_fu) {
                            best_pts = pts;
                            best_han = total_han;
                            best_fu = fu;
                            best_mask = y_mask;
                        }
                    }
                }
            }
        }
    }

    if best_mask == 0 {
        return FastScoreOutcome::default();
    }

    FastScoreOutcome {
        is_win: true,
        yakuman_mult: 0,
        han: best_han,
        fu: best_fu,
        yaku_mask_35: best_mask,
    }
}


impl MahjaxLuts {
    /// Exact 3-player Sanma ordinary-hand raw cost (`shanten + 1`), where `1m` (`counts[0]`)
    /// and `9m` (`counts[8]`) behave like honor tiles (triplets/pairs only, no sequences).
    #[inline]
    pub fn ordinary_cost_3p(&self, counts: &[u8; 34], codes: &[u32; 4], need: usize) -> i32 {
        let c0 = i32::from(counts[0]);
        let c8 = i32::from(counts[8]);
        let trip0 = (3 - c0).max(0);
        let trip8 = (3 - c8).max(0);
        let pair0 = (2 - c0).max(0);
        let pair8 = (2 - c8).max(0);

        let mut no = [[1_000i32; 5]; 4];
        let mut yes = [[1_000i32; 5]; 4];

        // Suit 0 (`1m`, `9m` only — at most 2 triplets or 1 triplet + 1 pair)
        no[0][0] = 0;
        no[0][1] = trip0.min(trip8);
        no[0][2] = trip0 + trip8;
        yes[0][0] = pair0.min(pair8);
        yes[0][1] = (trip0 + pair8).min(pair0 + trip8);

        for s in 1..4 {
            let row = &self.shanten_lut[codes[s] as usize];
            no[s][0] = 0;
            yes[s][0] = i32::from(row[4]);
            for m in 1..=need {
                no[s][m] = no[s][m - 1] + i32::from(row[m - 1]);
                yes[s][m] = yes[s][m - 1] + i32::from(row[4 + m]);
            }
        }

        let mut dp_no = [1_000i32; 5];
        let mut dp_yes = [1_000i32; 5];
        dp_no[0] = 0;
        for s in 0..4 {
            let mut next_no = [1_000i32; 5];
            let mut next_yes = [1_000i32; 5];
            for used in 0..=need {
                let base_no = dp_no[used];
                let base_yes = dp_yes[used];
                if base_no >= 1_000 && base_yes >= 1_000 {
                    continue;
                }
                for add in 0..=(need - used) {
                    let c_no = no[s][add];
                    let c_yes = yes[s][add];
                    let tot = used + add;
                    next_no[tot] = next_no[tot].min(base_no + c_no);
                    next_yes[tot] = next_yes[tot].min((base_yes + c_no).min(base_no + c_yes));
                }
            }
            dp_no = next_no;
            dp_yes = next_yes;
        }
        dp_yes[need]
    }

    /// Exact 3-player Sanma shanten (`-1..=8`) with `n_meld` (`0..=4`) fixed melds.
    #[inline]
    pub fn shanten_3p(&self, counts: &[u8; 34], codes: &[u32; 4], n_meld: usize) -> i8 {
        let need = 4usize.saturating_sub(n_meld);
        let mut best = self.ordinary_cost_3p(counts, codes, need);
        if n_meld == 0 {
            let mut kinds = 0i32;
            let mut pairs = 0i32;
            for (i, &n) in counts.iter().enumerate() {
                if (1..=7).contains(&i) {
                    continue;
                }
                if n > 0 {
                    kinds += 1;
                }
                if n >= 2 {
                    pairs += 1;
                }
            }
            let chiitoi = 7 - pairs + (7 - kinds).max(0);
            let mut o_kinds = 0i32;
            let mut o_pair = 0i32;
            for &idx in &YAOCHU_INDICES {
                let n = counts[idx];
                if n > 0 {
                    o_kinds += 1;
                }
                if n >= 2 {
                    o_pair = 1;
                }
            }
            let kokushi = 14 - o_kinds - o_pair;
            best = best.min(chiitoi.min(kokushi));
        }
        (best - 1) as i8
    }

    /// O(1) complete agari check (standard, closed Chiitoitsu, or closed Kokushi) on a `3*(4-n_meld)+2` hand.
    #[inline]
    pub fn is_agari(&self, counts: &[u8; 34], codes: &[u32; 4], n_meld: usize) -> bool {
        if self.is_standard_agari(counts, codes) {
            return true;
        }
        if n_meld == 0 {
            let mut pairs = 0u8;
            let mut chiitoi = true;
            for &c in counts.iter() {
                if c == 2 {
                    pairs += 1;
                } else if c != 0 {
                    chiitoi = false;
                    break;
                }
            }
            if chiitoi && pairs == 7 {
                return true;
            }
            let mut y_sum = 0u8;
            let mut y_all = true;
            for &k in &YAOCHU_INDICES {
                let c = counts[k];
                if c == 0 {
                    y_all = false;
                    break;
                }
                y_sum += c;
            }
            if y_all && y_sum == 14 {
                return true;
            }
        }
        false
    }

    /// O(1) tenpai check for 4P (`is_3p = false`) or 3P (`is_3p = true`) on a `3*(4-n_meld)+1` hand.
    #[inline]
    pub fn is_tenpai(
        &self,
        counts: &[u8; 34],
        codes: &[u32; 4],
        n_meld: usize,
        is_3p: bool,
    ) -> bool {
        let mask = if is_3p {
            self.wait_mask_34_3p(counts, codes, n_meld, counts)
        } else {
            self.wait_mask_34(counts, codes, n_meld, counts)
        };
        mask != 0
    }

    /// 3-player Sanma structural 34-bit `wait_mask`, excluding `2m..8m` (`SANMA_ABSENT_MASK34`).
    #[inline]
    pub fn wait_mask_34_3p(
        &self,
        counts: &[u8; 34],
        codes: &[u32; 4],
        n_meld: usize,
        owned: &[u8; 34],
    ) -> u64 {
        self.wait_mask_34(counts, codes, n_meld, owned) & !crate::bitpack::SANMA_ABSENT_MASK34
    }

    /// Exact post-riichi Ankan legality check (wait-set invariance + mentsu-structure preservation / no okuri-kan).
    ///
    /// `counts` and `codes` represent the 14-tile (`3*(4-n_meld)+2`) concealed hand AFTER drawing `drawn_t34`.
    pub fn can_post_riichi_ankan(
        &self,
        counts: &[u8; 34],
        codes: &[u32; 4],
        drawn_t34: u8,
        n_meld: usize,
        is_3p: bool,
    ) -> bool {
        self.can_post_riichi_ankan_with_full_counts(counts, codes, counts, drawn_t34, n_meld, is_3p)
    }

    /// Exact post-riichi Ankan legality check using full owned tile counts (`concealed + existing melds`)
    /// so that 4-copy tiles already locked inside prior Ankans/melds are excluded from phantom 5th-copy waits.
    ///
    /// `counts` and `codes` represent the concealed hand AFTER drawing `drawn_t34`; `full_counts`
    /// includes both `counts` and all tiles in existing melds (so `full_counts[drawn_t34] == 4`).
    pub fn can_post_riichi_ankan_with_full_counts(
        &self,
        counts: &[u8; 34],
        codes: &[u32; 4],
        full_counts: &[u8; 34],
        drawn_t34: u8,
        n_meld: usize,
        is_3p: bool,
    ) -> bool {
        let d = usize::from(drawn_t34);
        if d >= 34 || counts[d] != 4 || n_meld >= 4 {
            return false;
        }

        // Pre-ankan concealed hand (removing the newly drawn 4th copy); decrement full_counts[d]
        // so that waiting on `d` itself (with 3 copies in hand) is still detected and forbidden!
        let mut c_pre = *counts;
        c_pre[d] = 3;
        let mut codes_pre = *codes;
        codes_pre[(d / 9).min(3)] -= POW34[d];
        let mut full_pre = *full_counts;
        full_pre[d] = full_pre[d].saturating_sub(1);

        let w_pre = if is_3p {
            self.wait_mask_34_3p(&c_pre, &codes_pre, n_meld, &full_pre)
        } else {
            self.wait_mask_34(&c_pre, &codes_pre, n_meld, &full_pre)
        };
        if w_pre == 0 || (w_pre & (1u64 << d)) != 0 {
            return false;
        }

        // Post-ankan concealed hand (removing all 4 copies into a closed kan; full_counts keeps all 4 copies).
        let mut c_post = *counts;
        c_post[d] = 0;
        let mut codes_post = *codes;
        codes_post[(d / 9).min(3)] -= 4 * POW34[d];

        let w_post = if is_3p {
            self.wait_mask_34_3p(&c_post, &codes_post, n_meld + 1, full_counts)
        } else {
            self.wait_mask_34(&c_post, &codes_post, n_meld + 1, full_counts)
        };
        if w_pre != w_post {
            return false;
        }

        // Mentsu structure preservation (forbid okuri-kan):
        // Honors can only form a triplet (never a sequence); for suited tiles, every valid
        // winning decomposition of `c_pre + w` must consume `drawn_t34` as a triplet!
        if d < 27 {
            let suit = d / 9;
            let rank = (d % 9) as u8;
            let req_bit = 1u16 << rank;
            let mut rem = w_pre;
            while rem != 0 {
                let w = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let suit_code_w = if w / 9 == suit {
                    codes_pre[suit] + POW34[w]
                } else {
                    codes_pre[suit]
                };
                let pats = self.patterns_of(suit_code_w);
                if pats.is_empty() || pats.iter().any(|p| (p.pung_mask & req_bit) == 0) {
                    return false;
                }
            }
        }
        true
    }
}

/// Drop-in fast shanten from tile-type counts (`tehai_len_div3 = concealed_len / 3`, i.e., `4 - n_meld`).
#[inline]
pub fn calc_shanten_from_counts(tehai: &[u8; 34], tehai_len_div3: u8) -> i8 {
    let n_meld = 4usize.saturating_sub(usize::from(tehai_len_div3));
    let codes = encode34(tehai);
    luts().shanten(tehai, &codes, n_meld)
}

/// Drop-in fast 3P Sanma shanten from tile-type counts (`tehai_len_div3 = concealed_len / 3`).
#[inline]
pub fn calc_shanten_from_counts_3p(tehai: &[u8; 34], tehai_len_div3: u8) -> i8 {
    let n_meld = 4usize.saturating_sub(usize::from(tehai_len_div3));
    let codes = encode34(tehai);
    luts().shanten_3p(tehai, &codes, n_meld)
}

/// Fast 4P shanten from physical 136-tile IDs (`u32` slice).
pub fn calculate_shanten(hand_tiles: &[u32]) -> i32 {
    let mut counts = [0u8; 34];
    let mut total = 0usize;
    for &t in hand_tiles {
        let k = (t / 4) as usize;
        if k < 34 && counts[k] < 4 {
            counts[k] += 1;
            total += 1;
        }
    }
    i32::from(calc_shanten_from_counts(&counts, (total / 3).min(4) as u8))
}

/// Fast 3P Sanma shanten from physical 136-tile IDs (`u32` slice).
pub fn calculate_shanten_3p(hand_tiles: &[u32]) -> i32 {
    let mut counts = [0u8; 34];
    let mut total = 0usize;
    for &t in hand_tiles {
        let k = (t / 4) as usize;
        if k < 34 && counts[k] < 4 {
            counts[k] += 1;
            total += 1;
        }
    }
    i32::from(calc_shanten_from_counts_3p(&counts, (total / 3).min(4) as u8))
}

/// O(1)-LUT riichi candidate discards from a 14-tile (`3k+2`) hand in 136-tile IDs.
pub fn check_riichi_candidates(tiles_136: &[u8]) -> Vec<u32> {
    let mut counts = [0u8; 34];
    for &t in tiles_136 {
        let k = usize::from(t / 4);
        if k >= 34 || counts[k] >= 4 {
            return Vec::new();
        }
        counts[k] += 1;
    }
    let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
    if total > 14 || total % 3 != 2 {
        return Vec::new();
    }
    let n_meld = 4usize.saturating_sub(total / 3);
    let codes = encode34(&counts);
    let lut = luts();

    let mut kind_tenpai = [false; 34];
    for k in 0..34 {
        if counts[k] == 0 {
            continue;
        }
        let mut c_sub = counts;
        c_sub[k] -= 1;
        let mut codes_sub = codes;
        codes_sub[(k / 9).min(3)] -= POW34[k];
        kind_tenpai[k] = lut.wait_mask_34(&c_sub, &codes_sub, n_meld, &c_sub) != 0;
    }

    tiles_136
        .iter()
        .filter(|&&t| {
            let k = usize::from(t / 4);
            k < 34 && kind_tenpai[k]
        })
        .map(|&t| u32::from(t))
        .collect()
}

#[cfg(test)]
mod ankan_full_counts_tests {
    use super::*;

    #[test]
    fn post_riichi_ankan_with_full_counts_excludes_melded_fifth_copy_wait() {
        // Prior Ankan of 2m (kind 1), concealed 11 tiles after drawing 4th 1m (kind 0):
        // 1m x4, 3m x1, 456p (12,13,14), 789s (24,25,26).
        // True waits before & after kanning 1m are strictly {3m}; 2m is impossible (4 copies in Ankan).
        let mut counts = [0u8; 34];
        counts[0] = 4; // 1m
        counts[2] = 1; // 3m
        counts[12] = 1; // 4p
        counts[13] = 1; // 5p
        counts[14] = 1; // 6p
        counts[24] = 1; // 7s
        counts[25] = 1; // 8s
        counts[26] = 1; // 9s
        let codes = encode34(&counts);

        let mut full_counts = counts;
        full_counts[1] = 4; // all four 2m already in prior Ankan meld

        let lut = luts();
        assert!(
            !lut.can_post_riichi_ankan(&counts, &codes, 0, 1, false),
            "legacy concealed-only check treats missing 2m as a phantom wait"
        );
        assert!(
            lut.can_post_riichi_ankan_with_full_counts(&counts, &codes, &full_counts, 0, 1, false),
            "full-counts check must allow post-riichi Ankan of 1m when all four 2m are in existing meld"
        );
        // Without the 2m meld (e.g., existing meld was East wind 27 instead), 2m IS a real wait -> MUST reject!
        let mut full_counts_east_meld = counts;
        full_counts_east_meld[27] = 4;
        assert!(
            !lut.can_post_riichi_ankan_with_full_counts(
                &counts,
                &codes,
                &full_counts_east_meld,
                0,
                1,
                false
            ),
            "when 2m is a genuine wait, kanning 1m changes waits [2m,3m]->[3m] and MUST be rejected"
        );
    }
}
