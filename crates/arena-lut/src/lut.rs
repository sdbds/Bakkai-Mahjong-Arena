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
    for (s, slot) in c[..3].iter_mut().enumerate() {
        let base = s * 9;
        let mut acc = 0u32;
        for r in 0..9 {
            acc = acc * 5 + u32::from(counts[base + r].min(4));
        }
        *slot = acc;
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
            n_pung + chow_cnt.iter().sum::<u8>(),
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
        let rank =
            usize::from(self.hand_rank_blocks[w]) + (word & lower_mask).count_ones() as usize;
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

    /// Build a [`SingleSuitShantenCache`] for `(counts, codes, n_meld)` so subsequent single-tile
    /// add/remove shanten probes require only 1 `shanten_lut` lookup instead of 4 and O(1) chiitoi/kokushi updates.
    #[inline]
    pub fn shanten_cache(
        &self,
        counts: &[u8; 34],
        codes: &[u32; 4],
        n_meld: usize,
    ) -> SingleSuitShantenCache {
        SingleSuitShantenCache::new(self, counts, codes, n_meld)
    }

    /// Build a [`SingleSuitShantenCache3P`] for 3-player Sanma `(counts, codes, n_meld)` where
    /// `1m` (`counts[0]`) and `9m` (`counts[8]`) behave as isolated terminals (no sequences).
    #[inline]
    pub fn shanten_cache_3p(
        &self,
        counts: &[u8; 34],
        codes: &[u32; 4],
        n_meld: usize,
    ) -> SingleSuitShantenCache3P {
        SingleSuitShantenCache3P::new(self, counts, codes, n_meld)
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
            base_suit_ok[3] = !h_bad
                && ((suit_rem[3] == 0 && h_pairs == 0) || (suit_rem[3] == 2 && h_pairs == 1));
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
                for (r, &pow) in POW9.iter().enumerate() {
                    let k = start + r;
                    if owned[k] >= 4 || counts[k] >= 4 {
                        continue;
                    }
                    if self.is_valid_suit(codes[target_s] + pow) {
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

/// Leave-one-out 3-suit min-plus DP cache for bit-exact single-tile add/remove shanten queries.
/// Reduces random 17.4 MiB `shanten_lut` lookups from 4 -> 1 per probe and updates chiitoi/kokushi
/// in O(1), accelerating 1-step and 2-step ukeire lookahead by ~6–8x with zero approximation.
/// Opt-R5-5: Compact `i16` DP arrays (`208 B` vs `360 B`) + cached pair convolutions `p01`/`p23`
/// cut single-suit `with_tile_added`/`with_tile_removed` rebuilds from 6 -> 4 convolutions.
#[derive(Clone, Copy, Debug)]
pub struct SingleSuitShantenCache {
    no: [[i16; 5]; 4],
    yes: [[i16; 5]; 4],
    wo_no: [[i16; 5]; 4],
    wo_yes: [[i16; 5]; 4],
    p01_no: [i16; 5],
    p01_yes: [i16; 5],
    p23_no: [i16; 5],
    p23_yes: [i16; 5],
    need: u8,
    n_meld: u8,
    kinds: i8,
    pairs: i8,
    o_kinds: i8,
    o_pair_cnt: i8,
}

#[inline]
fn decode_suit_cost_row(row: &[i8; 9], need: usize) -> ([i16; 5], [i16; 5]) {
    let mut no = [0i16; 5];
    let mut yes = [0i16; 5];
    yes[0] = i16::from(row[4]);
    for m in 1..=need {
        no[m] = no[m - 1] + i16::from(row[m - 1]);
        yes[m] = yes[m - 1] + i16::from(row[4 + m]);
    }
    (no, yes)
}

#[inline]
fn convolve_suit_dp(
    a_no: &[i16; 5],
    a_yes: &[i16; 5],
    b_no: &[i16; 5],
    b_yes: &[i16; 5],
    need: usize,
) -> ([i16; 5], [i16; 5]) {
    let mut out_no = [1_000i16; 5];
    let mut out_yes = [1_000i16; 5];
    for u in 0..=need {
        let ano = a_no[u];
        let ayes = a_yes[u];
        for v in 0..=(need - u) {
            let bno = b_no[v];
            let byes = b_yes[v];
            let tot = u + v;
            out_no[tot] = out_no[tot].min(ano + bno);
            out_yes[tot] = out_yes[tot].min((ayes + bno).min(ano + byes));
        }
    }
    (out_no, out_yes)
}

impl SingleSuitShantenCache {
    #[inline]
    pub fn new(luts: &MahjaxLuts, counts: &[u8; 34], codes: &[u32; 4], n_meld: usize) -> Self {
        let need = 4usize.saturating_sub(n_meld);
        let mut no = [[0i16; 5]; 4];
        let mut yes = [[0i16; 5]; 4];
        for s in 0..4 {
            let (sno, syes) = decode_suit_cost_row(&luts.shanten_lut[codes[s] as usize], need);
            no[s] = sno;
            yes[s] = syes;
        }
        let (mut kinds, mut pairs, mut o_kinds, mut o_pair_cnt) = (0i8, 0i8, 0i8, 0i8);
        if n_meld == 0 {
            for &n in counts.iter() {
                if n > 0 {
                    kinds += 1;
                }
                if n >= 2 {
                    pairs += 1;
                }
            }
            for &idx in &YAOCHU_INDICES {
                let n = counts[idx];
                if n > 0 {
                    o_kinds += 1;
                }
                if n >= 2 {
                    o_pair_cnt += 1;
                }
            }
        }
        let mut cache = Self {
            no,
            yes,
            wo_no: [[0; 5]; 4],
            wo_yes: [[0; 5]; 4],
            p01_no: [0; 5],
            p01_yes: [0; 5],
            p23_no: [0; 5],
            p23_yes: [0; 5],
            need: need as u8,
            n_meld: n_meld as u8,
            kinds,
            pairs,
            o_kinds,
            o_pair_cnt,
        };
        cache.rebuild_wo();
        cache
    }

    #[inline]
    fn rebuild_wo(&mut self) {
        let need = usize::from(self.need);
        let (p01_no, p01_yes) =
            convolve_suit_dp(&self.no[0], &self.yes[0], &self.no[1], &self.yes[1], need);
        let (p23_no, p23_yes) =
            convolve_suit_dp(&self.no[2], &self.yes[2], &self.no[3], &self.yes[3], need);
        let (w0_no, w0_yes) = convolve_suit_dp(&self.no[1], &self.yes[1], &p23_no, &p23_yes, need);
        let (w1_no, w1_yes) = convolve_suit_dp(&self.no[0], &self.yes[0], &p23_no, &p23_yes, need);
        let (w2_no, w2_yes) = convolve_suit_dp(&p01_no, &p01_yes, &self.no[3], &self.yes[3], need);
        let (w3_no, w3_yes) = convolve_suit_dp(&p01_no, &p01_yes, &self.no[2], &self.yes[2], need);
        self.p01_no = p01_no;
        self.p01_yes = p01_yes;
        self.p23_no = p23_no;
        self.p23_yes = p23_yes;
        self.wo_no = [w0_no, w1_no, w2_no, w3_no];
        self.wo_yes = [w0_yes, w1_yes, w2_yes, w3_yes];
    }

    /// Incremental rebuild when only a single suit `s` changed: `wo[s]` and the opposite pair
    /// convolution (`p23` for `s < 2`, `p01` for `s >= 2`) stay exact -> 4 convolutions instead of 6.
    #[inline]
    fn rebuild_wo_for_suit(&mut self, s: usize) {
        let need = usize::from(self.need);
        if s < 2 {
            let (p01_no, p01_yes) =
                convolve_suit_dp(&self.no[0], &self.yes[0], &self.no[1], &self.yes[1], need);
            self.p01_no = p01_no;
            self.p01_yes = p01_yes;
            let other = 1 - s;
            let (wo_o_no, wo_o_yes) =
                convolve_suit_dp(&self.no[s], &self.yes[s], &self.p23_no, &self.p23_yes, need);
            self.wo_no[other] = wo_o_no;
            self.wo_yes[other] = wo_o_yes;
            let (w2_no, w2_yes) =
                convolve_suit_dp(&p01_no, &p01_yes, &self.no[3], &self.yes[3], need);
            let (w3_no, w3_yes) =
                convolve_suit_dp(&p01_no, &p01_yes, &self.no[2], &self.yes[2], need);
            self.wo_no[2] = w2_no;
            self.wo_yes[2] = w2_yes;
            self.wo_no[3] = w3_no;
            self.wo_yes[3] = w3_yes;
        } else {
            let (p23_no, p23_yes) =
                convolve_suit_dp(&self.no[2], &self.yes[2], &self.no[3], &self.yes[3], need);
            self.p23_no = p23_no;
            self.p23_yes = p23_yes;
            let other = 5 - s;
            let (wo_o_no, wo_o_yes) =
                convolve_suit_dp(&self.p01_no, &self.p01_yes, &self.no[s], &self.yes[s], need);
            self.wo_no[other] = wo_o_no;
            self.wo_yes[other] = wo_o_yes;
            let (w0_no, w0_yes) =
                convolve_suit_dp(&self.no[1], &self.yes[1], &p23_no, &p23_yes, need);
            let (w1_no, w1_yes) =
                convolve_suit_dp(&self.no[0], &self.yes[0], &p23_no, &p23_yes, need);
            self.wo_no[0] = w0_no;
            self.wo_yes[0] = w0_yes;
            self.wo_no[1] = w1_no;
            self.wo_yes[1] = w1_yes;
        }
    }

    #[inline]
    fn probe_suit_cost(&self, luts: &MahjaxLuts, s: usize, new_code: u32) -> i32 {
        let row = &luts.shanten_lut[new_code as usize];
        let wo_no = &self.wo_no[s];
        let wo_yes = &self.wo_yes[s];
        let need = usize::from(self.need);
        let mut c_no = 0i16;
        let mut c_yes = i16::from(row[4]);
        let mut best = (wo_yes[need] + c_no).min(wo_no[need] + c_yes);
        for add in 1..=need {
            c_no += i16::from(row[add - 1]);
            c_yes += i16::from(row[4 + add]);
            let used = need - add;
            let cand = (wo_yes[used] + c_no).min(wo_no[used] + c_yes);
            if cand < best {
                best = cand;
            }
        }
        i32::from(best)
    }

    /// Return a derived cache with 1 copy of `t` added (`counts_before`/`codes_before` are pre-add).
    #[inline]
    pub fn with_tile_added(
        &self,
        luts: &MahjaxLuts,
        counts_before: &[u8; 34],
        codes_before: &[u32; 4],
        t: usize,
    ) -> Self {
        let s = (t / 9).min(3);
        let new_code = codes_before[s] + POW34[t];
        let mut next = *self;
        let (sno, syes) =
            decode_suit_cost_row(&luts.shanten_lut[new_code as usize], usize::from(self.need));
        next.no[s] = sno;
        next.yes[s] = syes;
        next.rebuild_wo_for_suit(s);
        if self.n_meld == 0 {
            let c = counts_before[t];
            if c == 0 {
                next.kinds += 1;
            }
            if c == 1 {
                next.pairs += 1;
            }
            if (YAOCHU_MASK_34 & (1u64 << t)) != 0 {
                if c == 0 {
                    next.o_kinds += 1;
                }
                if c == 1 {
                    next.o_pair_cnt += 1;
                }
            }
        }
        next
    }

    /// Return a derived cache with 1 copy of `t` removed (`counts_before`/`codes_before` are pre-sub).
    #[inline]
    pub fn with_tile_removed(
        &self,
        luts: &MahjaxLuts,
        counts_before: &[u8; 34],
        codes_before: &[u32; 4],
        t: usize,
    ) -> Self {
        let s = (t / 9).min(3);
        let new_code = codes_before[s] - POW34[t];
        let mut next = *self;
        let (sno, syes) =
            decode_suit_cost_row(&luts.shanten_lut[new_code as usize], usize::from(self.need));
        next.no[s] = sno;
        next.yes[s] = syes;
        next.rebuild_wo_for_suit(s);
        if self.n_meld == 0 {
            let c = counts_before[t];
            if c == 1 {
                next.kinds -= 1;
            }
            if c == 2 {
                next.pairs -= 1;
            }
            if (YAOCHU_MASK_34 & (1u64 << t)) != 0 {
                if c == 1 {
                    next.o_kinds -= 1;
                }
                if c == 2 {
                    next.o_pair_cnt -= 1;
                }
            }
        }
        next
    }

    /// Exact shanten (`-1..=8`) after adding 1 copy of `t` (`counts_before[t] < 4`).
    #[inline]
    pub fn shanten_after_add(
        &self,
        luts: &MahjaxLuts,
        counts_before: &[u8; 34],
        codes_before: &[u32; 4],
        t: usize,
    ) -> i8 {
        let s = (t / 9).min(3);
        let mut best = self.probe_suit_cost(luts, s, codes_before[s] + POW34[t]);
        if self.n_meld == 0 {
            let c = counts_before[t];
            let kinds = i32::from(self.kinds) + i32::from(c == 0);
            let pairs = i32::from(self.pairs) + i32::from(c == 1);
            let chiitoi = 7 - pairs + (7 - kinds).max(0);
            let (ok, op) = if (YAOCHU_MASK_34 & (1u64 << t)) != 0 {
                (
                    i32::from(self.o_kinds) + i32::from(c == 0),
                    i32::from(self.o_pair_cnt > 0 || c == 1),
                )
            } else {
                (i32::from(self.o_kinds), i32::from(self.o_pair_cnt > 0))
            };
            let kokushi = 14 - ok - op;
            best = best.min(chiitoi.min(kokushi));
        }
        (best - 1) as i8
    }

    /// Exact shanten (`-1..=8`) after removing 1 copy of `t` (`counts_before[t] >= 1`).
    #[inline]
    pub fn shanten_after_sub(
        &self,
        luts: &MahjaxLuts,
        counts_before: &[u8; 34],
        codes_before: &[u32; 4],
        t: usize,
    ) -> i8 {
        let s = (t / 9).min(3);
        let mut best = self.probe_suit_cost(luts, s, codes_before[s] - POW34[t]);
        if self.n_meld == 0 {
            let c = counts_before[t];
            let kinds = i32::from(self.kinds) - i32::from(c == 1);
            let pairs = i32::from(self.pairs) - i32::from(c == 2);
            let chiitoi = 7 - pairs + (7 - kinds).max(0);
            let (ok, op) = if (YAOCHU_MASK_34 & (1u64 << t)) != 0 {
                (
                    i32::from(self.o_kinds) - i32::from(c == 1),
                    i32::from(i32::from(self.o_pair_cnt) - i32::from(c == 2) > 0),
                )
            } else {
                (i32::from(self.o_kinds), i32::from(self.o_pair_cnt > 0))
            };
            let kokushi = 14 - ok - op;
            best = best.min(chiitoi.min(kokushi));
        }
        (best - 1) as i8
    }

    /// Exact shanten (`-1..=8`) after removing 1 copy of `ta` (`counts_before[ta] >= 1`)
    /// and adding 1 copy of `tb` (`counts_before[tb] < 4`, `ta != tb`).
    /// Uses 1 LUT lookup when `ta` and `tb` share a suit, or 2 LUT lookups + 2-suit DP otherwise,
    /// plus O(1) chiitoi/kokushi deltas (zero 34-tile scans).
    #[inline]
    pub fn shanten_after_swap(
        &self,
        luts: &MahjaxLuts,
        counts_before: &[u8; 34],
        codes_before: &[u32; 4],
        ta: usize,
        tb: usize,
    ) -> i8 {
        debug_assert_ne!(ta, tb);
        let sa = (ta / 9).min(3);
        let sb = (tb / 9).min(3);
        let mut best = if sa == sb {
            let new_code = codes_before[sa] - POW34[ta] + POW34[tb];
            self.probe_suit_cost(luts, sa, new_code)
        } else {
            let need = usize::from(self.need);
            let code_a = codes_before[sa] - POW34[ta];
            let code_b = codes_before[sb] + POW34[tb];
            let (a_no, a_yes) = decode_suit_cost_row(&luts.shanten_lut[code_a as usize], need);
            let (b_no, b_yes) = decode_suit_cost_row(&luts.shanten_lut[code_b as usize], need);
            let (ab_no, ab_yes) = convolve_suit_dp(&a_no, &a_yes, &b_no, &b_yes, need);
            // Reuse cached `p01` / `p23` when the two unchanged suits form `(0,1)` or `(2,3)`!
            let (u_no, u_yes) = if sa < 2 && sb < 2 {
                (self.p23_no, self.p23_yes)
            } else if sa >= 2 && sb >= 2 {
                (self.p01_no, self.p01_yes)
            } else {
                let mut u1 = 0usize;
                while u1 == sa || u1 == sb {
                    u1 += 1;
                }
                let mut u2 = u1 + 1;
                while u2 == sa || u2 == sb {
                    u2 += 1;
                }
                convolve_suit_dp(
                    &self.no[u1],
                    &self.yes[u1],
                    &self.no[u2],
                    &self.yes[u2],
                    need,
                )
            };
            let mut m_best = 1_000i16;
            for k in 0..=need {
                let r = need - k;
                let c1 = ab_yes[k] + u_no[r];
                let c2 = ab_no[k] + u_yes[r];
                m_best = m_best.min(c1.min(c2));
            }
            i32::from(m_best)
        };
        if self.n_meld == 0 {
            let ca = counts_before[ta];
            let cb = counts_before[tb];
            let kinds = i32::from(self.kinds) - i32::from(ca == 1) + i32::from(cb == 0);
            let pairs = i32::from(self.pairs) - i32::from(ca == 2) + i32::from(cb == 1);
            let chiitoi = 7 - pairs + (7 - kinds).max(0);
            let ya = (YAOCHU_MASK_34 & (1u64 << ta)) != 0;
            let yb = (YAOCHU_MASK_34 & (1u64 << tb)) != 0;
            let ok = i32::from(self.o_kinds) - i32::from(ya && ca == 1) + i32::from(yb && cb == 0);
            let op_cnt =
                i32::from(self.o_pair_cnt) - i32::from(ya && ca == 2) + i32::from(yb && cb == 1);
            let kokushi = 14 - ok - i32::from(op_cnt > 0);
            best = best.min(chiitoi.min(kokushi));
        }
        (best - 1) as i8
    }

    /// Return a derived cache after removing 1 copy of `ta` and adding 1 copy of `tb` (`ta != tb`).
    /// `counts_before`/`codes_before` are pre-swap.
    #[inline]
    pub fn with_swap(
        &self,
        luts: &MahjaxLuts,
        counts_before: &[u8; 34],
        codes_before: &[u32; 4],
        ta: usize,
        tb: usize,
    ) -> Self {
        debug_assert_ne!(ta, tb);
        let sa = (ta / 9).min(3);
        let sb = (tb / 9).min(3);
        let need = usize::from(self.need);
        let mut next = *self;
        if sa == sb {
            let new_code = codes_before[sa] - POW34[ta] + POW34[tb];
            let (sno, syes) = decode_suit_cost_row(&luts.shanten_lut[new_code as usize], need);
            next.no[sa] = sno;
            next.yes[sa] = syes;
            next.rebuild_wo_for_suit(sa);
        } else {
            let code_a = codes_before[sa] - POW34[ta];
            let code_b = codes_before[sb] + POW34[tb];
            let (ano, ayes) = decode_suit_cost_row(&luts.shanten_lut[code_a as usize], need);
            let (bno, byes) = decode_suit_cost_row(&luts.shanten_lut[code_b as usize], need);
            next.no[sa] = ano;
            next.yes[sa] = ayes;
            next.no[sb] = bno;
            next.yes[sb] = byes;
            next.rebuild_wo();
        }
        if self.n_meld == 0 {
            let ca = counts_before[ta];
            let cb = counts_before[tb];
            next.kinds = self.kinds - i8::from(ca == 1) + i8::from(cb == 0);
            next.pairs = self.pairs - i8::from(ca == 2) + i8::from(cb == 1);
            let ya = (YAOCHU_MASK_34 & (1u64 << ta)) != 0;
            let yb = (YAOCHU_MASK_34 & (1u64 << tb)) != 0;
            next.o_kinds = self.o_kinds - i8::from(ya && ca == 1) + i8::from(yb && cb == 0);
            next.o_pair_cnt = self.o_pair_cnt - i8::from(ya && ca == 2) + i8::from(yb && cb == 1);
        }
        next
    }
}

#[inline]
fn decode_manzu_terminals_3p(c0: u8, c8: u8) -> ([i16; 5], [i16; 5]) {
    let c0 = i16::from(c0);
    let c8 = i16::from(c8);
    let trip0 = (3 - c0).max(0);
    let trip8 = (3 - c8).max(0);
    let pair0 = (2 - c0).max(0);
    let pair8 = (2 - c8).max(0);
    let no = [0, trip0.min(trip8), trip0 + trip8, 1_000, 1_000];
    let yes = [
        pair0.min(pair8),
        (trip0 + pair8).min(pair0 + trip8),
        1_000,
        1_000,
        1_000,
    ];
    (no, yes)
}

/// 3-player Sanma counterpart of [`SingleSuitShantenCache`].
///
/// Treats suit 0 (`1m` = `counts[0]`, `9m` = `counts[8]`) as isolated terminals with exact
/// closed-form DP matching [`MahjaxLuts::ordinary_cost_3p`], while reusing `shanten_lut` for
/// Pinzu (`9..18`), Souzu (`18..27`), and Honors (`27..34`).
#[derive(Clone, Copy, Debug)]
pub struct SingleSuitShantenCache3P {
    no: [[i16; 5]; 4],
    yes: [[i16; 5]; 4],
    wo_no: [[i16; 5]; 4],
    wo_yes: [[i16; 5]; 4],
    p01_no: [i16; 5],
    p01_yes: [i16; 5],
    p23_no: [i16; 5],
    p23_yes: [i16; 5],
    need: u8,
    n_meld: u8,
    kinds: i8,
    pairs: i8,
    o_kinds: i8,
    o_pair_cnt: i8,
}

impl SingleSuitShantenCache3P {
    #[inline]
    pub fn new(luts: &MahjaxLuts, counts: &[u8; 34], codes: &[u32; 4], n_meld: usize) -> Self {
        let need = 4usize.saturating_sub(n_meld);
        let mut no = [[0i16; 5]; 4];
        let mut yes = [[0i16; 5]; 4];
        let (m_no, m_yes) = decode_manzu_terminals_3p(counts[0], counts[8]);
        no[0] = m_no;
        yes[0] = m_yes;
        for s in 1..4 {
            let (sno, syes) = decode_suit_cost_row(&luts.shanten_lut[codes[s] as usize], need);
            no[s] = sno;
            yes[s] = syes;
        }
        let (mut kinds, mut pairs, mut o_kinds, mut o_pair_cnt) = (0i8, 0i8, 0i8, 0i8);
        if n_meld == 0 {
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
            for &idx in &YAOCHU_INDICES {
                let n = counts[idx];
                if n > 0 {
                    o_kinds += 1;
                }
                if n >= 2 {
                    o_pair_cnt += 1;
                }
            }
        }
        let mut cache = Self {
            no,
            yes,
            wo_no: [[0; 5]; 4],
            wo_yes: [[0; 5]; 4],
            p01_no: [0; 5],
            p01_yes: [0; 5],
            p23_no: [0; 5],
            p23_yes: [0; 5],
            need: need as u8,
            n_meld: n_meld as u8,
            kinds,
            pairs,
            o_kinds,
            o_pair_cnt,
        };
        cache.rebuild_wo();
        cache
    }

    #[inline]
    fn rebuild_wo(&mut self) {
        let need = usize::from(self.need);
        let (p01_no, p01_yes) =
            convolve_suit_dp(&self.no[0], &self.yes[0], &self.no[1], &self.yes[1], need);
        let (p23_no, p23_yes) =
            convolve_suit_dp(&self.no[2], &self.yes[2], &self.no[3], &self.yes[3], need);
        let (w0_no, w0_yes) = convolve_suit_dp(&self.no[1], &self.yes[1], &p23_no, &p23_yes, need);
        let (w1_no, w1_yes) = convolve_suit_dp(&self.no[0], &self.yes[0], &p23_no, &p23_yes, need);
        let (w2_no, w2_yes) = convolve_suit_dp(&p01_no, &p01_yes, &self.no[3], &self.yes[3], need);
        let (w3_no, w3_yes) = convolve_suit_dp(&p01_no, &p01_yes, &self.no[2], &self.yes[2], need);
        self.p01_no = p01_no;
        self.p01_yes = p01_yes;
        self.p23_no = p23_no;
        self.p23_yes = p23_yes;
        self.wo_no = [w0_no, w1_no, w2_no, w3_no];
        self.wo_yes = [w0_yes, w1_yes, w2_yes, w3_yes];
    }

    #[inline]
    fn rebuild_wo_for_suit(&mut self, s: usize) {
        let need = usize::from(self.need);
        if s < 2 {
            let (p01_no, p01_yes) =
                convolve_suit_dp(&self.no[0], &self.yes[0], &self.no[1], &self.yes[1], need);
            self.p01_no = p01_no;
            self.p01_yes = p01_yes;
            let other = 1 - s;
            let (wo_o_no, wo_o_yes) =
                convolve_suit_dp(&self.no[s], &self.yes[s], &self.p23_no, &self.p23_yes, need);
            self.wo_no[other] = wo_o_no;
            self.wo_yes[other] = wo_o_yes;
            let (w2_no, w2_yes) =
                convolve_suit_dp(&p01_no, &p01_yes, &self.no[3], &self.yes[3], need);
            let (w3_no, w3_yes) =
                convolve_suit_dp(&p01_no, &p01_yes, &self.no[2], &self.yes[2], need);
            self.wo_no[2] = w2_no;
            self.wo_yes[2] = w2_yes;
            self.wo_no[3] = w3_no;
            self.wo_yes[3] = w3_yes;
        } else {
            let (p23_no, p23_yes) =
                convolve_suit_dp(&self.no[2], &self.yes[2], &self.no[3], &self.yes[3], need);
            self.p23_no = p23_no;
            self.p23_yes = p23_yes;
            let other = 5 - s;
            let (wo_o_no, wo_o_yes) =
                convolve_suit_dp(&self.p01_no, &self.p01_yes, &self.no[s], &self.yes[s], need);
            self.wo_no[other] = wo_o_no;
            self.wo_yes[other] = wo_o_yes;
            let (w0_no, w0_yes) =
                convolve_suit_dp(&self.no[1], &self.yes[1], &p23_no, &p23_yes, need);
            let (w1_no, w1_yes) =
                convolve_suit_dp(&self.no[0], &self.yes[0], &p23_no, &p23_yes, need);
            self.wo_no[0] = w0_no;
            self.wo_yes[0] = w0_yes;
            self.wo_no[1] = w1_no;
            self.wo_yes[1] = w1_yes;
        }
    }

    #[inline]
    fn probe_suit_cost_lut(&self, luts: &MahjaxLuts, s: usize, new_code: u32) -> i32 {
        let row = &luts.shanten_lut[new_code as usize];
        let wo_no = &self.wo_no[s];
        let wo_yes = &self.wo_yes[s];
        let need = usize::from(self.need);
        let mut c_no = 0i16;
        let mut c_yes = i16::from(row[4]);
        let mut best = (wo_yes[need] + c_no).min(wo_no[need] + c_yes);
        for add in 1..=need {
            c_no += i16::from(row[add - 1]);
            c_yes += i16::from(row[4 + add]);
            let used = need - add;
            let cand = (wo_yes[used] + c_no).min(wo_no[used] + c_yes);
            if cand < best {
                best = cand;
            }
        }
        i32::from(best)
    }

    #[inline]
    fn probe_manzu_cost(&self, c0: u8, c8: u8) -> i32 {
        let (m_no, m_yes) = decode_manzu_terminals_3p(c0, c8);
        let wo_no = &self.wo_no[0];
        let wo_yes = &self.wo_yes[0];
        let need = usize::from(self.need);
        let mut best = 1_000i16;
        for add in 0..=need.min(2) {
            let used = need - add;
            best = best.min((wo_yes[used] + m_no[add]).min(wo_no[used] + m_yes[add]));
        }
        i32::from(best)
    }

    /// Return a derived 3P cache with 1 copy of `t` added (`counts_before`/`codes_before` are pre-add).
    #[inline]
    pub fn with_tile_added(
        &self,
        luts: &MahjaxLuts,
        counts_before: &[u8; 34],
        codes_before: &[u32; 4],
        t: usize,
    ) -> Self {
        debug_assert!(!(1..=7).contains(&t));
        let s = (t / 9).min(3);
        let mut next = *self;
        let (sno, syes) = if s == 0 {
            let c0 = counts_before[0] + u8::from(t == 0);
            let c8 = counts_before[8] + u8::from(t == 8);
            decode_manzu_terminals_3p(c0, c8)
        } else {
            let new_code = codes_before[s] + POW34[t];
            decode_suit_cost_row(&luts.shanten_lut[new_code as usize], usize::from(self.need))
        };
        next.no[s] = sno;
        next.yes[s] = syes;
        next.rebuild_wo_for_suit(s);
        if self.n_meld == 0 {
            let c = counts_before[t];
            if c == 0 {
                next.kinds += 1;
            }
            if c == 1 {
                next.pairs += 1;
            }
            if (YAOCHU_MASK_34 & (1u64 << t)) != 0 {
                if c == 0 {
                    next.o_kinds += 1;
                }
                if c == 1 {
                    next.o_pair_cnt += 1;
                }
            }
        }
        next
    }

    /// Return a derived 3P cache with 1 copy of `t` removed (`counts_before`/`codes_before` are pre-sub).
    #[inline]
    pub fn with_tile_removed(
        &self,
        luts: &MahjaxLuts,
        counts_before: &[u8; 34],
        codes_before: &[u32; 4],
        t: usize,
    ) -> Self {
        debug_assert!(!(1..=7).contains(&t));
        let s = (t / 9).min(3);
        let mut next = *self;
        let (sno, syes) = if s == 0 {
            let c0 = counts_before[0] - u8::from(t == 0);
            let c8 = counts_before[8] - u8::from(t == 8);
            decode_manzu_terminals_3p(c0, c8)
        } else {
            let new_code = codes_before[s] - POW34[t];
            decode_suit_cost_row(&luts.shanten_lut[new_code as usize], usize::from(self.need))
        };
        next.no[s] = sno;
        next.yes[s] = syes;
        next.rebuild_wo_for_suit(s);
        if self.n_meld == 0 {
            let c = counts_before[t];
            if c == 1 {
                next.kinds -= 1;
            }
            if c == 2 {
                next.pairs -= 1;
            }
            if (YAOCHU_MASK_34 & (1u64 << t)) != 0 {
                if c == 1 {
                    next.o_kinds -= 1;
                }
                if c == 2 {
                    next.o_pair_cnt -= 1;
                }
            }
        }
        next
    }

    /// Exact 3P shanten (`-1..=8`) after adding 1 copy of `t` (`counts_before[t] < 4`, `t` not in `1..=7`).
    #[inline]
    pub fn shanten_after_add(
        &self,
        luts: &MahjaxLuts,
        counts_before: &[u8; 34],
        codes_before: &[u32; 4],
        t: usize,
    ) -> i8 {
        debug_assert!(!(1..=7).contains(&t));
        let s = (t / 9).min(3);
        let mut best = if s == 0 {
            let c0 = counts_before[0] + u8::from(t == 0);
            let c8 = counts_before[8] + u8::from(t == 8);
            self.probe_manzu_cost(c0, c8)
        } else {
            self.probe_suit_cost_lut(luts, s, codes_before[s] + POW34[t])
        };
        if self.n_meld == 0 {
            let c = counts_before[t];
            let kinds = i32::from(self.kinds) + i32::from(c == 0);
            let pairs = i32::from(self.pairs) + i32::from(c == 1);
            let chiitoi = 7 - pairs + (7 - kinds).max(0);
            let (ok, op) = if (YAOCHU_MASK_34 & (1u64 << t)) != 0 {
                (
                    i32::from(self.o_kinds) + i32::from(c == 0),
                    i32::from(self.o_pair_cnt > 0 || c == 1),
                )
            } else {
                (i32::from(self.o_kinds), i32::from(self.o_pair_cnt > 0))
            };
            let kokushi = 14 - ok - op;
            best = best.min(chiitoi.min(kokushi));
        }
        (best - 1) as i8
    }

    /// Exact 3P shanten (`-1..=8`) after removing 1 copy of `t` (`counts_before[t] >= 1`, `t` not in `1..=7`).
    #[inline]
    pub fn shanten_after_sub(
        &self,
        luts: &MahjaxLuts,
        counts_before: &[u8; 34],
        codes_before: &[u32; 4],
        t: usize,
    ) -> i8 {
        debug_assert!(!(1..=7).contains(&t));
        let s = (t / 9).min(3);
        let mut best = if s == 0 {
            let c0 = counts_before[0] - u8::from(t == 0);
            let c8 = counts_before[8] - u8::from(t == 8);
            self.probe_manzu_cost(c0, c8)
        } else {
            self.probe_suit_cost_lut(luts, s, codes_before[s] - POW34[t])
        };
        if self.n_meld == 0 {
            let c = counts_before[t];
            let kinds = i32::from(self.kinds) - i32::from(c == 1);
            let pairs = i32::from(self.pairs) - i32::from(c == 2);
            let chiitoi = 7 - pairs + (7 - kinds).max(0);
            let (ok, op) = if (YAOCHU_MASK_34 & (1u64 << t)) != 0 {
                (
                    i32::from(self.o_kinds) - i32::from(c == 1),
                    i32::from(i32::from(self.o_pair_cnt) - i32::from(c == 2) > 0),
                )
            } else {
                (i32::from(self.o_kinds), i32::from(self.o_pair_cnt > 0))
            };
            let kokushi = 14 - ok - op;
            best = best.min(chiitoi.min(kokushi));
        }
        (best - 1) as i8
    }

    /// Exact 3P shanten (`-1..=8`) after removing 1 copy of `ta` and adding 1 copy of `tb` (`ta != tb`).
    #[inline]
    pub fn shanten_after_swap(
        &self,
        luts: &MahjaxLuts,
        counts_before: &[u8; 34],
        codes_before: &[u32; 4],
        ta: usize,
        tb: usize,
    ) -> i8 {
        debug_assert_ne!(ta, tb);
        debug_assert!(!(1..=7).contains(&ta));
        debug_assert!(!(1..=7).contains(&tb));
        let sa = (ta / 9).min(3);
        let sb = (tb / 9).min(3);
        let mut best = if sa == sb {
            if sa == 0 {
                let c0 = counts_before[0] - u8::from(ta == 0) + u8::from(tb == 0);
                let c8 = counts_before[8] - u8::from(ta == 8) + u8::from(tb == 8);
                self.probe_manzu_cost(c0, c8)
            } else {
                let new_code = codes_before[sa] - POW34[ta] + POW34[tb];
                self.probe_suit_cost_lut(luts, sa, new_code)
            }
        } else {
            let need = usize::from(self.need);
            let (a_no, a_yes) = if sa == 0 {
                let c0 = counts_before[0] - u8::from(ta == 0);
                let c8 = counts_before[8] - u8::from(ta == 8);
                decode_manzu_terminals_3p(c0, c8)
            } else {
                decode_suit_cost_row(
                    &luts.shanten_lut[(codes_before[sa] - POW34[ta]) as usize],
                    need,
                )
            };
            let (b_no, b_yes) = if sb == 0 {
                let c0 = counts_before[0] + u8::from(tb == 0);
                let c8 = counts_before[8] + u8::from(tb == 8);
                decode_manzu_terminals_3p(c0, c8)
            } else {
                decode_suit_cost_row(
                    &luts.shanten_lut[(codes_before[sb] + POW34[tb]) as usize],
                    need,
                )
            };
            let (ab_no, ab_yes) = convolve_suit_dp(&a_no, &a_yes, &b_no, &b_yes, need);
            let (u_no, u_yes) = if sa < 2 && sb < 2 {
                (self.p23_no, self.p23_yes)
            } else if sa >= 2 && sb >= 2 {
                (self.p01_no, self.p01_yes)
            } else {
                let mut u1 = 0usize;
                while u1 == sa || u1 == sb {
                    u1 += 1;
                }
                let mut u2 = u1 + 1;
                while u2 == sa || u2 == sb {
                    u2 += 1;
                }
                convolve_suit_dp(
                    &self.no[u1],
                    &self.yes[u1],
                    &self.no[u2],
                    &self.yes[u2],
                    need,
                )
            };
            let mut m_best = 1_000i16;
            for k in 0..=need {
                let r = need - k;
                let c1 = ab_yes[k] + u_no[r];
                let c2 = ab_no[k] + u_yes[r];
                m_best = m_best.min(c1.min(c2));
            }
            i32::from(m_best)
        };
        if self.n_meld == 0 {
            let ca = counts_before[ta];
            let cb = counts_before[tb];
            let kinds = i32::from(self.kinds) - i32::from(ca == 1) + i32::from(cb == 0);
            let pairs = i32::from(self.pairs) - i32::from(ca == 2) + i32::from(cb == 1);
            let chiitoi = 7 - pairs + (7 - kinds).max(0);
            let ya = (YAOCHU_MASK_34 & (1u64 << ta)) != 0;
            let yb = (YAOCHU_MASK_34 & (1u64 << tb)) != 0;
            let ok = i32::from(self.o_kinds) - i32::from(ya && ca == 1) + i32::from(yb && cb == 0);
            let op_cnt =
                i32::from(self.o_pair_cnt) - i32::from(ya && ca == 2) + i32::from(yb && cb == 1);
            let kokushi = 14 - ok - i32::from(op_cnt > 0);
            best = best.min(chiitoi.min(kokushi));
        }
        (best - 1) as i8
    }

    /// Return a derived 3P cache after removing 1 copy of `ta` and adding 1 copy of `tb` (`ta != tb`).
    #[inline]
    pub fn with_swap(
        &self,
        luts: &MahjaxLuts,
        counts_before: &[u8; 34],
        codes_before: &[u32; 4],
        ta: usize,
        tb: usize,
    ) -> Self {
        debug_assert_ne!(ta, tb);
        debug_assert!(!(1..=7).contains(&ta));
        debug_assert!(!(1..=7).contains(&tb));
        let sa = (ta / 9).min(3);
        let sb = (tb / 9).min(3);
        let need = usize::from(self.need);
        let mut next = *self;
        if sa == sb {
            let (sno, syes) = if sa == 0 {
                let c0 = counts_before[0] - u8::from(ta == 0) + u8::from(tb == 0);
                let c8 = counts_before[8] - u8::from(ta == 8) + u8::from(tb == 8);
                decode_manzu_terminals_3p(c0, c8)
            } else {
                let new_code = codes_before[sa] - POW34[ta] + POW34[tb];
                decode_suit_cost_row(&luts.shanten_lut[new_code as usize], need)
            };
            next.no[sa] = sno;
            next.yes[sa] = syes;
            next.rebuild_wo_for_suit(sa);
        } else {
            let (ano, ayes) = if sa == 0 {
                let c0 = counts_before[0] - u8::from(ta == 0);
                let c8 = counts_before[8] - u8::from(ta == 8);
                decode_manzu_terminals_3p(c0, c8)
            } else {
                decode_suit_cost_row(
                    &luts.shanten_lut[(codes_before[sa] - POW34[ta]) as usize],
                    need,
                )
            };
            let (bno, byes) = if sb == 0 {
                let c0 = counts_before[0] + u8::from(tb == 0);
                let c8 = counts_before[8] + u8::from(tb == 8);
                decode_manzu_terminals_3p(c0, c8)
            } else {
                decode_suit_cost_row(
                    &luts.shanten_lut[(codes_before[sb] + POW34[tb]) as usize],
                    need,
                )
            };
            next.no[sa] = ano;
            next.yes[sa] = ayes;
            next.no[sb] = bno;
            next.yes[sb] = byes;
            next.rebuild_wo();
        }
        if self.n_meld == 0 {
            let ca = counts_before[ta];
            let cb = counts_before[tb];
            next.kinds = self.kinds - i8::from(ca == 1) + i8::from(cb == 0);
            next.pairs = self.pairs - i8::from(ca == 2) + i8::from(cb == 1);
            let ya = (YAOCHU_MASK_34 & (1u64 << ta)) != 0;
            let yb = (YAOCHU_MASK_34 & (1u64 << tb)) != 0;
            next.o_kinds = self.o_kinds - i8::from(ya && ca == 1) + i8::from(yb && cb == 0);
            next.o_pair_cnt = self.o_pair_cnt - i8::from(ya && ca == 2) + i8::from(yb && cb == 1);
        }
        next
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
    // R5-P2-3 fix: guard against `win_kind >= 34` or 5th-copy base-5 overflow (`counts13[w] >= 4`).
    if w >= 34 || counts13[w] >= 4 {
        return [false; 7];
    }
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
#[expect(
    clippy::too_many_arguments,
    reason = "preserve the public scorer signature for callers with cached base-5 hand codes"
)]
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
    fast_score_14_with_double_wind(
        luts,
        counts13,
        codes13,
        concealed_reds,
        concealed_has_red5s,
        melds,
        win_kind,
        win_is_red,
        dora_per_kind,
        is_tsumo,
        riichi,
        double_riichi,
        player_wind,
        round_wind,
        true,
    )
}

/// Variant of [`fast_score_14`] where `double_wind_4fu` selects standard (`true`, 4 fu) vs
/// M-League (`false`, 2 fu) for a double-wind pair (e.g. East pair for East seat in East round).
#[expect(
    clippy::too_many_arguments,
    reason = "mirror fast_score_14 plus the double-wind pair override"
)]
pub fn fast_score_14_with_double_wind(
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
    double_wind_4fu: bool,
) -> FastScoreOutcome {
    fast_score_14_with_bonus(
        luts,
        counts13,
        codes13,
        concealed_reds,
        concealed_has_red5s,
        melds,
        win_kind,
        win_is_red,
        dora_per_kind,
        is_tsumo,
        riichi,
        double_riichi,
        player_wind,
        round_wind,
        double_wind_4fu,
        0,
        0,
    )
}

/// Variant of [`fast_score_14`] accepting situational yaku han (`extra_yaku_han`, e.g. Ippatsu,
/// Houtei, Haitei, Rinshan, Chankan — valid as standalone yaku!) and extra dora han
/// (`extra_dora_han`, e.g. particle-sampled Ura Dora) BEFORE decomposition optimization.
#[expect(
    clippy::too_many_arguments,
    reason = "extend the cached scoring API with separate situational yaku and dora inputs"
)]
pub fn fast_score_14_with_bonus(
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
    double_wind_4fu: bool,
    extra_yaku_han: u8,
    extra_dora_han: u8,
) -> FastScoreOutcome {
    fast_score_14_with_bonus_np(
        luts,
        counts13,
        codes13,
        concealed_reds,
        concealed_has_red5s,
        melds,
        win_kind,
        win_is_red,
        dora_per_kind,
        is_tsumo,
        riichi,
        double_riichi,
        player_wind,
        round_wind,
        double_wind_4fu,
        extra_yaku_han,
        extra_dora_han,
        4,
    )
}

/// 3-player Sanma variant of [`fast_score_14_with_bonus`] applying exact 3P tsumo-loss (`num_players = 3`)
/// during decomposition optimization and folding `kita_count * (1 + dora_per_kind[30])` into dora han
/// (never satisfying the 1-yaku requirement).
#[expect(
    clippy::too_many_arguments,
    reason = "mirror fast_score_14_with_bonus with Sanma kita_count parameter"
)]
pub fn fast_score_14_3p(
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
    double_wind_4fu: bool,
    extra_yaku_han: u8,
    extra_dora_han: u8,
    kita_count: u8,
) -> FastScoreOutcome {
    if win_kind >= 34 || (1..=7).contains(&win_kind) {
        return FastScoreOutcome::default();
    }
    let meld_norths: u8 = melds
        .iter()
        .filter(|m| m.tile_kind == 30)
        .map(|m| match m.kind {
            1 => 3u8,
            2..=4 => 4u8,
            _ => 0u8,
        })
        .fold(0u8, u8::saturating_add);
    let total_norths = counts13[30]
        .saturating_add(u8::from(win_kind == 30))
        .saturating_add(meld_norths)
        .saturating_add(kita_count);
    if total_norths > 4 {
        return FastScoreOutcome::default();
    }
    let kita_dora = kita_count.saturating_mul(1u8.saturating_add(dora_per_kind[30]));
    fast_score_14_with_bonus_np(
        luts,
        counts13,
        codes13,
        concealed_reds,
        concealed_has_red5s,
        melds,
        win_kind,
        win_is_red,
        dora_per_kind,
        is_tsumo,
        riichi,
        double_riichi,
        player_wind,
        round_wind,
        double_wind_4fu,
        extra_yaku_han,
        extra_dora_han.saturating_add(kita_dora),
        3,
    )
}

/// Core scorer parameterized by `num_players` (`3` for Sanma tsumo-loss or `4` for Yonma).
#[expect(
    clippy::too_many_arguments,
    reason = "extend fast_score_14_with_bonus with explicit num_players parameter"
)]
pub fn fast_score_14_with_bonus_np(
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
    double_wind_4fu: bool,
    extra_yaku_han: u8,
    extra_dora_han: u8,
    num_players: u8,
) -> FastScoreOutcome {
    let w = usize::from(win_kind);
    // R5-P2-3 fix: guard against invalid wind/tile indices, absent 3P Manzu (`2m..8m`), or 5th-copy base-5 overflow.
    if w >= 34
        || (num_players == 3 && (1..=7).contains(&w))
        || player_wind >= 4
        || round_wind >= 4
        || counts13[w] >= 4
    {
        return FastScoreOutcome::default();
    }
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
                if tk >= 27 || tk % 9 > 6 {
                    return FastScoreOutcome::default();
                }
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
                if tk >= 34 {
                    return FastScoreOutcome::default();
                }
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
                if tk >= 34 {
                    return FastScoreOutcome::default();
                }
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
                if tk >= 34 {
                    return FastScoreOutcome::default();
                }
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
    if flat[w] > 4 {
        return FastScoreOutcome::default();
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
            let start_suit = usize::from(num_players == 3);
            for s in start_suit..3 {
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
            for (s, &code) in codes14[..3].iter().enumerate() {
                let mut best_s = 0u8;
                for pat in luts.patterns_of(code) {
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
        .fold(0u8, |acc, (k, &cnt)| {
            acc.saturating_add(cnt.saturating_mul(dora_per_kind[k]))
        })
        .saturating_add(concealed_reds)
        .saturating_add(meld_reds)
        .saturating_add(u8::from(win_is_red))
        .saturating_add(extra_dora_han);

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
    if extra_yaku_han > 0 {
        common_yaku |= 1u64 << 35; // situational yaku marker (ippatsu / houtei / chankan / haitei / rinshan)
        common_han = common_han.saturating_add(extra_yaku_han);
    }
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
        let total_han = y_han.saturating_add(dora_han);
        let pts = crate::score::calculate_score(
            total_han.min(13),
            25,
            is_dealer,
            is_tsumo,
            0,
            num_players,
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

                    // Sanshoku doujun (impossible in 3P Sanma without 2m..8m)
                    if num_players != 3 {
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
                    }

                    // Ittsu (suit 0 impossible in 3P Sanma)
                    let ittsu = (num_players != 3 && (all_chow & 0b1001001) == 0b1001001)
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

                    // Sanshoku doukou (in 3P Sanma only r in {0, 8} can exist across all 3 suits)
                    let mut sanshoku_pung = false;
                    if num_players == 3 {
                        for r in [0usize, 8] {
                            let pat = (1u64 << r) | (1u64 << (9 + r)) | (1u64 << (18 + r));
                            if (all_pung & pat) == pat {
                                sanshoku_pung = true;
                                break;
                            }
                        }
                    } else {
                        for r in 0..9 {
                            let pat = (1u64 << r) | (1u64 << (9 + r)) | (1u64 << (18 + r));
                            if (all_pung & pat) == pat {
                                sanshoku_pung = true;
                                break;
                            }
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
                    let base_ankou = n_closed_kan + honor_ankou + s0.n_pung + s1.n_pung + s2.n_pung;

                    let hk = usize::from(head_kind);
                    let pair_fu = if hk >= 31 {
                        2
                    } else if hk == round_wind_kind && hk == seat_wind_kind {
                        if double_wind_4fu { 4 } else { 2 }
                    } else if hk == round_wind_kind || hk == seat_wind_kind {
                        2
                    } else {
                        0
                    };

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
                                if wr == st + 1 || (st == 0 && wr == 2) || (st == 6 && wr == 6) {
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
                            let mut raw_fu =
                                20 + if is_tsumo {
                                    2
                                } else if is_menzen {
                                    10
                                } else {
                                    0
                                } + meld_base_fu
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

                        let total_han = y_han.saturating_add(dora_han);
                        if best_han >= 5 && total_han < best_han {
                            continue;
                        }
                        let pts = crate::score::calculate_score(
                            total_han.min(13),
                            fu as u8,
                            is_dealer,
                            is_tsumo,
                            0,
                            num_players,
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

#[derive(Clone, Copy, Default)]
struct BestScoreAcc {
    pts: u32,
    han: u8,
    fu: u32,
    mask: u64,
}

impl BestScoreAcc {
    #[inline]
    fn update(
        &mut self,
        total_han: u8,
        fu: u32,
        is_dealer: bool,
        is_tsumo: bool,
        num_players: u8,
        y_mask: u64,
    ) {
        if self.han >= 5 && total_han < self.han {
            return;
        }
        let pts = crate::score::calculate_score(
            total_han.min(13),
            fu as u8,
            is_dealer,
            is_tsumo,
            0,
            num_players,
        )
        .total;
        if (pts, total_han, fu) > (self.pts, self.han, self.fu) {
            self.pts = pts;
            self.han = total_han;
            self.fu = fu;
            self.mask = y_mask;
        }
    }

    #[inline]
    fn into_outcome(self) -> FastScoreOutcome {
        if self.mask == 0 {
            FastScoreOutcome::default()
        } else {
            FastScoreOutcome {
                is_win: true,
                yakuman_mult: 0,
                han: self.han,
                fu: self.fu,
                yaku_mask_35: self.mask,
            }
        }
    }
}

#[inline]
fn yakuman_outcome_from_mask(yakuman_mask: u64) -> FastScoreOutcome {
    let mult = yakuman_mask.count_ones() as u8;
    FastScoreOutcome {
        is_win: true,
        yakuman_mult: mult,
        han: mult * 13,
        fu: 0,
        yaku_mask_35: yakuman_mask,
    }
}

/// Opt-R5-6: Single-decomposition exact `(tsumo, ron, tsumo_minus1_dora, ron_minus1_dora)` scorer.
///
/// Shares one `is_standard_agari`, `is_chiitoi`, `is_kokushi`, meld flatten, yakuman scan,
/// suit-pattern Cartesian product, and yaku/wait-role decomposition across both Tsumo and Ron
/// (and optionally `dora_han - 1` when `eval_minus1_dora && concealed_reds > 0`).
/// Guaranteed 0-ULP bit-exact against independent [`fast_score_14_with_bonus`] calls on every hand
/// (including Suuankou shanpon Tsumo vs non-yakuman Ron and cap-tied multi-decomposition hands).
#[expect(
    clippy::too_many_arguments,
    reason = "share the same precomputed hand inputs between paired tsumo and ron scoring"
)]
pub fn fast_score_14_tsumo_ron_pair(
    luts: &MahjaxLuts,
    counts13: &[u8; 34],
    codes13: &[u32; 4],
    concealed_reds: u8,
    concealed_has_red5s: bool,
    melds: &[CompactMeld],
    win_kind: u8,
    win_is_red: bool,
    dora_per_kind: &[u8; 34],
    riichi: bool,
    double_riichi: bool,
    player_wind: u8,
    round_wind: u8,
    double_wind_4fu: bool,
    extra_yaku_han: u8,
    extra_dora_han: u8,
    eval_ron: bool,
    eval_minus1_dora: bool,
) -> (
    FastScoreOutcome,
    FastScoreOutcome,
    FastScoreOutcome,
    FastScoreOutcome,
) {
    fast_score_14_tsumo_ron_pair_np(
        luts,
        counts13,
        codes13,
        concealed_reds,
        concealed_has_red5s,
        melds,
        win_kind,
        win_is_red,
        dora_per_kind,
        riichi,
        double_riichi,
        player_wind,
        round_wind,
        double_wind_4fu,
        extra_yaku_han,
        extra_dora_han,
        eval_ron,
        eval_minus1_dora,
        4,
    )
}

/// 3-player Sanma variant of [`fast_score_14_tsumo_ron_pair`] with exact 3P tsumo-loss payout ranking
/// and `kita_count * (1 + dora_per_kind[30])` folded into dora han.
#[expect(
    clippy::too_many_arguments,
    reason = "mirror fast_score_14_tsumo_ron_pair with Sanma kita_count parameter"
)]
pub fn fast_score_14_tsumo_ron_pair_3p(
    luts: &MahjaxLuts,
    counts13: &[u8; 34],
    codes13: &[u32; 4],
    concealed_reds: u8,
    concealed_has_red5s: bool,
    melds: &[CompactMeld],
    win_kind: u8,
    win_is_red: bool,
    dora_per_kind: &[u8; 34],
    riichi: bool,
    double_riichi: bool,
    player_wind: u8,
    round_wind: u8,
    double_wind_4fu: bool,
    extra_yaku_han: u8,
    extra_dora_han: u8,
    eval_ron: bool,
    eval_minus1_dora: bool,
    kita_count: u8,
) -> (
    FastScoreOutcome,
    FastScoreOutcome,
    FastScoreOutcome,
    FastScoreOutcome,
) {
    let zero = FastScoreOutcome::default();
    if win_kind >= 34 || (1..=7).contains(&win_kind) {
        return (zero, zero, zero, zero);
    }
    let meld_norths: u8 = melds
        .iter()
        .filter(|m| m.tile_kind == 30)
        .map(|m| match m.kind {
            1 => 3u8,
            2..=4 => 4u8,
            _ => 0u8,
        })
        .fold(0u8, u8::saturating_add);
    let total_norths = counts13[30]
        .saturating_add(u8::from(win_kind == 30))
        .saturating_add(meld_norths)
        .saturating_add(kita_count);
    if total_norths > 4 {
        return (zero, zero, zero, zero);
    }
    let kita_dora = kita_count.saturating_mul(1u8.saturating_add(dora_per_kind[30]));
    fast_score_14_tsumo_ron_pair_np(
        luts,
        counts13,
        codes13,
        concealed_reds,
        concealed_has_red5s,
        melds,
        win_kind,
        win_is_red,
        dora_per_kind,
        riichi,
        double_riichi,
        player_wind,
        round_wind,
        double_wind_4fu,
        extra_yaku_han,
        extra_dora_han.saturating_add(kita_dora),
        eval_ron,
        eval_minus1_dora,
        3,
    )
}

/// Core paired Tsumo/Ron scorer parameterized by `num_players` (`3` or `4`).
#[expect(
    clippy::too_many_arguments,
    reason = "extend fast_score_14_tsumo_ron_pair with explicit num_players parameter"
)]
pub fn fast_score_14_tsumo_ron_pair_np(
    luts: &MahjaxLuts,
    counts13: &[u8; 34],
    codes13: &[u32; 4],
    concealed_reds: u8,
    concealed_has_red5s: bool,
    melds: &[CompactMeld],
    win_kind: u8,
    win_is_red: bool,
    dora_per_kind: &[u8; 34],
    riichi: bool,
    double_riichi: bool,
    player_wind: u8,
    round_wind: u8,
    double_wind_4fu: bool,
    extra_yaku_han: u8,
    extra_dora_han: u8,
    eval_ron: bool,
    eval_minus1_dora: bool,
    num_players: u8,
) -> (
    FastScoreOutcome,
    FastScoreOutcome,
    FastScoreOutcome,
    FastScoreOutcome,
) {
    let zero = FastScoreOutcome::default();
    let w = usize::from(win_kind);
    if w >= 34
        || (num_players == 3 && (1..=7).contains(&w))
        || player_wind >= 4
        || round_wind >= 4
        || counts13[w] >= 4
    {
        return (zero, zero, zero, zero);
    }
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
        return (zero, zero, zero, zero);
    }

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
                if tk >= 27 || tk % 9 > 6 {
                    return (zero, zero, zero, zero);
                }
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
                if tk >= 34 {
                    return (zero, zero, zero, zero);
                }
                flat[tk] += 3;
                meld_pung_34 |= 1u64 << tk;
                let term = (YAOCHU_MASK_34 & (1u64 << tk)) != 0;
                if !term {
                    all_melds_outside = false;
                }
                meld_base_fu += if term { 4 } else { 2 };
            }
            2 | 4 => {
                if tk >= 34 {
                    return (zero, zero, zero, zero);
                }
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
                if tk >= 34 {
                    return (zero, zero, zero, zero);
                }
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
    if flat[w] > 4 {
        return (zero, zero, zero, zero);
    }

    let mut present_mask = 0u64;
    for (k, &cnt) in flat.iter().enumerate() {
        if cnt > 0 {
            present_mask |= 1u64 << k;
        }
    }

    // 1. Yakuman check: common across Tsumo & Ron except Suuankou.
    let mut common_yk = 0u64;
    if is_kokushi {
        common_yk |= 1u64 << 25;
    }
    if (present_mask & !HONOR_MASK_34) == 0 && (is_standard || is_chiitoi) {
        common_yk |= 1u64 << 30;
    }
    let mut yk_mask_t = common_yk;
    let mut yk_mask_r = common_yk;
    if is_standard {
        if (present_mask & !TERMINAL_MASK_34) == 0 && !any_meld_chi {
            common_yk |= 1u64 << 31;
        }
        let win_red5s = win_is_red && win_kind == 22;
        if (present_mask & !GREEN_MASK_34) == 0
            && !any_non_green_meld
            && !concealed_has_red5s
            && !win_red5s
        {
            common_yk |= 1u64 << 32;
        }
        if n_kan == 4 {
            common_yk |= 1u64 << 34;
        }
        let dragon_sets =
            u8::from(flat[31] >= 3) + u8::from(flat[32] >= 3) + u8::from(flat[33] >= 3);
        if dragon_sets == 3 {
            common_yk |= 1u64 << 27;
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
            common_yk |= 1u64 << 29;
        } else if wind_sets == 3 && wind_pairs == 1 {
            common_yk |= 1u64 << 28;
        }
        if n_meld == 0 && (present_mask & HONOR_MASK_34) == 0 {
            let start_suit = usize::from(num_players == 3);
            for s in start_suit..3 {
                let sl = &c14[s * 9..s * 9 + 9];
                if sl.iter().sum::<u8>() == 14
                    && sl[0] >= 3
                    && sl[8] >= 3
                    && sl[1..8].iter().all(|&x| x >= 1)
                {
                    common_yk |= 1u64 << 33;
                }
            }
        }
        yk_mask_t = common_yk;
        yk_mask_r = common_yk;
        if is_menzen && !any_meld_chi {
            let mut honor_ankou_t = 0u8;
            let mut honor_ankou_r = 0u8;
            for (k, &cnt) in c14.iter().enumerate().skip(27) {
                if cnt >= 3 {
                    honor_ankou_t += 1;
                    if k != w {
                        honor_ankou_r += 1;
                    }
                }
            }
            let mut max_ankou_t = n_closed_kan + honor_ankou_t;
            let mut max_ankou_r = n_closed_kan + honor_ankou_r;
            for (s, &code) in codes14[..3].iter().enumerate() {
                let mut best_st = 0u8;
                let mut best_sr = 0u8;
                for pat in luts.patterns_of(code) {
                    if pat.chow_counts_packed == 0 {
                        best_st = best_st.max(pat.n_pung);
                        if eval_ron {
                            let ron_loss = u8::from(
                                w / 9 == s
                                    && (pat.pung_mask & (1u16 << (w % 9))) != 0
                                    && pat.head != (w % 9) as u8,
                            );
                            best_sr = best_sr.max(pat.n_pung.saturating_sub(ron_loss));
                        }
                    }
                }
                max_ankou_t += best_st;
                max_ankou_r += best_sr;
            }
            if max_ankou_t == 4 {
                yk_mask_t |= 1u64 << 26;
            }
            if eval_ron && max_ankou_r == 4 {
                yk_mask_r |= 1u64 << 26;
            }
        }
    }

    let need_t = yk_mask_t == 0;
    let need_r = eval_ron && yk_mask_r == 0;
    let do_m1 = eval_minus1_dora && concealed_reds > 0;

    if !need_t && !need_r {
        let out_t = yakuman_outcome_from_mask(yk_mask_t);
        let out_r = if eval_ron {
            yakuman_outcome_from_mask(yk_mask_r)
        } else {
            zero
        };
        let out_t_m1 = if eval_minus1_dora { out_t } else { zero };
        let out_r_m1 = if eval_minus1_dora && eval_ron {
            out_r
        } else {
            zero
        };
        return (out_t, out_r, out_t_m1, out_r_m1);
    }

    // 2. Non-yakuman yaku & fu evaluation (single pass for both Tsumo & Ron).
    let dora_han: u8 = flat
        .iter()
        .enumerate()
        .fold(0u8, |acc, (k, &cnt)| {
            acc.saturating_add(cnt.saturating_mul(dora_per_kind[k]))
        })
        .saturating_add(concealed_reds)
        .saturating_add(meld_reds)
        .saturating_add(u8::from(win_is_red))
        .saturating_add(extra_dora_han);
    let dora_han_m1: u8 = dora_han.saturating_sub(1);

    let seat_wind_kind = 27 + usize::from(player_wind);
    let round_wind_kind = 27 + usize::from(round_wind);
    let is_dealer = player_wind == 0;

    let has_honor = (present_mask & HONOR_MASK_34) != 0;
    let has_yaochu = (present_mask & YAOCHU_MASK_34) != 0;
    let has_tanyao_tile = (present_mask & !YAOCHU_MASK_34) != 0;
    let suits_present = u8::from((present_mask & 0x1FF) != 0)
        + u8::from(((present_mask >> 9) & 0x1FF) != 0)
        + u8::from(((present_mask >> 18) & 0x1FF) != 0);

    let mut common_yaku_base = 0u64;
    let mut common_han_base = 0u8;
    if extra_yaku_han > 0 {
        common_yaku_base |= 1u64 << 35;
        common_han_base = common_han_base.saturating_add(extra_yaku_han);
    }
    if is_menzen {
        if double_riichi {
            common_yaku_base |= 1u64 << 1;
            common_han_base += 2;
        } else if riichi {
            common_yaku_base |= 1u64 << 0;
            common_han_base += 1;
        }
    }
    if !has_yaochu {
        common_yaku_base |= 1u64 << 3;
        common_han_base += 1;
    }
    if suits_present == 1 {
        if has_honor {
            common_yaku_base |= 1u64 << 21;
            common_han_base += if is_menzen { 3 } else { 2 };
        } else {
            common_yaku_base |= 1u64 << 24;
            common_han_base += if is_menzen { 6 } else { 5 };
        }
    }
    if !has_tanyao_tile && has_honor {
        common_yaku_base |= 1u64 << 17;
        common_han_base += 2;
    }

    let tsumo_yaku_bit = if is_menzen { 1u64 << 2 } else { 0u64 };
    let tsumo_yaku_han = u8::from(is_menzen);

    let mut best_t = BestScoreAcc::default();
    let mut best_r = BestScoreAcc::default();
    let mut best_t_m1 = BestScoreAcc::default();
    let mut best_r_m1 = BestScoreAcc::default();

    if is_chiitoi {
        if need_t {
            let ym = common_yaku_base | tsumo_yaku_bit | (1u64 << 14);
            let yh = common_han_base + tsumo_yaku_han + 2;
            best_t.update(
                yh.saturating_add(dora_han),
                25,
                is_dealer,
                true,
                num_players,
                ym,
            );
            if do_m1 {
                best_t_m1.update(
                    yh.saturating_add(dora_han_m1),
                    25,
                    is_dealer,
                    true,
                    num_players,
                    ym,
                );
            }
        }
        if need_r {
            let ym = common_yaku_base | (1u64 << 14);
            let yh = common_han_base + 2;
            best_r.update(
                yh.saturating_add(dora_han),
                25,
                is_dealer,
                false,
                num_players,
                ym,
            );
            if do_m1 {
                best_r_m1.update(
                    yh.saturating_add(dora_han_m1),
                    25,
                    is_dealer,
                    false,
                    num_players,
                    ym,
                );
            }
        }
    }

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
        let mut honor_closed_fu_t = 0u32;
        let mut honor_ankou_t = 0u8;
        for hr in 0..7 {
            let k = 27 + hr;
            if c14[k] == 2 {
                honor_head = k as u8;
            } else if c14[k] == 3 {
                honor_pung_mask |= 1u64 << k;
                honor_closed_fu_t += 8;
                honor_ankou_t += 1;
            }
        }
        let honor_ron_hit = w >= 27 && c14[w] == 3;
        let honor_closed_fu_r = honor_closed_fu_t - if honor_ron_hit { 4 } else { 0 };
        let honor_ankou_r = honor_ankou_t - u8::from(honor_ron_hit);

        let mut std_fixed_mask = common_yaku_base;
        let mut std_fixed_han = common_han_base;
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
            std_fixed_mask |= 1u64 << 20;
            std_fixed_han += 2;
        }
        if n_kan == 3 {
            std_fixed_mask |= 1u64 << 19;
            std_fixed_han += 2;
        }

        let menzen_ron_fu = if is_menzen { 10u32 } else { 0u32 };
        let ron_pung_deduct_w = if w < 27 && (w % 9 == 0 || w % 9 == 8) {
            4u32
        } else {
            2u32
        };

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

                    if num_players != 3 {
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
                    }

                    let ittsu = (num_players != 3 && (all_chow & 0b1001001) == 0b1001001)
                        || (((all_chow >> 9) & 0b1001001) == 0b1001001)
                        || (((all_chow >> 18) & 0b1001001) == 0b1001001);
                    if ittsu {
                        base_yaku |= 1u64 << 12;
                        base_han += if is_menzen { 2 } else { 1 };
                    }

                    if all_outside && !no_chows {
                        if has_honor {
                            base_yaku |= 1u64 << 13;
                            base_han += if is_menzen { 2 } else { 1 };
                        } else {
                            base_yaku |= 1u64 << 22;
                            base_han += if is_menzen { 3 } else { 2 };
                        }
                    }

                    if no_chows {
                        base_yaku |= 1u64 << 15;
                        base_han += 2;
                    }

                    let mut sanshoku_pung = false;
                    if num_players == 3 {
                        for r in [0usize, 8] {
                            let pat = (1u64 << r) | (1u64 << (9 + r)) | (1u64 << (18 + r));
                            if (all_pung & pat) == pat {
                                sanshoku_pung = true;
                                break;
                            }
                        }
                    } else {
                        for r in 0..9 {
                            let pat = (1u64 << r) | (1u64 << (9 + r)) | (1u64 << (18 + r));
                            if (all_pung & pat) == pat {
                                sanshoku_pung = true;
                                break;
                            }
                        }
                    }
                    if sanshoku_pung {
                        base_yaku |= 1u64 << 18;
                        base_han += 2;
                    }

                    if n_meld == 0 && total_peikou == 2 {
                        base_yaku |= 1u64 << 23;
                        base_han += 3;
                    } else if is_menzen && total_peikou == 1 {
                        base_yaku |= 1u64 << 5;
                        base_han += 1;
                    }

                    let mut suited_closed_pung_fu = 0u32;
                    for sp in &pats {
                        for r in 0..9 {
                            if (sp.pung_mask & (1u16 << r)) != 0 {
                                suited_closed_pung_fu += if r == 0 || r == 8 { 8 } else { 4 };
                            }
                        }
                    }
                    let suited_pung_cnt = s0.n_pung + s1.n_pung + s2.n_pung;
                    let base_ankou_t = n_closed_kan + honor_ankou_t + suited_pung_cnt;
                    let base_ankou_r = n_closed_kan + honor_ankou_r + suited_pung_cnt;

                    let hk = usize::from(head_kind);
                    let pair_fu = if hk >= 31 {
                        2
                    } else if hk == round_wind_kind && hk == seat_wind_kind {
                        if double_wind_4fu { 4 } else { 2 }
                    } else if hk == round_wind_kind || hk == seat_wind_kind {
                        2
                    } else {
                        0
                    };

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
                                if wr == st + 1 || (st == 0 && wr == 2) || (st == 6 && wr == 6) {
                                    role_flags[3] = true;
                                } else {
                                    role_flags[2] = true;
                                }
                            }
                        }
                    }

                    let can_pinfu_shape = is_menzen
                        && n_meld == 0
                        && suited_pung_cnt == 0
                        && honor_pung_mask == 0
                        && pair_fu == 0;
                    let common_body_fu = 20 + meld_base_fu + suited_closed_pung_fu + pair_fu;

                    for (role_id, &present) in role_flags.iter().enumerate() {
                        if !present {
                            continue;
                        }
                        let is_pinfu = role_id == 2 && can_pinfu_shape;
                        let wait_fu = if role_id == 0 || role_id == 3 { 2 } else { 0 };

                        if need_t {
                            let mut ym = base_yaku | tsumo_yaku_bit;
                            let mut yh = base_han + tsumo_yaku_han;
                            if base_ankou_t == 3 {
                                ym |= 1u64 << 16;
                                yh += 2;
                            }
                            if is_pinfu {
                                ym |= 1u64 << 4;
                                yh += 1;
                            }
                            if yh > 0 {
                                let fu = if is_pinfu {
                                    20
                                } else {
                                    (common_body_fu + 2 + honor_closed_fu_t + wait_fu).div_ceil(10)
                                        * 10
                                };
                                best_t.update(
                                    yh.saturating_add(dora_han),
                                    fu,
                                    is_dealer,
                                    true,
                                    num_players,
                                    ym,
                                );
                                if do_m1 {
                                    best_t_m1.update(
                                        yh.saturating_add(dora_han_m1),
                                        fu,
                                        is_dealer,
                                        true,
                                        num_players,
                                        ym,
                                    );
                                }
                            }
                        }

                        if need_r {
                            let mut ym = base_yaku;
                            let mut yh = base_han;
                            let suited_ron_pung = role_id == 1 && w < 27;
                            let ankou_r = base_ankou_r - u8::from(suited_ron_pung);
                            if ankou_r == 3 {
                                ym |= 1u64 << 16;
                                yh += 2;
                            }
                            if is_pinfu {
                                ym |= 1u64 << 4;
                                yh += 1;
                            }
                            if yh > 0 {
                                let fu = if is_pinfu {
                                    30
                                } else {
                                    let ron_deduct = if suited_ron_pung {
                                        ron_pung_deduct_w
                                    } else {
                                        0
                                    };
                                    let mut raw_fu =
                                        common_body_fu + menzen_ron_fu + honor_closed_fu_r
                                            - ron_deduct
                                            + wait_fu;
                                    if raw_fu == 20 {
                                        raw_fu = 30;
                                    }
                                    raw_fu.div_ceil(10) * 10
                                };
                                best_r.update(
                                    yh.saturating_add(dora_han),
                                    fu,
                                    is_dealer,
                                    false,
                                    num_players,
                                    ym,
                                );
                                if do_m1 {
                                    best_r_m1.update(
                                        yh.saturating_add(dora_han_m1),
                                        fu,
                                        is_dealer,
                                        false,
                                        num_players,
                                        ym,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let out_t = if yk_mask_t != 0 {
        yakuman_outcome_from_mask(yk_mask_t)
    } else {
        best_t.into_outcome()
    };
    let out_r = if !eval_ron {
        zero
    } else if yk_mask_r != 0 {
        yakuman_outcome_from_mask(yk_mask_r)
    } else {
        best_r.into_outcome()
    };
    let out_t_m1 = if !eval_minus1_dora {
        zero
    } else if yk_mask_t != 0 {
        out_t
    } else if do_m1 {
        best_t_m1.into_outcome()
    } else {
        out_t
    };
    let out_r_m1 = if !eval_minus1_dora || !eval_ron {
        zero
    } else if yk_mask_r != 0 {
        out_r
    } else if do_m1 {
        best_r_m1.into_outcome()
    } else {
        out_r
    };
    (out_t, out_r, out_t_m1, out_r_m1)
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
                let max_add = if s == 0 {
                    (need - used).min(2)
                } else {
                    need - used
                };
                for add in 0..=max_add {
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

    /// O(1) tenpai check for 4P (`is_3p = false`) or 3P (`is_3p = true`) on a `3*(4-n_meld)+1` hand
    /// using full `owned` counts (concealed + melds + extracted Kitas) so 5th-copy pseudo-waits are excluded.
    #[inline]
    pub fn is_tenpai_with_owned(
        &self,
        counts: &[u8; 34],
        codes: &[u32; 4],
        n_meld: usize,
        owned: &[u8; 34],
        is_3p: bool,
    ) -> bool {
        let mask = if is_3p {
            self.wait_mask_34_3p(counts, codes, n_meld, owned)
        } else {
            self.wait_mask_34(counts, codes, n_meld, owned)
        };
        mask != 0
    }

    /// O(1) tenpai check for 4P (`is_3p = false`) or 3P (`is_3p = true`) on a `3*(4-n_meld)+1` hand.
    /// For hands with open melds or Kitas, prefer [`Self::is_tenpai_with_owned`] to exclude 5th-copy pseudo-waits.
    #[inline]
    pub fn is_tenpai(
        &self,
        counts: &[u8; 34],
        codes: &[u32; 4],
        n_meld: usize,
        is_3p: bool,
    ) -> bool {
        self.is_tenpai_with_owned(counts, codes, n_meld, counts, is_3p)
    }

    /// Dedicated 3-player Sanma structural 34-bit `wait_mask`, excluding `2m..8m` (`SANMA_ABSENT_MASK34`)
    /// and avoiding 244 KiB `hand_lut` probes on Manzu (`suit 0` contains only isolated `1m` and `9m`).
    pub fn wait_mask_34_3p(
        &self,
        counts: &[u8; 34],
        codes: &[u32; 4],
        n_meld: usize,
        owned: &[u8; 34],
    ) -> u64 {
        let mut mask = 0u64;

        // 1. Standard (4 - n_meld) melds + 1 pair waits.
        let mut suit_rem = [0u8; 4];
        suit_rem[0] = (counts[0] + counts[8]) % 3;
        suit_rem[1] = counts[9..18].iter().sum::<u8>() % 3;
        suit_rem[2] = counts[18..27].iter().sum::<u8>() % 3;
        suit_rem[3] = counts[27..34].iter().sum::<u8>() % 3;

        let mut base_suit_ok = [false; 4];
        {
            let c0 = counts[0];
            let c8 = counts[8];
            let m_bad = c0 == 1 || c0 == 4 || c8 == 1 || c8 == 4;
            let m_pairs = u8::from(c0 == 2) + u8::from(c8 == 2);
            base_suit_ok[0] = !m_bad
                && ((suit_rem[0] == 0 && m_pairs == 0) || (suit_rem[0] == 2 && m_pairs == 1));
        }
        base_suit_ok[1] = suit_rem[1] != 1 && self.is_valid_suit(codes[1]);
        base_suit_ok[2] = suit_rem[2] != 1 && self.is_valid_suit(codes[2]);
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
            base_suit_ok[3] = !h_bad
                && ((suit_rem[3] == 0 && h_pairs == 0) || (suit_rem[3] == 2 && h_pairs == 1));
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
            match target_s {
                0 => {
                    let want_pairs = u8::from(new_rem == 2);
                    for &k in &[0usize, 8usize] {
                        if owned[k] >= 4 || counts[k] >= 4 {
                            continue;
                        }
                        let nc0 = counts[0] + u8::from(k == 0);
                        let nc8 = counts[8] + u8::from(k == 8);
                        if nc0 == 1 || nc0 == 4 || nc8 == 1 || nc8 == 4 {
                            continue;
                        }
                        let mp = u8::from(nc0 == 2) + u8::from(nc8 == 2);
                        if mp == want_pairs {
                            mask |= 1u64 << k;
                        }
                    }
                }
                1 | 2 => {
                    let start = target_s * 9;
                    for (r, &pow) in POW9.iter().enumerate() {
                        let k = start + r;
                        if owned[k] >= 4 || counts[k] >= 4 {
                            continue;
                        }
                        if self.is_valid_suit(codes[target_s] + pow) {
                            mask |= 1u64 << k;
                        }
                    }
                }
                _ => {
                    let want_pairs = u8::from(new_rem == 2);
                    for r in 0..7 {
                        let k = 27 + r;
                        if owned[k] >= 4 || counts[k] >= 4 {
                            continue;
                        }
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
                        if h_ok && h_pairs == want_pairs {
                            mask |= 1u64 << k;
                        }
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
                if (1..=7).contains(&k) {
                    continue;
                }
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

        mask & !crate::bitpack::SANMA_ABSENT_MASK34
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
        if k < 34 && !(1..=7).contains(&k) && counts[k] < 4 {
            counts[k] += 1;
            total += 1;
        }
    }
    i32::from(calc_shanten_from_counts_3p(
        &counts,
        (total / 3).min(4) as u8,
    ))
}

/// O(1)-LUT riichi candidate discards from a 14-tile (`3k+2`) hand in 136-tile IDs.
pub fn check_riichi_candidates(tiles_136: &[u8]) -> Vec<u32> {
    check_riichi_candidates_with_owned(tiles_136, None)
}

/// Variant of [`check_riichi_candidates`] accepting optional full owned tile counts (concealed +
/// melds, e.g. prior Ankans) so impossible 5th-copy pseudo-waits are excluded.
pub fn check_riichi_candidates_with_owned(
    tiles_136: &[u8],
    meld_counts: Option<&[u8; 34]>,
) -> Vec<u32> {
    check_riichi_candidates_with_owned_mode(tiles_136, meld_counts, false)
}

/// 3-player Sanma variant of [`check_riichi_candidates`] excluding `2m..8m` pseudo-waits.
pub fn check_riichi_candidates_3p(tiles_136: &[u8]) -> Vec<u32> {
    check_riichi_candidates_with_owned_mode(tiles_136, None, true)
}

/// 3-player Sanma variant of [`check_riichi_candidates_with_owned`] excluding `2m..8m` pseudo-waits.
pub fn check_riichi_candidates_3p_with_owned(
    tiles_136: &[u8],
    meld_counts: Option<&[u8; 34]>,
) -> Vec<u32> {
    check_riichi_candidates_with_owned_mode(tiles_136, meld_counts, true)
}

fn check_riichi_candidates_with_owned_mode(
    tiles_136: &[u8],
    meld_counts: Option<&[u8; 34]>,
    is_3p: bool,
) -> Vec<u32> {
    let mut counts = [0u8; 34];
    for &t in tiles_136 {
        let k = usize::from(t / 4);
        if k >= 34 || counts[k] >= 4 || (is_3p && (1..=7).contains(&k)) {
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
    let mut base_owned = counts;
    if let Some(mc) = meld_counts {
        for (o, &m) in base_owned.iter_mut().zip(mc.iter()) {
            *o = o.saturating_add(m).min(4);
        }
    }

    let mut kind_tenpai = [false; 34];
    for k in 0..34 {
        if counts[k] == 0 {
            continue;
        }
        let mut c_sub = counts;
        c_sub[k] -= 1;
        let mut owned_sub = base_owned;
        owned_sub[k] = owned_sub[k].saturating_sub(1);
        let mut codes_sub = codes;
        codes_sub[(k / 9).min(3)] -= POW34[k];
        kind_tenpai[k] = if is_3p {
            lut.wait_mask_34_3p(&c_sub, &codes_sub, n_meld, &owned_sub) != 0
        } else {
            lut.wait_mask_34(&c_sub, &codes_sub, n_meld, &owned_sub) != 0
        };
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

#[cfg(test)]
mod shanten_cache_and_pair_tests {
    use super::*;

    #[test]
    fn single_suit_shanten_cache_matches_mahjax_shanten_bit_exact() {
        let lut = luts();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u32 = || -> u32 {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            (seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
        };

        // Test 0..=4 melds across random hands + special chiitoi & kokushi hands:
        let mut hands: Vec<([u8; 34], usize)> = Vec::new();
        for n_meld in 0..=4usize {
            let n_tiles = 13 - 3 * n_meld;
            for _ in 0..16 {
                let mut c = [0u8; 34];
                let mut left = n_tiles;
                while left > 0 {
                    let t = (next_u32() as usize) % 34;
                    if c[t] < 4 {
                        c[t] += 1;
                        left -= 1;
                    }
                }
                hands.push((c, n_meld));
            }
        }
        // Chiitoi-like & Kokushi-like 13-tile hands:
        let mut c_ch = [0u8; 34];
        for &t in &[0usize, 0, 3, 3, 12, 12, 19, 19, 27, 27, 31, 31, 33] {
            c_ch[t] += 1;
        }
        hands.push((c_ch, 0));
        let mut c_ko = [0u8; 34];
        for &t in &[0usize, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 32] {
            c_ko[t] += 1;
        }
        hands.push((c_ko, 0));

        for (counts, n_meld) in hands {
            let codes = encode34(&counts);
            let cache = lut.shanten_cache(&counts, &codes, n_meld);
            for t in 0..34usize {
                if counts[t] < 4 {
                    let mut c_add = counts;
                    c_add[t] += 1;
                    let codes_add = encode34(&c_add);
                    let ref_sh = lut.shanten(&c_add, &codes_add, n_meld);
                    let fast_sh = cache.shanten_after_add(lut, &counts, &codes, t);
                    assert_eq!(fast_sh, ref_sh, "add mismatch n_meld={n_meld} t={t}");

                    // Also verify derived `with_tile_added` -> `shanten_after_sub` round-trip!
                    let cache_add = cache.with_tile_added(lut, &counts, &codes, t);
                    for d in 0..34usize {
                        if c_add[d] > 0 {
                            let mut c_sub = c_add;
                            c_sub[d] -= 1;
                            let codes_sub = encode34(&c_sub);
                            let ref_sub = lut.shanten(&c_sub, &codes_sub, n_meld);
                            let fast_sub = cache_add.shanten_after_sub(lut, &c_add, &codes_add, d);
                            assert_eq!(
                                fast_sub, ref_sub,
                                "add->sub mismatch n_meld={n_meld} t={t} d={d}"
                            );
                        }
                    }
                }
                if counts[t] > 0 {
                    let mut c_sub = counts;
                    c_sub[t] -= 1;
                    let codes_sub = encode34(&c_sub);
                    let ref_sh = lut.shanten(&c_sub, &codes_sub, n_meld);
                    let fast_sh = cache.shanten_after_sub(lut, &counts, &codes, t);
                    assert_eq!(fast_sh, ref_sh, "sub mismatch n_meld={n_meld} t={t}");
                }
            }
        }
    }

    #[test]
    fn single_suit_cache_swap_matches_exact_shanten() {
        let lut = luts();
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u32 = || -> u32 {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            (seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
        };

        let mut hands: Vec<([u8; 34], usize)> = Vec::new();
        for n_meld in 0..=4usize {
            let n_tiles = 13 - 3 * n_meld;
            for _ in 0..10 {
                let mut c = [0u8; 34];
                let mut left = n_tiles;
                while left > 0 {
                    let t = (next_u32() as usize) % 34;
                    if c[t] < 4 {
                        c[t] += 1;
                        left -= 1;
                    }
                }
                hands.push((c, n_meld));
            }
        }
        // Include near-chiitoi and near-kokushi edge cases
        let mut c_ch = [0u8; 34];
        for &t in &[0usize, 0, 3, 3, 12, 12, 19, 19, 27, 27, 31, 31, 33] {
            c_ch[t] += 1;
        }
        hands.push((c_ch, 0));
        let mut c_ko = [0u8; 34];
        for &t in &[0usize, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 32] {
            c_ko[t] += 1;
        }
        hands.push((c_ko, 0));

        for (mut counts, n_meld) in hands {
            let mut codes = encode34(&counts);
            let mut cache = lut.shanten_cache(&counts, &codes, n_meld);
            // Exhaustively verify single swaps (same-suit and cross-suit) against exact LUT shanten
            for out_t in 0..34usize {
                if counts[out_t] == 0 {
                    continue;
                }
                for in_t in 0..34usize {
                    if in_t == out_t || counts[in_t] >= 4 {
                        continue;
                    }
                    let mut c2 = counts;
                    c2[out_t] -= 1;
                    c2[in_t] += 1;
                    let codes2 = encode34(&c2);
                    let ref_sh = lut.shanten(&c2, &codes2, n_meld);
                    let fast_sh = cache.shanten_after_swap(lut, &counts, &codes, out_t, in_t);
                    assert_eq!(
                        fast_sh, ref_sh,
                        "swap mismatch n_meld={n_meld} out_t={out_t} in_t={in_t}"
                    );
                }
            }
            // Chain 8 accepted swaps with `with_swap` to confirm zero drift over MH chains
            for _ in 0..8 {
                let mut out_t = (next_u32() as usize) % 34;
                while counts[out_t] == 0 {
                    out_t = (out_t + 1) % 34;
                }
                let mut in_t = (next_u32() as usize) % 34;
                while in_t == out_t || counts[in_t] >= 4 {
                    in_t = (in_t + 1) % 34;
                }
                let next_cache = cache.with_swap(lut, &counts, &codes, out_t, in_t);
                counts[out_t] -= 1;
                counts[in_t] += 1;
                codes = encode34(&counts);
                cache = next_cache;
                let fresh = lut.shanten_cache(&counts, &codes, n_meld);
                assert_eq!(
                    cache.shanten_after_sub(lut, &counts, &codes, in_t),
                    fresh.shanten_after_sub(lut, &counts, &codes, in_t)
                );
                let mut other = (in_t + 1) % 34;
                while counts[other] >= 4 {
                    other = (other + 1) % 34;
                }
                assert_eq!(
                    cache.shanten_after_swap(lut, &counts, &codes, in_t, other),
                    fresh.shanten_after_swap(lut, &counts, &codes, in_t, other)
                );
            }
        }
    }

    #[test]
    fn r5_p2_3_bounds_and_opt_r5_5_cache_size_and_opt_r5_6_pair_bit_exact() {
        let lut = luts();
        // Opt-R5-5: Compact i16 SingleSuitShantenCache must stay <= 224 bytes (down from 360 B)
        assert!(
            std::mem::size_of::<SingleSuitShantenCache>() <= 224,
            "SingleSuitShantenCache size {} > 224 B",
            std::mem::size_of::<SingleSuitShantenCache>()
        );

        // R5-P2-3: counts13[w] >= 4 or win_kind >= 34 must return empty/default without panic/overflow
        let mut c4 = [0u8; 34];
        c4[0] = 4;
        c4[1] = 3;
        c4[2] = 3;
        c4[3] = 3;
        let codes4 = encode34(&c4);
        assert_eq!(fast_wait_shapes(lut, &c4, &codes4, 0, 0), [false; 7]);
        assert_eq!(fast_wait_shapes(lut, &c4, &codes4, 0, 34), [false; 7]);
        let dora0 = [0u8; 34];
        assert!(
            !fast_score_14_with_double_wind(
                lut,
                &c4,
                &codes4,
                0,
                false,
                &[],
                0,
                false,
                &dora0,
                true,
                false,
                false,
                0,
                0,
                true
            )
            .is_win
        );
        assert!(
            !fast_score_14_with_double_wind(
                lut,
                &c4,
                &codes4,
                0,
                false,
                &[],
                34,
                false,
                &dora0,
                true,
                false,
                false,
                0,
                0,
                true
            )
            .is_win
        );

        // Opt-R5-6: Suuankou shanpon Tsumo (Yakuman) vs Sanankou+Toitoi Ron (non-yakuman) must match bit-exact!
        let mut suu = [0u8; 34];
        suu[0] = 3;
        suu[10] = 3;
        suu[20] = 3;
        suu[27] = 2;
        suu[31] = 2;
        let suu_codes = encode34(&suu);
        let (pt, pr, ptm1, prm1) = fast_score_14_tsumo_ron_pair(
            lut,
            &suu,
            &suu_codes,
            1,
            true,
            &[],
            27,
            false,
            &dora0,
            true,
            false,
            0,
            0,
            true,
            0,
            0,
            true,
            true,
        );
        let ref_t = fast_score_14_with_double_wind(
            lut,
            &suu,
            &suu_codes,
            1,
            true,
            &[],
            27,
            false,
            &dora0,
            true,
            true,
            false,
            0,
            0,
            true,
        );
        let ref_r = fast_score_14_with_double_wind(
            lut,
            &suu,
            &suu_codes,
            1,
            true,
            &[],
            27,
            false,
            &dora0,
            false,
            true,
            false,
            0,
            0,
            true,
        );
        let ref_tm1 = fast_score_14_with_double_wind(
            lut,
            &suu,
            &suu_codes,
            0,
            true,
            &[],
            27,
            false,
            &dora0,
            true,
            true,
            false,
            0,
            0,
            true,
        );
        let ref_rm1 = fast_score_14_with_double_wind(
            lut,
            &suu,
            &suu_codes,
            0,
            true,
            &[],
            27,
            false,
            &dora0,
            false,
            true,
            false,
            0,
            0,
            true,
        );
        assert_eq!(pt, ref_t);
        assert_eq!(pr, ref_r);
        assert_eq!(ptm1, ref_tm1);
        assert_eq!(prm1, ref_rm1);
        assert_eq!(pt.yakuman_mult, 1);
        assert_eq!(pr.yakuman_mult, 0);
        assert!(pr.is_win);

        // Randomized parity check across 500 diverse winning hands (standard, chiitoi, open melds, red dora)
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let mut next_u32 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 32) as u32
        };
        let mut checked = 0usize;
        while checked < 400 {
            let mut c = [0u8; 34];
            let n_sets = (next_u32() % 5) as usize;
            let open_cnt = 4usize.saturating_sub(n_sets);
            let mut melds = Vec::new();
            let mut ok = true;
            for _ in 0..open_cnt {
                let kind = (next_u32() % 4) as u8;
                let tk = if kind == 0 {
                    let s = (next_u32() % 3) as u8;
                    s * 9 + (next_u32() % 7) as u8
                } else {
                    (next_u32() % 34) as u8
                };
                melds.push(CompactMeld {
                    kind,
                    tile_kind: tk,
                    has_red: (next_u32() & 3) == 0,
                    non_green_or_red5s: true,
                });
            }
            for _ in 0..n_sets {
                if (next_u32() & 1) == 0 {
                    let s = (next_u32() % 3) as usize;
                    let r = (next_u32() % 7) as usize;
                    let base = s * 9 + r;
                    if c[base] < 4 && c[base + 1] < 4 && c[base + 2] < 4 {
                        c[base] += 1;
                        c[base + 1] += 1;
                        c[base + 2] += 1;
                    } else {
                        ok = false;
                        break;
                    }
                } else {
                    let t = (next_u32() % 34) as usize;
                    if c[t] <= 1 {
                        c[t] += 3;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            let head = (next_u32() % 34) as usize;
            if !ok || c[head] > 2 {
                continue;
            }
            c[head] += 2;
            let mut w = (next_u32() % 34) as usize;
            while c[w] == 0 {
                w = (w + 1) % 34;
            }
            c[w] -= 1;
            let codes = encode34(&c);
            let reds = ((next_u32() % 3) + 1) as u8;
            let mut dora = [0u8; 34];
            dora[(next_u32() % 34) as usize] = 1;
            let riichi = melds.iter().all(|m| m.kind == 3) && (next_u32() & 1) == 0;
            let pw = (next_u32() % 4) as u8;
            let rw = (next_u32() % 2) as u8;
            let dw4 = (next_u32() & 1) == 0;
            let (pt, pr, ptm1, prm1) = fast_score_14_tsumo_ron_pair(
                lut, &c, &codes, reds, true, &melds, w as u8, false, &dora, riichi, false, pw, rw,
                dw4, 0, 0, true, true,
            );
            assert_eq!(
                pt,
                fast_score_14_with_double_wind(
                    lut, &c, &codes, reds, true, &melds, w as u8, false, &dora, true, riichi,
                    false, pw, rw, dw4
                )
            );
            assert_eq!(
                pr,
                fast_score_14_with_double_wind(
                    lut, &c, &codes, reds, true, &melds, w as u8, false, &dora, false, riichi,
                    false, pw, rw, dw4
                )
            );
            assert_eq!(
                ptm1,
                fast_score_14_with_double_wind(
                    lut,
                    &c,
                    &codes,
                    reds - 1,
                    true,
                    &melds,
                    w as u8,
                    false,
                    &dora,
                    true,
                    riichi,
                    false,
                    pw,
                    rw,
                    dw4
                )
            );
            assert_eq!(
                prm1,
                fast_score_14_with_double_wind(
                    lut,
                    &c,
                    &codes,
                    reds - 1,
                    true,
                    &melds,
                    w as u8,
                    false,
                    &dora,
                    false,
                    riichi,
                    false,
                    pw,
                    rw,
                    dw4
                )
            );
            checked += 1;
        }
    }

    #[test]
    fn single_suit_shanten_cache_3p_matches_shanten_3p_exhaustively() {
        let lut = luts();
        let valid_kinds: [usize; 27] = [
            0, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
            29, 30, 31, 32, 33,
        ];
        // Include hands rich in 1m/9m where 4P shanten_cache would falsely treat 1m+2m/3m sequences.
        let mut state: u64 = 0x5A17_A391_C0DE_BEEF;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        for case in 0..64 {
            let n_meld = case % 4;
            let n_tiles = 3 * (4 - n_meld) + 1;
            let mut c = [0u8; 34];
            if case % 2 == 0 {
                // Seed 1m and 9m heavily to stress suit-0 closed-form DP.
                c[0] = (next() % 4) as u8;
                c[8] = (next() % 4) as u8;
            }
            let mut total: usize = c.iter().map(|&x| usize::from(x)).sum();
            while total > n_tiles {
                if c[0] > 0 {
                    c[0] -= 1;
                } else {
                    c[8] -= 1;
                }
                total -= 1;
            }
            while total < n_tiles {
                let k = valid_kinds[(next() as usize) % 27];
                if c[k] < 4 {
                    c[k] += 1;
                    total += 1;
                }
            }
            let codes = encode34(&c);
            let cache = lut.shanten_cache_3p(&c, &codes, n_meld);

            for &t in &valid_kinds {
                if c[t] < 4 {
                    let mut c2 = c;
                    let mut codes2 = codes;
                    c2[t] += 1;
                    codes2[(t / 9).min(3)] += POW34[t];
                    let expected = lut.shanten_3p(&c2, &codes2, n_meld);
                    assert_eq!(cache.shanten_after_add(lut, &c, &codes, t), expected);
                    let added = cache.with_tile_added(lut, &c, &codes, t);
                    for &d in &valid_kinds {
                        if c2[d] > 0 {
                            let mut c3 = c2;
                            let mut codes3 = codes2;
                            c3[d] -= 1;
                            codes3[(d / 9).min(3)] -= POW34[d];
                            assert_eq!(
                                added.shanten_after_sub(lut, &c2, &codes2, d),
                                lut.shanten_3p(&c3, &codes3, n_meld)
                            );
                        }
                    }
                }
                if c[t] > 0 {
                    let mut c2 = c;
                    let mut codes2 = codes;
                    c2[t] -= 1;
                    codes2[(t / 9).min(3)] -= POW34[t];
                    assert_eq!(
                        cache.shanten_after_sub(lut, &c, &codes, t),
                        lut.shanten_3p(&c2, &codes2, n_meld)
                    );
                    let subbed = cache.with_tile_removed(lut, &c, &codes, t);
                    for &add_t in &valid_kinds {
                        if add_t != t && c[add_t] < 4 {
                            let mut c3 = c2;
                            let mut codes3 = codes2;
                            c3[add_t] += 1;
                            codes3[(add_t / 9).min(3)] += POW34[add_t];
                            let expected = lut.shanten_3p(&c3, &codes3, n_meld);
                            assert_eq!(
                                cache.shanten_after_swap(lut, &c, &codes, t, add_t),
                                expected
                            );
                            assert_eq!(
                                subbed.shanten_after_add(lut, &c2, &codes2, add_t),
                                expected
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fast_score_14_3p_applies_kita_dora_without_creating_yaku() {
        let lut = luts();
        // Open hand with no yaku: Pon of 2p + 345p 456s 78s (wait 6s/9s) + 11p.
        let mut c13 = [0u8; 34];
        c13[9] = 2; // 1p pair
        c13[11] = 1;
        c13[12] = 1;
        c13[13] = 1; // 345p
        c13[21] = 1;
        c13[22] = 1;
        c13[23] = 1; // 456s
        c13[24] = 1;
        c13[25] = 1; // 78s waiting on 6s(23) or 9s(26)
        let codes13 = encode34(&c13);
        let melds = [CompactMeld {
            kind: 1,       // Pon
            tile_kind: 10, // 2p
            has_red: false,
            non_green_or_red5s: true,
        }];
        let mut dora = [0u8; 34];
        dora[30] = 1; // North is dora (West indicator)

        // Ron on 9s: has 1p/9s so no tanyao, open so no menzen tsumo -> NO yaku even with 2 Kitas!
        let no_yaku = fast_score_14_3p(
            lut, &c13, &codes13, 0, false, &melds, 26, false, &dora, false, false, false, 1, 0,
            true, 0, 0, 2,
        );
        assert!(!no_yaku.is_win);

        // Now Ron on 6s with closed hand (remove melds -> replace with concealed 222p -> menzen tsumo + 2 Kitas * (1+1) = +4 dora):
        let mut closed = c13;
        closed[10] = 3;
        let closed_codes = encode34(&closed);
        let with_kita = fast_score_14_3p(
            lut,
            &closed,
            &closed_codes,
            0,
            false,
            &[],
            23,
            false,
            &dora,
            true,
            false,
            false,
            1,
            0,
            true,
            0,
            0,
            2,
        );
        assert!(with_kita.is_win);
        // Menzen tsumo (1) + 2 Kitas * (1 base + 1 North dora) = 5 han.
        assert_eq!(with_kita.han, 5);
    }

    #[test]
    fn check_riichi_candidates_3p_rejects_absent_manzu_waits() {
        // 1m(0) 1m(0) 1m(0)? No: 1m(0) + 9m(8) isolated: 123p 456p 789p 123s 1m 9m -> discarding 9m leaves tanki on 1m (valid in 3P!).
        // Contrast: 123p 456p 789p 22s 1m 1m 1m? Wait: a hand whose ONLY 4P wait is 2m is impossible in 3P because 3m cannot exist.
        // Instead verify `check_riichi_candidates_3p` rejects any hand containing 2m..8m and accepts valid 1m/9m tanki!
        let valid_hand: Vec<u8> = vec![
            36, 40, 44, // 123p
            48, 52, 56, // 456p
            60, 64, 68, // 789p
            72, 76, 80, // 123s
            0, 32, // 1m, 9m -> discarding either waits on the other (tanki)
        ];
        let cands = check_riichi_candidates_3p(&valid_hand);
        assert_eq!(cands, vec![0, 32]);

        // Hand containing 2m (tile id 4) is rejected in 3P mode.
        let invalid_hand: Vec<u8> = vec![36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 0, 4];
        assert!(check_riichi_candidates_3p(&invalid_hand).is_empty());
    }

    #[test]
    fn fast_score_14_3p_rejects_impossible_five_norths_and_absent_manzu() {
        let lut = luts();
        // 2 Norths in hand + 2 extracted Kitas + winning on a 5th North is physically impossible!
        let mut c13 = [0u8; 34];
        c13[30] = 2; // North pair
        c13[10] = 2; // 2p pair
        c13[12] = 1;
        c13[13] = 1;
        c13[14] = 1; // 456p
        c13[18] = 1;
        c13[19] = 1;
        c13[20] = 1; // 123s
        c13[21] = 1;
        c13[22] = 1;
        c13[23] = 1; // 456s
        let codes13 = encode34(&c13);
        let dora = [0u8; 34];

        let five_norths = fast_score_14_3p(
            lut,
            &c13,
            &codes13,
            0,
            false,
            &[],
            30,
            false,
            &dora,
            true,
            false,
            false,
            1,
            0,
            true,
            0,
            0,
            2,
        );
        assert!(!five_norths.is_win);
        let pair_five = fast_score_14_tsumo_ron_pair_3p(
            lut,
            &c13,
            &codes13,
            0,
            false,
            &[],
            30,
            false,
            &dora,
            false,
            false,
            1,
            0,
            true,
            0,
            0,
            true,
            false,
            2,
        );
        assert!(!pair_five.0.is_win && !pair_five.1.is_win);

        // With kita_count = 1 (total 4 Norths: 2 concealed + 1 win + 1 Kita), Tsumo IS legal!
        let four_norths = fast_score_14_3p(
            lut,
            &c13,
            &codes13,
            0,
            false,
            &[],
            30,
            false,
            &dora,
            true,
            false,
            false,
            1,
            0,
            true,
            0,
            0,
            1,
        );
        assert!(four_norths.is_win);

        // Winning on absent 2m..8m is always rejected in 3P.
        let absent_win = fast_score_14_3p(
            lut,
            &c13,
            &codes13,
            0,
            false,
            &[],
            4,
            false,
            &dora,
            true,
            false,
            false,
            1,
            0,
            true,
            0,
            0,
            0,
        );
        assert!(!absent_win.is_win);
    }

    #[test]
    fn is_tenpai_with_owned_rejects_fifth_copy_pseudo_waits_and_wait_mask_34_3p_matches_4p_filtered()
     {
        let lut = luts();
        // Open Pon of 1p + concealed 1p + 456p + 789p + 123s: all 4 copies of 1p are owned!
        let mut c10 = [0u8; 34];
        c10[9] = 1;
        c10[12] = 1;
        c10[13] = 1;
        c10[14] = 1;
        c10[15] = 1;
        c10[16] = 1;
        c10[17] = 1;
        c10[18] = 1;
        c10[19] = 1;
        c10[20] = 1;
        let codes10 = encode34(&c10);
        let mut owned = c10;
        owned[9] += 3; // open 1p Pon
        assert!(!lut.is_tenpai_with_owned(&c10, &codes10, 1, &owned, true));
        assert!(!lut.is_tenpai_with_owned(&c10, &codes10, 1, &owned, false));

        // Exhaustive parity between specialized `wait_mask_34_3p` and `wait_mask_34 & !SANMA_ABSENT_MASK34`
        // across Manzu-heavy, Chiitoi, Kokushi, and open hands.
        let mut rng = 0x5A17_93E1_2B4Cu64;
        let valid_kinds: Vec<usize> = (0..34).filter(|k| !(1..=7).contains(k)).collect();
        for n_meld in 0..=3usize {
            let tiles_needed = 3 * (4 - n_meld) + 1;
            for _ in 0..200 {
                let mut c = [0u8; 34];
                let mut placed = 0usize;
                while placed < tiles_needed {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let k = valid_kinds[(rng >> 33) as usize % valid_kinds.len()];
                    if c[k] < 4 {
                        c[k] += 1;
                        placed += 1;
                    }
                }
                let codes = encode34(&c);
                let fast = lut.wait_mask_34_3p(&c, &codes, n_meld, &c);
                let ref_mask =
                    lut.wait_mask_34(&c, &codes, n_meld, &c) & !crate::bitpack::SANMA_ABSENT_MASK34;
                assert_eq!(fast, ref_mask);
            }
        }
    }
}
