//! Native Rust replay analytics & hand-structure operators for Bakkai AI Arena.
//!
//! Exposes reusable tile-level evaluators (`count_hand_blocks`, `classify_wait_shape`,
//! `classify_suji_danger`) plus compiled causal replay extractors
//! (`extract_match_analytics_mjai`, `extract_match_analytics_bkr`) powered directly by
//! `arena-lut` (O(1) MahJax base-5 shanten/wait-mask LUTs and `HandEvaluator` / `HandEvaluator3P`).

use std::collections::BTreeMap;

use arena_lut::evaluator::{HandEvaluator, HandEvaluator3P};
use arena_lut::lut::{
    POW34, dora_next_kind, dora_next_kind_sanma, encode34, fast_wait_shapes, luts,
};
use arena_lut::types::{Conditions, Meld, MeldType, Wind};
use arena_lut::yaku::{ID_PINFU, ID_TANYAO};
use arena_replay::{BkrDocument, bkr_to_mjai, parse_mjai_jsonl};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde_json::Value;

const SUJI_GENBUTSU: u8 = 0;
const SUJI_SAFE: u8 = 1;
const SUJI_MUSUJI: u8 = 2;

fn val_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

#[inline]
fn is_sanma_absent_kind(k: usize) -> bool {
    (1..=7).contains(&k)
}

#[inline]
fn suit_index(k: usize) -> usize {
    (k / 9).min(3)
}

fn parse_mjai_tile(raw: &str) -> Option<(usize, bool)> {
    let s = raw.trim();
    match s {
        "E" | "1z" => return Some((27, false)),
        "S" | "2z" => return Some((28, false)),
        "W" | "3z" => return Some((29, false)),
        "N" | "4z" => return Some((30, false)),
        "P" | "5z" => return Some((31, false)),
        "F" | "6z" => return Some((32, false)),
        "C" | "7z" => return Some((33, false)),
        _ => {}
    }
    let bytes = s.as_bytes();
    if bytes.len() != 2 && !(bytes.len() == 3 && bytes[2] == b'r') {
        return None;
    }
    let d = bytes[0];
    if !d.is_ascii_digit() {
        return None;
    }
    let base = match bytes[1] {
        b'm' => 0usize,
        b'p' => 9usize,
        b's' => 18usize,
        _ => return None,
    };
    if d == b'0' {
        if bytes.len() == 2 {
            Some((base + 4, true))
        } else {
            None
        }
    } else if (b'1'..=b'9').contains(&d) {
        let is_red = bytes.len() == 3 && d == b'5';
        Some((base + usize::from(d - b'1'), is_red))
    } else {
        None
    }
}

struct CopyPool {
    used: [[bool; 4]; 34],
}

impl CopyPool {
    fn new() -> Self {
        Self {
            used: [[false; 4]; 34],
        }
    }

    fn alloc(&mut self, kind: usize, is_red: bool) -> u8 {
        let is_five = matches!(kind, 4 | 13 | 22);
        let order: &[usize] = match (is_five, is_red) {
            (true, true) => &[0, 1, 2, 3],
            (true, false) => &[1, 2, 3, 0],
            (false, _) => &[0, 1, 2, 3],
        };
        for &slot in order {
            if !self.used[kind][slot] {
                self.used[kind][slot] = true;
                return (kind * 4 + slot) as u8;
            }
        }
        (kind * 4 + usize::from(is_five && !is_red)) as u8
    }
}

fn take_tid(tids: &mut Vec<u8>, kind: usize, is_red: bool) -> Option<u8> {
    let is_five = matches!(kind, 4 | 13 | 22);
    if is_five {
        let red_tid = (kind * 4) as u8;
        if let Some(pos) = tids.iter().position(|&t| {
            usize::from(t / 4) == kind && if is_red { t == red_tid } else { t != red_tid }
        }) {
            return Some(tids.swap_remove(pos));
        }
    }
    let pos = tids.iter().position(|&t| usize::from(t / 4) == kind)?;
    Some(tids.swap_remove(pos))
}

fn best_suit_blocks(c: &mut [u8; 9], start: usize) -> (u8, u8) {
    let mut i = start;
    while i < 9 && c[i] == 0 {
        i += 1;
    }
    if i >= 9 {
        return (0, 0);
    }
    let mut best = best_suit_blocks(c, i + 1);
    if c[i] >= 3 {
        c[i] -= 3;
        let (m, t) = best_suit_blocks(c, i);
        c[i] += 3;
        let cand = (m + 1, t);
        if cand > best {
            best = cand;
        }
    }
    if i <= 6 && c[i] >= 1 && c[i + 1] >= 1 && c[i + 2] >= 1 {
        c[i] -= 1;
        c[i + 1] -= 1;
        c[i + 2] -= 1;
        let (m, t) = best_suit_blocks(c, i);
        c[i] += 1;
        c[i + 1] += 1;
        c[i + 2] += 1;
        let cand = (m + 1, t);
        if cand > best {
            best = cand;
        }
    }
    if c[i] >= 2 {
        c[i] -= 2;
        let (m, t) = best_suit_blocks(c, i);
        c[i] += 2;
        let cand = (m, t + 1);
        if cand > best {
            best = cand;
        }
    }
    if i <= 7 && c[i] >= 1 && c[i + 1] >= 1 {
        c[i] -= 1;
        c[i + 1] -= 1;
        let (m, t) = best_suit_blocks(c, i);
        c[i] += 1;
        c[i + 1] += 1;
        let cand = (m, t + 1);
        if cand > best {
            best = cand;
        }
    }
    if i <= 6 && c[i] >= 1 && c[i + 2] >= 1 {
        c[i] -= 1;
        c[i + 2] -= 1;
        let (m, t) = best_suit_blocks(c, i);
        c[i] += 1;
        c[i + 2] += 1;
        let cand = (m, t + 1);
        if cand > best {
            best = cand;
        }
    }
    best
}

/// Optimal standard-form block count (`n_melds + melds + pairs/taatsu`), prioritizing complete
/// melds first and proto-melds/pairs second so 4-tile stretches like `1234m` count as 1 block.
pub fn count_hand_blocks_core(counts_34: &[u8; 34], n_melds: usize) -> u8 {
    let mut melds = n_melds.min(4) as u8;
    let mut taatsu = 0u8;
    for s in 0..3 {
        let mut suit = [0u8; 9];
        suit.copy_from_slice(&counts_34[s * 9..s * 9 + 9]);
        let (m, t) = best_suit_blocks(&mut suit, 0);
        melds = melds.saturating_add(m);
        taatsu = taatsu.saturating_add(t);
    }
    for &cnt in &counts_34[27..34] {
        if cnt >= 3 {
            melds = melds.saturating_add(1);
        } else if cnt == 2 {
            taatsu = taatsu.saturating_add(1);
        }
    }
    melds.saturating_add(taatsu)
}

#[inline]
pub fn classify_suji_code(tile_34: usize, river_mask: u64, passed_mask: u64) -> u8 {
    if tile_34 >= 34 {
        return SUJI_MUSUJI;
    }
    let safe = river_mask | passed_mask;
    if (safe & (1u64 << tile_34)) != 0 {
        return SUJI_GENBUTSU;
    }
    if tile_34 >= 27 {
        return SUJI_MUSUJI;
    }
    let base = (tile_34 / 9) * 9;
    let r = tile_34 % 9;
    let has = |idx: usize| (safe & (1u64 << idx)) != 0;
    let is_suji = match r {
        0..=2 => has(base + r + 3),
        6..=8 => has(base + r - 3),
        _ => has(base + r - 3) && has(base + r + 3),
    };
    if is_suji { SUJI_SAFE } else { SUJI_MUSUJI }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WaitShapeSummary {
    pub wait_mask: u64,
    pub wait_kinds: u8,
    pub max_wait_tiles: u8,
    pub has_ryanmen: bool,
    pub has_shanpon: bool,
    pub has_kanchan: bool,
    pub has_penchan: bool,
    pub has_tanki: bool,
    pub has_kokushi: bool,
    pub is_chiitoi_only: bool,
    pub is_good_wait: bool,
}

#[inline]
fn calc_shanten(counts: &[u8; 34], codes: &[u32; 4], n_meld: usize, is_sanma: bool) -> i8 {
    let lut = luts();
    if is_sanma {
        lut.shanten_3p(counts, codes, n_meld)
    } else {
        lut.shanten(counts, codes, n_meld)
    }
}

#[inline]
fn calc_wait_mask(
    counts: &[u8; 34],
    codes: &[u32; 4],
    n_meld: usize,
    owned: &[u8; 34],
    is_sanma: bool,
) -> u64 {
    let lut = luts();
    let raw = if is_sanma {
        lut.wait_mask_34_3p(counts, codes, n_meld, owned)
    } else {
        lut.wait_mask_34(counts, codes, n_meld, owned)
    };
    if is_sanma {
        raw & !(0b111_1111u64 << 1)
    } else {
        raw
    }
}

pub fn classify_wait_shape_core(
    counts_34: &[u8; 34],
    n_meld: usize,
    owned_34: &[u8; 34],
    is_sanma: bool,
) -> WaitShapeSummary {
    let codes = encode34(counts_34);
    let mask = calc_wait_mask(counts_34, &codes, n_meld, owned_34, is_sanma);
    let mut out = WaitShapeSummary {
        wait_mask: mask,
        ..Default::default()
    };
    if mask == 0 {
        return out;
    }
    let lut = luts();
    let mut any_standard = false;
    let mut any_chiitoi = false;
    let mut bits = mask;
    while bits != 0 {
        let k = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        if k >= 34 || (is_sanma && is_sanma_absent_kind(k)) {
            continue;
        }
        out.wait_kinds = out.wait_kinds.saturating_add(1);
        out.max_wait_tiles = out
            .max_wait_tiles
            .saturating_add(4u8.saturating_sub(owned_34[k]));
        let flags = fast_wait_shapes(lut, counts_34, &codes, n_meld, k as u8);
        out.has_ryanmen |= flags[0];
        out.has_shanpon |= flags[1];
        out.has_kanchan |= flags[2];
        out.has_penchan |= flags[3];
        out.has_tanki |= flags[4];
        out.has_kokushi |= flags[5] || flags[6];
        let mut c14 = *counts_34;
        c14[k] += 1;
        let mut codes14 = codes;
        codes14[suit_index(k)] += POW34[k];
        if lut.is_standard_agari(&c14, &codes14) {
            any_standard = true;
        } else if n_meld == 0 && c14.iter().filter(|&&x| x == 2).count() == 7 {
            any_chiitoi = true;
        }
    }
    out.is_chiitoi_only = any_chiitoi && !any_standard && !out.has_kokushi;
    out.is_good_wait = out.max_wait_tiles >= 5;
    out
}

fn eval_hand_win_yaku(
    closed_tids: &[u8],
    melds: &[Meld],
    win_tid: u8,
    cond: Conditions,
    is_sanma: bool,
) -> (bool, bool, bool) {
    let res = if is_sanma {
        let ev = HandEvaluator3P::new(closed_tids.to_vec(), melds.to_vec());
        ev.calc(win_tid, Vec::new(), Vec::new(), Some(cond))
    } else {
        let ev = HandEvaluator::new(closed_tids.to_vec(), melds.to_vec());
        ev.calc(win_tid, Vec::new(), Vec::new(), Some(cond))
    };
    let has_pinfu = res.yaku.contains(&ID_PINFU);
    let has_tanyao = res.yaku.contains(&ID_TANYAO);
    (res.is_win, has_pinfu, has_tanyao)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal analytics helper mirroring flat per-kyoku evaluation inputs"
)]
fn has_closed_ron_yaku(
    closed_tids: &[u8],
    melds: &[Meld],
    wait_mask: u64,
    seat_wind: Wind,
    round_wind: Wind,
    kita_count: u8,
    np_cnt: usize,
    is_sanma: bool,
) -> bool {
    let cond = Conditions {
        tsumo: false,
        riichi: false,
        player_wind: seat_wind,
        round_wind,
        kita_count,
        is_sanma,
        num_players: np_cnt as u8,
        ..Default::default()
    };
    let ev4 = if !is_sanma {
        Some(HandEvaluator::new(closed_tids.to_vec(), melds.to_vec()))
    } else {
        None
    };
    let ev3 = if is_sanma {
        Some(HandEvaluator3P::new(closed_tids.to_vec(), melds.to_vec()))
    } else {
        None
    };
    let mut bits = wait_mask;
    while bits != 0 {
        let k = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        if k >= 34 || (is_sanma && is_sanma_absent_kind(k)) {
            continue;
        }
        // Pick a copy index not equal to red-five (slot 3) so red dora cannot be mistaken for yaku.
        let win_tid = (k * 4 + 3) as u8;
        let is_win = if let Some(ref e) = ev4 {
            e.calc(win_tid, Vec::new(), Vec::new(), Some(cond)).is_win
        } else if let Some(ref e) = ev3 {
            e.calc(win_tid, Vec::new(), Vec::new(), Some(cond)).is_win
        } else {
            false
        };
        if is_win {
            return true;
        }
    }
    false
}

fn ranks_from_scores(scores: &[i64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].cmp(&scores[a]).then_with(|| a.cmp(&b)));
    let mut out = vec![scores.len(); scores.len()];
    for (idx, seat) in order.into_iter().enumerate() {
        out[seat] = idx + 1;
    }
    out
}

fn wind_from_str(s: &str) -> Wind {
    match s.trim().to_ascii_uppercase().as_str() {
        "S" => Wind::South,
        "W" => Wind::West,
        "N" => Wind::North,
        _ => Wind::East,
    }
}

#[derive(Debug, Clone, Default)]
struct SeatStatsRaw {
    kyokus: i64,
    discards: i64,
    tedashi: i64,
    open_hands: i64,
    open_melds: i64,
    riichi: i64,
    facing_riichi: i64,
    pushes: i64,
    folds: i64,
    wins: i64,
    win_pts_sum: i64,
    deal_ins: i64,
    deal_in_pts_sum: i64,
    tenpai_kyokus: i64,
    mangan_wins: i64,
    tsumo_wins: i64,
    dama_wins: i64,
    riichi_wins: i64,
    open_wins: i64,
    win_turn_sum: i64,
    riichi_turn_sum: i64,
    first_riichi: i64,
    ryukyoku_kyokus: i64,
    ryukyoku_tenpai: i64,
    deal_in_after_riichi: i64,
    deal_in_while_open: i64,
    max_win_pts: i64,
    haneman_wins: i64,
    yakuman_wins: i64,
    chi_count: i64,
    pon_count: i64,
    kan_count: i64,
    open_win_pts_sum: i64,
    riichi_win_pts_sum: i64,
    chase_riichi: i64,
    riichi_battles: i64,
    riichi_battle_wins: i64,
    push_deal_ins: i64,
    oras_games: i64,
    oras_rank_ups: i64,
    tsumo_hit_count: i64,
    tsumo_hit_pts_sum: i64,
    oya_kyokus: i64,
    oya_wins: i64,
    haipai_dora_sum: i64,
    haipai_dora3_plus: i64,
    ippatsu_wins: i64,
    ippatsu_tsumo_wins: i64,
    ura_eligible_wins: i64,
    ura_hit_wins: i64,
    ura_dora_sum: i64,
    // v3 native Rust hand-evaluation counters
    v3_kyokus: i64,
    haipai_shanten_sum: i64,
    good_haipai_count: i64,
    bad_haipai_count: i64,
    draw_eff_trials: i64,
    draw_eff_hits: i64,
    draw_eff_exp_x10000: i64,
    shanten_eval_discards: i64,
    shanten_backtracks: i64,
    six_block_kyokus: i64,
    six_block_kept: i64,
    tenpai_shape_samples: i64,
    good_wait_tenpai: i64,
    yaku_tenpai_kyokus: i64,
    dama_tenpai_kyokus: i64,
    dama_to_riichi_kyokus: i64,
    yaku_eval_wins: i64,
    pinfu_wins: i64,
    tanpin_wins: i64,
    musuji_pushes: i64,
    musuji_deal_ins: i64,
    riichi_battle_exp_wins_x10000: i64,
}

impl SeatStatsRaw {
    fn to_py_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        macro_rules! put {
            ($($field:ident),* $(,)?) => {
                $(d.set_item(stringify!($field), self.$field)?;)*
            };
        }
        put!(
            kyokus,
            discards,
            tedashi,
            open_hands,
            open_melds,
            riichi,
            facing_riichi,
            pushes,
            folds,
            wins,
            win_pts_sum,
            deal_ins,
            deal_in_pts_sum,
            tenpai_kyokus,
            mangan_wins,
            tsumo_wins,
            dama_wins,
            riichi_wins,
            open_wins,
            win_turn_sum,
            riichi_turn_sum,
            first_riichi,
            ryukyoku_kyokus,
            ryukyoku_tenpai,
            deal_in_after_riichi,
            deal_in_while_open,
            max_win_pts,
            haneman_wins,
            yakuman_wins,
            chi_count,
            pon_count,
            kan_count,
            open_win_pts_sum,
            riichi_win_pts_sum,
            chase_riichi,
            riichi_battles,
            riichi_battle_wins,
            push_deal_ins,
            oras_games,
            oras_rank_ups,
            tsumo_hit_count,
            tsumo_hit_pts_sum,
            oya_kyokus,
            oya_wins,
            haipai_dora_sum,
            haipai_dora3_plus,
            ippatsu_wins,
            ippatsu_tsumo_wins,
            ura_eligible_wins,
            ura_hit_wins,
            ura_dora_sum,
            v3_kyokus,
            haipai_shanten_sum,
            good_haipai_count,
            bad_haipai_count,
            draw_eff_trials,
            draw_eff_hits,
            draw_eff_exp_x10000,
            shanten_eval_discards,
            shanten_backtracks,
            six_block_kyokus,
            six_block_kept,
            tenpai_shape_samples,
            good_wait_tenpai,
            yaku_tenpai_kyokus,
            dama_tenpai_kyokus,
            dama_to_riichi_kyokus,
            yaku_eval_wins,
            pinfu_wins,
            tanpin_wins,
            musuji_pushes,
            musuji_deal_ins,
            riichi_battle_exp_wins_x10000,
        );
        Ok(d)
    }
}

#[derive(Clone, Copy)]
struct BattleSnapshot {
    seat: usize,
    exp_x10000: i64,
}

#[inline]
fn seat_index_opt(ev: &Value, key: &str, np_cnt: usize) -> Option<usize> {
    let raw = ev.get(key)?.as_i64()?;
    if raw >= 0 && (raw as usize) < np_cnt {
        Some(raw as usize)
    } else {
        None
    }
}

fn compute_unseen_ukeire(
    closed: &[u8; 34],
    codes: &[u32; 4],
    n_melds: usize,
    owned: &[u8; 34],
    public_counts: &[u8; 34],
    sh_before: i8,
    is_sanma: bool,
) -> (u32, u32) {
    let mut unseen = [0u8; 34];
    let mut unseen_total = 0u32;
    for k in 0..34 {
        if is_sanma && is_sanma_absent_kind(k) {
            continue;
        }
        let seen = closed[k].saturating_add(public_counts[k]);
        let rem = 4u8.saturating_sub(seen);
        unseen[k] = rem;
        unseen_total += u32::from(rem);
    }
    if unseen_total == 0 {
        return (0, 0);
    }
    if sh_before == 0 {
        let mask = calc_wait_mask(closed, codes, n_melds, owned, is_sanma);
        let mut eff = 0u32;
        let mut bits = mask;
        while bits != 0 {
            let k = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if k < 34 {
                eff += u32::from(unseen[k]);
            }
        }
        return (eff, unseen_total);
    }
    let mut c_try = *closed;
    let mut codes_try = *codes;
    let mut eff = 0u32;
    for k in 0..34 {
        if unseen[k] == 0 || c_try[k] >= 4 {
            continue;
        }
        let s_idx = suit_index(k);
        c_try[k] += 1;
        codes_try[s_idx] += POW34[k];
        let sh_after = calc_shanten(&c_try, &codes_try, n_melds, is_sanma);
        c_try[k] -= 1;
        codes_try[s_idx] -= POW34[k];
        if sh_after < sh_before {
            eff += u32::from(unseen[k]);
        }
    }
    (eff, unseen_total)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal analytics helper borrowing disjoint per-kyoku battle state slices"
)]
fn snapshot_riichi_battle(
    riichi_seats: &[usize],
    riichi_wait_masks: &[u64],
    hand_valid: &[bool],
    closed_counts: &[[u8; 34]],
    public_counts: &[u8; 34],
    river_masks: &[u64],
    live_wall: u32,
    np_cnt: usize,
    is_sanma: bool,
) -> Vec<BattleSnapshot> {
    let k = riichi_seats.len();
    if k < 2 || !riichi_seats.iter().all(|&s| hand_valid[s]) {
        return Vec::new();
    }
    // Pool remaining outside public reveals and all locked riichi hands.
    let mut deck_rem = [0u8; 34];
    let mut deck_total = 0u32;
    for tile in 0..34 {
        if is_sanma && is_sanma_absent_kind(tile) {
            continue;
        }
        let mut used = public_counts[tile];
        for &rs in riichi_seats {
            used = used.saturating_add(closed_counts[rs][tile]);
        }
        let rem = 4u8.saturating_sub(used);
        deck_rem[tile] = rem;
        deck_total += u32::from(rem);
    }
    if deck_total == 0 {
        return riichi_seats
            .iter()
            .map(|&seat| BattleSnapshot {
                seat,
                exp_x10000: 0,
            })
            .collect();
    }
    let mut weights = Vec::with_capacity(k);
    let mut w_sum = 0.0f64;
    for &rs in riichi_seats {
        let mask = riichi_wait_masks[rs];
        let mut outs = 0u32;
        let mut bits = mask;
        while bits != 0 {
            let t = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if t < 34 {
                outs += u32::from(deck_rem[t]);
            }
        }
        // Furiten declarers can only win via self-draw (tsumo) instead of any riichi seat's discard.
        let furiten = (mask & river_masks[rs]) != 0;
        let eff_w = if furiten {
            f64::from(outs) / (k as f64)
        } else {
            f64::from(outs)
        };
        weights.push((rs, eff_w));
        w_sum += eff_w;
    }
    if w_sum <= 1e-9 {
        return riichi_seats
            .iter()
            .map(|&seat| BattleSnapshot {
                seat,
                exp_x10000: 0,
            })
            .collect();
    }
    // Effective remaining tile revelations from locked riichi seats before exhaustive draw.
    let d_eff = f64::from(live_wall) * (k as f64 / np_cnt as f64);
    let step_hit = (w_sum / f64::from(deck_total)).clamp(0.0, 0.95);
    let p_any = 1.0 - (1.0 - step_hit).powf(d_eff);
    weights
        .into_iter()
        .map(|(seat, w)| BattleSnapshot {
            seat,
            exp_x10000: ((p_any * (w / w_sum)) * 10_000.0).round() as i64,
        })
        .collect()
}

type PairDealInRow = (usize, usize, i64, i64);
type MatchAnalyticsRaw = (Vec<SeatStatsRaw>, Vec<PairDealInRow>);

fn extract_match_analytics_core(events: &[Value], num_players: usize) -> MatchAnalyticsRaw {
    let np_cnt = if num_players == 3 { 3 } else { 4 };
    let is_sanma = np_cnt == 3;
    let mut stats = vec![SeatStatsRaw::default(); np_cnt];
    let mut pair_deal_ins: BTreeMap<(usize, usize), (i64, i64)> = BTreeMap::new();

    let mut oya = 0usize;
    let mut round_wind = Wind::East;
    let mut honba_remaining = 0i64;
    let mut kyotaku_pts = 0i64;
    let mut live_wall = if is_sanma { 55u32 } else { 70u32 };
    let mut any_call_so_far = false;
    let mut any_riichi_accepted = false;
    let mut discards_in_kyoku = vec![0i64; np_cnt];
    let mut hand_opened = vec![false; np_cnt];
    let mut riichi_declared_or_active = vec![false; np_cnt];
    let mut riichi_active = vec![false; np_cnt];
    let mut is_double_riichi = vec![false; np_cnt];
    let mut pending_reach_decl = vec![false; np_cnt];
    let mut riichi_recorded = vec![false; np_cnt];
    let mut tenpai_recorded = vec![false; np_cnt];
    let mut tenpai_shape_recorded = vec![false; np_cnt];
    let mut yaku_tenpai_recorded = vec![false; np_cnt];
    let mut was_dama = vec![false; np_cnt];
    let mut dama_to_riichi_recorded = vec![false; np_cnt];
    let mut six_block_recorded = vec![false; np_cnt];
    let mut ippatsu_eligible = vec![false; np_cnt];
    let mut after_kan_or_kita = vec![false; np_cnt];
    let mut riichi_wait_masks = vec![0u64; np_cnt];
    let mut riichi_accepted_order: Vec<usize> = Vec::with_capacity(4);
    let mut latest_battle_snap: Vec<BattleSnapshot> = Vec::new();
    let mut kyoku_winners = vec![false; np_cnt];

    let mut copy_pool = CopyPool::new();
    let mut hand_valid = vec![false; np_cnt];
    let mut closed_counts = vec![[0u8; 34]; np_cnt];
    let mut closed_tids: Vec<Vec<u8>> = vec![Vec::with_capacity(14); np_cnt];
    let mut owned_counts = vec![[0u8; 34]; np_cnt];
    let mut melds: Vec<Vec<Meld>> = vec![Vec::with_capacity(4); np_cnt];
    let mut n_melds = vec![0usize; np_cnt];
    let mut kita_count = vec![0u8; np_cnt];
    let mut last_tsumo_tid = vec![None::<u8>; np_cnt];
    let mut public_counts = [0u8; 34];
    let mut river_masks = vec![0u64; np_cnt];
    let mut passed_after_r = vec![0u64; np_cnt];

    let mut last_discard_actor: Option<usize> = None;
    let mut last_discard_tid: Option<u8> = None;
    let mut last_discard_was_push = false;
    let mut last_discard_was_musuji = false;
    let mut last_event_was_kakan = false;
    let mut last_event_was_ankan = false;
    let mut last_event_was_kita = false;
    let mut pending_kita_clear_ippatsu = false;
    let mut kyoku_open = false;

    let mut cur_scores = vec![if is_sanma { 35_000i64 } else { 25_000i64 }; np_cnt];
    let mut oras_entered = false;
    let mut oras_start_ranks: Vec<usize> = Vec::new();

    let flush_kyoku_battles = |kyoku_open: &mut bool,
                               riichi_order: &[usize],
                               battle_snap: &[BattleSnapshot],
                               winners: &[bool],
                               stats: &mut [SeatStatsRaw]| {
        if !*kyoku_open {
            return;
        }
        if riichi_order.len() >= 2 {
            for &rs in riichi_order {
                stats[rs].riichi_battles += 1;
                if winners[rs] {
                    stats[rs].riichi_battle_wins += 1;
                }
            }
            for item in battle_snap {
                stats[item.seat].riichi_battle_exp_wins_x10000 += item.exp_x10000;
            }
        }
        *kyoku_open = false;
    };

    for ev in events {
        let Some(typ) = ev.get("type").and_then(Value::as_str) else {
            continue;
        };
        if pending_kita_clear_ippatsu && typ != "hora" {
            ippatsu_eligible.fill(false);
            pending_kita_clear_ippatsu = false;
        }
        match typ {
            "start_kyoku" => {
                flush_kyoku_battles(
                    &mut kyoku_open,
                    &riichi_accepted_order,
                    &latest_battle_snap,
                    &kyoku_winners,
                    &mut stats,
                );
                kyoku_open = true;
                for st in &mut stats {
                    st.kyokus += 1;
                }
                oya = seat_index_opt(ev, "oya", np_cnt).unwrap_or(0);
                stats[oya].oya_kyokus += 1;
                honba_remaining = ev.get("honba").and_then(Value::as_i64).unwrap_or(0).max(0);
                kyotaku_pts = ev
                    .get("kyotaku")
                    .and_then(Value::as_i64)
                    .unwrap_or(0)
                    .max(0)
                    * 1000;
                live_wall = if is_sanma { 55 } else { 70 };
                if let Some(arr) = ev.get("scores").and_then(Value::as_array)
                    && arr.len() >= np_cnt
                {
                    for s in 0..np_cnt {
                        if let Some(v) = arr[s].as_i64() {
                            cur_scores[s] = v;
                        }
                    }
                }
                let bakaze = ev.get("bakaze").and_then(Value::as_str).unwrap_or("E");
                round_wind = wind_from_str(bakaze);
                let kyoku_num = ev.get("kyoku").and_then(Value::as_i64).unwrap_or(1);
                if !oras_entered
                    && matches!(bakaze.trim().to_ascii_uppercase().as_str(), "S" | "W")
                    && kyoku_num >= np_cnt as i64
                {
                    oras_entered = true;
                    oras_start_ranks = ranks_from_scores(&cur_scores);
                }

                copy_pool = CopyPool::new();
                public_counts = [0u8; 34];
                let mut open_dora: Option<usize> = None;
                if let Some(dm) = ev.get("dora_marker").and_then(Value::as_str)
                    && let Some((dk, is_red)) = parse_mjai_tile(dm)
                {
                    let _ = copy_pool.alloc(dk, is_red);
                    public_counts[dk] = public_counts[dk].saturating_add(1);
                    open_dora = Some(if is_sanma {
                        dora_next_kind_sanma(dk as u8)
                    } else {
                        dora_next_kind(dk as u8)
                    });
                }

                for s in 0..np_cnt {
                    hand_valid[s] = false;
                    closed_counts[s] = [0u8; 34];
                    closed_tids[s].clear();
                    owned_counts[s] = [0u8; 34];
                    melds[s].clear();
                    n_melds[s] = 0;
                    kita_count[s] = 0;
                    last_tsumo_tid[s] = None;
                }

                if let Some(tehais) = ev.get("tehais").and_then(Value::as_array) {
                    for (s, th_val) in tehais.iter().take(np_cnt).enumerate() {
                        let Some(th) = th_val.as_array() else {
                            continue;
                        };
                        if th.len() != 13 {
                            continue;
                        }
                        let mut ok = true;
                        let mut d_cnt = 0i64;
                        let mut c_arr = [0u8; 34];
                        let mut tids = Vec::with_capacity(14);
                        for tile_v in th {
                            let Some(ts) = tile_v.as_str() else {
                                ok = false;
                                break;
                            };
                            let Some((k, is_red)) = parse_mjai_tile(ts) else {
                                ok = false;
                                break;
                            };
                            if (is_sanma && is_sanma_absent_kind(k)) || c_arr[k] >= 4 {
                                ok = false;
                                break;
                            }
                            c_arr[k] += 1;
                            tids.push(copy_pool.alloc(k, is_red));
                            if open_dora == Some(k) {
                                d_cnt += 1;
                            }
                            if is_red {
                                d_cnt += 1;
                            }
                        }
                        if ok {
                            hand_valid[s] = true;
                            closed_counts[s] = c_arr;
                            owned_counts[s] = c_arr;
                            closed_tids[s] = tids;
                            stats[s].haipai_dora_sum += d_cnt;
                            if d_cnt >= 3 {
                                stats[s].haipai_dora3_plus += 1;
                            }
                            let codes = encode34(&c_arr);
                            let sh = calc_shanten(&c_arr, &codes, 0, is_sanma);
                            if sh >= 0 {
                                stats[s].v3_kyokus += 1;
                                stats[s].haipai_shanten_sum += i64::from(sh);
                                if sh <= 2 {
                                    stats[s].good_haipai_count += 1;
                                }
                                if sh >= 5 {
                                    stats[s].bad_haipai_count += 1;
                                }
                            }
                        }
                    }
                }

                any_call_so_far = false;
                any_riichi_accepted = false;
                discards_in_kyoku.fill(0);
                hand_opened.fill(false);
                riichi_declared_or_active.fill(false);
                riichi_active.fill(false);
                is_double_riichi.fill(false);
                pending_reach_decl.fill(false);
                riichi_recorded.fill(false);
                tenpai_recorded.fill(false);
                tenpai_shape_recorded.fill(false);
                yaku_tenpai_recorded.fill(false);
                was_dama.fill(false);
                dama_to_riichi_recorded.fill(false);
                six_block_recorded.fill(false);
                ippatsu_eligible.fill(false);
                after_kan_or_kita.fill(false);
                riichi_wait_masks.fill(0);
                riichi_accepted_order.clear();
                latest_battle_snap.clear();
                kyoku_winners.fill(false);
                river_masks.fill(0);
                passed_after_r.fill(0);
                last_discard_actor = None;
                last_discard_tid = None;
                last_discard_was_push = false;
                last_discard_was_musuji = false;
                last_event_was_kakan = false;
                last_event_was_ankan = false;
                last_event_was_kita = false;
                pending_kita_clear_ippatsu = false;
            }
            "dora" => {
                if let Some(dm) = ev.get("dora_marker").and_then(Value::as_str)
                    && let Some((dk, is_red)) = parse_mjai_tile(dm)
                {
                    let _ = copy_pool.alloc(dk, is_red);
                    public_counts[dk] = public_counts[dk].saturating_add(1);
                }
            }
            "end_kyoku" | "end_game" => {
                flush_kyoku_battles(
                    &mut kyoku_open,
                    &riichi_accepted_order,
                    &latest_battle_snap,
                    &kyoku_winners,
                    &mut stats,
                );
            }
            "tsumo" => {
                live_wall = live_wall.saturating_sub(1);
                if let Some(actor) = seat_index_opt(ev, "actor", np_cnt)
                    && hand_valid[actor]
                {
                    if let Some(ps) = ev.get("pai").and_then(Value::as_str)
                        && let Some((k, is_red)) = parse_mjai_tile(ps)
                        && closed_counts[actor][k] < 4
                    {
                        let expected_13 = (4usize.saturating_sub(n_melds[actor])) * 3 + 1;
                        let cur_len = closed_tids[actor].len();
                        let mut eval_draw_sh: Option<i8> = None;
                        if cur_len == expected_13 {
                            let codes = encode34(&closed_counts[actor]);
                            let sh_before = calc_shanten(
                                &closed_counts[actor],
                                &codes,
                                n_melds[actor],
                                is_sanma,
                            );
                            if sh_before >= 0 {
                                let (eff, unseen_tot) = compute_unseen_ukeire(
                                    &closed_counts[actor],
                                    &codes,
                                    n_melds[actor],
                                    &owned_counts[actor],
                                    &public_counts,
                                    sh_before,
                                    is_sanma,
                                );
                                if unseen_tot > 0 && eff > 0 {
                                    stats[actor].draw_eff_trials += 1;
                                    let exp_scaled =
                                        ((f64::from(eff) / f64::from(unseen_tot)) * 10_000.0)
                                            .round() as i64;
                                    stats[actor].draw_eff_exp_x10000 += exp_scaled;
                                    eval_draw_sh = Some(sh_before);
                                }
                            }
                        }
                        let tid = copy_pool.alloc(k, is_red);
                        closed_counts[actor][k] += 1;
                        owned_counts[actor][k] = owned_counts[actor][k].saturating_add(1);
                        closed_tids[actor].push(tid);
                        last_tsumo_tid[actor] = Some(tid);
                        if let Some(sh_before) = eval_draw_sh {
                            let codes_after = encode34(&closed_counts[actor]);
                            let sh_after = calc_shanten(
                                &closed_counts[actor],
                                &codes_after,
                                n_melds[actor],
                                is_sanma,
                            );
                            if sh_after < sh_before {
                                stats[actor].draw_eff_hits += 1;
                            }
                        }
                    } else {
                        hand_valid[actor] = false;
                    }
                }
                last_discard_actor = None;
                last_discard_tid = None;
                last_discard_was_push = false;
                last_discard_was_musuji = false;
                last_event_was_kakan = false;
                last_event_was_ankan = false;
                last_event_was_kita = false;
            }
            "reach" => {
                if let Some(actor) = seat_index_opt(ev, "actor", np_cnt) {
                    pending_reach_decl[actor] = true;
                }
            }
            "reach_accepted" => {
                if let Some(actor) = seat_index_opt(ev, "actor", np_cnt) {
                    riichi_declared_or_active[actor] = true;
                    riichi_active[actor] = true;
                    pending_reach_decl[actor] = false;
                    kyotaku_pts += 1000;
                    cur_scores[actor] -= 1000;
                    ippatsu_eligible[actor] = true;
                    if was_dama[actor] && !dama_to_riichi_recorded[actor] {
                        dama_to_riichi_recorded[actor] = true;
                        stats[actor].dama_to_riichi_kyokus += 1;
                    }
                    if !riichi_recorded[actor] {
                        riichi_recorded[actor] = true;
                        stats[actor].riichi += 1;
                        stats[actor].riichi_turn_sum += discards_in_kyoku[actor].max(1);
                        if !any_riichi_accepted {
                            stats[actor].first_riichi += 1;
                        } else {
                            stats[actor].chase_riichi += 1;
                        }
                        if hand_valid[actor]
                            && closed_tids[actor].len()
                                == (4usize.saturating_sub(n_melds[actor])) * 3 + 1
                        {
                            let codes = encode34(&closed_counts[actor]);
                            riichi_wait_masks[actor] = calc_wait_mask(
                                &closed_counts[actor],
                                &codes,
                                n_melds[actor],
                                &owned_counts[actor],
                                is_sanma,
                            );
                        }
                        riichi_accepted_order.push(actor);
                        if riichi_accepted_order.len() >= 2 {
                            latest_battle_snap = snapshot_riichi_battle(
                                &riichi_accepted_order,
                                &riichi_wait_masks,
                                &hand_valid,
                                &closed_counts,
                                &public_counts,
                                &river_masks,
                                live_wall,
                                np_cnt,
                                is_sanma,
                            );
                        }
                    }
                    any_riichi_accepted = true;
                }
            }
            "dahai" => {
                let Some(actor) = seat_index_opt(ev, "actor", np_cnt) else {
                    continue;
                };
                let pai_str = ev.get("pai").and_then(Value::as_str).unwrap_or("");
                let parsed = parse_mjai_tile(pai_str);
                let t34 = parsed.map(|(k, _)| k);
                let tsumogiri = ev
                    .get("tsumogiri")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let rdecl = pending_reach_decl[actor];

                let mut other_r = 0usize;
                let mut safe_cnt = 0usize;
                let mut any_musuji = false;
                for o in 0..np_cnt {
                    if o != actor && riichi_declared_or_active[o] {
                        other_r += 1;
                        let code = t34.map_or(SUJI_MUSUJI, |k| {
                            classify_suji_code(k, river_masks[o], passed_after_r[o])
                        });
                        if code == SUJI_GENBUTSU {
                            safe_cnt += 1;
                        } else if code == SUJI_MUSUJI {
                            any_musuji = true;
                        }
                    }
                }
                let last_discard_pushed = other_r > 0 && safe_cnt < other_r;
                if rdecl {
                    if discards_in_kyoku[actor] == 0 && !any_call_so_far {
                        is_double_riichi[actor] = true;
                    }
                    riichi_declared_or_active[actor] = true;
                    pending_reach_decl[actor] = false;
                }
                let facing = (0..np_cnt).any(|o| o != actor && riichi_declared_or_active[o]);
                let own_locked = riichi_declared_or_active[actor] && !rdecl;
                let is_push = rdecl || last_discard_pushed;
                let is_musuji_push = rdecl || (other_r > 0 && any_musuji);

                stats[actor].discards += 1;
                discards_in_kyoku[actor] += 1;
                if !tsumogiri {
                    stats[actor].tedashi += 1;
                }
                if facing && !own_locked {
                    stats[actor].facing_riichi += 1;
                    if is_push {
                        stats[actor].pushes += 1;
                        if is_musuji_push {
                            stats[actor].musuji_pushes += 1;
                        }
                    } else {
                        stats[actor].folds += 1;
                    }
                }

                let expected_14 = (4usize.saturating_sub(n_melds[actor])) * 3 + 2;
                let pre_shanten = if !own_locked
                    && hand_valid[actor]
                    && closed_tids[actor].len() == expected_14
                {
                    let codes14 = encode34(&closed_counts[actor]);
                    Some(calc_shanten(
                        &closed_counts[actor],
                        &codes14,
                        n_melds[actor],
                        is_sanma,
                    ))
                } else {
                    None
                };

                let mut discarded_tid: Option<u8> = None;
                if let Some((k, is_red)) = parsed {
                    if hand_valid[actor] {
                        if closed_counts[actor][k] > 0
                            && let Some(tid) = take_tid(&mut closed_tids[actor], k, is_red)
                        {
                            closed_counts[actor][k] -= 1;
                            owned_counts[actor][k] = owned_counts[actor][k].saturating_sub(1);
                            discarded_tid = Some(tid);
                        } else {
                            hand_valid[actor] = false;
                        }
                    } else {
                        discarded_tid =
                            Some((k * 4 + usize::from(matches!(k, 4 | 13 | 22) && !is_red)) as u8);
                    }
                    public_counts[k] = public_counts[k].saturating_add(1);
                }

                let expected_13 = expected_14 - 1;
                if !own_locked && hand_valid[actor] && closed_tids[actor].len() == expected_13 {
                    let codes13 = encode34(&closed_counts[actor]);
                    let post_sh =
                        calc_shanten(&closed_counts[actor], &codes13, n_melds[actor], is_sanma);
                    if let Some(pre_sh) = pre_shanten
                        && pre_sh >= 0
                    {
                        stats[actor].shanten_eval_discards += 1;
                        if post_sh > pre_sh {
                            stats[actor].shanten_backtracks += 1;
                        }
                    }
                    if !six_block_recorded[actor]
                        && discards_in_kyoku[actor] >= 5
                        && post_sh >= 1
                        && n_melds[actor] <= 2
                    {
                        six_block_recorded[actor] = true;
                        stats[actor].six_block_kyokus += 1;
                        if count_hand_blocks_core(&closed_counts[actor], n_melds[actor]) >= 6 {
                            stats[actor].six_block_kept += 1;
                        }
                    }
                    if post_sh == 0 {
                        let ws = classify_wait_shape_core(
                            &closed_counts[actor],
                            n_melds[actor],
                            &owned_counts[actor],
                            is_sanma,
                        );
                        // A structural wait can require a fifth copy already in our melds.
                        if !tenpai_recorded[actor] && ws.wait_mask != 0 {
                            tenpai_recorded[actor] = true;
                            stats[actor].tenpai_kyokus += 1;
                        }
                        if !tenpai_shape_recorded[actor] && ws.wait_kinds > 0 {
                            tenpai_shape_recorded[actor] = true;
                            stats[actor].tenpai_shape_samples += 1;
                            if ws.is_good_wait {
                                stats[actor].good_wait_tenpai += 1;
                            }
                        }
                        if !hand_opened[actor] && !yaku_tenpai_recorded[actor] && ws.wait_mask != 0
                        {
                            let seat_wind = Wind::from(((actor + np_cnt - oya) % np_cnt) as u8);
                            if has_closed_ron_yaku(
                                &closed_tids[actor],
                                &melds[actor],
                                ws.wait_mask,
                                seat_wind,
                                round_wind,
                                kita_count[actor],
                                np_cnt,
                                is_sanma,
                            ) {
                                yaku_tenpai_recorded[actor] = true;
                                stats[actor].yaku_tenpai_kyokus += 1;
                                if !rdecl {
                                    was_dama[actor] = true;
                                    stats[actor].dama_tenpai_kyokus += 1;
                                }
                            }
                        }
                    }
                }

                after_kan_or_kita[actor] = false;
                last_tsumo_tid[actor] = None;
                if !rdecl {
                    ippatsu_eligible[actor] = false;
                }
                last_discard_actor = Some(actor);
                last_discard_tid = discarded_tid;
                last_discard_was_push = facing && !own_locked && is_push;
                last_discard_was_musuji = facing && !own_locked && is_push && is_musuji_push;
                last_event_was_kakan = false;
                last_event_was_ankan = false;
                last_event_was_kita = false;

                if let Some(k) = t34 {
                    let bit = 1u64 << k;
                    river_masks[actor] |= bit;
                    for o in 0..np_cnt {
                        if o != actor && riichi_declared_or_active[o] {
                            passed_after_r[o] |= bit;
                        }
                    }
                }
            }
            "chi" | "pon" | "daiminkan" => {
                ippatsu_eligible.fill(false);
                any_call_so_far = true;
                if let Some(actor) = seat_index_opt(ev, "actor", np_cnt) {
                    stats[actor].open_melds += 1;
                    let mtype = match typ {
                        "chi" => {
                            stats[actor].chi_count += 1;
                            MeldType::Chi
                        }
                        "pon" => {
                            stats[actor].pon_count += 1;
                            MeldType::Pon
                        }
                        _ => {
                            stats[actor].kan_count += 1;
                            after_kan_or_kita[actor] = true;
                            MeldType::Daiminkan
                        }
                    };
                    let claimed = ev
                        .get("pai")
                        .and_then(Value::as_str)
                        .and_then(parse_mjai_tile);
                    let need_consumed = if typ == "daiminkan" { 3 } else { 2 };
                    let parsed_cons: Option<Vec<(usize, bool)>> = ev
                        .get("consumed")
                        .and_then(Value::as_array)
                        .and_then(|arr| {
                            if arr.len() == need_consumed {
                                arr.iter()
                                    .map(|cv| cv.as_str().and_then(parse_mjai_tile))
                                    .collect()
                            } else {
                                None
                            }
                        });
                    if let Some(ref items) = parsed_cons {
                        for &(k, _) in items {
                            public_counts[k] = public_counts[k].saturating_add(1);
                        }
                    }
                    if hand_valid[actor] {
                        if let (Some((ck, cred)), Some(items)) = (claimed, parsed_cons) {
                            let claimed_tid =
                                last_discard_tid.unwrap_or_else(|| copy_pool.alloc(ck, cred));
                            let mut mtids = Vec::with_capacity(need_consumed + 1);
                            mtids.push(claimed_tid);
                            let mut ok = true;
                            for (k, is_red) in items {
                                if closed_counts[actor][k] > 0
                                    && let Some(tid) = take_tid(&mut closed_tids[actor], k, is_red)
                                {
                                    closed_counts[actor][k] -= 1;
                                    mtids.push(tid);
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                owned_counts[actor][ck] = owned_counts[actor][ck].saturating_add(1);
                                mtids.sort_unstable();
                                let from_who = ev
                                    .get("target")
                                    .and_then(Value::as_i64)
                                    .map(|t| ((t - actor as i64).rem_euclid(np_cnt as i64)) as i8)
                                    .unwrap_or(1);
                                melds[actor].push(Meld::new(
                                    mtype,
                                    mtids,
                                    true,
                                    from_who,
                                    Some(claimed_tid),
                                ));
                                n_melds[actor] += 1;
                            } else {
                                hand_valid[actor] = false;
                            }
                        } else {
                            hand_valid[actor] = false;
                        }
                    }
                    if !hand_opened[actor] {
                        hand_opened[actor] = true;
                        stats[actor].open_hands += 1;
                    }
                }
                last_discard_actor = None;
                last_discard_tid = None;
                last_discard_was_push = false;
                last_discard_was_musuji = false;
                last_event_was_kakan = false;
                last_event_was_ankan = false;
                last_event_was_kita = false;
            }
            "ankan" => {
                ippatsu_eligible.fill(false);
                any_call_so_far = true;
                let mut ankan_actor: Option<usize> = None;
                let mut ankan_tid: Option<u8> = None;
                if let Some(actor) = seat_index_opt(ev, "actor", np_cnt) {
                    ankan_actor = Some(actor);
                    stats[actor].kan_count += 1;
                    after_kan_or_kita[actor] = true;
                    let parsed_cons: Option<Vec<(usize, bool)>> = ev
                        .get("consumed")
                        .and_then(Value::as_array)
                        .and_then(|arr| {
                            if arr.len() == 4 {
                                arr.iter()
                                    .map(|cv| cv.as_str().and_then(parse_mjai_tile))
                                    .collect()
                            } else {
                                None
                            }
                        });
                    if let Some(ref items) = parsed_cons {
                        for &(k, _) in items {
                            public_counts[k] = public_counts[k].saturating_add(1);
                        }
                        if let Some(&(k0, is_red0)) = items.first() {
                            ankan_tid = Some(
                                (k0 * 4 + usize::from(matches!(k0, 4 | 13 | 22) && !is_red0)) as u8,
                            );
                        }
                    }
                    if hand_valid[actor] {
                        if let Some(items) = parsed_cons {
                            let mut mtids = Vec::with_capacity(4);
                            let mut ok = true;
                            for (k, is_red) in items {
                                if closed_counts[actor][k] > 0
                                    && let Some(tid) = take_tid(&mut closed_tids[actor], k, is_red)
                                {
                                    closed_counts[actor][k] -= 1;
                                    mtids.push(tid);
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                mtids.sort_unstable();
                                ankan_tid = mtids.first().copied();
                                melds[actor].push(Meld::new(
                                    MeldType::Ankan,
                                    mtids,
                                    false,
                                    0,
                                    None,
                                ));
                                n_melds[actor] += 1;
                            } else {
                                hand_valid[actor] = false;
                            }
                        } else {
                            hand_valid[actor] = false;
                        }
                    }
                }
                last_discard_actor = ankan_actor;
                last_discard_tid = ankan_tid;
                last_discard_was_push = false;
                last_discard_was_musuji = false;
                last_event_was_kakan = false;
                last_event_was_ankan = ankan_actor.is_some();
                last_event_was_kita = false;
            }
            "kakan" => {
                ippatsu_eligible.fill(false);
                any_call_so_far = true;
                let mut kakan_tid = None;
                if let Some(actor) = seat_index_opt(ev, "actor", np_cnt) {
                    stats[actor].kan_count += 1;
                    after_kan_or_kita[actor] = true;
                    if let Some((k, is_red)) = ev
                        .get("pai")
                        .and_then(Value::as_str)
                        .and_then(parse_mjai_tile)
                    {
                        public_counts[k] = public_counts[k].saturating_add(1);
                        let fallback_tid =
                            (k * 4 + usize::from(matches!(k, 4 | 13 | 22) && !is_red)) as u8;
                        if hand_valid[actor]
                            && closed_counts[actor][k] > 0
                            && let Some(tid) = take_tid(&mut closed_tids[actor], k, is_red)
                        {
                            closed_counts[actor][k] -= 1;
                            kakan_tid = Some(tid);
                            if let Some(pon) = melds[actor].iter_mut().find(|m| {
                                m.meld_type == MeldType::Pon
                                    && m.tiles.first().is_some_and(|&t| usize::from(t / 4) == k)
                            }) {
                                pon.meld_type = MeldType::Kakan;
                                pon.tiles.push(tid);
                                pon.tiles.sort_unstable();
                            } else {
                                hand_valid[actor] = false;
                            }
                        } else {
                            if hand_valid[actor] {
                                hand_valid[actor] = false;
                            }
                            kakan_tid = Some(fallback_tid);
                        }
                    }
                    last_discard_actor = Some(actor);
                    last_discard_tid = kakan_tid;
                    last_discard_was_push = false;
                    last_discard_was_musuji = false;
                    last_event_was_kakan = true;
                    last_event_was_ankan = false;
                    last_event_was_kita = false;
                } else {
                    last_discard_actor = None;
                    last_discard_tid = None;
                    last_discard_was_push = false;
                    last_discard_was_musuji = false;
                    last_event_was_kakan = false;
                    last_event_was_ankan = false;
                    last_event_was_kita = false;
                }
            }
            "nukidora" | "kita" => {
                // Robbing kita preserves ippatsu under unified Tenhou rules; defer clearing until
                // the next non-hora event (typically the replacement tsumo).
                pending_kita_clear_ippatsu = true;
                any_call_so_far = true;
                if let Some(actor) = seat_index_opt(ev, "actor", np_cnt) {
                    kita_count[actor] = kita_count[actor].saturating_add(1);
                    after_kan_or_kita[actor] = true;
                    let k = ev
                        .get("pai")
                        .and_then(Value::as_str)
                        .and_then(parse_mjai_tile)
                        .map_or(30usize, |(kind, _)| kind);
                    public_counts[k] = public_counts[k].saturating_add(1);
                    let kita_tid = if hand_valid[actor] {
                        if closed_counts[actor][k] > 0
                            && let Some(tid) = take_tid(&mut closed_tids[actor], k, false)
                        {
                            closed_counts[actor][k] -= 1;
                            Some(tid)
                        } else {
                            hand_valid[actor] = false;
                            Some((k * 4) as u8)
                        }
                    } else {
                        Some((k * 4) as u8)
                    };
                    last_discard_actor = Some(actor);
                    last_discard_tid = kita_tid;
                    last_discard_was_push = false;
                    last_discard_was_musuji = false;
                    last_event_was_kakan = false;
                    last_event_was_ankan = false;
                    last_event_was_kita = true;
                } else {
                    last_discard_actor = None;
                    last_discard_tid = None;
                    last_discard_was_push = false;
                    last_discard_was_musuji = false;
                    last_event_was_kakan = false;
                    last_event_was_ankan = false;
                    last_event_was_kita = false;
                }
            }
            "hora" => {
                let actor_opt = seat_index_opt(ev, "actor", np_cnt);
                let target_opt = seat_index_opt(ev, "target", np_cnt).or(actor_opt);
                let deltas = ev.get("deltas").and_then(Value::as_array);
                let is_tsumo = target_opt == actor_opt
                    || ev.get("tsumo").and_then(Value::as_bool).unwrap_or(false);
                if let Some(actor) = actor_opt {
                    kyoku_winners[actor] = true;
                    stats[actor].wins += 1;
                    if actor == oya {
                        stats[actor].oya_wins += 1;
                    }
                    stats[actor].win_turn_sum += if is_tsumo {
                        discards_in_kyoku[actor] + 1
                    } else {
                        discards_in_kyoku[actor].max(1)
                    };
                    if is_tsumo {
                        stats[actor].tsumo_wins += 1;
                    }

                    let win_tid_opt = if is_tsumo {
                        last_tsumo_tid[actor].or_else(|| {
                            ev.get("pai")
                                .and_then(Value::as_str)
                                .and_then(parse_mjai_tile)
                                .and_then(|(k, is_red)| {
                                    closed_tids[actor].iter().copied().find(|&t| {
                                        usize::from(t / 4) == k
                                            && (!matches!(k, 4 | 13 | 22) || (t % 4 == 0) == is_red)
                                    })
                                })
                        })
                    } else {
                        last_discard_tid.or_else(|| {
                            ev.get("pai")
                                .and_then(Value::as_str)
                                .and_then(parse_mjai_tile)
                                .map(|(k, is_red)| copy_pool.alloc(k, is_red))
                        })
                    };

                    if hand_valid[actor]
                        && let Some(wtid) = win_tid_opt
                    {
                        let mut base_tids = closed_tids[actor].clone();
                        let mut ready = true;
                        let expected_13 = (4usize.saturating_sub(n_melds[actor])) * 3 + 1;
                        if is_tsumo && base_tids.len() == expected_13 + 1 {
                            if let Some(pos) = base_tids.iter().position(|&t| t == wtid) {
                                base_tids.swap_remove(pos);
                            } else {
                                ready = false;
                            }
                        } else if !is_tsumo && base_tids.len() != expected_13 {
                            ready = false;
                        }
                        if ready && base_tids.len() == expected_13 {
                            let seat_wind = Wind::from(((actor + np_cnt - oya) % np_cnt) as u8);
                            let cond = Conditions {
                                tsumo: is_tsumo,
                                riichi: riichi_active[actor],
                                double_riichi: riichi_active[actor] && is_double_riichi[actor],
                                ippatsu: riichi_active[actor] && ippatsu_eligible[actor],
                                haitei: is_tsumo && live_wall == 0 && !after_kan_or_kita[actor],
                                houtei: !is_tsumo
                                    && live_wall == 0
                                    && !last_event_was_kakan
                                    && !last_event_was_ankan
                                    && !last_event_was_kita,
                                rinshan: is_tsumo && after_kan_or_kita[actor],
                                chankan: !is_tsumo
                                    && (last_event_was_kakan || last_event_was_ankan),
                                tsumo_first_turn: is_tsumo
                                    && discards_in_kyoku[actor] == 0
                                    && !any_call_so_far,
                                player_wind: seat_wind,
                                round_wind,
                                kita_count: kita_count[actor],
                                is_sanma,
                                num_players: np_cnt as u8,
                                ..Default::default()
                            };
                            let (is_win, has_pinfu, has_tanyao) =
                                eval_hand_win_yaku(&base_tids, &melds[actor], wtid, cond, is_sanma);
                            if is_win {
                                stats[actor].yaku_eval_wins += 1;
                                if has_pinfu {
                                    stats[actor].pinfu_wins += 1;
                                    if has_tanyao {
                                        stats[actor].tanpin_wins += 1;
                                    }
                                }
                            }
                        }
                    }

                    let gain = deltas
                        .and_then(|arr| arr.get(actor))
                        .and_then(Value::as_i64)
                        .unwrap_or(0)
                        .max(0);
                    if riichi_active[actor] {
                        stats[actor].riichi_wins += 1;
                        stats[actor].riichi_win_pts_sum += gain;
                        if ippatsu_eligible[actor] {
                            stats[actor].ippatsu_wins += 1;
                            if is_tsumo {
                                stats[actor].ippatsu_tsumo_wins += 1;
                            }
                        }
                        if let Some(umas) = ev.get("ura_markers").and_then(Value::as_array)
                            && !umas.is_empty()
                            && hand_valid[actor]
                        {
                            let mut counts_win = owned_counts[actor];
                            if !is_tsumo && let Some(wtid) = win_tid_opt {
                                let wk = usize::from(wtid / 4);
                                if wk < 34 {
                                    counts_win[wk] = counts_win[wk].saturating_add(1);
                                }
                            }
                            let mut ura_hits = 0i64;
                            for um in umas {
                                if let Some((uk, _)) = um.as_str().and_then(parse_mjai_tile) {
                                    let dk = if is_sanma {
                                        dora_next_kind_sanma(uk as u8)
                                    } else {
                                        dora_next_kind(uk as u8)
                                    };
                                    ura_hits += i64::from(counts_win[dk]);
                                }
                            }
                            stats[actor].ura_eligible_wins += 1;
                            if ura_hits > 0 {
                                stats[actor].ura_hit_wins += 1;
                                stats[actor].ura_dora_sum += ura_hits;
                            }
                        }
                    } else if hand_opened[actor] {
                        stats[actor].open_wins += 1;
                        stats[actor].open_win_pts_sum += gain;
                    } else {
                        stats[actor].dama_wins += 1;
                    }
                    if !tenpai_recorded[actor] {
                        tenpai_recorded[actor] = true;
                        stats[actor].tenpai_kyokus += 1;
                    }
                    if let Some(arr) = deltas
                        && actor < arr.len()
                    {
                        stats[actor].win_pts_sum += gain;
                        if gain > stats[actor].max_win_pts {
                            stats[actor].max_win_pts = gain;
                        }
                        let honba_bonus = honba_remaining * (np_cnt as i64 - 1) * 100;
                        let base_hand_pts = if let Some(target) = target_opt
                            && target != actor
                            && target < arr.len()
                        {
                            let loser_loss = (-arr[target].as_i64().unwrap_or(0)).max(0);
                            (loser_loss - honba_bonus).max(0)
                        } else {
                            (gain - kyotaku_pts - honba_bonus).max(0)
                        };
                        kyotaku_pts = 0;
                        honba_remaining = 0;
                        let (mangan_fl, haneman_fl, yakuman_fl) = if is_sanma && is_tsumo {
                            if actor == oya {
                                (8_000, 12_000, 32_000)
                            } else {
                                (6_000, 9_000, 24_000)
                            }
                        } else if actor == oya {
                            (12_000, 18_000, 48_000)
                        } else {
                            (8_000, 12_000, 32_000)
                        };
                        if base_hand_pts >= mangan_fl {
                            stats[actor].mangan_wins += 1;
                        }
                        if base_hand_pts >= haneman_fl {
                            stats[actor].haneman_wins += 1;
                        }
                        if base_hand_pts >= yakuman_fl {
                            stats[actor].yakuman_wins += 1;
                        }
                    }
                    if is_tsumo && let Some(arr) = deltas {
                        for (o, dv) in arr.iter().take(np_cnt).enumerate() {
                            let d = dv.as_i64().unwrap_or(0);
                            if o != actor && d < 0 {
                                stats[o].tsumo_hit_count += 1;
                                stats[o].tsumo_hit_pts_sum += -d;
                            }
                        }
                    }
                }
                if let (Some(actor), Some(target)) = (actor_opt, target_opt)
                    && target != actor
                {
                    let loss = deltas
                        .and_then(|arr| arr.get(target))
                        .and_then(Value::as_i64)
                        .map(|d| (-d).max(0))
                        .unwrap_or(0);
                    stats[target].deal_ins += 1;
                    stats[target].deal_in_pts_sum += loss;
                    if riichi_active[target] {
                        stats[target].deal_in_after_riichi += 1;
                    }
                    if hand_opened[target] {
                        stats[target].deal_in_while_open += 1;
                    }
                    if last_discard_actor == Some(target) && last_discard_was_push {
                        stats[target].push_deal_ins += 1;
                        if last_discard_was_musuji {
                            stats[target].musuji_deal_ins += 1;
                        }
                    }
                    let entry = pair_deal_ins.entry((target, actor)).or_insert((0, 0));
                    entry.0 += 1;
                    entry.1 += loss;
                }
                if let Some(arr) = deltas
                    && arr.len() >= np_cnt
                {
                    for s in 0..np_cnt {
                        cur_scores[s] += arr[s].as_i64().unwrap_or(0);
                    }
                }
            }
            "ryukyoku" => {
                let reason = ev
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("exhaustive_draw")
                    .trim()
                    .to_ascii_lowercase();
                let deltas = ev.get("deltas").and_then(Value::as_array);
                for st in &mut stats {
                    st.ryukyoku_kyokus += 1;
                }
                if matches!(reason.as_str(), "exhaustive_draw" | "fanpai" | "") {
                    for s in 0..np_cnt {
                        let seat_delta = deltas.and_then(|arr| arr.get(s)).and_then(Value::as_i64);
                        let paid_tenpai = seat_delta.is_some_and(|d| d > 0);
                        let expected_13 = (4usize.saturating_sub(n_melds[s])) * 3 + 1;
                        let tenpai_on_zero_delta = seat_delta.is_none_or(|d| d == 0)
                            && hand_valid[s]
                            && closed_tids[s].len() == expected_13
                            && {
                                let codes = encode34(&closed_counts[s]);
                                calc_wait_mask(
                                    &closed_counts[s],
                                    &codes,
                                    n_melds[s],
                                    &owned_counts[s],
                                    is_sanma,
                                ) != 0
                            };
                        if paid_tenpai || riichi_active[s] || tenpai_on_zero_delta {
                            stats[s].ryukyoku_tenpai += 1;
                            if !tenpai_recorded[s] {
                                tenpai_recorded[s] = true;
                                stats[s].tenpai_kyokus += 1;
                            }
                        }
                    }
                }
                if let Some(arr) = deltas
                    && arr.len() >= np_cnt
                {
                    for s in 0..np_cnt {
                        cur_scores[s] += arr[s].as_i64().unwrap_or(0);
                    }
                }
            }
            _ => {}
        }
    }

    flush_kyoku_battles(
        &mut kyoku_open,
        &riichi_accepted_order,
        &latest_battle_snap,
        &kyoku_winners,
        &mut stats,
    );
    if oras_entered && oras_start_ranks.len() == np_cnt {
        let final_ranks = ranks_from_scores(&cur_scores);
        for s in 0..np_cnt {
            stats[s].oras_games = 1;
            if final_ranks[s] < oras_start_ranks[s] {
                stats[s].oras_rank_ups = 1;
            }
        }
    }

    let pairs = pair_deal_ins
        .into_iter()
        .map(|((l, w), (c, p))| (l, w, c, p))
        .collect();
    (stats, pairs)
}

fn parse_counts_34(name: &str, v: &[u8]) -> PyResult<[u8; 34]> {
    if v.len() != 34 {
        return Err(val_err(format!(
            "{name} must have length 34, got {}",
            v.len()
        )));
    }
    let mut arr = [0u8; 34];
    for (i, &c) in v.iter().enumerate() {
        if c > 4 {
            return Err(val_err(format!("{name}[{i}] exceeds 4 copies ({c})")));
        }
        arr[i] = c;
    }
    Ok(arr)
}

#[pyfunction]
#[pyo3(signature = (counts_34, n_melds=0))]
pub fn count_hand_blocks(counts_34: Vec<u8>, n_melds: usize) -> PyResult<u8> {
    if n_melds > 4 {
        return Err(val_err(format!("n_melds must be in 0..=4, got {n_melds}")));
    }
    let arr = parse_counts_34("counts_34", &counts_34)?;
    Ok(count_hand_blocks_core(&arr, n_melds))
}

#[pyfunction]
#[pyo3(signature = (counts_34, n_melds=0, owned_34=None, is_sanma=false))]
pub fn classify_wait_shape<'py>(
    py: Python<'py>,
    counts_34: Vec<u8>,
    n_melds: usize,
    owned_34: Option<Vec<u8>>,
    is_sanma: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if n_melds > 4 {
        return Err(val_err(format!("n_melds must be in 0..=4, got {n_melds}")));
    }
    let arr = parse_counts_34("counts_34", &counts_34)?;
    let owned = match owned_34 {
        Some(o) => parse_counts_34("owned_34", &o)?,
        None => arr,
    };
    let s = classify_wait_shape_core(&arr, n_melds, &owned, is_sanma);
    let d = PyDict::new(py);
    d.set_item("wait_mask", s.wait_mask)?;
    d.set_item("wait_kinds", s.wait_kinds)?;
    d.set_item("max_wait_tiles", s.max_wait_tiles)?;
    d.set_item("has_ryanmen", s.has_ryanmen)?;
    d.set_item("has_shanpon", s.has_shanpon)?;
    d.set_item("has_kanchan", s.has_kanchan)?;
    d.set_item("has_penchan", s.has_penchan)?;
    d.set_item("has_tanki", s.has_tanki)?;
    d.set_item("has_kokushi", s.has_kokushi)?;
    d.set_item("is_chiitoi_only", s.is_chiitoi_only)?;
    d.set_item("is_good_wait", s.is_good_wait)?;
    Ok(d)
}

#[pyfunction]
pub fn classify_suji_danger(
    tile_34: usize,
    river_mask: u64,
    passed_mask: u64,
) -> PyResult<&'static str> {
    if tile_34 >= 34 {
        return Err(val_err(format!("tile_34 must be in 0..34, got {tile_34}")));
    }
    Ok(match classify_suji_code(tile_34, river_mask, passed_mask) {
        SUJI_GENBUTSU => "genbutsu",
        SUJI_SAFE => "suji",
        _ => "musuji",
    })
}

type PyAnalyticsReturn<'py> = (Vec<Bound<'py, PyDict>>, Vec<(usize, usize, i64, i64)>);

#[pyfunction]
#[pyo3(signature = (jsonl_text, num_players=4))]
pub fn extract_match_analytics_mjai<'py>(
    py: Python<'py>,
    jsonl_text: &str,
    num_players: usize,
) -> PyResult<PyAnalyticsReturn<'py>> {
    if num_players != 3 && num_players != 4 {
        return Err(val_err(format!(
            "unsupported num_players {num_players}; expected 3 or 4"
        )));
    }
    let text = jsonl_text.to_owned();
    let (stats, pairs) = py
        .detach(move || -> Result<_, String> {
            let events = parse_mjai_jsonl(&text)?;
            Ok(extract_match_analytics_core(&events, num_players))
        })
        .map_err(val_err)?;
    let py_stats = stats
        .iter()
        .map(|s| s.to_py_dict(py))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((py_stats, pairs))
}

#[pyfunction]
#[pyo3(signature = (bkr_bytes, num_players=4))]
pub fn extract_match_analytics_bkr<'py>(
    py: Python<'py>,
    bkr_bytes: &[u8],
    num_players: usize,
) -> PyResult<PyAnalyticsReturn<'py>> {
    if num_players != 3 && num_players != 4 {
        return Err(val_err(format!(
            "unsupported num_players {num_players}; expected 3 or 4"
        )));
    }
    let raw = bkr_bytes.to_vec();
    let (stats, pairs) = py
        .detach(move || -> Result<_, String> {
            let doc = BkrDocument::from_bytes(&raw)?;
            let events = bkr_to_mjai(&doc)?;
            Ok(extract_match_analytics_core(&events, num_players))
        })
        .map_err(val_err)?;
    let py_stats = stats
        .iter()
        .map(|s| s.to_py_dict(py))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((py_stats, pairs))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts_from_mjai(tiles: &[&str]) -> [u8; 34] {
        let mut c = [0u8; 34];
        for t in tiles {
            let (k, _) = parse_mjai_tile(t).unwrap();
            c[k] += 1;
        }
        c
    }

    #[test]
    fn test_count_hand_blocks_distinguishes_5_and_6_blocks() {
        let six = counts_from_mjai(&[
            "1m", "2m", "3m", "5m", "6m", "8m", "9m", "2p", "3p", "6p", "7p", "9s", "9s",
        ]);
        assert_eq!(count_hand_blocks_core(&six, 0), 6);

        let five = counts_from_mjai(&[
            "1m", "2m", "3m", "4m", "6m", "7m", "8m", "2p", "3p", "6p", "7p", "9s", "9s",
        ]);
        assert_eq!(count_hand_blocks_core(&five, 0), 5);
    }

    #[test]
    fn test_classify_wait_shape_ryanmen_vs_kanchan() {
        let ryanmen = counts_from_mjai(&[
            "2m", "3m", "4m", "5p", "6p", "7p", "2s", "3s", "7s", "8s", "9s", "E", "E",
        ]);
        let wr = classify_wait_shape_core(&ryanmen, 0, &ryanmen, false);
        assert!(wr.is_good_wait);
        assert!(wr.has_ryanmen);
        assert_eq!(wr.max_wait_tiles, 8);

        let kanchan = counts_from_mjai(&[
            "2m", "3m", "4m", "5p", "6p", "7p", "2s", "4s", "7s", "8s", "9s", "E", "E",
        ]);
        let wk = classify_wait_shape_core(&kanchan, 0, &kanchan, false);
        assert!(!wk.is_good_wait);
        assert!(wk.has_kanchan);
        assert_eq!(wk.max_wait_tiles, 4);
    }

    #[test]
    fn test_classify_suji_nakasuji_requires_both_sides() {
        let only_2m = 1u64 << 1;
        let both_2m_8m = (1u64 << 1) | (1u64 << 7);
        assert_eq!(classify_suji_code(4, only_2m, 0), SUJI_MUSUJI);
        assert_eq!(classify_suji_code(4, both_2m_8m, 0), SUJI_SAFE);
        assert_eq!(classify_suji_code(1, 1u64 << 4, 0), SUJI_SAFE);
        assert_eq!(classify_suji_code(27, both_2m_8m, 0), SUJI_MUSUJI);
        assert_eq!(classify_suji_code(27, 1u64 << 27, 0), SUJI_GENBUTSU);
    }

    #[test]
    fn test_extract_match_analytics_core_tanpin_dama_and_shanten() {
        let events: Vec<Value> = vec![
            serde_json::json!({
                "type": "start_kyoku",
                "bakaze": "E",
                "kyoku": 1,
                "honba": 0,
                "kyotaku": 0,
                "oya": 0,
                "dora_marker": "9p",
                "scores": [25000, 25000, 25000, 25000],
                "tehais": [
                    ["2m", "3m", "4m", "5m", "6m", "7m", "2p", "3p", "4p", "6s", "7s", "8p", "9s"],
                    ["1m", "9m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "C"],
                    ["1m", "2m", "4m", "5m", "7m", "8m", "2p", "4p", "6p", "8p", "2s", "5s", "8s"],
                    ["1m", "3m", "5m", "7m", "9m", "1p", "3p", "5p", "7p", "9p", "1s", "4s", "7s"],
                ]
            }),
            serde_json::json!({"type": "tsumo", "actor": 0, "pai": "8p"}),
            serde_json::json!({"type": "dahai", "actor": 0, "pai": "9s", "tsumogiri": false}),
            serde_json::json!({"type": "tsumo", "actor": 1, "pai": "5s"}),
            serde_json::json!({"type": "dahai", "actor": 1, "pai": "5s", "tsumogiri": true}),
            serde_json::json!({"type": "hora", "actor": 0, "target": 1, "tsumo": false, "deltas": [2000, -2000, 0, 0]}),
            serde_json::json!({"type": "end_kyoku"}),
            serde_json::json!({"type": "end_game"}),
        ];
        let (stats, pairs) = extract_match_analytics_core(&events, 4);
        assert_eq!(stats[0].v3_kyokus, 1);
        assert_eq!(stats[0].haipai_shanten_sum, 1);
        assert_eq!(stats[0].good_haipai_count, 1);
        assert_eq!(stats[0].draw_eff_trials, 1);
        assert_eq!(stats[0].draw_eff_hits, 1);
        assert_eq!(stats[0].tenpai_kyokus, 1);
        assert_eq!(stats[0].tenpai_shape_samples, 1);
        assert_eq!(stats[0].good_wait_tenpai, 1);
        assert_eq!(stats[0].yaku_tenpai_kyokus, 1);
        assert_eq!(stats[0].dama_tenpai_kyokus, 1);
        assert_eq!(stats[0].yaku_eval_wins, 1);
        assert_eq!(stats[0].pinfu_wins, 1);
        assert_eq!(stats[0].tanpin_wins, 1);
        assert_eq!(pairs, vec![(1, 0, 1, 2000)]);
    }

    #[test]
    fn test_riichi_declaration_ron_does_not_count_as_deal_in_after_riichi() {
        let events = vec![
            serde_json::json!({"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [25000, 25000, 25000, 25000]}),
            serde_json::json!({"type": "reach", "actor": 0}),
            serde_json::json!({"type": "dahai", "actor": 0, "pai": "5p", "tsumogiri": false}),
            serde_json::json!({"type": "hora", "actor": 1, "target": 0, "deltas": [-8000, 8000, 0, 0]}),
            serde_json::json!({"type": "end_kyoku"}),
        ];
        let (stats, _) = extract_match_analytics_core(&events, 4);
        assert_eq!(stats[0].riichi, 0);
        assert_eq!(stats[0].deal_ins, 1);
        assert_eq!(stats[0].deal_in_after_riichi, 0);
    }

    #[test]
    fn test_sanma_kita_ippatsu_preservation_no_chankan_and_tsumo_floors() {
        let hand0 = [
            "1m", "1m", "1m", "2p", "3p", "4p", "5p", "6p", "7p", "7s", "8s", "9s", "N",
        ];
        let hand1 = [
            "1p", "1p", "1p", "2p", "3p", "4p", "5s", "6s", "7s", "E", "S", "W", "N",
        ];
        let hand2 = [
            "9p", "9p", "9p", "2s", "3s", "4s", "8p", "8p", "8p", "P", "P", "F", "F",
        ];
        // Robbing `kita` during ippatsu preserves ippatsu.
        let rob_riichi = vec![
            serde_json::json!({"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [35000, 35000, 35000], "tehais": [hand0, hand1, hand2]}),
            serde_json::json!({"type": "tsumo", "actor": 0, "pai": "9m"}),
            serde_json::json!({"type": "reach", "actor": 0}),
            serde_json::json!({"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": true}),
            serde_json::json!({"type": "reach_accepted", "actor": 0}),
            serde_json::json!({"type": "kita", "actor": 1, "pai": "N"}),
            serde_json::json!({"type": "hora", "actor": 0, "target": 1, "deltas": [8000, -8000, 0]}),
            serde_json::json!({"type": "end_kyoku"}),
        ];
        let (st_riichi, _) = extract_match_analytics_core(&rob_riichi, 3);
        assert_eq!(st_riichi[0].riichi_wins, 1);
        assert_eq!(st_riichi[0].ippatsu_wins, 1);
        assert_eq!(st_riichi[0].yaku_eval_wins, 1);

        // Robbing `kita` without another yaku does NOT award chankan.
        let rob_dama = vec![
            serde_json::json!({"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [35000, 35000, 35000], "tehais": [hand0, hand1, hand2]}),
            serde_json::json!({"type": "kita", "actor": 1, "pai": "N"}),
            serde_json::json!({"type": "hora", "actor": 0, "target": 1, "deltas": [2000, -2000, 0]}),
            serde_json::json!({"type": "end_kyoku"}),
        ];
        let (st_dama, _) = extract_match_analytics_core(&rob_dama, 3);
        assert_eq!(st_dama[0].yaku_eval_wins, 0);

        // Replacement tsumo after `kita` clears ippatsu for subsequent discards.
        let after_repl = vec![
            serde_json::json!({"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0, "scores": [35000, 35000, 35000], "tehais": [hand0, hand1, hand2]}),
            serde_json::json!({"type": "tsumo", "actor": 0, "pai": "9m"}),
            serde_json::json!({"type": "reach", "actor": 0}),
            serde_json::json!({"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": true}),
            serde_json::json!({"type": "reach_accepted", "actor": 0}),
            serde_json::json!({"type": "kita", "actor": 1, "pai": "N"}),
            serde_json::json!({"type": "tsumo", "actor": 1, "pai": "N"}),
            serde_json::json!({"type": "dahai", "actor": 1, "pai": "N", "tsumogiri": true}),
            serde_json::json!({"type": "hora", "actor": 0, "target": 1, "deltas": [8000, -8000, 0]}),
            serde_json::json!({"type": "end_kyoku"}),
        ];
        let (st_repl, _) = extract_match_analytics_core(&after_repl, 3);
        assert_eq!(st_repl[0].ippatsu_wins, 0);

        // Sanma tsumo-loss floors: dealer 8k/12k/32k, non-dealer 6k/9k/24k.
        let floors = vec![
            serde_json::json!({"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0}),
            serde_json::json!({"type": "hora", "actor": 0, "target": 0, "tsumo": true, "deltas": [8000, -4000, -4000]}),
            serde_json::json!({"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0}),
            serde_json::json!({"type": "hora", "actor": 0, "target": 0, "tsumo": true, "deltas": [12000, -6000, -6000]}),
            serde_json::json!({"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0}),
            serde_json::json!({"type": "hora", "actor": 0, "target": 0, "tsumo": true, "deltas": [32000, -16000, -16000]}),
            serde_json::json!({"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0}),
            serde_json::json!({"type": "hora", "actor": 1, "target": 1, "tsumo": true, "deltas": [-4000, 6000, -2000]}),
            serde_json::json!({"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0}),
            serde_json::json!({"type": "hora", "actor": 1, "target": 1, "tsumo": true, "deltas": [-6000, 9000, -3000]}),
            serde_json::json!({"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0}),
            serde_json::json!({"type": "hora", "actor": 1, "target": 1, "tsumo": true, "deltas": [-16000, 24000, -8000]}),
            // Sanma Ron retains full 12k/8k floors (6000 ko ron is not mangan).
            serde_json::json!({"type": "start_kyoku", "oya": 0, "honba": 0, "kyotaku": 0}),
            serde_json::json!({"type": "hora", "actor": 1, "target": 2, "tsumo": false, "deltas": [0, 6000, -6000]}),
        ];
        let (st_fl, _) = extract_match_analytics_core(&floors, 3);
        assert_eq!(
            (
                st_fl[0].mangan_wins,
                st_fl[0].haneman_wins,
                st_fl[0].yakuman_wins
            ),
            (3, 2, 1)
        );
        assert_eq!(
            (
                st_fl[1].mangan_wins,
                st_fl[1].haneman_wins,
                st_fl[1].yakuman_wins
            ),
            (3, 2, 1)
        );
    }

    #[test]
    fn test_masked_opponent_call_updates_public_counts_and_all_tenpai_ryukyoku() {
        let tenpai = [
            "2m", "3m", "4m", "5m", "6m", "7m", "2p", "3p", "4p", "6s", "7s", "8p", "8p",
        ];
        let noten = [
            "1m", "9m", "1p", "9p", "1s", "5s", "E", "S", "W", "N", "P", "F", "C",
        ];
        let kokushi = [
            "1m", "9m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "C",
        ];
        let masked = ["?"; 13];
        // After the discard of 5s (seat 0 waits on 5s/8s: 7 unseen out of 122).
        let base_evs = vec![
            serde_json::json!({"type": "start_kyoku", "oya": 0, "scores": [25000, 25000, 25000, 25000], "tehais": [tenpai, masked, noten, masked]}),
            serde_json::json!({"type": "dahai", "actor": 2, "pai": "5s", "tsumogiri": false}),
            serde_json::json!({"type": "tsumo", "actor": 0, "pai": "1p"}),
        ];
        // With masked opponent pon consuming two more 5s (5 unseen out of 120).
        let pon_evs = vec![
            serde_json::json!({"type": "start_kyoku", "oya": 0, "scores": [25000, 25000, 25000, 25000], "tehais": [tenpai, masked, noten, masked]}),
            serde_json::json!({"type": "dahai", "actor": 2, "pai": "5s", "tsumogiri": false}),
            serde_json::json!({"type": "pon", "actor": 1, "target": 2, "pai": "5s", "consumed": ["5s", "5s"]}),
            serde_json::json!({"type": "tsumo", "actor": 0, "pai": "1p"}),
        ];
        let (st_base, _) = extract_match_analytics_core(&base_evs, 4);
        let (st_pon, _) = extract_match_analytics_core(&pon_evs, 4);
        assert!(st_pon[0].draw_eff_exp_x10000 < st_base[0].draw_eff_exp_x10000);

        // Zero-delta exhaustive draw counts visible non-riichi tenpai seat, skips noten seat.
        let draw_evs = vec![
            serde_json::json!({"type": "start_kyoku", "oya": 0, "scores": [25000, 25000, 25000, 25000], "tehais": [tenpai, masked, noten, kokushi]}),
            serde_json::json!({"type": "ryukyoku", "reason": "exhaustive_draw", "deltas": [0, 0, 0, 0]}),
        ];
        let (st_draw, _) = extract_match_analytics_core(&draw_evs, 4);
        assert_eq!(st_draw[0].ryukyoku_tenpai, 1);
        assert_eq!(st_draw[0].tenpai_kyokus, 1);
        assert_eq!(st_draw[2].ryukyoku_tenpai, 0);
        assert_eq!(st_draw[2].tenpai_kyokus, 0);
        assert_eq!(st_draw[3].ryukyoku_tenpai, 1);
        assert_eq!(st_draw[3].tenpai_kyokus, 1);
    }

    #[test]
    fn test_double_ron_second_winner_does_not_subtract_honba_bonus() {
        // 4P kyoku with honba=2 (600 honba bonus): seat 1 (head-bump winner) gets 8000 + 600 = 8600,
        // seat 2 (2nd winner) gets pure 8000 mangan (0 honba). Both must count as mangan_wins!
        let evs = vec![
            serde_json::json!({"type": "start_kyoku", "oya": 0, "honba": 2, "kyotaku": 1, "scores": [25000, 25000, 25000, 25000]}),
            serde_json::json!({"type": "hora", "actor": 1, "target": 0, "deltas": [-8600, 9600, 0, 0]}),
            serde_json::json!({"type": "hora", "actor": 2, "target": 0, "deltas": [-8000, 0, 8000, 0]}),
            serde_json::json!({"type": "end_kyoku"}),
        ];
        let (st, _) = extract_match_analytics_core(&evs, 4);
        assert_eq!(st[1].mangan_wins, 1);
        assert_eq!(
            st[2].mangan_wins, 1,
            "2nd winner on double ron must not subtract honba again"
        );
    }
}
