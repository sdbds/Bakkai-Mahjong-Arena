//! Zero-backtracking, O(1)-LUT-driven 4P (`HandEvaluator`) and 3P (`HandEvaluator3P`) hand evaluators.
//!
//! Uses `MahjaxLuts::is_standard_agari`, `MahjaxLuts::patterns_of`, and `MahjaxLuts::wait_mask_34`
//! for exact parity with official Riichi Mahjong scoring rules across all yaku, yakuman, fu,
//! double-yakuman toggles, red fives, ura-dora, and 3P nukidora.

use crate::errors::ArenaResult;
use crate::lut::{POW34, SuitPattern, encode34, luts};
use crate::rule::GameRule;
use crate::score;
use crate::types::{
    Conditions, Hand, Meld, MeldType, WinResult, Wind, sanma_next_dora_tile,
    standard_next_dora_tile,
};
use crate::yaku::{
    self, ID_AKADORA, ID_BAKAZE, ID_CHANKAN, ID_CHANTA, ID_CHIHO, ID_CHINITSU, ID_CHINROUTO,
    ID_CHITOITSU, ID_CHUN, ID_CHUUREN, ID_DAISANGEN, ID_DAISUUSHI, ID_DORA, ID_DOUBLE_RIICHI,
    ID_HAITEI, ID_HAKU, ID_HATSU, ID_HONITSU, ID_HONROUTO, ID_HOUTEI, ID_IPEIKO, ID_IPPATSU,
    ID_ITTSU, ID_JIKAZE, ID_JUNCHAN, ID_JUNSEI_CHUUREN, ID_KOKUSHI, ID_KOKUSHI_13, ID_NUKIDORA,
    ID_PINFU, ID_RIICHI, ID_RINSHAN, ID_RYANPEIKO, ID_RYUISOU, ID_SANANKOU, ID_SANKANTSU,
    ID_SANSHOKU, ID_SANSHOKU_DOKO, ID_SHOSANGEN, ID_SHOUSUUSHI, ID_SUANKO, ID_SUANKO_TANKI,
    ID_SUKANTSU, ID_TANYAO, ID_TENHO, ID_TOITOI, ID_TSUISO, ID_TSUMO, ID_URADORA, YakuContext,
    YakuResult,
};

const YAOCHU_INDICES: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
const GREEN_MASK_34: u64 =
    (1u64 << 19) | (1u64 << 20) | (1u64 << 21) | (1u64 << 23) | (1u64 << 25) | (1u64 << 32);
const TERMINAL_MASK_34: u64 =
    (1u64 << 0) | (1u64 << 8) | (1u64 << 9) | (1u64 << 17) | (1u64 << 18) | (1u64 << 26);
const HONOR_MASK_34: u64 = 0x7Fu64 << 27;
const YAOCHU_MASK_34: u64 = TERMINAL_MASK_34 | HONOR_MASK_34;

#[derive(Debug, Clone)]
pub struct HandEvaluator {
    pub hand: Hand,
    pub full_hand: Hand,
    pub codes: [u32; 4],
    pub melds: Vec<Meld>,
    pub aka_dora_count: u8,
    pub rule: GameRule,
}

#[derive(Debug, Clone)]
pub struct HandEvaluator3P {
    pub hand: Hand,
    pub full_hand: Hand,
    pub codes: [u32; 4],
    pub melds: Vec<Meld>,
    pub aka_dora_count: u8,
    pub rule: GameRule,
}

fn is_valid_hand_counts(counts: &[u8; 34], n_meld: usize) -> bool {
    n_meld <= 4 && counts.iter().all(|&c| c <= 4)
}

fn build_evaluator_fields(
    tiles_136: &[u8],
    melds: &[Meld],
    rule: GameRule,
) -> (Hand, Hand, [u32; 4], Vec<Meld>, u8) {
    let mut aka_dora_count = 0u8;
    let mut full_hand = Hand::default();
    for &t in tiles_136 {
        if t >= 136 {
            continue;
        }
        if rule.is_aka_tile(t) {
            aka_dora_count = aka_dora_count.saturating_add(1);
        }
        full_hand.add(t / 4);
    }
    let mut hand = full_hand.clone();
    let mut internal_melds = Vec::with_capacity(melds.len().min(4));

    for meld in melds.iter().take(4) {
        let mut new_meld = meld.clone();
        if matches!(
            new_meld.meld_type,
            MeldType::Daiminkan | MeldType::Ankan | MeldType::Kakan
        ) && let Some(&first) = new_meld.tiles.first()
        {
            let t_34 = first / 4;
            if (t_34 as usize) < 34 && hand.counts[t_34 as usize] == 4 {
                hand.counts[t_34 as usize] = 3;
            }
        }

        let mut meld_tiles_34 = Vec::with_capacity(new_meld.tiles.len());
        for &t in &new_meld.tiles {
            if t >= 136 {
                continue;
            }
            if rule.is_aka_tile(t) {
                aka_dora_count = aka_dora_count.saturating_add(1);
            }
            let t_34 = t / 4;
            meld_tiles_34.push(t_34);
            full_hand.add(t_34);
        }
        new_meld.tiles = meld_tiles_34;
        if new_meld.meld_type == MeldType::Chi {
            new_meld.tiles.sort_unstable();
        }
        internal_melds.push(new_meld);
    }

    let codes = if is_valid_hand_counts(&hand.counts, internal_melds.len()) {
        encode34(&hand.counts)
    } else {
        [0, 0, 0, crate::lut::SUIT_SIZE as u32]
    };
    (hand, full_hand, codes, internal_melds, aka_dora_count)
}

impl HandEvaluator {
    pub fn hand_from_text(text: &str) -> ArenaResult<Self> {
        let (tiles, melds) = crate::parser::parse_hand_internal(text)?;
        Ok(Self::new(tiles, melds))
    }

    pub fn hand_from_text_with_rule(text: &str, rule: GameRule) -> ArenaResult<Self> {
        let (tiles, melds) = crate::parser::parse_hand_internal(text)?;
        Ok(Self::with_rule(tiles, melds, rule))
    }

    pub fn new(tiles_136: Vec<u8>, melds: Vec<Meld>) -> Self {
        Self::with_rule(tiles_136, melds, GameRule::default())
    }

    pub fn with_rule(tiles_136: Vec<u8>, melds: Vec<Meld>, rule: GameRule) -> Self {
        let (hand, full_hand, codes, melds, aka_dora_count) =
            build_evaluator_fields(&tiles_136, &melds, rule);
        Self {
            hand,
            full_hand,
            codes,
            melds,
            aka_dora_count,
            rule,
        }
    }

    pub fn calc(
        &self,
        win_tile: u8,
        dora_indicators: Vec<u8>,
        ura_indicators: Vec<u8>,
        conditions: Option<Conditions>,
    ) -> WinResult {
        evaluate_hand_core(
            &self.hand.counts,
            &self.full_hand.counts,
            &self.codes,
            &self.melds,
            self.aka_dora_count,
            &self.rule,
            win_tile,
            &dora_indicators,
            &ura_indicators,
            conditions.unwrap_or_default(),
            false,
        )
    }

    /// Borrow-only variant avoiding `Vec` clones on hot paths.
    pub fn calc_ref(
        &self,
        win_tile: u8,
        dora_indicators: &[u8],
        ura_indicators: &[u8],
        conditions: Conditions,
    ) -> WinResult {
        evaluate_hand_core(
            &self.hand.counts,
            &self.full_hand.counts,
            &self.codes,
            &self.melds,
            self.aka_dora_count,
            &self.rule,
            win_tile,
            dora_indicators,
            ura_indicators,
            conditions,
            false,
        )
    }

    #[inline]
    pub fn is_tenpai(&self) -> bool {
        if !is_valid_hand_counts(&self.hand.counts, self.melds.len()) {
            return false;
        }
        let current_total: usize = self
            .hand
            .counts
            .iter()
            .map(|&c| usize::from(c))
            .sum::<usize>()
            + self.melds.len() * 3;
        if current_total != 13 {
            return false;
        }
        luts().wait_mask_34(
            &self.hand.counts,
            &self.codes,
            self.melds.len(),
            &self.full_hand.counts,
        ) != 0
    }

    pub fn get_waits_u8(&self) -> Vec<u8> {
        if !is_valid_hand_counts(&self.hand.counts, self.melds.len()) {
            return Vec::new();
        }
        let current_total: usize = self
            .hand
            .counts
            .iter()
            .map(|&c| usize::from(c))
            .sum::<usize>()
            + self.melds.len() * 3;
        if current_total != 13 {
            return Vec::new();
        }
        let mut mask = luts().wait_mask_34(
            &self.hand.counts,
            &self.codes,
            self.melds.len(),
            &self.full_hand.counts,
        );
        let mut waits = Vec::with_capacity(mask.count_ones() as usize);
        while mask != 0 {
            let k = mask.trailing_zeros() as u8;
            waits.push(k);
            mask &= mask - 1;
        }
        waits
    }

    pub fn get_waits(&self) -> Vec<u32> {
        self.get_waits_u8().into_iter().map(u32::from).collect()
    }
}

impl HandEvaluator3P {
    pub fn hand_from_text(text: &str) -> ArenaResult<Self> {
        let (tiles, melds) = crate::parser::parse_hand_internal(text)?;
        Ok(Self::new(tiles, melds))
    }

    pub fn hand_from_text_with_rule(text: &str, rule: GameRule) -> ArenaResult<Self> {
        let (tiles, melds) = crate::parser::parse_hand_internal(text)?;
        Ok(Self::with_rule(tiles, melds, rule))
    }

    pub fn new(tiles_136: Vec<u8>, melds: Vec<Meld>) -> Self {
        Self::with_rule(tiles_136, melds, GameRule::default_sanma_tenhou())
    }

    pub fn with_rule(tiles_136: Vec<u8>, melds: Vec<Meld>, rule: GameRule) -> Self {
        let (hand, full_hand, codes, melds, aka_dora_count) =
            build_evaluator_fields(&tiles_136, &melds, rule);
        Self {
            hand,
            full_hand,
            codes,
            melds,
            aka_dora_count,
            rule,
        }
    }

    pub fn calc(
        &self,
        win_tile: u8,
        dora_indicators: Vec<u8>,
        ura_indicators: Vec<u8>,
        conditions: Option<Conditions>,
    ) -> WinResult {
        evaluate_hand_core(
            &self.hand.counts,
            &self.full_hand.counts,
            &self.codes,
            &self.melds,
            self.aka_dora_count,
            &self.rule,
            win_tile,
            &dora_indicators,
            &ura_indicators,
            conditions.unwrap_or_default(),
            true,
        )
    }

    pub fn calc_ref(
        &self,
        win_tile: u8,
        dora_indicators: &[u8],
        ura_indicators: &[u8],
        conditions: Conditions,
    ) -> WinResult {
        evaluate_hand_core(
            &self.hand.counts,
            &self.full_hand.counts,
            &self.codes,
            &self.melds,
            self.aka_dora_count,
            &self.rule,
            win_tile,
            dora_indicators,
            ura_indicators,
            conditions,
            true,
        )
    }

    #[inline]
    pub fn is_tenpai(&self) -> bool {
        if !is_valid_hand_counts(&self.hand.counts, self.melds.len()) {
            return false;
        }
        let current_total: usize = self
            .hand
            .counts
            .iter()
            .map(|&c| usize::from(c))
            .sum::<usize>()
            + self.melds.len() * 3;
        if current_total != 13 {
            return false;
        }
        luts().wait_mask_34_3p(
            &self.hand.counts,
            &self.codes,
            self.melds.len(),
            &self.full_hand.counts,
        ) != 0
    }

    pub fn get_waits_u8(&self) -> Vec<u8> {
        if !is_valid_hand_counts(&self.hand.counts, self.melds.len()) {
            return Vec::new();
        }
        let current_total: usize = self
            .hand
            .counts
            .iter()
            .map(|&c| usize::from(c))
            .sum::<usize>()
            + self.melds.len() * 3;
        if current_total != 13 {
            return Vec::new();
        }
        let mut mask = luts().wait_mask_34_3p(
            &self.hand.counts,
            &self.codes,
            self.melds.len(),
            &self.full_hand.counts,
        );
        let mut waits = Vec::with_capacity(mask.count_ones() as usize);
        while mask != 0 {
            let k = mask.trailing_zeros() as u8;
            waits.push(k);
            mask &= mask - 1;
        }
        waits
    }

    pub fn get_waits(&self) -> Vec<u32> {
        self.get_waits_u8().into_iter().map(u32::from).collect()
    }
}

/// Direct evaluation from pre-maintained `PlayerState` counts & Base-5 codes without building a `HandEvaluator`.
#[expect(
    clippy::too_many_arguments,
    reason = "accept cached physical tiles, counts and codes without reconstructing a HandEvaluator"
)]
pub fn evaluate_from_tiles_and_codes(
    concealed_136: &[u8],
    concealed_counts: &[u8; 34],
    concealed_codes: &[u32; 4],
    melds_136: &[Meld],
    rule: &GameRule,
    win_tile_136: u8,
    dora_indicators: &[u8],
    ura_indicators: &[u8],
    conditions: Conditions,
    is_3p: bool,
) -> WinResult {
    // O(1) early reject before touching melds or allocating!
    let n_meld = melds_136.len();
    if !is_valid_hand_counts(concealed_counts, n_meld) {
        return WinResult::default();
    }
    let cur_total: usize = concealed_counts
        .iter()
        .map(|&c| usize::from(c))
        .sum::<usize>()
        + n_meld * 3;
    let w34 = (win_tile_136 / 4) as usize;
    if w34 >= 34 {
        return WinResult::default();
    }
    let mut c14 = *concealed_counts;
    let mut codes14 = *concealed_codes;
    if cur_total == 13 {
        if c14[w34] >= 4 {
            return WinResult::default();
        }
        c14[w34] = c14[w34].saturating_add(1);
        codes14[(w34 / 9).min(3)] += POW34[w34];
    } else if cur_total != 14 || c14[w34] == 0 {
        return WinResult::default();
    }

    let lut = luts();
    if !lut.is_agari(&c14, &codes14, n_meld) {
        return WinResult::default();
    }

    // Winning shape confirmed (rare hot-path exit!): compute full aka & meld 34 counts.
    let mut aka_dora_count = 0u8;
    for &t in concealed_136 {
        if rule.is_aka_tile(t) {
            aka_dora_count = aka_dora_count.saturating_add(1);
        }
    }
    let mut full_counts = *concealed_counts;
    let mut melds_34 = Vec::with_capacity(n_meld);
    for m in melds_136 {
        let mut nm = m.clone();
        let mut t34s = Vec::with_capacity(m.tiles.len());
        for &t in &m.tiles {
            if rule.is_aka_tile(t) {
                aka_dora_count = aka_dora_count.saturating_add(1);
            }
            let k = t / 4;
            t34s.push(k);
            if (k as usize) < 34 {
                full_counts[k as usize] = full_counts[k as usize].saturating_add(1);
            }
        }
        if nm.meld_type == MeldType::Chi {
            t34s.sort_unstable();
        }
        nm.tiles = t34s;
        melds_34.push(nm);
    }

    evaluate_hand_core(
        concealed_counts,
        &full_counts,
        concealed_codes,
        &melds_34,
        aka_dora_count,
        rule,
        win_tile_136,
        dora_indicators,
        ura_indicators,
        conditions,
        is_3p,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "share cached concealed and full hand counts between three- and four-seat evaluators"
)]
fn evaluate_hand_core(
    concealed_counts: &[u8; 34],
    full_counts: &[u8; 34],
    concealed_codes: &[u32; 4],
    melds_34: &[Meld],
    base_aka_dora: u8,
    rule: &GameRule,
    win_tile_136: u8,
    dora_indicators: &[u8],
    ura_indicators: &[u8],
    conditions: Conditions,
    is_3p: bool,
) -> WinResult {
    let win_tile_34 = win_tile_136 / 4;
    let w = usize::from(win_tile_34);
    if w >= 34 {
        return WinResult::default();
    }

    let n_meld = melds_34.len();
    if !is_valid_hand_counts(concealed_counts, n_meld) {
        return WinResult::default();
    }
    let current_total: usize = concealed_counts
        .iter()
        .map(|&c| usize::from(c))
        .sum::<usize>()
        + n_meld * 3;

    let mut c14 = *concealed_counts;
    let mut full14 = *full_counts;
    let mut codes14 = *concealed_codes;
    let mut aka_dora = base_aka_dora;

    if current_total == 13 {
        if c14[w] >= 4 || full14[w] >= 4 {
            return WinResult::default();
        }
        c14[w] = c14[w].saturating_add(1);
        full14[w] = full14[w].saturating_add(1);
        codes14[(w / 9).min(3)] += POW34[w];
        if rule.is_aka_tile(win_tile_136) {
            aka_dora = aka_dora.saturating_add(1);
        }
    } else if current_total != 14 || c14[w] == 0 || full14[w] > 4 {
        return WinResult::default();
    }

    let lut = luts();
    let is_standard = lut.is_standard_agari(&c14, &codes14);
    let is_chiitoi = if !is_standard && n_meld == 0 {
        let mut p = 0u8;
        let mut ok = true;
        for &c in &c14 {
            if c == 2 {
                p += 1;
            } else if c != 0 {
                ok = false;
                break;
            }
        }
        ok && p == 7
    } else {
        false
    };
    let is_kokushi = if !is_standard && n_meld == 0 {
        let mut y_sum = 0u8;
        let mut ok = true;
        for &k in &YAOCHU_INDICES {
            if c14[k] == 0 {
                ok = false;
                break;
            }
            y_sum += c14[k];
        }
        ok && y_sum == 14
    } else {
        false
    };

    if !is_standard && !is_chiitoi && !is_kokushi {
        return WinResult::default();
    }

    let next_dora = if is_3p {
        sanma_next_dora_tile
    } else {
        standard_next_dora_tile
    };

    let mut dora_count = 0u8;
    for &ind_136 in dora_indicators {
        let d34 = next_dora(ind_136 / 4);
        if (d34 as usize) < 34 {
            dora_count = dora_count.saturating_add(full14[d34 as usize]);
            if is_3p && d34 == 30 {
                dora_count = dora_count.saturating_add(conditions.kita_count);
            }
        }
    }

    let mut ura_dora_count = 0u8;
    if rule.ura_dora_enabled {
        for &ind_136 in ura_indicators {
            let d34 = next_dora(ind_136 / 4);
            if (d34 as usize) < 34 {
                ura_dora_count = ura_dora_count.saturating_add(full14[d34 as usize]);
                if is_3p && d34 == 30 {
                    ura_dora_count = ura_dora_count.saturating_add(conditions.kita_count);
                }
            }
        }
    }

    let ctx = YakuContext {
        is_tsumo: conditions.tsumo,
        is_reach: conditions.riichi,
        is_daburu_reach: conditions.double_riichi,
        is_ippatsu: conditions.ippatsu,
        is_haitei: conditions.haitei,
        is_houtei: conditions.houtei,
        is_rinshan: conditions.rinshan,
        is_chankan: conditions.chankan,
        is_tsumo_first_turn: conditions.tsumo_first_turn,
        dora_count,
        aka_dora,
        ura_dora_count,
        nukidora_count: if is_3p { conditions.kita_count } else { 0 },
        round_wind: 27 + conditions.round_wind as u8,
        seat_wind: 27 + conditions.player_wind as u8,
        is_menzen: melds_34.iter().all(|m| !m.opened),
        allow_kuitan: rule.kuitan_allowed,
    };

    let mut ext_opts = ExtendedYakuOptions::from_legacy_ctx(&ctx);
    ext_opts.double_wind_4fu = rule.double_wind_4fu;
    let mut yaku_res = calculate_yaku_lut_extended(
        &c14,
        &full14,
        &codes14,
        melds_34,
        &ctx,
        ext_opts,
        win_tile_34,
        is_standard,
        is_chiitoi,
        is_kokushi,
    );

    // Apply rule-specific double-yakuman multiplicity so `HandEvaluator::with_rule` and engine agree.
    if yaku_res.yakuman_count > 0 {
        let norm_ym: u8 = yaku_res
            .yaku_ids
            .iter()
            .map(|&yid| match yid {
                ID_JUNSEI_CHUUREN if rule.is_junsei_chuurenpoutou_double => 2u8,
                ID_SUANKO_TANKI if rule.is_suuankou_tanki_double => 2u8,
                ID_KOKUSHI_13 if rule.is_kokushi_musou_13machi_double => 2u8,
                ID_DAISUUSHI if rule.is_daisuushii_double => 2u8,
                _ => 1u8,
            })
            .sum();
        if norm_ym > 0 {
            yaku_res.yakuman_count = norm_ym;
            yaku_res.han = norm_ym.saturating_mul(13);
        }
    }

    let is_oya = conditions.player_wind == Wind::East;
    let scoring_han = if yaku_res.yakuman_count == 0 && yaku_res.han >= 13 {
        if rule.kazoe_yakuman { 13 } else { 12 }
    } else {
        yaku_res.han
    };
    let np = if is_3p { 3 } else { 4 };
    let score_res = score::calculate_score_with_options(
        scoring_han,
        yaku_res.fu,
        is_oya,
        conditions.tsumo,
        conditions.honba,
        np,
        rule.kiriage_mangan,
        rule.honba_unit,
    );

    let has_yaku = yaku_res
        .yaku_ids
        .iter()
        .any(|&id| id != ID_DORA && id != ID_AKADORA && id != ID_URADORA && id != ID_NUKIDORA);

    WinResult {
        is_win: (has_yaku || yaku_res.yakuman_count > 0) && yaku_res.han >= 1,
        yakuman: yaku_res.yakuman_count > 0,
        ron_agari: score_res.pay_ron,
        tsumo_agari_oya: score_res.pay_tsumo_oya,
        tsumo_agari_ko: score_res.pay_tsumo_ko,
        yaku: yaku_res.yaku_ids,
        han: u32::from(yaku_res.han),
        fu: u32::from(yaku_res.fu),
        pao_payer: None,
        has_win_shape: true,
    }
}

/// Extended evaluation options decoupling `Option<u8>` winds, explicit `is_dealer`, and local yaku
/// inside the suit-decomposition loop without altering legacy `YakuContext` / `calculate_yaku_lut`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExtendedYakuOptions {
    pub round_wind: Option<u8>,
    pub seat_wind: Option<u8>,
    pub is_dealer: bool,
    pub sanshoku_tsuukan_han: u8,
    pub sanshoku_tsuukan_kuisagari: bool,
    pub double_wind_4fu: bool,
}

impl ExtendedYakuOptions {
    #[inline]
    fn from_legacy_ctx(ctx: &YakuContext) -> Self {
        Self {
            round_wind: (27..=30)
                .contains(&ctx.round_wind)
                .then_some(ctx.round_wind),
            seat_wind: (27..=30).contains(&ctx.seat_wind).then_some(ctx.seat_wind),
            is_dealer: ctx.seat_wind == 27,
            sanshoku_tsuukan_han: 0,
            sanshoku_tsuukan_kuisagari: true,
            double_wind_4fu: true,
        }
    }
}

/// Pure LUT-based full yaku & fu evaluator (exact parity with `riichienv-core::yaku` / `yaku_3p`).
#[expect(
    clippy::too_many_arguments,
    reason = "preserve the public LUT entry point for callers with precomputed winning shapes"
)]
pub fn calculate_yaku_lut(
    c14: &[u8; 34],
    full14: &[u8; 34],
    codes14: &[u32; 4],
    melds_34: &[Meld],
    ctx: &YakuContext,
    win_tile_34: u8,
    is_standard: bool,
    is_chiitoi: bool,
    is_kokushi: bool,
) -> YakuResult {
    calculate_yaku_lut_extended(
        c14,
        full14,
        codes14,
        melds_34,
        ctx,
        ExtendedYakuOptions::from_legacy_ctx(ctx),
        win_tile_34,
        is_standard,
        is_chiitoi,
        is_kokushi,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "keep the shape flags and cached hand data shared with the standard LUT entry point"
)]
pub(crate) fn calculate_yaku_lut_extended(
    c14: &[u8; 34],
    full14: &[u8; 34],
    codes14: &[u32; 4],
    melds_34: &[Meld],
    ctx: &YakuContext,
    opts: ExtendedYakuOptions,
    win_tile_34: u8,
    is_standard: bool,
    is_chiitoi: bool,
    is_kokushi: bool,
) -> YakuResult {
    let w = usize::from(win_tile_34);
    if w >= 34 || c14[w] == 0 {
        return YakuResult::default();
    }
    let n_meld = melds_34.len();

    let mut present_mask = 0u64;
    for (k, &cnt) in full14.iter().enumerate() {
        if cnt > 0 {
            present_mask |= 1u64 << k;
        }
    }
    let has_honor = (present_mask & HONOR_MASK_34) != 0;
    let has_yaochu = (present_mask & YAOCHU_MASK_34) != 0;
    let has_tanyao_tile = (present_mask & !YAOCHU_MASK_34) != 0;
    let suits_present = u8::from((present_mask & 0x1FF) != 0)
        + u8::from(((present_mask >> 9) & 0x1FF) != 0)
        + u8::from(((present_mask >> 18) & 0x1FF) != 0);

    // 1. Special closed hands (Kokushi / Chiitoitsu) when no standard division exists.
    if !is_standard {
        let mut res = YakuResult::default();
        if !is_kokushi && !is_chiitoi {
            return res;
        }

        // Non-division yakuman: Tsuuiisou, Tenhou/Chiihou.
        let mut ym = 0u8;
        if (present_mask & !HONOR_MASK_34) == 0 {
            ym += 1;
            res.yaku_ids.push(ID_TSUISO);
        }
        if ctx.is_tsumo_first_turn && ctx.is_menzen && ctx.is_tsumo {
            ym += 1;
            if opts.is_dealer {
                res.yaku_ids.push(ID_TENHO);
            } else {
                res.yaku_ids.push(ID_CHIHO);
            }
        }
        if ym > 0 {
            res.yakuman_count = ym;
            res.han = 13 * ym;
        }

        if is_kokushi {
            let is_13_wait = res.yaku_ids.contains(&ID_TENHO) || c14[w] == 2;
            if is_13_wait {
                res.han = res.han.saturating_add(26);
                res.yakuman_count = res.yakuman_count.saturating_add(2);
                res.yaku_ids.push(ID_KOKUSHI_13);
            } else {
                res.han = res.han.saturating_add(13);
                res.yakuman_count = res.yakuman_count.saturating_add(1);
                res.yaku_ids.push(ID_KOKUSHI);
            }
            return res;
        }

        if is_chiitoi {
            if res.yakuman_count > 0 {
                return res;
            }
            res.han = 2;
            res.fu = 25;
            res.yaku_ids.push(ID_CHITOITSU);
            if !has_yaochu {
                res.han = res.han.saturating_add(1);
                res.yaku_ids.push(ID_TANYAO);
            }
            if suits_present == 1 {
                if !has_honor {
                    res.han = res.han.saturating_add(6);
                    res.yaku_ids.push(ID_CHINITSU);
                } else {
                    res.han = res.han.saturating_add(3);
                    res.yaku_ids.push(ID_HONITSU);
                }
            }
            if !has_tanyao_tile {
                res.han = res.han.saturating_add(2);
                res.yaku_ids.push(ID_HONROUTO);
            }
            apply_static_yaku(&mut res, ctx);
            return res;
        }
        return res;
    }

    // 2. Standard 4-meld + 1-pair decompositions via O(1) `MahjaxLuts::patterns_of`.
    let lut = luts();
    let mut meld_chow_27 = 0u32;
    let mut meld_pung_34 = 0u64;
    let mut any_meld_chi = false;
    let mut all_melds_outside = true;
    let mut all_melds_num_terminal = true;
    let mut meld_base_fu = 0u8;
    let mut n_kan = 0u8;
    let mut n_closed_kan = 0u8;

    for m in melds_34 {
        if m.tiles.is_empty() {
            continue;
        }
        let tk = usize::from(m.tiles[0]);
        match m.meld_type {
            MeldType::Chi => {
                any_meld_chi = true;
                if tk < 27 {
                    meld_chow_27 |= 1u32 << tk;
                    let rel = tk % 9;
                    if rel != 0 && rel != 6 {
                        all_melds_outside = false;
                        all_melds_num_terminal = false;
                    }
                }
            }
            MeldType::Pon => {
                if tk < 34 {
                    meld_pung_34 |= 1u64 << tk;
                    let term = (YAOCHU_MASK_34 & (1u64 << tk)) != 0;
                    if !term {
                        all_melds_outside = false;
                    }
                    if (TERMINAL_MASK_34 & (1u64 << tk)) == 0 {
                        all_melds_num_terminal = false;
                    }
                    meld_base_fu += if term { 4 } else { 2 };
                }
            }
            MeldType::Daiminkan | MeldType::Kakan => {
                n_kan += 1;
                if tk < 34 {
                    meld_pung_34 |= 1u64 << tk;
                    let term = (YAOCHU_MASK_34 & (1u64 << tk)) != 0;
                    if !term {
                        all_melds_outside = false;
                    }
                    if (TERMINAL_MASK_34 & (1u64 << tk)) == 0 {
                        all_melds_num_terminal = false;
                    }
                    meld_base_fu += if term { 16 } else { 8 };
                }
            }
            MeldType::Ankan => {
                n_kan += 1;
                n_closed_kan += 1;
                if tk < 34 {
                    meld_pung_34 |= 1u64 << tk;
                    let term = (YAOCHU_MASK_34 & (1u64 << tk)) != 0;
                    if !term {
                        all_melds_outside = false;
                    }
                    if (TERMINAL_MASK_34 & (1u64 << tk)) == 0 {
                        all_melds_num_terminal = false;
                    }
                    meld_base_fu += if term { 32 } else { 16 };
                }
            }
        }
    }

    // Check Chuuren Poutou once (independent of suit decomposition)
    let chuuren_kind = if ctx.is_menzen && n_meld == 0 && !has_honor && suits_present == 1 {
        let s = if (present_mask & 0x1FF) != 0 {
            0
        } else if ((present_mask >> 9) & 0x1FF) != 0 {
            1
        } else {
            2
        };
        let sl = &c14[s * 9..s * 9 + 9];
        if sl[0] >= 3 && sl[8] >= 3 && sl[1..8].iter().all(|&x| x >= 1) {
            let val = w % 9;
            let is_9 = if val == 0 || val == 8 {
                sl[val] == 4
            } else {
                sl[val] == 2
            };
            if is_9 { 2u8 } else { 1u8 }
        } else {
            0u8
        }
    } else {
        0u8
    };

    // Honor sets in concealed hand (unique in any standard hand)
    let mut honor_head = 0xFFu8;
    let mut honor_pung_mask = 0u64;
    let mut honor_closed_fu = 0u8;
    let mut honor_ankou = 0u8;
    for hr in 0..7 {
        let k = 27 + hr;
        if c14[k] == 2 {
            honor_head = k as u8;
        } else if c14[k] == 3 {
            honor_pung_mask |= 1u64 << k;
            let ron_hit = !ctx.is_tsumo && w == k;
            honor_closed_fu += if ron_hit { 4 } else { 8 };
            if !ron_hit {
                honor_ankou += 1;
            }
        }
    }

    // Hand-global yakuman checks (independent of division/role)
    let ym_tsuiso = (present_mask & !HONOR_MASK_34) == 0;
    let ym_chinrouto = (present_mask & !TERMINAL_MASK_34) == 0;
    let ym_ryuisou = (present_mask & !GREEN_MASK_34) == 0;
    let ym_sukantsu = n_kan == 4;
    let ym_tenho = ctx.is_tsumo_first_turn && ctx.is_menzen && ctx.is_tsumo && opts.is_dealer;
    let ym_chiho = ctx.is_tsumo_first_turn && ctx.is_menzen && ctx.is_tsumo && !opts.is_dealer;
    let all_honor_pungs = meld_pung_34 | honor_pung_mask;
    let haku_k = (all_honor_pungs & (1u64 << 31)) != 0;
    let hatsu_k = (all_honor_pungs & (1u64 << 32)) != 0;
    let chun_k = (all_honor_pungs & (1u64 << 33)) != 0;
    let ym_daisangen = haku_k && hatsu_k && chun_k;
    let wind_k = u8::from((all_honor_pungs & (1u64 << 27)) != 0)
        + u8::from((all_honor_pungs & (1u64 << 28)) != 0)
        + u8::from((all_honor_pungs & (1u64 << 29)) != 0)
        + u8::from((all_honor_pungs & (1u64 << 30)) != 0);
    let wind_p = u8::from((27..=30).contains(&honor_head));
    let ym_daisuushi = wind_k == 4;
    let ym_shousuushi = wind_k == 3 && wind_p == 1;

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
        lut.patterns_of(codes14[0])
    };
    let p1 = if c14[9..18].iter().all(|&x| x == 0) {
        &DUMMY_EMPTY[..]
    } else {
        lut.patterns_of(codes14[1])
    };
    let p2 = if c14[18..27].iter().all(|&x| x == 0) {
        &DUMMY_EMPTY[..]
    } else {
        lut.patterns_of(codes14[2])
    };

    let mut best_han = 0u8;
    let mut best_fu = 0u8;
    let mut best_ym = 0u8;
    let mut best_ids = [0u32; 24];
    let mut best_len = 0usize;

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
                let hk = usize::from(head_kind);

                // Enumerate legal wait roles of `w` in this decomposition:
                // 0 = tanki (head), 1 = koutsu, 2 = ryanmen shuntsu, 3 = kanchan/penchan shuntsu.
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

                let base_ankou = n_closed_kan + honor_ankou + s0.n_pung + s1.n_pung + s2.n_pung;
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
                let all_num_terminal = !has_honor
                    && all_melds_num_terminal
                    && s0.all_outside()
                    && s1.all_outside()
                    && s2.all_outside();
                let no_chows = !any_meld_chi && all_chow == 0;

                let mut suited_closed_pung_fu = 0u8;
                for sp in &pats {
                    for r in 0..9 {
                        if (sp.pung_mask & (1u16 << r)) != 0 {
                            suited_closed_pung_fu += if r == 0 || r == 8 { 8 } else { 4 };
                        }
                    }
                }

                let wind_pair_fu = if opts.double_wind_4fu {
                    (u8::from(opts.round_wind == Some(head_kind))
                        + u8::from(opts.seat_wind == Some(head_kind)))
                        * 2
                } else {
                    u8::from(
                        opts.round_wind == Some(head_kind) || opts.seat_wind == Some(head_kind),
                    ) * 2
                };
                let pair_fu = wind_pair_fu + u8::from(head_kind >= 31) * 2;

                for (role_id, &present) in role_flags.iter().enumerate() {
                    if !present {
                        continue;
                    }

                    let suited_ron_pung = !ctx.is_tsumo && role_id == 1 && w < 27;
                    let ankou = base_ankou - u8::from(suited_ron_pung);

                    // Check Yakuman first
                    let mut ym = 0u8;
                    let mut ym_ids = [0u32; 8];
                    let mut ym_len = 0usize;
                    let mut push_ym = |id: u32, mult: u8| {
                        ym += mult;
                        ym_ids[ym_len] = id;
                        ym_len += 1;
                    };

                    if ym_tsuiso {
                        push_ym(ID_TSUISO, 1);
                    }
                    if ym_chinrouto {
                        push_ym(ID_CHINROUTO, 1);
                    }
                    if ym_ryuisou {
                        push_ym(ID_RYUISOU, 1);
                    }
                    if ym_sukantsu {
                        push_ym(ID_SUKANTSU, 1);
                    }
                    if chuuren_kind == 2 {
                        push_ym(ID_JUNSEI_CHUUREN, 2);
                    } else if chuuren_kind == 1 {
                        push_ym(ID_CHUUREN, 1);
                    }
                    if ym_tenho {
                        push_ym(ID_TENHO, 1);
                    } else if ym_chiho {
                        push_ym(ID_CHIHO, 1);
                    }
                    if ankou == 4 {
                        if role_id == 0 {
                            push_ym(ID_SUANKO_TANKI, 2);
                        } else {
                            push_ym(ID_SUANKO, 1);
                        }
                    }
                    if ym_daisangen {
                        push_ym(ID_DAISANGEN, 1);
                    }
                    if ym_daisuushi {
                        push_ym(ID_DAISUUSHI, 2);
                    } else if ym_shousuushi {
                        push_ym(ID_SHOUSUUSHI, 1);
                    }

                    if ym > 0 {
                        let ym_han = ym.saturating_mul(13);
                        if ym > best_ym {
                            best_han = ym_han;
                            best_fu = 0;
                            best_ym = ym;
                            best_ids[..ym_len].copy_from_slice(&ym_ids[..ym_len]);
                            best_len = ym_len;
                        }
                        continue;
                    }
                    if best_ym > 0 {
                        continue;
                    }

                    // Normal yaku evaluation (zero-allocation stack buffer)
                    let mut cur_han = 0u8;
                    let mut cur_ids = [0u32; 24];
                    let mut cur_len = 0usize;
                    apply_static_yaku_buf(&mut cur_han, &mut cur_ids, &mut cur_len, ctx);
                    let mut push_id = |id: u32| {
                        if cur_len < cur_ids.len() {
                            cur_ids[cur_len] = id;
                            cur_len += 1;
                        }
                    };

                    if (ctx.is_menzen || ctx.allow_kuitan) && !has_yaochu {
                        cur_han = cur_han.saturating_add(1);
                        push_id(ID_TANYAO);
                    }

                    let is_pinfu = role_id == 2
                        && ctx.is_menzen
                        && n_meld == 0
                        && (s0.n_pung + s1.n_pung + s2.n_pung == 0)
                        && honor_pung_mask == 0
                        && pair_fu == 0;
                    let cur_fu = if is_pinfu {
                        cur_han = cur_han.saturating_add(1);
                        push_id(ID_PINFU);
                        if ctx.is_tsumo { 20 } else { 30 }
                    } else {
                        let wait_fu = if role_id == 0 || role_id == 3 { 2 } else { 0 };
                        let ron_pung_deduct = if suited_ron_pung {
                            if w % 9 == 0 || w % 9 == 8 { 4 } else { 2 }
                        } else {
                            0
                        };
                        let mut raw_fu =
                            20 + if ctx.is_tsumo {
                                2
                            } else if ctx.is_menzen {
                                10
                            } else {
                                0
                            } + meld_base_fu
                                + honor_closed_fu
                                + suited_closed_pung_fu
                                - ron_pung_deduct
                                + pair_fu
                                + wait_fu;
                        if raw_fu == 20 && !ctx.is_tsumo {
                            raw_fu = 30;
                        }
                        raw_fu.div_ceil(10) * 10
                    };

                    // Yakuhai: Haku, Hatsu, Chun, Round Wind, Seat Wind
                    if haku_k {
                        cur_han = cur_han.saturating_add(1);
                        push_id(ID_HAKU);
                    }
                    if hatsu_k {
                        cur_han = cur_han.saturating_add(1);
                        push_id(ID_HATSU);
                    }
                    if chun_k {
                        cur_han = cur_han.saturating_add(1);
                        push_id(ID_CHUN);
                    }
                    if let Some(rw) = opts.round_wind
                        && (27..=30).contains(&rw)
                        && (all_honor_pungs & (1u64 << rw)) != 0
                    {
                        cur_han = cur_han.saturating_add(1);
                        push_id(ID_BAKAZE);
                    }
                    if let Some(sw) = opts.seat_wind
                        && (27..=30).contains(&sw)
                        && (all_honor_pungs & (1u64 << sw)) != 0
                    {
                        cur_han = cur_han.saturating_add(1);
                        push_id(ID_JIKAZE);
                    }

                    // Shousangen
                    if !ym_daisangen {
                        let d_k = u8::from(haku_k) + u8::from(hatsu_k) + u8::from(chun_k);
                        if d_k == 2 && (31..=33).contains(&head_kind) {
                            cur_han = cur_han.saturating_add(2);
                            push_id(ID_SHOSANGEN);
                        }
                    }

                    // Toitoi
                    if no_chows {
                        cur_han = cur_han.saturating_add(2);
                        push_id(ID_TOITOI);
                    }

                    // San Ankou
                    if ankou == 3 {
                        cur_han = cur_han.saturating_add(2);
                        push_id(ID_SANANKOU);
                    }

                    // San Kantsu
                    if n_kan == 3 {
                        cur_han = cur_han.saturating_add(2);
                        push_id(ID_SANKANTSU);
                    }

                    // Iipeiko / Ryanpeikou
                    if ctx.is_menzen {
                        if total_peikou == 2 {
                            cur_han = cur_han.saturating_add(3);
                            push_id(ID_RYANPEIKO);
                        } else if total_peikou == 1 {
                            cur_han = cur_han.saturating_add(1);
                            push_id(ID_IPEIKO);
                        }
                    }

                    // Ittsu
                    let ittsu = ((all_chow & 0b1001001) == 0b1001001)
                        || (((all_chow >> 9) & 0b1001001) == 0b1001001)
                        || (((all_chow >> 18) & 0b1001001) == 0b1001001);
                    if ittsu {
                        cur_han = cur_han.saturating_add(if ctx.is_menzen { 2 } else { 1 });
                        push_id(ID_ITTSU);
                    }

                    // Sanshoku Doujun
                    let mut sanshoku_chow = false;
                    for r in 0..7 {
                        let pat = (1u32 << r) | (1u32 << (9 + r)) | (1u32 << (18 + r));
                        if (all_chow & pat) == pat {
                            sanshoku_chow = true;
                            break;
                        }
                    }
                    if sanshoku_chow {
                        cur_han = cur_han.saturating_add(if ctx.is_menzen { 2 } else { 1 });
                        push_id(ID_SANSHOKU);
                    }

                    // Local yaku: Sanshoku Tsuukan (三色通贯: 123, 456, 789 across 3 distinct suits)
                    // Evaluated inside decomposition comparison so it affects optimal decomposition choice.
                    if opts.sanshoku_tsuukan_han > 0 {
                        let c123 = [
                            (all_chow & 1u32) != 0,
                            ((all_chow >> 9) & 1u32) != 0,
                            ((all_chow >> 18) & 1u32) != 0,
                        ];
                        let c456 = [
                            ((all_chow >> 3) & 1u32) != 0,
                            ((all_chow >> 12) & 1u32) != 0,
                            ((all_chow >> 21) & 1u32) != 0,
                        ];
                        let c789 = [
                            ((all_chow >> 6) & 1u32) != 0,
                            ((all_chow >> 15) & 1u32) != 0,
                            ((all_chow >> 24) & 1u32) != 0,
                        ];
                        let has_sanshoku_tsuukan = (c123[0] && c456[1] && c789[2])
                            || (c123[0] && c456[2] && c789[1])
                            || (c123[1] && c456[0] && c789[2])
                            || (c123[1] && c456[2] && c789[0])
                            || (c123[2] && c456[0] && c789[1])
                            || (c123[2] && c456[1] && c789[0]);
                        if has_sanshoku_tsuukan {
                            let han_add = if ctx.is_menzen || !opts.sanshoku_tsuukan_kuisagari {
                                opts.sanshoku_tsuukan_han
                            } else {
                                opts.sanshoku_tsuukan_han.saturating_sub(1)
                            };
                            if han_add > 0 {
                                cur_han = cur_han.saturating_add(han_add);
                                push_id(crate::duel_value::ID_LOCAL_SANSHOKU_TSUUKAN);
                            }
                        }
                    }

                    // Sanshoku Doukou
                    let mut sanshoku_pung = false;
                    for r in 0..9 {
                        let pat = (1u64 << r) | (1u64 << (9 + r)) | (1u64 << (18 + r));
                        if (all_pung & pat) == pat {
                            sanshoku_pung = true;
                            break;
                        }
                    }
                    if sanshoku_pung {
                        cur_han = cur_han.saturating_add(2);
                        push_id(ID_SANSHOKU_DOKO);
                    }

                    // Honitsu / Chinitsu
                    if suits_present == 1 {
                        if !has_honor {
                            cur_han = cur_han.saturating_add(if ctx.is_menzen { 6 } else { 5 });
                            push_id(ID_CHINITSU);
                        } else {
                            cur_han = cur_han.saturating_add(if ctx.is_menzen { 3 } else { 2 });
                            push_id(ID_HONITSU);
                        }
                    }

                    // Honroutou / Junchan / Chanta
                    if !has_tanyao_tile {
                        cur_han = cur_han.saturating_add(2);
                        push_id(ID_HONROUTO);
                    } else if all_num_terminal {
                        cur_han = cur_han.saturating_add(if ctx.is_menzen { 3 } else { 2 });
                        push_id(ID_JUNCHAN);
                    } else if all_outside && has_honor {
                        cur_han = cur_han.saturating_add(if ctx.is_menzen { 2 } else { 1 });
                        push_id(ID_CHANTA);
                    }

                    if cur_han > best_han || (cur_han == best_han && cur_fu > best_fu) {
                        best_han = cur_han;
                        best_fu = cur_fu;
                        best_ids[..cur_len].copy_from_slice(&cur_ids[..cur_len]);
                        best_len = cur_len;
                    }
                }
            }
        }
    }

    YakuResult {
        han: best_han,
        fu: best_fu,
        yaku_ids: best_ids[..best_len].to_vec(),
        yakuman_count: best_ym,
    }
}

fn apply_static_yaku_buf(han: &mut u8, ids: &mut [u32; 24], len: &mut usize, ctx: &YakuContext) {
    let mut push = |id: u32| {
        if *len < ids.len() {
            ids[*len] = id;
            *len += 1;
        }
    };
    if ctx.is_reach && !ctx.is_daburu_reach {
        *han = han.saturating_add(1);
        push(ID_RIICHI);
    }
    if ctx.is_daburu_reach {
        *han = han.saturating_add(2);
        push(ID_DOUBLE_RIICHI);
    }
    if ctx.is_ippatsu {
        *han = han.saturating_add(1);
        push(ID_IPPATSU);
    }
    if ctx.is_menzen && ctx.is_tsumo {
        *han = han.saturating_add(1);
        push(ID_TSUMO);
    }
    if ctx.is_haitei && ctx.is_tsumo {
        *han = han.saturating_add(1);
        push(ID_HAITEI);
    }
    if ctx.is_houtei && !ctx.is_tsumo {
        *han = han.saturating_add(1);
        push(ID_HOUTEI);
    }
    if ctx.is_rinshan && ctx.is_tsumo {
        *han = han.saturating_add(1);
        push(ID_RINSHAN);
    }
    if ctx.is_chankan && !ctx.is_tsumo {
        *han = han.saturating_add(1);
        push(ID_CHANKAN);
    }
    if ctx.dora_count > 0 {
        *han = han.saturating_add(ctx.dora_count);
        push(ID_DORA);
    }
    if ctx.aka_dora > 0 {
        *han = han.saturating_add(ctx.aka_dora);
        push(ID_AKADORA);
    }
    if ctx.ura_dora_count > 0 {
        *han = han.saturating_add(ctx.ura_dora_count);
        push(ID_URADORA);
    }
    if ctx.nukidora_count > 0 {
        *han = han.saturating_add(ctx.nukidora_count);
        push(ID_NUKIDORA);
    }
}

fn apply_static_yaku(res: &mut YakuResult, ctx: &YakuContext) {
    if ctx.is_reach && !ctx.is_daburu_reach {
        res.han = res.han.saturating_add(1);
        res.yaku_ids.push(ID_RIICHI);
    }
    if ctx.is_daburu_reach {
        res.han = res.han.saturating_add(2);
        res.yaku_ids.push(ID_DOUBLE_RIICHI);
    }
    if ctx.is_ippatsu {
        res.han = res.han.saturating_add(1);
        res.yaku_ids.push(ID_IPPATSU);
    }
    if ctx.is_menzen && ctx.is_tsumo {
        res.han = res.han.saturating_add(1);
        res.yaku_ids.push(ID_TSUMO);
    }
    if ctx.is_haitei && ctx.is_tsumo {
        res.han = res.han.saturating_add(1);
        res.yaku_ids.push(ID_HAITEI);
    }
    if ctx.is_houtei && !ctx.is_tsumo {
        res.han = res.han.saturating_add(1);
        res.yaku_ids.push(ID_HOUTEI);
    }
    if ctx.is_rinshan && ctx.is_tsumo {
        res.han = res.han.saturating_add(1);
        res.yaku_ids.push(ID_RINSHAN);
    }
    if ctx.is_chankan && !ctx.is_tsumo {
        res.han = res.han.saturating_add(1);
        res.yaku_ids.push(ID_CHANKAN);
    }
    if ctx.dora_count > 0 {
        res.han = res.han.saturating_add(ctx.dora_count);
        res.yaku_ids.push(ID_DORA);
    }
    if ctx.aka_dora > 0 {
        res.han = res.han.saturating_add(ctx.aka_dora);
        res.yaku_ids.push(ID_AKADORA);
    }
    if ctx.ura_dora_count > 0 {
        res.han = res.han.saturating_add(ctx.ura_dora_count);
        res.yaku_ids.push(ID_URADORA);
    }
    if ctx.nukidora_count > 0 {
        res.han = res.han.saturating_add(ctx.nukidora_count);
        res.yaku_ids.push(ID_NUKIDORA);
    }
}

/// Re-export yaku module helper name compatibility.
pub fn yaku_is_scoring_id(id: u32) -> bool {
    yaku::get_yaku_by_id(id).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_add_and_dora_accumulation_saturate() {
        let mut h = Hand::default();
        for _ in 0..300 {
            h.add(0);
        }
        assert_eq!(h.counts[0], u8::MAX);

        // 14-tile winning hand: 123m 456m 789m 234p 55p (win on 5p = 53)
        let tiles_136 = vec![0, 4, 8, 12, 17, 20, 24, 28, 32, 40, 44, 48, 53, 54];
        let he = HandEvaluator::new(tiles_136, vec![]);
        let many_dora = vec![48u8; 200]; // indicator 4p -> 5p (2 copies each => 400 -> saturates to u8::MAX)
        let many_ura = vec![48u8; 200];
        let cond = Conditions {
            tsumo: true,
            riichi: true,
            ..Default::default()
        };
        let res = he.calc(53, many_dora, many_ura, Some(cond));
        assert!(res.is_win);
        assert_eq!(res.han, u32::from(u8::MAX));
    }

    #[test]
    fn direct_14_tile_eval_rejects_absent_or_meld_only_win_tile() {
        // Open pon of 1m (0,1,2) + 11 concealed tiles: 456m 789m 234p 55p
        let concealed = vec![12, 17, 20, 24, 28, 32, 40, 44, 48, 53, 54];
        let melds = vec![Meld::new(MeldType::Pon, vec![0, 1, 2], true, 1, Some(0))];
        let he = HandEvaluator::new(concealed, melds);
        let cond = Conditions {
            tsumo: false,
            riichi: false,
            ..Default::default()
        };
        // Absent tile (9s = 104) must not win.
        assert!(!he.calc(104, vec![], vec![], Some(cond)).is_win);
        // Tile present solely in open meld (1m = 3) must not win.
        assert!(!he.calc(3, vec![], vec![], Some(cond)).is_win);

        // Chiitoitsu 14-tile hand with absent win tile must also be rejected.
        let chiitoi = vec![0, 1, 4, 5, 8, 9, 12, 13, 40, 41, 76, 77, 108, 109];
        let he_c = HandEvaluator::new(chiitoi, vec![]);
        let res_bad = he_c.calc(132, vec![], vec![], None);
        assert!(!res_bad.is_win);
        let res_ok = he_c.calc(108, vec![], vec![], None);
        assert!(res_ok.is_win);
    }

    #[test]
    fn fifth_copy_wait_and_win_rejected_across_evaluators_and_lut() {
        // Open pon of 1m (tids 0,1,2) + 10 closed tiles including 4th 1m (tid 3):
        // tanki wait would require a 5th copy of 1m -> must NOT be tenpai or winning.
        let closed = vec![3, 40, 44, 48, 52, 56, 60, 76, 80, 84]; // 1m + 234p + 567p + 234s
        let melds = vec![Meld::new(MeldType::Pon, vec![0, 1, 2], true, 1, Some(0))];
        let he = HandEvaluator::new(closed.clone(), melds.clone());
        assert!(!he.is_tenpai());
        assert!(he.get_waits_u8().is_empty());
        assert!(!he.calc(0, vec![], vec![], None).is_win);

        // Same check in 3P Sanma using 9m (tids 32,33,34 in open pon + tid 35 in hand).
        let closed_3p = vec![35, 36, 40, 44, 48, 52, 56, 96, 100, 104]; // 9m + 123p + 456p + 789s
        let melds_3p = vec![Meld::new(
            MeldType::Pon,
            vec![32, 33, 34],
            true,
            1,
            Some(32),
        )];
        let he3 = HandEvaluator3P::new(closed_3p, melds_3p);
        assert!(!he3.is_tenpai());
        assert!(he3.get_waits_u8().is_empty());
        assert!(!he3.calc(32, vec![], vec![], None).is_win);

        // LUT fast_score_14 must also reject a 5th copy when melds already hold 3 copies.
        let mut c13 = [0u8; 34];
        c13[0] = 1; // 1 copy in closed hand + 3 in open pon = 4 owned; win_kind=0 would be 5th copy
        c13[10] = 1;
        c13[11] = 1;
        c13[12] = 1;
        c13[13] = 1;
        c13[14] = 1;
        c13[15] = 1;
        c13[19] = 1;
        c13[20] = 1;
        c13[21] = 1;
        let codes13 = crate::lut::encode34(&c13);
        let cm = [crate::lut::CompactMeld {
            kind: 1,
            tile_kind: 0,
            has_red: false,
            non_green_or_red5s: true,
        }];
        let no_dora = [0u8; 34];
        let out_one = crate::lut::fast_score_14_with_bonus(
            luts(),
            &c13,
            &codes13,
            0,
            false,
            &cm,
            0,
            false,
            &no_dora,
            false,
            false,
            false,
            1,
            0,
            true,
            1,
            0,
        );
        assert_eq!(out_one.han, 0);
        let (ts, ron, _, _) = crate::lut::fast_score_14_tsumo_ron_pair(
            luts(),
            &c13,
            &codes13,
            0,
            false,
            &cm,
            0,
            false,
            &no_dora,
            false,
            false,
            1,
            0,
            true,
            1,
            0,
            true,
            false,
        );
        assert_eq!(ts.han, 0);
        assert_eq!(ron.han, 0);

        // Dealer tsumo with honba must not set pay_tsumo_oya > 0.
        let sc = crate::score::calculate_score(1, 30, true, true, 1, 4);
        assert_eq!(sc.pay_tsumo_oya, 0);
        assert_eq!(sc.pay_tsumo_ko, 600);
        assert_eq!(sc.total, 1800);
    }
}
