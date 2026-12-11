//! Mode-agnostic two-player hand value evaluation, structural wait calculation,
//! and decoupled single-opponent payout helpers.

use serde::{Deserialize, Serialize};

use crate::evaluator::{ExtendedYakuOptions, calculate_yaku_lut_extended};
use crate::lut::{POW34, luts};
use crate::types::{Meld, Tile136, TileKind, Wind, standard_next_dora_tile};
use crate::yaku::{
    ID_AKADORA, ID_DAISUUSHI, ID_DORA, ID_JUNSEI_CHUUREN, ID_KOKUSHI_13, ID_NUKIDORA,
    ID_SUANKO_TANKI, ID_URADORA, YakuContext,
};

/// Local yaku ID for Sanshoku Tsuukan (三色通贯: 123, 456, 789 across the 3 distinct suits).
/// Kept outside `yaku::YAKU_TABLE` so legacy `get_all_yaku()` outputs stay unchanged.
pub const ID_LOCAL_SANSHOKU_TSUUKAN: u32 = 1001;

const YAOCHU_INDICES: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];

/// Physical hand input for `evaluate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandInput {
    /// Concealed physical tiles (13 tiles before winning, or 14 tiles if `win_tile` is included).
    pub concealed_tiles: Vec<Tile136>,
    /// Melds holding physical `Tile136` entity IDs (`0..=135`).
    pub melds: Vec<Meld>,
    /// Winning physical tile entity.
    pub win_tile: Tile136,
    /// Omote dora indicator physical tiles.
    pub dora_indicators: Vec<Tile136>,
    /// Ura dora indicator physical tiles.
    pub ura_indicators: Vec<Tile136>,
}

/// Evaluation context separating winds (`Option<Wind>`), independent `is_dealer`, and local yaku toggles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DuelValueContext {
    pub is_tsumo: bool,
    pub riichi: bool,
    pub double_riichi: bool,
    pub ippatsu: bool,
    pub haitei: bool,
    pub houtei: bool,
    pub rinshan: bool,
    pub chankan: bool,
    pub tsumo_first_turn: bool,
    /// `None` means this ruleset explicitly has no round wind (not "unknown").
    pub round_wind: Option<Wind>,
    /// `None` means this ruleset explicitly has no seat wind (not "unknown").
    pub seat_wind: Option<Wind>,
    /// Independent dealer flag (never inferred from `seat_wind == Some(Wind::East)`).
    pub is_dealer: bool,
    pub allow_kuitan: bool,
    pub aka_man: u8,
    pub aka_pin: u8,
    pub aka_sou: u8,
    pub ura_dora_enabled: bool,
    /// Non-zero enables local yaku 三色通贯 (evaluated inside decomposition comparison).
    pub sanshoku_tsuukan_han: u8,
    pub sanshoku_tsuukan_kuisagari: bool,
    pub double_yakuman_kokushi_13: bool,
    pub double_yakuman_suuankou_tanki: bool,
    pub double_yakuman_junsei_chuuren: bool,
    pub double_yakuman_daisuushii: bool,
}

impl Default for DuelValueContext {
    fn default() -> Self {
        Self {
            is_tsumo: false,
            riichi: false,
            double_riichi: false,
            ippatsu: false,
            haitei: false,
            houtei: false,
            rinshan: false,
            chankan: false,
            tsumo_first_turn: false,
            round_wind: Some(Wind::East),
            seat_wind: Some(Wind::East),
            is_dealer: true,
            allow_kuitan: true,
            aka_man: 1,
            aka_pin: 1,
            aka_sou: 1,
            ura_dora_enabled: true,
            sanshoku_tsuukan_han: 0,
            sanshoku_tsuukan_kuisagari: true,
            double_yakuman_kokushi_13: false,
            double_yakuman_suuankou_tanki: false,
            double_yakuman_junsei_chuuren: false,
            double_yakuman_daisuushii: false,
        }
    }
}

/// Pure hand evaluation result (shape, yaku validity, han/fu, yakuman multiplicity, yaku IDs)
/// without performing point conversion.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandValue {
    pub has_shape: bool,
    /// True iff at least one scoring yaku (excluding dora/aka/ura/nukidora) or yakuman is present.
    pub has_yaku: bool,
    pub han: u8,
    pub yaku_han: u8,
    pub dora_han: u8,
    pub aka_han: u8,
    pub ura_han: u8,
    pub fu: u8,
    pub yakuman_mult: u8,
    pub yaku_ids: Vec<u32>,
}

/// Decoupled kiriage-mangan policy so 4-han 30-fu and 3-han 60-fu can be controlled independently.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KiriagePolicy {
    pub four_han_30_fu: bool,
    pub three_han_60_fu: bool,
}

/// Single-opponent payment conversion formula (never depends on `num_players`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuelPayoutKind {
    /// Standard Ron total: non-dealer `ceil_100(bp * 4)`, dealer `ceil_100(bp * 6)`.
    RonTotal,
    /// Four-player Tsumo sum paid by the sole opponent:
    /// dealer `ceil_100(bp * 2) * 3`, non-dealer `ceil_100(bp * 2) + ceil_100(bp) * 2`.
    FourPlayerTsumoTotal,
}

#[inline]
const fn is_aka_tile_for_ctx(tile: Tile136, ctx: &DuelValueContext) -> bool {
    let raw = tile.get();
    if raw >= 16 && raw < 20 {
        (raw - 16) < ctx.aka_man
    } else if raw >= 52 && raw < 56 {
        (raw - 52) < ctx.aka_pin
    } else if raw >= 88 && raw < 92 {
        (raw - 88) < ctx.aka_sou
    } else {
        false
    }
}

#[inline]
const fn round_up_fu(fu: u8) -> u8 {
    if fu == 25 {
        return 25;
    }
    fu.div_ceil(10).saturating_mul(10)
}

#[inline]
const fn ceil_100(val: u32) -> u32 {
    val.div_ceil(100) * 100
}

fn convert_melds_136_to_34(
    melds: &[Meld],
    full_counts: &mut [u8; 34],
    aka_count: &mut u8,
    ctx: Option<&DuelValueContext>,
) -> Option<Vec<Meld>> {
    if melds.len() > 4 {
        return None;
    }
    let mut melds_34 = Vec::with_capacity(melds.len());
    for m in melds {
        let mut tiles_34 = Vec::with_capacity(m.tiles.len());
        for &raw in &m.tiles {
            let t136 = Tile136::new(raw)?;
            if let Some(c) = ctx
                && is_aka_tile_for_ctx(t136, c)
            {
                *aka_count += 1;
            }
            let k = t136.kind().as_usize();
            if full_counts[k] >= 4 {
                return None;
            }
            full_counts[k] += 1;
            tiles_34.push(k as u8);
        }
        tiles_34.sort_unstable();
        let called_34 = match m.called_tile {
            Some(ct) => Some(Tile136::new(ct)?.kind().get()),
            None => None,
        };
        melds_34.push(Meld::new(
            m.meld_type,
            tiles_34,
            m.opened,
            m.from_who,
            called_34,
        ));
    }
    Some(melds_34)
}

/// Evaluate hand shape, yaku, han, fu, and yakuman multiplicity without converting to points.
pub fn evaluate(input: &HandInput, ctx: &DuelValueContext) -> HandValue {
    let mut concealed_counts = [0u8; 34];
    let mut full_counts = [0u8; 34];
    let mut codes = [0u32; 4];
    let mut aka_dora = 0u8;

    for &t in &input.concealed_tiles {
        let k = t.kind().as_usize();
        if concealed_counts[k] >= 4 {
            return HandValue::default();
        }
        concealed_counts[k] += 1;
        full_counts[k] += 1;
        codes[(k / 9).min(3)] += POW34[k];
        if is_aka_tile_for_ctx(t, ctx) {
            aka_dora = aka_dora.saturating_add(1);
        }
    }

    let Some(melds_34) =
        convert_melds_136_to_34(&input.melds, &mut full_counts, &mut aka_dora, Some(ctx))
    else {
        return HandValue::default();
    };

    let n_meld = melds_34.len();
    let current_total = input.concealed_tiles.len() + n_meld * 3;
    let w = input.win_tile.kind().as_usize();

    if current_total == 13 {
        if concealed_counts[w] >= 4 || full_counts[w] >= 4 {
            return HandValue::default();
        }
        concealed_counts[w] += 1;
        full_counts[w] += 1;
        codes[(w / 9).min(3)] += POW34[w];
        if is_aka_tile_for_ctx(input.win_tile, ctx) {
            aka_dora = aka_dora.saturating_add(1);
        }
    } else if current_total != 14 || concealed_counts[w] == 0 {
        return HandValue::default();
    }

    let lut = luts();
    let is_standard = lut.is_standard_agari(&concealed_counts, &codes);
    let is_chiitoi = if !is_standard && n_meld == 0 {
        let mut pairs = 0u8;
        let mut ok = true;
        for &c in &concealed_counts {
            if c == 2 {
                pairs += 1;
            } else if c != 0 {
                ok = false;
                break;
            }
        }
        ok && pairs == 7
    } else {
        false
    };
    let is_kokushi = if !is_standard && n_meld == 0 {
        let mut y_sum = 0u8;
        let mut ok = true;
        for &k in &YAOCHU_INDICES {
            if concealed_counts[k] == 0 {
                ok = false;
                break;
            }
            y_sum += concealed_counts[k];
        }
        ok && y_sum == 14
    } else {
        false
    };

    if !is_standard && !is_chiitoi && !is_kokushi {
        return HandValue::default();
    }

    let mut dora_count = 0u8;
    for &ind in &input.dora_indicators {
        let d34 = standard_next_dora_tile(ind.kind().get()) as usize;
        dora_count = dora_count.saturating_add(full_counts[d34]);
    }

    let mut ura_dora_count = 0u8;
    if ctx.ura_dora_enabled {
        for &ind in &input.ura_indicators {
            let d34 = standard_next_dora_tile(ind.kind().get()) as usize;
            ura_dora_count = ura_dora_count.saturating_add(full_counts[d34]);
        }
    }

    let yaku_ctx = YakuContext {
        is_menzen: melds_34.iter().all(|m| !m.opened),
        is_reach: ctx.riichi,
        is_ippatsu: ctx.ippatsu,
        is_tsumo: ctx.is_tsumo,
        is_haitei: ctx.haitei,
        is_houtei: ctx.houtei,
        is_rinshan: ctx.rinshan,
        is_chankan: ctx.chankan,
        is_tsumo_first_turn: ctx.tsumo_first_turn,
        is_daburu_reach: ctx.double_riichi,
        dora_count,
        aka_dora,
        ura_dora_count,
        nukidora_count: 0,
        round_wind: ctx.round_wind.map_or(27, |w| 27 + w as u8),
        seat_wind: ctx.seat_wind.map_or(27, |w| 27 + w as u8),
        allow_kuitan: ctx.allow_kuitan,
    };

    let ext_opts = ExtendedYakuOptions {
        round_wind: ctx.round_wind.map(|w| 27 + w as u8),
        seat_wind: ctx.seat_wind.map(|w| 27 + w as u8),
        is_dealer: ctx.is_dealer,
        sanshoku_tsuukan_han: ctx.sanshoku_tsuukan_han,
        sanshoku_tsuukan_kuisagari: ctx.sanshoku_tsuukan_kuisagari,
        double_wind_4fu: true,
    };

    let mut yaku_res = calculate_yaku_lut_extended(
        &concealed_counts,
        &full_counts,
        &codes,
        &melds_34,
        &yaku_ctx,
        ext_opts,
        input.win_tile.kind().get(),
        is_standard,
        is_chiitoi,
        is_kokushi,
    );

    if yaku_res.yakuman_count > 0 {
        let norm_ym: u8 = yaku_res
            .yaku_ids
            .iter()
            .map(|&yid| match yid {
                ID_JUNSEI_CHUUREN if ctx.double_yakuman_junsei_chuuren => 2u8,
                ID_SUANKO_TANKI if ctx.double_yakuman_suuankou_tanki => 2u8,
                ID_KOKUSHI_13 if ctx.double_yakuman_kokushi_13 => 2u8,
                ID_DAISUUSHI if ctx.double_yakuman_daisuushii => 2u8,
                _ => 1u8,
            })
            .sum();
        if norm_ym > 0 {
            yaku_res.yakuman_count = norm_ym;
            yaku_res.han = norm_ym.saturating_mul(13);
        }
    }

    let has_yaku = yaku_res.yakuman_count > 0
        || yaku_res
            .yaku_ids
            .iter()
            .any(|&id| id != ID_DORA && id != ID_AKADORA && id != ID_URADORA && id != ID_NUKIDORA);

    let (eff_dora, eff_aka, eff_ura, yaku_han) = if yaku_res.yakuman_count > 0 {
        (0, 0, 0, yaku_res.han)
    } else {
        let total_bonus = dora_count
            .saturating_add(aka_dora)
            .saturating_add(ura_dora_count);
        (
            dora_count,
            aka_dora,
            ura_dora_count,
            yaku_res.han.saturating_sub(total_bonus),
        )
    };

    HandValue {
        has_shape: true,
        has_yaku,
        han: yaku_res.han,
        yaku_han,
        dora_han: eff_dora,
        aka_han: eff_aka,
        ura_han: eff_ura,
        fu: yaku_res.fu,
        yakuman_mult: yaku_res.yakuman_count,
        yaku_ids: yaku_res.yaku_ids,
    }
}

/// Return structural waits (`TileKind`) using `full_counts` (concealed + all melds) so self-held
/// 4-copy tiles in open Pon/Kan melds are never reported as 5th-copy pseudo-waits.
pub fn structural_waits(concealed_tiles: &[Tile136], melds: &[Meld]) -> Vec<TileKind> {
    if melds.len() > 4 || concealed_tiles.len() + melds.len() * 3 != 13 {
        return Vec::new();
    }
    let mut concealed_counts = [0u8; 34];
    let mut full_counts = [0u8; 34];
    let mut codes = [0u32; 4];

    for &t in concealed_tiles {
        let k = t.kind().as_usize();
        if concealed_counts[k] >= 4 {
            return Vec::new();
        }
        concealed_counts[k] += 1;
        full_counts[k] += 1;
        codes[(k / 9).min(3)] += POW34[k];
    }

    let mut dummy_aka = 0u8;
    if convert_melds_136_to_34(melds, &mut full_counts, &mut dummy_aka, None).is_none() {
        return Vec::new();
    }

    let mut mask = luts().wait_mask_34(&concealed_counts, &codes, melds.len(), &full_counts);
    let mut waits = Vec::with_capacity(mask.count_ones() as usize);
    while mask != 0 {
        let k = mask.trailing_zeros() as u8;
        if let Some(tk) = TileKind::new(k) {
            waits.push(tk);
        }
        mask &= mask - 1;
    }
    waits
}

/// Compute base points (`基本分`) from an already-evaluated `HandValue`.
pub fn duel_base_points(value: &HandValue, kiriage: KiriagePolicy, kazoe_yakuman: bool) -> u32 {
    if !value.has_shape || !value.has_yaku {
        return 0;
    }
    if value.yakuman_mult > 0 {
        return 8000u32.saturating_mul(u32::from(value.yakuman_mult));
    }
    let eff_han = if value.han >= 13 && !kazoe_yakuman {
        12
    } else {
        value.han
    };
    if eff_han >= 5 {
        return match eff_han {
            5 => 2000,
            6 | 7 => 3000,
            8..=10 => 4000,
            11 | 12 => 6000,
            _ => 8000,
        };
    }
    let fu_rounded = round_up_fu(value.fu);
    let is_kiriage = (kiriage.four_han_30_fu && eff_han == 4 && fu_rounded == 30)
        || (kiriage.three_han_60_fu && eff_han == 3 && fu_rounded == 60);
    if is_kiriage {
        return 2000;
    }
    let bp = u32::from(fu_rounded) * (1u32 << (2 + u32::from(eff_han)));
    bp.min(2000)
}

/// Returns true iff the evaluated winning hand reaches at least Mangan (`base_points >= 2000`).
pub fn is_mangan_or_higher(value: &HandValue, kiriage: KiriagePolicy, kazoe_yakuman: bool) -> bool {
    duel_base_points(value, kiriage, kazoe_yakuman) >= 2000
}

/// Compute single-opponent payment points (excluding honba & kyotaku) for a `HandValue`.
pub fn duel_payout(
    value: &HandValue,
    is_dealer: bool,
    payout_kind: DuelPayoutKind,
    kiriage: KiriagePolicy,
    kazoe_yakuman: bool,
) -> u32 {
    let bp = duel_base_points(value, kiriage, kazoe_yakuman);
    if bp == 0 {
        return 0;
    }
    match payout_kind {
        DuelPayoutKind::RonTotal => {
            if is_dealer {
                ceil_100(bp * 6)
            } else {
                ceil_100(bp * 4)
            }
        }
        DuelPayoutKind::FourPlayerTsumoTotal => {
            if is_dealer {
                ceil_100(bp * 2) * 3
            } else {
                ceil_100(bp * 2) + ceil_100(bp) * 2
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MeldType;
    use crate::yaku::{
        ID_BAKAZE, ID_CHIHO, ID_CHITOITSU, ID_IPEIKO, ID_JIKAZE, ID_KOKUSHI, ID_KOKUSHI_13,
        ID_PINFU, ID_SANSHOKU, ID_TENHO, ID_TSUMO,
    };

    fn t(kind: u8, copy: u8) -> Tile136 {
        Tile136::new(kind * 4 + copy).expect("valid tile136")
    }

    fn tk(kind: u8) -> TileKind {
        TileKind::new(kind).expect("valid tilekind")
    }

    #[test]
    fn menzen_tsumo_grants_yaku_where_ron_has_none_and_dora_alone_cannot_win() {
        // 123m 456m 123p 79s + 99p, kanchan wait 8s: truly yaku-less on Ron (not junchan/tanyao/pinfu).
        let concealed = vec![
            t(0, 0),
            t(1, 0),
            t(2, 0), // 123m
            t(3, 0),
            t(4, 1),
            t(5, 0), // 456m (non-aka 5m)
            t(9, 0),
            t(10, 0),
            t(11, 0), // 123p
            t(24, 0),
            t(26, 0), // 79s (kanchan wait 8s)
            t(17, 0),
            t(17, 1), // 99p
        ];
        // Indicator 8p (16) -> 9p (17) is dora (2 dora in hand!), still NO yaku on Ron.
        let input = HandInput {
            concealed_tiles: concealed,
            melds: vec![],
            win_tile: t(25, 0), // 8s
            dora_indicators: vec![t(16, 0)],
            ura_indicators: vec![],
        };

        let ctx_ron = DuelValueContext {
            is_tsumo: false,
            round_wind: Some(Wind::East),
            seat_wind: Some(Wind::South),
            is_dealer: false,
            ..DuelValueContext::default()
        };
        let v_ron = evaluate(&input, &ctx_ron);
        assert!(v_ron.has_shape);
        assert!(!v_ron.has_yaku, "dora-only ron must have has_yaku == false");
        assert_eq!(v_ron.dora_han, 2);
        assert_eq!(
            duel_payout(
                &v_ron,
                false,
                DuelPayoutKind::RonTotal,
                KiriagePolicy::default(),
                true
            ),
            0
        );

        let ctx_tsumo = DuelValueContext {
            is_tsumo: true,
            ..ctx_ron
        };
        let v_tsumo = evaluate(&input, &ctx_tsumo);
        assert!(v_tsumo.has_shape);
        assert!(v_tsumo.has_yaku);
        assert!(v_tsumo.yaku_ids.contains(&ID_TSUMO));
        assert_eq!(v_tsumo.yaku_han, 1);
        assert_eq!(v_tsumo.han, 3);
    }

    #[test]
    fn none_winds_do_not_panic_or_award_wind_yaku_or_break_1m_pair_pinfu() {
        let east_hand = HandInput {
            concealed_tiles: vec![
                t(0, 0),
                t(1, 0),
                t(2, 0),
                t(9, 0),
                t(10, 0),
                t(11, 0),
                t(18, 0),
                t(19, 0),
                t(20, 0),
                t(27, 0),
                t(27, 1),
                t(27, 2), // EEE
                t(17, 0),
            ],
            melds: vec![],
            win_tile: t(17, 1),
            dora_indicators: vec![],
            ura_indicators: vec![],
        };
        let v_no_wind = evaluate(
            &east_hand,
            &DuelValueContext {
                round_wind: None,
                seat_wind: None,
                is_dealer: true,
                ..DuelValueContext::default()
            },
        );
        assert!(v_no_wind.has_shape);
        assert!(!v_no_wind.yaku_ids.contains(&ID_BAKAZE));
        assert!(!v_no_wind.yaku_ids.contains(&ID_JIKAZE));

        let v_with_round = evaluate(
            &east_hand,
            &DuelValueContext {
                round_wind: Some(Wind::East),
                seat_wind: None,
                is_dealer: false,
                ..DuelValueContext::default()
            },
        );
        assert!(v_with_round.yaku_ids.contains(&ID_BAKAZE));
        assert!(!v_with_round.yaku_ids.contains(&ID_JIKAZE));

        // 1m pair pinfu with None winds (catches sentinel 0 == 1m bug!)
        let pinfu_1m_pair = HandInput {
            concealed_tiles: vec![
                t(0, 0),
                t(0, 1), // 11m pair
                t(3, 0),
                t(4, 1),
                t(5, 0), // 456m (non-aka)
                t(9, 0),
                t(10, 0),
                t(11, 0), // 123p
                t(18, 0),
                t(19, 0),
                t(20, 0), // 123s
                t(14, 0),
                t(15, 0), // 67p waiting 5p/8p
            ],
            melds: vec![],
            win_tile: t(16, 0), // 8p
            dora_indicators: vec![],
            ura_indicators: vec![],
        };
        let v_pinfu = evaluate(
            &pinfu_1m_pair,
            &DuelValueContext {
                is_tsumo: true,
                round_wind: None,
                seat_wind: None,
                is_dealer: false,
                ..DuelValueContext::default()
            },
        );
        assert!(v_pinfu.has_yaku);
        assert!(
            v_pinfu.yaku_ids.contains(&ID_PINFU),
            "1m pair must stay pinfu when winds are None"
        );
        assert_eq!(v_pinfu.fu, 20);
        assert_eq!(v_pinfu.han, 2);
        assert_eq!(
            duel_payout(
                &v_pinfu,
                false,
                DuelPayoutKind::FourPlayerTsumoTotal,
                KiriagePolicy::default(),
                true
            ),
            1500
        );
        assert_eq!(
            duel_payout(
                &v_pinfu,
                true,
                DuelPayoutKind::FourPlayerTsumoTotal,
                KiriagePolicy::default(),
                true
            ),
            2100
        );
    }

    #[test]
    fn dealer_flag_is_independent_of_seat_wind_and_distinguishes_tenhou_chiihou() {
        let south_hand = HandInput {
            concealed_tiles: vec![
                t(0, 0),
                t(1, 0),
                t(2, 0),
                t(9, 0),
                t(10, 0),
                t(11, 0),
                t(18, 0),
                t(19, 0),
                t(20, 0),
                t(28, 0),
                t(28, 1),
                t(28, 2), // SSS
                t(17, 0),
            ],
            melds: vec![],
            win_tile: t(17, 1),
            dora_indicators: vec![],
            ura_indicators: vec![],
        };
        let v_ko = evaluate(
            &south_hand,
            &DuelValueContext {
                round_wind: Some(Wind::East),
                seat_wind: Some(Wind::South),
                is_dealer: false,
                ..DuelValueContext::default()
            },
        );
        let v_oya = evaluate(
            &south_hand,
            &DuelValueContext {
                round_wind: Some(Wind::East),
                seat_wind: Some(Wind::South),
                is_dealer: true,
                ..DuelValueContext::default()
            },
        );
        assert!(v_ko.yaku_ids.contains(&ID_JIKAZE));
        assert!(v_oya.yaku_ids.contains(&ID_JIKAZE));
        assert_eq!(v_ko.han, v_oya.han);

        let v_tenho = evaluate(
            &south_hand,
            &DuelValueContext {
                is_tsumo: true,
                tsumo_first_turn: true,
                round_wind: None,
                seat_wind: None,
                is_dealer: true,
                ..DuelValueContext::default()
            },
        );
        let v_chiho = evaluate(
            &south_hand,
            &DuelValueContext {
                is_tsumo: true,
                tsumo_first_turn: true,
                round_wind: None,
                seat_wind: None,
                is_dealer: false,
                ..DuelValueContext::default()
            },
        );
        assert!(v_tenho.yaku_ids.contains(&ID_TENHO));
        assert!(v_chiho.yaku_ids.contains(&ID_CHIHO));
    }

    #[test]
    fn covers_chiitoitsu_kokushi_and_structural_waits_filters_fifth_copy_from_melds() {
        let chiitoi = HandInput {
            concealed_tiles: vec![
                t(0, 0),
                t(0, 1),
                t(2, 0),
                t(2, 1),
                t(9, 0),
                t(9, 1),
                t(11, 0),
                t(11, 1),
                t(18, 0),
                t(18, 1),
                t(27, 0),
                t(27, 1),
                t(31, 0),
            ],
            melds: vec![],
            win_tile: t(31, 1),
            dora_indicators: vec![],
            ura_indicators: vec![],
        };
        let v_chii = evaluate(&chiitoi, &DuelValueContext::default());
        assert!(v_chii.has_shape && v_chii.has_yaku);
        assert!(v_chii.yaku_ids.contains(&ID_CHITOITSU));
        assert_eq!(v_chii.fu, 25);

        // Kokushi single wait (pair 1m, missing 9m, win 9m)
        let kokushi_single = HandInput {
            concealed_tiles: vec![
                t(0, 0),
                t(0, 1),
                t(9, 0),
                t(17, 0),
                t(18, 0),
                t(26, 0),
                t(27, 0),
                t(28, 0),
                t(29, 0),
                t(30, 0),
                t(31, 0),
                t(32, 0),
                t(33, 0),
            ],
            melds: vec![],
            win_tile: t(8, 0), // 9m
            dora_indicators: vec![],
            ura_indicators: vec![],
        };
        let v_kokushi = evaluate(&kokushi_single, &DuelValueContext::default());
        assert!(v_kokushi.has_shape && v_kokushi.has_yaku);
        assert_eq!(v_kokushi.yakuman_mult, 1);
        assert!(v_kokushi.yaku_ids.contains(&ID_KOKUSHI));

        // Kokushi 13-sided wait: normalized to 1x when double_yakuman_kokushi_13 == false, 2x when true.
        let kokushi_13 = HandInput {
            concealed_tiles: vec![
                t(0, 0),
                t(8, 0),
                t(9, 0),
                t(17, 0),
                t(18, 0),
                t(26, 0),
                t(27, 0),
                t(28, 0),
                t(29, 0),
                t(30, 0),
                t(31, 0),
                t(32, 0),
                t(33, 0),
            ],
            melds: vec![],
            win_tile: t(0, 1),
            dora_indicators: vec![],
            ura_indicators: vec![],
        };
        let v_k13_single = evaluate(&kokushi_13, &DuelValueContext::default());
        assert_eq!(v_k13_single.yakuman_mult, 1);
        assert!(v_k13_single.yaku_ids.contains(&ID_KOKUSHI_13));
        let v_k13_double = evaluate(
            &kokushi_13,
            &DuelValueContext {
                double_yakuman_kokushi_13: true,
                ..DuelValueContext::default()
            },
        );
        assert_eq!(v_k13_double.yakuman_mult, 2);

        // Open Pon 111m + concealed 1m2m3m + 23m + 55p + 789s: player owns all 4 copies of 1m.
        let pon_1m = Meld::new(MeldType::Pon, vec![0, 1, 2], true, 1, Some(0));
        let concealed = vec![
            t(0, 3),
            t(1, 0),
            t(2, 0),
            t(1, 1),
            t(2, 1),
            t(13, 1),
            t(13, 2),
            t(24, 0),
            t(25, 0),
            t(26, 0),
        ];
        let waits = structural_waits(&concealed, &[pon_1m]);
        assert_eq!(waits, vec![tk(3)], "must exclude 5th-copy pseudo-wait 1m");
    }

    #[test]
    fn cross_rule_four_han_30_fu_and_local_sanshoku_tsuukan_decomposition_priority() {
        let m2_input = HandInput {
            concealed_tiles: vec![
                t(0, 0),
                t(1, 0),
                t(2, 0),
                t(18, 0),
                t(19, 0),
                t(20, 0),
                t(24, 0),
                t(25, 0),
                t(26, 0),
                t(10, 0),
                t(11, 0),
                t(4, 1),
                t(4, 2),
            ],
            melds: vec![],
            win_tile: t(9, 0),
            dora_indicators: vec![t(7, 0)],
            ura_indicators: vec![],
        };
        let v_4_30 = evaluate(
            &m2_input,
            &DuelValueContext {
                riichi: true,
                round_wind: Some(Wind::East),
                seat_wind: Some(Wind::South),
                is_dealer: false,
                ..DuelValueContext::default()
            },
        );
        assert!(v_4_30.yaku_ids.contains(&ID_SANSHOKU));
        assert_eq!((v_4_30.han, v_4_30.fu), (4, 30));

        let r_policy = KiriagePolicy {
            four_han_30_fu: false,
            three_han_60_fu: false,
        };
        assert_eq!(
            duel_payout(&v_4_30, false, DuelPayoutKind::RonTotal, r_policy, true),
            7700
        );

        let m_policy = KiriagePolicy {
            four_han_30_fu: true,
            three_han_60_fu: false,
        };
        assert_eq!(
            duel_payout(&v_4_30, false, DuelPayoutKind::RonTotal, m_policy, true),
            8000
        );
        assert_eq!(
            duel_payout(&v_4_30, true, DuelPayoutKind::RonTotal, m_policy, true),
            12000
        );

        let synthetic_3_60 = HandValue {
            has_shape: true,
            has_yaku: true,
            han: 3,
            yaku_han: 3,
            fu: 60,
            ..HandValue::default()
        };
        assert!(!is_mangan_or_higher(&synthetic_3_60, m_policy, true));
        assert_eq!(
            duel_payout(
                &synthetic_3_60,
                false,
                DuelPayoutKind::RonTotal,
                m_policy,
                true
            ),
            7700
        );

        // Decomposition priority proof: `1122334m 456p 789s` winning on `4m` (Ron):
        // - Without 三色通贯: `234m 234m 11m 456p 789s` => Pinfu(1)+Iipeikou(1) = 2 han 30 fu (NO 123m!)
        // - With 三色通贯 (2): `123m 123m 44m 456p 789s` => Iipeikou(1)+三色通贯(2) = 3 han 40 fu!
        let split_hand = HandInput {
            concealed_tiles: vec![
                t(0, 0),
                t(0, 1),
                t(1, 0),
                t(1, 1),
                t(2, 0),
                t(2, 1),
                t(3, 0),
                t(12, 0),
                t(13, 1),
                t(14, 0),
                t(24, 0),
                t(25, 0),
                t(26, 0),
            ],
            melds: vec![],
            win_tile: t(3, 1),
            dora_indicators: vec![],
            ura_indicators: vec![],
        };
        let v_without_local = evaluate(
            &split_hand,
            &DuelValueContext {
                sanshoku_tsuukan_han: 0,
                ..DuelValueContext::default()
            },
        );
        assert_eq!((v_without_local.han, v_without_local.fu), (2, 30));
        assert!(v_without_local.yaku_ids.contains(&ID_PINFU));
        assert!(v_without_local.yaku_ids.contains(&ID_IPEIKO));

        let v_with_local = evaluate(
            &split_hand,
            &DuelValueContext {
                sanshoku_tsuukan_han: 2,
                ..DuelValueContext::default()
            },
        );
        assert_eq!((v_with_local.han, v_with_local.fu), (3, 40));
        assert!(v_with_local.yaku_ids.contains(&ID_LOCAL_SANSHOKU_TSUUKAN));
        assert!(v_with_local.yaku_ids.contains(&ID_IPEIKO));
        assert!(!v_with_local.yaku_ids.contains(&ID_PINFU));
    }

    #[test]
    fn direct_14_tile_duel_value_rejects_meld_only_win_tile() {
        let t = |raw: u8| Tile136::new(raw).expect("valid tile");
        let input = HandInput {
            concealed_tiles: vec![
                t(12),
                t(17),
                t(20),
                t(24),
                t(28),
                t(32),
                t(40),
                t(44),
                t(48),
                t(53),
                t(54),
            ],
            melds: vec![Meld::new(MeldType::Pon, vec![0, 1, 2], true, 1, Some(0))],
            win_tile: t(3), // 1m exists only inside the open pon
            dora_indicators: Vec::new(),
            ura_indicators: Vec::new(),
        };
        let v = evaluate(&input, &DuelValueContext::default());
        assert!(!v.has_shape);
        assert!(!v.has_yaku);
    }
}
