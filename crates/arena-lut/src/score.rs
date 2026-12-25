//! Point calculation for 4-player and 3-player Riichi Mahjong.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Score {
    pub total: u32,
    pub pay_ron: u32,
    pub pay_tsumo_oya: u32,
    pub pay_tsumo_ko: u32,
}

#[inline]
pub fn calculate_score(
    han: u8,
    fu: u8,
    is_oya: bool,
    is_tsumo: bool,
    honba: u32,
    num_players: u8,
) -> Score {
    calculate_score_with_options(han, fu, is_oya, is_tsumo, honba, num_players, false, 100)
}

#[expect(
    clippy::too_many_arguments,
    reason = "extend the public score inputs with kiriage and honba overrides"
)]
pub fn calculate_score_with_options(
    han: u8,
    fu: u8,
    is_oya: bool,
    is_tsumo: bool,
    honba: u32,
    num_players: u8,
    kiriage_mangan: bool,
    honba_unit: u32,
) -> Score {
    let np = u32::from(num_players.max(2));
    let mut s = if han >= 5 {
        let base_points = match han {
            5 => 2000,
            6 | 7 => 3000,
            8..=10 => 4000,
            11 | 12 => 6000,
            _ => 8000 * (han as u32 / 13),
        };
        make_score_result(base_points, is_oya, is_tsumo, np)
    } else {
        let fu_rounded = round_up_fu(fu);
        let is_kiriage =
            kiriage_mangan && ((han == 4 && fu_rounded == 30) || (han == 3 && fu_rounded == 60));
        let bp = if is_kiriage {
            2000
        } else {
            (fu_rounded as u32) * (1u32 << (2 + han as u32))
        };
        if bp >= 2000 {
            make_score_result(2000, is_oya, is_tsumo, np)
        } else {
            make_score_result(bp, is_oya, is_tsumo, np)
        }
    };

    let honba_per_payer = honba.saturating_mul(honba_unit);
    let honba_total = honba_per_payer.saturating_mul(np - 1);
    if is_tsumo {
        if !is_oya {
            s.pay_tsumo_oya = s.pay_tsumo_oya.saturating_add(honba_per_payer);
        }
        s.pay_tsumo_ko = s.pay_tsumo_ko.saturating_add(honba_per_payer);
        s.total = s.total.saturating_add(honba_total);
    } else {
        s.pay_ron = s.pay_ron.saturating_add(honba_total);
        s.total = s.total.saturating_add(honba_total);
    }
    s
}

#[inline]
fn make_score_result(base_points: u32, is_oya: bool, is_tsumo: bool, np: u32) -> Score {
    let total_ron = if is_oya {
        ceil_100(base_points * 6)
    } else {
        ceil_100(base_points * 4)
    };

    let (pay_oya, pay_ko) = if is_oya {
        (0, ceil_100(base_points * 2))
    } else {
        (ceil_100(base_points * 2), ceil_100(base_points))
    };

    let total_tsumo = if is_oya {
        pay_ko * (np - 1)
    } else {
        pay_oya + pay_ko * (np - 2)
    };

    if is_tsumo {
        Score {
            total: total_tsumo,
            pay_ron: 0,
            pay_tsumo_oya: pay_oya,
            pay_tsumo_ko: pay_ko,
        }
    } else {
        Score {
            total: total_ron,
            pay_ron: total_ron,
            pay_tsumo_oya: 0,
            pay_tsumo_ko: 0,
        }
    }
}

#[inline]
fn round_up_fu(fu: u8) -> u8 {
    if fu == 25 {
        return 25;
    }
    fu.div_ceil(10).saturating_mul(10)
}

#[inline]
fn ceil_100(val: u32) -> u32 {
    val.div_ceil(100) * 100
}
