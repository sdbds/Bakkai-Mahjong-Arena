//! Complete 31-field `GameRule` configuration, official presets, settlement math, and red-five helpers.

use serde::{Deserialize, Serialize};

const fn default_true() -> bool {
    true
}
const fn is_true(v: &bool) -> bool {
    *v
}
const fn is_false(v: &bool) -> bool {
    !*v
}
const fn default_one() -> u8 {
    1
}
const fn default_honba_unit() -> u32 {
    100
}
const fn default_uma_tenhou() -> [i32; 4] {
    [20_000, 10_000, -10_000, -20_000]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GameRule {
    pub allows_ron_on_ankan_for_kokushi_musou: bool,
    pub is_kokushi_musou_13machi_double: bool,
    pub is_suuankou_tanki_double: bool,
    pub is_junsei_chuurenpoutou_double: bool,
    pub is_daisuushii_double: bool,
    pub yakuman_pao_is_liability_only: bool,
    pub sanchaho_is_draw: bool,
    pub kuikae_forbidden: bool,

    /// Treat the dealer's uninterrupted initial 14 tiles as hand tiles when
    /// recording a discard. This does not change the first-draw win context.
    #[serde(default)]
    pub dealer_first_discard_is_tedashi: bool,

    // --- Extended Arena Custom Rules ---
    /// Starting score per player (`0` = engine default: `25_000` for 4P, `35_000` for 3P).
    #[serde(default)]
    pub starting_score: i32,
    /// Minimum score required to end a match at South-4 / East-4 (`0` = engine default: `30_000` 4P, `40_000` 3P).
    #[serde(default)]
    pub min_win_score: i32,
    /// Placement bonus (`uma`) in points excluding `oka` (`[1st, 2nd, 3rd, 4th]`; for 3P the first 3 entries are used).
    #[serde(default = "default_uma_tenhou")]
    pub uma: [i32; 4],
    /// Honba payment per non-winner on tsumo (`100` -> `300` total on 4P ron, `200` on 3P ron).
    #[serde(default = "default_honba_unit")]
    pub honba_unit: u32,
    /// Exhaustive-draw tenpai pool (`0` = engine default: `3_000` for 4P, `2_000` for 3P).
    #[serde(default)]
    pub tenpai_pool: i32,

    /// Number of red 5m copies (`0..=4`).
    #[serde(default = "default_one")]
    pub aka_man: u8,
    /// Number of red 5p copies (`0..=4`).
    #[serde(default = "default_one")]
    pub aka_pin: u8,
    /// Number of red 5s copies (`0..=4`).
    #[serde(default = "default_one")]
    pub aka_sou: u8,

    /// Whether open tanyao (kuitan) is allowed.
    #[serde(default = "default_true")]
    pub kuitan_allowed: bool,
    /// Round `4 han 30 fu` and `3 han 60 fu` up to Mangan (`2_000` base points, e.g. M-League / WRC).
    #[serde(default)]
    pub kiriage_mangan: bool,
    /// Count `13+` non-yakuman han as Kazoe Yakuman (`false` caps at Sanbaiman, e.g. M-League / WRC).
    #[serde(default = "default_true")]
    pub kazoe_yakuman: bool,
    /// Reveal ura-dora on riichi wins.
    #[serde(default = "default_true")]
    pub ura_dora_enabled: bool,
    /// Reveal extra dora indicators on kans.
    #[serde(default = "default_true")]
    pub kan_dora_enabled: bool,
    /// Allow multiple simultaneous ron winners (`false` = head-bump / atamahane, e.g. M-League / WRC).
    #[serde(default = "default_true")]
    pub double_ron_allowed: bool,

    /// End the match immediately when any player's score drops below `0` (`false` in M-League / WRC).
    #[serde(default = "default_true")]
    pub tobi_ends_game: bool,
    /// Allow All-Last top dealer to end the match upon renchan (`false` in M-League / WRC).
    #[serde(default = "default_true")]
    pub agari_yame: bool,
    /// Extend into West / South sudden death when max score `< min_win_score` (`false` in M-League / WRC).
    #[serde(default = "default_true")]
    pub sudden_death: bool,

    /// Abortive / special draw toggles.
    #[serde(default = "default_true")]
    pub kyuushu_kyuuhai: bool,
    #[serde(default = "default_true")]
    pub sufuurenta: bool,
    #[serde(default = "default_true")]
    pub suukansansen: bool,
    #[serde(default = "default_true")]
    pub suucha_riichi: bool,
    #[serde(default = "default_true")]
    pub nagashi_mangan: bool,
    /// Split combined placement bonuses (`oka + uma`) equally among tied players
    /// (`true` in M-League / WRC / EMA; `false` = seat-order tiebreak as in Tenhou / Majsoul).
    #[serde(default)]
    pub split_tie_uma: bool,
    /// Allow declaring riichi when fewer than a full draw cycle remains in the live wall
    /// (`drawable_count >= 1`, still disallowed on haitei draw when `drawable_count == 0`).
    /// `true` in official M-League; `false` in Tenhou / Majsoul / WRC / EMA.
    #[serde(default)]
    pub allow_riichi_without_next_draw: bool,
    /// Score a double-wind pair (round wind == seat wind) as 4 fu (`true` in Tenhou / Majsoul;
    /// `false` = 2 fu in M-League / WRC).
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub double_wind_4fu: bool,
    /// Allow opponents to declare Ron on a Sanma Kita (North extraction).
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub allows_ron_on_kita: bool,
    /// When `allows_ron_on_kita` is `true`, restrict Kita Ron strictly to Kokushi Musou
    /// (`false` in Tenhou / Majsoul where any valid 1-han hand may Ron Kita).
    #[serde(default, skip_serializing_if = "is_false")]
    pub kita_ron_kokushi_only: bool,
    /// Clear all players' Ippatsu cycle immediately when Kita is declared, BEFORE checking
    /// Kita Ron claims (`true` in Tenhou Sanma; `false` in Mahjong Soul Sanma where Kita Ron
    /// still preserves Ippatsu until Kita commits unrobbed).
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub kita_breaks_ippatsu_immediately: bool,
}

#[expect(
    clippy::derivable_impls,
    reason = "struct update base Self::default_tenhou() sets non-zero/true defaults"
)]
impl Default for GameRule {
    fn default() -> Self {
        Self {
            starting_score: 0,
            min_win_score: 0,
            tenpai_pool: 0,
            ..Self::default_tenhou()
        }
    }
}

impl GameRule {
    pub const PRESET_NAMES: [&'static str; 7] = [
        "tenhou",
        "mleague",
        "majsoul",
        "wrc",
        "ema",
        "sanma_tenhou",
        "sanma_majsoul",
    ];

    pub const fn default_tenhou() -> Self {
        Self {
            allows_ron_on_ankan_for_kokushi_musou: false,
            is_kokushi_musou_13machi_double: false,
            is_suuankou_tanki_double: false,
            is_junsei_chuurenpoutou_double: false,
            is_daisuushii_double: false,
            yakuman_pao_is_liability_only: false,
            sanchaho_is_draw: true,
            kuikae_forbidden: true,
            dealer_first_discard_is_tedashi: false,
            starting_score: 25_000,
            min_win_score: 30_000,
            uma: [20_000, 10_000, -10_000, -20_000],
            honba_unit: 100,
            tenpai_pool: 3_000,
            aka_man: 1,
            aka_pin: 1,
            aka_sou: 1,
            kuitan_allowed: true,
            kiriage_mangan: false,
            kazoe_yakuman: true,
            ura_dora_enabled: true,
            kan_dora_enabled: true,
            double_ron_allowed: true,
            tobi_ends_game: true,
            agari_yame: true,
            sudden_death: true,
            kyuushu_kyuuhai: true,
            sufuurenta: true,
            suukansansen: true,
            suucha_riichi: true,
            nagashi_mangan: true,
            split_tie_uma: false,
            allow_riichi_without_next_draw: false,
            double_wind_4fu: true,
            allows_ron_on_kita: true,
            kita_ron_kokushi_only: false,
            kita_breaks_ippatsu_immediately: true,
        }
    }

    pub const fn default_mjsoul() -> Self {
        Self {
            allows_ron_on_ankan_for_kokushi_musou: true,
            is_kokushi_musou_13machi_double: true,
            is_suuankou_tanki_double: true,
            is_junsei_chuurenpoutou_double: true,
            is_daisuushii_double: true,
            yakuman_pao_is_liability_only: true,
            sanchaho_is_draw: false,
            kuikae_forbidden: true,
            dealer_first_discard_is_tedashi: true,
            uma: [15_000, 5_000, -5_000, -15_000],
            kita_breaks_ippatsu_immediately: false,
            ..Self::default_tenhou()
        }
    }

    pub const fn default_mleague() -> Self {
        Self {
            allows_ron_on_ankan_for_kokushi_musou: true,
            is_kokushi_musou_13machi_double: false,
            is_suuankou_tanki_double: false,
            is_junsei_chuurenpoutou_double: false,
            is_daisuushii_double: false,
            yakuman_pao_is_liability_only: true,
            sanchaho_is_draw: false,
            kuikae_forbidden: true,
            dealer_first_discard_is_tedashi: false,
            starting_score: 25_000,
            min_win_score: 30_000,
            uma: [30_000, 10_000, -10_000, -30_000],
            honba_unit: 100,
            tenpai_pool: 3_000,
            aka_man: 1,
            aka_pin: 1,
            aka_sou: 1,
            kuitan_allowed: true,
            kiriage_mangan: true,
            kazoe_yakuman: false,
            ura_dora_enabled: true,
            kan_dora_enabled: true,
            double_ron_allowed: false,
            tobi_ends_game: false,
            agari_yame: false,
            sudden_death: false,
            kyuushu_kyuuhai: false,
            sufuurenta: false,
            suukansansen: false,
            suucha_riichi: false,
            nagashi_mangan: false,
            split_tie_uma: true,
            allow_riichi_without_next_draw: true,
            double_wind_4fu: false,
            allows_ron_on_kita: true,
            kita_ron_kokushi_only: false,
            kita_breaks_ippatsu_immediately: true,
        }
    }

    pub const fn default_wrc() -> Self {
        Self {
            starting_score: 30_000,
            min_win_score: 30_000,
            uma: [15_000, 5_000, -5_000, -15_000],
            aka_man: 0,
            aka_pin: 0,
            aka_sou: 0,
            allow_riichi_without_next_draw: false,
            ..Self::default_mleague()
        }
    }

    pub const fn default_ema() -> Self {
        Self::default_wrc()
    }

    pub const fn default_sanma_tenhou() -> Self {
        Self {
            starting_score: 35_000,
            min_win_score: 40_000,
            uma: [20_000, 0, -20_000, 0],
            tenpai_pool: 2_000,
            aka_man: 0,
            aka_pin: 1,
            aka_sou: 1,
            sufuurenta: false,
            suucha_riichi: false,
            ..Self::default_tenhou()
        }
    }

    pub const fn default_sanma_mjsoul() -> Self {
        Self {
            starting_score: 35_000,
            min_win_score: 40_000,
            uma: [15_000, 0, -15_000, 0],
            tenpai_pool: 2_000,
            aka_man: 0,
            aka_pin: 1,
            aka_sou: 1,
            sufuurenta: false,
            suucha_riichi: false,
            ..Self::default_mjsoul()
        }
    }

    pub fn from_preset(name: &str) -> Option<Self> {
        let key = name.trim().to_ascii_lowercase().replace('-', "_");
        match key.as_str() {
            "tenhou" | "tenhou_4p" | "yonma_tenhou" => Some(Self::default_tenhou()),
            "mleague" | "m_league" => Some(Self::default_mleague()),
            "majsoul" | "mjsoul" | "mahjongsoul" => Some(Self::default_mjsoul()),
            "wrc" => Some(Self::default_wrc()),
            "ema" => Some(Self::default_ema()),
            "sanma" | "sanma_tenhou" | "tenhou_3p" => Some(Self::default_sanma_tenhou()),
            "sanma_majsoul" | "sanma_mjsoul" | "majsoul_3p" => Some(Self::default_sanma_mjsoul()),
            _ => None,
        }
    }

    #[inline]
    pub const fn effective_starting_score(&self, num_players: u8) -> i32 {
        if self.starting_score > 0 {
            self.starting_score
        } else if num_players == 3 {
            35_000
        } else {
            25_000
        }
    }

    #[inline]
    pub const fn effective_min_win_score(&self, num_players: u8) -> i32 {
        if self.min_win_score > 0 {
            self.min_win_score
        } else if num_players == 3 {
            40_000
        } else {
            30_000
        }
    }

    /// Schedule the next hand from settled scores, before leftover deposits are awarded.
    /// Returns (dealer, round wind), or None when the match ends.
    pub fn next_dealer_and_wind(
        &self,
        game_mode: u8,
        scores: &[i32],
        dealer: u8,
        wind: u8,
        renchan: bool,
        abortive_draw: bool,
    ) -> Option<(u8, u8)> {
        let last_wind = match game_mode {
            1 | 4 => 0,       // East only
            2 | 5 => 1,       // Hanchan
            _ => return None, // Single hand
        };
        if self.tobi_ends_game && scores.iter().any(|&score| score < 0) {
            return None;
        }
        if abortive_draw {
            return Some((dealer, wind));
        }

        let np = scores.len() as u8;
        let target = self.effective_min_win_score(np);
        let last_dealer = dealer + 1 == np;
        if renchan {
            let all_last = wind > last_wind || (wind == last_wind && last_dealer);
            if all_last && self.agari_yame {
                // Earlier starting seat wins a tie, just as in the main referee.
                let (leader, &score) = scores
                    .iter()
                    .enumerate()
                    .max_by_key(|&(seat, &score)| (score, std::cmp::Reverse(seat)))?;
                if leader == usize::from(dealer) && score >= target {
                    return None;
                }
            }
            return Some((dealer, wind));
        }

        let next_wind = wind.saturating_add(u8::from(last_dealer));
        // At most one extension wind; a non-repeating hand can end it mid-wind.
        if next_wind > last_wind
            && (!self.sudden_death
                || next_wind > last_wind + 1
                || scores.iter().any(|&score| score >= target))
        {
            return None;
        }
        Some((if last_dealer { 0 } else { dealer + 1 }, next_wind))
    }

    #[inline]
    pub const fn effective_tenpai_pool(&self, num_players: u8) -> i32 {
        if self.tenpai_pool > 0 {
            self.tenpai_pool
        } else if num_players == 3 {
            2_000
        } else {
            3_000
        }
    }

    /// Keep equal shares whenever possible. Otherwise split in hundreds (or
    /// single points for custom pools), with the remainder in seat order.
    pub fn distribute_tenpai_pool(&self, tenpai: &[bool]) -> [i32; 4] {
        let mut deltas = [0; 4];
        let winners = tenpai.iter().filter(|&&tp| tp).count();
        if winners == 0 || winners == tenpai.len() {
            return deltas;
        }
        let pool = self.effective_tenpai_pool(tenpai.len() as u8);
        let sizes = [(tenpai.len() - winners) as i32, winners as i32];
        let mut indices = [0, 0];
        for (&tp, delta) in tenpai.iter().zip(&mut deltas) {
            let group = usize::from(tp);
            let size = sizes[group];
            let unit = if pool % size != 0 && pool % 100 == 0 {
                100
            } else {
                1
            };
            let units = pool / unit;
            let extra = i32::from(indices[group] < units % size);
            indices[group] += 1;
            let share = (units / size + extra) * unit;
            *delta = if tp { share } else { -share };
        }
        deltas
    }

    #[inline]
    pub const fn effective_uma(&self, num_players: u8) -> [i32; 4] {
        if num_players == 3
            && self.uma[0] == 20_000
            && self.uma[1] == 10_000
            && self.uma[2] == -10_000
            && self.uma[3] == -20_000
        {
            [20_000, 0, -20_000, 0]
        } else {
            self.uma
        }
    }

    pub fn compute_ranks_and_payoffs(&self, scores: &[i32]) -> (Vec<usize>, Vec<i32>) {
        let np = scores.len();
        let mut order: Vec<usize> = (0..np).collect();
        order.sort_by_key(|&seat| (std::cmp::Reverse(scores[seat]), seat));

        let start = self.effective_starting_score(np as u8);
        let ret = self.effective_min_win_score(np as u8);
        let uma = self.effective_uma(np as u8);
        let oka_total = (ret - start) * (np as i32);
        let slot_bonus = |r: usize| -> i32 {
            uma.get(r).copied().unwrap_or(0) + if r == 0 { oka_total } else { 0 }
        };

        let mut ranks = vec![0usize; np];
        let mut payoffs = vec![0i32; np];

        let mut g_start = 0usize;
        while g_start < np {
            let group_score = scores[order[g_start]];
            let mut g_end = g_start + 1;
            while g_end < np && scores[order[g_end]] == group_score {
                g_end += 1;
            }
            let k = g_end - g_start;

            if !self.split_tie_uma || k == 1 {
                for (r, &seat) in order[g_start..g_end].iter().enumerate() {
                    let slot = g_start + r;
                    ranks[seat] = slot;
                    payoffs[seat] = (scores[seat] - ret) + slot_bonus(slot);
                }
            } else {
                let pool: i32 = (g_start..g_end).map(slot_bonus).sum();
                let k_i32 = k as i32;
                let (base_share, step, rem) = if pool % k_i32 == 0 {
                    (pool / k_i32, 0i32, 0usize)
                } else if pool % 100 == 0 {
                    let units = pool / 100;
                    (
                        units.div_euclid(k_i32) * 100,
                        100i32,
                        units.rem_euclid(k_i32) as usize,
                    )
                } else {
                    (
                        pool.div_euclid(k_i32),
                        1i32,
                        pool.rem_euclid(k_i32) as usize,
                    )
                };
                for (idx, &seat) in order[g_start..g_end].iter().enumerate() {
                    ranks[seat] = g_start;
                    let bonus = base_share + if idx < rem { step } else { 0 };
                    payoffs[seat] = (scores[seat] - ret) + bonus;
                }
            }

            g_start = g_end;
        }

        (ranks, payoffs)
    }

    pub fn compute_payoffs(&self, scores: &[i32], ranks_0based: &[usize]) -> Vec<i32> {
        if self.split_tie_uma {
            return self.compute_ranks_and_payoffs(scores).1;
        }
        let np = scores.len();
        let start = self.effective_starting_score(np as u8);
        let ret = self.effective_min_win_score(np as u8);
        let uma = self.effective_uma(np as u8);
        let oka_total = (ret - start) * (np as i32);
        (0..np)
            .map(|seat| {
                let r0 = ranks_0based[seat];
                let uma_pts = uma.get(r0).copied().unwrap_or(0);
                let oka_pts = if r0 == 0 { oka_total } else { 0 };
                (scores[seat] - ret) + uma_pts + oka_pts
            })
            .collect()
    }

    /// Physical 136-tile red-five membership check honoring custom `aka_man/pin/sou` counts (`0..=4`).
    #[inline]
    pub const fn is_aka_tile(&self, tid: u8) -> bool {
        let kind = tid / 4;
        let copy = tid % 4;
        match kind {
            4 => copy < self.aka_man,
            13 => copy < self.aka_pin,
            22 => copy < self.aka_sou,
            _ => false,
        }
    }

    /// Compute effective yakuman multiplier honoring double-yakuman toggles on `GameRule`.
    pub fn effective_yakuman_count(&self, yaku_ids: &[u32]) -> u8 {
        use crate::yaku::{
            ID_CHIHO, ID_CHINROUTO, ID_CHUUREN, ID_DAISANGEN, ID_DAISUUSHI, ID_JUNSEI_CHUUREN,
            ID_KOKUSHI, ID_KOKUSHI_13, ID_RYUISOU, ID_SHOUSUUSHI, ID_SUANKO, ID_SUANKO_TANKI,
            ID_SUKANTSU, ID_TENHO, ID_TSUISO,
        };
        let mut mult = 0u8;
        for &id in yaku_ids {
            mult += match id {
                ID_TENHO | ID_CHIHO | ID_DAISANGEN | ID_SUANKO | ID_TSUISO | ID_RYUISOU
                | ID_CHINROUTO | ID_KOKUSHI | ID_SHOUSUUSHI | ID_SUKANTSU | ID_CHUUREN => 1,
                ID_KOKUSHI_13 => {
                    if self.is_kokushi_musou_13machi_double {
                        2
                    } else {
                        1
                    }
                }
                ID_SUANKO_TANKI => {
                    if self.is_suuankou_tanki_double {
                        2
                    } else {
                        1
                    }
                }
                ID_JUNSEI_CHUUREN => {
                    if self.is_junsei_chuurenpoutou_double {
                        2
                    } else {
                        1
                    }
                }
                ID_DAISUUSHI => {
                    if self.is_daisuushii_double {
                        2
                    } else {
                        1
                    }
                }
                _ => 0,
            };
        }
        mult
    }

    /// Distribute unclaimed end-of-game riichi sticks (`riichi_sticks * 1000`) among 1st-place seat(s).
    ///
    /// - When `split_tie_uma == false` (Tenhou / Majsoul): full pot goes to the earliest seat tied for 1st.
    /// - When `split_tie_uma == true` (M-League / WRC / EMA): split equally among all seats tied for 1st;
    ///   when 3 seats tie on sticks not divisible by 3, official M-League divides each remainder stick
    ///   `400 / 300 / 300` (e.g., 2 sticks -> `800 / 600 / 600`) favoring the seat closest to East-1 (`seat 0`).
    pub fn distribute_end_game_deposit(&self, scores: &[i32], riichi_sticks: u32) -> [i32; 4] {
        let mut deltas = [0i32; 4];
        if riichi_sticks == 0 || scores.is_empty() {
            return deltas;
        }
        let deposit = riichi_sticks as i32 * 1000;
        let max_score = scores.iter().copied().max().unwrap_or(0);
        if !self.split_tie_uma {
            if let Some(top) = scores.iter().position(|&sc| sc == max_score) {
                deltas[top] = deposit;
            }
            return deltas;
        }
        let tied_top: Vec<usize> = scores
            .iter()
            .enumerate()
            .filter_map(|(seat, &sc)| (sc == max_score).then_some(seat))
            .collect();
        let k = tied_top.len();
        if k == 1 {
            deltas[tied_top[0]] = deposit;
        } else if deposit % (k as i32) == 0 {
            let share = deposit / (k as i32);
            for &seat in &tied_top {
                deltas[seat] = share;
            }
        } else if k == 3 {
            let sticks = riichi_sticks as i32;
            let full_cycles = sticks / 3;
            let rem_sticks = sticks % 3;
            deltas[tied_top[0]] = full_cycles * 1000 + rem_sticks * 400;
            deltas[tied_top[1]] = full_cycles * 1000 + rem_sticks * 300;
            deltas[tied_top[2]] = full_cycles * 1000 + rem_sticks * 300;
        } else {
            let base = (deposit / 100) / (k as i32);
            let rem = (deposit / 100) % (k as i32);
            for (i, &seat) in tied_top.iter().enumerate() {
                deltas[seat] = (base + i32::from((i as i32) < rem)) * 100;
            }
        }
        deltas
    }
}
