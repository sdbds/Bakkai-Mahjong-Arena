//! Yaku ID constants, metadata table, and pure Rust yaku/context structs.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Yaku {
    pub id: u32,
    pub name: String,
    pub name_en: String,
    pub tenhou_id: i32,
    pub mjsoul_id: i32,
}

/// Official yaku metadata table `(id, name, name_en, tenhou_id, mjsoul_id)`.
pub const YAKU_TABLE: &[(u32, &str, &str, i32, i32)] = &[
    // 1 Han
    (1, "門前清自摸和", "Menzen Tsumo", 0, 1),
    (2, "立直", "Riichi", 1, 2),
    (3, "槍槓", "Chankan", 3, 3),
    (4, "嶺上開花", "Rinshan Kaihou", 4, 4),
    (5, "海底摸月", "Haitei Raoyue", 5, 5),
    (6, "河底撈魚", "Houtei Raoyui", 6, 6),
    (7, "役牌 白", "Yakuhai (haku)", 18, 7),
    (8, "役牌 發", "Yakuhai (hatsu)", 19, 8),
    (9, "役牌 中", "Yakuhai (chun)", 20, 9),
    (10, "自風牌", "Yakuhai (seat wind)", 10, 10),
    (11, "場風牌", "Yakuhai (round wind)", 14, 11),
    (12, "断幺九", "Tanyao", 8, 12),
    (13, "一盃口", "Iipeiko", 9, 13),
    (14, "平和", "Pinfu", 7, 14),
    // 2 Han
    (15, "混全帯幺九", "Chantai", 23, 15),
    (16, "一気通貫", "Ittsu", 24, 16),
    (17, "三色同順", "Sanshoku Doujun", 25, 17),
    (18, "ダブル立直", "Double Riichi", 21, 18),
    (19, "三色同刻", "Sanshoku Doukou", 26, 19),
    (20, "三槓子", "San Kantsu", 27, 20),
    (21, "対々和", "Toitoi", 28, 21),
    (22, "三暗刻", "San Ankou", 29, 22),
    (23, "小三元", "Shou Sangen", 30, 23),
    (24, "混老頭", "Honroutou", 31, 24),
    (25, "七対子", "Chiitoitsu", 22, 25),
    // 3 Han
    (26, "純全帯幺九", "Junchan", 33, 26),
    (27, "混一色", "Honitsu", 34, 27),
    (28, "二盃口", "Ryanpeikou", 32, 28),
    // 6 Han
    (29, "清一色", "Chinitsu", 35, 29),
    // Special
    (30, "一発", "Ippatsu", 2, 30),
    (31, "ドラ", "Dora", 52, 31),
    (32, "赤ドラ", "Aka Dora", 54, 32),
    (33, "裏ドラ", "Ura Dora", 53, 33),
    (34, "抜きドラ", "Nuki Dora", 52, 34),
    // Yakuman
    (35, "天和", "Tenhou", 37, 35),
    (36, "地和", "Chiihou", 38, 36),
    (37, "大三元", "Dai Sangen", 39, 37),
    (38, "四暗刻", "Su Ankou", 40, 38),
    (39, "字一色", "Tsuu iisou", 42, 39),
    (40, "緑一色", "Ryuu iisou", 43, 40),
    (41, "清老頭", "Chinroutou", 44, 41),
    (42, "国士無双", "Kokushi Musou", 47, 42),
    (43, "小四喜", "Sho Suusi", 50, 43),
    (44, "四槓子", "Su Kantsu", 51, 44),
    (45, "九蓮宝燈", "Chuuren Poutou", 45, 45),
    // Double Yakuman
    (47, "純正九蓮宝燈", "Junsei Chuuren Poutou", 46, 47),
    (48, "四暗刻単騎", "Su Ankou Tanki", 41, 48),
    (49, "国士無双十三面待ち", "Kokushi Musou 13-men", 48, 49),
    (50, "大四喜", "Dai Suusi", 49, 50),
];

pub fn get_yaku_by_id(id: u32) -> Option<Yaku> {
    YAKU_TABLE.iter().find(|&&(yid, ..)| yid == id).map(
        |&(yid, name, name_en, tenhou_id, mjsoul_id)| Yaku {
            id: yid,
            name: name.to_string(),
            name_en: name_en.to_string(),
            tenhou_id,
            mjsoul_id,
        },
    )
}

pub fn get_all_yaku() -> Vec<Yaku> {
    YAKU_TABLE
        .iter()
        .map(|&(id, name, name_en, tenhou_id, mjsoul_id)| Yaku {
            id,
            name: name.to_string(),
            name_en: name_en.to_string(),
            tenhou_id,
            mjsoul_id,
        })
        .collect()
}

pub const ID_TSUMO: u32 = 1;
pub const ID_RIICHI: u32 = 2;
pub const ID_CHANKAN: u32 = 3;
pub const ID_RINSHAN: u32 = 4;
pub const ID_HAITEI: u32 = 5;
pub const ID_HOUTEI: u32 = 6;
pub const ID_HAKU: u32 = 7;
pub const ID_HATSU: u32 = 8;
pub const ID_CHUN: u32 = 9;
pub const ID_JIKAZE: u32 = 10;
pub const ID_BAKAZE: u32 = 11;
pub const ID_TANYAO: u32 = 12;
pub const ID_IPEIKO: u32 = 13;
pub const ID_PINFU: u32 = 14;
pub const ID_CHANTA: u32 = 15;
pub const ID_ITTSU: u32 = 16;
pub const ID_SANSHOKU: u32 = 17;
pub const ID_DOUBLE_RIICHI: u32 = 18;
pub const ID_SANSHOKU_DOKO: u32 = 19;
pub const ID_SANKANTSU: u32 = 20;
pub const ID_TOITOI: u32 = 21;
pub const ID_SANANKOU: u32 = 22;
pub const ID_SHOSANGEN: u32 = 23;
pub const ID_HONROUTO: u32 = 24;
pub const ID_CHITOITSU: u32 = 25;
pub const ID_JUNCHAN: u32 = 26;
pub const ID_HONITSU: u32 = 27;
pub const ID_RYANPEIKO: u32 = 28;
pub const ID_CHINITSU: u32 = 29;
pub const ID_IPPATSU: u32 = 30;
pub const ID_DORA: u32 = 31;
pub const ID_AKADORA: u32 = 32;
pub const ID_URADORA: u32 = 33;
pub const ID_NUKIDORA: u32 = 34;
pub const ID_TENHO: u32 = 35;
pub const ID_CHIHO: u32 = 36;
pub const ID_DAISANGEN: u32 = 37;
pub const ID_SUANKO: u32 = 38;
pub const ID_TSUISO: u32 = 39;
pub const ID_RYUISOU: u32 = 40;
pub const ID_CHINROUTO: u32 = 41;
pub const ID_KOKUSHI: u32 = 42;
pub const ID_SHOUSUUSHI: u32 = 43;
pub const ID_SUKANTSU: u32 = 44;
pub const ID_CHUUREN: u32 = 45;
pub const ID_JUNSEI_CHUUREN: u32 = 47;
pub const ID_SUANKO_TANKI: u32 = 48;
pub const ID_KOKUSHI_13: u32 = 49;
pub const ID_DAISUUSHI: u32 = 50;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct YakuResult {
    pub han: u8,
    pub fu: u8,
    pub yaku_ids: Vec<u32>,
    pub yakuman_count: u8,
}

#[derive(Debug, Clone, Copy)]
pub struct YakuContext {
    pub is_menzen: bool,
    pub is_reach: bool,
    pub is_ippatsu: bool,
    pub is_tsumo: bool,
    pub is_haitei: bool,
    pub is_houtei: bool,
    pub is_rinshan: bool,
    pub is_chankan: bool,
    pub is_tsumo_first_turn: bool,
    pub is_daburu_reach: bool,
    pub dora_count: u8,
    pub aka_dora: u8,
    pub ura_dora_count: u8,
    pub nukidora_count: u8,
    pub round_wind: u8, // 27=East, 28=South, etc.
    pub seat_wind: u8,
    pub allow_kuitan: bool,
}

impl Default for YakuContext {
    fn default() -> Self {
        Self {
            is_menzen: true,
            is_reach: false,
            is_ippatsu: false,
            is_tsumo: false,
            is_haitei: false,
            is_houtei: false,
            is_rinshan: false,
            is_chankan: false,
            is_tsumo_first_turn: false,
            is_daburu_reach: false,
            dora_count: 0,
            aka_dora: 0,
            ura_dora_count: 0,
            nukidora_count: 0,
            round_wind: 27,
            seat_wind: 27,
            allow_kuitan: true,
        }
    }
}
