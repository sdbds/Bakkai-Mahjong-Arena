//! Core Mahjong primitives (`Hand`, `Wind`, `Meld`, `Conditions`, `WinResult`).

use core::fmt;
use serde::{Deserialize, Deserializer, Serialize};

/// Bounded Mahjong tile kind (`0..=33`: `0..=8` man, `9..=17` pin, `18..=26` sou, `27..=33` honors).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[repr(transparent)]
pub struct TileKind(u8);

impl TileKind {
    pub const COUNT: usize = TILE_MAX;
    pub const MAX: u8 = (TILE_MAX - 1) as u8;
    pub const ALL: [Self; Self::COUNT] = {
        let mut arr = [Self(0); Self::COUNT];
        let mut i = 0usize;
        while i < Self::COUNT {
            arr[i] = Self(i as u8);
            i += 1;
        }
        arr
    };

    #[inline]
    pub const fn new(raw: u8) -> Option<Self> {
        if raw <= Self::MAX {
            Some(Self(raw))
        } else {
            None
        }
    }

    /// Return the `copy`-th (`0..=3`, masked via `& 3`) physical `Tile136` entity of this kind.
    #[inline]
    pub const fn tile_copy(self, copy: u8) -> Tile136 {
        Tile136(self.0 * 4 + (copy & 3))
    }

    #[inline]
    pub const fn get(self) -> u8 {
        self.0
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn suit(self) -> u8 {
        self.0 / 9
    }

    #[inline]
    pub const fn rank(self) -> u8 {
        self.0 % 9
    }

    #[inline]
    pub const fn is_terminal_or_honor(self) -> bool {
        self.0 >= 27 || self.0.is_multiple_of(9) || self.0 % 9 == 8
    }

    #[inline]
    pub const fn next_dora(self) -> Self {
        Self(standard_next_dora_tile(self.0))
    }
}

impl TryFrom<u8> for TileKind {
    type Error = u8;

    #[inline]
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Self::new(value).ok_or(value)
    }
}

impl From<TileKind> for u8 {
    #[inline]
    fn from(value: TileKind) -> Self {
        value.0
    }
}

impl fmt::Display for TileKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TileKind({})", self.0)
    }
}

impl<'de> Deserialize<'de> for TileKind {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u8::deserialize(deserializer)?;
        Self::new(raw)
            .ok_or_else(|| serde::de::Error::custom(format!("TileKind out of range: {raw}")))
    }
}

/// Bounded physical Mahjong tile entity (`0..=135`, four copies per `TileKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[repr(transparent)]
pub struct Tile136(u8);

impl Tile136 {
    pub const COUNT: usize = TILES_4P;
    pub const MAX: u8 = (TILES_4P - 1) as u8;
    pub const ZERO: Self = Self(0);
    pub const ALL: [Self; Self::COUNT] = {
        let mut arr = [Self::ZERO; Self::COUNT];
        let mut i = 0usize;
        while i < Self::COUNT {
            arr[i] = Self(i as u8);
            i += 1;
        }
        arr
    };

    #[inline]
    pub const fn new(raw: u8) -> Option<Self> {
        if raw <= Self::MAX {
            Some(Self(raw))
        } else {
            None
        }
    }

    #[inline]
    pub const fn get(self) -> u8 {
        self.0
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn kind(self) -> TileKind {
        TileKind(self.0 / 4)
    }

    #[inline]
    pub const fn copy_index(self) -> u8 {
        self.0 % 4
    }

    /// Default 4P red-five entity IDs (`16` = 0m, `52` = 0p, `88` = 0s).
    #[inline]
    pub const fn is_default_red_five(self) -> bool {
        matches!(self.0, 16 | 52 | 88)
    }
}

impl TryFrom<u8> for Tile136 {
    type Error = u8;

    #[inline]
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Self::new(value).ok_or(value)
    }
}

impl From<Tile136> for u8 {
    #[inline]
    fn from(value: Tile136) -> Self {
        value.0
    }
}

impl fmt::Display for Tile136 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tile136({})", self.0)
    }
}

impl<'de> Deserialize<'de> for Tile136 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u8::deserialize(deserializer)?;
        Self::new(raw)
            .ok_or_else(|| serde::de::Error::custom(format!("Tile136 out of range: {raw}")))
    }
}

pub const TILE_MAX: usize = 34;
pub const TILE_COPIES: usize = 4;
pub const TILES_4P: usize = 136;
pub const TILES_3P: usize = 108;
pub const INITIAL_HAND_SIZE: usize = 13;

/// Valid tile type indices (`0..34`) in 3-player Sanma (excludes `2m..8m`, i.e., `1..=7`).
pub const SANMA_VALID_TILE_TYPES: [u8; 27] = [
    0, 8, // 1m, 9m
    9, 10, 11, 12, 13, 14, 15, 16, 17, // 1p..9p
    18, 19, 20, 21, 22, 23, 24, 25, 26, // 1s..9s
    27, 28, 29, 30, 31, 32, 33, // E, S, W, N, P, F, C
];

/// A hand representation using a histogram of tile types (`0..34`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hand {
    pub counts: [u8; TILE_MAX],
}

impl Hand {
    pub fn new(tiles: Option<Vec<u8>>) -> Self {
        let mut h = Hand {
            counts: [0; TILE_MAX],
        };
        if let Some(ts) = tiles {
            for t in ts {
                h.add(t);
            }
        }
        h
    }

    #[inline]
    pub fn add(&mut self, t: u8) {
        if (t as usize) < TILE_MAX {
            self.counts[t as usize] = self.counts[t as usize].saturating_add(1);
        }
    }

    #[inline]
    pub fn remove(&mut self, t: u8) {
        if (t as usize) < TILE_MAX && self.counts[t as usize] > 0 {
            self.counts[t as usize] -= 1;
        }
    }
}

impl Default for Hand {
    fn default() -> Self {
        Hand {
            counts: [0; TILE_MAX],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeldType {
    Chi = 0,
    Pon = 1,
    Daiminkan = 2,
    Ankan = 3,
    Kakan = 4,
}

/// Wind directions used for seat wind and prevailing round wind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum Wind {
    #[default]
    East = 0,
    South = 1,
    West = 2,
    North = 3,
}

impl From<u8> for Wind {
    #[inline]
    fn from(val: u8) -> Self {
        match val % 4 {
            0 => Wind::East,
            1 => Wind::South,
            2 => Wind::West,
            _ => Wind::North,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Meld {
    pub meld_type: MeldType,
    pub tiles: Vec<u8>,
    pub opened: bool,
    pub from_who: i8,
    /// The tile claimed from another player's discard (for chi/pon/daiminkan).
    /// None for ankan/kakan or melds not involving a discard claim.
    pub called_tile: Option<u8>,
}

impl Meld {
    pub fn new(
        meld_type: MeldType,
        tiles: Vec<u8>,
        opened: bool,
        from_who: i8,
        called_tile: Option<u8>,
    ) -> Self {
        Self {
            meld_type,
            tiles,
            opened,
            from_who,
            called_tile,
        }
    }

    pub fn tiles_as_u32(&self) -> Vec<u32> {
        self.tiles.iter().map(|&t| t as u32).collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Conditions {
    pub tsumo: bool,
    pub riichi: bool,
    pub double_riichi: bool,
    pub ippatsu: bool,
    pub haitei: bool,
    pub houtei: bool,
    pub rinshan: bool,
    pub player_wind: Wind,
    pub round_wind: Wind,
    pub chankan: bool,
    pub tsumo_first_turn: bool,
    pub riichi_sticks: u32,
    pub honba: u32,
    pub kita_count: u8,
    pub is_sanma: bool,
    pub num_players: u8,
}

impl Default for Conditions {
    fn default() -> Self {
        Self {
            tsumo: false,
            riichi: false,
            double_riichi: false,
            ippatsu: false,
            haitei: false,
            houtei: false,
            rinshan: false,
            player_wind: Wind::East,
            round_wind: Wind::East,
            chankan: false,
            tsumo_first_turn: false,
            riichi_sticks: 0,
            honba: 0,
            kita_count: 0,
            is_sanma: false,
            num_players: 4,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WinResult {
    pub is_win: bool,
    pub yakuman: bool,
    pub ron_agari: u32,
    pub tsumo_agari_oya: u32,
    pub tsumo_agari_ko: u32,
    pub yaku: Vec<u32>,
    pub han: u32,
    pub fu: u32,
    pub pao_payer: Option<u8>,
    pub has_win_shape: bool,
}

impl WinResult {
    #[expect(
        clippy::too_many_arguments,
        reason = "WinResult::new preserves the public ordering of payment and yaku fields"
    )]
    pub fn new(
        is_win: bool,
        yakuman: bool,
        ron_agari: u32,
        tsumo_agari_oya: u32,
        tsumo_agari_ko: u32,
        yaku: Vec<u32>,
        han: u32,
        fu: u32,
        pao_payer: Option<u8>,
        has_win_shape: bool,
    ) -> Self {
        Self {
            is_win,
            yakuman,
            ron_agari,
            tsumo_agari_oya,
            tsumo_agari_ko,
            yaku,
            han,
            fu,
            pao_payer,
            has_win_shape,
        }
    }

    pub fn yaku_list(&self) -> Vec<crate::yaku::Yaku> {
        self.yaku
            .iter()
            .filter_map(|&id| crate::yaku::get_yaku_by_id(id))
            .collect()
    }
}

/// Returns `true` if physical tile ID `t` (`0..136`) is a terminal or honor (yaochuu).
#[inline]
pub const fn is_terminal_tile(t: u8) -> bool {
    let t_type = t / 4;
    let rank = t_type % 9;
    let suit = t_type / 9;
    suit == 3 || rank == 0 || rank == 8
}

/// Returns `true` if physical tile ID `tile_id` (`0..136`) is excluded in 3P Sanma (`2m..8m`).
#[inline]
pub const fn is_sanma_excluded_tile(tile_id: u8) -> bool {
    let tile_type = tile_id / 4;
    tile_type >= 1 && tile_type <= 7
}

/// Standard 4P dora wrapping on tile types (`0..34`).
#[inline]
pub const fn standard_next_dora_tile(tile: u8) -> u8 {
    match tile {
        0..=8 => (tile + 1) % 9,
        9..=17 => 9 + (tile - 9 + 1) % 9,
        18..=26 => 18 + (tile - 18 + 1) % 9,
        27..=30 => 27 + (tile - 27 + 1) % 4,
        31..=33 => 31 + (tile - 31 + 1) % 3,
        _ => tile,
    }
}

/// Sanma (3P) dora wrapping on tile types (`0..34`): `1m -> 9m -> 1m`.
#[inline]
pub const fn sanma_next_dora_tile(tile: u8) -> u8 {
    match tile {
        0 => 8,
        8 => 0,
        _ => standard_next_dora_tile(tile),
    }
}
