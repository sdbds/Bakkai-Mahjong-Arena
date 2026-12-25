//! Core constants and bounded domain types for native 27-tile / 29-face / 2-opponent Sanma Reader V6.1.

use crate::schema::{CacheError, Result};
pub use arena_lut::bitpack::{
    FACE37_TO_SANMA29, SANMA27_COUNT, SANMA27_NORTH, SANMA27_TO_TILE34, SANMA29_COUNT,
    SANMA29_TO_FACE37, TILE34_TO_SANMA27, sanma29_to_sanma27, tid_to_sanma29,
};
use serde::{Deserialize, Serialize};

pub const FEATURE_SCHEMA_SANMA_V6: &str = "defense-sanma-v6";
pub const FEATURE_SCHEMA_SANMA_V62: &str = "defense-sanma-v6.2";
pub const EVENT_SCHEMA_SANMA_V3: &str = "defense-public-events-v3-sanma";
pub const COMPACT_V5_SANMA_PACKET_SCHEMA: &str = "defense-compact-v5-sanma-packet-v2";
pub const COMPACT_V5_SANMA_PACKET_SCHEMA_V3: &str = "defense-compact-v5-sanma-packet-v3";
pub const STYLE_SCHEMA_SANMA_V2: &str = "sanma-style32-v2";
pub const STYLE_SCHEMA_SANMA_V3: &str = "sanma-style32-v3";
pub const DEFAULT_SANMA_FORMAT_TAG: &str = "compact-v5-sanma";

pub const SEAT_COUNT_3P: usize = 3;
pub const OPP_COUNT_3P: usize = 2;
pub const DEFAULT_WINDOW_SANMA: usize = 160;

pub const TILE_SANMA_DIM: usize = 96;
pub const GLOBAL_CTX_SANMA_DIM: usize = 40;
pub const GLOBAL_CTX_SANMA_V62_DIM: usize = 48;
pub const OPP_CTX_SANMA_DIM: usize = 40;
pub const OPP_CTX_SANMA_V62_DIM: usize = 48;
pub const EVENT_SANMA_DIM: usize = 84;
pub const PREFIX_SANMA_DIM: usize = 326;
pub const CAND_SANMA_DIM: usize = 29;

pub const HEADER_V5_SANMA_BYTES: usize = 208;
pub const STYLE_PRIOR_SANMA_BYTES: usize = 128;

pub const OPP_HIST_SANMA_ACTIVE_DIM: usize = 32;
pub const OPP_HIST_SANMA_ACTIVE_COLS: [usize; OPP_HIST_SANMA_ACTIVE_DIM] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];

/// Native V6 Sanma Policy discrete action space (`36` actions, no Chi, native Kita):
/// `0..27` ordinary discards (`Tile27`), `27 = 0p`, `28 = 0s`,
/// `29 = Riichi`, `30 = Pon`, `31 = Kan`, `32 = Kita`, `33 = Win`, `34 = Kyushu`, `35 = Pass`.
pub const ACTION_SPACE_SANMA_V6: usize = 36;
pub const ACT_SANMA_DISCARD_ORD_END: usize = 27;
pub const ACT_SANMA_DISCARD_RED_0P: usize = 27;
pub const ACT_SANMA_DISCARD_RED_0S: usize = 28;
pub const ACT_SANMA_RIICHI: usize = 29;
pub const ACT_SANMA_PON: usize = 30;
pub const ACT_SANMA_KAN: usize = 31;
pub const ACT_SANMA_KITA: usize = 32;
pub const ACT_SANMA_WIN: usize = 33;
pub const ACT_SANMA_KYUSHU: usize = 34;
pub const ACT_SANMA_PASS: usize = 35;
pub const ACT_SANMA_NON_DISCARD_COUNT: usize = ACTION_SPACE_SANMA_V6 - SANMA29_COUNT;

/// Bridge between native `Tile27` (`1p..9p, 1s..9s, 1m, 9m, ESWN, PFC`) and
/// `arena-lut` engine `COMPACT27` (`1m, 9m, 1p..9p, 1s..9s, ESWN, PFC`).
pub const SANMA27_TO_COMPACT27: [u8; SANMA27_COUNT] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, // 0..9:  1p..9p
    11, 12, 13, 14, 15, 16, 17, 18, 19, // 9..18: 1s..9s
    0, 1, // 18..20: 1m, 9m
    20, 21, 22, 23, // 20..24: E, S, W, N
    24, 25, 26, // 24..27: P, F, C
];

pub const COMPACT27_TO_SANMA27: [u8; SANMA27_COUNT] = [
    18, 19, // 0..2:  1m, 9m
    0, 1, 2, 3, 4, 5, 6, 7, 8, // 2..11: 1p..9p
    9, 10, 11, 12, 13, 14, 15, 16, 17, // 11..20: 1s..9s
    20, 21, 22, 23, // 20..24: E, S, W, N
    24, 25, 26, // 24..27: P, F, C
];

/// Bounded native Sanma tile type (`0..27`):
/// `0..9=1p..9p`, `9..18=1s..9s`, `18=1m`, `19=9m`, `20..24=E,S,W,N`, `24..27=P,F,C`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u8")]
pub struct Tile27(u8);

impl TryFrom<u8> for Tile27 {
    type Error = CacheError;

    fn try_from(raw: u8) -> Result<Self> {
        Self::new(raw)
    }
}

impl Tile27 {
    pub const NORTH: Self = Self(SANMA27_NORTH);

    pub fn new(raw: u8) -> Result<Self> {
        if usize::from(raw) >= SANMA27_COUNT {
            return Err(CacheError(format!("Tile27 out of range: {raw}")));
        }
        Ok(Self(raw))
    }

    pub fn from_tile34(t34: u8) -> Result<Self> {
        TILE34_TO_SANMA27
            .get(usize::from(t34))
            .copied()
            .flatten()
            .map(Self)
            .ok_or_else(|| CacheError(format!("tile34 {t34} invalid in Sanma")))
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn raw(self) -> u8 {
        self.0
    }

    #[inline]
    pub const fn to_tile34(self) -> u8 {
        SANMA27_TO_TILE34[self.0 as usize]
    }
}

/// Bounded native Sanma tile face (`0..29`): `0..27` ordinary, `27 = 0p`, `28 = 0s`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u8")]
pub struct TileFace29(u8);

impl TryFrom<u8> for TileFace29 {
    type Error = CacheError;

    fn try_from(raw: u8) -> Result<Self> {
        Self::new(raw)
    }
}

impl TileFace29 {
    pub const NORTH: Self = Self(SANMA27_NORTH);

    pub fn new(raw: u8) -> Result<Self> {
        if usize::from(raw) >= SANMA29_COUNT {
            return Err(CacheError(format!("TileFace29 out of range: {raw}")));
        }
        Ok(Self(raw))
    }

    pub fn from_tid(tid: u8) -> Result<Self> {
        tid_to_sanma29(tid)
            .map(Self)
            .ok_or_else(|| CacheError(format!("physical tid {tid} invalid in Sanma")))
    }

    pub fn from_face37(face37: u8) -> Result<Self> {
        FACE37_TO_SANMA29
            .get(usize::from(face37))
            .copied()
            .flatten()
            .map(Self)
            .ok_or_else(|| CacheError(format!("face37 {face37} invalid in Sanma")))
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn raw(self) -> u8 {
        self.0
    }

    #[inline]
    pub const fn tile_type(self) -> Tile27 {
        match self.0 {
            27 => Tile27(4),  // 5p
            28 => Tile27(13), // 5s
            other => Tile27(other),
        }
    }

    /// Returns `Some(0)` for `0p`, `Some(1)` for `0s`, else `None`.
    #[inline]
    pub const fn red_suit(self) -> Option<usize> {
        match self.0 {
            27 => Some(0),
            28 => Some(1),
            _ => None,
        }
    }

    #[inline]
    pub const fn to_face37(self) -> u8 {
        SANMA29_TO_FACE37[self.0 as usize]
    }
}

/// Bounded 3-player relative seat (`0 = viewer`, `1 = shimocha/right`, `2 = kamicha/left`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u8")]
pub struct RelativeSeat3(u8);

impl TryFrom<u8> for RelativeSeat3 {
    type Error = CacheError;

    fn try_from(raw: u8) -> Result<Self> {
        Self::new(raw)
    }
}

impl RelativeSeat3 {
    pub const SELF: Self = Self(0);
    pub const SHIMOCHA: Self = Self(1);
    pub const KAMICHA: Self = Self(2);

    pub fn new(raw: u8) -> Result<Self> {
        if usize::from(raw) >= SEAT_COUNT_3P {
            return Err(CacheError(format!("RelativeSeat3 out of range: {raw}")));
        }
        Ok(Self(raw))
    }

    #[inline]
    pub const fn from_seats(abs: usize, viewer: usize) -> Self {
        Self(((abs % SEAT_COUNT_3P + SEAT_COUNT_3P - viewer % SEAT_COUNT_3P) % SEAT_COUNT_3P) as u8)
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn raw(self) -> u8 {
        self.0
    }
}

/// Sanma candidate discard/riichi key (`29`-dim feature vector: `0..27` tile type, `27` is_red, `28` declares_riichi).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CandidateKeySanma {
    pub face: TileFace29,
    pub declares_riichi: bool,
}

impl CandidateKeySanma {
    pub fn features(self) -> [f32; CAND_SANMA_DIM] {
        let mut out = [0.0f32; CAND_SANMA_DIM];
        out[self.face.tile_type().index()] = 1.0;
        if self.face.red_suit().is_some() {
            out[27] = 1.0;
        }
        if self.declares_riichi {
            out[28] = 1.0;
        }
        out
    }

    #[inline]
    pub const fn compact_code(self) -> u8 {
        self.face.raw() | ((self.declares_riichi as u8) << 6)
    }
}

/// Sanma dora successor in native `Tile27` coordinates (`1m (18) <-> 9m (19)` directly).
#[inline]
pub const fn dora_next_sanma27(t: usize) -> usize {
    match t {
        0..=8 => (t + 1) % 9,               // 1p..9p
        9..=17 => 9 + ((t - 9 + 1) % 9),    // 1s..9s
        18 => 19,                           // 1m -> 9m
        19 => 18,                           // 9m -> 1m
        20..=23 => 20 + ((t - 20 + 1) % 4), // E->S->W->N->E
        24..=26 => 24 + ((t - 24 + 1) % 3), // P->F->C->P
        _ => t,
    }
}

/// Sanma suit bucket for meld/river concentration features (strictly S_2 equivariant):
/// `0 = Pinzu`, `1 = Souzu`, `2 = Manzu terminals (1m/9m)`, `3 = Honors`.
#[inline]
pub const fn suit_bucket_sanma27(t: usize) -> usize {
    if t < 9 {
        0
    } else if t < 18 {
        1
    } else if t < 20 {
        2
    } else {
        3
    }
}
