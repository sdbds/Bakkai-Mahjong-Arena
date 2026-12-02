//! 3-player Sanma game mode configuration.

pub use arena_lut::types::{is_sanma_excluded_tile, sanma_next_dora_tile, standard_next_dora_tile};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GameSubMode3P {
    Single = 0,
    East = 1,
    Half = 2,
}

impl GameSubMode3P {
    pub fn from_game_mode(mode: u8) -> Self {
        match mode {
            3 => GameSubMode3P::Single,
            4 => GameSubMode3P::East,
            5 => GameSubMode3P::Half,
            _ => GameSubMode3P::East,
        }
    }

    #[inline]
    pub const fn game_mode_id(&self) -> u8 {
        3 + *self as u8
    }
}

#[inline]
pub const fn num_players() -> u8 {
    3
}

#[inline]
pub const fn starting_score() -> i32 {
    35_000
}

pub fn tile_set() -> Vec<u8> {
    (0..136u8).filter(|&t| !is_sanma_excluded_tile(t)).collect()
}

#[inline]
pub const fn tenpai_pool() -> i32 {
    2_000
}

#[inline]
pub const fn get_next_dora_tile(tile: u8) -> u8 {
    sanma_next_dora_tile(tile)
}
