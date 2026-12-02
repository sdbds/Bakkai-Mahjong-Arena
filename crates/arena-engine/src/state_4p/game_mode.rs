//! 4-player game mode configuration.

use arena_lut::rule::GameRule;
pub use arena_lut::types::{is_sanma_excluded_tile, standard_next_dora_tile};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GameSubMode {
    Single = 0,
    East = 1,
    Half = 2,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GameModeConfig {
    pub sub_mode: GameSubMode,
    pub rule: GameRule,
}

impl GameModeConfig {
    pub fn from_game_mode(mode: u8, rule: GameRule) -> Self {
        let sub_mode = match mode {
            0 => GameSubMode::Single,
            1 => GameSubMode::East,
            2 => GameSubMode::Half,
            _ => GameSubMode::East,
        };
        GameModeConfig { sub_mode, rule }
    }

    #[inline]
    pub const fn num_players(&self) -> u8 {
        4
    }

    #[inline]
    pub const fn starting_score(&self) -> i32 {
        self.rule.effective_starting_score(4)
    }

    #[inline]
    pub const fn tenpai_pool(&self) -> i32 {
        self.rule.effective_tenpai_pool(4)
    }

    #[inline]
    pub const fn get_next_dora_tile(&self, tile: u8) -> u8 {
        standard_next_dora_tile(tile)
    }

    #[inline]
    pub const fn rule(&self) -> &GameRule {
        &self.rule
    }

    #[inline]
    pub const fn game_mode_id(&self) -> u8 {
        self.sub_mode as u8
    }

    #[inline]
    pub const fn sub_mode(&self) -> &GameSubMode {
        &self.sub_mode
    }
}
