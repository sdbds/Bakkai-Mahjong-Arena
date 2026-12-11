//! Unified `GameStateVariant` dispatching cleanly over 4P (`GameState`) and 3P (`GameState3P`).

use std::collections::HashMap;

use arena_lut::action::{Action, Phase};
use arena_lut::bitpack::EventWord32;
use arena_lut::rule::GameRule;

use crate::event::EngineEvent;
use crate::state_3p::GameState3P;
use crate::state_3p::legal_actions::GameState3PLegalActions;
use crate::state_4p::GameState;
use crate::state_4p::legal_actions::GameStateLegalActions;

/// Tile availability for queries on a seat shared by the two table variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileSet {
    Yonma,
    Sanma,
}

#[derive(Debug, Clone)]
pub enum GameStateVariant {
    FourPlayer(Box<GameState>),
    ThreePlayer(Box<GameState3P>),
}

impl GameStateVariant {
    pub fn try_new(
        game_mode: u8,
        skip_event_logging: bool,
        seed: Option<u64>,
        round_wind: u8,
        rule: GameRule,
    ) -> Result<Self, String> {
        if game_mode > 5 {
            return Err(format!(
                "unsupported legacy game_mode {game_mode}; expected 0..=5 (two-player duels use arena_engine::duel)"
            ));
        }
        Ok(Self::new(
            game_mode,
            skip_event_logging,
            seed,
            round_wind,
            rule,
        ))
    }

    pub fn try_new_with_walls(
        game_mode: u8,
        skip_event_logging: bool,
        seed: Option<u64>,
        round_wind: u8,
        rule: GameRule,
        preset_walls: Vec<Vec<u8>>,
    ) -> Result<Self, String> {
        if game_mode > 5 {
            return Err(format!(
                "unsupported legacy game_mode {game_mode}; expected 0..=5 (two-player duels use arena_engine::duel)"
            ));
        }
        if game_mode >= 3 {
            if !preset_walls.is_empty() {
                return Err(
                    "custom preset_walls are currently supported for 4P modes only".to_owned(),
                );
            }
            Ok(GameStateVariant::ThreePlayer(Box::new(GameState3P::new(
                game_mode,
                skip_event_logging,
                seed,
                round_wind,
                rule,
            ))))
        } else {
            Ok(GameStateVariant::FourPlayer(Box::new(
                GameState::new_with_walls(
                    game_mode,
                    skip_event_logging,
                    seed,
                    round_wind,
                    rule,
                    preset_walls,
                )?,
            )))
        }
    }

    pub fn new(
        game_mode: u8,
        skip_event_logging: bool,
        seed: Option<u64>,
        round_wind: u8,
        rule: GameRule,
    ) -> Self {
        if game_mode >= 3 {
            GameStateVariant::ThreePlayer(Box::new(GameState3P::new(
                game_mode,
                skip_event_logging,
                seed,
                round_wind,
                rule,
            )))
        } else {
            GameStateVariant::FourPlayer(Box::new(GameState::new(
                game_mode,
                skip_event_logging,
                seed,
                round_wind,
                rule,
            )))
        }
    }

    #[inline]
    pub fn num_players(&self) -> u8 {
        match self {
            Self::FourPlayer(_) => 4,
            Self::ThreePlayer(_) => 3,
        }
    }

    #[inline]
    pub fn tile_set(&self) -> TileSet {
        match self {
            Self::FourPlayer(_) => TileSet::Yonma,
            Self::ThreePlayer(_) => TileSet::Sanma,
        }
    }

    #[inline]
    pub fn is_three_player(&self) -> bool {
        self.tile_set() == TileSet::Sanma
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        match self {
            Self::FourPlayer(s) => s.is_done,
            Self::ThreePlayer(s) => s.is_done,
        }
    }

    #[inline]
    pub fn phase(&self) -> Phase {
        match self {
            Self::FourPlayer(s) => s.phase,
            Self::ThreePlayer(s) => s.phase,
        }
    }

    #[inline]
    pub fn rule(&self) -> &GameRule {
        match self {
            Self::FourPlayer(s) => &s.rule,
            Self::ThreePlayer(s) => &s.rule,
        }
    }

    #[inline]
    pub fn last_error(&self) -> Option<&str> {
        match self {
            Self::FourPlayer(s) => s.last_error.as_deref(),
            Self::ThreePlayer(s) => s.last_error.as_deref(),
        }
    }

    pub fn step(&mut self, actions: &HashMap<u8, Action>) {
        match self {
            Self::FourPlayer(s) => s.step(actions),
            Self::ThreePlayer(s) => s.step(actions),
        }
    }

    pub fn legal_actions(&self, seat: u8) -> Vec<Action> {
        match self {
            Self::FourPlayer(s) => s._get_legal_actions_internal(seat),
            Self::ThreePlayer(s) => s._get_legal_actions_internal(seat),
        }
    }

    pub fn scores(&self) -> Vec<i32> {
        match self {
            Self::FourPlayer(s) => s.players.iter().map(|p| p.score).collect(),
            Self::ThreePlayer(s) => s.players.iter().map(|p| p.score).collect(),
        }
    }

    pub fn ranks_and_payoffs(&self) -> (Vec<usize>, Vec<i32>) {
        let scores = self.scores();
        self.rule().compute_ranks_and_payoffs(&scores)
    }

    pub fn events(&self) -> &[EngineEvent] {
        match self {
            Self::FourPlayer(s) => &s.events,
            Self::ThreePlayer(s) => &s.events,
        }
    }

    pub fn event_words(&self) -> &[EventWord32] {
        match self {
            Self::FourPlayer(s) => &s.event_words,
            Self::ThreePlayer(s) => &s.event_words,
        }
    }

    /// Lazily render omniscient MJAI JSON lines from the typed `EngineEvent` log.
    pub fn render_mjai_log(&self) -> Vec<String> {
        let rule = self.rule();
        self.events()
            .iter()
            .map(|ev| ev.render_mjai(None, rule))
            .collect()
    }
}
