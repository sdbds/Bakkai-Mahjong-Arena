#![forbid(unsafe_code)]
//! `arena-engine`: Zero-JSON, zero-PyO3, MahJax-LUT-driven 4P & 3P Riichi Mahjong game engine.

pub mod duel;
pub mod event;
pub mod replay_types;
pub mod state_3p;
pub mod state_4p;
pub mod variant;

pub use arena_lut as lut;
pub use event::EngineEvent;
pub use replay_types::{HuleData, LogAction, MjaiEvent};
pub use state_3p::GameState3P;
pub use state_4p::GameState;
pub use variant::{GameStateVariant, TileSet};
