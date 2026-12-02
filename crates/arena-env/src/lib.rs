//! Model-agnostic parallel Mahjong environments (`ArenaVecEnv`) and counterfactual
//! server simulation pools (`ArenaRolloutPool`).
//!
//! Exposes clean, canonical game-state tensors (hands, melds, rivers, dora indicators,
//! scores, MahJax O(1) shanten/waits, `ActionEncoder` legal masks, incremental
//! `EventWord32`s, and zero-JSON `OnlineV5Tracker` feature batches) across 4P and 3P
//! rulesets with Rayon-parallel stepping and observation extraction.

#![forbid(unsafe_code)]

pub mod rollout_pool;
pub mod vec_env;

pub use rollout_pool::{ArenaRolloutPool, BranchOutcome, RolloutSpec};
pub use vec_env::{
    ArenaBatch, ArenaEnvConfig, ArenaVecEnv, FinishedMatch, MatchKyokuStats, PendingSeat,
    V5Batch, V5RowPayload,
};
