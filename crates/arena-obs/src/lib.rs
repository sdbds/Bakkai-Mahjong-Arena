#![forbid(unsafe_code)]
//! Pure-Rust (zero-PyO3) 4P/3P observations, feature encoders, and zero-JSON `OnlineV5Tracker`.

pub mod helpers;
pub mod mjai_select;
pub mod obs_3p;
pub mod obs_4p;
pub mod sequence_features;
pub mod v5_tracker;

pub use obs_3p::{Observation3P, build_observation_3p, get_observation_for_replay_3p};
pub use obs_4p::{Observation, build_observation_4p, get_observation_for_replay_4p};
pub use v5_tracker::{OnlineV5Tracker, V5DecisionPayload, V5Features};
