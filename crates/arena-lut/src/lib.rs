#![forbid(unsafe_code)]
//! `arena-lut`: Zero-PyO3, zero-JSON foundation crate for Bakkai Mahjong Arena.
//!
//! Houses all domain primitives (`types`, `rule`, `action`, `score`, `yaku`, `parser`, `errors`),
//! bit-packed structures (`bitpack`), O(1) MahJax Base-5 LUTs (`lut`), zero-backtracking
//! 4P & 3P hand evaluators (`evaluator`), and Rayon-parallel tactical lookahead solvers (`tactical`).

pub mod action;
pub mod agari;
pub mod bitpack;
pub mod duel_value;
pub mod errors;
pub mod evaluator;
pub mod lut;
pub mod parser;
pub mod rule;
pub mod score;
pub mod tactical;
pub mod types;
pub mod yaku;
pub mod yaku_checker;

pub use action::{
    ACTION_SPACE_3P, ACTION_SPACE_3P_AKA, ACTION_SPACE_4P, Action, Action3P, ActionEncoder,
    ActionType, Phase,
};
pub use errors::{ArenaError, ArenaResult, RiichiError, RiichiResult};
pub use evaluator::{HandEvaluator, HandEvaluator3P};
pub use lut::{
    MahjaxLuts, POW9, POW34, SuitPattern, calc_shanten_from_counts, calc_shanten_from_counts_3p,
    calculate_shanten, calculate_shanten_3p, check_riichi_candidates, encode_suit9, encode34, luts,
};
pub use rule::GameRule;
pub use score::{Score, calculate_score, calculate_score_with_options};
pub use types::{Conditions, Hand, Meld, MeldType, Tile136, TileKind, WinResult, Wind};
pub use yaku::{Yaku, YakuContext, YakuResult, get_all_yaku, get_yaku_by_id};
