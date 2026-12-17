#![forbid(unsafe_code)]

//! Model-agnostic Mahjong dataset cache schema, public observation inventory,
//! causal opponent style tallies, standard MJAI/M-League replay label derivation, and
//! bit-exact `CompactV4` (`DTB4`) binary packet encoding.

pub mod dtb4;
pub mod dtb5_sanma;
pub mod features;
pub mod features_v6;
pub mod features_v6_sanma;
pub mod inventory;
pub mod labels;
pub mod mjai_export;
pub mod mleague;
pub mod native_observation;
pub mod native_reader;
pub mod observation;
pub mod sanma_bkr_export;
pub mod sanma_obs;
pub mod sanma_schema;
pub mod schema;
pub mod style_tally;
pub mod tracker_sanma;
