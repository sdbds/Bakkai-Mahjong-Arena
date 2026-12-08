//! Two-player Mahjong duel referees (`Riichi Duel R1`, `Minefield`, `Ten`).
//!
//! Parallel to the existing 4P/3P engines; does not add dummy seats or mutate legacy modes `0..=5`.

pub mod core;
pub mod inventory;
pub mod minefield;
pub mod riichi;
pub mod riichi_match;
pub mod ten;
pub mod view;

#[cfg(test)]
mod tests;

use arena_lut::{Tile136, TileKind};
use serde::{Deserialize, Serialize};

pub use self::core::DuelMatch;
pub use self::inventory::{
    MINEFIELD_DEFAULT_DORA_IND_IDX, MINEFIELD_DEFAULT_URA_IND_IDX, MINEFIELD_SEAT0_POOL_SLICE,
    MINEFIELD_SEAT1_POOL_SLICE, MINEFIELD_UNUSED_SLICE, RIICHI_DEAD_WALL_SLICE, RIICHI_HAND_SLICE,
    RIICHI_LIVE_WALL_SLICE, RIICHI_OMOTE_DORA_SLICE, RIICHI_RINSHAN_SLICE,
    RIICHI_SEALED_WALL_SLICE, RIICHI_URA_DORA_SLICE, TileInventory, TileZone, Wall136,
    validate_wall_136,
};
pub use self::view::{
    AnkanDeclaration, ModePublicView, ModeSeatPrivateView, PublicEvent, PublicMeld,
    PublicRiverTile, PublicSeatState, PublicView, RequestPrompt, SeatRequest, SeatView,
};

/// Two-seat player identity (fixed across hands; dealer rotates independently).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DuelSeat {
    Seat0 = 0,
    Seat1 = 1,
}

impl DuelSeat {
    pub const ALL: [DuelSeat; 2] = [DuelSeat::Seat0, DuelSeat::Seat1];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn other(self) -> Self {
        match self {
            DuelSeat::Seat0 => DuelSeat::Seat1,
            DuelSeat::Seat1 => DuelSeat::Seat0,
        }
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(DuelSeat::Seat0),
            1 => Some(DuelSeat::Seat1),
            _ => None,
        }
    }
}

/// Per-seat monotonically increasing decision request token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RequestId {
    pub seat: DuelSeat,
    pub seq: u64,
}

/// Public versioned duel preset IDs (gated by freeze status).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DuelPreset {
    BakkaiRiichiDuelR1,
    BakkaiMinefieldCasualDuoV1,
    BakkaiTenEastWest202503V1,
}

impl DuelPreset {
    pub const ALL: [DuelPreset; 3] = [
        DuelPreset::BakkaiRiichiDuelR1,
        DuelPreset::BakkaiMinefieldCasualDuoV1,
        DuelPreset::BakkaiTenEastWest202503V1,
    ];

    pub const fn id(self) -> &'static str {
        match self {
            DuelPreset::BakkaiRiichiDuelR1 => "bakkai.riichi-duel.r1",
            DuelPreset::BakkaiMinefieldCasualDuoV1 => "bakkai.minefield.casual-duo.v1",
            DuelPreset::BakkaiTenEastWest202503V1 => "bakkai.ten.east-west-2025-03.v1",
        }
    }

    pub fn from_id(id: &str) -> Result<Self, DuelError> {
        match id {
            "bakkai.riichi-duel.r1" => Ok(DuelPreset::BakkaiRiichiDuelR1),
            "bakkai.minefield.casual-duo.v1" => Ok(DuelPreset::BakkaiMinefieldCasualDuoV1),
            "bakkai.ten.east-west-2025-03.v1" => Ok(DuelPreset::BakkaiTenEastWest202503V1),
            other => Err(DuelError::UnknownPreset(other.to_string())),
        }
    }

    /// Whether this preset has satisfied its freeze gate (G-R / G-M / G-T) for public play.
    pub const fn is_frozen(self) -> bool {
        match self {
            DuelPreset::BakkaiRiichiDuelR1 => true,
            DuelPreset::BakkaiMinefieldCasualDuoV1 => false,
            DuelPreset::BakkaiTenEastWest202503V1 => false,
        }
    }

    pub fn default_ruleset(self) -> DuelRuleset {
        match self {
            DuelPreset::BakkaiRiichiDuelR1 => DuelRuleset::Riichi(RiichiDuelRules::r1_default()),
            DuelPreset::BakkaiMinefieldCasualDuoV1 => {
                DuelRuleset::Minefield(MinefieldDuelRules::casual_duo_v1_draft())
            }
            DuelPreset::BakkaiTenEastWest202503V1 => {
                DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft())
            }
        }
    }
}

/// Match length for Bakkai ordinary two-player Riichi (`R1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RiichiDuelFormat {
    /// East 1 and East 2 only.
    EastOnly,
    /// East 1, East 2, South 1, and South 2.
    Hanchan,
    /// Perpetual East round (East 1 <-> East 2) until either seat busts (`score < 0`).
    EndlessEast,
}

/// Pure rule & match-format parameters for Bakkai ordinary two-player Riichi (`R1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiichiDuelRules {
    pub preset_id: String,
    pub format: RiichiDuelFormat,
    pub starting_score: i32,
    pub live_wall_budget: u8,
    pub dead_wall_size: u8,
    pub sealed_wall_size: u8,
    pub aka_man: u8,
    pub aka_pin: u8,
    pub aka_sou: u8,
    pub kuitan_allowed: bool,
    pub kiriage_four_han_30_fu: bool,
    pub kiriage_three_han_60_fu: bool,
    pub kazoe_yakuman: bool,
    pub allows_ron_on_ankan_for_kokushi_musou: bool,
    pub daiminkan_clears_doujun_furiten: bool,
    pub tsumo_uses_four_player_total: bool,
    pub honba_bonus: i32,
    pub noten_bappu: i32,
    pub riichi_deposit: i32,
    pub kyuushu_kyuuhai_enabled: bool,
    pub tobi_below_zero: bool,
    pub all_last_strict_first_ends: bool,
    pub split_tie_kyotaku: bool,
    pub kan_dora_enabled: bool,
    pub ura_dora_enabled: bool,
    pub kuikae_forbidden: bool,
}

impl RiichiDuelRules {
    pub fn r1_default() -> Self {
        Self::r1_with_format(RiichiDuelFormat::EastOnly)
    }

    pub fn r1_with_format(format: RiichiDuelFormat) -> Self {
        Self {
            preset_id: DuelPreset::BakkaiRiichiDuelR1.id().to_string(),
            format,
            starting_score: 25_000,
            live_wall_budget: 40,
            dead_wall_size: 14,
            sealed_wall_size: 56,
            aka_man: 1,
            aka_pin: 1,
            aka_sou: 1,
            kuitan_allowed: true,
            kiriage_four_han_30_fu: false,
            kiriage_three_han_60_fu: false,
            kazoe_yakuman: true,
            allows_ron_on_ankan_for_kokushi_musou: true,
            daiminkan_clears_doujun_furiten: false,
            tsumo_uses_four_player_total: true,
            honba_bonus: 300,
            noten_bappu: 1_000,
            riichi_deposit: 1_000,
            kyuushu_kyuuhai_enabled: true,
            tobi_below_zero: true,
            all_last_strict_first_ends: true,
            split_tie_kyotaku: true,
            kan_dora_enabled: true,
            ura_dora_enabled: true,
            kuikae_forbidden: true,
        }
    }
}

/// Pure rule parameters for two-player Minefield casual duo (`M`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinefieldDuelRules {
    pub preset_id: String,
    pub starting_score: i32,
    pub max_hands: u8,
    pub pool_size: u8,
    pub locked_hand_size: u8,
    pub max_discards_per_seat: u8,
    pub mangan_min_threshold: bool,
    pub kiriage_four_han_30_fu: bool,
    pub kiriage_three_han_60_fu: bool,
    pub sanshoku_tsuukan_han: u8,
    pub auto_riichi_on_turn_one: bool,
    pub auto_riichi_deposit: i32,
    pub east4_no_renchan: bool,
    pub allow_skip_ron: bool,
    pub low_wait_triggers_furiten: bool,
    pub ura_dora_counts_for_threshold: bool,
    pub allow_noten_lock: bool,
    pub aka_man: u8,
    pub aka_pin: u8,
    pub aka_sou: u8,
    pub dora_indicator_wall_index: u8,
    pub ura_indicator_wall_index: u8,
}

impl MinefieldDuelRules {
    pub fn casual_duo_v1_draft() -> Self {
        Self {
            preset_id: DuelPreset::BakkaiMinefieldCasualDuoV1.id().to_string(),
            starting_score: 50_000,
            max_hands: 4,
            pool_size: 34,
            locked_hand_size: 13,
            max_discards_per_seat: 17,
            mangan_min_threshold: true,
            kiriage_four_han_30_fu: true,
            kiriage_three_han_60_fu: false,
            sanshoku_tsuukan_han: 2,
            auto_riichi_on_turn_one: true,
            auto_riichi_deposit: 0,
            east4_no_renchan: true,
            allow_skip_ron: false,
            low_wait_triggers_furiten: true,
            ura_dora_counts_for_threshold: false,
            allow_noten_lock: true,
            aka_man: 1,
            aka_pin: 1,
            aka_sou: 1,
            dora_indicator_wall_index: MINEFIELD_DEFAULT_DORA_IND_IDX as u8,
            ura_indicator_wall_index: MINEFIELD_DEFAULT_URA_IND_IDX as u8,
        }
    }
}

/// Pure rule parameters for two-player Ten 2025-03 East-West battle (`T`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TenDuelRules {
    pub preset_id: String,
    pub starting_score: i32,
    pub target_score: i32,
    pub time_limit_ms: u64,
    pub phase_a_max_turns: u8,
    pub defender_guesses_per_round: u8,
    pub attacker_draws_per_round: u8,
    pub defender_hit_base_ko: i32,
    pub defender_hit_base_oya: i32,
    pub honba_bonus: i32,
    pub riichi_deposit: i32,
    pub round_wind_fixed_east: bool,
    pub tsumo_uses_four_player_total: bool,
    pub allow_duplicate_guess: bool,
    pub allow_repeat_prior_wrong_guess: bool,
    pub hide_second_guess_on_first_hit: bool,
    pub phase_b_ankan_drawn_only: bool,
    pub phase_b_fifth_draw_ankan_extra_draw: bool,
    pub live_wall_size: u8,
    pub dead_wall_size: u8,
    pub aka_man: u8,
    pub aka_pin: u8,
    pub aka_sou: u8,
}

impl TenDuelRules {
    pub fn east_west_2025_03_v1_draft() -> Self {
        Self {
            preset_id: DuelPreset::BakkaiTenEastWest202503V1.id().to_string(),
            starting_score: 10_000,
            target_score: 100_000,
            time_limit_ms: 480_000,
            phase_a_max_turns: 18,
            defender_guesses_per_round: 2,
            attacker_draws_per_round: 5,
            defender_hit_base_ko: 1_000,
            defender_hit_base_oya: 1_500,
            honba_bonus: 300,
            riichi_deposit: 1_000,
            round_wind_fixed_east: true,
            tsumo_uses_four_player_total: false,
            allow_duplicate_guess: false,
            allow_repeat_prior_wrong_guess: true,
            hide_second_guess_on_first_hit: true,
            phase_b_ankan_drawn_only: false,
            phase_b_fifth_draw_ankan_extra_draw: false,
            live_wall_size: 96,
            dead_wall_size: 14,
            aka_man: 1,
            aka_pin: 1,
            aka_sou: 1,
        }
    }
}

/// Complete rule configuration hashed by `arena-rules::duel_identity` without needing a live match.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DuelRuleset {
    Riichi(RiichiDuelRules),
    Minefield(MinefieldDuelRules),
    Ten(TenDuelRules),
}

impl DuelRuleset {
    pub fn preset_id(&self) -> &str {
        match self {
            DuelRuleset::Riichi(r) => &r.preset_id,
            DuelRuleset::Minefield(m) => &m.preset_id,
            DuelRuleset::Ten(t) => &t.preset_id,
        }
    }
}

/// Source of complete 136-tile per-hand entity walls owned by the local referee.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WallFeed {
    /// Explicit sequence of fixed 136-tile permutations (one per hand, including renchan).
    Fixed(Vec<[Tile136; 136]>),
    /// Deterministic PRNG wall generator seeded by `u64` (audit trail stores materialized walls).
    Seeded(u64),
}

/// Typed player actions across all three two-player duel modes.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DuelAction {
    Discard {
        tile: Tile136,
        riichi: bool,
    },
    Pass,
    Ron,
    Tsumo,
    Chi {
        consumed: [Tile136; 2],
    },
    Pon {
        consumed: [Tile136; 2],
    },
    Daiminkan {
        consumed: [Tile136; 3],
    },
    Ankan {
        kind: TileKind,
    },
    Kakan {
        tile: Tile136,
    },
    KyuushuKyuuhai,
    /// Mode M private 13-tile lock; length validation happens before converting to `[Tile136; 13]`.
    LockHand13 {
        tiles: Vec<Tile136>,
    },
    /// Mode T atomic declare-tenpai + discard.
    Declare {
        discard: Tile136,
        riichi: bool,
    },
    /// Mode T atomic two-kind guess.
    Guess {
        kinds: [TileKind; 2],
    },
}

/// Uniform non-leaking error type for duel referee operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DuelError {
    #[error("unknown duel preset: {0}")]
    UnknownPreset(String),
    #[error("duel preset rules are not frozen for public play: {0}")]
    RulesNotFrozen(&'static str),
    #[error("duel preset is not implemented yet: {0}")]
    UnimplementedPreset(&'static str),
    #[error("invalid duel ruleset parameters")]
    InvalidRuleset,
    #[error("wall feed must contain at least one 136-tile wall")]
    EmptyWallFeed,
    #[error("invalid 136-tile wall permutation")]
    InvalidWall,
    #[error("wall feed exhausted before match terminated")]
    WallFeedExhausted,
    #[error("match has already finished")]
    MatchFinished,
    #[error("match has not finished yet")]
    MatchNotFinished,
    #[error("no pending request for seat or stale request id")]
    StaleRequest,
    #[error("illegal action for current seat state")]
    IllegalAction,
    #[error("timeout is not applicable to current request")]
    TimeoutNotApplicable,
    #[error("invalid clock operation")]
    InvalidClockOperation,
}

/// Unified causal referee audit event stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuditEvent {
    Submit {
        seat: DuelSeat,
        request_id: RequestId,
        action: DuelAction,
    },
    Timeout {
        seat: DuelSeat,
        request_id: RequestId,
    },
    AdvanceActiveMs {
        delta_ms: u64,
    },
    AdvanceSettlement,
}

/// Reason a two-player match terminated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MatchEndReason {
    CompletedSchedule,
    AllLastDealerLead,
    PlayerBusted { seat: DuelSeat },
    TargetScoreReached { seat: DuelSeat },
    TimeLimitReached,
    ProbeCompleted,
}

/// Final match settlement returned by the referee.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuelResult {
    pub preset_id: String,
    pub final_scores: [i32; 2],
    pub winner: Option<DuelSeat>,
    pub hands_played: u32,
    pub end_reason: MatchEndReason,
}

/// Unsealed referee audit trail produced by `DuelMatch::try_finish` / `finish`.
/// `arena-replay::duel::seal` computes and embeds `arena-rules::duel_identity::duel_rule_hash`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditTrail {
    pub preset_id: String,
    pub ruleset: DuelRuleset,
    pub initial_dealer: DuelSeat,
    pub walls: Vec<Wall136>,
    pub events: Vec<AuditEvent>,
    pub public_events: Vec<PublicEvent>,
    pub result: DuelResult,
}
