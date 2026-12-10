//! Seat-masked views, structured prompts, and public event whitelist types for two-player duels.

use arena_lut::{MeldType, Tile136, TileKind, Wind};
use serde::{Deserialize, Serialize};

use super::{DuelAction, DuelSeat, RequestId};

/// Structured prompt telling a seat what kind of legal input is expected,
/// without enumerating combinatorially large action spaces (such as 34-choose-13).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequestPrompt {
    /// Finite canonically ordered discrete legal actions (Modes R, M discard/response, T phase A / attacker B).
    Discrete { actions: Vec<DuelAction> },
    /// Mode M private hand builder: choose exactly 13 distinct tiles from this canonically sorted 34-tile pool.
    BuildHand13 { pool: Vec<Tile136> },
    /// Mode T defender guess phase: pick 2 tile kinds (`0..=33`) without knowing attacker's hidden waits.
    GuessTwoKinds { valid_kinds: Vec<TileKind> },
}

/// Active decision request for a specific seat.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeatRequest {
    pub id: RequestId,
    pub prompt: RequestPrompt,
}

/// A single entry in a seat's public river history.
/// Called tiles stay in river history with `called = true`, while their physical entity moves to `Meld`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicRiverTile {
    pub tile: Tile136,
    pub tsumogiri: bool,
    pub riichi_declared: bool,
    pub called: bool,
}

/// A publicly visible meld on the table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicMeld {
    pub meld_type: MeldType,
    pub tiles: Vec<Tile136>,
    pub called_tile: Option<Tile136>,
    pub from_seat: Option<DuelSeat>,
}

/// Announcing a concealed kan reveals its kind, not whether the opponent can rob it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnkanDeclaration {
    pub seat: DuelSeat,
    pub kind: TileKind,
}

/// Publicly visible per-seat summary (never contains hidden hands, pools, or waits).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicSeatState {
    pub seat: DuelSeat,
    pub score: i32,
    pub seat_wind: Option<Wind>,
    pub hand_count: u8,
    pub riichi: bool,
    pub river: Vec<PublicRiverTile>,
    pub melds: Vec<PublicMeld>,
    /// Mode M: whether this seat has submitted its locked 13-tile hand (tiles remain hidden).
    pub hand_locked: bool,
    /// Mode M: count of remaining tiles in this seat's private spare discard pool.
    pub spare_pool_count: u8,
}

/// Mode-specific public state (strictly public facts only).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModePublicView {
    Probe {
        turn: u32,
        public_discards: Vec<Tile136>,
    },
    Riichi {
        round_wind: Wind,
        hand_number: u8,
        live_wall_remaining: u8,
        dead_wall_remaining: u8,
        sealed_wall_count: u8,
        dora_indicators: Vec<Tile136>,
        kan_count: u8,
        pending_ankan: Option<AnkanDeclaration>,
    },
    Minefield {
        hand_number: u8,
        dora_indicators: Vec<Tile136>,
        discards_total: u8,
        phase_building: bool,
    },
    Ten {
        round_wind: Wind,
        hand_number: u32,
        phase_a_turns: u8,
        live_wall_remaining: u8,
        dora_indicators: Vec<Tile136>,
        attacker: Option<DuelSeat>,
        defender_guesses_history: Vec<(TileKind, bool)>,
        attacker_draws_used_in_cycle: u8,
        active_elapsed_ms: u64,
        time_limit_ms: u64,
        in_settlement: bool,
    },
}

/// Spectator-safe public snapshot of the current duel table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicView {
    pub preset_id: String,
    pub hand_index: u32,
    pub dealer: DuelSeat,
    pub honba: u32,
    pub kyotaku: u32,
    pub seats: [PublicSeatState; 2],
    pub finished: bool,
    pub mode: ModePublicView,
}

/// Mode-specific private information visible ONLY to the owning seat.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModeSeatPrivateView {
    Probe {
        own_hand: Vec<Tile136>,
    },
    Riichi {
        /// Canonically sorted concealed hand tiles owned by this seat.
        own_hand: Vec<Tile136>,
        just_drawn: Option<Tile136>,
        /// Temporary (same-turn / 同巡) furiten flag; visible only to the owning seat.
        doujun_furiten: bool,
        /// Permanent riichi furiten flag; visible only to the owning seat.
        riichi_furiten: bool,
    },
    Minefield {
        /// Canonically sorted initial 34-tile pool (during build phase) or empty once locked.
        build_pool: Vec<Tile136>,
        /// Canonically sorted 13 locked tiles (visible only to this seat).
        locked_hand: Vec<Tile136>,
        /// Canonically sorted remaining spare discard pool tiles (visible only to this seat).
        spare_pool: Vec<Tile136>,
    },
    Ten {
        /// Canonically sorted concealed hand tiles owned by this seat.
        own_hand: Vec<Tile136>,
        just_drawn: Option<Tile136>,
    },
}

/// Seat-masked view passed to a local bot; contains public facts plus ONLY this seat's private state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeatView {
    pub seat: DuelSeat,
    pub public: PublicView,
    pub private: ModeSeatPrivateView,
}

/// Whitelist of strictly public events emitted to `PublicRecord` (never includes hidden tiles,
/// hidden hashes, `RequestId` tokens, seeds, or audit digests).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PublicEvent {
    HandStarted {
        hand_index: u32,
        dealer: DuelSeat,
        honba: u32,
        kyotaku: u32,
        dora_indicators: Vec<Tile136>,
    },
    Discard {
        seat: DuelSeat,
        tile: Tile136,
        tsumogiri: bool,
        riichi: bool,
    },
    AnkanDeclared(AnkanDeclaration),
    MeldDeclared {
        seat: DuelSeat,
        meld: PublicMeld,
    },
    DoraRevealed {
        indicator: Tile136,
    },
    SeatLockedHand {
        seat: DuelSeat,
        by_timeout: bool,
    },
    TenDeclared {
        attacker: DuelSeat,
        discard: Tile136,
        riichi: bool,
    },
    TenGuessRevealed {
        defender: DuelSeat,
        kind: TileKind,
        hit: bool,
    },
    HandSettled {
        hand_index: u32,
        score_deltas: [i32; 2],
        scores_after: [i32; 2],
        kyotaku_after: u32,
        summary: String,
    },
    MatchFinished {
        final_scores: [i32; 2],
        winner: Option<DuelSeat>,
        reason: String,
    },
}
