//! Native 3-player Sanma public observation and 108-tile physical inventory validation (with Kita pool).

use crate::observation::{DecisionPhase, DiscardOrigin, RiichiState};
use crate::sanma_schema::{
    CandidateKeySanma, RelativeSeat3, SANMA27_COUNT, SANMA27_NORTH, SEAT_COUNT_3P, Tile27,
    TileFace29,
};
use crate::schema::{CacheError, Result, require};
use crate::style_tally::StyleTallySanma;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeldKindSanma {
    Pon = 0,
    OpenKan = 1,
    AddedKan = 2,
    ClosedKan = 3,
}

impl MeldKindSanma {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn is_open(self) -> bool {
        !matches!(self, Self::ClosedKan)
    }

    #[inline]
    pub const fn expected_len(self) -> usize {
        match self {
            Self::Pon => 3,
            Self::OpenKan | Self::AddedKan | Self::ClosedKan => 4,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicMeldSanma {
    pub kind: MeldKindSanma,
    pub tiles: Vec<TileFace29>,
    pub source: Option<RelativeSeat3>,
    pub called_index: Option<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicDiscardSanma {
    pub face: TileFace29,
    pub origin: DiscardOrigin,
    pub declares_riichi: bool,
    pub claimed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicSeatSanma {
    pub wind: u8, // 0=East, 1=South, 2=West
    pub score: i32,
    pub riichi: RiichiState,
    pub concealed_slots: u8,
    pub kita_count: u8, // 0..=4 committed extracted North tiles
    pub discards: Vec<PublicDiscardSanma>,
    pub melds: Vec<PublicMeldSanma>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PublicEventSanma {
    Draw {
        actor: RelativeSeat3,
    },
    Discard {
        actor: RelativeSeat3,
        face: TileFace29,
        origin: DiscardOrigin,
        declares_riichi: bool,
    },
    Meld {
        actor: RelativeSeat3,
        meld: PublicMeldSanma,
    },
    KanDeclared {
        actor: RelativeSeat3,
        meld: PublicMeldSanma,
    },
    Kita {
        actor: RelativeSeat3,
    },
    KitaDeclared {
        actor: RelativeSeat3,
    },
    RiichiDeclared {
        actor: RelativeSeat3,
    },
    RiichiEstablished {
        actor: RelativeSeat3,
    },
    Dora {
        face: TileFace29,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicObservationSanma {
    pub seats: [PublicSeatSanma; SEAT_COUNT_3P],
    pub own_hand: Vec<TileFace29>,
    pub current_draw: Option<TileFace29>,
    pub round_wind: u8, // 0=E, 1=S, 2=W
    pub kyoku: u8,      // 1..=3
    pub dealer: RelativeSeat3,
    pub actor: RelativeSeat3,
    pub phase: DecisionPhase,
    pub honba: u8,
    pub riichi_sticks: u8,
    pub live_wall_remaining: u8,    // 0..=55
    pub unseen_dead_wall_slots: u8, // 14 - dora_indicators.len()
    pub dora_indicators: Vec<TileFace29>,
    pub history_complete: bool,
    pub events: Vec<PublicEventSanma>,
    pub candidates: Vec<CandidateKeySanma>,
    pub rule_tsumo_zon: bool,
    pub rule_honba_200: bool,
    pub rule_kita_ron_allowed: bool,
    pub domain_is_alt: bool,
    pub opp_tallies: Option<[StyleTallySanma; 2]>,
    pub opp_prior_tallies: Option<[StyleTallySanma; 2]>,
    pub completed_hands: Option<u8>,
}

/// Verified 108-tile Sanma inventory accounting for `own_hand`, unclaimed discards,
/// committed melds, pending kan faces, dora indicators, and all extracted/pending Kita Norths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InventorySanma {
    pub unknown: [u8; SANMA27_COUNT],
    pub unknown_red: [bool; 2], // [0p, 0s]
    pub pending_kita_count: u8,
    pub pending_kan_present: bool,
}

impl InventorySanma {
    pub fn from_public(obs: &PublicObservationSanma) -> Result<Self> {
        Self::from_public_with_trailing(obs, None)
    }

    /// Validate public Sanma inventory and 108-tile conservation.
    ///
    /// When `trailing_events` is `Some(slice)` (streaming RL mode where transient declarations are
    /// passed separately from `obs.events`), pending `KanDeclared`/`KitaDeclared` status is derived
    /// exclusively from `trailing_events` instead of `obs.events`.
    pub fn from_public_with_trailing(
        obs: &PublicObservationSanma,
        trailing_events: Option<&[PublicEventSanma]>,
    ) -> Result<Self> {
        require(obs.round_wind <= 2, "Sanma round_wind must be in 0..=2")?;
        require((1..=3).contains(&obs.kyoku), "Sanma kyoku must be in 1..=3")?;
        require(
            obs.live_wall_remaining <= 55,
            "Sanma live_wall_remaining must be <= 55",
        )?;
        require(
            (1..=5).contains(&obs.dora_indicators.len()),
            "Sanma dora_indicators must be in 1..=5",
        )?;
        require(
            usize::from(obs.unseen_dead_wall_slots) + obs.dora_indicators.len() == 14,
            "Sanma unseen_dead_wall_slots + dora_indicators must equal 14",
        )?;

        let mut wind_seen = [false; 3];
        for seat in &obs.seats {
            require(seat.wind <= 2, "Sanma seat wind must be in 0..=2")?;
            require(
                !wind_seen[usize::from(seat.wind)],
                "duplicate Sanma seat wind",
            )?;
            wind_seen[usize::from(seat.wind)] = true;
            require(seat.melds.len() <= 4, "seat meld count > 4")?;
            require(seat.kita_count <= 4, "seat kita_count > 4")?;
        }

        let mut vis = [0u8; SANMA27_COUNT];
        let mut red_vis = [0u8; 2];
        let mut mark = |face: TileFace29| -> Result<()> {
            let t = face.tile_type().index();
            vis[t] = vis[t].saturating_add(1);
            if vis[t] > 4 {
                return Err(CacheError(format!(
                    "Sanma inventory exceeds 4 copies of Tile27({t})"
                )));
            }
            if let Some(su) = face.red_suit() {
                red_vis[su] = red_vis[su].saturating_add(1);
                if red_vis[su] > 1 {
                    return Err(CacheError(format!(
                        "Sanma inventory exceeds 1 red five in suit {su}"
                    )));
                }
            }
            if t == 4 || t == 13 {
                let su = if t == 4 { 0 } else { 1 };
                if vis[t].saturating_sub(red_vis[su]) > 3 {
                    return Err(CacheError(format!(
                        "Sanma inventory exceeds 3 non-red copies of Tile27({t})"
                    )));
                }
            }
            Ok(())
        };

        for &f in &obs.own_hand {
            mark(f)?;
        }
        for seat in &obs.seats {
            for d in &seat.discards {
                if !d.claimed {
                    mark(d.face)?;
                }
            }
            for m in &seat.melds {
                require(
                    m.tiles.len() == m.kind.expected_len(),
                    "Sanma meld length mismatch",
                )?;
                for &f in &m.tiles {
                    mark(f)?;
                }
            }
            for _ in 0..seat.kita_count {
                mark(TileFace29::NORTH)?;
            }
        }
        for &f in &obs.dora_indicators {
            mark(f)?;
        }

        // Handle pending CallResponse declarations (skip trailing Dora / Riichi metadata events).
        let pending_src = trailing_events.unwrap_or(&obs.events);
        let mut pending_kita_count = 0u8;
        let mut pending_kan_present = false;
        if obs.phase == DecisionPhase::CallResponse
            && let Some(last) = last_turn_event_index(pending_src).and_then(|i| pending_src.get(i))
        {
            match last {
                PublicEventSanma::KitaDeclared { .. } => {
                    pending_kita_count = 1;
                    mark(TileFace29::NORTH)?;
                }
                PublicEventSanma::KanDeclared { meld, .. } => {
                    pending_kan_present = true;
                    match meld.kind {
                        MeldKindSanma::AddedKan => {
                            if let Some(&added) = meld.tiles.last() {
                                mark(added)?;
                            }
                        }
                        MeldKindSanma::ClosedKan => {
                            for &f in &meld.tiles {
                                mark(f)?;
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }

        let mut unknown = [0u8; SANMA27_COUNT];
        let mut unknown_total = 0usize;
        for t in 0..SANMA27_COUNT {
            unknown[t] = 4 - vis[t];
            unknown_total += usize::from(unknown[t]);
        }

        let opp_slots: usize = obs.seats[1..]
            .iter()
            .map(|s| usize::from(s.concealed_slots))
            .sum();
        let expected_hidden = opp_slots
            + usize::from(obs.live_wall_remaining)
            + usize::from(obs.unseen_dead_wall_slots);
        if unknown_total != expected_hidden {
            return Err(CacheError(format!(
                "Sanma 108-tile conservation mismatch: unknown_total={unknown_total} != opp_slots({opp_slots}) + live_wall({}) + unseen_dead({}) = {expected_hidden}",
                obs.live_wall_remaining, obs.unseen_dead_wall_slots
            )));
        }
        require(
            obs.own_hand.len() == usize::from(obs.seats[0].concealed_slots),
            "own_hand length != seats[0].concealed_slots",
        )?;

        Ok(Self {
            unknown,
            unknown_red: [red_vis[0] == 0, red_vis[1] == 0],
            pending_kita_count,
            pending_kan_present,
        })
    }

    #[inline]
    pub const fn unseen_north(&self) -> u8 {
        self.unknown[SANMA27_NORTH as usize]
    }
}

impl PublicObservationSanma {
    pub fn validate(&self) -> Result<InventorySanma> {
        InventorySanma::from_public(self)
    }

    pub fn validate_with_trailing(
        &self,
        trailing_events: &[PublicEventSanma],
    ) -> Result<InventorySanma> {
        InventorySanma::from_public_with_trailing(self, Some(trailing_events))
    }

    pub fn tile_type_from_u8(raw: u8) -> Result<Tile27> {
        Tile27::new(raw)
    }
}

/// Index of the most recent turn-advancing Sanma public event, skipping trailing `Dora`,
/// `RiichiDeclared`, and `RiichiEstablished` metadata events.
pub(crate) fn last_turn_event_index(events: &[PublicEventSanma]) -> Option<usize> {
    events.iter().rposition(|ev| {
        !matches!(
            ev,
            PublicEventSanma::Dora { .. }
                | PublicEventSanma::RiichiDeclared { .. }
                | PublicEventSanma::RiichiEstablished { .. }
        )
    })
}
