use crate::{inventory::Inventory, schema::*};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiscardOrigin {
    Hand,
    Draw,
    Unknown,
}
impl DiscardOrigin {
    pub fn index(self) -> usize {
        match self {
            Self::Hand => 0,
            Self::Draw => 1,
            Self::Unknown => 2,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeldKind {
    Chi,
    Pon,
    OpenKan,
    AddedKan,
    ClosedKan,
}
impl MeldKind {
    pub fn index(self) -> usize {
        match self {
            Self::Chi => 0,
            Self::Pon => 1,
            Self::OpenKan => 2,
            Self::AddedKan => 3,
            Self::ClosedKan => 4,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RiichiState {
    None,
    Pending,
    Established,
}
impl RiichiState {
    pub fn index(self) -> usize {
        match self {
            Self::None => 0,
            Self::Pending => 1,
            Self::Established => 2,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecisionPhase {
    AfterDraw,
    AfterCall,
    /// Public call-response boundary right after another seat's discard (13 viewer slots).
    CallResponse,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicDiscard {
    pub face: TileFace,
    pub origin: DiscardOrigin,
    /// A claimed discard remains in history, but is counted only in its meld in inventory.
    pub claimed: bool,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicMeld {
    pub kind: MeldKind,
    pub tiles: Vec<TileFace>,
    pub source: Option<RelativeSeat>,
    /// Index into `tiles` of the tile called from `source` (`None` for ClosedKan or legacy v1 records).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub called_index: Option<u8>,
}
impl PublicMeld {
    pub fn validate(&self, actor: RelativeSeat) -> Result<()> {
        let kan = matches!(
            self.kind,
            MeldKind::OpenKan | MeldKind::AddedKan | MeldKind::ClosedKan
        );
        require(
            self.tiles.len() == if kan { 4 } else { 3 },
            "incomplete public meld composition",
        )?;
        require(
            if self.kind == MeldKind::ClosedKan {
                self.source.is_none() && self.called_index.is_none()
            } else {
                self.source.is_some_and(|s| s != actor)
                    && self
                        .called_index
                        .is_none_or(|idx| usize::from(idx) < self.tiles.len())
            },
            "missing/invalid meld source or called_index",
        )?;
        require(
            self.kind != MeldKind::Chi
                || self
                    .source
                    .is_some_and(|s| s.index() == (actor.index() + 3) % 4),
            "chi source must be the previous player",
        )?;
        let mut types: Vec<_> = self.tiles.iter().map(|f| f.tile_type().index()).collect();
        types.sort_unstable();
        require(
            if self.kind == MeldKind::Chi {
                types[0] < 27
                    && types[0] / 9 == types[2] / 9
                    && types[1] == types[0] + 1
                    && types[2] == types[0] + 2
            } else {
                types.iter().all(|t| *t == types[0])
            },
            "invalid meld composition",
        )
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicSeat {
    pub discards: Vec<PublicDiscard>,
    pub melds: Vec<PublicMeld>,
    pub riichi: RiichiState,
    pub concealed_slots: u8,
    pub wind: RelativeSeat,
    pub score: i32,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum PublicEvent {
    Draw {
        actor: RelativeSeat,
    },
    Discard {
        actor: RelativeSeat,
        face: TileFace,
        origin: DiscardOrigin,
        declares_riichi: bool,
    },
    KanDeclared {
        actor: RelativeSeat,
        meld: PublicMeld,
    },
    Meld {
        actor: RelativeSeat,
        meld: PublicMeld,
    },
    RiichiDeclared {
        actor: RelativeSeat,
    },
    RiichiEstablished {
        actor: RelativeSeat,
    },
    Dora {
        face: TileFace,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicObservation {
    pub rule_binding: RuleBinding,
    pub seats: [PublicSeat; 4],
    pub own_hand: Vec<TileFace>,
    pub current_draw: Option<TileFace>,
    pub round_wind: RelativeSeat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kyoku: Option<u8>,
    pub dealer: RelativeSeat,
    pub actor: Option<RelativeSeat>,
    pub phase: DecisionPhase,
    pub honba: u16,
    pub riichi_sticks: u16,
    pub live_wall_remaining: u8,
    pub unseen_dead_wall_slots: u8,
    pub dora_indicators: Vec<TileFace>,
    pub history_complete: bool,
    pub events: Vec<PublicEvent>,
    pub candidates: Vec<CandidateKey>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opp_tallies: Option<[crate::style_tally::StyleTally; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opp_prior_tallies: Option<[crate::style_tally::StyleTally; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_hands: Option<u8>,
}
#[derive(Clone, Debug)]
pub struct ValidatedObservation {
    public: PublicObservation,
    inventory: Inventory,
}
impl ValidatedObservation {
    pub fn public(&self) -> &PublicObservation {
        &self.public
    }
    pub fn inventory(&self) -> &Inventory {
        &self.inventory
    }
}
impl PublicObservation {
    pub fn opp_hist(&self) -> [[f32; crate::style_tally::OPP_HIST_DIM]; 3] {
        self.opp_tallies
            .map(|ts| ts.map(|t| crate::style_tally::opp_hist_row(&t)))
            .unwrap_or([[0.0f32; crate::style_tally::OPP_HIST_DIM]; 3])
    }

    pub fn opp_hist_prior(&self) -> [[f32; crate::style_tally::OPP_HIST_DIM]; 3] {
        self.opp_prior_tallies
            .map(|ts| ts.map(|t| crate::style_tally::opp_hist_row(&t)))
            .unwrap_or([[0.0f32; crate::style_tally::OPP_HIST_DIM]; 3])
    }

    pub fn pending_kan_declaration(&self) -> Option<(RelativeSeat, &PublicMeld)> {
        if self.phase != DecisionPhase::CallResponse {
            return None;
        }
        for event in self.events.iter().rev() {
            match event {
                PublicEvent::KanDeclared { actor, meld } => return Some((*actor, meld)),
                PublicEvent::Draw { .. }
                | PublicEvent::Discard { .. }
                | PublicEvent::Meld { .. } => return None,
                PublicEvent::RiichiDeclared { .. }
                | PublicEvent::RiichiEstablished { .. }
                | PublicEvent::Dora { .. } => {}
            }
        }
        None
    }

    pub fn pending_kan_new_faces(&self) -> Result<Option<(usize, Vec<TileFace>)>> {
        let Some((actor, kan_meld)) = self.pending_kan_declaration() else {
            return Ok(None);
        };
        let s = actor.index();
        match kan_meld.kind {
            MeldKind::ClosedKan => Ok(Some((s, kan_meld.tiles.clone()))),
            MeldKind::AddedKan => {
                let target_type = kan_meld
                    .tiles
                    .first()
                    .ok_or_else(|| CacheError("empty pending added-kan".into()))?
                    .tile_type();
                let pon = self.seats[s]
                    .melds
                    .iter()
                    .find(|m| {
                        m.kind == MeldKind::Pon
                            && m.tiles
                                .first()
                                .is_some_and(|f| f.tile_type() == target_type)
                    })
                    .ok_or_else(|| CacheError("pending added-kan missing committed pon".into()))?;
                let mut rem = pon.tiles.clone();
                let mut extra = Vec::with_capacity(1);
                for &f in &kan_meld.tiles {
                    if let Some(pos) = rem.iter().position(|&pf| pf == f) {
                        rem.remove(pos);
                    } else {
                        extra.push(f);
                    }
                }
                require(
                    rem.is_empty() && extra.len() == 1,
                    "pending added-kan disagrees with committed pon",
                )?;
                Ok(Some((s, extra)))
            }
            _ => Err(CacheError("invalid pending kan meld kind".into())),
        }
    }

    pub fn validate(mut self) -> Result<ValidatedObservation> {
        self.rule_binding.validate()?;
        if let Some(k) = self.kyoku {
            require((1..=4).contains(&k), "kyoku outside 1..=4")?;
        }
        if let Some(ch) = self.completed_hands {
            require(
                ch < 255,
                "completed_hands=255 is reserved for unknown sentinel",
            )?;
        }
        if let Some(ts) = &self.opp_tallies {
            for t in ts {
                t.validate()?;
            }
        }
        if let Some(ts) = &self.opp_prior_tallies {
            for t in ts {
                t.validate()?;
            }
        }
        let is_call_window = self.phase == DecisionPhase::CallResponse;
        if !is_call_window {
            require(
                self.actor.is_some_and(|s| s.index() == 0),
                "not an observer discard decision",
            )?;
            require(
                !self.candidates.is_empty(),
                "missing legal candidate enumeration",
            )?;
        }
        require(
            self.candidates
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .len()
                == self.candidates.len(),
            "duplicate CandidateKey",
        )?;
        for candidate in &self.candidates {
            require(
                self.own_hand.contains(&candidate.face),
                "candidate not in own hand",
            )?;
        }
        require(
            match self.phase {
                DecisionPhase::AfterDraw => self.current_draw.is_some(),
                DecisionPhase::AfterCall | DecisionPhase::CallResponse => {
                    self.current_draw.is_none()
                }
            },
            "draw/phase mismatch",
        )?;
        if let Some(face) = self.current_draw {
            require(self.own_hand.contains(&face), "draw absent from own hand")?;
        }
        let pending_kan = self
            .pending_kan_declaration()
            .map(|(actor, meld)| (actor.index(), meld.kind));
        if let Some((kan_s, kan_kind)) = pending_kan {
            require(kan_s != 0, "viewer cannot respond to own kan declaration")?;
            let m_len = self.seats[kan_s].melds.len();
            let raw_slots = usize::from(self.seats[kan_s].concealed_slots);
            if kan_kind == MeldKind::ClosedKan && raw_slots + 3 * m_len == 14 && raw_slots >= 4 {
                self.seats[kan_s].concealed_slots -= 4;
            } else if kan_kind == MeldKind::AddedKan
                && raw_slots + 3 * m_len == 14
                && raw_slots >= 1
            {
                self.seats[kan_s].concealed_slots -= 1;
            }
        }
        let own_base_slots = if is_call_window { 13 } else { 14 };
        for (i, seat) in self.seats.iter().enumerate() {
            require(seat.melds.len() <= 4, "too many melds")?;
            for meld in &seat.melds {
                meld.validate(RelativeSeat::new(i as u8)?)?;
            }
            let base_slots = if i == 0 {
                own_base_slots
            } else if pending_kan == Some((i, MeldKind::ClosedKan)) {
                10
            } else {
                13
            };
            require(
                usize::from(seat.concealed_slots) + 3 * seat.melds.len() == base_slots,
                "concealed slots disagree with supported decision phase",
            )?;
        }
        require(
            self.own_hand.len() == self.seats[0].concealed_slots as usize,
            "own hand slot mismatch",
        )?;
        require(
            self.seats
                .iter()
                .map(|s| s.wind)
                .collect::<BTreeSet<_>>()
                .len()
                == 4,
            "seat winds are not unique",
        )?;
        require(
            !self.dora_indicators.is_empty() && self.dora_indicators.len() <= 5,
            "invalid visible dora count",
        )?;
        require(
            self.unseen_dead_wall_slots as usize + self.dora_indicators.len() == 14,
            "unsupported dead wall phase accounting",
        )?;
        require(self.live_wall_remaining <= 70, "invalid live wall count")?;
        require(
            self.events.len() <= 2048,
            "public event log exceeds maximum length",
        )?;
        for event in &self.events {
            if let PublicEvent::Meld { actor, meld } | PublicEvent::KanDeclared { actor, meld } =
                event
            {
                meld.validate(*actor)?;
            }
        }
        let inventory = Inventory::from_public(&self)?;
        Ok(ValidatedObservation {
            public: self,
            inventory,
        })
    }
}
