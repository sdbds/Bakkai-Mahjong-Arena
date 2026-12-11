//! Public, CPU-only timeline tracker for ordered four-player observations.
use crate::{
    features::{event_payload, opponent_tile_features, summarize_prefix},
    features_v6::build_v6_features,
    native_observation::{
        PublicEventRow, PublicProjection, face, public_observation, public_observation_v6,
    },
    observation::{
        DecisionPhase, MeldKind, PublicEvent, PublicMeld, PublicObservation, RiichiState,
    },
    schema::{
        CacheError, CandidateKey, DEFAULT_WINDOW, RISK_CONTRACT, Result, RuleBinding,
        TILE_FEATURE_DIM, TILE_V6_DIM, require,
    },
};
use arena_rules::{profiles::Mode, view::validate_event};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub struct PublicTimeline {
    viewer: usize,
    binding: RuleBinding,
    hand: Option<String>,
    closed: bool,
    seen: BTreeSet<String>,
    rows: Vec<PublicEventRow>,
}

#[derive(Debug, Serialize)]
pub struct ReaderPacket {
    pub viewer: usize,
    pub opponent_seats: [usize; 3],
    pub candidate_keys: Vec<CandidateKey>,
    pub action_ids: Vec<Vec<String>>,
    pub inputs: Value,
}

impl PublicTimeline {
    pub fn new(viewer: usize) -> Result<Self> {
        Self::with_domain(viewer, "native-closed-loop")
    }

    pub fn with_domain(viewer: usize, deployment_domain: &str) -> Result<Self> {
        require(viewer < 4, "native reader needs a four-player recipient")?;
        Ok(Self {
            viewer,
            binding: RuleBinding::native(RISK_CONTRACT, deployment_domain)?,
            hand: None,
            closed: false,
            seen: BTreeSet::new(),
            rows: Vec::new(),
        })
    }

    pub fn observe(&mut self, event: &Value) -> Result<()> {
        validate_event(event, Mode::Yonma, self.viewer).map_err(|e| CacheError(e.into()))?;
        let (kind, hand, id) = (
            event["type"]
                .as_str()
                .ok_or_else(|| CacheError("missing native event type".into()))?,
            event["handId"]
                .as_str()
                .ok_or_else(|| CacheError("missing native event handId".into()))?,
            event["eventId"]
                .as_str()
                .ok_or_else(|| CacheError("missing native event eventId".into()))?,
        );
        if kind == "HandStarted" {
            require(
                self.hand.is_none() || (self.closed && self.hand.as_deref() != Some(hand)),
                "duplicate or unclosed native hand start",
            )?;
            self.hand = Some(hand.to_owned());
            self.closed = false;
            self.seen.clear();
            self.rows.clear();
        }
        require(
            self.hand.as_deref() == Some(hand),
            "missing native hand start or mixed hand",
        )?;
        require(self.seen.insert(id.to_owned()), "duplicate native event")?;
        match kind {
            "OwnHandDealt" | "OwnTileDrawn" => Ok(()),
            "HandWon" | "HandDrawn" | "MatchEnded" | "KanRobbed" | "KanCancelled"
            | "RiichiCancelled" => {
                self.closed = true;
                Ok(())
            }
            "HandStarted" | "TileDrawn" | "TileDiscarded" | "MeldCommitted" | "KanCommitted"
            | "KanDeclared" | "RiichiEstablished" | "DoraRevealed" => {
                require(!self.closed, "public action after native hand closed")?;
                self.rows.push(PublicEventRow {
                    hand_id: hand.to_owned(),
                    event_index: self.rows.len(),
                    kind: kind.to_owned(),
                    data: event["data"].clone(),
                });
                Ok(())
            }
            _ => Err(CacheError(format!("unsupported four-player event {kind}"))),
        }
    }

    pub fn packet(&self, observation: &Value) -> Result<ReaderPacket> {
        let projection = PublicProjection::from_observation(observation)?;
        let state = &observation["state"];
        require(
            !self.closed
                && self.hand.is_some()
                && self.hand.as_deref() == state["hand"]["handId"].as_str(),
            "native reader needs the active hand's complete prefix",
        )?;
        require(
            state["viewerSeat"].as_u64() == Some(self.viewer as u64)
                && state["profileId"].as_str() == Some(&self.binding.profile_id),
            "native reader recipient/profile mismatch",
        )?;
        let public = public_observation(
            projection,
            &self.rows,
            self.rows.len(),
            self.binding.clone(),
        )?;
        let p = public.public();
        verify_boundary(p, state, self.viewer)?;

        let mut offers: BTreeMap<CandidateKey, Vec<String>> = BTreeMap::new();
        let mut ids = BTreeSet::new();
        for a in observation["legalActions"]
            .as_array()
            .ok_or_else(|| CacheError("missing authoritative legalActions array".into()))?
        {
            if a["kind"] == "Discard" || a["kind"] == "RiichiDiscard" {
                let key = CandidateKey {
                    face: face(&a["tile"])?,
                    declares_riichi: a["kind"] == "RiichiDiscard",
                };
                let id = a["actionId"]
                    .as_str()
                    .filter(|id| !id.is_empty())
                    .ok_or_else(|| CacheError("missing authoritative discard action ID".into()))?;
                require(ids.insert(id), "duplicate authoritative discard action ID")?;
                offers.entry(key).or_default().push(id.to_owned());
            }
        }
        require(
            offers.keys().eq(p.candidates.iter()),
            "reader keys differ from native offers",
        )?;
        let flat_tiles = opponent_tile_features(&public)?;
        let tiles: Vec<_> = flat_tiles
            .chunks_exact(34 * TILE_FEATURE_DIM)
            .map(|seat| seat.chunks_exact(TILE_FEATURE_DIM).collect::<Vec<_>>())
            .collect();
        let candidates: Vec<_> = p.candidates.iter().map(|k| k.features().to_vec()).collect();
        let boundary = p.events.len().saturating_sub(DEFAULT_WINDOW);
        let events: Vec<_> = p.events[boundary..].iter().map(event_payload).collect();
        let inputs = json!({
            "tiles": tiles, "candidates": candidates, "events": events,
            "event_valid": vec![1.0f32; events.len()],
            "prefix": summarize_prefix(&p.events[..boundary], p.history_complete),
            "unknown_red": public.inventory().unknown_red().map(|v| v != 0),
        });
        Ok(ReaderPacket {
            viewer: self.viewer,
            opponent_seats: std::array::from_fn(|i| (self.viewer + i + 1) % 4),
            candidate_keys: p.candidates.clone(),
            action_ids: offers.into_values().collect(),
            inputs,
        })
    }

    pub fn packet_v6(&self, observation: &Value) -> Result<ReaderPacket> {
        self.packet_v6_with_opp_hist(observation, None)
    }

    pub fn packet_v6_with_opp_hist(
        &self,
        observation: &Value,
        opp_hist: Option<[[f32; crate::style_tally::OPP_HIST_DIM]; 3]>,
    ) -> Result<ReaderPacket> {
        let projection = PublicProjection::from_observation_v6(observation)?;
        let state = &observation["state"];
        require(
            !self.closed
                && self.hand.is_some()
                && self.hand.as_deref() == state["hand"]["handId"].as_str(),
            "native reader needs the active hand's complete prefix",
        )?;
        require(
            state["viewerSeat"].as_u64() == Some(self.viewer as u64)
                && state["profileId"].as_str() == Some(&self.binding.profile_id),
            "native reader recipient/profile mismatch",
        )?;
        let public = public_observation_v6(
            projection,
            &self.rows,
            self.rows.len(),
            self.binding.clone(),
        )?;
        let p = public.public();
        verify_boundary(p, state, self.viewer)?;

        let mut offers: BTreeMap<CandidateKey, Vec<String>> = BTreeMap::new();
        let mut ids = BTreeSet::new();
        for a in observation["legalActions"]
            .as_array()
            .ok_or_else(|| CacheError("missing authoritative legalActions array".into()))?
        {
            if a["kind"] == "Discard" || a["kind"] == "RiichiDiscard" {
                let key = CandidateKey {
                    face: face(&a["tile"])?,
                    declares_riichi: a["kind"] == "RiichiDiscard",
                };
                let id = a["actionId"]
                    .as_str()
                    .filter(|id| !id.is_empty())
                    .ok_or_else(|| CacheError("missing authoritative discard action ID".into()))?;
                require(ids.insert(id), "duplicate authoritative discard action ID")?;
                offers.entry(key).or_default().push(id.to_owned());
            }
        }
        require(
            offers.keys().eq(p.candidates.iter()),
            "reader keys differ from native offers",
        )?;
        let v6 = build_v6_features(&public, DEFAULT_WINDOW)?;
        let oh = opp_hist.unwrap_or(v6.opp_hist);
        let tiles: Vec<_> = v6
            .tiles
            .chunks_exact(34 * TILE_V6_DIM)
            .map(|seat| seat.chunks_exact(TILE_V6_DIM).collect::<Vec<_>>())
            .collect();
        let (candidates, candidate_valid): (Vec<Vec<f32>>, Vec<bool>) = if p.candidates.is_empty() {
            (vec![vec![0.0f32; 36]], vec![false])
        } else {
            (
                p.candidates.iter().map(|k| k.features().to_vec()).collect(),
                vec![true; p.candidates.len()],
            )
        };
        let inputs = json!({
            "tiles": tiles,
            "global_ctx": v6.global_ctx.as_slice(),
            "opp_ctx": v6.opp_ctx.iter().map(|r| r.as_slice()).collect::<Vec<_>>(),
            "candidates": candidates,
            "candidate_valid": candidate_valid,
            "events": v6.events.iter().map(|e| e.as_slice()).collect::<Vec<_>>(),
            "event_valid": vec![1.0f32; v6.events.len()],
            "prefix": v6.prefix_summary,
            "opp_hist": oh.iter().map(|r| r.as_slice()).collect::<Vec<_>>(),
        });
        Ok(ReaderPacket {
            viewer: self.viewer,
            opponent_seats: std::array::from_fn(|i| (self.viewer + i + 1) % 4),
            candidate_keys: p.candidates.clone(),
            action_ids: offers.into_values().collect(),
            inputs,
        })
    }
}

fn verify_boundary(p: &PublicObservation, state: &Value, viewer: usize) -> Result<()> {
    let mut draws = 0;
    let mut discards = [0usize; 4];
    let mut melds: [Vec<&PublicMeld>; 4] = Default::default();
    let mut established = [false; 4];
    let mut indicators = Vec::new();
    let mut kan_declarations = 0;
    let mut trigger = None;
    for e in &p.events {
        match e {
            PublicEvent::Dora { face } => indicators.push(*face),
            PublicEvent::Draw { actor } => {
                draws += 1;
                trigger = Some((actor.index(), DecisionPhase::AfterDraw));
            }
            PublicEvent::Discard {
                actor,
                face,
                origin,
                declares_riichi,
            } => {
                let s = actor.index();
                let i = discards[s];
                let shown = p.seats[s].discards.get(i);
                require(
                    shown.is_some_and(|d| d.face == *face && d.origin == *origin)
                        && state["seats"][(viewer + s) % 4]["river"][i]["riichiDeclaration"]
                            .as_bool()
                            == Some(*declares_riichi),
                    "native event river differs from discard observation",
                )?;
                discards[s] += 1;
                trigger = (s != 0).then_some((0, DecisionPhase::CallResponse));
            }
            PublicEvent::KanDeclared { actor, .. } => {
                kan_declarations += 1;
                trigger = (actor.index() != 0).then_some((0, DecisionPhase::CallResponse));
            }
            PublicEvent::Meld { actor, meld } => {
                let s = actor.index();
                if meld.kind == MeldKind::AddedKan {
                    let pon = melds[s]
                        .iter_mut()
                        .find(|m| {
                            m.kind == MeldKind::Pon
                                && m.tiles[0].tile_type() == meld.tiles[0].tile_type()
                        })
                        .ok_or_else(|| CacheError("missing native pon before added kan".into()))?;
                    *pon = meld;
                } else {
                    melds[s].push(meld);
                }
                trigger = matches!(meld.kind, MeldKind::Chi | MeldKind::Pon)
                    .then_some((s, DecisionPhase::AfterCall));
            }
            PublicEvent::RiichiEstablished { actor } => {
                require(
                    !established[actor.index()],
                    "duplicate native riichi establishment",
                )?;
                established[actor.index()] = true;
            }
            PublicEvent::RiichiDeclared { .. } => {}
        }
    }
    require(
        p.history_complete
            && trigger == Some((0, p.phase))
            && draws + usize::from(p.live_wall_remaining) == 70
            && indicators == p.dora_indicators,
        "native draw/call, wall or dora prefix mismatch",
    )?;
    let final_kans = p
        .seats
        .iter()
        .flat_map(|s| &s.melds)
        .filter(|m| matches!(m.kind, MeldKind::AddedKan | MeldKind::ClosedKan))
        .count();
    let pending_kan = usize::from(!state["pendingKan"].is_null());
    require(
        final_kans + pending_kan == kan_declarations,
        "native kan declaration history mismatch",
    )?;
    for (s, seat) in p.seats.iter().enumerate() {
        require(
            discards[s] == seat.discards.len()
                && melds[s].iter().copied().eq(seat.melds.iter())
                && established[s] == (seat.riichi == RiichiState::Established),
            "native river, meld or riichi prefix mismatch",
        )?;
    }
    Ok(())
}
