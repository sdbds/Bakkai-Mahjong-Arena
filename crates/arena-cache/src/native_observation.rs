//! Convert a strictly public native projection, never a full replay step.
use crate::{observation::*, schema::*};
use arena_rules::notation::Face;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub struct PublicProjection<'a> {
    state: &'a Value,
    actions: &'a [Value],
}
impl<'a> PublicProjection<'a> {
    pub fn from_observation(observation: &'a Value) -> Result<Self> {
        Self::parse(observation, false)
    }

    pub fn from_observation_v6(observation: &'a Value) -> Result<Self> {
        Self::parse(observation, true)
    }

    fn parse(observation: &'a Value, allow_call_window: bool) -> Result<Self> {
        let object = observation
            .as_object()
            .ok_or_else(|| CacheError("public observation is not an object".into()))?;
        if object
            .keys()
            .any(|k| !["state", "legalActions", "deadlineAtMs"].contains(&k.as_str()))
        {
            return Err(CacheError(
                "full replay/private fields are not a public observation".into(),
            ));
        }
        let state = &observation["state"];
        if state["seatCount"] != 4
            || state["status"] != "Playing"
            || (!allow_call_window && !state["pendingKan"].is_null())
            || !state["pendingKita"].is_null()
            || state.get("hands").is_some()
            || state.get("engineFrame").is_some()
        {
            return Err(CacheError("unsupported public discard projection".into()));
        }
        let actions = observation["legalActions"]
            .as_array()
            .ok_or_else(|| CacheError("missing legal actions".into()))?;
        Ok(Self { state, actions })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicEventRow {
    pub hand_id: String,
    pub event_index: usize,
    pub kind: String,
    pub data: Value,
}

pub fn face(value: &Value) -> Result<TileFace> {
    let parsed = value
        .as_str()
        .ok_or_else(|| CacheError("missing public face".into()))?
        .parse::<Face>()
        .map_err(|e| CacheError(e.into()))?;
    TileFace::new(if parsed.is_red() {
        34 + parsed.suit()
    } else {
        parsed.kind()
    })
}

fn number(value: &Value) -> Result<u8> {
    value
        .as_u64()
        .and_then(|v| u8::try_from(v).ok())
        .ok_or_else(|| CacheError("invalid public integer".into()))
}

fn relative(value: &Value, viewer: usize) -> Result<RelativeSeat> {
    let s = number(value)?;
    if s >= 4 {
        return Err(CacheError("invalid public seat".into()));
    }
    RelativeSeat::new((usize::from(s) + 4 - viewer) as u8 % 4)
}

fn origin(value: &Value) -> DiscardOrigin {
    match value.as_bool() {
        Some(true) => DiscardOrigin::Draw,
        Some(false) => DiscardOrigin::Hand,
        None => DiscardOrigin::Unknown,
    }
}

fn array(value: &Value) -> Result<&Vec<Value>> {
    value
        .as_array()
        .ok_or_else(|| CacheError("missing public array".into()))
}

pub fn meld(value: &Value, viewer: usize) -> Result<PublicMeld> {
    let kind = match value["kind"].as_str() {
        Some("Chi") => MeldKind::Chi,
        Some("Pon") => MeldKind::Pon,
        Some("KanOpen") => MeldKind::OpenKan,
        Some("KanAdded") => MeldKind::AddedKan,
        Some("KanClosed") => MeldKind::ClosedKan,
        _ => return Err(CacheError("unsupported public meld kind".into())),
    };
    let called_index = if kind == MeldKind::ClosedKan {
        None
    } else {
        value
            .get("calledIndex")
            .and_then(|v| v.as_u64())
            .and_then(|v| u8::try_from(v).ok())
    };
    Ok(PublicMeld {
        kind,
        tiles: array(&value["tiles"])?
            .iter()
            .map(face)
            .collect::<Result<_>>()?,
        source: if value["sourceSeat"].is_null() {
            None
        } else {
            Some(relative(&value["sourceSeat"], viewer)?)
        },
        called_index,
    })
}

fn validate_claims(state: &Value) -> Result<()> {
    let mut claims = BTreeMap::new();
    for (actor, seat) in array(&state["seats"])?.iter().enumerate() {
        for m in array(&seat["melds"])? {
            if m["kind"] == "KanClosed" {
                continue;
            }
            let id = m["riverId"]
                .as_str()
                .ok_or_else(|| CacheError("meld has no public river provenance".into()))?;
            let source = number(&m["sourceSeat"])? as usize;
            let called = m["calledIndex"]
                .as_u64()
                .ok_or_else(|| CacheError("meld called index missing".into()))?
                as usize;
            let tile = array(&m["tiles"])?
                .get(called)
                .ok_or_else(|| CacheError("meld called index invalid".into()))?;
            if claims.insert(id, (source, actor, face(tile)?)).is_some() {
                return Err(CacheError("duplicate claimed river instance".into()));
            }
        }
    }
    let mut seen = BTreeSet::new();
    for (seat, s) in array(&state["seats"])?.iter().enumerate() {
        for r in array(&s["river"])? {
            let id = r["riverId"]
                .as_str()
                .ok_or_else(|| CacheError("river provenance missing".into()))?;
            if !seen.insert(id) {
                return Err(CacheError("duplicate public river id".into()));
            }
            if !r["calledBy"].is_null() {
                let expected = (seat, number(&r["calledBy"])? as usize, face(&r["tile"])?);
                if claims.remove(id) != Some(expected) {
                    return Err(CacheError("claimed public instance mismatch".into()));
                }
            } else if claims.contains_key(id) {
                return Err(CacheError("unclaimed river used in meld".into()));
            }
        }
    }
    if !claims.is_empty() {
        return Err(CacheError(
            "meld source is absent from public river".into(),
        ));
    }
    Ok(())
}

pub fn public_observation(
    projection: PublicProjection<'_>,
    events: &[PublicEventRow],
    event_index: usize,
    binding: RuleBinding,
) -> Result<ValidatedObservation> {
    build_public_observation(projection, events, event_index, binding, false)
}

pub fn public_observation_v6(
    projection: PublicProjection<'_>,
    events: &[PublicEventRow],
    event_index: usize,
    binding: RuleBinding,
) -> Result<ValidatedObservation> {
    build_public_observation(projection, events, event_index, binding, true)
}

fn build_public_observation(
    projection: PublicProjection<'_>,
    events: &[PublicEventRow],
    event_index: usize,
    binding: RuleBinding,
    allow_call_window: bool,
) -> Result<ValidatedObservation> {
    let state = projection.state;
    let viewer = number(&state["viewerSeat"])? as usize;
    if viewer >= 4 {
        return Err(CacheError("not observer own discard turn".into()));
    }
    let has_discard_offer = projection
        .actions
        .iter()
        .any(|a| a["kind"] == "Discard" || a["kind"] == "RiichiDiscard");
    let is_own_discard_turn = state["turnSeat"].as_u64() == Some(viewer as u64)
        && state["pendingKan"].is_null()
        && has_discard_offer;
    if !is_own_discard_turn && !allow_call_window {
        return Err(CacheError("not observer own discard turn".into()));
    }
    let hand_id = state["hand"]["handId"]
        .as_str()
        .ok_or_else(|| CacheError("public hand identity missing".into()))?;
    validate_claims(state)?;
    let source_seats = array(&state["seats"])?;
    let points = array(&state["points"])?;
    if source_seats.len() != 4 || points.len() != 4 {
        return Err(CacheError("four public seats required".into()));
    }
    let mut seats = Vec::new();
    for relative_seat in 0..4 {
        let seat = (viewer + relative_seat) % 4;
        let s = &source_seats[seat];
        if s["seatId"].as_u64() != Some(seat as u64) {
            return Err(CacheError("public seat order mismatch".into()));
        }
        let riichi = match s["riichi"].as_str() {
            Some("None") => RiichiState::None,
            Some("Pending") => RiichiState::Pending,
            Some("Established") => RiichiState::Established,
            _ => return Err(CacheError("unknown riichi status".into())),
        };
        seats.push(PublicSeat {
            discards: array(&s["river"])?
                .iter()
                .map(|r| {
                    Ok(PublicDiscard {
                        face: face(&r["tile"])?,
                        origin: origin(&r["fromDraw"]),
                        claimed: !r["calledBy"].is_null(),
                    })
                })
                .collect::<Result<_>>()?,
            melds: array(&s["melds"])?
                .iter()
                .map(|m| meld(m, viewer))
                .collect::<Result<_>>()?,
            riichi,
            concealed_slots: number(&s["handCount"])?,
            wind: RelativeSeat::new(number(&s["wind"])?)?,
            score: points[seat]
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| CacheError("invalid public score".into()))?,
        });
    }
    let mut own_hand = array(&state["self"]["concealed"])?
        .iter()
        .map(|t| face(&t["tile"]))
        .collect::<Result<Vec<_>>>()?;
    let current_draw = if state["self"]["drawn"].is_null() {
        None
    } else {
        Some(face(&state["self"]["drawn"]["tile"])?)
    };
    if let Some(t) = current_draw {
        own_hand.push(t);
    }
    let candidates = projection
        .actions
        .iter()
        .filter(|a| a["kind"] == "Discard" || a["kind"] == "RiichiDiscard")
        .map(|a| {
            Ok(CandidateKey {
                face: face(&a["tile"])?,
                declares_riichi: a["kind"] == "RiichiDiscard",
            })
        })
        .collect::<Result<BTreeSet<_>>>()?
        .into_iter()
        .collect();
    let prefix = events
        .iter()
        .filter(|e| e.event_index <= event_index && e.hand_id == hand_id)
        .collect::<Vec<_>>();
    let history_complete = prefix.first().is_some_and(|e| e.kind == "HandStarted");
    let canonical = canonical_events(&prefix, viewer)?;
    let dora_indicators = array(&state["indicators"])?
        .iter()
        .map(face)
        .collect::<Result<Vec<_>>>()?;
    let dead_slots = array(&state["wall"]["deadOffsets"])?
        .len()
        .checked_sub(dora_indicators.len())
        .and_then(|v| u8::try_from(v).ok())
        .ok_or_else(|| CacheError("invalid dead wall public slots".into()))?;
    let kyoku = state["hand"]
        .get("handNumber")
        .and_then(|v| v.as_u64())
        .and_then(|v| u8::try_from(v).ok());
    PublicObservation {
        rule_binding: binding,
        seats: seats
            .try_into()
            .map_err(|_| CacheError("four seats required".into()))?,
        own_hand,
        current_draw,
        round_wind: RelativeSeat::new(number(&state["hand"]["roundWind"])?)?,
        kyoku,
        dealer: relative(&state["hand"]["dealerSeat"], viewer)?,
        actor: if is_own_discard_turn {
            Some(RelativeSeat::new(0)?)
        } else {
            None
        },
        phase: if !is_own_discard_turn {
            DecisionPhase::CallResponse
        } else if current_draw.is_some() {
            DecisionPhase::AfterDraw
        } else {
            DecisionPhase::AfterCall
        },
        honba: u16::from(number(&state["hand"]["honba"])?),
        riichi_sticks: u16::from(number(&state["hand"]["riichiSticks"])?),
        live_wall_remaining: number(&state["wallRemaining"])?,
        unseen_dead_wall_slots: dead_slots,
        dora_indicators,
        history_complete,
        events: canonical,
        candidates,
        opp_tallies: None,
        opp_prior_tallies: None,
        completed_hands: None,
    }
    .validate()
}

fn canonical_events(events: &[&PublicEventRow], viewer: usize) -> Result<Vec<PublicEvent>> {
    let mut result = Vec::new();
    let mut prior_melds: BTreeMap<String, PublicMeld> = BTreeMap::new();
    for event in events {
        let d = &event.data;
        match event.kind.as_str() {
            "HandStarted" | "DoraRevealed" => result.push(PublicEvent::Dora {
                face: face(&d["indicator"])?,
            }),
            "TileDrawn" => result.push(PublicEvent::Draw {
                actor: relative(&d["seatId"], viewer)?,
            }),
            "TileDiscarded" => {
                let actor = relative(&d["seatId"], viewer)?;
                result.push(PublicEvent::Discard {
                    actor,
                    face: face(&d["discard"]["tile"])?,
                    origin: origin(&d["discard"]["fromDraw"]),
                    declares_riichi: d["discard"]["riichiDeclaration"] == true,
                });
            }
            "RiichiEstablished" => result.push(PublicEvent::RiichiEstablished {
                actor: relative(&d["seatId"], viewer)?,
            }),
            "MeldCommitted" | "KanCommitted" => {
                let m = meld(&d["meld"], viewer)?;
                let id = d["meld"]["meldId"]
                    .as_str()
                    .ok_or_else(|| CacheError("missing public meld identity".into()))?;
                prior_melds.insert(id.to_owned(), m.clone());
                result.push(PublicEvent::Meld {
                    actor: relative(&d["seatId"], viewer)?,
                    meld: m,
                });
            }
            "KanDeclared" => {
                let proposal = &d["proposal"];
                let kind = match proposal["kind"].as_str() {
                    Some("KanClosed") => MeldKind::ClosedKan,
                    Some("KanAdded") => MeldKind::AddedKan,
                    _ => return Err(CacheError("invalid kan proposal".into())),
                };
                let (source, called_index) = if kind == MeldKind::ClosedKan {
                    (None, None)
                } else {
                    let id = proposal["targetMeldId"]
                        .as_str()
                        .ok_or_else(|| CacheError("missing added-kan target".into()))?;
                    let prior = prior_melds.get(id).ok_or_else(|| {
                        CacheError("added-kan target absent from public prefix".into())
                    })?;
                    (prior.source, prior.called_index)
                };
                result.push(PublicEvent::KanDeclared {
                    actor: relative(&proposal["seatId"], viewer)?,
                    meld: PublicMeld {
                        kind,
                        tiles: array(&proposal["tiles"])?
                            .iter()
                            .map(face)
                            .collect::<Result<_>>()?,
                        source,
                        called_index,
                    },
                });
            }
            "HandWon" | "HandDrawn" | "MatchEnded" | "KanRobbed" | "KanCancelled"
            | "RiichiCancelled" => {
                return Err(CacheError("terminal event in active hand prefix".into()));
            }
            _ => {
                return Err(CacheError(format!(
                    "unsupported public event {}",
                    event.kind
                )));
            }
        }
    }
    Ok(result)
}

pub fn events_for(
    events: &[PublicEventRow],
    hand_id: &str,
    event_index: usize,
    viewer: usize,
) -> Result<Vec<PublicEvent>> {
    canonical_events(
        &events
            .iter()
            .filter(|e| e.hand_id == hand_id && e.event_index <= event_index)
            .collect::<Vec<_>>(),
        viewer,
    )
}
