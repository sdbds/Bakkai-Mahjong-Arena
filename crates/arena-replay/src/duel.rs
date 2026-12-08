//! Separated private referee audit archiving (`AuditRecord`) and spectator-safe public replay
//! (`PublicRecord`) for two-player duels.

use core::fmt;

use arena_engine::duel::{
    AuditEvent, AuditTrail, DuelError, DuelMatch, DuelResult, DuelRuleset, DuelSeat, PublicEvent,
    Wall136, WallFeed,
};
use arena_rules::duel_identity;
use serde::{Deserialize, Serialize};

pub const DUEL_AUDIT_FORMAT: &str = "bakkai.duel.audit.v1";
pub const DUEL_PUBLIC_FORMAT: &str = "bakkai.duel.public.v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplayError {
    FormatMismatch { expected: &'static str, got: String },
    PresetMismatch,
    RuleHashMismatch,
    IncompleteMatch,
    UnusedTrailingWalls { provided: usize, consumed: usize },
    TrailingEvents,
    SettlementMismatch,
    PrefixOutOfBounds { requested: usize, len: usize },
    Engine(DuelError),
    Codec(String),
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReplayError::FormatMismatch { expected, got } => {
                write!(f, "format mismatch: expected {expected}, got {got}")
            }
            ReplayError::PresetMismatch => write!(f, "preset_id does not match ruleset"),
            ReplayError::RuleHashMismatch => write!(f, "rule_hash does not match ruleset"),
            ReplayError::IncompleteMatch => write!(f, "audit stream did not reach terminal state"),
            ReplayError::UnusedTrailingWalls { provided, consumed } => {
                write!(
                    f,
                    "unused trailing walls: provided {provided}, consumed {consumed}"
                )
            }
            ReplayError::TrailingEvents => write!(f, "trailing audit events after match finished"),
            ReplayError::SettlementMismatch => {
                write!(
                    f,
                    "stored settlement does not match replayed referee result"
                )
            }
            ReplayError::PrefixOutOfBounds { requested, len } => {
                write!(
                    f,
                    "prefix count {requested} exceeds public event length {len}"
                )
            }
            ReplayError::Engine(e) => write!(f, "referee replay error: {e}"),
            ReplayError::Codec(s) => write!(f, "codec error: {s}"),
        }
    }
}

impl std::error::Error for ReplayError {}

impl From<DuelError> for ReplayError {
    fn from(value: DuelError) -> Self {
        ReplayError::Engine(value)
    }
}

/// Private referee audit record containing complete per-hand walls, unified causal events,
/// ruleset identity hash, and verified final settlement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditRecord {
    pub format: String,
    pub preset_id: String,
    pub rule_hash: String,
    pub ruleset: DuelRuleset,
    pub initial_dealer: DuelSeat,
    pub walls: Vec<Wall136>,
    pub events: Vec<AuditEvent>,
    pub settlement: DuelResult,
}

/// Immutable header of a public replay record (never contains hidden hashes, seeds, or request tokens).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicRecordHeader {
    pub format: String,
    pub preset_id: String,
    pub rule_hash: String,
    pub initial_dealer: DuelSeat,
}

/// Whitelisted spectator-safe public replay derived from an authenticated `AuditRecord`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicRecord {
    pub header: PublicRecordHeader,
    pub events: Vec<PublicEvent>,
    pub settlement: DuelResult,
}

fn replay_audit_inner(record: &AuditRecord) -> Result<(DuelResult, Vec<PublicEvent>), ReplayError> {
    if record.format != DUEL_AUDIT_FORMAT {
        return Err(ReplayError::FormatMismatch {
            expected: DUEL_AUDIT_FORMAT,
            got: record.format.clone(),
        });
    }
    if record.preset_id != record.ruleset.preset_id() {
        return Err(ReplayError::PresetMismatch);
    }
    let expected_hash =
        duel_identity::duel_rule_hash(&record.ruleset).map_err(ReplayError::Codec)?;
    if record.rule_hash != expected_hash {
        return Err(ReplayError::RuleHashMismatch);
    }

    let raw_walls: Vec<[arena_lut::Tile136; 136]> = record.walls.iter().map(|w| w.0).collect();
    let mut m = DuelMatch::open_unfrozen_for_test_with_dealer(
        record.ruleset.clone(),
        record.initial_dealer,
        WallFeed::Fixed(raw_walls),
    )?;

    for ev in &record.events {
        if m.is_finished() {
            return Err(ReplayError::TrailingEvents);
        }
        match ev {
            AuditEvent::Submit {
                seat,
                request_id,
                action,
            } => m.submit(*seat, *request_id, action.clone())?,
            AuditEvent::Timeout { seat, request_id } => m.timeout(*seat, *request_id)?,
            AuditEvent::AdvanceActiveMs { delta_ms } => m.advance_active_ms(*delta_ms)?,
            AuditEvent::AdvanceSettlement => m.advance_settlement()?,
        }
    }

    if !m.is_finished() {
        return Err(ReplayError::IncompleteMatch);
    }

    let (actual_result, actual_trail) = m.try_finish().map_err(|(_, e)| ReplayError::Engine(e))?;

    if actual_trail.walls.len() != record.walls.len() {
        return Err(ReplayError::UnusedTrailingWalls {
            provided: record.walls.len(),
            consumed: actual_trail.walls.len(),
        });
    }

    let actual_bytes = arena_json::canonical_bytes(&actual_result)
        .map_err(|e| ReplayError::Codec(e.to_string()))?;
    let stored_bytes = arena_json::canonical_bytes(&record.settlement)
        .map_err(|e| ReplayError::Codec(e.to_string()))?;
    if actual_bytes != stored_bytes {
        return Err(ReplayError::SettlementMismatch);
    }

    Ok((actual_result, actual_trail.public_events))
}

/// Seal a referee `AuditTrail` into a verified `AuditRecord` with embedded `duel_rule_hash`.
pub fn seal(trail: AuditTrail) -> Result<AuditRecord, ReplayError> {
    let rule_hash = duel_identity::duel_rule_hash(&trail.ruleset).map_err(ReplayError::Codec)?;
    let record = AuditRecord {
        format: DUEL_AUDIT_FORMAT.to_string(),
        preset_id: trail.preset_id,
        rule_hash,
        ruleset: trail.ruleset,
        initial_dealer: trail.initial_dealer,
        walls: trail.walls,
        events: trail.events,
        settlement: trail.result,
    };
    replay_audit_inner(&record)?;
    Ok(record)
}

/// Deterministically replay an `AuditRecord` through the referee and verify version, rule hash,
/// exact wall/event consumption, termination, and settlement integrity.
pub fn replay_audit(record: &AuditRecord) -> Result<DuelResult, ReplayError> {
    replay_audit_inner(record).map(|(res, _)| res)
}

/// Verify an `AuditRecord` and materialize its whitelisted spectator-safe `PublicRecord`.
pub fn public_replay(record: &AuditRecord) -> Result<PublicRecord, ReplayError> {
    let (settlement, events) = replay_audit_inner(record)?;
    Ok(PublicRecord {
        header: PublicRecordHeader {
            format: DUEL_PUBLIC_FORMAT.to_string(),
            preset_id: record.preset_id.clone(),
            rule_hash: record.rule_hash.clone(),
            initial_dealer: record.initial_dealer,
        },
        events,
        settlement,
    })
}

/// Canonical byte encoding of a public replay prefix `(header, events[..event_count])`.
/// Avoids top-level JSON key-sorting distortion from end-of-match fields like `settlement`.
pub fn public_prefix_canonical_bytes(
    record: &PublicRecord,
    event_count: usize,
) -> Result<Vec<u8>, ReplayError> {
    if event_count > record.events.len() {
        return Err(ReplayError::PrefixOutOfBounds {
            requested: event_count,
            len: record.events.len(),
        });
    }
    #[derive(Serialize)]
    struct PrefixView<'a> {
        header: &'a PublicRecordHeader,
        events: &'a [PublicEvent],
    }
    arena_json::canonical_bytes(&PrefixView {
        header: &record.header,
        events: &record.events[..event_count],
    })
    .map_err(|e| ReplayError::Codec(e.to_string()))
}

pub fn audit_record_to_canonical_bytes(record: &AuditRecord) -> Result<Vec<u8>, ReplayError> {
    arena_json::canonical_bytes(record).map_err(|e| ReplayError::Codec(e.to_string()))
}

pub fn public_record_to_canonical_bytes(record: &PublicRecord) -> Result<Vec<u8>, ReplayError> {
    arena_json::canonical_bytes(record).map_err(|e| ReplayError::Codec(e.to_string()))
}

const MAX_DUEL_RECORD_BYTES: usize = 16 * 1024 * 1024;
const MAX_DUEL_RECORD_DEPTH: usize = 64;

pub fn parse_audit_record_json(raw: &str) -> Result<AuditRecord, ReplayError> {
    let val = arena_json::parse(raw.as_bytes(), MAX_DUEL_RECORD_BYTES, MAX_DUEL_RECORD_DEPTH)
        .map_err(|e| ReplayError::Codec(e.to_string()))?;
    let rec: AuditRecord =
        serde_json::from_value(val).map_err(|e| ReplayError::Codec(e.to_string()))?;
    if rec.format != DUEL_AUDIT_FORMAT {
        return Err(ReplayError::FormatMismatch {
            expected: DUEL_AUDIT_FORMAT,
            got: rec.format,
        });
    }
    Ok(rec)
}

pub fn parse_public_record_json(raw: &str) -> Result<PublicRecord, ReplayError> {
    let val = arena_json::parse(raw.as_bytes(), MAX_DUEL_RECORD_BYTES, MAX_DUEL_RECORD_DEPTH)
        .map_err(|e| ReplayError::Codec(e.to_string()))?;
    let rec: PublicRecord =
        serde_json::from_value(val).map_err(|e| ReplayError::Codec(e.to_string()))?;
    if rec.header.format != DUEL_PUBLIC_FORMAT {
        return Err(ReplayError::FormatMismatch {
            expected: DUEL_PUBLIC_FORMAT,
            got: rec.header.format,
        });
    }
    Ok(rec)
}
