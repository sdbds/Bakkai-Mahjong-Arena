//! Transport-Agnostic Symmetric Quorum P2P Table Protocol & Local Multi-Node Harness
//! (`Option 1: Pure Zero-Server`):
//! - Zero host rule authority: every peer runs identical deterministic Mahjong rules &
//!   FIPS 204 `ML-DSA-87` post-quantum quorum checks over length-prefixed `SHA-384` board digests
//! - Strict per-node key isolation: each [`P2pPeerNode`] (defined in [`crate::peer_node`]) holds
//!   exclusively its own `ML-DSA-87` signing key, `ML-KEM-1024` decapsulation key, `MentalDeckPeer`
//!   ephemeral scalars/shares, and private `own_hand_slots`. Production multi-host deployments
//!   instantiate one `P2pPeerNode` per process and transport the authenticated wire message types
//!   exported from this module over the network.
//! - [`P2pMatchSession`] is a thin, zero-private-key in-process router/harness hosting distinct
//!   `P2pPeerNode` endpoints in memory for testing, Python SDK calls, and local replay simulation.
//! - Confidential peer-to-peer share delivery via sender-authenticated `ML-KEM-1024 + AES-256-GCM +
//!   ML-DSA-87` envelopes ([`SignedPqSealedEnvelope`]) and receiver-acknowledged commitment digests
//!   ([`EscrowCommitmentBroadcast`], [`ReshareCommitmentBroadcast`], [`CommitmentBroadcastAck`]).
//! - Host / multi-peer disconnect continuation (`4 -> 3 -> 2` cryptographic threshold + proactive reshare)
//! - Network partition split-brain guard (`2 vs 2` pauses cleanly when `< quorum_threshold`)
//! - `Option 1` (`2 -> 1` Single-Survivor Unrated Fallback): lone remaining human preserves public
//!   table & own hand, locally reshuffles only unrevealed tiles inside its own `P2pPeerNode`,
//!   finishes seamlessly with 3 AI bots, and stamps `.bkr` metadata.
//! - Cryptographic anti-cheat (`TileSlotProof` discard/win verification, duplicate/length proof
//!   rejection before curve work, non-framing invalid signature handling, Post-Kyoku Riichi/Tenpai
//!   audit across all riichi seats, and Stage A `common_lock` reveal attribution).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use arena_lut::evaluator::{HandEvaluator, HandEvaluator3P};
use arena_lut::rule::GameRule;
use arena_lut::score::calculate_score_with_options;
use arena_lut::types::{Conditions, Meld, MeldType, Wind};
use arena_replay::{
    BkrDocument, BkrKyoku, BkrRecorderConfig, BkrStatus, KyokuSettlement, SettlementDraw,
    SettlementWin,
};
use arena_rules::bitpack::{
    DrawReason, EventOpcode, EventWord32, MeldPack32, YakuMask64, pack_winning_decomp,
};
use arena_rules::mahjax_lut::{encode34, luts};
use rand::CryptoRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha384};

pub use crate::crypto::SignedPqSealedEnvelope;
use crate::crypto::{
    MAX_WIRE_DECK_SLOTS, MAX_WIRE_DETAIL_LEN, MAX_WIRE_MATCH_ID_LEN,
    MAX_WIRE_OFFENDING_PAYLOAD_BYTES, MAX_WIRE_VOTES, MlDsa87Keypair, MlDsa87PublicKey, MlDsa87Sig,
    MlKem1024EncapsKey, MlKem1024Keypair, P2P_CRYPTO_SUITE, P384PointBytes, P384ScalarBytes,
    StateHash, deserialize_bounded_bytes, deserialize_bounded_string, deserialize_bounded_vec,
    is_valid_tile_for_players, ml_dsa87_verify, serialize_var_bytes, sha384_digest,
};
use crate::mental_deck::{
    MentalDeckError, TileSlotProof, canonical_tile_ids, initial_basis_deck,
    verify_stage_a_transition, verify_tile_slot_proof_for_players,
};
pub use crate::peer_node::{P2pPeerNode, StagedKyokuDeck, StagedLocalWall, StagedReshare};
use crate::peer_node::{ReshareDigestKey, is_duplicate_slash};

/// Upper bound on stored [`SlashEvidence`] records per node/session to prevent unbounded memory growth.
pub const MAX_SLASH_LOG: usize = 256;

/// Defensive upper bound on `concealed_proofs` accepted for signature inspection on `Tsumo`.
const MAX_CONCEALED_PROOFS: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum P2pIntegrityMode {
    /// $\ge 2$ online human peers enforced cryptographic mental-deck & quorum signatures throughout.
    CryptographicQuorumVerified,
    /// Dropped to 1 lone surviving human (`2 -> 1` Option 1 fallback); finished locally as unrated practice.
    SingleSurvivorUnrated,
}

impl P2pIntegrityMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CryptographicQuorumVerified => "cryptographic_quorum_verified",
            Self::SingleSurvivorUnrated => "single_survivor_unrated",
        }
    }

    const fn as_tag(self) -> u8 {
        match self {
            Self::CryptographicQuorumVerified => 0,
            Self::SingleSurvivorUnrated => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeatRole {
    OnlineHuman,
    DisconnectedBotTakeover,
    InitialBot,
}

impl SeatRole {
    const fn as_tag(self) -> u8 {
        match self {
            Self::OnlineHuman => 0,
            Self::DisconnectedBotTakeover => 1,
            Self::InitialBot => 2,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeatIdentity {
    pub seat: u8,
    pub steam_id64: u64,
    pub is_initial_human: bool,
    pub ml_dsa_pubkey: MlDsa87PublicKey,
    pub ml_kem_encaps_key: MlKem1024EncapsKey,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CheatKind {
    InvalidSignature,
    UnownedSlotSpend,
    DoubleSpentSlot,
    InvalidTileOpening,
    TsumogiriFlagMismatch,
    RiichiLockedWrongDiscard,
    IllegalMeldTiles,
    IllegalWinClaim,
    IllegalConcealedRiichi,
    IllegalTenpaiClaim,
    EscrowProtocolFault,
}

/// Cryptographically verifiable evidence of an authenticated protocol or rule violation by `culprit_seat`.
/// Witness `ML-DSA-87` signatures bind `match_id`, `epoch`, `revision`, `culprit_seat`, `kind`,
/// `detail`, and `offending_payload`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlashEvidence {
    #[serde(deserialize_with = "deserialize_bounded_string::<MAX_WIRE_MATCH_ID_LEN, _>")]
    pub match_id: String,
    pub epoch: u32,
    pub revision: u32,
    pub culprit_seat: u8,
    pub kind: CheatKind,
    #[serde(deserialize_with = "deserialize_bounded_string::<MAX_WIRE_DETAIL_LEN, _>")]
    pub detail: String,
    /// Canonical length-bound offending message bytes signed by `culprit_seat` (or audit transcript).
    #[serde(
        default,
        serialize_with = "serialize_var_bytes",
        deserialize_with = "deserialize_bounded_bytes::<MAX_WIRE_OFFENDING_PAYLOAD_BYTES, _>"
    )]
    pub offending_payload: Vec<u8>,
    /// `(witness_seat, ml_dsa_87_signature)` over canonical slash signing transcript.
    #[serde(deserialize_with = "deserialize_bounded_vec::<(u8, MlDsa87Sig), MAX_WIRE_VOTES, _>")]
    pub witness_signatures: Vec<(u8, MlDsa87Sig)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum P2pError {
    QuorumNotMet {
        have: usize,
        need: usize,
    },
    StaleEpoch {
        got: u32,
        current: u32,
    },
    StaleRevision {
        got: u32,
        current: u32,
    },
    SeatNotActive {
        seat: u8,
    },
    /// Inbound message failed `ML-DSA-87` authentication; rejected cleanly without slashing `seat`.
    InvalidSignature {
        seat: u8,
        reason: &'static str,
    },
    MentalDeck(MentalDeckError),
    CheatDetected(SlashEvidence),
    InvalidTransition(&'static str),
}

/// Quorum signature over `(match_id, epoch, revision, state_hash)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuorumVote {
    pub voter_seat: u8,
    pub epoch: u32,
    pub revision: u32,
    pub state_hash: StateHash,
    pub signature: MlDsa87Sig,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuorumCertificate {
    pub epoch: u32,
    pub revision: u32,
    pub state_hash: StateHash,
    #[serde(deserialize_with = "deserialize_bounded_vec::<QuorumVote, MAX_WIRE_VOTES, _>")]
    pub votes: Vec<QuorumVote>,
}

/// Quorum-signed epoch transition marking a newly offline seat as disconnected bot-takeover.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochChangeCert {
    pub new_epoch: u32,
    pub at_revision: u32,
    pub offline_seats_mask: u8,
    pub threshold_after: u8,
    #[serde(deserialize_with = "deserialize_bounded_vec::<(u8, MlDsa87Sig), MAX_WIRE_VOTES, _>")]
    pub votes: Vec<(u8, MlDsa87Sig)>,
}

/// Protocol phase discriminator embedded inside [`CommitmentBroadcastAck`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CommitmentPhase {
    StageBEscrow = 0,
    ProactiveReshare = 1,
}

/// Sender-signed Stage A permutation and common-lock transition committing to `Q_common` and
/// `in_deck_digest` prior to Stage B, bound to `(match_id, epoch, kyoku_index)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageAShuffleMsg {
    #[serde(deserialize_with = "deserialize_bounded_string::<MAX_WIRE_MATCH_ID_LEN, _>")]
    pub match_id: String,
    pub epoch: u32,
    pub kyoku_index: u32,
    pub sender_seat: u8,
    pub in_deck_digest: StateHash,
    pub common_lock_commit: P384PointBytes,
    #[serde(
        deserialize_with = "deserialize_bounded_vec::<P384PointBytes, MAX_WIRE_DECK_SLOTS, _>"
    )]
    pub out_deck: Vec<P384PointBytes>,
    pub signature: MlDsa87Sig,
}

/// Stage B sender-signed commitment digest broadcast pinning `match_id`, `epoch`, `kyoku_index`,
/// `owner_seat`, `threshold`, `common_lock_commit`, Stage B input/output decks, and every
/// `slot_commits[slot][0..t]`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EscrowCommitmentBroadcast {
    #[serde(deserialize_with = "deserialize_bounded_string::<MAX_WIRE_MATCH_ID_LEN, _>")]
    pub match_id: String,
    pub epoch: u32,
    pub kyoku_index: u32,
    pub owner_seat: u8,
    pub threshold: u8,
    pub common_lock_commit: P384PointBytes,
    pub commitment_digest: StateHash,
    pub signature: MlDsa87Sig,
}

/// Sender-signed proactive reshare digest broadcast pinning `match_id`, `epoch`, `kyoku_index`,
/// `offline_seat`, `sender_seat`, `new_threshold`, `quorum_seats`, `unopened_slots`, and all
/// `sub_commits[0..new_threshold]`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReshareCommitmentBroadcast {
    #[serde(deserialize_with = "deserialize_bounded_string::<MAX_WIRE_MATCH_ID_LEN, _>")]
    pub match_id: String,
    pub epoch: u32,
    pub kyoku_index: u32,
    pub offline_seat: u8,
    pub sender_seat: u8,
    pub new_threshold: u8,
    #[serde(deserialize_with = "deserialize_bounded_vec::<u8, MAX_WIRE_VOTES, _>")]
    pub quorum_seats: Vec<u8>,
    #[serde(deserialize_with = "deserialize_bounded_vec::<u16, MAX_WIRE_DECK_SLOTS, _>")]
    pub unopened_slots: Vec<u16>,
    pub commitment_digest: StateHash,
    pub signature: MlDsa87Sig,
}

/// Receiver-signed echo confirming the exact broadcast commitment digest observed by `acker_seat`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitmentBroadcastAck {
    pub phase: CommitmentPhase,
    #[serde(deserialize_with = "deserialize_bounded_string::<MAX_WIRE_MATCH_ID_LEN, _>")]
    pub match_id: String,
    pub epoch: u32,
    pub kyoku_index: u32,
    pub owner_seat: u8,
    pub sender_seat: u8,
    pub acker_seat: u8,
    pub commitment_digest: StateHash,
    pub signature: MlDsa87Sig,
}

/// Discriminator identifying whether a slot share wire message carries a direct online unlock
/// scalar or an offline seat's Feldman-verified Shamir share.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnlockShareKind {
    DirectUnlock,
    OfflineShamirShare { x_coord: u8 },
}

/// Authenticated encrypted unlock share message addressed strictly to `recipient_seat` for private draws.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotUnlockShareMsg {
    #[serde(deserialize_with = "deserialize_bounded_string::<MAX_WIRE_MATCH_ID_LEN, _>")]
    pub match_id: String,
    pub epoch: u32,
    pub kyoku_index: u32,
    pub slot: u8,
    pub target_human_seat: u8,
    pub sender_seat: u8,
    pub recipient_seat: u8,
    pub kind: UnlockShareKind,
    pub sealed: SignedPqSealedEnvelope,
}

/// Sender-signed plaintext unlock share message for public slot openings (dora, ura-dora,
/// quorum-driven bot turns, and post-kyoku audits).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicSlotShareMsg {
    #[serde(deserialize_with = "deserialize_bounded_string::<MAX_WIRE_MATCH_ID_LEN, _>")]
    pub match_id: String,
    pub epoch: u32,
    pub kyoku_index: u32,
    pub slot: u8,
    pub target_human_seat: u8,
    pub sender_seat: u8,
    pub kind: UnlockShareKind,
    pub scalar: P384ScalarBytes,
    pub signature: MlDsa87Sig,
}

/// Sender-signed reveal of a peer's Stage A `common_lock` scalar at kyoku end so bijection
/// mismatches can be attributed to the exact cheating seat.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommonLockRevealMsg {
    #[serde(deserialize_with = "deserialize_bounded_string::<MAX_WIRE_MATCH_ID_LEN, _>")]
    pub match_id: String,
    pub epoch: u32,
    pub kyoku_index: u32,
    pub seat: u8,
    pub common_lock: P384ScalarBytes,
    pub signature: MlDsa87Sig,
}

/// Quorum-signed approval witness authorizing a deterministic action for a non-human seat
/// (`InitialBot` or `DisconnectedBotTakeover`) so bot turns never bypass `ML-DSA-87` verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BotTurnApproval {
    #[serde(deserialize_with = "deserialize_bounded_string::<MAX_WIRE_MATCH_ID_LEN, _>")]
    pub match_id: String,
    pub epoch: u32,
    pub revision: u32,
    pub bot_seat: u8,
    pub action_digest: StateHash,
    #[serde(deserialize_with = "deserialize_bounded_vec::<(u8, MlDsa87Sig), MAX_WIRE_VOTES, _>")]
    pub votes: Vec<(u8, MlDsa87Sig)>,
}

/// Action payload broadcast by an acting/responding seat with cryptographic `TileSlotProof`s.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerifiedSeatAction {
    Discard {
        seat: u8,
        proof: TileSlotProof,
        tsumogiri: bool,
        declare_riichi: bool,
        signature: MlDsa87Sig,
    },
    Pon {
        seat: u8,
        consume_proofs: [TileSlotProof; 2],
        signature: MlDsa87Sig,
    },
    Chi {
        seat: u8,
        consume_proofs: [TileSlotProof; 2],
        signature: MlDsa87Sig,
    },
    Tsumo {
        seat: u8,
        #[serde(
            deserialize_with = "deserialize_bounded_vec::<TileSlotProof, MAX_CONCEALED_PROOFS, _>"
        )]
        concealed_proofs: Vec<TileSlotProof>,
        signature: MlDsa87Sig,
    },
    Ron {
        seat: u8,
        #[serde(
            deserialize_with = "deserialize_bounded_vec::<TileSlotProof, MAX_CONCEALED_PROOFS, _>"
        )]
        concealed_proofs: Vec<TileSlotProof>,
        signature: MlDsa87Sig,
    },
    Pass {
        seat: u8,
        signature: MlDsa87Sig,
    },
    /// Deterministic action for a bot-controlled seat endorsed by `>= required_quorum` online humans.
    BotAction {
        action: Box<VerifiedSeatAction>,
        approval: BotTurnApproval,
    },
}

/// Majority quorum required for `online_humans` under Option 1:
/// `4 -> 3`, `3 -> 2`, `2 -> 2`, `1 -> 1 (SingleSurvivorUnrated)`.
#[inline]
pub const fn required_quorum(online_humans: usize) -> usize {
    match online_humans {
        4 => 3,
        3 => 2,
        2 => 2,
        1 => 1,
        _ => 0,
    }
}

fn push_len_prefixed(buf: &mut Vec<u8>, data: &[u8]) {
    buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
    buf.extend_from_slice(data);
}

fn push_unlock_kind(buf: &mut Vec<u8>, kind: UnlockShareKind) {
    match kind {
        UnlockShareKind::DirectUnlock => {
            buf.push(0);
            buf.push(0);
        }
        UnlockShareKind::OfflineShamirShare { x_coord } => {
            buf.push(1);
            buf.push(x_coord);
        }
    }
}

pub(crate) fn vote_signing_payload(
    match_id: &str,
    epoch: u32,
    revision: u32,
    state_hash: &StateHash,
) -> Vec<u8> {
    let mut v = Vec::with_capacity(96 + match_id.len());
    v.extend_from_slice(b"Bakkai-P2P-QC-v3-mldsa87:");
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&epoch.to_le_bytes());
    v.extend_from_slice(&revision.to_le_bytes());
    v.extend_from_slice(state_hash.as_bytes());
    v
}

pub(crate) fn epoch_signing_payload(
    match_id: &str,
    new_epoch: u32,
    at_revision: u32,
    offline_mask: u8,
    threshold_after: u8,
) -> Vec<u8> {
    let mut v = Vec::with_capacity(64 + match_id.len());
    v.extend_from_slice(b"Bakkai-P2P-EPOCH-v3-mldsa87:");
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&new_epoch.to_le_bytes());
    v.extend_from_slice(&at_revision.to_le_bytes());
    v.push(offline_mask);
    v.push(threshold_after);
    v
}

pub(crate) fn discard_signing_payload(
    match_id: &str,
    epoch: u32,
    revision: u32,
    seat: u8,
    proof: &TileSlotProof,
    tsumogiri: bool,
    declare_riichi: bool,
) -> Vec<u8> {
    let mut v = Vec::with_capacity(112 + match_id.len());
    v.extend_from_slice(b"Bakkai-P2P-DISCARD-v3-mldsa87:");
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&epoch.to_le_bytes());
    v.extend_from_slice(&revision.to_le_bytes());
    v.extend_from_slice(&[
        seat,
        proof.slot,
        proof.tid,
        u8::from(tsumogiri),
        u8::from(declare_riichi),
    ]);
    v.extend_from_slice(proof.combined_unlock_scalar.as_bytes());
    v
}

pub(crate) fn tsumo_signing_payload(
    match_id: &str,
    epoch: u32,
    revision: u32,
    seat: u8,
    win_proof: &TileSlotProof,
    concealed_proofs: &[TileSlotProof],
) -> Vec<u8> {
    let mut sorted = concealed_proofs.to_vec();
    sorted.sort_by_key(|p| (p.slot, p.tid));
    let mut v = Vec::with_capacity(112 + match_id.len() + sorted.len() * 50);
    v.extend_from_slice(b"Bakkai-P2P-TSUMO-v3-mldsa87:");
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&epoch.to_le_bytes());
    v.extend_from_slice(&revision.to_le_bytes());
    v.extend_from_slice(&[seat, win_proof.slot, win_proof.tid]);
    v.extend_from_slice(win_proof.combined_unlock_scalar.as_bytes());
    v.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
    for p in &sorted {
        v.push(p.slot);
        v.push(p.tid);
        v.extend_from_slice(p.combined_unlock_scalar.as_bytes());
    }
    v
}

pub(crate) fn canonical_bot_action_payload(
    match_id: &str,
    epoch: u32,
    revision: u32,
    action: &VerifiedSeatAction,
) -> Result<(u8, Vec<u8>), P2pError> {
    match action {
        VerifiedSeatAction::Discard {
            seat,
            proof,
            tsumogiri,
            declare_riichi,
            ..
        } => {
            let mut v = Vec::with_capacity(112 + match_id.len());
            v.extend_from_slice(b"Bakkai-P2P-BOT-DISCARD-v1:");
            push_len_prefixed(&mut v, match_id.as_bytes());
            v.extend_from_slice(&epoch.to_le_bytes());
            v.extend_from_slice(&revision.to_le_bytes());
            v.extend_from_slice(&[
                *seat,
                proof.slot,
                proof.tid,
                u8::from(*tsumogiri),
                u8::from(*declare_riichi),
            ]);
            v.extend_from_slice(proof.combined_unlock_scalar.as_bytes());
            Ok((*seat, v))
        }
        VerifiedSeatAction::Tsumo {
            seat,
            concealed_proofs,
            ..
        } => {
            if concealed_proofs.len() > MAX_CONCEALED_PROOFS {
                return Err(P2pError::InvalidTransition(
                    "concealed_proofs exceeds maximum length",
                ));
            }
            let mut sorted: Vec<&TileSlotProof> = concealed_proofs.iter().collect();
            sorted.sort_by_key(|p| (p.slot, p.tid));
            let mut v = Vec::with_capacity(64 + match_id.len() + sorted.len() * 50);
            v.extend_from_slice(b"Bakkai-P2P-BOT-TSUMO-v1:");
            push_len_prefixed(&mut v, match_id.as_bytes());
            v.extend_from_slice(&epoch.to_le_bytes());
            v.extend_from_slice(&revision.to_le_bytes());
            v.push(*seat);
            v.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
            for p in sorted {
                v.push(p.slot);
                v.push(p.tid);
                v.extend_from_slice(p.combined_unlock_scalar.as_bytes());
            }
            Ok((*seat, v))
        }
        _ => Err(P2pError::InvalidTransition(
            "unsupported bot action variant for quorum approval",
        )),
    }
}

pub(crate) fn bot_approval_signing_payload(
    match_id: &str,
    epoch: u32,
    revision: u32,
    bot_seat: u8,
    action_digest: &StateHash,
) -> Vec<u8> {
    let mut v = Vec::with_capacity(96 + match_id.len());
    v.extend_from_slice(b"Bakkai-P2P-BOT-APPROVAL-v1-mldsa87:");
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&epoch.to_le_bytes());
    v.extend_from_slice(&revision.to_le_bytes());
    v.push(bot_seat);
    v.extend_from_slice(action_digest.as_bytes());
    v
}

pub(crate) fn slash_signing_payload(
    match_id: &str,
    epoch: u32,
    revision: u32,
    culprit: u8,
    kind: CheatKind,
    detail: &str,
    offending_payload: &[u8],
) -> Vec<u8> {
    let mut v = Vec::with_capacity(64 + match_id.len() + detail.len() + offending_payload.len());
    v.extend_from_slice(b"Bakkai-P2P-SLASH-v4-mldsa87:");
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&epoch.to_le_bytes());
    v.extend_from_slice(&revision.to_le_bytes());
    v.push(culprit);
    v.push(kind as u8);
    push_len_prefixed(&mut v, detail.as_bytes());
    push_len_prefixed(&mut v, offending_payload);
    v
}

pub(crate) fn stage_a_signing_payload(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    sender_seat: u8,
    in_deck_digest: &StateHash,
    common_lock_commit: &P384PointBytes,
    out_deck: &[P384PointBytes],
) -> Vec<u8> {
    let mut v = Vec::with_capacity(148 + match_id.len() + out_deck.len() * 49);
    v.extend_from_slice(b"Bakkai-P2P-STAGE-A-v2-mldsa87:");
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&epoch.to_le_bytes());
    v.extend_from_slice(&kyoku_index.to_le_bytes());
    v.push(sender_seat);
    v.extend_from_slice(in_deck_digest.as_bytes());
    v.extend_from_slice(common_lock_commit.as_bytes());
    v.extend_from_slice(&(out_deck.len() as u32).to_le_bytes());
    for pt in out_deck {
        v.extend_from_slice(pt.as_bytes());
    }
    v
}

pub(crate) fn escrow_broadcast_signing_payload(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    owner_seat: u8,
    threshold: u8,
    common_lock_commit: &P384PointBytes,
    commitment_digest: &StateHash,
) -> Vec<u8> {
    let mut v = Vec::with_capacity(148 + match_id.len());
    v.extend_from_slice(b"Bakkai-P2P-ESCROW-BCAST-v2-mldsa87:");
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&epoch.to_le_bytes());
    v.extend_from_slice(&kyoku_index.to_le_bytes());
    v.extend_from_slice(&[owner_seat, threshold]);
    v.extend_from_slice(common_lock_commit.as_bytes());
    v.extend_from_slice(commitment_digest.as_bytes());
    v
}

#[expect(
    clippy::too_many_arguments,
    reason = "The reshare transcript binds the seat set, slot list and digest separately."
)]
pub(crate) fn reshare_broadcast_signing_payload(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    offline_seat: u8,
    sender_seat: u8,
    new_threshold: u8,
    quorum_seats: &[u8],
    unopened_slots: &[u16],
    commitment_digest: &StateHash,
) -> Vec<u8> {
    let mut v =
        Vec::with_capacity(112 + match_id.len() + quorum_seats.len() + unopened_slots.len() * 2);
    v.extend_from_slice(b"Bakkai-P2P-RESHARE-BCAST-v1-mldsa87:");
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&epoch.to_le_bytes());
    v.extend_from_slice(&kyoku_index.to_le_bytes());
    v.extend_from_slice(&[offline_seat, sender_seat, new_threshold]);
    push_len_prefixed(&mut v, quorum_seats);
    v.extend_from_slice(&(unopened_slots.len() as u32).to_le_bytes());
    for &sl in unopened_slots {
        v.extend_from_slice(&sl.to_le_bytes());
    }
    v.extend_from_slice(commitment_digest.as_bytes());
    v
}

#[expect(
    clippy::too_many_arguments,
    reason = "The signed acknowledgement distinguishes owner, sender and acknowledger."
)]
pub(crate) fn commitment_ack_signing_payload(
    phase: CommitmentPhase,
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    owner_seat: u8,
    sender_seat: u8,
    acker_seat: u8,
    commitment_digest: &StateHash,
) -> Vec<u8> {
    let mut v = Vec::with_capacity(96 + match_id.len());
    v.extend_from_slice(b"Bakkai-P2P-COMMIT-ACK-v1-mldsa87:");
    v.push(phase as u8);
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&epoch.to_le_bytes());
    v.extend_from_slice(&kyoku_index.to_le_bytes());
    v.extend_from_slice(&[owner_seat, sender_seat, acker_seat]);
    v.extend_from_slice(commitment_digest.as_bytes());
    v
}

#[expect(
    clippy::too_many_arguments,
    reason = "Associated data must include the slot, target and both endpoints."
)]
pub(crate) fn private_unlock_share_aad(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    slot: u8,
    target_human_seat: u8,
    sender_seat: u8,
    recipient_seat: u8,
    kind: UnlockShareKind,
) -> Vec<u8> {
    let mut v = Vec::with_capacity(56 + match_id.len());
    v.extend_from_slice(b"Bakkai-P2P-PRIV-SLOT-SHARE-v1:");
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&epoch.to_le_bytes());
    v.extend_from_slice(&kyoku_index.to_le_bytes());
    v.extend_from_slice(&[slot, target_human_seat, sender_seat, recipient_seat]);
    push_unlock_kind(&mut v, kind);
    v
}

#[expect(
    clippy::too_many_arguments,
    reason = "Arguments follow the canonical public share transcript."
)]
pub(crate) fn public_slot_share_signing_payload(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    slot: u8,
    target_human_seat: u8,
    sender_seat: u8,
    kind: UnlockShareKind,
    scalar: &P384ScalarBytes,
) -> Vec<u8> {
    let mut v = Vec::with_capacity(112 + match_id.len());
    v.extend_from_slice(b"Bakkai-P2P-PUB-SLOT-SHARE-v1-mldsa87:");
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&epoch.to_le_bytes());
    v.extend_from_slice(&kyoku_index.to_le_bytes());
    v.extend_from_slice(&[slot, target_human_seat, sender_seat]);
    push_unlock_kind(&mut v, kind);
    v.extend_from_slice(scalar.as_bytes());
    v
}

pub(crate) fn common_lock_reveal_signing_payload(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    seat: u8,
    common_lock: &P384ScalarBytes,
) -> Vec<u8> {
    let mut v = Vec::with_capacity(100 + match_id.len());
    v.extend_from_slice(b"Bakkai-P2P-COMMON-LOCK-REVEAL-v2-mldsa87:");
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&epoch.to_le_bytes());
    v.extend_from_slice(&kyoku_index.to_le_bytes());
    v.push(seat);
    v.extend_from_slice(common_lock.as_bytes());
    v
}

// --- Standalone Inbound Wire Verifiers ---

fn identity_for_seat(identities: &[SeatIdentity], seat: u8) -> Option<&SeatIdentity> {
    identities.get(seat as usize).filter(|id| id.seat == seat)
}

/// Independently verify an inbound [`QuorumCertificate`] against expected `(epoch, revision, state_hash)`
/// and the active online human seats in `roles`.
pub fn verify_quorum_certificate(
    match_id: &str,
    identities: &[SeatIdentity],
    roles: &[SeatRole],
    expected_epoch: u32,
    expected_revision: u32,
    expected_state_hash: &StateHash,
    cert: &QuorumCertificate,
) -> Result<(), P2pError> {
    if roles.len() > 4 {
        return Err(P2pError::InvalidTransition(
            "invalid table size in quorum certificate verification",
        ));
    }
    if cert.votes.len() > roles.len() {
        return Err(P2pError::InvalidTransition(
            "quorum certificate vote count exceeds table size",
        ));
    }
    if cert.epoch != expected_epoch {
        return Err(P2pError::StaleEpoch {
            got: cert.epoch,
            current: expected_epoch,
        });
    }
    if cert.revision != expected_revision {
        return Err(P2pError::StaleRevision {
            got: cert.revision,
            current: expected_revision,
        });
    }
    if cert.state_hash != *expected_state_hash {
        return Err(P2pError::InvalidTransition(
            "quorum certificate state_hash mismatch",
        ));
    }
    let online_count = roles
        .iter()
        .filter(|&&r| r == SeatRole::OnlineHuman)
        .count();
    let need = required_quorum(online_count);
    if online_count == 0 || need == 0 || online_count < need {
        return Err(P2pError::QuorumNotMet {
            have: online_count,
            need: need.max(1),
        });
    }
    let payload = vote_signing_payload(match_id, cert.epoch, cert.revision, &cert.state_hash);
    let mut seen = HashSet::with_capacity(cert.votes.len());
    for vote in &cert.votes {
        if vote.epoch != cert.epoch
            || vote.revision != cert.revision
            || vote.state_hash != cert.state_hash
        {
            return Err(P2pError::InvalidTransition(
                "quorum vote envelope does not match certificate header",
            ));
        }
        if roles.get(vote.voter_seat as usize) != Some(&SeatRole::OnlineHuman) {
            return Err(P2pError::InvalidSignature {
                seat: vote.voter_seat,
                reason: "quorum voter is not an online human seat",
            });
        }
        if seen.contains(&vote.voter_seat) {
            return Err(P2pError::InvalidTransition(
                "duplicate voter in quorum certificate",
            ));
        }
        let id =
            identity_for_seat(identities, vote.voter_seat).ok_or(P2pError::InvalidSignature {
                seat: vote.voter_seat,
                reason: "unknown quorum voter identity",
            })?;
        if !ml_dsa87_verify(&id.ml_dsa_pubkey, &payload, &vote.signature) {
            return Err(P2pError::InvalidSignature {
                seat: vote.voter_seat,
                reason: "invalid ML-DSA-87 quorum vote signature",
            });
        }
        seen.insert(vote.voter_seat);
    }
    if seen.len() < need {
        return Err(P2pError::QuorumNotMet {
            have: seen.len(),
            need,
        });
    }
    Ok(())
}

/// Independently verify an inbound [`EpochChangeCert`] transitioning `crashed_seat` from
/// [`SeatRole::OnlineHuman`] to [`SeatRole::DisconnectedBotTakeover`].
pub fn verify_epoch_change_cert(
    match_id: &str,
    identities: &[SeatIdentity],
    roles_before: &[SeatRole],
    current_epoch: u32,
    current_revision: u32,
    crashed_seat: u8,
    cert: &EpochChangeCert,
) -> Result<(), P2pError> {
    if !matches!(roles_before.len(), 3 | 4) || identities.len() != roles_before.len() {
        return Err(P2pError::InvalidTransition(
            "invalid table size in epoch change certificate verification",
        ));
    }
    if cert.votes.len() > roles_before.len() {
        return Err(P2pError::InvalidTransition(
            "epoch change certificate vote count exceeds table size",
        ));
    }
    if roles_before.get(crashed_seat as usize) != Some(&SeatRole::OnlineHuman) {
        return Err(P2pError::InvalidTransition(
            "crashed_seat is not an online human seat",
        ));
    }
    let expected_epoch = current_epoch
        .checked_add(1)
        .ok_or(P2pError::InvalidTransition("epoch counter overflow"))?;
    if cert.new_epoch != expected_epoch {
        return Err(P2pError::StaleEpoch {
            got: cert.new_epoch,
            current: current_epoch,
        });
    }
    if cert.at_revision != current_revision {
        return Err(P2pError::StaleRevision {
            got: cert.at_revision,
            current: current_revision,
        });
    }
    let online_before = roles_before
        .iter()
        .filter(|&&r| r == SeatRole::OnlineHuman)
        .count();
    let expected_threshold_after = required_quorum(online_before.saturating_sub(1)) as u8;
    let expected_offline_mask = roles_before.iter().enumerate().fold(0u8, |m, (i, &r)| {
        if r == SeatRole::DisconnectedBotTakeover || i == crashed_seat as usize {
            m | (1u8 << i)
        } else {
            m
        }
    });
    if cert.offline_seats_mask != expected_offline_mask
        || cert.threshold_after != expected_threshold_after
    {
        return Err(P2pError::InvalidTransition(
            "epoch change certificate mask or threshold mismatch",
        ));
    }
    let need_votes = if online_before >= 3 {
        required_quorum(online_before)
    } else {
        1
    };
    let payload = epoch_signing_payload(
        match_id,
        cert.new_epoch,
        cert.at_revision,
        cert.offline_seats_mask,
        cert.threshold_after,
    );
    let mut seen = HashSet::with_capacity(cert.votes.len());
    for (voter, sig) in &cert.votes {
        if *voter == crashed_seat
            || roles_before.get(*voter as usize) != Some(&SeatRole::OnlineHuman)
        {
            return Err(P2pError::InvalidSignature {
                seat: *voter,
                reason: "epoch change voter is ineligible",
            });
        }
        if seen.contains(voter) {
            return Err(P2pError::InvalidTransition(
                "duplicate voter in epoch change certificate",
            ));
        }
        let id = identity_for_seat(identities, *voter).ok_or(P2pError::InvalidSignature {
            seat: *voter,
            reason: "unknown epoch change voter identity",
        })?;
        if !ml_dsa87_verify(&id.ml_dsa_pubkey, &payload, sig) {
            return Err(P2pError::InvalidSignature {
                seat: *voter,
                reason: "invalid ML-DSA-87 epoch change vote signature",
            });
        }
        seen.insert(*voter);
    }
    if seen.len() < need_votes {
        return Err(P2pError::QuorumNotMet {
            have: seen.len(),
            need: need_votes,
        });
    }
    Ok(())
}

/// Independently verify witness `ML-DSA-87` signatures on [`SlashEvidence`] covering `detail`
/// and `offending_payload`.
pub fn verify_slash_evidence(
    expected_match_id: &str,
    identities: &[SeatIdentity],
    roles: &[SeatRole],
    ev: &SlashEvidence,
    min_witnesses: usize,
) -> Result<(), P2pError> {
    if roles.len() > 4 {
        return Err(P2pError::InvalidTransition(
            "invalid table size in slash evidence verification",
        ));
    }
    if ev.witness_signatures.len() > roles.len() {
        return Err(P2pError::InvalidTransition(
            "slash evidence witness count exceeds table size",
        ));
    }
    if expected_match_id.is_empty() || ev.match_id.is_empty() || ev.match_id != expected_match_id {
        return Err(P2pError::InvalidTransition(
            "slash evidence match_id mismatch",
        ));
    }
    if min_witnesses == 0 {
        return Err(P2pError::QuorumNotMet { have: 0, need: 1 });
    }
    let payload = slash_signing_payload(
        &ev.match_id,
        ev.epoch,
        ev.revision,
        ev.culprit_seat,
        ev.kind,
        &ev.detail,
        &ev.offending_payload,
    );
    let mut seen = HashSet::with_capacity(ev.witness_signatures.len());
    for (witness, sig) in &ev.witness_signatures {
        if *witness == ev.culprit_seat
            || roles.get(*witness as usize) != Some(&SeatRole::OnlineHuman)
        {
            return Err(P2pError::InvalidSignature {
                seat: *witness,
                reason: "slash witness is ineligible",
            });
        }
        if seen.contains(witness) {
            return Err(P2pError::InvalidTransition(
                "duplicate witness in slash evidence",
            ));
        }
        let id = identity_for_seat(identities, *witness).ok_or(P2pError::InvalidSignature {
            seat: *witness,
            reason: "unknown slash witness identity",
        })?;
        if !ml_dsa87_verify(&id.ml_dsa_pubkey, &payload, sig) {
            return Err(P2pError::InvalidSignature {
                seat: *witness,
                reason: "invalid ML-DSA-87 slash witness signature",
            });
        }
        seen.insert(*witness);
    }
    if seen.len() < min_witnesses {
        return Err(P2pError::QuorumNotMet {
            have: seen.len(),
            need: min_witnesses,
        });
    }
    Ok(())
}

/// Verify a quorum-signed [`BotTurnApproval`] endorsing a deterministic bot seat action.
pub fn verify_bot_turn_approval(
    match_id: &str,
    identities: &[SeatIdentity],
    roles: &[SeatRole],
    expected_epoch: u32,
    expected_revision: u32,
    action: &VerifiedSeatAction,
    approval: &BotTurnApproval,
) -> Result<(), P2pError> {
    if roles.len() > 4 {
        return Err(P2pError::InvalidTransition(
            "invalid table size in bot turn approval verification",
        ));
    }
    if approval.votes.len() > roles.len() {
        return Err(P2pError::InvalidTransition(
            "bot turn approval vote count exceeds table size",
        ));
    }
    let (bot_seat, canonical) =
        canonical_bot_action_payload(match_id, expected_epoch, expected_revision, action)?;
    match roles.get(bot_seat as usize) {
        Some(SeatRole::InitialBot | SeatRole::DisconnectedBotTakeover) => {}
        _ => {
            return Err(P2pError::InvalidTransition(
                "bot turn approval cannot authorize an online human seat",
            ));
        }
    }
    if approval.match_id != match_id || approval.bot_seat != bot_seat {
        return Err(P2pError::InvalidTransition(
            "bot turn approval target mismatch",
        ));
    }
    if approval.epoch != expected_epoch {
        return Err(P2pError::StaleEpoch {
            got: approval.epoch,
            current: expected_epoch,
        });
    }
    if approval.revision != expected_revision {
        return Err(P2pError::StaleRevision {
            got: approval.revision,
            current: expected_revision,
        });
    }
    let expected_digest = sha384_digest(&canonical);
    if approval.action_digest != expected_digest {
        return Err(P2pError::InvalidSignature {
            seat: bot_seat,
            reason: "bot turn approval action digest mismatch",
        });
    }
    let online_count = roles
        .iter()
        .filter(|&&r| r == SeatRole::OnlineHuman)
        .count();
    let need = required_quorum(online_count);
    if online_count == 0 || need == 0 || online_count < need {
        return Err(P2pError::QuorumNotMet {
            have: online_count,
            need: need.max(1),
        });
    }
    let payload = bot_approval_signing_payload(
        match_id,
        expected_epoch,
        expected_revision,
        bot_seat,
        &expected_digest,
    );
    let mut seen = HashSet::with_capacity(approval.votes.len());
    for (voter, sig) in &approval.votes {
        if roles.get(*voter as usize) != Some(&SeatRole::OnlineHuman) {
            return Err(P2pError::InvalidSignature {
                seat: *voter,
                reason: "bot turn approval voter is not an online human seat",
            });
        }
        if seen.contains(voter) {
            return Err(P2pError::InvalidTransition(
                "duplicate voter in bot turn approval",
            ));
        }
        let id = identity_for_seat(identities, *voter).ok_or(P2pError::InvalidSignature {
            seat: *voter,
            reason: "unknown bot turn approval voter identity",
        })?;
        if !ml_dsa87_verify(&id.ml_dsa_pubkey, &payload, sig) {
            return Err(P2pError::InvalidSignature {
                seat: *voter,
                reason: "invalid ML-DSA-87 signature on bot turn approval",
            });
        }
        seen.insert(*voter);
    }
    if seen.len() < need {
        return Err(P2pError::QuorumNotMet {
            have: seen.len(),
            need,
        });
    }
    Ok(())
}

/// Verify a sender-signed [`StageAShuffleMsg`] bound to `(match_id, expected_epoch, expected_kyoku_index)`.
pub fn verify_stage_a_shuffle_msg(
    match_id: &str,
    identities: &[SeatIdentity],
    expected_epoch: u32,
    expected_kyoku_index: u32,
    expected_sender_seat: u8,
    msg: &StageAShuffleMsg,
) -> Result<(), P2pError> {
    if msg.epoch != expected_epoch {
        return Err(P2pError::StaleEpoch {
            got: msg.epoch,
            current: expected_epoch,
        });
    }
    if msg.match_id != match_id
        || msg.kyoku_index != expected_kyoku_index
        || msg.sender_seat != expected_sender_seat
    {
        return Err(P2pError::InvalidTransition(
            "Stage A shuffle header mismatch",
        ));
    }
    let id =
        identity_for_seat(identities, expected_sender_seat).ok_or(P2pError::InvalidSignature {
            seat: expected_sender_seat,
            reason: "unknown Stage A sender identity",
        })?;
    let payload = stage_a_signing_payload(
        match_id,
        expected_epoch,
        expected_kyoku_index,
        expected_sender_seat,
        &msg.in_deck_digest,
        &msg.common_lock_commit,
        &msg.out_deck,
    );
    if !ml_dsa87_verify(&id.ml_dsa_pubkey, &payload, &msg.signature) {
        return Err(P2pError::InvalidSignature {
            seat: expected_sender_seat,
            reason: "invalid ML-DSA-87 signature on Stage A shuffle message",
        });
    }
    Ok(())
}

/// Verify a sender-signed Stage B [`EscrowCommitmentBroadcast`] bound to `(match_id, expected_epoch, expected_kyoku_index)`.
pub fn verify_escrow_commitment_broadcast(
    match_id: &str,
    identities: &[SeatIdentity],
    expected_epoch: u32,
    expected_kyoku_index: u32,
    expected_owner_seat: u8,
    broadcast: &EscrowCommitmentBroadcast,
) -> Result<(), P2pError> {
    if broadcast.epoch != expected_epoch {
        return Err(P2pError::StaleEpoch {
            got: broadcast.epoch,
            current: expected_epoch,
        });
    }
    if broadcast.match_id != match_id
        || broadcast.kyoku_index != expected_kyoku_index
        || broadcast.owner_seat != expected_owner_seat
    {
        return Err(P2pError::InvalidTransition(
            "escrow commitment broadcast header mismatch",
        ));
    }
    let id =
        identity_for_seat(identities, expected_owner_seat).ok_or(P2pError::InvalidSignature {
            seat: expected_owner_seat,
            reason: "unknown escrow broadcast owner identity",
        })?;
    let payload = escrow_broadcast_signing_payload(
        match_id,
        expected_epoch,
        expected_kyoku_index,
        expected_owner_seat,
        broadcast.threshold,
        &broadcast.common_lock_commit,
        &broadcast.commitment_digest,
    );
    if !ml_dsa87_verify(&id.ml_dsa_pubkey, &payload, &broadcast.signature) {
        return Err(P2pError::InvalidSignature {
            seat: expected_owner_seat,
            reason: "invalid ML-DSA-87 signature on escrow commitment broadcast",
        });
    }
    Ok(())
}

/// Verify a sender-signed [`ReshareCommitmentBroadcast`] against expected reshare parameters.
#[expect(
    clippy::too_many_arguments,
    reason = "Expected membership and slots come from local state, not the received broadcast."
)]
pub fn verify_reshare_commitment_broadcast(
    match_id: &str,
    identities: &[SeatIdentity],
    expected_epoch: u32,
    expected_kyoku_index: u32,
    expected_offline_seat: u8,
    expected_sender_seat: u8,
    expected_new_threshold: usize,
    expected_quorum_seats: &[u8],
    expected_unopened_slots: &[u16],
    broadcast: &ReshareCommitmentBroadcast,
) -> Result<(), P2pError> {
    if broadcast.match_id != match_id
        || broadcast.epoch != expected_epoch
        || broadcast.kyoku_index != expected_kyoku_index
        || broadcast.offline_seat != expected_offline_seat
        || broadcast.sender_seat != expected_sender_seat
        || broadcast.new_threshold as usize != expected_new_threshold
        || broadcast.quorum_seats != expected_quorum_seats
        || broadcast.unopened_slots != expected_unopened_slots
    {
        return Err(P2pError::MentalDeck(
            MentalDeckError::InvalidReshareBundle {
                culprit_seat: broadcast.sender_seat,
                slot: 0,
            },
        ));
    }
    let id =
        identity_for_seat(identities, expected_sender_seat).ok_or(P2pError::InvalidSignature {
            seat: expected_sender_seat,
            reason: "unknown reshare broadcast sender identity",
        })?;
    let payload = reshare_broadcast_signing_payload(
        match_id,
        expected_epoch,
        expected_kyoku_index,
        expected_offline_seat,
        expected_sender_seat,
        broadcast.new_threshold,
        &broadcast.quorum_seats,
        &broadcast.unopened_slots,
        &broadcast.commitment_digest,
    );
    if !ml_dsa87_verify(&id.ml_dsa_pubkey, &payload, &broadcast.signature) {
        return Err(P2pError::InvalidSignature {
            seat: expected_sender_seat,
            reason: "invalid ML-DSA-87 signature on reshare commitment broadcast",
        });
    }
    Ok(())
}

/// Verify a peer's signed [`CommitmentBroadcastAck`] echoing `expected_digest`.
#[expect(
    clippy::too_many_arguments,
    reason = "Keep expected identities and digest independent of the received acknowledgement."
)]
pub fn verify_commitment_broadcast_ack(
    phase: CommitmentPhase,
    match_id: &str,
    identities: &[SeatIdentity],
    expected_epoch: u32,
    expected_kyoku_index: u32,
    expected_owner_seat: u8,
    expected_sender_seat: u8,
    expected_digest: &StateHash,
    ack: &CommitmentBroadcastAck,
) -> Result<(), P2pError> {
    if ack.phase != phase
        || ack.match_id != match_id
        || ack.epoch != expected_epoch
        || ack.kyoku_index != expected_kyoku_index
        || ack.owner_seat != expected_owner_seat
        || ack.sender_seat != expected_sender_seat
    {
        return Err(P2pError::InvalidTransition(
            "commitment broadcast ACK header mismatch",
        ));
    }
    if ack.commitment_digest != *expected_digest {
        return Err(P2pError::MentalDeck(
            MentalDeckError::CommitmentEquivocation {
                owner_seat: expected_sender_seat,
            },
        ));
    }
    let id = identity_for_seat(identities, ack.acker_seat).ok_or(P2pError::InvalidSignature {
        seat: ack.acker_seat,
        reason: "unknown commitment ACK sender identity",
    })?;
    let payload = commitment_ack_signing_payload(
        phase,
        match_id,
        expected_epoch,
        expected_kyoku_index,
        expected_owner_seat,
        expected_sender_seat,
        ack.acker_seat,
        expected_digest,
    );
    if !ml_dsa87_verify(&id.ml_dsa_pubkey, &payload, &ack.signature) {
        return Err(P2pError::InvalidSignature {
            seat: ack.acker_seat,
            reason: "invalid ML-DSA-87 signature on commitment broadcast ACK",
        });
    }
    Ok(())
}

/// Verify a sender-signed [`PublicSlotShareMsg`] for `expected_slot`.
pub fn verify_public_slot_share_msg(
    match_id: &str,
    identities: &[SeatIdentity],
    roles: &[SeatRole],
    expected_epoch: u32,
    expected_kyoku_index: u32,
    expected_slot: u8,
    msg: &PublicSlotShareMsg,
) -> Result<(), P2pError> {
    if msg.match_id != match_id {
        return Err(P2pError::InvalidTransition(
            "public slot share match_id mismatch",
        ));
    }
    if msg.epoch != expected_epoch {
        return Err(P2pError::StaleEpoch {
            got: msg.epoch,
            current: expected_epoch,
        });
    }
    if roles.len() > 4
        || msg.kyoku_index != expected_kyoku_index
        || msg.slot != expected_slot
        || roles.get(msg.sender_seat as usize) != Some(&SeatRole::OnlineHuman)
    {
        return Err(P2pError::InvalidTransition(
            "public slot share header or sender role invalid",
        ));
    }
    match msg.kind {
        UnlockShareKind::DirectUnlock => {
            if msg.sender_seat != msg.target_human_seat {
                return Err(P2pError::InvalidTransition(
                    "direct public share sender must match target human seat",
                ));
            }
        }
        UnlockShareKind::OfflineShamirShare { x_coord } => {
            if roles.get(msg.target_human_seat as usize) != Some(&SeatRole::DisconnectedBotTakeover)
                || msg.sender_seat.checked_add(1) != Some(x_coord)
            {
                return Err(P2pError::InvalidTransition(
                    "invalid offline Shamir public share metadata",
                ));
            }
        }
    }
    let id = identity_for_seat(identities, msg.sender_seat).ok_or(P2pError::InvalidSignature {
        seat: msg.sender_seat,
        reason: "unknown public slot share sender identity",
    })?;
    let payload = public_slot_share_signing_payload(
        match_id,
        expected_epoch,
        expected_kyoku_index,
        expected_slot,
        msg.target_human_seat,
        msg.sender_seat,
        msg.kind,
        &msg.scalar,
    );
    if !ml_dsa87_verify(&id.ml_dsa_pubkey, &payload, &msg.signature) {
        return Err(P2pError::InvalidSignature {
            seat: msg.sender_seat,
            reason: "invalid ML-DSA-87 signature on public slot share",
        });
    }
    Ok(())
}

/// Verify a sender-signed [`CommonLockRevealMsg`] bound to `(match_id, expected_epoch, expected_kyoku_index)`.
pub fn verify_common_lock_reveal_msg(
    match_id: &str,
    identities: &[SeatIdentity],
    expected_epoch: u32,
    expected_kyoku_index: u32,
    expected_seat: u8,
    msg: &CommonLockRevealMsg,
) -> Result<(), P2pError> {
    if msg.epoch != expected_epoch {
        return Err(P2pError::StaleEpoch {
            got: msg.epoch,
            current: expected_epoch,
        });
    }
    if msg.match_id != match_id
        || msg.kyoku_index != expected_kyoku_index
        || msg.seat != expected_seat
    {
        return Err(P2pError::InvalidTransition(
            "common lock reveal header mismatch",
        ));
    }
    let id = identity_for_seat(identities, expected_seat).ok_or(P2pError::InvalidSignature {
        seat: expected_seat,
        reason: "unknown common lock reveal sender identity",
    })?;
    let payload = common_lock_reveal_signing_payload(
        match_id,
        expected_epoch,
        expected_kyoku_index,
        expected_seat,
        &msg.common_lock,
    );
    if !ml_dsa87_verify(&id.ml_dsa_pubkey, &payload, &msg.signature) {
        return Err(P2pError::InvalidSignature {
            seat: expected_seat,
            reason: "invalid ML-DSA-87 signature on common lock reveal",
        });
    }
    Ok(())
}

/// Deterministic wall slot geometry matching Tenhou 4P (136 tiles, 14-tile dead wall)
/// and Tenhou 3P Sanma (108 tiles, 55 live draws, 14-tile dead wall).
#[derive(Clone, Debug)]
pub(crate) struct WallSlotLayout {
    pub(crate) haipai_slots: Vec<Vec<usize>>,
    pub(crate) live_start: usize,
    live_end: usize,
    dora_slots: [usize; 5],
    ura_slots: [usize; 5],
}

impl WallSlotLayout {
    #[cfg(test)]
    fn rinshan_slots(&self) -> [usize; 4] {
        let base = self.live_end + 10;
        [base + 3, base + 2, base + 1, base]
    }

    pub(crate) fn initial_private_slot_owner(&self, oya: u8, slot: usize) -> Option<u8> {
        if slot == self.live_start {
            return Some(oya);
        }
        for (seat_idx, slots) in self.haipai_slots.iter().enumerate() {
            if slots.contains(&slot) {
                return u8::try_from(seat_idx).ok();
            }
        }
        None
    }

    pub(crate) fn new(num_players: u8, oya: u8) -> Self {
        let np = num_players as usize;
        let mut haipai_slots = vec![Vec::with_capacity(13); np];
        let mut cur = 0usize;
        for _round in 0..3 {
            for off in 0..np {
                let s = ((oya as usize) + off) % np;
                for _ in 0..4 {
                    haipai_slots[s].push(cur);
                    cur += 1;
                }
            }
        }
        for off in 0..np {
            let s = ((oya as usize) + off) % np;
            haipai_slots[s].push(cur);
            cur += 1;
        }
        if num_players == 3 {
            // 108-tile Tenhou 3P Sanma: haipai 0..39 (39), live 39..94 (55),
            // dead wall 94..108 (14: 10 dora/ura slots 94..104 + 4 rinshan/kita slots 104..108).
            Self {
                haipai_slots,
                live_start: 39,
                live_end: 94,
                dora_slots: [103, 101, 99, 97, 95],
                ura_slots: [102, 100, 98, 96, 94],
            }
        } else {
            // 136-tile Tenhou 4P: haipai 0..52 (52), live 52..122 (70),
            // dead wall 122..136 (14: 10 dora/ura slots 122..132 + 4 rinshan slots 132..136).
            Self {
                haipai_slots,
                live_start: 52,
                live_end: 122,
                dora_slots: [131, 129, 127, 125, 123],
                ura_slots: [130, 128, 126, 124, 122],
            }
        }
    }
}

fn compute_locked_wall_digest(wall: &[P384PointBytes]) -> StateHash {
    let mut h = Sha384::new();
    h.update(b"Bakkai-P2P-LOCKED-WALL-v1:");
    h.update((wall.len() as u32).to_le_bytes());
    for pt in wall {
        h.update(pt.as_bytes());
    }
    StateHash(h.finalize().into())
}

/// Public, strictly non-secret Stage A shuffle wire record retained for post-kyoku attribution.
#[derive(Clone, Debug)]
struct StageATransitionRecord {
    seat: u8,
    common_lock_commit: P384PointBytes,
    in_deck: Vec<P384PointBytes>,
    out_deck: Vec<P384PointBytes>,
}

enum StagedPeerDecks {
    Cryptographic(BTreeMap<u8, StagedKyokuDeck>),
    SingleSurvivor { seat: u8, wall: StagedLocalWall },
}

struct StagedKyokuSetup {
    kyoku_index: u32,
    layout: WallSlotLayout,
    board: PublicKyokuBoard,
    locked_wall: Vec<P384PointBytes>,
    stage_a_transitions: Vec<StageATransitionRecord>,
    peer_decks: StagedPeerDecks,
}

/// Public, identical state replicated across all peers for the current kyoku.
#[derive(Clone, Debug)]
pub struct PublicKyokuBoard {
    pub num_players: u8,
    pub completed_kyokus_len: u32,
    pub is_done: bool,
    /// Set `true` only once the kyoku's final discard or winning claim has been authenticated
    /// and post-kyoku settlement begins (prevents premature Haitei-turn reveals).
    pub kyoku_settled: bool,
    pub integrity_mode: P2pIntegrityMode,
    pub roles: Vec<SeatRole>,
    pub active_kyoku_humans: Vec<u8>,
    pub locked_wall: Arc<[P384PointBytes]>,
    locked_wall_cache: Option<(Arc<[P384PointBytes]>, StateHash)>,
    pub dora_slots: [usize; 5],
    pub ura_slots: [usize; 5],
    pub round_wind: u8,
    pub oya: u8,
    pub honba: u8,
    /// Riichi deposit stick count standing at the start of this kyoku (exported to `BkrKyoku.riichi_sticks`).
    pub initial_riichi_sticks: u32,
    pub riichi_sticks: u32,
    pub start_scores: Vec<i32>,
    pub scores: Vec<i32>,
    pub dora_indicators: Vec<u8>,
    pub current_seat: u8,
    pub waiting_response_on: Option<(u8, u8)>, // (discarder, tid)
    pub live_cursor: usize,
    pub live_end: usize,
    pub rinshan_used: usize,
    pub slot_owner: Vec<Option<u8>>,
    pub slot_opened: Vec<bool>,
    pub slot_spent: Vec<bool>,
    pub slot_public_tid: Vec<Option<u8>>,
    pub last_drawn_slot: [Option<usize>; 4],
    pub last_draw_was_rinshan: [bool; 4],
    pub rivers: [Vec<(u8, bool, bool)>; 4],
    pub melds: [Vec<Meld>; 4],
    pub melds_packed: [Vec<MeldPack32>; 4],
    pub riichi_declared: [bool; 4],
    pub double_riichi_declared: [bool; 4],
    pub ippatsu_eligible: [bool; 4],
    pub first_turn_uninterrupted: bool,
    pub discards_made: [u8; 4],
    pub riichi_pending: Option<u8>,
    /// Snapshot of slots held by seat `s` at the exact moment `s` declared `RiichiDiscard` (for Post-Kyoku Audit!).
    pub riichi_audit_slots: [Option<(Vec<usize>, Vec<MeldPack32>)>; 4],
    /// Public event stream (`Tsumo` / `RinshanTsumo` words carry masked `tid = 0xFF` during live play
    /// so opponents never observe private draws; real `tid`s are restored during Post-Kyoku BKR finalization).
    pub event_words: Vec<EventWord32>,
    /// Mapping `(event_words_index, wall_slot)` for restoring masked draw events at post-kyoku reveal.
    pub draw_event_slots: Vec<(usize, usize)>,
}

impl PublicKyokuBoard {
    /// Construct an initial replicated board state for standalone peer-node deployments and tests.
    #[expect(
        clippy::too_many_arguments,
        reason = "Opening scores, counters, locked wall, and seating are explicit before the first deal."
    )]
    pub fn new_initial(
        num_players: u8,
        completed_kyokus_len: u32,
        integrity_mode: P2pIntegrityMode,
        roles: Vec<SeatRole>,
        active_kyoku_humans: Vec<u8>,
        locked_wall: Vec<P384PointBytes>,
        round_wind: u8,
        oya: u8,
        honba: u8,
        riichi_sticks: u32,
        start_scores: Vec<i32>,
    ) -> Self {
        let layout = WallSlotLayout::new(num_players, oya);
        let mut board = Self::new_empty(
            num_players,
            completed_kyokus_len,
            integrity_mode,
            roles,
            active_kyoku_humans,
            &layout,
            round_wind,
            oya,
            honba,
            riichi_sticks,
            start_scores,
        );
        board.set_locked_wall(Arc::from(locked_wall));
        board
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Opening scores, counters and seating are explicit before the first deal."
    )]
    fn new_empty(
        num_players: u8,
        completed_kyokus_len: u32,
        integrity_mode: P2pIntegrityMode,
        roles: Vec<SeatRole>,
        active_kyoku_humans: Vec<u8>,
        layout: &WallSlotLayout,
        round_wind: u8,
        oya: u8,
        honba: u8,
        riichi_sticks: u32,
        start_scores: Vec<i32>,
    ) -> Self {
        let num_slots = if num_players == 3 { 108 } else { 136 };
        let empty_wall: Arc<[P384PointBytes]> = Arc::from([]);
        let empty_digest = compute_locked_wall_digest(&empty_wall);
        Self {
            num_players,
            completed_kyokus_len,
            is_done: false,
            kyoku_settled: false,
            integrity_mode,
            roles,
            active_kyoku_humans,
            locked_wall: Arc::clone(&empty_wall),
            locked_wall_cache: Some((empty_wall, empty_digest)),
            dora_slots: layout.dora_slots,
            ura_slots: layout.ura_slots,
            round_wind,
            oya,
            honba,
            initial_riichi_sticks: riichi_sticks,
            riichi_sticks,
            scores: start_scores.clone(),
            start_scores,
            dora_indicators: Vec::new(),
            current_seat: oya,
            waiting_response_on: None,
            live_cursor: layout.live_start,
            live_end: layout.live_end,
            rinshan_used: 0,
            slot_owner: vec![None; num_slots],
            slot_opened: vec![false; num_slots],
            slot_spent: vec![false; num_slots],
            slot_public_tid: vec![None; num_slots],
            last_drawn_slot: [None; 4],
            last_draw_was_rinshan: [false; 4],
            rivers: Default::default(),
            melds: Default::default(),
            melds_packed: Default::default(),
            riichi_declared: [false; 4],
            double_riichi_declared: [false; 4],
            ippatsu_eligible: [false; 4],
            first_turn_uninterrupted: true,
            discards_made: [0; 4],
            riichi_pending: None,
            riichi_audit_slots: [None, None, None, None],
            event_words: Vec::new(),
            draw_event_slots: Vec::new(),
        }
    }

    /// Update `locked_wall` and cache its SHA-384 digest for O(1) hashing across turns.
    pub fn set_locked_wall(&mut self, wall: Arc<[P384PointBytes]>) {
        let digest = compute_locked_wall_digest(&wall);
        self.locked_wall = Arc::clone(&wall);
        self.locked_wall_cache = Some((wall, digest));
    }

    /// Clear `locked_wall` (used on `2 -> 1` single-survivor transition) and refresh cached digest.
    pub fn clear_locked_wall(&mut self) {
        self.set_locked_wall(Arc::from([]));
    }

    pub fn remaining_draws(&self) -> usize {
        self.live_end
            .saturating_sub(self.live_cursor + self.rinshan_used)
    }

    /// Domain-separated, length-prefixed SHA-384 digest binding all consensus-critical board fields.
    pub fn canonical_hash(&self, epoch: u32, revision: u32) -> StateHash {
        let mut h = Sha384::new();
        h.update(b"Bakkai-P2P-BOARD-HASH-v6:");
        h.update(epoch.to_le_bytes());
        h.update(revision.to_le_bytes());
        h.update([
            self.num_players,
            self.integrity_mode.as_tag(),
            u8::from(self.is_done),
            u8::from(self.kyoku_settled),
        ]);
        h.update(self.completed_kyokus_len.to_le_bytes());
        h.update((self.roles.len() as u32).to_le_bytes());
        for &r in &self.roles {
            h.update([r.as_tag()]);
        }
        h.update((self.active_kyoku_humans.len() as u32).to_le_bytes());
        h.update(&self.active_kyoku_humans);
        let wall_digest = match &self.locked_wall_cache {
            Some((cached_wall, digest)) if Arc::ptr_eq(cached_wall, &self.locked_wall) => *digest,
            _ => compute_locked_wall_digest(&self.locked_wall),
        };
        h.update(wall_digest.as_bytes());
        h.update([self.round_wind, self.oya, self.honba, self.current_seat]);
        h.update(self.initial_riichi_sticks.to_le_bytes());
        h.update(self.riichi_sticks.to_le_bytes());
        h.update((self.start_scores.len() as u32).to_le_bytes());
        for &sc in &self.start_scores {
            h.update(sc.to_le_bytes());
        }
        h.update((self.scores.len() as u32).to_le_bytes());
        for &sc in &self.scores {
            h.update(sc.to_le_bytes());
        }
        for &ds in &self.dora_slots {
            h.update((ds as u16).to_le_bytes());
        }
        for &us in &self.ura_slots {
            h.update((us as u16).to_le_bytes());
        }
        h.update((self.dora_indicators.len() as u32).to_le_bytes());
        h.update(&self.dora_indicators);
        match self.waiting_response_on {
            None => h.update([0u8]),
            Some((discarder, tid)) => h.update([1u8, discarder, tid]),
        }
        h.update((self.live_cursor as u32).to_le_bytes());
        h.update((self.live_end as u32).to_le_bytes());
        h.update((self.rinshan_used as u32).to_le_bytes());
        h.update((self.slot_owner.len() as u32).to_le_bytes());
        for &ow in &self.slot_owner {
            match ow {
                None => h.update([0u8]),
                Some(s) => h.update([1u8, s]),
            }
        }
        h.update((self.slot_opened.len() as u32).to_le_bytes());
        for &op in &self.slot_opened {
            h.update([u8::from(op)]);
        }
        h.update((self.slot_spent.len() as u32).to_le_bytes());
        for &sp in &self.slot_spent {
            h.update([u8::from(sp)]);
        }
        h.update((self.slot_public_tid.len() as u32).to_le_bytes());
        for &pt in &self.slot_public_tid {
            match pt {
                None => h.update([0u8]),
                Some(tid) => h.update([1u8, tid]),
            }
        }
        for &lds in &self.last_drawn_slot {
            match lds {
                None => h.update([0u8]),
                Some(sl) => {
                    h.update([1u8]);
                    h.update((sl as u32).to_le_bytes());
                }
            }
        }
        for &rin in &self.last_draw_was_rinshan {
            h.update([u8::from(rin)]);
        }
        for &rd in &self.riichi_declared {
            h.update([u8::from(rd)]);
        }
        for &drd in &self.double_riichi_declared {
            h.update([u8::from(drd)]);
        }
        for &ipp in &self.ippatsu_eligible {
            h.update([u8::from(ipp)]);
        }
        h.update([u8::from(self.first_turn_uninterrupted)]);
        h.update(self.discards_made);
        match self.riichi_pending {
            None => h.update([0u8]),
            Some(s) => h.update([1u8, s]),
        }
        for entry in &self.riichi_audit_slots {
            match entry {
                None => h.update([0u8]),
                Some((slots, melds)) => {
                    h.update([1u8]);
                    h.update((slots.len() as u32).to_le_bytes());
                    for &sl in slots {
                        h.update((sl as u32).to_le_bytes());
                    }
                    h.update((melds.len() as u32).to_le_bytes());
                    for &m in melds {
                        h.update(m.raw().to_le_bytes());
                    }
                }
            }
        }
        for river in &self.rivers {
            h.update((river.len() as u32).to_le_bytes());
            for &(tid, tsumogiri, riichi) in river {
                h.update([tid, u8::from(tsumogiri), u8::from(riichi)]);
            }
        }
        for melds in &self.melds_packed {
            h.update((melds.len() as u32).to_le_bytes());
            for &m in melds {
                h.update(m.raw().to_le_bytes());
            }
        }
        h.update((self.event_words.len() as u32).to_le_bytes());
        for &w in &self.event_words {
            h.update(w.raw().to_le_bytes());
        }
        h.update((self.draw_event_slots.len() as u32).to_le_bytes());
        for &(ev_idx, slot) in &self.draw_event_slots {
            h.update((ev_idx as u32).to_le_bytes());
            h.update((slot as u32).to_le_bytes());
        }
        StateHash(h.finalize().into())
    }
}

#[inline]
const fn next_dora_34(ind_34: u8, is_3p: bool) -> u8 {
    match ind_34 {
        0 if is_3p => 8, // Sanma: 1m indicator points to 9m dora
        8 => 0,          // 9m -> 1m
        17 => 9,         // 9p -> 1p
        26 => 18,        // 9s -> 1s
        30 => 27,        // North -> East
        33 => 31,        // Chun -> Haku
        t if t < 33 => t + 1,
        _ => 34,
    }
}

fn count_dora_aka_ura(
    closed_tids: &[u8],
    melds: &[Meld],
    dora_indicators: &[u8],
    ura_indicators: &[u8],
    rule: &GameRule,
    is_3p: bool,
    is_yakuman: bool,
) -> (u8, u8, u8) {
    if is_yakuman {
        return (0, 0, 0);
    }
    let mut full_counts = [0u8; 34];
    let mut aka_count = 0u8;
    for &tid in closed_tids
        .iter()
        .chain(melds.iter().flat_map(|m| m.tiles.iter()))
    {
        let k = usize::from(tid >> 2);
        if k < 34 {
            full_counts[k] = full_counts[k].saturating_add(1);
        }
        if rule.is_aka_tile(tid) {
            aka_count = aka_count.saturating_add(1);
        }
    }
    let mut dora_count = 0u8;
    for &ind in dora_indicators {
        let d34 = usize::from(next_dora_34(ind >> 2, is_3p));
        if d34 < 34 {
            dora_count = dora_count.saturating_add(full_counts[d34]);
        }
    }
    let mut ura_count = 0u8;
    if rule.ura_dora_enabled {
        for &ind in ura_indicators {
            let d34 = usize::from(next_dora_34(ind >> 2, is_3p));
            if d34 < 34 {
                ura_count = ura_count.saturating_add(full_counts[d34]);
            }
        }
    }
    (dora_count, aka_count, ura_count)
}

fn evaluate_tsumo_win_on_board(
    board: &PublicKyokuBoard,
    num_players: u8,
    rule: GameRule,
    seat: u8,
    hand_tids: &[u8],
    win_tid: u8,
    ura_indicators: &[u8],
) -> Option<arena_lut::types::WinResult> {
    let s = seat as usize;
    let is_rinshan = board.last_draw_was_rinshan[s];
    let is_first_turn_tsumo = board.first_turn_uninterrupted && board.discards_made[s] == 0;
    let cond = Conditions {
        tsumo: true,
        riichi: board.riichi_declared[s],
        double_riichi: board.double_riichi_declared[s],
        ippatsu: board.ippatsu_eligible[s],
        haitei: board.remaining_draws() == 0 && !is_rinshan,
        houtei: false,
        rinshan: is_rinshan,
        chankan: false,
        tsumo_first_turn: is_first_turn_tsumo,
        player_wind: Wind::from((seat + num_players - board.oya) % num_players),
        round_wind: Wind::from(board.round_wind),
        riichi_sticks: board.riichi_sticks,
        honba: u32::from(board.honba),
        kita_count: 0,
        is_sanma: num_players == 3,
        num_players,
    };
    let melds = board.melds[s].clone();
    let res = if num_players == 3 {
        let ev = HandEvaluator3P::with_rule(hand_tids.to_vec(), melds, rule);
        ev.calc(
            win_tid,
            board.dora_indicators.clone(),
            ura_indicators.to_vec(),
            Some(cond),
        )
    } else {
        let ev = HandEvaluator::with_rule(hand_tids.to_vec(), melds, rule);
        ev.calc(
            win_tid,
            board.dora_indicators.clone(),
            ura_indicators.to_vec(),
            Some(cond),
        )
    };
    (res.is_win && (res.yakuman || res.han >= 1)).then_some(res)
}

/// Compute zero-sum Tenhou-style mangan chombo score deltas for one or more fake-Riichi culprits:
/// - Dealer (`oya`) culprit pays 4,000 to every non-dealer (12,000 in 4P, 8,000 in 3P).
/// - Non-dealer (`ko`) culprit pays 4,000 to `oya` and 2,000 to every other non-dealer
///   (8,000 in 4P, 6,000 in 3P).
fn compute_chombo_deltas(num_players: u8, oya: u8, culprits: &[u8]) -> [i32; 4] {
    let np = usize::from(num_players);
    let oya_idx = usize::from(oya);
    let mut deltas = [0i32; 4];
    for &culprit in culprits {
        let c_idx = usize::from(culprit);
        if c_idx >= np {
            continue;
        }
        let c_is_oya = c_idx == oya_idx;
        let mut total_paid = 0i32;
        for (opp, delta) in deltas.iter_mut().enumerate().take(np) {
            if opp == c_idx {
                continue;
            }
            let pay = if c_is_oya || opp == oya_idx {
                4_000
            } else {
                2_000
            };
            *delta += pay;
            total_paid += pay;
        }
        deltas[c_idx] -= total_paid;
    }
    deltas
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageARevealStatus {
    Valid,
    Invalid,
    MissingReveal,
}

/// Thin, zero-private-key in-process multi-node message-routing harness for local replay
/// simulation, testing, and the Python SDK (`Option 1: Pure Zero-Server`).
///
/// **Deployment Boundary**: Production multi-host matches MUST instantiate strictly one
/// [`P2pPeerNode`] per host process and exchange the signed/sealed wire messages defined in this
/// module over Steam P2P / network transport. `P2pMatchSession` stores NO signing keys, NO KEM
/// keys, NO mental-deck scalars, and NO plaintext local wall; it hosts isolated `P2pPeerNode`
/// endpoints in memory and routes only their public wire messages between them.
pub struct P2pMatchSession {
    pub match_id: String,
    pub num_players: u8,
    pub round_mode: String, // "single" | "east" | "south"
    pub rule: GameRule,
    pub epoch: u32,
    pub revision: u32,
    pub integrity_mode: P2pIntegrityMode,
    pub identities: Vec<SeatIdentity>,
    pub roles: Vec<SeatRole>,
    pub peers: HashMap<u8, P2pPeerNode>,
    pub locked_wall: Vec<P384PointBytes>,
    layout: WallSlotLayout,
    stage_a_transitions: Vec<StageATransitionRecord>,
    pub board: PublicKyokuBoard,
    pub quorum_log: Vec<QuorumCertificate>,
    pub epoch_history: Vec<EpochChangeCert>,
    pub slash_log: Vec<SlashEvidence>,
    completed_kyokus: Vec<BkrKyoku>,
    /// Cache of publicly unlocked bot hand slots within the active kyoku (avoids re-unlocking 13
    /// immutable bot haipai slots on every bot turn and at kyoku-end finalization).
    bot_public_slot_cache: BTreeMap<usize, (u8, TileSlotProof)>,
    settling_verified_win: bool,
    pub is_done: bool,
}

impl P2pMatchSession {
    /// Create a local harness hosting distinct [`P2pPeerNode`] instances for `human_seats`
    /// (`1..=num_players`, unique seats `< num_players`; remaining seats filled by deterministic AI)
    /// and execute the initial Stage A / Stage B mental-mahjong protocol over authenticated wire messages.
    pub fn new_table(
        match_id: impl Into<String>,
        num_players: u8,
        round_mode: &str,
        rule: GameRule,
        human_seats: &[u8],
        rng: &mut impl CryptoRng,
    ) -> Result<Self, P2pError> {
        let mid = match_id.into();
        if mid.is_empty() {
            return Err(P2pError::InvalidTransition("match_id must not be empty"));
        }
        if num_players != 3 && num_players != 4 {
            return Err(P2pError::InvalidTransition("num_players must be 3 or 4"));
        }
        if !matches!(round_mode, "single" | "east" | "south") {
            return Err(P2pError::InvalidTransition(
                "round_mode must be 'single', 'east', or 'south'",
            ));
        }
        if human_seats.is_empty() {
            return Err(P2pError::InvalidTransition(
                "invalid human_seats specification",
            ));
        }
        let mut seen_humans = [false; 4];
        for &s in human_seats {
            if s >= num_players || seen_humans[s as usize] {
                return Err(P2pError::InvalidTransition(
                    "human_seats must contain unique seats < num_players",
                ));
            }
            seen_humans[s as usize] = true;
        }
        let np = num_players as usize;

        let mut identities = Vec::with_capacity(np);
        let mut roles = Vec::with_capacity(np);
        let mut pending_keypairs: Vec<(u8, MlDsa87Keypair, MlKem1024Keypair)> = Vec::new();

        for s in 0..num_players {
            let signing_kp = MlDsa87Keypair::generate(rng);
            let kem_kp = MlKem1024Keypair::generate(rng);
            let is_h = seen_humans[s as usize];
            identities.push(SeatIdentity {
                seat: s,
                steam_id64: 76561198000000000 + u64::from(s) + 1,
                is_initial_human: is_h,
                ml_dsa_pubkey: signing_kp.public_key().clone(),
                ml_kem_encaps_key: kem_kp.encaps_key().clone(),
            });
            roles.push(if is_h {
                SeatRole::OnlineHuman
            } else {
                SeatRole::InitialBot
            });
            if is_h {
                pending_keypairs.push((s, signing_kp, kem_kp));
            }
        }

        let mut peers = HashMap::with_capacity(pending_keypairs.len());
        for (s, signing_kp, kem_kp) in pending_keypairs {
            let node = P2pPeerNode::try_new_for_table(
                s,
                mid.clone(),
                num_players,
                identities.clone(),
                roles.clone(),
                signing_kp,
                kem_kp,
            )?;
            peers.insert(s, node);
        }

        let start_score = rule.effective_starting_score(num_players);
        let layout = WallSlotLayout::new(num_players, 0);
        let integrity_mode = if peers.len() >= 2 {
            P2pIntegrityMode::CryptographicQuorumVerified
        } else {
            P2pIntegrityMode::SingleSurvivorUnrated
        };
        let active_humans: Vec<u8> = (0..num_players)
            .filter(|&s| seen_humans[s as usize])
            .collect();
        let placeholder_board = PublicKyokuBoard::new_empty(
            num_players,
            0,
            integrity_mode,
            roles.clone(),
            active_humans,
            &layout,
            0,
            0,
            0,
            0,
            vec![start_score; np],
        );

        let mut sess = Self {
            match_id: mid,
            num_players,
            round_mode: round_mode.to_owned(),
            rule,
            epoch: 0,
            revision: 0,
            integrity_mode,
            identities,
            roles,
            peers,
            locked_wall: Vec::new(),
            layout,
            stage_a_transitions: Vec::new(),
            board: placeholder_board,
            quorum_log: Vec::new(),
            epoch_history: Vec::new(),
            slash_log: Vec::new(),
            completed_kyokus: Vec::new(),
            bot_public_slot_cache: BTreeMap::new(),
            settling_verified_win: false,
            is_done: false,
        };

        let staged =
            sess.stage_kyoku_shuffle_and_deal(0, 0, 0, 0, 0, vec![start_score; np], rng)?;
        let init_qc = sess.collect_and_verify_qc(sess.epoch, 0, &staged.board)?;
        sess.commit_staged_kyoku_setup(staged, init_qc)?;
        Ok(sess)
    }

    pub fn online_human_seats(&self) -> Vec<u8> {
        self.roles
            .iter()
            .enumerate()
            .filter_map(|(s, &r)| (r == SeatRole::OnlineHuman).then_some(s as u8))
            .collect()
    }

    pub fn quorum_threshold(&self) -> usize {
        required_quorum(self.online_human_seats().len())
    }

    /// Confirm zero-plaintext-wall property by verifying every hosted online [`P2pPeerNode`]
    /// reports zero plaintext local wall and holds an active encrypted `locked_wall`.
    pub fn has_zero_plaintext_wall_in_ram(&self) -> bool {
        let online = self.online_human_seats();
        self.integrity_mode == P2pIntegrityMode::CryptographicQuorumVerified
            && !online.is_empty()
            && !self.locked_wall.is_empty()
            && online.iter().all(|seat| {
                self.peers
                    .get(seat)
                    .is_some_and(P2pPeerNode::has_zero_plaintext_wall_in_ram)
            })
    }

    /// Stage the complete 2-round Mental-Mahjong shuffle and opening deal via authenticated wire
    /// messages without modifying live `self.board` or `self.peers` state until commit.
    #[expect(
        clippy::too_many_arguments,
        reason = "Stage the next hand without changing the current board or its counters."
    )]
    fn stage_kyoku_shuffle_and_deal(
        &mut self,
        kyoku_index: u32,
        round_wind: u8,
        oya: u8,
        honba: u8,
        riichi_sticks: u32,
        start_scores: Vec<i32>,
        rng: &mut impl CryptoRng,
    ) -> Result<StagedKyokuSetup, P2pError> {
        let online_humans = self.online_human_seats();
        let need = required_quorum(online_humans.len());
        if online_humans.is_empty() || need == 0 || online_humans.len() < need {
            return Err(P2pError::QuorumNotMet {
                have: online_humans.len(),
                need: need.max(1),
            });
        }
        let layout = WallSlotLayout::new(self.num_players, oya);
        let mode = if online_humans.len() >= 2 {
            P2pIntegrityMode::CryptographicQuorumVerified
        } else {
            P2pIntegrityMode::SingleSurvivorUnrated
        };
        let mut board = PublicKyokuBoard::new_empty(
            self.num_players,
            kyoku_index,
            mode,
            self.roles.clone(),
            online_humans.clone(),
            &layout,
            round_wind,
            oya,
            honba,
            riichi_sticks,
            start_scores,
        );

        let mut stage_a_transitions = Vec::new();
        let mut locked_wall = Vec::new();

        let mut peer_decks = if online_humans.len() >= 2 {
            let threshold = required_quorum(online_humans.len());
            let mut staged_map: BTreeMap<u8, StagedKyokuDeck> = BTreeMap::new();
            for &hs in &online_humans {
                let peer = self
                    .peers
                    .get(&hs)
                    .ok_or(P2pError::SeatNotActive { seat: hs })?;
                staged_map.insert(
                    hs,
                    peer.begin_kyoku_deck_with_oya(kyoku_index, oya, online_humans.clone(), rng)?,
                );
            }

            // Stage A: Sequential shuffle + common lock with signed pre-Stage-B `Q_common` commit.
            let mut deck = initial_basis_deck(self.num_players);
            for &hs in &online_humans {
                let peer = self
                    .peers
                    .get(&hs)
                    .ok_or(P2pError::SeatNotActive { seat: hs })?;
                let staged_hs = staged_map
                    .get(&hs)
                    .ok_or(P2pError::InvalidTransition("missing staged peer deck"))?;
                let in_deck = deck;
                let msg = peer.stage_a_shuffle(staged_hs, &in_deck, rng)?;
                for &rs in &online_humans {
                    let r_peer = self
                        .peers
                        .get(&rs)
                        .ok_or(P2pError::SeatNotActive { seat: rs })?;
                    let r_staged = staged_map
                        .get_mut(&rs)
                        .ok_or(P2pError::InvalidTransition("missing staged peer deck"))?;
                    r_peer.verify_and_record_stage_a_on_staged(r_staged, &msg)?;
                }
                stage_a_transitions.push(StageATransitionRecord {
                    seat: msg.sender_seat,
                    common_lock_commit: msg.common_lock_commit,
                    in_deck,
                    out_deck: msg.out_deck.clone(),
                });
                deck = msg.out_deck;
            }

            // Stage B: Per-slot re-lock + full-context DLEQ + signed commitment broadcast +
            // unanimous receiver ACKs + sender-authenticated ML-KEM-1024 escrow envelopes.
            let mut stage_b_records = Vec::with_capacity(online_humans.len());
            let mut all_acks = Vec::with_capacity(online_humans.len() * online_humans.len());
            for &hs in &online_humans {
                let in_deck = deck;
                let peer = self
                    .peers
                    .get(&hs)
                    .ok_or(P2pError::SeatNotActive { seat: hs })?;
                let staged_hs = staged_map
                    .get_mut(&hs)
                    .ok_or(P2pError::InvalidTransition("missing staged peer deck"))?;
                let (out_deck, bundle, broadcast, sealed_envs) =
                    peer.stage_b_lock_and_escrow(staged_hs, &in_deck, threshold, rng)?;
                for &rs in &online_humans {
                    let r_peer = self
                        .peers
                        .get_mut(&rs)
                        .ok_or(P2pError::SeatNotActive { seat: rs })?;
                    let r_staged = staged_map
                        .get_mut(&rs)
                        .ok_or(P2pError::InvalidTransition("missing staged peer deck"))?;
                    let ack = r_peer
                        .verify_and_record_commit_broadcast_on_staged(r_staged, &broadcast)?;
                    all_acks.push(ack);
                }
                deck = out_deck.clone();
                stage_b_records.push((in_deck, out_deck, bundle, broadcast, sealed_envs));
            }

            board.set_locked_wall(Arc::from(deck.as_slice()));
            locked_wall = deck;

            for &rs in &online_humans {
                let r_peer = self
                    .peers
                    .get(&rs)
                    .ok_or(P2pError::SeatNotActive { seat: rs })?;
                let r_staged = staged_map
                    .get_mut(&rs)
                    .ok_or(P2pError::InvalidTransition("missing staged peer deck"))?;
                r_peer.set_staged_final_locked_wall(r_staged, locked_wall.clone())?;
                for (in_deck, out_deck, bundle, broadcast, sealed_envs) in &stage_b_records {
                    let (_, sealed_pkg) =
                        sealed_envs.iter().find(|(target, _)| *target == rs).ok_or(
                            P2pError::InvalidTransition("missing sealed escrow envelope for peer"),
                        )?;
                    r_peer.install_stage_b_escrow(
                        r_staged, threshold, bundle, broadcast, &all_acks, in_deck, out_deck,
                        sealed_pkg,
                    )?;
                }
            }

            StagedPeerDecks::Cryptographic(staged_map)
        } else {
            let lone_seat = online_humans[0];
            let peer = self
                .peers
                .get(&lone_seat)
                .ok_or(P2pError::SeatNotActive { seat: lone_seat })?;
            let wall = peer.stage_fresh_single_survivor_wall(kyoku_index, rng)?;
            StagedPeerDecks::SingleSurvivor {
                seat: lone_seat,
                wall,
            }
        };

        // Publicly unlock initial Dora indicator `dora_slots[0]`.
        let dora0_slot = layout.dora_slots[0];
        let dora0_tid = self.public_unlock_on_staged(&online_humans, &peer_decks, dora0_slot)?;
        board.dora_indicators = vec![dora0_tid];
        board.slot_opened[dora0_slot] = true;
        board.slot_public_tid[dora0_slot] = Some(dora0_tid);

        // Privately route 13 haipai slots to each online human node via authenticated envelopes.
        for s in 0..self.num_players {
            for &slot in &layout.haipai_slots[s as usize] {
                board.slot_owner[slot] = Some(s);
                board.slot_opened[slot] = true;
                if self.roles[s as usize] == SeatRole::OnlineHuman {
                    self.private_unlock_on_staged(&online_humans, &mut peer_decks, slot, s, rng)?;
                }
            }
        }

        board.event_words.push(EventWord32::kyoku_start(
            board.oya,
            dora0_tid,
            board.round_wind,
            board.oya,
            u16::from(board.honba),
            u16::try_from(board.riichi_sticks).unwrap_or(u16::MAX),
        ));

        // Dealer draws 14th tile (`live_cursor`); draw event stays masked (`tid = 0xFF`).
        let draw_slot = board.live_cursor;
        board.live_cursor += 1;
        board.slot_owner[draw_slot] = Some(oya);
        board.slot_opened[draw_slot] = true;
        board.last_drawn_slot[oya as usize] = Some(draw_slot);
        board.last_draw_was_rinshan[oya as usize] = false;
        board.current_seat = oya;
        board.waiting_response_on = None;
        if self.roles[oya as usize] == SeatRole::OnlineHuman {
            self.private_unlock_on_staged(&online_humans, &mut peer_decks, draw_slot, oya, rng)?;
        }
        let ev_idx = board.event_words.len();
        board.event_words.push(EventWord32::tsumo(oya, 0xFF, false));
        board.draw_event_slots.push((ev_idx, draw_slot));

        Ok(StagedKyokuSetup {
            kyoku_index,
            layout,
            board,
            locked_wall,
            stage_a_transitions,
            peer_decks,
        })
    }

    fn public_unlock_on_staged(
        &self,
        online_humans: &[u8],
        peer_decks: &StagedPeerDecks,
        slot: usize,
    ) -> Result<u8, P2pError> {
        match peer_decks {
            StagedPeerDecks::SingleSurvivor { wall, .. } => wall
                .slot_tile(slot)
                .map(|(tid, _)| tid)
                .ok_or(P2pError::InvalidTransition(
                    "staged slot index out of range",
                )),
            StagedPeerDecks::Cryptographic(staged_map) => {
                let slot_u8 = u8::try_from(slot)
                    .map_err(|_| P2pError::InvalidTransition("slot index out of range"))?;
                let mut msgs = Vec::with_capacity(online_humans.len());
                for &hs in online_humans {
                    let peer = self
                        .peers
                        .get(&hs)
                        .ok_or(P2pError::SeatNotActive { seat: hs })?;
                    let st = staged_map
                        .get(&hs)
                        .ok_or(P2pError::InvalidTransition("missing staged peer deck"))?;
                    msgs.push(peer.produce_public_unlock_share_on_staged(st, slot_u8)?);
                }
                let mut agreed: Option<u8> = None;
                for &hs in online_humans {
                    let peer = self
                        .peers
                        .get(&hs)
                        .ok_or(P2pError::SeatNotActive { seat: hs })?;
                    let st = staged_map
                        .get(&hs)
                        .ok_or(P2pError::InvalidTransition("missing staged peer deck"))?;
                    let (tid, _) = peer.verify_public_slot_shares_on_staged(st, slot_u8, &msgs)?;
                    if let Some(prev) = agreed
                        && prev != tid
                    {
                        return Err(P2pError::InvalidTransition(
                            "peers disagreed on publicly unlocked slot",
                        ));
                    }
                    agreed = Some(tid);
                }
                agreed.ok_or(P2pError::QuorumNotMet { have: 0, need: 2 })
            }
        }
    }

    fn private_unlock_on_staged(
        &self,
        online_humans: &[u8],
        peer_decks: &mut StagedPeerDecks,
        slot: usize,
        recipient_seat: u8,
        rng: &mut impl CryptoRng,
    ) -> Result<(), P2pError> {
        let slot_u8 = u8::try_from(slot)
            .map_err(|_| P2pError::InvalidTransition("slot index out of range"))?;
        match peer_decks {
            StagedPeerDecks::SingleSurvivor { seat, wall } => {
                if *seat != recipient_seat {
                    return Err(P2pError::SeatNotActive {
                        seat: recipient_seat,
                    });
                }
                let (tid, proof) = wall.slot_tile(slot).ok_or(P2pError::InvalidTransition(
                    "staged slot index out of range",
                ))?;
                wall.record_own_slot(slot_u8, tid, proof);
                Ok(())
            }
            StagedPeerDecks::Cryptographic(staged_map) => {
                let mut msgs = Vec::with_capacity(online_humans.len().saturating_sub(1));
                for &hs in online_humans {
                    if hs == recipient_seat {
                        continue;
                    }
                    let peer = self
                        .peers
                        .get(&hs)
                        .ok_or(P2pError::SeatNotActive { seat: hs })?;
                    let st = staged_map
                        .get(&hs)
                        .ok_or(P2pError::InvalidTransition("missing staged peer deck"))?;
                    msgs.push(peer.produce_private_unlock_share_on_staged(
                        st,
                        slot_u8,
                        recipient_seat,
                        rng,
                    )?);
                }
                let r_peer = self
                    .peers
                    .get(&recipient_seat)
                    .ok_or(P2pError::SeatNotActive {
                        seat: recipient_seat,
                    })?;
                let r_staged = staged_map
                    .get_mut(&recipient_seat)
                    .ok_or(P2pError::InvalidTransition("missing staged peer deck"))?;
                r_peer.receive_private_slot_shares_on_staged(r_staged, slot_u8, &msgs)
            }
        }
    }

    fn validate_staged_kyoku_setup(
        &self,
        online_humans: &[u8],
        staged: &StagedKyokuSetup,
        init_qc: &QuorumCertificate,
        expected_prev_qc: Option<(u32, u32)>,
    ) -> Result<(), P2pError> {
        let (expected_mode, expected_wall): (P2pIntegrityMode, Option<&[P384PointBytes]>) =
            match &staged.peer_decks {
                StagedPeerDecks::Cryptographic(map) => {
                    for &hs in online_humans {
                        let peer = self
                            .peers
                            .get(&hs)
                            .ok_or(P2pError::SeatNotActive { seat: hs })?;
                        let st = map
                            .get(&hs)
                            .ok_or(P2pError::InvalidTransition("missing staged peer deck"))?;
                        if st.oya != staged.board.oya {
                            return Err(P2pError::InvalidTransition(
                                "staged peer deck oya mismatch",
                            ));
                        }
                        peer.validate_commit_staged_kyoku(st)?;
                    }
                    (
                        P2pIntegrityMode::CryptographicQuorumVerified,
                        Some(staged.locked_wall.as_slice()),
                    )
                }
                StagedPeerDecks::SingleSurvivor { seat, wall } => {
                    let peer = self
                        .peers
                        .get(seat)
                        .ok_or(P2pError::SeatNotActive { seat: *seat })?;
                    peer.validate_commit_fresh_single_survivor_wall(wall)?;
                    (P2pIntegrityMode::SingleSurvivorUnrated, None)
                }
            };
        for &hs in online_humans {
            let peer = self
                .peers
                .get(&hs)
                .ok_or(P2pError::SeatNotActive { seat: hs })?;
            peer.validate_apply_quorum_certificate_with_overrides(
                init_qc,
                &staged.board,
                false,
                staged.kyoku_index,
                staged.kyoku_index,
                expected_prev_qc,
                expected_mode,
                expected_wall,
            )?;
        }
        Ok(())
    }

    fn commit_staged_kyoku_setup(
        &mut self,
        staged: StagedKyokuSetup,
        init_qc: QuorumCertificate,
    ) -> Result<(), P2pError> {
        let online_humans = self.online_human_seats();
        // Phase 1: Validate every peer before mutating any peer so revisions/decks never diverge.
        self.validate_staged_kyoku_setup(&online_humans, &staged, &init_qc, None)?;

        // Phase 2: Commit atomically across all peers and session state.
        match staged.peer_decks {
            StagedPeerDecks::Cryptographic(mut map) => {
                for &hs in &online_humans {
                    let st = map
                        .remove(&hs)
                        .ok_or(P2pError::InvalidTransition("missing staged peer deck"))?;
                    self.peers
                        .get_mut(&hs)
                        .ok_or(P2pError::SeatNotActive { seat: hs })?
                        .commit_staged_kyoku(st)?;
                }
                self.integrity_mode = P2pIntegrityMode::CryptographicQuorumVerified;
            }
            StagedPeerDecks::SingleSurvivor { seat, wall } => {
                self.peers
                    .get_mut(&seat)
                    .ok_or(P2pError::SeatNotActive { seat })?
                    .commit_fresh_single_survivor_wall(wall)?;
                self.integrity_mode = P2pIntegrityMode::SingleSurvivorUnrated;
            }
        }
        for &hs in &online_humans {
            self.peers
                .get_mut(&hs)
                .ok_or(P2pError::SeatNotActive { seat: hs })?
                .apply_quorum_certificate(
                    init_qc.clone(),
                    staged.board.clone(),
                    false,
                    staged.kyoku_index,
                )?;
        }
        self.revision = init_qc.revision;
        self.layout = staged.layout;
        self.locked_wall = staged.locked_wall;
        self.stage_a_transitions = staged.stage_a_transitions;
        self.board = staged.board;
        self.bot_public_slot_cache.clear();
        self.quorum_log.push(init_qc);
        Ok(())
    }

    fn set_peers_kyoku_audit_open(&mut self, open: bool) {
        for peer in self.peers.values_mut() {
            peer.set_kyoku_audit_open(open);
        }
    }

    /// Collect sender-signed [`SlotUnlockShareMsg`]s from all other online peers for a live private draw
    /// addressed strictly to `recipient_seat`, authenticated against the candidate quorum certificate.
    fn collect_private_draw_messages(
        &self,
        qc: &QuorumCertificate,
        next_board: &PublicKyokuBoard,
        slot: usize,
        recipient_seat: u8,
        rng: &mut impl CryptoRng,
    ) -> Result<Vec<SlotUnlockShareMsg>, P2pError> {
        let slot_u8 = u8::try_from(slot)
            .map_err(|_| P2pError::InvalidTransition("slot index out of range"))?;
        let online_humans = self.online_human_seats();
        let need = required_quorum(online_humans.len());
        if online_humans.is_empty() || need == 0 || online_humans.len() < need {
            return Err(P2pError::QuorumNotMet {
                have: online_humans.len(),
                need: need.max(1),
            });
        }
        let deck_humans = self
            .peers
            .get(&recipient_seat)
            .and_then(P2pPeerNode::deck_human_seats)
            .ok_or(P2pError::InvalidTransition(
                "missing active human deck cohort",
            ))?
            .to_vec();
        let mut msgs = Vec::new();
        for &h_seat in &deck_humans {
            if self.roles[h_seat as usize] == SeatRole::OnlineHuman {
                if h_seat == recipient_seat {
                    continue;
                }
                let peer = self
                    .peers
                    .get(&h_seat)
                    .ok_or(P2pError::SeatNotActive { seat: h_seat })?;
                msgs.push(peer.produce_private_unlock_share_for_board(
                    qc,
                    next_board,
                    slot_u8,
                    h_seat,
                    recipient_seat,
                    rng,
                )?);
            } else {
                for &os in &online_humans {
                    if os == recipient_seat {
                        continue;
                    }
                    let peer = self
                        .peers
                        .get(&os)
                        .ok_or(P2pError::SeatNotActive { seat: os })?;
                    msgs.push(peer.produce_private_unlock_share_for_board(
                        qc,
                        next_board,
                        slot_u8,
                        h_seat,
                        recipient_seat,
                        rng,
                    )?);
                }
            }
        }
        Ok(msgs)
    }

    /// Publicly unlock a single `slot` using sender-signed [`PublicSlotShareMsg`]s (iterating over
    /// the current kyoku's active `deck_human_seats` cohort, NOT historical `is_initial_human`), and
    /// cross-check agreement across every online human peer node.
    fn public_unlock_slot(&self, slot: usize) -> Result<(u8, TileSlotProof), P2pError> {
        let online_humans = self.online_human_seats();
        let need = required_quorum(online_humans.len());
        if online_humans.is_empty() || need == 0 || online_humans.len() < need {
            return Err(P2pError::QuorumNotMet {
                have: online_humans.len(),
                need: need.max(1),
            });
        }
        if self.integrity_mode == P2pIntegrityMode::SingleSurvivorUnrated {
            let lone = online_humans[0];
            return self
                .peers
                .get(&lone)
                .ok_or(P2pError::SeatNotActive { seat: lone })?
                .read_single_survivor_slot(slot);
        }
        let slot_u8 = u8::try_from(slot)
            .map_err(|_| P2pError::InvalidTransition("slot index out of range"))?;
        let first_peer = self
            .peers
            .get(&online_humans[0])
            .ok_or(P2pError::SeatNotActive {
                seat: online_humans[0],
            })?;
        let deck_humans = first_peer
            .deck_human_seats()
            .ok_or(P2pError::InvalidTransition(
                "missing active human deck cohort",
            ))?
            .to_vec();

        let mut msgs = Vec::new();
        for &h_seat in &deck_humans {
            if self.roles[h_seat as usize] == SeatRole::OnlineHuman {
                let peer = self
                    .peers
                    .get(&h_seat)
                    .ok_or(P2pError::SeatNotActive { seat: h_seat })?;
                msgs.push(peer.produce_public_unlock_share(slot_u8, h_seat)?);
            } else {
                for &os in &online_humans {
                    let peer = self
                        .peers
                        .get(&os)
                        .ok_or(P2pError::SeatNotActive { seat: os })?;
                    msgs.push(peer.produce_public_unlock_share(slot_u8, h_seat)?);
                }
            }
        }
        let mut agreed: Option<(u8, TileSlotProof)> = None;
        for &os in &online_humans {
            let peer = self
                .peers
                .get(&os)
                .ok_or(P2pError::SeatNotActive { seat: os })?;
            let opened = peer.verify_public_slot_shares(slot_u8, &msgs)?;
            if let Some(prev) = agreed
                && prev != opened
            {
                return Err(P2pError::InvalidTransition(
                    "peers disagreed on publicly unlocked slot",
                ));
            }
            agreed = Some(opened);
        }
        agreed.ok_or(P2pError::QuorumNotMet { have: 0, need })
    }

    fn public_unlock_unspent_bot_hand_slots_cached(
        &mut self,
        seat: u8,
    ) -> Result<Vec<(usize, u8, TileSlotProof)>, P2pError> {
        let owned_slots: Vec<usize> = self
            .board
            .slot_owner
            .iter()
            .enumerate()
            .filter_map(|(slot, &owner)| {
                (owner == Some(seat) && !self.board.slot_spent[slot]).then_some(slot)
            })
            .collect();
        let mut out = Vec::with_capacity(owned_slots.len());
        for slot in owned_slots {
            let (tid, proof) = if let Some(&cached) = self.bot_public_slot_cache.get(&slot) {
                cached
            } else {
                let opened = self.public_unlock_slot(slot)?;
                self.bot_public_slot_cache.insert(slot, opened);
                opened
            };
            out.push((slot, tid, proof));
        }
        out.sort_by_key(|&(_, tid, _)| tid);
        Ok(out)
    }

    fn resolve_and_cache_public_slot(
        &self,
        board: &mut PublicKyokuBoard,
        slot: usize,
    ) -> Result<u8, P2pError> {
        if let Some(tid) = board.slot_public_tid[slot]
            && is_valid_tile_for_players(tid, self.num_players)
        {
            return Ok(tid);
        }
        let tid = if let Some(&(cached_tid, _)) = self.bot_public_slot_cache.get(&slot)
            && is_valid_tile_for_players(cached_tid, self.num_players)
        {
            cached_tid
        } else {
            self.public_unlock_slot(slot)?.0
        };
        board.slot_opened[slot] = true;
        board.slot_public_tid[slot] = Some(tid);
        Ok(tid)
    }

    fn collect_and_verify_qc(
        &self,
        epoch: u32,
        revision: u32,
        board: &PublicKyokuBoard,
    ) -> Result<QuorumCertificate, P2pError> {
        let online = self.online_human_seats();
        let need = required_quorum(online.len());
        if online.is_empty() || need == 0 || online.len() < need {
            return Err(P2pError::QuorumNotMet {
                have: online.len(),
                need: need.max(1),
            });
        }
        let state_hash = board.canonical_hash(epoch, revision);
        let mut votes = Vec::with_capacity(online.len());
        for &hs in &online {
            let peer = self
                .peers
                .get(&hs)
                .ok_or(P2pError::SeatNotActive { seat: hs })?;
            votes.push(peer.sign_quorum_vote(epoch, revision, state_hash));
        }
        let qc = QuorumCertificate {
            epoch,
            revision,
            state_hash,
            votes,
        };
        verify_quorum_certificate(
            &self.match_id,
            &self.identities,
            &self.roles,
            epoch,
            revision,
            &state_hash,
            &qc,
        )?;
        Ok(qc)
    }

    fn raise_slash(
        &mut self,
        culprit_seat: u8,
        kind: CheatKind,
        detail: impl Into<String>,
        offending_payload: Vec<u8>,
    ) -> SlashEvidence {
        let detail_s = detail.into();
        let online = self.online_human_seats();
        let mut sigs = Vec::new();
        for &hs in &online {
            if hs != culprit_seat
                && let Some(peer) = self.peers.get(&hs)
                && let Ok(pair) = peer.sign_slash_witness(
                    self.epoch,
                    self.revision,
                    culprit_seat,
                    kind,
                    &detail_s,
                    &offending_payload,
                )
            {
                sigs.push(pair);
            }
        }
        let ev = SlashEvidence {
            match_id: self.match_id.clone(),
            epoch: self.epoch,
            revision: self.revision,
            culprit_seat,
            kind,
            detail: detail_s,
            offending_payload,
            witness_signatures: sigs,
        };
        let min_witnesses = online.iter().filter(|&&hs| hs != culprit_seat).count();
        for &hs in &online {
            if let Some(peer) = self.peers.get_mut(&hs) {
                if min_witnesses > 0 {
                    let _ = peer.record_verified_slash(ev.clone(), min_witnesses);
                } else {
                    peer.record_single_survivor_slash(ev.clone());
                }
            }
        }
        if self.slash_log.len() < MAX_SLASH_LOG && !is_duplicate_slash(&self.slash_log, &ev) {
            self.slash_log.push(ev.clone());
        }
        ev
    }

    fn verify_proof_and_ownership(
        &mut self,
        seat: u8,
        proof: &TileSlotProof,
        offending_payload: &[u8],
        allow_slash: bool,
    ) -> Result<(), P2pError> {
        let slot = proof.slot as usize;
        if slot >= self.board.slot_owner.len() || self.board.slot_owner[slot] != Some(seat) {
            if !allow_slash {
                return Err(P2pError::InvalidTransition(
                    "bot action tried to spend unowned wall slot",
                ));
            }
            let ev = self.raise_slash(
                seat,
                CheatKind::UnownedSlotSpend,
                format!("seat {seat} tried to spend unowned wall slot {slot}"),
                offending_payload.to_vec(),
            );
            return Err(P2pError::CheatDetected(ev));
        }
        if self.board.slot_spent[slot] {
            if !allow_slash {
                return Err(P2pError::InvalidTransition(
                    "bot action tried to double-spend wall slot",
                ));
            }
            let ev = self.raise_slash(
                seat,
                CheatKind::DoubleSpentSlot,
                format!("seat {seat} tried to double-spend wall slot {slot}"),
                offending_payload.to_vec(),
            );
            return Err(P2pError::CheatDetected(ev));
        }
        if self.integrity_mode == P2pIntegrityMode::CryptographicQuorumVerified {
            if !verify_tile_slot_proof_for_players(&self.locked_wall, self.num_players, proof) {
                if !allow_slash {
                    return Err(P2pError::InvalidTransition(
                        "bot action tile opening proof invalid",
                    ));
                }
                let ev = self.raise_slash(
                    seat,
                    CheatKind::InvalidTileOpening,
                    format!(
                        "seat {seat} forged tile tid={} for encrypted slot {slot}",
                        proof.tid
                    ),
                    offending_payload.to_vec(),
                );
                return Err(P2pError::CheatDetected(ev));
            }
        } else {
            let (local_tid, _) = self.public_unlock_slot(slot)?;
            if local_tid != proof.tid {
                if !allow_slash {
                    return Err(P2pError::InvalidTransition(
                        "bot action mismatched local slot",
                    ));
                }
                let ev = self.raise_slash(
                    seat,
                    CheatKind::InvalidTileOpening,
                    format!("seat {seat} mismatched local slot {slot}"),
                    offending_payload.to_vec(),
                );
                return Err(P2pError::CheatDetected(ev));
            }
        }
        Ok(())
    }

    /// Attempt to disconnect `crashed_seat` (including Seat 0 / Host) using votes from `voter_seats`.
    /// - Rejects once `self.is_done` is `true` so completed certified matches cannot be downgraded.
    /// - Rejects with `QuorumNotMet` on network split-brain (e.g., `2 vs 2` when `need == 3`).
    /// - Stages proactive `(3, 4) -> (2, 3)` resharing (with authenticated envelopes, signed
    ///   [`ReshareCommitmentBroadcast`]s, and unanimous survivor echo ACKs) or `2 -> 1` single-survivor
    ///   wall sampling atomically BEFORE removing `crashed_seat` or mutating `self.roles` / `self.epoch`.
    pub fn handle_peer_disconnect(
        &mut self,
        crashed_seat: u8,
        voter_seats: &[u8],
        rng: &mut impl CryptoRng,
    ) -> Result<EpochChangeCert, P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        if crashed_seat >= self.num_players
            || self.roles[crashed_seat as usize] != SeatRole::OnlineHuman
        {
            return Err(P2pError::InvalidTransition(
                "crashed_seat is not an online human seat",
            ));
        }
        let online_before = self.online_human_seats();
        let need_votes = if online_before.len() >= 3 {
            required_quorum(online_before.len())
        } else {
            1
        };
        let mut seen_voters = HashSet::with_capacity(voter_seats.len().min(4));
        let valid_voters: Vec<u8> = voter_seats
            .iter()
            .copied()
            .filter(|&s| s != crashed_seat && online_before.contains(&s) && seen_voters.insert(s))
            .collect();
        if valid_voters.len() < need_votes {
            return Err(P2pError::QuorumNotMet {
                have: valid_voters.len(),
                need: need_votes,
            });
        }

        let new_epoch = self
            .epoch
            .checked_add(1)
            .ok_or(P2pError::InvalidTransition("epoch counter overflow"))?;
        let mut new_roles = self.roles.clone();
        new_roles[crashed_seat as usize] = SeatRole::DisconnectedBotTakeover;
        let offline_mask = new_roles.iter().enumerate().fold(0u8, |m, (i, &r)| {
            if r == SeatRole::DisconnectedBotTakeover {
                m | (1u8 << i)
            } else {
                m
            }
        });
        let survivors: Vec<u8> = new_roles
            .iter()
            .enumerate()
            .filter_map(|(s, &r)| (r == SeatRole::OnlineHuman).then_some(s as u8))
            .collect();
        let new_threshold = required_quorum(survivors.len());
        let threshold_after = u8::try_from(new_threshold)
            .map_err(|_| P2pError::InvalidTransition("threshold overflow"))?;

        let mut sigs = Vec::with_capacity(valid_voters.len());
        for &vs in &valid_voters {
            let peer = self
                .peers
                .get(&vs)
                .ok_or(P2pError::SeatNotActive { seat: vs })?;
            sigs.push(peer.sign_epoch_change_vote(
                new_epoch,
                self.revision,
                offline_mask,
                threshold_after,
            ));
        }
        let cert = EpochChangeCert {
            new_epoch,
            at_revision: self.revision,
            offline_seats_mask: offline_mask,
            threshold_after,
            votes: sigs,
        };
        verify_epoch_change_cert(
            &self.match_id,
            &self.identities,
            &self.roles,
            self.epoch,
            self.revision,
            crashed_seat,
            &cert,
        )?;

        // Stage proactive reshare (4 -> 3) or single-survivor local wall (2 -> 1) BEFORE mutating state.
        let mut staged_reshares: BTreeMap<u8, StagedReshare> = BTreeMap::new();
        let mut staged_local_wall: Option<(u8, StagedLocalWall)> = None;

        if survivors.len() >= 2
            && self.integrity_mode == P2pIntegrityMode::CryptographicQuorumVerified
        {
            let mut staged_reshare_digests: BTreeMap<u8, BTreeMap<ReshareDigestKey, StateHash>> =
                BTreeMap::new();
            let slot_is_public: Vec<bool> = self
                .board
                .slot_public_tid
                .iter()
                .map(Option::is_some)
                .collect();
            let expected_unopened_slots: Vec<u16> = slot_is_public
                .iter()
                .enumerate()
                .filter_map(|(sl, &is_pub)| (!is_pub).then(|| u16::try_from(sl).ok()).flatten())
                .collect();
            if !expected_unopened_slots.is_empty() {
                let deck_humans = self
                    .peers
                    .get(&survivors[0])
                    .and_then(P2pPeerNode::deck_human_seats)
                    .ok_or(P2pError::InvalidTransition(
                        "missing active human deck cohort",
                    ))?
                    .to_vec();
                for &owner_h in &deck_humans {
                    let max_cur_t = self
                        .peers
                        .get(&survivors[0])
                        .and_then(|p| {
                            expected_unopened_slots
                                .iter()
                                .filter_map(|&sl| p.threshold_for_owner_slot(owner_h, sl as usize))
                                .max()
                        })
                        .unwrap_or(0);
                    if max_cur_t > new_threshold && survivors.len() >= max_cur_t {
                        let quorum_slice = &survivors[..max_cur_t];
                        let mut broadcasts = Vec::with_capacity(quorum_slice.len());
                        let mut acks = Vec::with_capacity(quorum_slice.len() * survivors.len());
                        let mut per_receiver_envs: BTreeMap<u8, Vec<SignedPqSealedEnvelope>> =
                            BTreeMap::new();

                        for &q_seat in quorum_slice {
                            let q_peer = self
                                .peers
                                .get(&q_seat)
                                .ok_or(P2pError::SeatNotActive { seat: q_seat })?;
                            let (bcast, sealed_envs) = q_peer.produce_proactive_reshare(
                                crashed_seat,
                                &cert,
                                new_epoch,
                                owner_h,
                                quorum_slice,
                                &survivors,
                                new_threshold,
                                &slot_is_public,
                                rng,
                            )?;
                            for &r_seat in &survivors {
                                let peer_digests =
                                    staged_reshare_digests.entry(r_seat).or_default();
                                let ack = self
                                    .peers
                                    .get(&r_seat)
                                    .ok_or(P2pError::SeatNotActive { seat: r_seat })?
                                    .verify_and_stage_reshare_broadcast(
                                        peer_digests,
                                        crashed_seat,
                                        &cert,
                                        &bcast,
                                        new_epoch,
                                        owner_h,
                                        quorum_slice,
                                        new_threshold,
                                        &expected_unopened_slots,
                                    )?;
                                acks.push(ack);
                            }
                            for (recv_seat, env) in sealed_envs {
                                per_receiver_envs.entry(recv_seat).or_default().push(env);
                            }
                            broadcasts.push(bcast);
                        }

                        for &r_seat in &survivors {
                            let envs_for_r = per_receiver_envs
                                .get(&r_seat)
                                .map(Vec::as_slice)
                                .unwrap_or(&[]);
                            let prev = staged_reshares.remove(&r_seat);
                            let r_peer = self
                                .peers
                                .get(&r_seat)
                                .ok_or(P2pError::SeatNotActive { seat: r_seat })?;
                            let updated = r_peer.stage_proactive_reshare(
                                prev,
                                crashed_seat,
                                &cert,
                                new_epoch,
                                owner_h,
                                quorum_slice,
                                &survivors,
                                new_threshold,
                                &expected_unopened_slots,
                                &broadcasts,
                                &acks,
                                envs_for_r,
                            )?;
                            staged_reshares.insert(r_seat, updated);
                        }
                    }
                }
            }
        } else if survivors.len() == 1
            && self.integrity_mode == P2pIntegrityMode::CryptographicQuorumVerified
        {
            let lone = survivors[0];
            let wall = self
                .peers
                .get(&lone)
                .ok_or(P2pError::SeatNotActive { seat: lone })?
                .stage_single_survivor_transition(&self.board, rng)?;
            staged_local_wall = Some((lone, wall));
        }

        // Phase 1: Pre-validate epoch change across EVERY survivor before mutating any survivor.
        for &r_seat in &survivors {
            let reshare_ref = staged_reshares.get(&r_seat);
            let local_ref = match staged_local_wall.as_ref() {
                Some((seat, w)) if *seat == r_seat => Some(w),
                _ => None,
            };
            self.peers
                .get(&r_seat)
                .ok_or(P2pError::SeatNotActive { seat: r_seat })?
                .validate_apply_epoch_change_cert(crashed_seat, &cert, reshare_ref, local_ref)?;
        }

        // Phase 2: All cryptographic checks and staged updates succeeded; commit atomically across
        // survivors before dropping the crashed peer endpoint from `self.peers`.
        for &r_seat in &survivors {
            let reshare = staged_reshares.remove(&r_seat);
            let local = match staged_local_wall.as_ref() {
                Some((seat, _)) if *seat == r_seat => staged_local_wall.take().map(|(_, w)| w),
                _ => None,
            };
            self.peers
                .get_mut(&r_seat)
                .ok_or(P2pError::SeatNotActive { seat: r_seat })?
                .apply_epoch_change_cert(crashed_seat, cert.clone(), reshare, local)?;
        }

        self.peers.remove(&crashed_seat);
        self.roles = new_roles.clone();
        self.epoch = new_epoch;
        self.board.roles = new_roles;
        if survivors.len() == 1 {
            let lone = survivors[0] as usize;
            self.integrity_mode = P2pIntegrityMode::SingleSurvivorUnrated;
            self.board.integrity_mode = P2pIntegrityMode::SingleSurvivorUnrated;
            self.locked_wall.clear();
            self.board.clear_locked_wall();
            self.bot_public_slot_cache.clear();
            for s in 0..4 {
                if s != lone {
                    self.board.riichi_audit_slots[s] = None;
                }
            }
        }
        self.epoch_history.push(cert.clone());
        Ok(cert)
    }

    /// Ask `seat`'s isolated [`P2pPeerNode`] to sign a `Discard` action (for non-human seats returns
    /// an unsigned inner action with a zero placeholder signature, which `submit_turn_action` rejects
    /// unless wrapped with a quorum-signed [`BotTurnApproval`]).
    pub fn sign_discard_action(
        &self,
        seat: u8,
        proof: TileSlotProof,
        tsumogiri: bool,
        declare_riichi: bool,
    ) -> VerifiedSeatAction {
        if let Some(peer) = self.peers.get(&seat) {
            return peer.sign_discard(proof, tsumogiri, declare_riichi);
        }
        VerifiedSeatAction::Discard {
            seat,
            proof,
            tsumogiri,
            declare_riichi,
            signature: MlDsa87Sig::zero_placeholder(),
        }
    }

    /// Ask `seat`'s isolated [`P2pPeerNode`] to sign a `Tsumo` claim.
    pub fn sign_tsumo_action(
        &self,
        seat: u8,
        win_proof: &TileSlotProof,
        concealed_proofs: Vec<TileSlotProof>,
    ) -> VerifiedSeatAction {
        if let Some(peer) = self.peers.get(&seat) {
            return peer.sign_tsumo(win_proof, concealed_proofs);
        }
        VerifiedSeatAction::Tsumo {
            seat,
            concealed_proofs,
            signature: MlDsa87Sig::zero_placeholder(),
        }
    }

    /// Collect and verify a quorum [`BotTurnApproval`] endorsing a deterministic bot action from
    /// all currently online human [`P2pPeerNode`]s.
    pub fn approve_bot_action(
        &self,
        bot_seat: u8,
        action: &VerifiedSeatAction,
    ) -> Result<BotTurnApproval, P2pError> {
        let (action_seat, canonical) =
            canonical_bot_action_payload(&self.match_id, self.epoch, self.revision, action)?;
        if action_seat != bot_seat {
            return Err(P2pError::InvalidTransition("bot action seat mismatch"));
        }
        let online = self.online_human_seats();
        let need = required_quorum(online.len());
        if online.is_empty() || need == 0 || online.len() < need {
            return Err(P2pError::QuorumNotMet {
                have: online.len(),
                need: need.max(1),
            });
        }
        let mut votes = Vec::with_capacity(online.len());
        for &hs in &online {
            let peer = self
                .peers
                .get(&hs)
                .ok_or(P2pError::SeatNotActive { seat: hs })?;
            votes.push(peer.sign_bot_action_vote(bot_seat, action)?);
        }
        let approval = BotTurnApproval {
            match_id: self.match_id.clone(),
            epoch: self.epoch,
            revision: self.revision,
            bot_seat,
            action_digest: sha384_digest(&canonical),
            votes,
        };
        verify_bot_turn_approval(
            &self.match_id,
            &self.identities,
            &self.roles,
            self.epoch,
            self.revision,
            action,
            &approval,
        )?;
        Ok(approval)
    }

    /// Obtain all currently unspent `(slot, tid, proof)` entries owned by an online human `seat`
    /// directly from that seat's own [`P2pPeerNode`]. Refuses to unlock other seats or bot hands
    /// outside quorum-authenticated bot turns or kyoku-end settlement.
    pub fn current_unspent_hand_slots(
        &self,
        seat: u8,
    ) -> Result<Vec<(usize, u8, TileSlotProof)>, P2pError> {
        if seat >= self.num_players || self.roles[seat as usize] != SeatRole::OnlineHuman {
            return Err(P2pError::SeatNotActive { seat });
        }
        let peer = self
            .peers
            .get(&seat)
            .ok_or(P2pError::SeatNotActive { seat })?;
        Ok(peer.own_unspent_hand_slots(&self.board))
    }

    /// Submit a deterministic bot action paired with its quorum-signed [`BotTurnApproval`].
    pub fn submit_bot_turn_action(
        &mut self,
        action: VerifiedSeatAction,
        approval: BotTurnApproval,
        rng: &mut impl CryptoRng,
    ) -> Result<QuorumCertificate, P2pError> {
        self.submit_turn_action(
            VerifiedSeatAction::BotAction {
                action: Box::new(action),
                approval,
            },
            rng,
        )
    }

    /// Submit a verified `Discard`, `Tsumo`, or quorum-approved `BotAction` for the currently acting
    /// seat and advance the table atomically.
    pub fn submit_turn_action(
        &mut self,
        action: VerifiedSeatAction,
        rng: &mut impl CryptoRng,
    ) -> Result<QuorumCertificate, P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        let online = self.online_human_seats();
        let need = required_quorum(online.len());
        if online.is_empty() || need == 0 || online.len() < need {
            return Err(P2pError::QuorumNotMet {
                have: online.len(),
                need: need.max(1),
            });
        }

        let (inner_action, bot_approval) = match action {
            VerifiedSeatAction::BotAction {
                action: boxed,
                approval,
            } => {
                if matches!(*boxed, VerifiedSeatAction::BotAction { .. }) {
                    return Err(P2pError::InvalidTransition("nested BotAction rejected"));
                }
                (*boxed, Some(approval))
            }
            other => (other, None),
        };

        match inner_action {
            VerifiedSeatAction::Discard {
                seat,
                proof,
                tsumogiri,
                declare_riichi,
                signature,
            } => {
                if seat >= self.num_players
                    || seat != self.board.current_seat
                    || self.board.waiting_response_on.is_some()
                {
                    return Err(P2pError::SeatNotActive { seat });
                }
                let is_bot_seat = matches!(
                    self.roles[seat as usize],
                    SeatRole::InitialBot | SeatRole::DisconnectedBotTakeover
                );
                let offending_payload = if !is_bot_seat {
                    if bot_approval.is_some() {
                        return Err(P2pError::InvalidTransition(
                            "online human seat cannot act via BotTurnApproval",
                        ));
                    }
                    let payload = discard_signing_payload(
                        &self.match_id,
                        self.epoch,
                        self.revision,
                        seat,
                        &proof,
                        tsumogiri,
                        declare_riichi,
                    );
                    if !ml_dsa87_verify(
                        &self.identities[seat as usize].ml_dsa_pubkey,
                        &payload,
                        &signature,
                    ) {
                        // Do NOT slash `seat` on an unauthenticated signature failure (prevents framing).
                        return Err(P2pError::InvalidSignature {
                            seat,
                            reason: "invalid ML-DSA-87 signature on discard",
                        });
                    }
                    let mut evidence_bytes =
                        Vec::with_capacity(payload.len() + signature.as_bytes().len());
                    evidence_bytes.extend_from_slice(&payload);
                    evidence_bytes.extend_from_slice(signature.as_bytes());
                    evidence_bytes
                } else {
                    let Some(approval) = bot_approval else {
                        return Err(P2pError::InvalidSignature {
                            seat,
                            reason: "bot seat discard requires quorum BotTurnApproval",
                        });
                    };
                    if !tsumogiri || declare_riichi {
                        return Err(P2pError::InvalidTransition(
                            "bot seat discard must be non-riichi tsumogiri",
                        ));
                    }
                    let reconstructed = VerifiedSeatAction::Discard {
                        seat,
                        proof,
                        tsumogiri,
                        declare_riichi,
                        signature,
                    };
                    verify_bot_turn_approval(
                        &self.match_id,
                        &self.identities,
                        &self.roles,
                        self.epoch,
                        self.revision,
                        &reconstructed,
                        &approval,
                    )?;
                    canonical_bot_action_payload(
                        &self.match_id,
                        self.epoch,
                        self.revision,
                        &reconstructed,
                    )?
                    .1
                };

                // 1. Cryptographic slot ownership + non-double-spend + P-384 opening verification.
                self.verify_proof_and_ownership(seat, &proof, &offending_payload, !is_bot_seat)?;

                // 2. Cryptographic tsumogiri verification: `last_drawn_slot[seat]` is public.
                let expected_tsumogiri =
                    self.board.last_drawn_slot[seat as usize] == Some(proof.slot as usize);
                if tsumogiri != expected_tsumogiri {
                    if is_bot_seat {
                        return Err(P2pError::InvalidTransition(
                            "bot action tsumogiri flag mismatch",
                        ));
                    }
                    let ev = self.raise_slash(
                        seat,
                        CheatKind::TsumogiriFlagMismatch,
                        format!(
                            "seat {seat} claimed tsumogiri={tsumogiri}, expected {expected_tsumogiri}"
                        ),
                        offending_payload,
                    );
                    return Err(P2pError::CheatDetected(ev));
                }

                // 3. Riichi-locked players MUST tsumogiri.
                if self.board.riichi_declared[seat as usize] && !expected_tsumogiri {
                    if is_bot_seat {
                        return Err(P2pError::InvalidTransition(
                            "riichi-locked bot action attempted tedashi discard",
                        ));
                    }
                    let ev = self.raise_slash(
                        seat,
                        CheatKind::RiichiLockedWrongDiscard,
                        "riichi-locked player attempted tedashi discard",
                        offending_payload,
                    );
                    return Err(P2pError::CheatDetected(ev));
                }

                // 4. Riichi declaration legality checks (before any state mutation).
                if declare_riichi {
                    if self.board.riichi_declared[seat as usize] {
                        return Err(P2pError::InvalidTransition(
                            "seat has already declared riichi",
                        ));
                    }
                    if self.board.scores[seat as usize] < 1000 {
                        return Err(P2pError::InvalidTransition(
                            "insufficient score to declare riichi",
                        ));
                    }
                    if self.board.remaining_draws() < self.num_players as usize {
                        return Err(P2pError::InvalidTransition(
                            "insufficient remaining draws to declare riichi",
                        ));
                    }
                    let is_closed = self.board.melds[seat as usize]
                        .iter()
                        .all(|m| !m.opened && m.meld_type == MeldType::Ankan);
                    if !is_closed {
                        return Err(P2pError::InvalidTransition(
                            "cannot declare riichi with open melds",
                        ));
                    }
                }

                // Stage all discard mutations onto `cand_board`.
                let slot = proof.slot as usize;
                let s_idx = seat as usize;
                let mut cand_board = self.board.clone();
                cand_board.slot_spent[slot] = true;
                cand_board.slot_public_tid[slot] = Some(proof.tid);
                cand_board.ippatsu_eligible[s_idx] = false;

                let is_double_riichi = declare_riichi
                    && cand_board.first_turn_uninterrupted
                    && cand_board.discards_made[s_idx] == 0;
                if declare_riichi {
                    cand_board.riichi_pending = Some(seat);
                    let remaining_slots: Vec<usize> = cand_board
                        .slot_owner
                        .iter()
                        .enumerate()
                        .filter_map(|(sl, &ow)| {
                            (ow == Some(seat) && !cand_board.slot_spent[sl]).then_some(sl)
                        })
                        .collect();
                    cand_board.riichi_audit_slots[s_idx] =
                        Some((remaining_slots, cand_board.melds_packed[s_idx].clone()));
                }

                cand_board.rivers[s_idx].push((proof.tid, tsumogiri, declare_riichi));
                let input_src = u8::from(self.roles[s_idx] != SeatRole::OnlineHuman);
                cand_board.event_words.push(EventWord32::dahai(
                    seat,
                    proof.tid,
                    tsumogiri,
                    declare_riichi,
                    0,
                    input_src,
                    0,
                ));

                if cand_board.riichi_pending == Some(seat) {
                    cand_board.scores[s_idx] -= 1000;
                    cand_board.riichi_sticks += 1;
                    cand_board.riichi_declared[s_idx] = true;
                    cand_board.double_riichi_declared[s_idx] = is_double_riichi;
                    cand_board.ippatsu_eligible[s_idx] = true;
                    cand_board.riichi_pending = None;
                    cand_board
                        .event_words
                        .push(EventWord32::riichi_accepted(seat));
                }

                cand_board.discards_made[s_idx] = cand_board.discards_made[s_idx].saturating_add(1);
                if cand_board.first_turn_uninterrupted
                    && cand_board
                        .discards_made
                        .iter()
                        .take(self.num_players as usize)
                        .all(|&c| c >= 1)
                {
                    cand_board.first_turn_uninterrupted = false;
                }

                if cand_board.remaining_draws() == 0 {
                    return self.finish_exhaustive_draw_atomic(
                        cand_board,
                        Some((seat, proof.slot)),
                        rng,
                    );
                }

                let next_seat = (seat + 1) % self.num_players;
                let draw_slot = cand_board.live_cursor;
                let draw_slot_u8 = u8::try_from(draw_slot)
                    .map_err(|_| P2pError::InvalidTransition("draw slot index out of range"))?;
                if draw_slot >= cand_board.slot_owner.len() {
                    return Err(P2pError::InvalidTransition("draw cursor out of bounds"));
                }
                cand_board.live_cursor += 1;
                cand_board.slot_owner[draw_slot] = Some(next_seat);
                cand_board.slot_opened[draw_slot] = true;
                cand_board.last_drawn_slot[next_seat as usize] = Some(draw_slot);
                cand_board.last_draw_was_rinshan[next_seat as usize] = false;
                cand_board.current_seat = next_seat;
                cand_board.waiting_response_on = None;
                let ev_idx = cand_board.event_words.len();
                cand_board
                    .event_words
                    .push(EventWord32::tsumo(next_seat, 0xFF, false));
                cand_board.draw_event_slots.push((ev_idx, draw_slot));

                let next_rev = self
                    .revision
                    .checked_add(1)
                    .ok_or(P2pError::InvalidTransition("revision counter overflow"))?;
                let qc = self.collect_and_verify_qc(self.epoch, next_rev, &cand_board)?;
                let pending_private_msgs = if self.roles[next_seat as usize]
                    == SeatRole::OnlineHuman
                    && self.integrity_mode == P2pIntegrityMode::CryptographicQuorumVerified
                {
                    Some(self.collect_private_draw_messages(
                        &qc,
                        &cand_board,
                        draw_slot,
                        next_seat,
                        rng,
                    )?)
                } else {
                    None
                };
                let pending_local_draw = if self.roles[next_seat as usize] == SeatRole::OnlineHuman
                    && self.integrity_mode == P2pIntegrityMode::SingleSurvivorUnrated
                {
                    Some(
                        self.peers
                            .get(&next_seat)
                            .ok_or(P2pError::SeatNotActive { seat: next_seat })?
                            .read_single_survivor_slot(draw_slot)?,
                    )
                } else {
                    None
                };
                let cur_kyoku_index = self.completed_kyokus.len() as u32;

                // Pre-validate QC across ALL online peers before mutating any peer or delivering private draws.
                for &hs in &online {
                    self.peers
                        .get(&hs)
                        .ok_or(P2pError::SeatNotActive { seat: hs })?
                        .validate_apply_quorum_certificate_with_overrides(
                            &qc,
                            &cand_board,
                            false,
                            cur_kyoku_index,
                            cur_kyoku_index,
                            None,
                            self.integrity_mode,
                            None,
                        )?;
                }

                // Deliver private draw to `next_seat`'s isolated node before flipping committed state.
                if let Some(msgs) = pending_private_msgs {
                    let r_peer = self
                        .peers
                        .get_mut(&next_seat)
                        .ok_or(P2pError::SeatNotActive { seat: next_seat })?;
                    let _ = r_peer.receive_private_slot_shares(draw_slot_u8, &msgs)?;
                } else if let Some((tid, d_proof)) = pending_local_draw {
                    let r_peer = self
                        .peers
                        .get_mut(&next_seat)
                        .ok_or(P2pError::SeatNotActive { seat: next_seat })?;
                    r_peer.insert_own_slot(draw_slot_u8, tid, d_proof);
                }

                for &hs in &online {
                    if let Err(e) = self
                        .peers
                        .get_mut(&hs)
                        .ok_or(P2pError::SeatNotActive { seat: hs })
                        .and_then(|p| {
                            p.apply_quorum_certificate(
                                qc.clone(),
                                cand_board.clone(),
                                false,
                                cur_kyoku_index,
                            )
                        })
                    {
                        if let Some(r_peer) = self.peers.get_mut(&next_seat) {
                            r_peer.remove_spent_own_slot(draw_slot_u8);
                        }
                        return Err(e);
                    }
                }
                if let Some(actor_peer) = self.peers.get_mut(&seat) {
                    actor_peer.remove_spent_own_slot(proof.slot);
                }
                self.board = cand_board;
                self.revision = next_rev;
                self.quorum_log.push(qc.clone());
                Ok(qc)
            }
            VerifiedSeatAction::Tsumo {
                seat,
                concealed_proofs,
                signature,
            } => {
                if seat >= self.num_players
                    || seat != self.board.current_seat
                    || self.board.waiting_response_on.is_some()
                {
                    return Err(P2pError::SeatNotActive { seat });
                }
                if concealed_proofs.len() > MAX_CONCEALED_PROOFS {
                    return Err(P2pError::InvalidTransition(
                        "concealed_proofs exceeds maximum length",
                    ));
                }
                let win_slot = self.board.last_drawn_slot[seat as usize]
                    .ok_or(P2pError::InvalidTransition("missing drawn slot for tsumo"))?;
                let win_proof = concealed_proofs
                    .iter()
                    .find(|p| p.slot as usize == win_slot)
                    .copied()
                    .ok_or(P2pError::InvalidTransition(
                        "winning slot missing from proofs",
                    ))?;

                let is_bot_seat = matches!(
                    self.roles[seat as usize],
                    SeatRole::InitialBot | SeatRole::DisconnectedBotTakeover
                );
                let offending_payload = if !is_bot_seat {
                    if bot_approval.is_some() {
                        return Err(P2pError::InvalidTransition(
                            "online human seat cannot act via BotTurnApproval",
                        ));
                    }
                    let payload = tsumo_signing_payload(
                        &self.match_id,
                        self.epoch,
                        self.revision,
                        seat,
                        &win_proof,
                        &concealed_proofs,
                    );
                    if !ml_dsa87_verify(
                        &self.identities[seat as usize].ml_dsa_pubkey,
                        &payload,
                        &signature,
                    ) {
                        // Do NOT slash `seat` on an unauthenticated signature failure (prevents framing).
                        return Err(P2pError::InvalidSignature {
                            seat,
                            reason: "invalid ML-DSA-87 signature on tsumo",
                        });
                    }
                    let mut evidence_bytes =
                        Vec::with_capacity(payload.len() + signature.as_bytes().len());
                    evidence_bytes.extend_from_slice(&payload);
                    evidence_bytes.extend_from_slice(signature.as_bytes());
                    evidence_bytes
                } else {
                    let Some(approval) = bot_approval else {
                        return Err(P2pError::InvalidSignature {
                            seat,
                            reason: "bot seat tsumo requires quorum BotTurnApproval",
                        });
                    };
                    let reconstructed = VerifiedSeatAction::Tsumo {
                        seat,
                        concealed_proofs: concealed_proofs.clone(),
                        signature,
                    };
                    verify_bot_turn_approval(
                        &self.match_id,
                        &self.identities,
                        &self.roles,
                        self.epoch,
                        self.revision,
                        &reconstructed,
                        &approval,
                    )?;
                    canonical_bot_action_payload(
                        &self.match_id,
                        self.epoch,
                        self.revision,
                        &reconstructed,
                    )?
                    .1
                };

                // C1: Enforce exact length, uniqueness, slot-set equality, and `win_proof` inclusion
                // BEFORE running any P-384 curve opening checks (prevents u8 count wraparound and DoS).
                let expected_slots: HashSet<usize> = self
                    .board
                    .slot_owner
                    .iter()
                    .enumerate()
                    .filter_map(|(sl, &ow)| {
                        (ow == Some(seat) && !self.board.slot_spent[sl]).then_some(sl)
                    })
                    .collect();
                if concealed_proofs.len() != expected_slots.len() {
                    if is_bot_seat {
                        return Err(P2pError::InvalidTransition(
                            "bot action has invalid concealed hand proof count on Tsumo",
                        ));
                    }
                    let ev = self.raise_slash(
                        seat,
                        CheatKind::IllegalWinClaim,
                        format!(
                            "invalid concealed hand proof count {} (expected {}) on Tsumo",
                            concealed_proofs.len(),
                            expected_slots.len()
                        ),
                        offending_payload,
                    );
                    return Err(P2pError::CheatDetected(ev));
                }
                let mut given_slots = HashSet::with_capacity(expected_slots.len());
                for p in &concealed_proofs {
                    if !given_slots.insert(p.slot as usize) {
                        if is_bot_seat {
                            return Err(P2pError::InvalidTransition(
                                "bot action has duplicate concealed hand slot proof on Tsumo",
                            ));
                        }
                        let ev = self.raise_slash(
                            seat,
                            CheatKind::IllegalWinClaim,
                            format!("duplicate concealed hand slot proof {} on Tsumo", p.slot),
                            offending_payload,
                        );
                        return Err(P2pError::CheatDetected(ev));
                    }
                }
                if expected_slots != given_slots || !concealed_proofs.contains(&win_proof) {
                    if is_bot_seat {
                        return Err(P2pError::InvalidTransition(
                            "bot action has incomplete or mismatched concealed hand slot proofs on Tsumo",
                        ));
                    }
                    let ev = self.raise_slash(
                        seat,
                        CheatKind::IllegalWinClaim,
                        "incomplete or mismatched concealed hand slot proofs on Tsumo",
                        offending_payload,
                    );
                    return Err(P2pError::CheatDetected(ev));
                }

                for p in &concealed_proofs {
                    self.verify_proof_and_ownership(seat, p, &offending_payload, !is_bot_seat)?;
                }

                self.settle_verified_tsumo_atomic(
                    seat,
                    &concealed_proofs,
                    win_proof.tid,
                    &offending_payload,
                    !is_bot_seat,
                    rng,
                )
            }
            _ => Err(P2pError::InvalidTransition(
                "unsupported turn action variant",
            )),
        }
    }

    /// Execute one automatic deterministic step (`Tsumo` win if legal, otherwise non-riichi tsumogiri
    /// discard) for whichever seat is currently acting. Online human seats sign with their own
    /// isolated [`P2pPeerNode`]; bot-controlled seats reveal strictly through quorum public slot
    /// shares and obtain a quorum-signed [`BotTurnApproval`].
    pub fn step_default_turn(
        &mut self,
        rng: &mut impl CryptoRng,
    ) -> Result<QuorumCertificate, P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        let seat = self.board.current_seat;
        let is_human = self.roles.get(seat as usize) == Some(&SeatRole::OnlineHuman);
        let drawn_slot = self.board.last_drawn_slot[seat as usize]
            .ok_or(P2pError::InvalidTransition("missing drawn slot"))?;
        let hand = if is_human {
            self.current_unspent_hand_slots(seat)?
        } else {
            self.public_unlock_unspent_bot_hand_slots_cached(seat)?
        };
        let &(_, drawn_tid, drawn_proof) =
            hand.iter().find(|&&(sl, _, _)| sl == drawn_slot).ok_or(
                P2pError::InvalidTransition("drawn slot not in unspent hand"),
            )?;

        let tiles_u8: Vec<u8> = hand.iter().map(|&(_, tid, _)| tid).collect();
        let inner = if evaluate_tsumo_win_on_board(
            &self.board,
            self.num_players,
            self.rule,
            seat,
            &tiles_u8,
            drawn_tid,
            &[],
        )
        .is_some()
        {
            let proofs: Vec<TileSlotProof> = hand.iter().map(|&(_, _, pr)| pr).collect();
            self.sign_tsumo_action(seat, &drawn_proof, proofs)
        } else {
            self.sign_discard_action(seat, drawn_proof, true, false)
        };

        if is_human {
            self.submit_turn_action(inner, rng)
        } else {
            let approval = self.approve_bot_action(seat, &inner)?;
            self.submit_bot_turn_action(inner, approval, rng)
        }
    }

    fn settle_verified_tsumo_atomic(
        &mut self,
        seat: u8,
        proofs: &[TileSlotProof],
        win_tid: u8,
        offending_payload: &[u8],
        allow_slash: bool,
        rng: &mut impl CryptoRng,
    ) -> Result<QuorumCertificate, P2pError> {
        let tids: Vec<u8> = proofs.iter().map(|p| p.tid).collect();
        // Validate the winning hand BEFORE mutating `slot_public_tid` or unlocking ura-dora.
        let Some(base_win_res) = evaluate_tsumo_win_on_board(
            &self.board,
            self.num_players,
            self.rule,
            seat,
            &tids,
            win_tid,
            &[],
        ) else {
            if !allow_slash {
                return Err(P2pError::InvalidTransition(
                    "bot action claimed Tsumo without a valid winning hand / yaku",
                ));
            }
            let ev = self.raise_slash(
                seat,
                CheatKind::IllegalWinClaim,
                format!("seat {seat} claimed Tsumo without a valid winning hand / yaku"),
                offending_payload.to_vec(),
            );
            return Err(P2pError::CheatDetected(ev));
        };

        let mut cand_board = self.board.clone();
        cand_board.kyoku_settled = true;
        for pr in proofs {
            cand_board.slot_public_tid[pr.slot as usize] = Some(pr.tid);
        }
        let is_oya = seat == cand_board.oya;

        // Open kyoku-end audit window on hosted peers across concealed-riichi audit, ura-dora
        // opening, and full-deck bijection verification, restoring unconditionally afterward.
        self.settling_verified_win = true;
        self.set_peers_kyoku_audit_open(true);
        let settle_prep = (|| -> Result<(BkrKyoku, bool, bool), P2pError> {
            let riichi_violations =
                self.run_kyoku_concealed_riichi_audit_collect(&mut cand_board)?;
            let culprits: Vec<u8> = riichi_violations.iter().map(|ev| ev.culprit_seat).collect();
            let chombo_deltas = compute_chombo_deltas(self.num_players, cand_board.oya, &culprits);

            // If the Tsumo claimant themselves declared an illegal non-tenpai concealed Riichi,
            // void the win, apply Tenhou-style mangan chombo penalty, and advance cleanly (no deadlock).
            if culprits.contains(&seat) {
                let np = self.num_players as usize;
                for (score, &delta) in cand_board
                    .scores
                    .iter_mut()
                    .zip(chombo_deltas.iter())
                    .take(np)
                {
                    *score += delta;
                }
                cand_board
                    .event_words
                    .push(EventWord32::ryukyoku(0, DrawReason::Exhaustive));
                let draw_rec = SettlementDraw {
                    reason: DrawReason::Exhaustive,
                    tenpai_mask: 0,
                    nagashi_mask: 0,
                    deltas: chombo_deltas,
                };
                let bkr_kyoku = self.build_completed_kyoku(
                    &mut cand_board,
                    vec![KyokuSettlement::Draw(draw_rec)],
                )?;
                return Ok((bkr_kyoku, false, true));
            }

            let mut ura_tids = [0xFFu8; 5];
            let mut ura_vec = Vec::new();
            if cand_board.riichi_declared[seat as usize] && self.rule.ura_dora_enabled {
                for (i, &u_slot) in self
                    .layout
                    .ura_slots
                    .iter()
                    .take(cand_board.dora_indicators.len())
                    .enumerate()
                {
                    let utid = self.resolve_and_cache_public_slot(&mut cand_board, u_slot)?;
                    ura_tids[i] = utid;
                    ura_vec.push(utid);
                }
            }
            let win_res = if ura_vec.is_empty() {
                base_win_res
            } else {
                evaluate_tsumo_win_on_board(
                    &cand_board,
                    self.num_players,
                    self.rule,
                    seat,
                    &tids,
                    win_tid,
                    &ura_vec,
                )
                .ok_or(P2pError::InvalidTransition(
                    "tsumo evaluation failed after revealing ura-dora",
                ))?
            };

            let yakuman_mult = if win_res.yakuman {
                self.rule.effective_yakuman_count(&win_res.yaku).max(1)
            } else {
                0
            };
            let han_for_score: u8 = if yakuman_mult > 0 {
                yakuman_mult.saturating_mul(13)
            } else if win_res.han >= 13 {
                if self.rule.kazoe_yakuman { 13 } else { 12 }
            } else {
                win_res.han as u8
            };
            let sc = calculate_score_with_options(
                han_for_score,
                win_res.fu.min(255) as u8,
                is_oya,
                true,
                u32::from(cand_board.honba),
                self.num_players,
                self.rule.kiriage_mangan,
                self.rule.honba_unit,
            );
            let np = self.num_players as usize;
            let mut deltas = [0i32; 4];
            let mut total_paid = 0i32;
            let oya = cand_board.oya as usize;
            for (opp, (delta, score)) in deltas
                .iter_mut()
                .zip(cand_board.scores.iter_mut())
                .enumerate()
                .take(np)
            {
                if opp == seat as usize {
                    continue;
                }
                let opp_is_oya = opp == oya;
                // H3: `calculate_score_with_options` reports dealer's all-pay per child in `pay_tsumo_ko`;
                // `pay_tsumo_oya` applies strictly when a non-dealer wins and `opp` is the dealer.
                let pay = (if !is_oya && opp_is_oya {
                    sc.pay_tsumo_oya
                } else {
                    sc.pay_tsumo_ko
                }) as i32;
                *delta = -pay;
                *score -= pay;
                total_paid += pay;
            }
            let stick_pts = (cand_board.riichi_sticks as i32) * 1000;
            deltas[seat as usize] = total_paid + stick_pts;
            cand_board.scores[seat as usize] += total_paid + stick_pts;
            cand_board.riichi_sticks = 0;

            // If a non-winning seat declared fake concealed Riichi, settle the honest Tsumo AND
            // apply that culprit's zero-sum mangan chombo penalty alongside its SlashEvidence.
            if !culprits.is_empty() {
                for ((score, delta), &c_delta) in cand_board
                    .scores
                    .iter_mut()
                    .zip(deltas.iter_mut())
                    .zip(chombo_deltas.iter())
                    .take(np)
                {
                    *score += c_delta;
                    *delta += c_delta;
                }
            }

            cand_board
                .event_words
                .push(EventWord32::hora(seat, win_tid, 0));

            let mut closed_counts = [0u8; 34];
            for &t in &tids {
                let idx = usize::from(t >> 2);
                if idx >= 34 {
                    return Err(P2pError::InvalidTransition("tile id out of range"));
                }
                closed_counts[idx] = closed_counts[idx].saturating_add(1);
            }
            let decomp = pack_winning_decomp(
                &closed_counts,
                &cand_board.melds_packed[seat as usize],
                win_tid >> 2,
            );
            let (dora_count, aka_count, ura_count) = count_dora_aka_ura(
                &tids,
                &cand_board.melds[seat as usize],
                &cand_board.dora_indicators,
                &ura_vec,
                &self.rule,
                self.num_players == 3,
                yakuman_mult > 0,
            );
            let win_rec = SettlementWin {
                winner: seat,
                target: seat,
                pao_seat: 0xFF,
                han: win_res.han.min(255) as u8,
                fu: win_res.fu.min(255) as u8,
                yakuman_mult,
                dora_count,
                aka_count,
                ura_count,
                kita_count: 0,
                win_tid,
                ura_tids,
                yaku_mask: YakuMask64::from_yaku_ids(&win_res.yaku),
                decomp,
                deltas,
            };
            let bkr_kyoku =
                self.build_completed_kyoku(&mut cand_board, vec![KyokuSettlement::Win(win_rec)])?;
            Ok((bkr_kyoku, is_oya, false))
        })();
        self.set_peers_kyoku_audit_open(false);
        self.settling_verified_win = false;
        let (bkr_kyoku, renchan, is_draw) = settle_prep?;
        self.commit_kyoku_end_and_advance(cand_board, None, bkr_kyoku, renchan, is_draw, rng)
    }

    fn finish_exhaustive_draw_atomic(
        &mut self,
        mut cand_board: PublicKyokuBoard,
        spent_discard: Option<(u8, u8)>,
        rng: &mut impl CryptoRng,
    ) -> Result<QuorumCertificate, P2pError> {
        cand_board.kyoku_settled = true;
        self.set_peers_kyoku_audit_open(true);
        let draw_prep = (|| -> Result<(BkrKyoku, bool), P2pError> {
            let riichi_violations =
                self.run_kyoku_concealed_riichi_audit_collect(&mut cand_board)?;
            let np = self.num_players as usize;

            if !riichi_violations.is_empty() {
                // Fake concealed Riichi caught at kyoku end: SlashEvidence is already recorded;
                // apply zero-sum Tenhou mangan chombo penalty and advance kyoku cleanly (no deadlock).
                let culprits: Vec<u8> =
                    riichi_violations.iter().map(|ev| ev.culprit_seat).collect();
                let chombo_deltas =
                    compute_chombo_deltas(self.num_players, cand_board.oya, &culprits);
                for (score, &delta) in cand_board
                    .scores
                    .iter_mut()
                    .zip(chombo_deltas.iter())
                    .take(np)
                {
                    *score += delta;
                }
                cand_board
                    .event_words
                    .push(EventWord32::ryukyoku(0, DrawReason::Exhaustive));
                let draw_rec = SettlementDraw {
                    reason: DrawReason::Exhaustive,
                    tenpai_mask: 0,
                    nagashi_mask: 0,
                    deltas: chombo_deltas,
                };
                let bkr_kyoku = self.build_completed_kyoku(
                    &mut cand_board,
                    vec![KyokuSettlement::Draw(draw_rec)],
                )?;
                return Ok((bkr_kyoku, false));
            }

            let mut tenpai_mask = 0u8;
            let mut tenpai = [false; 4];
            for (s, is_tenpai) in tenpai.iter_mut().enumerate().take(np) {
                let unspent_slots: Vec<usize> = cand_board
                    .slot_owner
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, &owner)| {
                        (owner == Some(s as u8) && !cand_board.slot_spent[slot]).then_some(slot)
                    })
                    .collect();
                let mut counts = [0u8; 34];
                for slot in unspent_slots {
                    let tid = self.resolve_and_cache_public_slot(&mut cand_board, slot)?;
                    let idx = usize::from(tid >> 2);
                    if idx < 34 {
                        counts[idx] = counts[idx].saturating_add(1);
                    }
                }
                let codes = encode34(&counts);
                let n_meld = cand_board.melds_packed[s].len();
                let sh = if self.num_players == 3 {
                    luts().shanten_3p(&counts, &codes, n_meld)
                } else {
                    luts().shanten(&counts, &codes, n_meld)
                };
                if sh <= 0 {
                    tenpai_mask |= 1u8 << s;
                    *is_tenpai = true;
                }
            }

            let deltas = self.rule.distribute_tenpai_pool(&tenpai[..np]);
            for (score, delta) in cand_board.scores.iter_mut().zip(deltas) {
                *score += delta;
            }

            cand_board
                .event_words
                .push(EventWord32::ryukyoku(0, DrawReason::Exhaustive));

            let draw_rec = SettlementDraw {
                reason: DrawReason::Exhaustive,
                tenpai_mask,
                nagashi_mask: 0,
                deltas,
            };
            let bkr_kyoku =
                self.build_completed_kyoku(&mut cand_board, vec![KyokuSettlement::Draw(draw_rec)])?;
            let oya_tenpai = tenpai[cand_board.oya as usize];
            Ok((bkr_kyoku, oya_tenpai))
        })();
        self.set_peers_kyoku_audit_open(false);
        let (bkr_kyoku, oya_tenpai) = draw_prep?;
        self.commit_kyoku_end_and_advance(
            cand_board,
            spent_discard,
            bkr_kyoku,
            oya_tenpai,
            true,
            rng,
        )
    }

    fn commit_kyoku_end_and_advance(
        &mut self,
        mut settled_board: PublicKyokuBoard,
        spent_discard: Option<(u8, u8)>,
        bkr_kyoku: BkrKyoku,
        renchan: bool,
        is_draw: bool,
        rng: &mut impl CryptoRng,
    ) -> Result<QuorumCertificate, P2pError> {
        let next_hand = self.rule.next_dealer_and_wind(
            self.game_mode_id(),
            &settled_board.scores,
            settled_board.oya,
            settled_board.round_wind,
            renchan,
            false,
        );
        let match_ends = next_hand.is_none();

        if match_ends && settled_board.riichi_sticks > 0 {
            let deposit_deltas = self
                .rule
                .distribute_end_game_deposit(&settled_board.scores, settled_board.riichi_sticks);
            for (s, score) in settled_board.scores.iter_mut().enumerate().take(4) {
                *score += deposit_deltas[s];
            }
            settled_board.riichi_sticks = 0;
        }

        settled_board.kyoku_settled = true;
        settled_board.is_done = match_ends;
        let cur_kyoku_index = self.completed_kyokus.len() as u32;
        let end_rev = self
            .revision
            .checked_add(1)
            .ok_or(P2pError::InvalidTransition("revision counter overflow"))?;
        let end_qc = self.collect_and_verify_qc(self.epoch, end_rev, &settled_board)?;

        let next_transition = if let Some((next_oya, next_wind)) = next_hand {
            let next_honba = if renchan || is_draw {
                settled_board.honba.saturating_add(1)
            } else {
                0
            };
            let next_rev = end_rev
                .checked_add(1)
                .ok_or(P2pError::InvalidTransition("revision counter overflow"))?;
            let next_kyoku_index = cur_kyoku_index
                .checked_add(1)
                .ok_or(P2pError::InvalidTransition("kyoku counter overflow"))?;
            let staged_next = self.stage_kyoku_shuffle_and_deal(
                next_kyoku_index,
                next_wind,
                next_oya,
                next_honba,
                settled_board.riichi_sticks,
                settled_board.scores.clone(),
                rng,
            )?;
            let next_qc = self.collect_and_verify_qc(self.epoch, next_rev, &staged_next.board)?;
            Some((staged_next, next_qc))
        } else {
            None
        };

        // Phase 1: Pre-validate both `end_qc` and any `next_transition` across EVERY online peer
        // before mutating any peer so peer revisions never diverge on partial failure.
        let online = self.online_human_seats();
        for &hs in &online {
            self.peers
                .get(&hs)
                .ok_or(P2pError::SeatNotActive { seat: hs })?
                .validate_apply_quorum_certificate_with_overrides(
                    &end_qc,
                    &settled_board,
                    match_ends,
                    cur_kyoku_index,
                    cur_kyoku_index,
                    None,
                    self.integrity_mode,
                    None,
                )?;
        }
        if let Some((ref staged_next, ref next_qc)) = next_transition {
            self.validate_staged_kyoku_setup(
                &online,
                staged_next,
                next_qc,
                Some((end_qc.epoch, end_qc.revision)),
            )?;
        }

        // Phase 2: Commit ending kyoku QC across every online peer and session state.
        for &hs in &online {
            self.peers
                .get_mut(&hs)
                .ok_or(P2pError::SeatNotActive { seat: hs })?
                .apply_quorum_certificate(
                    end_qc.clone(),
                    settled_board.clone(),
                    match_ends,
                    cur_kyoku_index,
                )?;
        }
        if let Some((actor, slot_u8)) = spent_discard
            && let Some(actor_peer) = self.peers.get_mut(&actor)
        {
            actor_peer.remove_spent_own_slot(slot_u8);
        }
        self.completed_kyokus.push(bkr_kyoku);
        self.quorum_log.push(end_qc.clone());
        self.revision = end_rev;
        self.board = settled_board;

        if let Some((staged_next, next_qc)) = next_transition {
            self.commit_staged_kyoku_setup(staged_next, next_qc.clone())?;
            Ok(next_qc)
        } else {
            self.is_done = true;
            Ok(end_qc)
        }
    }

    /// **Post-Kyoku Cryptographic Audit**:
    /// Guarded to execute only once the kyoku has actually settled (`board.kyoku_settled`,
    /// `board.is_done`, `self.is_done`, or `self.settling_verified_win`), preventing mid-kyoku
    /// and Haitei-turn leakage of concealed riichi hands.
    /// Evaluates ALL riichi seats and records verifiable `SlashEvidence` for every violator.
    pub fn audit_kyoku_concealed_riichi(&mut self) -> Result<(), P2pError> {
        if !self.board.kyoku_settled
            && !self.board.is_done
            && !self.is_done
            && !self.settling_verified_win
        {
            return Err(P2pError::InvalidTransition(
                "cannot audit concealed riichi hands before kyoku end",
            ));
        }
        let mut snapshot = self.board.clone();
        let prev_open = self.settling_verified_win;
        self.set_peers_kyoku_audit_open(true);
        let res = self.run_kyoku_concealed_riichi_audit_collect(&mut snapshot);
        self.set_peers_kyoku_audit_open(prev_open);
        let violations = res?;
        if let Some(first) = violations.into_iter().next() {
            return Err(P2pError::CheatDetected(first));
        }
        Ok(())
    }

    fn run_kyoku_concealed_riichi_audit_collect(
        &mut self,
        board: &mut PublicKyokuBoard,
    ) -> Result<Vec<SlashEvidence>, P2pError> {
        let np = self.num_players as usize;
        let mut violations: Vec<SlashEvidence> = Vec::new();
        for s in 0..np {
            let Some((slots, melds_at_riichi)) = board.riichi_audit_slots[s].clone() else {
                continue;
            };
            let mut counts = [0u8; 34];
            let mut revealed_tids = Vec::with_capacity(slots.len());
            for &sl in &slots {
                let tid = self.resolve_and_cache_public_slot(board, sl)?;
                let idx = usize::from(tid >> 2);
                if idx < 34 {
                    counts[idx] = counts[idx].saturating_add(1);
                }
                revealed_tids.push(tid);
            }
            let codes = encode34(&counts);
            let sh = if self.num_players == 3 {
                luts().shanten_3p(&counts, &codes, melds_at_riichi.len())
            } else {
                luts().shanten(&counts, &codes, melds_at_riichi.len())
            };
            if sh > 0 {
                let mut offending = Vec::with_capacity(24 + slots.len() * 3);
                offending.extend_from_slice(b"Bakkai-P2P-RIICHI-AUDIT-v1:");
                offending.push(s as u8);
                offending.extend_from_slice(&(slots.len() as u32).to_le_bytes());
                for (&sl, &tid) in slots.iter().zip(revealed_tids.iter()) {
                    offending.extend_from_slice(&(sl as u16).to_le_bytes());
                    offending.push(tid);
                }
                offending.extend_from_slice(&(sh as i32).to_le_bytes());
                let ev = self.raise_slash(
                    s as u8,
                    CheatKind::IllegalConcealedRiichi,
                    format!("seat {s} declared fake concealed Riichi with shanten={sh} (> 0)"),
                    offending,
                );
                violations.push(ev);
            }
        }
        Ok(violations)
    }

    /// Inspect signed [`CommonLockRevealMsg`] reveals against the recorded Stage A deck transitions
    /// and classify each seat as `Valid`, `Invalid`, or `MissingReveal`.
    /// - Returns the first authenticated `Invalid` seat if any seat's reveal fails verification.
    /// - Otherwise, if and only if exactly one seat withheld its reveal (`missing.len() == 1`),
    ///   attributes sabotage to that seat rather than `0xFF`. When two or more seats withheld
    ///   reveals (even if one is offline), returns `None` so an honest online seat is never framed
    ///   for an offline seat's Stage A tampering.
    ///
    /// Unauthenticated messages (invalid signature) are ignored so honest seats cannot be framed.
    pub fn attribute_stage_a_sabotage(&self, reveals: &[CommonLockRevealMsg]) -> Option<u8> {
        let kyoku_index = self.board.completed_kyokus_len;
        let mut statuses: Vec<(u8, StageARevealStatus)> =
            Vec::with_capacity(self.stage_a_transitions.len());
        for rec in &self.stage_a_transitions {
            let mut status = StageARevealStatus::MissingReveal;
            for msg in reveals.iter().filter(|m| m.seat == rec.seat) {
                if verify_common_lock_reveal_msg(
                    &self.match_id,
                    &self.identities,
                    self.epoch,
                    kyoku_index,
                    rec.seat,
                    msg,
                )
                .is_err()
                {
                    continue;
                }
                if verify_stage_a_transition(
                    rec.seat,
                    &rec.common_lock_commit,
                    &msg.common_lock,
                    &rec.in_deck,
                    &rec.out_deck,
                )
                .is_err()
                {
                    status = StageARevealStatus::Invalid;
                    break;
                }
                status = StageARevealStatus::Valid;
            }
            statuses.push((rec.seat, status));
        }
        if let Some(&(seat, _)) = statuses
            .iter()
            .find(|&&(_, st)| st == StageARevealStatus::Invalid)
        {
            return Some(seat);
        }
        let missing: Vec<u8> = statuses
            .iter()
            .filter_map(|&(seat, st)| (st == StageARevealStatus::MissingReveal).then_some(seat))
            .collect();
        if missing.len() == 1 {
            return Some(missing[0]);
        }
        None
    }

    fn build_completed_kyoku(
        &mut self,
        board: &mut PublicKyokuBoard,
        settlements: Vec<KyokuSettlement>,
    ) -> Result<BkrKyoku, P2pError> {
        let num_slots = if self.num_players == 3 { 108 } else { 136 };
        let mut wall_tids = Vec::with_capacity(num_slots);
        for slot in 0..num_slots {
            wall_tids.push(self.resolve_and_cache_public_slot(board, slot)?);
        }
        // Post-Kyoku Full-Deck Bijection Audit: on mismatch, collect signed Stage A `common_lock`
        // reveals to attribute tampering to the exact malicious seat rather than always `0xFF`.
        let mut sorted_wall = wall_tids.clone();
        sorted_wall.sort_unstable();
        if sorted_wall != canonical_tile_ids(self.num_players) {
            let mut reveals = Vec::new();
            for &hs in &self.online_human_seats() {
                if let Some(peer) = self.peers.get(&hs)
                    && let Ok(msg) = peer.reveal_common_lock_msg()
                {
                    reveals.push(msg);
                }
            }
            let culprit = self.attribute_stage_a_sabotage(&reveals).unwrap_or(0xFF);
            let ev = self.raise_slash(
                culprit,
                CheatKind::EscrowProtocolFault,
                if culprit == 0xFF {
                    "post-kyoku full-deck bijection audit failed: wall is not a canonical tile permutation".to_owned()
                } else {
                    format!(
                        "post-kyoku full-deck bijection audit failed: Stage A transition mismatch attributed to seat {culprit}"
                    )
                },
                wall_tids,
            );
            return Err(P2pError::CheatDetected(ev));
        }

        let mut start_scores = [0i32; 4];
        for (i, &sc) in board.start_scores.iter().take(4).enumerate() {
            start_scores[i] = sc;
        }
        let mut unmasked_words = board.event_words.clone();
        for &(ev_idx, slot) in &board.draw_event_slots {
            if let Some(w) = unmasked_words.get_mut(ev_idx)
                && matches!(w.opcode(), EventOpcode::Tsumo | EventOpcode::RinshanTsumo)
            {
                let &tid = wall_tids.get(slot).ok_or(P2pError::InvalidTransition(
                    "draw_event_slots entry references out-of-bounds wall slot",
                ))?;
                let rinshan = w.opcode() == EventOpcode::RinshanTsumo;
                *w = EventWord32::tsumo(w.actor(), tid, rinshan);
            }
        }
        let events: Vec<EventWord32> = unmasked_words
            .into_iter()
            .filter(|w| w.opcode() as u8 != 15)
            .collect();
        let init_dora0 =
            board
                .dora_indicators
                .first()
                .copied()
                .ok_or(P2pError::InvalidTransition(
                    "missing initial dora indicator",
                ))?;

        Ok(BkrKyoku {
            round_wind: board.round_wind,
            hand_number: board.oya,
            dealer: board.oya,
            honba: u16::from(board.honba),
            riichi_sticks: u16::try_from(board.initial_riichi_sticks).unwrap_or(u16::MAX),
            cut_dice: [1, 1],
            cut_side: 0,
            cut_stack_from_right: 0,
            init_dora_tids: vec![init_dora0],
            start_scores,
            wall_tids,
            flags: 0,
            events,
            settlements,
        })
    }

    fn game_mode_id(&self) -> u8 {
        match (self.num_players, self.round_mode.as_str()) {
            (4, "single") => 0,
            (4, "east") => 1,
            (4, _) => 2,
            (3, "single") => 3,
            (3, "east") => 4,
            _ => 5,
        }
    }

    /// Export the cryptographically verified `.bkr` (`BKR1`) binary replay document,
    /// recording `"p2pIntegrity"` (`"cryptographic_quorum_verified"` vs `"single_survivor_unrated"`),
    /// `"epochHistoryCount"`, and Steam seat bindings in `.bkr` metadata.
    pub fn export_bkr_document(&self) -> Result<BkrDocument, String> {
        let gm = self.game_mode_id();
        let meta = serde_json::json!({
            "matchId": self.match_id,
            "p2pIntegrity": self.integrity_mode.as_str(),
            "cryptoSuite": P2P_CRYPTO_SUITE,
            "finalEpoch": self.epoch,
            "epochHistoryCount": self.epoch_history.len(),
            "quorumCheckpoints": self.quorum_log.len(),
            "slashCount": self.slash_log.len(),
            "seats": self.identities.iter().enumerate().map(|(i, id)| serde_json::json!({
                "seat": id.seat,
                "steamId64": id.steam_id64.to_string(),
                "finalRole": format!("{:?}", self.roles[i]),
            })).collect::<Vec<_>>(),
        });
        let np = self.num_players as usize;
        let mut final_scores = [0i32; 4];
        for (i, &sc) in self.board.scores.iter().take(4).enumerate() {
            final_scores[i] = sc;
        }
        let mut order: Vec<usize> = (0..np).collect();
        order.sort_by_key(|&s| (std::cmp::Reverse(self.board.scores[s]), s));
        let mut final_ranks = [0u8; 4];
        for (rk, &s) in order.iter().enumerate() {
            final_ranks[s] = (rk + 1) as u8;
        }
        Ok(BkrDocument {
            game_mode: gm,
            status: if self.is_done {
                BkrStatus::Completed
            } else {
                BkrStatus::Recording
            },
            config: BkrRecorderConfig::compact_selfplay(),
            started_at_ms: 0,
            ended_at_ms: 0,
            seed: 0,
            seat_dice: [1, 1],
            rule: self.rule,
            metadata: Some(meta),
            kyokus: self.completed_kyokus.clone(),
            final_scores,
            final_ranks,
            sidecar: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;
    use crate::crypto::Scalar384;

    fn test_rng(seed: u64) -> rand::rngs::StdRng {
        rand::rngs::StdRng::seed_from_u64(seed)
    }

    #[test]
    fn four_human_zero_plaintext_wall_and_consecutive_host_disconnects_4_to_3_to_2() {
        let mut rng = test_rng(2026_1201);
        let mut session = P2pMatchSession::new_table(
            "steam-room-4p",
            4,
            "single",
            GameRule::default_tenhou(),
            &[0, 1, 2, 3],
            &mut rng,
        )
        .unwrap();

        assert!(session.has_zero_plaintext_wall_in_ram());
        assert_eq!(session.peers[&0].known_private_slot_count(), 14);
        for s in [1u8, 2, 3] {
            assert_eq!(session.peers[&s].known_private_slot_count(), 13);
        }

        for _ in 0..8 {
            session.step_default_turn(&mut rng).unwrap();
        }
        assert_eq!(
            session.integrity_mode,
            P2pIntegrityMode::CryptographicQuorumVerified
        );

        let split_err = session
            .handle_peer_disconnect(0, &[2, 3], &mut rng)
            .unwrap_err();
        assert_eq!(split_err, P2pError::QuorumNotMet { have: 2, need: 3 });

        let cert1 = session
            .handle_peer_disconnect(0, &[1, 2, 3], &mut rng)
            .unwrap();
        assert_eq!(cert1.new_epoch, 1);
        assert_eq!(cert1.threshold_after, 2);
        assert!(session.has_zero_plaintext_wall_in_ram());

        for _ in 0..8 {
            if !session.is_done {
                session.step_default_turn(&mut rng).unwrap();
            }
        }

        let cert2 = session
            .handle_peer_disconnect(1, &[2, 3], &mut rng)
            .unwrap();
        assert_eq!(cert2.new_epoch, 2);
        assert!(session.has_zero_plaintext_wall_in_ram());

        while !session.is_done {
            session.step_default_turn(&mut rng).unwrap();
        }
        assert_eq!(
            session.integrity_mode,
            P2pIntegrityMode::CryptographicQuorumVerified
        );

        // M11: disconnecting after match completion must fail cleanly without downgrading mode.
        assert_eq!(
            session.handle_peer_disconnect(2, &[3], &mut rng),
            Err(P2pError::InvalidTransition("match already finished"))
        );

        let doc = session.export_bkr_document().unwrap();
        let raw = doc.to_bytes().unwrap();
        let decoded = BkrDocument::from_bytes(&raw).unwrap();
        assert_eq!(decoded.kyokus.len(), 1);
        let meta = decoded.metadata.unwrap();
        assert_eq!(meta["p2pIntegrity"], "cryptographic_quorum_verified");
        assert_eq!(meta["epochHistoryCount"], 2);
    }

    #[test]
    fn option1_two_to_one_single_survivor_unrated_fallback_finishes_seamlessly() {
        let mut rng = test_rng(777);
        let mut session = P2pMatchSession::new_table(
            "steam-friend-2h2b",
            4,
            "single",
            GameRule::default_tenhou(),
            &[0, 1],
            &mut rng,
        )
        .unwrap();
        assert!(session.has_zero_plaintext_wall_in_ram());
        assert_eq!(
            session.integrity_mode,
            P2pIntegrityMode::CryptographicQuorumVerified
        );

        // H8: router refuses reading a bot seat's unspent hand directly.
        assert!(session.current_unspent_hand_slots(2).is_err());

        for _ in 0..6 {
            session.step_default_turn(&mut rng).unwrap();
        }
        let survivor_hand_before: Vec<u8> = session
            .current_unspent_hand_slots(0)
            .unwrap()
            .into_iter()
            .map(|(_, tid, _)| tid)
            .collect();

        let cert = session.handle_peer_disconnect(1, &[0], &mut rng).unwrap();
        assert_eq!(cert.new_epoch, 1);
        assert_eq!(
            session.integrity_mode,
            P2pIntegrityMode::SingleSurvivorUnrated
        );
        assert!(!session.has_zero_plaintext_wall_in_ram());

        let survivor_hand_after: Vec<u8> = session
            .current_unspent_hand_slots(0)
            .unwrap()
            .into_iter()
            .map(|(_, tid, _)| tid)
            .collect();
        assert_eq!(survivor_hand_before, survivor_hand_after);

        while !session.is_done {
            session.step_default_turn(&mut rng).unwrap();
        }
        let doc = session.export_bkr_document().unwrap();
        let raw = doc.to_bytes().unwrap();
        let decoded = BkrDocument::from_bytes(&raw).unwrap();
        let meta = decoded.metadata.unwrap();
        assert_eq!(meta["p2pIntegrity"], "single_survivor_unrated");
    }

    #[test]
    fn cryptographic_anticheat_catches_tile_forgery_and_fake_concealed_riichi() {
        let mut rng = test_rng(9999);
        let mut session = P2pMatchSession::new_table(
            "steam-anticheat-room",
            4,
            "single",
            GameRule::default_tenhou(),
            &[0, 1, 2, 3],
            &mut rng,
        )
        .unwrap();

        let hand0 = session.current_unspent_hand_slots(0).unwrap();
        let drawn_slot = session.board.last_drawn_slot[0].unwrap();
        let (_, real_tid, mut forged_proof) = hand0
            .iter()
            .copied()
            .find(|&(sl, _, _)| sl == drawn_slot)
            .unwrap();
        forged_proof.tid = if real_tid == 52 { 0 } else { 52 };
        let forged_act = session.sign_discard_action(0, forged_proof, true, false);
        let err = session
            .submit_turn_action(forged_act, &mut rng)
            .unwrap_err();
        match err {
            P2pError::CheatDetected(slash) => {
                assert_eq!(slash.culprit_seat, 0);
                assert_eq!(slash.kind, CheatKind::InvalidTileOpening);
                assert_eq!(slash.witness_signatures.len(), 3);
                assert!(
                    verify_slash_evidence(
                        &session.match_id,
                        &session.identities,
                        &session.roles,
                        &slash,
                        3
                    )
                    .is_ok()
                );
            }
            other => panic!("expected CheatDetected(InvalidTileOpening), got {other:?}"),
        }

        let (_, _, valid_proof) = hand0
            .iter()
            .copied()
            .find(|&(sl, _, _)| sl == drawn_slot)
            .unwrap();
        let fake_riichi_act = session.sign_discard_action(0, valid_proof, true, true);
        session
            .submit_turn_action(fake_riichi_act, &mut rng)
            .unwrap();

        // M12: mid-kyoku audit must be rejected.
        assert!(session.audit_kyoku_concealed_riichi().is_err());

        // H-16 (Decision #2): fake concealed Riichi must NEVER deadlock the match; at kyoku end
        // it records verifiable SlashEvidence, applies zero-sum Tenhou mangan chombo, and completes.
        while !session.is_done {
            session.step_default_turn(&mut rng).unwrap();
        }
        assert!(session.is_done);
        let riichi_slash = session
            .slash_log
            .iter()
            .find(|ev| ev.kind == CheatKind::IllegalConcealedRiichi)
            .expect("Post-kyoku audit must record IllegalConcealedRiichi SlashEvidence");
        assert_eq!(riichi_slash.culprit_seat, 0);
        assert_eq!(riichi_slash.witness_signatures.len(), 3);
        assert!(
            verify_slash_evidence(
                &session.match_id,
                &session.identities,
                &session.roles,
                riichi_slash,
                3,
            )
            .is_ok()
        );
        for s in 0..4u8 {
            assert!(
                session.peers[&s]
                    .slash_log()
                    .iter()
                    .any(|ev| ev.kind == CheatKind::IllegalConcealedRiichi),
                "peer {s} must replicate verified IllegalConcealedRiichi slash evidence"
            );
        }
        // Score conservation + seat 0 paid mangan chombo (-12,000 as oya) plus 1,000 riichi stick.
        assert_eq!(session.board.scores.iter().sum::<i32>(), 100_000);
        assert!(
            session.board.scores[0] <= 12_000,
            "seat 0 must suffer oya mangan chombo penalty, got scores={:?}",
            session.board.scores
        );
    }

    #[test]
    fn wall_slot_layout_strictly_disjoint_for_4p_and_3p() {
        for num_players in [3u8, 4u8] {
            let num_slots = if num_players == 3 { 108usize } else { 136usize };
            for oya in 0..num_players {
                let layout = WallSlotLayout::new(num_players, oya);
                let mut seen = HashSet::with_capacity(num_slots);
                let mut haipai_count = 0usize;
                for seat_slots in &layout.haipai_slots {
                    assert_eq!(seat_slots.len(), 13);
                    for &sl in seat_slots {
                        assert!(sl < num_slots);
                        assert!(seen.insert(sl), "duplicate haipai slot {sl}");
                        haipai_count += 1;
                    }
                }
                let expected_live = if num_players == 3 { 55usize } else { 70usize };
                assert_eq!(haipai_count, usize::from(num_players) * 13);
                assert_eq!(layout.live_start, haipai_count);
                assert_eq!(layout.live_end - layout.live_start, expected_live);
                for sl in layout.live_start..layout.live_end {
                    assert!(seen.insert(sl), "live slot {sl} overlaps another region");
                }
                for &sl in &layout.dora_slots {
                    assert!(sl >= layout.live_end && sl < num_slots);
                    assert!(seen.insert(sl), "dora slot {sl} overlaps another region");
                }
                for &sl in &layout.ura_slots {
                    assert!(sl >= layout.live_end && sl < num_slots);
                    assert!(seen.insert(sl), "ura slot {sl} overlaps another region");
                }
                let rinshan_slots = layout.rinshan_slots();
                for &sl in &rinshan_slots {
                    assert!(sl >= layout.live_end && sl < num_slots);
                    assert!(seen.insert(sl), "rinshan slot {sl} overlaps another region");
                }
                assert_eq!(
                    seen.len(),
                    num_slots,
                    "all {num_slots} slots must be partitioned with zero overlap"
                );
                if num_players == 3 {
                    assert_eq!(layout.dora_slots, [103, 101, 99, 97, 95]);
                    assert_eq!(layout.ura_slots, [102, 100, 98, 96, 94]);
                    assert_eq!(rinshan_slots, [107, 106, 105, 104]);
                } else {
                    assert_eq!(layout.dora_slots, [131, 129, 127, 125, 123]);
                    assert_eq!(layout.ura_slots, [130, 128, 126, 124, 122]);
                    assert_eq!(rinshan_slots, [135, 134, 133, 132]);
                }
            }
        }
    }

    #[test]
    fn fake_concealed_riichi_after_culprit_disconnect_applies_chombo_and_advances_kyoku() {
        let mut rng = test_rng(2026_1213);
        let mut session = P2pMatchSession::new_table(
            "h16-disconnect-east",
            4,
            "east",
            GameRule::default_tenhou(),
            &[0, 1, 2, 3],
            &mut rng,
        )
        .unwrap();

        let hand0 = session.current_unspent_hand_slots(0).unwrap();
        let drawn_slot = session.board.last_drawn_slot[0].unwrap();
        let (_, _, valid_proof) = hand0
            .iter()
            .copied()
            .find(|&(sl, _, _)| sl == drawn_slot)
            .unwrap();
        let fake_riichi = session.sign_discard_action(0, valid_proof, true, true);
        session.submit_turn_action(fake_riichi, &mut rng).unwrap();

        // Culprit seat 0 disconnects immediately after declaring fake concealed Riichi.
        session
            .handle_peer_disconnect(0, &[1, 2, 3], &mut rng)
            .unwrap();

        // Remaining honest peers must finish kyoku 0 without deadlocking and enter kyoku 1.
        let mut steps = 0usize;
        while session.completed_kyokus.is_empty() && !session.is_done && steps < 300 {
            session.step_default_turn(&mut rng).unwrap();
            steps += 1;
        }
        assert_eq!(
            session.completed_kyokus.len(),
            1,
            "kyoku 0 must settle and advance even after fake-riichi culprit disconnects"
        );
        assert!(!session.is_done, "east match must proceed into kyoku 1");
        let slash = session
            .slash_log
            .iter()
            .find(|ev| ev.kind == CheatKind::IllegalConcealedRiichi)
            .expect("disconnected culprit must still be slashed for fake concealed Riichi");
        assert_eq!(slash.culprit_seat, 0);
        assert_eq!(slash.witness_signatures.len(), 3);
        let total_pts: i32 =
            session.board.scores.iter().sum::<i32>() + (session.board.riichi_sticks as i32) * 1000;
        assert_eq!(total_pts, 100_000);
        assert!(
            session.board.scores[0] <= 12_000,
            "disconnected culprit must still pay mangan chombo penalty, scores={:?}",
            session.board.scores
        );
    }

    #[test]
    fn attribute_stage_a_sabotage_attributes_invalid_and_missing_reveals() {
        let mut rng = test_rng(2026_1214);
        let mut session = P2pMatchSession::new_table(
            "m16-stage-a-attr",
            4,
            "single",
            GameRule::default_tenhou(),
            &[0, 1, 2, 3],
            &mut rng,
        )
        .unwrap();

        while !session.is_done {
            session.step_default_turn(&mut rng).unwrap();
        }
        // Post-match attribution must work directly when `session.is_done == true` and
        // `completed_kyokus.len() == 1`, because `board.completed_kyokus_len == 0` matches
        // `peer.kyoku_index() == 0` without clearing `completed_kyokus`.
        assert!(session.is_done);
        assert_eq!(session.completed_kyokus.len(), 1);
        assert_eq!(session.board.completed_kyokus_len, 0);
        let all_reveals: Vec<CommonLockRevealMsg> = (0..4u8)
            .map(|s| session.peers[&s].reveal_common_lock_msg().unwrap())
            .collect();
        assert_eq!(session.attribute_stage_a_sabotage(&all_reveals), None);

        // 1. Single seat (seat 2) withholds reveal -> attributed to seat 2 instead of None/0xFF!
        let missing_seat2: Vec<CommonLockRevealMsg> = all_reveals
            .iter()
            .filter(|m| m.seat != 2)
            .cloned()
            .collect();
        assert_eq!(session.attribute_stage_a_sabotage(&missing_seat2), Some(2));

        // 2. Seat 3 is offline and missing, while online seat 1 also withholds reveal ->
        //    MUST return None (offline seat 3 could be the saboteur; never frame online seat 1!).
        session.roles[3] = SeatRole::DisconnectedBotTakeover;
        let missing_1_and_3: Vec<CommonLockRevealMsg> = all_reveals
            .iter()
            .filter(|m| m.seat != 1 && m.seat != 3)
            .cloned()
            .collect();
        assert_eq!(session.attribute_stage_a_sabotage(&missing_1_and_3), None);

        // 3. Two online seats withhold reveals simultaneously -> ambiguous (None).
        session.roles[3] = SeatRole::OnlineHuman;
        let missing_two_online: Vec<CommonLockRevealMsg> = all_reveals
            .iter()
            .filter(|m| m.seat == 0 || m.seat == 3)
            .cloned()
            .collect();
        assert_eq!(
            session.attribute_stage_a_sabotage(&missing_two_online),
            None
        );

        // 4. Tampered Stage A record for seat 1 with all valid reveals -> attributed to seat 1 (Invalid beats Missing).
        session.stage_a_transitions[1].out_deck[0] = P384PointBytes::ZERO;
        assert_eq!(session.attribute_stage_a_sabotage(&all_reveals), Some(1));
    }

    #[test]
    fn dealer_tsumo_pays_positive_all_amount_and_honba_is_preserved_on_noten_draw() {
        let mut rng = test_rng(4242);
        let rule = GameRule::default_tenhou();
        let mut session =
            P2pMatchSession::new_table("h3-m15-check", 4, "east", rule, &[0, 1, 2, 3], &mut rng)
                .unwrap();

        // H3: verify dealer tsumo payment math matches `calculate_score_with_options` (pay_tsumo_ko).
        let sc_oya = calculate_score_with_options(5, 30, true, true, 0, 4, false, 100);
        let is_oya = true;
        for opp in 1..4usize {
            let opp_is_oya = opp == 0;
            let pay = if !is_oya && opp_is_oya {
                sc_oya.pay_tsumo_oya
            } else {
                sc_oya.pay_tsumo_ko
            };
            assert_eq!(pay, 4000);
        }

        // H4 + M9 + M15: disconnect Seat 0 during an "east" match, advance across kyoku boundary,
        // verify strictly increasing `(epoch, revision)` QCs and preserved honba on exhaustive draws.
        session
            .handle_peer_disconnect(0, &[1, 2, 3], &mut rng)
            .unwrap();
        let mut saw_second_kyoku = false;
        let mut steps = 0usize;
        while !session.is_done && steps < 400 {
            session.step_default_turn(&mut rng).unwrap();
            steps += 1;
            if !session.completed_kyokus.is_empty() {
                saw_second_kyoku = true;
                if let KyokuSettlement::Draw(ref dr) = session.completed_kyokus[0].settlements[0]
                    && (dr.tenpai_mask & 1) == 0
                {
                    assert_eq!(session.board.honba, 1);
                }
                break;
            }
        }
        assert!(
            saw_second_kyoku,
            "multi-kyoku east match must advance after disconnect"
        );
        for pair in session.quorum_log.windows(2) {
            assert!(
                (pair[1].epoch, pair[1].revision) > (pair[0].epoch, pair[0].revision),
                "quorum log (epoch, revision) pairs must be strictly increasing"
            );
        }

        // Verify Scalar384 Debug output stays redacted.
        let dbg_scalar = format!("{:?}", Scalar384::random_nonzero(&mut rng));
        assert!(dbg_scalar.contains("REDACTED"));
        let dbg_peer = format!("{:?}", session.peers[&1]);
        assert!(!dbg_peer.contains("ml_dsa_keypair"));
        assert!(!dbg_peer.contains("own_hand_slots"));
    }

    #[test]
    fn dealer_riichi_tsumo_settles_with_ura_dora_counts_and_initial_riichi_sticks() {
        let mut rng = test_rng(5151);
        let rule = GameRule::default_tenhou();
        let mut session =
            P2pMatchSession::new_table("h3-m15-exact", 4, "single", rule, &[0], &mut rng).unwrap();

        // 23m(4,8) 678m(20,24,28) 234p(40,44,48) 5pr67p(52,56,60) 88s(100,101), draw 4m(12).
        // Dora indicator 7s(96) -> 2x 8s dora; aka 5pr(52) -> 1x aka; ura indicator 1m(0) -> 1x 2m ura.
        // Riichi(1) + Tsumo(1) + Pinfu(1) + Tanyao(1) + Dora(2) + Aka(1) + Ura(1) = 8 han (Baiman: 8000 all).
        let haipai: [u8; 13] = [4, 8, 20, 24, 28, 40, 44, 48, 52, 56, 60, 100, 101];
        let win_tid = 12u8;
        let dora_ind = 96u8;
        let ura_ind = 0u8;
        let mut used = HashSet::new();
        for &t in &haipai {
            used.insert(t);
        }
        used.insert(win_tid);
        used.insert(dora_ind);
        used.insert(ura_ind);

        let mut wall = vec![0xFFu8; 136];
        let mut proofs = Vec::with_capacity(14);
        for (&slot, &tid) in session.layout.haipai_slots[0].iter().zip(haipai.iter()) {
            wall[slot] = tid;
            proofs.push(TileSlotProof {
                slot: slot as u8,
                tid,
                combined_unlock_scalar: P384ScalarBytes::ZERO,
            });
        }
        let drawn_slot = session.board.last_drawn_slot[0].unwrap();
        wall[drawn_slot] = win_tid;
        let win_proof = TileSlotProof {
            slot: drawn_slot as u8,
            tid: win_tid,
            combined_unlock_scalar: P384ScalarBytes::ZERO,
        };
        proofs.push(win_proof);
        let dora0_slot = session.layout.dora_slots[0];
        let ura0_slot = session.layout.ura_slots[0];
        wall[dora0_slot] = dora_ind;
        wall[ura0_slot] = ura_ind;
        let mut filler = (0..136u8).filter(|t| !used.contains(t));
        for entry in &mut wall {
            if *entry == 0xFF {
                *entry = filler.next().unwrap();
            }
        }
        session
            .peers
            .get_mut(&0)
            .unwrap()
            .overwrite_local_wall_for_test(wall);
        session.board.dora_indicators = vec![dora_ind];
        session.board.slot_public_tid[dora0_slot] = Some(dora_ind);
        session.board.initial_riichi_sticks = 2;
        session.board.riichi_sticks = 2;
        session.board.riichi_declared[0] = true;
        session.board.discards_made = [1, 1, 1, 1];
        session.board.first_turn_uninterrupted = false;
        session.board.riichi_audit_slots[0] =
            Some((session.layout.haipai_slots[0].clone(), Vec::new()));

        let act = session.sign_tsumo_action(0, &win_proof, proofs);
        session.submit_turn_action(act, &mut rng).unwrap();
        assert!(session.is_done);
        assert_eq!(session.board.scores, vec![51_000, 17_000, 17_000, 17_000]);

        let doc = session.export_bkr_document().unwrap();
        assert_eq!(doc.kyokus.len(), 1);
        assert_eq!(doc.kyokus[0].riichi_sticks, 2);
        match &doc.kyokus[0].settlements[0] {
            KyokuSettlement::Win(w) => {
                assert_eq!(w.winner, 0);
                assert_eq!(w.han, 8);
                assert_eq!(w.yakuman_mult, 0);
                assert_eq!(w.dora_count, 2);
                assert_eq!(w.aka_count, 1);
                assert_eq!(w.ura_count, 1);
                assert_eq!(w.ura_tids[0], ura_ind);
                assert_eq!(w.deltas, [26_000, -8_000, -8_000, -8_000]);
            }
            other => panic!("expected Win settlement, got {other:?}"),
        }
    }
}
