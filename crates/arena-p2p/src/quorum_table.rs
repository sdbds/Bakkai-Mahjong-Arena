//! Transport-Agnostic Symmetric Quorum P2P Table Engine (`Option 1: Pure Zero-Server`):
//! - Zero host rule authority: every peer runs identical deterministic Mahjong rules &
//!   FIPS 204 `ML-DSA-87` post-quantum quorum checks over `SHA-384` board digests
//! - Confidential peer-to-peer share delivery sealed via FIPS 203 `ML-KEM-1024 + AES-256-GCM`
//! - Interim `NIST P-384` commutative mental-mahjong deck + Stage B DLEQ + Feldman VSS
//! - Host / multi-peer disconnect continuation (`4 -> 3 -> 2` cryptographic threshold + proactive reshare)
//! - Network partition split-brain guard (`2 vs 2` pauses cleanly when `< quorum_threshold`)
//! - `Option 1` (`2 -> 1` Single-Survivor Unrated Fallback): lone remaining human preserves public table & own hand,
//!   locally reshuffles only unrevealed tiles, finishes seamlessly with 3 AI bots, and stamps `.bkr` metadata
//! - Cryptographic anti-cheat (`TileSlotProof` discard/meld/win verification + Post-Kyoku Riichi/Tenpai audit)

use std::collections::{HashMap, HashSet};

use arena_lut::evaluator::{HandEvaluator, HandEvaluator3P};
use arena_lut::rule::GameRule;
use arena_lut::score::calculate_score_with_options;
use arena_lut::types::{Conditions, Meld, Wind};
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

use crate::crypto::{
    MlDsa87Keypair, MlDsa87PublicKey, MlDsa87Sig, MlKem1024EncapsKey, MlKem1024Keypair,
    P2P_CRYPTO_SUITE, P384PointBytes, P384ScalarBytes, PqSealedEnvelope, StateHash,
    ml_dsa87_verify,
};
use crate::mental_deck::{
    EscrowSharePackage, MentalDeckError, MentalDeckPeer, ProactiveResharePackage, TileSlotProof,
    canonical_tile_ids, initial_basis_deck, verify_tile_slot_proof_for_players,
};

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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeatRole {
    OnlineHuman,
    DisconnectedBotTakeover,
    InitialBot,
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

/// Cryptographically verifiable evidence of a protocol or rule violation by `culprit_seat`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlashEvidence {
    pub match_id: String,
    pub epoch: u32,
    pub revision: u32,
    pub culprit_seat: u8,
    pub kind: CheatKind,
    pub detail: String,
    /// `(witness_seat, ml_dsa_87_signature)` over canonical slash digest.
    pub witness_signatures: Vec<(u8, MlDsa87Sig)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum P2pError {
    QuorumNotMet { have: usize, need: usize },
    StaleEpoch { got: u32, current: u32 },
    StaleRevision { got: u32, current: u32 },
    SeatNotActive { seat: u8 },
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
    pub votes: Vec<QuorumVote>,
}

/// Quorum-signed epoch transition marking `newly_offline_seat` as disconnected bot-takeover.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochChangeCert {
    pub new_epoch: u32,
    pub at_revision: u32,
    pub offline_seats_mask: u8,
    pub threshold_after: u8,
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
        concealed_proofs: Vec<TileSlotProof>,
        signature: MlDsa87Sig,
    },
    Ron {
        seat: u8,
        concealed_proofs: Vec<TileSlotProof>,
        signature: MlDsa87Sig,
    },
    Pass {
        seat: u8,
        signature: MlDsa87Sig,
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

fn vote_signing_payload(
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

fn epoch_signing_payload(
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

fn discard_signing_payload(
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

fn tsumo_signing_payload(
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

fn slash_signing_payload(
    match_id: &str,
    epoch: u32,
    revision: u32,
    culprit: u8,
    kind: CheatKind,
) -> Vec<u8> {
    let mut v = Vec::with_capacity(64 + match_id.len());
    v.extend_from_slice(b"Bakkai-P2P-SLASH-v3-mldsa87:");
    push_len_prefixed(&mut v, match_id.as_bytes());
    v.extend_from_slice(&epoch.to_le_bytes());
    v.extend_from_slice(&revision.to_le_bytes());
    v.push(culprit);
    v.push(kind as u8);
    v
}

/// Deterministic wall slot geometry matching `riichienv-core`.
#[derive(Clone, Debug)]
struct WallSlotLayout {
    haipai_slots: Vec<Vec<usize>>,
    live_start: usize,
    live_end: usize,
    dora_slots: [usize; 5],
    ura_slots: [usize; 5],
    rinshan_slots: Vec<usize>,
}

impl WallSlotLayout {
    fn new(num_players: u8, oya: u8) -> Self {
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
            Self {
                haipai_slots,
                live_start: 39,
                live_end: 94,
                dora_slots: [99, 97, 95, 93, 91],
                ura_slots: [98, 96, 94, 92, 90],
                rinshan_slots: (100..=107).rev().collect(),
            }
        } else {
            Self {
                haipai_slots,
                live_start: 52,
                live_end: 122,
                dora_slots: [131, 129, 127, 125, 123],
                ura_slots: [130, 128, 126, 124, 122],
                rinshan_slots: vec![135, 134, 133, 132],
            }
        }
    }
}

/// Public, identical state replicated across all peers for the current kyoku.
#[derive(Clone, Debug)]
pub struct PublicKyokuBoard {
    pub round_wind: u8,
    pub oya: u8,
    pub honba: u8,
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
    pub rivers: [Vec<(u8, bool, bool)>; 4],
    pub melds: [Vec<Meld>; 4],
    pub melds_packed: [Vec<MeldPack32>; 4],
    pub riichi_declared: [bool; 4],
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
    pub fn remaining_draws(&self) -> usize {
        self.live_end
            .saturating_sub(self.live_cursor + self.rinshan_used)
    }

    pub fn canonical_hash(&self, epoch: u32, revision: u32) -> StateHash {
        let mut h = Sha384::new();
        h.update(epoch.to_le_bytes());
        h.update(revision.to_le_bytes());
        h.update([self.round_wind, self.oya, self.honba, self.current_seat]);
        h.update(self.riichi_sticks.to_le_bytes());
        for &sc in &self.scores {
            h.update(sc.to_le_bytes());
        }
        h.update(&self.dora_indicators);
        for &w in &self.event_words {
            h.update(w.raw().to_le_bytes());
        }
        StateHash(h.finalize().into())
    }
}

/// Individual Peer Node in a Server-less Steam P2P Table.
/// Holds ONLY its own `MlDsa87Keypair`, its own `MlKem1024Keypair`, its own `MentalDeckPeer`
/// secrets, and its own unlocked hand slots!
pub struct P2pPeerNode {
    pub seat: u8,
    pub signing_keypair: MlDsa87Keypair,
    pub kem_keypair: MlKem1024Keypair,
    pub deck_peer: Option<MentalDeckPeer>,
    /// Private map `slot -> (tid, TileSlotProof)` ONLY for slots dealt/drawn by `self.seat`!
    pub own_hand_slots: HashMap<usize, (u8, TileSlotProof)>,
}

impl P2pPeerNode {
    pub fn new(seat: u8, signing_keypair: MlDsa87Keypair, kem_keypair: MlKem1024Keypair) -> Self {
        Self {
            seat,
            signing_keypair,
            kem_keypair,
            deck_peer: None,
            own_hand_slots: HashMap::new(),
        }
    }

    /// Confirm that this peer does NOT hold plaintext tiles for any unopened opponent/wall slots.
    pub fn known_private_slot_count(&self) -> usize {
        self.own_hand_slots.len()
    }
}

/// Complete Transport-Agnostic P2P Match Cluster Engine implementing **Option 1 (Pure Zero-Server)**:
/// Orchestrates distinct `P2pPeerNode`s exchanging `ML-DSA-87`-signed messages, P-384 mental-shuffle
/// packets, `ML-KEM-1024 + AES-256-GCM`-sealed per-slot Shamir shares and proactive `(3, 4) -> (2, 3)`
/// reshare bundles, and `SingleSurvivorUnrated` fallback.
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
    /// Only populated AFTER `transition_to_single_survivor` (`online_humans == 1`, Option 1)!
    /// strictly empty (`len == 0`) whenever `integrity_mode == CryptographicQuorumVerified`!
    single_survivor_local_wall: Vec<u8>,
    layout: WallSlotLayout,
    pub board: PublicKyokuBoard,
    pub quorum_log: Vec<QuorumCertificate>,
    pub epoch_history: Vec<EpochChangeCert>,
    pub slash_log: Vec<SlashEvidence>,
    completed_kyokus: Vec<BkrKyoku>,
    pub is_done: bool,
}

impl P2pMatchSession {
    /// Create a new P2P table with `human_seats` (`1..=num_players`, remaining seats filled by deterministic AI)
    /// and execute the initial cryptographic Mental-Mahjong shuffle + ML-KEM-sealed Feldman escrow verification!
    pub fn new_table(
        match_id: impl Into<String>,
        num_players: u8,
        round_mode: &str,
        rule: GameRule,
        human_seats: &[u8],
        rng: &mut impl CryptoRng,
    ) -> Result<Self, P2pError> {
        let mid = match_id.into();
        if num_players != 3 && num_players != 4 {
            return Err(P2pError::InvalidTransition("num_players must be 3 or 4"));
        }
        if human_seats.is_empty() || human_seats.iter().any(|&s| s >= num_players) {
            return Err(P2pError::InvalidTransition(
                "invalid human_seats specification",
            ));
        }
        let np = num_players as usize;

        let mut identities = Vec::with_capacity(np);
        let mut roles = Vec::with_capacity(np);
        let mut peers = HashMap::new();

        for s in 0..num_players {
            let signing_kp = MlDsa87Keypair::generate(rng);
            let kem_kp = MlKem1024Keypair::generate(rng);
            let is_h = human_seats.contains(&s);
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
                peers.insert(s, P2pPeerNode::new(s, signing_kp, kem_kp));
            }
        }

        let start_score = rule.effective_starting_score(num_players);
        let layout = WallSlotLayout::new(num_players, 0);
        let num_slots = if num_players == 3 { 108 } else { 136 };
        let board = PublicKyokuBoard {
            round_wind: 0,
            oya: 0,
            honba: 0,
            riichi_sticks: 0,
            start_scores: vec![start_score; np],
            scores: vec![start_score; np],
            dora_indicators: Vec::new(),
            current_seat: 0,
            waiting_response_on: None,
            live_cursor: layout.live_start,
            live_end: layout.live_end,
            rinshan_used: 0,
            slot_owner: vec![None; num_slots],
            slot_opened: vec![false; num_slots],
            slot_spent: vec![false; num_slots],
            slot_public_tid: vec![None; num_slots],
            last_drawn_slot: [None; 4],
            rivers: Default::default(),
            melds: Default::default(),
            melds_packed: Default::default(),
            riichi_declared: [false; 4],
            riichi_pending: None,
            riichi_audit_slots: [None, None, None, None],
            event_words: Vec::new(),
            draw_event_slots: Vec::new(),
        };

        let mut sess = Self {
            match_id: mid,
            num_players,
            round_mode: round_mode.to_owned(),
            rule,
            epoch: 0,
            revision: 0,
            integrity_mode: if peers.len() >= 2 {
                P2pIntegrityMode::CryptographicQuorumVerified
            } else {
                P2pIntegrityMode::SingleSurvivorUnrated
            },
            identities,
            roles,
            peers,
            locked_wall: Vec::new(),
            single_survivor_local_wall: Vec::new(),
            layout,
            board,
            quorum_log: Vec::new(),
            epoch_history: Vec::new(),
            slash_log: Vec::new(),
            completed_kyokus: Vec::new(),
            is_done: false,
        };

        sess.setup_kyoku_shuffle_and_deal(rng)?;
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

    /// Confirm zero-plaintext-wall property: returns `true` iff NO peer or session field holds plaintext wall tiles.
    pub fn has_zero_plaintext_wall_in_ram(&self) -> bool {
        self.single_survivor_local_wall.is_empty() && !self.locked_wall.is_empty()
    }

    /// Execute the 2-Round Mental-Mahjong Shuffle across all online human peers, verify Feldman commitments
    /// and Stage B Chaum-Pedersen DLEQ transition proofs, unlock initial Dora + each seat's 13 haipai privately,
    /// and draw `oya`'s 14th tile!
    fn setup_kyoku_shuffle_and_deal(&mut self, rng: &mut impl CryptoRng) -> Result<(), P2pError> {
        let online_humans = self.online_human_seats();
        let num_slots = if self.num_players == 3 { 108 } else { 136 };

        for p in self.peers.values_mut() {
            p.own_hand_slots.clear();
        }

        if online_humans.len() >= 2 {
            self.single_survivor_local_wall.clear();
            let threshold = required_quorum(online_humans.len());

            for &hs in &online_humans {
                if let Some(peer) = self.peers.get_mut(&hs) {
                    peer.deck_peer = Some(MentalDeckPeer::new(
                        hs,
                        self.num_players,
                        online_humans.clone(),
                        rng,
                    ));
                }
            }

            // Stage A: Sequential shuffle & common lock (audited via post-kyoku full-deck bijection)
            let mut deck = initial_basis_deck(self.num_players);
            for &hs in &online_humans {
                let peer = self.deck_peer(hs)?;
                deck = peer
                    .round1_shuffle_and_common_lock(&deck, rng)
                    .map_err(P2pError::MentalDeck)?;
            }

            // Stage B: Per-slot independent locks + Feldman commitment + Stage B DLEQ proofs
            // + ML-KEM-1024 / AES-256-GCM sealed Shamir share packages
            let kyoku_index = self.completed_kyokus.len() as u32;
            let mut commits_all = Vec::with_capacity(online_humans.len());
            let mut stage_b_transitions: Vec<(Vec<P384PointBytes>, Vec<P384PointBytes>)> =
                Vec::with_capacity(online_humans.len());
            let mut sealed_pkgs_all: Vec<(u8, u8, PqSealedEnvelope)> = Vec::new();
            for &hs in &online_humans {
                let prev_deck = deck.clone();
                let dp = self.deck_peer_mut(hs)?;
                let (next_deck, c_bundle, pkgs) = dp
                    .round2_apply_slot_locks_and_escrow(&prev_deck, threshold, rng)
                    .map_err(P2pError::MentalDeck)?;
                stage_b_transitions.push((prev_deck, next_deck.clone()));
                deck = next_deck;
                commits_all.push(c_bundle);
                for pkg in pkgs {
                    let target_ek = &self.identities[pkg.target_seat as usize].ml_kem_encaps_key;
                    let env = pkg
                        .seal_for_peer(&self.match_id, kyoku_index, target_ek, rng)
                        .map_err(P2pError::MentalDeck)?;
                    sealed_pkgs_all.push((pkg.owner_seat, pkg.target_seat, env));
                }
            }

            self.locked_wall = deck.clone();
            for &hs in &online_humans {
                let mut opened_for_me = Vec::with_capacity(commits_all.len());
                {
                    let peer = &self.peers[&hs];
                    for cb in &commits_all {
                        let (_, _, env) = sealed_pkgs_all
                            .iter()
                            .find(|(owner, target, _)| *owner == cb.owner_seat && *target == hs)
                            .ok_or(P2pError::InvalidTransition(
                                "missing sealed escrow package for peer",
                            ))?;
                        let pkg = EscrowSharePackage::open_from_envelope(
                            &self.match_id,
                            kyoku_index,
                            cb.owner_seat,
                            hs,
                            &peer.kem_keypair,
                            env,
                        )
                        .map_err(P2pError::MentalDeck)?;
                        opened_for_me.push(pkg);
                    }
                }
                let dp = self.deck_peer_mut(hs)?;
                dp.set_final_locked_wall(deck.clone())
                    .map_err(P2pError::MentalDeck)?;
                for ((cb, (in_deck, out_deck)), my_pkg) in commits_all
                    .iter()
                    .zip(stage_b_transitions.iter())
                    .zip(opened_for_me.iter())
                {
                    dp.receive_and_verify_escrow(cb, my_pkg, threshold, in_deck, out_deck)
                        .map_err(P2pError::MentalDeck)?;
                }
            }
        } else {
            // Option 1 Single-Survivor Unrated local shuffle
            self.integrity_mode = P2pIntegrityMode::SingleSurvivorUnrated;
            self.locked_wall.clear();
            let mut tids = canonical_tile_ids(self.num_players);
            for i in (1..tids.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                tids.swap(i, j);
            }
            self.single_survivor_local_wall = tids;
            assert_eq!(self.single_survivor_local_wall.len(), num_slots);
        }

        // Publicly unlock initial Dora indicator `dora_slots[0]`
        let dora0_slot = self.layout.dora_slots[0];
        let (dora0_tid, _) = self.unlock_slot_for_recipient(dora0_slot, None)?;
        self.board.dora_indicators = vec![dora0_tid];
        self.board.slot_opened[dora0_slot] = true;
        self.board.slot_public_tid[dora0_slot] = Some(dora0_tid);

        // Privately unlock 13 haipai slots for each seat
        for s in 0..self.num_players {
            let slots = self.layout.haipai_slots[s as usize].clone();
            for slot in slots {
                self.board.slot_owner[slot] = Some(s);
                self.board.slot_opened[slot] = true;
                if self.roles[s as usize] == SeatRole::OnlineHuman {
                    let (tid, proof) = self.unlock_slot_for_recipient(slot, Some(s))?;
                    self.peers
                        .get_mut(&s)
                        .ok_or(P2pError::SeatNotActive { seat: s })?
                        .own_hand_slots
                        .insert(slot, (tid, proof));
                }
            }
        }

        self.board.event_words.push(EventWord32::kyoku_start(
            self.board.oya,
            dora0_tid,
            self.board.round_wind,
            self.board.oya,
            self.board.honba as u16,
            self.board.riichi_sticks as u16,
        ));

        // Dealer draws 14th tile (`live_cursor`)
        let oya = self.board.oya;
        self.perform_draw_for_seat(oya, false)?;
        self.seal_quorum_checkpoint()?;
        Ok(())
    }

    /// Unlock a single slot `slot` using online human direct scalars + threshold Shamir shares for any
    /// disconnected human seats! Never touches or reveals any slot `!= slot`.
    /// When `recipient` is `Some(r)` and `r` is an online human, decryption is executed on `recipient`'s
    /// own `MentalDeckPeer` instance rather than Seat 0's peer.
    fn unlock_slot_for_recipient(
        &self,
        slot: usize,
        recipient: Option<u8>,
    ) -> Result<(u8, TileSlotProof), P2pError> {
        if !self.single_survivor_local_wall.is_empty() {
            let tid = self.single_survivor_local_wall[slot];
            return Ok((
                tid,
                TileSlotProof {
                    slot: slot as u8,
                    tid,
                    combined_unlock_scalar: P384ScalarBytes::ZERO,
                },
            ));
        }
        if recipient.is_none()
            && let Some(known_pub_tid) = self.board.slot_public_tid[slot]
        {
            return Ok((
                known_pub_tid,
                TileSlotProof {
                    slot: slot as u8,
                    tid: known_pub_tid,
                    combined_unlock_scalar: P384ScalarBytes::ZERO,
                },
            ));
        }

        let online_humans = self.online_human_seats();
        let need = required_quorum(online_humans.len());
        if online_humans.is_empty() || online_humans.len() < need {
            return Err(P2pError::QuorumNotMet {
                have: online_humans.len(),
                need,
            });
        }

        let verifier_seat = match recipient {
            Some(r)
                if self.roles.get(r as usize) == Some(&SeatRole::OnlineHuman)
                    && self.peers.contains_key(&r) =>
            {
                r
            }
            _ => online_humans[0],
        };
        let verifier_dp = self.deck_peer(verifier_seat)?;

        let initial_humans: Vec<u8> = self
            .identities
            .iter()
            .filter_map(|id| id.is_initial_human.then_some(id.seat))
            .collect();

        let mut per_human_scalars = Vec::with_capacity(initial_humans.len());
        for &h_seat in &initial_humans {
            if self.roles[h_seat as usize] == SeatRole::OnlineHuman {
                let raw_d = self.deck_peer(h_seat)?.reveal_own_unlock_scalar(slot);
                let d = verifier_dp
                    .verify_peer_unlock_scalar(h_seat, slot, &raw_d)
                    .map_err(P2pError::MentalDeck)?;
                per_human_scalars.push((h_seat, d));
            } else {
                // Disconnected human (including crashed Host!): reconstruct strictly this single `slot` via Shamir shares!
                let mut shares: Vec<(u8, P384ScalarBytes)> =
                    Vec::with_capacity(online_humans.len());
                for &os in &online_humans {
                    if let Some(share) = self.deck_peer(os)?.export_offline_slot_share(h_seat, slot)
                    {
                        shares.push(share);
                    }
                }
                let d = verifier_dp
                    .reconstruct_offline_unlock_scalar(h_seat, slot, &shares)
                    .map_err(P2pError::MentalDeck)?;
                per_human_scalars.push((h_seat, d));
            }
        }

        verifier_dp
            .decrypt_slot(slot, &per_human_scalars)
            .map_err(P2pError::MentalDeck)
    }

    fn perform_draw_for_seat(&mut self, seat: u8, rinshan: bool) -> Result<usize, P2pError> {
        let slot = if rinshan {
            let idx = self.board.rinshan_used;
            self.board.rinshan_used += 1;
            self.layout.rinshan_slots[idx]
        } else {
            let s = self.board.live_cursor;
            self.board.live_cursor += 1;
            s
        };
        self.board.slot_owner[slot] = Some(seat);
        self.board.slot_opened[slot] = true;
        self.board.last_drawn_slot[seat as usize] = Some(slot);
        self.board.current_seat = seat;
        self.board.waiting_response_on = None;

        if self.roles[seat as usize] == SeatRole::OnlineHuman {
            let (tid, proof) = self.unlock_slot_for_recipient(slot, Some(seat))?;
            if let Some(peer) = self.peers.get_mut(&seat) {
                peer.own_hand_slots.insert(slot, (tid, proof));
            }
        }

        // Mask drawn `tid` as `0xFF` in the public `board.event_words` stream so opponents
        // never observe private draws; real `tid`s are restored during Post-Kyoku BKR reveal!
        let ev_idx = self.board.event_words.len();
        self.board
            .event_words
            .push(EventWord32::tsumo(seat, 0xFF, rinshan));
        self.board.draw_event_slots.push((ev_idx, slot));
        Ok(slot)
    }

    fn seal_quorum_checkpoint(&mut self) -> Result<QuorumCertificate, P2pError> {
        let online = self.online_human_seats();
        let need = required_quorum(online.len());
        if online.len() < need {
            return Err(P2pError::QuorumNotMet {
                have: online.len(),
                need,
            });
        }
        let state_hash = self.board.canonical_hash(self.epoch, self.revision);
        let payload = vote_signing_payload(&self.match_id, self.epoch, self.revision, &state_hash);
        let mut votes = Vec::with_capacity(online.len());
        for &hs in &online {
            let sig = self.peers[&hs].signing_keypair.sign(&payload);
            if !ml_dsa87_verify(&self.identities[hs as usize].ml_dsa_pubkey, &payload, &sig) {
                return Err(P2pError::InvalidTransition(
                    "internal signature check failed",
                ));
            }
            votes.push(QuorumVote {
                voter_seat: hs,
                epoch: self.epoch,
                revision: self.revision,
                state_hash,
                signature: sig,
            });
        }
        let qc = QuorumCertificate {
            epoch: self.epoch,
            revision: self.revision,
            state_hash,
            votes,
        };
        self.quorum_log.push(qc.clone());
        Ok(qc)
    }

    fn raise_slash(
        &mut self,
        culprit_seat: u8,
        kind: CheatKind,
        detail: impl Into<String>,
    ) -> SlashEvidence {
        let detail_s = detail.into();
        let payload = slash_signing_payload(
            &self.match_id,
            self.epoch,
            self.revision,
            culprit_seat,
            kind,
        );
        let mut sigs = Vec::new();
        for &hs in &self.online_human_seats() {
            if hs != culprit_seat {
                sigs.push((hs, self.peers[&hs].signing_keypair.sign(&payload)));
            }
        }
        let ev = SlashEvidence {
            match_id: self.match_id.clone(),
            epoch: self.epoch,
            revision: self.revision,
            culprit_seat,
            kind,
            detail: detail_s,
            witness_signatures: sigs,
        };
        self.slash_log.push(ev.clone());
        ev
    }

    fn verify_proof_and_ownership(
        &mut self,
        seat: u8,
        proof: &TileSlotProof,
    ) -> Result<(), P2pError> {
        let slot = proof.slot as usize;
        if slot >= self.board.slot_owner.len() || self.board.slot_owner[slot] != Some(seat) {
            let ev = self.raise_slash(
                seat,
                CheatKind::UnownedSlotSpend,
                format!("seat {seat} tried to spend unowned wall slot {slot}"),
            );
            return Err(P2pError::CheatDetected(ev));
        }
        if self.board.slot_spent[slot] {
            let ev = self.raise_slash(
                seat,
                CheatKind::DoubleSpentSlot,
                format!("seat {seat} tried to double-spend wall slot {slot}"),
            );
            return Err(P2pError::CheatDetected(ev));
        }
        if self.single_survivor_local_wall.is_empty()
            && !verify_tile_slot_proof_for_players(&self.locked_wall, self.num_players, proof)
        {
            let ev = self.raise_slash(
                seat,
                CheatKind::InvalidTileOpening,
                format!(
                    "seat {seat} forged tile tid={} for encrypted slot {slot}",
                    proof.tid
                ),
            );
            return Err(P2pError::CheatDetected(ev));
        }
        if !self.single_survivor_local_wall.is_empty()
            && self.single_survivor_local_wall[slot] != proof.tid
        {
            let ev = self.raise_slash(
                seat,
                CheatKind::InvalidTileOpening,
                format!("seat {seat} mismatched local slot {slot}"),
            );
            return Err(P2pError::CheatDetected(ev));
        }
        Ok(())
    }

    /// Attempt to disconnect `crashed_seat` (including Seat 0 / Host!) using votes from `voter_seats`.
    /// - Rejects with `QuorumNotMet` on network split-brain (e.g., `2 vs 2` when `need == 3`).
    /// - Rejects invalid or already-offline `crashed_seat` and deduplicates `voter_seats`.
    /// - On `4 -> 3`, automatically runs **Desmedt-Jajodia Zero-Decryption Proactive Reshare `(3, 4) -> (2, 3)`**
    ///   so future disconnects (`3 -> 2`) remain survivable without decrypting unopened wall tiles!
    /// - On `2 -> 1` (**Option 1**), transitions seamlessly into `SingleSurvivorUnrated` mode!
    pub fn handle_peer_disconnect(
        &mut self,
        crashed_seat: u8,
        voter_seats: &[u8],
        rng: &mut impl CryptoRng,
    ) -> Result<EpochChangeCert, P2pError> {
        if crashed_seat >= self.num_players
            || self.roles[crashed_seat as usize] != SeatRole::OnlineHuman
        {
            return Err(P2pError::InvalidTransition(
                "crashed_seat is not an online human seat",
            ));
        }
        let online_before = self.online_human_seats();
        // Split-brain check: if `online_before.len() >= 3` (3 or 4 humans), epoch change requires majority of `online_before`!
        // Under Option 1 (`2 -> 1`孤岛续完), if `online_before.len() == 2` and 1 peer disconnects after timeout,
        // the 1 surviving human transitions locally into `SingleSurvivorUnrated`!
        let need_votes = if online_before.len() >= 3 {
            required_quorum(online_before.len())
        } else {
            1
        };
        let mut seen_voters = HashSet::with_capacity(voter_seats.len());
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

        // Remove crashed peer's private memory from cluster (simulating hard power-off / process kill)
        self.peers.remove(&crashed_seat);
        self.roles[crashed_seat as usize] = SeatRole::DisconnectedBotTakeover;

        let new_epoch = self.epoch + 1;
        let offline_mask = self.roles.iter().enumerate().fold(0u8, |m, (i, &r)| {
            if r == SeatRole::DisconnectedBotTakeover {
                m | (1u8 << i)
            } else {
                m
            }
        });

        let survivors = self.online_human_seats();
        let new_threshold = required_quorum(survivors.len());
        let payload = epoch_signing_payload(
            &self.match_id,
            new_epoch,
            self.revision,
            offline_mask,
            new_threshold as u8,
        );
        let mut sigs = Vec::with_capacity(valid_voters.len());
        for &vs in &valid_voters {
            sigs.push((vs, self.peers[&vs].signing_keypair.sign(&payload)));
        }

        // If transitioning `4 -> 3` (survivors == 3, old threshold was 3, new threshold is 2):
        // Run zero-decryption proactive reshare `(3, 4) -> (2, 3)` on ALL initial humans' unopened slots
        // whose stored threshold > `new_threshold`, sealing every bundle via ML-KEM-1024 + AES-256-GCM,
        // so a subsequent `3 -> 2` crash is ALSO survivable!
        if survivors.len() >= 2 && self.single_survivor_local_wall.is_empty() {
            let slot_is_public: Vec<bool> = self
                .board
                .slot_public_tid
                .iter()
                .map(Option::is_some)
                .collect();
            let initial_humans: Vec<u8> = self
                .identities
                .iter()
                .filter_map(|id| id.is_initial_human.then_some(id.seat))
                .collect();
            for &owner_h in &initial_humans {
                let cur_t = self.peers[&survivors[0]]
                    .deck_peer
                    .as_ref()
                    .and_then(|dp| dp.threshold_for_owner(owner_h))
                    .unwrap_or(0);
                if cur_t > new_threshold && survivors.len() >= cur_t {
                    let quorum_slice = &survivors[..cur_t];
                    let mut sealed_reshare_pkgs: Vec<(u8, u8, PqSealedEnvelope)> = Vec::new();
                    for &q_seat in quorum_slice {
                        let dp = self.deck_peer(q_seat)?;
                        let pkgs = dp
                            .generate_proactive_reshare(
                                owner_h,
                                quorum_slice,
                                &survivors,
                                new_threshold,
                                &slot_is_public,
                                rng,
                            )
                            .map_err(P2pError::MentalDeck)?;
                        for pkg in pkgs {
                            let recv_ek =
                                &self.identities[pkg.receiver_seat as usize].ml_kem_encaps_key;
                            let env = pkg
                                .seal_for_peer(&self.match_id, new_epoch, recv_ek, rng)
                                .map_err(P2pError::MentalDeck)?;
                            sealed_reshare_pkgs.push((pkg.sender_seat, pkg.receiver_seat, env));
                        }
                    }
                    for &r_seat in &survivors {
                        let mut for_me = Vec::with_capacity(quorum_slice.len());
                        {
                            let peer = &self.peers[&r_seat];
                            for &(sender_seat, receiver_seat, ref env) in &sealed_reshare_pkgs {
                                if receiver_seat == r_seat {
                                    let pkg = ProactiveResharePackage::open_from_envelope(
                                        &self.match_id,
                                        new_epoch,
                                        owner_h,
                                        sender_seat,
                                        r_seat,
                                        &peer.kem_keypair,
                                        env,
                                    )
                                    .map_err(P2pError::MentalDeck)?;
                                    for_me.push(pkg);
                                }
                            }
                        }
                        self.deck_peer_mut(r_seat)?
                            .apply_proactive_reshare(owner_h, quorum_slice, &for_me)
                            .map_err(P2pError::MentalDeck)?;
                    }
                }
            }
        } else if survivors.len() == 1 && self.single_survivor_local_wall.is_empty() {
            // Option 1 (`2 -> 1` Single-Survivor Island Fallback)!
            self.transition_to_single_survivor(survivors[0], rng)?;
        }

        self.epoch = new_epoch;
        let cert = EpochChangeCert {
            new_epoch,
            at_revision: self.revision,
            offline_seats_mask: offline_mask,
            threshold_after: new_threshold as u8,
            votes: sigs,
        };
        self.epoch_history.push(cert.clone());
        Ok(cert)
    }

    fn deck_peer(&self, seat: u8) -> Result<&MentalDeckPeer, P2pError> {
        self.peers
            .get(&seat)
            .and_then(|peer| peer.deck_peer.as_ref())
            .ok_or(P2pError::InvalidTransition(
                "missing online human deck peer",
            ))
    }

    fn deck_peer_mut(&mut self, seat: u8) -> Result<&mut MentalDeckPeer, P2pError> {
        self.peers
            .get_mut(&seat)
            .and_then(|peer| peer.deck_peer.as_mut())
            .ok_or(P2pError::InvalidTransition(
                "missing online human deck peer",
            ))
    }

    /// **Option 1 (`2 -> 1` Pure Zero-Server Fallback)**:
    /// Preserves all public table state (scores, rivers, melds, dora indicators, honba, riichi sticks)
    /// AND `survivor_seat`'s exact concealed hand, while locally sampling a uniform permutation of the
    /// remaining unrevealed tiles for the 3 AI-takeover seats and remaining wall slots.
    fn transition_to_single_survivor(
        &mut self,
        survivor_seat: u8,
        rng: &mut impl CryptoRng,
    ) -> Result<(), P2pError> {
        self.integrity_mode = P2pIntegrityMode::SingleSurvivorUnrated;
        let num_slots = if self.num_players == 3 { 108 } else { 136 };
        let mut known_slot_tid: Vec<Option<u8>> = self.board.slot_public_tid.clone();
        let mut used_tids = HashSet::new();
        for tid in known_slot_tid.iter().flatten() {
            used_tids.insert(*tid);
        }

        // Preserve survivor's own unspent concealed hand slots
        if let Some(peer) = self.peers.get(&survivor_seat) {
            for (&slot, &(tid, _)) in &peer.own_hand_slots {
                known_slot_tid[slot] = Some(tid);
                used_tids.insert(tid);
            }
        }

        // Uniformly permute all remaining unrevealed tiles across unknown opponent/wall slots
        let mut pool: Vec<u8> = canonical_tile_ids(self.num_players)
            .into_iter()
            .filter(|tid| !used_tids.contains(tid))
            .collect();
        for i in (1..pool.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            pool.swap(i, j);
        }

        let mut local_wall = vec![0u8; num_slots];
        let mut pool_iter = pool.into_iter();
        for (slot, dst) in local_wall.iter_mut().enumerate() {
            if let Some(tid) = known_slot_tid[slot] {
                *dst = tid;
            } else {
                *dst = pool_iter.next().ok_or(P2pError::InvalidTransition(
                    "conserved tile pool depleted during single-survivor fallback",
                ))?;
            }
        }
        // Clear pending Riichi concealed-hand audits for non-survivor seats whose hands were
        // resampled locally in unrated fallback mode, preventing false IllegalConcealedRiichi slashes.
        for s in 0..4 {
            if s != survivor_seat as usize {
                self.board.riichi_audit_slots[s] = None;
            }
        }
        self.single_survivor_local_wall = local_wall;
        self.locked_wall.clear();
        Ok(())
    }

    /// Build a signed `VerifiedSeatAction` for `seat` (helper for human clients & deterministic bot seats).
    pub fn sign_discard_action(
        &self,
        seat: u8,
        proof: TileSlotProof,
        tsumogiri: bool,
        declare_riichi: bool,
    ) -> VerifiedSeatAction {
        let payload = discard_signing_payload(
            &self.match_id,
            self.epoch,
            self.revision,
            seat,
            &proof,
            tsumogiri,
            declare_riichi,
        );
        let sig = self
            .peers
            .get(&seat)
            .map(|p| p.signing_keypair.sign(&payload))
            .unwrap_or_else(MlDsa87Sig::zero_placeholder);
        VerifiedSeatAction::Discard {
            seat,
            proof,
            tsumogiri,
            declare_riichi,
            signature: sig,
        }
    }

    /// Obtain all currently unspent `(slot, tid, proof)` entries held by `seat`.
    pub fn current_unspent_hand_slots(
        &self,
        seat: u8,
    ) -> Result<Vec<(usize, u8, TileSlotProof)>, P2pError> {
        let mut out = Vec::new();
        for (slot, &owner) in self.board.slot_owner.iter().enumerate() {
            if owner == Some(seat) && !self.board.slot_spent[slot] {
                if let Some(peer) = self.peers.get(&seat)
                    && let Some(&(tid, proof)) = peer.own_hand_slots.get(&slot)
                {
                    out.push((slot, tid, proof));
                } else {
                    let (tid, proof) = self.unlock_slot_for_recipient(slot, Some(seat))?;
                    out.push((slot, tid, proof));
                }
            }
        }
        out.sort_by_key(|&(_, tid, _)| tid);
        Ok(out)
    }

    /// Submit a verified `Discard` (or `Tsumo` win) for the currently acting seat and advance the table!
    pub fn submit_turn_action(
        &mut self,
        action: VerifiedSeatAction,
        rng: &mut impl CryptoRng,
    ) -> Result<QuorumCertificate, P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        // Quorum gate: cannot advance match during a network split-brain!
        let online = self.online_human_seats();
        let need = required_quorum(online.len());
        if online.len() < need {
            return Err(P2pError::QuorumNotMet {
                have: online.len(),
                need,
            });
        }

        match action {
            VerifiedSeatAction::Discard {
                seat,
                proof,
                tsumogiri,
                declare_riichi,
                signature,
            } => {
                if seat != self.board.current_seat || self.board.waiting_response_on.is_some() {
                    return Err(P2pError::SeatNotActive { seat });
                }
                if self.roles[seat as usize] == SeatRole::OnlineHuman {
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
                        let ev = self.raise_slash(
                            seat,
                            CheatKind::InvalidSignature,
                            "invalid ML-DSA-87 signature on discard",
                        );
                        return Err(P2pError::CheatDetected(ev));
                    }
                }

                // 1. Cryptographic slot ownership + non-double-spend + P-384 opening verification!
                self.verify_proof_and_ownership(seat, &proof)?;

                // 2. Cryptographic tsumogiri verification: `last_drawn_slot[seat]` is public knowledge!
                let expected_tsumogiri =
                    self.board.last_drawn_slot[seat as usize] == Some(proof.slot as usize);
                if tsumogiri != expected_tsumogiri {
                    let ev = self.raise_slash(
                        seat,
                        CheatKind::TsumogiriFlagMismatch,
                        format!(
                            "seat {seat} claimed tsumogiri={tsumogiri}, expected {expected_tsumogiri}"
                        ),
                    );
                    return Err(P2pError::CheatDetected(ev));
                }

                // 3. Riichi-locked players MUST tsumogiri!
                if self.board.riichi_declared[seat as usize] && !expected_tsumogiri {
                    let ev = self.raise_slash(
                        seat,
                        CheatKind::RiichiLockedWrongDiscard,
                        "riichi-locked player attempted tedashi discard",
                    );
                    return Err(P2pError::CheatDetected(ev));
                }

                let slot = proof.slot as usize;
                self.board.slot_spent[slot] = true;
                self.board.slot_public_tid[slot] = Some(proof.tid);
                if let Some(peer) = self.peers.get_mut(&seat) {
                    peer.own_hand_slots.remove(&slot);
                }

                if declare_riichi && !self.board.riichi_declared[seat as usize] {
                    self.board.riichi_pending = Some(seat);
                    // Record exact unspent 13 concealed slots at Riichi declaration for Post-Kyoku Cryptographic Audit!
                    let remaining_slots: Vec<usize> = self
                        .board
                        .slot_owner
                        .iter()
                        .enumerate()
                        .filter_map(|(sl, &ow)| {
                            (ow == Some(seat) && !self.board.slot_spent[sl]).then_some(sl)
                        })
                        .collect();
                    self.board.riichi_audit_slots[seat as usize] = Some((
                        remaining_slots,
                        self.board.melds_packed[seat as usize].clone(),
                    ));
                }

                self.board.rivers[seat as usize].push((proof.tid, tsumogiri, declare_riichi));
                let input_src = u8::from(self.roles[seat as usize] != SeatRole::OnlineHuman);
                self.board.event_words.push(EventWord32::dahai(
                    seat,
                    proof.tid,
                    tsumogiri,
                    declare_riichi,
                    0,
                    input_src,
                    0,
                ));

                // Complete Riichi stick acceptance if pending
                if self.board.riichi_pending == Some(seat) {
                    self.board.scores[seat as usize] -= 1000;
                    self.board.riichi_sticks += 1;
                    self.board.riichi_declared[seat as usize] = true;
                    self.board.riichi_pending = None;
                    self.board
                        .event_words
                        .push(EventWord32::riichi_accepted(seat));
                }

                self.revision += 1;

                // Advance to next draw or Exhaustive Ryukyoku if live wall is empty!
                if self.board.remaining_draws() == 0 {
                    self.finish_exhaustive_draw(rng)?;
                } else {
                    let next_seat = (seat + 1) % self.num_players;
                    self.perform_draw_for_seat(next_seat, false)?;
                }

                self.seal_quorum_checkpoint()
            }
            VerifiedSeatAction::Tsumo {
                seat,
                concealed_proofs,
                signature,
            } => {
                if seat != self.board.current_seat {
                    return Err(P2pError::SeatNotActive { seat });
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

                if self.roles[seat as usize] == SeatRole::OnlineHuman {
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
                        let ev = self.raise_slash(
                            seat,
                            CheatKind::InvalidSignature,
                            "invalid ML-DSA-87 signature on tsumo",
                        );
                        return Err(P2pError::CheatDetected(ev));
                    }
                }

                for p in &concealed_proofs {
                    self.verify_proof_and_ownership(seat, p)?;
                }
                let expected_slots: HashSet<usize> = self
                    .board
                    .slot_owner
                    .iter()
                    .enumerate()
                    .filter_map(|(sl, &ow)| {
                        (ow == Some(seat) && !self.board.slot_spent[sl]).then_some(sl)
                    })
                    .collect();
                let given_slots: HashSet<usize> =
                    concealed_proofs.iter().map(|p| p.slot as usize).collect();
                if expected_slots != given_slots {
                    let ev = self.raise_slash(
                        seat,
                        CheatKind::IllegalWinClaim,
                        "incomplete concealed hand slot proofs on Tsumo",
                    );
                    return Err(P2pError::CheatDetected(ev));
                }

                self.settle_verified_tsumo(seat, &concealed_proofs, win_proof.tid, rng)?;
                self.revision += 1;
                self.seal_quorum_checkpoint()
            }
            _ => Err(P2pError::InvalidTransition(
                "unsupported turn action variant",
            )),
        }
    }

    /// Execute one automatic deterministic step (Tsumo win if legal, otherwise tsumogiri discard)
    /// for whichever seat is currently acting (works seamlessly for both online humans and bot-takeover seats!).
    pub fn step_default_turn(
        &mut self,
        rng: &mut impl CryptoRng,
    ) -> Result<QuorumCertificate, P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        let seat = self.board.current_seat;
        let drawn_slot = self.board.last_drawn_slot[seat as usize]
            .ok_or(P2pError::InvalidTransition("missing drawn slot"))?;
        let hand = self.current_unspent_hand_slots(seat)?;
        let &(_, drawn_tid, drawn_proof) =
            hand.iter().find(|&&(sl, _, _)| sl == drawn_slot).ok_or(
                P2pError::InvalidTransition("drawn slot not in unspent hand"),
            )?;

        // Check if seat can legally win by Tsumo!
        let tiles_u8: Vec<u8> = hand.iter().map(|&(_, tid, _)| tid).collect();
        if self
            .evaluate_tsumo_win(seat, &tiles_u8, drawn_tid)
            .is_some()
        {
            let proofs: Vec<TileSlotProof> = hand.iter().map(|&(_, _, pr)| pr).collect();
            let payload = tsumo_signing_payload(
                &self.match_id,
                self.epoch,
                self.revision,
                seat,
                &drawn_proof,
                &proofs,
            );
            let sig = self
                .peers
                .get(&seat)
                .map(|p| p.signing_keypair.sign(&payload))
                .unwrap_or_else(MlDsa87Sig::zero_placeholder);
            return self.submit_turn_action(
                VerifiedSeatAction::Tsumo {
                    seat,
                    concealed_proofs: proofs,
                    signature: sig,
                },
                rng,
            );
        }

        let act = self.sign_discard_action(seat, drawn_proof, true, false);
        self.submit_turn_action(act, rng)
    }

    fn evaluate_tsumo_win(
        &self,
        seat: u8,
        hand_tids: &[u8],
        win_tid: u8,
    ) -> Option<arena_lut::types::WinResult> {
        let cond = Conditions {
            tsumo: true,
            riichi: self.board.riichi_declared[seat as usize],
            double_riichi: false,
            ippatsu: false,
            haitei: self.board.remaining_draws() == 0,
            houtei: false,
            rinshan: false,
            chankan: false,
            tsumo_first_turn: false,
            player_wind: Wind::from((seat + self.num_players - self.board.oya) % self.num_players),
            round_wind: Wind::from(self.board.round_wind),
            riichi_sticks: self.board.riichi_sticks,
            honba: u32::from(self.board.honba),
            kita_count: 0,
            is_sanma: self.num_players == 3,
            num_players: self.num_players,
        };
        let melds = self.board.melds[seat as usize].clone();
        let res = if self.num_players == 3 {
            let ev = HandEvaluator3P::with_rule(hand_tids.to_vec(), melds, self.rule);
            ev.calc(
                win_tid,
                self.board.dora_indicators.clone(),
                Vec::new(),
                Some(cond),
            )
        } else {
            let ev = HandEvaluator::with_rule(hand_tids.to_vec(), melds, self.rule);
            ev.calc(
                win_tid,
                self.board.dora_indicators.clone(),
                Vec::new(),
                Some(cond),
            )
        };
        (res.is_win && (res.yakuman || res.han >= 1)).then_some(res)
    }

    fn settle_verified_tsumo(
        &mut self,
        seat: u8,
        proofs: &[TileSlotProof],
        win_tid: u8,
        rng: &mut impl CryptoRng,
    ) -> Result<(), P2pError> {
        for pr in proofs {
            self.board.slot_public_tid[pr.slot as usize] = Some(pr.tid);
        }
        let tids: Vec<u8> = proofs.iter().map(|p| p.tid).collect();
        let Some(win_res) = self.evaluate_tsumo_win(seat, &tids, win_tid) else {
            let ev = self.raise_slash(
                seat,
                CheatKind::IllegalWinClaim,
                format!("seat {seat} claimed Tsumo without a valid winning hand / yaku"),
            );
            return Err(P2pError::CheatDetected(ev));
        };

        // Run Post-Kyoku Concealed-Hand Audit BEFORE accepting final settlement!
        self.audit_kyoku_concealed_riichi()?;

        let is_oya = seat == self.board.oya;
        let sc = calculate_score_with_options(
            if win_res.yakuman {
                13
            } else {
                win_res.han as u8
            },
            win_res.fu as u8,
            is_oya,
            true,
            u32::from(self.board.honba),
            self.num_players,
            self.rule.kiriage_mangan,
            self.rule.honba_unit,
        );
        let np = self.num_players as usize;
        let mut deltas = [0i32; 4];
        let mut total_paid = 0i32;
        let oya = self.board.oya as usize;
        for (opp, (delta, score)) in deltas
            .iter_mut()
            .zip(self.board.scores.iter_mut())
            .enumerate()
            .take(np)
        {
            if opp == seat as usize {
                continue;
            }
            let opp_is_oya = opp == oya;
            let pay = (if is_oya || opp_is_oya {
                sc.pay_tsumo_oya
            } else {
                sc.pay_tsumo_ko
            }) as i32;
            *delta = -pay;
            *score -= pay;
            total_paid += pay;
        }
        let stick_pts = (self.board.riichi_sticks as i32) * 1000;
        deltas[seat as usize] = total_paid + stick_pts;
        self.board.scores[seat as usize] += total_paid + stick_pts;
        self.board.riichi_sticks = 0;

        self.board
            .event_words
            .push(EventWord32::hora(seat, win_tid, 0));

        let mut closed_counts = [0u8; 34];
        for &t in &tids {
            closed_counts[(t >> 2) as usize] += 1;
        }
        let decomp = pack_winning_decomp(
            &closed_counts,
            &self.board.melds_packed[seat as usize],
            win_tid >> 2,
        );
        let mut ura_tids = [0xFFu8; 5];
        if self.board.riichi_declared[seat as usize] && self.rule.ura_dora_enabled {
            for (i, &u_slot) in self
                .layout
                .ura_slots
                .iter()
                .take(self.board.dora_indicators.len())
                .enumerate()
            {
                let (utid, _) = self.unlock_slot_for_recipient(u_slot, None)?;
                self.board.slot_public_tid[u_slot] = Some(utid);
                ura_tids[i] = utid;
            }
        }
        let win_rec = SettlementWin {
            winner: seat,
            target: seat,
            pao_seat: 0xFF,
            han: win_res.han.min(255) as u8,
            fu: win_res.fu.min(255) as u8,
            yakuman_mult: u8::from(win_res.yakuman),
            dora_count: 0,
            aka_count: 0,
            ura_count: 0,
            kita_count: 0,
            win_tid,
            ura_tids,
            yaku_mask: YakuMask64::from_yaku_ids(&win_res.yaku),
            decomp,
            deltas,
        };
        self.record_completed_kyoku(vec![KyokuSettlement::Win(win_rec)])?;
        self.advance_next_kyoku_or_end(is_oya, rng)
    }

    fn finish_exhaustive_draw(&mut self, rng: &mut impl CryptoRng) -> Result<(), P2pError> {
        // Post-Kyoku Audit on all Riichi declarations first!
        self.audit_kyoku_concealed_riichi()?;

        let np = self.num_players as usize;
        let mut tenpai_mask = 0u8;
        let mut tenpai_seats = Vec::new();
        for s in 0..np {
            let hand = self.current_unspent_hand_slots(s as u8)?;
            let mut counts = [0u8; 34];
            for &(_, tid, _) in &hand {
                counts[(tid >> 2) as usize] += 1;
            }
            let codes = encode34(&counts);
            let n_meld = self.board.melds_packed[s].len();
            let sh = if self.num_players == 3 {
                luts().shanten_3p(&counts, &codes, n_meld)
            } else {
                luts().shanten(&counts, &codes, n_meld)
            };
            if sh <= 0 {
                tenpai_mask |= 1u8 << s;
                tenpai_seats.push(s);
            }
        }

        let mut deltas = [0i32; 4];
        if !tenpai_seats.is_empty() && tenpai_seats.len() < np {
            let pool = self.rule.tenpai_pool;
            let gain = pool / (tenpai_seats.len() as i32);
            let loss = pool / ((np - tenpai_seats.len()) as i32);
            for (s, (delta, score)) in deltas
                .iter_mut()
                .zip(self.board.scores.iter_mut())
                .enumerate()
                .take(np)
            {
                if tenpai_seats.contains(&s) {
                    *delta = gain;
                    *score += gain;
                } else {
                    *delta = -loss;
                    *score -= loss;
                }
            }
        }

        self.board
            .event_words
            .push(EventWord32::ryukyoku(0, DrawReason::Exhaustive));

        let draw_rec = SettlementDraw {
            reason: DrawReason::Exhaustive,
            tenpai_mask,
            nagashi_mask: 0,
            deltas,
        };
        self.record_completed_kyoku(vec![KyokuSettlement::Draw(draw_rec)])?;
        let oya_tenpai = tenpai_seats.contains(&(self.board.oya as usize));
        self.advance_next_kyoku_or_end(oya_tenpai, rng)
    }

    /// **Post-Kyoku Cryptographic Audit**:
    /// Unlocks the recorded concealed slots of every seat that declared `Riichi` during the hand
    /// and verifies `shanten <= 0` at the exact turn of declaration!
    pub fn audit_kyoku_concealed_riichi(&mut self) -> Result<(), P2pError> {
        let np = self.num_players as usize;
        for s in 0..np {
            let Some((ref slots, ref melds_at_riichi)) = self.board.riichi_audit_slots[s].clone()
            else {
                continue;
            };
            let mut counts = [0u8; 34];
            for &sl in slots {
                let (tid, _) = self.unlock_slot_for_recipient(sl, None)?;
                counts[(tid >> 2) as usize] += 1;
            }
            let codes = encode34(&counts);
            let sh = if self.num_players == 3 {
                luts().shanten_3p(&counts, &codes, melds_at_riichi.len())
            } else {
                luts().shanten(&counts, &codes, melds_at_riichi.len())
            };
            if sh > 0 {
                let ev = self.raise_slash(
                    s as u8,
                    CheatKind::IllegalConcealedRiichi,
                    format!("seat {s} declared fake concealed Riichi with shanten={sh} (> 0)"),
                );
                return Err(P2pError::CheatDetected(ev));
            }
        }
        Ok(())
    }

    fn record_completed_kyoku(
        &mut self,
        settlements: Vec<KyokuSettlement>,
    ) -> Result<(), P2pError> {
        let num_slots = if self.num_players == 3 { 108 } else { 136 };
        let mut wall_tids = Vec::with_capacity(num_slots);
        for slot in 0..num_slots {
            wall_tids.push(self.unlock_slot_for_recipient(slot, None)?.0);
        }
        // Post-Kyoku Full-Deck Bijection Audit: prove the unlocked wall is an exact permutation
        // of the canonical tile set (catches any Stage A tile duplication/substitution before settlement!).
        let mut sorted_wall = wall_tids.clone();
        sorted_wall.sort_unstable();
        if sorted_wall != canonical_tile_ids(self.num_players) {
            let ev = self.raise_slash(
                0xFF,
                CheatKind::EscrowProtocolFault,
                "post-kyoku full-deck bijection audit failed: wall is not a canonical tile permutation",
            );
            return Err(P2pError::CheatDetected(ev));
        }

        let mut start_scores = [0i32; 4];
        for (i, &sc) in self.board.start_scores.iter().take(4).enumerate() {
            start_scores[i] = sc;
        }
        // Restore masked live-play draw `tid = 0xFF` words with their revealed wall tile IDs
        // before sealing the canonical BKR1 kyoku stream.
        let mut unmasked_words = self.board.event_words.clone();
        for &(ev_idx, slot) in &self.board.draw_event_slots {
            if let Some(w) = unmasked_words.get_mut(ev_idx)
                && matches!(w.opcode(), EventOpcode::Tsumo | EventOpcode::RinshanTsumo)
            {
                let rinshan = w.opcode() == EventOpcode::RinshanTsumo;
                *w = EventWord32::tsumo(w.actor(), wall_tids[slot], rinshan);
            }
        }
        // Strip `KyokuStart` opcode 15 word so `.bkr` keyframe + event stream matches canonical BKR1
        let events: Vec<EventWord32> = unmasked_words
            .into_iter()
            .filter(|w| w.opcode() as u8 != 15)
            .collect();

        self.completed_kyokus.push(BkrKyoku {
            round_wind: self.board.round_wind,
            hand_number: self.board.oya,
            dealer: self.board.oya,
            honba: self.board.honba as u16,
            riichi_sticks: self.board.riichi_sticks as u16,
            cut_dice: [1, 1],
            cut_side: 0,
            cut_stack_from_right: 0,
            init_dora_tids: vec![self.board.dora_indicators[0]],
            start_scores,
            wall_tids,
            flags: 0,
            events,
            settlements,
        });
        Ok(())
    }

    fn advance_next_kyoku_or_end(
        &mut self,
        renchan: bool,
        rng: &mut impl CryptoRng,
    ) -> Result<(), P2pError> {
        if self.rule.tobi_ends_game && self.board.scores.iter().any(|&s| s < 0) {
            self.finalize_match_end();
            return Ok(());
        }
        if self.round_mode == "single" {
            self.finalize_match_end();
            return Ok(());
        }

        let max_wind = if self.round_mode == "east" { 0 } else { 1 };
        let mut next_oya = self.board.oya;
        let mut next_wind = self.board.round_wind;
        let next_honba = if renchan {
            self.board.honba.saturating_add(1)
        } else {
            0
        };

        if !renchan {
            next_oya += 1;
            if next_oya >= self.num_players {
                next_oya = 0;
                next_wind += 1;
            }
        }

        if next_wind > max_wind {
            self.finalize_match_end();
            return Ok(());
        }

        let num_slots = if self.num_players == 3 { 108 } else { 136 };
        self.layout = WallSlotLayout::new(self.num_players, next_oya);
        self.board = PublicKyokuBoard {
            round_wind: next_wind,
            oya: next_oya,
            honba: next_honba,
            riichi_sticks: self.board.riichi_sticks,
            start_scores: self.board.scores.clone(),
            scores: self.board.scores.clone(),
            dora_indicators: Vec::new(),
            current_seat: next_oya,
            waiting_response_on: None,
            live_cursor: self.layout.live_start,
            live_end: self.layout.live_end,
            rinshan_used: 0,
            slot_owner: vec![None; num_slots],
            slot_opened: vec![false; num_slots],
            slot_spent: vec![false; num_slots],
            slot_public_tid: vec![None; num_slots],
            last_drawn_slot: [None; 4],
            rivers: Default::default(),
            melds: Default::default(),
            melds_packed: Default::default(),
            riichi_declared: [false; 4],
            riichi_pending: None,
            riichi_audit_slots: [None, None, None, None],
            event_words: Vec::new(),
            draw_event_slots: Vec::new(),
        };
        self.setup_kyoku_shuffle_and_deal(rng)
    }

    fn finalize_match_end(&mut self) {
        if self.board.riichi_sticks > 0 {
            let best_seat = (0..self.num_players as usize)
                .max_by_key(|&s| (self.board.scores[s], std::cmp::Reverse(s)))
                .unwrap_or(0);
            self.board.scores[best_seat] += (self.board.riichi_sticks as i32) * 1000;
            self.board.riichi_sticks = 0;
        }
        self.is_done = true;
    }

    /// Export the cryptographically verified `.bkr` (`BKR1`) binary replay document,
    /// recording `"p2pIntegrity"` (`"cryptographic_quorum_verified"` vs `"single_survivor_unrated"`),
    /// `epochHistoryCount`, and Steam seat bindings in `.bkr` metadata!
    pub fn export_bkr_document(&self) -> Result<BkrDocument, String> {
        let gm = match (self.num_players, self.round_mode.as_str()) {
            (4, "single") => 0,
            (4, "east") => 1,
            (4, _) => 2,
            (3, "single") => 3,
            (3, "east") => 4,
            _ => 5,
        };
        let meta = serde_json::json!({
            "matchId": self.match_id,
            "p2pIntegrity": self.integrity_mode.as_str(),
            "cryptoSuite": P2P_CRYPTO_SUITE,
            "finalEpoch": self.epoch,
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

        // 1. Verify ZERO plaintext wall exists in RAM and each human only knows its own 13 (or 14 for oya) tiles!
        assert!(session.has_zero_plaintext_wall_in_ram());
        assert_eq!(session.peers[&0].known_private_slot_count(), 14);
        for s in [1u8, 2, 3] {
            assert_eq!(session.peers[&s].known_private_slot_count(), 13);
        }

        // Play 8 normal turns with all 4 humans online
        for _ in 0..8 {
            session.step_default_turn(&mut rng).unwrap();
        }
        assert_eq!(
            session.integrity_mode,
            P2pIntegrityMode::CryptographicQuorumVerified
        );

        // 2. Network partition Split-Brain Check: 2 vs 2 (`[2, 3]` alone cannot kick Host `0` because 4P requires 3-of-4!)
        let split_err = session
            .handle_peer_disconnect(0, &[2, 3], &mut rng)
            .unwrap_err();
        assert_eq!(split_err, P2pError::QuorumNotMet { have: 2, need: 3 });

        // 3. Host Crash (`Seat 0` hard-killed!): `[1, 2, 3]` form 3-of-4 majority, advance epoch `0 -> 1`,
        //    and execute zero-decryption proactive reshare `(3, 4) -> (2, 3)` on unopened slots!
        let cert1 = session
            .handle_peer_disconnect(0, &[1, 2, 3], &mut rng)
            .unwrap();
        assert_eq!(cert1.new_epoch, 1);
        assert_eq!(cert1.threshold_after, 2);
        assert!(session.has_zero_plaintext_wall_in_ram());

        // Play 8 more turns with Host `0` offline (auto-tsumogiri via single-slot threshold unlock!)
        for _ in 0..8 {
            if !session.is_done {
                session.step_default_turn(&mut rng).unwrap();
            }
        }

        // 4. Consecutive Peer Crash (`Seat 1` ALSO disconnects -> `3 -> 2`!):
        //    Thanks to `(3, 4) -> (2, 3)` proactive reshare, `[2, 3]` STILL keep zero-plaintext-wall security and finish!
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

        // Export sealed `.bkr` (`BKR1`) binary replay and verify SHA-256 integrity!
        let doc = session.export_bkr_document().unwrap();
        let raw = doc.to_bytes().unwrap();
        let decoded = BkrDocument::from_bytes(&raw).unwrap();
        assert_eq!(decoded.kyokus.len(), 1);
        let meta = decoded.metadata.unwrap();
        assert_eq!(meta["p2pIntegrity"], "cryptographic_quorum_verified");
    }

    #[test]
    fn option1_two_to_one_single_survivor_unrated_fallback_finishes_seamlessly() {
        let mut rng = test_rng(777);
        // 2 humans (Seats 0, 1) + 2 initial AI bots (Seats 2, 3)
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

        for _ in 0..6 {
            session.step_default_turn(&mut rng).unwrap();
        }
        let survivor_hand_before: Vec<u8> = session
            .current_unspent_hand_slots(0)
            .unwrap()
            .into_iter()
            .map(|(_, tid, _)| tid)
            .collect();

        // Seat 1 disconnects permanently (`2 -> 1` lone human survivor!)
        let cert = session.handle_peer_disconnect(1, &[0], &mut rng).unwrap();
        assert_eq!(cert.new_epoch, 1);
        assert_eq!(
            session.integrity_mode,
            P2pIntegrityMode::SingleSurvivorUnrated
        );

        // Survivor Seat 0's concealed hand is 100% preserved across the `2 -> 1` transition!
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

        // Attack A: Seat 0 attempts to swap its drawn tile for Red 5p (`tid = 52`) on the encrypted slot!
        let hand0 = session.current_unspent_hand_slots(0).unwrap();
        let drawn_slot = session.board.last_drawn_slot[0].unwrap();
        let (_, real_tid, mut forged_proof) = hand0
            .iter()
            .copied()
            .find(|&(sl, _, _)| sl == drawn_slot)
            .unwrap();
        forged_proof.tid = if real_tid == 52 { 0 } else { 52 }; // Tamper claimed tile!
        let forged_act = session.sign_discard_action(0, forged_proof, true, false);
        let err = session
            .submit_turn_action(forged_act, &mut rng)
            .unwrap_err();
        match err {
            P2pError::CheatDetected(slash) => {
                assert_eq!(slash.culprit_seat, 0);
                assert_eq!(slash.kind, CheatKind::InvalidTileOpening);
                assert_eq!(slash.witness_signatures.len(), 3); // Signed by seats 1, 2, 3!
            }
            other => panic!("expected CheatDetected(InvalidTileOpening), got {other:?}"),
        }

        // Attack B: Seat 0 declares concealed `Riichi` with a non-tenpai opening hand (`shanten > 0`)!
        let (_, _, valid_proof) = hand0
            .iter()
            .copied()
            .find(|&(sl, _, _)| sl == drawn_slot)
            .unwrap();
        let fake_riichi_act = session.sign_discard_action(0, valid_proof, true, true);
        session
            .submit_turn_action(fake_riichi_act, &mut rng)
            .unwrap();

        // Play until end of kyoku -> Post-Kyoku Cryptographic Audit catches fake concealed Riichi!
        let mut caught_fake_riichi = false;
        while !session.is_done {
            match session.step_default_turn(&mut rng) {
                Ok(_) => {}
                Err(P2pError::CheatDetected(slash)) => {
                    assert_eq!(slash.culprit_seat, 0);
                    assert_eq!(slash.kind, CheatKind::IllegalConcealedRiichi);
                    assert_eq!(slash.witness_signatures.len(), 3);
                    caught_fake_riichi = true;
                    break;
                }
                Err(other) => panic!("unexpected error: {other:?}"),
            }
        }
        assert!(
            caught_fake_riichi,
            "Post-kyoku audit must catch fake concealed Riichi!"
        );
    }
}
