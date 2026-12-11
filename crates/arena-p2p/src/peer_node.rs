//! Strictly isolated single-seat P2P protocol node (`P2pPeerNode`).
//!
//! Placing `P2pPeerNode` in its own module with exclusively private key-bearing fields enforces at
//! compile time that [`crate::P2pMatchSession`] (and every other caller in the crate) cannot read
//! or copy a peer's `ML-DSA-87` signing key, `ML-KEM-1024` decapsulation key, `MentalDeckPeer`
//! secret scalars/shares, private hand slots, or single-survivor local wall directly. All cross-peer
//! interactions cross this module boundary as authenticated wire messages.

use std::collections::{BTreeMap, HashSet};
use std::fmt;

use rand::CryptoRng;
use zeroize::Zeroize;

use crate::crypto::{
    MlDsa87Keypair, MlDsa87PublicKey, MlDsa87Sig, MlKem1024EncapsKey, MlKem1024Keypair,
    P384_POINT_BYTES, P384_SCALAR_BYTES, P384PointBytes, P384ScalarBytes, Scalar384,
    SignedPqSealedEnvelope, StateHash, is_valid_tile_for_players, pq_open, pq_seal_authenticated,
    pq_verify_authenticated_envelope, random_index, sha384_digest,
};
use crate::mental_deck::{
    EscrowCommitmentBundle, EscrowSharePackage, MentalDeckError, MentalDeckPeer,
    ProactiveResharePackage, TileSlotProof, canonical_tile_ids, reshare_commitment_digest,
};
use crate::quorum_table::{
    CheatKind, CommitmentBroadcastAck, CommitmentPhase, CommonLockRevealMsg, EpochChangeCert,
    EscrowCommitmentBroadcast, MAX_SLASH_LOG, P2pError, P2pIntegrityMode, PublicKyokuBoard,
    PublicSlotShareMsg, QuorumCertificate, QuorumVote, ReshareCommitmentBroadcast, SeatIdentity,
    SeatRole, SlashEvidence, SlotUnlockShareMsg, StageAShuffleMsg, UnlockShareKind,
    VerifiedSeatAction, bot_approval_signing_payload, canonical_bot_action_payload,
    commitment_ack_signing_payload, common_lock_reveal_signing_payload, discard_signing_payload,
    epoch_signing_payload, escrow_broadcast_signing_payload, private_unlock_share_aad,
    public_slot_share_signing_payload, required_quorum, reshare_broadcast_signing_payload,
    slash_signing_payload, stage_a_signing_payload, tsumo_signing_payload,
    verify_commitment_broadcast_ack, verify_epoch_change_cert, verify_escrow_commitment_broadcast,
    verify_public_slot_share_msg, verify_quorum_certificate, verify_reshare_commitment_broadcast,
    verify_slash_evidence, verify_stage_a_shuffle_msg, vote_signing_payload,
};

/// Wire outputs produced by [`P2pPeerNode::stage_b_lock_and_escrow`].
pub type StageBLockOutput = (
    Vec<P384PointBytes>,
    EscrowCommitmentBundle,
    EscrowCommitmentBroadcast,
    Vec<(u8, SignedPqSealedEnvelope)>,
);

/// Composite map key `(epoch, kyoku_index, offline_seat, sender_seat)` for reshare digests.
pub(crate) type ReshareDigestKey = (u32, u32, u8, u8);

const UNLOCK_SHARE_PT_LEN: usize = 4 + P384_SCALAR_BYTES;
const COMMIT_HISTORY_WINDOW: u32 = 4;
const MAX_COMMIT_CACHE_ENTRIES: usize = 256;

fn stage_a_out_deck_digest(out_deck: &[P384PointBytes]) -> StateHash {
    let mut buf = Vec::with_capacity(4 + out_deck.len() * P384_POINT_BYTES);
    buf.extend_from_slice(&(out_deck.len() as u32).to_le_bytes());
    for pt in out_deck {
        buf.extend_from_slice(pt.as_bytes());
    }
    sha384_digest(&buf)
}

pub(crate) fn is_duplicate_slash(existing: &[SlashEvidence], candidate: &SlashEvidence) -> bool {
    existing.iter().any(|prev| {
        prev.match_id == candidate.match_id
            && prev.epoch == candidate.epoch
            && prev.revision == candidate.revision
            && prev.culprit_seat == candidate.culprit_seat
            && prev.kind == candidate.kind
            && prev.detail == candidate.detail
            && prev.offending_payload == candidate.offending_payload
    })
}

fn zeroize_hand_map(map: &mut BTreeMap<u8, (u8, TileSlotProof)>) {
    for (tid, proof) in map.values_mut() {
        tid.zeroize();
        proof.combined_unlock_scalar.zeroize();
    }
    map.clear();
}

fn zeroize_scalar_pairs(pairs: &mut [(u8, Scalar384)]) {
    for (_, s) in pairs {
        s.zeroize();
    }
}

fn zeroize_raw_share_map(map: &mut BTreeMap<u8, Vec<(u8, P384ScalarBytes)>>) {
    for entries in map.values_mut() {
        for (_, sb) in entries {
            sb.zeroize();
        }
    }
    map.clear();
}

fn encode_unlock_share_plaintext(
    slot: u8,
    target_human_seat: u8,
    kind: UnlockShareKind,
    scalar: &P384ScalarBytes,
) -> [u8; UNLOCK_SHARE_PT_LEN] {
    let mut pt = [0u8; UNLOCK_SHARE_PT_LEN];
    pt[0] = slot;
    pt[1] = target_human_seat;
    match kind {
        UnlockShareKind::DirectUnlock => {
            pt[2] = 0;
            pt[3] = 0;
        }
        UnlockShareKind::OfflineShamirShare { x_coord } => {
            pt[2] = 1;
            pt[3] = x_coord;
        }
    }
    pt[4..].copy_from_slice(scalar.as_bytes());
    pt
}

fn decode_unlock_share_plaintext(
    bytes: &[u8],
) -> Option<(u8, u8, UnlockShareKind, P384ScalarBytes)> {
    if bytes.len() != UNLOCK_SHARE_PT_LEN {
        return None;
    }
    let slot = bytes[0];
    let target_human_seat = bytes[1];
    let kind = match bytes[2] {
        0 if bytes[3] == 0 => UnlockShareKind::DirectUnlock,
        1 => UnlockShareKind::OfflineShamirShare { x_coord: bytes[3] },
        _ => return None,
    };
    let scalar = P384ScalarBytes::from_slice(&bytes[4..])?;
    Some((slot, target_human_seat, kind, scalar))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Compare each acknowledgement to one expected transcript and signer set."
)]
fn verify_all_acks(
    phase: CommitmentPhase,
    match_id: &str,
    identities: &[SeatIdentity],
    expected_epoch: u32,
    expected_kyoku_index: u32,
    expected_owner_seat: u8,
    expected_sender_seat: u8,
    expected_digest: &StateHash,
    required_ackers: &[u8],
    acks: &[CommitmentBroadcastAck],
) -> Result<(), P2pError> {
    if required_ackers.is_empty() {
        return Err(P2pError::QuorumNotMet { have: 0, need: 1 });
    }
    let expected: HashSet<u8> = required_ackers.iter().copied().collect();
    if expected.len() != required_ackers.len() {
        return Err(P2pError::InvalidTransition(
            "duplicate seat in required commitment broadcast acknowledgements",
        ));
    }
    let mut seen = HashSet::with_capacity(expected.len());
    for ack in acks {
        if ack.phase != phase
            || ack.owner_seat != expected_owner_seat
            || ack.sender_seat != expected_sender_seat
        {
            continue;
        }
        if !expected.contains(&ack.acker_seat) {
            return Err(P2pError::InvalidTransition(
                "unexpected seat in commitment broadcast acknowledgements",
            ));
        }
        verify_commitment_broadcast_ack(
            phase,
            match_id,
            identities,
            expected_epoch,
            expected_kyoku_index,
            expected_owner_seat,
            expected_sender_seat,
            expected_digest,
            ack,
        )?;
        if !seen.insert(ack.acker_seat) {
            return Err(P2pError::InvalidTransition(
                "duplicate commitment broadcast acknowledgement",
            ));
        }
    }
    if seen.len() != expected.len() {
        return Err(P2pError::QuorumNotMet {
            have: seen.len(),
            need: expected.len(),
        });
    }
    Ok(())
}

/// Opaque staged mental-deck transaction for a single peer while setting up a new kyoku.
/// Allows aborting a failed Stage A / Stage B exchange without disturbing the active kyoku.
pub struct StagedKyokuDeck {
    owner_seat: u8,
    match_id: String,
    kyoku_index: u32,
    deck_peer: Option<MentalDeckPeer>,
    common_lock_commits: BTreeMap<u8, P384PointBytes>,
    stage_a_out_digests: BTreeMap<u8, StateHash>,
    escrow_commit_digests: BTreeMap<u8, StateHash>,
    initial_own_slots: BTreeMap<u8, (u8, TileSlotProof)>,
}

impl fmt::Debug for StagedKyokuDeck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StagedKyokuDeck")
            .field("owner_seat", &self.owner_seat)
            .field("kyoku_index", &self.kyoku_index)
            .field("has_deck_peer", &self.deck_peer.is_some())
            .field("recorded_stage_a_commits", &self.common_lock_commits.len())
            .field("recorded_stage_a_decks", &self.stage_a_out_digests.len())
            .field("recorded_escrow_digests", &self.escrow_commit_digests.len())
            .field("staged_own_slots", &self.initial_own_slots.len())
            .finish_non_exhaustive()
    }
}

impl Drop for StagedKyokuDeck {
    fn drop(&mut self) {
        self.deck_peer = None;
        zeroize_hand_map(&mut self.initial_own_slots);
    }
}

/// Opaque staged proactive reshare update for a single peer, applied atomically alongside
/// a verified [`EpochChangeCert`]. Zeroized automatically if dropped uncommitted.
pub struct StagedReshare {
    owner_seat: u8,
    match_id: String,
    target_epoch: u32,
    kyoku_index: u32,
    deck_peer: Option<MentalDeckPeer>,
    pending_commit_digests: BTreeMap<ReshareDigestKey, StateHash>,
}

impl fmt::Debug for StagedReshare {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StagedReshare")
            .field("owner_seat", &self.owner_seat)
            .field("target_epoch", &self.target_epoch)
            .field("kyoku_index", &self.kyoku_index)
            .field("has_deck_peer", &self.deck_peer.is_some())
            .field("pending_commit_digests", &self.pending_commit_digests.len())
            .finish_non_exhaustive()
    }
}

impl Drop for StagedReshare {
    fn drop(&mut self) {
        self.deck_peer = None;
    }
}

/// Opaque staged local wall created solely inside the lone surviving peer during `Option 1`
/// (`SingleSurvivorUnrated`) operation. Zeroized automatically if dropped uncommitted.
pub struct StagedLocalWall {
    owner_seat: u8,
    match_id: String,
    kyoku_index: u32,
    wall: Vec<u8>,
    initial_own_slots: BTreeMap<u8, (u8, TileSlotProof)>,
}

impl StagedLocalWall {
    /// Peek a slot from the staged single-survivor local wall while initializing a new kyoku.
    pub(crate) fn slot_tile(&self, slot: usize) -> Option<(u8, TileSlotProof)> {
        let slot_u8 = u8::try_from(slot).ok()?;
        let tid = *self.wall.get(slot)?;
        Some((
            tid,
            TileSlotProof {
                slot: slot_u8,
                tid,
                combined_unlock_scalar: P384ScalarBytes::ZERO,
            },
        ))
    }

    pub(crate) fn record_own_slot(&mut self, slot: u8, tid: u8, proof: TileSlotProof) {
        self.initial_own_slots.insert(slot, (tid, proof));
    }
}

impl fmt::Debug for StagedLocalWall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StagedLocalWall")
            .field("owner_seat", &self.owner_seat)
            .field("kyoku_index", &self.kyoku_index)
            .field("wall_len", &self.wall.len())
            .field("staged_own_slots", &self.initial_own_slots.len())
            .finish_non_exhaustive()
    }
}

impl Drop for StagedLocalWall {
    fn drop(&mut self) {
        self.wall.zeroize();
        self.wall.clear();
        zeroize_hand_map(&mut self.initial_own_slots);
    }
}

/// Individual Peer Node in a Server-less Steam P2P Table.
///
/// Each host in a real networked deployment instantiates strictly ONE `P2pPeerNode`.
/// All private key material (`ml_dsa_keypair`, `ml_kem_keypair`, `deck_peer`, `own_hand_slots`,
/// and `single_survivor_local_wall`) is strictly private, omitted from [`fmt::Debug`], and
/// explicitly scrubbed on cleanup / [`Drop`].
pub struct P2pPeerNode {
    seat: u8,
    match_id: String,
    num_players: u8,
    ml_dsa_keypair: MlDsa87Keypair,
    ml_kem_keypair: MlKem1024Keypair,
    deck_peer: Option<MentalDeckPeer>,
    /// Private map `slot -> (tid, TileSlotProof)` ONLY for slots owned by `self.seat`.
    own_hand_slots: BTreeMap<u8, (u8, TileSlotProof)>,
    /// Populated ONLY inside the sole surviving node in `SingleSurvivorUnrated` mode.
    /// Always empty whenever `integrity_mode == P2pIntegrityMode::CryptographicQuorumVerified`.
    single_survivor_local_wall: Vec<u8>,
    identities: Vec<SeatIdentity>,
    roles: Vec<SeatRole>,
    epoch: u32,
    revision: u32,
    kyoku_index: u32,
    integrity_mode: P2pIntegrityMode,
    quorum_threshold: usize,
    is_done: bool,
    kyoku_audit_open: bool,
    board: Option<PublicKyokuBoard>,
    slash_log: Vec<SlashEvidence>,
    quorum_log: Vec<QuorumCertificate>,
    epoch_history: Vec<EpochChangeCert>,
    common_lock_commits: BTreeMap<(u32, u8), P384PointBytes>,
    escrow_commit_digests: BTreeMap<(u32, u8), StateHash>,
    stage_b_acked_digests: BTreeMap<(u32, u32, u8), StateHash>,
    reshare_commit_digests: BTreeMap<ReshareDigestKey, StateHash>,
}

impl fmt::Debug for P2pPeerNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("P2pPeerNode")
            .field("seat", &self.seat)
            .field("match_id", &self.match_id)
            .field("num_players", &self.num_players)
            .field("epoch", &self.epoch)
            .field("revision", &self.revision)
            .field("kyoku_index", &self.kyoku_index)
            .field("integrity_mode", &self.integrity_mode)
            .field("quorum_threshold", &self.quorum_threshold)
            .field("is_done", &self.is_done)
            .field("has_deck_peer", &self.deck_peer.is_some())
            .field("known_private_slots", &self.own_hand_slots.len())
            .field(
                "has_single_survivor_local_wall",
                &!self.single_survivor_local_wall.is_empty(),
            )
            .field("slash_log_len", &self.slash_log.len())
            .field("quorum_log_len", &self.quorum_log.len())
            .field("epoch_history_len", &self.epoch_history.len())
            .finish_non_exhaustive()
    }
}

impl Drop for P2pPeerNode {
    fn drop(&mut self) {
        self.clear_ephemeral_secrets();
        // `ml_dsa_keypair` and `ml_kem_keypair` zeroize their secret keys on drop via crate support.
    }
}

impl P2pPeerNode {
    /// Construct an unbound peer node owning only its post-quantum keypairs.
    /// Call [`Self::bind_table`] before executing table protocol methods, or construct
    /// directly via [`Self::try_new_for_table`].
    pub fn new(seat: u8, signing_keypair: MlDsa87Keypair, kem_keypair: MlKem1024Keypair) -> Self {
        Self {
            seat,
            match_id: String::new(),
            num_players: 0,
            ml_dsa_keypair: signing_keypair,
            ml_kem_keypair: kem_keypair,
            deck_peer: None,
            own_hand_slots: BTreeMap::new(),
            single_survivor_local_wall: Vec::new(),
            identities: Vec::new(),
            roles: Vec::new(),
            epoch: 0,
            revision: 0,
            kyoku_index: 0,
            integrity_mode: P2pIntegrityMode::CryptographicQuorumVerified,
            quorum_threshold: 0,
            is_done: false,
            kyoku_audit_open: false,
            board: None,
            slash_log: Vec::new(),
            quorum_log: Vec::new(),
            epoch_history: Vec::new(),
            common_lock_commits: BTreeMap::new(),
            escrow_commit_digests: BTreeMap::new(),
            stage_b_acked_digests: BTreeMap::new(),
            reshare_commit_digests: BTreeMap::new(),
        }
    }

    /// Construct a peer node bound to a specific table roster, verifying that `identities[seat]`
    /// matches the node's private `ML-DSA-87` and `ML-KEM-1024` keypairs.
    pub fn try_new_for_table(
        seat: u8,
        match_id: impl Into<String>,
        num_players: u8,
        identities: Vec<SeatIdentity>,
        roles: Vec<SeatRole>,
        signing_keypair: MlDsa87Keypair,
        kem_keypair: MlKem1024Keypair,
    ) -> Result<Self, P2pError> {
        let mut node = Self::new(seat, signing_keypair, kem_keypair);
        node.bind_table(match_id, num_players, identities, roles)?;
        Ok(node)
    }

    /// Bind an unbound peer node to its table identity set and initial seat roles.
    pub fn bind_table(
        &mut self,
        match_id: impl Into<String>,
        num_players: u8,
        identities: Vec<SeatIdentity>,
        roles: Vec<SeatRole>,
    ) -> Result<(), P2pError> {
        if self.num_players != 0 {
            return Err(P2pError::InvalidTransition("peer node already bound"));
        }
        let match_id = match_id.into();
        if match_id.is_empty() {
            return Err(P2pError::InvalidTransition("match_id must not be empty"));
        }
        if num_players != 3 && num_players != 4 {
            return Err(P2pError::InvalidTransition("num_players must be 3 or 4"));
        }
        let np = num_players as usize;
        if identities.len() != np || roles.len() != np || self.seat >= num_players {
            return Err(P2pError::InvalidTransition(
                "invalid seat identities or roles length",
            ));
        }
        let mut seen_dsa = HashSet::with_capacity(np);
        let mut seen_kem = HashSet::with_capacity(np);
        for (idx, id) in identities.iter().enumerate() {
            if id.seat as usize != idx {
                return Err(P2pError::InvalidTransition(
                    "seat identities must be ordered",
                ));
            }
            if !seen_dsa.insert(&id.ml_dsa_pubkey) || !seen_kem.insert(&id.ml_kem_encaps_key) {
                return Err(P2pError::InvalidTransition(
                    "duplicate seat public key in identities",
                ));
            }
        }
        let my_id = &identities[self.seat as usize];
        if my_id.ml_dsa_pubkey != *self.ml_dsa_keypair.public_key()
            || my_id.ml_kem_encaps_key != *self.ml_kem_keypair.encaps_key()
        {
            return Err(P2pError::InvalidTransition(
                "local keypairs do not match seat identity",
            ));
        }
        if roles[self.seat as usize] != SeatRole::OnlineHuman {
            return Err(P2pError::SeatNotActive { seat: self.seat });
        }
        let online_count = roles
            .iter()
            .filter(|&&r| r == SeatRole::OnlineHuman)
            .count();
        self.clear_ephemeral_secrets();
        self.match_id = match_id;
        self.num_players = num_players;
        self.identities = identities;
        self.roles = roles;
        self.epoch = 0;
        self.revision = 0;
        self.kyoku_index = 0;
        self.integrity_mode = if online_count >= 2 {
            P2pIntegrityMode::CryptographicQuorumVerified
        } else {
            P2pIntegrityMode::SingleSurvivorUnrated
        };
        self.quorum_threshold = required_quorum(online_count);
        self.is_done = false;
        self.kyoku_audit_open = false;
        self.board = None;
        self.slash_log.clear();
        self.quorum_log.clear();
        self.epoch_history.clear();
        self.common_lock_commits.clear();
        self.escrow_commit_digests.clear();
        self.stage_b_acked_digests.clear();
        self.reshare_commit_digests.clear();
        Ok(())
    }

    pub(crate) fn set_kyoku_audit_open(&mut self, open: bool) {
        self.kyoku_audit_open = open;
    }

    fn sorted_online_humans(&self) -> Vec<u8> {
        self.roles
            .iter()
            .enumerate()
            .filter_map(|(idx, &r)| (r == SeatRole::OnlineHuman).then_some(idx as u8))
            .collect()
    }

    fn check_staged_deck(&self, staged: &StagedKyokuDeck) -> Result<(), P2pError> {
        if staged.owner_seat != self.seat
            || staged.match_id != self.match_id
            || staged
                .deck_peer
                .as_ref()
                .is_some_and(|dp| dp.seat != self.seat)
        {
            return Err(P2pError::InvalidTransition(
                "staged kyoku deck does not belong to this peer node or match",
            ));
        }
        Ok(())
    }

    fn check_staged_reshare(&self, staged: &StagedReshare) -> Result<(), P2pError> {
        if staged.owner_seat != self.seat
            || staged.match_id != self.match_id
            || staged
                .deck_peer
                .as_ref()
                .is_some_and(|dp| dp.seat != self.seat)
        {
            return Err(P2pError::InvalidTransition(
                "staged reshare does not belong to this peer node or match",
            ));
        }
        Ok(())
    }

    fn check_staged_local_wall(&self, staged: &StagedLocalWall) -> Result<(), P2pError> {
        if staged.owner_seat != self.seat || staged.match_id != self.match_id {
            return Err(P2pError::InvalidTransition(
                "staged local wall does not belong to this peer node or match",
            ));
        }
        Ok(())
    }

    fn prune_old_commitment_maps(&mut self, anchor_kyoku: u32) {
        let min_kyoku = anchor_kyoku.saturating_sub(COMMIT_HISTORY_WINDOW);
        self.common_lock_commits.retain(|&(k, _), _| k >= min_kyoku);
        self.escrow_commit_digests
            .retain(|&(k, _), _| k >= min_kyoku);
        self.stage_b_acked_digests
            .retain(|&(_, k, _), _| k >= min_kyoku);
        self.reshare_commit_digests
            .retain(|&(ep, k, _, _), _| ep >= self.epoch || k >= min_kyoku);
    }

    fn validate_certified_reshare_context(
        &self,
        crashed_seat: u8,
        cert: &EpochChangeCert,
        new_epoch: u32,
        quorum_seats: &[u8],
        survivor_seats: Option<&[u8]>,
        new_threshold: usize,
    ) -> Result<(), P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        if self.integrity_mode != P2pIntegrityMode::CryptographicQuorumVerified {
            return Err(P2pError::InvalidTransition(
                "proactive reshare requires cryptographic quorum mode",
            ));
        }
        verify_epoch_change_cert(
            &self.match_id,
            &self.identities,
            &self.roles,
            self.epoch,
            self.revision,
            crashed_seat,
            cert,
        )?;
        let expected_epoch = self
            .epoch
            .checked_add(1)
            .ok_or(P2pError::InvalidTransition("epoch counter overflow"))?;
        if new_epoch != cert.new_epoch || new_epoch != expected_epoch {
            return Err(P2pError::StaleEpoch {
                got: new_epoch,
                current: self.epoch,
            });
        }
        let online_before = self
            .roles
            .iter()
            .filter(|&&r| r == SeatRole::OnlineHuman)
            .count();
        let derived_survivors: Vec<u8> = self
            .roles
            .iter()
            .enumerate()
            .filter_map(|(idx, &r)| {
                let seat = idx as u8;
                (r == SeatRole::OnlineHuman && seat != crashed_seat).then_some(seat)
            })
            .collect();
        if derived_survivors.len() < 2 || !derived_survivors.contains(&self.seat) {
            return Err(P2pError::InvalidTransition(
                "proactive reshare requires at least 2 online survivors including self",
            ));
        }
        if let Some(provided) = survivor_seats
            && provided != derived_survivors.as_slice()
        {
            return Err(P2pError::InvalidTransition(
                "survivor_seats must match sorted post-cert online human seats",
            ));
        }
        let cert_threshold = usize::from(cert.threshold_after);
        if cert_threshold < 2 || new_threshold != cert_threshold {
            return Err(P2pError::InvalidTransition(
                "reshare threshold does not match certified post-epoch threshold",
            ));
        }
        let mut seen_q = HashSet::with_capacity(quorum_seats.len());
        for &qs in quorum_seats {
            if !derived_survivors.contains(&qs) || !seen_q.insert(qs) {
                return Err(P2pError::InvalidTransition(
                    "quorum_seats must be a unique subset of post-cert survivor seats",
                ));
            }
        }
        let need_q = required_quorum(online_before);
        if quorum_seats.len() < need_q {
            return Err(P2pError::QuorumNotMet {
                have: quorum_seats.len(),
                need: need_q,
            });
        }
        Ok(())
    }

    /// Explicitly scrub all ephemeral per-kyoku lock scalars, escrow shares, private hand proofs,
    /// and any single-survivor local wall from RAM.
    pub fn clear_ephemeral_secrets(&mut self) {
        self.deck_peer = None;
        zeroize_hand_map(&mut self.own_hand_slots);
        self.single_survivor_local_wall.zeroize();
        self.single_survivor_local_wall.clear();
    }

    #[inline]
    pub const fn seat(&self) -> u8 {
        self.seat
    }

    #[inline]
    pub fn match_id(&self) -> &str {
        &self.match_id
    }

    #[inline]
    pub fn public_signing_key(&self) -> &MlDsa87PublicKey {
        self.ml_dsa_keypair.public_key()
    }

    #[inline]
    pub fn public_encaps_key(&self) -> &MlKem1024EncapsKey {
        self.ml_kem_keypair.encaps_key()
    }

    #[inline]
    pub const fn epoch(&self) -> u32 {
        self.epoch
    }

    #[inline]
    pub const fn revision(&self) -> u32 {
        self.revision
    }

    #[inline]
    pub const fn kyoku_index(&self) -> u32 {
        self.kyoku_index
    }

    #[inline]
    pub const fn integrity_mode(&self) -> P2pIntegrityMode {
        self.integrity_mode
    }

    #[inline]
    pub const fn quorum_threshold(&self) -> usize {
        self.quorum_threshold
    }

    #[inline]
    pub const fn is_done(&self) -> bool {
        self.is_done
    }

    #[inline]
    pub fn roles(&self) -> &[SeatRole] {
        &self.roles
    }

    #[inline]
    pub fn identities(&self) -> &[SeatIdentity] {
        &self.identities
    }

    #[inline]
    pub fn board(&self) -> Option<&PublicKyokuBoard> {
        self.board.as_ref()
    }

    #[inline]
    pub fn slash_log(&self) -> &[SlashEvidence] {
        &self.slash_log
    }

    #[inline]
    pub fn quorum_log(&self) -> &[QuorumCertificate] {
        &self.quorum_log
    }

    #[inline]
    pub fn epoch_history(&self) -> &[EpochChangeCert] {
        &self.epoch_history
    }

    /// Return the human cohort that participated in locking the active kyoku's deck.
    pub fn deck_human_seats(&self) -> Option<&[u8]> {
        self.deck_peer.as_ref().map(|dp| dp.human_seats.as_slice())
    }

    /// Return the minimum active Shamir threshold stored on this peer for `owner_seat`.
    pub fn threshold_for_owner(&self, owner_seat: u8) -> Option<usize> {
        self.deck_peer
            .as_ref()
            .and_then(|dp| dp.threshold_for_owner(owner_seat))
    }

    /// Return the active Shamir threshold stored on this peer for `owner_seat` at `slot`.
    pub fn threshold_for_owner_slot(&self, owner_seat: u8, slot: usize) -> Option<usize> {
        self.deck_peer
            .as_ref()
            .and_then(|dp| dp.threshold_for_owner_slot(owner_seat, slot))
    }

    /// Confirm that this peer does NOT hold plaintext tiles beyond its own unlocked hand slots.
    pub fn known_private_slot_count(&self) -> usize {
        self.own_hand_slots.len()
    }

    /// Return `true` iff this peer holds no plaintext local wall in RAM, operates in
    /// `CryptographicQuorumVerified` mode, and holds a non-empty encrypted `locked_wall`.
    pub fn has_zero_plaintext_wall_in_ram(&self) -> bool {
        self.integrity_mode == P2pIntegrityMode::CryptographicQuorumVerified
            && self.single_survivor_local_wall.is_empty()
            && self
                .deck_peer
                .as_ref()
                .is_some_and(|dp| !dp.locked_wall.is_empty())
    }

    /// Return this peer's own unspent `(slot, tid, proof)` entries against `board`, sorted by `tid`.
    /// Never reveals or queries any other seat's hand.
    pub fn own_unspent_hand_slots(
        &self,
        board: &PublicKyokuBoard,
    ) -> Vec<(usize, u8, TileSlotProof)> {
        let mut out = Vec::new();
        for (&slot_u8, &(tid, proof)) in &self.own_hand_slots {
            let slot = slot_u8 as usize;
            if board.slot_owner.get(slot).copied().flatten() == Some(self.seat)
                && !board.slot_spent.get(slot).copied().unwrap_or(true)
            {
                out.push((slot, tid, proof));
            }
        }
        out.sort_by_key(|&(_, tid, _)| tid);
        out
    }

    /// Remove and zeroize a spent private slot entry from this peer's hand map.
    pub fn remove_spent_own_slot(&mut self, slot: u8) {
        if let Some((mut tid, mut proof)) = self.own_hand_slots.remove(&slot) {
            tid.zeroize();
            proof.combined_unlock_scalar.zeroize();
        }
    }

    /// Insert a newly decrypted slot into this peer's private hand map (used in single-survivor draw).
    pub(crate) fn insert_own_slot(&mut self, slot: u8, tid: u8, proof: TileSlotProof) {
        self.own_hand_slots.insert(slot, (tid, proof));
    }

    // --- Stage A / Stage B Mental-Deck Protocol (Transactional via `StagedKyokuDeck`) ---

    /// Initialize fresh ephemeral lock scalars for `kyoku_index` across `active_humans`.
    pub fn begin_kyoku_deck(
        &self,
        kyoku_index: u32,
        active_humans: Vec<u8>,
        rng: &mut impl CryptoRng,
    ) -> Result<StagedKyokuDeck, P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        if self.integrity_mode != P2pIntegrityMode::CryptographicQuorumVerified {
            return Err(P2pError::InvalidTransition(
                "mental deck requires cryptographic quorum mode",
            ));
        }
        let expected_humans = self.sorted_online_humans();
        if expected_humans.len() < 2 || active_humans != expected_humans {
            return Err(P2pError::InvalidTransition(
                "active_humans must equal sorted current online human seats with length >= 2",
            ));
        }
        if kyoku_index < self.kyoku_index {
            return Err(P2pError::InvalidTransition("kyoku_index must be monotonic"));
        }
        let dp = MentalDeckPeer::try_new(self.seat, self.num_players, active_humans, rng)
            .map_err(P2pError::MentalDeck)?;
        let mut common_lock_commits = BTreeMap::new();
        common_lock_commits.insert(self.seat, dp.common_lock_commit());
        Ok(StagedKyokuDeck {
            owner_seat: self.seat,
            match_id: self.match_id.clone(),
            kyoku_index,
            deck_peer: Some(dp),
            common_lock_commits,
            stage_a_out_digests: BTreeMap::new(),
            escrow_commit_digests: BTreeMap::new(),
            initial_own_slots: BTreeMap::new(),
        })
    }

    /// Execute Stage A shuffle + common lock and return a signed [`StageAShuffleMsg`] committing
    /// to `Q_common = common_lock * G` prior to Stage B.
    pub fn stage_a_shuffle(
        &self,
        staged: &StagedKyokuDeck,
        incoming_deck: &[P384PointBytes],
        rng: &mut impl CryptoRng,
    ) -> Result<StageAShuffleMsg, P2pError> {
        self.check_staged_deck(staged)?;
        let dp = staged
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing staged deck peer"))?;
        let out_deck = dp
            .round1_shuffle_and_common_lock(incoming_deck, rng)
            .map_err(P2pError::MentalDeck)?;
        let common_lock_commit = dp.common_lock_commit();
        let payload = stage_a_signing_payload(
            &self.match_id,
            staged.kyoku_index,
            self.seat,
            &common_lock_commit,
            &out_deck,
        );
        let signature = self.ml_dsa_keypair.sign(&payload);
        Ok(StageAShuffleMsg {
            match_id: self.match_id.clone(),
            kyoku_index: staged.kyoku_index,
            sender_seat: self.seat,
            common_lock_commit,
            out_deck,
            signature,
        })
    }

    /// Verify a peer's signed [`StageAShuffleMsg`] and pin both its pre-Stage-B `common_lock_commit`
    /// and `out_deck` SHA-384 digest inside `staged`, rejecting equivocation on conflict.
    pub fn verify_and_record_stage_a_on_staged(
        &self,
        staged: &mut StagedKyokuDeck,
        msg: &StageAShuffleMsg,
    ) -> Result<(), P2pError> {
        self.check_staged_deck(staged)?;
        let dp = staged
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing staged deck peer"))?;
        if !dp.human_seats.contains(&msg.sender_seat) {
            return Err(P2pError::InvalidTransition(
                "Stage A sender is not in active human cohort",
            ));
        }
        if msg.out_deck.len() != dp.num_slots {
            return Err(P2pError::MentalDeck(MentalDeckError::InvalidDeckSize {
                got: msg.out_deck.len(),
                expected: dp.num_slots,
            }));
        }
        verify_stage_a_shuffle_msg(
            &self.match_id,
            &self.identities,
            staged.kyoku_index,
            msg.sender_seat,
            msg,
        )?;
        let out_digest = stage_a_out_deck_digest(&msg.out_deck);
        if let Some(prev) = staged.common_lock_commits.get(&msg.sender_seat)
            && *prev != msg.common_lock_commit
        {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: msg.sender_seat,
                },
            ));
        }
        if let Some(prev_out) = staged.stage_a_out_digests.get(&msg.sender_seat)
            && *prev_out != out_digest
        {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: msg.sender_seat,
                },
            ));
        }
        staged
            .common_lock_commits
            .entry(msg.sender_seat)
            .or_insert(msg.common_lock_commit);
        staged
            .stage_a_out_digests
            .entry(msg.sender_seat)
            .or_insert(out_digest);
        Ok(())
    }

    /// Execute Stage B per-slot re-locking and Feldman VSS sharing with full match/kyoku context
    /// binding, emitting the sender-signed [`EscrowCommitmentBroadcast`] and per-recipient
    /// sender-authenticated [`SignedPqSealedEnvelope`]s.
    pub fn stage_b_lock_and_escrow(
        &self,
        staged: &mut StagedKyokuDeck,
        shuffled_deck: &[P384PointBytes],
        threshold: usize,
        rng: &mut impl CryptoRng,
    ) -> Result<StageBLockOutput, P2pError> {
        self.check_staged_deck(staged)?;
        let kyoku_index = staged.kyoku_index;
        let dp = staged
            .deck_peer
            .as_mut()
            .ok_or(P2pError::InvalidTransition("missing staged deck peer"))?;
        let (next_deck, bundle, pkgs) = dp
            .round2_apply_slot_locks_and_escrow_with_context(
                &self.match_id,
                kyoku_index,
                shuffled_deck,
                threshold,
                rng,
            )
            .map_err(P2pError::MentalDeck)?;
        let commitment_digest =
            bundle.commitment_digest(&self.match_id, kyoku_index, shuffled_deck, &next_deck);
        let bcast_payload = escrow_broadcast_signing_payload(
            &self.match_id,
            kyoku_index,
            self.seat,
            bundle.threshold,
            &bundle.common_lock_commit,
            &commitment_digest,
        );
        let broadcast = EscrowCommitmentBroadcast {
            match_id: self.match_id.clone(),
            kyoku_index,
            owner_seat: self.seat,
            threshold: bundle.threshold,
            common_lock_commit: bundle.common_lock_commit,
            commitment_digest,
            signature: self.ml_dsa_keypair.sign(&bcast_payload),
        };
        let mut sealed_envs = Vec::with_capacity(pkgs.len());
        for pkg in &pkgs {
            let target_id = self.identities.get(pkg.target_seat as usize).ok_or(
                P2pError::InvalidTransition("escrow target seat out of range"),
            )?;
            let signed_env = pkg
                .seal_authenticated_for_peer(
                    &self.match_id,
                    kyoku_index,
                    &self.ml_dsa_keypair,
                    &target_id.ml_kem_encaps_key,
                    rng,
                )
                .map_err(P2pError::MentalDeck)?;
            sealed_envs.push((pkg.target_seat, signed_env));
        }
        Ok((next_deck, bundle, broadcast, sealed_envs))
    }

    /// Verify a Stage B [`EscrowCommitmentBroadcast`] against `expected_kyoku_index` and the
    /// pinned pre-Stage-B `common_lock_commit`, reject equivocation against any prior broadcast
    /// digest or echo ACK recorded on `self`, prune stale entries, and return a signed echo ACK.
    pub fn verify_and_record_commit_broadcast(
        &mut self,
        expected_kyoku_index: u32,
        broadcast: &EscrowCommitmentBroadcast,
    ) -> Result<CommitmentBroadcastAck, P2pError> {
        if self.roles.get(usize::from(broadcast.owner_seat)) != Some(&SeatRole::OnlineHuman) {
            return Err(P2pError::SeatNotActive {
                seat: broadcast.owner_seat,
            });
        }
        verify_escrow_commitment_broadcast(
            &self.match_id,
            &self.identities,
            expected_kyoku_index,
            broadcast.owner_seat,
            broadcast,
        )?;
        if expected_kyoku_index < self.kyoku_index.saturating_sub(COMMIT_HISTORY_WINDOW) {
            return Err(P2pError::InvalidTransition(
                "stale kyoku_index for escrow commitment broadcast",
            ));
        }
        let key = (expected_kyoku_index, broadcast.owner_seat);
        let prev_q =
            self.common_lock_commits
                .get(&key)
                .copied()
                .ok_or(P2pError::InvalidTransition(
                    "missing pinned Stage A common_lock_commit for escrow owner",
                ))?;
        if prev_q != broadcast.common_lock_commit {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: broadcast.owner_seat,
                },
            ));
        }
        if let Some(prev_digest) = self.escrow_commit_digests.get(&key)
            && *prev_digest != broadcast.commitment_digest
        {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: broadcast.owner_seat,
                },
            ));
        }
        let ack_key = (self.epoch, expected_kyoku_index, broadcast.owner_seat);
        if let Some(prev_ack) = self.stage_b_acked_digests.get(&ack_key)
            && *prev_ack != broadcast.commitment_digest
        {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: broadcast.owner_seat,
                },
            ));
        }
        self.prune_old_commitment_maps(self.kyoku_index);
        if (self.escrow_commit_digests.len() >= MAX_COMMIT_CACHE_ENTRIES
            && !self.escrow_commit_digests.contains_key(&key))
            || (self.stage_b_acked_digests.len() >= MAX_COMMIT_CACHE_ENTRIES
                && !self.stage_b_acked_digests.contains_key(&ack_key))
        {
            return Err(P2pError::InvalidTransition(
                "escrow commitment digest cache capacity exceeded",
            ));
        }
        self.escrow_commit_digests
            .entry(key)
            .or_insert(broadcast.commitment_digest);
        self.stage_b_acked_digests
            .entry(ack_key)
            .or_insert(broadcast.commitment_digest);
        Ok(self.sign_commitment_ack(
            CommitmentPhase::StageBEscrow,
            self.epoch,
            expected_kyoku_index,
            broadcast.owner_seat,
            broadcast.owner_seat,
            broadcast.commitment_digest,
        ))
    }

    /// Verify and record a Stage B [`EscrowCommitmentBroadcast`] inside `staged` while persisting
    /// the echoed digest on `self` keyed by `(epoch, kyoku_index, owner_seat)` to prevent signing
    /// conflicting echo ACKs across retries.
    pub fn verify_and_record_commit_broadcast_on_staged(
        &mut self,
        staged: &mut StagedKyokuDeck,
        broadcast: &EscrowCommitmentBroadcast,
    ) -> Result<CommitmentBroadcastAck, P2pError> {
        self.check_staged_deck(staged)?;
        let ki = staged.kyoku_index;
        if ki < self.kyoku_index {
            return Err(P2pError::InvalidTransition("staged kyoku_index is stale"));
        }
        let dp = staged
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing staged deck peer"))?;
        if !dp.human_seats.contains(&broadcast.owner_seat) {
            return Err(P2pError::InvalidTransition(
                "escrow broadcast owner is not in active human cohort",
            ));
        }
        verify_escrow_commitment_broadcast(
            &self.match_id,
            &self.identities,
            ki,
            broadcast.owner_seat,
            broadcast,
        )?;
        let expected_q = staged
            .common_lock_commits
            .get(&broadcast.owner_seat)
            .copied()
            .ok_or(P2pError::InvalidTransition(
                "missing pinned Stage A common_lock_commit for escrow owner",
            ))?;
        if expected_q != broadcast.common_lock_commit {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: broadcast.owner_seat,
                },
            ));
        }
        if let Some(prev_digest) = staged.escrow_commit_digests.get(&broadcast.owner_seat)
            && *prev_digest != broadcast.commitment_digest
        {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: broadcast.owner_seat,
                },
            ));
        }
        if let Some(prev_committed) = self.escrow_commit_digests.get(&(ki, broadcast.owner_seat))
            && *prev_committed != broadcast.commitment_digest
        {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: broadcast.owner_seat,
                },
            ));
        }
        let ack_key = (self.epoch, ki, broadcast.owner_seat);
        if let Some(prev_ack) = self.stage_b_acked_digests.get(&ack_key)
            && *prev_ack != broadcast.commitment_digest
        {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: broadcast.owner_seat,
                },
            ));
        }
        self.prune_old_commitment_maps(self.kyoku_index);
        if self.stage_b_acked_digests.len() >= MAX_COMMIT_CACHE_ENTRIES
            && !self.stage_b_acked_digests.contains_key(&ack_key)
        {
            return Err(P2pError::InvalidTransition(
                "stage B ACK digest cache capacity exceeded",
            ));
        }
        staged
            .escrow_commit_digests
            .entry(broadcast.owner_seat)
            .or_insert(broadcast.commitment_digest);
        self.stage_b_acked_digests
            .entry(ack_key)
            .or_insert(broadcast.commitment_digest);
        Ok(self.sign_commitment_ack(
            CommitmentPhase::StageBEscrow,
            self.epoch,
            ki,
            broadcast.owner_seat,
            broadcast.owner_seat,
            broadcast.commitment_digest,
        ))
    }

    /// Verify unanimous peer echo ACKs for `broadcast`, match `bundle`'s canonical digest,
    /// authenticate & decrypt `sealed_pkg`, verify Stage B DLEQ + Feldman commitments, and install
    /// `owner_seat`'s escrow state inside `staged`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Installation needs the staged deck, both deck snapshots and peer messages together."
    )]
    pub fn install_stage_b_escrow(
        &self,
        staged: &mut StagedKyokuDeck,
        expected_threshold: usize,
        bundle: &EscrowCommitmentBundle,
        broadcast: &EscrowCommitmentBroadcast,
        acks: &[CommitmentBroadcastAck],
        stage_b_in_deck: &[P384PointBytes],
        stage_b_out_deck: &[P384PointBytes],
        sealed_pkg: &SignedPqSealedEnvelope,
    ) -> Result<(), P2pError> {
        self.check_staged_deck(staged)?;
        let kyoku_index = staged.kyoku_index;
        verify_escrow_commitment_broadcast(
            &self.match_id,
            &self.identities,
            kyoku_index,
            bundle.owner_seat,
            broadcast,
        )?;
        if broadcast.threshold as usize != expected_threshold {
            return Err(P2pError::MentalDeck(
                MentalDeckError::InvalidEscrowCommitment {
                    culprit_seat: bundle.owner_seat,
                    slot: 0,
                },
            ));
        }
        if bundle.common_lock_commit != broadcast.common_lock_commit {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: bundle.owner_seat,
                },
            ));
        }
        let recorded_digest = staged
            .escrow_commit_digests
            .get(&bundle.owner_seat)
            .copied()
            .ok_or(P2pError::InvalidTransition(
                "missing pinned Stage B escrow commitment digest for owner",
            ))?;
        if recorded_digest != broadcast.commitment_digest {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: bundle.owner_seat,
                },
            ));
        }
        if let Some(acked_digest) =
            self.stage_b_acked_digests
                .get(&(self.epoch, kyoku_index, bundle.owner_seat))
            && *acked_digest != broadcast.commitment_digest
        {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: bundle.owner_seat,
                },
            ));
        }
        let expected_q = staged
            .common_lock_commits
            .get(&bundle.owner_seat)
            .copied()
            .ok_or(P2pError::InvalidTransition(
                "missing pinned Stage A common_lock_commit for escrow owner",
            ))?;
        if expected_q != broadcast.common_lock_commit {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: bundle.owner_seat,
                },
            ));
        }
        let active_humans = staged
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing staged deck peer"))?
            .human_seats
            .clone();
        verify_all_acks(
            CommitmentPhase::StageBEscrow,
            &self.match_id,
            &self.identities,
            self.epoch,
            kyoku_index,
            bundle.owner_seat,
            bundle.owner_seat,
            &broadcast.commitment_digest,
            &active_humans,
            acks,
        )?;
        let actual_digest = bundle.commitment_digest(
            &self.match_id,
            kyoku_index,
            stage_b_in_deck,
            stage_b_out_deck,
        );
        if actual_digest != broadcast.commitment_digest {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: bundle.owner_seat,
                },
            ));
        }
        let sender_pk = &self
            .identities
            .get(bundle.owner_seat as usize)
            .ok_or(P2pError::InvalidTransition(
                "escrow owner seat out of range",
            ))?
            .ml_dsa_pubkey;
        let my_pkg = EscrowSharePackage::open_authenticated_from_envelope(
            &self.match_id,
            kyoku_index,
            bundle.owner_seat,
            sender_pk,
            self.seat,
            &self.ml_kem_keypair,
            sealed_pkg,
        )
        .map_err(|e| match e {
            MentalDeckError::EnvelopeAuthenticationFailed { sender_seat, .. } => {
                P2pError::InvalidSignature {
                    seat: sender_seat,
                    reason: "invalid ML-DSA-87 signature on escrow envelope",
                }
            }
            other => P2pError::MentalDeck(other),
        })?;
        let dp = staged
            .deck_peer
            .as_mut()
            .ok_or(P2pError::InvalidTransition("missing staged deck peer"))?;
        dp.receive_and_verify_escrow_with_context(
            &self.match_id,
            kyoku_index,
            bundle,
            &my_pkg,
            expected_threshold,
            stage_b_in_deck,
            stage_b_out_deck,
            Some(&expected_q),
        )
        .map_err(P2pError::MentalDeck)
    }

    /// Lock the final Stage B encrypted wall on `staged` prior to opening initial slots.
    pub fn set_staged_final_locked_wall(
        &self,
        staged: &mut StagedKyokuDeck,
        final_deck: Vec<P384PointBytes>,
    ) -> Result<(), P2pError> {
        self.check_staged_deck(staged)?;
        let dp = staged
            .deck_peer
            .as_mut()
            .ok_or(P2pError::InvalidTransition("missing staged deck peer"))?;
        dp.set_final_locked_wall(final_deck)
            .map_err(P2pError::MentalDeck)
    }

    /// Produce an authenticated encrypted slot unlock share for `recipient_seat` from `staged`.
    pub fn produce_private_unlock_share_on_staged(
        &self,
        staged: &StagedKyokuDeck,
        slot: u8,
        recipient_seat: u8,
        rng: &mut impl CryptoRng,
    ) -> Result<SlotUnlockShareMsg, P2pError> {
        self.check_staged_deck(staged)?;
        let dp = staged
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing staged deck peer"))?;
        self.build_private_unlock_share(
            dp,
            staged.kyoku_index,
            slot,
            self.seat,
            recipient_seat,
            rng,
        )
    }

    /// Produce a sender-signed plaintext slot unlock share from `staged` (used for initial Dora).
    pub fn produce_public_unlock_share_on_staged(
        &self,
        staged: &StagedKyokuDeck,
        slot: u8,
    ) -> Result<PublicSlotShareMsg, P2pError> {
        self.check_staged_deck(staged)?;
        let dp = staged
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing staged deck peer"))?;
        self.build_public_unlock_share(dp, staged.kyoku_index, slot, self.seat)
    }

    /// Authenticate, decrypt, combine private unlock shares for `slot` on `staged`, and cache
    /// the opened tile privately inside `staged`.
    pub fn receive_private_slot_shares_on_staged(
        &self,
        staged: &mut StagedKyokuDeck,
        slot: u8,
        msgs: &[SlotUnlockShareMsg],
    ) -> Result<(), P2pError> {
        self.check_staged_deck(staged)?;
        let kyoku_index = staged.kyoku_index;
        let dp = staged
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing staged deck peer"))?;
        let (tid, proof) = self.decrypt_private_shares_with_dp(dp, kyoku_index, slot, msgs)?;
        staged.initial_own_slots.insert(slot, (tid, proof));
        Ok(())
    }

    /// Verify sender-signed public unlock shares for `slot` on `staged`.
    pub fn verify_public_slot_shares_on_staged(
        &self,
        staged: &StagedKyokuDeck,
        slot: u8,
        msgs: &[PublicSlotShareMsg],
    ) -> Result<(u8, TileSlotProof), P2pError> {
        self.check_staged_deck(staged)?;
        let dp = staged
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing staged deck peer"))?;
        self.decrypt_public_shares_with_dp(dp, staged.kyoku_index, slot, msgs)
    }

    /// Atomically commit a fully initialized [`StagedKyokuDeck`] into this peer node.
    pub fn commit_staged_kyoku(&mut self, mut staged: StagedKyokuDeck) -> Result<(), P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        if self.integrity_mode != P2pIntegrityMode::CryptographicQuorumVerified {
            return Err(P2pError::InvalidTransition(
                "mental deck requires cryptographic quorum mode",
            ));
        }
        self.check_staged_deck(&staged)?;
        let ki = staged.kyoku_index;
        if ki < self.kyoku_index {
            return Err(P2pError::InvalidTransition("kyoku_index must be monotonic"));
        }
        let expected_humans = self.sorted_online_humans();
        let dp_ref = staged
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition(
                "staged kyoku deck already consumed",
            ))?;
        if expected_humans.len() < 2 || dp_ref.human_seats != expected_humans {
            return Err(P2pError::InvalidTransition(
                "active_humans must equal sorted current online human seats with length >= 2",
            ));
        }
        if dp_ref.locked_wall.is_empty() {
            return Err(P2pError::InvalidTransition(
                "staged kyoku deck is missing finalized locked_wall",
            ));
        }
        for &seat in &dp_ref.human_seats {
            if dp_ref.threshold_for_owner(seat).is_none() {
                return Err(P2pError::InvalidTransition(
                    "staged kyoku deck is missing installed escrow bundle",
                ));
            }
        }
        for (&owner, &digest) in &staged.escrow_commit_digests {
            if let Some(&prev) = self.escrow_commit_digests.get(&(ki, owner))
                && prev != digest
            {
                return Err(P2pError::MentalDeck(
                    MentalDeckError::CommitmentEquivocation { owner_seat: owner },
                ));
            }
        }
        let dp = staged.deck_peer.take().ok_or(P2pError::InvalidTransition(
            "staged kyoku deck already consumed",
        ))?;
        self.clear_ephemeral_secrets();
        self.deck_peer = Some(dp);
        self.own_hand_slots = std::mem::take(&mut staged.initial_own_slots);
        self.kyoku_index = ki;
        self.kyoku_audit_open = false;
        self.integrity_mode = P2pIntegrityMode::CryptographicQuorumVerified;
        self.prune_old_commitment_maps(ki);
        for (seat, commit) in std::mem::take(&mut staged.common_lock_commits) {
            self.common_lock_commits.insert((ki, seat), commit);
        }
        for (owner, digest) in std::mem::take(&mut staged.escrow_commit_digests) {
            self.escrow_commit_digests.insert((ki, owner), digest);
        }
        Ok(())
    }

    // --- Live Kyoku Private & Public Slot Unlocking ---

    /// Produce an authenticated `ML-KEM-1024 + AES-256-GCM + ML-DSA-87` private slot unlock share
    /// addressed strictly to `recipient_seat`. Enforces board slot ownership (or kyoku end/audit)
    /// and refuses to export another human's Shamir escrow share while still [`SeatRole::OnlineHuman`].
    pub fn produce_private_unlock_share(
        &self,
        slot: u8,
        target_human_seat: u8,
        recipient_seat: u8,
        rng: &mut impl CryptoRng,
    ) -> Result<SlotUnlockShareMsg, P2pError> {
        let dp = self
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing active deck peer"))?;
        let board = self.board.as_ref().ok_or(P2pError::InvalidTransition(
            "cannot produce private unlock share before board state is bound",
        ))?;
        let slot_idx = usize::from(slot);
        if slot_idx >= dp.locked_wall.len() || slot_idx >= board.locked_wall.len() {
            return Err(P2pError::InvalidTransition("slot index out of range"));
        }
        let assigned_to_recipient =
            board.slot_owner.get(slot_idx).copied().flatten() == Some(recipient_seat);
        let audit_or_end =
            self.is_done || board.is_done || board.remaining_draws() == 0 || self.kyoku_audit_open;
        if !assigned_to_recipient && !audit_or_end {
            return Err(P2pError::InvalidTransition(
                "slot is not assigned to recipient_seat on current board",
            ));
        }
        self.build_private_unlock_share(
            dp,
            self.kyoku_index,
            slot,
            target_human_seat,
            recipient_seat,
            rng,
        )
    }

    /// Produce a private slot unlock share authorized by a quorum-certified candidate board
    /// transition assigning `slot` to `recipient_seat` prior to committing that QC locally.
    pub(crate) fn produce_private_unlock_share_for_board(
        &self,
        cert: &QuorumCertificate,
        next_board: &PublicKyokuBoard,
        slot: u8,
        target_human_seat: u8,
        recipient_seat: u8,
        rng: &mut impl CryptoRng,
    ) -> Result<SlotUnlockShareMsg, P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        if cert.revision < self.revision {
            return Err(P2pError::StaleRevision {
                got: cert.revision,
                current: self.revision,
            });
        }
        if let Some(last) = self.quorum_log.last()
            && (cert.epoch, cert.revision) <= (last.epoch, last.revision)
        {
            return Err(P2pError::StaleRevision {
                got: cert.revision,
                current: last.revision,
            });
        }
        if next_board.roles != self.roles
            || next_board.integrity_mode != self.integrity_mode
            || next_board.completed_kyokus_len != self.kyoku_index
        {
            return Err(P2pError::InvalidTransition(
                "certified draw board metadata mismatch",
            ));
        }
        let expected_hash = next_board.canonical_hash(self.epoch, cert.revision);
        verify_quorum_certificate(
            &self.match_id,
            &self.identities,
            &self.roles,
            self.epoch,
            cert.revision,
            &expected_hash,
            cert,
        )?;
        let dp = self
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing active deck peer"))?;
        let slot_idx = usize::from(slot);
        if slot_idx >= dp.locked_wall.len() || slot_idx >= next_board.locked_wall.len() {
            return Err(P2pError::InvalidTransition("slot index out of range"));
        }
        if next_board.slot_owner.get(slot_idx).copied().flatten() != Some(recipient_seat) {
            return Err(P2pError::InvalidTransition(
                "slot is not assigned to recipient_seat on certified board",
            ));
        }
        self.build_private_unlock_share(
            dp,
            self.kyoku_index,
            slot,
            target_human_seat,
            recipient_seat,
            rng,
        )
    }

    /// Produce a sender-signed plaintext unlock share for public openings (revealed dora,
    /// deterministic bot turns, verified winning-settlement ura-dora, and post-kyoku audits).
    /// Refuses to export another human's Shamir escrow share while still [`SeatRole::OnlineHuman`].
    pub fn produce_public_unlock_share(
        &self,
        slot: u8,
        target_human_seat: u8,
    ) -> Result<PublicSlotShareMsg, P2pError> {
        let dp = self
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing active deck peer"))?;
        let board = self.board.as_ref().ok_or(P2pError::InvalidTransition(
            "cannot produce public unlock share before board state is bound",
        ))?;
        let slot_idx = usize::from(slot);
        if slot_idx >= dp.locked_wall.len() || slot_idx >= board.locked_wall.len() {
            return Err(P2pError::InvalidTransition("slot index out of range"));
        }
        let is_dora = board
            .dora_slots
            .iter()
            .take(board.dora_indicators.len().max(1))
            .any(|&s| s == slot_idx);
        let is_bot_owned = board
            .slot_owner
            .get(slot_idx)
            .copied()
            .flatten()
            .is_some_and(|owner| {
                matches!(
                    self.roles.get(usize::from(owner)),
                    Some(SeatRole::InitialBot | SeatRole::DisconnectedBotTakeover)
                )
            });
        let is_public_already = board
            .slot_public_tid
            .get(slot_idx)
            .copied()
            .flatten()
            .is_some();
        let audit_or_end =
            self.is_done || board.is_done || board.remaining_draws() == 0 || self.kyoku_audit_open;
        if !is_dora && !is_bot_owned && !is_public_already && !audit_or_end {
            return Err(P2pError::InvalidTransition(
                "slot is not eligible for public unlock on current board",
            ));
        }
        self.build_public_unlock_share(dp, self.kyoku_index, slot, target_human_seat)
    }

    /// Authenticate, decapsulate, verify, and combine incoming [`SlotUnlockShareMsg`]s for `slot`,
    /// recording the opened `(tid, TileSlotProof)` inside this peer's private `own_hand_slots`.
    pub fn receive_private_slot_shares(
        &mut self,
        slot: u8,
        msgs: &[SlotUnlockShareMsg],
    ) -> Result<(u8, TileSlotProof), P2pError> {
        let dp = self
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing active deck peer"))?;
        let (tid, proof) = self.decrypt_private_shares_with_dp(dp, self.kyoku_index, slot, msgs)?;
        self.own_hand_slots.insert(slot, (tid, proof));
        Ok((tid, proof))
    }

    /// Verify sender-signed [`PublicSlotShareMsg`]s and combine them to open a public `slot`.
    pub fn verify_public_slot_shares(
        &self,
        slot: u8,
        msgs: &[PublicSlotShareMsg],
    ) -> Result<(u8, TileSlotProof), P2pError> {
        let dp = self
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing active deck peer"))?;
        self.decrypt_public_shares_with_dp(dp, self.kyoku_index, slot, msgs)
    }

    /// Sign and emit this peer's Stage A `common_lock` scalar during post-kyoku bijection failure
    /// attribution so Stage A tampering can be pinned to the exact misbehaving seat.
    pub fn reveal_common_lock_msg(&self) -> Result<CommonLockRevealMsg, P2pError> {
        let dp = self
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing active deck peer"))?;
        let audit_or_end = self.is_done
            || self.kyoku_audit_open
            || self
                .board
                .as_ref()
                .is_some_and(|b| b.is_done || b.remaining_draws() == 0);
        if !audit_or_end {
            return Err(P2pError::InvalidTransition(
                "cannot reveal Stage A common_lock before kyoku end or audit",
            ));
        }
        let common_lock = dp.reveal_common_lock();
        let payload = common_lock_reveal_signing_payload(
            &self.match_id,
            self.kyoku_index,
            self.seat,
            &common_lock,
        );
        Ok(CommonLockRevealMsg {
            match_id: self.match_id.clone(),
            kyoku_index: self.kyoku_index,
            seat: self.seat,
            common_lock,
            signature: self.ml_dsa_keypair.sign(&payload),
        })
    }

    fn extract_share_for_target(
        &self,
        dp: &MentalDeckPeer,
        slot: u8,
        target_human_seat: u8,
    ) -> Result<(UnlockShareKind, P384ScalarBytes), P2pError> {
        if !dp.human_seats.contains(&target_human_seat) {
            return Err(P2pError::InvalidTransition(
                "target human seat did not lock the active kyoku deck",
            ));
        }
        let slot_idx = slot as usize;
        if target_human_seat == self.seat {
            let scalar = dp
                .try_reveal_own_unlock_scalar(slot_idx)
                .ok_or(P2pError::MentalDeck(MentalDeckError::MalformedCurvePoint {
                    slot: slot_idx,
                }))?;
            Ok((UnlockShareKind::DirectUnlock, scalar))
        } else {
            if self.roles.get(target_human_seat as usize)
                != Some(&SeatRole::DisconnectedBotTakeover)
            {
                return Err(P2pError::InvalidTransition(
                    "refusing to export escrow share for an online human seat",
                ));
            }
            let (x_coord, scalar) = dp
                .export_offline_slot_share(target_human_seat, slot_idx)
                .ok_or(P2pError::MentalDeck(MentalDeckError::InvalidEscrowShare {
                    culprit_seat: target_human_seat,
                    slot: slot_idx,
                }))?;
            Ok((UnlockShareKind::OfflineShamirShare { x_coord }, scalar))
        }
    }

    fn build_private_unlock_share(
        &self,
        dp: &MentalDeckPeer,
        kyoku_index: u32,
        slot: u8,
        target_human_seat: u8,
        recipient_seat: u8,
        rng: &mut impl CryptoRng,
    ) -> Result<SlotUnlockShareMsg, P2pError> {
        if self.roles.get(recipient_seat as usize) != Some(&SeatRole::OnlineHuman) {
            return Err(P2pError::SeatNotActive {
                seat: recipient_seat,
            });
        }
        let recipient_ek = &self
            .identities
            .get(recipient_seat as usize)
            .ok_or(P2pError::SeatNotActive {
                seat: recipient_seat,
            })?
            .ml_kem_encaps_key;
        let (kind, mut scalar) = self.extract_share_for_target(dp, slot, target_human_seat)?;
        let aad = private_unlock_share_aad(
            &self.match_id,
            self.epoch,
            kyoku_index,
            slot,
            target_human_seat,
            self.seat,
            recipient_seat,
            kind,
        );
        let mut pt = encode_unlock_share_plaintext(slot, target_human_seat, kind, &scalar);
        scalar.zeroize();
        let sealed = pq_seal_authenticated(
            self.seat,
            &self.ml_dsa_keypair,
            recipient_ek,
            &aad,
            &pt,
            rng,
        );
        pt.zeroize();
        let sealed = sealed.ok_or(P2pError::MentalDeck(
            MentalDeckError::EnvelopeDecryptionFailed {
                sender_seat: self.seat,
                receiver_seat: recipient_seat,
            },
        ))?;
        Ok(SlotUnlockShareMsg {
            match_id: self.match_id.clone(),
            epoch: self.epoch,
            kyoku_index,
            slot,
            target_human_seat,
            sender_seat: self.seat,
            recipient_seat,
            kind,
            sealed,
        })
    }

    fn build_public_unlock_share(
        &self,
        dp: &MentalDeckPeer,
        kyoku_index: u32,
        slot: u8,
        target_human_seat: u8,
    ) -> Result<PublicSlotShareMsg, P2pError> {
        let (kind, scalar) = self.extract_share_for_target(dp, slot, target_human_seat)?;
        let payload = public_slot_share_signing_payload(
            &self.match_id,
            self.epoch,
            kyoku_index,
            slot,
            target_human_seat,
            self.seat,
            kind,
            &scalar,
        );
        Ok(PublicSlotShareMsg {
            match_id: self.match_id.clone(),
            epoch: self.epoch,
            kyoku_index,
            slot,
            target_human_seat,
            sender_seat: self.seat,
            kind,
            scalar,
            signature: self.ml_dsa_keypair.sign(&payload),
        })
    }

    fn decrypt_private_shares_with_dp(
        &self,
        dp: &MentalDeckPeer,
        kyoku_index: u32,
        slot: u8,
        msgs: &[SlotUnlockShareMsg],
    ) -> Result<(u8, TileSlotProof), P2pError> {
        let slot_idx = slot as usize;
        let mut direct_scalars: Vec<(u8, Scalar384)> = Vec::with_capacity(dp.human_seats.len());
        let mut offline_shares: BTreeMap<u8, Vec<(u8, P384ScalarBytes)>> = BTreeMap::new();
        let mut seen_pair: HashSet<(u8, u8)> = HashSet::with_capacity(msgs.len() + 4);

        for msg in msgs {
            if msg.match_id != self.match_id {
                zeroize_scalar_pairs(&mut direct_scalars);
                zeroize_raw_share_map(&mut offline_shares);
                return Err(P2pError::InvalidTransition(
                    "unlock share match_id mismatch",
                ));
            }
            if msg.epoch != self.epoch {
                zeroize_scalar_pairs(&mut direct_scalars);
                zeroize_raw_share_map(&mut offline_shares);
                return Err(P2pError::StaleEpoch {
                    got: msg.epoch,
                    current: self.epoch,
                });
            }
            if msg.kyoku_index != kyoku_index
                || msg.slot != slot
                || msg.recipient_seat != self.seat
                || !dp.human_seats.contains(&msg.target_human_seat)
                || self.roles.get(msg.sender_seat as usize) != Some(&SeatRole::OnlineHuman)
            {
                zeroize_scalar_pairs(&mut direct_scalars);
                zeroize_raw_share_map(&mut offline_shares);
                return Err(P2pError::InvalidTransition(
                    "invalid private slot unlock share routing header",
                ));
            }
            let Some(sender_id) = self.identities.get(msg.sender_seat as usize) else {
                zeroize_scalar_pairs(&mut direct_scalars);
                zeroize_raw_share_map(&mut offline_shares);
                return Err(P2pError::InvalidTransition("unknown unlock share sender"));
            };
            let aad = private_unlock_share_aad(
                &self.match_id,
                self.epoch,
                kyoku_index,
                slot,
                msg.target_human_seat,
                msg.sender_seat,
                self.seat,
                msg.kind,
            );
            if !pq_verify_authenticated_envelope(
                msg.sender_seat,
                &sender_id.ml_dsa_pubkey,
                self.ml_kem_keypair.encaps_key(),
                &aad,
                &msg.sealed,
            ) {
                zeroize_scalar_pairs(&mut direct_scalars);
                zeroize_raw_share_map(&mut offline_shares);
                return Err(P2pError::InvalidSignature {
                    seat: msg.sender_seat,
                    reason: "invalid ML-DSA-87 signature on private slot unlock share",
                });
            }
            if !seen_pair.insert((msg.target_human_seat, msg.sender_seat)) {
                zeroize_scalar_pairs(&mut direct_scalars);
                zeroize_raw_share_map(&mut offline_shares);
                return Err(P2pError::InvalidTransition(
                    "duplicate private slot unlock share",
                ));
            }
            let Some(mut pt) = pq_open(&self.ml_kem_keypair, &aad, &msg.sealed.envelope) else {
                zeroize_scalar_pairs(&mut direct_scalars);
                zeroize_raw_share_map(&mut offline_shares);
                return Err(P2pError::MentalDeck(
                    MentalDeckError::EnvelopeDecryptionFailed {
                        sender_seat: msg.sender_seat,
                        receiver_seat: self.seat,
                    },
                ));
            };
            let decoded = decode_unlock_share_plaintext(&pt);
            pt.zeroize();
            let Some((dec_slot, dec_target, dec_kind, mut raw_scalar)) = decoded else {
                zeroize_scalar_pairs(&mut direct_scalars);
                zeroize_raw_share_map(&mut offline_shares);
                return Err(P2pError::MentalDeck(
                    MentalDeckError::EnvelopeDecryptionFailed {
                        sender_seat: msg.sender_seat,
                        receiver_seat: self.seat,
                    },
                ));
            };
            if dec_slot != slot || dec_target != msg.target_human_seat || dec_kind != msg.kind {
                raw_scalar.zeroize();
                zeroize_scalar_pairs(&mut direct_scalars);
                zeroize_raw_share_map(&mut offline_shares);
                return Err(P2pError::MentalDeck(
                    MentalDeckError::EnvelopeDecryptionFailed {
                        sender_seat: msg.sender_seat,
                        receiver_seat: self.seat,
                    },
                ));
            }
            match msg.kind {
                UnlockShareKind::DirectUnlock => {
                    if msg.sender_seat != msg.target_human_seat {
                        raw_scalar.zeroize();
                        zeroize_scalar_pairs(&mut direct_scalars);
                        zeroize_raw_share_map(&mut offline_shares);
                        return Err(P2pError::InvalidTransition(
                            "direct unlock share sender must match target seat",
                        ));
                    }
                    let verified =
                        dp.verify_peer_unlock_scalar(msg.target_human_seat, slot_idx, &raw_scalar);
                    raw_scalar.zeroize();
                    let d = match verified {
                        Ok(v) => v,
                        Err(e) => {
                            zeroize_scalar_pairs(&mut direct_scalars);
                            zeroize_raw_share_map(&mut offline_shares);
                            return Err(P2pError::MentalDeck(e));
                        }
                    };
                    direct_scalars.push((msg.target_human_seat, d));
                }
                UnlockShareKind::OfflineShamirShare { x_coord } => {
                    if self.roles.get(msg.target_human_seat as usize)
                        != Some(&SeatRole::DisconnectedBotTakeover)
                        || msg.sender_seat.checked_add(1) != Some(x_coord)
                    {
                        raw_scalar.zeroize();
                        zeroize_scalar_pairs(&mut direct_scalars);
                        zeroize_raw_share_map(&mut offline_shares);
                        return Err(P2pError::InvalidTransition(
                            "invalid offline Shamir share metadata",
                        ));
                    }
                    offline_shares
                        .entry(msg.target_human_seat)
                        .or_default()
                        .push((x_coord, raw_scalar));
                }
            }
        }

        // Contribute this peer's own local direct scalar / offline escrow shares when not already
        // included in `msgs` (avoids needless self-encapsulation while accepting it if supplied).
        for &h_seat in &dp.human_seats {
            if seen_pair.contains(&(h_seat, self.seat)) {
                continue;
            }
            if h_seat == self.seat {
                let Some(mut raw_self) = dp.try_reveal_own_unlock_scalar(slot_idx) else {
                    zeroize_scalar_pairs(&mut direct_scalars);
                    zeroize_raw_share_map(&mut offline_shares);
                    return Err(P2pError::MentalDeck(MentalDeckError::MalformedCurvePoint {
                        slot: slot_idx,
                    }));
                };
                let verified = dp.verify_peer_unlock_scalar(self.seat, slot_idx, &raw_self);
                raw_self.zeroize();
                let d = match verified {
                    Ok(v) => v,
                    Err(e) => {
                        zeroize_scalar_pairs(&mut direct_scalars);
                        zeroize_raw_share_map(&mut offline_shares);
                        return Err(P2pError::MentalDeck(e));
                    }
                };
                direct_scalars.push((self.seat, d));
            } else if self.roles.get(h_seat as usize) == Some(&SeatRole::DisconnectedBotTakeover)
                && let Some(share) = dp.export_offline_slot_share(h_seat, slot_idx)
            {
                offline_shares.entry(h_seat).or_default().push(share);
            }
        }

        self.combine_and_decrypt_slot(dp, slot_idx, direct_scalars, offline_shares)
    }

    fn decrypt_public_shares_with_dp(
        &self,
        dp: &MentalDeckPeer,
        kyoku_index: u32,
        slot: u8,
        msgs: &[PublicSlotShareMsg],
    ) -> Result<(u8, TileSlotProof), P2pError> {
        let slot_idx = slot as usize;
        let mut direct_scalars: Vec<(u8, Scalar384)> = Vec::with_capacity(dp.human_seats.len());
        let mut offline_shares: BTreeMap<u8, Vec<(u8, P384ScalarBytes)>> = BTreeMap::new();
        let mut seen_pair: HashSet<(u8, u8)> = HashSet::with_capacity(msgs.len());

        for msg in msgs {
            if let Err(e) = verify_public_slot_share_msg(
                &self.match_id,
                &self.identities,
                &self.roles,
                self.epoch,
                kyoku_index,
                slot,
                msg,
            ) {
                zeroize_scalar_pairs(&mut direct_scalars);
                zeroize_raw_share_map(&mut offline_shares);
                return Err(e);
            }
            if !dp.human_seats.contains(&msg.target_human_seat)
                || !seen_pair.insert((msg.target_human_seat, msg.sender_seat))
            {
                zeroize_scalar_pairs(&mut direct_scalars);
                zeroize_raw_share_map(&mut offline_shares);
                return Err(P2pError::InvalidTransition(
                    "duplicate or out-of-cohort public slot share",
                ));
            }
            match msg.kind {
                UnlockShareKind::DirectUnlock => {
                    let d = match dp.verify_peer_unlock_scalar(
                        msg.target_human_seat,
                        slot_idx,
                        &msg.scalar,
                    ) {
                        Ok(v) => v,
                        Err(e) => {
                            zeroize_scalar_pairs(&mut direct_scalars);
                            zeroize_raw_share_map(&mut offline_shares);
                            return Err(P2pError::MentalDeck(e));
                        }
                    };
                    direct_scalars.push((msg.target_human_seat, d));
                }
                UnlockShareKind::OfflineShamirShare { x_coord } => {
                    offline_shares
                        .entry(msg.target_human_seat)
                        .or_default()
                        .push((x_coord, msg.scalar));
                }
            }
        }

        self.combine_and_decrypt_slot(dp, slot_idx, direct_scalars, offline_shares)
    }

    fn combine_and_decrypt_slot(
        &self,
        dp: &MentalDeckPeer,
        slot_idx: usize,
        mut per_human_scalars: Vec<(u8, Scalar384)>,
        mut offline_shares: BTreeMap<u8, Vec<(u8, P384ScalarBytes)>>,
    ) -> Result<(u8, TileSlotProof), P2pError> {
        for &h_seat in &dp.human_seats {
            if self.roles.get(h_seat as usize) == Some(&SeatRole::DisconnectedBotTakeover) {
                let shares = offline_shares
                    .get(&h_seat)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let d = match dp.reconstruct_offline_unlock_scalar(h_seat, slot_idx, shares) {
                    Ok(v) => v,
                    Err(e) => {
                        zeroize_scalar_pairs(&mut per_human_scalars);
                        zeroize_raw_share_map(&mut offline_shares);
                        return Err(P2pError::MentalDeck(e));
                    }
                };
                per_human_scalars.push((h_seat, d));
            }
        }
        zeroize_raw_share_map(&mut offline_shares);
        let result = dp
            .decrypt_slot(slot_idx, &per_human_scalars)
            .map_err(P2pError::MentalDeck);
        zeroize_scalar_pairs(&mut per_human_scalars);
        result
    }

    // --- Proactive Zero-Decryption Resharing ---

    /// Generate a sender-signed [`ReshareCommitmentBroadcast`] and per-survivor authenticated
    /// [`SignedPqSealedEnvelope`]s reducing `offline_seat`'s threshold on unopened slots to `new_threshold`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep the previous quorum and surviving membership separate during an epoch change."
    )]
    pub fn produce_proactive_reshare(
        &self,
        crashed_seat: u8,
        cert: &EpochChangeCert,
        new_epoch: u32,
        offline_seat: u8,
        quorum_seats: &[u8],
        survivor_seats: &[u8],
        new_threshold: usize,
        opened_slots: &[bool],
        rng: &mut impl CryptoRng,
    ) -> Result<
        (
            ReshareCommitmentBroadcast,
            Vec<(u8, SignedPqSealedEnvelope)>,
        ),
        P2pError,
    > {
        self.validate_certified_reshare_context(
            crashed_seat,
            cert,
            new_epoch,
            quorum_seats,
            Some(survivor_seats),
            new_threshold,
        )?;
        let dp = self
            .deck_peer
            .as_ref()
            .ok_or(P2pError::InvalidTransition("missing active deck peer"))?;
        let pkgs = dp
            .generate_proactive_reshare(
                offline_seat,
                quorum_seats,
                survivor_seats,
                new_threshold,
                opened_slots,
                rng,
            )
            .map_err(P2pError::MentalDeck)?;
        let first_pkg = pkgs.first().ok_or(P2pError::InvalidTransition(
            "empty survivor list during proactive reshare",
        ))?;
        let sub_commits = first_pkg.sub_commitments();
        let unopened_slots: Vec<u16> = sub_commits.iter().map(|(s, _)| *s).collect();
        let commitment_digest = reshare_commitment_digest(
            &self.match_id,
            new_epoch,
            self.kyoku_index,
            offline_seat,
            self.seat,
            first_pkg.new_threshold,
            quorum_seats,
            &sub_commits,
        );
        let bcast_payload = reshare_broadcast_signing_payload(
            &self.match_id,
            new_epoch,
            self.kyoku_index,
            offline_seat,
            self.seat,
            first_pkg.new_threshold,
            quorum_seats,
            &unopened_slots,
            &commitment_digest,
        );
        let broadcast = ReshareCommitmentBroadcast {
            match_id: self.match_id.clone(),
            epoch: new_epoch,
            kyoku_index: self.kyoku_index,
            offline_seat,
            sender_seat: self.seat,
            new_threshold: first_pkg.new_threshold,
            quorum_seats: quorum_seats.to_vec(),
            unopened_slots,
            commitment_digest,
            signature: self.ml_dsa_keypair.sign(&bcast_payload),
        };
        let mut sealed = Vec::with_capacity(pkgs.len());
        for pkg in &pkgs {
            let recv_id = self.identities.get(pkg.receiver_seat as usize).ok_or(
                P2pError::InvalidTransition("reshare receiver seat out of range"),
            )?;
            let env = pkg
                .seal_authenticated_for_peer(
                    &self.match_id,
                    new_epoch,
                    self.kyoku_index,
                    &self.ml_dsa_keypair,
                    &recv_id.ml_kem_encaps_key,
                    rng,
                )
                .map_err(P2pError::MentalDeck)?;
            sealed.push((pkg.receiver_seat, env));
        }
        Ok((broadcast, sealed))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Check the broadcast against the certified transition and local slot set."
    )]
    fn verify_reshare_broadcast_inner(
        &self,
        crashed_seat: u8,
        cert: &EpochChangeCert,
        broadcast: &ReshareCommitmentBroadcast,
        expected_new_epoch: u32,
        expected_offline_seat: u8,
        expected_quorum_seats: &[u8],
        expected_new_threshold: usize,
        expected_unopened_slots: &[u16],
    ) -> Result<ReshareDigestKey, P2pError> {
        self.validate_certified_reshare_context(
            crashed_seat,
            cert,
            expected_new_epoch,
            expected_quorum_seats,
            None,
            expected_new_threshold,
        )?;
        if !expected_quorum_seats.contains(&broadcast.sender_seat) {
            return Err(P2pError::InvalidTransition(
                "reshare broadcast sender not in expected quorum",
            ));
        }
        verify_reshare_commitment_broadcast(
            &self.match_id,
            &self.identities,
            expected_new_epoch,
            self.kyoku_index,
            expected_offline_seat,
            broadcast.sender_seat,
            expected_new_threshold,
            expected_quorum_seats,
            expected_unopened_slots,
            broadcast,
        )?;
        let key = (
            expected_new_epoch,
            self.kyoku_index,
            expected_offline_seat,
            broadcast.sender_seat,
        );
        if let Some(prev) = self.reshare_commit_digests.get(&key)
            && *prev != broadcast.commitment_digest
        {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: broadcast.sender_seat,
                },
            ));
        }
        Ok(key)
    }

    /// Verify a [`ReshareCommitmentBroadcast`] against a verified [`EpochChangeCert`] and
    /// caller-supplied expected parameters (never trusting `packages[0]`), reject equivocation
    /// against committed and in-flight staged digests without mutating `self.reshare_commit_digests`,
    /// and emit this survivor's signed echo ACK.
    #[expect(
        clippy::too_many_arguments,
        reason = "Stage verified digests separately from committed peer state."
    )]
    pub(crate) fn verify_and_stage_reshare_broadcast(
        &self,
        staged_digests: &mut BTreeMap<ReshareDigestKey, StateHash>,
        crashed_seat: u8,
        cert: &EpochChangeCert,
        broadcast: &ReshareCommitmentBroadcast,
        expected_new_epoch: u32,
        expected_offline_seat: u8,
        expected_quorum_seats: &[u8],
        expected_new_threshold: usize,
        expected_unopened_slots: &[u16],
    ) -> Result<CommitmentBroadcastAck, P2pError> {
        let key = self.verify_reshare_broadcast_inner(
            crashed_seat,
            cert,
            broadcast,
            expected_new_epoch,
            expected_offline_seat,
            expected_quorum_seats,
            expected_new_threshold,
            expected_unopened_slots,
        )?;
        if let Some(prev) = staged_digests.get(&key)
            && *prev != broadcast.commitment_digest
        {
            return Err(P2pError::MentalDeck(
                MentalDeckError::CommitmentEquivocation {
                    owner_seat: broadcast.sender_seat,
                },
            ));
        }
        staged_digests
            .entry(key)
            .or_insert(broadcast.commitment_digest);
        Ok(self.sign_commitment_ack(
            CommitmentPhase::ProactiveReshare,
            expected_new_epoch,
            self.kyoku_index,
            expected_offline_seat,
            broadcast.sender_seat,
            broadcast.commitment_digest,
        ))
    }

    /// Verify a [`ReshareCommitmentBroadcast`] against a verified [`EpochChangeCert`] and
    /// caller-supplied expected parameters (never trusting `packages[0]`), reject equivocation
    /// across conflicting digests, pin the digest locally, and emit this survivor's signed echo ACK.
    #[expect(
        clippy::too_many_arguments,
        reason = "Expose the same expected transition fields as the staging path."
    )]
    pub fn verify_and_record_reshare_broadcast(
        &mut self,
        crashed_seat: u8,
        cert: &EpochChangeCert,
        broadcast: &ReshareCommitmentBroadcast,
        expected_new_epoch: u32,
        expected_offline_seat: u8,
        expected_quorum_seats: &[u8],
        expected_new_threshold: usize,
        expected_unopened_slots: &[u16],
    ) -> Result<CommitmentBroadcastAck, P2pError> {
        let key = self.verify_reshare_broadcast_inner(
            crashed_seat,
            cert,
            broadcast,
            expected_new_epoch,
            expected_offline_seat,
            expected_quorum_seats,
            expected_new_threshold,
            expected_unopened_slots,
        )?;
        self.reshare_commit_digests
            .entry(key)
            .or_insert(broadcast.commitment_digest);
        Ok(self.sign_commitment_ack(
            CommitmentPhase::ProactiveReshare,
            expected_new_epoch,
            self.kyoku_index,
            expected_offline_seat,
            broadcast.sender_seat,
            broadcast.commitment_digest,
        ))
    }

    /// Verify a certified epoch transition, unanimous survivor ACKs, and broadcast commitment
    /// digests, open every sender-signed reshare envelope addressed to `self.seat`, and apply the
    /// reshare onto a staged `MentalDeckPeer` copy without modifying live escrow state or
    /// `reshare_commit_digests` until [`Self::apply_epoch_change_cert`] commits.
    #[expect(
        clippy::too_many_arguments,
        reason = "Staging combines the prior state, certified transition and received share packages."
    )]
    pub fn stage_proactive_reshare(
        &self,
        base: Option<StagedReshare>,
        crashed_seat: u8,
        cert: &EpochChangeCert,
        new_epoch: u32,
        offline_seat: u8,
        quorum_seats: &[u8],
        survivor_seats: &[u8],
        expected_new_threshold: usize,
        expected_unopened_slots: &[u16],
        broadcasts: &[ReshareCommitmentBroadcast],
        acks: &[CommitmentBroadcastAck],
        sealed_for_me: &[SignedPqSealedEnvelope],
    ) -> Result<StagedReshare, P2pError> {
        self.validate_certified_reshare_context(
            crashed_seat,
            cert,
            new_epoch,
            quorum_seats,
            Some(survivor_seats),
            expected_new_threshold,
        )?;
        let (mut dp, mut pending_commit_digests) = match base {
            Some(mut existing) => {
                self.check_staged_reshare(&existing)?;
                if existing.target_epoch != new_epoch {
                    return Err(P2pError::StaleEpoch {
                        got: existing.target_epoch,
                        current: new_epoch,
                    });
                }
                if existing.kyoku_index != self.kyoku_index {
                    return Err(P2pError::InvalidTransition(
                        "staged reshare kyoku_index mismatch",
                    ));
                }
                let dp = existing
                    .deck_peer
                    .take()
                    .ok_or(P2pError::InvalidTransition(
                        "staged reshare already consumed",
                    ))?;
                let pending = std::mem::take(&mut existing.pending_commit_digests);
                (dp, pending)
            }
            None => (
                self.deck_peer
                    .as_ref()
                    .ok_or(P2pError::InvalidTransition("missing active deck peer"))?
                    .clone(),
                BTreeMap::new(),
            ),
        };
        if broadcasts.len() != quorum_seats.len() || sealed_for_me.len() != quorum_seats.len() {
            return Err(P2pError::MentalDeck(
                MentalDeckError::InvalidReshareBundle {
                    culprit_seat: offline_seat,
                    slot: 0,
                },
            ));
        }
        let mut opened_pkgs = Vec::with_capacity(quorum_seats.len());
        for &sender_seat in quorum_seats {
            let bcast = broadcasts
                .iter()
                .find(|b| b.sender_seat == sender_seat)
                .ok_or(P2pError::MentalDeck(
                    MentalDeckError::InvalidReshareBundle {
                        culprit_seat: sender_seat,
                        slot: 0,
                    },
                ))?;
            verify_reshare_commitment_broadcast(
                &self.match_id,
                &self.identities,
                new_epoch,
                self.kyoku_index,
                offline_seat,
                sender_seat,
                expected_new_threshold,
                quorum_seats,
                expected_unopened_slots,
                bcast,
            )?;
            let digest_key = (new_epoch, self.kyoku_index, offline_seat, sender_seat);
            if let Some(pinned) = self.reshare_commit_digests.get(&digest_key)
                && *pinned != bcast.commitment_digest
            {
                return Err(P2pError::MentalDeck(
                    MentalDeckError::CommitmentEquivocation {
                        owner_seat: sender_seat,
                    },
                ));
            }
            if let Some(staged_pinned) = pending_commit_digests.get(&digest_key)
                && *staged_pinned != bcast.commitment_digest
            {
                return Err(P2pError::MentalDeck(
                    MentalDeckError::CommitmentEquivocation {
                        owner_seat: sender_seat,
                    },
                ));
            }
            verify_all_acks(
                CommitmentPhase::ProactiveReshare,
                &self.match_id,
                &self.identities,
                new_epoch,
                self.kyoku_index,
                offline_seat,
                sender_seat,
                &bcast.commitment_digest,
                survivor_seats,
                acks,
            )?;
            let signed_env = sealed_for_me
                .iter()
                .find(|e| e.sender_seat == sender_seat)
                .ok_or(P2pError::MentalDeck(
                    MentalDeckError::InvalidReshareBundle {
                        culprit_seat: sender_seat,
                        slot: 0,
                    },
                ))?;
            let sender_pk = &self
                .identities
                .get(sender_seat as usize)
                .ok_or(P2pError::InvalidTransition("reshare sender out of range"))?
                .ml_dsa_pubkey;
            let pkg = ProactiveResharePackage::open_authenticated_from_envelope(
                &self.match_id,
                new_epoch,
                self.kyoku_index,
                offline_seat,
                sender_seat,
                sender_pk,
                self.seat,
                &self.ml_kem_keypair,
                signed_env,
            )
            .map_err(|e| match e {
                MentalDeckError::EnvelopeAuthenticationFailed { sender_seat, .. } => {
                    P2pError::InvalidSignature {
                        seat: sender_seat,
                        reason: "invalid ML-DSA-87 signature on reshare envelope",
                    }
                }
                other => P2pError::MentalDeck(other),
            })?;
            let actual_digest = reshare_commitment_digest(
                &self.match_id,
                new_epoch,
                self.kyoku_index,
                offline_seat,
                sender_seat,
                pkg.new_threshold,
                quorum_seats,
                &pkg.sub_commitments(),
            );
            if actual_digest != bcast.commitment_digest {
                return Err(P2pError::MentalDeck(
                    MentalDeckError::CommitmentEquivocation {
                        owner_seat: sender_seat,
                    },
                ));
            }
            pending_commit_digests
                .entry(digest_key)
                .or_insert(bcast.commitment_digest);
            opened_pkgs.push(pkg);
        }
        dp.apply_proactive_reshare(
            offline_seat,
            quorum_seats,
            expected_new_threshold,
            expected_unopened_slots,
            &opened_pkgs,
        )
        .map_err(P2pError::MentalDeck)?;
        Ok(StagedReshare {
            owner_seat: self.seat,
            match_id: self.match_id.clone(),
            target_epoch: new_epoch,
            kyoku_index: self.kyoku_index,
            deck_peer: Some(dp),
            pending_commit_digests,
        })
    }

    // --- Option 1 Single-Survivor Unrated Local Wall (confined strictly to lone human node) ---

    /// Sample a fresh local unrated wall permutation using unbiased rejection sampling.
    pub(crate) fn stage_fresh_single_survivor_wall(
        &self,
        kyoku_index: u32,
        rng: &mut impl CryptoRng,
    ) -> Result<StagedLocalWall, P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        if !matches!(self.num_players, 3 | 4) {
            return Err(P2pError::InvalidTransition("peer node is not bound"));
        }
        if kyoku_index < self.kyoku_index {
            return Err(P2pError::InvalidTransition("kyoku_index must be monotonic"));
        }
        let online_count = self
            .roles
            .iter()
            .filter(|&&r| r == SeatRole::OnlineHuman)
            .count();
        if online_count != 1 {
            return Err(P2pError::InvalidTransition(
                "single-survivor wall is only permitted with exactly 1 online human",
            ));
        }
        let num_slots = if self.num_players == 3 { 108 } else { 136 };
        let mut tids = canonical_tile_ids(self.num_players);
        for i in (1..tids.len()).rev() {
            let j = random_index(rng, i + 1);
            tids.swap(i, j);
        }
        if tids.len() != num_slots {
            return Err(P2pError::InvalidTransition(
                "unexpected canonical deck length",
            ));
        }
        Ok(StagedLocalWall {
            owner_seat: self.seat,
            match_id: self.match_id.clone(),
            kyoku_index,
            wall: tids,
            initial_own_slots: BTreeMap::new(),
        })
    }

    pub(crate) fn commit_fresh_single_survivor_wall(
        &mut self,
        mut staged: StagedLocalWall,
    ) -> Result<(), P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        self.check_staged_local_wall(&staged)?;
        if self.sorted_online_humans() != [self.seat] {
            return Err(P2pError::InvalidTransition(
                "single-survivor wall requires self to be the sole online human",
            ));
        }
        if staged.kyoku_index < self.kyoku_index {
            return Err(P2pError::InvalidTransition("kyoku_index must be monotonic"));
        }
        let num_slots = if self.num_players == 3 { 108 } else { 136 };
        if staged.wall.len() != num_slots {
            return Err(P2pError::InvalidTransition(
                "staged local wall length mismatch",
            ));
        }
        self.clear_ephemeral_secrets();
        self.integrity_mode = P2pIntegrityMode::SingleSurvivorUnrated;
        self.kyoku_index = staged.kyoku_index;
        self.kyoku_audit_open = false;
        self.prune_old_commitment_maps(self.kyoku_index);
        self.single_survivor_local_wall = std::mem::take(&mut staged.wall);
        self.own_hand_slots = std::mem::take(&mut staged.initial_own_slots);
        Ok(())
    }

    /// Stage the `2 -> 1` transition wall preserving all publicly opened tiles and this survivor's
    /// exact concealed hand, uniformly shuffling only unknown remaining tiles.
    pub fn stage_single_survivor_transition(
        &self,
        board: &PublicKyokuBoard,
        rng: &mut impl CryptoRng,
    ) -> Result<StagedLocalWall, P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        if !matches!(self.num_players, 3 | 4) {
            return Err(P2pError::InvalidTransition("peer node is not bound"));
        }
        if self.integrity_mode != P2pIntegrityMode::CryptographicQuorumVerified {
            return Err(P2pError::InvalidTransition(
                "single-survivor transition requires cryptographic quorum mode",
            ));
        }
        if self.sorted_online_humans().len() != 2 {
            return Err(P2pError::InvalidTransition(
                "single-survivor transition requires exactly 2 online humans",
            ));
        }
        let num_slots = if self.num_players == 3 { 108 } else { 136 };
        if board.slot_public_tid.len() != num_slots {
            return Err(P2pError::InvalidTransition("board slot count mismatch"));
        }
        let mut known_slot_tid: Vec<Option<u8>> = board.slot_public_tid.clone();
        let mut used_tids = HashSet::with_capacity(num_slots);
        for &tid in known_slot_tid.iter().flatten() {
            if !is_valid_tile_for_players(tid, self.num_players) {
                return Err(P2pError::InvalidTransition(
                    "invalid public tile id during single-survivor transition",
                ));
            }
            if !used_tids.insert(tid) {
                return Err(P2pError::InvalidTransition(
                    "duplicate public tile id during single-survivor transition",
                ));
            }
        }
        for (&slot_u8, &(tid, _)) in &self.own_hand_slots {
            let slot = slot_u8 as usize;
            if slot >= num_slots {
                return Err(P2pError::InvalidTransition("own hand slot out of range"));
            }
            if !is_valid_tile_for_players(tid, self.num_players) {
                return Err(P2pError::InvalidTransition(
                    "invalid own hand tile id during single-survivor transition",
                ));
            }
            match known_slot_tid[slot] {
                Some(pub_tid) if pub_tid == tid => {}
                Some(_) => {
                    return Err(P2pError::InvalidTransition(
                        "own hand slot conflicts with public board tile",
                    ));
                }
                None => {
                    if !used_tids.insert(tid) {
                        return Err(P2pError::InvalidTransition(
                            "duplicate tile id between own hand and public board",
                        ));
                    }
                    known_slot_tid[slot] = Some(tid);
                }
            }
        }
        let mut pool: Vec<u8> = canonical_tile_ids(self.num_players)
            .into_iter()
            .filter(|tid| !used_tids.contains(tid))
            .collect();
        for i in (1..pool.len()).rev() {
            let j = random_index(rng, i + 1);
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
        if pool_iter.next().is_some() {
            return Err(P2pError::InvalidTransition(
                "conserved tile pool excess during single-survivor fallback",
            ));
        }
        Ok(StagedLocalWall {
            owner_seat: self.seat,
            match_id: self.match_id.clone(),
            kyoku_index: self.kyoku_index,
            wall: local_wall,
            initial_own_slots: BTreeMap::new(),
        })
    }

    /// Read a slot from the lone survivor's local wall. Strictly rejected unless operating in
    /// [`P2pIntegrityMode::SingleSurvivorUnrated`].
    pub(crate) fn read_single_survivor_slot(
        &self,
        slot: usize,
    ) -> Result<(u8, TileSlotProof), P2pError> {
        if self.integrity_mode != P2pIntegrityMode::SingleSurvivorUnrated
            || self.single_survivor_local_wall.is_empty()
        {
            return Err(P2pError::InvalidTransition(
                "local wall unavailable in cryptographic quorum mode",
            ));
        }
        let slot_u8 = u8::try_from(slot)
            .map_err(|_| P2pError::InvalidTransition("slot index out of range"))?;
        let &tid = self
            .single_survivor_local_wall
            .get(slot)
            .ok_or(P2pError::InvalidTransition("slot index out of range"))?;
        Ok((
            tid,
            TileSlotProof {
                slot: slot_u8,
                tid,
                combined_unlock_scalar: P384ScalarBytes::ZERO,
            },
        ))
    }

    // --- Action / Vote / Witness Signing & Inbound Verified State Application ---

    fn sign_commitment_ack(
        &self,
        phase: CommitmentPhase,
        epoch: u32,
        kyoku_index: u32,
        owner_seat: u8,
        sender_seat: u8,
        commitment_digest: StateHash,
    ) -> CommitmentBroadcastAck {
        let payload = commitment_ack_signing_payload(
            phase,
            &self.match_id,
            epoch,
            kyoku_index,
            owner_seat,
            sender_seat,
            self.seat,
            &commitment_digest,
        );
        CommitmentBroadcastAck {
            phase,
            match_id: self.match_id.clone(),
            epoch,
            kyoku_index,
            owner_seat,
            sender_seat,
            acker_seat: self.seat,
            commitment_digest,
            signature: self.ml_dsa_keypair.sign(&payload),
        }
    }

    /// Sign a `Discard` action bound to `(match_id, self.epoch, self.revision)`.
    pub fn sign_discard(
        &self,
        proof: TileSlotProof,
        tsumogiri: bool,
        declare_riichi: bool,
    ) -> VerifiedSeatAction {
        let payload = discard_signing_payload(
            &self.match_id,
            self.epoch,
            self.revision,
            self.seat,
            &proof,
            tsumogiri,
            declare_riichi,
        );
        VerifiedSeatAction::Discard {
            seat: self.seat,
            proof,
            tsumogiri,
            declare_riichi,
            signature: self.ml_dsa_keypair.sign(&payload),
        }
    }

    /// Sign a `Tsumo` claim bound to `(match_id, self.epoch, self.revision)`.
    pub fn sign_tsumo(
        &self,
        win_proof: &TileSlotProof,
        concealed_proofs: Vec<TileSlotProof>,
    ) -> VerifiedSeatAction {
        let payload = tsumo_signing_payload(
            &self.match_id,
            self.epoch,
            self.revision,
            self.seat,
            win_proof,
            &concealed_proofs,
        );
        VerifiedSeatAction::Tsumo {
            seat: self.seat,
            concealed_proofs,
            signature: self.ml_dsa_keypair.sign(&payload),
        }
    }

    /// Sign a quorum approval vote endorsing a deterministic bot seat's action at the current
    /// `(epoch, revision)`. Rejects human seats and non-deterministic bot discards.
    pub fn sign_bot_action_vote(
        &self,
        bot_seat: u8,
        action: &VerifiedSeatAction,
    ) -> Result<(u8, MlDsa87Sig), P2pError> {
        match self.roles.get(bot_seat as usize) {
            Some(SeatRole::InitialBot | SeatRole::DisconnectedBotTakeover) => {}
            _ => {
                return Err(P2pError::InvalidTransition(
                    "bot action vote target is not a bot-controlled seat",
                ));
            }
        }
        match action {
            VerifiedSeatAction::Discard {
                tsumogiri: true,
                declare_riichi: false,
                ..
            }
            | VerifiedSeatAction::Tsumo { .. } => {}
            _ => {
                return Err(P2pError::InvalidTransition(
                    "bot action violates deterministic policy (must be non-riichi tsumogiri or tsumo)",
                ));
            }
        }
        let (action_seat, canonical) =
            canonical_bot_action_payload(&self.match_id, self.epoch, self.revision, action)?;
        if action_seat != bot_seat {
            return Err(P2pError::InvalidTransition("bot action seat mismatch"));
        }
        let action_digest = sha384_digest(&canonical);
        let payload = bot_approval_signing_payload(
            &self.match_id,
            self.epoch,
            self.revision,
            bot_seat,
            &action_digest,
        );
        Ok((self.seat, self.ml_dsa_keypair.sign(&payload)))
    }

    /// Sign a [`QuorumVote`] committing to `(match_id, epoch, revision, state_hash)`.
    pub fn sign_quorum_vote(&self, epoch: u32, revision: u32, state_hash: StateHash) -> QuorumVote {
        let payload = vote_signing_payload(&self.match_id, epoch, revision, &state_hash);
        QuorumVote {
            voter_seat: self.seat,
            epoch,
            revision,
            state_hash,
            signature: self.ml_dsa_keypair.sign(&payload),
        }
    }

    /// Sign an epoch-change vote authorizing the removal of a disconnected seat.
    pub fn sign_epoch_change_vote(
        &self,
        new_epoch: u32,
        at_revision: u32,
        offline_mask: u8,
        threshold_after: u8,
    ) -> (u8, MlDsa87Sig) {
        let payload = epoch_signing_payload(
            &self.match_id,
            new_epoch,
            at_revision,
            offline_mask,
            threshold_after,
        );
        (self.seat, self.ml_dsa_keypair.sign(&payload))
    }

    /// Sign a witness endorsement for verifiable slash evidence (never self-signs as culprit).
    pub fn sign_slash_witness(
        &self,
        epoch: u32,
        revision: u32,
        culprit_seat: u8,
        kind: CheatKind,
        detail: &str,
        offending_payload: &[u8],
    ) -> Result<(u8, MlDsa87Sig), P2pError> {
        if culprit_seat == self.seat {
            return Err(P2pError::InvalidTransition(
                "seat cannot witness-sign slash evidence against itself",
            ));
        }
        let payload = slash_signing_payload(
            &self.match_id,
            epoch,
            revision,
            culprit_seat,
            kind,
            detail,
            offending_payload,
        );
        Ok((self.seat, self.ml_dsa_keypair.sign(&payload)))
    }

    /// Independently verify an inbound [`QuorumCertificate`] against `next_board` and strictly
    /// monotonic `(epoch, revision)` ordering before advancing this node's replicated view.
    pub fn apply_quorum_certificate(
        &mut self,
        cert: QuorumCertificate,
        next_board: PublicKyokuBoard,
        is_done: bool,
        kyoku_index: u32,
    ) -> Result<(), P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        if cert.revision < self.revision {
            return Err(P2pError::StaleRevision {
                got: cert.revision,
                current: self.revision,
            });
        }
        if let Some(last) = self.quorum_log.last()
            && (cert.epoch, cert.revision) <= (last.epoch, last.revision)
        {
            return Err(P2pError::StaleRevision {
                got: cert.revision,
                current: last.revision,
            });
        }
        if kyoku_index != next_board.completed_kyokus_len
            || kyoku_index < self.kyoku_index
            || is_done != next_board.is_done
            || next_board.roles != self.roles
            || next_board.integrity_mode != self.integrity_mode
        {
            return Err(P2pError::InvalidTransition(
                "quorum certificate metadata does not match replicated board or node state",
            ));
        }
        let expected_hash = next_board.canonical_hash(self.epoch, cert.revision);
        verify_quorum_certificate(
            &self.match_id,
            &self.identities,
            &self.roles,
            self.epoch,
            cert.revision,
            &expected_hash,
            &cert,
        )?;
        self.revision = cert.revision;
        self.kyoku_index = kyoku_index;
        self.is_done = is_done;
        self.board = Some(next_board);
        self.quorum_log.push(cert);
        Ok(())
    }

    /// Independently verify an inbound [`EpochChangeCert`] and atomically install the new roles,
    /// epoch, and any staged proactive reshare or single-survivor local wall.
    pub fn apply_epoch_change_cert(
        &mut self,
        crashed_seat: u8,
        cert: EpochChangeCert,
        staged_reshare: Option<StagedReshare>,
        staged_local_wall: Option<StagedLocalWall>,
    ) -> Result<(), P2pError> {
        if self.is_done {
            return Err(P2pError::InvalidTransition("match already finished"));
        }
        if crashed_seat == self.seat {
            return Err(P2pError::InvalidTransition(
                "node cannot disconnect itself via apply_epoch_change_cert",
            ));
        }
        verify_epoch_change_cert(
            &self.match_id,
            &self.identities,
            &self.roles,
            self.epoch,
            self.revision,
            crashed_seat,
            &cert,
        )?;
        let mut new_roles = self.roles.clone();
        new_roles[crashed_seat as usize] = SeatRole::DisconnectedBotTakeover;
        let online_after = new_roles
            .iter()
            .filter(|&&r| r == SeatRole::OnlineHuman)
            .count();
        let num_slots = if self.num_players == 3 { 108 } else { 136 };
        if online_after != 1 && staged_local_wall.is_some() {
            return Err(P2pError::InvalidTransition(
                "staged local wall is only permitted when transitioning to 1 online survivor",
            ));
        }
        if let Some(ref local) = staged_local_wall {
            self.check_staged_local_wall(local)?;
            if local.kyoku_index != self.kyoku_index {
                return Err(P2pError::InvalidTransition(
                    "staged local wall kyoku_index mismatch",
                ));
            }
            if local.wall.len() != num_slots {
                return Err(P2pError::InvalidTransition(
                    "staged local wall length mismatch",
                ));
            }
        }
        if let Some(ref sr) = staged_reshare {
            if online_after < 2 || self.integrity_mode == P2pIntegrityMode::SingleSurvivorUnrated {
                return Err(P2pError::InvalidTransition(
                    "staged reshare requires at least 2 online survivors in cryptographic quorum mode",
                ));
            }
            self.check_staged_reshare(sr)?;
            if sr.target_epoch != cert.new_epoch {
                return Err(P2pError::StaleEpoch {
                    got: sr.target_epoch,
                    current: cert.new_epoch,
                });
            }
            if sr.kyoku_index != self.kyoku_index {
                return Err(P2pError::InvalidTransition(
                    "staged reshare kyoku_index mismatch",
                ));
            }
            if sr.deck_peer.is_none() {
                return Err(P2pError::InvalidTransition(
                    "staged reshare already consumed",
                ));
            }
            for (key, digest) in &sr.pending_commit_digests {
                if let Some(prev) = self.reshare_commit_digests.get(key)
                    && prev != digest
                {
                    return Err(P2pError::MentalDeck(
                        MentalDeckError::CommitmentEquivocation { owner_seat: key.3 },
                    ));
                }
            }
        }
        if online_after == 1
            && self.single_survivor_local_wall.is_empty()
            && staged_local_wall.is_none()
        {
            return Err(P2pError::InvalidTransition(
                "missing staged local wall for single-survivor transition",
            ));
        }
        if let Some(mut sr) = staged_reshare {
            if let Some(dp) = sr.deck_peer.take() {
                self.deck_peer = Some(dp);
            }
            let min_kyoku = self.kyoku_index.saturating_sub(COMMIT_HISTORY_WINDOW);
            self.reshare_commit_digests
                .retain(|&(ep, ki, _, _), _| ep >= cert.new_epoch || ki >= min_kyoku);
            self.reshare_commit_digests
                .extend(std::mem::take(&mut sr.pending_commit_digests));
        }
        if let Some(mut local) = staged_local_wall {
            self.deck_peer = None;
            self.single_survivor_local_wall = std::mem::take(&mut local.wall);
            self.integrity_mode = P2pIntegrityMode::SingleSurvivorUnrated;
        }
        self.roles = new_roles;
        self.epoch = cert.new_epoch;
        self.quorum_threshold = required_quorum(online_after);
        if online_after == 1 {
            self.integrity_mode = P2pIntegrityMode::SingleSurvivorUnrated;
        }
        if let Some(ref mut board) = self.board {
            board.roles = self.roles.clone();
            board.integrity_mode = self.integrity_mode;
            if self.integrity_mode == P2pIntegrityMode::SingleSurvivorUnrated {
                board.locked_wall.clear();
                for s in 0..4 {
                    if s != self.seat as usize {
                        board.riichi_audit_slots[s] = None;
                    }
                }
            }
        }
        self.epoch_history.push(cert);
        Ok(())
    }

    /// Verify witness `ML-DSA-87` signatures on `ev` and append it to this node's bounded `slash_log`.
    pub fn record_verified_slash(
        &mut self,
        ev: SlashEvidence,
        min_witnesses: usize,
    ) -> Result<(), P2pError> {
        if self.match_id.is_empty() || ev.match_id != self.match_id {
            return Err(P2pError::InvalidTransition(
                "slash evidence match_id mismatch",
            ));
        }
        verify_slash_evidence(
            &self.match_id,
            &self.identities,
            &self.roles,
            &ev,
            min_witnesses,
        )?;
        if self.slash_log.len() < MAX_SLASH_LOG && !is_duplicate_slash(&self.slash_log, &ev) {
            self.slash_log.push(ev);
        }
        Ok(())
    }

    pub(crate) fn record_single_survivor_slash(&mut self, ev: SlashEvidence) {
        if self.integrity_mode == P2pIntegrityMode::SingleSurvivorUnrated
            && !self.match_id.is_empty()
            && ev.match_id == self.match_id
            && self.slash_log.len() < MAX_SLASH_LOG
            && !is_duplicate_slash(&self.slash_log, &ev)
        {
            self.slash_log.push(ev);
        }
    }

    #[cfg(test)]
    pub(crate) fn overwrite_local_wall_for_test(&mut self, wall: Vec<u8>) {
        self.single_survivor_local_wall = wall;
    }
}
