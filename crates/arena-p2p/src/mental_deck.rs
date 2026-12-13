//! Commutative Mental-Mahjong Deck Protocol (`136` 4P / `108` 3P tiles):
//! - Zero-plaintext-wall memory security (even the lobby host never holds `wall_tids` in RAM)
//! - Interim classical `NIST P-384` (`secp384r1`, cofactor `h = 1`) prime-order group for
//!   commutative per-kyoku tile locking, Stage B Chaum-Pedersen DLEQ proofs, and Feldman VSS
//! - Post-quantum `ML-KEM-1024 + AES-256-GCM` sealed envelopes protecting private Shamir
//!   escrow shares and proactive reshare bundles in transit against Harvest-Now-Decrypt-Later
//! - Per-slot $(t, K)$ Shamir Secret Sharing + Feldman Verifiable Commitments
//! - Single-slot threshold unlocking on host/peer disconnect (all future wall slots stay encrypted)
//! - Zero-decryption proactive `(3, 4) -> (2, 3)` threshold reduction on consecutive disconnects
//! - `TileSlotProof` (`50 B`) cryptographic anti-forgery verification for discards, melds, and wins

use std::collections::HashSet;
use std::fmt;

use rand::rngs::StdRng;
use rand::{CryptoRng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha384};
use zeroize::Zeroize;

use crate::crypto::{
    CombineReshareFailure, MAX_WIRE_DECK_SLOTS, MAX_WIRE_THRESHOLD, MlDsa87Keypair,
    MlDsa87PublicKey, MlKem1024EncapsKey, MlKem1024Keypair, P384_POINT_BYTES, P384_SCALAR_BYTES,
    P384Point, P384PointBytes, P384ScalarBytes, PqSealedEnvelope, Scalar384,
    SignedPqSealedEnvelope, StageBDleqProof, StateHash, combine_reshared_predecompressed,
    decompress_feldman_commits, deserialize_bounded_reshare_entries,
    deserialize_bounded_slot_commits, deserialize_bounded_vec, eval_feldman_points,
    is_valid_tile_for_players, lagrange_coeff_at_zero, lookup_tile_from_point, pq_open, pq_seal,
    pq_seal_authenticated, pq_verify_authenticated_envelope, random_index,
    reshare_generate_subshares_with_lambda, shamir_reconstruct, stage_b_dleq_prove_precompressed,
    stage_b_dleq_verify_predecompressed, try_shamir_split_feldman, try_tile_point,
    try_tile_point_bytes, verify_feldman_share, verify_reshared_subshare_predecompressed,
    verify_revealed_scalar,
};

fn zeroize_scalars(scalars: &mut [Scalar384]) {
    for s in scalars {
        s.zeroize();
    }
}

fn zeroize_per_peer_shares(per_peer_shares: &mut [Vec<P384ScalarBytes>]) {
    for shares in per_peer_shares {
        for s in shares {
            s.zeroize();
        }
    }
}

fn zeroize_reshare_entries(entries: &mut [(u16, P384ScalarBytes, Vec<P384PointBytes>)]) {
    for (_, share, _) in entries {
        share.zeroize();
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MentalDeckError {
    InvalidParameters(&'static str),
    InvalidDeckSize {
        got: usize,
        expected: usize,
    },
    DuplicateCiphertext {
        slot: usize,
    },
    MalformedCurvePoint {
        slot: usize,
    },
    DuplicateEscrowBundle {
        owner_seat: u8,
    },
    CommitmentEquivocation {
        owner_seat: u8,
    },
    InvalidEscrowCommitment {
        culprit_seat: u8,
        slot: usize,
    },
    InvalidEscrowShare {
        culprit_seat: u8,
        slot: usize,
    },
    InvalidShareCoordinate {
        x_coord: u8,
        slot: usize,
    },
    InvalidUnlockScalar {
        culprit_seat: u8,
        slot: usize,
    },
    InsufficientThresholdShares {
        slot: usize,
        have: usize,
        need: usize,
    },
    InvalidReshareBundle {
        culprit_seat: u8,
        slot: usize,
    },
    /// Sum of individually valid non-constant reshare commitments canceled to group identity O.
    /// Does not frame `offline_seat`; peers must retry resharing with fresh randomness.
    ReshareCommitmentCancellation {
        slot: usize,
    },
    EnvelopeAuthenticationFailed {
        sender_seat: u8,
        receiver_seat: u8,
    },
    EnvelopeDecryptionFailed {
        sender_seat: u8,
        receiver_seat: u8,
    },
    InvalidCommonLockReveal {
        culprit_seat: u8,
    },
    UnknownDecryptedTile {
        slot: usize,
    },
    InvalidTileProof {
        slot: u8,
        claimed_tid: u8,
    },
}

/// Canonical physical tile IDs for 4P (`136`) or 3P Sanma (`108`).
pub fn canonical_tile_ids(num_players: u8) -> Vec<u8> {
    if num_players == 3 {
        let mut v = Vec::with_capacity(108);
        v.extend(0..4u8); // 1m
        v.extend(32..136u8); // 9m + 1p..9p + 1s..9s + honors
        v
    } else {
        (0..136u8).collect()
    }
}

/// Initial unshuffled public basis deck `[P_{tid}]` over NIST P-384 (RFC 9380 hash-to-curve).
pub fn initial_basis_deck(num_players: u8) -> Vec<P384PointBytes> {
    canonical_tile_ids(num_players)
        .into_iter()
        .filter_map(try_tile_point_bytes)
        .collect()
}

/// Verify at kyoku end that `culprit_seat`'s revealed Stage A `common_lock` matches its
/// pre-Stage-B commitment `common_lock_commit` and that `stage_a_out_deck` is an exact
/// permutation of `common_lock * stage_a_in_deck`.
pub fn verify_stage_a_transition(
    culprit_seat: u8,
    common_lock_commit: &P384PointBytes,
    revealed_common_lock: &P384ScalarBytes,
    stage_a_in_deck: &[P384PointBytes],
    stage_a_out_deck: &[P384PointBytes],
) -> Result<(), MentalDeckError> {
    let fault = MentalDeckError::InvalidCommonLockReveal { culprit_seat };
    if stage_a_in_deck.len() != stage_a_out_deck.len() {
        return Err(fault);
    }
    let k = Scalar384::from_bytes_canonical(revealed_common_lock).ok_or(fault.clone())?;
    if k.is_zero() || !verify_revealed_scalar(k, common_lock_commit) {
        return Err(fault);
    }
    let in_pts = validate_encrypted_deck(stage_a_in_deck, stage_a_in_deck.len())
        .map_err(|_| fault.clone())?;
    let _out_pts = validate_encrypted_deck(stage_a_out_deck, stage_a_out_deck.len())
        .map_err(|_| fault.clone())?;
    let expected_pts: Vec<P384Point> = in_pts
        .into_par_iter()
        .map(|p| p.mul_scalar_vartime(k))
        .collect();
    let expected_set: HashSet<P384PointBytes> = P384Point::batch_compress(&expected_pts)
        .into_iter()
        .collect();
    if expected_set.len() != stage_a_out_deck.len()
        || !stage_a_out_deck.iter().all(|b| expected_set.contains(b))
    {
        return Err(fault);
    }
    Ok(())
}

/// Public Feldman commitments + Stage B DLEQ proofs broadcast by `owner_seat` in Shuffle Stage B.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EscrowCommitmentBundle {
    pub owner_seat: u8,
    pub threshold: u8,
    /// Public commitment `Q_common = common_lock * G` binding the peer's single Stage A lock across all slots.
    pub common_lock_commit: P384PointBytes,
    /// `[num_slots][threshold]` compressed P-384 points (`commits[slot][0] = d_{owner, slot} * G`).
    #[serde(deserialize_with = "deserialize_bounded_slot_commits")]
    pub slot_commits: Vec<Vec<P384PointBytes>>,
    /// `[num_slots]` Chaum-Pedersen DLEQ proofs binding `in_deck[slot] -> out_deck[slot]` to `slot_commits[slot]` and `common_lock_commit`.
    #[serde(
        deserialize_with = "deserialize_bounded_vec::<StageBDleqProof, MAX_WIRE_DECK_SLOTS, _>"
    )]
    pub slot_dleq_proofs: Vec<StageBDleqProof>,
}

impl EscrowCommitmentBundle {
    /// Compute the canonical SHA-384 broadcast digest pinning `match_id`, `epoch`, `kyoku_index`,
    /// `owner_seat`, `threshold`, `common_lock_commit`, Stage B decks, and every Feldman
    /// commitment `slot_commits[slot][0..threshold]`.
    pub fn commitment_digest(
        &self,
        match_id: &str,
        epoch: u32,
        kyoku_index: u32,
        stage_b_in_deck: &[P384PointBytes],
        stage_b_out_deck: &[P384PointBytes],
    ) -> StateHash {
        let mut h = Sha384::new();
        h.update(b"Bakkai-P2P-EscrowCommitBroadcast-v2:");
        h.update((match_id.len() as u32).to_le_bytes());
        h.update(match_id.as_bytes());
        h.update(epoch.to_le_bytes());
        h.update(kyoku_index.to_le_bytes());
        h.update([self.owner_seat, self.threshold]);
        h.update(self.common_lock_commit.as_bytes());
        h.update((stage_b_in_deck.len() as u32).to_le_bytes());
        for pt in stage_b_in_deck {
            h.update(pt.as_bytes());
        }
        h.update((stage_b_out_deck.len() as u32).to_le_bytes());
        for pt in stage_b_out_deck {
            h.update(pt.as_bytes());
        }
        h.update((self.slot_commits.len() as u32).to_le_bytes());
        for slot_c in &self.slot_commits {
            h.update((slot_c.len() as u32).to_le_bytes());
            for pt in slot_c {
                h.update(pt.as_bytes());
            }
        }
        StateHash(h.finalize().into())
    }
}

/// Private Shamir share package sent from `owner_seat` to `target_seat` in Shuffle Stage B.
/// Debug output is redacted and contained share scalars are zeroized on drop.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EscrowSharePackage {
    pub owner_seat: u8,
    pub target_seat: u8,
    /// `[num_slots]` P-384 scalar bytes $f_{\text{owner}, \text{slot}}(\text{target\_seat} + 1)$.
    #[serde(
        deserialize_with = "deserialize_bounded_vec::<P384ScalarBytes, MAX_WIRE_DECK_SLOTS, _>"
    )]
    pub slot_shares: Vec<P384ScalarBytes>,
}

impl fmt::Debug for EscrowSharePackage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EscrowSharePackage")
            .field("owner_seat", &self.owner_seat)
            .field("target_seat", &self.target_seat)
            .field("slot_count", &self.slot_shares.len())
            .finish_non_exhaustive()
    }
}

impl Drop for EscrowSharePackage {
    fn drop(&mut self) {
        for s in &mut self.slot_shares {
            s.zeroize();
        }
    }
}

fn escrow_envelope_aad(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    owner_seat: u8,
    target_seat: u8,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(44 + match_id.len());
    aad.extend_from_slice(b"Bakkai-P2P-EscrowShare-v4:");
    aad.extend_from_slice(&(match_id.len() as u32).to_le_bytes());
    aad.extend_from_slice(match_id.as_bytes());
    aad.extend_from_slice(&epoch.to_le_bytes());
    aad.extend_from_slice(&kyoku_index.to_le_bytes());
    aad.push(owner_seat);
    aad.push(target_seat);
    aad
}

impl EscrowSharePackage {
    fn encode_compact(&self) -> Option<Vec<u8>> {
        let count = u16::try_from(self.slot_shares.len()).ok()?;
        let cap = self
            .slot_shares
            .len()
            .checked_mul(P384_SCALAR_BYTES)?
            .checked_add(4)?;
        let mut buf = Vec::with_capacity(cap);
        buf.push(self.owner_seat);
        buf.push(self.target_seat);
        buf.extend_from_slice(&count.to_le_bytes());
        for s in &self.slot_shares {
            buf.extend_from_slice(s.as_bytes());
        }
        Some(buf)
    }

    fn decode_compact(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 4 {
            return None;
        }
        let owner_seat = bytes[0];
        let target_seat = bytes[1];
        let count = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
        if count > MAX_WIRE_DECK_SLOTS {
            return None;
        }
        let expected_len = count.checked_mul(P384_SCALAR_BYTES)?.checked_add(4)?;
        if bytes.len() != expected_len {
            return None;
        }
        let mut slot_shares = Vec::with_capacity(count);
        for chunk in bytes[4..].chunks_exact(P384_SCALAR_BYTES) {
            slot_shares.push(P384ScalarBytes::from_slice(chunk)?);
        }
        Some(Self {
            owner_seat,
            target_seat,
            slot_shares,
        })
    }

    /// Seal this private share package to `recipient_ek` using FIPS 203 `ML-KEM-1024 + AES-256-GCM`.
    pub fn seal_for_peer(
        &self,
        match_id: &str,
        epoch: u32,
        kyoku_index: u32,
        recipient_ek: &MlKem1024EncapsKey,
        rng: &mut impl CryptoRng,
    ) -> Result<PqSealedEnvelope, MentalDeckError> {
        let aad = escrow_envelope_aad(
            match_id,
            epoch,
            kyoku_index,
            self.owner_seat,
            self.target_seat,
        );
        let mut pt = self
            .encode_compact()
            .ok_or(MentalDeckError::EnvelopeDecryptionFailed {
                sender_seat: self.owner_seat,
                receiver_seat: self.target_seat,
            })?;
        let env = pq_seal(recipient_ek, &aad, &pt, rng);
        pt.zeroize();
        env.ok_or(MentalDeckError::EnvelopeDecryptionFailed {
            sender_seat: self.owner_seat,
            receiver_seat: self.target_seat,
        })
    }

    /// Seal and `ML-DSA-87`-sign this private share package for `recipient_ek`.
    pub fn seal_authenticated_for_peer(
        &self,
        match_id: &str,
        epoch: u32,
        kyoku_index: u32,
        sender_signing_kp: &MlDsa87Keypair,
        recipient_ek: &MlKem1024EncapsKey,
        rng: &mut impl CryptoRng,
    ) -> Result<SignedPqSealedEnvelope, MentalDeckError> {
        let aad = escrow_envelope_aad(
            match_id,
            epoch,
            kyoku_index,
            self.owner_seat,
            self.target_seat,
        );
        let mut pt = self
            .encode_compact()
            .ok_or(MentalDeckError::EnvelopeDecryptionFailed {
                sender_seat: self.owner_seat,
                receiver_seat: self.target_seat,
            })?;
        let env = pq_seal_authenticated(
            self.owner_seat,
            sender_signing_kp,
            recipient_ek,
            &aad,
            &pt,
            rng,
        );
        pt.zeroize();
        env.ok_or(MentalDeckError::EnvelopeDecryptionFailed {
            sender_seat: self.owner_seat,
            receiver_seat: self.target_seat,
        })
    }

    /// Authenticate the sender `ML-DSA-87` signature first, then decapsulate and decode
    /// an `EscrowSharePackage` from a [`SignedPqSealedEnvelope`].
    #[expect(
        clippy::too_many_arguments,
        reason = "Authenticated envelope opening binds expected match, epoch, kyoku, and endpoint identities."
    )]
    pub fn open_authenticated_from_envelope(
        match_id: &str,
        epoch: u32,
        kyoku_index: u32,
        expected_owner_seat: u8,
        sender_pk: &MlDsa87PublicKey,
        expected_target_seat: u8,
        recipient_kp: &MlKem1024Keypair,
        signed_envelope: &SignedPqSealedEnvelope,
    ) -> Result<Self, MentalDeckError> {
        let aad = escrow_envelope_aad(
            match_id,
            epoch,
            kyoku_index,
            expected_owner_seat,
            expected_target_seat,
        );
        if !pq_verify_authenticated_envelope(
            expected_owner_seat,
            sender_pk,
            recipient_kp.encaps_key(),
            &aad,
            signed_envelope,
        ) {
            return Err(MentalDeckError::EnvelopeAuthenticationFailed {
                sender_seat: expected_owner_seat,
                receiver_seat: expected_target_seat,
            });
        }
        Self::open_from_envelope(
            match_id,
            epoch,
            kyoku_index,
            expected_owner_seat,
            expected_target_seat,
            recipient_kp,
            &signed_envelope.envelope,
        )
    }

    /// Decapsulate, authenticate, and decode an `EscrowSharePackage` from a `PqSealedEnvelope`.
    pub fn open_from_envelope(
        match_id: &str,
        epoch: u32,
        kyoku_index: u32,
        expected_owner_seat: u8,
        expected_target_seat: u8,
        recipient_kp: &MlKem1024Keypair,
        envelope: &PqSealedEnvelope,
    ) -> Result<Self, MentalDeckError> {
        let aad = escrow_envelope_aad(
            match_id,
            epoch,
            kyoku_index,
            expected_owner_seat,
            expected_target_seat,
        );
        let mut pt = pq_open(recipient_kp, &aad, envelope).ok_or(
            MentalDeckError::EnvelopeDecryptionFailed {
                sender_seat: expected_owner_seat,
                receiver_seat: expected_target_seat,
            },
        )?;
        let decoded = Self::decode_compact(&pt);
        pt.zeroize();
        let pkg = decoded.ok_or(MentalDeckError::EnvelopeDecryptionFailed {
            sender_seat: expected_owner_seat,
            receiver_seat: expected_target_seat,
        })?;
        if pkg.owner_seat != expected_owner_seat || pkg.target_seat != expected_target_seat {
            return Err(MentalDeckError::EnvelopeDecryptionFailed {
                sender_seat: expected_owner_seat,
                receiver_seat: expected_target_seat,
            });
        }
        Ok(pkg)
    }
}

/// Proactive zero-decryption reshare message sent from `sender_seat` to `receiver_seat`
/// when reducing threshold for an `offline_seat` (e.g., `(3, 4) -> (2, 3)`).
/// Debug output is redacted and contained sub-share scalars are zeroized on drop.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProactiveResharePackage {
    pub offline_seat: u8,
    pub sender_seat: u8,
    pub receiver_seat: u8,
    pub new_threshold: u8,
    /// `(slot_idx, sub_share_bytes, sub_commits)` for each unopened slot.
    #[serde(deserialize_with = "deserialize_bounded_reshare_entries")]
    pub unopened_entries: Vec<(u16, P384ScalarBytes, Vec<P384PointBytes>)>,
}

impl fmt::Debug for ProactiveResharePackage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProactiveResharePackage")
            .field("offline_seat", &self.offline_seat)
            .field("sender_seat", &self.sender_seat)
            .field("receiver_seat", &self.receiver_seat)
            .field("new_threshold", &self.new_threshold)
            .field("entry_count", &self.unopened_entries.len())
            .finish_non_exhaustive()
    }
}

impl Drop for ProactiveResharePackage {
    fn drop(&mut self) {
        zeroize_reshare_entries(&mut self.unopened_entries);
    }
}

/// Compute the canonical SHA-384 broadcast digest pinning a sender's proactive reshare
/// parameters and full `sub_commits[0..new_threshold]` vectors across all `unopened_slots`.
#[expect(
    clippy::too_many_arguments,
    reason = "Parameters mirror the ordered fields of the commitment transcript."
)]
pub fn reshare_commitment_digest(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    offline_seat: u8,
    sender_seat: u8,
    new_threshold: u8,
    quorum_seats: &[u8],
    entries: &[(u16, Vec<P384PointBytes>)],
) -> StateHash {
    let mut h = Sha384::new();
    h.update(b"Bakkai-P2P-ReshareCommitBroadcast-v1:");
    h.update((match_id.len() as u32).to_le_bytes());
    h.update(match_id.as_bytes());
    h.update(epoch.to_le_bytes());
    h.update(kyoku_index.to_le_bytes());
    h.update([offline_seat, sender_seat, new_threshold]);
    h.update((quorum_seats.len() as u32).to_le_bytes());
    h.update(quorum_seats);
    h.update((entries.len() as u32).to_le_bytes());
    for (slot, commits) in entries {
        h.update(slot.to_le_bytes());
        h.update((commits.len() as u32).to_le_bytes());
        for pt in commits {
            h.update(pt.as_bytes());
        }
    }
    StateHash(h.finalize().into())
}

fn reshare_envelope_aad(
    match_id: &str,
    new_epoch: u32,
    kyoku_index: u32,
    offline_seat: u8,
    sender_seat: u8,
    receiver_seat: u8,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(48 + match_id.len());
    aad.extend_from_slice(b"Bakkai-P2P-Reshare-v4:");
    aad.extend_from_slice(&(match_id.len() as u32).to_le_bytes());
    aad.extend_from_slice(match_id.as_bytes());
    aad.extend_from_slice(&new_epoch.to_le_bytes());
    aad.extend_from_slice(&kyoku_index.to_le_bytes());
    aad.push(offline_seat);
    aad.push(sender_seat);
    aad.push(receiver_seat);
    aad
}

impl ProactiveResharePackage {
    /// Extract `(slot, sub_commits)` without exposing secret sub-shares for broadcast commitment hashing.
    pub fn sub_commitments(&self) -> Vec<(u16, Vec<P384PointBytes>)> {
        self.unopened_entries
            .iter()
            .map(|(slot, _, commits)| (*slot, commits.clone()))
            .collect()
    }

    fn encode_compact(&self) -> Option<Vec<u8>> {
        let count = u16::try_from(self.unopened_entries.len()).ok()?;
        let mut buf = Vec::with_capacity(
            6 + self.unopened_entries.len() * (2 + P384_SCALAR_BYTES + 2 * P384_POINT_BYTES),
        );
        buf.push(self.offline_seat);
        buf.push(self.sender_seat);
        buf.push(self.receiver_seat);
        buf.push(self.new_threshold);
        buf.extend_from_slice(&count.to_le_bytes());
        for (slot, share, commits) in &self.unopened_entries {
            let c_len = u8::try_from(commits.len()).ok()?;
            buf.extend_from_slice(&slot.to_le_bytes());
            buf.extend_from_slice(share.as_bytes());
            buf.push(c_len);
            for c in commits {
                buf.extend_from_slice(c.as_bytes());
            }
        }
        Some(buf)
    }

    fn decode_compact(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 6 {
            return None;
        }
        let offline_seat = bytes[0];
        let sender_seat = bytes[1];
        let receiver_seat = bytes[2];
        let new_threshold = bytes[3];
        let count = u16::from_le_bytes([bytes[4], bytes[5]]) as usize;
        if count > MAX_WIRE_DECK_SLOTS {
            return None;
        }
        let min_entry_bytes = 2 + P384_SCALAR_BYTES + 1;
        let min_total = count.checked_mul(min_entry_bytes)?.checked_add(6)?;
        if bytes.len() < min_total {
            return None;
        }
        let mut pos = 6usize;
        let mut unopened_entries = Vec::with_capacity(count);
        for _ in 0..count {
            let Some(header_end) = pos.checked_add(min_entry_bytes) else {
                zeroize_reshare_entries(&mut unopened_entries);
                return None;
            };
            if header_end > bytes.len() {
                zeroize_reshare_entries(&mut unopened_entries);
                return None;
            }
            let slot = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            pos += 2;
            let Some(mut share) = P384ScalarBytes::from_slice(&bytes[pos..pos + P384_SCALAR_BYTES])
            else {
                zeroize_reshare_entries(&mut unopened_entries);
                return None;
            };
            pos += P384_SCALAR_BYTES;
            let c_len = bytes[pos] as usize;
            pos += 1;
            if c_len > MAX_WIRE_THRESHOLD {
                share.zeroize();
                zeroize_reshare_entries(&mut unopened_entries);
                return None;
            }
            let Some(c_bytes) = c_len.checked_mul(P384_POINT_BYTES) else {
                share.zeroize();
                zeroize_reshare_entries(&mut unopened_entries);
                return None;
            };
            let Some(end_pos) = pos.checked_add(c_bytes) else {
                share.zeroize();
                zeroize_reshare_entries(&mut unopened_entries);
                return None;
            };
            if end_pos > bytes.len() {
                share.zeroize();
                zeroize_reshare_entries(&mut unopened_entries);
                return None;
            }
            let mut commits = Vec::with_capacity(c_len);
            for chunk in bytes[pos..end_pos].chunks_exact(P384_POINT_BYTES) {
                let Some(pt) = P384PointBytes::from_slice(chunk) else {
                    share.zeroize();
                    zeroize_reshare_entries(&mut unopened_entries);
                    return None;
                };
                commits.push(pt);
            }
            pos = end_pos;
            unopened_entries.push((slot, share, commits));
        }
        if pos != bytes.len() {
            zeroize_reshare_entries(&mut unopened_entries);
            return None;
        }
        Some(Self {
            offline_seat,
            sender_seat,
            receiver_seat,
            new_threshold,
            unopened_entries,
        })
    }

    /// Seal this proactive reshare bundle to `recipient_ek`, binding `kyoku_index` in the AEAD AAD.
    pub fn seal_for_peer_in_kyoku(
        &self,
        match_id: &str,
        new_epoch: u32,
        kyoku_index: u32,
        recipient_ek: &MlKem1024EncapsKey,
        rng: &mut impl CryptoRng,
    ) -> Result<PqSealedEnvelope, MentalDeckError> {
        let aad = reshare_envelope_aad(
            match_id,
            new_epoch,
            kyoku_index,
            self.offline_seat,
            self.sender_seat,
            self.receiver_seat,
        );
        let mut pt = self
            .encode_compact()
            .ok_or(MentalDeckError::EnvelopeDecryptionFailed {
                sender_seat: self.sender_seat,
                receiver_seat: self.receiver_seat,
            })?;
        let env = pq_seal(recipient_ek, &aad, &pt, rng);
        pt.zeroize();
        env.ok_or(MentalDeckError::EnvelopeDecryptionFailed {
            sender_seat: self.sender_seat,
            receiver_seat: self.receiver_seat,
        })
    }

    /// Seal this proactive reshare bundle to `recipient_ek` using `kyoku_index = 0`.
    /// Protocol callers should use [`Self::seal_authenticated_for_peer`].
    pub fn seal_for_peer(
        &self,
        match_id: &str,
        new_epoch: u32,
        recipient_ek: &MlKem1024EncapsKey,
        rng: &mut impl CryptoRng,
    ) -> Result<PqSealedEnvelope, MentalDeckError> {
        self.seal_for_peer_in_kyoku(match_id, new_epoch, 0, recipient_ek, rng)
    }

    /// Seal and `ML-DSA-87`-sign this proactive reshare bundle for `recipient_ek`.
    pub fn seal_authenticated_for_peer(
        &self,
        match_id: &str,
        new_epoch: u32,
        kyoku_index: u32,
        sender_signing_kp: &MlDsa87Keypair,
        recipient_ek: &MlKem1024EncapsKey,
        rng: &mut impl CryptoRng,
    ) -> Result<SignedPqSealedEnvelope, MentalDeckError> {
        let aad = reshare_envelope_aad(
            match_id,
            new_epoch,
            kyoku_index,
            self.offline_seat,
            self.sender_seat,
            self.receiver_seat,
        );
        let mut pt = self
            .encode_compact()
            .ok_or(MentalDeckError::EnvelopeDecryptionFailed {
                sender_seat: self.sender_seat,
                receiver_seat: self.receiver_seat,
            })?;
        let env = pq_seal_authenticated(
            self.sender_seat,
            sender_signing_kp,
            recipient_ek,
            &aad,
            &pt,
            rng,
        );
        pt.zeroize();
        env.ok_or(MentalDeckError::EnvelopeDecryptionFailed {
            sender_seat: self.sender_seat,
            receiver_seat: self.receiver_seat,
        })
    }

    /// Decapsulate, authenticate, and decode a `ProactiveResharePackage` bound to `kyoku_index`.
    #[expect(
        clippy::too_many_arguments,
        reason = "The caller supplies the expected hand and seat identities independently of the envelope."
    )]
    pub fn open_from_envelope_in_kyoku(
        match_id: &str,
        new_epoch: u32,
        kyoku_index: u32,
        expected_offline_seat: u8,
        expected_sender_seat: u8,
        expected_receiver_seat: u8,
        recipient_kp: &MlKem1024Keypair,
        envelope: &PqSealedEnvelope,
    ) -> Result<Self, MentalDeckError> {
        let aad = reshare_envelope_aad(
            match_id,
            new_epoch,
            kyoku_index,
            expected_offline_seat,
            expected_sender_seat,
            expected_receiver_seat,
        );
        let mut pt = pq_open(recipient_kp, &aad, envelope).ok_or(
            MentalDeckError::EnvelopeDecryptionFailed {
                sender_seat: expected_sender_seat,
                receiver_seat: expected_receiver_seat,
            },
        )?;
        let decoded = Self::decode_compact(&pt);
        pt.zeroize();
        let pkg = decoded.ok_or(MentalDeckError::EnvelopeDecryptionFailed {
            sender_seat: expected_sender_seat,
            receiver_seat: expected_receiver_seat,
        })?;
        if pkg.offline_seat != expected_offline_seat
            || pkg.sender_seat != expected_sender_seat
            || pkg.receiver_seat != expected_receiver_seat
        {
            return Err(MentalDeckError::EnvelopeDecryptionFailed {
                sender_seat: expected_sender_seat,
                receiver_seat: expected_receiver_seat,
            });
        }
        Ok(pkg)
    }

    /// Decapsulate, authenticate, and decode a `ProactiveResharePackage` bound to `kyoku_index = 0`.
    /// Protocol callers should use [`Self::open_authenticated_from_envelope`].
    pub fn open_from_envelope(
        match_id: &str,
        new_epoch: u32,
        expected_offline_seat: u8,
        expected_sender_seat: u8,
        expected_receiver_seat: u8,
        recipient_kp: &MlKem1024Keypair,
        envelope: &PqSealedEnvelope,
    ) -> Result<Self, MentalDeckError> {
        Self::open_from_envelope_in_kyoku(
            match_id,
            new_epoch,
            0,
            expected_offline_seat,
            expected_sender_seat,
            expected_receiver_seat,
            recipient_kp,
            envelope,
        )
    }

    /// Verify the sender `ML-DSA-87` signature first, then decapsulate and decode a
    /// `ProactiveResharePackage` bound to `(match_id, new_epoch, kyoku_index)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "The signed envelope requires both endpoint keys in addition to the expected hand context."
    )]
    pub fn open_authenticated_from_envelope(
        match_id: &str,
        new_epoch: u32,
        kyoku_index: u32,
        expected_offline_seat: u8,
        expected_sender_seat: u8,
        sender_pk: &MlDsa87PublicKey,
        expected_receiver_seat: u8,
        recipient_kp: &MlKem1024Keypair,
        signed_envelope: &SignedPqSealedEnvelope,
    ) -> Result<Self, MentalDeckError> {
        let aad = reshare_envelope_aad(
            match_id,
            new_epoch,
            kyoku_index,
            expected_offline_seat,
            expected_sender_seat,
            expected_receiver_seat,
        );
        if !pq_verify_authenticated_envelope(
            expected_sender_seat,
            sender_pk,
            recipient_kp.encaps_key(),
            &aad,
            signed_envelope,
        ) {
            return Err(MentalDeckError::EnvelopeAuthenticationFailed {
                sender_seat: expected_sender_seat,
                receiver_seat: expected_receiver_seat,
            });
        }
        Self::open_from_envelope_in_kyoku(
            match_id,
            new_epoch,
            kyoku_index,
            expected_offline_seat,
            expected_sender_seat,
            expected_receiver_seat,
            recipient_kp,
            &signed_envelope.envelope,
        )
    }
}

/// Compact `50-byte` cryptographic proof that `locked_wall[slot]` opens to physical `tid`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileSlotProof {
    pub slot: u8,
    pub tid: u8,
    pub combined_unlock_scalar: P384ScalarBytes,
}

/// Verify in 1 P-384 scalar multiplication that `locked_wall[proof.slot]` opens to `proof.tid`
/// and that `proof.tid` belongs to the canonical tile set for `num_players` (rejecting 2m..8m in 3P Sanma).
pub fn verify_tile_slot_proof_for_players(
    locked_wall: &[P384PointBytes],
    num_players: u8,
    proof: &TileSlotProof,
) -> bool {
    let idx = proof.slot as usize;
    if idx >= locked_wall.len() || !is_valid_tile_for_players(proof.tid, num_players) {
        return false;
    }
    let Some(d_all) = Scalar384::from_bytes_canonical(&proof.combined_unlock_scalar) else {
        return false;
    };
    if d_all.is_zero() {
        return false;
    }
    let Some(cipher_pt) = P384Point::decompress(&locked_wall[idx]) else {
        return false;
    };
    let Some(expected_pt) = try_tile_point(proof.tid) else {
        return false;
    };
    let opened = cipher_pt.mul_scalar_vartime(d_all);
    opened == expected_pt
}

/// Verify in 1 P-384 scalar multiplication that `locked_wall[proof.slot]` opens to `proof.tid`.
/// Infers Sanma (`3P`) when `locked_wall.len() == 108` and rejects absent tiles `4..32`.
pub fn verify_tile_slot_proof(locked_wall: &[P384PointBytes], proof: &TileSlotProof) -> bool {
    let inferred_players = if locked_wall.len() == 108 { 3 } else { 4 };
    verify_tile_slot_proof_for_players(locked_wall, inferred_players, proof)
}

/// Validate a deck vector has `expected_len` distinct valid canonical P-384 points.
pub fn validate_encrypted_deck(
    deck: &[P384PointBytes],
    expected_len: usize,
) -> Result<Vec<P384Point>, MentalDeckError> {
    if deck.len() != expected_len {
        return Err(MentalDeckError::InvalidDeckSize {
            got: deck.len(),
            expected: expected_len,
        });
    }
    let decoded: Vec<Option<P384Point>> = deck.par_iter().map(P384Point::decompress).collect();
    let mut seen = HashSet::with_capacity(expected_len.min(MAX_WIRE_DECK_SLOTS));
    let mut pts = Vec::with_capacity(expected_len);
    for (slot, (bytes, pt_opt)) in deck.iter().zip(decoded).enumerate() {
        let Some(pt) = pt_opt else {
            return Err(MentalDeckError::MalformedCurvePoint { slot });
        };
        if !seen.insert(*bytes) {
            return Err(MentalDeckError::DuplicateCiphertext { slot });
        }
        pts.push(pt);
    }
    Ok(pts)
}

/// Per-human-peer cryptographic deck state for one kyoku.
/// Never stores plaintext wall order — only its own random lock scalars and verified Shamir shares.
/// Debug output is redacted and all secret scalars are zeroized on drop.
#[derive(Clone)]
pub struct MentalDeckPeer {
    pub seat: u8,
    pub num_slots: usize,
    pub human_seats: Vec<u8>,
    common_lock: Scalar384,
    slot_locks: Vec<Scalar384>,
    slot_unlocks: Vec<Scalar384>,
    /// Final locked wall `C[0..num_slots]` agreed at the end of Stage B.
    pub locked_wall: Vec<P384PointBytes>,
    /// `feldman_commits[owner_seat][slot] -> Vec<P384PointBytes>` (length = current threshold for `owner_seat`).
    feldman_commits: Vec<Option<Vec<Vec<P384PointBytes>>>>,
    /// `escrow_shares[owner_seat][slot] -> Scalar384` ($f_{\text{owner}, \text{slot}}(\text{self.seat} + 1)$).
    escrow_shares: Vec<Option<Vec<Scalar384>>>,
}

impl fmt::Debug for MentalDeckPeer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let installed_escrows: Vec<usize> = self
            .feldman_commits
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| slot.as_ref().map(|_| i))
            .collect();
        f.debug_struct("MentalDeckPeer")
            .field("seat", &self.seat)
            .field("num_slots", &self.num_slots)
            .field("human_seats", &self.human_seats)
            .field("locked_wall_len", &self.locked_wall.len())
            .field("installed_escrows", &installed_escrows)
            .finish_non_exhaustive()
    }
}

impl Drop for MentalDeckPeer {
    fn drop(&mut self) {
        self.common_lock.zeroize();
        zeroize_scalars(&mut self.slot_locks);
        zeroize_scalars(&mut self.slot_unlocks);
        for vec_s in self.escrow_shares.iter_mut().flatten() {
            zeroize_scalars(vec_s);
        }
    }
}

impl MentalDeckPeer {
    /// Fallible constructor validating `num_players in {3, 4}`, `seat < num_players`,
    /// and unique in-range `human_seats` containing `seat`.
    pub fn try_new(
        seat: u8,
        num_players: u8,
        human_seats: Vec<u8>,
        rng: &mut impl CryptoRng,
    ) -> Result<Self, MentalDeckError> {
        if num_players != 3 && num_players != 4 {
            return Err(MentalDeckError::InvalidParameters(
                "num_players must be 3 or 4",
            ));
        }
        if seat >= num_players {
            return Err(MentalDeckError::InvalidParameters("seat out of range"));
        }
        if human_seats.is_empty() {
            return Err(MentalDeckError::InvalidParameters(
                "human_seats must not be empty",
            ));
        }
        let mut seen = [false; 4];
        for &hs in &human_seats {
            if hs >= num_players || seen[hs as usize] {
                return Err(MentalDeckError::InvalidParameters(
                    "human_seats must contain unique seats < num_players",
                ));
            }
            seen[hs as usize] = true;
        }
        if !seen[seat as usize] {
            return Err(MentalDeckError::InvalidParameters(
                "human_seats must include self seat",
            ));
        }
        let num_slots = if num_players == 3 { 108 } else { 136 };
        let common_lock = Scalar384::random_nonzero(rng);
        let mut slot_locks = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slot_locks.push(Scalar384::random_nonzero(rng));
        }
        let slot_unlocks = match Scalar384::batch_invert(&slot_locks) {
            Some(inv) => inv,
            None => {
                zeroize_scalars(&mut slot_locks);
                return Err(MentalDeckError::InvalidParameters(
                    "failed to invert non-zero slot locks",
                ));
            }
        };
        Ok(Self {
            seat,
            num_slots,
            human_seats,
            common_lock,
            slot_locks,
            slot_unlocks,
            locked_wall: Vec::new(),
            feldman_commits: vec![None; 4],
            escrow_shares: vec![None; 4],
        })
    }

    /// Like [`Self::try_new`], return invalid seat configurations to the caller.
    pub fn new(
        seat: u8,
        num_players: u8,
        human_seats: Vec<u8>,
        rng: &mut impl CryptoRng,
    ) -> Result<Self, MentalDeckError> {
        Self::try_new(seat, num_players, human_seats, rng)
    }

    /// Return the pre-Stage-B public commitment `Q_common = common_lock * G`.
    #[inline]
    pub fn common_lock_commit(&self) -> P384PointBytes {
        P384Point::mul_basepoint(self.common_lock).compress()
    }

    /// Reveal this peer's ephemeral Stage A `common_lock` scalar during post-kyoku bijection audit.
    #[inline]
    pub fn reveal_common_lock(&self) -> P384ScalarBytes {
        self.common_lock.to_bytes()
    }

    /// Stage A: Permute `incoming_deck` with unbiased CSPRNG Fisher-Yates and multiply every tile by `common_lock`.
    pub fn round1_shuffle_and_common_lock(
        &self,
        incoming_deck: &[P384PointBytes],
        rng: &mut impl CryptoRng,
    ) -> Result<Vec<P384PointBytes>, MentalDeckError> {
        let mut pts = validate_encrypted_deck(incoming_deck, self.num_slots)?;
        for i in (1..pts.len()).rev() {
            let j = random_index(rng, i + 1);
            pts.swap(i, j);
        }
        let common_lock = self.common_lock;
        let locked_pts: Vec<P384Point> = pts
            .into_par_iter()
            .map(|p| p.mul_scalar(common_lock))
            .collect();
        Ok(P384Point::batch_compress(&locked_pts))
    }

    /// Stage B with full Fiat-Shamir context binding (`match_id`, `epoch`, `kyoku_index`, `threshold`,
    /// and all Feldman commitments `slot_commits[slot][0..threshold]`).
    pub fn round2_apply_slot_locks_and_escrow_with_context(
        &mut self,
        match_id: &str,
        epoch: u32,
        kyoku_index: u32,
        shuffled_deck: &[P384PointBytes],
        threshold: usize,
        rng: &mut impl CryptoRng,
    ) -> Result<
        (
            Vec<P384PointBytes>,
            EscrowCommitmentBundle,
            Vec<EscrowSharePackage>,
        ),
        MentalDeckError,
    > {
        let threshold_u8 =
            u8::try_from(threshold).map_err(|_| MentalDeckError::InvalidEscrowCommitment {
                culprit_seat: self.seat,
                slot: 0,
            })?;
        if threshold == 0 || threshold > self.human_seats.len() {
            return Err(MentalDeckError::InvalidEscrowCommitment {
                culprit_seat: self.seat,
                slot: 0,
            });
        }
        let in_pts = validate_encrypted_deck(shuffled_deck, self.num_slots)?;
        let mut inv_common =
            self.common_lock
                .invert()
                .ok_or(MentalDeckError::InvalidEscrowCommitment {
                    culprit_seat: self.seat,
                    slot: 0,
                })?;
        let q_common = P384Point::mul_basepoint(self.common_lock);
        let common_lock_commit = q_common.compress();

        let Some(peer_xs) = self
            .human_seats
            .iter()
            .map(|&s| s.checked_add(1))
            .collect::<Option<Vec<u8>>>()
        else {
            inv_common.zeroize();
            return Err(MentalDeckError::InvalidParameters(
                "seat coordinate overflow",
            ));
        };

        // Pre-draw deterministic per-slot CSPRNG seeds from `rng` so parallel proving is both
        // cryptographically independent per slot and 100% reproducible under deterministic seeds.
        let mut slot_seeds: Vec<[u8; 32]> = Vec::with_capacity(self.num_slots);
        for _ in 0..self.num_slots {
            let mut seed = [0u8; 32];
            rng.fill_bytes(&mut seed);
            slot_seeds.push(seed);
        }

        let inv_common_ref = &inv_common;
        let out_pts: Vec<P384Point> = in_pts
            .par_iter()
            .enumerate()
            .map(|(slot, &in_pt)| {
                let mut ratio = self.slot_locks[slot].mul(*inv_common_ref);
                let out_pt = in_pt.mul_scalar(ratio);
                ratio.zeroize();
                out_pt
            })
            .collect();
        let out_deck = P384Point::batch_compress(&out_pts);

        let seat = self.seat;
        let slot_unlocks = &self.slot_unlocks;
        type StageBSlotResult =
            Result<(Vec<P384PointBytes>, StageBDleqProof, Vec<P384ScalarBytes>), MentalDeckError>;
        let slot_results: Vec<StageBSlotResult> = (0..self.num_slots)
            .into_par_iter()
            .map(|slot| {
                let slot_u16 =
                    u16::try_from(slot).map_err(|_| MentalDeckError::InvalidEscrowCommitment {
                        culprit_seat: seat,
                        slot,
                    })?;
                let mut local_seed = slot_seeds[slot];
                let mut slot_rng = StdRng::from_seed(local_seed);
                local_seed.zeroize();
                let (mut shares, commits) = try_shamir_split_feldman(
                    slot_unlocks[slot],
                    threshold,
                    &peer_xs,
                    &mut slot_rng,
                )
                .ok_or(MentalDeckError::InvalidEscrowCommitment {
                    culprit_seat: seat,
                    slot,
                })?;
                let (f0, higher) =
                    commits
                        .split_first()
                        .ok_or(MentalDeckError::InvalidEscrowCommitment {
                            culprit_seat: seat,
                            slot,
                        })?;
                let dleq = stage_b_dleq_prove_precompressed(
                    match_id,
                    epoch,
                    kyoku_index,
                    threshold_u8,
                    seat,
                    slot_u16,
                    slot_unlocks[slot],
                    *inv_common_ref,
                    q_common,
                    &common_lock_commit,
                    in_pts[slot],
                    &shuffled_deck[slot],
                    out_pts[slot],
                    &out_deck[slot],
                    f0,
                    higher,
                    &mut slot_rng,
                );
                let mut encoded_shares = Vec::with_capacity(shares.len());
                for (_, sh) in &mut shares {
                    encoded_shares.push(sh.to_bytes());
                    sh.zeroize();
                }
                Ok((commits, dleq, encoded_shares))
            })
            .collect();

        for seed in &mut slot_seeds {
            seed.zeroize();
        }
        inv_common.zeroize();

        let mut slot_commits = Vec::with_capacity(self.num_slots);
        let mut slot_dleq_proofs = Vec::with_capacity(self.num_slots);
        let mut per_peer_shares: Vec<Vec<P384ScalarBytes>> =
            vec![Vec::with_capacity(self.num_slots); self.human_seats.len()];

        let mut first_err: Option<MentalDeckError> = None;
        for res in slot_results {
            match res {
                Ok((commits, dleq, mut encoded_shares)) => {
                    if first_err.is_none() {
                        slot_commits.push(commits);
                        slot_dleq_proofs.push(dleq);
                        for (p_idx, sh_bytes) in encoded_shares.iter_mut().enumerate() {
                            per_peer_shares[p_idx].push(*sh_bytes);
                            sh_bytes.zeroize();
                        }
                    } else {
                        for sh_bytes in &mut encoded_shares {
                            sh_bytes.zeroize();
                        }
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            zeroize_per_peer_shares(&mut per_peer_shares);
            return Err(err);
        }

        let commit_bundle = EscrowCommitmentBundle {
            owner_seat: self.seat,
            threshold: threshold_u8,
            common_lock_commit,
            slot_commits,
            slot_dleq_proofs,
        };
        let packages: Vec<EscrowSharePackage> = self
            .human_seats
            .iter()
            .copied()
            .zip(per_peer_shares)
            .map(|(target_seat, slot_shares)| EscrowSharePackage {
                owner_seat: self.seat,
                target_seat,
                slot_shares,
            })
            .collect();

        Ok((out_deck, commit_bundle, packages))
    }

    /// Stage B wrapper using empty match context `("", 0, 0)`.
    /// Multi-party protocol callers should use [`Self::round2_apply_slot_locks_and_escrow_with_context`].
    pub fn round2_apply_slot_locks_and_escrow(
        &mut self,
        shuffled_deck: &[P384PointBytes],
        threshold: usize,
        rng: &mut impl CryptoRng,
    ) -> Result<
        (
            Vec<P384PointBytes>,
            EscrowCommitmentBundle,
            Vec<EscrowSharePackage>,
        ),
        MentalDeckError,
    > {
        self.round2_apply_slot_locks_and_escrow_with_context(
            "",
            0,
            0,
            shuffled_deck,
            threshold,
            rng,
        )
    }

    /// Finalize the agreed encrypted wall `C[0..num_slots]` at the end of Stage B.
    pub fn set_final_locked_wall(
        &mut self,
        final_deck: Vec<P384PointBytes>,
    ) -> Result<(), MentalDeckError> {
        validate_encrypted_deck(&final_deck, self.num_slots)?;
        self.locked_wall = final_deck;
        Ok(())
    }

    /// Verify and store `owner_seat`'s Feldman commitments, full-context Stage B DLEQ transition proofs
    /// (`stage_b_in_deck[slot] -> stage_b_out_deck[slot]`), optional pre-Stage-B `common_lock_commit`,
    /// and our private Shamir share package. Rejects unknown owners, malformed/duplicate deck elements,
    /// and attempts to silently overwrite an already-installed escrow bundle.
    #[expect(
        clippy::too_many_arguments,
        reason = "Verification needs both deck snapshots and the previous commitment alongside the share."
    )]
    pub fn receive_and_verify_escrow_with_context(
        &mut self,
        match_id: &str,
        epoch: u32,
        kyoku_index: u32,
        commits: &EscrowCommitmentBundle,
        my_pkg: &EscrowSharePackage,
        expected_threshold: usize,
        stage_b_in_deck: &[P384PointBytes],
        stage_b_out_deck: &[P384PointBytes],
        expected_common_lock_commit: Option<&P384PointBytes>,
    ) -> Result<(), MentalDeckError> {
        let owner = commits.owner_seat as usize;
        if owner >= 4
            || !self.human_seats.contains(&commits.owner_seat)
            || expected_threshold == 0
            || commits.threshold as usize != expected_threshold
            || commits.owner_seat != my_pkg.owner_seat
            || my_pkg.target_seat != self.seat
            || commits.slot_commits.len() != self.num_slots
            || commits.slot_dleq_proofs.len() != self.num_slots
            || my_pkg.slot_shares.len() != self.num_slots
            || stage_b_in_deck.len() != self.num_slots
            || stage_b_out_deck.len() != self.num_slots
        {
            return Err(MentalDeckError::InvalidEscrowCommitment {
                culprit_seat: commits.owner_seat,
                slot: 0,
            });
        }
        if self.feldman_commits[owner].is_some() || self.escrow_shares[owner].is_some() {
            return Err(MentalDeckError::DuplicateEscrowBundle {
                owner_seat: commits.owner_seat,
            });
        }
        if let Some(expected_q) = expected_common_lock_commit
            && commits.common_lock_commit != *expected_q
        {
            return Err(MentalDeckError::InvalidEscrowCommitment {
                culprit_seat: commits.owner_seat,
                slot: 0,
            });
        }
        let in_pts = validate_encrypted_deck(stage_b_in_deck, self.num_slots)?;
        let out_pts = validate_encrypted_deck(stage_b_out_deck, self.num_slots)?;
        let q_pt = P384Point::decompress(&commits.common_lock_commit).ok_or(
            MentalDeckError::InvalidEscrowCommitment {
                culprit_seat: commits.owner_seat,
                slot: 0,
            },
        )?;

        let my_x = self
            .seat
            .checked_add(1)
            .ok_or(MentalDeckError::InvalidParameters(
                "seat coordinate overflow",
            ))?;
        let owner_seat = commits.owner_seat;
        let threshold_u8 = commits.threshold;
        let q_bytes = &commits.common_lock_commit;

        let slot_results: Vec<Result<Scalar384, MentalDeckError>> = (0..self.num_slots)
            .into_par_iter()
            .map(|slot| {
                let slot_u16 =
                    u16::try_from(slot).map_err(|_| MentalDeckError::InvalidEscrowCommitment {
                        culprit_seat: owner_seat,
                        slot,
                    })?;
                let c_vec = &commits.slot_commits[slot];
                if c_vec.len() != expected_threshold {
                    return Err(MentalDeckError::InvalidEscrowCommitment {
                        culprit_seat: owner_seat,
                        slot,
                    });
                }
                // Decompress every Feldman commitment ONCE (all terms including F_0 = d_slot * G
                // must be valid non-identity P-384 points for Stage B slot unlock secrets).
                let mut c_pts = Vec::with_capacity(expected_threshold);
                for comp in c_vec {
                    let Some(pt) = P384Point::decompress(comp) else {
                        return Err(MentalDeckError::InvalidEscrowCommitment {
                            culprit_seat: owner_seat,
                            slot,
                        });
                    };
                    c_pts.push(pt);
                }
                if !stage_b_dleq_verify_predecompressed(
                    match_id,
                    epoch,
                    kyoku_index,
                    threshold_u8,
                    owner_seat,
                    slot_u16,
                    q_pt,
                    q_bytes,
                    in_pts[slot],
                    &stage_b_in_deck[slot],
                    out_pts[slot],
                    &stage_b_out_deck[slot],
                    c_pts[0],
                    &c_vec[0],
                    &c_vec[1..],
                    &commits.slot_dleq_proofs[slot],
                ) {
                    return Err(MentalDeckError::InvalidEscrowCommitment {
                        culprit_seat: owner_seat,
                        slot,
                    });
                }
                let Some(expected_share_pt) = eval_feldman_points(&c_pts, my_x) else {
                    return Err(MentalDeckError::InvalidEscrowCommitment {
                        culprit_seat: owner_seat,
                        slot,
                    });
                };
                let Some(sh) = Scalar384::from_bytes_canonical(&my_pkg.slot_shares[slot]) else {
                    return Err(MentalDeckError::InvalidEscrowShare {
                        culprit_seat: owner_seat,
                        slot,
                    });
                };
                if P384Point::mul_basepoint(sh) != expected_share_pt {
                    return Err(MentalDeckError::InvalidEscrowShare {
                        culprit_seat: owner_seat,
                        slot,
                    });
                }
                Ok(sh)
            })
            .collect();

        let mut parsed_shares = Vec::with_capacity(self.num_slots);
        let mut first_err: Option<MentalDeckError> = None;
        for res in slot_results {
            match res {
                Ok(mut sh) => {
                    if first_err.is_none() {
                        parsed_shares.push(sh);
                    } else {
                        sh.zeroize();
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            zeroize_scalars(&mut parsed_shares);
            return Err(err);
        }
        self.feldman_commits[owner] = Some(commits.slot_commits.clone());
        self.escrow_shares[owner] = Some(parsed_shares);
        Ok(())
    }

    /// Escrow verification wrapper using empty match context `("", 0, 0)`.
    /// Multi-party protocol callers should use [`Self::receive_and_verify_escrow_with_context`].
    pub fn receive_and_verify_escrow(
        &mut self,
        commits: &EscrowCommitmentBundle,
        my_pkg: &EscrowSharePackage,
        expected_threshold: usize,
        stage_b_in_deck: &[P384PointBytes],
        stage_b_out_deck: &[P384PointBytes],
    ) -> Result<(), MentalDeckError> {
        self.receive_and_verify_escrow_with_context(
            "",
            0,
            0,
            commits,
            my_pkg,
            expected_threshold,
            stage_b_in_deck,
            stage_b_out_deck,
            None,
        )
    }

    /// Return the minimum active Shamir threshold stored across all non-empty slots for `owner_seat`
    /// (avoids reading a stale pre-reshare threshold from an already-discarded slot `0`).
    pub fn threshold_for_owner(&self, owner_seat: u8) -> Option<usize> {
        self.feldman_commits
            .get(owner_seat as usize)
            .and_then(Option::as_ref)
            .and_then(|v| v.iter().filter(|c| !c.is_empty()).map(Vec::len).min())
    }

    /// Return the active Shamir threshold stored for `owner_seat` on a specific `slot`.
    pub fn threshold_for_owner_slot(&self, owner_seat: u8, slot: usize) -> Option<usize> {
        self.feldman_commits
            .get(owner_seat as usize)
            .and_then(Option::as_ref)
            .and_then(|v| v.get(slot))
            .filter(|c| !c.is_empty())
            .map(Vec::len)
    }

    /// Checked reveal of our own direct unlock scalar $d_{\text{self}, \text{slot}}$ for `slot`.
    #[inline]
    pub fn try_reveal_own_unlock_scalar(&self, slot: usize) -> Option<P384ScalarBytes> {
        self.slot_unlocks.get(slot).map(|s| s.to_bytes())
    }

    /// Reveal our own direct unlock scalar $d_{\text{self}, \text{slot}}$ for a single slot `slot`,
    /// returning `P384ScalarBytes::ZERO` (always rejected by verification) if `slot` is out of bounds.
    #[inline]
    pub fn reveal_own_unlock_scalar(&self, slot: usize) -> P384ScalarBytes {
        self.try_reveal_own_unlock_scalar(slot)
            .unwrap_or(P384ScalarBytes::ZERO)
    }

    /// Verify a direct unlock scalar $d_{\text{owner}, \text{slot}}$ against $F_{\text{owner}, \text{slot}, 0}$.
    pub fn verify_peer_unlock_scalar(
        &self,
        owner_seat: u8,
        slot: usize,
        scalar_bytes: &P384ScalarBytes,
    ) -> Result<Scalar384, MentalDeckError> {
        if slot >= self.num_slots {
            return Err(MentalDeckError::InvalidUnlockScalar {
                culprit_seat: owner_seat,
                slot,
            });
        }
        let Some(d) = Scalar384::from_bytes_canonical(scalar_bytes) else {
            return Err(MentalDeckError::InvalidUnlockScalar {
                culprit_seat: owner_seat,
                slot,
            });
        };
        let commits = self
            .feldman_commits
            .get(owner_seat as usize)
            .and_then(Option::as_ref)
            .ok_or(MentalDeckError::InvalidEscrowCommitment {
                culprit_seat: owner_seat,
                slot,
            })?;
        let Some(slot_c) = commits.get(slot).filter(|c| !c.is_empty()) else {
            return Err(MentalDeckError::InvalidEscrowCommitment {
                culprit_seat: owner_seat,
                slot,
            });
        };
        if !verify_revealed_scalar(d, &slot_c[0]) {
            return Err(MentalDeckError::InvalidUnlockScalar {
                culprit_seat: owner_seat,
                slot,
            });
        }
        Ok(d)
    }

    /// Export our Shamir share `(self.seat + 1, share_bytes)` for `offline_seat` on **strictly one** `slot`.
    pub fn export_offline_slot_share(
        &self,
        offline_seat: u8,
        slot: usize,
    ) -> Option<(u8, P384ScalarBytes)> {
        let sh = self
            .escrow_shares
            .get(offline_seat as usize)
            .and_then(Option::as_ref)?
            .get(slot)?;
        Some((self.seat + 1, sh.to_bytes()))
    }

    /// Verify every supplied share against `offline_seat`'s Feldman commitments, tolerate Byzantine
    /// or out-of-cohort shares whenever at least `t` valid cohort shares exist, and return both
    /// the reconstructed unlock scalar and any offending share errors observed.
    pub fn reconstruct_offline_unlock_scalar_audited(
        &self,
        offline_seat: u8,
        slot: usize,
        raw_shares: &[(u8, P384ScalarBytes)],
    ) -> Result<(Scalar384, Vec<MentalDeckError>), MentalDeckError> {
        if slot >= self.num_slots {
            return Err(MentalDeckError::InvalidEscrowCommitment {
                culprit_seat: offline_seat,
                slot,
            });
        }
        let commits = self
            .feldman_commits
            .get(offline_seat as usize)
            .and_then(Option::as_ref)
            .ok_or(MentalDeckError::InvalidEscrowCommitment {
                culprit_seat: offline_seat,
                slot,
            })?;
        let Some(slot_c) = commits.get(slot).filter(|c| !c.is_empty()) else {
            return Err(MentalDeckError::InvalidEscrowCommitment {
                culprit_seat: offline_seat,
                slot,
            });
        };
        let need_t = slot_c.len();
        let mut seen_x = HashSet::with_capacity(self.human_seats.len().min(4));
        let mut verified = Vec::with_capacity(self.human_seats.len().min(4));
        let mut offending = Vec::new();
        let clear_verified = |v: &mut Vec<(u8, Scalar384)>| {
            for (_, s) in v.iter_mut() {
                s.zeroize();
            }
        };
        for &(x_coord, ref sb) in raw_shares {
            if x_coord == 0 || x_coord > 4 || !self.human_seats.contains(&(x_coord - 1)) {
                offending.push(MentalDeckError::InvalidShareCoordinate { x_coord, slot });
                continue;
            }
            let culprit = x_coord - 1;
            if seen_x.contains(&x_coord) {
                continue;
            }
            let Some(mut sh) = Scalar384::from_bytes_canonical(sb) else {
                offending.push(MentalDeckError::InvalidEscrowShare {
                    culprit_seat: culprit,
                    slot,
                });
                continue;
            };
            if !verify_feldman_share(x_coord, sh, slot_c) {
                sh.zeroize();
                offending.push(MentalDeckError::InvalidEscrowShare {
                    culprit_seat: culprit,
                    slot,
                });
                continue;
            }
            seen_x.insert(x_coord);
            verified.push((x_coord, sh));
        }
        if verified.len() < need_t {
            let have = verified.len();
            clear_verified(&mut verified);
            if let Some(first_bad) = offending.into_iter().next() {
                return Err(first_bad);
            }
            return Err(MentalDeckError::InsufficientThresholdShares {
                slot,
                have,
                need: need_t,
            });
        }
        let reconstructed = shamir_reconstruct(&verified[..need_t]);
        clear_verified(&mut verified);
        let d = reconstructed.ok_or(MentalDeckError::InvalidEscrowShare {
            culprit_seat: offline_seat,
            slot,
        })?;
        if !verify_revealed_scalar(d, &slot_c[0]) {
            return Err(MentalDeckError::InvalidUnlockScalar {
                culprit_seat: offline_seat,
                slot,
            });
        }
        Ok((d, offending))
    }

    /// Verify and reconstruct $d_{\text{offline}, \text{slot}}$ from $\ge t$ peers' Shamir shares
    /// for that single `slot`, validating all supplied shares and tolerating Byzantine shares when
    /// at least `t` valid cohort shares are present.
    pub fn reconstruct_offline_unlock_scalar(
        &self,
        offline_seat: u8,
        slot: usize,
        raw_shares: &[(u8, P384ScalarBytes)],
    ) -> Result<Scalar384, MentalDeckError> {
        let (d, _offending) =
            self.reconstruct_offline_unlock_scalar_audited(offline_seat, slot, raw_shares)?;
        Ok(d)
    }

    /// Combine verified unlock scalars $\{d_{i, \text{slot}}\}_{i \in \text{human\_seats}}$ to decrypt `slot`
    /// and produce a compact `TileSlotProof` (`50 B`).
    pub fn decrypt_slot(
        &self,
        slot: usize,
        per_human_scalars: &[(u8, Scalar384)],
    ) -> Result<(u8, TileSlotProof), MentalDeckError> {
        let slot_u8 =
            u8::try_from(slot).map_err(|_| MentalDeckError::MalformedCurvePoint { slot })?;
        if slot >= self.num_slots || slot >= self.locked_wall.len() {
            return Err(MentalDeckError::MalformedCurvePoint { slot });
        }
        let mut d_total = Scalar384::ONE;
        for &h_seat in &self.human_seats {
            let Some(&(_, d_i)) = per_human_scalars.iter().find(|&&(s, _)| s == h_seat) else {
                d_total.zeroize();
                return Err(MentalDeckError::InvalidUnlockScalar {
                    culprit_seat: h_seat,
                    slot,
                });
            };
            let mut raw_d = d_i.to_bytes();
            let verified = self.verify_peer_unlock_scalar(h_seat, slot, &raw_d);
            raw_d.zeroize();
            let verified = match verified {
                Ok(v) => v,
                Err(e) => {
                    d_total.zeroize();
                    return Err(e);
                }
            };
            d_total = d_total.mul(verified);
        }
        let Some(cipher_pt) = P384Point::decompress(&self.locked_wall[slot]) else {
            d_total.zeroize();
            return Err(MentalDeckError::MalformedCurvePoint { slot });
        };
        let plain_pt = cipher_pt.mul_scalar(d_total);
        let Some(tid) = lookup_tile_from_point(&plain_pt)
            .filter(|&t| is_valid_tile_for_players(t, if self.num_slots == 108 { 3 } else { 4 }))
        else {
            d_total.zeroize();
            return Err(MentalDeckError::UnknownDecryptedTile { slot });
        };
        let combined_unlock_scalar = d_total.to_bytes();
        d_total.zeroize();
        Ok((
            tid,
            TileSlotProof {
                slot: slot_u8,
                tid,
                combined_unlock_scalar,
            },
        ))
    }

    /// Generate Desmedt-Jajodia zero-decryption proactive reshare packages to reduce `offline_seat`'s
    /// threshold on all **unopened** slots from `quorum_seats.len()` down to `new_threshold` across `survivor_seats`.
    pub fn generate_proactive_reshare(
        &self,
        offline_seat: u8,
        quorum_seats: &[u8],
        survivor_seats: &[u8],
        new_threshold: usize,
        opened_slots: &[bool],
        rng: &mut impl CryptoRng,
    ) -> Result<Vec<ProactiveResharePackage>, MentalDeckError> {
        let new_threshold_u8 =
            u8::try_from(new_threshold).map_err(|_| MentalDeckError::InvalidReshareBundle {
                culprit_seat: self.seat,
                slot: 0,
            })?;
        if quorum_seats.is_empty()
            || survivor_seats.is_empty()
            || new_threshold == 0
            || new_threshold > survivor_seats.len()
            || !self.human_seats.contains(&offline_seat)
            || !quorum_seats.contains(&self.seat)
        {
            return Err(MentalDeckError::InvalidReshareBundle {
                culprit_seat: self.seat,
                slot: 0,
            });
        }
        let mut seen_q = [false; 4];
        for &qs in quorum_seats {
            if qs >= 4 || !self.human_seats.contains(&qs) || seen_q[qs as usize] {
                return Err(MentalDeckError::InvalidReshareBundle {
                    culprit_seat: qs,
                    slot: 0,
                });
            }
            seen_q[qs as usize] = true;
        }
        let mut seen_s = [false; 4];
        for &ss in survivor_seats {
            if ss >= 4 || !self.human_seats.contains(&ss) || seen_s[ss as usize] {
                return Err(MentalDeckError::InvalidReshareBundle {
                    culprit_seat: ss,
                    slot: 0,
                });
            }
            seen_s[ss as usize] = true;
        }
        let my_shares = self
            .escrow_shares
            .get(offline_seat as usize)
            .and_then(Option::as_ref)
            .ok_or(MentalDeckError::InvalidReshareBundle {
                culprit_seat: self.seat,
                slot: 0,
            })?;
        let my_x = self.seat + 1;
        let quorum_xs: Vec<u8> = quorum_seats.iter().map(|&s| s + 1).collect();
        let target_xs: Vec<u8> = survivor_seats.iter().map(|&s| s + 1).collect();
        let lam = lagrange_coeff_at_zero(my_x, &quorum_xs).ok_or(
            MentalDeckError::InvalidReshareBundle {
                culprit_seat: self.seat,
                slot: 0,
            },
        )?;

        let mut work_items: Vec<(u16, Scalar384, [u8; 32])> = Vec::new();
        for (slot, &share) in my_shares.iter().enumerate().take(self.num_slots) {
            if opened_slots.get(slot).copied().unwrap_or(false) {
                continue;
            }
            let Ok(slot_u16) = u16::try_from(slot) else {
                for (_, s, seed) in &mut work_items {
                    s.zeroize();
                    seed.zeroize();
                }
                return Err(MentalDeckError::InvalidReshareBundle {
                    culprit_seat: self.seat,
                    slot,
                });
            };
            let mut seed = [0u8; 32];
            rng.fill_bytes(&mut seed);
            work_items.push((slot_u16, share, seed));
        }

        let seat = self.seat;
        type ReshareSubResult =
            Result<(u16, Vec<P384ScalarBytes>, Vec<P384PointBytes>), MentalDeckError>;
        let parallel_res: Vec<ReshareSubResult> = work_items
            .par_iter()
            .map(|&(slot_u16, share, seed)| {
                let mut local_seed = seed;
                let mut slot_rng = StdRng::from_seed(local_seed);
                local_seed.zeroize();
                let (mut subs, sub_commits) = reshare_generate_subshares_with_lambda(
                    lam,
                    share,
                    new_threshold,
                    &target_xs,
                    &mut slot_rng,
                )
                .ok_or(MentalDeckError::InvalidReshareBundle {
                    culprit_seat: seat,
                    slot: usize::from(slot_u16),
                })?;
                let mut encoded_subs = Vec::with_capacity(subs.len());
                for (_, sub_s) in &mut subs {
                    encoded_subs.push(sub_s.to_bytes());
                    sub_s.zeroize();
                }
                Ok((slot_u16, encoded_subs, sub_commits))
            })
            .collect();

        for (_, s, seed) in &mut work_items {
            s.zeroize();
            seed.zeroize();
        }

        let mut per_receiver: Vec<Vec<(u16, P384ScalarBytes, Vec<P384PointBytes>)>> =
            vec![Vec::with_capacity(parallel_res.len()); survivor_seats.len()];

        let mut first_err: Option<MentalDeckError> = None;
        for res in parallel_res {
            match res {
                Ok((slot_u16, mut encoded_subs, sub_commits)) => {
                    if first_err.is_none() {
                        for (r_idx, sub_bytes) in encoded_subs.iter_mut().enumerate() {
                            per_receiver[r_idx].push((slot_u16, *sub_bytes, sub_commits.clone()));
                            sub_bytes.zeroize();
                        }
                    } else {
                        for sub_bytes in &mut encoded_subs {
                            sub_bytes.zeroize();
                        }
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            for entries in &mut per_receiver {
                zeroize_reshare_entries(entries);
            }
            return Err(err);
        }

        Ok(survivor_seats
            .iter()
            .copied()
            .zip(per_receiver)
            .map(
                |(receiver_seat, unopened_entries)| ProactiveResharePackage {
                    offline_seat,
                    sender_seat: self.seat,
                    receiver_seat,
                    new_threshold: new_threshold_u8,
                    unopened_entries,
                },
            )
            .collect())
    }

    /// Verify and apply proactive reshare packages from `quorum_seats`, validating every package
    /// against the caller-supplied `expected_new_threshold` and `expected_unopened_slots` (never
    /// trusting `packages_for_me[0]`), checking sender membership even when `expected_unopened_slots`
    /// is empty, returning [`MentalDeckError::ReshareCommitmentCancellation`] without framing
    /// `offline_seat` if summed non-constant commitments cancel to identity, and explicitly zeroizing
    /// replaced escrow shares on commit.
    pub fn apply_proactive_reshare(
        &mut self,
        offline_seat: u8,
        quorum_seats: &[u8],
        expected_new_threshold: usize,
        expected_unopened_slots: &[u16],
        packages_for_me: &[ProactiveResharePackage],
    ) -> Result<(), MentalDeckError> {
        if offline_seat >= 4
            || !self.human_seats.contains(&offline_seat)
            || quorum_seats.is_empty()
            || quorum_seats.len() > 4
            || expected_new_threshold == 0
            || expected_new_threshold > MAX_WIRE_THRESHOLD
            || packages_for_me.len() != quorum_seats.len()
        {
            return Err(MentalDeckError::InvalidReshareBundle {
                culprit_seat: offline_seat,
                slot: 0,
            });
        }
        if expected_unopened_slots.len() > self.num_slots {
            return Err(MentalDeckError::InvalidParameters(
                "expected_unopened_slots exceeds deck slot count",
            ));
        }
        let mut uniq_quorum = HashSet::with_capacity(quorum_seats.len());
        for &qs in quorum_seats {
            if qs >= 4 || !self.human_seats.contains(&qs) || !uniq_quorum.insert(qs) {
                return Err(MentalDeckError::InvalidReshareBundle {
                    culprit_seat: qs,
                    slot: 0,
                });
            }
        }
        let mut seen_expected_slots = HashSet::with_capacity(expected_unopened_slots.len());
        for &slot_u16 in expected_unopened_slots {
            let slot = slot_u16 as usize;
            if slot >= self.num_slots || !seen_expected_slots.insert(slot) {
                return Err(MentalDeckError::InvalidParameters(
                    "expected_unopened_slots must contain unique in-range slot indices",
                ));
            }
        }

        // Unconditionally authenticate package metadata & exact sender quorum coverage even when
        // `expected_unopened_slots` is empty (never skip verification or trust `packages_for_me[0]`).
        let mut seen_senders = HashSet::with_capacity(packages_for_me.len());
        for pkg in packages_for_me {
            if !uniq_quorum.contains(&pkg.sender_seat)
                || !seen_senders.insert(pkg.sender_seat)
                || pkg.offline_seat != offline_seat
                || pkg.receiver_seat != self.seat
                || pkg.new_threshold as usize != expected_new_threshold
                || pkg.unopened_entries.len() != expected_unopened_slots.len()
            {
                return Err(MentalDeckError::InvalidReshareBundle {
                    culprit_seat: pkg.sender_seat,
                    slot: 0,
                });
            }
        }

        let quorum_xs: Vec<u8> = quorum_seats.iter().map(|&s| s + 1).collect();
        // Hoist Lagrange coefficients once outside the 136-slot loop.
        let mut quorum_lambdas = Vec::with_capacity(quorum_xs.len());
        for (q_idx, &qx) in quorum_xs.iter().enumerate() {
            let lam = lagrange_coeff_at_zero(qx, &quorum_xs).ok_or(
                MentalDeckError::InvalidReshareBundle {
                    culprit_seat: quorum_seats[q_idx],
                    slot: 0,
                },
            )?;
            quorum_lambdas.push(lam);
        }
        let mut ordered_pkgs = Vec::with_capacity(quorum_seats.len());
        for &sender_seat in quorum_seats {
            let pkg = packages_for_me
                .iter()
                .find(|p| p.sender_seat == sender_seat)
                .ok_or(MentalDeckError::InvalidReshareBundle {
                    culprit_seat: sender_seat,
                    slot: 0,
                })?;
            ordered_pkgs.push(pkg);
        }
        let my_x = self.seat + 1;

        let orig_commits = self
            .feldman_commits
            .get(offline_seat as usize)
            .and_then(Option::as_ref)
            .cloned()
            .ok_or(MentalDeckError::InvalidReshareBundle {
                culprit_seat: offline_seat,
                slot: 0,
            })?;
        let mut updated_commits = orig_commits.clone();
        let mut updated_shares = self
            .escrow_shares
            .get(offline_seat as usize)
            .and_then(Option::as_ref)
            .cloned()
            .ok_or(MentalDeckError::InvalidReshareBundle {
                culprit_seat: offline_seat,
                slot: 0,
            })?;

        type ReshareSlotUpdate = Result<(usize, Scalar384, Vec<P384PointBytes>), MentalDeckError>;
        let slot_updates: Vec<ReshareSlotUpdate> = expected_unopened_slots
            .par_iter()
            .enumerate()
            .map(|(e_idx, &expected_slot_u16)| {
                let slot = expected_slot_u16 as usize;
                if slot >= orig_commits.len()
                    || orig_commits[slot].is_empty()
                    || quorum_seats.len() < orig_commits[slot].len()
                {
                    return Err(MentalDeckError::InvalidReshareBundle {
                        culprit_seat: offline_seat,
                        slot,
                    });
                }
                let orig_pts = decompress_feldman_commits(&orig_commits[slot]).ok_or(
                    MentalDeckError::InvalidReshareBundle {
                        culprit_seat: offline_seat,
                        slot,
                    },
                )?;
                let mut sub_scalars = Vec::with_capacity(quorum_seats.len());
                let mut sub_commit_pts = Vec::with_capacity(quorum_seats.len());
                for (q_idx, &sender_seat) in quorum_seats.iter().enumerate() {
                    let pkg = ordered_pkgs[q_idx];
                    let (e_slot, ref sb, ref sc) = pkg.unopened_entries[e_idx];
                    if e_slot != expected_slot_u16 || sc.len() != expected_new_threshold {
                        zeroize_scalars(&mut sub_scalars);
                        return Err(MentalDeckError::InvalidReshareBundle {
                            culprit_seat: sender_seat,
                            slot,
                        });
                    }
                    let Some(sub_val) = Scalar384::from_bytes_canonical(sb) else {
                        zeroize_scalars(&mut sub_scalars);
                        return Err(MentalDeckError::InvalidReshareBundle {
                            culprit_seat: sender_seat,
                            slot,
                        });
                    };
                    let Some(sub_pts) = decompress_feldman_commits(sc) else {
                        zeroize_scalars(&mut sub_scalars);
                        return Err(MentalDeckError::InvalidReshareBundle {
                            culprit_seat: sender_seat,
                            slot,
                        });
                    };
                    if !verify_reshared_subshare_predecompressed(
                        quorum_xs[q_idx],
                        quorum_lambdas[q_idx],
                        &orig_pts,
                        &sub_pts,
                        my_x,
                        sub_val,
                    ) {
                        zeroize_scalars(&mut sub_scalars);
                        return Err(MentalDeckError::InvalidReshareBundle {
                            culprit_seat: sender_seat,
                            slot,
                        });
                    }
                    sub_scalars.push(sub_val);
                    sub_commit_pts.push(sub_pts);
                }
                let combined = combine_reshared_predecompressed(
                    &sub_scalars,
                    &sub_commit_pts,
                    orig_pts[0],
                    orig_commits[slot][0],
                );
                zeroize_scalars(&mut sub_scalars);
                let (new_share, new_commit_vec) = match combined {
                    Ok(pair) => pair,
                    Err(CombineReshareFailure::HigherTermCancellation) => {
                        return Err(MentalDeckError::ReshareCommitmentCancellation { slot });
                    }
                    Err(
                        CombineReshareFailure::InvalidInput
                        | CombineReshareFailure::ConstantTermMismatch,
                    ) => {
                        return Err(MentalDeckError::InvalidReshareBundle {
                            culprit_seat: offline_seat,
                            slot,
                        });
                    }
                };
                Ok((slot, new_share, new_commit_vec))
            })
            .collect();

        let mut first_err: Option<MentalDeckError> = None;
        for res in slot_updates {
            match res {
                Ok((slot, mut new_share, new_commit_vec)) => {
                    if first_err.is_none() {
                        updated_shares[slot] = new_share;
                        updated_commits[slot] = new_commit_vec;
                    } else {
                        new_share.zeroize();
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            zeroize_scalars(&mut updated_shares);
            return Err(err);
        }

        if let Some(ref mut old_shares) = self.escrow_shares[offline_seat as usize] {
            zeroize_scalars(old_shares);
        }
        self.escrow_shares[offline_seat as usize] = Some(updated_shares);
        self.feldman_commits[offline_seat as usize] = Some(updated_commits);
        Ok(())
    }
}
