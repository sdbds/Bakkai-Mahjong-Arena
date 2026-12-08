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

use rand::CryptoRng;
use serde::{Deserialize, Serialize};
use zeroize::Zeroize;

use crate::crypto::{
    MlKem1024EncapsKey, MlKem1024Keypair, P384_POINT_BYTES, P384_SCALAR_BYTES, P384Point,
    P384PointBytes, P384ScalarBytes, PqSealedEnvelope, Scalar384, StageBDleqProof,
    combine_reshared_packages, eval_feldman_point, is_valid_tile_for_players,
    lookup_tile_from_point, pq_open, pq_seal, reshare_generate_subshares, shamir_reconstruct,
    shamir_split_feldman, stage_b_dleq_prove, stage_b_dleq_verify, tile_point, tile_point_bytes,
    verify_feldman_share, verify_reshared_subshare, verify_revealed_scalar,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MentalDeckError {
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
    InvalidEscrowCommitment {
        culprit_seat: u8,
        slot: usize,
    },
    InvalidEscrowShare {
        culprit_seat: u8,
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
    EnvelopeDecryptionFailed {
        sender_seat: u8,
        receiver_seat: u8,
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
        .map(tile_point_bytes)
        .collect()
}

/// Public Feldman commitments + Stage B DLEQ proofs broadcast by `owner_seat` in Shuffle Stage B.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EscrowCommitmentBundle {
    pub owner_seat: u8,
    pub threshold: u8,
    /// Public commitment `Q_common = common_lock * G` binding the peer's single Stage A lock across all slots.
    pub common_lock_commit: P384PointBytes,
    /// `[num_slots][threshold]` compressed P-384 points (`commits[slot][0] = d_{owner, slot} * G`).
    pub slot_commits: Vec<Vec<P384PointBytes>>,
    /// `[num_slots]` Chaum-Pedersen DLEQ proofs binding `in_deck[slot] -> out_deck[slot]` to `slot_commits[slot][0]` and `common_lock_commit`.
    pub slot_dleq_proofs: Vec<StageBDleqProof>,
}

/// Private Shamir share package sent from `owner_seat` to `target_seat` in Shuffle Stage B.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EscrowSharePackage {
    pub owner_seat: u8,
    pub target_seat: u8,
    /// `[num_slots]` P-384 scalar bytes $f_{\text{owner}, \text{slot}}(\text{target\_seat} + 1)$.
    pub slot_shares: Vec<P384ScalarBytes>,
}

fn escrow_envelope_aad(
    match_id: &str,
    kyoku_index: u32,
    owner_seat: u8,
    target_seat: u8,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(40 + match_id.len());
    aad.extend_from_slice(b"Bakkai-P2P-EscrowShare-v3:");
    aad.extend_from_slice(&(match_id.len() as u32).to_le_bytes());
    aad.extend_from_slice(match_id.as_bytes());
    aad.extend_from_slice(&kyoku_index.to_le_bytes());
    aad.push(owner_seat);
    aad.push(target_seat);
    aad
}

impl EscrowSharePackage {
    fn encode_compact(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(4 + self.slot_shares.len() * P384_SCALAR_BYTES);
        buf.push(self.owner_seat);
        buf.push(self.target_seat);
        buf.extend_from_slice(&(self.slot_shares.len() as u16).to_le_bytes());
        for s in &self.slot_shares {
            buf.extend_from_slice(s.as_bytes());
        }
        buf
    }

    fn decode_compact(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 4 {
            return None;
        }
        let owner_seat = bytes[0];
        let target_seat = bytes[1];
        let count = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
        if bytes.len() != 4 + count * P384_SCALAR_BYTES {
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
        kyoku_index: u32,
        recipient_ek: &MlKem1024EncapsKey,
        rng: &mut impl CryptoRng,
    ) -> Result<PqSealedEnvelope, MentalDeckError> {
        let aad = escrow_envelope_aad(match_id, kyoku_index, self.owner_seat, self.target_seat);
        let mut pt = self.encode_compact();
        let env = pq_seal(recipient_ek, &aad, &pt, rng);
        pt.zeroize();
        env.ok_or(MentalDeckError::EnvelopeDecryptionFailed {
            sender_seat: self.owner_seat,
            receiver_seat: self.target_seat,
        })
    }

    /// Decapsulate, authenticate, and decode an `EscrowSharePackage` from a `PqSealedEnvelope`.
    pub fn open_from_envelope(
        match_id: &str,
        kyoku_index: u32,
        expected_owner_seat: u8,
        expected_target_seat: u8,
        recipient_kp: &MlKem1024Keypair,
        envelope: &PqSealedEnvelope,
    ) -> Result<Self, MentalDeckError> {
        let aad = escrow_envelope_aad(
            match_id,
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
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProactiveResharePackage {
    pub offline_seat: u8,
    pub sender_seat: u8,
    pub receiver_seat: u8,
    pub new_threshold: u8,
    /// `(slot_idx, sub_share_bytes, sub_commits)` for each unopened slot.
    pub unopened_entries: Vec<(u16, P384ScalarBytes, Vec<P384PointBytes>)>,
}

fn reshare_envelope_aad(
    match_id: &str,
    new_epoch: u32,
    offline_seat: u8,
    sender_seat: u8,
    receiver_seat: u8,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(44 + match_id.len());
    aad.extend_from_slice(b"Bakkai-P2P-Reshare-v3:");
    aad.extend_from_slice(&(match_id.len() as u32).to_le_bytes());
    aad.extend_from_slice(match_id.as_bytes());
    aad.extend_from_slice(&new_epoch.to_le_bytes());
    aad.push(offline_seat);
    aad.push(sender_seat);
    aad.push(receiver_seat);
    aad
}

impl ProactiveResharePackage {
    fn encode_compact(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(
            6 + self.unopened_entries.len() * (2 + P384_SCALAR_BYTES + 2 * P384_POINT_BYTES),
        );
        buf.push(self.offline_seat);
        buf.push(self.sender_seat);
        buf.push(self.receiver_seat);
        buf.push(self.new_threshold);
        buf.extend_from_slice(&(self.unopened_entries.len() as u16).to_le_bytes());
        for (slot, share, commits) in &self.unopened_entries {
            buf.extend_from_slice(&slot.to_le_bytes());
            buf.extend_from_slice(share.as_bytes());
            buf.push(commits.len() as u8);
            for c in commits {
                buf.extend_from_slice(c.as_bytes());
            }
        }
        buf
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
        let mut pos = 6usize;
        let mut unopened_entries = Vec::with_capacity(count);
        for _ in 0..count {
            if pos + 2 + P384_SCALAR_BYTES + 1 > bytes.len() {
                return None;
            }
            let slot = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            pos += 2;
            let share = P384ScalarBytes::from_slice(&bytes[pos..pos + P384_SCALAR_BYTES])?;
            pos += P384_SCALAR_BYTES;
            let c_len = bytes[pos] as usize;
            pos += 1;
            let c_bytes = c_len.checked_mul(P384_POINT_BYTES)?;
            if pos + c_bytes > bytes.len() {
                return None;
            }
            let mut commits = Vec::with_capacity(c_len);
            for chunk in bytes[pos..pos + c_bytes].chunks_exact(P384_POINT_BYTES) {
                commits.push(P384PointBytes::from_slice(chunk)?);
            }
            pos += c_bytes;
            unopened_entries.push((slot, share, commits));
        }
        if pos != bytes.len() {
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

    /// Seal this proactive reshare bundle to `recipient_ek` using FIPS 203 `ML-KEM-1024 + AES-256-GCM`.
    pub fn seal_for_peer(
        &self,
        match_id: &str,
        new_epoch: u32,
        recipient_ek: &MlKem1024EncapsKey,
        rng: &mut impl CryptoRng,
    ) -> Result<PqSealedEnvelope, MentalDeckError> {
        let aad = reshare_envelope_aad(
            match_id,
            new_epoch,
            self.offline_seat,
            self.sender_seat,
            self.receiver_seat,
        );
        let mut pt = self.encode_compact();
        let env = pq_seal(recipient_ek, &aad, &pt, rng);
        pt.zeroize();
        env.ok_or(MentalDeckError::EnvelopeDecryptionFailed {
            sender_seat: self.sender_seat,
            receiver_seat: self.receiver_seat,
        })
    }

    /// Decapsulate, authenticate, and decode a `ProactiveResharePackage` from a `PqSealedEnvelope`.
    pub fn open_from_envelope(
        match_id: &str,
        new_epoch: u32,
        expected_offline_seat: u8,
        expected_sender_seat: u8,
        expected_receiver_seat: u8,
        recipient_kp: &MlKem1024Keypair,
        envelope: &PqSealedEnvelope,
    ) -> Result<Self, MentalDeckError> {
        let aad = reshare_envelope_aad(
            match_id,
            new_epoch,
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
    let opened = cipher_pt.mul_scalar_vartime(d_all);
    opened == tile_point(proof.tid)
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
    let mut seen = HashSet::with_capacity(expected_len);
    let mut pts = Vec::with_capacity(expected_len);
    for (slot, bytes) in deck.iter().enumerate() {
        let Some(pt) = P384Point::decompress(bytes) else {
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
#[derive(Clone, Debug)]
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

impl Drop for MentalDeckPeer {
    fn drop(&mut self) {
        self.common_lock.zeroize();
        for s in &mut self.slot_locks {
            s.zeroize();
        }
        for s in &mut self.slot_unlocks {
            s.zeroize();
        }
        for vec_s in self.escrow_shares.iter_mut().flatten() {
            for s in vec_s {
                s.zeroize();
            }
        }
    }
}

impl MentalDeckPeer {
    pub fn new(seat: u8, num_players: u8, human_seats: Vec<u8>, rng: &mut impl CryptoRng) -> Self {
        let num_slots = if num_players == 3 { 108 } else { 136 };
        let common_lock = Scalar384::random_nonzero(rng);
        let mut slot_locks = Vec::with_capacity(num_slots);
        let mut slot_unlocks = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            let (k, d) = loop {
                let k = Scalar384::random_nonzero(rng);
                if let Some(d) = k.invert() {
                    break (k, d);
                }
            };
            slot_locks.push(k);
            slot_unlocks.push(d);
        }
        Self {
            seat,
            num_slots,
            human_seats,
            common_lock,
            slot_locks,
            slot_unlocks,
            locked_wall: Vec::new(),
            feldman_commits: vec![None; 4],
            escrow_shares: vec![None; 4],
        }
    }

    /// Stage A: Permute `incoming_deck` with CSPRNG Fisher-Yates and multiply every tile by `common_lock`.
    pub fn round1_shuffle_and_common_lock(
        &self,
        incoming_deck: &[P384PointBytes],
        rng: &mut impl CryptoRng,
    ) -> Result<Vec<P384PointBytes>, MentalDeckError> {
        let mut pts = validate_encrypted_deck(incoming_deck, self.num_slots)?;
        for i in (1..pts.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            pts.swap(i, j);
        }
        Ok(pts
            .into_iter()
            .map(|p| p.mul_scalar(self.common_lock).compress())
            .collect())
    }

    /// Stage B: Replace `common_lock` with independent per-slot locks `k_{seat, pos}`, and generate
    /// public Feldman commitments + Stage B Chaum-Pedersen DLEQ proofs + private `(threshold, K)` Shamir packages
    /// for all `human_seats`.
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
        if threshold == 0 || threshold > self.human_seats.len() {
            return Err(MentalDeckError::InvalidEscrowCommitment {
                culprit_seat: self.seat,
                slot: 0,
            });
        }
        let pts = validate_encrypted_deck(shuffled_deck, self.num_slots)?;
        let mut inv_common =
            self.common_lock
                .invert()
                .ok_or(MentalDeckError::InvalidEscrowCommitment {
                    culprit_seat: self.seat,
                    slot: 0,
                })?;
        let q_common = P384Point::mul_basepoint(self.common_lock);
        let common_lock_commit = q_common.compress();

        let peer_xs: Vec<u8> = self.human_seats.iter().map(|&s| s + 1).collect();
        let mut out_deck = Vec::with_capacity(self.num_slots);
        let mut slot_commits = Vec::with_capacity(self.num_slots);
        let mut slot_dleq_proofs = Vec::with_capacity(self.num_slots);
        let mut per_peer_shares: Vec<Vec<P384ScalarBytes>> =
            vec![Vec::with_capacity(self.num_slots); self.human_seats.len()];

        for (slot, in_pt) in pts.into_iter().enumerate() {
            let mut ratio = self.slot_locks[slot].mul(inv_common);
            let out_pt = in_pt.mul_scalar(ratio);
            ratio.zeroize();
            out_deck.push(out_pt.compress());

            let (shares, commits) =
                shamir_split_feldman(self.slot_unlocks[slot], threshold, &peer_xs, rng);
            let dleq = stage_b_dleq_prove(
                self.seat,
                slot as u16,
                self.slot_unlocks[slot],
                inv_common,
                q_common,
                in_pt,
                out_pt,
                &commits[0],
                rng,
            );
            slot_commits.push(commits);
            slot_dleq_proofs.push(dleq);
            for (p_idx, &(_, sh)) in shares.iter().enumerate() {
                per_peer_shares[p_idx].push(sh.to_bytes());
            }
        }
        inv_common.zeroize();

        let commit_bundle = EscrowCommitmentBundle {
            owner_seat: self.seat,
            threshold: threshold as u8,
            common_lock_commit,
            slot_commits,
            slot_dleq_proofs,
        };
        let packages: Vec<EscrowSharePackage> = self
            .human_seats
            .iter()
            .copied()
            .enumerate()
            .map(|(i, target_seat)| EscrowSharePackage {
                owner_seat: self.seat,
                target_seat,
                slot_shares: per_peer_shares[i].clone(),
            })
            .collect();

        Ok((out_deck, commit_bundle, packages))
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

    /// Verify and store `owner_seat`'s Feldman commitments, Stage B DLEQ transition proofs
    /// (`stage_b_in_deck[slot] -> stage_b_out_deck[slot]`), and our private Shamir share package.
    pub fn receive_and_verify_escrow(
        &mut self,
        commits: &EscrowCommitmentBundle,
        my_pkg: &EscrowSharePackage,
        expected_threshold: usize,
        stage_b_in_deck: &[P384PointBytes],
        stage_b_out_deck: &[P384PointBytes],
    ) -> Result<(), MentalDeckError> {
        let owner = commits.owner_seat as usize;
        if owner >= 4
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
        let my_x = self.seat + 1;
        let mut parsed_shares = Vec::with_capacity(self.num_slots);
        for slot in 0..self.num_slots {
            let c_vec = &commits.slot_commits[slot];
            if c_vec.len() != expected_threshold {
                return Err(MentalDeckError::InvalidEscrowCommitment {
                    culprit_seat: commits.owner_seat,
                    slot,
                });
            }
            if !stage_b_dleq_verify(
                commits.owner_seat,
                slot as u16,
                &commits.common_lock_commit,
                &stage_b_in_deck[slot],
                &stage_b_out_deck[slot],
                &c_vec[0],
                &commits.slot_dleq_proofs[slot],
            ) {
                return Err(MentalDeckError::InvalidEscrowCommitment {
                    culprit_seat: commits.owner_seat,
                    slot,
                });
            }
            // Validate all non-constant Feldman commitments `c_vec[1..]` are non-identity P-384
            // points (effective threshold == `expected_threshold`) while evaluating our expected share.
            let Some(expected_share_pt) = eval_feldman_point(c_vec, my_x) else {
                return Err(MentalDeckError::InvalidEscrowCommitment {
                    culprit_seat: commits.owner_seat,
                    slot,
                });
            };
            let Some(sh) = Scalar384::from_bytes_canonical(&my_pkg.slot_shares[slot]) else {
                return Err(MentalDeckError::InvalidEscrowShare {
                    culprit_seat: commits.owner_seat,
                    slot,
                });
            };
            if P384Point::mul_basepoint(sh) != expected_share_pt {
                return Err(MentalDeckError::InvalidEscrowShare {
                    culprit_seat: commits.owner_seat,
                    slot,
                });
            }
            parsed_shares.push(sh);
        }
        self.feldman_commits[owner] = Some(commits.slot_commits.clone());
        self.escrow_shares[owner] = Some(parsed_shares);
        Ok(())
    }

    /// Return the currently active Shamir threshold stored for `owner_seat`.
    pub fn threshold_for_owner(&self, owner_seat: u8) -> Option<usize> {
        self.feldman_commits
            .get(owner_seat as usize)
            .and_then(Option::as_ref)
            .and_then(|v| v.first())
            .map(Vec::len)
    }

    /// Reveal our own direct unlock scalar $d_{\text{self}, \text{slot}}$ for a single slot `slot`.
    #[inline]
    pub fn reveal_own_unlock_scalar(&self, slot: usize) -> P384ScalarBytes {
        self.slot_unlocks[slot].to_bytes()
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

    /// Verify and reconstruct $d_{\text{offline}, \text{slot}}$ from $\ge t$ peers' Shamir shares for that single `slot`.
    pub fn reconstruct_offline_unlock_scalar(
        &self,
        offline_seat: u8,
        slot: usize,
        raw_shares: &[(u8, P384ScalarBytes)],
    ) -> Result<Scalar384, MentalDeckError> {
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
        let mut seen_x = HashSet::with_capacity(need_t);
        let mut verified = Vec::with_capacity(need_t);
        for &(x_coord, ref sb) in raw_shares {
            let culprit = x_coord.saturating_sub(1);
            if x_coord == 0 || !seen_x.insert(x_coord) {
                return Err(MentalDeckError::InvalidEscrowShare {
                    culprit_seat: culprit,
                    slot,
                });
            }
            let Some(sh) = Scalar384::from_bytes_canonical(sb) else {
                return Err(MentalDeckError::InvalidEscrowShare {
                    culprit_seat: culprit,
                    slot,
                });
            };
            if !verify_feldman_share(x_coord, sh, slot_c) {
                return Err(MentalDeckError::InvalidEscrowShare {
                    culprit_seat: culprit,
                    slot,
                });
            }
            verified.push((x_coord, sh));
            if verified.len() == need_t {
                break;
            }
        }
        if verified.len() < need_t {
            return Err(MentalDeckError::InsufficientThresholdShares {
                slot,
                have: verified.len(),
                need: need_t,
            });
        }
        let d = shamir_reconstruct(&verified).ok_or(MentalDeckError::InvalidEscrowShare {
            culprit_seat: offline_seat,
            slot,
        })?;
        if !verify_revealed_scalar(d, &slot_c[0]) {
            return Err(MentalDeckError::InvalidUnlockScalar {
                culprit_seat: offline_seat,
                slot,
            });
        }
        Ok(d)
    }

    /// Combine verified unlock scalars $\{d_{i, \text{slot}}\}_{i \in \text{human\_seats}}$ to decrypt `slot`
    /// and produce a compact `TileSlotProof` (`50 B`).
    pub fn decrypt_slot(
        &self,
        slot: usize,
        per_human_scalars: &[(u8, Scalar384)],
    ) -> Result<(u8, TileSlotProof), MentalDeckError> {
        if slot >= self.num_slots || slot >= self.locked_wall.len() {
            return Err(MentalDeckError::MalformedCurvePoint { slot });
        }
        let mut d_total = Scalar384::ONE;
        for &h_seat in &self.human_seats {
            let &(_, d_i) = per_human_scalars
                .iter()
                .find(|&&(s, _)| s == h_seat)
                .ok_or(MentalDeckError::InvalidUnlockScalar {
                    culprit_seat: h_seat,
                    slot,
                })?;
            let verified = self.verify_peer_unlock_scalar(h_seat, slot, &d_i.to_bytes())?;
            d_total = d_total.mul(verified);
        }
        let cipher_pt = P384Point::decompress(&self.locked_wall[slot])
            .ok_or(MentalDeckError::MalformedCurvePoint { slot })?;
        let plain_pt = cipher_pt.mul_scalar(d_total);
        let tid = lookup_tile_from_point(&plain_pt)
            .filter(|&t| is_valid_tile_for_players(t, if self.num_slots == 108 { 3 } else { 4 }))
            .ok_or(MentalDeckError::UnknownDecryptedTile { slot })?;
        Ok((
            tid,
            TileSlotProof {
                slot: slot as u8,
                tid,
                combined_unlock_scalar: d_total.to_bytes(),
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
        if quorum_seats.is_empty() || new_threshold == 0 || new_threshold > survivor_seats.len() {
            return Err(MentalDeckError::InvalidReshareBundle {
                culprit_seat: self.seat,
                slot: 0,
            });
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

        let mut per_receiver: Vec<Vec<(u16, P384ScalarBytes, Vec<P384PointBytes>)>> =
            vec![Vec::new(); survivor_seats.len()];

        for (slot, &share) in my_shares.iter().enumerate().take(self.num_slots) {
            if opened_slots.get(slot).copied().unwrap_or(false) {
                continue;
            }
            let (subs, sub_commits) =
                reshare_generate_subshares(my_x, share, &quorum_xs, new_threshold, &target_xs, rng)
                    .ok_or(MentalDeckError::InvalidReshareBundle {
                        culprit_seat: self.seat,
                        slot,
                    })?;
            for (r_idx, &(_, sub_s)) in subs.iter().enumerate() {
                per_receiver[r_idx].push((slot as u16, sub_s.to_bytes(), sub_commits.clone()));
            }
        }

        Ok(survivor_seats
            .iter()
            .copied()
            .enumerate()
            .map(|(i, receiver_seat)| ProactiveResharePackage {
                offline_seat,
                sender_seat: self.seat,
                receiver_seat,
                new_threshold: new_threshold as u8,
                unopened_entries: per_receiver[i].clone(),
            })
            .collect())
    }

    /// Verify and apply proactive reshare packages from `quorum_seats`, reducing `offline_seat`'s
    /// threshold to `new_threshold` on all unopened slots without reconstructing any secret!
    pub fn apply_proactive_reshare(
        &mut self,
        offline_seat: u8,
        quorum_seats: &[u8],
        packages_for_me: &[ProactiveResharePackage],
    ) -> Result<(), MentalDeckError> {
        if offline_seat >= 4
            || quorum_seats.is_empty()
            || packages_for_me.len() != quorum_seats.len()
        {
            return Err(MentalDeckError::InvalidReshareBundle {
                culprit_seat: offline_seat,
                slot: 0,
            });
        }
        let mut uniq_quorum = HashSet::with_capacity(quorum_seats.len());
        for &qs in quorum_seats {
            if qs >= 4 || !uniq_quorum.insert(qs) {
                return Err(MentalDeckError::InvalidReshareBundle {
                    culprit_seat: qs,
                    slot: 0,
                });
            }
        }
        let quorum_xs: Vec<u8> = quorum_seats.iter().map(|&s| s + 1).collect();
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

        let expected_new_t = packages_for_me[0].new_threshold as usize;
        if expected_new_t == 0 {
            return Err(MentalDeckError::InvalidReshareBundle {
                culprit_seat: packages_for_me[0].sender_seat,
                slot: 0,
            });
        }
        let entry_count = packages_for_me[0].unopened_entries.len();
        for pkg in packages_for_me {
            if pkg.offline_seat != offline_seat
                || pkg.receiver_seat != self.seat
                || pkg.new_threshold as usize != expected_new_t
                || pkg.unopened_entries.len() != entry_count
            {
                return Err(MentalDeckError::InvalidReshareBundle {
                    culprit_seat: pkg.sender_seat,
                    slot: 0,
                });
            }
        }

        let mut seen_slots = HashSet::with_capacity(entry_count);
        for e_idx in 0..entry_count {
            let slot = packages_for_me[0].unopened_entries[e_idx].0 as usize;
            if slot >= self.num_slots
                || slot >= orig_commits.len()
                || orig_commits[slot].is_empty()
                || quorum_seats.len() < orig_commits[slot].len()
                || !seen_slots.insert(slot)
            {
                return Err(MentalDeckError::InvalidReshareBundle {
                    culprit_seat: offline_seat,
                    slot,
                });
            }
            let mut sub_scalars = Vec::with_capacity(quorum_seats.len());
            let mut sub_coms = Vec::with_capacity(quorum_seats.len());
            for (q_idx, &sender_seat) in quorum_seats.iter().enumerate() {
                let pkg = packages_for_me
                    .iter()
                    .find(|p| p.sender_seat == sender_seat)
                    .ok_or(MentalDeckError::InvalidReshareBundle {
                        culprit_seat: sender_seat,
                        slot,
                    })?;
                let (e_slot, ref sb, ref sc) = pkg.unopened_entries[e_idx];
                if e_slot as usize != slot || sc.len() != expected_new_t {
                    return Err(MentalDeckError::InvalidReshareBundle {
                        culprit_seat: sender_seat,
                        slot,
                    });
                }
                let Some(sub_val) = Scalar384::from_bytes_canonical(sb) else {
                    return Err(MentalDeckError::InvalidReshareBundle {
                        culprit_seat: sender_seat,
                        slot,
                    });
                };
                if !verify_reshared_subshare(
                    quorum_xs[q_idx],
                    &quorum_xs,
                    &orig_commits[slot],
                    sc,
                    my_x,
                    sub_val,
                ) {
                    return Err(MentalDeckError::InvalidReshareBundle {
                        culprit_seat: sender_seat,
                        slot,
                    });
                }
                sub_scalars.push(sub_val);
                sub_coms.push(sc.clone());
            }
            let (new_share, new_commit_vec) =
                combine_reshared_packages(&sub_scalars, &sub_coms, orig_commits[slot][0]).ok_or(
                    MentalDeckError::InvalidReshareBundle {
                        culprit_seat: offline_seat,
                        slot,
                    },
                )?;
            updated_shares[slot] = new_share;
            updated_commits[slot] = new_commit_vec;
        }

        self.escrow_shares[offline_seat as usize] = Some(updated_shares);
        self.feldman_commits[offline_seat as usize] = Some(updated_commits);
        Ok(())
    }
}
