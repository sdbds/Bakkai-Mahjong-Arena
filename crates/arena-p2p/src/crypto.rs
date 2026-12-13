//! Pure-Rust `#![forbid(unsafe_code)]` Post-Quantum & Interim P-384 Cryptographic Primitives
//! for Server-less P2P Mahjong:
//! - **Post-Quantum Signatures (FIPS 204 `ML-DSA-87`, NIST Category 5 / CNSA 2.0)** for quorum
//!   consensus, epoch transitions, action authentication, and witness slash evidence.
//! - **Post-Quantum Key Encapsulation + AEAD (FIPS 203 `ML-KEM-1024` + `AES-256-GCM`)** for
//!   confidential, Harvest-Now-Decrypt-Later-resistant peer-to-peer envelopes protecting private
//!   Shamir escrow shares and proactive reshare bundles.
//! - **Interim Classical Commutative Group (`NIST P-384` / `secp384r1`, cofactor `h = 1`)**:
//!   replaces 256-bit Curve25519 for the ephemeral per-kyoku Mental-Mahjong shuffle, RFC 9380
//!   `hash-to-curve` (`P384_XMD:SHA-384_SSWU_RO_`) tile generators $P_0, \dots, P_{135}$,
//!   Stage B Chaum-Pedersen DLEQ proofs, per-slot $(t, K)$ Shamir + Feldman VSS, and
//!   Desmedt-Jajodia zero-decryption proactive threshold reduction.
//!   Note: P-384 is explicitly an interim classical stopgap for the commutative DDH mental deck
//!   (whose ephemeral per-kyoku locks are revealed in full at round end for bijection auditing);
//!   long-lived identity signatures and confidential share transport use pure post-quantum
//!   `ML-DSA-87` and `ML-KEM-1024`.

use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};

use aes_gcm::aead::{Aead, KeyInit as AeadKeyInit, Payload};
use aes_gcm::{Aes256Gcm, Key as AesKey, Nonce as AesNonce};
use ml_dsa::{
    EncodedSignature, EncodedVerifyingKey, Generate as MlDsaGenerate, MlDsa87, Seed as MlDsaSeed,
    Signature as RawMlDsaSig, SigningKey, VerifyingKey,
};
use ml_kem::{
    Ciphertext as RawMlKemCt, Decapsulate, DecapsulationKey1024, Encapsulate, EncapsulationKey1024,
    KeyExport as KemKeyExport, MlKem1024, Seed as MlKemSeed,
};
use p384::elliptic_curve::Group;
use p384::elliptic_curve::array::Array as EcArray;
use p384::elliptic_curve::consts::U72;
use p384::elliptic_curve::ff::PrimeField;
use p384::elliptic_curve::ops::Reduce;
use p384::elliptic_curve::point::{AffineCoordinates, BatchNormalize, DecompressPoint};
use p384::elliptic_curve::subtle::Choice;
use p384::hash2curve::GroupDigest;
use p384::{AffinePoint, FieldBytes, NistP384, ProjectivePoint, Scalar};
use rand::CryptoRng;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use sha2::{Digest, Sha384, Sha512};
use zeroize::{Zeroize, Zeroizing};

/// Human-readable identifier of the active P2P cryptographic suite.
pub const P2P_CRYPTO_SUITE: &str =
    "ML-DSA-87 + ML-KEM-1024 + AES-256-GCM + NIST-P384(interim) + SHA-384/512";

/// Compressed SEC1 point length for NIST P-384 (`0x02`/`0x03` || 48-byte big-endian `x`).
pub const P384_POINT_BYTES: usize = 49;

/// Canonical scalar byte length for NIST P-384 (48-byte big-endian integer `< n`).
pub const P384_SCALAR_BYTES: usize = 48;

/// SHA-384 public board state digest byte length (CNSA 2.0 compliant).
pub const STATE_HASH_BYTES: usize = 48;

/// FIPS 204 `ML-DSA-87` deterministic key generation seed length (32 bytes).
pub const ML_DSA_87_SEED_BYTES: usize = 32;

/// FIPS 204 `ML-DSA-87` encoded verifying key length (2,592 bytes).
pub const ML_DSA_87_PK_BYTES: usize = 2592;

/// FIPS 204 `ML-DSA-87` encoded signature length (4,627 bytes).
pub const ML_DSA_87_SIG_BYTES: usize = 4627;

/// Domain separation context string passed to FIPS 204 `ML-DSA-87` signing/verification.
pub const ML_DSA_87_CONTEXT: &[u8] = b"Bakkai-P2P-MLDSA87-v1";

/// Domain separation context string used exclusively for sender-authenticated sealed envelopes.
pub const ML_DSA_87_ENVELOPE_CONTEXT: &[u8] = b"Bakkai-P2P-Envelope-MLDSA87-v1";

/// Maximum variable-length byte buffer accepted during serde deserialization (`4 MiB`).
pub const MAX_VAR_BYTES: usize = 4 * 1024 * 1024;

pub(crate) const MAX_WIRE_MATCH_ID_LEN: usize = 256;
pub(crate) const MAX_WIRE_DETAIL_LEN: usize = 1024;
pub(crate) const MAX_WIRE_OFFENDING_PAYLOAD_BYTES: usize = 256 * 1024;
pub(crate) const MAX_WIRE_VOTES: usize = 16;
pub(crate) const MAX_WIRE_DECK_SLOTS: usize = 136;
pub(crate) const MAX_WIRE_THRESHOLD: usize = 4;

pub(crate) fn deserialize_bounded_string<'de, const MAX: usize, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<String, D::Error> {
    struct BoundedStringVisitor<const MAX: usize>;

    impl<'de, const MAX: usize> de::Visitor<'de> for BoundedStringVisitor<MAX> {
        type Value = String;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "a UTF-8 string of at most {MAX} bytes")
        }

        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            if v.len() > MAX {
                return Err(E::invalid_length(v.len(), &self));
            }
            Ok(v.to_owned())
        }

        fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
            if v.len() > MAX {
                return Err(E::invalid_length(v.len(), &self));
            }
            Ok(v)
        }
    }

    deserializer.deserialize_string(BoundedStringVisitor::<MAX>)
}

pub(crate) fn deserialize_bounded_vec<'de, T, const MAX: usize, D>(
    deserializer: D,
) -> Result<Vec<T>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    struct BoundedVecVisitor<T, const MAX: usize>(std::marker::PhantomData<T>);

    impl<'de, T, const MAX: usize> de::Visitor<'de> for BoundedVecVisitor<T, MAX>
    where
        T: Deserialize<'de>,
    {
        type Value = Vec<T>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "a sequence of at most {MAX} elements")
        }

        fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let cap = seq.size_hint().unwrap_or(0).min(MAX);
            let mut out = Vec::with_capacity(cap);
            while let Some(elem) = seq.next_element::<T>()? {
                if out.len() >= MAX {
                    return Err(de::Error::custom(format!(
                        "sequence length exceeds maximum of {MAX} elements"
                    )));
                }
                out.push(elem);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(BoundedVecVisitor::<T, MAX>(std::marker::PhantomData))
}

pub(crate) fn deserialize_bounded_bytes<'de, const MAX: usize, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<u8>, D::Error> {
    struct BoundedBytesVisitor<const MAX: usize>;

    impl<'de, const MAX: usize> de::Visitor<'de> for BoundedBytesVisitor<MAX> {
        type Value = Vec<u8>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "at most {MAX} bytes")
        }

        fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
            if v.len() > MAX {
                return Err(E::invalid_length(v.len(), &self));
            }
            Ok(v.to_vec())
        }

        fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
            if v.len() > MAX {
                return Err(E::invalid_length(v.len(), &self));
            }
            Ok(v)
        }

        fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let cap = seq.size_hint().unwrap_or(0).min(MAX.min(65_536));
            let mut out = Vec::with_capacity(cap);
            while let Some(b) = seq.next_element::<u8>()? {
                if out.len() >= MAX {
                    return Err(de::Error::custom(format!(
                        "byte payload exceeds maximum length of {MAX} bytes"
                    )));
                }
                out.push(b);
            }
            Ok(out)
        }
    }

    if deserializer.is_human_readable() {
        deserializer.deserialize_seq(BoundedBytesVisitor::<MAX>)
    } else {
        deserializer.deserialize_byte_buf(BoundedBytesVisitor::<MAX>)
    }
}

pub(crate) fn deserialize_bounded_slot_commits<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<Vec<P384PointBytes>>, D::Error> {
    struct Inner(Vec<P384PointBytes>);
    impl<'de> Deserialize<'de> for Inner {
        fn deserialize<D2: Deserializer<'de>>(d: D2) -> Result<Self, D2::Error> {
            Ok(Self(deserialize_bounded_vec::<
                P384PointBytes,
                MAX_WIRE_THRESHOLD,
                D2,
            >(d)?))
        }
    }
    let outer = deserialize_bounded_vec::<Inner, MAX_WIRE_DECK_SLOTS, D>(deserializer)?;
    Ok(outer.into_iter().map(|i| i.0).collect())
}

pub(crate) type ReshareWireEntry = (u16, P384ScalarBytes, Vec<P384PointBytes>);

pub(crate) fn deserialize_bounded_reshare_entries<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<ReshareWireEntry>, D::Error> {
    struct Entry(ReshareWireEntry);
    impl<'de> Deserialize<'de> for Entry {
        fn deserialize<D2: Deserializer<'de>>(d: D2) -> Result<Self, D2::Error> {
            struct EntryVisitor;
            impl<'de> de::Visitor<'de> for EntryVisitor {
                type Value = Entry;

                fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                    formatter.write_str("a (slot, scalar, bounded_commits) tuple")
                }

                fn visit_seq<A: de::SeqAccess<'de>>(
                    self,
                    mut seq: A,
                ) -> Result<Self::Value, A::Error> {
                    let slot: u16 = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                    let scalar: P384ScalarBytes = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                    struct Commits(Vec<P384PointBytes>);
                    impl<'de> Deserialize<'de> for Commits {
                        fn deserialize<D3: Deserializer<'de>>(d3: D3) -> Result<Self, D3::Error> {
                            Ok(Self(deserialize_bounded_vec::<
                                P384PointBytes,
                                MAX_WIRE_THRESHOLD,
                                D3,
                            >(d3)?))
                        }
                    }
                    let commits: Commits = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(2, &self))?;
                    if seq.next_element::<de::IgnoredAny>()?.is_some() {
                        return Err(de::Error::invalid_length(4, &self));
                    }
                    Ok(Entry((slot, scalar, commits.0)))
                }
            }
            d.deserialize_tuple(3, EntryVisitor)
        }
    }
    let outer = deserialize_bounded_vec::<Entry, MAX_WIRE_DECK_SLOTS, D>(deserializer)?;
    Ok(outer.into_iter().map(|e| e.0).collect())
}

/// Unbiased uniform index in `0..bound` via rejection sampling (eliminates Fisher-Yates modulo bias).
#[inline]
pub(crate) fn random_index(rng: &mut impl CryptoRng, bound: usize) -> usize {
    if bound <= 1 {
        return 0;
    }
    let b = bound as u64;
    let zone = u64::MAX - (u64::MAX % b);
    loop {
        let v = rng.next_u64();
        if v < zone {
            return (v % b) as usize;
        }
    }
}

/// FIPS 203 `ML-KEM-1024` key generation seed length (`d || z`, 64 bytes).
pub const ML_KEM_1024_SEED_BYTES: usize = 64;

/// FIPS 203 `ML-KEM-1024` encoded encapsulation key length (1,568 bytes).
pub const ML_KEM_1024_EK_BYTES: usize = 1568;

/// FIPS 203 `ML-KEM-1024` ciphertext length (1,568 bytes).
pub const ML_KEM_1024_CT_BYTES: usize = 1568;

/// AES-256-GCM authentication tag size (16 bytes).
pub const PQ_AEAD_TAG_BYTES: usize = 16;

// --- Serde Helpers for Fixed-Size Cryptographic Byte Containers ---

fn serialize_fixed_bytes<const N: usize, S: Serializer>(
    bytes: &[u8; N],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if serializer.is_human_readable() {
        serializer.collect_seq(bytes.iter())
    } else {
        serializer.serialize_bytes(bytes)
    }
}

fn deserialize_fixed_bytes<'de, const N: usize, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<[u8; N], D::Error> {
    struct FixedVisitor<const N: usize>;

    impl<'de, const N: usize> de::Visitor<'de> for FixedVisitor<N> {
        type Value = [u8; N];

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "exactly {N} bytes")
        }

        fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
            v.try_into().map_err(|_| E::invalid_length(v.len(), &self))
        }

        fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut out = [0u8; N];
            for (idx, slot) in out.iter_mut().enumerate() {
                *slot = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(idx, &self))?;
            }
            if seq.next_element::<u8>()?.is_some() {
                return Err(de::Error::invalid_length(N + 1, &self));
            }
            Ok(out)
        }
    }

    if deserializer.is_human_readable() {
        deserializer.deserialize_seq(FixedVisitor::<N>)
    } else {
        deserializer.deserialize_byte_buf(FixedVisitor::<N>)
    }
}

fn serialize_hex_bytes<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
    if serializer.is_human_readable() {
        serializer.serialize_str(&hex::encode(bytes))
    } else {
        serializer.serialize_bytes(bytes)
    }
}

fn deserialize_hex_bytes<'de, D: Deserializer<'de>>(
    deserializer: D,
    expected_len: usize,
) -> Result<Vec<u8>, D::Error> {
    if deserializer.is_human_readable() {
        let s = String::deserialize(deserializer)?;
        let expected_hex_len = expected_len
            .checked_mul(2)
            .ok_or_else(|| de::Error::custom("expected byte length overflow"))?;
        if s.len() != expected_hex_len {
            return Err(de::Error::custom(format!(
                "expected {expected_hex_len} lowercase hex chars ({expected_len} bytes), got {}",
                s.len()
            )));
        }
        if !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(de::Error::custom("expected canonical lowercase hex string"));
        }
        let raw = hex::decode(&s).map_err(de::Error::custom)?;
        if raw.len() != expected_len {
            return Err(de::Error::custom(format!(
                "expected {expected_len} bytes, got {}",
                raw.len()
            )));
        }
        Ok(raw)
    } else {
        struct ExactBytesVisitor {
            expected_len: usize,
        }

        impl<'de> de::Visitor<'de> for ExactBytesVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    formatter,
                    "a byte string of exactly {} bytes",
                    self.expected_len
                )
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                if v.len() != self.expected_len {
                    return Err(E::invalid_length(v.len(), &self));
                }
                Ok(v.to_vec())
            }

            fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                if v.len() != self.expected_len {
                    return Err(E::invalid_length(v.len(), &self));
                }
                Ok(v)
            }
        }

        deserializer.deserialize_byte_buf(ExactBytesVisitor { expected_len })
    }
}

/// 49-byte SEC1 compressed NIST P-384 curve point (`0x02`/`0x03` || 48-byte BE `x`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct P384PointBytes(pub [u8; P384_POINT_BYTES]);

impl Default for P384PointBytes {
    fn default() -> Self {
        Self::ZERO
    }
}

impl P384PointBytes {
    pub const ZERO: Self = Self([0u8; P384_POINT_BYTES]);

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; P384_POINT_BYTES] {
        &self.0
    }

    pub fn from_slice(slice: &[u8]) -> Option<Self> {
        let arr: [u8; P384_POINT_BYTES] = slice.try_into().ok()?;
        Some(Self(arr))
    }
}

impl Serialize for P384PointBytes {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_fixed_bytes(&self.0, serializer)
    }
}

impl<'de> Deserialize<'de> for P384PointBytes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(Self(deserialize_fixed_bytes(deserializer)?))
    }
}

/// 48-byte big-endian NIST P-384 scalar byte representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct P384ScalarBytes(pub [u8; P384_SCALAR_BYTES]);

impl Default for P384ScalarBytes {
    fn default() -> Self {
        Self::ZERO
    }
}

impl Zeroize for P384ScalarBytes {
    fn zeroize(&mut self) {
        self.0.zeroize();
    }
}

impl P384ScalarBytes {
    pub const ZERO: Self = Self([0u8; P384_SCALAR_BYTES]);

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; P384_SCALAR_BYTES] {
        &self.0
    }

    pub fn from_slice(slice: &[u8]) -> Option<Self> {
        let arr: [u8; P384_SCALAR_BYTES] = slice.try_into().ok()?;
        Some(Self(arr))
    }
}

impl Serialize for P384ScalarBytes {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_fixed_bytes(&self.0, serializer)
    }
}

impl<'de> Deserialize<'de> for P384ScalarBytes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(Self(deserialize_fixed_bytes(deserializer)?))
    }
}

/// 48-byte SHA-384 state hash of the public Mahjong board.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StateHash(pub [u8; STATE_HASH_BYTES]);

impl Default for StateHash {
    fn default() -> Self {
        Self::ZERO
    }
}

impl StateHash {
    pub const ZERO: Self = Self([0u8; STATE_HASH_BYTES]);

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; STATE_HASH_BYTES] {
        &self.0
    }
}

impl Serialize for StateHash {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_fixed_bytes(&self.0, serializer)
    }
}

impl<'de> Deserialize<'de> for StateHash {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(Self(deserialize_fixed_bytes(deserializer)?))
    }
}

/// Compute a 48-byte SHA-384 digest.
#[inline]
pub fn sha384_digest(data: &[u8]) -> StateHash {
    StateHash(Sha384::digest(data).into())
}

// --- NIST P-384 Scalar & Prime-Order Group (Interim Stopgap for Mental Deck) ---

/// Scalar element of the NIST P-384 prime field $\mathbb{Z}_n$.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Scalar384(Scalar);

impl fmt::Debug for Scalar384 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Scalar384([REDACTED])")
    }
}

impl Zeroize for Scalar384 {
    fn zeroize(&mut self) {
        self.0.zeroize();
    }
}

impl Serialize for Scalar384 {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_fixed_bytes(&self.to_bytes().0, serializer)
    }
}

impl<'de> Deserialize<'de> for Scalar384 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let bytes = deserialize_fixed_bytes::<P384_SCALAR_BYTES, D>(deserializer)?;
        Self::from_bytes_canonical(&P384ScalarBytes(bytes)).ok_or_else(|| {
            de::Error::custom("Scalar384 value must be strictly less than P-384 group order n")
        })
    }
}

impl Scalar384 {
    pub const ZERO: Self = Self(Scalar::ZERO);
    pub const ONE: Self = Self(Scalar::ONE);

    #[inline]
    pub fn from_u64(v: u64) -> Self {
        Self(Scalar::from(v))
    }

    #[inline]
    pub fn is_zero(self) -> bool {
        bool::from(self.0.is_zero())
    }

    /// Strict canonical big-endian deserialization rejecting any integer $\ge n$.
    pub fn from_bytes_canonical(bytes: &P384ScalarBytes) -> Option<Self> {
        let fb = FieldBytes::from(bytes.0);
        Option::<Scalar>::from(Scalar::from_repr(fb)).map(Self)
    }

    /// Exact unbiased reduction of a 576-bit (72-byte) big-endian integer modulo P-384 order $n$
    /// (192 bits of excess entropy $\implies$ statistical bias $< 2^{-192}$).
    pub fn from_bytes_mod_order_wide(bytes: &[u8; 72]) -> Self {
        let arr = EcArray::<u8, U72>::from(*bytes);
        Self(<Scalar as Reduce<EcArray<u8, U72>>>::reduce(&arr))
    }

    /// Sample a uniform non-zero scalar $k \in \mathbb{Z}_n^\times$ from a cryptographic RNG.
    pub fn random_nonzero(rng: &mut impl CryptoRng) -> Self {
        let mut buf = [0u8; 72];
        loop {
            rng.fill_bytes(&mut buf);
            let s = Self::from_bytes_mod_order_wide(&buf);
            if !s.is_zero() {
                buf.zeroize();
                return s;
            }
        }
    }

    #[inline]
    pub fn to_bytes(self) -> P384ScalarBytes {
        let mut repr = self.0.to_bytes();
        let mut out = [0u8; P384_SCALAR_BYTES];
        out.copy_from_slice(repr.as_slice());
        repr.as_mut_slice().zeroize();
        P384ScalarBytes(out)
    }

    #[inline]
    #[expect(
        clippy::should_implement_trait,
        reason = "explicit constant-time field/group method on crypto wrapper; preserves public API"
    )]
    pub fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline]
    #[expect(
        clippy::should_implement_trait,
        reason = "explicit constant-time field/group method on crypto wrapper; preserves public API"
    )]
    pub fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }

    #[inline]
    #[expect(
        clippy::should_implement_trait,
        reason = "explicit constant-time field/group method on crypto wrapper; preserves public API"
    )]
    pub fn neg(self) -> Self {
        Self(-self.0)
    }

    #[inline]
    #[expect(
        clippy::should_implement_trait,
        reason = "explicit constant-time field/group method on crypto wrapper; preserves public API"
    )]
    pub fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }

    /// Constant-time multiplicative inverse $k^{-1} \bmod n$, or `None` if $k = 0$.
    #[inline]
    pub fn invert(self) -> Option<Self> {
        Option::<Scalar>::from(self.0.invert()).map(Self)
    }

    /// Montgomery's trick batch multiplicative inversion: computes `[s_0^{-1}, ..., s_{m-1}^{-1}]`
    /// using a single field inversion + `3m` scalar multiplications. Returns `None` if any element is 0.
    pub(crate) fn batch_invert(scalars: &[Self]) -> Option<Vec<Self>> {
        if scalars.is_empty() {
            return Some(Vec::new());
        }
        let n = scalars.len();
        let mut prefix: Vec<Self> = Vec::with_capacity(n);
        let mut acc = Self::ONE;
        for &s in scalars {
            if s.is_zero() {
                for p in &mut prefix {
                    p.zeroize();
                }
                acc.zeroize();
                return None;
            }
            acc = acc.mul(s);
            prefix.push(acc);
        }
        let mut inv_acc = match acc.invert() {
            Some(inv) => inv,
            None => {
                for p in &mut prefix {
                    p.zeroize();
                }
                acc.zeroize();
                return None;
            }
        };
        acc.zeroize();
        let mut out = vec![Self::ZERO; n];
        for i in (1..n).rev() {
            out[i] = inv_acc.mul(prefix[i - 1]);
            inv_acc = inv_acc.mul(scalars[i]);
        }
        out[0] = inv_acc;
        inv_acc.zeroize();
        for p in &mut prefix {
            p.zeroize();
        }
        Some(out)
    }
}

#[inline]
fn compress_affine(affine: AffinePoint) -> P384PointBytes {
    if bool::from(affine.is_identity()) {
        return P384PointBytes::ZERO;
    }
    let mut out = [0u8; P384_POINT_BYTES];
    out[0] = if bool::from(affine.y_is_odd()) {
        0x03
    } else {
        0x02
    };
    out[1..].copy_from_slice(affine.x().as_slice());
    P384PointBytes(out)
}

/// Prime-order NIST P-384 (`secp384r1`, cofactor `h = 1`) group element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P384Point(ProjectivePoint);

impl P384Point {
    pub const IDENTITY: Self = Self(ProjectivePoint::IDENTITY);

    #[inline]
    pub fn basepoint() -> Self {
        Self(ProjectivePoint::GENERATOR)
    }

    #[inline]
    pub fn is_identity(self) -> bool {
        bool::from(self.0.is_identity())
    }

    /// Canonical 49-byte SEC1 compressed encoding (`0x02`/`0x03` || BE `x`).
    /// Returns `P384PointBytes::ZERO` for `IDENTITY` (which `decompress` strictly rejects).
    pub fn compress(self) -> P384PointBytes {
        compress_affine(self.0.to_affine())
    }

    /// Batch-normalize and compress a slice of projective points using Montgomery's trick
    /// (1 field inversion for the whole batch instead of `points.len()` inversions).
    pub(crate) fn batch_compress(points: &[Self]) -> Vec<P384PointBytes> {
        if points.is_empty() {
            return Vec::new();
        }
        let proj: Vec<ProjectivePoint> = points.iter().map(|p| p.0).collect();
        let affines =
            <ProjectivePoint as BatchNormalize<[ProjectivePoint]>>::batch_normalize(&proj);
        affines.into_iter().map(compress_affine).collect()
    }

    /// Stack-allocated batch normalization + compression for small fixed-size batches (e.g., DLEQ `[A1, A2, A3]`).
    pub(crate) fn batch_compress_array<const N: usize>(points: [Self; N]) -> [P384PointBytes; N] {
        let proj = points.map(|p| p.0);
        let affines =
            <ProjectivePoint as BatchNormalize<[ProjectivePoint; N]>>::batch_normalize(&proj);
        affines.map(compress_affine)
    }

    /// Strict canonical 49-byte SEC1 compressed decompression.
    /// Rejects identity (`0x00`), uncompressed points (`0x04`), unknown prefix bytes,
    /// non-canonical field coordinates ($x \ge p$), and off-curve $x$-coordinates.
    /// Because NIST P-384 has prime order (cofactor `h = 1`), every point accepted here
    /// is guaranteed to be a non-identity generator of the prime-order group $E(\mathbb{F}_p)$.
    pub fn decompress(bytes: &P384PointBytes) -> Option<Self> {
        let y_is_odd = match bytes.0[0] {
            0x02 => 0u8,
            0x03 => 1u8,
            _ => return None,
        };
        let mut x_arr = [0u8; P384_SCALAR_BYTES];
        x_arr.copy_from_slice(&bytes.0[1..]);
        let fb = FieldBytes::from(x_arr);
        let affine =
            Option::<AffinePoint>::from(AffinePoint::decompress(&fb, Choice::from(y_is_odd)))?;
        if bool::from(affine.is_identity()) {
            return None;
        }
        Some(Self(ProjectivePoint::from(affine)))
    }

    /// Decode a Feldman constant-term commitment $F_0 = a_0 \cdot G$, which may legitimately be the
    /// group identity $\mathcal{O} = 0 \cdot G$ (e.g., secret `0` or a zero reshare additive part),
    /// encoded strictly as `P384PointBytes::ZERO`.
    /// Any non-canonical `0x00`-prefixed byte pattern or invalid point is still rejected.
    /// Do NOT use this for higher-degree Feldman commitments `commits[1..]`, encrypted deck wall
    /// points, or Stage B DLEQ points.
    pub(crate) fn decompress_feldman_commitment(bytes: &P384PointBytes) -> Option<Self> {
        if *bytes == P384PointBytes::ZERO {
            return Some(Self::IDENTITY);
        }
        Self::decompress(bytes)
    }

    #[inline]
    #[expect(
        clippy::should_implement_trait,
        reason = "explicit constant-time field/group method on crypto wrapper; preserves public API"
    )]
    pub fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline]
    pub fn double(self) -> Self {
        Self(self.0.double())
    }

    #[inline]
    pub fn mul_u8(self, k: u8) -> Self {
        let mut res = Self::IDENTITY;
        let mut base = self;
        let mut v = k;
        while v != 0 {
            if (v & 1) != 0 {
                res = res.add(base);
            }
            v >>= 1;
            if v != 0 {
                base = base.double();
            }
        }
        res
    }

    /// Constant-time precomputed-table generator multiplication `[s] G`.
    #[inline]
    pub fn mul_basepoint(s: Scalar384) -> Self {
        Self(ProjectivePoint::mul_by_generator(&s.0))
    }

    /// Constant-time prime-order group scalar multiplication (`h = 1`, no cofactor torsion).
    #[inline]
    pub fn mul_scalar(self, s: Scalar384) -> Self {
        Self(self.0 * s.0)
    }

    /// Variable-time wNAF scalar multiplication for strictly PUBLIC verification transcripts only.
    #[inline]
    pub fn mul_scalar_vartime(self, s: Scalar384) -> Self {
        Self(self.0.mul_vartime(&s.0))
    }
}

// --- Post-Quantum Digital Signatures: FIPS 204 ML-DSA-87 (NIST Category 5 / CNSA 2.0) ---

/// Validated `2,592`-byte FIPS 204 `ML-DSA-87` verifying (public) key with lazily cached decoded key.
#[derive(Clone)]
pub struct MlDsa87PublicKey {
    bytes: Vec<u8>,
    cached_vk: Arc<OnceLock<Box<VerifyingKey<MlDsa87>>>>,
}

impl fmt::Debug for MlDsa87PublicKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("MlDsa87PublicKey")
            .field(&self.bytes)
            .finish()
    }
}

impl PartialEq for MlDsa87PublicKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.bytes == other.bytes
    }
}

impl Eq for MlDsa87PublicKey {}

impl Hash for MlDsa87PublicKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.bytes.hash(state);
    }
}

impl MlDsa87PublicKey {
    fn from_validated_bytes(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            cached_vk: Arc::new(OnceLock::new()),
        }
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Option<Self> {
        if bytes.len() != ML_DSA_87_PK_BYTES {
            return None;
        }
        Some(Self::from_validated_bytes(bytes))
    }

    pub fn from_slice(slice: &[u8]) -> Option<Self> {
        if slice.len() != ML_DSA_87_PK_BYTES {
            return None;
        }
        Some(Self::from_validated_bytes(slice.to_vec()))
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn verifying_key(&self) -> Option<&VerifyingKey<MlDsa87>> {
        if let Some(vk) = self.cached_vk.get() {
            return Some(vk.as_ref());
        }
        let vk_arr = EncodedVerifyingKey::<MlDsa87>::try_from(self.bytes.as_slice()).ok()?;
        let _ = self
            .cached_vk
            .set(Box::new(VerifyingKey::<MlDsa87>::decode(&vk_arr)));
        self.cached_vk.get().map(Box::as_ref)
    }
}

impl Serialize for MlDsa87PublicKey {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_hex_bytes(&self.bytes, serializer)
    }
}

impl<'de> Deserialize<'de> for MlDsa87PublicKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = deserialize_hex_bytes(deserializer, ML_DSA_87_PK_BYTES)?;
        Ok(Self::from_validated_bytes(raw))
    }
}

/// Validated `4,627`-byte FIPS 204 `ML-DSA-87` digital signature.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MlDsa87Sig(Vec<u8>);

impl MlDsa87Sig {
    /// Zero-filled sentinel placeholder (strictly rejected by `ml_dsa87_verify`; used only for
    /// deterministic bot-takeover actions that are never signature-authenticated as human).
    pub fn zero_placeholder() -> Self {
        Self(vec![0u8; ML_DSA_87_SIG_BYTES])
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Option<Self> {
        if bytes.len() != ML_DSA_87_SIG_BYTES {
            return None;
        }
        Some(Self(bytes))
    }

    pub fn from_slice(slice: &[u8]) -> Option<Self> {
        if slice.len() != ML_DSA_87_SIG_BYTES {
            return None;
        }
        Some(Self(slice.to_vec()))
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl Serialize for MlDsa87Sig {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_hex_bytes(&self.0, serializer)
    }
}

impl<'de> Deserialize<'de> for MlDsa87Sig {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = deserialize_hex_bytes(deserializer, ML_DSA_87_SIG_BYTES)?;
        Ok(Self(raw))
    }
}

/// FIPS 204 `ML-DSA-87` signing keypair (secret material zeroized on drop).
#[derive(Clone)]
pub struct MlDsa87Keypair {
    signing_key: SigningKey<MlDsa87>,
    public_key: MlDsa87PublicKey,
}

impl fmt::Debug for MlDsa87Keypair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlDsa87Keypair")
            .field("public_key_len", &self.public_key.as_bytes().len())
            .finish_non_exhaustive()
    }
}

impl MlDsa87Keypair {
    /// Deterministically derive an `ML-DSA-87` keypair from a 32-byte seed $\xi$ (FIPS 204 Alg. 6).
    pub fn from_seed(mut seed: [u8; ML_DSA_87_SEED_BYTES]) -> Self {
        let mut seed_arr = MlDsaSeed::from(seed);
        seed.zeroize();
        let signing_key = SigningKey::<MlDsa87>::from_seed(&seed_arr);
        seed_arr.zeroize();
        let vk_enc = signing_key.as_ref().encode();
        let public_key = MlDsa87PublicKey::from_validated_bytes(vk_enc.as_slice().to_vec());
        Self {
            signing_key,
            public_key,
        }
    }

    /// Generate a fresh `ML-DSA-87` keypair from a cryptographic RNG.
    ///
    /// Rejects non-`CryptoRng` generators at compile time:
    ///
    /// ```compile_fail,E0277
    /// use core::convert::Infallible;
    /// use rand::TryRng;
    /// use arena_p2p::MlDsa87Keypair;
    ///
    /// struct WeakRng(u64);
    /// impl TryRng for WeakRng {
    ///     type Error = Infallible;
    ///     fn try_next_u32(&mut self) -> Result<u32, Infallible> { Ok(self.try_next_u64()? as u32) }
    ///     fn try_next_u64(&mut self) -> Result<u64, Infallible> { self.0 = self.0.wrapping_add(1); Ok(self.0) }
    ///     fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
    ///         for b in dst { *b = self.try_next_u32()? as u8; }
    ///         Ok(())
    ///     }
    /// }
    ///
    /// let mut weak = WeakRng(1);
    /// let _ = MlDsa87Keypair::generate(&mut weak);
    /// ```
    pub fn generate(rng: &mut impl CryptoRng) -> Self {
        let signing_key = SigningKey::<MlDsa87>::generate_from_rng(rng);
        let vk_enc = signing_key.as_ref().encode();
        let public_key = MlDsa87PublicKey::from_validated_bytes(vk_enc.as_slice().to_vec());
        Self {
            signing_key,
            public_key,
        }
    }

    #[inline]
    pub fn public_key(&self) -> &MlDsa87PublicKey {
        &self.public_key
    }

    /// Return this keypair's 32-byte FIPS 204 seed inside a [`Zeroizing`] guard so secret seed
    /// material is scrubbed automatically on drop.
    #[inline]
    pub fn seed(&self) -> Zeroizing<[u8; ML_DSA_87_SEED_BYTES]> {
        let mut s = self.signing_key.to_seed();
        let mut out = Zeroizing::new([0u8; ML_DSA_87_SEED_BYTES]);
        out.copy_from_slice(s.as_slice());
        s.zeroize();
        out
    }

    /// Sign `message` using FIPS 204 deterministic `ML-DSA-87` with domain context `ML_DSA_87_CONTEXT`.
    pub fn sign(&self, message: &[u8]) -> MlDsa87Sig {
        self.sign_with_context(message, ML_DSA_87_CONTEXT)
            .expect("ML-DSA-87 deterministic signing with fixed context succeeds")
    }

    /// Sign `message` with an explicit FIPS 204 context string (`ctx.len() <= 255`).
    pub fn sign_with_context(&self, message: &[u8], ctx: &[u8]) -> Option<MlDsa87Sig> {
        let sig = self
            .signing_key
            .expanded_key()
            .sign_deterministic(message, ctx)
            .ok()?;
        let enc = sig.encode();
        Some(MlDsa87Sig(enc.as_slice().to_vec()))
    }
}

/// Verify a FIPS 204 `ML-DSA-87` signature using the default P2P context `ML_DSA_87_CONTEXT`.
pub fn ml_dsa87_verify(
    public_key: &MlDsa87PublicKey,
    message: &[u8],
    signature: &MlDsa87Sig,
) -> bool {
    ml_dsa87_verify_with_context(public_key, message, ML_DSA_87_CONTEXT, signature)
}

/// Verify a FIPS 204 `ML-DSA-87` signature with an explicit domain context string (`ctx.len() <= 255`).
pub fn ml_dsa87_verify_with_context(
    public_key: &MlDsa87PublicKey,
    message: &[u8],
    ctx: &[u8],
    signature: &MlDsa87Sig,
) -> bool {
    if ctx.len() > 255
        || public_key.as_bytes().len() != ML_DSA_87_PK_BYTES
        || signature.as_bytes().len() != ML_DSA_87_SIG_BYTES
    {
        return false;
    }
    let Ok(sig_arr) = EncodedSignature::<MlDsa87>::try_from(signature.as_bytes()) else {
        return false;
    };
    let Some(sig) = RawMlDsaSig::<MlDsa87>::decode(&sig_arr) else {
        return false;
    };
    let Some(vk) = public_key.verifying_key() else {
        return false;
    };
    vk.verify_with_context(message, ctx, &sig)
}

// --- Post-Quantum Key Encapsulation + AEAD: FIPS 203 ML-KEM-1024 + AES-256-GCM ---

/// Validated `1,568`-byte FIPS 203 `ML-KEM-1024` encapsulation (public) key with cached decoded key.
/// Rejects malformed keys failing FIPS 203 Section 7.2 modulus checks (`coeff < 3329`).
#[derive(Clone)]
pub struct MlKem1024EncapsKey {
    bytes: Vec<u8>,
    cached_ek: Arc<OnceLock<Box<EncapsulationKey1024>>>,
}

impl fmt::Debug for MlKem1024EncapsKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("MlKem1024EncapsKey")
            .field(&self.bytes)
            .finish()
    }
}

impl PartialEq for MlKem1024EncapsKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.bytes == other.bytes
    }
}

impl Eq for MlKem1024EncapsKey {}

impl Hash for MlKem1024EncapsKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.bytes.hash(state);
    }
}

impl MlKem1024EncapsKey {
    fn from_validated(bytes: Vec<u8>, ek: EncapsulationKey1024) -> Self {
        let cached_ek = Arc::new(OnceLock::new());
        let _ = cached_ek.set(Box::new(ek));
        Self { bytes, cached_ek }
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Option<Self> {
        if bytes.len() != ML_KEM_1024_EK_BYTES {
            return None;
        }
        let arr = ml_kem::array::Array::try_from(bytes.as_slice()).ok()?;
        let validated = EncapsulationKey1024::new(&arr).ok()?;
        Some(Self::from_validated(bytes, validated))
    }

    pub fn from_slice(slice: &[u8]) -> Option<Self> {
        if slice.len() != ML_KEM_1024_EK_BYTES {
            return None;
        }
        let arr = ml_kem::array::Array::try_from(slice).ok()?;
        let validated = EncapsulationKey1024::new(&arr).ok()?;
        Some(Self::from_validated(slice.to_vec(), validated))
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn encaps_key_ref(&self) -> Option<&EncapsulationKey1024> {
        if let Some(cached) = self.cached_ek.get() {
            return Some(cached.as_ref());
        }
        let arr = ml_kem::array::Array::try_from(self.bytes.as_slice()).ok()?;
        let ek = EncapsulationKey1024::new(&arr).ok()?;
        let _ = self.cached_ek.set(Box::new(ek));
        self.cached_ek.get().map(Box::as_ref)
    }
}

impl Serialize for MlKem1024EncapsKey {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_hex_bytes(&self.bytes, serializer)
    }
}

impl<'de> Deserialize<'de> for MlKem1024EncapsKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = deserialize_hex_bytes(deserializer, ML_KEM_1024_EK_BYTES)?;
        Self::from_bytes(raw)
            .ok_or_else(|| de::Error::custom("invalid FIPS 203 ML-KEM-1024 encapsulation key"))
    }
}

/// Validated `1,568`-byte FIPS 203 `ML-KEM-1024` ciphertext.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MlKem1024Ciphertext(Vec<u8>);

impl MlKem1024Ciphertext {
    pub fn from_slice(slice: &[u8]) -> Option<Self> {
        if slice.len() != ML_KEM_1024_CT_BYTES {
            return None;
        }
        Some(Self(slice.to_vec()))
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl Serialize for MlKem1024Ciphertext {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_hex_bytes(&self.0, serializer)
    }
}

impl<'de> Deserialize<'de> for MlKem1024Ciphertext {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = deserialize_hex_bytes(deserializer, ML_KEM_1024_CT_BYTES)?;
        Ok(Self(raw))
    }
}

/// FIPS 203 `ML-KEM-1024` decapsulation keypair (secret material zeroized on drop).
#[derive(Clone)]
pub struct MlKem1024Keypair {
    decaps_key: DecapsulationKey1024,
    encaps_key: MlKem1024EncapsKey,
}

impl fmt::Debug for MlKem1024Keypair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlKem1024Keypair")
            .field("encaps_key_len", &self.encaps_key.as_bytes().len())
            .finish_non_exhaustive()
    }
}

impl MlKem1024Keypair {
    /// Deterministically derive an `ML-KEM-1024` keypair from a 64-byte seed `(d || z)`.
    pub fn from_seed(mut seed: [u8; ML_KEM_1024_SEED_BYTES]) -> Self {
        let mut seed_arr = MlKemSeed::from(seed);
        seed.zeroize();
        let decaps_key = DecapsulationKey1024::from_seed(seed_arr);
        seed_arr.zeroize();
        let ek = decaps_key.encapsulation_key().clone();
        let ek_bytes = ek.to_bytes();
        let encaps_key = MlKem1024EncapsKey::from_validated(ek_bytes.as_slice().to_vec(), ek);
        Self {
            decaps_key,
            encaps_key,
        }
    }

    /// Generate a fresh `ML-KEM-1024` keypair from a cryptographic RNG.
    ///
    /// Rejects non-`CryptoRng` generators at compile time:
    ///
    /// ```compile_fail,E0277
    /// use core::convert::Infallible;
    /// use rand::TryRng;
    /// use arena_p2p::MlKem1024Keypair;
    ///
    /// struct WeakRng(u64);
    /// impl TryRng for WeakRng {
    ///     type Error = Infallible;
    ///     fn try_next_u32(&mut self) -> Result<u32, Infallible> { Ok(self.try_next_u64()? as u32) }
    ///     fn try_next_u64(&mut self) -> Result<u64, Infallible> { self.0 = self.0.wrapping_add(1); Ok(self.0) }
    ///     fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
    ///         for b in dst { *b = self.try_next_u32()? as u8; }
    ///         Ok(())
    ///     }
    /// }
    ///
    /// let mut weak = WeakRng(1);
    /// let _ = MlKem1024Keypair::generate(&mut weak);
    /// ```
    pub fn generate(rng: &mut impl CryptoRng) -> Self {
        let decaps_key = DecapsulationKey1024::generate_from_rng(rng);
        let ek = decaps_key.encapsulation_key().clone();
        let ek_bytes = ek.to_bytes();
        let encaps_key = MlKem1024EncapsKey::from_validated(ek_bytes.as_slice().to_vec(), ek);
        Self {
            decaps_key,
            encaps_key,
        }
    }

    #[inline]
    pub fn encaps_key(&self) -> &MlKem1024EncapsKey {
        &self.encaps_key
    }
}

/// Post-quantum authenticated encrypted envelope (`ML-KEM-1024` + `SHA-512` KDF + `AES-256-GCM`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PqSealedEnvelope {
    pub kem_ciphertext: MlKem1024Ciphertext,
    #[serde(
        serialize_with = "serialize_var_bytes",
        deserialize_with = "deserialize_var_bytes"
    )]
    pub aead_ciphertext: Vec<u8>,
}

pub(crate) fn serialize_var_bytes<S: Serializer>(
    bytes: &[u8],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if serializer.is_human_readable() {
        serializer.collect_seq(bytes.iter())
    } else {
        serializer.serialize_bytes(bytes)
    }
}

fn deserialize_var_bytes<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
    if deserializer.is_human_readable() {
        struct VarBytesSeqVisitor;

        impl<'de> de::Visitor<'de> for VarBytesSeqVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    formatter,
                    "a byte sequence of at most {MAX_VAR_BYTES} bytes"
                )
            }

            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let cap = seq.size_hint().unwrap_or(0).min(65_536);
                let mut out = Vec::with_capacity(cap);
                while let Some(b) = seq.next_element::<u8>()? {
                    if out.len() >= MAX_VAR_BYTES {
                        return Err(de::Error::custom(format!(
                            "byte payload exceeds maximum length of {MAX_VAR_BYTES} bytes"
                        )));
                    }
                    out.push(b);
                }
                Ok(out)
            }
        }

        deserializer.deserialize_seq(VarBytesSeqVisitor)
    } else {
        struct VarBytesVisitor;

        impl<'de> de::Visitor<'de> for VarBytesVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "a byte string of at most {MAX_VAR_BYTES} bytes")
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                if v.len() > MAX_VAR_BYTES {
                    return Err(E::invalid_length(v.len(), &self));
                }
                Ok(v.to_vec())
            }

            fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                if v.len() > MAX_VAR_BYTES {
                    return Err(E::invalid_length(v.len(), &self));
                }
                Ok(v)
            }
        }

        deserializer.deserialize_byte_buf(VarBytesVisitor)
    }
}

fn derive_pq_aead_key_and_nonce(
    shared_secret: &[u8; 32],
    recipient_ek: &[u8],
    kem_ct: &[u8],
    aad: &[u8],
) -> ([u8; 32], [u8; 12]) {
    let mut h = Sha512::new();
    h.update(b"Bakkai-P2P-MLKEM1024-AES256GCM-v2:");
    h.update(shared_secret);
    h.update((recipient_ek.len() as u64).to_le_bytes());
    h.update(recipient_ek);
    h.update((kem_ct.len() as u64).to_le_bytes());
    h.update(kem_ct);
    h.update((aad.len() as u64).to_le_bytes());
    h.update(aad);
    let mut digest: [u8; 64] = h.finalize().into();
    let mut key = [0u8; 32];
    let mut nonce = [0u8; 12];
    key.copy_from_slice(&digest[0..32]);
    nonce.copy_from_slice(&digest[32..44]);
    digest.zeroize();
    (key, nonce)
}

/// Seal `plaintext` to `recipient_ek` using FIPS 203 `ML-KEM-1024` + `AES-256-GCM`, binding `aad`.
///
/// Requires a [`CryptoRng`]; passing a non-cryptographic RNG fails at compile time:
///
/// ```compile_fail,E0277
/// use core::convert::Infallible;
/// use rand::TryRng;
/// use arena_p2p::{ML_KEM_1024_SEED_BYTES, MlKem1024Keypair, pq_seal};
///
/// struct WeakRng(u64);
/// impl TryRng for WeakRng {
///     type Error = Infallible;
///     fn try_next_u32(&mut self) -> Result<u32, Infallible> { Ok(self.try_next_u64()? as u32) }
///     fn try_next_u64(&mut self) -> Result<u64, Infallible> { self.0 = self.0.wrapping_add(1); Ok(self.0) }
///     fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
///         for b in dst { *b = self.try_next_u32()? as u8; }
///         Ok(())
///     }
/// }
///
/// let kem = MlKem1024Keypair::from_seed([7u8; ML_KEM_1024_SEED_BYTES]);
/// let mut weak = WeakRng(1);
/// let _ = pq_seal(kem.encaps_key(), b"aad", b"pt", &mut weak);
/// ```
pub fn pq_seal(
    recipient_ek: &MlKem1024EncapsKey,
    aad: &[u8],
    plaintext: &[u8],
    rng: &mut impl CryptoRng,
) -> Option<PqSealedEnvelope> {
    let ek = recipient_ek.encaps_key_ref()?;
    let (ct, mut shared_key) = ek.encapsulate_with_rng(rng);

    let mut ss = [0u8; 32];
    ss.copy_from_slice(shared_key.as_slice());
    shared_key.zeroize();

    let (mut key_bytes, mut nonce_bytes) =
        derive_pq_aead_key_and_nonce(&ss, recipient_ek.as_bytes(), ct.as_slice(), aad);
    ss.zeroize();

    let mut aes_key = AesKey::<Aes256Gcm>::from(key_bytes);
    let cipher = Aes256Gcm::new(&aes_key);
    aes_key.zeroize();
    key_bytes.zeroize();
    let nonce = AesNonce::from(nonce_bytes);
    nonce_bytes.zeroize();

    let aead_ciphertext = cipher
        .encrypt(
            &nonce,
            Payload {
                msg: plaintext,
                aad,
            },
        )
        .ok()?;
    Some(PqSealedEnvelope {
        kem_ciphertext: MlKem1024Ciphertext(ct.as_slice().to_vec()),
        aead_ciphertext,
    })
}

/// Open and authenticate a `PqSealedEnvelope` using `recipient_kp` and expected `aad`.
/// Any ciphertext tampering, wrong recipient key (FIPS 203 implicit rejection), or AAD mismatch
/// causes `AES-256-GCM` authentication failure and returns `None`.
pub fn pq_open(
    recipient_kp: &MlKem1024Keypair,
    aad: &[u8],
    envelope: &PqSealedEnvelope,
) -> Option<Vec<u8>> {
    if envelope.kem_ciphertext.as_bytes().len() != ML_KEM_1024_CT_BYTES
        || envelope.aead_ciphertext.len() < PQ_AEAD_TAG_BYTES
    {
        return None;
    }
    let ct_arr = RawMlKemCt::<MlKem1024>::try_from(envelope.kem_ciphertext.as_bytes()).ok()?;
    let mut shared_key = recipient_kp.decaps_key.decapsulate(&ct_arr);

    let mut ss = [0u8; 32];
    ss.copy_from_slice(shared_key.as_slice());
    shared_key.zeroize();

    let (mut key_bytes, mut nonce_bytes) = derive_pq_aead_key_and_nonce(
        &ss,
        recipient_kp.encaps_key().as_bytes(),
        envelope.kem_ciphertext.as_bytes(),
        aad,
    );
    ss.zeroize();

    let mut aes_key = AesKey::<Aes256Gcm>::from(key_bytes);
    let cipher = Aes256Gcm::new(&aes_key);
    aes_key.zeroize();
    key_bytes.zeroize();
    let nonce = AesNonce::from(nonce_bytes);
    nonce_bytes.zeroize();

    cipher
        .decrypt(
            &nonce,
            Payload {
                msg: &envelope.aead_ciphertext,
                aad,
            },
        )
        .ok()
}

/// Sender-authenticated post-quantum sealed envelope wrapping [`PqSealedEnvelope`] with
/// `sender_seat` and a FIPS 204 `ML-DSA-87` signature over the canonical envelope transcript.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedPqSealedEnvelope {
    pub sender_seat: u8,
    pub envelope: PqSealedEnvelope,
    pub signature: MlDsa87Sig,
}

fn signed_envelope_transcript(
    sender_seat: u8,
    recipient_ek: &[u8],
    aad: &[u8],
    envelope: &PqSealedEnvelope,
) -> Vec<u8> {
    let kem_ct = envelope.kem_ciphertext.as_bytes();
    let mut buf = Vec::with_capacity(
        64 + recipient_ek.len() + aad.len() + kem_ct.len() + envelope.aead_ciphertext.len(),
    );
    buf.extend_from_slice(b"Bakkai-P2P-SignedPqEnvelope-v1:");
    buf.push(sender_seat);
    buf.extend_from_slice(&(recipient_ek.len() as u64).to_le_bytes());
    buf.extend_from_slice(recipient_ek);
    buf.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    buf.extend_from_slice(aad);
    buf.extend_from_slice(&(kem_ct.len() as u64).to_le_bytes());
    buf.extend_from_slice(kem_ct);
    buf.extend_from_slice(&(envelope.aead_ciphertext.len() as u64).to_le_bytes());
    buf.extend_from_slice(&envelope.aead_ciphertext);
    buf
}

/// Seal `plaintext` to `recipient_ek` with `ML-KEM-1024 + AES-256-GCM` and sign the resulting
/// envelope transcript under `sender_signing_kp` using [`ML_DSA_87_ENVELOPE_CONTEXT`].
pub fn pq_seal_authenticated(
    sender_seat: u8,
    sender_signing_kp: &MlDsa87Keypair,
    recipient_ek: &MlKem1024EncapsKey,
    aad: &[u8],
    plaintext: &[u8],
    rng: &mut impl CryptoRng,
) -> Option<SignedPqSealedEnvelope> {
    let envelope = pq_seal(recipient_ek, aad, plaintext, rng)?;
    let transcript =
        signed_envelope_transcript(sender_seat, recipient_ek.as_bytes(), aad, &envelope);
    let signature = sender_signing_kp.sign_with_context(&transcript, ML_DSA_87_ENVELOPE_CONTEXT)?;
    Some(SignedPqSealedEnvelope {
        sender_seat,
        envelope,
        signature,
    })
}

/// Verify the sender `ML-DSA-87` signature on a [`SignedPqSealedEnvelope`] without decapsulating it.
pub fn pq_verify_authenticated_envelope(
    expected_sender_seat: u8,
    sender_pk: &MlDsa87PublicKey,
    recipient_ek: &MlKem1024EncapsKey,
    aad: &[u8],
    signed: &SignedPqSealedEnvelope,
) -> bool {
    if signed.sender_seat != expected_sender_seat {
        return false;
    }
    let transcript = signed_envelope_transcript(
        signed.sender_seat,
        recipient_ek.as_bytes(),
        aad,
        &signed.envelope,
    );
    ml_dsa87_verify_with_context(
        sender_pk,
        &transcript,
        ML_DSA_87_ENVELOPE_CONTEXT,
        &signed.signature,
    )
}

/// Verify the sender `ML-DSA-87` signature first, then decapsulate and decrypt a [`SignedPqSealedEnvelope`].
pub fn pq_open_authenticated(
    expected_sender_seat: u8,
    sender_pk: &MlDsa87PublicKey,
    recipient_kp: &MlKem1024Keypair,
    aad: &[u8],
    signed: &SignedPqSealedEnvelope,
) -> Option<Vec<u8>> {
    if !pq_verify_authenticated_envelope(
        expected_sender_seat,
        sender_pk,
        recipient_kp.encaps_key(),
        aad,
        signed,
    ) {
        return None;
    }
    pq_open(recipient_kp, aad, &signed.envelope)
}

// --- Nothing-Up-My-Sleeve Tile Basis via RFC 9380 Hash-to-Curve (`P384_XMD:SHA-384_SSWU_RO_`) ---

struct TileBasisTable {
    points: [P384Point; 136],
    compressed: [P384PointBytes; 136],
    reverse: HashMap<P384PointBytes, u8>,
}

fn tile_basis() -> &'static TileBasisTable {
    static TABLE: OnceLock<TileBasisTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut points = [P384Point::IDENTITY; 136];
        const DST: &[u8] = b"Bakkai-Mahjong-Tile-P384-v2:";
        for tid in 0..136u8 {
            let msg = [tid];
            let proj = NistP384::hash_from_bytes(&[&msg], &[DST])
                .expect("RFC 9380 P384_XMD:SHA-384_SSWU_RO_ hash_from_bytes valid");
            let pt = P384Point(proj);
            assert!(
                !pt.is_identity(),
                "RFC 9380 tile basis point must not be identity"
            );
            points[tid as usize] = pt;
        }
        let compressed_vec = P384Point::batch_compress(&points);
        let mut compressed = [P384PointBytes::ZERO; 136];
        let mut reverse = HashMap::with_capacity(136);
        for (tid, comp) in compressed_vec.into_iter().enumerate() {
            compressed[tid] = comp;
            let prev = reverse.insert(comp, tid as u8);
            assert!(
                prev.is_none(),
                "tile basis points must be pairwise distinct"
            );
        }
        TileBasisTable {
            points,
            compressed,
            reverse,
        }
    })
}

/// Checked lookup returning the RFC 9380 NIST P-384 basis point for physical tile ID `tid < 136`.
#[inline]
pub fn try_tile_point(tid: u8) -> Option<P384Point> {
    tile_basis().points.get(tid as usize).copied()
}

/// Checked lookup returning the compressed P-384 basis point bytes for physical tile ID `tid < 136`.
#[inline]
pub fn try_tile_point_bytes(tid: u8) -> Option<P384PointBytes> {
    tile_basis().compressed.get(tid as usize).copied()
}

/// Return the RFC 9380 NIST P-384 basis point for physical tile ID `tid`.
///
/// # Panics
/// Panics if `tid >= 136`. Prefer [`try_tile_point`] for untrusted inputs.
#[inline]
pub fn tile_point(tid: u8) -> P384Point {
    tile_basis().points[tid as usize]
}

/// Return the compressed P-384 basis point bytes for physical tile ID `tid`.
///
/// # Panics
/// Panics if `tid >= 136`. Prefer [`try_tile_point_bytes`] for untrusted inputs.
#[inline]
pub fn tile_point_bytes(tid: u8) -> P384PointBytes {
    tile_basis().compressed[tid as usize]
}

#[inline]
pub fn is_valid_tile_for_players(tid: u8, num_players: u8) -> bool {
    tid < 136 && !(num_players == 3 && (4..32).contains(&tid))
}

pub fn lookup_tile_from_point(pt: &P384Point) -> Option<u8> {
    if pt.is_identity() {
        return None;
    }
    tile_basis().reverse.get(&pt.compress()).copied()
}

// --- Non-Interactive Chaum-Pedersen / 2-Witness Sigma DLEQ Proof over NIST P-384 ---

/// Non-interactive Chaum-Pedersen / 2-witness Sigma DLEQ proof (`144 B`) for Shuffle Stage B.
///
/// Proves in zero knowledge over prime-order NIST P-384 (`h = 1`) that `owner_seat` knows
/// `(d_slot, inv_common)` such that:
/// 1. `d_slot * G == F_{owner, slot, 0}` (binds the Feldman-escrowed unlock scalar)
/// 2. `inv_common * Q_common == G` (binds the peer's single per-kyoku `common_lock` across all slots)
/// 3. `d_slot * out_pt == inv_common * in_pt` (proves `out_pt = (slot_lock / common_lock) * in_pt`)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageBDleqProof {
    pub challenge: P384ScalarBytes,
    pub resp_d: P384ScalarBytes,
    pub resp_u: P384ScalarBytes,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Arguments expose the transcript order shared by the prover and verifier."
)]
fn dleq_challenge_with_context(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    threshold: u8,
    owner_seat: u8,
    slot: u16,
    q_common: &P384PointBytes,
    in_pt: &P384PointBytes,
    out_pt: &P384PointBytes,
    f0: &P384PointBytes,
    higher_commits: &[P384PointBytes],
    a1: &P384PointBytes,
    a2: &P384PointBytes,
    a3: &P384PointBytes,
) -> Scalar384 {
    let mut wide = [0u8; 72];
    let commit_count = (1usize + higher_commits.len()) as u32;
    let hash_block = |block_id: u8| -> [u8; 64] {
        let mut h = Sha512::new();
        h.update(b"Bakkai-P2P-StageB-DLEQ-P384-v4:");
        h.update([block_id, owner_seat, threshold]);
        h.update((match_id.len() as u32).to_le_bytes());
        h.update(match_id.as_bytes());
        h.update(epoch.to_le_bytes());
        h.update(kyoku_index.to_le_bytes());
        h.update(slot.to_le_bytes());
        h.update(q_common.as_bytes());
        h.update(in_pt.as_bytes());
        h.update(out_pt.as_bytes());
        h.update(commit_count.to_le_bytes());
        h.update(f0.as_bytes());
        for hc in higher_commits {
            h.update(hc.as_bytes());
        }
        h.update(a1.as_bytes());
        h.update(a2.as_bytes());
        h.update(a3.as_bytes());
        h.finalize().into()
    };
    let mut h0 = hash_block(0);
    let mut h1 = hash_block(1);
    wide[0..64].copy_from_slice(&h0);
    wide[64..72].copy_from_slice(&h1[0..8]);
    let challenge = Scalar384::from_bytes_mod_order_wide(&wide);
    wide.zeroize();
    h0.zeroize();
    h1.zeroize();
    challenge
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep secret witnesses separate from the public statement, pre-compressed points, and random source."
)]
pub(crate) fn stage_b_dleq_prove_precompressed(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    threshold: u8,
    owner_seat: u8,
    slot: u16,
    d_slot: Scalar384,
    inv_common: Scalar384,
    q_common: P384Point,
    q_bytes: &P384PointBytes,
    in_pt: P384Point,
    in_bytes: &P384PointBytes,
    out_pt: P384Point,
    out_bytes: &P384PointBytes,
    f0_bytes: &P384PointBytes,
    higher_commits: &[P384PointBytes],
    rng: &mut impl CryptoRng,
) -> StageBDleqProof {
    let mut r_d = Scalar384::random_nonzero(rng);
    let mut r_u = Scalar384::random_nonzero(rng);

    let a1_pt = P384Point::mul_basepoint(r_d);
    let a2_pt = q_common.mul_scalar(r_u);
    let a3_pt = out_pt.mul_scalar(r_d).add(in_pt.mul_scalar(r_u.neg()));
    let [a1, a2, a3] = P384Point::batch_compress_array([a1_pt, a2_pt, a3_pt]);

    let c = dleq_challenge_with_context(
        match_id,
        epoch,
        kyoku_index,
        threshold,
        owner_seat,
        slot,
        q_bytes,
        in_bytes,
        out_bytes,
        f0_bytes,
        higher_commits,
        &a1,
        &a2,
        &a3,
    );
    let s_d = r_d.add(c.mul(d_slot));
    let s_u = r_u.add(c.mul(inv_common));
    r_d.zeroize();
    r_u.zeroize();
    StageBDleqProof {
        challenge: c.to_bytes(),
        resp_d: s_d.to_bytes(),
        resp_u: s_u.to_bytes(),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep secret witnesses separate from the public statement and random source."
)]
fn dleq_prove_inner(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    threshold: u8,
    owner_seat: u8,
    slot: u16,
    d_slot: Scalar384,
    inv_common: Scalar384,
    q_common: P384Point,
    in_pt: P384Point,
    out_pt: P384Point,
    f0_bytes: &P384PointBytes,
    higher_commits: &[P384PointBytes],
    rng: &mut impl CryptoRng,
) -> StageBDleqProof {
    let [q_bytes, in_bytes, out_bytes] = P384Point::batch_compress_array([q_common, in_pt, out_pt]);
    stage_b_dleq_prove_precompressed(
        match_id,
        epoch,
        kyoku_index,
        threshold,
        owner_seat,
        slot,
        d_slot,
        inv_common,
        q_common,
        &q_bytes,
        in_pt,
        &in_bytes,
        out_pt,
        &out_bytes,
        f0_bytes,
        higher_commits,
        rng,
    )
}

/// Fast Stage B DLEQ verifier operating directly on already-validated, pre-decompressed P-384 points.
/// Caller MUST have already verified that `q_pt`, `in_pt`, `out_pt`, `f0_pt`, and every point in
/// `higher_commits` decompress to valid non-identity P-384 points matching their byte encodings.
#[expect(
    clippy::too_many_arguments,
    reason = "Pre-decompressed fast verifier passes both group points and canonical bytes to avoid redundant curve decompressions."
)]
pub(crate) fn stage_b_dleq_verify_predecompressed(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    threshold: u8,
    owner_seat: u8,
    slot: u16,
    q_pt: P384Point,
    q_common_bytes: &P384PointBytes,
    in_pt: P384Point,
    in_pt_bytes: &P384PointBytes,
    out_pt: P384Point,
    out_pt_bytes: &P384PointBytes,
    f0_pt: P384Point,
    f0_bytes: &P384PointBytes,
    higher_commits: &[P384PointBytes],
    proof: &StageBDleqProof,
) -> bool {
    let (Some(c), Some(s_d), Some(s_u)) = (
        Scalar384::from_bytes_canonical(&proof.challenge),
        Scalar384::from_bytes_canonical(&proof.resp_d),
        Scalar384::from_bytes_canonical(&proof.resp_u),
    ) else {
        return false;
    };

    let neg_c = c.neg();
    let a1_pt = P384Point::mul_basepoint(s_d).add(f0_pt.mul_scalar_vartime(neg_c));
    let a2_pt = q_pt
        .mul_scalar_vartime(s_u)
        .add(P384Point::mul_basepoint(neg_c));
    let a3_pt = out_pt
        .mul_scalar_vartime(s_d)
        .add(in_pt.mul_scalar_vartime(s_u.neg()));
    let [a1, a2, a3] = P384Point::batch_compress_array([a1_pt, a2_pt, a3_pt]);

    let expected_c = dleq_challenge_with_context(
        match_id,
        epoch,
        kyoku_index,
        threshold,
        owner_seat,
        slot,
        q_common_bytes,
        in_pt_bytes,
        out_pt_bytes,
        f0_bytes,
        higher_commits,
        &a1,
        &a2,
        &a3,
    );
    expected_c == c
}

#[expect(
    clippy::too_many_arguments,
    reason = "The verifier reconstructs the statement from public points and the hand context."
)]
fn dleq_verify_inner(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    threshold: u8,
    owner_seat: u8,
    slot: u16,
    q_common_bytes: &P384PointBytes,
    in_pt_bytes: &P384PointBytes,
    out_pt_bytes: &P384PointBytes,
    f0_bytes: &P384PointBytes,
    higher_commits: &[P384PointBytes],
    proof: &StageBDleqProof,
) -> bool {
    let (Some(q_pt), Some(in_pt), Some(out_pt), Some(f0_pt)) = (
        P384Point::decompress(q_common_bytes),
        P384Point::decompress(in_pt_bytes),
        P384Point::decompress(out_pt_bytes),
        P384Point::decompress(f0_bytes),
    ) else {
        return false;
    };
    if !higher_commits
        .iter()
        .all(|hc| P384Point::decompress(hc).is_some())
    {
        return false;
    }
    stage_b_dleq_verify_predecompressed(
        match_id,
        epoch,
        kyoku_index,
        threshold,
        owner_seat,
        slot,
        q_pt,
        q_common_bytes,
        in_pt,
        in_pt_bytes,
        out_pt,
        out_pt_bytes,
        f0_pt,
        f0_bytes,
        higher_commits,
        proof,
    )
}

/// Generate a Stage B DLEQ proof binding `in_pt -> out_pt`, `match_id`, `epoch`, `kyoku_index`,
/// `threshold`, and the full Feldman commitment vector `slot_commits[0..threshold]`.
#[expect(
    clippy::too_many_arguments,
    reason = "The public prover binds a single slot to the match, epoch, hand and commitment set."
)]
pub fn stage_b_dleq_prove_with_context(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    threshold: u8,
    owner_seat: u8,
    slot: u16,
    d_slot: Scalar384,
    inv_common: Scalar384,
    q_common: P384Point,
    in_pt: P384Point,
    out_pt: P384Point,
    slot_commits: &[P384PointBytes],
    rng: &mut impl CryptoRng,
) -> Option<StageBDleqProof> {
    let (f0, higher) = slot_commits.split_first()?;
    if threshold == 0 || slot_commits.len() != threshold as usize {
        return None;
    }
    Some(dleq_prove_inner(
        match_id,
        epoch,
        kyoku_index,
        threshold,
        owner_seat,
        slot,
        d_slot,
        inv_common,
        q_common,
        in_pt,
        out_pt,
        f0,
        higher,
        rng,
    ))
}

/// Verify a Stage B DLEQ proof binding `in_pt -> out_pt`, `match_id`, `epoch`, `kyoku_index`,
/// `threshold`, and the full Feldman commitment vector `slot_commits[0..threshold]`.
#[expect(
    clippy::too_many_arguments,
    reason = "Match the public prover context without accepting any private witnesses."
)]
pub fn stage_b_dleq_verify_with_context(
    match_id: &str,
    epoch: u32,
    kyoku_index: u32,
    threshold: u8,
    owner_seat: u8,
    slot: u16,
    q_common_bytes: &P384PointBytes,
    in_pt_bytes: &P384PointBytes,
    out_pt_bytes: &P384PointBytes,
    slot_commits: &[P384PointBytes],
    proof: &StageBDleqProof,
) -> bool {
    let Some((f0, higher)) = slot_commits.split_first() else {
        return false;
    };
    if threshold == 0 || slot_commits.len() != threshold as usize {
        return false;
    }
    dleq_verify_inner(
        match_id,
        epoch,
        kyoku_index,
        threshold,
        owner_seat,
        slot,
        q_common_bytes,
        in_pt_bytes,
        out_pt_bytes,
        f0,
        higher,
        proof,
    )
}

/// Generate a standalone Stage B DLEQ proof binding `in_pt -> out_pt` to `F_0` and `Q_common`
/// with empty match context. Protocol flows should call [`stage_b_dleq_prove_with_context`].
#[expect(
    clippy::too_many_arguments,
    reason = "Retain the original context-free prover signature for existing callers."
)]
pub fn stage_b_dleq_prove(
    owner_seat: u8,
    slot: u16,
    d_slot: Scalar384,
    inv_common: Scalar384,
    q_common: P384Point,
    in_pt: P384Point,
    out_pt: P384Point,
    f0_bytes: &P384PointBytes,
    rng: &mut impl CryptoRng,
) -> StageBDleqProof {
    dleq_prove_inner(
        "",
        0,
        0,
        1,
        owner_seat,
        slot,
        d_slot,
        inv_common,
        q_common,
        in_pt,
        out_pt,
        f0_bytes,
        &[],
        rng,
    )
}

/// Verify a standalone Stage B DLEQ proof created by [`stage_b_dleq_prove`].
/// Protocol flows should call [`stage_b_dleq_verify_with_context`].
pub fn stage_b_dleq_verify(
    owner_seat: u8,
    slot: u16,
    q_common_bytes: &P384PointBytes,
    in_pt_bytes: &P384PointBytes,
    out_pt_bytes: &P384PointBytes,
    f0_bytes: &P384PointBytes,
    proof: &StageBDleqProof,
) -> bool {
    dleq_verify_inner(
        "",
        0,
        0,
        1,
        owner_seat,
        slot,
        q_common_bytes,
        in_pt_bytes,
        out_pt_bytes,
        f0_bytes,
        &[],
        proof,
    )
}

// --- Per-Slot (t, K) Shamir Secret Sharing + Feldman Commitments + Proactive Resharing ---

/// Fallible version of [`shamir_split_feldman`] returning `None` when `threshold == 0`,
/// `peer_x_coords.len() < threshold`, or any evaluation coordinate in `peer_x_coords` is `0` or duplicated.
pub fn try_shamir_split_feldman(
    secret: Scalar384,
    threshold: usize,
    peer_x_coords: &[u8],
    rng: &mut impl CryptoRng,
) -> Option<FeldmanSubshares> {
    if threshold == 0 || peer_x_coords.len() < threshold {
        return None;
    }
    let mut seen = [false; 256];
    for &x in peer_x_coords {
        if x == 0 || seen[x as usize] {
            return None;
        }
        seen[x as usize] = true;
    }
    let mut coeffs = Vec::with_capacity(threshold);
    coeffs.push(secret);
    for _ in 1..threshold {
        coeffs.push(Scalar384::random_nonzero(rng));
    }

    let commit_pts: Vec<P384Point> = coeffs
        .iter()
        .map(|&c| P384Point::mul_basepoint(c))
        .collect();
    let commits = P384Point::batch_compress(&commit_pts);

    let mut shares = Vec::with_capacity(peer_x_coords.len());
    for &x_u8 in peer_x_coords {
        let x = Scalar384::from_u64(u64::from(x_u8));
        let mut y = Scalar384::ZERO;
        for &c in coeffs.iter().rev() {
            y = y.mul(x).add(c);
        }
        shares.push((x_u8, y));
    }
    for c in &mut coeffs {
        c.zeroize();
    }
    Some((shares, commits))
}

/// Split `secret` into `shares` for evaluation points $x \in \text{peer\_ids}$ ($x \ge 1$) with threshold $t \ge 1$,
/// returning `(peer_shares, feldman_commitment_points)` where `commits[m] = coeff[m] * G`.
///
/// # Panics
/// Panics if `threshold == 0`, `peer_x_coords.len() < threshold`, or `peer_x_coords` contains `0` or duplicates.
/// Prefer [`try_shamir_split_feldman`].
pub fn shamir_split_feldman(
    secret: Scalar384,
    threshold: usize,
    peer_x_coords: &[u8],
    rng: &mut impl CryptoRng,
) -> (Vec<(u8, Scalar384)>, Vec<P384PointBytes>) {
    try_shamir_split_feldman(secret, threshold, peer_x_coords, rng).expect(
        "threshold must be >= 1, peer_x_coords.len() >= threshold, and all Shamir x >= 1 unique",
    )
}

/// Evaluate pre-decompressed Feldman commitment points $\sum_{m=0}^{t-1} x^m F_m$ at small peer index $x \ge 1$.
#[inline]
pub(crate) fn eval_feldman_points(commit_pts: &[P384Point], x_u8: u8) -> Option<P384Point> {
    if commit_pts.is_empty() || x_u8 == 0 {
        return None;
    }
    let mut acc = P384Point::IDENTITY;
    for &pt in commit_pts.iter().rev() {
        acc = acc.mul_u8(x_u8).add(pt);
    }
    Some(acc)
}

/// Decompress a Feldman commitment vector enforcing canonical identity only on `commits[0]` and
/// valid non-identity P-384 points on `commits[1..]`.
pub(crate) fn decompress_feldman_commits(commits: &[P384PointBytes]) -> Option<Vec<P384Point>> {
    if commits.is_empty() {
        return None;
    }
    let mut pts = Vec::with_capacity(commits.len());
    pts.push(P384Point::decompress_feldman_commitment(&commits[0])?);
    for comp in &commits[1..] {
        pts.push(P384Point::decompress(comp)?);
    }
    Some(pts)
}

/// Evaluate the public Feldman commitment point $\sum_{m=0}^{t-1} x^m F_m$ at small peer index $x \ge 1$.
/// Allows canonical identity `P384PointBytes::ZERO` only for the constant term `commits[0]`
/// (e.g., secret `0` or a zero reshare additive part), while requiring all non-constant
/// commitments `commits[1..]` to be valid non-identity P-384 points so the polynomial's
/// effective threshold strictly matches `commits.len()`. Non-canonical `0x00`-prefixed
/// encodings and off-curve points are always rejected.
pub fn eval_feldman_point(commits: &[P384PointBytes], x_u8: u8) -> Option<P384Point> {
    if commits.is_empty() || x_u8 == 0 {
        return None;
    }
    let pts = decompress_feldman_commits(commits)?;
    eval_feldman_points(&pts, x_u8)
}

/// Verify that `share` for `x_u8` matches the dealer's public `feldman_commits`.
pub fn verify_feldman_share(x_u8: u8, share: Scalar384, commits: &[P384PointBytes]) -> bool {
    let Some(expected) = eval_feldman_point(commits, x_u8) else {
        return false;
    };
    P384Point::mul_basepoint(share) == expected
}

/// Verify a revealed unlock scalar $d$ directly against $F_0 = d \cdot G$.
pub fn verify_revealed_scalar(d: Scalar384, commit_zero: &P384PointBytes) -> bool {
    let Some(f0) = P384Point::decompress(commit_zero) else {
        return false;
    };
    P384Point::mul_basepoint(d) == f0
}

/// Compute the Lagrange coefficient $\lambda_i(0) = \prod_{j \neq i} \frac{-x_j}{x_i - x_j} \bmod n$.
/// Rejects `x_i == 0`, any `x_j == 0`, duplicate evaluation coordinates in `all_x`, or `x_i` absent from `all_x`.
pub fn lagrange_coeff_at_zero(x_i: u8, all_x: &[u8]) -> Option<Scalar384> {
    if x_i == 0 || all_x.is_empty() {
        return None;
    }
    let mut seen = [false; 256];
    let mut found_xi = false;
    for &x in all_x {
        if x == 0 || seen[x as usize] {
            return None;
        }
        seen[x as usize] = true;
        if x == x_i {
            found_xi = true;
        }
    }
    if !found_xi {
        return None;
    }
    let xi = Scalar384::from_u64(u64::from(x_i));
    let mut num = Scalar384::ONE;
    let mut den = Scalar384::ONE;
    for &x_j in all_x {
        if x_j == x_i {
            continue;
        }
        let xj = Scalar384::from_u64(u64::from(x_j));
        num = num.mul(xj.neg());
        let diff = xi.sub(xj);
        if diff.is_zero() {
            return None;
        }
        den = den.mul(diff);
    }
    Some(num.mul(den.invert()?))
}

/// Reconstruct secret $f(0)$ from $\ge t$ `(x, share)` pairs.
pub fn shamir_reconstruct(shares: &[(u8, Scalar384)]) -> Option<Scalar384> {
    if shares.is_empty() {
        return None;
    }
    let xs: Vec<u8> = shares.iter().map(|&(x, _)| x).collect();
    let mut acc = Scalar384::ZERO;
    for &(xi, yi) in shares {
        let lam = lagrange_coeff_at_zero(xi, &xs)?;
        acc = acc.add(lam.mul(yi));
    }
    Some(acc)
}

/// `(x, share)` sub-shares and corresponding Feldman polynomial commitments.
pub type FeldmanSubshares = (Vec<(u8, Scalar384)>, Vec<P384PointBytes>);

/// Pre-hoisted Lagrange variant of [`reshare_generate_subshares`] for batching across slots.
pub(crate) fn reshare_generate_subshares_with_lambda(
    lam: Scalar384,
    my_share: Scalar384,
    new_threshold: usize,
    target_xs: &[u8],
    rng: &mut impl CryptoRng,
) -> Option<FeldmanSubshares> {
    let mut additive_part = lam.mul(my_share);
    let out = try_shamir_split_feldman(additive_part, new_threshold, target_xs, rng);
    additive_part.zeroize();
    out
}

/// Desmedt-Jajodia Zero-Decryption Proactive Threshold Reduction:
/// Participant `my_x` (among `quorum_xs` of size $t_{\text{old}}$) converts its share `my_share`
/// of an offline player's secret into sub-shares of threshold $t_{\text{new}}$ for `target_xs`,
/// WITHOUT revealing or reconstructing the secret!
pub fn reshare_generate_subshares(
    my_x: u8,
    my_share: Scalar384,
    quorum_xs: &[u8],
    new_threshold: usize,
    target_xs: &[u8],
    rng: &mut impl CryptoRng,
) -> Option<FeldmanSubshares> {
    let lam = lagrange_coeff_at_zero(my_x, quorum_xs)?;
    reshare_generate_subshares_with_lambda(lam, my_share, new_threshold, target_xs, rng)
}

/// Verify a reshared sub-share using pre-hoisted `lam` and pre-decompressed commitment points.
pub(crate) fn verify_reshared_subshare_predecompressed(
    sender_x: u8,
    lam: Scalar384,
    orig_commit_pts: &[P384Point],
    sub_commit_pts: &[P384Point],
    receiver_x: u8,
    sub_share: Scalar384,
) -> bool {
    if sub_commit_pts.is_empty() || orig_commit_pts.is_empty() {
        return false;
    }
    let Some(orig_eval) = eval_feldman_points(orig_commit_pts, sender_x) else {
        return false;
    };
    if orig_eval.mul_scalar_vartime(lam) != sub_commit_pts[0] {
        return false;
    }
    let Some(expected_sub) = eval_feldman_points(sub_commit_pts, receiver_x) else {
        return false;
    };
    P384Point::mul_basepoint(sub_share) == expected_sub
}

/// Verify that a survivor `sender_x`'s reshared sub-share for `receiver_x` is consistent with
/// the offline player's ORIGINAL `orig_commits` (`sub_commits[0] == \lambda_sender * Eval(orig_commits, sender_x)`).
pub fn verify_reshared_subshare(
    sender_x: u8,
    quorum_xs: &[u8],
    orig_commits: &[P384PointBytes],
    sub_commits: &[P384PointBytes],
    receiver_x: u8,
    sub_share: Scalar384,
) -> bool {
    if sub_commits.is_empty() || orig_commits.is_empty() || quorum_xs.len() < orig_commits.len() {
        return false;
    }
    let Some(lam) = lagrange_coeff_at_zero(sender_x, quorum_xs) else {
        return false;
    };
    let (Some(orig_pts), Some(sub_pts)) = (
        decompress_feldman_commits(orig_commits),
        decompress_feldman_commits(sub_commits),
    ) else {
        return false;
    };
    verify_reshared_subshare_predecompressed(
        sender_x, lam, &orig_pts, &sub_pts, receiver_x, sub_share,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CombineReshareFailure {
    InvalidInput,
    ConstantTermMismatch,
    HigherTermCancellation,
}

pub(crate) fn combine_reshared_predecompressed(
    sub_shares: &[Scalar384],
    sub_commit_pts: &[Vec<P384Point>],
    orig_f0: P384Point,
    orig_commit_zero: P384PointBytes,
) -> Result<(Scalar384, Vec<P384PointBytes>), CombineReshareFailure> {
    if sub_shares.is_empty() || sub_shares.len() != sub_commit_pts.len() {
        return Err(CombineReshareFailure::InvalidInput);
    }
    let new_t = sub_commit_pts[0].len();
    if new_t == 0 || sub_commit_pts.iter().any(|v| v.len() != new_t) {
        return Err(CombineReshareFailure::InvalidInput);
    }
    let mut sum_f0 = P384Point::IDENTITY;
    for vec_c in sub_commit_pts {
        sum_f0 = sum_f0.add(vec_c[0]);
    }
    if sum_f0 != orig_f0 {
        return Err(CombineReshareFailure::ConstantTermMismatch);
    }
    let combined_share = sub_shares
        .iter()
        .fold(Scalar384::ZERO, |acc, &s| acc.add(s));
    let mut higher_sums = Vec::with_capacity(new_t.saturating_sub(1));
    for m in 1..new_t {
        let mut sum_pt = P384Point::IDENTITY;
        for vec_c in sub_commit_pts {
            sum_pt = sum_pt.add(vec_c[m]);
        }
        // Reject cancellation of any non-constant commitment to identity O, which would
        // publicly leak a zero coefficient and drop the effective threshold below `new_t`.
        if sum_pt.is_identity() {
            return Err(CombineReshareFailure::HigherTermCancellation);
        }
        higher_sums.push(sum_pt);
    }
    let mut combined_commits = Vec::with_capacity(new_t);
    combined_commits.push(orig_commit_zero);
    combined_commits.extend(P384Point::batch_compress(&higher_sums));
    Ok((combined_share, combined_commits))
}

pub(crate) fn combine_reshared_packages_detailed(
    sub_shares: &[Scalar384],
    sub_commit_vecs: &[Vec<P384PointBytes>],
    orig_commit_zero: P384PointBytes,
) -> Result<(Scalar384, Vec<P384PointBytes>), CombineReshareFailure> {
    if sub_shares.is_empty() || sub_shares.len() != sub_commit_vecs.len() {
        return Err(CombineReshareFailure::InvalidInput);
    }
    let orig_f0 = P384Point::decompress_feldman_commitment(&orig_commit_zero)
        .ok_or(CombineReshareFailure::InvalidInput)?;
    let mut sub_commit_pts = Vec::with_capacity(sub_commit_vecs.len());
    for vec_c in sub_commit_vecs {
        let pts = decompress_feldman_commits(vec_c).ok_or(CombineReshareFailure::InvalidInput)?;
        sub_commit_pts.push(pts);
    }
    combine_reshared_predecompressed(sub_shares, &sub_commit_pts, orig_f0, orig_commit_zero)
}

/// Sum verified sub-shares and sub-commitments across all `quorum_xs` to obtain the new
/// `(new_threshold, |target_xs|)` share and Feldman commitment vector for the unopened slot!
pub fn combine_reshared_packages(
    sub_shares: &[Scalar384],
    sub_commit_vecs: &[Vec<P384PointBytes>],
    orig_commit_zero: P384PointBytes,
) -> Option<(Scalar384, Vec<P384PointBytes>)> {
    combine_reshared_packages_detailed(sub_shares, sub_commit_vecs, orig_commit_zero).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ml_dsa87_and_ml_kem1024_roundtrip_and_context_binding() {
        let mut rng = rand::rng();
        let kp = MlDsa87Keypair::generate(&mut rng);
        assert_eq!(kp.public_key().as_bytes().len(), ML_DSA_87_PK_BYTES);

        let msg = b"Bakkai P2P FIPS 204 ML-DSA-87 quorum vote";
        let sig = kp.sign(msg);
        assert_eq!(sig.as_bytes().len(), ML_DSA_87_SIG_BYTES);
        assert!(ml_dsa87_verify(kp.public_key(), msg, &sig));
        assert!(!ml_dsa87_verify(kp.public_key(), b"tampered", &sig));
        assert!(!ml_dsa87_verify_with_context(
            kp.public_key(),
            msg,
            b"wrong-context",
            &sig
        ));

        let kem_kp = MlKem1024Keypair::generate(&mut rng);
        assert_eq!(kem_kp.encaps_key().as_bytes().len(), ML_KEM_1024_EK_BYTES);
        let aad = b"match:1|escrow|0->1";
        let secret_payload = b"per-slot Shamir shares";
        let env = pq_seal(kem_kp.encaps_key(), aad, secret_payload, &mut rng).unwrap();
        assert_eq!(env.kem_ciphertext.as_bytes().len(), ML_KEM_1024_CT_BYTES);
        let opened = pq_open(&kem_kp, aad, &env).unwrap();
        assert_eq!(opened, secret_payload);
        assert!(pq_open(&kem_kp, b"wrong-aad", &env).is_none());
    }

    #[test]
    fn p384_commutative_lock_and_zero_decryption_reshare() {
        let mut rng = rand::rng();
        let p52 = tile_point(52); // 5pr
        let k0 = Scalar384::random_nonzero(&mut rng);
        let k1 = Scalar384::random_nonzero(&mut rng);
        let d0 = k0.invert().unwrap();
        let d1 = k1.invert().unwrap();

        let c01 = p52.mul_scalar(k0).mul_scalar(k1);
        let c10 = p52.mul_scalar(k1).mul_scalar(k0);
        assert_eq!(c01, c10);

        let unlocked = c01.mul_scalar(d0).mul_scalar(d1);
        assert_eq!(lookup_tile_from_point(&unlocked), Some(52));

        // Split d0 into (3, 4) across peers x = [1, 2, 3, 4], drop peer x=1 and reshare to (2, 3) across [2, 3, 4]!
        let (shares_3of4, commits_3of4) = shamir_split_feldman(d0, 3, &[1, 2, 3, 4], &mut rng);
        for &(x, sh) in &shares_3of4 {
            assert!(verify_feldman_share(x, sh, &commits_3of4));
        }
        assert_ne!(shamir_reconstruct(&shares_3of4[1..3]).unwrap(), d0);
        assert_eq!(shamir_reconstruct(&shares_3of4[1..4]).unwrap(), d0);

        // Zero-decryption reshare from (3, 4) -> (2, 3) among survivors [2, 3, 4]
        let survivors = [2u8, 3, 4];
        let mut per_sender = Vec::new();
        for &(sx, ssh) in &shares_3of4[1..4] {
            let (subs, sub_c) =
                reshare_generate_subshares(sx, ssh, &survivors, 2, &survivors, &mut rng).unwrap();
            per_sender.push((sx, subs, sub_c));
        }

        let mut new_shares_2of3 = Vec::new();
        for (r_idx, &rx) in survivors.iter().enumerate() {
            let mut recv_subs = Vec::new();
            let mut recv_coms = Vec::new();
            for (sx, subs, sub_c) in &per_sender {
                let sub_val = subs[r_idx].1;
                assert!(verify_reshared_subshare(
                    *sx,
                    &survivors,
                    &commits_3of4,
                    sub_c,
                    rx,
                    sub_val
                ));
                recv_subs.push(sub_val);
                recv_coms.push(sub_c.clone());
            }
            let (new_sh, new_com) =
                combine_reshared_packages(&recv_subs, &recv_coms, commits_3of4[0]).unwrap();
            assert!(verify_feldman_share(rx, new_sh, &new_com));
            new_shares_2of3.push((rx, new_sh));
        }

        // Now even if peer x=2 ALSO drops, [3, 4] (only 2 survivors!) reconstruct d0!
        let rec_from_2 = shamir_reconstruct(&new_shares_2of3[1..3]).unwrap();
        assert_eq!(rec_from_2, d0);
    }

    #[test]
    fn deserialize_bounded_bytes_supports_json_cbor_and_non_self_describing_binary() {
        #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
        struct BoundedPacket {
            #[serde(
                default,
                serialize_with = "serialize_var_bytes",
                deserialize_with = "deserialize_bounded_bytes::<8, _>"
            )]
            payload: Vec<u8>,
        }

        let pkt = BoundedPacket {
            payload: vec![1, 2, 3, 4, 5],
        };

        // Human-readable JSON roundtrip.
        let json = serde_json::to_string(&pkt).unwrap();
        assert_eq!(json, r#"{"payload":[1,2,3,4,5]}"#);
        let from_json: BoundedPacket = serde_json::from_str(&json).unwrap();
        assert_eq!(from_json, pkt);

        // Oversized JSON payload rejected.
        assert!(
            serde_json::from_str::<BoundedPacket>(r#"{"payload":[0,1,2,3,4,5,6,7,8]}"#).is_err()
        );

        // Binary CBOR roundtrip.
        let mut cbor_buf = Vec::new();
        ciborium::into_writer(&pkt, &mut cbor_buf).unwrap();
        let from_cbor: BoundedPacket = ciborium::from_reader(cbor_buf.as_slice()).unwrap();
        assert_eq!(from_cbor, pkt);

        // Non-self-describing binary deserializer where `deserialize_any` fails unconditionally.
        struct NonSelfDescribingBytesDe<'a>(&'a [u8]);

        impl<'de> de::Deserializer<'de> for NonSelfDescribingBytesDe<'de> {
            type Error = de::value::Error;

            fn is_human_readable(&self) -> bool {
                false
            }

            fn deserialize_any<V: de::Visitor<'de>>(
                self,
                _visitor: V,
            ) -> Result<V::Value, Self::Error> {
                Err(de::Error::custom(
                    "non-self-describing binary codec does not support deserialize_any",
                ))
            }

            fn deserialize_byte_buf<V: de::Visitor<'de>>(
                self,
                visitor: V,
            ) -> Result<V::Value, Self::Error> {
                visitor.visit_byte_buf(self.0.to_vec())
            }

            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes option unit unit_struct newtype_struct seq tuple tuple_struct
                map struct enum identifier ignored_any
            }
        }

        let decoded =
            deserialize_bounded_bytes::<8, _>(NonSelfDescribingBytesDe(&[9, 8, 7, 6])).unwrap();
        assert_eq!(decoded, vec![9, 8, 7, 6]);
        assert!(deserialize_bounded_bytes::<8, _>(NonSelfDescribingBytesDe(&[0u8; 9])).is_err());
    }
}
