//! Pure-Rust `#![forbid(unsafe_code)]` Cryptographic Primitives for Server-less P2P Mahjong:
//! - RFC 8032 `Ed25519` signatures for quorum consensus & Steam-bound seat authentication
//! - Prime-order subgroup $\mathcal{G}_\ell$ over Twisted Edwards Curve25519 ($\ell = 2^{252} + 27742317777372353535851937790883648493$)
//!   with automatic 8-torsion annihilation $Q \mapsto (k \cdot 8^{-1} \bmod \ell) \cdot (8 Q)$
//! - Nothing-up-my-sleeve SHA-512 hash-to-curve tile generators $P_0, \dots, P_{135}$ with $O(1)$ reverse lookup
//! - Per-slot $(t, K)$ Shamir Secret Sharing + Feldman Verifiable Commitments
//! - Desmedt-Jajodia Zero-Decryption Proactive Threshold Reduction (e.g., `(3, 4) -> (2, 3)` on host disconnect)

use std::collections::HashMap;
use std::sync::OnceLock;

use rand::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha512};

const MASK51: u64 = (1u64 << 51) - 1;

/// Element of $GF(2^{255} - 19)$ in radix-$2^{51}$ (`[u64; 5]`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Fe25519([u64; 5]);

impl Fe25519 {
    pub const ZERO: Self = Self([0, 0, 0, 0, 0]);
    pub const ONE: Self = Self([1, 0, 0, 0, 0]);

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        Self([v & MASK51, v >> 51, 0, 0, 0])
    }

    pub fn from_bytes_canonical(bytes: &[u8; 32]) -> Option<Self> {
        if (bytes[31] >> 7) != 0 {
            return None;
        }
        let load64 = |o: usize| -> u64 {
            u64::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
                bytes[o + 4],
                bytes[o + 5],
                bytes[o + 6],
                bytes[o + 7],
            ])
        };
        let l0 = load64(0) & MASK51;
        let l1 = (load64(6) >> 3) & MASK51;
        let l2 = (load64(12) >> 6) & MASK51;
        let l3 = (load64(19) >> 1) & MASK51;
        let l4 = (load64(24) >> 12) & MASK51;
        let fe = Self([l0, l1, l2, l3, l4]);
        if &fe.to_bytes() != bytes {
            return None;
        }
        Some(fe)
    }

    pub fn to_bytes(self) -> [u8; 32] {
        let c = self.canonical_limbs();
        let mut s = [0u8; 32];
        let w0 = c[0] | (c[1] << 51);
        let w1 = (c[1] >> 13) | (c[2] << 38);
        let w2 = (c[2] >> 26) | (c[3] << 25);
        let w3 = (c[3] >> 39) | (c[4] << 12);
        s[0..8].copy_from_slice(&w0.to_le_bytes());
        s[8..16].copy_from_slice(&w1.to_le_bytes());
        s[16..24].copy_from_slice(&w2.to_le_bytes());
        s[24..32].copy_from_slice(&w3.to_le_bytes());
        s
    }

    #[inline]
    pub fn is_negative(self) -> bool {
        (self.to_bytes()[0] & 1) != 0
    }

    fn canonical_limbs(self) -> [u64; 5] {
        let mut l = self.0;
        for _ in 0..2 {
            let c0 = l[0] >> 51;
            l[0] &= MASK51;
            l[1] += c0;
            let c1 = l[1] >> 51;
            l[1] &= MASK51;
            l[2] += c1;
            let c2 = l[2] >> 51;
            l[2] &= MASK51;
            l[3] += c2;
            let c3 = l[3] >> 51;
            l[3] &= MASK51;
            l[4] += c3;
            let c4 = l[4] >> 51;
            l[4] &= MASK51;
            l[0] += c4 * 19;
        }
        // Branchless check `value >= 2^255 - 19`
        let mut c = (l[0] + 19) >> 51;
        c = (l[1] + c) >> 51;
        c = (l[2] + c) >> 51;
        c = (l[3] + c) >> 51;
        let q = (l[4] + c) >> 51;

        l[0] += 19 * q;
        let c0 = l[0] >> 51;
        l[0] &= MASK51;
        l[1] += c0;
        let c1 = l[1] >> 51;
        l[1] &= MASK51;
        l[2] += c1;
        let c2 = l[2] >> 51;
        l[2] &= MASK51;
        l[3] += c2;
        let c3 = l[3] >> 51;
        l[3] &= MASK51;
        l[4] = (l[4] + c3) & MASK51;
        l
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        let mut l = [
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ];
        let c0 = l[0] >> 51;
        l[0] &= MASK51;
        l[1] += c0;
        let c1 = l[1] >> 51;
        l[1] &= MASK51;
        l[2] += c1;
        let c2 = l[2] >> 51;
        l[2] &= MASK51;
        l[3] += c2;
        let c3 = l[3] >> 51;
        l[3] &= MASK51;
        l[4] += c3;
        let c4 = l[4] >> 51;
        l[4] &= MASK51;
        l[0] += c4 * 19;
        Self(l)
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        // Add `2 * p` per limb to prevent underflow: `2p = [2^52 - 38, 2^52 - 2, 2^52 - 2, 2^52 - 2, 2^52 - 2]`
        const TWO_P0: u64 = (1u64 << 52) - 38;
        const TWO_PN: u64 = (1u64 << 52) - 2;
        let r = rhs.canonical_limbs();
        Self([
            self.0[0] + TWO_P0 - r[0],
            self.0[1] + TWO_PN - r[1],
            self.0[2] + TWO_PN - r[2],
            self.0[3] + TWO_PN - r[3],
            self.0[4] + TWO_PN - r[4],
        ])
        .add(Self::ZERO)
    }

    #[inline]
    pub fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        let a0 = self.0[0] as u128;
        let a1 = self.0[1] as u128;
        let a2 = self.0[2] as u128;
        let a3 = self.0[3] as u128;
        let a4 = self.0[4] as u128;

        let b0 = rhs.0[0] as u128;
        let b1 = rhs.0[1] as u128;
        let b2 = rhs.0[2] as u128;
        let b3 = rhs.0[3] as u128;
        let b4 = rhs.0[4] as u128;

        let b1_19 = b1 * 19;
        let b2_19 = b2 * 19;
        let b3_19 = b3 * 19;
        let b4_19 = b4 * 19;

        let c0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
        let mut c1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
        let mut c2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
        let mut c3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
        let mut c4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        let mut l0 = (c0 as u64) & MASK51;
        c1 += c0 >> 51;
        let mut l1 = (c1 as u64) & MASK51;
        c2 += c1 >> 51;
        let l2 = (c2 as u64) & MASK51;
        c3 += c2 >> 51;
        let l3 = (c3 as u64) & MASK51;
        c4 += c3 >> 51;
        let l4 = (c4 as u64) & MASK51;
        let top = (c4 >> 51) as u64;

        l0 += top * 19;
        l1 += l0 >> 51;
        l0 &= MASK51;

        Self([l0, l1, l2, l3, l4])
    }

    #[inline]
    pub fn square(self) -> Self {
        self.mul(self)
    }

    pub fn pow_le_bits(self, exp: &[u64; 4]) -> Self {
        let mut res = Self::ONE;
        let mut base = self;
        for &word in exp {
            let mut w = word;
            for _ in 0..64 {
                if (w & 1) != 0 {
                    res = res.mul(base);
                }
                base = base.square();
                w >>= 1;
            }
        }
        res
    }

    /// Multiplicative inverse $a^{p - 2} \bmod p$ ($p - 2 = 2^{255} - 21$).
    pub fn invert(self) -> Self {
        let exp: [u64; 4] = [
            0xFFFF_FFFF_FFFF_FFEB,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0x7FFF_FFFF_FFFF_FFFF,
        ];
        self.pow_le_bits(&exp)
    }

    /// Square root of $u / v \bmod p$ using $(p + 3) / 8 = 2^{252} - 2$.
    pub fn sqrt_ratio(u: Self, v: Self) -> Option<Self> {
        let w = u.mul(v.invert());
        // (p + 3) / 8 = 2^252 - 2
        let exp_p3_8: [u64; 4] = [
            0xFFFF_FFFF_FFFF_FFFE,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0x0FFF_FFFF_FFFF_FFFF,
        ];
        let r = w.pow_le_bits(&exp_p3_8);
        let r2 = r.square();
        if r2 == w {
            return Some(r);
        }
        if r2 == w.neg() {
            return Some(r.mul(sqrt_m1()));
        }
        None
    }
}

impl PartialEq for Fe25519 {
    fn eq(&self, other: &Self) -> bool {
        self.to_bytes() == other.to_bytes()
    }
}
impl Eq for Fe25519 {}

fn sqrt_m1() -> Fe25519 {
    static SQRT_M1: OnceLock<Fe25519> = OnceLock::new();
    *SQRT_M1.get_or_init(|| {
        // (p - 1) / 4 = 2^253 - 5
        let exp: [u64; 4] = [
            0xFFFF_FFFF_FFFF_FFFB,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0x1FFF_FFFF_FFFF_FFFF,
        ];
        let i = Fe25519::from_u64(2).pow_le_bits(&exp);
        if i.is_negative() { i.neg() } else { i }
    })
}

fn edwards_d() -> Fe25519 {
    static D: OnceLock<Fe25519> = OnceLock::new();
    *D.get_or_init(|| {
        Fe25519::from_u64(121665)
            .neg()
            .mul(Fe25519::from_u64(121666).invert())
    })
}

/// Prime order $\ell = 2^{252} + 27742317777372353535851937790883648493$ in little-endian `u64` words.
const L_WORDS: [u64; 4] = {
    let low: u128 = 27742317777372353535851937790883648493_u128;
    [low as u64, (low >> 64) as u64, 0, 1u64 << 60]
};

#[inline]
fn cmp_u256(a: &[u64; 4], b: &[u64; 4]) -> std::cmp::Ordering {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    std::cmp::Ordering::Equal
}

#[inline]
fn sub_u256(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], bool) {
    let mut out = [0u64; 4];
    let mut borrow = 0u64;
    for i in 0..4 {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = u64::from(b1 || b2);
    }
    (out, borrow != 0)
}

#[inline]
fn add_u256(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], bool) {
    let mut out = [0u64; 4];
    let mut carry = 0u64;
    for i in 0..4 {
        let (s1, c1) = a[i].overflowing_add(b[i]);
        let (s2, c2) = s1.overflowing_add(carry);
        out[i] = s2;
        carry = u64::from(c1 || c2);
    }
    (out, carry != 0)
}

/// Exact reduction of a 512-bit little-endian integer modulo $\ell$.
fn mod_l_512(wide: &[u64; 8]) -> [u64; 4] {
    let mut rem = [0u64; 4];
    for bit_idx in (0..512).rev() {
        let bit = (wide[bit_idx / 64] >> (bit_idx % 64)) & 1;
        rem[3] = (rem[3] << 1) | (rem[2] >> 63);
        rem[2] = (rem[2] << 1) | (rem[1] >> 63);
        rem[1] = (rem[1] << 1) | (rem[0] >> 63);
        rem[0] = (rem[0] << 1) | bit;
        if cmp_u256(&rem, &L_WORDS) != std::cmp::Ordering::Less {
            rem = sub_u256(&rem, &L_WORDS).0;
        }
    }
    rem
}

/// Scalar element of the prime field $\mathbb{Z}_\ell$.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize)]
pub struct Scalar25519([u64; 4]);

impl<'de> Deserialize<'de> for Scalar25519 {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let words = <[u64; 4]>::deserialize(deserializer)?;
        if cmp_u256(&words, &L_WORDS) != std::cmp::Ordering::Less {
            return Err(serde::de::Error::custom(
                "Scalar25519 value must be strictly less than group order l",
            ));
        }
        Ok(Self(words))
    }
}

impl Scalar25519 {
    pub const ZERO: Self = Self([0, 0, 0, 0]);
    pub const ONE: Self = Self([1, 0, 0, 0]);

    pub fn from_u64(v: u64) -> Self {
        Self([v, 0, 0, 0])
    }

    pub fn is_zero(self) -> bool {
        self.0 == [0, 0, 0, 0]
    }

    pub fn from_bytes_canonical(bytes: &[u8; 32]) -> Option<Self> {
        let mut w = [0u64; 4];
        for i in 0..4 {
            let o = i * 8;
            w[i] = u64::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
                bytes[o + 4],
                bytes[o + 5],
                bytes[o + 6],
                bytes[o + 7],
            ]);
        }
        if cmp_u256(&w, &L_WORDS) != std::cmp::Ordering::Less {
            return None;
        }
        Some(Self(w))
    }

    pub fn from_bytes_mod_order_wide(bytes: &[u8; 64]) -> Self {
        let mut wide = [0u64; 8];
        for i in 0..8 {
            let o = i * 8;
            wide[i] = u64::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
                bytes[o + 4],
                bytes[o + 5],
                bytes[o + 6],
                bytes[o + 7],
            ]);
        }
        Self(mod_l_512(&wide))
    }

    /// Sample a uniform non-zero scalar $k \in \mathbb{Z}_\ell^\times$.
    pub fn random_nonzero(rng: &mut impl Rng) -> Self {
        loop {
            let mut buf = [0u8; 64];
            rng.fill_bytes(&mut buf);
            let s = Self::from_bytes_mod_order_wide(&buf);
            if !s.is_zero() {
                return s;
            }
        }
    }

    pub fn to_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[i * 8..i * 8 + 8].copy_from_slice(&self.0[i].to_le_bytes());
        }
        out
    }

    pub fn add(self, rhs: Self) -> Self {
        let (sum, carry) = add_u256(&self.0, &rhs.0);
        if carry || cmp_u256(&sum, &L_WORDS) != std::cmp::Ordering::Less {
            Self(sub_u256(&sum, &L_WORDS).0)
        } else {
            Self(sum)
        }
    }

    pub fn sub(self, rhs: Self) -> Self {
        if cmp_u256(&self.0, &rhs.0) != std::cmp::Ordering::Less {
            Self(sub_u256(&self.0, &rhs.0).0)
        } else {
            let diff = sub_u256(&L_WORDS, &rhs.0).0;
            Self(add_u256(&self.0, &diff).0)
        }
    }

    pub fn neg(self) -> Self {
        if self.is_zero() {
            Self::ZERO
        } else {
            Self(sub_u256(&L_WORDS, &self.0).0)
        }
    }

    pub fn mul(self, rhs: Self) -> Self {
        let mut wide = [0u64; 8];
        for i in 0..4 {
            let mut carry = 0u128;
            for j in 0..4 {
                let prod = (self.0[i] as u128) * (rhs.0[j] as u128)
                    + (wide[i + j] as u128)
                    + carry;
                wide[i + j] = prod as u64;
                carry = prod >> 64;
            }
            wide[i + 4] += carry as u64;
        }
        Self(mod_l_512(&wide))
    }

    /// Multiplicative inverse $k^{\ell - 2} \bmod \ell$.
    pub fn invert(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        let exp = sub_u256(&L_WORDS, &[2, 0, 0, 0]).0;
        let mut res = Self::ONE;
        let mut base = self;
        for &word in &exp {
            let mut w = word;
            for _ in 0..64 {
                if (w & 1) != 0 {
                    res = res.mul(base);
                }
                base = base.mul(base);
                w >>= 1;
            }
        }
        Some(res)
    }
}

fn inv8_mod_l() -> Scalar25519 {
    static INV8: OnceLock<Scalar25519> = OnceLock::new();
    *INV8.get_or_init(|| Scalar25519::from_u64(8).invert().expect("8 invertible mod l"))
}

/// Extended Twisted Edwards point $(X : Y : Z : T)$ on $-x^2 + y^2 = 1 + d x^2 y^2$.
#[derive(Clone, Copy, Debug)]
pub struct EdwardsPoint {
    x: Fe25519,
    y: Fe25519,
    z: Fe25519,
    t: Fe25519,
}

impl EdwardsPoint {
    pub const IDENTITY: Self = Self {
        x: Fe25519::ZERO,
        y: Fe25519::ONE,
        z: Fe25519::ONE,
        t: Fe25519::ZERO,
    };

    pub fn basepoint() -> Self {
        static B: OnceLock<EdwardsPoint> = OnceLock::new();
        *B.get_or_init(|| {
            let y = Fe25519::from_u64(4).mul(Fe25519::from_u64(5).invert());
            let bytes = y.to_bytes();
            Self::decompress(&bytes).expect("RFC 8032 basepoint valid")
        })
    }

    pub fn compress(self) -> [u8; 32] {
        let z_inv = self.z.invert();
        let x = self.x.mul(z_inv);
        let y = self.y.mul(z_inv);
        let mut out = y.to_bytes();
        if x.is_negative() {
            out[31] |= 0x80;
        }
        out
    }

    pub fn decompress(bytes: &[u8; 32]) -> Option<Self> {
        let sign = (bytes[31] >> 7) & 1;
        let mut y_bytes = *bytes;
        y_bytes[31] &= 0x7F;
        let y = Fe25519::from_bytes_canonical(&y_bytes)?;
        let y2 = y.square();
        let u = y2.sub(Fe25519::ONE);
        let v = edwards_d().mul(y2).add(Fe25519::ONE);
        let mut x = Fe25519::sqrt_ratio(u, v)?;
        if x == Fe25519::ZERO && sign == 1 {
            return None;
        }
        if u8::from(x.is_negative()) != sign {
            x = x.neg();
        }
        let t = x.mul(y);
        Some(Self {
            x,
            y,
            z: Fe25519::ONE,
            t,
        })
    }

    /// Unified extended Twisted Edwards addition (RFC 8032 Section 5.1.4).
    pub fn add(self, rhs: Self) -> Self {
        let a = self.y.sub(self.x).mul(rhs.y.sub(rhs.x));
        let b = self.y.add(self.x).mul(rhs.y.add(rhs.x));
        let two_d = edwards_d().add(edwards_d());
        let c = self.t.mul(two_d).mul(rhs.t);
        let d = self.z.add(self.z).mul(rhs.z);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    #[inline]
    pub fn double(self) -> Self {
        self.add(self)
    }

    #[inline]
    pub fn mul_by_cofactor(self) -> Self {
        self.double().double().double()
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

    pub fn mul_bits_le(self, bits_le: &[u8; 32]) -> Self {
        let mut res = Self::IDENTITY;
        let mut base = self;
        for &byte in bits_le {
            let mut b = byte;
            for _ in 0..8 {
                if (b & 1) != 0 {
                    res = res.add(base);
                }
                base = base.double();
                b >>= 1;
            }
        }
        res
    }

    pub fn mul_scalar(self, s: Scalar25519) -> Self {
        self.mul_bits_le(&s.to_bytes())
    }

    /// Cofactor-annihilating prime-order subgroup scalar multiplication:
    /// $(s \cdot 8^{-1} \bmod \ell) \cdot (8 P) \in \mathcal{G}_\ell$.
    /// Completely destroys any injected 8-torsion subgroup component in 3 doublings!
    #[inline]
    pub fn mul_prime_subgroup(self, s: Scalar25519) -> Self {
        let adjusted = s.mul(inv8_mod_l());
        self.mul_by_cofactor().mul_scalar(adjusted)
    }
}

impl PartialEq for EdwardsPoint {
    fn eq(&self, other: &Self) -> bool {
        self.x.mul(other.z) == other.x.mul(self.z)
            && self.y.mul(other.z) == other.y.mul(self.z)
    }
}
impl Eq for EdwardsPoint {}

// --- RFC 8032 Ed25519 Signatures ---

#[derive(Clone, Debug)]
pub struct Ed25519Keypair {
    seed: [u8; 32],
    scalar_bytes: [u8; 32],
    prefix: [u8; 32],
    public_key: [u8; 32],
}

impl Ed25519Keypair {
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let digest = Sha512::digest(seed);
        let mut scalar_bytes = [0u8; 32];
        let mut prefix = [0u8; 32];
        scalar_bytes.copy_from_slice(&digest[0..32]);
        prefix.copy_from_slice(&digest[32..64]);
        scalar_bytes[0] &= 248;
        scalar_bytes[31] &= 127;
        scalar_bytes[31] |= 64;
        let public_key = EdwardsPoint::basepoint().mul_bits_le(&scalar_bytes).compress();
        Self {
            seed,
            scalar_bytes,
            prefix,
            public_key,
        }
    }

    pub fn generate(rng: &mut impl Rng) -> Self {
        let mut seed = [0u8; 32];
        rng.fill_bytes(&mut seed);
        Self::from_seed(seed)
    }

    #[inline]
    pub const fn public_key(&self) -> [u8; 32] {
        self.public_key
    }

    #[inline]
    pub const fn seed(&self) -> [u8; 32] {
        self.seed
    }

    pub fn sign(&self, message: &[u8]) -> [u8; 64] {
        let mut h_r = Sha512::new();
        h_r.update(self.prefix);
        h_r.update(message);
        let r_wide: [u8; 64] = h_r.finalize().into();
        let r = Scalar25519::from_bytes_mod_order_wide(&r_wide);
        let big_r = EdwardsPoint::basepoint().mul_scalar(r).compress();

        let mut h_k = Sha512::new();
        h_k.update(big_r);
        h_k.update(self.public_key);
        h_k.update(message);
        let k_wide: [u8; 64] = h_k.finalize().into();
        let k = Scalar25519::from_bytes_mod_order_wide(&k_wide);

        let mut s_wide = [0u8; 64];
        s_wide[0..32].copy_from_slice(&self.scalar_bytes);
        let a = Scalar25519::from_bytes_mod_order_wide(&s_wide);
        let s = r.add(k.mul(a));

        let mut sig = [0u8; 64];
        sig[0..32].copy_from_slice(&big_r);
        sig[32..64].copy_from_slice(&s.to_bytes());
        sig
    }
}

/// Cofactored RFC 8032 Ed25519 signature verification: $8 [S] B == 8 R + 8 [k] A$.
pub fn ed25519_verify(public_key: &[u8; 32], message: &[u8], signature: &[u8; 64]) -> bool {
    let mut r_bytes = [0u8; 32];
    let mut s_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&signature[0..32]);
    s_bytes.copy_from_slice(&signature[32..64]);

    let Some(s) = Scalar25519::from_bytes_canonical(&s_bytes) else {
        return false;
    };
    let Some(big_a) = EdwardsPoint::decompress(public_key) else {
        return false;
    };
    let Some(big_r) = EdwardsPoint::decompress(&r_bytes) else {
        return false;
    };
    // Reject small-order / identity public keys and R points to prevent trivial cofactor forgery
    // (where 8*A = O and 8*R = O would otherwise accept S = 0 on any message).
    if big_a.mul_by_cofactor() == EdwardsPoint::IDENTITY
        || big_r.mul_by_cofactor() == EdwardsPoint::IDENTITY
    {
        return false;
    }

    let mut h_k = Sha512::new();
    h_k.update(r_bytes);
    h_k.update(public_key);
    h_k.update(message);
    let k_wide: [u8; 64] = h_k.finalize().into();
    let k = Scalar25519::from_bytes_mod_order_wide(&k_wide);

    let lhs = EdwardsPoint::basepoint().mul_scalar(s).mul_by_cofactor();
    let rhs = big_r.add(big_a.mul_scalar(k)).mul_by_cofactor();
    lhs == rhs
}

// --- Nothing-Up-My-Sleeve Tile Basis in Prime Subgroup G_l ---

struct TileBasisTable {
    points: [EdwardsPoint; 136],
    compressed: [[u8; 32]; 136],
    reverse: HashMap<[u8; 32], u8>,
}

fn tile_basis() -> &'static TileBasisTable {
    static TABLE: OnceLock<TileBasisTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut points = [EdwardsPoint::IDENTITY; 136];
        let mut compressed = [[0u8; 32]; 136];
        let mut reverse = HashMap::with_capacity(136);
        for tid in 0..136u8 {
            let mut ctr = 0u32;
            let pt = loop {
                let mut h = Sha512::new();
                h.update(b"Bakkai-Mahjong-Tile-v1:");
                h.update([tid]);
                h.update(ctr.to_le_bytes());
                let digest = h.finalize();
                let mut cand = [0u8; 32];
                cand.copy_from_slice(&digest[0..32]);
                cand[31] &= 0x7F;
                if let Some(raw_pt) = EdwardsPoint::decompress(&cand) {
                    let prime_pt = raw_pt.mul_by_cofactor();
                    if prime_pt != EdwardsPoint::IDENTITY {
                        break prime_pt;
                    }
                }
                ctr += 1;
            };
            let comp = pt.compress();
            points[tid as usize] = pt;
            compressed[tid as usize] = comp;
            reverse.insert(comp, tid);
        }
        TileBasisTable {
            points,
            compressed,
            reverse,
        }
    })
}

#[inline]
pub fn tile_point(tid: u8) -> EdwardsPoint {
    tile_basis().points[tid as usize]
}

#[inline]
pub fn tile_point_bytes(tid: u8) -> [u8; 32] {
    tile_basis().compressed[tid as usize]
}

#[inline]
pub fn is_valid_tile_for_players(tid: u8, num_players: u8) -> bool {
    tid < 136 && !(num_players == 3 && (4..32).contains(&tid))
}

pub fn lookup_tile_from_point(pt: &EdwardsPoint) -> Option<u8> {
    let clean = pt.mul_prime_subgroup(Scalar25519::ONE);
    tile_basis().reverse.get(&clean.compress()).copied()
}

/// Non-interactive Chaum-Pedersen / 2-witness Sigma DLEQ proof (`96 B`) for Shuffle Stage B.
///
/// Proves in zero knowledge that `owner_seat` knows `(d_slot, inv_common)` such that:
/// 1. `d_slot * B == F_{owner, slot, 0}` (binds the Feldman-escrowed unlock scalar)
/// 2. `inv_common * Q_common == B` (binds the peer's single per-kyoku `common_lock` across all slots)
/// 3. `d_slot * out_pt == inv_common * in_pt` (proves `out_pt = (slot_lock / common_lock) * in_pt`)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageBDleqProof {
    pub challenge: [u8; 32],
    pub resp_d: [u8; 32],
    pub resp_u: [u8; 32],
}

fn dleq_challenge(
    owner_seat: u8,
    slot: u16,
    q_common: &[u8; 32],
    in_pt: &[u8; 32],
    out_pt: &[u8; 32],
    f0: &[u8; 32],
    a1: &[u8; 32],
    a2: &[u8; 32],
    a3: &[u8; 32],
) -> Scalar25519 {
    let mut h = Sha512::new();
    h.update(b"Bakkai-P2P-StageB-DLEQ-v1:");
    h.update([owner_seat]);
    h.update(slot.to_le_bytes());
    h.update(q_common);
    h.update(in_pt);
    h.update(out_pt);
    h.update(f0);
    h.update(a1);
    h.update(a2);
    h.update(a3);
    let digest: [u8; 64] = h.finalize().into();
    Scalar25519::from_bytes_mod_order_wide(&digest)
}

/// Generate a Stage B DLEQ proof binding `in_pt -> out_pt` to `F_0 = d_slot * B` and `Q_common = common_lock * B`.
pub fn stage_b_dleq_prove(
    owner_seat: u8,
    slot: u16,
    d_slot: Scalar25519,
    inv_common: Scalar25519,
    q_common: EdwardsPoint,
    in_pt: EdwardsPoint,
    out_pt: EdwardsPoint,
    f0_bytes: &[u8; 32],
    rng: &mut impl Rng,
) -> StageBDleqProof {
    let g = EdwardsPoint::basepoint();
    let r_d = Scalar25519::random_nonzero(rng);
    let r_u = Scalar25519::random_nonzero(rng);

    let a1 = g.mul_scalar(r_d).compress();
    let a2 = q_common.mul_prime_subgroup(r_u).compress();
    let a3 = out_pt
        .mul_prime_subgroup(r_d)
        .add(in_pt.mul_prime_subgroup(r_u.neg()))
        .compress();

    let q_bytes = q_common.compress();
    let in_bytes = in_pt.compress();
    let out_bytes = out_pt.compress();
    let c = dleq_challenge(
        owner_seat, slot, &q_bytes, &in_bytes, &out_bytes, f0_bytes, &a1, &a2, &a3,
    );
    let s_d = r_d.add(c.mul(d_slot));
    let s_u = r_u.add(c.mul(inv_common));
    StageBDleqProof {
        challenge: c.to_bytes(),
        resp_d: s_d.to_bytes(),
        resp_u: s_u.to_bytes(),
    }
}

/// Verify a Stage B DLEQ proof binding `in_pt -> out_pt` to `F_0` and `Q_common`.
#[allow(clippy::too_many_arguments)]
pub fn stage_b_dleq_verify(
    owner_seat: u8,
    slot: u16,
    q_common_bytes: &[u8; 32],
    in_pt_bytes: &[u8; 32],
    out_pt_bytes: &[u8; 32],
    f0_bytes: &[u8; 32],
    proof: &StageBDleqProof,
) -> bool {
    let (Some(c), Some(s_d), Some(s_u)) = (
        Scalar25519::from_bytes_canonical(&proof.challenge),
        Scalar25519::from_bytes_canonical(&proof.resp_d),
        Scalar25519::from_bytes_canonical(&proof.resp_u),
    ) else {
        return false;
    };
    let (Some(q_raw), Some(in_raw), Some(out_raw), Some(f0_raw)) = (
        EdwardsPoint::decompress(q_common_bytes),
        EdwardsPoint::decompress(in_pt_bytes),
        EdwardsPoint::decompress(out_pt_bytes),
        EdwardsPoint::decompress(f0_bytes),
    ) else {
        return false;
    };
    let q_pt = q_raw.mul_prime_subgroup(Scalar25519::ONE);
    let in_pt = in_raw.mul_prime_subgroup(Scalar25519::ONE);
    let out_pt = out_raw.mul_prime_subgroup(Scalar25519::ONE);
    let f0_pt = f0_raw.mul_prime_subgroup(Scalar25519::ONE);
    if q_pt == EdwardsPoint::IDENTITY
        || in_pt == EdwardsPoint::IDENTITY
        || out_pt == EdwardsPoint::IDENTITY
        || f0_pt == EdwardsPoint::IDENTITY
    {
        return false;
    }

    let g = EdwardsPoint::basepoint();
    let neg_c = c.neg();
    let a1 = g.mul_scalar(s_d).add(f0_pt.mul_prime_subgroup(neg_c)).compress();
    let a2 = q_pt
        .mul_prime_subgroup(s_u)
        .add(g.mul_scalar(neg_c))
        .compress();
    let a3 = out_pt
        .mul_prime_subgroup(s_d)
        .add(in_pt.mul_prime_subgroup(s_u.neg()))
        .compress();

    let q_clean = q_pt.compress();
    let in_clean = in_pt.compress();
    let out_clean = out_pt.compress();
    let f0_clean = f0_pt.compress();
    if q_clean != *q_common_bytes
        || in_clean != *in_pt_bytes
        || out_clean != *out_pt_bytes
        || f0_clean != *f0_bytes
    {
        return false;
    }
    let expected_c = dleq_challenge(
        owner_seat,
        slot,
        &q_clean,
        &in_clean,
        &out_clean,
        &f0_clean,
        &a1,
        &a2,
        &a3,
    );
    expected_c == c
}

// --- Per-Slot (t, K) Shamir Secret Sharing + Feldman Commitments + Proactive Resharing ---

/// Split `secret` into `shares` for evaluation points $x \in \text{peer\_ids}$ ($x \ge 1$) with threshold $t \ge 1$,
/// returning `(peer_shares, feldman_commitment_points)` where `commits[m] = coeff[m] * B`.
pub fn shamir_split_feldman(
    secret: Scalar25519,
    threshold: usize,
    peer_x_coords: &[u8],
    rng: &mut impl Rng,
) -> (Vec<(u8, Scalar25519)>, Vec<[u8; 32]>) {
    assert!(threshold >= 1, "threshold must be >= 1");
    let mut coeffs = Vec::with_capacity(threshold);
    coeffs.push(secret);
    for _ in 1..threshold {
        coeffs.push(Scalar25519::random_nonzero(rng));
    }

    let g = EdwardsPoint::basepoint();
    let commits: Vec<[u8; 32]> = coeffs.iter().map(|&c| g.mul_scalar(c).compress()).collect();

    let mut shares = Vec::with_capacity(peer_x_coords.len());
    for &x_u8 in peer_x_coords {
        assert!(x_u8 >= 1, "Shamir evaluation x must be >= 1");
        let x = Scalar25519::from_u64(u64::from(x_u8));
        let mut y = Scalar25519::ZERO;
        for &c in coeffs.iter().rev() {
            y = y.mul(x).add(c);
        }
        shares.push((x_u8, y));
    }
    (shares, commits)
}

/// Evaluate the public Feldman commitment point $\sum_{m=0}^{t-1} x^m F_m$ at small peer index $x \ge 1$.
pub fn eval_feldman_point(commits: &[[u8; 32]], x_u8: u8) -> Option<EdwardsPoint> {
    if commits.is_empty() || x_u8 == 0 {
        return None;
    }
    let mut acc = EdwardsPoint::IDENTITY;
    for comp in commits.iter().rev() {
        let pt = EdwardsPoint::decompress(comp)?;
        acc = acc.mul_u8(x_u8).add(pt);
    }
    Some(acc)
}

/// Verify that `share` for `x_u8` matches the dealer's public `feldman_commits` (cofactor-cleared).
pub fn verify_feldman_share(x_u8: u8, share: Scalar25519, commits: &[[u8; 32]]) -> bool {
    let Some(expected) = eval_feldman_point(commits, x_u8) else {
        return false;
    };
    let actual = EdwardsPoint::basepoint().mul_scalar(share);
    actual.mul_by_cofactor() == expected.mul_by_cofactor()
}

/// Verify a revealed unlock scalar $d$ directly against $F_0 = d \cdot B$.
pub fn verify_revealed_scalar(d: Scalar25519, commit_zero: &[u8; 32]) -> bool {
    let Some(f0) = EdwardsPoint::decompress(commit_zero) else {
        return false;
    };
    EdwardsPoint::basepoint().mul_scalar(d).mul_by_cofactor() == f0.mul_by_cofactor()
}

/// Compute the Lagrange coefficient $\lambda_i(0) = \prod_{j \neq i} \frac{-x_j}{x_i - x_j} \bmod \ell$.
/// Rejects `x_i == 0`, any `x_j == 0`, duplicate evaluation coordinates in `all_x`, or `x_i` absent from `all_x`.
pub fn lagrange_coeff_at_zero(x_i: u8, all_x: &[u8]) -> Option<Scalar25519> {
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
    let xi = Scalar25519::from_u64(u64::from(x_i));
    let mut num = Scalar25519::ONE;
    let mut den = Scalar25519::ONE;
    for &x_j in all_x {
        if x_j == x_i {
            continue;
        }
        let xj = Scalar25519::from_u64(u64::from(x_j));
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
pub fn shamir_reconstruct(shares: &[(u8, Scalar25519)]) -> Option<Scalar25519> {
    if shares.is_empty() {
        return None;
    }
    let xs: Vec<u8> = shares.iter().map(|&(x, _)| x).collect();
    let mut acc = Scalar25519::ZERO;
    for &(xi, yi) in shares {
        let lam = lagrange_coeff_at_zero(xi, &xs)?;
        acc = acc.add(lam.mul(yi));
    }
    Some(acc)
}

/// Desmedt-Jajodia Zero-Decryption Proactive Threshold Reduction:
/// Participant `my_x` (among `quorum_xs` of size $t_{\text{old}}$) converts its share `my_share`
/// of an offline player's secret into sub-shares of threshold $t_{\text{new}}$ for `target_xs`,
/// WITHOUT revealing or reconstructing the secret!
pub fn reshare_generate_subshares(
    my_x: u8,
    my_share: Scalar25519,
    quorum_xs: &[u8],
    new_threshold: usize,
    target_xs: &[u8],
    rng: &mut impl Rng,
) -> Option<(Vec<(u8, Scalar25519)>, Vec<[u8; 32]>)> {
    let lam = lagrange_coeff_at_zero(my_x, quorum_xs)?;
    let additive_part = lam.mul(my_share);
    Some(shamir_split_feldman(
        additive_part,
        new_threshold,
        target_xs,
        rng,
    ))
}

/// Verify that a survivor `sender_x`'s reshared sub-share for `receiver_x` is consistent with
/// the offline player's ORIGINAL `orig_commits` (`sub_commits[0] == \lambda_sender * Eval(orig_commits, sender_x)`).
pub fn verify_reshared_subshare(
    sender_x: u8,
    quorum_xs: &[u8],
    orig_commits: &[[u8; 32]],
    sub_commits: &[[u8; 32]],
    receiver_x: u8,
    sub_share: Scalar25519,
) -> bool {
    if sub_commits.is_empty() {
        return false;
    }
    let Some(lam) = lagrange_coeff_at_zero(sender_x, quorum_xs) else {
        return false;
    };
    let Some(orig_eval) = eval_feldman_point(orig_commits, sender_x) else {
        return false;
    };
    let Some(sub_f0) = EdwardsPoint::decompress(&sub_commits[0]) else {
        return false;
    };
    if orig_eval.mul_scalar(lam).mul_by_cofactor() != sub_f0.mul_by_cofactor() {
        return false;
    }
    verify_feldman_share(receiver_x, sub_share, sub_commits)
}

/// Sum verified sub-shares and sub-commitments across all `quorum_xs` to obtain the new
/// `(new_threshold, |target_xs|)` share and Feldman commitment vector for the unopened slot!
pub fn combine_reshared_packages(
    sub_shares: &[Scalar25519],
    sub_commit_vecs: &[Vec<[u8; 32]>],
    orig_commit_zero: [u8; 32],
) -> Option<(Scalar25519, Vec<[u8; 32]>)> {
    if sub_shares.is_empty() || sub_shares.len() != sub_commit_vecs.len() {
        return None;
    }
    let new_t = sub_commit_vecs[0].len();
    if new_t == 0 || sub_commit_vecs.iter().any(|v| v.len() != new_t) {
        return None;
    }
    // Verify that the sum of constant-term sub-commitments reproduces `orig_commit_zero`
    // in the prime-order subgroup (prevents partial/forged quorum bundles from forging `F_0`).
    let orig_f0 = EdwardsPoint::decompress(&orig_commit_zero)?;
    let mut sum_f0 = EdwardsPoint::IDENTITY;
    for vec_c in sub_commit_vecs {
        let pt0 = EdwardsPoint::decompress(&vec_c[0])?;
        sum_f0 = sum_f0.add(pt0);
    }
    if sum_f0.mul_by_cofactor() != orig_f0.mul_by_cofactor() {
        return None;
    }
    let combined_share = sub_shares
        .iter()
        .fold(Scalar25519::ZERO, |acc, &s| acc.add(s));
    let mut combined_commits = Vec::with_capacity(new_t);
    combined_commits.push(orig_commit_zero);
    for m in 1..new_t {
        let mut sum_pt = EdwardsPoint::IDENTITY;
        for vec_c in sub_commit_vecs {
            let pt = EdwardsPoint::decompress(&vec_c[m])?;
            sum_pt = sum_pt.add(pt);
        }
        combined_commits.push(sum_pt.compress());
    }
    Some((combined_share, combined_commits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc8032_basepoint_and_test_vectors_match_exactly() {
        // RFC 8032 Section 5.1 basepoint encoding
        let b_hex = hex::encode(EdwardsPoint::basepoint().compress());
        assert_eq!(
            b_hex,
            "5866666666666666666666666666666666666666666666666666666666666666"
        );

        // RFC 8032 Section 7.1 TEST 1 (empty message)
        let sk1: [u8; 32] = hex::decode(
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        )
        .unwrap()
        .try_into()
        .unwrap();
        let kp1 = Ed25519Keypair::from_seed(sk1);
        assert_eq!(
            hex::encode(kp1.public_key()),
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
        );
        let sig1 = kp1.sign(b"");
        assert_eq!(
            hex::encode(sig1),
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        );
        assert!(ed25519_verify(&kp1.public_key(), b"", &sig1));
        assert!(!ed25519_verify(&kp1.public_key(), b"tamper", &sig1));
    }

    #[test]
    fn commutative_lock_torsion_annihilation_and_zero_decryption_reshare() {
        let mut rng = rand::rng();
        let p52 = tile_point(52); // 5pr
        let k0 = Scalar25519::random_nonzero(&mut rng);
        let k1 = Scalar25519::random_nonzero(&mut rng);
        let d0 = k0.invert().unwrap();
        let d1 = k1.invert().unwrap();

        let c01 = p52.mul_prime_subgroup(k0).mul_prime_subgroup(k1);
        let c10 = p52.mul_prime_subgroup(k1).mul_prime_subgroup(k0);
        assert_eq!(c01, c10);

        let unlocked = c01.mul_prime_subgroup(d0).mul_prime_subgroup(d1);
        assert_eq!(lookup_tile_from_point(&unlocked), Some(52));

        // Split d0 into (3, 4) across peers x = [1, 2, 3, 4], then drop peer x=1 and reshare to (2, 3) across [2, 3, 4]!
        let (shares_3of4, commits_3of4) = shamir_split_feldman(d0, 3, &[1, 2, 3, 4], &mut rng);
        for &(x, sh) in &shares_3of4 {
            assert!(verify_feldman_share(x, sh, &commits_3of4));
        }
        // Any 2 shares CANNOT reconstruct d0
        assert_ne!(shamir_reconstruct(&shares_3of4[1..3]).unwrap(), d0);
        // 3 shares CAN reconstruct d0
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
}
