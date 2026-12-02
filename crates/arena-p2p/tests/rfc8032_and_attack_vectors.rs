//! RFC 8032 Section 7.1 Ed25519 test vectors (TEST 1, TEST 2, TEST 3, TEST 1024, TEST SHA(abc))
//! and known Curve25519 / Ed25519 / Stage-B DLEQ cryptographic attack vectors:
//! - All 8 small-order torsion points in E[8] (orders 1, 2, 4, 8) as public key A, nonce point R,
//!   in universal cofactor forgeries, and in Stage B DLEQ / prime-subgroup operations
//! - Non-canonical field & point encodings (all 19 values y in [p, 2^255 - 1] with both sign bits,
//!   negative-zero x = 0 with sign = 1, and off-curve coordinates)
//! - Non-canonical scalars S >= L (signature malleability S + k*L, exact boundary L - 1 vs L,
//!   serde deserialization bounds, and DLEQ scalar canonicality)

use arena_p2p::crypto::{
    Ed25519Keypair, EdwardsPoint, Fe25519, Scalar25519, ed25519_verify, stage_b_dleq_prove,
    stage_b_dleq_verify, tile_point,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use sha2::{Digest, Sha512};

/// Prime order L = 2^252 + 27742317777372353535851937790883648493 in little-endian bytes.
const L_BYTES: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

/// Field prime p = 2^255 - 19 in little-endian bytes.
const P_BYTES: [u8; 32] = [
    0xed, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f,
];

/// All 8 canonical points of the 8-torsion subgroup E[8] on Twisted Edwards Curve25519,
/// paired with their exact multiplicative group orders.
const EIGHT_TORSION_HEX: [(&str, u8); 8] = [
    // Order 1: Identity (0, 1)
    (
        "0100000000000000000000000000000000000000000000000000000000000000",
        1,
    ),
    // Order 2: (0, -1) = (0, p - 1)
    (
        "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        2,
    ),
    // Order 4: (+sqrt(-1), 0) and (-sqrt(-1), 0)
    (
        "0000000000000000000000000000000000000000000000000000000000000000",
        4,
    ),
    (
        "0000000000000000000000000000000000000000000000000000000000000080",
        4,
    ),
    // Order 8: four points generating E[8]
    (
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
        8,
    ),
    (
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",
        8,
    ),
    (
        "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
        8,
    ),
    (
        "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85",
        8,
    ),
];

fn decode_hex_arr<const N: usize>(s: &str) -> [u8; N] {
    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    let bytes = hex::decode(clean).expect("valid hex literal");
    bytes.try_into().expect("exact array length")
}

fn decode_hex_vec(s: &str) -> Vec<u8> {
    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    hex::decode(clean).expect("valid hex literal")
}

/// Add two 256-bit little-endian integers; returns `None` on overflow past 2^256 - 1.
fn checked_add_le256(a: &[u8; 32], b: &[u8; 32]) -> Option<[u8; 32]> {
    let mut out = [0u8; 32];
    let mut carry = 0u16;
    for i in 0..32 {
        let sum = u16::from(a[i]) + u16::from(b[i]) + carry;
        out[i] = sum as u8;
        carry = sum >> 8;
    }
    if carry != 0 { None } else { Some(out) }
}

/// Compute the clamped secret scalar `a mod L` from a 32-byte RFC 8032 seed (for forging test vectors).
fn clamped_secret_scalar_mod_l(seed: &[u8; 32]) -> Scalar25519 {
    let digest = Sha512::digest(seed);
    let mut wide = [0u8; 64];
    wide[0..32].copy_from_slice(&digest[0..32]);
    wide[0] &= 248;
    wide[31] &= 127;
    wide[31] |= 64;
    Scalar25519::from_bytes_mod_order_wide(&wide)
}

/// Compute Ed25519 challenge scalar `k = SHA-512(R || A || M) mod L`.
fn ed25519_challenge_scalar(r_bytes: &[u8; 32], pk: &[u8; 32], msg: &[u8]) -> Scalar25519 {
    let mut h = Sha512::new();
    h.update(r_bytes);
    h.update(pk);
    h.update(msg);
    let digest: [u8; 64] = h.finalize().into();
    Scalar25519::from_bytes_mod_order_wide(&digest)
}

struct Rfc8032Vector {
    name: &'static str,
    sk_hex: &'static str,
    pk_hex: &'static str,
    msg_hex: &'static str,
    expected_msg_len: usize,
    sig_hex: &'static str,
}

const RFC8032_VECTORS: &[Rfc8032Vector] = &[
    Rfc8032Vector {
        name: "RFC 8032 Section 7.1 TEST 1",
        sk_hex: "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        pk_hex: "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        msg_hex: "",
        expected_msg_len: 0,
        sig_hex: "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
                  5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
    },
    Rfc8032Vector {
        name: "RFC 8032 Section 7.1 TEST 2",
        sk_hex: "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
        pk_hex: "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        msg_hex: "72",
        expected_msg_len: 1,
        sig_hex: "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
                  085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    },
    Rfc8032Vector {
        name: "RFC 8032 Section 7.1 TEST 3",
        sk_hex: "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
        pk_hex: "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
        msg_hex: "af82",
        expected_msg_len: 2,
        sig_hex: "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
                  18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
    },
    Rfc8032Vector {
        name: "RFC 8032 Section 7.1 TEST 1024",
        sk_hex: "f5e5767cf153319517630f226876b86c8160cc583bc013744c6bf255f5cc0ee5",
        pk_hex: "278117fc144c72340f67d0f2316e8386ceffbf2b2428c9c51fef7c597f1d426e",
        msg_hex: "\
            08b8b2b733424243760fe426a4b54908632110a66c2f6591eabd3345e3e4eb98\
            fa6e264bf09efe12ee50f8f54e9f77b1e355f6c50544e23fb1433ddf73be84d8\
            79de7c0046dc4996d9e773f4bc9efe5738829adb26c81b37c93a1b270b20329d\
            658675fc6ea534e0810a4432826bf58c941efb65d57a338bbd2e26640f89ffbc\
            1a858efcb8550ee3a5e1998bd177e93a7363c344fe6b199ee5d02e82d522c4fe\
            ba15452f80288a821a579116ec6dad2b3b310da903401aa62100ab5d1a36553e\
            06203b33890cc9b832f79ef80560ccb9a39ce767967ed628c6ad573cb116dbef\
            efd75499da96bd68a8a97b928a8bbc103b6621fcde2beca1231d206be6cd9ec7\
            aff6f6c94fcd7204ed3455c68c83f4a41da4af2b74ef5c53f1d8ac70bdcb7ed1\
            85ce81bd84359d44254d95629e9855a94a7c1958d1f8ada5d0532ed8a5aa3fb2\
            d17ba70eb6248e594e1a2297acbbb39d502f1a8c6eb6f1ce22b3de1a1f40cc24\
            554119a831a9aad6079cad88425de6bde1a9187ebb6092cf67bf2b13fd65f270\
            88d78b7e883c8759d2c4f5c65adb7553878ad575f9fad878e80a0c9ba63bcbcc\
            2732e69485bbc9c90bfbd62481d9089beccf80cfe2df16a2cf65bd92dd597b07\
            07e0917af48bbb75fed413d238f5555a7a569d80c3414a8d0859dc65a46128ba\
            b27af87a71314f318c782b23ebfe808b82b0ce26401d2e22f04d83d1255dc51a\
            ddd3b75a2b1ae0784504df543af8969be3ea7082ff7fc9888c144da2af58429e\
            c96031dbcad3dad9af0dcbaaaf268cb8fcffead94f3c7ca495e056a9b47acdb7\
            51fb73e666c6c655ade8297297d07ad1ba5e43f1bca32301651339e22904cc8c\
            42f58c30c04aafdb038dda0847dd988dcda6f3bfd15c4b4c4525004aa06eeff8\
            ca61783aacec57fb3d1f92b0fe2fd1a85f6724517b65e614ad6808d6f6ee34df\
            f7310fdc82aebfd904b01e1dc54b2927094b2db68d6f903b68401adebf5a7e08\
            d78ff4ef5d63653a65040cf9bfd4aca7984a74d37145986780fc0b16ac451649\
            de6188a7dbdf191f64b5fc5e2ab47b57f7f7276cd419c17a3ca8e1b939ae49e4\
            88acba6b965610b5480109c8b17b80e1b7b750dfc7598d5d5011fd2dcc5600a3\
            2ef5b52a1ecc820e308aa342721aac0943bf6686b64b2579376504ccc493d97e\
            6aed3fb0f9cd71a43dd497f01f17c0e2cb3797aa2a2f256656168e6c496afc5f\
            b93246f6b1116398a346f1a641f3b041e989f7914f90cc2c7fff357876e506b5\
            0d334ba77c225bc307ba537152f3f1610e4eafe595f6d9d90d11faa933a15ef1\
            369546868a7f3a45a96768d40fd9d03412c091c6315cf4fde7cb68606937380d\
            b2eaaa707b4c4185c32eddcdd306705e4dc1ffc872eeee475a64dfac86aba41c\
            0618983f8741c5ef68d3a101e8a3b8cac60c905c15fc910840b94c00a0b9d0",
        expected_msg_len: 1023,
        sig_hex: "0aab4c900501b3e24d7cdf4663326a3a87df5e4843b2cbdb67cbf6e460fec350\
                  aa5371b1508f9f4528ecea23c436d94b5e8fcd4f681e30a6ac00a9704a188a03",
    },
    Rfc8032Vector {
        name: "RFC 8032 Section 7.1 TEST SHA(abc)",
        sk_hex: "833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42",
        pk_hex: "ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf",
        msg_hex: "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
                  2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
        expected_msg_len: 64,
        sig_hex: "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b589\
                  09351fc9ac90b3ecfdfbc7c66431e0303dca179c138ac17ad9bef1177331a704",
    },
];

#[test]
fn rfc8032_section_7_1_test_vectors_1_2_3_1024_and_sha_abc() {
    for tv in RFC8032_VECTORS {
        let sk: [u8; 32] = decode_hex_arr(tv.sk_hex);
        let expected_pk: [u8; 32] = decode_hex_arr(tv.pk_hex);
        let msg = decode_hex_vec(tv.msg_hex);
        let expected_sig: [u8; 64] = decode_hex_arr(tv.sig_hex);

        assert_eq!(msg.len(), tv.expected_msg_len, "{}: msg length", tv.name);

        let kp = Ed25519Keypair::from_seed(sk);
        assert_eq!(kp.public_key(), expected_pk, "{}: public key mismatch", tv.name);

        let sig = kp.sign(&msg);
        assert_eq!(sig, expected_sig, "{}: signature mismatch", tv.name);
        assert!(
            ed25519_verify(&expected_pk, &msg, &sig),
            "{}: valid signature rejected",
            tv.name
        );

        // Single-bit mutations in PK, R, S, and message must all fail verification
        for byte_idx in [0usize, 15, 31] {
            let mut bad_pk = expected_pk;
            bad_pk[byte_idx] ^= 0x01;
            assert!(
                !ed25519_verify(&bad_pk, &msg, &sig),
                "{}: bit-flipped PK[{}] accepted",
                tv.name,
                byte_idx
            );
        }
        for byte_idx in [0usize, 31, 32, 63] {
            let mut bad_sig = sig;
            bad_sig[byte_idx] ^= 0x01;
            assert!(
                !ed25519_verify(&expected_pk, &msg, &bad_sig),
                "{}: bit-flipped SIG[{}] accepted",
                tv.name,
                byte_idx
            );
        }
        let mut bad_msg = msg.clone();
        if let Some(last) = bad_msg.last_mut() {
            *last ^= 0x01;
        } else {
            bad_msg.push(0x00);
        }
        assert!(
            !ed25519_verify(&expected_pk, &bad_msg, &sig),
            "{}: mutated message accepted",
            tv.name
        );
    }
}

#[test]
fn attack_all_eight_small_order_points_rejected_for_ed25519_and_dleq() {
    let mut torsion_bytes: Vec<[u8; 32]> = Vec::with_capacity(8);
    let mut torsion_pts: Vec<EdwardsPoint> = Vec::with_capacity(8);

    // 1. Validate all 8 torsion points decompress cleanly, are distinct, and have exact orders 1,2,4,4,8,8,8,8
    for &(hex_str, expected_order) in &EIGHT_TORSION_HEX {
        let bytes: [u8; 32] = decode_hex_arr(hex_str);
        let pt = EdwardsPoint::decompress(&bytes).expect("canonical E[8] point must decompress");
        assert_eq!(pt.compress(), bytes, "E[8] point compress roundtrip");
        assert_eq!(
            pt.mul_by_cofactor(),
            EdwardsPoint::IDENTITY,
            "8 * T must be identity for {hex_str}"
        );
        // Check exact minimal order
        let mut acc = pt;
        let mut actual_order = 0u8;
        for k in 1..=8u8 {
            if acc == EdwardsPoint::IDENTITY {
                actual_order = k;
                break;
            }
            acc = acc.add(pt);
        }
        assert_eq!(actual_order, expected_order, "unexpected order for {hex_str}");
        assert!(!torsion_pts.contains(&pt), "duplicate torsion point {hex_str}");
        torsion_bytes.push(bytes);
        torsion_pts.push(pt);
    }

    let msg = b"bakkai-p2p-small-order-attack";

    // 2. Attack A: All 8 x 8 = 64 pairs of small-order (A, R) with S = 0.
    //    Algebraically 8*[0]B = O = 8*R + 8*[k]*A, so an unguarded cofactored verifier accepts!
    for (i, a_bytes) in torsion_bytes.iter().enumerate() {
        for (j, r_bytes) in torsion_bytes.iter().enumerate() {
            let mut forged = [0u8; 64];
            forged[0..32].copy_from_slice(r_bytes);
            assert!(
                !ed25519_verify(a_bytes, msg, &forged),
                "small-order A[{i}] + R[{j}] + S=0 forgery must be rejected"
            );
        }
    }

    // 3. Attack B: Small-order public key A with legitimate prime-order R = [s]B and S = s.
    //    Algebraically 8*[s]B = 8*R + 8*[k]*A holds for EVERY message without any private key!
    let chosen_s = Scalar25519::from_u64(0x1337_cafe_beef);
    let legit_r = EdwardsPoint::basepoint().mul_scalar(chosen_s).compress();
    let mut universal_sig = [0u8; 64];
    universal_sig[0..32].copy_from_slice(&legit_r);
    universal_sig[32..64].copy_from_slice(&chosen_s.to_bytes());
    for (i, a_bytes) in torsion_bytes.iter().enumerate() {
        assert!(
            !ed25519_verify(a_bytes, msg, &universal_sig),
            "small-order A[{i}] universal forgery (R=[s]B, S=s) must be rejected"
        );
    }

    // 4. Attack C (Chalkias et al. "Taming the Many EdDSAs"): Legitimate prime-order public key A,
    //    small-order R in E[8], and S = k*a mod L where k = H(R || A || M) mod L.
    //    Algebraically 8*[S]B = 8*[k]A = 8*R + 8*[k]A holds for all 8 torsion R!
    let sk2: [u8; 32] = decode_hex_arr(RFC8032_VECTORS[1].sk_hex);
    let kp2 = Ed25519Keypair::from_seed(sk2);
    let pk2 = kp2.public_key();
    let a_scalar = clamped_secret_scalar_mod_l(&sk2);
    for (j, r_bytes) in torsion_bytes.iter().enumerate() {
        let k = ed25519_challenge_scalar(r_bytes, &pk2, msg);
        let s = k.mul(a_scalar);
        let mut forged = [0u8; 64];
        forged[0..32].copy_from_slice(r_bytes);
        forged[32..64].copy_from_slice(&s.to_bytes());
        assert!(
            !ed25519_verify(&pk2, msg, &forged),
            "legitimate A + small-order R[{j}] + S=k*a forgery must be rejected"
        );
    }

    // 5. Attack D: Third-party mixed-order torsion tampering (A + T or R + T, T != O) on a valid signature
    let valid_sig = kp2.sign(msg);
    let a_pt = EdwardsPoint::decompress(&pk2).unwrap();
    let r_orig_bytes: [u8; 32] = valid_sig[0..32].try_into().unwrap();
    let r_pt = EdwardsPoint::decompress(&r_orig_bytes).unwrap();
    for (i, &t_pt) in torsion_pts.iter().enumerate().skip(1) {
        let a_mixed = a_pt.add(t_pt).compress();
        assert!(
            !ed25519_verify(&a_mixed, msg, &valid_sig),
            "torsion-perturbed A + T[{i}] must not verify existing signature"
        );
        let mut sig_mixed_r = valid_sig;
        sig_mixed_r[0..32].copy_from_slice(&r_pt.add(t_pt).compress());
        assert!(
            !ed25519_verify(&pk2, msg, &sig_mixed_r),
            "torsion-perturbed R + T[{i}] must not verify existing signature"
        );
    }

    // 6. Torsion annihilation in `mul_prime_subgroup` and rejection of small-order & mixed-order points in Stage B DLEQ
    let mut rng = StdRng::seed_from_u64(0x2026_1203_0001);
    let p_tile = tile_point(0);
    let lock = Scalar25519::random_nonzero(&mut rng);
    let expected_locked = p_tile.mul_prime_subgroup(lock);
    for &t_pt in &torsion_pts {
        assert_eq!(t_pt.mul_prime_subgroup(lock), EdwardsPoint::IDENTITY);
        assert_eq!(p_tile.add(t_pt).mul_prime_subgroup(lock), expected_locked);
    }

    let common_lock = Scalar25519::random_nonzero(&mut rng);
    let inv_common = common_lock.invert().unwrap();
    let slot_lock = Scalar25519::random_nonzero(&mut rng);
    let d_slot = slot_lock.invert().unwrap();
    let g = EdwardsPoint::basepoint();
    let q_common = g.mul_scalar(common_lock);
    let f0_pt = g.mul_scalar(d_slot);
    let in_pt = p_tile.mul_prime_subgroup(common_lock);
    let out_pt = in_pt.mul_prime_subgroup(inv_common).mul_prime_subgroup(slot_lock);
    let q_bytes = q_common.compress();
    let in_bytes = in_pt.compress();
    let out_bytes = out_pt.compress();
    let f0_bytes = f0_pt.compress();
    let proof = stage_b_dleq_prove(
        0, 7, d_slot, inv_common, q_common, in_pt, out_pt, &f0_bytes, &mut rng,
    );
    assert!(stage_b_dleq_verify(
        0, 7, &q_bytes, &in_bytes, &out_bytes, &f0_bytes, &proof
    ));

    // Small-order & mixed-order points injected into ANY Stage B DLEQ point slot must be rejected
    for &t_bytes in &torsion_bytes {
        assert!(!stage_b_dleq_verify(0, 7, &t_bytes, &in_bytes, &out_bytes, &f0_bytes, &proof));
        assert!(!stage_b_dleq_verify(0, 7, &q_bytes, &t_bytes, &out_bytes, &f0_bytes, &proof));
        assert!(!stage_b_dleq_verify(0, 7, &q_bytes, &in_bytes, &t_bytes, &f0_bytes, &proof));
        assert!(!stage_b_dleq_verify(0, 7, &q_bytes, &in_bytes, &out_bytes, &t_bytes, &proof));
    }
    for &t_pt in &torsion_pts[1..] {
        let q_mix = q_common.add(t_pt).compress();
        let in_mix = in_pt.add(t_pt).compress();
        let out_mix = out_pt.add(t_pt).compress();
        let f0_mix = f0_pt.add(t_pt).compress();
        assert!(!stage_b_dleq_verify(0, 7, &q_mix, &in_bytes, &out_bytes, &f0_bytes, &proof));
        assert!(!stage_b_dleq_verify(0, 7, &q_bytes, &in_mix, &out_bytes, &f0_bytes, &proof));
        assert!(!stage_b_dleq_verify(0, 7, &q_bytes, &in_bytes, &out_mix, &f0_bytes, &proof));
        assert!(!stage_b_dleq_verify(0, 7, &q_bytes, &in_bytes, &out_bytes, &f0_mix, &proof));
    }
}

#[test]
fn attack_non_canonical_point_and_field_encodings_rejected() {
    let sk2: [u8; 32] = decode_hex_arr(RFC8032_VECTORS[1].sk_hex);
    let kp2 = Ed25519Keypair::from_seed(sk2);
    let pk2 = kp2.public_key();
    let a_scalar = clamped_secret_scalar_mod_l(&sk2);
    let msg = b"bakkai-p2p-non-canonical-encoding";

    let chosen_s = Scalar25519::from_u64(0xdead_beef_4242);
    let legit_r = EdwardsPoint::basepoint().mul_scalar(chosen_s).compress();

    // 1. All 19 non-canonical field values y in [p, 2^255 - 1] (0xed..=0xff in byte 0, 0xff..0x7f in bytes 1..31)
    //    with BOTH sign bits (38 total non-canonical compressed point encodings) MUST be rejected!
    for delta in 0u8..19 {
        let mut y_noncanon = P_BYTES;
        y_noncanon[0] = P_BYTES[0] + delta; // 0xed + 0..18 = 0xed..=0xff (no carry into byte 1)

        assert!(
            Fe25519::from_bytes_canonical(&y_noncanon).is_none(),
            "Fe25519 must reject non-canonical y = p + {delta}"
        );

        let mut y_with_hi_bit = y_noncanon;
        y_with_hi_bit[31] |= 0x80;
        assert!(
            Fe25519::from_bytes_canonical(&y_with_hi_bit).is_none(),
            "Fe25519 must reject high-bit-set y = p + {delta} + 2^255"
        );

        for sign_bit in [0x00u8, 0x80u8] {
            let mut pt_noncanon = y_noncanon;
            pt_noncanon[31] |= sign_bit;
            assert!(
                EdwardsPoint::decompress(&pt_noncanon).is_none(),
                "EdwardsPoint::decompress must reject non-canonical y = p + {delta} (sign={sign_bit:#x})"
            );

            // Attempt algebraic forgery with non-canonical R (using real keypair A and S = k*a mod L)
            let k = ed25519_challenge_scalar(&pt_noncanon, &pk2, msg);
            let s_forged = k.mul(a_scalar);
            let mut sig_noncanon_r = [0u8; 64];
            sig_noncanon_r[0..32].copy_from_slice(&pt_noncanon);
            sig_noncanon_r[32..64].copy_from_slice(&s_forged.to_bytes());
            assert!(
                !ed25519_verify(&pk2, msg, &sig_noncanon_r),
                "ed25519_verify must reject non-canonical R (y = p + {delta}, sign={sign_bit:#x})"
            );

            // Attempt algebraic forgery with non-canonical A (using R = [s]B, S = s)
            let mut sig_for_noncanon_a = [0u8; 64];
            sig_for_noncanon_a[0..32].copy_from_slice(&legit_r);
            sig_for_noncanon_a[32..64].copy_from_slice(&chosen_s.to_bytes());
            assert!(
                !ed25519_verify(&pt_noncanon, msg, &sig_for_noncanon_a),
                "ed25519_verify must reject non-canonical A (y = p + {delta}, sign={sign_bit:#x})"
            );
        }
    }

    // Confirm canonical counterparts for on-curve small y in {3, 4, 5, 6, 9, 10, 14, 15, 16, 18}
    // genuinely ARE non-small-order Curve25519 points whose `y + p` alias was tested & rejected above!
    for y_small in [3u8, 4, 5, 6, 9, 10, 14, 15, 16, 18] {
        let mut canon = [0u8; 32];
        canon[0] = y_small;
        let pt = EdwardsPoint::decompress(&canon)
            .expect("canonical small-y on-curve point should decompress");
        assert_ne!(
            pt.mul_by_cofactor(),
            EdwardsPoint::IDENTITY,
            "y={y_small} must be a non-small-order on-curve point"
        );
    }

    // 2. Non-canonical negative zero (x = 0 with sign bit = 1): (0, 1, sign=1) and (0, p - 1, sign=1)
    let neg_zero_encodings: [[u8; 32]; 2] = [
        decode_hex_arr("0100000000000000000000000000000000000000000000000000000000000080"),
        decode_hex_arr("ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"),
    ];
    for (idx, bad_pt) in neg_zero_encodings.iter().enumerate() {
        assert!(
            EdwardsPoint::decompress(bad_pt).is_none(),
            "negative-zero encoding #{idx} must fail decompression"
        );
        // Forgery attempt as R with S = k*a mod L
        let k = ed25519_challenge_scalar(bad_pt, &pk2, msg);
        let mut sig_nz_r = [0u8; 64];
        sig_nz_r[0..32].copy_from_slice(bad_pt);
        sig_nz_r[32..64].copy_from_slice(&k.mul(a_scalar).to_bytes());
        assert!(
            !ed25519_verify(&pk2, msg, &sig_nz_r),
            "negative-zero R #{idx} must be rejected by ed25519_verify"
        );
        // Forgery attempt as A with R = [s]B, S = s
        let mut sig_nz_a = [0u8; 64];
        sig_nz_a[0..32].copy_from_slice(&legit_r);
        sig_nz_a[32..64].copy_from_slice(&chosen_s.to_bytes());
        assert!(
            !ed25519_verify(bad_pt, msg, &sig_nz_a),
            "negative-zero A #{idx} must be rejected by ed25519_verify"
        );
    }

    // 3. Off-curve y coordinates (quadratic non-residue for x^2 = (y^2 - 1)/(d*y^2 + 1))
    let valid_sig = kp2.sign(msg);
    for y_off in [2u8, 7, 8, 11, 12, 13, 17] {
        for sign_bit in [0x00u8, 0x80u8] {
            let mut off_pt = [0u8; 32];
            off_pt[0] = y_off;
            off_pt[31] = sign_bit;
            assert!(
                EdwardsPoint::decompress(&off_pt).is_none(),
                "off-curve y={y_off} (sign={sign_bit:#x}) must fail decompression"
            );
            assert!(!ed25519_verify(&off_pt, msg, &valid_sig));
            let mut sig_off_r = valid_sig;
            sig_off_r[0..32].copy_from_slice(&off_pt);
            assert!(!ed25519_verify(&pk2, msg, &sig_off_r));
        }
    }
}

#[test]
fn attack_non_canonical_scalar_s_ge_l_malleability_rejected() {
    // 1. Exact boundary checks for Scalar25519::from_bytes_canonical around L
    let mut l_minus_1 = L_BYTES;
    l_minus_1[0] -= 1; // 0xed -> 0xec
    let mut l_plus_1 = L_BYTES;
    l_plus_1[0] += 1; // 0xed -> 0xee
    let two_l = checked_add_le256(&L_BYTES, &L_BYTES).unwrap();

    let s_max = Scalar25519::from_bytes_canonical(&l_minus_1)
        .expect("L - 1 must be accepted as canonical scalar");
    assert_eq!(s_max.add(Scalar25519::ONE), Scalar25519::ZERO);
    assert_eq!(Scalar25519::from_bytes_canonical(&[0u8; 32]), Some(Scalar25519::ZERO));
    assert!(Scalar25519::from_bytes_canonical(&L_BYTES).is_none(), "S == L must be rejected");
    assert!(Scalar25519::from_bytes_canonical(&l_plus_1).is_none(), "S == L + 1 must be rejected");
    assert!(Scalar25519::from_bytes_canonical(&two_l).is_none(), "S == 2*L must be rejected");
    assert!(Scalar25519::from_bytes_canonical(&P_BYTES).is_none(), "S == p > L must be rejected");
    assert!(Scalar25519::from_bytes_canonical(&[0xFF; 32]).is_none(), "S == 2^256 - 1 must be rejected");

    // 2. Serde deserialization boundary checks for [u64; 4] around L_WORDS
    let to_u64_words = |b: &[u8; 32]| -> [u64; 4] {
        let mut w = [0u64; 4];
        for i in 0..4 {
            w[i] = u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
        }
        w
    };
    let ok_json = serde_json::to_string(&to_u64_words(&l_minus_1)).unwrap();
    assert_eq!(serde_json::from_str::<Scalar25519>(&ok_json).unwrap(), s_max);
    for bad_words in [
        to_u64_words(&L_BYTES),
        to_u64_words(&l_plus_1),
        to_u64_words(&two_l),
        [u64::MAX; 4],
    ] {
        let bad_json = serde_json::to_string(&bad_words).unwrap();
        assert!(
            serde_json::from_str::<Scalar25519>(&bad_json).is_err(),
            "serde must reject non-canonical Scalar25519 >= L: {bad_words:?}"
        );
    }

    // 3. Signature malleability attack (S' = S + k*L < 2^256) on RFC 8032 TEST 1, 2, 3, 1024, SHA(abc):
    //    Mathematically [S + k*L]B == [S]B, so any verifier skipping S < L accepts all of these!
    for tv in RFC8032_VECTORS {
        let pk: [u8; 32] = decode_hex_arr(tv.pk_hex);
        let msg = decode_hex_vec(tv.msg_hex);
        let sig: [u8; 64] = decode_hex_arr(tv.sig_hex);
        assert!(ed25519_verify(&pk, &msg, &sig));

        let orig_s_bytes: [u8; 32] = sig[32..64].try_into().unwrap();
        let orig_s = Scalar25519::from_bytes_canonical(&orig_s_bytes).unwrap();

        let mut cur_s = orig_s_bytes;
        let mut malleated_count = 0usize;
        while let Some(next_s) = checked_add_le256(&cur_s, &L_BYTES) {
            cur_s = next_s;
            malleated_count += 1;

            // Verify cur_s is genuinely congruent to orig_s modulo L
            let mut wide = [0u8; 64];
            wide[0..32].copy_from_slice(&cur_s);
            assert_eq!(Scalar25519::from_bytes_mod_order_wide(&wide), orig_s);

            let mut malleated_sig = sig;
            malleated_sig[32..64].copy_from_slice(&cur_s);
            assert!(
                !ed25519_verify(&pk, &msg, &malleated_sig),
                "{}: malleated signature with S + {}*L MUST be rejected",
                tv.name,
                malleated_count
            );
        }
        assert!(
            malleated_count >= 15,
            "expected at least 15 non-overflowing S + k*L multiples (< 2^256)"
        );

        // Also explicitly check S = L, S = L + 1, S = 2^255 - 1, S = 2^256 - 1
        let max_255 = {
            let mut b = [0xFFu8; 32];
            b[31] = 0x7F;
            b
        };
        for bad_s in [L_BYTES, l_plus_1, max_255, [0xFFu8; 32]] {
            let mut bad_sig = sig;
            bad_sig[32..64].copy_from_slice(&bad_s);
            assert!(
                !ed25519_verify(&pk, &msg, &bad_sig),
                "{}: non-canonical S >= L must be rejected",
                tv.name
            );
        }
    }

    // 4. Stage B DLEQ proof malleability: adding L to challenge, resp_d, or resp_u must be rejected
    let mut rng = StdRng::seed_from_u64(0x2026_1203_0002);
    let common_lock = Scalar25519::random_nonzero(&mut rng);
    let inv_common = common_lock.invert().unwrap();
    let slot_lock = Scalar25519::random_nonzero(&mut rng);
    let d_slot = slot_lock.invert().unwrap();
    let g = EdwardsPoint::basepoint();
    let q_common = g.mul_scalar(common_lock);
    let f0_pt = g.mul_scalar(d_slot);
    let in_pt = tile_point(16).mul_prime_subgroup(common_lock);
    let out_pt = in_pt.mul_prime_subgroup(inv_common).mul_prime_subgroup(slot_lock);
    let q_bytes = q_common.compress();
    let in_bytes = in_pt.compress();
    let out_bytes = out_pt.compress();
    let f0_bytes = f0_pt.compress();
    let proof = stage_b_dleq_prove(
        1, 12, d_slot, inv_common, q_common, in_pt, out_pt, &f0_bytes, &mut rng,
    );
    assert!(stage_b_dleq_verify(
        1, 12, &q_bytes, &in_bytes, &out_bytes, &f0_bytes, &proof
    ));

    let mut bad_c = proof;
    bad_c.challenge = checked_add_le256(&proof.challenge, &L_BYTES).unwrap();
    assert!(!stage_b_dleq_verify(1, 12, &q_bytes, &in_bytes, &out_bytes, &f0_bytes, &bad_c));

    let mut bad_d = proof;
    bad_d.resp_d = checked_add_le256(&proof.resp_d, &L_BYTES).unwrap();
    assert!(!stage_b_dleq_verify(1, 12, &q_bytes, &in_bytes, &out_bytes, &f0_bytes, &bad_d));

    let mut bad_u = proof;
    bad_u.resp_u = checked_add_le256(&proof.resp_u, &L_BYTES).unwrap();
    assert!(!stage_b_dleq_verify(1, 12, &q_bytes, &in_bytes, &out_bytes, &f0_bytes, &bad_u));
}
