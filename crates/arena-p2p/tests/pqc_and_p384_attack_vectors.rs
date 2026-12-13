//! Cryptographic Compliance & Attack-Vector Suite for Post-Quantum (`ML-DSA-87`, `ML-KEM-1024`)
//! and Interim Classical (`NIST P-384` / `secp384r1`) Primitives in `arena-p2p`:
//! - FIPS 204 `ML-DSA-87`: deterministic keygen/sign reproducibility, context separation,
//!   bit-flip rejection across PK / signature (`c_tilde`, `z`, `h`) / message, zero & all-FF
//!   forged signatures, and strict serde length validation.
//! - FIPS 203 `ML-KEM-1024 + AES-256-GCM`: malformed encapsulation key rejection (`coeff >= 3329`),
//!   implicit rejection under wrong decapsulation key, KEM & AEAD ciphertext/tag tampering,
//!   and AAD seat/match/epoch binding on `EscrowSharePackage` & `ProactiveResharePackage`.
//! - NIST P-384 (`secp384r1`, cofactor `h = 1`): exact SP 800-186 generator check, identity &
//!   non-compressed prefix rejection (`0x00`, `0x01`, `0x04`, `0x05`), non-canonical field
//!   coordinates `x >= p`, off-curve coordinates, and non-canonical scalar malleability `S >= n`
//!   in `Scalar384`, serde, `TileSlotProof`, and `StageBDleqProof`.

use arena_p2p::crypto::{
    ML_DSA_87_PK_BYTES, ML_DSA_87_SEED_BYTES, ML_DSA_87_SIG_BYTES, ML_KEM_1024_CT_BYTES,
    ML_KEM_1024_EK_BYTES, ML_KEM_1024_SEED_BYTES, MlDsa87Keypair, MlDsa87PublicKey, MlDsa87Sig,
    MlKem1024Ciphertext, MlKem1024EncapsKey, MlKem1024Keypair, P384_POINT_BYTES, P384_SCALAR_BYTES,
    P384Point, P384PointBytes, P384ScalarBytes, PqSealedEnvelope, Scalar384, StateHash,
    combine_reshared_packages, eval_feldman_point, lagrange_coeff_at_zero, ml_dsa87_verify,
    ml_dsa87_verify_with_context, pq_open, pq_seal, reshare_generate_subshares, sha384_digest,
    shamir_reconstruct, shamir_split_feldman, stage_b_dleq_prove, stage_b_dleq_verify, tile_point,
    verify_feldman_share, verify_reshared_subshare, verify_revealed_scalar,
};
use arena_p2p::mental_deck::{
    EscrowSharePackage, MentalDeckError, MentalDeckPeer, ProactiveResharePackage, TileSlotProof,
    initial_basis_deck, validate_encrypted_deck, verify_tile_slot_proof_for_players,
};
use arena_p2p::{
    CheatKind, EpochChangeCert, QuorumCertificate, QuorumVote, SeatIdentity, SlashEvidence,
    VerifiedSeatAction,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use zeroize::Zeroize;

/// NIST P-384 field prime p = 2^384 - 2^128 - 2^96 + 2^32 - 1 (big-endian bytes).
const P384_P_HEX: &str = "fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffff0000000000000000ffffffff";

/// NIST P-384 prime group order n (big-endian bytes).
const P384_N_HEX: &str = "ffffffffffffffffffffffffffffffffffffffffffffffffc7634d81f4372ddf581a0db248b0a77aecec196accc52973";

/// NIST SP 800-186 § G.1.3 P-384 compressed generator G (`0x03 || G_x`, since G_y ends in `0x5f` which is odd).
const P384_G_COMPRESSED_HEX: &str = "03aa87ca22be8b05378eb1c71ef320ad746e1d3b628ba79b9859f741e082542a385502f25dbf55296c3a545e3872760ab7";

fn decode_hex_arr<const N: usize>(s: &str) -> [u8; N] {
    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    let bytes = hex::decode(clean).expect("valid hex literal");
    bytes.try_into().expect("exact array length")
}

/// Add two 384-bit big-endian integers; returns `None` on overflow past 2^384 - 1.
fn checked_add_be384(a: &[u8; 48], b: &[u8; 48]) -> Option<[u8; 48]> {
    let mut out = [0u8; 48];
    let mut carry = 0u16;
    for i in (0..48).rev() {
        let sum = u16::from(a[i]) + u16::from(b[i]) + carry;
        out[i] = sum as u8;
        carry = sum >> 8;
    }
    if carry != 0 { None } else { Some(out) }
}

/// Subtract 1 from a non-zero 384-bit big-endian integer.
fn sub_one_be384(a: &[u8; 48]) -> [u8; 48] {
    let mut out = *a;
    for i in (0..48).rev() {
        if out[i] > 0 {
            out[i] -= 1;
            break;
        }
        out[i] = 0xFF;
    }
    out
}

#[test]
fn fips204_mldsa87_deterministic_vectors_bitflips_and_context_separation() {
    let seeds: [[u8; ML_DSA_87_SEED_BYTES]; 2] = [
        [0x42u8; ML_DSA_87_SEED_BYTES],
        [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54,
            0x32, 0x10, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc,
            0xdd, 0xee, 0xff, 0x00,
        ],
    ];
    let long_msg = vec![0xA5u8; 1023];
    let messages: [&[u8]; 3] = [b"", b"r", &long_msg];

    for seed in seeds {
        let kp_a = MlDsa87Keypair::from_seed(seed);
        let kp_b = MlDsa87Keypair::from_seed(seed);
        assert_eq!(kp_a.public_key(), kp_b.public_key());
        assert_eq!(*kp_a.seed(), seed);
        assert_eq!(kp_a.public_key().as_bytes().len(), ML_DSA_87_PK_BYTES);

        for msg in messages {
            let sig_a = kp_a.sign(msg);
            let sig_b = kp_b.sign(msg);
            assert_eq!(sig_a, sig_b, "deterministic ML-DSA-87 signing must match");
            assert_eq!(sig_a.as_bytes().len(), ML_DSA_87_SIG_BYTES);
            assert!(ml_dsa87_verify(kp_a.public_key(), msg, &sig_a));

            // Single-bit mutations across verifying key (rho and t1 regions) must fail
            for idx in [0usize, 15, 31, 32, 1200, ML_DSA_87_PK_BYTES - 1] {
                let mut bad_pk = kp_a.public_key().as_bytes().to_vec();
                bad_pk[idx] ^= 0x01;
                let bad_pk = MlDsa87PublicKey::from_bytes(bad_pk).unwrap();
                assert!(
                    !ml_dsa87_verify(&bad_pk, msg, &sig_a),
                    "bit-flipped PK[{idx}] must be rejected"
                );
            }

            // Single-bit mutations across signature (c_tilde, z, and hint h regions) must fail
            for idx in [
                0usize,
                31,
                63,
                64,
                2000,
                ML_DSA_87_SIG_BYTES - 80,
                ML_DSA_87_SIG_BYTES - 1,
            ] {
                let mut bad_sig = sig_a.as_bytes().to_vec();
                bad_sig[idx] ^= 0x01;
                let bad_sig = MlDsa87Sig::from_bytes(bad_sig).unwrap();
                assert!(
                    !ml_dsa87_verify(kp_a.public_key(), msg, &bad_sig),
                    "bit-flipped SIG[{idx}] must be rejected"
                );
            }

            // Mutated message must fail
            let mut bad_msg = msg.to_vec();
            if let Some(last) = bad_msg.last_mut() {
                *last ^= 0x01;
            } else {
                bad_msg.push(0x00);
            }
            assert!(!ml_dsa87_verify(kp_a.public_key(), &bad_msg, &sig_a));

            // Context separation checks (empty, wrong, and >255-byte contexts must fail)
            assert!(!ml_dsa87_verify_with_context(
                kp_a.public_key(),
                msg,
                b"",
                &sig_a
            ));
            assert!(!ml_dsa87_verify_with_context(
                kp_a.public_key(),
                msg,
                b"Bakkai-P2P-MLDSA87-v2",
                &sig_a
            ));
            let oversized_ctx = [b'x'; 256];
            assert!(kp_a.sign_with_context(msg, &oversized_ctx).is_none());
            assert!(!ml_dsa87_verify_with_context(
                kp_a.public_key(),
                msg,
                &oversized_ctx,
                &sig_a
            ));
        }
    }

    // Cross-key verification must fail
    let kp0 = MlDsa87Keypair::from_seed(seeds[0]);
    let kp1 = MlDsa87Keypair::from_seed(seeds[1]);
    let sig0 = kp0.sign(b"cross-key-check");
    assert!(!ml_dsa87_verify(
        kp1.public_key(),
        b"cross-key-check",
        &sig0
    ));

    // Strict JSON length & encoding checks on serde boundaries
    let pk_json = serde_json::to_string(kp0.public_key()).unwrap();
    assert_eq!(
        serde_json::from_str::<MlDsa87PublicKey>(&pk_json).unwrap(),
        *kp0.public_key()
    );
    let sig_json = serde_json::to_string(&sig0).unwrap();
    assert_eq!(serde_json::from_str::<MlDsa87Sig>(&sig_json).unwrap(), sig0);

    assert!(serde_json::from_str::<MlDsa87PublicKey>("\"deadbeef\"").is_err());
    assert!(serde_json::from_str::<MlDsa87Sig>("\"00\"").is_err());
    assert!(MlDsa87PublicKey::from_slice(&vec![0u8; ML_DSA_87_PK_BYTES - 1]).is_none());
    assert!(MlDsa87Sig::from_slice(&vec![0u8; ML_DSA_87_SIG_BYTES + 1]).is_none());
}

#[test]
fn fips203_mlkem1024_sealed_envelope_and_attack_vectors() {
    let mut rng = StdRng::seed_from_u64(0x2026_1203_0020);
    let seed_a = [0x11u8; ML_KEM_1024_SEED_BYTES];
    let seed_b = [0x22u8; ML_KEM_1024_SEED_BYTES];
    let kp_a = MlKem1024Keypair::from_seed(seed_a);
    let kp_a2 = MlKem1024Keypair::from_seed(seed_a);
    let kp_b = MlKem1024Keypair::from_seed(seed_b);

    assert_eq!(kp_a.encaps_key(), kp_a2.encaps_key());
    assert_ne!(kp_a.encaps_key(), kp_b.encaps_key());
    assert_eq!(kp_a.encaps_key().as_bytes().len(), ML_KEM_1024_EK_BYTES);

    // 1. FIPS 203 Section 7.2 encapsulation key validation: reject 12-bit coeff >= q (3329 = 0x0D01)
    assert!(MlKem1024EncapsKey::from_slice(&vec![0xFFu8; ML_KEM_1024_EK_BYTES]).is_none());
    let mut bad_ek_q = kp_a.encaps_key().as_bytes().to_vec();
    // Little-endian 12-bit packed first coefficient = 3329 (0x0D01 -> byte0=0x01, byte1 low nibble=0x0D)
    bad_ek_q[0] = 0x01;
    bad_ek_q[1] = (bad_ek_q[1] & 0xF0) | 0x0D;
    assert!(
        MlKem1024EncapsKey::from_bytes(bad_ek_q.clone()).is_none(),
        "ML-KEM-1024 must reject encapsulation key containing coefficient == q (3329)"
    );
    let bad_ek_json = serde_json::to_string(&hex::encode(&bad_ek_q)).unwrap();
    assert!(
        serde_json::from_str::<MlKem1024EncapsKey>(&bad_ek_json).is_err(),
        "serde must reject invalid ML-KEM-1024 encapsulation key"
    );

    // 2. Direct pq_seal / pq_open tamper matrix
    let aad = b"bakkai-p2p|room-1|seat0->seat1";
    let plaintext = b"top-secret shamir threshold shares";
    let env = pq_seal(kp_a.encaps_key(), aad, plaintext, &mut rng).unwrap();
    assert_eq!(env.kem_ciphertext.as_bytes().len(), ML_KEM_1024_CT_BYTES);
    assert_eq!(pq_open(&kp_a, aad, &env).unwrap(), plaintext);

    // Wrong recipient triggers FIPS 203 implicit rejection -> AEAD tag fails cleanly
    assert!(pq_open(&kp_b, aad, &env).is_none());

    // Tampering any byte of ML-KEM ciphertext must fail decryption
    for idx in [0usize, 512, ML_KEM_1024_CT_BYTES - 1] {
        let mut ct = env.kem_ciphertext.as_bytes().to_vec();
        ct[idx] ^= 0x01;
        let bad_env = PqSealedEnvelope {
            kem_ciphertext: MlKem1024Ciphertext::from_slice(&ct).unwrap(),
            aead_ciphertext: env.aead_ciphertext.clone(),
        };
        assert!(pq_open(&kp_a, aad, &bad_env).is_none());
    }

    // Tampering AEAD ciphertext body or authentication tag must fail
    for idx in [0usize, plaintext.len() / 2, env.aead_ciphertext.len() - 1] {
        let mut bad_env = env.clone();
        bad_env.aead_ciphertext[idx] ^= 0x80;
        assert!(pq_open(&kp_a, aad, &bad_env).is_none());
    }

    // Truncated AEAD payload (< 16-byte GCM tag) must fail
    let mut trunc_env = env.clone();
    trunc_env.aead_ciphertext.truncate(15);
    assert!(pq_open(&kp_a, aad, &trunc_env).is_none());

    // 3. EscrowSharePackage & ProactiveResharePackage end-to-end envelope AAD binding
    let pkg = EscrowSharePackage {
        owner_seat: 0,
        target_seat: 1,
        slot_shares: vec![Scalar384::random_nonzero(&mut rng).to_bytes(); 4],
    };
    let sealed_pkg = pkg
        .seal_for_peer("match-pq", 0, 0, kp_a.encaps_key(), &mut rng)
        .unwrap();
    let opened_pkg =
        EscrowSharePackage::open_from_envelope("match-pq", 0, 0, 0, 1, &kp_a, &sealed_pkg).unwrap();
    assert_eq!(opened_pkg, pkg);

    // Swapping match_id, epoch, kyoku_index, owner, target, or recipient key MUST fail
    assert!(
        EscrowSharePackage::open_from_envelope("match-other", 0, 0, 0, 1, &kp_a, &sealed_pkg)
            .is_err()
    );
    assert!(
        EscrowSharePackage::open_from_envelope("match-pq", 1, 0, 0, 1, &kp_a, &sealed_pkg).is_err()
    );
    assert!(
        EscrowSharePackage::open_from_envelope("match-pq", 0, 1, 0, 1, &kp_a, &sealed_pkg).is_err()
    );
    assert!(
        EscrowSharePackage::open_from_envelope("match-pq", 0, 0, 2, 1, &kp_a, &sealed_pkg).is_err()
    );
    assert!(
        EscrowSharePackage::open_from_envelope("match-pq", 0, 0, 0, 2, &kp_a, &sealed_pkg).is_err()
    );
    assert!(
        EscrowSharePackage::open_from_envelope("match-pq", 0, 0, 0, 1, &kp_b, &sealed_pkg).is_err()
    );

    let reshare = ProactiveResharePackage {
        offline_seat: 0,
        sender_seat: 1,
        receiver_seat: 2,
        new_threshold: 2,
        unopened_entries: vec![(
            5,
            Scalar384::random_nonzero(&mut rng).to_bytes(),
            vec![tile_point(0).compress(), tile_point(1).compress()],
        )],
    };
    let sealed_rs = reshare
        .seal_for_peer("match-pq", 1, kp_b.encaps_key(), &mut rng)
        .unwrap();
    let opened_rs =
        ProactiveResharePackage::open_from_envelope("match-pq", 1, 0, 1, 2, &kp_b, &sealed_rs)
            .unwrap();
    assert_eq!(opened_rs, reshare);
    assert!(
        ProactiveResharePackage::open_from_envelope("match-pq", 2, 0, 1, 2, &kp_b, &sealed_rs)
            .is_err()
    );
    assert!(
        ProactiveResharePackage::open_from_envelope("match-pq", 1, 3, 1, 2, &kp_b, &sealed_rs)
            .is_err()
    );
}

#[test]
fn p384_non_canonical_point_identity_and_off_curve_encodings_rejected() {
    // 1. Exact NIST SP 800-186 generator compressed encoding roundtrip
    let expected_g = P384PointBytes(decode_hex_arr::<P384_POINT_BYTES>(P384_G_COMPRESSED_HEX));
    assert_eq!(P384Point::basepoint().compress(), expected_g);
    assert_eq!(
        P384Point::decompress(&expected_g).unwrap(),
        P384Point::basepoint()
    );

    // 2. Identity encoding [0x00; 49] and non-compressed prefixes MUST be rejected
    assert_eq!(P384Point::IDENTITY.compress(), P384PointBytes::ZERO);
    assert!(P384Point::decompress(&P384PointBytes::ZERO).is_none());
    for bad_prefix in [0x00u8, 0x01, 0x04, 0x05, 0x06, 0x07, 0xFF] {
        let mut mutated = expected_g;
        mutated.0[0] = bad_prefix;
        assert!(
            P384Point::decompress(&mutated).is_none(),
            "P-384 decompress must reject non-canonical prefix {bad_prefix:#04x}"
        );
    }

    // 3. Non-canonical field values x >= p (p, p + 1, p + 17, 2^384 - 1) with BOTH 0x02 & 0x03 prefixes
    let p_bytes: [u8; 48] = decode_hex_arr(P384_P_HEX);
    let mut one_be = [0u8; 48];
    one_be[47] = 1;
    let p_plus_1 = checked_add_be384(&p_bytes, &one_be).unwrap();
    let mut seventeen_be = [0u8; 48];
    seventeen_be[47] = 17;
    let p_plus_17 = checked_add_be384(&p_bytes, &seventeen_be).unwrap();

    for x_bad in [p_bytes, p_plus_1, p_plus_17, [0xFFu8; 48]] {
        for prefix in [0x02u8, 0x03u8] {
            let mut enc = [0u8; P384_POINT_BYTES];
            enc[0] = prefix;
            enc[1..].copy_from_slice(&x_bad);
            assert!(
                P384Point::decompress(&P384PointBytes(enc)).is_none(),
                "P-384 decompress must reject non-canonical x >= p (prefix={prefix:#04x})"
            );
        }
    }

    // 4. Off-curve canonical x coordinates must be rejected
    let mut found_off_curve = 0usize;
    let mut found_on_curve = 0usize;
    for low_byte in 1u8..=40 {
        let mut enc2 = [0u8; P384_POINT_BYTES];
        enc2[0] = 0x02;
        enc2[48] = low_byte;
        let mut enc3 = enc2;
        enc3[0] = 0x03;
        let d2 = P384Point::decompress(&P384PointBytes(enc2));
        let d3 = P384Point::decompress(&P384PointBytes(enc3));
        assert_eq!(d2.is_some(), d3.is_some());
        if let (Some(p2), Some(p3)) = (d2, d3) {
            found_on_curve += 1;
            assert_eq!(p2.compress(), P384PointBytes(enc2));
            assert_eq!(p3.compress(), P384PointBytes(enc3));
            assert_eq!(p2.add(p3), P384Point::IDENTITY);
        } else {
            found_off_curve += 1;
        }
    }
    assert!(
        found_off_curve >= 10,
        "expected off-curve x coordinates rejected"
    );
    assert!(
        found_on_curve >= 10,
        "expected on-curve x coordinates accepted"
    );

    // 5. Identity / invalid points injected into ANY Stage B DLEQ point slot must be rejected
    let mut rng = StdRng::seed_from_u64(0x2026_1203_0030);
    let common_lock = Scalar384::random_nonzero(&mut rng);
    let inv_common = common_lock.invert().unwrap();
    let slot_lock = Scalar384::random_nonzero(&mut rng);
    let d_slot = slot_lock.invert().unwrap();
    let g = P384Point::basepoint();
    let q_common = g.mul_scalar(common_lock);
    let f0_pt = g.mul_scalar(d_slot);
    let in_pt = tile_point(0).mul_scalar(common_lock);
    let out_pt = in_pt.mul_scalar(inv_common).mul_scalar(slot_lock);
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

    let bad_pt = P384PointBytes::ZERO;
    assert!(!stage_b_dleq_verify(
        0, 7, &bad_pt, &in_bytes, &out_bytes, &f0_bytes, &proof
    ));
    assert!(!stage_b_dleq_verify(
        0, 7, &q_bytes, &bad_pt, &out_bytes, &f0_bytes, &proof
    ));
    assert!(!stage_b_dleq_verify(
        0, 7, &q_bytes, &in_bytes, &bad_pt, &f0_bytes, &proof
    ));
    assert!(!stage_b_dleq_verify(
        0, 7, &q_bytes, &in_bytes, &out_bytes, &bad_pt, &proof
    ));
}

#[test]
fn p384_non_canonical_scalar_s_ge_n_malleability_rejected() {
    let n_bytes: [u8; 48] = decode_hex_arr(P384_N_HEX);
    let p_bytes: [u8; 48] = decode_hex_arr(P384_P_HEX);
    let n_minus_1 = sub_one_be384(&n_bytes);
    let mut one_be = [0u8; 48];
    one_be[47] = 1;
    let n_plus_1 = checked_add_be384(&n_bytes, &one_be).unwrap();

    // 1. Exact boundary checks around P-384 prime order n
    let s_max = Scalar384::from_bytes_canonical(&P384ScalarBytes(n_minus_1))
        .expect("n - 1 must be accepted as canonical P-384 scalar");
    assert_eq!(s_max.add(Scalar384::ONE), Scalar384::ZERO);
    assert_eq!(
        Scalar384::from_bytes_canonical(&P384ScalarBytes::ZERO),
        Some(Scalar384::ZERO)
    );
    assert!(Scalar384::from_bytes_canonical(&P384ScalarBytes(n_bytes)).is_none());
    assert!(Scalar384::from_bytes_canonical(&P384ScalarBytes(n_plus_1)).is_none());
    assert!(Scalar384::from_bytes_canonical(&P384ScalarBytes(p_bytes)).is_none());
    assert!(Scalar384::from_bytes_canonical(&P384ScalarBytes([0xFF; 48])).is_none());

    // 2. Serde boundary checks for Scalar384
    let ok_json = serde_json::to_string(&n_minus_1.to_vec()).unwrap();
    assert_eq!(serde_json::from_str::<Scalar384>(&ok_json).unwrap(), s_max);
    for bad in [n_bytes, n_plus_1, p_bytes, [0xFFu8; 48]] {
        let bad_json = serde_json::to_string(&bad.to_vec()).unwrap();
        assert!(
            serde_json::from_str::<Scalar384>(&bad_json).is_err(),
            "serde must reject non-canonical Scalar384 >= n"
        );
    }
    assert!(
        serde_json::from_str::<Scalar384>(&serde_json::to_string(&vec![0u8; 47]).unwrap()).is_err()
    );
    assert!(
        serde_json::from_str::<Scalar384>(&serde_json::to_string(&vec![0u8; 49]).unwrap()).is_err()
    );

    // 3. TileSlotProof rejects zero and non-canonical (>= n) unlock scalars
    let locked = vec![tile_point(52).compress(); 136];
    let valid_proof = TileSlotProof {
        slot: 0,
        tid: 52,
        combined_unlock_scalar: Scalar384::ONE.to_bytes(),
    };
    assert!(verify_tile_slot_proof_for_players(&locked, 4, &valid_proof));

    for bad_scalar in [
        P384ScalarBytes::ZERO,
        P384ScalarBytes(n_bytes),
        P384ScalarBytes(n_plus_1),
        P384ScalarBytes([0xFF; P384_SCALAR_BYTES]),
    ] {
        let bad_proof = TileSlotProof {
            slot: 0,
            tid: 52,
            combined_unlock_scalar: bad_scalar,
        };
        assert!(!verify_tile_slot_proof_for_players(&locked, 4, &bad_proof));
    }

    // 4. Stage B DLEQ proof rejects non-canonical (>= n) challenge, resp_d, resp_u
    let mut rng = StdRng::seed_from_u64(0x2026_1203_0040);
    let common_lock = Scalar384::random_nonzero(&mut rng);
    let inv_common = common_lock.invert().unwrap();
    let slot_lock = Scalar384::random_nonzero(&mut rng);
    let d_slot = slot_lock.invert().unwrap();
    let g = P384Point::basepoint();
    let q_common = g.mul_scalar(common_lock);
    let f0_pt = g.mul_scalar(d_slot);
    let in_pt = tile_point(16).mul_scalar(common_lock);
    let out_pt = in_pt.mul_scalar(inv_common).mul_scalar(slot_lock);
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
    bad_c.challenge = P384ScalarBytes(n_bytes);
    assert!(!stage_b_dleq_verify(
        1, 12, &q_bytes, &in_bytes, &out_bytes, &f0_bytes, &bad_c
    ));

    let mut bad_d = proof;
    bad_d.resp_d = P384ScalarBytes(n_plus_1);
    assert!(!stage_b_dleq_verify(
        1, 12, &q_bytes, &in_bytes, &out_bytes, &f0_bytes, &bad_d
    ));

    let mut bad_u = proof;
    bad_u.resp_u = P384ScalarBytes([0xFF; 48]);
    assert!(!stage_b_dleq_verify(
        1, 12, &q_bytes, &in_bytes, &out_bytes, &f0_bytes, &bad_u
    ));
}

fn cbor_roundtrip<T>(value: &T) -> T
where
    T: serde::Serialize + serde::de::DeserializeOwned,
{
    let mut buf = Vec::new();
    ciborium::into_writer(value, &mut buf).expect("CBOR serialize must succeed");
    ciborium::from_reader(buf.as_slice()).expect("CBOR deserialize must succeed")
}

#[test]
fn cbor_binary_serde_roundtrip_for_pqc_keys_sigs_envelopes_and_certs() {
    let mut rng = StdRng::seed_from_u64(0x2026_1203_0050);

    let dsa_kp = MlDsa87Keypair::generate(&mut rng);
    let kem_kp = MlKem1024Keypair::generate(&mut rng);
    let msg = b"bakkai-cbor-binary-roundtrip";
    let sig = dsa_kp.sign(msg);
    let env = pq_seal(
        kem_kp.encaps_key(),
        b"cbor-aad",
        b"secret-payload",
        &mut rng,
    )
    .unwrap();
    let state_hash = sha384_digest(msg);
    let scalar = Scalar384::random_nonzero(&mut rng);
    let pt_bytes = tile_point(52).compress();
    let proof = TileSlotProof {
        slot: 3,
        tid: 52,
        combined_unlock_scalar: scalar.to_bytes(),
    };

    // 1. Primitive CBOR byte-string roundtrips
    let pk_rt: MlDsa87PublicKey = cbor_roundtrip(dsa_kp.public_key());
    let sig_rt: MlDsa87Sig = cbor_roundtrip(&sig);
    let ek_rt: MlKem1024EncapsKey = cbor_roundtrip(kem_kp.encaps_key());
    let ct_rt: MlKem1024Ciphertext = cbor_roundtrip(&env.kem_ciphertext);
    let env_rt: PqSealedEnvelope = cbor_roundtrip(&env);
    let hash_rt: StateHash = cbor_roundtrip(&state_hash);
    let scalar_rt: Scalar384 = cbor_roundtrip(&scalar);
    let pt_rt: P384PointBytes = cbor_roundtrip(&pt_bytes);
    let proof_rt: TileSlotProof = cbor_roundtrip(&proof);

    assert_eq!(pk_rt, *dsa_kp.public_key());
    assert_eq!(sig_rt, sig);
    assert!(ml_dsa87_verify(&pk_rt, msg, &sig_rt));
    assert_eq!(ek_rt, *kem_kp.encaps_key());
    assert_eq!(ct_rt, env.kem_ciphertext);
    assert_eq!(env_rt, env);
    assert_eq!(
        pq_open(&kem_kp, b"cbor-aad", &env_rt).unwrap(),
        b"secret-payload"
    );
    assert_eq!(hash_rt, state_hash);
    assert_eq!(scalar_rt, scalar);
    assert_eq!(pt_rt, pt_bytes);
    assert_eq!(proof_rt, proof);

    // Confirm ML-DSA PK / Sig and ML-KEM EK / CT are encoded as CBOR major-type-2 byte strings
    let mut pk_cbor = Vec::new();
    ciborium::into_writer(dsa_kp.public_key(), &mut pk_cbor).unwrap();
    assert_eq!(
        pk_cbor[0] >> 5,
        2,
        "MlDsa87PublicKey must encode as CBOR byte string (major type 2)"
    );
    let mut sig_cbor = Vec::new();
    ciborium::into_writer(&sig, &mut sig_cbor).unwrap();
    assert_eq!(
        sig_cbor[0] >> 5,
        2,
        "MlDsa87Sig must encode as CBOR byte string (major type 2)"
    );

    // 2. Full P2P wire protocol structures roundtrip in CBOR
    let identity = SeatIdentity {
        seat: 0,
        steam_id64: 76561198000000001,
        is_initial_human: true,
        ml_dsa_pubkey: dsa_kp.public_key().clone(),
        ml_kem_encaps_key: kem_kp.encaps_key().clone(),
    };
    assert_eq!(cbor_roundtrip(&identity), identity);

    let qc = QuorumCertificate {
        epoch: 1,
        revision: 7,
        state_hash,
        votes: vec![QuorumVote {
            voter_seat: 0,
            epoch: 1,
            revision: 7,
            state_hash,
            signature: sig.clone(),
        }],
    };
    assert_eq!(cbor_roundtrip(&qc), qc);

    let epoch_cert = EpochChangeCert {
        new_epoch: 2,
        at_revision: 7,
        offline_seats_mask: 0b0001,
        threshold_after: 2,
        votes: vec![(1, sig.clone())],
    };
    assert_eq!(cbor_roundtrip(&epoch_cert), epoch_cert);

    let slash = SlashEvidence {
        match_id: "cbor-room".to_owned(),
        epoch: 1,
        revision: 7,
        culprit_seat: 2,
        kind: CheatKind::InvalidSignature,
        detail: "forged".to_owned(),
        offending_payload: Vec::new(),
        witness_signatures: vec![(0, sig.clone())],
    };
    assert_eq!(cbor_roundtrip(&slash), slash);

    let action = VerifiedSeatAction::Discard {
        seat: 0,
        proof,
        tsumogiri: true,
        declare_riichi: false,
        signature: sig,
    };
    assert_eq!(cbor_roundtrip(&action), action);

    // 3. Negative CBOR checks: wrong byte-string lengths, integer arrays, invalid KEM EK, non-canonical scalar
    let mut short_bytes_cbor = Vec::new();
    ciborium::into_writer(
        &ciborium::Value::Bytes(vec![0u8; 16]),
        &mut short_bytes_cbor,
    )
    .unwrap();
    assert!(ciborium::from_reader::<MlDsa87PublicKey, _>(short_bytes_cbor.as_slice()).is_err());
    assert!(ciborium::from_reader::<MlDsa87Sig, _>(short_bytes_cbor.as_slice()).is_err());
    assert!(ciborium::from_reader::<MlKem1024EncapsKey, _>(short_bytes_cbor.as_slice()).is_err());
    assert!(ciborium::from_reader::<MlKem1024Ciphertext, _>(short_bytes_cbor.as_slice()).is_err());
    assert!(ciborium::from_reader::<StateHash, _>(short_bytes_cbor.as_slice()).is_err());
    assert!(ciborium::from_reader::<Scalar384, _>(short_bytes_cbor.as_slice()).is_err());

    let mut int_array_pk_cbor = Vec::new();
    ciborium::into_writer(
        &dsa_kp.public_key().as_bytes().to_vec(),
        &mut int_array_pk_cbor,
    )
    .unwrap();
    assert!(
        ciborium::from_reader::<MlDsa87PublicKey, _>(int_array_pk_cbor.as_slice()).is_err(),
        "CBOR integer array must not deserialize into MlDsa87PublicKey expecting a byte string"
    );

    let mut bad_kem_ek_cbor = Vec::new();
    ciborium::into_writer(
        &ciborium::Value::Bytes(vec![0xFFu8; ML_KEM_1024_EK_BYTES]),
        &mut bad_kem_ek_cbor,
    )
    .unwrap();
    assert!(
        ciborium::from_reader::<MlKem1024EncapsKey, _>(bad_kem_ek_cbor.as_slice()).is_err(),
        "CBOR must reject invalid ML-KEM-1024 encapsulation key (coeff >= 3329)"
    );

    let mut bad_scalar_cbor = Vec::new();
    ciborium::into_writer(
        &ciborium::Value::Bytes(vec![0xFFu8; P384_SCALAR_BYTES]),
        &mut bad_scalar_cbor,
    )
    .unwrap();
    assert!(
        ciborium::from_reader::<Scalar384, _>(bad_scalar_cbor.as_slice()).is_err(),
        "CBOR must reject non-canonical Scalar384 >= n"
    );
}

#[test]
fn feldman_allows_identity_coefficient_commitments_without_relaxing_wall_checks() {
    let mut rng = StdRng::seed_from_u64(0x2026_1203_0060);

    // 1. Control: 2-of-3 split with secret = 1 -> 3/3 shares verify and reconstruct 1
    let (shares_one, commits_one) = shamir_split_feldman(Scalar384::ONE, 2, &[1, 2, 3], &mut rng);
    assert_eq!(
        shares_one
            .iter()
            .filter(|&&(x, sh)| verify_feldman_share(x, sh, &commits_one))
            .count(),
        3
    );
    assert_eq!(
        shamir_reconstruct(&shares_one[0..2]).unwrap(),
        Scalar384::ONE
    );

    // 2. Zero secret: 2-of-3 split with secret = 0 produces identity commitment F_0 = O;
    //    all 3/3 shares MUST verify and reconstruct 0!
    let (shares_zero, commits_zero) =
        shamir_split_feldman(Scalar384::ZERO, 2, &[1, 2, 3], &mut rng);
    assert_eq!(commits_zero[0], P384PointBytes::ZERO);
    assert_eq!(
        shares_zero
            .iter()
            .filter(|&&(x, sh)| verify_feldman_share(x, sh, &commits_zero))
            .count(),
        3,
        "all 3/3 Feldman shares for secret=0 must verify"
    );
    assert_eq!(
        shamir_reconstruct(&shares_zero[0..2]).unwrap(),
        Scalar384::ZERO
    );
    assert_eq!(
        shamir_reconstruct(&shares_zero[1..3]).unwrap(),
        Scalar384::ZERO
    );

    // 3. Threshold 1 with secret = 0 -> 3/3 shares verify
    let (shares_t1, commits_t1) = shamir_split_feldman(Scalar384::ZERO, 1, &[1, 2, 3], &mut rng);
    assert_eq!(commits_t1, vec![P384PointBytes::ZERO]);
    assert!(
        shares_t1
            .iter()
            .all(|&(x, sh)| verify_feldman_share(x, sh, &commits_t1))
    );

    // 4. Proactive resharing when an individual peer's share evaluates to 0 (causing sub_commits[0] == O)
    let c1 = Scalar384::random_nonzero(&mut rng);
    let secret_with_zero_share1 = c1.neg(); // f(x) = -c1 + c1*x => f(1) = 0, f(2) = c1, f(3) = 2*c1
    let orig_commits = vec![
        P384Point::mul_basepoint(secret_with_zero_share1).compress(),
        P384Point::mul_basepoint(c1).compress(),
    ];
    let share_x1 = Scalar384::ZERO;
    let share_x2 = c1;
    assert!(verify_feldman_share(1, share_x1, &orig_commits));
    assert!(verify_feldman_share(2, share_x2, &orig_commits));

    let quorum = [1u8, 2u8];
    let (subs1, sub_c1) =
        reshare_generate_subshares(1, share_x1, &quorum, 2, &quorum, &mut rng).unwrap();
    let (subs2, sub_c2) =
        reshare_generate_subshares(2, share_x2, &quorum, 2, &quorum, &mut rng).unwrap();
    assert_eq!(sub_c1[0], P384PointBytes::ZERO);
    assert!(verify_reshared_subshare(
        1,
        &quorum,
        &orig_commits,
        &sub_c1,
        1,
        subs1[0].1
    ));
    assert!(verify_reshared_subshare(
        1,
        &quorum,
        &orig_commits,
        &sub_c1,
        2,
        subs1[1].1
    ));
    assert!(verify_reshared_subshare(
        2,
        &quorum,
        &orig_commits,
        &sub_c2,
        1,
        subs2[0].1
    ));
    assert!(verify_reshared_subshare(
        2,
        &quorum,
        &orig_commits,
        &sub_c2,
        2,
        subs2[1].1
    ));

    let (new_sh1, new_com) = combine_reshared_packages(
        &[subs1[0].1, subs2[0].1],
        &[sub_c1.clone(), sub_c2.clone()],
        orig_commits[0],
    )
    .unwrap();
    let (new_sh2, _) = combine_reshared_packages(
        &[subs1[1].1, subs2[1].1],
        &[sub_c1, sub_c2],
        orig_commits[0],
    )
    .unwrap();
    assert!(verify_feldman_share(1, new_sh1, &new_com));
    assert!(verify_feldman_share(2, new_sh2, &new_com));
    assert_eq!(
        shamir_reconstruct(&[(1, new_sh1), (2, new_sh2)]).unwrap(),
        secret_with_zero_share1
    );

    // 5. Non-canonical 0x00-prefixed bytes MUST still be rejected by Feldman evaluation!
    let mut non_canon_zero = P384PointBytes::ZERO;
    non_canon_zero.0[48] = 1;
    assert!(eval_feldman_point(&[non_canon_zero, commits_zero[1]], 1).is_none());
    assert!(!verify_feldman_share(
        1,
        shares_zero[0].1,
        &[non_canon_zero, commits_zero[1]]
    ));

    // 6. Encrypted wall points, tile proofs, and revealed unlock scalars MUST still strictly reject identity!
    assert!(P384Point::decompress(&P384PointBytes::ZERO).is_none());
    assert!(!verify_revealed_scalar(
        Scalar384::ZERO,
        &P384PointBytes::ZERO
    ));

    let mut bad_deck: Vec<P384PointBytes> = (0..136u8).map(|t| tile_point(t).compress()).collect();
    bad_deck[0] = P384PointBytes::ZERO;
    assert_eq!(
        validate_encrypted_deck(&bad_deck, 136),
        Err(MentalDeckError::MalformedCurvePoint { slot: 0 })
    );
    let proof_zero_wall = TileSlotProof {
        slot: 0,
        tid: 0,
        combined_unlock_scalar: Scalar384::ONE.to_bytes(),
    };
    assert!(!verify_tile_slot_proof_for_players(
        &bad_deck,
        4,
        &proof_zero_wall
    ));

    // 7. Scalar384::zeroize wipes value cleanly via underlying p384::Scalar::zeroize
    let mut secret_scalar = Scalar384::random_nonzero(&mut rng);
    assert!(!secret_scalar.is_zero());
    secret_scalar.zeroize();
    assert_eq!(secret_scalar, Scalar384::ZERO);
    assert_eq!(secret_scalar.to_bytes(), P384ScalarBytes::ZERO);
}

#[test]
fn feldman_rejects_threshold_downgrade_in_escrow_and_reshare() {
    let mut rng = StdRng::seed_from_u64(0x2026_1203_0070);

    // 1. Direct Feldman checks: zero non-constant terms must be rejected for any t >= 2
    let secret = Scalar384::random_nonzero(&mut rng);
    let c1 = Scalar384::random_nonzero(&mut rng);
    let c2 = Scalar384::random_nonzero(&mut rng);
    let f0 = P384Point::mul_basepoint(secret).compress();
    let f1 = P384Point::mul_basepoint(c1).compress();
    let f2 = P384Point::mul_basepoint(c2).compress();

    // Declared t = 2, constant polynomial f(x) = secret + 0*x (1 share would suffice)
    let degenerate_t2 = vec![f0, P384PointBytes::ZERO];
    assert!(eval_feldman_point(&degenerate_t2, 1).is_none());
    assert!(!verify_feldman_share(1, secret, &degenerate_t2));

    // Declared t = 3, zero leading term f(x) = secret + c1*x + 0*x^2 (2 shares suffice)
    let degenerate_t3_lead = vec![f0, f1, P384PointBytes::ZERO];
    assert!(eval_feldman_point(&degenerate_t3_lead, 2).is_none());
    assert!(!verify_feldman_share(
        2,
        secret.add(c1.mul(Scalar384::from_u64(2))),
        &degenerate_t3_lead
    ));

    // Declared t = 3, zero linear term f(x) = secret + 0*x + c2*x^2 (public F_1 = O leaks a_1 = 0,
    // allowing 2 shares to solve y_i = a_0 + a_2 * x_i^2 for a_0!)
    let degenerate_t3_mid = vec![f0, P384PointBytes::ZERO, f2];
    assert!(eval_feldman_point(&degenerate_t3_mid, 2).is_none());
    assert!(!verify_feldman_share(
        2,
        secret.add(c2.mul(Scalar384::from_u64(4))),
        &degenerate_t3_mid
    ));

    // 2. Unit-level reshare verification & combination: reject single-sender zero higher term AND
    //    cross-sender cancellation to identity while preserving zero-secret support.
    let (shares_2of3, orig_commits_2of3) = shamir_split_feldman(secret, 2, &[1, 2, 3], &mut rng);
    let quorum = [1u8, 2u8];
    let lam1 = lagrange_coeff_at_zero(1, &quorum).unwrap();
    let lam2 = lagrange_coeff_at_zero(2, &quorum).unwrap();
    let a1_0 = lam1.mul(shares_2of3[0].1);
    let a2_0 = lam2.mul(shares_2of3[1].1);

    // Single sender submitting constant sub-polynomial for new_t = 2 must fail verify_reshared_subshare
    let bad_sub_c = vec![
        P384Point::mul_basepoint(a1_0).compress(),
        P384PointBytes::ZERO,
    ];
    assert!(!verify_reshared_subshare(
        1,
        &quorum,
        &orig_commits_2of3,
        &bad_sub_c,
        1,
        a1_0
    ));

    // Two senders whose degree-1 terms cancel (r + (-r) = 0): each passes verify_reshared_subshare
    // individually, but combine_reshared_packages MUST reject the cancelled degree-1 commitment!
    let r = Scalar384::random_nonzero(&mut rng);
    let sub_c1_cancel = vec![
        P384Point::mul_basepoint(a1_0).compress(),
        P384Point::mul_basepoint(r).compress(),
    ];
    let sub_c2_cancel = vec![
        P384Point::mul_basepoint(a2_0).compress(),
        P384Point::mul_basepoint(r.neg()).compress(),
    ];
    let sub1_for_1 = a1_0.add(r);
    let sub2_for_1 = a2_0.add(r.neg());
    assert!(verify_reshared_subshare(
        1,
        &quorum,
        &orig_commits_2of3,
        &sub_c1_cancel,
        1,
        sub1_for_1
    ));
    assert!(verify_reshared_subshare(
        2,
        &quorum,
        &orig_commits_2of3,
        &sub_c2_cancel,
        1,
        sub2_for_1
    ));
    assert!(
        combine_reshared_packages(
            &[sub1_for_1, sub2_for_1],
            &[sub_c1_cancel, sub_c2_cancel],
            orig_commits_2of3[0],
        )
        .is_none(),
        "combine_reshared_packages must reject cancelled degree-1 commitment (t=2 -> t=1)"
    );

    // Declared new_t = 3: reject cancellation on EITHER degree 2 (leading) OR degree 1 (intermediate)
    let r2 = Scalar384::random_nonzero(&mut rng);
    let sub_c1_t3_lead = vec![
        P384Point::mul_basepoint(a1_0).compress(),
        P384Point::mul_basepoint(r).compress(),
        P384Point::mul_basepoint(r2).compress(),
    ];
    let sub_c2_t3_lead = vec![
        P384Point::mul_basepoint(a2_0).compress(),
        P384Point::mul_basepoint(r).compress(),
        P384Point::mul_basepoint(r2.neg()).compress(),
    ];
    assert!(
        combine_reshared_packages(
            &[sub1_for_1, sub2_for_1],
            &[sub_c1_t3_lead, sub_c2_t3_lead],
            orig_commits_2of3[0],
        )
        .is_none(),
        "combine_reshared_packages must reject cancelled degree-2 commitment"
    );
    let sub_c1_t3_mid = vec![
        P384Point::mul_basepoint(a1_0).compress(),
        P384Point::mul_basepoint(r).compress(),
        P384Point::mul_basepoint(r2).compress(),
    ];
    let sub_c2_t3_mid = vec![
        P384Point::mul_basepoint(a2_0).compress(),
        P384Point::mul_basepoint(r.neg()).compress(),
        P384Point::mul_basepoint(r2).compress(),
    ];
    assert!(
        combine_reshared_packages(
            &[sub1_for_1, sub2_for_1],
            &[sub_c1_t3_mid, sub_c2_t3_mid],
            orig_commits_2of3[0],
        )
        .is_none(),
        "combine_reshared_packages must reject cancelled degree-1 commitment in t=3"
    );

    // Control: zero-secret reshare (orig_commit_zero == O) with non-cancelling degree-1 MUST succeed
    let (z_shares, z_commits) = shamir_split_feldman(Scalar384::ZERO, 2, &[1, 2, 3], &mut rng);
    assert_eq!(z_commits[0], P384PointBytes::ZERO);
    let (z_subs1, z_sub_c1) =
        reshare_generate_subshares(1, z_shares[0].1, &quorum, 2, &quorum, &mut rng).unwrap();
    let (z_subs2, z_sub_c2) =
        reshare_generate_subshares(2, z_shares[1].1, &quorum, 2, &quorum, &mut rng).unwrap();
    let (z_new1, z_new_com) = combine_reshared_packages(
        &[z_subs1[0].1, z_subs2[0].1],
        &[z_sub_c1.clone(), z_sub_c2.clone()],
        P384PointBytes::ZERO,
    )
    .expect("zero-secret reshare with full degree must succeed");
    let (z_new2, _) = combine_reshared_packages(
        &[z_subs1[1].1, z_subs2[1].1],
        &[z_sub_c1, z_sub_c2],
        P384PointBytes::ZERO,
    )
    .unwrap();
    assert_eq!(z_new_com[0], P384PointBytes::ZERO);
    assert!(verify_feldman_share(1, z_new1, &z_new_com));
    assert!(verify_feldman_share(2, z_new2, &z_new_com));
    assert_eq!(
        shamir_reconstruct(&[(1, z_new1), (2, z_new2)]).unwrap(),
        Scalar384::ZERO
    );

    // 3. End-to-end MentalDeckPeer::receive_and_verify_escrow rejects threshold-downgraded escrow
    //    even when Stage B DLEQ for c_vec[0] passes and the share matches the constant polynomial!
    let humans = vec![0u8, 1u8, 2u8];
    let mut peer0 = MentalDeckPeer::try_new(0, 3, humans.clone(), &mut rng).unwrap();
    let mut peer1 = MentalDeckPeer::try_new(1, 3, humans.clone(), &mut rng).unwrap();
    let mut peer2 = MentalDeckPeer::try_new(2, 3, humans.clone(), &mut rng).unwrap();

    let basis = initial_basis_deck(3);
    let stage_a = peer0
        .round1_shuffle_and_common_lock(&basis, &mut rng)
        .unwrap();
    let (stage_b_out, orig_bundle_t2, orig_pkgs_t2) = peer0
        .round2_apply_slot_locks_and_escrow(&stage_a, 2, &mut rng)
        .unwrap();

    // Tamper slot 5 to constant polynomial [F_0, O] with share = d_5 (effective threshold 1 < 2)
    let mut bad_bundle_t2 = orig_bundle_t2.clone();
    let mut bad_pkg1_t2 = orig_pkgs_t2[1].clone();
    bad_bundle_t2.slot_commits[5][1] = P384PointBytes::ZERO;
    bad_pkg1_t2.slot_shares[5] = peer0.reveal_own_unlock_scalar(5);
    assert_eq!(
        peer1.receive_and_verify_escrow(&bad_bundle_t2, &bad_pkg1_t2, 2, &stage_a, &stage_b_out),
        Err(MentalDeckError::InvalidEscrowCommitment {
            culprit_seat: 0,
            slot: 5,
        })
    );

    // Also test declared threshold = 3 with zero linear term [F_0, O, F_2] and zero leading term [F_0, F_1, O]
    let (stage_b_out_t3, orig_bundle_t3, orig_pkgs_t3) = peer0
        .round2_apply_slot_locks_and_escrow(&stage_a, 3, &mut rng)
        .unwrap();
    let d3 = Scalar384::from_bytes_canonical(&peer0.reveal_own_unlock_scalar(3)).unwrap();
    let mut bad_bundle_t3_mid = orig_bundle_t3.clone();
    let mut bad_pkg1_t3_mid = orig_pkgs_t3[1].clone();
    let c2_slot3 = Scalar384::random_nonzero(&mut rng);
    bad_bundle_t3_mid.slot_commits[3][1] = P384PointBytes::ZERO;
    bad_bundle_t3_mid.slot_commits[3][2] = P384Point::mul_basepoint(c2_slot3).compress();
    // x = seat 1 + 1 = 2 => f(2) = d3 + 0*2 + c2*4
    bad_pkg1_t3_mid.slot_shares[3] = d3.add(c2_slot3.mul(Scalar384::from_u64(4))).to_bytes();
    assert_eq!(
        peer1.receive_and_verify_escrow(
            &bad_bundle_t3_mid,
            &bad_pkg1_t3_mid,
            3,
            &stage_a,
            &stage_b_out_t3
        ),
        Err(MentalDeckError::InvalidEscrowCommitment {
            culprit_seat: 0,
            slot: 3,
        })
    );

    let mut bad_bundle_t3_lead = orig_bundle_t3;
    let mut bad_pkg1_t3_lead = orig_pkgs_t3[1].clone();
    let c1_slot3 = Scalar384::random_nonzero(&mut rng);
    bad_bundle_t3_lead.slot_commits[3][1] = P384Point::mul_basepoint(c1_slot3).compress();
    bad_bundle_t3_lead.slot_commits[3][2] = P384PointBytes::ZERO;
    bad_pkg1_t3_lead.slot_shares[3] = d3.add(c1_slot3.mul(Scalar384::from_u64(2))).to_bytes();
    assert_eq!(
        peer1.receive_and_verify_escrow(
            &bad_bundle_t3_lead,
            &bad_pkg1_t3_lead,
            3,
            &stage_a,
            &stage_b_out_t3
        ),
        Err(MentalDeckError::InvalidEscrowCommitment {
            culprit_seat: 0,
            slot: 3,
        })
    );

    // 4. End-to-end MentalDeckPeer::apply_proactive_reshare rejects cancelling non-constant terms
    //    and preserves existing valid escrow state on rejection!
    peer1
        .receive_and_verify_escrow(&orig_bundle_t2, &orig_pkgs_t2[1], 2, &stage_a, &stage_b_out)
        .unwrap();
    peer2
        .receive_and_verify_escrow(&orig_bundle_t2, &orig_pkgs_t2[2], 2, &stage_a, &stage_b_out)
        .unwrap();

    let (x1, sh1_bytes) = peer1.export_offline_slot_share(0, 7).unwrap();
    let (x2, sh2_bytes) = peer2.export_offline_slot_share(0, 7).unwrap();
    assert_eq!((x1, x2), (2, 3));
    let sh1 = Scalar384::from_bytes_canonical(&sh1_bytes).unwrap();
    let sh2 = Scalar384::from_bytes_canonical(&sh2_bytes).unwrap();
    let q_xs = [2u8, 3u8];
    let add1 = lagrange_coeff_at_zero(2, &q_xs).unwrap().mul(sh1);
    let add2 = lagrange_coeff_at_zero(3, &q_xs).unwrap().mul(sh2);
    let cancel_coeff = Scalar384::random_nonzero(&mut rng);
    let recv_x = Scalar384::from_u64(2); // peer1 has x = seat 1 + 1 = 2

    let pkg1_for_peer1 = ProactiveResharePackage {
        offline_seat: 0,
        sender_seat: 1,
        receiver_seat: 1,
        new_threshold: 2,
        unopened_entries: vec![(
            7,
            add1.add(cancel_coeff.mul(recv_x)).to_bytes(),
            vec![
                P384Point::mul_basepoint(add1).compress(),
                P384Point::mul_basepoint(cancel_coeff).compress(),
            ],
        )],
    };
    let pkg2_for_peer1 = ProactiveResharePackage {
        offline_seat: 0,
        sender_seat: 2,
        receiver_seat: 1,
        new_threshold: 2,
        unopened_entries: vec![(
            7,
            add2.add(cancel_coeff.neg().mul(recv_x)).to_bytes(),
            vec![
                P384Point::mul_basepoint(add2).compress(),
                P384Point::mul_basepoint(cancel_coeff.neg()).compress(),
            ],
        )],
    };

    // H6: Pass explicit expected_new_threshold and expected_unopened_slots; cross-sender
    // cancellation returns a dedicated non-framing error instead of blaming `offline_seat`.
    assert_eq!(
        peer1.apply_proactive_reshare(0, &[1, 2], 2, &[7], &[pkg1_for_peer1, pkg2_for_peer1]),
        Err(MentalDeckError::ReshareCommitmentCancellation { slot: 7 })
    );
    // Stored escrow must remain intact and still reconstruct peer0's real unlock scalar for slot 7
    assert_eq!(peer1.threshold_for_owner(0), Some(2));
    let recovered = peer1
        .reconstruct_offline_unlock_scalar(0, 7, &[(x1, sh1_bytes), (x2, sh2_bytes)])
        .unwrap();
    assert_eq!(recovered.to_bytes(), peer0.reveal_own_unlock_scalar(7));
}
