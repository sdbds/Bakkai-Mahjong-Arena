use arena_lut::bitpack::EventOpcode;
use arena_lut::rule::GameRule;
use arena_p2p::crypto::{
    ML_DSA_87_PK_BYTES, ML_DSA_87_SIG_BYTES, ML_KEM_1024_EK_BYTES, MlDsa87Keypair,
    MlDsa87PublicKey, MlDsa87Sig, MlKem1024EncapsKey, MlKem1024Keypair, P384_SCALAR_BYTES,
    P384PointBytes, Scalar384, combine_reshared_packages, lagrange_coeff_at_zero, ml_dsa87_verify,
    ml_dsa87_verify_with_context, pq_open, pq_seal, shamir_split_feldman, tile_point,
};
use arena_p2p::{
    MentalDeckPeer, P2pMatchSession, TileSlotProof, verify_tile_slot_proof_for_players,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

#[test]
fn p0_mldsa87_mlkem1024_and_scalar384_reject_forgeries_and_non_canonical_inputs() {
    let mut rng = StdRng::seed_from_u64(0x2026_1203_0010);

    // 1. ML-DSA-87 must reject zero-filled / all-FF forged signatures and wrong contexts
    let dsa_kp = MlDsa87Keypair::generate(&mut rng);
    let zero_pk = MlDsa87PublicKey::from_bytes(vec![0u8; ML_DSA_87_PK_BYTES]).unwrap();
    let zero_sig = MlDsa87Sig::zero_placeholder();
    let ff_sig = MlDsa87Sig::from_bytes(vec![0xFFu8; ML_DSA_87_SIG_BYTES]).unwrap();
    assert!(!ml_dsa87_verify(dsa_kp.public_key(), b"hello", &zero_sig));
    assert!(!ml_dsa87_verify(dsa_kp.public_key(), b"hello", &ff_sig));
    assert!(!ml_dsa87_verify(&zero_pk, b"hello", &zero_sig));

    let valid_sig = dsa_kp.sign(b"hello");
    assert!(ml_dsa87_verify(dsa_kp.public_key(), b"hello", &valid_sig));
    assert!(!ml_dsa87_verify_with_context(
        dsa_kp.public_key(),
        b"hello",
        b"",
        &valid_sig
    ));

    // 2. ML-KEM-1024 must reject non-canonical encapsulation keys (coeff >= 3329) and tampered envelopes
    assert!(
        MlKem1024EncapsKey::from_bytes(vec![0xFFu8; ML_KEM_1024_EK_BYTES]).is_none(),
        "ML-KEM-1024 must reject malformed encapsulation key with coefficients >= 3329"
    );
    let kem_kp = MlKem1024Keypair::generate(&mut rng);
    let wrong_kp = MlKem1024Keypair::generate(&mut rng);
    let env = pq_seal(kem_kp.encaps_key(), b"aad-v1", b"secret-share", &mut rng).unwrap();
    assert_eq!(pq_open(&kem_kp, b"aad-v1", &env).unwrap(), b"secret-share");
    assert!(pq_open(&wrong_kp, b"aad-v1", &env).is_none());
    assert!(pq_open(&kem_kp, b"aad-v2", &env).is_none());

    // 3. Non-canonical P-384 scalar bytes (>= n) must be rejected on deserialization
    let non_canon_json = serde_json::to_string(&vec![255u8; P384_SCALAR_BYTES]).unwrap();
    assert!(
        serde_json::from_str::<Scalar384>(&non_canon_json).is_err(),
        "non-canonical Scalar384 bytes must fail deserialization"
    );
}

#[test]
fn p0_stage_b_dleq_rejects_tampering_and_sanma_rejects_manzu_2_to_8() {
    let mut rng = StdRng::seed_from_u64(0x2026_1202_0001);
    let seats = vec![0u8, 1u8];
    let mut p0 = MentalDeckPeer::new(0, 3, seats.clone(), &mut rng);
    let mut p1 = MentalDeckPeer::new(1, 3, seats, &mut rng);

    let init_deck: Vec<P384PointBytes> = arena_p2p::mental_deck::canonical_tile_ids(3)
        .into_iter()
        .map(|tid| tile_point(tid).compress())
        .collect();
    let d1 = p0
        .round1_shuffle_and_common_lock(&init_deck, &mut rng)
        .unwrap();
    let d2 = p1.round1_shuffle_and_common_lock(&d1, &mut rng).unwrap();

    let (after_p0, mut commits0, pkgs0) = p0
        .round2_apply_slot_locks_and_escrow(&d2, 2, &mut rng)
        .unwrap();

    // Tamper Stage B DLEQ proof challenge for slot 0 -> must be rejected by receiver
    commits0.slot_dleq_proofs[0].challenge.0[0] ^= 0x01;
    let err = p1.receive_and_verify_escrow(&commits0, &pkgs0[1], 2, &d2, &after_p0);
    assert!(
        err.is_err(),
        "tampered Stage B DLEQ proof for slot 0 must be rejected"
    );

    // Sanma tile proof verification MUST reject 2m..8m (tid 4..32)
    let fake_2m_deck = vec![tile_point(4).compress(); 108];
    let proof_2m = TileSlotProof {
        slot: 0,
        tid: 4,
        combined_unlock_scalar: Scalar384::ONE.to_bytes(),
    };
    assert!(
        !verify_tile_slot_proof_for_players(&fake_2m_deck, 3, &proof_2m),
        "Sanma proof check must reject 2m (tid=4)"
    );
}

#[test]
fn p0_lagrange_and_reshare_reject_duplicates_and_bad_f0_sum() {
    let mut rng = StdRng::seed_from_u64(0x2026_1202_0002);
    assert!(lagrange_coeff_at_zero(1, &[1, 1]).is_none());
    assert!(lagrange_coeff_at_zero(1, &[0, 1]).is_none());
    assert!(lagrange_coeff_at_zero(3, &[1, 2]).is_none());

    let secret = Scalar384::random_nonzero(&mut rng);
    let (shares, commits) = shamir_split_feldman(secret, 2, &[1, 2, 3], &mut rng);

    // Valid proactive reshare (2,3) -> (2,2) using quorum [1, 2]
    let l1 = lagrange_coeff_at_zero(1, &[1, 2]).unwrap();
    let l2 = lagrange_coeff_at_zero(2, &[1, 2]).unwrap();
    let (sub1, mut c1) = shamir_split_feldman(l1.mul(shares[0].1), 2, &[1, 2], &mut rng);
    let (sub2, c2) = shamir_split_feldman(l2.mul(shares[1].1), 2, &[1, 2], &mut rng);

    // Tamper sub-commitment F0 so sum(sub_F0) != orig_F0 -> must be rejected!
    c1[0] = tile_point(0).compress();
    let res = combine_reshared_packages(&[sub1[0].1, sub2[0].1], &[c1, c2], commits[0]);
    assert!(
        res.is_none(),
        "tampered reshare F0 commitment sum must be rejected"
    );
}

#[test]
fn p0_live_board_masks_draws_and_disconnect_validates_and_dedups_voters() {
    let mut rng = StdRng::seed_from_u64(0x2026_1202_0003);
    let mut session = P2pMatchSession::new_table(
        "p0-mask-test",
        4,
        "single",
        GameRule::default_tenhou(),
        &[0, 1, 2, 3],
        &mut rng,
    )
    .unwrap();

    // Verify all opening quorum checkpoint votes carry exact ML-DSA-87 signatures
    assert!(!session.quorum_log.is_empty());
    assert_eq!(session.quorum_log[0].votes.len(), 4);
    for vote in &session.quorum_log[0].votes {
        assert_eq!(vote.signature.as_bytes().len(), ML_DSA_87_SIG_BYTES);
    }

    // Opening draw event word MUST mask tid as 0xFF (no plaintext wall leak in public EventWord32)
    let draw_words: Vec<_> = session
        .board
        .event_words
        .iter()
        .copied()
        .filter(|w| w.opcode() == EventOpcode::Tsumo)
        .collect();
    assert!(!draw_words.is_empty());
    assert!(
        draw_words.iter().all(|w| w.tid() == 0xFF),
        "live board.event_words must mask concealed draw tile IDs with 0xFF"
    );

    // Duplicate voter seats must NOT satisfy quorum (deduped [0, 0, 0] -> only 1 unique voter < 3)
    assert!(
        session
            .handle_peer_disconnect(3, &[0, 0, 0], &mut rng)
            .is_err(),
        "duplicate voters must not satisfy quorum"
    );

    // Invalid seat must fail cleanly without panicking
    assert!(
        session
            .handle_peer_disconnect(99, &[0, 1, 2], &mut rng)
            .is_err()
    );
}
