use arena_lut::bitpack::EventOpcode;
use arena_lut::rule::GameRule;
use arena_p2p::crypto::{
    Scalar25519, combine_reshared_packages, ed25519_verify, lagrange_coeff_at_zero,
    shamir_split_feldman, tile_point,
};
use arena_p2p::{
    MentalDeckPeer, P2pMatchSession, TileSlotProof, verify_tile_slot_proof_for_players,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

#[test]
fn p0_ed25519_rejects_small_order_keys_and_non_canonical_scalars() {
    // Identity point [1, 0, ..., 0] and low-order torsion point [0; 32] MUST be rejected
    let identity_pk = {
        let mut b = [0u8; 32];
        b[0] = 1;
        b
    };
    let torsion_pk = [0u8; 32];
    let mut forged_sig = [0u8; 64];
    forged_sig[0] = 1; // R = identity, s = 0
    assert!(!ed25519_verify(&identity_pk, b"hello", &forged_sig));
    assert!(!ed25519_verify(&torsion_pk, b"hello", &forged_sig));

    // Non-canonical scalar bytes (>= L) must be rejected on deserialization
    let non_canon_json = serde_json::to_string(&vec![255u8; 32]).unwrap();
    assert!(
        serde_json::from_str::<Scalar25519>(&non_canon_json).is_err(),
        "non-canonical Scalar25519 bytes must fail deserialization"
    );
}

#[test]
fn p0_stage_b_dleq_rejects_tampering_and_sanma_rejects_manzu_2_to_8() {
    let mut rng = StdRng::seed_from_u64(0x2026_1202_0001);
    let seats = vec![0u8, 1u8];
    let mut p0 = MentalDeckPeer::new(0, 3, seats.clone(), &mut rng);
    let mut p1 = MentalDeckPeer::new(1, 3, seats, &mut rng);

    let init_deck: Vec<[u8; 32]> = arena_p2p::mental_deck::canonical_tile_ids(3)
        .into_iter()
        .map(|tid| tile_point(tid).compress())
        .collect();
    let d1 = p0.round1_shuffle_and_common_lock(&init_deck, &mut rng).unwrap();
    let d2 = p1.round1_shuffle_and_common_lock(&d1, &mut rng).unwrap();

    let (after_p0, mut commits0, pkgs0) = p0
        .round2_apply_slot_locks_and_escrow(&d2, 2, &mut rng)
        .unwrap();

    // Tamper Stage B DLEQ proof challenge for slot 0 -> must be rejected by receiver
    commits0.slot_dleq_proofs[0].challenge[0] ^= 0x01;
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
        combined_unlock_scalar: Scalar25519::ONE.to_bytes(),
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

    let secret = Scalar25519::random_nonzero(&mut rng);
    let (shares, commits) = shamir_split_feldman(secret, 2, &[1, 2, 3], &mut rng);

    // Valid proactive reshare (2,3) -> (2,2) using quorum [1, 2]
    let l1 = lagrange_coeff_at_zero(1, &[1, 2]).unwrap();
    let l2 = lagrange_coeff_at_zero(2, &[1, 2]).unwrap();
    let (sub1, mut c1) = shamir_split_feldman(l1.mul(shares[0].1), 2, &[1, 2], &mut rng);
    let (sub2, c2) = shamir_split_feldman(l2.mul(shares[1].1), 2, &[1, 2], &mut rng);

    // Tamper sub-commitment F0 so sum(sub_F0) != orig_F0 -> must be rejected!
    c1[0] = tile_point(0).compress();
    let res = combine_reshared_packages(&[sub1[0].1, sub2[0].1], &[c1, c2], commits[0]);
    assert!(res.is_none(), "tampered reshare F0 commitment sum must be rejected");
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
        session.handle_peer_disconnect(3, &[0, 0, 0], &mut rng).is_err(),
        "duplicate voters must not satisfy quorum"
    );

    // Invalid seat must fail cleanly without panicking
    assert!(session.handle_peer_disconnect(99, &[0, 1, 2], &mut rng).is_err());
}
