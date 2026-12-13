use arena_lut::bitpack::{EventOpcode, EventWord32};
use arena_lut::rule::GameRule;
use arena_lut::types::{Meld, MeldType};
use arena_p2p::crypto::{
    ML_DSA_87_PK_BYTES, ML_DSA_87_SIG_BYTES, ML_KEM_1024_EK_BYTES, MlDsa87Keypair,
    MlDsa87PublicKey, MlDsa87Sig, MlKem1024EncapsKey, MlKem1024Keypair, P384_SCALAR_BYTES,
    P384Point, P384PointBytes, P384ScalarBytes, Scalar384, StateHash, combine_reshared_packages,
    lagrange_coeff_at_zero, ml_dsa87_verify, ml_dsa87_verify_with_context, pq_open,
    pq_open_authenticated, pq_seal, pq_seal_authenticated, reshare_generate_subshares,
    shamir_split_feldman, stage_b_dleq_prove_with_context, stage_b_dleq_verify_with_context,
    tile_point, try_tile_point,
};
use arena_p2p::mental_deck::{
    MentalDeckError, ProactiveResharePackage, initial_basis_deck, verify_stage_a_transition,
};
use arena_p2p::{
    CheatKind, EpochChangeCert, EscrowCommitmentBroadcast, MentalDeckPeer, P2pError,
    P2pIntegrityMode, P2pMatchSession, P2pPeerNode, PublicKyokuBoard, QuorumCertificate,
    SeatIdentity, SeatRole, TileSlotProof, VerifiedSeatAction, verify_quorum_certificate,
    verify_slash_evidence, verify_tile_slot_proof_for_players,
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
    let mut p0 = MentalDeckPeer::try_new(0, 3, seats.clone(), &mut rng).unwrap();
    let mut p1 = MentalDeckPeer::try_new(1, 3, seats, &mut rng).unwrap();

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

#[test]
fn isolated_peer_nodes_run_without_shared_private_keys() {
    let mut rng = StdRng::seed_from_u64(0x2026_1210_0001);
    let dsa0 = MlDsa87Keypair::generate(&mut rng);
    let kem0 = MlKem1024Keypair::generate(&mut rng);
    let dsa1 = MlDsa87Keypair::generate(&mut rng);
    let kem1 = MlKem1024Keypair::generate(&mut rng);
    let identities = vec![
        SeatIdentity {
            seat: 0,
            steam_id64: 100,
            is_initial_human: true,
            ml_dsa_pubkey: dsa0.public_key().clone(),
            ml_kem_encaps_key: kem0.encaps_key().clone(),
        },
        SeatIdentity {
            seat: 1,
            steam_id64: 101,
            is_initial_human: true,
            ml_dsa_pubkey: dsa1.public_key().clone(),
            ml_kem_encaps_key: kem1.encaps_key().clone(),
        },
        SeatIdentity {
            seat: 2,
            steam_id64: 102,
            is_initial_human: false,
            ml_dsa_pubkey: MlDsa87Keypair::generate(&mut rng).public_key().clone(),
            ml_kem_encaps_key: MlKem1024Keypair::generate(&mut rng).encaps_key().clone(),
        },
    ];
    let roles = vec![
        SeatRole::OnlineHuman,
        SeatRole::OnlineHuman,
        SeatRole::InitialBot,
    ];
    let mut node0 = P2pPeerNode::try_new_for_table(
        0,
        "net-room",
        3,
        identities.clone(),
        roles.clone(),
        dsa0,
        kem0,
    )
    .unwrap();
    let mut node1 =
        P2pPeerNode::try_new_for_table(1, "net-room", 3, identities, roles, dsa1, kem1).unwrap();

    let mut st0 = node0.begin_kyoku_deck(0, vec![0, 1], &mut rng).unwrap();
    let mut st1 = node1.begin_kyoku_deck(0, vec![0, 1], &mut rng).unwrap();
    let basis = initial_basis_deck(3);

    let a0 = node0.stage_a_shuffle(&st0, &basis, &mut rng).unwrap();
    node0
        .verify_and_record_stage_a_on_staged(&mut st0, &a0)
        .unwrap();
    node1
        .verify_and_record_stage_a_on_staged(&mut st1, &a0)
        .unwrap();

    let a1 = node1.stage_a_shuffle(&st1, &a0.out_deck, &mut rng).unwrap();
    node0
        .verify_and_record_stage_a_on_staged(&mut st0, &a1)
        .unwrap();
    node1
        .verify_and_record_stage_a_on_staged(&mut st1, &a1)
        .unwrap();

    let (b0_deck, b0_bundle, b0_bcast, b0_envs) = node0
        .stage_b_lock_and_escrow(&mut st0, &a1.out_deck, 2, &mut rng)
        .unwrap();
    let ack00 = node0
        .verify_and_record_commit_broadcast_on_staged(&mut st0, &b0_bcast)
        .unwrap();
    let ack10 = node1
        .verify_and_record_commit_broadcast_on_staged(&mut st1, &b0_bcast)
        .unwrap();

    let (b1_deck, b1_bundle, b1_bcast, b1_envs) = node1
        .stage_b_lock_and_escrow(&mut st1, &b0_deck, 2, &mut rng)
        .unwrap();
    let ack01 = node0
        .verify_and_record_commit_broadcast_on_staged(&mut st0, &b1_bcast)
        .unwrap();
    let ack11 = node1
        .verify_and_record_commit_broadcast_on_staged(&mut st1, &b1_bcast)
        .unwrap();
    let acks = vec![ack00, ack10, ack01, ack11];

    node0
        .set_staged_final_locked_wall(&mut st0, b1_deck.clone())
        .unwrap();
    node1
        .set_staged_final_locked_wall(&mut st1, b1_deck.clone())
        .unwrap();

    node0
        .install_stage_b_escrow(
            &mut st0,
            2,
            &b0_bundle,
            &b0_bcast,
            &acks,
            &a1.out_deck,
            &b0_deck,
            &b0_envs[0].1,
        )
        .unwrap();
    node0
        .install_stage_b_escrow(
            &mut st0,
            2,
            &b1_bundle,
            &b1_bcast,
            &acks,
            &b0_deck,
            &b1_deck,
            &b1_envs[0].1,
        )
        .unwrap();
    node1
        .install_stage_b_escrow(
            &mut st1,
            2,
            &b0_bundle,
            &b0_bcast,
            &acks,
            &a1.out_deck,
            &b0_deck,
            &b0_envs[1].1,
        )
        .unwrap();
    node1
        .install_stage_b_escrow(
            &mut st1,
            2,
            &b1_bundle,
            &b1_bcast,
            &acks,
            &b0_deck,
            &b1_deck,
            &b1_envs[1].1,
        )
        .unwrap();

    node0.commit_staged_kyoku(st0).unwrap();
    node1.commit_staged_kyoku(st1).unwrap();
    assert!(node0.has_zero_plaintext_wall_in_ram());
    assert!(node1.has_zero_plaintext_wall_in_ram());

    // Bind a quorum-certified board assigning slot 0 -> seat 0 and slot 1 -> seat 1.
    let mut board0 = PublicKyokuBoard::new_initial(
        3,
        0,
        P2pIntegrityMode::CryptographicQuorumVerified,
        node0.roles().to_vec(),
        vec![0, 1],
        b1_deck.clone(),
        0,
        0,
        0,
        0,
        vec![35_000; 3],
    );
    board0.dora_indicators = vec![0];
    board0.live_cursor = 40;
    board0.slot_owner[0] = Some(0);
    board0.slot_owner[1] = Some(1);
    board0.last_drawn_slot[0] = Some(0);
    assert_eq!(board0.dora_slots, [103, 101, 99, 97, 95]);
    assert_eq!(board0.ura_slots, [102, 100, 98, 96, 94]);
    let h0 = board0.canonical_hash(0, 0);
    let qc0 = QuorumCertificate {
        epoch: 0,
        revision: 0,
        state_hash: h0,
        votes: vec![
            node0.sign_quorum_vote(0, 0, h0),
            node1.sign_quorum_vote(0, 0, h0),
        ],
    };
    node0
        .apply_quorum_certificate(qc0.clone(), board0.clone(), false, 0)
        .unwrap();
    node1
        .apply_quorum_certificate(qc0, board0.clone(), false, 0)
        .unwrap();

    // Node 1 refuses to leak Node 0's escrowed Shamir share while Node 0 is online,
    // and refuses to unlock unassigned wall slots or reveal Stage A common_lock mid-kyoku.
    assert!(
        node1
            .produce_private_unlock_share(1, 0, 1, &mut rng)
            .is_err()
    );
    assert!(
        node1
            .produce_private_unlock_share(2, 1, 0, &mut rng)
            .is_err()
    );
    assert!(node0.reveal_common_lock_msg().is_err());

    // Node 1 sends Node 0 an authenticated sealed unlock share for slot 0; only Node 0 can open it.
    let share_1_to_0 = node1
        .produce_private_unlock_share(0, 1, 0, &mut rng)
        .unwrap();
    assert!(
        node1
            .receive_private_slot_shares(0, std::slice::from_ref(&share_1_to_0))
            .is_err()
    );
    let (tid, proof) = node0
        .receive_private_slot_shares(0, &[share_1_to_0])
        .unwrap();
    assert_eq!(tid, proof.tid);
    assert!(verify_tile_slot_proof_for_players(&b1_deck, 3, &proof));
    assert_eq!(node0.known_private_slot_count(), 1);
    assert_eq!(node1.known_private_slot_count(), 0);

    // Stage A reveal verification catches tampering with `a0.out_deck` once finalized.
    let mut board_done = board0;
    board_done.kyoku_settled = true;
    board_done.is_done = true;
    let h_done = board_done.canonical_hash(0, 1);
    let qc_done = QuorumCertificate {
        epoch: 0,
        revision: 1,
        state_hash: h_done,
        votes: vec![
            node0.sign_quorum_vote(0, 1, h_done),
            node1.sign_quorum_vote(0, 1, h_done),
        ],
    };
    node0
        .apply_quorum_certificate(qc_done, board_done, true, 0)
        .unwrap();
    let reveal0 = node0.reveal_common_lock_msg().unwrap();
    assert!(
        verify_stage_a_transition(
            0,
            &a0.common_lock_commit,
            &reveal0.common_lock,
            &basis,
            &a0.out_deck
        )
        .is_ok()
    );
    let mut bad_out = a0.out_deck.clone();
    bad_out[0] = tile_point(0).compress();
    assert_eq!(
        verify_stage_a_transition(
            0,
            &a0.common_lock_commit,
            &reveal0.common_lock,
            &basis,
            &bad_out
        ),
        Err(MentalDeckError::InvalidCommonLockReveal { culprit_seat: 0 })
    );
}

#[test]
fn regression_c1_duplicate_tsumo_proofs_and_m10_rejected_tsumo_atomicity() {
    let mut rng = StdRng::seed_from_u64(0x2026_1210_0002);
    let mut session = P2pMatchSession::new_table(
        "c1-m10-room",
        4,
        "single",
        GameRule::default_tenhou(),
        &[0, 1, 2, 3],
        &mut rng,
    )
    .unwrap();
    let hand0 = session.current_unspent_hand_slots(0).unwrap();
    let drawn_slot = session.board.last_drawn_slot[0].unwrap();
    let base_proofs: Vec<TileSlotProof> = hand0.iter().map(|&(_, _, p)| p).collect();
    let win_proof = base_proofs
        .iter()
        .copied()
        .find(|p| p.slot as usize == drawn_slot)
        .unwrap();
    let public_before = session.board.slot_public_tid.clone();

    // 1. Oversized duplicate list (14 + 256 = 270) attempting u8 counter wraparound.
    let mut wrapped_proofs = base_proofs.clone();
    wrapped_proofs.extend(std::iter::repeat_n(base_proofs[0], 256));
    let act_wrap = session.sign_tsumo_action(0, &win_proof, wrapped_proofs);
    assert!(matches!(
        session.submit_turn_action(act_wrap, &mut rng),
        Err(P2pError::CheatDetected(ref ev)) if ev.kind == CheatKind::IllegalWinClaim
    ));
    assert_eq!(session.board.slot_public_tid, public_before);

    // 2. Same-length (14) list replacing one slot with a duplicate slot.
    let mut dup_same_len = base_proofs.clone();
    let replace_idx = dup_same_len
        .iter()
        .position(|p| p.slot != win_proof.slot)
        .unwrap();
    dup_same_len[replace_idx] = win_proof;
    let act_dup = session.sign_tsumo_action(0, &win_proof, dup_same_len);
    assert!(matches!(
        session.submit_turn_action(act_dup, &mut rng),
        Err(P2pError::CheatDetected(ref ev)) if ev.kind == CheatKind::IllegalWinClaim
    ));
    assert_eq!(session.board.slot_public_tid, public_before);

    // 3. M10: Even a well-formed non-winning Tsumo leaves `slot_public_tid` untouched.
    let act_non_win = session.sign_tsumo_action(0, &win_proof, base_proofs);
    if session.submit_turn_action(act_non_win, &mut rng).is_err() {
        assert_eq!(session.board.slot_public_tid, public_before);
    }
}

#[test]
fn regression_h2_non_framing_invalid_signature_and_h8_bot_action_auth() {
    let mut rng = StdRng::seed_from_u64(0x2026_1210_0003);
    let mut session = P2pMatchSession::new_table(
        "h2-h8-room",
        4,
        "single",
        GameRule::default_tenhou(),
        &[0, 1],
        &mut rng,
    )
    .unwrap();
    let hand0 = session.current_unspent_hand_slots(0).unwrap();
    let drawn_slot = session.board.last_drawn_slot[0].unwrap();
    let (_, _, drawn_proof) = hand0
        .iter()
        .copied()
        .find(|&(sl, _, _)| sl == drawn_slot)
        .unwrap();

    // Forged signature on human Discard must NOT emit SlashEvidence against Seat 0.
    let forged_discard = VerifiedSeatAction::Discard {
        seat: 0,
        proof: drawn_proof,
        tsumogiri: true,
        declare_riichi: false,
        signature: MlDsa87Sig::zero_placeholder(),
    };
    assert!(matches!(
        session.submit_turn_action(forged_discard, &mut rng),
        Err(P2pError::InvalidSignature { seat: 0, .. })
    ));
    assert!(session.slash_log.is_empty());

    // Tampering `detail` or `offending_payload` on legitimate SlashEvidence invalidates witness verification.
    let mut bad_proof = drawn_proof;
    bad_proof.tid = if bad_proof.tid == 0 { 4 } else { 0 };
    let bad_signed = session.sign_discard_action(0, bad_proof, true, false);
    let Err(P2pError::CheatDetected(mut slash)) = session.submit_turn_action(bad_signed, &mut rng)
    else {
        panic!("expected CheatDetected");
    };
    assert!(
        verify_slash_evidence(
            &session.match_id,
            &session.identities,
            &session.roles,
            &slash,
            1
        )
        .is_ok()
    );
    assert!(
        verify_slash_evidence(
            "other-match",
            &session.identities,
            &session.roles,
            &slash,
            1
        )
        .is_err()
    );
    slash.detail.push_str(" tampered");
    assert!(
        verify_slash_evidence(
            &session.match_id,
            &session.identities,
            &session.roles,
            &slash,
            1
        )
        .is_err()
    );

    // Advance to bot Seat 2's turn and verify raw zero-placeholder Discard is rejected without BotTurnApproval.
    session.step_default_turn(&mut rng).unwrap(); // seat 0
    session.step_default_turn(&mut rng).unwrap(); // seat 1
    assert_eq!(session.board.current_seat, 2);
    let bot_slot = session.board.last_drawn_slot[2].unwrap() as u8;
    let raw_bot_discard = VerifiedSeatAction::Discard {
        seat: 2,
        proof: TileSlotProof {
            slot: bot_slot,
            tid: 0,
            combined_unlock_scalar: P384ScalarBytes::ZERO,
        },
        tsumogiri: true,
        declare_riichi: false,
        signature: MlDsa87Sig::zero_placeholder(),
    };
    assert!(matches!(
        session.submit_turn_action(raw_bot_discard, &mut rng),
        Err(P2pError::InvalidSignature { seat: 2, .. })
    ));
}

#[test]
fn regression_h5_h6_auth_envelope_equivocation_and_reshare_expected_params() {
    let mut rng = StdRng::seed_from_u64(0x2026_1210_0004);
    let sender_dsa = MlDsa87Keypair::generate(&mut rng);
    let other_dsa = MlDsa87Keypair::generate(&mut rng);
    let recv_kem = MlKem1024Keypair::generate(&mut rng);

    let signed = pq_seal_authenticated(
        0,
        &sender_dsa,
        recv_kem.encaps_key(),
        b"aad",
        b"payload",
        &mut rng,
    )
    .unwrap();
    assert_eq!(
        pq_open_authenticated(0, sender_dsa.public_key(), &recv_kem, b"aad", &signed).unwrap(),
        b"payload"
    );
    assert!(
        pq_open_authenticated(1, sender_dsa.public_key(), &recv_kem, b"aad", &signed).is_none()
    );
    assert!(pq_open_authenticated(0, other_dsa.public_key(), &recv_kem, b"aad", &signed).is_none());
    assert!(
        pq_open_authenticated(0, sender_dsa.public_key(), &recv_kem, b"bad", &signed).is_none()
    );

    // Broadcast equivocation rejected by P2pPeerNode::verify_and_record_commit_broadcast.
    let mut sess = P2pMatchSession::new_table(
        "h5-bcast",
        3,
        "single",
        GameRule::default_sanma_tenhou(),
        &[0, 1],
        &mut rng,
    )
    .unwrap();
    let qc0 = sess.quorum_log[0].clone();
    assert!(
        verify_quorum_certificate(
            &sess.match_id,
            &sess.identities,
            &sess.roles,
            0,
            0,
            &sess.board.canonical_hash(0, 0),
            &qc0,
        )
        .is_ok()
    );
    let fake_bcast = EscrowCommitmentBroadcast {
        match_id: sess.match_id.clone(),
        epoch: 0,
        kyoku_index: 9,
        owner_seat: 0,
        threshold: 2,
        common_lock_commit: tile_point(0).compress(),
        commitment_digest: StateHash([1u8; 48]),
        signature: MlDsa87Sig::zero_placeholder(),
    };
    assert!(matches!(
        sess.peers
            .get_mut(&1)
            .unwrap()
            .verify_and_record_commit_broadcast(9, &fake_bcast),
        Err(P2pError::InvalidSignature { seat: 0, .. })
    ));

    // H6: apply_proactive_reshare rejects malicious package at index 0 blaming index 0's sender,
    // and checks sender membership even when `expected_unopened_slots` is empty.
    let mut p0 = MentalDeckPeer::try_new(0, 3, vec![0, 1, 2], &mut rng).unwrap();
    let mut p1 = MentalDeckPeer::try_new(1, 3, vec![0, 1, 2], &mut rng).unwrap();
    let basis = initial_basis_deck(3);
    let d1 = p0.round1_shuffle_and_common_lock(&basis, &mut rng).unwrap();
    let (d2, bundle, pkgs) = p0
        .round2_apply_slot_locks_and_escrow(&d1, 2, &mut rng)
        .unwrap();
    p1.receive_and_verify_escrow(&bundle, &pkgs[1], 2, &d1, &d2)
        .unwrap();
    // L14: duplicate escrow installation rejected without overwriting.
    assert_eq!(
        p1.receive_and_verify_escrow(&bundle, &pkgs[1], 2, &d1, &d2),
        Err(MentalDeckError::DuplicateEscrowBundle { owner_seat: 0 })
    );
    let bad_idx0 = ProactiveResharePackage {
        offline_seat: 0,
        sender_seat: 1,
        receiver_seat: 1,
        new_threshold: 1, // mismatched vs expected_new_threshold = 2
        unopened_entries: Vec::new(),
    };
    let ok_idx1 = ProactiveResharePackage {
        offline_seat: 0,
        sender_seat: 2,
        receiver_seat: 1,
        new_threshold: 2,
        unopened_entries: Vec::new(),
    };
    assert_eq!(
        p1.apply_proactive_reshare(0, &[1, 2], 2, &[], &[bad_idx0, ok_idx1.clone()]),
        Err(MentalDeckError::InvalidReshareBundle {
            culprit_seat: 1,
            slot: 0,
        })
    );
    let dup_sender = ProactiveResharePackage {
        offline_seat: 0,
        sender_seat: 2,
        receiver_seat: 1,
        new_threshold: 2,
        unopened_entries: Vec::new(),
    };
    assert_eq!(
        p1.apply_proactive_reshare(0, &[1, 2], 2, &[], &[dup_sender, ok_idx1]),
        Err(MentalDeckError::InvalidReshareBundle {
            culprit_seat: 2,
            slot: 0,
        })
    );
    // L14: x_coord == 0 reports InvalidShareCoordinate instead of framing Seat 0.
    assert_eq!(
        p1.reconstruct_offline_unlock_scalar(0, 0, &[(0, P384ScalarBytes::ZERO)]),
        Err(MentalDeckError::InvalidShareCoordinate {
            x_coord: 0,
            slot: 0,
        })
    );
}

#[test]
fn regression_h7_canonical_hash_m13_dleq_context_m14_riichi_and_l15_l16() {
    let mut rng = StdRng::seed_from_u64(0x2026_1210_0005);
    let mut sess = P2pMatchSession::new_table(
        "h7-m14-room",
        4,
        "single",
        GameRule::default_tenhou(),
        &[0, 1, 2, 3],
        &mut rng,
    )
    .unwrap();

    // H7: shifting 4 bytes between `dora_indicators` and `event_words` cannot collide.
    let mut b1 = sess.board.clone();
    let mut b2 = sess.board.clone();
    b1.dora_indicators = vec![10, 1, 2, 3, 4];
    b1.event_words.clear();
    b2.dora_indicators = vec![10];
    b2.event_words = vec![EventWord32(u32::from_le_bytes([1, 2, 3, 4]))];
    assert_ne!(b1.canonical_hash(0, 0), b2.canonical_hash(0, 0));

    let mut b3 = sess.board.clone();
    b3.integrity_mode = P2pIntegrityMode::SingleSurvivorUnrated;
    assert_ne!(sess.board.canonical_hash(0, 0), b3.canonical_hash(0, 0));

    let mut b4 = sess.board.clone();
    b4.slot_spent[0] = true;
    assert_ne!(sess.board.canonical_hash(0, 0), b4.canonical_hash(0, 0));

    // M13 + H-18: Stage B DLEQ with context rejects wrong match_id, epoch, kyoku_index, and tampered higher commit.
    let common = Scalar384::random_nonzero(&mut rng);
    let inv_common = common.invert().unwrap();
    let slot_lock = Scalar384::random_nonzero(&mut rng);
    let d_slot = slot_lock.invert().unwrap();
    let q_common = P384Point::mul_basepoint(common);
    let in_pt = tile_point(0).mul_scalar(common);
    let out_pt = in_pt.mul_scalar(inv_common).mul_scalar(slot_lock);
    let c1 = P384Point::mul_basepoint(Scalar384::random_nonzero(&mut rng)).compress();
    let commits = vec![P384Point::mul_basepoint(d_slot).compress(), c1];
    let proof = stage_b_dleq_prove_with_context(
        "room-a", 1, 1, 2, 0, 5, d_slot, inv_common, q_common, in_pt, out_pt, &commits, &mut rng,
    )
    .unwrap();
    let (qb, ib, ob) = (q_common.compress(), in_pt.compress(), out_pt.compress());
    assert!(stage_b_dleq_verify_with_context(
        "room-a", 1, 1, 2, 0, 5, &qb, &ib, &ob, &commits, &proof
    ));
    assert!(!stage_b_dleq_verify_with_context(
        "room-b", 1, 1, 2, 0, 5, &qb, &ib, &ob, &commits, &proof
    ));
    assert!(!stage_b_dleq_verify_with_context(
        "room-a", 2, 1, 2, 0, 5, &qb, &ib, &ob, &commits, &proof
    ));
    assert!(!stage_b_dleq_verify_with_context(
        "room-a", 1, 2, 2, 0, 5, &qb, &ib, &ob, &commits, &proof
    ));
    let alt_commits = vec![
        commits[0],
        P384Point::mul_basepoint(Scalar384::random_nonzero(&mut rng)).compress(),
    ];
    assert!(!stage_b_dleq_verify_with_context(
        "room-a",
        1,
        1,
        2,
        0,
        5,
        &qb,
        &ib,
        &ob,
        &alt_commits,
        &proof
    ));

    // M14: Illegal riichi declarations rejected without polluting river/event stream.
    let hand0 = sess.current_unspent_hand_slots(0).unwrap();
    let drawn_slot = sess.board.last_drawn_slot[0].unwrap();
    let (_, _, drawn_proof) = hand0
        .iter()
        .copied()
        .find(|&(sl, _, _)| sl == drawn_slot)
        .unwrap();
    let riichi_act = sess.sign_discard_action(0, drawn_proof, true, true);
    let ev_len = sess.board.event_words.len();

    sess.board.scores[0] = 900;
    assert!(
        sess.submit_turn_action(riichi_act.clone(), &mut rng)
            .is_err()
    );
    assert_eq!(sess.board.event_words.len(), ev_len);
    sess.board.scores[0] = 25_000;

    let saved_cursor = sess.board.live_cursor;
    sess.board.live_cursor = sess.board.live_end - 3;
    assert!(
        sess.submit_turn_action(riichi_act.clone(), &mut rng)
            .is_err()
    );
    sess.board.live_cursor = saved_cursor;

    sess.board.melds[0].push(Meld::new(MeldType::Pon, vec![0, 1, 2], true, 1, Some(0)));
    assert!(
        sess.submit_turn_action(riichi_act.clone(), &mut rng)
            .is_err()
    );
    sess.board.melds[0].clear();

    sess.board.riichi_declared[0] = true;
    assert!(sess.submit_turn_action(riichi_act, &mut rng).is_err());
    assert!(sess.board.rivers[0].is_empty());

    // L14/L15/L16 guards
    assert!(try_tile_point(136).is_none());
    assert!(reshare_generate_subshares(1, Scalar384::ONE, &[1, 2], 0, &[1, 2], &mut rng).is_none());
    assert!(reshare_generate_subshares(1, Scalar384::ONE, &[1, 2], 1, &[0, 2], &mut rng).is_none());
    assert!(MentalDeckPeer::try_new(0, 4, vec![0, 0], &mut rng).is_err());
    assert!(MentalDeckPeer::new(0, 4, vec![0, 0], &mut rng).is_err());
    assert!(
        P2pMatchSession::new_table(
            "dup",
            4,
            "single",
            GameRule::default_tenhou(),
            &[0, 0],
            &mut rng
        )
        .is_err()
    );
    assert!(
        P2pMatchSession::new_table(
            "mode",
            4,
            "invalid_mode",
            GameRule::default_tenhou(),
            &[0, 1],
            &mut rng
        )
        .is_err()
    );
    let upper_hex = format!("\"{}\"", "AA".repeat(ML_DSA_87_PK_BYTES));
    assert!(serde_json::from_str::<MlDsa87PublicKey>(&upper_hex).is_err());
}

#[test]
fn regression_blockers_certified_reshare_staged_binding_and_bot_non_framing() {
    let mut rng = StdRng::seed_from_u64(0x2026_1211_0001);
    let mut sess = P2pMatchSession::new_table(
        "blocker-reg-room",
        4,
        "single",
        GameRule::default_tenhou(),
        &[0, 1, 2, 3],
        &mut rng,
    )
    .unwrap();

    // Blocker #1: proactive reshare requires a valid EpochChangeCert and matching survivor/threshold args.
    let offline_mask = 0b0001u8;
    let valid_cert = EpochChangeCert {
        new_epoch: 1,
        at_revision: 0,
        offline_seats_mask: offline_mask,
        threshold_after: 2,
        votes: vec![
            sess.peers[&1].sign_epoch_change_vote(1, 0, offline_mask, 2),
            sess.peers[&2].sign_epoch_change_vote(1, 0, offline_mask, 2),
            sess.peers[&3].sign_epoch_change_vote(1, 0, offline_mask, 2),
        ],
    };
    let uncertified = EpochChangeCert {
        votes: Vec::new(),
        ..valid_cert.clone()
    };
    let opened = vec![false; 136];
    assert!(
        sess.peers[&1]
            .produce_proactive_reshare(
                0,
                &uncertified,
                1,
                0,
                &[1, 2, 3],
                &[1, 2, 3],
                2,
                &opened,
                &mut rng
            )
            .is_err()
    );
    assert!(
        sess.peers[&1]
            .produce_proactive_reshare(
                0,
                &valid_cert,
                1,
                0,
                &[1, 2, 3],
                &[1, 2, 3],
                1,
                &opened,
                &mut rng
            )
            .is_err()
    );
    assert!(
        sess.peers[&1]
            .produce_proactive_reshare(
                0,
                &valid_cert,
                1,
                0,
                &[1, 2, 3],
                &[1, 2],
                2,
                &opened,
                &mut rng
            )
            .is_err()
    );

    // Blocker #2: StagedKyokuDeck is bound to (owner_seat, match_id) and rejected by other seats.
    let basis = initial_basis_deck(4);
    let st0 = sess.peers[&0]
        .begin_kyoku_deck(1, vec![0, 1, 2, 3], &mut rng)
        .unwrap();
    assert!(
        sess.peers[&1]
            .stage_a_shuffle(&st0, &basis, &mut rng)
            .is_err()
    );
    assert!(
        sess.peers
            .get_mut(&1)
            .unwrap()
            .commit_staged_kyoku(st0)
            .is_err()
    );

    // Blocker #4: Invalid quorum-approved BotAction on a disconnected human seat returns
    // InvalidTransition without emitting SlashEvidence framing the disconnected player.
    sess.handle_peer_disconnect(0, &[1, 2, 3], &mut rng)
        .unwrap();
    assert_eq!(sess.board.current_seat, 0);
    let bot_slot = sess.board.last_drawn_slot[0].unwrap() as u8;
    let forged_bot_discard = VerifiedSeatAction::Discard {
        seat: 0,
        proof: TileSlotProof {
            slot: bot_slot,
            tid: 0,
            combined_unlock_scalar: P384ScalarBytes::ZERO,
        },
        tsumogiri: true,
        declare_riichi: false,
        signature: MlDsa87Sig::zero_placeholder(),
    };
    let approval = sess.approve_bot_action(0, &forged_bot_discard).unwrap();
    assert!(matches!(
        sess.submit_bot_turn_action(forged_bot_discard, approval, &mut rng),
        Err(P2pError::InvalidTransition(_))
    ));
    assert!(sess.slash_log.is_empty());
}

#[test]
fn regression_h15_haitei_turn_blocks_premature_unlock_and_audit() {
    let mut rng = StdRng::seed_from_u64(0x2026_1213_0015);
    let mut sess = P2pMatchSession::new_table(
        "h15-haitei-guard",
        4,
        "single",
        GameRule::default_tenhou(),
        &[0, 1, 2, 3],
        &mut rng,
    )
    .unwrap();

    // Advance until the final Haitei tile is drawn (`remaining_draws() == 0`) BEFORE the final action.
    while !sess.is_done && sess.board.remaining_draws() > 0 {
        sess.step_default_turn(&mut rng).unwrap();
    }
    assert!(
        !sess.is_done && sess.board.remaining_draws() == 0,
        "test seed should reach live Haitei turn before kyoku settles"
    );
    assert!(!sess.board.kyoku_settled);

    // On the live Haitei turn, all post-kyoku reveal/audit operations MUST be refused!
    assert!(sess.audit_kyoku_concealed_riichi().is_err());
    assert!(sess.peers[&0].reveal_common_lock_msg().is_err());
    let ura0 = sess.board.ura_slots[0] as u8;
    assert!(sess.peers[&0].produce_public_unlock_share(ura0, 0).is_err());
    let seat1_slot = sess
        .board
        .slot_owner
        .iter()
        .enumerate()
        .find_map(|(sl, &ow)| (ow == Some(1) && !sess.board.slot_spent[sl]).then_some(sl as u8))
        .unwrap();
    assert!(
        sess.peers[&0]
            .produce_private_unlock_share(seat1_slot, 0, 2, &mut rng)
            .is_err()
    );

    // Once the final Haitei discard settles the kyoku, `kyoku_settled` flips true and reveals work.
    sess.step_default_turn(&mut rng).unwrap();
    assert!(sess.is_done);
    assert!(sess.board.kyoku_settled);
    assert!(sess.peers[&0].reveal_common_lock_msg().is_ok());
}

#[test]
fn regression_h17_stage_chain_continuity_and_guarded_staged_unlocks() {
    let mut rng = StdRng::seed_from_u64(0x2026_1213_0017);
    let dsa0 = MlDsa87Keypair::generate(&mut rng);
    let kem0 = MlKem1024Keypair::generate(&mut rng);
    let dsa1 = MlDsa87Keypair::generate(&mut rng);
    let kem1 = MlKem1024Keypair::generate(&mut rng);
    let identities = vec![
        SeatIdentity {
            seat: 0,
            steam_id64: 200,
            is_initial_human: true,
            ml_dsa_pubkey: dsa0.public_key().clone(),
            ml_kem_encaps_key: kem0.encaps_key().clone(),
        },
        SeatIdentity {
            seat: 1,
            steam_id64: 201,
            is_initial_human: true,
            ml_dsa_pubkey: dsa1.public_key().clone(),
            ml_kem_encaps_key: kem1.encaps_key().clone(),
        },
        SeatIdentity {
            seat: 2,
            steam_id64: 202,
            is_initial_human: false,
            ml_dsa_pubkey: MlDsa87Keypair::generate(&mut rng).public_key().clone(),
            ml_kem_encaps_key: MlKem1024Keypair::generate(&mut rng).encaps_key().clone(),
        },
    ];
    let roles = vec![
        SeatRole::OnlineHuman,
        SeatRole::OnlineHuman,
        SeatRole::InitialBot,
    ];
    let mut node0 = P2pPeerNode::try_new_for_table(
        0,
        "h17-room",
        3,
        identities.clone(),
        roles.clone(),
        dsa0,
        kem0,
    )
    .unwrap();
    let mut node1 =
        P2pPeerNode::try_new_for_table(1, "h17-room", 3, identities, roles, dsa1, kem1).unwrap();

    let mut st0 = node0.begin_kyoku_deck(0, vec![0, 1], &mut rng).unwrap();
    let mut st1 = node1.begin_kyoku_deck(0, vec![0, 1], &mut rng).unwrap();
    let basis = initial_basis_deck(3);

    // 1. Stage A starting from a non-basis deck must be rejected by chain continuity!
    let mut wrong_basis = basis.clone();
    wrong_basis.swap(0, 1);
    let bad_a0 = node0.stage_a_shuffle(&st0, &wrong_basis, &mut rng).unwrap();
    assert!(
        node1
            .verify_and_record_stage_a_on_staged(&mut st1, &bad_a0)
            .is_err()
    );

    // 2. Valid Stage A chain: basis -> a0 -> a1.
    let a0 = node0.stage_a_shuffle(&st0, &basis, &mut rng).unwrap();
    node0
        .verify_and_record_stage_a_on_staged(&mut st0, &a0)
        .unwrap();
    node1
        .verify_and_record_stage_a_on_staged(&mut st1, &a0)
        .unwrap();

    // Seat 1 trying to Stage A from `basis` instead of `a0.out_deck` must fail chaining!
    let unchained_a1 = node1.stage_a_shuffle(&st1, &basis, &mut rng).unwrap();
    assert!(
        node0
            .verify_and_record_stage_a_on_staged(&mut st0, &unchained_a1)
            .is_err()
    );

    let a1 = node1.stage_a_shuffle(&st1, &a0.out_deck, &mut rng).unwrap();
    node0
        .verify_and_record_stage_a_on_staged(&mut st0, &a1)
        .unwrap();
    node1
        .verify_and_record_stage_a_on_staged(&mut st1, &a1)
        .unwrap();

    // 3. Staged unlocks must be blocked BEFORE Stage B escrows & locked_wall are finalized!
    assert!(
        node0
            .produce_private_unlock_share_on_staged(&st0, 4, 1, &mut rng)
            .is_err()
    );
    assert!(
        node0
            .produce_public_unlock_share_on_staged(&st0, 103)
            .is_err()
    );

    // 4. Valid Stage B chain: a1.out_deck -> b0_deck -> b1_deck.
    let (b0_deck, b0_bundle, b0_bcast, b0_envs) = node0
        .stage_b_lock_and_escrow(&mut st0, &a1.out_deck, 2, &mut rng)
        .unwrap();
    let ack00 = node0
        .verify_and_record_commit_broadcast_on_staged(&mut st0, &b0_bcast)
        .unwrap();
    let ack10 = node1
        .verify_and_record_commit_broadcast_on_staged(&mut st1, &b0_bcast)
        .unwrap();
    let (b1_deck, b1_bundle, b1_bcast, b1_envs) = node1
        .stage_b_lock_and_escrow(&mut st1, &b0_deck, 2, &mut rng)
        .unwrap();
    let ack01 = node0
        .verify_and_record_commit_broadcast_on_staged(&mut st0, &b1_bcast)
        .unwrap();
    let ack11 = node1
        .verify_and_record_commit_broadcast_on_staged(&mut st1, &b1_bcast)
        .unwrap();
    let acks = vec![ack00, ack10, ack01, ack11];

    // Swapped `locked_wall` (`b0_deck` instead of `b1_deck`) must fail Stage B installation!
    node0
        .set_staged_final_locked_wall(&mut st0, b0_deck.clone())
        .unwrap();
    node0
        .install_stage_b_escrow(
            &mut st0,
            2,
            &b0_bundle,
            &b0_bcast,
            &acks,
            &a1.out_deck,
            &b0_deck,
            &b0_envs[0].1,
        )
        .unwrap();
    assert!(
        node0
            .install_stage_b_escrow(
                &mut st0,
                2,
                &b1_bundle,
                &b1_bcast,
                &acks,
                &b0_deck,
                &b1_deck,
                &b1_envs[0].1,
            )
            .is_err(),
        "mismatched locked_wall != StageB[last].out must be rejected"
    );

    // Fix locked_wall to `b1_deck` and finish installing seat 1's escrow.
    node0
        .set_staged_final_locked_wall(&mut st0, b1_deck.clone())
        .unwrap();
    node0
        .install_stage_b_escrow(
            &mut st0,
            2,
            &b1_bundle,
            &b1_bcast,
            &acks,
            &b0_deck,
            &b1_deck,
            &b1_envs[0].1,
        )
        .unwrap();

    // Also finalize `st1` so we can verify both seats' cross-seat and receiver-side guards.
    node1
        .set_staged_final_locked_wall(&mut st1, b1_deck.clone())
        .unwrap();
    node1
        .install_stage_b_escrow(
            &mut st1,
            2,
            &b0_bundle,
            &b0_bcast,
            &acks,
            &a1.out_deck,
            &b0_deck,
            &b0_envs[1].1,
        )
        .unwrap();
    node1
        .install_stage_b_escrow(
            &mut st1,
            2,
            &b1_bundle,
            &b1_bcast,
            &acks,
            &b0_deck,
            &b1_deck,
            &b1_envs[1].1,
        )
        .unwrap();

    // 5. Guarded staged unlocks on finalized 3P deck (`oya = 0`):
    //    - Under 3P `oya = 0`, seat 0 owns haipai `[0..4, 12..16, 24..28, 36]` + opening draw `39`,
    //      seat 1 owns `[4..8, 16..20, 28..32, 37]`, and seat 2 owns `[8..12, 20..24, 32..36, 38]`.
    //    - Honest `node0` MUST reject unlocking seat 0's own haipai slot `0`, oya draw slot `39`,
    //      or seat 2's slot `8` for `recipient_seat = 1`, while ALLOWING seat 1's own haipai slots.
    assert!(
        node0
            .produce_private_unlock_share_on_staged(&st0, 0, 1, &mut rng)
            .is_err(),
        "node0 must refuse to unlock seat 0's own haipai slot 0 for recipient_seat=1"
    );
    assert!(
        node0
            .produce_private_unlock_share_on_staged(&st0, 39, 1, &mut rng)
            .is_err(),
        "node0 must refuse to unlock dealer seat 0's opening draw slot 39 for recipient_seat=1"
    );
    assert!(
        node0
            .produce_private_unlock_share_on_staged(&st0, 8, 1, &mut rng)
            .is_err(),
        "node0 must refuse to unlock seat 2's haipai slot 8 for recipient_seat=1"
    );
    let share_for_seat1_slot4 = node0
        .produce_private_unlock_share_on_staged(&st0, 4, 1, &mut rng)
        .expect("node0 must allow unlocking seat 1's own haipai slot 4 for recipient_seat=1");
    assert!(
        node0
            .produce_private_unlock_share_on_staged(&st0, 37, 1, &mut rng)
            .is_ok()
    );
    //    - Honest `node1` allows unlocking seat 0's haipai slot `0` and dealer draw slot `39` for
    //      `recipient_seat = 0`, and rejects seat 1's slot `4` for `recipient_seat = 0`.
    let share_for_seat0_slot0 = node1
        .produce_private_unlock_share_on_staged(&st1, 0, 0, &mut rng)
        .expect("node1 must allow unlocking seat 0's own haipai slot 0 for recipient_seat=0");
    let share_for_seat0_slot39 = node1
        .produce_private_unlock_share_on_staged(&st1, 39, 0, &mut rng)
        .expect(
            "node1 must allow unlocking dealer seat 0's opening draw slot 39 for recipient_seat=0",
        );
    assert!(
        node1
            .produce_private_unlock_share_on_staged(&st1, 4, 0, &mut rng)
            .is_err()
    );
    //    - Receiver-side `receive_private_slot_shares_on_staged` also enforces `self.seat` ownership.
    assert!(
        node0
            .receive_private_slot_shares_on_staged(&mut st0, 4, &[])
            .is_err()
    );
    assert!(
        node1
            .receive_private_slot_shares_on_staged(&mut st1, 0, &[])
            .is_err()
    );
    assert!(
        node1
            .receive_private_slot_shares_on_staged(&mut st1, 39, &[])
            .is_err()
    );
    node0
        .receive_private_slot_shares_on_staged(&mut st0, 0, &[share_for_seat0_slot0])
        .unwrap();
    node0
        .receive_private_slot_shares_on_staged(&mut st0, 39, &[share_for_seat0_slot39])
        .unwrap();
    node1
        .receive_private_slot_shares_on_staged(&mut st1, 4, &[share_for_seat1_slot4])
        .unwrap();
    //    - Later live/dead slots (`40`, `102`) remain rejected for all recipients.
    assert!(
        node0
            .produce_private_unlock_share_on_staged(&st0, 40, 1, &mut rng)
            .is_err()
    );
    assert!(
        node0
            .produce_private_unlock_share_on_staged(&st0, 102, 1, &mut rng)
            .is_err()
    );
    //    - `begin_kyoku_deck_with_oya` rejects out-of-range `oya >= num_players`.
    assert!(
        node0
            .begin_kyoku_deck_with_oya(0, 3, vec![0, 1], &mut rng)
            .is_err()
    );
    //    - Public unlocks allow strictly dora_slots[0] (103 for 3P), reject ura (102) and hand slots (0).
    assert!(
        node0
            .produce_public_unlock_share_on_staged(&st0, 103)
            .is_ok()
    );
    assert!(
        node0
            .produce_public_unlock_share_on_staged(&st0, 102)
            .is_err()
    );
    assert!(
        node0
            .produce_public_unlock_share_on_staged(&st0, 0)
            .is_err()
    );
    //    - Non-zero `oya = 1` shifts ownership so slot 0 and opening draw slot 39 belong to seat 1.
    st0.oya = 1;
    assert!(
        node0
            .produce_private_unlock_share_on_staged(&st0, 0, 1, &mut rng)
            .is_ok()
    );
    assert!(
        node0
            .produce_private_unlock_share_on_staged(&st0, 39, 1, &mut rng)
            .is_ok()
    );
    assert!(
        node0
            .produce_private_unlock_share_on_staged(&st0, 8, 1, &mut rng)
            .is_err()
    );
}

#[test]
fn regression_h18_cross_epoch_replay_and_mandatory_proactive_reshare() {
    let mut rng = StdRng::seed_from_u64(0x2026_1213_0018);
    let mut sess = P2pMatchSession::new_table(
        "h18-epoch-room",
        4,
        "single",
        GameRule::default_tenhou(),
        &[0, 1, 2, 3],
        &mut rng,
    )
    .unwrap();

    // 1. Mandatory proactive reshare on 4 -> 3: calling `apply_epoch_change_cert` with
    //    `staged_reshare = None` MUST be rejected because unopened slots still have threshold 3 > 2!
    let offline_mask = 0b0001u8;
    let cert_e1 = EpochChangeCert {
        new_epoch: 1,
        at_revision: sess.revision,
        offline_seats_mask: offline_mask,
        threshold_after: 2,
        votes: vec![
            sess.peers[&1].sign_epoch_change_vote(1, sess.revision, offline_mask, 2),
            sess.peers[&2].sign_epoch_change_vote(1, sess.revision, offline_mask, 2),
            sess.peers[&3].sign_epoch_change_vote(1, sess.revision, offline_mask, 2),
        ],
    };
    assert!(
        sess.peers
            .get_mut(&1)
            .unwrap()
            .apply_epoch_change_cert(0, cert_e1, None, None)
            .is_err(),
        "skipping mandatory proactive reshare on 4->3 must be rejected"
    );

    // 2. Stage A / Stage B messages minted in epoch 0 MUST be rejected after advancing to epoch 1!
    let st_e0 = sess.peers[&1]
        .begin_kyoku_deck(1, vec![0, 1, 2, 3], &mut rng)
        .unwrap();
    let basis = initial_basis_deck(4);
    let stage_a_e0 = sess.peers[&1]
        .stage_a_shuffle(&st_e0, &basis, &mut rng)
        .unwrap();
    assert_eq!(stage_a_e0.epoch, 0);

    // Advance legitimately from epoch 0 -> epoch 1 (with proactive reshare).
    sess.handle_peer_disconnect(0, &[1, 2, 3], &mut rng)
        .unwrap();
    assert_eq!(sess.epoch, 1);

    let mut st_e1 = sess.peers[&2]
        .begin_kyoku_deck(1, vec![1, 2, 3], &mut rng)
        .unwrap();
    assert!(
        matches!(
            sess.peers[&2].verify_and_record_stage_a_on_staged(&mut st_e1, &stage_a_e0),
            Err(P2pError::StaleEpoch { got: 0, current: 1 })
        ),
        "epoch-0 StageAShuffleMsg must be rejected in epoch 1"
    );

    // 3. CommonLockRevealMsg bound to epoch: epoch-1 reveal must fail verification under epoch 0.
    while !sess.is_done {
        sess.step_default_turn(&mut rng).unwrap();
    }
    let reveal_e1 = sess.peers[&1].reveal_common_lock_msg().unwrap();
    assert_eq!(reveal_e1.epoch, 1);
    assert!(matches!(
        arena_p2p::verify_common_lock_reveal_msg(
            &sess.match_id,
            &sess.identities,
            0,
            0,
            1,
            &reveal_e1
        ),
        Err(P2pError::StaleEpoch { got: 1, current: 0 })
    ));
}

#[test]
fn regression_m17_m18_l6_bounds_byzantine_shares_slash_floor_and_shamir_guards() {
    let mut rng = StdRng::seed_from_u64(0x2026_1213_0019);

    // L-6: try_shamir_split_feldman rejects empty, undersized, zero, and duplicate x_coords.
    let secret = Scalar384::random_nonzero(&mut rng);
    assert!(arena_p2p::try_shamir_split_feldman(secret, 2, &[], &mut rng).is_none());
    assert!(arena_p2p::try_shamir_split_feldman(secret, 3, &[1, 2], &mut rng).is_none());
    assert!(arena_p2p::try_shamir_split_feldman(secret, 2, &[1, 1, 2], &mut rng).is_none());
    assert!(arena_p2p::try_shamir_split_feldman(secret, 2, &[0, 1, 2], &mut rng).is_none());

    // M-17: Byzantine share handling in reconstruct_offline_unlock_scalar.
    let mut p0 = MentalDeckPeer::try_new(0, 3, vec![0, 1, 2], &mut rng).unwrap();
    let mut p1 = MentalDeckPeer::try_new(1, 3, vec![0, 1, 2], &mut rng).unwrap();
    let mut p2 = MentalDeckPeer::try_new(2, 3, vec![0, 1, 2], &mut rng).unwrap();
    let basis = initial_basis_deck(3);
    let d1 = p0.round1_shuffle_and_common_lock(&basis, &mut rng).unwrap();
    let (d2, bundle, pkgs) = p0
        .round2_apply_slot_locks_and_escrow(&d1, 2, &mut rng)
        .unwrap();
    p0.receive_and_verify_escrow(&bundle, &pkgs[0], 2, &d1, &d2)
        .unwrap();
    p1.receive_and_verify_escrow(&bundle, &pkgs[1], 2, &d1, &d2)
        .unwrap();
    p2.receive_and_verify_escrow(&bundle, &pkgs[2], 2, &d1, &d2)
        .unwrap();

    let s0 = p0.export_offline_slot_share(0, 0).unwrap();
    let s1 = p1.export_offline_slot_share(0, 0).unwrap();
    let s2 = p2.export_offline_slot_share(0, 0).unwrap();
    let bad_s2 = (s2.0, Scalar384::random_nonzero(&mut rng).to_bytes());
    let out_of_cohort = (4u8, s1.1);

    // Out-of-cohort x_coord=4 rejected when insufficient valid shares exist.
    assert_eq!(
        p1.reconstruct_offline_unlock_scalar(0, 0, &[out_of_cohort]),
        Err(MentalDeckError::InvalidShareCoordinate {
            x_coord: 4,
            slot: 0,
        })
    );
    // Tolerates Byzantine share BEFORE or AFTER `t` valid shares, and audited API still reports it!
    let (rec_before, off_before) = p1
        .reconstruct_offline_unlock_scalar_audited(0, 0, &[bad_s2, s0, s1])
        .unwrap();
    assert_eq!(rec_before.to_bytes(), p0.reveal_own_unlock_scalar(0));
    assert_eq!(
        off_before,
        vec![MentalDeckError::InvalidEscrowShare {
            culprit_seat: 2,
            slot: 0,
        }]
    );
    let (rec_after, off_after) = p1
        .reconstruct_offline_unlock_scalar_audited(0, 0, &[s0, s1, bad_s2])
        .unwrap();
    assert_eq!(rec_after.to_bytes(), p0.reveal_own_unlock_scalar(0));
    assert_eq!(
        off_after,
        vec![MentalDeckError::InvalidEscrowShare {
            culprit_seat: 2,
            slot: 0,
        }]
    );
    // Byzantine share poisoning for the SAME `x_coord`: a forged share (invalid Feldman OR
    // non-canonical scalar bytes) preceding the valid share for the SAME `x_coord` must NOT
    // poison `seen_x` and block reconstruction!
    let bad_s1_feldman = (s1.0, Scalar384::random_nonzero(&mut rng).to_bytes());
    let bad_s1_noncanon = (s1.0, P384ScalarBytes([0xFFu8; 48]));
    let (rec_same_x, off_same_x) = p1
        .reconstruct_offline_unlock_scalar_audited(0, 0, &[bad_s1_feldman, bad_s1_noncanon, s1, s0])
        .unwrap();
    assert_eq!(rec_same_x.to_bytes(), p0.reveal_own_unlock_scalar(0));
    assert_eq!(
        off_same_x,
        vec![
            MentalDeckError::InvalidEscrowShare {
                culprit_seat: 1,
                slot: 0,
            },
            MentalDeckError::InvalidEscrowShare {
                culprit_seat: 1,
                slot: 0,
            },
        ]
    );

    // M-17 + M-18: Session-level checks (bounded kyoku_index, oversized votes, slash witness floor,
    // locked_wall check in apply_quorum_certificate, bounded wire deserialization).
    let mut sess = P2pMatchSession::new_table(
        "m17-m18-room",
        4,
        "single",
        GameRule::default_tenhou(),
        &[0, 1, 2, 3],
        &mut rng,
    )
    .unwrap();

    // `begin_kyoku_deck` rejects jumping beyond `self.kyoku_index + 1`.
    assert!(
        sess.peers[&0]
            .begin_kyoku_deck(2, vec![0, 1, 2, 3], &mut rng)
            .is_err()
    );

    // Oversized QC votes (> roles.len()) rejected immediately.
    let mut bad_qc = sess.quorum_log[0].clone();
    bad_qc.votes.push(bad_qc.votes[0].clone());
    assert!(
        verify_quorum_certificate(
            &sess.match_id,
            &sess.identities,
            &sess.roles,
            0,
            0,
            &sess.board.canonical_hash(0, 0),
            &bad_qc,
        )
        .is_err()
    );

    // M-18: `record_verified_slash` enforces quorum witness floor (3 in 4-human match) even if
    // caller requests `min_witnesses = 1`!
    let single_witness_sig = sess.peers[&1]
        .sign_slash_witness(0, 0, 0, CheatKind::InvalidTileOpening, "detail", b"pay")
        .unwrap();
    let under_witnessed = arena_p2p::SlashEvidence {
        match_id: sess.match_id.clone(),
        epoch: 0,
        revision: 0,
        culprit_seat: 0,
        kind: CheatKind::InvalidTileOpening,
        detail: "detail".to_owned(),
        offending_payload: b"pay".to_vec(),
        witness_signatures: vec![single_witness_sig],
    };
    assert!(matches!(
        sess.peers
            .get_mut(&1)
            .unwrap()
            .record_verified_slash(under_witnessed, 1),
        Err(P2pError::QuorumNotMet { have: 1, need: 3 })
    ));

    // M-18: `apply_quorum_certificate` rejects mismatched `locked_wall` or `kyoku_index`.
    let mut tampered_board = sess.board.clone();
    let mut wrong_wall = sess.locked_wall.clone();
    wrong_wall.swap(0, 1);
    tampered_board.set_locked_wall(std::sync::Arc::from(wrong_wall));
    let tampered_hash = tampered_board.canonical_hash(0, 1);
    let tampered_qc = QuorumCertificate {
        epoch: 0,
        revision: 1,
        state_hash: tampered_hash,
        votes: (0..4u8)
            .map(|s| sess.peers[&s].sign_quorum_vote(0, 1, tampered_hash))
            .collect(),
    };
    assert!(
        sess.peers
            .get_mut(&0)
            .unwrap()
            .apply_quorum_certificate(tampered_qc, tampered_board, false, 0)
            .is_err()
    );

    // M-17: Bounded serde rejects oversized `match_id` and roundtrips `SlashEvidence` across JSON and CBOR.
    let huge_match_id = "x".repeat(512);
    let bad_slash_json = serde_json::json!({
        "match_id": huge_match_id,
        "epoch": 0,
        "revision": 0,
        "culprit_seat": 0,
        "kind": "InvalidTileOpening",
        "detail": "d",
        "offending_payload": [],
        "witness_signatures": []
    });
    assert!(serde_json::from_value::<arena_p2p::SlashEvidence>(bad_slash_json).is_err());

    let valid_slash = arena_p2p::SlashEvidence {
        match_id: sess.match_id.clone(),
        epoch: 0,
        revision: 0,
        culprit_seat: 0,
        kind: CheatKind::InvalidTileOpening,
        detail: "codec-check".to_owned(),
        offending_payload: vec![0xDE, 0xAD, 0xBE, 0xEF],
        witness_signatures: Vec::new(),
    };
    let slash_json = serde_json::to_string(&valid_slash).unwrap();
    let slash_from_json: arena_p2p::SlashEvidence = serde_json::from_str(&slash_json).unwrap();
    assert_eq!(slash_from_json, valid_slash);
    let mut slash_cbor = Vec::new();
    ciborium::into_writer(&valid_slash, &mut slash_cbor).unwrap();
    let slash_from_cbor: arena_p2p::SlashEvidence =
        ciborium::from_reader(slash_cbor.as_slice()).unwrap();
    assert_eq!(slash_from_cbor, valid_slash);
}
