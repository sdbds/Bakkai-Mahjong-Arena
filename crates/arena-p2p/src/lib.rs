#![forbid(unsafe_code)]

pub mod crypto;
pub mod mental_deck;
pub mod peer_node;
pub mod quorum_table;

pub use crypto::{
    MAX_VAR_BYTES, ML_DSA_87_CONTEXT, ML_DSA_87_ENVELOPE_CONTEXT, ML_DSA_87_PK_BYTES,
    ML_DSA_87_SEED_BYTES, ML_DSA_87_SIG_BYTES, ML_KEM_1024_CT_BYTES, ML_KEM_1024_EK_BYTES,
    ML_KEM_1024_SEED_BYTES, MlDsa87Keypair, MlDsa87PublicKey, MlDsa87Sig, MlKem1024Ciphertext,
    MlKem1024EncapsKey, MlKem1024Keypair, P2P_CRYPTO_SUITE, P384_POINT_BYTES, P384_SCALAR_BYTES,
    P384Point, P384PointBytes, P384ScalarBytes, PqSealedEnvelope, STATE_HASH_BYTES, Scalar384,
    SignedPqSealedEnvelope, StageBDleqProof, StateHash, is_valid_tile_for_players, ml_dsa87_verify,
    ml_dsa87_verify_with_context, pq_open, pq_open_authenticated, pq_seal, pq_seal_authenticated,
    pq_verify_authenticated_envelope, sha384_digest, shamir_reconstruct, shamir_split_feldman,
    stage_b_dleq_prove, stage_b_dleq_prove_with_context, stage_b_dleq_verify,
    stage_b_dleq_verify_with_context, try_shamir_split_feldman, try_tile_point,
    try_tile_point_bytes, verify_feldman_share,
};
pub use mental_deck::{
    EscrowCommitmentBundle, EscrowSharePackage, MentalDeckError, MentalDeckPeer,
    ProactiveResharePackage, TileSlotProof, reshare_commitment_digest, verify_stage_a_transition,
    verify_tile_slot_proof, verify_tile_slot_proof_for_players,
};
pub use peer_node::{
    P2pPeerNode, StageBLockOutput, StagedKyokuDeck, StagedLocalWall, StagedReshare,
};
pub use quorum_table::{
    BotTurnApproval, CheatKind, CommitmentBroadcastAck, CommitmentPhase, CommonLockRevealMsg,
    EpochChangeCert, EscrowCommitmentBroadcast, MAX_SLASH_LOG, P2pError, P2pIntegrityMode,
    P2pMatchSession, PublicKyokuBoard, PublicSlotShareMsg, QuorumCertificate, QuorumVote,
    ReshareCommitmentBroadcast, SeatIdentity, SeatRole, SlashEvidence, SlotUnlockShareMsg,
    StageAShuffleMsg, UnlockShareKind, VerifiedSeatAction, required_quorum,
    verify_bot_turn_approval, verify_commitment_broadcast_ack, verify_common_lock_reveal_msg,
    verify_epoch_change_cert, verify_escrow_commitment_broadcast, verify_public_slot_share_msg,
    verify_quorum_certificate, verify_reshare_commitment_broadcast, verify_slash_evidence,
    verify_stage_a_shuffle_msg,
};
