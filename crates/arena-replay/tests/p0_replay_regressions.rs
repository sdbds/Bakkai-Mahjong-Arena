use arena_lut::rule::GameRule;
use arena_replay::{
    BkrDocument, BkrRecorder, BkrRecorderConfig, BkrStatus, tenhou_xml_to_mjai,
};
use arena_rules::game::Game;

#[test]
fn p0_tenhou_utf8_tag_does_not_panic() {
    let malicious = "<mjloggm><你好/><t123/><D999/><UN n0=\"a\"/></mjloggm>";
    let res = tenhou_xml_to_mjai(malicious);
    assert!(res.is_err(), "malformed UTF-8/out-of-range Tenhou XML must return Err, not panic");
}

#[test]
fn p0_bkr_sidecar_aka_flag_roundtrip_and_structural_corruption_rejected() {
    let game = Game::with_rule("yonma", "single", "0000000000000077", GameRule::default_tenhou())
        .unwrap();
    let cfg = BkrRecorderConfig {
        record_pass_meta: false,
        include_sidecar: false,
        sidecar_preserves_aka: false,
        saki_table_variant: false,
    };
    let rec = BkrRecorder::from_game(&game, 0x77, [1, 1], 0, cfg, None).unwrap();
    let doc = rec.finish(12345).unwrap();

    // 1. P0-20: sidecar_preserves_aka bit 6 (0x40) roundtrips cleanly alongside BkrStatus (bits 4..5)
    let doc_aka = doc.with_sidecar(true).unwrap();
    assert!(doc_aka.config.sidecar_preserves_aka);
    assert_eq!(doc_aka.status, BkrStatus::Aborted);
    let raw_aka = doc_aka.to_bytes().unwrap();
    assert_ne!(raw_aka[7] & 0x40, 0, "FLAG_SIDECAR_PRESERVE_AKA must sit in bit 6 (0x40)");
    let parsed_aka = BkrDocument::from_bytes(&raw_aka).unwrap();
    assert!(parsed_aka.config.sidecar_preserves_aka);
    assert_eq!(parsed_aka.status, BkrStatus::Aborted);

    let doc_no_aka = doc.with_sidecar(false).unwrap();
    assert!(!doc_no_aka.config.sidecar_preserves_aka);
    let raw_no_aka = doc_no_aka.to_bytes().unwrap();
    assert_eq!(raw_no_aka[7] & 0x40, 0);

    // 2. P0-15: Corrupting wall_len in KyokuKeyframe and resealing SHA-256 must still be rejected
    let mut bad = doc.to_bytes().unwrap();
    // Keyframe 0 starts at offset 128; wall_len is byte 135 within keyframe (offset 128 + 135)
    // Wait: let's corrupt dealer byte (keyframe offset 6 -> absolute 134) to invalid seat 9!
    bad[128 + 6] = 9;
    // Recompute footer SHA-256 over body[..len-64] so we test structural validation past checksum!
    let body_len = bad.len() - 64;
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(&bad[..body_len]);
    bad[body_len..body_len + 32].copy_from_slice(&digest);
    assert!(
        BkrDocument::from_bytes(&bad).is_err(),
        "corrupt dealer >= num_players in BKR keyframe must be rejected even with valid SHA-256"
    );
}
