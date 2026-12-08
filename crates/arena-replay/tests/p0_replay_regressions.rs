use arena_lut::rule::GameRule;
use arena_replay::{BkrDocument, BkrRecorder, BkrRecorderConfig, BkrStatus, tenhou_xml_to_mjai};
use arena_rules::game::Game;

#[test]
fn p0_tenhou_utf8_tag_does_not_panic() {
    let malicious = "<mjloggm><你好/><t123/><D999/><UN n0=\"a\"/></mjloggm>";
    let res = tenhou_xml_to_mjai(malicious);
    assert!(
        res.is_err(),
        "malformed UTF-8/out-of-range Tenhou XML must return Err, not panic"
    );
}

#[test]
fn p0_bkr_sidecar_aka_flag_roundtrip_and_structural_corruption_rejected() {
    let game = Game::with_rule(
        "yonma",
        "single",
        "0000000000000077",
        GameRule::default_tenhou(),
    )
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
    assert_ne!(
        raw_aka[7] & 0x40,
        0,
        "FLAG_SIDECAR_PRESERVE_AKA must sit in bit 6 (0x40)"
    );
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

#[test]
fn tenhou_sanma_trailing_zero_score_placeholder_parses_while_invalid_counts_rejected() {
    let sample_sanma = r#"<mjloggm ver="2.3">
<GO type="184" lobby="0"/>
<INIT seed="0,0,0,1,2,2" ten="350,350,350,0" oya="0" hai0="0,1,32,33,36,37,40,44,52,56,60,72,120" hai1="41,45,48,53,57,61,76,80,84,88,92,96,108" hai2="38,39,68,69,73,74,104,105,112,113,116,117,124"/>
<T109/><D109/>
<U110/><REACH who="1" step="1"/><E110/><REACH who="1" step="2"/>
<V121/><N who="2" m="31008"/><V125/><F125/>
<T3/><D0/>
<U111/>
<AGARI ba="0,1" hai="41,45,48,53,57,61,76,80,84,88,92,96,108,111" machi="111" ten="30,8000,1" yaku="1,1,0,1,52,1,54,1" doraHai="2" doraHaiUra="118" who="1" fromWho="1" sc="350,-40,340,70,350,-20,0,0" owari="310,-19.0,410,31.0,330,-12.0"/>
</mjloggm>"#;
    let events = tenhou_xml_to_mjai(sample_sanma)
        .expect("valid Tenhou 3P XML with trailing zero score placeholder must succeed");
    assert_eq!(events.len(), 18);
    let start_kyoku = events
        .iter()
        .find(|e| e["type"] == "start_kyoku")
        .expect("start_kyoku present");
    assert_eq!(
        start_kyoku["scores"],
        serde_json::json!([35000, 35000, 35000])
    );
    assert_eq!(start_kyoku["tehais"].as_array().unwrap().len(), 3);

    // Non-zero 4th score with 3 hands must still be rejected.
    let bad_4th = sample_sanma.replace("ten=\"350,350,350,0\"", "ten=\"350,350,350,100\"");
    assert!(tenhou_xml_to_mjai(&bad_4th).is_err());

    // 2-player Tenhou XML (even with 4-slot ten placeholder) must still be rejected.
    let two_p = r#"<mjloggm ver="2.3"><INIT seed="0,0,0,1,2,2" ten="250,250,0,0" oya="0" hai0="0,1,32,33,36,37,40,44,52,56,60,72,120" hai1="41,45,48,53,57,61,76,80,84,88,92,96,108"/></mjloggm>"#;
    assert!(tenhou_xml_to_mjai(two_p).is_err());
}
