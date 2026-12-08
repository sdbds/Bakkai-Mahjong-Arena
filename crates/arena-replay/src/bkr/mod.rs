//! Proprietary `.bkr` (`BKR1`) binary replay container, LUT-5 keyframes,
//! 32-bit aligned event stream, `384 B` training/seek sidecar, and format converters.

pub mod codec;
pub mod convert;
pub mod format;
pub mod recorder;
pub mod state_tracker;
pub mod tenhou_direct;

pub use codec::{
    BkrDocument, BkrKyoku, read_bkr_file, sidecar_frames_to_raw_bytes, write_bkr_file,
};
pub use convert::{bkr_to_mjai, mjai_to_bkr, tenhou_xml_to_bkr};
pub use format::{
    BKR_FOOTER_BYTES, BKR_HEADER_BYTES, BKR_MAGIC, BkrFooterSeal, BkrHeader, BkrRecorderConfig,
    BkrStatus, DrawReason, EventOpcode, EventWord32, KYOKU_KEYFRAME_BYTES, KyokuKeyframe,
    KyokuSettlement, SETTLEMENT_DRAW_BYTES, SETTLEMENT_WIN_BYTES, SIDECAR_FRAME_BYTES,
    SettlementDraw, SettlementWin, SidecarFrame,
};
pub use recorder::{BkrRecorder, CommittedSeatInput};
pub use state_tracker::{BkrTableState, encode_event_action_id};
pub use tenhou_direct::{
    TenhouGoType, TenhouRoomTier, parse_tenhou_go_type, tenhou_xml_to_bkr_direct,
    tenhou_xml_to_bkr_sanma_hanchan_aka,
};

#[cfg(test)]
mod tests {
    use super::*;
    use arena_lut::rule::GameRule;
    use arena_rules::game::Game;

    fn play_full_match_with_recorder(
        mode: &str,
        round_mode: &str,
        seed_hex: &str,
        rule: GameRule,
        config: BkrRecorderConfig,
    ) -> (Game, BkrDocument) {
        let mut game = Game::with_rule(mode, round_mode, seed_hex, rule).unwrap();
        let seed = u64::from_str_radix(seed_hex, 16).unwrap();
        let mut rec =
            BkrRecorder::from_game(&game, seed, [2, 5], 1_700_000_000_000, config, None).unwrap();

        let np = if mode == "sanma" { 3u8 } else { 4u8 };
        let mut step_no = 0u32;
        while !game.active_seats().is_empty() && step_no < 5000 {
            let before = game.read();
            let menus: Vec<serde_json::Value> = (0..np).map(|s| game.choices(s)).collect();
            let active = game.active_seats();
            let mut inputs = Vec::new();
            let mut last_out = serde_json::Value::Null;
            let rev = game.revision;

            for seat in active {
                let cands = menus[seat as usize].as_array().unwrap();
                // Prefer Tsumo/Ron if available, else Pass on response windows (to exercise CallPassMeta!), else first discard
                let chosen = cands
                    .iter()
                    .find(|c| matches!(c["kind"].as_str(), Some("Tsumo" | "Ron")))
                    .or_else(|| cands.iter().find(|c| c["kind"] == "Pass"))
                    .unwrap_or(&cands[0]);
                inputs.push(CommittedSeatInput {
                    seat,
                    candidate_kind: chosen["kind"].as_str().unwrap().to_owned(),
                    dt_ms: 120 + (step_no % 50) * 10,
                    input_source: 0,
                });
                last_out = game
                    .submit(rev, seat, chosen["id"].as_str().unwrap())
                    .unwrap();
            }

            if game.revision != rev {
                let after_frames = last_out["frames"].as_array().unwrap();
                rec.record_transition(&before, Some(&menus), &inputs, after_frames, None)
                    .unwrap();
            }
            step_no += 1;
        }
        let doc = rec.finish(1_700_000_999_000).unwrap();
        (game, doc)
    }

    #[test]
    fn yonma_hanchan_bkr_compact_and_sidecar_roundtrip_and_tamper_seal() {
        let (_, doc_compact) = play_full_match_with_recorder(
            "yonma",
            "south",
            "000000000000002a",
            GameRule::default_tenhou(),
            BkrRecorderConfig::compact_selfplay(),
        );
        assert_eq!(doc_compact.status, BkrStatus::Completed);
        assert!(!doc_compact.kyokus.is_empty());

        let bytes_compact = doc_compact.to_bytes().unwrap();
        // Full 4-player hanchan must be well under 12 KB raw (vs 31.3 MB legacy .bkr!)
        assert!(
            bytes_compact.len() < 12_000,
            "unexpectedly large compact .bkr: {} bytes",
            bytes_compact.len()
        );

        let decoded = BkrDocument::from_bytes(&bytes_compact).unwrap();
        assert_eq!(decoded, doc_compact);

        // Attach sidecar and verify 64-byte alignment of `sidecar_offset` + exact parity with on-the-fly materialization
        let doc_with_sc = decoded.with_sidecar(false).unwrap();
        assert!(!doc_with_sc.sidecar.is_empty());
        let bytes_sc = doc_with_sc.to_bytes().unwrap();
        let hdr = BkrHeader::from_bytes(bytes_sc[0..BKR_HEADER_BYTES].try_into().unwrap()).unwrap();
        assert_eq!(
            hdr.sidecar_offset % 64,
            0,
            "sidecar_offset must be 64B aligned"
        );
        let decoded_sc = BkrDocument::from_bytes(&bytes_sc).unwrap();
        assert_eq!(decoded_sc.sidecar, doc_with_sc.sidecar);

        // Verify MJAI export passes referee validation
        let mjai = bkr_to_mjai(&decoded).unwrap();
        crate::mjai::validate_mjai_game(&mjai, Some(decoded.rule)).unwrap();

        // Flip 1 bit in payload -> SHA-256 seal must reject
        let mut corrupted = bytes_compact.clone();
        let mid = corrupted.len() / 2;
        corrupted[mid] ^= 0x01;
        assert!(BkrDocument::from_bytes(&corrupted).is_err());
    }

    #[test]
    fn sanma_and_wrc_zero_aka_and_pass_meta_switch_work() {
        // 1. Human-match config (`record_pass_meta = true`) vs compact (`false`)
        let (_, doc_pass) = play_full_match_with_recorder(
            "yonma",
            "east",
            "0000000000000007",
            GameRule::default_wrc(),
            BkrRecorderConfig::human_match(),
        );
        let has_pass_op = doc_pass
            .kyokus
            .iter()
            .flat_map(|k| &k.events)
            .any(|w| w.opcode() == EventOpcode::CallPassMeta);
        assert!(
            has_pass_op,
            "human_match config should record CallPassMeta words"
        );
        let wrc_mjai = bkr_to_mjai(&doc_pass).unwrap();
        let wrc_str = serde_json::to_string(&wrc_mjai).unwrap();
        assert!(
            !wrc_str.contains("5mr") && !wrc_str.contains("5pr") && !wrc_str.contains("5sr"),
            "WRC zero-aka .bkr -> MJAI must never emit red five strings"
        );

        // Roundtrip MJAI -> BKR -> MJAI
        let rebuilt = mjai_to_bkr(
            &wrc_mjai,
            Some(GameRule::default_wrc()),
            BkrRecorderConfig::compact_selfplay(),
        )
        .unwrap();
        assert_eq!(rebuilt.kyokus.len(), doc_pass.kyokus.len());
        assert_eq!(rebuilt.final_scores, doc_pass.final_scores);

        // 2. Sanma (3-player) match roundtrip + seeking
        let (_, doc_sanma) = play_full_match_with_recorder(
            "sanma",
            "east",
            "0000000000000019",
            GameRule::default_sanma_tenhou(),
            BkrRecorderConfig::training_bundle(),
        );
        let sanma_bytes = doc_sanma.to_bytes().unwrap();
        let sanma_dec = BkrDocument::from_bytes(&sanma_bytes).unwrap();
        assert_eq!(sanma_dec.num_players(), 3);
        let mid_ev = sanma_dec.kyokus[0].events.len() / 2;
        let state_mid = sanma_dec.seek_state(0, mid_ev).unwrap();
        assert_eq!(state_mid.num_players, 3);
    }

    #[test]
    fn end_game_unclaimed_riichi_sticks_preserved_in_seek_state_and_mjai_export() {
        // Play an east-only match preferring Riichi & Pass so unclaimed sticks remain at game end.
        // We scan a few deterministic seeds to find one ending with non-zero end-game pot deltas.
        let mut tested = false;
        for seed in 1u64..40 {
            let seed_hex = format!("{seed:016x}");
            let mut game =
                Game::with_rule("yonma", "east", &seed_hex, GameRule::default_tenhou()).unwrap();
            let mut rec = BkrRecorder::from_game(
                &game,
                seed,
                [1, 1],
                1_700_000_000_000,
                BkrRecorderConfig::compact_selfplay(),
                None,
            )
            .unwrap();

            let mut step_no = 0u32;
            while !game.active_seats().is_empty() && step_no < 4000 {
                let before = game.read();
                let menus: Vec<serde_json::Value> = (0..4).map(|s| game.choices(s)).collect();
                let active = game.active_seats();
                let mut inputs = Vec::new();
                let mut last_out = serde_json::Value::Null;
                let rev = game.revision;
                for seat in active {
                    let cands = menus[seat as usize].as_array().unwrap();
                    // Prefer RiichiDiscard or Pass (skip Ron/Tsumo so riichi sticks stay unclaimed!)
                    let chosen = cands
                        .iter()
                        .find(|c| c["kind"] == "RiichiDiscard")
                        .or_else(|| cands.iter().find(|c| c["kind"] == "Pass"))
                        .or_else(|| cands.iter().find(|c| c["kind"] == "Discard"))
                        .unwrap_or(&cands[0]);
                    inputs.push(CommittedSeatInput {
                        seat,
                        candidate_kind: chosen["kind"].as_str().unwrap().to_owned(),
                        dt_ms: 10,
                        input_source: 0,
                    });
                    last_out = game
                        .submit(rev, seat, chosen["id"].as_str().unwrap())
                        .unwrap();
                }
                if game.revision != rev {
                    let after_frames = last_out["frames"].as_array().unwrap();
                    rec.record_transition(&before, Some(&menus), &inputs, after_frames, None)
                        .unwrap();
                }
                step_no += 1;
            }
            let doc = rec.finish(1_700_000_999_000).unwrap();
            let mjai = bkr_to_mjai(&doc).unwrap();
            let end_ev = mjai.last().unwrap();
            assert_eq!(end_ev["type"], "end_game");
            let end_deltas: Vec<i32> = end_ev["deltas"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i32)
                .collect();
            if end_deltas.iter().all(|&d| d == 0) {
                continue;
            }

            // Found a completed match with unclaimed end-game riichi sticks!
            // 1. Stepping/seeking to the last event must match authoritative `doc.final_scores` and clear sticks!
            let last_k = doc.kyokus.len() - 1;
            let last_ev = doc.kyokus[last_k].events.len();
            let final_state = doc.seek_state(last_k, last_ev).unwrap();
            assert_eq!(final_state.scores, doc.final_scores);
            assert_eq!(final_state.riichi_sticks, 0);

            // 2. Accumulating exported MJAI deltas (including `end_game.deltas`) must match `doc.final_scores`!
            let mut acc = [0i32; 4];
            for ev in &mjai {
                match ev["type"].as_str().unwrap_or("") {
                    "start_kyoku" => {
                        for (i, v) in ev["scores"].as_array().unwrap().iter().take(4).enumerate() {
                            acc[i] = v.as_i64().unwrap() as i32;
                        }
                    }
                    "reach_accepted" => {
                        acc[ev["actor"].as_u64().unwrap() as usize] -= 1000;
                    }
                    "hora" | "ryukyoku" | "end_game" => {
                        if let Some(ds) = ev["deltas"].as_array() {
                            for (i, v) in ds.iter().take(4).enumerate() {
                                acc[i] += v.as_i64().unwrap() as i32;
                            }
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(acc, doc.final_scores);
            assert_eq!(
                end_ev["scores"],
                serde_json::json!(doc.final_scores.to_vec())
            );

            // 3. MJAI validation and MJAI -> BKR roundtrip must succeed and preserve `final_scores`!
            crate::mjai::validate_mjai_game(&mjai, Some(doc.rule)).unwrap();
            let rebuilt =
                mjai_to_bkr(&mjai, Some(doc.rule), BkrRecorderConfig::compact_selfplay()).unwrap();
            assert_eq!(rebuilt.final_scores, doc.final_scores);

            tested = true;
            break;
        }
        assert!(
            tested,
            "expected at least one seed to end with unclaimed riichi sticks"
        );
    }
}
