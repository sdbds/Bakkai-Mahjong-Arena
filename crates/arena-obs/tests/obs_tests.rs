//! Unit & parity tests for `arena-obs` (4P/3P observations, kawa red-5 bugfix, OnlineV5Tracker).

use std::collections::HashMap;

use arena_engine::state_3p::GameState3P;
use arena_engine::state_4p::GameState;
use arena_engine::state_4p::legal_actions::GameStateLegalActions;
use arena_lut::action::{Action, ActionType};
use arena_lut::rule::GameRule;
use arena_lut::types::{Meld, MeldType};
use arena_obs::mjai_select::{ParsedMjai, select_action};
use arena_obs::{
    Observation, Observation3P, OnlineV5Tracker, build_observation_3p, build_observation_4p,
};

#[test]
fn kawa_overview_4p_red5_fixed_and_rule_aware() {
    // Physical IDs: red 5m=16 (t34=4), red 5p=52 (t34=13), red 5s=88 (t34=22)
    // Old buggy code checked 20|24|28 (6m/7m/8m) and wrote to 5|14|23!
    let mut rule = GameRule::default_tenhou();
    let mut obs = Observation::new_with_rule(
        0,
        [vec![], vec![], vec![], vec![]],
        [vec![], vec![], vec![], vec![]],
        [vec![16, 20, 52, 24, 88, 28], vec![], vec![], vec![]],
        vec![],
        [25000; 4],
        [false; 4],
        vec![],
        vec![],
        0,
        0,
        0,
        0,
        0,
        vec![],
        false,
        [None; 4],
        [None; 4],
        None,
        None,
        rule,
    );
    let kawa = obs.encode_kawa_overview();
    // Player 0, channels 4/5/6 (aka5m/5p/5s) at exact tile34 indices 4, 13, 22
    assert_eq!(kawa[4 * 34 + 4], 1.0);
    assert_eq!(kawa[5 * 34 + 13], 1.0);
    assert_eq!(kawa[6 * 34 + 22], 1.0);
    // Old buggy indices 5, 14, 23 must be 0!
    assert_eq!(kawa[4 * 34 + 5], 0.0);
    assert_eq!(kawa[5 * 34 + 14], 0.0);
    assert_eq!(kawa[6 * 34 + 23], 0.0);

    // Zero-aka rule: 16/52/88 must NOT be flagged as red!
    rule.aka_man = 0;
    rule.aka_pin = 0;
    rule.aka_sou = 0;
    obs.rule = rule;
    let kawa0 = obs.encode_kawa_overview();
    assert_eq!(kawa0[4 * 34 + 4], 0.0);
    assert_eq!(kawa0[5 * 34 + 13], 0.0);
    assert_eq!(kawa0[6 * 34 + 22], 0.0);

    // 2x red-5p rule (tiles 52 & 53): tile 53 must be flagged!
    rule.aka_pin = 2;
    obs.rule = rule;
    obs.discards[0] = vec![53];
    let kawa4 = obs.encode_kawa_overview();
    assert_eq!(kawa4[5 * 34 + 13], 1.0);
}

#[test]
fn kawa_overview_3p_red5_fixed() {
    let obs = Observation3P::new_with_rule(
        0,
        [vec![], vec![], vec![]],
        [vec![], vec![], vec![]],
        [vec![52, 88], vec![], vec![]],
        vec![],
        [35000; 3],
        [false; 3],
        vec![],
        vec![],
        0,
        0,
        0,
        0,
        0,
        vec![],
        false,
        [None; 3],
        [None; 3],
        None,
        None,
        GameRule::default_tenhou(),
    );
    let kawa = obs.encode_kawa_overview();
    // compact(13)=6, compact(22)=15
    assert_eq!(kawa[5 * 27 + 6], 1.0);
    assert_eq!(kawa[6 * 27 + 15], 1.0);
}

#[test]
fn build_observations_and_base64_roundtrip() {
    let mut s4 = GameState::new(0, false, Some(7), 0, GameRule::default_tenhou());
    let obs4 = build_observation_4p(&mut s4, 0);
    assert_eq!(obs4.encode().len(), 74 * 34);
    assert_eq!(obs4.encode_extended().len(), 215 * 34);
    assert!(!obs4.encode_seq_progression().is_empty());
    let b64 = obs4.serialize_to_base64().unwrap();
    let rt = Observation::deserialize_from_base64(&b64).unwrap();
    assert_eq!(rt.hands, obs4.hands);
    assert_eq!(rt.encode_extended(), obs4.encode_extended());

    let mut s3 = GameState3P::new(3, false, Some(7), 0, GameRule::default_tenhou());
    let obs3 = build_observation_3p(&mut s3, 0);
    assert_eq!(obs3.encode().len(), 74 * 27);
    assert_eq!(obs3.encode_extended().len(), 215 * 27);
    let b64_3 = obs3.serialize_to_base64().unwrap();
    let rt3 = Observation3P::deserialize_from_base64(&b64_3).unwrap();
    assert_eq!(rt3.hands, obs3.hands);
}

#[test]
fn v5_tracker_zero_json_matches_mjai_replay_bit_exact() {
    let mut st = GameState::new(1, false, Some(12345), 0, GameRule::default_tenhou());
    let mut tr_fast = [
        OnlineV5Tracker::new(0),
        OnlineV5Tracker::new(1),
        OnlineV5Tracker::new(2),
        OnlineV5Tracker::new(3),
    ];
    let mut tr_mjai = [
        OnlineV5Tracker::new(0),
        OnlineV5Tracker::new(1),
        OnlineV5Tracker::new(2),
        OnlineV5Tracker::new(3),
    ];
    let mut cursors = [0usize; 4];
    let mut checked = 0usize;

    while !st.is_done {
        let mut acts = HashMap::new();
        for &pid in &st.active_players {
            let p = usize::from(pid);
            let now = st.events.len();
            let ev_slice = &st.events[cursors[p]..now];
            tr_fast[p].feed_engine_events(ev_slice, &st.rule);
            for ev in ev_slice {
                let line = ev.render_mjai(Some(pid), &st.rule);
                tr_mjai[p].feed_mjai_str(&line);
            }
            cursors[p] = now;

            let legals = st._get_legal_actions_internal(pid);
            let f1 = tr_fast[p].prepare_decision(&legals, &st.rule);
            let f2 = tr_mjai[p].prepare_decision(&legals, &st.rule);
            if let (Some(a), Some(b)) = (f1.features, f2.features) {
                checked += 1;
                assert_eq!(a.b_pre, b.b_pre, "b_pre mismatch at decision {checked}");
                assert_eq!(a.g_pre, b.g_pre, "g_pre mismatch at decision {checked}");
                assert_eq!(a.ev_seq, b.ev_seq, "ev_seq mismatch at decision {checked}");
                assert_eq!(
                    a.call_feat, b.call_feat,
                    "call_feat mismatch at decision {checked}"
                );
                assert_eq!(
                    a.r_tiles, b.r_tiles,
                    "r_tiles mismatch at decision {checked}"
                );
                assert_eq!(a.r_ured, b.r_ured, "r_ured mismatch at decision {checked}");
                assert_eq!(
                    a.opp_stat, b.opp_stat,
                    "opp_stat mismatch at decision {checked}"
                );
                assert_eq!(a.opp_is_oya, b.opp_is_oya, "opp_is_oya mismatch");
                assert_eq!(a.reader_events, b.reader_events, "reader_events mismatch");
                assert_eq!(a.mask_46, b.mask_46);
                assert_eq!(a.kan_mask, b.kan_mask);
            }
            if let Some(a) = legals.first() {
                acts.insert(pid, a.clone());
            }
        }
        st.step(&acts);
    }
    assert!(
        checked >= 50,
        "expected >= 50 decisions checked, got {checked}"
    );
}

#[test]
fn obs_4p_chi_availability_tiles_left_dora_seen_and_rel_order() {
    let mut obs = Observation::new_with_rule(
        1,
        [
            vec![],
            vec![0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52],
            vec![],
            vec![],
        ],
        [
            vec![],
            vec![],
            vec![Meld::new(MeldType::Pon, vec![5, 6, 7], true, 1, Some(5))],
            vec![],
        ],
        [vec![], vec![5], vec![], vec![]],
        vec![0], // 1m indicator -> 2m (t34=1) is dora
        [25000; 4],
        [false; 4],
        vec![Action::new(ActionType::Chi, Some(12), vec![4, 8], Some(1))],
        vec![],
        0,
        0,
        0,
        0,
        0,
        vec![],
        false,
        [Some(36), None, Some(108), None],
        [Some(36), None, Some(108), None],
        None,
        Some(52),
        GameRule::default_tenhou(),
    );
    let base = obs.encode();
    // 136 - (14 dead + 13 s0 + 14 s1 + 10 s2 + 13 s3 + 1 discard + 2 meld non-called) = 69
    assert!((base[30 * 34] - 69.0 / 70.0).abs() < 1e-6);
    assert_eq!(obs.encode_seq_sparse(0)[4], 13 + 69);
    // Relative slot 0 is seat 1: 2m(4) + 5mr(16) + 5pr(52) = 3 dora; discarded 2m(5) excluded.
    assert!((base[55 * 34] - 3.0 / 12.0).abs() < 1e-6);
    // Relative slot 1 is seat 2: pon of 2m(5,6,7) = 3 dora.
    assert!((base[56 * 34] - 3.0 / 12.0).abs() < 1e-6);
    // Seen count for 2m (t34=1): hand(4) + discard(5) + meld non-called(6,7) = 4 (not 5).
    assert!((base[63 * 34 + 1] - 1.0).abs() < 1e-6);

    // Chi high / low / mid classification compares called tile against consumed range.
    let av_hi = obs.encode_action_availability();
    assert_eq!((av_hi[1], av_hi[2], av_hi[3]), (0.0, 0.0, 1.0));
    obs._legal_actions = vec![Action::new(ActionType::Chi, Some(0), vec![4, 8], Some(1))];
    let av_lo = obs.encode_action_availability();
    assert_eq!((av_lo[1], av_lo[2], av_lo[3]), (1.0, 0.0, 0.0));
    obs._legal_actions = vec![Action::new(ActionType::Chi, Some(4), vec![0, 8], Some(1))];
    let av_mid = obs.encode_action_availability();
    assert_eq!((av_mid[1], av_mid[2], av_mid[3]), (0.0, 1.0, 0.0));

    // Relative seat ordering for viewer seat 1 -> opponents [2, 3, 0].
    let kawa = obs.encode_kawa_overview();
    assert_eq!(kawa[1], 1.0);
    assert_eq!(kawa[7 * 34 + 1], 0.0);
    let rs = obs.encode_riichi_sutehais();
    assert!((rs[0] - 27.0 / 33.0).abs() < 1e-6);
    assert_eq!(rs[3], 0.0);
    assert!((rs[6] - 9.0 / 33.0).abs() < 1e-6);
    let lt = obs.encode_last_tedashis();
    assert!((lt[0] - 27.0 / 33.0).abs() < 1e-6);
    assert_eq!(lt[3], 0.0);
    assert!((lt[6] - 9.0 / 33.0).abs() < 1e-6);
}

#[test]
fn obs_3p_tiles_left_kita_round_progress_and_14_tile_waits() {
    let mut s3 = GameState3P::new(5, false, Some(7), 0, GameRule::default_sanma_tenhou());
    let mut obs3 = build_observation_3p(&mut s3, 0);
    assert!(obs3.waits.is_empty() && !obs3.is_tenpai);
    assert!((obs3.encode()[30 * 27] - 54.0 / 55.0).abs() < 1e-6);
    obs3.kita_tiles[0].push(120);
    obs3.round_wind = 1;
    obs3.kyoku_index = 2;
    let enc = obs3.encode();
    assert!((enc[30 * 27] - 53.0 / 55.0).abs() < 1e-6);
    assert!((enc[54 * 27] - 1.0).abs() < 1e-6);

    // Extracted North (kita) adds 1 dora each, plus 1 per dora indicator pointing to North (West = 116).
    obs3.hands[0] = vec![0, 1, 2, 3, 32, 33, 34, 35, 36, 37, 38, 39, 40];
    obs3.melds = [vec![], vec![], vec![]];
    obs3.kita_tiles = [vec![120], vec![121, 122], vec![]];
    obs3.dora_indicators = vec![108]; // East -> South is dora
    let enc_no_ind = obs3.encode();
    assert!((enc_no_ind[55 * 27] - 1.0 / 12.0).abs() < 1e-6);
    assert!((enc_no_ind[56 * 27] - 2.0 / 12.0).abs() < 1e-6);
    assert_eq!(enc_no_ind[57 * 27], 0.0);

    obs3.dora_indicators = vec![116]; // West -> North is dora
    let enc_north_ind = obs3.encode();
    assert!((enc_north_ind[55 * 27] - 2.0 / 12.0).abs() < 1e-6);
    assert!((enc_north_ind[56 * 27] - 4.0 / 12.0).abs() < 1e-6);
    assert_eq!(enc_north_ind[57 * 27], 0.0);

    let mut s4 = GameState::new(0, false, Some(7), 0, GameRule::default_tenhou());
    let obs4 = build_observation_4p(&mut s4, 0);
    assert!(obs4.waits.is_empty() && !obs4.is_tenpai);
}

#[test]
fn sequence_features_latest_start_kyoku_seat_bounds_and_ankan() {
    let obs = Observation::new_with_rule(
        0,
        [vec![], vec![], vec![], vec![]],
        [vec![], vec![], vec![], vec![]],
        [vec![], vec![], vec![], vec![]],
        vec![],
        [25000; 4],
        [false; 4],
        vec![Action::new(ActionType::Ron, Some(0), vec![], Some(0))],
        vec![
            r#"{"type":"start_kyoku","honba":0,"kyotaku":0,"scores":[25000,25000,25000,25000]}"#
                .to_owned(),
            r#"{"type":"start_kyoku","honba":2,"kyotaku":1,"scores":[30000,20000,25000,25000]}"#
                .to_owned(),
            r#"{"type":"dahai","actor":9,"pai":"1m","tsumogiri":false}"#.to_owned(),
            r#"{"type":"pon","actor":1,"target":7,"pai":"1m","consumed":["1m","1m"]}"#.to_owned(),
            r#"{"type":"ankan","actor":2,"consumed":["1m","1m","1m","1m"]}"#.to_owned(),
        ],
        0,
        0,
        0,
        0,
        0,
        vec![],
        false,
        [None; 4],
        [None; 4],
        None,
        None,
        GameRule::default_tenhou(),
    );
    let num = obs.encode_seq_numeric();
    assert_eq!(num[6], 2.0);
    assert_eq!(num[8], 30000.0);
    let prog = obs.encode_seq_progression();
    assert_eq!(prog.len(), 3);
    assert!(prog.iter().all(|row| row[0] <= 4 && row[4] <= 4));
    assert_eq!(obs.encode_seq_candidates().len(), 1);
}

#[test]
fn mjai_select_and_v5_tracker_input_validation() {
    let rule = GameRule::default_tenhou();
    let legals = vec![
        Action::new(ActionType::Discard, Some(0), vec![], Some(0)),
        Action::new(ActionType::Pon, Some(16), vec![17, 18], Some(0)),
        Action::new(ActionType::Ankan, Some(0), vec![0, 1, 2, 3], Some(0)),
        Action::new(ActionType::Riichi, None, vec![], Some(0)),
    ];
    let empty_disc = ParsedMjai::from_json_str(r#"{"type":"dahai"}"#).unwrap();
    assert!(select_action(&legals, &empty_disc, None, false, &rule).is_none());
    let empty_pon = ParsedMjai::from_json_str(r#"{"type":"pon"}"#).unwrap();
    assert!(select_action(&legals, &empty_pon, None, false, &rule).is_none());
    let empty_ankan = ParsedMjai::from_json_str(r#"{"type":"ankan"}"#).unwrap();
    assert!(select_action(&legals, &empty_ankan, None, false, &rule).is_none());
    let plain_pon =
        ParsedMjai::from_json_str(r#"{"type":"pon","pai":"5m","consumed":["5m","5m"]}"#).unwrap();
    assert_eq!(
        select_action(&legals, &plain_pon, None, false, &rule).map(|a| a.action_type),
        Some(ActionType::Pon)
    );
    let riichi = ParsedMjai::from_json_str(r#"{"type":"reach"}"#).unwrap();
    assert_eq!(
        select_action(&legals, &riichi, None, false, &rule).map(|a| a.action_type),
        Some(ActionType::Riichi)
    );

    let mut tr = OnlineV5Tracker::new(0);
    assert!(!tr.feed_mjai_value(&serde_json::json!({"type": "start_kyoku", "oya": 4})));
    assert!(!tr.feed_mjai_value(&serde_json::json!({
        "type": "ankan",
        "actor": 0,
        "consumed": ["1m", "1m", "1m"]
    })));
}

#[test]
fn find_action_preserves_drawn_red_five_over_normal_five() {
    let rule = GameRule::default_tenhou();
    // Holding normal 5p (53) and drawing red 0p (52): action_id=13 must discard normal 5p (53).
    let legals_4p = vec![
        Action::new(ActionType::Discard, Some(52), vec![], Some(0)),
        Action::new(ActionType::Discard, Some(53), vec![], Some(0)),
    ];
    let obs4 = Observation::new_with_rule(
        0,
        [vec![52, 53], vec![], vec![], vec![]],
        [vec![], vec![], vec![], vec![]],
        [vec![], vec![], vec![], vec![]],
        vec![0],
        [25000; 4],
        [false; 4],
        legals_4p,
        vec![],
        0,
        0,
        0,
        0,
        0,
        vec![],
        false,
        [None; 4],
        [None; 4],
        None,
        Some(52),
        rule,
    );
    let chosen4 = obs4.find_action(13).expect("5p discard");
    assert_eq!(
        chosen4.tile,
        Some(53),
        "4P must keep drawn red 0p and discard normal 5p"
    );

    // Holding normal 5p (53) and drawing normal 5p (54): must prefer drawn 5p (54, tsumogiri).
    let mut obs4_norm = obs4.clone();
    obs4_norm._legal_actions = vec![
        Action::new(ActionType::Discard, Some(53), vec![], Some(0)),
        Action::new(ActionType::Discard, Some(54), vec![], Some(0)),
    ];
    obs4_norm.drawn_tile = Some(54);
    assert_eq!(obs4_norm.find_action(13).unwrap().tile, Some(54));

    // Same red-preservation check for 3P Observation3P (action_id=6 for 5p).
    let legals_3p = vec![
        Action::new(ActionType::Discard, Some(52), vec![], Some(0)),
        Action::new(ActionType::Discard, Some(53), vec![], Some(0)),
    ];
    let obs3 = Observation3P::new(
        0,
        [vec![52, 53], vec![], vec![]],
        [vec![], vec![], vec![]],
        [vec![], vec![], vec![]],
        vec![0],
        [35000; 3],
        [false; 3],
        legals_3p,
        vec![],
        0,
        0,
        0,
        0,
        0,
        vec![],
        false,
        [None; 3],
        [None; 3],
        None,
        Some(52),
    );
    let chosen3 = obs3.find_action(6).expect("3P 5p discard");
    assert_eq!(
        chosen3.0.tile,
        Some(53),
        "3P must keep drawn red 0p and discard normal 5p"
    );
}
