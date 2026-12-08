//! Unit & parity tests for `arena-obs` (4P/3P observations, kawa red-5 bugfix, OnlineV5Tracker).

use std::collections::HashMap;

use arena_engine::state_3p::GameState3P;
use arena_engine::state_4p::GameState;
use arena_engine::state_4p::legal_actions::GameStateLegalActions;
use arena_lut::rule::GameRule;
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
