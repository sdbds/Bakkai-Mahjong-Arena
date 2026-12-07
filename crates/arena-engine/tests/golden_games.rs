//! Self-contained multi-game regression suite for `arena-engine`:
//! Runs 100 full 4P games + 60 full 3P games verifying incremental `PlayerState` cache
//! invariants, legal-action validity, score conservation, and valid MJAI JSON rendering.

use std::collections::HashMap;

use arena_engine::state_3p::GameState3P;
use arena_engine::state_3p::legal_actions::GameState3PLegalActions;
use arena_engine::state_4p::GameState as GameState4P;
use arena_engine::state_4p::legal_actions::GameStateLegalActions;
use arena_engine::state_4p::player::PlayerState;
use arena_lut::action::{Action, ActionType};
use arena_lut::rule::GameRule;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn pick_stress_action(legals: &[Action], rng: &mut StdRng) -> Action {
    for priority in [
        ActionType::Ron,
        ActionType::Tsumo,
        ActionType::Kakan,
        ActionType::Ankan,
        ActionType::Daiminkan,
        ActionType::Kita,
        ActionType::Riichi,
    ] {
        let matches: Vec<&Action> = legals
            .iter()
            .filter(|a| a.action_type == priority)
            .collect();
        if !matches.is_empty()
            && (priority == ActionType::Ron
                || priority == ActionType::Tsumo
                || rng.random::<u32>() % 10 < 8)
        {
            let idx = (rng.random::<u32>() as usize) % matches.len();
            return matches[idx].clone();
        }
    }
    let calls: Vec<&Action> = legals
        .iter()
        .filter(|a| {
            matches!(
                a.action_type,
                ActionType::Pon | ActionType::Chi | ActionType::KyushuKyuhai
            )
        })
        .collect();
    if !calls.is_empty() && rng.random::<u32>() % 2 == 0 {
        let idx = (rng.random::<u32>() as usize) % calls.len();
        return calls[idx].clone();
    }
    let idx = (rng.random::<u32>() as usize) % legals.len();
    legals[idx].clone()
}

fn verify_player_cache(p: &PlayerState, ctx: &str) {
    let mut expected_counts = [0u8; 34];
    for &t in &p.hand {
        expected_counts[(t / 4) as usize] += 1;
    }
    assert_eq!(p.counts34, expected_counts, "counts34 cache desync: {ctx}");
    let expected_codes = arena_lut::lut::encode34(&expected_counts);
    assert_eq!(
        p.base5_codes, expected_codes,
        "base5_codes cache desync: {ctx}"
    );
    let mut expected_dmask = 0u64;
    for &d in &p.discards {
        expected_dmask |= 1u64 << (d / 4);
    }
    assert_eq!(
        p.discard_mask34, expected_dmask,
        "discard_mask34 cache desync: {ctx}"
    );
}

#[test]
fn regression_100_games_4p_invariants() {
    let mut total_steps = 0usize;
    for game_idx in 0..100u64 {
        let mode = (game_idx % 3) as u8;
        let seed = 10_000 + game_idx;
        let mut st = GameState4P::new(mode, false, Some(seed), 0, GameRule::default_tenhou());
        let mut rng = StdRng::seed_from_u64(seed ^ 0xA5A5_5A5A);

        let mut step_idx = 0usize;
        while !st.is_done {
            step_idx += 1;
            total_steps += 1;
            assert!(step_idx < 20_000, "infinite loop in 4P game {game_idx}");
            let ctx = format!("4P game={game_idx} mode={mode} step={step_idx}");

            let score_sum: i32 = st.players.iter().map(|p| p.score).sum();
            assert_eq!(
                score_sum + (st.riichi_sticks as i32) * 1000,
                100_000,
                "4P score conservation failed: {ctx}"
            );
            for (p, pl) in st.players.iter().enumerate() {
                verify_player_cache(pl, &format!("{ctx} p={p}"));
            }

            let mut actions = HashMap::new();
            for &pid in &st.active_players {
                let legals = st._get_legal_actions_internal(pid);
                assert!(!legals.is_empty(), "active player {pid} has no legal actions: {ctx}");
                actions.insert(pid, pick_stress_action(&legals, &mut rng));
            }
            st.step(&actions);
        }

        // Verify valid MJAI JSON rendering
        let log = st.render_mjai_log();
        assert!(!log.is_empty());
        for (idx, line) in log.iter().enumerate() {
            let v: serde_json::Value = serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("invalid MJAI json at 4P game={game_idx}[{idx}]: {line} ({e})"));
            assert!(v.get("type").is_some());
        }
        for pid in 0..4u8 {
            let p_log = st.take_new_mjai_events(pid);
            assert!(!p_log.is_empty());
        }
    }
    assert!(total_steps > 20_000);
}

#[test]
fn regression_60_games_3p_invariants() {
    let mut total_steps = 0usize;
    for game_idx in 0..60u64 {
        let mode = 3 + (game_idx % 3) as u8;
        let seed = 20_000 + game_idx;
        let mut st = GameState3P::new(mode, false, Some(seed), 0, GameRule::default_sanma_tenhou());
        let mut rng = StdRng::seed_from_u64(seed ^ 0x5A5A_A5A5);

        let mut step_idx = 0usize;
        while !st.is_done {
            step_idx += 1;
            total_steps += 1;
            assert!(step_idx < 20_000, "infinite loop in 3P game {game_idx}");
            let ctx = format!("3P game={game_idx} mode={mode} step={step_idx}");

            let score_sum: i32 = st.players.iter().map(|p| p.score).sum();
            assert_eq!(
                score_sum + (st.riichi_sticks as i32) * 1000,
                105_000,
                "3P score conservation failed: {ctx}"
            );
            for (p, pl) in st.players.iter().enumerate() {
                verify_player_cache(pl, &format!("{ctx} p={p}"));
            }

            let mut actions = HashMap::new();
            for &pid in &st.active_players {
                let legals = st._get_legal_actions_internal(pid);
                assert!(!legals.is_empty(), "active 3P player {pid} has no legal actions: {ctx}");
                actions.insert(pid, pick_stress_action(&legals, &mut rng));
            }
            st.step(&actions);
        }

        let log = st.render_mjai_log();
        assert!(!log.is_empty());
        for (idx, line) in log.iter().enumerate() {
            let v: serde_json::Value = serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("invalid MJAI json at 3P game={game_idx}[{idx}]: {line} ({e})"));
            assert!(v.get("type").is_some());
        }
    }
    assert!(total_steps > 5_000);
}

#[test]
fn mleague_allows_riichi_with_1_to_3_draws_left_and_splits_tied_top_deposit() {
    // 1. Late riichi: tenpai hand (123456789m 123p 55s -> discard 5s to wait, or 14 tiles)
    let mut ml = GameState4P::new(2, false, Some(7), 0, GameRule::default_mleague());
    let mut th = GameState4P::new(2, false, Some(7), 0, GameRule::default_tenhou());
    let tenpai_14: Vec<u8> = vec![0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 88, 92]; // 1..9m 123p 5s 6s
    for st in [&mut ml, &mut th] {
        st.players[0].hand = tenpai_14.clone();
        st.players[0].sync_cache();
        st.drawn_tile = Some(92);
        st.current_player = 0;
        st.active_players = vec![0];
        st.phase = arena_lut::action::Phase::WaitAct;
    }

    for rem in [3u8, 2, 1] {
        ml.wall.drawable_count = rem;
        th.wall.drawable_count = rem;
        let ml_legals = ml._get_legal_actions_internal(0);
        let th_legals = th._get_legal_actions_internal(0);
        assert!(
            ml_legals.iter().any(|a| a.action_type == ActionType::Riichi),
            "M-League must allow riichi with {rem} drawable tiles left"
        );
        assert!(
            !th_legals.iter().any(|a| a.action_type == ActionType::Riichi),
            "Tenhou must forbid riichi with {rem} drawable tiles left"
        );
    }

    // Haitei draw (0 drawable tiles left) is still forbidden in M-League!
    ml.wall.drawable_count = 0;
    assert!(
        !ml._get_legal_actions_internal(0)
            .iter()
            .any(|a| a.action_type == ActionType::Riichi),
        "M-League must forbid riichi on haitei draw (drawable_count == 0)"
    );

    // Execute a late riichi with drawable_count == 2 under M-League (2-step Riichi -> Discard)
    ml.wall.drawable_count = 2;
    let mut acts = HashMap::new();
    acts.insert(0, Action::new(ActionType::Riichi, None, vec![], Some(0)));
    ml.step(&acts);
    assert!(
        ml.players[0].riichi_stage,
        "M-League late riichi must enter riichi_stage cleanly"
    );
    let mut disc_acts = HashMap::new();
    disc_acts.insert(0, Action::new(ActionType::Discard, Some(92), vec![], Some(0)));
    ml.step(&disc_acts);
    assert!(
        ml.players[0].riichi_declared || ml.riichi_pending_acceptance == Some(0),
        "M-League late riichi discard must commit cleanly"
    );

    // 2. Tied 1st-place unclaimed riichi sticks split on All-Last exhaustive draw
    let mut tie_ml = GameState4P::new(2, false, Some(11), 0, GameRule::default_mleague());
    tie_ml.round_wind = 1; // South
    tie_ml.oya = 3;        // South-4 (All-Last)
    tie_ml.riichi_sticks = 2;
    for (i, &sc) in [34_000, 34_000, 15_000, 15_000].iter().enumerate() {
        tie_ml.players[i].score = sc;
        // Noten hands so exhaustive draw ends South-4 with no dealer renchan
        tie_ml.players[i].hand = vec![0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 112, 116, 120];
        tie_ml.players[i].sync_cache();
    }
    tie_ml._trigger_ryukyoku("exhaustive_draw");
    assert!(tie_ml.is_done);
    assert_eq!(tie_ml.riichi_sticks, 0);
    let final_scores: Vec<i32> = tie_ml.players.iter().map(|p| p.score).collect();
    assert_eq!(final_scores, vec![35_000, 35_000, 15_000, 15_000]);
    let end_ev: serde_json::Value =
        serde_json::from_str(tie_ml.render_mjai_log().last().unwrap()).unwrap();
    assert_eq!(end_ev["type"], "end_game");
    assert_eq!(end_ev["deltas"], serde_json::json!([1000, 1000, 0, 0]));
    assert_eq!(end_ev["scores"], serde_json::json!([35_000, 35_000, 15_000, 15_000]));
}

#[test]
fn p0_hora_event_word_preserves_win_tile_and_kuikae_disabled_avoids_deadlock() {
    use arena_lut::bitpack::EventOpcode;
    use arena_lut::types::{Meld, MeldType};

    // 1. P0-04: EventWord32::hora must record actual win_tile (not 0)
    let mut st = GameState4P::new(0, false, Some(123), 0, GameRule::default_tenhou());
    // 123m 456m 789m 123p 55s with drawn 5s (tid=88)
    st.players[0].hand = vec![0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 89, 88];
    st.players[0].sync_cache();
    st.drawn_tile = Some(88);
    st.current_player = 0;
    st.active_players = vec![0];
    st.phase = arena_lut::action::Phase::WaitAct;
    st.event_words.clear();

    let mut acts = HashMap::new();
    acts.insert(0, Action::new(ActionType::Tsumo, None, vec![], Some(0)));
    st.step(&acts);

    let hora_word = st
        .event_words
        .iter()
        .copied()
        .find(|w| w.opcode() == EventOpcode::Hora)
        .expect("EventWord32::Hora must be recorded on Tsumo");
    assert_eq!(hora_word.tid(), 88, "EventWord32::Hora must record exact win_tile=88, not 0");

    // 2. P0-07: With kuikae_forbidden = false, Chi leaving only swap/suji tiles must NOT deadlock
    let mut rule_no_kuikae = GameRule::default_tenhou();
    rule_no_kuikae.kuikae_forbidden = false;
    let mut st_k = GameState4P::new(0, false, Some(456), 0, rule_no_kuikae);
    st_k.players[1].melds = vec![
        Meld::new(MeldType::Pon, vec![108, 109, 110], true, 0, Some(108)),
        Meld::new(MeldType::Pon, vec![112, 113, 114], true, 0, Some(112)),
        Meld::new(MeldType::Pon, vec![116, 117, 118], true, 0, Some(116)),
    ];
    // Concealed: 1m(1), 2m(4), 3m(8), 4m(12). Calling Chi(1m=0 with 2m=4, 3m=8) leaves only [1m(1), 4m(12)]!
    st_k.players[1].hand = vec![1, 4, 8, 12];
    st_k.players[1].sync_cache();
    st_k.current_player = 0;
    st_k.last_discard = Some((0, 0)); // seat 0 discarded 1m(0)
    st_k.phase = arena_lut::action::Phase::WaitResponse;
    st_k.active_players = vec![1];
    let chi_act = Action::new(ActionType::Chi, Some(0), vec![4, 8], Some(1));
    st_k.current_claims.clear();
    st_k.current_claims.insert(1, vec![chi_act.clone()]);

    let mut resp_acts = HashMap::new();
    resp_acts.insert(1, chi_act);
    st_k.step(&resp_acts);

    assert_eq!(st_k.current_player, 1);
    assert!(st_k.players[1].forbidden_discards.is_empty());
    let legals = st_k._get_legal_actions_internal(1);
    assert!(
        legals.iter().any(|a| a.action_type == ActionType::Discard && a.tile == Some(1)),
        "1m must be discardable when kuikae_forbidden=false"
    );
    assert!(
        legals.iter().any(|a| a.action_type == ActionType::Discard && a.tile == Some(12)),
        "4m must be discardable when kuikae_forbidden=false"
    );
}

#[test]
fn regression_game_state_reset_restarts_preset_walls_from_first() {
    let wall0: Vec<u8> = (0..136u8).collect();
    let wall1: Vec<u8> = (0..136u8).rev().collect();
    assert_eq!(wall0[52], 52);
    assert_eq!(wall1[52], 83);

    let mut st = GameState4P::new_with_walls(
        2,
        true,
        Some(42),
        0,
        GameRule::default_tenhou(),
        vec![wall0, wall1],
    )
    .expect("preset walls must be valid");
    assert_eq!(st.drawn_tile, Some(52));

    // Reuse the same GameState to restart a new game: must start from wall0 again, not wall1.
    st.reset();
    st._initialize_round(0, 0, 0, 0, None, Some(vec![25_000; 4]));
    assert_eq!(st.drawn_tile, Some(52));

    // Next round within the restarted game must advance to wall1 (first draw 83).
    st._initialize_round(1, 0, 0, 0, None, None);
    assert_eq!(st.drawn_tile, Some(83));
}

#[test]
fn reset_without_presets_continues_the_seeded_wall_sequence() {
    let mut state = GameState4P::new(2, true, Some(42), 0, GameRule::default_tenhou());
    let mut uninterrupted = state.clone();
    uninterrupted._initialize_round(0, 0, 0, 0, None, None);

    state.reset();
    state._initialize_round(0, 0, 0, 0, None, None);
    assert_eq!(state.wall.wall_digest, uninterrupted.wall.wall_digest);
}

#[test]
fn r2_14_deferred_kan_dora_waits_for_wait_response_resolution() {
    use arena_engine::EngineEvent;
    use arena_lut::action::{Action, ActionType, Phase};
    use arena_lut::types::{Meld, MeldType};
    use std::collections::HashMap;

    // 1. Pending kan-dora from Daiminkan/Kakan must NOT flip before `Dahai` or during `WaitResponse`.
    let mut base = GameState4P::new(0, false, Some(777), 0, GameRule::default_tenhou());
    let init_dora_len = base.wall.dora_indicators.len();
    assert_eq!(init_dora_len, 1);
    base.wall.pending_kan_dora_count = 1;
    // Seat 0 holds 1m(0) to discard (plus filler tiles).
    base.players[0].hand = vec![0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52];
    base.players[0].sync_cache();
    base.drawn_tile = Some(52);
    // Seat 1 is tenpai on 1m with Yakuhai Pon (White dragon 124,125,126) AND holds pair of 1m(1,2) so both Ron & Pon are legal!
    base.players[1].melds = vec![Meld::new(MeldType::Pon, vec![124, 125, 126], true, 2, Some(124))];
    base.players[1].hand = vec![1, 2, 12, 16, 20, 24, 28, 32, 40, 41];
    base.players[1].sync_cache();
    base.current_player = 0;
    base.active_players = vec![0];
    base.phase = Phase::WaitAct;
    base.events.clear();

    let mut disc = HashMap::new();
    disc.insert(0, Action::new(ActionType::Discard, Some(0), vec![], Some(0)));
    base.step(&disc);

    assert_eq!(base.phase, Phase::WaitResponse);
    assert_eq!(
        base.wall.dora_indicators.len(),
        init_dora_len,
        "deferred kan-dora must stay unflipped while WaitResponse is open"
    );
    assert!(
        !base.events.iter().any(|e| matches!(e, EngineEvent::Dora { .. })),
        "no Dora event may precede Dahai / WaitResponse"
    );

    // 1a. Ron on Rinshan discard must NOT flip the deferred kan-dora before Hora.
    let mut on_ron = base.clone();
    let mut ron_acts = HashMap::new();
    ron_acts.insert(1, Action::new(ActionType::Ron, Some(0), vec![], Some(1)));
    on_ron.step(&ron_acts);
    let hora_pos = on_ron
        .events
        .iter()
        .position(|e| matches!(e, EngineEvent::Hora { .. }))
        .expect("Ron must emit Hora");
    assert!(
        !on_ron.events[..hora_pos]
            .iter()
            .any(|e| matches!(e, EngineEvent::Dora { .. })),
        "Rinshan-discard Ron must not reveal deferred kan-dora before Hora"
    );

    // 1b. All Pass reveals Dora strictly AFTER Dahai and BEFORE Tsumo.
    let mut on_pass = base.clone();
    let mut pass_acts = HashMap::new();
    pass_acts.insert(1, Action::new(ActionType::Pass, None, vec![], Some(1)));
    on_pass.step(&pass_acts);
    assert_eq!(on_pass.wall.dora_indicators.len(), init_dora_len + 1);
    let dahai_pos = on_pass
        .events
        .iter()
        .position(|e| matches!(e, EngineEvent::Dahai { .. }))
        .unwrap();
    let dora_pos = on_pass
        .events
        .iter()
        .position(|e| matches!(e, EngineEvent::Dora { .. }))
        .expect("All Pass must reveal deferred kan-dora");
    let tsumo_pos = on_pass
        .events
        .iter()
        .position(|e| matches!(e, EngineEvent::Tsumo { .. }))
        .unwrap();
    assert!(dahai_pos < dora_pos && dora_pos < tsumo_pos);

    // 1c. Pon claim reveals Dora strictly AFTER Dahai and BEFORE Pon.
    let mut on_pon = base.clone();
    let mut pon_acts = HashMap::new();
    pon_acts.insert(1, Action::new(ActionType::Pon, Some(0), vec![1, 2], Some(1)));
    on_pon.step(&pon_acts);
    assert_eq!(on_pon.wall.dora_indicators.len(), init_dora_len + 1);
    let dahai_p = on_pon
        .events
        .iter()
        .position(|e| matches!(e, EngineEvent::Dahai { .. }))
        .unwrap();
    let dora_p = on_pon
        .events
        .iter()
        .position(|e| matches!(e, EngineEvent::Dora { .. }))
        .expect("Pon claim must reveal deferred kan-dora");
    let pon_p = on_pon
        .events
        .iter()
        .position(|e| matches!(e, EngineEvent::Pon { .. }))
        .unwrap();
    assert!(dahai_p < dora_p && dora_p < pon_p);

    // 2. Chained Kakan with pending_kan_dora_count=1 must not reveal before Chankan WaitResponse.
    let mut st_kk = GameState4P::new(0, false, Some(778), 0, GameRule::default_tenhou());
    st_kk.wall.pending_kan_dora_count = 1;
    st_kk.players[0].melds = vec![Meld::new(MeldType::Pon, vec![0, 1, 2], true, 2, Some(0))];
    st_kk.players[0].hand = vec![3, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48];
    st_kk.players[0].sync_cache();
    st_kk.drawn_tile = Some(3);
    // Seat 1 waits on 1m for Chankan (2m,3m + 3 complete sets + pair).
    st_kk.players[1].hand = vec![4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 88, 89];
    st_kk.players[1].sync_cache();
    st_kk.current_player = 0;
    st_kk.active_players = vec![0];
    st_kk.phase = Phase::WaitAct;
    st_kk.events.clear();

    let mut kk_acts = HashMap::new();
    kk_acts.insert(0, Action::new(ActionType::Kakan, Some(3), vec![0, 1, 2], Some(0)));
    st_kk.step(&kk_acts);
    assert_eq!(st_kk.phase, Phase::WaitResponse);
    assert_eq!(st_kk.wall.dora_indicators.len(), 1, "Chankan window must not see unflipped prior kan-dora");
    assert!(!st_kk.events.iter().any(|e| matches!(e, EngineEvent::Dora { .. })));

    let mut kk_pass = HashMap::new();
    kk_pass.insert(1, Action::new(ActionType::Pass, None, vec![], Some(1)));
    st_kk.step(&kk_pass);
    assert_eq!(st_kk.wall.dora_indicators.len(), 2, "passing Chankan reveals prior kan-dora");
    assert_eq!(st_kk.wall.pending_kan_dora_count, 1, "new Kakan queues its own deferred kan-dora");
}
