//! Self-contained multi-game regression suite for `arena-engine`:
//! Runs 100 full 4P games + 60 full 3P games verifying incremental `PlayerState` cache
//! invariants, legal-action validity, score conservation, and valid MJAI JSON rendering.

use std::collections::HashMap;

use arena_engine::GameStateVariant;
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
                assert!(
                    !legals.is_empty(),
                    "active player {pid} has no legal actions: {ctx}"
                );
                actions.insert(pid, pick_stress_action(&legals, &mut rng));
            }
            st.step(&actions);
        }

        // Verify valid MJAI JSON rendering
        let log = st.render_mjai_log();
        assert!(!log.is_empty());
        for (idx, line) in log.iter().enumerate() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap_or_else(|e| {
                panic!("invalid MJAI json at 4P game={game_idx}[{idx}]: {line} ({e})")
            });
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
                assert!(
                    !legals.is_empty(),
                    "active 3P player {pid} has no legal actions: {ctx}"
                );
                actions.insert(pid, pick_stress_action(&legals, &mut rng));
            }
            st.step(&actions);
        }

        let log = st.render_mjai_log();
        assert!(!log.is_empty());
        for (idx, line) in log.iter().enumerate() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap_or_else(|e| {
                panic!("invalid MJAI json at 3P game={game_idx}[{idx}]: {line} ({e})")
            });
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
            ml_legals
                .iter()
                .any(|a| a.action_type == ActionType::Riichi),
            "M-League must allow riichi with {rem} drawable tiles left"
        );
        assert!(
            !th_legals
                .iter()
                .any(|a| a.action_type == ActionType::Riichi),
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
    disc_acts.insert(
        0,
        Action::new(ActionType::Discard, Some(92), vec![], Some(0)),
    );
    ml.step(&disc_acts);
    assert!(
        ml.players[0].riichi_declared || ml.riichi_pending_acceptance == Some(0),
        "M-League late riichi discard must commit cleanly"
    );

    // 2. Tied 1st-place unclaimed riichi sticks split on All-Last exhaustive draw
    let mut tie_ml = GameState4P::new(2, false, Some(11), 0, GameRule::default_mleague());
    tie_ml.round_wind = 1; // South
    tie_ml.oya = 3; // South-4 (All-Last)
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
    assert_eq!(
        end_ev["scores"],
        serde_json::json!([35_000, 35_000, 15_000, 15_000])
    );
}

#[test]
fn kan_tiles_are_not_available_as_fifth_copy_waits() {
    use arena_lut::types::{Meld, MeldType};

    for (mode, rule) in [
        (0, GameRule::default_tenhou()),
        (3, GameRule::default_sanma_tenhou()),
    ] {
        let mut st = GameStateVariant::new(mode, false, Some(7), 0, rule);
        let tiles = st.tile_set();
        let players: &mut [PlayerState] = match &mut st {
            GameStateVariant::FourPlayer(s) => &mut s.players,
            GameStateVariant::ThreePlayer(s) => &mut s.players,
        };
        for p in players.iter_mut() {
            p.nagashi_eligible = false;
            p.hand = vec![0, 32, 36, 48, 60, 72, 84, 96, 108, 112, 116, 120, 124];
            p.sync_cache();
        }
        let p = &mut players[0];
        p.melds.push(Meld::new(
            MeldType::Ankan,
            vec![44, 45, 46, 47],
            false,
            -1,
            None,
        ));
        // 12p 123456s EE: sole structural wait 3p is already in our ankan.
        p.hand = vec![36, 40, 72, 76, 80, 84, 88, 92, 108, 109];
        p.sync_cache();
        assert_eq!(p.wait_mask(tiles), 0);
        p.add_hand_tile(124);
        assert_eq!(p.riichi_discard_mask(tiles), 0);
        assert!(
            !st.legal_actions(0)
                .iter()
                .any(|a| a.action_type == ActionType::Riichi)
        );

        let before = st.scores();
        match &mut st {
            GameStateVariant::FourPlayer(s) => {
                s.players[0].remove_hand_tile(124);
                s._trigger_ryukyoku("exhaustive_draw");
            }
            GameStateVariant::ThreePlayer(s) => {
                s.players[0].remove_hand_tile(124);
                s._trigger_ryukyoku("exhaustive_draw");
            }
        }
        assert_eq!(st.scores(), before);
    }
}

#[test]
fn ankan_uses_the_canonical_tile_and_preserves_illegal_step_errors() {
    for (mode, rule) in [
        (1, GameRule::default_mjsoul()),
        (4, GameRule::default_sanma_mjsoul()),
    ] {
        let mut st = GameStateVariant::new(mode, false, Some(1), 0, rule);
        let players: &mut [PlayerState] = match &mut st {
            GameStateVariant::FourPlayer(s) => &mut s.players,
            GameStateVariant::ThreePlayer(s) => &mut s.players,
        };
        players[0].hand = vec![0, 1, 2, 3, 40, 41, 48, 49, 50, 60, 61, 62, 64, 65];
        players[1].hand = vec![32, 36, 68, 72, 104, 108, 112, 116, 120, 124, 128, 132, 133];
        players[0].sync_cache();
        players[1].sync_cache();
        let ankan = |tile| {
            HashMap::from([(
                0,
                Action::new(ActionType::Ankan, tile, vec![0, 1, 2, 3], Some(0)),
            )])
        };
        for tile in [None, Some(0), Some(3)] {
            let mut valid = st.clone();
            valid.step(&ankan(tile));
            assert!(valid.last_error().is_none());
            assert!(
                valid
                    .legal_actions(1)
                    .iter()
                    .any(|a| a.action_type == ActionType::Ron)
            );
        }
        st.step(&ankan(Some(40)));
        assert_eq!(st.last_error(), Some("Error: Illegal Action by Player 0"));
        assert!(!st.is_done());
        let discard = st
            .legal_actions(0)
            .into_iter()
            .find(|a| a.action_type == ActionType::Discard)
            .unwrap();
        st.step(&HashMap::from([(0, discard)]));
        assert!(st.last_error().is_none());
    }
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
    assert_eq!(
        hora_word.tid(),
        88,
        "EventWord32::Hora must record exact win_tile=88, not 0"
    );
    let hora = st
        .render_mjai_log()
        .iter()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .find(|event| event["type"] == "hora")
        .unwrap();
    assert_eq!(hora["pai"], "5sr");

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
        legals
            .iter()
            .any(|a| a.action_type == ActionType::Discard && a.tile == Some(1)),
        "1m must be discardable when kuikae_forbidden=false"
    );
    assert!(
        legals
            .iter()
            .any(|a| a.action_type == ActionType::Discard && a.tile == Some(12)),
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
    base.players[1].melds = vec![Meld::new(
        MeldType::Pon,
        vec![124, 125, 126],
        true,
        2,
        Some(124),
    )];
    base.players[1].hand = vec![1, 2, 12, 16, 20, 24, 28, 32, 40, 41];
    base.players[1].sync_cache();
    base.current_player = 0;
    base.active_players = vec![0];
    base.phase = Phase::WaitAct;
    base.events.clear();

    let mut disc = HashMap::new();
    disc.insert(
        0,
        Action::new(ActionType::Discard, Some(0), vec![], Some(0)),
    );
    base.step(&disc);

    assert_eq!(base.phase, Phase::WaitResponse);
    assert_eq!(
        base.wall.dora_indicators.len(),
        init_dora_len,
        "deferred kan-dora must stay unflipped while WaitResponse is open"
    );
    assert!(
        !base
            .events
            .iter()
            .any(|e| matches!(e, EngineEvent::Dora { .. })),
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
    pon_acts.insert(
        1,
        Action::new(ActionType::Pon, Some(0), vec![1, 2], Some(1)),
    );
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
    kk_acts.insert(
        0,
        Action::new(ActionType::Kakan, Some(3), vec![0, 1, 2], Some(0)),
    );
    st_kk.step(&kk_acts);
    assert_eq!(st_kk.phase, Phase::WaitResponse);
    assert_eq!(
        st_kk.wall.dora_indicators.len(),
        1,
        "Chankan window must not see unflipped prior kan-dora"
    );
    assert!(
        !st_kk
            .events
            .iter()
            .any(|e| matches!(e, EngineEvent::Dora { .. }))
    );

    let mut kk_pass = HashMap::new();
    kk_pass.insert(1, Action::new(ActionType::Pass, None, vec![], Some(1)));
    st_kk.step(&kk_pass);
    assert_eq!(
        st_kk.wall.dora_indicators.len(),
        2,
        "passing Chankan reveals prior kan-dora"
    );
    assert_eq!(
        st_kk.wall.pending_kan_dora_count, 1,
        "new Kakan queues its own deferred kan-dora"
    );
}

#[test]
fn r3_13_sanma_deferred_kan_dora_waits_for_ron_kakan_and_kita_chankan() {
    use arena_engine::EngineEvent;
    use arena_lut::action::{Action, ActionType, Phase};
    use arena_lut::types::{Meld, MeldType};
    use std::collections::HashMap;

    // 1. 3P Rinshan discard with pending_kan_dora_count=1: Ron must NOT flip; Pass flips after Dahai.
    let mut base = GameState3P::new(0, false, Some(801), 0, GameRule::default_tenhou());
    assert_eq!(base.wall.dora_indicators.len(), 1);
    base.wall.pending_kan_dora_count = 1;
    // Sanma tiles: 1m(0..3), 9m(32..35), 1p..9p(36..71), 1s..9s(72..107), honors(108..135).
    base.players[0].hand = vec![0, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80];
    base.players[0].sync_cache();
    base.drawn_tile = Some(80);
    // Seat 1 waits on 1m(0) with White dragon Pon (124,125,126) + pair of 1m(1,2) (both Ron & Pon legal).
    base.players[1].melds = vec![Meld::new(
        MeldType::Pon,
        vec![124, 125, 126],
        true,
        2,
        Some(124),
    )];
    base.players[1].hand = vec![1, 2, 36, 40, 44, 48, 52, 56, 72, 73];
    base.players[1].sync_cache();
    base.current_player = 0;
    base.active_players = vec![0];
    base.phase = Phase::WaitAct;
    base.events.clear();

    let mut disc = HashMap::new();
    disc.insert(
        0,
        Action::new(ActionType::Discard, Some(0), vec![], Some(0)),
    );
    base.step(&disc);
    assert_eq!(base.phase, Phase::WaitResponse);
    assert_eq!(base.wall.dora_indicators.len(), 1);
    assert!(
        !base
            .events
            .iter()
            .any(|e| matches!(e, EngineEvent::Dora { .. }))
    );

    let mut on_ron = base.clone();
    let mut ron_a = HashMap::new();
    ron_a.insert(1, Action::new(ActionType::Ron, Some(0), vec![], Some(1)));
    on_ron.step(&ron_a);
    let h_pos = on_ron
        .events
        .iter()
        .position(|e| matches!(e, EngineEvent::Hora { .. }))
        .unwrap();
    assert!(
        !on_ron.events[..h_pos]
            .iter()
            .any(|e| matches!(e, EngineEvent::Dora { .. }))
    );

    let mut on_pass = base.clone();
    let mut pass_a = HashMap::new();
    pass_a.insert(1, Action::new(ActionType::Pass, None, vec![], Some(1)));
    on_pass.step(&pass_a);
    assert_eq!(on_pass.wall.dora_indicators.len(), 2);
    let d_pos = on_pass
        .events
        .iter()
        .position(|e| matches!(e, EngineEvent::Dahai { .. }))
        .unwrap();
    let k_pos = on_pass
        .events
        .iter()
        .position(|e| matches!(e, EngineEvent::Dora { .. }))
        .unwrap();
    let t_pos = on_pass
        .events
        .iter()
        .position(|e| matches!(e, EngineEvent::Tsumo { .. }))
        .unwrap();
    assert!(d_pos < k_pos && k_pos < t_pos);

    // 2. 3P Kita with pending_kan_dora_count=1 and Chankan waiter: must NOT flip before Kita Chankan passes.
    let mut st_kita = GameState3P::new(0, false, Some(802), 0, GameRule::default_tenhou());
    st_kita.wall.pending_kan_dora_count = 1;
    // North wind tid=120..123 (t34=30).
    st_kita.players[0].hand = vec![120, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84];
    st_kita.players[0].sync_cache();
    st_kita.drawn_tile = Some(120);
    // Seat 1 waits on North wind (121 pair tanki -> wait on N with Yakuhai Pon of White).
    st_kita.players[1].melds = vec![Meld::new(
        MeldType::Pon,
        vec![124, 125, 126],
        true,
        2,
        Some(124),
    )];
    st_kita.players[1].hand = vec![121, 36, 40, 44, 48, 52, 56, 72, 76, 80];
    st_kita.players[1].sync_cache();
    st_kita.current_player = 0;
    st_kita.active_players = vec![0];
    st_kita.phase = Phase::WaitAct;
    st_kita.events.clear();

    let mut ka = HashMap::new();
    ka.insert(0, Action::new(ActionType::Kita, Some(120), vec![], Some(0)));
    st_kita.step(&ka);
    assert_eq!(st_kita.phase, Phase::WaitResponse);
    assert_eq!(
        st_kita.wall.dora_indicators.len(),
        1,
        "Kita Chankan must not see unflipped kan-dora"
    );
    let mut kp = HashMap::new();
    kp.insert(1, Action::new(ActionType::Pass, None, vec![], Some(1)));
    st_kita.step(&kp);
    assert_eq!(
        st_kita.wall.dora_indicators.len(),
        2,
        "passing Kita Chankan reveals pending kan-dora"
    );
}

#[test]
fn r4_11_21_apply_mjai_event_rinshan_houtei_kakan_chankan_and_3p_liuju() {
    use arena_engine::replay_types::{LogAction, MjaiEvent};
    use arena_lut::action::{ActionType, Phase};
    use arena_lut::types::{Meld, MeldType};

    // 1. 4P: Ankan -> Tsumo sets is_rinshan_flag; Dahai at drawable_count=0 clears it so yaku-less Houtei Ron is legal!
    let mut s4 = GameState4P::new(0, false, Some(401), 0, GameRule::default_tenhou());
    // Seat 0 holds 4x 1m + dummy tiles, discards 9s(104) after rinshan draw 5p(52).
    s4.players[0].hand = vec![0, 1, 2, 3, 12, 16, 20, 24, 28, 32, 40, 44, 48, 104];
    s4.players[0].sync_cache();
    // Seat 1 is open tenpai on 9s with NO yaku (Pon of 1p + 234m + 567m + 78s + 9p pair -> waits 6s/9s, open non-tanyao).
    s4.players[1].melds = vec![Meld::new(
        MeldType::Pon,
        vec![36, 37, 38],
        true,
        2,
        Some(36),
    )];
    s4.players[1].hand = vec![4, 8, 12, 16, 20, 24, 68, 69, 96, 100]; // wait 9s(104) (and 6s)
    s4.players[1].sync_cache();
    s4.wall.drawable_count = 1;
    s4.wall.tiles = vec![52];
    s4.apply_mjai_event(MjaiEvent::Ankan {
        actor: 0,
        consumed: vec!["1m".into(), "1m".into(), "1m".into(), "1m".into()],
    });
    assert!(s4.is_after_kan && !s4.is_rinshan_flag);
    s4.apply_mjai_event(MjaiEvent::Tsumo {
        actor: 0,
        pai: "5p".into(),
    });
    assert!(
        s4.is_rinshan_flag && !s4.is_after_kan,
        "R4-11: kan->tsumo must set is_rinshan_flag"
    );
    assert_eq!(s4.wall.drawable_count, 0);
    s4.apply_mjai_event(MjaiEvent::Dahai {
        actor: 0,
        pai: "9s".into(),
        tsumogiri: false,
    });
    assert!(
        !s4.is_rinshan_flag && !s4.is_after_kan,
        "R4-11: dahai must clear is_rinshan_flag"
    );
    assert_eq!(
        s4.phase,
        Phase::WaitResponse,
        "R4-11: Houtei Ron must be offered after rinshan dahai"
    );
    assert!(
        s4.current_claims
            .get(&1)
            .is_some_and(|v| v.iter().any(|a| a.action_type == ActionType::Ron)),
        "R4-11: seat 1 yaku-less hand must receive Houtei Ron claim"
    );

    // 2. 4P: Kakan populates Chankan Ron with `chankan: true` (even for yaku-less open hand!).
    let mut s4k = GameState4P::new(0, false, Some(402), 0, GameRule::default_tenhou());
    s4k.players[0].melds = vec![Meld::new(
        MeldType::Pon,
        vec![104, 105, 106],
        true,
        3,
        Some(104),
    )];
    s4k.players[0].hand = vec![107, 12, 16, 20, 24, 28, 32, 40, 44, 48, 52];
    s4k.players[0].sync_cache();
    s4k.players[1].melds = vec![Meld::new(
        MeldType::Pon,
        vec![36, 37, 38],
        true,
        2,
        Some(36),
    )];
    s4k.players[1].hand = vec![4, 8, 12, 16, 20, 24, 68, 69, 96, 100]; // waits 9s(107), NO yaku except Chankan!
    s4k.players[1].sync_cache();
    s4k.apply_mjai_event(MjaiEvent::Kakan {
        actor: 0,
        pai: "9s".into(),
    });
    assert!(s4k.is_after_kan);
    assert_eq!(
        s4k.phase,
        Phase::WaitResponse,
        "R4-11: 4P Kakan must enter WaitResponse on Chankan"
    );
    assert!(s4k.active_players.contains(&1));
    assert!(
        s4k.current_claims
            .get(&1)
            .is_some_and(|v| v.iter().any(|a| a.action_type == ActionType::Ron))
    );

    // 3. 3P: Kita -> Tsumo sets is_rinshan_flag; Kakan triggers Chankan; LogAction::LiuJu deducts pending riichi.
    let mut s3 = GameState3P::new(0, false, Some(403), 0, GameRule::default_tenhou());
    s3.players[0].hand = vec![120, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84];
    s3.players[0].sync_cache();
    s3.apply_mjai_event(MjaiEvent::Kita { actor: 0 });
    assert!(s3.is_after_kan);
    s3.apply_mjai_event(MjaiEvent::Tsumo {
        actor: 0,
        pai: "1s".into(),
    });
    assert!(
        s3.is_rinshan_flag && !s3.is_after_kan,
        "R4-11: 3P Kita->Tsumo must set is_rinshan_flag"
    );
    // 3P Kakan Chankan for yaku-less open hand waiting on 9s:
    let mut s3k = GameState3P::new(0, false, Some(404), 0, GameRule::default_tenhou());
    s3k.players[0].melds = vec![Meld::new(
        MeldType::Pon,
        vec![104, 105, 106],
        true,
        2,
        Some(104),
    )];
    s3k.players[0].hand = vec![107, 40, 44, 48, 52, 56, 60, 72, 76, 80, 84];
    s3k.players[0].sync_cache();
    s3k.players[1].melds = vec![Meld::new(
        MeldType::Pon,
        vec![36, 37, 38],
        true,
        2,
        Some(36),
    )];
    s3k.players[1].hand = vec![40, 44, 48, 52, 56, 60, 68, 69, 96, 100]; // waits 9s(107), Chankan only
    s3k.players[1].sync_cache();
    s3k.apply_mjai_event(MjaiEvent::Kakan {
        actor: 0,
        pai: "9s".into(),
    });
    assert_eq!(
        s3k.phase,
        Phase::WaitResponse,
        "R4-11: 3P Kakan must enter WaitResponse on Chankan"
    );
    assert!(
        s3k.current_claims
            .get(&1)
            .is_some_and(|v| v.iter().any(|a| a.action_type == ActionType::Ron))
    );

    // R4-21: 3P LogAction::LiuJu must finalize riichi_pending_acceptance.
    let before_sc = s3.players[0].score;
    let before_sticks = s3.riichi_sticks;
    s3.riichi_pending_acceptance = Some(0);
    s3.apply_log_action(&LogAction::LiuJu {
        lj_type: 1,
        seat: 0,
        tiles: vec![],
    });
    assert!(s3.is_done);
    assert_eq!(s3.riichi_pending_acceptance, None);
    assert_eq!(
        s3.players[0].score,
        before_sc - 1000,
        "R4-21: 3P LiuJu must deduct pending riichi deposit"
    );
    assert_eq!(
        s3.riichi_sticks,
        before_sticks + 1,
        "R4-21: 3P LiuJu must increment riichi_sticks"
    );
}

#[test]
fn r5_11_12_13_apply_mjai_event_pending_kan_ippatsu_double_riichi_and_furiten() {
    use arena_engine::replay_types::MjaiEvent;
    use arena_lut::action::{Action, ActionType, Phase};
    use arena_lut::types::{Meld, MeldType};
    use std::collections::HashMap;

    // 1. R5-11: 4P Kakan sets `pending_kan`; `step(Ron)` awards Chankan yaku & `step(Pass)` resolves kan for actor 0.
    let mut s4k = GameState4P::new(0, false, Some(501), 0, GameRule::default_tenhou());
    s4k.players[0].melds = vec![Meld::new(
        MeldType::Pon,
        vec![104, 105, 106],
        true,
        3,
        Some(104),
    )];
    s4k.players[0].hand = vec![107, 12, 16, 20, 24, 28, 32, 40, 44, 48, 52];
    s4k.players[0].sync_cache();
    s4k.players[1].melds = vec![Meld::new(
        MeldType::Pon,
        vec![36, 37, 38],
        true,
        2,
        Some(36),
    )];
    s4k.players[1].hand = vec![4, 8, 12, 16, 20, 24, 68, 69, 96, 100]; // waits 9s(107), Chankan-only yaku!
    s4k.players[1].sync_cache();
    s4k.apply_mjai_event(MjaiEvent::Kakan {
        actor: 0,
        pai: "9s".into(),
    });
    assert_eq!(s4k.phase, Phase::WaitResponse);
    assert!(
        s4k.pending_kan.is_some(),
        "R5-11: 4P Kakan must populate pending_kan"
    );

    let mut on_ron = s4k.clone();
    let mut r_act = HashMap::new();
    let ron_offer = on_ron.current_claims[&1][0].clone();
    r_act.insert(1, ron_offer);
    on_ron.events.clear();
    on_ron.step(&r_act);
    assert!(
        on_ron.is_done,
        "R5-11: step(Ron) after apply_mjai_event(Kakan) must win via Chankan"
    );
    assert!(
        on_ron.events.iter().any(|e| matches!(e, arena_engine::EngineEvent::Hora { actor: 1, deltas, .. } if deltas[1] > 0)),
        "R5-11: Chankan Hora with positive payout must be emitted (events={:?}, score1={})",
        on_ron.events,
        on_ron.players[1].score
    );
    assert!(
        on_ron.players[1].score > 25_000,
        "R5-11: seat 1 must collect Chankan payout"
    );

    let mut on_pass = s4k.clone();
    let mut p_act = HashMap::new();
    p_act.insert(1, Action::new(ActionType::Pass, None, vec![], Some(1)));
    on_pass.step(&p_act);
    assert_eq!(
        on_pass.current_player, 0,
        "R5-11: step(Pass) after Kakan must draw rinshan for kan actor 0, not advance to seat 1"
    );
    assert!(on_pass.is_rinshan_flag);

    // 2. R5-11: 4P Ankan Kokushi Chankan enters WaitResponse with pending_kan, and pure MJAI Tsumo finalizes meld.
    let mut s4a = GameState4P::new(0, false, Some(502), 0, GameRule::default_tenhou());
    s4a.rule.allows_ron_on_ankan_for_kokushi_musou = true;
    s4a.players[0].hand = vec![0, 1, 2, 3, 12, 16, 20, 24, 28, 32, 40, 44, 48, 52]; // 4x 1m
    s4a.players[0].sync_cache();
    // Seat 1 holds 12 distinct terminals/honors + extra 9m -> waiting on 1m(0) for Kokushi Musou!
    s4a.players[1].hand = vec![32, 33, 36, 68, 72, 104, 108, 112, 116, 120, 124, 128, 132];
    s4a.players[1].sync_cache();
    s4a.apply_mjai_event(MjaiEvent::Ankan {
        actor: 0,
        consumed: vec!["1m".into(), "1m".into(), "1m".into(), "1m".into()],
    });
    assert_eq!(
        s4a.phase,
        Phase::WaitResponse,
        "R5-11: Ankan Kokushi Chankan must open WaitResponse"
    );
    assert!(s4a.pending_kan.is_some());
    assert!(
        s4a.players[0].melds.is_empty(),
        "Ankan meld stays deferred while WaitResponse is open"
    );
    // Pure MJAI continuation (`Tsumo` without `step(Pass)`) finalizes meld and marks seat 1 furiten!
    s4a.apply_mjai_event(MjaiEvent::Tsumo {
        actor: 0,
        pai: "5p".into(),
    });
    assert_eq!(s4a.players[0].melds.len(), 1);
    assert_eq!(s4a.players[0].melds[0].meld_type, MeldType::Ankan);
    assert!(s4a.pending_kan.is_none());
    assert!(
        s4a.players[1].missed_agari_doujun,
        "R5-13: skipped Kokushi Chankan marks doujun furiten"
    );

    // 3. R5-11: 3P Kita enters WaitResponse with BOTH `last_discard` and `pending_kan`.
    let mut s3k = GameState3P::new(0, false, Some(503), 0, GameRule::default_tenhou());
    s3k.players[0].hand = vec![120, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84];
    s3k.players[0].sync_cache();
    s3k.players[1].melds = vec![Meld::new(
        MeldType::Pon,
        vec![124, 125, 126],
        true,
        2,
        Some(124),
    )];
    s3k.players[1].hand = vec![121, 36, 40, 44, 48, 52, 56, 72, 76, 80]; // waits North(120)
    s3k.players[1].sync_cache();
    s3k.apply_mjai_event(MjaiEvent::Kita { actor: 0 });
    assert_eq!(s3k.phase, Phase::WaitResponse);
    assert_eq!(
        s3k.last_discard,
        Some((0, 120)),
        "R5-11: 3P Kita must set last_discard"
    );
    assert!(
        s3k.pending_kan.is_some(),
        "R5-11: 3P Kita must set pending_kan"
    );

    // 4. R5-12: Double riichi, ippatsu lifecycle, and duplicate ReachAccepted idempotency.
    let mut s4r = GameState4P::new(0, false, Some(504), 0, GameRule::default_tenhou());
    s4r.is_first_turn = true;
    s4r.players[0].hand = vec![0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 44, 68, 69, 108];
    s4r.players[0].sync_cache();
    let sc0 = s4r.players[0].score;
    s4r.apply_mjai_event(MjaiEvent::Reach { actor: 0 });
    s4r.apply_mjai_event(MjaiEvent::Dahai {
        actor: 0,
        pai: "E".into(),
        tsumogiri: true,
    });
    assert!(
        s4r.players[0].double_riichi_declared,
        "R5-12: first-turn riichi sets double_riichi_declared"
    );
    assert_eq!(s4r.riichi_pending_acceptance, Some(0));
    s4r.apply_mjai_event(MjaiEvent::ReachAccepted { actor: 0 });
    assert!(
        s4r.players[0].ippatsu_cycle,
        "R5-12: ReachAccepted must enable ippatsu_cycle"
    );
    assert_eq!(s4r.players[0].score, sc0 - 1000);
    assert_eq!(s4r.riichi_sticks, 1);
    // Duplicate ReachAccepted must be ignored!
    s4r.apply_mjai_event(MjaiEvent::ReachAccepted { actor: 0 });
    assert_eq!(
        s4r.players[0].score,
        sc0 - 1000,
        "R5-12: duplicate ReachAccepted must not double-deduct"
    );
    assert_eq!(s4r.riichi_sticks, 1);
    // Open call breaks ippatsu for all seats.
    s4r.players[2].hand = vec![109, 110, 36, 40, 44, 48, 52, 56, 60, 72, 76, 80, 84];
    s4r.players[2].sync_cache();
    s4r.apply_mjai_event(MjaiEvent::Pon {
        actor: 2,
        target: 0,
        pai: "E".into(),
        consumed: vec!["E".into(), "E".into()],
    });
    assert!(
        !s4r.players[0].ippatsu_cycle,
        "R5-12: Pon must clear ippatsu_cycle"
    );

    // 5. R5-13: Passing Ron sets doujun/riichi furiten; own discard clears doujun furiten only.
    let mut s4f = GameState4P::new(0, false, Some(505), 0, GameRule::default_tenhou());
    s4f.players[0].hand = vec![0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 44, 48, 52, 104];
    s4f.players[0].sync_cache();
    s4f.players[1].melds = vec![Meld::new(
        MeldType::Pon,
        vec![124, 125, 126],
        true,
        2,
        Some(124),
    )];
    s4f.players[1].hand = vec![4, 8, 12, 16, 20, 24, 68, 69, 96, 100]; // waits 9s(104) with Haku yaku
    s4f.players[1].sync_cache();
    s4f.apply_mjai_event(MjaiEvent::Dahai {
        actor: 0,
        pai: "9s".into(),
        tsumogiri: false,
    });
    assert!(
        s4f.current_claims
            .get(&1)
            .is_some_and(|v| v.iter().any(|a| a.action_type == ActionType::Ron))
    );
    // Seat 1 draws instead of calling Ron -> doujun furiten!
    s4f.apply_mjai_event(MjaiEvent::Tsumo {
        actor: 1,
        pai: "1p".into(),
    });
    assert!(s4f.players[1].missed_agari_doujun);
    // Seat 1 discards -> doujun furiten clears.
    s4f.apply_mjai_event(MjaiEvent::Dahai {
        actor: 1,
        pai: "1p".into(),
        tsumogiri: true,
    });
    assert!(!s4f.players[1].missed_agari_doujun);
}
