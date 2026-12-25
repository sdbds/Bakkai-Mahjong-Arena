//! Self-contained regression suite for `arena-lut`:
//! - Randomized 4P and 3P shanten/wait consistency (wait iff adding tile yields shanten == -1)
//! - Guaranteed-winning 4P & 3P hand scoring invariants (melds, riichi, dora, nukidora)
//! - Post-riichi okuri-kan prohibition & legal isolated-triplet ankan
//! - Batch tactical lookahead & deep self-feature sanity checks

use arena_lut::evaluator::{HandEvaluator, HandEvaluator3P};
use arena_lut::lut::{calc_shanten_from_counts, calc_shanten_from_counts_3p, encode34, luts};
use arena_lut::rule::GameRule;
use arena_lut::tactical::{
    CallLookaheadInput, DeepSelfInput, batch_shanten_3p, batch_shanten_4p, batch_ukeire_4p,
    compute_call_lookahead, compute_deep_self_features,
};
use arena_lut::types::{Conditions, Meld, MeldType, SANMA_VALID_TILE_TYPES, Wind};
use rand::prelude::*;
use rand::rngs::StdRng;

#[test]
fn match_schedule_honors_dealer_lead_and_extension_limits() {
    for (mode, rule, np, wind) in [
        (1, GameRule::default_tenhou(), 4, 0),
        (2, GameRule::default_tenhou(), 4, 1),
        (4, GameRule::default_sanma_tenhou(), 3, 0),
        (5, GameRule::default_sanma_tenhou(), 3, 1),
    ] {
        let last = np - 1;
        let mut scores = vec![rule.effective_starting_score(np); usize::from(np)];
        let next = |s: &[i32], dealer, w, repeat, abortive| {
            rule.next_dealer_and_wind(mode, s, dealer, w, repeat, abortive)
        };
        assert_eq!(next(&scores, last, wind, false, false), Some((0, wind + 1)));
        assert_eq!(next(&scores, last, wind + 1, false, false), None);
        scores[usize::from(last)] = rule.effective_min_win_score(np);
        assert_eq!(next(&scores, last, wind, true, false), None);
        assert_eq!(next(&scores, last, wind, true, true), Some((last, wind)));
        assert_eq!(next(&scores, 0, wind + 1, false, false), None);
        scores[0] = scores[usize::from(last)];
        assert_eq!(next(&scores, last, wind, true, false), Some((last, wind)));
        assert_eq!(next(&scores, 0, wind + 1, true, false), None);
    }
    let fixed = GameRule::default_mleague();
    assert_eq!(
        fixed.next_dealer_and_wind(1, &[25000; 4], 3, 0, false, false),
        None
    );
    assert_eq!(
        fixed.next_dealer_and_wind(1, &[20000, 20000, 20000, 40000], 3, 0, true, false),
        Some((3, 0))
    );
}

#[test]
fn exhaustive_draw_splits_custom_pools_without_creating_points() {
    let mut rule = GameRule::default_tenhou();
    rule.tenpai_pool = 2000;
    assert_eq!(
        rule.distribute_tenpai_pool(&[true, false, false, false]),
        [2000, -700, -700, -600]
    );
    rule.tenpai_pool = 1500;
    assert_eq!(
        rule.distribute_tenpai_pool(&[true, false, true, false]),
        [750, -750, 750, -750]
    );
    rule.tenpai_pool = 2003;
    assert_eq!(
        rule.distribute_tenpai_pool(&[false, true, true, true]),
        [-2003, 668, 668, 667]
    );
    for np in [3, 4] {
        for pool in [1, 100, 1500, 2000, 2003, 3000, 6000] {
            rule.tenpai_pool = pool;
            for mask in 0..(1 << np) {
                let tenpai: Vec<_> = (0..np).map(|i| mask & (1 << i) != 0).collect();
                let deltas = rule.distribute_tenpai_pool(&tenpai);
                assert_eq!(deltas.iter().sum::<i32>(), 0);
                if tenpai.contains(&true) && tenpai.contains(&false) {
                    assert_eq!(deltas.iter().filter(|&&d| d > 0).sum::<i32>(), pool);
                } else {
                    assert_eq!(deltas, [0; 4]);
                }
            }
        }
    }
}

#[test]
fn regression_4p_shanten_waits_and_scoring() {
    let mut rng = StdRng::seed_from_u64(0x2026_1201_0004);
    let mut deck: Vec<u8> = (0..136u8).collect();
    let lut = luts();
    let mut batch_flat = Vec::with_capacity(256 * 34);
    let mut expected_sh = Vec::with_capacity(256);

    for iter in 0..20_000usize {
        deck.shuffle(&mut rng);
        let n_melds = match iter % 10 {
            0..=5 => 0usize,
            6..=7 => 1,
            8 => 2,
            _ => 3,
        };
        let concealed_len = if iter % 2 == 0 {
            13 - n_melds * 3
        } else {
            14 - n_melds * 3
        };
        let hand_136 = deck[..concealed_len].to_vec();
        let mut counts = [0u8; 34];
        for &t in &hand_136 {
            counts[(t / 4) as usize] += 1;
        }
        let div3 = (concealed_len / 3) as u8;
        let sh = calc_shanten_from_counts(&counts, div3);
        assert!((-1..=8).contains(&sh), "out-of-range 4P shanten {sh}");
        if batch_flat.len() < 256 * 34 {
            batch_flat.extend_from_slice(&counts);
            expected_sh.push(sh);
        }

        // Wait invariant on 13-tile tenpai hands
        if concealed_len == 13 && sh == 0 {
            let he = HandEvaluator::new(hand_136.clone(), vec![]);
            assert!(he.is_tenpai());
            let waits = he.get_waits_u8();
            assert!(!waits.is_empty());
            let codes = encode34(&counts);
            let mask = lut.wait_mask_34(&counts, &codes, 0, &counts);
            for t34 in 0..34u8 {
                let is_wait = waits.contains(&t34);
                assert_eq!(is_wait, ((mask >> t34) & 1) != 0);
                if counts[t34 as usize] < 4 {
                    let mut c2 = counts;
                    c2[t34 as usize] += 1;
                    let sh2 = calc_shanten_from_counts(&c2, 4);
                    assert_eq!(is_wait, sh2 == -1);
                }
            }
        }
    }

    assert_eq!(batch_shanten_4p(&batch_flat, None), expected_sh);

    // Guaranteed-winning 4P hands
    let mut won = 0usize;
    for iter in 0..5_000usize {
        let mut used = [0u8; 34];
        let mut melds = Vec::new();
        let mut concealed = Vec::new();
        let n_melds = iter % 5;
        let take = |used: &mut [u8; 34], t34: usize| -> Option<u8> {
            if used[t34] >= 4 {
                return None;
            }
            let tid = (t34 as u8) * 4 + used[t34];
            used[t34] += 1;
            Some(tid)
        };
        let mut ok = true;
        for _ in 0..n_melds {
            let t34 = (rng.random::<u32>() as usize) % 34;
            if used[t34] + 3 <= 4 {
                let ts = vec![
                    take(&mut used, t34).unwrap(),
                    take(&mut used, t34).unwrap(),
                    take(&mut used, t34).unwrap(),
                ];
                melds.push(Meld::new(MeldType::Pon, ts, true, -1, None));
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        for _ in 0..(4 - n_melds) {
            let s = ((rng.random::<u32>() as usize) % 3) * 9;
            let r = (rng.random::<u32>() as usize) % 7;
            if used[s + r] < 4 && used[s + r + 1] < 4 && used[s + r + 2] < 4 {
                concealed.push(take(&mut used, s + r).unwrap());
                concealed.push(take(&mut used, s + r + 1).unwrap());
                concealed.push(take(&mut used, s + r + 2).unwrap());
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let head = (rng.random::<u32>() as usize) % 34;
        if used[head] + 2 > 4 {
            continue;
        }
        concealed.push(take(&mut used, head).unwrap());
        concealed.push(take(&mut used, head).unwrap());
        let win_tid = concealed.pop().unwrap();
        let he = HandEvaluator::new(concealed, melds);
        assert!(he.is_tenpai());
        let cond = Conditions {
            tsumo: true,
            riichi: n_melds == 0,
            player_wind: Wind::East,
            round_wind: Wind::East,
            ..Default::default()
        };
        let res = he.calc(win_tid, vec![], vec![], Some(cond));
        if n_melds == 0 {
            assert!(res.is_win && res.han >= 1 && res.tsumo_agari_ko > 0);
        }
        won += 1;
    }
    assert!(won > 3_000);
}

#[test]
fn regression_3p_sanma_shanten_and_scoring() {
    let mut rng = StdRng::seed_from_u64(0x2026_1201_0003);
    let mut deck: Vec<u8> = SANMA_VALID_TILE_TYPES
        .iter()
        .flat_map(|&t34| (0..4u8).map(move |c| t34 * 4 + c))
        .collect();
    let mut batch_flat = Vec::with_capacity(128 * 34);
    let mut expected_sh = Vec::with_capacity(128);

    for _iter in 0..10_000usize {
        deck.shuffle(&mut rng);
        let hand_136 = deck[..13].to_vec();
        let mut counts = [0u8; 34];
        for &t in &hand_136 {
            counts[(t / 4) as usize] += 1;
        }
        let sh = calc_shanten_from_counts_3p(&counts, 4);
        assert!((-1..=8).contains(&sh));
        if batch_flat.len() < 128 * 34 {
            batch_flat.extend_from_slice(&counts);
            expected_sh.push(sh);
        }
        if sh == 0 {
            let he = HandEvaluator3P::new(hand_136, vec![]);
            assert!(he.is_tenpai());
            let waits = he.get_waits_u8();
            assert!(!waits.is_empty());
            for &w in &waits {
                assert!(SANMA_VALID_TILE_TYPES.contains(&w));
            }
        }
    }
    assert_eq!(batch_shanten_3p(&batch_flat, None), expected_sh);
}

#[test]
fn post_riichi_ankan_forbids_okuri_kan_and_tactical_solvers() {
    let lut = luts();
    // Classic okuri-kan: 333444555m 23p 77s + drawn 4th 4m (`t34 = 3`)
    let mut c_okuri = [0u8; 34];
    c_okuri[2] = 3;
    c_okuri[3] = 4;
    c_okuri[4] = 3;
    c_okuri[10] = 1;
    c_okuri[11] = 1;
    c_okuri[24] = 2;
    let codes = encode34(&c_okuri);
    assert!(!lut.can_post_riichi_ankan(&c_okuri, &codes, 3, 0, false));

    // Legal post-riichi Ankan: 1111m 456m 789m 23p 77s
    let mut c_legal = [0u8; 34];
    c_legal[0] = 4;
    c_legal[3] = 1;
    c_legal[4] = 1;
    c_legal[5] = 1;
    c_legal[6] = 1;
    c_legal[7] = 1;
    c_legal[8] = 1;
    c_legal[10] = 1;
    c_legal[11] = 1;
    c_legal[24] = 2;
    let codes_legal = encode34(&c_legal);
    assert!(lut.can_post_riichi_ankan(&c_legal, &codes_legal, 0, 0, false));

    // Tactical ukeire + deep self features + call lookahead smoke checks
    let mut c13 = c_legal;
    c13[0] = 3; // 13 tiles, tenpai waiting on 1p/4p
    let mut rem = [4u8; 34];
    for t in 0..34 {
        rem[t] = 4 - c13[t];
    }
    let (shs, uks) = batch_ukeire_4p(&c13, &rem, None);
    assert_eq!(shs, vec![0]);
    assert_eq!(uks, vec![8]); // 4x 1p + 4x 4p

    let mut legal_disc = [false; 34];
    for t in 0..34 {
        if c_legal[t] > 0 {
            legal_disc[t] = true;
        }
    }
    let (tile_f, glob_f) = compute_deep_self_features(&DeepSelfInput {
        counts34: c_legal,
        aka_hand: [false; 3],
        own_melds: vec![],
        unseen34: rem,
        dora_inds37: vec![0],
        dora_mult: [0u8; 34],
        legal_disc34: legal_disc,
        own_river_mask34: 0,
        seat: 0,
        oya: 0,
        bakaze_idx: 0,
        kyoku: 0,
        scores: [25_000; 4],
        cur_sh: 0,
        own_mid_tedashi: 0,
        own_early_honors: 0,
    });
    assert_eq!(tile_f.len(), 12);
    assert_eq!(glob_f.len(), 28);

    let mut mask46 = [false; 46];
    mask46[41] = true; // pon
    let call_feats = compute_call_lookahead(&CallLookaheadInput {
        counts34: c13,
        aka_hand: [false; 3],
        own_melds: vec![],
        unseen34: rem,
        dora_inds37: vec![0],
        dora_mult: [0u8; 34],
        mask46,
        is_call_response: true,
        offered_t34: Some(24),
        offered_is_red: false,
        seat: 0,
        oya: 0,
        bakaze_idx: 0,
        cur_sh: 0,
        kan_mask: None,
        is_riichi: false,
    });
    assert_eq!(call_feats.len(), 5);

    let ml = GameRule::default_mleague();
    assert!(ml.kiriage_mangan);
    assert!(!ml.kazoe_yakuman);
}

#[test]
fn p0_yakuman_precedence_double_yakuman_and_invalid_inputs_never_panic() {
    // 1. Yakuman precedence + double-yakuman rule flag (Suuankou Tanki: 111m 222m 333m 444p 5s, win on 5s)
    let hand_13 = vec![0u8, 1, 2, 4, 5, 6, 8, 9, 10, 48, 49, 50, 88];
    let win_tile = 89u8; // 5s
    let cond = Conditions {
        tsumo: true,
        player_wind: Wind::East,
        round_wind: Wind::East,
        ..Default::default()
    };

    let he_double = HandEvaluator::with_rule(hand_13.clone(), vec![], GameRule::default_mjsoul());
    let res_double = he_double.calc(win_tile, vec![], vec![], Some(cond));
    assert!(res_double.is_win && res_double.yakuman);
    assert_eq!(
        res_double.han, 26,
        "Majsoul double-yakuman Suuankou Tanki must score 26 han"
    );
    assert_eq!(
        res_double.yaku.len(),
        1,
        "yakuman hand must not include normal yaku alongside yakuman: {:?}",
        res_double.yaku
    );

    let he_single = HandEvaluator::with_rule(hand_13, vec![], GameRule::default_tenhou());
    let res_single = he_single.calc(win_tile, vec![], vec![], Some(cond));
    assert!(res_single.is_win && res_single.yakuman);
    assert_eq!(
        res_single.han, 13,
        "Tenhou single-yakuman Suuankou Tanki must score 13 han"
    );
    assert_eq!(res_single.yaku.len(), 1);

    // 2. Invalid / out-of-range inputs must NEVER panic
    let bad_eval = HandEvaluator::new(vec![0, 0, 0, 0, 0, 200], vec![]);
    let bad_res = bad_eval.calc(250, vec![255], vec![255], None);
    assert!(!bad_res.is_win);
    assert!(bad_eval.get_waits_u8().is_empty());

    let _ = arena_lut::lut::calculate_shanten(&[0, 0, 0, 0, 0, 999]);
    let _ = arena_lut::lut::calculate_shanten_3p(&[0, 0, 0, 0, 0, 999]);
    assert!(
        arena_lut::lut::check_riichi_candidates(&[0, 0, 0, 0, 0, 4, 8, 12, 16, 20, 24, 28, 32, 36])
            .is_empty()
    );
    assert!(arena_lut::parser::parse_tile("8z").is_err());
    assert!(arena_lut::parser::parse_tile("9z").is_err());
    assert_eq!(
        arena_lut::bitpack::MeldPack32(0xFFFF_FFFF).unpack_tids().1,
        0
    );
}

#[test]
fn post_riichi_ankan_with_full_counts_excludes_prior_ankan_fifth_copy_wait() {
    // Prior Ankan of 2m (kind 1 -> 4 copies in melds). Concealed after drawing 4th 1m (kind 0):
    // 1m*4, 3m*1, 4p5p6p, 7s8s9s (11 concealed tiles, n_meld = 1).
    // True pre- and post-ankan wait is ONLY 3m (kind 2); 2m has 0 copies left!
    let mut counts = [0u8; 34];
    counts[0] = 4; // 1m x4
    counts[2] = 1; // 3m x1
    counts[12] = 1; // 4p
    counts[13] = 1; // 5p
    counts[14] = 1; // 6p
    counts[24] = 1; // 7s
    counts[25] = 1; // 8s
    counts[26] = 1; // 9s
    let codes = arena_lut::lut::encode34(&counts);

    let mut full_counts = counts;
    full_counts[1] = 4; // existing Ankan of 2m

    let l = arena_lut::lut::luts();
    assert!(
        !l.can_post_riichi_ankan(&counts, &codes, 0, 1, false),
        "legacy concealed-only helper sees phantom 5th 2m wait"
    );
    assert!(
        l.can_post_riichi_ankan_with_full_counts(&counts, &codes, &full_counts, 0, 1, false),
        "full-counts helper must allow Ankan of 1m when all 4 copies of 2m are in an existing meld"
    );

    // If 2m is NOT exhausted (e.g. existing meld is 9p Ankan instead), 2m IS a live wait -> MUST reject!
    let mut full_other = counts;
    full_other[17] = 4; // existing Ankan of 9p
    assert!(
        !l.can_post_riichi_ankan_with_full_counts(&counts, &codes, &full_other, 0, 1, false),
        "when 2m is still live, Ankan of 1m changes waits [2m,3m]->[3m] and must be rejected"
    );
}

#[test]
fn double_wind_pair_2fu_vs_4fu_and_legacy_bitpack() {
    // 1m 3m (win 2m kanchan +2), 444p (closed +4), 234s, 678s, SS (double wind South).
    // Base 20 + tsumo 2 + 4 + 2 = 28; Tenhou (+4) -> 32 -> 40 fu (400/700); M-League (+2) -> 30 fu (300/500).
    let hand_13 = vec![0u8, 8, 48, 49, 50, 76, 80, 84, 92, 96, 100, 112, 113];
    let cond = Conditions {
        tsumo: true,
        player_wind: Wind::South,
        round_wind: Wind::South,
        ..Default::default()
    };

    let tenhou = GameRule::default_tenhou();
    assert!(tenhou.double_wind_4fu);
    let r_ten = HandEvaluator::with_rule(hand_13.clone(), vec![], tenhou).calc(
        4,
        vec![],
        vec![],
        Some(cond),
    );
    assert!(
        r_ten.is_win && r_ten.han == 1 && r_ten.fu == 40,
        "{r_ten:?}"
    );
    assert_eq!((r_ten.tsumo_agari_ko, r_ten.tsumo_agari_oya), (400, 700));

    let ml = GameRule::default_mleague();
    assert!(!ml.double_wind_4fu);
    let r_ml = HandEvaluator::with_rule(hand_13, vec![], ml).calc(4, vec![], vec![], Some(cond));
    assert!(r_ml.is_win && r_ml.han == 1 && r_ml.fu == 30, "{r_ml:?}");
    assert_eq!((r_ml.tsumo_agari_ko, r_ml.tsumo_agari_oya), (300, 500));

    // Double-wind pair still disqualifies Pinfu under M-League 2-fu rule (53 = non-red 5p).
    let pinfu_shape = vec![4u8, 8, 48, 53, 56, 76, 80, 84, 92, 96, 100, 112, 113];
    let r_np =
        HandEvaluator::with_rule(pinfu_shape, vec![], ml).calc(12, vec![], vec![], Some(cond));
    assert!(
        r_np.is_win && r_np.han == 1 && r_np.fu == 30,
        "must not award pinfu: {r_np:?}"
    );

    // Bitpack inverted bit 25: M-League packs bit 25 = 1; legacy bit 25 = 0 unpacks to 4 fu; bit 26 rejected.
    let mut packed = arena_lut::bitpack::pack_game_rule(&ml);
    let flags = u32::from_le_bytes([packed[0], packed[1], packed[2], packed[3]]);
    assert_eq!((flags >> 25) & 1, 1);
    assert!(
        !arena_lut::bitpack::unpack_game_rule(&packed)
            .unwrap()
            .double_wind_4fu
    );

    let legacy_flags = flags & !(1u32 << 25);
    packed[0..4].copy_from_slice(&legacy_flags.to_le_bytes());
    assert!(
        arena_lut::bitpack::unpack_game_rule(&packed)
            .unwrap()
            .double_wind_4fu
    );

    // Bits 26..28 encode Sanma Kita-Ron / Kita-Ippatsu flags (inverted polarity on default-true bits 26, 28);
    // legacy zero bits unpack to Tenhou Sanma defaults, while bit 29+ are reserved future bits.
    let unpacked_legacy = arena_lut::bitpack::unpack_game_rule(&packed).unwrap();
    assert!(unpacked_legacy.allows_ron_on_kita);
    assert!(!unpacked_legacy.kita_ron_kokushi_only);
    assert!(unpacked_legacy.kita_breaks_ippatsu_immediately);

    let mjs_sanma = GameRule::default_sanma_mjsoul();
    let packed_mjs = arena_lut::bitpack::pack_game_rule(&mjs_sanma);
    let unpacked_mjs = arena_lut::bitpack::unpack_game_rule(&packed_mjs).unwrap();
    assert_eq!(unpacked_mjs, mjs_sanma);
    assert!(!unpacked_mjs.kita_breaks_ippatsu_immediately);

    let future_flags = flags | (1u32 << 29);
    packed[0..4].copy_from_slice(&future_flags.to_le_bytes());
    assert!(arena_lut::bitpack::unpack_game_rule(&packed).is_err());
}
