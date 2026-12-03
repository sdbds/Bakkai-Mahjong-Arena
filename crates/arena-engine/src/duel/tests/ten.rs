//! Tests for Riichi City Ten 2025-03 East-West battle (`T-1`, `T-2`, `T-3`, `T-4`,
//! G-T dual hypotheses, hidden-wait masking, 8-minute clock, and replay determinism).

use arena_lut::{Tile136, TileKind, Wind};

use crate::duel::tests::contract::assert_hidden_swap_invariance;
use crate::duel::{
    DuelAction, DuelError, DuelMatch, DuelPreset, DuelRuleset, DuelSeat, MatchEndReason,
    ModePublicView, PublicEvent, RequestPrompt, TenDuelRules, Wall136, WallFeed,
};

fn t(kind: u8, copy: u8) -> Tile136 {
    Tile136::new(kind * 4 + copy).expect("valid tile")
}

fn tk(kind: u8) -> TileKind {
    TileKind::new(kind).expect("valid tile kind")
}

fn build_wall(placed: &[(usize, Tile136)]) -> [Tile136; 136] {
    let mut slots: [Option<Tile136>; 136] = [None; 136];
    let mut used = [false; 136];
    for &(idx, tile) in placed {
        assert!(idx < 136 && slots[idx].is_none() && !used[tile.as_usize()]);
        slots[idx] = Some(tile);
        used[tile.as_usize()] = true;
    }
    let mut rem = (0u8..136)
        .filter(|&raw| !used[raw as usize])
        .map(|raw| Tile136::new(raw).unwrap());
    let mut out = [t(0, 0); 136];
    for (i, slot) in slots.into_iter().enumerate() {
        out[i] = slot.unwrap_or_else(|| rem.next().unwrap());
    }
    Wall136::try_from_array(out).unwrap().0
}

fn discrete(m: &DuelMatch, seat: DuelSeat) -> Vec<DuelAction> {
    match m.request(seat).expect("active seat").prompt {
        RequestPrompt::Discrete { actions } => actions,
        other => panic!("expected Discrete, got {other:?}"),
    }
}

/// Spec walkthrough hand: `123m 456m 789m 23p 77s` waiting `1p(9) / 4p(12)`.
fn spec_1p4p_hand() -> [Tile136; 13] {
    [
        t(0, 0), t(1, 0), t(2, 0),
        t(3, 0), t(4, 1), t(5, 0),
        t(6, 0), t(7, 0), t(8, 0),
        t(10, 0), t(11, 0),
        t(24, 0), t(24, 1),
    ]
}

fn filler_hand() -> [Tile136; 13] {
    [
        t(1, 2), t(3, 2), t(5, 2), t(7, 2),
        t(11, 2), t(13, 2), t(15, 2), t(17, 2),
        t(19, 2), t(21, 2), t(23, 2), t(25, 2), t(28, 2),
    ]
}

#[test]
fn t1_declare_constraints_self_furiten_low_score_no_direct_win_18_turns_and_non_dealer_attacker() {
    // Public factory MUST reject unfrozen Ten preset!
    let w0 = Wall136::ordered().0;
    assert_eq!(
        DuelMatch::open(DuelPreset::RiichiCityTenEastWest202503V1, WallFeed::Fixed(vec![w0]))
            .err(),
        Some(DuelError::RulesNotFrozen(
            DuelPreset::RiichiCityTenEastWest202503V1.id()
        ))
    );

    // 1. Seat0 starts with `123m 456m 789m 23p 77s` and draws `1p(0)` (already winning tile!).
    // Must NOT be allowed to Tsumo directly without declaring, AND declaring while discarding `1p(0)`
    // causes self-furiten (1p is in new wait {1p, 4p}!) so Declare { discard: 1p(0) } MUST be rejected!
    // Meanwhile Seat0 CAN simply discard `1p(0)` (without declaring), OR on a hand with `29(W)`,
    // non-dealer Seat1 can declare and become attacker while Seat0 becomes defender!
    let mut placed = Vec::new();
    for (i, &tile) in spec_1p4p_hand().iter().enumerate() {
        placed.push((i, tile));
    }
    for (i, &tile) in filler_hand().iter().enumerate() {
        placed.push((13 + i, tile));
    }
    placed.push((26, t(9, 0))); // Seat0 draws 1p(0) -> winning shape, but NOT declared!
    let w_self = build_wall(&placed);
    let m = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w_self, w0]),
    )
    .unwrap();
    let acts = discrete(&m, DuelSeat::Seat0);
    assert!(!acts.contains(&DuelAction::Tsumo), "cannot Tsumo directly in Phase A before declaring");
    assert!(
        !acts.contains(&DuelAction::Declare { discard: t(9, 0), riichi: false })
            && !acts.contains(&DuelAction::Declare { discard: t(9, 0), riichi: true }),
        "discarding a wait tile itself in Declare must be rejected as self-furiten"
    );

    // 2. Non-dealer Seat1 holds a yaku-less-on-Ron closed hand (`123m 456m 123p 79s 99p`, wait 8s):
    // Menzen Tsumo counts as a valid yaku -> CAN declare! Even though Seat1 is non-dealer, Seat1 becomes
    // attacker and FIRST action in Phase B belongs to Seat0 (defender), with NO call/ron window on discard!
    let mut placed_nd = Vec::new();
    for (i, &tile) in filler_hand().iter().enumerate() {
        placed_nd.push((i, tile));
    }
    let menzen_tsumo_hand = [
        t(0, 0), t(1, 0), t(2, 0),
        t(3, 0), t(4, 1), t(5, 0),
        t(9, 0), t(10, 0), t(11, 0),
        t(24, 0), t(26, 0), t(17, 0), t(17, 1),
    ];
    for (i, &tile) in menzen_tsumo_hand.iter().enumerate() {
        placed_nd.push((13 + i, tile));
    }
    placed_nd.push((26, t(29, 0))); // Seat0 draw -> discard
    placed_nd.push((27, t(30, 0))); // Seat1 draw -> Declare { discard: 30(0), riichi: false }
    let w_nd = build_wall(&placed_nd);
    let mut m_nd = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w_nd, w0]),
    )
    .unwrap();
    let r0 = m_nd.request(DuelSeat::Seat0).unwrap();
    m_nd.submit(DuelSeat::Seat0, r0.id, DuelAction::Discard { tile: t(29, 0), riichi: false }).unwrap();
    let r1 = m_nd.request(DuelSeat::Seat1).unwrap();
    let acts1 = discrete(&m_nd, DuelSeat::Seat1);
    assert!(acts1.contains(&DuelAction::Declare { discard: t(30, 0), riichi: false }));
    assert!(acts1.contains(&DuelAction::Declare { discard: t(30, 0), riichi: true }));
    m_nd.submit(DuelSeat::Seat1, r1.id, DuelAction::Declare { discard: t(30, 0), riichi: false }).unwrap();
    // Immediately enters Phase B: attacker == Seat1, first prompt belongs to defender == Seat0 (GuessTwoKinds)!
    assert_eq!(m_nd.request(DuelSeat::Seat1), None);
    let def_req = m_nd.request(DuelSeat::Seat0).expect("defender must act first after declaration");
    assert!(matches!(def_req.prompt, RequestPrompt::GuessTwoKinds { .. }));

    // 3. Score < 1000 forbids riichi: true while allowing riichi: false!
    let mut rules_low = TenDuelRules::east_west_2025_03_v1_draft();
    rules_low.starting_score = 500;
    let mut m_low = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(rules_low),
        WallFeed::Fixed(vec![w_nd, w0]),
    )
    .unwrap();
    let r0 = m_low.request(DuelSeat::Seat0).unwrap();
    m_low.submit(DuelSeat::Seat0, r0.id, DuelAction::Discard { tile: t(29, 0), riichi: false }).unwrap();
    let acts_low = discrete(&m_low, DuelSeat::Seat1);
    assert!(acts_low.contains(&DuelAction::Declare { discard: t(30, 0), riichi: false }));
    assert!(!acts_low.contains(&DuelAction::Declare { discard: t(30, 0), riichi: true }));

    // 4. Open yaku-less hand (after Chi) cannot declare hoping for hypothetical Haitei!
    // Seat0 discards 1m(0), Seat1 has 23m(0,0) + 456m + 123p + 79s + 99p -> Chis 1m(0) -> open yaku-less tenpai on 8s!
    let mut placed_open = Vec::new();
    for (i, &tile) in filler_hand().iter().enumerate() {
        placed_open.push((i, tile));
    }
    let open_wait_hand = [
        t(1, 0), t(2, 0), // 23m (will Chi 1m!)
        t(3, 0), t(4, 1), t(5, 0),
        t(9, 0), t(10, 0), t(11, 0),
        t(24, 0), t(26, 0), t(17, 0), t(17, 1),
        t(31, 0), // extra tile to discard after Chi
    ];
    for (i, &tile) in open_wait_hand.iter().enumerate() {
        placed_open.push((13 + i, tile));
    }
    placed_open.push((26, t(0, 0))); // Seat0 draws 1m(0) and discards it
    let w_open = build_wall(&placed_open);
    let mut m_open = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w_open, w0]),
    )
    .unwrap();
    let r0 = m_open.request(DuelSeat::Seat0).unwrap();
    m_open.submit(DuelSeat::Seat0, r0.id, DuelAction::Discard { tile: t(0, 0), riichi: false }).unwrap();
    let r1 = m_open.request(DuelSeat::Seat1).unwrap();
    m_open.submit(DuelSeat::Seat1, r1.id, DuelAction::Chi { consumed: [t(1, 0), t(2, 0)] }).unwrap();
    let after_chi = discrete(&m_open, DuelSeat::Seat1);
    assert!(
        !after_chi.iter().any(|a| matches!(a, DuelAction::Declare { .. })),
        "open yaku-less hand relying only on hypothetical Haitei must NOT be allowed to declare"
    );

    // 5. 18 turns without declaration enters next hand (hand_index == 1)!
    let mut m_18 = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w0, w0, w0]),
    )
    .unwrap();
    let mut phase_a_discards = 0u32;
    while m_18.public_view().hand_index == 0 {
        for seat in DuelSeat::ALL {
            if let Some(req) = m_18.request(seat) {
                let RequestPrompt::Discrete { actions } = &req.prompt else { unreachable!() };
                let act = if actions.contains(&DuelAction::Pass) {
                    DuelAction::Pass
                } else {
                    phase_a_discards += 1;
                    actions
                        .iter()
                        .find(|a| matches!(a, DuelAction::Discard { riichi: false, .. }))
                        .unwrap()
                        .clone()
                };
                m_18.submit(seat, req.id, act).unwrap();
                break;
            }
        }
    }
    assert_eq!(phase_a_discards, 36, "18 turns * 2 seats = 36 discards before entering next hand");
    assert_eq!(m_18.public_view().hand_index, 1);
}

#[test]
fn t2_guess_hit_third_draw_win_five_miss_cycle_two_left_zero_left_and_hidden_masking() {
    let w_pad = Wall136::ordered().0;

    // Helper: Seat0 starts with `123m 456m 789m 23p 77s` (waits 1p=9, 4p=12), draws `29(W)` at idx 26.
    // Live tiles after idx 26 start at idx 27!
    let make_1p4p_wall = |future_draws: &[(usize, Tile136)]| {
        let mut placed = Vec::new();
        for (i, &tile) in spec_1p4p_hand().iter().enumerate() {
            placed.push((i, tile));
        }
        for (i, &tile) in filler_hand().iter().enumerate() {
            placed.push((13 + i, tile));
        }
        placed.push((26, t(29, 0))); // declaration discard
        for &(offset, tile) in future_draws {
            placed.push((27 + offset, tile));
        }
        placed.push((126, t(33, 0))); // dora indicator Chun -> Haku (0 dora)
        build_wall(&placed)
    };

    // Case A: Defender hits `4p(12)` on 1st guess -> 0 draws, immediate hand end, 2nd guess suppressed!
    let w_hit = make_1p4p_wall(&[(0, t(30, 0))]);
    let mut m_hit = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w_hit, w_pad]),
    )
    .unwrap();
    let r0 = m_hit.request(DuelSeat::Seat0).unwrap();
    m_hit.submit(DuelSeat::Seat0, r0.id, DuelAction::Declare { discard: t(29, 0), riichi: false }).unwrap();
    let r1 = m_hit.request(DuelSeat::Seat1).unwrap();
    m_hit.submit(DuelSeat::Seat1, r1.id, DuelAction::Guess { kinds: [tk(12), tk(1)] }).unwrap();
    // Hand 0 immediately ended (now hand 1), Seat1 gained +1,000, Seat0 unchanged (10,000), only 1 TenGuessRevealed!
    assert_eq!(m_hit.public_view().hand_index, 1);
    assert_eq!(m_hit.public_view().seats[0].score, 10_000);
    assert_eq!(m_hit.public_view().seats[1].score, 11_000);
    let revealed_cnt = m_hit
        .public_events()
        .iter()
        .filter(|e| matches!(e, PublicEvent::TenGuessRevealed { .. }))
        .count();
    assert_eq!(revealed_cnt, 1, "first-guess hit must suppress second guess from public events");

    // Case B: Both guesses miss `[2m, 9s]`, 3rd draw is `1p(0)` -> Tsumo stops without consuming 4th/5th draw!
    let w_3rd = make_1p4p_wall(&[
        (0, t(30, 0)), // draw 1 miss
        (1, t(31, 0)), // draw 2 miss
        (2, t(9, 0)),  // draw 3 HIT 1p!
        (3, t(32, 0)), // draw 4 must NOT be drawn
        (4, t(32, 1)), // draw 5 must NOT be drawn
    ]);
    let mut m_3rd = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w_3rd, w_pad]),
    )
    .unwrap();
    let r0 = m_3rd.request(DuelSeat::Seat0).unwrap();
    m_3rd.submit(DuelSeat::Seat0, r0.id, DuelAction::Declare { discard: t(29, 0), riichi: false }).unwrap();
    let r1 = m_3rd.request(DuelSeat::Seat1).unwrap();
    m_3rd.submit(DuelSeat::Seat1, r1.id, DuelAction::Guess { kinds: [tk(1), tk(26)] }).unwrap();
    for d_tile in [t(30, 0), t(31, 0)] {
        let ra = m_3rd.request(DuelSeat::Seat0).unwrap();
        m_3rd.submit(DuelSeat::Seat0, ra.id, DuelAction::Discard { tile: d_tile, riichi: false }).unwrap();
    }
    let ra3 = m_3rd.request(DuelSeat::Seat0).unwrap();
    assert!(discrete(&m_3rd, DuelSeat::Seat0).contains(&DuelAction::Tsumo));
    m_3rd.submit(DuelSeat::Seat0, ra3.id, DuelAction::Tsumo).unwrap();
    assert_eq!(m_3rd.public_view().hand_index, 1);
    assert!(m_3rd.public_view().seats[0].score > 10_000);
    assert_eq!(m_3rd.public_view().seats[1].score, 10_000, "off-table reward must not deduct defender");

    // Case C: 5 misses -> returns to Defender Guess (NO 6th draw!), river shows all 5 discards!
    let five_misses = [t(30, 0), t(30, 1), t(31, 0), t(31, 1), t(32, 0)];
    let w_5 = make_1p4p_wall(&[
        (0, five_misses[0]),
        (1, five_misses[1]),
        (2, five_misses[2]),
        (3, five_misses[3]),
        (4, five_misses[4]),
        (5, t(9, 0)), // 6th tile is 1p, MUST NOT be drawn before defender guesses again!
    ]);
    let mut m_5 = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w_5, w_pad]),
    )
    .unwrap();
    let r0 = m_5.request(DuelSeat::Seat0).unwrap();
    m_5.submit(DuelSeat::Seat0, r0.id, DuelAction::Declare { discard: t(29, 0), riichi: false }).unwrap();
    let r1 = m_5.request(DuelSeat::Seat1).unwrap();
    m_5.submit(DuelSeat::Seat1, r1.id, DuelAction::Guess { kinds: [tk(1), tk(26)] }).unwrap();
    for tile in five_misses {
        let ra = m_5.request(DuelSeat::Seat0).unwrap();
        m_5.submit(DuelSeat::Seat0, ra.id, DuelAction::Discard { tile, riichi: false }).unwrap();
    }
    assert_eq!(m_5.request(DuelSeat::Seat0), None, "must not grant 6th draw before defender guesses");
    let def_again = m_5.request(DuelSeat::Seat1).expect("defender must guess again after 5 misses");
    assert!(matches!(def_again.prompt, RequestPrompt::GuessTwoKinds { .. }));
    // Defender sees the declaration discard + 5 tsumogiri discards in attacker's river (= 6 tiles).
    assert_eq!(m_5.view(DuelSeat::Seat1).public.seats[0].river.len(), 6);

    // Case D: Only 2 live tiles remain -> draws only 2 times then exhaustive draw (no dead wall borrow)!
    let mut rules_2left = TenDuelRules::east_west_2025_03_v1_draft();
    rules_2left.live_wall_size = 3; // 1 initial draw (idx 26) + 2 remaining live tiles (idx 27, 28)
    let w_2left = make_1p4p_wall(&[(0, t(30, 0)), (1, t(31, 0))]);
    let mut m_2 = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(rules_2left),
        WallFeed::Fixed(vec![w_2left, w_pad]),
    )
    .unwrap();
    let r0 = m_2.request(DuelSeat::Seat0).unwrap();
    m_2.submit(DuelSeat::Seat0, r0.id, DuelAction::Declare { discard: t(29, 0), riichi: false }).unwrap();
    let r1 = m_2.request(DuelSeat::Seat1).unwrap();
    m_2.submit(DuelSeat::Seat1, r1.id, DuelAction::Guess { kinds: [tk(1), tk(26)] }).unwrap();
    for tile in [t(30, 0), t(31, 0)] {
        let ra = m_2.request(DuelSeat::Seat0).unwrap();
        m_2.submit(DuelSeat::Seat0, ra.id, DuelAction::Discard { tile, riichi: false }).unwrap();
    }
    assert_eq!(m_2.public_view().hand_index, 1, "2 remaining live tiles exhausted -> draw -> next hand");

    // Case E: 0 live tiles left when entering Phase B -> defender STILL guesses first; 2 misses => 0 draws => draw!
    let mut rules_0left = TenDuelRules::east_west_2025_03_v1_draft();
    rules_0left.live_wall_size = 1; // only dealer initial draw (idx 26), 0 remaining!
    let mut m_0 = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(rules_0left),
        WallFeed::Fixed(vec![w_hit, w_pad]),
    )
    .unwrap();
    let r0 = m_0.request(DuelSeat::Seat0).unwrap();
    m_0.submit(DuelSeat::Seat0, r0.id, DuelAction::Declare { discard: t(29, 0), riichi: false }).unwrap();
    let r1 = m_0.request(DuelSeat::Seat1).expect("defender still guesses when live_wall == 0");
    m_0.submit(DuelSeat::Seat1, r1.id, DuelAction::Guess { kinds: [tk(1), tk(26)] }).unwrap();
    assert_eq!(m_0.public_view().hand_index, 1, "both guesses missed with 0 live tiles -> immediate draw");

    // Case F: Hidden-tile swap invariance for defender during Phase B (swap future draws idx 27 & 28)!
    let mut w_swapped = w_5;
    w_swapped.swap(27, 32); // swap future draw #1 with future draw #6 (both hidden from Seat1!)
    let mut ma = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w_5, w_pad]),
    )
    .unwrap();
    let mut mb = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w_swapped, w_pad]),
    )
    .unwrap();
    let ra0 = ma.request(DuelSeat::Seat0).unwrap();
    let rb0 = mb.request(DuelSeat::Seat0).unwrap();
    ma.submit(DuelSeat::Seat0, ra0.id, DuelAction::Declare { discard: t(29, 0), riichi: false }).unwrap();
    mb.submit(DuelSeat::Seat0, rb0.id, DuelAction::Declare { discard: t(29, 0), riichi: false }).unwrap();
    let illegal_probes = [
        DuelAction::Guess { kinds: [tk(1), tk(1)] }, // duplicate guess rejected uniformly
        DuelAction::Pass,
    ];
    assert_hidden_swap_invariance(&mut ma, &mut mb, DuelSeat::Seat1, &illegal_probes);
}

#[test]
fn t3_t4_off_table_rewards_honba_kyotaku_8min_clock_100k_cap_east_forever_and_replay_determinism() {
    let w_pad = Wall136::ordered().0;
    let make_1p4p_wall = |discard_tile: Tile136| {
        let mut placed = Vec::new();
        for (i, &tile) in spec_1p4p_hand().iter().enumerate() {
            placed.push((i, tile));
        }
        for (i, &tile) in filler_hand().iter().enumerate() {
            placed.push((13 + i, tile));
        }
        placed.push((26, discard_tile));
        build_wall(&placed)
    };
    let w_1p4p = make_1p4p_wall(t(29, 0));

    // T-3: 1 honba (via 1 draw hand first), non-dealer defender hit => +1,300 / 0;
    // then dealer defender hit with 1 honba => +1,800 / 0!
    // Force a quick 0-live-wall draw on hand 0 so hand 1 starts with 1 honba and dealer = Seat1!
    let mut rules_t3 = TenDuelRules::east_west_2025_03_v1_draft();
    rules_t3.live_wall_size = 1;
    let mut m_t3 = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(rules_t3.clone()),
        WallFeed::Fixed(vec![w_1p4p, w_1p4p, w_1p4p, w_pad]),
    )
    .unwrap();
    // Hand 0 (dealer Seat0, 0 honba): Seat0 declares, Seat1 misses 2 guesses with 0 live wall -> draw (honba -> 1, dealer -> Seat1)
    let r0 = m_t3.request(DuelSeat::Seat0).unwrap();
    m_t3.submit(DuelSeat::Seat0, r0.id, DuelAction::Declare { discard: t(29, 0), riichi: false }).unwrap();
    let r1 = m_t3.request(DuelSeat::Seat1).unwrap();
    m_t3.submit(DuelSeat::Seat1, r1.id, DuelAction::Guess { kinds: [tk(1), tk(26)] }).unwrap();
    assert_eq!(m_t3.public_view().honba, 1);
    assert_eq!(m_t3.public_view().dealer, DuelSeat::Seat1);

    // Hand 1 (dealer Seat1, 1 honba): Seat1 (dealer) declares (wall[0..13] goes to dealer = Seat1!),
    // Seat0 (non-dealer defender) guesses `1p` -> +1,300 to Seat0, 0 to Seat1!
    let r1 = m_t3.request(DuelSeat::Seat1).unwrap();
    m_t3.submit(DuelSeat::Seat1, r1.id, DuelAction::Declare { discard: t(29, 0), riichi: false }).unwrap();
    let r0 = m_t3.request(DuelSeat::Seat0).unwrap();
    m_t3.submit(DuelSeat::Seat0, r0.id, DuelAction::Guess { kinds: [tk(9), tk(26)] }).unwrap();
    assert_eq!(m_t3.public_view().seats[0].score, 11_300);
    assert_eq!(m_t3.public_view().seats[1].score, 10_000);

    // Verify East wind persists across hand 2+ (never South/West)!
    assert_eq!(m_t3.public_view().hand_index, 2);
    if let ModePublicView::Ten { round_wind, .. } = m_t3.public_view().mode {
        assert_eq!(round_wind, Wind::East, "Ten mode round wind must stay East forever");
    } else {
        unreachable!();
    }

    // Dealer defender hit with 1 honba (+1,800): start with Seat1 declaring on Seat0 (dealer) after 1 honba!
    let mut placed_nd_decl = Vec::new();
    for (i, &tile) in filler_hand().iter().enumerate() {
        placed_nd_decl.push((i, tile));
    }
    for (i, &tile) in spec_1p4p_hand().iter().enumerate() {
        placed_nd_decl.push((13 + i, tile));
    }
    placed_nd_decl.push((26, t(29, 0))); // dealer draw -> discard
    placed_nd_decl.push((27, t(30, 0))); // non-dealer draw -> declare!
    let w_nd_decl = build_wall(&placed_nd_decl);
    let mut rules_d_def = TenDuelRules::east_west_2025_03_v1_draft();
    rules_d_def.live_wall_size = 2;
    let mut m_d = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(rules_d_def),
        WallFeed::Fixed(vec![w_nd_decl, w_nd_decl, w_pad]),
    )
    .unwrap();
    // Hand 0: Seat0 discards 29, Seat1 declares 30, Seat0 misses -> 0 live tiles -> draw (honba = 1, dealer = Seat1)
    let r0 = m_d.request(DuelSeat::Seat0).unwrap();
    m_d.submit(DuelSeat::Seat0, r0.id, DuelAction::Discard { tile: t(29, 0), riichi: false }).unwrap();
    let r1 = m_d.request(DuelSeat::Seat1).unwrap();
    m_d.submit(DuelSeat::Seat1, r1.id, DuelAction::Declare { discard: t(30, 0), riichi: false }).unwrap();
    let r0 = m_d.request(DuelSeat::Seat0).unwrap();
    m_d.submit(DuelSeat::Seat0, r0.id, DuelAction::Guess { kinds: [tk(1), tk(26)] }).unwrap();
    assert_eq!(m_d.public_view().honba, 1);
    assert_eq!(m_d.public_view().dealer, DuelSeat::Seat1);
    // Hand 1 (dealer Seat1, 1 honba): Seat1 discards 29, Seat0 (non-dealer) declares 30, Seat1 (DEALER defender!) hits 1p -> +1,800!
    let r1 = m_d.request(DuelSeat::Seat1).unwrap();
    m_d.submit(DuelSeat::Seat1, r1.id, DuelAction::Discard { tile: t(29, 0), riichi: false }).unwrap();
    let r0 = m_d.request(DuelSeat::Seat0).unwrap();
    m_d.submit(DuelSeat::Seat0, r0.id, DuelAction::Declare { discard: t(30, 0), riichi: false }).unwrap();
    let r1 = m_d.request(DuelSeat::Seat1).unwrap();
    m_d.submit(DuelSeat::Seat1, r1.id, DuelAction::Guess { kinds: [tk(9), tk(26)] }).unwrap();
    assert_eq!(m_d.public_view().seats[1].score, 11_800);
    assert_eq!(m_d.public_view().seats[0].score, 10_000);

    // T-4 (part 1): 7:59 (479,000 ms) starts hand, 8:00 (480,000 ms) reached mid-hand -> finishes current hand,
    // does NOT open next hand, and advancing clock during settlement does NOT increase active_elapsed_ms!
    let run_clock_scenario = || {
        let mut m = DuelMatch::open_unfrozen_for_test(
            DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
            WallFeed::Fixed(vec![w_1p4p, w_1p4p]),
        )
        .unwrap();
        m.advance_active_ms(479_000).unwrap(); // 7:59
        let r0 = m.request(DuelSeat::Seat0).unwrap();
        m.submit(DuelSeat::Seat0, r0.id, DuelAction::Declare { discard: t(29, 0), riichi: false }).unwrap();
        m.advance_active_ms(1_000).unwrap(); // hits 8:00 (480,000 ms) mid-hand -> MUST finish current hand!
        assert!(!m.is_finished(), "reaching 8:00 mid-hand must finish current hand first");
        let r1 = m.request(DuelSeat::Seat1).unwrap();
        m.submit(DuelSeat::Seat1, r1.id, DuelAction::Guess { kinds: [tk(9), tk(1)] }).unwrap();
        assert!(m.is_finished(), "must not open new hand after 8:00");
        assert_eq!(m.active_elapsed_ms(), 480_000);
        // Advancing clock on settlement screen returns Ok(()) without increasing active time!
        m.advance_active_ms(60_000).unwrap();
        assert_eq!(m.active_elapsed_ms(), 480_000);
        m.try_finish().unwrap()
    };
    let (res_a, trail_a) = run_clock_scenario();
    let (res_b, trail_b) = run_clock_scenario();
    assert_eq!(res_a, res_b, "identical action + clock replay must match exactly");
    assert_eq!(trail_a.public_events, trail_b.public_events);
    assert_eq!(res_a.hands_played, 1);
    assert_eq!(res_a.end_reason, MatchEndReason::TimeLimitReached);
    assert_eq!(res_a.final_scores, [10_000, 11_000]);

    // T-4 (part 2): 99,000-point non-dealer defender hits with 0 honba => 100,000 => immediate TargetScoreReached!
    let mut rules_99k = TenDuelRules::east_west_2025_03_v1_draft();
    rules_99k.starting_score = 99_000;
    let mut m_99k = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(rules_99k),
        WallFeed::Fixed(vec![w_1p4p, w_1p4p]),
    )
    .unwrap();
    let r0 = m_99k.request(DuelSeat::Seat0).unwrap();
    m_99k.submit(DuelSeat::Seat0, r0.id, DuelAction::Declare { discard: t(29, 0), riichi: false }).unwrap();
    let r1 = m_99k.request(DuelSeat::Seat1).unwrap();
    m_99k.submit(DuelSeat::Seat1, r1.id, DuelAction::Guess { kinds: [tk(9), tk(1)] }).unwrap();
    let (res_99k, _) = m_99k.try_finish().unwrap();
    assert_eq!(res_99k.final_scores, [99_000, 100_000]);
    assert_eq!(
        res_99k.end_reason,
        MatchEndReason::TargetScoreReached { seat: DuelSeat::Seat1 }
    );

    // G-T dual hypothesis test: dealer 3 han 30 fu tsumo = 5,800 (RonTotal) vs 6,000 (FourPlayerTsumoTotal).
    // Hand: 123m 456m 123p 79s 99p (non-aka), riichi(1) + menzen tsumo(1) + 1 dora(9p? no, 1 dora -> use 1m dora via 9m indicator -> 1x 1m = 3 han 30 fu!)
    let mut placed_3h30f = Vec::new();
    let h330 = [
        t(0, 0), t(1, 0), t(2, 0),
        t(3, 0), t(4, 1), t(5, 0),
        t(9, 0), t(10, 0), t(11, 0),
        t(24, 0), t(26, 0), t(17, 0), t(17, 1),
    ];
    for (i, &tile) in h330.iter().enumerate() {
        placed_3h30f.push((i, tile));
    }
    for (i, &tile) in filler_hand().iter().enumerate() {
        placed_3h30f.push((13 + i, tile));
    }
    placed_3h30f.push((26, t(29, 0))); // declaration discard (riichi: true -> -1000 to kyotaku, won back on tsumo!)
    placed_3h30f.push((27, t(25, 0))); // draw 1 = 8s -> Tsumo! Riichi(1) + MenzenTsumo(1) + Dora 1m(1) = 3 han 30 fu!
    placed_3h30f.push((126, t(8, 0))); // omote dora indicator 9m -> 1m (1 copy in hand!)
    placed_3h30f.push((131, t(33, 0))); // ura indicator Chun -> Haku (0 ura)
    let w_330 = build_wall(&placed_3h30f);

    for (use_4p_tsumo, expected_gain) in [(false, 5_800), (true, 6_000)] {
        let mut r = TenDuelRules::east_west_2025_03_v1_draft();
        r.tsumo_uses_four_player_total = use_4p_tsumo;
        let mut m = DuelMatch::open_unfrozen_for_test(
            DuelRuleset::Ten(r),
            WallFeed::Fixed(vec![w_330, w_pad]),
        )
        .unwrap();
        let r0 = m.request(DuelSeat::Seat0).unwrap();
        m.submit(DuelSeat::Seat0, r0.id, DuelAction::Declare { discard: t(29, 0), riichi: true }).unwrap();
        let r1 = m.request(DuelSeat::Seat1).unwrap();
        m.submit(DuelSeat::Seat1, r1.id, DuelAction::Guess { kinds: [tk(1), tk(2)] }).unwrap();
        let ra = m.request(DuelSeat::Seat0).unwrap();
        m.submit(DuelSeat::Seat0, ra.id, DuelAction::Tsumo).unwrap();
        // Net delta: -1000 (riichi stick) + expected_gain + 1000 (recovers own stick) = expected_gain!
        assert_eq!(m.public_view().seats[0].score, 10_000 + expected_gain);
        assert_eq!(m.public_view().seats[1].score, 10_000);
    }
}
