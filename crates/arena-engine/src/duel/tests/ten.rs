//! Tests for two-player Ten 2025-03 East-West battle (`T-1`, `T-2`, `T-3`, `T-4`,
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
        t(0, 0),
        t(1, 0),
        t(2, 0),
        t(3, 0),
        t(4, 1),
        t(5, 0),
        t(6, 0),
        t(7, 0),
        t(8, 0),
        t(10, 0),
        t(11, 0),
        t(24, 0),
        t(24, 1),
    ]
}

fn filler_hand() -> [Tile136; 13] {
    [
        t(1, 2),
        t(3, 2),
        t(5, 2),
        t(7, 2),
        t(11, 2),
        t(13, 2),
        t(15, 2),
        t(17, 2),
        t(19, 2),
        t(21, 2),
        t(23, 2),
        t(25, 2),
        t(28, 2),
    ]
}

#[test]
fn t1_declare_constraints_self_furiten_low_score_no_direct_win_18_turns_and_non_dealer_attacker() {
    // Public factory MUST reject unfrozen Ten preset!
    let w0 = Wall136::ordered().0;
    assert_eq!(
        DuelMatch::open(
            DuelPreset::BakkaiTenEastWest202503V1,
            WallFeed::Fixed(vec![w0])
        )
        .err(),
        Some(DuelError::RulesNotFrozen(
            DuelPreset::BakkaiTenEastWest202503V1.id()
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
    assert!(
        !acts.contains(&DuelAction::Tsumo),
        "cannot Tsumo directly in Phase A before declaring"
    );
    assert!(
        !acts.contains(&DuelAction::Declare {
            discard: t(9, 0),
            riichi: false
        }) && !acts.contains(&DuelAction::Declare {
            discard: t(9, 0),
            riichi: true
        }),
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
        t(0, 0),
        t(1, 0),
        t(2, 0),
        t(3, 0),
        t(4, 1),
        t(5, 0),
        t(9, 0),
        t(10, 0),
        t(11, 0),
        t(24, 0),
        t(26, 0),
        t(17, 0),
        t(17, 1),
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
    m_nd.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Discard {
            tile: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r1 = m_nd.request(DuelSeat::Seat1).unwrap();
    let acts1 = discrete(&m_nd, DuelSeat::Seat1);
    assert!(acts1.contains(&DuelAction::Declare {
        discard: t(30, 0),
        riichi: false
    }));
    assert!(acts1.contains(&DuelAction::Declare {
        discard: t(30, 0),
        riichi: true
    }));
    m_nd.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Declare {
            discard: t(30, 0),
            riichi: false,
        },
    )
    .unwrap();
    // Immediately enters Phase B: attacker == Seat1, first prompt belongs to defender == Seat0 (GuessTwoKinds)!
    assert_eq!(m_nd.request(DuelSeat::Seat1), None);
    let def_req = m_nd
        .request(DuelSeat::Seat0)
        .expect("defender must act first after declaration");
    assert!(matches!(
        def_req.prompt,
        RequestPrompt::GuessTwoKinds { .. }
    ));

    // 3. Score < 1000 forbids riichi: true while allowing riichi: false!
    let mut rules_low = TenDuelRules::east_west_2025_03_v1_draft();
    rules_low.starting_score = 500;
    let mut m_low = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(rules_low),
        WallFeed::Fixed(vec![w_nd, w0]),
    )
    .unwrap();
    let r0 = m_low.request(DuelSeat::Seat0).unwrap();
    m_low
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Discard {
                tile: t(29, 0),
                riichi: false,
            },
        )
        .unwrap();
    let acts_low = discrete(&m_low, DuelSeat::Seat1);
    assert!(acts_low.contains(&DuelAction::Declare {
        discard: t(30, 0),
        riichi: false
    }));
    assert!(!acts_low.contains(&DuelAction::Declare {
        discard: t(30, 0),
        riichi: true
    }));

    // 4. Open yaku-less hand (after Chi) cannot declare hoping for hypothetical Haitei!
    // Seat0 discards 1m(0), Seat1 has 23m(0,0) + 456m + 123p + 79s + 99p -> Chis 1m(0) -> open yaku-less tenpai on 8s!
    let mut placed_open = Vec::new();
    for (i, &tile) in filler_hand().iter().enumerate() {
        placed_open.push((i, tile));
    }
    let open_wait_hand = [
        t(1, 0),
        t(2, 0), // 23m (will Chi 1m!)
        t(3, 0),
        t(4, 1),
        t(5, 0),
        t(9, 0),
        t(10, 0),
        t(11, 0),
        t(24, 0),
        t(26, 0),
        t(17, 0),
        t(17, 1),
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
    m_open
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Discard {
                tile: t(0, 0),
                riichi: false,
            },
        )
        .unwrap();
    let r1 = m_open.request(DuelSeat::Seat1).unwrap();
    m_open
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Chi {
                consumed: [t(1, 0), t(2, 0)],
            },
        )
        .unwrap();
    let after_chi = discrete(&m_open, DuelSeat::Seat1);
    assert!(
        !after_chi
            .iter()
            .any(|a| matches!(a, DuelAction::Declare { .. })),
        "open yaku-less hand relying only on hypothetical Haitei must NOT be allowed to declare"
    );

    // 5. 18 turns without declaration enters inter-hand settlement, then advance_settlement opens hand 1!
    let mut m_18 = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w0, w0, w0]),
    )
    .unwrap();
    let mut phase_a_discards = 0u32;
    while !m_18.is_in_settlement() && !m_18.is_finished() {
        let mut acted = false;
        for seat in DuelSeat::ALL {
            if let Some(req) = m_18.request(seat) {
                let RequestPrompt::Discrete { actions } = &req.prompt else {
                    unreachable!()
                };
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
                acted = true;
                break;
            }
        }
        assert!(
            acted,
            "Ten Phase A must always have an active prompt before settlement"
        );
    }
    assert_eq!(
        phase_a_discards, 36,
        "18 turns * 2 seats = 36 discards before entering settlement"
    );
    assert!(
        m_18.is_in_settlement(),
        "hand 0 must pause in inter-hand settlement"
    );
    assert_eq!(m_18.public_view().hand_index, 0);
    m_18.advance_settlement().unwrap();
    assert!(!m_18.is_in_settlement());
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
    m_hit
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Declare {
                discard: t(29, 0),
                riichi: false,
            },
        )
        .unwrap();
    let r1 = m_hit.request(DuelSeat::Seat1).unwrap();
    m_hit
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Guess {
                kinds: [tk(12), tk(1)],
            },
        )
        .unwrap();
    // Hand 0 immediately settled (paused in inter-hand settlement), Seat1 gained +1,000, Seat0 unchanged (10,000), only 1 TenGuessRevealed!
    assert!(m_hit.is_in_settlement());
    assert_eq!(m_hit.public_view().seats[0].score, 10_000);
    assert_eq!(m_hit.public_view().seats[1].score, 11_000);
    m_hit.advance_settlement().unwrap();
    assert_eq!(m_hit.public_view().hand_index, 1);
    let revealed_cnt = m_hit
        .public_events()
        .iter()
        .filter(|e| matches!(e, PublicEvent::TenGuessRevealed { .. }))
        .count();
    assert_eq!(
        revealed_cnt, 1,
        "first-guess hit must suppress second guess from public events"
    );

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
    m_3rd
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Declare {
                discard: t(29, 0),
                riichi: false,
            },
        )
        .unwrap();
    let r1 = m_3rd.request(DuelSeat::Seat1).unwrap();
    m_3rd
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Guess {
                kinds: [tk(1), tk(26)],
            },
        )
        .unwrap();
    for d_tile in [t(30, 0), t(31, 0)] {
        let ra = m_3rd.request(DuelSeat::Seat0).unwrap();
        m_3rd
            .submit(
                DuelSeat::Seat0,
                ra.id,
                DuelAction::Discard {
                    tile: d_tile,
                    riichi: false,
                },
            )
            .unwrap();
    }
    let ra3 = m_3rd.request(DuelSeat::Seat0).unwrap();
    assert!(discrete(&m_3rd, DuelSeat::Seat0).contains(&DuelAction::Tsumo));
    m_3rd
        .submit(DuelSeat::Seat0, ra3.id, DuelAction::Tsumo)
        .unwrap();
    assert!(m_3rd.is_in_settlement());
    assert!(m_3rd.public_view().seats[0].score > 10_000);
    assert_eq!(
        m_3rd.public_view().seats[1].score,
        10_000,
        "off-table reward must not deduct defender"
    );
    m_3rd.advance_settlement().unwrap();
    assert_eq!(m_3rd.public_view().hand_index, 1);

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
    m_5.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Declare {
            discard: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r1 = m_5.request(DuelSeat::Seat1).unwrap();
    m_5.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Guess {
            kinds: [tk(1), tk(26)],
        },
    )
    .unwrap();
    for tile in five_misses {
        let ra = m_5.request(DuelSeat::Seat0).unwrap();
        m_5.submit(
            DuelSeat::Seat0,
            ra.id,
            DuelAction::Discard {
                tile,
                riichi: false,
            },
        )
        .unwrap();
    }
    assert_eq!(
        m_5.request(DuelSeat::Seat0),
        None,
        "must not grant 6th draw before defender guesses"
    );
    let def_again = m_5
        .request(DuelSeat::Seat1)
        .expect("defender must guess again after 5 misses");
    assert!(matches!(
        def_again.prompt,
        RequestPrompt::GuessTwoKinds { .. }
    ));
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
    m_2.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Declare {
            discard: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r1 = m_2.request(DuelSeat::Seat1).unwrap();
    m_2.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Guess {
            kinds: [tk(1), tk(26)],
        },
    )
    .unwrap();
    for tile in [t(30, 0), t(31, 0)] {
        let ra = m_2.request(DuelSeat::Seat0).unwrap();
        m_2.submit(
            DuelSeat::Seat0,
            ra.id,
            DuelAction::Discard {
                tile,
                riichi: false,
            },
        )
        .unwrap();
    }
    assert!(
        m_2.is_in_settlement(),
        "2 remaining live tiles exhausted -> draw -> settlement"
    );
    m_2.advance_settlement().unwrap();
    assert_eq!(
        m_2.public_view().hand_index,
        1,
        "2 remaining live tiles exhausted -> draw -> next hand"
    );

    // Case E: 0 live tiles left when entering Phase B -> defender STILL guesses first; 2 misses => 0 draws => draw!
    let mut rules_0left = TenDuelRules::east_west_2025_03_v1_draft();
    rules_0left.live_wall_size = 1; // only dealer initial draw (idx 26), 0 remaining!
    let mut m_0 = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(rules_0left),
        WallFeed::Fixed(vec![w_hit, w_pad]),
    )
    .unwrap();
    let r0 = m_0.request(DuelSeat::Seat0).unwrap();
    m_0.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Declare {
            discard: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r1 = m_0
        .request(DuelSeat::Seat1)
        .expect("defender still guesses when live_wall == 0");
    m_0.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Guess {
            kinds: [tk(1), tk(26)],
        },
    )
    .unwrap();
    assert!(
        m_0.is_in_settlement(),
        "both guesses missed with 0 live tiles -> settlement"
    );
    m_0.advance_settlement().unwrap();
    assert_eq!(
        m_0.public_view().hand_index,
        1,
        "both guesses missed with 0 live tiles -> immediate draw"
    );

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
    ma.submit(
        DuelSeat::Seat0,
        ra0.id,
        DuelAction::Declare {
            discard: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    mb.submit(
        DuelSeat::Seat0,
        rb0.id,
        DuelAction::Declare {
            discard: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let illegal_probes = [
        DuelAction::Guess {
            kinds: [tk(1), tk(1)],
        }, // duplicate guess rejected uniformly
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
    m_t3.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Declare {
            discard: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r1 = m_t3.request(DuelSeat::Seat1).unwrap();
    m_t3.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Guess {
            kinds: [tk(1), tk(26)],
        },
    )
    .unwrap();
    assert!(m_t3.is_in_settlement());
    m_t3.advance_settlement().unwrap();
    assert_eq!(m_t3.public_view().honba, 1);
    assert_eq!(m_t3.public_view().dealer, DuelSeat::Seat1);

    // Hand 1 (dealer Seat1, 1 honba): Seat1 (dealer) declares (wall[0..13] goes to dealer = Seat1!),
    // Seat0 (non-dealer defender) guesses `1p` -> +1,300 to Seat0, 0 to Seat1!
    let r1 = m_t3.request(DuelSeat::Seat1).unwrap();
    m_t3.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Declare {
            discard: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r0 = m_t3.request(DuelSeat::Seat0).unwrap();
    m_t3.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Guess {
            kinds: [tk(9), tk(26)],
        },
    )
    .unwrap();
    assert!(m_t3.is_in_settlement());
    assert_eq!(m_t3.public_view().seats[0].score, 11_300);
    assert_eq!(m_t3.public_view().seats[1].score, 10_000);
    m_t3.advance_settlement().unwrap();

    // Verify East wind persists across hand 2+ (never South/West)!
    assert_eq!(m_t3.public_view().hand_index, 2);
    if let ModePublicView::Ten { round_wind, .. } = m_t3.public_view().mode {
        assert_eq!(
            round_wind,
            Wind::East,
            "Ten mode round wind must stay East forever"
        );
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
    m_d.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Discard {
            tile: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r1 = m_d.request(DuelSeat::Seat1).unwrap();
    m_d.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Declare {
            discard: t(30, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r0 = m_d.request(DuelSeat::Seat0).unwrap();
    m_d.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Guess {
            kinds: [tk(1), tk(26)],
        },
    )
    .unwrap();
    assert!(m_d.is_in_settlement());
    m_d.advance_settlement().unwrap();
    assert_eq!(m_d.public_view().honba, 1);
    assert_eq!(m_d.public_view().dealer, DuelSeat::Seat1);
    // Hand 1 (dealer Seat1, 1 honba): Seat1 discards 29, Seat0 (non-dealer) declares 30, Seat1 (DEALER defender!) hits 1p -> +1,800!
    let r1 = m_d.request(DuelSeat::Seat1).unwrap();
    m_d.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Discard {
            tile: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r0 = m_d.request(DuelSeat::Seat0).unwrap();
    m_d.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Declare {
            discard: t(30, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r1 = m_d.request(DuelSeat::Seat1).unwrap();
    m_d.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Guess {
            kinds: [tk(9), tk(26)],
        },
    )
    .unwrap();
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
        m.submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Declare {
                discard: t(29, 0),
                riichi: false,
            },
        )
        .unwrap();
        m.advance_active_ms(1_000).unwrap(); // hits 8:00 (480,000 ms) mid-hand -> MUST finish current hand!
        assert!(
            !m.is_finished(),
            "reaching 8:00 mid-hand must finish current hand first"
        );
        let r1 = m.request(DuelSeat::Seat1).unwrap();
        m.submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Guess {
                kinds: [tk(9), tk(1)],
            },
        )
        .unwrap();
        assert!(m.is_finished(), "must not open new hand after 8:00");
        assert_eq!(m.active_elapsed_ms(), 480_000);
        // Advancing clock on settlement screen returns Ok(()) without increasing active time!
        m.advance_active_ms(60_000).unwrap();
        assert_eq!(m.active_elapsed_ms(), 480_000);
        m.try_finish().unwrap()
    };
    let (res_a, trail_a) = run_clock_scenario();
    let (res_b, trail_b) = run_clock_scenario();
    assert_eq!(
        res_a, res_b,
        "identical action + clock replay must match exactly"
    );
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
    m_99k
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Declare {
                discard: t(29, 0),
                riichi: false,
            },
        )
        .unwrap();
    let r1 = m_99k.request(DuelSeat::Seat1).unwrap();
    m_99k
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Guess {
                kinds: [tk(9), tk(1)],
            },
        )
        .unwrap();
    let (res_99k, _) = m_99k.try_finish().unwrap();
    assert_eq!(res_99k.final_scores, [99_000, 100_000]);
    assert_eq!(
        res_99k.end_reason,
        MatchEndReason::TargetScoreReached {
            seat: DuelSeat::Seat1
        }
    );

    // G-T dual hypothesis test: dealer 3 han 30 fu tsumo = 5,800 (RonTotal) vs 6,000 (FourPlayerTsumoTotal).
    // Hand: 123m 456m 123p 79s 99p (non-aka), riichi(1) + menzen tsumo(1) + 1 dora(9p? no, 1 dora -> use 1m dora via 9m indicator -> 1x 1m = 3 han 30 fu!)
    let mut placed_3h30f = Vec::new();
    let h330 = [
        t(0, 0),
        t(1, 0),
        t(2, 0),
        t(3, 0),
        t(4, 1),
        t(5, 0),
        t(9, 0),
        t(10, 0),
        t(11, 0),
        t(24, 0),
        t(26, 0),
        t(17, 0),
        t(17, 1),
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
        m.submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Declare {
                discard: t(29, 0),
                riichi: true,
            },
        )
        .unwrap();
        let r1 = m.request(DuelSeat::Seat1).unwrap();
        m.submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Guess {
                kinds: [tk(1), tk(2)],
            },
        )
        .unwrap();
        let ra = m.request(DuelSeat::Seat0).unwrap();
        m.submit(DuelSeat::Seat0, ra.id, DuelAction::Tsumo).unwrap();
        // Net delta: -1000 (riichi stick) + expected_gain + 1000 (recovers own stick) = expected_gain!
        assert_eq!(m.public_view().seats[0].score, 10_000 + expected_gain);
        assert_eq!(m.public_view().seats[1].score, 10_000);
    }
}

#[test]
fn ten_regressions_phase_a_callability_masking_inter_hand_clock_pause_wall_rollback_and_phase_b_melded_ankan()
 {
    let w_pad = Wall136::ordered().0;

    // 1. Phase A callability masking: swap one hidden tile in Seat1's hand so Seat1 can Pon Hatsu vs cannot Pon.
    let mut placed_a = Vec::new();
    for (i, &tile) in spec_1p4p_hand().iter().enumerate() {
        placed_a.push((i, tile));
    }
    let s1_a = [
        t(32, 0),
        t(32, 1),
        t(5, 2),
        t(7, 2),
        t(11, 2),
        t(13, 2),
        t(15, 2),
        t(17, 2),
        t(19, 2),
        t(21, 2),
        t(23, 2),
        t(25, 2),
        t(28, 2),
    ];
    for (i, &tile) in s1_a.iter().enumerate() {
        placed_a.push((13 + i, tile));
    }
    placed_a.push((26, t(32, 2))); // Seat0 draws Hatsu and discards it
    placed_a.push((27, t(30, 0))); // Seat1 next draw
    placed_a.push((40, t(33, 3))); // swap with idx 14 so Seat1 loses Pon
    let w_a = build_wall(&placed_a);
    let mut w_b = w_a;
    w_b.swap(14, 40);

    let mut ma = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w_a]),
    )
    .unwrap();
    let mut mb = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w_b]),
    )
    .unwrap();
    let ra = ma.request(DuelSeat::Seat0).unwrap();
    let rb = mb.request(DuelSeat::Seat0).unwrap();
    ma.submit(
        DuelSeat::Seat0,
        ra.id,
        DuelAction::Discard {
            tile: t(32, 2),
            riichi: false,
        },
    )
    .unwrap();
    mb.submit(
        DuelSeat::Seat0,
        rb.id,
        DuelAction::Discard {
            tile: t(32, 2),
            riichi: false,
        },
    )
    .unwrap();
    assert_hidden_swap_invariance(&mut ma, &mut mb, DuelSeat::Seat0, &[]);
    assert_eq!(ma.public_view().seats[1].hand_count, 13);
    assert_eq!(mb.public_view().seats[1].hand_count, 13);
    // Active drawer Seat1 in mb still truthfully sees its own 14 tiles and decremented live wall.
    assert_eq!(mb.view(DuelSeat::Seat1).public.seats[1].hand_count, 14);

    // 2. True inter-hand settlement clock pause + transactional WallFeedExhausted rollback!
    let mut placed_decl = Vec::new();
    for (i, &tile) in spec_1p4p_hand().iter().enumerate() {
        placed_decl.push((i, tile));
    }
    for (i, &tile) in filler_hand().iter().enumerate() {
        placed_decl.push((13 + i, tile));
    }
    placed_decl.push((26, t(29, 0)));
    let w_decl = build_wall(&placed_decl);

    // Subcase 2a: 7:59 hand 0 ends -> 1s (and 60s) settlement clock is IGNORED -> hand 1 still opens at 7:59
    // and finishes at 7:59.5 -> hand 2 still opens -> 8:00 reached during hand 2 -> match finishes after 3 hands!
    let mut m_clk = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w_decl, w_decl, w_decl]),
    )
    .unwrap();
    m_clk.advance_active_ms(479_000).unwrap(); // 7:59
    let r0 = m_clk.request(DuelSeat::Seat0).unwrap();
    m_clk
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Declare {
                discard: t(29, 0),
                riichi: false,
            },
        )
        .unwrap();
    let r1 = m_clk.request(DuelSeat::Seat1).unwrap();
    m_clk
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Guess {
                kinds: [tk(9), tk(1)],
            },
        )
        .unwrap();
    assert!(
        m_clk.is_in_settlement(),
        "hand 0 must pause in inter-hand settlement"
    );
    assert_eq!(m_clk.public_view().hand_index, 0);
    if let ModePublicView::Ten { in_settlement, .. } = m_clk.public_view().mode {
        assert!(in_settlement);
    } else {
        unreachable!();
    }
    // Advancing clock by 1s (would push 7:59 -> 8:00 if active!) MUST be ignored during inter-hand settlement!
    m_clk.advance_active_ms(1_000).unwrap();
    m_clk.advance_active_ms(60_000).unwrap();
    assert_eq!(
        m_clk.active_elapsed_ms(),
        479_000,
        "inter-hand settlement must pause active clock"
    );
    m_clk.advance_settlement().unwrap();
    assert!(!m_clk.is_in_settlement());
    assert_eq!(m_clk.public_view().hand_index, 1);

    // Hand 1 (dealer Seat1): advance 500ms -> 479,500 (< 480,000) -> completes without ending match!
    m_clk.advance_active_ms(500).unwrap();
    let r1 = m_clk.request(DuelSeat::Seat1).unwrap();
    m_clk
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Declare {
                discard: t(29, 0),
                riichi: false,
            },
        )
        .unwrap();
    let r0 = m_clk.request(DuelSeat::Seat0).unwrap();
    m_clk
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Guess {
                kinds: [tk(9), tk(1)],
            },
        )
        .unwrap();
    assert!(
        !m_clk.is_finished(),
        "hand 1 ended at 479.5s so match must NOT end prematurely"
    );
    assert!(m_clk.is_in_settlement());
    m_clk.advance_settlement().unwrap();
    assert_eq!(m_clk.public_view().hand_index, 2);

    // Hand 2 (dealer Seat0): advance 500ms -> hits 480,000 -> finishes hand 2 then terminates match!
    m_clk.advance_active_ms(500).unwrap();
    let r0 = m_clk.request(DuelSeat::Seat0).unwrap();
    m_clk
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Declare {
                discard: t(29, 0),
                riichi: false,
            },
        )
        .unwrap();
    let r1 = m_clk.request(DuelSeat::Seat1).unwrap();
    m_clk
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Guess {
                kinds: [tk(9), tk(1)],
            },
        )
        .unwrap();
    let (res_clk, _) = m_clk.try_finish().unwrap();
    assert_eq!(res_clk.hands_played, 3);
    assert_eq!(res_clk.end_reason, MatchEndReason::TimeLimitReached);

    // Subcase 2b: WallFeedExhausted during advance_settlement MUST roll back cleanly.
    let mut m_exh = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![w_decl]),
    )
    .unwrap();
    let r0 = m_exh.request(DuelSeat::Seat0).unwrap();
    m_exh
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Declare {
                discard: t(29, 0),
                riichi: false,
            },
        )
        .unwrap();
    let r1 = m_exh.request(DuelSeat::Seat1).unwrap();
    m_exh
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Guess {
                kinds: [tk(9), tk(1)],
            },
        )
        .unwrap();
    assert!(m_exh.is_in_settlement());
    let pv_before = m_exh.public_view();
    let ev_before = m_exh.public_events().to_vec();
    assert_eq!(
        m_exh.advance_settlement(),
        Err(DuelError::WallFeedExhausted)
    );
    assert!(m_exh.is_in_settlement());
    assert_eq!(m_exh.public_view(), pv_before);
    assert_eq!(m_exh.public_events(), ev_before.as_slice());

    // 3. Phase B Ankan of `1m` after prior Phase A Ankan of `2m` (wait strictly `3m`, no phantom 5th `2m` wait!).
    let placed_pb_ankan = [
        (0, t(1, 0)),
        (1, t(1, 1)),
        (2, t(1, 2)),
        (3, t(1, 3)),
        (4, t(0, 0)),
        (5, t(0, 1)),
        (6, t(0, 2)),
        (7, t(2, 0)),
        (8, t(12, 0)),
        (9, t(13, 1)),
        (10, t(14, 0)),
        (11, t(24, 0)),
        (12, t(25, 0)),
        (13, t(5, 2)),
        (14, t(7, 2)),
        (15, t(11, 2)),
        (16, t(15, 2)),
        (17, t(17, 2)),
        (18, t(19, 2)),
        (19, t(21, 2)),
        (20, t(23, 2)),
        (21, t(27, 2)),
        (22, t(28, 2)),
        (23, t(30, 2)),
        (24, t(31, 2)),
        (25, t(32, 2)),
        (26, t(26, 0)), // Seat0 draw 1 = 9s -> Phase A Ankan 2m -> rinshan #0 (idx 122) = West(29,0) -> Declare!
        (27, t(0, 3)),  // Phase B draw #1 = 4th 1m!
        (122, t(29, 0)), // rinshan #0
        (123, t(33, 0)), // rinshan #1 after Phase B Ankan 1m
    ];
    let mut m_pb = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![build_wall(&placed_pb_ankan), w_pad]),
    )
    .unwrap();
    let r0 = m_pb.request(DuelSeat::Seat0).unwrap();
    m_pb.submit(DuelSeat::Seat0, r0.id, DuelAction::Ankan { kind: tk(1) })
        .unwrap();
    let r0 = m_pb.request(DuelSeat::Seat0).unwrap();
    m_pb.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Declare {
            discard: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r1 = m_pb.request(DuelSeat::Seat1).unwrap();
    m_pb.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Guess {
            kinds: [tk(31), tk(32)],
        },
    )
    .unwrap();
    let legal_pb = discrete(&m_pb, DuelSeat::Seat0);
    assert!(
        legal_pb.contains(&DuelAction::Ankan { kind: tk(0) }),
        "Phase B Ankan of 1m MUST be allowed when all four 2m are in prior Ankan"
    );
    let r0 = m_pb.request(DuelSeat::Seat0).unwrap();
    m_pb.submit(DuelSeat::Seat0, r0.id, DuelAction::Ankan { kind: tk(0) })
        .unwrap();

    // 4. Phase B old-quad Ankan (`phase_b_ankan_drawn_only == false`, `drawn.kind() != kind`):
    //    Pre-draw 13 tiles: `1m,1m,1m,1m, 2m,3m, 456p, 789s, 9p` (wait strictly `[9p]`).
    //    Phase B draw #1 = `4m` (`drawn.kind() != 1m`): kanning the old quad `1m` leaves 10 concealed tiles
    //    `2m,3m,4m, 456p, 789s, 9p` + `Ankan(1m)` whose wait is STILL strictly `[9p]`!
    //    Meanwhile drawing `5p` (which breaks the wait) MUST still reject `Ankan(1m)`.
    let make_old_quad_wall = |draw1: Tile136| {
        let placed = [
            (0, t(0, 0)),
            (1, t(0, 1)),
            (2, t(0, 2)),
            (3, t(0, 3)),
            (4, t(1, 0)),
            (5, t(2, 0)),
            (6, t(12, 0)),
            (7, t(13, 1)),
            (8, t(14, 0)),
            (9, t(24, 0)),
            (10, t(25, 0)),
            (11, t(26, 0)),
            (12, t(17, 0)),
            (13, t(5, 2)),
            (14, t(7, 2)),
            (15, t(11, 2)),
            (16, t(15, 2)),
            (17, t(19, 2)),
            (18, t(21, 2)),
            (19, t(23, 2)),
            (20, t(27, 2)),
            (21, t(28, 2)),
            (22, t(30, 2)),
            (23, t(31, 2)),
            (24, t(32, 2)),
            (25, t(33, 2)),
            (26, t(29, 0)),  // Seat0 draw 1 -> Declare discarding West(29,0)
            (27, draw1),     // Phase B draw #1
            (122, t(33, 0)), // rinshan #0
        ];
        build_wall(&placed)
    };
    let mut m_oq_ok = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![make_old_quad_wall(t(3, 0)), w_pad]), // draw 4m!
    )
    .unwrap();
    let r0 = m_oq_ok.request(DuelSeat::Seat0).unwrap();
    m_oq_ok
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Declare {
                discard: t(29, 0),
                riichi: false,
            },
        )
        .unwrap();
    let r1 = m_oq_ok.request(DuelSeat::Seat1).unwrap();
    m_oq_ok
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Guess {
                kinds: [tk(31), tk(32)],
            },
        )
        .unwrap();
    assert!(
        discrete(&m_oq_ok, DuelSeat::Seat0).contains(&DuelAction::Ankan { kind: tk(0) }),
        "old-quad Phase B Ankan of 1m after drawing 4m preserves wait [9p] and MUST be allowed"
    );
    let r0 = m_oq_ok.request(DuelSeat::Seat0).unwrap();
    m_oq_ok
        .submit(DuelSeat::Seat0, r0.id, DuelAction::Ankan { kind: tk(0) })
        .unwrap();

    // Negative control: drawing 5p(13,2) instead of 4m breaks the wait if 1m is kan'd -> MUST be rejected!
    let mut m_oq_bad = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![make_old_quad_wall(t(13, 2)), w_pad]),
    )
    .unwrap();
    let r0 = m_oq_bad.request(DuelSeat::Seat0).unwrap();
    m_oq_bad
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Declare {
                discard: t(29, 0),
                riichi: false,
            },
        )
        .unwrap();
    let r1 = m_oq_bad.request(DuelSeat::Seat1).unwrap();
    m_oq_bad
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Guess {
                kinds: [tk(31), tk(32)],
            },
        )
        .unwrap();
    assert!(
        !discrete(&m_oq_bad, DuelSeat::Seat0).contains(&DuelAction::Ankan { kind: tk(0) }),
        "old-quad Phase B Ankan that breaks waits MUST still be rejected"
    );
}

#[test]
fn h28_m17_m18_m24_ten_kan_dora_fifth_draw_ankan_last_call_guess_filter_and_round_wind() {
    let base_rules = TenDuelRules::east_west_2025_03_v1_draft();

    // H28a: Daiminkan reveals kan-dora immediately.
    let w_dm = build_wall(&[
        (0, t(27, 0)),
        (13, t(27, 1)),
        (14, t(27, 2)),
        (15, t(27, 3)),
        (127, t(31, 0)),
    ]);
    let mut m_dm = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(base_rules.clone()),
        WallFeed::Fixed(vec![w_dm]),
    )
    .unwrap();
    let r0 = m_dm.request(DuelSeat::Seat0).unwrap();
    m_dm.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Discard {
            tile: t(27, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r1 = m_dm.request(DuelSeat::Seat1).unwrap();
    m_dm.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Daiminkan {
            consumed: [t(27, 1), t(27, 2), t(27, 3)],
        },
    )
    .unwrap();
    assert!(m_dm.public_events().contains(&PublicEvent::DoraRevealed {
        indicator: t(31, 0)
    }));
    if let ModePublicView::Ten {
        dora_indicators, ..
    } = m_dm.public_view().mode
    {
        assert_eq!(dora_indicators.len(), 2);
    } else {
        unreachable!();
    }

    // H28b: Kakan reveals kan-dora immediately.
    let w_kk = build_wall(&[
        (0, t(27, 0)),
        (1, t(0, 0)),
        (2, t(2, 0)),
        (3, t(4, 1)),
        (4, t(6, 0)),
        (5, t(8, 0)),
        (6, t(9, 0)),
        (7, t(11, 0)),
        (8, t(13, 1)),
        (9, t(15, 0)),
        (10, t(17, 0)),
        (11, t(18, 0)),
        (12, t(20, 0)),
        (13, t(27, 1)),
        (14, t(27, 2)),
        (15, t(28, 0)),
        (16, t(0, 1)),
        (17, t(2, 1)),
        (18, t(4, 2)),
        (19, t(6, 1)),
        (20, t(8, 1)),
        (21, t(9, 1)),
        (22, t(11, 1)),
        (23, t(13, 2)),
        (24, t(15, 1)),
        (25, t(17, 1)),
        (26, t(22, 1)),
        (27, t(29, 0)),
        (28, t(27, 3)),
        (127, t(31, 0)),
    ]);
    let mut m_kk = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(base_rules.clone()),
        WallFeed::Fixed(vec![w_kk]),
    )
    .unwrap();
    let r0 = m_kk.request(DuelSeat::Seat0).unwrap();
    m_kk.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Discard {
            tile: t(27, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r1 = m_kk.request(DuelSeat::Seat1).unwrap();
    m_kk.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Pon {
            consumed: [t(27, 1), t(27, 2)],
        },
    )
    .unwrap();
    let r1 = m_kk.request(DuelSeat::Seat1).unwrap();
    m_kk.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Discard {
            tile: t(28, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r0 = m_kk.request(DuelSeat::Seat0).unwrap();
    m_kk.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Discard {
            tile: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r1 = m_kk.request(DuelSeat::Seat1).unwrap();
    m_kk.submit(DuelSeat::Seat1, r1.id, DuelAction::Kakan { tile: t(27, 3) })
        .unwrap();
    assert!(m_kk.public_events().contains(&PublicEvent::DoraRevealed {
        indicator: t(31, 0)
    }));

    // M18: Pon/Chi are not offered when the live wall is empty.
    let w_last = build_wall(&[
        (0, t(27, 0)),
        (1, t(0, 0)),
        (13, t(27, 1)),
        (14, t(27, 2)),
        (15, t(1, 0)),
        (16, t(2, 0)),
    ]);
    let mut m_last = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules {
            live_wall_size: 1,
            ..base_rules.clone()
        }),
        WallFeed::Fixed(vec![w_last]),
    )
    .unwrap();
    let r0 = m_last.request(DuelSeat::Seat0).unwrap();
    m_last
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Discard {
                tile: t(27, 0),
                riichi: false,
            },
        )
        .unwrap();
    assert!(m_last.is_in_settlement());

    // M17 & M24 (GuessTwoKinds filtering): final-cycle-draw Ankan and prior wrong guess exclusion.
    let w_pb = build_wall(&[
        (0, t(31, 0)),
        (1, t(31, 1)),
        (2, t(31, 2)),
        (3, t(1, 0)),
        (4, t(2, 0)),
        (5, t(3, 0)),
        (6, t(12, 0)),
        (7, t(13, 1)),
        (8, t(14, 0)),
        (9, t(24, 0)),
        (10, t(25, 0)),
        (11, t(26, 0)),
        (12, t(17, 0)),
        (26, t(29, 0)),
        (27, t(31, 3)),
    ]);
    let mut m_no = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules {
            attacker_draws_per_round: 1,
            phase_b_fifth_draw_ankan_extra_draw: false,
            allow_repeat_prior_wrong_guess: false,
            ..base_rules.clone()
        }),
        WallFeed::Fixed(vec![w_pb]),
    )
    .unwrap();
    let r0 = m_no.request(DuelSeat::Seat0).unwrap();
    m_no.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Declare {
            discard: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r1 = m_no.request(DuelSeat::Seat1).unwrap();
    m_no.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Guess {
            kinds: [tk(32), tk(33)],
        },
    )
    .unwrap();
    assert!(!discrete(&m_no, DuelSeat::Seat0).contains(&DuelAction::Ankan { kind: tk(31) }));
    let r0 = m_no.request(DuelSeat::Seat0).unwrap();
    assert_eq!(
        m_no.submit(DuelSeat::Seat0, r0.id, DuelAction::Ankan { kind: tk(31) }),
        Err(DuelError::IllegalAction)
    );
    m_no.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Discard {
            tile: t(31, 3),
            riichi: false,
        },
    )
    .unwrap();
    match m_no.request(DuelSeat::Seat1).unwrap().prompt {
        RequestPrompt::GuessTwoKinds { valid_kinds } => {
            assert_eq!(valid_kinds.len(), 32);
            assert!(!valid_kinds.contains(&tk(32)));
            assert!(!valid_kinds.contains(&tk(33)));
        }
        other => panic!("expected GuessTwoKinds, got {other:?}"),
    }

    let mut m_yes = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules {
            attacker_draws_per_round: 1,
            phase_b_fifth_draw_ankan_extra_draw: true,
            ..base_rules.clone()
        }),
        WallFeed::Fixed(vec![w_pb]),
    )
    .unwrap();
    let r0 = m_yes.request(DuelSeat::Seat0).unwrap();
    m_yes
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Declare {
                discard: t(29, 0),
                riichi: false,
            },
        )
        .unwrap();
    let r1 = m_yes.request(DuelSeat::Seat1).unwrap();
    m_yes
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Guess {
                kinds: [tk(32), tk(33)],
            },
        )
        .unwrap();
    assert!(discrete(&m_yes, DuelSeat::Seat0).contains(&DuelAction::Ankan { kind: tk(31) }));

    // M24: round_wind_fixed_east = false advances East -> South after one full dealer rotation.
    let w_pad = Wall136::ordered().0;
    let mut m_rw = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules {
            live_wall_size: 1,
            round_wind_fixed_east: false,
            ..base_rules
        }),
        WallFeed::Fixed(vec![w_pad, w_pad, w_pad]),
    )
    .unwrap();
    for (seat, expected_wind) in [(DuelSeat::Seat0, Wind::East), (DuelSeat::Seat1, Wind::East)] {
        if let ModePublicView::Ten { round_wind, .. } = m_rw.public_view().mode {
            assert_eq!(round_wind, expected_wind);
        } else {
            unreachable!();
        }
        let req = m_rw.request(seat).unwrap();
        let disc = discrete(&m_rw, seat)
            .into_iter()
            .find(|a| matches!(a, DuelAction::Discard { .. }))
            .unwrap();
        m_rw.submit(seat, req.id, disc).unwrap();
        m_rw.advance_settlement().unwrap();
    }
    if let ModePublicView::Ten { round_wind, .. } = m_rw.public_view().mode {
        assert_eq!(round_wind, Wind::South);
    } else {
        unreachable!();
    }
}
