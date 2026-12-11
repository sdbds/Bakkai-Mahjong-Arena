//! Tests for two-player Minefield casual duo (`M-1`, `M-2`, `M-3`, `M-4`, G-M dual checks,
//! hidden-pool masking, concurrent locking & late-timeout isolation).

use arena_lut::Tile136;

use crate::duel::tests::contract::assert_hidden_swap_invariance;
use crate::duel::{
    DuelAction, DuelError, DuelMatch, DuelPreset, DuelRuleset, DuelSeat, MatchEndReason,
    MinefieldDuelRules, ModeSeatPrivateView, RequestPrompt, Wall136, WallFeed,
};

fn t(kind: u8, copy: u8) -> Tile136 {
    Tile136::new(kind * 4 + copy).expect("valid tile")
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

fn pool_of(m: &DuelMatch, seat: DuelSeat) -> Vec<Tile136> {
    match m.request(seat).expect("build request").prompt {
        RequestPrompt::BuildHand13 { pool } => pool,
        other => panic!("expected BuildHand13, got {other:?}"),
    }
}

#[test]
fn m1_m3_build_validation_concurrent_locks_timeouts_34_discards_and_hidden_masking() {
    // Public factory MUST still reject unfrozen Minefield preset!
    let w = Wall136::ordered().0;
    assert_eq!(
        DuelMatch::open(
            DuelPreset::BakkaiMinefieldCasualDuoV1,
            WallFeed::Fixed(vec![w])
        )
        .err(),
        Some(DuelError::RulesNotFrozen(
            DuelPreset::BakkaiMinefieldCasualDuoV1.id()
        ))
    );

    let rules = MinefieldDuelRules::casual_duo_v1_draft();
    let mut m = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Minefield(rules.clone()),
        WallFeed::Fixed(vec![w, w, w, w]),
    )
    .expect("open draft minefield");

    let req0 = m.request(DuelSeat::Seat0).expect("seat0 build request");
    let req1 = m.request(DuelSeat::Seat1).expect("seat1 build request");
    let pool0 = pool_of(&m, DuelSeat::Seat0);
    let pool1 = pool_of(&m, DuelSeat::Seat1);
    assert_eq!(pool0.len(), 34);
    assert_eq!(pool1.len(), 34);
    // Pools must be canonically sorted ascending!
    assert!(pool0.windows(2).all(|w| w[0] < w[1]));
    assert!(pool1.windows(2).all(|w| w[0] < w[1]));

    // Reject 12 tiles, duplicate entity, opponent entity, and premature discard.
    assert_eq!(
        m.submit(
            DuelSeat::Seat0,
            req0.id,
            DuelAction::LockHand13 {
                tiles: pool0[..12].to_vec(),
            },
        ),
        Err(DuelError::IllegalAction)
    );
    let mut dup13 = pool0[..12].to_vec();
    dup13.push(pool0[0]);
    assert_eq!(
        m.submit(
            DuelSeat::Seat0,
            req0.id,
            DuelAction::LockHand13 { tiles: dup13 }
        ),
        Err(DuelError::IllegalAction)
    );
    let mut opp13 = pool0[..12].to_vec();
    opp13.push(pool1[0]);
    assert_eq!(
        m.submit(
            DuelSeat::Seat0,
            req0.id,
            DuelAction::LockHand13 { tiles: opp13 }
        ),
        Err(DuelError::IllegalAction)
    );
    assert_eq!(
        m.submit(
            DuelSeat::Seat0,
            req0.id,
            DuelAction::Discard {
                tile: pool0[13],
                riichi: false,
            },
        ),
        Err(DuelError::IllegalAction)
    );

    // Order A: Seat1 locks first -> Seat0's ORIGINAL RequestId stays valid!
    m.submit(
        DuelSeat::Seat1,
        req1.id,
        DuelAction::LockHand13 {
            tiles: pool1[..13].to_vec(),
        },
    )
    .expect("seat1 locks first");
    assert_eq!(m.request(DuelSeat::Seat1), None);
    assert_eq!(m.request(DuelSeat::Seat0), Some(req0.clone()));
    // Late timeout for already-locked Seat1 must be rejected as StaleRequest without mutating state!
    assert_eq!(
        m.timeout(DuelSeat::Seat1, req1.id),
        Err(DuelError::StaleRequest)
    );

    // Seat0 locks using its original RequestId.
    let lock0 = pool0[..13].to_vec();
    m.submit(
        DuelSeat::Seat0,
        req0.id,
        DuelAction::LockHand13 {
            tiles: lock0.clone(),
        },
    )
    .expect("seat0 locks second with original RequestId");

    // Verify 13 locked + 21 spare, and discarding from locked hand is rejected.
    match m.view(DuelSeat::Seat0).private {
        ModeSeatPrivateView::Minefield {
            locked_hand,
            spare_pool,
            ..
        } => {
            assert_eq!(locked_hand.len(), 13);
            assert_eq!(spare_pool.len(), 21);
        }
        _ => unreachable!(),
    }
    let d_req0 = m.request(DuelSeat::Seat0).expect("seat0 first discard");
    assert_eq!(
        m.submit(
            DuelSeat::Seat0,
            d_req0.id,
            DuelAction::Discard {
                tile: lock0[0],
                riichi: false,
            },
        ),
        Err(DuelError::IllegalAction)
    );

    // Test Order B (Seat0 first + Seat1 via referee timeout) AND exhaustive 34-discard hand ending at 13/17/4!
    // Build a non-winning wall where neither locked hand can ever Ron any spare tile:
    // Give Seat0 scattered non-tenpai tiles in pool0[0..13] and Seat1 scattered non-tenpai in pool1[0..13].
    let scattered0 = [
        t(0, 0),
        t(2, 0),
        t(4, 1),
        t(6, 0),
        t(8, 0),
        t(9, 0),
        t(11, 0),
        t(13, 1),
        t(15, 0),
        t(17, 0),
        t(18, 0),
        t(20, 0),
        t(22, 1),
    ];
    let scattered1 = [
        t(0, 1),
        t(2, 1),
        t(4, 2),
        t(6, 1),
        t(8, 1),
        t(9, 1),
        t(11, 1),
        t(13, 2),
        t(15, 1),
        t(17, 1),
        t(18, 1),
        t(20, 1),
        t(22, 2),
    ];
    let mut placed = Vec::new();
    for (i, &tile) in scattered0.iter().enumerate() {
        placed.push((i, tile));
    }
    for (i, &tile) in scattered1.iter().enumerate() {
        placed.push((34 + i, tile));
    }
    let w_draw = build_wall(&placed);
    let mut m2 = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Minefield(rules.clone()),
        WallFeed::Fixed(vec![w_draw, w_draw, w_draw, w_draw]),
    )
    .unwrap();
    let r0 = m2.request(DuelSeat::Seat0).unwrap();
    let r1 = m2.request(DuelSeat::Seat1).unwrap();
    m2.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::LockHand13 {
            tiles: scattered0.to_vec(),
        },
    )
    .unwrap();
    // Seat1 locks via referee timeout on its original RequestId!
    m2.timeout(DuelSeat::Seat1, r1.id).unwrap();

    // Play all 34 discards (17 per seat) of hand 0; no 18th discard, ends hand 0 -> opens hand 1!
    let mut hand0_discards = 0u8;
    while m2.public_view().hand_index == 0 {
        for seat in DuelSeat::ALL {
            if let Some(req) = m2.request(seat) {
                let RequestPrompt::Discrete { actions } = &req.prompt else {
                    unreachable!()
                };
                // No Tsumo, Chi, Pon, Kan ever offered in Minefield!
                assert!(
                    actions
                        .iter()
                        .all(|a| matches!(a, DuelAction::Discard { riichi: false, .. }))
                );
                m2.submit(seat, req.id, actions[0].clone()).unwrap();
                hand0_discards += 1;
                break;
            }
        }
    }
    assert_eq!(
        hand0_discards, 34,
        "exhaustive minefield hand has exactly 34 discards (17 each)"
    );
    assert_eq!(m2.public_view().hand_index, 1);

    // Hidden-tile swap contract: swap Seat1's locked hand vs Seat1's spare pool (hidden from Seat0).
    let mut w_a = w_draw;
    let mut w_b = w_draw;
    w_b.swap(34, 60); // both inside Seat1's 34-tile pool (indices 34..68)
    let mut ma = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Minefield(rules.clone()),
        WallFeed::Fixed(vec![w_a]),
    )
    .unwrap();
    let mut mb = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Minefield(rules),
        WallFeed::Fixed(vec![w_b]),
    )
    .unwrap();
    let ra0 = ma.request(DuelSeat::Seat0).unwrap();
    let rb0 = mb.request(DuelSeat::Seat0).unwrap();
    ma.submit(
        DuelSeat::Seat0,
        ra0.id,
        DuelAction::LockHand13 {
            tiles: scattered0.to_vec(),
        },
    )
    .unwrap();
    mb.submit(
        DuelSeat::Seat0,
        rb0.id,
        DuelAction::LockHand13 {
            tiles: scattered0.to_vec(),
        },
    )
    .unwrap();
    // Lock different hands for Seat1 in A vs B
    let ra1 = ma.request(DuelSeat::Seat1).unwrap();
    let rb1 = mb.request(DuelSeat::Seat1).unwrap();
    ma.submit(
        DuelSeat::Seat1,
        ra1.id,
        DuelAction::LockHand13 {
            tiles: w_a[34..47].to_vec(),
        },
    )
    .unwrap();
    mb.submit(
        DuelSeat::Seat1,
        rb1.id,
        DuelAction::LockHand13 {
            tiles: w_b[34..47].to_vec(),
        },
    )
    .unwrap();
    let illegal_probes = [
        DuelAction::Discard {
            tile: w_a[34],
            riichi: false,
        },
        DuelAction::Discard {
            tile: w_a[70],
            riichi: false,
        },
        DuelAction::Discard {
            tile: scattered0[0],
            riichi: false,
        },
    ];
    let _ = &mut w_a;
    assert_hidden_swap_invariance(&mut ma, &mut mb, DuelSeat::Seat0, &illegal_probes);
}

#[test]
fn m2_m4_mangan_threshold_low_wait_furiten_dual_check_and_east4_12000_settlement() {
    // M-2 exact spec hand: 123m 123s 789s 23p 55m (non-aka), dora indicator 8m (idx 68).
    // 1p => Riichi + Pinfu + Sanshoku Doujun = 4 han 30 fu => Mangan (Ron OK!).
    // 4p => Riichi + Pinfu = 2 han 30 fu => below Mangan (Ron NOT OK!).
    let m2_lock = [
        t(0, 0),
        t(1, 0),
        t(2, 0),
        t(18, 0),
        t(19, 0),
        t(20, 0),
        t(24, 0),
        t(25, 0),
        t(26, 0),
        t(10, 0),
        t(11, 0),
        t(4, 1),
        t(4, 2),
    ];
    let s0_non_tenpai = [
        t(0, 1),
        t(2, 1),
        t(5, 0),
        t(7, 1),
        t(8, 0),
        t(13, 1),
        t(15, 0),
        t(17, 0),
        t(21, 0),
        t(23, 0),
        t(27, 0),
        t(29, 0),
        t(31, 0),
    ];
    let mut placed_m2 = Vec::new();
    for (i, &tile) in s0_non_tenpai.iter().enumerate() {
        placed_m2.push((i, tile));
    }
    // Put 4p(0) and 1p(0) in Seat0's spare pool (indices 13, 14) so Seat0 can discard 4p or 1p!
    placed_m2.push((13, t(12, 0))); // 4p
    placed_m2.push((14, t(9, 0))); // 1p
    for (i, &tile) in m2_lock.iter().enumerate() {
        placed_m2.push((34 + i, tile));
    }
    placed_m2.push((68, t(7, 0))); // omote dora indicator 8m -> 9m (0 dora in hand)
    placed_m2.push((69, t(33, 0))); // ura indicator Chun -> Haku (0 ura in hand)
    let w_m2 = build_wall(&placed_m2);

    // Case 1: Seat0 discards 1p first -> Seat1 (non-dealer) wins Mangan (+8,000 / -8,000)!
    let rules_strict = MinefieldDuelRules::casual_duo_v1_draft();
    let mut m_high = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Minefield(rules_strict.clone()),
        WallFeed::Fixed(vec![w_m2, w_m2, w_m2, w_m2]),
    )
    .unwrap();
    let r0 = m_high.request(DuelSeat::Seat0).unwrap();
    let r1 = m_high.request(DuelSeat::Seat1).unwrap();
    m_high
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::LockHand13 {
                tiles: s0_non_tenpai.to_vec(),
            },
        )
        .unwrap();
    m_high
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::LockHand13 {
                tiles: m2_lock.to_vec(),
            },
        )
        .unwrap();
    let d0 = m_high.request(DuelSeat::Seat0).unwrap();
    m_high
        .submit(
            DuelSeat::Seat0,
            d0.id,
            DuelAction::Discard {
                tile: t(9, 0),
                riichi: false,
            },
        )
        .unwrap();
    let ron1 = m_high.request(DuelSeat::Seat1).expect("1p must offer Ron");
    assert_eq!(
        ron1.prompt,
        RequestPrompt::Discrete {
            actions: vec![DuelAction::Ron]
        }
    );
    m_high
        .submit(DuelSeat::Seat1, ron1.id, DuelAction::Ron)
        .unwrap();
    assert_eq!(m_high.public_view().seats[0].score, 42_000);
    assert_eq!(m_high.public_view().seats[1].score, 58_000);

    // Case 2: Dual G-M check on low-wait 4p followed by high-wait 1p!
    // (a) low_wait_triggers_furiten = true => 4p cannot Ron, AND subsequent 1p is blocked by furiten!
    let mut m_low_furiten = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Minefield(MinefieldDuelRules {
            low_wait_triggers_furiten: true,
            ..rules_strict.clone()
        }),
        WallFeed::Fixed(vec![w_m2, w_m2, w_m2, w_m2]),
    )
    .unwrap();
    let r0 = m_low_furiten.request(DuelSeat::Seat0).unwrap();
    let r1 = m_low_furiten.request(DuelSeat::Seat1).unwrap();
    m_low_furiten
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::LockHand13 {
                tiles: s0_non_tenpai.to_vec(),
            },
        )
        .unwrap();
    m_low_furiten
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::LockHand13 {
                tiles: m2_lock.to_vec(),
            },
        )
        .unwrap();
    // Seat0 discards 4p -> NOT mangan -> no Ron!
    let d0 = m_low_furiten.request(DuelSeat::Seat0).unwrap();
    m_low_furiten
        .submit(
            DuelSeat::Seat0,
            d0.id,
            DuelAction::Discard {
                tile: t(12, 0),
                riichi: false,
            },
        )
        .unwrap();
    // Turn passes to Seat1 to discard from spare pool (NOT Ron prompt!)
    let d1 = m_low_furiten.request(DuelSeat::Seat1).unwrap();
    let RequestPrompt::Discrete { actions: acts1 } = &d1.prompt else {
        unreachable!()
    };
    assert!(
        !acts1.contains(&DuelAction::Ron),
        "4p (2 han) must not allow Ron"
    );
    m_low_furiten
        .submit(DuelSeat::Seat1, d1.id, acts1[0].clone())
        .unwrap();
    // Seat0 now discards 1p -> with low_wait_triggers_furiten = true, 1p is ALSO blocked!
    let d0_2 = m_low_furiten.request(DuelSeat::Seat0).unwrap();
    m_low_furiten
        .submit(
            DuelSeat::Seat0,
            d0_2.id,
            DuelAction::Discard {
                tile: t(9, 0),
                riichi: false,
            },
        )
        .unwrap();
    let d1_2 = m_low_furiten.request(DuelSeat::Seat1).unwrap();
    let RequestPrompt::Discrete { actions: acts1_2 } = &d1_2.prompt else {
        unreachable!()
    };
    assert!(
        !acts1_2.contains(&DuelAction::Ron),
        "missed low-wait 4p must block subsequent 1p under low_wait_triggers_furiten=true"
    );

    // (b) Opposite G-M hypothesis: low_wait_triggers_furiten = false => subsequent 1p IS allowed!
    let mut m_low_no_furiten = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Minefield(MinefieldDuelRules {
            low_wait_triggers_furiten: false,
            ..rules_strict.clone()
        }),
        WallFeed::Fixed(vec![w_m2, w_m2, w_m2, w_m2]),
    )
    .unwrap();
    let r0 = m_low_no_furiten.request(DuelSeat::Seat0).unwrap();
    let r1 = m_low_no_furiten.request(DuelSeat::Seat1).unwrap();
    m_low_no_furiten
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::LockHand13 {
                tiles: s0_non_tenpai.to_vec(),
            },
        )
        .unwrap();
    m_low_no_furiten
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::LockHand13 {
                tiles: m2_lock.to_vec(),
            },
        )
        .unwrap();
    let d0 = m_low_no_furiten.request(DuelSeat::Seat0).unwrap();
    m_low_no_furiten
        .submit(
            DuelSeat::Seat0,
            d0.id,
            DuelAction::Discard {
                tile: t(12, 0),
                riichi: false,
            },
        )
        .unwrap();
    let d1 = m_low_no_furiten.request(DuelSeat::Seat1).unwrap();
    let RequestPrompt::Discrete { actions: acts1 } = &d1.prompt else {
        unreachable!()
    };
    m_low_no_furiten
        .submit(DuelSeat::Seat1, d1.id, acts1[0].clone())
        .unwrap();
    let d0_2 = m_low_no_furiten.request(DuelSeat::Seat0).unwrap();
    m_low_no_furiten
        .submit(
            DuelSeat::Seat0,
            d0_2.id,
            DuelAction::Discard {
                tile: t(9, 0),
                riichi: false,
            },
        )
        .unwrap();
    let ron_ok = m_low_no_furiten.request(DuelSeat::Seat1).unwrap();
    assert_eq!(
        ron_ok.prompt,
        RequestPrompt::Discrete {
            actions: vec![DuelAction::Ron]
        }
    );

    // M-4 exact real-game 4-hand match:
    // Hand 0 (E1, dealer Seat0): Seat1 (non-dealer) wins Mangan +8,000 => [42,000, 58,000]
    // Hand 1 (E2, dealer Seat1): draw => [42,000, 58,000]
    // Hand 2 (E3, dealer Seat0): draw => [42,000, 58,000]
    // Hand 3 (E4, dealer Seat1): Seat1 (dealer) wins Riichi + Pinfu + 三色通贯 (4 han 30 fu = Mangan +12,000)
    // => Final scores: Seat1 (East 4 dealer) = 70,000, Seat0 (East 4 non-dealer) = 30,000, total 100,000, ends without East 5!
    // M-4 hand for Seat1: 123m + 456p(non-aka) + 78s(waiting 6s/9s) + 345s + 22p -> win on 9s gives 123m 456p 789s (三色通贯 2) + Pinfu(1) + Riichi(1) = 4 han 30 fu!
    let m4_lock = [
        t(0, 0),
        t(1, 0),
        t(2, 0), // 123m
        t(12, 0),
        t(13, 2),
        t(14, 0), // 456p (non-aka, distinct from s0_non_tenpai)
        t(24, 0),
        t(25, 0), // 78s waiting 6s/9s
        t(20, 0),
        t(21, 1),
        t(22, 1), // 345s (non-aka, distinct from s0_non_tenpai)
        t(10, 0),
        t(10, 1), // 22p pair
    ];
    let mut placed_m4 = Vec::new();
    for (i, &tile) in s0_non_tenpai.iter().enumerate() {
        placed_m4.push((i, tile));
    }
    placed_m4.push((13, t(26, 0))); // 9s in Seat0 spare pool!
    for (i, &tile) in m4_lock.iter().enumerate() {
        placed_m4.push((34 + i, tile));
    }
    placed_m4.push((68, t(33, 0))); // dora indicator Chun -> Haku (0 dora)
    placed_m4.push((69, t(33, 1)));
    let w_m4 = build_wall(&placed_m4);

    // Draw wall for hands 1 and 2
    let scattered0 = [
        t(0, 0),
        t(2, 0),
        t(4, 1),
        t(6, 0),
        t(8, 0),
        t(9, 0),
        t(11, 0),
        t(13, 1),
        t(15, 0),
        t(17, 0),
        t(18, 0),
        t(20, 0),
        t(22, 1),
    ];
    let scattered1 = [
        t(0, 1),
        t(2, 1),
        t(4, 2),
        t(6, 1),
        t(8, 1),
        t(9, 1),
        t(11, 1),
        t(13, 2),
        t(15, 1),
        t(17, 1),
        t(18, 1),
        t(20, 1),
        t(22, 2),
    ];
    let mut pd = Vec::new();
    for (i, &tile) in scattered0.iter().enumerate() {
        pd.push((i, tile));
    }
    for (i, &tile) in scattered1.iter().enumerate() {
        pd.push((34 + i, tile));
    }
    let w_draw = build_wall(&pd);

    let mut m4 = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Minefield(rules_strict),
        WallFeed::Fixed(vec![w_m2, w_draw, w_draw, w_m4]),
    )
    .unwrap();

    // Hand 0 (E1): Seat1 non-dealer wins 8,000 => Seat0 42,000 / Seat1 58,000
    let r0 = m4.request(DuelSeat::Seat0).unwrap();
    let r1 = m4.request(DuelSeat::Seat1).unwrap();
    m4.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::LockHand13 {
            tiles: s0_non_tenpai.to_vec(),
        },
    )
    .unwrap();
    m4.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::LockHand13 {
            tiles: m2_lock.to_vec(),
        },
    )
    .unwrap();
    let d0 = m4.request(DuelSeat::Seat0).unwrap();
    m4.submit(
        DuelSeat::Seat0,
        d0.id,
        DuelAction::Discard {
            tile: t(9, 0),
            riichi: false,
        },
    )
    .unwrap();
    let ron1 = m4.request(DuelSeat::Seat1).unwrap();
    m4.submit(DuelSeat::Seat1, ron1.id, DuelAction::Ron)
        .unwrap();
    assert_eq!(m4.public_view().seats[0].score, 42_000);
    assert_eq!(m4.public_view().seats[1].score, 58_000);

    // Hands 1 & 2 (E2, E3): exhaustive draws (scores remain 42,000 / 58,000)
    for target_next_hand in [2u32, 3] {
        let r0 = m4.request(DuelSeat::Seat0).unwrap();
        let r1 = m4.request(DuelSeat::Seat1).unwrap();
        m4.submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::LockHand13 {
                tiles: scattered0.to_vec(),
            },
        )
        .unwrap();
        m4.submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::LockHand13 {
                tiles: scattered1.to_vec(),
            },
        )
        .unwrap();
        while m4.public_view().hand_index < target_next_hand {
            for seat in DuelSeat::ALL {
                if let Some(req) = m4.request(seat) {
                    let RequestPrompt::Discrete { actions } = &req.prompt else {
                        unreachable!()
                    };
                    m4.submit(seat, req.id, actions[0].clone()).unwrap();
                    break;
                }
            }
        }
    }
    // Hand 3 (E4, dealer Seat1): Seat1 = 58,000, Seat0 = 42,000.
    assert_eq!(m4.public_view().dealer, DuelSeat::Seat1);
    let r0 = m4.request(DuelSeat::Seat0).unwrap();
    let r1 = m4.request(DuelSeat::Seat1).unwrap();
    m4.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::LockHand13 {
            tiles: s0_non_tenpai.to_vec(),
        },
    )
    .unwrap();
    m4.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::LockHand13 {
            tiles: m4_lock.to_vec(),
        },
    )
    .unwrap();
    // Dealer (Seat1) discards first from spare pool (not a wait of Seat0), then Seat0 discards 9s -> Seat1 Rons!
    let d1 = m4.request(DuelSeat::Seat1).unwrap();
    let RequestPrompt::Discrete { actions: acts1 } = &d1.prompt else {
        unreachable!()
    };
    m4.submit(DuelSeat::Seat1, d1.id, acts1[0].clone()).unwrap();
    let d0 = m4.request(DuelSeat::Seat0).unwrap();
    m4.submit(
        DuelSeat::Seat0,
        d0.id,
        DuelAction::Discard {
            tile: t(26, 0),
            riichi: false,
        },
    )
    .unwrap();
    let ron_e4 = m4
        .request(DuelSeat::Seat1)
        .expect("E4 dealer must Ron 9s with 三色通贯");
    m4.submit(DuelSeat::Seat1, ron_e4.id, DuelAction::Ron)
        .unwrap();

    assert!(
        m4.is_finished(),
        "East 4 non-tied win must end match without East 5"
    );
    let (res, _) = m4.try_finish().unwrap();
    assert_eq!(res.hands_played, 4);
    assert_eq!(res.final_scores, [30_000, 70_000]);
    assert_eq!(res.final_scores[0] + res.final_scores[1], 100_000);
    assert_eq!(res.winner, Some(DuelSeat::Seat1));
    assert_eq!(res.end_reason, MatchEndReason::CompletedSchedule);

    // M-3: 34th discard (Seat1's 17th discard) checks Ron BEFORE exhaustive draw!
    // Give Seat0 the M-2 lock (waits 1p/4p) and Seat1 non-tenpai with 1p(0) held back until its 17th discard.
    let mut placed_34th = Vec::new();
    for (i, &tile) in m2_lock.iter().enumerate() {
        placed_34th.push((i, tile));
    }
    for (i, &tile) in s0_non_tenpai.iter().enumerate() {
        placed_34th.push((34 + i, tile));
    }
    placed_34th.push((34 + 13, t(9, 0))); // sole 1p in Seat1 spare pool (held until 34th discard!)
    placed_34th.push((68, t(7, 0))); // indicator 8m
    placed_34th.push((69, t(33, 0)));
    // Park all other copies of 1p and 4p in unused_68 so neither seat touches them in discards 1..33.
    placed_34th.push((70, t(9, 1)));
    placed_34th.push((71, t(9, 2)));
    placed_34th.push((72, t(9, 3)));
    placed_34th.push((73, t(12, 0)));
    placed_34th.push((74, t(12, 1)));
    placed_34th.push((75, t(12, 2)));
    placed_34th.push((76, t(12, 3)));
    let w_34 = build_wall(&placed_34th);
    let mut m34 = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Minefield(MinefieldDuelRules::casual_duo_v1_draft()),
        WallFeed::Fixed(vec![w_34, w_34, w_34, w_34]),
    )
    .unwrap();
    let r0 = m34.request(DuelSeat::Seat0).unwrap();
    let r1 = m34.request(DuelSeat::Seat1).unwrap();
    m34.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::LockHand13 {
            tiles: m2_lock.to_vec(),
        },
    )
    .unwrap();
    m34.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::LockHand13 {
            tiles: s0_non_tenpai.to_vec(),
        },
    )
    .unwrap();
    // Play 33 discards avoiding 1p(0) and 4p(all copies), then on discard #34 Seat1 discards 1p(0)!
    let mut d_count = 0u8;
    while d_count < 33 {
        let seat = if d_count.is_multiple_of(2) {
            DuelSeat::Seat0
        } else {
            DuelSeat::Seat1
        };
        let req = m34.request(seat).unwrap();
        let RequestPrompt::Discrete { actions } = &req.prompt else {
            unreachable!()
        };
        let chosen = actions
            .iter()
            .find(|a| {
                !matches!(
                    a,
                    DuelAction::Discard { tile, .. }
                        if *tile == t(9, 0) || tile.kind().get() == 9 || tile.kind().get() == 12
                )
            })
            .unwrap_or(&actions[0])
            .clone();
        m34.submit(seat, req.id, chosen).unwrap();
        d_count += 1;
    }
    // 34th discard (Seat1's 17th discard): discard 1p(0) -> Seat0 MUST get Ron before draw!
    let req_34 = m34.request(DuelSeat::Seat1).unwrap();
    m34.submit(
        DuelSeat::Seat1,
        req_34.id,
        DuelAction::Discard {
            tile: t(9, 0),
            riichi: false,
        },
    )
    .unwrap();
    let ron_34 = m34
        .request(DuelSeat::Seat0)
        .expect("34th discard must offer Ron before draw");
    assert_eq!(
        ron_34.prompt,
        RequestPrompt::Discrete {
            actions: vec![DuelAction::Ron]
        }
    );
    m34.submit(DuelSeat::Seat0, ron_34.id, DuelAction::Ron)
        .unwrap();
    assert_eq!(m34.public_view().seats[0].score, 62_000);
    assert_eq!(m34.public_view().seats[1].score, 38_000);
}

#[test]
fn minefield_regressions_wall_exhaustion_rollback_and_ruleset_validation() {
    let w_pad = Wall136::ordered().0;

    // 1. Ruleset geometry validation MUST reject invalid build/lock/discard/hand sizes before any slice panic!
    for mutate in [
        (|r: &mut MinefieldDuelRules| r.locked_hand_size = 40) as fn(&mut MinefieldDuelRules),
        |r| r.locked_hand_size = 12,
        |r| r.pool_size = 20,
        |r| r.max_hands = 0,
        |r| r.max_discards_per_seat = 22,
        |r| r.max_discards_per_seat = 0,
        |r| r.dora_indicator_wall_index = 10,
        |r| r.ura_indicator_wall_index = r.dora_indicator_wall_index,
    ] {
        let mut bad = MinefieldDuelRules::casual_duo_v1_draft();
        mutate(&mut bad);
        assert_eq!(
            DuelMatch::open_unfrozen_for_test(
                DuelRuleset::Minefield(bad),
                WallFeed::Fixed(vec![w_pad])
            )
            .err(),
            Some(DuelError::InvalidRuleset)
        );
    }

    // 2. Fixed wall exhaustion on Ron settling hand 0 of 4 MUST roll back completely (zero mutation).
    let s0_hand = [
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
    ];
    let s1_hand = [
        t(0, 1),
        t(2, 1),
        t(4, 2),
        t(6, 1),
        t(8, 1),
        t(12, 1),
        t(13, 1),
        t(15, 1),
        t(17, 1),
        t(18, 1),
        t(20, 1),
        t(22, 1),
        t(25, 1),
    ];
    let mut placed = Vec::new();
    for (i, &tile) in s0_hand.iter().enumerate() {
        placed.push((i, tile));
    }
    for (i, &tile) in s1_hand.iter().enumerate() {
        placed.push((34 + i, tile));
    }
    placed.push((47, t(9, 0))); // Seat1 spare tile 1p -> feeds Seat0's mangan/haneman Ron!
    placed.push((126, t(8, 2))); // dora indicator 9m -> 1m dora (+3 han with riichi + pinfu + ittsu + dora => >= mangan!)
    let w_ron = build_wall(&placed);

    let mut m = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Minefield(MinefieldDuelRules::casual_duo_v1_draft()),
        WallFeed::Fixed(vec![w_ron]), // ONLY 1 wall for a 4-hand match!
    )
    .unwrap();
    let r0 = m.request(DuelSeat::Seat0).unwrap();
    m.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::LockHand13 {
            tiles: s0_hand.to_vec(),
        },
    )
    .unwrap();
    let r1 = m.request(DuelSeat::Seat1).unwrap();
    m.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::LockHand13 {
            tiles: s1_hand.to_vec(),
        },
    )
    .unwrap();
    // Seat0 discards first non-wait spare tile
    let r0 = m.request(DuelSeat::Seat0).unwrap();
    let RequestPrompt::Discrete { actions } = &r0.prompt else {
        unreachable!()
    };
    m.submit(DuelSeat::Seat0, r0.id, actions[0].clone())
        .unwrap();
    // Seat1 discards 1p -> opens Ron prompt for Seat0
    let r1 = m.request(DuelSeat::Seat1).unwrap();
    m.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Discard {
            tile: t(9, 0),
            riichi: false,
        },
    )
    .unwrap();
    let ron_req = m
        .request(DuelSeat::Seat0)
        .expect("Seat0 must have Ron prompt");
    let pv_before = m.public_view();
    let ev_before = m.public_events().to_vec();
    assert_eq!(
        m.submit(DuelSeat::Seat0, ron_req.id, DuelAction::Ron),
        Err(DuelError::WallFeedExhausted)
    );
    assert!(!m.is_finished());
    assert_eq!(
        m.public_view(),
        pv_before,
        "Minefield WallFeedExhausted must not mutate public_view"
    );
    assert_eq!(
        m.public_events(),
        ev_before.as_slice(),
        "Minefield WallFeedExhausted must not emit HandSettled"
    );
    assert_eq!(
        m.request(DuelSeat::Seat0),
        Some(ron_req),
        "Ron request must remain intact after rollback"
    );
}

#[test]
fn h29_h30_m24_minefield_ura_settlement_tenpai_timeout_and_auto_riichi_deposit() {
    let m2_lock = [
        t(0, 0),
        t(1, 0),
        t(2, 0),
        t(18, 0),
        t(19, 0),
        t(20, 0),
        t(24, 0),
        t(25, 0),
        t(26, 0),
        t(10, 0),
        t(11, 0),
        t(4, 1),
        t(4, 2),
    ];
    let s0_non_tenpai = [
        t(0, 1),
        t(2, 1),
        t(5, 0),
        t(7, 1),
        t(8, 0),
        t(13, 1),
        t(15, 0),
        t(17, 0),
        t(21, 0),
        t(23, 0),
        t(27, 0),
        t(29, 0),
        t(31, 0),
    ];
    let mut placed_ura = Vec::new();
    for (i, &tile) in s0_non_tenpai.iter().enumerate() {
        placed_ura.push((i, tile));
    }
    placed_ura.push((13, t(12, 0))); // 4p (2 han without ura -> blocked by mangan threshold)
    placed_ura.push((14, t(9, 0))); // 1p (4 han 30 fu without ura -> passes, +2 ura 5m => Haneman 12,000)
    for (i, &tile) in m2_lock.iter().enumerate() {
        placed_ura.push((34 + i, tile));
    }
    placed_ura.push((68, t(7, 0))); // omote indicator 8m -> 9m (0 dora)
    placed_ura.push((69, t(3, 0))); // ura indicator 4m -> 5m (2 ura dora in m2_lock)
    let w_ura = build_wall(&placed_ura);

    let rules = MinefieldDuelRules::casual_duo_v1_draft();
    let mut m_ura = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Minefield(rules.clone()),
        WallFeed::Fixed(vec![w_ura, w_ura, w_ura, w_ura]),
    )
    .unwrap();
    let r0 = m_ura.request(DuelSeat::Seat0).unwrap();
    let r1 = m_ura.request(DuelSeat::Seat1).unwrap();
    m_ura
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::LockHand13 {
                tiles: s0_non_tenpai.to_vec(),
            },
        )
        .unwrap();
    m_ura
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::LockHand13 {
                tiles: m2_lock.to_vec(),
            },
        )
        .unwrap();
    let d0 = m_ura.request(DuelSeat::Seat0).unwrap();
    m_ura
        .submit(
            DuelSeat::Seat0,
            d0.id,
            DuelAction::Discard {
                tile: t(9, 0),
                riichi: false,
            },
        )
        .unwrap();
    let ron1 = m_ura.request(DuelSeat::Seat1).expect("1p must offer Ron");
    m_ura
        .submit(DuelSeat::Seat1, ron1.id, DuelAction::Ron)
        .unwrap();
    assert_eq!(m_ura.public_view().seats[0].score, 38_000);
    assert_eq!(m_ura.public_view().seats[1].score, 62_000);

    // H30: timeout during Building with allow_noten_lock = false selects a tenpai subset when available.
    let low_non_tenpai = [
        t(0, 0),
        t(2, 0),
        t(4, 1),
        t(6, 0),
        t(8, 0),
        t(9, 0),
        t(11, 0),
        t(13, 1),
        t(15, 0),
        t(17, 0),
        t(18, 0),
        t(20, 0),
        t(22, 1),
    ];
    let high_triplets = [
        t(24, 0),
        t(24, 1),
        t(24, 2),
        t(25, 0),
        t(25, 1),
        t(25, 2),
        t(26, 0),
        t(26, 1),
        t(26, 2),
        t(27, 0),
        t(27, 1),
        t(27, 2),
        t(28, 0),
        t(28, 1),
        t(28, 2),
        t(29, 0),
        t(29, 1),
        t(29, 2),
        t(30, 0),
        t(30, 1),
        t(30, 2),
    ];
    let mut placed_to = Vec::new();
    for (i, &tile) in low_non_tenpai.iter().enumerate() {
        placed_to.push((i, tile));
    }
    for (i, &tile) in high_triplets.iter().enumerate() {
        placed_to.push((13 + i, tile));
    }
    let w_to = build_wall(&placed_to);
    let mut m_to = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Minefield(MinefieldDuelRules {
            allow_noten_lock: false,
            ..rules.clone()
        }),
        WallFeed::Fixed(vec![w_to, w_to, w_to, w_to]),
    )
    .unwrap();
    let r0 = m_to.request(DuelSeat::Seat0).unwrap();
    m_to.timeout(DuelSeat::Seat0, r0.id)
        .expect("timeout with allow_noten_lock=false must pick a tenpai subset instead of wedging");
    match m_to.view(DuelSeat::Seat0).private {
        ModeSeatPrivateView::Minefield { locked_hand, .. } => {
            assert_eq!(locked_hand.len(), 13);
            assert!(
                !arena_lut::duel_value::structural_waits(&locked_hand, &[]).is_empty(),
                "timeout fallback must lock a valid tenpai hand when the pool contains one"
            );
        }
        _ => unreachable!(),
    }

    // M24: auto_riichi_deposit deducts from both seats into kyotaku and awards the pot on Ron.
    let mut m_dep = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Minefield(MinefieldDuelRules {
            auto_riichi_deposit: 1_000,
            ..rules
        }),
        WallFeed::Fixed(vec![w_ura, w_ura, w_ura, w_ura]),
    )
    .unwrap();
    let r0 = m_dep.request(DuelSeat::Seat0).unwrap();
    let r1 = m_dep.request(DuelSeat::Seat1).unwrap();
    m_dep
        .submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::LockHand13 {
                tiles: s0_non_tenpai.to_vec(),
            },
        )
        .unwrap();
    m_dep
        .submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::LockHand13 {
                tiles: m2_lock.to_vec(),
            },
        )
        .unwrap();
    assert_eq!(m_dep.public_view().kyotaku, 2);
    assert_eq!(m_dep.public_view().seats[0].score, 49_000);
    assert_eq!(m_dep.public_view().seats[1].score, 49_000);
    let d0 = m_dep.request(DuelSeat::Seat0).unwrap();
    m_dep
        .submit(
            DuelSeat::Seat0,
            d0.id,
            DuelAction::Discard {
                tile: t(9, 0),
                riichi: false,
            },
        )
        .unwrap();
    let ron1 = m_dep.request(DuelSeat::Seat1).unwrap();
    m_dep
        .submit(DuelSeat::Seat1, ron1.id, DuelAction::Ron)
        .unwrap();
    assert_eq!(m_dep.public_view().kyotaku, 0);
    assert_eq!(m_dep.public_view().seats[0].score, 37_000);
    assert_eq!(m_dep.public_view().seats[1].score, 63_000);
}
