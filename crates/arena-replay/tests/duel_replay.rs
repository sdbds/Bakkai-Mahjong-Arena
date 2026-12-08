//! Cross-crate integration tests for separated duel audit archiving and public replay
//! across R (ordinary two-player Riichi), M (Minefield), and T (Ten).

use arena_engine::duel::{
    AuditEvent, DuelAction, DuelMatch, DuelPreset, DuelRuleset, DuelSeat, MinefieldDuelRules,
    ModeSeatPrivateView, RequestPrompt, RiichiDuelRules, TenDuelRules, Wall136, WallFeed,
};
use arena_lut::{Tile136, TileKind};
use arena_replay::duel::{
    DUEL_AUDIT_FORMAT, DUEL_PUBLIC_FORMAT, ReplayError, audit_record_to_canonical_bytes,
    parse_audit_record_json, parse_public_record_json, public_prefix_canonical_bytes,
    public_record_to_canonical_bytes, public_replay, replay_audit, seal,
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

fn play_riichi_to_end(
    mut m: DuelMatch,
) -> (
    arena_engine::duel::DuelResult,
    arena_engine::duel::AuditTrail,
) {
    while !m.is_finished() {
        for seat in DuelSeat::ALL {
            if let Some(req) = m.request(seat) {
                let RequestPrompt::Discrete { actions } = &req.prompt else {
                    unreachable!()
                };
                let act = if actions.contains(&DuelAction::Tsumo) {
                    DuelAction::Tsumo
                } else if actions.contains(&DuelAction::Ron) {
                    DuelAction::Ron
                } else if actions.contains(&DuelAction::Pass) {
                    DuelAction::Pass
                } else if let ModeSeatPrivateView::Riichi {
                    just_drawn: Some(jd),
                    ..
                } = m.view(seat).private
                {
                    let td = DuelAction::Discard {
                        tile: jd,
                        riichi: false,
                    };
                    if actions.contains(&td) {
                        td
                    } else {
                        actions[0].clone()
                    }
                } else {
                    actions[0].clone()
                };
                m.submit(seat, req.id, act).expect("legal R action");
                break;
            }
        }
    }
    m.try_finish().expect("finish R match")
}

#[test]
fn riichi_public_replay_distinguishes_announced_and_completed_ankan() {
    use arena_engine::duel::PublicEvent;
    use serde_json::{json, to_value};

    for (kind, response) in [
        (0, DuelAction::Ron),
        (8, DuelAction::Ron),
        (0, DuelAction::Pass),
    ] {
        // The dealer holds the quad; the opponent has Kokushi waiting only on that kind.
        let mut placed: Vec<_> = (0..4)
            .map(|copy| (usize::from(copy), t(kind, copy)))
            .collect();
        let terminals = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
        let hand = terminals
            .into_iter()
            .filter(|&k| k != kind)
            .map(|k| t(k, 0));
        placed.extend((13..26).zip(hand.chain([t(33, 1)])));
        let mut game = DuelMatch::open(
            DuelPreset::BakkaiRiichiDuelR1,
            WallFeed::Fixed(vec![build_wall(&placed)]),
        )
        .unwrap();

        let id = game.request(DuelSeat::Seat0).unwrap().id;
        game.submit(DuelSeat::Seat0, id, DuelAction::Ankan { kind: tk(kind) })
            .unwrap();
        let declaration = json!({"seat": "Seat0", "kind": kind});
        let event = json!({"AnkanDeclared": declaration});
        assert_eq!(
            to_value(&game.public_events()[1..]).unwrap(),
            json!([event])
        );
        for view in [game.public_view(), game.view(DuelSeat::Seat1).public] {
            let mode = &to_value(view.mode).unwrap()["Riichi"];
            assert_eq!(mode["pending_ankan"], declaration);
            assert_eq!(mode["kan_count"], 0);
            assert_eq!(mode["dora_indicators"].as_array().unwrap().len(), 1);
            assert!(view.seats[0].melds.is_empty());
        }

        let id = game.request(DuelSeat::Seat1).unwrap().id;
        let robbed = response == DuelAction::Ron;
        game.submit(DuelSeat::Seat1, id, response).unwrap();
        assert!(to_value(game.public_view().mode).unwrap()["Riichi"]["pending_ankan"].is_null());
        if robbed {
            let (_, trail) = game.try_finish().expect("Kokushi busts the dealer");
            let public = public_replay(&seal(trail).unwrap()).unwrap();
            assert_eq!(to_value(&public.events[1]).unwrap(), event);
            assert!(matches!(
                &public.events[2..],
                [
                    PublicEvent::HandSettled { .. },
                    PublicEvent::MatchFinished { .. }
                ]
            ));
        } else {
            assert!(matches!(
                &game.public_events()[2..],
                [
                    PublicEvent::MeldDeclared { .. },
                    PublicEvent::DoraRevealed { .. }
                ]
            ));
        }
    }
}

#[test]
fn riichi_seal_replay_public_prefix_invariance_and_tamper_rejection() {
    // 1. Frozen public R1 match -> seal -> replay_audit -> public_replay -> JSON roundtrip.
    let m = DuelMatch::open(
        DuelPreset::BakkaiRiichiDuelR1,
        WallFeed::Seeded(0x1337_CAFE),
    )
    .expect("open frozen R1");
    let (res, trail) = play_riichi_to_end(m);
    let audit = seal(trail).expect("seal R1 audit");
    assert_eq!(audit.format, DUEL_AUDIT_FORMAT);
    let replayed = replay_audit(&audit).expect("replay R1 audit");
    assert_eq!(replayed, res);

    let pub_rec = public_replay(&audit).expect("build R1 public replay");
    assert_eq!(pub_rec.header.format, DUEL_PUBLIC_FORMAT);
    assert_ne!(audit.format, pub_rec.header.format);
    assert_eq!(pub_rec.settlement, res);

    // JSON round-trip via strict arena_json::parse & canonical_bytes
    let audit_bytes = audit_record_to_canonical_bytes(&audit).expect("audit canonical bytes");
    let audit_str = std::str::from_utf8(&audit_bytes).unwrap();
    let parsed_audit = parse_audit_record_json(audit_str).expect("parse audit json");
    assert_eq!(parsed_audit, audit);

    let pub_bytes = public_record_to_canonical_bytes(&pub_rec).expect("public canonical bytes");
    let pub_str = std::str::from_utf8(&pub_bytes).unwrap();
    let parsed_pub = parse_public_record_json(pub_str).expect("parse public json");
    assert_eq!(parsed_pub, pub_rec);
    // Public replay must NEVER contain walls, request tokens, or audit format tags!
    assert!(!pub_str.contains("\"walls\""));
    assert!(!pub_str.contains("\"request_id\""));
    assert!(!pub_str.contains(DUEL_AUDIT_FORMAT));

    // 2. Prefix byte-for-byte invariance under hidden-tile swap in R:
    // Swap an unrevealed tile in Seat1's initial hand (idx 13) with a sealed wall tile (idx 95).
    // Play until both have same first public events (HandStarted + Seat0's first discard):
    // public_prefix_canonical_bytes for first 2 events MUST be byte-for-byte identical!
    let w_a = audit.walls[0].0;
    let mut w_b = w_a;
    w_b.swap(13, 95);
    let mut walls_a: Vec<[Tile136; 136]> = audit.walls.iter().map(|w| w.0).collect();
    let mut walls_b = walls_a.clone();
    walls_b[0] = w_b;
    // Append spare walls in case swapped match has extra renchan
    for s in 1u8..6 {
        let mut extra = Wall136::ordered().0;
        extra.rotate_left(s as usize);
        walls_a.push(extra);
        walls_b.push(extra);
    }
    let (_, trail_a) = play_riichi_to_end(
        DuelMatch::open(DuelPreset::BakkaiRiichiDuelR1, WallFeed::Fixed(walls_a)).unwrap(),
    );
    let (_, trail_b) = play_riichi_to_end(
        DuelMatch::open(DuelPreset::BakkaiRiichiDuelR1, WallFeed::Fixed(walls_b)).unwrap(),
    );
    let pub_a = public_replay(&seal(trail_a).unwrap()).unwrap();
    let pub_b = public_replay(&seal(trail_b).unwrap()).unwrap();
    assert_eq!(
        public_prefix_canonical_bytes(&pub_a, 2).unwrap(),
        public_prefix_canonical_bytes(&pub_b, 2).unwrap(),
        "public replay prefix bytes must match before any differing public fact occurs"
    );

    // 3. Tamper rejection negative cases!
    // (a) Format mismatch
    let mut bad_fmt = audit.clone();
    bad_fmt.format = "bakkai.duel.audit.v999".to_string();
    assert!(matches!(
        replay_audit(&bad_fmt),
        Err(ReplayError::FormatMismatch { .. })
    ));

    // (b) Rule hash mismatch
    let mut bad_hash = audit.clone();
    bad_hash.rule_hash = "0".repeat(64);
    assert_eq!(replay_audit(&bad_hash), Err(ReplayError::RuleHashMismatch));

    // (c) Truncated walls
    let mut trunc_walls = audit.clone();
    trunc_walls.walls.pop();
    assert!(replay_audit(&trunc_walls).is_err());

    // (d) Extra unused trailing wall
    let mut extra_wall = audit.clone();
    extra_wall.walls.push(Wall136::ordered());
    assert!(matches!(
        replay_audit(&extra_wall),
        Err(ReplayError::UnusedTrailingWalls { .. })
    ));

    // (e) Reordered causal actions
    let mut reordered = audit.clone();
    if reordered.events.len() >= 2 {
        reordered.events.swap(0, 1);
        assert!(replay_audit(&reordered).is_err());
    }

    // (f) Incomplete (truncated events)
    let mut incomplete = audit.clone();
    incomplete.events.pop();
    assert_eq!(replay_audit(&incomplete), Err(ReplayError::IncompleteMatch));

    // (g) Trailing extra event after finish
    let mut trailing = audit.clone();
    trailing
        .events
        .push(AuditEvent::AdvanceActiveMs { delta_ms: 100 });
    assert_eq!(replay_audit(&trailing), Err(ReplayError::TrailingEvents));

    // (h) Tampered settlement scores
    let mut tampered = audit.clone();
    tampered.settlement.final_scores[0] += 100;
    assert_eq!(
        replay_audit(&tampered),
        Err(ReplayError::SettlementMismatch)
    );

    // (i) Duplicate JSON keys rejected
    let dup_json = r#"{"format":"bakkai.duel.audit.v1","format":"bakkai.duel.audit.v1"}"#;
    assert!(parse_audit_record_json(dup_json).is_err());
}

#[test]
fn minefield_and_ten_cross_crate_replay_and_hidden_prefix_invariance() {
    // 1. Minefield (unfrozen test entry): swap Seat1's hidden locked hand vs Seat1's hidden spare pool.
    let s0_sc = [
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
    let s1_sc = [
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
    let mut p = Vec::new();
    for (i, &tile) in s0_sc.iter().enumerate() {
        p.push((i, tile));
    }
    for (i, &tile) in s1_sc.iter().enumerate() {
        p.push((34 + i, tile));
    }
    let w_a = build_wall(&p);
    let mut w_b = w_a;
    w_b.swap(34, 60); // swap Seat1's hidden locked tile with Seat1's hidden spare tile!

    let run_minefield = |w0: [Tile136; 136]| {
        let mut m = DuelMatch::open_unfrozen_for_test(
            DuelRuleset::Minefield(MinefieldDuelRules::casual_duo_v1_draft()),
            WallFeed::Fixed(vec![w0, w_a, w_a, w_a]),
        )
        .unwrap();
        while !m.is_finished() {
            for seat in DuelSeat::ALL {
                if let Some(req) = m.request(seat) {
                    let act = match &req.prompt {
                        RequestPrompt::BuildHand13 { pool } => {
                            if seat == DuelSeat::Seat0 {
                                DuelAction::LockHand13 {
                                    tiles: s0_sc.to_vec(),
                                }
                            } else {
                                DuelAction::LockHand13 {
                                    tiles: pool[..13].to_vec(),
                                }
                            }
                        }
                        RequestPrompt::Discrete { actions } => actions[0].clone(),
                        _ => unreachable!(),
                    };
                    m.submit(seat, req.id, act).unwrap();
                    break;
                }
            }
        }
        let (_, trail) = m.try_finish().unwrap();
        let audit = seal(trail).unwrap();
        replay_audit(&audit).unwrap();
        public_replay(&audit).unwrap()
    };

    let pub_m_a = run_minefield(w_a);
    let pub_m_b = run_minefield(w_b);
    // First 4 public events: HandStarted + SeatLockedHand(Seat0) + SeatLockedHand(Seat1) + Seat0's 1st Discard.
    // Swapping Seat1's hidden 13+21 tiles must produce BYTE-FOR-BYTE identical public prefix!
    assert_eq!(
        public_prefix_canonical_bytes(&pub_m_a, 4).unwrap(),
        public_prefix_canonical_bytes(&pub_m_b, 4).unwrap(),
        "Minefield hidden 13+21 swap must not alter public replay prefix before Seat1 discards"
    );

    // 2. Ten (unfrozen test entry): swap future 5 draws (hidden before attacker draws) + clock replay!
    let h_1p4p = [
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
    let h_fill = [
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
    ];
    let mut pt = Vec::new();
    for (i, &tile) in h_1p4p.iter().enumerate() {
        pt.push((i, tile));
    }
    for (i, &tile) in h_fill.iter().enumerate() {
        pt.push((13 + i, tile));
    }
    pt.push((26, t(29, 0))); // declaration discard
    pt.push((27, t(30, 0)));
    pt.push((28, t(31, 0)));
    let wt_a = build_wall(&pt);
    let mut wt_b = wt_a;
    wt_b.swap(27, 32); // swap future draw #1 with future draw #6 (hidden before draws happen!)

    let run_ten = |wt: [Tile136; 136]| {
        let mut m = DuelMatch::open_unfrozen_for_test(
            DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
            WallFeed::Fixed(vec![wt]),
        )
        .unwrap();
        m.advance_active_ms(479_000).unwrap();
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
        m.advance_active_ms(1_000).unwrap();
        let r1 = m.request(DuelSeat::Seat1).unwrap();
        m.submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Guess {
                kinds: [tk(9), tk(1)],
            },
        )
        .unwrap();
        let (_, trail) = m.try_finish().unwrap();
        let audit = seal(trail).unwrap();
        replay_audit(&audit).unwrap();
        public_replay(&audit).unwrap()
    };

    let pub_t_a = run_ten(wt_a);
    let pub_t_b = run_ten(wt_b);
    assert_eq!(
        public_prefix_canonical_bytes(&pub_t_a, pub_t_a.events.len()).unwrap(),
        public_prefix_canonical_bytes(&pub_t_b, pub_t_b.events.len()).unwrap(),
        "Ten hidden future-draw swap must yield byte-identical public replay when defender guesses right"
    );

    // Confirm public ruleset default check for R1 vs unfrozen M/T
    assert!(
        DuelRuleset::Riichi(RiichiDuelRules::r1_default()).preset_id()
            == DuelPreset::BakkaiRiichiDuelR1.id()
    );

    // 3. Mode T multi-hand inter-hand settlement replay + AdvanceSettlement causal tampering!
    let mut m_t2 = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![wt_a, wt_a]),
    )
    .unwrap();
    m_t2.advance_active_ms(479_000).unwrap();
    let r0 = m_t2.request(DuelSeat::Seat0).unwrap();
    m_t2.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Declare {
            discard: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r1 = m_t2.request(DuelSeat::Seat1).unwrap();
    m_t2.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Guess {
            kinds: [tk(9), tk(1)],
        },
    )
    .unwrap();
    assert!(m_t2.is_in_settlement());
    // 1s during inter-hand settlement is ignored; does NOT push active clock to 480,000!
    m_t2.advance_active_ms(1_000).unwrap();
    assert_eq!(m_t2.active_elapsed_ms(), 479_000);
    m_t2.advance_settlement().unwrap();
    // Hand 1 (dealer Seat1): 1s active play reaches 480,000 -> finishes hand 1 and ends match!
    m_t2.advance_active_ms(1_000).unwrap();
    let r1 = m_t2.request(DuelSeat::Seat1).unwrap();
    m_t2.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Declare {
            discard: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r0 = m_t2.request(DuelSeat::Seat0).unwrap();
    m_t2.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Guess {
            kinds: [tk(9), tk(1)],
        },
    )
    .unwrap();
    let (res_t2, trail_t2) = m_t2.try_finish().unwrap();
    assert_eq!(res_t2.hands_played, 2);
    let audit_t2 = seal(trail_t2).unwrap();
    assert_eq!(replay_audit(&audit_t2).unwrap(), res_t2);

    // 4. Crafted Minefield AuditRecord with oversized locked_hand_size (40 > 34) + Timeout
    //    MUST return Err(ReplayError::Engine(DuelError::InvalidRuleset)) without panicking!
    let mut bad_m_rules = MinefieldDuelRules::casual_duo_v1_draft();
    bad_m_rules.locked_hand_size = 40;
    let bad_ruleset = DuelRuleset::Minefield(bad_m_rules);
    let bad_hash = arena_rules::duel_identity::duel_rule_hash(&bad_ruleset).unwrap();
    let crafted_audit = arena_replay::duel::AuditRecord {
        format: arena_replay::duel::DUEL_AUDIT_FORMAT.to_string(),
        preset_id: bad_ruleset.preset_id().to_string(),
        rule_hash: bad_hash,
        ruleset: bad_ruleset,
        initial_dealer: DuelSeat::Seat0,
        walls: vec![Wall136::ordered()],
        events: vec![AuditEvent::Timeout {
            seat: DuelSeat::Seat0,
            request_id: arena_engine::duel::RequestId {
                seat: DuelSeat::Seat0,
                seq: 1,
            },
        }],
        settlement: res_t2,
    };
    assert_eq!(
        replay_audit(&crafted_audit),
        Err(ReplayError::Engine(
            arena_engine::duel::DuelError::InvalidRuleset
        ))
    );
}

#[test]
fn ten_inter_hand_settlement_replay_and_minefield_crafted_ruleset_rejected_without_panic() {
    // 1. Multi-hand Ten audit replay with inter-hand AdvanceSettlement + settlement clock pause!
    let h_1p4p = [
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
    let h_fill = [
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
    ];
    let mut pt = Vec::new();
    for (i, &tile) in h_1p4p.iter().enumerate() {
        pt.push((i, tile));
    }
    for (i, &tile) in h_fill.iter().enumerate() {
        pt.push((13 + i, tile));
    }
    pt.push((26, t(29, 0)));
    let wt = build_wall(&pt);

    let mut m = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Ten(TenDuelRules::east_west_2025_03_v1_draft()),
        WallFeed::Fixed(vec![wt, wt]),
    )
    .unwrap();
    // Hand 0 at 7:59 -> ends -> inter-hand settlement pauses 1s -> Hand 1 hits 8:00 -> ends match!
    m.advance_active_ms(479_000).unwrap();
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
    let r1 = m.request(DuelSeat::Seat1).unwrap();
    m.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Guess {
            kinds: [tk(9), tk(1)],
        },
    )
    .unwrap();
    assert!(m.is_in_settlement());
    m.advance_active_ms(1_000).unwrap(); // settlement screen: MUST NOT advance active clock!
    assert_eq!(m.active_elapsed_ms(), 479_000);
    m.advance_settlement().unwrap();
    assert!(!m.is_in_settlement());

    // Hand 1 (dealer Seat1): advance 1_000 ms during active play -> hits 480_000 -> finishes match!
    m.advance_active_ms(1_000).unwrap();
    let r1 = m.request(DuelSeat::Seat1).unwrap();
    m.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Declare {
            discard: t(29, 0),
            riichi: false,
        },
    )
    .unwrap();
    let r0 = m.request(DuelSeat::Seat0).unwrap();
    m.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Guess {
            kinds: [tk(9), tk(1)],
        },
    )
    .unwrap();
    let (res, trail) = m.try_finish().unwrap();
    assert_eq!(res.hands_played, 2);
    let audit = seal(trail).unwrap();
    assert_eq!(replay_audit(&audit).unwrap(), res);

    // Causal tamper test: moving the 1s settlement clock advance AFTER AdvanceSettlement
    // would make Hand 1 finish at 481_000 (same winner), OR moving it BEFORE Hand 0's Guess
    // causes Hand 0 to end the match immediately at 8:00 -> TrailingEvents error!
    let settle_pos = audit
        .events
        .iter()
        .position(|e| matches!(e, AuditEvent::AdvanceSettlement))
        .expect("AdvanceSettlement recorded");
    let mut swapped = audit.clone();
    swapped.events.swap(settle_pos - 2, settle_pos - 1); // move settlement 1s BEFORE Hand 0's Guess!
    assert_eq!(replay_audit(&swapped), Err(ReplayError::TrailingEvents));

    // 2. Crafted Minefield AuditRecord with valid rule_hash but invalid locked_hand_size / pool_size
    // MUST return Err(ReplayError::Engine(InvalidRuleset)) and NEVER panic on Timeout slice!
    for mutate in [
        Box::new(|r: &mut MinefieldDuelRules| r.locked_hand_size = 40)
            as Box<dyn Fn(&mut MinefieldDuelRules)>,
        Box::new(|r: &mut MinefieldDuelRules| r.pool_size = 20),
        Box::new(|r: &mut MinefieldDuelRules| r.max_discards_per_seat = 25),
        Box::new(|r: &mut MinefieldDuelRules| r.max_hands = 0),
    ] {
        let mut bad_rules = MinefieldDuelRules::casual_duo_v1_draft();
        mutate(&mut bad_rules);
        let ruleset = DuelRuleset::Minefield(bad_rules);
        let valid_hash = arena_rules::duel_identity::duel_rule_hash(&ruleset).unwrap();
        let crafted = arena_replay::duel::AuditRecord {
            format: DUEL_AUDIT_FORMAT.to_string(),
            preset_id: ruleset.preset_id().to_string(),
            rule_hash: valid_hash,
            ruleset,
            initial_dealer: DuelSeat::Seat0,
            walls: vec![Wall136::ordered()],
            events: vec![AuditEvent::Timeout {
                seat: DuelSeat::Seat0,
                request_id: arena_engine::duel::RequestId {
                    seat: DuelSeat::Seat0,
                    seq: 1,
                },
            }],
            settlement: res.clone(),
        };
        assert_eq!(
            replay_audit(&crafted),
            Err(ReplayError::Engine(
                arena_engine::duel::DuelError::InvalidRuleset
            )),
            "crafted Minefield ruleset must fail cleanly without panicking"
        );
    }
}
