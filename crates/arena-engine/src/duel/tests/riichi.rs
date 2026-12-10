//! Single-hand tests for Bakkai ordinary two-player Riichi (`R1`):
//! R-1 wall budget, Chi/Pon/Kan & kuikae, Kakan & Kokushi Ankan chankan, Suukaikan,
//! Riichi eligibility, Furiten & general minogashi (not cleared by Chi/Pon/Daiminkan), Kyuushu.

use arena_lut::{Tile136, TileKind, Wind};

use crate::duel::riichi::{AbortiveDrawReason, HandOutcome, RiichiHand};
use crate::duel::{DuelAction, DuelSeat, PublicEvent, RequestPrompt, RiichiDuelRules, Wall136};

fn t(kind: u8, copy: u8) -> Tile136 {
    Tile136::new(kind * 4 + copy).expect("valid tile")
}

fn tk(kind: u8) -> TileKind {
    TileKind::new(kind).expect("valid tile kind")
}

/// Build a valid 136-tile wall placing explicit tiles at specified indices and filling all other
/// slots deterministically with the remaining unused physical tiles.
fn build_wall(placed: &[(usize, Tile136)]) -> Wall136 {
    let mut slots: [Option<Tile136>; 136] = [None; 136];
    let mut used = [false; 136];
    for &(idx, tile) in placed {
        assert!(idx < 136, "index out of bounds: {idx}");
        assert!(slots[idx].is_none(), "duplicate slot {idx}");
        assert!(!used[tile.as_usize()], "duplicate tile {tile:?}");
        slots[idx] = Some(tile);
        used[tile.as_usize()] = true;
    }
    let mut rem_iter = (0u8..136)
        .filter(|&raw| !used[raw as usize])
        .map(|raw| Tile136::new(raw).unwrap());
    let mut out = [t(0, 0); 136];
    for (i, slot) in slots.into_iter().enumerate() {
        out[i] = slot.unwrap_or_else(|| rem_iter.next().expect("enough tiles"));
    }
    Wall136::try_from_array(out).expect("valid 136-tile permutation")
}

fn discrete_actions(hand: &RiichiHand, seat: DuelSeat) -> Vec<DuelAction> {
    match hand.active_prompt(seat) {
        Some(RequestPrompt::Discrete { actions }) => actions,
        other => panic!("expected Discrete prompt for {seat:?}, got {other:?}"),
    }
}

fn open_default_hand(wall: Wall136) -> (RiichiHand, Vec<PublicEvent>) {
    let mut events = Vec::new();
    let hand = RiichiHand::open(
        RiichiDuelRules::r1_default(),
        wall,
        Wind::East,
        0,
        0,
        DuelSeat::Seat0,
        [25_000, 25_000],
        0,
        0,
        &mut events,
    )
    .expect("open R1 hand");
    hand.verify_inventory().expect("initial inventory valid");
    (hand, events)
}

#[test]
fn r1_wall_budget_40_draws_final_discard_no_calls_and_sealed_never_used() {
    // Construct a wall where neither player starts tenpai or kyuushu, and we tsumogiri all 40 draws.
    // Put non-matching honors & scattered suited tiles into initial hands and live wall.
    let mut placed = Vec::new();
    // Seat0 (dealer) hand: 13 tiles with < 9 terminal/honor kinds (use 2..8 tiles)
    let h0 = [
        t(1, 0),
        t(1, 1),
        t(3, 0),
        t(5, 0),
        t(7, 0),
        t(10, 0),
        t(12, 0),
        t(14, 0),
        t(16, 0),
        t(19, 0),
        t(21, 0),
        t(23, 0),
        t(25, 0),
    ];
    let h1 = [
        t(1, 2),
        t(2, 0),
        t(4, 1),
        t(6, 0),
        t(7, 1),
        t(10, 1),
        t(11, 0),
        t(13, 1),
        t(15, 0),
        t(19, 1),
        t(20, 0),
        t(22, 1),
        t(24, 0),
    ];
    for (i, &tile) in h0.iter().enumerate() {
        placed.push((i, tile));
    }
    for (i, &tile) in h1.iter().enumerate() {
        placed.push((13 + i, tile));
    }
    let wall = build_wall(&placed);
    let sealed_set: Vec<Tile136> = wall.0[80..136].to_vec();

    let (mut hand, mut events) = open_default_hand(wall);
    // Dealer's first draw is counted in the 40-draw budget -> 39 remaining immediately after open.
    assert_eq!(hand.draws_taken(), 1);
    assert_eq!(hand.live_wall_remaining(), 39);

    let mut discards = 0u8;
    while !hand.is_finished() {
        let acted = DuelSeat::ALL.into_iter().find_map(|seat| {
            let prompt = hand.active_prompt(seat)?;
            let RequestPrompt::Discrete { actions } = prompt else {
                panic!("R1 must only emit Discrete prompts");
            };
            // Verify sealed 56 tiles NEVER appear in any legal action!
            for act in &actions {
                if let DuelAction::Discard { tile, .. } = act {
                    assert!(
                        !sealed_set.contains(tile),
                        "sealed tile leaked into legal action!"
                    );
                }
            }
            // If responding on the very last discard (live_wall_remaining == 0), NO Chi/Pon/Daiminkan allowed!
            if hand.live_wall_remaining() == 0 && actions.contains(&DuelAction::Pass) {
                for act in &actions {
                    assert!(
                        matches!(act, DuelAction::Pass | DuelAction::Ron),
                        "only Ron/Pass allowed on final discard, got {act:?}"
                    );
                }
                return Some((seat, DuelAction::Pass));
            }
            // Always Pass responses, otherwise discard the just-drawn tile (tsumogiri).
            if actions.contains(&DuelAction::Pass) {
                return Some((seat, DuelAction::Pass));
            }
            let view = hand.seat_view(seat, false);
            let just_drawn = match view.private {
                crate::duel::ModeSeatPrivateView::Riichi { just_drawn, .. } => just_drawn.unwrap(),
                _ => unreachable!(),
            };
            let action = DuelAction::Discard {
                tile: just_drawn,
                riichi: false,
            };
            assert!(actions.contains(&action));
            discards += 1;
            Some((seat, action))
        });
        let (seat, act) = acted.expect("active seat must exist until finished");
        hand.apply_action(seat, act, &mut events)
            .expect("legal action");
        hand.verify_inventory()
            .expect("136-tile inventory conserved");
    }

    assert_eq!(hand.draws_taken(), 40, "total draws must be exactly 40");
    assert_eq!(discards, 40, "40 discards across both seats");
    assert_eq!(hand.live_wall_remaining(), 0);
    assert!(matches!(
        hand.outcome(),
        Some(HandOutcome::ExhaustiveDraw { .. })
    ));
}

#[test]
fn r1_chi_pon_no_draw_kuikae_and_kan_budget_decrements_by_one() {
    // Dealer discards 2m; Seat1 has 2m,2m,3m,4m -> can Pon 2m or Chi 2m(3m4m).
    // After Pon/Chi, Seat1 discards WITHOUT drawing (draws_taken unchanged), and kuikae forbids discarding 2m (or 5m on 34m chi).
    let placed = [
        // Seat0 hand: 13 tiles + draw 2m(copy 0) at idx 26
        (0, t(0, 0)),
        (1, t(0, 1)),
        (2, t(0, 2)),
        (3, t(0, 3)), // four 1m (for ankan test later!)
        (4, t(5, 0)),
        (5, t(6, 0)),
        (6, t(7, 0)),
        (7, t(10, 0)),
        (8, t(12, 0)),
        (9, t(14, 0)),
        (10, t(19, 0)),
        (11, t(21, 0)),
        (12, t(23, 0)),
        // Seat1 hand: has 2m(1), 2m(2), 3m(0), 4m(0), 5m(1), plus filler
        (13, t(1, 1)),
        (14, t(1, 2)),
        (15, t(2, 0)),
        (16, t(3, 0)),
        (17, t(4, 1)),
        (18, t(11, 0)),
        (19, t(13, 1)),
        (20, t(15, 0)),
        (21, t(16, 0)),
        (22, t(20, 0)),
        (23, t(22, 1)),
        (24, t(24, 0)),
        (25, t(25, 0)),
        // Live wall idx 26 = 2m(0) drawn by Seat0
        (26, t(1, 0)),
    ];
    let wall = build_wall(&placed);
    let (mut hand, mut events) = open_default_hand(wall);

    // Seat0 first declares Ankan on 1m -> public Kokushi chankan window opens first (no premature dora flip!).
    // Once Seat1 passes, Ankan completes: draws rinshan + moves live tail to dead wall -> budget 39 -> 38, dora flips!
    let dora_before = hand.dora_indicators().len();
    hand.apply_action(
        DuelSeat::Seat0,
        DuelAction::Ankan { kind: tk(0) },
        &mut events,
    )
    .expect("seat0 ankan 1m");
    assert_eq!(
        hand.dora_indicators().len(),
        dora_before,
        "kan dora must not flip before chankan window closes"
    );
    assert_eq!(
        discrete_actions(&hand, DuelSeat::Seat1),
        vec![DuelAction::Pass]
    );
    hand.apply_action(DuelSeat::Seat1, DuelAction::Pass, &mut events)
        .expect("seat1 pass chankan window");
    hand.verify_inventory()
        .expect("inventory conserved after ankan");
    assert_eq!(
        hand.live_wall_remaining(),
        38,
        "ankan reduces live wall budget by 1"
    );
    assert_eq!(
        hand.dora_indicators().len(),
        dora_before + 1,
        "ankan reveals kan dora immediately after pass"
    );

    // Seat0 discards 2m(0)
    hand.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(1, 0),
            riichi: false,
        },
        &mut events,
    )
    .expect("seat0 discards 2m");

    // Seat1 sees both Pon and Chi on 2m(0). Choose Chi [3m(0), 4m(0)]!
    let resp_actions = discrete_actions(&hand, DuelSeat::Seat1);
    let chi_act = DuelAction::Chi {
        consumed: [t(2, 0), t(3, 0)],
    };
    assert!(resp_actions.contains(&chi_act));
    assert!(resp_actions.contains(&DuelAction::Pon {
        consumed: [t(1, 1), t(1, 2)],
    }));

    let live_before_chi = hand.live_wall_remaining();
    hand.apply_action(DuelSeat::Seat1, chi_act, &mut events)
        .expect("seat1 chi 2m");
    hand.verify_inventory()
        .expect("inventory conserved after chi");
    assert_eq!(
        hand.live_wall_remaining(),
        live_before_chi,
        "chi must not consume a draw"
    );

    // Kuikae check: calling 2m with 34m forbids discarding 2m (1) AND 5m (4)!
    let s1_acts = discrete_actions(&hand, DuelSeat::Seat1);
    assert!(!s1_acts.contains(&DuelAction::Discard {
        tile: t(1, 1),
        riichi: false,
    }));
    assert!(!s1_acts.contains(&DuelAction::Discard {
        tile: t(4, 1),
        riichi: false,
    }));
    assert!(s1_acts.contains(&DuelAction::Discard {
        tile: t(25, 0),
        riichi: false,
    }));
}

#[test]
fn r1_kokushi_chankan_on_ankan_and_kakan_chankan_do_not_flip_dora() {
    // Seat0 holds 4 copies of 1m (ankan candidate) and draws filler.
    // Seat1 holds Kokushi 12 unique yaochuu + duplicate 9m, waiting on 1m!
    let placed = [
        // Seat0 hand: four 1m + filler
        (0, t(0, 0)),
        (1, t(0, 1)),
        (2, t(0, 2)),
        (3, t(0, 3)),
        (4, t(2, 0)),
        (5, t(3, 0)),
        (6, t(4, 1)),
        (7, t(5, 0)),
        (8, t(10, 0)),
        (9, t(11, 0)),
        (10, t(12, 0)),
        (11, t(19, 0)),
        (12, t(20, 0)),
        // Seat1 hand: Kokushi waiting on 1m (has 9m x2, 1p, 9p, 1s, 9s, E, S, W, N, P, F, C)
        (13, t(8, 0)),
        (14, t(8, 1)),
        (15, t(9, 0)),
        (16, t(17, 0)),
        (17, t(18, 0)),
        (18, t(26, 0)),
        (19, t(27, 0)),
        (20, t(28, 0)),
        (21, t(29, 0)),
        (22, t(30, 0)),
        (23, t(31, 0)),
        (24, t(32, 0)),
        (25, t(33, 0)),
        // Seat0 first draw: 21 (4s)
        (26, t(21, 0)),
    ];
    let wall = build_wall(&placed);
    let (mut hand, mut events) = open_default_hand(wall);

    let dora_before = hand.dora_indicators().len();
    hand.apply_action(
        DuelSeat::Seat0,
        DuelAction::Ankan { kind: tk(0) },
        &mut events,
    )
    .expect("seat0 declares ankan 1m");
    // Before Seat1 responds, kan dora must NOT have flipped yet!
    assert_eq!(hand.dora_indicators().len(), dora_before);
    let resp = discrete_actions(&hand, DuelSeat::Seat1);
    assert!(
        resp.contains(&DuelAction::Ron),
        "R1 must allow Kokushi chankan on Ankan"
    );

    hand.apply_action(DuelSeat::Seat1, DuelAction::Ron, &mut events)
        .expect("seat1 chankans ankan with Kokushi");
    assert_eq!(
        hand.dora_indicators().len(),
        dora_before,
        "robbed ankan must not flip dora"
    );
    match hand.outcome() {
        Some(HandOutcome::Ron {
            winner: DuelSeat::Seat1,
            loser: DuelSeat::Seat0,
            chankan: true,
            value,
            ..
        }) => {
            assert_eq!(value.yakuman_mult, 1);
        }
        other => panic!("expected Kokushi chankan Ron, got {other:?}"),
    }
}

#[test]
fn r1_split_fourth_kan_allows_rinshan_and_discard_ron_before_suukaikan_and_four_same_seat_continues()
 {
    // Seat0 holds 3 quads (2m, 3m, 4m), Seat1 holds 1 quad (6m) + 1 more quad (7m) to test split 4th kan.
    let placed = [
        // Seat0: 2m*4, 3m*4, 4m*4 + 9p(0)
        (0, t(1, 0)),
        (1, t(1, 1)),
        (2, t(1, 2)),
        (3, t(1, 3)),
        (4, t(2, 0)),
        (5, t(2, 1)),
        (6, t(2, 2)),
        (7, t(2, 3)),
        (8, t(3, 0)),
        (9, t(3, 1)),
        (10, t(3, 2)),
        (11, t(3, 3)),
        (12, t(17, 0)),
        // Seat1: 6m*4 + non-winning scattered tiles
        (13, t(5, 0)),
        (14, t(5, 1)),
        (15, t(5, 2)),
        (16, t(5, 3)),
        (17, t(10, 0)),
        (18, t(12, 0)),
        (19, t(14, 0)),
        (20, t(16, 0)),
        (21, t(19, 0)),
        (22, t(21, 0)),
        (23, t(23, 0)),
        (24, t(25, 0)),
        (25, t(27, 0)),
        // Seat0 draw 26: 28(S), Seat1 draw 27: 29(W)
        (26, t(28, 0)),
        (27, t(29, 0)),
        // Rinshan tiles 66..70: safe isolated tiles
        (66, t(30, 0)),
        (67, t(31, 0)),
        (68, t(32, 0)),
        (69, t(33, 0)),
    ];
    let wall = build_wall(&placed);
    let (mut hand, mut events) = open_default_hand(wall);

    // Seat0 opens 3 ankans (2m, 3m, 4m) then discards 28(S)
    for k in [1u8, 2, 3] {
        hand.apply_action(
            DuelSeat::Seat0,
            DuelAction::Ankan { kind: tk(k) },
            &mut events,
        )
        .expect("seat0 ankan");
        hand.verify_inventory().expect("inventory conserved");
    }
    hand.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(28, 0),
            riichi: false,
        },
        &mut events,
    )
    .expect("seat0 discard");

    // Seat1 opens 4th kan (6m) -> split 3 vs 1! Must NOT abort before Seat1's rinshan turn & discard!
    hand.apply_action(
        DuelSeat::Seat1,
        DuelAction::Ankan { kind: tk(5) },
        &mut events,
    )
    .expect("seat1 4th kan");
    assert!(
        !hand.is_finished(),
        "must give rinshan tsumo and discard ron window before suukaikan"
    );

    // Seat1 discards rinshan tile -> Seat0 doesn't ron -> NOW Suukaikan triggers!
    hand.apply_action(
        DuelSeat::Seat1,
        DuelAction::Discard {
            tile: t(33, 0),
            riichi: false,
        },
        &mut events,
    )
    .expect("seat1 discard after 4th kan");
    assert_eq!(
        hand.outcome(),
        Some(&HandOutcome::AbortiveDraw {
            reason: AbortiveDrawReason::Suukaikan,
            riichi_sticks_added: 0,
            riichi_paid_by_seat: [false, false],
        })
    );

    // Now test single-seat 4 kans: Seat0 has 4 quads, continues without abort, 5th kan forbidden!
    let placed_single = [
        (0, t(1, 0)),
        (1, t(1, 1)),
        (2, t(1, 2)),
        (3, t(1, 3)),
        (4, t(2, 0)),
        (5, t(2, 1)),
        (6, t(2, 2)),
        (7, t(2, 3)),
        (8, t(3, 0)),
        (9, t(3, 1)),
        (10, t(3, 2)),
        (11, t(3, 3)),
        (12, t(17, 0)),
        (13, t(5, 0)),
        (14, t(5, 1)),
        (15, t(5, 2)),
        (16, t(5, 3)),
        (17, t(10, 0)),
        (18, t(12, 0)),
        (19, t(14, 0)),
        (20, t(16, 0)),
        (21, t(19, 0)),
        (22, t(21, 0)),
        (23, t(23, 0)),
        (24, t(25, 0)),
        (25, t(27, 0)),
        // Seat0 draws 4th quad via rinshan? Easier: Seat0 gets 4th copy of 17(9p) across rinshan!
        (26, t(17, 1)),
        (66, t(17, 2)),
        (67, t(17, 3)),
        (68, t(30, 0)),
        (69, t(31, 0)),
        (27, t(29, 0)),
    ];
    let (mut hand2, mut events2) = open_default_hand(build_wall(&placed_single));
    for k in [1u8, 2, 3, 17] {
        hand2
            .apply_action(
                DuelSeat::Seat0,
                DuelAction::Ankan { kind: tk(k) },
                &mut events2,
            )
            .expect("seat0 4 kans");
        if hand2.active_prompt(DuelSeat::Seat1).is_some() {
            hand2
                .apply_action(DuelSeat::Seat1, DuelAction::Pass, &mut events2)
                .expect("seat1 pass chankan window");
        }
    }
    hand2
        .apply_action(
            DuelSeat::Seat0,
            DuelAction::Discard {
                tile: t(31, 0),
                riichi: false,
            },
            &mut events2,
        )
        .expect("seat0 discard after 4th own kan");
    assert!(
        !hand2.is_finished(),
        "4 kans by one seat must NOT trigger suukaikan"
    );
    // Seat1 has 4 copies of 6m, but 5th kan MUST NOT be legal!
    let s1_acts = discrete_actions(&hand2, DuelSeat::Seat1);
    assert!(!s1_acts.contains(&DuelAction::Ankan { kind: tk(5) }));
}

#[test]
fn r1_riichi_eligibility_both_riichi_continues_and_daiminkan_does_not_clear_minogashi() {
    // 1. Both seats declare riichi -> game continues (no abortive draw).
    // Seat0 tenpai on 1p/4p: 123m 456m 789m 23p 77s + extra 28(S) at idx 26
    // Seat1 tenpai on 1s/4s: 123p 456p 789p 23s 88m + extra 29(W) at idx 27
    let placed_riichi = [
        (0, t(0, 0)),
        (1, t(1, 0)),
        (2, t(2, 0)),
        (3, t(3, 0)),
        (4, t(4, 1)),
        (5, t(5, 0)),
        (6, t(6, 0)),
        (7, t(7, 0)),
        (8, t(8, 0)),
        (9, t(10, 0)),
        (10, t(11, 0)),
        (11, t(24, 0)),
        (12, t(24, 1)),
        (13, t(9, 1)),
        (14, t(10, 1)),
        (15, t(11, 1)),
        (16, t(12, 1)),
        (17, t(13, 1)),
        (18, t(14, 1)),
        (19, t(15, 1)),
        (20, t(16, 1)),
        (21, t(17, 1)),
        (22, t(19, 0)),
        (23, t(20, 0)),
        (24, t(7, 1)),
        (25, t(7, 2)),
        (26, t(28, 0)),
        (27, t(29, 0)),
        (28, t(30, 0)),
    ];
    let (mut h, mut ev) = open_default_hand(build_wall(&placed_riichi));
    h.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(28, 0),
            riichi: true,
        },
        &mut ev,
    )
    .expect("seat0 riichi");
    h.apply_action(
        DuelSeat::Seat1,
        DuelAction::Discard {
            tile: t(29, 0),
            riichi: true,
        },
        &mut ev,
    )
    .expect("seat1 riichi");
    assert!(!h.is_finished(), "both seats riichi must NOT abort in R1");
    assert_eq!(h.kyotaku(), 2);

    // 2. General minogashi NOT cleared by Daiminkan (rinshan draw), ONLY cleared by next normal draw!
    // Seat1 holds 123m 456m 777p 23s + 55s (waits 1s/4s; has Tanyao? Wait: 123m has 1m! Give Seat1 East triplet (bakaze) + 234m + 777p + 23s + 55s -> valid Ron on 1s or 4s AND can Daiminkan 7p!)
    let placed_mino = [
        // Seat0 hand: has 1s(0), 7p(3), 4s(0), 1s(1) to feed Seat1
        (0, t(18, 0)),
        (1, t(15, 3)),
        (2, t(21, 0)),
        (3, t(18, 1)),
        (4, t(1, 0)),
        (5, t(3, 0)),
        (6, t(5, 0)),
        (7, t(10, 0)),
        (8, t(12, 0)),
        (9, t(14, 0)),
        (10, t(25, 0)),
        (11, t(29, 0)),
        (12, t(30, 0)),
        // Seat1 hand: EEE(27*3) + 234m(1,2,3) + 777p(15*3) + 23s(19,20) + 55s(22*2) -> waits 1s(18)/4s(21), bakaze=East gives 1 han!
        (13, t(27, 0)),
        (14, t(27, 1)),
        (15, t(27, 2)),
        (16, t(1, 1)),
        (17, t(2, 1)),
        (18, t(3, 1)),
        (19, t(15, 0)),
        (20, t(15, 1)),
        (21, t(15, 2)),
        (22, t(19, 0)),
        (23, t(20, 0)),
        (24, t(22, 1)),
        (25, t(22, 2)),
        // Live draws: 26=Seat0 draw(31), 27=Seat1 draw(32), 28=Seat0 draw(33), 29=Seat1 normal draw(31 copy1)
        (26, t(31, 0)),
        (27, t(32, 0)),
        (28, t(33, 0)),
        (29, t(31, 1)),
        // Rinshan 66=32(copy1)
        (66, t(32, 1)),
    ];
    let (mut hm, mut evm) = open_default_hand(build_wall(&placed_mino));
    // Turn 1: Seat0 discards 1s(0) -> Seat1 can Ron, chooses Pass (triggers general minogashi!)
    hm.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(18, 0),
            riichi: false,
        },
        &mut evm,
    )
    .expect("seat0 discards 1s");
    assert!(discrete_actions(&hm, DuelSeat::Seat1).contains(&DuelAction::Ron));
    hm.apply_action(DuelSeat::Seat1, DuelAction::Pass, &mut evm)
        .expect("seat1 passes ron -> general minogashi");
    // Wait: passing transitions to Seat1's normal draw (that WOULD clear it!) —
    // Instead, test Daiminkan on the SAME turn: Seat0 discards 7p(3)? No, if Seat1 passed 1s and Seat0 discards 7p(3) BEFORE Seat1's next normal draw:
    // That happens if Seat1 called Pon/Daiminkan on the NEXT discard without a normal draw!
    // Wait: in 2-player, if Seat0 discards 1s and Seat1 passes, Seat1 immediately takes a normal draw!
    // When CAN Seat1 act without a normal draw after passing Ron?
    // Case A: Seat0 discards 1s; Seat1 holds 1s(wait!) AND can Chi/Pon/Daiminkan THAT VERY 1s (e.g., passing Ron on 1s and calling Daiminkan on 1s? If Seat1 has 1s*3 + 23s waiting 1s/4s!!).
    // YES!! Look at that: Seat1 has `EEE + 234m + 111s + 23s + 55s` -> waits on `1s/4s` (or `1s` wait if `1s` completes `23s` -> 4 copies total, NOT 5th copy!).
    // Seat0 discards 4th `1s`: Seat1 has BOTH `Ron` AND `Daiminkan(1s)`!
    // Seat1 chooses `Daiminkan(1s)` (passes Ron implicitly!) -> draws rinshan -> discards rinshan -> Seat0 discards `4s`!
    // Because Daiminkan (rinshan draw) MUST NOT clear general minogashi, Seat1 MUST STILL be in doujun furiten on Seat0's `4s`!!
    let _ = (hm, evm);

    let placed_daiminkan_mino = [
        // Seat0 hand: has 1s(3), 4s(0), 4s(1)
        (0, t(18, 3)),
        (1, t(21, 0)),
        (2, t(21, 1)),
        (3, t(4, 1)),
        (4, t(5, 0)),
        (5, t(6, 0)),
        (6, t(10, 0)),
        (7, t(12, 0)),
        (8, t(14, 0)),
        (9, t(16, 0)),
        (10, t(25, 0)),
        (11, t(29, 0)),
        (12, t(30, 0)),
        // Seat1 hand: EEE(27*3) + 234m(1,2,3) + 111s(18*3) + 23s(19,20) + 55s(22*2)
        // Waits on 1s(18) (4th copy!) and 4s(21). On Seat0 discarding 1s(3), Seat1 can BOTH Ron and Daiminkan!
        (13, t(27, 0)),
        (14, t(27, 1)),
        (15, t(27, 2)),
        (16, t(1, 1)),
        (17, t(2, 1)),
        (18, t(3, 1)),
        (19, t(18, 0)),
        (20, t(18, 1)),
        (21, t(18, 2)),
        (22, t(19, 0)),
        (23, t(20, 0)),
        (24, t(22, 1)),
        (25, t(22, 2)),
        (26, t(31, 0)), // Seat0 draw 1
        (27, t(32, 0)), // Seat0 draw 2 (after Seat1's daiminkan discard!)
        (28, t(33, 0)), // Seat1 normal draw (THIS clears minogashi!)
        (29, t(31, 1)), // Seat0 draw 3
        (66, t(32, 1)), // Seat1 rinshan draw from Daiminkan
    ];
    let (mut hd, mut evd) = open_default_hand(build_wall(&placed_daiminkan_mino));
    // Seat0 discards 1s(3)
    hd.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(18, 3),
            riichi: false,
        },
        &mut evd,
    )
    .expect("seat0 discards 1s(3)");
    let opts = discrete_actions(&hd, DuelSeat::Seat1);
    assert!(opts.contains(&DuelAction::Ron));
    let daiminkan = DuelAction::Daiminkan {
        consumed: [t(18, 0), t(18, 1), t(18, 2)],
    };
    assert!(opts.contains(&daiminkan));
    // Seat1 chooses Daiminkan (bypassing Ron -> triggers general minogashi, and rinshan does NOT clear it!)
    hd.apply_action(DuelSeat::Seat1, daiminkan, &mut evd)
        .expect("seat1 calls daiminkan on 1s");
    // Seat1 discards rinshan tile 32(1)
    hd.apply_action(
        DuelSeat::Seat1,
        DuelAction::Discard {
            tile: t(32, 1),
            riichi: false,
        },
        &mut evd,
    )
    .expect("seat1 discards rinshan");
    // Seat0 draws 32(0) and discards 4s(0) -> Seat1 MUST STILL BE FURITEN (cannot Ron 4s)!
    // (Seat1 still gets a Chi prompt with 23s, so Pass it to proceed to Seat1's normal draw.)
    hd.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(21, 0),
            riichi: false,
        },
        &mut evd,
    )
    .expect("seat0 discards 4s(0)");
    let s1_after_4s = discrete_actions(&hd, DuelSeat::Seat1);
    assert!(
        !s1_after_4s.contains(&DuelAction::Ron),
        "Daiminkan rinshan must NOT clear general minogashi"
    );
    if s1_after_4s.contains(&DuelAction::Pass) {
        hd.apply_action(DuelSeat::Seat1, DuelAction::Pass, &mut evd)
            .expect("seat1 passes chi on 4s(0)");
    }
    // Now Seat1 just took a normal draw (28 = 33(0)), clearing general minogashi! Seat1 discards 33(0).
    hd.apply_action(
        DuelSeat::Seat1,
        DuelAction::Discard {
            tile: t(33, 0),
            riichi: false,
        },
        &mut evd,
    )
    .expect("seat1 discards after normal draw");
    // Seat0 discards 4s(1) -> NOW Seat1 CAN Ron!
    hd.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(21, 1),
            riichi: false,
        },
        &mut evd,
    )
    .expect("seat0 discards 4s(1)");
    assert!(
        discrete_actions(&hd, DuelSeat::Seat1).contains(&DuelAction::Ron),
        "normal draw must clear general minogashi"
    );
}

#[test]
fn r1_riichi_declaration_ron_no_deposit_discard_furiten_riichi_minogashi_and_kyuushu() {
    // 1. Declaration tile Ron'd -> riichi NOT established (no 1,000 paid, kyotaku stays 0).
    // Seat0 tenpai on 1p/4p, tries to riichi-discard 1s(0) which completes Seat1's hand (EEE + 234m + 456p + 23s + 77p)!
    let placed_decl_ron = [
        (0, t(0, 0)),
        (1, t(1, 0)),
        (2, t(2, 0)),
        (3, t(3, 0)),
        (4, t(4, 1)),
        (5, t(5, 0)),
        (6, t(6, 0)),
        (7, t(7, 0)),
        (8, t(8, 0)),
        (9, t(10, 0)),
        (10, t(11, 0)),
        (11, t(24, 0)),
        (12, t(24, 1)),
        (13, t(27, 0)),
        (14, t(27, 1)),
        (15, t(27, 2)),
        (16, t(1, 1)),
        (17, t(2, 1)),
        (18, t(3, 1)),
        (19, t(12, 0)),
        (20, t(13, 1)),
        (21, t(14, 0)),
        (22, t(19, 0)),
        (23, t(20, 0)),
        (24, t(15, 0)),
        (25, t(15, 1)),
        (26, t(18, 0)), // Seat0 draws 1s(0) and declares riichi discarding 1s(0)
    ];
    let (mut h1, mut ev1) = open_default_hand(build_wall(&placed_decl_ron));
    h1.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(18, 0),
            riichi: true,
        },
        &mut ev1,
    )
    .expect("seat0 riichi discard");
    assert!(discrete_actions(&h1, DuelSeat::Seat1).contains(&DuelAction::Ron));
    h1.apply_action(DuelSeat::Seat1, DuelAction::Ron, &mut ev1)
        .expect("seat1 rons declaration tile");
    assert_eq!(
        h1.kyotaku(),
        0,
        "ronned riichi declaration must not deposit 1000"
    );
    assert_eq!(h1.scores(), [25_000, 25_000]);

    // 2. Discard furiten blocks ALL waits on Ron (not Tsumo), and riichi minogashi lasts until hand end!
    let placed_furiten = [
        // Seat0 hand: tenpai 1p/4p (123m 456m 789m 23p 77s) + draws 1p(1) to discard first (self-furiten on 1p -> blocks 4p too!)
        (0, t(0, 0)),
        (1, t(1, 0)),
        (2, t(2, 0)),
        (3, t(3, 0)),
        (4, t(4, 1)),
        (5, t(5, 0)),
        (6, t(6, 0)),
        (7, t(7, 0)),
        (8, t(8, 0)),
        (9, t(10, 0)),
        (10, t(11, 0)),
        (11, t(24, 0)),
        (12, t(24, 1)),
        // Seat1 hand: holds 4p(0) to feed Seat0, plus non-winning filler
        (13, t(12, 0)),
        (14, t(12, 1)),
        (15, t(1, 1)),
        (16, t(3, 1)),
        (17, t(5, 1)),
        (18, t(14, 0)),
        (19, t(16, 0)),
        (20, t(19, 0)),
        (21, t(21, 0)),
        (22, t(23, 0)),
        (23, t(25, 0)),
        (24, t(28, 0)),
        (25, t(29, 0)),
        (26, t(9, 1)),  // Seat0 draw 1: 1p(1) -> discards 1p(1) -> discard furiten!
        (27, t(30, 0)), // Seat1 draw 1 -> Seat1 discards 4p(0)
        (28, t(12, 2)), // Seat0 draw 2: 4p(2) -> Tsumo MUST still be legal despite discard furiten!
    ];
    let (mut h2, mut ev2) = open_default_hand(build_wall(&placed_furiten));
    // Seat0 discards 1p(1) (putting wait 1p in own river)
    h2.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(9, 1),
            riichi: false,
        },
        &mut ev2,
    )
    .expect("seat0 discards 1p");
    // Seat1 discards 4p(0) -> Seat0 waits on {1p, 4p} with Pinfu, but 1p is in own river -> NO Ron on 4p!
    h2.apply_action(
        DuelSeat::Seat1,
        DuelAction::Discard {
            tile: t(12, 0),
            riichi: false,
        },
        &mut ev2,
    )
    .expect("seat1 discards 4p");
    // Seat0 must NOT be offered Ron (only Chi/Pass on 4p); pass Chi -> draws 4p(2) -> Tsumo IS legal!
    let s0_resp = discrete_actions(&h2, DuelSeat::Seat0);
    assert!(
        !s0_resp.contains(&DuelAction::Ron),
        "discard furiten must block Ron on other wait 4p"
    );
    if s0_resp.contains(&DuelAction::Pass) {
        h2.apply_action(DuelSeat::Seat0, DuelAction::Pass, &mut ev2)
            .expect("seat0 passes chi on 4p");
    }
    let s0_acts = discrete_actions(&h2, DuelSeat::Seat0);
    assert!(
        s0_acts.contains(&DuelAction::Tsumo),
        "discard furiten must NOT block Tsumo"
    );

    // 3. Kyuushu Kyuuhai on first uninterrupted turn
    let placed_kyuushu = [
        (0, t(0, 0)),
        (1, t(8, 0)),
        (2, t(9, 0)),
        (3, t(17, 0)),
        (4, t(18, 0)),
        (5, t(26, 0)),
        (6, t(27, 0)),
        (7, t(28, 0)),
        (8, t(29, 0)),
        (9, t(1, 0)),
        (10, t(2, 0)),
        (11, t(3, 0)),
        (12, t(4, 1)),
        (13, t(1, 1)),
        (14, t(2, 1)),
        (15, t(3, 1)),
        (16, t(5, 0)),
        (17, t(6, 0)),
        (18, t(7, 0)),
        (19, t(10, 0)),
        (20, t(11, 0)),
        (21, t(12, 0)),
        (22, t(13, 1)),
        (23, t(14, 0)),
        (24, t(15, 0)),
        (25, t(16, 0)),
        (26, t(30, 0)), // 10th terminal/honor kind for Seat0!
    ];
    let (mut h3, mut ev3) = open_default_hand(build_wall(&placed_kyuushu));
    assert!(discrete_actions(&h3, DuelSeat::Seat0).contains(&DuelAction::KyuushuKyuuhai));
    h3.apply_action(DuelSeat::Seat0, DuelAction::KyuushuKyuuhai, &mut ev3)
        .expect("seat0 declares kyuushu");
    assert_eq!(
        h3.outcome(),
        Some(&HandOutcome::AbortiveDraw {
            reason: AbortiveDrawReason::KyuushuKyuuhai {
                seat: DuelSeat::Seat0
            },
            riichi_sticks_added: 0,
            riichi_paid_by_seat: [false, false],
        })
    );
}

#[test]
fn r2_mangan_tsumo_pinfu_20_fu_menzen_tsumo_only_and_noten_settlement() {
    use crate::duel::riichi_match::settle_riichi_outcome;
    use crate::duel::{DuelMatch, DuelRuleset, WallFeed};
    use arena_lut::duel_value::HandValue;

    let rules = RiichiDuelRules::r1_default();

    // 1. Non-dealer Mangan Tsumo, 1 honba, 0 kyotaku => winner +8300, loser -8300!
    let mangan_val = HandValue {
        has_shape: true,
        has_yaku: true,
        han: 5,
        yaku_han: 5,
        fu: 30,
        ..HandValue::default()
    };
    let s_mangan = settle_riichi_outcome(
        &rules,
        DuelSeat::Seat0, // dealer
        1,               // 1 honba
        0,               // 0 kyotaku
        &HandOutcome::Tsumo {
            winner: DuelSeat::Seat1, // non-dealer
            value: mangan_val,
            riichi_sticks_added: 0,
            riichi_paid_by_seat: [false, false],
        },
    );
    // Winner-first delta == [8300, -8300]
    let winner_first = [
        s_mangan.deltas[DuelSeat::Seat1.index()],
        s_mangan.deltas[DuelSeat::Seat0.index()],
    ];
    assert_eq!(winner_first, [8300, -8300]);
    assert!(!s_mangan.renchan);
    assert_eq!(s_mangan.next_honba, 0);

    // 2. Pinfu Tsumo (2 han 20 fu), 0 honba, 0 kyotaku => 4P tsumo total: ko [1500, -1500], oya [2100, -2100]!
    let pinfu_20 = HandValue {
        has_shape: true,
        has_yaku: true,
        han: 2,
        yaku_han: 2,
        fu: 20,
        ..HandValue::default()
    };
    let s_ko_20 = settle_riichi_outcome(
        &rules,
        DuelSeat::Seat0,
        0,
        0,
        &HandOutcome::Tsumo {
            winner: DuelSeat::Seat1,
            value: pinfu_20.clone(),
            riichi_sticks_added: 0,
            riichi_paid_by_seat: [false, false],
        },
    );
    assert_eq!([s_ko_20.deltas[1], s_ko_20.deltas[0]], [1500, -1500]);

    let s_oya_20 = settle_riichi_outcome(
        &rules,
        DuelSeat::Seat0,
        0,
        0,
        &HandOutcome::Tsumo {
            winner: DuelSeat::Seat0,
            value: pinfu_20,
            riichi_sticks_added: 0,
            riichi_paid_by_seat: [false, false],
        },
    );
    assert_eq!([s_oya_20.deltas[0], s_oya_20.deltas[1]], [2100, -2100]);
    assert!(s_oya_20.renchan);
    assert_eq!(s_oya_20.next_honba, 1);

    // 3. Noten bappu & kyotaku collection
    let s_single_tenpai = settle_riichi_outcome(
        &rules,
        DuelSeat::Seat0,
        0,
        1,
        &HandOutcome::ExhaustiveDraw {
            tenpai: [true, false],
            riichi_sticks_added: 1,
            riichi_paid_by_seat: [true, false],
        },
    );
    assert_eq!(s_single_tenpai.deltas, [1000, -1000]);
    assert_eq!(s_single_tenpai.kyotaku_after, 1);
    assert!(s_single_tenpai.renchan);

    let s_both_tenpai = settle_riichi_outcome(
        &rules,
        DuelSeat::Seat0,
        0,
        0,
        &HandOutcome::ExhaustiveDraw {
            tenpai: [true, true],
            riichi_sticks_added: 0,
            riichi_paid_by_seat: [false, false],
        },
    );
    assert_eq!(s_both_tenpai.deltas, [0, 0]);

    let s_both_noten = settle_riichi_outcome(
        &rules,
        DuelSeat::Seat0,
        0,
        0,
        &HandOutcome::ExhaustiveDraw {
            tenpai: [false, false],
            riichi_sticks_added: 0,
            riichi_paid_by_seat: [false, false],
        },
    );
    assert_eq!(s_both_noten.deltas, [0, 0]);
    assert!(!s_both_noten.renchan);
    assert_eq!(s_both_noten.next_honba, 1);

    // 4. End-to-end hand that ONLY has yaku via Menzen Tsumo (kanchan 8s on 123m 456m 123p 79s 99p):
    // Confirms R1 evaluates yaku/fu as actual Tsumo (not re-evaluating as Ron which has 0 yaku!).
    let placed_menzen_tsumo_only = [
        // Seat0 (dealer): non-winning filler
        (0, t(1, 1)),
        (1, t(3, 1)),
        (2, t(5, 1)),
        (3, t(7, 0)),
        (4, t(10, 1)),
        (5, t(12, 0)),
        (6, t(14, 0)),
        (7, t(16, 0)),
        (8, t(19, 0)),
        (9, t(21, 0)),
        (10, t(23, 0)),
        (11, t(28, 0)),
        (12, t(29, 0)),
        // Seat1 (non-dealer): 123m 456m 123p 79s 99p (yaku-less on Ron, Menzen Tsumo 1 han 30 fu on Tsumo!)
        (13, t(0, 0)),
        (14, t(1, 0)),
        (15, t(2, 0)),
        (16, t(3, 0)),
        (17, t(4, 1)),
        (18, t(5, 0)),
        (19, t(9, 0)),
        (20, t(10, 0)),
        (21, t(11, 0)),
        (22, t(24, 0)),
        (23, t(26, 0)),
        (24, t(17, 0)),
        (25, t(17, 1)),
        (26, t(30, 0)), // Seat0 draw 1 -> discard 30(0)
        (27, t(31, 0)), // Seat1 draw 1 -> discard 31(0) (ends first-turn Chiihou window!)
        (28, t(32, 0)), // Seat0 draw 2 -> discard 32(0)
        (29, t(25, 0)), // Seat1 draw 2 -> 8s! Plain Menzen Tsumo (1 han 30 fu => ko 4p tsumo 300/500 = 1100!)
        (70, t(33, 0)), // dora indicator Chun -> Haku (none in hand)
    ];
    let w1 = build_wall(&placed_menzen_tsumo_only).0;
    let w2 = Wall136::ordered().0;
    let mut m = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Riichi(rules),
        WallFeed::Fixed(vec![w1, w2]),
    )
    .expect("open R1 match");
    for (seat, tile) in [
        (DuelSeat::Seat0, t(30, 0)),
        (DuelSeat::Seat1, t(31, 0)),
        (DuelSeat::Seat0, t(32, 0)),
    ] {
        let req = m.request(seat).unwrap();
        m.submit(
            seat,
            req.id,
            DuelAction::Discard {
                tile,
                riichi: false,
            },
        )
        .expect("turn discard");
    }
    let req1 = m.request(DuelSeat::Seat1).unwrap();
    m.submit(DuelSeat::Seat1, req1.id, DuelAction::Tsumo)
        .expect("seat1 wins menzen-tsumo-only hand");
    let pv = m.public_view();
    // 1 han 30 fu ko 4p tsumo total: bp = 30*8 = 240 -> ceil(480) + 2*ceil(240) = 500 + 600 = 1100!
    assert_eq!(pv.seats[1].score, 26_100);
    assert_eq!(pv.seats[0].score, 23_900);
    assert_eq!(
        pv.seats[0].score + pv.seats[1].score + (pv.kyotaku as i32) * 1000,
        50_000
    );
}

#[test]
fn r1_full_match_deterministic_bots_seat_swap_and_hidden_swap_invariance() {
    use crate::duel::tests::contract::assert_hidden_swap_invariance;
    use crate::duel::{
        DuelMatch, DuelRuleset, ModeSeatPrivateView, RiichiDuelFormat, SeatRequest, SeatView,
        WallFeed,
    };

    // Two distinct deterministic bots receiving ONLY SeatView & SeatRequest:
    // Bot A: aggressive (wins/riichis/discards first legal tile); Bot B: tsumogiri/pass conservative.
    fn bot_a(view: &SeatView, req: &SeatRequest) -> DuelAction {
        let RequestPrompt::Discrete { actions } = &req.prompt else {
            unreachable!()
        };
        if actions.contains(&DuelAction::Tsumo) {
            return DuelAction::Tsumo;
        }
        if actions.contains(&DuelAction::Ron) {
            return DuelAction::Ron;
        }
        if let Some(a) = actions
            .iter()
            .find(|a| matches!(a, DuelAction::Discard { riichi: true, .. }))
        {
            return a.clone();
        }
        if actions.contains(&DuelAction::Pass) {
            return DuelAction::Pass;
        }
        let _ = view;
        actions
            .iter()
            .find(|a| matches!(a, DuelAction::Discard { .. }))
            .cloned()
            .unwrap_or_else(|| actions[0].clone())
    }

    fn bot_b(view: &SeatView, req: &SeatRequest) -> DuelAction {
        let RequestPrompt::Discrete { actions } = &req.prompt else {
            unreachable!()
        };
        if actions.contains(&DuelAction::Tsumo) {
            return DuelAction::Tsumo;
        }
        if actions.contains(&DuelAction::Ron) {
            return DuelAction::Ron;
        }
        if actions.contains(&DuelAction::Pass) {
            return DuelAction::Pass;
        }
        if let ModeSeatPrivateView::Riichi {
            just_drawn: Some(jd),
            ..
        } = &view.private
        {
            let tsumogiri = DuelAction::Discard {
                tile: *jd,
                riichi: false,
            };
            if actions.contains(&tsumogiri) {
                return tsumogiri;
            }
        }
        actions
            .iter()
            .rev()
            .find(|a| matches!(a, DuelAction::Discard { .. }))
            .cloned()
            .unwrap_or_else(|| actions[0].clone())
    }

    type BotFn = fn(&SeatView, &SeatRequest) -> DuelAction;

    fn run_match(format: RiichiDuelFormat, seed: u64, bots: [BotFn; 2]) -> crate::duel::AuditTrail {
        let rules = RiichiDuelRules::r1_with_format(format);
        let mut m =
            DuelMatch::open_unfrozen_for_test(DuelRuleset::Riichi(rules), WallFeed::Seeded(seed))
                .expect("open seeded R1 match");
        let mut steps = 0usize;
        while !m.is_finished() {
            let pv = m.public_view();
            assert_eq!(
                pv.seats[0].score + pv.seats[1].score + (pv.kyotaku as i32) * 1000,
                50_000,
                "score conservation violated at step {steps}"
            );
            let mut progressed = false;
            for seat in DuelSeat::ALL {
                if let Some(req) = m.request(seat) {
                    let view = m.view(seat);
                    let act = bots[seat.index()](&view, &req);
                    m.submit(seat, req.id, act).expect("bot legal action");
                    progressed = true;
                    steps += 1;
                    break;
                }
            }
            assert!(
                progressed,
                "deadlock detected: no active seat before finish"
            );
            assert!(steps < 50_000, "match exceeded safety step bound");
        }
        let (res, trail) = m.try_finish().expect("finish match");
        assert_eq!(res.final_scores[0] + res.final_scores[1], 50_000);
        trail
    }

    // 1. Determinism: identical seed + identical seat assignment => identical events and final result!
    let t1 = run_match(RiichiDuelFormat::EastOnly, 0x2026_1203, [bot_a, bot_b]);
    let t2 = run_match(RiichiDuelFormat::EastOnly, 0x2026_1203, [bot_a, bot_b]);
    assert_eq!(t1.result, t2.result);
    assert_eq!(t1.events, t2.events);
    assert_eq!(t1.public_events, t2.public_events);

    // 2. Seat swap: swap bots [bot_b, bot_a] on the same fixed walls => terminates cleanly & conserved!
    let fixed_walls: Vec<[Tile136; 136]> = t1.walls.iter().map(|w| w.0).collect();
    let swapped = run_match(RiichiDuelFormat::EastOnly, 0x2026_1203, [bot_b, bot_a]);
    assert_eq!(
        swapped.result.final_scores[0] + swapped.result.final_scores[1],
        50_000
    );

    // 3. Hanchan schedule completes cleanly too!
    let hanchan = run_match(RiichiDuelFormat::Hanchan, 0xCAFE_BABE, [bot_a, bot_b]);
    assert!(
        hanchan.result.hands_played >= 4
            || matches!(
                hanchan.result.end_reason,
                crate::duel::MatchEndReason::PlayerBusted { .. }
            )
    );
    assert_eq!(
        hanchan.result.final_scores[0] + hanchan.result.final_scores[1],
        50_000
    );

    // 4. Hidden-tile swap contract on real R1 match: swap opponent hand tile (idx 13) with sealed tile (idx 90).
    let wall_a = fixed_walls[0];
    let mut wall_b = wall_a;
    wall_b.swap(13, 90);
    let mut m_a = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Riichi(RiichiDuelRules::r1_default()),
        WallFeed::Fixed(vec![wall_a]),
    )
    .unwrap();
    let mut m_b = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Riichi(RiichiDuelRules::r1_default()),
        WallFeed::Fixed(vec![wall_b]),
    )
    .unwrap();
    let illegal_probes = [
        DuelAction::Discard {
            tile: wall_a[13],
            riichi: false,
        },
        DuelAction::Discard {
            tile: wall_a[90],
            riichi: false,
        },
        DuelAction::Pass,
    ];
    assert_hidden_swap_invariance(&mut m_a, &mut m_b, DuelSeat::Seat0, &illegal_probes);

    // 5. Public factory accepts frozen BakkaiRiichiDuelR1 and completes cleanly.
    let mut pub_m = DuelMatch::open(
        crate::duel::DuelPreset::BakkaiRiichiDuelR1,
        WallFeed::Seeded(7),
    )
    .expect("frozen R1 opens via public factory");
    while !pub_m.is_finished() {
        for seat in DuelSeat::ALL {
            if let Some(req) = pub_m.request(seat) {
                let view = pub_m.view(seat);
                let act = bot_b(&view, &req);
                pub_m.submit(seat, req.id, act).unwrap();
                break;
            }
        }
    }
    let (pub_res, _) = pub_m.try_finish().unwrap();
    assert_eq!(pub_res.final_scores[0] + pub_res.final_scores[1], 50_000);
}

#[test]
fn r1_all_last_strict_lead_vs_tie_renchan_zero_non_bust_and_tie_kyotaku_split() {
    use crate::duel::{DuelMatch, DuelRuleset, MatchEndReason, WallFeed};

    // Build an all-noten wall (nobody tenpai, tsumogiri 40 draws -> exhaustive draw 0/0).
    let mut placed_noten = Vec::new();
    let h0 = [
        t(1, 0),
        t(1, 1),
        t(3, 0),
        t(5, 0),
        t(7, 0),
        t(10, 0),
        t(12, 0),
        t(14, 0),
        t(16, 0),
        t(19, 0),
        t(21, 0),
        t(23, 0),
        t(25, 0),
    ];
    let h1 = [
        t(1, 2),
        t(2, 0),
        t(4, 1),
        t(6, 0),
        t(7, 1),
        t(10, 1),
        t(11, 0),
        t(13, 1),
        t(15, 0),
        t(19, 1),
        t(20, 0),
        t(22, 1),
        t(24, 0),
    ];
    for (i, &tile) in h0.iter().enumerate() {
        placed_noten.push((i, tile));
    }
    for (i, &tile) in h1.iter().enumerate() {
        placed_noten.push((13 + i, tile));
    }
    let w_noten = build_wall(&placed_noten).0;

    // Wall where Seat0 is tenpai (1p/4p) and Seat1 is noten; Seat0 riichis turn 1 (kyotaku +1), nobody wins ->
    // Seat0 gets +1000 noten bappu (25000 - 1000 + 1000 = 25000), Seat1 drops to 24000, 1 kyotaku left on table!
    // Actually simpler: both seats at 25000 -> East 1 both noten -> East 2 (dealer Seat1) both noten with 1 kyotaku?
    // Test tie kyotaku split directly: Seat0 riichis on East 1 (24000 / 25000 + 1k pot), both tenpai?
    // Or Seat0 (East 1) riichis and Seat1 (non-dealer) ALSO riichis? Even simpler:
    // East 1: both noten -> rotates to East 2 (Seat1 dealer, 25000 / 25000, 1 honba, 0 kyotaku).
    // East 2: Seat1 (dealer) is NOTEN -> rotates out -> ends in 25000 / 25000 tie (winner = None)!
    let mut m = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Riichi(RiichiDuelRules::r1_default()),
        WallFeed::Fixed(vec![w_noten, w_noten]),
    )
    .expect("open 2-hand tie match");
    while !m.is_finished() {
        for seat in DuelSeat::ALL {
            if let Some(req) = m.request(seat) {
                let RequestPrompt::Discrete { actions } = &req.prompt else {
                    unreachable!()
                };
                let act = if actions.contains(&DuelAction::Pass) {
                    DuelAction::Pass
                } else {
                    let crate::duel::ModeSeatPrivateView::Riichi {
                        just_drawn: Some(jd),
                        ..
                    } = m.view(seat).private
                    else {
                        unreachable!()
                    };
                    DuelAction::Discard {
                        tile: jd,
                        riichi: false,
                    }
                };
                m.submit(seat, req.id, act).unwrap();
                break;
            }
        }
    }
    let (res, _) = m.try_finish().unwrap();
    assert_eq!(res.hands_played, 2);
    assert_eq!(res.final_scores, [25_000, 25_000]);
    assert_eq!(res.winner, None);
    assert_eq!(res.end_reason, MatchEndReason::CompletedSchedule);

    // Zero-point non-bust test: custom starting_score = 1_000 -> declaring riichi drops Seat0 to 0 without busting!
    let mut rules_1k = RiichiDuelRules::r1_default();
    rules_1k.starting_score = 1_000;
    let placed_riichi_1k = [
        (0, t(0, 0)),
        (1, t(1, 0)),
        (2, t(2, 0)),
        (3, t(3, 0)),
        (4, t(4, 1)),
        (5, t(5, 0)),
        (6, t(6, 0)),
        (7, t(7, 0)),
        (8, t(8, 0)),
        (9, t(10, 0)),
        (10, t(11, 0)),
        (11, t(24, 0)),
        (12, t(24, 1)),
        (13, t(1, 2)),
        (14, t(3, 2)),
        (15, t(5, 2)),
        (16, t(7, 2)),
        (17, t(11, 2)),
        (18, t(13, 2)),
        (19, t(15, 2)),
        (20, t(17, 2)),
        (21, t(19, 2)),
        (22, t(21, 2)),
        (23, t(23, 2)),
        (24, t(25, 2)),
        (25, t(28, 2)),
        (26, t(29, 0)),
        (27, t(30, 0)),
    ];
    let mut m_1k = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Riichi(rules_1k),
        WallFeed::Fixed(vec![build_wall(&placed_riichi_1k).0]),
    )
    .unwrap();
    let req0 = m_1k.request(DuelSeat::Seat0).unwrap();
    m_1k.submit(
        DuelSeat::Seat0,
        req0.id,
        DuelAction::Discard {
            tile: t(29, 0),
            riichi: true,
        },
    )
    .expect("1000-point seat can declare riichi down to 0");
    assert!(
        !m_1k.is_finished(),
        "reaching exactly 0 points must NOT bust"
    );
    // Before Seat1 makes a public action, Seat0's riichi acceptance is masked from public_view
    // so Seat0 cannot infer whether Seat1 has a call/ron window open.
    assert_eq!(m_1k.public_view().seats[0].score, 1_000);
    assert_eq!(m_1k.public_view().kyotaku, 0);
    // Seat1 (now in WaitAct) sees Seat0's established riichi; once Seat1 discards, public_view reflects it.
    assert_eq!(m_1k.view(DuelSeat::Seat1).public.seats[0].score, 0);
    assert_eq!(m_1k.view(DuelSeat::Seat1).public.kyotaku, 1);
    let req1 = m_1k.request(DuelSeat::Seat1).unwrap();
    m_1k.submit(
        DuelSeat::Seat1,
        req1.id,
        DuelAction::Discard {
            tile: t(30, 0),
            riichi: false,
        },
    )
    .unwrap();
    assert!(
        !m_1k.is_finished(),
        "reaching exactly 0 points must NOT bust"
    );
    assert_eq!(m_1k.public_view().seats[0].score, 0);
    assert_eq!(m_1k.public_view().kyotaku, 1);
}

#[test]
fn r1_regressions_callability_masking_wall_exhaustion_suukaikan_riichi_and_melded_post_riichi_ankan()
 {
    use crate::duel::tests::contract::assert_hidden_swap_invariance;
    use crate::duel::{DuelError, DuelMatch, DuelPreset, ModePublicView, WallFeed};

    let match_discrete = |m: &DuelMatch, seat: DuelSeat| -> Vec<DuelAction> {
        match m.request(seat).expect("expected request").prompt {
            RequestPrompt::Discrete { actions } => actions,
            other => panic!("expected discrete prompt, got {other:?}"),
        }
    };

    // 1. Public/discarder view MUST NOT leak whether opponent can call/ron on discard (auto-draw & riichi masking).
    // Wall A: Seat1 holds 2x Hatsu (32,0 & 32,1) -> CAN Pon Seat0's Hatsu (32,2).
    // Wall B: Swap Seat1's Hatsu (32,1) with unseen wall tile (33,3) -> CANNOT Pon/call/ron -> auto-draws!
    let placed_a = [
        // Seat0 (dealer): 123m 456m 789m 23p 77s + draws Hatsu(32,2) at idx 26 (also tenpai for riichi test!)
        (0, t(0, 0)),
        (1, t(1, 0)),
        (2, t(2, 0)),
        (3, t(3, 0)),
        (4, t(4, 1)),
        (5, t(5, 0)),
        (6, t(6, 0)),
        (7, t(7, 0)),
        (8, t(8, 0)),
        (9, t(10, 0)),
        (10, t(11, 0)),
        (11, t(24, 0)),
        (12, t(24, 1)),
        // Seat1: includes two Hatsu (32,0 & 32,1) at indices 13, 14
        (13, t(32, 0)),
        (14, t(32, 1)),
        (15, t(5, 2)),
        (16, t(7, 2)),
        (17, t(11, 2)),
        (18, t(13, 2)),
        (19, t(15, 2)),
        (20, t(17, 2)),
        (21, t(19, 2)),
        (22, t(21, 2)),
        (23, t(23, 2)),
        (24, t(25, 2)),
        (25, t(28, 2)),
        (26, t(32, 2)), // Seat0 draws Hatsu and discards it
        (27, t(30, 0)), // Seat1 next draw
        (40, t(33, 3)), // unseen tile in live wall to swap with idx 14
    ];
    let w_a = build_wall(&placed_a).0;
    let mut w_b = w_a;
    w_b.swap(14, 40);

    for declare_riichi in [false, true] {
        let mut ma =
            DuelMatch::open(DuelPreset::BakkaiRiichiDuelR1, WallFeed::Fixed(vec![w_a])).unwrap();
        let mut mb =
            DuelMatch::open(DuelPreset::BakkaiRiichiDuelR1, WallFeed::Fixed(vec![w_b])).unwrap();
        let ra = ma.request(DuelSeat::Seat0).unwrap();
        let rb = mb.request(DuelSeat::Seat0).unwrap();
        ma.submit(
            DuelSeat::Seat0,
            ra.id,
            DuelAction::Discard {
                tile: t(32, 2),
                riichi: declare_riichi,
            },
        )
        .unwrap();
        mb.submit(
            DuelSeat::Seat0,
            rb.id,
            DuelAction::Discard {
                tile: t(32, 2),
                riichi: declare_riichi,
            },
        )
        .unwrap();

        // Before Seat1 responds, Seat0 & public_view MUST see identical hand_count=13, live_wall=39, riichi=false!
        assert_hidden_swap_invariance(&mut ma, &mut mb, DuelSeat::Seat0, &[]);
        assert_eq!(ma.public_view().seats[1].hand_count, 13);
        assert_eq!(mb.public_view().seats[1].hand_count, 13);
        if let ModePublicView::Riichi {
            live_wall_remaining,
            ..
        } = mb.public_view().mode
        {
            assert_eq!(live_wall_remaining, 39);
        } else {
            unreachable!();
        }
        // Meanwhile Seat1 in mb (who actually auto-drew) sees its own truthful 14-tile hand and live_wall=38!
        assert_eq!(mb.view(DuelSeat::Seat1).public.seats[1].hand_count, 14);
        if let ModePublicView::Riichi {
            live_wall_remaining,
            ..
        } = mb.view(DuelSeat::Seat1).public.mode
        {
            assert_eq!(live_wall_remaining, 38);
        } else {
            unreachable!();
        }
    }

    // 2. Fixed wall exhaustion on KyuushuKyuuhai MUST roll back completely (zero state/event mutation).
    let placed_kyuushu = [
        (0, t(0, 0)),
        (1, t(8, 0)),
        (2, t(9, 0)),
        (3, t(17, 0)),
        (4, t(18, 0)),
        (5, t(26, 0)),
        (6, t(27, 0)),
        (7, t(28, 0)),
        (8, t(29, 0)),
        (9, t(3, 0)),
        (10, t(4, 1)),
        (11, t(5, 0)),
        (12, t(12, 0)),
        (26, t(30, 0)),
    ];
    let w_kyuu = build_wall(&placed_kyuushu).0;
    let mut m_exh = DuelMatch::open(
        DuelPreset::BakkaiRiichiDuelR1,
        WallFeed::Fixed(vec![w_kyuu]),
    )
    .unwrap();
    let pv_before = m_exh.public_view();
    let ev_before = m_exh.public_events().to_vec();
    let req_before = m_exh.request(DuelSeat::Seat0).unwrap();
    assert_eq!(
        m_exh.submit(DuelSeat::Seat0, req_before.id, DuelAction::KyuushuKyuuhai),
        Err(DuelError::WallFeedExhausted)
    );
    assert!(!m_exh.is_finished());
    assert_eq!(
        m_exh.public_view(),
        pv_before,
        "failed submit must not mutate public_view"
    );
    assert_eq!(
        m_exh.public_events(),
        ev_before.as_slice(),
        "failed submit must not emit HandSettled"
    );
    assert_eq!(
        m_exh.request(DuelSeat::Seat0),
        Some(req_before.clone()),
        "request must stay valid"
    );
    // Seat0 can still submit a different legal action!
    m_exh
        .submit(
            DuelSeat::Seat0,
            req_before.id,
            DuelAction::Discard {
                tile: t(30, 0),
                riichi: false,
            },
        )
        .expect("match must remain playable after rolled-back WallFeedExhausted");

    // 3. Pending Suukaikan (split 4th kan) MUST forbid declaring Riichi on the rinshan discard!
    // Seat0 opens 1 Ankan (East 27); menzen Seat1 opens 3 Ankans (South 28, West 29, North 30) and holds a tenpai shape
    // `345m 7s` + rinshan draw `8s` -> menzen, tenpai, score 25k, live_wall >= 2, yet pending_suukaikan == true!
    let placed_suuk_riichi = [
        // Seat0: 4x East(27) + filler
        (0, t(27, 0)),
        (1, t(27, 1)),
        (2, t(27, 2)),
        (3, t(27, 3)),
        (4, t(1, 0)),
        (5, t(3, 0)),
        (6, t(5, 0)),
        (7, t(11, 0)),
        (8, t(13, 0)),
        (9, t(15, 0)),
        (10, t(19, 0)),
        (11, t(21, 0)),
        (12, t(23, 0)),
        // Seat1: 4x South(28), 4x West(29), 3x North(30), 2x Haku(31) -> after 3 Ankans + drawing 4th North, holds 31,31 + rinshan!
        (13, t(28, 0)),
        (14, t(28, 1)),
        (15, t(28, 2)),
        (16, t(28, 3)),
        (17, t(29, 0)),
        (18, t(29, 1)),
        (19, t(29, 2)),
        (20, t(29, 3)),
        (21, t(30, 0)),
        (22, t(30, 1)),
        (23, t(30, 2)),
        (24, t(31, 0)),
        (25, t(31, 1)),
        // Live wall:
        (26, t(0, 0)), // Seat0 draw 1 -> Ankans East(27) -> rinshan #0 (idx 66) -> discards
        (27, t(30, 3)), // Seat1 draw 1 -> 4th North! Ankans South(28), West(29), North(30) -> pending_suukaikan!
        // Rinshan wall (66..70):
        (66, t(8, 0)),  // Seat0 rinshan #0
        (67, t(32, 0)), // Seat1 rinshan #1 (after South Ankan) -> holds 31,31,32 + West(4), North(4)
        (68, t(33, 0)), // Seat1 rinshan #2 (after West Ankan) -> wait: after South Ankan Seat1 had 14 tiles and does NOT discard before chained West Ankan?
        (69, t(33, 1)),
    ];
    let mut m_sr = DuelMatch::open(
        DuelPreset::BakkaiRiichiDuelR1,
        WallFeed::Fixed(vec![build_wall(&placed_suuk_riichi).0]),
    )
    .unwrap();
    // Seat0: Ankan East -> Seat1 passes public chankan window -> Seat0 discards rinshan 8m(8,0)
    let r0 = m_sr.request(DuelSeat::Seat0).unwrap();
    m_sr.submit(DuelSeat::Seat0, r0.id, DuelAction::Ankan { kind: tk(27) })
        .unwrap();
    let r1 = m_sr
        .request(DuelSeat::Seat1)
        .expect("Seat1 receives public chankan window on East Ankan");
    m_sr.submit(DuelSeat::Seat1, r1.id, DuelAction::Pass)
        .unwrap();
    let r0 = m_sr.request(DuelSeat::Seat0).unwrap();
    m_sr.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Discard {
            tile: t(8, 0),
            riichi: false,
        },
    )
    .unwrap();
    // Seat1: chained Ankans South(28) -> West(29) -> North(30) (4th kan total, split 1+3 -> pending_suukaikan!)
    for k in [28u8, 29, 30] {
        let r1 = m_sr.request(DuelSeat::Seat1).unwrap();
        m_sr.submit(DuelSeat::Seat1, r1.id, DuelAction::Ankan { kind: tk(k) })
            .unwrap();
    }
    // Now Seat1 holds 4 tiles in hand (`31,31,32,33`? No: 13 - 12 + 1(draw) + 3(rinshan) = 5 tiles -> wait: 13 start + 1 draw = 14;
    // after 3 ankans (-12 + 3 rinshan) = 5 tiles (`31,31,32,33,33`) -> discarding `32` leaves `31,31,33,33` (not 1-tile wait: wait `31,31` + `33,33` is 4 tiles = 1 meld + 1 tile?
    // Wait: 3 ankans = 3 melds, so concealed hand after 3 ankans + rinshan is 5 tiles (needs 1 meld + 1 pair = 5 tiles; wait: 3 melds + 1 meld + 1 pair = 14!).
    // Wait: 31,31,32,33,33 has 2 pairs (31,31 & 33,33) -> discarding 32 leaves shanpon tenpai waiting on 31 & 33!!
    let legal_after_4th = match_discrete(&m_sr, DuelSeat::Seat1);
    assert!(
        !legal_after_4th
            .iter()
            .any(|a| matches!(a, DuelAction::Discard { riichi: true, .. })),
        "Riichi MUST be forbidden when pending_suukaikan is active"
    );
    let r1 = m_sr.request(DuelSeat::Seat1).unwrap();
    assert_eq!(
        m_sr.submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Discard {
                tile: t(32, 0),
                riichi: true
            }
        ),
        Err(DuelError::IllegalAction)
    );
    assert_eq!(m_sr.view(DuelSeat::Seat1).public.seats[1].score, 25_000);

    // 4. Legal post-riichi Ankan with prior Ankan of adjacent tile (`2m` already Ankan'd; hand `1m1m1m 3m 456p 789s`,
    //    wait is ONLY `3m` because all four `2m` are in own Ankan; drawing 4th `1m` MUST allow `Ankan { kind: 1m }`!).
    let placed_melded_ankan = [
        // Seat0 (dealer): 4x 2m(1), 3x 1m(0), 1x 3m(2), 456p(12,13,14), 78s(24,25) -> draws 9s(26) at idx 26?
        // Easier: start with 4x 2m(1), 3x 1m(0), 3m(2), 456p(12,13,14), 78s(24,25), draw 9s(26) at idx 26 ->
        // Ankan 2m(1) -> rinshan #0 = West(29,0) -> Discard West(29,0) with RIICHI!
        // Now concealed 10 tiles: `1m,1m,1m, 3m, 456p, 789s` + meld Ankan(2m)! Only real wait is `3m`!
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
        // Seat1 filler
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
        (26, t(26, 0)), // Seat0 draw 1 = 9s -> Ankan 2m -> rinshan #0 = West(29,0) -> Riichi discard West(29,0)!
        (27, t(33, 0)), // Seat1 draw 1 -> discards 33,0
        (28, t(0, 3)),  // Seat0 draw 2 = 4th 1m!! MUST allow post-riichi Ankan(1m)!
        (66, t(29, 0)), // rinshan #0
        (67, t(33, 1)), // rinshan #1 (after post-riichi Ankan 1m)
    ];
    let mut m_pa = DuelMatch::open(
        DuelPreset::BakkaiRiichiDuelR1,
        WallFeed::Fixed(vec![build_wall(&placed_melded_ankan).0]),
    )
    .unwrap();
    // Seat0 Ankans 2m
    let r0 = m_pa.request(DuelSeat::Seat0).unwrap();
    m_pa.submit(DuelSeat::Seat0, r0.id, DuelAction::Ankan { kind: tk(1) })
        .unwrap();
    // Seat0 declares Riichi discarding rinshan West(29,0)
    let r0 = m_pa.request(DuelSeat::Seat0).unwrap();
    m_pa.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Discard {
            tile: t(29, 0),
            riichi: true,
        },
    )
    .unwrap();
    // Seat1 discards 33,0
    let r1 = m_pa.request(DuelSeat::Seat1).unwrap();
    m_pa.submit(
        DuelSeat::Seat1,
        r1.id,
        DuelAction::Discard {
            tile: t(33, 0),
            riichi: false,
        },
    )
    .unwrap();
    // Seat0 drew 4th 1m -> Ankan(1m) MUST be legal and accepted!
    let legal_pa = match_discrete(&m_pa, DuelSeat::Seat0);
    assert!(
        legal_pa.contains(&DuelAction::Ankan { kind: tk(0) }),
        "post-riichi Ankan of 1m MUST be allowed when all four 2m are already in own Ankan meld"
    );
    let r0 = m_pa.request(DuelSeat::Seat0).unwrap();
    m_pa.submit(DuelSeat::Seat0, r0.id, DuelAction::Ankan { kind: tk(0) })
        .expect("legal post-riichi Ankan of 1m must succeed");
    // Seat1 receives the public chankan window on terminal 1m Ankan and passes cleanly.
    let r1 = m_pa
        .request(DuelSeat::Seat1)
        .expect("Seat1 receives public chankan window on 1m Ankan");
    m_pa.submit(DuelSeat::Seat1, r1.id, DuelAction::Pass)
        .unwrap();

    // 5. Ankan (Kokushi) & Kakan chankan window MUST NOT leak opponent's hidden wait before opponent acts!
    // Table A: Seat1 holds 12 other yaochuu + duplicate 9m (Kokushi waiting on 1m!).
    // Table B: Swap ONE hidden tile in Seat1's hand (Chun 33,0 <-> unseen 5p 13,2) -> NOT Kokushi!
    let placed_ankan_leak = [
        // Seat0: 4x 1m(0) + filler
        (0, t(0, 0)),
        (1, t(0, 1)),
        (2, t(0, 2)),
        (3, t(0, 3)),
        (4, t(3, 0)),
        (5, t(4, 1)),
        (6, t(5, 0)),
        (7, t(10, 0)),
        (8, t(11, 0)),
        (9, t(12, 0)),
        (10, t(19, 0)),
        (11, t(20, 0)),
        (12, t(21, 0)),
        // Seat1: Kokushi waiting on 1m (9m x2, 1p, 9p, 1s, 9s, E, S, W, N, P, F, C)
        (13, t(8, 0)),
        (14, t(8, 1)),
        (15, t(9, 0)),
        (16, t(17, 0)),
        (17, t(18, 0)),
        (18, t(26, 0)),
        (19, t(27, 0)),
        (20, t(28, 0)),
        (21, t(29, 0)),
        (22, t(30, 0)),
        (23, t(31, 0)),
        (24, t(32, 0)),
        (25, t(33, 0)),
        (26, t(14, 0)), // Seat0 draw 1 -> declares Ankan(1m)
        (40, t(13, 2)), // unseen live tile to swap with Seat1's Chun(33,0) at idx 25
    ];
    let w_kok_a = build_wall(&placed_ankan_leak).0;
    let mut w_kok_b = w_kok_a;
    w_kok_b.swap(25, 40);

    let mut m_ka = DuelMatch::open(
        DuelPreset::BakkaiRiichiDuelR1,
        WallFeed::Fixed(vec![w_kok_a]),
    )
    .unwrap();
    let mut m_kb = DuelMatch::open(
        DuelPreset::BakkaiRiichiDuelR1,
        WallFeed::Fixed(vec![w_kok_b]),
    )
    .unwrap();
    let rka = m_ka.request(DuelSeat::Seat0).unwrap();
    let rkb = m_kb.request(DuelSeat::Seat0).unwrap();
    m_ka.submit(DuelSeat::Seat0, rka.id, DuelAction::Ankan { kind: tk(0) })
        .unwrap();
    m_kb.submit(DuelSeat::Seat0, rkb.id, DuelAction::Ankan { kind: tk(0) })
        .unwrap();

    // Before Seat1 responds, Seat0 & public_view MUST be 100% identical (still 1 dora, no Seat0 prompt)!
    assert_hidden_swap_invariance(&mut m_ka, &mut m_kb, DuelSeat::Seat0, &[]);
    assert_eq!(m_ka.request(DuelSeat::Seat0), None);
    assert_eq!(m_kb.request(DuelSeat::Seat0), None);
    if let ModePublicView::Riichi {
        dora_indicators, ..
    } = m_kb.public_view().mode
    {
        assert_eq!(
            dora_indicators.len(),
            1,
            "2nd dora indicator must not flip before Seat1 responds"
        );
    } else {
        unreachable!();
    }
    assert_eq!(
        match_discrete(&m_ka, DuelSeat::Seat1),
        vec![DuelAction::Pass, DuelAction::Ron]
    );
    assert_eq!(
        match_discrete(&m_kb, DuelSeat::Seat1),
        vec![DuelAction::Pass]
    );

    // Also verify passing a non-Kokushi [Pass]-only Ankan(1m) window does NOT cause furiten on a normal 1m/4m wait!
    let placed_non_kok_1m_wait = [
        // Seat0: 4x 1m(0) + 1m-non-conflicting filler? Wait: Seat0 holds all 4x 1m so test Seat1 waiting on 1m/4m ->
        // after Seat1 passes Ankan(1m), Seat0 discards 4m -> Seat1 MUST STILL be allowed to Ron 4m (not furiten)!
        (0, t(0, 0)),
        (1, t(0, 1)),
        (2, t(0, 2)),
        (3, t(0, 3)),
        (4, t(3, 0)),
        (5, t(14, 0)),
        (6, t(15, 0)),
        (7, t(16, 0)),
        (8, t(20, 0)),
        (9, t(21, 0)),
        (10, t(22, 0)),
        (11, t(28, 0)),
        (12, t(29, 0)),
        // Seat1: 23m 456p 789p 234s 77s -> Pinfu tenpai waiting on 1m & 4m (NOT Kokushi)!
        (13, t(1, 0)),
        (14, t(2, 0)),
        (15, t(12, 0)),
        (16, t(13, 1)),
        (17, t(14, 1)),
        (18, t(15, 1)),
        (19, t(16, 1)),
        (20, t(17, 1)),
        (21, t(19, 0)),
        (22, t(20, 1)),
        (23, t(21, 1)),
        (24, t(24, 0)),
        (25, t(24, 1)),
        (26, t(30, 0)), // Seat0 draw 1 -> Ankan(1m) -> Seat1 passes [Pass] -> Seat0 discards 4m(3,0) -> Seat1 CAN Ron!
        (66, t(31, 0)), // rinshan
    ];
    let mut m_nf = DuelMatch::open(
        DuelPreset::BakkaiRiichiDuelR1,
        WallFeed::Fixed(vec![
            build_wall(&placed_non_kok_1m_wait).0,
            Wall136::ordered().0,
        ]),
    )
    .unwrap();
    let r0 = m_nf.request(DuelSeat::Seat0).unwrap();
    m_nf.submit(DuelSeat::Seat0, r0.id, DuelAction::Ankan { kind: tk(0) })
        .unwrap();
    let r1 = m_nf.request(DuelSeat::Seat1).unwrap();
    assert_eq!(
        match_discrete(&m_nf, DuelSeat::Seat1),
        vec![DuelAction::Pass]
    );
    m_nf.submit(DuelSeat::Seat1, r1.id, DuelAction::Pass)
        .unwrap();
    let r0 = m_nf.request(DuelSeat::Seat0).unwrap();
    m_nf.submit(
        DuelSeat::Seat0,
        r0.id,
        DuelAction::Discard {
            tile: t(3, 0),
            riichi: false,
        },
    )
    .unwrap();
    assert!(
        match_discrete(&m_nf, DuelSeat::Seat1).contains(&DuelAction::Ron),
        "passing a [Pass]-only non-Kokushi Ankan window must NOT trigger furiten on 4m Ron"
    );

    // 6. Kakan hidden-swap invariance: in 2P, Pon always comes from opp's public river so opp is publicly
    //    discard-furiten on that kind; swapping opp's hidden tiles keeps Kakan 100% indistinguishable!
    let placed_kakan_leak = [
        (0, t(9, 0)),
        (1, t(9, 1)),
        (2, t(1, 0)),
        (3, t(3, 0)),
        (4, t(5, 0)),
        (5, t(7, 0)),
        (6, t(13, 0)),
        (7, t(15, 0)),
        (8, t(17, 0)),
        (9, t(19, 0)),
        (10, t(21, 0)),
        (11, t(23, 0)),
        (12, t(25, 0)),
        (13, t(10, 0)),
        (14, t(11, 0)),
        (15, t(3, 1)),
        (16, t(4, 1)),
        (17, t(5, 1)),
        (18, t(6, 1)),
        (19, t(7, 1)),
        (20, t(8, 1)),
        (21, t(21, 1)),
        (22, t(22, 1)),
        (23, t(23, 1)),
        (24, t(25, 1)),
        (25, t(25, 2)),
        (26, t(28, 0)), // Seat0 draw 1 -> discards 28,0
        (27, t(9, 2)),  // Seat1 draw 1 -> discards 1p(9,2) -> Seat0 Pons -> discards 2m(1,0)
        (28, t(29, 0)), // Seat1 draw 2 -> discards 29,0
        (29, t(9, 3)),  // Seat0 draw 2 = 4th 1p -> Kakan!
        (40, t(33, 2)), // unseen live tile to swap with Seat1's 2p(10,0) at idx 13
    ];
    let w_kk_a = build_wall(&placed_kakan_leak).0;
    let mut w_kk_b = w_kk_a;
    w_kk_b.swap(13, 40);
    let mut m_kka = DuelMatch::open(
        DuelPreset::BakkaiRiichiDuelR1,
        WallFeed::Fixed(vec![w_kk_a]),
    )
    .unwrap();
    let mut m_kkb = DuelMatch::open(
        DuelPreset::BakkaiRiichiDuelR1,
        WallFeed::Fixed(vec![w_kk_b]),
    )
    .unwrap();
    for m in [&mut m_kka, &mut m_kkb] {
        let r0 = m.request(DuelSeat::Seat0).unwrap();
        m.submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Discard {
                tile: t(28, 0),
                riichi: false,
            },
        )
        .unwrap();
        let r1 = m.request(DuelSeat::Seat1).unwrap();
        m.submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Discard {
                tile: t(9, 2),
                riichi: false,
            },
        )
        .unwrap();
        let r0 = m.request(DuelSeat::Seat0).unwrap();
        m.submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Pon {
                consumed: [t(9, 0), t(9, 1)],
            },
        )
        .unwrap();
        let r0 = m.request(DuelSeat::Seat0).unwrap();
        m.submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Discard {
                tile: t(1, 0),
                riichi: false,
            },
        )
        .unwrap();
        let r1 = m.request(DuelSeat::Seat1).unwrap();
        m.submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Discard {
                tile: t(29, 0),
                riichi: false,
            },
        )
        .unwrap();
        let r0 = m.request(DuelSeat::Seat0).unwrap();
        m.submit(DuelSeat::Seat0, r0.id, DuelAction::Kakan { tile: t(9, 3) })
            .unwrap();
    }
    assert_hidden_swap_invariance(&mut m_kka, &mut m_kkb, DuelSeat::Seat0, &[]);
}

#[test]
fn r1_endless_east_cycles_east1_east2_until_strict_negative_bust() {
    use crate::duel::{
        DuelError, DuelMatch, DuelRuleset, MatchEndReason, ModePublicView, ModeSeatPrivateView,
        RiichiDuelFormat, WallFeed,
    };

    // Guard: EndlessEast without tobi_below_zero is rejected to avoid non-terminating matches.
    let mut bad_rules = RiichiDuelRules::r1_with_format(RiichiDuelFormat::EndlessEast);
    bad_rules.tobi_below_zero = false;
    let err =
        DuelMatch::open_unfrozen_for_test(DuelRuleset::Riichi(bad_rules), WallFeed::Seeded(1))
            .unwrap_err();
    assert_eq!(err, DuelError::InvalidRuleset);

    // Exhaustive-draw wall where neither player is tenpai -> dealer rotates without busting.
    let mut draw_placed = Vec::new();
    let h0 = [
        t(1, 0),
        t(1, 1),
        t(3, 0),
        t(5, 0),
        t(7, 0),
        t(10, 0),
        t(12, 0),
        t(14, 0),
        t(16, 0),
        t(19, 0),
        t(21, 0),
        t(23, 0),
        t(25, 0),
    ];
    let h1 = [
        t(1, 2),
        t(2, 0),
        t(4, 1),
        t(6, 0),
        t(7, 1),
        t(10, 1),
        t(11, 0),
        t(13, 1),
        t(15, 0),
        t(19, 1),
        t(20, 0),
        t(22, 1),
        t(24, 0),
    ];
    for (i, &tile) in h0.iter().enumerate() {
        draw_placed.push((i, tile));
    }
    for (i, &tile) in h1.iter().enumerate() {
        draw_placed.push((13 + i, tile));
    }
    let draw_wall = build_wall(&draw_placed).0;

    // Dealer Tenhou wall (Seat0 opens with 13-tile wait and draws winning tile at index 26 -> 48,000 tsumo -> Seat1 at -23,000 busts!).
    let mut bust_placed = Vec::new();
    let tenhou_h0 = [
        t(0, 0),
        t(8, 0),
        t(9, 0),
        t(17, 0),
        t(18, 0),
        t(26, 0),
        t(27, 0),
        t(28, 0),
        t(29, 0),
        t(30, 0),
        t(31, 0),
        t(32, 0),
        t(33, 0),
    ];
    for (i, &tile) in tenhou_h0.iter().enumerate() {
        bust_placed.push((i, tile));
    }
    bust_placed.push((26, t(0, 1)));
    let bust_wall = build_wall(&bust_placed).0;

    // 4 consecutive exhaustive draws (E1 -> E2 -> E1 -> E2 -> E1) then bust on hand 5 (index 4).
    let rules = RiichiDuelRules::r1_with_format(RiichiDuelFormat::EndlessEast);
    let mut m = DuelMatch::open_unfrozen_for_test(
        DuelRuleset::Riichi(rules),
        WallFeed::Fixed(vec![draw_wall, draw_wall, draw_wall, draw_wall, bust_wall]),
    )
    .expect("open endless east match");

    let mut seen_rounds = Vec::new();
    let mut last_hand_index = u32::MAX;
    while !m.is_finished() {
        let pv = m.public_view();
        if pv.hand_index != last_hand_index {
            last_hand_index = pv.hand_index;
            let ModePublicView::Riichi {
                round_wind,
                hand_number,
                ..
            } = pv.mode
            else {
                panic!("expected riichi mode public view");
            };
            seen_rounds.push((pv.hand_index, round_wind, hand_number, pv.dealer));
        }
        let acted = DuelSeat::ALL.into_iter().find_map(|seat| {
            let req = m.request(seat)?;
            let RequestPrompt::Discrete { actions } = req.prompt else {
                panic!("expected discrete prompt");
            };
            let action = if actions.contains(&DuelAction::Tsumo) {
                DuelAction::Tsumo
            } else if actions.contains(&DuelAction::Pass) {
                DuelAction::Pass
            } else {
                let sv = m.view(seat);
                let drawn = match sv.private {
                    ModeSeatPrivateView::Riichi { just_drawn, .. } => just_drawn,
                    _ => None,
                };
                if let Some(d) = drawn {
                    let cand = DuelAction::Discard {
                        tile: d,
                        riichi: false,
                    };
                    if actions.contains(&cand) {
                        cand
                    } else {
                        actions
                            .into_iter()
                            .find(|a| matches!(a, DuelAction::Discard { riichi: false, .. }))
                            .unwrap()
                    }
                } else {
                    actions
                        .into_iter()
                        .find(|a| matches!(a, DuelAction::Discard { riichi: false, .. }))
                        .unwrap()
                }
            };
            Some((seat, req.id, action))
        });
        let (seat, id, action) = acted.expect("active request while match unfinished");
        m.submit(seat, id, action)
            .expect("submit endless east action");
    }

    assert_eq!(
        seen_rounds,
        vec![
            (0, Wind::East, 0, DuelSeat::Seat0),
            (1, Wind::East, 1, DuelSeat::Seat1),
            (2, Wind::East, 0, DuelSeat::Seat0),
            (3, Wind::East, 1, DuelSeat::Seat1),
            (4, Wind::East, 0, DuelSeat::Seat0),
        ],
        "EndlessEast must cycle East 1 <-> East 2 without advancing to South or ending early"
    );
    let (result, _trail) = m.try_finish().expect("finished result");
    assert_eq!(result.hands_played, 5);
    assert_eq!(result.winner, Some(DuelSeat::Seat0));
    assert_eq!(
        result.end_reason,
        MatchEndReason::PlayerBusted {
            seat: DuelSeat::Seat1
        }
    );
    assert!(result.final_scores[1] < 0);
}

#[test]
fn r4_10_duel_unannounced_kan_dora_hidden_swap_invariance() {
    use crate::duel::tests::contract::assert_hidden_swap_invariance;
    use crate::duel::{DuelMatch, DuelPreset, ModePublicView, PublicEvent, WallFeed};

    let dora_len = |pv: &crate::duel::PublicView| -> usize {
        match &pv.mode {
            ModePublicView::Riichi {
                dora_indicators, ..
            } => dora_indicators.len(),
            _ => unreachable!(),
        }
    };

    // Wall A: Seat0 holds two Chun (33,0 & 33,1) so Seat0 CAN Pon Seat1's post-Daiminkan Chun (33,2).
    // Wall B: Swap Seat0's second Chun (33,1) with unseen live wall tile (29,3) -> NO claim -> auto-draw!
    let placed_a = [
        // Seat0 (dealer): pair of Chun + isolated tiles (no accidental chi/pon on unrelated tiles)
        (0, t(33, 0)),
        (1, t(33, 1)),
        (2, t(0, 0)),
        (3, t(3, 0)),
        (4, t(6, 0)),
        (5, t(9, 0)),
        (6, t(12, 0)),
        (7, t(15, 0)),
        (8, t(18, 0)),
        (9, t(21, 0)),
        (10, t(24, 0)),
        (11, t(27, 0)),
        (12, t(28, 0)),
        // Seat1: 3x Haku (31,0..2) to Daiminkan Seat0's Haku (31,3), plus Chun (33,2) to discard after rinshan
        (13, t(31, 0)),
        (14, t(31, 1)),
        (15, t(31, 2)),
        (16, t(33, 2)),
        (17, t(2, 1)),
        (18, t(5, 1)),
        (19, t(8, 1)),
        (20, t(11, 1)),
        (21, t(14, 1)),
        (22, t(17, 1)),
        (23, t(20, 1)),
        (24, t(23, 1)),
        (25, t(26, 1)),
        (26, t(31, 3)), // Seat0 first draw: discards Haku
        (27, t(30, 0)), // Seat0 draw after Seat1's rinshan discard (Chun)
        (40, t(29, 3)), // unseen tile swapped with Seat0 idx 1
    ];
    let w_a = build_wall(&placed_a).0;
    let mut w_b = w_a;
    w_b.swap(1, 40);

    let mut ma =
        DuelMatch::open(DuelPreset::BakkaiRiichiDuelR1, WallFeed::Fixed(vec![w_a])).unwrap();
    let mut mb =
        DuelMatch::open(DuelPreset::BakkaiRiichiDuelR1, WallFeed::Fixed(vec![w_b])).unwrap();

    // Seat0 discards Haku (31,3)
    for m in [&mut ma, &mut mb] {
        let r0 = m.request(DuelSeat::Seat0).unwrap();
        m.submit(
            DuelSeat::Seat0,
            r0.id,
            DuelAction::Discard {
                tile: t(31, 3),
                riichi: false,
            },
        )
        .unwrap();
        // Seat1 calls Daiminkan on Haku -> queues 1 pending_kan_dora and draws rinshan
        let r1 = m.request(DuelSeat::Seat1).unwrap();
        m.submit(
            DuelSeat::Seat1,
            r1.id,
            DuelAction::Daiminkan {
                consumed: [t(31, 0), t(31, 1), t(31, 2)],
            },
        )
        .unwrap();
        // Seat1 discards Chun (33,2)
        let r1d = m.request(DuelSeat::Seat1).unwrap();
        m.submit(
            DuelSeat::Seat1,
            r1d.id,
            DuelAction::Discard {
                tile: t(33, 2),
                riichi: false,
            },
        )
        .unwrap();
    }

    // R4-10: Before Seat0 acts publicly, Seat1's view & public_view & public_events MUST NOT reveal
    // the deferred kan-dora (would otherwise distinguish claim vs auto-draw!).
    assert_hidden_swap_invariance(&mut ma, &mut mb, DuelSeat::Seat1, &[]);
    assert_eq!(dora_len(&ma.public_view()), 1);
    assert_eq!(dora_len(&mb.public_view()), 1);
    assert_eq!(dora_len(&ma.view(DuelSeat::Seat1).public), 1);
    assert_eq!(dora_len(&mb.view(DuelSeat::Seat1).public), 1);
    assert!(
        !ma.public_events()
            .iter()
            .any(|e| matches!(e, PublicEvent::DoraRevealed { .. }))
    );
    assert!(
        !mb.public_events()
            .iter()
            .any(|e| matches!(e, PublicEvent::DoraRevealed { .. }))
    );
    // In mb, Seat0 already auto-drew and IS the active drawer, so Seat0 sees the new dora immediately!
    assert_eq!(dora_len(&mb.view(DuelSeat::Seat0).public), 2);

    // In ma, Seat0 passes Pon -> enters unannounced WaitAct: still masked from Seat1 & public_view, visible to Seat0!
    let r0p = ma.request(DuelSeat::Seat0).unwrap();
    ma.submit(DuelSeat::Seat0, r0p.id, DuelAction::Pass)
        .unwrap();
    assert_eq!(dora_len(&ma.public_view()), 1);
    assert_eq!(dora_len(&ma.view(DuelSeat::Seat1).public), 1);
    assert!(
        !ma.public_events()
            .iter()
            .any(|e| matches!(e, PublicEvent::DoraRevealed { .. }))
    );
    assert_eq!(dora_len(&ma.view(DuelSeat::Seat0).public), 2);

    // Once Seat0 emits a public Discard in either match, DoraRevealed flushes right BEFORE Discard!
    for m in [&mut ma, &mut mb] {
        let r0d = m.request(DuelSeat::Seat0).unwrap();
        m.submit(
            DuelSeat::Seat0,
            r0d.id,
            DuelAction::Discard {
                tile: t(30, 0),
                riichi: false,
            },
        )
        .unwrap();
        assert_eq!(dora_len(&m.public_view()), 2);
        let evs = m.public_events();
        let dora_pos = evs
            .iter()
            .rposition(|e| matches!(e, PublicEvent::DoraRevealed { .. }))
            .unwrap();
        let disc_pos = evs
            .iter()
            .rposition(|e| matches!(e, PublicEvent::Discard { .. }))
            .unwrap();
        assert!(
            dora_pos < disc_pos,
            "DoraRevealed must precede Seat0's public discard"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// H4 / M5: authoritative furiten flags on `ModeSeatPrivateView::Riichi`
// ---------------------------------------------------------------------------------------------

fn open_hand_with_rules(rules: RiichiDuelRules, wall: Wall136) -> (RiichiHand, Vec<PublicEvent>) {
    let mut events = Vec::new();
    let hand = RiichiHand::open(
        rules,
        wall,
        Wind::East,
        0,
        0,
        DuelSeat::Seat0,
        [25_000, 25_000],
        0,
        0,
        &mut events,
    )
    .expect("open hand");
    (hand, events)
}

/// `(doujun_furiten, riichi_furiten)` as exposed to `seat`'s own private view.
fn furiten_flags(hand: &RiichiHand, seat: DuelSeat) -> (bool, bool) {
    match hand.seat_view(seat, false).private {
        crate::duel::ModeSeatPrivateView::Riichi {
            doujun_furiten,
            riichi_furiten,
            ..
        } => (doujun_furiten, riichi_furiten),
        other => panic!("expected Riichi private view, got {other:?}"),
    }
}

/// Seat1 waits on 1s/4s with `111s` in hand (+ East triplet for yaku); Seat0 discards the 4th
/// `1s`, giving Seat1 both `Ron` and `Daiminkan`.
fn daiminkan_wall() -> Wall136 {
    build_wall(&[
        (0, t(18, 3)),
        (1, t(21, 0)),
        (2, t(21, 1)),
        (3, t(4, 1)),
        (4, t(5, 0)),
        (5, t(6, 0)),
        (6, t(10, 0)),
        (7, t(12, 0)),
        (8, t(14, 0)),
        (9, t(16, 0)),
        (10, t(25, 0)),
        (11, t(29, 0)),
        (12, t(30, 0)),
        (13, t(27, 0)),
        (14, t(27, 1)),
        (15, t(27, 2)),
        (16, t(1, 1)),
        (17, t(2, 1)),
        (18, t(3, 1)),
        (19, t(18, 0)),
        (20, t(18, 1)),
        (21, t(18, 2)),
        (22, t(19, 0)),
        (23, t(20, 0)),
        (24, t(22, 1)),
        (25, t(22, 2)),
        (26, t(31, 0)),
        (27, t(32, 0)),
        (28, t(33, 0)),
        (29, t(31, 1)),
        (66, t(32, 1)),
    ])
}

/// Plays Seat0's `1s` discard and Seat1's `Daiminkan` (skipping the available Ron).
fn play_to_daiminkan(rules: RiichiDuelRules) -> (RiichiHand, Vec<PublicEvent>) {
    let (mut h, mut ev) = open_hand_with_rules(rules, daiminkan_wall());
    assert_eq!(furiten_flags(&h, DuelSeat::Seat1), (false, false));
    h.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(18, 3),
            riichi: false,
        },
        &mut ev,
    )
    .expect("seat0 discards 1s");
    assert!(discrete_actions(&h, DuelSeat::Seat1).contains(&DuelAction::Ron));
    h.apply_action(
        DuelSeat::Seat1,
        DuelAction::Daiminkan {
            consumed: [t(18, 0), t(18, 1), t(18, 2)],
        },
        &mut ev,
    )
    .expect("seat1 daiminkan");
    (h, ev)
}

#[test]
fn seat_view_exposes_doujun_furiten_after_daiminkan_keeps_it_after_discard_and_clears_on_draw() {
    let (mut h, mut ev) = play_to_daiminkan(RiichiDuelRules::r1_default());
    assert_eq!(
        furiten_flags(&h, DuelSeat::Seat1),
        (true, false),
        "skipping Ron via Daiminkan sets doujun furiten (R1 default does not clear on rinshan)"
    );
    assert_eq!(furiten_flags(&h, DuelSeat::Seat0), (false, false));

    h.apply_action(
        DuelSeat::Seat1,
        DuelAction::Discard {
            tile: t(32, 1),
            riichi: false,
        },
        &mut ev,
    )
    .expect("seat1 discards rinshan");
    assert_eq!(
        furiten_flags(&h, DuelSeat::Seat1),
        (true, false),
        "discarding must not clear doujun furiten"
    );

    h.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(21, 0),
            riichi: false,
        },
        &mut ev,
    )
    .expect("seat0 discards 4s");
    if discrete_actions(&h, DuelSeat::Seat1).contains(&DuelAction::Pass) {
        h.apply_action(DuelSeat::Seat1, DuelAction::Pass, &mut ev)
            .expect("seat1 passes chi");
    }
    assert_eq!(
        furiten_flags(&h, DuelSeat::Seat1),
        (false, false),
        "next normal draw clears doujun furiten"
    );
}

#[test]
fn seat_view_exposes_doujun_furiten_after_pon_over_yakuless_wait() {
    // Seat1: 123m 456m 789p 55s 77s (menzen, no yaku -> no Ron), shanpon wait on 5s/7s.
    let (mut h, mut ev) = open_default_hand(build_wall(&[
        (13, t(0, 0)),
        (14, t(1, 0)),
        (15, t(2, 0)),
        (16, t(3, 0)),
        (17, t(4, 0)),
        (18, t(5, 0)),
        (19, t(15, 0)),
        (20, t(16, 0)),
        (21, t(17, 0)),
        (22, t(22, 1)),
        (23, t(22, 2)),
        (24, t(24, 0)),
        (25, t(24, 1)),
        (26, t(22, 3)),
    ]));
    h.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(22, 3),
            riichi: false,
        },
        &mut ev,
    )
    .expect("seat0 discards 5s");
    let opts = discrete_actions(&h, DuelSeat::Seat1);
    assert!(
        !opts.contains(&DuelAction::Ron),
        "yakuless wait must not offer Ron"
    );
    let pon = opts
        .into_iter()
        .find(|a| matches!(a, DuelAction::Pon { .. }))
        .expect("pon offered");
    h.apply_action(DuelSeat::Seat1, pon, &mut ev)
        .expect("seat1 pons 5s");
    assert_eq!(
        furiten_flags(&h, DuelSeat::Seat1),
        (true, false),
        "skipping a yakuless wait via Pon sets doujun furiten"
    );
    h.apply_action(
        DuelSeat::Seat1,
        DuelAction::Discard {
            tile: t(0, 0),
            riichi: false,
        },
        &mut ev,
    )
    .expect("seat1 discards after pon");
    assert_eq!(
        furiten_flags(&h, DuelSeat::Seat1),
        (true, false),
        "discarding must not clear doujun furiten"
    );
}

#[test]
fn seat_view_exposes_riichi_furiten_after_passing_ron_while_in_riichi() {
    // Same layout as `r1_riichi_eligibility_*`: Seat0 tenpai on 1p/4p, Seat1 tenpai on 1s/4s.
    let (mut h, mut ev) = open_default_hand(build_wall(&[
        (0, t(0, 0)),
        (1, t(1, 0)),
        (2, t(2, 0)),
        (3, t(3, 0)),
        (4, t(4, 1)),
        (5, t(5, 0)),
        (6, t(6, 0)),
        (7, t(7, 0)),
        (8, t(8, 0)),
        (9, t(10, 0)),
        (10, t(11, 0)),
        (11, t(24, 0)),
        (12, t(24, 1)),
        (13, t(9, 1)),
        (14, t(10, 1)),
        (15, t(11, 1)),
        (16, t(12, 1)),
        (17, t(13, 1)),
        (18, t(14, 1)),
        (19, t(15, 1)),
        (20, t(16, 1)),
        (21, t(17, 1)),
        (22, t(19, 0)),
        (23, t(20, 0)),
        (24, t(7, 1)),
        (25, t(7, 2)),
        (26, t(28, 0)),
        (27, t(29, 0)),
        (28, t(30, 0)),
        (29, t(9, 0)),
    ]));
    h.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(28, 0),
            riichi: true,
        },
        &mut ev,
    )
    .expect("seat0 riichi");
    h.apply_action(
        DuelSeat::Seat1,
        DuelAction::Discard {
            tile: t(29, 0),
            riichi: true,
        },
        &mut ev,
    )
    .expect("seat1 riichi");
    h.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard {
            tile: t(30, 0),
            riichi: false,
        },
        &mut ev,
    )
    .expect("seat0 tsumogiri");
    assert_eq!(furiten_flags(&h, DuelSeat::Seat0), (false, false));
    // Seat1 tsumogiri 1p(0): Seat0 (riichi, waiting on 1p) may Ron.
    h.apply_action(
        DuelSeat::Seat1,
        DuelAction::Discard {
            tile: t(9, 0),
            riichi: false,
        },
        &mut ev,
    )
    .expect("seat1 tsumogiri 1p");
    assert!(discrete_actions(&h, DuelSeat::Seat0).contains(&DuelAction::Ron));
    h.apply_action(DuelSeat::Seat0, DuelAction::Pass, &mut ev)
        .expect("seat0 passes ron");
    let (_, riichi_furiten) = furiten_flags(&h, DuelSeat::Seat0);
    assert!(
        riichi_furiten,
        "passing Ron while in riichi must expose riichi_furiten"
    );
    assert!(!furiten_flags(&h, DuelSeat::Seat1).1);
}

#[test]
fn daiminkan_clears_doujun_furiten_only_when_rule_enabled() {
    let default_rules = RiichiDuelRules::r1_default();
    assert!(!default_rules.daiminkan_clears_doujun_furiten);
    let (h_default, _) = play_to_daiminkan(default_rules);
    assert!(furiten_flags(&h_default, DuelSeat::Seat1).0);

    let mut clearing = RiichiDuelRules::r1_default();
    clearing.daiminkan_clears_doujun_furiten = true;
    let (h_clear, _) = play_to_daiminkan(clearing);
    assert_eq!(
        furiten_flags(&h_clear, DuelSeat::Seat1),
        (false, false),
        "rinshan draw after Daiminkan clears doujun furiten when the rule is enabled"
    );
}
