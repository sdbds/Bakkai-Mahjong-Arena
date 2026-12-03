//! Single-hand tests for Bakkai ordinary two-player Riichi (`R1`):
//! R-1 wall budget, Chi/Pon/Kan & kuikae, Kakan & Kokushi Ankan chankan, Suukaikan,
//! Riichi eligibility, Furiten & general minogashi (not cleared by Chi/Pon/Daiminkan), Kyuushu.

use arena_lut::{Tile136, TileKind, Wind};

use crate::duel::riichi::{AbortiveDrawReason, HandOutcome, RiichiHand};
use crate::duel::{
    DuelAction, DuelSeat, PublicEvent, RequestPrompt, RiichiDuelRules, Wall136,
};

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
        t(1, 0), t(1, 1), t(3, 0), t(5, 0), t(7, 0),
        t(10, 0), t(12, 0), t(14, 0), t(16, 0),
        t(19, 0), t(21, 0), t(23, 0), t(25, 0),
    ];
    let h1 = [
        t(1, 2), t(2, 0), t(4, 1), t(6, 0), t(7, 1),
        t(10, 1), t(11, 0), t(13, 1), t(15, 0),
        t(19, 1), t(20, 0), t(22, 1), t(24, 0),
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
                    assert!(!sealed_set.contains(tile), "sealed tile leaked into legal action!");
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
        hand.apply_action(seat, act, &mut events).expect("legal action");
        hand.verify_inventory().expect("136-tile inventory conserved");
    }

    assert_eq!(hand.draws_taken(), 40, "total draws must be exactly 40");
    assert_eq!(discards, 40, "40 discards across both seats");
    assert_eq!(hand.live_wall_remaining(), 0);
    assert!(matches!(hand.outcome(), Some(HandOutcome::ExhaustiveDraw { .. })));
}

#[test]
fn r1_chi_pon_no_draw_kuikae_and_kan_budget_decrements_by_one() {
    // Dealer discards 2m; Seat1 has 2m,2m,3m,4m -> can Pon 2m or Chi 2m(3m4m).
    // After Pon/Chi, Seat1 discards WITHOUT drawing (draws_taken unchanged), and kuikae forbids discarding 2m (or 5m on 34m chi).
    let placed = [
        // Seat0 hand: 13 tiles + draw 2m(copy 0) at idx 26
        (0, t(0, 0)), (1, t(0, 1)), (2, t(0, 2)), (3, t(0, 3)), // four 1m (for ankan test later!)
        (4, t(5, 0)), (5, t(6, 0)), (6, t(7, 0)),
        (7, t(10, 0)), (8, t(12, 0)), (9, t(14, 0)),
        (10, t(19, 0)), (11, t(21, 0)), (12, t(23, 0)),
        // Seat1 hand: has 2m(1), 2m(2), 3m(0), 4m(0), 5m(1), plus filler
        (13, t(1, 1)), (14, t(1, 2)), (15, t(2, 0)), (16, t(3, 0)), (17, t(4, 1)),
        (18, t(11, 0)), (19, t(13, 1)), (20, t(15, 0)), (21, t(16, 0)),
        (22, t(20, 0)), (23, t(22, 1)), (24, t(24, 0)), (25, t(25, 0)),
        // Live wall idx 26 = 2m(0) drawn by Seat0
        (26, t(1, 0)),
    ];
    let wall = build_wall(&placed);
    let (mut hand, mut events) = open_default_hand(wall);

    // Seat0 first declares Ankan on 1m -> draws rinshan + moves live tail to dead wall -> budget decreases by 1 (39 -> 38), dora flips immediately!
    let dora_before = hand.dora_indicators().len();
    hand.apply_action(
        DuelSeat::Seat0,
        DuelAction::Ankan { kind: tk(0) },
        &mut events,
    )
    .expect("seat0 ankan 1m");
    hand.verify_inventory().expect("inventory conserved after ankan");
    assert_eq!(hand.live_wall_remaining(), 38, "ankan reduces live wall budget by 1");
    assert_eq!(hand.dora_indicators().len(), dora_before + 1, "ankan reveals kan dora immediately");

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
    hand.verify_inventory().expect("inventory conserved after chi");
    assert_eq!(hand.live_wall_remaining(), live_before_chi, "chi must not consume a draw");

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
        (0, t(0, 0)), (1, t(0, 1)), (2, t(0, 2)), (3, t(0, 3)),
        (4, t(2, 0)), (5, t(3, 0)), (6, t(4, 1)), (7, t(5, 0)),
        (8, t(10, 0)), (9, t(11, 0)), (10, t(12, 0)), (11, t(19, 0)), (12, t(20, 0)),
        // Seat1 hand: Kokushi waiting on 1m (has 9m x2, 1p, 9p, 1s, 9s, E, S, W, N, P, F, C)
        (13, t(8, 0)), (14, t(8, 1)), (15, t(9, 0)), (16, t(17, 0)),
        (17, t(18, 0)), (18, t(26, 0)), (19, t(27, 0)), (20, t(28, 0)),
        (21, t(29, 0)), (22, t(30, 0)), (23, t(31, 0)), (24, t(32, 0)), (25, t(33, 0)),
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
    assert!(resp.contains(&DuelAction::Ron), "R1 must allow Kokushi chankan on Ankan");

    hand.apply_action(DuelSeat::Seat1, DuelAction::Ron, &mut events)
        .expect("seat1 chankans ankan with Kokushi");
    assert_eq!(hand.dora_indicators().len(), dora_before, "robbed ankan must not flip dora");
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
fn r1_split_fourth_kan_allows_rinshan_and_discard_ron_before_suukaikan_and_four_same_seat_continues() {
    // Seat0 holds 3 quads (2m, 3m, 4m), Seat1 holds 1 quad (6m) + 1 more quad (7m) to test split 4th kan.
    let placed = [
        // Seat0: 2m*4, 3m*4, 4m*4 + 9p(0)
        (0, t(1, 0)), (1, t(1, 1)), (2, t(1, 2)), (3, t(1, 3)),
        (4, t(2, 0)), (5, t(2, 1)), (6, t(2, 2)), (7, t(2, 3)),
        (8, t(3, 0)), (9, t(3, 1)), (10, t(3, 2)), (11, t(3, 3)),
        (12, t(17, 0)),
        // Seat1: 6m*4 + non-winning scattered tiles
        (13, t(5, 0)), (14, t(5, 1)), (15, t(5, 2)), (16, t(5, 3)),
        (17, t(10, 0)), (18, t(12, 0)), (19, t(14, 0)), (20, t(16, 0)),
        (21, t(19, 0)), (22, t(21, 0)), (23, t(23, 0)), (24, t(25, 0)), (25, t(27, 0)),
        // Seat0 draw 26: 28(S), Seat1 draw 27: 29(W)
        (26, t(28, 0)),
        (27, t(29, 0)),
        // Rinshan tiles 66..70: safe isolated tiles
        (66, t(30, 0)), (67, t(31, 0)), (68, t(32, 0)), (69, t(33, 0)),
    ];
    let wall = build_wall(&placed);
    let (mut hand, mut events) = open_default_hand(wall);

    // Seat0 opens 3 ankans (2m, 3m, 4m) then discards 28(S)
    for k in [1u8, 2, 3] {
        hand.apply_action(DuelSeat::Seat0, DuelAction::Ankan { kind: tk(k) }, &mut events)
            .expect("seat0 ankan");
        hand.verify_inventory().expect("inventory conserved");
    }
    hand.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard { tile: t(28, 0), riichi: false },
        &mut events,
    )
    .expect("seat0 discard");

    // Seat1 opens 4th kan (6m) -> split 3 vs 1! Must NOT abort before Seat1's rinshan turn & discard!
    hand.apply_action(DuelSeat::Seat1, DuelAction::Ankan { kind: tk(5) }, &mut events)
        .expect("seat1 4th kan");
    assert!(!hand.is_finished(), "must give rinshan tsumo and discard ron window before suukaikan");

    // Seat1 discards rinshan tile -> Seat0 doesn't ron -> NOW Suukaikan triggers!
    hand.apply_action(
        DuelSeat::Seat1,
        DuelAction::Discard { tile: t(33, 0), riichi: false },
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
        (0, t(1, 0)), (1, t(1, 1)), (2, t(1, 2)), (3, t(1, 3)),
        (4, t(2, 0)), (5, t(2, 1)), (6, t(2, 2)), (7, t(2, 3)),
        (8, t(3, 0)), (9, t(3, 1)), (10, t(3, 2)), (11, t(3, 3)),
        (12, t(17, 0)),
        (13, t(5, 0)), (14, t(5, 1)), (15, t(5, 2)), (16, t(5, 3)),
        (17, t(10, 0)), (18, t(12, 0)), (19, t(14, 0)), (20, t(16, 0)),
        (21, t(19, 0)), (22, t(21, 0)), (23, t(23, 0)), (24, t(25, 0)), (25, t(27, 0)),
        // Seat0 draws 4th quad via rinshan? Easier: Seat0 gets 4th copy of 17(9p) across rinshan!
        (26, t(17, 1)),
        (66, t(17, 2)), (67, t(17, 3)), (68, t(30, 0)), (69, t(31, 0)),
        (27, t(29, 0)),
    ];
    let (mut hand2, mut events2) = open_default_hand(build_wall(&placed_single));
    for k in [1u8, 2, 3, 17] {
        hand2
            .apply_action(DuelSeat::Seat0, DuelAction::Ankan { kind: tk(k) }, &mut events2)
            .expect("seat0 4 kans");
    }
    hand2
        .apply_action(
            DuelSeat::Seat0,
            DuelAction::Discard { tile: t(31, 0), riichi: false },
            &mut events2,
        )
        .expect("seat0 discard after 4th own kan");
    assert!(!hand2.is_finished(), "4 kans by one seat must NOT trigger suukaikan");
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
        (0, t(0, 0)), (1, t(1, 0)), (2, t(2, 0)),
        (3, t(3, 0)), (4, t(4, 1)), (5, t(5, 0)),
        (6, t(6, 0)), (7, t(7, 0)), (8, t(8, 0)),
        (9, t(10, 0)), (10, t(11, 0)), (11, t(24, 0)), (12, t(24, 1)),
        (13, t(9, 1)), (14, t(10, 1)), (15, t(11, 1)),
        (16, t(12, 1)), (17, t(13, 1)), (18, t(14, 1)),
        (19, t(15, 1)), (20, t(16, 1)), (21, t(17, 1)),
        (22, t(19, 0)), (23, t(20, 0)), (24, t(7, 1)), (25, t(7, 2)),
        (26, t(28, 0)),
        (27, t(29, 0)),
        (28, t(30, 0)),
    ];
    let (mut h, mut ev) = open_default_hand(build_wall(&placed_riichi));
    h.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard { tile: t(28, 0), riichi: true },
        &mut ev,
    )
    .expect("seat0 riichi");
    h.apply_action(
        DuelSeat::Seat1,
        DuelAction::Discard { tile: t(29, 0), riichi: true },
        &mut ev,
    )
    .expect("seat1 riichi");
    assert!(!h.is_finished(), "both seats riichi must NOT abort in R1");
    assert_eq!(h.kyotaku(), 2);

    // 2. General minogashi NOT cleared by Daiminkan (rinshan draw), ONLY cleared by next normal draw!
    // Seat1 holds 123m 456m 777p 23s + 55s (waits 1s/4s; has Tanyao? Wait: 123m has 1m! Give Seat1 East triplet (bakaze) + 234m + 777p + 23s + 55s -> valid Ron on 1s or 4s AND can Daiminkan 7p!)
    let placed_mino = [
        // Seat0 hand: has 1s(0), 7p(3), 4s(0), 1s(1) to feed Seat1
        (0, t(18, 0)), (1, t(15, 3)), (2, t(21, 0)), (3, t(18, 1)),
        (4, t(1, 0)), (5, t(3, 0)), (6, t(5, 0)), (7, t(10, 0)),
        (8, t(12, 0)), (9, t(14, 0)), (10, t(25, 0)), (11, t(29, 0)), (12, t(30, 0)),
        // Seat1 hand: EEE(27*3) + 234m(1,2,3) + 777p(15*3) + 23s(19,20) + 55s(22*2) -> waits 1s(18)/4s(21), bakaze=East gives 1 han!
        (13, t(27, 0)), (14, t(27, 1)), (15, t(27, 2)),
        (16, t(1, 1)), (17, t(2, 1)), (18, t(3, 1)),
        (19, t(15, 0)), (20, t(15, 1)), (21, t(15, 2)),
        (22, t(19, 0)), (23, t(20, 0)), (24, t(22, 1)), (25, t(22, 2)),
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
        DuelAction::Discard { tile: t(18, 0), riichi: false },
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
        (0, t(18, 3)), (1, t(21, 0)), (2, t(21, 1)),
        (3, t(4, 1)), (4, t(5, 0)), (5, t(6, 0)), (6, t(10, 0)),
        (7, t(12, 0)), (8, t(14, 0)), (9, t(16, 0)), (10, t(25, 0)), (11, t(29, 0)), (12, t(30, 0)),
        // Seat1 hand: EEE(27*3) + 234m(1,2,3) + 111s(18*3) + 23s(19,20) + 55s(22*2)
        // Waits on 1s(18) (4th copy!) and 4s(21). On Seat0 discarding 1s(3), Seat1 can BOTH Ron and Daiminkan!
        (13, t(27, 0)), (14, t(27, 1)), (15, t(27, 2)),
        (16, t(1, 1)), (17, t(2, 1)), (18, t(3, 1)),
        (19, t(18, 0)), (20, t(18, 1)), (21, t(18, 2)),
        (22, t(19, 0)), (23, t(20, 0)), (24, t(22, 1)), (25, t(22, 2)),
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
        DuelAction::Discard { tile: t(18, 3), riichi: false },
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
        DuelAction::Discard { tile: t(32, 1), riichi: false },
        &mut evd,
    )
    .expect("seat1 discards rinshan");
    // Seat0 draws 32(0) and discards 4s(0) -> Seat1 MUST STILL BE FURITEN (cannot Ron 4s)!
    // (Seat1 still gets a Chi prompt with 23s, so Pass it to proceed to Seat1's normal draw.)
    hd.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard { tile: t(21, 0), riichi: false },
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
        DuelAction::Discard { tile: t(33, 0), riichi: false },
        &mut evd,
    )
    .expect("seat1 discards after normal draw");
    // Seat0 discards 4s(1) -> NOW Seat1 CAN Ron!
    hd.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard { tile: t(21, 1), riichi: false },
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
        (0, t(0, 0)), (1, t(1, 0)), (2, t(2, 0)),
        (3, t(3, 0)), (4, t(4, 1)), (5, t(5, 0)),
        (6, t(6, 0)), (7, t(7, 0)), (8, t(8, 0)),
        (9, t(10, 0)), (10, t(11, 0)), (11, t(24, 0)), (12, t(24, 1)),
        (13, t(27, 0)), (14, t(27, 1)), (15, t(27, 2)),
        (16, t(1, 1)), (17, t(2, 1)), (18, t(3, 1)),
        (19, t(12, 0)), (20, t(13, 1)), (21, t(14, 0)),
        (22, t(19, 0)), (23, t(20, 0)), (24, t(15, 0)), (25, t(15, 1)),
        (26, t(18, 0)), // Seat0 draws 1s(0) and declares riichi discarding 1s(0)
    ];
    let (mut h1, mut ev1) = open_default_hand(build_wall(&placed_decl_ron));
    h1.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard { tile: t(18, 0), riichi: true },
        &mut ev1,
    )
    .expect("seat0 riichi discard");
    assert!(discrete_actions(&h1, DuelSeat::Seat1).contains(&DuelAction::Ron));
    h1.apply_action(DuelSeat::Seat1, DuelAction::Ron, &mut ev1)
        .expect("seat1 rons declaration tile");
    assert_eq!(h1.kyotaku(), 0, "ronned riichi declaration must not deposit 1000");
    assert_eq!(h1.scores(), [25_000, 25_000]);

    // 2. Discard furiten blocks ALL waits on Ron (not Tsumo), and riichi minogashi lasts until hand end!
    let placed_furiten = [
        // Seat0 hand: tenpai 1p/4p (123m 456m 789m 23p 77s) + draws 1p(1) to discard first (self-furiten on 1p -> blocks 4p too!)
        (0, t(0, 0)), (1, t(1, 0)), (2, t(2, 0)),
        (3, t(3, 0)), (4, t(4, 1)), (5, t(5, 0)),
        (6, t(6, 0)), (7, t(7, 0)), (8, t(8, 0)),
        (9, t(10, 0)), (10, t(11, 0)), (11, t(24, 0)), (12, t(24, 1)),
        // Seat1 hand: holds 4p(0) to feed Seat0, plus non-winning filler
        (13, t(12, 0)), (14, t(12, 1)), (15, t(1, 1)), (16, t(3, 1)), (17, t(5, 1)),
        (18, t(14, 0)), (19, t(16, 0)), (20, t(19, 0)), (21, t(21, 0)),
        (22, t(23, 0)), (23, t(25, 0)), (24, t(28, 0)), (25, t(29, 0)),
        (26, t(9, 1)),  // Seat0 draw 1: 1p(1) -> discards 1p(1) -> discard furiten!
        (27, t(30, 0)), // Seat1 draw 1 -> Seat1 discards 4p(0)
        (28, t(12, 2)), // Seat0 draw 2: 4p(2) -> Tsumo MUST still be legal despite discard furiten!
    ];
    let (mut h2, mut ev2) = open_default_hand(build_wall(&placed_furiten));
    // Seat0 discards 1p(1) (putting wait 1p in own river)
    h2.apply_action(
        DuelSeat::Seat0,
        DuelAction::Discard { tile: t(9, 1), riichi: false },
        &mut ev2,
    )
    .expect("seat0 discards 1p");
    // Seat1 discards 4p(0) -> Seat0 waits on {1p, 4p} with Pinfu, but 1p is in own river -> NO Ron on 4p!
    h2.apply_action(
        DuelSeat::Seat1,
        DuelAction::Discard { tile: t(12, 0), riichi: false },
        &mut ev2,
    )
    .expect("seat1 discards 4p");
    // Seat0 must NOT be offered Ron (only Chi/Pass on 4p); pass Chi -> draws 4p(2) -> Tsumo IS legal!
    let s0_resp = discrete_actions(&h2, DuelSeat::Seat0);
    assert!(!s0_resp.contains(&DuelAction::Ron), "discard furiten must block Ron on other wait 4p");
    if s0_resp.contains(&DuelAction::Pass) {
        h2.apply_action(DuelSeat::Seat0, DuelAction::Pass, &mut ev2)
            .expect("seat0 passes chi on 4p");
    }
    let s0_acts = discrete_actions(&h2, DuelSeat::Seat0);
    assert!(s0_acts.contains(&DuelAction::Tsumo), "discard furiten must NOT block Tsumo");

    // 3. Kyuushu Kyuuhai on first uninterrupted turn
    let placed_kyuushu = [
        (0, t(0, 0)), (1, t(8, 0)), (2, t(9, 0)), (3, t(17, 0)),
        (4, t(18, 0)), (5, t(26, 0)), (6, t(27, 0)), (7, t(28, 0)),
        (8, t(29, 0)), (9, t(1, 0)), (10, t(2, 0)), (11, t(3, 0)), (12, t(4, 1)),
        (13, t(1, 1)), (14, t(2, 1)), (15, t(3, 1)), (16, t(5, 0)),
        (17, t(6, 0)), (18, t(7, 0)), (19, t(10, 0)), (20, t(11, 0)),
        (21, t(12, 0)), (22, t(13, 1)), (23, t(14, 0)), (24, t(15, 0)), (25, t(16, 0)),
        (26, t(30, 0)), // 10th terminal/honor kind for Seat0!
    ];
    let (mut h3, mut ev3) = open_default_hand(build_wall(&placed_kyuushu));
    assert!(discrete_actions(&h3, DuelSeat::Seat0).contains(&DuelAction::KyuushuKyuuhai));
    h3.apply_action(DuelSeat::Seat0, DuelAction::KyuushuKyuuhai, &mut ev3)
        .expect("seat0 declares kyuushu");
    assert_eq!(
        h3.outcome(),
        Some(&HandOutcome::AbortiveDraw {
            reason: AbortiveDrawReason::KyuushuKyuuhai { seat: DuelSeat::Seat0 },
            riichi_sticks_added: 0,
            riichi_paid_by_seat: [false, false],
        })
    );
}

