use arena_cache::style_tally::{StyleTally, StyleTallyTracker, opp_hist_row};

#[test]
fn p0_style_tally_handles_i64_min_and_extreme_counts_without_overflow() {
    let mut tally = StyleTally {
        hands: 1_000_000,
        discards: u32::MAX / 2,
        tedashi: u32::MAX / 4,
        tsumogiri: u32::MAX / 4,
        melds: 100_000,
        early_melds: 50_000,
        late_melds: 50_000,
        kans: 10_000,
        riichi: 500_000,
        riichi_turn_sum: u32::MAX / 2,
        riichi_wins: 250_000,
        facing_riichi_discards: u32::MAX / 2,
        pushes: u32::MAX / 4,
        folds: u32::MAX / 4,
        ron_wins: 100_000,
        tsumo_wins: 100_000,
        deal_ins: 100_000,
        win_turn_sum: u32::MAX / 2,
        win_pt_sum: 1_000_000_000,
        deal_in_pt_sum: 1_000_000_000,
        score_delta_sum: -500_000_000,
    };
    let row = opp_hist_row(&tally);
    assert!(
        row.iter().all(|v| v.is_finite()),
        "opp_hist_row must stay finite on huge counts"
    );

    // i64::MIN target_delta must NOT panic on negation in on_hora
    let mut tracker = StyleTallyTracker::new();
    tracker.on_start_kyoku(0, 1, 0, [25_000; 4]);
    tracker.on_hora(0, Some(1), i64::MAX, i64::MIN);
    if let Some(hist) = tracker.opp_hist(0) {
        for r in hist {
            assert!(r.iter().all(|v| v.is_finite()));
        }
    }
    tally.hands = 0;
    assert!(opp_hist_row(&tally).iter().all(|v| v.is_finite()));
}
