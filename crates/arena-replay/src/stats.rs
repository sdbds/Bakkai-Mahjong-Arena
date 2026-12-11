use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Exact Rust twin of C# `PracticeStatsAccumulator` / `PracticeMatchStats`.
/// Computed from validated projected replay steps for the target viewer seat.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PracticeStats {
    pub hands: i64,
    pub wins: i64,
    pub deals: i64,
    pub riichi: i64,
    pub melds: i64,
    pub nagashi_hands: i64,
    pub draws: i64,
    pub tsumos: i64,
    pub damas: i64,
    pub win_points: i64,
    pub deal_points: i64,
    pub win_turns: i64,
}

impl PracticeStats {
    pub fn validate(&self) -> bool {
        self.hands >= 0
            && self.wins >= 0
            && self.wins <= self.hands
            && self.deals >= 0
            && self.deals <= self.hands
            && self.riichi >= 0
            && self.riichi <= self.hands
            && self.melds >= 0
            && self.melds <= self.hands
            && self.nagashi_hands >= 0
            && self.nagashi_hands <= self.hands
            && self.draws >= 0
            && self.draws <= self.hands
            && self.tsumos >= 0
            && self.tsumos <= self.wins
            && self.damas >= 0
            && self.damas <= self.wins
            && self.win_points >= 0
            && self.deal_points >= 0
            && self.win_turns >= 0
    }
}

/// Compute `PracticeStats` for `viewer_seat` over validated projected replay steps.
pub fn compute_stats(steps: &[Value], viewer_seat: usize) -> PracticeStats {
    let mut acc = StatsAccumulator::new(viewer_seat);
    for step in steps {
        acc.observe(step);
    }
    acc.finish()
}

#[derive(Clone, Debug)]
pub struct StatsAccumulator {
    viewer_seat: usize,
    hand_id: Option<String>,
    eligible: bool,
    excluded: bool,
    won: bool,
    dealt_in: bool,
    established_riichi: bool,
    open_meld: bool,
    nagashi: bool,
    drawn: bool,
    tsumo: bool,
    winners: [bool; 4],
    hand_win_points: i64,
    hand_deal_points: i64,
    hand_win_turn: i64,
    stats: PracticeStats,
}

impl StatsAccumulator {
    pub fn new(viewer_seat: usize) -> Self {
        Self {
            viewer_seat: viewer_seat.min(3),
            hand_id: None,
            eligible: false,
            excluded: false,
            won: false,
            dealt_in: false,
            established_riichi: false,
            open_meld: false,
            nagashi: false,
            drawn: false,
            tsumo: false,
            winners: [false; 4],
            hand_win_points: 0,
            hand_deal_points: 0,
            hand_win_turn: 0,
            stats: PracticeStats::default(),
        }
    }

    pub fn observe(&mut self, step: &Value) {
        let Some(next_hand) = step["state"]["hand"]["handId"].as_str() else {
            return;
        };
        if self.hand_id.as_deref() != Some(next_hand) {
            self.commit_hand();
            self.hand_id = Some(next_hand.to_owned());
        }
        let Some(events) = step["events"].as_array() else {
            return;
        };
        for event in events {
            let data = &event["data"];
            match event["type"].as_str() {
                Some("HandWon") => {
                    self.eligible = true;
                    let Some(winner) = data["winnerSeat"]
                        .as_u64()
                        .map(|v| usize::try_from(v).unwrap_or(usize::MAX))
                    else {
                        continue;
                    };
                    if winner >= 4 || self.winners[winner] {
                        continue;
                    }
                    self.winners[winner] = true;
                    let source = data["sourceSeat"]
                        .as_u64()
                        .map(|v| usize::try_from(v).unwrap_or(usize::MAX));
                    let delta = data["deltas"]
                        .get(self.viewer_seat)
                        .and_then(Value::as_i64)
                        .unwrap_or(0);
                    if winner == self.viewer_seat {
                        self.won = true;
                        self.tsumo = source.is_none();
                        self.hand_win_points += delta;
                        let river_len = step["state"]["seats"]
                            .get(self.viewer_seat)
                            .and_then(|s| s["river"].as_array())
                            .map_or(0, Vec::len) as i64;
                        self.hand_win_turn = (river_len + i64::from(self.tsumo)).max(1);
                    }
                    if source == Some(self.viewer_seat) {
                        self.dealt_in = true;
                        self.hand_deal_points -= delta;
                    }
                }
                Some("HandDrawn") => {
                    let reason = data["reason"].as_str().unwrap_or("");
                    if reason == "exhaustive" || reason == "nagashi" {
                        self.eligible = true;
                        self.drawn = true;
                    } else {
                        self.excluded = true;
                    }
                    if reason == "nagashi"
                        && let Some(seats) = data["qualifyingSeats"].as_array()
                    {
                        for seat in seats {
                            if seat.as_u64() == Some(self.viewer_seat as u64) {
                                self.nagashi = true;
                            }
                        }
                    }
                }
                Some("RiichiEstablished") => {
                    if data["seatId"].as_u64() == Some(self.viewer_seat as u64) {
                        self.established_riichi = true;
                    }
                }
                Some("MeldCommitted") => {
                    let kind = data["meld"]["kind"].as_str().unwrap_or("");
                    if data["seatId"].as_u64() == Some(self.viewer_seat as u64)
                        && matches!(kind, "Chi" | "Pon" | "KanOpen" | "KanAdded")
                    {
                        self.open_meld = true;
                    }
                }
                _ => {}
            }
        }
    }

    pub fn finish(&mut self) -> PracticeStats {
        self.commit_hand();
        self.stats
    }

    fn commit_hand(&mut self) {
        if self.hand_id.is_some() && self.eligible && !self.excluded {
            self.stats.hands += 1;
            if self.won {
                self.stats.wins += 1;
            }
            if self.dealt_in {
                self.stats.deals += 1;
            }
            if self.established_riichi {
                self.stats.riichi += 1;
            }
            if self.open_meld {
                self.stats.melds += 1;
            }
            if self.nagashi {
                self.stats.nagashi_hands += 1;
            }
            if self.drawn {
                self.stats.draws += 1;
            }
            if self.tsumo {
                self.stats.tsumos += 1;
            }
            if self.won && !self.established_riichi && !self.open_meld {
                self.stats.damas += 1;
            }
            self.stats.win_points += self.hand_win_points;
            self.stats.deal_points += self.hand_deal_points;
            self.stats.win_turns += self.hand_win_turn;
        }
        self.eligible = false;
        self.excluded = false;
        self.won = false;
        self.dealt_in = false;
        self.established_riichi = false;
        self.open_meld = false;
        self.nagashi = false;
        self.drawn = false;
        self.tsumo = false;
        self.winners = [false; 4];
        self.hand_win_points = 0;
        self.hand_deal_points = 0;
        self.hand_win_turn = 0;
    }
}
