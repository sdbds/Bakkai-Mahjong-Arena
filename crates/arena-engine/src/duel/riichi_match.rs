//! Full-match settlement, honba/kyotaku accounting, dealer rotation, and East/Hanchan schedule
//! for Bakkai ordinary two-player Riichi (`R1`).

use arena_lut::Wind;
use arena_lut::duel_value::{self, DuelPayoutKind, KiriagePolicy};

use super::core::{DuelMode, WallSource};
use super::riichi::{HandOutcome, RiichiHand};
use super::view::{PublicEvent, PublicView, RequestPrompt, SeatView};
use super::{
    DuelAction, DuelError, DuelPreset, DuelResult, DuelRuleset, DuelSeat, MatchEndReason,
    RiichiDuelFormat, RiichiDuelRules,
};

/// Per-hand settlement delta output (exported for unit verification of R-2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RiichiSettlement {
    /// Score delta per seat `[Seat0, Seat1]` applied on top of post-riichi-deposit scores.
    pub deltas: [i32; 2],
    /// Remaining kyotaku count after settlement.
    pub kyotaku_after: u32,
    pub renchan: bool,
    pub next_honba: u32,
    pub is_abortive: bool,
    pub summary: String,
}

/// Pure R1 single-hand settlement calculation (never calls `arena_lut::score` with `num_players = 2`).
pub fn settle_riichi_outcome(
    rules: &RiichiDuelRules,
    dealer: DuelSeat,
    honba: u32,
    kyotaku: u32,
    outcome: &HandOutcome,
) -> RiichiSettlement {
    let kiriage = KiriagePolicy {
        four_han_30_fu: rules.kiriage_four_han_30_fu,
        three_han_60_fu: rules.kiriage_three_han_60_fu,
    };
    let honba_pay = (honba as i32) * rules.honba_bonus;
    let pot_pay = (kyotaku as i32) * rules.riichi_deposit;

    match outcome {
        HandOutcome::Tsumo { winner, value, .. } => {
            let is_dealer = *winner == dealer;
            let payout_kind = if rules.tsumo_uses_four_player_total {
                DuelPayoutKind::FourPlayerTsumoTotal
            } else {
                DuelPayoutKind::RonTotal
            };
            let base = duel_value::duel_payout(
                value,
                is_dealer,
                payout_kind,
                kiriage,
                rules.kazoe_yakuman,
            ) as i32;
            let transfer = base + honba_pay;
            let mut deltas = [0i32; 2];
            deltas[winner.index()] = transfer + pot_pay;
            deltas[winner.other().index()] = -transfer;
            RiichiSettlement {
                deltas,
                kyotaku_after: 0,
                renchan: is_dealer,
                next_honba: if is_dealer { honba + 1 } else { 0 },
                is_abortive: false,
                summary: format!("tsumo:{:?}:{}h{}f", winner, value.han, value.fu),
            }
        }
        HandOutcome::Ron {
            winner,
            loser,
            value,
            chankan,
            ..
        } => {
            let is_dealer = *winner == dealer;
            let base = duel_value::duel_payout(
                value,
                is_dealer,
                DuelPayoutKind::RonTotal,
                kiriage,
                rules.kazoe_yakuman,
            ) as i32;
            let transfer = base + honba_pay;
            let mut deltas = [0i32; 2];
            deltas[winner.index()] = transfer + pot_pay;
            deltas[loser.index()] = -transfer;
            RiichiSettlement {
                deltas,
                kyotaku_after: 0,
                renchan: is_dealer,
                next_honba: if is_dealer { honba + 1 } else { 0 },
                is_abortive: false,
                summary: format!(
                    "{}:{:?}:{}h{}f",
                    if *chankan { "chankan" } else { "ron" },
                    winner,
                    value.han,
                    value.fu
                ),
            }
        }
        HandOutcome::ExhaustiveDraw { tenpai, .. } => {
            let deltas = match (tenpai[0], tenpai[1]) {
                (true, false) => [rules.noten_bappu, -rules.noten_bappu],
                (false, true) => [-rules.noten_bappu, rules.noten_bappu],
                _ => [0, 0],
            };
            let dealer_tenpai = tenpai[dealer.index()];
            RiichiSettlement {
                deltas,
                kyotaku_after: kyotaku,
                renchan: dealer_tenpai,
                next_honba: honba + 1,
                is_abortive: false,
                summary: format!("exhaustive_draw:{:?}", tenpai),
            }
        }
        HandOutcome::AbortiveDraw { reason, .. } => RiichiSettlement {
            deltas: [0, 0],
            kyotaku_after: kyotaku,
            renchan: true,
            next_honba: honba + 1,
            is_abortive: true,
            summary: format!("abortive_draw:{:?}", reason),
        },
    }
}

/// Full-match R1 `DuelMode` driver.
#[derive(Clone)]
pub(crate) struct RiichiMatch {
    rules: RiichiDuelRules,
    initial_dealer: DuelSeat,
    dealer: DuelSeat,
    scores: [i32; 2],
    honba: u32,
    kyotaku: u32,
    round_wind: Wind,
    hand_number: u8,
    hand_index: u32,
    current_hand: RiichiHand,
    finished_result: Option<DuelResult>,
}

impl RiichiMatch {
    pub(crate) fn open(
        rules: RiichiDuelRules,
        initial_dealer: DuelSeat,
        wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<Self, DuelError> {
        RiichiHand::validate_rules(&rules)?;
        if rules.format == RiichiDuelFormat::EndlessEast && !rules.tobi_below_zero {
            return Err(DuelError::InvalidRuleset);
        }
        let scores = [rules.starting_score, rules.starting_score];
        let wall = wall_source.next_wall()?;
        let current_hand = RiichiHand::open(
            rules.clone(),
            wall,
            Wind::East,
            0,
            0,
            initial_dealer,
            scores,
            0,
            0,
            public_events,
        )?;
        Ok(Self {
            rules,
            initial_dealer,
            dealer: initial_dealer,
            scores,
            honba: 0,
            kyotaku: 0,
            round_wind: Wind::East,
            hand_number: 0,
            hand_index: 0,
            current_hand,
            finished_result: None,
        })
    }

    fn max_hand_number(&self) -> Option<u8> {
        match self.rules.format {
            RiichiDuelFormat::EastOnly => Some(1), // East 1 (0), East 2 (1)
            RiichiDuelFormat::Hanchan => Some(3),  // E1 (0), E2 (1), S1 (2), S2 (3)
            RiichiDuelFormat::EndlessEast => None, // Perpetual East 1 <-> East 2 until bust
        }
    }

    fn finalize_match(&mut self, reason: MatchEndReason, public_events: &mut Vec<PublicEvent>) {
        // Distribute remaining kyotaku to leader or split 50/50 on tie (never Tenhou's seat-0 tiebreak).
        let rem_pot = (self.kyotaku as i32) * self.rules.riichi_deposit;
        if rem_pot > 0 {
            if self.scores[0] > self.scores[1] {
                self.scores[0] += rem_pot;
            } else if self.scores[1] > self.scores[0] {
                self.scores[1] += rem_pot;
            } else if self.rules.split_tie_kyotaku {
                let half = rem_pot / 2;
                self.scores[0] += half;
                self.scores[1] += half;
                // Leave any indivisible odd remainder undistributed so tied scores remain a tie.
            }
            self.kyotaku = 0;
        }
        let winner = if self.scores[0] > self.scores[1] {
            Some(DuelSeat::Seat0)
        } else if self.scores[1] > self.scores[0] {
            Some(DuelSeat::Seat1)
        } else {
            None
        };
        let reason_str = format!("{reason:?}");
        public_events.push(PublicEvent::MatchFinished {
            final_scores: self.scores,
            winner,
            reason: reason_str,
        });
        self.finished_result = Some(DuelResult {
            preset_id: self.rules.preset_id.clone(),
            final_scores: self.scores,
            winner,
            hands_played: self.hand_index + 1,
            end_reason: reason,
        });
    }

    fn settle_and_advance(
        &mut self,
        wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        let Some(outcome) = self.current_hand.outcome().cloned() else {
            return Ok(());
        };
        // Sync post-riichi-deposit scores and kyotaku from the finished hand.
        self.scores = self.current_hand.scores();
        self.kyotaku = self.current_hand.kyotaku();

        let s = settle_riichi_outcome(&self.rules, self.dealer, self.honba, self.kyotaku, &outcome);
        self.scores[0] += s.deltas[0];
        self.scores[1] += s.deltas[1];
        self.kyotaku = s.kyotaku_after;

        public_events.push(PublicEvent::HandSettled {
            hand_index: self.hand_index,
            score_deltas: s.deltas,
            scores_after: self.scores,
            kyotaku_after: self.kyotaku,
            summary: s.summary,
        });

        // 1. Bust check (strictly < 0; exactly 0 does NOT bust!)
        if self.rules.tobi_below_zero {
            if self.scores[0] < 0 {
                self.finalize_match(
                    MatchEndReason::PlayerBusted {
                        seat: DuelSeat::Seat0,
                    },
                    public_events,
                );
                return Ok(());
            }
            if self.scores[1] < 0 {
                self.finalize_match(
                    MatchEndReason::PlayerBusted {
                        seat: DuelSeat::Seat1,
                    },
                    public_events,
                );
                return Ok(());
            }
        }

        // 2. All-last check:
        //    - If rotation would leave final hand -> end (CompletedSchedule).
        //    - If dealer renchans on non-abortive outcome and strictly leads -> end (AllLastDealerLead).
        //    - Tie on all-last renchan OR abortive draw on all-last -> continue (renchan)!
        let is_all_last = self
            .max_hand_number()
            .is_some_and(|max| self.hand_number >= max);
        if is_all_last {
            if !s.renchan {
                self.finalize_match(MatchEndReason::CompletedSchedule, public_events);
                return Ok(());
            }
            if !s.is_abortive
                && self.rules.all_last_strict_first_ends
                && self.scores[self.dealer.index()] > self.scores[self.dealer.other().index()]
            {
                self.finalize_match(MatchEndReason::AllLastDealerLead, public_events);
                return Ok(());
            }
        }

        // 3. Advance to next hand.
        self.honba = s.next_honba;
        if !s.renchan {
            self.dealer = self.dealer.other();
            if self.rules.format == RiichiDuelFormat::EndlessEast {
                self.hand_number = (self.hand_number + 1) % 2;
                self.round_wind = Wind::East;
            } else {
                self.hand_number += 1;
                self.round_wind = if self.hand_number < 2 {
                    Wind::East
                } else {
                    Wind::South
                };
            }
        }
        self.hand_index += 1;
        let next_wall = wall_source.next_wall()?;
        self.current_hand = RiichiHand::open(
            self.rules.clone(),
            next_wall,
            self.round_wind,
            self.hand_number,
            self.hand_index,
            self.dealer,
            self.scores,
            self.honba,
            self.kyotaku,
            public_events,
        )?;
        Ok(())
    }
}

impl DuelMode for RiichiMatch {
    fn preset_id(&self) -> &'static str {
        DuelPreset::BakkaiRiichiDuelR1.id()
    }

    fn ruleset(&self) -> DuelRuleset {
        DuelRuleset::Riichi(self.rules.clone())
    }

    fn initial_dealer(&self) -> DuelSeat {
        self.initial_dealer
    }

    fn hand_index(&self) -> u32 {
        self.hand_index
    }

    fn is_finished(&self) -> bool {
        self.finished_result.is_some()
    }

    fn result(&self) -> Option<DuelResult> {
        self.finished_result.clone()
    }

    fn active_prompt(&self, seat: DuelSeat) -> Option<RequestPrompt> {
        if self.is_finished() {
            return None;
        }
        self.current_hand.active_prompt(seat)
    }

    fn apply_action(
        &mut self,
        seat: DuelSeat,
        action: DuelAction,
        wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        if self.is_finished() {
            return Err(DuelError::MatchFinished);
        }
        // Transactional execution: if settling/opening the next hand fails (e.g. WallFeedExhausted),
        // `self` remains untouched and `DuelMatch::submit` restores walls & public events.
        let mut draft = self.clone();
        draft
            .current_hand
            .apply_action(seat, action, public_events)?;
        if draft.current_hand.is_finished() {
            draft.settle_and_advance(wall_source, public_events)?;
        }
        *self = draft;
        Ok(())
    }

    fn public_view(&self) -> PublicView {
        let mut pv = self.current_hand.public_view(self.is_finished());
        if self.is_finished() {
            pv.seats[0].score = self.scores[0];
            pv.seats[1].score = self.scores[1];
            pv.kyotaku = self.kyotaku;
        }
        pv
    }

    fn seat_view(&self, seat: DuelSeat) -> SeatView {
        let mut sv = self.current_hand.seat_view(seat, self.is_finished());
        if self.is_finished() {
            sv.public.seats[0].score = self.scores[0];
            sv.public.seats[1].score = self.scores[1];
            sv.public.kyotaku = self.kyotaku;
        }
        sv
    }
}
