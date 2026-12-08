//! Two-player Minefield (决斗十七步 — casual duo 4-hand target).
//!
//! Private 34-tile build pools, concurrent 13-tile hand locking + per-seat timeout handling,
//! 17-discard-per-seat rounds (no draws, no calls), and separated shape / mangan-threshold / furiten flags.

use arena_lut::duel_value::{
    self, DuelPayoutKind, DuelValueContext, HandInput, HandValue, KiriagePolicy,
};
use arena_lut::{Tile136, TileKind, Wind};

use super::core::{DuelMode, WallSource};
use super::inventory::{
    MINEFIELD_SEAT0_POOL_SLICE, MINEFIELD_SEAT1_POOL_SLICE, MINEFIELD_UNUSED_SLICE, TileInventory,
    TileZone, Wall136,
};
use super::view::{
    ModePublicView, ModeSeatPrivateView, PublicEvent, PublicRiverTile, PublicSeatState, PublicView,
    RequestPrompt, SeatView,
};
use super::{
    DuelAction, DuelError, DuelPreset, DuelResult, DuelRuleset, DuelSeat, MatchEndReason,
    MinefieldDuelRules,
};

/// Explicitly separated Ron-eligibility checks (never conflated into a single boolean).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RonEligibility {
    structural_hit: bool,
    meets_mangan: bool,
    is_furiten: bool,
}

#[derive(Debug, Clone)]
struct MinefieldSeatHand {
    /// Canonically sorted 34-tile initial pool while building; cleared once locked.
    build_pool: Vec<Tile136>,
    /// Locked 13-tile hand (empty until locked).
    locked_hand: Vec<Tile136>,
    /// Remaining spare discard pool (21 tiles after lock; shrinks as discards occur).
    spare_pool: Vec<Tile136>,
    /// Publicly discarded tiles (up to 17).
    river: Vec<PublicRiverTile>,
    /// Precomputed structural waits of `locked_hand`.
    waits: Vec<TileKind>,
    locked: bool,
    riichi: bool,
    discarded_kinds_mask: u64,
    missed_low_furiten: bool,
    skipped_ron_furiten: bool,
}

impl MinefieldSeatHand {
    fn from_pool(mut pool: Vec<Tile136>) -> Self {
        pool.sort();
        Self {
            build_pool: pool,
            locked_hand: Vec::new(),
            spare_pool: Vec::new(),
            river: Vec::new(),
            waits: Vec::new(),
            locked: false,
            riichi: false,
            discarded_kinds_mask: 0,
            missed_low_furiten: false,
            skipped_ron_furiten: false,
        }
    }

    fn has_discard_furiten(&self) -> bool {
        self.waits
            .iter()
            .any(|wk| (self.discarded_kinds_mask & (1u64 << wk.get())) != 0)
    }
}

#[derive(Debug, Clone)]
enum MinefieldPhase {
    Building,
    DiscardTurn {
        seat: DuelSeat,
    },
    WaitRonResponse {
        discarder: DuelSeat,
        responder: DuelSeat,
        tile: Tile136,
        value: HandValue,
    },
    Finished,
}

#[derive(Debug, Clone)]
struct MinefieldHand {
    hand_number: u8,
    dealer: DuelSeat,
    seats: [MinefieldSeatHand; 2],
    unused_68: [Tile136; 68],
    dora_indicator: Tile136,
    ura_indicator: Tile136,
    inventory: TileInventory,
    discards_total: u8,
    phase: MinefieldPhase,
}

impl MinefieldHand {
    fn validate_rules(rules: &MinefieldDuelRules) -> Result<(), DuelError> {
        let dora_idx = rules.dora_indicator_wall_index as usize;
        let ura_idx = rules.ura_indicator_wall_index as usize;
        let max_spare = rules.pool_size.saturating_sub(rules.locked_hand_size);
        if rules.pool_size != 34
            || rules.locked_hand_size != 13
            || rules.max_hands == 0
            || rules.max_discards_per_seat == 0
            || rules.max_discards_per_seat > max_spare
            || !(68..136).contains(&dora_idx)
            || !(68..136).contains(&ura_idx)
            || dora_idx == ura_idx
            || rules.aka_man > 4
            || rules.aka_pin > 4
            || rules.aka_sou > 4
            || rules.auto_riichi_deposit < 0
        {
            return Err(DuelError::InvalidRuleset);
        }
        Ok(())
    }

    fn open(
        rules: &MinefieldDuelRules,
        wall: Wall136,
        hand_number: u8,
        hand_index: u32,
        dealer: DuelSeat,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<Self, DuelError> {
        Self::validate_rules(rules)?;
        let pool0 = wall.0[MINEFIELD_SEAT0_POOL_SLICE].to_vec();
        let pool1 = wall.0[MINEFIELD_SEAT1_POOL_SLICE].to_vec();
        let mut unused_68 = [wall.0[0]; 68];
        unused_68.copy_from_slice(&wall.0[MINEFIELD_UNUSED_SLICE]);

        let dora_idx = rules.dora_indicator_wall_index as usize;
        let ura_idx = rules.ura_indicator_wall_index as usize;
        let dora_indicator = wall.0[dora_idx];
        let ura_indicator = wall.0[ura_idx];

        let mut assignments = Vec::with_capacity(136);
        for &t in &pool0 {
            assignments.push((t, TileZone::SparePool(DuelSeat::Seat0)));
        }
        for &t in &pool1 {
            assignments.push((t, TileZone::SparePool(DuelSeat::Seat1)));
        }
        for &t in &unused_68 {
            assignments.push((t, TileZone::SealedWall));
        }
        let inventory = TileInventory::from_assignments(&assignments)?;

        public_events.push(PublicEvent::HandStarted {
            hand_index,
            dealer,
            honba: 0,
            kyotaku: 0,
            dora_indicators: vec![dora_indicator],
        });

        let hand = Self {
            hand_number,
            dealer,
            seats: [
                MinefieldSeatHand::from_pool(pool0),
                MinefieldSeatHand::from_pool(pool1),
            ],
            unused_68,
            dora_indicator,
            ura_indicator,
            inventory,
            discards_total: 0,
            phase: MinefieldPhase::Building,
        };
        hand.verify_inventory()?;
        Ok(hand)
    }

    fn verify_inventory(&self) -> Result<(), DuelError> {
        let river0: Vec<Tile136> = self.seats[0].river.iter().map(|r| r.tile).collect();
        let river1: Vec<Tile136> = self.seats[1].river.iter().map(|r| r.tile).collect();
        let spare0: &[Tile136] = if self.seats[0].locked {
            &self.seats[0].spare_pool
        } else {
            &self.seats[0].build_pool
        };
        let spare1: &[Tile136] = if self.seats[1].locked {
            &self.seats[1].spare_pool
        } else {
            &self.seats[1].build_pool
        };
        self.inventory.verify_partition(&[
            (TileZone::Hand(DuelSeat::Seat0), &self.seats[0].locked_hand),
            (TileZone::Hand(DuelSeat::Seat1), &self.seats[1].locked_hand),
            (TileZone::SparePool(DuelSeat::Seat0), spare0),
            (TileZone::SparePool(DuelSeat::Seat1), spare1),
            (TileZone::River(DuelSeat::Seat0), &river0),
            (TileZone::River(DuelSeat::Seat1), &river1),
            (TileZone::SealedWall, &self.unused_68),
        ])
    }

    fn evaluate_ron(
        &self,
        rules: &MinefieldDuelRules,
        responder: DuelSeat,
        tile: Tile136,
        include_ura: bool,
    ) -> HandValue {
        let st = &self.seats[responder.index()];
        let input = HandInput {
            concealed_tiles: st.locked_hand.clone(),
            melds: Vec::new(),
            win_tile: tile,
            dora_indicators: vec![self.dora_indicator],
            ura_indicators: if include_ura {
                vec![self.ura_indicator]
            } else {
                Vec::new()
            },
        };
        let ctx = DuelValueContext {
            is_tsumo: false,
            riichi: st.riichi,
            double_riichi: false,
            ippatsu: false,
            haitei: false,
            houtei: false,
            rinshan: false,
            chankan: false,
            tsumo_first_turn: false,
            round_wind: Some(Wind::East),
            seat_wind: Some(if responder == self.dealer {
                Wind::East
            } else {
                Wind::South
            }),
            is_dealer: responder == self.dealer,
            allow_kuitan: true,
            aka_man: rules.aka_man,
            aka_pin: rules.aka_pin,
            aka_sou: rules.aka_sou,
            ura_dora_enabled: include_ura,
            sanshoku_tsuukan_han: rules.sanshoku_tsuukan_han,
            sanshoku_tsuukan_kuisagari: false,
            double_yakuman_kokushi_13: false,
            double_yakuman_suuankou_tanki: false,
            double_yakuman_junsei_chuuren: false,
            double_yakuman_daisuushii: false,
        };
        duel_value::evaluate(&input, &ctx)
    }

    fn check_ron_eligibility(
        &self,
        rules: &MinefieldDuelRules,
        responder: DuelSeat,
        tile: Tile136,
    ) -> (RonEligibility, HandValue) {
        let st = &self.seats[responder.index()];
        let structural_hit = st.waits.contains(&tile.kind());
        let is_furiten =
            st.missed_low_furiten || st.skipped_ron_furiten || st.has_discard_furiten();
        if !structural_hit {
            return (
                RonEligibility {
                    structural_hit: false,
                    meets_mangan: false,
                    is_furiten,
                },
                HandValue::default(),
            );
        }
        let value = self.evaluate_ron(rules, responder, tile, rules.ura_dora_counts_for_threshold);
        let kiriage = KiriagePolicy {
            four_han_30_fu: rules.kiriage_four_han_30_fu,
            three_han_60_fu: rules.kiriage_three_han_60_fu,
        };
        let meets_mangan = value.has_shape
            && value.has_yaku
            && (!rules.mangan_min_threshold
                || duel_value::is_mangan_or_higher(&value, kiriage, true));
        (
            RonEligibility {
                structural_hit,
                meets_mangan,
                is_furiten,
            },
            value,
        )
    }

    fn lock_hand(
        &mut self,
        rules: &MinefieldDuelRules,
        seat: DuelSeat,
        tiles: &[Tile136],
        by_timeout: bool,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        let idx = seat.index();
        if self.seats[idx].locked {
            return Err(DuelError::StaleRequest);
        }
        // Length validation BEFORE converting into fixed 13-tile array!
        if tiles.len() != rules.locked_hand_size as usize {
            return Err(DuelError::IllegalAction);
        }
        let mut seen = [false; 136];
        for &t in tiles {
            if seen[t.as_usize()] || !self.seats[idx].build_pool.contains(&t) {
                return Err(DuelError::IllegalAction);
            }
            seen[t.as_usize()] = true;
        }
        let waits = duel_value::structural_waits(tiles, &[]);
        if !rules.allow_noten_lock && waits.is_empty() {
            return Err(DuelError::IllegalAction);
        }

        let mut locked_hand = tiles.to_vec();
        locked_hand.sort();
        let spare_cap = self.seats[idx]
            .build_pool
            .len()
            .checked_sub(locked_hand.len())
            .ok_or(DuelError::InvalidRuleset)?;
        let mut spare_pool = Vec::with_capacity(spare_cap);
        for &t in &self.seats[idx].build_pool {
            if !seen[t.as_usize()] {
                spare_pool.push(t);
            }
        }
        spare_pool.sort();

        for &t in &locked_hand {
            self.inventory
                .move_tile(t, TileZone::SparePool(seat), TileZone::Hand(seat))?;
        }

        let st = &mut self.seats[idx];
        st.build_pool.clear();
        st.locked_hand = locked_hand;
        st.spare_pool = spare_pool;
        st.waits = waits;
        st.locked = true;

        public_events.push(PublicEvent::SeatLockedHand { seat, by_timeout });

        if self.seats[0].locked && self.seats[1].locked {
            if rules.auto_riichi_on_turn_one {
                self.seats[0].riichi = true;
                self.seats[1].riichi = true;
            }
            self.phase = MinefieldPhase::DiscardTurn { seat: self.dealer };
        }
        self.verify_inventory()?;
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) struct MinefieldMatch {
    rules: MinefieldDuelRules,
    initial_dealer: DuelSeat,
    dealer: DuelSeat,
    scores: [i32; 2],
    hand_number: u8,
    hand_index: u32,
    current_hand: MinefieldHand,
    finished_result: Option<DuelResult>,
}

impl MinefieldMatch {
    pub(crate) fn open(
        rules: MinefieldDuelRules,
        initial_dealer: DuelSeat,
        wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<Self, DuelError> {
        MinefieldHand::validate_rules(&rules)?;
        let scores = [rules.starting_score, rules.starting_score];
        let wall = wall_source.next_wall()?;
        let current_hand = MinefieldHand::open(&rules, wall, 0, 0, initial_dealer, public_events)?;
        Ok(Self {
            rules,
            initial_dealer,
            dealer: initial_dealer,
            scores,
            hand_number: 0,
            hand_index: 0,
            current_hand,
            finished_result: None,
        })
    }

    fn settle_hand_and_advance(
        &mut self,
        deltas: [i32; 2],
        summary: String,
        wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        self.scores[0] += deltas[0];
        self.scores[1] += deltas[1];
        public_events.push(PublicEvent::HandSettled {
            hand_index: self.hand_index,
            score_deltas: deltas,
            scores_after: self.scores,
            kyotaku_after: 0,
            summary,
        });

        let is_final_hand = self.hand_number + 1 >= self.rules.max_hands;
        if is_final_hand && (self.rules.east4_no_renchan || self.scores[0] != self.scores[1]) {
            let winner = if self.scores[0] > self.scores[1] {
                Some(DuelSeat::Seat0)
            } else if self.scores[1] > self.scores[0] {
                Some(DuelSeat::Seat1)
            } else {
                None
            };
            let reason = MatchEndReason::CompletedSchedule;
            public_events.push(PublicEvent::MatchFinished {
                final_scores: self.scores,
                winner,
                reason: format!("{reason:?}"),
            });
            self.current_hand.phase = MinefieldPhase::Finished;
            self.finished_result = Some(DuelResult {
                preset_id: self.rules.preset_id.clone(),
                final_scores: self.scores,
                winner,
                hands_played: self.hand_index + 1,
                end_reason: reason,
            });
            return Ok(());
        }

        self.dealer = self.dealer.other();
        self.hand_number += 1;
        self.hand_index += 1;
        let next_wall = wall_source.next_wall()?;
        self.current_hand = MinefieldHand::open(
            &self.rules,
            next_wall,
            self.hand_number,
            self.hand_index,
            self.dealer,
            public_events,
        )?;
        Ok(())
    }

    fn advance_after_no_ron(
        &mut self,
        discarder: DuelSeat,
        wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        let max_total = self.rules.max_discards_per_seat * 2;
        if self.current_hand.discards_total >= max_total {
            return self.settle_hand_and_advance(
                [0, 0],
                "minefield_exhaustive_draw".to_string(),
                wall_source,
                public_events,
            );
        }
        self.current_hand.phase = MinefieldPhase::DiscardTurn {
            seat: discarder.other(),
        };
        Ok(())
    }

    fn apply_action_inner(
        &mut self,
        seat: DuelSeat,
        action: DuelAction,
        wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        match self.current_hand.phase.clone() {
            MinefieldPhase::Building => {
                let DuelAction::LockHand13 { tiles } = action else {
                    return Err(DuelError::IllegalAction);
                };
                self.current_hand
                    .lock_hand(&self.rules, seat, &tiles, false, public_events)
            }
            MinefieldPhase::DiscardTurn { seat: active } if active == seat => {
                let DuelAction::Discard {
                    tile,
                    riichi: false,
                } = action
                else {
                    return Err(DuelError::IllegalAction);
                };
                let idx = seat.index();
                let Some(pos) = self.current_hand.seats[idx]
                    .spare_pool
                    .iter()
                    .position(|&t| t == tile)
                else {
                    // Uniform error: never distinguishes locked hand vs opponent pool vs unused 68 tiles.
                    return Err(DuelError::IllegalAction);
                };
                self.current_hand.seats[idx].spare_pool.remove(pos);
                self.current_hand.inventory.move_tile(
                    tile,
                    TileZone::SparePool(seat),
                    TileZone::River(seat),
                )?;
                self.current_hand.seats[idx].discarded_kinds_mask |= 1u64 << tile.kind().get();
                self.current_hand.seats[idx].river.push(PublicRiverTile {
                    tile,
                    tsumogiri: false,
                    riichi_declared: false,
                    called: false,
                });
                self.current_hand.discards_total += 1;
                public_events.push(PublicEvent::Discard {
                    seat,
                    tile,
                    tsumogiri: false,
                    riichi: false,
                });
                self.current_hand.verify_inventory()?;

                let opp = seat.other();
                let (elig, value) = self
                    .current_hand
                    .check_ron_eligibility(&self.rules, opp, tile);

                if elig.structural_hit && !elig.meets_mangan && self.rules.low_wait_triggers_furiten
                {
                    self.current_hand.seats[opp.index()].missed_low_furiten = true;
                }

                if elig.structural_hit && elig.meets_mangan && !elig.is_furiten {
                    self.current_hand.phase = MinefieldPhase::WaitRonResponse {
                        discarder: seat,
                        responder: opp,
                        tile,
                        value,
                    };
                    return Ok(());
                }
                self.advance_after_no_ron(seat, wall_source, public_events)
            }
            MinefieldPhase::WaitRonResponse {
                discarder,
                responder,
                tile,
                value,
            } if responder == seat => match action {
                DuelAction::Ron => {
                    let final_val = if self.rules.ura_dora_counts_for_threshold {
                        value
                    } else {
                        self.current_hand
                            .evaluate_ron(&self.rules, responder, tile, false)
                    };
                    let kiriage = KiriagePolicy {
                        four_han_30_fu: self.rules.kiriage_four_han_30_fu,
                        three_han_60_fu: self.rules.kiriage_three_han_60_fu,
                    };
                    let pay = duel_value::duel_payout(
                        &final_val,
                        responder == self.current_hand.dealer,
                        DuelPayoutKind::RonTotal,
                        kiriage,
                        true,
                    ) as i32;
                    let mut deltas = [0i32; 2];
                    deltas[responder.index()] = pay;
                    deltas[discarder.index()] = -pay;
                    self.settle_hand_and_advance(
                        deltas,
                        format!(
                            "minefield_ron:{:?}:{}h{}f",
                            responder, final_val.han, final_val.fu
                        ),
                        wall_source,
                        public_events,
                    )
                }
                DuelAction::Pass if self.rules.allow_skip_ron => {
                    self.current_hand.seats[responder.index()].skipped_ron_furiten = true;
                    self.advance_after_no_ron(discarder, wall_source, public_events)
                }
                _ => Err(DuelError::IllegalAction),
            },
            _ => Err(DuelError::StaleRequest),
        }
    }
}

impl DuelMode for MinefieldMatch {
    fn preset_id(&self) -> &'static str {
        DuelPreset::BakkaiMinefieldCasualDuoV1.id()
    }

    fn ruleset(&self) -> DuelRuleset {
        DuelRuleset::Minefield(self.rules.clone())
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
        match &self.current_hand.phase {
            MinefieldPhase::Building => {
                let st = &self.current_hand.seats[seat.index()];
                if st.locked {
                    None
                } else {
                    Some(RequestPrompt::BuildHand13 {
                        pool: st.build_pool.clone(),
                    })
                }
            }
            MinefieldPhase::DiscardTurn { seat: active } if *active == seat => {
                let st = &self.current_hand.seats[seat.index()];
                let actions = st
                    .spare_pool
                    .iter()
                    .map(|&tile| DuelAction::Discard {
                        tile,
                        riichi: false,
                    })
                    .collect();
                Some(RequestPrompt::Discrete { actions })
            }
            MinefieldPhase::WaitRonResponse { responder, .. } if *responder == seat => {
                let mut actions = vec![DuelAction::Ron];
                if self.rules.allow_skip_ron {
                    actions.push(DuelAction::Pass);
                }
                actions.sort();
                Some(RequestPrompt::Discrete { actions })
            }
            _ => None,
        }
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
        let mut draft = self.clone();
        draft.apply_action_inner(seat, action, wall_source, public_events)?;
        *self = draft;
        Ok(())
    }

    fn apply_timeout(
        &mut self,
        seat: DuelSeat,
        _wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        if self.is_finished() {
            return Err(DuelError::MatchFinished);
        }
        let mut draft = self.clone();
        let MinefieldPhase::Building = draft.current_hand.phase else {
            return Err(DuelError::TimeoutNotApplicable);
        };
        let st = &draft.current_hand.seats[seat.index()];
        if st.locked {
            return Err(DuelError::StaleRequest);
        }
        // Deterministic referee fallback: lock first 13 canonically sorted tiles from this seat's pool.
        let lock_len = draft.rules.locked_hand_size as usize;
        let default_tiles = st
            .build_pool
            .get(..lock_len)
            .ok_or(DuelError::InvalidRuleset)?
            .to_vec();
        draft
            .current_hand
            .lock_hand(&draft.rules, seat, &default_tiles, true, public_events)?;
        *self = draft;
        Ok(())
    }

    fn public_view(&self) -> PublicView {
        let make_seat = |seat: DuelSeat| {
            let st = &self.current_hand.seats[seat.index()];
            PublicSeatState {
                seat,
                score: self.scores[seat.index()],
                seat_wind: Some(if seat == self.current_hand.dealer {
                    Wind::East
                } else {
                    Wind::South
                }),
                hand_count: if st.locked {
                    st.locked_hand.len() as u8
                } else {
                    0
                },
                riichi: st.riichi,
                river: st.river.clone(),
                melds: Vec::new(),
                hand_locked: st.locked,
                spare_pool_count: if st.locked {
                    st.spare_pool.len() as u8
                } else {
                    st.build_pool.len() as u8
                },
            }
        };
        PublicView {
            preset_id: self.rules.preset_id.clone(),
            hand_index: self.hand_index,
            dealer: self.current_hand.dealer,
            honba: 0,
            kyotaku: 0,
            seats: [make_seat(DuelSeat::Seat0), make_seat(DuelSeat::Seat1)],
            finished: self.is_finished(),
            mode: ModePublicView::Minefield {
                hand_number: self.current_hand.hand_number,
                dora_indicators: vec![self.current_hand.dora_indicator],
                discards_total: self.current_hand.discards_total,
                phase_building: matches!(self.current_hand.phase, MinefieldPhase::Building),
            },
        }
    }

    fn seat_view(&self, seat: DuelSeat) -> SeatView {
        let st = &self.current_hand.seats[seat.index()];
        SeatView {
            seat,
            public: self.public_view(),
            private: ModeSeatPrivateView::Minefield {
                build_pool: st.build_pool.clone(),
                locked_hand: st.locked_hand.clone(),
                spare_pool: st.spare_pool.clone(),
            },
        }
    }
}
