//! Contract tests for duel freeze gates, wall validation, hidden-tile non-leakage,
//! per-seat concurrent RequestId isolation, and referee timeout semantics.

use arena_lut::Tile136;

use crate::duel::core::{DuelMode, WallSource};
use crate::duel::{
    DuelAction, DuelError, DuelMatch, DuelPreset, DuelResult, DuelRuleset, DuelSeat,
    MatchEndReason, ModePublicView, ModeSeatPrivateView, PublicEvent, PublicSeatState, PublicView,
    RequestPrompt, RiichiDuelRules, SeatView, TileInventory, TileZone, Wall136, WallFeed,
    validate_wall_136,
};

/// Minimal two-seat probe mode exercising `DuelCore`'s hidden-tile masking,
/// concurrent per-seat requests, stale-request rejection, and timeout handling in Task 1.
struct ContractProbeMode {
    hands: [Vec<Tile136>; 2],
    hidden_pool: Vec<Tile136>,
    public_discards: Vec<Tile136>,
    locked: [bool; 2],
    turn: u32,
    finished: bool,
    inventory: TileInventory,
}

impl ContractProbeMode {
    fn open_with_wall(wall: Wall136) -> (Self, Vec<PublicEvent>) {
        let h0 = wall.0[0..4].to_vec();
        let h1 = wall.0[4..8].to_vec();
        let hidden_pool = wall.0[8..136].to_vec();
        let mut assignments = Vec::with_capacity(136);
        for &t in &h0 {
            assignments.push((t, TileZone::Hand(DuelSeat::Seat0)));
        }
        for &t in &h1 {
            assignments.push((t, TileZone::Hand(DuelSeat::Seat1)));
        }
        for &t in &hidden_pool {
            assignments.push((t, TileZone::SealedWall));
        }
        let inventory = TileInventory::from_assignments(&assignments).expect("valid 136 partition");
        let mode = Self {
            hands: [h0, h1],
            hidden_pool,
            public_discards: Vec::new(),
            locked: [false, false],
            turn: 0,
            finished: false,
            inventory,
        };
        let events = vec![PublicEvent::HandStarted {
            hand_index: 0,
            dealer: DuelSeat::Seat0,
            honba: 0,
            kyotaku: 0,
            dora_indicators: Vec::new(),
        }];
        (mode, events)
    }
}

impl DuelMode for ContractProbeMode {
    fn preset_id(&self) -> &'static str {
        "bakkai.probe.v0"
    }

    fn ruleset(&self) -> DuelRuleset {
        DuelRuleset::Riichi(RiichiDuelRules::r1_default())
    }

    fn initial_dealer(&self) -> DuelSeat {
        DuelSeat::Seat0
    }

    fn hand_index(&self) -> u32 {
        0
    }

    fn is_finished(&self) -> bool {
        self.finished
    }

    fn result(&self) -> Option<DuelResult> {
        if !self.finished {
            return None;
        }
        Some(DuelResult {
            preset_id: self.preset_id().to_string(),
            final_scores: [25_000, 25_000],
            winner: None,
            hands_played: 1,
            end_reason: MatchEndReason::ProbeCompleted,
        })
    }

    fn active_prompt(&self, seat: DuelSeat) -> Option<RequestPrompt> {
        if self.finished || self.locked[seat.index()] {
            return None;
        }
        let mut hand = self.hands[seat.index()].clone();
        hand.sort();
        let actions = hand
            .into_iter()
            .map(|tile| DuelAction::Discard {
                tile,
                riichi: false,
            })
            .collect();
        Some(RequestPrompt::Discrete { actions })
    }

    fn apply_action(
        &mut self,
        seat: DuelSeat,
        action: DuelAction,
        _wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        if self.finished || self.locked[seat.index()] {
            return Err(DuelError::StaleRequest);
        }
        let DuelAction::Discard {
            tile,
            riichi: false,
        } = action
        else {
            return Err(DuelError::IllegalAction);
        };
        let Some(pos) = self.hands[seat.index()].iter().position(|&t| t == tile) else {
            return Err(DuelError::IllegalAction);
        };
        self.hands[seat.index()].remove(pos);
        self.inventory
            .move_tile(tile, TileZone::Hand(seat), TileZone::River(seat))?;
        self.public_discards.push(tile);
        self.locked[seat.index()] = true;
        self.turn += 1;
        public_events.push(PublicEvent::Discard {
            seat,
            tile,
            tsumogiri: false,
            riichi: false,
        });
        if self.locked[0] && self.locked[1] {
            self.finished = true;
            public_events.push(PublicEvent::MatchFinished {
                final_scores: [25_000, 25_000],
                winner: None,
                reason: "probe_completed".to_string(),
            });
        }
        self.inventory
            .verify_partition(&[
                (TileZone::Hand(DuelSeat::Seat0), &self.hands[0]),
                (TileZone::Hand(DuelSeat::Seat1), &self.hands[1]),
                (TileZone::SealedWall, &self.hidden_pool),
            ])
            .ok();
        Ok(())
    }

    fn apply_timeout(
        &mut self,
        seat: DuelSeat,
        _wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        if self.finished || self.locked[seat.index()] {
            return Err(DuelError::StaleRequest);
        }
        self.locked[seat.index()] = true;
        self.turn += 1;
        public_events.push(PublicEvent::SeatLockedHand {
            seat,
            by_timeout: true,
        });
        if self.locked[0] && self.locked[1] {
            self.finished = true;
            public_events.push(PublicEvent::MatchFinished {
                final_scores: [25_000, 25_000],
                winner: None,
                reason: "probe_completed".to_string(),
            });
        }
        Ok(())
    }

    fn public_view(&self) -> PublicView {
        PublicView {
            preset_id: self.preset_id().to_string(),
            hand_index: 0,
            dealer: DuelSeat::Seat0,
            honba: 0,
            kyotaku: 0,
            seats: [
                PublicSeatState {
                    seat: DuelSeat::Seat0,
                    score: 25_000,
                    seat_wind: None,
                    hand_count: self.hands[0].len() as u8,
                    riichi: false,
                    river: Vec::new(),
                    melds: Vec::new(),
                    hand_locked: self.locked[0],
                    spare_pool_count: 0,
                },
                PublicSeatState {
                    seat: DuelSeat::Seat1,
                    score: 25_000,
                    seat_wind: None,
                    hand_count: self.hands[1].len() as u8,
                    riichi: false,
                    river: Vec::new(),
                    melds: Vec::new(),
                    hand_locked: self.locked[1],
                    spare_pool_count: 0,
                },
            ],
            finished: self.finished,
            mode: ModePublicView::Probe {
                turn: self.turn,
                public_discards: self.public_discards.clone(),
            },
        }
    }

    fn seat_view(&self, seat: DuelSeat) -> SeatView {
        let mut own_hand = self.hands[seat.index()].clone();
        own_hand.sort();
        SeatView {
            seat,
            public: self.public_view(),
            private: ModeSeatPrivateView::Probe { own_hand },
        }
    }
}

fn open_probe(wall: [Tile136; 136]) -> DuelMatch {
    let mut source = WallSource::new(WallFeed::Fixed(vec![wall])).expect("valid probe wall");
    let first = source.next_wall().expect("first wall");
    let (mode, initial_events) = ContractProbeMode::open_with_wall(first);
    DuelMatch::from_mode(Box::new(mode), source, initial_events)
}

/// Reusable contract assertion: given two matches that agree on `observer`'s private tiles and all
/// public facts while differing only by swapping unrevealed tiles, `observer`'s view, public view,
/// request, public events, and illegal-action feedback MUST be indistinguishable.
pub(crate) fn assert_hidden_swap_invariance(
    m_a: &mut DuelMatch,
    m_b: &mut DuelMatch,
    observer: DuelSeat,
    illegal_probes: &[DuelAction],
) {
    assert_eq!(
        m_a.view(observer),
        m_b.view(observer),
        "seat view leaked hidden tiles"
    );
    assert_eq!(
        m_a.public_view(),
        m_b.public_view(),
        "public view leaked hidden tiles"
    );
    assert_eq!(
        m_a.request(observer),
        m_b.request(observer),
        "seat request leaked hidden tiles"
    );
    assert_eq!(
        m_a.public_events(),
        m_b.public_events(),
        "public events leaked hidden tiles"
    );
    if let Some(req) = m_a.request(observer) {
        for probe in illegal_probes {
            let err_a = m_a.submit(observer, req.id, probe.clone());
            let err_b = m_b.submit(observer, req.id, probe.clone());
            assert!(
                err_a.is_err(),
                "probe {probe:?} unexpectedly succeeded on match A"
            );
            assert_eq!(
                err_a, err_b,
                "error feedback differed across hidden-tile swap for probe {probe:?}"
            );
            assert_eq!(
                m_a.request(observer),
                Some(req.clone()),
                "illegal action mutated request A"
            );
            assert_eq!(
                m_b.request(observer),
                Some(req.clone()),
                "illegal action mutated request B"
            );
        }
    }
}

#[test]
fn unfrozen_public_presets_return_rules_not_frozen() {
    let wall = Wall136::ordered().0;
    for preset in DuelPreset::ALL {
        if !preset.is_frozen() {
            let err = DuelMatch::open(preset, WallFeed::Fixed(vec![wall]))
                .expect_err("unfrozen preset must fail");
            assert_eq!(err, DuelError::RulesNotFrozen(preset.id()));
        }
    }
}

#[test]
fn wall_validation_rejects_empty_and_duplicate_walls() {
    let mut dup = Wall136::ordered().0;
    dup[135] = dup[0];
    assert_eq!(validate_wall_136(&dup), Err(DuelError::InvalidWall));
    assert!(WallSource::new(WallFeed::Fixed(vec![])).is_err());
    assert!(WallSource::new(WallFeed::Fixed(vec![dup])).is_err());
    assert!(validate_wall_136(&Wall136::ordered().0).is_ok());
}

#[test]
fn hidden_tile_swap_does_not_leak_in_views_requests_or_errors() {
    let wall_a = Wall136::ordered().0;
    let mut wall_b = wall_a;
    // Swap an opponent hand tile (index 4) with a sealed wall tile (index 100).
    // Both are hidden from Seat0.
    wall_b.swap(4, 100);

    let mut m_a = open_probe(wall_a);
    let mut m_b = open_probe(wall_b);

    let probe_tile_opp_in_a = wall_a[4];
    let probe_tile_sealed_in_a = wall_a[100];
    let illegal_probes = [
        DuelAction::Discard {
            tile: probe_tile_opp_in_a,
            riichi: false,
        },
        DuelAction::Discard {
            tile: probe_tile_sealed_in_a,
            riichi: false,
        },
        DuelAction::Pass,
    ];
    assert_hidden_swap_invariance(&mut m_a, &mut m_b, DuelSeat::Seat0, &illegal_probes);

    // Specifically verify error for opponent-held tile equals error for sealed-wall tile.
    let req0 = m_a.request(DuelSeat::Seat0).expect("seat0 active");
    let e_opp = m_a.submit(
        DuelSeat::Seat0,
        req0.id,
        DuelAction::Discard {
            tile: probe_tile_opp_in_a,
            riichi: false,
        },
    );
    let e_sealed = m_a.submit(
        DuelSeat::Seat0,
        req0.id,
        DuelAction::Discard {
            tile: probe_tile_sealed_in_a,
            riichi: false,
        },
    );
    assert_eq!(e_opp, Err(DuelError::IllegalAction));
    assert_eq!(e_opp, e_sealed);
}

#[test]
fn stale_request_and_concurrent_seat_submission_or_timeout_are_isolated() {
    let wall = Wall136::ordered().0;
    let mut m = open_probe(wall);

    let req0 = m.request(DuelSeat::Seat0).expect("seat0 active");
    let req1 = m.request(DuelSeat::Seat1).expect("seat1 active");

    // Seat0 submits validly; Seat1's original RequestId must remain valid and unchanged.
    let tile0 = wall[0];
    m.submit(
        DuelSeat::Seat0,
        req0.id,
        DuelAction::Discard {
            tile: tile0,
            riichi: false,
        },
    )
    .expect("seat0 valid discard");

    assert_eq!(m.request(DuelSeat::Seat0), None);
    assert_eq!(m.request(DuelSeat::Seat1), Some(req1.clone()));

    // Resubmitting Seat0's stale RequestId or sending a late timeout for Seat0 must not mutate state.
    let before_pub = m.public_view();
    let before_events = m.public_events().to_vec();
    assert_eq!(
        m.submit(
            DuelSeat::Seat0,
            req0.id,
            DuelAction::Discard {
                tile: wall[1],
                riichi: false,
            },
        ),
        Err(DuelError::StaleRequest)
    );
    assert_eq!(
        m.timeout(DuelSeat::Seat0, req0.id),
        Err(DuelError::StaleRequest)
    );
    assert_eq!(m.public_view(), before_pub);
    assert_eq!(m.public_events(), before_events.as_slice());

    // Premature try_finish must return Self intact rather than dropping the match.
    let (mut m, err) = m.try_finish().expect_err("match not finished yet");
    assert_eq!(err, DuelError::MatchNotFinished);

    // Seat1 finishes via timeout using its original RequestId.
    m.timeout(DuelSeat::Seat1, req1.id)
        .expect("seat1 original request still valid for timeout");
    assert!(m.is_finished());

    let (res, trail) = m.try_finish().expect("match finished cleanly");
    assert_eq!(res.end_reason, MatchEndReason::ProbeCompleted);
    assert_eq!(trail.walls.len(), 1);
    assert_eq!(trail.events.len(), 2);
}
