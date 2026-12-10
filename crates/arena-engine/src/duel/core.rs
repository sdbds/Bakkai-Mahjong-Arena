//! Shared `DuelCore` shell, `DuelMode` internal trait, and `DuelMatch` facade.

use super::inventory::{Wall136, validate_wall_136};
use super::view::{PublicEvent, PublicView, RequestPrompt, SeatRequest, SeatView};
use super::{
    AuditEvent, AuditTrail, DuelAction, DuelError, DuelPreset, DuelResult, DuelRuleset, DuelSeat,
    RequestId, WallFeed,
};

/// Internal trait implemented by each two-player rule engine (`RiichiMatch`, `MinefieldMatch`,
/// `TenMatch`, and unit-test `ContractProbeMode`).
pub(crate) trait DuelMode {
    fn preset_id(&self) -> &'static str;
    fn ruleset(&self) -> DuelRuleset;
    fn initial_dealer(&self) -> DuelSeat;
    fn hand_index(&self) -> u32;
    fn is_finished(&self) -> bool;
    fn result(&self) -> Option<DuelResult>;

    /// Return the currently open prompt for `seat`, if `seat` is expected to act right now.
    fn active_prompt(&self, seat: DuelSeat) -> Option<RequestPrompt>;

    /// Apply a validated action for `seat`. Must NOT mutate state on `Err`.
    /// May draw additional walls from `wall_source` if a new hand opens.
    fn apply_action(
        &mut self,
        seat: DuelSeat,
        action: DuelAction,
        wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError>;

    /// Apply a referee timeout for `seat`'s currently active request.
    fn apply_timeout(
        &mut self,
        seat: DuelSeat,
        wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        let _ = (seat, wall_source, public_events);
        Err(DuelError::TimeoutNotApplicable)
    }

    /// Advance active match clock (Mode T); modes without a match clock default to no-op `Ok(())`.
    fn advance_active_ms(&mut self, delta_ms: u64) -> Result<(), DuelError> {
        let _ = delta_ms;
        Ok(())
    }

    fn active_elapsed_ms(&self) -> u64 {
        0
    }

    /// True while paused on an inter-hand settlement screen (Mode T).
    fn is_in_settlement(&self) -> bool {
        false
    }

    /// Transition out of an inter-hand settlement screen to open the next hand (Mode T).
    /// Must NOT mutate state on `Err`.
    fn advance_settlement(
        &mut self,
        wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        let _ = (wall_source, public_events);
        Err(DuelError::IllegalAction)
    }

    fn public_view(&self) -> PublicView;
    fn seat_view(&self, seat: DuelSeat) -> SeatView;
}

/// Lightweight copyable checkpoint for transactional `WallSource` rollback on failed moves.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WallSourceCheckpoint {
    consumed_len: usize,
    cursor: u64,
}

/// Deterministic wall source owned exclusively by `DuelCore`.
/// Records every materialized 136-tile wall actually consumed for auditability.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub(crate) struct WallSource {
    feed: WallFeedState,
    consumed: Vec<Wall136>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum WallFeedState {
    Fixed {
        walls: Vec<Wall136>,
        next_idx: usize,
    },
    Seeded {
        state: u64,
    },
}

/// Platform-independent SplitMix64 generator for deterministic `WallFeed::Seeded`.
#[inline]
#[allow(dead_code)]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl WallSource {
    pub(crate) fn new(feed: WallFeed) -> Result<Self, DuelError> {
        let state = match feed {
            WallFeed::Fixed(raw_walls) => {
                if raw_walls.is_empty() {
                    return Err(DuelError::EmptyWallFeed);
                }
                let mut validated = Vec::with_capacity(raw_walls.len());
                for arr in raw_walls {
                    validate_wall_136(&arr)?;
                    validated.push(Wall136(arr));
                }
                WallFeedState::Fixed {
                    walls: validated,
                    next_idx: 0,
                }
            }
            WallFeed::Seeded(seed) => WallFeedState::Seeded { state: seed },
        };
        Ok(Self {
            feed: state,
            consumed: Vec::new(),
        })
    }

    #[allow(dead_code)]
    pub(crate) fn next_wall(&mut self) -> Result<Wall136, DuelError> {
        let wall = match &mut self.feed {
            WallFeedState::Fixed { walls, next_idx } => {
                if *next_idx >= walls.len() {
                    return Err(DuelError::WallFeedExhausted);
                }
                let w = walls[*next_idx].clone();
                *next_idx += 1;
                w
            }
            WallFeedState::Seeded { state } => {
                let mut arr = Wall136::ordered().0;
                // Fisher-Yates shuffle using SplitMix64.
                let mut i = arr.len() - 1;
                while i > 0 {
                    let j = (splitmix64_next(state) % (i as u64 + 1)) as usize;
                    arr.swap(i, j);
                    i -= 1;
                }
                Wall136(arr)
            }
        };
        self.consumed.push(wall.clone());
        Ok(wall)
    }

    pub(crate) fn consumed_walls(&self) -> &[Wall136] {
        &self.consumed
    }

    pub(crate) fn checkpoint(&self) -> WallSourceCheckpoint {
        let cursor = match &self.feed {
            WallFeedState::Fixed { next_idx, .. } => *next_idx as u64,
            WallFeedState::Seeded { state } => *state,
        };
        WallSourceCheckpoint {
            consumed_len: self.consumed.len(),
            cursor,
        }
    }

    pub(crate) fn restore(&mut self, cp: WallSourceCheckpoint) {
        self.consumed.truncate(cp.consumed_len);
        match &mut self.feed {
            WallFeedState::Fixed { next_idx, .. } => *next_idx = cp.cursor as usize,
            WallFeedState::Seeded { state } => *state = cp.cursor,
        }
    }
}

/// Local referee facade owning all private game state, wall feeds, per-seat request versions,
/// and the unified causal audit trail.
pub struct DuelMatch {
    mode: Box<dyn DuelMode + Send + Sync>,
    walls: WallSource,
    seat_req_seq: [u64; 2],
    active_req_ids: [Option<RequestId>; 2],
    audit_events: Vec<AuditEvent>,
    public_events: Vec<PublicEvent>,
    finished_extracted: bool,
}

impl core::fmt::Debug for DuelMatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DuelMatch")
            .field("preset_id", &self.mode.preset_id())
            .field("finished", &self.mode.is_finished())
            .field("active_req_ids", &self.active_req_ids)
            .finish()
    }
}

impl DuelMatch {
    /// Production factory: accepts ONLY frozen and implemented public presets.
    pub fn open(preset: DuelPreset, walls: WallFeed) -> Result<Self, DuelError> {
        if !preset.is_frozen() {
            return Err(DuelError::RulesNotFrozen(preset.id()));
        }
        Self::open_unfrozen_for_test(preset.default_ruleset(), walls)
    }

    /// Explicitly unfrozen internal/cross-crate testing factory.
    /// Runs the exact same wall validation, inventory, masking, and audit machinery as `open`,
    /// but bypasses the public `DuelPreset::is_frozen()` gate for draft rule development and
    /// `arena-replay` integration tests. MUST NOT be exposed to public Python `play_local`.
    pub fn open_unfrozen_for_test(
        ruleset: DuelRuleset,
        walls: WallFeed,
    ) -> Result<Self, DuelError> {
        Self::open_unfrozen_for_test_with_dealer(ruleset, DuelSeat::Seat0, walls)
    }

    pub fn open_unfrozen_for_test_with_dealer(
        ruleset: DuelRuleset,
        initial_dealer: DuelSeat,
        walls: WallFeed,
    ) -> Result<Self, DuelError> {
        let mut source = WallSource::new(walls)?;
        let mut initial_events = Vec::new();
        match ruleset {
            DuelRuleset::Riichi(rules) => {
                let mode = super::riichi_match::RiichiMatch::open(
                    rules,
                    initial_dealer,
                    &mut source,
                    &mut initial_events,
                )?;
                Ok(Self::from_mode(Box::new(mode), source, initial_events))
            }
            DuelRuleset::Minefield(rules) => {
                let mode = super::minefield::MinefieldMatch::open(
                    rules,
                    initial_dealer,
                    &mut source,
                    &mut initial_events,
                )?;
                Ok(Self::from_mode(Box::new(mode), source, initial_events))
            }
            DuelRuleset::Ten(rules) => {
                let mode = super::ten::TenMatch::open(
                    rules,
                    initial_dealer,
                    &mut source,
                    &mut initial_events,
                )?;
                Ok(Self::from_mode(Box::new(mode), source, initial_events))
            }
        }
    }

    pub(crate) fn from_mode(
        mode: Box<dyn DuelMode + Send + Sync>,
        walls: WallSource,
        initial_public_events: Vec<PublicEvent>,
    ) -> Self {
        let mut m = Self {
            mode,
            walls,
            seat_req_seq: [0, 0],
            active_req_ids: [None, None],
            audit_events: Vec::new(),
            public_events: initial_public_events,
            finished_extracted: false,
        };
        m.refresh_requests(None, false);
        m
    }

    fn refresh_requests(&mut self, consumed_seat: Option<DuelSeat>, hand_changed: bool) {
        if self.mode.is_finished() {
            self.active_req_ids = [None, None];
            return;
        }
        if hand_changed {
            self.active_req_ids = [None, None];
        } else if let Some(s) = consumed_seat {
            self.active_req_ids[s.index()] = None;
        }
        for seat in DuelSeat::ALL {
            let idx = seat.index();
            if self.mode.active_prompt(seat).is_some() {
                if self.active_req_ids[idx].is_none() {
                    self.seat_req_seq[idx] += 1;
                    self.active_req_ids[idx] = Some(RequestId {
                        seat,
                        seq: self.seat_req_seq[idx],
                    });
                }
            } else {
                self.active_req_ids[idx] = None;
            }
        }
    }

    pub fn preset_id(&self) -> &'static str {
        self.mode.preset_id()
    }

    pub fn ruleset(&self) -> DuelRuleset {
        self.mode.ruleset()
    }

    pub fn is_finished(&self) -> bool {
        self.mode.is_finished()
    }

    pub fn active_elapsed_ms(&self) -> u64 {
        self.mode.active_elapsed_ms()
    }

    /// True while paused on an inter-hand settlement screen (Mode T clock paused, next hand not yet opened).
    pub fn is_in_settlement(&self) -> bool {
        self.mode.is_in_settlement()
    }

    pub fn public_view(&self) -> PublicView {
        self.mode.public_view()
    }

    pub fn view(&self, seat: DuelSeat) -> SeatView {
        self.mode.seat_view(seat)
    }

    pub fn request(&self, seat: DuelSeat) -> Option<SeatRequest> {
        let id = self.active_req_ids[seat.index()]?;
        let prompt = self.mode.active_prompt(seat)?;
        Some(SeatRequest { id, prompt })
    }

    pub fn submit(
        &mut self,
        seat: DuelSeat,
        request_id: RequestId,
        action: DuelAction,
    ) -> Result<(), DuelError> {
        if self.mode.is_finished() {
            return Err(DuelError::MatchFinished);
        }
        // Strict validation order: Seat -> RequestId FIRST, before inspecting action or state.
        if request_id.seat != seat || self.active_req_ids[seat.index()] != Some(request_id) {
            return Err(DuelError::StaleRequest);
        }
        let prev_hand = self.mode.hand_index();
        let wall_cp = self.walls.checkpoint();
        let pub_len = self.public_events.len();
        if let Err(err) = self.mode.apply_action(
            seat,
            action.clone(),
            &mut self.walls,
            &mut self.public_events,
        ) {
            self.walls.restore(wall_cp);
            self.public_events.truncate(pub_len);
            return Err(err);
        }
        self.audit_events.push(AuditEvent::Submit {
            seat,
            request_id,
            action,
        });
        let hand_changed = self.mode.hand_index() != prev_hand;
        self.refresh_requests(Some(seat), hand_changed);
        Ok(())
    }

    /// Referee-triggered per-seat timeout targeting an open `RequestId`.
    /// Stale or already-answered requests return `Err(DuelError::StaleRequest)` without mutating state.
    pub fn timeout(&mut self, seat: DuelSeat, request_id: RequestId) -> Result<(), DuelError> {
        if self.mode.is_finished() {
            return Err(DuelError::MatchFinished);
        }
        if request_id.seat != seat || self.active_req_ids[seat.index()] != Some(request_id) {
            return Err(DuelError::StaleRequest);
        }
        let prev_hand = self.mode.hand_index();
        let wall_cp = self.walls.checkpoint();
        let pub_len = self.public_events.len();
        if let Err(err) = self
            .mode
            .apply_timeout(seat, &mut self.walls, &mut self.public_events)
        {
            self.walls.restore(wall_cp);
            self.public_events.truncate(pub_len);
            return Err(err);
        }
        self.audit_events
            .push(AuditEvent::Timeout { seat, request_id });
        let hand_changed = self.mode.hand_index() != prev_hand;
        self.refresh_requests(Some(seat), hand_changed);
        Ok(())
    }

    /// Referee-driven active clock advance (Mode T); settlement screens ignore without error.
    pub fn advance_active_ms(&mut self, delta_ms: u64) -> Result<(), DuelError> {
        if self.mode.is_finished() {
            return Ok(());
        }
        self.mode.advance_active_ms(delta_ms)?;
        self.audit_events
            .push(AuditEvent::AdvanceActiveMs { delta_ms });
        Ok(())
    }

    /// Referee-driven exit from an inter-hand settlement screen to open the next hand (Mode T).
    /// Transactionally restores state on error (e.g. `WallFeedExhausted`).
    pub fn advance_settlement(&mut self) -> Result<(), DuelError> {
        if self.mode.is_finished() {
            return Err(DuelError::MatchFinished);
        }
        let wall_cp = self.walls.checkpoint();
        let pub_len = self.public_events.len();
        if let Err(err) = self
            .mode
            .advance_settlement(&mut self.walls, &mut self.public_events)
        {
            self.walls.restore(wall_cp);
            self.public_events.truncate(pub_len);
            return Err(err);
        }
        self.audit_events.push(AuditEvent::AdvanceSettlement);
        self.refresh_requests(None, true);
        Ok(())
    }

    fn build_audit_output(&self) -> Result<(DuelResult, AuditTrail), DuelError> {
        let Some(result) = self.mode.result() else {
            return Err(DuelError::MatchNotFinished);
        };
        let trail = AuditTrail {
            preset_id: self.mode.preset_id().to_string(),
            ruleset: self.mode.ruleset(),
            initial_dealer: self.mode.initial_dealer(),
            walls: self.walls.consumed_walls().to_vec(),
            events: self.audit_events.clone(),
            public_events: self.public_events.clone(),
            result: result.clone(),
        };
        Ok((result, trail))
    }

    /// Non-destructive match completion extraction: if the match has not finished yet, returns
    /// `Err((self, DuelError::MatchNotFinished))` so live state is never lost.
    #[expect(
        clippy::result_large_err,
        reason = "returns owned Self on failure so callers retain live match state without breaking API"
    )]
    pub fn try_finish(self) -> Result<(DuelResult, AuditTrail), (Self, DuelError)> {
        if self.finished_extracted {
            return Err((self, DuelError::MatchFinished));
        }
        match self.build_audit_output() {
            Ok(out) => Ok(out),
            Err(err) => Err((self, err)),
        }
    }

    /// Borrow-friendly completion extraction (suitable for PyO3 `#[pyclass]` wrappers).
    pub fn finish(&mut self) -> Result<(DuelResult, AuditTrail), DuelError> {
        if self.finished_extracted {
            return Err(DuelError::MatchFinished);
        }
        let out = self.build_audit_output()?;
        self.finished_extracted = true;
        Ok(out)
    }

    /// Read-only access to emitted public events so far (for prefix invariance tests).
    pub fn public_events(&self) -> &[PublicEvent] {
        &self.public_events
    }
}
