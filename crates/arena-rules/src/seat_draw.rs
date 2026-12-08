//! Per-seat live-wall draw scheduling for Common Random Numbers variance reduction.
//!
//! Under a uniformly shuffled unseen live wall, partitioning the drawable tiles
//! round-robin into four per-seat FIFO queues preserves exact marginal draw
//! distributions by exchangeability, while locking each seat's draw sequence so
//! an opponent's call does not phase-shift other seats' subsequent draws.

use std::collections::HashMap;

use arena_engine::state_4p::wall::WallState;
use arena_lut::action::{Action, ActionType, Phase};

/// Number of seats at a standard four-player Riichi table.
const SEAT_COUNT: usize = 4;

/// Fixed per-seat stack buffer capacity (exceeds the maximum `ceil(255 / 4) = 64`
/// live tiles representable by `WallState::drawable_count: u8`).
const MAX_QUEUE_LEN: usize = 72;

/// Maximum number of supplement (rinshan) draws available before index `0`
/// holds the first dead-wall dora indicator.
const MAX_RINSHAN_DRAWS: u8 = 4;

/// Live-wall draw ordering policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WallSchedule {
    /// Standard single shared live wall popped sequentially from the back.
    #[default]
    SingleQueue,
    /// Round-robin partitioned per-seat FIFO queues staged lazily onto the wall.
    PerSeatQueues,
}

/// Stack-allocated per-seat FIFO draw queues synchronized lazily with a [`WallState`].
///
/// Staged tiles are never popped eagerly from a seat's queue: the cursor stays
/// on the staged tile until the engine removes it from the active live range.
/// If a call intercepts the draw, the staged tile remains queued for that seat's
/// next actual draw.
#[derive(Clone, Debug)]
pub struct PerSeatDeck {
    queues: [[u8; MAX_QUEUE_LEN]; SEAT_COUNT],
    lengths: [usize; SEAT_COUNT],
    cursors: [usize; SEAT_COUNT],
    enabled: bool,
}

impl Default for PerSeatDeck {
    fn default() -> Self {
        Self::new()
    }
}

impl PerSeatDeck {
    /// Creates a disabled, empty deck with fixed stack storage and no heap allocation.
    pub const fn new() -> Self {
        Self {
            queues: [[0; MAX_QUEUE_LEN]; SEAT_COUNT],
            lengths: [0; SEAT_COUNT],
            cursors: [0; SEAT_COUNT],
            enabled: false,
        }
    }

    /// Returns `true` if per-seat scheduling is currently enabled.
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Clears all queue lengths and cursors and disables scheduling.
    pub fn reset(&mut self) {
        self.lengths = [0; SEAT_COUNT];
        self.cursors = [0; SEAT_COUNT];
        self.enabled = false;
    }

    /// Partitions the active live wall round-robin starting at `opener_seat`.
    ///
    /// Reads live tiles in natural draw order from the back of `wall.tiles`
    /// (`wall.tiles[total - 1 - offset]` for `offset` in `0..drawable`) and
    /// appends each tile to seat `(opener_seat + offset) % 4` up to the fixed
    /// 72-tile per-seat capacity. If `drawable == 0`, the deck stays disabled.
    pub fn partition_live_wall(&mut self, wall: &WallState, opener_seat: usize) {
        self.reset();

        let total = wall.tiles.len();
        let drawable = (wall.drawable_count as usize).min(total);
        if drawable == 0 {
            return;
        }

        let start_seat = opener_seat % SEAT_COUNT;
        let live_slice = &wall.tiles[total - drawable..total];
        for (offset, &tile) in live_slice.iter().rev().enumerate() {
            let seat = (start_seat + offset) % SEAT_COUNT;
            let len = self.lengths[seat];
            if len < MAX_QUEUE_LEN {
                self.queues[seat][len] = tile;
                self.lengths[seat] = len + 1;
            }
        }

        self.enabled = true;
    }

    /// Non-mutating lookup of the first queued tile for `seat` still in the live wall.
    pub fn next_tile_for(&self, wall: &WallState, seat: usize) -> Option<u8> {
        if !self.enabled || seat >= SEAT_COUNT {
            return None;
        }
        let live_slice = live_wall_slice(wall);
        if live_slice.is_empty() {
            return None;
        }

        let cursor = self.cursors[seat];
        let len = self.lengths[seat];
        self.queues[seat][cursor..len]
            .iter()
            .copied()
            .find(|tile| live_slice.contains(tile))
    }

    /// Non-mutating lookup of the next two live draws for `seat`.
    ///
    /// Takes up to two distinct tiles in queue order from `seat`'s cursor that
    /// still reside in the live wall. If fewer than two remain in `seat`'s queue,
    /// fills the remaining slot(s) from the live wall scanned in reverse (from
    /// the back downward), skipping any tile already chosen.
    pub fn next_two_tiles_for(&self, wall: &WallState, seat: usize) -> [Option<u8>; 2] {
        if !self.enabled || seat >= SEAT_COUNT {
            return [None; 2];
        }
        let live_slice = live_wall_slice(wall);
        if live_slice.is_empty() {
            return [None; 2];
        }

        let mut out = [None; 2];
        let mut count = 0usize;
        let cursor = self.cursors[seat];
        let len = self.lengths[seat];

        for &tile in &self.queues[seat][cursor..len] {
            if live_slice.contains(&tile) && !out[..count].contains(&Some(tile)) {
                out[count] = Some(tile);
                count += 1;
                if count == 2 {
                    return out;
                }
            }
        }

        for &tile in live_slice.iter().rev() {
            if !out[..count].contains(&Some(tile)) {
                out[count] = Some(tile);
                count += 1;
                if count == 2 {
                    return out;
                }
            }
        }

        out
    }

    /// Lazily stages `seat`'s next live queued tile at `wall.tiles[total - 1]`.
    ///
    /// Advances `seat`'s cursor past tiles no longer in the live wall, keeps the
    /// cursor pointing at the found tile without popping it, and swaps it to the
    /// back if distinct. If the queue is exhausted, sets the cursor to queue
    /// length and leaves `wall` untouched.
    pub fn stage_live_draw(&mut self, wall: &mut WallState, seat: usize) {
        if !self.enabled || seat >= SEAT_COUNT {
            return;
        }
        let total = wall.tiles.len();
        let drawable = (wall.drawable_count as usize).min(total);
        if drawable == 0 {
            return;
        }

        let live_start = total - drawable;
        let back = total - 1;
        let len = self.lengths[seat];
        let mut cursor = self.cursors[seat];

        while cursor < len {
            let target = self.queues[seat][cursor];
            if let Some(rel_pos) = wall.tiles[live_start..total]
                .iter()
                .rposition(|&tile| tile == target)
            {
                let pos = live_start + rel_pos;
                self.cursors[seat] = cursor;
                if pos != back {
                    wall.tiles.swap(pos, back);
                }
                return;
            }
            cursor += 1;
        }

        self.cursors[seat] = len;
    }

    /// Lazily stages `seat`'s next queued tile at `wall.tiles[0]` for a supplement draw.
    ///
    /// Returns immediately when `wall.rinshan_draw_count >= 4` so dead-wall dora
    /// indicators are never disturbed. Idempotent when the target tile is already
    /// located at `wall.tiles[0]`.
    pub fn stage_supplement_draw(&mut self, wall: &mut WallState, seat: usize) {
        if !self.enabled || seat >= SEAT_COUNT || wall.rinshan_draw_count >= MAX_RINSHAN_DRAWS {
            return;
        }
        let total = wall.tiles.len();
        let drawable = (wall.drawable_count as usize).min(total);
        if drawable == 0 {
            return;
        }

        let live_start = total - drawable;
        let len = self.lengths[seat];
        let mut cursor = self.cursors[seat];

        while cursor < len {
            let target = self.queues[seat][cursor];
            if wall.tiles[0] == target {
                self.cursors[seat] = cursor;
                return;
            }
            if let Some(rel_pos) = wall.tiles[live_start..total]
                .iter()
                .rposition(|&tile| tile == target)
            {
                let pos = live_start + rel_pos;
                self.cursors[seat] = cursor;
                wall.tiles.swap(pos, 0);
                return;
            }
            cursor += 1;
        }

        self.cursors[seat] = len;
    }

    /// Stages the next normal live draw prior to stepping a phase transition.
    ///
    /// - In [`Phase::WaitAct`], stages `(acting_seat + 1) % 4` only when
    ///   `acting_seat` submitted [`ActionType::Discard`] or [`ActionType::Riichi`].
    ///   `Ankan` and `Kakan` are skipped so dead-wall separation and pre-chankan
    ///   state remain untouched.
    /// - In [`Phase::WaitResponse`], skips staging if any response is `Ron`, if
    ///   `pending_kan_seat` is `Some`, or if any response is `Daiminkan | Pon | Chi`;
    ///   otherwise stages `(discard_seat + 1) % 4` when `discard_seat` is `Some`.
    pub fn stage_for_transition(
        &mut self,
        wall: &mut WallState,
        phase: Phase,
        acting_seat: u8,
        discard_seat: Option<u8>,
        pending_kan_seat: Option<u8>,
        submitted: &HashMap<u8, Action>,
    ) {
        if !self.enabled || wall.drawable_count == 0 {
            return;
        }

        if matches!(phase, Phase::WaitAct) {
            let acting_action = submitted
                .get(&acting_seat)
                .map(|action| &action.action_type);
            self.stage_wait_act(wall, acting_seat, acting_action);
        } else if matches!(phase, Phase::WaitResponse) {
            self.stage_wait_response(
                wall,
                discard_seat,
                pending_kan_seat,
                submitted.values().map(|action| &action.action_type),
            );
        }
    }

    fn stage_wait_act(
        &mut self,
        wall: &mut WallState,
        acting_seat: u8,
        acting_action: Option<&ActionType>,
    ) {
        if matches!(
            acting_action,
            Some(ActionType::Discard | ActionType::Riichi)
        ) {
            self.stage_live_draw(wall, (acting_seat as usize + 1) % SEAT_COUNT);
        }
    }

    fn stage_wait_response<'a>(
        &mut self,
        wall: &mut WallState,
        discard_seat: Option<u8>,
        pending_kan_seat: Option<u8>,
        submitted_types: impl IntoIterator<Item = &'a ActionType>,
    ) {
        if pending_kan_seat.is_some() {
            return;
        }
        let intercepts_draw = submitted_types.into_iter().any(|action_type| {
            matches!(
                action_type,
                ActionType::Ron | ActionType::Daiminkan | ActionType::Pon | ActionType::Chi
            )
        });
        if intercepts_draw {
            return;
        }
        if let Some(d) = discard_seat {
            self.stage_live_draw(wall, (d as usize + 1) % SEAT_COUNT);
        }
    }
}

fn live_wall_slice(wall: &WallState) -> &[u8] {
    let total = wall.tiles.len();
    let drawable = (wall.drawable_count as usize).min(total);
    &wall.tiles[total - drawable..total]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wall(tiles: Vec<u8>, drawable_count: u8, rinshan_draw_count: u8) -> WallState {
        let mut wall = WallState::new(Some(0));
        wall.tiles = tiles;
        wall.drawable_count = drawable_count;
        wall.rinshan_draw_count = rinshan_draw_count;
        wall.dora_indicators = if wall.tiles.len() > 4 {
            vec![wall.tiles[4]]
        } else {
            Vec::new()
        };
        wall
    }

    fn sorted_tiles(tiles: &[u8]) -> Vec<u8> {
        let mut copy = tiles.to_vec();
        copy.sort_unstable();
        copy
    }

    fn pop_live(wall: &mut WallState) -> u8 {
        assert!(wall.drawable_count > 0);
        wall.drawable_count -= 1;
        wall.tiles.pop().expect("live wall must be non-empty")
    }

    fn pop_rinshan(wall: &mut WallState) -> u8 {
        assert!(wall.drawable_count > 0);
        assert!(wall.rinshan_draw_count < MAX_RINSHAN_DRAWS);
        wall.rinshan_draw_count += 1;
        wall.drawable_count -= 1;
        wall.tiles.remove(0)
    }

    fn assert_wall_invariants(
        wall: &WallState,
        drawn: &[u8],
        baseline_sorted: &[u8],
        initial_indicators: &[u8],
    ) {
        let r = wall.rinshan_draw_count as usize;
        assert!(r <= MAX_RINSHAN_DRAWS as usize);
        assert_eq!(&wall.tiles[4 - r..14 - r], initial_indicators);

        let mut combined = Vec::with_capacity(wall.tiles.len() + drawn.len());
        combined.extend_from_slice(&wall.tiles);
        combined.extend_from_slice(drawn);
        combined.sort_unstable();
        assert_eq!(combined, baseline_sorted);
    }

    #[test]
    fn default_and_reset_state() {
        assert_eq!(WallSchedule::default(), WallSchedule::SingleQueue);
        assert_ne!(WallSchedule::SingleQueue, WallSchedule::PerSeatQueues);

        let wall = make_wall((0..136).collect(), 122, 0);
        let from_new = PerSeatDeck::new();
        let mut deck = PerSeatDeck::default();

        assert!(!from_new.is_enabled());
        assert!(!deck.is_enabled());
        for seat in 0..SEAT_COUNT {
            assert_eq!(deck.next_tile_for(&wall, seat), None);
            assert_eq!(deck.next_two_tiles_for(&wall, seat), [None; 2]);
        }

        deck.partition_live_wall(&wall, 0);
        assert!(deck.is_enabled());
        assert_eq!(deck.next_tile_for(&wall, 0), Some(135));

        deck.reset();
        assert!(!deck.is_enabled());
        assert_eq!(deck.lengths, [0; SEAT_COUNT]);
        assert_eq!(deck.cursors, [0; SEAT_COUNT]);
        for seat in 0..SEAT_COUNT {
            assert_eq!(deck.next_tile_for(&wall, seat), None);
            assert_eq!(deck.next_two_tiles_for(&wall, seat), [None; 2]);
        }
    }

    #[test]
    fn partition_zero_drawable_disables_and_clamps_excess_drawable() {
        let mut deck = PerSeatDeck::new();
        let full_wall = make_wall((0..136).collect(), 122, 0);
        deck.partition_live_wall(&full_wall, 0);
        assert!(deck.is_enabled());

        let zero_drawable = make_wall((0..136).collect(), 0, 0);
        deck.partition_live_wall(&zero_drawable, 0);
        assert!(!deck.is_enabled());
        assert_eq!(deck.lengths, [0; SEAT_COUNT]);

        deck.partition_live_wall(&full_wall, 0);
        let empty_wall = make_wall(Vec::new(), 10, 0);
        deck.partition_live_wall(&empty_wall, 2);
        assert!(!deck.is_enabled());

        let short_wall = make_wall(vec![10, 11, 12, 13, 14, 15], 200, 0);
        deck.partition_live_wall(&short_wall, 1);
        assert!(deck.is_enabled());
        assert_eq!(deck.lengths, [1, 2, 2, 1]);
        assert_eq!(deck.next_tile_for(&short_wall, 1), Some(15));
        assert_eq!(deck.next_tile_for(&short_wall, 2), Some(14));
        assert_eq!(deck.next_tile_for(&short_wall, 3), Some(13));
        assert_eq!(deck.next_tile_for(&short_wall, 0), Some(12));
        assert_eq!(
            deck.next_two_tiles_for(&short_wall, 1),
            [Some(15), Some(11)]
        );
        assert_eq!(
            deck.next_two_tiles_for(&short_wall, 2),
            [Some(14), Some(10)]
        );
        assert_eq!(
            deck.next_two_tiles_for(&short_wall, 3),
            [Some(13), Some(15)]
        );
        assert_eq!(
            deck.next_two_tiles_for(&short_wall, 0),
            [Some(12), Some(15)]
        );
    }

    #[test]
    fn partition_max_u8_drawable_and_large_opener_seat() {
        let wall = make_wall((0..=255).collect(), u8::MAX, 0);
        let mut deck = PerSeatDeck::new();
        deck.partition_live_wall(&wall, usize::MAX);
        assert!(deck.is_enabled());

        let start = usize::MAX % SEAT_COUNT;
        assert_eq!(deck.lengths[start], 64);
        assert_eq!(deck.lengths[(start + 1) % SEAT_COUNT], 64);
        assert_eq!(deck.lengths[(start + 2) % SEAT_COUNT], 64);
        assert_eq!(deck.lengths[(start + 3) % SEAT_COUNT], 63);
        assert!(deck.lengths.iter().all(|&len| len <= MAX_QUEUE_LEN));

        assert_eq!(deck.next_tile_for(&wall, start), Some(255));
        assert_eq!(
            deck.next_tile_for(&wall, (start + 1) % SEAT_COUNT),
            Some(254)
        );
        assert_eq!(
            deck.next_tile_for(&wall, (start + 2) % SEAT_COUNT),
            Some(253)
        );
        assert_eq!(
            deck.next_tile_for(&wall, (start + 3) % SEAT_COUNT),
            Some(252)
        );
    }

    #[test]
    fn round_robin_order_preserved_for_all_openers_and_matches_single_queue() {
        let baseline: Vec<u8> = (0..136).collect();
        let initial_indicators: [u8; 10] = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        let expected_draws: Vec<u8> = (14..=135).rev().collect();

        for opener in 0..SEAT_COUNT {
            let mut wall = make_wall(baseline.clone(), 122, 0);
            let mut deck = PerSeatDeck::new();
            deck.partition_live_wall(&wall, opener);

            let mut expected_queues: [Vec<u8>; SEAT_COUNT] = std::array::from_fn(|_| Vec::new());
            for (offset, &tile) in expected_draws.iter().enumerate() {
                expected_queues[(opener + offset) % SEAT_COUNT].push(tile);
            }
            for (seat, expected_queue) in expected_queues.iter().enumerate() {
                assert_eq!(
                    &deck.queues[seat][..deck.lengths[seat]],
                    expected_queue.as_slice()
                );
            }

            let mut drawn = Vec::with_capacity(122);
            for offset in 0..122 {
                let seat = (opener + offset) % SEAT_COUNT;
                deck.stage_live_draw(&mut wall, seat);
                assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);
                drawn.push(pop_live(&mut wall));
                assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);
            }

            assert_eq!(drawn, expected_draws);
            assert_eq!(wall.tiles, (0..14).collect::<Vec<u8>>());
        }
    }

    #[test]
    fn out_of_range_seats_and_disabled_operations_are_noops() {
        let mut wall = make_wall((0..136).collect(), 122, 0);
        let snapshot = wall.tiles.clone();

        let mut disabled = PerSeatDeck::new();
        disabled.stage_live_draw(&mut wall, 0);
        disabled.stage_supplement_draw(&mut wall, 0);
        assert_eq!(wall.tiles, snapshot);

        let mut enabled = PerSeatDeck::new();
        enabled.partition_live_wall(&wall, 0);
        for invalid_seat in [4, 5, 99, usize::MAX] {
            assert_eq!(enabled.next_tile_for(&wall, invalid_seat), None);
            assert_eq!(enabled.next_two_tiles_for(&wall, invalid_seat), [None; 2]);
            enabled.stage_live_draw(&mut wall, invalid_seat);
            enabled.stage_supplement_draw(&mut wall, invalid_seat);
            assert_eq!(wall.tiles, snapshot);
        }

        wall.drawable_count = 0;
        enabled.stage_live_draw(&mut wall, 1);
        enabled.stage_supplement_draw(&mut wall, 1);
        assert_eq!(wall.tiles, snapshot);
    }

    #[test]
    fn unconsumed_staged_tile_not_skipped_on_pon_or_chi_and_crn_phase_locked() {
        let baseline: Vec<u8> = (0..136).collect();
        let initial_indicators: [u8; 10] = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        let mut wall = make_wall(baseline.clone(), 122, 0);
        let mut deck = PerSeatDeck::new();
        deck.partition_live_wall(&wall, 0);

        let mut drawn = Vec::new();
        let all_pass = [ActionType::Pass, ActionType::Pass, ActionType::Pass];

        // Seat 0 draws its first tile (135) and discards.
        deck.stage_live_draw(&mut wall, 0);
        assert_eq!(pop_live(&mut wall), 135);
        drawn.push(135);
        assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);

        // WaitAct(Discard by seat 0) stages seat 1's tile (134) at back.
        deck.stage_wait_act(&mut wall, 0, Some(&ActionType::Discard));
        assert_eq!(wall.tiles.last().copied(), Some(134));
        assert_eq!(deck.cursors[1], 0);
        assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);

        // WaitResponse: seat 2 calls Pon; seat 1's staged 134 is NOT consumed or skipped.
        deck.stage_wait_response(
            &mut wall,
            Some(0),
            None,
            [&ActionType::Pass, &ActionType::Pon, &ActionType::Pass],
        );
        assert_eq!(deck.next_tile_for(&wall, 1), Some(134));
        assert_eq!(deck.cursors[1], 0);
        assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);

        // Seat 2 discards after Pon -> stages seat 3's locked tile (132), returning 134 to live wall.
        deck.stage_wait_act(&mut wall, 2, Some(&ActionType::Discard));
        assert_eq!(wall.tiles.last().copied(), Some(132));
        assert_eq!(deck.next_tile_for(&wall, 1), Some(134));
        assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);

        // All pass -> staging is idempotent; seat 3 draws 132.
        deck.stage_wait_response(&mut wall, Some(2), None, all_pass.iter());
        assert_eq!(wall.tiles.last().copied(), Some(132));
        assert_eq!(pop_live(&mut wall), 132);
        drawn.push(132);
        assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);

        // Seat 3 discards -> seat 0 draws its locked second tile (131).
        deck.stage_wait_act(&mut wall, 3, Some(&ActionType::Discard));
        deck.stage_wait_response(&mut wall, Some(3), None, all_pass.iter());
        assert_eq!(pop_live(&mut wall), 131);
        drawn.push(131);
        assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);

        // Seat 0 discards -> 134 staged for seat 1 again, then intercepted by Chi!
        deck.stage_wait_act(&mut wall, 0, Some(&ActionType::Discard));
        assert_eq!(wall.tiles.last().copied(), Some(134));
        deck.stage_wait_response(
            &mut wall,
            Some(0),
            None,
            [&ActionType::Chi, &ActionType::Pass, &ActionType::Pass],
        );
        assert_eq!(deck.next_tile_for(&wall, 1), Some(134));
        assert_eq!(deck.cursors[1], 0);
        assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);

        // Seat 1 discards -> seat 2 draws its locked first tile (133).
        deck.stage_wait_act(&mut wall, 1, Some(&ActionType::Discard));
        deck.stage_wait_response(&mut wall, Some(1), None, all_pass.iter());
        assert_eq!(pop_live(&mut wall), 133);
        drawn.push(133);
        assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);

        // Seat 2 discards -> seat 3 draws 128; seat 3 discards -> seat 0 draws 127.
        deck.stage_wait_act(&mut wall, 2, Some(&ActionType::Discard));
        deck.stage_wait_response(&mut wall, Some(2), None, all_pass.iter());
        assert_eq!(pop_live(&mut wall), 128);
        drawn.push(128);

        deck.stage_wait_act(&mut wall, 3, Some(&ActionType::Discard));
        deck.stage_wait_response(&mut wall, Some(3), None, all_pass.iter());
        assert_eq!(pop_live(&mut wall), 127);
        drawn.push(127);
        assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);

        // Seat 0 discards -> all pass -> seat 1 finally receives its unskipped 134!
        deck.stage_wait_act(&mut wall, 0, Some(&ActionType::Discard));
        deck.stage_wait_response(&mut wall, Some(0), None, all_pass.iter());
        assert_eq!(pop_live(&mut wall), 134);
        drawn.push(134);
        assert_eq!(deck.next_tile_for(&wall, 1), Some(130));
        assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);
    }

    #[test]
    fn next_two_tiles_for_fallback_when_queue_short_or_exhausted() {
        let mut tiles: Vec<u8> = (0..14).collect();
        tiles.extend_from_slice(&[100, 101, 102, 103]);
        let mut wall = make_wall(tiles, 4, 0);
        let mut deck = PerSeatDeck::new();
        deck.partition_live_wall(&wall, 0);

        // Each seat has exactly 1 tile in its queue.
        // Seat 0's queued tile (103) is already at the back, so fallback picks 102.
        assert_eq!(deck.next_two_tiles_for(&wall, 0), [Some(103), Some(102)]);
        // Seat 2's queued tile (101) is interior, so fallback picks the back tile 103.
        assert_eq!(deck.next_two_tiles_for(&wall, 2), [Some(101), Some(103)]);

        // Pop 103: seat 0's queue is now exhausted; live wall is [100, 101, 102].
        assert_eq!(pop_live(&mut wall), 103);
        assert_eq!(deck.next_tile_for(&wall, 0), None);
        assert_eq!(deck.next_two_tiles_for(&wall, 0), [Some(102), Some(101)]);

        let before_stage = wall.tiles.clone();
        deck.stage_live_draw(&mut wall, 0);
        assert_eq!(deck.cursors[0], deck.lengths[0]);
        assert_eq!(wall.tiles, before_stage);

        // Leave a single live tile [100].
        assert_eq!(pop_live(&mut wall), 102);
        assert_eq!(pop_live(&mut wall), 101);
        assert_eq!(deck.next_two_tiles_for(&wall, 0), [Some(100), None]);
        assert_eq!(deck.next_two_tiles_for(&wall, 3), [Some(100), None]);

        // Empty live wall.
        assert_eq!(pop_live(&mut wall), 100);
        assert_eq!(deck.next_two_tiles_for(&wall, 0), [None; 2]);

        // Duplicate tile values still produce two distinct entries.
        let dup_wall = make_wall(vec![5, 7, 9, 8, 6, 7], 6, 0);
        deck.partition_live_wall(&dup_wall, 0);
        // Seat 0 queue is [7, 7]; back-to-front scan skips 7 and picks 6.
        assert_eq!(deck.next_two_tiles_for(&dup_wall, 0), [Some(7), Some(6)]);
    }

    #[test]
    fn seat_borrowing_from_back_after_exhausting_queue() {
        let baseline: Vec<u8> = (0..84).collect();
        let initial_indicators: [u8; 10] = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        let mut wall = make_wall(baseline.clone(), 70, 0);
        let mut deck = PerSeatDeck::new();
        deck.partition_live_wall(&wall, 0);

        let initial_queues: [Vec<u8>; SEAT_COUNT] =
            std::array::from_fn(|s| deck.queues[s][..deck.lengths[s]].to_vec());
        assert_eq!(deck.lengths, [18, 18, 17, 17]);

        let mut drawn = Vec::with_capacity(70);

        // Seat 0 consumes all 18 of its pre-partitioned tiles in exact order.
        for i in 0u8..18 {
            let expected = 83 - i * 4;
            deck.stage_live_draw(&mut wall, 0);
            assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);
            let tile = pop_live(&mut wall);
            assert_eq!(tile, expected);
            drawn.push(tile);
        }
        assert_eq!(deck.next_tile_for(&wall, 0), None);

        // Seat 0 makes 7 extra draws falling back to the back of the live wall.
        for _ in 0..7 {
            let len = wall.tiles.len();
            let expected_back = wall.tiles[len - 1];
            let expected_second = wall.tiles[len - 2];
            assert_eq!(
                deck.next_two_tiles_for(&wall, 0),
                [Some(expected_back), Some(expected_second)]
            );
            deck.stage_live_draw(&mut wall, 0);
            assert_eq!(deck.cursors[0], deck.lengths[0]);
            let tile = pop_live(&mut wall);
            assert_eq!(tile, expected_back);
            drawn.push(tile);
            assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);
        }

        // Remaining 45 live tiles drawn by seats 1, 2, 3 skip borrowed tiles in order.
        let mut last_idx: [Option<usize>; SEAT_COUNT] = [None; SEAT_COUNT];
        let mut turn = 0usize;
        while wall.drawable_count > 0 {
            let seat = 1 + (turn % 3);
            let expected_queued = deck.next_tile_for(&wall, seat);
            deck.stage_live_draw(&mut wall, seat);
            assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);
            let tile = pop_live(&mut wall);
            if let Some(expected) = expected_queued {
                assert_eq!(tile, expected);
                let q_idx = initial_queues[seat]
                    .iter()
                    .position(|&t| t == tile)
                    .expect("queued tile must come from seat's initial queue");
                if let Some(prev) = last_idx[seat] {
                    assert!(q_idx > prev);
                }
                last_idx[seat] = Some(q_idx);
            }
            drawn.push(tile);
            assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);
            turn += 1;
        }

        assert_eq!(drawn.len(), 70);
        assert_eq!(wall.tiles, (0..14).collect::<Vec<u8>>());
    }

    #[test]
    fn stage_supplement_draw_idempotency_indicators_and_rinshan_guard() {
        let baseline: Vec<u8> = (0..136).collect();
        let initial_indicators: [u8; 10] = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        let mut wall = make_wall(baseline.clone(), 122, 0);
        let mut deck = PerSeatDeck::new();
        deck.partition_live_wall(&wall, 0);

        let mut drawn = Vec::new();
        for (r, &expected_tile) in [133u8, 129, 125, 121].iter().enumerate() {
            assert_eq!(wall.rinshan_draw_count as usize, r);

            deck.stage_supplement_draw(&mut wall, 2);
            assert_eq!(wall.tiles[0], expected_tile);
            assert_eq!(deck.cursors[2], r);
            assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);

            // Repeated calls before consuming index 0 are completely idempotent.
            let wall_snapshot = wall.tiles.clone();
            let cursor_snapshot = deck.cursors[2];
            deck.stage_supplement_draw(&mut wall, 2);
            deck.stage_supplement_draw(&mut wall, 2);
            assert_eq!(wall.tiles, wall_snapshot);
            assert_eq!(deck.cursors[2], cursor_snapshot);

            let taken = pop_rinshan(&mut wall);
            assert_eq!(taken, expected_tile);
            drawn.push(taken);
            assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);
        }

        // At rinshan_draw_count >= 4, index 0 is the first dora indicator and must stay untouched.
        assert_eq!(wall.rinshan_draw_count, 4);
        assert_eq!(&wall.tiles[0..10], &initial_indicators);
        let protected_wall = wall.tiles.clone();
        let protected_cursor = deck.cursors[2];
        deck.stage_supplement_draw(&mut wall, 2);
        assert_eq!(wall.tiles, protected_wall);
        assert_eq!(deck.cursors[2], protected_cursor);

        wall.rinshan_draw_count = 5;
        deck.stage_supplement_draw(&mut wall, 2);
        assert_eq!(wall.tiles, protected_wall);
        assert_eq!(deck.cursors[2], protected_cursor);

        // Staging another seat's supplement draw before consumption returns the first seat's tile to live range.
        let mut swap_wall = make_wall(baseline.clone(), 122, 0);
        deck.partition_live_wall(&swap_wall, 0);
        deck.stage_supplement_draw(&mut swap_wall, 0);
        assert_eq!(swap_wall.tiles[0], 135);
        deck.stage_supplement_draw(&mut swap_wall, 1);
        assert_eq!(swap_wall.tiles[0], 134);
        assert_eq!(deck.next_tile_for(&swap_wall, 0), Some(135));
        assert_wall_invariants(&swap_wall, &[], &baseline, &initial_indicators);

        // Exhausted queue leaves wall untouched and advances cursor to queue length.
        let mut tiny_wall = make_wall((0..16).collect(), 2, 0);
        deck.partition_live_wall(&tiny_wall, 0);
        let tiny_snapshot = tiny_wall.tiles.clone();
        deck.stage_supplement_draw(&mut tiny_wall, 2);
        assert_eq!(tiny_wall.tiles, tiny_snapshot);
        assert_eq!(deck.cursors[2], deck.lengths[2]);

        assert_eq!(pop_live(&mut tiny_wall), 15);
        let after_pop = tiny_wall.tiles.clone();
        deck.stage_supplement_draw(&mut tiny_wall, 0);
        assert_eq!(tiny_wall.tiles, after_pop);
        assert_eq!(deck.cursors[0], deck.lengths[0]);
    }

    #[test]
    fn stage_for_transition_rules_and_action_types() {
        let initial_indicators: [u8; 10] = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        let baseline: Vec<u8> = (0..136).collect();
        let mut wall = make_wall(baseline.clone(), 122, 0);
        let mut deck = PerSeatDeck::new();
        let empty_submitted: HashMap<u8, Action> = HashMap::new();

        // Disabled deck is a no-op.
        let initial_tiles = wall.tiles.clone();
        deck.stage_for_transition(
            &mut wall,
            Phase::WaitResponse,
            0,
            Some(0),
            None,
            &empty_submitted,
        );
        assert_eq!(wall.tiles, initial_tiles);

        deck.partition_live_wall(&wall, 0);

        // WaitAct with missing acting_seat entry does nothing.
        deck.stage_for_transition(&mut wall, Phase::WaitAct, 0, None, None, &empty_submitted);
        assert_eq!(wall.tiles.last().copied(), Some(135));

        // WaitResponse with no intercepting calls stages (discard_seat + 1) % 4.
        deck.stage_for_transition(
            &mut wall,
            Phase::WaitResponse,
            1,
            Some(1),
            None,
            &empty_submitted,
        );
        assert_eq!(wall.tiles.last().copied(), Some(133));

        // Wrap-around: discard_seat = 3 stages seat 0 (135).
        deck.stage_for_transition(
            &mut wall,
            Phase::WaitResponse,
            3,
            Some(3),
            None,
            &empty_submitted,
        );
        assert_eq!(wall.tiles.last().copied(), Some(135));

        // Pending kan suppresses normal live draw staging.
        let before_kan = wall.tiles.clone();
        deck.stage_for_transition(
            &mut wall,
            Phase::WaitResponse,
            0,
            Some(0),
            Some(2),
            &empty_submitted,
        );
        assert_eq!(wall.tiles, before_kan);

        // Missing discard_seat does nothing.
        deck.stage_for_transition(
            &mut wall,
            Phase::WaitResponse,
            0,
            None,
            None,
            &empty_submitted,
        );
        assert_eq!(wall.tiles, before_kan);

        // Zero drawable_count is a no-op.
        wall.drawable_count = 0;
        deck.stage_for_transition(
            &mut wall,
            Phase::WaitResponse,
            0,
            Some(0),
            None,
            &empty_submitted,
        );
        assert_eq!(wall.tiles, before_kan);
        wall.drawable_count = 122;

        // WaitAct: only Discard and Riichi stage (acting_seat + 1) % 4.
        deck.stage_wait_act(&mut wall, 0, Some(&ActionType::Discard));
        assert_eq!(wall.tiles.last().copied(), Some(134));
        deck.stage_wait_act(&mut wall, 1, Some(&ActionType::Riichi));
        assert_eq!(wall.tiles.last().copied(), Some(133));
        deck.stage_wait_act(&mut wall, 3, Some(&ActionType::Discard));
        assert_eq!(wall.tiles.last().copied(), Some(135));

        let pre_non_discard = wall.tiles.clone();
        for non_discard in [
            Some(&ActionType::Ankan),
            Some(&ActionType::Kakan),
            Some(&ActionType::Tsumo),
            Some(&ActionType::Pass),
            None,
        ] {
            deck.stage_wait_act(&mut wall, 0, non_discard);
            assert_eq!(wall.tiles, pre_non_discard);
        }

        // WaitResponse: Ron, Daiminkan, Pon, Chi, or pending_kan_seat block staging.
        let blocking_cases: &[&[ActionType]] = &[
            &[ActionType::Ron],
            &[ActionType::Pass, ActionType::Ron],
            &[ActionType::Chi, ActionType::Ron],
            &[ActionType::Daiminkan],
            &[ActionType::Pon],
            &[ActionType::Chi],
            &[ActionType::Pass, ActionType::Pon, ActionType::Pass],
        ];
        for case in blocking_cases {
            deck.stage_wait_response(&mut wall, Some(0), None, case.iter());
            assert_eq!(wall.tiles, pre_non_discard);
        }

        let all_pass = [ActionType::Pass, ActionType::Pass, ActionType::Pass];
        deck.stage_wait_response(&mut wall, Some(0), Some(1), all_pass.iter());
        assert_eq!(wall.tiles, pre_non_discard);

        deck.stage_wait_response(&mut wall, Some(0), None, all_pass.iter());
        assert_eq!(wall.tiles.last().copied(), Some(134));
        assert_wall_invariants(&wall, &[], &baseline, &initial_indicators);
    }

    #[test]
    fn shuffled_wall_state_conserves_136_tiles_and_indicators() {
        let mut wall = WallState::new(Some(2026));
        wall.shuffle();
        assert_eq!(wall.tiles.len(), 136);
        wall.drawable_count = 122;
        wall.rinshan_draw_count = 0;

        let baseline = sorted_tiles(&wall.tiles);
        let initial_indicators = wall.tiles[4..14].to_vec();

        let mut deck = PerSeatDeck::new();
        deck.partition_live_wall(&wall, 2);

        let seat_pattern = [2usize, 0, 0, 1, 3, 2, 2, 1];
        let mut drawn = Vec::with_capacity(122);
        let mut step = 0usize;

        while wall.drawable_count > 0 {
            let seat = seat_pattern[step % seat_pattern.len()];
            if step % 30 == 10 && wall.rinshan_draw_count < MAX_RINSHAN_DRAWS {
                deck.stage_supplement_draw(&mut wall, seat);
                assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);
                drawn.push(pop_rinshan(&mut wall));
            } else {
                deck.stage_live_draw(&mut wall, seat);
                assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);
                drawn.push(pop_live(&mut wall));
            }
            assert_wall_invariants(&wall, &drawn, &baseline, &initial_indicators);
            step += 1;
        }

        assert_eq!(drawn.len(), 122);
        assert_eq!(wall.rinshan_draw_count, MAX_RINSHAN_DRAWS);
        assert_eq!(wall.tiles.len(), 14);
        assert_eq!(&wall.tiles[0..10], initial_indicators.as_slice());

        for seat in 0..SEAT_COUNT {
            assert_eq!(deck.next_tile_for(&wall, seat), None);
            assert_eq!(deck.next_two_tiles_for(&wall, seat), [None; 2]);
        }
    }
}
