//! Per-seat independent draw streams (`DrawOrder::SeatStreams`), ported from `Epsilon`.
//!
//! Under a uniformly permuted live wall, partitioning the remaining live wall into four
//! per-seat queues produces the **exact same marginal distribution** over games and hands
//! as physical single-queue `WallOrder` (by exchangeability of unseen tiles).
//!
//! Under Common Random Numbers (CRN) — both in counterfactual `BranchPool` rollouts
//! (e.g., Chi/Pon/Kan vs Pass) and in paired-wall CRN evaluation — `SeatStreams` prevents
//! a call or kan by one seat from phase-shifting every other seat's subsequent draws.

use std::collections::HashMap;

use arena_engine::state_4p::wall::WallState;
use arena_lut::action::{Action, ActionType, Phase};

/// Wall draw ordering mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DrawOrder {
    /// Physical single-queue wall order (`riichienv-core` default; required for replays).
    #[default]
    WallOrder,
    /// Per-seat draw queues partitioned from the unseen live wall (zero-bias CRN lock).
    SeatStreams,
}

/// Per-kyoku seat-stream queue state.
///
/// Design invariant: `prepare_before_step` swaps the predicted next drawer's next queued
/// tile into `wall.tiles[total - 1]` (normal draw) or `wall.tiles[0]` (rinshan draw)
/// **without** advancing the cursor prematurely. On subsequent steps, any tile that was
/// actually popped out of the live range is naturally skipped. Thus, if a discard enters
/// `Phase::WaitResponse` and an opponent calls Chi/Pon instead of the next seat drawing,
/// no stream tile is lost or misattributed.
#[derive(Clone, Debug)]
pub struct SeatStreamState {
    streams: [[u8; 72]; 4],
    lens: [u8; 4],
    cursors: [u8; 4],
    active: bool,
}

impl Default for SeatStreamState {
    fn default() -> Self {
        Self::new()
    }
}

impl SeatStreamState {
    pub const fn new() -> Self {
        Self {
            streams: [[0u8; 72]; 4],
            lens: [0; 4],
            cursors: [0; 4],
            active: false,
        }
    }

    pub const fn is_active(&self) -> bool {
        self.active
    }

    pub fn clear(&mut self) {
        self.lens = [0; 4];
        self.cursors = [0; 4];
        self.active = false;
    }

    /// Partition all currently drawable live-wall tiles (`wall.tiles[live_start..total]`)
    /// into 4 per-seat queues in draw order starting from `first_drawer` (`0..4`).
    ///
    /// Live draws in `riichienv-core` are popped from the back of `wall.tiles`
    /// (`total - 1` down to `live_start`).
    pub fn init_from_wall(&mut self, wall: &WallState, first_drawer: usize) {
        self.lens = [0; 4];
        self.cursors = [0; 4];
        let total = wall.tiles.len();
        let drawable = (wall.drawable_count as usize).min(total);
        if drawable == 0 {
            self.active = false;
            return;
        }
        let base_seat = first_drawer % 4;
        for k in 0..drawable {
            let tile = wall.tiles[total - 1 - k];
            let seat = (base_seat + k) % 4;
            let idx = self.lens[seat] as usize;
            if idx < self.streams[seat].len() {
                self.streams[seat][idx] = tile;
                self.lens[seat] += 1;
            }
        }
        self.active = true;
    }

    /// Inspect the next live tile scheduled for `seat` without mutating state.
    pub fn peek_next_live(&self, wall: &WallState, seat: usize) -> Option<u8> {
        if !self.active || seat >= 4 {
            return None;
        }
        let total = wall.tiles.len();
        let drawable = (wall.drawable_count as usize).min(total);
        let live_start = total - drawable;
        let live_slice = &wall.tiles[live_start..total];
        let mut c = self.cursors[seat] as usize;
        let len = self.lens[seat] as usize;
        while c < len {
            let t = self.streams[seat][c];
            if live_slice.contains(&t) {
                return Some(t);
            }
            c += 1;
        }
        None
    }

    /// Inspect the next two live tiles scheduled for `seat` without mutating state
    /// (used by `Table::world_enc` to keep `wall_lookahead` aligned with active seat streams).
    pub fn peek_next_two_live(&self, wall: &WallState, seat: usize) -> [Option<u8>; 2] {
        let mut out = [None, None];
        if !self.active || seat >= 4 {
            return out;
        }
        let total = wall.tiles.len();
        let drawable = (wall.drawable_count as usize).min(total);
        let live_start = total - drawable;
        let live_slice = &wall.tiles[live_start..total];
        let mut c = self.cursors[seat] as usize;
        let len = self.lens[seat] as usize;
        let mut found = 0usize;
        while c < len && found < 2 {
            let t = self.streams[seat][c];
            if live_slice.contains(&t) {
                out[found] = Some(t);
                found += 1;
            }
            c += 1;
        }
        // Fallback matching `prepare_normal_draw`: if this seat exhausted its pre-partitioned
        // stream (>18 draws), `_deal_next()` pops from the back of `live_slice`.
        if found < 2 {
            for &t in live_slice.iter().rev() {
                if out[..found].contains(&Some(t)) {
                    continue;
                }
                out[found] = Some(t);
                found += 1;
                if found >= 2 {
                    break;
                }
            }
        }
        out
    }

    /// Position `seat`'s next available stream tile at the back of `wall.tiles` (`total - 1`),
    /// which `riichienv-core::_deal_next()` pops.
    pub fn prepare_normal_draw(&mut self, wall: &mut WallState, seat: usize) {
        if !self.active || seat >= 4 {
            return;
        }
        let total = wall.tiles.len();
        let drawable = (wall.drawable_count as usize).min(total);
        if drawable == 0 || total == 0 {
            return;
        }
        let live_start = total - drawable;
        let len = self.lens[seat] as usize;
        let mut c = self.cursors[seat] as usize;
        while c < len {
            let target = self.streams[seat][c];
            if let Some(rel_pos) = wall.tiles[live_start..total]
                .iter()
                .position(|&x| x == target)
            {
                let pos = live_start + rel_pos;
                self.cursors[seat] = c as u8;
                if pos != total - 1 {
                    wall.tiles.swap(pos, total - 1);
                }
                return;
            }
            c += 1;
        }
        self.cursors[seat] = len as u8;
    }

    /// Position `seat`'s next available stream tile at `wall.tiles[0]`, which
    /// `riichienv-core` removes for a rinshan draw (`wall.tiles.remove(0)`).
    ///
    /// Safety invariant: in `riichienv-core`, omote/ura dora indicators sit at indices
    /// `(4 + 2*i) - rinshan` and `(5 + 2*i) - rinshan` with `rinshan < 4` (max 4 kans),
    /// so index `0` is strictly `< 1` and is NEVER an omote or ura indicator. Swapping
    /// an unseen live tile into index `0` preserves every revealed & hidden indicator slot
    /// and conserves the exact 136-tile multiset.
    pub fn prepare_rinshan_draw(&mut self, wall: &mut WallState, seat: usize) {
        if !self.active || seat >= 4 {
            return;
        }
        let total = wall.tiles.len();
        let drawable = (wall.drawable_count as usize).min(total);
        if drawable == 0 || total == 0 || wall.rinshan_draw_count >= 4 {
            return;
        }
        let live_start = total - drawable;
        let len = self.lens[seat] as usize;
        let mut c = self.cursors[seat] as usize;
        while c < len {
            let target = self.streams[seat][c];
            // Already positioned at slot 0 (e.g., deferred Kakan/Ankan after chankan passed).
            if wall.tiles[0] == target {
                self.cursors[seat] = c as u8;
                return;
            }
            if let Some(rel_pos) = wall.tiles[live_start..total]
                .iter()
                .position(|&x| x == target)
            {
                let pos = live_start + rel_pos;
                self.cursors[seat] = c as u8;
                wall.tiles.swap(pos, 0);
                return;
            }
            c += 1;
        }
        self.cursors[seat] = len as u8;
    }

    /// Predict the upcoming normal draw from `(phase, current_player, last_discard,
    /// pending_kan, actions)` right before `GameState::step(&actions)` runs and prepare the wall.
    ///
    /// Note: rinshan draws (`Ankan`/`Kakan`/`Daiminkan`) draw directly from the physical dead-wall
    /// rinshan slot `wall.tiles[0]` without swapping live tiles into the dead wall. This preserves
    /// exact `live_wall` vs `hidden_dead_wall` separation (`WorldEnc::wall_next_dist`), avoids
    /// pre-Chankan dead-wall mutations on `Kakan`/`Ankan`, and keeps all 4 live seat streams locked.
    pub fn prepare_before_step(
        &mut self,
        wall: &mut WallState,
        phase: Phase,
        current_player: u8,
        last_discard_actor: Option<u8>,
        pending_kan_actor: Option<u8>,
        actions: &HashMap<u8, Action>,
    ) {
        if !self.active || wall.drawable_count == 0 {
            return;
        }
        match phase {
            Phase::WaitAct => {
                let Some(act) = actions.get(&current_player) else {
                    return;
                };
                if matches!(act.action_type, ActionType::Discard | ActionType::Riichi) {
                    let next_seat = ((current_player as usize) + 1) % 4;
                    self.prepare_normal_draw(wall, next_seat);
                }
            }
            Phase::WaitResponse => {
                // If any seat chooses Ron, the round terminates (or sanchaho draw): no draw.
                if actions.values().any(|a| a.action_type == ActionType::Ron) {
                    return;
                }
                // Deferred Kakan/Ankan or Daiminkan draws rinshan directly from dead wall (`wall.tiles[0]`).
                if pending_kan_actor.is_some()
                    || actions
                        .values()
                        .any(|a| matches!(a.action_type, ActionType::Daiminkan | ActionType::Pon | ActionType::Chi))
                {
                    return;
                }
                // Everyone passed -> seat after the discarder draws normally from its seat stream.
                if let Some(discarder) = last_discard_actor {
                    let next_seat = ((discarder as usize) + 1) % 4;
                    self.prepare_normal_draw(wall, next_seat);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_wall(seed: u64) -> WallState {
        let mut w = WallState::new(Some(seed));
        w.shuffle();
        // Simulate dealing 53 tiles (4*13 + oya 14th) so 70 live + 14 dead remain (total=84).
        for _ in 0..53 {
            w.tiles.pop();
        }
        w.drawable_count = 70;
        w
    }

    #[test]
    fn seat_streams_conserves_tiles_and_indicators() {
        let mut w = sample_wall(42);
        let orig_dora = w.dora_indicators.clone();
        let orig_omote_ura: Vec<u8> = w.tiles[4..14].to_vec();
        let mut orig_sorted = w.tiles.clone();
        orig_sorted.sort_unstable();

        let mut ss = SeatStreamState::new();
        ss.init_from_wall(&w, 1);

        // Seat 2 draws a rinshan, then seat 1 draws normally, then seat 3 draws normally.
        let expect_s2 = ss.peek_next_live(&w, 2).unwrap();
        let expect_s1 = ss.peek_next_live(&w, 1).unwrap();
        let expect_s3 = ss.peek_next_live(&w, 3).unwrap();

        ss.prepare_rinshan_draw(&mut w, 2);
        assert_eq!(w.tiles[0], expect_s2);
        assert_eq!(w.dora_indicators, orig_dora);
        assert_eq!(&w.tiles[4..14], orig_omote_ura.as_slice());
        let mut cur_sorted = w.tiles.clone();
        cur_sorted.sort_unstable();
        assert_eq!(cur_sorted, orig_sorted);

        // Execute rinshan pop
        let drawn_s2 = w.tiles.remove(0);
        w.drawable_count -= 1;
        w.rinshan_draw_count += 1;
        assert_eq!(drawn_s2, expect_s2);

        // Seat 1 normal draw still gets its locked stream tile!
        ss.prepare_normal_draw(&mut w, 1);
        assert_eq!(*w.tiles.last().unwrap(), expect_s1);
        let drawn_s1 = w.tiles.pop().unwrap();
        w.drawable_count -= 1;
        assert_eq!(drawn_s1, expect_s1);

        // Seat 3 normal draw still gets its locked stream tile!
        ss.prepare_normal_draw(&mut w, 3);
        assert_eq!(*w.tiles.last().unwrap(), expect_s3);
    }

    #[test]
    fn unused_prepare_on_wait_response_does_not_skip_stream_tile() {
        let mut w = sample_wall(77);
        let mut ss = SeatStreamState::new();
        ss.init_from_wall(&w, 1);
        let s1_first = ss.peek_next_live(&w, 1).unwrap();

        // Suppose seat 0 discarded and prepare_normal_draw swapped s1_first to the back,
        // but seat 2 called Pon so seat 1 did NOT draw yet.
        ss.prepare_normal_draw(&mut w, 1);
        assert_eq!(*w.tiles.last().unwrap(), s1_first);

        // Next, seat 3 draws normally instead of seat 1:
        let s3_first = ss.peek_next_live(&w, 3).unwrap();
        ss.prepare_normal_draw(&mut w, 3);
        let d3 = w.tiles.pop().unwrap();
        w.drawable_count -= 1;
        assert_eq!(d3, s3_first);

        // When seat 1 finally gets to draw, it STILL gets `s1_first`!
        assert_eq!(ss.peek_next_live(&w, 1), Some(s1_first));
        ss.prepare_normal_draw(&mut w, 1);
        assert_eq!(w.tiles.pop().unwrap(), s1_first);
    }

    #[test]
    fn peek_next_two_live_falls_back_to_live_back_when_seat_stream_exhausted() {
        // P2-12: when a seat's 18-tile stream exhausts (e.g. heavy calling), peek_next_two_live
        // must fall back to the back of the live slice matching `prepare_normal_draw`.
        let mut w = sample_wall(123);
        let mut ss = SeatStreamState::new();
        ss.init_from_wall(&w, 0);
        // Drain all tiles belonging to seat 0's stream from the wall
        while let Some(t) = ss.peek_next_live(&w, 0) {
            ss.prepare_normal_draw(&mut w, 0);
            let popped = w.tiles.pop().unwrap();
            assert_eq!(popped, t);
            w.drawable_count -= 1;
            if w.drawable_count <= 2 {
                break;
            }
        }
        assert!(w.drawable_count >= 2);
        // Now seat 0's 18-tile stream is completely drained, yet live wall still has tiles!
        let [n1, n2] = ss.peek_next_two_live(&w, 0);
        assert_eq!(n1, w.tiles.last().copied());
        assert_eq!(n2, w.tiles.get(w.tiles.len() - 2).copied());
    }
}
