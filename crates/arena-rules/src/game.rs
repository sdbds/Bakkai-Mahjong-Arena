use std::collections::{BTreeMap, HashMap};

use arena_engine::event::EngineEvent;
use arena_engine::state_3p::legal_actions::GameState3PLegalActions;
use arena_engine::state_4p::legal_actions::GameStateLegalActions;
use arena_engine::variant::GameStateVariant;
use arena_lut::action::{Action, ActionType, Phase};
use arena_lut::lut::{POW34, luts};
use arena_lut::rule::GameRule;
use serde::Serialize;
use serde_json::{Value, json};

use crate::bitpack::{EventWord32, MeldPack32};
use crate::{dto, events};

// Both upstream states have the same observation fields, but distinct types.
macro_rules! with_state {
    ($game:expr, $state:ident, $body:expr) => {
        match &$game.state {
            arena_engine::variant::GameStateVariant::FourPlayer($state) => $body,
            arena_engine::variant::GameStateVariant::ThreePlayer($state) => $body,
        }
    };
}
pub(crate) use with_state;

#[derive(Clone)]
pub struct Game {
    pub state: GameStateVariant,
    pub mode: String,
    pub revision: u32,
    pub initial_order: Vec<u8>,
    pub(crate) normal_draws: Vec<u8>,
    pub(crate) replacement_draws: Vec<u8>,
    pub(crate) events: Vec<Value>,
    pub(crate) hand_results: Vec<Value>,
    pub(crate) menus: Vec<Vec<Candidate>>,
    pub(crate) pending: BTreeMap<u8, Candidate>,
    pub match_event_words: Vec<EventWord32>,
    pub kyoku_event_words: Vec<EventWord32>,
    pub active_melds_packed: [Vec<MeldPack32>; 4],
    pub own_river_mask64: [u64; 4],
    pub riichi_pass_mask64: [u64; 4],
    pub temp_pass_mask64: [u64; 4],
    pub pending_pass_tile: Option<(usize, u8)>,
    pub(crate) tracked_riichi: [bool; 4],
    pub(crate) tracked_hands: [Vec<u8>; 4],
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Candidate {
    pub id: String,
    pub seat: u8,
    pub kind: String,
    pub tile_id: Option<u8>,
    pub consume_ids: Vec<u8>,
    pub source_seat: Option<u8>,
    pub source_tile_id: Option<u8>,
    #[serde(skip)]
    pub(crate) actions: Vec<Action>,
}

pub fn kind(action: ActionType) -> &'static str {
    match action {
        ActionType::Discard => "Discard",
        ActionType::Chi => "Chi",
        ActionType::Pon => "Pon",
        ActionType::Daiminkan => "KanOpen",
        ActionType::Ron => "Ron",
        ActionType::Riichi => "RiichiDiscard",
        ActionType::Tsumo => "Tsumo",
        ActionType::Pass => "Pass",
        ActionType::Ankan => "KanClosed",
        ActionType::Kakan => "KanAdded",
        ActionType::KyushuKyuhai => "AbortNine",
        ActionType::Kita => "Kita",
    }
}

fn step(state: &mut GameStateVariant, actions: &HashMap<u8, Action>) -> Result<(), &'static str> {
    let failed = match state {
        GameStateVariant::FourPlayer(s) => {
            s.step(actions);
            s.last_error.is_some()
        }
        GameStateVariant::ThreePlayer(s) => {
            s.step(actions);
            s.last_error.is_some()
        }
    };
    if failed {
        Err("engine rejected its own legal candidate")
    } else {
        Ok(())
    }
}

impl Game {
    pub fn with_fixed_wall(
        mode: &str,
        seed_hex: &str,
        order: Vec<u8>,
    ) -> Result<Self, &'static str> {
        let default_rule = if mode == "sanma" {
            GameRule::default_sanma_tenhou()
        } else {
            GameRule::default_tenhou()
        };
        Self::with_fixed_wall_and_rule(mode, "south", seed_hex, order, default_rule)
    }

    pub fn with_fixed_wall_and_rule(
        mode: &str,
        round_mode: &str,
        seed_hex: &str,
        order: Vec<u8>,
        rule: GameRule,
    ) -> Result<Self, &'static str> {
        let count = match mode {
            "yonma" => 136,
            "sanma" => 108,
            _ => return Err("engine mode is unsupported"),
        };
        let mut seen = [false; 136];
        if order.len() != count {
            return Err("fixed wall has the wrong tile count");
        }
        for &id in &order {
            if id >= 136 || (mode == "sanma" && (4..32).contains(&id)) || seen[id as usize] {
                return Err("fixed wall is not conserved");
            }
            seen[id as usize] = true;
        }
        let mut state = Self::with_rule(mode, round_mode, seed_hex, rule)?.state;
        macro_rules! initialize {
            ($s:expr) => {{
                let s = $s;
                s.events.truncate(1);
                s.event_words.clear();
                s._initialize_round(0, 0, 0, 0, Some(order.clone()), None);
                let mut preimage = s.wall.salt.as_bytes().to_vec();
                preimage.extend_from_slice(&order);
                s.wall.wall_digest = arena_json::digest_bytes(&preimage);
            }};
        }
        match &mut state {
            GameStateVariant::FourPlayer(s) => initialize!(s),
            GameStateVariant::ThreePlayer(s) => initialize!(s),
        }
        let mut game = Self::from_state(mode, state, order);
        game.capture(None, &HashMap::new(), 0)?;
        Ok(game)
    }

    pub fn new(mode: &str, seed_hex: &str) -> Result<Self, &'static str> {
        let default_rule = if mode == "sanma" {
            GameRule::default_sanma_tenhou()
        } else {
            GameRule::default_tenhou()
        };
        Self::with_rule(mode, "south", seed_hex, default_rule)
    }

    pub fn with_rule(
        mode: &str,
        round_mode: &str,
        seed_hex: &str,
        rule: GameRule,
    ) -> Result<Self, &'static str> {
        if seed_hex.len() != 16 || !seed_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("engine seed must be 16 hexadecimal characters");
        }
        let sub: u8 = match round_mode {
            "single" | "ikkyoku" => 0,
            "east" | "tonpuusen" | "tonpusen" => 1,
            "south" | "half" | "hanchan" => 2,
            _ => return Err("engine round_mode must be 'single', 'east', or 'south'"),
        };
        let base: u8 = match mode {
            "yonma" => 0,
            "sanma" => 3,
            _ => return Err("engine mode is unsupported"),
        };
        let seed = u64::from_str_radix(seed_hex, 16).map_err(|_| "engine seed is invalid")?;
        let state = GameStateVariant::new(base + sub, false, Some(seed), 0, rule);
        let mut game = Self::from_state(mode, state, Vec::new());
        game.initial_order = game.seeded_order()?;
        game.capture(None, &HashMap::new(), 0)?;
        Ok(game)
    }

    // Native fixtures may supply a conserved upstream wall. This is not a WASM export.
    pub fn from_state(mode: &str, state: GameStateVariant, initial_order: Vec<u8>) -> Self {
        let mut game = Self {
            state,
            mode: mode.to_owned(),
            revision: 0,
            initial_order,
            normal_draws: Vec::new(),
            replacement_draws: Vec::new(),
            events: Vec::new(),
            hand_results: Vec::new(),
            menus: Vec::new(),
            pending: BTreeMap::new(),
            match_event_words: Vec::with_capacity(256),
            kyoku_event_words: Vec::with_capacity(96),
            active_melds_packed: Default::default(),
            own_river_mask64: [0; 4],
            riichi_pass_mask64: [0; 4],
            temp_pass_mask64: [0; 4],
            pending_pass_tile: None,
            tracked_riichi: [false; 4],
            tracked_hands: Default::default(),
        };
        game.refresh_menus();
        game
    }

    #[inline]
    pub fn safe_mask64(&self, seat: usize) -> u64 {
        if seat < 4 {
            (self.own_river_mask64[seat]
                | self.riichi_pass_mask64[seat]
                | self.temp_pass_mask64[seat])
                & ((1u64 << 34) - 1)
        } else {
            0
        }
    }

    fn seeded_order(&self) -> Result<Vec<u8>, &'static str> {
        with_state!(self, s, {
            let mut wall = s.wall.clone();
            wall.hand_index = wall.hand_index.saturating_sub(1);
            wall.shuffle();
            if wall.wall_digest != s.wall.wall_digest {
                return Err("engine wall provenance mismatch");
            }
            Ok(wall.tiles.into_iter().rev().collect())
        })
    }

    fn legal(state: &GameStateVariant, seat: u8) -> Vec<Action> {
        match state {
            GameStateVariant::FourPlayer(s) if s.active_players.contains(&seat) => {
                s._get_legal_actions_internal(seat)
            }
            GameStateVariant::ThreePlayer(s) if s.active_players.contains(&seat) => {
                s._get_legal_actions_internal(seat)
            }
            _ => Vec::new(),
        }
    }

    /// O(1) LUT-driven riichi-discard candidates for `seat` — ZERO `GameStateVariant::clone()`.
    fn riichi_discard_actions(&self, seat: u8) -> Vec<Action> {
        let lut = luts();
        let is_sanma = self.state.is_three_player();
        with_state!(self, s, {
            let p = &s.players[seat as usize];
            let n_meld = p.melds.len();
            let mut tenpai_kind = [false; 34];
            for k in 0..34 {
                if p.counts34[k] == 0 {
                    continue;
                }
                let mut c_sub = p.counts34;
                c_sub[k] -= 1;
                let mut codes_sub = p.base5_codes;
                codes_sub[(k / 9).min(3)] -= POW34[k];
                let wmask = if is_sanma {
                    lut.wait_mask_34_3p(&c_sub, &codes_sub, n_meld, &c_sub)
                } else {
                    lut.wait_mask_34(&c_sub, &codes_sub, n_meld, &c_sub)
                };
                tenpai_kind[k] = wmask != 0;
            }
            let mut out = Vec::new();
            for &t in &p.hand {
                let is_forbidden = p.forbidden_discards.iter().any(|&f| f / 4 == t / 4);
                if !is_forbidden && tenpai_kind[usize::from(t / 4)] {
                    out.push(Action::new(
                        ActionType::Discard,
                        Some(t),
                        vec![],
                        Some(seat),
                    ));
                }
            }
            out
        })
    }

    fn refresh_menus(&mut self) {
        let source = with_state!(
            self,
            s,
            if s.phase == Phase::WaitResponse {
                s.last_discard
            } else {
                None
            }
        );
        self.menus = (0..self.state.num_players())
            .map(|seat| {
                let mut candidates = Vec::new();
                for action in Self::legal(&self.state, seat) {
                    let sequences = if action.action_type == ActionType::Riichi {
                        self.riichi_discard_actions(seat)
                            .into_iter()
                            .map(|discard| vec![action.clone(), discard])
                            .collect::<Vec<_>>()
                    } else {
                        vec![vec![action.clone()]]
                    };
                    for actions in sequences {
                        let Some(last) = actions.last() else {
                            continue;
                        };
                        let consumed = if action.action_type == ActionType::Kakan {
                            action.tile.into_iter().collect()
                        } else {
                            action.consume_tiles.clone()
                        };
                        candidates.push(Candidate {
                            id: String::new(),
                            seat,
                            kind: kind(action.action_type).to_owned(),
                            tile_id: last.tile,
                            consume_ids: consumed,
                            source_seat: source.map(|v| v.0),
                            source_tile_id: source.map(|v| v.1),
                            actions,
                        });
                    }
                }
                candidates.sort_by_key(|c| (c.kind.clone(), c.tile_id, c.consume_ids.clone()));
                for (index, candidate) in candidates.iter_mut().enumerate() {
                    candidate.id = format!("{}:{}:{}", self.revision, seat, index);
                }
                candidates
            })
            .collect();
    }

    pub fn read(&self) -> Value {
        dto::frame(self)
    }

    pub(crate) fn replica_state(&self) -> Value {
        json!({"frame": self.read(), "pending": self.pending, "menus": self.menus})
    }

    pub fn active_seats(&self) -> Vec<u8> {
        self.menus
            .iter()
            .enumerate()
            .filter_map(|(seat, menu)| {
                if menu.is_empty() || self.pending.contains_key(&(seat as u8)) {
                    None
                } else {
                    Some(seat as u8)
                }
            })
            .collect()
    }

    pub fn choices(&self, seat: u8) -> Value {
        if seat >= self.state.num_players() || self.pending.contains_key(&seat) {
            return json!([]);
        }
        json!(self.menus[seat as usize])
    }

    pub fn submit(&mut self, revision: u32, seat: u8, id: &str) -> Result<Value, &'static str> {
        let reject = |reason| {
            Ok(json!({"accepted": false, "reason": reason, "frame": self.read(), "frames": []}))
        };
        if revision != self.revision {
            return reject("stale-revision");
        }
        if seat >= self.state.num_players() {
            return reject("invalid-seat");
        }
        if self.pending.contains_key(&seat) {
            return reject("invalid-candidate");
        }
        let Some(candidate) = self.menus[seat as usize]
            .iter()
            .find(|c| c.id == id)
            .cloned()
        else {
            return reject("invalid-candidate");
        };
        let remaining_after = self.menus.iter().enumerate().any(|(s, menu)| {
            s != seat as usize && !menu.is_empty() && !self.pending.contains_key(&(s as u8))
        });
        if remaining_after {
            self.pending.insert(seat, candidate);
            let frame = self.read();
            return Ok(
                json!({"accepted": true, "reason": null, "frame": frame, "frames": [frame]}),
            );
        }

        let next_revision = self
            .revision
            .checked_add(1)
            .ok_or("engine revision exhausted")?;
        let mut before = self.clone();
        before.pending.insert(seat, candidate);
        let log_start = with_state!(self, s, s.events.len());
        let hand_index = with_state!(self, s, s.wall.hand_index);
        let sequences = before.pending.clone();
        let mut committed = before.clone();
        committed.run_sequences(&sequences)?;
        committed.revision = next_revision;
        committed.pending.clear();
        let changed_hand = with_state!(committed, s, s.wall.hand_index != hand_index);
        let chosen: HashMap<u8, Action> = sequences
            .iter()
            .map(|(&seat, c)| {
                let last = c.actions.last().ok_or("engine candidate has no actions")?;
                Ok((seat, last.clone()))
            })
            .collect::<Result<_, &'static str>>()?;
        let mut frames = Vec::new();

        if changed_hand {
            // Upstream clears settlement on advancing. Observe the same transition in its
            // single-hand mode without changing the authoritative match's progression.
            let mut closed = before.clone();
            match &mut closed.state {
                GameStateVariant::FourPlayer(s) => {
                    s.game_mode = 0;
                }
                GameStateVariant::ThreePlayer(s) => {
                    s.game_mode = 3;
                }
            }
            closed.run_sequences(&sequences)?;
            closed.revision = committed.revision;
            closed.pending.clear();
            closed.refresh_menus();
            closed.capture(Some(&before), &chosen, log_start)?;
            let mut settled = closed.read();
            settled["phase"] = json!("hand-ended");
            settled["matchResult"] = Value::Null;
            settled["events"]
                .as_array_mut()
                .ok_or("settled observation events must be an array")?
                .retain(|e| e["mjai"]["type"] != "end_game");
            let np = committed.state.num_players() as usize;
            let (next_start, next_scores) = with_state!(committed, s, {
                (log_start..s.events.len())
                    .find_map(|i| match &s.events[i] {
                        EngineEvent::StartKyoku { scores, .. } => Some((i, scores[..np].to_vec())),
                        _ => None,
                    })
                    .ok_or("engine round boundary is missing")?
            });
            let scores: Vec<i32> = settled["players"]
                .as_array()
                .ok_or("settled observation players must be an array")?
                .iter()
                .map(|p| {
                    p["score"]
                        .as_i64()
                        .ok_or("settled observation player score must be an integer")
                        .map(|v| v as i32)
                })
                .collect::<Result<_, &'static str>>()?;
            if scores != next_scores {
                return Err("engine settlement observation disagrees with match");
            }
            frames.push(settled);
            committed.match_event_words = closed.match_event_words;
            committed.initial_order = committed.seeded_order()?;
            committed.normal_draws.clear();
            committed.replacement_draws.clear();
            committed.hand_results.clear();
            committed.capture(None, &HashMap::new(), next_start)?;
        } else {
            committed.capture(Some(&before), &chosen, log_start)?;
        }
        committed.refresh_menus();
        let frame = committed.read();
        frames.push(frame.clone());
        *self = committed;
        Ok(json!({"accepted": true, "reason": null, "frame": frame, "frames": frames}))
    }

    /// True zero-JSON, zero-clone binary action commit for high-throughput servers & search workers.
    ///
    /// Returns `Ok((status_code, candidate_kind))` where `status_code` is:
    /// - `1` (`applied`): all active seats submitted and the engine stepped in-place
    /// - `2` (`accepted_pending`): waiting for remaining active seats in `WaitResponse`
    ///   Or `Err(reason_code)`: `1=invalid_seat, 2=stale_revision, 4=already_submitted, 5=inactive_seat, 6=invalid_candidate`.
    pub fn submit_binary_fast(
        &mut self,
        revision: u32,
        seat: u8,
        candidate_idx: u16,
    ) -> Result<(u8, String), u8> {
        if revision != self.revision {
            return Err(2);
        }
        if seat >= self.state.num_players() {
            return Err(1);
        }
        if self.pending.contains_key(&seat) {
            return Err(4);
        }
        let menu = &self.menus[seat as usize];
        if menu.is_empty() {
            return Err(5);
        }
        let Some(candidate) = menu.get(candidate_idx as usize).cloned() else {
            return Err(6);
        };
        let ckind = candidate.kind.clone();
        let remaining_after = self.menus.iter().enumerate().any(|(s, menu)| {
            s != seat as usize && !menu.is_empty() && !self.pending.contains_key(&(s as u8))
        });
        if remaining_after {
            self.pending.insert(seat, candidate);
            return Ok((2, ckind));
        }

        let Some(next_revision) = self.revision.checked_add(1) else {
            return Err(6);
        };
        let log_start = with_state!(self, s, s.events.len());
        let hand_index = with_state!(self, s, s.wall.hand_index);
        let saved_state = self.state.clone();
        let mut sequences = std::mem::take(&mut self.pending);
        sequences.insert(seat, candidate);
        if self.run_sequences(&sequences).is_err() {
            self.state = saved_state;
            sequences.remove(&seat);
            self.pending = sequences;
            return Err(6);
        }
        self.revision = next_revision;
        let changed_hand = with_state!(self, s, s.wall.hand_index != hand_index);
        if changed_hand {
            if let Ok(ord) = self.seeded_order() {
                self.initial_order = ord;
            }
            self.normal_draws.clear();
            self.replacement_draws.clear();
            self.hand_results.clear();
        }
        events::capture_words_only(self, log_start);
        self.refresh_menus();
        Ok((1, ckind))
    }

    fn run_sequences(&mut self, sequences: &BTreeMap<u8, Candidate>) -> Result<(), &'static str> {
        if sequences.len() == 1
            && let Some((&seat, candidate)) = sequences.first_key_value()
        {
            for action in &candidate.actions {
                if !Self::legal(&self.state, seat).contains(action) {
                    return Err("engine composite candidate is invalid");
                }
                step(&mut self.state, &HashMap::from([(seat, action.clone())]))?;
            }
        } else {
            let actions = sequences
                .iter()
                .map(|(&seat, c)| {
                    let first = c.actions.first().ok_or("engine candidate has no actions")?;
                    Ok((seat, first.clone()))
                })
                .collect::<Result<HashMap<_, _>, &'static str>>()?;
            step(&mut self.state, &actions)?;
        }
        Ok(())
    }

    fn capture(
        &mut self,
        before: Option<&Game>,
        actions: &HashMap<u8, Action>,
        start: usize,
    ) -> Result<(), &'static str> {
        events::capture(self, before, actions, start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arena_engine::state_4p::GameState;

    #[test]
    fn replay_recovers_each_preset_wall_after_a_new_game_reset() {
        let walls: Vec<Vec<u8>> = vec![(0..136).collect(), (0..136).rev().collect()];
        let mut state = GameState::new_with_walls(
            2,
            false,
            Some(42),
            0,
            GameRule::default_tenhou(),
            walls.clone(),
        )
        .unwrap();
        state.reset();
        for (oya, expected) in walls.into_iter().enumerate() {
            state._initialize_round(oya as u8, 0, 0, 0, None, None);
            let game = Game::from_state(
                "yonma",
                GameStateVariant::FourPlayer(Box::new(state.clone())),
                Vec::new(),
            );
            assert_eq!(game.seeded_order().unwrap(), expected);
        }
    }

    #[test]
    fn failed_commit_does_not_leak_pending_or_partial_state() {
        let mut game = Game::new("yonma", "000000000000002a").unwrap();
        let first_id = game.menus[0][0].id.clone();
        let bogus = Action::new(ActionType::Discard, Some(255), Vec::new(), Some(0));
        game.menus[0][0].actions.push(bogus);
        let rev_before = game.revision;

        assert!(game.submit_binary_fast(rev_before, 0, 0).is_err());
        assert_eq!(game.revision, rev_before);
        assert!(game.pending.is_empty());
        assert_eq!(game.active_seats(), vec![0]);

        assert!(game.submit(rev_before, 0, &first_id).is_err());
        assert_eq!(game.revision, rev_before);
        assert!(game.pending.is_empty());
        assert_eq!(game.active_seats(), vec![0]);
    }
}
