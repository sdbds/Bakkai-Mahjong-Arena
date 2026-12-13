//! Kanachan-v3 sequence feature encoding for transformer models (zero-JSON on live `EngineEvent`s).

use arena_engine::event::EngineEvent;
use arena_lut::action::{Action, ActionType};
use arena_lut::parser::mjai_to_tid;
use arena_lut::rule::GameRule;

use crate::obs_4p::Observation;

pub const SPARSE_VOCAB_SIZE: usize = 442;
pub const SPARSE_PAD: u16 = 441;
pub const MAX_SPARSE_LEN: usize = 25;

pub const PROG_DIMS: [u16; 5] = [5, 277, 3, 3, 5];
pub const MAX_PROG_LEN: usize = 512;
pub const PROG_PAD: [u16; 5] = [4, 276, 2, 2, 4];

pub const CAND_DIMS: [u16; 4] = [280, 3, 3, 4];
pub const MAX_CAND_LEN: usize = 64;
pub const CAND_PAD: [u16; 4] = [279, 2, 2, 3];

pub const NUM_NUMERIC: usize = 12;

/// Convert a 136-tile ID to kan37 (rule-aware red fives).
#[inline]
pub fn tile_id_to_kan37_with_rule(tile_id: u32, rule: &GameRule) -> u8 {
    let tile_type = (tile_id / 4) as u8;
    if tile_id < 136 && rule.is_aka_tile(tile_id as u8) {
        return match tile_type {
            4 => 0,
            13 => 10,
            22 => 20,
            _ => tile_type_to_kan37(tile_type),
        };
    }
    tile_type_to_kan37(tile_type)
}

#[inline]
pub fn tile_id_to_kan37(tile_id: u32) -> u8 {
    tile_id_to_kan37_with_rule(tile_id, &GameRule::default_tenhou())
}

#[inline]
fn tile_type_to_kan37(tile_type: u8) -> u8 {
    match tile_type {
        0..=8 => tile_type + 1,
        9..=17 => tile_type + 2,
        18..=26 => tile_type + 3,
        27..=33 => tile_type + 3,
        _ => 0,
    }
}

fn mjai_tile_to_kan37(mjai: &str, rule: &GameRule) -> Option<u8> {
    let tid = mjai_to_tid(mjai)?;
    Some(tile_id_to_kan37_with_rule(u32::from(tid), rule))
}

/// Encode a chi call into 0..90.
pub fn encode_chi(consumed: &[u8], called_tile: u8, rule: &GameRule) -> u16 {
    let mut all_tiles = vec![called_tile];
    all_tiles.extend_from_slice(consumed);
    all_tiles.sort();

    let first_type = all_tiles[0] / 4;
    let suit = first_type / 9;
    let suit_base = suit * 9;
    let seq_start = first_type - suit_base;
    let called_type = called_tile / 4;
    let call_pos = called_type - suit_base - seq_start;

    let has_red = all_tiles.iter().any(|&t| rule.is_aka_tile(t));
    let involves_five = (seq_start..=seq_start + 2).contains(&4);
    let suit_offset = u16::from(suit) * 30;
    let mut offset: u16 = 0;
    for s in 0..seq_start {
        offset += if (s..=s + 2).contains(&4) { 6 } else { 3 };
    }
    let sub_idx = if involves_five && has_red {
        3 + call_pos
    } else {
        call_pos
    };
    suit_offset + offset + u16::from(sub_idx)
}

/// Encode a pon call into 0..40.
pub fn encode_pon(consumed: &[u8], called_tile: u8, rule: &GameRule) -> u16 {
    let called_type = called_tile / 4;
    let suit = called_type / 9;
    if suit == 3 {
        return 33 + u16::from(called_type - 27);
    }
    let rank = called_type - suit * 9;
    let suit_offset = u16::from(suit) * 11;
    if rank == 4 {
        let called_is_red = rule.is_aka_tile(called_tile);
        let consumed_has_red = consumed.iter().any(|&t| rule.is_aka_tile(t));
        let sub_idx = if called_is_red {
            2
        } else if consumed_has_red {
            1
        } else {
            0
        };
        suit_offset + 4 + sub_idx
    } else {
        let idx = if rank < 4 {
            u16::from(rank)
        } else {
            u16::from(rank) + 2
        };
        suit_offset + idx
    }
}

#[inline]
fn relative_from(actor: u8, target: u8) -> u8 {
    (i16::from(target) - i16::from(actor) + 3).rem_euclid(4) as u8
}

#[inline]
fn parse_seat4(v: &serde_json::Value) -> Option<u8> {
    v.as_u64().filter(|&s| s < 4).map(|s| s as u8)
}

/// Zero-JSON progression builder directly from typed `EngineEvent`s.
pub fn progression_from_engine_events(events: &[EngineEvent], rule: &GameRule) -> Vec<[u16; 5]> {
    let mut prog: Vec<[u16; 5]> = Vec::with_capacity(events.len().min(MAX_PROG_LEN));
    for ev in events {
        let row = match ev {
            EngineEvent::StartKyoku { .. } => Some([4, 0, 2, 2, 4]),
            EngineEvent::Dahai {
                actor,
                pai,
                tsumogiri,
                riichi,
            } => {
                let k37 = tile_id_to_kan37_with_rule(u32::from(*pai), rule);
                Some([
                    u16::from(*actor),
                    1 + u16::from(k37),
                    u16::from(*tsumogiri),
                    u16::from(*riichi),
                    4,
                ])
            }
            EngineEvent::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                let type_idx = 38 + encode_chi(consumed, *pai, rule);
                let rel = relative_from(*actor, *target);
                Some([u16::from(*actor), type_idx, 2, 2, u16::from(rel)])
            }
            EngineEvent::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                let type_idx = 128 + encode_pon(consumed, *pai, rule);
                let rel = relative_from(*actor, *target);
                Some([u16::from(*actor), type_idx, 2, 2, u16::from(rel)])
            }
            EngineEvent::Daiminkan {
                actor, target, pai, ..
            } => {
                let k37 = tile_id_to_kan37_with_rule(u32::from(*pai), rule);
                let rel = relative_from(*actor, *target);
                Some([
                    u16::from(*actor),
                    168 + u16::from(k37),
                    2,
                    2,
                    u16::from(rel),
                ])
            }
            EngineEvent::Ankan {
                actor, consumed, ..
            } => {
                let tile34 = consumed[0] / 4;
                Some([u16::from(*actor), 205 + u16::from(tile34), 2, 2, 4])
            }
            EngineEvent::Kakan { actor, pai, .. } => {
                let k37 = tile_id_to_kan37_with_rule(u32::from(*pai), rule);
                Some([u16::from(*actor), 239 + u16::from(k37), 2, 2, 4])
            }
            _ => None,
        };
        if let Some(r) = row {
            prog.push(r);
            if prog.len() >= MAX_PROG_LEN {
                break;
            }
        }
    }
    prog
}

impl Observation {
    pub fn encode_seq_sparse(&self, game_style: u8) -> Vec<u16> {
        let mut tokens: Vec<u16> = Vec::with_capacity(MAX_SPARSE_LEN);
        tokens.push(u16::from(game_style.min(1)));
        tokens.push(2 + u16::from(self.player_id.min(3)));
        tokens.push(6 + u16::from(self.round_wind.min(2)));
        tokens.push(9 + u16::from(self.oya.min(3)));
        tokens.push(13 + self.count_tiles_remaining().min(69));

        for (i, &dora_tid) in self.dora_indicators.iter().take(5).enumerate() {
            let k37 = tile_id_to_kan37_with_rule(dora_tid, &self.rule);
            tokens.push(83 + (i as u16) * 37 + u16::from(k37));
        }

        for &tid in &self.hands[self.player_id as usize] {
            let tid = tid as u16;
            if tid < 136 {
                tokens.push(268 + tid);
            }
        }

        if let Some(drawn) = self
            .drawn_tile
            .or_else(|| self.get_drawn_tile_from_events())
        {
            let k37 = tile_id_to_kan37_with_rule(u32::from(drawn), &self.rule);
            tokens.push(404 + u16::from(k37));
        }
        tokens
    }

    fn count_tiles_remaining(&self) -> u16 {
        let pid = self.player_id as usize;
        let mut used: u32 = 0;
        for i in 0..4 {
            let hand_len = if i == pid || !self.hands[i].is_empty() {
                self.hands[i].len()
            } else {
                13usize.saturating_sub(3 * self.melds[i].len())
            };
            used += hand_len as u32;
            used += self.discards[i].len() as u32;
            for meld in &self.melds[i] {
                used += meld.tiles.len() as u32;
                if meld.called_tile.is_some() {
                    used = used.saturating_sub(1);
                }
            }
        }
        136u32.saturating_sub(14 + used) as u16
    }

    fn get_drawn_tile_from_events(&self) -> Option<u8> {
        for event_str in self.events.iter().rev() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(event_str) {
                let et = v["type"].as_str().unwrap_or("");
                if et == "tsumo"
                    && v["actor"].as_u64() == Some(u64::from(self.player_id))
                    && let Some(pai) = v["pai"].as_str()
                    && pai != "?"
                {
                    return mjai_to_tid(pai);
                }
                if matches!(et, "dahai" | "chi" | "pon" | "daiminkan") {
                    break;
                }
            }
        }
        None
    }

    pub fn encode_seq_numeric(&self) -> [f32; NUM_NUMERIC] {
        let mut out = [0.0f32; NUM_NUMERIC];
        let pid = self.player_id as usize;
        out[0] = f32::from(self.honba);
        out[1] = self.riichi_sticks as f32;
        for i in 0..4 {
            out[2 + i] = self.scores[(pid + i) % 4] as f32;
        }
        let (start_honba, start_riichi, start_scores) = self.parse_start_kyoku_info();
        out[6] = start_honba as f32;
        out[7] = start_riichi as f32;
        for i in 0..4 {
            out[8 + i] = start_scores[(pid + i) % 4] as f32;
        }
        out
    }

    fn parse_start_kyoku_info(&self) -> (u32, u32, [i32; 4]) {
        if let Some(info) = self.kyoku_start_info {
            return info;
        }
        for event_str in self.events.iter().rev() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(event_str)
                && v["type"].as_str() == Some("start_kyoku")
            {
                let honba = v["honba"].as_u64().unwrap_or(0) as u32;
                let kyotaku = v["kyotaku"].as_u64().unwrap_or(0) as u32;
                let mut scores = [0i32; 4];
                if let Some(arr) = v["scores"].as_array() {
                    for (i, val) in arr.iter().enumerate().take(4) {
                        scores[i] = val.as_i64().unwrap_or(0) as i32;
                    }
                }
                return (honba, kyotaku, scores);
            }
        }
        (u32::from(self.honba), self.riichi_sticks, self.scores)
    }

    pub fn encode_seq_progression(&self) -> Vec<[u16; 5]> {
        if let Some(ref cached) = self.cached_progression {
            return cached.clone();
        }
        let mut prog: Vec<[u16; 5]> = Vec::with_capacity(128);
        if self.events.is_empty() {
            // Reconstruct kyoku progression from structured state when MJAI logging is disabled.
            prog.push([4, 0, 2, 2, 4]);
            let max_turns = self.discards.iter().map(Vec::len).max().unwrap_or(0);
            let start_seat = usize::from(self.oya % 4);
            for turn in 0..max_turns {
                for offset in 0..4 {
                    let seat = (start_seat + offset) % 4;
                    if let Some(&tid) = self.discards[seat].get(turn) {
                        let k37 = tile_id_to_kan37_with_rule(tid, &self.rule);
                        let moqie = u16::from(
                            self.tsumogiri_flags[seat]
                                .get(turn)
                                .copied()
                                .unwrap_or(false),
                        );
                        let liqi = u16::from(
                            self.riichi_sutehais[seat] == Some(tid as u8)
                                && self.discards[seat][..turn].iter().all(|&prev| prev != tid),
                        );
                        prog.push([seat as u16, u16::from(k37), moqie, liqi, 4]);
                    }
                }
            }
            return prog;
        }
        let mut pending_reach_actor: Option<u8> = None;

        for event_str in &self.events {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(event_str) else {
                continue;
            };
            let Some(et) = v["type"].as_str() else {
                continue;
            };
            match et {
                "start_kyoku" => prog.push([4, 0, 2, 2, 4]),
                "reach" => {
                    if let Some(a) = parse_seat4(&v["actor"]) {
                        pending_reach_actor = Some(a);
                    }
                }
                "dahai" => {
                    let Some(actor) = parse_seat4(&v["actor"]) else {
                        continue;
                    };
                    let pai = v["pai"].as_str().unwrap_or("?");
                    if pai == "?" {
                        continue;
                    }
                    let Some(k37) = mjai_tile_to_kan37(pai, &self.rule) else {
                        continue;
                    };
                    let moqie = u16::from(v["tsumogiri"].as_bool().unwrap_or(false));
                    let liqi = if pending_reach_actor == Some(actor) {
                        pending_reach_actor = None;
                        1
                    } else {
                        0
                    };
                    prog.push([u16::from(actor), 1 + u16::from(k37), moqie, liqi, 4]);
                }
                "chi" => {
                    let Some(actor) = parse_seat4(&v["actor"]) else {
                        continue;
                    };
                    let Some(target) = parse_seat4(&v["target"]) else {
                        continue;
                    };
                    let pai = v["pai"].as_str().unwrap_or("?");
                    if pai == "?" {
                        continue;
                    }
                    let Some(called_tid) = mjai_to_tid(pai) else {
                        continue;
                    };
                    let consumed = parse_consumed_tids(&v);
                    if consumed.len() < 2 {
                        continue;
                    }
                    let type_idx = 38 + encode_chi(&consumed, called_tid, &self.rule);
                    prog.push([
                        u16::from(actor),
                        type_idx,
                        2,
                        2,
                        u16::from(relative_from(actor, target)),
                    ]);
                }
                "pon" => {
                    let Some(actor) = parse_seat4(&v["actor"]) else {
                        continue;
                    };
                    let Some(target) = parse_seat4(&v["target"]) else {
                        continue;
                    };
                    let pai = v["pai"].as_str().unwrap_or("?");
                    if pai == "?" {
                        continue;
                    }
                    let Some(called_tid) = mjai_to_tid(pai) else {
                        continue;
                    };
                    let consumed = parse_consumed_tids(&v);
                    if consumed.len() < 2 {
                        continue;
                    }
                    let type_idx = 128 + encode_pon(&consumed, called_tid, &self.rule);
                    prog.push([
                        u16::from(actor),
                        type_idx,
                        2,
                        2,
                        u16::from(relative_from(actor, target)),
                    ]);
                }
                "daiminkan" => {
                    let Some(actor) = parse_seat4(&v["actor"]) else {
                        continue;
                    };
                    let Some(target) = parse_seat4(&v["target"]) else {
                        continue;
                    };
                    let pai = v["pai"].as_str().unwrap_or("?");
                    if pai == "?" {
                        continue;
                    }
                    let Some(k37) = mjai_tile_to_kan37(pai, &self.rule) else {
                        continue;
                    };
                    prog.push([
                        u16::from(actor),
                        168 + u16::from(k37),
                        2,
                        2,
                        u16::from(relative_from(actor, target)),
                    ]);
                }
                "ankan" => {
                    let Some(actor) = parse_seat4(&v["actor"]) else {
                        continue;
                    };
                    let consumed = parse_consumed_tids(&v);
                    if consumed.is_empty() {
                        continue;
                    }
                    prog.push([u16::from(actor), 205 + u16::from(consumed[0] / 4), 2, 2, 4]);
                }
                "kakan" => {
                    let Some(actor) = parse_seat4(&v["actor"]) else {
                        continue;
                    };
                    let pai = v["pai"].as_str().unwrap_or("?");
                    if pai == "?" {
                        continue;
                    }
                    let Some(k37) = mjai_tile_to_kan37(pai, &self.rule) else {
                        continue;
                    };
                    prog.push([u16::from(actor), 239 + u16::from(k37), 2, 2, 4]);
                }
                _ => {}
            }
            if prog.len() >= MAX_PROG_LEN {
                break;
            }
        }
        prog
    }

    pub fn encode_seq_candidates(&self) -> Vec<[u16; 4]> {
        let mut cands: Vec<[u16; 4]> = Vec::with_capacity(64);
        let pid = self.player_id;
        for action in &self._legal_actions {
            if let Some(t) = self.encode_candidate_action(action, pid) {
                cands.push(t);
            }
        }
        cands
    }

    fn encode_candidate_action(&self, action: &Action, pid: u8) -> Option<[u16; 4]> {
        match action.action_type {
            ActionType::Discard => {
                let tile = action.tile?;
                let k37 = tile_id_to_kan37_with_rule(u32::from(tile), &self.rule);
                let moqie = u16::from(
                    !self.forced_tedashi
                        && self
                            .drawn_tile
                            .or_else(|| self.get_drawn_tile_from_events())
                            == Some(tile),
                );
                Some([u16::from(k37), moqie, 2, 3])
            }
            ActionType::Riichi => None,
            ActionType::Ankan => {
                let first = *action.consume_tiles.first()?;
                Some([37 + u16::from(first / 4), 2, 2, 3])
            }
            ActionType::Kakan => {
                let tile = action
                    .tile
                    .or_else(|| action.consume_tiles.first().copied())?;
                let k37 = tile_id_to_kan37_with_rule(u32::from(tile), &self.rule);
                Some([71 + u16::from(k37), 2, 2, 3])
            }
            ActionType::Tsumo => Some([108, 2, 2, 3]),
            ActionType::KyushuKyuhai => Some([109, 2, 2, 3]),
            ActionType::Pass => Some([110, 2, 2, 3]),
            ActionType::Chi => {
                let called = action.tile?;
                if action.consume_tiles.len() < 2 {
                    return None;
                }
                let type_idx = 111 + encode_chi(&action.consume_tiles, called, &self.rule);
                let target = self.find_last_discard_actor()?;
                Some([type_idx, 2, 2, u16::from(relative_from(pid, target))])
            }
            ActionType::Pon => {
                let called = action.tile?;
                if action.consume_tiles.len() < 2 {
                    return None;
                }
                let type_idx = 201 + encode_pon(&action.consume_tiles, called, &self.rule);
                let target = self.find_last_discard_actor()?;
                Some([type_idx, 2, 2, u16::from(relative_from(pid, target))])
            }
            ActionType::Daiminkan => {
                let tile = action.tile?;
                let k37 = tile_id_to_kan37_with_rule(u32::from(tile), &self.rule);
                let target = self.find_last_discard_actor()?;
                Some([
                    241 + u16::from(k37),
                    2,
                    2,
                    u16::from(relative_from(pid, target)),
                ])
            }
            ActionType::Ron => {
                let target = self.find_last_discard_actor()?;
                Some([278, 2, 2, u16::from(relative_from(pid, target))])
            }
            ActionType::Kita => None,
        }
    }

    fn find_last_discard_actor(&self) -> Option<u8> {
        if let Some(actor) = self.last_discard_actor {
            return Some(actor);
        }
        for event_str in self.events.iter().rev() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(event_str) {
                let et = v["type"].as_str().unwrap_or("");
                if et == "dahai" || et == "kakan" || et == "ankan" {
                    return parse_seat4(&v["actor"]);
                }
            }
        }
        None
    }
}

fn parse_consumed_tids(v: &serde_json::Value) -> Vec<u8> {
    let mut tids = Vec::new();
    if let Some(arr) = v["consumed"].as_array() {
        for item in arr {
            if let Some(s) = item.as_str()
                && let Some(tid) = mjai_to_tid(s)
            {
                tids.push(tid);
            }
        }
    }
    tids
}

#[cfg(test)]
mod tests {
    use arena_engine::state_4p::GameState;
    use arena_lut::rule::GameRule;

    use crate::obs_4p::build_observation_4p;

    #[test]
    fn sequence_features_populate_without_mjai_events_when_logging_skipped() {
        let mut s = GameState::new(2, true, Some(42), 0, GameRule::default_tenhou());
        assert!(s.skip_mjai_logging);
        let actor = s.active_players[0];
        let obs = build_observation_4p(&mut s, actor);
        assert!(obs.events.is_empty());
        let prog = obs.encode_seq_progression();
        assert!(
            !prog.is_empty(),
            "progression must be populated from GameState even when skip_mjai_logging=true"
        );
        let cands = obs.encode_seq_candidates();
        assert!(!cands.is_empty());

        // Also verify non-skip logging preserves progression even after incremental event drain.
        let mut s_logged = GameState::new(2, false, Some(42), 0, GameRule::default_tenhou());
        let a0 = s_logged.active_players[0];
        let obs1 = build_observation_4p(&mut s_logged, a0);
        assert!(obs1.kyoku_start_info.is_some());
        let obs2 = build_observation_4p(&mut s_logged, a0);
        assert!(
            obs2.events.is_empty(),
            "incremental drain empties obs2.events"
        );
        assert!(obs2.kyoku_start_info.is_some());
        assert_eq!(
            obs2.encode_seq_progression(),
            obs1.encode_seq_progression(),
            "cached_progression must retain full kyoku history after incremental drain"
        );
    }
}
