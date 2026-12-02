//! Full-information replay of recorded four-player mjai games on the native
//! state, for offline label generation only.
//!
//! Hands, melds, rivers, riichi and the wall counter come from the native
//! `GameState` fed with the recorded events; legal ron is the native claim
//! enumeration (yaku, own-river furiten, houtei) on that exact state. The
//! native replay handler skips response bookkeeping, so this bridge retains
//! ron windows across metadata and consecutive winners, evaluates chankan
//! with the native scorer, and preserves rinshan draw context. Temporary
//! furiten clears on the player's own discard, including after their call;
//! other players' calls do not clear it. Declining a legal ron also sets
//! permanent furiten once in riichi.
use arena_engine::{
    replay_types::MjaiEvent,
    state_4p::{GameState, legal_actions::GameStateLegalActions},
};
use arena_lut::{
    action::{Action, ActionType},
    evaluator::HandEvaluator,
    parser::mjai_to_tid,
    rule::GameRule,
    types::{Conditions, Wind},
};
use serde::Serialize;
use serde_json::Value;

/// Native hanchan game mode with Tenhou rules (double ron, triple-ron draw).
const YONMA_HANCHAN: u8 = 2;

pub struct MjaiReplay {
    state: GameState,
    response: Option<RonWindow>,
}

struct RonWindow {
    target: usize,
    eligible: [bool; 4],
}

#[derive(Clone, Debug, Serialize)]
pub struct ReplayFuriten {
    pub furiten: bool,
    pub discard: bool,
    pub temporary: bool,
    pub reach: bool,
    pub reached: bool,
}
impl Default for MjaiReplay {
    fn default() -> Self {
        Self::new()
    }
}
fn tile(pai: &str) -> Result<u8, &'static str> {
    let known = matches!(pai, "E" | "S" | "W" | "N" | "P" | "F" | "C")
        || matches!(
            pai.as_bytes(),
            [b'0'..=b'9', b'm' | b'p' | b's']
                | [b'1'..=b'7', b'z']
                | [b'5', b'm' | b'p' | b's', b'r']
        );
    if !known {
        return Err("mjai-unknown-tile");
    }
    mjai_to_tid(pai)
        .filter(|&tile| tile < 136)
        .ok_or("mjai-unknown-tile")
}
impl MjaiReplay {
    pub fn new() -> Self {
        Self::with_rule(GameRule::default_tenhou())
    }
    pub fn with_rule(rule: GameRule) -> Self {
        Self {
            state: GameState::new(YONMA_HANCHAN, true, Some(0), 0, rule),
            response: None,
        }
    }
    /// Apply one recorded event (any mjai `type`; unknown types are ignored).
    pub fn apply(&mut self, event: &Value) -> Result<(), &'static str> {
        let parsed: MjaiEvent =
            serde_json::from_value(event.clone()).map_err(|_| "mjai-event-parse")?;
        self.validate_event(&parsed)?;
        match &parsed {
            MjaiEvent::Hora { actor, target, .. } => {
                self.seat(*actor)?;
                if let Some(window) = &mut self.response {
                    if window.target == *target {
                        window.eligible[*actor] = false;
                    }
                }
            }
            MjaiEvent::Dora { .. }
            | MjaiEvent::Reach { .. }
            | MjaiEvent::ReachAccepted { .. }
            | MjaiEvent::Other => (),
            _ => self.finish_response(),
        }
        let discard = match &parsed {
            MjaiEvent::Dahai { actor, pai, .. } => Some((*actor, tile(pai)?)),
            _ => None,
        };
        if let Some((actor, _)) = discard {
            self.seat(actor)?;
            self.state.players[actor].missed_agari_doujun = false;
        }
        let kan_response = match &parsed {
            MjaiEvent::Kakan { actor, pai } => Some(RonWindow {
                target: *actor,
                eligible: self.kan_ronners(*actor, tile(pai)?, false)?,
            }),
            MjaiEvent::Ankan { actor, consumed } => Some(RonWindow {
                target: *actor,
                eligible: self.kan_ronners(
                    *actor,
                    tile(consumed.first().ok_or("mjai-missing-kan-tile")?)?,
                    true,
                )?,
            }),
            _ => None,
        };
        match &parsed {
            MjaiEvent::Tsumo { actor, .. } => {
                self.state.is_rinshan_flag =
                    self.state.is_after_kan && self.state.current_player as usize == *actor;
                self.state.is_after_kan = false;
            }
            MjaiEvent::Kan { .. } | MjaiEvent::Ankan { .. } | MjaiEvent::Kakan { .. } => {
                self.state.is_after_kan = true;
            }
            MjaiEvent::Chi { .. } | MjaiEvent::Pon { .. } => {
                self.state.is_after_kan = false;
                self.state.is_rinshan_flag = false;
            }
            MjaiEvent::Dahai { .. } => self.state.is_after_kan = false,
            _ => (),
        }
        self.state.apply_mjai_event(parsed);
        if let Some(window) = kan_response {
            self.response = Some(window);
        }
        if let Some((actor, discarded)) = discard {
            let mut eligible = [false; 4];
            let disc_bit = 1u64 << (discarded / 4);
            for seat in (0..4).filter(|&s| s != actor) {
                if let Some(mask) = self.fast_wait_mask(seat)? {
                    if (mask & disc_bit) == 0 {
                        continue;
                    }
                }
                let (legals, missed) = self.discard_claims(seat, actor, discarded);
                if missed {
                    self.state.players[seat].missed_agari_doujun = true;
                }
                if legals.iter().any(|a| a.action_type == ActionType::Ron) {
                    eligible[seat] = true;
                }
            }
            self.response = Some(RonWindow {
                target: actor,
                eligible,
            });
        }
        Ok(())
    }
    fn validate_event(&self, event: &MjaiEvent) -> Result<(), &'static str> {
        let tiles = |faces: &[String], expected: usize| -> Result<(), &'static str> {
            if faces.len() != expected {
                return Err("mjai-tile-list-size");
            }
            for face in faces {
                tile(face)?;
            }
            Ok(())
        };
        match event {
            MjaiEvent::StartKyoku {
                bakaze,
                kyoku,
                oya,
                scores,
                dora_marker,
                tehais,
                ..
            } => {
                self.seat(usize::from(*oya))?;
                if !matches!(bakaze.as_str(), "E" | "S" | "W" | "N") || !(1..=4).contains(kyoku) {
                    return Err("mjai-round-fields");
                }
                if scores.len() != 4 || tehais.len() != 4 {
                    return Err("mjai-four-player-deal-required");
                }
                // Native mjai replay starts before the dealer's opening draw.
                for hand in tehais {
                    tiles(hand, 13)?;
                }
                tile(dora_marker)?;
            }
            MjaiEvent::Tsumo { actor, pai }
            | MjaiEvent::Dahai { actor, pai, .. }
            | MjaiEvent::Kakan { actor, pai } => {
                self.seat(*actor)?;
                tile(pai)?;
            }
            MjaiEvent::Chi {
                actor,
                target,
                pai,
                consumed,
            }
            | MjaiEvent::Pon {
                actor,
                target,
                pai,
                consumed,
            }
            | MjaiEvent::Kan {
                actor,
                target,
                pai,
                consumed,
            } => {
                self.seat(*actor)?;
                self.seat(*target)?;
                if actor == target {
                    return Err("mjai-self-call");
                }
                tile(pai)?;
                tiles(
                    consumed,
                    if matches!(event, MjaiEvent::Kan { .. }) {
                        3
                    } else {
                        2
                    },
                )?;
            }
            MjaiEvent::Ankan { actor, consumed } => {
                self.seat(*actor)?;
                tiles(consumed, 4)?;
            }
            MjaiEvent::Dora { dora_marker } => {
                tile(dora_marker)?;
            }
            MjaiEvent::Reach { actor }
            | MjaiEvent::ReachAccepted { actor }
            | MjaiEvent::Kita { actor } => {
                self.seat(*actor)?;
            }
            MjaiEvent::Hora {
                actor,
                target,
                pai,
                uradora_markers,
                ..
            } => {
                self.seat(*actor)?;
                self.seat(*target)?;
                if let Some(pai) = pai {
                    tile(pai)?;
                }
                if let Some(markers) = uradora_markers {
                    for marker in markers {
                        tile(marker)?;
                    }
                }
            }
            _ => (),
        }
        Ok(())
    }
    fn finish_response(&mut self) {
        if let Some(window) = self.response.take() {
            for (seat, passed) in window.eligible.into_iter().enumerate() {
                if passed {
                    let player = &mut self.state.players[seat];
                    player.missed_agari_doujun = true;
                    if player.riichi_declared {
                        player.missed_agari_riichi = true;
                    }
                }
            }
        }
    }
    fn discard_claims(&self, seat: usize, actor: usize, tile: u8) -> (Vec<Action>, bool) {
        if self.state.is_rinshan_flag && self.state.wall.drawable_count == 0 {
            // Tenhou permits houtei on the final discard after a rinshan draw.
            // The pinned engine ties ron's houtei to its tsumo/rinshan flag;
            // override only this rare ron query, never the recorded draw state.
            let mut ron_context = self.state.clone();
            ron_context.is_rinshan_flag = false;
            ron_context._get_claim_actions_for_player(seat as u8, actor as u8, tile)
        } else {
            self.state
                ._get_claim_actions_for_player(seat as u8, actor as u8, tile)
        }
    }
    fn kan_ronners(&self, actor: usize, tile: u8, closed: bool) -> Result<[bool; 4], &'static str> {
        self.seat(actor)?;
        let mut eligible = [false; 4];
        if closed && !self.state.rule.allows_ron_on_ankan_for_kokushi_musou {
            return Ok(eligible);
        }
        // The pinned native kakan path uses the same evaluator, with chankan
        // enabled and all furiten reasons checked before scoring.
        let kan_bit = 1u64 << (tile / 4);
        for (seat, allowed) in eligible.iter_mut().enumerate() {
            if seat == actor {
                continue;
            }
            if let Some(mask) = self.fast_wait_mask(seat)? {
                if (mask & kan_bit) == 0 {
                    continue;
                }
            }
            if self.furiten(seat)?.furiten {
                continue;
            }
            let player = self.seat(seat)?;
            let score = HandEvaluator::new(player.hand.clone(), player.melds.clone()).calc(
                tile,
                self.state.wall.dora_indicators.clone(),
                vec![],
                Some(Conditions {
                    chankan: true,
                    riichi: player.riichi_declared,
                    double_riichi: player.double_riichi_declared,
                    ippatsu: player.ippatsu_cycle,
                    player_wind: Wind::from((seat as u8 + 4 - self.state.oya) % 4),
                    round_wind: Wind::from(self.state.round_wind),
                    riichi_sticks: self.state.riichi_sticks,
                    honba: u32::from(self.state.honba),
                    ..Default::default()
                }),
            );
            *allowed =
                score.is_win && (!closed || score.yaku.iter().any(|id| [42, 49].contains(id)));
        }
        Ok(eligible)
    }
    fn seat(
        &self,
        seat: usize,
    ) -> Result<&arena_engine::state_4p::player::PlayerState, &'static str> {
        self.state.players.get(seat).ok_or("mjai-invalid-seat")
    }
    /// O(1) zero-allocation MahJax LUT 34-bit wait mask for valid 13-slot hands (`None` on malformed sizes).
    #[inline]
    fn fast_wait_mask(&self, seat: usize) -> Result<Option<u64>, &'static str> {
        let player = self.seat(seat)?;
        let n_meld = player.melds.len();
        if n_meld > 4 || player.hand.len() + n_meld * 3 != 13 {
            return Ok(None);
        }
        let mut counts = [0u8; 34];
        let mut owned = [0u8; 34];
        for &t in &player.hand {
            let k = usize::from(t / 4);
            if k >= 34 {
                return Ok(None);
            }
            counts[k] += 1;
            owned[k] += 1;
            if counts[k] > 4 {
                return Ok(None);
            }
        }
        for m in &player.melds {
            for &t in &m.tiles {
                let k = usize::from(t / 4);
                if k >= 34 {
                    return Ok(None);
                }
                owned[k] += 1;
                if owned[k] > 4 {
                    return Ok(None);
                }
            }
        }
        let lut = crate::mahjax_lut::luts();
        let codes = crate::mahjax_lut::encode34(&counts);
        if lut.shanten(&counts, &codes, n_meld) != 0 {
            return Ok(Some(0));
        }
        Ok(Some(lut.wait_mask_34(&counts, &codes, n_meld, &owned)))
    }
    /// Whether `seat` may legally ron `pai` discarded now by `discarder`.
    pub fn can_ron(&self, seat: usize, discarder: usize, pai: &str) -> Result<bool, &'static str> {
        self.seat(seat)?;
        self.seat(discarder)?;
        if seat == discarder {
            return Err("mjai-self-ron");
        }
        let t = tile(pai)?;
        if let Some(mask) = self.fast_wait_mask(seat)? {
            if (mask & (1u64 << (t / 4))) == 0 {
                return Ok(false);
            }
        }
        let (legals, _) = self.discard_claims(seat, discarder, t);
        Ok(legals.iter().any(|a| a.action_type == ActionType::Ron))
    }
    /// Concealed tile-type counts of `seat` (the drawn tile included).
    pub fn concealed_types(&self, seat: usize) -> Result<[u8; 34], &'static str> {
        let mut counts = [0u8; 34];
        for &t in &self.seat(seat)?.hand {
            counts[usize::from(t / 4)] += 1;
        }
        Ok(counts)
    }
    /// Concealed tile faces of `seat`: 0..34 types, 34/35/36 red m/p/s fives.
    pub fn concealed_faces(&self, seat: usize) -> Result<Vec<u8>, &'static str> {
        Ok(self
            .seat(seat)?
            .hand
            .iter()
            .map(|&t| match t {
                16 => 34,
                52 => 35,
                88 => 36,
                t => t / 4,
            })
            .collect())
    }
    /// Native shape waits of a 13-slot hand, independent of the bakkai analyzer.
    pub fn shape_waits(&self, seat: usize) -> Result<[bool; 34], &'static str> {
        if let Some(mask) = self.fast_wait_mask(seat)? {
            let mut waits = [false; 34];
            let mut rem = mask;
            while rem != 0 {
                let k = rem.trailing_zeros() as usize;
                waits[k] = true;
                rem &= rem - 1;
            }
            return Ok(waits);
        }
        let player = self.seat(seat)?;
        let mut waits = [false; 34];
        for w in HandEvaluator::new(player.hand.clone(), player.melds.clone()).get_waits_u8() {
            waits[usize::from(w)] = true;
        }
        Ok(waits)
    }
    /// Native distance on the current concealed thirteen-slot hand.
    pub fn shanten(&self, seat: usize) -> Result<i8, &'static str> {
        let player = self.seat(seat)?;
        if player.melds.len() > 4 || player.hand.len() + player.melds.len() * 3 != 13 {
            return Err("mjai-reader-requires-thirteen-tiles");
        }
        crate::analysis::distance_from_counts(
            crate::profiles::Mode::Yonma,
            &self.concealed_types(seat)?,
            (4 - player.melds.len()) as u8,
        )
    }
    /// The same pre-response furiten state used by native legal ron.
    pub fn furiten(&self, seat: usize) -> Result<ReplayFuriten, &'static str> {
        let player = self.seat(seat)?;
        let discard = if let Some(mask) = self.fast_wait_mask(seat)? {
            mask != 0
                && player
                    .discards
                    .iter()
                    .any(|&tile| (mask & (1u64 << (tile / 4))) != 0)
        } else {
            let waits = self.shape_waits(seat)?;
            player
                .discards
                .iter()
                .any(|tile| waits[usize::from(tile / 4)])
        };
        let temporary = player.missed_agari_doujun;
        let reach = player.missed_agari_riichi;
        Ok(ReplayFuriten {
            furiten: discard || temporary || reach,
            discard,
            temporary,
            reach,
            reached: player.riichi_declared,
        })
    }
    pub fn melds(&self, seat: usize) -> Result<usize, &'static str> {
        Ok(self.seat(seat)?.melds.len())
    }
    pub fn riichi_declared(&self, seat: usize) -> Result<bool, &'static str> {
        Ok(self.seat(seat)?.riichi_declared)
    }
    pub fn score(&self, seat: usize) -> Result<i32, &'static str> {
        Ok(self.seat(seat)?.score)
    }
    pub fn riichi_sticks(&self) -> u32 {
        self.state.riichi_sticks
    }
    /// Live wall tiles still drawable.
    pub fn drawable(&self) -> u8 {
        self.state.wall.drawable_count
    }
}

#[cfg(test)]
mod response_tests {
    use super::*;
    use crate::{notation::TileHand, profiles::Mode};
    use serde_json::json;

    fn hand(text: &str) -> Vec<String> {
        TileHand::decode(Mode::Yonma, text)
            .unwrap()
            .tiles()
            .iter()
            .map(|face| {
                let kind = face.kind();
                if kind >= 27 {
                    ["E", "S", "W", "N", "P", "F", "C"][usize::from(kind - 27)].to_owned()
                } else {
                    format!(
                        "{}{}{}",
                        kind % 9 + 1,
                        ["m", "p", "s"][usize::from(kind / 9)],
                        if face.is_red() { "r" } else { "" }
                    )
                }
            })
            .collect()
    }

    fn start(hands: [&str; 4]) -> Value {
        json!({"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0,
            "kyotaku": 0, "oya": 0, "scores": [25000, 25000, 25000, 25000], "dora_marker": "9s",
            "tehais": hands.map(hand)})
    }

    fn draw(actor: usize, pai: &str) -> Value {
        json!({"type": "tsumo", "actor": actor, "pai": pai})
    }

    fn discard(actor: usize, pai: &str) -> Value {
        json!({"type": "dahai", "actor": actor, "pai": pai, "tsumogiri": true})
    }

    fn assert_inventory(events: &[Value]) {
        let mut counts = [0u8; 34];
        let mut ordinary_fives = [0u8; 3];
        let mut red_fives = [0u8; 3];
        let mut spend = |pai: &str| {
            let tile = tile(pai).unwrap();
            counts[usize::from(tile / 4)] += 1;
            assert!(counts[usize::from(tile / 4)] <= 4, "too many {pai}");
            if [4, 13, 22].contains(&(tile / 4)) {
                let suit = usize::from(tile / 36);
                if [16, 52, 88].contains(&tile) {
                    red_fives[suit] += 1;
                    assert!(red_fives[suit] <= 1, "too many red {pai}");
                } else {
                    ordinary_fives[suit] += 1;
                    assert!(ordinary_fives[suit] <= 3, "too many ordinary {pai}");
                }
            }
        };
        for event in events {
            match event["type"].as_str().unwrap() {
                "start_kyoku" => {
                    for tiles in event["tehais"].as_array().unwrap() {
                        assert_eq!(tiles.as_array().unwrap().len(), 13);
                        for tile in tiles.as_array().unwrap() {
                            spend(tile.as_str().unwrap());
                        }
                    }
                    spend(event["dora_marker"].as_str().unwrap());
                }
                "tsumo" => spend(event["pai"].as_str().unwrap()),
                "dora" => spend(event["dora_marker"].as_str().unwrap()),
                _ => (),
            }
        }
    }

    fn replay(events: &[Value]) -> MjaiReplay {
        assert_inventory(events);
        let mut replay = MjaiReplay::new();
        for event in events {
            replay.apply(event).unwrap();
        }
        replay
    }

    fn kakan_prefix(waiter: &str, second_waiter: Option<&str>, riichi: bool) -> Vec<Value> {
        let mut events = vec![start([
            "m22p345999s678z11",
            waiter,
            second_waiter.unwrap_or("m111777s222444z6"),
            "m888p234s111z4447",
        ])];
        for (actor, pai) in [(0, "1m"), (1, "9m"), (2, "1p"), (3, "2m")] {
            events.extend([draw(actor, pai), discard(actor, pai)]);
        }
        events.push(
            json!({"type": "pon", "actor": 0, "target": 3, "pai": "2m", "consumed": ["2m", "2m"]}),
        );
        events.push(json!({"type": "dahai", "actor": 0, "pai": "E", "tsumogiri": false}));
        events.push(draw(1, "9m"));
        if riichi {
            events.push(json!({"type": "reach", "actor": 1}));
        }
        events.push(discard(1, "9m"));
        if riichi {
            events.push(json!({"type": "reach_accepted", "actor": 1}));
        }
        for (actor, pai) in [(2, "1p"), (3, "9s")] {
            events.extend([draw(actor, pai), discard(actor, pai)]);
        }
        events
    }

    #[test]
    fn own_pon_discard_clears_temporary_even_without_a_new_draw() {
        let mut events = vec![start([
            "m22334456p678s55",
            "m111888999s111z1",
            "p112233445599z6",
            "s223344667788z7",
        ])];
        for (actor, pai) in [(0, "P"), (1, "7m"), (2, "2m")] {
            events.extend([draw(actor, pai), discard(actor, pai)]);
        }
        events.push(
            json!({"type": "pon", "actor": 0, "target": 2, "pai": "2m", "consumed": ["2m", "2m"]}),
        );
        events.push(json!({"type": "dahai", "actor": 0, "pai": "3m", "tsumogiri": false}));
        events.push(draw(1, "5m"));
        let mut replay = replay(&events);
        assert!(!replay.furiten(0).unwrap().temporary);
        assert!(replay.can_ron(0, 1, "5m").unwrap());
        replay.apply(&discard(1, "5m")).unwrap();
        for (actor, pai) in [(2, "6p"), (3, "9s")] {
            replay.apply(&draw(actor, pai)).unwrap();
            replay.apply(&discard(actor, pai)).unwrap();
        }
        replay.apply(&draw(0, "P")).unwrap();
        assert!(replay.furiten(0).unwrap().temporary);
        replay.apply(&discard(0, "P")).unwrap();
        assert!(!replay.furiten(0).unwrap().temporary);
        assert!(replay.can_ron(0, 1, "5m").unwrap());
    }

    #[test]
    fn normal_turn_chi_or_pon_clears_temporary_only_on_its_discard() {
        for chi in [false, true] {
            let mut events = vec![start([
                "m22334456p678s55",
                "m111888999s111z1",
                "p112233445599z6",
                "s223344667788z7",
            ])];
            for (actor, pai) in [(0, "P"), (1, "7m"), (2, "6p"), (3, "2m")] {
                events.extend([draw(actor, pai), discard(actor, pai)]);
            }
            let mut replay = replay(&events);
            assert!(replay.furiten(0).unwrap().temporary);
            replay
                .apply(&json!({"type": if chi { "chi" } else { "pon" },
                "actor": 0, "target": 3, "pai": "2m",
                "consumed": if chi { ["3m", "4m"] } else { ["2m", "2m"] }}))
                .unwrap();
            assert!(replay.furiten(0).unwrap().temporary);
            replay
                .apply(&json!({"type": "dahai", "actor": 0, "pai": "3m", "tsumogiri": false}))
                .unwrap();
            assert!(!replay.furiten(0).unwrap().temporary);
            assert!(replay.can_ron(0, 1, if chi { "5s" } else { "5m" }).unwrap());
        }
    }

    #[test]
    fn kakan_pass_waits_for_action_past_metadata_then_blocks_ron() {
        let mut events = kakan_prefix("m34p456678s33355", None, false);
        events.push(draw(0, "2m"));
        let mut replay = replay(&events);
        assert!(replay.can_ron(1, 0, "2m").unwrap());
        replay
            .apply(&json!({"type": "kakan", "actor": 0, "pai": "2m"}))
            .unwrap();
        assert!(!replay.furiten(1).unwrap().temporary);
        replay
            .apply(&json!({"type": "dora", "dora_marker": "W"}))
            .unwrap();
        assert!(!replay.furiten(1).unwrap().temporary);
        replay.apply(&draw(0, "5m")).unwrap();
        assert!(replay.furiten(1).unwrap().temporary);
        assert!(!replay.can_ron(1, 0, "5m").unwrap());
    }

    #[test]
    fn chankan_alone_is_enough_for_pass_furiten_and_riichi_pass_is_permanent() {
        for riichi in [false, true] {
            let waiter = if riichi {
                "m34p456678s33355"
            } else {
                "m34p456678z11333"
            };
            let mut events = kakan_prefix(waiter, None, riichi);
            events.push(draw(0, "2m"));
            let mut replay = replay(&events);
            assert_eq!(replay.can_ron(1, 0, "2m").unwrap(), riichi);
            replay
                .apply(&json!({"type": "kakan", "actor": 0, "pai": "2m"}))
                .unwrap();
            replay.apply(&draw(0, "5m")).unwrap();
            assert!(replay.furiten(1).unwrap().temporary);
            assert_eq!(replay.furiten(1).unwrap().reach, riichi);
            replay.apply(&discard(0, "5m")).unwrap();
            replay.apply(&draw(1, "8s")).unwrap();
            replay.apply(&discard(1, "8s")).unwrap();
            assert!(!replay.furiten(1).unwrap().temporary);
            assert_eq!(replay.furiten(1).unwrap().reach, riichi);
            if riichi {
                assert!(!replay.can_ron(1, 2, "5m").unwrap());
            }
        }
    }

    #[test]
    fn consecutive_ron_winners_are_not_misclassified_as_passes() {
        for (kakan, riichi) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut events = kakan_prefix("m34p456678s33355", Some("m34p123s456z55666"), riichi);
            events.push(draw(0, "2m"));
            let mut replay = replay(&events);
            for seat in [1, 2] {
                assert!(replay.can_ron(seat, 0, "2m").unwrap());
            }
            if kakan {
                replay
                    .apply(&json!({"type": "kakan", "actor": 0, "pai": "2m"}))
                    .unwrap();
                replay
                    .apply(&json!({"type": "dora", "dora_marker": "W"}))
                    .unwrap();
            } else {
                replay.apply(&discard(0, "2m")).unwrap();
            }
            for seat in [1, 2] {
                replay
                    .apply(&json!({"type": "hora", "actor": seat, "target": 0}))
                    .unwrap();
                assert!(!replay.furiten(seat).unwrap().temporary);
            }
            replay.apply(&json!({"type": "end_kyoku"})).unwrap();
            for seat in [1, 2] {
                assert!(!replay.furiten(seat).unwrap().furiten);
            }
        }
    }

    #[test]
    fn ending_a_ron_group_marks_only_the_eligible_non_winner_as_a_passer() {
        let mut events = kakan_prefix("m34p456678s33355", Some("m34p123s456z55666"), true);
        events.push(draw(0, "2m"));
        let mut replay = replay(&events);
        replay.apply(&discard(0, "2m")).unwrap();
        replay
            .apply(&json!({"type": "hora", "actor": 1, "target": 0}))
            .unwrap();
        assert!(!replay.furiten(1).unwrap().furiten);
        assert!(!replay.furiten(2).unwrap().temporary);
        replay.apply(&json!({"type": "end_kyoku"})).unwrap();
        assert!(!replay.furiten(1).unwrap().furiten);
        assert!(replay.furiten(2).unwrap().temporary);
    }

    #[test]
    fn tenhou_closed_kan_never_offers_kokushi_ron_or_pass_furiten() {
        for riichi in [false, true] {
            let mut events = vec![start([
                "m111p23488s567z66",
                "m9p19s19z11234567",
                "m222333444p22s66",
                "m99p555666777s33",
            ])];
            for (actor, pai) in [(0, "W"), (1, "8s"), (2, "9p"), (3, "4s")] {
                events.push(draw(actor, pai));
                if actor == 1 && riichi {
                    events.push(json!({"type": "reach", "actor": 1}));
                }
                events.push(discard(actor, pai));
                if actor == 1 && riichi {
                    events.push(json!({"type": "reach_accepted", "actor": 1}));
                }
            }
            events.push(draw(0, "1m"));
            let mut replay = replay(&events);
            assert!(replay.can_ron(1, 0, "1m").unwrap());
            replay
                .apply(&json!({"type": "ankan", "actor": 0, "consumed": ["1m", "1m", "1m", "1m"]}))
                .unwrap();
            replay.apply(&draw(0, "6m")).unwrap();
            assert!(!replay.furiten(1).unwrap().temporary);
            assert!(!replay.furiten(1).unwrap().reach);
        }
    }

    #[test]
    fn last_rinshan_and_last_live_discards_both_allow_houtei() {
        let events = kakan_prefix("m46p123567s789z11", None, false);
        let mut ordinary = replay(&events);
        ordinary.state.wall.drawable_count = 1;
        ordinary.apply(&draw(0, "5m")).unwrap();
        assert_eq!(ordinary.drawable(), 0);
        assert!(ordinary.can_ron(1, 0, "5m").unwrap());

        let mut rinshan = replay(&events);
        rinshan.apply(&draw(0, "2m")).unwrap();
        rinshan.state.wall.drawable_count = 1;
        rinshan
            .apply(&json!({"type": "kakan", "actor": 0, "pai": "2m"}))
            .unwrap();
        rinshan
            .apply(&json!({"type": "dora", "dora_marker": "W"}))
            .unwrap();
        rinshan.apply(&draw(0, "5m")).unwrap();
        assert_eq!(rinshan.drawable(), 0);
        assert!(rinshan.state.is_rinshan_flag);
        assert!(rinshan.can_ron(1, 0, "5m").unwrap());
    }

    fn recorded_ron_cases() -> Vec<Value> {
        include_str!("../tests/fixtures/tenhou_v24_recorded_ron.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn assert_recorded_ron(case: &Value) {
        let events = case["events"].as_array().unwrap();
        let hora = events.last().unwrap();
        let discarder = hora["target"].as_u64().unwrap() as usize;
        let winner = hora["actor"].as_u64().unwrap() as usize;
        let discard = &events[events.len() - 2];
        assert_eq!(discard["type"], "dahai");
        assert_eq!(discard["actor"], discarder);
        let replay = replay(&events[..events.len() - 2]);
        assert!(
            replay
                .can_ron(winner, discarder, discard["pai"].as_str().unwrap())
                .unwrap(),
            "recorded ron {} event {} rejected: {:?}",
            case["game_id"],
            case["original_hora_event"],
            replay.furiten(winner).unwrap()
        );
    }

    #[test]
    fn recorded_toimen_and_shimocha_pon_wins_clear_no_yaku_temporary_furiten() {
        for case in recorded_ron_cases().iter().filter(|case| {
            case["game_id"] == "fe7e20d46c10abbe8ebc9a40"
                || case["game_id"] == "ae3e39d55d8fd5aca963da4e"
        }) {
            assert_recorded_ron(case);
        }
    }

    #[test]
    fn recorded_ankan_and_kakan_last_discards_allow_houtei_ron() {
        for case in recorded_ron_cases().iter().filter(|case| {
            case["game_id"] == "c1d95ac9122cd6b3fbce15e8"
                || case["game_id"] == "33b1dd0b2fb5f50c2f097f72"
        }) {
            assert_recorded_ron(case);
        }
    }

    #[test]
    fn another_players_inverse_pon_does_not_clear_a_waiting_players_furiten() {
        let mut events = vec![start([
            "m22334456p678s55",
            "m111888999s11z66",
            "p112233445599z6",
            "s223344667788z7",
        ])];
        for (actor, pai) in [(0, "P"), (1, "7m"), (2, "F")] {
            events.extend([draw(actor, pai), discard(actor, pai)]);
        }
        events.push(
            json!({"type": "pon", "actor": 1, "target": 2, "pai": "F", "consumed": ["F", "F"]}),
        );
        events.push(json!({"type": "dahai", "actor": 1, "pai": "1s", "tsumogiri": false}));
        events.push(draw(2, "7m"));
        let replay = replay(&events);
        assert!(replay.furiten(0).unwrap().temporary);
        assert!(!replay.can_ron(0, 2, "7m").unwrap());
    }

    #[test]
    fn unknown_initial_tile_is_rejected_instead_of_becoming_one_man() {
        let mut event = start([
            "m22334456p678s55",
            "m111888999s111z1",
            "p112233445599z6",
            "s223344667788z7",
        ]);
        event["tehais"][0][0] = json!("invalid-tile");
        let mut replay = MjaiReplay::new();
        assert!(replay.apply(&event).is_err());
    }

    #[test]
    fn malformed_fields_fail_before_native_replay_mutates_state() {
        let initial = start([
            "m22334456p678s55",
            "m111888999s111z1",
            "p112233445599z6",
            "s223344667788z7",
        ]);
        let mut replay = replay(&[initial.clone()]);
        let before = format!("{:?}", replay.state);
        for event in [
            draw(0, "unknown"),
            draw(4, "1m"),
            json!({"type": "dora", "dora_marker": "?"}),
            json!({"type": "reach", "actor": 4}),
            json!({"type": "reach_accepted", "actor": 4}),
            json!({"type": "pon", "actor": 0, "target": 1, "pai": "2m", "consumed": ["2m"]}),
            json!({"type": "chi", "actor": 0, "target": 1, "pai": "2m", "consumed": ["1m", "bad"]}),
            json!({"type": "daiminkan", "actor": 0, "target": 4, "pai": "2m", "consumed": ["2m", "2m", "2m"]}),
            json!({"type": "ankan", "actor": 0, "consumed": ["2m", "2m", "2m", "bad"]}),
            json!({"type": "kakan", "actor": 0, "pai": "9z"}),
            json!({"type": "hora", "actor": 0, "target": 4}),
        ] {
            assert!(replay.apply(&event).is_err(), "accepted {event}");
            assert_eq!(format!("{:?}", replay.state), before);
        }
        for (field, value) in [
            ("tehais", json!([hand("m22334456p678s55")])),
            ("scores", json!([25000, 25000, 25000])),
            ("oya", json!(4)),
            ("bakaze", json!("unknown")),
        ] {
            let mut malformed = initial.clone();
            malformed[field] = value;
            assert!(replay.apply(&malformed).is_err(), "accepted {field}");
            assert_eq!(format!("{:?}", replay.state), before);
        }
    }

    #[test]
    fn tile_validation_keeps_native_aliases_but_rejects_unknown_suffixes_and_honors() {
        for (pai, id) in [
            ("0m", 16),
            ("5mr", 16),
            ("5m", 17),
            ("1z", 108),
            ("E", 108),
            ("7z", 132),
        ] {
            assert_eq!(tile(pai), Ok(id));
        }
        for pai in ["8z", "9z", "0z", "5mgarbage", "5mrr", "4mr", "?", ""] {
            assert!(tile(pai).is_err(), "accepted {pai}");
        }
    }
}
