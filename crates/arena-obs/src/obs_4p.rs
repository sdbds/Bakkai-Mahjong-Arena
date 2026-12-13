//! Pure-Rust 4-player `Observation`, builders from `GameState`, and all feature encoders.

use arena_engine::state_4p::GameState;
use arena_engine::state_4p::legal_actions::GameStateLegalActions;
use arena_lut::action::{Action, ActionEncoder, ActionType, Phase};
use arena_lut::errors::{ArenaError, ArenaResult};
use arena_lut::lut::luts;
use arena_lut::rule::GameRule;
use arena_lut::types::{Meld, MeldType};
use arena_lut::yaku_checker;
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::{Deserialize, Serialize};

use crate::helpers::{
    add_val, broadcast_scalar, get_next_tile, is_aka_u32, set_val, shanten_efficiency_4p,
};
use crate::mjai_select::{ParsedMjai, select_action};
use crate::sequence_features::progression_from_engine_events;

const W4: usize = 34;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation {
    pub player_id: u8,
    pub hands: [Vec<u32>; 4],
    pub melds: [Vec<Meld>; 4],
    pub discards: [Vec<u32>; 4],
    pub dora_indicators: Vec<u32>,
    pub scores: [i32; 4],
    pub riichi_declared: [bool; 4],

    pub _legal_actions: Vec<Action>,
    pub events: Vec<String>,

    /// Pre-computed progression tuples (set by `build_observation_4p` from `EngineEvent`s).
    #[serde(default)]
    pub cached_progression: Option<Vec<[u16; 5]>>,

    pub honba: u8,
    pub riichi_sticks: u32,
    pub round_wind: u8,
    pub oya: u8,
    pub kyoku_index: u8,
    pub waits: Vec<u8>,
    pub is_tenpai: bool,
    pub tsumogiri_flags: [Vec<bool>; 4],
    pub riichi_sutehais: [Option<u8>; 4],
    pub last_tedashis: [Option<u8>; 4],
    pub last_discard: Option<u32>,
    #[serde(default)]
    pub last_discard_actor: Option<u8>,
    #[serde(default)]
    pub kyoku_start_info: Option<(u32, u32, [i32; 4])>,
    #[serde(default)]
    pub drawn_tile: Option<u8>,
    #[serde(default)]
    pub forced_tedashi: bool,
    #[serde(default = "GameRule::default_tenhou")]
    pub rule: GameRule,
}

impl Observation {
    #[expect(
        clippy::too_many_arguments,
        reason = "preserve the four-seat observation constructor used by Rust callers"
    )]
    pub fn new(
        player_id: u8,
        hands: [Vec<u8>; 4],
        melds: [Vec<Meld>; 4],
        discards: [Vec<u8>; 4],
        dora_indicators: Vec<u8>,
        scores: [i32; 4],
        riichi_declared: [bool; 4],
        legal_actions: Vec<Action>,
        events: Vec<String>,
        honba: u8,
        riichi_sticks: u32,
        round_wind: u8,
        oya: u8,
        kyoku_index: u8,
        waits: Vec<u8>,
        is_tenpai: bool,
        riichi_sutehais: [Option<u8>; 4],
        last_tedashis: [Option<u8>; 4],
        last_discard: Option<u32>,
        drawn_tile: Option<u8>,
    ) -> Self {
        Self::new_with_rule(
            player_id,
            hands,
            melds,
            discards,
            dora_indicators,
            scores,
            riichi_declared,
            legal_actions,
            events,
            honba,
            riichi_sticks,
            round_wind,
            oya,
            kyoku_index,
            waits,
            is_tenpai,
            riichi_sutehais,
            last_tedashis,
            last_discard,
            drawn_tile,
            GameRule::default_tenhou(),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirror Observation::new with one explicit rule override"
    )]
    pub fn new_with_rule(
        player_id: u8,
        hands: [Vec<u8>; 4],
        melds: [Vec<Meld>; 4],
        discards: [Vec<u8>; 4],
        dora_indicators: Vec<u8>,
        scores: [i32; 4],
        riichi_declared: [bool; 4],
        legal_actions: Vec<Action>,
        events: Vec<String>,
        honba: u8,
        riichi_sticks: u32,
        round_wind: u8,
        oya: u8,
        kyoku_index: u8,
        waits: Vec<u8>,
        is_tenpai: bool,
        riichi_sutehais: [Option<u8>; 4],
        last_tedashis: [Option<u8>; 4],
        last_discard: Option<u32>,
        drawn_tile: Option<u8>,
        rule: GameRule,
    ) -> Self {
        let hands_u32 = hands.map(|h| h.into_iter().map(u32::from).collect());
        let discards_u32 = discards.map(|d| d.into_iter().map(u32::from).collect());
        let dora_u32 = dora_indicators.into_iter().map(u32::from).collect();

        Self {
            player_id,
            hands: hands_u32,
            melds,
            discards: discards_u32,
            dora_indicators: dora_u32,
            scores,
            riichi_declared,
            _legal_actions: legal_actions,
            events,
            cached_progression: None,
            honba,
            riichi_sticks,
            round_wind,
            oya,
            kyoku_index,
            waits,
            is_tenpai,
            tsumogiri_flags: Default::default(),
            riichi_sutehais,
            last_tedashis,
            last_discard,
            last_discard_actor: None,
            kyoku_start_info: None,
            drawn_tile,
            forced_tedashi: false,
            rule,
        }
    }

    #[inline]
    pub fn hand(&self) -> &[u32] {
        &self.hands[self.player_id as usize]
    }

    pub fn legal_actions_method(&self) -> Vec<Action> {
        self._legal_actions.clone()
    }

    pub fn mask(&self) -> Vec<u8> {
        let encoder = ActionEncoder::FourPlayer;
        let mut mask = vec![0u8; encoder.action_space_size()];
        for action in &self._legal_actions {
            if let Ok(idx) = encoder.encode(action)
                && (idx as usize) < mask.len()
            {
                mask[idx as usize] = 1;
            }
        }
        mask
    }

    pub fn action_space_size(&self) -> usize {
        ActionEncoder::FourPlayer.action_space_size()
    }

    pub fn find_action(&self, action_id: usize) -> Option<Action> {
        let encoder = ActionEncoder::FourPlayer;
        let preferred_drawn = self.drawn_tile.filter(|_| !self.forced_tedashi);
        let mut non_red: Option<&Action> = None;
        let mut fallback: Option<&Action> = None;
        for action in &self._legal_actions {
            let Ok(idx) = encoder.encode(action) else {
                continue;
            };
            if (idx as usize) != action_id {
                continue;
            }
            if matches!(action.action_type, ActionType::Discard) {
                let is_red_discard = action.tile.is_some_and(|t| self.rule.is_aka_tile(t));
                let is_drawn = preferred_drawn.is_some() && action.tile == preferred_drawn;
                let slot = if is_red_discard {
                    &mut fallback
                } else {
                    &mut non_red
                };
                if slot.is_none() || is_drawn {
                    *slot = Some(action);
                }
            } else {
                return Some(action.clone());
            }
        }
        non_red.or(fallback).cloned()
    }

    pub fn select_action_from_parsed(&self, parsed: &ParsedMjai) -> Option<Action> {
        let drawn_tile = self.drawn_tile.filter(|_| !self.forced_tedashi);
        select_action(&self._legal_actions, parsed, drawn_tile, false, &self.rule).cloned()
    }

    pub fn select_action_from_mjai_str(&self, json_str: &str) -> Option<Action> {
        let parsed = ParsedMjai::from_json_str(json_str)?;
        self.select_action_from_parsed(&parsed)
    }

    #[inline]
    pub fn rel_order(&self) -> [usize; 4] {
        let pid = self.player_id as usize;
        [pid, (pid + 1) % 4, (pid + 2) % 4, (pid + 3) % 4]
    }

    pub fn new_events(&self) -> Vec<String> {
        self.events.clone()
    }

    pub fn serialize_to_base64(&self) -> ArenaResult<String> {
        let json = serde_json::to_vec(self).map_err(|e| ArenaError::Serialization {
            message: format!("serialization failed: {e}"),
        })?;
        Ok(BASE64.encode(&json))
    }

    pub fn deserialize_from_base64(s: &str) -> ArenaResult<Self> {
        let bytes = BASE64.decode(s).map_err(|e| ArenaError::Serialization {
            message: format!("base64 decode failed: {e}"),
        })?;
        serde_json::from_slice(&bytes).map_err(|e| ArenaError::Serialization {
            message: format!("JSON deserialize failed: {e}"),
        })
    }

    // ── Feature Encoders (Pure Rust, rule-aware red-5, O(1) LUT) ────────────

    /// 74 x 34 base feature plane.
    pub fn encode(&self) -> Vec<f32> {
        let mut buf = vec![0.0f32; 74 * W4];
        self.encode_base_into(&mut buf, 0);
        buf
    }

    /// 215 x 34 extended feature plane.
    pub fn encode_extended(&self) -> Vec<f32> {
        let mut buf = vec![0.0f32; 215 * W4];
        self.encode_base_into(&mut buf, 0);
        self.encode_discard_decay_into(&mut buf, 74);
        self.encode_shanten_into(&mut buf, 78);
        self.encode_ankan_into(&mut buf, 94);
        self.encode_fuuro_into(&mut buf, 98);
        self.encode_action_avail_into(&mut buf, 178);
        self.encode_discard_cand_into(&mut buf, 189);
        self.encode_pass_ctx_into(&mut buf, 194);
        self.encode_last_ted_into(&mut buf, 197);
        self.encode_riichi_sute_into(&mut buf, 206);
        buf
    }

    /// 4 x 34 discard history decay with configurable `decay_rate` (default 0.2).
    pub fn encode_discard_history_decay(&self, decay_rate: f32) -> Vec<f32> {
        let mut buf = vec![0.0f32; 4 * W4];
        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            let discs = &self.discards[abs_idx];
            let max_len = discs.len();
            if max_len == 0 {
                continue;
            }
            for (turn, &tile) in discs.iter().enumerate() {
                let tile_idx = (tile as usize) / 4;
                if tile_idx < 34 {
                    let age = (max_len - 1 - turn) as f32;
                    let weight = (-decay_rate * age).exp();
                    add_val(&mut buf, W4, 0, ch_idx, tile_idx, weight);
                }
            }
        }
        buf
    }

    /// 4 x 21 furiten-aware ron possibility.
    pub fn encode_furiten_ron_possibility(&self) -> Vec<f32> {
        const NUM_YAKU: usize = 21;
        let mut out = vec![1.0f32; 4 * NUM_YAKU];
        for (rel_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            let flags = &self.tsumogiri_flags[abs_idx];
            let mut consecutive = 0usize;
            for &flag in flags.iter().rev() {
                if flag {
                    consecutive += 1;
                } else {
                    break;
                }
            }
            if consecutive >= 3 {
                let start = rel_idx * NUM_YAKU;
                out[start..start + NUM_YAKU].fill(0.0);
            }
        }
        out
    }

    /// 4 x 21 x 2 yaku possibility.
    pub fn encode_yaku_possibility(&self) -> Vec<f32> {
        const NUM_YAKU: usize = 21;
        let mut out = vec![1.0f32; 4 * NUM_YAKU * 2];
        let set_pair = |buf: &mut [f32], p: usize, y: usize, val: f32| {
            let idx = (p * NUM_YAKU + y) * 2;
            buf[idx] = val;
            buf[idx + 1] = val;
        };

        for (rel_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            let melds = &self.melds[abs_idx];
            let discards = &self.discards[abs_idx];

            set_pair(
                &mut out,
                rel_idx,
                0,
                yaku_checker::check_tanyao(melds).to_f32(),
            );
            for (yi, &tt) in [31, 32, 33].iter().enumerate() {
                set_pair(
                    &mut out,
                    rel_idx,
                    1 + yi,
                    yaku_checker::check_yakuhai(tt, melds, discards, &self.dora_indicators)
                        .to_f32(),
                );
            }
            let rw = 27 + self.round_wind as usize;
            set_pair(
                &mut out,
                rel_idx,
                4,
                yaku_checker::check_yakuhai(rw, melds, discards, &self.dora_indicators).to_f32(),
            );
            let seat = (abs_idx as u8 + 4 - self.oya) % 4;
            let sw = 27 + seat as usize;
            set_pair(
                &mut out,
                rel_idx,
                5,
                yaku_checker::check_yakuhai(sw, melds, discards, &self.dora_indicators).to_f32(),
            );
            let (honitsu, chinitsu) = yaku_checker::check_flush(melds);
            set_pair(&mut out, rel_idx, 6, honitsu.to_f32());
            set_pair(&mut out, rel_idx, 7, chinitsu.to_f32());
            set_pair(
                &mut out,
                rel_idx,
                8,
                yaku_checker::check_toitoi(melds).to_f32(),
            );
            set_pair(
                &mut out,
                rel_idx,
                9,
                yaku_checker::check_chiitoitsu(melds).to_f32(),
            );
            set_pair(
                &mut out,
                rel_idx,
                10,
                yaku_checker::check_shousangen(melds, discards, &self.dora_indicators).to_f32(),
            );
            set_pair(
                &mut out,
                rel_idx,
                11,
                yaku_checker::check_daisangen(melds, discards, &self.dora_indicators).to_f32(),
            );
            set_pair(
                &mut out,
                rel_idx,
                12,
                yaku_checker::check_tsuuiisou(melds).to_f32(),
            );
            set_pair(
                &mut out,
                rel_idx,
                13,
                yaku_checker::check_chinroutou(melds).to_f32(),
            );
            set_pair(
                &mut out,
                rel_idx,
                14,
                yaku_checker::check_honroutou(melds).to_f32(),
            );
            set_pair(
                &mut out,
                rel_idx,
                15,
                yaku_checker::check_kokushi(melds, discards, &self.dora_indicators).to_f32(),
            );
            set_pair(
                &mut out,
                rel_idx,
                16,
                yaku_checker::check_chanta(melds).to_f32(),
            );
            set_pair(
                &mut out,
                rel_idx,
                17,
                yaku_checker::check_junchan(melds).to_f32(),
            );
            set_pair(
                &mut out,
                rel_idx,
                18,
                yaku_checker::check_sanshoku_doujun(melds).to_f32(),
            );
            set_pair(
                &mut out,
                rel_idx,
                19,
                yaku_checker::check_iipeikou(melds).to_f32(),
            );
            set_pair(
                &mut out,
                rel_idx,
                20,
                yaku_checker::check_ittsu(melds).to_f32(),
            );
        }
        out
    }

    /// 4 x 4 shanten efficiency features (relative order).
    pub fn encode_shanten_efficiency(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; 4 * 4];
        let mut all_visible: Vec<u32> = Vec::with_capacity(96);
        for discs in &self.discards {
            all_visible.extend(discs.iter().copied());
        }
        for mlist in &self.melds {
            for m in mlist {
                let mut skipped_called = false;
                for &x in &m.tiles {
                    if !skipped_called && m.called_tile == Some(x) {
                        skipped_called = true;
                        continue;
                    }
                    all_visible.push(u32::from(x));
                }
            }
        }
        all_visible.extend(self.dora_indicators.iter().copied());

        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            let base = ch_idx * 4;
            if abs_idx == self.player_id as usize {
                let (sh, eff, best_uk) = shanten_efficiency_4p(&self.hands[abs_idx], &all_visible);
                out[base] = (f32::from(sh)).max(0.0) / 8.0;
                out[base + 1] = (eff as f32) / 34.0;
                out[base + 2] = (best_uk as f32) / 80.0;
            } else {
                out[base] = 0.5;
                out[base + 1] = 0.5;
                out[base + 2] = 0.5;
            }
            out[base + 3] = (self.discards[abs_idx].len() as f32 / 18.0).min(1.0);
        }
        out
    }

    /// 4 x 7 x 34 kawa overview: [count1..4, aka5m, aka5p, aka5s].
    /// Fixed bug: uses `rule.is_aka_tile` (NOT 20|24|28) and indices `4, 13, 22` (NOT `5, 14, 23`).
    pub fn encode_kawa_overview(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; 4 * 7 * W4];
        for (rel_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            let discards = &self.discards[abs_idx];
            let mut tile_counts = [0u8; 34];
            let mut aka_flags = [false; 3];
            for &tile in discards {
                let tile_type = (tile / 4) as usize;
                if tile_type < 34 {
                    let count_idx = tile_counts[tile_type].min(3) as usize;
                    out[(rel_idx * 7 + count_idx) * W4 + tile_type] = 1.0;
                    tile_counts[tile_type] = tile_counts[tile_type].saturating_add(1);
                }
                if is_aka_u32(tile, &self.rule) {
                    match tile_type {
                        4 => aka_flags[0] = true,
                        13 => aka_flags[1] = true,
                        22 => aka_flags[2] = true,
                        _ => {}
                    }
                }
            }
            for (i, &has_aka) in aka_flags.iter().enumerate() {
                if has_aka {
                    out[(rel_idx * 7 + 4 + i) * W4 + (4 + i * 9)] = 1.0;
                }
            }
        }
        out
    }

    /// 4 x 4 x 5 x 34 fuuro overview (relative order).
    pub fn encode_fuuro_overview(&self) -> Vec<f32> {
        let mut buf = vec![0.0f32; 80 * W4];
        self.encode_fuuro_into(&mut buf, 0);
        buf
    }

    /// 4 x 34 ankan overview (relative order).
    pub fn encode_ankan_overview(&self) -> Vec<f32> {
        let mut buf = vec![0.0f32; 4 * W4];
        self.encode_ankan_into(&mut buf, 0);
        buf
    }

    /// 11 action availability flags.
    pub fn encode_action_availability(&self) -> [f32; 11] {
        let mut arr = [0.0f32; 11];
        for action in &self._legal_actions {
            match action.action_type {
                ActionType::Riichi => arr[0] = 1.0,
                ActionType::Chi => {
                    let tiles = &action.consume_tiles;
                    if let Some(called) = action.tile
                        && tiles.len() == 2
                    {
                        let c = called / 4;
                        let t0 = tiles[0] / 4;
                        let t1 = tiles[1] / 4;
                        let lo = t0.min(t1);
                        let hi = t0.max(t1);
                        if c < lo {
                            arr[1] = 1.0;
                        } else if c > hi {
                            arr[3] = 1.0;
                        } else {
                            arr[2] = 1.0;
                        }
                    }
                }
                ActionType::Pon => arr[4] = 1.0,
                ActionType::Daiminkan => arr[5] = 1.0,
                ActionType::Ankan => arr[6] = 1.0,
                ActionType::Kakan => arr[7] = 1.0,
                ActionType::Tsumo | ActionType::Ron => arr[8] = 1.0,
                ActionType::KyushuKyuhai => arr[9] = 1.0,
                ActionType::Pass => arr[10] = 1.0,
                _ => {}
            }
        }
        arr
    }

    /// 3 x 3 riichi sutehais for 3 opponents.
    pub fn encode_riichi_sutehais(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; 9];
        let dora_types: Vec<u8> = self
            .dora_indicators
            .iter()
            .map(|&ind| get_next_tile(ind) / 4)
            .collect();
        for (opp_idx, offset) in (1..4usize).enumerate() {
            let pid = (self.player_id as usize + offset) % 4;
            if let Some(tile) = self.riichi_sutehais[pid] {
                let tt = (tile / 4) as usize;
                out[opp_idx * 3] = tt as f32 / 33.0;
                out[opp_idx * 3 + 1] = if self.rule.is_aka_tile(tile) {
                    1.0
                } else {
                    0.0
                };
                out[opp_idx * 3 + 2] = if dora_types.contains(&(tile / 4)) {
                    1.0
                } else {
                    0.0
                };
            }
        }
        out
    }

    /// 3 x 3 last tedashis for 3 opponents.
    pub fn encode_last_tedashis(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; 9];
        let dora_types: Vec<u8> = self
            .dora_indicators
            .iter()
            .map(|&ind| get_next_tile(ind) / 4)
            .collect();
        for (opp_idx, offset) in (1..4usize).enumerate() {
            let pid = (self.player_id as usize + offset) % 4;
            if let Some(tile) = self.last_tedashis[pid] {
                let tt = (tile / 4) as usize;
                out[opp_idx * 3] = tt as f32 / 33.0;
                out[opp_idx * 3 + 1] = if self.rule.is_aka_tile(tile) {
                    1.0
                } else {
                    0.0
                };
                out[opp_idx * 3 + 2] = if dora_types.contains(&(tile / 4)) {
                    1.0
                } else {
                    0.0
                };
            }
        }
        out
    }

    /// 3-element pass context: [tile_type/33, is_aka, is_dora].
    pub fn encode_pass_context(&self) -> [f32; 3] {
        let mut arr = [0.0f32; 3];
        if let Some(tile) = self.last_discard {
            arr[0] = ((tile / 4) as f32) / 33.0;
            arr[1] = if is_aka_u32(tile, &self.rule) {
                1.0
            } else {
                0.0
            };
            let is_dora = self
                .dora_indicators
                .iter()
                .any(|&ind| get_next_tile(ind) / 4 == (tile / 4) as u8);
            arr[2] = if is_dora { 1.0 } else { 0.0 };
        }
        arr
    }

    /// 5-element discard candidates detail using O(1) LUT.
    pub fn encode_discard_candidates(&self) -> [f32; 5] {
        use arena_lut::lut::{POW34, encode34};
        let mut arr = [0.0f32; 5];
        let pid = self.player_id as usize;
        let hand = &self.hands[pid];
        let lut = luts();
        let mut counts = [0u8; 34];
        for &t in hand {
            let k = (t / 4) as usize;
            if k < 34 {
                counts[k] += 1;
            }
        }
        let n_meld = 4usize.saturating_sub(hand.len() / 3);
        let codes = encode34(&counts);
        let current_shanten = lut.shanten(&counts, &codes, n_meld);

        arr[0] = hand.len() as f32 / 34.0;
        let mut keep_count = 0usize;
        let mut increase_count = 0usize;
        for &t in hand {
            let k = (t / 4) as usize;
            if k < 34 && counts[k] > 0 {
                let mut c = counts;
                let mut cd = codes;
                c[k] -= 1;
                cd[(k / 9).min(3)] -= POW34[k];
                let new_sh = lut.shanten(&c, &cd, n_meld);
                if new_sh == current_shanten {
                    keep_count += 1;
                } else if new_sh > current_shanten {
                    increase_count += 1;
                }
            }
        }
        if !hand.is_empty() {
            arr[1] = keep_count as f32 / hand.len() as f32;
            arr[2] = increase_count as f32 / hand.len() as f32;
        }
        arr[3] = if current_shanten == -1 { 1.0 } else { 0.0 };
        arr[4] = if self.riichi_declared[pid] { 1.0 } else { 0.0 };
        arr
    }

    pub fn encode_base_into(&self, buf: &mut [f32], ch_offset: usize) {
        // Hand (ch 0-3) + Red (ch 4)
        let mut counts = [0u8; 34];
        for &t in &self.hands[self.player_id as usize] {
            let idx = (t as usize) / 4;
            if idx < 34 {
                counts[idx] += 1;
                if is_aka_u32(t, &self.rule) {
                    set_val(buf, W4, ch_offset, 4, idx, 1.0);
                }
            }
        }
        for (i, &c) in counts.iter().enumerate() {
            if c >= 1 {
                set_val(buf, W4, ch_offset, 0, i, 1.0);
            }
            if c >= 2 {
                set_val(buf, W4, ch_offset, 1, i, 1.0);
            }
            if c >= 3 {
                set_val(buf, W4, ch_offset, 2, i, 1.0);
            }
            if c >= 4 {
                set_val(buf, W4, ch_offset, 3, i, 1.0);
            }
        }

        // Melds (Self) (ch 5-8)
        for (m_idx, meld) in self.melds[self.player_id as usize]
            .iter()
            .take(4)
            .enumerate()
        {
            for &t in &meld.tiles {
                let idx = (t as usize) / 4;
                if idx < 34 {
                    set_val(buf, W4, ch_offset, 5 + m_idx, idx, 1.0);
                }
            }
        }

        // Dora Indicators (ch 9)
        for &t in &self.dora_indicators {
            let idx = (t as usize) / 4;
            if idx < 34 {
                set_val(buf, W4, ch_offset, 9, idx, 1.0);
            }
        }

        // Self discards last 4 (ch 10-13)
        for (i, &t) in self.discards[self.player_id as usize]
            .iter()
            .rev()
            .take(4)
            .enumerate()
        {
            let idx = (t as usize) / 4;
            if idx < 34 {
                set_val(buf, W4, ch_offset, 10 + i, idx, 1.0);
            }
        }

        // Opponents discards last 4 (ch 14-25)
        for i in 1..4u8 {
            let opp_id = ((self.player_id + i) % 4) as usize;
            for (j, &t) in self.discards[opp_id].iter().rev().take(4).enumerate() {
                let idx = (t as usize) / 4;
                if idx < 34 {
                    set_val(buf, W4, ch_offset, 14 + (i as usize - 1) * 4 + j, idx, 1.0);
                }
            }
        }

        // Discard counts (ch 26-29, relative order)
        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            broadcast_scalar(
                buf,
                W4,
                ch_offset,
                26 + ch_idx,
                self.discards[abs_idx].len() as f32 / 24.0,
            );
        }

        // Tiles left in wall (ch 30): exclude 14-tile dead wall (which already holds dora indicators)
        // and count all 4 concealed hands (inferring masked opponent hands as 13 - 3 * melds).
        let self_pid = self.player_id as usize;
        let mut tiles_used = 14usize;
        for seat in 0..4 {
            let hand_len = if seat == self_pid || !self.hands[seat].is_empty() {
                self.hands[seat].len()
            } else {
                13usize.saturating_sub(3 * self.melds[seat].len())
            };
            tiles_used += hand_len;
            tiles_used += self.discards[seat].len();
            for meld in &self.melds[seat] {
                tiles_used += meld.tiles.len();
                if meld.called_tile.is_some() {
                    tiles_used = tiles_used.saturating_sub(1);
                }
            }
        }
        let tiles_left = 136usize.saturating_sub(tiles_used) as f32;
        broadcast_scalar(buf, W4, ch_offset, 30, tiles_left / 70.0);

        // Riichi (ch 31-34)
        if self.riichi_declared[self.player_id as usize] {
            broadcast_scalar(buf, W4, ch_offset, 31, 1.0);
        }
        for i in 1..4u8 {
            let opp_id = ((self.player_id + i) % 4) as usize;
            if self.riichi_declared[opp_id] {
                broadcast_scalar(buf, W4, ch_offset, 32 + (i as usize - 1), 1.0);
            }
        }

        // Winds (ch 35-36)
        let rw = self.round_wind as usize;
        if 27 + rw < 34 {
            set_val(buf, W4, ch_offset, 35, 27 + rw, 1.0);
        }
        let seat = (self.player_id + 4 - self.oya) % 4;
        if 27 + (seat as usize) < 34 {
            set_val(buf, W4, ch_offset, 36, 27 + (seat as usize), 1.0);
        }

        // Honba/Sticks (ch 37-38)
        broadcast_scalar(buf, W4, ch_offset, 37, f32::from(self.honba) / 10.0);
        broadcast_scalar(buf, W4, ch_offset, 38, self.riichi_sticks as f32 / 5.0);

        // Scores (ch 39-46, relative order)
        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            broadcast_scalar(
                buf,
                W4,
                ch_offset,
                39 + ch_idx,
                self.scores[abs_idx].clamp(0, 100000) as f32 / 100000.0,
            );
            broadcast_scalar(
                buf,
                W4,
                ch_offset,
                43 + ch_idx,
                self.scores[abs_idx].clamp(0, 30000) as f32 / 30000.0,
            );
        }

        // Waits (ch 47) & Is Tenpai (ch 48)
        for &t in &self.waits {
            if (t as usize) < 34 {
                set_val(buf, W4, ch_offset, 47, t as usize, 1.0);
            }
        }
        broadcast_scalar(
            buf,
            W4,
            ch_offset,
            48,
            if self.is_tenpai { 1.0 } else { 0.0 },
        );

        // Rank (ch 49-52)
        let my_score = self.scores[self.player_id as usize];
        let rank = self.scores.iter().filter(|&&s| s > my_score).count();
        if rank < 4 {
            broadcast_scalar(buf, W4, ch_offset, 49 + rank, 1.0);
        }

        // Kyoku (ch 53) & Round Progress (ch 54)
        broadcast_scalar(buf, W4, ch_offset, 53, f32::from(self.kyoku_index) / 8.0);
        let round_progress = f32::from(self.round_wind) * 4.0 + f32::from(self.kyoku_index);
        broadcast_scalar(buf, W4, ch_offset, 54, round_progress / 7.0);

        // Dora Count (ch 55-58): melds + viewer's concealed hand, including rule-aware red fives.
        let mut dora_counts = [0u8; 4];
        for (player_idx, dora_count) in dora_counts.iter_mut().enumerate() {
            for meld in &self.melds[player_idx] {
                for &tile in &meld.tiles {
                    if self.rule.is_aka_tile(tile) {
                        *dora_count = dora_count.saturating_add(1);
                    }
                    for &dora_ind in &self.dora_indicators {
                        if (tile / 4) == (get_next_tile(dora_ind) / 4) {
                            *dora_count = dora_count.saturating_add(1);
                        }
                    }
                }
            }
        }
        for &tile in &self.hands[self_pid] {
            if is_aka_u32(tile, &self.rule) {
                dora_counts[self_pid] = dora_counts[self_pid].saturating_add(1);
            }
            for &dora_ind in &self.dora_indicators {
                if ((tile / 4) as u8) == (get_next_tile(dora_ind) / 4) {
                    dora_counts[self_pid] = dora_counts[self_pid].saturating_add(1);
                }
            }
        }
        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            broadcast_scalar(
                buf,
                W4,
                ch_offset,
                55 + ch_idx,
                f32::from(dora_counts[abs_idx]) / 12.0,
            );
        }

        // Melds Count (ch 59-62, relative order)
        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            broadcast_scalar(
                buf,
                W4,
                ch_offset,
                59 + ch_idx,
                self.melds[abs_idx].len() as f32 / 4.0,
            );
        }

        // Tiles Seen (ch 63): skip `called_tile` in melds because discards retain claimed tiles.
        let mut seen = [0u8; 34];
        for &t in &self.hands[self_pid] {
            let idx = (t as usize) / 4;
            if idx < 34 {
                seen[idx] = seen[idx].saturating_add(1);
            }
        }
        for mlist in &self.melds {
            for m in mlist {
                let mut skipped_called = false;
                for &t in &m.tiles {
                    if !skipped_called && m.called_tile == Some(t) {
                        skipped_called = true;
                        continue;
                    }
                    let idx = (t as usize) / 4;
                    if idx < 34 {
                        seen[idx] = seen[idx].saturating_add(1);
                    }
                }
            }
        }
        for dlist in &self.discards {
            for &t in dlist {
                let idx = (t as usize) / 4;
                if idx < 34 {
                    seen[idx] = seen[idx].saturating_add(1);
                }
            }
        }
        for &t in &self.dora_indicators {
            let idx = (t as usize) / 4;
            if idx < 34 {
                seen[idx] = seen[idx].saturating_add(1);
            }
        }
        for (i, &s) in seen.iter().enumerate() {
            set_val(buf, W4, ch_offset, 63, i, f32::from(s) / 4.0);
        }

        // Extended discards self (ch 64-67)
        for (i, &t) in self.discards[self.player_id as usize]
            .iter()
            .rev()
            .skip(4)
            .take(4)
            .enumerate()
        {
            let idx = (t as usize) / 4;
            if idx < 34 {
                set_val(buf, W4, ch_offset, 64 + i, idx, 1.0);
            }
        }

        // Extended discards opponent 1 (ch 68-69)
        let opp1_id = ((self.player_id + 1) % 4) as usize;
        for (i, &t) in self.discards[opp1_id]
            .iter()
            .rev()
            .skip(4)
            .take(2)
            .enumerate()
        {
            let idx = (t as usize) / 4;
            if idx < 34 {
                set_val(buf, W4, ch_offset, 68 + i, idx, 1.0);
            }
        }

        // Tsumogiri flags (ch 70-73, relative order)
        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            if let Some(&last_tsumogiri) = self.tsumogiri_flags[abs_idx].last() {
                broadcast_scalar(
                    buf,
                    W4,
                    ch_offset,
                    70 + ch_idx,
                    if last_tsumogiri { 1.0 } else { 0.0 },
                );
            }
        }
    }

    pub fn encode_discard_decay_into(&self, buf: &mut [f32], ch_offset: usize) {
        let decay = self.encode_discard_history_decay(0.2);
        let start = ch_offset * W4;
        buf[start..start + 4 * W4].copy_from_slice(&decay);
    }

    pub fn encode_shanten_into(&self, buf: &mut [f32], ch_offset: usize) {
        let eff = self.encode_shanten_efficiency();
        for ch_idx in 0..4 {
            let base_ch = ch_idx * 4;
            for f in 0..4 {
                broadcast_scalar(buf, W4, ch_offset, base_ch + f, eff[ch_idx * 4 + f]);
            }
        }
    }

    pub fn encode_ankan_into(&self, buf: &mut [f32], ch_offset: usize) {
        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            for meld in &self.melds[abs_idx] {
                if matches!(meld.meld_type, MeldType::Ankan)
                    && let Some(&tile) = meld.tiles.first()
                {
                    let tile_type = (tile / 4) as usize;
                    if tile_type < 34 {
                        set_val(buf, W4, ch_offset, ch_idx, tile_type, 1.0);
                    }
                }
            }
        }
    }

    pub fn encode_fuuro_into(&self, buf: &mut [f32], ch_offset: usize) {
        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            for (meld_idx, meld) in self.melds[abs_idx].iter().take(4).enumerate() {
                for (tile_slot_idx, &tile) in meld.tiles.iter().take(4).enumerate() {
                    let tile_type = (tile / 4) as usize;
                    if tile_type < 34 {
                        let ch = ch_idx * 20 + meld_idx * 5 + tile_slot_idx;
                        set_val(buf, W4, ch_offset, ch, tile_type, 1.0);
                    }
                    if self.rule.is_aka_tile(tile) && tile_type < 34 {
                        let ch = ch_idx * 20 + meld_idx * 5 + 4;
                        set_val(buf, W4, ch_offset, ch, tile_type, 1.0);
                    }
                }
            }
        }
    }

    pub fn encode_action_avail_into(&self, buf: &mut [f32], ch_offset: usize) {
        let arr = self.encode_action_availability();
        for (i, &v) in arr.iter().enumerate() {
            if v != 0.0 {
                broadcast_scalar(buf, W4, ch_offset, i, v);
            }
        }
    }

    pub fn encode_discard_cand_into(&self, buf: &mut [f32], ch_offset: usize) {
        let arr = self.encode_discard_candidates();
        for (i, &v) in arr.iter().enumerate() {
            broadcast_scalar(buf, W4, ch_offset, i, v);
        }
    }

    pub fn encode_pass_ctx_into(&self, buf: &mut [f32], ch_offset: usize) {
        let arr = self.encode_pass_context();
        for (i, &v) in arr.iter().enumerate() {
            if v != 0.0 {
                broadcast_scalar(buf, W4, ch_offset, i, v);
            }
        }
    }

    pub fn encode_last_ted_into(&self, buf: &mut [f32], ch_offset: usize) {
        let arr = self.encode_last_tedashis();
        for (i, &v) in arr.iter().enumerate() {
            if v != 0.0 {
                broadcast_scalar(buf, W4, ch_offset, i, v);
            }
        }
    }

    pub fn encode_riichi_sute_into(&self, buf: &mut [f32], ch_offset: usize) {
        let arr = self.encode_riichi_sutehais();
        for (i, &v) in arr.iter().enumerate() {
            if v != 0.0 {
                broadcast_scalar(buf, W4, ch_offset, i, v);
            }
        }
    }
}

/// Construct a 4P `Observation` from `GameState`, advancing `player_id`'s incremental event cursor.
pub fn build_observation_4p(state: &mut GameState, player_id: u8) -> Observation {
    let pid = player_id as usize;
    let masked_hands: [Vec<u8>; 4] = std::array::from_fn(|i| {
        if i == pid {
            state.players[i].hand.clone()
        } else {
            Vec::new()
        }
    });

    let legal_actions = if state.is_done {
        Vec::new()
    } else if (state.phase == Phase::WaitAct && state.current_player == player_id)
        || (state.phase == Phase::WaitResponse && state.active_players.contains(&player_id))
    {
        state._get_legal_actions_internal(player_id)
    } else {
        Vec::new()
    };

    let new_events = state.take_new_mjai_events(player_id);

    let p = &state.players[pid];
    let wmask = if p.hand.len() + p.melds.len() * 3 == 13 {
        p.wait_mask(arena_engine::TileSet::Yonma)
    } else {
        0
    };
    let mut waits = Vec::with_capacity(wmask.count_ones() as usize);
    let mut rem = wmask;
    while rem != 0 {
        let t = rem.trailing_zeros() as u8;
        rem &= rem - 1;
        waits.push(t);
    }
    let is_tenpai = !waits.is_empty();

    let melds: [Vec<Meld>; 4] = std::array::from_fn(|i| state.players[i].melds.clone());
    let discards: [Vec<u8>; 4] = std::array::from_fn(|i| state.players[i].discards.clone());
    let scores: [i32; 4] = std::array::from_fn(|i| state.players[i].score);
    let riichi_declared: [bool; 4] = std::array::from_fn(|i| state.players[i].riichi_declared);
    let tsumogiri_flags: [Vec<bool>; 4] = std::array::from_fn(|i| {
        state.players[i]
            .discard_from_hand
            .iter()
            .map(|&from_hand| !from_hand)
            .collect()
    });

    let kyoku_start = state.kyoku_start_event_counts[pid].min(state.events.len());
    let prog = progression_from_engine_events(&state.events[kyoku_start..], &state.rule);

    let visible_drawn = if player_id == state.current_player && state.phase == Phase::WaitAct {
        state.drawn_tile
    } else {
        None
    };

    let mut obs = Observation::new_with_rule(
        player_id,
        masked_hands,
        melds,
        discards,
        state.wall.dora_indicators.clone(),
        scores,
        riichi_declared,
        legal_actions,
        new_events,
        state.honba,
        state.riichi_sticks,
        state.round_wind,
        state.oya,
        state.kyoku_idx,
        waits,
        is_tenpai,
        state.riichi_sutehais,
        state.last_tedashis,
        state.last_discard.map(|(_, tile)| u32::from(tile)),
        visible_drawn,
        state.rule,
    );
    obs.tsumogiri_flags = tsumogiri_flags;
    obs.cached_progression = (!prog.is_empty()).then_some(prog);
    obs.last_discard_actor = state.last_discard.map(|(actor, _)| actor);
    obs.kyoku_start_info = state.events[kyoku_start..].iter().find_map(|ev| match ev {
        arena_engine::event::EngineEvent::StartKyoku {
            honba,
            kyotaku,
            scores,
            ..
        } => Some((u32::from(*honba), *kyotaku, *scores)),
        _ => None,
    });
    obs.forced_tedashi = state.rule.dealer_first_discard_is_tedashi
        && player_id == state.oya
        && state.is_first_turn
        && state.players[pid].discards.is_empty();
    obs
}

/// Build an `Observation` during replay stepping, injecting a reaction claim if needed.
pub fn get_observation_for_replay_4p(
    state: &mut GameState,
    pid: u8,
    env_action: &Action,
    log_action_str: &str,
) -> ArenaResult<Observation> {
    let original_phase = state.phase;
    let original_active = state.active_players.clone();
    let original_claims = state.current_claims.clone();
    let original_riichi = state.players[pid as usize].riichi_declared;

    match env_action.action_type {
        ActionType::Ron | ActionType::Chi | ActionType::Pon | ActionType::Daiminkan => {
            state.phase = Phase::WaitResponse;
            state.active_players = vec![pid];
            state
                .current_claims
                .entry(pid)
                .or_default()
                .push(env_action.clone());
        }
        _ => {}
    }

    let mut obs = build_observation_4p(state, pid);
    let mut exists = obs
        ._legal_actions
        .iter()
        .any(|a| a.action_type == env_action.action_type && a.tile == env_action.tile);

    if !exists
        && env_action.action_type == ActionType::Discard
        && state.players[pid as usize].riichi_declared
    {
        let mut saved_events = std::mem::take(&mut obs.events);
        state.players[pid as usize].riichi_declared = false;
        let mut new_obs = build_observation_4p(state, pid);
        let is_legal_retry = new_obs
            ._legal_actions
            .iter()
            .any(|a| a.action_type == ActionType::Discard && a.tile == env_action.tile);
        if is_legal_retry {
            saved_events.extend(new_obs.events);
            new_obs.events = saved_events;
            obs = new_obs;
            exists = true;
        } else {
            obs.events = saved_events;
        }
    }

    state.players[pid as usize].riichi_declared = original_riichi;
    state.phase = original_phase;
    state.active_players = original_active;
    state.current_claims = original_claims;

    if !exists {
        return Err(ArenaError::InvalidState {
            message: format!(
                "Replay desync:\n  Env action: {:?}\n  Log action: {}\n  phase: {:?}, drawn: {:?}",
                env_action, log_action_str, state.phase, state.drawn_tile
            ),
        });
    }
    Ok(obs)
}
