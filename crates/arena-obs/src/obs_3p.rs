//! Pure-Rust 3-player Sanma `Observation3P`, builders from `GameState3P`, and all feature encoders.

use arena_engine::state_3p::GameState3P;
use arena_engine::state_3p::legal_actions::GameState3PLegalActions;
use arena_lut::action::{Action, Action3P, ActionType, Phase};
use arena_lut::errors::{ArenaError, ArenaResult};
use arena_lut::lut::luts;
use arena_lut::rule::GameRule;
use arena_lut::types::{Meld, MeldType};
use arena_lut::yaku_checker;
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::{Deserialize, Serialize};

use crate::helpers::{
    TILE_DIM_3P, add_val, broadcast_scalar, get_next_tile_sanma, is_aka_u32, set_val,
    shanten_efficiency_3p, tile34_to_compact,
};
use crate::mjai_select::{ParsedMjai, select_action};

const NP: usize = 3;
const TOTAL_TILES: u32 = 108;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation3P {
    pub player_id: u8,
    pub hands: [Vec<u32>; 3],
    pub melds: [Vec<Meld>; 3],
    pub discards: [Vec<u32>; 3],
    pub dora_indicators: Vec<u32>,
    pub scores: [i32; 3],
    pub riichi_declared: [bool; 3],

    pub _legal_actions: Vec<Action3P>,
    pub events: Vec<String>,

    pub honba: u8,
    pub riichi_sticks: u32,
    pub round_wind: u8,
    pub oya: u8,
    pub kyoku_index: u8,
    pub waits: Vec<u8>,
    pub is_tenpai: bool,
    pub tsumogiri_flags: [Vec<bool>; 3],
    pub riichi_sutehais: [Option<u8>; 3],
    pub last_tedashis: [Option<u8>; 3],
    pub last_discard: Option<u32>,
    #[serde(default)]
    pub kita_tiles: [Vec<u32>; 3],
    #[serde(default)]
    pub drawn_tile: Option<u8>,
    #[serde(default)]
    pub forced_tedashi: bool,
    #[serde(default = "GameRule::default_sanma_tenhou")]
    pub rule: GameRule,
}

impl Observation3P {
    #[expect(
        clippy::too_many_arguments,
        reason = "preserve the three-seat observation constructor used by Rust callers"
    )]
    pub fn new(
        player_id: u8,
        hands: [Vec<u8>; 3],
        melds: [Vec<Meld>; 3],
        discards: [Vec<u8>; 3],
        dora_indicators: Vec<u8>,
        scores: [i32; 3],
        riichi_declared: [bool; 3],
        legal_actions: Vec<Action>,
        events: Vec<String>,
        honba: u8,
        riichi_sticks: u32,
        round_wind: u8,
        oya: u8,
        kyoku_index: u8,
        waits: Vec<u8>,
        is_tenpai: bool,
        riichi_sutehais: [Option<u8>; 3],
        last_tedashis: [Option<u8>; 3],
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
            GameRule::default_sanma_tenhou(),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirror Observation3P::new with one explicit rule override"
    )]
    pub fn new_with_rule(
        player_id: u8,
        hands: [Vec<u8>; 3],
        melds: [Vec<Meld>; 3],
        discards: [Vec<u8>; 3],
        dora_indicators: Vec<u8>,
        scores: [i32; 3],
        riichi_declared: [bool; 3],
        legal_actions: Vec<Action>,
        events: Vec<String>,
        honba: u8,
        riichi_sticks: u32,
        round_wind: u8,
        oya: u8,
        kyoku_index: u8,
        waits: Vec<u8>,
        is_tenpai: bool,
        riichi_sutehais: [Option<u8>; 3],
        last_tedashis: [Option<u8>; 3],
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
            _legal_actions: legal_actions
                .into_iter()
                .map(Action3P::from_action)
                .collect(),
            events,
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
            kita_tiles: Default::default(),
            drawn_tile,
            forced_tedashi: false,
            rule,
        }
    }

    #[inline]
    pub fn hand(&self) -> &[u32] {
        &self.hands[self.player_id as usize]
    }

    pub fn legal_actions_method(&self) -> Vec<Action3P> {
        self._legal_actions.clone()
    }

    pub fn mask(&self) -> Vec<u8> {
        let size = arena_lut::action::ActionEncoder::ThreePlayer.action_space_size();
        let mut mask = vec![0u8; size];
        for action in &self._legal_actions {
            if let Ok(idx) = action.encode()
                && (idx as usize) < mask.len()
            {
                mask[idx as usize] = 1;
            }
        }
        mask
    }

    pub fn action_space_size(&self) -> usize {
        arena_lut::action::ActionEncoder::ThreePlayer.action_space_size()
    }

    pub fn find_action(&self, action_id: usize) -> Option<Action3P> {
        let preferred_drawn = self.drawn_tile.filter(|_| !self.forced_tedashi);
        let mut non_red: Option<&Action3P> = None;
        let mut fallback: Option<&Action3P> = None;
        for action in &self._legal_actions {
            let Ok(idx) = action.encode() else {
                continue;
            };
            if (idx as usize) != action_id {
                continue;
            }
            if matches!(action.0.action_type, ActionType::Discard) {
                let is_red_discard = action.0.tile.is_some_and(|t| self.rule.is_aka_tile(t));
                let is_drawn = preferred_drawn.is_some() && action.0.tile == preferred_drawn;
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

    pub fn select_action_from_parsed(&self, parsed: &ParsedMjai) -> Option<Action3P> {
        let raw: Vec<Action> = self._legal_actions.iter().map(|a| a.0.clone()).collect();
        let drawn_tile = self.drawn_tile.filter(|_| !self.forced_tedashi);
        select_action(&raw, parsed, drawn_tile, true, &self.rule)
            .cloned()
            .map(Action3P::from_action)
    }

    pub fn select_action_from_mjai_str(&self, json_str: &str) -> Option<Action3P> {
        let parsed = ParsedMjai::from_json_str(json_str)?;
        self.select_action_from_parsed(&parsed)
    }

    #[inline]
    pub fn rel_order(&self) -> [usize; 3] {
        let pid = self.player_id as usize;
        [pid, (pid + 1) % 3, (pid + 2) % 3]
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

    // ── Feature Encoders (Pure Rust, 27 compact sanma tiles) ────────────────

    pub fn encode(&self) -> Vec<f32> {
        let mut buf = vec![0.0f32; 74 * TILE_DIM_3P];
        self.encode_base_into(&mut buf, 0);
        buf
    }

    pub fn encode_extended(&self) -> Vec<f32> {
        let mut buf = vec![0.0f32; 215 * TILE_DIM_3P];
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

    pub fn encode_discard_history_decay(&self, decay_rate: f32) -> Vec<f32> {
        let mut buf = vec![0.0f32; NP * TILE_DIM_3P];
        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            let discs = &self.discards[abs_idx];
            let max_len = discs.len();
            if max_len == 0 {
                continue;
            }
            for (turn, &tile) in discs.iter().enumerate() {
                if let Some(idx) = tile34_to_compact((tile as usize) / 4) {
                    let age = (max_len - 1 - turn) as f32;
                    add_val(
                        &mut buf,
                        TILE_DIM_3P,
                        0,
                        ch_idx,
                        idx,
                        (-decay_rate * age).exp(),
                    );
                }
            }
        }
        buf
    }

    pub fn encode_furiten_ron_possibility(&self) -> Vec<f32> {
        const NUM_YAKU: usize = 21;
        let mut out = vec![1.0f32; NP * NUM_YAKU];
        for (rel_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            let mut consecutive = 0usize;
            for &flag in self.tsumogiri_flags[abs_idx].iter().rev() {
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

    pub fn encode_yaku_possibility(&self) -> Vec<f32> {
        const NUM_YAKU: usize = 21;
        let mut out = vec![1.0f32; NP * NUM_YAKU * 2];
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
            let seat = (abs_idx as u8 + NP as u8 - self.oya) % NP as u8;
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

    pub fn encode_shanten_efficiency(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; NP * 4];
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
        for klist in &self.kita_tiles {
            all_visible.extend(klist.iter().copied());
        }
        all_visible.extend(self.dora_indicators.iter().copied());

        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            let base = ch_idx * 4;
            if abs_idx == self.player_id as usize {
                let (sh, eff, best_uk) = shanten_efficiency_3p(&self.hands[abs_idx], &all_visible);
                out[base] = f32::from(sh).max(0.0) / 8.0;
                out[base + 1] = eff as f32 / 27.0;
                out[base + 2] = best_uk as f32 / 80.0;
            } else {
                out[base] = 0.5;
                out[base + 1] = 0.5;
                out[base + 2] = 0.5;
            }
            out[base + 3] = (self.discards[abs_idx].len() as f32 / 18.0).min(1.0);
        }
        out
    }

    /// 3 x 7 x 27 kawa overview — fixed `rule.is_aka_tile` instead of `20|24|28`.
    pub fn encode_kawa_overview(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; NP * 7 * TILE_DIM_3P];
        for (rel_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            let discards = &self.discards[abs_idx];
            let mut tile_counts = [0u8; TILE_DIM_3P];
            let mut aka_flags = [false; 3];
            for &tile in discards {
                let tile34 = (tile / 4) as usize;
                if let Some(idx) = tile34_to_compact(tile34) {
                    let count_idx = tile_counts[idx].min(3) as usize;
                    out[(rel_idx * 7 + count_idx) * TILE_DIM_3P + idx] = 1.0;
                    tile_counts[idx] = tile_counts[idx].saturating_add(1);
                }
                if is_aka_u32(tile, &self.rule) {
                    match tile34 {
                        4 => aka_flags[0] = true,
                        13 => aka_flags[1] = true,
                        22 => aka_flags[2] = true,
                        _ => {}
                    }
                }
            }
            if aka_flags[1]
                && let Some(idx) = tile34_to_compact(13)
            {
                out[(rel_idx * 7 + 5) * TILE_DIM_3P + idx] = 1.0;
            }
            if aka_flags[2]
                && let Some(idx) = tile34_to_compact(22)
            {
                out[(rel_idx * 7 + 6) * TILE_DIM_3P + idx] = 1.0;
            }
        }
        out
    }

    pub fn encode_fuuro_overview(&self) -> Vec<f32> {
        let mut buf = vec![0.0f32; 60 * TILE_DIM_3P];
        self.encode_fuuro_into(&mut buf, 0);
        buf
    }

    pub fn encode_ankan_overview(&self) -> Vec<f32> {
        let mut buf = vec![0.0f32; NP * TILE_DIM_3P];
        self.encode_ankan_into(&mut buf, 0);
        buf
    }

    pub fn encode_action_availability(&self) -> [f32; 11] {
        let mut arr = [0.0f32; 11];
        for action in &self._legal_actions {
            match action.0.action_type {
                ActionType::Riichi => arr[0] = 1.0,
                ActionType::Chi => {
                    let tiles = &action.0.consume_tiles;
                    if let Some(called) = action.0.tile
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

    /// 2 x 3 riichi sutehais for 2 opponents.
    pub fn encode_riichi_sutehais(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; (NP - 1) * 3];
        let dora_types: Vec<u8> = self
            .dora_indicators
            .iter()
            .map(|&ind| get_next_tile_sanma(ind) / 4)
            .collect();
        for (opp_idx, offset) in (1..NP).enumerate() {
            let pid = (self.player_id as usize + offset) % NP;
            if let Some(tile) = self.riichi_sutehais[pid] {
                if let Some(compact) = tile34_to_compact((tile / 4) as usize) {
                    out[opp_idx * 3] = compact as f32 / 26.0;
                }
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

    /// 2 x 3 last tedashis for 2 opponents.
    pub fn encode_last_tedashis(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; (NP - 1) * 3];
        let dora_types: Vec<u8> = self
            .dora_indicators
            .iter()
            .map(|&ind| get_next_tile_sanma(ind) / 4)
            .collect();
        for (opp_idx, offset) in (1..NP).enumerate() {
            let pid = (self.player_id as usize + offset) % NP;
            if let Some(tile) = self.last_tedashis[pid] {
                if let Some(compact) = tile34_to_compact((tile / 4) as usize) {
                    out[opp_idx * 3] = compact as f32 / 26.0;
                }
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

    pub fn encode_pass_context(&self) -> [f32; 3] {
        let mut arr = [0.0f32; 3];
        if let Some(tile) = self.last_discard {
            if let Some(compact) = tile34_to_compact((tile / 4) as usize) {
                arr[0] = compact as f32 / 26.0;
            }
            arr[1] = if is_aka_u32(tile, &self.rule) {
                1.0
            } else {
                0.0
            };
            let is_dora = self
                .dora_indicators
                .iter()
                .any(|&ind| get_next_tile_sanma(ind) / 4 == (tile / 4) as u8);
            arr[2] = if is_dora { 1.0 } else { 0.0 };
        }
        arr
    }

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
        let cur_sh = lut.shanten_3p(&counts, &codes, n_meld);

        arr[0] = hand.len() as f32 / 34.0;
        let mut keep = 0usize;
        let mut inc = 0usize;
        for &t in hand {
            let k = (t / 4) as usize;
            if k < 34 && counts[k] > 0 {
                let mut c = counts;
                let mut cd = codes;
                c[k] -= 1;
                cd[(k / 9).min(3)] -= POW34[k];
                let new_sh = lut.shanten_3p(&c, &cd, n_meld);
                if new_sh == cur_sh {
                    keep += 1;
                } else if new_sh > cur_sh {
                    inc += 1;
                }
            }
        }
        if !hand.is_empty() {
            arr[1] = keep as f32 / hand.len() as f32;
            arr[2] = inc as f32 / hand.len() as f32;
        }
        arr[3] = if cur_sh == -1 { 1.0 } else { 0.0 };
        arr[4] = if self.riichi_declared[pid] { 1.0 } else { 0.0 };
        arr
    }

    pub fn encode_base_into(&self, buf: &mut [f32], ch_offset: usize) {
        let mut counts = [0u8; TILE_DIM_3P];
        for &t in &self.hands[self.player_id as usize] {
            if let Some(idx) = tile34_to_compact((t as usize) / 4) {
                counts[idx] += 1;
                if is_aka_u32(t, &self.rule) {
                    set_val(buf, TILE_DIM_3P, ch_offset, 4, idx, 1.0);
                }
            }
        }
        for (i, &c) in counts.iter().enumerate() {
            if c >= 1 {
                set_val(buf, TILE_DIM_3P, ch_offset, 0, i, 1.0);
            }
            if c >= 2 {
                set_val(buf, TILE_DIM_3P, ch_offset, 1, i, 1.0);
            }
            if c >= 3 {
                set_val(buf, TILE_DIM_3P, ch_offset, 2, i, 1.0);
            }
            if c >= 4 {
                set_val(buf, TILE_DIM_3P, ch_offset, 3, i, 1.0);
            }
        }

        for (m_idx, meld) in self.melds[self.player_id as usize]
            .iter()
            .take(4)
            .enumerate()
        {
            for &t in &meld.tiles {
                if let Some(idx) = tile34_to_compact((t as usize) / 4) {
                    set_val(buf, TILE_DIM_3P, ch_offset, 5 + m_idx, idx, 1.0);
                }
            }
        }

        for &t in &self.dora_indicators {
            if let Some(idx) = tile34_to_compact((t as usize) / 4) {
                set_val(buf, TILE_DIM_3P, ch_offset, 9, idx, 1.0);
            }
        }

        for (i, &t) in self.discards[self.player_id as usize]
            .iter()
            .rev()
            .take(4)
            .enumerate()
        {
            if let Some(idx) = tile34_to_compact((t as usize) / 4) {
                set_val(buf, TILE_DIM_3P, ch_offset, 10 + i, idx, 1.0);
            }
        }

        for i in 1..NP {
            let opp_id = (self.player_id as usize + i) % NP;
            for (j, &t) in self.discards[opp_id].iter().rev().take(4).enumerate() {
                if let Some(idx) = tile34_to_compact((t as usize) / 4) {
                    set_val(buf, TILE_DIM_3P, ch_offset, 14 + (i - 1) * 4 + j, idx, 1.0);
                }
            }
        }

        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            broadcast_scalar(
                buf,
                TILE_DIM_3P,
                ch_offset,
                26 + ch_idx,
                self.discards[abs_idx].len() as f32 / 24.0,
            );
        }

        let self_pid = self.player_id as usize;
        let mut tiles_used = 14usize;
        for seat in 0..NP {
            let hand_len = if seat == self_pid || !self.hands[seat].is_empty() {
                self.hands[seat].len()
            } else {
                13usize.saturating_sub(3 * self.melds[seat].len())
            };
            tiles_used += hand_len;
            tiles_used += self.discards[seat].len();
            tiles_used += self.kita_tiles[seat].len();
            for meld in &self.melds[seat] {
                tiles_used += meld.tiles.len();
                if meld.called_tile.is_some() {
                    tiles_used = tiles_used.saturating_sub(1);
                }
            }
        }
        let tiles_left = (TOTAL_TILES as usize).saturating_sub(tiles_used) as f32;
        broadcast_scalar(buf, TILE_DIM_3P, ch_offset, 30, tiles_left / 55.0);

        if self.riichi_declared[self.player_id as usize] {
            broadcast_scalar(buf, TILE_DIM_3P, ch_offset, 31, 1.0);
        }
        for i in 1..NP {
            let opp_id = (self.player_id as usize + i) % NP;
            if self.riichi_declared[opp_id] {
                broadcast_scalar(buf, TILE_DIM_3P, ch_offset, 32 + (i - 1), 1.0);
            }
        }

        if let Some(cw) = tile34_to_compact(27 + self.round_wind as usize) {
            set_val(buf, TILE_DIM_3P, ch_offset, 35, cw, 1.0);
        }
        let seat = (self.player_id + NP as u8 - self.oya) % NP as u8;
        if let Some(cw) = tile34_to_compact(27 + seat as usize) {
            set_val(buf, TILE_DIM_3P, ch_offset, 36, cw, 1.0);
        }

        broadcast_scalar(
            buf,
            TILE_DIM_3P,
            ch_offset,
            37,
            f32::from(self.honba) / 10.0,
        );
        broadcast_scalar(
            buf,
            TILE_DIM_3P,
            ch_offset,
            38,
            self.riichi_sticks as f32 / 5.0,
        );

        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            broadcast_scalar(
                buf,
                TILE_DIM_3P,
                ch_offset,
                39 + ch_idx,
                self.scores[abs_idx].clamp(0, 100000) as f32 / 100000.0,
            );
            broadcast_scalar(
                buf,
                TILE_DIM_3P,
                ch_offset,
                43 + ch_idx,
                self.scores[abs_idx].clamp(0, 30000) as f32 / 30000.0,
            );
        }

        for &t in &self.waits {
            if let Some(idx) = tile34_to_compact(t as usize) {
                set_val(buf, TILE_DIM_3P, ch_offset, 47, idx, 1.0);
            }
        }
        broadcast_scalar(
            buf,
            TILE_DIM_3P,
            ch_offset,
            48,
            if self.is_tenpai { 1.0 } else { 0.0 },
        );

        let my_score = self.scores[self.player_id as usize];
        let rank = self.scores.iter().filter(|&&s| s > my_score).count();
        if rank < NP {
            broadcast_scalar(buf, TILE_DIM_3P, ch_offset, 49 + rank, 1.0);
        }

        broadcast_scalar(
            buf,
            TILE_DIM_3P,
            ch_offset,
            53,
            f32::from(self.kyoku_index) / 8.0,
        );
        let round_progress = f32::from(self.round_wind) * 3.0 + f32::from(self.kyoku_index);
        broadcast_scalar(buf, TILE_DIM_3P, ch_offset, 54, round_progress / 5.0);

        let mut dora_counts = [0u8; NP];
        for (player_idx, dc) in dora_counts.iter_mut().enumerate() {
            for meld in &self.melds[player_idx] {
                for &tile in &meld.tiles {
                    if self.rule.is_aka_tile(tile) {
                        *dc = dc.saturating_add(1);
                    }
                    for &dora_ind in &self.dora_indicators {
                        if (tile / 4) == (get_next_tile_sanma(dora_ind) / 4) {
                            *dc = dc.saturating_add(1);
                        }
                    }
                }
            }
            for _ in &self.kita_tiles[player_idx] {
                *dc = dc.saturating_add(1);
                for &dora_ind in &self.dora_indicators {
                    if get_next_tile_sanma(dora_ind) / 4 == 30 {
                        *dc = dc.saturating_add(1);
                    }
                }
            }
        }
        for &tile in &self.hands[self_pid] {
            if is_aka_u32(tile, &self.rule) {
                dora_counts[self_pid] = dora_counts[self_pid].saturating_add(1);
            }
            for &dora_ind in &self.dora_indicators {
                if ((tile / 4) as u8) == (get_next_tile_sanma(dora_ind) / 4) {
                    dora_counts[self_pid] = dora_counts[self_pid].saturating_add(1);
                }
            }
        }
        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            broadcast_scalar(
                buf,
                TILE_DIM_3P,
                ch_offset,
                55 + ch_idx,
                f32::from(dora_counts[abs_idx]) / 12.0,
            );
        }

        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            broadcast_scalar(
                buf,
                TILE_DIM_3P,
                ch_offset,
                59 + ch_idx,
                self.melds[abs_idx].len() as f32 / 4.0,
            );
        }

        let mut seen = [0u8; TILE_DIM_3P];
        for &t in &self.hands[self.player_id as usize] {
            if let Some(idx) = tile34_to_compact((t as usize) / 4) {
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
                    if let Some(idx) = tile34_to_compact((t as usize) / 4) {
                        seen[idx] = seen[idx].saturating_add(1);
                    }
                }
            }
        }
        for klist in &self.kita_tiles {
            for &t in klist {
                if let Some(idx) = tile34_to_compact((t as usize) / 4) {
                    seen[idx] = seen[idx].saturating_add(1);
                }
            }
        }
        for dlist in &self.discards {
            for &t in dlist {
                if let Some(idx) = tile34_to_compact((t as usize) / 4) {
                    seen[idx] = seen[idx].saturating_add(1);
                }
            }
        }
        for &t in &self.dora_indicators {
            if let Some(idx) = tile34_to_compact((t as usize) / 4) {
                seen[idx] = seen[idx].saturating_add(1);
            }
        }
        for (i, &s) in seen.iter().enumerate() {
            set_val(buf, TILE_DIM_3P, ch_offset, 63, i, f32::from(s) / 4.0);
        }

        for (i, &t) in self.discards[self.player_id as usize]
            .iter()
            .rev()
            .skip(4)
            .take(4)
            .enumerate()
        {
            if let Some(idx) = tile34_to_compact((t as usize) / 4) {
                set_val(buf, TILE_DIM_3P, ch_offset, 64 + i, idx, 1.0);
            }
        }

        let opp1_id = (self.player_id as usize + 1) % NP;
        for (i, &t) in self.discards[opp1_id]
            .iter()
            .rev()
            .skip(4)
            .take(2)
            .enumerate()
        {
            if let Some(idx) = tile34_to_compact((t as usize) / 4) {
                set_val(buf, TILE_DIM_3P, ch_offset, 68 + i, idx, 1.0);
            }
        }

        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            if let Some(&last_tsumogiri) = self.tsumogiri_flags[abs_idx].last() {
                broadcast_scalar(
                    buf,
                    TILE_DIM_3P,
                    ch_offset,
                    70 + ch_idx,
                    if last_tsumogiri { 1.0 } else { 0.0 },
                );
            }
        }
    }

    pub fn encode_discard_decay_into(&self, buf: &mut [f32], ch_offset: usize) {
        let decay = self.encode_discard_history_decay(0.2);
        let start = ch_offset * TILE_DIM_3P;
        buf[start..start + NP * TILE_DIM_3P].copy_from_slice(&decay);
    }

    pub fn encode_shanten_into(&self, buf: &mut [f32], ch_offset: usize) {
        let eff = self.encode_shanten_efficiency();
        for ch_idx in 0..NP {
            let base_ch = ch_idx * 4;
            for f in 0..4 {
                broadcast_scalar(
                    buf,
                    TILE_DIM_3P,
                    ch_offset,
                    base_ch + f,
                    eff[ch_idx * 4 + f],
                );
            }
        }
    }

    pub fn encode_ankan_into(&self, buf: &mut [f32], ch_offset: usize) {
        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            for meld in &self.melds[abs_idx] {
                if matches!(meld.meld_type, MeldType::Ankan)
                    && let Some(&tile) = meld.tiles.first()
                    && let Some(idx) = tile34_to_compact((tile / 4) as usize)
                {
                    set_val(buf, TILE_DIM_3P, ch_offset, ch_idx, idx, 1.0);
                }
            }
        }
    }

    pub fn encode_fuuro_into(&self, buf: &mut [f32], ch_offset: usize) {
        for (ch_idx, &abs_idx) in self.rel_order().iter().enumerate() {
            for (meld_idx, meld) in self.melds[abs_idx].iter().take(4).enumerate() {
                for (tile_slot_idx, &tile) in meld.tiles.iter().take(4).enumerate() {
                    if let Some(idx) = tile34_to_compact((tile / 4) as usize) {
                        let ch = ch_idx * 20 + meld_idx * 5 + tile_slot_idx;
                        set_val(buf, TILE_DIM_3P, ch_offset, ch, idx, 1.0);
                        if self.rule.is_aka_tile(tile) {
                            let ach = ch_idx * 20 + meld_idx * 5 + 4;
                            set_val(buf, TILE_DIM_3P, ch_offset, ach, idx, 1.0);
                        }
                    }
                }
            }
        }
    }

    pub fn encode_action_avail_into(&self, buf: &mut [f32], ch_offset: usize) {
        let arr = self.encode_action_availability();
        for (i, &v) in arr.iter().enumerate() {
            if v != 0.0 {
                broadcast_scalar(buf, TILE_DIM_3P, ch_offset, i, v);
            }
        }
    }

    pub fn encode_discard_cand_into(&self, buf: &mut [f32], ch_offset: usize) {
        let arr = self.encode_discard_candidates();
        for (i, &v) in arr.iter().enumerate() {
            broadcast_scalar(buf, TILE_DIM_3P, ch_offset, i, v);
        }
    }

    pub fn encode_pass_ctx_into(&self, buf: &mut [f32], ch_offset: usize) {
        let arr = self.encode_pass_context();
        for (i, &v) in arr.iter().enumerate() {
            if v != 0.0 {
                broadcast_scalar(buf, TILE_DIM_3P, ch_offset, i, v);
            }
        }
    }

    pub fn encode_last_ted_into(&self, buf: &mut [f32], ch_offset: usize) {
        let arr = self.encode_last_tedashis();
        for (i, &v) in arr.iter().enumerate() {
            if v != 0.0 {
                broadcast_scalar(buf, TILE_DIM_3P, ch_offset, i, v);
            }
        }
    }

    pub fn encode_riichi_sute_into(&self, buf: &mut [f32], ch_offset: usize) {
        let arr = self.encode_riichi_sutehais();
        for (i, &v) in arr.iter().enumerate() {
            if v != 0.0 {
                broadcast_scalar(buf, TILE_DIM_3P, ch_offset, i, v);
            }
        }
    }
}

/// Construct a 3P `Observation3P` from `GameState3P`, advancing `player_id`'s incremental event cursor.
pub fn build_observation_3p(state: &mut GameState3P, player_id: u8) -> Observation3P {
    let pid = player_id as usize;
    let masked_hands: [Vec<u8>; 3] = std::array::from_fn(|i| {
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
        p.wait_mask(arena_engine::TileSet::Sanma)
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

    let melds: [Vec<Meld>; 3] = std::array::from_fn(|i| state.players[i].melds.clone());
    let discards: [Vec<u8>; 3] = std::array::from_fn(|i| state.players[i].discards.clone());
    let scores: [i32; 3] = std::array::from_fn(|i| state.players[i].score);
    let riichi_declared: [bool; 3] = std::array::from_fn(|i| state.players[i].riichi_declared);
    let tsumogiri_flags: [Vec<bool>; 3] = std::array::from_fn(|i| {
        state.players[i]
            .discard_from_hand
            .iter()
            .map(|&from_hand| !from_hand)
            .collect()
    });

    let visible_drawn = if player_id == state.current_player && state.phase == Phase::WaitAct {
        state.drawn_tile
    } else {
        None
    };

    let mut obs = Observation3P::new_with_rule(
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
    obs.kita_tiles = std::array::from_fn(|i| {
        state.players[i]
            .kita_tiles
            .iter()
            .map(|&x| u32::from(x))
            .collect()
    });
    obs.forced_tedashi = state.rule.dealer_first_discard_is_tedashi
        && player_id == state.oya
        && state.is_first_turn
        && state.players[pid].discards.is_empty();
    obs
}

pub fn get_observation_for_replay_3p(
    state: &mut GameState3P,
    pid: u8,
    env_action: &Action,
    log_action_str: &str,
) -> ArenaResult<Observation3P> {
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

    let mut obs = build_observation_3p(state, pid);
    let mut exists = obs._legal_actions.iter().any(|a| {
        if env_action.action_type == ActionType::Kita {
            a.0.action_type == ActionType::Kita
        } else {
            a.0.action_type == env_action.action_type && a.0.tile == env_action.tile
        }
    });

    if !exists
        && env_action.action_type == ActionType::Discard
        && state.players[pid as usize].riichi_declared
    {
        let mut saved_events = std::mem::take(&mut obs.events);
        state.players[pid as usize].riichi_declared = false;
        let mut new_obs = build_observation_3p(state, pid);
        let is_legal_retry = new_obs
            ._legal_actions
            .iter()
            .any(|a| a.0.action_type == ActionType::Discard && a.0.tile == env_action.tile);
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
