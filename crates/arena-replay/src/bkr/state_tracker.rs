//! O(1) incremental `BkrStateTracker` driven by `KyokuKeyframe` + `EventWord32` stream.
//!
//! Maintains Base-5 LUT codes (`hands_base5`, `public_unseen_base5`), `MeldPack32` arrays,
//! and all six `u64` bitsets (`present`, `wait`, `safe`, `pon`, `chi`, `kan`, `exhausted`)
//! for both instant timeline seeking (`< 1 µs`) and zero-JSON `SidecarFrame` materialization.

use arena_lut::action::{Action, ActionEncoder, ActionType};
use arena_lut::rule::GameRule;
use arena_rules::bitpack::{
    MeldKindCompact, MeldPack32, SANMA_ABSENT_MASK34, TileSet64, compute_hand_bitmasks,
};
use arena_rules::mahjax_lut::{POW34, SUIT_SIZE, encode34, luts};

use super::format::{
    EventOpcode, EventWord32, KyokuKeyframe, KyokuSettlement, SidecarFrame, deal_haipai_from_wall,
};

/// Live/seekable table snapshot reconstructed at any `EventWord32` boundary.
#[derive(Clone, Debug)]
pub struct BkrTableState {
    pub num_players: u8,
    pub rule: GameRule,
    pub kyoku_idx: u16,
    pub event_idx: u16,
    pub round_wind: u8,
    pub hand_number: u8,
    pub dealer: u8,
    pub honba: u16,
    pub riichi_sticks: u16,
    pub scores: [i32; 4],
    pub turn_count: u8,
    pub live_wall_remaining: u8,
    pub normal_draws: u8,
    pub rinshan_draws: u8,
    pub dora_indicators: [u8; 5],
    pub dora_count: u8,

    /// Sorted concealed physical tile IDs (`0..135`) per seat (includes drawn tile if currently held).
    pub concealed_tids: [Vec<u8>; 4],
    pub last_drawn_tid: [Option<u8>; 4],
    pub counts34: [[u8; 34]; 4],
    pub owned34: [[u8; 34]; 4],
    pub aka_counts: [[u8; 3]; 4],
    pub hands_base5: [[u32; 4]; 4],

    pub melds: [[MeldPack32; 4]; 4],
    pub meld_counts: [u8; 4],
    pub kita_copy_masks: [u8; 4],
    pub kita_counts: [u8; 4],
    pub pending_kita_break_ippatsu: bool,
    pub any_call_or_kita: bool,
    pub is_post_kita_discard: [bool; 4],

    /// River tuples `(tid, tsumogiri, riichi_declare)` per seat.
    pub rivers: [Vec<(u8, bool, bool)>; 4],
    pub own_river_mask64: [u64; 4],
    pub riichi_pass_mask64: [u64; 4],
    pub temp_pass_mask64: [u64; 4],
    pub pending_pass_tile: Option<(usize, u8)>,
    /// `0`=none, `1`=declared_pending, `2`=accepted, `3`=accepted+ippatsu.
    pub riichi_state: [u8; 4],
    pub pending_riichi_ippatsu: [bool; 4],

    pub public_visible34: [u8; 34],
    pub public_aka_visible: [u8; 3],
    pub last_actor: u8,
    pub last_discard: Option<(u8, u8)>,
}

impl BkrTableState {
    pub fn from_keyframe(
        num_players: u8,
        rule: GameRule,
        kyoku_idx: u16,
        kf: &KyokuKeyframe,
    ) -> Self {
        let hands = deal_haipai_from_wall(&kf.wall_tids, num_players, kf.dealer);
        let mut counts34 = [[0u8; 34]; 4];
        let mut owned34 = [[0u8; 34]; 4];
        let mut aka_counts = [[0u8; 3]; 4];
        let mut hands_base5 = [[0u32, 0u32, 0u32, SUIT_SIZE as u32]; 4];

        for s in 0..(num_players as usize) {
            for &tid in &hands[s] {
                let t34 = (tid >> 2) as usize;
                if t34 < 34 {
                    counts34[s][t34] += 1;
                    owned34[s][t34] += 1;
                }
                if rule.is_aka_tile(tid) {
                    let suit = t34 / 9;
                    if suit < 3 {
                        aka_counts[s][suit] += 1;
                    }
                }
            }
            hands_base5[s] = encode34(&counts34[s]);
        }

        let mut dora_indicators = [0xFFu8; 5];
        let mut dora_count = 0u8;
        let mut public_visible34 = [0u8; 34];
        let mut public_aka_visible = [0u8; 3];
        if num_players == 3 {
            // Mark excluded manzu 2m..8m (`1..=7`) as 4 visible so unseen_count == 0
            public_visible34[1..=7].fill(4);
        }
        for i in 0..(kf.init_dora_count.min(3) as usize) {
            let dtid = kf.init_dora_tids[i];
            if dtid < 136 {
                dora_indicators[dora_count as usize] = dtid;
                dora_count += 1;
                let t34 = (dtid >> 2) as usize;
                if t34 < 34 {
                    public_visible34[t34] = public_visible34[t34].saturating_add(1);
                }
                if rule.is_aka_tile(dtid) {
                    let suit = t34 / 9;
                    if suit < 3 {
                        public_aka_visible[suit] = public_aka_visible[suit].saturating_add(1);
                    }
                }
            }
        }

        let dealt = 13 * num_players;
        // Both 4P (`136 - 52 - 14 = 70`) and 3P (`108 - 39 - 14 = 55`) initialize drawable_count = wall_len - dealt - 14
        let live_wall_remaining = kf.wall_len.saturating_sub(dealt + 14);

        Self {
            num_players,
            rule,
            kyoku_idx,
            event_idx: 0,
            round_wind: kf.round_wind,
            hand_number: kf.hand_number,
            dealer: kf.dealer,
            honba: kf.honba,
            riichi_sticks: kf.riichi_sticks,
            scores: kf.start_scores,
            turn_count: 0,
            live_wall_remaining,
            normal_draws: 0,
            rinshan_draws: 0,
            dora_indicators,
            dora_count,
            concealed_tids: hands,
            last_drawn_tid: [None; 4],
            counts34,
            owned34,
            aka_counts,
            hands_base5,
            melds: [[MeldPack32::EMPTY; 4]; 4],
            meld_counts: [0; 4],
            kita_copy_masks: [0; 4],
            kita_counts: [0; 4],
            pending_kita_break_ippatsu: false,
            any_call_or_kita: false,
            is_post_kita_discard: [false; 4],
            rivers: std::array::from_fn(|_| Vec::with_capacity(24)),
            own_river_mask64: [0; 4],
            riichi_pass_mask64: [0; 4],
            temp_pass_mask64: [0; 4],
            pending_pass_tile: None,
            riichi_state: [0; 4],
            pending_riichi_ippatsu: [false; 4],
            public_visible34,
            public_aka_visible,
            last_actor: kf.dealer,
            last_discard: None,
        }
    }

    #[inline]
    fn add_concealed(&mut self, seat: usize, tid: u8) -> Result<(), String> {
        if seat >= self.num_players as usize {
            return Err(format!("seat {seat} out of range"));
        }
        let t34 = (tid >> 2) as usize;
        if tid >= 136 || t34 >= 34 {
            return Err(format!("invalid tile id {tid}"));
        }
        if self.counts34[seat][t34] >= 4 || self.owned34[seat][t34] >= 4 {
            return Err(format!("seat {seat} exceeds 4 copies of tile type {t34}"));
        }
        self.concealed_tids[seat].push(tid);
        self.concealed_tids[seat].sort_unstable();
        self.counts34[seat][t34] += 1;
        self.owned34[seat][t34] += 1;
        let g = (t34 / 9).min(3);
        self.hands_base5[seat][g] = self.hands_base5[seat][g]
            .checked_add(POW34[t34])
            .ok_or("hands_base5 overflow")?;
        if self.rule.is_aka_tile(tid) && g < 3 {
            self.aka_counts[seat][g] = self.aka_counts[seat][g].saturating_add(1);
        }
        Ok(())
    }

    #[inline]
    fn remove_concealed(&mut self, seat: usize, tid: u8, keep_owned: bool) -> Result<(), String> {
        if seat >= self.num_players as usize {
            return Err(format!("seat {seat} out of range"));
        }
        let pos = self.concealed_tids[seat]
            .iter()
            .position(|&x| x == tid)
            .ok_or_else(|| format!("seat {seat} missing concealed tid {tid}"))?;
        self.concealed_tids[seat].remove(pos);
        let t34 = (tid >> 2) as usize;
        if t34 < 34 {
            self.counts34[seat][t34] = self.counts34[seat][t34].saturating_sub(1);
            if !keep_owned {
                self.owned34[seat][t34] = self.owned34[seat][t34].saturating_sub(1);
            }
            let g = (t34 / 9).min(3);
            self.hands_base5[seat][g] = self.hands_base5[seat][g]
                .checked_sub(POW34[t34])
                .ok_or("hands_base5 underflow")?;
            if self.rule.is_aka_tile(tid) && g < 3 {
                self.aka_counts[seat][g] = self.aka_counts[seat][g].saturating_sub(1);
            }
        }
        Ok(())
    }

    #[inline]
    fn mark_public_visible(&mut self, tid: u8) {
        let t34 = (tid >> 2) as usize;
        if t34 < 34 {
            self.public_visible34[t34] = self.public_visible34[t34].saturating_add(1).min(4);
            let g = t34 / 9;
            if self.rule.is_aka_tile(tid) && g < 3 {
                self.public_aka_visible[g] = self.public_aka_visible[g].saturating_add(1);
            }
        }
    }

    #[inline]
    fn broadcast_passed_tile(&mut self, actor: usize, t34: u8) {
        if t34 >= 34 {
            return;
        }
        let bit = 1u64 << t34;
        for s in 0..(self.num_players as usize) {
            if s != actor {
                self.temp_pass_mask64[s] |= bit;
                if self.riichi_state[s] >= 1 {
                    self.riichi_pass_mask64[s] |= bit;
                }
            }
        }
    }

    #[inline]
    fn clear_ippatsu(&mut self) {
        for state in self.riichi_state.iter_mut().take(self.num_players as usize) {
            if *state == 3 {
                *state = 2;
            }
        }
        self.pending_riichi_ippatsu = [false; 4];
    }

    #[inline]
    fn flush_pending_pass_tile(&mut self) {
        if let Some((actor, t34)) = self.pending_pass_tile.take() {
            self.broadcast_passed_tile(actor, t34);
        }
    }

    /// Apply a single `EventWord32` in O(1) time.
    pub fn step_word(
        &mut self,
        word: EventWord32,
        settlements: &[KyokuSettlement],
    ) -> Result<(), String> {
        let actor = word.actor() as usize;
        let tid = word.tid();
        let np = self.num_players as usize;
        match word.opcode() {
            EventOpcode::Tsumo | EventOpcode::RinshanTsumo => {
                if actor >= np {
                    return Err(format!("tsumo actor {actor} out of range"));
                }
                let rinshan = word.opcode() == EventOpcode::RinshanTsumo;
                self.flush_pending_pass_tile();
                if self.pending_kita_break_ippatsu {
                    // Kita was not robbed -> break all active ippatsu and mark call/kita interruption.
                    self.clear_ippatsu();
                    self.any_call_or_kita = true;
                    self.pending_kita_break_ippatsu = false;
                    self.is_post_kita_discard[actor] = true;
                } else {
                    self.is_post_kita_discard[actor] = false;
                }
                self.temp_pass_mask64[actor] = 0;
                self.add_concealed(actor, tid)?;
                self.last_drawn_tid[actor] = Some(tid);
                self.live_wall_remaining = self.live_wall_remaining.saturating_sub(1);
                if rinshan {
                    self.rinshan_draws = self.rinshan_draws.saturating_add(1);
                } else {
                    self.normal_draws = self.normal_draws.saturating_add(1);
                }
                self.last_actor = actor as u8;
                self.last_discard = None;
            }
            EventOpcode::Dahai => {
                if actor >= np {
                    return Err(format!("dahai actor {actor} out of range"));
                }
                if tid >= 136 {
                    return Err(format!("dahai invalid tid {tid}"));
                }
                let tsumogiri = word.dahai_tsumogiri();
                let riichi = word.dahai_riichi();
                self.flush_pending_pass_tile();
                if self.pending_kita_break_ippatsu {
                    self.clear_ippatsu();
                    self.pending_kita_break_ippatsu = false;
                }
                self.is_post_kita_discard[actor] = false;
                self.remove_concealed(actor, tid, false)?;
                self.last_drawn_tid[actor] = None;
                self.temp_pass_mask64[actor] = 0;
                let t34 = tid >> 2;
                self.own_river_mask64[actor] |= 1u64 << t34;
                if riichi && self.riichi_state[actor] == 0 {
                    self.riichi_state[actor] = 1; // declared pending acceptance
                    self.pending_riichi_ippatsu[actor] = true;
                } else {
                    self.pending_riichi_ippatsu[actor] = false;
                    if self.riichi_state[actor] == 3 {
                        // Completed own ippatsu turn without winning
                        self.riichi_state[actor] = 2;
                    }
                }
                self.rivers[actor].push((tid, tsumogiri, riichi));
                self.mark_public_visible(tid);
                self.pending_pass_tile = Some((actor, t34));
                self.turn_count = self.turn_count.saturating_add(1);
                self.last_actor = actor as u8;
                self.last_discard = Some((actor as u8, tid));
            }
            EventOpcode::Chi
            | EventOpcode::Pon
            | EventOpcode::Daiminkan
            | EventOpcode::Ankan
            | EventOpcode::Kakan => {
                if actor >= np {
                    return Err(format!("meld actor {actor} out of range"));
                }
                let kind = match word.opcode() {
                    EventOpcode::Chi => MeldKindCompact::Chi,
                    EventOpcode::Pon => MeldKindCompact::Pon,
                    EventOpcode::Daiminkan => MeldKindCompact::Daiminkan,
                    EventOpcode::Ankan => MeldKindCompact::Ankan,
                    _ => MeldKindCompact::Kakan,
                };
                self.flush_pending_pass_tile();
                self.pending_kita_break_ippatsu = false;
                self.any_call_or_kita = true;
                self.is_post_kita_discard[actor] = false;
                // Any call/kan cancels all players' ippatsu!
                self.clear_ippatsu();
                self.temp_pass_mask64[actor] = 0;
                let mp =
                    MeldPack32::from_payload18(kind, word.payload18(), &self.rule, self.event_idx);
                let (tids, len, primary) = mp.unpack_tids();
                if len == 0 {
                    return Err("invalid packed meld payload".into());
                }

                if kind == MeldKindCompact::Kakan {
                    let added = primary.ok_or("Kakan missing added tid")?;
                    if added >= 136 {
                        return Err(format!("Kakan invalid added tid {added}"));
                    }
                    self.remove_concealed(actor, added, true)?;
                    self.last_drawn_tid[actor] = None;
                    self.mark_public_visible(added);
                    self.pending_pass_tile = Some((actor, added >> 2));
                    let slot = (0..self.meld_counts[actor] as usize)
                        .find(|&i| {
                            self.melds[actor][i].kind() == MeldKindCompact::Pon
                                && self.melds[actor][i].base_tile34() == mp.base_tile34()
                        })
                        .ok_or("Kakan without matching Pon")?;
                    self.melds[actor][slot] = mp;
                } else if kind == MeldKindCompact::Ankan {
                    for &t in &tids[..len] {
                        if t >= 136 {
                            return Err(format!("Ankan invalid tid {t}"));
                        }
                        self.remove_concealed(actor, t, true)?;
                        self.mark_public_visible(t);
                    }
                    self.last_drawn_tid[actor] = None;
                    let mc = self.meld_counts[actor] as usize;
                    if mc >= 4 {
                        return Err("exceeded 4 melds".into());
                    }
                    self.melds[actor][mc] = mp;
                    self.meld_counts[actor] += 1;
                } else {
                    // Chi / Pon / Daiminkan: `primary` came from another seat's discard; the rest come from `actor`'s concealed hand!
                    let called = primary.ok_or("open call missing called tid")?;
                    if called >= 136 {
                        return Err(format!("open call invalid called tid {called}"));
                    }
                    self.owned34[actor][(called >> 2) as usize] = self.owned34[actor]
                        [(called >> 2) as usize]
                        .saturating_add(1)
                        .min(4);
                    for &t in &tids[..len] {
                        if t >= 136 {
                            return Err(format!("open call invalid tid {t}"));
                        }
                        if t != called {
                            self.remove_concealed(actor, t, true)?;
                            self.mark_public_visible(t);
                        }
                    }
                    let mc = self.meld_counts[actor] as usize;
                    if mc >= 4 {
                        return Err("exceeded 4 melds".into());
                    }
                    self.melds[actor][mc] = mp;
                    self.meld_counts[actor] += 1;
                    self.last_discard = None;
                }
                self.last_actor = actor as u8;
            }
            EventOpcode::Kita => {
                if actor >= np {
                    return Err(format!("kita actor {actor} out of range"));
                }
                if tid >= 136 {
                    return Err(format!("kita invalid tid {tid}"));
                }
                self.flush_pending_pass_tile();
                if self.pending_kita_break_ippatsu {
                    self.clear_ippatsu();
                }
                self.remove_concealed(actor, tid, true)?;
                self.last_drawn_tid[actor] = None;
                self.kita_copy_masks[actor] |= 1u8 << (tid & 3);
                self.kita_counts[actor] = self.kita_copy_masks[actor].count_ones() as u8;
                // Preserve ippatsu during the immediate KitaRobbed window; clear on RinshanTsumo if unrobbed.
                self.pending_kita_break_ippatsu = true;
                self.is_post_kita_discard[actor] = false;
                self.mark_public_visible(tid);
                self.pending_pass_tile = Some((actor, tid >> 2));
                self.last_actor = actor as u8;
            }
            EventOpcode::Dora => {
                if tid >= 136 {
                    return Err(format!("dora invalid tid {tid}"));
                }
                if (self.dora_count as usize) < self.dora_indicators.len() {
                    self.dora_indicators[self.dora_count as usize] = tid;
                    self.dora_count += 1;
                }
                self.mark_public_visible(tid);
            }
            EventOpcode::RiichiAccepted => {
                if actor >= np {
                    return Err(format!("riichi_accepted actor {actor} out of range"));
                }
                if self.pending_kita_break_ippatsu {
                    self.clear_ippatsu();
                    self.pending_kita_break_ippatsu = false;
                }
                self.flush_pending_pass_tile();
                self.scores[actor] = self.scores[actor].saturating_sub(1000);
                self.riichi_sticks = self.riichi_sticks.saturating_add(1);
                self.riichi_state[actor] =
                    if std::mem::take(&mut self.pending_riichi_ippatsu[actor]) {
                        3 // accepted + ippatsu active
                    } else {
                        2 // accepted without ippatsu
                    };
            }
            EventOpcode::Hora => {
                self.pending_pass_tile = None;
                self.pending_kita_break_ippatsu = false;
                self.riichi_sticks = 0;
                let idx = (word.payload18() & 0xFF) as usize;
                if let Some(KyokuSettlement::Win(win)) = settlements.get(idx) {
                    for s in 0..np {
                        self.scores[s] = self.scores[s].saturating_add(win.deltas[s]);
                    }
                }
            }
            EventOpcode::Ryukyoku => {
                self.pending_pass_tile = None;
                self.pending_kita_break_ippatsu = false;
                self.pending_riichi_ippatsu = [false; 4];
                let idx = (word.payload18() & 0xFF) as usize;
                if let Some(KyokuSettlement::Draw(dr)) = settlements.get(idx) {
                    for s in 0..np {
                        self.scores[s] = self.scores[s].saturating_add(dr.deltas[s]);
                    }
                }
            }
            EventOpcode::KyokuStart => {
                self.pending_pass_tile = None;
            }
            EventOpcode::CallPassMeta | EventOpcode::TimeExt => {}
        }
        self.event_idx = self.event_idx.saturating_add(1);
        Ok(())
    }

    /// Apply authoritative match-end `final_scores` (including unclaimed riichi sticks awarded at
    /// game termination) after the last event of a completed match.
    pub fn apply_end_game_scores(&mut self, final_scores: [i32; 4]) {
        let np = self.num_players as usize;
        let mut any_diff = false;
        for (score, &final_score) in self.scores.iter_mut().zip(final_scores.iter()).take(np) {
            if *score != final_score {
                any_diff = true;
            }
            *score = final_score;
        }
        if any_diff {
            self.riichi_sticks = 0;
        }
    }

    /// Compute `(public_unseen_base5, exhausted_mask64)` from `public_visible34` & `public_aka_visible`.
    pub fn compute_public_unseen_and_exhausted(&self) -> ([u32; 4], u64) {
        let mut unseen = [0u8; 34];
        let mut exhausted = 0u64;
        for (t, (slot, &vis)) in unseen
            .iter_mut()
            .zip(self.public_visible34.iter())
            .enumerate()
        {
            let rem = 4u8.saturating_sub(vis);
            *slot = rem;
            if rem == 0 {
                exhausted |= 1u64 << t;
            }
        }
        let aka_cfg = [self.rule.aka_man, self.rule.aka_pin, self.rule.aka_sou];
        for (s, (&vis, &cfg)) in self
            .public_aka_visible
            .iter()
            .zip(aka_cfg.iter())
            .enumerate()
        {
            if vis >= cfg {
                exhausted |= 1u64 << (37 + s);
            }
        }
        (encode34(&unseen), exhausted)
    }

    /// Materialize a `384-byte` `SidecarFrame` representing the current state before `next_word`.
    pub fn snapshot_sidecar(
        &self,
        actor_seat: u8,
        phase_kind: u8,
        chosen_action_id: u8,
        chosen_tid: u8,
        pass_seats_mask: u8,
    ) -> SidecarFrame {
        let lut = luts();
        let is_sanma = self.num_players == 3;
        let mut present_masks64 = [0u64; 4];
        let mut wait_masks64 = [0u64; 4];
        let mut safe_masks64 = [0u64; 4];
        let mut pon_masks64 = [0u64; 4];
        let mut chi_masks64 = [0u64; 4];
        let mut kan_masks64 = [0u64; 4];
        let mut riichi_packed = 0u8;

        for s in 0..(self.num_players as usize) {
            let aka_pres = [
                self.aka_counts[s][0] > 0,
                self.aka_counts[s][1] > 0,
                self.aka_counts[s][2] > 0,
            ];
            let is_riichi = self.riichi_state[s] >= 1;
            let n_melds = self.meld_counts[s] as usize;
            let bm = compute_hand_bitmasks(
                &self.counts34[s],
                aka_pres,
                n_melds,
                is_riichi,
                self.rule.kuikae_forbidden,
                is_sanma,
            );
            present_masks64[s] = bm.present.raw();
            pon_masks64[s] = bm.pon.raw();
            chi_masks64[s] = bm.chi.raw();
            kan_masks64[s] = bm.kan.raw();
            safe_masks64[s] =
                (self.own_river_mask64[s] | self.riichi_pass_mask64[s] | self.temp_pass_mask64[s])
                    & TileSet64::new(u64::MAX).types_mask34();

            // Wait mask is defined on 13-tile (`3*(4-n_melds)+1`) waiting hands; if holding 14 tiles, wait mask is 0.
            let total_c: u8 = self.counts34[s].iter().sum();
            let expected_wait_len = (4usize.saturating_sub(n_melds) * 3 + 1) as u8;
            if total_c == expected_wait_len {
                let mut wm = lut.wait_mask_34(
                    &self.counts34[s],
                    &self.hands_base5[s],
                    n_melds,
                    &self.owned34[s],
                );
                if is_sanma {
                    wm &= !SANMA_ABSENT_MASK34;
                }
                wait_masks64[s] = wm;
            }
            riichi_packed |= (self.riichi_state[s] & 0x3) << (s * 2);
        }

        let (public_unseen_base5, exhausted_mask64) = self.compute_public_unseen_and_exhausted();

        SidecarFrame {
            kyoku_idx: self.kyoku_idx,
            event_idx: self.event_idx,
            actor_seat,
            turn_count: self.turn_count,
            live_wall: self.live_wall_remaining,
            phase_kind,
            scores: self.scores,
            hands_base5: self.hands_base5,
            public_unseen_base5,
            melds_packed: self.melds,
            present_masks64,
            wait_masks64,
            safe_masks64,
            pon_masks64,
            chi_masks64,
            kan_masks64,
            exhausted_mask64,
            dora_indicators: self.dora_indicators,
            kita_copy_masks: self.kita_copy_masks,
            riichi_state_packed: riichi_packed,
            chosen_action_id,
            chosen_tid,
            honba: self.honba.min(255) as u8,
            riichi_sticks: self.riichi_sticks.min(255) as u8,
            pass_seats_mask,
            reserved: 0,
        }
    }
}

/// Helper to encode an `EventWord32` choice into `riichienv-core`'s discrete action space (`0..82` / `0..62`).
pub fn encode_event_action_id(
    word: EventWord32,
    settlements: &[KyokuSettlement],
    num_players: u8,
    rule: &GameRule,
    preserve_aka: bool,
) -> u8 {
    let enc = ActionEncoder::from_num_players(num_players);
    let tid = word.tid();
    let act = match word.opcode() {
        EventOpcode::Dahai => {
            if word.dahai_riichi() {
                Action::new(ActionType::Riichi, None, vec![], Some(word.actor()))
            } else {
                Action::new(ActionType::Discard, Some(tid), vec![], Some(word.actor()))
            }
        }
        EventOpcode::Chi => {
            let mp = MeldPack32::from_payload18(MeldKindCompact::Chi, word.payload18(), rule, 0);
            let (tids, len, called) = mp.unpack_tids();
            if len < 3 {
                return 0xFF;
            }
            let c = called.unwrap_or(tid);
            let cons: Vec<u8> = tids[..3].iter().copied().filter(|&x| x != c).collect();
            Action::new(ActionType::Chi, Some(c), cons, Some(word.actor()))
        }
        EventOpcode::Pon => {
            let mp = MeldPack32::from_payload18(MeldKindCompact::Pon, word.payload18(), rule, 0);
            let (tids, len, called) = mp.unpack_tids();
            if len < 3 {
                return 0xFF;
            }
            let c = called.unwrap_or(tid);
            let cons: Vec<u8> = tids[..3].iter().copied().filter(|&x| x != c).collect();
            Action::new(ActionType::Pon, Some(c), cons, Some(word.actor()))
        }
        EventOpcode::Daiminkan => {
            Action::new(ActionType::Daiminkan, Some(tid), vec![], Some(word.actor()))
        }
        EventOpcode::Ankan => {
            Action::new(ActionType::Ankan, Some(tid), vec![tid], Some(word.actor()))
        }
        EventOpcode::Kakan => Action::new(ActionType::Kakan, Some(tid), vec![], Some(word.actor())),
        EventOpcode::Kita => Action::new(ActionType::Kita, Some(tid), vec![], Some(word.actor())),
        EventOpcode::Hora => {
            let idx = (word.payload18() & 0xFF) as usize;
            let is_tsumo = matches!(
                settlements.get(idx),
                Some(KyokuSettlement::Win(w)) if w.winner == w.target
            );
            let at = if is_tsumo {
                ActionType::Tsumo
            } else {
                ActionType::Ron
            };
            Action::new(at, Some(tid), vec![], Some(word.actor()))
        }
        EventOpcode::Ryukyoku => {
            let idx = (word.payload18() & 0xFF) as usize;
            if matches!(
                settlements.get(idx),
                Some(KyokuSettlement::Draw(d)) if d.reason == super::format::DrawReason::KyuushuKyuuhai
            ) {
                Action::new(ActionType::KyushuKyuhai, None, vec![], Some(word.actor()))
            } else {
                return 0xFF;
            }
        }
        _ => return 0xFF,
    };
    enc.encode_with_rule(&act, rule, preserve_aka)
        .ok()
        .and_then(|v| u8::try_from(v).ok())
        .unwrap_or(0xFF)
}
