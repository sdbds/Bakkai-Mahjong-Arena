//! Live & frame-stream `BkrRecorder` for deterministic `.bkr` (`BKR1`) match capture.
//!
//! Works identically on live `arena_rules::game::Game` sessions and when migrating
//! legacy `bakkai.offline-replay.5` engine frame logs.

use arena_engine::variant::GameStateVariant;
use arena_lut::rule::GameRule;
use arena_rules::bitpack::{
    ID_NAGASHI_MANGAN, MeldKindCompact, MeldPack32, YakuMask64, pack_winning_decomp,
};
use arena_rules::game::Game;
use serde_json::Value;

use super::codec::{BkrDocument, BkrKyoku};
use super::format::{
    BkrRecorderConfig, BkrStatus, DrawReason, EventWord32, KyokuSettlement, SettlementDraw,
    SettlementWin,
};

/// Action metadata supplied per seat when a revision commits.
#[derive(Clone, Debug)]
pub struct CommittedSeatInput {
    pub seat: u8,
    pub candidate_kind: String,
    pub dt_ms: u32,
    /// `0` = normal player/bot input, `1` = timeout auto-action, `2` = disconnect tsumogiri.
    pub input_source: u8,
}

/// Stateful `.bkr` (`BKR1`) recorder tracking kyoku transitions, sorted concealed slots,
/// active `MeldPack32`s (for `Kakan` upgrades), and optional `CallPassMeta` telemetry.
pub struct BkrRecorder {
    game_mode: u8,
    num_players: u8,
    rule: GameRule,
    config: BkrRecorderConfig,
    seed: u64,
    seat_dice: [u8; 2],
    started_at_ms: i64,
    metadata: Option<Value>,

    kyokus: Vec<BkrKyoku>,
    current_hand_key: Option<String>,
    /// Tracked sorted concealed `tid`s per seat (includes drawn tile) to compute exact `hand_slot` (`0..13`) on `Dahai`.
    tracked_hands: [Vec<u8>; 4],
    /// Tracked active `MeldPack32`s per seat (for lossless `Pon -> Kakan` physical copy upgrade).
    tracked_melds: [Vec<MeldPack32>; 4],
    /// Unresolved `Kita` word `(event_idx, actor, tid, dt_10ms)` awaiting the next transition frame
    /// so cross-frame `KitaRobbed` wins retroactively patch the `robbed` flag.
    pending_kita: Option<(usize, u8, u8, u16)>,

    completed_scores: Option<[i32; 4]>,
    completed_ranks: Option<[u8; 4]>,
}

impl BkrRecorder {
    pub fn try_new(
        game_mode: u8,
        rule: GameRule,
        seed: u64,
        seat_dice: [u8; 2],
        started_at_ms: i64,
        config: BkrRecorderConfig,
        metadata: Option<Value>,
    ) -> Result<Self, String> {
        if game_mode > 5 {
            return Err(format!(
                "unsupported legacy BKR1 game_mode {game_mode}; expected 0..=5"
            ));
        }
        Ok(Self::new(
            game_mode,
            rule,
            seed,
            seat_dice,
            started_at_ms,
            config,
            metadata,
        ))
    }

    pub fn new(
        game_mode: u8,
        rule: GameRule,
        seed: u64,
        seat_dice: [u8; 2],
        started_at_ms: i64,
        config: BkrRecorderConfig,
        metadata: Option<Value>,
    ) -> Self {
        assert!(
            game_mode <= 5,
            "unsupported legacy BKR1 game_mode {game_mode}; expected 0..=5"
        );
        let num_players = if game_mode >= 3 { 3 } else { 4 };
        Self {
            game_mode,
            num_players,
            rule,
            config,
            seed,
            seat_dice,
            started_at_ms,
            metadata,
            kyokus: Vec::new(),
            current_hand_key: None,
            tracked_hands: std::array::from_fn(|_| Vec::with_capacity(14)),
            tracked_melds: std::array::from_fn(|_| Vec::with_capacity(4)),
            pending_kita: None,
            completed_scores: None,
            completed_ranks: None,
        }
    }

    /// Initialize a `BkrRecorder` directly from a freshly started `arena_rules::game::Game`.
    pub fn from_game(
        game: &Game,
        seed: u64,
        seat_dice: [u8; 2],
        started_at_ms: i64,
        config: BkrRecorderConfig,
        metadata: Option<Value>,
    ) -> Result<Self, String> {
        let (game_mode, rule) = match &game.state {
            GameStateVariant::FourPlayer(s) => (s.game_mode, s.rule),
            GameStateVariant::ThreePlayer(s) => (s.game_mode, s.rule),
        };
        let mut rec = Self::try_new(
            game_mode,
            rule,
            seed,
            seat_dice,
            started_at_ms,
            config,
            metadata,
        )?;
        let init_frame = game.read();
        rec.ingest_frame(&init_frame, None, &[], None)?;
        Ok(rec)
    }

    #[inline]
    pub const fn config(&self) -> BkrRecorderConfig {
        self.config
    }

    /// Record the output `frames` produced by a committed step (`Game::submit` / `apply_timeout`).
    ///
    /// - `before_frame`: `dto::frame` snapshot immediately prior to the step commit.
    /// - `before_menus`: optional per-seat legal candidate arrays (`[game.choices(0), ...]`) before commit,
    ///   used when `config.record_pass_meta == true` to record explicit `Pass` choices on response windows.
    /// - `inputs`: committed seat actions & think-time milliseconds for this revision.
    /// - `after_frames`: the `frames` array from `Game::submit` (`1` frame normally, `2` frames across hand boundary).
    /// - `cut_opening`: optional `(cut_dice, cut_side, cut_stack_from_right)` for new hand starts.
    pub fn record_transition(
        &mut self,
        before_frame: &Value,
        before_menus: Option<&[Value]>,
        inputs: &[CommittedSeatInput],
        after_frames: &[Value],
        cut_opening: Option<([u8; 2], u8, u8)>,
    ) -> Result<(), String> {
        for (idx, frame) in after_frames.iter().enumerate() {
            let pass_ctx = if idx == 0 {
                Some((before_frame, before_menus))
            } else {
                None
            };
            self.ingest_frame(frame, pass_ctx, inputs, cut_opening)?;
        }
        Ok(())
    }

    pub fn ingest_frame(
        &mut self,
        frame: &Value,
        pass_ctx: Option<(&Value, Option<&[Value]>)>,
        inputs: &[CommittedSeatInput],
        cut_opening: Option<([u8; 2], u8, u8)>,
    ) -> Result<(), String> {
        let hand_key = frame["handKey"]
            .as_str()
            .ok_or("frame missing handKey")?
            .to_owned();
        let is_new_hand = self.current_hand_key.as_deref() != Some(hand_key.as_str());

        if is_new_hand {
            self.start_kyoku_from_frame(frame, cut_opening)?;
            self.current_hand_key = Some(hand_key);
        } else if self.config.record_pass_meta
            && let Some((before, menus_opt)) = pass_ctx
        {
            self.maybe_record_pass_meta(before, menus_opt, inputs)?;
        }

        let events = frame["events"]
            .as_array()
            .ok_or("frame events must be an array")?;
        let replacement_ids: Vec<u8> = frame["wall"]["replacementDrawIds"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|n| n as u8))
                    .collect()
            })
            .unwrap_or_default();
        let hand_results = frame["handResults"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if !is_new_hand
            && let Some((word_idx, k_actor, k_tid, k_dt_10ms)) = self.pending_kita.take()
        {
            let robbed_now = hand_results.iter().any(|r| {
                r["type"] == "win"
                    && r["sourceSeat"].as_u64() == Some(k_actor as u64)
                    && r["winningTileId"].as_u64() == Some(k_tid as u64)
            });
            if robbed_now {
                if let Some(word) = self
                    .kyokus
                    .last_mut()
                    .and_then(|k| k.events.get_mut(word_idx))
                {
                    *word = EventWord32::kita(k_actor, k_tid, true, k_dt_10ms);
                }
            } else if frame["responseWindow"].as_bool() == Some(true)
                && events.is_empty()
                && hand_results.is_empty()
            {
                self.pending_kita = Some((word_idx, k_actor, k_tid, k_dt_10ms));
            }
        }
        let mut win_cursor = 0usize;

        for ev_wrap in events {
            let mjai = &ev_wrap["mjai"];
            let ev_type = mjai["type"].as_str().unwrap_or("");
            let phys: Vec<u8> = ev_wrap["physicalTileIds"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().map(|n| n as u8))
                        .collect()
                })
                .unwrap_or_default();

            if !matches!(
                ev_type,
                "dora" | "hora" | "start_game" | "start_kyoku" | "end_kyoku" | "end_game" | "reach"
            ) {
                self.pending_kita = None;
            }
            match ev_type {
                "start_game" | "start_kyoku" | "end_kyoku" | "end_game" | "reach" => {}
                "tsumo" => {
                    let actor = self.parse_seat(&mjai["actor"], "tsumo missing actor")?;
                    let tid = *phys.first().ok_or("tsumo missing physical tid")?;
                    let is_rinshan = replacement_ids.contains(&tid);
                    self.tracked_hands[actor as usize].push(tid);
                    self.tracked_hands[actor as usize].sort_unstable();
                    self.push_word(EventWord32::tsumo(actor, tid, is_rinshan))?;
                }
                "dahai" => {
                    let actor = self.parse_seat(&mjai["actor"], "dahai missing actor")?;
                    let tid = *phys.first().ok_or("dahai missing physical tid")?;
                    let tsumogiri = mjai["tsumogiri"].as_bool().unwrap_or(false);
                    // Determine riichi declaration from frame river entry for `actor`
                    let riichi_decl = frame["players"]
                        .get(actor as usize)
                        .and_then(|p| p["river"].as_array())
                        .and_then(|r| {
                            r.iter()
                                .rfind(|entry| entry["tileId"].as_u64() == Some(tid as u64))
                        })
                        .and_then(|entry| entry["riichiDeclaration"].as_bool())
                        .unwrap_or(false);

                    let slot = self.tracked_hands[actor as usize]
                        .iter()
                        .position(|&x| x == tid)
                        .unwrap_or(0);
                    if slot < self.tracked_hands[actor as usize].len() {
                        self.tracked_hands[actor as usize].remove(slot);
                    }
                    let (dt_ms, src) = Self::find_seat_timing(inputs, actor);
                    if dt_ms > 10_230 {
                        self.push_word(EventWord32::time_ext(actor, dt_ms))?;
                    }
                    let dt_10ms = (dt_ms.saturating_add(5) / 10).min(1023) as u16;
                    self.push_word(EventWord32::dahai(
                        actor,
                        tid,
                        tsumogiri,
                        riichi_decl,
                        (slot.min(15)) as u8,
                        src,
                        dt_10ms,
                    ))?;
                }
                "reach_accepted" => {
                    let actor = self.parse_seat(&mjai["actor"], "reach_accepted missing actor")?;
                    self.push_word(EventWord32::riichi_accepted(actor))?;
                }
                "dora" => {
                    let tid = *phys.first().ok_or("dora missing indicator physical tid")?;
                    self.push_word(EventWord32::dora(tid))?;
                }
                "kita" => {
                    let actor = self.parse_seat(&mjai["actor"], "kita missing actor")?;
                    let tid = *phys.first().ok_or("kita missing physical tid")?;
                    if let Some(pos) = self.tracked_hands[actor as usize]
                        .iter()
                        .position(|&x| x == tid)
                    {
                        self.tracked_hands[actor as usize].remove(pos);
                    }
                    let (dt_ms, _) = Self::find_seat_timing(inputs, actor);
                    if dt_ms > 163_830 {
                        self.push_word(EventWord32::time_ext(actor, dt_ms))?;
                    }
                    let robbed = hand_results.iter().any(|r| {
                        r["type"] == "win"
                            && r["sourceSeat"].as_u64() == Some(actor as u64)
                            && r["winningTileId"].as_u64() == Some(tid as u64)
                    });
                    let dt_10ms = (dt_ms.saturating_add(5) / 10).min(16383) as u16;
                    let word_idx = self.current_event_len();
                    self.push_word(EventWord32::kita(actor, tid, robbed, dt_10ms))?;
                    if !robbed {
                        self.pending_kita = Some((word_idx, actor, tid, dt_10ms));
                    }
                }
                "chi" | "pon" | "daiminkan" | "ankan" | "kakan" => {
                    let actor = self.parse_seat(&mjai["actor"], "meld missing actor")?;
                    let step_idx = self.current_event_len() as u16;
                    let (dt_ms, _) = Self::find_seat_timing(inputs, actor);
                    if dt_ms > 10_230 {
                        self.push_word(EventWord32::time_ext(actor, dt_ms))?;
                    }

                    let (mp, primary_tid) = match ev_type {
                        "chi" | "pon" | "daiminkan" => {
                            let kind = match ev_type {
                                "chi" => MeldKindCompact::Chi,
                                "pon" => MeldKindCompact::Pon,
                                _ => MeldKindCompact::Daiminkan,
                            };
                            let target =
                                self.parse_seat(&mjai["target"], "open meld missing target")?;
                            // In `arena_rules::events::capture`, `phys` has `consume_tiles` first and `called_tile` last!
                            let called_tid = *phys.last().ok_or("open meld missing called tid")?;
                            let consumed = &phys[..phys.len() - 1];
                            for &ct in consumed {
                                if let Some(p) = self.tracked_hands[actor as usize]
                                    .iter()
                                    .position(|&x| x == ct)
                                {
                                    self.tracked_hands[actor as usize].remove(p);
                                }
                            }
                            let mp = MeldPack32::pack_physical(
                                kind,
                                actor,
                                self.num_players,
                                Some(target),
                                Some(called_tid),
                                consumed,
                                &self.rule,
                                step_idx,
                            )?;
                            self.tracked_melds[actor as usize].push(mp);
                            (mp, called_tid)
                        }
                        "ankan" => {
                            for &ct in &phys {
                                if let Some(p) = self.tracked_hands[actor as usize]
                                    .iter()
                                    .position(|&x| x == ct)
                                {
                                    self.tracked_hands[actor as usize].remove(p);
                                }
                            }
                            let first = *phys.first().ok_or("ankan missing tiles")?;
                            let mp = MeldPack32::pack_physical(
                                MeldKindCompact::Ankan,
                                actor,
                                self.num_players,
                                None,
                                None,
                                &phys,
                                &self.rule,
                                step_idx,
                            )?;
                            self.tracked_melds[actor as usize].push(mp);
                            (mp, first)
                        }
                        _ => {
                            // Kakan: upgrade matching Pon in `tracked_melds[actor]`
                            let added_tid = *phys.last().ok_or("kakan missing added tid")?;
                            if let Some(p) = self.tracked_hands[actor as usize]
                                .iter()
                                .position(|&x| x == added_tid)
                            {
                                self.tracked_hands[actor as usize].remove(p);
                            }
                            let pon_pos = self.tracked_melds[actor as usize]
                                .iter()
                                .position(|m| {
                                    m.kind() == MeldKindCompact::Pon
                                        && m.base_tile34() == (added_tid >> 2)
                                })
                                .ok_or("kakan could not find prior Pon in tracked_melds")?;
                            let upgraded = self.tracked_melds[actor as usize][pon_pos]
                                .upgrade_pon_to_kakan(added_tid, &self.rule, step_idx)?;
                            self.tracked_melds[actor as usize][pon_pos] = upgraded;
                            (upgraded, added_tid)
                        }
                    };
                    self.push_word(EventWord32::meld(actor, primary_tid, mp))?;
                }
                "hora" => {
                    let winner = self.parse_seat(&mjai["actor"], "hora missing actor")?;
                    let target = if mjai["target"].is_null() {
                        winner
                    } else {
                        self.parse_seat(&mjai["target"], "hora invalid target")?
                    };
                    let (matched_idx, win_res) = hand_results
                        .iter()
                        .enumerate()
                        .skip(win_cursor)
                        .find(|(_, r)| {
                            r["type"] == "win" && r["winnerSeat"].as_u64() == Some(winner as u64)
                        })
                        .ok_or("frame handResults missing win entry for hora")?;
                    win_cursor = matched_idx + 1;

                    let win_tid = win_res["winningTileId"]
                        .as_u64()
                        .or_else(|| phys.first().map(|&x| x as u64))
                        .ok_or("win missing winningTileId")?
                        as u8;

                    let mut closed_counts = [0u8; 34];
                    if let Some(c_arr) = win_res["concealedIds"].as_array() {
                        for v in c_arr {
                            if let Some(id) = v.as_u64() {
                                let t34 = ((id as u8) >> 2) as usize;
                                if t34 < 34 {
                                    closed_counts[t34] += 1;
                                }
                            }
                        }
                    }
                    if ((win_tid >> 2) as usize) < 34 {
                        closed_counts[(win_tid >> 2) as usize] += 1;
                    }
                    let decomp = pack_winning_decomp(
                        &closed_counts,
                        &self.tracked_melds[winner as usize],
                        win_tid >> 2,
                    );

                    let sc = &win_res["score"];
                    let yaku_ids: Vec<u32> = sc["yakuIds"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_u64().map(|n| n as u32))
                                .collect()
                        })
                        .unwrap_or_default();
                    let yaku_mask = YakuMask64::from_yaku_ids(&yaku_ids);
                    let yakuman_mult: u8 = sc["yakuUnits"]
                        .as_array()
                        .map(|arr| arr.iter().filter_map(|v| v.as_u64().map(|n| n as u8)).sum())
                        .unwrap_or(0);
                    let pao_seat = sc["paoSeat"].as_u64().map_or(0xFF, |n| n as u8);
                    let bonus = &sc["bonusCounts"];
                    let mut ura_tids = [0xFFu8; 5];
                    if let Some(u_arr) = win_res["uraIds"].as_array() {
                        for (i, u) in u_arr.iter().take(5).enumerate() {
                            if let Some(id) = u.as_u64() {
                                ura_tids[i] = id as u8;
                            }
                        }
                    }
                    let mut deltas = [0i32; 4];
                    if let Some(d_arr) = win_res["deltas"].as_array() {
                        for (i, d) in d_arr.iter().take(4).enumerate() {
                            deltas[i] = d.as_i64().unwrap_or(0) as i32;
                        }
                    }

                    let sw = SettlementWin {
                        winner,
                        target,
                        pao_seat,
                        han: sc["han"].as_u64().unwrap_or(0) as u8,
                        fu: sc["fu"].as_u64().unwrap_or(0) as u8,
                        yakuman_mult,
                        dora_count: bonus["dora"].as_u64().unwrap_or(0) as u8,
                        aka_count: bonus["aka"].as_u64().unwrap_or(0) as u8,
                        ura_count: bonus["ura"].as_u64().unwrap_or(0) as u8,
                        kita_count: bonus["kita"].as_u64().unwrap_or(0) as u8,
                        win_tid,
                        ura_tids,
                        yaku_mask,
                        decomp,
                        deltas,
                    };
                    let st_idx = self.push_settlement(KyokuSettlement::Win(sw))?;
                    self.push_word(EventWord32::hora(winner, win_tid, st_idx))?;
                }
                "ryukyoku" => {
                    let reason = DrawReason::from_mjai_reason(mjai["reason"].as_str());
                    let draw_res = hand_results.iter().find(|r| r["type"] == "draw");
                    let mut tenpai_mask = 0u8;
                    if let Some(dr) = draw_res
                        && let Some(revs) = dr["reveals"].as_array()
                    {
                        for rev in revs {
                            if let Some(s) = rev["seat"].as_u64()
                                && s < self.num_players as u64
                            {
                                tenpai_mask |= 1u8 << (s as u8);
                            }
                        }
                    } else if let Some(tm_arr) = mjai["tehais"].as_array() {
                        for (s, hand) in tm_arr.iter().take(self.num_players as usize).enumerate() {
                            if hand
                                .as_array()
                                .is_some_and(|a| a.first().and_then(Value::as_str) != Some("?"))
                            {
                                tenpai_mask |= 1u8 << (s as u8);
                            }
                        }
                    }

                    let mut deltas = [0i32; 4];
                    if let Some(d_arr) = mjai["deltas"].as_array() {
                        for (i, d) in d_arr.iter().take(4).enumerate() {
                            deltas[i] = d.as_i64().unwrap_or(0) as i32;
                        }
                    }
                    let mut nagashi_mask = 0u8;
                    if reason == DrawReason::NagashiMangan {
                        for (s, &d) in deltas.iter().enumerate().take(self.num_players as usize) {
                            if d > 0 {
                                nagashi_mask |= 1u8 << s;
                            }
                        }
                        let _ = ID_NAGASHI_MANGAN;
                    }
                    let sd = SettlementDraw {
                        reason,
                        tenpai_mask,
                        nagashi_mask,
                        deltas,
                    };
                    let st_idx = self.push_settlement(KyokuSettlement::Draw(sd))?;
                    self.push_word(EventWord32::ryukyoku(st_idx, reason))?;
                }
                _ => {}
            }
        }

        if frame["phase"] == "match-ended"
            && let Some(mr) = frame["matchResult"].as_object()
        {
            let mut sc = [0i32; 4];
            let mut rk = [0u8; 4];
            if let Some(s_arr) = mr.get("scores").and_then(Value::as_array) {
                for (i, v) in s_arr.iter().take(4).enumerate() {
                    sc[i] = v.as_i64().unwrap_or(0) as i32;
                }
            }
            if let Some(r_arr) = mr.get("ranks").and_then(Value::as_array) {
                for (i, v) in r_arr.iter().take(4).enumerate() {
                    rk[i] = v.as_u64().unwrap_or(0) as u8;
                }
            }
            self.completed_scores = Some(sc);
            self.completed_ranks = Some(rk);
        }

        Ok(())
    }

    fn start_kyoku_from_frame(
        &mut self,
        frame: &Value,
        cut_opening: Option<([u8; 2], u8, u8)>,
    ) -> Result<(), String> {
        let round = &frame["round"];
        let round_wind = round["roundWind"].as_u64().unwrap_or(0) as u8;
        let dealer_u64 = round["dealerSeat"].as_u64().unwrap_or(0);
        if dealer_u64 >= self.num_players as u64 {
            return Err(format!(
                "invalid dealerSeat {dealer_u64} for {} players",
                self.num_players
            ));
        }
        let dealer = dealer_u64 as u8;
        let hand_number = round["handNumber"]
            .as_u64()
            .unwrap_or((dealer + 1) as u64)
            .saturating_sub(1) as u8;
        let honba = round["honba"].as_u64().unwrap_or(0) as u16;
        let riichi_sticks = round["riichiSticks"].as_u64().unwrap_or(0) as u16;

        let expected_wall = if self.num_players == 3 { 108 } else { 136 };
        let wall_tids: Vec<u8> = frame["wall"]["initialOrder"]
            .as_array()
            .ok_or("frame wall.initialOrder missing")?
            .iter()
            .map(|v| {
                v.as_u64()
                    .filter(|&n| n < 136)
                    .map(|n| n as u8)
                    .ok_or_else(|| "invalid wall tid".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;
        if wall_tids.len() != expected_wall {
            return Err(format!(
                "frame wall.initialOrder length {} != expected {expected_wall}",
                wall_tids.len()
            ));
        }

        // Read start_scores from the `start_kyoku` event in `frame["events"]` if present, else `players[].score`
        let mut start_scores = [0i32; 4];
        let sk_scores = frame["events"].as_array().and_then(|evs| {
            evs.iter()
                .find(|e| e["mjai"]["type"] == "start_kyoku")
                .and_then(|e| e["mjai"]["scores"].as_array())
        });
        if let Some(s_arr) = sk_scores {
            for (i, v) in s_arr.iter().take(4).enumerate() {
                start_scores[i] = v.as_i64().unwrap_or(0) as i32;
            }
        } else if let Some(p_arr) = frame["players"].as_array() {
            for (i, p) in p_arr.iter().take(4).enumerate() {
                start_scores[i] = p["score"].as_i64().unwrap_or(0) as i32;
            }
        }

        // Initial dora indicators: exclude any `dora` events already bundled into this frame,
        // and cap to 3 matching the fixed `KyokuKeyframe::init_dora_tids: [u8; 3]` header field.
        let fresh_dora_events = frame["events"].as_array().map_or(0, |evs| {
            evs.iter().filter(|e| e["mjai"]["type"] == "dora").count()
        });
        let init_dora_tids: Vec<u8> = frame["wall"]["visibleIndicatorIds"]
            .as_array()
            .map(|arr| {
                let init_count = arr
                    .len()
                    .saturating_sub(fresh_dora_events)
                    .max(usize::from(!arr.is_empty()))
                    .min(3);
                arr.iter()
                    .take(init_count)
                    .filter_map(|v| v.as_u64().filter(|&n| n < 136).map(|n| n as u8))
                    .collect()
            })
            .unwrap_or_default();

        // Reset tracked hands from `deal_haipai_from_wall` so initial `tsumo` in `frame["events"]` adds the 14th tile cleanly
        let mut wall_arr = [0xFFu8; 136];
        wall_arr[..wall_tids.len()].copy_from_slice(&wall_tids);
        self.tracked_hands =
            super::format::deal_haipai_from_wall(&wall_arr, self.num_players, dealer);
        for m in &mut self.tracked_melds {
            m.clear();
        }
        self.pending_kita = None;

        let (cut_dice, cut_side, cut_stack_from_right) = cut_opening.unwrap_or(([0, 0], 0, 0));

        self.kyokus.push(BkrKyoku {
            round_wind,
            hand_number,
            dealer,
            honba,
            riichi_sticks,
            cut_dice,
            cut_side,
            cut_stack_from_right,
            init_dora_tids,
            start_scores,
            wall_tids,
            flags: 0,
            events: Vec::with_capacity(96),
            settlements: Vec::with_capacity(2),
        });
        Ok(())
    }

    fn maybe_record_pass_meta(
        &mut self,
        before_frame: &Value,
        before_menus: Option<&[Value]>,
        inputs: &[CommittedSeatInput],
    ) -> Result<(), String> {
        if before_frame["responseWindow"].as_bool() != Some(true) {
            return Ok(());
        }
        let (discarder, discard_tid) = if let Some(ld) = before_frame["lastDiscard"].as_object() {
            (
                ld.get("seat").and_then(Value::as_u64).unwrap_or(0) as u8,
                ld.get("tileId").and_then(Value::as_u64).unwrap_or(0xFF) as u8,
            )
        } else if let Some(pk) = before_frame["pendingKita"].as_object() {
            (
                pk.get("seat").and_then(Value::as_u64).unwrap_or(0) as u8,
                pk.get("tileId").and_then(Value::as_u64).unwrap_or(0xFF) as u8,
            )
        } else if let Some(pk) = before_frame["pendingKan"].as_object() {
            (
                pk.get("seat").and_then(Value::as_u64).unwrap_or(0) as u8,
                pk.get("tileId").and_then(Value::as_u64).unwrap_or(0xFF) as u8,
            )
        } else {
            return Ok(());
        };

        let mut passed_ron = 0u8;
        let mut passed_meld = 0u8;
        let mut max_dt_ms = 0u32;

        for inp in inputs {
            if inp.seat >= self.num_players {
                continue;
            }
            if inp.candidate_kind == "Pass" {
                max_dt_ms = max_dt_ms.max(inp.dt_ms);
                let mut had_ron = false;
                let mut had_meld = false;
                if let Some(menus) = before_menus
                    && let Some(menu) = menus.get(inp.seat as usize).and_then(Value::as_array)
                {
                    for cand in menu {
                        match cand["kind"].as_str().unwrap_or("") {
                            "Ron" => had_ron = true,
                            "Chi" | "Pon" | "KanOpen" => had_meld = true,
                            _ => {}
                        }
                    }
                }
                if had_ron {
                    passed_ron |= 1u8 << inp.seat;
                }
                if had_meld || (!had_ron && before_menus.is_none()) {
                    passed_meld |= 1u8 << inp.seat;
                }
            }
        }

        if passed_ron != 0 || passed_meld != 0 {
            let dt_10ms = (max_dt_ms.saturating_add(5) / 10).min(1023) as u16;
            self.push_word(EventWord32::call_pass_meta(
                discarder,
                discard_tid,
                passed_ron,
                passed_meld,
                dt_10ms,
            ))?;
        }
        Ok(())
    }

    #[inline]
    fn parse_seat(&self, val: &Value, err_msg: &str) -> Result<u8, String> {
        let s = val.as_u64().ok_or_else(|| err_msg.to_owned())?;
        if s >= self.num_players as u64 {
            return Err(format!(
                "seat {s} out of range for {} players",
                self.num_players
            ));
        }
        Ok(s as u8)
    }

    #[inline]
    fn find_seat_timing(inputs: &[CommittedSeatInput], seat: u8) -> (u32, u8) {
        inputs
            .iter()
            .find(|i| i.seat == seat)
            .map_or((0, 0), |i| (i.dt_ms, i.input_source))
    }

    #[inline]
    fn current_event_len(&self) -> usize {
        self.kyokus.last().map_or(0, |k| k.events.len())
    }

    fn push_word(&mut self, word: EventWord32) -> Result<(), String> {
        let k = self
            .kyokus
            .last_mut()
            .ok_or("cannot push event before start_kyoku")?;
        k.events.push(word);
        Ok(())
    }

    fn push_settlement(&mut self, st: KyokuSettlement) -> Result<u8, String> {
        let k = self
            .kyokus
            .last_mut()
            .ok_or("cannot push settlement before start_kyoku")?;
        let idx = u8::try_from(k.settlements.len()).map_err(|_| "settlement count overflow")?;
        k.settlements.push(st);
        Ok(idx)
    }

    /// Seal and build the final `BkrDocument` (automatically populates `sidecar` if `config.include_sidecar` is `true`).
    pub fn finish(self, ended_at_ms: i64) -> Result<BkrDocument, String> {
        let (status, final_scores, final_ranks) =
            if let (Some(sc), Some(rk)) = (self.completed_scores, self.completed_ranks) {
                (BkrStatus::Completed, sc, rk)
            } else {
                (BkrStatus::Aborted, [0; 4], [0; 4])
            };

        let mut doc = BkrDocument {
            game_mode: self.game_mode,
            status,
            config: self.config,
            started_at_ms: self.started_at_ms,
            ended_at_ms,
            seed: self.seed,
            seat_dice: self.seat_dice,
            rule: self.rule,
            metadata: self.metadata,
            kyokus: self.kyokus,
            final_scores,
            final_ranks,
            sidecar: Vec::new(),
        };
        if doc.config.include_sidecar {
            doc.sidecar = doc.materialize_sidecar_frames(doc.config.sidecar_preserves_aka)?;
        }
        Ok(doc)
    }

    /// Snapshot an in-progress or completed `BkrDocument` without consuming the recorder.
    pub fn snapshot_document(&self, ended_at_ms: i64) -> Result<BkrDocument, String> {
        let (status, final_scores, final_ranks) =
            if let (Some(sc), Some(rk)) = (self.completed_scores, self.completed_ranks) {
                (BkrStatus::Completed, sc, rk)
            } else {
                (BkrStatus::Aborted, [0; 4], [0; 4])
            };

        let mut doc = BkrDocument {
            game_mode: self.game_mode,
            status,
            config: self.config,
            started_at_ms: self.started_at_ms,
            ended_at_ms,
            seed: self.seed,
            seat_dice: self.seat_dice,
            rule: self.rule,
            metadata: self.metadata.clone(),
            kyokus: self.kyokus.clone(),
            final_scores,
            final_ranks,
            sidecar: Vec::new(),
        };
        if doc.config.include_sidecar {
            doc.sidecar = doc.materialize_sidecar_frames(doc.config.sidecar_preserves_aka)?;
        }
        Ok(doc)
    }
}
