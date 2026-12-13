//! Complete `.bkr` (`BKR1`) document model, aligned binary serializer/deserializer,
//! SHA-256 & CRC-32 verification, O(1) kyoku seeking, and `384 B` `SidecarFrame` generation.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use arena_lut::rule::GameRule;
use flate2::read::MultiGzDecoder;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::format::{
    BKR_FOOTER_BYTES, BKR_HEADER_BYTES, BKR_SIDECAR_VERSION_MINOR, BKR_VERSION_MAJOR,
    BKR_VERSION_MINOR, BkrFooterSeal, BkrHeader, BkrRecorderConfig, BkrStatus, EventOpcode,
    EventWord32, FLAG_HAS_METADATA, FLAG_HAS_SIDECAR, FLAG_RECORD_PASS_META, FLAG_SAKI_TABLE,
    FLAG_SIDECAR_PRESERVE_AKA, KYOKU_KEYFRAME_BYTES, KyokuKeyframe, KyokuSettlement,
    SETTLEMENT_DRAW_BYTES, SETTLEMENT_WIN_BYTES, SIDECAR_FRAME_BYTES, SettlementDraw,
    SettlementWin, SidecarFrame, binary_rule_hash, compute_haipai_base5_and_aka, crc32_ieee_pair,
    deal_haipai_from_wall,
};
use super::state_tracker::{BkrTableState, encode_event_action_id};

/// Maximum decompressed `.bkr` payload size accepted by `read_bkr_file` (64 MiB).
pub const MAX_BKR_BYTES: u64 = 64 * 1024 * 1024;

/// One complete round (kyoku) inside a `BkrDocument`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BkrKyoku {
    pub round_wind: u8,
    pub hand_number: u8,
    pub dealer: u8,
    pub honba: u16,
    pub riichi_sticks: u16,
    pub cut_dice: [u8; 2],
    pub cut_side: u8,
    pub cut_stack_from_right: u8,
    pub init_dora_tids: Vec<u8>,
    pub start_scores: [i32; 4],
    pub wall_tids: Vec<u8>,
    pub flags: u8,
    pub events: Vec<EventWord32>,
    pub settlements: Vec<KyokuSettlement>,
}

impl BkrKyoku {
    pub fn build_keyframe(
        &self,
        num_players: u8,
        rule: &GameRule,
    ) -> Result<KyokuKeyframe, String> {
        let expected_wall = if num_players == 3 { 108 } else { 136 };
        if self.wall_tids.len() != expected_wall {
            return Err(format!(
                "BkrKyoku wall_tids length {} != expected {expected_wall}",
                self.wall_tids.len()
            ));
        }
        let mut wall_arr = [0xFFu8; 136];
        wall_arr[..expected_wall].copy_from_slice(&self.wall_tids);
        let mut seen = [false; 136];
        for &tid in &self.wall_tids {
            if tid >= 136 || (num_players == 3 && (4..32).contains(&tid)) || seen[tid as usize] {
                return Err(format!(
                    "BkrKyoku wall_tids tile {tid} violates conservation"
                ));
            }
            seen[tid as usize] = true;
        }
        if self.events.len() > u16::MAX as usize {
            return Err("BkrKyoku exceeds 65535 events".into());
        }
        if self.settlements.len() > u8::MAX as usize {
            return Err("BkrKyoku exceeds 255 settlements".into());
        }

        let hands = deal_haipai_from_wall(&wall_arr, num_players, self.dealer);
        let (init_hands_base5, init_aka_bits) =
            compute_haipai_base5_and_aka(&hands, num_players, rule);

        let mut init_dora_arr = [0xFFu8; 3];
        let dcnt = self.init_dora_tids.len().min(3);
        for (i, &t) in self.init_dora_tids.iter().take(3).enumerate() {
            init_dora_arr[i] = t;
        }

        Ok(KyokuKeyframe {
            round_wind: self.round_wind,
            hand_number: self.hand_number,
            dealer: self.dealer,
            wall_len: expected_wall as u8,
            honba: self.honba,
            riichi_sticks: self.riichi_sticks,
            cut_dice: self.cut_dice,
            cut_side: self.cut_side,
            cut_stack_from_right: self.cut_stack_from_right,
            init_dora_count: dcnt as u8,
            init_dora_tids: init_dora_arr,
            start_scores: self.start_scores,
            init_hands_base5,
            init_aka_bits,
            wall_tids: wall_arr,
            event_offset: 0,
            event_count: self.events.len() as u16,
            settlement_offset: 0,
            settlement_count: self.settlements.len() as u8,
            flags: self.flags,
            kyoku_crc32: 0,
        })
    }
}

/// Complete decoded `.bkr` (`BKR1`) replay document.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BkrDocument {
    pub game_mode: u8,
    pub status: BkrStatus,
    pub config: BkrRecorderConfig,
    pub started_at_ms: i64,
    pub ended_at_ms: i64,
    pub seed: u64,
    pub seat_dice: [u8; 2],
    pub rule: GameRule,
    pub metadata: Option<Value>,
    pub kyokus: Vec<BkrKyoku>,
    pub final_scores: [i32; 4],
    pub final_ranks: [u8; 4],
    /// Optional inline `384 B` aligned training/checkpoint sidecar frames.
    pub sidecar: Vec<SidecarFrame>,
}

impl BkrDocument {
    #[inline]
    pub const fn num_players(&self) -> u8 {
        if self.game_mode >= 3 { 3 } else { 4 }
    }

    pub fn total_events(&self) -> usize {
        self.kyokus.iter().map(|k| k.events.len()).sum()
    }

    /// Seek to `(kyoku_idx, event_idx)` (`0..=kyoku.events.len()`) in `< 1 µs` using `KyokuKeyframe` + O(1) step loop.
    pub fn seek_state(&self, kyoku_idx: usize, event_idx: usize) -> Result<BkrTableState, String> {
        let kyoku = self
            .kyokus
            .get(kyoku_idx)
            .ok_or_else(|| format!("kyoku_idx {kyoku_idx} out of range"))?;
        if event_idx > kyoku.events.len() {
            return Err(format!(
                "event_idx {event_idx} exceeds kyoku event count {}",
                kyoku.events.len()
            ));
        }
        let np = self.num_players();
        let kf = kyoku.build_keyframe(np, &self.rule)?;
        let mut state = BkrTableState::from_keyframe(np, self.rule, kyoku_idx as u16, &kf);
        for &word in &kyoku.events[..event_idx] {
            state.step_word(word, &kyoku.settlements)?;
        }
        if self.status == BkrStatus::Completed
            && kyoku_idx + 1 == self.kyokus.len()
            && event_idx == kyoku.events.len()
        {
            state.apply_end_game_scores(self.final_scores);
        }
        Ok(state)
    }

    /// Generate all decision-point `SidecarFrame`s across the replay (uses inline `self.sidecar` if present
    /// and its `preserve_aka_actions` encoding matches the requested mode, or reconstructs them
    /// deterministically from `KyokuKeyframe` + `EventWord32`).
    pub fn materialize_sidecar_frames(
        &self,
        preserve_aka_actions: bool,
    ) -> Result<Vec<SidecarFrame>, String> {
        if !self.sidecar.is_empty() && self.config.sidecar_preserves_aka == preserve_aka_actions {
            return Ok(self.sidecar.clone());
        }
        let np = self.num_players();
        let mut frames = Vec::with_capacity(self.total_events() / 2 + 8);

        for (k_idx, kyoku) in self.kyokus.iter().enumerate() {
            let kf = kyoku.build_keyframe(np, &self.rule)?;
            let mut tracker = BkrTableState::from_keyframe(np, self.rule, k_idx as u16, &kf);
            let mut win_window = None;
            let encode_action = |word| {
                encode_event_action_id(
                    word,
                    &kyoku.settlements,
                    np,
                    &self.rule,
                    preserve_aka_actions,
                )
            };

            for (ev_i, &word) in kyoku.events.iter().enumerate() {
                let op = word.opcode();
                match op {
                    EventOpcode::Dahai
                    | EventOpcode::Ankan
                    | EventOpcode::Kakan
                    | EventOpcode::Kita => {
                        frames.push(tracker.snapshot_sidecar(
                            word.actor(),
                            0, // SelfAct
                            encode_action(word),
                            word.tid(),
                            0,
                        ));
                    }
                    EventOpcode::Chi | EventOpcode::Pon | EventOpcode::Daiminkan => {
                        // Skip any intervening TimeExt words when matching preceding CallPassMeta.
                        let pass_mask = kyoku.events[..ev_i]
                            .iter()
                            .rev()
                            .find(|w| w.opcode() != EventOpcode::TimeExt)
                            .filter(|w| w.opcode() == EventOpcode::CallPassMeta)
                            .map_or(0, |w| w.pass_ron_mask() | w.pass_meld_mask());
                        frames.push(tracker.snapshot_sidecar(
                            word.actor(),
                            1, // CallWindow
                            encode_action(word),
                            word.tid(),
                            pass_mask,
                        ));
                    }
                    EventOpcode::Hora => {
                        // All Ron winners in a hand decided on the same pre-settlement prefix.
                        // Keep its event_idx for seeking, but still apply every settlement below.
                        let first = win_window.get_or_insert_with(|| {
                            let s_idx = (word.payload18() & 0xFF) as usize;
                            let is_tsumo = matches!(
                                kyoku.settlements.get(s_idx),
                                Some(KyokuSettlement::Win(w)) if w.winner == w.target
                            );
                            let pass_mask = if is_tsumo {
                                0
                            } else {
                                kyoku.events[..ev_i]
                                    .iter()
                                    .rev()
                                    .find(|w| w.opcode() != EventOpcode::TimeExt)
                                    .filter(|w| w.opcode() == EventOpcode::CallPassMeta)
                                    .map_or(0, |w| w.pass_ron_mask() | w.pass_meld_mask())
                            };
                            tracker.snapshot_sidecar(
                                word.actor(),
                                u8::from(!is_tsumo),
                                encode_action(word),
                                word.tid(),
                                pass_mask,
                            )
                        });
                        frames.push(SidecarFrame {
                            actor_seat: word.actor(),
                            ..*first
                        });
                    }
                    EventOpcode::Ryukyoku => {
                        let act_id = encode_action(word);
                        // Only nine terminals is a player's choice. Draw words have no seat;
                        // the declaring player is the one who just drew.
                        if act_id != 0xFF {
                            frames.push(tracker.snapshot_sidecar(
                                tracker.last_actor,
                                0,
                                act_id,
                                word.tid(),
                                0,
                            ));
                        }
                    }
                    EventOpcode::CallPassMeta => {
                        let pass_mask = word.pass_ron_mask() | word.pass_meld_mask();
                        // Only emit standalone pass frame if the next non-TimeExt word is NOT a call/hora.
                        let next_is_call = kyoku.events[ev_i + 1..]
                            .iter()
                            .find(|nw| nw.opcode() != EventOpcode::TimeExt)
                            .is_some_and(|nw| {
                                matches!(
                                    nw.opcode(),
                                    EventOpcode::Chi
                                        | EventOpcode::Pon
                                        | EventOpcode::Daiminkan
                                        | EventOpcode::Hora
                                )
                            });
                        if !next_is_call && pass_mask != 0 {
                            let first_passer = pass_mask.trailing_zeros() as u8;
                            frames.push(tracker.snapshot_sidecar(
                                first_passer,
                                1,    // CallWindow
                                0xFF, // Pass (`ActionType::Pass` varies by 4P/3P: callers check `pass_seats_mask`)
                                word.tid(),
                                pass_mask,
                            ));
                        }
                    }
                    _ => {}
                }
                tracker.step_word(word, &kyoku.settlements)?;
            }
        }
        Ok(frames)
    }

    /// Encode this `BkrDocument` into a sealed, cache-line aligned `.bkr` byte buffer.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        if self.kyokus.len() > u16::MAX as usize {
            return Err("BkrDocument exceeds 65535 kyokus".into());
        }
        let np = self.num_players();
        let sidecar_frames = if self.config.include_sidecar {
            if !self.sidecar.is_empty() {
                self.sidecar.clone()
            } else {
                self.materialize_sidecar_frames(self.config.sidecar_preserves_aka)?
            }
        } else {
            Vec::new()
        };

        let meta_bytes = match &self.metadata {
            Some(v) if !v.is_null() => Some(
                arena_json::canonical_bytes(v)
                    .map_err(|e| format!("invalid BKR metadata JSON: {e}"))?,
            ),
            _ => None,
        };

        let mut flags = 0u8;
        if self.config.record_pass_meta {
            flags |= FLAG_RECORD_PASS_META;
        }
        if self.config.include_sidecar {
            flags |= FLAG_HAS_SIDECAR;
            if self.config.sidecar_preserves_aka {
                flags |= FLAG_SIDECAR_PRESERVE_AKA;
            }
        }
        if meta_bytes.is_some() {
            flags |= FLAG_HAS_METADATA;
        }
        if self.config.saki_table_variant {
            flags |= FLAG_SAKI_TABLE;
        }

        let mut buf = Vec::with_capacity(
            BKR_HEADER_BYTES
                + self.kyokus.len() * (KYOKU_KEYFRAME_BYTES + 320)
                + sidecar_frames.len() * SIDECAR_FRAME_BYTES
                + BKR_FOOTER_BYTES,
        );
        // Reserve 128-byte header
        buf.resize(BKR_HEADER_BYTES, 0);

        let (metadata_offset, metadata_len) = if let Some(mb) = &meta_bytes {
            let off = buf.len() as u32;
            let len = u32::try_from(mb.len()).map_err(|_| "metadata too large")?;
            buf.extend_from_slice(mb);
            // Pad to 64-byte alignment before KyokuKeyframeTable
            let pad = (64 - (buf.len() % 64)) % 64;
            buf.resize(buf.len() + pad, 0);
            (off, len)
        } else {
            (0, 0)
        };

        let kyoku_table_offset = u32::try_from(buf.len()).map_err(|_| "offset overflow")?;
        let mut keyframes = Vec::with_capacity(self.kyokus.len());
        for kyoku in &self.kyokus {
            keyframes.push(kyoku.build_keyframe(np, &self.rule)?);
        }
        // Reserve N × 256 B keyframe table
        buf.resize(buf.len() + keyframes.len() * KYOKU_KEYFRAME_BYTES, 0);

        // Write contiguous EventWord32 streams (8-byte aligned after all events)
        for (i, kyoku) in self.kyokus.iter().enumerate() {
            keyframes[i].event_offset = u32::try_from(buf.len()).map_err(|_| "offset overflow")?;
            for &w in &kyoku.events {
                buf.extend_from_slice(&w.0.to_le_bytes());
            }
        }
        let ev_pad = (8 - (buf.len() % 8)) % 8;
        buf.resize(buf.len() + ev_pad, 0);

        // Write Settlement records and compute per-kyoku CRC32 over (events_le || settlements_le)
        for (i, kyoku) in self.kyokus.iter().enumerate() {
            keyframes[i].settlement_offset =
                u32::try_from(buf.len()).map_err(|_| "offset overflow")?;
            let st_start = buf.len();
            for st in &kyoku.settlements {
                match st {
                    KyokuSettlement::Win(w) => buf.extend_from_slice(&w.to_bytes()),
                    KyokuSettlement::Draw(d) => buf.extend_from_slice(&d.to_bytes()),
                }
            }
            let st_end = buf.len();
            let ev_start = keyframes[i].event_offset as usize;
            let ev_end = ev_start + (keyframes[i].event_count as usize) * 4;
            keyframes[i].kyoku_crc32 =
                crc32_ieee_pair(&buf[ev_start..ev_end], &buf[st_start..st_end]);
        }

        // Write finalized KyokuKeyframeTable into reserved region
        for (i, kf) in keyframes.iter().enumerate() {
            let off = (kyoku_table_offset as usize) + i * KYOKU_KEYFRAME_BYTES;
            buf[off..off + KYOKU_KEYFRAME_BYTES].copy_from_slice(&kf.to_bytes());
        }

        // Optional 64-byte aligned `SidecarFrame` (`384 B/frame`) section
        let (sidecar_offset, sidecar_frame_count) = if self.config.include_sidecar {
            let pad = (64 - (buf.len() % 64)) % 64;
            buf.resize(buf.len() + pad, 0);
            let off = u32::try_from(buf.len()).map_err(|_| "sidecar offset overflow")?;
            let cnt = u32::try_from(sidecar_frames.len()).map_err(|_| "sidecar count overflow")?;
            for sf in &sidecar_frames {
                buf.extend_from_slice(&sf.to_bytes());
            }
            (off, cnt)
        } else {
            (0, 0)
        };

        let header = BkrHeader {
            version_major: BKR_VERSION_MAJOR,
            version_minor: if self.config.include_sidecar {
                BKR_SIDECAR_VERSION_MINOR
            } else {
                BKR_VERSION_MINOR
            },
            game_mode: self.game_mode,
            flags,
            status: self.status,
            started_at_ms: self.started_at_ms,
            ended_at_ms: self.ended_at_ms,
            seed: self.seed,
            rule: self.rule,
            rule_hash: binary_rule_hash(np, &self.rule),
            kyoku_count: self.kyokus.len() as u16,
            seat_dice: self.seat_dice,
            metadata_offset,
            metadata_len,
            kyoku_table_offset,
            sidecar_offset,
            sidecar_frame_count,
        };
        buf[0..BKR_HEADER_BYTES].copy_from_slice(&header.to_bytes());

        let total_events =
            u32::try_from(self.total_events()).map_err(|_| "event count overflow")?;
        let mut footer = BkrFooterSeal {
            final_scores: self.final_scores,
            final_ranks: self.final_ranks,
            total_events,
            flags: u32::from(self.status == BkrStatus::Completed),
            sha256_seal: [0u8; 32],
        };
        let prefix32 = footer.write_prefix32();
        let mut hasher = Sha256::new();
        hasher.update(&buf);
        hasher.update(prefix32);
        footer.sha256_seal = hasher.finalize().into();
        buf.extend_from_slice(&footer.to_bytes());

        Ok(buf)
    }

    /// Decode and verify a `.bkr` (`BKR1`) binary buffer (verifies SHA-256 footer seal + all kyoku CRC-32s).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < BKR_HEADER_BYTES + BKR_FOOTER_BYTES {
            return Err("BKR buffer shorter than minimum header + footer".into());
        }
        let mut hdr_arr = [0u8; BKR_HEADER_BYTES];
        hdr_arr.copy_from_slice(&bytes[0..BKR_HEADER_BYTES]);
        let header = BkrHeader::from_bytes(&hdr_arr)?;

        let footer_start = bytes.len() - BKR_FOOTER_BYTES;
        let mut ftr_arr = [0u8; BKR_FOOTER_BYTES];
        ftr_arr.copy_from_slice(&bytes[footer_start..]);
        let footer = BkrFooterSeal::from_bytes(&ftr_arr)?;

        // Verify cryptographic SHA-256 seal over `[0 .. footer_start + 32]`
        let expected_seal: [u8; 32] = Sha256::digest(&bytes[..footer_start + 32]).into();
        if footer.sha256_seal != expected_seal {
            return Err("BKR cryptographic SHA-256 seal verification failed".into());
        }

        if header.metadata_offset != 0
            && ((header.metadata_offset as usize) < BKR_HEADER_BYTES
                || (header.metadata_offset as usize) > footer_start)
        {
            return Err("BKR metadata offset out of bounds".into());
        }
        if header.sidecar_offset != 0
            && ((header.sidecar_offset as usize) < BKR_HEADER_BYTES
                || (header.sidecar_offset as usize) > footer_start)
        {
            return Err("BKR sidecar offset out of bounds".into());
        }

        let mut occupied: Vec<(usize, usize)> = Vec::new();
        let metadata = if (header.flags & FLAG_HAS_METADATA) != 0 && header.metadata_len > 0 {
            let m_start = header.metadata_offset as usize;
            let m_end = m_start
                .checked_add(header.metadata_len as usize)
                .ok_or("metadata range overflow")?;
            if m_start < BKR_HEADER_BYTES || m_end > footer_start {
                return Err("BKR metadata range out of bounds".into());
            }
            occupied.push((m_start, m_end));
            Some(arena_json::parse(
                &bytes[m_start..m_end],
                4 * 1024 * 1024,
                32,
            )?)
        } else {
            None
        };

        let kt_start = header.kyoku_table_offset as usize;
        let kt_bytes = (header.kyoku_count as usize)
            .checked_mul(KYOKU_KEYFRAME_BYTES)
            .ok_or("kyoku table overflow")?;
        let kt_end = kt_start
            .checked_add(kt_bytes)
            .ok_or("kyoku table end overflow")?;
        if kt_start < BKR_HEADER_BYTES || kt_end > footer_start {
            return Err("BKR kyoku table out of bounds".into());
        }
        if kt_start < kt_end {
            occupied.push((kt_start, kt_end));
        }

        let np = header.num_players();
        let expected_wall = if np == 3 { 108u8 } else { 136u8 };
        let mut kyokus = Vec::with_capacity(header.kyoku_count as usize);
        let mut sum_events = 0u32;
        let mut prev_ev_end = kt_end;
        let mut prev_st_end = kt_end;

        for k in 0..(header.kyoku_count as usize) {
            let kf_off = kt_start + k * KYOKU_KEYFRAME_BYTES;
            let mut kf_buf = [0u8; KYOKU_KEYFRAME_BYTES];
            kf_buf.copy_from_slice(&bytes[kf_off..kf_off + KYOKU_KEYFRAME_BYTES]);
            let kf = KyokuKeyframe::from_bytes(&kf_buf)?;
            if kf.wall_len != expected_wall {
                return Err(format!(
                    "kyoku {k} wall_len {} != expected {expected_wall} for game_mode {}",
                    kf.wall_len, header.game_mode
                ));
            }
            if kf.dealer >= header.num_players() {
                return Err(format!(
                    "kyoku {k} dealer {} out of range for {} players",
                    kf.dealer,
                    header.num_players()
                ));
            }

            let ev_start = kf.event_offset as usize;
            let ev_bytes_len = (kf.event_count as usize) * 4;
            let ev_end = ev_start
                .checked_add(ev_bytes_len)
                .ok_or("event range overflow")?;
            if ev_start < prev_ev_end || ev_end > footer_start {
                return Err(format!(
                    "kyoku {k} event stream out of bounds or overlapping"
                ));
            }
            prev_ev_end = ev_end;
            if ev_start < ev_end {
                occupied.push((ev_start, ev_end));
            }

            let mut events = Vec::with_capacity(kf.event_count as usize);
            for c in bytes[ev_start..ev_end].chunks_exact(4) {
                events.push(EventWord32(u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            }
            sum_events = sum_events
                .checked_add(kf.event_count as u32)
                .ok_or("BKR total event count overflow")?;

            let mut settlements = Vec::with_capacity(kf.settlement_count as usize);
            let mut cur_st = kf.settlement_offset as usize;
            let st_start = cur_st;
            if st_start < prev_st_end || st_start > footer_start {
                return Err(format!(
                    "kyoku {k} settlement stream out of bounds or overlapping"
                ));
            }
            for _ in 0..(kf.settlement_count as usize) {
                if cur_st >= footer_start {
                    return Err(format!("kyoku {k} settlement out of bounds"));
                }
                match bytes[cur_st] {
                    1 => {
                        if cur_st + SETTLEMENT_WIN_BYTES > footer_start {
                            return Err("SettlementWin truncated".into());
                        }
                        let mut sb = [0u8; SETTLEMENT_WIN_BYTES];
                        sb.copy_from_slice(&bytes[cur_st..cur_st + SETTLEMENT_WIN_BYTES]);
                        let sw = SettlementWin::from_bytes(&sb)?;
                        if sw.winner >= np
                            || sw.target >= np
                            || (sw.pao_seat != 0xFF && sw.pao_seat >= np)
                            || (np == 3 && (4..32).contains(&sw.win_tid))
                            || (np == 3 && sw.ura_tids.iter().any(|u| (4..32).contains(u)))
                        {
                            return Err(format!(
                                "kyoku {k} SettlementWin field out of range for {np} players"
                            ));
                        }
                        settlements.push(KyokuSettlement::Win(sw));
                        cur_st += SETTLEMENT_WIN_BYTES;
                    }
                    2 => {
                        if cur_st + SETTLEMENT_DRAW_BYTES > footer_start {
                            return Err("SettlementDraw truncated".into());
                        }
                        let mut sb = [0u8; SETTLEMENT_DRAW_BYTES];
                        sb.copy_from_slice(&bytes[cur_st..cur_st + SETTLEMENT_DRAW_BYTES]);
                        settlements.push(KyokuSettlement::Draw(SettlementDraw::from_bytes(&sb)?));
                        cur_st += SETTLEMENT_DRAW_BYTES;
                    }
                    other => {
                        return Err(format!("unknown settlement record tag: {other}"));
                    }
                }
            }
            let st_end = cur_st;
            prev_st_end = st_end;
            if st_start < st_end {
                occupied.push((st_start, st_end));
            }

            if crc32_ieee_pair(&bytes[ev_start..ev_end], &bytes[st_start..st_end]) != kf.kyoku_crc32
            {
                return Err(format!("kyoku {k} CRC-32 integrity check failed"));
            }

            let init_dora_tids = kf.init_dora_tids[..kf.init_dora_count as usize].to_vec();
            kyokus.push(BkrKyoku {
                round_wind: kf.round_wind,
                hand_number: kf.hand_number,
                dealer: kf.dealer,
                honba: kf.honba,
                riichi_sticks: kf.riichi_sticks,
                cut_dice: kf.cut_dice,
                cut_side: kf.cut_side,
                cut_stack_from_right: kf.cut_stack_from_right,
                init_dora_tids,
                start_scores: kf.start_scores,
                wall_tids: kf.wall_tids[..kf.wall_len as usize].to_vec(),
                flags: kf.flags,
                events,
                settlements,
            });
        }

        if sum_events != footer.total_events {
            return Err("BKR footer total_events mismatch".into());
        }

        let mut sidecar = Vec::new();
        if header.has_sidecar() && header.sidecar_frame_count > 0 {
            let sc_start = header.sidecar_offset as usize;
            let sc_len = (header.sidecar_frame_count as usize)
                .checked_mul(SIDECAR_FRAME_BYTES)
                .ok_or("sidecar byte length overflow")?;
            let sc_end = sc_start.checked_add(sc_len).ok_or("sidecar end overflow")?;
            if sc_start < BKR_HEADER_BYTES || sc_end > footer_start {
                return Err("BKR sidecar section out of bounds".into());
            }
            occupied.push((sc_start, sc_end));
            if header.version_minor >= BKR_SIDECAR_VERSION_MINOR {
                sidecar.reserve(header.sidecar_frame_count as usize);
                for chunk in bytes[sc_start..sc_end].chunks_exact(SIDECAR_FRAME_BYTES) {
                    let mut fb = [0u8; SIDECAR_FRAME_BYTES];
                    fb.copy_from_slice(chunk);
                    sidecar.push(SidecarFrame::from_bytes(&fb));
                }
            }
        }

        occupied.sort_unstable_by_key(|&(start, _)| start);
        if occupied.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err("BKR binary sections overlap".into());
        }

        let mut doc = Self {
            game_mode: header.game_mode,
            status: header.status,
            config: BkrRecorderConfig {
                record_pass_meta: header.record_pass_meta(),
                include_sidecar: header.has_sidecar(),
                saki_table_variant: header.saki_table_variant(),
                sidecar_preserves_aka: header.sidecar_preserves_aka(),
            },
            started_at_ms: header.started_at_ms,
            ended_at_ms: header.ended_at_ms,
            seed: header.seed,
            seat_dice: header.seat_dice,
            rule: header.rule,
            metadata,
            kyokus,
            final_scores: footer.final_scores,
            final_ranks: footer.final_ranks,
            sidecar,
        };
        if header.has_sidecar() && header.version_minor < BKR_SIDECAR_VERSION_MINOR {
            doc.sidecar = doc.materialize_sidecar_frames(header.sidecar_preserves_aka())?;
        }
        Ok(doc)
    }

    /// Return a copy with `include_sidecar = true` and `sidecar` populated.
    pub fn with_sidecar(&self, preserve_aka_actions: bool) -> Result<Self, String> {
        let mut copy = self.clone();
        copy.config.include_sidecar = true;
        copy.config.sidecar_preserves_aka = preserve_aka_actions;
        copy.sidecar = self.materialize_sidecar_frames(preserve_aka_actions)?;
        Ok(copy)
    }

    /// Return a compact copy with `include_sidecar = false` and `sidecar` cleared.
    pub fn without_sidecar(&self) -> Self {
        let mut copy = self.clone();
        copy.config.include_sidecar = false;
        copy.config.sidecar_preserves_aka = false;
        copy.sidecar.clear();
        copy
    }
}

/// Export raw contiguous `384 * N` bytes of `SidecarFrame`s for zero-copy NumPy / PyTorch / GPU ingestion.
pub fn sidecar_frames_to_raw_bytes(frames: &[SidecarFrame]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(frames.len() * SIDECAR_FRAME_BYTES);
    for f in frames {
        buf.extend_from_slice(&f.to_bytes());
    }
    buf
}

/// Write a sealed `.bkr` file to disk.
pub fn write_bkr_file(path: impl AsRef<Path>, doc: &BkrDocument) -> Result<usize, String> {
    let bytes = doc.to_bytes()?;
    let mut f = File::create(path.as_ref())
        .map_err(|e| format!("create {}: {e}", path.as_ref().display()))?;
    f.write_all(&bytes)
        .map_err(|e| format!("write {}: {e}", path.as_ref().display()))?;
    f.sync_all()
        .map_err(|e| format!("sync {}: {e}", path.as_ref().display()))?;
    Ok(bytes.len())
}

/// Read and verify a binary `.bkr` (or `.bkr.gz`) file (`BKR1`) from disk.
pub fn read_bkr_file(path: impl AsRef<Path>) -> Result<BkrDocument, String> {
    let p = path.as_ref();
    let file = File::open(p).map_err(|e| format!("open {}: {e}", p.display()))?;
    let is_gz = p
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"));
    let mut raw = Vec::new();
    if is_gz {
        MultiGzDecoder::new(file)
            .take(MAX_BKR_BYTES + 1)
            .read_to_end(&mut raw)
            .map_err(|e| format!("decompress {}: {e}", p.display()))?;
    } else {
        file.take(MAX_BKR_BYTES + 1)
            .read_to_end(&mut raw)
            .map_err(|e| format!("read {}: {e}", p.display()))?;
    }
    if raw.len() as u64 > MAX_BKR_BYTES {
        return Err(format!(
            "BKR file {} exceeds maximum size limit ({} bytes)",
            p.display(),
            MAX_BKR_BYTES
        ));
    }
    BkrDocument::from_bytes(&raw)
}
