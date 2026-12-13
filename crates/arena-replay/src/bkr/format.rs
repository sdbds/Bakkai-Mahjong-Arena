//! Wire format definitions for `BKR1` (`.bkr`):
//! - `BkrHeader` (`128 B`)
//! - `KyokuKeyframe` (`256 B` = `4 × 64 B` cache-line aligned)
//! - `EventWord32` (`4 B` fixed `u32` aligned instruction word)
//! - `SettlementWin` (`64 B`) & `SettlementDraw` (`32 B`)
//! - `SidecarFrame` (`384 B` = `6 × 64 B` aligned training/seek snapshot)
//! - `BkrFooterSeal` (`64 B` SHA-256 tamper-evident seal)

use arena_lut::rule::GameRule;
use arena_rules::bitpack::{
    DecompPack32, MeldPack32, YakuMask64, pack_game_rule, unpack_game_rule,
};
pub use arena_rules::bitpack::{DrawReason, EventOpcode, EventWord32};
use arena_rules::mahjax_lut::{SUIT_SIZE, encode34};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const BKR_MAGIC: [u8; 4] = *b"BKR1";
pub const BKR_FOOTER_MAGIC: [u8; 4] = *b"BKRE";
pub const BKR_VERSION_MAJOR: u8 = 1;
pub const BKR_VERSION_MINOR: u8 = 0;
/// BKR 1.1 fixes inline Kakan, nine-terminals and multi-Ron frames. Compact files stay 1.0.
pub const BKR_SIDECAR_VERSION_MINOR: u8 = 1;

pub const BKR_HEADER_BYTES: usize = 128;
pub const KYOKU_KEYFRAME_BYTES: usize = 256;
pub const SETTLEMENT_WIN_BYTES: usize = 64;
pub const SETTLEMENT_DRAW_BYTES: usize = 32;
pub const SIDECAR_FRAME_BYTES: usize = 384;
pub const BKR_FOOTER_BYTES: usize = 64;

/// Recorder flag bit 0: `CallPassMeta` (`Opcode = 13`) words are recorded on skipped call windows.
pub const FLAG_RECORD_PASS_META: u8 = 1 << 0;
/// Recorder flag bit 1: `SidecarFrame` (`384 B/frame`) section is appended before footer.
pub const FLAG_HAS_SIDECAR: u8 = 1 << 1;
/// Recorder flag bit 2: UTF-8 canonical JSON metadata block is present after header.
pub const FLAG_HAS_METADATA: u8 = 1 << 2;
/// Recorder flag bit 3: Table presentation variant (`0` = standard `"riichi"`, `1` = `"saki"`).
pub const FLAG_SAKI_TABLE: u8 = 1 << 3;
/// Recorder flag bit 6: Inline `SidecarFrame` action IDs were encoded with `preserve_aka = true`
/// (uses bit 6 so bits 4..=5 remain reserved for `BkrStatus`).
pub const FLAG_SIDECAR_PRESERVE_AKA: u8 = 1 << 6;

/// Kyoku flag bit 0: Unseen wall tail was reconstructed from an external partial replay (MJAI/Tenhou).
pub const KYOKU_FLAG_RECONSTRUCTED_WALL: u8 = 1 << 0;

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

/// Deterministic IEEE 802.3 CRC-32 used for per-kyoku integrity checks.
#[inline]
pub fn crc32_ieee_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    crc
}

pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    !crc32_ieee_update(0xFFFF_FFFFu32, bytes)
}

pub fn crc32_ieee_pair(a: &[u8], b: &[u8]) -> u32 {
    let crc = crc32_ieee_update(0xFFFF_FFFFu32, a);
    !crc32_ieee_update(crc, b)
}

/// Compute the 32-byte canonical SHA-256 rule hash over `(num_players, pack_game_rule(rule))`.
pub fn binary_rule_hash(num_players: u8, rule: &GameRule) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"bakkai.bkr.rule.v1:");
    hasher.update([num_players]);
    hasher.update(pack_game_rule(rule));
    hasher.finalize().into()
}

/// Match completion state stored in `.bkr` header and verified via `BkrFooterSeal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub enum BkrStatus {
    Completed = 0,
    Aborted = 1,
    Recording = 2,
}

impl BkrStatus {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v & 0x3 {
            0 => Self::Completed,
            2 => Self::Recording,
            _ => Self::Aborted,
        }
    }
}

/// Configurable switches for `.bkr` recording and conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BkrRecorderConfig {
    /// Emit `CallPassMeta` (`Opcode = 13`) words when players pass legal call/ron windows.
    /// Recommended: `false` for high-volume AI self-play, `true` for human matches / imitation learning.
    pub record_pass_meta: bool,
    /// Append the 8-byte aligned `SidecarFrame` (`384 B/frame`) checkpoint/training table at the tail of `.bkr`.
    pub include_sidecar: bool,
    /// Mark table presentation variant as `SakiStage` (`true`) vs standard `Riichi` (`false`).
    pub saki_table_variant: bool,
    /// Whether embedded `SidecarFrame` action IDs distinguish red-5 (`preserve_aka = true`).
    #[serde(default)]
    pub sidecar_preserves_aka: bool,
}

impl Default for BkrRecorderConfig {
    fn default() -> Self {
        Self::compact_selfplay()
    }
}

impl BkrRecorderConfig {
    /// Minimal storage footprint (`~5.5 KB` / hanchan): no pass-meta words, no inline sidecar.
    pub const fn compact_selfplay() -> Self {
        Self {
            record_pass_meta: false,
            include_sidecar: false,
            saki_table_variant: false,
            sidecar_preserves_aka: false,
        }
    }

    /// Full human match telemetry (`CallPassMeta` enabled for missed-call / style modeling).
    pub const fn human_match() -> Self {
        Self {
            record_pass_meta: true,
            include_sidecar: false,
            saki_table_variant: false,
            sidecar_preserves_aka: false,
        }
    }

    /// Zero-replay GPU/mmap training bundle (`CallPassMeta` + inline `384 B` `SidecarFrame` table).
    pub const fn training_bundle() -> Self {
        Self {
            record_pass_meta: true,
            include_sidecar: true,
            saki_table_variant: false,
            sidecar_preserves_aka: false,
        }
    }
}

/// Fixed `128-byte` `.bkr` file header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BkrHeader {
    pub version_major: u8,
    pub version_minor: u8,
    /// `0`=4P-single, `1`=4P-east, `2`=4P-south, `3`=3P-single, `4`=3P-east, `5`=3P-south.
    pub game_mode: u8,
    pub flags: u8,
    pub status: BkrStatus,
    pub started_at_ms: i64,
    pub ended_at_ms: i64,
    pub seed: u64,
    pub rule: GameRule,
    pub rule_hash: [u8; 32],
    pub kyoku_count: u16,
    pub seat_dice: [u8; 2],
    pub metadata_offset: u32,
    pub metadata_len: u32,
    pub kyoku_table_offset: u32,
    pub sidecar_offset: u32,
    pub sidecar_frame_count: u32,
}

impl BkrHeader {
    #[inline]
    pub const fn num_players(&self) -> u8 {
        if self.game_mode >= 3 { 3 } else { 4 }
    }

    #[inline]
    pub const fn record_pass_meta(&self) -> bool {
        (self.flags & FLAG_RECORD_PASS_META) != 0
    }

    #[inline]
    pub const fn has_sidecar(&self) -> bool {
        (self.flags & FLAG_HAS_SIDECAR) != 0
    }

    #[inline]
    pub const fn saki_table_variant(&self) -> bool {
        (self.flags & FLAG_SAKI_TABLE) != 0
    }

    #[inline]
    pub const fn sidecar_preserves_aka(&self) -> bool {
        (self.flags & FLAG_SIDECAR_PRESERVE_AKA) != 0
    }

    pub fn to_bytes(&self) -> [u8; BKR_HEADER_BYTES] {
        let mut buf = [0u8; BKR_HEADER_BYTES];
        buf[0..4].copy_from_slice(&BKR_MAGIC);
        buf[4] = self.version_major;
        buf[5] = self.version_minor;
        buf[6] = self.game_mode;
        buf[7] = (self.flags & 0xCF) | (((self.status as u8) & 0x3) << 4);
        buf[8..16].copy_from_slice(&self.started_at_ms.to_le_bytes());
        buf[16..24].copy_from_slice(&self.ended_at_ms.to_le_bytes());
        buf[24..32].copy_from_slice(&self.seed.to_le_bytes());
        buf[32..72].copy_from_slice(&pack_game_rule(&self.rule));
        buf[72..104].copy_from_slice(&self.rule_hash);
        buf[104..106].copy_from_slice(&self.kyoku_count.to_le_bytes());
        buf[106..108].copy_from_slice(&self.seat_dice);
        buf[108..112].copy_from_slice(&self.metadata_offset.to_le_bytes());
        buf[112..116].copy_from_slice(&self.metadata_len.to_le_bytes());
        buf[116..120].copy_from_slice(&self.kyoku_table_offset.to_le_bytes());
        buf[120..124].copy_from_slice(&self.sidecar_offset.to_le_bytes());
        buf[124..128].copy_from_slice(&self.sidecar_frame_count.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; BKR_HEADER_BYTES]) -> Result<Self, String> {
        if buf[0..4] != BKR_MAGIC {
            return Err("invalid BKR1 magic header".into());
        }
        let version_major = buf[4];
        let version_minor = buf[5];
        if version_major != BKR_VERSION_MAJOR {
            return Err(format!("unsupported BKR major version: {version_major}"));
        }
        let game_mode = buf[6];
        if game_mode > 5 {
            return Err(format!("invalid BKR game_mode: {game_mode}"));
        }
        let raw_flags = buf[7];
        let flags = raw_flags & 0xCF;
        let status = BkrStatus::from_u8((raw_flags >> 4) & 0x3);
        let i64_at = |o: usize| -> i64 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&buf[o..o + 8]);
            i64::from_le_bytes(b)
        };
        let u64_at = |o: usize| -> u64 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&buf[o..o + 8]);
            u64::from_le_bytes(b)
        };
        let u32_at =
            |o: usize| -> u32 { u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]) };

        let mut rule_bytes = [0u8; 40];
        rule_bytes.copy_from_slice(&buf[32..72]);
        let rule = unpack_game_rule(&rule_bytes).map_err(str::to_owned)?;
        let mut rule_hash = [0u8; 32];
        rule_hash.copy_from_slice(&buf[72..104]);
        let np = if game_mode >= 3 { 3 } else { 4 };
        let expected_hash = binary_rule_hash(np, &rule);
        if rule_hash != expected_hash {
            return Err("BKR header rule_hash mismatch".into());
        }

        Ok(Self {
            version_major,
            version_minor,
            game_mode,
            flags,
            status,
            started_at_ms: i64_at(8),
            ended_at_ms: i64_at(16),
            seed: u64_at(24),
            rule,
            rule_hash,
            kyoku_count: u16::from_le_bytes([buf[104], buf[105]]),
            seat_dice: [buf[106], buf[107]],
            metadata_offset: u32_at(108),
            metadata_len: u32_at(112),
            kyoku_table_offset: u32_at(116),
            sidecar_offset: u32_at(120),
            sidecar_frame_count: u32_at(124),
        })
    }
}

/// Deal initial 13-tile hands from `wall_tids` (`initial_order`) using `riichienv-core`'s exact
/// `3 × 4 + 1` deal rotation starting at `dealer`.
pub fn deal_haipai_from_wall(wall_tids: &[u8; 136], num_players: u8, dealer: u8) -> [Vec<u8>; 4] {
    let np = num_players as usize;
    let mut hands: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::with_capacity(13));
    let mut cursor = 0usize;
    for _ in 0..3 {
        for idx in 0..np {
            let p = (idx + dealer as usize) % np;
            for _ in 0..4 {
                hands[p].push(wall_tids[cursor]);
                cursor += 1;
            }
        }
    }
    for idx in 0..np {
        let p = (idx + dealer as usize) % np;
        hands[p].push(wall_tids[cursor]);
        cursor += 1;
    }
    for hand in hands.iter_mut().take(np) {
        hand.sort_unstable();
    }
    hands
}

/// Compute `init_hands_base5` (`[[u32; 4]; 4]`) and `init_aka_bits` (`u64`: 16 bits per seat) from sorted haipai.
pub fn compute_haipai_base5_and_aka(
    hands: &[Vec<u8>; 4],
    num_players: u8,
    rule: &GameRule,
) -> ([[u32; 4]; 4], u64) {
    let mut base5 = [[0u32, 0u32, 0u32, SUIT_SIZE as u32]; 4];
    let mut aka_bits = 0u64;
    for seat in 0..(num_players as usize) {
        let mut counts = [0u8; 34];
        for &tid in &hands[seat] {
            let t34 = (tid >> 2) as usize;
            if t34 < 34 {
                counts[t34] += 1;
            }
            if rule.is_aka_tile(tid) {
                let s = t34 / 9;
                let copy = (tid & 3) as u64;
                if s < 3 {
                    // 4 bits per suit (`0..3` copy flags) within seat's 16-bit slice
                    let bit_idx = seat * 16 + s * 4 + (copy as usize);
                    aka_bits |= 1u64 << bit_idx;
                }
            }
        }
        base5[seat] = encode34(&counts);
    }
    (base5, aka_bits)
}

/// Fixed `256-byte` (`4 × 64 B` cache-line aligned) kyoku keyframe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KyokuKeyframe {
    pub round_wind: u8,
    pub hand_number: u8,
    pub dealer: u8,
    pub wall_len: u8,
    pub honba: u16,
    pub riichi_sticks: u16,
    pub cut_dice: [u8; 2],
    pub cut_side: u8,
    pub cut_stack_from_right: u8,
    pub init_dora_count: u8,
    pub init_dora_tids: [u8; 3],
    pub start_scores: [i32; 4],
    pub init_hands_base5: [[u32; 4]; 4],
    pub init_aka_bits: u64,
    #[serde(with = "wall_array_serde")]
    pub wall_tids: [u8; 136],
    pub event_offset: u32,
    pub event_count: u16,
    pub settlement_offset: u32,
    pub settlement_count: u8,
    pub flags: u8,
    pub kyoku_crc32: u32,
}

mod wall_array_serde {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(arr: &[u8; 136], serializer: S) -> Result<S::Ok, S::Error> {
        arr.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[u8; 136], D::Error> {
        let vec = Vec::<u8>::deserialize(deserializer)?;
        if vec.len() != 136 {
            return Err(serde::de::Error::custom("wall_tids must have 136 bytes"));
        }
        let mut out = [0xFFu8; 136];
        out.copy_from_slice(&vec);
        Ok(out)
    }
}

impl KyokuKeyframe {
    pub fn to_bytes(&self) -> [u8; KYOKU_KEYFRAME_BYTES] {
        let mut buf = [0u8; KYOKU_KEYFRAME_BYTES];
        buf[0] = self.round_wind;
        buf[1] = self.hand_number;
        buf[2] = self.dealer;
        buf[3] = self.wall_len;
        buf[4..6].copy_from_slice(&self.honba.to_le_bytes());
        buf[6..8].copy_from_slice(&self.riichi_sticks.to_le_bytes());
        buf[8..10].copy_from_slice(&self.cut_dice);
        buf[10] = self.cut_side;
        buf[11] = self.cut_stack_from_right;
        buf[12] = self.init_dora_count;
        buf[13..16].copy_from_slice(&self.init_dora_tids);
        for (i, &sc) in self.start_scores.iter().enumerate() {
            let o = 16 + i * 4;
            buf[o..o + 4].copy_from_slice(&sc.to_le_bytes());
        }
        for seat in 0..4 {
            for g in 0..4 {
                let o = 32 + (seat * 4 + g) * 4;
                buf[o..o + 4].copy_from_slice(&self.init_hands_base5[seat][g].to_le_bytes());
            }
        }
        buf[96..104].copy_from_slice(&self.init_aka_bits.to_le_bytes());
        buf[104..240].copy_from_slice(&self.wall_tids);
        buf[240..244].copy_from_slice(&self.event_offset.to_le_bytes());
        buf[244..246].copy_from_slice(&self.event_count.to_le_bytes());
        buf[246..250].copy_from_slice(&self.settlement_offset.to_le_bytes());
        buf[250] = self.settlement_count;
        buf[251] = self.flags;
        buf[252..256].copy_from_slice(&self.kyoku_crc32.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; KYOKU_KEYFRAME_BYTES]) -> Result<Self, String> {
        let wall_len = buf[3];
        if wall_len != 108 && wall_len != 136 {
            return Err(format!("invalid KyokuKeyframe wall_len: {wall_len}"));
        }
        let max_players = if wall_len == 108 { 3 } else { 4 };
        if buf[2] >= max_players {
            return Err(format!("invalid KyokuKeyframe dealer: {}", buf[2]));
        }
        let i32_at = |o: usize| i32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let u32_at = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let mut init_hands_base5 = [[0u32; 4]; 4];
        for (seat, row) in init_hands_base5.iter_mut().enumerate() {
            for (g, cell) in row.iter_mut().enumerate() {
                *cell = u32_at(32 + (seat * 4 + g) * 4);
            }
        }
        let mut aka_b = [0u8; 8];
        aka_b.copy_from_slice(&buf[96..104]);
        let mut wall_tids = [0xFFu8; 136];
        wall_tids.copy_from_slice(&buf[104..240]);

        // Verify conserved wall inventory
        let mut seen = [false; 136];
        for &tid in &wall_tids[..wall_len as usize] {
            if tid >= 136 || (wall_len == 108 && (4..32).contains(&tid)) || seen[tid as usize] {
                return Err("KyokuKeyframe wall_tids inventory is not conserved".into());
            }
            seen[tid as usize] = true;
        }

        let init_dora_count = buf[12];
        if init_dora_count > 3 {
            return Err(format!(
                "invalid KyokuKeyframe init_dora_count: {init_dora_count}"
            ));
        }
        let init_dora_tids = [buf[13], buf[14], buf[15]];
        for (i, &dtid) in init_dora_tids.iter().enumerate() {
            if i < init_dora_count as usize {
                if dtid >= 136 || (wall_len == 108 && (4..32).contains(&dtid)) {
                    return Err(format!("invalid KyokuKeyframe init_dora_tid: {dtid}"));
                }
            } else if dtid >= 136 && dtid != 0xFF {
                return Err(format!(
                    "invalid KyokuKeyframe unused init_dora_tid: {dtid}"
                ));
            }
        }

        Ok(Self {
            round_wind: buf[0],
            hand_number: buf[1],
            dealer: buf[2],
            wall_len,
            honba: u16::from_le_bytes([buf[4], buf[5]]),
            riichi_sticks: u16::from_le_bytes([buf[6], buf[7]]),
            cut_dice: [buf[8], buf[9]],
            cut_side: buf[10],
            cut_stack_from_right: buf[11],
            init_dora_count,
            init_dora_tids,
            start_scores: [i32_at(16), i32_at(20), i32_at(24), i32_at(28)],
            init_hands_base5,
            init_aka_bits: u64::from_le_bytes(aka_b),
            wall_tids,
            event_offset: u32_at(240),
            event_count: u16::from_le_bytes([buf[244], buf[245]]),
            settlement_offset: u32_at(246),
            settlement_count: buf[250],
            flags: buf[251],
            kyoku_crc32: u32_at(252),
        })
    }
}

/// Fixed `64-byte` winning settlement record (`tag = 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettlementWin {
    pub winner: u8,
    /// Equals `winner` on Tsumo; discarder/kanner seat on Ron/Chankan.
    pub target: u8,
    /// `0..3` if yakuman pao liability applies, else `0xFF`.
    pub pao_seat: u8,
    pub han: u8,
    pub fu: u8,
    pub yakuman_mult: u8,
    pub dora_count: u8,
    pub aka_count: u8,
    pub ura_count: u8,
    pub kita_count: u8,
    pub win_tid: u8,
    /// Revealed ura-dora indicator `tid`s (`0xFF` for unused slots).
    pub ura_tids: [u8; 5],
    /// `u64` bitmask over `riichienv-core` yaku IDs (`1..=50`).
    pub yaku_mask: YakuMask64,
    /// MahJax-style `u32` suit/honor decomposition words (`[man, pin, sou, honor]`).
    pub decomp: [DecompPack32; 4],
    /// Exact per-seat point delta on this Hora event (includes pot sticks & honba).
    pub deltas: [i32; 4],
}

impl SettlementWin {
    pub fn to_bytes(&self) -> [u8; SETTLEMENT_WIN_BYTES] {
        let mut buf = [0u8; SETTLEMENT_WIN_BYTES];
        buf[0] = 1; // record kind = Win (`64 B`)
        buf[1] = self.winner;
        buf[2] = self.target;
        buf[3] = self.pao_seat;
        buf[4] = self.han;
        buf[5] = self.fu;
        buf[6] = self.yakuman_mult;
        buf[7] = self.dora_count;
        buf[8] = self.aka_count;
        buf[9] = self.ura_count;
        buf[10] = self.kita_count;
        buf[11] = self.win_tid;
        buf[12..17].copy_from_slice(&self.ura_tids);
        // 17..24 reserved zero
        buf[24..32].copy_from_slice(&self.yaku_mask.0.to_le_bytes());
        for i in 0..4 {
            let o = 32 + i * 4;
            buf[o..o + 4].copy_from_slice(&self.decomp[i].0.to_le_bytes());
        }
        for i in 0..4 {
            let o = 48 + i * 4;
            buf[o..o + 4].copy_from_slice(&self.deltas[i].to_le_bytes());
        }
        buf
    }

    pub fn from_bytes(buf: &[u8; SETTLEMENT_WIN_BYTES]) -> Result<Self, String> {
        if buf[0] != 1 {
            return Err(format!("expected SettlementWin tag 1, got {}", buf[0]));
        }
        let mut ym = [0u8; 8];
        ym.copy_from_slice(&buf[24..32]);
        let u32_at = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let i32_at = |o: usize| i32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let winner = buf[1];
        let target = buf[2];
        let pao_seat = buf[3];
        let win_tid = buf[11];
        let ura_tids = [buf[12], buf[13], buf[14], buf[15], buf[16]];
        if winner >= 4 {
            return Err(format!("invalid SettlementWin winner seat: {winner}"));
        }
        if target >= 4 {
            return Err(format!("invalid SettlementWin target seat: {target}"));
        }
        if pao_seat != 0xFF && pao_seat >= 4 {
            return Err(format!("invalid SettlementWin pao_seat: {pao_seat}"));
        }
        if win_tid >= 136 {
            return Err(format!("invalid SettlementWin win_tid: {win_tid}"));
        }
        if let Some(&bad_ura) = ura_tids.iter().find(|&&u| u >= 136 && u != 0xFF) {
            return Err(format!("invalid SettlementWin ura_tid: {bad_ura}"));
        }
        Ok(Self {
            winner,
            target,
            pao_seat,
            han: buf[4],
            fu: buf[5],
            yakuman_mult: buf[6],
            dora_count: buf[7],
            aka_count: buf[8],
            ura_count: buf[9],
            kita_count: buf[10],
            win_tid,
            ura_tids,
            yaku_mask: YakuMask64(u64::from_le_bytes(ym)),
            decomp: [
                DecompPack32(u32_at(32)),
                DecompPack32(u32_at(36)),
                DecompPack32(u32_at(40)),
                DecompPack32(u32_at(44)),
            ],
            deltas: [i32_at(48), i32_at(52), i32_at(56), i32_at(60)],
        })
    }
}

/// Fixed `32-byte` draw settlement record (`tag = 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettlementDraw {
    pub reason: DrawReason,
    /// `4-bit` seat mask of tenpai players (`bit s = 1`).
    pub tenpai_mask: u8,
    /// `4-bit` seat mask of nagashi mangan winners (`bit s = 1`).
    pub nagashi_mask: u8,
    /// Exact ryukyoku event `deltas` (excludes prior `-1000` riichi stick deposits, matching PR #249).
    pub deltas: [i32; 4],
}

impl SettlementDraw {
    pub fn to_bytes(&self) -> [u8; SETTLEMENT_DRAW_BYTES] {
        let mut buf = [0u8; SETTLEMENT_DRAW_BYTES];
        buf[0] = 2; // record kind = Draw (`32 B`)
        buf[1] = self.reason as u8;
        buf[2] = self.tenpai_mask;
        buf[3] = self.nagashi_mask;
        for i in 0..4 {
            let o = 16 + i * 4;
            buf[o..o + 4].copy_from_slice(&self.deltas[i].to_le_bytes());
        }
        buf
    }

    pub fn from_bytes(buf: &[u8; SETTLEMENT_DRAW_BYTES]) -> Result<Self, String> {
        if buf[0] != 2 {
            return Err(format!("expected SettlementDraw tag 2, got {}", buf[0]));
        }
        let i32_at = |o: usize| i32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        Ok(Self {
            reason: DrawReason::from_u8(buf[1]),
            tenpai_mask: buf[2],
            nagashi_mask: buf[3],
            deltas: [i32_at(16), i32_at(20), i32_at(24), i32_at(28)],
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KyokuSettlement {
    Win(SettlementWin),
    Draw(SettlementDraw),
}

/// Fixed `384-byte` (`6 × 64 B`, naturally 8-byte aligned) checkpoint / GPU training frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarFrame {
    pub kyoku_idx: u16,
    pub event_idx: u16,
    pub actor_seat: u8,
    pub turn_count: u8,
    pub live_wall: u8,
    /// `0` = SelfAct (after Tsumo/Chi/Pon), `1` = CallWindow (after opponent Dahai).
    pub phase_kind: u8,
    pub scores: [i32; 4],
    pub hands_base5: [[u32; 4]; 4],
    pub public_unseen_base5: [u32; 4],
    pub melds_packed: [[MeldPack32; 4]; 4],
    pub present_masks64: [u64; 4],
    pub wait_masks64: [u64; 4],
    pub safe_masks64: [u64; 4],
    pub pon_masks64: [u64; 4],
    pub chi_masks64: [u64; 4],
    pub kan_masks64: [u64; 4],
    pub exhausted_mask64: u64,
    pub dora_indicators: [u8; 5],
    pub kita_copy_masks: [u8; 4],
    /// `2 bits` per seat: `0`=none, `1`=declared_pending, `2`=accepted, `3`=accepted+ippatsu.
    pub riichi_state_packed: u8,
    /// Encoded action index (`0..82` / `0..62`, or `0xFF` if checkpoint only).
    pub chosen_action_id: u8,
    pub chosen_tid: u8,
    pub honba: u8,
    pub riichi_sticks: u8,
    pub pass_seats_mask: u8,
    pub reserved: u8,
}

impl SidecarFrame {
    pub fn to_bytes(&self) -> [u8; SIDECAR_FRAME_BYTES] {
        let mut b = [0u8; SIDECAR_FRAME_BYTES];
        b[0..2].copy_from_slice(&self.kyoku_idx.to_le_bytes());
        b[2..4].copy_from_slice(&self.event_idx.to_le_bytes());
        b[4] = self.actor_seat;
        b[5] = self.turn_count;
        b[6] = self.live_wall;
        b[7] = self.phase_kind;

        for i in 0..4 {
            let o = 8 + i * 4;
            b[o..o + 4].copy_from_slice(&self.scores[i].to_le_bytes());
        }
        for s in 0..4 {
            for g in 0..4 {
                let o = 24 + (s * 4 + g) * 4;
                b[o..o + 4].copy_from_slice(&self.hands_base5[s][g].to_le_bytes());
            }
        }
        for g in 0..4 {
            let o = 88 + g * 4;
            b[o..o + 4].copy_from_slice(&self.public_unseen_base5[g].to_le_bytes());
        }
        for s in 0..4 {
            for m in 0..4 {
                let o = 104 + (s * 4 + m) * 4;
                b[o..o + 4].copy_from_slice(&self.melds_packed[s][m].0.to_le_bytes());
            }
        }
        let write_u64x4 = |buf: &mut [u8; SIDECAR_FRAME_BYTES], base: usize, arr: &[u64; 4]| {
            for (i, &val) in arr.iter().enumerate() {
                let o = base + i * 8;
                buf[o..o + 8].copy_from_slice(&val.to_le_bytes());
            }
        };
        write_u64x4(&mut b, 168, &self.present_masks64);
        write_u64x4(&mut b, 200, &self.wait_masks64);
        write_u64x4(&mut b, 232, &self.safe_masks64);
        write_u64x4(&mut b, 264, &self.pon_masks64);
        write_u64x4(&mut b, 296, &self.chi_masks64);
        write_u64x4(&mut b, 328, &self.kan_masks64);
        b[360..368].copy_from_slice(&self.exhausted_mask64.to_le_bytes());
        b[368..373].copy_from_slice(&self.dora_indicators);
        b[373..377].copy_from_slice(&self.kita_copy_masks);
        b[377] = self.riichi_state_packed;
        b[378] = self.chosen_action_id;
        b[379] = self.chosen_tid;
        b[380] = self.honba;
        b[381] = self.riichi_sticks;
        b[382] = self.pass_seats_mask;
        b[383] = self.reserved;
        b
    }

    pub fn from_bytes(b: &[u8; SIDECAR_FRAME_BYTES]) -> Self {
        let i32_at = |o: usize| i32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let u64_at = |o: usize| {
            let mut tmp = [0u8; 8];
            tmp.copy_from_slice(&b[o..o + 8]);
            u64::from_le_bytes(tmp)
        };
        let u64x4 = |o: usize| [u64_at(o), u64_at(o + 8), u64_at(o + 16), u64_at(o + 24)];

        let mut hands_base5 = [[0u32; 4]; 4];
        let mut melds_packed = [[MeldPack32::EMPTY; 4]; 4];
        for s in 0..4 {
            for g in 0..4 {
                hands_base5[s][g] = u32_at(24 + (s * 4 + g) * 4);
                melds_packed[s][g] = MeldPack32(u32_at(104 + (s * 4 + g) * 4));
            }
        }

        Self {
            kyoku_idx: u16::from_le_bytes([b[0], b[1]]),
            event_idx: u16::from_le_bytes([b[2], b[3]]),
            actor_seat: b[4],
            turn_count: b[5],
            live_wall: b[6],
            phase_kind: b[7],
            scores: [i32_at(8), i32_at(12), i32_at(16), i32_at(20)],
            hands_base5,
            public_unseen_base5: [u32_at(88), u32_at(92), u32_at(96), u32_at(100)],
            melds_packed,
            present_masks64: u64x4(168),
            wait_masks64: u64x4(200),
            safe_masks64: u64x4(232),
            pon_masks64: u64x4(264),
            chi_masks64: u64x4(296),
            kan_masks64: u64x4(328),
            exhausted_mask64: u64_at(360),
            dora_indicators: [b[368], b[369], b[370], b[371], b[372]],
            kita_copy_masks: [b[373], b[374], b[375], b[376]],
            riichi_state_packed: b[377],
            chosen_action_id: b[378],
            chosen_tid: b[379],
            honba: b[380],
            riichi_sticks: b[381],
            pass_seats_mask: b[382],
            reserved: b[383],
        }
    }
}

/// Fixed `64-byte` cryptographic footer (`BKRE` + final scores/ranks + SHA-256 seal).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BkrFooterSeal {
    pub final_scores: [i32; 4],
    pub final_ranks: [u8; 4],
    pub total_events: u32,
    pub flags: u32,
    pub sha256_seal: [u8; 32],
}

impl BkrFooterSeal {
    pub fn write_prefix32(&self) -> [u8; 32] {
        let mut p = [0u8; 32];
        p[0..4].copy_from_slice(&BKR_FOOTER_MAGIC);
        for i in 0..4 {
            let o = 4 + i * 4;
            p[o..o + 4].copy_from_slice(&self.final_scores[i].to_le_bytes());
        }
        p[20..24].copy_from_slice(&self.final_ranks);
        p[24..28].copy_from_slice(&self.total_events.to_le_bytes());
        p[28..32].copy_from_slice(&self.flags.to_le_bytes());
        p
    }

    pub fn to_bytes(&self) -> [u8; BKR_FOOTER_BYTES] {
        let mut buf = [0u8; BKR_FOOTER_BYTES];
        buf[0..32].copy_from_slice(&self.write_prefix32());
        buf[32..64].copy_from_slice(&self.sha256_seal);
        buf
    }

    pub fn from_bytes(buf: &[u8; BKR_FOOTER_BYTES]) -> Result<Self, String> {
        if buf[0..4] != BKR_FOOTER_MAGIC {
            return Err("missing or invalid BKR footer magic ('BKRE')".into());
        }
        let i32_at = |o: usize| i32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let u32_at = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let mut sha256_seal = [0u8; 32];
        sha256_seal.copy_from_slice(&buf[32..64]);
        Ok(Self {
            final_scores: [i32_at(4), i32_at(8), i32_at(12), i32_at(16)],
            final_ranks: [buf[20], buf[21], buf[22], buf[23]],
            total_events: u32_at(24),
            flags: u32_at(28),
            sha256_seal,
        })
    }
}
