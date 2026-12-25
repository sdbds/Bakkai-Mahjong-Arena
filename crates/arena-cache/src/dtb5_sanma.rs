//! Bit-exact `CompactV5-Sanma` (`DTB5S` wire format) binary encoder & in-memory exporters.
//!
//! Packs `HEADER_V5_SANMA` (`208 B`) + `STYLE_PRIOR_SANMA` (`128 B`) + `events-v3-sanma` opcodes
//! (`0x0C..=0x0E` Kita, `0x10..=0x12` KitaDeclared) + sparse `var_blob` (`7 B` cmask, `58` shape slots,
//! `116` win slots) directly from validated `PublicObservationSanma` + `ReaderLabelsSanma`.

use crate::dtb4::f32_to_f16_bits;
use crate::features_v6_sanma::meld_primary_face_sanma;
use crate::labels::Split;
use crate::observation::{DecisionPhase, RiichiState};
use crate::sanma_obs::{MeldKindSanma, PublicEventSanma, PublicObservationSanma};
use crate::sanma_schema::{
    COMPACT_V5_SANMA_PACKET_SCHEMA, COMPACT_V5_SANMA_PACKET_SCHEMA_V3, DEFAULT_SANMA_FORMAT_TAG,
    EVENT_SCHEMA_SANMA_V3, FEATURE_SCHEMA_SANMA_V6, FEATURE_SCHEMA_SANMA_V62,
    HEADER_V5_SANMA_BYTES, OPP_COUNT_3P, SANMA27_COUNT, SANMA29_COUNT, STYLE_PRIOR_SANMA_BYTES,
    STYLE_SCHEMA_SANMA_V2, STYLE_SCHEMA_SANMA_V3,
};
use crate::schema::{CacheError, Result};
use crate::style_tally::{OPP_HIST_SANMA_ACTIVE_DIM, StyleTallySanma, pack_opp_hist_sanma32};
use arena_rules::reader_teacher::{
    FU_BUCKETS, LABEL_SCHEMA_SANMA_V1, ReaderLabelsSanma, SHAPE_NAMES, TEACHER_VERSION_SANMA,
    TEACHER_VERSION_SANMA_V12, YAKU_NAMES,
};
use serde_json::json;
use std::io::Write;

/// One validated Sanma training/calibration/test row ready for `DTB5S` serialization.
#[derive(Clone, Debug)]
pub struct SanmaTrainingRow {
    pub decision_id: String,
    pub group: String,
    pub split: Split,
    pub inverse_probability: f32,
    pub cheap_eligible: bool,
    pub ron_eligible: bool,
    pub observation: PublicObservationSanma,
    pub features: crate::features_v6_sanma::DefenseFeaturesV6Sanma,
    /// Optional V6.2 full 6-input features (`global_ctx[48]`, `opp_ctx[2,48]`, no `prefix`).
    pub features_v62: Option<crate::features_v6_sanma::DefenseFeaturesV62Sanma>,
    /// Ground-truth concealed counts `[2, 27]` (`0..=4`).
    pub count_target: [[u8; SANMA27_COUNT]; OPP_COUNT_3P],
    /// Ground-truth legal ron per candidate × opponent (`[K][2]`).
    pub ron_target: Vec<[bool; OPP_COUNT_3P]>,
    /// Ground-truth per-opponent `ReaderLabelsSanma` (`len == 2`).
    pub reader_labels: [ReaderLabelsSanma; OPP_COUNT_3P],
    /// Prior-kyoku causal opponent style tallies (before active kyoku started).
    pub prior_tallies: Option<[StyleTallySanma; OPP_COUNT_3P]>,
}

/// Encode one `PublicEventSanma` into `defense-public-events-v3-sanma` opcodes:
/// - `0x00..=0x02` (1B): `Draw { actor }`
/// - `0x04..=0x06` (1B): `RiichiDeclared { actor }`
/// - `0x08..=0x0A` (1B): `RiichiEstablished { actor }`
/// - `0x0C..=0x0E` (1B): `Kita { actor }`
/// - `0x10..=0x12` (1B): `KitaDeclared { actor }`
/// - `0x40..=0x5C` (1B): `Dora { face29 }`
/// - `0x80..=0xBF` (2B): `Discard` (`b0 = 0x80 | (actor<<3) | (origin<<1) | decl_riichi`, `b1 = face29`)
/// - `0xC0..=0xFF` (`2 + nt` B): `Meld` / `KanDeclared` (`b0 = 0xC0 | (actor<<4) | (is_kan<<3) | meld_kind`, `b1 = (src<<4) | nt`, `payload[0..nt] = face29`)
#[inline]
pub fn encode_event_v5_sanma(event: &PublicEventSanma, out: &mut Vec<u8>) -> Result<()> {
    match event {
        PublicEventSanma::Draw { actor } => out.push(actor.raw()),
        PublicEventSanma::RiichiDeclared { actor } => out.push(0x04 | actor.raw()),
        PublicEventSanma::RiichiEstablished { actor } => out.push(0x08 | actor.raw()),
        PublicEventSanma::Kita { actor } => out.push(0x0C | actor.raw()),
        PublicEventSanma::KitaDeclared { actor } => out.push(0x10 | actor.raw()),
        PublicEventSanma::Dora { face } => out.push(0x40 | face.raw()),
        PublicEventSanma::Discard {
            actor,
            face,
            origin,
            declares_riichi,
        } => {
            let b0 = 0x80
                | (actor.raw() << 3)
                | ((origin.index() as u8) << 1)
                | u8::from(*declares_riichi);
            out.push(b0);
            out.push(face.raw());
        }
        PublicEventSanma::Meld { actor, meld } | PublicEventSanma::KanDeclared { actor, meld } => {
            let is_kan = matches!(event, PublicEventSanma::KanDeclared { .. });
            let nt = meld.tiles.len();
            if nt > 15 {
                return Err(CacheError("Sanma meld exceeds 15 tiles".into()));
            }
            let mut tile_list = [0u8; 16];
            for (i, &f) in meld.tiles.iter().enumerate() {
                tile_list[i] = f.raw();
            }
            tile_list[..nt].sort_unstable();
            let primary = meld_primary_face_sanma(meld);
            if let Some(pf) = primary {
                let pfi = pf.raw();
                let pos = tile_list[..nt]
                    .iter()
                    .position(|&x| x == pfi)
                    .ok_or_else(|| CacheError("Sanma meld primary face missing".into()))?;
                if meld.kind == MeldKindSanma::AddedKan {
                    tile_list[pos..nt].rotate_left(1);
                } else {
                    tile_list[..=pos].rotate_right(1);
                }
            }
            let b0 =
                0xC0 | (actor.raw() << 4) | (u8::from(is_kan) << 3) | (meld.kind.index() as u8);
            let src = meld.source.map(|s| s.raw()).unwrap_or(4);
            let b1 = (src << 4) | (nt as u8);
            out.push(b0);
            out.push(b1);
            out.extend_from_slice(&tile_list[..nt]);
        }
    }
    Ok(())
}

pub fn encode_header_v5_sanma(row: &SanmaTrainingRow) -> Result<[u8; HEADER_V5_SANMA_BYTES]> {
    encode_header_v5_sanma_versioned(row, false)
}

pub fn encode_header_v5_sanma_versioned(
    row: &SanmaTrainingRow,
    v62: bool,
) -> Result<[u8; HEADER_V5_SANMA_BYTES]> {
    let obs = &row.observation;
    let feat = &row.features;
    let g = &feat.global_ctx;
    let mut h = [0u8; HEADER_V5_SANMA_BYTES];

    let phase_code: u8 = match obs.phase {
        DecisionPhase::AfterDraw => 0,
        DecisionPhase::AfterCall => 1,
        DecisionPhase::CallResponse => 2,
    };
    let ron_present = row.ron_eligible && !row.observation.candidates.is_empty();
    let flags: u8 = u8::from(!obs.history_complete)
        | (u8::from(ron_present) << 1)
        | (u8::from(feat.unknown_red[0]) << 2)
        | (u8::from(feat.unknown_red[1]) << 3)
        | (u8::from(obs.domain_is_alt) << 4)
        | (u8::from(obs.rule_tsumo_zon) << 5)
        | ((phase_code & 0x3) << 6);
    h[0] = flags;

    let self_rank = (0..3u16).find(|&r| g[32 + r as usize] > 0.5).unwrap_or(0);
    let round_info: u16 = u16::from(obs.round_wind & 0x3)
        | (u16::from((obs.kyoku.saturating_sub(1)) & 0x3) << 2)
        | (u16::from(obs.dealer.raw() & 0x3) << 4)
        | (u16::from(obs.live_wall_remaining.min(55) & 0x3F) << 6)
        | (u16::from(g[9] > 0.5) << 12)
        | ((self_rank & 0x3) << 13)
        | (u16::from(obs.rule_honba_200) << 15);
    h[1..3].copy_from_slice(&round_info.to_le_bytes());

    h[3] = obs.honba.min(10);
    h[4] = obs.riichi_sticks.min(10);
    h[5..7].copy_from_slice(&f32_to_f16_bits(g[12]).to_le_bytes());

    let mut own_r5 = [false; 2];
    let mut own_cnt = [0u8; SANMA27_COUNT];
    for &f in &obs.own_hand {
        own_cnt[f.tile_type().index()] += 1;
        if let Some(su) = f.red_suit() {
            own_r5[su] = true;
        }
    }
    let self_riichi: u8 = match obs.seats[0].riichi {
        RiichiState::None => 0,
        RiichiState::Pending => 1,
        RiichiState::Established => 2,
    };
    let self_is_open = obs.seats[0].melds.iter().any(|m| m.kind.is_open());
    h[7] = u8::from(own_r5[0])
        | (u8::from(own_r5[1]) << 1)
        | ((self_riichi & 0x3) << 2)
        | (u8::from(self_is_open) << 4)
        | (u8::from(obs.rule_kita_ron_allowed) << 5)
        | (u8::from(g[38] > 0.5) << 6)
        | (u8::from(g[39] > 0.5) << 7);

    for oi in 0..OPP_COUNT_3P {
        let seat = &obs.seats[oi + 1];
        let oc = &feat.opp_ctx[oi];
        let rl = &row.reader_labels[oi];
        let opp_r: u8 = match seat.riichi {
            RiichiState::None => 0,
            RiichiState::Pending => 1,
            RiichiState::Established => 2,
        };
        let opp_rank: u8 = (0..3u8).find(|&r| oc[18 + r as usize] > 0.5).unwrap_or(0);
        let valid = rl.shanten_valid;
        let tenpai = valid && rl.shanten == 0 && rl.waits.iter().any(|&w| w);
        h[8 + oi] = (opp_r & 0x3)
            | ((opp_rank & 0x3) << 2)
            | (u8::from(valid) << 4)
            | (u8::from(tenpai) << 5)
            | (u8::from(oc[27] > 0.5) << 6);
        h[10 + oi] = if valid { rl.shanten.min(8) } else { 0 };
    }

    h[12..16].copy_from_slice(&row.inverse_probability.to_le_bytes());

    // Pack 27 × 3 = 81 bits LE into bytes 16..27 (11 bytes)
    let mut bit_pos = 0usize;
    for &c in &own_cnt {
        let v = c.min(4);
        for b in 0..3 {
            if ((v >> b) & 1) != 0 {
                h[16 + (bit_pos >> 3)] |= 1u8 << (bit_pos & 7);
            }
            bit_pos += 1;
        }
    }

    h[27..29].copy_from_slice(&f32_to_f16_bits(g[31]).to_le_bytes());

    // Pack opp_score_block [2, 9] fp16 -> 36 bytes at @29..65
    let score_cols = [15usize, 16, 17, 21, 22, 23, 24, 25, 26];
    let mut off = 29usize;
    for oi in 0..OPP_COUNT_3P {
        for &col in &score_cols {
            h[off..off + 2].copy_from_slice(&f32_to_f16_bits(feat.opp_ctx[oi][col]).to_le_bytes());
            off += 2;
        }
    }
    debug_assert_eq!(off, 65);

    h[65] = obs.completed_hands.unwrap_or(255);
    // @66..70 reserved zero

    // Pack opp_hist_packed [2, 32] fp16 -> 128 bytes at @70..198
    let mut hoff = 70usize;
    for oi in 0..OPP_COUNT_3P {
        let active32 = pack_opp_hist_sanma32(&feat.opp_hist[oi]);
        for &val in &active32 {
            h[hoff..hoff + 2].copy_from_slice(&f32_to_f16_bits(val).to_le_bytes());
            hoff += 2;
        }
    }
    debug_assert_eq!(hoff, 198);
    if v62 {
        // @198..204: viewer-relative exact scores / 100 as 3 × i16 LE
        for s in 0..3 {
            let sc =
                (obs.seats[s].score / 100).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            h[198 + s * 2..200 + s * 2].copy_from_slice(&sc.to_le_bytes());
        }
        // @204: (actor_rel & 0x3) | (1 << 2: has_v62_scores) | (1 << 3: is_v62_schema)
        h[204] = (obs.actor.raw() & 0x3) | (1 << 2) | (1 << 3);
        // @205..208 remain zero
    }
    Ok(h)
}

pub fn encode_style_prior_sanma(
    prior: Option<&[StyleTallySanma; OPP_COUNT_3P]>,
) -> [u8; STYLE_PRIOR_SANMA_BYTES] {
    encode_style_prior_sanma_versioned(prior, false, 0)
}

pub fn encode_style_prior_sanma_versioned(
    prior: Option<&[StyleTallySanma; OPP_COUNT_3P]>,
    v62: bool,
    completed_hands: u32,
) -> [u8; STYLE_PRIOR_SANMA_BYTES] {
    let mut out = [0u8; STYLE_PRIOR_SANMA_BYTES];
    let Some(tallies) = prior else {
        return out;
    };
    let mut off = 0usize;
    for t in tallies {
        let row = if v62 {
            t.to_opp_hist_row_v3(completed_hands)
        } else {
            t.to_opp_hist_row()
        };
        let active32 = pack_opp_hist_sanma32(&row);
        for &v in &active32 {
            out[off..off + 2].copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            off += 2;
        }
    }
    debug_assert_eq!(off, STYLE_PRIOR_SANMA_BYTES);
    out
}

pub fn encode_var_blob_sanma(row: &SanmaTrainingRow, out: &mut Vec<u8>) -> Result<()> {
    let cands = &row.observation.candidates;
    if cands.len() > 64 {
        return Err(CacheError("Sanma candidate width > 64".into()));
    }
    out.push(cands.len() as u8);
    for c in cands {
        out.push(c.compact_code());
    }

    // 2. Ron positives (flat index = cand_idx * 2 + oi)
    let mut ron_pos = Vec::new();
    for (ci, r) in row.ron_target.iter().enumerate() {
        for (oi, &is_ron) in r.iter().enumerate() {
            if is_ron {
                ron_pos.push((ci * OPP_COUNT_3P + oi) as u8);
            }
        }
    }
    out.push(ron_pos.len() as u8);
    out.extend_from_slice(&ron_pos);

    // 3. Concealed counts [2, 27] -> 54-bit mask (7 bytes) + 2-bit (count-1) packed values
    let mut cmask = [0u8; 7];
    let mut cvals = Vec::with_capacity(28);
    for oi in 0..OPP_COUNT_3P {
        for t in 0..SANMA27_COUNT {
            let cnt = row.count_target[oi][t];
            if cnt > 0 {
                let flat = oi * SANMA27_COUNT + t;
                cmask[flat >> 3] |= 1u8 << (flat & 7);
                cvals.push((cnt.min(4) - 1) & 0x3);
            }
        }
    }
    out.extend_from_slice(&cmask);
    let n_cbytes = (cvals.len() * 2).div_ceil(8);
    let start_cb = out.len();
    out.resize(start_cb + n_cbytes, 0);
    for (i, &v) in cvals.iter().enumerate() {
        let bp = i * 2;
        out[start_cb + (bp >> 3)] |= v << (bp & 7);
    }

    // 4. Structural waits [2, 27] (flat 0..53)
    let mut waits = Vec::new();
    for oi in 0..OPP_COUNT_3P {
        if !row.reader_labels[oi].shanten_valid {
            continue;
        }
        for (t, &w) in row.reader_labels[oi].waits.iter().enumerate() {
            if w {
                waits.push((oi * SANMA27_COUNT + t) as u8);
            }
        }
    }
    out.push(waits.len() as u8);
    out.extend_from_slice(&waits);

    // 5. Wait shapes [2, 29, 7] -> (slot_58: u8, mask_7b: u8)
    let mut shapes = Vec::new();
    for oi in 0..OPP_COUNT_3P {
        let rl = &row.reader_labels[oi];
        if !rl.shanten_valid {
            continue;
        }
        for f29 in 0..SANMA29_COUNT {
            if rl.shape_valid[f29 * 7] {
                let mut mask = 0u8;
                for sh in 0..7 {
                    if rl.shape_target[f29 * 7 + sh] {
                        mask |= 1u8 << sh;
                    }
                }
                shapes.push(((oi * SANMA29_COUNT + f29) as u8, mask));
            }
        }
    }
    out.push(shapes.len() as u8);
    for (slot, mask) in shapes {
        out.push(slot);
        out.push(mask);
    }

    // 6. Legal wins [2, 29, 2] -> 7-byte records: [ws (0..115), han (1..=13), 5B (35b yaku + 3b fu)]
    let mut wins: Vec<[u8; 7]> = Vec::new();
    for oi in 0..OPP_COUNT_3P {
        let rl = &row.reader_labels[oi];
        if !rl.shanten_valid {
            continue;
        }
        for f29 in 0..SANMA29_COUNT {
            for method in 0..2 {
                let idx = f29 * 2 + method;
                if !rl.base_win_target[idx] {
                    continue;
                }
                let ws = (oi * (SANMA29_COUNT * 2) + idx) as u8;
                let han_u8 = if rl.yakuman_target[idx] > 0 {
                    13u8
                } else {
                    (rl.han_target[idx].round() as u8).clamp(1, 13)
                };
                let mut ymask: u64 = 0;
                for y in 0..35 {
                    if rl.yaku_target[idx * 35 + y] {
                        ymask |= 1u64 << y;
                    }
                }
                let fu_code: u8 = if rl.fu_valid[idx] {
                    rl.fu_target[idx].min(6)
                } else {
                    7
                };
                let mut rec = [0u8; 7];
                rec[0] = ws;
                rec[1] = han_u8;
                let ybytes = ymask.to_le_bytes();
                rec[2..7].copy_from_slice(&ybytes[0..5]);
                rec[6] = (rec[6] & 0x1F) | ((fu_code & 0x7) << 5);
                wins.push(rec);
            }
        }
    }
    out.push(wins.len() as u8);
    for rec in wins {
        out.extend_from_slice(&rec);
    }
    Ok(())
}

/// Write a `DTB5` (`CompactV5-Sanma`) streaming packet directly to `writer` (V6.1 `schema_version=2`).
pub fn write_compact_v5_sanma_packet<W: Write>(
    writer: &mut W,
    rows: &[SanmaTrainingRow],
    window: usize,
    split: Split,
    format_tag: &str,
) -> Result<()> {
    write_compact_v5_sanma_packet_versioned(writer, rows, window, split, format_tag, 2)
}

/// Write a `DTB5` (`CompactV5-Sanma`) streaming packet for `schema_version=2` (V6.1) or `3` (V6.2).
pub fn write_compact_v5_sanma_packet_versioned<W: Write>(
    writer: &mut W,
    rows: &[SanmaTrainingRow],
    window: usize,
    split: Split,
    format_tag: &str,
    schema_version: u8,
) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let v62 = schema_version >= 3;
    let n = rows.len();
    let mut headers_raw = Vec::with_capacity(n * HEADER_V5_SANMA_BYTES);
    let mut prior_raw = Vec::with_capacity(n * STYLE_PRIOR_SANMA_BYTES);
    let mut var_offs = Vec::with_capacity(n + 1);
    let mut ev_offs = Vec::with_capacity(n + 1);
    let mut var_data = Vec::with_capacity(n * 96);
    let mut ev_data = Vec::with_capacity(n * 128);
    let mut decision_ids = Vec::with_capacity(n);
    let mut groups = Vec::with_capacity(n);
    let mut cheap_flags = Vec::with_capacity(n);
    let mut ron_flags = Vec::with_capacity(n);

    var_offs.push(0u32);
    ev_offs.push(0u32);

    for row in rows {
        let h = encode_header_v5_sanma_versioned(row, v62)?;
        headers_raw.extend_from_slice(&h);
        let ch = u32::from(row.observation.completed_hands.unwrap_or(0));
        let sp = encode_style_prior_sanma_versioned(row.prior_tallies.as_ref(), v62, ch);
        prior_raw.extend_from_slice(&sp);

        encode_var_blob_sanma(row, &mut var_data)?;
        var_offs
            .push(u32::try_from(var_data.len()).map_err(|_| CacheError("var_data > 4GB".into()))?);

        // Always encode the full public event prefix so DTB5 replay preserves initial dora,
        // early discards, melds, and kita counts without silent prefix truncation.
        for ev in &row.observation.events {
            encode_event_v5_sanma(ev, &mut ev_data)?;
        }
        ev_offs.push(u32::try_from(ev_data.len()).map_err(|_| CacheError("ev_data > 4GB".into()))?);

        decision_ids.push(row.decision_id.as_str());
        groups.push(row.group.as_str());
        cheap_flags.push(row.cheap_eligible);
        ron_flags.push(row.ron_eligible);
    }

    let packet_schema = if v62 {
        COMPACT_V5_SANMA_PACKET_SCHEMA_V3
    } else {
        COMPACT_V5_SANMA_PACKET_SCHEMA
    };
    let feature_schema = if v62 {
        FEATURE_SCHEMA_SANMA_V62
    } else {
        FEATURE_SCHEMA_SANMA_V6
    };
    let teacher_version = if v62 {
        TEACHER_VERSION_SANMA_V12
    } else {
        TEACHER_VERSION_SANMA
    };
    let style_schema = if v62 {
        STYLE_SCHEMA_SANMA_V3
    } else {
        STYLE_SCHEMA_SANMA_V2
    };

    let meta = json!({
        "packet_schema": packet_schema,
        "format_tag": if format_tag.is_empty() { DEFAULT_SANMA_FORMAT_TAG } else { format_tag },
        "feature_schema": feature_schema,
        "event_encoding": EVENT_SCHEMA_SANMA_V3,
        "label_schema": LABEL_SCHEMA_SANMA_V1,
        "teacher_version": teacher_version,
        "mode": "sanma",
        "split": split,
        "rows": n,
        "window": window,
        "tile_count": SANMA27_COUNT,
        "face_count": SANMA29_COUNT,
        "opp_count": OPP_COUNT_3P,
        "header_bytes": HEADER_V5_SANMA_BYTES,
        "style_prior_bytes": STYLE_PRIOR_SANMA_BYTES,
        "opp_hist_active_dim": OPP_HIST_SANMA_ACTIVE_DIM,
        "style_schema": style_schema,
        "reader_axes": {
            "yaku": YAKU_NAMES.as_slice(),
            "shape": SHAPE_NAMES.as_slice(),
            "fu": FU_BUCKETS.as_slice(),
        },
        "decision_ids": decision_ids,
        "groups": groups,
        "cheap_eligible": cheap_flags,
        "ron_eligible": ron_flags,
        "var_bytes": var_data.len(),
        "ev_bytes": ev_data.len(),
    });
    let meta_bytes = serde_json::to_vec(&meta).map_err(|e| CacheError(e.to_string()))?;
    let meta_len = u32::try_from(meta_bytes.len()).map_err(|_| CacheError("meta > 4GB".into()))?;

    let write_err = |e: std::io::Error| CacheError(format!("DTB5 write error: {e}"));
    writer.write_all(b"DTB5").map_err(write_err)?;
    writer
        .write_all(&meta_len.to_le_bytes())
        .map_err(write_err)?;
    writer.write_all(&meta_bytes).map_err(write_err)?;
    writer.write_all(&headers_raw).map_err(write_err)?;
    writer.write_all(&prior_raw).map_err(write_err)?;
    for &o in &var_offs {
        writer.write_all(&o.to_le_bytes()).map_err(write_err)?;
    }
    for &o in &ev_offs {
        writer.write_all(&o.to_le_bytes()).map_err(write_err)?;
    }
    writer.write_all(&var_data).map_err(write_err)?;
    writer.write_all(&ev_data).map_err(write_err)?;
    Ok(())
}
