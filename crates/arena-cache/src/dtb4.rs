//! Bit-exact `CompactV4` (`DTB4` wire format) binary encoder & in-memory exporters.
//!
//! Packs `HEADER_V4` (`214B`) + `STYLE_PRIOR` (`126B`) + `events-v2` opcodes + sparse `var`
//! labels directly from validated Mahjong observations and ground-truth hand outcomes,
//! with zero dependency on any neural network model architecture.

use crate::{
    features_v6::seat_ranks_for_domain,
    labels::{Split, TrainingRow},
    mjai_export::{
        GameSplit, Stats as ReplayStats, export_game_reader_v3,
        export_game_reader_v3_staged_train_k_slice,
    },
    mleague,
    observation::{DecisionPhase, MeldKind as ObsMeldKind, PublicEvent},
    schema::{CacheError, EVENT_SCHEMA_V2, FEATURE_SCHEMA_V6, LABEL_SCHEMA_V3, Result, TileType},
    style_tally::pack_opp_hist_active21,
};
use arena_rules::reader_teacher::{
    FU_BUCKETS, ReaderLabels, SHAPE_NAMES, TEACHER_VERSION_V3, YAKU_NAMES,
};
use serde_json::{Value, json};
use std::io::Write;

pub const COMPACT_V4_PACKET_SCHEMA: &str = "defense-compact-v4-packet-v2";
pub const HEADER_V4_BYTES: usize = 214;
pub const STYLE_PRIOR_BYTES: usize = 126;
pub const DEFAULT_FORMAT_TAG: &str = "compact-v4";

#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00
        };
    }
    let f16_exp = exp - 127 + 15;
    if f16_exp >= 31 {
        return sign | 0x7C00;
    }
    if f16_exp <= 0 {
        if f16_exp < -10 {
            return sign;
        }
        let full_mant = 0x0080_0000u32 | mant;
        let shift = (14 - f16_exp) as u32;
        let q = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let round_up = rem > half || (rem == half && (q & 1) != 0);
        return sign | ((q + u32::from(round_up)) as u16);
    }
    let q = mant >> 13;
    let rem = mant & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0);
    sign | ((((f16_exp as u16) << 10) | (q as u16)) + u16::from(round_up))
}

#[inline]
pub fn encode_event_v4(event: &PublicEvent, out: &mut Vec<u8>) -> Result<()> {
    match event {
        PublicEvent::Draw { actor } => out.push(actor.index() as u8),
        PublicEvent::RiichiDeclared { actor } => out.push(0x04 | (actor.index() as u8)),
        PublicEvent::RiichiEstablished { actor } => out.push(0x08 | (actor.index() as u8)),
        PublicEvent::Dora { face } => out.push(0x40 | (face.index() as u8)),
        PublicEvent::Discard {
            actor,
            face,
            origin,
            declares_riichi,
        } => {
            let b0 = 0x80
                | ((actor.index() as u8) << 3)
                | ((origin.index() as u8) << 1)
                | u8::from(*declares_riichi);
            out.push(b0);
            out.push(face.index() as u8);
        }
        PublicEvent::Meld { actor, meld } | PublicEvent::KanDeclared { actor, meld } => {
            let is_kan = matches!(event, PublicEvent::KanDeclared { .. });
            let nt = meld.tiles.len();
            if nt > 15 {
                return Err(CacheError("meld event exceeds 15 tile entries".into()));
            }
            let mut tile_list = [0u8; 16];
            for (i, &f) in meld.tiles.iter().enumerate() {
                tile_list[i] = f.index() as u8;
            }
            tile_list[..nt].sort_unstable();
            let primary = match meld.kind {
                ObsMeldKind::AddedKan => meld.tiles.last().copied(),
                ObsMeldKind::ClosedKan => None,
                ObsMeldKind::Chi | ObsMeldKind::Pon | ObsMeldKind::OpenKan => meld
                    .called_index
                    .and_then(|ci| meld.tiles.get(usize::from(ci)).copied()),
            };
            if let Some(pf) = primary {
                let pfi = pf.index() as u8;
                let pos = tile_list[..nt]
                    .iter()
                    .position(|&x| x == pfi)
                    .ok_or_else(|| {
                        CacheError("meld primary face not present in meld tiles".into())
                    })?;
                if meld.kind == ObsMeldKind::AddedKan {
                    tile_list[pos..nt].rotate_left(1);
                } else {
                    tile_list[..=pos].rotate_right(1);
                }
            } else if matches!(
                meld.kind,
                ObsMeldKind::Chi | ObsMeldKind::Pon | ObsMeldKind::OpenKan
            ) && nt > 0
            {
                tile_list[0] |= 0x80;
            }
            let src = meld.source.map_or(4, |s| s.index());
            let head0 = 0xC0
                | ((actor.index() as u8) << 4)
                | (u8::from(is_kan) << 3)
                | (meld.kind.index() as u8);
            let head1 = ((src as u8) << 4) | (nt as u8);
            out.push(head0);
            out.push(head1);
            out.extend_from_slice(&tile_list[..nt]);
        }
    }
    Ok(())
}

pub fn check_physical_inventory(value: &Value) -> std::result::Result<(), String> {
    let mut faces = Vec::new();
    for field in ["own_hand", "dora_indicators"] {
        faces.extend(value["observation"][field].as_array().into_iter().flatten());
    }
    for seat in value["observation"]["seats"]
        .as_array()
        .into_iter()
        .flatten()
    {
        for discard in seat["discards"].as_array().into_iter().flatten() {
            if discard["claimed"] == false {
                faces.push(&discard["face"]);
            }
        }
        for meld in seat["melds"].as_array().into_iter().flatten() {
            faces.extend(meld["tiles"].as_array().into_iter().flatten());
        }
    }
    for opponent in value["labels"]["reader_context"]["opponents"]
        .as_array()
        .into_iter()
        .flatten()
    {
        faces.extend(opponent["concealed"].as_array().into_iter().flatten());
    }
    let mut counts = [0u16; 37];
    for value in faces {
        let face = value
            .as_u64()
            .filter(|&v| v < 37)
            .ok_or("invalid physical face")? as usize;
        counts[face] += 1;
        let capacity = if face >= 34 {
            1
        } else if [4, 13, 22].contains(&face) {
            3
        } else {
            4
        };
        if counts[face] > capacity {
            return Err(format!(
                "physical face capacity exceeded: face {face}, count {}",
                counts[face]
            ));
        }
    }
    Ok(())
}

pub fn write_compact_v4_packet<W: Write>(
    output: &mut W,
    rows: &[TrainingRow],
    reader: &[Vec<ReaderLabels>],
    window: usize,
    split: Split,
    format_tag: &str,
    slice_masks: Option<&[u64]>,
) -> Result<()> {
    let err = |msg: &str| CacheError(msg.to_owned());
    if reader.len() != rows.len() {
        return Err(err("incomplete reader label batch"));
    }
    let n = rows.len();
    if n == 0 {
        return Ok(());
    }

    let mut headers_raw = vec![0u8; n * HEADER_V4_BYTES];
    let mut prior_raw = vec![0u8; n * STYLE_PRIOR_BYTES];
    let mut var_offs = Vec::with_capacity(n + 1);
    let mut ev_offs = Vec::with_capacity(n + 1);
    let mut cov_counts = Vec::with_capacity(n * 4);
    let mut var_data = Vec::with_capacity(n * 80);
    let mut ev_data = Vec::with_capacity(n * 96);
    var_offs.push(0u32);
    ev_offs.push(0u32);

    let mut ron_grp = Vec::with_capacity(64);
    let mut nz_vals = Vec::with_capacity(42);
    let mut wait_grp = Vec::with_capacity(32);
    let mut sh_grp = Vec::with_capacity(64);
    let mut win_bytes = Vec::with_capacity(222 * 7);

    for (i, (row, opps)) in rows.iter().zip(reader.iter()).enumerate() {
        if opps.len() != 3 {
            return Err(err("reader labels must contain 3 opponents"));
        }
        let public = row.observation.clone().validate()?;
        let p = public.public();
        if !p.history_complete {
            return Err(err("V6 features require a complete public prefix"));
        }
        if p.events.len() > window {
            return Err(err(
                "nonempty/truncated history prefix cannot be omitted in CompactV4",
            ));
        }
        let kyoku = p
            .kyoku
            .filter(|&k| (1..=4).contains(&k))
            .ok_or_else(|| err("CompactV4 requires kyoku in 1..=4"))?;
        if !(0..=70).contains(&p.live_wall_remaining) {
            return Err(err("live_wall out of 0..70 domain"));
        }
        if !row.inclusion_probability.is_finite()
            || row.inclusion_probability <= 0.0
            || row.inclusion_probability > 1.0
        {
            return Err(err("invalid decision inclusion probability"));
        }
        let inv = 1.0f64 / row.inclusion_probability;
        if !inv.is_finite() || inv > f32::MAX as f64 {
            return Err(err("inverse inclusion probability cannot be represented"));
        }
        let inv_f32 = inv as f32;

        let is_call_window = p.phase == DecisionPhase::CallResponse;
        let cand_len = p.candidates.len();
        if (cand_len == 0 && !is_call_window) || cand_len > 74 {
            return Err(err("invalid candidate width"));
        }

        let inv_state = public.inventory();
        let cheap = row
            .cheap
            .as_ref()
            .ok_or_else(|| err("CompactV4 requires cheap private labels"))?;
        cheap.validate()?;
        let (Some(counts), Some(waits), Some(ready)) = (&cheap.counts, &cheap.waits, cheap.tenpai)
        else {
            return Err(err(
                "CompactV4 requires fully populated count/wait/tenpai labels",
            ));
        };
        if cheap.count_valid != [true; 3]
            || cheap.wait_valid != [true; 3]
            || cheap.tenpai_valid != [true; 3]
        {
            return Err(err(
                "CompactV4 requires fully verified count/wait/tenpai masks",
            ));
        }
        for (j, opp_counts) in counts.iter().enumerate() {
            if opp_counts.iter().map(|&c| usize::from(c)).sum::<usize>()
                != usize::from(inv_state.slots()[j])
            {
                return Err(err("count labels do not fill opponent slots"));
            }
            for (t, &cnt) in opp_counts.iter().enumerate() {
                let c = usize::from(cnt);
                let domain = inv_state.support(j, TileType::new(t as u8)?)?;
                if c < domain.min || c > domain.max {
                    return Err(err("count label outside public hard support"));
                }
            }
        }
        for t in 0..34 {
            if counts.iter().map(|r| u16::from(r[t])).sum::<u16>()
                > u16::from(inv_state.unknown()[t])
            {
                return Err(err("private count labels violate shared inventory"));
            }
        }

        ron_grp.clear();
        let mut ron_present = false;
        if let Some(labels) = &row.ron {
            if (labels.inclusion_probability - row.inclusion_probability).abs() > 1e-12 {
                return Err(err("legal inclusion probability differs from observation"));
            }
            if cand_len > 0 && labels.complete_for(&p.candidates)? {
                ron_present = true;
                let mut label_lut = [None::<usize>; 74];
                for (li, l) in labels.candidates.iter().enumerate() {
                    let slot =
                        l.action_key.face.index() + 37 * usize::from(l.action_key.declares_riichi);
                    if slot < 74 {
                        label_lut[slot] = Some(li);
                    }
                }
                for (a, key) in p.candidates.iter().enumerate() {
                    let slot = key.face.index() + 37 * usize::from(key.declares_riichi);
                    let label = label_lut
                        .get(slot)
                        .and_then(|&opt| opt)
                        .and_then(|li| labels.candidates.get(li))
                        .ok_or_else(|| err("missing candidate in complete ron labels"))?;
                    let eligible = label
                        .eligible
                        .ok_or_else(|| err("missing ron eligibility"))?;
                    for (j, &elig) in eligible.iter().enumerate() {
                        if elig {
                            ron_grp.push((a * 3 + j) as u8);
                        }
                    }
                }
            }
        }

        for ev in &p.events {
            encode_event_v4(ev, &mut ev_data)?;
        }
        let ev_end = u32::try_from(ev_data.len()).map_err(|_| err("ev_data exceeds u32"))?;
        ev_offs.push(ev_end);

        let hdr = &mut headers_raw[i * HEADER_V4_BYTES..(i + 1) * HEADER_V4_BYTES];
        let unknown_red_u8 = inv_state.unknown_red();
        let red_codes = u8::from(unknown_red_u8[0] != 0)
            | (u8::from(unknown_red_u8[1] != 0) << 1)
            | (u8::from(unknown_red_u8[2] != 0) << 2);
        let domain_ml = p.rule_binding.deployment_domain.contains("mleague")
            || p.rule_binding.deployment_domain.contains("m-league");
        let phase_u8: u8 = match p.phase {
            DecisionPhase::AfterDraw => 0,
            DecisionPhase::AfterCall => 1,
            DecisionPhase::CallResponse => 2,
        };
        hdr[0] = u8::from(!p.history_complete)
            | (u8::from(ron_present) << 1)
            | (red_codes << 2)
            | (u8::from(domain_ml) << 5)
            | (phase_u8 << 6);

        let scores = [
            p.seats[0].score,
            p.seats[1].score,
            p.seats[2].score,
            p.seats[3].score,
        ];
        let round_wind = p.round_wind.index().min(3);
        let dealer = p.dealer.index();
        let (ranks, ordered_scores) = seat_ranks_for_domain(scores, dealer, kyoku, !domain_ml);
        let is_all_last = (round_wind == 1 && kyoku == 4) || round_wind >= 2;
        let under_30k = is_all_last && ordered_scores[0] < 30_000;
        let round_info: u16 = (round_wind as u16)
            | (u16::from(kyoku - 1) << 2)
            | ((dealer as u16) << 4)
            | ((p.live_wall_remaining as u16) << 6)
            | (u16::from(under_30k) << 13)
            | ((ranks[0] as u16) << 14);
        hdr[1..3].copy_from_slice(&round_info.to_le_bytes());

        hdr[3] = p.honba.min(10) as u8;
        hdr[4] = p.riichi_sticks.min(10) as u8;
        let pot_bonus = i32::from(p.honba) * 300 + i32::from(p.riichi_sticks) * 1000;
        let pot_norm_f32 = (pot_bonus as f32).clamp(0.0, 10_000.0) / 5_000.0;
        hdr[5..7].copy_from_slice(&f32_to_f16_bits(pot_norm_f32).to_le_bytes());

        let mut own_hand_cnt = [0u8; 34];
        let mut own_hand_red5 = [false; 3];
        for &f in &p.own_hand {
            let t = f.tile_type().index();
            own_hand_cnt[t] += 1;
            if own_hand_cnt[t] > 4 {
                return Err(err("own_hand tile counts out of 0..4 domain"));
            }
            if let Some(su) = f.red_suit() {
                own_hand_red5[su] = true;
            }
        }
        let self_riichi = p.seats[0].riichi.index() as u8;
        let self_open = p.seats[0]
            .melds
            .iter()
            .any(|m| m.kind != ObsMeldKind::ClosedKan);
        hdr[7] = u8::from(own_hand_red5[0])
            | (u8::from(own_hand_red5[1]) << 1)
            | (u8::from(own_hand_red5[2]) << 2)
            | (self_riichi << 3)
            | (u8::from(self_open) << 5);

        let mut shanten_v_sum = 0u16;
        for oi in 0..3 {
            let s = oi + 1;
            let opp = &opps[oi];
            if opp.shanten > 8 {
                return Err(err("shanten target out of 0..8 domain"));
            }
            let sv = opp.shanten_valid;
            if sv {
                if (opp.shanten == 0) != ready[oi] {
                    return Err(err(
                        "tenpai_target differs from shanten_target == 0 on verified shanten",
                    ));
                }
                shanten_v_sum += 1;
            } else if opp.shanten != 0 {
                return Err(err("nonzero shanten_target outside shanten_valid"));
            }
            let opp_riichi = p.seats[s].riichi.index() as u8;
            let opp_rank = ranks[s] as u8;
            let top_dealer = is_all_last && dealer == s && ranks[s] == 0;
            hdr[8 + oi] = opp_riichi
                | (opp_rank << 2)
                | (u8::from(sv) << 4)
                | (u8::from(ready[oi]) << 5)
                | (u8::from(top_dealer) << 6);
            hdr[11 + oi] = if sv { opp.shanten } else { 0 };
        }

        hdr[14..18].copy_from_slice(&inv_f32.to_le_bytes());

        let mut own_packed = [0u8; 13];
        for (t, &v) in own_hand_cnt.iter().enumerate() {
            for b in 0..3 {
                if ((v >> b) & 1) != 0 {
                    let bit_idx = t * 3 + b;
                    own_packed[bit_idx >> 3] |= 1u8 << (bit_idx & 7);
                }
            }
        }
        hdr[18..31].copy_from_slice(&own_packed);

        let self_score_norm = ((i64::from(scores[0]) - 25_000) as f32 / 30_000.0).clamp(-2.0, 2.5);
        hdr[31..33].copy_from_slice(&f32_to_f16_bits(self_score_norm).to_le_bytes());

        for oi in 0..3 {
            let s = oi + 1;
            let r_s = ranks[s];
            let diff_self = (i64::from(scores[s]) - i64::from(scores[0])) as f32;
            let gap_above = if r_s == 0 {
                0i64
            } else {
                (i64::from(ordered_scores[r_s - 1]) - i64::from(scores[s])).max(0)
            };
            let gap_below = if r_s == 3 {
                0i64
            } else {
                (i64::from(scores[s]) - i64::from(ordered_scores[r_s + 1])).max(0)
            };
            let gap_1st = (i64::from(ordered_scores[0]) - i64::from(scores[s])).max(0);
            let gap_4th = (i64::from(scores[s]) - i64::from(ordered_scores[3])).max(0);
            let sc_vals: [f32; 9] = [
                ((i64::from(scores[s]) - 25_000) as f32 / 30_000.0).clamp(-2.0, 2.5),
                (diff_self / 25_000.0).clamp(-2.0, 2.0),
                (diff_self / 4_000.0).tanh(),
                (gap_above as f32 / 20_000.0).clamp(0.0, 2.0),
                (((gap_above - i64::from(pot_bonus)).max(0) as f32) / 4_000.0).tanh(),
                (gap_below as f32 / 20_000.0).clamp(0.0, 2.0),
                (gap_below as f32 / 4_000.0).tanh(),
                (gap_1st as f32 / 25_000.0).clamp(0.0, 2.0),
                (gap_4th as f32 / 25_000.0).clamp(0.0, 2.0),
            ];
            let base = 33 + oi * 18;
            for (k, &fv) in sc_vals.iter().enumerate() {
                hdr[base + k * 2..base + (k + 1) * 2]
                    .copy_from_slice(&f32_to_f16_bits(fv).to_le_bytes());
            }
        }
        hdr[87] = p.completed_hands.unwrap_or(255);
        let oh_live = p.opp_hist();
        let oh_prior = p.opp_hist_prior();
        let pr_slice = &mut prior_raw[i * STYLE_PRIOR_BYTES..(i + 1) * STYLE_PRIOR_BYTES];
        for oi in 0..3 {
            let live_act = pack_opp_hist_active21(&oh_live[oi]);
            let prior_act = pack_opp_hist_active21(&oh_prior[oi]);
            for k in 0..21 {
                let off = (oi * 21 + k) * 2;
                hdr[88 + off..90 + off]
                    .copy_from_slice(&f32_to_f16_bits(live_act[k]).to_le_bytes());
                pr_slice[off..off + 2]
                    .copy_from_slice(&f32_to_f16_bits(prior_act[k]).to_le_bytes());
            }
        }

        var_data.push(cand_len as u8);
        for key in &p.candidates {
            let code = (key.face.index() as u8) | (u8::from(key.declares_riichi) << 6);
            var_data.push(code);
        }
        var_data.push(ron_grp.len() as u8);
        var_data.extend_from_slice(&ron_grp);

        let mut cmask = [0u8; 13];
        nz_vals.clear();
        wait_grp.clear();
        for j in 0..3 {
            for t in 0..34 {
                let flat_idx = j * 34 + t;
                let c = counts[j][t];
                if c > 0 {
                    cmask[flat_idx >> 3] |= 1u8 << (flat_idx & 7);
                    nz_vals.push(c - 1);
                }
                if waits[j][t] {
                    wait_grp.push(flat_idx as u8);
                }
            }
        }
        var_data.extend_from_slice(&cmask);
        for chunk4 in nz_vals.chunks(4) {
            let q0 = chunk4[0];
            let q1 = *chunk4.get(1).unwrap_or(&0);
            let q2 = *chunk4.get(2).unwrap_or(&0);
            let q3 = *chunk4.get(3).unwrap_or(&0);
            var_data.push(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
        }
        var_data.push(wait_grp.len() as u8);
        var_data.extend_from_slice(&wait_grp);

        sh_grp.clear();
        win_bytes.clear();
        let mut n_shapes = 0u16;
        let mut n_wins = 0u16;
        let mut n_fu_valid = 0u16;
        for (j, opp) in opps.iter().enumerate() {
            if opp.base_win_valid.len() != 74 || !opp.base_win_valid.iter().all(|&v| v) {
                return Err(err("CompactV4 requires fully verified base_win_valid mask"));
            }
            for face in 0..37 {
                let sh_off = face * 7;
                let sv0 = opp.shape_valid[sh_off];
                if opp.shape_valid[sh_off..sh_off + 7]
                    .iter()
                    .any(|&v| v != sv0)
                {
                    return Err(err("shape_valid differs across shape axis"));
                }
                if sv0 {
                    let mut m7 = 0u8;
                    for b in 0..7 {
                        if opp.shape_target[sh_off + b] {
                            m7 |= 1u8 << b;
                        }
                    }
                    if m7 == 0 {
                        return Err(err("reader-v3 verified shape label has no positive class"));
                    }
                    sh_grp.push((j * 37 + face) as u8);
                    sh_grp.push(m7);
                    n_shapes += 1;
                } else if opp.shape_target[sh_off..sh_off + 7].iter().any(|&v| v) {
                    return Err(err("positive shape label outside valid mask"));
                }

                for meth in 0..2 {
                    let idx74 = face * 2 + meth;
                    if opp.base_win_target[idx74] {
                        let han_sel = if opp.yakuman_target[idx74] > 0 {
                            if !(opp.yakuman_valid[idx74] || opp.han_valid[idx74]) {
                                return Err(err("unverified yakuman/han on positive base_win"));
                            }
                            13u8
                        } else if opp.han_valid[idx74] {
                            let h = (opp.han_target[idx74].round() as i32).clamp(1, 13);
                            h as u8
                        } else {
                            return Err(err("missing han_valid on positive base_win"));
                        };
                        let y_off = idx74 * 35;
                        if !opp.yaku_valid[y_off..y_off + 35].iter().all(|&v| v) {
                            return Err(err("yaku_valid differs from base_win_target"));
                        }
                        let mut yaku_packed = [0u8; 5];
                        let mut any_yaku = false;
                        for yk in 0..35 {
                            if opp.yaku_target[y_off + yk] {
                                yaku_packed[yk >> 3] |= 1u8 << (yk & 7);
                                any_yaku = true;
                            }
                        }
                        if !any_yaku {
                            return Err(err("reader-v3 positive base_win has no positive yaku"));
                        }
                        let fu_code = if opp.fu_valid[idx74] {
                            if han_sel > 4 || opp.fu_target[idx74] >= FU_BUCKETS.len() as u8 {
                                return Err(err("invalid fu_target or fu_valid on han > 4"));
                            }
                            n_fu_valid += 1;
                            opp.fu_target[idx74]
                        } else {
                            7u8
                        };
                        yaku_packed[4] |= fu_code << 5;
                        let win_s = (j * 74 + idx74) as u8;
                        win_bytes.push(win_s);
                        win_bytes.push(han_sel);
                        win_bytes.extend_from_slice(&yaku_packed);
                        n_wins += 1;
                    }
                }
            }
        }
        var_data.push(n_shapes as u8);
        var_data.extend_from_slice(&sh_grp);
        var_data.push(n_wins as u8);
        var_data.extend_from_slice(&win_bytes);

        let var_end = u32::try_from(var_data.len()).map_err(|_| err("var_data exceeds u32"))?;
        var_offs.push(var_end);
        cov_counts.extend_from_slice(&[shanten_v_sum, n_shapes, n_wins, n_fu_valid]);
    }

    let tag = if format_tag.is_empty() {
        DEFAULT_FORMAT_TAG
    } else {
        format_tag
    };
    let mut header = json!({
        "schema": COMPACT_V4_PACKET_SCHEMA,
        "architecture": tag,
        "window": window,
        "split": split,
        "feature_schema": FEATURE_SCHEMA_V6,
        "label_schema": LABEL_SCHEMA_V3,
        "input_projection": "v6_factored",
        "event_encoding": EVENT_SCHEMA_V2,
        "teacher_version": TEACHER_VERSION_V3,
        "reader_axes": {
            "yaku": YAKU_NAMES.as_slice(),
            "shape": SHAPE_NAMES.as_slice(),
            "fu": FU_BUCKETS.as_slice(),
        },
        "rows": n,
        "var_bytes": var_data.len(),
        "ev_bytes": ev_data.len(),
        "groups": rows.iter().map(|r| &r.group).collect::<Vec<_>>(),
        "decisions": rows.iter().map(|r| format!("{}:{}", r.group, r.features.feature_hash)).collect::<Vec<_>>(),
    });
    if let Some(masks) = slice_masks {
        if masks.len() != rows.len() {
            return Err(err("slice_masks length mismatch"));
        }
        header["slice_masks"] = json!(masks);
    }
    let header_bytes = serde_json::to_vec(&header).map_err(|e| CacheError(e.to_string()))?;
    let header_len =
        u32::try_from(header_bytes.len()).map_err(|_| err("compact v4 packet header too large"))?;

    let mut meta_buf = Vec::with_capacity(
        headers_raw.len()
            + prior_raw.len()
            + var_offs.len() * 4
            + ev_offs.len() * 4
            + cov_counts.len() * 2,
    );
    meta_buf.extend_from_slice(&headers_raw);
    meta_buf.extend_from_slice(&prior_raw);
    for &o in &var_offs {
        meta_buf.extend_from_slice(&o.to_le_bytes());
    }
    for &o in &ev_offs {
        meta_buf.extend_from_slice(&o.to_le_bytes());
    }
    for &c in &cov_counts {
        meta_buf.extend_from_slice(&c.to_le_bytes());
    }

    let io_err = |e: std::io::Error| CacheError(e.to_string());
    output.write_all(b"DTB4").map_err(io_err)?;
    output
        .write_all(&header_len.to_le_bytes())
        .map_err(io_err)?;
    const PIPE_CHUNK: usize = 64 << 10;
    for chunk in header_bytes.chunks(PIPE_CHUNK) {
        output.write_all(chunk).map_err(io_err)?;
    }
    for chunk in meta_buf.chunks(PIPE_CHUNK) {
        output.write_all(chunk).map_err(io_err)?;
    }
    for chunk in var_data.chunks(PIPE_CHUNK) {
        output.write_all(chunk).map_err(io_err)?;
    }
    for chunk in ev_data.chunks(PIPE_CHUNK) {
        output.write_all(chunk).map_err(io_err)?;
    }
    output.flush().map_err(io_err)?;
    Ok(())
}

/// Export one MJAI game log directly into a `DTB4` packet byte buffer.
#[expect(
    clippy::too_many_arguments,
    reason = "preserve the public MJAI export signature shared with the Python bindings"
)]
pub fn export_mjai_game_dtb4_bytes(
    game_id: &str,
    mjai_jsonl: &str,
    split: Split,
    per_kyoku: Option<usize>,
    stage_per_band: Option<usize>,
    stage_seed: u64,
    stage_slice: usize,
    call_response_per_kyoku: usize,
    window: usize,
    chunk_size: usize,
    format_tag: &str,
) -> Result<Vec<u8>> {
    let events: Vec<Value> = mjai_jsonl
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|raw| serde_json::from_str(raw).map_err(|e| CacheError(format!("mjai json: {e}"))))
        .collect::<Result<_>>()?;
    export_events_game_dtb4_bytes(
        game_id,
        &events,
        split,
        per_kyoku,
        stage_per_band,
        stage_seed,
        stage_slice,
        call_response_per_kyoku,
        window,
        chunk_size,
        format_tag,
    )
}

/// Export a binary `.bkr` (`BKR1`) replay buffer directly into `DTB4` (`CompactV4`) bytes with zero JSON text roundtrip.
#[expect(
    clippy::too_many_arguments,
    reason = "keep BKR sampling and packet options in the same order as the MJAI exporter"
)]
pub fn export_bkr_game_dtb4_bytes(
    game_id: &str,
    bkr_bytes: &[u8],
    split: Split,
    per_kyoku: Option<usize>,
    stage_per_band: Option<usize>,
    stage_seed: u64,
    stage_slice: usize,
    call_response_per_kyoku: usize,
    window: usize,
    chunk_size: usize,
    format_tag: &str,
) -> Result<Vec<u8>> {
    let doc = arena_replay::BkrDocument::from_bytes(bkr_bytes).map_err(CacheError)?;
    let events = arena_replay::bkr_to_mjai(&doc).map_err(CacheError)?;
    export_events_game_dtb4_bytes(
        game_id,
        &events,
        split,
        per_kyoku,
        stage_per_band,
        stage_seed,
        stage_slice,
        call_response_per_kyoku,
        window,
        chunk_size,
        format_tag,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "share the same public sampling and packet options across both DTB4 input formats"
)]
pub fn export_events_game_dtb4_bytes(
    game_id: &str,
    events: &[Value],
    split: Split,
    per_kyoku: Option<usize>,
    stage_per_band: Option<usize>,
    stage_seed: u64,
    stage_slice: usize,
    call_response_per_kyoku: usize,
    window: usize,
    chunk_size: usize,
    format_tag: &str,
) -> Result<Vec<u8>> {
    let game_split = match split {
        Split::Train => GameSplit::Train,
        Split::Calibration | Split::Dev => GameSplit::Calibration,
        Split::Test => GameSplit::Test,
    };
    let mut stats = ReplayStats::new();
    let mut rejected = Vec::new();
    let records = match (game_split, stage_per_band) {
        (GameSplit::Train, Some(per_stage)) => export_game_reader_v3_staged_train_k_slice(
            game_id,
            events,
            stage_seed,
            per_stage,
            stage_slice,
            call_response_per_kyoku,
            &mut stats,
            &mut rejected,
        ),
        _ => export_game_reader_v3(
            game_id,
            events,
            game_split,
            per_kyoku,
            call_response_per_kyoku,
            &mut stats,
            &mut rejected,
        ),
    };
    if !rejected.is_empty() {
        return Err(CacheError(format!(
            "kyoku rejected ({}): {}",
            rejected[0].kyoku_id, rejected[0].reason
        )));
    }
    if stats.get("audit:ron-NOT-eligible").copied().unwrap_or(0) != 0 {
        return Err(CacheError("recorded ron was masked by the teacher".into()));
    }
    let binding = mleague::binding()?;
    let mut rows = Vec::with_capacity(records.len());
    let mut labels = Vec::with_capacity(records.len());
    for rec in records {
        check_physical_inventory(&rec).map_err(CacheError)?;
        let (conv, l) = mleague::convert_reader_value_raw_v6(rec, &binding, window)?;
        rows.push(conv.row);
        labels.push(l);
    }
    let mut out = Vec::new();
    let csz = chunk_size.max(1);
    for (r_chunk, l_chunk) in rows.chunks(csz).zip(labels.chunks(csz)) {
        write_compact_v4_packet(&mut out, r_chunk, l_chunk, window, split, format_tag, None)?;
    }
    Ok(out)
}

/// Export pre-labelled decision JSONL records (`defense-mleague-export-v2` / standard MJAI JSONL) into `DTB4` bytes.
pub fn export_records_dtb4_bytes(
    jsonl_text: &str,
    split: Option<Split>,
    window: usize,
    chunk_size: usize,
    format_tag: &str,
) -> Result<Vec<u8>> {
    let binding = mleague::binding()?;
    let mut buckets: [(Split, Vec<TrainingRow>, Vec<Vec<ReaderLabels>>); 4] = [
        (Split::Train, Vec::new(), Vec::new()),
        (Split::Dev, Vec::new(), Vec::new()),
        (Split::Calibration, Vec::new(), Vec::new()),
        (Split::Test, Vec::new(), Vec::new()),
    ];
    for (idx, line) in jsonl_text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let val: Value =
            serde_json::from_str(line).map_err(|e| CacheError(format!("line {}: {e}", idx + 1)))?;
        check_physical_inventory(&val).map_err(|e| CacheError(format!("line {}: {e}", idx + 1)))?;
        let (conv, l) = mleague::convert_reader_value_raw_v6(val, &binding, window)
            .map_err(|e| CacheError(format!("line {}: {e}", idx + 1)))?;
        if let Some(expected) = split
            && conv.row.split != expected
        {
            continue;
        }
        let b_idx = match conv.row.split {
            Split::Train => 0,
            Split::Dev => 1,
            Split::Calibration => 2,
            Split::Test => 3,
        };
        buckets[b_idx].1.push(conv.row);
        buckets[b_idx].2.push(l);
    }
    let mut out = Vec::new();
    let csz = chunk_size.max(1);
    for (pkt_split, rows, labels) in buckets {
        if rows.is_empty() {
            continue;
        }
        for (r_chunk, l_chunk) in rows.chunks(csz).zip(labels.chunks(csz)) {
            write_compact_v4_packet(
                &mut out, r_chunk, l_chunk, window, pkt_split, format_tag, None,
            )?;
        }
    }
    Ok(out)
}
