//! Zero-JSON High-Speed Binary Wire Protocol (`BAP1` — *Bakkai Arena Binary Protocol v1*).
//!
//! Designed for `< 2 µs` communication between game/room servers, tree-search workers,
//! and GPU inference servers over TCP, binary WebSocket, gRPC, or shared memory:
//! - `BapDecisionPacket` (`256 B` cache-line aligned header + `K × 16 B` `BapCandidate` + `W × 4 B` masked `EventWord32`)
//! - `BapActionPacket` (`24 B` fixed submission)
//! - `BapReceiptPacket` (`32 B` fixed receipt)

use arena_lut::action::{ActionEncoder, Phase};

use crate::bitpack::{MeldPack32, SANMA_ABSENT_MASK34, compute_hand_bitmasks};
use crate::game::{Candidate, Game, with_state};
use crate::mahjax_lut::{encode34, luts};
use crate::protocol::{
    compute_public_unseen_and_exhausted, default_timeout_candidate_id, submit_protocol_with_frames,
};

pub const BAP_DECISION_MAGIC: [u8; 4] = *b"BAP1";
pub const BAP_ACTION_MAGIC: [u8; 4] = *b"BAPA";
pub const BAP_RECEIPT_MAGIC: [u8; 4] = *b"BAPR";

pub const BAP_DECISION_HEADER_BYTES: usize = 256;
pub const BAP_CANDIDATE_BYTES: usize = 16;
pub const BAP_ACTION_BYTES: usize = 24;
pub const BAP_RECEIPT_BYTES: usize = 32;

/// Deterministic 64-bit FNV-1a hash of `match_id` used in fixed binary headers.
#[inline]
pub fn hash_match_id64(match_id: &str) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in match_id.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

#[inline]
pub fn candidate_kind_code(kind: &str) -> u8 {
    match kind {
        "Discard" => 0,
        "RiichiDiscard" => 1,
        "Chi" => 2,
        "Pon" => 3,
        "KanOpen" => 4,
        "KanClosed" => 5,
        "KanAdded" => 6,
        "Kita" => 7,
        "Tsumo" => 8,
        "Ron" => 9,
        "AbortNine" => 10,
        "Pass" => 11,
        _ => 0xFF,
    }
}

/// Fixed `16-byte` lossless candidate entry inside `BapDecisionPacket`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BapCandidate {
    pub candidate_idx: u16,
    pub action_id_aka: u8,
    pub kind_code: u8,
    pub tile_id: u8,
    pub source_seat: u8,
    pub source_tid: u8,
    /// `bit 0 = tsumogiri`, `bit 1 = riichi`, `bit 2 = is_aka`.
    pub flags: u8,
    pub consume_ids: [u8; 4],
}

impl BapCandidate {
    pub fn to_bytes(&self) -> [u8; BAP_CANDIDATE_BYTES] {
        let mut b = [0u8; BAP_CANDIDATE_BYTES];
        b[0..2].copy_from_slice(&self.candidate_idx.to_le_bytes());
        b[2] = self.action_id_aka;
        b[3] = self.kind_code;
        b[4] = self.tile_id;
        b[5] = self.source_seat;
        b[6] = self.source_tid;
        b[7] = self.flags;
        b[8..12].copy_from_slice(&self.consume_ids);
        b
    }

    pub fn from_bytes(b: &[u8; BAP_CANDIDATE_BYTES]) -> Self {
        Self {
            candidate_idx: u16::from_le_bytes([b[0], b[1]]),
            action_id_aka: b[2],
            kind_code: b[3],
            tile_id: b[4],
            source_seat: b[5],
            source_tid: b[6],
            flags: b[7],
            consume_ids: [b[8], b[9], b[10], b[11]],
        }
    }
}

/// Encode a seat-masked `BAP1` binary decision packet for `seat` (returns `Ok(None)` if `seat` is inactive).
///
/// Layout: `BapDecisionHeader (256 B)` + `K × BapCandidate (16 B)` + `W × EventWord32 (4 B)`.
pub fn encode_binary_decision(
    game: &Game,
    match_id: &str,
    seat: u8,
    deadline_ms: Option<u64>,
    max_event_window: usize,
) -> Result<Option<Vec<u8>>, &'static str> {
    let np = game.state.num_players();
    if seat >= np {
        return Err("invalid-seat");
    }
    if !game.active_seats().contains(&seat) {
        return Ok(None);
    }

    let menu: &[Candidate] = &game.menus[seat as usize];
    let default_id = default_timeout_candidate_id(game, seat).ok_or("missing default candidate")?;
    let default_idx = menu.iter().position(|c| c.id == default_id).unwrap_or(0) as u16;

    let ev_total = game.match_event_words.len();
    let win_len = max_event_window.min(ev_total).min(u16::MAX as usize);
    let ev_start = ev_total - win_len;

    let mut out = Vec::with_capacity(
        BAP_DECISION_HEADER_BYTES + menu.len() * BAP_CANDIDATE_BYTES + win_len * 4,
    );
    let mut hdr = [0u8; BAP_DECISION_HEADER_BYTES];
    hdr[0..4].copy_from_slice(&BAP_DECISION_MAGIC);
    hdr[4..12].copy_from_slice(&hash_match_id64(match_id).to_le_bytes());
    hdr[12..16].copy_from_slice(&game.revision.to_le_bytes());
    hdr[16..24].copy_from_slice(&deadline_ms.unwrap_or(0).to_le_bytes());
    hdr[24..26].copy_from_slice(&default_idx.to_le_bytes());
    hdr[26..28].copy_from_slice(&(menu.len() as u16).to_le_bytes());
    hdr[28..30].copy_from_slice(&(win_len as u16).to_le_bytes());
    hdr[30] = seat;
    hdr[31] = np;

    let mut bap_candidates = Vec::with_capacity(menu.len());

    with_state!(game, s, {
        let rule = s.rule;
        let is_sanma = np == 3;
        let v = seat as usize;
        let p = &s.players[v];

        hdr[32] = u8::from(s.phase == Phase::WaitResponse);
        hdr[33] = s.round_wind;
        hdr[34] = s.oya;
        hdr[35] = s.honba;
        hdr[36] = s.riichi_sticks.min(255) as u8;
        hdr[37] = s.wall.drawable_count;

        let drawn = if v == s.current_player as usize && s.phase == Phase::WaitAct {
            s.drawn_tile.filter(|id| p.hand.contains(id))
        } else {
            None
        };
        hdr[39] = drawn.unwrap_or(0xFF);

        if let Some((ld_seat, ld_tid)) = s.last_discard {
            hdr[40] = ld_seat;
            hdr[41] = ld_tid;
        } else {
            hdr[40] = 0xFF;
            hdr[41] = 0xFF;
        }

        let mut riichi_packed = 0u8;
        for (si, pl) in s.players.iter().enumerate() {
            let st = if pl.riichi_stage || s.riichi_pending_acceptance == Some(si as u8) {
                1u8
            } else if pl.riichi_declared && pl.ippatsu_cycle {
                3u8
            } else if pl.riichi_declared {
                2u8
            } else {
                0u8
            };
            riichi_packed |= st << (si * 2);
        }
        hdr[42] = riichi_packed;

        let mut sorted_hand = p.hand.clone();
        sorted_hand.sort_unstable();
        let clen = sorted_hand.len().min(14);
        hdr[43] = clen as u8;
        hdr[44..58].fill(0xFF);
        for (i, &tid) in sorted_hand.iter().take(14).enumerate() {
            hdr[44 + i] = tid;
        }

        hdr[58..63].fill(0xFF);
        for (i, &dtid) in s.wall.dora_indicators.iter().take(5).enumerate() {
            hdr[58 + i] = dtid;
        }

        let mut counts = [0u8; 34];
        let mut owned = [0u8; 34];
        let mut aka_pres = [false; 3];
        for &id in &p.hand {
            let k = (id / 4) as usize;
            counts[k] += 1;
            owned[k] += 1;
            if rule.is_aka_tile(id) && (k / 9) < 3 {
                aka_pres[k / 9] = true;
            }
        }
        for m in &p.melds {
            for &id in &m.tiles {
                let k = (id / 4) as usize;
                owned[k] = owned[k].saturating_add(1).min(4);
            }
        }
        let n_meld = p.melds.len();
        let own_base5 = encode34(&counts);
        let shanten = if is_sanma {
            luts().shanten_3p(&counts, &own_base5, n_meld)
        } else {
            luts().shanten(&counts, &own_base5, n_meld)
        };
        hdr[38] = shanten as u8;

        let is_riichi = p.riichi_declared || p.riichi_stage;
        let bm = compute_hand_bitmasks(
            &counts,
            aka_pres,
            n_meld,
            is_riichi,
            rule.kuikae_forbidden,
            is_sanma,
        );
        let mut wmask = 0u64;
        let hand_sum: usize = counts.iter().map(|&c| c as usize).sum();
        if hand_sum + n_meld * 3 == 13 && shanten <= 0 {
            wmask = luts().wait_mask_34(&counts, &own_base5, n_meld, &owned);
            if is_sanma {
                wmask &= !SANMA_ABSENT_MASK34;
            }
        }

        let mut own_river_mask = 0u64;
        for &dtid in &p.discards {
            let k = (dtid >> 2) as usize;
            if k < 34 {
                own_river_mask |= 1u64 << k;
            }
        }
        let overall_furiten =
            p.missed_agari_doujun || p.missed_agari_riichi || (wmask & own_river_mask) != 0;
        hdr[63] = u8::from(p.missed_agari_doujun)
            | (u8::from(p.missed_agari_riichi) << 1)
            | (u8::from(overall_furiten) << 2);

        // 64..80: scores [i32; 4]
        let score_slots = s.players.len().min(4);
        for (si, pl) in s.players[..score_slots].iter().enumerate() {
            let o = 64 + si * 4;
            hdr[o..o + 4].copy_from_slice(&pl.score.to_le_bytes());
        }
        // 80..96: own_hand_base5 [u32; 4]
        for (g, &code) in own_base5.iter().enumerate() {
            let o = 80 + g * 4;
            hdr[o..o + 4].copy_from_slice(&code.to_le_bytes());
        }
        // 96..112: public_unseen_base5 [u32; 4] & exhausted_mask64
        let (pub_unseen, exhausted_mask64) = compute_public_unseen_and_exhausted(game);
        for (g, &code) in pub_unseen.iter().enumerate() {
            let o = 96 + g * 4;
            hdr[o..o + 4].copy_from_slice(&code.to_le_bytes());
        }
        // 112..176: melds_packed [[u32; 4]; 4]
        for si in 0..4 {
            for mi in 0..4 {
                let mp = game
                    .active_melds_packed
                    .get(si)
                    .and_then(|ms| ms.get(mi))
                    .copied()
                    .unwrap_or(MeldPack32::EMPTY);
                let o = 112 + (si * 4 + mi) * 4;
                hdr[o..o + 4].copy_from_slice(&mp.raw().to_le_bytes());
            }
        }
        // 176..192: own_present_mask64, own_wait_mask64
        hdr[176..184].copy_from_slice(&bm.present.raw().to_le_bytes());
        hdr[184..192].copy_from_slice(&wmask.to_le_bytes());
        // 192..224: safe_masks64 [u64; 4]
        for si in 0..4 {
            let o = 192 + si * 8;
            hdr[o..o + 8].copy_from_slice(&game.safe_mask64(si).to_le_bytes());
        }
        // 224..256: own_pon, own_chi, own_kan, exhausted
        hdr[224..232].copy_from_slice(&bm.pon.raw().to_le_bytes());
        hdr[232..240].copy_from_slice(&bm.chi.raw().to_le_bytes());
        hdr[240..248].copy_from_slice(&bm.kan.raw().to_le_bytes());
        hdr[248..256].copy_from_slice(&exhausted_mask64.to_le_bytes());

        // Build `BapCandidate` array
        let enc = ActionEncoder::from_num_players(np);
        for (idx, c) in menu.iter().enumerate() {
            let is_disc = c.kind == "Discard" || c.kind == "RiichiDiscard";
            let tsumogiri = is_disc && c.tile_id.is_some() && c.tile_id == drawn;
            let riichi = c.kind == "RiichiDiscard";
            let is_aka = c.tile_id.is_some_and(|t| rule.is_aka_tile(t));
            let flags = u8::from(tsumogiri) | (u8::from(riichi) << 1) | (u8::from(is_aka) << 2);
            let mut cons = [0xFFu8; 4];
            for (ci, &ct) in c.consume_ids.iter().take(4).enumerate() {
                cons[ci] = ct;
            }
            // Note: for `RiichiDiscard`, `action_id_aka` encodes the terminal `Discard` action
            // while wire `flags` bit 1 (`0x02`) marks riichi intent (unlike `bkr/state_tracker.rs`
            // fused IDs). Preserved verbatim for BAP1 wire compatibility with Python clients.
            let act_id = c
                .actions
                .last()
                .and_then(|a| enc.encode_with_rule(a, &rule, true).ok())
                .and_then(|id| u8::try_from(id).ok())
                .unwrap_or(0xFF);
            bap_candidates.push(BapCandidate {
                candidate_idx: idx as u16,
                action_id_aka: act_id,
                kind_code: candidate_kind_code(&c.kind),
                tile_id: c.tile_id.unwrap_or(0xFF),
                source_seat: c.source_seat.unwrap_or(0xFF),
                source_tid: c.source_tile_id.unwrap_or(0xFF),
                flags,
                consume_ids: cons,
            });
        }
    });

    out.extend_from_slice(&hdr);
    for bc in &bap_candidates {
        out.extend_from_slice(&bc.to_bytes());
    }
    for &w in &game.match_event_words[ev_start..] {
        out.extend_from_slice(&w.mask_for_seat(seat).raw().to_le_bytes());
    }
    Ok(Some(out))
}

/// Fixed `24-byte` binary action submission (`BAPA`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BapActionPacket {
    pub seat: u8,
    pub flags: u8,
    pub candidate_idx: u16,
    pub match_id_hash: u64,
    pub revision: u32,
    pub dt_ms: u32,
}

impl BapActionPacket {
    pub fn new(match_id: &str, revision: u32, seat: u8, candidate_idx: u16, dt_ms: u32) -> Self {
        Self {
            seat,
            flags: 1,
            candidate_idx,
            match_id_hash: hash_match_id64(match_id),
            revision,
            dt_ms,
        }
    }

    pub fn to_bytes(&self) -> [u8; BAP_ACTION_BYTES] {
        let mut b = [0u8; BAP_ACTION_BYTES];
        b[0..4].copy_from_slice(&BAP_ACTION_MAGIC);
        b[4] = self.seat;
        b[5] = self.flags;
        b[6..8].copy_from_slice(&self.candidate_idx.to_le_bytes());
        b[8..16].copy_from_slice(&self.match_id_hash.to_le_bytes());
        b[16..20].copy_from_slice(&self.revision.to_le_bytes());
        b[20..24].copy_from_slice(&self.dt_ms.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, &'static str> {
        if b.len() != BAP_ACTION_BYTES || b[0..4] != BAP_ACTION_MAGIC {
            return Err("invalid BAPA binary action packet");
        }
        let mut mh = [0u8; 8];
        mh.copy_from_slice(&b[8..16]);
        Ok(Self {
            seat: b[4],
            flags: b[5],
            candidate_idx: u16::from_le_bytes([b[6], b[7]]),
            match_id_hash: u64::from_le_bytes(mh),
            revision: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            dt_ms: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
        })
    }
}

/// Fixed `32-byte` binary receipt (`BAPR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BapReceiptPacket {
    pub seat: u8,
    pub accepted: bool,
    /// `0`=rejected, `1`=applied, `2`=accepted_pending.
    pub status_code: u8,
    /// `0`=ok, `1`=invalid_seat, `2`=stale_revision, `3`=match_hash_mismatch, `4`=already_submitted, `5`=inactive_seat, `6`=invalid_candidate.
    pub reason_code: u8,
    pub match_id_hash: u64,
    pub submitted_revision: u32,
    pub current_revision: u32,
    pub active_seats_mask: u8,
    pub match_ended: bool,
}

impl BapReceiptPacket {
    pub fn to_bytes(&self) -> [u8; BAP_RECEIPT_BYTES] {
        let mut b = [0u8; BAP_RECEIPT_BYTES];
        b[0..4].copy_from_slice(&BAP_RECEIPT_MAGIC);
        b[4] = self.seat;
        b[5] = u8::from(self.accepted);
        b[6] = self.status_code;
        b[7] = self.reason_code;
        b[8..16].copy_from_slice(&self.match_id_hash.to_le_bytes());
        b[16..20].copy_from_slice(&self.submitted_revision.to_le_bytes());
        b[20..24].copy_from_slice(&self.current_revision.to_le_bytes());
        b[24] = self.active_seats_mask;
        b[25] = u8::from(self.match_ended);
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, &'static str> {
        if b.len() != BAP_RECEIPT_BYTES || b[0..4] != BAP_RECEIPT_MAGIC {
            return Err("invalid BAPR binary receipt packet");
        }
        let mut mh = [0u8; 8];
        mh.copy_from_slice(&b[8..16]);
        Ok(Self {
            seat: b[4],
            accepted: b[5] != 0,
            status_code: b[6],
            reason_code: b[7],
            match_id_hash: u64::from_le_bytes(mh),
            submitted_revision: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            current_revision: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
            active_seats_mask: b[24],
            match_ended: b[25] != 0,
        })
    }
}

/// Apply a `24-byte` `BapActionPacket` directly onto `game` with zero JSON serialization,
/// unconditionally verifying `match_id_hash` and returning
/// `(BapReceiptPacket, candidate_kind, committed_internal_frames)`.
pub fn submit_binary_with_frames(
    game: &mut Game,
    match_id: &str,
    pkt: &BapActionPacket,
) -> Result<(BapReceiptPacket, String, Vec<serde_json::Value>), &'static str> {
    submit_binary_bound_with_frames(game, match_id, None, None, true, pkt)
}

/// Active-seat bitmask visible to `viewer_seat` without revealing other seats' call/ron prompts.
#[inline]
pub fn visible_active_mask(game: &Game, viewer_seat: u8) -> u8 {
    crate::protocol::visible_active_seats(game, Some(viewer_seat))
        .into_iter()
        .fold(0u8, |m, s| m | (1u8 << s))
}

/// Apply a `24-byte` `BapActionPacket` directly onto `game` while enforcing server-bound
/// `match_id`, optional `expected_seat`, and optional `expected_revision`.
///
/// When `expected_seat`, `expected_revision`, or `require_match_hash` is set, the packet's
/// `match_id_hash` is unconditionally verified (even if the client cleared `flags & 1`), and
/// any mismatch in match hash, seat, or revision is rejected without mutating `game`.
pub fn submit_binary_bound_with_frames(
    game: &mut Game,
    match_id: &str,
    expected_seat: Option<u8>,
    expected_revision: Option<u32>,
    require_match_hash: bool,
    pkt: &BapActionPacket,
) -> Result<(BapReceiptPacket, String, Vec<serde_json::Value>), &'static str> {
    let expected_hash = hash_match_id64(match_id);
    let is_ended = |g: &Game| with_state!(g, s, s.is_done);
    let receipt_seat = expected_seat.unwrap_or(pkt.seat);
    let reject = |g: &Game, reason_code: u8| {
        Ok((
            BapReceiptPacket {
                seat: receipt_seat,
                accepted: false,
                status_code: 0,
                reason_code,
                match_id_hash: expected_hash,
                submitted_revision: pkt.revision,
                current_revision: g.revision,
                active_seats_mask: visible_active_mask(g, receipt_seat),
                match_ended: is_ended(g),
            },
            String::new(),
            Vec::new(),
        ))
    };

    let enforce_hash = require_match_hash
        || expected_seat.is_some()
        || expected_revision.is_some()
        || (pkt.flags & 1) != 0;
    if enforce_hash && pkt.match_id_hash != expected_hash {
        return reject(game, 3); // match_hash_mismatch
    }
    if let Some(bound_seat) = expected_seat
        && (bound_seat >= game.state.num_players() || pkt.seat != bound_seat)
    {
        return reject(game, 1); // invalid_seat (seat mismatch)
    }
    if let Some(bound_rev) = expected_revision
        && (pkt.revision != bound_rev || bound_rev != game.revision)
    {
        return reject(game, 2); // stale_revision
    }

    let seat = expected_seat.unwrap_or(pkt.seat);
    let revision = expected_revision.unwrap_or(pkt.revision);
    let cand_opt = game
        .menus
        .get(seat as usize)
        .and_then(|m| m.get(pkt.candidate_idx as usize))
        .map(|c| (c.id.clone(), c.kind.clone()));
    let (cid, ckind) = cand_opt.unwrap_or_default();
    let req_id = crate::protocol::request_id_for(match_id, revision, seat);

    let (receipt_json, frames) =
        submit_protocol_with_frames(game, match_id, seat, &cid, revision, Some(&req_id))?;
    let accepted = receipt_json["accepted"] == true;
    let status_code = match receipt_json["status"].as_str().unwrap_or("rejected") {
        "applied" => 1,
        "accepted_pending" => 2,
        _ => 0,
    };
    let reason_code = match receipt_json["reason"].as_str() {
        None => 0,
        Some("invalid-seat") => 1,
        Some("stale-revision") => 2,
        Some("request-id-mismatch") => 3,
        Some("already-submitted") => 4,
        Some("inactive-seat") => 5,
        _ => 6,
    };

    Ok((
        BapReceiptPacket {
            seat,
            accepted,
            status_code,
            reason_code,
            match_id_hash: expected_hash,
            submitted_revision: pkt.revision,
            current_revision: game.revision,
            active_seats_mask: visible_active_mask(game, seat),
            match_ended: is_ended(game),
        },
        ckind,
        frames,
    ))
}

/// True zero-JSON, zero-clone binary action commit (skips internal JSON frame construction).
pub fn submit_binary_fast(
    game: &mut Game,
    match_id: &str,
    expected_seat: Option<u8>,
    expected_revision: Option<u32>,
    require_match_hash: bool,
    pkt: &BapActionPacket,
) -> (BapReceiptPacket, String) {
    let expected_hash = hash_match_id64(match_id);
    let is_ended = |g: &Game| with_state!(g, s, s.is_done);
    let receipt_seat = expected_seat.unwrap_or(pkt.seat);
    let make_reject = |g: &Game, reason_code: u8| {
        (
            BapReceiptPacket {
                seat: receipt_seat,
                accepted: false,
                status_code: 0,
                reason_code,
                match_id_hash: expected_hash,
                submitted_revision: pkt.revision,
                current_revision: g.revision,
                active_seats_mask: visible_active_mask(g, receipt_seat),
                match_ended: is_ended(g),
            },
            String::new(),
        )
    };

    let enforce_hash = require_match_hash
        || expected_seat.is_some()
        || expected_revision.is_some()
        || (pkt.flags & 1) != 0;
    if enforce_hash && pkt.match_id_hash != expected_hash {
        return make_reject(game, 3);
    }
    if let Some(bound_seat) = expected_seat
        && (bound_seat >= game.state.num_players() || pkt.seat != bound_seat)
    {
        return make_reject(game, 1);
    }
    if let Some(bound_rev) = expected_revision
        && (pkt.revision != bound_rev || bound_rev != game.revision)
    {
        return make_reject(game, 2);
    }

    let seat = expected_seat.unwrap_or(pkt.seat);
    let revision = expected_revision.unwrap_or(pkt.revision);
    match game.submit_binary_fast(revision, seat, pkt.candidate_idx) {
        Ok((status_code, ckind)) => (
            BapReceiptPacket {
                seat,
                accepted: true,
                status_code,
                reason_code: 0,
                match_id_hash: expected_hash,
                submitted_revision: pkt.revision,
                current_revision: game.revision,
                active_seats_mask: visible_active_mask(game, seat),
                match_ended: is_ended(game),
            },
            ckind,
        ),
        Err(reason_code) => make_reject(game, reason_code),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_protocol_roundtrips_decision_and_action_with_zero_json() {
        let mut game = Game::new("yonma", "000000000000002a").unwrap();
        let pkt_bytes = encode_binary_decision(&game, "room-bap", 0, Some(5000), 64)
            .unwrap()
            .expect("seat 0 must be active");
        assert!(pkt_bytes.starts_with(&BAP_DECISION_MAGIC));
        let cand_cnt = u16::from_le_bytes([pkt_bytes[26], pkt_bytes[27]]) as usize;
        let ev_cnt = u16::from_le_bytes([pkt_bytes[28], pkt_bytes[29]]) as usize;
        assert_eq!(
            pkt_bytes.len(),
            BAP_DECISION_HEADER_BYTES + cand_cnt * BAP_CANDIDATE_BYTES + ev_cnt * 4
        );
        let default_idx = u16::from_le_bytes([pkt_bytes[24], pkt_bytes[25]]);

        let act = BapActionPacket::new("room-bap", 0, 0, default_idx, 85);
        let (rcpt, ckind, _) = submit_binary_with_frames(&mut game, "room-bap", &act).unwrap();
        assert!(rcpt.accepted);
        assert_eq!(ckind, "Discard");
        let rcpt_rt = BapReceiptPacket::from_bytes(&rcpt.to_bytes()).unwrap();
        assert_eq!(rcpt_rt, rcpt);

        // Stale revision rejected cleanly
        let stale = BapActionPacket::new("room-bap", 0, 0, 0, 10);
        let (rcpt_stale, _, _) = submit_binary_with_frames(&mut game, "room-bap", &stale).unwrap();
        assert!(!rcpt_stale.accepted);
        assert_eq!(rcpt_stale.reason_code, 2);
    }

    /// Build a deterministic 4P game where seat 0 discards `1s` (tid 72) and seats 1, 2, 3 all
    /// have clean tenpai hands (`123456789p 1234s`) with legal `Ron` and zero prior discards.
    fn three_way_ron_response_game() -> Game {
        const READY: [u8; 13] = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
        const NOTEN: [u8; 13] = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 27];
        let hands: [[u8; 13]; 4] = [
            NOTEN.map(|k| k * 4),
            READY.map(|k| k * 4 + 1),
            READY.map(|k| k * 4 + 2),
            READY.map(|k| k * 4 + 3),
        ];
        let mut wall = Vec::with_capacity(136);
        for (start, end) in [(0, 4), (4, 8), (8, 12), (12, 13)] {
            for h in &hands {
                wall.extend_from_slice(&h[start..end]);
            }
        }
        wall.push(96); // 7s drawn by seat 0
        let mut used = [false; 136];
        for &t in &wall {
            used[t as usize] = true;
        }
        wall.extend((0..136u8).filter(|&t| !used[t as usize]));

        let mut game = Game::with_fixed_wall("yonma", "0000000000000042", wall).unwrap();
        let disc_1s = game.menus[0]
            .iter()
            .position(|c| c.kind == "Discard" && c.tile_id == Some(72))
            .expect("seat 0 must be able to discard 1s (tid 72)") as u16;
        let act = BapActionPacket::new("room-ron", 0, 0, disc_1s, 10);
        let (rcpt, _, _) =
            submit_binary_bound_with_frames(&mut game, "room-ron", Some(0), Some(0), true, &act)
                .unwrap();
        assert!(rcpt.accepted);
        assert_eq!(game.active_seats(), vec![1, 2, 3]);
        game
    }

    #[test]
    fn wait_response_ron_does_not_report_overall_furiten_or_mark_pending_discard_safe() {
        let mut game = three_way_ron_response_game();
        let rev = game.revision;
        let discard_bit = 1u64 << (72 / 4);

        for seat in [1u8, 2, 3] {
            let pkt = encode_binary_decision(&game, "room-ron", seat, Some(5000), 64)
                .unwrap()
                .expect("responder must be active");
            let cand_cnt = u16::from_le_bytes([pkt[26], pkt[27]]) as usize;
            let mut has_ron = false;
            for i in 0..cand_cnt {
                let off = BAP_DECISION_HEADER_BYTES + i * BAP_CANDIDATE_BYTES;
                let mut buf = [0u8; BAP_CANDIDATE_BYTES];
                buf.copy_from_slice(&pkt[off..off + BAP_CANDIDATE_BYTES]);
                let c = BapCandidate::from_bytes(&buf);
                if c.kind_code == candidate_kind_code("Ron") {
                    has_ron = true;
                }
            }
            assert!(has_ron, "seat {seat} must have legal Ron candidate");

            let furiten_flags = pkt[63];
            assert_eq!(
                furiten_flags & 0x04,
                0,
                "seat {seat} must NOT report overall_furiten when Ron is legal (flags={furiten_flags:#x})"
            );
            let safe_off = 192 + (seat as usize) * 8;
            let safe_mask = u64::from_le_bytes(pkt[safe_off..safe_off + 8].try_into().unwrap());
            assert_eq!(
                safe_mask & discard_bit,
                0,
                "pending discard must not be in safe_masks64[{seat}] before response resolves"
            );
        }

        // Now all 3 responders pass: after the response window closes, 1s becomes a passed tile
        // for seats 2 & 3 (seat 1 draws and clears its own temp_pass_mask64), and all 3 get doujun furiten.
        for seat in [1u8, 2, 3] {
            let pass_idx = game.menus[seat as usize]
                .iter()
                .position(|c| c.kind == "Pass")
                .expect("responder must have Pass") as u16;
            let act = BapActionPacket::new("room-ron", rev, seat, pass_idx, 5);
            let (rcpt, _, _) = submit_binary_bound_with_frames(
                &mut game,
                "room-ron",
                Some(seat),
                Some(rev),
                true,
                &act,
            )
            .unwrap();
            assert!(rcpt.accepted);
        }
        assert_eq!(game.safe_mask64(2) & discard_bit, discard_bit);
        assert_eq!(game.safe_mask64(3) & discard_bit, discard_bit);
    }

    #[test]
    fn bound_binary_submission_blocks_cross_seat_spoofing_and_flags_bypass() {
        let mut game = three_way_ron_response_game();
        let rev = game.revision;

        let seat2_pass_idx = game.menus[2].iter().position(|c| c.kind == "Pass").unwrap() as u16;

        // Seat 1's connection tries to forge a BAPA packet claiming seat=2
        let forged = BapActionPacket::new("room-ron", rev, 2, seat2_pass_idx, 12);
        let (rcpt_forged, _, _) = submit_binary_bound_with_frames(
            &mut game,
            "room-ron",
            Some(1),
            Some(rev),
            true,
            &forged,
        )
        .unwrap();
        assert!(!rcpt_forged.accepted);
        assert_eq!(rcpt_forged.seat, 1);
        assert_eq!(rcpt_forged.reason_code, 1); // invalid-seat
        assert_eq!(game.active_seats(), vec![1, 2, 3]);

        // Seat 1 tries to bypass match hash check by clearing flags=0 with wrong match hash
        let mut no_flag = BapActionPacket::new("other-room", rev, 1, 0, 12);
        no_flag.flags = 0;
        let (rcpt_hash, _, _) = submit_binary_bound_with_frames(
            &mut game,
            "room-ron",
            Some(1),
            Some(rev),
            true,
            &no_flag,
        )
        .unwrap();
        assert!(!rcpt_hash.accepted);
        assert_eq!(rcpt_hash.reason_code, 3); // match-hash-mismatch
        assert_eq!(game.active_seats(), vec![1, 2, 3]);

        // Seat 1 sends wrong revision while bound
        let wrong_rev = BapActionPacket::new("room-ron", rev + 1, 1, 0, 12);
        let (rcpt_rev, _, _) = submit_binary_bound_with_frames(
            &mut game,
            "room-ron",
            Some(1),
            Some(rev),
            true,
            &wrong_rev,
        )
        .unwrap();
        assert!(!rcpt_rev.accepted);
        assert_eq!(rcpt_rev.reason_code, 2); // stale-revision
        assert_eq!(game.active_seats(), vec![1, 2, 3]);

        // Seat 2 can still legitimately submit Ron!
        let seat2_ron_idx = game.menus[2].iter().position(|c| c.kind == "Ron").unwrap() as u16;
        let leg = BapActionPacket::new("room-ron", rev, 2, seat2_ron_idx, 15);
        let (rcpt_ok, ckind, _) =
            submit_binary_bound_with_frames(&mut game, "room-ron", Some(2), Some(rev), true, &leg)
                .unwrap();
        assert!(rcpt_ok.accepted);
        assert_eq!(ckind, "Ron");
        assert_eq!(game.active_seats(), vec![1, 3]);
    }

    #[test]
    fn live_packets_strip_opponent_hand_slot_and_wait_response_other_active_seats() {
        let mut game = three_way_ron_response_game();

        // Referee sees [1, 2, 3], while public snapshot must hide WaitResponse activeSeats.
        assert_eq!(game.active_seats(), vec![1, 2, 3]);
        let pub_snap = crate::protocol::public_snapshot(&game);
        assert_eq!(pub_snap["responseWindow"], true);
        assert_eq!(pub_snap["activeSeats"], serde_json::json!([]));

        // Internal omniscient word retains the real hand_slot (> 0) for full replay.
        let raw_dahai = *game
            .match_event_words
            .iter()
            .rev()
            .find(|w| w.opcode() == crate::bitpack::EventOpcode::Dahai)
            .unwrap();
        assert!(raw_dahai.dahai_hand_slot() > 0);

        // Seat 1's JSON seat_view and BAP1 decision packet must strip seat 0's hand_slot
        // and only expose seat 1 in activeSeats.
        let sv1 = crate::protocol::seat_view(&game, 1, 0).unwrap();
        assert_eq!(sv1["activeSeats"], serde_json::json!([1]));
        let sv0 = crate::protocol::seat_view(&game, 0, 0).unwrap();
        assert_eq!(sv0["activeSeats"], serde_json::json!([]));

        let ev_words_1: Vec<crate::bitpack::EventWord32> = sv1["eventWords"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| crate::bitpack::EventWord32(v.as_u64().unwrap() as u32))
            .collect();
        let seen_dahai_json = *ev_words_1
            .iter()
            .rev()
            .find(|w| w.opcode() == crate::bitpack::EventOpcode::Dahai)
            .unwrap();
        assert_eq!(seen_dahai_json.actor(), 0);
        assert_eq!(seen_dahai_json.tid(), 72);
        assert_eq!(seen_dahai_json.dahai_hand_slot(), 0);

        let pkt1 = encode_binary_decision(&game, "room-ron", 1, None, 64)
            .unwrap()
            .unwrap();
        let cand_cnt = u16::from_le_bytes([pkt1[26], pkt1[27]]) as usize;
        let ev_cnt = u16::from_le_bytes([pkt1[28], pkt1[29]]) as usize;
        let ev_off = BAP_DECISION_HEADER_BYTES + cand_cnt * BAP_CANDIDATE_BYTES;
        let mut found_dahai_bap = None;
        for i in 0..ev_cnt {
            let o = ev_off + i * 4;
            let w = crate::bitpack::EventWord32(u32::from_le_bytes([
                pkt1[o],
                pkt1[o + 1],
                pkt1[o + 2],
                pkt1[o + 3],
            ]));
            if w.opcode() == crate::bitpack::EventOpcode::Dahai {
                found_dahai_bap = Some(w);
            }
        }
        let seen_dahai_bap = found_dahai_bap.expect("BAP1 must include seat 0 dahai");
        assert_eq!(seen_dahai_bap.dahai_hand_slot(), 0);

        // Seat 2 submits Pass while seats 1 & 3 are still pending: receipt must NOT leak [1, 3]!
        let rev = game.revision;
        let pass_idx_2 = game.menus[2].iter().position(|c| c.kind == "Pass").unwrap() as u16;
        let act2 = BapActionPacket::new("room-ron", rev, 2, pass_idx_2, 10);
        let (rcpt2, _, _) =
            submit_binary_bound_with_frames(&mut game, "room-ron", Some(2), Some(rev), true, &act2)
                .unwrap();
        assert!(rcpt2.accepted);
        assert_eq!(rcpt2.status_code, 2); // accepted_pending
        assert_eq!(rcpt2.active_seats_mask, 0);
        assert_eq!(game.active_seats(), vec![1, 3]);
    }
}
