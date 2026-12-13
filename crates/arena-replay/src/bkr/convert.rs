//! Lossless / conserved-wall converters between `.bkr` (`BKR1`), MJAI JSONL, and Tenhou XML.

use arena_lut::evaluator::{HandEvaluator, HandEvaluator3P};
use arena_lut::parser::tid_to_mjai_with_rule;
use arena_lut::rule::GameRule;
use arena_lut::types::{
    Conditions, WinResult, Wind, sanma_next_dora_tile, standard_next_dora_tile,
};
use arena_lut::yaku;
use arena_rules::bitpack::{MeldKindCompact, MeldPack32, YakuMask64, pack_winning_decomp};
use serde_json::{Value, json};

use super::codec::{BkrDocument, BkrKyoku};
use super::format::{
    BkrRecorderConfig, BkrStatus, DrawReason, EventOpcode, EventWord32,
    KYOKU_FLAG_RECONSTRUCTED_WALL, KyokuSettlement, SettlementDraw, SettlementWin,
};
use super::state_tracker::BkrTableState;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PendingChankanKind {
    Kakan,
    Ankan,
    Kita,
}

pub(super) fn count_dora_hits(
    all_held: &[u8],
    kita_count: u8,
    indicators: &[u8],
    is_sanma: bool,
) -> u8 {
    let mut total = 0u8;
    for &ind in indicators {
        if ind >= 136 {
            continue;
        }
        let d34 = if is_sanma {
            sanma_next_dora_tile(ind >> 2)
        } else {
            standard_next_dora_tile(ind >> 2)
        };
        let matches = all_held.iter().filter(|&&id| (id >> 2) == d34).count();
        total = total.saturating_add(u8::try_from(matches).unwrap_or(u8::MAX));
        if is_sanma && d34 == 30 {
            total = total.saturating_add(kita_count);
        }
    }
    total
}

pub(super) fn compute_yakuman_mult(wr: &WinResult, rule: &GameRule) -> u8 {
    if !wr.yakuman {
        return 0;
    }
    let sum: u8 = wr
        .yaku
        .iter()
        .filter(|&&yid| yid >= 35)
        .map(|&yid| match yid {
            yaku::ID_JUNSEI_CHUUREN if rule.is_junsei_chuurenpoutou_double => 2u8,
            yaku::ID_SUANKO_TANKI if rule.is_suuankou_tanki_double => 2u8,
            yaku::ID_KOKUSHI_13 if rule.is_kokushi_musou_13machi_double => 2u8,
            yaku::ID_DAISUUSHI if rule.is_daisuushii_double => 2u8,
            _ => 1u8,
        })
        .fold(0u8, u8::saturating_add);
    if sum > 0 {
        sum
    } else {
        u8::try_from((wr.han / 13).max(1)).unwrap_or(u8::MAX)
    }
}

fn parse_mjai_tile_spec(pai: &str) -> Result<(u8, bool), String> {
    let normalized = match pai {
        "E" | "1z" => return Ok((27, false)),
        "S" | "2z" => return Ok((28, false)),
        "W" | "3z" => return Ok((29, false)),
        "N" | "4z" => return Ok((30, false)),
        "P" | "5z" => return Ok((31, false)),
        "F" | "6z" => return Ok((32, false)),
        "C" | "7z" => return Ok((33, false)),
        "0m" | "5mr" => return Ok((4, true)),
        "0p" | "5pr" => return Ok((13, true)),
        "0s" | "5sr" => return Ok((22, true)),
        other => other,
    };
    let bytes = normalized.as_bytes();
    if bytes.len() < 2 || bytes.len() > 3 {
        return Err(format!("invalid MJAI tile string: {pai}"));
    }
    let rank_ch = bytes[0];
    if !(b'1'..=b'9').contains(&rank_ch) {
        return Err(format!("invalid MJAI tile rank: {pai}"));
    }
    let rank = rank_ch - b'1';
    let suit_base = match bytes[1] {
        b'm' => 0u8,
        b'p' => 9u8,
        b's' => 18u8,
        b'z' if rank < 7 => 27u8,
        _ => return Err(format!("invalid MJAI tile suit: {pai}")),
    };
    let is_aka = bytes.len() == 3 && bytes[2] == b'r';
    Ok((suit_base + rank, is_aka))
}

struct PhysicalTilePool {
    used: [bool; 136],
    rule: GameRule,
    is_sanma: bool,
}

impl PhysicalTilePool {
    fn new(rule: GameRule, is_sanma: bool) -> Self {
        let mut used = [false; 136];
        if is_sanma {
            used[4..32].fill(true);
        }
        Self {
            used,
            rule,
            is_sanma,
        }
    }

    fn alloc(&mut self, pai: &str) -> Result<u8, String> {
        let (t34, want_aka) = parse_mjai_tile_spec(pai)?;
        if self.is_sanma && (1..=7).contains(&t34) {
            return Err(format!("Sanma forbids manzu middle tile {pai}"));
        }
        let base = t34 * 4;
        // First pass: match exact `is_aka_tile` status
        for c in 0..4u8 {
            let tid = base + c;
            if !self.used[tid as usize] && self.rule.is_aka_tile(tid) == want_aka {
                self.used[tid as usize] = true;
                return Ok(tid);
            }
        }
        // Fallback if rule aka count differed from log (e.g. inferred rule)
        for c in 0..4u8 {
            let tid = base + c;
            if !self.used[tid as usize] {
                self.used[tid as usize] = true;
                return Ok(tid);
            }
        }
        Err(format!("more than 4 copies of tile {pai} in single kyoku"))
    }

    fn take_remaining(&mut self) -> Vec<u8> {
        let mut rem = Vec::new();
        for tid in 0..136u8 {
            if !self.used[tid as usize] {
                self.used[tid as usize] = true;
                rem.push(tid);
            }
        }
        rem
    }
}

fn take_from_hand_matching(
    hand: &mut Vec<u8>,
    pai: &str,
    rule: &GameRule,
) -> Result<(u8, usize), String> {
    let (t34, want_aka) = parse_mjai_tile_spec(pai)?;
    if let Some(pos) = hand
        .iter()
        .position(|&tid| (tid >> 2) == t34 && rule.is_aka_tile(tid) == want_aka)
    {
        let tid = hand.remove(pos);
        return Ok((tid, pos));
    }
    if let Some(pos) = hand.iter().position(|&tid| (tid >> 2) == t34) {
        let tid = hand.remove(pos);
        return Ok((tid, pos));
    }
    Err(format!("hand {hand:?} does not contain tile {pai}"))
}

fn parse_mjai_seat(val: &Value, np: u8, err_msg: &str) -> Result<u8, String> {
    let s = val.as_u64().ok_or_else(|| err_msg.to_owned())?;
    if s >= np as u64 {
        return Err(format!("seat {s} out of range for {np} players"));
    }
    Ok(s as u8)
}

#[expect(
    clippy::too_many_arguments,
    reason = "wall reconstruction helper takes independent kyoku tile streams shared across bkr converters"
)]
pub(super) fn build_reconstructed_wall(
    num_players: u8,
    dealer: u8,
    haipai: &[Vec<u8>; 4],
    normal_draws: &[u8],
    rinshan_draws: &[u8],
    dora_indicators: &[u8],
    ura_indicators: &[u8],
    mut unused: Vec<u8>,
) -> Result<Vec<u8>, String> {
    let np = num_players as usize;
    if np != 3 && np != 4 {
        return Err(format!("invalid num_players: {num_players}"));
    }
    if dealer >= num_players {
        return Err(format!(
            "dealer {dealer} out of range for {num_players} players"
        ));
    }
    for (p, hand) in haipai.iter().enumerate().take(np) {
        if hand.len() != 13 {
            return Err(format!("seat {p} haipai length {} != 13", hand.len()));
        }
    }
    let wall_len = if num_players == 3 { 108usize } else { 136usize };
    let mut wall = vec![0xFFu8; wall_len];

    // 1. Place haipai in exact `3 × 4 + 1` deal order starting at `dealer`
    let mut read_pos = [0usize; 4];
    let mut cursor = 0usize;
    for _ in 0..3 {
        for idx in 0..np {
            let p = (idx + dealer as usize) % np;
            for _ in 0..4 {
                wall[cursor] = haipai[p][read_pos[p]];
                read_pos[p] += 1;
                cursor += 1;
            }
        }
    }
    for idx in 0..np {
        let p = (idx + dealer as usize) % np;
        wall[cursor] = haipai[p][read_pos[p]];
        read_pos[p] += 1;
        cursor += 1;
    }

    // 2. Place dead wall indicators & rinshan draws at exact engine offsets
    if num_players == 4 {
        // 4P: D1..D5 omote = [131, 129, 127, 125, 123], U1..U5 ura = [130, 128, 126, 124, 122]
        // Rinshan draws = [135, 134, 133, 132]
        for (i, &dtid) in dora_indicators.iter().take(5).enumerate() {
            wall[131 - 2 * i] = dtid;
        }
        for (i, &utid) in ura_indicators.iter().take(5).enumerate() {
            wall[130 - 2 * i] = utid;
        }
        for (i, &rtid) in rinshan_draws.iter().take(4).enumerate() {
            wall[135 - i] = rtid;
        }
    } else {
        // 3P: D1..D5 omote = [99, 97, 95, 93, 91], U1..U5 ura = [98, 96, 94, 92, 90]
        // Rinshan draws = [107, 106, ..., 100]
        for (i, &dtid) in dora_indicators.iter().take(5).enumerate() {
            wall[99 - 2 * i] = dtid;
        }
        for (i, &utid) in ura_indicators.iter().take(5).enumerate() {
            wall[98 - 2 * i] = utid;
        }
        for (i, &rtid) in rinshan_draws.iter().take(8).enumerate() {
            wall[107 - i] = rtid;
        }
    }

    // 3. Place normal live draws starting at `cursor` (`52` in 4P, `39` in 3P)
    for &ntid in normal_draws {
        while cursor < wall_len && wall[cursor] != 0xFF {
            cursor += 1;
        }
        if cursor >= wall_len {
            return Err("normal draws overflowed reconstructed wall".into());
        }
        wall[cursor] = ntid;
        cursor += 1;
    }

    // 4. Fill remaining `0xFF` slots with conserved unused physical tile IDs
    for slot in &mut wall {
        if *slot == 0xFF {
            *slot = unused
                .pop()
                .ok_or("insufficient unused tiles to complete conserved wall")?;
        }
    }
    if !unused.is_empty() {
        return Err("leftover unused tiles in reconstructed wall".into());
    }
    Ok(wall)
}

/// Convert a full-game MJAI event slice (`4P` or `3P`) into a sealed `.bkr` (`BKR1`) document.
pub fn mjai_to_bkr(
    events: &[Value],
    rule: Option<GameRule>,
    config: BkrRecorderConfig,
) -> Result<BkrDocument, String> {
    let first_sk = events
        .iter()
        .find(|e| e["type"] == "start_kyoku")
        .ok_or("MJAI stream contains no start_kyoku event")?;
    let np = first_sk["tehais"]
        .as_array()
        .ok_or("MJAI start_kyoku missing tehais array")?
        .len() as u8;
    if np != 3 && np != 4 {
        return Err(format!("unsupported player count in MJAI tehais: {np}"));
    }
    let is_sanma = np == 3;
    let mut eff_rule = rule.unwrap_or_else(|| {
        if is_sanma {
            GameRule::default_sanma_tenhou()
        } else {
            GameRule::default_tenhou()
        }
    });

    // Auto-detect zero-aka, standard aka, or multi-aka if caller did not pass an explicit rule.
    if rule.is_none() {
        let mut max_aka = [0u8; 3];
        let count_tile = |kyoku_aka: &mut [u8; 3], val: &Value| {
            if let Some(s) = val.as_str()
                && let Ok((t34, true)) = parse_mjai_tile_spec(s)
                && (t34 / 9) < 3
            {
                let suit = (t34 / 9) as usize;
                kyoku_aka[suit] = kyoku_aka[suit].saturating_add(1);
            }
        };
        for sk_slice in crate::mjai::split_kyokus(events) {
            let mut kyoku_aka = [0u8; 3];
            let mut counted_ura = false;
            for ev in &sk_slice {
                match ev["type"].as_str().unwrap_or("") {
                    "start_kyoku" => {
                        if let Some(th) = ev["tehais"].as_array() {
                            for h in th {
                                if let Some(arr) = h.as_array() {
                                    for p in arr {
                                        count_tile(&mut kyoku_aka, p);
                                    }
                                }
                            }
                        }
                        count_tile(&mut kyoku_aka, &ev["dora_marker"]);
                    }
                    "tsumo" => count_tile(&mut kyoku_aka, &ev["pai"]),
                    "dora" => count_tile(&mut kyoku_aka, &ev["dora_marker"]),
                    "hora" if !counted_ura => {
                        if let Some(um) = ev
                            .get("ura_markers")
                            .or_else(|| ev.get("uradora_markers"))
                            .and_then(Value::as_array)
                            && !um.is_empty()
                        {
                            counted_ura = true;
                            for u in um {
                                count_tile(&mut kyoku_aka, u);
                            }
                        }
                    }
                    _ => {}
                }
            }
            for i in 0..3 {
                max_aka[i] = max_aka[i].max(kyoku_aka[i]);
            }
        }
        eff_rule.aka_man = if is_sanma { 0 } else { max_aka[0].min(4) };
        eff_rule.aka_pin = max_aka[1].min(4);
        eff_rule.aka_sou = max_aka[2].min(4);
    }

    let kyoku_slices = crate::mjai::split_kyokus(events);
    let has_south = kyoku_slices.iter().any(|ks| {
        ks.first()
            .and_then(|e| e["bakaze"].as_str())
            .is_some_and(|b| b != "E")
    });
    let sub_mode = if kyoku_slices.len() == 1 {
        0
    } else if has_south {
        2
    } else {
        1
    };
    let game_mode = (if is_sanma { 3 } else { 0 }) + sub_mode;

    let mut kyokus = Vec::with_capacity(kyoku_slices.len());
    let mut last_scores = [0i32; 4];

    for ks in &kyoku_slices {
        let sk = &ks[0];
        let round_wind = match sk["bakaze"].as_str().unwrap_or("E") {
            "E" => 0,
            "S" => 1,
            "W" => 2,
            _ => 3,
        };
        let oya_u64 = sk["oya"]
            .as_u64()
            .or_else(|| sk["kyoku"].as_u64().map(|k| k.saturating_sub(1)))
            .unwrap_or(0);
        if oya_u64 >= np as u64 {
            return Err(format!(
                "start_kyoku oya {oya_u64} out of range for {np} players"
            ));
        }
        let oya = oya_u64 as u8;
        let hand_number = sk["kyoku"]
            .as_u64()
            .unwrap_or((oya + 1) as u64)
            .saturating_sub(1)
            .min(u8::MAX as u64) as u8;
        let honba = sk["honba"].as_u64().unwrap_or(0) as u16;
        let riichi_sticks = sk
            .get("kyotaku")
            .or_else(|| sk.get("kyoutaku"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u16;

        let mut start_scores = [0i32; 4];
        if let Some(sc_arr) = sk["scores"].as_array() {
            for (i, v) in sc_arr.iter().take(np as usize).enumerate() {
                start_scores[i] = v.as_i64().unwrap_or(0) as i32;
            }
        } else {
            start_scores[..(np as usize)].fill(eff_rule.effective_starting_score(np));
        }
        last_scores = start_scores;

        let mut pool = PhysicalTilePool::new(eff_rule, is_sanma);
        let mut haipai: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::with_capacity(13));
        let tehais = sk["tehais"]
            .as_array()
            .ok_or("start_kyoku missing tehais")?;
        for (s, seat_haipai) in haipai.iter_mut().enumerate().take(np as usize) {
            let arr = tehais
                .get(s)
                .and_then(Value::as_array)
                .ok_or("invalid player tehai array")?;
            if arr.len() != 13 {
                return Err(format!(
                    "start_kyoku seat {s} tehai length {} != 13",
                    arr.len()
                ));
            }
            for p in arr {
                let ps = p.as_str().ok_or("non-string tile in tehai")?;
                seat_haipai.push(pool.alloc(ps)?);
            }
            seat_haipai.sort_unstable();
        }

        let mut dora_indicators = Vec::with_capacity(5);
        if let Some(dm) = sk["dora_marker"].as_str() {
            dora_indicators.push(pool.alloc(dm)?);
        }

        let mut hands = haipai.clone();
        let mut melds: [Vec<MeldPack32>; 4] = std::array::from_fn(|_| Vec::with_capacity(4));
        let mut kita_tids: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
        let mut riichi_declared = [false; 4];
        let mut double_riichi = [false; 4];
        let mut ippatsu = [false; 4];
        let mut pending_riichi_ippatsu = [false; 4];
        let mut first_turn = true;
        let mut pending_reach: Option<u8> = None;
        let mut pending_chankan_kind: Option<PendingChankanKind> = None;
        let mut pending_kita_break_ippatsu = false;
        let mut next_draw_is_rinshan = false;
        let mut after_kan_or_kita = false;
        let mut last_discard_tid: Option<(u8, u8)> = None;
        let mut cur_sticks = riichi_sticks as u32;

        let mut normal_draws = Vec::with_capacity(70);
        let mut rinshan_draws = Vec::with_capacity(8);
        let mut ura_indicators = Vec::new();
        let mut words = Vec::with_capacity(ks.len());
        let mut settlements = Vec::with_capacity(2);

        for (ev_i, ev) in ks.iter().enumerate().skip(1) {
            let et = ev["type"].as_str().unwrap_or("");
            if pending_kita_break_ippatsu && !matches!(et, "hora" | "dora") {
                ippatsu = [false; 4];
                pending_riichi_ippatsu = [false; 4];
                pending_kita_break_ippatsu = false;
            }
            match et {
                "tsumo" => {
                    pending_chankan_kind = None;
                    let actor = parse_mjai_seat(&ev["actor"], np, "tsumo missing actor")?;
                    let pai = ev["pai"].as_str().ok_or("tsumo missing pai")?;
                    let tid = pool.alloc(pai)?;
                    let rinshan = next_draw_is_rinshan;
                    next_draw_is_rinshan = false;
                    after_kan_or_kita = rinshan;
                    if rinshan {
                        rinshan_draws.push(tid);
                    } else {
                        normal_draws.push(tid);
                    }
                    hands[actor as usize].push(tid);
                    hands[actor as usize].sort_unstable();
                    words.push(EventWord32::tsumo(actor, tid, rinshan));
                    last_discard_tid = None;
                }
                "reach" => {
                    pending_chankan_kind = None;
                    let actor = parse_mjai_seat(&ev["actor"], np, "reach missing actor")?;
                    pending_reach = Some(actor);
                }
                "dahai" => {
                    pending_chankan_kind = None;
                    after_kan_or_kita = false;
                    let actor = parse_mjai_seat(&ev["actor"], np, "dahai missing actor")?;
                    let pai = ev["pai"].as_str().ok_or("dahai missing pai")?;
                    let tsumogiri = ev["tsumogiri"].as_bool().unwrap_or(false);
                    let decl_riichi = pending_reach == Some(actor);
                    pending_riichi_ippatsu[actor as usize] = decl_riichi;
                    if decl_riichi {
                        pending_reach = None;
                        if first_turn {
                            double_riichi[actor as usize] = true;
                        }
                    } else if ippatsu[actor as usize] {
                        ippatsu[actor as usize] = false;
                    }
                    let (tid, slot) =
                        take_from_hand_matching(&mut hands[actor as usize], pai, &eff_rule)?;
                    words.push(EventWord32::dahai(
                        actor,
                        tid,
                        tsumogiri,
                        decl_riichi,
                        (slot.min(15)) as u8,
                        0,
                        0,
                    ));
                    last_discard_tid = Some((actor, tid));
                    if actor == (oya + np - 1) % np {
                        first_turn = false;
                    }
                }
                "reach_accepted" => {
                    pending_chankan_kind = None;
                    let actor = parse_mjai_seat(&ev["actor"], np, "reach_accepted missing actor")?;
                    riichi_declared[actor as usize] = true;
                    ippatsu[actor as usize] =
                        std::mem::take(&mut pending_riichi_ippatsu[actor as usize]);
                    last_scores[actor as usize] = last_scores[actor as usize].saturating_sub(1000);
                    cur_sticks = cur_sticks.saturating_add(1);
                    words.push(EventWord32::riichi_accepted(actor));
                }
                "dora" => {
                    let dm = ev["dora_marker"]
                        .as_str()
                        .ok_or("dora missing dora_marker")?;
                    let dtid = pool.alloc(dm)?;
                    dora_indicators.push(dtid);
                    words.push(EventWord32::dora(dtid));
                }
                "chi" | "pon" | "daiminkan" | "kan" => {
                    first_turn = false;
                    ippatsu = [false; 4];
                    pending_riichi_ippatsu = [false; 4];
                    pending_chankan_kind = None;
                    after_kan_or_kita = false;
                    let actor = parse_mjai_seat(&ev["actor"], np, "meld missing actor")?;
                    let target = parse_mjai_seat(&ev["target"], np, "meld missing target")?;
                    let (_, called_tid) = last_discard_tid.ok_or("call without prior discard")?;
                    let cons_arr = ev["consumed"].as_array().ok_or("meld missing consumed")?;
                    let mut consumed = Vec::with_capacity(cons_arr.len());
                    for c in cons_arr {
                        let cs = c.as_str().ok_or("non-string consumed tile")?;
                        let (ctid, _) =
                            take_from_hand_matching(&mut hands[actor as usize], cs, &eff_rule)?;
                        consumed.push(ctid);
                    }
                    let kind = match et {
                        "chi" => MeldKindCompact::Chi,
                        "pon" => MeldKindCompact::Pon,
                        _ => {
                            next_draw_is_rinshan = true;
                            MeldKindCompact::Daiminkan
                        }
                    };
                    let mp = MeldPack32::pack_physical(
                        kind,
                        actor,
                        np,
                        Some(target),
                        Some(called_tid),
                        &consumed,
                        &eff_rule,
                        words.len() as u16,
                    )?;
                    melds[actor as usize].push(mp);
                    words.push(EventWord32::meld(actor, called_tid, mp));
                    last_discard_tid = None;
                }
                "ankan" => {
                    first_turn = false;
                    ippatsu = [false; 4];
                    pending_riichi_ippatsu = [false; 4];
                    pending_chankan_kind = Some(PendingChankanKind::Ankan);
                    next_draw_is_rinshan = true;
                    after_kan_or_kita = false;
                    let actor = parse_mjai_seat(&ev["actor"], np, "ankan missing actor")?;
                    let cons_arr = ev["consumed"].as_array().ok_or("ankan missing consumed")?;
                    let mut consumed = Vec::with_capacity(4);
                    for c in cons_arr {
                        let cs = c.as_str().ok_or("non-string ankan tile")?;
                        let (ctid, _) =
                            take_from_hand_matching(&mut hands[actor as usize], cs, &eff_rule)?;
                        consumed.push(ctid);
                    }
                    let primary = *consumed.first().ok_or("empty ankan")?;
                    let mp = MeldPack32::pack_physical(
                        MeldKindCompact::Ankan,
                        actor,
                        np,
                        None,
                        None,
                        &consumed,
                        &eff_rule,
                        words.len() as u16,
                    )?;
                    melds[actor as usize].push(mp);
                    words.push(EventWord32::meld(actor, primary, mp));
                    last_discard_tid = Some((actor, primary));
                }
                "kakan" => {
                    first_turn = false;
                    ippatsu = [false; 4];
                    pending_riichi_ippatsu = [false; 4];
                    pending_chankan_kind = Some(PendingChankanKind::Kakan);
                    next_draw_is_rinshan = true;
                    after_kan_or_kita = false;
                    let actor = parse_mjai_seat(&ev["actor"], np, "kakan missing actor")?;
                    let pai = ev["pai"].as_str().ok_or("kakan missing pai")?;
                    let (added_tid, _) =
                        take_from_hand_matching(&mut hands[actor as usize], pai, &eff_rule)?;
                    let pos = melds[actor as usize]
                        .iter()
                        .position(|m| {
                            m.kind() == MeldKindCompact::Pon && m.base_tile34() == (added_tid >> 2)
                        })
                        .ok_or("kakan without matching Pon")?;
                    let upgraded = melds[actor as usize][pos].upgrade_pon_to_kakan(
                        added_tid,
                        &eff_rule,
                        words.len() as u16,
                    )?;
                    melds[actor as usize][pos] = upgraded;
                    words.push(EventWord32::meld(actor, added_tid, upgraded));
                    last_discard_tid = Some((actor, added_tid));
                }
                "kita" => {
                    first_turn = false;
                    // Official Tenhou rule: 3P Kita preserves ippatsu if robbed (and is not chankan);
                    // break ippatsu once the next non-hora/non-dora event arrives.
                    pending_kita_break_ippatsu = true;
                    pending_chankan_kind = Some(PendingChankanKind::Kita);
                    next_draw_is_rinshan = true;
                    after_kan_or_kita = false;
                    let actor = parse_mjai_seat(&ev["actor"], np, "kita missing actor")?;
                    let pai = ev["pai"].as_str().unwrap_or("N");
                    let (ktid, _) =
                        take_from_hand_matching(&mut hands[actor as usize], pai, &eff_rule)?;
                    kita_tids[actor as usize].push(ktid);
                    let robbed = ks[ev_i + 1..]
                        .iter()
                        .find(|nx| nx["type"] != "dora")
                        .is_some_and(|nx| {
                            nx["type"] == "hora" && nx["target"].as_u64() == Some(actor as u64)
                        });
                    words.push(EventWord32::kita(actor, ktid, robbed, 0));
                    last_discard_tid = Some((actor, ktid));
                }
                "hora" => {
                    let winner = parse_mjai_seat(&ev["actor"], np, "hora missing actor")?;
                    let target = if ev["target"].is_null() {
                        winner
                    } else {
                        parse_mjai_seat(&ev["target"], np, "hora invalid target")?
                    };
                    let is_tsumo = winner == target;
                    let win_tid = if is_tsumo && ev["pai"].is_null() {
                        // Legacy referee logs omitted hora.pai. Only the winner's still-active
                        // draw is unambiguous; never look through a discard or a call.
                        words
                            .iter()
                            .rev()
                            .find(|w| w.opcode() != EventOpcode::Dora)
                            .filter(|w| {
                                w.actor() == winner
                                    && matches!(
                                        w.opcode(),
                                        EventOpcode::Tsumo | EventOpcode::RinshanTsumo
                                    )
                            })
                            .ok_or("tsumo hora missing pai and matching draw")?
                            .tid()
                    } else if is_tsumo {
                        let pai = ev["pai"].as_str().ok_or("tsumo hora missing pai")?;
                        let (t34, want_aka) = parse_mjai_tile_spec(pai)?;
                        *hands[winner as usize]
                            .iter()
                            .rfind(|&&id| (id >> 2) == t34 && eff_rule.is_aka_tile(id) == want_aka)
                            .or_else(|| {
                                hands[winner as usize].iter().rfind(|&&id| (id >> 2) == t34)
                            })
                            .ok_or("tsumo winning tile not in winner hand")?
                    } else {
                        last_discard_tid
                            .map(|(_, t)| t)
                            .ok_or("ron hora without last_discard_tid")?
                    };

                    let mut win_ura_tids = [0xFFu8; 5];
                    let mut win_ura_vec = Vec::new();
                    if let Some(um_arr) = ev
                        .get("ura_markers")
                        .or_else(|| ev.get("uradora_markers"))
                        .and_then(Value::as_array)
                    {
                        for (i, u) in um_arr.iter().take(5).enumerate() {
                            if let Some(us) = u.as_str() {
                                let utid = if i < ura_indicators.len() {
                                    ura_indicators[i]
                                } else {
                                    let allocated = pool.alloc(us)?;
                                    ura_indicators.push(allocated);
                                    allocated
                                };
                                win_ura_tids[i] = utid;
                                win_ura_vec.push(utid);
                            }
                        }
                    }

                    // Build 13-tile base hand (excluding win_tid) for HandEvaluator
                    let mut eval_hand = hands[winner as usize].clone();
                    if is_tsumo && let Some(p) = eval_hand.iter().position(|&x| x == win_tid) {
                        eval_hand.remove(p);
                    }
                    let core_melds: Vec<_> = melds[winner as usize]
                        .iter()
                        .filter_map(|m| m.to_core_meld(winner, np))
                        .collect();
                    let seat_wind = (winner + np - oya) % np;
                    let is_chankan = !is_tsumo
                        && matches!(
                            pending_chankan_kind,
                            Some(PendingChankanKind::Kakan | PendingChankanKind::Ankan)
                        );
                    let is_rinshan = is_tsumo && after_kan_or_kita;
                    let at_wall_end = normal_draws.len() + rinshan_draws.len()
                        >= (if is_sanma { 55 } else { 70 });
                    let cond = Conditions {
                        tsumo: is_tsumo,
                        riichi: riichi_declared[winner as usize],
                        double_riichi: double_riichi[winner as usize],
                        ippatsu: ippatsu[winner as usize],
                        player_wind: Wind::from(seat_wind),
                        round_wind: Wind::from(round_wind),
                        chankan: is_chankan,
                        haitei: is_tsumo && !is_rinshan && at_wall_end,
                        houtei: !is_tsumo && pending_chankan_kind.is_none() && at_wall_end,
                        rinshan: is_rinshan,
                        tsumo_first_turn: is_tsumo && first_turn,
                        riichi_sticks: cur_sticks,
                        honba: honba as u32,
                        kita_count: kita_tids[winner as usize].len() as u8,
                        is_sanma,
                        num_players: np,
                    };
                    let wr = if is_sanma {
                        HandEvaluator3P::with_rule(eval_hand.clone(), core_melds, eff_rule).calc(
                            win_tid,
                            dora_indicators.clone(),
                            win_ura_vec.clone(),
                            Some(cond),
                        )
                    } else {
                        HandEvaluator::with_rule(eval_hand.clone(), core_melds, eff_rule).calc(
                            win_tid,
                            dora_indicators.clone(),
                            win_ura_vec.clone(),
                            Some(cond),
                        )
                    };

                    let mut closed_counts = [0u8; 34];
                    for &id in &eval_hand {
                        closed_counts[(id >> 2) as usize] += 1;
                    }
                    closed_counts[(win_tid >> 2) as usize] += 1;
                    let decomp =
                        pack_winning_decomp(&closed_counts, &melds[winner as usize], win_tid >> 2);

                    let mut deltas = [0i32; 4];
                    if let Some(d_arr) = ev
                        .get("deltas")
                        .or_else(|| ev.get("delta"))
                        .and_then(Value::as_array)
                    {
                        for (i, d) in d_arr.iter().take(np as usize).enumerate() {
                            deltas[i] = d
                                .as_i64()
                                .unwrap_or(0)
                                .clamp(i32::MIN as i64, i32::MAX as i64)
                                as i32;
                            last_scores[i] = last_scores[i].saturating_add(deltas[i]);
                        }
                    }
                    cur_sticks = 0;

                    let all_held: Vec<u8> = eval_hand
                        .iter()
                        .copied()
                        .chain(std::iter::once(win_tid))
                        .chain(melds[winner as usize].iter().flat_map(|m| {
                            let (tids, len, _) = m.unpack_tids();
                            tids[..len].to_vec()
                        }))
                        .collect();
                    let kita_cnt = kita_tids[winner as usize].len() as u8;
                    let aka_cnt = all_held
                        .iter()
                        .filter(|&&id| eff_rule.is_aka_tile(id))
                        .count() as u8;
                    let dora_cnt = count_dora_hits(&all_held, kita_cnt, &dora_indicators, is_sanma);
                    let ura_cnt = if eff_rule.ura_dora_enabled && riichi_declared[winner as usize] {
                        count_dora_hits(&all_held, kita_cnt, &win_ura_vec, is_sanma)
                    } else {
                        0
                    };
                    let yakuman_mult = compute_yakuman_mult(&wr, &eff_rule);

                    let sw = SettlementWin {
                        winner,
                        target,
                        pao_seat: wr.pao_payer.unwrap_or(0xFF),
                        han: wr.han.min(255) as u8,
                        fu: wr.fu.min(255) as u8,
                        yakuman_mult,
                        dora_count: dora_cnt,
                        aka_count: aka_cnt,
                        ura_count: ura_cnt,
                        kita_count: kita_cnt,
                        win_tid,
                        ura_tids: win_ura_tids,
                        yaku_mask: YakuMask64::from_yaku_ids(&wr.yaku),
                        decomp,
                        deltas,
                    };
                    let s_idx = u8::try_from(settlements.len())
                        .map_err(|_| "kyoku exceeds 255 settlements")?;
                    settlements.push(KyokuSettlement::Win(sw));
                    words.push(EventWord32::hora(winner, win_tid, s_idx));
                }
                "ryukyoku" => {
                    pending_chankan_kind = None;
                    after_kan_or_kita = false;
                    let reason = DrawReason::from_mjai_reason(ev["reason"].as_str());
                    let mut tenpai_mask = 0u8;
                    if let Some(th_arr) = ev["tehais"].as_array() {
                        for (s, h) in th_arr.iter().take(np as usize).enumerate() {
                            if h.as_array().is_some_and(|a| {
                                !a.is_empty() && a.first().and_then(Value::as_str) != Some("?")
                            }) {
                                tenpai_mask |= 1u8 << s;
                            }
                        }
                    } else {
                        // Compute tenpai mask via LUT wait_mask_34!
                        let lut = arena_rules::mahjax_lut::luts();
                        for s in 0..(np as usize) {
                            let mut c34 = [0u8; 34];
                            for &id in &hands[s] {
                                c34[(id >> 2) as usize] += 1;
                            }
                            let mut own = c34;
                            for m in &melds[s] {
                                let (tids, len, _) = m.unpack_tids();
                                for &tid in &tids[..len] {
                                    own[(tid >> 2) as usize] += 1;
                                }
                            }
                            let codes = arena_rules::mahjax_lut::encode34(&c34);
                            if lut.wait_mask_34(&c34, &codes, melds[s].len(), &own) != 0 {
                                tenpai_mask |= 1u8 << s;
                            }
                        }
                    }

                    let mut deltas = [0i32; 4];
                    if let Some(d_arr) = ev
                        .get("deltas")
                        .or_else(|| ev.get("delta"))
                        .and_then(Value::as_array)
                    {
                        for (i, d) in d_arr.iter().take(np as usize).enumerate() {
                            deltas[i] = d
                                .as_i64()
                                .unwrap_or(0)
                                .clamp(i32::MIN as i64, i32::MAX as i64)
                                as i32;
                            last_scores[i] = last_scores[i].saturating_add(deltas[i]);
                        }
                    }
                    let mut nagashi_mask = 0u8;
                    if reason == DrawReason::NagashiMangan {
                        for (s, &d) in deltas.iter().enumerate().take(np as usize) {
                            if d > 0 {
                                nagashi_mask |= 1u8 << s;
                            }
                        }
                    }
                    let sd = SettlementDraw {
                        reason,
                        tenpai_mask,
                        nagashi_mask,
                        deltas,
                    };
                    let s_idx = u8::try_from(settlements.len())
                        .map_err(|_| "kyoku exceeds 255 settlements")?;
                    settlements.push(KyokuSettlement::Draw(sd));
                    words.push(EventWord32::ryukyoku(s_idx, reason));
                }
                _ => {}
            }
        }

        let unused = pool.take_remaining();
        let wall_tids = build_reconstructed_wall(
            np,
            oya,
            &haipai,
            &normal_draws,
            &rinshan_draws,
            &dora_indicators,
            &ura_indicators,
            unused,
        )?;
        let init_dora = dora_indicators.into_iter().take(1).collect();

        kyokus.push(BkrKyoku {
            round_wind,
            hand_number,
            dealer: oya,
            honba,
            riichi_sticks,
            cut_dice: [0, 0],
            cut_side: 0,
            cut_stack_from_right: 0,
            init_dora_tids: init_dora,
            start_scores,
            wall_tids,
            flags: KYOKU_FLAG_RECONSTRUCTED_WALL,
            events: words,
            settlements,
        });
    }

    let end_game_ev = events.iter().rev().find(|e| e["type"] == "end_game");
    let has_end_game = end_game_ev.is_some();
    if let Some(eg) = end_game_ev {
        if let Some(sc_arr) = eg["scores"].as_array()
            && sc_arr.len() >= np as usize
        {
            for (i, v) in sc_arr.iter().take(np as usize).enumerate() {
                if let Some(sc) = v.as_i64() {
                    last_scores[i] = sc as i32;
                }
            }
        } else if let Some(d_arr) = eg
            .get("deltas")
            .or_else(|| eg.get("delta"))
            .and_then(Value::as_array)
            && d_arr.len() >= np as usize
        {
            for (i, v) in d_arr.iter().take(np as usize).enumerate() {
                if let Some(d) = v.as_i64() {
                    last_scores[i] += d as i32;
                }
            }
        }
    }
    let status = if has_end_game {
        BkrStatus::Completed
    } else {
        BkrStatus::Aborted
    };

    let mut final_ranks = [0u8; 4];
    if status == BkrStatus::Completed {
        let (ranks_0based, _) = eff_rule.compute_ranks_and_payoffs(&last_scores[..(np as usize)]);
        for (s, rk) in ranks_0based.into_iter().enumerate() {
            final_ranks[s] = (rk + 1) as u8;
        }
    }

    let mut doc = BkrDocument {
        game_mode,
        status,
        config,
        started_at_ms: 0,
        ended_at_ms: 0,
        seed: 0,
        seat_dice: [1, 1],
        rule: eff_rule,
        metadata: None,
        kyokus,
        final_scores: if status == BkrStatus::Completed {
            last_scores
        } else {
            [0; 4]
        },
        final_ranks,
        sidecar: Vec::new(),
    };
    if doc.config.include_sidecar {
        doc.sidecar = doc.materialize_sidecar_frames(doc.config.sidecar_preserves_aka)?;
    }
    Ok(doc)
}

/// Convert a Tenhou `.mjlog` XML string directly into a `.bkr` (`BKR1`) document with zero JSON overhead.
pub fn tenhou_xml_to_bkr(xml: &str, config: BkrRecorderConfig) -> Result<BkrDocument, String> {
    super::tenhou_direct::tenhou_xml_to_bkr_direct(xml, config)
}

/// Export a `.bkr` (`BKR1`) document to rule-aware MJAI JSON events.
pub fn bkr_to_mjai(doc: &BkrDocument) -> Result<Vec<Value>, String> {
    let np = doc.num_players();
    let rule = &doc.rule;
    let mut out = Vec::with_capacity(doc.total_events() + doc.kyokus.len() * 2 + 2);
    out.push(json!({"type": "start_game"}));

    let mut last_scores = [0i32; 4];
    for (k_idx, kyoku) in doc.kyokus.iter().enumerate() {
        let kf = kyoku.build_keyframe(np, rule)?;
        let mut state = BkrTableState::from_keyframe(np, *rule, k_idx as u16, &kf);

        let bakaze = match kyoku.round_wind % 4 {
            0 => "E",
            1 => "S",
            2 => "W",
            _ => "N",
        };
        let tehais: Vec<Vec<String>> = (0..(np as usize))
            .map(|s| {
                state.concealed_tids[s]
                    .iter()
                    .map(|&tid| tid_to_mjai_with_rule(tid, rule))
                    .collect()
            })
            .collect();
        let dora_marker = kyoku
            .init_dora_tids
            .first()
            .copied()
            .map(|t| tid_to_mjai_with_rule(t, rule))
            .unwrap_or_else(|| "1m".to_owned());
        let scores: Vec<i32> = kyoku.start_scores[..np as usize].to_vec();

        out.push(json!({
            "type": "start_kyoku",
            "bakaze": bakaze,
            "dora_marker": dora_marker,
            "kyoku": u16::from(kyoku.hand_number) + 1,
            "honba": kyoku.honba,
            "kyotaku": kyoku.riichi_sticks,
            "oya": kyoku.dealer,
            "scores": scores,
            "tehais": tehais,
        }));
        for &extra_dora in kyoku.init_dora_tids.iter().skip(1) {
            out.push(json!({
                "type": "dora",
                "dora_marker": tid_to_mjai_with_rule(extra_dora, rule),
            }));
        }

        for &word in &kyoku.events {
            let actor = word.actor();
            let tid = word.tid();
            match word.opcode() {
                EventOpcode::Tsumo | EventOpcode::RinshanTsumo => {
                    out.push(json!({
                        "type": "tsumo",
                        "actor": actor,
                        "pai": tid_to_mjai_with_rule(tid, rule),
                    }));
                }
                EventOpcode::Dahai => {
                    if word.dahai_riichi() {
                        out.push(json!({
                            "type": "reach",
                            "actor": actor,
                        }));
                    }
                    out.push(json!({
                        "type": "dahai",
                        "actor": actor,
                        "pai": tid_to_mjai_with_rule(tid, rule),
                        "tsumogiri": word.dahai_tsumogiri(),
                    }));
                }
                EventOpcode::RiichiAccepted => {
                    out.push(json!({
                        "type": "reach_accepted",
                        "actor": actor,
                    }));
                }
                EventOpcode::Dora => {
                    out.push(json!({
                        "type": "dora",
                        "dora_marker": tid_to_mjai_with_rule(tid, rule),
                    }));
                }
                EventOpcode::Kita => {
                    out.push(json!({
                        "type": "kita",
                        "actor": actor,
                        "pai": tid_to_mjai_with_rule(tid, rule),
                    }));
                }
                EventOpcode::Chi | EventOpcode::Pon | EventOpcode::Daiminkan => {
                    let kind = match word.opcode() {
                        EventOpcode::Chi => MeldKindCompact::Chi,
                        EventOpcode::Pon => MeldKindCompact::Pon,
                        _ => MeldKindCompact::Daiminkan,
                    };
                    let mp = MeldPack32::from_payload18(kind, word.payload18(), rule, 0);
                    let (tids, len, called_opt) = mp.unpack_tids();
                    let called = called_opt.unwrap_or(tid);
                    let target = (actor + mp.from_rel()) % np;
                    let consumed: Vec<String> = tids[..len]
                        .iter()
                        .copied()
                        .filter(|&x| x != called)
                        .map(|x| tid_to_mjai_with_rule(x, rule))
                        .collect();
                    let mtype = match kind {
                        MeldKindCompact::Chi => "chi",
                        MeldKindCompact::Pon => "pon",
                        _ => "daiminkan",
                    };
                    out.push(json!({
                        "type": mtype,
                        "actor": actor,
                        "target": target,
                        "pai": tid_to_mjai_with_rule(called, rule),
                        "consumed": consumed,
                    }));
                }
                EventOpcode::Ankan => {
                    let mp = MeldPack32::from_payload18(
                        MeldKindCompact::Ankan,
                        word.payload18(),
                        rule,
                        0,
                    );
                    let (tids, len, _) = mp.unpack_tids();
                    if len == 0 {
                        return Err("invalid Ankan payload in BKR".into());
                    }
                    let consumed: Vec<String> = tids[..len]
                        .iter()
                        .map(|&x| tid_to_mjai_with_rule(x, rule))
                        .collect();
                    out.push(json!({
                        "type": "ankan",
                        "actor": actor,
                        "pai": tid_to_mjai_with_rule(tids[0], rule),
                        "consumed": consumed,
                    }));
                }
                EventOpcode::Kakan => {
                    let mp = MeldPack32::from_payload18(
                        MeldKindCompact::Kakan,
                        word.payload18(),
                        rule,
                        0,
                    );
                    let (tids, len, added_opt) = mp.unpack_tids();
                    if len < 4 {
                        return Err("invalid Kakan payload in BKR".into());
                    }
                    let added = added_opt.unwrap_or(tids[3]);
                    let consumed: Vec<String> = tids[..3]
                        .iter()
                        .map(|&x| tid_to_mjai_with_rule(x, rule))
                        .collect();
                    out.push(json!({
                        "type": "kakan",
                        "actor": actor,
                        "pai": tid_to_mjai_with_rule(added, rule),
                        "consumed": consumed,
                    }));
                }
                EventOpcode::Hora => {
                    let s_idx = (word.payload18() & 0xFF) as usize;
                    let Some(KyokuSettlement::Win(sw)) = kyoku.settlements.get(s_idx) else {
                        return Err("Hora event references invalid settlement index".into());
                    };
                    let ura_markers: Vec<String> = sw
                        .ura_tids
                        .iter()
                        .copied()
                        .filter(|&u| u < 136)
                        .map(|u| tid_to_mjai_with_rule(u, rule))
                        .collect();
                    let deltas: Vec<i32> = sw.deltas[..np as usize].to_vec();
                    out.push(json!({
                        "type": "hora",
                        "actor": sw.winner,
                        "target": sw.target,
                        "pai": tid_to_mjai_with_rule(sw.win_tid, rule),
                        "ura_markers": ura_markers,
                        "deltas": deltas,
                    }));
                }
                EventOpcode::Ryukyoku => {
                    let s_idx = (word.payload18() & 0xFF) as usize;
                    let Some(KyokuSettlement::Draw(sd)) = kyoku.settlements.get(s_idx) else {
                        return Err("Ryukyoku event references invalid settlement index".into());
                    };
                    let tehais_end: Vec<Vec<String>> = (0..(np as usize))
                        .map(|s| {
                            if ((sd.tenpai_mask >> s) & 1) != 0 {
                                state.concealed_tids[s]
                                    .iter()
                                    .map(|&id| tid_to_mjai_with_rule(id, rule))
                                    .collect()
                            } else {
                                vec!["?".to_owned(); state.concealed_tids[s].len()]
                            }
                        })
                        .collect();
                    let deltas: Vec<i32> = sd.deltas[..np as usize].to_vec();
                    let mut obj = json!({
                        "type": "ryukyoku",
                        "deltas": deltas,
                        "tehais": tehais_end,
                    });
                    if let Some(rs) = sd.reason.to_mjai_reason() {
                        obj["reason"] = json!(rs);
                    }
                    out.push(obj);
                }
                EventOpcode::CallPassMeta | EventOpcode::TimeExt | EventOpcode::KyokuStart => {}
            }
            state.step_word(word, &kyoku.settlements)?;
        }

        last_scores = state.scores;
        out.push(json!({"type": "end_kyoku"}));
    }

    if doc.status == BkrStatus::Completed {
        let scores: Vec<i32> = doc.final_scores[..np as usize].to_vec();
        let deltas: Vec<i32> = (0..(np as usize))
            .map(|s| doc.final_scores[s].saturating_sub(last_scores[s]))
            .collect();
        out.push(json!({
            "type": "end_game",
            "deltas": deltas,
            "scores": scores,
        }));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mjai_to_bkr_supports_aliases_kita_ippatsu_and_real_dora_counts() {
        // 3P hand: seat 1 declares riichi waiting on N (4z); seat 2 extracts kita N and seat 1 robs it.
        // Official Tenhou rule: ippatsu is preserved and chankan is NOT awarded.
        // Initial dora_marker = "W" (3z -> dora N/4z), uradora_markers = ["9m"] (dora 1m, 0 hits).
        let events = vec![
            json!({"type": "start_game"}),
            json!({
                "type": "start_kyoku",
                "bakaze": "E",
                "kyoku": 1,
                "honba": 0,
                "kyoutaku": 2,
                "oya": 0,
                "dora_marker": "W",
                "scores": [35000, 35000, 35000],
                "tehais": [
                    ["1m","1m","9m","9m","1p","1p","2p","3p","4p","6p","7p","1s","1s"],
                    ["2p","3p","4p","5p","6p","7p","2s","3s","4s","5s","6s","7s","N"],
                    ["8p","8p","9p","9p","8s","8s","9s","9s","E","E","S","S","P"]
                ]
            }),
            json!({"type": "tsumo", "actor": 0, "pai": "E"}),
            json!({"type": "dahai", "actor": 0, "pai": "E", "tsumogiri": true}),
            json!({"type": "tsumo", "actor": 1, "pai": "S"}),
            json!({"type": "reach", "actor": 1}),
            json!({"type": "dahai", "actor": 1, "pai": "S", "tsumogiri": true}),
            json!({"type": "reach_accepted", "actor": 1}),
            json!({"type": "tsumo", "actor": 2, "pai": "N"}),
            json!({"type": "kita", "actor": 2, "pai": "N"}),
            json!({
                "type": "hora",
                "actor": 1,
                "target": 2,
                "pai": "N",
                "uradora_markers": ["9m"],
                "delta": [0, 10000, -8000]
            }),
            json!({"type": "end_kyoku"}),
            json!({"type": "end_game", "scores": [35000, 44000, 27000]}),
        ];
        // No red fives appeared anywhere -> auto-detected zero-aka rule.
        let doc = mjai_to_bkr(&events, None, BkrRecorderConfig::compact_selfplay()).unwrap();
        assert_eq!(
            (doc.rule.aka_man, doc.rule.aka_pin, doc.rule.aka_sou),
            (0, 0, 0)
        );
        let k = &doc.kyokus[0];
        assert_eq!(k.riichi_sticks, 2);
        let KyokuSettlement::Win(sw) = k.settlements[0] else {
            panic!("expected Win settlement");
        };
        assert_eq!(sw.deltas[..3], [0, 10000, -8000]);
        assert_eq!(sw.dora_count, 2);
        assert_eq!(sw.ura_count, 0);
        assert_ne!(sw.yaku_mask.0 & (1u64 << yaku::ID_IPPATSU), 0);
        assert_eq!(sw.yaku_mask.0 & (1u64 << yaku::ID_CHANKAN), 0);
    }

    #[test]
    fn mjai_to_bkr_handles_kan_alias_rinshan_after_dora_and_open_noten_len() {
        let events = vec![
            json!({"type": "start_game"}),
            json!({
                "type": "start_kyoku",
                "bakaze": "E",
                "kyoku": 1,
                "honba": 0,
                "kyotaku": 0,
                "oya": 0,
                "dora_marker": "1p",
                "scores": [25000, 25000, 25000, 25000],
                "tehais": [
                    ["1m","1m","1m","2p","3p","4p","5p","6p","7p","2s","3s","4s","E"],
                    ["1m","9m","9m","9p","9p","9s","9s","S","S","W","W","N","N"],
                    ["2m","3m","4m","5m","6m","7m","8m","2p","3p","4p","6s","7s","8s"],
                    ["2m","3m","4m","5mr","6m","7m","8m","5p","6p","7p","6s","7s","8s"]
                ]
            }),
            json!({"type": "tsumo", "actor": 0, "pai": "1s"}),
            json!({"type": "dahai", "actor": 0, "pai": "1s", "tsumogiri": true}),
            json!({"type": "tsumo", "actor": 1, "pai": "P"}),
            json!({"type": "dahai", "actor": 1, "pai": "1m", "tsumogiri": false}),
            json!({"type": "kan", "actor": 0, "target": 1, "pai": "1m", "consumed": ["1m","1m","1m"]}),
            json!({"type": "dora", "dora_marker": "2p"}),
            json!({"type": "tsumo", "actor": 0, "pai": "E"}),
            json!({"type": "dahai", "actor": 0, "pai": "2p", "tsumogiri": false}),
            json!({"type": "ryukyoku", "delta": [0, 0, 0, 0], "tehais": [[], [], [], []]}),
            json!({"type": "end_kyoku"}),
            json!({"type": "end_game", "scores": [25000, 25000, 25000, 25000]}),
        ];
        let doc = mjai_to_bkr(&events, None, BkrRecorderConfig::compact_selfplay()).unwrap();
        assert_eq!(doc.rule.aka_man, 1);
        assert!(
            doc.kyokus[0]
                .events
                .iter()
                .any(|w| w.opcode() == EventOpcode::Daiminkan)
        );
        let exported = bkr_to_mjai(&doc).unwrap();
        let ryu = exported.iter().find(|e| e["type"] == "ryukyoku").unwrap();
        assert_eq!(ryu["tehais"][0].as_array().unwrap().len(), 10);
        assert_eq!(ryu["tehais"][1].as_array().unwrap().len(), 13);
    }

    #[test]
    fn mjai_to_bkr_clears_ippatsu_when_riichi_declaration_discard_is_called() {
        let events = vec![
            json!({"type": "start_game"}),
            json!({
                "type": "start_kyoku",
                "bakaze": "E",
                "kyoku": 1,
                "honba": 0,
                "kyotaku": 0,
                "oya": 0,
                "dora_marker": "1m",
                "scores": [35000, 35000, 35000],
                "tehais": [
                    ["1p","2p","3p","4p","5p","6p","7p","8p","9p","1s","2s","3s","9m"],
                    ["1p","2p","3p","4p","5p","6p","7p","8p","9p","1s","2s","3s","S"],
                    ["E","E","S","S","W","W","N","N","P","P","F","F","4s"]
                ]
            }),
            json!({"type": "tsumo", "actor": 0, "pai": "E"}),
            json!({"type": "reach", "actor": 0}),
            json!({"type": "dahai", "actor": 0, "pai": "E", "tsumogiri": true}),
            json!({"type": "pon", "actor": 2, "target": 0, "pai": "E", "consumed": ["E", "E"]}),
            json!({"type": "reach_accepted", "actor": 0}),
            json!({"type": "dahai", "actor": 2, "pai": "4s", "tsumogiri": false}),
            json!({"type": "tsumo", "actor": 0, "pai": "9m"}),
            json!({"type": "hora", "actor": 0, "target": 0, "pai": "9m", "deltas": [12000, -6000, -6000]}),
            json!({"type": "end_kyoku"}),
            json!({"type": "end_game", "scores": [46000, 29000, 29000]}),
        ];
        let doc = mjai_to_bkr(&events, None, BkrRecorderConfig::compact_selfplay()).unwrap();
        let KyokuSettlement::Win(sw) = doc.kyokus[0].settlements[0] else {
            panic!("expected Win settlement");
        };
        assert_ne!(sw.yaku_mask.0 & (1u64 << yaku::ID_DOUBLE_RIICHI), 0);
        assert_eq!(sw.yaku_mask.0 & (1u64 << yaku::ID_IPPATSU), 0);
    }

    #[test]
    fn bkr_to_mjai_emits_additional_initial_dora_markers() {
        let events = vec![
            json!({"type": "start_game"}),
            json!({
                "type": "start_kyoku",
                "bakaze": "E",
                "kyoku": 1,
                "honba": 0,
                "kyotaku": 0,
                "oya": 0,
                "dora_marker": "1m",
                "scores": [25000, 25000, 25000, 25000],
                "tehais": [
                    ["1m","2m","3m","4m","5m","6m","7m","8m","9m","1p","2p","3p","E"],
                    ["1p","2p","3p","4p","5p","6p","7p","8p","9p","1s","2s","3s","S"],
                    ["1s","2s","3s","4s","5s","6s","7s","8s","9s","E","S","W","N"],
                    ["2m","3m","4m","5p","6p","7p","4s","5s","6s","P","P","F","F"]
                ]
            }),
            json!({"type": "ryukyoku", "delta": [0, 0, 0, 0], "tehais": [[], [], [], []]}),
            json!({"type": "end_kyoku"}),
            json!({"type": "end_game", "scores": [25000, 25000, 25000, 25000]}),
        ];
        let mut doc = mjai_to_bkr(&events, None, BkrRecorderConfig::compact_selfplay()).unwrap();
        // Inject a 2nd initial dora indicator (e.g. from Tenhou XML seed with multiple initial doras).
        doc.kyokus[0].init_dora_tids.push(40); // 2p
        let exported = bkr_to_mjai(&doc).unwrap();
        let sk_idx = exported
            .iter()
            .position(|e| e["type"] == "start_kyoku")
            .unwrap();
        assert_eq!(exported[sk_idx]["dora_marker"], "1m");
        assert_eq!(exported[sk_idx + 1]["type"], "dora");
        assert_eq!(exported[sk_idx + 1]["dora_marker"], "2p");
    }
}
