//! Canonical MJAI / BKR converter for Riichi City (麻雀一番街 / 掌心麻将) JSON replays.
//!
//! Supports both raw `{"handRecord": [...]}` payloads and API-wrapped
//! `{"code": 0, "data": {"handRecord": [...]}}` responses, for 4-player and 3-player games.

use std::collections::HashMap;

use arena_lut::rule::GameRule;
use serde_json::{Map, Value, json};

use crate::bkr::{BkrDocument, BkrRecorderConfig, mjai_to_bkr};

const HONORS: [&str; 7] = ["E", "S", "W", "N", "P", "F", "C"];

/// Decoded Riichi City conversion result.
#[derive(Debug, Clone)]
pub struct RiichiCityReplay {
    pub events: Vec<Value>,
    pub names: Vec<String>,
    pub player_count: usize,
}

/// Quick structural check for a Riichi City JSON replay payload.
pub fn is_riichicity_json(text: &str) -> bool {
    let trimmed = text.trim_start();
    if !trimmed.starts_with('{') {
        return false;
    }
    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        return false;
    };
    extract_hand_records(&val).is_some()
}

/// Convert a Riichi City (`zx_id`) tile code to a canonical MJAI tile string.
pub fn zxid_to_mjai(zx_id: i64) -> Result<String, String> {
    match zx_id {
        0x01..=0x09 => Ok(format!("{}p", zx_id & 0x0F)),
        0x11..=0x19 => Ok(format!("{}s", zx_id & 0x0F)),
        0x21..=0x29 => Ok(format!("{}m", zx_id & 0x0F)),
        0x31 | 0x41 | 0x51 | 0x61 | 0x71 | 0x81 | 0x91 => {
            let idx = ((zx_id >> 4) - 3) as usize;
            Ok(HONORS[idx].to_owned())
        }
        0x105 => Ok("5pr".to_owned()),
        0x115 => Ok("5sr".to_owned()),
        0x125 => Ok("5mr".to_owned()),
        _ => Err(format!("invalid Riichi City tile id: 0x{zx_id:x} ({zx_id})")),
    }
}

fn tile_kind(mj: &str) -> &str {
    if mj.len() == 3 && mj.ends_with('r') {
        &mj[..2]
    } else {
        mj
    }
}

fn extract_hand_records(root: &Value) -> Option<&[Value]> {
    if let Some(arr) = root.get("handRecord").and_then(Value::as_array) {
        if !arr.is_empty() {
            return Some(arr.as_slice());
        }
    }
    if let Some(data) = root.get("data") {
        if let Some(arr) = data.get("handRecord").and_then(Value::as_array) {
            if !arr.is_empty() {
                return Some(arr.as_slice());
            }
        }
    }
    None
}

fn parse_event_data(raw: Option<&Value>) -> Result<Value, String> {
    match raw {
        Some(Value::Object(obj)) => Ok(Value::Object(obj.clone())),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(Value::Object(Map::new()))
            } else {
                serde_json::from_str::<Value>(trimmed)
                    .map_err(|e| format!("invalid Riichi City event data JSON: {e}"))
            }
        }
        None | Some(Value::Null) => Ok(Value::Object(Map::new())),
        _ => Err("unsupported Riichi City event data field".to_owned()),
    }
}

fn quan_feng_to_bakaze(quan_feng: i64) -> Result<&'static str, String> {
    match quan_feng {
        0x31 | 0 => Ok("E"),
        0x41 | 1 => Ok("S"),
        0x51 | 2 => Ok("W"),
        0x61 | 3 => Ok("N"),
        _ => Err(format!("invalid Riichi City quanFeng: {quan_feng}")),
    }
}

/// Convert a Riichi City JSON replay string into canonical MJAI events.
pub fn riichicity_json_to_mjai(json_text: &str) -> Result<RiichiCityReplay, String> {
    let root: Value = serde_json::from_str(json_text)
        .map_err(|e| format!("invalid Riichi City JSON: {e}"))?;
    let hand_records = extract_hand_records(&root)
        .ok_or_else(|| "Riichi City JSON missing non-empty handRecord array".to_owned())?;

    let first_players = hand_records[0]
        .get("players")
        .and_then(Value::as_array)
        .ok_or_else(|| "Riichi City handRecord[0] missing players".to_owned())?;
    let player_count = first_players.len();
    if player_count != 3 && player_count != 4 {
        return Err(format!(
            "only 3-player or 4-player Riichi City replays are supported, got {player_count}"
        ));
    }

    let mut pos_to_uid = vec![0i64; player_count];
    let mut uid_to_name: HashMap<i64, String> = HashMap::with_capacity(player_count);
    let mut initial_total_points: i64 = 0;

    for (idx, p) in first_players.iter().enumerate() {
        let uid = p
            .get("userId")
            .and_then(Value::as_i64)
            .ok_or_else(|| "Riichi City player missing userId".to_owned())?;
        let pos = p
            .get("position")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(idx);
        if pos >= player_count {
            return Err(format!("Riichi City player position out of range: {pos}"));
        }
        let name = p
            .get("nickname")
            .and_then(Value::as_str)
            .map(|s| s.trim().chars().take(128).collect::<String>())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Player {pos}"));
        let pts = p
            .get("points")
            .and_then(Value::as_i64)
            .unwrap_or(if player_count == 3 { 35_000 } else { 25_000 });
        pos_to_uid[pos] = uid;
        uid_to_name.insert(uid, name);
        initial_total_points += pts;
    }

    // Determine East-1 dealer (seat 0) from the first draw event (eventType == 2) or handEventRecord dealer.
    let first_dealer_uid = hand_records[0]
        .get("handEventRecord")
        .and_then(Value::as_array)
        .and_then(|evs| {
            evs.iter()
                .find(|e| e.get("eventType").and_then(Value::as_i64) == Some(2))
                .and_then(|e| e.get("userId").and_then(Value::as_i64))
        })
        .unwrap_or(pos_to_uid[0]);

    let first_pos = pos_to_uid
        .iter()
        .position(|&u| u == first_dealer_uid)
        .unwrap_or(0);
    let mut seat_uids = Vec::with_capacity(player_count);
    for i in 0..player_count {
        seat_uids.push(pos_to_uid[(first_pos + i) % player_count]);
    }
    let names: Vec<String> = seat_uids
        .iter()
        .enumerate()
        .map(|(s, uid)| {
            uid_to_name
                .get(uid)
                .cloned()
                .unwrap_or_else(|| format!("Player {s}"))
        })
        .collect();

    let seat_of = |uid: i64| -> Result<usize, String> {
        seat_uids
            .iter()
            .position(|&u| u == uid)
            .ok_or_else(|| format!("unknown Riichi City userId: {uid}"))
    };

    let mut events: Vec<Value> = Vec::with_capacity(hand_records.len() * 80);
    events.push(json!({
        "type": "start_game",
        "names": names,
        "aka_flag": true,
    }));

    for record in hand_records {
        let bakaze = quan_feng_to_bakaze(
            record
                .get("quanFeng")
                .and_then(Value::as_i64)
                .unwrap_or(0x31),
        )?;
        let chang_ci_1based = record
            .get("changCi")
            .and_then(Value::as_i64)
            .unwrap_or(1);
        if chang_ci_1based < 1 || chang_ci_1based as usize > player_count {
            return Err(format!("invalid Riichi City changCi: {chang_ci_1based}"));
        }
        let oya = (chang_ci_1based - 1) as usize;
        let honba = record
            .get("benChangNum")
            .and_then(Value::as_i64)
            .unwrap_or(0);

        let rec_players = record
            .get("players")
            .and_then(Value::as_array)
            .ok_or_else(|| "Riichi City handRecord missing players".to_owned())?;
        let mut scores = vec![0i64; player_count];
        let mut sum_points = 0i64;
        for p in rec_players {
            let uid = p
                .get("userId")
                .and_then(Value::as_i64)
                .ok_or_else(|| "Riichi City player missing userId".to_owned())?;
            let pts = p.get("points").and_then(Value::as_i64).unwrap_or(0);
            let s = seat_of(uid)?;
            scores[s] = pts;
            sum_points += pts;
        }
        let kyotaku = ((initial_total_points - sum_points).max(0)) / 1000;

        // Parse dora / ura indicators from paiShan
        let pai_shan = record
            .get("paiShan")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut dora_markers: Vec<String> = Vec::new();
        let mut ura_markers: Vec<String> = Vec::new();
        let ps_len = pai_shan.len();
        for offset in [5usize, 7, 9, 11, 13] {
            if ps_len >= offset {
                if let Some(id) = pai_shan[ps_len - offset].as_i64() {
                    if let Ok(t) = zxid_to_mjai(id) {
                        dora_markers.push(t);
                    }
                }
            }
        }
        for offset in [6usize, 8, 10, 12, 14] {
            if ps_len >= offset {
                if let Some(id) = pai_shan[ps_len - offset].as_i64() {
                    if let Ok(t) = zxid_to_mjai(id) {
                        ura_markers.push(t);
                    }
                }
            }
        }
        let initial_dora = dora_markers
            .first()
            .cloned()
            .unwrap_or_else(|| "1m".to_owned());

        let hand_events = record
            .get("handEventRecord")
            .and_then(Value::as_array)
            .ok_or_else(|| "Riichi City handRecord missing handEventRecord".to_owned())?;

        // First pass: collect initial 13-tile hands (eventType == 1) and dealer's 14th tile.
        let mut tehais: Vec<Vec<String>> = vec![Vec::new(); player_count];
        let mut dealer_first_draw: Option<String> = None;

        for ev in hand_events {
            if ev.get("eventType").and_then(Value::as_i64) == Some(1) {
                let uid = ev
                    .get("userId")
                    .and_then(Value::as_i64)
                    .ok_or_else(|| "Riichi City deal event missing userId".to_owned())?;
                let seat = seat_of(uid)?;
                let data = parse_event_data(ev.get("data"))?;
                let raw_cards = data
                    .get("hand_cards")
                    .and_then(Value::as_array)
                    .ok_or_else(|| "Riichi City deal event missing hand_cards".to_owned())?;
                let mut cards = Vec::with_capacity(raw_cards.len());
                for c in raw_cards {
                    let id = c
                        .as_i64()
                        .ok_or_else(|| "invalid tile in hand_cards".to_owned())?;
                    cards.push(zxid_to_mjai(id)?);
                }
                if seat == oya && cards.len() == 14 {
                    dealer_first_draw = cards.pop();
                }
                tehais[seat] = cards;
            }
        }

        events.push(json!({
            "type": "start_kyoku",
            "bakaze": bakaze,
            "kyoku": oya + 1,
            "honba": honba,
            "kyotaku": kyotaku,
            "oya": oya,
            "scores": scores,
            "dora_marker": initial_dora,
            "tehais": tehais,
        }));

        let mut hand_lens = vec![13usize; player_count];
        let mut pons: Vec<Vec<Vec<String>>> = vec![Vec::new(); player_count];
        let mut pending_riichi_actor: Option<usize> = None;
        let mut last_discard_actor: Option<usize> = None;
        let mut last_in_card: Option<String> = None;
        let mut dora_revealed: usize = 1;
        let mut kyoku_closed = false;

        if let Some(first_tile) = dealer_first_draw {
            last_in_card = Some(first_tile.clone());
            events.push(json!({
                "type": "tsumo",
                "actor": oya,
                "pai": first_tile,
            }));
        }

        let flush_riichi = |pending: &mut Option<usize>, out: &mut Vec<Value>| {
            if let Some(r_actor) = pending.take() {
                out.push(json!({"type": "reach_accepted", "actor": r_actor}));
            }
        };

        for ev in hand_events {
            let ev_type = ev.get("eventType").and_then(Value::as_i64).unwrap_or(-1);
            let data = parse_event_data(ev.get("data"))?;

            match ev_type {
                1 | 3 | 6 | 8 | 9 | 11 => {}
                2 => {
                    let in_id = data.get("in_card").and_then(Value::as_i64).unwrap_or(0);
                    if in_id == 0 {
                        continue;
                    }
                    flush_riichi(&mut pending_riichi_actor, &mut events);
                    let uid = ev
                        .get("userId")
                        .and_then(Value::as_i64)
                        .ok_or_else(|| "Riichi City draw event missing userId".to_owned())?;
                    let actor = seat_of(uid)?;
                    let pai = zxid_to_mjai(in_id)?;
                    last_in_card = Some(pai.clone());
                    last_discard_actor = None;
                    events.push(json!({"type": "tsumo", "actor": actor, "pai": pai}));
                }
                4 => {
                    let uid = ev
                        .get("userId")
                        .and_then(Value::as_i64)
                        .ok_or_else(|| "Riichi City action event missing userId".to_owned())?;
                    let actor = seat_of(uid)?;
                    let action = data.get("action").and_then(Value::as_i64).unwrap_or(-1);

                    match action {
                        11 => {
                            // Discard
                            flush_riichi(&mut pending_riichi_actor, &mut events);
                            let card_id = data
                                .get("card")
                                .and_then(Value::as_i64)
                                .ok_or_else(|| "Riichi City discard missing card".to_owned())?;
                            let pai = zxid_to_mjai(card_id)?;
                            let tsumogiri = match data.get("move_cards_pos").and_then(Value::as_array)
                            {
                                None => true,
                                Some(pos_arr) => {
                                    last_in_card.is_some()
                                        && pos_arr
                                            .first()
                                            .and_then(Value::as_u64)
                                            .map(|p| p as usize == hand_lens[actor] + 1)
                                            .unwrap_or(false)
                                }
                            };
                            let is_riichi = data
                                .get("is_li_zhi")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            if is_riichi {
                                events.push(json!({"type": "reach", "actor": actor}));
                                pending_riichi_actor = Some(actor);
                            }
                            events.push(json!({
                                "type": "dahai",
                                "actor": actor,
                                "pai": pai,
                                "tsumogiri": tsumogiri,
                            }));
                            last_discard_actor = Some(actor);
                            last_in_card = None;
                        }
                        2 | 3 | 4 => {
                            // Chi
                            flush_riichi(&mut pending_riichi_actor, &mut events);
                            hand_lens[actor] = hand_lens[actor].saturating_sub(3);
                            let card_id = data
                                .get("card")
                                .and_then(Value::as_i64)
                                .ok_or_else(|| "Riichi City chi missing card".to_owned())?;
                            let pai = zxid_to_mjai(card_id)?;
                            let consumed = parse_group_cards(&data)?;
                            let target = last_discard_actor
                                .unwrap_or((actor + player_count - 1) % player_count);
                            events.push(json!({
                                "type": "chi",
                                "actor": actor,
                                "target": target,
                                "pai": pai,
                                "consumed": consumed,
                            }));
                            last_discard_actor = None;
                            last_in_card = None;
                        }
                        5 => {
                            // Pon
                            flush_riichi(&mut pending_riichi_actor, &mut events);
                            hand_lens[actor] = hand_lens[actor].saturating_sub(3);
                            let card_id = data
                                .get("card")
                                .and_then(Value::as_i64)
                                .ok_or_else(|| "Riichi City pon missing card".to_owned())?;
                            let pai = zxid_to_mjai(card_id)?;
                            let consumed = parse_group_cards(&data)?;
                            let target = last_discard_actor
                                .unwrap_or((actor + player_count - 1) % player_count);
                            let mut pon_tiles = consumed.clone();
                            pon_tiles.push(pai.clone());
                            pons[actor].push(pon_tiles);
                            events.push(json!({
                                "type": "pon",
                                "actor": actor,
                                "target": target,
                                "pai": pai,
                                "consumed": consumed,
                            }));
                            last_discard_actor = None;
                            last_in_card = None;
                        }
                        6 => {
                            // Daiminkan
                            flush_riichi(&mut pending_riichi_actor, &mut events);
                            hand_lens[actor] = hand_lens[actor].saturating_sub(3);
                            let card_id = data
                                .get("card")
                                .and_then(Value::as_i64)
                                .ok_or_else(|| "Riichi City daiminkan missing card".to_owned())?;
                            let pai = zxid_to_mjai(card_id)?;
                            let consumed = parse_group_cards(&data)?;
                            let target = last_discard_actor
                                .unwrap_or((actor + player_count - 1) % player_count);
                            events.push(json!({
                                "type": "daiminkan",
                                "actor": actor,
                                "target": target,
                                "pai": pai,
                                "consumed": consumed,
                            }));
                            last_discard_actor = None;
                            last_in_card = None;
                        }
                        8 => {
                            // Ankan
                            flush_riichi(&mut pending_riichi_actor, &mut events);
                            hand_lens[actor] = hand_lens[actor].saturating_sub(3);
                            let card_id = data
                                .get("card")
                                .and_then(Value::as_i64)
                                .ok_or_else(|| "Riichi City ankan missing card".to_owned())?;
                            let pai = zxid_to_mjai(card_id)?;
                            let mut consumed = vec![pai];
                            consumed.extend(parse_group_cards(&data)?);
                            events.push(json!({
                                "type": "ankan",
                                "actor": actor,
                                "consumed": consumed,
                            }));
                            last_discard_actor = None;
                            last_in_card = None;
                        }
                        9 => {
                            // Kakan
                            flush_riichi(&mut pending_riichi_actor, &mut events);
                            let card_id = data
                                .get("card")
                                .and_then(Value::as_i64)
                                .ok_or_else(|| "Riichi City kakan missing card".to_owned())?;
                            let pai = zxid_to_mjai(card_id)?;
                            let kind = tile_kind(&pai);
                            let consumed = if let Some(pos) = pons[actor]
                                .iter()
                                .position(|p| !p.is_empty() && tile_kind(&p[0]) == kind)
                            {
                                pons[actor].remove(pos)
                            } else {
                                vec![kind.to_owned(); 3]
                            };
                            events.push(json!({
                                "type": "kakan",
                                "actor": actor,
                                "pai": pai,
                                "consumed": consumed,
                            }));
                            last_discard_actor = None;
                            last_in_card = None;
                        }
                        12 => {
                            // Kita (3P Pei extraction)
                            flush_riichi(&mut pending_riichi_actor, &mut events);
                            events.push(json!({
                                "type": "kita",
                                "actor": actor,
                                "pai": "N",
                            }));
                            last_discard_actor = None;
                            last_in_card = None;
                        }
                        7 | 10 => {
                            // Ron / Tsumo declaration; settlement handled in eventType == 5
                        }
                        _ => {}
                    }
                }
                7 => {
                    // New dora indicator revealed
                    let marker = data
                        .get("card")
                        .or_else(|| data.get("bao_pai"))
                        .and_then(Value::as_i64)
                        .and_then(|id| zxid_to_mjai(id).ok())
                        .or_else(|| dora_markers.get(dora_revealed).cloned());
                    if let Some(m) = marker {
                        dora_revealed += 1;
                        events.push(json!({"type": "dora", "dora_marker": m}));
                    }
                }
                5 => {
                    // Round settlement
                    let end_type = data.get("end_type").and_then(Value::as_i64).unwrap_or(7);
                    let mut deltas = vec![0i64; player_count];
                    if let Some(profits) = data.get("user_profit").and_then(Value::as_array) {
                        for p in profits {
                            if let (Some(uid), Some(delta)) = (
                                p.get("user_id").and_then(Value::as_i64),
                                p.get("point_profit").and_then(Value::as_i64),
                            ) {
                                if let Ok(s) = seat_of(uid) {
                                    deltas[s] = delta;
                                }
                            }
                        }
                    }

                    match end_type {
                        0 => {
                            // Ron (single or multi-ron)
                            pending_riichi_actor = None;
                            let target = last_discard_actor.unwrap_or_else(|| {
                                deltas
                                    .iter()
                                    .position(|&d| d < 0)
                                    .unwrap_or(0)
                            });
                            let winners: Vec<usize> = deltas
                                .iter()
                                .enumerate()
                                .filter_map(|(i, &d)| (d > 0).then_some(i))
                                .collect();
                            if winners.is_empty() {
                                events.push(json!({
                                    "type": "hora",
                                    "actor": target,
                                    "target": target,
                                    "deltas": deltas,
                                }));
                            } else {
                                for (w_idx, &w) in winners.iter().enumerate() {
                                    let mut ev_h = Map::new();
                                    ev_h.insert("type".to_owned(), json!("hora"));
                                    ev_h.insert("actor".to_owned(), json!(w));
                                    ev_h.insert("target".to_owned(), json!(target));
                                    if w_idx == winners.len() - 1 {
                                        ev_h.insert("deltas".to_owned(), json!(deltas));
                                    }
                                    if !ura_markers.is_empty() {
                                        let ura_slice =
                                            &ura_markers[..dora_revealed.min(ura_markers.len())];
                                        ev_h.insert("ura_markers".to_owned(), json!(ura_slice));
                                    }
                                    events.push(Value::Object(ev_h));
                                }
                            }
                        }
                        1 => {
                            // Tsumo
                            flush_riichi(&mut pending_riichi_actor, &mut events);
                            let winner = deltas
                                .iter()
                                .position(|&d| d > 0)
                                .unwrap_or(0);
                            let mut ev_h = Map::new();
                            ev_h.insert("type".to_owned(), json!("hora"));
                            ev_h.insert("actor".to_owned(), json!(winner));
                            ev_h.insert("target".to_owned(), json!(winner));
                            ev_h.insert("deltas".to_owned(), json!(deltas));
                            if !ura_markers.is_empty() {
                                let ura_slice =
                                    &ura_markers[..dora_revealed.min(ura_markers.len())];
                                ev_h.insert("ura_markers".to_owned(), json!(ura_slice));
                            }
                            events.push(Value::Object(ev_h));
                        }
                        _ => {
                            // Ryukyoku (exhaustive or abortive draw)
                            flush_riichi(&mut pending_riichi_actor, &mut events);
                            events.push(json!({
                                "type": "ryukyoku",
                                "deltas": deltas,
                            }));
                        }
                    }
                    events.push(json!({"type": "end_kyoku"}));
                    kyoku_closed = true;
                }
                _ => {}
            }
        }

        if !kyoku_closed {
            events.push(json!({"type": "end_kyoku"}));
        }
    }

    events.push(json!({"type": "end_game"}));
    Ok(RiichiCityReplay {
        events,
        names,
        player_count,
    })
}

fn parse_group_cards(data: &Value) -> Result<Vec<String>, String> {
    let Some(arr) = data.get("group_cards").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for c in arr {
        let id = c
            .as_i64()
            .ok_or_else(|| "invalid tile in group_cards".to_owned())?;
        out.push(zxid_to_mjai(id)?);
    }
    Ok(out)
}

/// Convert a Riichi City JSON replay string directly into a `BkrDocument`.
pub fn riichicity_json_to_bkr(
    json_text: &str,
    rule: Option<GameRule>,
    config: BkrRecorderConfig,
) -> Result<BkrDocument, String> {
    let parsed = riichicity_json_to_mjai(json_text)?;
    mjai_to_bkr(&parsed.events, rule, config)
}
