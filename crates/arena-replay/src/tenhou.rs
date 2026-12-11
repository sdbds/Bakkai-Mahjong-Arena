//! Tenhou replay parsers:
//! 1. Tenhou JSONL archive lines (`{"game_id": "...", "log": "..."}`) -> MJAI events.
//! 2. Native Tenhou `<mjloggm>` XML logs (`<INIT .../>`, `<T...>`, `<D...>`, `<N .../>`, `<AGARI .../>`, `<RYUUKYOKU .../>`) -> MJAI events.

use arena_lut::parser::tid_to_mjai_with_rule;
use arena_lut::rule::GameRule;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::bkr::TenhouGoType;
use crate::mjai::parse_mjai_jsonl;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TenhouArchiveGame {
    pub game_id: String,
    pub events: Vec<Value>,
}

/// Parse one Tenhou MJAI JSONL archive row (`{"game_id": "...", "log": "..."}`).
pub fn parse_tenhou_archive_line(line: &str) -> Result<TenhouArchiveGame, String> {
    let row: Value =
        serde_json::from_str(line).map_err(|e| format!("invalid archive JSON: {e}"))?;
    let game_id = row["game_id"].as_str().ok_or("missing game_id")?.to_owned();
    let log = row["log"].as_str().ok_or("missing log")?;
    let events = parse_mjai_jsonl(log)?;
    Ok(TenhouArchiveGame { game_id, events })
}

fn parse_attr<'a>(tag: &'a str, key: &str) -> Option<&'a str> {
    let bytes = tag.as_bytes();
    let kbytes = key.as_bytes();
    let klen = kbytes.len();
    let mut i = 0usize;
    while i + klen + 2 <= bytes.len() {
        if &bytes[i..i + klen] == kbytes
            && bytes[i + klen] == b'='
            && bytes[i + klen + 1] == b'"'
            && (i == 0 || bytes[i - 1].is_ascii_whitespace())
        {
            let start = i + klen + 2;
            let end = tag[start..].find('"')? + start;
            return Some(&tag[start..end]);
        }
        i += 1;
    }
    None
}

fn checked_seat(who: u8, num_players: u8, field: &str) -> Result<u8, String> {
    if who >= num_players {
        return Err(format!(
            "invalid Tenhou seat {field}={who} for {num_players}P"
        ));
    }
    Ok(who)
}

fn parse_sc_deltas(sc: &str, num_players: usize) -> Result<Vec<i32>, String> {
    let tokens: Vec<&str> = sc.split(',').collect();
    if !tokens.len().is_multiple_of(2) {
        return Err(format!(
            "malformed Tenhou sc attribute (odd token count): {sc}"
        ));
    }
    let mut deltas = Vec::with_capacity(tokens.len() / 2);
    for pair in tokens.chunks_exact(2) {
        let _base = pair[0]
            .parse::<i32>()
            .map_err(|e| format!("invalid Tenhou sc score '{}': {e}", pair[0]))?;
        let delta = pair[1]
            .parse::<i32>()
            .map_err(|e| format!("invalid Tenhou sc delta '{}': {e}", pair[1]))?;
        deltas.push(delta.saturating_mul(100));
    }
    if deltas.len() < num_players {
        return Err(format!(
            "Tenhou sc has {} entries, expected at least {num_players}",
            deltas.len()
        ));
    }
    deltas.truncate(num_players);
    Ok(deltas)
}

fn parse_owari_scores(owari: &str, num_players: usize) -> Result<Vec<i32>, String> {
    let tokens: Vec<&str> = owari.split(',').collect();
    if !tokens.len().is_multiple_of(2) {
        return Err(format!(
            "malformed Tenhou owari attribute (odd token count): {owari}"
        ));
    }
    let mut scores = Vec::with_capacity(tokens.len() / 2);
    for pair in tokens.chunks_exact(2) {
        let score = pair[0]
            .parse::<i32>()
            .map_err(|e| format!("invalid Tenhou owari score '{}': {e}", pair[0]))?;
        let _pt = pair[1]
            .parse::<f64>()
            .map_err(|e| format!("invalid Tenhou owari pt '{}': {e}", pair[1]))?;
        scores.push(score.saturating_mul(100));
    }
    if scores.len() < num_players {
        return Err(format!(
            "Tenhou owari has {} entries, expected at least {num_players}",
            scores.len()
        ));
    }
    scores.truncate(num_players);
    Ok(scores)
}

fn map_draw_reason(tag_type: Option<&str>) -> Option<&str> {
    match tag_type {
        Some("nm") => Some("nagashimangan"),
        Some("yao9") => Some("kyushu_kyuhai"),
        Some("kaze4") => Some("sufuurenta"),
        Some("reach4") => Some("suucha_riichi"),
        Some("ron3") => Some("sanchaho"),
        Some("kan4") => Some("suukansansen"),
        Some(other) if !other.is_empty() => Some(other),
        _ => None,
    }
}

fn checked_tid(tid: u32, field: &str) -> Result<u8, String> {
    if tid >= 136 {
        return Err(format!("invalid Tenhou tile id {field}={tid}"));
    }
    Ok(tid as u8)
}

fn decode_tenhou_meld(
    m: u16,
    actor: u8,
    num_players: u8,
    last_discard_actor: Option<u8>,
    rule: &GameRule,
) -> Result<(Value, bool), String> {
    checked_seat(actor, num_players, "actor")?;
    let from_rel = (m & 0x3) as u8;
    let resolve_target = || -> Result<u8, String> {
        if let Some(src) = last_discard_actor
            && src < num_players
            && src != actor
        {
            return Ok(src);
        }
        if num_players == 3 {
            let rel = match from_rel {
                1 => 1,
                3 => 2,
                _ => {
                    return Err(format!(
                        "invalid 3P Tenhou meld relative seat from_rel={from_rel} for actor={actor}"
                    ));
                }
            };
            Ok((actor + rel) % 3)
        } else {
            if from_rel == 0 || from_rel >= 4 {
                return Err(format!(
                    "invalid Tenhou meld relative seat from_rel={from_rel} for actor={actor}"
                ));
            }
            Ok((actor + from_rel) % 4)
        }
    };
    if (m & (1 << 2)) != 0 {
        // Chi
        if num_players == 3 {
            return Err(format!("illegal Chi meld m={m} in 3P Sanma"));
        }
        let target = resolve_target()?;
        let mut t = (m & 0xFC00) >> 10;
        let r = (t % 3) as u8;
        t /= 3;
        if t >= 21 {
            return Err(format!("invalid Tenhou Chi meld bits: {m}"));
        }
        let base = ((t / 7) * 9 + (t % 7)) as u8;
        if base > 24 || (base % 9) > 6 {
            return Err(format!("invalid Tenhou Chi base tile: {base}"));
        }
        let offsets = [
            ((m & 0x0018) >> 3) as u8,
            ((m & 0x0060) >> 5) as u8,
            ((m & 0x0180) >> 7) as u8,
        ];
        let mut tiles = [0u8; 3];
        for i in 0..3 {
            let tid = (base + i as u8) * 4 + offsets[i];
            if tid >= 136 {
                return Err(format!("invalid Tenhou Chi tile id: {tid}"));
            }
            tiles[i] = tid;
        }
        let pai = tid_to_mjai_with_rule(tiles[r as usize], rule);
        let consumed: Vec<String> = tiles
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != r as usize)
            .map(|(_, &tid)| tid_to_mjai_with_rule(tid, rule))
            .collect();
        Ok((
            json!({
                "type": "chi",
                "actor": actor,
                "target": target,
                "pai": pai,
                "consumed": consumed,
            }),
            true,
        ))
    } else if (m & (1 << 3)) != 0 {
        // Pon
        let target = resolve_target()?;
        let unused = ((m & 0x0060) >> 5) as u8;
        let mut t = (m & 0xFE00) >> 9;
        let r = (t % 3) as u8;
        t /= 3;
        if t >= 34 {
            return Err(format!("invalid Tenhou Pon base kind: {t}"));
        }
        let base_kind = t as u8;
        let mut used = Vec::with_capacity(3);
        for c in 0..4u8 {
            if c != unused {
                used.push(base_kind * 4 + c);
            }
        }
        let pai = tid_to_mjai_with_rule(used[r as usize], rule);
        let consumed: Vec<String> = used
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != r as usize)
            .map(|(_, &tid)| tid_to_mjai_with_rule(tid, rule))
            .collect();
        Ok((
            json!({
                "type": "pon",
                "actor": actor,
                "target": target,
                "pai": pai,
                "consumed": consumed,
            }),
            true,
        ))
    } else if (m & (1 << 4)) != 0 {
        // Kakan (added kan)
        let added = ((m & 0x0060) >> 5) as u8;
        let t = ((m & 0xFE00) >> 9) / 3;
        if t >= 34 {
            return Err(format!("invalid Tenhou Kakan base kind: {t}"));
        }
        let base_kind = t as u8;
        let added_tid = base_kind * 4 + added;
        let consumed: Vec<String> = (0..4u8)
            .filter(|&c| c != added)
            .map(|c| tid_to_mjai_with_rule(base_kind * 4 + c, rule))
            .collect();
        Ok((
            json!({
                "type": "kakan",
                "actor": actor,
                "pai": tid_to_mjai_with_rule(added_tid, rule),
                "consumed": consumed,
            }),
            false,
        ))
    } else if (m & (1 << 5)) != 0 {
        // Kita (3P North)
        Ok((
            json!({
                "type": "kita",
                "actor": actor,
                "pai": "N",
            }),
            false,
        ))
    } else {
        // Ankan or Daiminkan
        let hai0 = ((m & 0xFF00) >> 8) as u8;
        if hai0 >= 136 {
            return Err(format!("invalid Tenhou Kan tile id: {hai0}"));
        }
        let base_kind = hai0 / 4;
        if from_rel == 0 {
            let consumed: Vec<String> = (0..4u8)
                .map(|c| tid_to_mjai_with_rule(base_kind * 4 + c, rule))
                .collect();
            Ok((
                json!({
                    "type": "ankan",
                    "actor": actor,
                    "consumed": consumed,
                }),
                false,
            ))
        } else {
            let target = resolve_target()?;
            let consumed: Vec<String> = (0..4u8)
                .filter(|&c| base_kind * 4 + c != hai0)
                .map(|c| tid_to_mjai_with_rule(base_kind * 4 + c, rule))
                .collect();
            Ok((
                json!({
                    "type": "daiminkan",
                    "actor": actor,
                    "target": target,
                    "pai": tid_to_mjai_with_rule(hai0, rule),
                    "consumed": consumed,
                }),
                true,
            ))
        }
    }
}

/// Convert a native Tenhou `<mjloggm>` XML string into a standard MJAI event sequence.
pub fn tenhou_xml_to_mjai(xml: &str) -> Result<Vec<Value>, String> {
    let mut events = vec![json!({"type": "start_game"})];
    let mut saw_mjloggm = false;
    let mut saw_kyoku = false;
    let mut saw_owari = false;
    let mut in_kyoku = false;
    let mut has_go_rule = false;
    let mut num_players: u8 = 4;
    let mut rule = GameRule::default_tenhou();
    let mut last_draw: [Option<u8>; 4] = [None; 4];
    let mut last_discard_actor: Option<u8> = None;

    let mut cursor = 0usize;
    while let Some(rel_open) = xml[cursor..].find('<') {
        let open = cursor + rel_open;
        let Some(rel_close) = xml[open..].find('>') else {
            return Err("truncated XML tag in Tenhou log".into());
        };
        let close = open + rel_close;
        cursor = close + 1;

        let inner = xml[open + 1..close].trim().trim_end_matches('/').trim();
        if inner.is_empty() || inner.starts_with('?') || inner.starts_with('/') {
            continue;
        }
        let name_end = inner
            .find(|c: char| c.is_ascii_whitespace())
            .unwrap_or(inner.len());
        let name = &inner[..name_end];

        if name == "mjloggm" {
            saw_mjloggm = true;
            continue;
        }

        if name == "GO" {
            if let Some(raw_str) = parse_attr(inner, "type") {
                let raw = raw_str
                    .parse::<u32>()
                    .map_err(|e| format!("invalid Tenhou GO type: {e}"))?;
                let gt = TenhouGoType::decode(raw);
                rule = gt.to_game_rule();
                num_players = if gt.is_sanma { 3 } else { 4 };
                has_go_rule = true;
            }
            continue;
        }

        if name == "INIT" {
            if in_kyoku {
                events.push(json!({"type": "end_kyoku"}));
            }
            let seed_parts: Vec<u32> = parse_attr(inner, "seed")
                .ok_or("INIT missing seed")?
                .split(',')
                .map(|s| s.parse::<u32>().map_err(|e| e.to_string()))
                .collect::<Result<_, _>>()?;
            if seed_parts.len() < 6 {
                return Err("INIT seed too short".into());
            }
            let round_idx = seed_parts[0];
            let honba = seed_parts[1];
            let kyotaku = seed_parts[2];
            let dora_tid = checked_tid(seed_parts[5], "seed[5]")?;
            let mut scores: Vec<i32> = parse_attr(inner, "ten")
                .ok_or("INIT missing ten")?
                .split(',')
                .map(|s| {
                    s.parse::<i32>().map_err(|e| e.to_string()).and_then(|v| {
                        v.checked_mul(100)
                            .ok_or_else(|| "INIT score overflow".to_owned())
                    })
                })
                .collect::<Result<_, _>>()?;
            let mut seat_hands: [Option<Vec<u8>>; 4] = [None, None, None, None];
            for (p, slot) in seat_hands.iter_mut().enumerate() {
                let key = format!("hai{p}");
                if let Some(h_str) = parse_attr(inner, &key)
                    && !h_str.is_empty()
                {
                    let mut tids: Vec<u8> = h_str
                        .split(',')
                        .map(|s| {
                            s.parse::<u32>()
                                .map_err(|e| e.to_string())
                                .and_then(|tid| checked_tid(tid, &key))
                        })
                        .collect::<Result<_, _>>()?;
                    tids.sort_unstable();
                    *slot = Some(tids);
                }
            }
            let raw_hands: Vec<Vec<u8>> = match seat_hands {
                [Some(h0), Some(h1), Some(h2), Some(h3)] => vec![h0, h1, h2, h3],
                [Some(h0), Some(h1), Some(h2), None] => vec![h0, h1, h2],
                _ => {
                    return Err(
                        "unsupported or non-contiguous player hands in Tenhou INIT (expected hai0..hai2 or hai0..hai3)".into(),
                    );
                }
            };
            let detected_np = raw_hands.len() as u8;
            if (has_go_rule || saw_kyoku) && detected_np != num_players {
                let source = if has_go_rule { "GO type" } else { "prior INIT" };
                return Err(format!(
                    "Tenhou INIT player count {detected_np} disagrees with {source} ({num_players})"
                ));
            }
            num_players = detected_np;
            if !has_go_rule && num_players == 3 {
                rule = GameRule::default_sanma_tenhou();
            }
            let tehais: Vec<Vec<String>> = raw_hands
                .into_iter()
                .map(|tids| {
                    tids.into_iter()
                        .map(|tid| tid_to_mjai_with_rule(tid, &rule))
                        .collect()
                })
                .collect();
            let oya = checked_seat(
                parse_attr(inner, "oya")
                    .ok_or("INIT missing oya")?
                    .parse::<u8>()
                    .map_err(|e| e.to_string())?,
                num_players,
                "oya",
            )?;
            // Tenhou 3-player `.mjlog` INIT encodes a 4th trailing `0` placeholder in `ten` (e.g. "350,350,350,0").
            if tehais.len() == 3 && scores.len() == 4 && scores[3] == 0 {
                scores.truncate(3);
            }
            if scores.len() != tehais.len() {
                return Err(format!(
                    "unsupported player count in Tenhou INIT: tehais={}, scores={} (expected 3 or 4)",
                    tehais.len(),
                    scores.len()
                ));
            }
            let bakaze = ["E", "S", "W", "N"][(round_idx as usize / 4) % 4];
            let kyoku = (round_idx % 4) + 1;
            events.push(json!({
                "type": "start_kyoku",
                "bakaze": bakaze,
                "kyoku": kyoku,
                "honba": honba,
                "kyotaku": kyotaku,
                "oya": oya,
                "dora_marker": tid_to_mjai_with_rule(dora_tid, &rule),
                "scores": scores,
                "tehais": tehais,
            }));
            saw_kyoku = true;
            in_kyoku = true;
            last_draw = [None; 4];
            last_discard_actor = None;
            continue;
        }

        if name == "DORA" {
            if let Some(hai) = parse_attr(inner, "hai") {
                let tid = checked_tid(
                    hai.parse::<u32>()
                        .map_err(|e: std::num::ParseIntError| e.to_string())?,
                    "DORA.hai",
                )?;
                events.push(
                    json!({"type": "dora", "dora_marker": tid_to_mjai_with_rule(tid, &rule)}),
                );
            }
            continue;
        }

        if name == "REACH" {
            let who = checked_seat(
                parse_attr(inner, "who")
                    .ok_or("REACH missing who")?
                    .parse::<u8>()
                    .map_err(|e: std::num::ParseIntError| e.to_string())?,
                num_players,
                "REACH.who",
            )?;
            match parse_attr(inner, "step") {
                Some("1") => events.push(json!({"type": "reach", "actor": who})),
                Some("2") => events.push(json!({"type": "reach_accepted", "actor": who})),
                _ => {}
            }
            continue;
        }

        if name == "N" {
            let who = checked_seat(
                parse_attr(inner, "who")
                    .ok_or("N missing who")?
                    .parse::<u8>()
                    .map_err(|e: std::num::ParseIntError| e.to_string())?,
                num_players,
                "N.who",
            )?;
            let m: u16 = parse_attr(inner, "m")
                .ok_or("N missing m")?
                .parse()
                .map_err(|e: std::num::ParseIntError| e.to_string())?;
            last_draw[who as usize] = None;
            let (ev, consumed_discard) =
                decode_tenhou_meld(m, who, num_players, last_discard_actor, &rule)?;
            if consumed_discard {
                last_discard_actor = None;
            }
            events.push(ev);
            continue;
        }

        if name == "AGARI" {
            let who = checked_seat(
                parse_attr(inner, "who")
                    .ok_or("AGARI missing who")?
                    .parse::<u8>()
                    .map_err(|e: std::num::ParseIntError| e.to_string())?,
                num_players,
                "AGARI.who",
            )?;
            let from_who = checked_seat(
                parse_attr(inner, "fromWho")
                    .ok_or("AGARI missing fromWho")?
                    .parse::<u8>()
                    .map_err(|e: std::num::ParseIntError| e.to_string())?,
                num_players,
                "AGARI.fromWho",
            )?;
            let machi = checked_tid(
                parse_attr(inner, "machi")
                    .ok_or("AGARI missing machi")?
                    .parse::<u32>()
                    .map_err(|e: std::num::ParseIntError| e.to_string())?,
                "AGARI.machi",
            )?;
            let deltas: Vec<i32> = match parse_attr(inner, "sc") {
                Some(sc) => parse_sc_deltas(sc, num_players as usize)?,
                None => Vec::new(),
            };
            let ura_markers: Vec<String> =
                match parse_attr(inner, "doraHaiUra").filter(|s| !s.is_empty()) {
                    Some(s) => s
                        .split(',')
                        .map(|v| {
                            v.parse::<u32>()
                                .map_err(|e| format!("invalid AGARI doraHaiUra '{v}': {e}"))
                                .and_then(|t| checked_tid(t, "AGARI.doraHaiUra"))
                                .map(|t| tid_to_mjai_with_rule(t, &rule))
                        })
                        .collect::<Result<_, _>>()?,
                    None => Vec::new(),
                };
            events.push(json!({
                "type": "hora",
                "actor": who,
                "target": from_who,
                "pai": tid_to_mjai_with_rule(machi, &rule),
                "ura_markers": ura_markers,
                "deltas": deltas,
            }));
            if let Some(owari) = parse_attr(inner, "owari") {
                let scores = parse_owari_scores(owari, num_players as usize)?;
                saw_owari = true;
                events.push(json!({"type": "end_kyoku"}));
                events.push(json!({"type": "end_game", "scores": scores}));
                in_kyoku = false;
            }
            continue;
        }

        if name == "RYUUKYOKU" {
            let deltas: Vec<i32> = match parse_attr(inner, "sc") {
                Some(sc) => parse_sc_deltas(sc, num_players as usize)?,
                None => Vec::new(),
            };
            let mut tehais: Vec<Vec<String>> = vec![Vec::new(); num_players as usize];
            for (p, slot) in tehais.iter_mut().enumerate() {
                let key = format!("hai{p}");
                if let Some(h_str) = parse_attr(inner, &key)
                    && !h_str.is_empty()
                {
                    let mut tids: Vec<u8> = h_str
                        .split(',')
                        .map(|s| {
                            s.parse::<u32>()
                                .map_err(|e| e.to_string())
                                .and_then(|tid| checked_tid(tid, &key))
                        })
                        .collect::<Result<_, _>>()?;
                    tids.sort_unstable();
                    *slot = tids
                        .into_iter()
                        .map(|tid| tid_to_mjai_with_rule(tid, &rule))
                        .collect();
                }
            }
            let mut ev = json!({
                "type": "ryukyoku",
                "deltas": deltas,
                "tehais": tehais,
            });
            if let Some(reason) = map_draw_reason(parse_attr(inner, "type")) {
                ev["reason"] = json!(reason);
            }
            events.push(ev);
            events.push(json!({"type": "end_kyoku"}));
            if let Some(owari) = parse_attr(inner, "owari") {
                let scores = parse_owari_scores(owari, num_players as usize)?;
                saw_owari = true;
                events.push(json!({"type": "end_game", "scores": scores}));
            }
            in_kyoku = false;
            last_discard_actor = None;
            continue;
        }

        // Tenhou draw (<T0/>, <U0/>, <V0/>, <W0/>) & discard (<D0/>, <E0/>, <F0/>, <G0/>) tags
        if name.is_ascii() && name.len() >= 2 && name.as_bytes()[1..].iter().all(u8::is_ascii_digit)
        {
            let first = name.as_bytes()[0];
            if let Ok(tid_u32) = name[1..].parse::<u32>() {
                if let Some(actor) = [b'T', b'U', b'V', b'W'].iter().position(|&c| c == first) {
                    checked_seat(actor as u8, num_players, "draw")?;
                    let tid = checked_tid(tid_u32, "draw")?;
                    last_draw[actor] = Some(tid);
                    last_discard_actor = None;
                    events.push(json!({
                        "type": "tsumo",
                        "actor": actor,
                        "pai": tid_to_mjai_with_rule(tid, &rule),
                    }));
                } else if let Some(actor) =
                    [b'D', b'E', b'F', b'G'].iter().position(|&c| c == first)
                {
                    checked_seat(actor as u8, num_players, "discard")?;
                    let tid = checked_tid(tid_u32, "discard")?;
                    let tsumogiri = last_draw[actor] == Some(tid);
                    last_draw[actor] = None;
                    last_discard_actor = Some(actor as u8);
                    events.push(json!({
                        "type": "dahai",
                        "actor": actor,
                        "pai": tid_to_mjai_with_rule(tid, &rule),
                        "tsumogiri": tsumogiri,
                    }));
                }
            }
        }
    }

    if !saw_mjloggm || !saw_kyoku {
        return Err("Tenhou XML missing <mjloggm> root or contains no INIT kyokus".into());
    }
    if in_kyoku {
        events.push(json!({"type": "end_kyoku"}));
    }
    if saw_owari && events.last().and_then(|e| e["type"].as_str()) != Some("end_game") {
        events.push(json!({"type": "end_game"}));
    }
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tenhou_sanma_xml_with_trailing_zero_placeholder_converts_cleanly_while_invalid_counts_fail()
    {
        let sanma_xml = concat!(
            r#"<mjloggm ver="2.3">"#,
            r#"<GO type="184" lobby="0"/>"#,
            r#"<INIT seed="0,0,0,1,2,2" ten="350,350,350,0" oya="0" "#,
            r#"hai0="0,1,32,33,36,37,40,44,52,56,60,72,120" "#,
            r#"hai1="41,45,48,53,57,61,76,80,84,88,92,96,108" "#,
            r#"hai2="38,39,68,69,73,74,104,105,112,113,116,117,124"/>"#,
            r#"<T109/><D109/>"#,
            r#"<U110/><REACH who="1" step="1"/><E110/><REACH who="1" step="2"/>"#,
            r#"<V121/><N who="2" m="31008"/><V125/><F125/>"#,
            r#"<T3/><D0/>"#,
            r#"<U111/>"#,
            r#"<AGARI ba="0,1" hai="41,45,48,53,57,61,76,80,84,88,92,96,108,111" machi="111" "#,
            r#"ten="30,8000,1" yaku="1,1,0,1,52,1,54,1" doraHai="2" doraHaiUra="118" "#,
            r#"who="1" fromWho="1" sc="350,-40,340,70,350,-20,0,0" "#,
            r#"owari="310,-19.0,410,31.0,330,-12.0"/>"#,
            r#"</mjloggm>"#,
        );
        let events = tenhou_xml_to_mjai(sanma_xml).expect("valid 3P Tenhou XML must convert");
        assert_eq!(events.len(), 18);
        assert_eq!(events[1]["type"], "start_kyoku");
        assert_eq!(events[1]["scores"], json!([35000, 35000, 35000]));

        // Non-zero 4th score with only 3 hands is malformed and must still be rejected.
        let bad_3p = sanma_xml.replace(r#"ten="350,350,350,0""#, r#"ten="350,350,350,100""#);
        assert!(tenhou_xml_to_mjai(&bad_3p).is_err());

        // 2-player INIT (even with trailing zero placeholders) must remain rejected.
        let two_p = concat!(
            r#"<mjloggm ver="2.3">"#,
            r#"<INIT seed="0,0,0,1,1,0" ten="250,250,0,0" oya="0" "#,
            r#"hai0="0,4,8,12,16,20,24,28,32,36,40,44,48" "#,
            r#"hai1="1,5,9,13,17,21,25,29,33,37,41,45,49"/>"#,
            r#"</mjloggm>"#,
        );
        assert!(tenhou_xml_to_mjai(two_p).is_err());
        assert!(tenhou_xml_to_mjai("").is_err());

        // Truncated 3P deltas and owari final scores emitted cleanly.
        let hora = events.iter().find(|e| e["type"] == "hora").unwrap();
        assert_eq!(hora["deltas"], json!([-4000, 7000, -2000]));
        let end = events.last().unwrap();
        assert_eq!(end["type"], "end_game");
        assert_eq!(end["scores"], json!([31000, 41000, 33000]));
    }

    #[test]
    fn tenhou_xml_handles_3p_meld_target_no_aka_ryukyoku_and_strict_attrs() {
        assert_eq!(parse_attr(r#"AGARI fromWho="1" who="2""#, "who"), Some("2"));
        assert_eq!(parse_attr(r#"AGARI fromWho="1""#, "who"), None);

        // No-aka 3P (184 | 0x02 = 186): tid 52 must format as "5p", not "5pr".
        // Seat 2 discards E(108), seat 0 calls Pon (from_rel=3 -> target=2 in 3P, never 3).
        let xml = concat!(
            r#"<mjloggm ver="2.3">"#,
            r#"<GO type="186" lobby="0"/>"#,
            r#"<INIT seed="0,0,0,0,0,2" ten="350,350,350,0" oya="0" "#,
            r#"hai0="52,109,110,36,40,44,48,56,60,72,76,80,84" "#,
            r#"hai1="37,41,45,49,53,57,61,65,69,73,77,81,85" "#,
            r#"hai2="108,38,42,46,50,54,58,62,66,70,74,78,82"/>"#,
            r#"<F108/><N who="0" m="41579"/>"#,
            r#"<RYUUKYOKU type="kan4" sc="350,0,350,0,350,0,0,0" hai0="52" hai2="38"/>"#,
            r#"</mjloggm>"#,
        );
        let events = tenhou_xml_to_mjai(xml).unwrap();
        assert_eq!(events[1]["tehais"][0][4], json!("5p"));
        let pon = events.iter().find(|e| e["type"] == "pon").unwrap();
        assert_eq!(pon["actor"], 0);
        assert_eq!(pon["target"], 2);
        let ryu = events.iter().find(|e| e["type"] == "ryukyoku").unwrap();
        assert_eq!(ryu["reason"], json!("suukansansen"));
        assert_eq!(ryu["deltas"], json!([0, 0, 0]));
        assert_eq!(ryu["tehais"], json!([["5p"], [], ["1p"]]));
        // Without owari, end_game is not falsely appended.
        assert_eq!(events.last().unwrap()["type"], "end_kyoku");

        // Fallback 3P target mapping with no prior discard never emits seat 3 or self.
        let rule = GameRule::default_sanma_tenhou();
        let (pon_fb, _) = decode_tenhou_meld(41579, 0, 3, None, &rule).unwrap();
        assert_eq!(pon_fb["target"], 2);

        // Non-contiguous hai0, hai1, hai3 rejected.
        let gap = xml.replace("hai2=", "hai3=");
        assert!(tenhou_xml_to_mjai(&gap).is_err());

        // Malformed sc (non-numeric token) rejected without parity shift.
        let bad_sc = xml.replace("350,0,350,0,350,0,0,0", "350,bad,350,0,350,0");
        assert!(tenhou_xml_to_mjai(&bad_sc).is_err());
    }
}
