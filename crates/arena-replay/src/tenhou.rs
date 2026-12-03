//! Tenhou replay parsers:
//! 1. Tenhou JSONL archive lines (`{"game_id": "...", "log": "..."}`) -> MJAI events.
//! 2. Native Tenhou `<mjloggm>` XML logs (`<INIT .../>`, `<T...>`, `<D...>`, `<N .../>`, `<AGARI .../>`, `<RYUUKYOKU .../>`) -> MJAI events.

use arena_lut::parser::tid_to_mjai;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::mjai::parse_mjai_jsonl;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TenhouArchiveGame {
    pub game_id: String,
    pub events: Vec<Value>,
}

/// Parse one Tenhou MJAI JSONL archive row (`{"game_id": "...", "log": "..."}`).
pub fn parse_tenhou_archive_line(line: &str) -> Result<TenhouArchiveGame, String> {
    let row: Value = serde_json::from_str(line).map_err(|e| format!("invalid archive JSON: {e}"))?;
    let game_id = row["game_id"]
        .as_str()
        .ok_or("missing game_id")?
        .to_owned();
    let log = row["log"].as_str().ok_or("missing log")?;
    let events = parse_mjai_jsonl(log)?;
    Ok(TenhouArchiveGame { game_id, events })
}

fn parse_attr<'a>(tag: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("{key}=\"");
    let start = tag.find(&needle)? + needle.len();
    let end = tag[start..].find('"')? + start;
    Some(&tag[start..end])
}

fn checked_seat(who: u8, field: &str) -> Result<u8, String> {
    if who >= 4 {
        return Err(format!("invalid Tenhou seat {field}={who}"));
    }
    Ok(who)
}

fn checked_tid(tid: u32, field: &str) -> Result<u8, String> {
    if tid >= 136 {
        return Err(format!("invalid Tenhou tile id {field}={tid}"));
    }
    Ok(tid as u8)
}

fn decode_tenhou_meld(m: u16, actor: u8) -> Result<Value, String> {
    checked_seat(actor, "actor")?;
    let from_rel = (m & 0x3) as u8;
    let target = (actor + from_rel) % 4;
    if (m & (1 << 2)) != 0 {
        // Chi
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
        let pai = tid_to_mjai(tiles[r as usize]);
        let consumed: Vec<String> = tiles
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != r as usize)
            .map(|(_, &tid)| tid_to_mjai(tid))
            .collect();
        Ok(json!({
            "type": "chi",
            "actor": actor,
            "target": target,
            "pai": pai,
            "consumed": consumed,
        }))
    } else if (m & (1 << 3)) != 0 {
        // Pon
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
        let pai = tid_to_mjai(used[r as usize]);
        let consumed: Vec<String> = used
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != r as usize)
            .map(|(_, &tid)| tid_to_mjai(tid))
            .collect();
        Ok(json!({
            "type": "pon",
            "actor": actor,
            "target": target,
            "pai": pai,
            "consumed": consumed,
        }))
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
            .map(|c| tid_to_mjai(base_kind * 4 + c))
            .collect();
        Ok(json!({
            "type": "kakan",
            "actor": actor,
            "pai": tid_to_mjai(added_tid),
            "consumed": consumed,
        }))
    } else if (m & (1 << 5)) != 0 {
        // Kita (3P North)
        Ok(json!({
            "type": "kita",
            "actor": actor,
            "pai": "N",
        }))
    } else {
        // Ankan or Daiminkan
        let hai0 = ((m & 0xFF00) >> 8) as u8;
        if hai0 >= 136 {
            return Err(format!("invalid Tenhou Kan tile id: {hai0}"));
        }
        let base_kind = hai0 / 4;
        if from_rel == 0 {
            let consumed: Vec<String> = (0..4u8).map(|c| tid_to_mjai(base_kind * 4 + c)).collect();
            Ok(json!({
                "type": "ankan",
                "actor": actor,
                "consumed": consumed,
            }))
        } else {
            let consumed: Vec<String> = (0..4u8)
                .filter(|&c| base_kind * 4 + c != hai0)
                .map(|c| tid_to_mjai(base_kind * 4 + c))
                .collect();
            Ok(json!({
                "type": "daiminkan",
                "actor": actor,
                "target": target,
                "pai": tid_to_mjai(hai0),
                "consumed": consumed,
            }))
        }
    }
}

/// Convert a native Tenhou `<mjloggm>` XML string into a standard MJAI event sequence.
pub fn tenhou_xml_to_mjai(xml: &str) -> Result<Vec<Value>, String> {
    let mut events = vec![json!({"type": "start_game"})];
    let mut in_kyoku = false;
    let mut last_draw: [Option<u8>; 4] = [None; 4];

    let mut cursor = 0usize;
    while let Some(rel_open) = xml[cursor..].find('<') {
        let open = cursor + rel_open;
        let Some(rel_close) = xml[open..].find('>') else {
            break;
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
            let oya = checked_seat(
                parse_attr(inner, "oya")
                    .ok_or("INIT missing oya")?
                    .parse::<u8>()
                    .map_err(|e| e.to_string())?,
                "oya",
            )?;
            let scores: Vec<i32> = parse_attr(inner, "ten")
                .ok_or("INIT missing ten")?
                .split(',')
                .map(|s| {
                    s.parse::<i32>()
                        .map_err(|e| e.to_string())
                        .and_then(|v| v.checked_mul(100).ok_or_else(|| "INIT score overflow".to_owned()))
                })
                .collect::<Result<_, _>>()?;
            let mut tehais = Vec::new();
            for p in 0..4 {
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
                    tehais.push(tids.into_iter().map(tid_to_mjai).collect::<Vec<_>>());
                }
            }
            if (tehais.len() != 3 && tehais.len() != 4) || scores.len() != tehais.len() {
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
                "dora_marker": tid_to_mjai(dora_tid),
                "scores": scores,
                "tehais": tehais,
            }));
            in_kyoku = true;
            last_draw = [None; 4];
            continue;
        }

        if name == "DORA" {
            if let Some(hai) = parse_attr(inner, "hai") {
                let tid = checked_tid(
                    hai.parse::<u32>()
                        .map_err(|e: std::num::ParseIntError| e.to_string())?,
                    "DORA.hai",
                )?;
                events.push(json!({"type": "dora", "dora_marker": tid_to_mjai(tid)}));
            }
            continue;
        }

        if name == "REACH" {
            let who = checked_seat(
                parse_attr(inner, "who")
                    .ok_or("REACH missing who")?
                    .parse::<u8>()
                    .map_err(|e: std::num::ParseIntError| e.to_string())?,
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
                "N.who",
            )?;
            let m: u16 = parse_attr(inner, "m")
                .ok_or("N missing m")?
                .parse()
                .map_err(|e: std::num::ParseIntError| e.to_string())?;
            last_draw[who as usize] = None;
            events.push(decode_tenhou_meld(m, who)?);
            continue;
        }

        if name == "AGARI" {
            let who = checked_seat(
                parse_attr(inner, "who")
                    .ok_or("AGARI missing who")?
                    .parse::<u8>()
                    .map_err(|e: std::num::ParseIntError| e.to_string())?,
                "AGARI.who",
            )?;
            let from_who = checked_seat(
                parse_attr(inner, "fromWho")
                    .ok_or("AGARI missing fromWho")?
                    .parse::<u8>()
                    .map_err(|e: std::num::ParseIntError| e.to_string())?,
                "AGARI.fromWho",
            )?;
            let machi = checked_tid(
                parse_attr(inner, "machi")
                    .ok_or("AGARI missing machi")?
                    .parse::<u32>()
                    .map_err(|e: std::num::ParseIntError| e.to_string())?,
                "AGARI.machi",
            )?;
            let deltas: Vec<i32> = parse_attr(inner, "sc")
                .map(|sc| {
                    let vals: Vec<i32> = sc
                        .split(',')
                        .filter_map(|v| v.parse::<i32>().ok())
                        .collect();
                    vals.iter()
                        .skip(1)
                        .step_by(2)
                        .map(|&d| d.saturating_mul(100))
                        .collect()
                })
                .unwrap_or_default();
            let ura_markers: Vec<String> = parse_attr(inner, "doraHaiUra")
                .filter(|s| !s.is_empty())
                .map(|s| {
                    s.split(',')
                        .filter_map(|v| v.parse::<u8>().ok().filter(|&t| t < 136).map(tid_to_mjai))
                        .collect()
                })
                .unwrap_or_default();
            events.push(json!({
                "type": "hora",
                "actor": who,
                "target": from_who,
                "pai": tid_to_mjai(machi),
                "ura_markers": ura_markers,
                "deltas": deltas,
            }));
            if parse_attr(inner, "owari").is_some() {
                events.push(json!({"type": "end_kyoku"}));
                events.push(json!({"type": "end_game"}));
                in_kyoku = false;
            }
            continue;
        }

        if name == "RYUUKYOKU" {
            let deltas: Vec<i32> = parse_attr(inner, "sc")
                .map(|sc| {
                    let vals: Vec<i32> = sc
                        .split(',')
                        .filter_map(|v| v.parse::<i32>().ok())
                        .collect();
                    vals.iter()
                        .skip(1)
                        .step_by(2)
                        .map(|&d| d.saturating_mul(100))
                        .collect()
                })
                .unwrap_or_default();
            events.push(json!({
                "type": "ryukyoku",
                "deltas": deltas,
            }));
            events.push(json!({"type": "end_kyoku"}));
            if parse_attr(inner, "owari").is_some() {
                events.push(json!({"type": "end_game"}));
            }
            in_kyoku = false;
            continue;
        }

        // Tenhou draw (<T0/>, <U0/>, <V0/>, <W0/>) & discard (<D0/>, <E0/>, <F0/>, <G0/>) tags
        if name.is_ascii()
            && name.len() >= 2
            && name.as_bytes()[1..].iter().all(u8::is_ascii_digit)
        {
            let first = name.as_bytes()[0];
            if let Ok(tid_u32) = name[1..].parse::<u32>() {
                if let Some(actor) = [b'T', b'U', b'V', b'W'].iter().position(|&c| c == first) {
                    let tid = checked_tid(tid_u32, "draw")?;
                    last_draw[actor] = Some(tid);
                    events.push(json!({
                        "type": "tsumo",
                        "actor": actor,
                        "pai": tid_to_mjai(tid),
                    }));
                } else if let Some(actor) =
                    [b'D', b'E', b'F', b'G'].iter().position(|&c| c == first)
                {
                    let tid = checked_tid(tid_u32, "discard")?;
                    let tsumogiri = last_draw[actor] == Some(tid);
                    last_draw[actor] = None;
                    events.push(json!({
                        "type": "dahai",
                        "actor": actor,
                        "pai": tid_to_mjai(tid),
                        "tsumogiri": tsumogiri,
                    }));
                }
            }
        }
    }

    if in_kyoku {
        events.push(json!({"type": "end_kyoku"}));
    }
    if events.last().and_then(|e| e["type"].as_str()) != Some("end_game") {
        events.push(json!({"type": "end_game"}));
    }
    Ok(events)
}
