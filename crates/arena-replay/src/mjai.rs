//! MJAI JSONL & `.jsonl.gz` replay parsing, validation, per-seat masking, and kyoku splitting.

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

use arena_lut::rule::GameRule;
use arena_rules::mjai_replay::MjaiReplay;
use flate2::read::MultiGzDecoder;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// Maximum decompressed MJAI replay payload size accepted by `read_mjai_file` (128 MiB).
pub const MAX_MJAI_BYTES: u64 = 128 * 1024 * 1024;

/// Parse newline-delimited MJAI JSON events from text.
pub fn parse_mjai_jsonl(text: &str) -> Result<Vec<Value>, String> {
    let mut events = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ev: Value =
            serde_json::from_str(trimmed).map_err(|e| format!("MJAI line {}: {e}", idx + 1))?;
        events.push(ev);
    }
    Ok(events)
}

/// Read an MJAI `.jsonl` or `.jsonl.gz` file from disk.
pub fn read_mjai_file(path: impl AsRef<Path>) -> Result<Vec<Value>, String> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let is_gz = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"));

    let mut events = Vec::new();
    let mut total_bytes: u64 = 0;
    let mut reader: Box<dyn BufRead> = if is_gz {
        Box::new(BufReader::new(
            MultiGzDecoder::new(file).take(MAX_MJAI_BYTES + 1),
        ))
    } else {
        Box::new(BufReader::new(file.take(MAX_MJAI_BYTES + 1)))
    };

    let mut line = String::new();
    let mut idx = 0usize;
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        total_bytes = total_bytes.saturating_add(n as u64);
        if total_bytes > MAX_MJAI_BYTES {
            return Err(format!(
                "MJAI file {} exceeds maximum size limit ({} bytes)",
                path.display(),
                MAX_MJAI_BYTES
            ));
        }
        idx += 1;
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            let ev: Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("{}:{idx}: {e}", path.display()))?;
            events.push(ev);
        }
    }
    Ok(events)
}

/// Serialize MJAI events as JSONL into `writer`.
pub fn write_mjai_jsonl(mut writer: impl Write, events: &[Value]) -> Result<(), String> {
    for ev in events {
        serde_json::to_writer(&mut writer, ev).map_err(|e| e.to_string())?;
        writeln!(writer).map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())
}

/// Split a full-game MJAI event slice into per-kyoku slices (`start_kyoku` ..= `end_kyoku`).
pub fn split_kyokus(events: &[Value]) -> Vec<Vec<Value>> {
    let mut kyokus = Vec::new();
    let mut current: Option<Vec<Value>> = None;
    for ev in events {
        match ev["type"].as_str() {
            Some("start_kyoku") => {
                if let Some(prev) = current.take()
                    && !prev.is_empty()
                {
                    kyokus.push(prev);
                }
                current = Some(vec![ev.clone()]);
            }
            Some("end_kyoku") => {
                if let Some(mut cur) = current.take() {
                    cur.push(ev.clone());
                    kyokus.push(cur);
                }
            }
            _ => {
                if let Some(cur) = current.as_mut() {
                    cur.push(ev.clone());
                }
            }
        }
    }
    if let Some(rem) = current
        && !rem.is_empty()
    {
        kyokus.push(rem);
    }
    kyokus
}

/// Validate a 4-player MJAI game event stream against the native `MjaiReplay` state machine.
pub fn validate_mjai_game(events: &[Value], rule: Option<GameRule>) -> Result<usize, String> {
    let mut replay = MjaiReplay::with_rule(rule.unwrap_or_default());
    for (idx, ev) in events.iter().enumerate() {
        replay
            .apply(ev)
            .map_err(|reason| format!("event {idx} ({:?}): {reason}", ev["type"]))?;
    }
    Ok(events.len())
}

/// Mask the deal seed, private opponent hands and draws for `viewer_seat`.
pub fn mask_events_for_seat(events: &[Value], viewer_seat: usize) -> Vec<Value> {
    let mut masked = events.to_vec();
    for event in &mut masked {
        mask_event_for_seat(event, viewer_seat);
    }
    masked
}

/// Project one disposable event without cloning its metadata.
pub fn mask_event_for_seat(ev: &mut Value, viewer_seat: usize) {
    match ev["type"].as_str() {
        Some("start_game") => {
            if let Some(obj) = ev.as_object_mut() {
                obj.remove("seed");
            }
        }
        Some("start_kyoku") => {
            if let Some(tehais) = ev.get_mut("tehais").and_then(Value::as_array_mut) {
                for (seat, hand) in tehais.iter_mut().enumerate() {
                    if seat != viewer_seat {
                        let len = hand.as_array().map_or(13, Vec::len);
                        *hand = json!(vec!["?"; len]);
                    }
                }
            }
        }
        Some("tsumo") if ev["actor"].as_u64() != Some(viewer_seat as u64) => {
            ev["pai"] = Value::String("?".to_owned());
        }
        _ => {}
    }
}

fn canonical_tile_str(pai: &str) -> String {
    match pai {
        "0m" => "5mr".to_owned(),
        "0p" => "5pr".to_owned(),
        "0s" => "5sr".to_owned(),
        "1z" => "E".to_owned(),
        "2z" => "S".to_owned(),
        "3z" => "W".to_owned(),
        "4z" => "N".to_owned(),
        "5z" => "P".to_owned(),
        "6z" => "F".to_owned(),
        "7z" => "C".to_owned(),
        other => other.to_owned(),
    }
}

/// Content-addressed SHA-256 hex fingerprint of the game's opening deal (invariant to tile alias spelling).
pub fn deal_fingerprint(events: &[Value]) -> Option<String> {
    let first = events.iter().find(|e| e["type"] == "start_kyoku")?;
    let tehais: Vec<Vec<String>> = first["tehais"]
        .as_array()?
        .iter()
        .map(|hand| {
            let mut tiles: Vec<String> = hand
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|t| t.as_str().map(canonical_tile_str))
                        .collect()
                })
                .unwrap_or_default();
            tiles.sort_unstable();
            tiles
        })
        .collect();
    let dora_marker = first["dora_marker"]
        .as_str()
        .map(|s| json!(canonical_tile_str(s)))
        .unwrap_or_else(|| first["dora_marker"].clone());
    let key = json!([tehais, dora_marker, first["scores"]]).to_string();
    Some(format!("{:x}", Sha256::digest(key.as_bytes())))
}
