//! Unified replay format detection and conversion entrypoint.
//!
//! Normalizes all supported replay formats (`bkr`, `holojong`, `riichicity`, `tenhou-xml`, `mjai`)
//! into the default `BkrDocument` (BKR1, with optional BAP-compatible sidecar frames) or canonical
//! MJAI event streams.

use arena_lut::rule::GameRule;
use serde_json::Value;

use crate::bkr::{BKR_MAGIC, BkrDocument, BkrRecorderConfig, bkr_to_mjai, mjai_to_bkr, tenhou_xml_to_bkr};
use crate::holojong::{holojong_rec_to_bkr, holojong_rec_to_mjai, is_holojong_rec};
use crate::mjai::parse_mjai_jsonl;
use crate::riichicity::{is_riichicity_json, riichicity_json_to_bkr, riichicity_json_to_mjai};
use crate::tenhou::tenhou_xml_to_mjai;

/// Supported replay container / platform formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayFormat {
    Bkr,
    Holojong,
    RiichiCity,
    TenhouXml,
    Mjai,
}

impl ReplayFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            ReplayFormat::Bkr => "bkr",
            ReplayFormat::Holojong => "holojong",
            ReplayFormat::RiichiCity => "riichicity",
            ReplayFormat::TenhouXml => "tenhou-xml",
            ReplayFormat::Mjai => "mjai",
        }
    }

    pub fn parse_name(name: &str) -> Result<Option<Self>, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(None),
            "bkr" | "bkr1" | "bar" => Ok(Some(ReplayFormat::Bkr)),
            "holo" | "holojong" | "hololive" | "rec" => Ok(Some(ReplayFormat::Holojong)),
            "riichicity" | "riichi-city" | "riichi_city" | "rc" | "mahjong-jp" => {
                Ok(Some(ReplayFormat::RiichiCity))
            }
            "tenhou" | "tenhou-xml" | "tenhou_xml" | "mjlog" | "xml" => {
                Ok(Some(ReplayFormat::TenhouXml))
            }
            "mjai" | "mjson" | "jsonl" => Ok(Some(ReplayFormat::Mjai)),
            other => Err(format!("unsupported replay format: {other}")),
        }
    }
}

/// Detect the replay format from raw bytes without requiring a filename extension.
pub fn detect_replay_format(data: &[u8]) -> Option<ReplayFormat> {
    if data.len() >= BKR_MAGIC.len() && &data[..BKR_MAGIC.len()] == BKR_MAGIC {
        return Some(ReplayFormat::Bkr);
    }
    if is_holojong_rec(data) {
        return Some(ReplayFormat::Holojong);
    }
    let text = std::str::from_utf8(data).ok()?;
    let trimmed = text.trim_start_matches('\u{feff}').trim_start();
    if trimmed.starts_with("<mjloggm") || trimmed.starts_with("<?xml") && trimmed.contains("<mjloggm")
    {
        return Some(ReplayFormat::TenhouXml);
    }
    if is_riichicity_json(trimmed) {
        return Some(ReplayFormat::RiichiCity);
    }
    if let Some(first_line) = trimmed.lines().find(|l| !l.trim().is_empty()) {
        if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(first_line) {
            if obj.get("type").and_then(Value::as_str).is_some() {
                return Some(ReplayFormat::Mjai);
            }
        }
    }
    None
}

/// Unified entrypoint: convert any supported replay payload into a `BkrDocument` (default BKR mode).
pub fn convert_replay_to_bkr(
    data: &[u8],
    format: Option<ReplayFormat>,
    rule: Option<GameRule>,
    config: BkrRecorderConfig,
) -> Result<(ReplayFormat, BkrDocument), String> {
    let detected = match format {
        Some(f) => f,
        None => detect_replay_format(data)
            .ok_or_else(|| "unable to detect replay format".to_owned())?,
    };
    let doc = match detected {
        ReplayFormat::Bkr => BkrDocument::from_bytes(data)?,
        ReplayFormat::Holojong => holojong_rec_to_bkr(data, rule, config)?,
        ReplayFormat::RiichiCity => {
            let text = std::str::from_utf8(data)
                .map_err(|_| "Riichi City replay must be valid UTF-8 JSON".to_owned())?;
            riichicity_json_to_bkr(text, rule, config)?
        }
        ReplayFormat::TenhouXml => {
            let text = std::str::from_utf8(data)
                .map_err(|_| "Tenhou XML replay must be valid UTF-8".to_owned())?;
            tenhou_xml_to_bkr(text, config)?
        }
        ReplayFormat::Mjai => {
            let text = std::str::from_utf8(data)
                .map_err(|_| "MJAI replay must be valid UTF-8 JSONL".to_owned())?;
            let events = parse_mjai_jsonl(text)?;
            mjai_to_bkr(&events, rule, config)?
        }
    };
    Ok((detected, doc))
}

/// Unified entrypoint: convert any supported replay payload into canonical MJAI events.
pub fn convert_replay_to_mjai(
    data: &[u8],
    format: Option<ReplayFormat>,
) -> Result<(ReplayFormat, Vec<Value>), String> {
    let detected = match format {
        Some(f) => f,
        None => detect_replay_format(data)
            .ok_or_else(|| "unable to detect replay format".to_owned())?,
    };
    let events = match detected {
        ReplayFormat::Bkr => {
            let doc = BkrDocument::from_bytes(data)?;
            bkr_to_mjai(&doc)?
        }
        ReplayFormat::Holojong => holojong_rec_to_mjai(data)?.events,
        ReplayFormat::RiichiCity => {
            let text = std::str::from_utf8(data)
                .map_err(|_| "Riichi City replay must be valid UTF-8 JSON".to_owned())?;
            riichicity_json_to_mjai(text)?.events
        }
        ReplayFormat::TenhouXml => {
            let text = std::str::from_utf8(data)
                .map_err(|_| "Tenhou XML replay must be valid UTF-8".to_owned())?;
            tenhou_xml_to_mjai(text)?
        }
        ReplayFormat::Mjai => {
            let text = std::str::from_utf8(data)
                .map_err(|_| "MJAI replay must be valid UTF-8 JSONL".to_owned())?;
            parse_mjai_jsonl(text)?
        }
    };
    Ok((detected, events))
}
