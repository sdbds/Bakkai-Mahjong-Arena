//! Tamper-evident SHA-256 hash-chained replay journal (`index\tchain_hash\tcanonical_json\n`).
//!
//! Designed for deterministic server match recording and auditability without any
//! client UI, character, or model-specific coupling.

use std::io::{BufRead, Read, Write};

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const MAX_LINE: usize = 262_144;
pub const MAX_BYTES: usize = 134_217_728;
pub const MAX_ROWS: usize = 65_536;
pub const JOURNAL_SCHEMA: &str = "bakkai.arena.replay.1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JournalStatus {
    Idle,
    Recording,
    Completed,
    Aborted,
    Failed,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JournalDocument {
    pub header: Value,
    pub rows: Vec<Value>,
    pub status: JournalStatus,
    pub result: Option<Value>,
    pub chain_hash: String,
}

fn chain_hash(previous: &str, text: &str) -> String {
    arena_json::digest_bytes(format!("{previous}\n{text}").as_bytes())
}

pub struct JournalWriter<W> {
    output: W,
    previous: String,
    rows: usize,
    bytes: usize,
    status: JournalStatus,
}

impl<W: Write> JournalWriter<W> {
    pub fn new(output: W) -> Self {
        Self {
            output,
            previous: String::new(),
            rows: 0,
            bytes: 0,
            status: JournalStatus::Idle,
        }
    }

    pub fn push(&mut self, row: &Value) -> Result<String, &'static str> {
        if matches!(
            self.status,
            JournalStatus::Failed | JournalStatus::Completed | JournalStatus::Aborted
        ) {
            return Err("journal writer is already sealed or failed");
        }
        let kind = row["kind"].as_str().ok_or("missing journal row kind")?;
        if self.rows == 0 && kind != "header" {
            self.status = JournalStatus::Failed;
            return Err("first journal row must have kind='header'");
        }
        if self.rows > 0 && kind == "header" {
            self.status = JournalStatus::Failed;
            return Err("duplicate journal header");
        }

        let bytes = arena_json::canonical_bytes(row).map_err(|_| {
            self.status = JournalStatus::Failed;
            "invalid journal JSON"
        })?;
        let text = std::str::from_utf8(&bytes).map_err(|_| {
            self.status = JournalStatus::Failed;
            "invalid journal UTF-8"
        })?;
        let hash = chain_hash(&self.previous, text);
        let line = format!("{}\t{hash}\t{text}\n", self.rows);
        if line.len() > MAX_LINE || self.bytes + line.len() > MAX_BYTES || self.rows >= MAX_ROWS {
            self.status = JournalStatus::Failed;
            return Err("journal capacity exceeded");
        }

        self.output.write_all(line.as_bytes()).map_err(|_| {
            self.status = JournalStatus::Failed;
            "journal write failed"
        })?;
        self.output.flush().map_err(|_| {
            self.status = JournalStatus::Failed;
            "journal flush failed"
        })?;

        self.previous = hash.clone();
        self.rows += 1;
        self.bytes += line.len();
        self.status = match kind {
            "complete" => JournalStatus::Completed,
            "aborted" => JournalStatus::Aborted,
            _ => JournalStatus::Recording,
        };
        Ok(hash)
    }

    pub const fn status(&self) -> JournalStatus {
        self.status
    }

    pub fn chain_hash(&self) -> &str {
        &self.previous
    }

    pub fn get_ref(&self) -> &W {
        &self.output
    }

    pub fn into_inner(self) -> W {
        self.output
    }
}

/// Verify every SHA-256 chain link and parse all rows from a replay journal.
pub fn read_journal(mut input: impl BufRead) -> Result<JournalDocument, String> {
    let mut previous = String::new();
    let mut index_expected = 0usize;
    let mut total_bytes = 0usize;
    let mut header: Option<Value> = None;
    let mut rows = Vec::new();
    let mut status = JournalStatus::Idle;
    let mut result: Option<Value> = None;

    loop {
        let mut line = Vec::new();
        input
            .by_ref()
            .take((MAX_LINE + 1) as u64)
            .read_until(b'\n', &mut line)
            .map_err(|_| "journal read failed".to_owned())?;
        if line.is_empty() {
            break;
        }
        total_bytes += line.len();
        if line.len() > MAX_LINE || total_bytes > MAX_BYTES {
            return Err("journal capacity exceeded".into());
        }
        if line.last() != Some(&b'\n') {
            return Err("truncated journal line".into());
        }
        if index_expected >= MAX_ROWS {
            return Err("journal row capacity exceeded".into());
        }
        if matches!(status, JournalStatus::Completed | JournalStatus::Aborted) {
            return Err("trailing row after journal terminal".into());
        }

        let text_line = std::str::from_utf8(&line[..line.len() - 1])
            .map_err(|_| "invalid journal UTF-8".to_owned())?;
        let mut parts = text_line.splitn(3, '\t');
        let idx_str = parts.next().ok_or("invalid journal chain")?;
        let hash = parts.next().ok_or("invalid journal chain")?;
        let payload = parts.next().ok_or("invalid journal chain")?;
        if idx_str != index_expected.to_string() || hash != chain_hash(&previous, payload) {
            return Err(format!("invalid journal chain at row {index_expected}"));
        }

        let value = arena_json::parse(payload.as_bytes(), MAX_LINE, 48)?;
        let kind = value["kind"]
            .as_str()
            .ok_or_else(|| format!("row {index_expected}: missing kind"))?;
        if index_expected == 0 {
            if kind != "header" {
                return Err("row 0 must have kind='header'".into());
            }
            header = Some(value);
            status = JournalStatus::Recording;
        } else {
            match kind {
                "header" => return Err("duplicate journal header".into()),
                "complete" => {
                    status = JournalStatus::Completed;
                    result = value.get("result").cloned();
                }
                "aborted" => {
                    status = JournalStatus::Aborted;
                }
                _ => rows.push(value),
            }
        }
        previous = hash.to_owned();
        index_expected += 1;
    }

    let header = header.ok_or("missing journal header")?;
    if status == JournalStatus::Recording {
        status = JournalStatus::Aborted;
    }
    Ok(JournalDocument {
        header,
        rows,
        status,
        result,
        chain_hash: previous,
    })
}
