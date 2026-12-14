//! Bounded decoder and canonical MJAI / BKR converter for hololive mahjong (`.rec`) replays.
//!
//! Replay files are MessagePack-CSharp `Lz4Block` payloads (`ExtType` code 99) wrapping
//! a 6-element `Majiang.ReplayRecordObject` whose `MessageLogs` follow dennou-majiang
//! (`kobalab/majiang-core`) event semantics with menfeng-indexed round arrays.
//!
//! Implemented in pure safe Rust (`#![forbid(unsafe_code)]`) with strict size, depth,
//! and element bounds so no extra third-party binary dependencies are required.

use std::collections::HashMap;

use arena_lut::rule::GameRule;
use serde_json::{Map, Value, json};

use crate::bkr::{BkrDocument, BkrRecorderConfig, mjai_to_bkr};

/// Maximum decompressed payload size allowed for a `.rec` file (8 MiB).
pub const MAX_UNCOMPRESSED_REC_BYTES: usize = 8 * 1024 * 1024;
const MAX_MSGPACK_DEPTH: usize = 32;
const MAX_MSGPACK_ITEMS: usize = 250_000;
const MAX_MSGPACK_STR_BYTES: usize = 65_536;
const LZ4_BLOCK_EXT_CODE: i8 = 99;

const HONORS: [char; 7] = ['E', 'S', 'W', 'N', 'P', 'F', 'C'];
const TENBOU_VALUES: [i64; 5] = [10_000, 5_000, 1_000, 500, 100];

// Known MessagePack unionIds observed in Suzume.Shared.MahjongEngine.dll
const UID_MENFENG: i64 = 1;
const UID_QIPAI: i64 = 2;
const UID_ZIMO: i64 = 3;
const UID_DAPAI: i64 = 6;
const UID_FULOU: i64 = 7;
const UID_HULES: i64 = 9;
const UID_BROADCAST: i64 = 13;
const UID_PINGJU: i64 = 17;
const UID_JIEJU: i64 = 18;
const UID_LIZHI: i64 = 20;

/// Decoded hololive mahjong conversion result.
#[derive(Debug, Clone)]
pub struct HolojongReplay {
    pub events: Vec<Value>,
    pub room_id: String,
    pub names: Vec<String>,
    pub player_count: usize,
}

#[derive(Debug, Clone)]
enum MsgVal {
    Nil,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(#[allow(dead_code)] f64),
    Str(String),
    Bin(#[allow(dead_code)] Vec<u8>),
    Ext(i8, Vec<u8>),
    Array(Vec<MsgVal>),
    Map(Vec<(MsgVal, MsgVal)>),
}

impl MsgVal {
    fn as_i64(&self) -> Option<i64> {
        match *self {
            MsgVal::Int(v) => Some(v),
            MsgVal::Uint(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            MsgVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[MsgVal]> {
        match self {
            MsgVal::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    fn map_get(&self, key: &str) -> Option<&MsgVal> {
        match self {
            MsgVal::Map(entries) => {
                for (k, v) in entries {
                    if let MsgVal::Str(ks) = k
                        && ks == key
                    {
                        return Some(v);
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn map_contains(&self, key: &str) -> bool {
        self.map_get(key).is_some()
    }
}

/// Quick structural check for a MessagePack `ExtType(99)` `Lz4Block` envelope.
pub fn is_holojong_rec(data: &[u8]) -> bool {
    if data.len() < 4 {
        return false;
    }
    match data[0] {
        0xC7 => data.len() >= 3 && data[2] as i8 == LZ4_BLOCK_EXT_CODE,
        0xC8 => data.len() >= 4 && data[3] as i8 == LZ4_BLOCK_EXT_CODE,
        0xC9 => data.len() >= 6 && data[5] as i8 == LZ4_BLOCK_EXT_CODE,
        _ => false,
    }
}

struct MsgpackReader<'a> {
    buf: &'a [u8],
    pos: usize,
    items: usize,
    max_depth: usize,
    max_items: usize,
    max_bin_bytes: usize,
}

impl<'a> MsgpackReader<'a> {
    fn new(buf: &'a [u8], max_bin_bytes: usize) -> Self {
        Self {
            buf,
            pos: 0,
            items: 0,
            max_depth: MAX_MSGPACK_DEPTH,
            max_items: MAX_MSGPACK_ITEMS,
            max_bin_bytes,
        }
    }

    fn read_bytes(&mut self, len: usize, limit: usize) -> Result<&'a [u8], String> {
        if len > limit || self.pos.saturating_add(len) > self.buf.len() {
            return Err("invalid msgpack length".to_owned());
        }
        let slice = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let b = self.read_bytes(1, 1)?;
        Ok(b[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2, 2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4, 4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.read_bytes(8, 8)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_str(&mut self, len: usize) -> Result<String, String> {
        let raw = self.read_bytes(len, MAX_MSGPACK_STR_BYTES)?;
        std::str::from_utf8(raw)
            .map(|s| s.to_owned())
            .map_err(|_| "invalid utf-8 in msgpack string".to_owned())
    }

    fn read_array(&mut self, count: usize, depth: usize) -> Result<MsgVal, String> {
        if count > self.max_items.saturating_sub(self.items) {
            return Err("msgpack array too large".to_owned());
        }
        let mut out = Vec::with_capacity(count.min(4096));
        for _ in 0..count {
            out.push(self.parse(depth + 1)?);
        }
        Ok(MsgVal::Array(out))
    }

    fn read_map(&mut self, count: usize, depth: usize) -> Result<MsgVal, String> {
        if count.saturating_mul(2) > self.max_items.saturating_sub(self.items) {
            return Err("msgpack map too large".to_owned());
        }
        let mut out = Vec::with_capacity(count.min(1024));
        for _ in 0..count {
            let k = self.parse(depth + 1)?;
            let v = self.parse(depth + 1)?;
            out.push((k, v));
        }
        Ok(MsgVal::Map(out))
    }

    fn parse(&mut self, depth: usize) -> Result<MsgVal, String> {
        if depth > self.max_depth {
            return Err("msgpack depth exceeded".to_owned());
        }
        self.items = self.items.saturating_add(1);
        if self.items > self.max_items {
            return Err("msgpack item limit exceeded".to_owned());
        }
        let b = self.read_u8()?;
        match b {
            0x00..=0x7F => Ok(MsgVal::Int(i64::from(b))),
            0x80..=0x8F => self.read_map(usize::from(b & 0x0F), depth),
            0x90..=0x9F => self.read_array(usize::from(b & 0x0F), depth),
            0xA0..=0xBF => Ok(MsgVal::Str(self.read_str(usize::from(b & 0x1F))?)),
            0xC0 => Ok(MsgVal::Nil),
            0xC2 => Ok(MsgVal::Bool(false)),
            0xC3 => Ok(MsgVal::Bool(true)),
            0xC4 => {
                let len = usize::from(self.read_u8()?);
                Ok(MsgVal::Bin(
                    self.read_bytes(len, self.max_bin_bytes)?.to_vec(),
                ))
            }
            0xC5 => {
                let len = usize::from(self.read_u16()?);
                Ok(MsgVal::Bin(
                    self.read_bytes(len, self.max_bin_bytes)?.to_vec(),
                ))
            }
            0xC6 => {
                let len = self.read_u32()? as usize;
                Ok(MsgVal::Bin(
                    self.read_bytes(len, self.max_bin_bytes)?.to_vec(),
                ))
            }
            0xC7 => {
                let len = usize::from(self.read_u8()?);
                let code = self.read_u8()? as i8;
                Ok(MsgVal::Ext(
                    code,
                    self.read_bytes(len, self.max_bin_bytes)?.to_vec(),
                ))
            }
            0xC8 => {
                let len = usize::from(self.read_u16()?);
                let code = self.read_u8()? as i8;
                Ok(MsgVal::Ext(
                    code,
                    self.read_bytes(len, self.max_bin_bytes)?.to_vec(),
                ))
            }
            0xC9 => {
                let len = self.read_u32()? as usize;
                let code = self.read_u8()? as i8;
                Ok(MsgVal::Ext(
                    code,
                    self.read_bytes(len, self.max_bin_bytes)?.to_vec(),
                ))
            }
            0xCA => {
                let val = f32::from_bits(self.read_u32()?);
                if !val.is_finite() {
                    return Err("non-finite float".to_owned());
                }
                Ok(MsgVal::Float(f64::from(val)))
            }
            0xCB => {
                let val = f64::from_bits(self.read_u64()?);
                if !val.is_finite() {
                    return Err("non-finite float".to_owned());
                }
                Ok(MsgVal::Float(val))
            }
            0xCC => Ok(MsgVal::Int(i64::from(self.read_u8()?))),
            0xCD => Ok(MsgVal::Int(i64::from(self.read_u16()?))),
            0xCE => Ok(MsgVal::Int(i64::from(self.read_u32()?))),
            0xCF => Ok(MsgVal::Uint(self.read_u64()?)),
            0xD0 => Ok(MsgVal::Int(i64::from(self.read_u8()? as i8))),
            0xD1 => Ok(MsgVal::Int(i64::from(self.read_u16()? as i16))),
            0xD2 => Ok(MsgVal::Int(i64::from(self.read_u32()? as i32))),
            0xD3 => Ok(MsgVal::Int(self.read_u64()? as i64)),
            0xD4 => {
                let code = self.read_u8()? as i8;
                Ok(MsgVal::Ext(
                    code,
                    self.read_bytes(1, self.max_bin_bytes)?.to_vec(),
                ))
            }
            0xD5 => {
                let code = self.read_u8()? as i8;
                Ok(MsgVal::Ext(
                    code,
                    self.read_bytes(2, self.max_bin_bytes)?.to_vec(),
                ))
            }
            0xD6 => {
                let code = self.read_u8()? as i8;
                Ok(MsgVal::Ext(
                    code,
                    self.read_bytes(4, self.max_bin_bytes)?.to_vec(),
                ))
            }
            0xD7 => {
                let code = self.read_u8()? as i8;
                Ok(MsgVal::Ext(
                    code,
                    self.read_bytes(8, self.max_bin_bytes)?.to_vec(),
                ))
            }
            0xD8 => {
                let code = self.read_u8()? as i8;
                Ok(MsgVal::Ext(
                    code,
                    self.read_bytes(16, self.max_bin_bytes)?.to_vec(),
                ))
            }
            0xD9 => {
                let len = usize::from(self.read_u8()?);
                Ok(MsgVal::Str(self.read_str(len)?))
            }
            0xDA => {
                let len = usize::from(self.read_u16()?);
                Ok(MsgVal::Str(self.read_str(len)?))
            }
            0xDB => {
                let len = self.read_u32()? as usize;
                Ok(MsgVal::Str(self.read_str(len)?))
            }
            0xDC => {
                let count = usize::from(self.read_u16()?);
                self.read_array(count, depth)
            }
            0xDD => {
                let count = self.read_u32()? as usize;
                self.read_array(count, depth)
            }
            0xDE => {
                let count = usize::from(self.read_u16()?);
                self.read_map(count, depth)
            }
            0xDF => {
                let count = self.read_u32()? as usize;
                self.read_map(count, depth)
            }
            0xE0..=0xFF => Ok(MsgVal::Int(i64::from(b as i8))),
            _ => Err(format!("unsupported msgpack tag 0x{b:02x}")),
        }
    }
}

fn unpack_msgpack(
    buf: &[u8],
    max_bin_bytes: usize,
    strict_eof: bool,
) -> Result<(MsgVal, usize), String> {
    let mut reader = MsgpackReader::new(buf, max_bin_bytes);
    let val = reader.parse(0)?;
    if strict_eof && reader.pos != buf.len() {
        return Err("trailing bytes after msgpack root".to_owned());
    }
    Ok((val, reader.pos))
}

/// Decompress a single raw LZ4 block with strict bounds against decompression bombs.
pub fn lz4_block_decompress(
    src: &[u8],
    expected_size: usize,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    if expected_size == 0 || expected_size > max_bytes {
        return Err("invalid uncompressed size".to_owned());
    }
    let mut out = Vec::with_capacity(expected_size.min(1024 * 1024));
    let mut i = 0usize;
    let n = src.len();

    while i < n {
        let token = src[i];
        i += 1;
        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            loop {
                if i >= n {
                    return Err("truncated lz4 literal length".to_owned());
                }
                let b = src[i];
                i += 1;
                lit_len = lit_len
                    .checked_add(usize::from(b))
                    .ok_or_else(|| "lz4 literal overflow".to_owned())?;
                if lit_len > expected_size.saturating_sub(out.len()) {
                    return Err("lz4 literal overflow".to_owned());
                }
                if b != 255 {
                    break;
                }
            }
        }
        if i.saturating_add(lit_len) > n || out.len().saturating_add(lit_len) > expected_size {
            return Err("lz4 literal out of bounds".to_owned());
        }
        out.extend_from_slice(&src[i..i + lit_len]);
        i += lit_len;
        if i >= n {
            break;
        }
        if i + 2 > n {
            return Err("truncated lz4 offset".to_owned());
        }
        let offset = usize::from(u16::from_le_bytes([src[i], src[i + 1]]));
        i += 2;
        if offset == 0 || offset > out.len() {
            return Err("invalid lz4 offset".to_owned());
        }
        let mut match_len = usize::from(token & 0x0F) + 4;
        if (token & 0x0F) == 15 {
            loop {
                if i >= n {
                    return Err("truncated lz4 match length".to_owned());
                }
                let b = src[i];
                i += 1;
                match_len = match_len
                    .checked_add(usize::from(b))
                    .ok_or_else(|| "lz4 match overflow".to_owned())?;
                if match_len > expected_size.saturating_sub(out.len()) {
                    return Err("lz4 match overflow".to_owned());
                }
                if b != 255 {
                    break;
                }
            }
        }
        if out.len().saturating_add(match_len) > expected_size {
            return Err("lz4 match out of bounds".to_owned());
        }
        let start = out.len() - offset;
        for j in 0..match_len {
            let byte = out[start + j];
            out.push(byte);
        }
    }

    if out.len() != expected_size {
        return Err("lz4 uncompressed size mismatch".to_owned());
    }
    Ok(out)
}

fn decode_holojong_root(data: &[u8], max_uncompressed_bytes: usize) -> Result<Vec<MsgVal>, String> {
    let (outer, _) = unpack_msgpack(data, data.len(), true)?;
    let root = match outer {
        MsgVal::Ext(code, ext_data) => {
            if code != LZ4_BLOCK_EXT_CODE {
                return Err("unsupported msgpack ext type".to_owned());
            }
            let (len_val, header_len) = unpack_msgpack(&ext_data, ext_data.len(), false)?;
            let uncomp_len = len_val
                .as_i64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| "invalid uncompressed payload size".to_owned())?;
            if uncomp_len == 0 || uncomp_len > max_uncompressed_bytes {
                return Err("invalid uncompressed payload size".to_owned());
            }
            let plain =
                lz4_block_decompress(&ext_data[header_len..], uncomp_len, max_uncompressed_bytes)?;
            let (decoded, _) = unpack_msgpack(&plain, max_uncompressed_bytes, true)?;
            decoded
        }
        other => other,
    };

    match root {
        MsgVal::Array(arr) if arr.len() == 6 => Ok(arr),
        _ => Err("ReplayRecordObject must be a 6-element list".to_owned()),
    }
}

fn majiang_tile(suit: char, digit: char) -> Result<String, String> {
    match suit {
        'm' | 'p' | 's' => {
            if digit == '0' {
                Ok(format!("5{suit}r"))
            } else if ('1'..='9').contains(&digit) {
                Ok(format!("{digit}{suit}"))
            } else {
                Err(format!("invalid tile: {suit}{digit}"))
            }
        }
        'z' if ('1'..='7').contains(&digit) => {
            let idx = (digit as usize) - ('1' as usize);
            Ok(HONORS[idx].to_string())
        }
        _ => Err(format!("invalid tile: {suit}{digit}")),
    }
}

fn is_tile_token(s: &str) -> bool {
    let mut chars = s.chars();
    match (chars.next(), chars.next(), chars.next()) {
        (Some(suit @ ('m' | 'p' | 's' | 'z')), Some(d @ '0'..='9'), None) => {
            suit != 'z' || ('1'..='7').contains(&d)
        }
        _ => false,
    }
}

fn majiang_tile_str(val: Option<&MsgVal>) -> Result<String, String> {
    let text = val
        .and_then(MsgVal::as_str)
        .ok_or_else(|| "tile must be string".to_owned())?;
    let mut chars = text.chars();
    match (chars.next(), chars.next(), chars.next()) {
        (Some(suit), Some(digit), None) => majiang_tile(suit, digit),
        _ => Err(format!("invalid tile token: {text:?}")),
    }
}

fn tile_kind(mj: &str) -> &str {
    if mj.len() == 3 && mj.ends_with('r') {
        &mj[..2]
    } else {
        mj
    }
}

fn parse_shoupai(val: &MsgVal) -> Result<Vec<String>, String> {
    let text = val
        .as_str()
        .ok_or_else(|| "invalid shoupai string".to_owned())?;
    if text.is_empty() || text.len() > 128 {
        return Err("invalid shoupai string".to_owned());
    }
    let hand_part = text.split(',').next().unwrap_or("");
    let mut suit: Option<char> = None;
    let mut tiles = Vec::with_capacity(13);
    for ch in hand_part.chars() {
        match ch {
            'm' | 'p' | 's' | 'z' => suit = Some(ch),
            '0'..='9' => {
                let s = suit.ok_or_else(|| "digit before suit in shoupai".to_owned())?;
                tiles.push(majiang_tile(s, ch)?);
            }
            _ => return Err(format!("unexpected character {ch:?} in shoupai")),
        }
    }
    if tiles.len() != 13 {
        return Err(format!(
            "expected 13 initial hand tiles, got {}",
            tiles.len()
        ));
    }
    Ok(tiles)
}

fn parse_int_score(val: &MsgVal) -> Result<i64, String> {
    let parsed = match val {
        MsgVal::Int(v) => *v,
        MsgVal::Uint(v) => i64::try_from(*v).map_err(|_| "score out of range".to_owned())?,
        MsgVal::Str(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed.len() > 9 {
                return Err(format!("invalid integer score: {s:?}"));
            }
            trimmed
                .parse::<i64>()
                .map_err(|_| format!("invalid integer score: {s:?}"))?
        }
        _ => return Err("invalid integer score".to_owned()),
    };
    if !(-1_000_000..=1_000_000).contains(&parsed) {
        return Err(format!("score out of range: {parsed}"));
    }
    Ok(parsed)
}

fn parse_kyotaku(val: Option<&MsgVal>) -> Result<i64, String> {
    let Some(v) = val else {
        return Ok(0);
    };
    if let Some(n) = v.as_i64() {
        if (0..=100).contains(&n) {
            return Ok(n);
        }
        return Err(format!("invalid lizhibang: {n}"));
    }
    if let Some(arr) = v.as_array()
        && arr.len() == 5
    {
        let mut total = 0i64;
        for (item, &unit) in arr.iter().zip(TENBOU_VALUES.iter()) {
            let c = item
                .as_i64()
                .ok_or_else(|| "invalid lizhibang tenbou count".to_owned())?;
            if !(0..=100).contains(&c) {
                return Err("invalid lizhibang tenbou count".to_owned());
            }
            total += c * unit;
        }
        if total % 1000 != 0 {
            return Err(format!("non-1000 kyotaku stick sum: {total}"));
        }
        return Ok(total / 1000);
    }
    Err("invalid lizhibang".to_owned())
}

fn extract_players(player_info: &MsgVal) -> Result<Vec<String>, String> {
    let outer = player_info
        .as_array()
        .ok_or_else(|| "hololive mahjong replay missing player_info".to_owned())?;
    if outer.is_empty() {
        return Err("hololive mahjong replay missing player_info".to_owned());
    }
    let rows = if outer.len() == 1 {
        outer[0].as_array().unwrap_or(outer)
    } else {
        outer
    };
    if rows.len() != 3 && rows.len() != 4 {
        return Err("only 3-player or 4-player hololive mahjong replays are supported".to_owned());
    }
    let seat_count = rows.len();
    let mut by_seat: HashMap<usize, String> = HashMap::with_capacity(seat_count);
    for row in rows {
        let cols = row
            .as_array()
            .ok_or_else(|| "invalid hololive mahjong player row".to_owned())?;
        if cols.len() < 2 {
            return Err("invalid hololive mahjong player row".to_owned());
        }
        let info = cols[1]
            .as_array()
            .ok_or_else(|| "invalid hololive mahjong player entry".to_owned())?;
        if info.len() < 3 {
            return Err("invalid hololive mahjong player entry".to_owned());
        }
        let seat_i64 = info[0]
            .as_i64()
            .ok_or_else(|| "invalid player seat index".to_owned())?;
        let seat = usize::try_from(seat_i64).map_err(|_| "invalid player seat index".to_owned())?;
        if seat >= seat_count || by_seat.contains_key(&seat) {
            return Err("duplicate or out-of-range player seat".to_owned());
        }
        let raw_name = info[2]
            .as_array()
            .and_then(|profile| profile.get(1))
            .and_then(MsgVal::as_str)
            .unwrap_or("");
        let clean: String = raw_name.trim().chars().take(128).collect();
        let name = if clean.is_empty() {
            format!("Player {seat}")
        } else {
            clean
        };
        by_seat.insert(seat, name);
    }
    (0..seat_count)
        .map(|s| {
            by_seat
                .remove(&s)
                .ok_or_else(|| format!("missing player seat {s}"))
        })
        .collect()
}

fn validate_game_rules(game_info: &MsgVal, player_count: usize) -> Result<(), String> {
    let outer = game_info
        .as_array()
        .ok_or_else(|| "hololive mahjong replay missing game_info".to_owned())?;
    if outer.len() < 2 {
        return Err("hololive mahjong replay missing game_info".to_owned());
    }
    let rule = outer[1]
        .as_array()
        .ok_or_else(|| "invalid hololive mahjong rule array".to_owned())?;
    if rule.len() < 3 {
        return Err("invalid hololive mahjong rule array".to_owned());
    }
    if rule[1].as_i64() != Some(player_count as i64) {
        return Err("hololive mahjong player count mismatch with rules".to_owned());
    }
    let expected_start = if player_count == 3 { 35_000 } else { 25_000 };
    if rule[2].as_i64() != Some(expected_start) {
        return Err(format!(
            "unsupported starting score (expected {expected_start} for {player_count}P)"
        ));
    }
    if let Some(aka_arr) = rule.get(35).and_then(MsgVal::as_array)
        && aka_arr.len() == 3
    {
        let aka: Option<Vec<i64>> = aka_arr.iter().map(MsgVal::as_i64).collect();
        if let Some(a) = aka {
            if player_count == 3 {
                if a != [0, 1, 1] && a != [1, 1, 1] {
                    return Err("unsupported 3P aka dora configuration".to_owned());
                }
            } else if a != [1, 1, 1] {
                return Err("unsupported 4P aka dora configuration".to_owned());
            }
        }
    }
    Ok(())
}

fn rotate_menfeng_scores(
    raw: Option<&MsgVal>,
    jushu: usize,
    player_count: usize,
) -> Result<Vec<i64>, String> {
    let arr = raw
        .and_then(MsgVal::as_array)
        .ok_or_else(|| format!("expected {player_count}-element score/delta array"))?;
    if arr.len() != player_count {
        return Err(format!("expected {player_count}-element score/delta array"));
    }
    let mut out = vec![0i64; player_count];
    for (menfeng, val) in arr.iter().enumerate() {
        out[(jushu + menfeng) % player_count] = parse_int_score(val)?;
    }
    Ok(out)
}

fn is_meld_string(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(suit) = chars.next() else {
        return false;
    };
    if !matches!(suit, 'm' | 'p' | 's' | 'z') {
        return false;
    }
    let rest: String = chars.collect();
    (3..=6).contains(&rest.len())
        && rest
            .chars()
            .all(|c: char| c.is_ascii_digit() || matches!(c, '-' | '=' | '+'))
}

fn is_babei_m(s: &str) -> bool {
    matches!(
        s,
        "z4" | "z4_" | "z4*" | "z4b" | "z4-" | "z4+" | "z4=" | "4z" | "4z_" | "4z*" | "N"
    )
}

type MeldToken = (String, Option<char>);
type ParsedMeldTokens = (char, Vec<MeldToken>);

fn parse_meld_tokens(meld_str: &str) -> Result<ParsedMeldTokens, String> {
    if !is_meld_string(meld_str) {
        return Err(format!("invalid meld string: {meld_str:?}"));
    }
    let mut chars = meld_str.chars();
    let suit = chars
        .next()
        .ok_or_else(|| format!("empty meld string: {meld_str:?}"))?;
    let mut tokens: Vec<MeldToken> = Vec::with_capacity(4);
    for ch in chars {
        if ch.is_ascii_digit() {
            tokens.push((majiang_tile(suit, ch)?, None));
        } else if matches!(ch, '-' | '=' | '+') {
            let last = tokens
                .last_mut()
                .ok_or_else(|| format!("misplaced meld direction marker in {meld_str:?}"))?;
            if last.1.is_some() {
                return Err(format!("duplicate meld direction marker in {meld_str:?}"));
            }
            last.1 = Some(ch);
        } else {
            return Err(format!("invalid meld char {ch:?}"));
        }
    }
    if tokens.len() != 3 && tokens.len() != 4 {
        return Err(format!("invalid meld tile count in {meld_str:?}"));
    }
    Ok((suit, tokens))
}

fn remove_from_hand(hand: &mut Vec<String>, tiles: &[String]) -> Result<(), String> {
    for t in tiles {
        if let Some(pos) = hand.iter().position(|x| x == t) {
            hand.remove(pos);
        } else {
            return Err(format!("tile {t} not found in hand"));
        }
    }
    Ok(())
}

fn multiset_eq(a: &[String], b: &[String]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut counts: HashMap<&str, i32> = HashMap::new();
    for x in a {
        *counts.entry(x.as_str()).or_insert(0) += 1;
    }
    for y in b {
        *counts.entry(y.as_str()).or_insert(0) -= 1;
    }
    counts.values().all(|&c| c == 0)
}

/// Decode a hololive mahjong `.rec` binary and return seat-ordered player names.
pub fn extract_holojong_players(data: &[u8]) -> Result<Vec<String>, String> {
    let root = decode_holojong_root(data, MAX_UNCOMPRESSED_REC_BYTES)?;
    let names = extract_players(&root[2])?;
    validate_game_rules(&root[3], names.len())?;
    Ok(names)
}

/// Decode and convert a hololive mahjong `.rec` binary into canonical MJAI events.
pub fn holojong_rec_to_mjai(data: &[u8]) -> Result<HolojongReplay, String> {
    let root = decode_holojong_root(data, MAX_UNCOMPRESSED_REC_BYTES)?;
    let room_id = root[1]
        .as_array()
        .and_then(|a| a.first())
        .and_then(MsgVal::as_str)
        .map(|s| s.trim().chars().take(128).collect::<String>())
        .unwrap_or_default();

    let names = extract_players(&root[2])?;
    let player_count = names.len();
    let is_sanma = player_count == 3;
    validate_game_rules(&root[3], player_count)?;

    let raw_logs = root[5]
        .map_get("messagelogs")
        .and_then(MsgVal::as_array)
        .ok_or_else(|| "hololive mahjong replay missing messagelogs".to_owned())?;
    if !(5..=16_000).contains(&raw_logs.len()) {
        return Err("hololive mahjong replay event count out of bounds".to_owned());
    }

    let mut events: Vec<Value> = Vec::with_capacity(raw_logs.len() + 4);
    events.push(json!({
        "type": "start_game",
        "names": names,
        "aka_flag": true,
    }));

    let mut in_kyoku = false;
    let mut jushu: usize = 0;
    let mut hands: Vec<Vec<String>> = vec![Vec::new(); player_count];
    let mut pons: Vec<Vec<Vec<String>>> = vec![Vec::new(); player_count];
    let mut pending_riichi_actor: Option<usize> = None;
    let mut last_discard_actor: Option<usize> = None;
    let mut last_discard_tile: Option<String> = None;
    let mut has_jieju = false;
    let mut rounds: usize = 0;

    let abs_seat = |menfeng_val: Option<&MsgVal>, jushu: usize| -> Result<usize, String> {
        let m = menfeng_val
            .and_then(MsgVal::as_i64)
            .ok_or_else(|| "invalid menfeng".to_owned())?;
        let mu = usize::try_from(m).map_err(|_| "invalid menfeng".to_owned())?;
        if mu >= player_count {
            return Err(format!("menfeng out of range: {mu}"));
        }
        Ok((jushu + mu) % player_count)
    };

    let flush_pending_riichi = |pending: &mut Option<usize>, events: &mut Vec<Value>| {
        if let Some(actor) = pending.take() {
            events.push(json!({"type": "reach_accepted", "actor": actor}));
        }
    };

    for entry in raw_logs {
        let pair = entry
            .as_array()
            .ok_or_else(|| "malformed message log entry".to_owned())?;
        if pair.len() != 2 {
            return Err("malformed message log entry".to_owned());
        }
        let uid = pair[0]
            .as_i64()
            .ok_or_else(|| "malformed message log unionId".to_owned())?;
        let payload = &pair[1];
        if !matches!(payload, MsgVal::Map(_)) {
            return Err("malformed message log payload".to_owned());
        }

        if uid == UID_MENFENG || uid == UID_BROADCAST {
            continue;
        }

        if uid == UID_QIPAI {
            if in_kyoku {
                return Err("nested QipaiMessage without round termination".to_owned());
            }
            let zf = payload
                .map_get("zhuangfeng")
                .and_then(MsgVal::as_i64)
                .ok_or_else(|| "invalid zhuangfeng".to_owned())?;
            if !(0..=3).contains(&zf) {
                return Err("invalid zhuangfeng".to_owned());
            }
            let ju = payload
                .map_get("jushu")
                .and_then(MsgVal::as_i64)
                .ok_or_else(|| "invalid jushu".to_owned())?;
            if !(0..player_count as i64).contains(&ju) {
                return Err("invalid jushu".to_owned());
            }
            let cb = payload
                .map_get("changbang")
                .and_then(MsgVal::as_i64)
                .ok_or_else(|| "invalid changbang".to_owned())?;
            if !(0..=255).contains(&cb) {
                return Err("invalid changbang".to_owned());
            }
            jushu = ju as usize;
            let kyotaku = parse_kyotaku(payload.map_get("lizhibang"))?;
            let scores = rotate_menfeng_scores(payload.map_get("defen"), jushu, player_count)?;
            let dora_marker = majiang_tile_str(payload.map_get("baopai"))?;
            let raw_shoupai = payload
                .map_get("shoupai")
                .and_then(MsgVal::as_array)
                .ok_or_else(|| format!("expected {player_count} shoupai strings"))?;
            if raw_shoupai.len() != player_count {
                return Err(format!("expected {player_count} shoupai strings"));
            }
            let mut tehais: Vec<Vec<String>> = vec![Vec::new(); player_count];
            for (menfeng, hand_val) in raw_shoupai.iter().enumerate() {
                tehais[(jushu + menfeng) % player_count] = parse_shoupai(hand_val)?;
            }

            rounds += 1;
            if rounds > 32 {
                return Err("round count exceeds limit".to_owned());
            }
            hands = tehais.clone();
            pons = vec![Vec::new(); player_count];
            pending_riichi_actor = None;
            last_discard_actor = None;
            last_discard_tile = None;
            in_kyoku = true;

            events.push(json!({
                "type": "start_kyoku",
                "bakaze": HONORS[zf as usize].to_string(),
                "kyoku": jushu + 1,
                "honba": cb,
                "kyotaku": kyotaku,
                "oya": jushu,
                "scores": scores,
                "dora_marker": dora_marker,
                "tehais": tehais,
            }));
            continue;
        }

        if uid == UID_ZIMO {
            if !in_kyoku {
                return Err("zimo outside kyoku".to_owned());
            }
            flush_pending_riichi(&mut pending_riichi_actor, &mut events);
            let actor = abs_seat(payload.map_get("l"), jushu)?;
            let pai = majiang_tile_str(payload.map_get("p"))?;
            hands[actor].push(pai.clone());
            events.push(json!({"type": "tsumo", "actor": actor, "pai": pai}));
            last_discard_actor = None;
            last_discard_tile = None;
            continue;
        }

        if uid == UID_DAPAI {
            if !in_kyoku {
                return Err("dapai outside kyoku".to_owned());
            }
            flush_pending_riichi(&mut pending_riichi_actor, &mut events);
            let actor = abs_seat(payload.map_get("l"), jushu)?;
            let raw_p = payload
                .map_get("p")
                .and_then(MsgVal::as_str)
                .ok_or_else(|| "invalid dapai token".to_owned())?;
            let chars: Vec<char> = raw_p.chars().collect();
            if chars.len() < 2 || chars.len() > 4 {
                return Err(format!("invalid dapai token: {raw_p:?}"));
            }
            let pai = majiang_tile(chars[0], chars[1])?;
            let suffix = &chars[2..];
            if suffix.iter().any(|&c| c != '_' && c != '*') {
                return Err(format!("invalid dapai suffix: {raw_p:?}"));
            }
            let tsumogiri = suffix.contains(&'_');
            let lizhiflag = match payload.map_get("lizhiflag") {
                Some(MsgVal::Bool(b)) => *b,
                Some(MsgVal::Int(n)) => *n != 0,
                _ => false,
            };
            let declares_riichi = suffix.contains(&'*') || lizhiflag;
            if declares_riichi {
                events.push(json!({"type": "reach", "actor": actor}));
                pending_riichi_actor = Some(actor);
            }
            remove_from_hand(&mut hands[actor], std::slice::from_ref(&pai))?;
            events.push(json!({
                "type": "dahai",
                "actor": actor,
                "pai": pai,
                "tsumogiri": tsumogiri,
            }));
            last_discard_actor = Some(actor);
            last_discard_tile = Some(pai);
            continue;
        }

        if uid == UID_LIZHI {
            if !in_kyoku {
                return Err("lizhi outside kyoku".to_owned());
            }
            let actor = abs_seat(payload.map_get("l"), jushu)?;
            if pending_riichi_actor == Some(actor) {
                events.push(json!({"type": "reach_accepted", "actor": actor}));
                pending_riichi_actor = None;
            }
            continue;
        }

        if uid == UID_FULOU {
            let m_val = payload
                .map_get("m")
                .and_then(MsgVal::as_str)
                .ok_or_else(|| "fulou missing meld string".to_owned())?;
            let actor = abs_seat(payload.map_get("l"), jushu)?;
            handle_meld(
                in_kyoku,
                is_sanma,
                actor,
                m_val,
                &mut hands,
                &mut pons,
                &mut pending_riichi_actor,
                &mut last_discard_actor,
                &mut last_discard_tile,
                &mut events,
            )?;
            continue;
        }

        if uid == UID_HULES {
            if !in_kyoku {
                return Err("hules outside kyoku".to_owned());
            }
            // If a riichi declaration tile was ronned, riichi is NOT accepted.
            pending_riichi_actor = None;
            let hules = payload
                .map_get("hules")
                .and_then(MsgVal::as_array)
                .ok_or_else(|| "hules list is empty".to_owned())?;
            if hules.is_empty() {
                return Err("hules list is empty".to_owned());
            }
            let outer_raw = payload
                .map_get("Fenpei")
                .or_else(|| payload.map_get("fenpei"));
            let outer_deltas = match outer_raw {
                Some(MsgVal::Nil) | None => None,
                Some(v) => Some(rotate_menfeng_scores(Some(v), jushu, player_count)?),
            };

            let mut per_hule_deltas: Vec<Option<Vec<i64>>> = Vec::with_capacity(hules.len());
            for h in hules {
                if !matches!(h, MsgVal::Map(_)) {
                    return Err("invalid hule object".to_owned());
                }
                let fp = h.map_get("fenpei");
                let d = match fp {
                    Some(MsgVal::Nil) | None => None,
                    Some(v) => Some(rotate_menfeng_scores(Some(v), jushu, player_count)?),
                };
                per_hule_deltas.push(d);
            }

            let all_individual = per_hule_deltas.iter().all(Option::is_some);
            let use_individual_deltas = all_individual
                && (outer_deltas.is_none() || hules.len() == 1 || {
                    let mut summed = vec![0i64; player_count];
                    for d in per_hule_deltas.iter().flatten() {
                        for i in 0..player_count {
                            summed[i] += d[i];
                        }
                    }
                    outer_deltas.as_ref() == Some(&summed)
                });

            for (h_idx, h) in hules.iter().enumerate() {
                let actor = abs_seat(h.map_get("l"), jushu)?;
                let target = match h.map_get("fangzhongjia") {
                    None | Some(MsgVal::Nil) => actor,
                    Some(fz) => abs_seat(Some(fz), jushu)?,
                };
                let mut ev = Map::new();
                ev.insert("type".to_owned(), json!("hora"));
                ev.insert("actor".to_owned(), json!(actor));
                ev.insert("target".to_owned(), json!(target));
                if use_individual_deltas {
                    if let Some(d) = &per_hule_deltas[h_idx] {
                        ev.insert("deltas".to_owned(), json!(d));
                    }
                } else if h_idx == hules.len() - 1
                    && let Some(d) = &outer_deltas
                {
                    ev.insert("deltas".to_owned(), json!(d));
                }
                if let Some(fubaopai) = h.map_get("fubaopai").and_then(MsgVal::as_array)
                    && !fubaopai.is_empty()
                {
                    let mut ura = Vec::with_capacity(fubaopai.len());
                    for t in fubaopai {
                        ura.push(majiang_tile_str(Some(t))?);
                    }
                    ev.insert("ura_markers".to_owned(), json!(ura));
                }
                events.push(Value::Object(ev));
            }
            events.push(json!({"type": "end_kyoku"}));
            in_kyoku = false;
            last_discard_actor = None;
            last_discard_tile = None;
            continue;
        }

        if uid == UID_PINGJU {
            if !in_kyoku {
                return Err("pingju outside kyoku".to_owned());
            }
            flush_pending_riichi(&mut pending_riichi_actor, &mut events);
            let mut ev_ryu = Map::new();
            ev_ryu.insert("type".to_owned(), json!("ryukyoku"));
            if let Some(fp) = payload.map_get("fenpei")
                && !matches!(fp, MsgVal::Nil)
            {
                let deltas = rotate_menfeng_scores(Some(fp), jushu, player_count)?;
                ev_ryu.insert("deltas".to_owned(), json!(deltas));
            }
            events.push(Value::Object(ev_ryu));
            events.push(json!({"type": "end_kyoku"}));
            in_kyoku = false;
            last_discard_actor = None;
            last_discard_tile = None;
            continue;
        }

        if uid == UID_JIEJU {
            if in_kyoku {
                return Err("jieju arrived inside unfinished kyoku".to_owned());
            }
            if let Some(defen) = payload.map_get("defen")
                && !matches!(defen, MsgVal::Nil)
            {
                let arr = defen
                    .as_array()
                    .ok_or_else(|| "invalid jieju final scores".to_owned())?;
                if arr.len() != player_count {
                    return Err("invalid jieju final scores".to_owned());
                }
                for s_val in arr {
                    parse_int_score(s_val)?;
                }
            }
            has_jieju = true;
            continue;
        }

        // Shape-based handling for Babei / Kan / Rinshan / Kaigang unionIds
        if in_kyoku {
            if let Some(bp) = payload.map_get("baopai").and_then(MsgVal::as_str)
                && !payload.map_contains("shoupai")
                && !payload.map_contains("defen")
                && is_tile_token(bp)
            {
                let marker = majiang_tile_str(Some(&MsgVal::Str(bp.to_owned())))?;
                events.push(json!({"type": "dora", "dora_marker": marker}));
                continue;
            }
            if is_sanma
                && let (Some(l_val), Some(m_str)) = (
                    payload.map_get("l"),
                    payload.map_get("m").and_then(MsgVal::as_str),
                )
                && l_val.as_i64().is_some()
                && is_babei_m(m_str)
            {
                flush_pending_riichi(&mut pending_riichi_actor, &mut events);
                let actor = abs_seat(Some(l_val), jushu)?;
                remove_from_hand(&mut hands[actor], &["N".to_owned()])?;
                events.push(json!({"type": "kita", "actor": actor, "pai": "N"}));
                last_discard_actor = None;
                last_discard_tile = None;
                continue;
            }
            if let (Some(l_val), Some(m_str)) = (
                payload.map_get("l"),
                payload.map_get("m").and_then(MsgVal::as_str),
            ) && l_val.as_i64().is_some()
                && is_meld_string(m_str)
            {
                let actor = abs_seat(Some(l_val), jushu)?;
                handle_meld(
                    in_kyoku,
                    is_sanma,
                    actor,
                    m_str,
                    &mut hands,
                    &mut pons,
                    &mut pending_riichi_actor,
                    &mut last_discard_actor,
                    &mut last_discard_tile,
                    &mut events,
                )?;
                continue;
            }
            if let (Some(l_val), Some(p_str)) = (
                payload.map_get("l"),
                payload.map_get("p").and_then(MsgVal::as_str),
            ) && l_val.as_i64().is_some()
                && !payload.map_contains("lizhiflag")
                && is_tile_token(p_str)
            {
                flush_pending_riichi(&mut pending_riichi_actor, &mut events);
                let actor = abs_seat(Some(l_val), jushu)?;
                let pai = majiang_tile_str(Some(&MsgVal::Str(p_str.to_owned())))?;
                hands[actor].push(pai.clone());
                events.push(json!({"type": "tsumo", "actor": actor, "pai": pai}));
                last_discard_actor = None;
                last_discard_tile = None;
                continue;
            }
        }
    }

    if !has_jieju || in_kyoku || rounds == 0 {
        return Err("hololive mahjong replay is incomplete (missing jieju)".to_owned());
    }
    if let Some(res_outer) = root[4].as_array()
        && let Some(first) = res_outer.first()
    {
        let res_scores = first
            .as_array()
            .ok_or_else(|| "hololive mahjong replay missing final scores".to_owned())?;
        if res_scores.len() != player_count {
            return Err("hololive mahjong replay missing final scores".to_owned());
        }
    }

    events.push(json!({"type": "end_game"}));
    Ok(HolojongReplay {
        events,
        room_id,
        names,
        player_count,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Holojong replay state transition helper mirrors per-kyoku mutable state"
)]
fn handle_meld(
    in_kyoku: bool,
    is_sanma: bool,
    actor: usize,
    meld_str: &str,
    hands: &mut [Vec<String>],
    pons: &mut [Vec<Vec<String>>],
    pending_riichi_actor: &mut Option<usize>,
    last_discard_actor: &mut Option<usize>,
    last_discard_tile: &mut Option<String>,
    events: &mut Vec<Value>,
) -> Result<(), String> {
    if !in_kyoku {
        return Err("meld outside kyoku".to_owned());
    }
    let (_, tokens) = parse_meld_tokens(meld_str)?;
    let markers: Vec<(usize, char)> = tokens
        .iter()
        .enumerate()
        .filter_map(|(i, (_, mk))| mk.map(|c| (i, c)))
        .collect();
    let tiles: Vec<String> = tokens.iter().map(|(t, _)| t.clone()).collect();
    let first_kind = tile_kind(&tiles[0]);
    let all_same_kind = tiles.iter().all(|t| tile_kind(t) == first_kind);

    if tokens.len() == 4 && markers.is_empty() {
        if !all_same_kind {
            return Err(format!("invalid ankan meld: {meld_str:?}"));
        }
        if let Some(r_actor) = pending_riichi_actor.take() {
            events.push(json!({"type": "reach_accepted", "actor": r_actor}));
        }
        remove_from_hand(&mut hands[actor], &tiles)?;
        events.push(json!({"type": "ankan", "actor": actor, "consumed": tiles}));
        *last_discard_actor = None;
        *last_discard_tile = None;
        return Ok(());
    }

    if markers.len() != 1 {
        return Err(format!(
            "expected one direction marker in meld: {meld_str:?}"
        ));
    }
    let (mk_idx, mk) = markers[0];

    if tokens.len() == 4 && mk_idx == 2 {
        if !all_same_kind {
            return Err(format!("invalid kakan meld: {meld_str:?}"));
        }
        if let Some(r_actor) = pending_riichi_actor.take() {
            events.push(json!({"type": "reach_accepted", "actor": r_actor}));
        }
        let added_tile = tiles[3].clone();
        let pon_candidates = &tiles[..3];
        let pos = pons[actor]
            .iter()
            .position(|p| multiset_eq(p, pon_candidates))
            .or_else(|| {
                pons[actor]
                    .iter()
                    .position(|p| !p.is_empty() && tile_kind(&p[0]) == first_kind)
            })
            .ok_or_else(|| format!("kakan missing prior pon: {meld_str:?}"))?;
        let matching = pons[actor].remove(pos);
        remove_from_hand(&mut hands[actor], std::slice::from_ref(&added_tile))?;
        events.push(json!({
            "type": "kakan",
            "actor": actor,
            "pai": added_tile,
            "consumed": matching,
        }));
        *last_discard_actor = None;
        *last_discard_tile = None;
        return Ok(());
    }

    if let Some(r_actor) = pending_riichi_actor.take() {
        events.push(json!({"type": "reach_accepted", "actor": r_actor}));
    }
    let (Some(ld_actor), Some(ld_tile)) = (*last_discard_actor, last_discard_tile.as_ref()) else {
        return Err(format!("open meld without preceding discard: {meld_str:?}"));
    };
    let target = if is_sanma {
        match mk {
            '+' => (actor + 1) % 3,
            '-' => (actor + 2) % 3,
            '=' if ld_actor != actor => ld_actor,
            _ => return Err(format!("invalid 3P meld direction marker: {meld_str:?}")),
        }
    } else {
        let offset = match mk {
            '+' => 1,
            '=' => 2,
            '-' => 3,
            _ => return Err(format!("invalid meld direction marker: {meld_str:?}")),
        };
        (actor + offset) % 4
    };
    if target != ld_actor {
        return Err(format!("open meld target mismatch: {target} != {ld_actor}"));
    }

    let mut remaining = tiles.clone();
    let claimed = if let Some(pos) = remaining.iter().position(|t| t == ld_tile) {
        remaining.remove(pos)
    } else if tokens[mk_idx].0 == *ld_tile {
        remaining.remove(mk_idx)
    } else {
        return Err(format!(
            "open meld tile mismatch: {meld_str:?} vs {ld_tile:?}"
        ));
    };

    let mtype = if tokens.len() == 4 {
        if !all_same_kind {
            return Err(format!("invalid daiminkan meld: {meld_str:?}"));
        }
        "daiminkan"
    } else if all_same_kind {
        "pon"
    } else {
        if is_sanma {
            return Err(format!("chi not allowed in 3P: {meld_str:?}"));
        }
        if mk != '-' {
            return Err(format!("chi must claim from kamicha: {meld_str:?}"));
        }
        "chi"
    };

    remove_from_hand(&mut hands[actor], &remaining)?;
    if mtype == "pon" {
        let mut pon_tiles = remaining.clone();
        pon_tiles.push(claimed.clone());
        pons[actor].push(pon_tiles);
    }
    events.push(json!({
        "type": mtype,
        "actor": actor,
        "target": target,
        "pai": claimed,
        "consumed": remaining,
    }));
    *last_discard_actor = None;
    *last_discard_tile = None;
    Ok(())
}

/// Convert a hololive mahjong `.rec` binary directly into a `BkrDocument`.
pub fn holojong_rec_to_bkr(
    data: &[u8],
    rule: Option<GameRule>,
    config: BkrRecorderConfig,
) -> Result<BkrDocument, String> {
    let parsed = holojong_rec_to_mjai(data)?;
    mjai_to_bkr(&parsed.events, rule, config)
}
