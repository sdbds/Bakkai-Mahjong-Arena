use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use std::borrow::Cow;
use std::fmt;

/// Maximum container nesting depth accepted by [`parse`], aligned with `serde_json`'s
/// built-in recursion guard so callers cannot request an unenforced depth budget.
pub const MAX_PARSE_DEPTH: usize = 127;

/// Reject bare JSON integer tokens (no decimal point or exponent) outside `[i64::MIN, u64::MAX]`
/// before `serde_json` silently widens them to lossy `f64` values and causes digest collisions,
/// and normalize bare integer `-0` tokens to integer `0` so `-0` parses identically to `0`
/// (while leaving `-0.0` / `-0e0` as floats normalized to `0.0`).
fn validate_and_normalize_integer_tokens(bytes: &[u8]) -> Result<Cow<'_, [u8]>, &'static str> {
    let mut normalized: Option<Vec<u8>> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            i += 1;
            while i < bytes.len() {
                match bytes[i] {
                    b'\\' => {
                        i = i.saturating_add(2);
                        if i > bytes.len() {
                            return Err("invalid JSON");
                        }
                    }
                    b'"' => {
                        i += 1;
                        break;
                    }
                    _ => i += 1,
                }
            }
            continue;
        }
        if b == b'-' || b.is_ascii_digit() {
            let start = i;
            let neg = b == b'-';
            if neg {
                i += 1;
            }
            let digits_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let digits_end = i;
            if i < bytes.len() && matches!(bytes[i], b'.' | b'e' | b'E') {
                // Floating-point / scientific-notation token; consume the entire token so
                // fractional or exponent digits are not re-scanned as standalone integers.
                while i < bytes.len()
                    && matches!(bytes[i], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
                {
                    i += 1;
                }
            } else if digits_start < digits_end {
                let token =
                    std::str::from_utf8(&bytes[start..digits_end]).map_err(|_| "invalid JSON")?;
                if neg {
                    token
                        .parse::<i64>()
                        .map_err(|_| "JSON integer out of range")?;
                    if &bytes[digits_start..digits_end] == b"0"
                        && (start == 0
                            || matches!(
                                bytes[start - 1],
                                b' ' | b'\t' | b'\r' | b'\n' | b'[' | b',' | b':'
                            ))
                    {
                        // Replace leading '-' with ASCII whitespace so `serde_json` parses bare
                        // `-0` as integer `0` without changing byte offsets or allowing invalid
                        // adjacent tokens (e.g., `1-0` stays untouched and fails parsing).
                        let buf = normalized.get_or_insert_with(|| bytes.to_vec());
                        buf[start] = b' ';
                    }
                } else {
                    token
                        .parse::<u64>()
                        .map_err(|_| "JSON integer out of range")?;
                }
            }
            continue;
        }
        i += 1;
    }
    Ok(match normalized {
        Some(buf) => Cow::Owned(buf),
        None => Cow::Borrowed(bytes),
    })
}

pub fn parse(bytes: &[u8], max_bytes: usize, max_depth: usize) -> Result<Value, &'static str> {
    if bytes.len() > max_bytes {
        return Err("JSON exceeds capacity");
    }
    if max_depth > MAX_PARSE_DEPTH {
        return Err("JSON max_depth exceeds limit");
    }
    let normalized = validate_and_normalize_integer_tokens(bytes)?;
    let mut parser = serde_json::Deserializer::from_slice(&normalized);
    let value = StrictValue {
        depth: 0,
        max_depth,
    }
    .deserialize(&mut parser)
    .map_err(|_| "invalid JSON")?;
    parser.end().map_err(|_| "trailing JSON")?;
    Ok(value)
}

struct StrictValue {
    depth: usize,
    max_depth: usize,
}
impl StrictValue {
    fn child(&self) -> Self {
        Self {
            depth: self.depth + 1,
            max_depth: self.max_depth,
        }
    }
}
impl<'de> DeserializeSeed<'de> for StrictValue {
    type Value = Value;
    fn deserialize<D: de::Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
        if self.depth > self.max_depth {
            return Err(de::Error::custom("JSON too deep"));
        }
        d.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for StrictValue {
    type Value = Value;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a bounded JSON value")
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
        let v = if v == 0.0 { 0.0 } else { v };
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("invalid number"))
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Value, E> {
        Ok(Value::String(v.to_owned()))
    }
    fn visit_string<E: de::Error>(self, v: String) -> Result<Value, E> {
        Ok(Value::String(v))
    }
    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_none<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Value, A::Error> {
        if self.depth >= self.max_depth {
            return Err(de::Error::custom("JSON too deep"));
        }
        let mut out = Vec::new();
        while let Some(v) = a.next_element_seed(self.child())? {
            out.push(v);
        }
        Ok(Value::Array(out))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Value, A::Error> {
        if self.depth >= self.max_depth {
            return Err(de::Error::custom("JSON too deep"));
        }
        let mut out = serde_json::Map::new();
        while let Some(k) = a.next_key::<String>()? {
            if out.contains_key(&k) {
                return Err(de::Error::custom("duplicate JSON field"));
            }
            out.insert(k, a.next_value_seed(self.child())?);
        }
        Ok(Value::Object(out))
    }
}
