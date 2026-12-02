#![forbid(unsafe_code)]

mod finite;
mod strict;

pub use strict::parse;

use serde::Serialize;
use sha2::{Digest, Sha256};

/// Serialize typed schema data directly, before another serializer can turn NaN into null.
/// This is the current Rust format, not an ECMAScript-compatible JSON representation.
pub fn canonical_bytes<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, serde_json::Error> {
    let mut value = value.serialize(finite::Checked(serde_json::value::Serializer))?;
    value.sort_all_objects();
    serde_json::to_vec(&value)
}

pub fn digest<T: Serialize + ?Sized>(value: &T) -> Result<String, serde_json::Error> {
    canonical_bytes(value).map(|bytes| digest_bytes(&bytes))
}

pub fn digest_bytes(value: &[u8]) -> String {
    format!("{:x}", Sha256::digest(value))
}
