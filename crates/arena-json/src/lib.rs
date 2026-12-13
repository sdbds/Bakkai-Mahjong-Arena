#![forbid(unsafe_code)]

mod finite;
mod strict;

pub use strict::{MAX_PARSE_DEPTH, parse};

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_integers_outside_i64_min_to_u64_max() {
        assert!(parse(br#"{"x":18446744073709551615}"#, 256, 8).is_ok());
        assert!(parse(br#"{"x":-9223372036854775808}"#, 256, 8).is_ok());
        assert!(parse(br#"{"x":-0}"#, 256, 8).is_ok());
        assert_eq!(
            parse(br#"{"x":18446744073709551616}"#, 256, 8),
            Err("JSON integer out of range")
        );
        assert_eq!(
            parse(br#"{"x":18446744073709551617}"#, 256, 8),
            Err("JSON integer out of range")
        );
        assert_eq!(
            parse(br#"{"x":-9223372036854775809}"#, 256, 8),
            Err("JSON integer out of range")
        );
        // Large digit sequences inside strings (with escapes) and floats remain accepted.
        assert!(
            parse(
                br#"{"s":"\"18446744073709551616\\","f":1.18446744073709551616,"e":1e20}"#,
                256,
                8
            )
            .is_ok()
        );
    }

    #[test]
    fn enforces_empty_container_depth_and_max_parse_depth() {
        assert!(parse(b"42", 64, 0).is_ok());
        assert!(parse(b"[]", 64, 0).is_err());
        assert!(parse(b"{}", 64, 0).is_err());
        assert!(parse(b"[]", 64, 1).is_ok());
        assert!(parse(b"{}", 64, 1).is_ok());
        assert!(parse(b"[1]", 64, 1).is_ok());
        assert!(parse(b"[[]]", 64, 1).is_err());
        assert!(parse(b"{\"a\":{}}", 64, 1).is_err());
        assert!(parse(b"[[]]", 64, 2).is_ok());
        assert_eq!(
            parse(b"[]", 64, MAX_PARSE_DEPTH + 1),
            Err("JSON max_depth exceeds limit")
        );
    }

    #[test]
    fn normalizes_negative_zero_in_canonical_bytes_and_digest() {
        assert_eq!(
            canonical_bytes(&-0.0_f64).unwrap(),
            canonical_bytes(&0.0_f64).unwrap()
        );
        assert_eq!(
            canonical_bytes(&-0.0_f32).unwrap(),
            canonical_bytes(&0.0_f32).unwrap()
        );
        assert_eq!(digest(&-0.0_f64).unwrap(), digest(&0.0_f64).unwrap());
        assert_eq!(parse(b"-0.0", 64, 8), parse(b"0.0", 64, 8));
        assert_eq!(
            serde_json::to_string(&parse(b"-0.0", 64, 8).unwrap()).unwrap(),
            "0.0"
        );

        let neg_zero = parse(b"-0", 64, 8).unwrap();
        let pos_zero = parse(b"0", 64, 8).unwrap();
        assert_eq!(neg_zero, pos_zero);
        assert_eq!(serde_json::to_string(&neg_zero).unwrap(), "0");
        assert_eq!(digest(&neg_zero).unwrap(), digest(&pos_zero).unwrap());
        assert_eq!(serde_json::from_value::<i64>(neg_zero).unwrap(), 0);

        let obj_neg = parse(br#"{"-0":-0,"a":[-0,-0.0,0]}"#, 64, 8).unwrap();
        let obj_pos = parse(br#"{"-0":0,"a":[0,0.0,0]}"#, 64, 8).unwrap();
        assert_eq!(obj_neg, obj_pos);
        assert_eq!(digest(&obj_neg).unwrap(), digest(&obj_pos).unwrap());

        // Malformed negative-zero variants remain strictly rejected.
        assert!(parse(b"-00", 64, 8).is_err());
        assert!(parse(b"-01", 64, 8).is_err());
        assert!(parse(b"1-0", 64, 8).is_err());
    }
}
