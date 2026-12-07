use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;

pub const FEATURE_SCHEMA: &str = "defense-flat-v1";
pub const FEATURE_SCHEMA_V6: &str = "defense-v6";
pub const LABEL_SCHEMA: &str = "defense-label-v1";
pub const LABEL_SCHEMA_V3: &str = "defense-reader-label-v3";
pub const EVENT_SCHEMA: &str = "defense-public-event-v1";
pub const EVENT_SCHEMA_V2: &str = "defense-public-events-v2";
pub const FLAT_DIM: usize = 1448;
pub const PREFIX_DIM: usize = 519;
pub const EVENT_DIM: usize = 99;
pub const EVENT_V6_DIM: usize = 104;
pub const DEFAULT_WINDOW: usize = 256;
pub const TILE_FEATURE_DIM: usize = 75;
pub const TILE_V6_DIM: usize = 92;
pub const GLOBAL_CTX_V6_DIM: usize = 36;
pub const OPP_CTX_V6_DIM: usize = 36;
pub const PAYMENT_SEMANTICS: &str = "ordinary-full-discarder-payment";
pub const ACCEPTANCE_SEMANTICS: &str = "all-eligible-accept-v1";
pub const RISK_CONTRACT: &str = "riichienv-default-standard-double-ron-triple-draw.1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheError(pub String);

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}
impl std::error::Error for CacheError {}
pub type Result<T> = std::result::Result<T, CacheError>;

pub(crate) fn require(ok: bool, message: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(CacheError(message.into()))
    }
}

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn digest<T: Serialize>(value: &T) -> Result<String> {
    struct HashWriter(Sha256);
    impl std::io::Write for HashWriter {
        #[inline]
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.update(buf);
            Ok(buf.len())
        }
        #[inline]
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut writer = HashWriter(Sha256::new());
    serde_json::to_writer(&mut writer, value)
        .map(|()| format!("{:x}", writer.0.finalize()))
        .map_err(|e| CacheError(e.to_string()))
}

macro_rules! bounded {
    ($name:ident, $bound:expr) => {
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        #[serde(try_from = "u8", into = "u8")]
        pub struct $name(u8);
        impl $name {
            pub fn new(value: u8) -> Result<Self> {
                require(
                    value < $bound,
                    concat!(stringify!($name), " outside domain"),
                )?;
                Ok(Self(value))
            }
            pub fn index(self) -> usize {
                self.0 as usize
            }
        }
        impl TryFrom<u8> for $name {
            type Error = CacheError;
            fn try_from(v: u8) -> Result<Self> {
                Self::new(v)
            }
        }
        impl From<$name> for u8 {
            fn from(v: $name) -> Self {
                v.0
            }
        }
    };
}
bounded!(TileType, 34);
bounded!(TileFace, 37);
bounded!(RelativeSeat, 4);

impl TileFace {
    /// 0..34 ordinary faces; 34,35,36 are red man/pin/sou fives.
    pub fn tile_type(self) -> TileType {
        TileType(if self.0 < 34 {
            self.0
        } else {
            [4, 13, 22][self.index() - 34]
        })
    }
    pub fn red_suit(self) -> Option<usize> {
        (self.0 >= 34).then(|| self.index() - 34)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateKey {
    pub face: TileFace,
    pub declares_riichi: bool,
}

impl CandidateKey {
    /// 34 type one-hot + red flag + riichi declaration. No candidate ID.
    pub fn features(self) -> [f32; 36] {
        let mut x = [0.; 36];
        x[self.face.tile_type().index()] = 1.;
        x[34] = if self.face.red_suit().is_some() {
            1.
        } else {
            0.
        };
        x[35] = if self.declares_riichi { 1. } else { 0. };
        x
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SourceAssurance {
    NativeVerified,
    RegisteredModelAssumption,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuleBinding {
    pub mode: String,
    pub profile_id: String,
    pub payment_semantics_id: String,
    pub acceptance_semantics_id: String,
    pub risk_contract_id: String,
    pub native_rule_hash: String,
    pub upstream_revision: String,
    pub deployment_domain: String,
    pub assurance: SourceAssurance,
}

impl RuleBinding {
    pub fn native(
        risk_contract_id: impl Into<String>,
        deployment_domain: impl Into<String>,
    ) -> Result<Self> {
        let value = Self {
            mode: "yonma".into(),
            profile_id: arena_rules::profiles::Mode::Yonma.profile_id().into(),
            payment_semantics_id: PAYMENT_SEMANTICS.into(),
            acceptance_semantics_id: ACCEPTANCE_SEMANTICS.into(),
            risk_contract_id: risk_contract_id.into(),
            native_rule_hash: arena_rules::identity::rule_hash("yonma").map_err(CacheError)?,
            upstream_revision: arena_rules::identity::UPSTREAM_REV.into(),
            deployment_domain: deployment_domain.into(),
            assurance: SourceAssurance::NativeVerified,
        };
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<()> {
        require(
            self.risk_contract_id == RISK_CONTRACT,
            "unsupported risk contract",
        )?;
        require(
            self.mode == "yonma"
                && self.profile_id == arena_rules::profiles::Mode::Yonma.profile_id(),
            "unsupported rule mode/profile",
        )?;
        require(
            self.payment_semantics_id == PAYMENT_SEMANTICS
                && self.acceptance_semantics_id == ACCEPTANCE_SEMANTICS,
            "unsupported acceptance/payment semantics",
        )?;
        require(
            !self.risk_contract_id.is_empty() && !self.deployment_domain.is_empty(),
            "missing rule/deployment identity",
        )?;
        require(
            self.assurance == SourceAssurance::NativeVerified,
            "v1 requires NativeVerified rule binding",
        )?;
        require(
            self.upstream_revision == arena_rules::identity::UPSTREAM_REV,
            "upstream revision mismatch",
        )?;
        require(
            self.native_rule_hash
                == arena_rules::identity::rule_hash("yonma").map_err(CacheError)?,
            "native rule hash mismatch",
        )
    }

    pub fn compatible_with(&self, other: &Self) -> Result<bool> {
        self.validate()?;
        other.validate()?;
        let mut left = self.clone();
        left.deployment_domain = other.deployment_domain.clone();
        Ok(left == *other)
    }
}
