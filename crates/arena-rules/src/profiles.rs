use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Yonma,
    Sanma,
}
impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Yonma => "yonma",
            Self::Sanma => "sanma",
        }
    }
    pub fn seat_count(self) -> usize {
        match self {
            Self::Yonma => 4,
            Self::Sanma => 3,
        }
    }
    pub fn profile_id(self) -> &'static str {
        match self {
            Self::Yonma => "bakkai.riichienv.yonma.1",
            Self::Sanma => "bakkai.riichienv.sanma.1",
        }
    }
    pub fn from_profile_id(value: &str) -> Result<Self, &'static str> {
        match value {
            "bakkai.riichienv.yonma.1" => Ok(Self::Yonma),
            "bakkai.riichienv.sanma.1" => Ok(Self::Sanma),
            _ => Err("unsupported current rule profile"),
        }
    }
    pub fn allows_physical(self, id: u8) -> bool {
        id < 136 && (self == Self::Yonma || !(4..32).contains(&id))
    }
}
