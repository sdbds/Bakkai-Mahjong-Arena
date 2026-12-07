use arena_engine::variant::GameStateVariant;
use arena_lut::rule::GameRule;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const UPSTREAM_REV: &str = "479c1faeb33d082965eef8198f63261a79c0fce3";
pub const RULES_VERSION: &str = "bakkai.rust.rules.1";
pub const ADAPTER_VERSION: &str = "bakkai.rust.rules-adapter.1";

pub fn default_rule(mode: &str) -> Result<GameRule, String> {
    match mode {
        "yonma" => Ok(GameRule::default_tenhou()),
        "sanma" => Ok(GameRule::default_sanma_tenhou()),
        _ => Err("unsupported rule mode".into()),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum MatchLength {
    Single,
    East,
    #[default]
    Half,
}

impl MatchLength {
    pub fn round_mode(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::East => "east",
            Self::Half => "south",
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MatchRuleConfig {
    #[serde(default)]
    pub match_length: MatchLength,
    #[serde(default)]
    pub allows_ron_on_ankan_for_kokushi_musou: bool,
    #[serde(default)]
    pub is_kokushi_musou_13machi_double: bool,
    #[serde(default)]
    pub is_suuankou_tanki_double: bool,
    #[serde(default)]
    pub is_junsei_chuurenpoutou_double: bool,
    #[serde(default)]
    pub is_daisuushii_double: bool,
    #[serde(default)]
    pub yakuman_pao_is_liability_only: bool,
    #[serde(default = "default_true")]
    pub sanchaho_is_draw: bool,
    #[serde(default = "default_true")]
    pub kuikae_forbidden: bool,
    #[serde(default)]
    pub dealer_first_discard_is_tedashi: bool,
}

impl Default for MatchRuleConfig {
    fn default() -> Self {
        Self::from_game_rule(MatchLength::Half, GameRule::default_tenhou())
    }
}

impl MatchRuleConfig {
    pub fn from_game_rule(match_length: MatchLength, rule: GameRule) -> Self {
        Self {
            match_length,
            allows_ron_on_ankan_for_kokushi_musou: rule.allows_ron_on_ankan_for_kokushi_musou,
            is_kokushi_musou_13machi_double: rule.is_kokushi_musou_13machi_double,
            is_suuankou_tanki_double: rule.is_suuankou_tanki_double,
            is_junsei_chuurenpoutou_double: rule.is_junsei_chuurenpoutou_double,
            is_daisuushii_double: rule.is_daisuushii_double,
            yakuman_pao_is_liability_only: rule.yakuman_pao_is_liability_only,
            sanchaho_is_draw: rule.sanchaho_is_draw,
            kuikae_forbidden: rule.kuikae_forbidden,
            dealer_first_discard_is_tedashi: rule.dealer_first_discard_is_tedashi,
        }
    }

    pub fn from_state(state: &GameStateVariant) -> Self {
        match state {
            GameStateVariant::FourPlayer(s) => {
                let length = match s.game_mode {
                    0 => MatchLength::Single,
                    1 => MatchLength::East,
                    _ => MatchLength::Half,
                };
                Self::from_game_rule(length, s.rule)
            }
            GameStateVariant::ThreePlayer(s) => {
                let length = match s.game_mode {
                    3 => MatchLength::Single,
                    4 => MatchLength::East,
                    _ => MatchLength::Half,
                };
                Self::from_game_rule(length, s.rule)
            }
        }
    }

    pub fn to_game_rule(self) -> GameRule {
        GameRule {
            allows_ron_on_ankan_for_kokushi_musou: self.allows_ron_on_ankan_for_kokushi_musou,
            is_kokushi_musou_13machi_double: self.is_kokushi_musou_13machi_double,
            is_suuankou_tanki_double: self.is_suuankou_tanki_double,
            is_junsei_chuurenpoutou_double: self.is_junsei_chuurenpoutou_double,
            is_daisuushii_double: self.is_daisuushii_double,
            yakuman_pao_is_liability_only: self.yakuman_pao_is_liability_only,
            sanchaho_is_draw: self.sanchaho_is_draw,
            kuikae_forbidden: self.kuikae_forbidden,
            dealer_first_discard_is_tedashi: self.dealer_first_discard_is_tedashi,
            ..GameRule::default()
        }
    }

    pub fn to_game_rule_for(self, mode: &str) -> Result<GameRule, String> {
        let base = default_rule(mode)?;
        Ok(GameRule {
            allows_ron_on_ankan_for_kokushi_musou: self.allows_ron_on_ankan_for_kokushi_musou,
            is_kokushi_musou_13machi_double: self.is_kokushi_musou_13machi_double,
            is_suuankou_tanki_double: self.is_suuankou_tanki_double,
            is_junsei_chuurenpoutou_double: self.is_junsei_chuurenpoutou_double,
            is_daisuushii_double: self.is_daisuushii_double,
            yakuman_pao_is_liability_only: self.yakuman_pao_is_liability_only,
            sanchaho_is_draw: self.sanchaho_is_draw,
            kuikae_forbidden: self.kuikae_forbidden,
            dealer_first_discard_is_tedashi: self.dealer_first_discard_is_tedashi,
            ..base
        })
    }

    pub fn game_mode(self, mode: &str) -> Result<u8, &'static str> {
        let base = match mode {
            "yonma" => 0u8,
            "sanma" => 3u8,
            _ => return Err("unsupported rule mode"),
        };
        let offset = match self.match_length {
            MatchLength::Single => 0u8,
            MatchLength::East => 1u8,
            MatchLength::Half => 2u8,
        };
        Ok(base + offset)
    }

    pub fn is_default(self) -> bool {
        self == Self::default()
    }
}

/// Validates that `hash` is a canonical lowercase 64-hex SHA-256 digest for a supported mode.
pub fn is_valid_rule_hash(mode: &str, hash: &str) -> bool {
    matches!(mode, "yonma" | "sanma")
        && hash.len() == 64
        && hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub fn rule_material(mode: &str) -> Result<Value, String> {
    let game_mode = match mode {
        "yonma" => 2,
        "sanma" => 5,
        _ => return Err("unsupported rule mode".into()),
    };
    Ok(json!({
        "identityVersion": "bakkai.rust.rule-identity.1",
        "upstream": {"name": "RiichiEnv", "rev": UPSTREAM_REV},
        "implementation": {
            "rules": RULES_VERSION,
            "adapter": ADAPTER_VERSION,
            "protocol": "bakkai.session.6",
            "viewContract": "bakkai.rules-view.1",
            "contentVersions": [7, 9],
        },
        "rules": {
            "mode": mode,
            "profileId": format!("bakkai.riichienv.{mode}.1"),
            "gameMode": game_mode,
            "preset": "tenhou",
            "options": GameRule::default_tenhou(),
        },
    }))
}

pub fn rule_hash(mode: &str) -> Result<String, String> {
    arena_json::digest(&rule_material(mode)?).map_err(|error| error.to_string())
}
