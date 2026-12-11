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
    /// Starting score per player (`0` = mode default: `25_000` for 4P, `35_000` for 3P).
    #[serde(default)]
    pub starting_score: i32,
    /// Return/target score required to finish at All-Last (`0` = mode default: `30_000` 4P, `40_000` 3P).
    #[serde(default)]
    pub min_win_score: i32,
    /// Placement bonus (`uma`) in points excluding `oka` (`None` = mode default Tenhou uma).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uma: Option<[i32; 4]>,
    /// Number of red 5m tiles (`None` = mode default: `1` for 4P, `0` for 3P).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aka_man: Option<u8>,
    /// Number of red 5p tiles (`None` = mode default: `1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aka_pin: Option<u8>,
    /// Number of red 5s tiles (`None` = mode default: `1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aka_sou: Option<u8>,
    /// Whether open tanyao (kuitan) is allowed.
    #[serde(default = "default_true")]
    pub kuitan_allowed: bool,
    /// Round `4 han 30 fu` and `3 han 60 fu` up to Mangan (`2_000` base points).
    #[serde(default)]
    pub kiriage_mangan: bool,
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
        Self::from_game_rule_for("yonma", match_length, rule)
    }

    pub fn from_game_rule_for(mode: &str, match_length: MatchLength, rule: GameRule) -> Self {
        let base = default_rule(mode).unwrap_or_else(|_| GameRule::default_tenhou());
        let aka_man = if mode == "sanma" { 0 } else { rule.aka_man };
        Self {
            match_length,
            starting_score: if rule.starting_score == 0
                || rule.starting_score == base.starting_score
            {
                0
            } else {
                rule.starting_score
            },
            min_win_score: if rule.min_win_score == 0 || rule.min_win_score == base.min_win_score {
                0
            } else {
                rule.min_win_score
            },
            uma: if rule.uma == base.uma {
                None
            } else {
                Some(rule.uma)
            },
            aka_man: if aka_man == base.aka_man {
                None
            } else {
                Some(aka_man)
            },
            aka_pin: if rule.aka_pin == base.aka_pin {
                None
            } else {
                Some(rule.aka_pin)
            },
            aka_sou: if rule.aka_sou == base.aka_sou {
                None
            } else {
                Some(rule.aka_sou)
            },
            kuitan_allowed: rule.kuitan_allowed,
            kiriage_mangan: rule.kiriage_mangan,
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
                Self::from_game_rule_for("yonma", length, s.rule)
            }
            GameStateVariant::ThreePlayer(s) => {
                let length = match s.game_mode {
                    3 => MatchLength::Single,
                    4 => MatchLength::East,
                    _ => MatchLength::Half,
                };
                Self::from_game_rule_for("sanma", length, s.rule)
            }
        }
    }

    pub fn to_game_rule(self) -> GameRule {
        let base = GameRule::default();
        GameRule {
            starting_score: if self.starting_score > 0 {
                self.starting_score
            } else {
                base.starting_score
            },
            min_win_score: if self.min_win_score > 0 {
                self.min_win_score
            } else {
                base.min_win_score
            },
            uma: self.uma.unwrap_or(base.uma),
            aka_man: self.aka_man.unwrap_or(base.aka_man).min(4),
            aka_pin: self.aka_pin.unwrap_or(base.aka_pin).min(4),
            aka_sou: self.aka_sou.unwrap_or(base.aka_sou).min(4),
            kuitan_allowed: self.kuitan_allowed,
            kiriage_mangan: self.kiriage_mangan,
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
        }
    }

    pub fn to_game_rule_for(self, mode: &str) -> Result<GameRule, String> {
        let base = default_rule(mode)?;
        if self.starting_score != 0
            && (!(1_000..=200_000).contains(&self.starting_score) || self.starting_score % 100 != 0)
        {
            return Err("startingScore must be 0 or 1000..=200000 in steps of 100".into());
        }
        if self.min_win_score != 0
            && (!(1_000..=200_000).contains(&self.min_win_score) || self.min_win_score % 100 != 0)
        {
            return Err("minWinScore must be 0 or 1000..=200000 in steps of 100".into());
        }
        let starting_score = if self.starting_score == 0 {
            base.starting_score
        } else {
            self.starting_score
        };
        let min_win_score = if self.min_win_score == 0 {
            base.min_win_score
        } else {
            self.min_win_score
        };
        if min_win_score < starting_score {
            return Err("minWinScore must be >= startingScore".into());
        }
        for (label, value) in [
            ("akaMan", self.aka_man),
            ("akaPin", self.aka_pin),
            ("akaSou", self.aka_sou),
        ] {
            if let Some(count) = value
                && count > 4
            {
                return Err(format!("{label} must be 0..=4"));
            }
        }
        let aka_man = if mode == "sanma" {
            0
        } else {
            self.aka_man.unwrap_or(base.aka_man)
        };
        let aka_pin = self.aka_pin.unwrap_or(base.aka_pin);
        let aka_sou = self.aka_sou.unwrap_or(base.aka_sou);
        let uma = if let Some(u) = self.uma {
            for entry in u {
                if !(-100_000..=100_000).contains(&entry) || entry % 100 != 0 {
                    return Err("uma entries must be -100000..=100000 in steps of 100".into());
                }
            }
            if mode == "sanma" {
                if u[3] != 0 {
                    return Err("sanma uma[3] must be 0".into());
                }
                if !(u[0] >= u[1] && u[1] >= u[2]) {
                    return Err("sanma uma must be non-increasing".into());
                }
                let sum = i64::from(u[0]) + i64::from(u[1]) + i64::from(u[2]);
                if sum != 0 {
                    return Err("sanma uma must sum to 0".into());
                }
            } else {
                if !(u[0] >= u[1] && u[1] >= u[2] && u[2] >= u[3]) {
                    return Err("yonma uma must be non-increasing".into());
                }
                let sum = i64::from(u[0]) + i64::from(u[1]) + i64::from(u[2]) + i64::from(u[3]);
                if sum != 0 {
                    return Err("yonma uma must sum to 0".into());
                }
            }
            u
        } else {
            base.uma
        };
        Ok(GameRule {
            starting_score,
            min_win_score,
            uma,
            aka_man,
            aka_pin,
            aka_sou,
            kuitan_allowed: self.kuitan_allowed,
            kiriage_mangan: self.kiriage_mangan,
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
            // Intentionally kept as `default_tenhou()` even for "sanma" because
            // `duel_identity::BASELINE_SANMA_RULE_HASH` pins this canonical digest.
            "options": GameRule::default_tenhou(),
        },
    }))
}

pub fn rule_hash(mode: &str) -> Result<String, String> {
    arena_json::digest(&rule_material(mode)?).map_err(|error| error.to_string())
}
