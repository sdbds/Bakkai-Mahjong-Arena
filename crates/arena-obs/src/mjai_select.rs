//! Pure-Rust MJAI message -> legal `Action` selector shared by 4P and 3P observations.

use arena_lut::action::{Action, ActionType};
use arena_lut::parser::{tid_to_mjai_non_aka, tid_to_mjai_with_rule};
use arena_lut::rule::GameRule;

#[derive(Debug, Clone)]
pub struct ParsedMjai {
    pub type_str: String,
    pub tile_str: String,
    pub tsumogiri: Option<bool>,
    pub consumed: Option<Vec<String>>,
}

impl ParsedMjai {
    /// Parse an MJAI JSON string into `ParsedMjai`.
    pub fn from_json_str(s: &str) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_str(s).ok()?;
        let type_str = v["type"].as_str()?.to_string();
        let tile_str = v["pai"].as_str().unwrap_or("").to_string();
        let tsumogiri = v.get("tsumogiri").and_then(|x| x.as_bool());
        let consumed = v.get("consumed").and_then(|x| x.as_array()).map(|arr| {
            arr.iter()
                .filter_map(|e| e.as_str().map(|s| s.to_string()))
                .collect::<Vec<_>>()
        });
        Some(Self {
            type_str,
            tile_str,
            tsumogiri,
            consumed,
        })
    }
}

fn consumed_matches(action_consume: &[u8], expected: &[String], rule: &GameRule) -> bool {
    if action_consume.len() != expected.len() {
        return false;
    }
    let mut a: Vec<String> = action_consume
        .iter()
        .map(|&t| tid_to_mjai_with_rule(t, rule))
        .collect();
    let mut b: Vec<String> = expected.to_vec();
    a.sort();
    b.sort();
    if a == b {
        return true;
    }
    if expected.iter().all(|s| !s.ends_with('r')) {
        let mut a_plain: Vec<String> = action_consume
            .iter()
            .map(|&t| tid_to_mjai_non_aka(t))
            .collect();
        a_plain.sort();
        return a_plain == b;
    }
    false
}

fn tile_matches_mjai(tile: u8, expected: &str, rule: &GameRule) -> bool {
    tid_to_mjai_with_rule(tile, rule) == expected
        || (!expected.ends_with('r') && tid_to_mjai_non_aka(tile) == expected)
}

/// Select a matching `Action` from `legal_actions` for a parsed MJAI message.
pub fn select_action<'a>(
    legal_actions: &'a [Action],
    parsed: &ParsedMjai,
    drawn_tile: Option<u8>,
    three_player: bool,
    rule: &GameRule,
) -> Option<&'a Action> {
    let atype = parsed.type_str.as_str();

    if atype == "hora" {
        return legal_actions
            .iter()
            .find(|a| matches!(a.action_type, ActionType::Tsumo | ActionType::Ron));
    }
    if atype == "none" {
        return legal_actions
            .iter()
            .find(|a| a.action_type == ActionType::Pass);
    }

    let target_type = match atype {
        "dahai" => Some(ActionType::Discard),
        "chi" if !three_player => Some(ActionType::Chi),
        "pon" => Some(ActionType::Pon),
        "kakan" => Some(ActionType::Kakan),
        "daiminkan" => Some(ActionType::Daiminkan),
        "ankan" => Some(ActionType::Ankan),
        "kita" if three_player => Some(ActionType::Kita),
        "reach" => Some(ActionType::Riichi),
        "ryukyoku" => Some(ActionType::KyushuKyuhai),
        _ => None,
    };

    let tt = target_type?;

    if tt == ActionType::Discard {
        if parsed.tile_str.is_empty() {
            return None;
        }
        let mut candidates: Vec<&Action> = legal_actions
            .iter()
            .filter(|a| {
                a.action_type == ActionType::Discard
                    && a.tile
                        .is_some_and(|t| tid_to_mjai_with_rule(t, rule) == parsed.tile_str)
            })
            .collect();

        if candidates.is_empty() && !parsed.tile_str.is_empty() && !parsed.tile_str.ends_with('r') {
            candidates = legal_actions
                .iter()
                .filter(|a| {
                    a.action_type == ActionType::Discard
                        && a.tile
                            .is_some_and(|t| tid_to_mjai_non_aka(t) == parsed.tile_str)
                })
                .collect();
        }

        if candidates.is_empty() {
            return None;
        }

        if let (Some(tsumogiri), Some(drawn)) = (parsed.tsumogiri, drawn_tile)
            && let Some(a) = candidates.iter().find(|a| {
                let is_drawn = a.tile == Some(drawn);
                if tsumogiri { is_drawn } else { !is_drawn }
            })
        {
            return Some(*a);
        }

        return Some(candidates[0]);
    }

    legal_actions.iter().find(|a| {
        if a.action_type != tt {
            return false;
        }

        if let Some(consumed) = parsed.consumed.as_ref() {
            if !consumed_matches(&a.consume_tiles, consumed, rule) {
                return false;
            }
            if !parsed.tile_str.is_empty()
                && matches!(
                    tt,
                    ActionType::Chi | ActionType::Pon | ActionType::Daiminkan | ActionType::Kakan
                )
            {
                if let Some(t) = a.tile {
                    if !tile_matches_mjai(t, &parsed.tile_str, rule) {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            return true;
        }

        if !parsed.tile_str.is_empty() {
            if let Some(t) = a.tile {
                return tile_matches_mjai(t, &parsed.tile_str, rule);
            }
            return false;
        }
        !matches!(
            tt,
            ActionType::Chi
                | ActionType::Pon
                | ActionType::Daiminkan
                | ActionType::Kakan
                | ActionType::Ankan
        )
    })
}
