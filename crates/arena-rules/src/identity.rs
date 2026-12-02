use arena_lut::rule::GameRule;
use serde_json::{Value, json};

pub const UPSTREAM_REV: &str = "479c1faeb33d082965eef8198f63261a79c0fce3";
pub const RULES_VERSION: &str = "bakkai.rust.rules.1";
pub const ADAPTER_VERSION: &str = "bakkai.rust.rules-adapter.1";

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
