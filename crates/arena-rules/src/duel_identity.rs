//! Rule identity hashing for two-player duel presets & configurations.
//!
//! Reads rule/format fields exported by `arena-engine::duel` and computes canonical SHA-256 digests
//! using `arena-json`, without introducing any reverse dependency from `arena-engine` to `arena-rules`.

use arena_engine::duel::{DuelPreset, DuelRuleset};
use serde_json::{Value, json};

pub const DUEL_IDENTITY_VERSION: &str = "bakkai.rust.duel-rule-identity.1";

pub fn duel_rule_material(ruleset: &DuelRuleset) -> Result<Value, String> {
    let rules_val = serde_json::to_value(ruleset).map_err(|e| e.to_string())?;
    Ok(json!({
        "identityVersion": DUEL_IDENTITY_VERSION,
        "presetId": ruleset.preset_id(),
        "rules": rules_val,
    }))
}

pub fn duel_rule_hash(ruleset: &DuelRuleset) -> Result<String, String> {
    arena_json::digest(&duel_rule_material(ruleset)?).map_err(|e| e.to_string())
}

pub fn preset_rule_hash(preset: DuelPreset) -> Result<String, String> {
    duel_rule_hash(&preset.default_ruleset())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity;
    use arena_engine::duel::{RiichiDuelFormat, RiichiDuelRules};

    // Baseline hashes captured on commit d44fa8e prior to any two-player duel additions.
    const BASELINE_YONMA_RULE_HASH: &str =
        "f108de202bf4835e6435b9011bccea8deea69654431d4caf357fb3f36e3fba07";
    const BASELINE_SANMA_RULE_HASH: &str =
        "cc754997ac388542a3e23e45c5dfa3d42c146167f6df0bde6e0e99ee63aa4002";

    #[test]
    fn legacy_yonma_and_sanma_rule_hashes_are_unchanged() {
        let yonma = identity::rule_hash("yonma").expect("yonma hash");
        let sanma = identity::rule_hash("sanma").expect("sanma hash");
        assert_eq!(yonma, BASELINE_YONMA_RULE_HASH);
        assert_eq!(sanma, BASELINE_SANMA_RULE_HASH);
        assert_ne!(yonma, sanma);
    }

    #[test]
    fn duel_identities_distinguish_modes_and_formats_but_not_walls() {
        let h_r_east = duel_rule_hash(&DuelRuleset::Riichi(RiichiDuelRules::r1_with_format(
            RiichiDuelFormat::EastOnly,
        )))
        .expect("R east hash");
        let h_r_east_repeat = duel_rule_hash(&DuelRuleset::Riichi(
            RiichiDuelRules::r1_with_format(RiichiDuelFormat::EastOnly),
        ))
        .expect("R east repeat hash");
        let h_r_hanchan = duel_rule_hash(&DuelRuleset::Riichi(RiichiDuelRules::r1_with_format(
            RiichiDuelFormat::Hanchan,
        )))
        .expect("R hanchan hash");
        let h_r_endless = duel_rule_hash(&DuelRuleset::Riichi(RiichiDuelRules::r1_with_format(
            RiichiDuelFormat::EndlessEast,
        )))
        .expect("R endless east hash");
        let h_m = preset_rule_hash(DuelPreset::BakkaiMinefieldCasualDuoV1).expect("M hash");
        let h_t = preset_rule_hash(DuelPreset::BakkaiTenEastWest202503V1).expect("T hash");

        assert_eq!(h_r_east.len(), 64);
        assert_eq!(h_r_endless.len(), 64);
        assert_eq!(
            h_r_east, h_r_east_repeat,
            "same ruleset must hash identically"
        );
        assert_ne!(
            h_r_east, h_r_hanchan,
            "changing R match format must change rule hash"
        );
        assert_ne!(
            h_r_east, h_r_endless,
            "endless east must have distinct rule hash"
        );
        assert_ne!(
            h_r_hanchan, h_r_endless,
            "endless east must differ from hanchan hash"
        );
        assert_ne!(h_r_endless, h_m);
        assert_ne!(h_r_endless, h_t);
        assert_ne!(h_r_endless, BASELINE_YONMA_RULE_HASH);
        assert_ne!(h_r_endless, BASELINE_SANMA_RULE_HASH);
        assert_ne!(h_r_east, h_m);
        assert_ne!(h_r_east, h_t);
        assert_ne!(h_m, h_t);
        assert_ne!(h_r_east, BASELINE_YONMA_RULE_HASH);
        assert_ne!(h_r_east, BASELINE_SANMA_RULE_HASH);
    }
}
