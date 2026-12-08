use arena_lut::evaluator::{HandEvaluator, HandEvaluator3P};
use arena_lut::parser::{mjai_to_tid, tid_to_mjai};
use arena_lut::types::{Conditions, Meld, MeldType, Wind};
#[cfg(test)]
use arena_lut::{score, yaku};

/// Input format for melds passed from JavaScript.
#[derive(serde::Deserialize)]
struct MeldInput {
    meld_type: String,
    tiles: Vec<u8>,
}

impl MeldInput {
    fn to_meld(&self) -> Meld {
        let meld_type = match self.meld_type.as_str() {
            "chi" => MeldType::Chi,
            "pon" => MeldType::Pon,
            "daiminkan" => MeldType::Daiminkan,
            "ankan" => MeldType::Ankan,
            "kakan" => MeldType::Kakan,
            _ => MeldType::Chi,
        };
        Meld::new(
            meld_type,
            self.tiles.clone(),
            meld_type != MeldType::Ankan,
            -1,
            None,
        )
    }
}

/// Input format for scoring conditions passed from JavaScript.
#[derive(Default, serde::Deserialize)]
#[serde(default)]
pub(crate) struct ConditionsInput {
    pub(crate) tsumo: bool,
    pub(crate) riichi: bool,
    pub(crate) double_riichi: bool,
    pub(crate) ippatsu: bool,
    pub(crate) haitei: bool,
    pub(crate) houtei: bool,
    pub(crate) rinshan: bool,
    pub(crate) chankan: bool,
    pub(crate) tsumo_first_turn: bool,
    pub(crate) player_wind: u8,
    pub(crate) round_wind: u8,
    pub(crate) honba: u32,
    pub(crate) kita_count: u8,
    pub(crate) is_sanma: bool,
    pub(crate) is_kokushi_musou_13machi_double: bool,
    pub(crate) is_suuankou_tanki_double: bool,
    pub(crate) is_junsei_chuurenpoutou_double: bool,
    pub(crate) is_daisuushii_double: bool,
}

impl ConditionsInput {
    fn to_conditions(&self) -> Conditions {
        Conditions {
            tsumo: self.tsumo,
            riichi: self.riichi,
            double_riichi: self.double_riichi,
            ippatsu: self.ippatsu,
            haitei: self.haitei,
            houtei: self.houtei,
            rinshan: self.rinshan,
            chankan: self.chankan,
            tsumo_first_turn: self.tsumo_first_turn,
            player_wind: Wind::from(self.player_wind),
            round_wind: Wind::from(self.round_wind),
            riichi_sticks: 0,
            honba: self.honba,
            kita_count: self.kita_count,
            is_sanma: self.is_sanma,
            num_players: if self.is_sanma { 3 } else { 4 },
        }
    }
}

/// Output format for scoring results returned to JavaScript.
#[derive(serde::Serialize)]
pub struct ScoreResult {
    pub is_win: bool,
    pub yakuman: bool,
    pub han: u32,
    pub fu: u32,
    pub ron_agari: u32,
    pub tsumo_agari_oya: u32,
    pub tsumo_agari_ko: u32,
    pub yaku: Vec<u32>,
}

#[cfg(test)]
fn apply_double_yakuman_rules(score: &mut ScoreResult, conditions: &ConditionsInput) {
    if !score.yakuman || score.han <= 13 {
        return;
    }

    let mut cap = 0u32;
    for &y in &score.yaku {
        match y {
            yaku::ID_JUNSEI_CHUUREN if !conditions.is_junsei_chuurenpoutou_double => cap += 13,
            yaku::ID_SUANKO_TANKI if !conditions.is_suuankou_tanki_double => cap += 13,
            yaku::ID_KOKUSHI_13 if !conditions.is_kokushi_musou_13machi_double => cap += 13,
            yaku::ID_DAISUUSHI if !conditions.is_daisuushii_double => cap += 13,
            _ => {}
        }
    }

    if cap == 0 {
        return;
    }

    score.han = score.han.saturating_sub(cap).max(13);
    let score_res = score::calculate_score(
        score.han as u8,
        0,
        conditions.player_wind % 4 == Wind::East as u8,
        conditions.tsumo,
        conditions.honba,
        if conditions.is_sanma { 3 } else { 4 },
    );
    score.ron_agari = score_res.pay_ron;
    score.tsumo_agari_oya = score_res.pay_tsumo_oya;
    score.tsumo_agari_ko = score_res.pay_tsumo_ko;
}

fn validate_hand_inputs(tiles: &[u8], melds: &[Meld]) -> Result<(), String> {
    if melds.len() > 4 {
        return Err(format!("too many melds: {} (max 4)", melds.len()));
    }
    let mut counts = [0u8; 34];
    for &t in tiles {
        if t >= 136 {
            return Err(format!("tile id out of range: {t}"));
        }
        let k = (t / 4) as usize;
        counts[k] = counts[k].saturating_add(1);
        if counts[k] > 4 {
            return Err(format!("tile kind {k} count exceeds 4"));
        }
    }
    for m in melds {
        if m.tiles.len() > 4 {
            return Err(format!("meld has too many tiles: {}", m.tiles.len()));
        }
        for &t in &m.tiles {
            if t >= 136 {
                return Err(format!("meld tile id out of range: {t}"));
            }
        }
    }
    Ok(())
}

/// Calculate wait tiles (machi) for a given hand.
///
/// Input: JSON array of tile IDs (136-encoding) for hand tiles.
/// Melds: JSON array of meld objects (optional).
/// Returns: JSON array of wait tile types (34-encoding).
pub fn calc_waits(tiles_json: &str, melds_json: &str) -> Result<Vec<u8>, String> {
    calc_waits_with_mode(tiles_json, melds_json, false)
}

/// Calculate wait tiles (machi) for 4P (`is_sanma = false`) or 3P Sanma (`is_sanma = true`).
pub fn calc_waits_with_mode(
    tiles_json: &str,
    melds_json: &str,
    is_sanma: bool,
) -> Result<Vec<u8>, String> {
    let tiles: Vec<u8> =
        serde_json::from_str(tiles_json).map_err(|e| format!("Failed to parse tiles: {}", e))?;

    let meld_inputs: Vec<MeldInput> =
        serde_json::from_str(melds_json).map_err(|e| format!("Failed to parse melds: {}", e))?;

    let melds: Vec<Meld> = meld_inputs.iter().map(|m| m.to_meld()).collect();
    validate_hand_inputs(&tiles, &melds)?;
    if is_sanma {
        if tiles.iter().any(|&t| (4..32).contains(&t))
            || melds
                .iter()
                .any(|m| m.tiles.iter().any(|&t| (4..32).contains(&t)))
        {
            return Err("Sanma hand contains excluded 2m..8m tiles".into());
        }
        let evaluator = HandEvaluator3P::new(tiles, melds);
        return Ok(evaluator.get_waits_u8());
    }

    let evaluator = HandEvaluator::new(tiles, melds);
    let waits = evaluator.get_waits_u8();

    Ok(waits)
}

/// Calculate score for a winning hand.
///
/// Input: hand tiles (136-encoding), win tile, dora indicators, and conditions.
/// Returns: score result as JSON.
pub fn calc_score(
    tiles_json: &str,
    melds_json: &str,
    win_tile: u8,
    dora_json: &str,
    ura_json: &str,
    conditions_json: &str,
) -> Result<ScoreResult, String> {
    if win_tile >= 136 {
        return Err(format!("win_tile out of range: {win_tile}"));
    }
    let tiles: Vec<u8> =
        serde_json::from_str(tiles_json).map_err(|e| format!("Failed to parse tiles: {}", e))?;

    let meld_inputs: Vec<MeldInput> =
        serde_json::from_str(melds_json).map_err(|e| format!("Failed to parse melds: {}", e))?;

    let dora_indicators: Vec<u8> =
        serde_json::from_str(dora_json).map_err(|e| format!("Failed to parse dora: {}", e))?;

    let ura_indicators: Vec<u8> =
        serde_json::from_str(ura_json).map_err(|e| format!("Failed to parse ura: {}", e))?;

    let cond_input: ConditionsInput = serde_json::from_str(conditions_json)
        .map_err(|e| format!("Failed to parse conditions: {}", e))?;

    let melds: Vec<Meld> = meld_inputs.iter().map(|m| m.to_meld()).collect();
    validate_hand_inputs(&tiles, &melds)?;
    Ok(calc_score_native(
        tiles,
        melds,
        win_tile,
        dora_indicators,
        ura_indicators,
        &cond_input,
    ))
}

pub(crate) fn calc_score_native(
    tiles: Vec<u8>,
    melds: Vec<Meld>,
    win_tile: u8,
    dora_indicators: Vec<u8>,
    ura_indicators: Vec<u8>,
    cond_input: &ConditionsInput,
) -> ScoreResult {
    let conditions = cond_input.to_conditions();
    let mut rule = if cond_input.is_sanma {
        arena_lut::rule::GameRule::default_sanma_tenhou()
    } else {
        arena_lut::rule::GameRule::default()
    };
    rule.is_junsei_chuurenpoutou_double = cond_input.is_junsei_chuurenpoutou_double;
    rule.is_suuankou_tanki_double = cond_input.is_suuankou_tanki_double;
    rule.is_kokushi_musou_13machi_double = cond_input.is_kokushi_musou_13machi_double;
    rule.is_daisuushii_double = cond_input.is_daisuushii_double;

    let result = if cond_input.is_sanma {
        let evaluator = HandEvaluator3P::with_rule(tiles, melds, rule);
        evaluator.calc(win_tile, dora_indicators, ura_indicators, Some(conditions))
    } else {
        let evaluator = HandEvaluator::with_rule(tiles, melds, rule);
        evaluator.calc(win_tile, dora_indicators, ura_indicators, Some(conditions))
    };

    ScoreResult {
        is_win: result.is_win,
        yakuman: result.yakuman,
        han: result.han,
        fu: result.fu,
        ron_agari: result.ron_agari,
        tsumo_agari_oya: result.tsumo_agari_oya,
        tsumo_agari_ko: result.tsumo_agari_ko,
        yaku: result.yaku,
    }
}

/// Convert MJAI tile string to 136-encoding tile ID.
pub fn mjai_to_tile_id(mjai: &str) -> Option<u8> {
    mjai_to_tid(mjai)
}

/// Convert 136-encoding tile ID to MJAI tile string.
pub fn tile_id_to_mjai(tid: u8) -> String {
    tid_to_mjai(tid)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn double_yakuman_score(yaku_id: u32) -> ScoreResult {
        ScoreResult {
            is_win: true,
            yakuman: true,
            han: 26,
            fu: 0,
            ron_agari: 64000,
            tsumo_agari_oya: 32000,
            tsumo_agari_ko: 16000,
            yaku: vec![yaku_id],
        }
    }

    #[test]
    fn tenhou_default_caps_suuankou_tanki_to_single_yakuman() {
        let conditions = ConditionsInput {
            player_wind: Wind::South as u8,
            ..Default::default()
        };
        let mut score = double_yakuman_score(yaku::ID_SUANKO_TANKI);

        apply_double_yakuman_rules(&mut score, &conditions);

        assert_eq!(score.han, 13);
        assert_eq!(score.ron_agari, 32000);
    }

    #[test]
    fn enabled_suuankou_tanki_rule_keeps_double_yakuman() {
        let conditions = ConditionsInput {
            player_wind: Wind::South as u8,
            is_suuankou_tanki_double: true,
            ..Default::default()
        };
        let mut score = double_yakuman_score(yaku::ID_SUANKO_TANKI);

        apply_double_yakuman_rules(&mut score, &conditions);

        assert_eq!(score.han, 26);
        assert_eq!(score.ron_agari, 64000);
    }
}
