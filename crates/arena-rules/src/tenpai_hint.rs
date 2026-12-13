use crate::{
    hand_analysis::{
        AnalyzeRequest, HandMeld, HandScore, ScoreConditions, analyze_hand, score_checked_with_rule,
    },
    notation::{Face, MeldKind},
    profiles::Mode,
    projection::score::annotate_yaku,
};
use arena_lut::rule::GameRule;
use arena_lut::yaku::{
    ID_AKADORA, ID_DORA, ID_DOUBLE_RIICHI, ID_NUKIDORA, ID_RIICHI, ID_TSUMO, ID_URADORA,
    get_yaku_by_id,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScoreTier {
    Mangan,
    Haneman,
    Baiman,
    Sanbaiman,
    Yakuman,
}

impl ScoreTier {
    pub fn from_score(score: &HandScore) -> Option<Self> {
        Self::from_score_with_rule(score, &GameRule::default_tenhou())
    }

    pub fn from_score_with_rule(score: &HandScore, rule: &GameRule) -> Option<Self> {
        if !score.is_win {
            return None;
        }
        if score.yakuman || (rule.kazoe_yakuman && score.han >= 13) {
            return Some(Self::Yakuman);
        }
        if score.han >= 11 {
            return Some(Self::Sanbaiman);
        }
        match score.han {
            8..=10 => Some(Self::Baiman),
            6 | 7 => Some(Self::Haneman),
            5 => Some(Self::Mangan),
            4 if score.fu >= 40 || (rule.kiriage_mangan && score.fu >= 30) => Some(Self::Mangan),
            3 if score.fu >= 70 || (rule.kiriage_mangan && score.fu >= 60) => Some(Self::Mangan),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum YakuCondition {
    Riichi,
    Declared,
    Tiles { tiles: Vec<String> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HintYaku {
    pub name: String,
    pub han: Option<u32>,
    pub yakuman: Option<u32>,
    pub cond: Option<YakuCondition>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WaitEntry {
    pub tile: String,
    pub left: u8,
    pub ron: bool,
    pub base_points: Option<u32>,
    pub base_tier: Option<ScoreTier>,
    pub max_points: Option<u32>,
    pub max_tier: Option<ScoreTier>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TenpaiPreview {
    pub waits: Vec<WaitEntry>,
    pub certain: Vec<HintYaku>,
    pub possible: Vec<HintYaku>,
    pub certain_han: Option<u32>,
    pub possible_han: Option<u32>,
    pub min_tier: Option<ScoreTier>,
    pub max_tier: Option<ScoreTier>,
    pub furiten: bool,
    pub karaten: bool,
    pub luck: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TenpaiHint {
    pub discards: Vec<String>,
    pub previews: BTreeMap<String, TenpaiPreview>,
    pub riichi_previews: BTreeMap<String, TenpaiPreview>,
    pub current: Option<TenpaiPreview>,
}

#[derive(Clone, Debug)]
pub struct PreviewRequest {
    pub mode: Mode,
    pub round_wind: u8,
    pub seat_wind: u8,
    pub tiles: Vec<u8>,
    pub melds: Vec<HandMeld>,
    pub kita_count: u8,
    pub indicators: Vec<u8>,
    pub visible_tiles: Vec<u8>,
    pub own_river_kinds: Vec<u8>,
    pub missed_agari: bool,
    pub riichi_established: bool,
    pub declaring_riichi: bool,
    pub double_riichi: bool,
    pub can_riichi: bool,
    pub ippatsu_eligible: bool,
    pub rule: Option<GameRule>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscardCandidate {
    pub tile_ref: String,
    pub tile_id: u8,
    pub riichi_allowed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TenpaiHintInput {
    pub mode: Mode,
    pub round_wind: u8,
    pub seat_wind: u8,
    pub wall_remaining: usize,
    pub player_score: i32,
    pub concealed: Vec<(String, u8)>,
    pub drawn: Option<(String, u8)>,
    pub melds: Vec<HandMeld>,
    pub kita_count: u8,
    pub indicators: Vec<u8>,
    pub visible_outside_own: Vec<u8>,
    pub own_river_kinds: Vec<u8>,
    pub missed_agari: bool,
    pub riichi_established: bool,
    pub double_riichi: bool,
    pub ippatsu_eligible: bool,
    pub discard_candidates: Vec<DiscardCandidate>,
    pub rule: Option<GameRule>,
}

fn kind_face(kind: u8) -> Result<String, &'static str> {
    Face::from_physical(kind * 4 + 1).map(|f| f.to_string())
}

fn points_of(mode: Mode, seat_wind: u8, score: &HandScore, tsumo: bool) -> Option<u32> {
    if !score.is_win {
        return None;
    }
    if !tsumo {
        return Some(score.ron_agari);
    }
    let is_oya = seat_wind == 0;
    Some(match (mode, is_oya) {
        (Mode::Yonma, true) => score.tsumo_agari_ko * 3,
        (Mode::Yonma, false) => score.tsumo_agari_oya + score.tsumo_agari_ko * 2,
        (Mode::Sanma, true) => score.tsumo_agari_ko * 2,
        (Mode::Sanma, false) => score.tsumo_agari_oya + score.tsumo_agari_ko,
    })
}

fn next_dora_kind(mode: Mode, indicator_id: u8) -> u8 {
    if mode == Mode::Sanma {
        arena_engine::state_3p::game_mode::get_next_dora_tile(indicator_id / 4)
    } else {
        arena_lut::types::standard_next_dora_tile(indicator_id / 4)
    }
}

fn sort_key_for_yaku(id: u32) -> u8 {
    match id {
        ID_RIICHI | ID_DOUBLE_RIICHI => 0,
        ID_TSUMO => 1,
        ID_DORA | ID_AKADORA | ID_URADORA | ID_NUKIDORA => 3,
        _ => 2,
    }
}

fn build_hint_yaku(
    id: u32,
    closed: bool,
    round_wind: u8,
    seat_wind: u8,
    bonus: [Option<u32>; 4],
    cond: Option<YakuCondition>,
    rule: &GameRule,
) -> Result<HintYaku, &'static str> {
    let raw_name = get_yaku_by_id(id)
        .map(|y| y.name)
        .ok_or("missing engine yaku name")?;
    let yakuman_unit = if id >= 35 {
        match id {
            47 if rule.is_junsei_chuurenpoutou_double => 2,
            48 if rule.is_suuankou_tanki_double => 2,
            49 if rule.is_kokushi_musou_13machi_double => 2,
            50 if rule.is_daisuushii_double => 2,
            _ => 1,
        }
    } else {
        0
    };
    let detail = annotate_yaku(
        id,
        &raw_name,
        yakuman_unit,
        closed,
        round_wind,
        seat_wind,
        bonus,
    )?;
    Ok(HintYaku {
        name: detail.name,
        han: detail.han,
        yakuman: detail.yakuman_units,
        cond,
    })
}

fn clone_hand_score(s: &HandScore) -> HandScore {
    HandScore {
        is_win: s.is_win,
        yakuman: s.yakuman,
        han: s.han,
        fu: s.fu,
        ron_agari: s.ron_agari,
        tsumo_agari_oya: s.tsumo_agari_oya,
        tsumo_agari_ko: s.tsumo_agari_ko,
        yaku_ids: s.yaku_ids.clone(),
    }
}

fn score_rank(
    mode: Mode,
    seat_wind: u8,
    tsumo: bool,
    rule: &GameRule,
    s: &HandScore,
) -> (bool, Option<ScoreTier>, u32, u32) {
    (
        s.is_win,
        ScoreTier::from_score_with_rule(s, rule),
        points_of(mode, seat_wind, s, tsumo).unwrap_or(0),
        s.han,
    )
}

fn pick_higher_score(
    mode: Mode,
    seat_wind: u8,
    tsumo: bool,
    rule: &GameRule,
    a: HandScore,
    b: HandScore,
) -> HandScore {
    if score_rank(mode, seat_wind, tsumo, rule, &b) > score_rank(mode, seat_wind, tsumo, rule, &a) {
        b
    } else {
        a
    }
}

fn default_hint_rule(mode: Mode) -> GameRule {
    if mode == Mode::Sanma {
        GameRule::default_sanma_tenhou()
    } else {
        GameRule::default_tenhou()
    }
}

pub fn evaluate_preview(req: &PreviewRequest) -> Result<Option<TenpaiPreview>, &'static str> {
    if req.tiles.len() + req.melds.len() * 3 != 13 {
        return Ok(None);
    }
    let mut owned_seen = [false; 136];
    let mut known_counts = [0u8; 34];
    for &id in req
        .tiles
        .iter()
        .chain(req.melds.iter().flat_map(|m| m.tile_ids.iter()))
    {
        if !req.mode.allows_physical(id) || owned_seen[id as usize] {
            return Err("invalid or repeated owned physical tile");
        }
        owned_seen[id as usize] = true;
        known_counts[(id / 4) as usize] += 1;
    }
    let mut ind_seen = owned_seen;
    for &id in &req.indicators {
        if !req.mode.allows_physical(id) || ind_seen[id as usize] {
            return Err("invalid or repeated indicator physical tile");
        }
        ind_seen[id as usize] = true;
    }
    let rule = req.rule.unwrap_or_else(|| default_hint_rule(req.mode));
    let mut all_seen = owned_seen;
    let mut dedup_visible = Vec::new();
    for &id in req.visible_tiles.iter().chain(req.indicators.iter()) {
        if !req.mode.allows_physical(id) {
            return Err("invalid visible physical tile");
        }
        if !all_seen[id as usize] {
            all_seen[id as usize] = true;
            known_counts[(id / 4) as usize] += 1;
            dedup_visible.push(id);
        }
    }

    let analysis = analyze_hand(&AnalyzeRequest {
        mode: req.mode,
        tiles: req.tiles.clone(),
        melds: req.melds.clone(),
        visible_tiles: dedup_visible,
    })?;
    if analysis.shanten != 0 || analysis.waits.is_empty() {
        return Ok(None);
    }

    let closed = req.melds.iter().all(|m| m.kind == MeldKind::KanClosed);
    let in_riichi = req.riichi_established || req.declaring_riichi;
    let can_riichi = closed && !in_riichi && req.can_riichi;
    let max_riichi = in_riichi || can_riichi;
    let furiten = req.missed_agari
        || analysis
            .waits
            .iter()
            .any(|k| req.own_river_kinds.contains(k));

    let mut dora_per_kind = [0u32; 34];
    for &ind in &req.indicators {
        let k = next_dora_kind(req.mode, ind);
        dora_per_kind[k as usize] += 1;
    }
    let mut in_hand_dora = 0u32;
    let mut in_hand_aka = 0u32;
    for &id in req
        .tiles
        .iter()
        .chain(req.melds.iter().flat_map(|m| m.tile_ids.iter()))
    {
        in_hand_dora += dora_per_kind[(id / 4) as usize];
        if rule.is_aka_tile(id) {
            in_hand_aka += 1;
        }
    }
    if req.mode == Mode::Sanma {
        in_hand_dora += u32::from(req.kita_count) * dora_per_kind[30];
    }

    struct WaitEval {
        face: String,
        base_ron: HandScore,
        base_tsumo: HandScore,
        max_ron: HandScore,
        max_tsumo: HandScore,
        dora_han: u32,
        aka_han: u32,
        max_aka_han: u32,
        base_win: bool,
        max_win: bool,
        min_tier: Option<ScoreTier>,
        max_tier: Option<ScoreTier>,
    }

    let mut evals = Vec::with_capacity(analysis.waits.len());
    let mut waits = Vec::with_capacity(analysis.waits.len());

    for &wait_kind in &analysis.waits {
        let face = kind_face(wait_kind)?;
        let left = 4u8.saturating_sub(known_counts[wait_kind as usize]);
        let cond_base_ron = ScoreConditions {
            tsumo: false,
            riichi: in_riichi && !req.double_riichi,
            double_riichi: in_riichi && req.double_riichi,
            player_wind: req.seat_wind,
            round_wind: req.round_wind,
            kita_count: if req.mode == Mode::Sanma {
                req.kita_count
            } else {
                0
            },
            ..Default::default()
        };
        let cond_base_tsumo = ScoreConditions {
            tsumo: true,
            ..cond_base_ron.clone()
        };
        let cond_max_ron = ScoreConditions {
            tsumo: false,
            riichi: max_riichi && !req.double_riichi,
            double_riichi: max_riichi && req.double_riichi,
            ..cond_base_ron.clone()
        };
        let cond_max_tsumo = ScoreConditions {
            tsumo: true,
            ..cond_max_ron.clone()
        };

        let base_win_tile = (0..4u8)
            .map(|o| wait_kind * 4 + o)
            .find(|&t| req.mode.allows_physical(t) && !rule.is_aka_tile(t) && !all_seen[t as usize])
            .or_else(|| {
                (0..4u8).map(|o| wait_kind * 4 + o).find(|&t| {
                    req.mode.allows_physical(t) && rule.is_aka_tile(t) && !all_seen[t as usize]
                })
            })
            .or_else(|| {
                (0..4u8).map(|o| wait_kind * 4 + o).find(|&t| {
                    req.mode.allows_physical(t) && !rule.is_aka_tile(t) && !owned_seen[t as usize]
                })
            })
            .or_else(|| {
                (0..4u8).map(|o| wait_kind * 4 + o).find(|&t| {
                    req.mode.allows_physical(t) && rule.is_aka_tile(t) && !owned_seen[t as usize]
                })
            })
            .ok_or("invalid or exhausted wait tile")?;
        let aka_win_tile = (0..4u8)
            .map(|o| wait_kind * 4 + o)
            .find(|&t| req.mode.allows_physical(t) && rule.is_aka_tile(t) && !all_seen[t as usize]);
        let eval_tile = |wt: u8, cond: &ScoreConditions| {
            score_checked_with_rule(
                req.mode,
                &req.tiles,
                &req.melds,
                wt,
                &req.indicators,
                &[],
                cond,
                rule,
            )
        };

        let base_ron = eval_tile(base_win_tile, &cond_base_ron)?;
        let base_tsumo = eval_tile(base_win_tile, &cond_base_tsumo)?;
        let mut max_ron = if max_riichi == in_riichi {
            clone_hand_score(&base_ron)
        } else {
            eval_tile(base_win_tile, &cond_max_ron)?
        };
        let mut max_tsumo = if max_riichi == in_riichi {
            clone_hand_score(&base_tsumo)
        } else {
            eval_tile(base_win_tile, &cond_max_tsumo)?
        };
        if let Some(awt) = aka_win_tile
            && awt != base_win_tile
        {
            let aka_ron = eval_tile(awt, &cond_max_ron)?;
            let aka_tsumo = eval_tile(awt, &cond_max_tsumo)?;
            max_ron = pick_higher_score(req.mode, req.seat_wind, false, &rule, max_ron, aka_ron);
            max_tsumo =
                pick_higher_score(req.mode, req.seat_wind, true, &rule, max_tsumo, aka_tsumo);
        }

        let ron = !furiten && base_ron.is_win;
        let (base_points, base_tier) = if ron {
            (
                points_of(req.mode, req.seat_wind, &base_ron, false),
                ScoreTier::from_score_with_rule(&base_ron, &rule),
            )
        } else if base_tsumo.is_win {
            (
                points_of(req.mode, req.seat_wind, &base_tsumo, true),
                ScoreTier::from_score_with_rule(&base_tsumo, &rule),
            )
        } else {
            (None, None)
        };

        let max_ron_opt = (!furiten && max_ron.is_win).then(|| {
            (
                ScoreTier::from_score_with_rule(&max_ron, &rule),
                points_of(req.mode, req.seat_wind, &max_ron, false).unwrap_or(0),
            )
        });
        let max_tsumo_opt = max_tsumo.is_win.then(|| {
            (
                ScoreTier::from_score_with_rule(&max_tsumo, &rule),
                points_of(req.mode, req.seat_wind, &max_tsumo, true).unwrap_or(0),
            )
        });
        let (max_tier, max_points) = match (max_ron_opt, max_tsumo_opt) {
            (Some((tr, pr)), Some((tt, pt))) => {
                if (tt, pt) >= (tr, pr) {
                    (tt, Some(pt))
                } else {
                    (tr, Some(pr))
                }
            }
            (Some((tr, pr)), None) => (tr, Some(pr)),
            (None, Some((tt, pt))) => (tt, Some(pt)),
            (None, None) => (None, None),
        };

        let min_tier = if ron {
            if base_tsumo.is_win {
                ScoreTier::from_score_with_rule(&base_ron, &rule)
                    .min(ScoreTier::from_score_with_rule(&base_tsumo, &rule))
            } else {
                ScoreTier::from_score_with_rule(&base_ron, &rule)
            }
        } else if base_tsumo.is_win {
            ScoreTier::from_score_with_rule(&base_tsumo, &rule)
        } else {
            None
        };

        let dora_han = in_hand_dora + dora_per_kind[wait_kind as usize];
        let base_is_aka = rule.is_aka_tile(base_win_tile);
        let aka_han = in_hand_aka + u32::from(base_is_aka);
        let max_aka_han = in_hand_aka + u32::from(base_is_aka || aka_win_tile.is_some());
        let base_win = ron || base_tsumo.is_win;
        let max_win = max_points.is_some();

        waits.push(WaitEntry {
            tile: face.clone(),
            left,
            ron,
            base_points,
            base_tier,
            max_points,
            max_tier,
        });
        evals.push(WaitEval {
            face,
            base_ron,
            base_tsumo,
            max_ron,
            max_tsumo,
            dora_han,
            aka_han,
            max_aka_han,
            base_win,
            max_win,
            min_tier,
            max_tier,
        });
    }

    let karaten = waits.iter().all(|w| w.left == 0);
    let min_tier = if evals.iter().all(|e| e.base_win && e.min_tier.is_some()) {
        evals.iter().filter_map(|e| e.min_tier).min()
    } else {
        None
    };
    let max_tier = evals.iter().filter_map(|e| e.max_tier).max();

    let is_yakuman_certain = evals.iter().all(|e| {
        if !furiten && e.base_ron.is_win {
            e.base_ron.yakuman
        } else {
            e.base_tsumo.is_win && e.base_tsumo.yakuman
        }
    });

    if is_yakuman_certain {
        fn source_of(e: &WaitEval, furiten: bool) -> &crate::hand_analysis::HandScore {
            if !furiten && e.base_ron.is_win {
                &e.base_ron
            } else {
                &e.base_tsumo
            }
        }
        let mut yakuman_ids = Vec::new();
        let mut seen_ym = BTreeSet::new();
        for e in &evals {
            for &id in &source_of(e, furiten).yaku_ids {
                if id >= 35 && seen_ym.insert(id) {
                    yakuman_ids.push(id);
                }
            }
        }
        yakuman_ids.sort_by_key(|&id| sort_key_for_yaku(id));
        let mut certain = Vec::new();
        let mut possible = Vec::new();
        for id in yakuman_ids {
            let matching_faces: Vec<String> = evals
                .iter()
                .filter(|e| source_of(e, furiten).yaku_ids.contains(&id))
                .map(|e| e.face.clone())
                .collect();
            if matching_faces.len() == evals.len() {
                certain.push(build_hint_yaku(
                    id,
                    closed,
                    req.round_wind,
                    req.seat_wind,
                    [None, None, None, None],
                    None,
                    &rule,
                )?);
            } else {
                possible.push(build_hint_yaku(
                    id,
                    closed,
                    req.round_wind,
                    req.seat_wind,
                    [None, None, None, None],
                    Some(YakuCondition::Tiles {
                        tiles: matching_faces,
                    }),
                    &rule,
                )?);
            }
        }
        return Ok(Some(TenpaiPreview {
            waits,
            certain,
            possible,
            certain_han: None,
            possible_han: None,
            min_tier,
            max_tier,
            furiten,
            karaten,
            luck: false,
        }));
    }

    let is_regular_yaku = |id: u32| !(30..=34).contains(&id);
    let mut ordered_ids = Vec::new();
    let mut seen_ids = BTreeSet::new();
    for e in &evals {
        for score in [&e.base_ron, &e.base_tsumo, &e.max_ron, &e.max_tsumo] {
            for &id in &score.yaku_ids {
                if is_regular_yaku(id) && seen_ids.insert(id) {
                    ordered_ids.push(id);
                }
            }
        }
    }
    ordered_ids.sort_by_key(|&id| sort_key_for_yaku(id));

    let mut certain_ids = BTreeSet::new();
    let mut certain = Vec::new();
    for &id in &ordered_ids {
        let in_all_base = evals.iter().all(|e| {
            (furiten || (e.base_ron.is_win && e.base_ron.yaku_ids.contains(&id)))
                && e.base_tsumo.is_win
                && e.base_tsumo.yaku_ids.contains(&id)
        });
        if in_all_base {
            certain_ids.insert(id);
            let cond = if matches!(id, ID_RIICHI | ID_DOUBLE_RIICHI) && req.declaring_riichi {
                Some(YakuCondition::Declared)
            } else {
                None
            };
            certain.push(build_hint_yaku(
                id,
                closed,
                req.round_wind,
                req.seat_wind,
                [None, None, None, None],
                cond,
                &rule,
            )?);
        }
    }

    let all_base_win = evals.iter().all(|e| e.base_win);
    let any_max_win = evals.iter().any(|e| e.max_win);

    let certain_dora = if all_base_win {
        evals.iter().map(|e| e.dora_han).min().unwrap_or(0)
    } else {
        0
    };
    let certain_aka = if all_base_win {
        evals.iter().map(|e| e.aka_han).min().unwrap_or(0)
    } else {
        0
    };
    let certain_kita = if all_base_win && req.mode == Mode::Sanma {
        u32::from(req.kita_count)
    } else {
        0
    };

    if certain_dora > 0 {
        certain.push(build_hint_yaku(
            ID_DORA,
            closed,
            req.round_wind,
            req.seat_wind,
            [Some(certain_dora), None, None, None],
            None,
            &rule,
        )?);
    }
    if certain_aka > 0 {
        certain.push(build_hint_yaku(
            ID_AKADORA,
            closed,
            req.round_wind,
            req.seat_wind,
            [None, Some(certain_aka), None, None],
            None,
            &rule,
        )?);
    }
    if certain_kita > 0 {
        certain.push(build_hint_yaku(
            ID_NUKIDORA,
            closed,
            req.round_wind,
            req.seat_wind,
            [None, None, None, Some(certain_kita)],
            None,
            &rule,
        )?);
    }

    let mut possible = Vec::new();
    for &id in &ordered_ids {
        if certain_ids.contains(&id) {
            continue;
        }
        let matching_faces: Vec<String> = evals
            .iter()
            .filter(|e| {
                (!furiten && e.max_ron.is_win && e.max_ron.yaku_ids.contains(&id))
                    || (e.max_tsumo.is_win && e.max_tsumo.yaku_ids.contains(&id))
            })
            .map(|e| e.face.clone())
            .collect();
        if matching_faces.is_empty() {
            continue;
        }
        let cond = if matches!(id, ID_RIICHI | ID_DOUBLE_RIICHI) {
            Some(YakuCondition::Riichi)
        } else if id == ID_TSUMO {
            None
        } else if matching_faces.len() < evals.len() {
            Some(YakuCondition::Tiles {
                tiles: matching_faces,
            })
        } else {
            None
        };
        possible.push(build_hint_yaku(
            id,
            closed,
            req.round_wind,
            req.seat_wind,
            [None, None, None, None],
            cond,
            &rule,
        )?);
    }

    if any_max_win {
        let max_dora = evals
            .iter()
            .filter(|e| e.max_win)
            .map(|e| e.dora_han)
            .max()
            .unwrap_or(0);
        if max_dora > certain_dora {
            let dora_faces: Vec<String> = evals
                .iter()
                .filter(|e| e.max_win && e.dora_han > certain_dora)
                .map(|e| e.face.clone())
                .collect();
            let cond = (dora_faces.len() < evals.len())
                .then_some(YakuCondition::Tiles { tiles: dora_faces });
            possible.push(build_hint_yaku(
                ID_DORA,
                closed,
                req.round_wind,
                req.seat_wind,
                [Some(max_dora - certain_dora), None, None, None],
                cond,
                &rule,
            )?);
        }
        let max_aka = evals
            .iter()
            .filter(|e| e.max_win)
            .map(|e| e.max_aka_han)
            .max()
            .unwrap_or(0);
        if max_aka > certain_aka {
            let aka_faces: Vec<String> = evals
                .iter()
                .filter(|e| e.max_win && e.max_aka_han > certain_aka)
                .map(|e| e.face.clone())
                .collect();
            let cond = (aka_faces.len() < evals.len())
                .then_some(YakuCondition::Tiles { tiles: aka_faces });
            possible.push(build_hint_yaku(
                ID_AKADORA,
                closed,
                req.round_wind,
                req.seat_wind,
                [None, Some(max_aka - certain_aka), None, None],
                cond,
                &rule,
            )?);
        }
    }

    let has_possible_yakuman = possible.iter().any(|y| y.yakuman.is_some());
    let certain_han: u32 = certain.iter().filter_map(|y| y.han).sum();
    let max_regular_han: u32 = evals
        .iter()
        .flat_map(|e| {
            let r = (!furiten && e.max_ron.is_win && !e.max_ron.yakuman).then_some(e.max_ron.han);
            let t = (e.max_tsumo.is_win && !e.max_tsumo.yakuman).then_some(e.max_tsumo.han);
            [r, t]
        })
        .flatten()
        .max()
        .unwrap_or(0);
    let possible_han = if has_possible_yakuman {
        None
    } else {
        Some(max_regular_han.saturating_sub(certain_han))
    };

    let luck = if req.riichi_established {
        req.ippatsu_eligible
    } else {
        req.declaring_riichi || can_riichi
    };

    Ok(Some(TenpaiPreview {
        waits,
        certain,
        possible,
        certain_han: Some(certain_han),
        possible_han,
        min_tier,
        max_tier,
        furiten,
        karaten,
        luck,
    }))
}

pub fn compute_tenpai_hint(input: &TenpaiHintInput) -> Result<Option<TenpaiHint>, &'static str> {
    let rule = input.rule.unwrap_or_else(|| default_hint_rule(input.mode));
    let closed = input.melds.iter().all(|m| m.kind == MeldKind::KanClosed);
    let min_riichi_draws = if rule.allow_riichi_without_next_draw {
        1
    } else {
        input.mode.seat_count()
    };
    let can_riichi_by_rule = closed
        && !input.riichi_established
        && input.player_score >= 1000
        && input.wall_remaining >= min_riichi_draws;

    let current = if input.concealed.len() + input.melds.len() * 3 == 13 {
        let tiles: Vec<u8> = input.concealed.iter().map(|(_, id)| *id).collect();
        let mut visible = input.visible_outside_own.clone();
        if let Some((_, drawn_id)) = input.drawn {
            visible.push(drawn_id);
        }
        evaluate_preview(&PreviewRequest {
            mode: input.mode,
            round_wind: input.round_wind,
            seat_wind: input.seat_wind,
            tiles,
            melds: input.melds.clone(),
            kita_count: input.kita_count,
            indicators: input.indicators.clone(),
            visible_tiles: visible,
            own_river_kinds: input.own_river_kinds.clone(),
            missed_agari: input.missed_agari,
            riichi_established: input.riichi_established,
            declaring_riichi: false,
            double_riichi: input.double_riichi,
            can_riichi: can_riichi_by_rule,
            ippatsu_eligible: input.ippatsu_eligible,
            rule: Some(rule),
        })?
    } else {
        None
    };

    let mut discards = Vec::new();
    let mut previews = BTreeMap::new();
    let mut riichi_previews = BTreeMap::new();

    if !input.riichi_established && !input.discard_candidates.is_empty() {
        let full_hand: Vec<u8> = input
            .concealed
            .iter()
            .chain(input.drawn.iter())
            .map(|(_, id)| *id)
            .collect();
        if full_hand.len() + input.melds.len() * 3 == 14 {
            let full_analysis = analyze_hand(&AnalyzeRequest {
                mode: input.mode,
                tiles: full_hand.clone(),
                melds: input.melds.clone(),
                visible_tiles: Vec::new(),
            })?;
            if full_analysis.shanten <= 0 {
                type DiscardEvalKey = (u8, bool, bool);
                type DiscardEvalPair = (Option<TenpaiPreview>, Option<TenpaiPreview>);
                let mut eval_cache: BTreeMap<DiscardEvalKey, DiscardEvalPair> = BTreeMap::new();
                for candidate in &input.discard_candidates {
                    let is_aka = rule.is_aka_tile(candidate.tile_id);
                    let key = (candidate.tile_id / 4, is_aka, candidate.riichi_allowed);
                    let (dama_opt, riichi_opt) = if let Some(cached) = eval_cache.get(&key) {
                        cached.clone()
                    } else {
                        let Some(pos) = full_hand.iter().position(|&id| id == candidate.tile_id)
                        else {
                            continue;
                        };
                        let mut tiles = full_hand.clone();
                        let discarded = tiles.remove(pos);
                        let mut visible = input.visible_outside_own.clone();
                        visible.push(discarded);
                        let mut river_kinds = input.own_river_kinds.clone();
                        river_kinds.push(discarded / 4);

                        let allow_riichi = candidate.riichi_allowed && can_riichi_by_rule;
                        let dama = evaluate_preview(&PreviewRequest {
                            mode: input.mode,
                            round_wind: input.round_wind,
                            seat_wind: input.seat_wind,
                            tiles: tiles.clone(),
                            melds: input.melds.clone(),
                            kita_count: input.kita_count,
                            indicators: input.indicators.clone(),
                            visible_tiles: visible.clone(),
                            own_river_kinds: river_kinds.clone(),
                            missed_agari: false,
                            riichi_established: false,
                            declaring_riichi: false,
                            double_riichi: input.double_riichi,
                            can_riichi: allow_riichi,
                            ippatsu_eligible: false,
                            rule: Some(rule),
                        })?;
                        let riichi = if allow_riichi && dama.is_some() {
                            evaluate_preview(&PreviewRequest {
                                mode: input.mode,
                                round_wind: input.round_wind,
                                seat_wind: input.seat_wind,
                                tiles,
                                melds: input.melds.clone(),
                                kita_count: input.kita_count,
                                indicators: input.indicators.clone(),
                                visible_tiles: visible,
                                own_river_kinds: river_kinds,
                                missed_agari: false,
                                riichi_established: false,
                                declaring_riichi: true,
                                double_riichi: input.double_riichi,
                                can_riichi: false,
                                ippatsu_eligible: true,
                                rule: Some(rule),
                            })?
                        } else {
                            None
                        };
                        eval_cache.insert(key, (dama.clone(), riichi.clone()));
                        (dama, riichi)
                    };
                    if let Some(preview) = dama_opt {
                        discards.push(candidate.tile_ref.clone());
                        previews.insert(candidate.tile_ref.clone(), preview);
                    }
                    if let Some(riichi_preview) = riichi_opt {
                        riichi_previews.insert(candidate.tile_ref.clone(), riichi_preview);
                    }
                }
            }
        }
    }

    if discards.is_empty() && riichi_previews.is_empty() && current.is_none() {
        return Ok(None);
    }

    Ok(Some(TenpaiHint {
        discards,
        previews,
        riichi_previews,
        current,
    }))
}

pub fn wait_kinds_13(mode: Mode, tiles: &[u8], melds: &[HandMeld]) -> Vec<u8> {
    if tiles.len() + melds.len() * 3 != 13 {
        return Vec::new();
    }
    analyze_hand(&AnalyzeRequest {
        mode,
        tiles: tiles.to_vec(),
        melds: melds.to_vec(),
        visible_tiles: Vec::new(),
    })
    .ok()
    .filter(|res| res.shanten <= 0)
    .map(|res| res.waits)
    .unwrap_or_default()
}

pub fn is_waiting_on_kind(mode: Mode, tiles: &[u8], melds: &[HandMeld], kind: u8) -> bool {
    wait_kinds_13(mode, tiles, melds).contains(&kind)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notation::TileHand;

    fn parse_hand(
        mode: Mode,
        spec: &str,
        indicators: &[&str],
    ) -> (Vec<u8>, Vec<HandMeld>, Vec<u8>) {
        let hand = TileHand::decode(mode, spec).unwrap();
        let ind_faces: Vec<Face> = indicators.iter().map(|s| s.parse().unwrap()).collect();
        let physical = hand.physical_input(&ind_faces).unwrap();
        (physical.tiles, physical.melds, physical.visible_tiles)
    }

    type LabeledTile = (String, u8);
    type ParsedHandWithDraw = (Vec<LabeledTile>, LabeledTile, Vec<HandMeld>, Vec<u8>);

    fn parse_hand_with_draw(
        mode: Mode,
        spec_13: &str,
        draw_face: &str,
        indicators: &[&str],
    ) -> ParsedHandWithDraw {
        let hand = TileHand::decode(mode, spec_13).unwrap();
        let drawn_face: Face = draw_face.parse().unwrap();
        let mut vis = vec![drawn_face];
        vis.extend(indicators.iter().map(|s| s.parse::<Face>().unwrap()));
        let physical = hand.physical_input(&vis).unwrap();
        let concealed = physical
            .tiles
            .into_iter()
            .enumerate()
            .map(|(i, id)| (format!("c{i}"), id))
            .collect();
        let drawn = ("d0".to_string(), physical.visible_tiles[0]);
        let inds = physical.visible_tiles[1..].to_vec();
        (concealed, drawn, physical.melds, inds)
    }

    fn base_req(mode: Mode, spec: &str, indicators: &[&str]) -> PreviewRequest {
        let (tiles, melds, ind) = parse_hand(mode, spec, indicators);
        PreviewRequest {
            mode,
            round_wind: 0,
            seat_wind: 1,
            tiles,
            melds,
            kita_count: 0,
            indicators: ind,
            visible_tiles: Vec::new(),
            own_river_kinds: Vec::new(),
            missed_agari: false,
            riichi_established: false,
            declaring_riichi: false,
            double_riichi: false,
            can_riichi: true,
            ippatsu_eligible: false,
            rule: None,
        }
    }

    #[test]
    fn row_1_closed_tanyao_pinfu_iipeikou_dora2_with_sanshoku_on_5s() {
        // 334455m 22345p 34s, indicator 1p (2p is dora)
        let req = base_req(Mode::Yonma, "m334455p22345s34", &["p1"]);
        let preview = evaluate_preview(&req).unwrap().expect("tenpai");
        assert_eq!(preview.min_tier, Some(ScoreTier::Mangan));
        assert_eq!(preview.max_tier, Some(ScoreTier::Baiman));
        assert_eq!(preview.certain_han, Some(5));
        assert_eq!(preview.possible_han, Some(5));
        assert!(preview.luck);
        assert!(!preview.furiten);
        assert!(!preview.karaten);

        assert_eq!(preview.waits.len(), 2);
        assert_eq!(preview.waits[0].tile, "s2");
        assert_eq!(preview.waits[0].base_points, Some(8000));
        assert_eq!(preview.waits[0].base_tier, Some(ScoreTier::Mangan));
        assert_eq!(preview.waits[0].max_points, Some(12000));
        assert_eq!(preview.waits[0].max_tier, Some(ScoreTier::Haneman));

        assert_eq!(preview.waits[1].tile, "s5");
        assert_eq!(preview.waits[1].base_points, Some(12000));
        assert_eq!(preview.waits[1].base_tier, Some(ScoreTier::Haneman));
        assert_eq!(preview.waits[1].max_points, Some(16000));
        assert_eq!(preview.waits[1].max_tier, Some(ScoreTier::Baiman));

        let certain_names: Vec<(&str, Option<u32>)> = preview
            .certain
            .iter()
            .map(|y| (y.name.as_str(), y.han))
            .collect();
        assert_eq!(
            certain_names,
            vec![
                ("断幺九", Some(1)),
                ("平和", Some(1)),
                ("一盃口", Some(1)),
                ("ドラ", Some(2)),
            ]
        );

        assert_eq!(
            preview.possible,
            vec![
                HintYaku {
                    name: "立直".into(),
                    han: Some(1),
                    yakuman: None,
                    cond: Some(YakuCondition::Riichi),
                },
                HintYaku {
                    name: "門前清自摸和".into(),
                    han: Some(1),
                    yakuman: None,
                    cond: None,
                },
                HintYaku {
                    name: "三色同順".into(),
                    han: Some(2),
                    yakuman: None,
                    cond: Some(YakuCondition::Tiles {
                        tiles: vec!["s5".into()]
                    }),
                },
                HintYaku {
                    name: "赤ドラ".into(),
                    han: Some(1),
                    yakuman: None,
                    cond: Some(YakuCondition::Tiles {
                        tiles: vec!["s5".into()]
                    }),
                },
            ]
        );
    }

    #[test]
    fn row_2_drawn_9p_only_9p_discard_leaves_tenpai_with_same_preview() {
        let (concealed, drawn, melds, indicators) =
            parse_hand_with_draw(Mode::Yonma, "m334455p22345s34", "p9", &["p1"]);
        let discard_candidates: Vec<DiscardCandidate> = concealed
            .iter()
            .chain(std::iter::once(&drawn))
            .map(|(r, id)| DiscardCandidate {
                tile_ref: r.clone(),
                tile_id: *id,
                riichi_allowed: r == "d0",
            })
            .collect();

        let hint = compute_tenpai_hint(&TenpaiHintInput {
            mode: Mode::Yonma,
            round_wind: 0,
            seat_wind: 1,
            wall_remaining: 40,
            player_score: 25000,
            concealed,
            drawn: Some(drawn),
            melds,
            kita_count: 0,
            indicators,
            visible_outside_own: Vec::new(),
            own_river_kinds: Vec::new(),
            missed_agari: false,
            riichi_established: false,
            double_riichi: false,
            ippatsu_eligible: false,
            discard_candidates,
            rule: None,
        })
        .unwrap()
        .expect("hint");

        assert_eq!(hint.discards, vec!["d0".to_string()]);
        let expected = evaluate_preview(&base_req(Mode::Yonma, "m334455p22345s34", &["p1"]))
            .unwrap()
            .unwrap();
        // Remaining counts in hint include drawn 9p in visible_tiles (which is not s2 or s5, so identical!)
        assert_eq!(hint.previews.get("d0"), Some(&expected));
        assert_eq!(hint.current.as_ref(), Some(&expected));
    }

    #[test]
    fn row_3_five_sided_wait_pinfu_only_on_258s() {
        // 234m 456p 3334567s, indicator 4p (5p is dora)
        let req = base_req(Mode::Yonma, "m234p456s3334567", &["p4"]);
        let preview = evaluate_preview(&req).unwrap().expect("tenpai");
        assert_eq!(preview.min_tier, None);
        assert_eq!(preview.max_tier, Some(ScoreTier::Haneman));
        assert_eq!(preview.certain_han, Some(2));
        assert_eq!(preview.possible_han, Some(4));

        type WaitSummary<'a> = (&'a str, Option<u32>, Option<u32>, Option<ScoreTier>);
        let waits_summary: Vec<WaitSummary<'_>> = preview
            .waits
            .iter()
            .map(|w| (w.tile.as_str(), w.base_points, w.max_points, w.max_tier))
            .collect();
        assert_eq!(
            waits_summary,
            vec![
                ("s2", Some(3900), Some(8000), Some(ScoreTier::Mangan)),
                ("s4", Some(2600), Some(7900), None),
                ("s5", Some(3900), Some(12000), Some(ScoreTier::Haneman)),
                ("s7", Some(2600), Some(7900), None),
                ("s8", Some(3900), Some(8000), Some(ScoreTier::Mangan)),
            ]
        );

        let certain_names: Vec<(&str, Option<u32>)> = preview
            .certain
            .iter()
            .map(|y| (y.name.as_str(), y.han))
            .collect();
        assert_eq!(certain_names, vec![("断幺九", Some(1)), ("ドラ", Some(1))]);
        assert_eq!(
            preview.possible,
            vec![
                HintYaku {
                    name: "立直".into(),
                    han: Some(1),
                    yakuman: None,
                    cond: Some(YakuCondition::Riichi),
                },
                HintYaku {
                    name: "門前清自摸和".into(),
                    han: Some(1),
                    yakuman: None,
                    cond: None,
                },
                HintYaku {
                    name: "平和".into(),
                    han: Some(1),
                    yakuman: None,
                    cond: Some(YakuCondition::Tiles {
                        tiles: vec!["s2".into(), "s5".into(), "s8".into()]
                    }),
                },
                HintYaku {
                    name: "赤ドラ".into(),
                    han: Some(1),
                    yakuman: None,
                    cond: Some(YakuCondition::Tiles {
                        tiles: vec!["s5".into()]
                    }),
                },
            ]
        );
    }

    #[test]
    fn row_4_and_5_drawn_1m_discards_and_riichi_preview_locking_1m() {
        let (concealed, drawn, melds, indicators) =
            parse_hand_with_draw(Mode::Yonma, "m234p456s3334567", "m1", &["p4"]);
        let discard_candidates: Vec<DiscardCandidate> = concealed
            .iter()
            .chain(std::iter::once(&drawn))
            .map(|(r, id)| DiscardCandidate {
                tile_ref: r.clone(),
                tile_id: *id,
                riichi_allowed: true,
            })
            .collect();

        let hint = compute_tenpai_hint(&TenpaiHintInput {
            mode: Mode::Yonma,
            round_wind: 0,
            seat_wind: 1,
            wall_remaining: 40,
            player_score: 25000,
            concealed: concealed.clone(),
            drawn: Some(drawn.clone()),
            melds,
            kita_count: 0,
            indicators,
            visible_outside_own: Vec::new(),
            own_river_kinds: Vec::new(),
            missed_agari: false,
            riichi_established: false,
            double_riichi: false,
            ippatsu_eligible: false,
            discard_candidates,
            rule: None,
        })
        .unwrap()
        .expect("hint");

        // Discardable tiles that keep tenpai: 4m (c2), 4s (c9), 7s (c12), and drawn 1m (d0)
        let discard_faces: Vec<String> = hint
            .discards
            .iter()
            .map(|r| {
                let id = concealed
                    .iter()
                    .chain(std::iter::once(&drawn))
                    .find(|(k, _)| k == r)
                    .unwrap()
                    .1;
                Face::from_physical(id).unwrap().normal().to_string()
            })
            .collect();
        assert_eq!(discard_faces, vec!["m4", "s4", "s7", "m1"]);

        // Discard 4s (c9) or 7s (c12) waits on 1m, 4m
        let p_4s = &hint.previews["c9"];
        let waits_4s: Vec<&str> = p_4s.waits.iter().map(|w| w.tile.as_str()).collect();
        assert_eq!(waits_4s, vec!["m1", "m4"]);

        // Row 5: Riichi declaration preview locking 1m (d0)
        let riichi_1m = &hint.riichi_previews["d0"];
        assert_eq!(riichi_1m.min_tier, None);
        assert_eq!(riichi_1m.max_tier, Some(ScoreTier::Haneman));
        assert_eq!(riichi_1m.certain_han, Some(3));
        assert_eq!(riichi_1m.possible_han, Some(3));
        let riichi_waits: Vec<(&str, Option<u32>, Option<u32>)> = riichi_1m
            .waits
            .iter()
            .map(|w| (w.tile.as_str(), w.base_points, w.max_points))
            .collect();
        assert_eq!(
            riichi_waits,
            vec![
                ("s2", Some(7700), Some(8000)),
                ("s4", Some(5200), Some(7900)),
                ("s5", Some(7700), Some(12000)),
                ("s7", Some(5200), Some(7900)),
                ("s8", Some(7700), Some(8000)),
            ]
        );
        assert_eq!(
            riichi_1m.certain,
            vec![
                HintYaku {
                    name: "立直".into(),
                    han: Some(1),
                    yakuman: None,
                    cond: Some(YakuCondition::Declared),
                },
                HintYaku {
                    name: "断幺九".into(),
                    han: Some(1),
                    yakuman: None,
                    cond: None,
                },
                HintYaku {
                    name: "ドラ".into(),
                    han: Some(1),
                    yakuman: None,
                    cond: None,
                },
            ]
        );
        assert_eq!(
            riichi_1m.possible,
            vec![
                HintYaku {
                    name: "門前清自摸和".into(),
                    han: Some(1),
                    yakuman: None,
                    cond: None,
                },
                HintYaku {
                    name: "平和".into(),
                    han: Some(1),
                    yakuman: None,
                    cond: Some(YakuCondition::Tiles {
                        tiles: vec!["s2".into(), "s5".into(), "s8".into()]
                    }),
                },
                HintYaku {
                    name: "赤ドラ".into(),
                    han: Some(1),
                    yakuman: None,
                    cond: Some(YakuCondition::Tiles {
                        tiles: vec!["s5".into()]
                    }),
                },
            ]
        );
    }

    #[test]
    fn row_6_seven_pairs_tanyao_single_wait_on_8s() {
        let req = base_req(Mode::Yonma, "m2244p6677s33558", &["z1"]);
        let preview = evaluate_preview(&req).unwrap().expect("tenpai");
        assert_eq!(preview.waits.len(), 1);
        assert_eq!(preview.waits[0].tile, "s8");
        assert_eq!(preview.waits[0].base_points, Some(3200));
        assert_eq!(preview.waits[0].base_tier, None);
        assert_eq!(preview.waits[0].max_points, Some(8000));
        assert_eq!(preview.waits[0].max_tier, Some(ScoreTier::Mangan));
        assert_eq!(preview.min_tier, None);
        assert_eq!(preview.max_tier, Some(ScoreTier::Mangan));
        assert_eq!(preview.certain_han, Some(3));
        assert_eq!(preview.possible_han, Some(2));
        let certain_names: Vec<(&str, Option<u32>)> = preview
            .certain
            .iter()
            .map(|y| (y.name.as_str(), y.han))
            .collect();
        assert_eq!(
            certain_names,
            vec![("七対子", Some(2)), ("断幺九", Some(1))]
        );
    }

    #[test]
    fn row_7_pure_nine_gates_yakuman_certain() {
        let req = base_req(Mode::Yonma, "m1112345678999", &["z1"]);
        let preview = evaluate_preview(&req).unwrap().expect("tenpai");
        assert_eq!(preview.waits.len(), 9);
        assert!(preview.waits.iter().all(|w| w.base_points == Some(32000)
            && w.base_tier == Some(ScoreTier::Yakuman)
            && w.max_points == Some(32000)
            && w.max_tier == Some(ScoreTier::Yakuman)));
        assert_eq!(preview.min_tier, Some(ScoreTier::Yakuman));
        assert_eq!(preview.max_tier, Some(ScoreTier::Yakuman));
        assert_eq!(preview.certain_han, None);
        assert_eq!(preview.possible_han, None);
        assert!(!preview.luck);
        assert!(preview.possible.is_empty());
        assert_eq!(
            preview.certain,
            vec![HintYaku {
                name: "純正九蓮宝燈".into(),
                han: None,
                yakuman: Some(1),
                cond: None,
            }]
        );
    }

    #[test]
    fn row_8_kokushi_13_sided_wait_yakuman_certain() {
        let req = base_req(Mode::Yonma, "m19p19s19z1234567", &["m2"]);
        let preview = evaluate_preview(&req).unwrap().expect("tenpai");
        assert_eq!(preview.waits.len(), 13);
        assert!(preview.waits.iter().all(|w| w.base_points == Some(32000)
            && w.base_tier == Some(ScoreTier::Yakuman)
            && w.max_points == Some(32000)
            && w.max_tier == Some(ScoreTier::Yakuman)));
        assert_eq!(preview.min_tier, Some(ScoreTier::Yakuman));
        assert_eq!(preview.max_tier, Some(ScoreTier::Yakuman));
        assert_eq!(preview.certain_han, None);
        assert_eq!(preview.possible_han, None);
        assert!(preview.possible.is_empty());
        assert_eq!(preview.certain[0].yakuman, Some(1));
    }

    #[test]
    fn edge_cases_open_yakuless_furiten_karaten_sanma_kita_dealer_and_established_riichi() {
        // 1. Open yakuless hand: Chi 123m, 45699p 23789s
        let mut open_req = base_req(Mode::Yonma, "p45699s23789,m123-", &["p4"]);
        open_req.can_riichi = false;
        let open_preview = evaluate_preview(&open_req).unwrap().expect("tenpai");
        assert!(
            open_preview
                .waits
                .iter()
                .all(|w| !w.ron && w.base_points.is_none() && w.max_points.is_none())
        );
        assert!(open_preview.certain.is_empty());
        assert!(open_preview.possible.is_empty());
        assert_eq!(open_preview.min_tier, None);
        assert_eq!(open_preview.max_tier, None);

        // 2. River furiten & temporary furiten: Ron disabled, base_points uses tsumo value
        let mut furiten_req = base_req(Mode::Yonma, "m334455p22345s34", &["p1"]);
        furiten_req.own_river_kinds = vec![19]; // 2s in own river
        let furiten_preview = evaluate_preview(&furiten_req).unwrap().unwrap();
        assert!(furiten_preview.furiten);
        assert!(furiten_preview.waits.iter().all(|w| !w.ron));
        // 2s dama tsumo is 6 han (tanyao+pinfu+iipeikou+menzen_tsumo+dora2) = 12000 Haneman
        assert_eq!(furiten_preview.waits[0].base_points, Some(12000));

        let mut temp_furiten_req = base_req(Mode::Yonma, "m334455p22345s34", &["p1"]);
        temp_furiten_req.missed_agari = true;
        let temp_furiten_preview = evaluate_preview(&temp_furiten_req).unwrap().unwrap();
        assert!(temp_furiten_preview.furiten);
        assert!(temp_furiten_preview.waits.iter().all(|w| !w.ron));

        // 3. Karaten: all copies of wait tile (8s) are visible
        let mut karaten_req = base_req(Mode::Yonma, "m2244p6677s33558", &["z1"]);
        // 8s is kind 25 (physical 100, 101, 102, 103); one is in hand, put the other 3 in visible_tiles
        for id in 100..104 {
            if !karaten_req.tiles.contains(&id) {
                karaten_req.visible_tiles.push(id);
            }
        }
        let karaten_preview = evaluate_preview(&karaten_req).unwrap().unwrap();
        assert!(karaten_preview.karaten);
        assert_eq!(karaten_preview.waits[0].left, 0);
        assert_eq!(karaten_preview.max_tier, Some(ScoreTier::Mangan));

        // 4. Sanma kita & dealer scoring
        let mut sanma_req = base_req(Mode::Sanma, "p22446688s22448", &["z1"]);
        sanma_req.seat_wind = 0; // Dealer
        sanma_req.kita_count = 2;
        let sanma_preview = evaluate_preview(&sanma_req).unwrap().unwrap();
        // Seven Pairs (2) + Tanyao (1) + Kita (2) = 5 han Mangan dealer Ron = 12000
        assert_eq!(sanma_preview.waits[0].base_points, Some(12000));
        assert!(
            sanma_preview
                .certain
                .iter()
                .any(|y| y.name == "抜きドラ" && y.han == Some(2))
        );

        // 5. Established riichi turn: discards & previews are empty, current is populated, luck tracks ippatsu_eligible
        let (concealed, drawn, melds, indicators) =
            parse_hand_with_draw(Mode::Yonma, "m334455p22345s34", "p9", &["p1"]);
        let riichi_hint = compute_tenpai_hint(&TenpaiHintInput {
            mode: Mode::Yonma,
            round_wind: 0,
            seat_wind: 1,
            wall_remaining: 30,
            player_score: 24000,
            concealed,
            drawn: Some(drawn.clone()),
            melds,
            kita_count: 0,
            indicators,
            visible_outside_own: Vec::new(),
            own_river_kinds: Vec::new(),
            missed_agari: false,
            riichi_established: true,
            double_riichi: false,
            ippatsu_eligible: false,
            discard_candidates: vec![DiscardCandidate {
                tile_ref: "d0".into(),
                tile_id: drawn.1,
                riichi_allowed: false,
            }],
            rule: None,
        })
        .unwrap()
        .expect("hint");
        assert!(riichi_hint.discards.is_empty());
        assert!(riichi_hint.previews.is_empty());
        let cur = riichi_hint.current.expect("current");
        assert!(
            cur.certain
                .iter()
                .any(|y| y.name == "立直" && y.cond.is_none())
        );
        assert!(!cur.luck);
    }

    #[test]
    fn mixed_yakuman_waits_split_certain_and_possible_and_respects_riichi_allowed() {
        // Shanpon wait on z4 (Daisuushii) and z5 (Shousuushii), open Pon of z1/z2/z3, pair z4z4 z5z5?
        // With z111 z222 z333 z44 + m22 -> open, waits on z4 (Daisuushii) or m2 (Shousuushii).
        let req = base_req(Mode::Yonma, "m22z44,z111-,z222-,z333-", &["p1"]);
        let preview = evaluate_preview(&req).unwrap().expect("tenpai");
        assert!(preview.certain.is_empty());
        assert!(preview.possible.iter().any(|y| y.name == "大四喜"));
        assert!(preview.possible.iter().any(|y| y.name == "小四喜"));

        // Visible red 5s (tid 88) removes aka uplift on s5 in row 3 hand.
        let mut req_seen_aka = base_req(Mode::Yonma, "m234p456s3334567", &["p4"]);
        req_seen_aka.visible_tiles.push(88);
        let seen_preview = evaluate_preview(&req_seen_aka).unwrap().expect("tenpai");
        assert_eq!(seen_preview.max_tier, Some(ScoreTier::Mangan));
        assert!(!seen_preview.possible.iter().any(|y| y.name == "赤ドラ"));

        // Candidate with riichi_allowed = false must not report Riichi as possible.
        let (concealed, drawn, melds, indicators) =
            parse_hand_with_draw(Mode::Yonma, "m334455p22345s34", "p9", &["p1"]);
        let hint = compute_tenpai_hint(&TenpaiHintInput {
            mode: Mode::Yonma,
            round_wind: 0,
            seat_wind: 1,
            wall_remaining: 40,
            player_score: 25000,
            concealed,
            drawn: Some(drawn.clone()),
            melds,
            kita_count: 0,
            indicators,
            visible_outside_own: Vec::new(),
            own_river_kinds: Vec::new(),
            missed_agari: false,
            riichi_established: false,
            double_riichi: false,
            ippatsu_eligible: false,
            discard_candidates: vec![DiscardCandidate {
                tile_ref: "d0".into(),
                tile_id: drawn.1,
                riichi_allowed: false,
            }],
            rule: None,
        })
        .unwrap()
        .expect("hint");
        assert!(
            !hint.previews["d0"]
                .possible
                .iter()
                .any(|y| y.name == "立直")
        );
    }

    #[test]
    fn furiten_certain_includes_tsumo_and_custom_rule_honors_kiriage_and_riichi_draws() {
        // Furiten closed tenpai (no non-tsumo yaku): Menzen Tsumo must appear in `certain`
        // because ron is impossible while furiten.
        let mut req_furiten = base_req(Mode::Yonma, "m12345p23499s678", &["z7"]);
        req_furiten.missed_agari = true;
        let preview = evaluate_preview(&req_furiten).unwrap().expect("tenpai");
        assert!(
            preview.certain.iter().any(|y| y.name == "門前清自摸和"),
            "furiten closed tenpai must list Menzen Tsumo in certain, got {:?}",
            preview.certain
        );

        // Custom GameRule with kiriage_mangan=true promotes 4 han 30 fu to Mangan.
        // m234 p234 s678 p88 + s34 (waits 2s/5s); indicator p7 -> 2 dora on p88.
        // On 2s ron: Tanyao(1) + Pinfu(1) + Dora(2) = 4 han 30 fu (7700 vs 8000 Mangan).
        let mut req_kiriage = base_req(Mode::Yonma, "m234p23488s34678", &["p7"]);
        req_kiriage.rule = Some(GameRule {
            kiriage_mangan: false,
            ..GameRule::default_tenhou()
        });
        let p_no_kiriage = evaluate_preview(&req_kiriage).unwrap().expect("tenpai");
        assert_eq!(p_no_kiriage.min_tier, None);

        req_kiriage.rule = Some(GameRule::default_mleague());
        let p_kiriage = evaluate_preview(&req_kiriage).unwrap().expect("tenpai");
        assert_eq!(p_kiriage.min_tier, Some(ScoreTier::Mangan));

        // Custom GameRule with allow_riichi_without_next_draw=true allows riichi with wall_remaining < 4.
        let (concealed, drawn, melds, indicators) =
            parse_hand_with_draw(Mode::Yonma, "m334455p22345s34", "p9", &["p1"]);
        let hint_allow = compute_tenpai_hint(&TenpaiHintInput {
            mode: Mode::Yonma,
            round_wind: 0,
            seat_wind: 1,
            wall_remaining: 2,
            player_score: 25000,
            concealed: concealed.clone(),
            drawn: Some(drawn.clone()),
            melds: melds.clone(),
            kita_count: 0,
            indicators: indicators.clone(),
            visible_outside_own: Vec::new(),
            own_river_kinds: Vec::new(),
            missed_agari: false,
            riichi_established: false,
            double_riichi: false,
            ippatsu_eligible: false,
            discard_candidates: vec![DiscardCandidate {
                tile_ref: "d0".into(),
                tile_id: drawn.1,
                riichi_allowed: true,
            }],
            rule: Some(GameRule {
                allow_riichi_without_next_draw: true,
                ..GameRule::default_tenhou()
            }),
        })
        .unwrap()
        .expect("hint");
        assert!(
            hint_allow.previews["d0"]
                .possible
                .iter()
                .any(|y| y.name == "立直")
        );
    }
}
