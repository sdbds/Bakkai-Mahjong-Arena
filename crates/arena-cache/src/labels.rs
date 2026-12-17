//! Ground-truth Mahjong decision & opponent hand/wait/yaku/fu label types.
use crate::{
    features::DefenseFeatures,
    observation::{DecisionPhase, MeldKind, PublicEvent, PublicObservation, RiichiState},
    schema::{CacheError, CandidateKey, Result, TileFace, digest},
};
use arena_rules::{
    analysis::{AnalysisInput, analyze},
    notation::MeldKind as NativeMeld,
    reader_teacher::{ReaderInput, ReaderLabels, ReaderMeld, ReaderRuleProfile, generate},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Train,
    Dev,
    Calibration,
    Test,
}

impl Split {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Dev => "dev",
            Self::Calibration => "calibration",
            Self::Test => "test",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainingRow {
    pub observation: PublicObservation,
    pub features: DefenseFeatures,
    pub cheap: Option<CheapLabels>,
    pub ron: Option<RonLabels>,
    pub group: String,
    pub split: Split,
    pub inclusion_probability: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionKey {
    pub replay_digest: String,
    pub gameplay_group_id: String,
    pub hand_id: String,
    pub input_index: usize,
    pub event_sequence: usize,
    pub viewer_seat: usize,
    pub decision_id: String,
    pub revision: u32,
    pub public_prefix_hash: String,
}

impl DecisionKey {
    pub fn id(&self) -> Result<String> {
        digest(self)
    }
    pub fn validate(&self) -> Result<()> {
        if self.viewer_seat >= 4
            || self.hand_id.is_empty()
            || self.decision_id.is_empty()
            || [
                &self.replay_digest,
                &self.gameplay_group_id,
                &self.public_prefix_hash,
            ]
            .iter()
            .any(|s| s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err(CacheError("invalid defense decision identity".into()));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheapLabels {
    pub key: DecisionKey,
    pub counts: Option<Vec<Vec<u8>>>,
    pub waits: Option<Vec<Vec<bool>>>,
    pub tenpai: Option<[bool; 3]>,
    pub count_valid: [bool; 3],
    pub wait_valid: [bool; 3],
    pub tenpai_valid: [bool; 3],
    pub invalid_reason: Option<String>,
    pub label_hash: String,
}

impl CheapLabels {
    pub fn invalid(key: DecisionKey, reason: String) -> Self {
        Self {
            key,
            counts: None,
            waits: None,
            tenpai: None,
            count_valid: [false; 3],
            wait_valid: [false; 3],
            tenpai_valid: [false; 3],
            invalid_reason: Some(reason),
            label_hash: String::new(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.key.validate()?;
        if let (Some(counts), Some(waits), Some(tenpai)) = (&self.counts, &self.waits, self.tenpai)
        {
            if counts.len() != 3
                || waits.len() != 3
                || counts
                    .iter()
                    .any(|c| c.len() != 34 || c.iter().any(|&n| n > 4))
                || waits.iter().any(|w| w.len() != 34)
                || (0..3).any(|j| tenpai[j] != waits[j].iter().any(|&w| w))
                || self.count_valid != [true; 3]
                || self.wait_valid != [true; 3]
                || self.tenpai_valid != [true; 3]
                || self.invalid_reason.is_some()
            {
                return Err(CacheError("inconsistent cheap label validity".into()));
            }
        } else if self.counts.is_some()
            || self.waits.is_some()
            || self.tenpai.is_some()
            || self
                .count_valid
                .iter()
                .chain(&self.wait_valid)
                .chain(&self.tenpai_valid)
                .any(|&v| v)
            || self.invalid_reason.as_ref().is_none_or(|s| s.is_empty())
        {
            return Err(CacheError(
                "missing cheap label is not a negative label".into(),
            ));
        }
        Ok(())
    }
}

pub fn cheap_labels(
    key: DecisionKey,
    frame: &Value,
    initial_dealer: usize,
    slots: [u8; 3],
) -> Result<CheapLabels> {
    key.validate()?;
    if initial_dealer >= 4
        || frame["mode"] != "yonma"
        || frame["revision"].as_u64() != Some(u64::from(key.revision))
    {
        return Err(CacheError("private label cut binding mismatch".into()));
    }
    let players = frame["players"]
        .as_array()
        .filter(|p| p.len() == 4)
        .ok_or_else(|| CacheError("private players missing".into()))?;
    let mut counts = Vec::new();
    let mut waits = Vec::new();
    let mut tenpai = [false; 3];
    for j in 0..3 {
        let projected = (key.viewer_seat + j + 1) % 4;
        let raw = (projected + 4 - initial_dealer) % 4;
        let p = &players[raw];
        if p["seat"].as_u64() != Some(raw as u64) || !p["drawnId"].is_null() {
            return Err(CacheError("opponent is not in stable 3g+1 phase".into()));
        }
        let tiles = physical_ids(&p["concealedIds"])?;
        if tiles.len() != usize::from(slots[j]) || tiles.len() % 3 != 1 {
            return Err(CacheError("private/public concealed slot mismatch".into()));
        }
        let mut meld_tiles = Vec::new();
        for meld in p["melds"]
            .as_array()
            .ok_or_else(|| CacheError("private melds missing".into()))?
        {
            meld_tiles.extend(physical_ids(&meld["tileIds"])?);
        }
        let analysis = analyze(&AnalysisInput {
            mode: "yonma".into(),
            tiles: tiles.clone(),
            meld_tiles,
            visible_tiles: vec![],
        })
        .map_err(|e| CacheError(e.into()))?;
        let mut c = vec![0; 34];
        for t in tiles {
            c[usize::from(t / 4)] += 1;
        }
        let mut w = vec![false; 34];
        for t in analysis.waits {
            w[usize::from(t)] = true;
        }
        tenpai[j] = w.iter().any(|&v| v);
        counts.push(c);
        waits.push(w);
    }
    let label_hash = digest(&(&key, &counts, &waits, &tenpai))?;
    let out = CheapLabels {
        key,
        counts: Some(counts),
        waits: Some(waits),
        tenpai: Some(tenpai),
        count_valid: [true; 3],
        wait_valid: [true; 3],
        tenpai_valid: [true; 3],
        invalid_reason: None,
        label_hash,
    };
    out.validate()?;
    Ok(out)
}

fn physical_ids(value: &Value) -> Result<Vec<u8>> {
    value
        .as_array()
        .ok_or_else(|| CacheError("physical tile array missing".into()))?
        .iter()
        .map(|v| {
            v.as_u64()
                .filter(|&n| n < 136)
                .map(|n| n as u8)
                .ok_or_else(|| CacheError("invalid physical tile".into()))
        })
        .collect()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RonCandidateLabel {
    pub action_key: CandidateKey,
    pub eligible: Option<[bool; 3]>,
    pub valid: [bool; 3],
    pub joint_mask: Option<u8>,
    pub joint_valid: bool,
    pub transition: Option<String>,
    pub invalid_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RonLabels {
    pub key: DecisionKey,
    pub candidates: Vec<RonCandidateLabel>,
    pub inclusion_probability: f64,
    pub teacher_version: String,
    pub label_hash: String,
}

impl RonLabels {
    pub fn complete_for(&self, keys: &[CandidateKey]) -> Result<bool> {
        self.key.validate()?;
        if !self.inclusion_probability.is_finite()
            || self.inclusion_probability <= 0.
            || self.inclusion_probability > 1.
        {
            return Err(CacheError("invalid inclusion probability".into()));
        }
        let wanted: std::collections::BTreeSet<_> = keys.iter().copied().collect();
        let actual: std::collections::BTreeSet<_> =
            self.candidates.iter().map(|a| a.action_key).collect();
        if actual.len() != self.candidates.len() || actual != wanted {
            return Err(CacheError("ron candidate coverage mismatch".into()));
        }
        let mut complete = !self.candidates.is_empty();
        for c in &self.candidates {
            match c.eligible {
                Some(values)
                    if c.valid == [true; 3] && c.joint_valid && c.invalid_reason.is_none() =>
                {
                    let mask = values
                        .iter()
                        .enumerate()
                        .fold(0u8, |m, (j, &b)| m | ((b as u8) << j));
                    if c.joint_mask != Some(mask) || c.transition.is_none() {
                        return Err(CacheError("ron joint validity mismatch".into()));
                    }
                }
                None if c.valid == [false; 3]
                    && !c.joint_valid
                    && c.joint_mask.is_none()
                    && c.invalid_reason.as_ref().is_some_and(|s| !s.is_empty()) =>
                {
                    complete = false
                }
                _ => {
                    return Err(CacheError(
                        "missing ron query is not a negative label".into(),
                    ));
                }
            }
        }
        Ok(complete)
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReaderContext {
    pub schema: String,
    pub opponents: Vec<OpponentContext>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpponentContext {
    pub concealed: Vec<TileFace>,
    pub source_state_event_id: u64,
    pub db_shanten: Option<i8>,
    pub native_shanten: Option<i8>,
    pub furiten: Option<FuritenContext>,
    #[serde(default)]
    pub score_reference: Vec<Value>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FuritenContext {
    pub furiten: bool,
    pub discard: bool,
    pub temporary: bool,
    pub reach: bool,
    pub reached: bool,
}

pub fn generate_opponents(context: &ReaderContext, row: &TrainingRow) -> Result<Vec<ReaderLabels>> {
    let error = |text: &str| CacheError(format!("reader context: {text}"));
    if context.schema != "defense-reader-context-v1" || context.opponents.len() != 3 {
        return Err(error("unsupported schema or opponent count"));
    }
    let observation = &row.observation;
    let rule_profile = match observation.rule_binding.deployment_domain.as_str() {
        crate::mleague::MLEAGUE_DOMAIN => ReaderRuleProfile::MLeague,
        crate::mjai_export::STANDARD_YONMA_DOMAIN => ReaderRuleProfile::Standard,
        _ => return Err(error("unsupported reader rule domain")),
    };
    let cheap = row
        .cheap
        .as_ref()
        .ok_or_else(|| error("missing private hand labels"))?;
    cheap.validate()?;
    let counts = cheap
        .counts
        .as_ref()
        .ok_or_else(|| error("missing private counts"))?;
    let waits = cheap
        .waits
        .as_ref()
        .ok_or_else(|| error("missing native waits"))?;
    let mut all = Vec::with_capacity(3);
    let face = |tile: &TileFace| u8::from(*tile);
    let pending_kan_decl = observation.pending_kan_declaration();
    let pending_kan_new = observation.pending_kan_new_faces()?;
    for (j, source) in context.opponents.iter().enumerate() {
        let seat = j + 1;
        let public = &observation.seats[seat];
        let mut actual_counts = [0u16; 34];
        for tile in &source.concealed {
            let idx = tile.tile_type().index();
            actual_counts[idx] = actual_counts[idx].saturating_add(1);
            if actual_counts[idx] > 4 {
                return Err(error("opponent concealed tile count exceeds 4"));
            }
        }
        let actual_counts_u8: Vec<u8> = actual_counts.iter().map(|&c| c as u8).collect();
        let source_shanten = match rule_profile {
            ReaderRuleProfile::MLeague => source.db_shanten,
            ReaderRuleProfile::Standard | ReaderRuleProfile::StandardSanma => source.native_shanten,
        };
        if actual_counts_u8 != counts[j]
            || source.source_state_event_id == 0
            || !source_shanten.is_some_and(|shanten| (0..=8).contains(&shanten))
        {
            return Err(error(
                "concealed red faces/counts or source identity mismatch",
            ));
        }
        let riichi = public.riichi != RiichiState::None;
        let mut discarded = false;
        let mut interrupted = false;
        let mut double_riichi = false;
        for event in &observation.events {
            match event {
                PublicEvent::Meld { .. } | PublicEvent::KanDeclared { .. } => interrupted = true,
                PublicEvent::Discard {
                    actor,
                    declares_riichi,
                    ..
                } if actor.index() == seat => {
                    if *declares_riichi {
                        double_riichi = riichi && !discarded && !interrupted;
                        break;
                    }
                    discarded = true;
                }
                _ => (),
            }
        }
        let ron_blocked = source.furiten.as_ref().map(|flags| flags.furiten);
        if let Some(flags) = &source.furiten {
            let river_furiten = public
                .discards
                .iter()
                .any(|d| waits[j][d.face.tile_type().index()]);
            if flags.furiten != (flags.discard || flags.temporary || flags.reach)
                || flags.discard != river_furiten
                || flags.reached != riichi
                || (flags.reach && !riichi)
            {
                return Err(error(
                    "verified furiten/reach state contradicts the public cut",
                ));
            }
        }
        let mut unavailable: Vec<u8> = observation
            .seats
            .iter()
            .enumerate()
            .flat_map(|(i, s)| {
                s.discards
                    .iter()
                    .filter(|d| !d.claimed)
                    .map(|d| face(&d.face))
                    .chain(
                        s.melds
                            .iter()
                            .filter(move |_| i != seat)
                            .flat_map(|m| m.tiles.iter().map(face)),
                    )
            })
            .collect();
        if let Some((kan_s, extra_faces)) = &pending_kan_new
            && *kan_s != seat
        {
            unavailable.extend(extra_faces.iter().map(face));
        }
        let active_ron_face = if observation.phase == DecisionPhase::CallResponse {
            observation
                .events
                .iter()
                .rev()
                .find(|ev| {
                    !matches!(
                        ev,
                        PublicEvent::Dora { .. }
                            | PublicEvent::RiichiDeclared { .. }
                            | PublicEvent::RiichiEstablished { .. }
                    )
                })
                .and_then(|ev| match ev {
                    PublicEvent::Discard { actor, face: f, .. } if actor.index() != seat => {
                        Some(face(f))
                    }
                    PublicEvent::KanDeclared { actor, meld }
                        if actor.index() != seat && meld.kind == MeldKind::AddedKan =>
                    {
                        pending_kan_new
                            .as_ref()
                            .and_then(|(ks, ef)| {
                                (*ks == actor.index())
                                    .then(|| ef.first().map(face))
                                    .flatten()
                            })
                            .or_else(|| meld.tiles.last().map(face))
                    }
                    PublicEvent::KanDeclared { actor, meld }
                        if actor.index() != seat && meld.kind == MeldKind::ClosedKan =>
                    {
                        let is_kokushi_tenpai = public.melds.is_empty()
                            && source.concealed.len() == 13
                            && source.concealed.iter().all(|t| {
                                let k = t.tile_type().index();
                                k >= 27 || k % 9 == 0 || k % 9 == 8
                            })
                            && actual_counts.iter().filter(|&&c| c > 0).count() >= 12;
                        if is_kokushi_tenpai {
                            meld.tiles.first().map(face)
                        } else {
                            None
                        }
                    }
                    _ => None,
                })
        } else {
            None
        };
        let mut melds: Vec<ReaderMeld> = public
            .melds
            .iter()
            .map(|m| ReaderMeld {
                kind: match m.kind {
                    MeldKind::Chi => NativeMeld::Chi,
                    MeldKind::Pon => NativeMeld::Pon,
                    MeldKind::OpenKan => NativeMeld::KanOpen,
                    MeldKind::ClosedKan => NativeMeld::KanClosed,
                    MeldKind::AddedKan => NativeMeld::KanAdded,
                },
                faces: m.tiles.iter().map(face).collect(),
            })
            .collect();
        if let Some((kan_actor, kan_meld)) = pending_kan_decl
            && kan_actor.index() == seat
        {
            match kan_meld.kind {
                MeldKind::ClosedKan if source.concealed.len() + melds.len() * 3 == 10 => {
                    melds.push(ReaderMeld {
                        kind: NativeMeld::KanClosed,
                        faces: kan_meld.tiles.iter().map(face).collect(),
                    });
                }
                MeldKind::AddedKan => {
                    if let Some(target_t) = kan_meld.tiles.first().map(|f| f.tile_type().index())
                        && let Some(pon) = melds.iter_mut().find(|m| {
                            m.kind == NativeMeld::Pon
                                && m.faces
                                    .first()
                                    .and_then(|&f| TileFace::new(f).ok())
                                    .is_some_and(|tf| tf.tile_type().index() == target_t)
                        })
                    {
                        pon.kind = NativeMeld::KanAdded;
                        pon.faces = kan_meld.tiles.iter().map(face).collect();
                    }
                }
                _ => {}
            }
        }
        let input = ReaderInput {
            rule_profile,
            concealed: source.concealed.iter().map(face).collect(),
            melds,
            indicators: observation.dora_indicators.iter().map(face).collect(),
            unavailable,
            river: public.discards.iter().map(|d| face(&d.face)).collect(),
            player_wind: public.wind.index() as u8,
            round_wind: observation.round_wind.index() as u8,
            riichi,
            double_riichi,
            ron_blocked,
            active_ron_face,
            kita_count: 0,
            is_kita_ron_window: false,
            is_ankan_ron_window: false,
            viewer_ron_face37_mask: 0,
        };
        let labels = generate(&input).map_err(error)?;
        if rule_profile == ReaderRuleProfile::Standard
            && source.native_shanten != Some(labels.shanten as i8)
        {
            return Err(error("native replay shanten differs from reader teacher"));
        }
        if labels.waits != waits[j] {
            return Err(error(
                "red-preserving native waits differ from count-only waits",
            ));
        }
        if labels.waits.iter().any(|&w| w) && source.furiten.is_none() {
            return Err(error(
                "missing verified pre-response furiten state for a waiting hand",
            ));
        }
        all.push(labels);
    }
    Ok(all)
}

pub fn tensors(context: &ReaderContext, row: &TrainingRow) -> Result<Value> {
    let all: Vec<Value> = generate_opponents(context, row)?
        .into_iter()
        .map(|labels| {
            serde_json::to_value(labels).map_err(|e| CacheError(format!("reader context: {e}")))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut arrays = serde_json::Map::new();
    arrays.insert(
        "shanten_target".into(),
        json!({"shape": [3], "data": all.iter().map(|r| &r["shanten"]).collect::<Vec<_>>()}),
    );
    arrays.insert(
        "shanten_valid".into(),
        json!({"shape": [3], "data": all.iter().map(|r| &r["shanten_valid"]).collect::<Vec<_>>()}),
    );
    for task in ["base_win", "yaku", "shape", "han", "yakuman", "fu"] {
        let shape = match task {
            "yaku" => vec![3, 37, 2, 35],
            "shape" => vec![3, 37, 7],
            _ => vec![3, 37, 2],
        };
        for suffix in ["target", "valid"] {
            let key = format!("{task}_{suffix}");
            let mut data = Vec::new();
            for r in &all {
                let arr = r[&key]
                    .as_array()
                    .ok_or_else(|| CacheError(format!("missing label array {key}")))?;
                data.extend(arr.iter());
            }
            arrays.insert(key, json!({"shape": shape, "data": data}));
        }
    }
    Ok(Value::Object(arrays))
}
