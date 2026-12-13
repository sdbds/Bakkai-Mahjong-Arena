//! M-League & standard MJAI decision record converter (`defense-mleague-export-v2`).
use crate::{
    features::{DefenseFeatures, build_features},
    labels::{
        CheapLabels, DecisionKey, ReaderContext, RonCandidateLabel, RonLabels, Split, TrainingRow,
        generate_opponents, tensors,
    },
    mjai_export::{NATIVE_LABEL_SOURCE, STANDARD_YONMA_DOMAIN},
    observation::{DecisionPhase, PublicObservation},
    schema::*,
};
use arena_rules::{
    analysis::{AnalysisInput, analyze},
    reader_teacher::ReaderLabels,
};
use flate2::read::MultiGzDecoder;
use serde::Deserialize;
use serde_json::Value;
use std::{
    fmt,
    fs::File,
    io::{BufRead, BufReader, Lines},
    path::Path,
    sync::OnceLock,
};

pub const EXPORT_SCHEMA: &str = "defense-mleague-export-v2";
pub const LABEL_SOURCE: &str = "mleague-duckdb-agari-matrix-v1";
pub const MLEAGUE_DOMAIN: &str = "mleague.public.yonma";

#[derive(Deserialize)]
#[serde(untagged)]
enum RecordId {
    Number(u64),
    Text(String),
}
impl fmt::Display for RecordId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Number(n) => n.fmt(f),
            Self::Text(t) => t.fmt(f),
        }
    }
}
fn certain() -> f64 {
    1.
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    game_id: RecordId,
    kyoku_id: RecordId,
    event_id: u64,
    split: String,
    viewer_seat: usize,
    event_sequence: usize,
    #[serde(default = "certain")]
    inclusion_probability: f64,
    #[serde(default)]
    selected: Option<CandidateKey>,
    observation: Value,
    labels: RecordLabels,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordLabels {
    counts: Vec<Vec<u8>>,
    db_waits: Vec<Vec<bool>>,
    opponent_melds: Vec<Vec<Vec<TileFace>>>,
    #[serde(default)]
    ron: Vec<RonEntry>,
    source: String,
    #[serde(default)]
    reader_context: Option<ReaderContext>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RonEntry {
    face: TileFace,
    declares_riichi: bool,
    eligible: [bool; 3],
}

pub struct Converted {
    pub row: TrainingRow,
    pub selected: CandidateKey,
    pub db_wait_agrees: [bool; 3],
}

pub fn binding() -> Result<RuleBinding> {
    RuleBinding::native(RISK_CONTRACT, MLEAGUE_DOMAIN)
}

fn err(e: impl std::fmt::Display) -> CacheError {
    CacheError(e.to_string())
}

fn hex_digest(text: &str) -> String {
    sha256(text.as_bytes())
}

fn native_waits(counts: &[u8], melds: &[Vec<TileFace>]) -> Result<Vec<bool>> {
    let mut next = [0u8; 34];
    let mut id = |kind: usize| -> Result<u8> {
        let k = next[kind];
        if k >= 4 {
            return Err(CacheError("opponent owns more than four copies".into()));
        }
        next[kind] += 1;
        Ok((kind * 4) as u8 + k)
    };
    let mut tiles = Vec::new();
    for (kind, &n) in counts.iter().enumerate() {
        for _ in 0..n {
            tiles.push(id(kind)?);
        }
    }
    let mut meld_tiles = Vec::new();
    for meld in melds {
        for face in meld {
            meld_tiles.push(id(face.tile_type().index())?);
        }
    }
    let analysis = analyze(&AnalysisInput {
        mode: "yonma".into(),
        tiles,
        meld_tiles,
        visible_tiles: vec![],
    })
    .map_err(err)?;
    let mut waits = vec![false; 34];
    for t in analysis.waits {
        waits[usize::from(t)] = true;
    }
    Ok(waits)
}

pub fn standard_binding() -> Result<RuleBinding> {
    RuleBinding::native(RISK_CONTRACT, STANDARD_YONMA_DOMAIN)
}

pub fn convert(line: &str, binding: &RuleBinding, window: usize) -> Result<Converted> {
    let record: Record = serde_json::from_str(line).map_err(err)?;
    convert_record(record, binding, window)
}

fn convert_reader_record(
    mut record: Record,
    binding: &RuleBinding,
    window: usize,
) -> Result<(Converted, Value)> {
    if record.labels.source != LABEL_SOURCE && record.labels.source != NATIVE_LABEL_SOURCE {
        return Err(CacheError(
            "reader context requires a supported real source".into(),
        ));
    }
    let context = record.labels.reader_context.take().ok_or_else(|| {
        CacheError("missing reader context; re-export the selected games with --reader-v2".into())
    })?;
    let converted = convert_record(record, binding, window)?;
    let labels = tensors(&context, &converted.row)?;
    Ok((converted, labels))
}

fn convert_reader_record_raw(
    mut record: Record,
    binding: &RuleBinding,
    window: usize,
    build_v5_features: bool,
) -> Result<(Converted, Vec<ReaderLabels>)> {
    if record.labels.source != LABEL_SOURCE && record.labels.source != NATIVE_LABEL_SOURCE {
        return Err(CacheError(
            "reader context requires a supported real source".into(),
        ));
    }
    let context = record.labels.reader_context.take().ok_or_else(|| {
        CacheError("missing reader context; re-export the selected games with --reader-v2".into())
    })?;
    let converted = convert_record_inner(record, binding, window, build_v5_features)?;
    let labels = generate_opponents(&context, &converted.row)?;
    Ok((converted, labels))
}

pub fn convert_reader(
    line: &str,
    binding: &RuleBinding,
    window: usize,
) -> Result<(Converted, Value)> {
    let record: Record = serde_json::from_str(line).map_err(err)?;
    convert_reader_record(record, binding, window)
}

pub fn convert_reader_value(
    value: Value,
    binding: &RuleBinding,
    window: usize,
) -> Result<(Converted, Value)> {
    let record: Record = serde_json::from_value(value).map_err(err)?;
    convert_reader_record(record, binding, window)
}

pub fn convert_reader_value_raw(
    value: Value,
    binding: &RuleBinding,
    window: usize,
) -> Result<(Converted, Vec<ReaderLabels>)> {
    let record: Record = serde_json::from_value(value).map_err(err)?;
    convert_reader_record_raw(record, binding, window, true)
}

pub fn convert_reader_value_raw_v6(
    value: Value,
    binding: &RuleBinding,
    window: usize,
) -> Result<(Converted, Vec<ReaderLabels>)> {
    let record: Record = serde_json::from_value(value).map_err(err)?;
    convert_reader_record_raw(record, binding, window, false)
}

pub fn convert_reader_line_raw_v6(
    line: &str,
    binding: &RuleBinding,
    window: usize,
) -> Result<(Converted, Vec<ReaderLabels>)> {
    let record: Record = serde_json::from_str(line).map_err(err)?;
    convert_reader_record_raw(record, binding, window, false)
}

fn convert_record(record: Record, binding: &RuleBinding, window: usize) -> Result<Converted> {
    convert_record_inner(record, binding, window, true)
}

fn convert_record_inner(
    record: Record,
    binding: &RuleBinding,
    window: usize,
    build_v5_features: bool,
) -> Result<Converted> {
    static STANDARD: OnceLock<std::result::Result<RuleBinding, CacheError>> = OnceLock::new();
    let (binding, prefix) = match record.labels.source.as_str() {
        LABEL_SOURCE => (binding, "mleague"),
        NATIVE_LABEL_SOURCE => (
            STANDARD
                .get_or_init(standard_binding)
                .as_ref()
                .map_err(Clone::clone)?,
            "standard",
        ),
        _ => return Err(CacheError("unsupported record label source".into())),
    };
    let inclusion = record.inclusion_probability;
    if !(inclusion > 0. && inclusion <= 1.) {
        return Err(CacheError("invalid record inclusion probability".into()));
    }
    if record.viewer_seat >= 4
        || record.labels.counts.len() != 3
        || record.labels.db_waits.len() != 3
        || record.labels.opponent_melds.len() != 3
    {
        return Err(CacheError("unsupported M-League record".into()));
    }
    let split = match record.split.as_str() {
        "train" => Split::Train,
        "dev" => Split::Dev,
        "calibration" => Split::Calibration,
        "test" => Split::Test,
        _ => return Err(CacheError("unknown M-League split".into())),
    };
    let mut observation = record.observation;
    observation
        .as_object_mut()
        .ok_or_else(|| CacheError("observation must be an object".into()))?
        .insert(
            "rule_binding".into(),
            serde_json::to_value(binding).map_err(err)?,
        );
    let raw_observation: PublicObservation = serde_json::from_value(observation).map_err(err)?;
    let public = raw_observation.validate()?;
    let observation = public.public().clone();
    let is_call_window = observation.phase == DecisionPhase::CallResponse;
    let selected = if is_call_window {
        record.selected.unwrap_or(CandidateKey {
            face: TileFace::new(0)?,
            declares_riichi: false,
        })
    } else {
        let sel = record
            .selected
            .ok_or_else(|| CacheError("missing selected discard key".into()))?;
        if !observation.candidates.contains(&sel) {
            return Err(CacheError("recorded discard is not a candidate".into()));
        }
        sel
    };
    let features = if build_v5_features {
        build_features(&public, window)?.lean()
    } else {
        DefenseFeatures {
            flat: Vec::new(),
            prefix_summary: Vec::new(),
            events: Vec::new(),
            candidates: observation.candidates.clone(),
            feature_hash: digest(&(&observation, window))?,
            window,
        }
    };

    let game = hex_digest(&format!("{prefix}-game:{}", record.game_id));
    let key = DecisionKey {
        replay_digest: game.clone(),
        gameplay_group_id: game.clone(),
        hand_id: format!("{prefix}-kyoku:{}", record.kyoku_id),
        input_index: record.event_id as usize,
        event_sequence: record.event_sequence,
        viewer_seat: record.viewer_seat,
        decision_id: if is_call_window {
            format!(
                "{prefix}:{}:{}:call:{}",
                record.game_id, record.event_id, record.viewer_seat
            )
        } else {
            format!("{prefix}:{}:{}", record.game_id, record.event_id)
        },
        revision: 0,
        public_prefix_hash: digest(&observation.events)?,
    };

    let mut waits = Vec::with_capacity(3);
    let mut tenpai = [false; 3];
    let mut db_wait_agrees = [false; 3];
    for j in 0..3 {
        let counts = &record.labels.counts[j];
        if counts.len() != 34 || record.labels.db_waits[j].len() != 34 {
            return Err(CacheError("label width mismatch".into()));
        }
        let public_melds = &observation.seats[j + 1].melds;
        let melds = &record.labels.opponent_melds[j];
        if melds.len() != public_melds.len()
            || melds.iter().zip(public_melds).any(|(a, b)| *a != b.tiles)
        {
            return Err(CacheError("private/public meld mismatch".into()));
        }
        let w = native_waits(counts, melds)?;
        tenpai[j] = w.iter().any(|&v| v);
        db_wait_agrees[j] = w == record.labels.db_waits[j];
        waits.push(w);
    }
    let counts = record.labels.counts;
    let label_hash = digest(&(&key, &counts, &waits, &tenpai))?;
    let cheap = CheapLabels {
        key: key.clone(),
        counts: Some(counts),
        waits: Some(waits),
        tenpai: Some(tenpai),
        count_valid: [true; 3],
        wait_valid: [true; 3],
        tenpai_valid: [true; 3],
        invalid_reason: None,
        label_hash,
    };
    cheap.validate()?;

    let ron = if is_call_window {
        None
    } else {
        let source = record.labels.source.clone();
        let candidates = record
            .labels
            .ron
            .into_iter()
            .map(|r| RonCandidateLabel {
                action_key: CandidateKey {
                    face: r.face,
                    declares_riichi: r.declares_riichi,
                },
                eligible: Some(r.eligible),
                valid: [true; 3],
                joint_mask: Some(
                    r.eligible
                        .iter()
                        .enumerate()
                        .fold(0u8, |m, (j, &b)| m | ((b as u8) << j)),
                ),
                joint_valid: true,
                transition: Some(source.clone()),
                invalid_reason: None,
            })
            .collect::<Vec<_>>();
        let ron = RonLabels {
            label_hash: digest(&(&key, &candidates))?,
            key,
            candidates,
            inclusion_probability: inclusion,
            teacher_version: source,
        };
        if !ron.complete_for(&observation.candidates)? {
            return Err(CacheError("incomplete M-League ron labels".into()));
        }
        Some(ron)
    };
    Ok(Converted {
        row: TrainingRow {
            observation,
            features,
            cheap: Some(cheap),
            ron,
            group: game,
            split,
            inclusion_probability: inclusion,
        },
        selected,
        db_wait_agrees,
    })
}

pub struct RecordReader {
    lines: Lines<BufReader<MultiGzDecoder<File>>>,
}
impl RecordReader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(err)?;
        Ok(Self {
            lines: BufReader::with_capacity(1 << 20, MultiGzDecoder::new(file)).lines(),
        })
    }
}
impl Iterator for RecordReader {
    type Item = Result<String>;
    fn next(&mut self) -> Option<Self::Item> {
        self.lines.next().map(|l| l.map_err(err))
    }
}
