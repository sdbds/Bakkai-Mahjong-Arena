//! Standalone streaming `CompactV4` (`DTB4`) exporter CLI (`arena-cache-export`).
//!
//! Model-agnostic high-speed dataset cache exporter for standard MJAI `.jsonl.gz` archives
//! and M-League `.jsonl.gz` decision shards. Emits `DTB4` packets directly to stdout.

use arena_cache::{
    dtb4::{DEFAULT_FORMAT_TAG, check_physical_inventory, write_compact_v4_packet},
    labels::{Split, TrainingRow},
    mjai_export::{
        GameSplit, Stats as ReplayStats, discard_stage_bands, export_game_reader_v3,
        export_game_reader_v3_staged_train_k_slice, export_game_reader_v3_staged_train_k_slices,
        split_of,
    },
    mleague,
    observation::DecisionPhase,
};
use arena_rules::reader_teacher::ReaderLabels;
use flate2::read::MultiGzDecoder;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    error::Error,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::PathBuf,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Args {
    shards: Vec<PathBuf>,
    mjai_raw: Vec<PathBuf>,
    sanma_xml: Vec<PathBuf>,
    sanma_bkr: Vec<PathBuf>,
    convert_sanma_bkr: Option<PathBuf>,
    format_tag: String,
    split: Split,
    window: usize,
    chunk: usize,
    limit: usize,
    limit_games: usize,
    heads: String,
    compact_v4_packets: bool,
    stage_per_band: Option<usize>,
    stage_seed: u64,
    stage_slice: usize,
    stage_slices: Option<Vec<usize>>,
    call_response_per_kyoku: usize,
    per_kyoku: Option<usize>,
    test_per_mille: u64,
    cal_per_mille: u64,
    game_stride: usize,
    game_rem: usize,
    quarantine_rejects: Option<PathBuf>,
    stats_out: Option<PathBuf>,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut result = Self {
            shards: vec![],
            mjai_raw: vec![],
            sanma_xml: vec![],
            sanma_bkr: vec![],
            convert_sanma_bkr: None,
            format_tag: DEFAULT_FORMAT_TAG.into(),
            split: Split::Train,
            window: 256,
            chunk: 128,
            limit: usize::MAX,
            limit_games: usize::MAX,
            heads: "reader-v3".into(),
            compact_v4_packets: true,
            stage_per_band: None,
            stage_seed: 42,
            stage_slice: 0,
            stage_slices: None,
            call_response_per_kyoku: 0,
            per_kyoku: Some(1),
            test_per_mille: 3,
            cal_per_mille: 3,
            game_stride: 1,
            game_rem: 0,
            quarantine_rejects: None,
            stats_out: None,
        };
        let mut explicit_window = false;
        let mut explicit_per_kyoku = false;
        let mut explicit_stage_slice = false;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--with-events" | "--tiles-events" | "--binary-packets" => continue,
                "--compact-v4-packets" => {
                    result.compact_v4_packets = true;
                    continue;
                }
                "--help" | "-h" => {
                    eprintln!(
                        "arena-cache-export (--shard FILE.gz | --mjai-raw FILE.gz | --sanma-xml PATH | --sanma-bkr PATH) [--split train|calibration|test] [--window 256] [--chunk 128] [--stage-per-band 4] [--stage-slices 0,1,2,3] [--call-response-per-kyoku K] [--quarantine-rejects FILE.jsonl] [--stats-out FILE.json]"
                    );
                    std::process::exit(0);
                }
                _ => {}
            }
            let value = args.next().ok_or_else(|| format!("{arg} needs a value"))?;
            match arg.as_str() {
                "--shard" => result.shards.push(value.into()),
                "--mjai-raw" => result.mjai_raw.push(value.into()),
                "--sanma-xml" => result.sanma_xml.push(value.into()),
                "--sanma-bkr" => result.sanma_bkr.push(value.into()),
                "--convert-sanma-bkr" => result.convert_sanma_bkr = Some(value.into()),
                "--arch" | "--format-tag" => result.format_tag = value,
                "--split" => result.split = serde_json::from_value(json!(value))?,
                "--window" => {
                    explicit_window = true;
                    result.window = value.parse()?;
                }
                "--chunk" => result.chunk = value.parse()?,
                "--limit" => result.limit = value.parse()?,
                "--limit-games" => result.limit_games = value.parse()?,
                "--heads" => result.heads = value,
                "--stage-per-band" => {
                    let k: usize = value.parse()?;
                    if k == 0 {
                        return Err("--stage-per-band must be at least 1".into());
                    }
                    result.stage_per_band = Some(k);
                }
                "--stage-seed" => result.stage_seed = value.parse()?,
                "--stage-slice" => {
                    explicit_stage_slice = true;
                    result.stage_slice = value.parse()?;
                }
                "--stage-slices" => {
                    let parsed: std::result::Result<Vec<usize>, _> = value
                        .split(',')
                        .map(|s| s.trim().parse::<usize>())
                        .collect();
                    let parsed = parsed?;
                    if parsed.is_empty() || parsed.len() > 64 {
                        return Err(
                            "--stage-slices requires 1..=64 comma-separated nonnegative integers"
                                .into(),
                        );
                    }
                    for (i, &s) in parsed.iter().enumerate() {
                        if parsed[..i].contains(&s) {
                            return Err(format!("duplicate entry in --stage-slices: {s}").into());
                        }
                    }
                    result.stage_slices = Some(parsed);
                }
                "--call-response-per-kyoku" => {
                    result.call_response_per_kyoku = value.parse()?;
                }
                "--per-kyoku" => {
                    explicit_per_kyoku = true;
                    result.per_kyoku = Some(value.parse()?).filter(|&k| k > 0);
                }
                "--test-per-mille" => result.test_per_mille = value.parse()?,
                "--cal-per-mille" => result.cal_per_mille = value.parse()?,
                "--game-stride" => result.game_stride = value.parse()?,
                "--game-rem" => result.game_rem = value.parse()?,
                "--quarantine-rejects" => result.quarantine_rejects = Some(value.into()),
                "--stats-out" => result.stats_out = Some(value.into()),
                _ => return Err(format!("unknown option {arg}").into()),
            }
        }
        if !(1..=4096).contains(&result.window)
            || !(1..=4096).contains(&result.chunk)
            || result.limit == 0
            || result.limit_games == 0
        {
            return Err("invalid window, chunk or limit".into());
        }
        if result.game_stride == 0 || result.game_rem >= result.game_stride {
            return Err("invalid --game-stride / --game-rem".into());
        }
        if result
            .test_per_mille
            .checked_add(result.cal_per_mille)
            .is_none_or(|sum| sum >= 1000)
        {
            return Err("invalid test/cal per-mille split".into());
        }
        let sources = usize::from(!result.shards.is_empty())
            + usize::from(!result.mjai_raw.is_empty())
            + usize::from(!result.sanma_xml.is_empty())
            + usize::from(!result.sanma_bkr.is_empty());
        if sources != 1 {
            return Err(
                "specify exactly one of --shard, --mjai-raw, --sanma-xml, or --sanma-bkr".into(),
            );
        }
        if !result.sanma_xml.is_empty() || !result.sanma_bkr.is_empty() {
            if result.format_tag == DEFAULT_FORMAT_TAG {
                result.format_tag = arena_cache::sanma_schema::DEFAULT_SANMA_FORMAT_TAG.into();
            }
            if !explicit_window {
                result.window = arena_cache::sanma_schema::DEFAULT_WINDOW_SANMA;
            }
            if !explicit_per_kyoku {
                result.per_kyoku = None;
            }
            return Ok(result);
        }
        if result.heads != "reader-v3" || !result.compact_v4_packets {
            return Err("arena-cache-export supports CompactV4 (reader-v3 DTB4 packets)".into());
        }
        if result.stage_per_band.is_some() {
            if result.mjai_raw.is_empty() || result.split != Split::Train {
                return Err("--stage-per-band requires --mjai-raw with --split train".into());
            }
            if explicit_per_kyoku {
                return Err("--stage-per-band cannot be combined with --per-kyoku".into());
            }
            if explicit_stage_slice && result.stage_slices.is_some() {
                return Err("choose either --stage-slice or --stage-slices, not both".into());
            }
            result.per_kyoku = None;
        } else if explicit_stage_slice || result.stage_slices.is_some() {
            return Err("--stage-slice/--stage-slices requires --stage-per-band".into());
        }
        Ok(result)
    }
}

fn game_split_matches(game_split: GameSplit, split: Split) -> bool {
    matches!(
        (game_split, split),
        (GameSplit::Train, Split::Train)
            | (GameSplit::Calibration, Split::Calibration)
            | (GameSplit::Test, Split::Test)
    )
}

#[derive(Default)]
struct ExportStats {
    games_in_split: usize,
    games_assigned: usize,
    games_emitted: usize,
    games_quarantined: usize,
    kyoku_kept: usize,
    kyoku_quarantined: usize,
    rows_sampled: usize,
    rows_emitted: usize,
    call_response_rows_emitted: usize,
    rows_quarantined: usize,
    by_stage: [usize; 3],
    inverse_probability_sum: f64,
    by_stage_inverse_probability_sum: [f64; 3],
    reject_reasons: BTreeMap<String, usize>,
}

fn write_reject(writer: &mut Option<BufWriter<File>>, entry: &Value) -> Result<()> {
    if let Some(stream) = writer.as_mut() {
        serde_json::to_writer(&mut *stream, entry)?;
        writeln!(stream)?;
    }
    Ok(())
}

fn collect_files_recursive(roots: &[PathBuf], exts: &[&str]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut stack: Vec<PathBuf> = roots.to_vec();
    while let Some(path) = stack.pop() {
        if path.is_dir() {
            for entry in std::fs::read_dir(&path)? {
                stack.push(entry?.path());
            }
        } else if path.is_file() {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if exts.iter().any(|e| name.ends_with(e)) {
                out.push(path);
            }
        }
    }
    out.sort();
    Ok(out)
}

const MAX_DECOMPRESSED_REPLAY_BYTES: u64 = 128 * 1024 * 1024;

fn sanma_game_id_from_path(path: &std::path::Path, roots: &[PathBuf]) -> String {
    let stripped = if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"))
    {
        path.with_extension("")
    } else {
        path.to_path_buf()
    };
    let stem_path = stripped.with_extension("");
    // Preserve relative subdirectory hierarchy under matching root to prevent filename collisions
    // across subdirectories (e.g. `2024/0001.xml.gz` vs `2025/0001.xml.gz`).
    for root in roots {
        if root.is_dir()
            && let Ok(rel) = stem_path.strip_prefix(root)
        {
            let parts: Vec<&str> = rel
                .components()
                .filter_map(|c| match c {
                    std::path::Component::Normal(os) => os.to_str(),
                    _ => None,
                })
                .filter(|s| !s.is_empty())
                .collect();
            if !parts.is_empty() {
                return parts.join("__");
            }
        }
    }
    stem_path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("sanma-game")
        .to_owned()
}

fn read_bytes_maybe_gz_limited(path: &std::path::Path) -> Result<Vec<u8>> {
    use std::io::Read;
    let raw = std::fs::read(path)?;
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        let mut dec = MultiGzDecoder::new(raw.as_slice()).take(MAX_DECOMPRESSED_REPLAY_BYTES + 1);
        let mut buf = Vec::new();
        dec.read_to_end(&mut buf)?;
        if buf.len() as u64 > MAX_DECOMPRESSED_REPLAY_BYTES {
            return Err(format!(
                "decompressed replay {} exceeds {} MiB limit",
                path.display(),
                MAX_DECOMPRESSED_REPLAY_BYTES >> 20
            )
            .into());
        }
        Ok(buf)
    } else {
        if raw.len() as u64 > MAX_DECOMPRESSED_REPLAY_BYTES {
            return Err(format!(
                "replay {} exceeds {} MiB limit",
                path.display(),
                MAX_DECOMPRESSED_REPLAY_BYTES >> 20
            )
            .into());
        }
        Ok(raw)
    }
}

fn read_text_maybe_gz(path: &std::path::Path) -> Result<String> {
    let buf = read_bytes_maybe_gz_limited(path)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn run_sanma_export(args: &Args) -> Result<()> {
    use arena_cache::dtb5_sanma::write_compact_v5_sanma_packet;
    use arena_cache::sanma_bkr_export::{
        SanmaExportOptions, SanmaExportStats, export_bkr_sanma_rows, split_of_sanma_game,
    };
    use arena_replay::{BkrDocument, BkrRecorderConfig, xml_to_bkr_sanma_hanchan_aka};
    use rayon::prelude::*;

    let from_xml = !args.sanma_xml.is_empty();
    let roots = if from_xml {
        &args.sanma_xml
    } else {
        &args.sanma_bkr
    };
    let files = if from_xml {
        collect_files_recursive(roots, &[".mjlog", ".xml", ".mjlog.gz", ".xml.gz"])?
    } else {
        collect_files_recursive(roots, &[".bkr", ".bkr.gz"])?
    };

    if let Some(bkr_dir) = &args.convert_sanma_bkr {
        std::fs::create_dir_all(bkr_dir)?;
    }

    let opts = SanmaExportOptions {
        split: args.split,
        window: args.window,
        chunk_size: args.chunk,
        per_kyoku: args.per_kyoku,
        call_response_per_kyoku: args.call_response_per_kyoku,
        discard_call_response_per_kyoku: 0,
        seed: args.stage_seed,
        ..Default::default()
    };

    let selected: Vec<(String, PathBuf)> = files
        .into_iter()
        .enumerate()
        .filter_map(|(i, p)| {
            if i % args.game_stride != args.game_rem {
                return None;
            }
            let gid = sanma_game_id_from_path(&p, roots);
            (split_of_sanma_game(&gid, args.test_per_mille, args.cal_per_mille) == args.split)
                .then_some((gid, p))
        })
        .take(args.limit_games)
        .collect();

    let mut output = BufWriter::with_capacity(256 << 10, std::io::stdout().lock());
    let mut reject_writer = match &args.quarantine_rejects {
        Some(path) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            Some(BufWriter::new(File::create(path)?))
        }
        None => None,
    };

    let mut agg = SanmaExportStats::default();
    let mut games_quarantined = 0u64;
    let mut total_written = 0usize;
    let mut buf_rows = Vec::with_capacity(args.chunk);

    type SanmaGameExport = (
        Vec<arena_cache::dtb5_sanma::SanmaTrainingRow>,
        SanmaExportStats,
    );
    type SanmaGameResult<'a> = (&'a str, std::result::Result<SanmaGameExport, String>);
    // Process in bounded parallel batches so peak RAM stays O(batch_games) instead of O(corpus).
    const SANMA_PAR_BATCH: usize = 64;
    for batch in selected.chunks(SANMA_PAR_BATCH) {
        if total_written >= args.limit {
            break;
        }
        let results: Vec<SanmaGameResult<'_>> = batch
            .par_iter()
            .map(|(gid, path)| {
                let res = (|| -> std::result::Result<_, String> {
                    let doc = if from_xml {
                        let xml = read_text_maybe_gz(path).map_err(|e| e.to_string())?;
                        let d = xml_to_bkr_sanma_hanchan_aka(
                            &xml,
                            BkrRecorderConfig::compact_selfplay(),
                        )?;
                        if let Some(bkr_dir) = &args.convert_sanma_bkr {
                            let bytes = d.to_bytes()?;
                            let out_p = bkr_dir.join(format!("{gid}.bkr"));
                            std::fs::write(out_p, bytes).map_err(|e| e.to_string())?;
                        }
                        d
                    } else {
                        let bytes = read_bytes_maybe_gz_limited(path).map_err(|e| e.to_string())?;
                        BkrDocument::from_bytes(&bytes)?
                    };
                    let mut st = SanmaExportStats::default();
                    let rows = export_bkr_sanma_rows(gid, &doc, opts, &mut st)
                        .map_err(|e| e.to_string())?;
                    Ok((rows, st))
                })();
                (gid.as_str(), res)
            })
            .collect();

        for (gid, res) in results {
            if total_written >= args.limit {
                break;
            }
            match res {
                Ok((rows, st)) => {
                    let remaining = args.limit - total_written;
                    agg.games_processed += st.games_processed;
                    agg.kyokus_processed += st.kyokus_processed;
                    agg.kyokus_rejected += st.kyokus_rejected;
                    agg.kita_events += st.kita_events;
                    agg.call_response_rows_rejected += st.call_response_rows_rejected;
                    agg.audit_ron_not_eligible += st.audit_ron_not_eligible;
                    if rows.len() <= remaining {
                        agg.rows_emitted += rows.len() as u64;
                        agg.call_response_rows += st.call_response_rows;
                        agg.kita_declared_rows += st.kita_declared_rows;
                        agg.kakan_declared_rows += st.kakan_declared_rows;
                        agg.discard_call_rows += st.discard_call_rows;
                    } else {
                        agg.rows_emitted += remaining as u64;
                        agg.call_response_rows += rows[..remaining]
                            .iter()
                            .filter(|r| r.observation.phase == DecisionPhase::CallResponse)
                            .count() as u64;
                        agg.kita_declared_rows += rows[..remaining]
                            .iter()
                            .filter(|r| {
                                r.observation.phase == DecisionPhase::CallResponse
                                    && r.decision_id.contains(":kita:")
                            })
                            .count() as u64;
                    }
                    for row in rows.into_iter().take(remaining) {
                        buf_rows.push(row);
                        total_written += 1;
                        if buf_rows.len() >= args.chunk {
                            write_compact_v5_sanma_packet(
                                &mut output,
                                &buf_rows,
                                args.window,
                                args.split,
                                &args.format_tag,
                            )?;
                            buf_rows.clear();
                        }
                    }
                }
                Err(err) => {
                    games_quarantined += 1;
                    write_reject(&mut reject_writer, &json!({"game_id": gid, "reason": err}))?;
                }
            }
        }
    }
    if !buf_rows.is_empty() {
        write_compact_v5_sanma_packet(
            &mut output,
            &buf_rows,
            args.window,
            args.split,
            &args.format_tag,
        )?;
    }
    output.flush()?;
    if let Some(mut rw) = reject_writer {
        rw.flush()?;
    }
    if let Some(stats_path) = &args.stats_out {
        if let Some(parent) = stats_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let sj = json!({
            "mode": "sanma",
            "split": args.split.as_str(),
            "games_processed": agg.games_processed,
            "games_quarantined": games_quarantined,
            "kyokus_processed": agg.kyokus_processed,
            "kyokus_rejected": agg.kyokus_rejected,
            "rows_emitted": total_written,
            "call_response_rows": agg.call_response_rows,
            "kita_events": agg.kita_events,
            "kita_declared_rows": agg.kita_declared_rows,
            "kakan_declared_rows": agg.kakan_declared_rows,
            "discard_call_rows": agg.discard_call_rows,
            "call_response_rows_rejected": agg.call_response_rows_rejected,
            "audit_ron_not_eligible": agg.audit_ron_not_eligible,
        });
        std::fs::write(stats_path, serde_json::to_vec_pretty(&sj)?)?;
    }
    eprintln!(
        "Exported {total_written} validated CompactV5-Sanma decisions (games={}, quarantined={}, kita_events={}, audit_ron_not_eligible={})",
        agg.games_processed, games_quarantined, agg.kita_events, agg.audit_ron_not_eligible
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse()?;
    if !args.sanma_xml.is_empty() || !args.sanma_bkr.is_empty() {
        return run_sanma_export(&args);
    }
    let mut reject_writer = match &args.quarantine_rejects {
        Some(path) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            Some(BufWriter::new(File::create(path)?))
        }
        None => None,
    };

    let mut output = BufWriter::with_capacity(256 << 10, std::io::stdout().lock());
    let mut rows: Vec<TrainingRow> = Vec::with_capacity(args.chunk);
    let mut reader_raw_rows: Vec<Vec<ReaderLabels>> = Vec::with_capacity(args.chunk);
    let multi_slice_mode = args.stage_slices.is_some();
    let mut slice_masks_buf: Vec<u64> =
        Vec::with_capacity(if multi_slice_mode { args.chunk } else { 0 });
    let mut total = 0usize;
    let mut export_stats = ExportStats::default();
    let mut per_slice_stats: Vec<ExportStats> = args
        .stage_slices
        .as_ref()
        .map(|s| (0..s.len()).map(|_| ExportStats::default()).collect())
        .unwrap_or_default();

    let mut push = |row: TrainingRow, reader: Vec<ReaderLabels>, slice_mask: u64| -> Result<()> {
        if row.split != args.split {
            return Ok(());
        }
        rows.push(row);
        reader_raw_rows.push(reader);
        if multi_slice_mode {
            slice_masks_buf.push(slice_mask);
        }
        total += 1;
        if rows.len() == args.chunk {
            let masks = if multi_slice_mode {
                Some(slice_masks_buf.as_slice())
            } else {
                None
            };
            write_compact_v4_packet(
                &mut output,
                &rows,
                &reader_raw_rows,
                args.window,
                args.split,
                &args.format_tag,
                masks,
            )?;
            rows.clear();
            reader_raw_rows.clear();
            slice_masks_buf.clear();
        }
        Ok(())
    };

    let binding = mleague::binding()?;
    if !args.mjai_raw.is_empty() {
        let mut replay_stats = ReplayStats::new();
        let mut stop = false;
        for archive in &args.mjai_raw {
            if stop {
                break;
            }
            let input =
                BufReader::with_capacity(1 << 20, MultiGzDecoder::new(File::open(archive)?));
            for (line_index, line) in input.lines().enumerate() {
                let line = line?;
                let game: Value = match serde_json::from_str(&line) {
                    Ok(value) => value,
                    Err(error) if args.quarantine_rejects.is_some() => {
                        if line_index % args.game_stride == args.game_rem {
                            let reason = format!("json-row:{error}");
                            export_stats.games_quarantined += 1;
                            *export_stats
                                .reject_reasons
                                .entry(reason.clone())
                                .or_default() += 1;
                            for ps in &mut per_slice_stats {
                                ps.games_quarantined += 1;
                                *ps.reject_reasons.entry(reason.clone()).or_default() += 1;
                            }
                            write_reject(
                                &mut reject_writer,
                                &json!({"kind": "game", "source": archive, "line": line_index + 1, "reason": reason}),
                            )?;
                        }
                        continue;
                    }
                    Err(error) => return Err(error.into()),
                };
                let (Some(game_id), Some(log)) = (game["game_id"].as_str(), game["log"].as_str())
                else {
                    if args.quarantine_rejects.is_some() {
                        if line_index % args.game_stride == args.game_rem {
                            let reason = "game:missing-fields".to_string();
                            export_stats.games_quarantined += 1;
                            *export_stats
                                .reject_reasons
                                .entry(reason.clone())
                                .or_default() += 1;
                            for ps in &mut per_slice_stats {
                                ps.games_quarantined += 1;
                                *ps.reject_reasons.entry(reason.clone()).or_default() += 1;
                            }
                            write_reject(
                                &mut reject_writer,
                                &json!({"kind": "game", "source": archive, "line": line_index + 1, "reason": reason}),
                            )?;
                        }
                        continue;
                    }
                    return Err("raw MJAI game missing game_id or log".into());
                };
                let events: std::result::Result<Vec<Value>, _> = log
                    .lines()
                    .enumerate()
                    .filter(|(_, raw)| !raw.trim().is_empty())
                    .map(|(idx, raw)| serde_json::from_str(raw).map_err(|e| (idx, e)))
                    .collect();
                let events = match events {
                    Ok(events) => events,
                    Err((event_id, error)) if args.quarantine_rejects.is_some() => {
                        if line_index % args.game_stride == args.game_rem {
                            let reason = format!("game-json:{error}");
                            export_stats.games_quarantined += 1;
                            *export_stats
                                .reject_reasons
                                .entry(reason.clone())
                                .or_default() += 1;
                            for ps in &mut per_slice_stats {
                                ps.games_quarantined += 1;
                                *ps.reject_reasons.entry(reason.clone()).or_default() += 1;
                            }
                            write_reject(
                                &mut reject_writer,
                                &json!({"kind": "game", "source": archive, "game_id": game_id, "event_id": event_id, "reason": reason}),
                            )?;
                        }
                        continue;
                    }
                    Err((_, error)) => return Err(error.into()),
                };
                let Some(game_split) = split_of(&events, args.test_per_mille, args.cal_per_mille)
                else {
                    if line_index % args.game_stride == args.game_rem {
                        let reason = "game:no-kyoku".to_string();
                        export_stats.games_quarantined += 1;
                        *export_stats
                            .reject_reasons
                            .entry(reason.clone())
                            .or_default() += 1;
                        for ps in &mut per_slice_stats {
                            ps.games_quarantined += 1;
                            *ps.reject_reasons.entry(reason.clone()).or_default() += 1;
                        }
                        if args.quarantine_rejects.is_some() {
                            write_reject(
                                &mut reject_writer,
                                &json!({"kind": "game", "source": archive, "game_id": game_id, "reason": reason}),
                            )?;
                        } else {
                            eprintln!(
                                "arena-cache-export: skipping game {game_id} in {} ({reason})",
                                archive.display()
                            );
                        }
                    }
                    continue;
                };
                if !game_split_matches(game_split, args.split) {
                    continue;
                }
                let ordinal = export_stats.games_in_split;
                export_stats.games_in_split += 1;
                if ordinal % args.game_stride != args.game_rem {
                    continue;
                }
                if export_stats.games_assigned >= args.limit_games {
                    stop = true;
                    break;
                }
                export_stats.games_assigned += 1;
                let bands = discard_stage_bands(&events)
                    .map_err(|e| format!("{}:{}: {e}", archive.display(), game_id))?;
                let mut replay_rejected = Vec::new();
                let records: Vec<(Value, u64)> = match (
                    game_split,
                    args.stage_per_band,
                    args.stage_slices.as_deref(),
                ) {
                    (GameSplit::Train, Some(per_stage), Some(slices)) => {
                        export_game_reader_v3_staged_train_k_slices(
                            game_id,
                            &events,
                            args.stage_seed,
                            per_stage,
                            slices,
                            args.call_response_per_kyoku,
                            &mut replay_stats,
                            &mut replay_rejected,
                        )
                    }
                    (GameSplit::Train, Some(per_stage), None) => {
                        export_game_reader_v3_staged_train_k_slice(
                            game_id,
                            &events,
                            args.stage_seed,
                            per_stage,
                            args.stage_slice,
                            args.call_response_per_kyoku,
                            &mut replay_stats,
                            &mut replay_rejected,
                        )
                        .into_iter()
                        .map(|r| (r, 1u64))
                        .collect()
                    }
                    _ => export_game_reader_v3(
                        game_id,
                        &events,
                        game_split,
                        args.per_kyoku,
                        args.call_response_per_kyoku,
                        &mut replay_stats,
                        &mut replay_rejected,
                    )
                    .into_iter()
                    .map(|r| (r, 1u64))
                    .collect(),
                };
                for rej in replay_rejected {
                    export_stats.kyoku_quarantined += 1;
                    let reason = format!("replay:{}", rej.reason);
                    *export_stats
                        .reject_reasons
                        .entry(reason.clone())
                        .or_default() += 1;
                    for ps in &mut per_slice_stats {
                        ps.kyoku_quarantined += 1;
                        *ps.reject_reasons.entry(reason.clone()).or_default() += 1;
                    }
                    write_reject(
                        &mut reject_writer,
                        &json!({"kind": "kyoku", "source": archive, "game_id": rej.game_id,
                                "kyoku_id": rej.kyoku_id, "event_id": rej.event_id, "reason": reason}),
                    )?;
                }

                let mut game_emitted_any = false;
                let mut game_emitted_mask = 0u64;
                let n_slices = per_slice_stats.len();
                let mut rec_iter = records.into_iter().peekable();
                let mut kyoku_records = Vec::with_capacity(48);
                while let Some(first_item) = rec_iter.next() {
                    let kyoku_id = first_item.0["kyoku_id"].as_str().unwrap_or("").to_owned();
                    kyoku_records.clear();
                    kyoku_records.push(first_item);
                    while let Some(item) = rec_iter
                        .next_if(|peeked| peeked.0["kyoku_id"].as_str().unwrap_or("") == kyoku_id)
                    {
                        kyoku_records.push(item);
                    }
                    let kyoku_len = kyoku_records.len();
                    export_stats.rows_sampled += kyoku_len;
                    if multi_slice_mode {
                        let mut slice_sampled = vec![0usize; n_slices];
                        for &(_, mask) in &kyoku_records {
                            for (p, cnt) in slice_sampled.iter_mut().enumerate() {
                                if (mask & (1u64 << p)) != 0 {
                                    *cnt += 1;
                                }
                            }
                        }
                        for (p, &cnt) in slice_sampled.iter().enumerate() {
                            per_slice_stats[p].rows_sampled += cnt;
                        }
                        let mut active_bits = u64::MAX >> (64 - n_slices);
                        let mut slice_errors: Vec<Option<(usize, String)>> = vec![None; n_slices];
                        let mut converted_kyoku = Vec::with_capacity(kyoku_len);
                        let mut dropped_before_emit = 0usize;
                        for (rec, mask) in kyoku_records.drain(..) {
                            let relevant = mask & active_bits;
                            if relevant == 0 {
                                dropped_before_emit += 1;
                                continue;
                            }
                            let ev_id = rec["event_id"].as_u64().unwrap_or(0) as usize;
                            let checked = check_physical_inventory(&rec).and_then(|_| {
                                mleague::convert_reader_value_raw_v6(rec, &binding, args.window)
                                    .map_err(|e| e.to_string())
                            });
                            match checked {
                                Ok((converted, labels)) => {
                                    let band = bands.get(ev_id).copied().flatten();
                                    let inv_p = 1.0 / converted.row.inclusion_probability;
                                    converted_kyoku.push((
                                        converted.row,
                                        labels,
                                        band,
                                        inv_p,
                                        mask,
                                    ));
                                }
                                Err(reason) => {
                                    if args.quarantine_rejects.is_none() {
                                        return Err(format!(
                                            "{}:{}:event {}: {reason}",
                                            archive.display(),
                                            kyoku_id,
                                            ev_id
                                        )
                                        .into());
                                    }
                                    dropped_before_emit += 1;
                                    active_bits &= !relevant;
                                    for (p, err_slot) in slice_errors.iter_mut().enumerate() {
                                        if (relevant & (1u64 << p)) != 0 {
                                            *err_slot = Some((ev_id, reason.clone()));
                                        }
                                    }
                                }
                            }
                        }
                        let mut any_error = false;
                        for p in 0..n_slices {
                            if let Some((ev_id, ref reason)) = slice_errors[p] {
                                any_error = true;
                                per_slice_stats[p].kyoku_quarantined += 1;
                                per_slice_stats[p].rows_quarantined += slice_sampled[p];
                                *per_slice_stats[p]
                                    .reject_reasons
                                    .entry(reason.clone())
                                    .or_default() += 1;
                                let slice_idx = args
                                    .stage_slices
                                    .as_ref()
                                    .and_then(|s| s.get(p))
                                    .copied()
                                    .ok_or("missing stage slice for multi-slice mode")?;
                                write_reject(
                                    &mut reject_writer,
                                    &json!({"kind": "kyoku", "source": archive, "game_id": game_id,
                                            "kyoku_id": kyoku_id, "event_id": ev_id,
                                            "slice": slice_idx,
                                            "dropped_rows": slice_sampled[p], "reason": reason}),
                                )?;
                            } else if slice_sampled[p] > 0 {
                                per_slice_stats[p].kyoku_kept += 1;
                            }
                        }
                        if any_error && active_bits == 0 {
                            export_stats.kyoku_quarantined += 1;
                            export_stats.rows_quarantined += kyoku_len;
                            continue;
                        }
                        export_stats.kyoku_kept += 1;
                        export_stats.rows_quarantined += dropped_before_emit;
                        for (row, labels, band, inv_p, mask) in converted_kyoku {
                            let final_mask = mask & active_bits;
                            if final_mask == 0 {
                                export_stats.rows_quarantined += 1;
                                continue;
                            }
                            let is_call_window =
                                row.observation.phase == DecisionPhase::CallResponse;
                            export_stats.rows_emitted += 1;
                            export_stats.inverse_probability_sum += inv_p;
                            if is_call_window {
                                export_stats.call_response_rows_emitted += 1;
                            } else if let Some(stage) = band {
                                export_stats.by_stage[stage] += 1;
                                export_stats.by_stage_inverse_probability_sum[stage] += inv_p;
                            }
                            for (p, ps) in per_slice_stats.iter_mut().enumerate() {
                                if (final_mask & (1u64 << p)) != 0 {
                                    ps.rows_emitted += 1;
                                    ps.inverse_probability_sum += inv_p;
                                    if is_call_window {
                                        ps.call_response_rows_emitted += 1;
                                    } else if let Some(stage) = band {
                                        ps.by_stage[stage] += 1;
                                        ps.by_stage_inverse_probability_sum[stage] += inv_p;
                                    }
                                    game_emitted_mask |= 1u64 << p;
                                }
                            }
                            game_emitted_any = true;
                            push(row, labels, final_mask)?;
                            if export_stats.rows_emitted >= args.limit {
                                stop = true;
                                break;
                            }
                        }
                        if stop {
                            break;
                        }
                        continue;
                    }

                    let mut converted_kyoku = Vec::with_capacity(kyoku_len);
                    let mut kyoku_error: Option<(usize, String)> = None;
                    for (rec, _) in kyoku_records.drain(..) {
                        let ev_id = rec["event_id"].as_u64().unwrap_or(0) as usize;
                        let checked = check_physical_inventory(&rec).and_then(|_| {
                            mleague::convert_reader_value_raw_v6(rec, &binding, args.window)
                                .map_err(|e| e.to_string())
                        });
                        match checked {
                            Ok((converted, labels)) => {
                                let band = bands.get(ev_id).copied().flatten();
                                let inv_p = 1.0 / converted.row.inclusion_probability;
                                converted_kyoku.push((converted.row, labels, band, inv_p));
                            }
                            Err(reason) => {
                                kyoku_error = Some((ev_id, reason));
                                break;
                            }
                        }
                    }
                    if let Some((ev_id, reason)) = kyoku_error {
                        if args.quarantine_rejects.is_none() {
                            return Err(format!(
                                "{}:{}:event {}: {reason}",
                                archive.display(),
                                kyoku_id,
                                ev_id
                            )
                            .into());
                        }
                        export_stats.kyoku_quarantined += 1;
                        export_stats.rows_quarantined += kyoku_len;
                        *export_stats
                            .reject_reasons
                            .entry(reason.clone())
                            .or_default() += 1;
                        write_reject(
                            &mut reject_writer,
                            &json!({"kind": "kyoku", "source": archive, "game_id": game_id,
                                    "kyoku_id": kyoku_id, "event_id": ev_id,
                                    "dropped_rows": kyoku_len, "reason": reason}),
                        )?;
                        continue;
                    }
                    export_stats.kyoku_kept += 1;
                    for (row, labels, band, inv_p) in converted_kyoku {
                        let is_call_window = row.observation.phase == DecisionPhase::CallResponse;
                        export_stats.rows_emitted += 1;
                        export_stats.inverse_probability_sum += inv_p;
                        if is_call_window {
                            export_stats.call_response_rows_emitted += 1;
                        } else if let Some(stage) = band {
                            export_stats.by_stage[stage] += 1;
                            export_stats.by_stage_inverse_probability_sum[stage] += inv_p;
                        }
                        game_emitted_any = true;
                        push(row, labels, 1u64)?;
                        if export_stats.rows_emitted >= args.limit {
                            stop = true;
                            break;
                        }
                    }
                    if stop {
                        break;
                    }
                }
                if game_emitted_any {
                    export_stats.games_emitted += 1;
                }
                if multi_slice_mode {
                    for (p, ps) in per_slice_stats.iter_mut().enumerate() {
                        if (game_emitted_mask & (1u64 << p)) != 0 {
                            ps.games_emitted += 1;
                        }
                    }
                }
            }
        }
        if replay_stats
            .get("audit:ron-NOT-eligible")
            .copied()
            .unwrap_or(0)
            != 0
        {
            return Err("recorded ron was masked by the teacher".into());
        }
    } else {
        let expected_split = args.split.as_str();
        let mut current_game: Option<String> = None;
        let mut assigned_current_game = false;
        let mut game_emitted_any = false;
        let mut pending_key: Option<(String, String)> = None;
        let mut pending_records: Vec<(usize, Value)> = Vec::new();
        let mut stop = false;
        let mut total_emitted = 0usize;

        let flush_kyoku =
            |pending_records: &mut Vec<(usize, Value)>,
             pending_key: &mut Option<(String, String)>,
             source: &PathBuf,
             game_emitted_any: &mut bool,
             export_stats: &mut ExportStats,
             reject_writer: &mut Option<BufWriter<File>>,
             push: &mut dyn FnMut(TrainingRow, Vec<ReaderLabels>, u64) -> Result<()>,
             stop: &mut bool,
             total_emitted: &mut usize|
             -> Result<()> {
                if pending_records.is_empty() {
                    return Ok(());
                }
                let (gid, kid) = pending_key.take().unwrap_or_default();
                let count = pending_records.len();
                export_stats.rows_sampled += count;
                let mut converted_kyoku = Vec::with_capacity(count);
                let mut kyoku_error: Option<(usize, String)> = None;
                for (line_no, rec) in pending_records.drain(..) {
                    let checked = check_physical_inventory(&rec).and_then(|_| {
                        mleague::convert_reader_value_raw_v6(rec, &binding, args.window)
                            .map_err(|e| e.to_string())
                    });
                    match checked {
                        Ok((converted, labels)) => {
                            let inv_p = 1.0 / converted.row.inclusion_probability;
                            converted_kyoku.push((converted.row, labels, inv_p));
                        }
                        Err(reason) => {
                            kyoku_error = Some((line_no, reason));
                            break;
                        }
                    }
                }
                if let Some((line_no, reason)) = kyoku_error {
                    if args.quarantine_rejects.is_none() {
                        return Err(format!("{}:{}: {reason}", source.display(), line_no).into());
                    }
                    export_stats.kyoku_quarantined += 1;
                    export_stats.rows_quarantined += count;
                    *export_stats
                        .reject_reasons
                        .entry(reason.clone())
                        .or_default() += 1;
                    write_reject(
                        reject_writer,
                        &json!({"kind": "kyoku", "source": source, "game_id": gid, "kyoku_id": kid,
                            "line": line_no, "dropped_rows": count, "reason": reason}),
                    )?;
                    return Ok(());
                }
                export_stats.kyoku_kept += 1;
                for (row, labels, inv_p) in converted_kyoku {
                    export_stats.rows_emitted += 1;
                    export_stats.inverse_probability_sum += inv_p;
                    if row.observation.phase == DecisionPhase::CallResponse {
                        export_stats.call_response_rows_emitted += 1;
                    }
                    *game_emitted_any = true;
                    push(row, labels, 1u64)?;
                    *total_emitted += 1;
                    if *total_emitted >= args.limit {
                        *stop = true;
                        break;
                    }
                }
                Ok(())
            };

        for shard in &args.shards {
            if stop {
                break;
            }
            let input = BufReader::with_capacity(1 << 20, MultiGzDecoder::new(File::open(shard)?));
            for (index, line) in input.lines().enumerate() {
                let line = line?;
                let rec: Value = serde_json::from_str(&line)
                    .map_err(|e| format!("{}:{}: {e}", shard.display(), index + 1))?;
                if rec["split"].as_str() != Some(expected_split) {
                    continue;
                }
                let gid = rec["game_id"].to_string();
                let kid = rec["kyoku_id"].to_string();
                if current_game.as_deref() != Some(gid.as_str()) {
                    flush_kyoku(
                        &mut pending_records,
                        &mut pending_key,
                        shard,
                        &mut game_emitted_any,
                        &mut export_stats,
                        &mut reject_writer,
                        &mut push,
                        &mut stop,
                        &mut total_emitted,
                    )?;
                    if game_emitted_any {
                        export_stats.games_emitted += 1;
                        game_emitted_any = false;
                    }
                    if stop {
                        break;
                    }
                    let ordinal = export_stats.games_in_split;
                    export_stats.games_in_split += 1;
                    current_game = Some(gid.clone());
                    if ordinal % args.game_stride == args.game_rem {
                        if export_stats.games_assigned >= args.limit_games {
                            stop = true;
                            break;
                        }
                        export_stats.games_assigned += 1;
                        assigned_current_game = true;
                    } else {
                        assigned_current_game = false;
                    }
                }
                if !assigned_current_game {
                    continue;
                }
                let key = (gid, kid);
                if pending_key.as_ref() != Some(&key) {
                    flush_kyoku(
                        &mut pending_records,
                        &mut pending_key,
                        shard,
                        &mut game_emitted_any,
                        &mut export_stats,
                        &mut reject_writer,
                        &mut push,
                        &mut stop,
                        &mut total_emitted,
                    )?;
                    if stop {
                        break;
                    }
                    pending_key = Some(key);
                }
                pending_records.push((index + 1, rec));
            }
            flush_kyoku(
                &mut pending_records,
                &mut pending_key,
                shard,
                &mut game_emitted_any,
                &mut export_stats,
                &mut reject_writer,
                &mut push,
                &mut stop,
                &mut total_emitted,
            )?;
            if game_emitted_any {
                export_stats.games_emitted += 1;
                game_emitted_any = false;
            }
        }
    }

    if !rows.is_empty() {
        let masks = if multi_slice_mode {
            Some(slice_masks_buf.as_slice())
        } else {
            None
        };
        write_compact_v4_packet(
            &mut output,
            &rows,
            &reader_raw_rows,
            args.window,
            args.split,
            &args.format_tag,
            masks,
        )?;
    }
    output.flush()?;
    if let Some(mut stream) = reject_writer {
        stream.flush()?;
    }

    if let Some(stats_path) = &args.stats_out {
        if let Some(parent) = stats_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut stats_json = json!({
            "split": args.split.as_str(),
            "stage_per_band": args.stage_per_band,
            "stage_seed": args.stage_per_band.map(|_| args.stage_seed),
            "stage_slice": args.stage_per_band.filter(|_| args.stage_slices.is_none()).map(|_| args.stage_slice),
            "stage_slices": args.stage_slices,
            "per_kyoku": args.per_kyoku,
            "game_stride": args.game_stride,
            "game_rem": args.game_rem,
            "games_in_split": export_stats.games_in_split,
            "games_assigned": export_stats.games_assigned,
            "games_emitted": export_stats.games_emitted,
            "games_quarantined": export_stats.games_quarantined,
            "kyoku_kept": export_stats.kyoku_kept,
            "kyoku_quarantined": export_stats.kyoku_quarantined,
            "rows_sampled": export_stats.rows_sampled,
            "rows_emitted": export_stats.rows_emitted,
            "call_response_rows_emitted": export_stats.call_response_rows_emitted,
            "rows_quarantined": export_stats.rows_quarantined,
            "by_stage": export_stats.by_stage,
            "inverse_probability_sum": export_stats.inverse_probability_sum,
            "by_stage_inverse_probability_sum": export_stats.by_stage_inverse_probability_sum,
            "reject_reasons": export_stats.reject_reasons,
        });
        if let Some(slices) = &args.stage_slices {
            let per_slice: Vec<Value> = slices
                .iter()
                .zip(per_slice_stats.iter())
                .map(|(&s, ps)| {
                    json!({
                        "stage_slice": s,
                        "games_in_split": export_stats.games_in_split,
                        "games_assigned": export_stats.games_assigned,
                        "games_emitted": ps.games_emitted,
                        "games_quarantined": ps.games_quarantined,
                        "kyoku_kept": ps.kyoku_kept,
                        "kyoku_quarantined": ps.kyoku_quarantined,
                        "rows_sampled": ps.rows_sampled,
                        "rows_emitted": ps.rows_emitted,
                        "call_response_rows_emitted": ps.call_response_rows_emitted,
                        "rows_quarantined": ps.rows_quarantined,
                        "by_stage": ps.by_stage,
                        "inverse_probability_sum": ps.inverse_probability_sum,
                        "by_stage_inverse_probability_sum": ps.by_stage_inverse_probability_sum,
                        "reject_reasons": ps.reject_reasons,
                    })
                })
                .collect();
            stats_json["per_slice"] = Value::Array(per_slice);
        }
        std::fs::write(stats_path, serde_json::to_vec_pretty(&stats_json)?)?;
    }
    if total == 0 && args.stats_out.is_none() {
        return Err("no decisions in requested split".into());
    }
    eprintln!(
        "Exported {total} validated CompactV4 decisions ({})",
        args.format_tag
    );
    Ok(())
}
