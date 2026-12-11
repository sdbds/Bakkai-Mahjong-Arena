#![forbid(unsafe_code)]

pub mod duel;
pub mod py_analytics;
pub mod py_obs;
pub mod py_replay;
pub mod py_types;
pub mod riichi_env;
pub mod vec_env_py;

use std::io::Cursor;

use arena_engine::variant::GameStateVariant;
use arena_lut::rule::GameRule;
use arena_p2p::{
    P2P_CRYPTO_SUITE, P2pMatchSession, P384_SCALAR_BYTES, P384ScalarBytes, TileSlotProof,
};
use arena_replay::{
    BkrDocument, BkrRecorder, BkrRecorderConfig, CommittedSeatInput, JournalWriter,
    SIDECAR_FRAME_BYTES, bkr_to_mjai, deal_fingerprint, mask_events_for_seat, mjai_to_bkr,
    parse_mjai_jsonl, parse_tenhou_archive_line, read_journal, sidecar_frames_to_raw_bytes,
    tenhou_xml_to_bkr, tenhou_xml_to_bkr_sanma_hanchan_aka, tenhou_xml_to_mjai, validate_mjai_game,
    write_mjai_jsonl,
};
use arena_rules::game::Game;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rayon::prelude::*;
use serde::Serialize;

use crate::py_types::{PyGameRule, PyMeld, PyScore};

fn val_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

fn to_json_str(value: &impl Serialize) -> PyResult<String> {
    serde_json::to_string(value).map_err(val_err)
}

#[pyfunction]
#[pyo3(name = "calculate_score", signature = (han, fu, is_oya, is_tsumo, honba, num_players=4, kiriage_mangan=false, honba_unit=100))]
#[allow(
    clippy::too_many_arguments,
    reason = "calculate_score exposes scoring inputs and optional rule overrides as Python arguments"
)]
fn calculate_score_py(
    han: u8,
    fu: u8,
    is_oya: bool,
    is_tsumo: bool,
    honba: u32,
    num_players: u8,
    kiriage_mangan: bool,
    honba_unit: u32,
) -> PyResult<PyScore> {
    if num_players != 3 && num_players != 4 {
        return Err(PyValueError::new_err(format!(
            "unsupported num_players {num_players}; calculate_score supports only 3 or 4 players"
        )));
    }
    Ok(arena_lut::score::calculate_score_with_options(
        han,
        fu,
        is_oya,
        is_tsumo,
        honba,
        num_players,
        kiriage_mangan,
        honba_unit,
    )
    .into())
}

#[pyfunction]
#[pyo3(name = "parse_hand")]
fn parse_hand_py(text: &str) -> PyResult<(Vec<u32>, Vec<PyMeld>)> {
    let (tiles, melds) = arena_lut::parser::parse_hand(text).map_err(val_err)?;
    Ok((tiles, melds.into_iter().map(PyMeld::from).collect()))
}

#[pyfunction]
#[pyo3(name = "parse_tile")]
fn parse_tile_py(text: &str) -> PyResult<u8> {
    arena_lut::parser::parse_tile(text).map_err(val_err)
}

#[pyfunction]
#[pyo3(name = "tid_to_mjai", signature = (tid, rule=None))]
fn tid_to_mjai_py(tid: u8, rule: Option<PyGameRule>) -> String {
    match rule {
        Some(r) => arena_lut::parser::tid_to_mjai_with_rule(tid, &r.inner),
        None => arena_lut::parser::tid_to_mjai(tid),
    }
}

#[pyfunction]
#[pyo3(name = "check_riichi_candidates")]
fn check_riichi_candidates_py(tiles_136: Vec<u8>) -> Vec<u32> {
    arena_lut::lut::check_riichi_candidates(&tiles_136)
}

#[pyfunction]
#[pyo3(name = "calculate_shanten")]
fn calculate_shanten_py(hand_tiles: Vec<u32>) -> i32 {
    arena_lut::lut::calculate_shanten(&hand_tiles)
}

#[pyfunction]
#[pyo3(name = "calculate_shanten_3p")]
fn calculate_shanten_3p_py(hand_tiles: Vec<u32>) -> i32 {
    arena_lut::lut::calculate_shanten_3p(&hand_tiles)
}

// --- Deterministic Fixed-Wall ArenaGame ---

#[pyclass(name = "ArenaGame", module = "bakkai_arena._native")]
struct NativeArenaGame {
    game: Game,
    match_id: String,
    bkr_recorder: Option<BkrRecorder>,
    pending_bkr_inputs: Vec<CommittedSeatInput>,
    pending_bkr_before: Option<(serde_json::Value, Vec<serde_json::Value>)>,
}

fn parse_or_hash_seed_u64(seed_hex: &str) -> u64 {
    let trimmed = seed_hex
        .strip_prefix("0x")
        .or_else(|| seed_hex.strip_prefix("0X"))
        .unwrap_or(seed_hex);
    if !trimmed.is_empty()
        && trimmed.len() <= 16
        && trimmed.bytes().all(|b| b.is_ascii_hexdigit())
        && let Ok(val) = u64::from_str_radix(trimmed, 16)
    {
        return val;
    }
    let digest_hex = arena_json::digest_bytes(seed_hex.as_bytes());
    digest_hex
        .get(..16)
        .and_then(|prefix| u64::from_str_radix(prefix, 16).ok())
        .map_or(0, u64::swap_bytes)
}

impl NativeArenaGame {
    fn find_candidate_kind(&self, seat: u8, cid: &str) -> String {
        self.game
            .choices(seat)
            .as_array()
            .and_then(|arr| {
                arr.iter()
                    .find(|c| c["id"].as_str() == Some(cid))
                    .and_then(|c| c["kind"].as_str())
            })
            .unwrap_or("")
            .to_owned()
    }

    fn record_pending_bkr_input(
        &mut self,
        snapshot_before: Option<(serde_json::Value, Vec<serde_json::Value>)>,
        input: CommittedSeatInput,
        committed_frames: &[serde_json::Value],
    ) -> Result<(), String> {
        let Some(rec) = self.bkr_recorder.as_mut() else {
            return Ok(());
        };
        if self.pending_bkr_before.is_none() {
            self.pending_bkr_before = snapshot_before;
        }
        if !self.pending_bkr_inputs.iter().any(|x| x.seat == input.seat) {
            self.pending_bkr_inputs.push(input);
        }
        if !committed_frames.is_empty() {
            let pending_inputs = std::mem::take(&mut self.pending_bkr_inputs);
            let pending_before = self.pending_bkr_before.take();
            if let Some((before_frame, before_menus)) = pending_before {
                rec.record_transition(
                    &before_frame,
                    Some(&before_menus),
                    &pending_inputs,
                    committed_frames,
                    None,
                )?;
            }
        }
        Ok(())
    }
}

#[pymethods]
impl NativeArenaGame {
    #[new]
    #[pyo3(signature = (
        mode="yonma",
        round_mode="south",
        seed_hex="0000000000000001",
        rule=None,
        wall=None,
        match_id=None,
        record_bkr=true,
        record_pass_meta=false,
        include_sidecar=false,
        saki_table_variant=false,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "ArenaGame keeps match setup and recording options as named Python arguments"
    )]
    fn new(
        py: Python<'_>,
        mode: &str,
        round_mode: &str,
        seed_hex: &str,
        rule: Option<PyGameRule>,
        wall: Option<Vec<u8>>,
        match_id: Option<&str>,
        record_bkr: bool,
        record_pass_meta: bool,
        include_sidecar: bool,
        saki_table_variant: bool,
    ) -> PyResult<Self> {
        let resolved_rule = rule.map_or_else(
            || {
                if mode == "sanma" {
                    GameRule::default_sanma_tenhou()
                } else {
                    GameRule::default_tenhou()
                }
            },
            |r| r.inner,
        );
        let mode_s = mode.to_owned();
        let round_s = round_mode.to_owned();
        let seed_s = seed_hex.to_owned();
        let seed_val = parse_or_hash_seed_u64(&seed_s);
        let mid = match_id
            .map(str::to_owned)
            .unwrap_or_else(|| format!("match-{seed_s}"));
        let rec_cfg = BkrRecorderConfig {
            record_pass_meta,
            include_sidecar,
            sidecar_preserves_aka: false,
            saki_table_variant,
        };
        py.detach(move || -> Result<Self, String> {
            let game = match wall {
                Some(order) => {
                    Game::with_fixed_wall_and_rule(&mode_s, &round_s, &seed_s, order, resolved_rule)
                        .map_err(str::to_owned)?
                }
                None => Game::with_rule(&mode_s, &round_s, &seed_s, resolved_rule)
                    .map_err(str::to_owned)?,
            };
            let bkr_recorder = if record_bkr {
                Some(BkrRecorder::from_game(
                    &game,
                    seed_val,
                    [1, 1],
                    0,
                    rec_cfg,
                    Some(serde_json::json!({"matchId": mid})),
                )?)
            } else {
                None
            };
            Ok(Self {
                game,
                match_id: mid,
                bkr_recorder,
                pending_bkr_inputs: Vec::new(),
                pending_bkr_before: None,
            })
        })
        .map_err(val_err)
    }

    fn match_id(&self) -> &str {
        &self.match_id
    }
    fn revision(&self) -> u32 {
        self.game.revision
    }
    fn active_seats(&self) -> Vec<u32> {
        self.game
            .active_seats()
            .into_iter()
            .map(u32::from)
            .collect()
    }
    fn is_done(&self) -> bool {
        self.game.state.is_done()
    }

    fn snapshot_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| to_json_str(&arena_rules::protocol::public_snapshot(&self.game)))
    }

    fn referee_snapshot_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| to_json_str(&self.game.read()))
    }

    #[pyo3(signature = (seat, since_event_idx=0, include_mjai=false, since_mjai_idx=0))]
    fn seat_view_json(
        &self,
        py: Python<'_>,
        seat: u8,
        since_event_idx: usize,
        include_mjai: bool,
        since_mjai_idx: usize,
    ) -> PyResult<String> {
        py.detach(|| {
            let v = arena_rules::protocol::seat_view_with_options(
                &self.game,
                seat,
                since_event_idx,
                include_mjai,
                since_mjai_idx,
            )
            .map_err(val_err)?;
            to_json_str(&v)
        })
    }

    #[pyo3(signature = (seat, deadline_ms=None, since_event_idx=0, include_mjai=false, since_mjai_idx=0))]
    fn decision_request_json(
        &self,
        py: Python<'_>,
        seat: u8,
        deadline_ms: Option<u64>,
        since_event_idx: usize,
        include_mjai: bool,
        since_mjai_idx: usize,
    ) -> PyResult<Option<String>> {
        let mid = self.match_id.clone();
        py.detach(|| {
            let req = arena_rules::protocol::decision_request_with_options(
                &self.game,
                &mid,
                seat,
                deadline_ms,
                since_event_idx,
                include_mjai,
                since_mjai_idx,
            )
            .map_err(val_err)?;
            req.map(|v| to_json_str(&v)).transpose()
        })
    }

    #[pyo3(signature = (deadline_ms=None, since_event_idx=0, include_mjai=false, since_mjai_idx=0))]
    fn pending_requests_json(
        &self,
        py: Python<'_>,
        deadline_ms: Option<u64>,
        since_event_idx: usize,
        include_mjai: bool,
        since_mjai_idx: usize,
    ) -> PyResult<String> {
        let mid = self.match_id.clone();
        py.detach(|| {
            let reqs = arena_rules::protocol::pending_requests_with_options(
                &self.game,
                &mid,
                deadline_ms,
                since_event_idx,
                include_mjai,
                since_mjai_idx,
            )
            .map_err(val_err)?;
            to_json_str(&reqs)
        })
    }

    #[pyo3(signature = (seat, deadline_ms=None, max_event_window=64))]
    fn binary_decision_request<'py>(
        &self,
        py: Python<'py>,
        seat: u8,
        deadline_ms: Option<u64>,
        max_event_window: usize,
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let mid = self.match_id.clone();
        let pkt = py
            .detach(|| {
                arena_rules::binary_protocol::encode_binary_decision(
                    &self.game,
                    &mid,
                    seat,
                    deadline_ms,
                    max_event_window,
                )
            })
            .map_err(val_err)?;
        Ok(pkt.map(|b| PyBytes::new(py, &b)))
    }

    #[pyo3(signature = (action_bytes, expected_seat=None, expected_revision=None, expected_match_id=None))]
    fn submit_binary<'py>(
        &mut self,
        py: Python<'py>,
        action_bytes: &[u8],
        expected_seat: Option<u8>,
        expected_revision: Option<u32>,
        expected_match_id: Option<&str>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let pkt = arena_rules::binary_protocol::BapActionPacket::from_bytes(action_bytes)
            .map_err(val_err)?;
        let mid = self.match_id.clone();
        let exp_mid = expected_match_id.map(str::to_owned);
        let rcpt_bytes = py.detach(|| -> Result<[u8; 32], String> {
            if let Some(em) = exp_mid.as_deref()
                && em != mid
            {
                let receipt_seat = expected_seat.unwrap_or(pkt.seat);
                let active_mask =
                    arena_rules::binary_protocol::visible_active_mask(&self.game, receipt_seat);
                let match_ended = match &self.game.state {
                    GameStateVariant::FourPlayer(s) => s.is_done,
                    GameStateVariant::ThreePlayer(s) => s.is_done,
                };
                return Ok(arena_rules::binary_protocol::BapReceiptPacket {
                    seat: receipt_seat,
                    accepted: false,
                    status_code: 0,
                    reason_code: 3,
                    match_id_hash: arena_rules::binary_protocol::hash_match_id64(&mid),
                    submitted_revision: pkt.revision,
                    current_revision: self.game.revision,
                    active_seats_mask: active_mask,
                    match_ended,
                }
                .to_bytes());
            }

            let has_rec = self.bkr_recorder.is_some();
            if !has_rec {
                // Fast zero-JSON path when BKR recording is disabled!
                let (rcpt, _ckind) = arena_rules::binary_protocol::submit_binary_fast(
                    &mut self.game,
                    &mid,
                    expected_seat,
                    expected_revision,
                    exp_mid.is_some(),
                    &pkt,
                );
                return Ok(rcpt.to_bytes());
            }

            let bound_seat_ok = expected_seat.is_none_or(|s| s == pkt.seat);
            let bound_rev_ok = expected_revision.is_none_or(|r| r == pkt.revision);
            let snapshot_before = if self.pending_bkr_before.is_none()
                && bound_seat_ok
                && bound_rev_ok
                && pkt.revision == self.game.revision
                && self.game.active_seats().contains(&pkt.seat)
            {
                let np = self.game.state.num_players();
                let menus: Vec<serde_json::Value> = (0..np).map(|s| self.game.choices(s)).collect();
                Some((self.game.read(), menus))
            } else {
                None
            };

            let (rcpt, c_kind, committed_frames) =
                arena_rules::binary_protocol::submit_binary_bound_with_frames(
                    &mut self.game,
                    &mid,
                    expected_seat,
                    expected_revision,
                    exp_mid.is_some(),
                    &pkt,
                )
                .map_err(str::to_owned)?;

            if rcpt.accepted {
                self.record_pending_bkr_input(
                    snapshot_before,
                    CommittedSeatInput {
                        seat: rcpt.seat,
                        candidate_kind: c_kind,
                        dt_ms: pkt.dt_ms,
                        input_source: 0,
                    },
                    &committed_frames,
                )?;
            }
            Ok(rcpt.to_bytes())
        });
        Ok(PyBytes::new(py, &rcpt_bytes.map_err(val_err)?))
    }

    fn candidates_json(&self, py: Python<'_>, seat: u8) -> PyResult<String> {
        py.detach(|| to_json_str(&self.game.choices(seat)))
    }

    #[pyo3(signature = (revision, seat, candidate_id, request_id=None, dt_ms=0))]
    fn submit_json(
        &mut self,
        py: Python<'_>,
        revision: u32,
        seat: u8,
        candidate_id: &str,
        request_id: Option<&str>,
        dt_ms: u32,
    ) -> PyResult<String> {
        let mid = self.match_id.clone();
        let cid = candidate_id.to_owned();
        let rid = request_id.map(str::to_owned);
        py.detach(|| {
            let has_rec = self.bkr_recorder.is_some();
            let c_kind = if has_rec {
                self.find_candidate_kind(seat, &cid)
            } else {
                String::new()
            };
            let snapshot_before = if has_rec
                && self.pending_bkr_before.is_none()
                && revision == self.game.revision
                && self.game.active_seats().contains(&seat)
            {
                let np = self.game.state.num_players();
                let menus: Vec<serde_json::Value> = (0..np).map(|s| self.game.choices(s)).collect();
                Some((self.game.read(), menus))
            } else {
                None
            };

            let (receipt, committed_frames) = arena_rules::protocol::submit_protocol_with_frames(
                &mut self.game,
                &mid,
                seat,
                &cid,
                revision,
                rid.as_deref(),
            )
            .map_err(val_err)?;

            if receipt["accepted"] == true {
                self.record_pending_bkr_input(
                    snapshot_before,
                    CommittedSeatInput {
                        seat,
                        candidate_kind: c_kind,
                        dt_ms,
                        input_source: 0,
                    },
                    &committed_frames,
                )
                .map_err(val_err)?;
            }
            to_json_str(&receipt)
        })
    }

    #[pyo3(signature = (seat, expected_revision=None))]
    fn apply_timeout_json(
        &mut self,
        py: Python<'_>,
        seat: u8,
        expected_revision: Option<u32>,
    ) -> PyResult<String> {
        let mid = self.match_id.clone();
        py.detach(|| {
            let has_rec = self.bkr_recorder.is_some();
            let default_cid = arena_rules::protocol::default_timeout_candidate_id(&self.game, seat)
                .unwrap_or_default();
            let c_kind = if has_rec {
                self.find_candidate_kind(seat, &default_cid)
            } else {
                String::new()
            };
            let rev_check = expected_revision.unwrap_or(self.game.revision);
            let snapshot_before = if has_rec
                && self.pending_bkr_before.is_none()
                && rev_check == self.game.revision
                && self.game.active_seats().contains(&seat)
            {
                let np = self.game.state.num_players();
                let menus: Vec<serde_json::Value> = (0..np).map(|s| self.game.choices(s)).collect();
                Some((self.game.read(), menus))
            } else {
                None
            };

            let (receipt, committed_frames) = arena_rules::protocol::apply_timeout_with_frames(
                &mut self.game,
                &mid,
                seat,
                expected_revision,
            )
            .map_err(val_err)?;

            if receipt["accepted"] == true {
                self.record_pending_bkr_input(
                    snapshot_before,
                    CommittedSeatInput {
                        seat,
                        candidate_kind: c_kind,
                        dt_ms: 0,
                        input_source: 1,
                    },
                    &committed_frames,
                )
                .map_err(val_err)?;
            }
            to_json_str(&receipt)
        })
    }

    #[pyo3(signature = (include_sidecar=None, ended_at_ms=0))]
    fn export_bkr_bytes<'py>(
        &self,
        py: Python<'py>,
        include_sidecar: Option<bool>,
        ended_at_ms: i64,
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let Some(rec) = self.bkr_recorder.as_ref() else {
            return Ok(None);
        };
        let bytes = py
            .detach(|| -> Result<Vec<u8>, String> {
                let mut doc = rec.snapshot_document(ended_at_ms)?;
                match include_sidecar {
                    Some(true) if !doc.config.include_sidecar => {
                        doc = doc.with_sidecar(false)?;
                    }
                    Some(false) if doc.config.include_sidecar => {
                        doc = doc.without_sidecar();
                    }
                    _ => {}
                }
                doc.to_bytes()
            })
            .map_err(val_err)?;
        Ok(Some(PyBytes::new(py, &bytes)))
    }
}

// --- Replay & Journal Native Functions ---

#[pyfunction]
#[pyo3(signature = (jsonl_text, rule=None))]
fn validate_mjai_jsonl(
    py: Python<'_>,
    jsonl_text: String,
    rule: Option<PyGameRule>,
) -> PyResult<usize> {
    let r = rule.map(|x| x.inner);
    py.detach(move || {
        let events = parse_mjai_jsonl(&jsonl_text)?;
        validate_mjai_game(&events, r)
    })
    .map_err(val_err)
}

#[pyfunction]
fn tenhou_xml_to_mjai_jsonl(py: Python<'_>, xml: String) -> PyResult<String> {
    py.detach(move || {
        let events = tenhou_xml_to_mjai(&xml)?;
        let mut buf = Vec::new();
        write_mjai_jsonl(&mut buf, &events)?;
        String::from_utf8(buf).map_err(|e| e.to_string())
    })
    .map_err(val_err)
}

#[pyfunction]
fn parse_tenhou_archive_json(py: Python<'_>, line: String) -> PyResult<String> {
    py.detach(move || {
        let game = parse_tenhou_archive_line(&line)?;
        serde_json::to_string(&game).map_err(|e| e.to_string())
    })
    .map_err(val_err)
}

#[pyfunction]
fn mask_mjai_for_seat_jsonl(
    py: Python<'_>,
    jsonl_text: String,
    viewer_seat: usize,
) -> PyResult<String> {
    py.detach(move || {
        let events = parse_mjai_jsonl(&jsonl_text)?;
        let masked = mask_events_for_seat(&events, viewer_seat);
        let mut buf = Vec::new();
        write_mjai_jsonl(&mut buf, &masked)?;
        String::from_utf8(buf).map_err(|e| e.to_string())
    })
    .map_err(val_err)
}

#[pyfunction]
fn deal_fingerprint_jsonl(py: Python<'_>, jsonl_text: String) -> PyResult<Option<String>> {
    py.detach(move || {
        let events = parse_mjai_jsonl(&jsonl_text)?;
        Ok::<_, String>(deal_fingerprint(&events))
    })
    .map_err(val_err)
}

#[pyclass(name = "ReplayJournalWriter", module = "bakkai_arena._native")]
struct NativeJournalWriter {
    writer: JournalWriter<Vec<u8>>,
}

#[pymethods]
impl NativeJournalWriter {
    #[new]
    fn new() -> Self {
        Self {
            writer: JournalWriter::new(Vec::new()),
        }
    }

    fn push_json(&mut self, row_json: &str) -> PyResult<String> {
        let val: serde_json::Value = serde_json::from_str(row_json).map_err(val_err)?;
        self.writer.push(&val).map_err(val_err)
    }

    fn chain_hash(&self) -> String {
        self.writer.chain_hash().to_owned()
    }

    fn status(&self) -> &'static str {
        match self.writer.status() {
            arena_replay::JournalStatus::Idle => "idle",
            arena_replay::JournalStatus::Recording => "recording",
            arena_replay::JournalStatus::Completed => "completed",
            arena_replay::JournalStatus::Aborted => "aborted",
            arena_replay::JournalStatus::Failed => "failed",
        }
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.writer.get_ref())
    }
}

#[pyfunction]
fn verify_replay_journal_json(py: Python<'_>, data: &[u8]) -> PyResult<String> {
    let owned = data.to_vec();
    py.detach(move || {
        let doc = read_journal(Cursor::new(owned))?;
        serde_json::to_string(&doc).map_err(|e| e.to_string())
    })
    .map_err(val_err)
}

#[pyfunction]
fn canonical_digest_json(py: Python<'_>, input: String) -> PyResult<String> {
    py.detach(move || {
        let val = arena_json::parse(input.as_bytes(), 4 * 1024 * 1024, 64)?;
        arena_json::digest(&val).map_err(|e| e.to_string())
    })
    .map_err(val_err)
}

fn parse_split_str(split: &str) -> PyResult<arena_cache::labels::Split> {
    match split {
        "train" => Ok(arena_cache::labels::Split::Train),
        "dev" => Ok(arena_cache::labels::Split::Dev),
        "calibration" => Ok(arena_cache::labels::Split::Calibration),
        "test" => Ok(arena_cache::labels::Split::Test),
        _ => Err(val_err(format!("unknown split: {split}"))),
    }
}

#[pyfunction]
#[pyo3(signature = (
    game_id,
    mjai_jsonl,
    split="train",
    per_kyoku=None,
    stage_per_band=None,
    stage_seed=42,
    stage_slice=0,
    call_response_per_kyoku=0,
    window=256,
    chunk_size=128,
    format_tag="compact-v4",
))]
#[allow(
    clippy::too_many_arguments,
    reason = "MJAI and BKR exporters share the same Python DTB4 sampling options"
)]
fn export_mjai_game_dtb4<'py>(
    py: Python<'py>,
    game_id: &str,
    mjai_jsonl: &str,
    split: &str,
    per_kyoku: Option<usize>,
    stage_per_band: Option<usize>,
    stage_seed: u64,
    stage_slice: usize,
    call_response_per_kyoku: usize,
    window: usize,
    chunk_size: usize,
    format_tag: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let sp = parse_split_str(split)?;
    let gid = game_id.to_owned();
    let jsonl = mjai_jsonl.to_owned();
    let tag = format_tag.to_owned();
    let buf = py
        .detach(move || {
            arena_cache::dtb4::export_mjai_game_dtb4_bytes(
                &gid,
                &jsonl,
                sp,
                per_kyoku,
                stage_per_band,
                stage_seed,
                stage_slice,
                call_response_per_kyoku,
                window,
                chunk_size,
                &tag,
            )
        })
        .map_err(val_err)?;
    Ok(PyBytes::new(py, &buf))
}

#[pyfunction]
#[pyo3(signature = (jsonl_text, split=None, window=256, chunk_size=128, format_tag="compact-v4"))]
fn export_records_dtb4<'py>(
    py: Python<'py>,
    jsonl_text: &str,
    split: Option<&str>,
    window: usize,
    chunk_size: usize,
    format_tag: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let sp = split.map(parse_split_str).transpose()?;
    let jsonl = jsonl_text.to_owned();
    let tag = format_tag.to_owned();
    let buf = py
        .detach(move || {
            arena_cache::dtb4::export_records_dtb4_bytes(&jsonl, sp, window, chunk_size, &tag)
        })
        .map_err(val_err)?;
    Ok(PyBytes::new(py, &buf))
}

// --- Proprietary Binary .bkr (BKR1) Native Functions ---

#[pyfunction]
#[pyo3(signature = (jsonl_text, rule=None, record_pass_meta=false, include_sidecar=false, saki_table_variant=false))]
fn mjai_jsonl_to_bkr_bytes<'py>(
    py: Python<'py>,
    jsonl_text: &str,
    rule: Option<PyGameRule>,
    record_pass_meta: bool,
    include_sidecar: bool,
    saki_table_variant: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let text = jsonl_text.to_owned();
    let r = rule.map(|x| x.inner);
    let cfg = BkrRecorderConfig {
        record_pass_meta,
        include_sidecar,
        sidecar_preserves_aka: false,
        saki_table_variant,
    };
    let buf = py
        .detach(move || -> Result<Vec<u8>, String> {
            let events = parse_mjai_jsonl(&text)?;
            let doc = mjai_to_bkr(&events, r, cfg)?;
            doc.to_bytes()
        })
        .map_err(val_err)?;
    Ok(PyBytes::new(py, &buf))
}

#[pyfunction]
#[pyo3(signature = (xml_text, record_pass_meta=false, include_sidecar=false))]
fn tenhou_xml_to_bkr_bytes<'py>(
    py: Python<'py>,
    xml_text: &str,
    record_pass_meta: bool,
    include_sidecar: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let xml = xml_text.to_owned();
    let cfg = BkrRecorderConfig {
        record_pass_meta,
        include_sidecar,
        sidecar_preserves_aka: false,
        saki_table_variant: false,
    };
    let buf = py
        .detach(move || -> Result<Vec<u8>, String> {
            let doc = tenhou_xml_to_bkr(&xml, cfg)?;
            doc.to_bytes()
        })
        .map_err(val_err)?;
    Ok(PyBytes::new(py, &buf))
}

#[pyfunction]
fn bkr_bytes_to_mjai_jsonl(py: Python<'_>, bkr_bytes: &[u8]) -> PyResult<String> {
    let raw = bkr_bytes.to_vec();
    py.detach(move || -> Result<String, String> {
        let doc = BkrDocument::from_bytes(&raw)?;
        let events = bkr_to_mjai(&doc)?;
        let mut out = Vec::new();
        write_mjai_jsonl(&mut out, &events)?;
        String::from_utf8(out).map_err(|e| e.to_string())
    })
    .map_err(val_err)
}

#[pyfunction]
fn bkr_decode_json(py: Python<'_>, bkr_bytes: &[u8]) -> PyResult<String> {
    let raw = bkr_bytes.to_vec();
    py.detach(move || -> Result<String, String> {
        let doc = BkrDocument::from_bytes(&raw)?;
        serde_json::to_string(&doc).map_err(|e| e.to_string())
    })
    .map_err(val_err)
}

#[pyfunction]
fn bkr_seek_state_json(
    py: Python<'_>,
    bkr_bytes: &[u8],
    kyoku_idx: usize,
    event_idx: usize,
) -> PyResult<String> {
    let raw = bkr_bytes.to_vec();
    py.detach(move || -> Result<String, String> {
        let doc = BkrDocument::from_bytes(&raw)?;
        let state = doc.seek_state(kyoku_idx, event_idx)?;
        let sc = state.snapshot_sidecar(state.last_actor, 0, 0xFF, 0xFF, 0);
        let np = state.num_players as usize;
        let rivers: Vec<Vec<serde_json::Value>> = state.rivers[..np]
            .iter()
            .map(|r| {
                r.iter()
                    .map(|&(tid, tsumogiri, riichi)| {
                        serde_json::json!({
                            "tid": tid,
                            "tsumogiri": tsumogiri,
                            "riichi": riichi,
                        })
                    })
                    .collect()
            })
            .collect();
        let payload = serde_json::json!({
            "numPlayers": state.num_players,
            "kyokuIdx": state.kyoku_idx,
            "eventIdx": state.event_idx,
            "roundWind": state.round_wind,
            "handNumber": state.hand_number,
            "dealer": state.dealer,
            "honba": state.honba,
            "riichiSticks": state.riichi_sticks,
            "scores": &state.scores[..np],
            "turnCount": state.turn_count,
            "liveWallRemaining": state.live_wall_remaining,
            "normalDraws": state.normal_draws,
            "rinshanDraws": state.rinshan_draws,
            "doraIndicators": &state.dora_indicators[..state.dora_count as usize],
            "concealedTids": &state.concealed_tids[..np],
            "handsBase5": &sc.hands_base5[..np],
            "publicUnseenBase5": sc.public_unseen_base5,
            "presentMasks64": &sc.present_masks64[..np],
            "waitMasks64": &sc.wait_masks64[..np],
            "safeMasks64": &sc.safe_masks64[..np],
            "ponMasks64": &sc.pon_masks64[..np],
            "chiMasks64": &sc.chi_masks64[..np],
            "kanMasks64": &sc.kan_masks64[..np],
            "exhaustedMask64": sc.exhausted_mask64,
            "rivers": rivers,
        });
        serde_json::to_string(&payload).map_err(|e| e.to_string())
    })
    .map_err(val_err)
}

#[pyfunction]
#[pyo3(signature = (bkr_bytes, preserve_aka_actions=false))]
fn bkr_with_sidecar_bytes<'py>(
    py: Python<'py>,
    bkr_bytes: &[u8],
    preserve_aka_actions: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let raw = bkr_bytes.to_vec();
    let out = py
        .detach(move || -> Result<Vec<u8>, String> {
            let doc = BkrDocument::from_bytes(&raw)?;
            doc.with_sidecar(preserve_aka_actions)?.to_bytes()
        })
        .map_err(val_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn bkr_without_sidecar_bytes<'py>(
    py: Python<'py>,
    bkr_bytes: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let raw = bkr_bytes.to_vec();
    let out = py
        .detach(move || -> Result<Vec<u8>, String> {
            let doc = BkrDocument::from_bytes(&raw)?;
            doc.without_sidecar().to_bytes()
        })
        .map_err(val_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (bkr_bytes, preserve_aka_actions=false))]
fn bkr_extract_sidecar_bytes<'py>(
    py: Python<'py>,
    bkr_bytes: &[u8],
    preserve_aka_actions: bool,
) -> PyResult<(Bound<'py, PyBytes>, usize)> {
    let raw = bkr_bytes.to_vec();
    let (buf, count) = py
        .detach(move || -> Result<(Vec<u8>, usize), String> {
            let doc = BkrDocument::from_bytes(&raw)?;
            let frames = doc.materialize_sidecar_frames(preserve_aka_actions)?;
            let count = frames.len();
            Ok((sidecar_frames_to_raw_bytes(&frames), count))
        })
        .map_err(val_err)?;
    Ok((PyBytes::new(py, &buf), count))
}

#[pyfunction]
#[pyo3(signature = (bkr_blobs, preserve_aka_actions=false))]
fn bkr_batch_extract_sidecar_bytes<'py>(
    py: Python<'py>,
    bkr_blobs: Vec<Vec<u8>>,
    preserve_aka_actions: bool,
) -> PyResult<(Bound<'py, PyBytes>, Vec<u32>)> {
    let (flat_buf, offsets) = py
        .detach(move || -> Result<(Vec<u8>, Vec<u32>), String> {
            let decoded: Result<Vec<Vec<u8>>, String> = bkr_blobs
                .into_par_iter()
                .map(|blob| {
                    let doc = BkrDocument::from_bytes(&blob)?;
                    let frames = doc.materialize_sidecar_frames(preserve_aka_actions)?;
                    Ok(sidecar_frames_to_raw_bytes(&frames))
                })
                .collect();
            let parts = decoded?;
            let total_bytes: usize = parts.iter().map(Vec::len).sum();
            let mut flat = Vec::with_capacity(total_bytes);
            let mut offsets = Vec::with_capacity(parts.len() + 1);
            offsets.push(0);
            let mut cur_frames = 0u32;
            for part in parts {
                let nf = (part.len() / SIDECAR_FRAME_BYTES) as u32;
                cur_frames = cur_frames.saturating_add(nf);
                offsets.push(cur_frames);
                flat.extend_from_slice(&part);
            }
            Ok((flat, offsets))
        })
        .map_err(val_err)?;
    Ok((PyBytes::new(py, &flat_buf), offsets))
}

#[pyfunction]
#[pyo3(signature = (
    game_id,
    bkr_bytes,
    split="train",
    per_kyoku=None,
    stage_per_band=None,
    stage_seed=42,
    stage_slice=0,
    call_response_per_kyoku=0,
    window=256,
    chunk_size=128,
    format_tag="compact-v4",
))]
#[allow(
    clippy::too_many_arguments,
    reason = "MJAI and BKR exporters share the same Python DTB4 sampling options"
)]
fn export_bkr_game_dtb4<'py>(
    py: Python<'py>,
    game_id: &str,
    bkr_bytes: &[u8],
    split: &str,
    per_kyoku: Option<usize>,
    stage_per_band: Option<usize>,
    stage_seed: u64,
    stage_slice: usize,
    call_response_per_kyoku: usize,
    window: usize,
    chunk_size: usize,
    format_tag: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let sp = parse_split_str(split)?;
    let gid = game_id.to_owned();
    let raw = bkr_bytes.to_vec();
    let tag = format_tag.to_owned();
    let buf = py
        .detach(move || {
            arena_cache::dtb4::export_bkr_game_dtb4_bytes(
                &gid,
                &raw,
                sp,
                per_kyoku,
                stage_per_band,
                stage_seed,
                stage_slice,
                call_response_per_kyoku,
                window,
                chunk_size,
                &tag,
            )
        })
        .map_err(val_err)?;
    Ok(PyBytes::new(py, &buf))
}

#[pyfunction]
#[pyo3(signature = (xml_text, record_pass_meta=false, include_sidecar=false))]
fn tenhou_sanma_xml_to_bkr_bytes<'py>(
    py: Python<'py>,
    xml_text: &str,
    record_pass_meta: bool,
    include_sidecar: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let xml = xml_text.to_owned();
    let cfg = BkrRecorderConfig {
        record_pass_meta,
        include_sidecar,
        sidecar_preserves_aka: false,
        saki_table_variant: false,
    };
    let buf = py
        .detach(move || -> Result<Vec<u8>, String> {
            let doc = tenhou_xml_to_bkr_sanma_hanchan_aka(&xml, cfg)?;
            doc.to_bytes()
        })
        .map_err(val_err)?;
    Ok(PyBytes::new(py, &buf))
}

#[pyfunction]
#[pyo3(signature = (
    game_id,
    bkr_bytes,
    split="train",
    per_kyoku=None,
    call_response_per_kyoku=2,
    window=160,
    chunk_size=128,
    seed=42,
    format_tag="compact-v5-sanma"
))]
#[allow(
    clippy::too_many_arguments,
    reason = "BKR and XML exporters share the same Python DTB5 sampling options"
)]
fn export_bkr_sanma_dtb5<'py>(
    py: Python<'py>,
    game_id: &str,
    bkr_bytes: &[u8],
    split: &str,
    per_kyoku: Option<usize>,
    call_response_per_kyoku: usize,
    window: usize,
    chunk_size: usize,
    seed: u64,
    format_tag: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let sp = parse_split_str(split)?;
    let gid = game_id.to_owned();
    let raw = bkr_bytes.to_vec();
    let tag = format_tag.to_owned();
    let opts = arena_cache::sanma_bkr_export::SanmaExportOptions {
        split: sp,
        window,
        chunk_size,
        per_kyoku,
        call_response_per_kyoku,
        seed,
    };
    let (buf, _) = py
        .detach(move || {
            arena_cache::sanma_bkr_export::export_bkr_sanma_dtb5_bytes(&gid, &raw, opts, &tag)
        })
        .map_err(val_err)?;
    Ok(PyBytes::new(py, &buf))
}

#[pyfunction]
#[pyo3(signature = (
    game_id,
    xml_text,
    split="train",
    per_kyoku=None,
    call_response_per_kyoku=2,
    window=160,
    chunk_size=128,
    seed=42,
    format_tag="compact-v5-sanma"
))]
#[allow(
    clippy::too_many_arguments,
    reason = "BKR and XML exporters share the same Python DTB5 sampling options"
)]
fn export_xml_sanma_dtb5<'py>(
    py: Python<'py>,
    game_id: &str,
    xml_text: &str,
    split: &str,
    per_kyoku: Option<usize>,
    call_response_per_kyoku: usize,
    window: usize,
    chunk_size: usize,
    seed: u64,
    format_tag: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let sp = parse_split_str(split)?;
    let gid = game_id.to_owned();
    let xml = xml_text.to_owned();
    let tag = format_tag.to_owned();
    let opts = arena_cache::sanma_bkr_export::SanmaExportOptions {
        split: sp,
        window,
        chunk_size,
        per_kyoku,
        call_response_per_kyoku,
        seed,
    };
    let (buf, _) = py
        .detach(move || {
            arena_cache::sanma_bkr_export::export_xml_sanma_dtb5_bytes(&gid, &xml, opts, &tag)
        })
        .map_err(val_err)?;
    Ok(PyBytes::new(py, &buf))
}

// --- Server-less Steam P2P Anti-Cheat & Host-Disconnect Failover ---

#[pyclass(name = "NativeP2pSession", module = "bakkai_arena._native")]
struct NativeP2pSession {
    session: P2pMatchSession,
    rng: StdRng,
}

#[pymethods]
impl NativeP2pSession {
    #[new]
    #[pyo3(signature = (match_id="steam-p2p-room", num_players=4, round_mode="single", rule=None, human_seats=None, seed=None))]
    fn new(
        py: Python<'_>,
        match_id: &str,
        num_players: u8,
        round_mode: &str,
        rule: Option<PyGameRule>,
        human_seats: Option<Vec<u8>>,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let resolved_rule = rule.map_or_else(
            || {
                if num_players == 3 {
                    GameRule::default_sanma_tenhou()
                } else {
                    GameRule::default_tenhou()
                }
            },
            |r| r.inner,
        );
        let humans = human_seats.unwrap_or_else(|| (0..num_players).collect());
        let mid = match_id.to_owned();
        let rm = round_mode.to_owned();
        py.detach(move || {
            let mut rng = match seed {
                Some(s) => StdRng::seed_from_u64(s),
                None => StdRng::from_rng(&mut rand::rng()),
            };
            let session =
                P2pMatchSession::new_table(mid, num_players, &rm, resolved_rule, &humans, &mut rng)
                    .map_err(|e| serde_json::to_string(&e).unwrap_or_else(|_| format!("{e:?}")))?;
            Ok::<_, String>(Self { session, rng })
        })
        .map_err(val_err)
    }

    fn match_id(&self) -> &str {
        &self.session.match_id
    }
    fn epoch(&self) -> u32 {
        self.session.epoch
    }
    fn revision(&self) -> u32 {
        self.session.revision
    }
    fn quorum_threshold(&self) -> usize {
        self.session.quorum_threshold()
    }
    fn online_human_seats(&self) -> Vec<u32> {
        self.session
            .online_human_seats()
            .into_iter()
            .map(u32::from)
            .collect()
    }
    fn integrity_mode(&self) -> &'static str {
        self.session.integrity_mode.as_str()
    }
    fn crypto_suite(&self) -> &'static str {
        P2P_CRYPTO_SUITE
    }
    fn has_zero_plaintext_wall(&self) -> bool {
        self.session.has_zero_plaintext_wall_in_ram()
    }
    fn current_seat(&self) -> u8 {
        self.session.board.current_seat
    }
    fn scores(&self) -> Vec<i32> {
        self.session.board.scores.clone()
    }
    fn is_done(&self) -> bool {
        self.session.is_done
    }

    fn peer_private_slot_count(&self, seat: u8) -> Option<usize> {
        self.session
            .peers
            .get(&seat)
            .map(|p| p.known_private_slot_count())
    }

    fn slash_log_json(&self) -> PyResult<String> {
        to_json_str(&self.session.slash_log)
    }

    fn current_hand_slots_json(&self, py: Python<'_>, seat: u8) -> PyResult<String> {
        py.detach(|| {
            let slots = self
                .session
                .current_unspent_hand_slots(seat)
                .map_err(|e| serde_json::to_string(&e).unwrap_or_else(|_| format!("{e:?}")))
                .map_err(val_err)?;
            let rows: Vec<serde_json::Value> = slots
                .into_iter()
                .map(|(slot, tid, proof)| {
                    serde_json::json!({
                        "slot": slot,
                        "tid": tid,
                        "unlockScalar": proof.combined_unlock_scalar.as_bytes().to_vec(),
                    })
                })
                .collect();
            to_json_str(&rows)
        })
    }

    fn step_default_json(&mut self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let qc = self
                .session
                .step_default_turn(&mut self.rng)
                .map_err(|e| serde_json::to_string(&e).unwrap_or_else(|_| format!("{e:?}")))
                .map_err(val_err)?;
            to_json_str(&qc)
        })
    }

    #[pyo3(signature = (seat, slot, claimed_tid, unlock_scalar_bytes, tsumogiri=true, declare_riichi=false))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method signature exposed to Python callers; preserves public API"
    )]
    fn submit_discard_json(
        &mut self,
        py: Python<'_>,
        seat: u8,
        slot: u8,
        claimed_tid: u8,
        unlock_scalar_bytes: &[u8],
        tsumogiri: bool,
        declare_riichi: bool,
    ) -> PyResult<String> {
        let Some(sb) = P384ScalarBytes::from_slice(unlock_scalar_bytes) else {
            return Err(val_err(format!(
                "unlock_scalar_bytes must be {P384_SCALAR_BYTES} bytes"
            )));
        };
        py.detach(|| {
            let proof = TileSlotProof {
                slot,
                tid: claimed_tid,
                combined_unlock_scalar: sb,
            };
            let act = self
                .session
                .sign_discard_action(seat, proof, tsumogiri, declare_riichi);
            let qc = self
                .session
                .submit_turn_action(act, &mut self.rng)
                .map_err(|e| serde_json::to_string(&e).unwrap_or_else(|_| format!("{e:?}")))
                .map_err(val_err)?;
            to_json_str(&qc)
        })
    }

    fn disconnect_peer_json(
        &mut self,
        py: Python<'_>,
        crashed_seat: u8,
        voter_seats: Vec<u8>,
    ) -> PyResult<String> {
        py.detach(|| {
            let cert = self
                .session
                .handle_peer_disconnect(crashed_seat, &voter_seats, &mut self.rng)
                .map_err(|e| serde_json::to_string(&e).unwrap_or_else(|_| format!("{e:?}")))
                .map_err(val_err)?;
            to_json_str(&cert)
        })
    }

    fn export_bkr_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let raw = py
            .detach(|| -> Result<Vec<u8>, String> {
                let doc = self.session.export_bkr_document()?;
                doc.to_bytes()
            })
            .map_err(val_err)?;
        Ok(PyBytes::new(py, &raw))
    }
}

#[pymodule]
fn _native(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Core decoupled Arena types
    m.add_class::<py_types::PyMeld>()?;
    m.add_class::<py_types::PyMeldType>()?;
    m.add_class::<py_types::PyWind>()?;
    m.add_class::<py_types::PyConditions>()?;
    m.add_class::<py_types::PyWinResult>()?;
    m.add_class::<py_types::PyScore>()?;
    m.add_class::<py_types::PyHandEvaluator>()?;
    m.add_class::<py_types::PyHandEvaluator3P>()?;
    m.add_class::<py_types::PyGameRule>()?;
    m.add_class::<py_types::PyYaku>()?;
    m.add_class::<py_types::PyActionType>()?;
    m.add_class::<py_types::PyPhase>()?;
    m.add_class::<py_types::PyAction>()?;
    m.add_class::<py_types::PyAction3P>()?;

    // Observations & zero-JSON OnlineV5Tracker
    m.add_class::<py_obs::PyObservation>()?;
    m.add_class::<py_obs::PyObservation3P>()?;
    m.add_class::<py_obs::PyOnlineV5Tracker>()?;

    // Replay loaders & iterators
    m.add_class::<py_replay::PyMjSoulReplay>()?;
    m.add_class::<py_replay::PyMjaiReplay>()?;
    m.add_class::<py_replay::PyLogKyoku>()?;
    m.add_class::<py_replay::PyKyokuIterator>()?;
    m.add_class::<py_replay::PyKyokuStepIterator>()?;
    m.add_class::<py_replay::PyKyokuStepIterator3P>()?;
    m.add_class::<py_replay::PyWinResultContext>()?;
    m.add_class::<py_replay::PyWinResultContextIterator>()?;

    // Single-env & parallel Arena engines
    m.add_class::<riichi_env::RiichiEnv>()?;
    m.add_class::<NativeArenaGame>()?;
    m.add_class::<NativeP2pSession>()?;
    m.add_class::<vec_env_py::NativeVecEnv>()?;
    m.add_class::<vec_env_py::NativeRolloutPool>()?;
    m.add_class::<NativeJournalWriter>()?;
    m.add_class::<duel::NativeDuelMatch>()?;
    m.add_function(wrap_pyfunction!(duel::duel_frozen_presets, m)?)?;
    m.add_function(wrap_pyfunction!(duel::duel_all_presets, m)?)?;
    m.add_function(wrap_pyfunction!(
        duel::duel_public_prefix_canonical_bytes,
        m
    )?)?;

    // Core functions
    m.add_function(wrap_pyfunction!(calculate_score_py, m)?)?;
    m.add_function(wrap_pyfunction!(parse_hand_py, m)?)?;
    m.add_function(wrap_pyfunction!(parse_tile_py, m)?)?;
    m.add_function(wrap_pyfunction!(tid_to_mjai_py, m)?)?;
    m.add_function(wrap_pyfunction!(check_riichi_candidates_py, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_shanten_py, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_shanten_3p_py, m)?)?;
    m.add_function(wrap_pyfunction!(py_types::get_yaku_by_id_py, m)?)?;
    m.add_function(wrap_pyfunction!(py_types::get_all_yaku_py, m)?)?;

    // MahJax LUT & Tactical batch solvers
    m.add_function(wrap_pyfunction!(py_types::mahjax_shanten, m)?)?;
    m.add_function(wrap_pyfunction!(py_types::mahjax_shanten_3p, m)?)?;
    m.add_function(wrap_pyfunction!(py_types::mahjax_wait_mask, m)?)?;
    m.add_function(wrap_pyfunction!(py_types::mahjax_wait_mask_3p, m)?)?;
    m.add_function(wrap_pyfunction!(py_types::mahjax_batch_shanten, m)?)?;
    m.add_function(wrap_pyfunction!(py_types::mahjax_batch_shanten_3p, m)?)?;
    m.add_function(wrap_pyfunction!(py_types::mahjax_batch_ukeire_4p, m)?)?;
    m.add_function(wrap_pyfunction!(py_types::mahjax_export_luts, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_types::compute_deep_self_features_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(py_types::compute_call_lookahead_py, m)?)?;

    // Replay, Journal, Cache & BKR functions
    m.add_function(wrap_pyfunction!(validate_mjai_jsonl, m)?)?;
    m.add_function(wrap_pyfunction!(tenhou_xml_to_mjai_jsonl, m)?)?;
    m.add_function(wrap_pyfunction!(parse_tenhou_archive_json, m)?)?;
    m.add_function(wrap_pyfunction!(mask_mjai_for_seat_jsonl, m)?)?;
    m.add_function(wrap_pyfunction!(deal_fingerprint_jsonl, m)?)?;
    m.add_function(wrap_pyfunction!(verify_replay_journal_json, m)?)?;
    m.add_function(wrap_pyfunction!(canonical_digest_json, m)?)?;
    m.add_function(wrap_pyfunction!(export_mjai_game_dtb4, m)?)?;
    m.add_function(wrap_pyfunction!(export_records_dtb4, m)?)?;
    m.add_function(wrap_pyfunction!(mjai_jsonl_to_bkr_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(tenhou_xml_to_bkr_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(bkr_bytes_to_mjai_jsonl, m)?)?;
    m.add_function(wrap_pyfunction!(bkr_decode_json, m)?)?;
    m.add_function(wrap_pyfunction!(bkr_seek_state_json, m)?)?;
    m.add_function(wrap_pyfunction!(bkr_with_sidecar_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(bkr_without_sidecar_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(bkr_extract_sidecar_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(bkr_batch_extract_sidecar_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(export_bkr_game_dtb4, m)?)?;
    m.add_function(wrap_pyfunction!(tenhou_sanma_xml_to_bkr_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(export_bkr_sanma_dtb5, m)?)?;
    m.add_function(wrap_pyfunction!(export_xml_sanma_dtb5, m)?)?;

    // Native replay analytics & hand-structure operators
    m.add_function(wrap_pyfunction!(py_analytics::count_hand_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(py_analytics::classify_wait_shape, m)?)?;
    m.add_function(wrap_pyfunction!(py_analytics::classify_suji_danger, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_analytics::extract_match_analytics_mjai,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        py_analytics::extract_match_analytics_bkr,
        m
    )?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_or_hash_seed_u64;

    #[test]
    fn parse_or_hash_seed_handles_hex_prefix_and_non_hex() {
        assert_eq!(parse_or_hash_seed_u64("000000000000002a"), 0x2a);
        assert_eq!(parse_or_hash_seed_u64("0x2a"), 0x2a);
        assert_eq!(parse_or_hash_seed_u64("0X2A"), 0x2a);
        let h1 = parse_or_hash_seed_u64("non-hex-seed-alpha");
        let h2 = parse_or_hash_seed_u64("non-hex-seed-beta");
        assert_ne!(h1, 0);
        assert_ne!(h1, h2);
        assert_ne!(parse_or_hash_seed_u64("+2a"), 0x2a);
    }
}
