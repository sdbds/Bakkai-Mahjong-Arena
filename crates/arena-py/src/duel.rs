//! Thin PyO3 bindings exposing frozen two-player duel presets to local Python bots.
//!
//! Never exposes `open_unfrozen_for_test` or private `AuditRecord` walls/seeds to Python callbacks.

use arena_engine::duel::{
    DuelAction, DuelMatch, DuelPreset, DuelSeat, RequestId, Wall136, WallFeed,
};
use arena_replay::duel::{
    parse_public_record_json, public_prefix_canonical_bytes, public_record_to_canonical_bytes,
    public_replay, seal,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn val_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

fn parse_seat(seat: u8) -> PyResult<DuelSeat> {
    DuelSeat::from_index(seat as usize)
        .ok_or_else(|| PyValueError::new_err(format!("invalid duel seat {seat}; expected 0 or 1")))
}

/// Thin PyO3 wrapper around `DuelMatch::open` (frozen public presets only).
#[pyclass(name = "NativeDuelMatch", module = "bakkai_arena._native")]
pub struct NativeDuelMatch {
    inner: Option<DuelMatch>,
}

impl NativeDuelMatch {
    fn as_ref(&self) -> PyResult<&DuelMatch> {
        self.inner
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("duel match has already been finalized"))
    }

    fn as_mut(&mut self) -> PyResult<&mut DuelMatch> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("duel match has already been finalized"))
    }
}

#[pymethods]
impl NativeDuelMatch {
    #[new]
    #[pyo3(signature = (preset_id, seed=None, walls=None))]
    fn new(
        preset_id: &str,
        seed: Option<u64>,
        walls: Option<Vec<Vec<u8>>>,
    ) -> PyResult<Self> {
        let preset = DuelPreset::from_id(preset_id).map_err(val_err)?;
        let feed = if let Some(raw_walls) = walls {
            let mut parsed = Vec::with_capacity(raw_walls.len());
            for w in raw_walls {
                parsed.push(Wall136::try_from_u8_slice(&w).map_err(val_err)?.0);
            }
            WallFeed::Fixed(parsed)
        } else {
            let eff_seed = seed.unwrap_or_else(rand::random::<u64>);
            WallFeed::Seeded(eff_seed)
        };
        // Strictly enforces DuelPreset::is_frozen()!
        let m = DuelMatch::open(preset, feed).map_err(val_err)?;
        Ok(Self { inner: Some(m) })
    }

    fn preset_id(&self) -> PyResult<&'static str> {
        Ok(self.as_ref()?.preset_id())
    }

    fn is_finished(&self) -> PyResult<bool> {
        Ok(self.as_ref()?.is_finished())
    }

    fn is_in_settlement(&self) -> PyResult<bool> {
        Ok(self.as_ref()?.is_in_settlement())
    }

    fn active_elapsed_ms(&self) -> PyResult<u64> {
        Ok(self.as_ref()?.active_elapsed_ms())
    }

    fn public_view_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.as_ref()?.public_view()).map_err(val_err)
    }

    fn seat_view_json(&self, seat: u8) -> PyResult<String> {
        let s = parse_seat(seat)?;
        serde_json::to_string(&self.as_ref()?.view(s)).map_err(val_err)
    }

    fn request_json(&self, seat: u8) -> PyResult<Option<String>> {
        let s = parse_seat(seat)?;
        match self.as_ref()?.request(s) {
            Some(req) => Ok(Some(serde_json::to_string(&req).map_err(val_err)?)),
            None => Ok(None),
        }
    }

    fn submit_json(&mut self, seat: u8, request_id_json: &str, action_json: &str) -> PyResult<()> {
        let s = parse_seat(seat)?;
        let req_id: RequestId = serde_json::from_str(request_id_json).map_err(val_err)?;
        let action: DuelAction = serde_json::from_str(action_json).map_err(val_err)?;
        self.as_mut()?.submit(s, req_id, action).map_err(val_err)
    }

    fn timeout_json(&mut self, seat: u8, request_id_json: &str) -> PyResult<()> {
        let s = parse_seat(seat)?;
        let req_id: RequestId = serde_json::from_str(request_id_json).map_err(val_err)?;
        self.as_mut()?.timeout(s, req_id).map_err(val_err)
    }

    fn advance_active_ms(&mut self, delta_ms: u64) -> PyResult<()> {
        self.as_mut()?.advance_active_ms(delta_ms).map_err(val_err)
    }

    fn advance_settlement(&mut self) -> PyResult<()> {
        self.as_mut()?.advance_settlement().map_err(val_err)
    }

    /// Finalize the match, seal and verify its private referee audit trail internally,
    /// and return ONLY `(settlement_json, public_replay_json)` (never leaks walls or audit archive).
    fn finish_public_replay_json(&mut self) -> PyResult<(String, String)> {
        let (result, trail) = self.as_mut()?.finish().map_err(val_err)?;
        let audit = seal(trail).map_err(val_err)?;
        let pub_rec = public_replay(&audit).map_err(val_err)?;
        let res_json = serde_json::to_string(&result).map_err(val_err)?;
        let pub_bytes = public_record_to_canonical_bytes(&pub_rec).map_err(val_err)?;
        let pub_json = String::from_utf8(pub_bytes).map_err(val_err)?;
        self.inner = None;
        Ok((res_json, pub_json))
    }
}

#[pyfunction]
pub fn duel_frozen_presets() -> Vec<&'static str> {
    DuelPreset::ALL
        .into_iter()
        .filter(|p| p.is_frozen())
        .map(|p| p.id())
        .collect()
}

#[pyfunction]
pub fn duel_all_presets() -> Vec<&'static str> {
    DuelPreset::ALL.into_iter().map(|p| p.id()).collect()
}

#[pyfunction]
pub fn duel_public_prefix_canonical_bytes<'py>(
    py: Python<'py>,
    public_record_json: &str,
    event_count: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let rec = parse_public_record_json(public_record_json).map_err(val_err)?;
    let bytes = public_prefix_canonical_bytes(&rec, event_count).map_err(val_err)?;
    Ok(PyBytes::new(py, &bytes))
}
