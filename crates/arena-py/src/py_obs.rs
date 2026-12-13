//! PyO3 bindings for `Observation`, `Observation3P`, and zero-JSON `OnlineV5Tracker`.

use arena_lut::action::Action;
use arena_lut::rule::GameRule;
use arena_lut::types::Meld;
use arena_obs::mjai_select::ParsedMjai;
use arena_obs::v5_tracker::{
    ACTION_SPACE_V5, EV_SEQ_DIM_V5, EV_SEQ_LEN_V5, OnlineV5Tracker, READER_EVENT_DIM, V5Features,
};
use arena_obs::{Observation, Observation3P};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use crate::py_types::{PyAction, PyAction3P, PyGameRule, PyMeld, action_to_dict};

fn val_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

fn f32_slice_to_bytes<'py>(py: Python<'py>, data: &[f32]) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, data.len() * 4, |buf| {
        for (dst, &v) in buf.chunks_exact_mut(4).zip(data.iter()) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    })
}

fn u16_slice_to_bytes<'py>(py: Python<'py>, data: &[u16]) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, data.len() * 2, |buf| {
        for (dst, &v) in buf.chunks_exact_mut(2).zip(data.iter()) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    })
}

fn parse_py_mjai(mjai_data: &Bound<'_, PyAny>) -> Option<ParsedMjai> {
    if let Ok(s) = mjai_data.extract::<String>() {
        return ParsedMjai::from_json_str(&s);
    }
    if let Ok(d) = mjai_data.cast::<PyDict>() {
        let type_str = d
            .get_item("type")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<String>().ok())?;
        let tile_str = d
            .get_item("pai")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<String>().ok())
            .unwrap_or_default();
        let tsumogiri = d
            .get_item("tsumogiri")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<bool>().ok());
        let consumed = d
            .get_item("consumed")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<Vec<String>>().ok());
        return Some(ParsedMjai {
            type_str,
            tile_str,
            tsumogiri,
            consumed,
        });
    }
    None
}

/// Convert `V5Features` into a zero-copy-ready dict of `(bytes, dtype, shape)` descriptors.
pub fn v5_features_to_py<'py>(py: Python<'py>, f: &V5Features) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);

    // b_pre: [34, 104] u8
    let b_pre = PyBytes::new_with(py, 34 * 104, |buf| {
        for (i, row) in f.b_pre.iter().enumerate() {
            buf[i * 104..(i + 1) * 104].copy_from_slice(row);
        }
        Ok(())
    })?;
    d.set_item("b_pre", (b_pre, "u1", vec![34usize, 104]))?;

    // g_pre: [84] f32
    d.set_item(
        "g_pre",
        (f32_slice_to_bytes(py, &f.g_pre)?, "<f4", vec![84usize]),
    )?;

    // ev_seq: [64, 18] u8
    let ev_seq = PyBytes::new_with(py, EV_SEQ_LEN_V5 * EV_SEQ_DIM_V5, |buf| {
        for (i, row) in f.ev_seq.iter().enumerate() {
            buf[i * EV_SEQ_DIM_V5..(i + 1) * EV_SEQ_DIM_V5].copy_from_slice(row);
        }
        Ok(())
    })?;
    d.set_item("ev_seq", (ev_seq, "u1", vec![EV_SEQ_LEN_V5, EV_SEQ_DIM_V5]))?;

    // call_feat: [5, 10] f32
    let cf_bytes = PyBytes::new_with(py, 5 * 10 * 4, |buf| {
        for r in 0..5 {
            for c in 0..10 {
                let off = (r * 10 + c) * 4;
                buf[off..off + 4].copy_from_slice(&f.call_feat[r][c].to_le_bytes());
            }
        }
        Ok(())
    })?;
    d.set_item("call_feat", (cf_bytes, "<f4", vec![5usize, 10]))?;

    // r_tiles: [3, 34, 75] f32
    let rt_bytes = PyBytes::new_with(py, 3 * 34 * 75 * 4, |buf| {
        let mut off = 0usize;
        for opp in f.r_tiles.iter() {
            for t in opp.iter() {
                for &val in t.iter() {
                    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
                    off += 4;
                }
            }
        }
        Ok(())
    })?;
    d.set_item("r_tiles", (rt_bytes, "<f4", vec![3usize, 34, 75]))?;

    // r_ured: [3] f32
    d.set_item(
        "r_ured",
        (f32_slice_to_bytes(py, &f.r_ured)?, "<f4", vec![3usize]),
    )?;

    // opp_stat: [3, 6] f32
    let os_bytes = PyBytes::new_with(py, 3 * 6 * 4, |buf| {
        for o in 0..3 {
            for k in 0..6 {
                let off = (o * 6 + k) * 4;
                buf[off..off + 4].copy_from_slice(&f.opp_stat[o][k].to_le_bytes());
            }
        }
        Ok(())
    })?;
    d.set_item("opp_stat", (os_bytes, "<f4", vec![3usize, 6]))?;

    // opp_is_oya: [3] bool
    let oya_bytes = PyBytes::new(
        py,
        &[
            u8::from(f.opp_is_oya[0]),
            u8::from(f.opp_is_oya[1]),
            u8::from(f.opp_is_oya[2]),
        ],
    );
    d.set_item("opp_is_oya", (oya_bytes, "?", vec![3usize]))?;

    // reader_events: [L, 99] f32
    let rev_len = f.reader_events.len();
    let rev_bytes = PyBytes::new_with(py, rev_len * READER_EVENT_DIM * 4, |buf| {
        let mut off = 0usize;
        for ev in &f.reader_events {
            for &val in ev.iter() {
                buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
                off += 4;
            }
        }
        Ok(())
    })?;
    d.set_item(
        "reader_events",
        (rev_bytes, "<f4", vec![rev_len, READER_EVENT_DIM]),
    )?;

    // mask_46, mask_inf: [46] bool
    let m46 = PyBytes::new_with(py, ACTION_SPACE_V5, |buf| {
        for (dst, &b) in buf.iter_mut().zip(f.mask_46.iter()) {
            *dst = u8::from(b);
        }
        Ok(())
    })?;
    let minf = PyBytes::new_with(py, ACTION_SPACE_V5, |buf| {
        for (dst, &b) in buf.iter_mut().zip(f.mask_inf.iter()) {
            *dst = u8::from(b);
        }
        Ok(())
    })?;
    let km = PyBytes::new_with(py, 34, |buf| {
        for (dst, &b) in buf.iter_mut().zip(f.kan_mask.iter()) {
            *dst = u8::from(b);
        }
        Ok(())
    })?;
    d.set_item("mask_46", (m46, "?", vec![ACTION_SPACE_V5]))?;
    d.set_item("mask_inf", (minf, "?", vec![ACTION_SPACE_V5]))?;
    d.set_item("kan_mask", (km, "?", vec![34usize]))?;
    Ok(d)
}

// ---------------------------------------------------------------------------
// Observation (4P)
// ---------------------------------------------------------------------------

#[pyclass(name = "Observation", module = "bakkai_arena._native", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyObservation {
    pub inner: Observation,
}

impl From<Observation> for PyObservation {
    fn from(inner: Observation) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyObservation {
    #[new]
    #[allow(
        clippy::too_many_arguments,
        reason = "Python callers reconstruct observations from the individual seat and table fields"
    )]
    #[pyo3(signature = (player_id, hands, melds, discards, dora_indicators, scores, riichi_declared, legal_actions, events, honba, riichi_sticks, round_wind, oya, kyoku_index, waits, is_tenpai, riichi_sutehais, last_tedashis, last_discard, drawn_tile=None, forced_tedashi=false, rule=None))]
    pub fn py_new(
        player_id: u8,
        hands: Vec<Vec<u8>>,
        melds: Vec<Vec<PyMeld>>,
        discards: Vec<Vec<u8>>,
        dora_indicators: Vec<u8>,
        scores: Vec<i32>,
        riichi_declared: Vec<bool>,
        legal_actions: Vec<PyAction>,
        events: Vec<String>,
        honba: u8,
        riichi_sticks: u32,
        round_wind: u8,
        oya: u8,
        kyoku_index: u8,
        waits: Vec<u8>,
        is_tenpai: bool,
        riichi_sutehais: Vec<Option<u8>>,
        last_tedashis: Vec<Option<u8>>,
        last_discard: Option<u32>,
        drawn_tile: Option<u8>,
        forced_tedashi: bool,
        rule: Option<PyGameRule>,
    ) -> PyResult<Self> {
        if player_id >= 4 {
            return Err(val_err(format!("player_id {player_id} must be in 0..4")));
        }
        if oya >= 4 {
            return Err(val_err(format!("oya {oya} must be in 0..4")));
        }
        let hands: [Vec<u8>; 4] = hands.try_into().map_err(|_| val_err("expected 4 hands"))?;
        let melds: [Vec<Meld>; 4] = melds
            .into_iter()
            .map(|v| v.into_iter().map(|m| m.inner).collect())
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| val_err("expected 4 melds"))?;
        let discards: [Vec<u8>; 4] = discards
            .try_into()
            .map_err(|_| val_err("expected 4 discards"))?;
        let scores: [i32; 4] = scores
            .try_into()
            .map_err(|_| val_err("expected 4 scores"))?;
        let riichi_declared: [bool; 4] = riichi_declared
            .try_into()
            .map_err(|_| val_err("expected 4 riichi_declared"))?;
        let riichi_sutehais: [Option<u8>; 4] = riichi_sutehais
            .try_into()
            .map_err(|_| val_err("expected 4 riichi_sutehais"))?;
        let last_tedashis: [Option<u8>; 4] = last_tedashis
            .try_into()
            .map_err(|_| val_err("expected 4 last_tedashis"))?;
        let legals: Vec<Action> = legal_actions.into_iter().map(|a| a.inner).collect();
        let mut obs = Observation::new_with_rule(
            player_id,
            hands,
            melds,
            discards,
            dora_indicators,
            scores,
            riichi_declared,
            legals,
            events,
            honba,
            riichi_sticks,
            round_wind,
            oya,
            kyoku_index,
            waits,
            is_tenpai,
            riichi_sutehais,
            last_tedashis,
            last_discard,
            drawn_tile,
            rule.map_or_else(GameRule::default_tenhou, |r| r.inner),
        );
        obs.forced_tedashi = forced_tedashi;
        Ok(Self { inner: obs })
    }

    #[getter]
    fn player_id(&self) -> u8 {
        self.inner.player_id
    }
    #[getter]
    fn hands(&self) -> Vec<Vec<u32>> {
        self.inner.hands.to_vec()
    }
    #[getter]
    fn hand(&self) -> Vec<u32> {
        self.inner.hand().to_vec()
    }
    #[getter]
    fn melds(&self) -> Vec<Vec<PyMeld>> {
        self.inner
            .melds
            .iter()
            .map(|ms| ms.iter().cloned().map(PyMeld::from).collect())
            .collect()
    }
    #[getter]
    fn discards(&self) -> Vec<Vec<u32>> {
        self.inner.discards.to_vec()
    }
    #[getter]
    fn dora_indicators(&self) -> Vec<u32> {
        self.inner.dora_indicators.clone()
    }
    #[getter]
    fn scores(&self) -> Vec<i32> {
        self.inner.scores.to_vec()
    }
    #[getter]
    fn riichi_declared(&self) -> Vec<bool> {
        self.inner.riichi_declared.to_vec()
    }
    #[getter]
    fn honba(&self) -> u8 {
        self.inner.honba
    }
    #[getter]
    fn riichi_sticks(&self) -> u32 {
        self.inner.riichi_sticks
    }
    #[getter]
    fn round_wind(&self) -> u8 {
        self.inner.round_wind
    }
    #[getter]
    fn oya(&self) -> u8 {
        self.inner.oya
    }
    #[getter]
    fn kyoku_index(&self) -> u8 {
        self.inner.kyoku_index
    }
    #[getter]
    fn waits(&self) -> Vec<u32> {
        self.inner.waits.iter().map(|&x| u32::from(x)).collect()
    }
    #[getter]
    fn is_tenpai(&self) -> bool {
        self.inner.is_tenpai
    }
    #[getter]
    fn action_space_size(&self) -> usize {
        self.inner.action_space_size()
    }
    #[getter]
    fn drawn_tile(&self) -> Option<u8> {
        self.inner.drawn_tile
    }
    #[getter]
    fn last_discard(&self) -> Option<u32> {
        self.inner.last_discard
    }
    #[getter]
    fn forced_tedashi(&self) -> bool {
        self.inner.forced_tedashi
    }
    #[getter]
    fn rule(&self) -> PyGameRule {
        self.inner.rule.into()
    }

    #[getter]
    pub fn events<'py>(&self, py: Python<'py>) -> PyResult<Vec<Py<PyAny>>> {
        let json = py.import("json")?;
        let loads = json.getattr("loads")?;
        let mut res = Vec::with_capacity(self.inner.events.len());
        for s in &self.inner.events {
            res.push(loads.call1((s,))?.unbind());
        }
        Ok(res)
    }

    pub fn new_events(&self) -> Vec<String> {
        self.inner.new_events()
    }

    pub fn legal_actions(&self) -> Vec<PyAction> {
        self.inner
            .legal_actions_method()
            .into_iter()
            .map(PyAction::from)
            .collect()
    }

    pub fn mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.mask())
    }

    pub fn find_action(&self, action_id: usize) -> Option<PyAction> {
        self.inner.find_action(action_id).map(PyAction::from)
    }

    pub fn select_action_from_mjai(&self, mjai_data: &Bound<'_, PyAny>) -> Option<PyAction> {
        let parsed = parse_py_mjai(mjai_data)?;
        self.inner
            .select_action_from_parsed(&parsed)
            .map(PyAction::from)
    }

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("player_id", self.inner.player_id)?;
        dict.set_item("hands", self.inner.hands.to_vec())?;
        let melds_py = PyList::empty(py);
        for p_melds in &self.inner.melds {
            let items: PyResult<Vec<_>> = p_melds
                .iter()
                .map(|m| PyMeld::from(m.clone()).into_pyobject(py))
                .collect();
            let p_list = PyList::new(py, items?)?;
            melds_py.append(p_list)?;
        }
        dict.set_item("melds", melds_py)?;
        dict.set_item("discards", self.inner.discards.to_vec())?;
        dict.set_item("dora_indicators", self.inner.dora_indicators.clone())?;
        dict.set_item("scores", self.inner.scores.to_vec())?;
        dict.set_item("riichi_declared", self.inner.riichi_declared.to_vec())?;
        let actions_py = PyList::empty(py);
        for a in &self.inner._legal_actions {
            actions_py.append(action_to_dict(py, a)?)?;
        }
        dict.set_item("legal_actions", actions_py)?;
        dict.set_item("events", self.inner.events.clone())?;
        dict.set_item("honba", self.inner.honba)?;
        dict.set_item("riichi_sticks", self.inner.riichi_sticks)?;
        dict.set_item("round_wind", self.inner.round_wind)?;
        dict.set_item("oya", self.inner.oya)?;
        Ok(dict)
    }

    pub fn serialize_to_base64(&self) -> PyResult<String> {
        self.inner.serialize_to_base64().map_err(val_err)
    }

    #[staticmethod]
    pub fn deserialize_from_base64(s: &str) -> PyResult<Self> {
        Observation::deserialize_from_base64(s)
            .map(Self::from)
            .map_err(val_err)
    }

    pub fn encode<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let data = py.detach(|| self.inner.encode());
        f32_slice_to_bytes(py, &data)
    }

    pub fn encode_extended<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let data = py.detach(|| self.inner.encode_extended());
        f32_slice_to_bytes(py, &data)
    }

    #[pyo3(signature = (decay_rate=None))]
    pub fn encode_discard_history_decay<'py>(
        &self,
        py: Python<'py>,
        decay_rate: Option<f32>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let data = self
            .inner
            .encode_discard_history_decay(decay_rate.unwrap_or(0.2));
        f32_slice_to_bytes(py, &data)
    }

    pub fn encode_furiten_ron_possibility<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_furiten_ron_possibility())
    }

    pub fn encode_yaku_possibility<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_yaku_possibility())
    }

    pub fn encode_shanten_efficiency<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_shanten_efficiency())
    }

    pub fn encode_kawa_overview<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_kawa_overview())
    }

    pub fn encode_fuuro_overview<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_fuuro_overview())
    }

    pub fn encode_ankan_overview<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_ankan_overview())
    }

    pub fn encode_action_availability<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_action_availability())
    }

    pub fn encode_riichi_sutehais<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_riichi_sutehais())
    }

    pub fn encode_last_tedashis<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_last_tedashis())
    }

    pub fn encode_pass_context<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_pass_context())
    }

    pub fn encode_discard_candidates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_discard_candidates())
    }

    #[pyo3(signature = (game_style=1))]
    pub fn encode_seq_sparse<'py>(
        &self,
        py: Python<'py>,
        game_style: u8,
    ) -> PyResult<Bound<'py, PyBytes>> {
        u16_slice_to_bytes(py, &self.inner.encode_seq_sparse(game_style))
    }

    pub fn encode_seq_numeric<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_seq_numeric())
    }

    pub fn encode_seq_progression<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let rows = self.inner.encode_seq_progression();
        let flat: Vec<u16> = rows.into_iter().flat_map(|r| r.into_iter()).collect();
        u16_slice_to_bytes(py, &flat)
    }

    pub fn encode_seq_candidates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let rows = self.inner.encode_seq_candidates();
        let flat: Vec<u16> = rows.into_iter().flat_map(|r| r.into_iter()).collect();
        u16_slice_to_bytes(py, &flat)
    }
}

// ---------------------------------------------------------------------------
// Observation3P
// ---------------------------------------------------------------------------

#[pyclass(
    name = "Observation3P",
    module = "bakkai_arena._native",
    from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyObservation3P {
    pub inner: Observation3P,
}

impl From<Observation3P> for PyObservation3P {
    fn from(inner: Observation3P) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyObservation3P {
    #[getter]
    fn player_id(&self) -> u8 {
        self.inner.player_id
    }
    #[getter]
    fn hands(&self) -> Vec<Vec<u32>> {
        self.inner.hands.to_vec()
    }
    #[getter]
    fn hand(&self) -> Vec<u32> {
        self.inner.hand().to_vec()
    }
    #[getter]
    fn melds(&self) -> Vec<Vec<PyMeld>> {
        self.inner
            .melds
            .iter()
            .map(|ms| ms.iter().cloned().map(PyMeld::from).collect())
            .collect()
    }
    #[getter]
    fn discards(&self) -> Vec<Vec<u32>> {
        self.inner.discards.to_vec()
    }
    #[getter]
    fn dora_indicators(&self) -> Vec<u32> {
        self.inner.dora_indicators.clone()
    }
    #[getter]
    fn scores(&self) -> Vec<i32> {
        self.inner.scores.to_vec()
    }
    #[getter]
    fn riichi_declared(&self) -> Vec<bool> {
        self.inner.riichi_declared.to_vec()
    }
    #[getter]
    fn honba(&self) -> u8 {
        self.inner.honba
    }
    #[getter]
    fn riichi_sticks(&self) -> u32 {
        self.inner.riichi_sticks
    }
    #[getter]
    fn round_wind(&self) -> u8 {
        self.inner.round_wind
    }
    #[getter]
    fn oya(&self) -> u8 {
        self.inner.oya
    }
    #[getter]
    fn kyoku_index(&self) -> u8 {
        self.inner.kyoku_index
    }
    #[getter]
    fn waits(&self) -> Vec<u32> {
        self.inner.waits.iter().map(|&x| u32::from(x)).collect()
    }
    #[getter]
    fn is_tenpai(&self) -> bool {
        self.inner.is_tenpai
    }
    #[getter]
    fn action_space_size(&self) -> usize {
        self.inner.action_space_size()
    }
    #[getter]
    fn drawn_tile(&self) -> Option<u8> {
        self.inner.drawn_tile
    }
    #[getter]
    fn last_discard(&self) -> Option<u32> {
        self.inner.last_discard
    }
    #[getter]
    fn forced_tedashi(&self) -> bool {
        self.inner.forced_tedashi
    }
    #[getter]
    fn kita_tiles(&self) -> Vec<Vec<u32>> {
        self.inner.kita_tiles.to_vec()
    }
    #[getter]
    fn rule(&self) -> PyGameRule {
        self.inner.rule.into()
    }

    #[getter]
    pub fn events<'py>(&self, py: Python<'py>) -> PyResult<Vec<Py<PyAny>>> {
        let json = py.import("json")?;
        let loads = json.getattr("loads")?;
        let mut res = Vec::with_capacity(self.inner.events.len());
        for s in &self.inner.events {
            res.push(loads.call1((s,))?.unbind());
        }
        Ok(res)
    }

    pub fn new_events(&self) -> Vec<String> {
        self.inner.new_events()
    }

    pub fn legal_actions(&self) -> Vec<PyAction3P> {
        self.inner
            .legal_actions_method()
            .into_iter()
            .map(PyAction3P::from)
            .collect()
    }

    pub fn mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.mask())
    }

    pub fn find_action(&self, action_id: usize) -> Option<PyAction3P> {
        self.inner.find_action(action_id).map(PyAction3P::from)
    }

    pub fn select_action_from_mjai(&self, mjai_data: &Bound<'_, PyAny>) -> Option<PyAction3P> {
        let parsed = parse_py_mjai(mjai_data)?;
        self.inner
            .select_action_from_parsed(&parsed)
            .map(PyAction3P::from)
    }

    pub fn serialize_to_base64(&self) -> PyResult<String> {
        self.inner.serialize_to_base64().map_err(val_err)
    }

    #[staticmethod]
    pub fn deserialize_from_base64(s: &str) -> PyResult<Self> {
        Observation3P::deserialize_from_base64(s)
            .map(Self::from)
            .map_err(val_err)
    }

    pub fn encode<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let data = py.detach(|| self.inner.encode());
        f32_slice_to_bytes(py, &data)
    }

    pub fn encode_extended<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let data = py.detach(|| self.inner.encode_extended());
        f32_slice_to_bytes(py, &data)
    }

    #[pyo3(signature = (decay_rate=None))]
    pub fn encode_discard_history_decay<'py>(
        &self,
        py: Python<'py>,
        decay_rate: Option<f32>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(
            py,
            &self
                .inner
                .encode_discard_history_decay(decay_rate.unwrap_or(0.2)),
        )
    }

    pub fn encode_furiten_ron_possibility<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_furiten_ron_possibility())
    }

    pub fn encode_yaku_possibility<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_yaku_possibility())
    }

    pub fn encode_shanten_efficiency<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_shanten_efficiency())
    }

    pub fn encode_kawa_overview<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_kawa_overview())
    }

    pub fn encode_fuuro_overview<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_fuuro_overview())
    }

    pub fn encode_ankan_overview<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_ankan_overview())
    }

    pub fn encode_action_availability<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_action_availability())
    }

    pub fn encode_riichi_sutehais<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_riichi_sutehais())
    }

    pub fn encode_last_tedashis<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_last_tedashis())
    }

    pub fn encode_pass_context<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_pass_context())
    }

    pub fn encode_discard_candidates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        f32_slice_to_bytes(py, &self.inner.encode_discard_candidates())
    }
}

// ---------------------------------------------------------------------------
// OnlineV5Tracker
// ---------------------------------------------------------------------------

#[pyclass(name = "OnlineV5Tracker", module = "bakkai_arena._native")]
pub struct PyOnlineV5Tracker {
    pub inner: OnlineV5Tracker,
}

#[pymethods]
impl PyOnlineV5Tracker {
    #[new]
    pub fn py_new(seat: u8) -> PyResult<Self> {
        if seat >= 4 {
            return Err(val_err(format!("seat {seat} must be in 0..4")));
        }
        Ok(Self {
            inner: OnlineV5Tracker::new(seat),
        })
    }

    pub fn reset_hand(&mut self) {
        self.inner.reset_hand();
    }

    pub fn feed_mjai_str(&mut self, json_str: &str) -> bool {
        self.inner.feed_mjai_str(json_str)
    }

    pub fn feed_mjai_batch(&mut self, py: Python<'_>, lines: Vec<String>) -> usize {
        py.detach(|| {
            let mut applied = 0usize;
            for line in &lines {
                if self.inner.feed_mjai_str(line) {
                    applied += 1;
                }
            }
            applied
        })
    }

    #[pyo3(signature = (legal_actions, rule=None))]
    pub fn prepare_decision<'py>(
        &self,
        py: Python<'py>,
        legal_actions: Vec<PyAction>,
        rule: Option<PyGameRule>,
    ) -> PyResult<(Option<PyAction>, Option<Bound<'py, PyDict>>)> {
        let legals: Vec<Action> = legal_actions.into_iter().map(|a| a.inner).collect();
        let r = rule.map_or_else(GameRule::default_tenhou, |x| x.inner);
        let payload = py.detach(|| self.inner.prepare_decision(&legals, &r));
        let imm = payload.immediate_action.map(PyAction::from);
        let feat = match payload.features {
            Some(ref f) => Some(v5_features_to_py(py, f)?),
            None => None,
        };
        Ok((imm, feat))
    }

    #[pyo3(signature = (mask_46, kan_mask=None))]
    pub fn build_features<'py>(
        &self,
        py: Python<'py>,
        mask_46: Vec<bool>,
        kan_mask: Option<Vec<bool>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if mask_46.len() != ACTION_SPACE_V5 {
            return Err(val_err("mask_46 must have length 46"));
        }
        let mut m46 = [false; ACTION_SPACE_V5];
        m46.copy_from_slice(&mask_46);
        let mut km = [false; 34];
        if let Some(k) = kan_mask {
            if k.len() != 34 {
                return Err(val_err("kan_mask must have length 34"));
            }
            km.copy_from_slice(&k);
        }
        let feat = py.detach(|| self.inner.build_features_from_mask(m46, km));
        v5_features_to_py(py, &feat)
    }

    #[getter]
    fn seat(&self) -> u8 {
        self.inner.seat
    }
    #[getter]
    fn oya(&self) -> u8 {
        self.inner.oya
    }
    #[getter]
    fn bakaze_idx(&self) -> u8 {
        self.inner.bakaze_idx
    }
    #[getter]
    fn kyoku(&self) -> u8 {
        self.inner.kyoku
    }
    #[getter]
    fn honba(&self) -> u8 {
        self.inner.honba
    }
    #[getter]
    fn kyotaku(&self) -> u32 {
        self.inner.kyotaku
    }
    #[getter]
    fn scores(&self) -> [i32; 4] {
        self.inner.scores
    }
    #[getter]
    fn wall_rem(&self) -> i32 {
        self.inner.wall_rem
    }
    #[getter]
    fn counts34(&self) -> Vec<u32> {
        self.inner.counts34.iter().map(|&x| u32::from(x)).collect()
    }
}
