//! PyO3 bindings for `arena-replay::legacy_replay` (`MjaiReplay`, `MjSoulReplay`, `Kyoku`,
//! `KyokuStepIterator`, `KyokuStepIterator3P`, `WinResultContext`, `WinResultContextIterator`).

use arena_engine::replay_types::LogAction;
use arena_lut::types::MeldType;
use arena_replay::legacy_replay::{
    KyokuStepIter, KyokuStepIter3P, KyokuStepIter4P, LogKyoku, MjSoulReplay, MjaiReplay,
    TileConverter, WinResultContext, WinResultContextIterator,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::py_obs::{PyObservation, PyObservation3P};
use crate::py_types::{
    PyAction, PyAction3P, PyConditions, PyGameRule, PyHandEvaluator, PyMeld, PyWinResult,
};

fn val_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

#[pyclass(name = "WinResultContext", module = "bakkai_arena._native")]
pub struct PyWinResultContext {
    pub inner: WinResultContext,
}

#[pymethods]
impl PyWinResultContext {
    #[getter]
    pub fn seat(&self) -> u8 {
        self.inner.seat
    }
    #[getter]
    pub fn tiles(&self) -> Vec<u32> {
        self.inner.tiles.iter().map(|&t| u32::from(t)).collect()
    }
    #[getter]
    pub fn melds(&self) -> Vec<PyMeld> {
        self.inner.melds.iter().cloned().map(PyMeld::from).collect()
    }
    #[getter]
    pub fn agari_tile(&self) -> u32 {
        u32::from(self.inner.agari_tile)
    }
    #[getter]
    pub fn dora_indicators(&self) -> Vec<u32> {
        self.inner
            .dora_indicators
            .iter()
            .map(|&t| u32::from(t))
            .collect()
    }
    #[getter]
    pub fn ura_indicators(&self) -> Vec<u32> {
        self.inner
            .ura_indicators
            .iter()
            .map(|&t| u32::from(t))
            .collect()
    }
    #[getter]
    pub fn conditions(&self) -> PyConditions {
        self.inner.conditions.into()
    }
    #[getter]
    pub fn expected_yaku(&self) -> Vec<u32> {
        self.inner.expected_yaku.clone()
    }
    #[getter]
    pub fn expected_han(&self) -> u32 {
        self.inner.expected_han
    }
    #[getter]
    pub fn expected_fu(&self) -> u32 {
        self.inner.expected_fu
    }
    #[getter]
    pub fn actual(&self) -> PyWinResult {
        self.inner.actual.clone().into()
    }

    pub fn create_calculator(&self) -> PyHandEvaluator {
        PyHandEvaluator {
            inner: self.inner.create_calculator(),
        }
    }

    #[pyo3(signature = (calculator, conditions=None))]
    pub fn calculate(
        &self,
        calculator: &PyHandEvaluator,
        conditions: Option<PyConditions>,
    ) -> PyWinResult {
        self.inner
            .calculate(&calculator.inner, conditions.map(|c| c.inner))
            .into()
    }
}

#[pyclass(name = "WinResultContextIterator", module = "bakkai_arena._native")]
pub struct PyWinResultContextIterator {
    inner: WinResultContextIterator,
}

#[pymethods]
impl PyWinResultContextIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<PyWinResultContext> {
        slf.inner
            .do_next()
            .map(|inner| PyWinResultContext { inner })
    }
}

#[pyclass(name = "KyokuStepIterator", module = "bakkai_arena._native")]
pub struct PyKyokuStepIterator {
    inner: KyokuStepIter4P,
}

#[pymethods]
impl PyKyokuStepIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let next = slf.inner.next_step().map_err(val_err)?;
        let Some((pid, obs, act)) = next else {
            return Ok(None);
        };
        let py = slf.py();
        let py_obs = PyObservation::from(obs);
        let py_act = PyAction::from(act);
        if slf.inner.filter_seat.is_some() {
            Ok(Some((py_obs, py_act).into_pyobject(py)?.unbind().into()))
        } else {
            Ok(Some(
                (pid, py_obs, py_act).into_pyobject(py)?.unbind().into(),
            ))
        }
    }
}

#[pyclass(name = "KyokuStepIterator3P", module = "bakkai_arena._native")]
pub struct PyKyokuStepIterator3P {
    inner: KyokuStepIter3P,
}

#[pymethods]
impl PyKyokuStepIterator3P {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let next = slf.inner.next_step().map_err(val_err)?;
        let Some((pid, obs, act)) = next else {
            return Ok(None);
        };
        let py = slf.py();
        let py_obs = PyObservation3P::from(obs);
        let py_act = PyAction3P::from(act);
        if slf.inner.filter_seat.is_some() {
            Ok(Some((py_obs, py_act).into_pyobject(py)?.unbind().into()))
        } else {
            Ok(Some(
                (pid, py_obs, py_act).into_pyobject(py)?.unbind().into(),
            ))
        }
    }
}

#[pyclass(name = "Kyoku", module = "bakkai_arena._native", from_py_object)]
#[derive(Clone)]
pub struct PyLogKyoku {
    pub inner: LogKyoku,
}

#[pymethods]
impl PyLogKyoku {
    #[getter]
    fn scores(&self) -> Vec<i32> {
        self.inner.scores.clone()
    }
    #[getter]
    fn doras(&self) -> Vec<u32> {
        self.inner.doras.iter().map(|&x| u32::from(x)).collect()
    }
    #[getter]
    fn ura_doras(&self) -> Vec<u32> {
        self.inner.ura_doras.iter().map(|&x| u32::from(x)).collect()
    }
    #[getter]
    fn hands(&self) -> Vec<Vec<u32>> {
        self.inner
            .hands
            .iter()
            .map(|h| h.iter().map(|&x| u32::from(x)).collect())
            .collect()
    }
    #[getter]
    fn chang(&self) -> u8 {
        self.inner.chang
    }
    #[getter]
    fn ju(&self) -> u8 {
        self.inner.ju
    }
    #[getter]
    fn ben(&self) -> u8 {
        self.inner.ben
    }
    #[getter]
    fn liqibang(&self) -> u8 {
        self.inner.liqibang
    }
    #[getter]
    fn left_tile_count(&self) -> u8 {
        self.inner.left_tile_count
    }
    #[getter]
    fn end_scores(&self) -> Vec<i32> {
        self.inner.end_scores.clone()
    }
    #[getter]
    fn wliqi(&self) -> Vec<bool> {
        self.inner.wliqi.clone()
    }
    #[getter]
    fn paishan(&self) -> Option<String> {
        self.inner.paishan.clone()
    }
    #[getter]
    fn rule(&self) -> PyGameRule {
        self.inner.rule.into()
    }
    #[getter]
    fn game_end_scores(&self) -> Option<Vec<i32>> {
        self.inner.game_end_scores.clone()
    }

    fn take_win_result_contexts(&self) -> PyWinResultContextIterator {
        PyWinResultContextIterator {
            inner: self.inner.take_win_result_contexts(),
        }
    }

    #[pyo3(signature = (seat=None, rule=None, skip_single_action=None))]
    fn steps(
        &self,
        py: Python<'_>,
        seat: Option<u8>,
        rule: Option<PyGameRule>,
        skip_single_action: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let skip = skip_single_action.unwrap_or(true);
        match self.inner.steps(seat, rule.map(|r| r.inner), skip) {
            KyokuStepIter::FourPlayer(inner) => {
                Ok(Py::new(py, PyKyokuStepIterator { inner })?.into_any())
            }
            KyokuStepIter::ThreePlayer(inner) => {
                Ok(Py::new(py, PyKyokuStepIterator3P { inner })?.into_any())
            }
        }
    }

    fn events(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let events = PyList::empty(py);
        let nr_event = PyDict::new(py);
        nr_event.set_item("name", "NewRound")?;
        let nr_data = PyDict::new(py);
        nr_data.set_item("scores", self.inner.scores.clone())?;
        let d_list = PyList::new(
            py,
            self.inner
                .doras
                .iter()
                .map(|t| TileConverter::to_string(*t)),
        )?;
        nr_data.set_item("doras", d_list)?;
        if let Some(first) = self.inner.doras.first() {
            nr_data.set_item("dora_marker", TileConverter::to_string(*first))?;
        }
        for (i, h) in self.inner.hands.iter().enumerate() {
            let hand_list = PyList::new(py, h.iter().map(|t| TileConverter::to_string(*t)))?;
            nr_data.set_item(format!("tiles{i}"), hand_list)?;
        }
        nr_data.set_item("chang", self.inner.chang)?;
        nr_data.set_item("ju", self.inner.ju)?;
        nr_data.set_item("ben", self.inner.ben)?;
        nr_data.set_item("liqibang", self.inner.liqibang)?;
        nr_data.set_item("left_tile_count", self.inner.left_tile_count)?;
        if !self.inner.ura_doras.is_empty() {
            let ud_list = PyList::new(
                py,
                self.inner
                    .ura_doras
                    .iter()
                    .map(|t| TileConverter::to_string(*t)),
            )?;
            nr_data.set_item("ura_doras", ud_list)?;
        }
        if let Some(ref p) = self.inner.paishan {
            nr_data.set_item("paishan", p)?;
        }
        nr_event.set_item("data", nr_data)?;
        events.append(nr_event)?;

        for action in self.inner.actions.iter() {
            let a_event = PyDict::new(py);
            let a_data = PyDict::new(py);
            match action {
                LogAction::DiscardTile {
                    seat,
                    tile,
                    is_liqi,
                    is_wliqi,
                    doras,
                } => {
                    a_event.set_item("name", "DiscardTile")?;
                    a_data.set_item("seat", seat)?;
                    a_data.set_item("tile", TileConverter::to_string(*tile))?;
                    a_data.set_item("is_liqi", is_liqi)?;
                    a_data.set_item("is_wliqi", is_wliqi)?;
                    if let Some(d) = doras {
                        a_data.set_item(
                            "doras",
                            PyList::new(py, d.iter().map(|t| TileConverter::to_string(*t)))?,
                        )?;
                    }
                }
                LogAction::DealTile {
                    seat,
                    tile,
                    doras,
                    left_tile_count,
                } => {
                    a_event.set_item("name", "DealTile")?;
                    a_data.set_item("seat", seat)?;
                    a_data.set_item("tile", TileConverter::to_string(*tile))?;
                    if let Some(d) = doras {
                        a_data.set_item(
                            "doras",
                            PyList::new(py, d.iter().map(|t| TileConverter::to_string(*t)))?,
                        )?;
                    }
                    if let Some(ltc) = left_tile_count {
                        a_data.set_item("left_tile_count", ltc)?;
                    }
                }
                LogAction::ChiPengGang {
                    seat,
                    meld_type,
                    tiles,
                    froms,
                } => {
                    a_event.set_item("name", "ChiPengGang")?;
                    a_data.set_item("seat", seat)?;
                    let mt_int = match meld_type {
                        MeldType::Chi => 0,
                        MeldType::Pon => 1,
                        MeldType::Daiminkan | MeldType::Kakan => 2,
                        MeldType::Ankan => 3,
                    };
                    a_data.set_item("type", mt_int)?;
                    a_data.set_item(
                        "tiles",
                        PyList::new(py, tiles.iter().map(|t| TileConverter::to_string(*t)))?,
                    )?;
                    a_data.set_item("froms", froms.clone())?;
                }
                LogAction::AnGangAddGang {
                    seat,
                    meld_type,
                    tiles,
                    doras,
                    ..
                } => {
                    a_event.set_item("name", "AnGangAddGang")?;
                    a_data.set_item("seat", seat)?;
                    a_data.set_item("type", if *meld_type == MeldType::Ankan { 3 } else { 2 })?;
                    if let Some(first) = tiles.first() {
                        a_data.set_item("tiles", TileConverter::to_string(*first))?;
                    }
                    if let Some(d) = doras {
                        a_data.set_item(
                            "doras",
                            PyList::new(py, d.iter().map(|t| TileConverter::to_string(*t)))?,
                        )?;
                    }
                }
                LogAction::Hule { hules } => {
                    a_event.set_item("name", "Hule")?;
                    let h_list = PyList::empty(py);
                    for h in hules {
                        let hd = PyDict::new(py);
                        hd.set_item("seat", h.seat)?;
                        hd.set_item("hu_tile", TileConverter::to_string(h.hu_tile))?;
                        hd.set_item("zimo", h.zimo)?;
                        hd.set_item("count", h.count)?;
                        hd.set_item("fu", h.fu)?;
                        let f_list = PyList::empty(py);
                        for f_id in &h.fans {
                            let fd = PyDict::new(py);
                            fd.set_item("id", f_id)?;
                            f_list.append(fd)?;
                        }
                        hd.set_item("fans", f_list)?;
                        hd.set_item("point_rong", h.point_rong)?;
                        hd.set_item("point_zimo_qin", h.point_zimo_qin)?;
                        hd.set_item("point_zimo_xian", h.point_zimo_xian)?;
                        hd.set_item("yiman", h.yiman)?;
                        if let Some(ld) = &h.li_doras {
                            hd.set_item(
                                "li_doras",
                                PyList::new(py, ld.iter().map(|t| TileConverter::to_string(*t)))?,
                            )?;
                        }
                        h_list.append(hd)?;
                    }
                    a_data.set_item("hules", h_list)?;
                }
                LogAction::Dora { dora_marker } => {
                    a_event.set_item("name", "Dora")?;
                    a_data.set_item("dora_marker", TileConverter::to_string(*dora_marker))?;
                }
                LogAction::BaBei { seat, moqie } => {
                    a_event.set_item("name", "BaBei")?;
                    a_data.set_item("seat", seat)?;
                    a_data.set_item("moqie", moqie)?;
                }
                LogAction::NoTile => {
                    a_event.set_item("name", "NoTile")?;
                }
                LogAction::LiuJu {
                    lj_type,
                    seat,
                    tiles,
                } => {
                    a_event.set_item("name", "LiuJu")?;
                    a_data.set_item("type", lj_type)?;
                    a_data.set_item("seat", seat)?;
                    let t_strs: Vec<String> =
                        tiles.iter().map(|t| TileConverter::to_string(*t)).collect();
                    a_data.set_item("tiles", t_strs)?;
                }
                LogAction::Other(_) => continue,
            }
            a_event.set_item("data", a_data)?;
            events.append(a_event)?;
        }
        Ok(events.into())
    }

    fn grp_features(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let g = self.inner.grp_features();
        let features = PyDict::new(py);
        features.set_item("chang", g.chang)?;
        features.set_item("ju", g.ju)?;
        features.set_item("ben", g.ben)?;
        features.set_item("liqibang", g.liqibang)?;
        features.set_item("scores", self.inner.scores.clone())?;
        features.set_item("end_scores", self.inner.end_scores.clone())?;
        features.set_item("wliqi", self.inner.wliqi.clone())?;
        features.set_item("delta_scores", g.round_delta_scores)?;
        Ok(features.into())
    }

    fn take_grp_features<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let g = self.inner.grp_features();
        let dict = PyDict::new(py);
        dict.set_item("chang", g.chang)?;
        dict.set_item("ju", g.ju)?;
        dict.set_item("ben", g.ben)?;
        dict.set_item("liqibang", g.liqibang)?;
        dict.set_item("round_initial_scores", g.round_initial_scores)?;
        dict.set_item("round_end_scores", g.round_end_scores)?;
        dict.set_item("round_delta_scores", g.round_delta_scores)?;
        dict.set_item("round_initial_ranks", g.round_initial_ranks)?;
        dict.set_item("round_end_ranks", g.round_end_ranks)?;
        dict.set_item("round_delta_ranks", g.round_delta_ranks)?;
        dict.set_item("final_ranks", g.final_ranks)?;
        for (i, h) in g.initial_hands.into_iter().enumerate() {
            dict.set_item(format!("player{i}_initial_hand_tids"), h)?;
        }
        Ok(dict)
    }
}

#[pyclass(name = "KyokuIterator", module = "bakkai_arena._native")]
pub struct PyKyokuIterator {
    rounds: Vec<LogKyoku>,
    index: usize,
}

#[pymethods]
impl PyKyokuIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<PyLogKyoku> {
        if slf.index >= slf.rounds.len() {
            return None;
        }
        let k = slf.rounds[slf.index].clone();
        slf.index += 1;
        Some(PyLogKyoku { inner: k })
    }
}

#[pyclass(name = "MjaiReplay", module = "bakkai_arena._native")]
pub struct PyMjaiReplay {
    inner: MjaiReplay,
}

#[pymethods]
impl PyMjaiReplay {
    #[staticmethod]
    #[pyo3(signature = (path, rule=None))]
    pub fn from_jsonl(py: Python<'_>, path: String, rule: Option<String>) -> PyResult<Self> {
        let inner = py
            .detach(|| MjaiReplay::from_jsonl(&path, rule.as_deref()))
            .map_err(val_err)?;
        Ok(Self { inner })
    }

    pub fn num_rounds(&self) -> usize {
        self.inner.num_rounds()
    }

    pub fn take_kyokus(&self) -> PyKyokuIterator {
        PyKyokuIterator {
            rounds: self.inner.rounds.clone(),
            index: 0,
        }
    }
}

#[pyclass(name = "MjSoulReplay", module = "bakkai_arena._native")]
pub struct PyMjSoulReplay {
    inner: MjSoulReplay,
}

#[pymethods]
impl PyMjSoulReplay {
    #[staticmethod]
    pub fn from_json(py: Python<'_>, path: String) -> PyResult<Self> {
        let inner = py
            .detach(|| MjSoulReplay::from_json(&path))
            .map_err(val_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    pub fn from_dict(py: Python<'_>, paifu: Py<PyAny>) -> PyResult<Self> {
        let json = py.import("json")?;
        let s: String = json.call_method1("dumps", (paifu,))?.extract()?;
        let inner = py
            .detach(|| -> Result<MjSoulReplay, String> {
                let v: serde_json::Value =
                    serde_json::from_str(&s).map_err(|e| format!("Failed to parse JSON: {e}"))?;
                MjSoulReplay::from_json_value(v)
            })
            .map_err(val_err)?;
        Ok(Self { inner })
    }

    pub fn num_rounds(&self) -> usize {
        self.inner.num_rounds()
    }

    pub fn take_kyokus(&self) -> PyKyokuIterator {
        PyKyokuIterator {
            rounds: self.inner.rounds.clone(),
            index: 0,
        }
    }

    pub fn verify(&self, py: Python<'_>) -> (usize, usize) {
        py.detach(|| self.inner.verify())
    }
}
