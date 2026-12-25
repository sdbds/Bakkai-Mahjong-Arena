//! PyO3 bindings for `arena-lut` core types, `GameRule`, `Action` / `Action3P`,
//! `HandEvaluator` / `HandEvaluator3P`, yaku lookup, and GIL-free batch LUT & tactical solvers.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use arena_lut::action::{Action, Action3P, ActionType, Phase};
use arena_lut::evaluator::{HandEvaluator, HandEvaluator3P};
use arena_lut::lut::{encode34, luts};
use arena_lut::rule::GameRule;
use arena_lut::score::Score;
use arena_lut::tactical::{
    CallLookaheadInput, DeepSelfInput, TacticalMeld, batch_shanten_3p, batch_shanten_4p,
    batch_ukeire_4p, compute_call_lookahead, compute_deep_self_features,
};
use arena_lut::types::{Conditions, Meld, MeldType, WinResult, Wind};
use arena_lut::yaku::{Yaku, get_all_yaku, get_yaku_by_id};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

fn val_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

// ---------------------------------------------------------------------------
// Enums: Wind, MeldType, Phase, ActionType
// ---------------------------------------------------------------------------

#[pyclass(
    name = "Wind",
    module = "bakkai_arena._native",
    eq,
    eq_int,
    from_py_object
)]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyWind {
    East = 0,
    South = 1,
    West = 2,
    North = 3,
}

impl From<Wind> for PyWind {
    fn from(w: Wind) -> Self {
        match w {
            Wind::East => Self::East,
            Wind::South => Self::South,
            Wind::West => Self::West,
            Wind::North => Self::North,
        }
    }
}

impl From<PyWind> for Wind {
    fn from(w: PyWind) -> Self {
        match w {
            PyWind::East => Wind::East,
            PyWind::South => Wind::South,
            PyWind::West => Wind::West,
            PyWind::North => Wind::North,
        }
    }
}

#[pymethods]
impl PyWind {
    fn __hash__(&self) -> u8 {
        *self as u8
    }

    fn __int__(&self) -> u8 {
        *self as u8
    }
}

/// Helper accepting either `Wind` or `int` (0..=3) from Python.
pub struct WindOrInt(pub Wind);

impl<'a, 'py> FromPyObject<'a, 'py> for WindOrInt {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(w) = obj.extract::<PyWind>() {
            Ok(Self(w.into()))
        } else if obj.is_instance_of::<pyo3::types::PyBool>() {
            Err(PyTypeError::new_err("expected Wind or int (0..=3)"))
        } else if let Ok(v) = obj.extract::<i64>() {
            if !(0..=3).contains(&v) {
                return Err(PyValueError::new_err(format!(
                    "wind must be in 0..=3, got {v}"
                )));
            }
            Ok(Self(Wind::from(v as u8)))
        } else {
            Err(PyTypeError::new_err("expected Wind or int (0..=3)"))
        }
    }
}

#[pyclass(
    name = "MeldType",
    module = "bakkai_arena._native",
    eq,
    eq_int,
    from_py_object
)]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyMeldType {
    Chi = 0,
    Pon = 1,
    Daiminkan = 2,
    Ankan = 3,
    Kakan = 4,
}

impl From<MeldType> for PyMeldType {
    fn from(m: MeldType) -> Self {
        match m {
            MeldType::Chi => Self::Chi,
            MeldType::Pon => Self::Pon,
            MeldType::Daiminkan => Self::Daiminkan,
            MeldType::Ankan => Self::Ankan,
            MeldType::Kakan => Self::Kakan,
        }
    }
}

impl From<PyMeldType> for MeldType {
    fn from(m: PyMeldType) -> Self {
        match m {
            PyMeldType::Chi => MeldType::Chi,
            PyMeldType::Pon => MeldType::Pon,
            PyMeldType::Daiminkan => MeldType::Daiminkan,
            PyMeldType::Ankan => MeldType::Ankan,
            PyMeldType::Kakan => MeldType::Kakan,
        }
    }
}

#[pymethods]
impl PyMeldType {
    fn __hash__(&self) -> u8 {
        *self as u8
    }

    fn __int__(&self) -> u8 {
        *self as u8
    }
}

#[pyclass(
    name = "Phase",
    module = "bakkai_arena._native",
    eq,
    eq_int,
    from_py_object
)]
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyPhase {
    WaitAct = 0,
    WaitResponse = 1,
}

impl From<Phase> for PyPhase {
    fn from(p: Phase) -> Self {
        match p {
            Phase::WaitAct => Self::WaitAct,
            Phase::WaitResponse => Self::WaitResponse,
        }
    }
}

impl From<PyPhase> for Phase {
    fn from(p: PyPhase) -> Self {
        match p {
            PyPhase::WaitAct => Phase::WaitAct,
            PyPhase::WaitResponse => Phase::WaitResponse,
        }
    }
}

#[pymethods]
impl PyPhase {
    fn __hash__(&self) -> i32 {
        *self as i32
    }

    fn __int__(&self) -> i32 {
        *self as i32
    }
}

#[pyclass(
    name = "ActionType",
    module = "bakkai_arena._native",
    eq,
    eq_int,
    from_py_object,
    rename_all = "SCREAMING_SNAKE_CASE"
)]
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyActionType {
    Discard = 0,
    Chi = 1,
    Pon = 2,
    Daiminkan = 3,
    Ron = 4,
    Riichi = 5,
    Tsumo = 6,
    Pass = 7,
    Ankan = 8,
    Kakan = 9,
    KyushuKyuhai = 10,
    Kita = 11,
}

impl From<ActionType> for PyActionType {
    fn from(a: ActionType) -> Self {
        match a {
            ActionType::Discard => Self::Discard,
            ActionType::Chi => Self::Chi,
            ActionType::Pon => Self::Pon,
            ActionType::Daiminkan => Self::Daiminkan,
            ActionType::Ron => Self::Ron,
            ActionType::Riichi => Self::Riichi,
            ActionType::Tsumo => Self::Tsumo,
            ActionType::Pass => Self::Pass,
            ActionType::Ankan => Self::Ankan,
            ActionType::Kakan => Self::Kakan,
            ActionType::KyushuKyuhai => Self::KyushuKyuhai,
            ActionType::Kita => Self::Kita,
        }
    }
}

impl From<PyActionType> for ActionType {
    fn from(a: PyActionType) -> Self {
        match a {
            PyActionType::Discard => ActionType::Discard,
            PyActionType::Chi => ActionType::Chi,
            PyActionType::Pon => ActionType::Pon,
            PyActionType::Daiminkan => ActionType::Daiminkan,
            PyActionType::Ron => ActionType::Ron,
            PyActionType::Riichi => ActionType::Riichi,
            PyActionType::Tsumo => ActionType::Tsumo,
            PyActionType::Pass => ActionType::Pass,
            PyActionType::Ankan => ActionType::Ankan,
            PyActionType::Kakan => ActionType::Kakan,
            PyActionType::KyushuKyuhai => ActionType::KyushuKyuhai,
            PyActionType::Kita => ActionType::Kita,
        }
    }
}

#[pymethods]
impl PyActionType {
    // PascalCase aliases alongside SCREAMING_SNAKE_CASE for full compatibility
    #[classattr]
    #[pyo3(name = "Discard")]
    const PASCAL_DISCARD: Self = Self::Discard;
    #[classattr]
    #[pyo3(name = "Chi")]
    const PASCAL_CHI: Self = Self::Chi;
    #[classattr]
    #[pyo3(name = "Pon")]
    const PASCAL_PON: Self = Self::Pon;
    #[classattr]
    #[pyo3(name = "Daiminkan")]
    const PASCAL_DAIMINKAN: Self = Self::Daiminkan;
    #[classattr]
    #[pyo3(name = "Ron")]
    const PASCAL_RON: Self = Self::Ron;
    #[classattr]
    #[pyo3(name = "Riichi")]
    const PASCAL_RIICHI: Self = Self::Riichi;
    #[classattr]
    #[pyo3(name = "Tsumo")]
    const PASCAL_TSUMO: Self = Self::Tsumo;
    #[classattr]
    #[pyo3(name = "Pass")]
    const PASCAL_PASS: Self = Self::Pass;
    #[classattr]
    #[pyo3(name = "Ankan")]
    const PASCAL_ANKAN: Self = Self::Ankan;
    #[classattr]
    #[pyo3(name = "Kakan")]
    const PASCAL_KAKAN: Self = Self::Kakan;
    #[classattr]
    #[pyo3(name = "KyushuKyuhai")]
    const PASCAL_KYUSHU_KYUHAI: Self = Self::KyushuKyuhai;
    #[classattr]
    #[pyo3(name = "Kita")]
    const PASCAL_KITA: Self = Self::Kita;

    fn __hash__(&self) -> i32 {
        *self as i32
    }

    fn __int__(&self) -> i32 {
        *self as i32
    }
}

// ---------------------------------------------------------------------------
// Meld, Conditions, WinResult, Score, Yaku
// ---------------------------------------------------------------------------

#[pyclass(name = "Meld", module = "bakkai_arena._native", from_py_object)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyMeld {
    pub inner: Meld,
}

impl From<Meld> for PyMeld {
    fn from(inner: Meld) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyMeld {
    #[new]
    #[pyo3(signature = (meld_type, tiles, opened=true, from_who=-1, called_tile=None))]
    pub fn py_new(
        meld_type: PyMeldType,
        tiles: Vec<u32>,
        opened: bool,
        from_who: i8,
        called_tile: Option<u32>,
    ) -> PyResult<Self> {
        let mut tiles_u8 = Vec::with_capacity(tiles.len());
        for t in tiles {
            if t >= 136 {
                return Err(val_err(format!(
                    "tile id {t} out of range (expected 0..136)"
                )));
            }
            tiles_u8.push(t as u8);
        }
        let called_u8 = match called_tile {
            Some(c) if c >= 136 => {
                return Err(val_err(format!(
                    "called_tile {c} out of range (expected 0..136)"
                )));
            }
            Some(c) => Some(c as u8),
            None => None,
        };
        Ok(Self {
            inner: Meld::new(meld_type.into(), tiles_u8, opened, from_who, called_u8),
        })
    }

    #[getter]
    pub fn meld_type(&self) -> PyMeldType {
        self.inner.meld_type.into()
    }
    #[setter]
    pub fn set_meld_type(&mut self, v: PyMeldType) {
        self.inner.meld_type = v.into();
    }

    #[getter]
    pub fn tiles(&self) -> Vec<u32> {
        self.inner.tiles.iter().map(|&t| u32::from(t)).collect()
    }
    #[setter]
    pub fn set_tiles(&mut self, v: Vec<u32>) -> PyResult<()> {
        let mut tiles_u8 = Vec::with_capacity(v.len());
        for t in v {
            if t >= 136 {
                return Err(val_err(format!(
                    "tile id {t} out of range (expected 0..136)"
                )));
            }
            tiles_u8.push(t as u8);
        }
        self.inner.tiles = tiles_u8;
        Ok(())
    }

    #[getter]
    pub fn opened(&self) -> bool {
        self.inner.opened
    }
    #[setter]
    pub fn set_opened(&mut self, v: bool) {
        self.inner.opened = v;
    }

    #[getter]
    pub fn from_who(&self) -> i8 {
        self.inner.from_who
    }
    #[setter]
    pub fn set_from_who(&mut self, v: i8) {
        self.inner.from_who = v;
    }

    #[getter]
    pub fn called_tile(&self) -> Option<u8> {
        self.inner.called_tile
    }
    #[setter]
    pub fn set_called_tile(&mut self, v: Option<u32>) -> PyResult<()> {
        self.inner.called_tile = match v {
            Some(c) if c >= 136 => {
                return Err(val_err(format!(
                    "called_tile {c} out of range (expected 0..136)"
                )));
            }
            Some(c) => Some(c as u8),
            None => None,
        };
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "Meld(meld_type={:?}, tiles={:?}, opened={}, from_who={})",
            self.inner.meld_type, self.inner.tiles, self.inner.opened, self.inner.from_who
        )
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

#[pyclass(name = "Conditions", module = "bakkai_arena._native", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyConditions {
    pub inner: Conditions,
}

impl From<Conditions> for PyConditions {
    fn from(inner: Conditions) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyConditions {
    #[new]
    #[allow(
        clippy::too_many_arguments,
        reason = "Python callers override individual win conditions by name"
    )]
    #[pyo3(signature = (
        tsumo=false,
        riichi=false,
        double_riichi=false,
        ippatsu=false,
        haitei=false,
        houtei=false,
        rinshan=false,
        chankan=false,
        tsumo_first_turn=false,
        player_wind=None,
        round_wind=None,
        riichi_sticks=0,
        honba=0,
        kita_count=0,
        is_sanma=false,
        num_players=4,
    ))]
    pub fn py_new(
        tsumo: bool,
        riichi: bool,
        double_riichi: bool,
        ippatsu: bool,
        haitei: bool,
        houtei: bool,
        rinshan: bool,
        chankan: bool,
        tsumo_first_turn: bool,
        player_wind: Option<WindOrInt>,
        round_wind: Option<WindOrInt>,
        riichi_sticks: u32,
        honba: u32,
        kita_count: u8,
        is_sanma: bool,
        num_players: u8,
    ) -> Self {
        Self {
            inner: Conditions {
                tsumo,
                riichi,
                double_riichi,
                ippatsu,
                haitei,
                houtei,
                rinshan,
                chankan,
                tsumo_first_turn,
                player_wind: player_wind.map_or(Wind::East, |w| w.0),
                round_wind: round_wind.map_or(Wind::East, |w| w.0),
                riichi_sticks,
                honba,
                kita_count,
                is_sanma,
                num_players,
            },
        }
    }

    #[getter]
    fn tsumo(&self) -> bool {
        self.inner.tsumo
    }
    #[setter]
    fn set_tsumo(&mut self, v: bool) {
        self.inner.tsumo = v;
    }
    #[getter]
    fn riichi(&self) -> bool {
        self.inner.riichi
    }
    #[setter]
    fn set_riichi(&mut self, v: bool) {
        self.inner.riichi = v;
    }
    #[getter]
    fn double_riichi(&self) -> bool {
        self.inner.double_riichi
    }
    #[setter]
    fn set_double_riichi(&mut self, v: bool) {
        self.inner.double_riichi = v;
    }
    #[getter]
    fn ippatsu(&self) -> bool {
        self.inner.ippatsu
    }
    #[setter]
    fn set_ippatsu(&mut self, v: bool) {
        self.inner.ippatsu = v;
    }
    #[getter]
    fn haitei(&self) -> bool {
        self.inner.haitei
    }
    #[setter]
    fn set_haitei(&mut self, v: bool) {
        self.inner.haitei = v;
    }
    #[getter]
    fn houtei(&self) -> bool {
        self.inner.houtei
    }
    #[setter]
    fn set_houtei(&mut self, v: bool) {
        self.inner.houtei = v;
    }
    #[getter]
    fn rinshan(&self) -> bool {
        self.inner.rinshan
    }
    #[setter]
    fn set_rinshan(&mut self, v: bool) {
        self.inner.rinshan = v;
    }
    #[getter]
    fn chankan(&self) -> bool {
        self.inner.chankan
    }
    #[setter]
    fn set_chankan(&mut self, v: bool) {
        self.inner.chankan = v;
    }
    #[getter]
    fn tsumo_first_turn(&self) -> bool {
        self.inner.tsumo_first_turn
    }
    #[setter]
    fn set_tsumo_first_turn(&mut self, v: bool) {
        self.inner.tsumo_first_turn = v;
    }
    #[getter]
    fn player_wind(&self) -> PyWind {
        self.inner.player_wind.into()
    }
    #[setter]
    fn set_player_wind(&mut self, v: WindOrInt) {
        self.inner.player_wind = v.0;
    }
    #[getter]
    fn round_wind(&self) -> PyWind {
        self.inner.round_wind.into()
    }
    #[setter]
    fn set_round_wind(&mut self, v: WindOrInt) {
        self.inner.round_wind = v.0;
    }
    #[getter]
    fn riichi_sticks(&self) -> u32 {
        self.inner.riichi_sticks
    }
    #[setter]
    fn set_riichi_sticks(&mut self, v: u32) {
        self.inner.riichi_sticks = v;
    }
    #[getter]
    fn honba(&self) -> u32 {
        self.inner.honba
    }
    #[setter]
    fn set_honba(&mut self, v: u32) {
        self.inner.honba = v;
    }
    #[getter]
    fn kita_count(&self) -> u8 {
        self.inner.kita_count
    }
    #[setter]
    fn set_kita_count(&mut self, v: u8) {
        self.inner.kita_count = v;
    }
    #[getter]
    fn is_sanma(&self) -> bool {
        self.inner.is_sanma
    }
    #[setter]
    fn set_is_sanma(&mut self, v: bool) {
        self.inner.is_sanma = v;
    }
    #[getter]
    fn num_players(&self) -> u8 {
        self.inner.num_players
    }
    #[setter]
    fn set_num_players(&mut self, v: u8) {
        self.inner.num_players = v;
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pyclass(name = "Yaku", module = "bakkai_arena._native", from_py_object)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyYaku {
    pub inner: Yaku,
}

impl From<Yaku> for PyYaku {
    fn from(inner: Yaku) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyYaku {
    #[getter]
    fn id(&self) -> u32 {
        self.inner.id
    }
    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }
    #[getter]
    fn name_jp(&self) -> String {
        self.inner.name.clone()
    }
    #[getter]
    fn name_en(&self) -> String {
        self.inner.name_en.clone()
    }
    #[getter]
    fn tenhou_id(&self) -> i32 {
        self.inner.tenhou_id
    }
    #[getter]
    fn mjsoul_id(&self) -> i32 {
        self.inner.mjsoul_id
    }

    fn __repr__(&self) -> String {
        format!("Yaku(id={}, name={:?})", self.inner.id, self.inner.name)
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.inner.id == other.inner.id
    }
}

#[pyfunction]
#[pyo3(name = "get_yaku_by_id")]
pub fn get_yaku_by_id_py(id: u32) -> Option<PyYaku> {
    get_yaku_by_id(id).map(PyYaku::from)
}

#[pyfunction]
#[pyo3(name = "get_all_yaku")]
pub fn get_all_yaku_py() -> Vec<PyYaku> {
    get_all_yaku().into_iter().map(PyYaku::from).collect()
}

#[pyclass(name = "WinResult", module = "bakkai_arena._native", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyWinResult {
    pub inner: WinResult,
}

impl From<WinResult> for PyWinResult {
    fn from(inner: WinResult) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyWinResult {
    #[new]
    #[allow(
        clippy::too_many_arguments,
        reason = "Python WinResult constructor mirrors the public score and yaku fields"
    )]
    #[pyo3(signature = (is_win, yakuman=false, ron_agari=0, tsumo_agari_oya=0, tsumo_agari_ko=0, yaku=vec![], han=0, fu=0, pao_payer=None, has_win_shape=false))]
    pub fn py_new(
        is_win: bool,
        yakuman: bool,
        ron_agari: u32,
        tsumo_agari_oya: u32,
        tsumo_agari_ko: u32,
        yaku: Vec<u32>,
        han: u32,
        fu: u32,
        pao_payer: Option<u8>,
        has_win_shape: bool,
    ) -> Self {
        Self {
            inner: WinResult {
                is_win,
                yakuman,
                ron_agari,
                tsumo_agari_oya,
                tsumo_agari_ko,
                yaku,
                han,
                fu,
                pao_payer,
                has_win_shape,
            },
        }
    }

    #[getter]
    fn is_win(&self) -> bool {
        self.inner.is_win
    }
    #[getter]
    fn yakuman(&self) -> bool {
        self.inner.yakuman
    }
    #[getter]
    fn ron_agari(&self) -> u32 {
        self.inner.ron_agari
    }
    #[getter]
    fn tsumo_agari_oya(&self) -> u32 {
        self.inner.tsumo_agari_oya
    }
    #[getter]
    fn tsumo_agari_ko(&self) -> u32 {
        self.inner.tsumo_agari_ko
    }
    #[getter]
    fn yaku(&self) -> Vec<u32> {
        self.inner.yaku.clone()
    }
    #[getter]
    fn han(&self) -> u32 {
        self.inner.han
    }
    #[getter]
    fn fu(&self) -> u32 {
        self.inner.fu
    }
    #[getter]
    fn pao_payer(&self) -> Option<u8> {
        self.inner.pao_payer
    }
    #[getter]
    fn has_win_shape(&self) -> bool {
        self.inner.has_win_shape
    }

    pub fn yaku_list(&self) -> Vec<PyYaku> {
        self.inner
            .yaku
            .iter()
            .filter_map(|&id| get_yaku_by_id(id).map(PyYaku::from))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pyclass(name = "Score", module = "bakkai_arena._native", from_py_object)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyScore {
    pub inner: Score,
}

impl From<Score> for PyScore {
    fn from(inner: Score) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyScore {
    #[getter]
    fn pay_ron(&self) -> u32 {
        self.inner.pay_ron
    }
    #[getter]
    fn pay_tsumo_oya(&self) -> u32 {
        self.inner.pay_tsumo_oya
    }
    #[getter]
    fn pay_tsumo_ko(&self) -> u32 {
        self.inner.pay_tsumo_ko
    }
    #[getter]
    fn total(&self) -> u32 {
        self.inner.total
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

// ---------------------------------------------------------------------------
// GameRule
// ---------------------------------------------------------------------------

#[pyclass(name = "GameRule", module = "bakkai_arena._native", eq, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyGameRule {
    pub inner: GameRule,
}

impl From<GameRule> for PyGameRule {
    fn from(inner: GameRule) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyGameRule {
    #[new]
    #[allow(
        clippy::too_many_arguments,
        reason = "GameRule exposes each rule switch as a Python keyword with its own default"
    )]
    #[pyo3(signature = (
        allows_ron_on_ankan_for_kokushi_musou=false,
        is_kokushi_musou_13machi_double=false,
        is_suuankou_tanki_double=false,
        is_junsei_chuurenpoutou_double=false,
        is_daisuushii_double=false,
        yakuman_pao_is_liability_only=false,
        sanchaho_is_draw=true,
        kuikae_forbidden=true,
        dealer_first_discard_is_tedashi=false,
        starting_score=0,
        min_win_score=0,
        uma=None,
        honba_unit=100,
        tenpai_pool=0,
        aka_man=1,
        aka_pin=1,
        aka_sou=1,
        kuitan_allowed=true,
        kiriage_mangan=false,
        kazoe_yakuman=true,
        ura_dora_enabled=true,
        kan_dora_enabled=true,
        double_ron_allowed=true,
        tobi_ends_game=true,
        agari_yame=true,
        sudden_death=true,
        kyuushu_kyuuhai=true,
        sufuurenta=true,
        suukansansen=true,
        suucha_riichi=true,
        nagashi_mangan=true,
        split_tie_uma=false,
        allow_riichi_without_next_draw=false,
        double_wind_4fu=true,
        allows_ron_on_kita=true,
        kita_ron_kokushi_only=false,
        kita_breaks_ippatsu_immediately=true,
    ))]
    pub fn py_new(
        allows_ron_on_ankan_for_kokushi_musou: bool,
        is_kokushi_musou_13machi_double: bool,
        is_suuankou_tanki_double: bool,
        is_junsei_chuurenpoutou_double: bool,
        is_daisuushii_double: bool,
        yakuman_pao_is_liability_only: bool,
        sanchaho_is_draw: bool,
        kuikae_forbidden: bool,
        dealer_first_discard_is_tedashi: bool,
        starting_score: i32,
        min_win_score: i32,
        uma: Option<Vec<i32>>,
        honba_unit: u32,
        tenpai_pool: i32,
        aka_man: u8,
        aka_pin: u8,
        aka_sou: u8,
        kuitan_allowed: bool,
        kiriage_mangan: bool,
        kazoe_yakuman: bool,
        ura_dora_enabled: bool,
        kan_dora_enabled: bool,
        double_ron_allowed: bool,
        tobi_ends_game: bool,
        agari_yame: bool,
        sudden_death: bool,
        kyuushu_kyuuhai: bool,
        sufuurenta: bool,
        suukansansen: bool,
        suucha_riichi: bool,
        nagashi_mangan: bool,
        split_tie_uma: bool,
        allow_riichi_without_next_draw: bool,
        double_wind_4fu: bool,
        allows_ron_on_kita: bool,
        kita_ron_kokushi_only: bool,
        kita_breaks_ippatsu_immediately: bool,
    ) -> PyResult<Self> {
        let mut uma_arr = [20_000, 10_000, -10_000, -20_000];
        if let Some(u) = uma {
            if u.len() == 3 {
                uma_arr = [u[0], u[1], u[2], 0];
            } else if u.len() == 4 {
                uma_arr = [u[0], u[1], u[2], u[3]];
            } else {
                return Err(val_err("uma must have 3 or 4 integer entries"));
            }
        }
        Ok(Self {
            inner: GameRule {
                allows_ron_on_ankan_for_kokushi_musou,
                is_kokushi_musou_13machi_double,
                is_suuankou_tanki_double,
                is_junsei_chuurenpoutou_double,
                is_daisuushii_double,
                yakuman_pao_is_liability_only,
                sanchaho_is_draw,
                kuikae_forbidden,
                dealer_first_discard_is_tedashi,
                starting_score,
                min_win_score,
                uma: uma_arr,
                honba_unit,
                tenpai_pool,
                aka_man,
                aka_pin,
                aka_sou,
                kuitan_allowed,
                kiriage_mangan,
                kazoe_yakuman,
                ura_dora_enabled,
                kan_dora_enabled,
                double_ron_allowed,
                tobi_ends_game,
                agari_yame,
                sudden_death,
                kyuushu_kyuuhai,
                sufuurenta,
                suukansansen,
                suucha_riichi,
                nagashi_mangan,
                split_tie_uma,
                allow_riichi_without_next_draw,
                double_wind_4fu,
                allows_ron_on_kita,
                kita_ron_kokushi_only,
                kita_breaks_ippatsu_immediately,
            },
        })
    }

    #[staticmethod]
    pub fn default_tenhou() -> Self {
        Self::from(GameRule::default_tenhou())
    }
    #[staticmethod]
    pub fn default_mjsoul() -> Self {
        Self::from(GameRule::default_mjsoul())
    }
    #[staticmethod]
    pub fn default_mleague() -> Self {
        Self::from(GameRule::default_mleague())
    }
    #[staticmethod]
    pub fn default_wrc() -> Self {
        Self::from(GameRule::default_wrc())
    }
    #[staticmethod]
    pub fn default_ema() -> Self {
        Self::from(GameRule::default_ema())
    }
    #[staticmethod]
    pub fn default_sanma_tenhou() -> Self {
        Self::from(GameRule::default_sanma_tenhou())
    }
    #[staticmethod]
    pub fn default_sanma_mjsoul() -> Self {
        Self::from(GameRule::default_sanma_mjsoul())
    }

    #[staticmethod]
    pub fn preset(name: &str) -> PyResult<Self> {
        GameRule::from_preset(name).map(Self::from).ok_or_else(|| {
            val_err(format!(
                "unknown rule preset {name:?}; available: {:?}",
                GameRule::PRESET_NAMES
            ))
        })
    }

    #[staticmethod]
    pub fn preset_names() -> Vec<&'static str> {
        GameRule::PRESET_NAMES.to_vec()
    }

    pub fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(val_err)
    }

    #[staticmethod]
    pub fn from_json(text: &str) -> PyResult<Self> {
        let r: GameRule = serde_json::from_str(text).map_err(val_err)?;
        Ok(Self::from(r))
    }

    pub fn is_aka(&self, tid: u8) -> bool {
        self.inner.is_aka_tile(tid)
    }

    pub fn effective_starting_score(&self, num_players: u8) -> PyResult<i32> {
        if num_players != 3 && num_players != 4 {
            return Err(PyValueError::new_err(format!(
                "unsupported num_players {num_players}; legacy GameRule supports only 3 or 4 players"
            )));
        }
        Ok(self.inner.effective_starting_score(num_players))
    }

    pub fn effective_min_win_score(&self, num_players: u8) -> PyResult<i32> {
        if num_players != 3 && num_players != 4 {
            return Err(PyValueError::new_err(format!(
                "unsupported num_players {num_players}; legacy GameRule supports only 3 or 4 players"
            )));
        }
        Ok(self.inner.effective_min_win_score(num_players))
    }

    pub fn effective_tenpai_pool(&self, num_players: u8) -> PyResult<i32> {
        if num_players != 3 && num_players != 4 {
            return Err(PyValueError::new_err(format!(
                "unsupported num_players {num_players}; legacy GameRule supports only 3 or 4 players"
            )));
        }
        Ok(self.inner.effective_tenpai_pool(num_players))
    }

    /// Index by the four seat bits so the GPU sandbox uses the referee's rounding.
    fn _tenpai_deltas_4p(&self) -> [[i32; 4]; 16] {
        std::array::from_fn(|mask| {
            let tenpai: [bool; 4] = std::array::from_fn(|seat| mask & (1 << seat) != 0);
            self.inner.distribute_tenpai_pool(&tenpai)
        })
    }

    pub fn compute_ranks_and_payoffs(&self, scores: Vec<i32>) -> PyResult<(Vec<usize>, Vec<i32>)> {
        if scores.len() != 3 && scores.len() != 4 {
            return Err(PyValueError::new_err(format!(
                "scores length {} unsupported; compute_ranks_and_payoffs supports only 3 or 4 players",
                scores.len()
            )));
        }
        Ok(self.inner.compute_ranks_and_payoffs(&scores))
    }

    // Field getters & setters
    #[getter]
    fn allows_ron_on_ankan_for_kokushi_musou(&self) -> bool {
        self.inner.allows_ron_on_ankan_for_kokushi_musou
    }
    #[setter]
    fn set_allows_ron_on_ankan_for_kokushi_musou(&mut self, v: bool) {
        self.inner.allows_ron_on_ankan_for_kokushi_musou = v;
    }
    #[getter]
    fn is_kokushi_musou_13machi_double(&self) -> bool {
        self.inner.is_kokushi_musou_13machi_double
    }
    #[setter]
    fn set_is_kokushi_musou_13machi_double(&mut self, v: bool) {
        self.inner.is_kokushi_musou_13machi_double = v;
    }
    #[getter]
    fn is_suuankou_tanki_double(&self) -> bool {
        self.inner.is_suuankou_tanki_double
    }
    #[setter]
    fn set_is_suuankou_tanki_double(&mut self, v: bool) {
        self.inner.is_suuankou_tanki_double = v;
    }
    #[getter]
    fn is_junsei_chuurenpoutou_double(&self) -> bool {
        self.inner.is_junsei_chuurenpoutou_double
    }
    #[setter]
    fn set_is_junsei_chuurenpoutou_double(&mut self, v: bool) {
        self.inner.is_junsei_chuurenpoutou_double = v;
    }
    #[getter]
    fn is_daisuushii_double(&self) -> bool {
        self.inner.is_daisuushii_double
    }
    #[setter]
    fn set_is_daisuushii_double(&mut self, v: bool) {
        self.inner.is_daisuushii_double = v;
    }
    #[getter]
    fn yakuman_pao_is_liability_only(&self) -> bool {
        self.inner.yakuman_pao_is_liability_only
    }
    #[setter]
    fn set_yakuman_pao_is_liability_only(&mut self, v: bool) {
        self.inner.yakuman_pao_is_liability_only = v;
    }
    #[getter]
    fn sanchaho_is_draw(&self) -> bool {
        self.inner.sanchaho_is_draw
    }
    #[setter]
    fn set_sanchaho_is_draw(&mut self, v: bool) {
        self.inner.sanchaho_is_draw = v;
    }
    #[getter]
    fn kuikae_forbidden(&self) -> bool {
        self.inner.kuikae_forbidden
    }
    #[setter]
    fn set_kuikae_forbidden(&mut self, v: bool) {
        self.inner.kuikae_forbidden = v;
    }
    #[getter]
    fn dealer_first_discard_is_tedashi(&self) -> bool {
        self.inner.dealer_first_discard_is_tedashi
    }
    #[setter]
    fn set_dealer_first_discard_is_tedashi(&mut self, v: bool) {
        self.inner.dealer_first_discard_is_tedashi = v;
    }
    #[getter]
    fn starting_score(&self) -> i32 {
        self.inner.starting_score
    }
    #[setter]
    fn set_starting_score(&mut self, v: i32) {
        self.inner.starting_score = v;
    }
    #[getter]
    fn min_win_score(&self) -> i32 {
        self.inner.min_win_score
    }
    #[setter]
    fn set_min_win_score(&mut self, v: i32) {
        self.inner.min_win_score = v;
    }
    #[getter]
    fn uma(&self) -> [i32; 4] {
        self.inner.uma
    }
    #[setter]
    fn set_uma(&mut self, v: [i32; 4]) {
        self.inner.uma = v;
    }
    #[getter]
    fn honba_unit(&self) -> u32 {
        self.inner.honba_unit
    }
    #[setter]
    fn set_honba_unit(&mut self, v: u32) {
        self.inner.honba_unit = v;
    }
    #[getter]
    fn tenpai_pool(&self) -> i32 {
        self.inner.tenpai_pool
    }
    #[setter]
    fn set_tenpai_pool(&mut self, v: i32) {
        self.inner.tenpai_pool = v;
    }
    #[getter]
    fn aka_man(&self) -> u8 {
        self.inner.aka_man
    }
    #[setter]
    fn set_aka_man(&mut self, v: u8) {
        self.inner.aka_man = v;
    }
    #[getter]
    fn aka_pin(&self) -> u8 {
        self.inner.aka_pin
    }
    #[setter]
    fn set_aka_pin(&mut self, v: u8) {
        self.inner.aka_pin = v;
    }
    #[getter]
    fn aka_sou(&self) -> u8 {
        self.inner.aka_sou
    }
    #[setter]
    fn set_aka_sou(&mut self, v: u8) {
        self.inner.aka_sou = v;
    }
    #[getter]
    fn kuitan_allowed(&self) -> bool {
        self.inner.kuitan_allowed
    }
    #[setter]
    fn set_kuitan_allowed(&mut self, v: bool) {
        self.inner.kuitan_allowed = v;
    }
    #[getter]
    fn kiriage_mangan(&self) -> bool {
        self.inner.kiriage_mangan
    }
    #[setter]
    fn set_kiriage_mangan(&mut self, v: bool) {
        self.inner.kiriage_mangan = v;
    }
    #[getter]
    fn kazoe_yakuman(&self) -> bool {
        self.inner.kazoe_yakuman
    }
    #[setter]
    fn set_kazoe_yakuman(&mut self, v: bool) {
        self.inner.kazoe_yakuman = v;
    }
    #[getter]
    fn ura_dora_enabled(&self) -> bool {
        self.inner.ura_dora_enabled
    }
    #[setter]
    fn set_ura_dora_enabled(&mut self, v: bool) {
        self.inner.ura_dora_enabled = v;
    }
    #[getter]
    fn kan_dora_enabled(&self) -> bool {
        self.inner.kan_dora_enabled
    }
    #[setter]
    fn set_kan_dora_enabled(&mut self, v: bool) {
        self.inner.kan_dora_enabled = v;
    }
    #[getter]
    fn double_ron_allowed(&self) -> bool {
        self.inner.double_ron_allowed
    }
    #[setter]
    fn set_double_ron_allowed(&mut self, v: bool) {
        self.inner.double_ron_allowed = v;
    }
    #[getter]
    fn tobi_ends_game(&self) -> bool {
        self.inner.tobi_ends_game
    }
    #[setter]
    fn set_tobi_ends_game(&mut self, v: bool) {
        self.inner.tobi_ends_game = v;
    }
    #[getter]
    fn agari_yame(&self) -> bool {
        self.inner.agari_yame
    }
    #[setter]
    fn set_agari_yame(&mut self, v: bool) {
        self.inner.agari_yame = v;
    }
    #[getter]
    fn sudden_death(&self) -> bool {
        self.inner.sudden_death
    }
    #[setter]
    fn set_sudden_death(&mut self, v: bool) {
        self.inner.sudden_death = v;
    }
    #[getter]
    fn kyuushu_kyuuhai(&self) -> bool {
        self.inner.kyuushu_kyuuhai
    }
    #[setter]
    fn set_kyuushu_kyuuhai(&mut self, v: bool) {
        self.inner.kyuushu_kyuuhai = v;
    }
    #[getter]
    fn sufuurenta(&self) -> bool {
        self.inner.sufuurenta
    }
    #[setter]
    fn set_sufuurenta(&mut self, v: bool) {
        self.inner.sufuurenta = v;
    }
    #[getter]
    fn suukansansen(&self) -> bool {
        self.inner.suukansansen
    }
    #[setter]
    fn set_suukansansen(&mut self, v: bool) {
        self.inner.suukansansen = v;
    }
    #[getter]
    fn suucha_riichi(&self) -> bool {
        self.inner.suucha_riichi
    }
    #[setter]
    fn set_suucha_riichi(&mut self, v: bool) {
        self.inner.suucha_riichi = v;
    }
    #[getter]
    fn nagashi_mangan(&self) -> bool {
        self.inner.nagashi_mangan
    }
    #[setter]
    fn set_nagashi_mangan(&mut self, v: bool) {
        self.inner.nagashi_mangan = v;
    }
    #[getter]
    fn split_tie_uma(&self) -> bool {
        self.inner.split_tie_uma
    }
    #[setter]
    fn set_split_tie_uma(&mut self, v: bool) {
        self.inner.split_tie_uma = v;
    }
    #[getter]
    fn allow_riichi_without_next_draw(&self) -> bool {
        self.inner.allow_riichi_without_next_draw
    }
    #[setter]
    fn set_allow_riichi_without_next_draw(&mut self, v: bool) {
        self.inner.allow_riichi_without_next_draw = v;
    }
    #[getter]
    fn double_wind_4fu(&self) -> bool {
        self.inner.double_wind_4fu
    }
    #[setter]
    fn set_double_wind_4fu(&mut self, v: bool) {
        self.inner.double_wind_4fu = v;
    }
    #[getter]
    fn allows_ron_on_kita(&self) -> bool {
        self.inner.allows_ron_on_kita
    }
    #[setter]
    fn set_allows_ron_on_kita(&mut self, v: bool) {
        self.inner.allows_ron_on_kita = v;
    }
    #[getter]
    fn kita_ron_kokushi_only(&self) -> bool {
        self.inner.kita_ron_kokushi_only
    }
    #[setter]
    fn set_kita_ron_kokushi_only(&mut self, v: bool) {
        self.inner.kita_ron_kokushi_only = v;
    }
    #[getter]
    fn kita_breaks_ippatsu_immediately(&self) -> bool {
        self.inner.kita_breaks_ippatsu_immediately
    }
    #[setter]
    fn set_kita_breaks_ippatsu_immediately(&mut self, v: bool) {
        self.inner.kita_breaks_ippatsu_immediately = v;
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

// ---------------------------------------------------------------------------
// Action & Action3P
// ---------------------------------------------------------------------------

#[pyclass(name = "Action", module = "bakkai_arena._native", from_py_object)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyAction {
    pub inner: Action,
}

impl From<Action> for PyAction {
    fn from(inner: Action) -> Self {
        Self { inner }
    }
}

pub fn action_to_dict<'py>(py: Python<'py>, a: &Action) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("type", a.action_type as i32)?;
    dict.set_item("tile", a.tile)?;
    let cons: Vec<u32> = a.consume_tiles.iter().map(|&x| u32::from(x)).collect();
    dict.set_item("consume_tiles", cons)?;
    dict.set_item("actor", a.actor)?;
    Ok(dict)
}

#[pymethods]
impl PyAction {
    #[new]
    #[pyo3(signature = (action_type=None, tile=None, consume_tiles=vec![], actor=None))]
    pub fn py_new(
        action_type: Option<PyActionType>,
        tile: Option<u8>,
        consume_tiles: Vec<u8>,
        actor: Option<u8>,
    ) -> Self {
        let at = action_type.map_or(ActionType::Discard, Into::into);
        Self {
            inner: Action::new(at, tile, consume_tiles, actor),
        }
    }

    #[getter]
    pub fn action_type(&self) -> PyActionType {
        self.inner.action_type.into()
    }
    #[setter]
    pub fn set_action_type(&mut self, v: PyActionType) {
        self.inner.action_type = v.into();
    }
    #[getter]
    pub fn tile(&self) -> Option<u8> {
        self.inner.tile
    }
    #[setter]
    pub fn set_tile(&mut self, v: Option<u8>) {
        self.inner.tile = v;
    }
    #[getter]
    pub fn consume_tiles(&self) -> Vec<u32> {
        self.inner
            .consume_tiles
            .iter()
            .map(|&x| u32::from(x))
            .collect()
    }
    #[setter]
    pub fn set_consume_tiles(&mut self, mut v: Vec<u8>) {
        v.sort();
        self.inner.consume_tiles = v;
    }
    #[getter]
    pub fn actor(&self) -> Option<u8> {
        self.inner.actor
    }
    #[setter]
    pub fn set_actor(&mut self, v: Option<u8>) {
        self.inner.actor = v;
    }

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        action_to_dict(py, &self.inner)
    }

    pub fn to_mjai(&self) -> String {
        self.inner.to_mjai()
    }

    pub fn encode(&self) -> PyResult<i32> {
        self.inner.encode().map_err(val_err)
    }

    fn __repr__(&self) -> String {
        self.inner.repr()
    }
    fn __str__(&self) -> String {
        self.inner.repr()
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
    fn __hash__(&self) -> u64 {
        let mut h = DefaultHasher::new();
        (self.inner.action_type as i32).hash(&mut h);
        self.inner.tile.hash(&mut h);
        self.inner.consume_tiles.hash(&mut h);
        self.inner.actor.hash(&mut h);
        h.finish()
    }
}

#[pyclass(name = "Action3P", module = "bakkai_arena._native", from_py_object)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyAction3P {
    pub inner: Action3P,
}

impl From<Action3P> for PyAction3P {
    fn from(inner: Action3P) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyAction3P {
    #[new]
    #[pyo3(signature = (action_type=None, tile=None, consume_tiles=vec![], actor=None))]
    pub fn py_new(
        action_type: Option<PyActionType>,
        tile: Option<u8>,
        consume_tiles: Vec<u8>,
        actor: Option<u8>,
    ) -> Self {
        let at = action_type.map_or(ActionType::Discard, Into::into);
        Self {
            inner: Action3P::from_action(Action::new(at, tile, consume_tiles, actor)),
        }
    }

    #[getter]
    pub fn action_type(&self) -> PyActionType {
        self.inner.0.action_type.into()
    }
    #[setter]
    pub fn set_action_type(&mut self, v: PyActionType) {
        self.inner.0.action_type = v.into();
    }
    #[getter]
    pub fn tile(&self) -> Option<u8> {
        self.inner.0.tile
    }
    #[setter]
    pub fn set_tile(&mut self, v: Option<u8>) {
        self.inner.0.tile = v;
    }
    #[getter]
    pub fn consume_tiles(&self) -> Vec<u32> {
        self.inner
            .0
            .consume_tiles
            .iter()
            .map(|&x| u32::from(x))
            .collect()
    }
    #[setter]
    pub fn set_consume_tiles(&mut self, mut v: Vec<u8>) {
        v.sort();
        self.inner.0.consume_tiles = v;
    }
    #[getter]
    pub fn actor(&self) -> Option<u8> {
        self.inner.0.actor
    }
    #[setter]
    pub fn set_actor(&mut self, v: Option<u8>) {
        self.inner.0.actor = v;
    }

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        action_to_dict(py, &self.inner.0)
    }

    pub fn to_mjai(&self) -> String {
        self.inner.to_mjai()
    }

    pub fn encode(&self) -> PyResult<i32> {
        self.inner.encode().map_err(val_err)
    }

    fn __repr__(&self) -> String {
        self.inner.0.repr()
    }
    fn __str__(&self) -> String {
        self.inner.0.repr()
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
    fn __hash__(&self) -> u64 {
        let mut h = DefaultHasher::new();
        (self.inner.0.action_type as i32).hash(&mut h);
        self.inner.0.tile.hash(&mut h);
        self.inner.0.consume_tiles.hash(&mut h);
        self.inner.0.actor.hash(&mut h);
        h.finish()
    }
}

/// Wrapper accepting either `Action` or `Action3P` from Python.
pub struct AnyAction(pub Action);

impl<'a, 'py> FromPyObject<'a, 'py> for AnyAction {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(a) = obj.extract::<PyAction>() {
            Ok(AnyAction(a.inner))
        } else if let Ok(a3p) = obj.extract::<PyAction3P>() {
            Ok(AnyAction(a3p.inner.0))
        } else {
            Err(PyTypeError::new_err("expected Action or Action3P"))
        }
    }
}

// ---------------------------------------------------------------------------
// HandEvaluator & HandEvaluator3P
// ---------------------------------------------------------------------------

#[pyclass(name = "HandEvaluator", module = "bakkai_arena._native")]
pub struct PyHandEvaluator {
    pub inner: HandEvaluator,
}

#[pymethods]
impl PyHandEvaluator {
    #[new]
    #[pyo3(signature = (tiles_136, melds=vec![], rule=None))]
    pub fn py_new(tiles_136: Vec<u8>, melds: Vec<PyMeld>, rule: Option<PyGameRule>) -> Self {
        let m: Vec<Meld> = melds.into_iter().map(|x| x.inner).collect();
        let inner = match rule {
            Some(r) => HandEvaluator::with_rule(tiles_136, m, r.inner),
            None => HandEvaluator::new(tiles_136, m),
        };
        Self { inner }
    }

    #[staticmethod]
    #[pyo3(signature = (text, rule=None))]
    pub fn hand_from_text(text: &str, rule: Option<PyGameRule>) -> PyResult<Self> {
        let mut inner = HandEvaluator::hand_from_text(text).map_err(val_err)?;
        if let Some(r) = rule {
            inner.rule = r.inner;
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (win_tile, dora_indicators=vec![], ura_indicators=vec![], conditions=None))]
    pub fn calc(
        &self,
        win_tile: u8,
        dora_indicators: Vec<u8>,
        ura_indicators: Vec<u8>,
        conditions: Option<PyConditions>,
    ) -> PyWinResult {
        self.inner
            .calc(
                win_tile,
                dora_indicators,
                ura_indicators,
                conditions.map(|c| c.inner),
            )
            .into()
    }

    pub fn is_tenpai(&self) -> bool {
        self.inner.is_tenpai()
    }

    pub fn get_waits_u8(&self) -> Vec<u32> {
        self.inner
            .get_waits_u8()
            .into_iter()
            .map(u32::from)
            .collect()
    }

    pub fn get_waits(&self) -> Vec<u32> {
        self.inner.get_waits()
    }
}

#[pyclass(name = "HandEvaluator3P", module = "bakkai_arena._native")]
pub struct PyHandEvaluator3P {
    pub inner: HandEvaluator3P,
}

#[pymethods]
impl PyHandEvaluator3P {
    #[new]
    #[pyo3(signature = (tiles_136, melds=vec![], rule=None))]
    pub fn py_new(tiles_136: Vec<u8>, melds: Vec<PyMeld>, rule: Option<PyGameRule>) -> Self {
        let m: Vec<Meld> = melds.into_iter().map(|x| x.inner).collect();
        let inner = match rule {
            Some(r) => HandEvaluator3P::with_rule(tiles_136, m, r.inner),
            None => HandEvaluator3P::new(tiles_136, m),
        };
        Self { inner }
    }

    #[staticmethod]
    #[pyo3(signature = (text, rule=None))]
    pub fn hand_from_text(text: &str, rule: Option<PyGameRule>) -> PyResult<Self> {
        let mut inner = HandEvaluator3P::hand_from_text(text).map_err(val_err)?;
        if let Some(r) = rule {
            inner.rule = r.inner;
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (win_tile, dora_indicators=vec![], ura_indicators=vec![], conditions=None))]
    pub fn calc(
        &self,
        win_tile: u8,
        dora_indicators: Vec<u8>,
        ura_indicators: Vec<u8>,
        conditions: Option<PyConditions>,
    ) -> PyWinResult {
        self.inner
            .calc(
                win_tile,
                dora_indicators,
                ura_indicators,
                conditions.map(|c| c.inner),
            )
            .into()
    }

    pub fn is_tenpai(&self) -> bool {
        self.inner.is_tenpai()
    }

    pub fn get_waits_u8(&self) -> Vec<u32> {
        self.inner
            .get_waits_u8()
            .into_iter()
            .map(u32::from)
            .collect()
    }

    pub fn get_waits(&self) -> Vec<u32> {
        self.inner.get_waits()
    }
}

// ---------------------------------------------------------------------------
// MahJax LUT & Tactical Batch Functions (all GIL-free on batch paths)
// ---------------------------------------------------------------------------

fn validate_tile_counts_le4(name: &str, counts: &[u8]) -> PyResult<()> {
    if let Some((idx, &val)) = counts.iter().enumerate().find(|&(_, &v)| v > 4) {
        return Err(val_err(format!("{name}[{idx}] = {val} exceeds maximum 4")));
    }
    Ok(())
}

fn validate_n_meld(n_meld: usize) -> PyResult<()> {
    if n_meld > 4 {
        return Err(val_err(format!("n_meld = {n_meld} exceeds maximum 4")));
    }
    Ok(())
}

fn validate_n_melds(n_melds: &[u8]) -> PyResult<()> {
    if let Some((idx, &val)) = n_melds.iter().enumerate().find(|&(_, &v)| v > 4) {
        return Err(val_err(format!("n_melds[{idx}] = {val} exceeds maximum 4")));
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (counts_34, n_meld=0))]
pub fn mahjax_shanten(counts_34: Vec<u8>, n_meld: usize) -> PyResult<i8> {
    if counts_34.len() != 34 {
        return Err(val_err("counts_34 must have length 34"));
    }
    validate_tile_counts_le4("counts_34", &counts_34)?;
    validate_n_meld(n_meld)?;
    let mut arr = [0u8; 34];
    arr.copy_from_slice(&counts_34);
    let codes = encode34(&arr);
    Ok(luts().shanten(&arr, &codes, n_meld))
}

#[pyfunction]
#[pyo3(signature = (counts_34, n_meld=0))]
pub fn mahjax_shanten_3p(counts_34: Vec<u8>, n_meld: usize) -> PyResult<i8> {
    if counts_34.len() != 34 {
        return Err(val_err("counts_34 must have length 34"));
    }
    validate_tile_counts_le4("counts_34", &counts_34)?;
    validate_n_meld(n_meld)?;
    let mut arr = [0u8; 34];
    arr.copy_from_slice(&counts_34);
    let codes = encode34(&arr);
    Ok(luts().shanten_3p(&arr, &codes, n_meld))
}

#[pyfunction]
#[pyo3(signature = (counts_34, n_meld=0, owned_34=None))]
pub fn mahjax_wait_mask(
    counts_34: Vec<u8>,
    n_meld: usize,
    owned_34: Option<Vec<u8>>,
) -> PyResult<u64> {
    if counts_34.len() != 34 {
        return Err(val_err("counts_34 must have length 34"));
    }
    validate_tile_counts_le4("counts_34", &counts_34)?;
    validate_n_meld(n_meld)?;
    let mut arr = [0u8; 34];
    arr.copy_from_slice(&counts_34);
    let mut owned = arr;
    if let Some(ow) = owned_34 {
        if ow.len() != 34 {
            return Err(val_err("owned_34 must have length 34"));
        }
        validate_tile_counts_le4("owned_34", &ow)?;
        owned.copy_from_slice(&ow);
    }
    let codes = encode34(&arr);
    Ok(luts().wait_mask_34(&arr, &codes, n_meld, &owned))
}

#[pyfunction]
#[pyo3(signature = (counts_34, n_meld=0, owned_34=None))]
pub fn mahjax_wait_mask_3p(
    counts_34: Vec<u8>,
    n_meld: usize,
    owned_34: Option<Vec<u8>>,
) -> PyResult<u64> {
    if counts_34.len() != 34 {
        return Err(val_err("counts_34 must have length 34"));
    }
    validate_tile_counts_le4("counts_34", &counts_34)?;
    validate_n_meld(n_meld)?;
    let mut arr = [0u8; 34];
    arr.copy_from_slice(&counts_34);
    let mut owned = arr;
    if let Some(ow) = owned_34 {
        if ow.len() != 34 {
            return Err(val_err("owned_34 must have length 34"));
        }
        validate_tile_counts_le4("owned_34", &ow)?;
        owned.copy_from_slice(&ow);
    }
    let codes = encode34(&arr);
    Ok(luts().wait_mask_34_3p(&arr, &codes, n_meld, &owned))
}

#[pyfunction]
#[pyo3(signature = (counts_flat, n_melds=None))]
pub fn mahjax_batch_shanten<'py>(
    py: Python<'py>,
    counts_flat: &[u8],
    n_melds: Option<&[u8]>,
) -> PyResult<Bound<'py, PyBytes>> {
    if !counts_flat.len().is_multiple_of(34) {
        return Err(val_err("counts_flat length must be a multiple of 34"));
    }
    validate_tile_counts_le4("counts_flat", counts_flat)?;
    let b = counts_flat.len() / 34;
    if let Some(nm) = n_melds {
        if nm.len() != b {
            return Err(val_err("n_melds length must equal batch size"));
        }
        validate_n_melds(nm)?;
    }
    let out: Vec<u8> = py.detach(|| {
        batch_shanten_4p(counts_flat, n_melds)
            .into_iter()
            .map(|v| v as u8)
            .collect()
    });
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (counts_flat, n_melds=None))]
pub fn mahjax_batch_shanten_3p<'py>(
    py: Python<'py>,
    counts_flat: &[u8],
    n_melds: Option<&[u8]>,
) -> PyResult<Bound<'py, PyBytes>> {
    if !counts_flat.len().is_multiple_of(34) {
        return Err(val_err("counts_flat length must be a multiple of 34"));
    }
    validate_tile_counts_le4("counts_flat", counts_flat)?;
    let b = counts_flat.len() / 34;
    if let Some(nm) = n_melds {
        if nm.len() != b {
            return Err(val_err("n_melds length must equal batch size"));
        }
        validate_n_melds(nm)?;
    }
    let out: Vec<u8> = py.detach(|| {
        batch_shanten_3p(counts_flat, n_melds)
            .into_iter()
            .map(|v| v as u8)
            .collect()
    });
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (counts_flat, unseen_flat=None, n_melds=None))]
pub fn mahjax_batch_ukeire_4p<'py>(
    py: Python<'py>,
    counts_flat: &[u8],
    unseen_flat: Option<&[u8]>,
    n_melds: Option<&[u8]>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if !counts_flat.len().is_multiple_of(34) {
        return Err(val_err("counts_flat length must be a multiple of 34"));
    }
    validate_tile_counts_le4("counts_flat", counts_flat)?;
    let b = counts_flat.len() / 34;
    if let Some(v) = unseen_flat {
        if v.len() != counts_flat.len() {
            return Err(val_err("unseen_flat must match counts_flat length"));
        }
        validate_tile_counts_le4("unseen_flat", v)?;
    }
    if let Some(nm) = n_melds {
        if nm.len() != b {
            return Err(val_err("n_melds length must equal batch size"));
        }
        validate_n_melds(nm)?;
    }
    let (sh_bytes, uke_bytes) = py.detach(|| {
        let default_unseen: Vec<u8>;
        let unseen = match unseen_flat {
            Some(v) => v,
            None => {
                default_unseen = counts_flat.iter().map(|&c| 4u8.saturating_sub(c)).collect();
                &default_unseen
            }
        };
        let (sh, uke) = batch_ukeire_4p(counts_flat, unseen, n_melds);
        let sh_u8: Vec<u8> = sh.into_iter().map(|v| v as u8).collect();
        let mut uke_le = Vec::with_capacity(uke.len() * 2);
        for v in uke {
            uke_le.extend_from_slice(&v.to_le_bytes());
        }
        (sh_u8, uke_le)
    });
    Ok((PyBytes::new(py, &sh_bytes), PyBytes::new(py, &uke_bytes)))
}

#[pyfunction]
pub fn mahjax_export_luts<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let (shanten_bytes, hand_bytes) = py.detach(|| {
        let lut = luts();
        (lut.shanten_lut_bytes(), lut.hand_lut_le_bytes())
    });
    let lut = luts();
    let d = PyDict::new(py);
    d.set_item("shanten_lut", PyBytes::new(py, &shanten_bytes))?;
    d.set_item("suit_cap_lut", PyBytes::new(py, lut.suit_cap_lut_bytes()))?;
    d.set_item("hand_lut", PyBytes::new(py, &hand_bytes))?;
    Ok(d)
}

fn validate_faces_37(name: &str, faces: &[u8]) -> PyResult<()> {
    if let Some((idx, &val)) = faces.iter().enumerate().find(|&(_, &v)| v >= 37) {
        return Err(val_err(format!("{name}[{idx}] = {val} must be in 0..37")));
    }
    Ok(())
}

fn parse_tactical_melds(melds: &Bound<'_, PyList>) -> PyResult<Vec<TacticalMeld>> {
    let mut out = Vec::with_capacity(melds.len());
    for item in melds.iter() {
        let d = item.cast::<PyDict>()?;
        let kind: u8 = d
            .get_item("kind")?
            .ok_or_else(|| val_err("meld missing kind"))?
            .extract()?;
        let tiles_v: Vec<u8> = if let Some(v) = d.get_item("faces37")? {
            v.extract()?
        } else {
            d.get_item("tiles")?
                .ok_or_else(|| val_err("meld missing faces37/tiles"))?
                .extract()?
        };
        validate_faces_37("meld faces37", &tiles_v)?;
        let mut faces37 = [0u8; 4];
        let len = tiles_v.len().min(4) as u8;
        for (i, &t) in tiles_v.iter().take(4).enumerate() {
            faces37[i] = t;
        }
        out.push(TacticalMeld { kind, len, faces37 });
    }
    Ok(out)
}

#[pyfunction]
#[allow(
    clippy::too_many_arguments,
    reason = "PyO3 accepts the feature arrays separately before constructing DeepSelfInput"
)]
#[pyo3(name = "compute_deep_self_features", signature = (
    counts_34,
    aka_hand,
    own_melds,
    unseen_34,
    dora_inds_37,
    dora_mult_34,
    legal_disc_34,
    own_river_mask,
    seat,
    oya,
    bakaze_idx,
    kyoku,
    scores,
    cur_sh,
    own_mid_tedashi=0,
    own_early_honors=0,
))]
pub fn compute_deep_self_features_py<'py>(
    py: Python<'py>,
    counts_34: Vec<u8>,
    aka_hand: [bool; 3],
    own_melds: &Bound<'py, PyList>,
    unseen_34: Vec<u8>,
    dora_inds_37: Vec<u8>,
    dora_mult_34: Vec<u8>,
    legal_disc_34: Vec<bool>,
    own_river_mask: u64,
    seat: u8,
    oya: u8,
    bakaze_idx: u8,
    kyoku: u8,
    scores: [i32; 4],
    cur_sh: i8,
    own_mid_tedashi: u8,
    own_early_honors: u8,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if counts_34.len() != 34
        || unseen_34.len() != 34
        || dora_mult_34.len() != 34
        || legal_disc_34.len() != 34
    {
        return Err(val_err(
            "invalid input slice lengths for compute_deep_self_features",
        ));
    }
    validate_tile_counts_le4("counts_34", &counts_34)?;
    validate_tile_counts_le4("unseen_34", &unseen_34)?;
    validate_faces_37("dora_inds_37", &dora_inds_37)?;
    if seat >= 4 || oya >= 4 || bakaze_idx >= 4 {
        return Err(val_err("seat, oya, and bakaze_idx must be in 0..4"));
    }
    let melds = parse_tactical_melds(own_melds)?;
    if melds.len() > 4 {
        return Err(val_err("own_melds length exceeds maximum 4"));
    }
    let mut c34 = [0u8; 34];
    c34.copy_from_slice(&counts_34);
    let mut u34 = [0u8; 34];
    u34.copy_from_slice(&unseen_34);
    let mut dm34 = [0u8; 34];
    dm34.copy_from_slice(&dora_mult_34);
    let mut ld34 = [false; 34];
    ld34.copy_from_slice(&legal_disc_34);
    let inp = DeepSelfInput {
        counts34: c34,
        aka_hand,
        own_melds: melds,
        unseen34: u34,
        dora_inds37: dora_inds_37,
        dora_mult: dm34,
        legal_disc34: ld34,
        own_river_mask34: own_river_mask,
        seat,
        oya,
        bakaze_idx,
        kyoku,
        scores,
        cur_sh,
        own_mid_tedashi,
        own_early_honors,
    };
    let (self12, g28) = py.detach(|| compute_deep_self_features(&inp));
    let mut self12_bytes = [0u8; 12 * 34 * 4];
    for (c, row) in self12.iter().enumerate() {
        for (t, &v) in row.iter().enumerate() {
            let idx = (c * 34 + t) * 4;
            self12_bytes[idx..idx + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    let mut g28_bytes = [0u8; 28 * 4];
    for (i, &v) in g28.iter().enumerate() {
        g28_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok((
        PyBytes::new(py, &self12_bytes),
        PyBytes::new(py, &g28_bytes),
    ))
}

#[pyfunction]
#[allow(
    clippy::too_many_arguments,
    reason = "PyO3 accepts the call context and feature arrays before constructing CallLookaheadInput"
)]
#[pyo3(name = "compute_call_lookahead", signature = (
    counts_34,
    aka_hand,
    own_melds,
    unseen_34,
    dora_inds_37,
    dora_mult_34,
    mask_46,
    is_call_response,
    offered_t34,
    offered_is_red,
    seat,
    oya,
    bakaze_idx,
    cur_sh,
    kan_mask=None,
    is_riichi=false,
))]
pub fn compute_call_lookahead_py<'py>(
    py: Python<'py>,
    counts_34: Vec<u8>,
    aka_hand: [bool; 3],
    own_melds: &Bound<'py, PyList>,
    unseen_34: Vec<u8>,
    dora_inds_37: Vec<u8>,
    dora_mult_34: Vec<u8>,
    mask_46: Vec<bool>,
    is_call_response: bool,
    offered_t34: Option<u8>,
    offered_is_red: bool,
    seat: u8,
    oya: u8,
    bakaze_idx: u8,
    cur_sh: i8,
    kan_mask: Option<Vec<bool>>,
    is_riichi: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    if counts_34.len() != 34
        || unseen_34.len() != 34
        || dora_mult_34.len() != 34
        || mask_46.len() != 46
    {
        return Err(val_err(
            "invalid input slice lengths for compute_call_lookahead",
        ));
    }
    validate_tile_counts_le4("counts_34", &counts_34)?;
    validate_tile_counts_le4("unseen_34", &unseen_34)?;
    validate_faces_37("dora_inds_37", &dora_inds_37)?;
    if seat >= 4 || oya >= 4 || bakaze_idx >= 4 {
        return Err(val_err("seat, oya, and bakaze_idx must be in 0..4"));
    }
    if let Some(t) = offered_t34
        && t >= 34
    {
        return Err(val_err(format!("offered_t34 {t} must be in 0..34")));
    }
    let km = if let Some(k) = kan_mask {
        if k.len() != 34 {
            return Err(val_err("kan_mask must have length 34"));
        }
        let mut arr = [false; 34];
        arr.copy_from_slice(&k);
        Some(arr)
    } else {
        None
    };
    let melds = parse_tactical_melds(own_melds)?;
    if melds.len() > 4 {
        return Err(val_err("own_melds length exceeds maximum 4"));
    }
    let mut c34 = [0u8; 34];
    c34.copy_from_slice(&counts_34);
    let mut u34 = [0u8; 34];
    u34.copy_from_slice(&unseen_34);
    let mut dm34 = [0u8; 34];
    dm34.copy_from_slice(&dora_mult_34);
    let mut m46 = [false; 46];
    m46.copy_from_slice(&mask_46);
    let inp = CallLookaheadInput {
        counts34: c34,
        aka_hand,
        own_melds: melds,
        unseen34: u34,
        dora_inds37: dora_inds_37,
        dora_mult: dm34,
        mask46: m46,
        is_call_response,
        offered_t34,
        offered_is_red,
        seat,
        oya,
        bakaze_idx,
        cur_sh,
        kan_mask: km,
        is_riichi,
    };
    let cf = py.detach(|| compute_call_lookahead(&inp));
    let mut bytes = [0u8; 5 * 10 * 4];
    for (r, row) in cf.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            let idx = (r * 10 + c) * 4;
            bytes[idx..idx + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    Ok(PyBytes::new(py, &bytes))
}
