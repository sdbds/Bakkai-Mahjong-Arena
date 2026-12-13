//! PyO3 bindings for GIL-free `ArenaVecEnv` and `ArenaRolloutPool`.

use std::sync::{Arc, OnceLock};

use arena_env::rollout_pool::{ArenaRolloutPool, BranchOutcome, RolloutSpec};
use arena_env::vec_env::{
    ArenaBatch, ArenaEnvConfig, ArenaVecEnv, FinishedMatch, MAX_CONCEALED, MAX_DISCARDS, MAX_DORA,
    MAX_KITA, MAX_MELDS, MELD_STRIDE, MatchKyokuStats, V5Batch, resolve_v5_raw_action,
};
use arena_lut::action::Action;
use arena_lut::rule::GameRule;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use crate::py_obs::v5_features_to_py;
use crate::py_types::{AnyAction, PyAction, PyGameRule};
use crate::riichi_env::RiichiEnv;

fn val_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

fn put_bytes(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    name: &str,
    bytes: &[u8],
    dtype: &str,
    shape: Vec<usize>,
) -> PyResult<()> {
    dict.set_item(name, (PyBytes::new(py, bytes), dtype, shape))
}

fn put_le<T, const N: usize>(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    name: &str,
    values: &[T],
    to_bytes: impl Fn(&T) -> [u8; N],
    dtype: &str,
    shape: Vec<usize>,
) -> PyResult<()> {
    let pb = PyBytes::new_with(py, values.len() * N, |buf| {
        for (dst, v) in buf.chunks_exact_mut(N).zip(values.iter()) {
            dst.copy_from_slice(&to_bytes(v));
        }
        Ok(())
    })?;
    dict.set_item(name, (pb, dtype, shape))
}

fn put_bools(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    name: &str,
    values: &[bool],
    shape: Vec<usize>,
) -> PyResult<()> {
    let pb = PyBytes::new_with(py, values.len(), |buf| {
        for (dst, &v) in buf.iter_mut().zip(values.iter()) {
            *dst = u8::from(v);
        }
        Ok(())
    })?;
    dict.set_item(name, (pb, "?", shape))
}

fn batch_to_py<'py>(py: Python<'py>, b: &ArenaBatch) -> PyResult<Bound<'py, PyDict>> {
    let n = b.len();
    let np = b.num_players;
    let a = b.action_space;
    let d = PyDict::new(py);
    put_le(
        py,
        &d,
        "env",
        &b.rows,
        |r| r.env.to_le_bytes(),
        "<u4",
        vec![n],
    )?;
    put_le(py, &d, "seat", &b.rows, |r| [r.seat], "u1", vec![n])?;
    put_le(
        py,
        &d,
        "game_id",
        &b.game_id,
        |v| v.to_le_bytes(),
        "<u8",
        vec![n],
    )?;
    put_bytes(py, &d, "phase", &b.phase, "u1", vec![n])?;
    put_bytes(py, &d, "round_wind", &b.round_wind, "u1", vec![n])?;
    put_bytes(py, &d, "kyoku", &b.kyoku, "u1", vec![n])?;
    put_bytes(py, &d, "honba", &b.honba, "u1", vec![n])?;
    put_le(
        py,
        &d,
        "riichi_sticks",
        &b.riichi_sticks,
        |v| v.to_le_bytes(),
        "<u4",
        vec![n],
    )?;
    put_bytes(py, &d, "oya", &b.oya, "u1", vec![n])?;
    put_bytes(py, &d, "wall_remaining", &b.wall_remaining, "u1", vec![n])?;
    put_le(
        py,
        &d,
        "drawn_tile",
        &b.drawn_tile,
        |v| v.to_le_bytes(),
        "<i2",
        vec![n],
    )?;
    put_le(
        py,
        &d,
        "last_discard",
        &b.last_discard,
        |v| v.to_le_bytes(),
        "<i2",
        vec![n],
    )?;
    put_le(
        py,
        &d,
        "last_discard_seat",
        &b.last_discard_seat,
        |v| [*v as u8],
        "i1",
        vec![n],
    )?;
    put_bytes(py, &d, "hand_counts", &b.hand_counts, "u1", vec![n, 34])?;
    put_bytes(py, &d, "hand_aka", &b.hand_aka, "u1", vec![n, 3])?;
    put_le(
        py,
        &d,
        "concealed_tids",
        &b.concealed_tids,
        |v| v.to_le_bytes(),
        "<i2",
        vec![n, MAX_CONCEALED],
    )?;
    put_le(py, &d, "shanten", &b.shanten, |v| [*v as u8], "i1", vec![n])?;
    put_bools(py, &d, "wait_mask", &b.wait_mask, vec![n, 34])?;
    put_le(
        py,
        &d,
        "scores",
        &b.scores,
        |v| v.to_le_bytes(),
        "<i4",
        vec![n, np],
    )?;
    put_bools(py, &d, "riichi_declared", &b.riichi_declared, vec![n, np])?;
    put_bools(py, &d, "double_riichi", &b.double_riichi, vec![n, np])?;
    put_bools(py, &d, "ippatsu", &b.ippatsu, vec![n, np])?;
    put_bools(py, &d, "riichi_stage", &b.riichi_stage, vec![n])?;
    put_bools(py, &d, "furiten_doujun", &b.furiten_doujun, vec![n])?;
    put_bools(py, &d, "furiten_riichi", &b.furiten_riichi, vec![n])?;
    put_bools(
        py,
        &d,
        "forbidden_discards",
        &b.forbidden_discards,
        vec![n, 34],
    )?;
    put_bools(py, &d, "kan_mask", &b.kan_mask, vec![n, 34])?;
    put_bytes(py, &d, "meld_counts", &b.meld_counts, "u1", vec![n, np])?;
    put_le(
        py,
        &d,
        "melds",
        &b.melds,
        |v| v.to_le_bytes(),
        "<i2",
        vec![n, np, MAX_MELDS, MELD_STRIDE],
    )?;
    put_le(
        py,
        &d,
        "meld_from_who",
        &b.meld_from_who,
        |v| [*v as u8],
        "i1",
        vec![n, np, MAX_MELDS],
    )?;
    put_bools(
        py,
        &d,
        "meld_opened",
        &b.meld_opened,
        vec![n, np, MAX_MELDS],
    )?;
    put_le(
        py,
        &d,
        "meld_called_tile",
        &b.meld_called_tile,
        |v| v.to_le_bytes(),
        "<i2",
        vec![n, np, MAX_MELDS],
    )?;
    put_le(
        py,
        &d,
        "kita_tiles",
        &b.kita_tiles,
        |v| v.to_le_bytes(),
        "<i2",
        vec![n, np, MAX_KITA],
    )?;
    put_le(
        py,
        &d,
        "discards",
        &b.discards,
        |v| v.to_le_bytes(),
        "<i2",
        vec![n, np, MAX_DISCARDS],
    )?;
    put_bools(
        py,
        &d,
        "discard_tsumogiri",
        &b.discard_tsumogiri,
        vec![n, np, MAX_DISCARDS],
    )?;
    put_bools(
        py,
        &d,
        "discard_riichi",
        &b.discard_riichi,
        vec![n, np, MAX_DISCARDS],
    )?;
    put_le(
        py,
        &d,
        "dora_indicators",
        &b.dora_indicators,
        |v| v.to_le_bytes(),
        "<i2",
        vec![n, MAX_DORA],
    )?;
    put_bools(py, &d, "legal_mask", &b.legal_mask, vec![n, a])?;
    Ok(d)
}

fn stats_to_py<'py>(
    py: Python<'py>,
    s: &MatchKyokuStats,
    np: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("kyokus", s.kyokus[..np].to_vec())?;
    d.set_item("riichi", s.riichi[..np].to_vec())?;
    d.set_item("furo", s.furo[..np].to_vec())?;
    d.set_item("wins", s.wins[..np].to_vec())?;
    d.set_item("dealins", s.dealins[..np].to_vec())?;
    d.set_item("furo_wins", s.furo_wins[..np].to_vec())?;
    d.set_item("mangan_dealins", s.mangan_dealins[..np].to_vec())?;
    d.set_item("win_pts_sum", s.win_pts_sum[..np].to_vec())?;
    d.set_item("win_pts_cnt", s.win_pts_cnt[..np].to_vec())?;
    d.set_item("dealin_pts_sum", s.dealin_pts_sum[..np].to_vec())?;
    d.set_item("dealin_pts_cnt", s.dealin_pts_cnt[..np].to_vec())?;
    d.set_item("south_mid_kyokus", s.south_mid_kyokus[..np].to_vec())?;
    d.set_item("south_mid_dealins", s.south_mid_dealins[..np].to_vec())?;
    d.set_item("south_4th_kyokus", s.south_4th_kyokus[..np].to_vec())?;
    d.set_item("south_4th_wins", s.south_4th_wins[..np].to_vec())?;
    d.set_item("south_4th_dealins", s.south_4th_dealins[..np].to_vec())?;
    d.set_item("zero_win", s.zero_win[..np].to_vec())?;
    Ok(d)
}

fn finished_to_py<'py>(py: Python<'py>, items: &[FinishedMatch]) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for f in items {
        let np = f.scores.len().min(4);
        let d = PyDict::new(py);
        d.set_item("env", f.env)?;
        d.set_item("game_id", f.game_id)?;
        d.set_item("seed", f.seed)?;
        d.set_item("scores", f.scores.clone())?;
        d.set_item("ranks", f.ranks.clone())?;
        d.set_item("payoffs_pt", f.payoffs_pt.clone())?;
        d.set_item("stats", stats_to_py(py, &f.stats, np)?)?;
        d.set_item("mjai_log", f.mjai_log.clone())?;
        out.append(d)?;
    }
    Ok(out)
}

fn v5_batch_to_py<'py>(py: Python<'py>, batch: &V5Batch) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for r in &batch.rows {
        let d = PyDict::new(py);
        d.set_item("row_idx", r.row_idx)?;
        d.set_item("env", r.env)?;
        d.set_item("seat", r.seat)?;
        d.set_item("immediate_action_id", r.immediate_action_id)?;
        match &r.features {
            Some(f) => d.set_item("features", v5_features_to_py(py, f)?)?,
            None => d.set_item("features", py.None())?,
        }
        out.append(d)?;
    }
    Ok(out)
}

fn branch_outcomes_to_py<'py>(
    py: Python<'py>,
    items: &[Option<BranchOutcome>],
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for opt in items {
        match opt {
            None => out.append(py.None())?,
            Some(b) => {
                let d = PyDict::new(py);
                d.set_item("branch_idx", b.branch_idx)?;
                d.set_item("viewer_seat", b.viewer_seat)?;
                d.set_item("root_action_id", b.root_action_id)?;
                d.set_item("done", b.done)?;
                d.set_item("match_done", b.match_done)?;
                d.set_item("scores", b.scores.clone())?;
                d.set_item("viewer_score_delta", b.viewer_score_delta)?;
                d.set_item("ranks", b.ranks.clone())?;
                d.set_item("payoffs_pt", b.payoffs_pt.clone())?;
                out.append(d)?;
            }
        }
    }
    Ok(out)
}

fn parse_game_mode(mode: &str) -> PyResult<u8> {
    match mode {
        "4p-red-single" | "4p-single" => Ok(0),
        "4p-red-east" | "4p-east" => Ok(1),
        "4p-red-half" | "4p-south" | "4p-hanchan" => Ok(2),
        "3p-red-single" | "3p-single" => Ok(3),
        "3p-red-east" | "3p-east" => Ok(4),
        "3p-red-half" | "3p-south" | "3p-hanchan" => Ok(5),
        _ => Err(val_err(format!("unsupported game_mode {mode:?}"))),
    }
}

static DEFAULT_THREAD_POOL: OnceLock<Arc<rayon::ThreadPool>> = OnceLock::new();

fn get_or_build_thread_pool(threads: usize) -> PyResult<Arc<rayon::ThreadPool>> {
    if threads == 0 {
        if let Some(pool) = DEFAULT_THREAD_POOL.get() {
            return Ok(Arc::clone(pool));
        }
        let built = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(0)
                .build()
                .map_err(val_err)?,
        );
        return Ok(Arc::clone(DEFAULT_THREAD_POOL.get_or_init(|| built)));
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map(Arc::new)
        .map_err(val_err)
}

#[pyclass(name = "NativeVecEnv", module = "bakkai_arena._native")]
pub struct NativeVecEnv {
    inner: ArenaVecEnv,
    pool: Arc<rayon::ThreadPool>,
}

#[pymethods]
impl NativeVecEnv {
    #[new]
    #[pyo3(signature = (
        num_envs,
        base_seed=1,
        game_mode="4p-red-half",
        rule=None,
        skip_single_action=false,
        auto_win=false,
        record_mjai_log=false,
        threads=0,
        seed_stride=1000,
        preserve_aka_actions=false,
        seeds=None,
        stop_on_done=false,
        fuse_riichi_discard=false,
        enable_v5_tracker=false,
        track_kyoku_stats=true,
        walls=None
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "VecEnv exposes independent simulation and batching options to Python callers"
    )]
    pub fn new(
        py: Python<'_>,
        num_envs: usize,
        base_seed: u64,
        game_mode: &str,
        rule: Option<PyGameRule>,
        skip_single_action: bool,
        auto_win: bool,
        record_mjai_log: bool,
        threads: usize,
        seed_stride: u64,
        preserve_aka_actions: bool,
        seeds: Option<Vec<u64>>,
        stop_on_done: bool,
        fuse_riichi_discard: bool,
        enable_v5_tracker: bool,
        track_kyoku_stats: bool,
        walls: Option<Vec<Vec<u8>>>,
    ) -> PyResult<Self> {
        let gm = parse_game_mode(game_mode)?;
        let resolved_rule = rule.map_or_else(
            || {
                if gm >= 3 {
                    GameRule::default_sanma_tenhou()
                } else {
                    GameRule::default_tenhou()
                }
            },
            |r| r.inner,
        );
        let config = ArenaEnvConfig {
            game_mode: gm,
            rule: resolved_rule,
            skip_single_action,
            auto_win,
            record_mjai_log,
            preserve_aka_actions,
            stop_on_done,
            fuse_riichi_discard,
            enable_v5_tracker,
            record_events: false,
            track_kyoku_stats,
        };
        let preset_walls = walls.unwrap_or_default();
        let pool = get_or_build_thread_pool(threads)?;
        let inner = if let Some(explicit_seeds) = seeds {
            if explicit_seeds.is_empty() {
                return Err(val_err("seeds must not be empty"));
            }
            py.detach(|| {
                pool.install(|| {
                    ArenaVecEnv::new_with_seeds_and_walls(&explicit_seeds, config, preset_walls)
                })
            })
            .map_err(val_err)?
        } else {
            if num_envs == 0 {
                return Err(val_err("num_envs must be >= 1"));
            }
            py.detach(|| {
                pool.install(|| {
                    ArenaVecEnv::new_with_stride_and_walls(
                        num_envs,
                        base_seed,
                        seed_stride,
                        config,
                        preset_walls,
                    )
                })
            })
            .map_err(val_err)?
        };
        Ok(Self { inner, pool })
    }

    pub fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }
    pub fn action_space(&self) -> usize {
        self.inner.config().action_space()
    }
    pub fn num_players(&self) -> usize {
        self.inner.config().num_players()
    }
    pub fn games_finished(&self) -> u64 {
        self.inner.games_finished()
    }
    pub fn illegal_action_count(&self) -> u64 {
        self.inner.illegal_action_count()
    }
    pub fn all_done(&self) -> bool {
        self.inner.all_done()
    }
    pub fn rule(&self) -> PyGameRule {
        self.inner.config().rule.into()
    }
    pub fn preserve_aka_actions(&self) -> bool {
        self.inner.config().preserve_aka_actions
    }

    pub fn pending_rows(&self) -> Vec<(u32, u8)> {
        self.inner
            .pending_rows()
            .into_iter()
            .map(|r| (r.env, r.seat))
            .collect()
    }

    #[pyo3(signature = (env_indices, seeds=None))]
    pub fn reset_envs(
        &mut self,
        py: Python<'_>,
        env_indices: Vec<usize>,
        seeds: Option<Vec<u64>>,
    ) -> PyResult<()> {
        let inner = &mut self.inner;
        let pool = &self.pool;
        py.detach(|| pool.install(|| inner.reset_envs(&env_indices, seeds.as_deref())))
            .map_err(val_err)
    }

    pub fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let batch = py.detach(|| self.pool.install(|| self.inner.observe()));
        batch_to_py(py, &batch)
    }

    #[pyo3(signature = (row_filter=None))]
    pub fn observe_v5_batch<'py>(
        &self,
        py: Python<'py>,
        row_filter: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let batch = py
            .detach(|| {
                self.pool
                    .install(|| self.inner.observe_v5_batch(row_filter.as_deref()))
            })
            .map_err(val_err)?;
        v5_batch_to_py(py, &batch)
    }

    pub fn drain_event_words(&mut self) -> Vec<Vec<u32>> {
        self.inner.drain_event_words()
    }

    pub fn drain_mjai_for_seat(&mut self, env: usize, seat: u8) -> PyResult<Vec<String>> {
        self.inner.drain_mjai_for_seat(env, seat).map_err(val_err)
    }

    pub fn drain_mjai_batch(
        &mut self,
        py: Python<'_>,
        targets: Vec<(u32, u8)>,
    ) -> PyResult<Vec<Vec<String>>> {
        let inner = &mut self.inner;
        py.detach(|| inner.drain_mjai_batch(&targets))
            .map_err(val_err)
    }

    pub fn raw_legal_actions(&self, env: usize, seat: u8) -> Option<Vec<PyAction>> {
        self.inner
            .raw_legal_actions(env, seat)
            .map(|acts| acts.iter().cloned().map(PyAction::from).collect())
    }

    #[pyo3(signature = (env, seat, act46, kan_t34=None))]
    pub fn resolve_v5_action(
        &self,
        env: usize,
        seat: u8,
        act46: u8,
        kan_t34: Option<u8>,
    ) -> Option<PyAction> {
        let raw = self.inner.raw_legal_actions(env, seat)?;
        let rule = &self.inner.config().rule;
        resolve_v5_raw_action(raw, act46, kan_t34, rule).map(PyAction::from)
    }

    pub fn resolve_mjai_action_id(&self, env: usize, seat: u8, mjai_json: &str) -> PyResult<u16> {
        self.inner
            .resolve_mjai_action_id(env, seat, mjai_json)
            .map_err(val_err)
    }

    pub fn step<'py>(
        &mut self,
        py: Python<'py>,
        action_ids: Vec<u16>,
    ) -> PyResult<Bound<'py, PyList>> {
        let inner = &mut self.inner;
        let pool = &self.pool;
        let finished = py
            .detach(|| pool.install(|| inner.step(&action_ids)))
            .map_err(val_err)?;
        finished_to_py(py, &finished)
    }

    pub fn step_actions<'py>(
        &mut self,
        py: Python<'py>,
        actions: Vec<AnyAction>,
    ) -> PyResult<Bound<'py, PyList>> {
        let acts: Vec<Action> = actions.into_iter().map(|a| a.0).collect();
        let inner = &mut self.inner;
        let pool = &self.pool;
        let finished = py
            .detach(|| pool.install(|| inner.step_actions(&acts)))
            .map_err(val_err)?;
        finished_to_py(py, &finished)
    }

    #[pyo3(signature = (env_idx, viewer_seats, root_action_ids, seeds, stop_at_kyoku_end=true, threads=0))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method signature exposed to Python callers; preserves public API"
    )]
    pub fn spawn_rollouts(
        &self,
        py: Python<'_>,
        env_idx: usize,
        viewer_seats: Vec<u8>,
        root_action_ids: Vec<u16>,
        seeds: Vec<u64>,
        stop_at_kyoku_end: bool,
        threads: usize,
    ) -> PyResult<NativeRolloutPool> {
        if viewer_seats.len() != root_action_ids.len() || viewer_seats.len() != seeds.len() {
            return Err(val_err(
                "viewer_seats, root_action_ids, and seeds must have identical lengths",
            ));
        }
        let variant = self
            .inner
            .variant(env_idx)
            .ok_or_else(|| val_err(format!("env_idx {env_idx} out of range")))?;
        let specs: Vec<RolloutSpec> = (0..viewer_seats.len())
            .map(|i| RolloutSpec {
                viewer_seat: viewer_seats[i],
                root_action_id: root_action_ids[i],
                determinization_seed: seeds[i],
                stop_at_kyoku_end,
            })
            .collect();
        let config = *self.inner.config();
        let pool = if threads == 0 || threads == self.pool.current_num_threads() {
            Arc::clone(&self.pool)
        } else {
            get_or_build_thread_pool(threads)?
        };
        let rollout = py
            .detach(|| pool.install(|| ArenaRolloutPool::spawn(variant, config, &specs)))
            .map_err(val_err)?;
        Ok(NativeRolloutPool {
            inner: rollout,
            pool,
        })
    }
}

#[pyclass(name = "NativeRolloutPool", module = "bakkai_arena._native")]
pub struct NativeRolloutPool {
    inner: ArenaRolloutPool,
    pool: Arc<rayon::ThreadPool>,
}

#[pymethods]
impl NativeRolloutPool {
    #[staticmethod]
    #[pyo3(signature = (env, viewer_seats, root_action_ids, seeds, skip_single_action=true, auto_win=true, stop_at_kyoku_end=true, threads=0, preserve_aka_actions=false))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Python supplies per-branch arrays separately from rollout policy options"
    )]
    pub fn from_riichi_env(
        py: Python<'_>,
        env: &RiichiEnv,
        viewer_seats: Vec<u8>,
        root_action_ids: Vec<u16>,
        seeds: Vec<u64>,
        skip_single_action: bool,
        auto_win: bool,
        stop_at_kyoku_end: bool,
        threads: usize,
        preserve_aka_actions: bool,
    ) -> PyResult<Self> {
        if viewer_seats.len() != root_action_ids.len() || viewer_seats.len() != seeds.len() {
            return Err(val_err(
                "viewer_seats, root_action_ids, and seeds must have identical lengths",
            ));
        }
        let (gm, rule) = match &env.variant {
            arena_engine::variant::GameStateVariant::FourPlayer(s) => (s.game_mode, s.rule),
            arena_engine::variant::GameStateVariant::ThreePlayer(s) => (s.game_mode, s.rule),
        };
        let config = ArenaEnvConfig {
            game_mode: gm,
            rule,
            skip_single_action,
            auto_win,
            record_mjai_log: false,
            preserve_aka_actions,
            stop_on_done: false,
            fuse_riichi_discard: false,
            enable_v5_tracker: false,
            record_events: false,
            track_kyoku_stats: false,
        };
        let specs: Vec<RolloutSpec> = (0..viewer_seats.len())
            .map(|i| RolloutSpec {
                viewer_seat: viewer_seats[i],
                root_action_id: root_action_ids[i],
                determinization_seed: seeds[i],
                stop_at_kyoku_end,
            })
            .collect();
        let variant = &env.variant;
        let pool = get_or_build_thread_pool(threads)?;
        let inner = py
            .detach(|| pool.install(|| ArenaRolloutPool::spawn(variant, config, &specs)))
            .map_err(val_err)?;
        Ok(Self { inner, pool })
    }

    pub fn num_branches(&self) -> usize {
        self.inner.num_branches()
    }
    pub fn all_done(&self) -> bool {
        self.inner.all_done()
    }

    pub fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let batch = py.detach(|| self.pool.install(|| self.inner.observe()));
        batch_to_py(py, &batch)
    }

    pub fn step(&mut self, py: Python<'_>, action_ids: Vec<u16>) -> PyResult<usize> {
        let inner = &mut self.inner;
        let pool = &self.pool;
        py.detach(|| pool.install(|| inner.step(&action_ids)))
            .map_err(val_err)
    }

    pub fn outcomes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        branch_outcomes_to_py(py, &self.inner.outcomes())
    }
}
