//! PyO3 `RiichiEnv` wrapper backed by zero-JSON `arena_engine::variant::GameStateVariant`
//! and `arena_obs` observation builders.

use std::collections::HashMap;

use arena_engine::replay_types::MjaiEvent;
use arena_engine::state_3p::legal_actions::GameState3PLegalActions;
use arena_engine::state_4p::legal_actions::GameStateLegalActions;
use arena_engine::variant::GameStateVariant;
use arena_lut::action::{Action, ActionEncoder, Phase};
use arena_lut::rule::GameRule;
use arena_obs::{build_observation_3p, build_observation_4p};
use arena_replay::mjai::mask_event_for_seat;
use pyo3::IntoPyObject;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::py_obs::{PyObservation, PyObservation3P};
use crate::py_types::{AnyAction, PyAction, PyGameRule, PyMeld, PyPhase, PyWinResult};

fn validate_len(name: &str, actual: usize, expected: usize) -> PyResult<()> {
    if actual != expected {
        return Err(PyValueError::new_err(format!(
            "{name} length {actual} does not match number of players {expected}"
        )));
    }
    Ok(())
}

fn validate_seat_u32(name: &str, seat: u32, np: usize) -> PyResult<u8> {
    if u64::from(seat) >= np as u64 {
        return Err(PyValueError::new_err(format!(
            "{name} {seat} out of range for {np}-player environment"
        )));
    }
    Ok(seat as u8)
}

fn validate_tiles_u32(name: &str, tiles: &[u32]) -> PyResult<Vec<u8>> {
    let mut out = Vec::with_capacity(tiles.len());
    for &t in tiles {
        if t >= 136 {
            return Err(PyValueError::new_err(format!(
                "{name} contains out-of-range tile id {t}; expected 0..136"
            )));
        }
        out.push(t as u8);
    }
    Ok(out)
}

fn validate_wall_3p(tiles: &[u8]) -> Result<(), String> {
    if tiles.len() != 108 {
        return Err(format!(
            "custom 3P wall must contain exactly 108 tiles, got {}",
            tiles.len()
        ));
    }
    let mut seen = [false; 136];
    for &t in tiles {
        if t >= 136 {
            return Err(format!("custom 3P wall contains out-of-range tile id {t}"));
        }
        if (4..32).contains(&t) {
            return Err(format!(
                "custom 3P wall contains excluded manzu tile id {t}"
            ));
        }
        let idx = usize::from(t);
        if seen[idx] {
            return Err(format!("custom 3P wall contains duplicate tile id {t}"));
        }
        seen[idx] = true;
    }
    Ok(())
}

macro_rules! with_variant {
    ($self:expr, |$s:ident| $body:expr) => {
        match &$self.variant {
            GameStateVariant::FourPlayer($s) => $body,
            GameStateVariant::ThreePlayer($s) => $body,
        }
    };
}

macro_rules! with_variant_mut {
    ($self:expr, |$s:ident| $body:expr) => {
        match &mut $self.variant {
            GameStateVariant::FourPlayer($s) => $body,
            GameStateVariant::ThreePlayer($s) => $body,
        }
    };
}

#[pyclass(name = "RiichiEnv", module = "bakkai_arena._native", from_py_object)]
#[derive(Debug, Clone)]
pub struct RiichiEnv {
    pub variant: GameStateVariant,
    /// Preserve Python integer metadata exactly; only seat projections need a JSON tree.
    external_mjai_log: Vec<String>,
    external_mjai_cursors: [usize; 4],
}

#[pymethods]
impl RiichiEnv {
    #[new]
    #[pyo3(signature = (game_mode=None, skip_mjai_logging=false, seed=None, round_wind=None, rule=None))]
    pub fn new(
        game_mode: Option<Bound<'_, PyAny>>,
        skip_mjai_logging: bool,
        seed: Option<u64>,
        round_wind: Option<u8>,
        rule: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let gt = if let Some(val) = game_mode {
            if val.is_instance_of::<pyo3::types::PyBool>() {
                return Err(PyTypeError::new_err(
                    "game_mode must be a str or int in 0..=5, not bool",
                ));
            }
            if let Ok(s) = val.extract::<String>() {
                match s.as_str() {
                    "4p-red-single" | "4p-single" => 0,
                    "4p-red-east" | "4p-east" => 1,
                    "4p-red-half" | "4p-south" | "4p-hanchan" => 2,
                    "3p-red-single" | "3p-single" => 3,
                    "3p-red-east" | "3p-east" => 4,
                    "3p-red-half" | "3p-south" | "3p-hanchan" => 5,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unsupported RiichiEnv game_mode {other:?}; two-player duels use bakkai_arena.duel.play_local"
                        )));
                    }
                }
            } else if let Ok(n) = val.extract::<i64>() {
                if !(0..=5).contains(&n) {
                    return Err(PyValueError::new_err(format!(
                        "unsupported RiichiEnv game_mode {n}; expected integer 0..=5"
                    )));
                }
                n as u8
            } else {
                return Err(PyTypeError::new_err(
                    "game_mode must be None, str, or int in 0..=5",
                ));
            }
        } else {
            0
        };

        let resolved_rule = if let Some(r_obj) = rule {
            if let Ok(r) = r_obj.extract::<PyGameRule>() {
                r.inner
            } else if let Ok(preset) = r_obj.extract::<String>() {
                GameRule::from_preset(&preset).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "unknown rule preset {preset:?}; available: {:?}",
                        GameRule::PRESET_NAMES
                    ))
                })?
            } else {
                return Err(PyTypeError::new_err(
                    "rule must be a GameRule or preset name string",
                ));
            }
        } else if gt >= 3 {
            GameRule::default_sanma_tenhou()
        } else {
            GameRule::default_tenhou()
        };

        Ok(Self {
            variant: GameStateVariant::try_new(
                gt,
                skip_mjai_logging,
                seed,
                round_wind.unwrap_or(0),
                resolved_rule,
            )
            .map_err(PyValueError::new_err)?,
            external_mjai_log: Vec::new(),
            external_mjai_cursors: [0; 4],
        })
    }

    #[getter]
    pub fn get_rule(&self) -> PyGameRule {
        with_variant!(self, |s| s.rule.into())
    }

    /// Compute final settlement payoffs in points (including `oka` + `uma`) under `self.rule`.
    pub fn payoffs(&self) -> Vec<i32> {
        self.variant.ranks_and_payoffs().1
    }

    #[getter]
    pub fn get_last_error(&self) -> Option<String> {
        self.variant.last_error().map(str::to_owned)
    }

    #[getter]
    pub fn get_wall_remaining(&self) -> u8 {
        with_variant!(self, |s| s.wall.drawable_count)
    }

    // --- Delegation Getters/Setters ---

    #[getter]
    pub fn get_wall(&self) -> Vec<u32> {
        with_variant!(self, |s| s
            .wall
            .tiles
            .iter()
            .map(|&x| u32::from(x))
            .collect())
    }
    #[setter]
    pub fn set_wall(&mut self, v: Vec<u32>) -> PyResult<()> {
        let tiles = validate_tiles_u32("wall", &v)?;
        with_variant_mut!(self, |s| {
            s.wall.tiles = tiles;
        });
        Ok(())
    }

    #[getter]
    pub fn get_hands(&self) -> Vec<Vec<u32>> {
        with_variant!(self, |s| {
            s.players
                .iter()
                .map(|p| p.hand.iter().map(|&x| u32::from(x)).collect())
                .collect()
        })
    }
    #[setter]
    pub fn set_hands(&mut self, v: Vec<Vec<u32>>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        validate_len("hands", v.len(), np)?;
        let validated: Vec<Vec<u8>> = v
            .iter()
            .map(|h| validate_tiles_u32("hands", h))
            .collect::<PyResult<_>>()?;
        with_variant_mut!(self, |s| {
            for (i, h) in validated.into_iter().enumerate() {
                s.players[i].hand = h;
                s.players[i].sync_cache();
            }
        });
        Ok(())
    }

    #[getter]
    pub fn get_melds(&self) -> Vec<Vec<PyMeld>> {
        with_variant!(self, |s| {
            s.players
                .iter()
                .map(|p| p.melds.iter().cloned().map(PyMeld::from).collect())
                .collect()
        })
    }
    #[setter]
    pub fn set_melds(&mut self, v: Vec<Vec<PyMeld>>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        validate_len("melds", v.len(), np)?;
        for seat_melds in &v {
            for pm in seat_melds {
                if pm.inner.tiles.is_empty() {
                    return Err(PyValueError::new_err(
                        "melds contains an empty tile list; expected at least one tile",
                    ));
                }
                if let Some(&t) = pm.inner.tiles.iter().find(|&&t| t >= 136) {
                    return Err(PyValueError::new_err(format!(
                        "melds contains out-of-range tile id {t}; expected 0..136"
                    )));
                }
                if let Some(t) = pm.inner.called_tile
                    && t >= 136
                {
                    return Err(PyValueError::new_err(format!(
                        "melds contains out-of-range called_tile id {t}; expected 0..136"
                    )));
                }
            }
        }
        with_variant_mut!(self, |s| {
            for (i, m) in v.into_iter().enumerate() {
                s.players[i].melds = m.into_iter().map(|x| x.inner).collect();
            }
        });
        Ok(())
    }

    #[getter]
    pub fn get_discards(&self) -> Vec<Vec<u32>> {
        with_variant!(self, |s| {
            s.players
                .iter()
                .map(|p| p.discards.iter().map(|&x| u32::from(x)).collect())
                .collect()
        })
    }
    #[setter]
    pub fn set_discards(&mut self, v: Vec<Vec<u32>>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        validate_len("discards", v.len(), np)?;
        let validated: Vec<Vec<u8>> = v
            .iter()
            .map(|d| validate_tiles_u32("discards", d))
            .collect::<PyResult<_>>()?;
        with_variant_mut!(self, |s| {
            for (i, tids) in validated.into_iter().enumerate() {
                let mut mask = 0u64;
                for &tid in &tids {
                    let k = usize::from(tid / 4);
                    if k < 34 {
                        mask |= 1u64 << k;
                    }
                }
                s.players[i].discards = tids;
                s.players[i].discard_mask34 = mask;
            }
        });
        Ok(())
    }

    #[getter]
    pub fn get_discard_from_hand(&self) -> Vec<Vec<bool>> {
        with_variant!(self, |s| {
            s.players
                .iter()
                .map(|p| p.discard_from_hand.clone())
                .collect()
        })
    }
    #[setter]
    pub fn set_discard_from_hand(&mut self, v: Vec<Vec<bool>>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        validate_len("discard_from_hand", v.len(), np)?;
        with_variant_mut!(self, |s| {
            for (i, d) in v.into_iter().enumerate() {
                s.players[i].discard_from_hand = d;
            }
        });
        Ok(())
    }

    #[getter]
    pub fn get_discard_is_riichi(&self) -> Vec<Vec<bool>> {
        with_variant!(self, |s| {
            s.players
                .iter()
                .map(|p| p.discard_is_riichi.clone())
                .collect()
        })
    }
    #[setter]
    pub fn set_discard_is_riichi(&mut self, v: Vec<Vec<bool>>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        validate_len("discard_is_riichi", v.len(), np)?;
        with_variant_mut!(self, |s| {
            for (i, d) in v.into_iter().enumerate() {
                s.players[i].discard_is_riichi = d;
            }
        });
        Ok(())
    }

    #[getter]
    pub fn get_dora_indicators(&self) -> Vec<u32> {
        with_variant!(self, |s| {
            s.wall
                .dora_indicators
                .iter()
                .map(|&x| u32::from(x))
                .collect()
        })
    }
    #[setter]
    pub fn set_dora_indicators(&mut self, v: Vec<u32>) -> PyResult<()> {
        let tiles = validate_tiles_u32("dora_indicators", &v)?;
        with_variant_mut!(self, |s| {
            s.wall.dora_indicators = tiles;
        });
        Ok(())
    }

    #[getter]
    pub fn get_rinshan_draw_count(&self) -> u8 {
        with_variant!(self, |s| s.wall.rinshan_draw_count)
    }
    #[setter]
    pub fn set_rinshan_draw_count(&mut self, v: u8) {
        with_variant_mut!(self, |s| s.wall.rinshan_draw_count = v);
    }

    #[getter]
    pub fn get_pending_kan_dora_count(&self) -> u8 {
        with_variant!(self, |s| s.wall.pending_kan_dora_count)
    }
    #[setter]
    pub fn set_pending_kan_dora_count(&mut self, v: u8) {
        with_variant_mut!(self, |s| s.wall.pending_kan_dora_count = v);
    }

    #[getter]
    pub fn get_is_rinshan_flag(&self) -> bool {
        with_variant!(self, |s| s.is_rinshan_flag)
    }
    #[setter]
    pub fn set_is_rinshan_flag(&mut self, v: bool) {
        with_variant_mut!(self, |s| s.is_rinshan_flag = v);
    }

    #[getter]
    pub fn get_riichi_declaration_index(&self) -> Vec<Option<usize>> {
        with_variant!(self, |s| {
            s.players
                .iter()
                .map(|p| p.riichi_declaration_index)
                .collect()
        })
    }
    #[setter]
    pub fn set_riichi_declaration_index(&mut self, v: Vec<Option<usize>>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        validate_len("riichi_declaration_index", v.len(), np)?;
        with_variant_mut!(self, |s| {
            for (i, d) in v.into_iter().enumerate() {
                s.players[i].riichi_declaration_index = d;
            }
        });
        Ok(())
    }

    #[getter]
    pub fn get_current_player(&self) -> u8 {
        with_variant!(self, |s| s.current_player)
    }
    #[setter]
    pub fn set_current_player(&mut self, v: u8) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        let seat = validate_seat_u32("current_player", u32::from(v), np)?;
        with_variant_mut!(self, |s| s.current_player = seat);
        Ok(())
    }

    #[getter]
    pub fn get_game_mode(&self) -> u8 {
        with_variant!(self, |s| s.game_mode)
    }

    #[getter]
    pub fn get_num_players(&self) -> u8 {
        self.variant.num_players()
    }

    #[getter]
    pub fn get_action_space_size(&self) -> usize {
        ActionEncoder::from_num_players(self.variant.num_players()).action_space_size()
    }

    #[getter]
    pub fn get_kita_tiles(&self) -> Vec<Vec<u32>> {
        with_variant!(self, |s| {
            s.players
                .iter()
                .map(|p| p.kita_tiles.iter().map(|&x| u32::from(x)).collect())
                .collect()
        })
    }

    #[getter]
    pub fn get_turn_count(&self) -> u32 {
        with_variant!(self, |s| s.turn_count)
    }
    #[setter]
    pub fn set_turn_count(&mut self, v: u32) {
        with_variant_mut!(self, |s| s.turn_count = v);
    }

    #[getter]
    pub fn get_kyoku_idx(&self) -> u8 {
        with_variant!(self, |s| s.kyoku_idx)
    }

    #[pyo3(name = "done")]
    pub fn done_method(&self) -> bool {
        self.variant.is_done()
    }

    #[pyo3(name = "clone")]
    pub fn py_clone(&self) -> Self {
        Clone::clone(self)
    }

    pub fn __copy__(&self) -> Self {
        self.py_clone()
    }

    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.py_clone()
    }

    #[getter]
    pub fn get_is_done(&self) -> bool {
        self.variant.is_done()
    }
    #[setter]
    pub fn set_is_done(&mut self, v: bool) {
        with_variant_mut!(self, |s| s.is_done = v);
    }

    #[getter]
    pub fn get_needs_tsumo(&self) -> bool {
        with_variant!(self, |s| s.needs_tsumo)
    }
    #[setter]
    pub fn set_needs_tsumo(&mut self, v: bool) {
        with_variant_mut!(self, |s| s.needs_tsumo = v);
    }

    #[getter]
    pub fn get_needs_initialize_next_round(&self) -> bool {
        with_variant!(self, |s| s.needs_initialize_next_round)
    }
    #[setter]
    pub fn set_needs_initialize_next_round(&mut self, v: bool) {
        with_variant_mut!(self, |s| s.needs_initialize_next_round = v);
    }

    #[pyo3(name = "scores")]
    pub fn scores_method(&self) -> Vec<i32> {
        self.variant.scores()
    }
    #[pyo3(name = "set_scores")]
    pub fn set_scores_method(&mut self, v: Vec<i32>) -> PyResult<()> {
        self.set_scores(v)
    }
    #[getter]
    pub fn get_scores(&self) -> Vec<i32> {
        self.variant.scores()
    }
    #[setter]
    pub fn set_scores(&mut self, v: Vec<i32>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        validate_len("scores", v.len(), np)?;
        with_variant_mut!(self, |s| {
            for (i, &sc) in v.iter().enumerate() {
                s.players[i].score = sc;
            }
        });
        Ok(())
    }

    #[getter]
    pub fn get_riichi_sticks(&self) -> u32 {
        with_variant!(self, |s| s.riichi_sticks)
    }
    #[setter]
    pub fn set_riichi_sticks(&mut self, v: u32) {
        with_variant_mut!(self, |s| s.riichi_sticks = v);
    }

    #[getter]
    pub fn get_riichi_declared(&self) -> Vec<bool> {
        with_variant!(self, |s| {
            s.players.iter().map(|p| p.riichi_declared).collect()
        })
    }
    #[setter]
    pub fn set_riichi_declared(&mut self, v: Vec<bool>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        validate_len("riichi_declared", v.len(), np)?;
        with_variant_mut!(self, |s| {
            for (i, &val) in v.iter().enumerate() {
                s.players[i].riichi_declared = val;
            }
        });
        Ok(())
    }

    #[getter]
    pub fn get_double_riichi_declared(&self) -> Vec<bool> {
        with_variant!(self, |s| {
            s.players.iter().map(|p| p.double_riichi_declared).collect()
        })
    }

    #[getter]
    pub fn get_ippatsu_cycle(&self) -> Vec<bool> {
        with_variant!(self, |s| {
            s.players.iter().map(|p| p.ippatsu_cycle).collect()
        })
    }

    #[getter]
    pub fn get_forbidden_discards(&self) -> Vec<Vec<u32>> {
        with_variant!(self, |s| {
            s.players
                .iter()
                .map(|p| p.forbidden_discards.iter().map(|&x| u32::from(x)).collect())
                .collect()
        })
    }

    #[getter]
    pub fn get_riichi_stage(&self) -> Vec<bool> {
        with_variant!(self, |s| s.players.iter().map(|p| p.riichi_stage).collect())
    }
    #[setter]
    pub fn set_riichi_stage(&mut self, v: Vec<bool>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        validate_len("riichi_stage", v.len(), np)?;
        with_variant_mut!(self, |s| {
            for (i, &val) in v.iter().enumerate() {
                s.players[i].riichi_stage = val;
            }
        });
        Ok(())
    }

    #[getter]
    pub fn get_phase(&self) -> PyPhase {
        self.variant.phase().into()
    }
    #[setter]
    pub fn set_phase(&mut self, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let phase = if let Ok(p) = v.extract::<PyPhase>() {
            p.into()
        } else if let Ok(i) = v.extract::<i32>() {
            match i {
                0 => Phase::WaitAct,
                1 => Phase::WaitResponse,
                _ => Phase::WaitAct,
            }
        } else {
            return Err(PyTypeError::new_err("Expected Phase or int"));
        };
        with_variant_mut!(self, |s| s.phase = phase);
        Ok(())
    }

    #[getter]
    pub fn get_active_players(&self) -> Vec<u32> {
        with_variant!(self, |s| {
            s.active_players.iter().map(|&x| u32::from(x)).collect()
        })
    }
    #[setter]
    pub fn set_active_players(&mut self, v: Vec<u32>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        let seats: Vec<u8> = v
            .iter()
            .map(|&x| validate_seat_u32("active_players", x, np))
            .collect::<PyResult<_>>()?;
        with_variant_mut!(self, |s| {
            s.active_players = seats;
        });
        Ok(())
    }

    #[getter]
    pub fn get_oya(&self) -> u8 {
        with_variant!(self, |s| s.oya)
    }
    #[setter]
    pub fn set_oya(&mut self, v: u8) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        let seat = validate_seat_u32("oya", u32::from(v), np)?;
        with_variant_mut!(self, |s| s.oya = seat);
        Ok(())
    }

    #[getter]
    pub fn get_honba(&self) -> u8 {
        with_variant!(self, |s| s.honba)
    }
    #[setter]
    pub fn set_honba(&mut self, v: u8) {
        with_variant_mut!(self, |s| s.honba = v);
    }

    #[getter]
    pub fn is_first_turn(&self) -> bool {
        with_variant!(self, |s| s.is_first_turn)
    }
    #[setter]
    pub fn set_is_first_turn(&mut self, v: bool) {
        with_variant_mut!(self, |s| s.is_first_turn = v);
    }

    #[getter]
    pub fn get_drawn_tile(&self) -> Option<u8> {
        with_variant!(self, |s| s.drawn_tile)
    }
    #[setter]
    pub fn set_drawn_tile(&mut self, v: Option<u8>) -> PyResult<()> {
        if let Some(t) = v
            && t >= 136
        {
            return Err(PyValueError::new_err(format!(
                "drawn_tile {t} out of range; expected 0..136"
            )));
        }
        with_variant_mut!(self, |s| s.drawn_tile = v);
        Ok(())
    }

    #[getter]
    pub fn current_claims(&self) -> HashMap<u8, Vec<PyAction>> {
        with_variant!(self, |s| {
            s.current_claims
                .iter()
                .map(|(&k, v)| (k, v.iter().cloned().map(PyAction::from).collect()))
                .collect()
        })
    }
    #[setter]
    pub fn set_current_claims(&mut self, v: HashMap<u8, Vec<PyAction>>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        for &k in v.keys() {
            validate_seat_u32("current_claims", u32::from(k), np)?;
        }
        let converted: HashMap<u8, Vec<Action>> = v
            .into_iter()
            .map(|(k, acts)| (k, acts.into_iter().map(|a| a.inner).collect()))
            .collect();
        with_variant_mut!(self, |s| s.current_claims = converted);
        Ok(())
    }

    #[getter]
    pub fn get_last_discard(&self) -> Option<(u32, u32)> {
        with_variant!(self, |s| {
            s.last_discard.map(|(a, b)| (u32::from(a), u32::from(b)))
        })
    }
    #[setter]
    pub fn set_last_discard(&mut self, v: Option<(u32, u32)>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        let ld = match v {
            Some((pid, tile)) => {
                let seat = validate_seat_u32("last_discard actor", pid, np)?;
                if tile >= 136 {
                    return Err(PyValueError::new_err(format!(
                        "last_discard tile {tile} out of range; expected 0..136"
                    )));
                }
                Some((seat, tile as u8))
            }
            None => None,
        };
        with_variant_mut!(self, |s| s.last_discard = ld);
        Ok(())
    }

    #[getter]
    pub fn get_pao(&self) -> Vec<HashMap<u8, u8>> {
        with_variant!(self, |s| s.players.iter().map(|p| p.pao.clone()).collect())
    }
    #[setter]
    pub fn set_pao(&mut self, v: Vec<HashMap<u8, u8>>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        validate_len("pao", v.len(), np)?;
        for seat_pao in &v {
            for &liable in seat_pao.values() {
                validate_seat_u32("pao payer", u32::from(liable), np)?;
            }
        }
        with_variant_mut!(self, |s| {
            for (i, p) in v.into_iter().enumerate() {
                s.players[i].pao = p;
            }
        });
        Ok(())
    }

    #[getter]
    pub fn get_missed_agari_doujun(&self) -> Vec<bool> {
        with_variant!(self, |s| {
            s.players.iter().map(|p| p.missed_agari_doujun).collect()
        })
    }
    #[setter]
    pub fn set_missed_agari_doujun(&mut self, v: Vec<bool>) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        validate_len("missed_agari_doujun", v.len(), np)?;
        with_variant_mut!(self, |s| {
            for (i, &val) in v.iter().enumerate() {
                s.players[i].missed_agari_doujun = val;
            }
        });
        Ok(())
    }

    #[getter]
    pub fn get_missed_agari_riichi(&self) -> Vec<bool> {
        with_variant!(self, |s| {
            s.players.iter().map(|p| p.missed_agari_riichi).collect()
        })
    }

    #[getter]
    pub fn get_win_results(&self) -> HashMap<u8, PyWinResult> {
        with_variant!(self, |s| {
            s.win_results
                .iter()
                .map(|(&k, v)| (k, PyWinResult::from(v.clone())))
                .collect()
        })
    }

    #[getter]
    pub fn get_score_deltas(&self) -> Vec<i32> {
        with_variant!(self, |s| s.players.iter().map(|p| p.score_delta).collect())
    }

    #[getter]
    pub fn get_round_wind(&self) -> u8 {
        with_variant!(self, |s| s.round_wind)
    }
    #[setter]
    pub fn set_round_wind(&mut self, v: u8) -> PyResult<()> {
        if v >= 4 {
            return Err(PyValueError::new_err(format!(
                "round_wind {v} out of range (expected 0..4)"
            )));
        }
        with_variant_mut!(self, |s| s.round_wind = v);
        Ok(())
    }

    pub fn _reveal_kan_dora(&mut self) {
        with_variant_mut!(self, |s| s._reveal_kan_dora());
    }

    pub fn _get_ura_markers(&self) -> Vec<String> {
        with_variant!(self, |s| s._get_ura_markers())
    }

    #[getter(_custom_round_wind)]
    pub fn get_custom_round_wind(&self) -> u8 {
        with_variant!(self, |s| s.round_wind)
    }

    // --- Methods ---

    #[pyo3(signature = (oya=None, honba=None, riichi_sticks=None, scores=None, round_wind=None))]
    pub fn set_state(
        &mut self,
        oya: Option<u8>,
        honba: Option<u8>,
        riichi_sticks: Option<u32>,
        scores: Option<Vec<i32>>,
        round_wind: Option<u8>,
    ) -> PyResult<()> {
        let np = self.variant.num_players() as usize;
        if let Some(o) = oya {
            validate_seat_u32("oya", u32::from(o), np)?;
        }
        if let Some(ref sc) = scores {
            validate_len("scores", sc.len(), np)?;
        }
        if let Some(rw) = round_wind
            && rw >= 4
        {
            return Err(PyValueError::new_err(format!(
                "round_wind {rw} out of range (expected 0..4)"
            )));
        }
        with_variant_mut!(self, |s| {
            if let Some(o) = oya {
                s.oya = o;
                s.kyoku_idx = o;
            }
            if let Some(h) = honba {
                s.honba = h;
            }
            if let Some(r) = riichi_sticks {
                s.riichi_sticks = r;
            }
            if let Some(ref sc) = scores {
                for (i, &val) in sc.iter().enumerate() {
                    s.players[i].score = val;
                }
            }
            if let Some(rw) = round_wind {
                s.round_wind = rw;
            }
        });
        Ok(())
    }

    pub fn ranks(&self) -> Vec<usize> {
        self.variant
            .ranks_and_payoffs()
            .0
            .into_iter()
            .map(|r| r + 1)
            .collect()
    }

    pub fn points(&self, rule_name: &str) -> PyResult<Vec<f64>> {
        let np = self.variant.num_players() as usize;
        let (soten_weight, soten_base, jun_weight) = if np == 3 {
            match rule_name {
                "basic" => (1.0, 35000.0, vec![40.0, 0.0, -40.0]),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "Unknown preset rule for 3P: {rule_name}"
                    )));
                }
            }
        } else {
            match rule_name {
                "basic" => (1.0, 25000.0, vec![50.0, 10.0, -10.0, -50.0]),
                "ouza-tyoujyo" => (0.0, 25000.0, vec![100.0, 40.0, -40.0, -100.0]),
                "ouza-normal" => (0.0, 25000.0, vec![50.0, 20.0, -20.0, -50.0]),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "Unknown preset rule: {rule_name}"
                    )));
                }
            }
        };

        let scores = self.variant.scores();
        let ranks = self.ranks();
        let mut points = vec![0.0; np];
        for i in 0..np {
            let score = scores[i] as f64;
            let rank = ranks[i];
            let uma = jun_weight[rank - 1];
            points[i] = (score - soten_base) / 1000.0 * soten_weight + uma;
        }
        Ok(points)
    }

    #[getter]
    pub fn mjai_log(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let json = py.import("json")?;
        let loads = json.getattr("loads")?;
        let list = PyList::empty(py);
        let rendered;
        let log = if self.external_mjai_log.is_empty() {
            rendered = self.variant.render_mjai_log();
            &rendered
        } else {
            &self.external_mjai_log
        };
        for s in log {
            list.append(loads.call1((s,))?)?;
        }
        Ok(list.unbind().into())
    }

    #[pyo3(signature = (players=None))]
    pub fn get_observations<'py>(
        &mut self,
        py: Python<'py>,
        players: Option<Vec<u8>>,
    ) -> PyResult<Py<PyAny>> {
        let np = self.variant.num_players();
        let targets = players.unwrap_or_else(|| (0..np).collect());
        let dict = PyDict::new(py);
        for p in targets {
            let obs = self.get_observation(py, p)?;
            dict.set_item(p, obs)?;
        }
        Ok(dict.unbind().into())
    }

    pub fn get_observation<'py>(&mut self, py: Python<'py>, player_id: u8) -> PyResult<Py<PyAny>> {
        let np = self.variant.num_players();
        if player_id >= np {
            return Err(PyValueError::new_err(format!(
                "player_id {player_id} out of range for {np}-player environment"
            )));
        }
        let ext_delta = if !self.external_mjai_log.is_empty() {
            let pid = usize::from(player_id);
            let start = self.external_mjai_cursors[pid];
            let mut delta = Vec::with_capacity(self.external_mjai_log.len() - start);
            for line in &self.external_mjai_log[start..] {
                let mut event = serde_json::from_str(line)
                    .map_err(|e| PyValueError::new_err(format!("JSON Parse Error: {e}")))?;
                mask_event_for_seat(&mut event, pid);
                delta.push(event.to_string());
            }
            self.external_mjai_cursors[pid] = self.external_mjai_log.len();
            Some(delta)
        } else {
            None
        };
        match &mut self.variant {
            GameStateVariant::FourPlayer(s) => {
                let mut obs = build_observation_4p(s, player_id);
                if let Some(delta) = ext_delta {
                    obs.events = delta;
                }
                PyObservation::from(obs)
                    .into_pyobject(py)
                    .map(|o| o.unbind().into())
            }
            GameStateVariant::ThreePlayer(s) => {
                let mut obs = build_observation_3p(s, player_id);
                if let Some(delta) = ext_delta {
                    obs.events = delta;
                }
                PyObservation3P::from(obs)
                    .into_pyobject(py)
                    .map(|o| o.unbind().into())
            }
        }
    }

    fn get_obs_py<'py>(
        &mut self,
        py: Python<'py>,
        players: Option<Vec<u8>>,
    ) -> PyResult<Py<PyAny>> {
        self.get_observations(py, players)
    }

    #[pyo3(signature = (oya=None, wall=None, round_wind=None, scores=None, honba=None, kyotaku=None, seed=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Python reset accepts independent round overrides and an optional wall"
    )]
    pub fn reset<'py>(
        &mut self,
        py: Python<'py>,
        oya: Option<u8>,
        wall: Option<Vec<u8>>,
        round_wind: Option<u8>,
        scores: Option<Vec<i32>>,
        honba: Option<u8>,
        kyotaku: Option<u32>,
        seed: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let np = self.variant.num_players() as usize;
        if let Some(o) = oya
            && usize::from(o) >= np
        {
            return Err(PyValueError::new_err(format!(
                "oya {o} out of range for {np}-player environment"
            )));
        }
        if let Some(ref sc) = scores {
            validate_len("scores", sc.len(), np)?;
        }
        if let Some(rw) = round_wind
            && rw >= 4
        {
            return Err(PyValueError::new_err(format!(
                "round_wind {rw} out of range (expected 0..4)"
            )));
        }
        if let Some(ref w) = wall {
            match &self.variant {
                GameStateVariant::FourPlayer(_) => {
                    arena_engine::state_4p::wall::validate_wall_4p(w)
                        .map_err(PyValueError::new_err)?;
                }
                GameStateVariant::ThreePlayer(_) => {
                    validate_wall_3p(w).map_err(PyValueError::new_err)?;
                }
            }
        }

        // Fixed: respect `rule.effective_starting_score(np)` for BOTH 4P and 3P!
        let default_score = self.variant.rule().effective_starting_score(np as u8);
        let default_scores = vec![default_score; np];

        self.external_mjai_log.clear();
        self.external_mjai_cursors = [0; 4];

        with_variant_mut!(self, |s| {
            if let Some(sd) = seed {
                s.seed = Some(sd);
                s.wall.seed = Some(sd);
                s.wall.hand_index = 0;
            }
            s.reset();
            s._initialize_round(
                oya.unwrap_or(0),
                round_wind.unwrap_or(0),
                honba.unwrap_or(0),
                kyotaku.unwrap_or(0),
                wall,
                Some(scores.unwrap_or(default_scores)),
            );
        });

        let active = with_variant!(self, |s| s.active_players.clone());
        self.get_obs_py(py, Some(active))
    }

    pub fn _get_legal_actions(&mut self, pid: u8) -> PyResult<Vec<PyAction>> {
        let np = self.variant.num_players();
        if pid >= np {
            return Err(PyValueError::new_err(format!(
                "pid {pid} out of range for {np}-player environment"
            )));
        }
        Ok(with_variant!(self, |s| {
            s._get_legal_actions_internal(pid)
                .into_iter()
                .map(PyAction::from)
                .collect()
        }))
    }

    #[pyo3(signature = (actions))]
    pub fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: HashMap<u8, AnyAction>,
    ) -> PyResult<Py<PyAny>> {
        if !self.external_mjai_log.is_empty() {
            self.external_mjai_log.clear();
            self.external_mjai_cursors = [0; 4];
        }
        let actions: HashMap<u8, Action> = actions.into_iter().map(|(k, v)| (k, v.0)).collect();
        py.detach(|| self.variant.step(&actions));
        if self.variant.last_error().is_some() {
            return Ok(PyDict::new(py).unbind().into());
        }
        let active = with_variant!(self, |s| s.active_players.clone());
        self.get_obs_py(py, Some(active))
    }

    pub fn apply_event(&mut self, py: Python<'_>, event: Py<PyAny>) -> PyResult<()> {
        self.apply_external_event(py, event).map(|_| ())
    }

    #[pyo3(signature = (event, player_id))]
    pub fn observe_event<'py>(
        &mut self,
        py: Python<'py>,
        event: Py<PyAny>,
        player_id: u8,
    ) -> PyResult<Option<Py<PyAny>>> {
        let np = self.variant.num_players();
        if player_id >= np {
            return Err(PyValueError::new_err(format!(
                "player_id {player_id} out of range for {np}-player environment"
            )));
        }
        if !self.apply_external_event(py, event)?
            || self.variant.legal_actions(player_id).is_empty()
        {
            return Ok(None);
        }
        let obs = self.get_observation(py, player_id)?;
        Ok(Some(obs))
    }
}

impl RiichiEnv {
    /// Returns whether this event can open a decision window.
    fn apply_external_event(&mut self, py: Python<'_>, event: Py<PyAny>) -> PyResult<bool> {
        let json = py.import("json")?;
        let json_str: String = json.call_method1("dumps", (event,))?.extract()?;
        let ev: MjaiEvent = serde_json::from_str(&json_str)
            .map_err(|e| PyValueError::new_err(format!("JSON Parse Error: {e}")))?;
        if matches!(ev, MjaiEvent::StartGame { .. }) {
            with_variant_mut!(self, |s| s.reset());
            self.external_mjai_log.clear();
            self.external_mjai_cursors = [0; 4];
        }
        let may_act = !matches!(
            ev,
            MjaiEvent::StartGame { .. }
                | MjaiEvent::StartKyoku { .. }
                | MjaiEvent::ReachAccepted { .. }
                | MjaiEvent::Dora { .. }
                | MjaiEvent::Hora { .. }
                | MjaiEvent::Ryukyoku { .. }
                | MjaiEvent::EndKyoku
                | MjaiEvent::EndGame { .. }
                | MjaiEvent::Other
        );
        self.external_mjai_log.push(json_str);
        with_variant_mut!(self, |s| s.apply_mjai_event(ev));
        Ok(may_act)
    }
}
