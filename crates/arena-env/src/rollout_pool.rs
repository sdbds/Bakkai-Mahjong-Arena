//! Counterfactual / Monte-Carlo branch simulation pool (`ArenaRolloutPool`) for
//! high-speed game servers and search agents.
//!
//! Clones any live `GameStateVariant`, determinizes hidden opponent hands + remaining wall
//! from a seed (preserving viewer's hand, all public melds/rivers/kita, visible dora indicators,
//! AND riichi-consistent tenpai constraints on declared-riichi opponents), applies a candidate
//! root action, and steps `M` branches in parallel on Rayon threads.

use std::collections::HashMap;

use arena_engine::variant::GameStateVariant;
use arena_lut::action::{Action, ActionType};
use arena_lut::lut::{encode34, luts};
use rand::prelude::*;
use rand::rngs::StdRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::vec_env::{
    ArenaBatch, ArenaEnvConfig, EncodedChoice, PackedRow, SeatDecision, advance_until_decision,
    assemble_batch, build_seat_decisions, compute_ranks_and_payoffs, is_variant_done,
    pack_single_row, step_variant,
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct RolloutSpec {
    pub viewer_seat: u8,
    pub root_action_id: u16,
    pub determinization_seed: u64,
    /// Stop branch at the end of the current kyoku (`true`) or run until full match end (`false`).
    pub stop_at_kyoku_end: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BranchOutcome {
    pub branch_idx: u32,
    pub viewer_seat: u8,
    pub root_action_id: u16,
    pub done: bool,
    pub match_done: bool,
    pub scores: Vec<i32>,
    pub viewer_score_delta: i32,
    pub ranks: Vec<u8>,
    pub payoffs_pt: Vec<i32>,
}

struct BranchSlot {
    spec: RolloutSpec,
    initial_viewer_score: i32,
    initial_round_key: (u8, u8, u8),
    variant: GameStateVariant,
    pending: Vec<SeatDecision>,
    finished: Option<BranchOutcome>,
}

fn hand_is_tenpai_for_mode(hand: &[u8], n_meld: usize, is_3p: bool) -> bool {
    let mut counts = [0u8; 34];
    for &t in hand {
        let k = usize::from(t / 4);
        if k < 34 {
            counts[k] += 1;
        }
    }
    let codes = encode34(&counts);
    let mahjax = luts();
    let sh = if is_3p {
        mahjax.shanten_3p(&counts, &codes, n_meld)
    } else {
        mahjax.shanten(&counts, &codes, n_meld)
    };
    sh <= 0
}

/// Draw a riichi-consistent tenpai subset of `hand_len` tiles from `pool[start..]` if possible;
/// returns `true` if a valid tenpai hand was swapped into `pool[start..start + hand_len]`.
fn try_sample_tenpai_hand(
    pool: &mut [u8],
    start: usize,
    hand_len: usize,
    n_meld: usize,
    is_3p: bool,
    rng: &mut StdRng,
) -> bool {
    if start + hand_len > pool.len() {
        return false;
    }
    let rem = &mut pool[start..];
    for _ in 0..64 {
        rem.shuffle(rng);
        if hand_is_tenpai_for_mode(&rem[..hand_len], n_meld, is_3p) {
            return true;
        }
    }
    false
}

/// Reshuffle hidden opponent hands and remaining wall tiles while keeping `viewer_seat`'s
/// concealed hand, all public melds/rivers/kita, visible dora indicators, and riichi tenpai
/// consistency intact, then resyncing incremental `PlayerState` LUT caches.
fn determinize_hidden_tiles(variant: &mut GameStateVariant, viewer_seat: u8, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    match variant {
        GameStateVariant::FourPlayer(s) => {
            let viewer = viewer_seat as usize;
            let mut dora_indices = Vec::with_capacity(s.wall.dora_indicators.len());
            for i in 0..s.wall.dora_indicators.len() {
                let idx = (4 + 2 * i).saturating_sub(s.wall.rinshan_draw_count as usize);
                if idx < s.wall.tiles.len() {
                    dora_indices.push(idx);
                }
            }

            // Preserve riichi opponents whose randomized draw fails tenpai sampling,
            // while always shuffling non-riichi opponents and wall tiles.
            let mut locked_riichi = [false; 4];
            let mut pool = Vec::new();
            for (seat, p) in s.players.iter().enumerate() {
                if seat == viewer {
                    continue;
                }
                if p.riichi_declared {
                    // Attempt to include in pool; if sampling can't produce tenpai, we'll lock them below.
                    pool.extend_from_slice(&p.hand);
                } else {
                    pool.extend_from_slice(&p.hand);
                }
            }
            for (idx, &t) in s.wall.tiles.iter().enumerate() {
                if !dora_indices.contains(&idx) {
                    pool.push(t);
                }
            }

            // Check if any opponent has declared riichi; if sampling fails for any of them,
            // fall back to locking declared-riichi hands and shuffling only non-riichi opponents + wall.
            let mut cursor = 0usize;
            let mut all_riichi_ok = true;
            for (seat, p) in s.players.iter().enumerate() {
                if seat == viewer || !p.riichi_declared {
                    continue;
                }
                let ok = try_sample_tenpai_hand(
                    &mut pool,
                    cursor,
                    p.hand.len(),
                    p.melds.len(),
                    false,
                    &mut rng,
                );
                if !ok {
                    all_riichi_ok = false;
                    break;
                }
                cursor += p.hand.len();
            }

            if !all_riichi_ok {
                pool.clear();
                for (seat, p) in s.players.iter().enumerate() {
                    if seat == viewer {
                        continue;
                    }
                    if p.riichi_declared {
                        locked_riichi[seat] = true;
                    } else {
                        pool.extend_from_slice(&p.hand);
                    }
                }
                for (idx, &t) in s.wall.tiles.iter().enumerate() {
                    if !dora_indices.contains(&idx) {
                        pool.push(t);
                    }
                }
                pool.shuffle(&mut rng);
                cursor = 0;
                for (seat, p) in s.players.iter_mut().enumerate() {
                    if seat == viewer || locked_riichi[seat] {
                        continue;
                    }
                    let len = p.hand.len();
                    p.hand.copy_from_slice(&pool[cursor..cursor + len]);
                    p.hand.sort_unstable();
                    p.sync_cache();
                    cursor += len;
                    if s.current_player as usize == seat && s.drawn_tile.is_some() {
                        s.drawn_tile = p.hand.last().copied();
                    }
                }
            } else {
                // First assign riichi opponents from prefix `0..cursor`, then shuffle remainder
                // for non-riichi opponents and wall.
                if cursor < pool.len() {
                    pool[cursor..].shuffle(&mut rng);
                }
                let mut riichi_cur = 0usize;
                let mut rest_cur = cursor;
                for (seat, p) in s.players.iter_mut().enumerate() {
                    if seat == viewer {
                        continue;
                    }
                    let len = p.hand.len();
                    if p.riichi_declared {
                        p.hand.copy_from_slice(&pool[riichi_cur..riichi_cur + len]);
                        riichi_cur += len;
                    } else {
                        p.hand.copy_from_slice(&pool[rest_cur..rest_cur + len]);
                        rest_cur += len;
                    }
                    p.hand.sort_unstable();
                    p.sync_cache();
                    if s.current_player as usize == seat && s.drawn_tile.is_some() {
                        s.drawn_tile = p.hand.last().copied();
                    }
                }
                cursor = rest_cur;
            }

            for idx in 0..s.wall.tiles.len() {
                if !dora_indices.contains(&idx) {
                    s.wall.tiles[idx] = pool[cursor];
                    cursor += 1;
                }
            }
        }
        GameStateVariant::ThreePlayer(s) => {
            let viewer = viewer_seat as usize;
            let visible_count = s.wall.dora_indicators.len();
            let rinshan = s.wall.rinshan_draw_count as usize;
            let mut dora_indices = Vec::with_capacity(visible_count);
            for (i, &dora_tid) in s.wall.dora_indicators.iter().enumerate() {
                let expected = (8 + 2 * i).checked_sub(rinshan);
                let found = expected
                    .filter(|&idx| idx < s.wall.tiles.len() && s.wall.tiles[idx] == dora_tid)
                    .or_else(|| s.wall.tiles.iter().position(|&t| t == dora_tid));
                if let Some(idx) = found
                    && !dora_indices.contains(&idx)
                {
                    dora_indices.push(idx);
                }
            }

            let mut locked_riichi = [false; 3];
            let mut pool = Vec::new();
            for (seat, p) in s.players.iter().enumerate() {
                if seat != viewer {
                    pool.extend_from_slice(&p.hand);
                }
            }
            for (idx, &t) in s.wall.tiles.iter().enumerate() {
                if !dora_indices.contains(&idx) {
                    pool.push(t);
                }
            }

            let mut cursor = 0usize;
            let mut all_riichi_ok = true;
            for (seat, p) in s.players.iter().enumerate() {
                if seat == viewer || !p.riichi_declared {
                    continue;
                }
                let ok = try_sample_tenpai_hand(
                    &mut pool,
                    cursor,
                    p.hand.len(),
                    p.melds.len(),
                    true,
                    &mut rng,
                );
                if !ok {
                    all_riichi_ok = false;
                    break;
                }
                cursor += p.hand.len();
            }

            if !all_riichi_ok {
                pool.clear();
                for (seat, p) in s.players.iter().enumerate() {
                    if seat == viewer {
                        continue;
                    }
                    if p.riichi_declared {
                        locked_riichi[seat] = true;
                    } else {
                        pool.extend_from_slice(&p.hand);
                    }
                }
                for (idx, &t) in s.wall.tiles.iter().enumerate() {
                    if !dora_indices.contains(&idx) {
                        pool.push(t);
                    }
                }
                pool.shuffle(&mut rng);
                cursor = 0;
                for (seat, p) in s.players.iter_mut().enumerate() {
                    if seat == viewer || locked_riichi[seat] {
                        continue;
                    }
                    let len = p.hand.len();
                    p.hand.copy_from_slice(&pool[cursor..cursor + len]);
                    p.hand.sort_unstable();
                    p.sync_cache();
                    cursor += len;
                    if s.current_player as usize == seat && s.drawn_tile.is_some() {
                        s.drawn_tile = p.hand.last().copied();
                    }
                }
            } else {
                if cursor < pool.len() {
                    pool[cursor..].shuffle(&mut rng);
                }
                let mut riichi_cur = 0usize;
                let mut rest_cur = cursor;
                for (seat, p) in s.players.iter_mut().enumerate() {
                    if seat == viewer {
                        continue;
                    }
                    let len = p.hand.len();
                    if p.riichi_declared {
                        p.hand.copy_from_slice(&pool[riichi_cur..riichi_cur + len]);
                        riichi_cur += len;
                    } else {
                        p.hand.copy_from_slice(&pool[rest_cur..rest_cur + len]);
                        rest_cur += len;
                    }
                    p.hand.sort_unstable();
                    p.sync_cache();
                    if s.current_player as usize == seat && s.drawn_tile.is_some() {
                        s.drawn_tile = p.hand.last().copied();
                    }
                }
                cursor = rest_cur;
            }

            for idx in 0..s.wall.tiles.len() {
                if !dora_indices.contains(&idx) {
                    s.wall.tiles[idx] = pool[cursor];
                    cursor += 1;
                }
            }
            // Resync hidden dead-wall dora & ura indicator caches from the updated `s.wall.tiles`
            // without duplicating tiles out of `s.wall.tiles`.
            for i in 0..5 {
                if i >= visible_count
                    && let Some(idx) = (8 + 2 * i).checked_sub(rinshan)
                    && idx < s.wall.tiles.len()
                {
                    s.wall.dora_indicator_tiles[i] = s.wall.tiles[idx];
                }
                if let Some(idx) = (9 + 2 * i).checked_sub(rinshan)
                    && idx < s.wall.tiles.len()
                {
                    s.wall.ura_indicator_tiles[i] = s.wall.tiles[idx];
                }
            }
        }
    }
}

fn round_key_and_scores(variant: &GameStateVariant) -> ((u8, u8, u8), Vec<i32>, bool) {
    match variant {
        GameStateVariant::FourPlayer(s) => (
            (s.round_wind, s.oya, s.honba),
            s.players.iter().map(|p| p.score).collect(),
            s.needs_initialize_next_round,
        ),
        GameStateVariant::ThreePlayer(s) => (
            (s.round_wind, s.oya, s.honba),
            s.players.iter().map(|p| p.score).collect(),
            s.needs_initialize_next_round,
        ),
    }
}

pub struct ArenaRolloutPool {
    branches: Vec<BranchSlot>,
    config: ArenaEnvConfig,
}

impl ArenaRolloutPool {
    pub fn spawn(
        root: &GameStateVariant,
        config: ArenaEnvConfig,
        specs: &[RolloutSpec],
    ) -> Result<Self, String> {
        let _ = luts();
        let root_np = usize::from(root.num_players());
        if config.num_players() != root_np {
            return Err(format!(
                "rollout config num_players ({}) does not match root state num_players ({root_np})",
                config.num_players()
            ));
        }

        let branches: Result<Vec<BranchSlot>, String> = specs
            .par_iter()
            .enumerate()
            .map(|(b_idx, &spec)| {
                let mut variant = root.clone();
                match &mut variant {
                    GameStateVariant::FourPlayer(s) => s.skip_mjai_logging = true,
                    GameStateVariant::ThreePlayer(s) => s.skip_mjai_logging = true,
                }
                determinize_hidden_tiles(&mut variant, spec.viewer_seat, spec.determinization_seed);

                let (initial_round_key, init_scores, _) = round_key_and_scores(&variant);
                let initial_viewer_score = init_scores
                    .get(spec.viewer_seat as usize)
                    .copied()
                    .ok_or_else(|| format!("invalid viewer_seat {}", spec.viewer_seat))?;

                let init_decs = build_seat_decisions(&variant, &config);
                let mut root_map: HashMap<u8, Action> = HashMap::new();
                let mut follow_up: Option<(u8, Action)> = None;
                let mut found_viewer = false;
                for d in &init_decs {
                    if d.seat == spec.viewer_seat {
                        let chosen = d
                            .actions_by_id
                            .get(spec.root_action_id as usize)
                            .and_then(Option::as_ref)
                            .ok_or_else(|| {
                                format!(
                                    "branch {b_idx}: root_action_id {} is illegal for seat {}",
                                    spec.root_action_id, spec.viewer_seat
                                )
                            })?;
                        match chosen {
                            EncodedChoice::Single(a) => {
                                root_map.insert(d.seat, a.clone());
                            }
                            EncodedChoice::FusedRiichiDiscard { riichi, discard } => {
                                root_map.insert(d.seat, riichi.clone());
                                follow_up = Some((d.seat, discard.clone()));
                            }
                        }
                        found_viewer = true;
                    } else if let Some(pass_act) = d
                        .raw_legals
                        .iter()
                        .find(|a| a.action_type == ActionType::Pass)
                    {
                        root_map.insert(d.seat, pass_act.clone());
                    }
                }
                if !found_viewer {
                    return Err(format!(
                        "branch {b_idx}: viewer_seat {} has no pending decision at root",
                        spec.viewer_seat
                    ));
                }

                step_variant(&mut variant, &root_map);
                if let Some((seat, disc)) = follow_up
                    && !is_variant_done(&variant)
                {
                    let mut m = HashMap::with_capacity(1);
                    m.insert(seat, disc);
                    step_variant(&mut variant, &m);
                }

                let (cur_round, scores, needs_next) = round_key_and_scores(&variant);
                let match_done = is_variant_done(&variant);
                let kyoku_ended = match_done || needs_next || cur_round != initial_round_key;

                if match_done || (spec.stop_at_kyoku_end && kyoku_ended) {
                    let (ranks, payoffs_pt) = compute_ranks_and_payoffs(&scores, &config.rule);
                    let viewer_delta = scores[spec.viewer_seat as usize] - initial_viewer_score;
                    Ok(BranchSlot {
                        spec,
                        initial_viewer_score,
                        initial_round_key,
                        variant,
                        pending: Vec::new(),
                        finished: Some(BranchOutcome {
                            branch_idx: b_idx as u32,
                            viewer_seat: spec.viewer_seat,
                            root_action_id: spec.root_action_id,
                            done: true,
                            match_done,
                            scores,
                            viewer_score_delta: viewer_delta,
                            ranks,
                            payoffs_pt,
                        }),
                    })
                } else {
                    advance_until_decision(&mut variant, &config);
                    let (cur_round2, scores2, needs_next2) = round_key_and_scores(&variant);
                    let match_done2 = is_variant_done(&variant);
                    if match_done2
                        || (spec.stop_at_kyoku_end
                            && (needs_next2 || cur_round2 != initial_round_key))
                    {
                        let (ranks, payoffs_pt) = compute_ranks_and_payoffs(&scores2, &config.rule);
                        let viewer_delta =
                            scores2[spec.viewer_seat as usize] - initial_viewer_score;
                        Ok(BranchSlot {
                            spec,
                            initial_viewer_score,
                            initial_round_key,
                            variant,
                            pending: Vec::new(),
                            finished: Some(BranchOutcome {
                                branch_idx: b_idx as u32,
                                viewer_seat: spec.viewer_seat,
                                root_action_id: spec.root_action_id,
                                done: true,
                                match_done: match_done2,
                                scores: scores2,
                                viewer_score_delta: viewer_delta,
                                ranks,
                                payoffs_pt,
                            }),
                        })
                    } else {
                        let pending = build_seat_decisions(&variant, &config);
                        Ok(BranchSlot {
                            spec,
                            initial_viewer_score,
                            initial_round_key,
                            variant,
                            pending,
                            finished: None,
                        })
                    }
                }
            })
            .collect();

        Ok(Self {
            branches: branches?,
            config,
        })
    }

    pub fn num_branches(&self) -> usize {
        self.branches.len()
    }

    pub fn all_done(&self) -> bool {
        self.branches.iter().all(|b| b.finished.is_some())
    }

    pub fn outcomes(&self) -> Vec<Option<BranchOutcome>> {
        self.branches.iter().map(|b| b.finished.clone()).collect()
    }

    /// Observe all still-active branches in parallel via Rayon in the exact same `ArenaBatch` layout.
    pub fn observe(&self) -> ArenaBatch {
        let np = self.config.num_players();
        let action_space = self.config.action_space();

        let refs: Vec<(u32, &BranchSlot, &SeatDecision)> = self
            .branches
            .iter()
            .enumerate()
            .filter(|(_, b)| b.finished.is_none())
            .flat_map(|(b_idx, slot)| slot.pending.iter().map(move |d| (b_idx as u32, slot, d)))
            .collect();

        let packed: Vec<PackedRow> = if refs.len() >= 8 {
            refs.par_iter()
                .map(|&(b_id, slot, decision)| {
                    pack_single_row(
                        b_id,
                        u64::from(b_id),
                        &slot.variant,
                        decision,
                        np,
                        action_space,
                    )
                })
                .collect()
        } else {
            refs.iter()
                .map(|&(b_id, slot, decision)| {
                    pack_single_row(
                        b_id,
                        u64::from(b_id),
                        &slot.variant,
                        decision,
                        np,
                        action_space,
                    )
                })
                .collect()
        };

        assemble_batch(packed, np, action_space)
    }

    pub fn step(&mut self, action_ids: &[u16]) -> Result<usize, String> {
        let total_pending: usize = self
            .branches
            .iter()
            .filter(|b| b.finished.is_none())
            .map(|b| b.pending.len())
            .sum();
        if action_ids.len() != total_pending {
            return Err(format!(
                "expected {total_pending} action_ids for active branches, got {}",
                action_ids.len()
            ));
        }

        let mut slices: Vec<(usize, &[u16])> = Vec::with_capacity(self.branches.len());
        let mut cursor = 0usize;
        for (b_idx, slot) in self.branches.iter().enumerate() {
            let k = if slot.finished.is_some() {
                0
            } else {
                slot.pending.len()
            };
            slices.push((b_idx, &action_ids[cursor..cursor + k]));
            cursor += k;
        }

        let config = self.config;

        // Phase 1: Validate all branch actions atomically before mutating any branch state.
        type ValidatedBranchActions = (HashMap<u8, Action>, Vec<(u8, Action)>);
        let mut validated: Vec<ValidatedBranchActions> = Vec::with_capacity(self.branches.len());
        for (slot, &(b_idx, acts)) in self.branches.iter().zip(slices.iter()) {
            let mut action_map = HashMap::with_capacity(acts.len());
            let mut follow_up: Vec<(u8, Action)> = Vec::new();
            if slot.finished.is_none() && !acts.is_empty() {
                for (d, &aid) in slot.pending.iter().zip(acts.iter()) {
                    let chosen = d
                        .actions_by_id
                        .get(aid as usize)
                        .and_then(Option::as_ref)
                        .ok_or_else(|| {
                            format!("branch {b_idx} seat {}: illegal action id {aid}", d.seat)
                        })?;
                    match chosen {
                        EncodedChoice::Single(a) => {
                            action_map.insert(d.seat, a.clone());
                        }
                        EncodedChoice::FusedRiichiDiscard { riichi, discard } => {
                            action_map.insert(d.seat, riichi.clone());
                            follow_up.push((d.seat, discard.clone()));
                        }
                    }
                }
            }
            validated.push((action_map, follow_up));
        }

        // Phase 2: Apply pre-validated actions in parallel.
        self.branches
            .par_iter_mut()
            .zip(validated.into_par_iter().enumerate())
            .for_each(|(slot, (b_idx, (action_map, follow_up)))| {
                if slot.finished.is_some() || action_map.is_empty() {
                    return;
                }
                step_variant(&mut slot.variant, &action_map);
                for (seat, disc) in follow_up {
                    if !is_variant_done(&slot.variant) {
                        let mut m = HashMap::with_capacity(1);
                        m.insert(seat, disc);
                        step_variant(&mut slot.variant, &m);
                    }
                }

                let (cur_round, scores, needs_next) = round_key_and_scores(&slot.variant);
                let match_done = is_variant_done(&slot.variant);
                if match_done
                    || (slot.spec.stop_at_kyoku_end
                        && (needs_next || cur_round != slot.initial_round_key))
                {
                    let (ranks, payoffs_pt) = compute_ranks_and_payoffs(&scores, &config.rule);
                    let viewer_delta =
                        scores[slot.spec.viewer_seat as usize] - slot.initial_viewer_score;
                    slot.pending.clear();
                    slot.finished = Some(BranchOutcome {
                        branch_idx: b_idx as u32,
                        viewer_seat: slot.spec.viewer_seat,
                        root_action_id: slot.spec.root_action_id,
                        done: true,
                        match_done,
                        scores,
                        viewer_score_delta: viewer_delta,
                        ranks,
                        payoffs_pt,
                    });
                    return;
                }

                advance_until_decision(&mut slot.variant, &config);
                let (cur_round2, scores2, needs_next2) = round_key_and_scores(&slot.variant);
                let match_done2 = is_variant_done(&slot.variant);
                if match_done2
                    || (slot.spec.stop_at_kyoku_end
                        && (needs_next2 || cur_round2 != slot.initial_round_key))
                {
                    let (ranks, payoffs_pt) = compute_ranks_and_payoffs(&scores2, &config.rule);
                    let viewer_delta =
                        scores2[slot.spec.viewer_seat as usize] - slot.initial_viewer_score;
                    slot.pending.clear();
                    slot.finished = Some(BranchOutcome {
                        branch_idx: b_idx as u32,
                        viewer_seat: slot.spec.viewer_seat,
                        root_action_id: slot.spec.root_action_id,
                        done: true,
                        match_done: match_done2,
                        scores: scores2,
                        viewer_score_delta: viewer_delta,
                        ranks,
                        payoffs_pt,
                    });
                } else {
                    slot.pending = build_seat_decisions(&slot.variant, &config);
                }
            });

        Ok(self
            .branches
            .iter()
            .filter(|b| b.finished.is_some())
            .count())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec_env::ArenaVecEnv;
    use arena_lut::rule::GameRule;

    #[test]
    fn rollout_pool_determinizes_cleanly_and_runs_to_kyoku_end() {
        let cfg = ArenaEnvConfig {
            game_mode: 0,
            rule: GameRule::default_tenhou(),
            stop_on_done: true,
            ..Default::default()
        };
        let env = ArenaVecEnv::new_with_seeds(&[42], cfg);
        let root = env.clone_variant(0).unwrap();
        let batch = env.observe();
        let viewer = batch.rows[0].seat;
        let first_aid = (0..batch.action_space)
            .find(|&a| batch.legal_mask[a])
            .unwrap() as u16;

        let specs: Vec<RolloutSpec> = (0..8)
            .map(|i| RolloutSpec {
                viewer_seat: viewer,
                root_action_id: first_aid,
                determinization_seed: 1000 + i,
                stop_at_kyoku_end: true,
            })
            .collect();
        let mut pool = ArenaRolloutPool::spawn(&root, cfg, &specs).unwrap();
        for _ in 0..400 {
            if pool.all_done() {
                break;
            }
            let b = pool.observe();
            let mut acts = Vec::with_capacity(b.len());
            for r in 0..b.len() {
                let base = r * b.action_space;
                let aid = (0..b.action_space)
                    .find(|&a| b.legal_mask[base + a])
                    .unwrap() as u16;
                acts.push(aid);
            }
            pool.step(&acts).unwrap();
        }
        assert!(pool.all_done());
        let outcomes = pool.outcomes();
        assert_eq!(outcomes.len(), 8);
        assert!(outcomes.iter().all(Option::is_some));
    }

    #[test]
    fn sanma_rollout_pool_determinization_conserves_108_unique_tiles() {
        let cfg = ArenaEnvConfig {
            game_mode: 3, // 3p-red-single
            rule: GameRule::default_sanma_tenhou(),
            stop_on_done: true,
            ..Default::default()
        };
        let env = ArenaVecEnv::new_with_seeds(&[19], cfg);
        let root = env.clone_variant(0).unwrap();

        for det_seed in 0..16u64 {
            let mut v = root.clone();
            determinize_hidden_tiles(&mut v, 0, 500 + det_seed);
            let GameStateVariant::ThreePlayer(s) = &v else {
                panic!("expected 3P state");
            };

            let mut seen = [0u8; 136];
            let mut total = 0usize;
            for p in &s.players {
                for &t in &p.hand {
                    seen[t as usize] += 1;
                    total += 1;
                }
                for &t in &p.discards {
                    seen[t as usize] += 1;
                    total += 1;
                }
                for &t in &p.kita_tiles {
                    seen[t as usize] += 1;
                    total += 1;
                }
                for m in &p.melds {
                    for &t in &m.tiles {
                        seen[t as usize] += 1;
                        total += 1;
                    }
                }
            }
            for &t in &s.wall.tiles {
                seen[t as usize] += 1;
                total += 1;
            }
            assert_eq!(total, 108, "3P determinization must conserve all 108 tiles");
            for tid in 0..136u8 {
                let expected = if (4..32).contains(&tid) { 0 } else { 1 };
                assert_eq!(
                    seen[tid as usize], expected,
                    "3P determinization duplicated or lost tid={tid} on seed={det_seed}"
                );
            }
            // Visible dora indicator must match dead wall slot `8 - rinshan_draw_count`
            let rinshan = s.wall.rinshan_draw_count as usize;
            assert_eq!(s.wall.dora_indicator_tiles[0], s.wall.dora_indicators[0]);
            assert_eq!(s.wall.tiles[8 - rinshan], s.wall.dora_indicators[0]);
            // Hidden kan dora & ura caches must match `s.wall.tiles`
            for i in 0..5 {
                let d_idx = 8 + 2 * i - rinshan;
                let u_idx = 9 + 2 * i - rinshan;
                if d_idx < s.wall.tiles.len() {
                    assert_eq!(s.wall.dora_indicator_tiles[i], s.wall.tiles[d_idx]);
                }
                if u_idx < s.wall.tiles.len() {
                    assert_eq!(s.wall.ura_indicator_tiles[i], s.wall.tiles[u_idx]);
                }
            }
        }
    }
}
