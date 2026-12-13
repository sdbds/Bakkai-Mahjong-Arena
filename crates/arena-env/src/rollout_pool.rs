//! Counterfactual / Monte-Carlo branch simulation pool (`ArenaRolloutPool`) for
//! high-speed game servers and search agents.
//!
//! Clones any live `GameStateVariant`, determinizes hidden opponent hands + remaining wall
//! from a seed (preserving viewer's hand, all public melds/rivers/kita, visible dora indicators,
//! AND riichi-consistent tenpai constraints on declared-riichi opponents), applies a candidate
//! root action, and steps `M` branches in parallel on Rayon threads.

use std::collections::HashMap;

use arena_engine::variant::GameStateVariant;
use arena_lut::action::{Action, ActionType, Phase};
use arena_lut::lut::{POW34, encode34, luts};
use rand::prelude::*;
use rand::rngs::StdRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::vec_env::{
    ArenaBatch, ArenaEnvConfig, EncodedChoice, PackedRow, SeatDecision,
    advance_until_decision_with_stop, assemble_batch, automatic_wins, build_seat_decisions,
    compute_ranks_and_payoffs, is_variant_done, pack_single_row, step_variant,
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
    staged_root: Option<(u8, EncodedChoice)>,
    finished: Option<BranchOutcome>,
}

fn hand_shanten_for_mode(counts: &[u8; 34], codes: &[u32; 4], n_meld: usize, is_3p: bool) -> i8 {
    let mahjax = luts();
    if is_3p {
        mahjax.shanten_3p(counts, codes, n_meld)
    } else {
        mahjax.shanten(counts, codes, n_meld)
    }
}

/// Draw a riichi-consistent tenpai subset of `hand_len` tiles from `pool[start..]` using
/// randomized restarts plus swap-based hill-climbing on the O(1) MahJax base-5 LUT.
/// Strictly permutes `pool[start..]` so tile conservation is always preserved.
fn try_sample_tenpai_hand(
    pool: &mut [u8],
    start: usize,
    hand_len: usize,
    n_meld: usize,
    is_3p: bool,
    rng: &mut StdRng,
) -> bool {
    if hand_len == 0 || start + hand_len > pool.len() {
        return false;
    }
    let rem = &mut pool[start..];
    let outside = rem.len() - hand_len;
    for _ in 0..64 {
        rem.shuffle(rng);
        let mut counts = [0u8; 34];
        for &t in &rem[..hand_len] {
            let k = usize::from(t / 4);
            if k < 34 {
                counts[k] += 1;
            }
        }
        let mut codes = encode34(&counts);
        let mut cur_sh = hand_shanten_for_mode(&counts, &codes, n_meld, is_3p);
        if cur_sh <= 0 {
            return true;
        }
        if outside == 0 {
            return false;
        }
        let mut improving_swaps = 0usize;
        let mut stagnation = 0usize;
        while improving_swaps < 32 && stagnation < 64 {
            let hi = (rng.next_u64() as usize) % hand_len;
            let oi = hand_len + (rng.next_u64() as usize) % outside;
            let out_k = usize::from(rem[hi] / 4);
            let in_k = usize::from(rem[oi] / 4);
            if out_k == in_k || out_k >= 34 || in_k >= 34 || counts[in_k] >= 4 {
                stagnation += 1;
                continue;
            }
            counts[out_k] -= 1;
            codes[(out_k / 9).min(3)] -= POW34[out_k];
            counts[in_k] += 1;
            codes[(in_k / 9).min(3)] += POW34[in_k];
            let next_sh = hand_shanten_for_mode(&counts, &codes, n_meld, is_3p);
            if next_sh <= cur_sh {
                rem.swap(hi, oi);
                if next_sh < cur_sh {
                    cur_sh = next_sh;
                    improving_swaps += 1;
                    stagnation = 0;
                    if cur_sh <= 0 {
                        return true;
                    }
                } else {
                    stagnation += 1;
                }
            } else {
                counts[in_k] -= 1;
                codes[(in_k / 9).min(3)] -= POW34[in_k];
                counts[out_k] += 1;
                codes[(out_k / 9).min(3)] += POW34[out_k];
                stagnation += 1;
            }
        }
    }
    false
}

/// Partition `pool` by placing guided tenpai draws for declared-riichi opponents in `pool[..cursor]`
/// and uniformly shuffling `pool[cursor..]` for remaining tiles (never locking true hidden hands
/// when tenpai sampling cannot find a match).
/// Each element of `specs` is `(hand_len, n_meld, riichi_declared, has_drawn_tile)`.
fn plan_riichi_determinization<const NP: usize>(
    pool: &mut [u8],
    specs: [(usize, usize, bool, bool); NP],
    viewer: usize,
    is_3p: bool,
    rng: &mut StdRng,
) -> ([Option<(usize, usize)>; NP], usize) {
    let mut riichi_slices = [None; NP];
    let mut cursor = 0usize;
    for (seat, &(hand_len, n_meld, riichi_declared, has_drawn)) in specs.iter().enumerate() {
        if seat == viewer || !riichi_declared || hand_len == 0 {
            continue;
        }
        let sample_len = if has_drawn && hand_len > 1 {
            hand_len - 1
        } else {
            hand_len
        };
        if try_sample_tenpai_hand(pool, cursor, sample_len, n_meld, is_3p, rng) {
            riichi_slices[seat] = Some((cursor, sample_len));
            cursor += sample_len;
        }
    }
    if cursor < pool.len() {
        pool[cursor..].shuffle(rng);
    }
    (riichi_slices, cursor)
}

fn pending_ankan_pinned<const NP: usize>(
    phase: Phase,
    pending_kan: Option<&(u8, Action)>,
    hands: [&[u8]; NP],
    viewer: usize,
) -> Option<(usize, Vec<u8>)> {
    if phase != Phase::WaitResponse {
        return None;
    }
    let (pk_pid, act) = pending_kan?;
    if act.action_type != ActionType::Ankan {
        return None;
    }
    let seat = usize::from(*pk_pid);
    if seat == viewer || seat >= NP {
        return None;
    }
    let mut remaining = act.consume_tiles.clone();
    let mut pinned = Vec::with_capacity(remaining.len());
    for &t in hands[seat] {
        if let Some(pos) = remaining.iter().position(|&c| c == t) {
            pinned.push(t);
            remaining.swap_remove(pos);
        }
    }
    (!pinned.is_empty()).then_some((seat, pinned))
}

fn pinned_slice(pinned_ankan: Option<&(usize, Vec<u8>)>, seat: usize) -> &[u8] {
    match pinned_ankan {
        Some((ps, tiles)) if *ps == seat => tiles.as_slice(),
        _ => &[],
    }
}

fn extend_unpinned_hand(pool: &mut Vec<u8>, hand: &[u8], pinned: &[u8]) {
    if pinned.is_empty() {
        pool.extend_from_slice(hand);
        return;
    }
    let mut remaining = pinned.to_vec();
    for &t in hand {
        if let Some(pos) = remaining.iter().position(|&c| c == t) {
            remaining.swap_remove(pos);
        } else {
            pool.push(t);
        }
    }
}

/// Reshuffle hidden opponent hands and remaining wall tiles while keeping `viewer_seat`'s
/// concealed hand, any pending `Ankan` `consume_tiles`, all public melds/rivers/kita, visible
/// dora indicators, and riichi tenpai consistency intact, then resyncing incremental
/// `PlayerState` LUT caches and recomputing non-viewer `WaitResponse` claims.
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

            let hands: [&[u8]; 4] = std::array::from_fn(|seat| s.players[seat].hand.as_slice());
            let pinned_ankan = pending_ankan_pinned(s.phase, s.pending_kan.as_ref(), hands, viewer);

            let mut pool = Vec::new();
            for (seat, p) in s.players.iter().enumerate() {
                if seat != viewer {
                    extend_unpinned_hand(
                        &mut pool,
                        &p.hand,
                        pinned_slice(pinned_ankan.as_ref(), seat),
                    );
                }
            }
            for (idx, &t) in s.wall.tiles.iter().enumerate() {
                if !dora_indices.contains(&idx) {
                    pool.push(t);
                }
            }

            let specs: [(usize, usize, bool, bool); 4] = std::array::from_fn(|seat| {
                let p = &s.players[seat];
                let pinned = pinned_slice(pinned_ankan.as_ref(), seat);
                let free_len = p.hand.len() - pinned.len();
                let is_full_ankan = pinned.len() == 4 && p.melds.len() < 4;
                (
                    free_len,
                    if is_full_ankan {
                        p.melds.len() + 1
                    } else {
                        p.melds.len()
                    },
                    p.riichi_declared && (pinned.is_empty() || is_full_ankan),
                    pinned.is_empty()
                        && s.current_player as usize == seat
                        && s.drawn_tile.is_some(),
                )
            });
            let (riichi_slices, mut rest_cur) =
                plan_riichi_determinization(&mut pool, specs, viewer, false, &mut rng);

            for (seat, p) in s.players.iter_mut().enumerate() {
                if seat == viewer {
                    continue;
                }
                let pinned = pinned_slice(pinned_ankan.as_ref(), seat);
                let free_len = p.hand.len() - pinned.len();
                let has_drawn = specs[seat].3 && free_len > 0;
                if let Some((start, sample_len)) = riichi_slices[seat] {
                    p.hand[..sample_len].copy_from_slice(&pool[start..start + sample_len]);
                    if sample_len < free_len {
                        let drawn = pool[rest_cur];
                        rest_cur += 1;
                        p.hand[sample_len] = drawn;
                        s.drawn_tile = Some(drawn);
                    } else if has_drawn {
                        s.drawn_tile = p.hand[..free_len].first().copied();
                    }
                } else {
                    p.hand[..free_len].copy_from_slice(&pool[rest_cur..rest_cur + free_len]);
                    if has_drawn {
                        s.drawn_tile = Some(pool[rest_cur + free_len - 1]);
                    }
                    rest_cur += free_len;
                }
                if !pinned.is_empty() {
                    p.hand[free_len..].copy_from_slice(pinned);
                    if s.current_player as usize == seat
                        && let Some(dt) = s.drawn_tile
                        && !p.hand.contains(&dt)
                    {
                        s.drawn_tile = p.hand.first().copied();
                    }
                }
                p.hand.sort_unstable();
                p.sync_cache();
            }

            for idx in 0..s.wall.tiles.len() {
                if !dora_indices.contains(&idx) {
                    s.wall.tiles[idx] = pool[rest_cur];
                    rest_cur += 1;
                }
            }
            // Reseed future-kyoku wall RNG so multi-kyoku rollouts (`stop_at_kyoku_end = false`)
            // deal independent future walls across distinct determinization seeds (while preserving
            // explicit `preset_walls` if the caller pinned a custom wall sequence).
            let next_seed = seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(s.wall.seed.unwrap_or(0));
            s.seed = Some(next_seed);
            s.wall.seed = Some(next_seed);
            s.recompute_opponent_claims(viewer_seat);
        }
        GameStateVariant::ThreePlayer(s) => {
            let viewer = viewer_seat as usize;
            let visible_count = s.wall.dora_indicators.len();
            let mut dora_indices = Vec::with_capacity(visible_count);
            // Tenhou 14-tile dead wall places dora/ura indicators at fixed indices 0..10 (2*i / 2*i+1).
            for (i, &dora_tid) in s.wall.dora_indicators.iter().enumerate() {
                let expected = Some(2 * i);
                let found = expected
                    .filter(|&idx| idx < s.wall.tiles.len() && s.wall.tiles[idx] == dora_tid)
                    .or_else(|| s.wall.tiles.iter().position(|&t| t == dora_tid));
                if let Some(idx) = found
                    && !dora_indices.contains(&idx)
                {
                    dora_indices.push(idx);
                }
            }

            let hands: [&[u8]; 3] = std::array::from_fn(|seat| s.players[seat].hand.as_slice());
            let pinned_ankan = pending_ankan_pinned(s.phase, s.pending_kan.as_ref(), hands, viewer);

            let mut pool = Vec::new();
            for (seat, p) in s.players.iter().enumerate() {
                if seat != viewer {
                    extend_unpinned_hand(
                        &mut pool,
                        &p.hand,
                        pinned_slice(pinned_ankan.as_ref(), seat),
                    );
                }
            }
            for (idx, &t) in s.wall.tiles.iter().enumerate() {
                if !dora_indices.contains(&idx) {
                    pool.push(t);
                }
            }

            let specs: [(usize, usize, bool, bool); 3] = std::array::from_fn(|seat| {
                let p = &s.players[seat];
                let pinned = pinned_slice(pinned_ankan.as_ref(), seat);
                let free_len = p.hand.len() - pinned.len();
                let is_full_ankan = pinned.len() == 4 && p.melds.len() < 4;
                (
                    free_len,
                    if is_full_ankan {
                        p.melds.len() + 1
                    } else {
                        p.melds.len()
                    },
                    p.riichi_declared && (pinned.is_empty() || is_full_ankan),
                    pinned.is_empty()
                        && s.current_player as usize == seat
                        && s.drawn_tile.is_some(),
                )
            });
            let (riichi_slices, mut rest_cur) =
                plan_riichi_determinization(&mut pool, specs, viewer, true, &mut rng);

            for (seat, p) in s.players.iter_mut().enumerate() {
                if seat == viewer {
                    continue;
                }
                let pinned = pinned_slice(pinned_ankan.as_ref(), seat);
                let free_len = p.hand.len() - pinned.len();
                let has_drawn = specs[seat].3 && free_len > 0;
                if let Some((start, sample_len)) = riichi_slices[seat] {
                    p.hand[..sample_len].copy_from_slice(&pool[start..start + sample_len]);
                    if sample_len < free_len {
                        let drawn = pool[rest_cur];
                        rest_cur += 1;
                        p.hand[sample_len] = drawn;
                        s.drawn_tile = Some(drawn);
                    } else if has_drawn {
                        s.drawn_tile = p.hand[..free_len].first().copied();
                    }
                } else {
                    p.hand[..free_len].copy_from_slice(&pool[rest_cur..rest_cur + free_len]);
                    if has_drawn {
                        s.drawn_tile = Some(pool[rest_cur + free_len - 1]);
                    }
                    rest_cur += free_len;
                }
                if !pinned.is_empty() {
                    p.hand[free_len..].copy_from_slice(pinned);
                    if s.current_player as usize == seat
                        && let Some(dt) = s.drawn_tile
                        && !p.hand.contains(&dt)
                    {
                        s.drawn_tile = p.hand.first().copied();
                    }
                }
                p.hand.sort_unstable();
                p.sync_cache();
            }

            for idx in 0..s.wall.tiles.len() {
                if !dora_indices.contains(&idx) {
                    s.wall.tiles[idx] = pool[rest_cur];
                    rest_cur += 1;
                }
            }
            // Resync hidden dead-wall dora & ura indicator caches from the updated `s.wall.tiles`
            // without duplicating tiles out of `s.wall.tiles`.
            for i in 0..5 {
                let d_idx = 2 * i;
                if i >= visible_count && d_idx < s.wall.tiles.len() {
                    s.wall.dora_indicator_tiles[i] = s.wall.tiles[d_idx];
                }
                let u_idx = 2 * i + 1;
                if u_idx < s.wall.tiles.len() {
                    s.wall.ura_indicator_tiles[i] = s.wall.tiles[u_idx];
                }
            }
            // Reseed future-kyoku wall RNG so multi-kyoku Sanma rollouts deal independent walls.
            let next_seed = seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(s.wall.seed.unwrap_or(0));
            s.seed = Some(next_seed);
            s.wall.seed = Some(next_seed);
            s.recompute_opponent_claims(viewer_seat);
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

        // Rollouts neither replay past events nor append new ones. Strip the history
        // once before fan-out; resetting the whole state would rewind preset walls.
        let mut template;
        let root = if specs.len() > 1 && !root.events().is_empty() {
            template = root.clone();
            match &mut template {
                GameStateVariant::FourPlayer(s) => {
                    s.events.clear();
                    s.event_words.clear();
                    s.player_event_counts.fill(0);
                    s.kyoku_start_event_counts.fill(0);
                }
                GameStateVariant::ThreePlayer(s) => {
                    s.events.clear();
                    s.event_words.clear();
                    s.player_event_counts.fill(0);
                    s.kyoku_start_event_counts.fill(0);
                }
            }
            &template
        } else {
            root
        };

        let branches: Result<Vec<BranchSlot>, String> = specs
            .par_iter()
            .enumerate()
            .map(|(b_idx, &spec)| {
                let np = root.num_players();
                if spec.viewer_seat >= np {
                    return Err(format!("invalid viewer_seat {}", spec.viewer_seat));
                }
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
                let mut viewer_choice: Option<EncodedChoice> = None;
                let mut other_pending: Vec<SeatDecision> = Vec::new();
                for mut d in init_decs {
                    if d.seat == spec.viewer_seat {
                        let chosen = d
                            .actions_by_id
                            .get_mut(spec.root_action_id as usize)
                            .and_then(Option::take)
                            .ok_or_else(|| {
                                format!(
                                    "branch {b_idx}: root_action_id {} is illegal for seat {}",
                                    spec.root_action_id, spec.viewer_seat
                                )
                            })?;
                        viewer_choice = Some(chosen);
                    } else {
                        other_pending.push(d);
                    }
                }
                let Some(viewer_choice) = viewer_choice else {
                    return Err(format!(
                        "branch {b_idx}: viewer_seat {} has no pending decision at root",
                        spec.viewer_seat
                    ));
                };

                // In multi-responder WaitResponse roots, stage the viewer's chosen root action
                // and let the other waiting seats choose actions on the first `step()` instead
                // of forcing them to `Pass`.
                let mut root_map = automatic_wins(&other_pending, &config);
                let viewer_takes_win = matches!(&viewer_choice, EncodedChoice::Single(a) if a.action_type == ActionType::Ron);
                if !other_pending.is_empty() && root_map.is_empty() && !(config.auto_win && viewer_takes_win) {
                    return Ok(BranchSlot {
                        spec,
                        initial_viewer_score,
                        initial_round_key,
                        variant,
                        pending: other_pending,
                        staged_root: Some((spec.viewer_seat, viewer_choice)),
                        finished: None,
                    });
                }

                let mut follow_up: Option<(u8, Action)> = None;
                match viewer_choice {
                    EncodedChoice::Single(a) => {
                        root_map.insert(spec.viewer_seat, a);
                    }
                    EncodedChoice::FusedRiichiDiscard { riichi, discard } => {
                        root_map.insert(spec.viewer_seat, riichi);
                        follow_up = Some((spec.viewer_seat, discard));
                    }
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
                        staged_root: None,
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
                    advance_until_decision_with_stop(
                        &mut variant,
                        &config,
                        spec.stop_at_kyoku_end.then_some(initial_round_key),
                    );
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
                            staged_root: None,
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
                            staged_root: None,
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
            if slot.finished.is_none() && (!acts.is_empty() || slot.staged_root.is_some()) {
                if let Some((root_seat, ref root_choice)) = slot.staged_root {
                    match root_choice {
                        EncodedChoice::Single(a) => {
                            action_map.insert(root_seat, a.clone());
                        }
                        EncodedChoice::FusedRiichiDiscard { riichi, discard } => {
                            action_map.insert(root_seat, riichi.clone());
                            follow_up.push((root_seat, discard.clone()));
                        }
                    }
                }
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
                slot.staged_root = None;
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

                advance_until_decision_with_stop(
                    &mut slot.variant,
                    &config,
                    slot.spec
                        .stop_at_kyoku_end
                        .then_some(slot.initial_round_key),
                );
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
    fn rollout_fanout_omits_history_but_matches_a_single_branch() {
        for (game_mode, rule) in [
            (1, GameRule::default_tenhou()),
            (4, GameRule::default_sanma_tenhou()),
        ] {
            let cfg = ArenaEnvConfig {
                game_mode,
                rule,
                record_events: true,
                ..Default::default()
            };
            let walls = if game_mode == 1 {
                vec![(0..136).collect(), (0..136).rev().collect()]
            } else {
                Vec::new()
            };
            let env = ArenaVecEnv::new_with_seeds_and_walls(&[42], cfg, walls).unwrap();
            let root = env.variant(0).unwrap();
            let batch = env.observe();
            let spec = RolloutSpec {
                viewer_seat: batch.rows[0].seat,
                root_action_id: batch.legal_mask.iter().position(|&v| v).unwrap() as u16,
                determinization_seed: 1000,
                stop_at_kyoku_end: true,
            };
            let mut single = ArenaRolloutPool::spawn(root, cfg, &[spec]).unwrap();
            let mut multi = ArenaRolloutPool::spawn(root, cfg, &[spec; 2]).unwrap();
            assert!(!root.events().is_empty() && !root.event_words().is_empty());
            for branch in &multi.branches {
                assert!(branch.variant.events().is_empty());
                assert!(branch.variant.event_words().is_empty());
                if let GameStateVariant::FourPlayer(s) = &branch.variant {
                    let mut wall = s.wall.clone();
                    wall.shuffle();
                    assert_eq!(wall.tiles, (0..136).collect::<Vec<_>>());
                }
            }
            for _ in 0..200 {
                if single.all_done() {
                    break;
                }
                let b = single.observe();
                let m = multi.observe();
                assert_eq!(m.legal_mask, b.legal_mask.repeat(2));
                assert_eq!(m.concealed_tids, b.concealed_tids.repeat(2));
                let actions: Vec<_> = b
                    .legal_mask
                    .chunks_exact(b.action_space)
                    .map(|mask| mask.iter().position(|&v| v).unwrap() as u16)
                    .collect();
                single.step(&actions).unwrap();
                multi.step(&actions.repeat(2)).unwrap();
            }
            assert!(single.all_done() && multi.all_done());
            let expected = single.outcomes().pop().unwrap().unwrap();
            for outcome in multi.outcomes() {
                assert_eq!(outcome.unwrap().scores, expected.scores);
            }
        }
    }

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
            // Visible dora indicator must match fixed Tenhou dead wall slot `0` (`2*i` / `2*i+1`)
            assert_eq!(s.wall.dora_indicator_tiles[0], s.wall.dora_indicators[0]);
            assert_eq!(s.wall.tiles[0], s.wall.dora_indicators[0]);
            // Hidden kan dora & ura caches must match `s.wall.tiles`
            for i in 0..5 {
                let d_idx = 2 * i;
                let u_idx = 2 * i + 1;
                if d_idx < s.wall.tiles.len() {
                    assert_eq!(s.wall.dora_indicator_tiles[i], s.wall.tiles[d_idx]);
                }
                if u_idx < s.wall.tiles.len() {
                    assert_eq!(s.wall.ura_indicator_tiles[i], s.wall.tiles[u_idx]);
                }
            }
        }
    }

    #[test]
    fn determinize_riichi_opponent_14_tiles_keeps_13_tile_tenpai_without_locking() {
        use arena_engine::state_4p::GameState;

        let mut s = GameState::new(0, false, Some(42), 0, GameRule::default_tenhou());
        s.players[0].riichi_declared = true;
        let orig_seat0 = s.players[0].hand.clone();
        let orig_viewer = s.players[1].hand.clone();
        let mut v = GameStateVariant::FourPlayer(Box::new(s));

        determinize_hidden_tiles(&mut v, 1, 777);
        let GameStateVariant::FourPlayer(det) = &v else {
            panic!("expected 4P state");
        };
        assert_eq!(det.players[1].hand, orig_viewer);
        assert_ne!(det.players[0].hand, orig_seat0);
        let dt = det.drawn_tile.expect("dealer must keep drawn_tile");
        let mut h13 = det.players[0].hand.clone();
        let pos = h13
            .iter()
            .position(|&t| t == dt)
            .expect("drawn_tile must belong to hand");
        h13.swap_remove(pos);
        assert_eq!(h13.len(), 13);
        let mut counts = [0u8; 34];
        for &t in &h13 {
            counts[usize::from(t / 4)] += 1;
        }
        let codes = encode34(&counts);
        assert!(hand_shanten_for_mode(&counts, &codes, 0, false) <= 0);
    }

    #[test]
    fn spawn_stages_root_action_in_multi_responder_wait_response() {
        use arena_engine::state_4p::GameState;

        let s0 = [0u8, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84];
        let s1 = [4u8, 8, 92, 96, 100, 104, 108, 112, 116, 120, 124, 128, 132];
        let s2 = [1u8, 2, 16, 20, 24, 28, 32, 36, 88, 93, 97, 101, 105];
        let mut used = [false; 136];
        for &t in s0.iter().chain(s1.iter()).chain(s2.iter()).chain(&[12u8]) {
            used[usize::from(t)] = true;
        }
        let s3 = [13u8, 17, 21, 25, 29, 33, 37, 41, 45, 49, 109, 113, 117];
        for &t in &s3 {
            used[usize::from(t)] = true;
        }
        let mut wall = Vec::with_capacity(136);
        for (a, b) in [(0, 4), (4, 8), (8, 12), (12, 13)] {
            wall.extend_from_slice(&s0[a..b]);
            wall.extend_from_slice(&s1[a..b]);
            wall.extend_from_slice(&s2[a..b]);
            wall.extend_from_slice(&s3[a..b]);
        }
        wall.push(12);
        wall.extend((0..136u8).filter(|&t| !used[usize::from(t)]));

        let mut st = GameState::new(0, false, Some(1), 0, GameRule::default_tenhou());
        st._initialize_round(0, 0, 0, 0, Some(wall), None);
        let mut root = GameStateVariant::FourPlayer(Box::new(st));
        let mut disc = HashMap::new();
        disc.insert(
            0u8,
            Action::new(ActionType::Discard, Some(0), vec![], Some(0)),
        );
        step_variant(&mut root, &disc);

        let cfg = ArenaEnvConfig {
            game_mode: 0,
            rule: GameRule::default_tenhou(),
            stop_on_done: true,
            ..Default::default()
        };
        let decs = build_seat_decisions(&root, &cfg);
        let pass_id = decs
            .iter()
            .find(|d| d.seat == 1)
            .and_then(|d| {
                d.actions_by_id.iter().position(|opt| {
                    matches!(opt, Some(EncodedChoice::Single(a)) if a.action_type == ActionType::Pass)
                })
            })
            .expect("seat 1 pass legal") as u16;
        let mut found = false;
        for seed in 0..1000u64 {
            let spec = RolloutSpec {
                viewer_seat: 1,
                root_action_id: pass_id,
                determinization_seed: seed,
                stop_at_kyoku_end: true,
            };
            let mut pool = ArenaRolloutPool::spawn(&root, cfg, &[spec]).unwrap();
            if pool.branches[0].staged_root.is_none() {
                continue;
            }
            let batch = pool.observe();
            assert!(!batch.is_empty());
            assert!(batch.rows.iter().all(|r| r.seat != 1));
            let GameStateVariant::FourPlayer(det) = &pool.branches[0].variant else {
                panic!("expected 4P state");
            };
            let mut expected_active: Vec<u8> = det
                .current_claims
                .iter()
                .filter_map(|(&seat, claims)| (!claims.is_empty()).then_some(seat))
                .collect();
            expected_active.sort_unstable();
            assert_eq!(det.active_players, expected_active);
            for dec in &pool.branches[0].pending {
                assert_ne!(dec.seat, 1);
                let hand = &det.players[usize::from(dec.seat)].hand;
                for choice in dec.actions_by_id.iter().flatten() {
                    if let EncodedChoice::Single(act) = choice
                        && act.action_type != ActionType::Pass
                    {
                        let mut rem = hand.clone();
                        for &ct in &act.consume_tiles {
                            let pos = rem.iter().position(|&t| t == ct).expect(
                                "recomputed opponent claim tile must exist in determinized hand",
                            );
                            rem.swap_remove(pos);
                        }
                    }
                }
            }

            let mut acts = Vec::with_capacity(batch.len());
            for r in 0..batch.len() {
                let base = r * batch.action_space;
                assert!(batch.legal_mask[base + usize::from(pass_id)]);
                let chosen = (0..batch.action_space)
                    .find(|&a| a != usize::from(pass_id) && batch.legal_mask[base + a])
                    .unwrap_or(usize::from(pass_id)) as u16;
                acts.push(chosen);
            }
            pool.step(&acts).unwrap();

            let GameStateVariant::FourPlayer(after) = &pool.branches[0].variant else {
                panic!("expected 4P state");
            };
            let mut tile_counts = [0u8; 136];
            let mut total = 0usize;
            for p in &after.players {
                for &t in &p.hand {
                    tile_counts[usize::from(t)] += 1;
                    total += 1;
                }
                for &t in &p.discards {
                    tile_counts[usize::from(t)] += 1;
                    total += 1;
                }
                for m in &p.melds {
                    let mut skipped_called = false;
                    for &t in &m.tiles {
                        if !skipped_called && m.called_tile == Some(t) {
                            skipped_called = true;
                            continue;
                        }
                        tile_counts[usize::from(t)] += 1;
                        total += 1;
                    }
                }
            }
            for &t in &after.wall.tiles {
                tile_counts[usize::from(t)] += 1;
                total += 1;
            }
            assert_eq!(total, 136, "4P step must conserve all 136 tiles");
            assert!(
                tile_counts.iter().all(|&c| c == 1),
                "4P step duplicated or lost a tile on seed={seed}"
            );
            found = true;
            break;
        }
        assert!(
            found,
            "expected at least one determinization seed in 0..1000 with an opponent claim"
        );
    }

    #[test]
    fn rollout_pool_validates_viewer_seat_and_reseeds_future_kyokus() {
        let root = GameStateVariant::new(5, true, Some(77), 0, GameRule::default_sanma_tenhou());
        let cfg = ArenaEnvConfig {
            game_mode: 5,
            rule: GameRule::default_sanma_tenhou(),
            skip_single_action: true,
            auto_win: true,
            ..Default::default()
        };
        let bad_spec = RolloutSpec {
            viewer_seat: 3, // out of range for 3P
            root_action_id: 0,
            determinization_seed: 1,
            stop_at_kyoku_end: true,
        };
        let err = ArenaRolloutPool::spawn(&root, cfg, &[bad_spec])
            .err()
            .expect("out-of-range viewer_seat must error");
        assert!(err.contains("viewer_seat"));

        // Two branches with distinct determinization seeds must reseed future kyokus differently.
        let mut root4 = GameStateVariant::new(2, true, Some(77), 0, GameRule::default_tenhou());
        let cfg4 = ArenaEnvConfig {
            game_mode: 2,
            rule: GameRule::default_tenhou(),
            skip_single_action: true,
            auto_win: true,
            ..Default::default()
        };
        crate::vec_env::advance_until_decision(&mut root4, &cfg4);
        let viewer = match &root4 {
            GameStateVariant::FourPlayer(s) => s.active_players[0],
            GameStateVariant::ThreePlayer(_) => unreachable!(),
        };
        let decs = build_seat_decisions(&root4, &cfg4);
        let root_aid = decs[0]
            .actions_by_id
            .iter()
            .position(Option::is_some)
            .unwrap() as u16;
        let specs = [
            RolloutSpec {
                viewer_seat: viewer,
                root_action_id: root_aid,
                determinization_seed: 1111,
                stop_at_kyoku_end: true,
            },
            RolloutSpec {
                viewer_seat: viewer,
                root_action_id: root_aid,
                determinization_seed: 2222,
                stop_at_kyoku_end: true,
            },
        ];
        let pool = ArenaRolloutPool::spawn(&root4, cfg4, &specs).unwrap();
        let (GameStateVariant::FourPlayer(s0), GameStateVariant::FourPlayer(s1)) =
            (&pool.branches[0].variant, &pool.branches[1].variant)
        else {
            panic!("expected 4P");
        };
        assert_ne!(s0.seed, s1.seed);
        assert_ne!(s0.wall.seed, s1.wall.seed);
    }
}
