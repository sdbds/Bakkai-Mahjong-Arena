//! O(1) MahJax-LUT-driven legal action & claim generation for 4-player Riichi Mahjong.

use arena_lut::action::{Action, ActionType, Phase};
use arena_lut::evaluator::evaluate_from_tiles_and_codes;
use arena_lut::lut::{POW34, luts};
use arena_lut::types::{Conditions, MeldType, Wind, is_terminal_tile};

use super::GameState;

pub trait GameStateLegalActions {
    fn _get_legal_actions_internal(&self, pid: u8) -> Vec<Action>;
    fn _get_claim_actions_for_player(&self, i: u8, pid: u8, tile: u8) -> (Vec<Action>, bool);
}

impl GameStateLegalActions for GameState {
    fn _get_legal_actions_internal(&self, pid: u8) -> Vec<Action> {
        let mut legals = Vec::with_capacity(16);
        let pid_us = pid as usize;

        if self.is_done {
            return legals;
        }

        if self.phase == Phase::WaitAct {
            if pid != self.current_player {
                return legals;
            }
            let p = &self.players[pid_us];
            let lut = luts();
            let n_meld = p.melds.len();

            // 1. Tsumo — O(1) LUT pre-check before touching melds or scoring!
            if let Some(tile) = self.drawn_tile
                && !p.riichi_stage
                && lut.is_agari(&p.counts34, &p.base5_codes, n_meld)
            {
                let cond = Conditions {
                    tsumo: true,
                    riichi: p.riichi_declared,
                    double_riichi: p.double_riichi_declared,
                    ippatsu: p.ippatsu_cycle,
                    player_wind: Wind::from((pid + 4 - self.oya) % 4),
                    round_wind: Wind::from(self.round_wind),
                    chankan: false,
                    haitei: self.wall.drawable_count == 0 && !self.is_rinshan_flag,
                    houtei: false,
                    rinshan: self.is_rinshan_flag,
                    tsumo_first_turn: self.is_first_turn && p.discards.is_empty(),
                    riichi_sticks: self.riichi_sticks,
                    honba: u32::from(self.honba),
                    ..Default::default()
                };
                let res = evaluate_from_tiles_and_codes(
                    &p.hand,
                    &p.counts34,
                    &p.base5_codes,
                    &p.melds,
                    &self.rule,
                    tile,
                    &self.wall.dora_indicators,
                    &[],
                    cond,
                    false,
                );
                if res.is_win && (res.yakuman || res.han >= 1) {
                    legals.push(Action::new(
                        ActionType::Tsumo,
                        Some(tile),
                        vec![],
                        Some(pid),
                    ));
                }
            }

            // 2. Discard / Riichi — O(1) incremental Base-5 subtraction (zero heap clones!)
            if p.riichi_declared {
                if let Some(dt) = self.drawn_tile {
                    legals.push(Action::new(
                        ActionType::Discard,
                        Some(dt),
                        vec![],
                        Some(pid),
                    ));
                }
            } else if p.riichi_stage {
                let mut tenpai_kind = [false; 34];
                for k in 0..34 {
                    if p.counts34[k] == 0 {
                        continue;
                    }
                    let mut c_sub = p.counts34;
                    c_sub[k] -= 1;
                    let mut codes_sub = p.base5_codes;
                    codes_sub[(k / 9).min(3)] -= POW34[k];
                    tenpai_kind[k] = lut.wait_mask_34(&c_sub, &codes_sub, n_meld, &c_sub) != 0;
                }
                for &t in &p.hand {
                    let is_forbidden = p.forbidden_discards.iter().any(|&f| f / 4 == t / 4);
                    if !is_forbidden && tenpai_kind[usize::from(t / 4)] {
                        legals.push(Action::new(ActionType::Discard, Some(t), vec![], Some(pid)));
                    }
                }
            } else {
                for &t in &p.hand {
                    let is_forbidden = p.forbidden_discards.iter().any(|&f| f / 4 == t / 4);
                    if !is_forbidden {
                        legals.push(Action::new(ActionType::Discard, Some(t), vec![], Some(pid)));
                    }
                }

                let min_riichi_draws = if self.rule.allow_riichi_without_next_draw {
                    1
                } else {
                    4
                };
                if p.score >= 1000
                    && self.wall.drawable_count >= min_riichi_draws
                    && p.melds.iter().all(|m| !m.opened)
                {
                    let mut can_riichi = false;
                    for k in 0..34 {
                        if p.counts34[k] == 0 {
                            continue;
                        }
                        let mut c_sub = p.counts34;
                        c_sub[k] -= 1;
                        let mut codes_sub = p.base5_codes;
                        codes_sub[(k / 9).min(3)] -= POW34[k];
                        if lut.wait_mask_34(&c_sub, &codes_sub, n_meld, &c_sub) != 0 {
                            can_riichi = true;
                            break;
                        }
                    }
                    if can_riichi {
                        legals.push(Action::new(ActionType::Riichi, None, vec![], Some(pid)));
                    }
                }
            }

            // 3. Kan (Ankan / Kakan)
            if self.wall.drawable_count > 0
                && self.drawn_tile.is_some()
                && self.kan_counts().iter().sum::<usize>() < 4
            {
                if !p.riichi_declared && !p.riichi_stage {
                    for (t_val, &c) in p.counts34.iter().enumerate() {
                        if c == 4 {
                            let lowest = (t_val * 4) as u8;
                            legals.push(Action::new(
                                ActionType::Ankan,
                                Some(lowest),
                                vec![lowest, lowest + 1, lowest + 2, lowest + 3],
                                Some(pid),
                            ));
                        }
                    }
                    for m in &p.melds {
                        if m.meld_type == MeldType::Pon {
                            let target = m.tiles[0] / 4;
                            for &t in &p.hand {
                                if t / 4 == target {
                                    legals.push(Action::new(
                                        ActionType::Kakan,
                                        Some(t),
                                        m.tiles.clone(),
                                        Some(pid),
                                    ));
                                }
                            }
                        }
                    }
                } else if p.riichi_declared
                    && let Some(t) = self.drawn_tile
                {
                    let t34 = t / 4;
                    if lut.can_post_riichi_ankan(&p.counts34, &p.base5_codes, t34, n_meld, false) {
                        let lowest = t34 * 4;
                        legals.push(Action::new(
                            ActionType::Ankan,
                            Some(lowest),
                            vec![lowest, lowest + 1, lowest + 2, lowest + 3],
                            Some(pid),
                        ));
                    }
                }
            }

            // 4. Kyushu Kyuhai
            let no_calls = self.players.iter().all(|pl| pl.melds.is_empty());
            if self.rule.kyuushu_kyuuhai
                && self.is_first_turn
                && p.discards.is_empty()
                && self.drawn_tile.is_some()
                && no_calls
                && !p.riichi_stage
            {
                let mut distinct_mask = 0u64;
                for &t in &p.hand {
                    if is_terminal_tile(t) {
                        distinct_mask |= 1u64 << (t / 4);
                    }
                }
                if distinct_mask.count_ones() >= 9 {
                    legals.push(Action::new(
                        ActionType::KyushuKyuhai,
                        None,
                        vec![],
                        Some(pid),
                    ));
                }
            }
        } else if self.phase == Phase::WaitResponse {
            if let Some(acts) = self.current_claims.get(&pid) {
                legals.extend(acts.clone());
            }
            legals.push(Action::new(ActionType::Pass, None, vec![], Some(pid)));
        }

        legals
    }

    fn _get_claim_actions_for_player(&self, i: u8, pid: u8, tile: u8) -> (Vec<Action>, bool) {
        let mut legals = Vec::new();
        let mut missed_agari = false;
        let i_us = i as usize;
        let p = &self.players[i_us];
        let hand = &p.hand;
        let melds = &p.melds;
        let tile_class = tile / 4;
        let lut = luts();

        // 1. Ron — O(1) wait_mask + single-instruction bitmask furiten test!
        let in_discards = (p.discard_mask34 & (1u64 << tile_class)) != 0;
        let in_missed = p.missed_agari_doujun || (p.riichi_declared && p.missed_agari_riichi);

        if !in_discards && !in_missed {
            let wmask = lut.wait_mask_34(&p.counts34, &p.base5_codes, melds.len(), &p.counts34);
            if (wmask & (1u64 << tile_class)) != 0 {
                let is_furiten = (wmask & p.discard_mask34) != 0
                    || p.missed_agari_riichi
                    || p.missed_agari_doujun;
                if !is_furiten {
                    let cond = Conditions {
                        tsumo: false,
                        riichi: p.riichi_declared,
                        double_riichi: p.double_riichi_declared,
                        ippatsu: p.ippatsu_cycle,
                        player_wind: Wind::from((i + 4 - self.oya) % 4),
                        round_wind: Wind::from(self.round_wind),
                        chankan: false,
                        haitei: false,
                        houtei: self.wall.drawable_count == 0 && !self.is_rinshan_flag,
                        rinshan: false,
                        tsumo_first_turn: false,
                        riichi_sticks: self.riichi_sticks,
                        honba: u32::from(self.honba),
                        ..Default::default()
                    };
                    let res = evaluate_from_tiles_and_codes(
                        hand,
                        &p.counts34,
                        &p.base5_codes,
                        melds,
                        &self.rule,
                        tile,
                        &self.wall.dora_indicators,
                        &[],
                        cond,
                        false,
                    );
                    if res.is_win {
                        legals.push(Action::new(ActionType::Ron, Some(tile), vec![], Some(i)));
                    } else if res.has_win_shape {
                        missed_agari = true;
                    }
                }
            }
        }

        // Ron takes priority over an abortive draw; other calls do not.
        if self.abortive_draw_reason().is_some() {
            return (legals, missed_agari);
        }

        // 2. Pon / Daiminkan
        if !p.riichi_declared && self.wall.drawable_count > 0 {
            let count = usize::from(p.counts34[usize::from(tile_class)]);
            if count >= 2 && hand.len() >= 3 {
                let check_pon_kuikae = |c0: u8, c1: u8| -> bool {
                    let mut used0 = false;
                    let mut used1 = false;
                    for &t in hand {
                        if !used0 && t == c0 {
                            used0 = true;
                            continue;
                        }
                        if !used1 && t == c1 {
                            used1 = true;
                            continue;
                        }
                        if !self.rule.kuikae_forbidden || (t / 4) != tile_class {
                            return true;
                        }
                    }
                    false
                };

                let mut matching = [0u8; 4];
                let mut mlen = 0usize;
                for &t in hand {
                    if t / 4 == tile_class && mlen < 4 {
                        matching[mlen] = t;
                        mlen += 1;
                    }
                }
                let mut seen_pairs = [(0u8, 0u8); 6];
                let mut slen = 0usize;
                for a in 0..mlen {
                    for b in (a + 1)..mlen {
                        let pair = (matching[a], matching[b]);
                        if !seen_pairs[..slen].contains(&pair) {
                            seen_pairs[slen] = pair;
                            slen += 1;
                            if check_pon_kuikae(pair.0, pair.1) {
                                legals.push(Action::new(
                                    ActionType::Pon,
                                    Some(tile),
                                    vec![pair.0, pair.1],
                                    Some(i),
                                ));
                            }
                        }
                    }
                }
            }
            if count >= 3 && self.kan_counts().iter().sum::<usize>() < 4 {
                let consumes: Vec<u8> = hand
                    .iter()
                    .filter(|&&t| t / 4 == tile_class)
                    .take(3)
                    .copied()
                    .collect();
                legals.push(Action::new(
                    ActionType::Daiminkan,
                    Some(tile),
                    consumes,
                    Some(i),
                ));
            }
        }

        // 3. Chi
        let is_shimocha = i == (pid + 1) % 4;
        if !p.riichi_declared
            && self.wall.drawable_count > 0
            && is_shimocha
            && hand.len() >= 3
            && tile_class < 27
        {
            let t_val = tile_class;
            let check_chi_kuikae = |c1: u8, c2: u8| -> bool {
                let mut forbid_mask = 0u64;
                if self.rule.kuikae_forbidden {
                    forbid_mask |= 1u64 << t_val;
                    let mut cons_34 = [c1 / 4, c2 / 4];
                    cons_34.sort_unstable();
                    if cons_34[0] == t_val + 1 && cons_34[1] == t_val + 2 {
                        if t_val % 9 <= 5 {
                            forbid_mask |= 1u64 << (t_val + 3);
                        }
                    } else if t_val >= 2
                        && cons_34[1] == t_val - 1
                        && cons_34[0] == t_val - 2
                        && t_val % 9 >= 3
                    {
                        forbid_mask |= 1u64 << (t_val - 3);
                    }
                }
                let mut used_c1 = false;
                let mut used_c2 = false;
                for &t in hand {
                    if !used_c1 && t == c1 {
                        used_c1 = true;
                        continue;
                    }
                    if !used_c2 && t == c2 {
                        used_c2 = true;
                        continue;
                    }
                    if (forbid_mask & (1u64 << (t / 4))) == 0 {
                        return true;
                    }
                }
                false
            };

            let collect_kind = |k: u8| -> ([u8; 4], usize) {
                let mut buf = [0u8; 4];
                let mut n = 0usize;
                for &t in hand {
                    if t / 4 == k && n < 4 {
                        buf[n] = t;
                        n += 1;
                    }
                }
                (buf, n)
            };

            // Pattern 1: t-2, t-1, t
            if t_val % 9 >= 2
                && p.counts34[usize::from(t_val - 2)] > 0
                && p.counts34[usize::from(t_val - 1)] > 0
            {
                let (c1s, n1) = collect_kind(t_val - 2);
                let (c2s, n2) = collect_kind(t_val - 1);
                for &c1 in &c1s[..n1] {
                    for &c2 in &c2s[..n2] {
                        if check_chi_kuikae(c1, c2) {
                            legals.push(Action::new(
                                ActionType::Chi,
                                Some(tile),
                                vec![c1, c2],
                                Some(i),
                            ));
                        }
                    }
                }
            }
            // Pattern 2: t-1, t, t+1
            if (1..=7).contains(&(t_val % 9))
                && p.counts34[usize::from(t_val - 1)] > 0
                && p.counts34[usize::from(t_val + 1)] > 0
            {
                let (c1s, n1) = collect_kind(t_val - 1);
                let (c2s, n2) = collect_kind(t_val + 1);
                for &c1 in &c1s[..n1] {
                    for &c2 in &c2s[..n2] {
                        if check_chi_kuikae(c1, c2) {
                            legals.push(Action::new(
                                ActionType::Chi,
                                Some(tile),
                                vec![c1, c2],
                                Some(i),
                            ));
                        }
                    }
                }
            }
            // Pattern 3: t, t+1, t+2
            if t_val % 9 <= 6
                && p.counts34[usize::from(t_val + 1)] > 0
                && p.counts34[usize::from(t_val + 2)] > 0
            {
                let (c1s, n1) = collect_kind(t_val + 1);
                let (c2s, n2) = collect_kind(t_val + 2);
                for &c1 in &c1s[..n1] {
                    for &c2 in &c2s[..n2] {
                        if check_chi_kuikae(c1, c2) {
                            legals.push(Action::new(
                                ActionType::Chi,
                                Some(tile),
                                vec![c1, c2],
                                Some(i),
                            ));
                        }
                    }
                }
            }
        }

        (legals, missed_agari)
    }
}
