//! 3-player Sanma Kita (North wind extraction) handling with O(1) LUT chankan-ron check.

use arena_lut::action::{Action, ActionType, Phase};
use arena_lut::evaluator::evaluate_from_tiles_and_codes;
use arena_lut::types::{Conditions, Wind};

use crate::event::EngineEvent;

use super::GameState3P;

impl GameState3P {
    pub fn handle_kita(&mut self, pid: u8, act: &Action) {
        let p_idx = pid as usize;

        // Post-riichi guard MUST come first: after riichi, only the freshly drawn North may be extracted.
        let tile = if self.players[p_idx].riichi_declared {
            let Some(drawn) = self.drawn_tile.filter(|&d| d / 4 == 30) else {
                debug_assert!(
                    false,
                    "a legal kita after riichi must extract the drawn North"
                );
                return;
            };
            if let Some(req) = act.tile
                && req != drawn
            {
                debug_assert!(
                    false,
                    "post-riichi kita attempted to extract a locked hand North"
                );
                return;
            }
            drawn
        } else {
            match act.tile {
                Some(t) if t / 4 == 30 && self.players[p_idx].hand.contains(&t) => t,
                _ => {
                    let Some(&north) = self.players[p_idx].hand.iter().find(|&&t| t / 4 == 30)
                    else {
                        debug_assert!(false, "kita called without a North tile in hand");
                        return;
                    };
                    north
                }
            }
        };

        self.players[p_idx].remove_hand_tile(tile);
        self.players[p_idx].kita_tiles.push(tile);
        self.drawn_tile = None;
        self.is_first_turn = false;
        if self.rule.kita_breaks_ippatsu_immediately {
            // Tenhou Sanma: declaring Kita immediately breaks every player's Ippatsu cycle
            // BEFORE Kita-Ron claim checks.
            for p in &mut self.players {
                p.ippatsu_cycle = false;
            }
        }

        self.push_event(EngineEvent::Kita {
            actor: pid,
            pai: tile,
        });
        // Defer draining `pending_kan_dora_count` into `resolve_kita_rinshan` so Kita Chankan
        // checks/wins do not observe an unflipped prior kan-dora (Tenhou timing).

        // Check opponents for ron on kita using O(1) LUT + self.rule
        let np: u8 = 3;
        let mut chankan_ronners = Vec::new();

        if self.rule.allows_ron_on_kita {
            for i in 0..np {
                if i == pid {
                    continue;
                }
                let (claim, missed_shape) = self.kita_ron_claim(i, tile);
                if let Some(ron) = claim {
                    chankan_ronners.push(i);
                    self.current_claims.entry(i).or_default().push(ron);
                } else if missed_shape {
                    self.players[i as usize].missed_agari_doujun = true;
                    if self.players[i as usize].riichi_declared {
                        self.players[i as usize].missed_agari_riichi = true;
                    }
                }
            }
        }

        if !chankan_ronners.is_empty() {
            self.phase = Phase::WaitResponse;
            self.active_players = chankan_ronners;
            self.last_discard = Some((pid, tile));
            self.pending_kan = Some((
                pid,
                Action::new(ActionType::Kita, Some(tile), vec![], Some(pid)),
            ));
        } else {
            for p in &mut self.players {
                p.ippatsu_cycle = false;
            }
            self.resolve_kita_rinshan(pid);
        }
    }

    pub(crate) fn kita_ron_claim(&self, i: u8, tile: u8) -> (Option<Action>, bool) {
        if !self.rule.allows_ron_on_kita {
            return (None, false);
        }
        let np: u8 = 3;
        let p = &self.players[i as usize];
        if p.missed_agari_riichi || p.missed_agari_doujun {
            return (None, false);
        }
        let tile_class = tile / 4;
        let wmask = p.wait_mask(crate::TileSet::Sanma);
        if (wmask & (1u64 << tile_class)) == 0 || (wmask & p.discard_mask34) != 0 {
            return (None, false);
        }

        let cond = Conditions {
            tsumo: false,
            riichi: p.riichi_declared,
            double_riichi: p.double_riichi_declared,
            ippatsu: p.ippatsu_cycle && !self.rule.kita_breaks_ippatsu_immediately,
            chankan: false, // Kita does not award chankan yaku
            houtei: false,
            player_wind: Wind::from((i + np - self.oya) % np),
            round_wind: Wind::from(self.round_wind),
            riichi_sticks: self.riichi_sticks,
            honba: u32::from(self.honba),
            is_sanma: true,
            num_players: np,
            kita_count: p.kita_tiles.len() as u8,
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
            true,
        );
        if self.rule.kita_ron_kokushi_only {
            if res.is_win && (res.yaku.contains(&42) || res.yaku.contains(&49)) {
                (
                    Some(Action::new(ActionType::Ron, Some(tile), vec![], Some(i))),
                    false,
                )
            } else {
                (None, false)
            }
        } else if res.is_win && (res.yakuman || res.han >= 1) {
            (
                Some(Action::new(ActionType::Ron, Some(tile), vec![], Some(i))),
                false,
            )
        } else {
            (None, res.has_win_shape)
        }
    }

    pub fn get_kita_legal_actions(&self, pid: u8) -> Vec<Action> {
        if self.drawn_tile.is_none() || self.wall.drawable_count == 0 {
            return Vec::new();
        }
        let p = &self.players[pid as usize];
        if p.riichi_stage || p.counts34[30] == 0 {
            return Vec::new();
        }
        let mut actions = Vec::new();
        for &tile in &p.hand {
            if tile / 4 == 30 && (!p.riichi_declared || Some(tile) == self.drawn_tile) {
                actions.push(Action::new(ActionType::Kita, Some(tile), vec![], Some(pid)));
                // All North copies are fungible; emit one canonical Kita action matching `ACT_SANMA_KITA`.
                break;
            }
        }
        actions
    }

    pub fn resolve_kita_rinshan(&mut self, pid: u8) {
        let p_idx = pid as usize;
        if self.wall.drawable_count > 0 {
            while self.wall.pending_kan_dora_count > 0 {
                self.wall.pending_kan_dora_count -= 1;
                self._reveal_kan_dora();
            }
            if let Some(t) = self.wall.draw_rinshan_tile() {
                self.players[p_idx].add_hand_tile(t);
                self.drawn_tile = Some(t);
                self.wall.rinshan_draw_count += 1;
                self.is_rinshan_flag = true;
                self.push_event(EngineEvent::Tsumo {
                    actor: pid,
                    pai: t,
                    rinshan: true,
                });
                self.phase = Phase::WaitAct;
                self.active_players = vec![pid];
                return;
            }
        }
        // Defensive anti-deadlock fallback: if no live/rinshan draw remains after all Ron claims pass,
        // terminate cleanly as an exhaustive draw instead of stranding `WaitResponse` with empty active_players.
        self._trigger_ryukyoku("exhaustive_draw");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arena_lut::rule::GameRule;

    #[test]
    fn handle_kita_clears_drawn_tile_enforces_riichi_and_respects_rule_flags() {
        // 1) Tenhou Sanma: kita_breaks_ippatsu_immediately = true clears ippatsu BEFORE WaitResponse,
        //    and drawn_tile is cleared during WaitResponse.
        let mut st_tenhou =
            GameState3P::new(0, false, Some(77), 0, GameRule::default_sanma_tenhou());
        st_tenhou.players[0].hand = vec![120, 121, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80];
        st_tenhou.players[0].sync_cache();
        st_tenhou.drawn_tile = Some(120);
        // Canonical Kita action deduplication (2 Norths in hand -> 1 legal Kita action).
        assert_eq!(st_tenhou.get_kita_legal_actions(0).len(), 1);

        st_tenhou.players[1].hand = vec![122, 36, 40, 44, 48, 52, 56, 72, 76, 80, 124, 125, 126];
        st_tenhou.players[1].sync_cache();
        st_tenhou.players[1].riichi_declared = true;
        st_tenhou.players[1].ippatsu_cycle = true;
        st_tenhou.handle_kita(
            0,
            &Action::new(ActionType::Kita, Some(120), vec![], Some(0)),
        );
        assert_eq!(st_tenhou.phase, Phase::WaitResponse);
        assert_eq!(st_tenhou.drawn_tile, None);
        assert!(!st_tenhou.players[1].ippatsu_cycle);

        // 2) Mahjong Soul Sanma: kita_breaks_ippatsu_immediately = false preserves ippatsu during WaitResponse.
        let mut st_ms = GameState3P::new(0, false, Some(77), 0, GameRule::default_sanma_mjsoul());
        st_ms.players[0].hand = vec![120, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84];
        st_ms.players[0].sync_cache();
        st_ms.drawn_tile = Some(120);
        st_ms.players[1].hand = vec![122, 36, 40, 44, 48, 52, 56, 72, 76, 80, 124, 125, 126];
        st_ms.players[1].sync_cache();
        st_ms.players[1].riichi_declared = true;
        st_ms.players[1].ippatsu_cycle = true;
        st_ms.handle_kita(
            0,
            &Action::new(ActionType::Kita, Some(120), vec![], Some(0)),
        );
        assert_eq!(st_ms.phase, Phase::WaitResponse);
        assert_eq!(st_ms.drawn_tile, None);
        assert!(st_ms.players[1].ippatsu_cycle);

        // 3) allows_ron_on_kita = false disables Kita Ron completely.
        let mut rule_no_ron = GameRule::default_sanma_tenhou();
        rule_no_ron.allows_ron_on_kita = false;
        let mut st_no_ron = GameState3P::new(0, false, Some(77), 0, rule_no_ron);
        st_no_ron.players[0].hand = vec![120, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84];
        st_no_ron.players[0].sync_cache();
        st_no_ron.drawn_tile = Some(120);
        st_no_ron.players[1].hand = vec![122, 36, 40, 44, 48, 52, 56, 72, 76, 80, 124, 125, 126];
        st_no_ron.players[1].sync_cache();
        st_no_ron.players[1].riichi_declared = true;
        st_no_ron.handle_kita(
            0,
            &Action::new(ActionType::Kita, Some(120), vec![], Some(0)),
        );
        assert_eq!(st_no_ron.phase, Phase::WaitAct);

        // 4) kita_ron_kokushi_only = true blocks non-Kokushi Kita Ron.
        let mut rule_koku = GameRule::default_sanma_tenhou();
        rule_koku.kita_ron_kokushi_only = true;
        let mut st_koku = GameState3P::new(0, false, Some(77), 0, rule_koku);
        st_koku.players[0].hand = vec![120, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84];
        st_koku.players[0].sync_cache();
        st_koku.drawn_tile = Some(120);
        st_koku.players[1].hand = vec![122, 36, 40, 44, 48, 52, 56, 72, 76, 80, 124, 125, 126];
        st_koku.players[1].sync_cache();
        st_koku.players[1].riichi_declared = true;
        st_koku.handle_kita(
            0,
            &Action::new(ActionType::Kita, Some(120), vec![], Some(0)),
        );
        assert_eq!(st_koku.phase, Phase::WaitAct);

        // 5) Post-riichi guard: cannot extract a locked North from hand when drawn tile is non-North.
        let mut st_rii = GameState3P::new(0, false, Some(78), 0, GameRule::default_sanma_tenhou());
        st_rii.players[0].hand = vec![120, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84];
        st_rii.players[0].sync_cache();
        st_rii.players[0].riichi_declared = true;
        st_rii.drawn_tile = Some(84); // drew non-North
        assert!(st_rii.get_kita_legal_actions(0).is_empty());

        // 6) resolve_kita_rinshan with drawable_count == 0 terminates via exhaustive_draw instead of deadlocking.
        let mut st_zero = GameState3P::new(0, false, Some(79), 0, GameRule::default_sanma_tenhou());
        st_zero.wall.drawable_count = 0;
        st_zero.phase = Phase::WaitResponse;
        st_zero.active_players.clear();
        st_zero.resolve_kita_rinshan(0);
        assert!(st_zero.is_done || st_zero.phase != Phase::WaitResponse);
    }
}
