//! 3-player Sanma Kita (North wind extraction) handling with O(1) LUT chankan-ron check.

use arena_lut::action::{Action, ActionType, Phase};
use arena_lut::evaluator::evaluate_from_tiles_and_codes;
use arena_lut::types::{Conditions, Wind};

use crate::event::EngineEvent;

use super::GameState3P;

impl GameState3P {
    pub fn handle_kita(&mut self, pid: u8, act: &Action) {
        let p_idx = pid as usize;

        let tile = match act.tile {
            Some(t) if t / 4 == 30 => t,
            _ if self.players[p_idx].riichi_declared => {
                let Some(drawn) = self.drawn_tile else {
                    debug_assert!(
                        false,
                        "a legal kita after riichi must extract the drawn North"
                    );
                    return;
                };
                drawn
            }
            _ => self.players[p_idx]
                .hand
                .iter()
                .find(|&&t| t / 4 == 30)
                .copied()
                .unwrap_or_else(|| {
                    act.tile
                        .unwrap_or_else(|| act.consume_tiles.first().copied().unwrap_or(0))
                }),
        };

        self.players[p_idx].remove_hand_tile(tile);
        self.players[p_idx].kita_tiles.push(tile);
        self.is_first_turn = false;

        self.push_event(EngineEvent::Kita {
            actor: pid,
            pai: tile,
        });
        // Defer draining `pending_kan_dora_count` into `resolve_kita_rinshan` so Kita Chankan
        // checks/wins do not observe an unflipped prior kan-dora (Tenhou timing).

        // Check opponents for chankan-style ron on kita using O(1) LUT + self.rule
        let np: u8 = 3;
        let mut chankan_ronners = Vec::new();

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

        if !chankan_ronners.is_empty() {
            self.phase = Phase::WaitResponse;
            self.active_players = chankan_ronners;
            self.last_discard = Some((pid, tile));
            self.pending_kan = Some((pid, act.clone()));
        } else {
            for p in &mut self.players {
                p.ippatsu_cycle = false;
            }
            self.resolve_kita_rinshan(pid);
        }
    }

    pub(crate) fn kita_ron_claim(&self, i: u8, tile: u8) -> (Option<Action>, bool) {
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
            ippatsu: p.ippatsu_cycle,
            chankan: false, // Kita does not award chankan yaku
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
        if res.is_win && (res.yakuman || res.han >= 1) {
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
            }
        }
    }
}
