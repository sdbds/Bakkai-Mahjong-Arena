//! 4-player per-seat state with incrementally maintained `[u8; 34]` counts and Base-5 LUT codes.

use std::collections::HashMap;

use arena_lut::lut::{POW34, SUIT_SIZE, encode34, luts};
use arena_lut::types::Meld;

use crate::TileSet;

#[derive(Debug, Clone)]
pub struct PlayerState {
    pub hand: Vec<u8>,
    pub counts34: [u8; 34],
    pub base5_codes: [u32; 4],
    pub melds: Vec<Meld>,
    pub discards: Vec<u8>,
    pub discard_mask34: u64,
    pub discard_from_hand: Vec<bool>,
    pub discard_is_riichi: Vec<bool>,
    pub riichi_declaration_index: Option<usize>,
    pub score: i32,
    pub score_delta: i32,
    pub riichi_declared: bool,
    pub riichi_stage: bool,
    pub double_riichi_declared: bool,
    pub missed_agari_riichi: bool,
    pub missed_agari_doujun: bool,
    pub nagashi_eligible: bool,
    pub ippatsu_cycle: bool,
    pub pao: HashMap<u8, u8>,
    pub forbidden_discards: Vec<u8>,
    pub kita_tiles: Vec<u8>,
}

impl PlayerState {
    pub fn new(starting_score: i32) -> Self {
        Self {
            hand: Vec::with_capacity(14),
            counts34: [0; 34],
            base5_codes: [0, 0, 0, SUIT_SIZE as u32],
            melds: Vec::with_capacity(4),
            discards: Vec::with_capacity(24),
            discard_mask34: 0,
            discard_from_hand: Vec::with_capacity(24),
            discard_is_riichi: Vec::with_capacity(24),
            riichi_declaration_index: None,
            score: starting_score,
            score_delta: 0,
            riichi_declared: false,
            riichi_stage: false,
            double_riichi_declared: false,
            missed_agari_riichi: false,
            missed_agari_doujun: false,
            nagashi_eligible: true,
            ippatsu_cycle: false,
            pao: HashMap::new(),
            forbidden_discards: Vec::new(),
            kita_tiles: Vec::new(),
        }
    }

    /// Melds count toward the four-copy limit, but not the concealed-hand LUT codes.
    pub fn owned_counts(&self) -> [u8; 34] {
        let mut owned = self.counts34;
        for meld in &self.melds {
            for &tid in &meld.tiles {
                if let Some(n) = owned.get_mut(usize::from(tid / 4)) {
                    *n = n.saturating_add(1);
                }
            }
        }
        owned
    }

    pub fn wait_mask(&self, tiles: TileSet) -> u64 {
        let owned = self.owned_counts();
        let n_meld = self.melds.len();
        if tiles == TileSet::Sanma {
            luts().wait_mask_34_3p(&self.counts34, &self.base5_codes, n_meld, &owned)
        } else {
            luts().wait_mask_34(&self.counts34, &self.base5_codes, n_meld, &owned)
        }
    }

    // Keep this lazy: offering riichi only needs the first valid discard.
    pub(crate) fn riichi_discard_kinds(&self, tiles: TileSet) -> impl Iterator<Item = usize> {
        let lut = luts();
        let mut owned = self.owned_counts();
        let n_meld = self.melds.len();
        (0..34).filter(move |&k| {
            if self.counts34[k] == 0
                || self
                    .forbidden_discards
                    .iter()
                    .any(|&t| usize::from(t / 4) == k)
            {
                return false;
            }
            let mut counts = self.counts34;
            let mut codes = self.base5_codes;
            counts[k] -= 1;
            codes[(k / 9).min(3)] -= POW34[k];
            owned[k] -= 1;
            let waits = if tiles == TileSet::Sanma {
                lut.wait_mask_34_3p(&counts, &codes, n_meld, &owned)
            } else {
                lut.wait_mask_34(&counts, &codes, n_meld, &owned)
            };
            owned[k] += 1;
            waits != 0
        })
    }

    pub fn riichi_discard_mask(&self, tiles: TileSet) -> u64 {
        self.riichi_discard_kinds(tiles)
            .fold(0, |mask, k| mask | (1u64 << k))
    }

    #[inline]
    pub fn add_hand_tile(&mut self, tid: u8) {
        self.hand.push(tid);
        let k = usize::from(tid / 4);
        if k < 34 {
            let prev = self.counts34[k];
            self.counts34[k] = prev.saturating_add(1);
            if prev < 4 {
                self.base5_codes[(k / 9).min(3)] += POW34[k];
            }
        }
    }

    #[inline]
    pub fn remove_hand_tile(&mut self, tid: u8) -> bool {
        if let Some(pos) = self.hand.iter().position(|&x| x == tid) {
            self.hand.remove(pos);
            let k = usize::from(tid / 4);
            if k < 34 && self.counts34[k] > 0 {
                self.counts34[k] -= 1;
                if self.counts34[k] < 4 {
                    let suit = (k / 9).min(3);
                    self.base5_codes[suit] = self.base5_codes[suit].saturating_sub(POW34[k]);
                }
            }
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn remove_hand_tile_by_kind(&mut self, t34: u8) -> Option<u8> {
        if let Some(pos) = self.hand.iter().position(|&x| x / 4 == t34) {
            let tid = self.hand.remove(pos);
            let k = usize::from(t34);
            if k < 34 && self.counts34[k] > 0 {
                self.counts34[k] -= 1;
                if self.counts34[k] < 4 {
                    let suit = (k / 9).min(3);
                    self.base5_codes[suit] = self.base5_codes[suit].saturating_sub(POW34[k]);
                }
            }
            Some(tid)
        } else {
            None
        }
    }

    /// Recompute `counts34`, `base5_codes`, and `discard_mask34` after any bulk mutation to `hand`/`discards`.
    pub fn sync_cache(&mut self) {
        self.counts34 = [0; 34];
        for &t in &self.hand {
            let k = usize::from(t / 4);
            if k < 34 {
                self.counts34[k] = self.counts34[k].saturating_add(1);
            }
        }
        let clamped = self.counts34.map(|c| c.min(4));
        self.base5_codes = encode34(&clamped);
        self.discard_mask34 = 0;
        for &d in &self.discards {
            let k = d / 4;
            if k < 34 {
                self.discard_mask34 |= 1u64 << k;
            }
        }
    }

    #[inline]
    pub fn push_discard(&mut self, tid: u8, from_hand: bool, is_riichi: bool) {
        if is_riichi && self.riichi_declaration_index.is_none() {
            self.riichi_declaration_index = Some(self.discards.len());
        }
        self.discards.push(tid);
        let k = tid / 4;
        if k < 34 {
            self.discard_mask34 |= 1u64 << k;
        }
        self.discard_from_hand.push(from_hand);
        self.discard_is_riichi.push(is_riichi);
    }

    pub fn reset_round(&mut self) {
        self.hand.clear();
        self.counts34 = [0; 34];
        self.base5_codes = [0, 0, 0, SUIT_SIZE as u32];
        self.melds.clear();
        self.discards.clear();
        self.discard_mask34 = 0;
        self.discard_from_hand.clear();
        self.discard_is_riichi.clear();
        self.riichi_declaration_index = None;
        self.riichi_declared = false;
        self.riichi_stage = false;
        self.double_riichi_declared = false;
        self.missed_agari_riichi = false;
        self.missed_agari_doujun = false;
        self.nagashi_eligible = true;
        self.ippatsu_cycle = false;
        self.forbidden_discards.clear();
        self.kita_tiles.clear();
        self.score_delta = 0;
        self.pao.clear();
    }
}
