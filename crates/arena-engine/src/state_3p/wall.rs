//! 3-player Sanma deterministic wall state (108 tiles, 7-stack / 14-tile dead wall, 55 live draws).

use arena_lut::types::{TILES_4P, is_sanma_excluded_tile};
use rand::prelude::*;
use rand::rngs::StdRng;
use sha2::{Digest, Sha256};

use crate::state_4p::wall::splitmix64;

#[derive(Debug, Clone)]
pub struct WallState3P {
    pub tiles: Vec<u8>,
    pub dora_indicators: Vec<u8>,
    pub dora_indicator_tiles: [u8; 5],
    pub ura_indicator_tiles: [u8; 5],
    pub rinshan_draw_count: u8,
    pub pending_kan_dora_count: u8,
    pub drawable_count: u8,
    pub wall_digest: String,
    pub salt: String,
    pub seed: Option<u64>,
    pub hand_index: u64,
}

impl WallState3P {
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            tiles: Vec::new(),
            dora_indicators: Vec::new(),
            dora_indicator_tiles: [0; 5],
            ura_indicator_tiles: [0; 5],
            rinshan_draw_count: 0,
            pending_kan_dora_count: 0,
            drawable_count: 0,
            wall_digest: String::new(),
            salt: String::new(),
            seed,
            hand_index: 0,
        }
    }

    pub fn shuffle(&mut self) {
        let mut w: Vec<u8> = (0..TILES_4P as u8)
            .filter(|&t| !is_sanma_excluded_tile(t))
            .collect();

        let mut rng = if let Some(episode_seed) = self.seed {
            let hand_seed = splitmix64(episode_seed.wrapping_add(self.hand_index));
            self.hand_index = self.hand_index.wrapping_add(1);
            StdRng::seed_from_u64(hand_seed)
        } else {
            self.hand_index = self.hand_index.wrapping_add(1);
            StdRng::from_rng(&mut rand::rng())
        };

        w.shuffle(&mut rng);
        self.salt = format!("{:016x}", rng.next_u64());

        let mut hasher = Sha256::new();
        hasher.update(self.salt.as_bytes());
        for &t in &w {
            hasher.update([t]);
        }
        self.wall_digest = format!("{:x}", hasher.finalize());

        w.reverse();
        self.tiles = w;

        // Tenhou/MjSoul Sanma uses a 14-tile dead wall (55 total draws from the 69 remaining
        // tiles after dealing 39). Placing the 10 dora/ura indicators at fixed indices 0..10
        // and drawing rinshan/kita replacements from index 10 guarantees that dora/ura (0..10),
        // rinshan draws (10..10+r, r <= 8), unpopped dead-wall remainder (10+r..14+r), and
        // live draws (14+r..69) remain strictly pairwise disjoint for all 0 <= r <= 8.
        for i in 0..5 {
            self.dora_indicator_tiles[i] = self.tiles[2 * i];
            self.ura_indicator_tiles[i] = self.tiles[2 * i + 1];
        }

        self.dora_indicators.clear();
        self.dora_indicators.push(self.dora_indicator_tiles[0]);
        self.rinshan_draw_count = 0;
        self.pending_kan_dora_count = 0;
        self.drawable_count = 0;
    }

    pub fn draw_rinshan_tile(&mut self) -> Option<u8> {
        if self.tiles.is_empty() {
            return None;
        }
        let idx = if self.tiles.len() > 10 { 10 } else { 0 };
        let tile = self.tiles.remove(idx);
        self.drawable_count = self.drawable_count.saturating_sub(1);
        Some(tile)
    }

    pub fn load_wall(&mut self, tiles: Vec<u8>) {
        let mut t = tiles;
        if t.len() == 108 {
            self.dora_indicator_tiles = [t[107], t[105], t[103], t[101], t[99]];
            self.ura_indicator_tiles = [t[106], t[104], t[102], t[100], t[98]];
        }
        t.reverse();
        self.tiles = t;
        self.dora_indicators.clear();
        self.dora_indicators.push(self.dora_indicator_tiles[0]);
        self.rinshan_draw_count = 0;
        self.pending_kan_dora_count = 0;
        self.drawable_count = 0;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn assert_wall_conservation_for_rinshan_count(wall: &mut WallState3P, rinshan_draws: usize) {
        // Deal 39 tiles (3 seats * 13) just like GameState3P::_initialize_round.
        let mut dealt = Vec::with_capacity(39);
        for _ in 0..39 {
            dealt.push(wall.tiles.pop().expect("deal tile"));
        }
        wall.drawable_count = 55;

        let indicator_set: HashSet<u8> = wall
            .dora_indicator_tiles
            .iter()
            .chain(wall.ura_indicator_tiles.iter())
            .copied()
            .collect();
        assert_eq!(
            indicator_set.len(),
            10,
            "10 dora/ura indicators must be distinct"
        );

        let mut drawn_rinshan = Vec::with_capacity(rinshan_draws);
        for _ in 0..rinshan_draws {
            let t = wall.draw_rinshan_tile().expect("rinshan draw");
            assert!(
                !indicator_set.contains(&t),
                "rinshan tile {t} overlapped dora/ura indicator at r={rinshan_draws}"
            );
            drawn_rinshan.push(t);
        }

        let mut drawn_live = Vec::with_capacity(usize::from(wall.drawable_count));
        while wall.drawable_count > 0 {
            let t = wall.tiles.pop().expect("live draw");
            wall.drawable_count -= 1;
            assert!(
                !indicator_set.contains(&t),
                "live draw tile {t} overlapped dora/ura indicator at r={rinshan_draws}"
            );
            drawn_live.push(t);
        }

        assert_eq!(drawn_rinshan.len() + drawn_live.len(), 55);
        assert_eq!(
            wall.tiles.len(),
            14,
            "14 dead-wall tiles must remain after 55 draws"
        );

        let mut seen = HashSet::with_capacity(108);
        for &t in dealt
            .iter()
            .chain(drawn_rinshan.iter())
            .chain(drawn_live.iter())
            .chain(wall.tiles.iter())
        {
            assert!(!is_sanma_excluded_tile(t));
            assert!(seen.insert(t), "duplicate tile {t} at r={rinshan_draws}");
        }
        assert_eq!(seen.len(), 108, "all 108 sanma tiles must be conserved");
        // All 10 dora/ura indicators must still reside untouched at indices 0..10.
        for i in 0..5 {
            assert_eq!(wall.tiles[2 * i], wall.dora_indicator_tiles[i]);
            assert_eq!(wall.tiles[2 * i + 1], wall.ura_indicator_tiles[i]);
        }
    }

    #[test]
    fn sanma_14_tile_dead_wall_disjoint_across_all_rinshan_counts() {
        for r in 0..=8 {
            let mut w = WallState3P::new(Some(100 + r as u64));
            w.shuffle();
            assert_wall_conservation_for_rinshan_count(&mut w, r);
        }

        // Also verify preset load_wall matches the exact same disjoint layout.
        let ordered: Vec<u8> = (0..TILES_4P as u8)
            .filter(|&t| !is_sanma_excluded_tile(t))
            .collect();
        for r in [0, 4, 8] {
            let mut w = WallState3P::new(None);
            w.load_wall(ordered.clone());
            assert_wall_conservation_for_rinshan_count(&mut w, r);
        }
    }
}
