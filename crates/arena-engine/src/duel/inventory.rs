//! Physical 136-tile entity inventory and partition validation for two-player duels.

use arena_lut::Tile136;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::{DuelError, DuelSeat};

/// Canonical 136-tile wall layout constants for Mode R (`bakkai.riichi-duel.r1`).
pub const RIICHI_HAND_SLICE: core::ops::Range<usize> = 0..26;
pub const RIICHI_LIVE_WALL_SLICE: core::ops::Range<usize> = 26..66;
pub const RIICHI_DEAD_WALL_SLICE: core::ops::Range<usize> = 66..80;
/// Within the 14-tile dead wall (`66..80`): 4 rinshan tiles, 5 omote dora indicators, 5 ura dora indicators.
pub const RIICHI_RINSHAN_SLICE: core::ops::Range<usize> = 66..70;
pub const RIICHI_OMOTE_DORA_SLICE: core::ops::Range<usize> = 70..75;
pub const RIICHI_URA_DORA_SLICE: core::ops::Range<usize> = 75..80;
pub const RIICHI_SEALED_WALL_SLICE: core::ops::Range<usize> = 80..136;

/// Canonical 136-tile wall layout constants for Mode M (`riichi-city.minefield.casual-duo.v1`).
pub const MINEFIELD_SEAT0_POOL_SLICE: core::ops::Range<usize> = 0..34;
pub const MINEFIELD_SEAT1_POOL_SLICE: core::ops::Range<usize> = 34..68;
pub const MINEFIELD_UNUSED_SLICE: core::ops::Range<usize> = 68..136;
pub const MINEFIELD_DEFAULT_DORA_IND_IDX: usize = 68;
pub const MINEFIELD_DEFAULT_URA_IND_IDX: usize = 69;

/// A validated permutation of all 136 physical Mahjong tiles (`0..=135`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wall136(pub [Tile136; 136]);

impl Wall136 {
    /// Validate that `tiles` contains each physical `Tile136` (`0..=135`) exactly once.
    pub fn try_from_array(tiles: [Tile136; 136]) -> Result<Self, DuelError> {
        validate_wall_136(&tiles)?;
        Ok(Self(tiles))
    }

    /// Validate from a slice of raw `u8` entity IDs (`0..=135`).
    pub fn try_from_u8_slice(raw: &[u8]) -> Result<Self, DuelError> {
        if raw.len() != 136 {
            return Err(DuelError::InvalidWall);
        }
        let mut tiles = [Tile136::new(0).expect("0 is valid"); 136];
        for (slot, &v) in tiles.iter_mut().zip(raw.iter()) {
            *slot = Tile136::new(v).ok_or(DuelError::InvalidWall)?;
        }
        Self::try_from_array(tiles)
    }

    /// Construct the trivial ordered wall `0..136` (useful for fixtures).
    pub fn ordered() -> Self {
        let mut tiles = [Tile136::new(0).expect("0 is valid"); 136];
        let mut i = 0usize;
        while i < 136 {
            tiles[i] = Tile136::new(i as u8).expect("i < 136");
            i += 1;
        }
        Self(tiles)
    }

    #[inline]
    pub fn as_slice(&self) -> &[Tile136] {
        &self.0
    }
}

impl Serialize for Wall136 {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Wall136 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let vec = Vec::<Tile136>::deserialize(deserializer)?;
        if vec.len() != 136 {
            return Err(serde::de::Error::custom(format!(
                "expected 136 tiles in wall, got {}",
                vec.len()
            )));
        }
        let mut arr = [Tile136::new(0).expect("0 is valid"); 136];
        arr.copy_from_slice(&vec);
        Self::try_from_array(arr)
            .map_err(|_| serde::de::Error::custom("wall must be a permutation of 0..=135"))
    }
}

/// Physical location of a single `Tile136` entity. Each entity occupies exactly one zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TileZone {
    Hand(DuelSeat),
    Meld(DuelSeat),
    River(DuelSeat),
    SparePool(DuelSeat),
    LiveWall,
    DeadWall,
    SealedWall,
}

/// Validates that `tiles` contains each `Tile136` (`0..=135`) exactly once.
pub fn validate_wall_136(tiles: &[Tile136; 136]) -> Result<(), DuelError> {
    let mut seen = [false; 136];
    for &t in tiles {
        let idx = t.as_usize();
        if seen[idx] {
            return Err(DuelError::InvalidWall);
        }
        seen[idx] = true;
    }
    Ok(())
}

/// Tracks the unique physical zone of all 136 entities in a duel hand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileInventory {
    zones: [TileZone; 136],
}

impl TileInventory {
    pub fn from_zones(zones: [TileZone; 136]) -> Self {
        Self { zones }
    }

    /// Construct inventory from a list of `(Tile136, TileZone)` pairs; fails if any entity
    /// is duplicated or missing.
    pub fn from_assignments(assignments: &[(Tile136, TileZone)]) -> Result<Self, DuelError> {
        if assignments.len() != 136 {
            return Err(DuelError::InvalidWall);
        }
        let mut zones = [TileZone::SealedWall; 136];
        let mut seen = [false; 136];
        for &(tile, zone) in assignments {
            let idx = tile.as_usize();
            if seen[idx] {
                return Err(DuelError::InvalidWall);
            }
            seen[idx] = true;
            zones[idx] = zone;
        }
        Ok(Self { zones })
    }

    #[inline]
    pub fn zone_of(&self, tile: Tile136) -> TileZone {
        self.zones[tile.as_usize()]
    }

    /// Move `tile` from `expected_from` to `to`; errors if the entity is not currently in `expected_from`.
    pub fn move_tile(
        &mut self,
        tile: Tile136,
        expected_from: TileZone,
        to: TileZone,
    ) -> Result<(), DuelError> {
        let slot = &mut self.zones[tile.as_usize()];
        if *slot != expected_from {
            return Err(DuelError::IllegalAction);
        }
        *slot = to;
        Ok(())
    }

    pub fn count_in(&self, zone: TileZone) -> usize {
        self.zones.iter().filter(|&&z| z == zone).count()
    }

    /// Verify that `groups` form an exact disjoint cover of all 136 physical entities matching `self`.
    pub fn verify_partition(&self, groups: &[(TileZone, &[Tile136])]) -> Result<(), DuelError> {
        let mut seen = [false; 136];
        let mut total = 0usize;
        for &(zone, tiles) in groups {
            for &tile in tiles {
                let idx = tile.as_usize();
                if seen[idx] || self.zones[idx] != zone {
                    return Err(DuelError::InvalidWall);
                }
                seen[idx] = true;
                total += 1;
            }
        }
        if total != 136 {
            return Err(DuelError::InvalidWall);
        }
        Ok(())
    }
}
