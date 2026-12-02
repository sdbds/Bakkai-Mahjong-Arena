use arena_lut::lut::{calc_shanten_from_counts, calc_shanten_from_counts_3p};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnalysisInput {
    pub mode: String,
    pub tiles: Vec<u8>,
    pub meld_tiles: Vec<u8>,
    pub visible_tiles: Vec<u8>,
}

#[derive(Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AnalysisResult {
    pub shanten: i8,
    pub waits: Vec<u8>,
    pub effective_tiles: Vec<u8>,
    pub best_ukeire: u32,
}

pub fn analyze(input: &AnalysisInput) -> Result<AnalysisResult, &'static str> {
    let sanma = match input.mode.as_str() {
        "sanma" => true,
        "yonma" => false,
        _ => return Err("invalid analysis mode"),
    };
    if input.tiles.is_empty() || input.tiles.len() > 14 || input.tiles.len() % 3 == 0 {
        return Err("invalid analysis hand size");
    }
    let mut seen = [false; 136];
    let mut owned = [0u8; 34];
    let mut known = [0u8; 34];
    let mut counts = [0u8; 34];
    for (group, tiles) in [&input.tiles, &input.meld_tiles, &input.visible_tiles]
        .iter()
        .enumerate()
    {
        for &tile in tiles.iter() {
            if tile >= 136 || (sanma && (4..32).contains(&tile)) || seen[tile as usize] {
                return Err("invalid or repeated physical tile");
            }
            seen[tile as usize] = true;
            known[(tile / 4) as usize] += 1;
            if group < 2 {
                owned[(tile / 4) as usize] += 1;
            }
            if group == 0 {
                counts[(tile / 4) as usize] += 1;
            }
        }
    }
    let shanten_of = |c: &[u8; 34]| {
        let groups = c.iter().sum::<u8>() / 3;
        if sanma {
            calc_shanten_from_counts_3p(c, groups)
        } else {
            calc_shanten_from_counts(c, groups)
        }
    };
    let shanten = shanten_of(&counts);
    let mut effective = [false; 34];
    let mut best_ukeire = 0;
    // Only enumerate hypothetical draws/discards; all shape solving stays upstream.
    let mut evaluate = |hand: &mut [u8; 34], base: i8| {
        let mut ukeire = 0;
        for kind in 0..34 {
            if (sanma && (1..8).contains(&kind)) || owned[kind] >= 4 {
                continue;
            }
            hand[kind] += 1;
            if shanten_of(hand) < base {
                effective[kind] = true;
                ukeire += (4 - known[kind]) as u32;
            }
            hand[kind] -= 1;
        }
        best_ukeire = best_ukeire.max(ukeire);
    };
    if input.tiles.len() % 3 == 1 {
        evaluate(&mut counts, shanten);
    } else {
        for kind in 0..34 {
            if counts[kind] == 0 {
                continue;
            }
            counts[kind] -= 1;
            let base = shanten_of(&counts);
            if base <= shanten {
                evaluate(&mut counts, base);
            }
            counts[kind] += 1;
        }
    }
    let effective_tiles: Vec<u8> = (0..34).filter(|&i| effective[i]).map(|i| i as u8).collect();
    let waits = if input.tiles.len() % 3 == 1 && shanten == 0 {
        effective_tiles.clone()
    } else {
        vec![]
    };
    Ok(AnalysisResult {
        shanten,
        waits,
        effective_tiles,
        best_ukeire,
    })
}

/// Validated native distance bridge. Returns minimum across eligible native families.
pub fn distance_from_counts(
    mode: crate::profiles::Mode,
    counts: &[u8; 34],
    groups: u8,
) -> Result<i8, &'static str> {
    let total = counts.iter().map(|n| usize::from(*n)).sum::<usize>();
    if groups > 4
        || counts.iter().any(|n| *n > 4)
        || ![usize::from(groups) * 3 + 1, usize::from(groups) * 3 + 2].contains(&total)
        || mode == crate::profiles::Mode::Sanma && counts[1..8].iter().any(|n| *n > 0)
    {
        return Err("invalid distance counts");
    }
    Ok(if mode == crate::profiles::Mode::Sanma {
        calc_shanten_from_counts_3p(counts, groups)
    } else {
        calc_shanten_from_counts(counts, groups)
    })
}

/// Validated standard-meld-only distance bridge (excludes seven-pairs and thirteen-orphans).
pub fn normal_distance_from_counts(
    mode: crate::profiles::Mode,
    counts: &[u8; 34],
    groups: u8,
) -> Result<i8, &'static str> {
    let total = counts.iter().map(|n| usize::from(*n)).sum::<usize>();
    if groups > 4
        || counts.iter().any(|n| *n > 4)
        || ![usize::from(groups) * 3 + 1, usize::from(groups) * 3 + 2].contains(&total)
        || mode == crate::profiles::Mode::Sanma && counts[1..8].iter().any(|n| *n > 0)
    {
        return Err("invalid distance counts");
    }
    if mode == crate::profiles::Mode::Sanma {
        // Sanma has no manzu sequences (only 1m=0 and 9m=8 triplets/pairs), so split {1m,9m} (2) + honors (7):
        let table = crate::mahjax_lut::luts();
        let mut codes = crate::mahjax_lut::encode34(counts);
        // Zero manzu in `codes[0]`, combine pin `codes[1]`, sou `codes[2]`, honors `codes[3]`, and {1m, 9m} as a 2-honor code:
        codes[0] = crate::mahjax_lut::SUIT_SIZE as u32
            + u32::from(counts[0]) * 5
            + u32::from(counts[8]);
        Ok((table.ordinary_cost(&codes, usize::from(groups)) - 1) as i8)
    } else {
        let table = crate::mahjax_lut::luts();
        let codes = crate::mahjax_lut::encode34(counts);
        Ok((table.ordinary_cost(&codes, usize::from(groups)) - 1) as i8)
    }
}

#[cfg(test)]
mod distance_bridge_tests {
    use super::*;
    use crate::profiles::Mode;
    #[test]
    fn native_distance_bridge_validates_inventory_and_preserves_family_minimum() {
        let mut c = [0u8; 34];
        for k in [0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 27, 27, 31] {
            c[k] += 1;
        }
        assert_eq!(distance_from_counts(Mode::Yonma, &c, 4), Ok(0));
        c[31] += 1;
        assert_eq!(distance_from_counts(Mode::Yonma, &c, 4), Ok(-1));
        assert!(distance_from_counts(Mode::Sanma, &c, 4).is_err());
        assert!(distance_from_counts(Mode::Yonma, &c, 5).is_err());
        c[31] += 1;
        assert!(distance_from_counts(Mode::Yonma, &c, 4).is_err());
        let mut pairs = [0u8; 34];
        for k in [0, 3, 9, 12, 18, 21] {
            pairs[k] = 2;
        }
        pairs[27] = 1;
        assert_eq!(distance_from_counts(Mode::Yonma, &pairs, 4), Ok(0));
        let mut impossible = [0u8; 34];
        impossible[0] = 5;
        impossible[9] = 4;
        impossible[18] = 4;
        assert!(distance_from_counts(Mode::Yonma, &impossible, 4).is_err());
    }
}
