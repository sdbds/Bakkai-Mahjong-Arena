//! Tile, hand, MJAI, MPSZ, and paishan notation parsers and formatters (zero PyO3, zero JSON).

use crate::errors::{ArenaError, ArenaResult};
use crate::rule::GameRule;
use crate::types::{Meld, MeldType};
use std::iter::Peekable;
use std::str::Chars;

struct TileManager {
    used: [[bool; 4]; 34],
}

impl TileManager {
    fn new() -> Self {
        Self {
            used: [[false; 4]; 34],
        }
    }

    fn get_tile(&mut self, tile_34: usize, is_red: bool) -> Result<u8, String> {
        if tile_34 >= 34 {
            return Err(format!("Invalid tile ID: {tile_34}"));
        }
        let is_5 = tile_34 == 4 || tile_34 == 13 || tile_34 == 22;
        let search_indices: &[usize] = match (is_5, is_red) {
            (true, true) => &[0],
            (true, false) => &[1, 2, 3, 0],
            (false, _) => &[0, 1, 2, 3],
        };
        let target_idx = search_indices
            .iter()
            .find(|&&idx| !self.used[tile_34][idx])
            .copied()
            .ok_or_else(|| format!("No more copies of tile {tile_34}"))?;
        self.used[tile_34][target_idx] = true;
        Ok(((tile_34 * 4) + target_idx) as u8)
    }
}

pub fn parse_hand_internal(text: &str) -> ArenaResult<(Vec<u8>, Vec<Meld>)> {
    let mut tm = TileManager::new();
    let mut tiles_136 = Vec::new();
    let mut melds = Vec::new();

    let mut chars = text.chars().peekable();
    let mut pending_digits: Vec<char> = Vec::new();

    while let Some(&c) = chars.peek() {
        if c == '(' {
            chars.next();
            let meld = parse_meld(&mut chars, &mut tm)?;
            melds.push(meld);
        } else if c.is_ascii_digit() {
            chars.next();
            pending_digits.push(c);
        } else if let Some(suit_offset) = suit_offset(c) {
            chars.next();
            for d in &pending_digits {
                let val = d.to_digit(10).ok_or_else(|| ArenaError::Parse {
                    input: text.to_string(),
                    message: format!("Invalid tile digit '{d}'"),
                })? as usize;
                let (tile_34, is_red) = if val == 0 {
                    if suit_offset == 27 {
                        return Err(ArenaError::Parse {
                            input: text.to_string(),
                            message: "Honor suit does not have a red 0z tile".to_string(),
                        });
                    }
                    (suit_offset + 4, true)
                } else {
                    (suit_offset + val - 1, false)
                };
                let tid = tm
                    .get_tile(tile_34, is_red)
                    .map_err(|e| ArenaError::Parse {
                        input: text.to_string(),
                        message: e,
                    })?;
                tiles_136.push(tid);
            }
            pending_digits.clear();
        } else {
            chars.next();
        }
    }

    if !pending_digits.is_empty() {
        return Err(ArenaError::Parse {
            input: text.to_string(),
            message: "Pending digits without suit".to_string(),
        });
    }

    Ok((tiles_136, melds))
}

pub fn parse_hand(text: &str) -> ArenaResult<(Vec<u32>, Vec<Meld>)> {
    let (tiles, melds) = parse_hand_internal(text)?;
    Ok((tiles.iter().map(|&x| x as u32).collect(), melds))
}

pub fn parse_tile(text: &str) -> ArenaResult<u8> {
    let (tiles, melds) = parse_hand_internal(text)?;
    if !melds.is_empty() {
        return Err(ArenaError::Parse {
            input: text.to_string(),
            message: "parse_tile expects a single tile, but found meld syntax in input".to_string(),
        });
    }
    if tiles.is_empty() {
        return Err(ArenaError::Parse {
            input: text.to_string(),
            message: "No tile found in string".to_string(),
        });
    }
    if tiles.len() != 1 {
        return Err(ArenaError::Parse {
            input: text.to_string(),
            message: format!(
                "Expected exactly one tile, but found {} tiles in string",
                tiles.len()
            ),
        });
    }
    Ok(tiles[0])
}

#[inline]
fn suit_offset(c: char) -> Option<usize> {
    match c {
        'm' => Some(0),
        'p' => Some(9),
        's' => Some(18),
        'z' => Some(27),
        _ => None,
    }
}

fn parse_meld(chars: &mut Peekable<Chars>, tm: &mut TileManager) -> ArenaResult<Meld> {
    let mut content = String::new();
    while let Some(&c) = chars.peek() {
        if c == ')' {
            chars.next();
            break;
        }
        content.push(c);
        chars.next();
    }

    let (prefix, rest) = if let Some(stripped) = content.strip_prefix('p') {
        ('p', stripped)
    } else if let Some(stripped) = content.strip_prefix('k') {
        ('k', stripped)
    } else if let Some(stripped) = content.strip_prefix('s') {
        ('s', stripped)
    } else {
        (' ', content.as_str())
    };

    let mut digits = Vec::new();
    let chars_vec: Vec<char> = rest.chars().collect();
    let mut idx = 0;
    while idx < chars_vec.len() && chars_vec[idx].is_ascii_digit() {
        digits.push(chars_vec[idx]);
        idx += 1;
    }

    let mut suit_char = ' ';
    if idx < chars_vec.len() {
        suit_char = chars_vec[idx];
        idx += 1;
    }

    let call_idx = if idx < chars_vec.len() {
        chars_vec[idx].to_digit(10).unwrap_or(0)
    } else {
        0
    };

    let suit_offset = match suit_char {
        'm' => 0,
        'p' => 9,
        's' => 18,
        'z' => 27,
        _ => {
            return Err(ArenaError::Parse {
                input: content.clone(),
                message: format!("Invalid suit in meld: {suit_char}"),
            });
        }
    };

    let mut tiles_136 = Vec::new();

    let parse_err = |message: String| ArenaError::Parse {
        input: content.clone(),
        message,
    };
    if prefix == ' ' {
        if suit_offset == 27 {
            return Err(parse_err("Chi meld cannot use honor suit".to_string()));
        }
        if digits.len() != 3 {
            return Err(parse_err("Chi meld requires 3 digits".to_string()));
        }
        for d in digits {
            let val = d
                .to_digit(10)
                .ok_or_else(|| parse_err(format!("Invalid tile digit '{d}'")))?
                as usize;
            let (tile_34, is_red) = if val == 0 {
                (suit_offset + 4, true)
            } else {
                (suit_offset + val - 1, false)
            };
            tiles_136.push(tm.get_tile(tile_34, is_red).map_err(&parse_err)?);
        }
        tiles_136.sort();
        let r0 = tiles_136[0] / 4;
        let r1 = tiles_136[1] / 4;
        let r2 = tiles_136[2] / 4;
        if r1 != r0 + 1 || r2 != r1 + 1 || r0 / 9 != r2 / 9 {
            return Err(parse_err(
                "Chi meld tiles must have strictly consecutive ranks in the same suit".to_string(),
            ));
        }
        Ok(Meld::new(MeldType::Chi, tiles_136, true, -1, None))
    } else {
        if digits.is_empty() {
            return Err(parse_err("Meld requires at least one digit".to_string()));
        }
        let val_d = digits[0]
            .to_digit(10)
            .ok_or_else(|| parse_err(format!("Invalid tile digit '{}'", digits[0])))?
            as usize;
        let (base_34, is_red_indicated) = if val_d == 0 {
            if suit_offset == 27 {
                return Err(parse_err(
                    "Honor suit does not have a red 0z tile".to_string(),
                ));
            }
            (suit_offset + 4, true)
        } else {
            (suit_offset + val_d - 1, false)
        };

        let count = match prefix {
            'p' => 3,
            'k' | 's' => 4,
            _ => 3,
        };

        let mut got_red = false;
        if is_red_indicated {
            tiles_136.push(tm.get_tile(base_34, true).map_err(&parse_err)?);
            got_red = true;
        }

        while tiles_136.len() < count {
            if let Ok(t) = tm.get_tile(base_34, false) {
                tiles_136.push(t);
            } else if !got_red {
                if let Ok(t) = tm.get_tile(base_34, true) {
                    tiles_136.push(t);
                    got_red = true;
                } else {
                    return Err(parse_err(format!("Not enough tiles for meld of {base_34}")));
                }
            } else {
                return Err(parse_err(format!("Not enough tiles for meld of {base_34}")));
            }
        }

        tiles_136.sort();

        let mtype = match prefix {
            'p' => MeldType::Pon,
            'k' => {
                if call_idx == 0 {
                    MeldType::Ankan
                } else {
                    MeldType::Daiminkan
                }
            }
            's' => MeldType::Kakan,
            _ => return Err(parse_err(format!("Unknown meld prefix '{prefix}'"))),
        };

        let opened = mtype != MeldType::Ankan;
        Ok(Meld::new(mtype, tiles_136, opened, -1, None))
    }
}

pub fn tid_to_mjai_non_aka(tid: u8) -> String {
    let kind = tid / 36;
    const SUITS: [&str; 3] = ["m", "p", "s"];
    if let Some(&suit_char) = SUITS.get(usize::from(kind)) {
        let offset = tid % 36;
        let num = offset / 4 + 1;
        format!("{num}{suit_char}")
    } else {
        let offset = tid - 108;
        let num = offset / 4 + 1;
        const HONORS: [&str; 7] = ["E", "S", "W", "N", "P", "F", "C"];
        if (1..=7).contains(&num) {
            HONORS[num as usize - 1].to_string()
        } else {
            format!("{num}z")
        }
    }
}

pub fn tid_to_mjai_with_rule(tid: u8, rule: &GameRule) -> String {
    if rule.is_aka_tile(tid) {
        match tid / 4 {
            4 => return "5mr".to_string(),
            13 => return "5pr".to_string(),
            22 => return "5sr".to_string(),
            _ => {}
        }
    }
    tid_to_mjai_non_aka(tid)
}

pub fn tid_to_mjai(tid: u8) -> String {
    tid_to_mjai_with_rule(tid, &GameRule::default_tenhou())
}

pub fn mjai_to_tid(mjai: &str) -> Option<u8> {
    const HONORS: [&str; 7] = ["E", "S", "W", "N", "P", "F", "C"];
    if let Some(pos) = HONORS.iter().position(|&h| h == mjai) {
        return Some(108 + (pos as u8) * 4);
    }
    match mjai {
        "5mr" => return Some(16),
        "5pr" => return Some(52),
        "5sr" => return Some(88),
        _ => {}
    }
    if mjai.len() != 2 {
        return None;
    }
    let mut chars = mjai.chars();
    let num = chars.next()?.to_digit(10)? as u8;
    let suit_char = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    if num == 0 {
        let suit_idx = match suit_char {
            'm' => 0,
            'p' => 1,
            's' => 2,
            _ => return None,
        };
        return Some(suit_idx * 36 + 16);
    }
    if !(1..=9).contains(&num) {
        return None;
    }
    let suit_idx = match suit_char {
        'm' => 0,
        'p' => 1,
        's' => 2,
        'z' => {
            if !(1..=7).contains(&num) {
                return None;
            }
            return Some(108 + (num - 1) * 4);
        }
        _ => return None,
    };
    let base = suit_idx * 36 + (num - 1) * 4;
    if num == 5 { Some(base + 1) } else { Some(base) }
}

/// Convert physical tile ID (`0..136`) to MPSZ notation (`0m/0p/0s` for red fives).
pub fn tid_to_mpsz_with_rule(tid: u8, rule: &GameRule) -> String {
    if rule.is_aka_tile(tid) {
        match tid / 4 {
            4 => return "0m".to_string(),
            13 => return "0p".to_string(),
            22 => return "0s".to_string(),
            _ => {}
        }
    }
    let t34 = tid / 4;
    if t34 < 27 {
        let suit = match t34 / 9 {
            0 => 'm',
            1 => 'p',
            _ => 's',
        };
        format!("{}{}", (t34 % 9) + 1, suit)
    } else {
        format!("{}z", (t34 - 27) + 1)
    }
}

pub fn tid_to_mpsz(tid: u8) -> String {
    tid_to_mpsz_with_rule(tid, &GameRule::default_tenhou())
}

pub fn mpsz_to_tid(mpsz: &str) -> Option<u8> {
    mjai_to_tid(mpsz)
}

pub fn mpsz_to_mjai(mpsz: &str) -> Option<String> {
    mpsz_to_tid(mpsz).map(tid_to_mjai)
}

pub fn mjai_to_mpsz(mjai: &str) -> Option<String> {
    mjai_to_tid(mjai).map(tid_to_mpsz)
}

/// Convert a standard Tenhou/MjSoul paishan string (e.g. `"1m2p..."`) into a physical `Vec<u8>` wall.
pub fn paishan_to_wall(paishan: &str) -> ArenaResult<Vec<u8>> {
    let mut tm = TileManager::new();
    let bytes = paishan.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return Err(ArenaError::Parse {
            input: paishan.to_string(),
            message: "paishan string length must be even".to_string(),
        });
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let num_c = chunk[0] as char;
        let suit_c = chunk[1] as char;
        let val = num_c.to_digit(10).ok_or_else(|| ArenaError::Parse {
            input: paishan.to_string(),
            message: format!("invalid digit '{num_c}' in paishan"),
        })? as usize;
        let suit_offset = match suit_c {
            'm' => 0,
            'p' => 9,
            's' => 18,
            'z' => 27,
            _ => {
                return Err(ArenaError::Parse {
                    input: paishan.to_string(),
                    message: format!("invalid suit '{suit_c}' in paishan"),
                });
            }
        };
        let (t34, is_red) = if val == 0 {
            if suit_offset == 27 {
                return Err(ArenaError::Parse {
                    input: paishan.to_string(),
                    message: "invalid tile '0z' in paishan".to_string(),
                });
            }
            (suit_offset + 4, true)
        } else {
            (suit_offset + val - 1, false)
        };
        let tid = tm.get_tile(t34, is_red).map_err(|e| ArenaError::Parse {
            input: paishan.to_string(),
            message: e,
        })?;
        out.push(tid);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_honor_zero_chi_melds_and_mjai_trailing_garbage() {
        assert!(parse_hand_internal("0z").is_err());
        assert!(parse_hand_internal("(p0z)").is_err());
        assert!(paishan_to_wall("0z").is_err());

        assert!(parse_hand_internal("(123z)").is_err());
        assert!(parse_hand_internal("(135m)").is_err());
        assert!(parse_hand_internal("(112m)").is_err());
        assert!(parse_hand_internal("(406m)").is_ok());

        assert_eq!(mjai_to_tid("5mx"), None);
        assert_eq!(mjai_to_tid("5mr "), None);
        assert_eq!(mjai_to_tid("1m2m"), None);
        assert_eq!(mjai_to_tid("?"), None);
        assert_eq!(mjai_to_tid("0z"), None);
        assert_eq!(mjai_to_tid("5mr"), Some(16));
        assert_eq!(mjai_to_tid("0m"), Some(16));
        assert_eq!(mjai_to_tid("5m"), Some(17));
        assert_eq!(mjai_to_tid("E"), Some(108));
    }
}
