//! Hand division & special-shape helpers (`Division`, `Mentsu`, `find_divisions`, `is_chiitoitsu`, `is_kokushi`).

use crate::types::{Hand, TILE_MAX};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mentsu {
    Koutsu(u8),
    Shuntsu(u8),
}

#[derive(Debug, Clone)]
pub struct Division {
    pub head: u8,
    pub body: Vec<Mentsu>,
}

pub fn find_divisions(hand: &Hand) -> Vec<Division> {
    let mut divisions = Vec::new();
    for i in 0..TILE_MAX {
        if hand.counts[i] >= 2 {
            let mut processing_hand = hand.clone();
            processing_hand.counts[i] -= 2;
            let mut bodies = Vec::new();
            let mut current_body = Vec::new();
            decompose_all(&mut processing_hand, 0, &mut current_body, &mut bodies);
            for body in bodies {
                divisions.push(Division {
                    head: i as u8,
                    body,
                });
            }
        }
    }
    divisions
}

fn decompose_all(
    hand: &mut Hand,
    start_idx: usize,
    current_body: &mut Vec<Mentsu>,
    results: &mut Vec<Vec<Mentsu>>,
) {
    let mut i = start_idx;
    while i < TILE_MAX && hand.counts[i] == 0 {
        i += 1;
    }
    if i == TILE_MAX {
        results.push(current_body.clone());
        return;
    }

    if hand.counts[i] >= 3 {
        hand.counts[i] -= 3;
        current_body.push(Mentsu::Koutsu(i as u8));
        decompose_all(hand, i, current_body, results);
        current_body.pop();
        hand.counts[i] += 3;
    }

    if i < 27 {
        let is_valid_seq_start = matches!(i, 0..=6 | 9..=15 | 18..=24);
        if is_valid_seq_start && hand.counts[i + 1] > 0 && hand.counts[i + 2] > 0 {
            hand.counts[i] -= 1;
            hand.counts[i + 1] -= 1;
            hand.counts[i + 2] -= 1;
            current_body.push(Mentsu::Shuntsu(i as u8));
            decompose_all(hand, i, current_body, results);
            current_body.pop();
            hand.counts[i] += 1;
            hand.counts[i + 1] += 1;
            hand.counts[i + 2] += 1;
        }
    }
}

pub fn is_kokushi(hand: &Hand) -> bool {
    const KOKUSHI_INDICES: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
    let mut pair_found = false;
    for &idx in &KOKUSHI_INDICES {
        let c = hand.counts[idx];
        if c == 0 || c > 2 {
            return false;
        }
        if c == 2 {
            if pair_found {
                return false;
            }
            pair_found = true;
        }
    }
    pair_found
}

pub fn is_chiitoitsu(hand: &Hand) -> bool {
    let mut pairs = 0usize;
    for &c in &hand.counts {
        if c == 2 {
            pairs += 1;
        } else if c != 0 {
            return false;
        }
    }
    pairs == 7
}
