//! The fu of a won hand, part by part, for the result screen.
//!
//! riichienv-core reports only the total (`calculate_fu_with_waiting` in its yaku.rs adds every addend into one
//! number and keeps neither the decomposition nor the wait it chose). This replays the same arithmetic over the same
//! decompositions and keeps each addend. A breakdown is only returned when it sums to the engine's total and agrees
//! with the structural yaku the engine reported, so it never contradicts the score; otherwise there is none and the
//! screen shows the total alone.

use arena_lut::{
    agari::{Division, Mentsu, find_divisions},
    types::{Hand, Meld, MeldType},
    yaku,
};
use serde_json::{Value, json};

/// The won hand as the engine scored it. Tiles are physical ids (136-encoding).
pub struct FuHand<'a> {
    /// The concealed tiles including the winning tile.
    pub closed: &'a [u8],
    pub melds: &'a [Meld],
    pub winning_tile: u8,
    pub tsumo: bool,
    /// 0 East .. 3 North.
    pub round_wind: u8,
    pub seat_wind: u8,
    /// The engine's yaku ids and fu total.
    pub yaku: &'a [u32],
    pub fu: u32,
    /// Whether a double-wind pair (matching both round and seat wind) scores 4 fu (`true`, Tenhou)
    /// or 2 fu (`false`, M-League / WRC / EMA).
    pub double_wind_4fu: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuPart {
    /// Stable protocol name: base, chiitoitsu, pinfuTsumo, menzenRon, tsumo, pair, kanchan, penchan, tanki, openTriplet,
    /// closedTriplet, openKan, closedKan, openRonMinimum, roundUp.
    pub kind: &'static str,
    pub fu: u32,
    /// The tile kind (34-encoding) the part is about: the pair, the triplet or kan.
    pub tile: Option<u8>,
}

impl FuPart {
    fn new(kind: &'static str, fu: u32, tile: Option<u8>) -> Self {
        Self { kind, fu, tile }
    }

    pub fn to_json(&self) -> Value {
        json!({"kind": self.kind, "fu": self.fu, "tile": self.tile.map(face)})
    }
}

/// The normal face of a tile kind ("m5", "z1"), as the recipient view writes tiles.
pub fn face(kind: u8) -> String {
    if kind >= 34 {
        return format!("?{kind}");
    }
    format!("{}{}", b"mpsz"[(kind / 9) as usize] as char, kind % 9 + 1)
}

pub fn fu_parts(hand: &FuHand) -> Option<Vec<FuPart>> {
    if hand.fu == 0 || hand.yaku.iter().any(|&id| id >= 35) {
        return None;
    }
    if hand.yaku.contains(&yaku::ID_CHITOITSU) {
        return (hand.fu == 25).then(|| vec![FuPart::new("chiitoitsu", 25, None)]);
    }
    let mut counts = Hand::new(None);
    for &id in hand.closed {
        counts.add(id / 4);
    }
    let win = hand.winning_tile / 4;
    let ctx = Context {
        tsumo: hand.tsumo,
        menzen: hand.melds.iter().all(|m| !m.opened),
        round_wind: 27 + (hand.round_wind % 4),
        seat_wind: 27 + (hand.seat_wind % 4),
        double_wind_4fu: hand.double_wind_4fu,
    };
    let pinfu = hand.yaku.contains(&yaku::ID_PINFU);
    let sanankou = hand.yaku.contains(&yaku::ID_SANANKOU);
    let peikou = if hand.yaku.contains(&yaku::ID_RYANPEIKO) {
        2
    } else if hand.yaku.contains(&yaku::ID_IPEIKO) {
        1
    } else {
        0
    };
    let mut fallback = None;
    for division in find_divisions(&counts) {
        for wait in waits(&division, win) {
            let is_pinfu = pinfu_shape(&division, hand.melds, &ctx, wait, win);
            if is_pinfu != pinfu {
                continue;
            }
            let parts = if is_pinfu {
                pinfu_parts(&ctx)
            } else {
                breakdown(&division, hand.melds, &ctx, wait, win)
            };
            if parts.iter().map(|p| p.fu).sum::<u32>() != hand.fu {
                continue;
            }
            // Prefer the decomposition whose concealed triplets and identical runs match the reported yaku.
            if (closed_triplets(&division, hand.melds, &ctx, wait) == 3) == sanankou
                && (!ctx.menzen || identical_runs(&division) == peikou)
            {
                return Some(parts);
            }
            fallback.get_or_insert(parts);
        }
    }
    fallback
}

/// Strict evidence for the closed-hand iipeiko/pinfu priority adjustment.
///
/// Unlike the display-only `fu_parts`, this never accepts a structural-yaku
/// mismatch as a fallback. The caller validates the physical hand and restricts
/// the supported structural yaku before using this certificate.
pub(crate) fn native_structural_certificate_mask<E>(
    hand: &FuHand,
    mut charge: impl FnMut() -> Result<(), E>,
) -> Result<Option<u32>, E> {
    let mut counts = Hand::new(None);
    for &id in hand.closed {
        counts.add(id / 4);
    }
    let win = hand.winning_tile / 4;
    let ctx = Context {
        tsumo: hand.tsumo,
        menzen: true,
        round_wind: 27 + (hand.round_wind % 4),
        seat_wind: 27 + (hand.seat_wind % 4),
        double_wind_4fu: hand.double_wind_4fu,
    };
    let pinfu = hand.yaku.contains(&yaku::ID_PINFU);
    let peikou = usize::from(hand.yaku.contains(&yaku::ID_IPEIKO));
    let mut certified = false;
    let mut duplicate_starts = 0u32;

    // Pay for native enumeration even if it produces no divisions. Additional
    // charges bound every returned division and every tested winning-tile wait.
    charge()?;
    for division in find_divisions(&counts) {
        charge()?;
        if division.body.len() != 4 || identical_runs(&division) != peikou {
            continue;
        }
        for wait in waits(&division, win) {
            charge()?;
            let is_pinfu = pinfu_shape(&division, &[], &ctx, wait, win);
            if is_pinfu != pinfu {
                continue;
            }
            let parts = if is_pinfu {
                pinfu_parts(&ctx)
            } else {
                breakdown(&division, &[], &ctx, wait, win)
            };
            if parts.iter().map(|part| part.fu).sum::<u32>() != hand.fu {
                continue;
            }
            certified = true;
            let mut runs = [0u8; 27];
            for group in &division.body {
                if let Mentsu::Shuntsu(start) = *group {
                    runs[start as usize] += 1;
                    if runs[start as usize] == 2 {
                        duplicate_starts |= 1u32 << start;
                    }
                }
            }
        }
    }
    Ok(certified.then_some(duplicate_starts))
}

struct Context {
    tsumo: bool,
    menzen: bool,
    round_wind: u8,
    seat_wind: u8,
    double_wind_4fu: bool,
}

// Where the winning tile can sit: None for the pair (a single wait), or a body group.
fn waits(division: &Division, win: u8) -> Vec<Option<usize>> {
    let mut found = Vec::new();
    if division.head == win {
        found.push(None);
    }
    for (index, group) in division.body.iter().enumerate() {
        let holds = match *group {
            Mentsu::Koutsu(t) => t == win,
            Mentsu::Shuntsu(t) => win >= t && win <= t + 2,
        };
        if holds {
            found.push(Some(index));
        }
    }
    found
}

fn pinfu_shape(
    division: &Division,
    melds: &[Meld],
    ctx: &Context,
    wait: Option<usize>,
    win: u8,
) -> bool {
    if !ctx.menzen
        || !melds.is_empty()
        || division.body.iter().any(|g| matches!(g, Mentsu::Koutsu(_)))
    {
        return false;
    }
    let head = division.head;
    if head >= 31 || head == ctx.round_wind || head == ctx.seat_wind {
        return false;
    }
    match wait.map(|index| division.body[index]) {
        Some(Mentsu::Shuntsu(t)) => (win == t && t % 9 != 6) || (win == t + 2 && t % 9 != 0),
        _ => false,
    }
}

// A pinfu tsumo is a fixed 20 and shows as one item, like chiitoitsu's 25; a pinfu ron adds up as usual.
fn pinfu_parts(ctx: &Context) -> Vec<FuPart> {
    if ctx.tsumo {
        vec![FuPart::new("pinfuTsumo", 20, None)]
    } else {
        vec![
            FuPart::new("base", 20, None),
            FuPart::new("menzenRon", 10, None),
        ]
    }
}

fn terminal(tile: u8) -> bool {
    tile >= 27 || tile.is_multiple_of(9) || tile % 9 == 8
}

// riichienv-core's calculate_fu_with_waiting, addend by addend.
fn breakdown(
    division: &Division,
    melds: &[Meld],
    ctx: &Context,
    wait: Option<usize>,
    win: u8,
) -> Vec<FuPart> {
    let mut parts = vec![FuPart::new("base", 20, None)];
    if ctx.tsumo {
        parts.push(FuPart::new("tsumo", 2, None));
    } else if ctx.menzen {
        parts.push(FuPart::new("menzenRon", 10, None));
    }
    let head = division.head;
    let wind_pair = if ctx.double_wind_4fu {
        (u32::from(head == ctx.round_wind) + u32::from(head == ctx.seat_wind)) * 2
    } else {
        u32::from(head == ctx.round_wind || head == ctx.seat_wind) * 2
    };
    let pair = wind_pair + u32::from(head >= 31) * 2;
    if pair > 0 {
        parts.push(FuPart::new("pair", pair, Some(head)));
    }
    match wait.map(|index| division.body[index]) {
        None => parts.push(FuPart::new("tanki", 2, None)),
        Some(Mentsu::Shuntsu(t)) if win == t + 1 => parts.push(FuPart::new("kanchan", 2, None)),
        Some(Mentsu::Shuntsu(t)) if (win == t + 2 && t % 9 == 0) || (win == t && t % 9 == 6) => {
            parts.push(FuPart::new("penchan", 2, None))
        }
        _ => {}
    }
    for (index, group) in division.body.iter().enumerate() {
        if let Mentsu::Koutsu(t) = *group {
            // A triplet completed by a ron counts as open.
            let open = !ctx.tsumo && Some(index) == wait;
            let fu = if open { 2 } else { 4 } * if terminal(t) { 2 } else { 1 };
            parts.push(FuPart::new(
                if open { "openTriplet" } else { "closedTriplet" },
                fu,
                Some(t),
            ));
        }
    }
    for meld in melds {
        if meld.tiles.len() < 3 || meld.tiles[0] / 4 != meld.tiles[1] / 4 {
            continue;
        }
        let t = meld.tiles[0] / 4;
        let kan = matches!(
            meld.meld_type,
            MeldType::Daiminkan | MeldType::Ankan | MeldType::Kakan
        );
        let fu = if meld.opened { 2 } else { 4 }
            * if terminal(t) { 2 } else { 1 }
            * if kan { 4 } else { 1 };
        let kind = match (kan, meld.opened) {
            (true, true) => "openKan",
            (true, false) => "closedKan",
            (false, true) => "openTriplet",
            (false, false) => "closedTriplet",
        };
        parts.push(FuPart::new(kind, fu, Some(t)));
    }
    let mut total: u32 = parts.iter().map(|p| p.fu).sum();
    if total == 20 && !ctx.tsumo {
        parts.push(FuPart::new("openRonMinimum", 10, None));
        total = 30;
    }
    let rounded = total.div_ceil(10) * 10;
    if rounded > total {
        parts.push(FuPart::new("roundUp", rounded - total, None));
    }
    parts
}

fn closed_triplets(
    division: &Division,
    melds: &[Meld],
    ctx: &Context,
    wait: Option<usize>,
) -> usize {
    division
        .body
        .iter()
        .enumerate()
        .filter(|(index, group)| {
            matches!(group, Mentsu::Koutsu(_)) && (ctx.tsumo || Some(*index) != wait)
        })
        .count()
        + melds
            .iter()
            .filter(|m| m.meld_type == MeldType::Ankan)
            .count()
}

fn identical_runs(division: &Division) -> usize {
    let mut runs: Vec<u8> = division
        .body
        .iter()
        .filter_map(|g| match *g {
            Mentsu::Shuntsu(t) => Some(t),
            _ => None,
        })
        .collect();
    runs.sort_unstable();
    let (mut pairs, mut i) = (0, 0);
    while i + 1 < runs.len() {
        if runs[i] == runs[i + 1] {
            pairs += 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use arena_lut::{
        evaluator::HandEvaluator,
        types::{Conditions, Wind},
    };

    // Physical ids for a hand written as tile kinds; the n-th copy of a kind gets id kind*4+n.
    fn ids(kinds: &[u8]) -> Vec<u8> {
        let mut used = [0u8; 34];
        kinds
            .iter()
            .map(|&k| {
                let id = k * 4 + used[k as usize];
                used[k as usize] += 1;
                id
            })
            .collect()
    }

    // Scores the hand with the engine and checks the breakdown against its total.
    fn check(closed: &[u8], win: u8, tsumo: bool, seat_wind: u8) -> Vec<FuPart> {
        let tiles = ids(closed);
        let win_id = tiles[closed.iter().position(|&k| k == win).unwrap()];
        let concealed: Vec<u8> = {
            let mut t = tiles.clone();
            t.remove(t.iter().position(|&id| id == win_id).unwrap());
            t
        };
        let result = HandEvaluator::new(concealed, Vec::new()).calc(
            win_id,
            Vec::new(),
            Vec::new(),
            Some(Conditions {
                tsumo,
                riichi: true,
                player_wind: Wind::from(seat_wind),
                round_wind: Wind::East,
                ..Default::default()
            }),
        );
        assert!(result.is_win);
        let parts = fu_parts(&FuHand {
            closed: &tiles,
            melds: &[],
            winning_tile: win_id,
            tsumo,
            round_wind: 0,
            seat_wind,
            yaku: &result.yaku,
            fu: result.fu,
            double_wind_4fu: true,
        })
        .expect("a breakdown");
        assert_eq!(parts.iter().map(|p| p.fu).sum::<u32>(), result.fu);
        parts
    }

    fn kinds(parts: &[FuPart]) -> Vec<&'static str> {
        parts.iter().map(|p| p.kind).collect()
    }

    #[test]
    fn closed_ron_with_a_kanchan_and_a_terminal_triplet() {
        // 123m 4(5)6p 999m 789s 55s: a closed ron on the 5p kanchan with a concealed terminal triplet.
        let parts = check(
            &[0, 1, 2, 12, 13, 14, 8, 8, 8, 24, 25, 26, 22, 22],
            13,
            false,
            1,
        );
        assert_eq!(
            parts.iter().find(|p| p.kind == "closedTriplet").unwrap().fu,
            8
        );
        assert!(kinds(&parts).contains(&"kanchan"));
        assert!(kinds(&parts).contains(&"menzenRon"));
    }

    #[test]
    fn pinfu_tsumo_is_twenty() {
        // 234m 345p 678s 234s 55p, drawn 2m on the 34m two-sided wait.
        let parts = check(
            &[1, 2, 3, 11, 12, 13, 23, 24, 25, 19, 20, 21, 13, 13],
            1,
            true,
            1,
        );
        assert_eq!(kinds(&parts), vec!["pinfuTsumo"]);
    }

    #[test]
    fn dragon_pair_tanki_tsumo_rounds_up() {
        // 123m 456p 789s EEE 77z as the south seat: concealed honour triplet 8, dragon pair 2, single wait 2,
        // tsumo 2: 34 rounds up to 40.
        let parts = check(
            &[0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 33, 33],
            33,
            true,
            1,
        );
        assert_eq!(
            parts.iter().find(|p| p.kind == "closedTriplet").unwrap().fu,
            8
        );
        assert_eq!(parts.iter().find(|p| p.kind == "pair").unwrap().fu, 2);
        assert_eq!(parts.last().unwrap().kind, "roundUp");
    }

    #[test]
    fn chiitoitsu_is_a_single_part() {
        let parts = check(
            &[0, 0, 4, 4, 9, 9, 13, 13, 20, 20, 27, 27, 33, 33],
            33,
            false,
            1,
        );
        assert_eq!(kinds(&parts), vec!["chiitoitsu"]);
    }

    #[test]
    fn double_wind_pair_respects_double_wind_4fu_flag() {
        // 234m 222p 6(7)8s 234s EE, tsumo on 7s kanchan as East in East round:
        // base 20 + closed simple triplet 4 + kanchan 2 + tsumo 2 = 28.
        // With double_wind_4fu=true:  +4 pair = 32 -> rounds up to 40 fu.
        // With double_wind_4fu=false: +2 pair = 30 -> exact 30 fu.
        let kinds34 = [1u8, 2, 3, 10, 10, 10, 23, 24, 25, 19, 20, 21, 27, 27];
        let mut used = [0u8; 34];
        let closed: Vec<u8> = kinds34
            .iter()
            .map(|&k| {
                let id = k * 4 + used[k as usize];
                used[k as usize] += 1;
                id
            })
            .collect();
        let win_id = *closed.iter().find(|&&id| id / 4 == 24).unwrap();
        let yaku_ids = [yaku::ID_TSUMO];

        let parts_4 = fu_parts(&FuHand {
            closed: &closed,
            melds: &[],
            winning_tile: win_id,
            tsumo: true,
            round_wind: 0,
            seat_wind: 0,
            yaku: &yaku_ids,
            fu: 40,
            double_wind_4fu: true,
        })
        .expect("40 fu with double_wind_4fu=true");
        assert_eq!(parts_4.iter().find(|p| p.kind == "pair").unwrap().fu, 4);
        assert_eq!(parts_4.iter().map(|p| p.fu).sum::<u32>(), 40);

        let parts_2 = fu_parts(&FuHand {
            closed: &closed,
            melds: &[],
            winning_tile: win_id,
            tsumo: true,
            round_wind: 0,
            seat_wind: 0,
            yaku: &yaku_ids,
            fu: 30,
            double_wind_4fu: false,
        })
        .expect("30 fu with double_wind_4fu=false");
        assert_eq!(parts_2.iter().find(|p| p.kind == "pair").unwrap().fu, 2);
        assert_eq!(parts_2.iter().map(|p| p.fu).sum::<u32>(), 30);
    }
}
