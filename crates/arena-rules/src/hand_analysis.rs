use crate::{
    analysis::{AnalysisInput, AnalysisResult},
    hand,
    notation::MeldKind,
    profiles::Mode,
};
use arena_lut::{
    rule::GameRule,
    types::{Meld, MeldType},
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HandMeld {
    pub kind: MeldKind,
    pub tile_ids: Vec<u8>,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnalyzeRequest {
    pub mode: Mode,
    pub tiles: Vec<u8>,
    pub melds: Vec<HandMeld>,
    pub visible_tiles: Vec<u8>,
}
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct ScoreConditions {
    pub tsumo: bool,
    pub riichi: bool,
    pub double_riichi: bool,
    pub ippatsu: bool,
    pub haitei: bool,
    pub houtei: bool,
    pub rinshan: bool,
    pub chankan: bool,
    pub tsumo_first_turn: bool,
    pub player_wind: u8,
    pub round_wind: u8,
    pub honba: u32,
    pub kita_count: u8,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ScoreRequest {
    pub mode: Mode,
    pub tiles: Vec<u8>,
    pub melds: Vec<HandMeld>,
    pub win_tile: u8,
    pub indicators: Vec<u8>,
    pub ura_indicators: Vec<u8>,
    #[serde(default)]
    pub conditions: Option<ScoreConditions>,
}
#[derive(Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HandScore {
    pub is_win: bool,
    pub yakuman: bool,
    pub han: u32,
    pub fu: u32,
    pub ron_agari: u32,
    pub tsumo_agari_oya: u32,
    pub tsumo_agari_ko: u32,
    pub yaku_ids: Vec<u32>,
}

/// Certify closed standard-hand decompositions equivalent to an already-native
/// score for iipeiko (13), pinfu (14), and the exact native fu.
///
/// Bits 0..=26 identify starts of duplicate sequences in at least one matching
/// decomposition. `Some(0)` certifies pinfu without iipeiko. This is not evidence
/// that a template was already present in the original thirteen tiles; callers
/// must check that separately. Other structural yaku are outside this
/// certificate's scope and must be excluded by the caller.
///
/// Invalid/open/special-family requests and non-winning scores return `None`.
/// No scoring is rerun, no weaker display-fu fallback is accepted, and an error
/// from `charge` propagates without publishing a partial certificate. Enumeration
/// itself, each returned division, and each checked wait all consume a charge.
pub fn native_structural_yaku_certificate<E>(
    request: &ScoreRequest,
    score: &HandScore,
    charge: impl FnMut() -> Result<(), E>,
) -> Result<Option<u32>, E> {
    if !score.yaku_ids.iter().any(|id| matches!(*id, 13 | 14)) {
        return Ok(None);
    }
    let Some((closed, conditions)) = validated_native_structural_input(request, score) else {
        return Ok(None);
    };
    crate::fu::native_structural_certificate_mask(
        &crate::fu::FuHand {
            closed: &closed,
            melds: &[],
            winning_tile: request.win_tile,
            tsumo: conditions.tsumo,
            round_wind: conditions.round_wind,
            seat_wind: conditions.player_wind,
            yaku: &score.yaku_ids,
            fu: score.fu,
            double_wind_4fu: true,
        },
        charge,
    )
}

// Validation/copying only: deliberately no native score or division invocation.
fn validated_native_structural_input(
    request: &ScoreRequest,
    score: &HandScore,
) -> Option<([u8; 14], ScoreConditions)> {
    use arena_lut::yaku;

    if !request.melds.is_empty()
        || !score.is_win
        || score.yakuman
        || score.han == 0
        || score.fu == 0
        || !score
            .yaku_ids
            .iter()
            .any(|&id| id == yaku::ID_IPEIKO || id == yaku::ID_PINFU || id == 17)
        || score
            .yaku_ids
            .iter()
            .any(|&id| id == yaku::ID_CHITOITSU || id == yaku::ID_RYANPEIKO || id >= 35)
    {
        return None;
    }
    let Ok(mut seen) = validate(request.mode, &request.tiles, &request.melds) else {
        return None;
    };
    let mut closed = [0u8; 14];
    closed[..request.tiles.len()].copy_from_slice(&request.tiles);
    if request.tiles.len() == 14 {
        if !request.tiles.contains(&request.win_tile) {
            return None;
        }
    } else {
        if check_tiles(request.mode, &mut seen, &[request.win_tile]).is_err() {
            return None;
        }
        closed[13] = request.win_tile;
    }
    if request.indicators.len() > 5
        || request.ura_indicators.len() > 5
        || check_tiles(request.mode, &mut seen, &request.indicators).is_err()
        || check_tiles(request.mode, &mut seen, &request.ura_indicators).is_err()
    {
        return None;
    }
    let conditions = request.conditions.clone().unwrap_or_default();
    if conditions.player_wind > 3
        || conditions.round_wind > 3
        || conditions.honba > 10000
        || conditions.kita_count > 4
        || (request.mode == Mode::Yonma && conditions.kita_count > 0)
    {
        return None;
    }
    Some((closed, conditions))
}

/// A compact immutable capture of an existing native score, not a certificate.
/// Capturing this value performs no scoring, division enumeration, or role proof.
/// Physical tiles are sorted so repeated identical native inputs share a cache key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct NativeStructuralBasis {
    tiles: [u8; 14],
    win_tile: u8,
    is_sanma: bool,
    tsumo: bool,
    player_wind: u8,
    round_wind: u8,
    native_han: u32,
    native_fu: u32,
    native_yaku_mask: u64,
}

/// Capture a valid closed fourteen-tile request and its already-native score.
/// This must not be mistaken for proof: native decomposition work is deferred
/// until `certify_native_structural_basis` is explicitly called and charged.
pub fn native_structural_basis(
    request: &ScoreRequest,
    score: &HandScore,
) -> Option<NativeStructuralBasis> {
    if request.tiles.len() != 14 {
        return None;
    }
    let (mut tiles, conditions) = validated_native_structural_input(request, score)?;
    tiles.sort_unstable();
    let native_yaku_mask = score
        .yaku_ids
        .iter()
        .try_fold(0u64, |mask, &id| Some(mask | 1u64.checked_shl(id)?))?;
    Some(NativeStructuralBasis {
        tiles,
        win_tile: request.win_tile,
        is_sanma: request.mode == Mode::Sanma,
        tsumo: conditions.tsumo,
        player_wind: conditions.player_wind,
        round_wind: conditions.round_wind,
        native_han: score.han,
        native_fu: score.fu,
        native_yaku_mask,
    })
}

/// Perform the deferred, fully charged proof for an immutable native capture.
/// Reconstructing certificate input does not call the scoring engine again.
pub fn certify_native_structural_basis<E>(
    basis: &NativeStructuralBasis,
    charge: impl FnMut() -> Result<(), E>,
) -> Result<Option<u32>, E> {
    let request = ScoreRequest {
        mode: if basis.is_sanma {
            Mode::Sanma
        } else {
            Mode::Yonma
        },
        tiles: basis.tiles.to_vec(),
        melds: vec![],
        win_tile: basis.win_tile,
        indicators: vec![],
        ura_indicators: vec![],
        conditions: Some(ScoreConditions {
            tsumo: basis.tsumo,
            player_wind: basis.player_wind,
            round_wind: basis.round_wind,
            ..Default::default()
        }),
    };
    let score = HandScore {
        is_win: true,
        yakuman: false,
        han: basis.native_han,
        fu: basis.native_fu,
        ron_agari: 0,
        tsumo_agari_oya: 0,
        tsumo_agari_ko: 0,
        yaku_ids: (0..64)
            .filter(|id| basis.native_yaku_mask & (1u64 << id) != 0)
            .collect(),
    };
    native_structural_yaku_certificate(&request, &score, charge)
}

/// A bounded sufficient proof of the iipeiko sequence's identity.
///
/// A trusted native iipeiko score necessarily uses one doubled sequence from
/// this validated inventory. If only one legal sequence start has two copies
/// of every kind, that start must be the native scoring interpretation's
/// iipeiko, without replaying divisions or fu. Multiple inventory candidates
/// are unknown, not permission to select one. Root ownership remains a
/// separate caller check.
///
/// This makes no native query. Each of the 21 legal sequence starts consumes
/// one caller-provided operation charge, and errors discard partial evidence.
pub fn unique_native_iipeiko_template<E>(
    basis: &NativeStructuralBasis,
    mut charge: impl FnMut() -> Result<(), E>,
) -> Result<Option<u32>, E> {
    if basis.native_yaku_mask & (1u64 << arena_lut::yaku::ID_IPEIKO) == 0 {
        return Ok(None);
    }
    let mut counts = [0u8; 34];
    for tile in basis.tiles {
        counts[(tile / 4) as usize] += 1;
    }
    let mut candidates = 0u32;
    for suit in 0..3 {
        for rank in 0..7 {
            charge()?;
            let start = suit * 9 + rank;
            if counts[start] >= 2 && counts[start + 1] >= 2 && counts[start + 2] >= 2 {
                candidates |= 1u32 << start;
            }
        }
    }
    Ok((candidates.count_ones() == 1).then_some(candidates))
}

/// A unique necessary three-suit sequence template in the same native terminal.
/// This scalar sufficient proof is not a new score/decomposition query.
pub fn unique_native_sanshoku_template<E>(
    basis: &NativeStructuralBasis,
    mut charge: impl FnMut() -> Result<(), E>,
) -> Result<Option<u32>, E> {
    if basis.native_yaku_mask & (1 << 17) == 0 {
        return Ok(None);
    }
    let mut counts = [0u8; 34];
    for tile in basis.tiles {
        counts[(tile / 4) as usize] += 1;
    }
    let mut candidates = 0u32;
    for rank in 0..7 {
        charge()?;
        if (0..3).all(|suit| (0..3).all(|offset| counts[suit * 9 + rank + offset] >= 1)) {
            candidates |= 1 << rank;
        }
    }
    Ok((candidates.count_ones() == 1).then_some(candidates))
}

/// Priority-only point value at a fixed, already-native fu, with no honba.
///
/// This uses the official nonlinear payment calculation, not a proportional
/// han discount. It is not an exact counterfactual hand score and never mutates
/// an actual `HandScore`. Zero retained han has zero priority value.
pub fn fixed_fu_priority_points(
    han: u32,
    fu: u32,
    dealer: bool,
    tsumo: bool,
    num_players: u8,
) -> Option<u32> {
    if !matches!(num_players, 3 | 4)
        || !(fu == 25 || (20..=250).contains(&fu) && fu.is_multiple_of(10))
    {
        return None;
    }
    let han = u8::try_from(han).ok()?;
    if han == 0 {
        return Some(0);
    }
    Some(arena_lut::score::calculate_score(han, fu as u8, dealer, tsumo, 0, num_players).total)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WaitShape {
    pub ryanmen: bool,
    pub closed_edge: bool,
    pub shanpon: bool,
    pub tanki: bool,
}

pub fn wait_shape(
    hand: &crate::notation::TileHand,
    win: crate::notation::Face,
) -> Result<WaitShape, &'static str> {
    use arena_lut::{
        agari::{Mentsu, find_divisions, is_chiitoitsu},
        types::Hand,
    };
    if hand.drawn().is_some() || hand.post_call() {
        return Err("wait shape requires a pre-win hand");
    }
    let drawn = hand.draw(win)?;
    let input = drawn.physical_input(&[])?;
    validate(input.mode, &input.tiles, &input.melds)?;
    let mut counts = Hand::new(None);
    for t in drawn.tiles() {
        counts.add(t.kind());
    }
    let kind = win.kind();
    let mut shape = WaitShape {
        tanki: drawn.melds().is_empty() && is_chiitoitsu(&counts),
        ..Default::default()
    };
    for division in find_divisions(&counts) {
        shape.tanki |= division.head == kind;
        for group in division.body {
            match group {
                Mentsu::Koutsu(k) => shape.shanpon |= k == kind,
                Mentsu::Shuntsu(k) if (k..=k + 2).contains(&kind) => {
                    if kind == k + 1 || k % 9 == 0 && kind == k + 2 || k % 9 == 6 && kind == k {
                        shape.closed_edge = true;
                    } else {
                        shape.ryanmen = true;
                    }
                }
                _ => (),
            }
        }
    }
    Ok(shape)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum HandFamily {
    Standard,
    SevenPairs,
    Orphans,
}

pub fn completed_hand_families(
    hand: &crate::notation::TileHand,
) -> Result<Vec<HandFamily>, &'static str> {
    use arena_lut::{
        agari::{find_divisions, is_chiitoitsu, is_kokushi},
        types::Hand,
    };
    if hand.drawn().is_none() || hand.tiles().len() + 3 * hand.melds().len() != 14 {
        return Err("completed family requires a drawn fourteen-tile hand");
    }
    let input = hand.physical_input(&[])?;
    validate(input.mode, &input.tiles, &input.melds)?;
    let mut counts = Hand::new(None);
    for tile in hand.tiles() {
        counts.add(tile.kind());
    }
    let mut result = vec![];
    if find_divisions(&counts)
        .iter()
        .any(|d| d.body.len() + hand.melds().len() == 4)
    {
        result.push(HandFamily::Standard);
    }
    if hand.melds().is_empty() {
        if is_chiitoitsu(&counts) {
            result.push(HandFamily::SevenPairs);
        }
        if is_kokushi(&counts) {
            result.push(HandFamily::Orphans);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod family_tests {
    use super::*;
    use crate::notation::TileHand;
    #[test]
    fn completed_families_preserve_overlapping_engine_shapes_without_inventing_progress() {
        let both = TileHand::decode(Mode::Yonma, "m1122334455667m7").unwrap();
        assert_eq!(
            completed_hand_families(&both).unwrap(),
            vec![HandFamily::Standard, HandFamily::SevenPairs]
        );
        let orphan = TileHand::decode(Mode::Sanma, "m19p19s19z1234567m1").unwrap();
        assert_eq!(
            completed_hand_families(&orphan).unwrap(),
            vec![HandFamily::Orphans]
        );
        let open = TileHand::decode(Mode::Yonma, "m456p123s78z11s9,m123-").unwrap();
        assert_eq!(
            completed_hand_families(&open).unwrap(),
            vec![HandFamily::Standard]
        );
        let incomplete = TileHand::decode(Mode::Yonma, "m1122334455667").unwrap();
        assert!(completed_hand_families(&incomplete).is_err());
    }
}
fn check_tiles(mode: Mode, seen: &mut [bool; 136], tiles: &[u8]) -> Result<(), &'static str> {
    for &tile in tiles {
        if !mode.allows_physical(tile) || seen[tile as usize] {
            return Err("invalid or repeated physical tile");
        }
        seen[tile as usize] = true;
    }
    Ok(())
}
fn validate(mode: Mode, tiles: &[u8], melds: &[HandMeld]) -> Result<[bool; 136], &'static str> {
    if melds.len() > 4 || ![13, 14].contains(&(tiles.len() + melds.len() * 3)) {
        return Err("invalid hand size");
    }
    let mut seen = [false; 136];
    check_tiles(mode, &mut seen, tiles)?;
    for meld in melds {
        check_tiles(mode, &mut seen, &meld.tile_ids)?;
        let count = if matches!(meld.kind, MeldKind::Chi | MeldKind::Pon) {
            3
        } else {
            4
        };
        if meld.tile_ids.len() != count {
            return Err("invalid meld size");
        }
        let mut kinds = meld.tile_ids.iter().map(|t| t / 4).collect::<Vec<_>>();
        kinds.sort();
        if meld.kind == MeldKind::Chi {
            if mode == Mode::Sanma
                || kinds[0] >= 27
                || kinds[0] / 9 != kinds[2] / 9
                || kinds[1] != kinds[0] + 1
                || kinds[2] != kinds[0] + 2
            {
                return Err("invalid sequence meld");
            }
        } else if kinds.iter().any(|k| *k != kinds[0]) {
            return Err("invalid triplet meld");
        }
    }
    Ok(seen)
}
pub fn analyze_hand(request: &AnalyzeRequest) -> Result<AnalysisResult, &'static str> {
    let mut seen = validate(request.mode, &request.tiles, &request.melds)?;
    check_tiles(request.mode, &mut seen, &request.visible_tiles)?;
    crate::analysis::analyze(&AnalysisInput {
        mode: request.mode.as_str().to_owned(),
        tiles: request.tiles.clone(),
        meld_tiles: request
            .melds
            .iter()
            .flat_map(|m| m.tile_ids.iter().copied())
            .collect(),
        visible_tiles: request.visible_tiles.clone(),
    })
}
pub fn score_hand(request: &ScoreRequest) -> Result<HandScore, &'static str> {
    score_hand_with_rule(request, GameRule::default_tenhou())
}

pub fn score_wait(
    mode: Mode,
    tiles: &[u8],
    melds: &[HandMeld],
    wait_kind: u8,
    indicators: &[u8],
    conditions: &ScoreConditions,
) -> Result<HandScore, &'static str> {
    if tiles.len() + melds.len() * 3 != 13 || wait_kind >= 34 {
        return Err("invalid wait score request");
    }
    let mut seen = validate(mode, tiles, melds)?;
    check_tiles(mode, &mut seen, indicators)?;
    let win_tile = (1..4)
        .chain(0..1)
        .map(|o| wait_kind * 4 + o)
        .find(|&t| mode.allows_physical(t) && !seen[t as usize])
        .ok_or("invalid or exhausted wait tile")?;
    score_checked_with_rule(
        mode,
        tiles,
        melds,
        win_tile,
        indicators,
        &[],
        conditions,
        GameRule::default_tenhou(),
    )
}

pub(crate) fn score_hand_with_rule(
    request: &ScoreRequest,
    rule: GameRule,
) -> Result<HandScore, &'static str> {
    let mut seen = validate(request.mode, &request.tiles, &request.melds)?;
    if request.tiles.len() + request.melds.len() * 3 == 14 {
        if !request.tiles.contains(&request.win_tile) {
            return Err("winning tile absent from hand");
        }
    } else {
        check_tiles(request.mode, &mut seen, &[request.win_tile])?;
    }
    check_tiles(request.mode, &mut seen, &request.indicators)?;
    check_tiles(request.mode, &mut seen, &request.ura_indicators)?;
    let c = request.conditions.clone().unwrap_or_default();
    score_checked_with_rule(
        request.mode,
        &request.tiles,
        &request.melds,
        request.win_tile,
        &request.indicators,
        &request.ura_indicators,
        &c,
        rule,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "keep the validated scoring boundary compatible with explicit rule and ura inputs"
)]
pub(crate) fn score_checked_with_rule(
    mode: Mode,
    tiles: &[u8],
    melds: &[HandMeld],
    win_tile: u8,
    indicators: &[u8],
    ura_indicators: &[u8],
    c: &ScoreConditions,
    rule: GameRule,
) -> Result<HandScore, &'static str> {
    if indicators.len() > 5 || ura_indicators.len() > 5 {
        return Err("too many indicators");
    }
    if c.player_wind > 3
        || c.round_wind > 3
        || c.honba > 10000
        || c.kita_count > 4
        || (mode == Mode::Yonma && c.kita_count > 0)
    {
        return Err("invalid score conditions");
    }
    let conditions = hand::ConditionsInput {
        tsumo: c.tsumo,
        riichi: c.riichi,
        double_riichi: c.double_riichi,
        ippatsu: c.ippatsu,
        haitei: c.haitei,
        houtei: c.houtei,
        rinshan: c.rinshan,
        chankan: c.chankan,
        tsumo_first_turn: c.tsumo_first_turn,
        player_wind: c.player_wind,
        round_wind: c.round_wind,
        honba: c.honba,
        kita_count: c.kita_count,
        is_sanma: mode == Mode::Sanma,
        is_kokushi_musou_13machi_double: rule.is_kokushi_musou_13machi_double,
        is_suuankou_tanki_double: rule.is_suuankou_tanki_double,
        is_junsei_chuurenpoutou_double: rule.is_junsei_chuurenpoutou_double,
        is_daisuushii_double: rule.is_daisuushii_double,
    };
    let melds = melds
        .iter()
        .map(|m| {
            let kind = match m.kind {
                MeldKind::Chi => MeldType::Chi,
                MeldKind::Pon => MeldType::Pon,
                MeldKind::KanOpen => MeldType::Daiminkan,
                MeldKind::KanClosed => MeldType::Ankan,
                MeldKind::KanAdded => MeldType::Kakan,
            };
            Meld::new(kind, m.tile_ids.clone(), kind != MeldType::Ankan, -1, None)
        })
        .collect();
    let ura = if c.riichi || c.double_riichi {
        ura_indicators.to_vec()
    } else {
        vec![]
    };
    let result = hand::calc_score_native_with_rule(
        tiles.to_vec(),
        melds,
        win_tile,
        indicators.to_vec(),
        ura,
        &conditions,
        rule,
    );
    Ok(HandScore {
        is_win: result.is_win,
        yakuman: result.yakuman,
        han: result.han,
        fu: result.fu,
        ron_agari: result.ron_agari,
        tsumo_agari_oya: result.tsumo_agari_oya,
        tsumo_agari_ko: result.tsumo_agari_ko,
        yaku_ids: result.yaku,
    })
}

#[cfg(test)]
mod native_certificate_tests {
    use super::*;
    use crate::notation::TileHand;
    use arena_lut::yaku;

    fn request(notation: &str, tsumo: bool) -> ScoreRequest {
        let hand = TileHand::decode(Mode::Yonma, notation).unwrap();
        let input = hand.physical_input(&[]).unwrap();
        let win_kind = hand.drawn().unwrap().kind();
        let win_tile = *input.tiles.iter().find(|&&id| id / 4 == win_kind).unwrap();
        ScoreRequest {
            mode: input.mode,
            tiles: input.tiles,
            melds: input.melds,
            win_tile,
            indicators: vec![],
            ura_indicators: vec![],
            conditions: Some(ScoreConditions {
                tsumo,
                riichi: true,
                player_wind: 1,
                ..Default::default()
            }),
        }
    }

    fn certificate(request: &ScoreRequest, score: &HandScore) -> Option<u32> {
        native_structural_yaku_certificate(request, score, || Ok::<_, ()>(())).unwrap()
    }

    #[test]
    fn native_basis_defers_proof_and_preserves_the_exact_certificate() {
        for notation in ["m112233p456s5578s9", "m234p34555s23467s8"] {
            let input = request(notation, true);
            let score = score_hand(&input).unwrap();
            let basis = native_structural_basis(&input, &score).unwrap();
            assert_eq!(
                certify_native_structural_basis(&basis, || Ok::<_, ()>(())),
                Ok(certificate(&input, &score))
            );
            assert_eq!(
                certify_native_structural_basis(&basis, || Err("deferred budget")),
                Err("deferred budget")
            );
            let mut permuted = input.clone();
            permuted.tiles.reverse();
            assert_eq!(native_structural_basis(&permuted, &score), Some(basis));
            let mut cache = std::collections::BTreeMap::new();
            cache.insert(basis, true);
            assert_eq!(cache.get(&basis), Some(&true));

            // Capture validates and copies only: wrong fu still captures, and
            // its mismatch is discovered only by the explicitly paid proof.
            let mut wrong_fu = score_hand(&input).unwrap();
            wrong_fu.fu += 10;
            let basis = native_structural_basis(&input, &wrong_fu).unwrap();
            assert_eq!(
                certify_native_structural_basis(&basis, || Ok::<_, ()>(())),
                Ok(None)
            );
        }
    }

    #[test]
    fn native_basis_only_captures_valid_closed_fourteen_tile_inputs() {
        let input = request("m112233p456s5578s9", false);
        let score = score_hand(&input).unwrap();
        let mut thirteen = input.clone();
        thirteen.tiles.retain(|&tile| tile != thirteen.win_tile);
        assert!(native_structural_basis(&thirteen, &score).is_none());
        let mut invalid = input.clone();
        invalid.tiles[0] = 255;
        assert!(native_structural_basis(&invalid, &score).is_none());
        let open = request("m456p123s78z11s9,m123-", false);
        assert!(native_structural_basis(&open, &score).is_none());
    }

    #[test]
    fn unique_sanshoku_template_is_bound_and_operation_bounded() {
        let input = request("m12345p123s123z22m6", true);
        let score = score_hand(&input).unwrap();
        assert!(score.yaku_ids.contains(&17));
        let basis = native_structural_basis(&input, &score).unwrap();
        let mut operations = 0;
        assert_eq!(
            unique_native_sanshoku_template(&basis, || {
                operations += 1;
                Ok::<_, ()>(())
            }),
            Ok(Some(1))
        );
        assert_eq!(operations, 7);
        assert_eq!(
            unique_native_sanshoku_template(&basis, || Err("stop")),
            Err("stop")
        );
        let mut absent = basis;
        absent.native_yaku_mask &= !(1 << 17);
        assert_eq!(
            unique_native_sanshoku_template(&absent, || Err("no scan")),
            Ok(None)
        );
        // A deliberately synthetic positive label on physically valid inventory
        // must never let two possible patterns choose the favorable root role.
        let mut ambiguous = basis;
        ambiguous.tiles = [0, 4, 8, 12, 36, 40, 44, 48, 72, 76, 80, 84, 108, 109];
        assert_eq!(
            unique_native_sanshoku_template(&ambiguous, || Ok::<_, ()>(())),
            Ok(None)
        );
    }

    #[test]
    fn unique_native_template_requires_one_candidate_and_charges_all_21_starts() {
        for (notation, mask) in [("m112233p456s5578s9", 1), ("m456p55789s77889s9", 1 << 24)] {
            let input = request(notation, false);
            let score = score_hand(&input).unwrap();
            let basis = native_structural_basis(&input, &score).unwrap();
            let mut charges = 0;
            assert_eq!(
                unique_native_iipeiko_template(&basis, || {
                    charges += 1;
                    Ok::<_, ()>(())
                }),
                Ok(Some(mask))
            );
            assert_eq!(charges, 21);
        }
    }

    #[test]
    fn unique_native_template_rejects_cross_suit_and_overlapping_ambiguity() {
        for notation in ["m112233p445566s7s7", "m11223344p123s55s5"] {
            let input = request(notation, false);
            let mut score = score_hand(&input).unwrap();
            // The cross-suit inventory normally scores ryanpeiko. Supplying a
            // synthetic iipeiko label still must not turn ambiguity into proof.
            score.yaku_ids.retain(|&id| id != yaku::ID_RYANPEIKO);
            if !score.yaku_ids.contains(&yaku::ID_IPEIKO) {
                score.yaku_ids.push(yaku::ID_IPEIKO);
            }
            let basis = native_structural_basis(&input, &score).unwrap();
            assert_eq!(
                unique_native_iipeiko_template(&basis, || Ok::<_, ()>(())),
                Ok(None)
            );
        }
    }

    #[test]
    fn unique_native_template_requires_native_iipeiko_and_valid_physical_capture() {
        let input = request("m234p34555s23467s8", true);
        let score = score_hand(&input).unwrap();
        let mut basis = native_structural_basis(&input, &score).unwrap();
        assert_eq!(
            unique_native_iipeiko_template(&basis, || Err("must not scan")),
            Ok(None)
        );
        basis.native_yaku_mask |= 1 << yaku::ID_IPEIKO;
        assert_eq!(
            unique_native_iipeiko_template(&basis, || Ok::<_, ()>(())),
            Ok(None)
        );

        let mut invalid = request("m112233p456s5578s9", false);
        let score = score_hand(&invalid).unwrap();
        // Five copies of kind zero necessarily reuse one of its four physical
        // IDs. The immutable basis cannot be captured from that invalid input.
        invalid.tiles[..5].copy_from_slice(&[0, 1, 2, 3, 0]);
        assert!(native_structural_basis(&invalid, &score).is_none());
    }

    #[test]
    fn unique_native_template_cancellation_never_returns_partial_evidence() {
        let input = request("m112233p456s5578s9", false);
        let score = score_hand(&input).unwrap();
        let basis = native_structural_basis(&input, &score).unwrap();
        for allowed in 0..21 {
            let mut charges = 0;
            assert_eq!(
                unique_native_iipeiko_template(&basis, || {
                    charges += 1;
                    if charges > allowed {
                        Err("budget")
                    } else {
                        Ok(())
                    }
                }),
                Err("budget")
            );
            assert_eq!(charges, allowed + 1);
        }
    }

    #[test]
    fn strict_native_certificate_reports_duplicate_template_in_both_win_input_forms() {
        let mut input = request("m112233p456s5578s9", false);
        let score = score_hand(&input).unwrap();
        assert!(score.yaku_ids.contains(&yaku::ID_IPEIKO));
        assert!(score.yaku_ids.contains(&yaku::ID_PINFU));
        assert_eq!(score.fu, 30);
        assert_eq!(certificate(&input, &score), Some(1 << 0));
        input.tiles.retain(|&id| id != input.win_tile);
        assert_eq!(input.tiles.len(), 13);
        assert_eq!(score_hand(&input).unwrap(), score);
        assert_eq!(certificate(&input, &score), Some(1 << 0));
    }

    #[test]
    fn strict_native_certificate_keeps_the_suit_and_supports_sanma() {
        let input = request("m456p55789s77889s9", false);
        let score = score_hand(&input).unwrap();
        assert!(score.yaku_ids.contains(&yaku::ID_IPEIKO));
        assert!(score.yaku_ids.contains(&yaku::ID_PINFU));
        assert_eq!(certificate(&input, &score), Some(1 << 24));

        let mut input = request("p123456s77889z22s9", false);
        input.mode = Mode::Sanma;
        let score = score_hand(&input).unwrap();
        assert!(score.yaku_ids.contains(&yaku::ID_IPEIKO));
        assert_eq!(certificate(&input, &score), Some(1 << 24));
    }

    #[test]
    fn strict_native_certificate_preserves_pinfu_tsumo_and_non_pinfu_fu() {
        let input = request("m234p34555s23467s8", true);
        let score = score_hand(&input).unwrap();
        assert!(score.yaku_ids.contains(&yaku::ID_PINFU));
        assert!(!score.yaku_ids.contains(&yaku::ID_IPEIKO));
        assert_eq!(score.fu, 20);
        assert_eq!(certificate(&input, &score), Some(0));

        // An honor pair and a tanki win retain iipeiko but not pinfu.
        let input = request("m112233p456s789z5z5", false);
        let score = score_hand(&input).unwrap();
        assert!(score.yaku_ids.contains(&yaku::ID_IPEIKO));
        assert!(!score.yaku_ids.contains(&yaku::ID_PINFU));
        assert_eq!(score.fu, 40);
        assert_eq!(certificate(&input, &score), Some(1 << 0));
    }

    #[test]
    fn strict_native_certificate_never_uses_the_display_fu_fallback() {
        let input = request("m234p34555s23467s8", false);
        let mut score = score_hand(&input).unwrap();
        assert_eq!(certificate(&input, &score), Some(0));
        // Same pinfu and same fu, but no identical run: display-only fu_parts
        // allows this weaker fallback, whereas the native certificate must not.
        score.yaku_ids.push(yaku::ID_IPEIKO);
        assert!(
            crate::fu::fu_parts(&crate::fu::FuHand {
                closed: &input.tiles,
                melds: &[],
                winning_tile: input.win_tile,
                tsumo: false,
                round_wind: 0,
                seat_wind: 1,
                yaku: &score.yaku_ids,
                fu: score.fu,
                double_wind_4fu: true,
            })
            .is_some()
        );
        assert_eq!(certificate(&input, &score), None);
    }

    #[test]
    fn strict_native_certificate_rejects_wrong_fu_pinfu_and_ryanpeiko() {
        let input = request("m112233p456s5578s9", false);
        let mut score = score_hand(&input).unwrap();
        score.fu = 40;
        assert_eq!(certificate(&input, &score), None);
        score.fu = 30;
        score.yaku_ids.retain(|&id| id != yaku::ID_PINFU);
        assert_eq!(certificate(&input, &score), None);

        let input = request("m112233p445566s7s7", false);
        let mut score = score_hand(&input).unwrap();
        assert!(score.yaku_ids.contains(&yaku::ID_RYANPEIKO));
        score.yaku_ids.retain(|&id| id != yaku::ID_RYANPEIKO);
        score.yaku_ids.push(yaku::ID_IPEIKO);
        assert_eq!(certificate(&input, &score), None);
    }

    #[test]
    fn strict_native_certificate_rejects_invalid_open_and_unscored_inputs() {
        let input = request("m112233p456s5578s9", false);
        let score = score_hand(&input).unwrap();
        for bad in [
            {
                let mut r = input.clone();
                r.tiles[0] = 255;
                r
            },
            {
                let mut r = input.clone();
                r.tiles[0] = r.tiles[1];
                r
            },
            {
                let mut r = input.clone();
                r.win_tile = 135;
                r
            },
            {
                let mut r = input.clone();
                r.conditions.as_mut().unwrap().player_wind = 4;
                r
            },
            {
                let mut r = input.clone();
                r.indicators.push(r.tiles[0]);
                r
            },
            {
                let mut r = input.clone();
                r.mode = Mode::Sanma;
                r
            },
            request("m456p123s78z11s9,m123-", false),
            request("p456s12378z22s9,m1111", false),
        ] {
            assert_eq!(
                native_structural_yaku_certificate(&bad, &score, || Err("must not enumerate")),
                Ok(None)
            );
        }
        let mut bad_score = score_hand(&input).unwrap();
        bad_score.is_win = false;
        assert_eq!(certificate(&input, &bad_score), None);
        bad_score.is_win = true;
        bad_score.yakuman = true;
        assert_eq!(certificate(&input, &bad_score), None);
    }

    #[test]
    fn strict_native_certificate_charges_before_enumeration_and_each_division_wait() {
        let input = request("m112233p456s5578s9", false);
        let score = score_hand(&input).unwrap();
        for allowed in 0..3 {
            let mut charges = 0;
            let result = native_structural_yaku_certificate(&input, &score, || {
                charges += 1;
                if charges > allowed {
                    Err("budget")
                } else {
                    Ok(())
                }
            });
            assert_eq!(result, Err("budget"));
            assert_eq!(charges, allowed + 1);
        }
        let mut charges = 0;
        assert_eq!(
            native_structural_yaku_certificate(&input, &score, || {
                charges += 1;
                Ok::<_, ()>(())
            }),
            Ok(Some(1))
        );
        assert!(charges >= 3);
    }

    #[test]
    fn strict_native_certificate_does_not_publish_partial_evidence_on_budget_abort() {
        // The winning 1m fits either duplicate 123m sequence. Abort only after
        // the first matching wait has already supplied a valid certificate.
        let input = request("m12233p456s55789m1", false);
        let score = score_hand(&input).unwrap();
        assert_eq!(certificate(&input, &score), Some(1));
        let mut charges = 0;
        assert_eq!(
            native_structural_yaku_certificate(&input, &score, || {
                charges += 1;
                if charges == 4 { Err("budget") } else { Ok(()) }
            }),
            Err("budget")
        );
        assert_eq!(charges, 4);
    }

    #[test]
    fn fixed_native_fu_priority_obeys_nonlinear_limits_and_player_payments() {
        assert_eq!(fixed_fu_priority_points(3, 40, false, false, 4), Some(5200));
        assert_eq!(fixed_fu_priority_points(4, 40, false, false, 4), Some(8000));
        assert_eq!(fixed_fu_priority_points(5, 40, false, false, 4), Some(8000));
        assert_eq!(
            fixed_fu_priority_points(6, 40, false, false, 4),
            Some(12000)
        );
        assert_eq!(fixed_fu_priority_points(5, 40, true, true, 4), Some(12000));
        assert_eq!(fixed_fu_priority_points(5, 40, true, true, 3), Some(8000));
        assert_eq!(fixed_fu_priority_points(5, 40, false, true, 3), Some(6000));
        assert_eq!(fixed_fu_priority_points(0, 30, false, false, 4), Some(0));
        for (han, fu, players) in [(256, 30, 4), (1, 0, 4), (1, 255, 4), (1, 30, 2), (1, 21, 4)] {
            assert_eq!(
                fixed_fu_priority_points(han, fu, false, false, players),
                None
            );
        }
    }

    #[test]
    fn score_wait_marks_indicators_seen_before_selecting_win_tile() {
        // 123m 456p 789s 555m 2s wait is 2s, wait instead hold 555m (17, 18, 19) + 123p + 456p + 789s + 5m tanki wait?
        // 456m? Use 123p (36,40,44) 456p (48,53,56) 789s (96,100,104) 555m (17,18,19) 6m? No, 55m wait:
        // 123p (36,40,44) 456p (48,53,56) 789s (96,100,104) 34m (8,12) 55m (17,18) waits on 2m/5m;
        // add 19 (third black 5m) via pon/4m6m: 123p 456p 789s 555m 5m is 13 -> hold 123p 456p 222s 555m (17,18,19) 7s -> waits on 7s.
        // For tanki/ryanmen on 5m while holding 17, 18, 19: 123p (36,40,44) 456p (48,53,56) 789s (96,100,104) 555m (17,18,19) + 34m? That's 14.
        // 34m (8,12) + 555m (17,18,19) + 123p (36,40,44) + 789s (96,100,104) + 22p (41,42) = 13 tiles, waiting on 2m, 5m!
        let tiles = vec![8, 12, 17, 18, 19, 36, 40, 44, 96, 100, 104, 41, 42];
        let cond = ScoreConditions {
            riichi: true,
            player_wind: 1,
            ..Default::default()
        };
        // With red 5m (16) consumed as the dora indicator, no physical 5m (kind 4) copy remains.
        assert!(score_wait(Mode::Yonma, &tiles, &[], 4, &[16], &cond).is_err());
        // With an unrelated indicator (z1 = 108), only red 5m (16) remains so scoring succeeds with aka dora.
        let score = score_wait(Mode::Yonma, &tiles, &[], 4, &[108], &cond).unwrap();
        assert!(score.is_win);
        assert!(score.yaku_ids.contains(&yaku::ID_AKADORA));
    }
}
