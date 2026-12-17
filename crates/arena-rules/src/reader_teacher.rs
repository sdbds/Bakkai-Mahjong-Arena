//! Offline ground-truth Mahjong hand/wait/yaku/fu label evaluator built on MahJax LUTs.
use crate::{
    bitpack::{SANMA27_COUNT, SANMA27_TO_TILE34, SANMA29_COUNT, SANMA29_TO_FACE37},
    mahjax_lut::{
        CompactMeld, dora_next_kind_sanma, encode34, fast_score_14_with_double_wind,
        fast_wait_shapes, luts,
    },
    notation::MeldKind,
};
use arena_lut::rule::GameRule;
use serde::{Deserialize, Serialize};

pub const LABEL_SCHEMA: &str = "defense-reader-label-v2";
pub const LABEL_SCHEMA_V3: &str = "defense-reader-label-v3";
pub const LABEL_SCHEMA_SANMA_V1: &str = "defense-reader-sanma-label-v1";
pub const TEACHER_VERSION: &str = "native-reader-v2.4";
pub const TEACHER_VERSION_V3: &str = "native-reader-v3.1";
pub const TEACHER_VERSION_SANMA: &str = "native-reader-sanma-v1.1";
pub const TEACHER_VERSION_SANMA_V12: &str = "native-reader-sanma-v1.2";
/// Seven fu buckets for `han <= 4` wins: 20, 25, 30, 40, 50, 60, 70+
/// (fits in the existing 3-bit `fu_code` with `7` reserved for invalid / `han >= 5`).
pub const FU_BUCKETS: [u8; 7] = [20, 25, 30, 40, 50, 60, 70];

pub fn fu_bucket(fu: u32) -> u8 {
    match fu {
        0..=20 => 0,
        21..=25 => 1,
        26..=30 => 2,
        31..=40 => 3,
        41..=50 => 4,
        51..=60 => 5,
        _ => 6,
    }
}
pub const YAKU_NAMES: [&str; 35] = [
    "riichi",
    "double_riichi",
    "menzen_tsumo",
    "tanyao",
    "pinfu",
    "iipeikou",
    "haku",
    "hatsu",
    "chun",
    "seat_wind",
    "round_wind",
    "sanshoku_doujun",
    "ittsu",
    "chanta",
    "chiitoitsu",
    "toitoi",
    "sanankou",
    "honroutou",
    "sanshoku_doukou",
    "sankantsu",
    "shousangen",
    "honitsu",
    "junchan",
    "ryanpeikou",
    "chinitsu",
    "kokushi_musou",
    "suuankou",
    "daisangen",
    "shousuushii",
    "daisuushii",
    "tsuuiisou",
    "chinroutou",
    "ryuuiisou",
    "chuuren_poutou",
    "suukantsu",
];
pub const SHAPE_NAMES: [&str; 7] = [
    "ryanmen",
    "shanpon",
    "kanchan",
    "penchan",
    "tanki",
    "kokushi_single",
    "kokushi_13",
];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReaderMeld {
    pub kind: MeldKind,
    pub faces: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReaderRuleProfile {
    #[default]
    MLeague,
    Standard,
    StandardSanma,
}

impl ReaderRuleProfile {
    /// Whether a double-wind pair scores 4 fu (`true` for standard rules) or 2 fu (`false` for M-League).
    pub const fn double_wind_4fu(self) -> bool {
        matches!(self, Self::Standard | Self::StandardSanma)
    }

    fn score_rule(self) -> GameRule {
        match self {
            Self::Standard => GameRule::default_tenhou(),
            Self::StandardSanma => GameRule::default_sanma_tenhou(),
            Self::MLeague => GameRule {
                is_kokushi_musou_13machi_double: false,
                is_suuankou_tanki_double: false,
                is_junsei_chuurenpoutou_double: false,
                is_daisuushii_double: false,
                sanchaho_is_draw: false,
                ..GameRule::default_tenhou()
            },
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReaderInput {
    #[serde(default)]
    pub rule_profile: ReaderRuleProfile,
    pub concealed: Vec<u8>,
    pub melds: Vec<ReaderMeld>,
    pub indicators: Vec<u8>,
    /// Other publicly spent copies; excludes this hand's melds and indicators.
    pub unavailable: Vec<u8>,
    pub river: Vec<u8>,
    pub player_wind: u8,
    pub round_wind: u8,
    pub riichi: bool,
    pub double_riichi: bool,
    /// All furiten reasons before the candidate discard; None means unverified.
    pub ron_blocked: Option<bool>,
    /// Just-discarded, just-added-kan, or just-kita face still live for immediate Ron during `CallResponse`
    /// even though already recorded in `unavailable` (Tsumo remains blocked by `seen`).
    #[serde(default)]
    pub active_ron_face: Option<u8>,
    /// Number of North (`Kita` / nukidora) tiles extracted by this seat (`0..=4`, Sanma only).
    #[serde(default)]
    pub kita_count: u8,
    /// True when `CallResponse` is a `KitaDeclared` window (Ron on North allowed, NO Chankan yaku).
    #[serde(default)]
    pub is_kita_ron_window: bool,
    /// True when `CallResponse` is a `ClosedKan` (`Ankan`) window (Ron permitted strictly for Kokushi Musou).
    #[serde(default)]
    pub is_ankan_ron_window: bool,
    /// Bitmask of `Face37` (`0..37`) held in the viewer's own hand that the viewer can discard
    /// on this decision (keeps Tsumo gated by unseen pool while allowing 4th-copy Ron).
    #[serde(default)]
    pub viewer_ron_face37_mask: u64,
}

/// Native 27-tile / 29-face ground-truth labels for 3-player Sanma Reader V6.1.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ReaderLabelsSanma {
    pub shanten: u8,
    pub shanten_valid: bool,
    /// Length `27` (Sanma27 order: `0..9=1p..9p, 9..18=1s..9s, 18=1m, 19=9m, 20..27=E..C`).
    pub waits: Vec<bool>,
    /// Length `58` (`29 faces * 2 methods [ron, tsumo]`).
    pub base_win_target: Vec<bool>,
    pub base_win_valid: Vec<bool>,
    /// Length `58 * 35`.
    pub yaku_target: Vec<bool>,
    pub yaku_valid: Vec<bool>,
    /// Length `29 * 7`.
    pub shape_target: Vec<bool>,
    pub shape_valid: Vec<bool>,
    /// Length `58` (`1..=64` pre-fold or folded `1..=13` downstream; includes Kita + West-dora-on-Kita bonus).
    pub han_target: Vec<f32>,
    pub han_valid: Vec<bool>,
    pub yakuman_target: Vec<u8>,
    pub yakuman_valid: Vec<bool>,
    /// Seven fu buckets (`0=20, 1=25, 2=30, 3=40, 4=50, 5=60, 6=70+`), valid iff `han <= 4` after Kita.
    pub fu_target: Vec<u8>,
    pub fu_valid: Vec<bool>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ReaderLabels {
    pub shanten: u8,
    pub shanten_valid: bool,
    pub waits: Vec<bool>,
    pub base_win_target: Vec<bool>,
    pub base_win_valid: Vec<bool>,
    pub yaku_target: Vec<bool>,
    pub yaku_valid: Vec<bool>,
    pub shape_target: Vec<bool>,
    pub shape_valid: Vec<bool>,
    pub han_target: Vec<f32>,
    pub han_valid: Vec<bool>,
    pub yakuman_target: Vec<u8>,
    pub yakuman_valid: Vec<bool>,
    /// Seven fu buckets (0=20, 1=25, 2=30, 3=40, 4=50, 5=60, 6=70+), valid for ordinary wins with `han <= 4`.
    pub fu_target: Vec<u8>,
    pub fu_valid: Vec<bool>,
}

fn kind(face: u8) -> Result<u8, &'static str> {
    match face {
        0..=33 => Ok(face),
        34..=36 => Ok([4, 13, 22][usize::from(face - 34)]),
        _ => Err("reader teacher invalid face"),
    }
}

fn free_copy(face: u8, seen: &[bool; 136]) -> Result<Option<u8>, &'static str> {
    let k = kind(face)?;
    let ids = k * 4..k * 4 + 4;
    Ok(ids
        .filter(|id| !seen[usize::from(*id)])
        .find(|id| [16, 52, 88].contains(id) == (face >= 34)))
}

fn parse_compact_meld(kind_enum: MeldKind, tile_ids: &[u8]) -> Result<CompactMeld, &'static str> {
    let expected = if matches!(kind_enum, MeldKind::Chi | MeldKind::Pon) {
        3
    } else {
        4
    };
    if tile_ids.len() != expected {
        return Err("invalid meld size");
    }
    let mut kinds = [0u8; 4];
    let mut has_red = false;
    let mut non_green_or_red5s = false;
    for (i, &tid) in tile_ids.iter().enumerate() {
        let tk = tid / 4;
        kinds[i] = tk;
        if matches!(tid, 16 | 52 | 88) {
            has_red = true;
        }
        if !matches!(tk, 19 | 20 | 21 | 23 | 25 | 32) || tid == 88 {
            non_green_or_red5s = true;
        }
    }
    let slice = &mut kinds[..expected];
    slice.sort_unstable();
    let compact_kind = match kind_enum {
        MeldKind::Chi => {
            if slice[0] >= 27
                || slice[0] / 9 != slice[2] / 9
                || slice[1] != slice[0] + 1
                || slice[2] != slice[0] + 2
            {
                return Err("invalid sequence meld");
            }
            0
        }
        MeldKind::Pon => {
            if slice.iter().any(|&k| k != slice[0]) {
                return Err("invalid triplet meld");
            }
            1
        }
        MeldKind::KanOpen => {
            if slice.iter().any(|&k| k != slice[0]) {
                return Err("invalid triplet meld");
            }
            2
        }
        MeldKind::KanClosed => {
            if slice.iter().any(|&k| k != slice[0]) {
                return Err("invalid triplet meld");
            }
            3
        }
        MeldKind::KanAdded => {
            if slice.iter().any(|&k| k != slice[0]) {
                return Err("invalid triplet meld");
            }
            4
        }
    };
    Ok(CompactMeld {
        kind: compact_kind,
        tile_kind: slice[0],
        has_red,
        non_green_or_red5s,
    })
}

#[inline]
fn allocate_fixed(
    faces: &[u8],
    seen: &mut [bool; 136],
    counts: &mut [u8; 34],
    owned: &mut [u8; 34],
    reds: &mut u8,
    has_red5s: &mut bool,
    is_concealed: bool,
) -> Result<[u8; 14], &'static str> {
    let mut out = [0u8; 14];
    for (idx, &face) in faces.iter().enumerate() {
        let id = free_copy(face, seen)?.ok_or("reader teacher impossible tile inventory")?;
        seen[usize::from(id)] = true;
        let tk = usize::from(id / 4);
        owned[tk] += 1;
        if is_concealed {
            counts[tk] += 1;
            if matches!(id, 16 | 52 | 88) {
                *reds += 1;
            }
            if id == 88 {
                *has_red5s = true;
            }
        }
        if idx < 14 {
            out[idx] = id;
        }
    }
    Ok(out)
}

pub fn generate(input: &ReaderInput) -> Result<ReaderLabels, &'static str> {
    if input.player_wind > 3
        || input.round_wind > 3
        || input.indicators.len() > 5
        || input.melds.len() > 4
        || (input.double_riichi && !input.riichi)
        || (input.riichi && input.melds.iter().any(|m| m.kind != MeldKind::KanClosed))
    {
        return Err("reader teacher invalid wind/riichi conditions");
    }
    if input.concealed.len() + input.melds.len() * 3 != 13 {
        return Err("reader teacher requires a thirteen-tile pre-win hand");
    }

    let mut seen = [false; 136];
    let mut counts13 = [0u8; 34];
    let mut owned = [0u8; 34];
    let mut concealed_reds = 0u8;
    let mut concealed_has_red5s = false;

    allocate_fixed(
        &input.concealed,
        &mut seen,
        &mut counts13,
        &mut owned,
        &mut concealed_reds,
        &mut concealed_has_red5s,
        true,
    )?;

    let mut compact_melds = [CompactMeld {
        kind: 0,
        tile_kind: 0,
        has_red: false,
        non_green_or_red5s: false,
    }; 4];
    for (mi, m) in input.melds.iter().enumerate() {
        if m.faces.len() > 4 {
            return Err("invalid meld size");
        }
        let mut dummy_c = [0u8; 34];
        let mut dummy_r = 0u8;
        let mut dummy_r5s = false;
        let tids = allocate_fixed(
            &m.faces,
            &mut seen,
            &mut dummy_c,
            &mut owned,
            &mut dummy_r,
            &mut dummy_r5s,
            false,
        )?;
        compact_melds[mi] = parse_compact_meld(m.kind, &tids[..m.faces.len()])?;
    }
    let melds_slice = &compact_melds[..input.melds.len()];

    let mut dora_per_kind = [0u8; 34];
    for &face in &input.indicators {
        let id = free_copy(face, &seen)?.ok_or("reader teacher impossible tile inventory")?;
        seen[usize::from(id)] = true;
        dora_per_kind[crate::mahjax_lut::dora_next_kind(id / 4)] += 1;
    }
    for &face in &input.unavailable {
        let id = free_copy(face, &seen)?.ok_or("reader teacher impossible tile inventory")?;
        seen[usize::from(id)] = true;
    }

    let table = luts();
    let codes13 = encode34(&counts13);
    let shanten = table.shanten(&counts13, &codes13, input.melds.len());
    if !(0..=8).contains(&shanten) {
        return Err("reader teacher shanten outside schema");
    }

    let wait_mask = if shanten == 0 {
        table.wait_mask_34(&counts13, &codes13, input.melds.len(), &owned)
    } else {
        0u64
    };
    let mut waits = vec![false; 34];
    if wait_mask != 0 {
        for (k, slot) in waits.iter_mut().enumerate() {
            if (wait_mask & (1u64 << k)) != 0 {
                *slot = true;
            }
        }
    }

    if input.riichi && (shanten != 0 || wait_mask == 0) {
        return Err("reader teacher established riichi requires verified tenpai");
    }

    let mut river_furiten = false;
    for &face in &input.river {
        let rk = kind(face)?;
        if (wait_mask & (1u64 << rk)) != 0 {
            river_furiten = true;
        }
    }
    if river_furiten && input.ron_blocked == Some(false) {
        return Err("reader teacher furiten contradicts own river");
    }
    let blocked = if river_furiten {
        Some(true)
    } else {
        input.ron_blocked
    };

    let mut labels = ReaderLabels {
        shanten: shanten as u8,
        shanten_valid: shanten != 0 || wait_mask != 0,
        waits,
        base_win_target: vec![false; 74],
        base_win_valid: vec![true; 74],
        yaku_target: vec![false; 74 * 35],
        yaku_valid: vec![false; 74 * 35],
        shape_target: vec![false; 37 * 7],
        shape_valid: vec![false; 37 * 7],
        han_target: vec![0.; 74],
        han_valid: vec![false; 74],
        yakuman_target: vec![0; 74],
        yakuman_valid: vec![false; 74],
        fu_target: vec![0; 74],
        fu_valid: vec![false; 74],
    };

    if wait_mask == 0 {
        return Ok(labels);
    }

    let _ = input.rule_profile.score_rule();
    for face in 0..37u8 {
        let tile_kind = kind(face)?;
        if (wait_mask & (1u64 << tile_kind)) == 0 {
            continue;
        }
        let can_draw_face = free_copy(face, &seen)?.is_some();
        let viewer_holds_face = ((input.viewer_ron_face37_mask >> face) & 1) != 0;
        let can_ron_face =
            can_draw_face || input.active_ron_face == Some(face) || viewer_holds_face;
        if !can_draw_face && !can_ron_face {
            continue;
        }
        let shape = fast_wait_shapes(table, &counts13, &codes13, input.melds.len(), tile_kind);
        if !shape.iter().any(|&x| x) {
            return Err("reader teacher native wait has no shape");
        }
        let start = usize::from(face) * 7;
        labels.shape_target[start..start + 7].copy_from_slice(&shape);
        labels.shape_valid[start..start + 7].fill(true);

        let win_is_red = matches!(face, 34..=36);
        for method in 0..2 {
            if (method == 0 && !can_ron_face) || (method == 1 && !can_draw_face) {
                continue;
            }
            let index = usize::from(face) * 2 + method;
            let score = fast_score_14_with_double_wind(
                table,
                &counts13,
                &codes13,
                concealed_reds,
                concealed_has_red5s,
                melds_slice,
                tile_kind,
                win_is_red,
                &dora_per_kind,
                method == 1,
                input.riichi,
                input.double_riichi,
                input.player_wind,
                input.round_wind,
                input.rule_profile.double_wind_4fu(),
            );
            if !score.is_win {
                continue;
            }
            if method == 0 {
                if blocked.is_none() {
                    labels.base_win_valid[index] = false;
                }
                if blocked != Some(false) {
                    continue;
                }
            }
            labels.base_win_target[index] = true;
            labels.yaku_valid[index * 35..(index + 1) * 35].fill(true);
            let mut ymask = score.yaku_mask_35;
            while ymask != 0 {
                let yaku = ymask.trailing_zeros() as usize;
                labels.yaku_target[index * 35 + yaku] = true;
                ymask &= ymask - 1;
            }
            if score.yaku_mask_35 == 0 {
                return Err("reader teacher legal base win has no retained yaku");
            }
            labels.yakuman_valid[index] = true;
            if score.yakuman_mult > 0 {
                if !(1..=6).contains(&score.yakuman_mult) {
                    return Err("reader teacher yakuman multiplicity outside schema");
                }
                labels.yakuman_target[index] = score.yakuman_mult;
            } else {
                labels.han_target[index] = f32::from(score.han);
                labels.han_valid[index] = true;
                if score.han <= 4 {
                    labels.fu_target[index] = fu_bucket(score.fu);
                    labels.fu_valid[index] = true;
                }
            }
        }
    }
    Ok(labels)
}

/// Generate native 27-tile / 29-face ground-truth labels for Tenhou Hanchan Red-Dora Sanma.
///
/// Expects `input` faces in standard `Face37` encoding (`0..37`, rejecting `1..=7` and `34=0m`),
/// with extracted Kita North tiles included in `input.unavailable` AND this seat's own extracted
/// count passed in `input.kita_count` (`0..=4`).
pub fn generate_sanma(input: &ReaderInput) -> Result<ReaderLabelsSanma, &'static str> {
    if input.player_wind > 2
        || input.round_wind > 2
        || input.indicators.len() > 5
        || input.melds.len() > 4
        || input.kita_count > 4
        || (input.double_riichi && !input.riichi)
        || (input.riichi && input.melds.iter().any(|m| m.kind != MeldKind::KanClosed))
        || input.melds.iter().any(|m| m.kind == MeldKind::Chi)
    {
        return Err("sanma reader teacher invalid wind/meld/kita/riichi conditions");
    }
    if input.concealed.len() + input.melds.len() * 3 != 13 {
        return Err("sanma reader teacher requires a thirteen-tile pre-win hand");
    }

    let mut seen = [false; 136];
    // Permanently exclude 2m..8m (`tid 4..32`, including 0m=16) from the 108-tile pool.
    for slot in &mut seen[4..32] {
        *slot = true;
    }

    let mut counts13 = [0u8; 34];
    let mut owned = [0u8; 34];
    let mut concealed_reds = 0u8;
    let mut concealed_has_red5s = false;

    allocate_fixed(
        &input.concealed,
        &mut seen,
        &mut counts13,
        &mut owned,
        &mut concealed_reds,
        &mut concealed_has_red5s,
        true,
    )?;

    let mut compact_melds = [CompactMeld {
        kind: 0,
        tile_kind: 0,
        has_red: false,
        non_green_or_red5s: false,
    }; 4];
    for (mi, m) in input.melds.iter().enumerate() {
        if m.faces.len() > 4 {
            return Err("invalid meld size");
        }
        let mut dummy_c = [0u8; 34];
        let mut dummy_r = 0u8;
        let mut dummy_r5s = false;
        let tids = allocate_fixed(
            &m.faces,
            &mut seen,
            &mut dummy_c,
            &mut owned,
            &mut dummy_r,
            &mut dummy_r5s,
            false,
        )?;
        compact_melds[mi] = parse_compact_meld(m.kind, &tids[..m.faces.len()])?;
    }
    let melds_slice = &compact_melds[..input.melds.len()];

    let mut dora_per_kind = [0u8; 34];
    for &face in &input.indicators {
        let id = free_copy(face, &seen)?.ok_or("sanma reader teacher impossible tile inventory")?;
        seen[usize::from(id)] = true;
        dora_per_kind[dora_next_kind_sanma(id / 4)] += 1;
    }
    for &face in &input.unavailable {
        let id = free_copy(face, &seen)?.ok_or("sanma reader teacher impossible tile inventory")?;
        seen[usize::from(id)] = true;
    }

    let table = luts();
    let codes13 = encode34(&counts13);
    let shanten = table.shanten_3p(&counts13, &codes13, input.melds.len());
    if !(0..=8).contains(&shanten) {
        return Err("sanma reader teacher shanten outside schema");
    }

    let wait_mask = if shanten == 0 {
        table.wait_mask_34_3p(&counts13, &codes13, input.melds.len(), &owned)
    } else {
        0u64
    };

    let mut waits = vec![false; SANMA27_COUNT];
    if wait_mask != 0 {
        for (s27, &t34) in SANMA27_TO_TILE34.iter().enumerate() {
            if (wait_mask & (1u64 << t34)) != 0 {
                waits[s27] = true;
            }
        }
    }

    if input.riichi && (shanten != 0 || wait_mask == 0) {
        return Err("sanma reader teacher established riichi requires verified tenpai");
    }

    let mut river_furiten = false;
    for &face in &input.river {
        let rk = kind(face)?;
        if (wait_mask & (1u64 << rk)) != 0 {
            river_furiten = true;
        }
    }
    if river_furiten && input.ron_blocked == Some(false) {
        return Err("sanma reader teacher furiten contradicts own river");
    }
    let blocked = if river_furiten {
        Some(true)
    } else {
        input.ron_blocked
    };

    let n_wm = SANMA29_COUNT * 2; // 58
    let mut labels = ReaderLabelsSanma {
        shanten: shanten as u8,
        shanten_valid: shanten != 0 || wait_mask != 0,
        waits,
        base_win_target: vec![false; n_wm],
        base_win_valid: vec![true; n_wm],
        yaku_target: vec![false; n_wm * 35],
        yaku_valid: vec![false; n_wm * 35],
        shape_target: vec![false; SANMA29_COUNT * 7],
        shape_valid: vec![false; SANMA29_COUNT * 7],
        han_target: vec![0.0; n_wm],
        han_valid: vec![false; n_wm],
        yakuman_target: vec![0; n_wm],
        yakuman_valid: vec![false; n_wm],
        fu_target: vec![0; n_wm],
        fu_valid: vec![false; n_wm],
    };

    if wait_mask == 0 {
        return Ok(labels);
    }

    // Each extracted Kita adds +1 nukidora plus +dora_per_kind[30] when West is a dora indicator.
    // Crucially, Kita NEVER satisfies the 1-yaku requirement (added only when `score.is_win`).
    let kita_bonus_han = input
        .kita_count
        .saturating_mul(1u8.saturating_add(dora_per_kind[30]));

    for (f29, &face37) in SANMA29_TO_FACE37.iter().enumerate() {
        let tile_kind = kind(face37)?;
        if (wait_mask & (1u64 << tile_kind)) == 0 {
            continue;
        }
        let can_draw_face = free_copy(face37, &seen)?.is_some();
        let viewer_holds_face = ((input.viewer_ron_face37_mask >> face37) & 1) != 0;
        let can_ron_face =
            can_draw_face || input.active_ron_face == Some(face37) || viewer_holds_face;
        if !can_draw_face && !can_ron_face {
            continue;
        }
        let shape = fast_wait_shapes(table, &counts13, &codes13, input.melds.len(), tile_kind);
        if !shape.iter().any(|&x| x) {
            return Err("sanma reader teacher native wait has no shape");
        }
        let start = f29 * 7;
        labels.shape_target[start..start + 7].copy_from_slice(&shape);
        labels.shape_valid[start..start + 7].fill(true);

        let win_is_red = matches!(face37, 35 | 36);
        let ankan_only_ron = input.is_ankan_ron_window
            && !can_draw_face
            && !viewer_holds_face
            && input.active_ron_face == Some(face37);
        for method in 0..2 {
            if (method == 0 && !can_ron_face) || (method == 1 && !can_draw_face) {
                continue;
            }
            if method == 0 && ankan_only_ron && !(shape[5] || shape[6]) {
                continue;
            }
            let index = f29 * 2 + method;
            let score = fast_score_14_with_double_wind(
                table,
                &counts13,
                &codes13,
                concealed_reds,
                concealed_has_red5s,
                melds_slice,
                tile_kind,
                win_is_red,
                &dora_per_kind,
                method == 1,
                input.riichi,
                input.double_riichi,
                input.player_wind,
                input.round_wind,
                input.rule_profile.double_wind_4fu(),
            );
            if !score.is_win {
                continue;
            }
            if method == 0 {
                if blocked.is_none() {
                    labels.base_win_valid[index] = false;
                }
                if blocked != Some(false) {
                    continue;
                }
            }
            labels.base_win_target[index] = true;
            labels.yaku_valid[index * 35..(index + 1) * 35].fill(true);
            let mut ymask = score.yaku_mask_35;
            while ymask != 0 {
                let yaku = ymask.trailing_zeros() as usize;
                labels.yaku_target[index * 35 + yaku] = true;
                ymask &= ymask - 1;
            }
            if score.yaku_mask_35 == 0 {
                return Err("sanma reader teacher legal base win has no retained yaku");
            }
            labels.yakuman_valid[index] = true;
            if score.yakuman_mult > 0 {
                if !(1..=6).contains(&score.yakuman_mult) {
                    return Err("sanma reader teacher yakuman multiplicity outside schema");
                }
                labels.yakuman_target[index] = score.yakuman_mult;
            } else {
                let total_han = score.han.saturating_add(kita_bonus_han);
                labels.han_target[index] = f32::from(total_han);
                labels.han_valid[index] = true;
                if total_han <= 4 {
                    labels.fu_target[index] = fu_bucket(score.fu);
                    labels.fu_valid[index] = true;
                }
            }
        }
    }
    Ok(labels)
}

#[cfg(test)]
mod sanma_tests {
    use super::*;

    fn base_sanma_input() -> ReaderInput {
        ReaderInput {
            rule_profile: ReaderRuleProfile::StandardSanma,
            concealed: vec![],
            melds: vec![],
            indicators: vec![0], // 1m -> 9m is dora in Sanma!
            unavailable: vec![],
            river: vec![],
            player_wind: 1, // South
            round_wind: 0,  // East
            riichi: false,
            double_riichi: false,
            ron_blocked: Some(false),
            active_ron_face: None,
            kita_count: 0,
            is_kita_ron_window: false,
            is_ankan_ron_window: false,
            viewer_ron_face37_mask: 0,
        }
    }

    #[test]
    fn reader_teacher_sanma_enforces_1m_9m_dora_wrap_and_kita_han_without_yaku() {
        // Open Pon of 2p, concealed: 3p,4p,5p, 6p,7p,8p, 9m,9m, 1s,1s (10 tiles + 1 Pon = 13)
        // Waiting on 9m (19 in Sanma27) & 1s (9 in Sanma27) — NO yaku (not tanyao, not yakuhai, open hand)!
        // Even with 3 Kitas + West dora indicator, Ron & Tsumo MUST still be illegal (0 yaku)!
        let mut inp = base_sanma_input();
        inp.concealed = vec![11, 12, 13, 14, 15, 16, 8, 8, 18, 18];
        inp.melds = vec![ReaderMeld {
            kind: MeldKind::Pon,
            faces: vec![10, 10, 10],
        }];
        inp.indicators = vec![29]; // West -> North is dora!
        inp.unavailable = vec![30, 30, 30]; // 3 extracted Kitas
        inp.kita_count = 3;

        let out = generate_sanma(&inp).unwrap();
        assert_eq!(out.shanten, 0);
        assert!(out.waits[19]); // 9m
        assert!(out.waits[9]); // 1s
        // Shapes for 9m (f29=19) MUST be strictly shanpon only (no ryanmen/kanchan/penchan)!
        assert!(out.shape_target[19 * 7 + 1]);
        assert!(!out.shape_target[19 * 7]);
        assert!(!out.shape_target[19 * 7 + 2]);
        assert!(!out.shape_target[19 * 7 + 3]);
        // Zero yaku -> base_win_target must be FALSE despite 3 Kitas = +6 dora han!
        assert!(!out.base_win_target[19 * 2]);
        assert!(!out.base_win_target[19 * 2 + 1]);

        // Now switch Pon 2p -> Pon Haku (31) to give 1 real yaku:
        // Base han = 1 (Haku) + 3 Kitas * (1 nukidora + 1 omote dora on North from West indicator) = 7 han!
        inp.melds = vec![ReaderMeld {
            kind: MeldKind::Pon,
            faces: vec![31, 31, 31],
        }];
        let out_yaku = generate_sanma(&inp).unwrap();
        assert!(out_yaku.base_win_target[19 * 2]); // Ron on 9m legal
        assert_eq!(out_yaku.han_target[19 * 2], 7.0);
        assert!(!out_yaku.fu_valid[19 * 2]); // han >= 5 -> fu invalid
    }

    #[test]
    fn reader_teacher_sanma_pinfu_with_north_pair_and_1m_dora_wrap() {
        // Closed hand: 2p,3p,4p, 5pr(35),6p,7p, 2s,3s,4s, 6s,7s, N(30),N(30)
        // Waiting on 5s (13 in Sanma27) / 8s (16 in Sanma27) — North pair MUST be valid for Pinfu!
        let mut inp = base_sanma_input();
        inp.concealed = vec![10, 11, 12, 35, 14, 15, 19, 20, 21, 23, 24, 30, 30];
        inp.indicators = vec![0]; // 1m -> 9m is dora (0 dora on hand, 1 red 5p)
        inp.kita_count = 1;
        inp.unavailable = vec![30]; // 1 Kita extracted (still Menzen!)

        let out = generate_sanma(&inp).unwrap();
        assert_eq!(out.shanten, 0);
        assert!(out.waits[13]); // 5s
        assert!(out.waits[16]); // 8s
        // Ron on 8s (f29=16): Pinfu(1) + Tanyao? no (N pair) + 1 red5p + 1 kita = 3 han, 30 fu!
        assert!(out.base_win_target[16 * 2]);
        assert!(out.yaku_target[16 * 2 * 35 + 4]); // yaku[4] == pinfu
        assert_eq!(out.han_target[16 * 2], 3.0);
        assert!(out.fu_valid[16 * 2]);
        assert_eq!(out.fu_target[16 * 2], 2); // 30 fu -> bucket 2
        // Ron on red 5s (f29=28): +1 extra red5s -> 4 han, 30 fu!
        assert!(out.base_win_target[28 * 2]);
        assert_eq!(out.han_target[28 * 2], 4.0);
        assert!(out.fu_valid[28 * 2]);
    }

    #[test]
    fn reader_teacher_sanma_manzu_honitsu_and_kita_declared_ron_without_chankan() {
        // Manzu Honitsu + Toitoi waiting on North (30 -> s27=23) when all 4 Norths are visible
        // because opponent just declared Kita (`active_ron_face = Some(30)`, `is_kita_ron_window = true`).
        let mut inp = base_sanma_input();
        inp.concealed = vec![0, 0, 0, 8, 8, 8, 30, 31, 31, 31];
        inp.melds = vec![ReaderMeld {
            kind: MeldKind::Pon,
            faces: vec![32, 32, 32],
        }];
        inp.unavailable = vec![30, 30, 30]; // all 3 other Norths spent, 1 is active_ron_face
        inp.active_ron_face = Some(30);
        inp.is_kita_ron_window = true;

        let out = generate_sanma(&inp).unwrap();
        assert_eq!(out.shanten, 0);
        assert!(out.waits[23]); // North tanki
        // Ron on North via active_ron_face MUST be legal (Honitsu+Toitoi+Honroutou+Haku+Hatsu), Tsumo impossible (0 free copies)!
        assert!(out.base_win_target[23 * 2]);
        assert!(!out.base_win_target[23 * 2 + 1]);
        assert!(out.yaku_target[23 * 2 * 35 + 21]); // honitsu
        assert!(out.yaku_target[23 * 2 * 35 + 17]); // honroutou
    }

    #[test]
    fn reader_teacher_sanma_rejects_excluded_manzu_and_chi() {
        let mut inp = base_sanma_input();
        inp.concealed = vec![1, 2, 3, 9, 10, 11, 18, 19, 20, 27, 27, 27, 31];
        assert!(generate_sanma(&inp).is_err());

        inp.concealed = vec![9, 10, 11, 18, 19, 20, 27, 27, 27, 31];
        inp.melds = vec![ReaderMeld {
            kind: MeldKind::Chi,
            faces: vec![12, 13, 14],
        }];
        assert!(generate_sanma(&inp).is_err());
    }

    #[test]
    fn reader_teacher_sanma_allows_fourth_copy_own_hand_ron_without_tsumo() {
        // 3x 6p (face37=14) melded on table + 4th 6p held in viewer's own hand (`unavailable` + `viewer_ron_face37_mask`).
        // Opponent holds 4p(12), 5p(13) + 2p,3p,4p + 7s,8s,9s + 2s,2s + open Pon of Haku(31) -> waiting on 3p/6p with yaku!
        let mut inp = base_sanma_input();
        inp.concealed = vec![10, 11, 12, 12, 13, 24, 25, 26, 19, 19];
        inp.melds = vec![ReaderMeld {
            kind: MeldKind::Pon,
            faces: vec![31, 31, 31],
        }];
        inp.unavailable = vec![14, 14, 14, 14]; // all 4 copies of 6p unavailable for Tsumo
        inp.viewer_ron_face37_mask = 1u64 << 14; // viewer holds 4th 6p and can discard it

        let out = generate_sanma(&inp).unwrap();
        assert_eq!(out.shanten, 0);
        assert!(out.waits[5]); // 6p in Sanma27 (0..9 = 1p..9p, so 6p = 5)
        assert!(out.base_win_target[5 * 2]); // Ron on 6p MUST be legal
        assert!(!out.base_win_target[5 * 2 + 1]); // Tsumo on 6p MUST remain illegal (0 unseen copies)
    }

    #[test]
    fn reader_teacher_sanma_ankan_ron_allows_kokushi_and_blocks_normal_hand() {
        // 1. Normal hand waiting on 6p (face37=14) when all 4 copies of 6p are in opponent's pending Ankan:
        // `is_ankan_ron_window = true` MUST block Ron on 6p!
        let mut inp = base_sanma_input();
        inp.concealed = vec![10, 11, 12, 12, 13, 24, 25, 26, 19, 19];
        inp.melds = vec![ReaderMeld {
            kind: MeldKind::Pon,
            faces: vec![31, 31, 31],
        }];
        inp.unavailable = vec![14, 14, 14, 14];
        inp.active_ron_face = Some(14);
        inp.is_ankan_ron_window = true;

        let out_norm = generate_sanma(&inp).unwrap();
        assert!(out_norm.waits[5]);
        assert!(
            !out_norm.base_win_target[5 * 2],
            "non-Kokushi hand must NOT rob Ankan"
        );

        // 2. Kokushi Musou single wait on 1m (face37=0 -> Sanma27=18) when all 4 copies of 1m are in pending Ankan:
        // `is_ankan_ron_window = true` MUST allow Ron on 1m (shape[5] = kokushi)!
        let mut kok = base_sanma_input();
        // 13 concealed: 9m(8), 1p(9), 9p(17), 1s(18), 9s(26), E(27), S(28), W(29), N(30), P(31), F(32), C(33), C(33)
        kok.concealed = vec![8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33, 33];
        kok.indicators = vec![10]; // 2p (disjoint from 1m)
        kok.unavailable = vec![0, 0, 0, 0]; // all 4 copies of 1m in pending Ankan
        kok.active_ron_face = Some(0);
        kok.is_ankan_ron_window = true;

        let out_kok = generate_sanma(&kok).unwrap();
        assert!(out_kok.waits[18]); // 1m in Sanma27
        assert!(out_kok.shape_target[18 * 7 + 5]); // kokushi single wait
        assert!(
            out_kok.base_win_target[18 * 2],
            "Kokushi Musou MUST be allowed to rob Ankan"
        );
        assert!(
            !out_kok.base_win_target[18 * 2 + 1],
            "Tsumo with 0 unseen copies must stay false"
        );
    }
}
