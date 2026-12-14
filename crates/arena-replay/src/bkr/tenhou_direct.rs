//! Zero-JSON direct Tenhou `<mjloggm>` XML -> `.bkr` (`BKR1`) binary parser.
//!
//! Converts raw Tenhou `.mjlog` XML (4P Yonma and 3P Sanma) directly into sealed
//! `BkrDocument` containers using physical tile IDs (`0..136`), `EventWord32`,
//! and `MeldPack32` with zero intermediate MJAI JSON serialization or parsing.

use arena_lut::evaluator::{HandEvaluator, HandEvaluator3P};
use arena_lut::rule::GameRule;
use arena_lut::types::{Conditions, Wind};
use arena_rules::bitpack::{MeldKindCompact, MeldPack32, YakuMask64, pack_winning_decomp};

use super::codec::{BkrDocument, BkrKyoku};
use super::convert::{build_reconstructed_wall, compute_yakuman_mult, count_dora_hits};
use super::format::{
    BkrRecorderConfig, BkrStatus, DrawReason, EventWord32, KYOKU_FLAG_RECONSTRUCTED_WALL,
    KyokuSettlement, SettlementDraw, SettlementWin,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TenhouRoomTier {
    Ippan,
    Joukyuu,
    Tokujou,
    Houou,
}

impl TenhouRoomTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ippan => "Ippan",
            Self::Joukyuu => "Joukyuu",
            Self::Tokujou => "Tokujou",
            Self::Houou => "Houou",
        }
    }
}

/// Decoded `<GO type="..." />` bitmask metadata from a Tenhou `.mjlog`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TenhouGoType {
    pub raw: u32,
    pub is_sanma: bool,
    pub is_hanchan: bool,
    pub has_aka: bool,
    pub has_kuitan: bool,
    pub is_soku: bool,
    pub room_tier: TenhouRoomTier,
}

impl TenhouGoType {
    pub const fn decode(raw: u32) -> Self {
        let room_tier = match raw & 0xA0 {
            0xA0 => TenhouRoomTier::Houou,
            0x20 => TenhouRoomTier::Tokujou,
            0x80 => TenhouRoomTier::Joukyuu,
            _ => TenhouRoomTier::Ippan,
        };
        Self {
            raw,
            is_sanma: (raw & 0x10) != 0,
            is_hanchan: (raw & 0x08) != 0,
            has_aka: (raw & 0x02) == 0,
            has_kuitan: (raw & 0x04) == 0,
            is_soku: (raw & 0x40) != 0,
            room_tier,
        }
    }

    /// True iff this log is a standard Tenhou Hanchan Red-Dora Kuitan Sanma match.
    pub const fn is_tenhou_sanma_hanchan_aka(self) -> bool {
        self.is_sanma && self.is_hanchan && self.has_aka && self.has_kuitan
    }

    pub const fn game_mode(self) -> u8 {
        match (self.is_sanma, self.is_hanchan) {
            (true, true) => 5,
            (true, false) => 4,
            (false, true) => 2,
            (false, false) => 1,
        }
    }

    pub fn to_game_rule(self) -> GameRule {
        let mut rule = if self.is_sanma {
            GameRule::default_sanma_tenhou()
        } else {
            GameRule::default_tenhou()
        };
        rule.kuitan_allowed = self.has_kuitan;
        if !self.has_aka {
            rule.aka_man = 0;
            rule.aka_pin = 0;
            rule.aka_sou = 0;
        }
        rule
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingCallKind {
    Discard,
    Kakan,
    Ankan,
    Kita,
}

#[inline]
fn parse_attr<'a>(tag: &'a str, key: &str) -> Option<&'a str> {
    let bytes = tag.as_bytes();
    let kbytes = key.as_bytes();
    let klen = kbytes.len();
    let mut i = 0usize;
    while i + klen + 2 <= bytes.len() {
        if &bytes[i..i + klen] == kbytes
            && bytes[i + klen] == b'='
            && bytes[i + klen + 1] == b'"'
            && (i == 0 || bytes[i - 1].is_ascii_whitespace())
        {
            let start = i + klen + 2;
            let end = tag[start..].find('"')? + start;
            return Some(&tag[start..end]);
        }
        i += 1;
    }
    None
}

#[inline]
fn checked_tid(tid: u32, is_sanma: bool, field: &str) -> Result<u8, String> {
    if tid >= 136 {
        return Err(format!("invalid Tenhou tile id {field}={tid}"));
    }
    if is_sanma && (4..32).contains(&tid) {
        return Err(format!("Sanma forbids manzu middle tile {field}={tid}"));
    }
    Ok(tid as u8)
}

#[inline]
fn fallback_tenhou_source(who: u8, from_rel: u8, np: u8) -> Result<u8, String> {
    let rel = if np == 3 {
        match from_rel {
            1 => 1,
            3 => 2,
            _ => {
                return Err(format!(
                    "invalid 3P Tenhou meld relative seat from_rel={from_rel} for actor={who}"
                ));
            }
        }
    } else {
        if from_rel == 0 || from_rel >= np {
            return Err(format!(
                "invalid Tenhou meld relative seat from_rel={from_rel} for actor={who}"
            ));
        }
        from_rel
    };
    Ok((who + rel) % np)
}

#[inline]
fn checked_seat(who: u8, np: u8, field: &str) -> Result<u8, String> {
    if who >= np {
        return Err(format!("invalid Tenhou seat {field}={who} for {np}P"));
    }
    Ok(who)
}

fn parse_sc_deltas(sc: &str, np: usize) -> Result<[i32; 4], String> {
    let tokens: Vec<&str> = sc.split(',').collect();
    if !tokens.len().is_multiple_of(2) || tokens.len() < np * 2 || tokens.len() > 8 {
        return Err(format!(
            "malformed Tenhou sc attribute token count {} for {np} players",
            tokens.len()
        ));
    }
    let mut deltas = [0i32; 4];
    for (pair_pos, token) in tokens.iter().enumerate() {
        let v = token
            .parse::<i32>()
            .map_err(|_| format!("invalid integer {token:?} in Tenhou sc attribute"))?;
        if pair_pos % 2 == 1 {
            let idx = pair_pos / 2;
            if idx < np {
                deltas[idx] = v.saturating_mul(100);
            }
        }
    }
    Ok(deltas)
}

fn parse_owari_scores(owari: &str, np: usize) -> Option<[i32; 4]> {
    let mut scores = [0i32; 4];
    let mut idx = 0usize;
    for (pos, token) in owari.split(',').enumerate() {
        if pos % 2 == 0 {
            if idx < np {
                let v = token.parse::<i32>().ok()?;
                scores[idx] = v.saturating_mul(100);
            }
            idx += 1;
        }
    }
    if idx >= np { Some(scores) } else { None }
}

fn parse_draw_reason(tag_type: Option<&str>) -> DrawReason {
    match tag_type {
        Some("nm") => DrawReason::NagashiMangan,
        Some("yao9") => DrawReason::KyuushuKyuuhai,
        Some("kaze4") => DrawReason::Sufuurenta,
        Some("reach4") => DrawReason::SuuchaRiichi,
        Some("ron3") => DrawReason::Sanchaho,
        Some("kan4") => DrawReason::Suukansansen,
        _ => DrawReason::Exhaustive,
    }
}

struct ActiveKyoku {
    np: u8,
    is_sanma: bool,
    rule: GameRule,
    round_wind: u8,
    hand_number: u8,
    oya: u8,
    honba: u16,
    riichi_sticks: u16,
    cur_sticks: u32,
    cut_dice: [u8; 2],
    start_scores: [i32; 4],
    haipai: [Vec<u8>; 4],
    hands: [Vec<u8>; 4],
    melds: [Vec<MeldPack32>; 4],
    kita_tids: [Vec<u8>; 4],
    used: [bool; 136],
    normal_draws: Vec<u8>,
    rinshan_draws: Vec<u8>,
    dora_indicators: Vec<u8>,
    ura_indicators: Vec<u8>,
    words: Vec<EventWord32>,
    settlements: Vec<KyokuSettlement>,
    last_draw: [Option<u8>; 4],
    pending_riichi: [bool; 4],
    pending_double_riichi: [bool; 4],
    pending_riichi_ippatsu: [bool; 4],
    riichi_declared: [bool; 4],
    double_riichi: [bool; 4],
    ippatsu: [bool; 4],
    pending_kita_break_ippatsu: bool,
    discard_counts: [u8; 4],
    any_call_or_kita: bool,
    expect_rinshan: bool,
    last_callable: Option<(u8, u8, PendingCallKind)>,
    last_kita_word_idx: Option<usize>,
    last_was_rinshan_draw: bool,
}

impl ActiveKyoku {
    fn mark_used(&mut self, tid: u8, label: &str) -> Result<(), String> {
        if self.used[tid as usize] {
            return Err(format!("duplicate physical tile {tid} in {label}"));
        }
        self.used[tid as usize] = true;
        Ok(())
    }

    fn take_from_hand(&mut self, seat: usize, tid: u8, label: &str) -> Result<usize, String> {
        let pos = self.hands[seat]
            .iter()
            .position(|&x| x == tid)
            .ok_or_else(|| format!("seat {seat} missing tile {tid} during {label}"))?;
        self.hands[seat].remove(pos);
        Ok(pos)
    }

    fn finalize(mut self) -> Result<BkrKyoku, String> {
        let mut unused = Vec::new();
        for tid in 0..136u8 {
            if !self.used[tid as usize] {
                self.used[tid as usize] = true;
                unused.push(tid);
            }
        }
        let wall_tids = build_reconstructed_wall(
            self.np,
            self.oya,
            &self.haipai,
            &self.normal_draws,
            &self.rinshan_draws,
            &self.dora_indicators,
            &self.ura_indicators,
            unused,
        )?;
        let init_dora_tids = self.dora_indicators.into_iter().take(1).collect();
        Ok(BkrKyoku {
            round_wind: self.round_wind,
            hand_number: self.hand_number,
            dealer: self.oya,
            honba: self.honba,
            riichi_sticks: self.riichi_sticks,
            cut_dice: self.cut_dice,
            cut_side: 0,
            cut_stack_from_right: 0,
            init_dora_tids,
            start_scores: self.start_scores,
            wall_tids,
            flags: KYOKU_FLAG_RECONSTRUCTED_WALL,
            events: self.words,
            settlements: self.settlements,
        })
    }
}

/// Extract `<GO type="..."/>` rule metadata from a Tenhou `.mjlog` XML without full parsing.
pub fn parse_tenhou_go_type(xml: &str) -> Option<TenhouGoType> {
    let mut cursor = 0usize;
    while let Some(rel_open) = xml[cursor..].find('<') {
        let open = cursor + rel_open;
        let rel_close = xml[open..].find('>')?;
        let close = open + rel_close;
        cursor = close + 1;
        let inner = xml[open + 1..close].trim().trim_end_matches('/').trim();
        if inner.starts_with("GO ") || inner == "GO" {
            let raw = parse_attr(inner, "type")?.parse::<u32>().ok()?;
            return Some(TenhouGoType::decode(raw));
        }
        if inner.starts_with("INIT ") {
            break;
        }
    }
    None
}

/// Convert a Tenhou `<mjloggm>` XML string directly into a sealed `.bkr` (`BKR1`) document
/// with zero MJAI JSON intermediate representation.
pub fn tenhou_xml_to_bkr_direct(
    xml: &str,
    config: BkrRecorderConfig,
) -> Result<BkrDocument, String> {
    tenhou_xml_to_bkr_inner(xml, config, false)
}

/// Strictly convert a **Tenhou Hanchan Red-Dora Sanma** `<mjloggm>` XML into a sealed 3P `BKR1` document.
/// Rejects 4P logs, Tonpuusen (East-only), no-red-dora, or no-kuitan games.
pub fn tenhou_xml_to_bkr_sanma_hanchan_aka(
    xml: &str,
    config: BkrRecorderConfig,
) -> Result<BkrDocument, String> {
    tenhou_xml_to_bkr_inner(xml, config, true)
}

fn tenhou_xml_to_bkr_inner(
    xml: &str,
    config: BkrRecorderConfig,
    require_sanma_hanchan_aka: bool,
) -> Result<BkrDocument, String> {
    let go_type = parse_tenhou_go_type(xml);
    if require_sanma_hanchan_aka {
        let gt = go_type.ok_or("mjlog missing <GO type=...> tag")?;
        if !gt.is_tenhou_sanma_hanchan_aka() {
            return Err(format!(
                "mjlog GO type={} is not Tenhou Hanchan Red-Dora Sanma (sanma={}, hanchan={}, aka={}, kuitan={})",
                gt.raw, gt.is_sanma, gt.is_hanchan, gt.has_aka, gt.has_kuitan
            ));
        }
    }

    let mut inferred_np: Option<u8> = go_type.map(|g| if g.is_sanma { 3 } else { 4 });
    let mut game_mode: u8 = go_type.map(|g| g.game_mode()).unwrap_or(2);
    let mut eff_rule: GameRule = go_type
        .map(|g| g.to_game_rule())
        .unwrap_or_else(GameRule::default_tenhou);

    let mut kyokus: Vec<BkrKyoku> = Vec::new();
    let mut active: Option<ActiveKyoku> = None;
    let mut last_scores = [0i32; 4];
    let mut final_scores_opt: Option<[i32; 4]> = None;

    let mut cursor = 0usize;
    while let Some(rel_open) = xml[cursor..].find('<') {
        let open = cursor + rel_open;
        let Some(rel_close) = xml[open..].find('>') else {
            break;
        };
        let close = open + rel_close;
        cursor = close + 1;

        let inner = xml[open + 1..close].trim().trim_end_matches('/').trim();
        if inner.is_empty() || inner.starts_with('?') || inner.starts_with('/') {
            continue;
        }
        let name_end = inner
            .find(|c: char| c.is_ascii_whitespace())
            .unwrap_or(inner.len());
        let name = &inner[..name_end];

        if name == "INIT" {
            if let Some(prev) = active.take() {
                kyokus.push(prev.finalize()?);
            }
            let has_hai0 = parse_attr(inner, "hai0").is_some_and(|s| !s.is_empty());
            let has_hai1 = parse_attr(inner, "hai1").is_some_and(|s| !s.is_empty());
            let has_hai2 = parse_attr(inner, "hai2").is_some_and(|s| !s.is_empty());
            let has_hai3 = parse_attr(inner, "hai3").is_some_and(|s| !s.is_empty());
            if !has_hai0 || !has_hai1 || !has_hai2 {
                return Err(
                    "unsupported player count in Tenhou INIT: expected 3 or 4 players".into(),
                );
            }
            let np = inferred_np.unwrap_or(if has_hai3 { 4 } else { 3 });
            if inferred_np.is_none() {
                inferred_np = Some(np);
                if np == 3 {
                    game_mode = 5;
                    eff_rule = GameRule::default_sanma_tenhou();
                }
            }
            let is_sanma = np == 3;
            if is_sanma && has_hai3 {
                return Err("Sanma INIT unexpectedly contains non-empty hai3".into());
            }

            let seed_parts: Vec<u32> = parse_attr(inner, "seed")
                .ok_or("INIT missing seed")?
                .split(',')
                .map(|s| s.parse::<u32>().map_err(|e| e.to_string()))
                .collect::<Result<_, _>>()?;
            if seed_parts.len() < 6 {
                return Err("INIT seed too short".into());
            }
            let round_idx = seed_parts[0];
            let round_wind = ((round_idx / 4) % 4) as u8;
            let hand_number = (round_idx % 4) as u8;
            if hand_number >= np {
                return Err(format!(
                    "INIT hand_number {hand_number} out of range for {np}P"
                ));
            }
            let honba = seed_parts[1].min(u16::MAX as u32) as u16;
            let riichi_sticks = seed_parts[2].min(u16::MAX as u32) as u16;
            let cut_dice = [
                (seed_parts[3].min(5) as u8) + 1,
                (seed_parts[4].min(5) as u8) + 1,
            ];
            let dora_tid = checked_tid(seed_parts[5], is_sanma, "seed[5]")?;
            let oya = checked_seat(
                parse_attr(inner, "oya")
                    .ok_or("INIT missing oya")?
                    .parse::<u8>()
                    .map_err(|e| e.to_string())?,
                np,
                "INIT.oya",
            )?;

            let mut start_scores = [0i32; 4];
            let ten_str = parse_attr(inner, "ten").ok_or("INIT missing ten")?;
            for (i, tok) in ten_str.split(',').take(np as usize).enumerate() {
                let v = tok
                    .parse::<i32>()
                    .map_err(|e| format!("INIT ten parse: {e}"))?;
                start_scores[i] = v
                    .checked_mul(100)
                    .ok_or_else(|| "INIT score overflow".to_owned())?;
            }
            last_scores = start_scores;

            let mut used = [false; 136];
            if is_sanma {
                used[4..32].fill(true);
            }
            let mut haipai: [Vec<u8>; 4] = Default::default();
            let mut hands: [Vec<u8>; 4] = Default::default();
            let hai_keys = ["hai0", "hai1", "hai2", "hai3"];
            for p in 0..(np as usize) {
                let h_str = parse_attr(inner, hai_keys[p])
                    .ok_or_else(|| format!("INIT missing {}", hai_keys[p]))?;
                let mut tids = Vec::with_capacity(13);
                for tok in h_str.split(',') {
                    if tok.is_empty() {
                        continue;
                    }
                    let raw = tok
                        .parse::<u32>()
                        .map_err(|e| format!("INIT {} parse: {e}", hai_keys[p]))?;
                    let tid = checked_tid(raw, is_sanma, hai_keys[p])?;
                    if used[tid as usize] {
                        return Err(format!("duplicate physical tile {tid} in INIT haipai"));
                    }
                    used[tid as usize] = true;
                    tids.push(tid);
                }
                if tids.len() != 13 {
                    return Err(format!("INIT {} length {} != 13", hai_keys[p], tids.len()));
                }
                tids.sort_unstable();
                haipai[p] = tids.clone();
                hands[p] = tids;
            }
            if used[dora_tid as usize] {
                return Err(format!(
                    "duplicate physical tile {dora_tid} for INIT dora indicator"
                ));
            }
            used[dora_tid as usize] = true;

            active = Some(ActiveKyoku {
                np,
                is_sanma,
                rule: eff_rule,
                round_wind,
                hand_number,
                oya,
                honba,
                riichi_sticks,
                cur_sticks: u32::from(riichi_sticks),
                cut_dice,
                start_scores,
                haipai,
                hands,
                melds: Default::default(),
                kita_tids: Default::default(),
                used,
                normal_draws: Vec::with_capacity(if is_sanma { 55 } else { 70 }),
                rinshan_draws: Vec::with_capacity(8),
                dora_indicators: vec![dora_tid],
                ura_indicators: Vec::with_capacity(5),
                words: Vec::with_capacity(180),
                settlements: Vec::new(),
                last_draw: [None; 4],
                pending_riichi: [false; 4],
                pending_double_riichi: [false; 4],
                pending_riichi_ippatsu: [false; 4],
                riichi_declared: [false; 4],
                double_riichi: [false; 4],
                ippatsu: [false; 4],
                pending_kita_break_ippatsu: false,
                discard_counts: [0; 4],
                any_call_or_kita: false,
                expect_rinshan: false,
                last_callable: None,
                last_kita_word_idx: None,
                last_was_rinshan_draw: false,
            });
            continue;
        }

        let Some(k) = active.as_mut() else {
            continue;
        };

        if k.pending_kita_break_ippatsu && !matches!(name, "AGARI" | "DORA") {
            k.ippatsu = [false; 4];
            k.pending_riichi_ippatsu = [false; 4];
            k.pending_kita_break_ippatsu = false;
        }

        if name == "DORA" {
            if let Some(hai) = parse_attr(inner, "hai") {
                let raw = hai
                    .parse::<u32>()
                    .map_err(|e| format!("DORA.hai parse: {e}"))?;
                let tid = checked_tid(raw, k.is_sanma, "DORA.hai")?;
                k.mark_used(tid, "DORA")?;
                k.dora_indicators.push(tid);
                k.words.push(EventWord32::dora(tid));
            }
            continue;
        }

        if name == "REACH" {
            let who = checked_seat(
                parse_attr(inner, "who")
                    .ok_or("REACH missing who")?
                    .parse::<u8>()
                    .map_err(|e| format!("REACH.who parse: {e}"))?,
                k.np,
                "REACH.who",
            )?;
            match parse_attr(inner, "step") {
                Some("1") => {
                    let s = who as usize;
                    k.pending_riichi[s] = true;
                    k.pending_double_riichi[s] = !k.any_call_or_kita && k.discard_counts[s] == 0;
                }
                Some("2") => {
                    let s = who as usize;
                    k.riichi_declared[s] = true;
                    if k.pending_double_riichi[s] {
                        k.double_riichi[s] = true;
                        k.pending_double_riichi[s] = false;
                    }
                    k.ippatsu[s] = std::mem::take(&mut k.pending_riichi_ippatsu[s]);
                    k.cur_sticks = k.cur_sticks.saturating_add(1);
                    last_scores[s] = last_scores[s].saturating_sub(1000);
                    if !matches!(k.last_callable, Some((_, _, PendingCallKind::Discard))) {
                        k.last_callable = None;
                    }
                    k.words.push(EventWord32::riichi_accepted(who));
                }
                _ => {}
            }
            continue;
        }

        if name == "N" {
            let who = checked_seat(
                parse_attr(inner, "who")
                    .ok_or("N missing who")?
                    .parse::<u8>()
                    .map_err(|e| format!("N.who parse: {e}"))?,
                k.np,
                "N.who",
            )?;
            let m: u16 = parse_attr(inner, "m")
                .ok_or("N missing m")?
                .parse()
                .map_err(|e| format!("N.m parse: {e}"))?;
            let s = who as usize;
            let step_idx = k.words.len().min(u16::MAX as usize) as u16;
            k.last_draw[s] = None;
            k.last_was_rinshan_draw = false;

            if (m & (1 << 2)) != 0 {
                // Chi
                if k.is_sanma {
                    return Err(format!("illegal Chi meld m={m} in 3P Sanma"));
                }
                let mut t = (m & 0xFC00) >> 10;
                let r = (t % 3) as usize;
                t /= 3;
                if t >= 21 {
                    return Err(format!("invalid Tenhou Chi meld bits: {m}"));
                }
                let base = ((t / 7) * 9 + (t % 7)) as u8;
                let offsets = [
                    ((m & 0x0018) >> 3) as u8,
                    ((m & 0x0060) >> 5) as u8,
                    ((m & 0x0180) >> 7) as u8,
                ];
                let mut tids = [0u8; 3];
                for i in 0..3 {
                    tids[i] =
                        checked_tid(u32::from((base + i as u8) * 4 + offsets[i]), false, "Chi")?;
                }
                let called = tids[r];
                let mut consumed = [0u8; 2];
                let mut ci = 0usize;
                for (i, &tid) in tids.iter().enumerate() {
                    if i != r {
                        k.take_from_hand(s, tid, "Chi")?;
                        consumed[ci] = tid;
                        ci += 1;
                    }
                }
                let source = match k.last_callable {
                    Some((src, _, _)) => src,
                    None => fallback_tenhou_source(who, (m & 3) as u8, k.np)?,
                };
                let mp = MeldPack32::pack_physical(
                    MeldKindCompact::Chi,
                    who,
                    k.np,
                    Some(source),
                    Some(called),
                    &consumed,
                    &k.rule,
                    step_idx,
                )?;
                k.melds[s].push(mp);
                k.words.push(EventWord32::meld(who, called, mp));
                k.any_call_or_kita = true;
                k.ippatsu = [false; 4];
                k.pending_riichi_ippatsu = [false; 4];
                k.expect_rinshan = false;
                k.last_callable = None;
                k.last_kita_word_idx = None;
            } else if (m & (1 << 3)) != 0 {
                // Pon
                let unused = ((m & 0x0060) >> 5) as u8;
                let mut t = (m & 0xFE00) >> 9;
                let r = (t % 3) as usize;
                t /= 3;
                if t >= 34 {
                    return Err(format!("invalid Tenhou Pon base kind: {t}"));
                }
                let base_kind = t as u8;
                let mut used_tids = [0u8; 3];
                let mut ui = 0usize;
                for c in 0..4u8 {
                    if c != unused {
                        used_tids[ui] =
                            checked_tid(u32::from(base_kind * 4 + c), k.is_sanma, "Pon")?;
                        ui += 1;
                    }
                }
                // Authoritative called tile & discarder from preceding discard (immune to Tenhou 3P `m & 3` quirks).
                let (source, called) = match k.last_callable {
                    Some((src, dtid, PendingCallKind::Discard)) if (dtid >> 2) == base_kind => {
                        (src, dtid)
                    }
                    _ => (
                        fallback_tenhou_source(who, (m & 3) as u8, k.np)?,
                        used_tids[r],
                    ),
                };
                let mut consumed = [0u8; 2];
                let mut ci = 0usize;
                for &tid in &used_tids {
                    if tid != called {
                        if ci >= 2 {
                            return Err("Pon consumed overflow".into());
                        }
                        k.take_from_hand(s, tid, "Pon")?;
                        consumed[ci] = tid;
                        ci += 1;
                    }
                }
                let mp = MeldPack32::pack_physical(
                    MeldKindCompact::Pon,
                    who,
                    k.np,
                    Some(source),
                    Some(called),
                    &consumed,
                    &k.rule,
                    step_idx,
                )?;
                k.melds[s].push(mp);
                k.words.push(EventWord32::meld(who, called, mp));
                k.any_call_or_kita = true;
                k.ippatsu = [false; 4];
                k.pending_riichi_ippatsu = [false; 4];
                k.expect_rinshan = false;
                k.last_callable = None;
                k.last_kita_word_idx = None;
            } else if (m & (1 << 4)) != 0 {
                // Kakan (added kan)
                let added_copy = ((m & 0x0060) >> 5) as u8;
                let t = ((m & 0xFE00) >> 9) / 3;
                if t >= 34 {
                    return Err(format!("invalid Tenhou Kakan base kind: {t}"));
                }
                let added_tid =
                    checked_tid(u32::from((t as u8) * 4 + added_copy), k.is_sanma, "Kakan")?;
                k.take_from_hand(s, added_tid, "Kakan")?;
                let slot = k.melds[s]
                    .iter()
                    .position(|pm| {
                        pm.kind() == MeldKindCompact::Pon && pm.base_tile34() == (added_tid >> 2)
                    })
                    .ok_or("Kakan without matching Pon")?;
                let upgraded =
                    k.melds[s][slot].upgrade_pon_to_kakan(added_tid, &k.rule, step_idx)?;
                k.melds[s][slot] = upgraded;
                k.words.push(EventWord32::meld(who, added_tid, upgraded));
                k.any_call_or_kita = true;
                // Official Tenhou rule: Kakan declaration cancels all players' ippatsu immediately.
                k.ippatsu = [false; 4];
                k.pending_riichi_ippatsu = [false; 4];
                k.expect_rinshan = true;
                k.last_callable = Some((who, added_tid, PendingCallKind::Kakan));
                k.last_kita_word_idx = None;
            } else if (m & (1 << 5)) != 0 {
                // Kita (3P North nukidora)
                if !k.is_sanma {
                    return Err(format!("illegal Kita meld m={m} in 4P Yonma"));
                }
                let hinted_tid = ((m & 0xFF00) >> 8) as u8;
                let kita_tid =
                    if (120..=123).contains(&hinted_tid) && k.hands[s].contains(&hinted_tid) {
                        hinted_tid
                    } else {
                        *k.hands[s]
                            .iter()
                            .find(|&&id| (120..=123).contains(&id))
                            .ok_or("Kita declared without North tile in hand")?
                    };
                k.take_from_hand(s, kita_tid, "Kita")?;
                k.kita_tids[s].push(kita_tid);
                let word_idx = k.words.len();
                k.words.push(EventWord32::kita(who, kita_tid, false, 0));
                k.any_call_or_kita = true;
                // Keep ippatsu alive for immediate KitaRobbed Ron; broken once the next non-AGARI/non-DORA event arrives.
                k.pending_kita_break_ippatsu = true;
                k.expect_rinshan = true;
                k.last_callable = Some((who, kita_tid, PendingCallKind::Kita));
                k.last_kita_word_idx = Some(word_idx);
            } else {
                // Ankan or Daiminkan
                let hai0 = checked_tid(u32::from((m & 0xFF00) >> 8), k.is_sanma, "Kan")?;
                let base_kind = hai0 / 4;
                let kui = (m & 3) as u8;
                if kui == 0 {
                    // Ankan
                    let mut all = [0u8; 4];
                    for c in 0..4u8 {
                        let tid = base_kind * 4 + c;
                        k.take_from_hand(s, tid, "Ankan")?;
                        all[c as usize] = tid;
                    }
                    let mp = MeldPack32::pack_physical(
                        MeldKindCompact::Ankan,
                        who,
                        k.np,
                        None,
                        None,
                        &all,
                        &k.rule,
                        step_idx,
                    )?;
                    k.melds[s].push(mp);
                    k.words.push(EventWord32::meld(who, hai0, mp));
                    k.any_call_or_kita = true;
                    // Official Tenhou rule: Ankan declaration cancels all players' ippatsu immediately.
                    k.ippatsu = [false; 4];
                    k.pending_riichi_ippatsu = [false; 4];
                    k.expect_rinshan = true;
                    k.last_callable = Some((who, hai0, PendingCallKind::Ankan));
                    k.last_kita_word_idx = None;
                } else {
                    // Daiminkan
                    let (source, called) = match k.last_callable {
                        Some((src, dtid, PendingCallKind::Discard)) if (dtid >> 2) == base_kind => {
                            (src, dtid)
                        }
                        _ => (fallback_tenhou_source(who, kui, k.np)?, hai0),
                    };
                    let mut consumed = [0u8; 3];
                    let mut ci = 0usize;
                    for c in 0..4u8 {
                        let tid = base_kind * 4 + c;
                        if tid != called {
                            k.take_from_hand(s, tid, "Daiminkan")?;
                            consumed[ci] = tid;
                            ci += 1;
                        }
                    }
                    let mp = MeldPack32::pack_physical(
                        MeldKindCompact::Daiminkan,
                        who,
                        k.np,
                        Some(source),
                        Some(called),
                        &consumed,
                        &k.rule,
                        step_idx,
                    )?;
                    k.melds[s].push(mp);
                    k.words.push(EventWord32::meld(who, called, mp));
                    k.any_call_or_kita = true;
                    k.ippatsu = [false; 4];
                    k.pending_riichi_ippatsu = [false; 4];
                    k.expect_rinshan = true;
                    k.last_callable = None;
                    k.last_kita_word_idx = None;
                }
            }
            continue;
        }

        if name == "AGARI" {
            let winner = checked_seat(
                parse_attr(inner, "who")
                    .ok_or("AGARI missing who")?
                    .parse::<u8>()
                    .map_err(|e| format!("AGARI.who parse: {e}"))?,
                k.np,
                "AGARI.who",
            )?;
            let target = checked_seat(
                parse_attr(inner, "fromWho")
                    .ok_or("AGARI missing fromWho")?
                    .parse::<u8>()
                    .map_err(|e| format!("AGARI.fromWho parse: {e}"))?,
                k.np,
                "AGARI.fromWho",
            )?;
            let win_tid = checked_tid(
                parse_attr(inner, "machi")
                    .ok_or("AGARI missing machi")?
                    .parse::<u32>()
                    .map_err(|e| format!("AGARI.machi parse: {e}"))?,
                k.is_sanma,
                "AGARI.machi",
            )?;
            let is_tsumo = winner == target;

            let mut win_ura_tids = [0xFFu8; 5];
            let mut win_ura_vec = Vec::new();
            if let Some(ura_str) = parse_attr(inner, "doraHaiUra").filter(|s| !s.is_empty()) {
                for (i, tok) in ura_str.split(',').take(5).enumerate() {
                    let raw = tok
                        .parse::<u32>()
                        .map_err(|e| format!("AGARI doraHaiUra parse: {e}"))?;
                    let utid = checked_tid(raw, k.is_sanma, "doraHaiUra")?;
                    if i >= k.ura_indicators.len() {
                        k.mark_used(utid, "doraHaiUra")?;
                        k.ura_indicators.push(utid);
                    }
                    win_ura_tids[i] = utid;
                    win_ura_vec.push(utid);
                }
            }

            // If a Kita was robbed by an opponent Ron, patch the Kita EventWord32 robbed bit.
            let prev_kind = k.last_callable.map(|(_, _, kind)| kind);
            if !is_tsumo
                && prev_kind == Some(PendingCallKind::Kita)
                && let Some(kidx) = k.last_kita_word_idx
            {
                let old = k.words[kidx];
                k.words[kidx] = EventWord32::kita(old.actor(), old.tid(), true, 0);
            }

            // Build 13-tile base hand excluding win_tid for HandEvaluator.
            let mut eval_hand = k.hands[winner as usize].clone();
            if is_tsumo && let Some(pos) = eval_hand.iter().position(|&x| x == win_tid) {
                eval_hand.remove(pos);
            }
            let core_melds: Vec<_> = k.melds[winner as usize]
                .iter()
                .filter_map(|m| m.to_core_meld(winner, k.np))
                .collect();
            let seat_wind = (winner + k.np - k.oya) % k.np;
            // In Tenhou Sanma, robbing a Kita does NOT award the Chankan yaku!
            let is_chankan = !is_tsumo
                && matches!(
                    prev_kind,
                    Some(PendingCallKind::Kakan | PendingCallKind::Ankan)
                );
            let total_draws = k.normal_draws.len() + k.rinshan_draws.len();
            let max_draws = if k.is_sanma { 55 } else { 70 };
            let first_turn = !k.any_call_or_kita && k.discard_counts[winner as usize] == 0;
            let is_rinshan = is_tsumo && k.last_was_rinshan_draw;
            let cond = Conditions {
                tsumo: is_tsumo,
                riichi: k.riichi_declared[winner as usize],
                double_riichi: k.double_riichi[winner as usize],
                ippatsu: k.ippatsu[winner as usize],
                player_wind: Wind::from(seat_wind),
                round_wind: Wind::from(k.round_wind),
                chankan: is_chankan,
                haitei: is_tsumo && !is_rinshan && total_draws >= max_draws,
                houtei: !is_tsumo
                    && prev_kind == Some(PendingCallKind::Discard)
                    && total_draws >= max_draws,
                rinshan: is_rinshan,
                tsumo_first_turn: is_tsumo && first_turn,
                riichi_sticks: k.cur_sticks,
                honba: u32::from(k.honba),
                kita_count: k.kita_tids[winner as usize].len() as u8,
                is_sanma: k.is_sanma,
                num_players: k.np,
            };
            let wr = if k.is_sanma {
                HandEvaluator3P::with_rule(eval_hand.clone(), core_melds, k.rule).calc(
                    win_tid,
                    k.dora_indicators.clone(),
                    win_ura_vec.clone(),
                    Some(cond),
                )
            } else {
                HandEvaluator::with_rule(eval_hand.clone(), core_melds, k.rule).calc(
                    win_tid,
                    k.dora_indicators.clone(),
                    win_ura_vec.clone(),
                    Some(cond),
                )
            };

            let mut closed_counts = [0u8; 34];
            for &id in &eval_hand {
                closed_counts[(id >> 2) as usize] += 1;
            }
            closed_counts[(win_tid >> 2) as usize] += 1;
            let decomp =
                pack_winning_decomp(&closed_counts, &k.melds[winner as usize], win_tid >> 2);

            let deltas = parse_attr(inner, "sc")
                .map(|sc| parse_sc_deltas(sc, k.np as usize))
                .transpose()?
                .unwrap_or([0; 4]);
            for i in 0..(k.np as usize) {
                last_scores[i] = last_scores[i].saturating_add(deltas[i]);
            }
            k.cur_sticks = 0;

            let all_held: Vec<u8> = eval_hand
                .iter()
                .copied()
                .chain(std::iter::once(win_tid))
                .chain(k.melds[winner as usize].iter().flat_map(|m| {
                    let (tids, len, _) = m.unpack_tids();
                    tids[..len].to_vec()
                }))
                .collect();
            let kita_cnt = k.kita_tids[winner as usize].len() as u8;
            let aka_cnt = all_held
                .iter()
                .filter(|&&id| k.rule.is_aka_tile(id))
                .count() as u8;
            let dora_cnt = count_dora_hits(&all_held, kita_cnt, &k.dora_indicators, k.is_sanma);
            let ura_cnt = if k.rule.ura_dora_enabled && k.riichi_declared[winner as usize] {
                count_dora_hits(&all_held, kita_cnt, &win_ura_vec, k.is_sanma)
            } else {
                0
            };
            let yakuman_mult = compute_yakuman_mult(&wr, &k.rule);

            let sw = SettlementWin {
                winner,
                target,
                pao_seat: wr.pao_payer.unwrap_or(0xFF),
                han: wr.han.min(255) as u8,
                fu: wr.fu.min(255) as u8,
                yakuman_mult,
                dora_count: dora_cnt,
                aka_count: aka_cnt,
                ura_count: ura_cnt,
                kita_count: kita_cnt,
                win_tid,
                ura_tids: win_ura_tids,
                yaku_mask: YakuMask64::from_yaku_ids(&wr.yaku),
                decomp,
                deltas,
            };
            let s_idx =
                u8::try_from(k.settlements.len()).map_err(|_| "kyoku exceeds 255 settlements")?;
            k.settlements.push(KyokuSettlement::Win(sw));
            k.words.push(EventWord32::hora(winner, win_tid, s_idx));

            if let Some(owari) = parse_attr(inner, "owari") {
                final_scores_opt = parse_owari_scores(owari, k.np as usize).or(Some(last_scores));
            }
            continue;
        }

        if name == "RYUUKYOKU" {
            k.last_callable = None;
            k.last_was_rinshan_draw = false;
            let reason = parse_draw_reason(parse_attr(inner, "type"));
            let mut tenpai_mask = 0u8;
            let hai_keys = ["hai0", "hai1", "hai2", "hai3"];
            for (s, &key) in hai_keys.iter().enumerate().take(k.np as usize) {
                if parse_attr(inner, key).is_some_and(|h| !h.is_empty()) {
                    tenpai_mask |= 1u8 << s;
                }
            }
            let deltas = parse_attr(inner, "sc")
                .map(|sc| parse_sc_deltas(sc, k.np as usize))
                .transpose()?
                .unwrap_or([0; 4]);
            for i in 0..(k.np as usize) {
                last_scores[i] = last_scores[i].saturating_add(deltas[i]);
            }
            let mut nagashi_mask = 0u8;
            if reason == DrawReason::NagashiMangan {
                for (s, &d) in deltas.iter().enumerate().take(k.np as usize) {
                    if d > 0 {
                        nagashi_mask |= 1u8 << s;
                    }
                }
            }
            let sd = SettlementDraw {
                reason,
                tenpai_mask,
                nagashi_mask,
                deltas,
            };
            let s_idx =
                u8::try_from(k.settlements.len()).map_err(|_| "kyoku exceeds 255 settlements")?;
            k.settlements.push(KyokuSettlement::Draw(sd));
            k.words.push(EventWord32::ryukyoku(s_idx, reason));

            if let Some(owari) = parse_attr(inner, "owari") {
                final_scores_opt = parse_owari_scores(owari, k.np as usize).or(Some(last_scores));
            }
            continue;
        }

        // Draw (<T/U/V/W{tid}/>) and Discard (<D/E/F/G{tid}/>)
        if name.is_ascii() && name.len() >= 2 && name.as_bytes()[1..].iter().all(u8::is_ascii_digit)
        {
            let first = name.as_bytes()[0];
            if let Ok(raw_tid) = name[1..].parse::<u32>() {
                if let Some(actor_idx) = [b'T', b'U', b'V', b'W'].iter().position(|&c| c == first) {
                    let actor = checked_seat(actor_idx as u8, k.np, "draw")?;
                    let tid = checked_tid(raw_tid, k.is_sanma, "draw")?;
                    k.mark_used(tid, "draw")?;
                    let s = actor as usize;
                    k.hands[s].push(tid);
                    k.hands[s].sort_unstable();
                    k.last_draw[s] = Some(tid);
                    let is_rinshan = k.expect_rinshan;
                    k.expect_rinshan = false;
                    if is_rinshan {
                        k.rinshan_draws.push(tid);
                    } else {
                        k.normal_draws.push(tid);
                    }
                    k.last_was_rinshan_draw = is_rinshan;
                    k.last_callable = None;
                    k.last_kita_word_idx = None;
                    k.words.push(EventWord32::tsumo(actor, tid, is_rinshan));
                } else if let Some(actor_idx) =
                    [b'D', b'E', b'F', b'G'].iter().position(|&c| c == first)
                {
                    let actor = checked_seat(actor_idx as u8, k.np, "discard")?;
                    let tid = checked_tid(raw_tid, k.is_sanma, "discard")?;
                    let s = actor as usize;
                    let tsumogiri = k.last_draw[s] == Some(tid);
                    let hand_slot = k.take_from_hand(s, tid, "discard")? as u8;
                    let declares_riichi = k.pending_riichi[s];
                    k.pending_riichi[s] = false;
                    k.last_draw[s] = None;
                    k.last_was_rinshan_draw = false;
                    k.ippatsu[s] = false;
                    k.pending_riichi_ippatsu[s] = declares_riichi;
                    k.discard_counts[s] = k.discard_counts[s].saturating_add(1);
                    k.last_callable = Some((actor, tid, PendingCallKind::Discard));
                    k.last_kita_word_idx = None;
                    k.words.push(EventWord32::dahai(
                        actor,
                        tid,
                        tsumogiri,
                        declares_riichi,
                        hand_slot.min(15),
                        0,
                        0,
                    ));
                }
            }
        }
    }

    if let Some(last) = active.take() {
        kyokus.push(last.finalize()?);
    }
    if kyokus.is_empty() {
        return Err("mjlog XML contains no INIT kyokus".into());
    }

    let np = inferred_np.unwrap_or(4);
    let status = if final_scores_opt.is_some() {
        BkrStatus::Completed
    } else {
        BkrStatus::Aborted
    };
    let final_scores = final_scores_opt.unwrap_or([0; 4]);
    let mut final_ranks = [0u8; 4];
    if status == BkrStatus::Completed {
        let (ranks_0, _) = eff_rule.compute_ranks_and_payoffs(&final_scores[..(np as usize)]);
        for (s, rk) in ranks_0.into_iter().enumerate() {
            final_ranks[s] = (rk + 1) as u8;
        }
    }

    let metadata = go_type.map(|gt| {
        serde_json::json!({
            "source": "tenhou",
            "go_type": gt.raw,
            "room_tier": gt.room_tier.as_str(),
            "is_soku": gt.is_soku,
        })
    });
    let mut doc = BkrDocument {
        game_mode,
        status,
        config,
        started_at_ms: 0,
        ended_at_ms: 0,
        seed: 0,
        seat_dice: [1, 1],
        rule: eff_rule,
        metadata,
        kyokus,
        final_scores,
        final_ranks,
        sidecar: Vec::new(),
    };
    if doc.config.include_sidecar {
        doc.sidecar = doc.materialize_sidecar_frames(doc.config.sidecar_preserves_aka)?;
    }
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bkr::{BkrTableState, EventOpcode};

    /// Synthetic Tenhou Hanchan Red-Dora Sanma XML exercising:
    /// - `<GO type="185"/>` (`0xB9` = Houou + Sanma + Hanchan + Red-Dora + Kuitan)
    /// - 108-tile pool (1m/9m, 1p-9p incl 0p=52, 1s-9s incl 0s=88, honors incl North=120..123)
    /// - Riichi + unrobbed Kita (must clear ippatsu on RinshanTsumo) + Pon + Kakan + KitaRobbed
    fn sample_sanma_mjlog_xml() -> &'static str {
        // Seat 0 (oya): 1m(0,1), 9m(32,33), 1p(36,37), 2p(40), 3p(44), 5pr(52), 6p(56), 7p(60), 1s(72), N(120)
        // Seat 1:       2p(41), 3p(45), 4p(48), 5p(53), 6p(57), 7p(61), 2s(76), 3s(80), 4s(84), 5sr(88), 6s(92), 7s(96), E(108)
        // Seat 2:       1p(38,39), 9p(68,69), 1s(73,74), 9s(104,105), S(112,113), W(116,117), P(124)
        // Dora ind: 1m(2) -> 9m is dora!
        // Draws:
        //  T109 (seat 0 draws E(109)), D109 (tsumogiri)
        //  U108? no 108 used -> U110 (seat 1 draws E(110)), REACH step=1 who=1, E110 (riichi discard), REACH step=2 who=1
        //  V121 (seat 2 draws N(121)), N who=2 m=(121<<8)|32 (Kita 121), V125 (rinshan draw P(125) -> breaks seat 1 ippatsu!), F125
        //  T3 (seat 0 draws 1m(3)), D0 (discard 1m(0))
        //  U111 (seat 1 draws E(111)), AGARI tsumo seat 1!
        r#"<mjloggm ver="2.3">
<SHUFFLE seed="mt19937ar-sha512-n288-base64,0"/>
<GO type="184" lobby="0"/>
<UN n0="A" n1="B" n2="C" n3="" dan="18,18,18,0" rate="2100.0,2100.0,2100.0,1500.0" sx="M,M,M,M"/>
<TAIKYOKU oya="0"/>
<INIT seed="0,0,0,1,2,2" ten="350,350,350,0" oya="0" hai0="0,1,32,33,36,37,40,44,52,56,60,72,120" hai1="41,45,48,53,57,61,76,80,84,88,92,96,108" hai2="38,39,68,69,73,74,104,105,112,113,116,117,124"/>
<T109/><D109/>
<U110/><REACH who="1" step="1"/><E110/><REACH who="1" step="2"/>
<V121/><N who="2" m="31008"/><V125/><F125/>
<T3/><D0/>
<U111/>
<AGARI ba="0,1" hai="41,45,48,53,57,61,76,80,84,88,92,96,108,111" machi="111" ten="30,8000,1" yaku="1,1,0,1,52,1,54,1" doraHai="2" doraHaiUra="118" who="1" fromWho="1" sc="350,-40,340,70,350,-20,0,0" owari="310,-19.0,410,31.0,330,-12.0"/>
</mjloggm>"#
    }

    #[test]
    fn tenhou_direct_sanma_hanchan_aka_parses_bkr1_and_kita_breaks_ippatsu() {
        let gt = parse_tenhou_go_type(sample_sanma_mjlog_xml()).unwrap();
        assert!(gt.is_tenhou_sanma_hanchan_aka());
        assert_eq!(gt.room_tier, TenhouRoomTier::Houou);
        assert_eq!(gt.game_mode(), 5);

        let doc = tenhou_xml_to_bkr_sanma_hanchan_aka(
            sample_sanma_mjlog_xml(),
            BkrRecorderConfig::compact_selfplay(),
        )
        .unwrap();
        assert_eq!(doc.num_players(), 3);
        assert_eq!(doc.game_mode, 5);
        assert_eq!(doc.status, BkrStatus::Completed);
        assert_eq!(doc.final_scores, [31_000, 41_000, 33_000, 0]);
        assert_eq!(doc.kyokus.len(), 1);
        let k = &doc.kyokus[0];
        assert_eq!(k.wall_tids.len(), 108);
        assert_eq!(k.cut_dice, [2, 3]);

        // Round-trip binary BKR1 container + SHA-256 seal
        let bytes = doc.to_bytes().unwrap();
        let decoded = BkrDocument::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, doc);

        // Replay via BkrTableState and verify Kita breaks seat 1's ippatsu ONLY after RinshanTsumo!
        let kf = decoded.kyokus[0].build_keyframe(3, &decoded.rule).unwrap();
        let mut st = BkrTableState::from_keyframe(3, decoded.rule, 0, &kf);
        assert_eq!(st.live_wall_remaining, 55);

        let mut saw_kita = false;
        let mut saw_rinshan_after_kita = false;
        for &w in &decoded.kyokus[0].events {
            st.step_word(w, &decoded.kyokus[0].settlements).unwrap();
            if w.opcode() == EventOpcode::Kita {
                saw_kita = true;
                assert_eq!(st.kita_counts[2], 1);
                // Immediately after Kita (before RinshanTsumo), seat 1's ippatsu is still preserved for KitaRobbed check!
                assert_eq!(st.riichi_state[1], 3);
                assert!(st.pending_kita_break_ippatsu);
            } else if saw_kita && !saw_rinshan_after_kita && w.opcode() == EventOpcode::RinshanTsumo
            {
                saw_rinshan_after_kita = true;
                // Once RinshanTsumo lands, Kita succeeded -> ippatsu MUST be broken (`3 -> 2`) and post-kita discard flagged!
                assert_eq!(st.riichi_state[1], 2);
                assert!(!st.pending_kita_break_ippatsu);
                assert!(st.any_call_or_kita);
                assert!(st.is_post_kita_discard[2]);
            }
        }
        assert!(saw_kita && saw_rinshan_after_kita);
    }

    #[test]
    fn tenhou_direct_rejects_non_hanchan_or_yonma_in_strict_sanma_mode() {
        // type=169 = 0xA9 (4P Houou Hanchan Aka) -> must be rejected by strict Sanma parser
        let yonma_xml = r#"<mjloggm><GO type="169"/><INIT seed="0,0,0,0,0,0" ten="250,250,250,250" oya="0" hai0="0,1,2,3,4,5,6,7,8,9,10,11,12" hai1="13,14,15,16,17,18,19,20,21,22,23,24,25" hai2="26,27,28,29,30,31,32,33,34,35,36,37,38" hai3="39,40,41,42,43,44,45,46,47,48,49,50,51"/></mjloggm>"#;
        assert!(
            tenhou_xml_to_bkr_sanma_hanchan_aka(yonma_xml, BkrRecorderConfig::compact_selfplay())
                .is_err()
        );
        // type=176 = 0xB0 (3P Tonpuusen East-only) -> must be rejected
        let east_sanma = sample_sanma_mjlog_xml().replace(r#"type="184""#, r#"type="176""#);
        assert!(
            tenhou_xml_to_bkr_sanma_hanchan_aka(&east_sanma, BkrRecorderConfig::compact_selfplay())
                .is_err()
        );
        // type=186 = 0xBA (3P Hanchan NO red-dora) -> must be rejected
        let no_aka_sanma = sample_sanma_mjlog_xml().replace(r#"type="184""#, r#"type="186""#);
        assert!(
            tenhou_xml_to_bkr_sanma_hanchan_aka(
                &no_aka_sanma,
                BkrRecorderConfig::compact_selfplay()
            )
            .is_err()
        );
    }

    #[test]
    fn fallback_tenhou_source_maps_3p_kamicha_without_self_targeting() {
        assert_eq!(fallback_tenhou_source(0, 1, 3), Ok(1));
        assert_eq!(fallback_tenhou_source(0, 3, 3), Ok(2));
        assert_eq!(fallback_tenhou_source(2, 1, 3), Ok(0));
        assert_eq!(fallback_tenhou_source(2, 3, 3), Ok(1));
        assert!(fallback_tenhou_source(0, 2, 3).is_err());
        assert!(fallback_tenhou_source(0, 0, 3).is_err());
    }

    #[test]
    fn tenhou_direct_preserves_double_riichi_when_declaration_discard_is_called() {
        // Seat 0 declares double riichi on turn 1 discarding E(108); seat 2 calls Pon on E(108)
        // before <REACH who="0" step="2"/>; seat 0 then draws its winning 9m(33).
        // Pon code: base_kind=27 (E), unused=3 (tid 111 excluded), r=0 (tid 108), from_rel=1 -> t=27*3+0=81 -> (81<<9)|(3<<5)|(1<<3)|1 = 41577.
        let xml = concat!(
            r#"<mjloggm ver="2.3">"#,
            r#"<GO type="184" lobby="0"/>"#,
            r#"<INIT seed="0,0,0,0,0,2" ten="350,350,350,0" oya="0" "#,
            r#"hai0="36,40,44,48,52,56,60,64,68,72,76,80,32" "#,
            r#"hai1="37,41,45,49,53,57,61,65,69,73,77,81,112" "#,
            r#"hai2="109,110,113,114,116,117,120,121,124,125,128,129,84"/>"#,
            r#"<T108/><REACH who="0" step="1"/><D108/>"#,
            r#"<N who="2" m="41577"/>"#,
            r#"<REACH who="0" step="2"/>"#,
            r#"<F84/>"#,
            r#"<T33/>"#,
            r#"<AGARI ba="0,1" machi="33" doraHai="2" doraHaiUra="118" who="0" fromWho="0" sc="340,120,350,-60,350,-60,0,0" owari="460,26.0,290,-11.0,290,-15.0"/>"#,
            r#"</mjloggm>"#,
        );
        let doc = tenhou_xml_to_bkr_direct(xml, BkrRecorderConfig::compact_selfplay()).unwrap();
        let KyokuSettlement::Win(sw) = doc.kyokus[0].settlements[0] else {
            panic!("expected Win settlement");
        };
        assert_ne!(
            sw.yaku_mask.0 & (1u64 << arena_lut::yaku::ID_DOUBLE_RIICHI),
            0
        );
        assert_eq!(sw.yaku_mask.0 & (1u64 << arena_lut::yaku::ID_IPPATSU), 0);
        // Indicator 1m(2) -> dora 9m (seat 0 holds 32 and 33 = 2 dora hits); ura indicator W(118) -> N (0 hits).
        assert_eq!(sw.dora_count, 2);
        assert_eq!(sw.ura_count, 0);

        let kf = doc.kyokus[0].build_keyframe(3, &doc.rule).unwrap();
        let mut st = BkrTableState::from_keyframe(3, doc.rule, 0, &kf);
        for &w in &doc.kyokus[0].events {
            st.step_word(w, &doc.kyokus[0].settlements).unwrap();
            if w.opcode() == EventOpcode::RiichiAccepted {
                assert_eq!(st.riichi_state[0], 2);
            }
        }
    }
}
