//! Causal half-game opponent behaviour tally (`StyleTally` -> `opp_hist [3, 32]`).
use crate::schema::{CacheError, Result, TileFace, require};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const OPP_HIST_DIM: usize = 32;
pub const TALLY_DIM: usize = 21;
/// Independent non-zero `opp_hist` channels (`ch 27 == ch 0`; `8, 18, 20..=25, 30, 31 == 0`).
pub const OPP_HIST_ACTIVE_DIM: usize = 21;
pub const OPP_HIST_ACTIVE_COLS: [usize; OPP_HIST_ACTIVE_DIM] = [
    0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 26, 28, 29,
];

const LN_201: f32 = 5.303_304_5; // ln(1 + 200)

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "[i64; TALLY_DIM]", into = "[i64; TALLY_DIM]")]
pub struct StyleTally {
    pub hands: u32,
    pub discards: u32,
    pub tedashi: u32,
    pub tsumogiri: u32,
    pub melds: u32,
    pub early_melds: u32,
    pub late_melds: u32,
    pub kans: u32,
    pub riichi: u32,
    pub riichi_turn_sum: u32,
    pub riichi_wins: u32,
    pub facing_riichi_discards: u32,
    pub pushes: u32,
    pub folds: u32,
    pub ron_wins: u32,
    pub tsumo_wins: u32,
    pub deal_ins: u32,
    pub win_turn_sum: u32,
    pub win_pt_sum: i64,
    pub deal_in_pt_sum: i64,
    pub score_delta_sum: i64,
}

impl StyleTally {
    #[inline]
    pub fn to_i64_array(self) -> [i64; TALLY_DIM] {
        [
            i64::from(self.hands),
            i64::from(self.discards),
            i64::from(self.tedashi),
            i64::from(self.tsumogiri),
            i64::from(self.melds),
            i64::from(self.early_melds),
            i64::from(self.late_melds),
            i64::from(self.kans),
            i64::from(self.riichi),
            i64::from(self.riichi_turn_sum),
            i64::from(self.riichi_wins),
            i64::from(self.facing_riichi_discards),
            i64::from(self.pushes),
            i64::from(self.folds),
            i64::from(self.ron_wins),
            i64::from(self.tsumo_wins),
            i64::from(self.deal_ins),
            i64::from(self.win_turn_sum),
            self.win_pt_sum,
            self.deal_in_pt_sum,
            self.score_delta_sum,
        ]
    }

    pub fn from_i64_array(c: [i64; TALLY_DIM]) -> Result<Self> {
        let u = |idx: usize, name: &str| -> Result<u32> {
            u32::try_from(c[idx])
                .map_err(|_| CacheError(format!("StyleTally.{name} out of u32 domain: {}", c[idx])))
        };
        let t = Self {
            hands: u(0, "hands")?,
            discards: u(1, "discards")?,
            tedashi: u(2, "tedashi")?,
            tsumogiri: u(3, "tsumogiri")?,
            melds: u(4, "melds")?,
            early_melds: u(5, "early_melds")?,
            late_melds: u(6, "late_melds")?,
            kans: u(7, "kans")?,
            riichi: u(8, "riichi")?,
            riichi_turn_sum: u(9, "riichi_turn_sum")?,
            riichi_wins: u(10, "riichi_wins")?,
            facing_riichi_discards: u(11, "facing_riichi_discards")?,
            pushes: u(12, "pushes")?,
            folds: u(13, "folds")?,
            ron_wins: u(14, "ron_wins")?,
            tsumo_wins: u(15, "tsumo_wins")?,
            deal_ins: u(16, "deal_ins")?,
            win_turn_sum: u(17, "win_turn_sum")?,
            win_pt_sum: c[18],
            deal_in_pt_sum: c[19],
            score_delta_sum: c[20],
        };
        t.validate()?;
        Ok(t)
    }

    pub fn validate(&self) -> Result<()> {
        require(
            self.tedashi.checked_add(self.tsumogiri) == Some(self.discards),
            "StyleTally tedashi + tsumogiri != discards",
        )?;
        require(
            self.pushes.checked_add(self.folds) == Some(self.facing_riichi_discards),
            "StyleTally pushes + folds != facing_riichi_discards",
        )?;
        require(
            self.early_melds <= self.melds && self.late_melds <= self.melds,
            "StyleTally early/late melds exceed melds",
        )?;
        let wins = self
            .ron_wins
            .checked_add(self.tsumo_wins)
            .ok_or_else(|| CacheError("StyleTally wins overflow".into()))?;
        require(
            self.riichi_wins <= wins,
            "StyleTally riichi_wins exceeds total wins",
        )?;
        require(
            self.win_pt_sum >= 0 && self.deal_in_pt_sum >= 0,
            "StyleTally point sums must be nonnegative",
        )?;
        Ok(())
    }

    #[inline]
    pub fn note_discard(
        &mut self,
        tedashi: bool,
        facing_riichi: bool,
        own_riichi: bool,
        is_push: bool,
    ) {
        self.discards += 1;
        if tedashi {
            self.tedashi += 1;
        } else {
            self.tsumogiri += 1;
        }
        if facing_riichi && !own_riichi {
            self.facing_riichi_discards += 1;
            if is_push {
                self.pushes += 1;
            } else {
                self.folds += 1;
            }
        }
    }

    #[inline]
    pub fn note_meld(&mut self, turn: u32, kan: bool) {
        self.melds += 1;
        if kan {
            self.kans += 1;
        }
        if turn <= 6 {
            self.early_melds += 1;
        }
        if turn >= 10 {
            self.late_melds += 1;
        }
    }

    #[inline]
    pub fn note_win(&mut self, turn: u32, pt: i64, ron: bool, in_riichi: bool) {
        if ron {
            self.ron_wins += 1;
        } else {
            self.tsumo_wins += 1;
        }
        if in_riichi {
            self.riichi_wins += 1;
        }
        self.win_turn_sum += turn;
        self.win_pt_sum += pt.max(0);
    }
}

impl From<StyleTally> for [i64; TALLY_DIM] {
    fn from(t: StyleTally) -> Self {
        t.to_i64_array()
    }
}

impl TryFrom<[i64; TALLY_DIM]> for StyleTally {
    type Error = CacheError;
    fn try_from(c: [i64; TALLY_DIM]) -> Result<Self> {
        Self::from_i64_array(c)
    }
}

#[inline]
fn rate(n: u64, d: u64) -> f32 {
    if d == 0 {
        0.0
    } else {
        ((n as f64) / (d as f64)) as f32
    }
}

pub fn opp_hist_row(t: &StyleTally) -> [f32; OPP_HIST_DIM] {
    let wins = u64::from(t.ron_wins) + u64::from(t.tsumo_wins);
    let facing = u64::from(t.pushes) + u64::from(t.folds);
    let discards = u64::from(t.discards);
    let melds = u64::from(t.melds);
    let riichi = u64::from(t.riichi);
    let deal_ins = u64::from(t.deal_ins);
    let hands = u64::from(t.hands);
    let mut row = [0.0f32; OPP_HIST_DIM];
    row[0] = ((1.0 + t.discards as f64).ln() as f32 / LN_201).clamp(0.0, 1.0);
    row[1] = rate(melds, discards);
    row[2] = rate(riichi, discards);
    row[3] = rate(u64::from(t.pushes), facing);
    row[4] = rate(u64::from(t.ron_wins), wins.max(1));
    row[5] = rate(u64::from(t.tsumo_wins), wins.max(1));
    row[6] = rate(deal_ins, wins.saturating_add(deal_ins));
    row[7] = rate(u64::from(t.folds), facing);
    row[8] = 0.0;
    row[9] = (t.win_pt_sum.max(0) as f64 / (wins.max(1) as f64 * 8000.0)).clamp(0.0, 1.0) as f32;
    row[10] =
        (t.deal_in_pt_sum.max(0) as f64 / (deal_ins.max(1) as f64 * 8000.0)).clamp(0.0, 1.0) as f32;
    row[11] = rate(u64::from(t.win_turn_sum), wins.max(1).saturating_mul(18)).clamp(0.0, 1.0);
    row[12] = rate(
        u64::from(t.riichi_turn_sum),
        riichi.max(1).saturating_mul(18),
    )
    .clamp(0.0, 1.0);
    row[13] = rate(discards, hands.max(1).saturating_mul(18)).clamp(0.0, 1.0);
    row[14] = rate(u64::from(t.tedashi), discards);
    row[15] = rate(u64::from(t.tsumogiri), discards);
    row[16] = rate(u64::from(t.early_melds), melds.max(1));
    row[17] = rate(u64::from(t.late_melds), melds.max(1));
    row[18] = 0.0;
    row[19] = rate(u64::from(t.kans), discards);
    row[26] = rate(u64::from(t.riichi_wins), riichi.max(1));
    row[27] = row[0];
    row[28] = (t.score_delta_sum as f64 / (hands.max(1) as f64 * 8000.0)).clamp(-1.0, 1.0) as f32;
    row[29] = (hands as f64 / 12.0).clamp(0.0, 1.0) as f32;
    row
}

#[inline]
pub fn pack_opp_hist_active21(row: &[f32; OPP_HIST_DIM]) -> [f32; OPP_HIST_ACTIVE_DIM] {
    std::array::from_fn(|k| row[OPP_HIST_ACTIVE_COLS[k]])
}

#[derive(Clone, Debug)]
pub struct StyleTallyTracker {
    started: bool,
    complete: bool,
    completed_hands: u16,
    tallies: [StyleTally; 4],
    prior_tallies: [StyleTally; 4],
    hand_start: [i32; 4],
    river_len: [u32; 4],
    riichi_abs: [bool; 4],
    riichi_active: [bool; 4],
    pending_reach_decl: [bool; 4],
    river_sets: [[bool; 34]; 4],
    passed_after_r: [[bool; 34]; 4],
}

impl Default for StyleTallyTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl StyleTallyTracker {
    pub fn new() -> Self {
        Self {
            started: false,
            complete: false,
            completed_hands: 0,
            tallies: [StyleTally::default(); 4],
            prior_tallies: [StyleTally::default(); 4],
            hand_start: [25_000; 4],
            river_len: [0; 4],
            riichi_abs: [false; 4],
            riichi_active: [false; 4],
            pending_reach_decl: [false; 4],
            river_sets: [[false; 34]; 4],
            passed_after_r: [[false; 34]; 4],
        }
    }

    pub fn invalidate(&mut self) {
        self.complete = false;
    }

    pub fn is_complete(&self) -> bool {
        self.started && self.complete
    }

    pub fn completed_hands(&self) -> Option<u8> {
        self.is_complete()
            .then(|| self.completed_hands.min(254) as u8)
    }

    pub fn opp_tallies(&self, viewer: usize) -> Option<[StyleTally; 3]> {
        if !self.is_complete() || viewer >= 4 {
            return None;
        }
        Some(std::array::from_fn(|i| self.tallies[(viewer + i + 1) % 4]))
    }

    pub fn opp_prior_tallies(&self, viewer: usize) -> Option<[StyleTally; 3]> {
        if !self.is_complete() || viewer >= 4 {
            return None;
        }
        Some(std::array::from_fn(|i| {
            self.prior_tallies[(viewer + i + 1) % 4]
        }))
    }

    pub fn opp_hist(&self, viewer: usize) -> Option<[[f32; OPP_HIST_DIM]; 3]> {
        self.opp_tallies(viewer)
            .map(|ts| ts.map(|t| opp_hist_row(&t)))
    }

    pub fn opp_hist_prior(&self, viewer: usize) -> Option<[[f32; OPP_HIST_DIM]; 3]> {
        self.opp_prior_tallies(viewer)
            .map(|ts| ts.map(|t| opp_hist_row(&t)))
    }

    pub fn on_start_kyoku(&mut self, round_wind: u8, kyoku: u8, honba: u32, scores: [i32; 4]) {
        if self.started && self.complete {
            self.completed_hands = self.completed_hands.saturating_add(1);
            for (seat, tally) in self.tallies.iter_mut().enumerate() {
                tally.score_delta_sum += i64::from(scores[seat]) - i64::from(self.hand_start[seat]);
            }
        }
        if round_wind == 0 && kyoku == 1 && honba == 0 {
            self.tallies = [StyleTally::default(); 4];
            self.completed_hands = 0;
            self.complete = true;
        } else if !self.started {
            self.complete = false;
        }
        self.prior_tallies = self.tallies;
        for t in &mut self.tallies {
            t.hands += 1;
        }
        self.hand_start = scores;
        self.river_len = [0; 4];
        self.riichi_abs = [false; 4];
        self.riichi_active = [false; 4];
        self.pending_reach_decl = [false; 4];
        self.river_sets = [[false; 34]; 4];
        self.passed_after_r = [[false; 34]; 4];
        self.started = true;
    }

    pub fn on_reach(&mut self, actor: usize) {
        if actor < 4 {
            self.pending_reach_decl[actor] = true;
        }
    }

    pub fn on_reach_accepted(&mut self, actor: usize) {
        if actor < 4 {
            self.riichi_abs[actor] = true;
            self.riichi_active[actor] = true;
            self.pending_reach_decl[actor] = false;
            let turn = self.river_len[actor];
            self.tallies[actor].riichi += 1;
            self.tallies[actor].riichi_turn_sum += turn;
        }
    }

    pub fn on_discard(&mut self, actor: usize, face: TileFace, tsumogiri: bool) {
        if actor >= 4 {
            return;
        }
        let t34 = face.tile_type().index();
        let rdecl = self.pending_reach_decl[actor];
        let other_r = (0..4)
            .filter(|&o| o != actor && self.riichi_active[o])
            .count();
        let safe_cnt = (0..4)
            .filter(|&o| {
                o != actor
                    && self.riichi_active[o]
                    && (self.river_sets[o][t34] || self.passed_after_r[o][t34])
            })
            .count();
        let last_discard_pushed = other_r > 0 && safe_cnt < other_r;
        if rdecl {
            self.riichi_abs[actor] = true;
        }
        let facing = (0..4).any(|o| o != actor && self.riichi_abs[o]);
        let own = self.riichi_abs[actor] && !rdecl;
        let is_push = rdecl || last_discard_pushed;
        self.tallies[actor].note_discard(!tsumogiri, facing, own, is_push);

        self.river_len[actor] += 1;
        self.river_sets[actor][t34] = true;
        for other in 0..4 {
            if other != actor && self.riichi_active[other] {
                self.passed_after_r[other][t34] = true;
            }
        }
        if rdecl {
            self.riichi_active[actor] = true;
        }
    }

    pub fn on_meld(&mut self, actor: usize, is_kan: bool) {
        if actor < 4 {
            let turn = self.river_len[actor];
            self.tallies[actor].note_meld(turn, is_kan);
        }
    }

    pub fn on_kakan(&mut self, actor: usize) {
        if actor < 4 {
            self.tallies[actor].kans += 1;
        }
    }

    pub fn on_hora(
        &mut self,
        actor: usize,
        target: Option<usize>,
        actor_delta: i64,
        target_delta: i64,
    ) {
        if actor >= 4 {
            return;
        }
        let turn = self.river_len[actor];
        let ron = target.is_some_and(|t| t < 4 && t != actor);
        let in_riichi = self.riichi_abs[actor];
        self.tallies[actor].note_win(turn, actor_delta, ron, in_riichi);
        if ron && let Some(t) = target {
            self.tallies[t].deal_ins = self.tallies[t].deal_ins.saturating_add(1);
            self.tallies[t].deal_in_pt_sum = self.tallies[t]
                .deal_in_pt_sum
                .saturating_add(target_delta.saturating_neg().max(0));
        }
    }

    pub fn on_end_game(&mut self, final_scores: [i32; 4]) {
        if self.started && self.complete {
            for (seat, tally) in self.tallies.iter_mut().enumerate() {
                tally.score_delta_sum +=
                    i64::from(final_scores[seat]) - i64::from(self.hand_start[seat]);
            }
        }
    }

    pub fn observe_mjai(&mut self, ev: &Value) -> Result<()> {
        let kind = ev.get("type").and_then(Value::as_str).unwrap_or_default();
        let seat_opt = |name: &str| -> Option<usize> {
            ev.get(name)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v < 4)
        };
        match kind {
            "start_game" => {
                *self = Self::new();
            }
            "start_kyoku" => {
                let bakaze = match ev.get("bakaze").and_then(Value::as_str).unwrap_or("E") {
                    "E" => 0u8,
                    "S" => 1u8,
                    "W" => 2u8,
                    "N" => 3u8,
                    other => return Err(CacheError(format!("unsupported bakaze {other}"))),
                };
                let kyoku = ev
                    .get("kyoku")
                    .and_then(Value::as_u64)
                    .filter(|&k| (1..=4).contains(&k))
                    .ok_or_else(|| CacheError("invalid start_kyoku.kyoku".into()))?
                    as u8;
                let honba = ev
                    .get("honba")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| CacheError("missing start_kyoku.honba".into()))?
                    as u32;
                let scores_arr = ev
                    .get("scores")
                    .and_then(Value::as_array)
                    .filter(|a| a.len() == 4)
                    .ok_or_else(|| CacheError("invalid start_kyoku.scores".into()))?;
                let mut scores = [0i32; 4];
                for (idx, val) in scores_arr.iter().enumerate() {
                    scores[idx] = val
                        .as_i64()
                        .ok_or_else(|| CacheError("non-integer score".into()))?
                        as i32;
                }
                self.on_start_kyoku(bakaze, kyoku, honba, scores);
            }
            "reach" => {
                if let Some(a) = seat_opt("actor") {
                    self.on_reach(a);
                }
            }
            "reach_accepted" => {
                if let Some(a) = seat_opt("actor") {
                    self.on_reach_accepted(a);
                }
            }
            "dahai" => {
                if let Some(a) = seat_opt("actor") {
                    let pai = ev
                        .get("pai")
                        .and_then(Value::as_str)
                        .ok_or_else(|| CacheError("missing dahai.pai".into()))?;
                    let face = parse_mjai_face(pai)?;
                    let tsumogiri = ev
                        .get("tsumogiri")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    self.on_discard(a, face, tsumogiri);
                }
            }
            "chi" | "pon" | "daiminkan" | "ankan" => {
                if let Some(a) = seat_opt("actor") {
                    self.on_meld(a, kind == "daiminkan" || kind == "ankan");
                }
            }
            "kakan" => {
                if let Some(a) = seat_opt("actor") {
                    self.on_kakan(a);
                }
            }
            "hora" => {
                if let Some(a) = seat_opt("actor") {
                    let target = seat_opt("target");
                    let deltas = ev.get("deltas").and_then(Value::as_array);
                    let actor_delta = deltas
                        .and_then(|d| d.get(a))
                        .and_then(Value::as_i64)
                        .unwrap_or(0);
                    let target_delta = target
                        .and_then(|t| deltas.and_then(|d| d.get(t)).and_then(Value::as_i64))
                        .unwrap_or(0);
                    self.on_hora(a, target, actor_delta, target_delta);
                }
            }
            _ => {}
        }
        Ok(())
    }
}

pub fn parse_mjai_face(pai: &str) -> Result<TileFace> {
    let idx: u8 = match pai {
        "1m" => 0,
        "2m" => 1,
        "3m" => 2,
        "4m" => 3,
        "5m" => 4,
        "6m" => 5,
        "7m" => 6,
        "8m" => 7,
        "9m" => 8,
        "1p" => 9,
        "2p" => 10,
        "3p" => 11,
        "4p" => 12,
        "5p" => 13,
        "6p" => 14,
        "7p" => 15,
        "8p" => 16,
        "9p" => 17,
        "1s" => 18,
        "2s" => 19,
        "3s" => 20,
        "4s" => 21,
        "5s" => 22,
        "6s" => 23,
        "7s" => 24,
        "8s" => 25,
        "9s" => 26,
        "E" | "1z" => 27,
        "S" | "2z" => 28,
        "W" | "3z" => 29,
        "N" | "4z" => 30,
        "P" | "5z" => 31,
        "F" | "6z" => 32,
        "C" | "7z" => 33,
        "5mr" | "0m" => 34,
        "5pr" | "0p" => 35,
        "5sr" | "0s" => 36,
        _ => return Err(CacheError(format!("unknown MJAI tile {pai}"))),
    };
    TileFace::new(idx)
}

pub use crate::sanma_schema::{OPP_HIST_SANMA_ACTIVE_COLS, OPP_HIST_SANMA_ACTIVE_DIM};

pub const TALLY_SANMA_DIM: usize = TALLY_DIM + 5;

/// Causal 3-player Sanma opponent behaviour tally (`StyleTally` + 4 Kita/high-threat behavioral fields).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StyleTallySanma {
    pub base: StyleTally,
    pub kitas: u32,
    pub north_discards: u32,
    pub late_kitas: u32,
    pub facing_high_kita_discards: u32,
    pub facing_high_kita_pushes: u32,
}

impl StyleTallySanma {
    #[inline]
    pub fn to_i64_array(self) -> [i64; TALLY_SANMA_DIM] {
        let base = self.base.to_i64_array();
        let mut out = [0i64; TALLY_SANMA_DIM];
        out[..TALLY_DIM].copy_from_slice(&base);
        out[TALLY_DIM] = i64::from(self.kitas);
        out[TALLY_DIM + 1] = i64::from(self.north_discards);
        out[TALLY_DIM + 2] = i64::from(self.late_kitas);
        out[TALLY_DIM + 3] = i64::from(self.facing_high_kita_discards);
        out[TALLY_DIM + 4] = i64::from(self.facing_high_kita_pushes);
        out
    }

    pub fn to_opp_hist_row(&self) -> [f32; OPP_HIST_DIM] {
        let mut row = opp_hist_row(&self.base);
        let hands = u64::from(self.base.hands).max(1);
        let kitas = u64::from(self.kitas);
        let north_vis = kitas.saturating_add(u64::from(self.north_discards));
        // Populate 4 previously reserved zero channels (`8, 18, 20, 21`):
        row[8] = (kitas as f64 / (hands as f64 * 2.0)).clamp(0.0, 1.0) as f32; // kita_per_hand
        row[18] = rate(u64::from(self.north_discards), north_vis); // north_discard_ratio
        row[20] = rate(u64::from(self.late_kitas), kitas); // late_kita_ratio (turn >= 6)
        row[21] = rate(
            u64::from(self.facing_high_kita_pushes),
            u64::from(self.facing_high_kita_discards),
        ); // high_kita_push_rate
        row
    }
}

#[inline]
pub fn pack_opp_hist_active25(row: &[f32; OPP_HIST_DIM]) -> [f32; OPP_HIST_SANMA_ACTIVE_DIM] {
    std::array::from_fn(|k| row[OPP_HIST_SANMA_ACTIVE_COLS[k]])
}

/// Zero-JSON causal 3-player style tracker driven directly by `EventWord32` + `BkrTableState`.
#[derive(Clone, Debug)]
pub struct StyleTallyTrackerSanma {
    started: bool,
    complete: bool,
    invalidated: bool,
    completed_hands: u16,
    tallies: [StyleTallySanma; 3],
    prior_tallies: [StyleTallySanma; 3],
    hand_start: [i32; 3],
    river_len: [u32; 3],
    riichi_active: [bool; 3],
    pending_riichi_turn: [Option<u32>; 3],
    river_sets: [[bool; 34]; 3],
    passed_after_r: [[bool; 34]; 3],
    kita_counts: [u8; 3],
}

impl Default for StyleTallyTrackerSanma {
    fn default() -> Self {
        Self::new()
    }
}

impl StyleTallyTrackerSanma {
    pub fn new() -> Self {
        Self {
            started: false,
            complete: false,
            invalidated: false,
            completed_hands: 0,
            tallies: [StyleTallySanma::default(); 3],
            prior_tallies: [StyleTallySanma::default(); 3],
            hand_start: [35_000; 3],
            river_len: [0; 3],
            riichi_active: [false; 3],
            pending_riichi_turn: [None; 3],
            river_sets: [[false; 34]; 3],
            passed_after_r: [[false; 34]; 3],
            kita_counts: [0; 3],
        }
    }

    pub fn invalidate(&mut self) {
        self.invalidated = true;
        self.complete = false;
    }

    pub fn is_complete(&self) -> bool {
        self.started && self.complete && !self.invalidated
    }

    pub fn completed_hands(&self) -> Option<u8> {
        self.is_complete()
            .then(|| self.completed_hands.min(254) as u8)
    }

    pub fn opp_tallies(&self, viewer: usize) -> Option<[StyleTallySanma; 2]> {
        if !self.is_complete() || viewer >= 3 {
            return None;
        }
        Some([
            self.tallies[(viewer + 1) % 3],
            self.tallies[(viewer + 2) % 3],
        ])
    }

    pub fn opp_prior_tallies(&self, viewer: usize) -> Option<[StyleTallySanma; 2]> {
        if !self.is_complete() || viewer >= 3 {
            return None;
        }
        Some([
            self.prior_tallies[(viewer + 1) % 3],
            self.prior_tallies[(viewer + 2) % 3],
        ])
    }

    pub fn on_kyoku_start(&mut self, start_scores: &[i32; 4]) {
        if !self.started {
            self.started = true;
            if !self.invalidated {
                self.complete = true;
            }
        }
        self.prior_tallies = self.tallies;
        for (s, tally) in self.tallies.iter_mut().enumerate() {
            tally.base.hands = tally.base.hands.saturating_add(1);
            self.hand_start[s] = start_scores[s];
        }
        self.river_len = [0; 3];
        self.riichi_active = [false; 3];
        self.pending_riichi_turn = [None; 3];
        self.river_sets = [[false; 34]; 3];
        self.passed_after_r = [[false; 34]; 3];
        self.kita_counts = [0; 3];
    }

    pub fn observe_word(
        &mut self,
        word: arena_replay::EventWord32,
        settlements: &[arena_replay::KyokuSettlement],
        _state: &arena_replay::BkrTableState,
    ) {
        use arena_replay::{EventOpcode, KyokuSettlement};
        let actor = word.actor() as usize;
        let tid = word.tid();
        let t34 = usize::from(tid >> 2);
        match word.opcode() {
            EventOpcode::Dahai if actor < 3 && t34 < 34 => {
                let any_opp_riichi = (0..3).any(|o| o != actor && self.riichi_active[o]);
                let any_opp_high_kita = (0..3).any(|o| {
                    o != actor
                        && (self.kita_counts[o] >= 2
                            || (self.riichi_active[o] && self.kita_counts[o] >= 1))
                });
                let safe_vs_all_r = (0..3).all(|o| {
                    o == actor
                        || !self.riichi_active[o]
                        || self.river_sets[o][t34]
                        || self.passed_after_r[o][t34]
                });
                let tb = &mut self.tallies[actor];
                tb.base.discards = tb.base.discards.saturating_add(1);
                if word.dahai_tsumogiri() {
                    tb.base.tsumogiri = tb.base.tsumogiri.saturating_add(1);
                } else {
                    tb.base.tedashi = tb.base.tedashi.saturating_add(1);
                }
                if t34 == 30 {
                    tb.north_discards = tb.north_discards.saturating_add(1);
                }
                if !self.riichi_active[actor] {
                    if any_opp_riichi {
                        tb.base.facing_riichi_discards =
                            tb.base.facing_riichi_discards.saturating_add(1);
                        let is_push = word.dahai_riichi() || !safe_vs_all_r;
                        if is_push {
                            tb.base.pushes = tb.base.pushes.saturating_add(1);
                        } else {
                            tb.base.folds = tb.base.folds.saturating_add(1);
                        }
                    }
                    if any_opp_high_kita {
                        tb.facing_high_kita_discards =
                            tb.facing_high_kita_discards.saturating_add(1);
                        if word.dahai_riichi()
                            || !safe_vs_all_r
                            || (!any_opp_riichi && !word.dahai_tsumogiri())
                        {
                            tb.facing_high_kita_pushes =
                                tb.facing_high_kita_pushes.saturating_add(1);
                        }
                    }
                }
                if word.dahai_riichi() {
                    self.pending_riichi_turn[actor] = Some(self.river_len[actor] + 1);
                }
                self.river_len[actor] = self.river_len[actor].saturating_add(1);
                self.river_sets[actor][t34] = true;
                for o in 0..3 {
                    if o != actor && self.riichi_active[o] {
                        self.passed_after_r[o][t34] = true;
                    }
                }
            }
            EventOpcode::RiichiAccepted if actor < 3 => {
                let turn = self.pending_riichi_turn[actor]
                    .take()
                    .unwrap_or(self.river_len[actor]);
                let tb = &mut self.tallies[actor].base;
                tb.riichi = tb.riichi.saturating_add(1);
                tb.riichi_turn_sum = tb.riichi_turn_sum.saturating_add(turn);
                self.riichi_active[actor] = true;
            }
            EventOpcode::Pon | EventOpcode::Daiminkan | EventOpcode::Ankan if actor < 3 => {
                let tb = &mut self.tallies[actor].base;
                tb.melds = tb.melds.saturating_add(1);
                if self.river_len[actor] <= 6 {
                    tb.early_melds = tb.early_melds.saturating_add(1);
                }
                if self.river_len[actor] >= 10 {
                    tb.late_melds = tb.late_melds.saturating_add(1);
                }
                if matches!(word.opcode(), EventOpcode::Daiminkan | EventOpcode::Ankan) {
                    tb.kans = tb.kans.saturating_add(1);
                }
            }
            EventOpcode::Kakan if actor < 3 => {
                let tb = &mut self.tallies[actor].base;
                tb.kans = tb.kans.saturating_add(1);
            }
            EventOpcode::Kita if actor < 3 => {
                let tb = &mut self.tallies[actor];
                tb.kitas = tb.kitas.saturating_add(1);
                if self.river_len[actor] >= 6 {
                    tb.late_kitas = tb.late_kitas.saturating_add(1);
                }
                self.kita_counts[actor] = self.kita_counts[actor].saturating_add(1);
            }
            EventOpcode::Hora => {
                let idx = (word.payload18() & 0xFF) as usize;
                if let Some(KyokuSettlement::Win(sw)) = settlements.get(idx) {
                    let w = sw.winner as usize;
                    let t = sw.target as usize;
                    if w < 3 {
                        let wb = &mut self.tallies[w].base;
                        if w == t {
                            wb.tsumo_wins = wb.tsumo_wins.saturating_add(1);
                        } else {
                            wb.ron_wins = wb.ron_wins.saturating_add(1);
                        }
                        if self.riichi_active[w] {
                            wb.riichi_wins = wb.riichi_wins.saturating_add(1);
                        }
                        wb.win_turn_sum = wb.win_turn_sum.saturating_add(self.river_len[w] + 1);
                        wb.win_pt_sum += i64::from(sw.deltas[w].max(0));
                    }
                    if t < 3 && t != w {
                        let tb = &mut self.tallies[t].base;
                        tb.deal_ins = tb.deal_ins.saturating_add(1);
                        tb.deal_in_pt_sum += i64::from((-sw.deltas[t]).max(0));
                    }
                }
            }
            _ => {}
        }
    }

    pub fn on_kyoku_end(&mut self, end_scores: &[i32; 4]) {
        for (s, tally) in self.tallies.iter_mut().enumerate() {
            tally.base.score_delta_sum +=
                i64::from(end_scores[s].saturating_sub(self.hand_start[s]));
        }
        self.completed_hands = self.completed_hands.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arena_lut::rule::GameRule;
    use arena_replay::{BkrTableState, EventWord32, KyokuKeyframe};

    fn dummy_sanma_table_state() -> BkrTableState {
        let kf = KyokuKeyframe {
            round_wind: 0,
            hand_number: 0,
            dealer: 0,
            wall_len: 108,
            honba: 0,
            riichi_sticks: 0,
            cut_dice: [1, 1],
            cut_side: 0,
            cut_stack_from_right: 0,
            init_dora_count: 0,
            init_dora_tids: [0xFF; 3],
            start_scores: [35000, 35000, 35000, 0],
            init_hands_base5: [[0; 4]; 4],
            init_aka_bits: 0,
            wall_tids: [0xFF; 136],
            event_offset: 0,
            event_count: 0,
            settlement_offset: 0,
            settlement_count: 0,
            flags: 0,
            kyoku_crc32: 0,
        };
        BkrTableState::from_keyframe(3, GameRule::default_sanma_tenhou(), 0, &kf)
    }

    #[test]
    fn sanma_style_tracker_invalidate_latches_and_unaccepted_riichi_not_counted() {
        let mut tr = StyleTallyTrackerSanma::new();
        let scores = [35000, 35000, 35000, 0];
        tr.on_kyoku_start(&scores);
        assert!(tr.is_complete());

        // Seat 0 declares riichi discard, but no RiichiAccepted arrives (e.g. ronned on declaration tile).
        let st = dummy_sanma_table_state();
        let riichi_dahai = EventWord32::dahai(0, 0, false, true, 0, 0, 0);
        tr.observe_word(riichi_dahai, &[], &st);
        assert_eq!(
            tr.tallies[0].base.riichi, 0,
            "unaccepted riichi must not increment riichi tally"
        );

        // Now RiichiAccepted arrives -> increments riichi tally by 1.
        tr.observe_word(EventWord32::riichi_accepted(0), &[], &st);
        assert_eq!(tr.tallies[0].base.riichi, 1);

        // Invalidate must permanently latch across subsequent kyokus.
        tr.invalidate();
        assert!(!tr.is_complete());
        tr.on_kyoku_end(&scores);
        tr.on_kyoku_start(&scores);
        assert!(
            !tr.is_complete(),
            "invalidate() must stay latched across future kyokus"
        );
    }
}
