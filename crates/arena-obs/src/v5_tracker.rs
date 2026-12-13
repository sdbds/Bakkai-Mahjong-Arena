//! Zero-JSON `OnlineV5Tracker`: consumes `EngineEvent`s directly and computes
//! bit-exact BakkaiPolicyV5 (`feature_spec_v2`) + Frozen Reader-V5 tensors in pure Rust.

use arena_engine::event::EngineEvent;
use arena_lut::action::{Action, ActionType};
use arena_lut::lut::{POW34, encode34, luts};
use arena_lut::parser::mjai_to_tid;
use arena_lut::rule::GameRule;
use arena_lut::tactical::{
    CallLookaheadInput, DeepSelfInput, TacticalMeld, compute_call_lookahead,
    compute_deep_self_features, face37_to_t34, tid_to_face37,
};

pub const ACTION_SPACE_V5: usize = 46;
pub const EV_SEQ_LEN_V5: usize = 64;
pub const EV_SEQ_DIM_V5: usize = 18;
pub const READER_EVENT_DIM: usize = 99;

type OppTileTensor75 = [[[f32; 75]; 34]; 3];
type OppTileFeatures = (Box<OppTileTensor75>, [f32; 3], [u8; 34]);

const DORA_NEXT: [usize; 34] = [
    1, 2, 3, 4, 5, 6, 7, 8, 0, // man
    10, 11, 12, 13, 14, 15, 16, 17, 9, // pin
    19, 20, 21, 22, 23, 24, 25, 26, 18, // sou
    28, 29, 30, 27, // E->S->W->N->E
    32, 33, 31, // P->F->C->P
];

const IS_SIMPLE_34: [bool; 34] = [
    false, true, true, true, true, true, true, true, false, false, true, true, true, true, true,
    true, true, false, false, true, true, true, true, true, true, true, false, false, false, false,
    false, false, false, false,
];

const FAM_DRAW_FULL: usize = 0;
const FAM_RIICHI_DISCARD: usize = 1;
const FAM_POST_CALL_DISCARD: usize = 2;
const FAM_CALL_RESPONSE: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PubMeldKind {
    Chi = 0,
    Pon = 1,
    OpenKan = 2,
    AddedKan = 3,
    ClosedKan = 4,
}

impl PubMeldKind {
    /// Index matching `test_reader_parity.py::MELD_KIND_IDX`.
    #[inline]
    pub const fn reader_idx(self) -> usize {
        self as usize
    }

    /// Index matching `arena_lut::tactical::TacticalMeld::kind` (`3=ClosedKan, 4=AddedKan`).
    #[inline]
    pub const fn tactical_idx(self) -> u8 {
        match self {
            Self::Chi => 0,
            Self::Pon => 1,
            Self::OpenKan => 2,
            Self::ClosedKan => 3,
            Self::AddedKan => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum DiscardOrigin {
    Hand = 0,
    Draw = 1,
    #[expect(
        dead_code,
        reason = "V5 reserves origin code 2 for unknown discards; live events use hand or draw"
    )]
    Unknown = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum RiichiStatus {
    None = 0,
    Pending = 1,
    Established = 2,
}

#[derive(Debug, Clone, Copy)]
struct RiverEntry {
    face37: u8,
    t34: u8,
    turn: u16,
    origin: DiscardOrigin,
    rdecl: bool,
    claimed_abs: bool,
    claimed_v1: bool,
}

#[derive(Debug, Clone, Copy)]
struct MeldRecord {
    kind: PubMeldKind,
    len: u8,
    tiles37: [u8; 4],
    source: Option<u8>,
}

#[derive(Debug, Clone, Copy)]
enum PubEvent {
    Draw {
        actor: u8,
    },
    Dora {
        f37: u8,
    },
    Discard {
        actor: u8,
        f37: u8,
        origin: DiscardOrigin,
        decl_r: bool,
    },
    Meld {
        actor: u8,
        kind: PubMeldKind,
        len: u8,
        tiles37: [u8; 4],
        src: Option<u8>,
    },
    KanDeclared {
        actor: u8,
        kind: PubMeldKind,
        len: u8,
        tiles37: [u8; 4],
        src: Option<u8>,
    },
    RiichiEstablished {
        actor: u8,
    },
}

/// Complete V5 feature bundle matching `fast_vs_mortal_v5.py::V5StateTracker::build_features_from_current_state`.
#[derive(Debug, Clone)]
pub struct V5Features {
    /// `[34][104]` uint8 (transposed `[34, 104]` ready for `BakkaiPolicyV5`).
    pub b_pre: [[u8; 104]; 34],
    /// `[84]` f32 (`g56 ++ g28`).
    pub g_pre: [f32; 84],
    /// `[64][18]` uint8 chronological event sequence.
    pub ev_seq: [[u8; EV_SEQ_DIM_V5]; EV_SEQ_LEN_V5],
    /// `[5][10]` f32 call lookahead features.
    pub call_feat: [[f32; 10]; 5],
    /// `[3][34][75]` f32 Frozen Reader-V5 opponent tile features.
    pub r_tiles: Box<[[[f32; 75]; 34]; 3]>,
    /// `[3]` f32 unknown red-five flags (`1.0` if unseen, `0.0` if seen).
    pub r_ured: [f32; 3],
    /// `[3][6]` f32 opponent rhythm/push summary stats.
    pub opp_stat: [[f32; 6]; 3],
    /// `[3]` bool whether each relative opponent is oya.
    pub opp_is_oya: [bool; 3],
    /// `[L][99]` f32 Frozen Reader-V5 event payloads (at most 256 most recent events).
    pub reader_events: Vec<[f32; READER_EVENT_DIM]>,
    /// `[46]` bool legal action mask.
    pub mask_46: [bool; ACTION_SPACE_V5],
    /// `[46]` bool inference mask (suppresses kyushu-kyuhai when other legal actions exist).
    pub mask_inf: [bool; ACTION_SPACE_V5],
    /// `[34]` bool legal kan tile types.
    pub kan_mask: [bool; 34],
}

/// Decision result for live inference (either immediate forced/win action or full `V5Features`).
#[derive(Debug, Clone)]
pub struct V5DecisionPayload {
    pub immediate_action: Option<Action>,
    pub features: Option<V5Features>,
}

/// Zero-JSON online V5 state tracker for a single seat (`0..4`).
#[derive(Debug, Clone)]
pub struct OnlineV5Tracker {
    pub seat: u8,
    pub oya: u8,
    pub bakaze_idx: u8,
    pub kyoku: u8,
    pub honba: u8,
    pub kyotaku: u32,
    pub scores: [i32; 4],
    pub counts34: [u8; 34],
    pub aka_hand: [bool; 3],
    pub own_meld_aka: [bool; 3],
    aka_hand_cnt: [u8; 3],
    own_meld_aka_cnt: [u8; 3],
    pub own_open_melds: u8,
    pub dora_inds34: Vec<u8>,
    pub indicators37: Vec<u8>,
    rivers: [Vec<RiverEntry>; 4],
    genbutsu_abs: [[bool; 34]; 4],
    melds_abs: [Vec<MeldRecord>; 4],
    pub riichi_abs: [bool; 4],
    riichi_status: [RiichiStatus; 4],
    riichi_turn_abs: [u16; 4],
    pub pending_reach_decl: [bool; 4],
    pub_events: Vec<PubEvent>,
    pub wall_rem: i32,
    pub drawn_t34: Option<u8>,
    pub drawn_is_red: bool,
    pub offered_t34: Option<u8>,
    pub offered_is_red: bool,
    pub offered_from_rel: Option<u8>,
    pub just_called_self: bool,
}

impl OnlineV5Tracker {
    pub fn new(seat: u8) -> Self {
        let mut tr = Self {
            seat,
            oya: 0,
            bakaze_idx: 0,
            kyoku: 1,
            honba: 0,
            kyotaku: 0,
            scores: [25000; 4],
            counts34: [0; 34],
            aka_hand: [false; 3],
            own_meld_aka: [false; 3],
            aka_hand_cnt: [0; 3],
            own_meld_aka_cnt: [0; 3],
            own_open_melds: 0,
            dora_inds34: Vec::with_capacity(5),
            indicators37: Vec::with_capacity(5),
            rivers: std::array::from_fn(|_| Vec::with_capacity(24)),
            genbutsu_abs: [[false; 34]; 4],
            melds_abs: std::array::from_fn(|_| Vec::with_capacity(4)),
            riichi_abs: [false; 4],
            riichi_status: [RiichiStatus::None; 4],
            riichi_turn_abs: [0; 4],
            pending_reach_decl: [false; 4],
            pub_events: Vec::with_capacity(160),
            wall_rem: 70,
            drawn_t34: None,
            drawn_is_red: false,
            offered_t34: None,
            offered_is_red: false,
            offered_from_rel: None,
            just_called_self: false,
        };
        tr.reset_hand();
        tr
    }

    pub fn reset_hand(&mut self) {
        self.oya = 0;
        self.bakaze_idx = 0;
        self.kyoku = 1;
        self.honba = 0;
        self.kyotaku = 0;
        self.scores = [25000; 4];
        self.counts34 = [0; 34];
        self.aka_hand = [false; 3];
        self.own_meld_aka = [false; 3];
        self.aka_hand_cnt = [0; 3];
        self.own_meld_aka_cnt = [0; 3];
        self.own_open_melds = 0;
        self.dora_inds34.clear();
        self.indicators37.clear();
        for r in &mut self.rivers {
            r.clear();
        }
        self.genbutsu_abs = [[false; 34]; 4];
        for m in &mut self.melds_abs {
            m.clear();
        }
        self.riichi_abs = [false; 4];
        self.riichi_status = [RiichiStatus::None; 4];
        self.riichi_turn_abs = [0; 4];
        self.pending_reach_decl = [false; 4];
        self.pub_events.clear();
        self.wall_rem = 70;
        self.drawn_t34 = None;
        self.drawn_is_red = false;
        self.offered_t34 = None;
        self.offered_is_red = false;
        self.offered_from_rel = None;
        self.just_called_self = false;
    }

    /// Feed a slice of typed zero-JSON `EngineEvent`s directly from `GameState`.
    pub fn feed_engine_events(&mut self, events: &[EngineEvent], rule: &GameRule) {
        for ev in events {
            self.feed_engine_event(ev, rule);
        }
    }

    /// Feed a single typed `EngineEvent`.
    pub fn feed_engine_event(&mut self, ev: &EngineEvent, rule: &GameRule) {
        match ev {
            EngineEvent::StartKyoku {
                bakaze,
                kyoku,
                honba,
                kyotaku,
                oya,
                dora_marker,
                scores,
                tehais,
                ..
            } => {
                self.reset_hand();
                self.bakaze_idx = *bakaze;
                self.kyoku = *kyoku;
                self.honba = *honba;
                self.kyotaku = *kyotaku;
                self.oya = *oya;
                self.scores = *scores;
                let f37 = tid_to_face37(*dora_marker, rule);
                self.indicators37.push(f37);
                self.dora_inds34.push(face37_to_t34(f37) as u8);
                self.pub_events.push(PubEvent::Dora { f37 });

                for &tid in &tehais[usize::from(self.seat)] {
                    let f = tid_to_face37(tid, rule);
                    let t34 = face37_to_t34(f);
                    self.counts34[t34] += 1;
                    if f >= 34 {
                        let s = usize::from(f - 34);
                        self.aka_hand_cnt[s] = self.aka_hand_cnt[s].saturating_add(1);
                        self.aka_hand[s] = true;
                    }
                }
            }
            EngineEvent::Dora { dora_marker } => {
                let f37 = tid_to_face37(*dora_marker, rule);
                self.indicators37.push(f37);
                self.dora_inds34.push(face37_to_t34(f37) as u8);
                self.pub_events.push(PubEvent::Dora { f37 });
            }
            EngineEvent::Tsumo { actor, pai, .. } => {
                let f37 = if *actor == self.seat {
                    Some(tid_to_face37(*pai, rule))
                } else {
                    None
                };
                self.on_tsumo(*actor, f37);
            }
            EngineEvent::Reach { actor } => {
                self.pending_reach_decl[usize::from(*actor)] = true;
            }
            EngineEvent::ReachAccepted { actor } => {
                self.on_reach_accepted(*actor);
            }
            EngineEvent::Dahai {
                actor,
                pai,
                tsumogiri,
                ..
            } => {
                let f37 = tid_to_face37(*pai, rule);
                self.on_dahai(*actor, f37, *tsumogiri);
            }
            EngineEvent::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                let cf = tid_to_face37(*pai, rule);
                let c0 = tid_to_face37(consumed[0], rule);
                let c1 = tid_to_face37(consumed[1], rule);
                self.on_open_meld(*actor, *target, PubMeldKind::Chi, cf, &[c0, c1]);
            }
            EngineEvent::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                let cf = tid_to_face37(*pai, rule);
                let c0 = tid_to_face37(consumed[0], rule);
                let c1 = tid_to_face37(consumed[1], rule);
                self.on_open_meld(*actor, *target, PubMeldKind::Pon, cf, &[c0, c1]);
            }
            EngineEvent::Daiminkan {
                actor,
                target,
                pai,
                consumed,
            } => {
                let cf = tid_to_face37(*pai, rule);
                let c0 = tid_to_face37(consumed[0], rule);
                let c1 = tid_to_face37(consumed[1], rule);
                let c2 = tid_to_face37(consumed[2], rule);
                self.on_open_meld(*actor, *target, PubMeldKind::OpenKan, cf, &[c0, c1, c2]);
            }
            EngineEvent::Ankan {
                actor, consumed, ..
            } => {
                let mut fs = [
                    tid_to_face37(consumed[0], rule),
                    tid_to_face37(consumed[1], rule),
                    tid_to_face37(consumed[2], rule),
                    tid_to_face37(consumed[3], rule),
                ];
                fs.sort();
                self.on_ankan(*actor, fs);
            }
            EngineEvent::Kakan { actor, pai, .. } => {
                let f37 = tid_to_face37(*pai, rule);
                self.on_kakan(*actor, f37);
            }
            _ => {}
        }
    }

    /// Feed a single MJAI JSON string (for offline Tenhou replay parity tests & compat).
    pub fn feed_mjai_str(&mut self, line: &str) -> bool {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            return false;
        };
        self.feed_mjai_value(&v)
    }

    /// Feed a parsed MJAI `serde_json::Value`.
    pub fn feed_mjai_value(&mut self, ev: &serde_json::Value) -> bool {
        let Some(et) = ev["type"].as_str() else {
            return false;
        };
        let rule = GameRule::default_tenhou();
        let parse_f37 = |s: &str| -> Option<u8> {
            let tid = mjai_to_tid(s)?;
            Some(tid_to_face37(tid, &rule))
        };

        match et {
            "start_kyoku" => {
                let oya = match ev.get("oya") {
                    None | Some(serde_json::Value::Null) => 0u8,
                    Some(v) => match v.as_u64().filter(|&o| o < 4) {
                        Some(o) => o as u8,
                        None => return false,
                    },
                };
                self.reset_hand();
                self.bakaze_idx = match ev["bakaze"].as_str().unwrap_or("E") {
                    "S" => 1,
                    "W" => 2,
                    "N" => 3,
                    _ => 0,
                };
                self.kyoku = ev["kyoku"].as_u64().unwrap_or(1) as u8;
                self.honba = ev["honba"].as_u64().unwrap_or(0) as u8;
                self.kyotaku = ev["kyotaku"].as_u64().unwrap_or(0) as u32;
                self.oya = oya;
                if let Some(arr) = ev["scores"].as_array() {
                    for (i, x) in arr.iter().take(4).enumerate() {
                        self.scores[i] = x.as_i64().unwrap_or(25000) as i32;
                    }
                }
                if let Some(dm) = ev["dora_marker"].as_str()
                    && let Some(f37) = parse_f37(dm)
                {
                    self.indicators37.push(f37);
                    self.dora_inds34.push(face37_to_t34(f37) as u8);
                    self.pub_events.push(PubEvent::Dora { f37 });
                }
                if let Some(tehais) = ev["tehais"].as_array()
                    && let Some(my_hand) = tehais
                        .get(usize::from(self.seat))
                        .and_then(|x| x.as_array())
                {
                    for item in my_hand {
                        if let Some(s) = item.as_str()
                            && let Some(f37) = parse_f37(s)
                        {
                            let t34 = face37_to_t34(f37);
                            self.counts34[t34] += 1;
                            if f37 >= 34 {
                                let s = usize::from(f37 - 34);
                                self.aka_hand_cnt[s] = self.aka_hand_cnt[s].saturating_add(1);
                                self.aka_hand[s] = true;
                            }
                        }
                    }
                }
                true
            }
            "dora" => {
                if let Some(dm) = ev["dora_marker"].as_str()
                    && let Some(f37) = parse_f37(dm)
                {
                    self.indicators37.push(f37);
                    self.dora_inds34.push(face37_to_t34(f37) as u8);
                    self.pub_events.push(PubEvent::Dora { f37 });
                }
                true
            }
            "tsumo" => {
                let Some(actor_u64) = ev["actor"].as_u64().filter(|&a| a < 4) else {
                    return false;
                };
                let actor = actor_u64 as u8;
                let f37 = if actor == self.seat {
                    ev["pai"].as_str().and_then(parse_f37)
                } else {
                    None
                };
                self.on_tsumo(actor, f37);
                true
            }
            "reach" => {
                let Some(actor_u64) = ev["actor"].as_u64().filter(|&a| a < 4) else {
                    return false;
                };
                self.pending_reach_decl[actor_u64 as usize] = true;
                true
            }
            "reach_accepted" => {
                let Some(actor_u64) = ev["actor"].as_u64().filter(|&a| a < 4) else {
                    return false;
                };
                self.on_reach_accepted(actor_u64 as u8);
                true
            }
            "dahai" => {
                let Some(actor_u64) = ev["actor"].as_u64().filter(|&a| a < 4) else {
                    return false;
                };
                let actor = actor_u64 as u8;
                let Some(f37) = ev["pai"].as_str().and_then(parse_f37) else {
                    return false;
                };
                let tsumogiri = ev["tsumogiri"].as_bool().unwrap_or(false);
                self.on_dahai(actor, f37, tsumogiri);
                true
            }
            "chi" | "pon" | "daiminkan" => {
                let Some(actor_u64) = ev["actor"].as_u64().filter(|&a| a < 4) else {
                    return false;
                };
                let Some(target_u64) = ev["target"].as_u64().filter(|&t| t < 4) else {
                    return false;
                };
                let actor = actor_u64 as u8;
                let target = target_u64 as u8;
                let Some(cf) = ev["pai"].as_str().and_then(parse_f37) else {
                    return false;
                };
                let mut cons = Vec::new();
                if let Some(arr) = ev["consumed"].as_array() {
                    for x in arr {
                        if let Some(f) = x.as_str().and_then(parse_f37) {
                            cons.push(f);
                        }
                    }
                }
                let kind = match et {
                    "chi" => PubMeldKind::Chi,
                    "pon" => PubMeldKind::Pon,
                    _ => PubMeldKind::OpenKan,
                };
                self.on_open_meld(actor, target, kind, cf, &cons);
                true
            }
            "ankan" => {
                let Some(actor_u64) = ev["actor"].as_u64().filter(|&a| a < 4) else {
                    return false;
                };
                let actor = actor_u64 as u8;
                let Some(arr) = ev["consumed"].as_array().filter(|a| a.len() == 4) else {
                    return false;
                };
                let mut fs = [0u8; 4];
                for (i, x) in arr.iter().enumerate() {
                    let Some(f) = x.as_str().and_then(parse_f37) else {
                        return false;
                    };
                    fs[i] = f;
                }
                let kind0 = face37_to_t34(fs[0]);
                if fs[1..].iter().any(|&f| face37_to_t34(f) != kind0) {
                    return false;
                }
                fs.sort();
                self.on_ankan(actor, fs);
                true
            }
            "kakan" => {
                let Some(actor_u64) = ev["actor"].as_u64().filter(|&a| a < 4) else {
                    return false;
                };
                let actor = actor_u64 as u8;
                let Some(f37) = ev["pai"].as_str().and_then(parse_f37) else {
                    return false;
                };
                self.on_kakan(actor, f37);
                true
            }
            _ => false,
        }
    }

    fn on_tsumo(&mut self, actor: u8, self_f37: Option<u8>) {
        self.wall_rem = (self.wall_rem - 1).max(0);
        self.offered_t34 = None;
        self.offered_is_red = false;
        self.offered_from_rel = None;
        self.just_called_self = false;
        self.pub_events.push(PubEvent::Draw { actor });
        if actor == self.seat
            && let Some(f37) = self_f37
        {
            let t34 = face37_to_t34(f37);
            self.counts34[t34] += 1;
            let is_r = f37 >= 34;
            if is_r {
                let s = t34 / 9;
                self.aka_hand_cnt[s] = self.aka_hand_cnt[s].saturating_add(1);
                self.aka_hand[s] = true;
            }
            self.drawn_t34 = Some(t34 as u8);
            self.drawn_is_red = is_r;
        }
    }

    fn on_reach_accepted(&mut self, actor: u8) {
        let a = usize::from(actor);
        self.riichi_abs[a] = true;
        self.riichi_status[a] = RiichiStatus::Established;
        self.pending_reach_decl[a] = false;
        self.scores[a] -= 1000;
        self.kyotaku += 1;
        self.pub_events.push(PubEvent::RiichiEstablished { actor });
    }

    fn on_dahai(&mut self, actor: u8, f37: u8, tsumogiri: bool) {
        let a = usize::from(actor);
        let t34 = face37_to_t34(f37);
        let is_r = f37 >= 34;
        let origin = if tsumogiri {
            DiscardOrigin::Draw
        } else {
            DiscardOrigin::Hand
        };
        let rdecl = self.pending_reach_decl[a];

        if actor == self.seat {
            self.counts34[t34] = self.counts34[t34].saturating_sub(1);
            if is_r {
                let s = t34 / 9;
                self.aka_hand_cnt[s] = self.aka_hand_cnt[s].saturating_sub(1);
                self.aka_hand[s] = self.aka_hand_cnt[s] > 0;
            }
            self.drawn_t34 = None;
            self.drawn_is_red = false;
            self.just_called_self = false;
        } else {
            self.offered_t34 = Some(t34 as u8);
            self.offered_is_red = is_r;
            self.offered_from_rel = Some((actor + 4 - self.seat) % 4);
        }

        if rdecl {
            self.pending_reach_decl[a] = false;
            self.riichi_status[a] = RiichiStatus::Pending;
            self.riichi_abs[a] = true;
            self.riichi_turn_abs[a] = (self.rivers[a].len() + 1) as u16;
        }

        let turn = (self.rivers[a].len() + 1) as u16;
        self.rivers[a].push(RiverEntry {
            face37: f37,
            t34: t34 as u8,
            turn,
            origin,
            rdecl,
            claimed_abs: false,
            claimed_v1: false,
        });
        self.genbutsu_abs[a][t34] = true;
        for s_o in 0..4 {
            if self.riichi_abs[s_o] || self.pending_reach_decl[s_o] {
                self.genbutsu_abs[s_o][t34] = true;
            }
        }
        self.pub_events.push(PubEvent::Discard {
            actor,
            f37,
            origin,
            decl_r: rdecl,
        });
    }

    fn on_open_meld(
        &mut self,
        actor: u8,
        target: u8,
        kind: PubMeldKind,
        called_f37: u8,
        consumed_f37: &[u8],
    ) {
        let tgt = usize::from(target);
        for r in self.rivers[tgt].iter_mut().rev() {
            if r.face37 == called_f37 && !r.claimed_abs {
                r.claimed_abs = true;
                break;
            }
        }
        if let Some(last) = self.rivers[tgt].last_mut() {
            last.claimed_v1 = true;
        }

        let mut tiles37 = [0u8; 4];
        tiles37[0] = called_f37;
        let len = (1 + consumed_f37.len()).min(4);
        for (i, &cf) in consumed_f37.iter().take(3).enumerate() {
            tiles37[1 + i] = cf;
        }

        let a = usize::from(actor);
        self.melds_abs[a].push(MeldRecord {
            kind,
            len: len as u8,
            tiles37,
            source: Some(target),
        });

        if actor == self.seat {
            self.own_open_melds += 1;
            for &cf in consumed_f37 {
                let t34 = face37_to_t34(cf);
                self.counts34[t34] = self.counts34[t34].saturating_sub(1);
                if cf >= 34 {
                    let s = t34 / 9;
                    self.aka_hand_cnt[s] = self.aka_hand_cnt[s].saturating_sub(1);
                    self.aka_hand[s] = self.aka_hand_cnt[s] > 0;
                }
            }
            for &mf in &tiles37[..len] {
                if mf >= 34 {
                    let s = face37_to_t34(mf) / 9;
                    self.own_meld_aka_cnt[s] = self.own_meld_aka_cnt[s].saturating_add(1);
                    self.own_meld_aka[s] = true;
                }
            }
            self.just_called_self = matches!(kind, PubMeldKind::Chi | PubMeldKind::Pon);
            self.drawn_t34 = None;
            self.drawn_is_red = false;
        }

        self.pub_events.push(PubEvent::Meld {
            actor,
            kind,
            len: len as u8,
            tiles37,
            src: Some(target),
        });
    }

    fn on_ankan(&mut self, actor: u8, btiles: [u8; 4]) {
        let a = usize::from(actor);
        let t34 = face37_to_t34(btiles[0]);
        self.melds_abs[a].push(MeldRecord {
            kind: PubMeldKind::ClosedKan,
            len: 4,
            tiles37: btiles,
            source: None,
        });
        if actor == self.seat {
            self.counts34[t34] = 0;
            if t34 == 4 || t34 == 13 || t34 == 22 {
                let s = t34 / 9;
                self.aka_hand_cnt[s] = 0;
                self.aka_hand[s] = false;
                let red_cnt = btiles.iter().filter(|&&f| f >= 34).count() as u8;
                if red_cnt > 0 {
                    self.own_meld_aka_cnt[s] = self.own_meld_aka_cnt[s].saturating_add(red_cnt);
                    self.own_meld_aka[s] = true;
                }
            }
            self.drawn_t34 = None;
            self.drawn_is_red = false;
        } else {
            self.offered_t34 = Some(t34 as u8);
            self.offered_is_red = btiles.iter().any(|&f| f >= 34);
            self.offered_from_rel = Some((actor + 4 - self.seat) % 4);
        }
        self.pub_events.push(PubEvent::KanDeclared {
            actor,
            kind: PubMeldKind::ClosedKan,
            len: 4,
            tiles37: btiles,
            src: None,
        });
        self.pub_events.push(PubEvent::Meld {
            actor,
            kind: PubMeldKind::ClosedKan,
            len: 4,
            tiles37: btiles,
            src: None,
        });
    }

    fn on_kakan(&mut self, actor: u8, added_f37: u8) {
        let a = usize::from(actor);
        let t34 = face37_to_t34(added_f37);
        let mut updated: Option<([u8; 4], Option<u8>)> = None;
        for m in &mut self.melds_abs[a] {
            if m.kind == PubMeldKind::Pon && face37_to_t34(m.tiles37[0]) == t34 {
                let mut new_tiles = m.tiles37;
                new_tiles[3] = added_f37;
                let src = m.source;
                m.kind = PubMeldKind::AddedKan;
                m.len = 4;
                m.tiles37 = new_tiles;
                updated = Some((new_tiles, src));
                break;
            }
        }
        if let Some((new_tiles, src)) = updated {
            self.pub_events.push(PubEvent::KanDeclared {
                actor,
                kind: PubMeldKind::AddedKan,
                len: 4,
                tiles37: new_tiles,
                src,
            });
            self.pub_events.push(PubEvent::Meld {
                actor,
                kind: PubMeldKind::AddedKan,
                len: 4,
                tiles37: new_tiles,
                src,
            });
        }
        if actor == self.seat {
            self.counts34[t34] = self.counts34[t34].saturating_sub(1);
            if added_f37 >= 34 {
                let s = t34 / 9;
                self.aka_hand_cnt[s] = self.aka_hand_cnt[s].saturating_sub(1);
                self.aka_hand[s] = self.aka_hand_cnt[s] > 0;
                self.own_meld_aka_cnt[s] = self.own_meld_aka_cnt[s].saturating_add(1);
                self.own_meld_aka[s] = true;
            }
            self.drawn_t34 = None;
            self.drawn_is_red = false;
        } else {
            self.offered_t34 = Some(t34 as u8);
            self.offered_is_red = added_f37 >= 34;
            self.offered_from_rel = Some((actor + 4 - self.seat) % 4);
        }
    }

    /// Map legal `Action`s to `(mask_46, kan_mask_34)` and detect forced / auto-win decisions.
    pub fn map_legal_to_46(
        legal_actions: &[Action],
        rule: &GameRule,
    ) -> ([bool; ACTION_SPACE_V5], [bool; 34]) {
        let mut mask = [false; ACTION_SPACE_V5];
        let mut kan_mask = [false; 34];
        for act in legal_actions {
            match act.action_type {
                ActionType::Discard => {
                    if let Some(tid) = act.tile {
                        let f37 = usize::from(tid_to_face37(tid, rule));
                        if f37 < 37 {
                            mask[f37] = true;
                        }
                    }
                }
                ActionType::Riichi => mask[37] = true,
                ActionType::Chi => {
                    if let Some(tid) = act.tile {
                        let cr = (tid / 4) % 9;
                        let mut ranks = [cr, 0, 0];
                        for (i, &c) in act.consume_tiles.iter().take(2).enumerate() {
                            ranks[1 + i] = (c / 4) % 9;
                        }
                        ranks.sort();
                        let idx = if cr == ranks[0] {
                            38
                        } else if cr == ranks[1] {
                            39
                        } else {
                            40
                        };
                        mask[idx] = true;
                    }
                }
                ActionType::Pon => mask[41] = true,
                ActionType::Daiminkan | ActionType::Ankan | ActionType::Kakan => {
                    mask[42] = true;
                    let kt = act
                        .tile
                        .or_else(|| act.consume_tiles.first().copied())
                        .map(|t| usize::from(t / 4));
                    if let Some(t34) = kt
                        && t34 < 34
                    {
                        kan_mask[t34] = true;
                    }
                }
                ActionType::Tsumo | ActionType::Ron => mask[43] = true,
                ActionType::KyushuKyuhai => mask[44] = true,
                ActionType::Pass => mask[45] = true,
                ActionType::Kita => {}
            }
        }
        (mask, kan_mask)
    }

    /// Prepare a live decision: short-circuits single legal actions and immediate Tsumo/Ron,
    /// otherwise builds full `V5Features` in pure Rust.
    pub fn prepare_decision(&self, legal_actions: &[Action], rule: &GameRule) -> V5DecisionPayload {
        if legal_actions.len() == 1 {
            return V5DecisionPayload {
                immediate_action: Some(legal_actions[0].clone()),
                features: None,
            };
        }
        if let Some(win_act) = legal_actions
            .iter()
            .find(|a| matches!(a.action_type, ActionType::Tsumo | ActionType::Ron))
        {
            return V5DecisionPayload {
                immediate_action: Some(win_act.clone()),
                features: None,
            };
        }
        let (mask_46, kan_mask) = Self::map_legal_to_46(legal_actions, rule);
        let feat = self.build_features_from_mask(mask_46, kan_mask);
        V5DecisionPayload {
            immediate_action: None,
            features: Some(feat),
        }
    }

    /// Build full bit-exact `V5Features` from explicit `(mask_46, kan_mask)`.
    pub fn build_features_from_mask(
        &self,
        mask_46: [bool; ACTION_SPACE_V5],
        kan_mask: [bool; 34],
    ) -> V5Features {
        let fam = if mask_46[45] {
            FAM_CALL_RESPONSE
        } else if self.pending_reach_decl[usize::from(self.seat)] {
            FAM_RIICHI_DISCARD
        } else if self.just_called_self {
            FAM_POST_CALL_DISCARD
        } else {
            FAM_DRAW_FULL
        };

        // 1. encode_decision_clean -> b84 [84][34] u8, g56 [56] f32, cur_sh
        let (b84, g56, cur_sh) = self.encode_decision_clean(fam, &mask_46);

        // 2. build_opponent_tile_features -> r_tiles [3][34][75], r_ured [3], unseen [34]
        let (r_tiles, r_ured, unseen34) = self.build_opponent_tile_features();

        // 3. compute_extra_defense_tile_channels -> extra8 [8][34] f32
        let extra8 = self.compute_extra_defense_tile_channels(&r_tiles);

        // 4. build_event_seq_v5 -> ev_seq [64][18] u8, opp_pushed [3] f32
        let (ev_seq, opp_pushed) = self.build_event_seq_v5();

        // 5. opp_stat [3][6]
        let mut opp_stat = [[0.0f32; 6]; 3];
        for oi in 0..3 {
            opp_stat[oi][0] = r_tiles[oi][0][73];
            opp_stat[oi][1] = r_tiles[oi][0][74];
            opp_stat[oi][2] = r_tiles[oi][0][67];
            opp_stat[oi][3] = opp_pushed[oi];
            opp_stat[oi][4] = r_tiles[oi][0][72];
            let mut max57 = 0.0f32;
            for t in 0..34 {
                if r_tiles[oi][t][57] > max57 {
                    max57 = r_tiles[oi][t][57];
                }
            }
            opp_stat[oi][5] = max57;
        }

        // 6. compute_deep_self_features -> self12 [12][34] f32, g28 [28] f32
        let mut dora_mult = [0u8; 34];
        for &d in &self.dora_inds34 {
            dora_mult[DORA_NEXT[usize::from(d)]] += 1;
        }
        let mut legal_disc34 = [false; 34];
        legal_disc34.copy_from_slice(&mask_46[..34]);
        if mask_46[34] {
            legal_disc34[4] = true;
        }
        if mask_46[35] {
            legal_disc34[13] = true;
        }
        if mask_46[36] {
            legal_disc34[22] = true;
        }
        let seat_us = usize::from(self.seat);
        let mut own_river_mask34 = 0u64;
        let mut own_mid_tedashi = 0u8;
        let mut own_early_honors = 0u8;
        for (idx, r) in self.rivers[seat_us].iter().enumerate() {
            let t = usize::from(r.t34);
            own_river_mask34 |= 1u64 << t;
            if r.origin == DiscardOrigin::Hand && IS_SIMPLE_34[t] {
                own_mid_tedashi = own_mid_tedashi.saturating_add(1);
            }
            if idx < 4 && t >= 27 {
                own_early_honors = own_early_honors.saturating_add(1);
            }
        }
        let own_tactical_melds: Vec<TacticalMeld> = self.melds_abs[seat_us]
            .iter()
            .map(|m| TacticalMeld {
                kind: m.kind.tactical_idx(),
                len: m.len,
                faces37: m.tiles37,
            })
            .collect();

        let deep_in = DeepSelfInput {
            counts34: self.counts34,
            aka_hand: self.aka_hand,
            own_melds: own_tactical_melds.clone(),
            unseen34,
            dora_inds37: self.indicators37.clone(),
            dora_mult,
            legal_disc34,
            own_river_mask34,
            seat: self.seat,
            oya: self.oya,
            bakaze_idx: self.bakaze_idx,
            kyoku: self.kyoku,
            scores: self.scores,
            cur_sh,
            own_mid_tedashi,
            own_early_honors,
        };
        let (self12, g28) = compute_deep_self_features(&deep_in);

        // 7. compute_call_lookahead -> call_feat [5][10] f32
        let call_in = CallLookaheadInput {
            counts34: self.counts34,
            aka_hand: self.aka_hand,
            own_melds: own_tactical_melds,
            unseen34,
            dora_inds37: self.indicators37.clone(),
            dora_mult,
            mask46: mask_46,
            is_call_response: fam == FAM_CALL_RESPONSE,
            offered_t34: if fam == FAM_CALL_RESPONSE {
                self.offered_t34
            } else {
                None
            },
            offered_is_red: fam == FAM_CALL_RESPONSE && self.offered_is_red,
            seat: self.seat,
            oya: self.oya,
            bakaze_idx: self.bakaze_idx,
            cur_sh,
            kan_mask: Some(kan_mask),
            is_riichi: self.riichi_abs[seat_us],
        };
        let call_feat = compute_call_lookahead(&call_in);

        // 8. Assemble transposed b_pre [34][104] u8 & g_pre [84] f32
        let mut b_pre = [[0u8; 104]; 34];
        for t in 0..34 {
            for c in 0..84 {
                b_pre[t][c] = b84[c][t];
            }
            for c in 0..8 {
                b_pre[t][84 + c] = quantize_u8(extra8[c][t]);
            }
            for c in 0..12 {
                b_pre[t][92 + c] = quantize_u8(self12[c][t]);
            }
        }
        let mut g_pre = [0.0f32; 84];
        g_pre[..56].copy_from_slice(&g56);
        g_pre[56..].copy_from_slice(&g28);

        let opp_is_oya = [
            ((self.seat + 1) % 4) == self.oya,
            ((self.seat + 2) % 4) == self.oya,
            ((self.seat + 3) % 4) == self.oya,
        ];

        // 9. Build reader event payloads (tail <= 256)
        let ev_slice = if self.pub_events.len() > 256 {
            &self.pub_events[self.pub_events.len() - 256..]
        } else {
            &self.pub_events[..]
        };
        let reader_events: Vec<[f32; READER_EVENT_DIM]> = ev_slice
            .iter()
            .map(|pe| build_event_payload(*pe, self.seat))
            .collect();

        let mut mask_inf = mask_46;
        let legal_cnt = mask_inf.iter().filter(|&&b| b).count();
        if mask_inf[44] && legal_cnt > 1 {
            mask_inf[44] = false;
        }

        V5Features {
            b_pre,
            g_pre,
            ev_seq,
            call_feat,
            r_tiles,
            r_ured,
            opp_stat,
            opp_is_oya,
            reader_events,
            mask_46,
            mask_inf,
            kan_mask,
        }
    }

    fn encode_decision_clean(
        &self,
        fam: usize,
        mask: &[bool; ACTION_SPACE_V5],
    ) -> ([[u8; 34]; 84], [f32; 56], i8) {
        let mut board = [[0.0f32; 34]; 84];
        let seat_us = usize::from(self.seat);
        let kyoku = self.kyoku.clamp(1, 4);

        // 0..3: Own concealed count thermometer
        for (t, &c) in self.counts34.iter().enumerate() {
            if c >= 1 {
                board[0][t] = 1.0;
            }
            if c >= 2 {
                board[1][t] = 1.0;
            }
            if c >= 3 {
                board[2][t] = 1.0;
            }
            if c >= 4 {
                board[3][t] = 1.0;
            }
        }
        // 4: Own red-5
        if self.aka_hand[0] {
            board[4][4] = 1.0;
        }
        if self.aka_hand[1] {
            board[4][13] = 1.0;
        }
        if self.aka_hand[2] {
            board[4][22] = 1.0;
        }
        // 5..6: Drawn tile
        if (fam == FAM_DRAW_FULL || fam == FAM_RIICHI_DISCARD)
            && let Some(dt) = self.drawn_t34
        {
            board[5][usize::from(dt)] = 1.0;
            if self.drawn_is_red {
                board[6][usize::from(dt)] = 1.0;
            }
        }
        // 7..8: Offered tile
        if fam == FAM_CALL_RESPONSE
            && let Some(ot) = self.offered_t34
        {
            board[7][usize::from(ot)] = 1.0;
            if self.offered_is_red {
                board[8][usize::from(ot)] = 1.0;
            }
        }
        // 9..13: Own melds
        let mut own_meld_cnt = [0u8; 34];
        for m in &self.melds_abs[seat_us] {
            for &f37 in &m.tiles37[..usize::from(m.len)] {
                own_meld_cnt[face37_to_t34(f37)] += 1;
            }
        }
        for t in 0..34 {
            let c = own_meld_cnt[t];
            if c >= 1 {
                board[9][t] = 1.0;
            }
            if c >= 2 {
                board[10][t] = 1.0;
            }
            if c >= 3 {
                board[11][t] = 1.0;
            }
            if c >= 4 {
                board[12][t] = 1.0;
            }
        }
        if self.own_meld_aka[0] {
            board[13][4] = 1.0;
        }
        if self.own_meld_aka[1] {
            board[13][13] = 1.0;
        }
        if self.own_meld_aka[2] {
            board[13][22] = 1.0;
        }

        // 14..18: Dora multiplier & indicators
        let mut dora_mult = [0u8; 34];
        for &ind in &self.dora_inds34 {
            let ind_us = usize::from(ind);
            let d = DORA_NEXT[ind_us];
            dora_mult[d] += 1;
            board[18][ind_us] += 0.25;
        }
        for t in 0..34 {
            let dm = dora_mult[t];
            if dm >= 1 {
                board[14][t] = 1.0;
            }
            if dm >= 2 {
                board[15][t] = 1.0;
            }
            if dm >= 3 {
                board[16][t] = 1.0;
            }
            if dm >= 4 {
                board[17][t] = 1.0;
            }
        }

        // 19..20: Bakaze & Jikaze
        let bakaze_t = 27 + usize::from(self.bakaze_idx);
        let jikaze_t = 27 + usize::from((self.seat + 4 - self.oya) % 4);
        if bakaze_t < 34 {
            board[19][bakaze_t] = 1.0;
        }
        if jikaze_t < 34 {
            board[20][jikaze_t] = 1.0;
        }

        // 21..24: Total visible tiles thermometer
        let mut vis = self.counts34;
        for &ind in &self.dora_inds34 {
            vis[usize::from(ind)] = vis[usize::from(ind)].saturating_add(1);
        }
        for s_abs in 0..4 {
            for r in &self.rivers[s_abs] {
                if !r.claimed_v1 {
                    vis[usize::from(r.t34)] = vis[usize::from(r.t34)].saturating_add(1);
                }
            }
            for m in &self.melds_abs[s_abs] {
                for &f37 in &m.tiles37[..usize::from(m.len)] {
                    let t = face37_to_t34(f37);
                    vis[t] = vis[t].saturating_add(1);
                }
            }
        }
        let mut unseen = [0u8; 34];
        for t in 0..34 {
            unseen[t] = 4u8.saturating_sub(vis[t]);
            let v = vis[t];
            if v >= 1 {
                board[21][t] = 1.0;
            }
            if v >= 2 {
                board[22][t] = 1.0;
            }
            if v >= 3 {
                board[23][t] = 1.0;
            }
            if v >= 4 {
                board[24][t] = 1.0;
            }
        }

        // 25: Yakuhai indicator
        board[25][31] = 1.0;
        board[25][32] = 1.0;
        board[25][33] = 1.0;
        if bakaze_t < 34 {
            board[25][bakaze_t] = 1.0;
        }
        if jikaze_t < 34 {
            board[25][jikaze_t] = 1.0;
        }

        // 26..27: Legal discard mask
        let mut legal_disc34 = [false; 34];
        legal_disc34.copy_from_slice(&mask[..34]);
        if mask[34] {
            legal_disc34[4] = true;
            board[27][4] = 1.0;
        }
        if mask[35] {
            legal_disc34[13] = true;
            board[27][13] = 1.0;
        }
        if mask[36] {
            legal_disc34[22] = true;
            board[27][22] = 1.0;
        }
        for t in 0..34 {
            if legal_disc34[t] {
                board[26][t] = 1.0;
            }
        }

        // 28..35: Efficiency channels (O(1) MahJax LUT)
        let mut own_river_mask = 0u64;
        for r in &self.rivers[seat_us] {
            own_river_mask |= 1u64 << r.t34;
        }
        let (cur_sh, eff) = compute_efficiency_channels_lut(
            &self.counts34,
            &own_meld_cnt,
            &unseen,
            &dora_mult,
            &legal_disc34,
            mask[37],
            own_river_mask,
        );
        board[28..36].copy_from_slice(&eff);

        // 36..83: 4 relative seats x 12 river/meld/defense channels
        for rel in 0..4 {
            let s_abs = (seat_us + rel) % 4;
            let base = 36 + rel * 12;
            let riv = &self.rivers[s_abs];
            let n_riv = riv.len();
            for (idx, r) in riv.iter().enumerate() {
                let t34 = usize::from(r.t34);
                if r.turn <= 6 {
                    board[base][t34] = 1.0;
                } else if r.turn <= 12 {
                    board[base + 1][t34] = 1.0;
                } else {
                    board[base + 2][t34] = 1.0;
                }
                if r.origin == DiscardOrigin::Hand {
                    board[base + 3][t34] = 1.0;
                }
                if r.rdecl {
                    board[base + 4][t34] = 1.0;
                }
                if idx + 1 == n_riv {
                    board[base + 5][t34] = 1.0;
                }
                if idx + 3 >= n_riv {
                    board[base + 6][t34] = 1.0;
                }
                if r.claimed_v1 {
                    board[base + 10][t34] = 1.0;
                }
                board[base + 11][t34] = (f32::from(r.turn) / 18.0).min(1.0);
            }
            let gb = &self.genbutsu_abs[s_abs];
            for t in 0..34 {
                board[base + 7][t] = if gb[t] { 1.0 } else { 0.0 };
            }
            board[base + 8] = compute_suji(gb);
            for m in &self.melds_abs[s_abs] {
                for &f37 in &m.tiles37[..usize::from(m.len)] {
                    let t = face37_to_t34(f37);
                    board[base + 9][t] = (board[base + 9][t] + 0.25).min(1.0);
                }
            }
        }

        // Global context [56]
        let mut glob = [0.0f32; 56];
        glob[fam] = 1.0;
        glob[4 + usize::from(self.bakaze_idx.min(1))] = 1.0;
        glob[6 + usize::from(kyoku - 1)] = 1.0;
        glob[10] = (f32::from(self.honba) / 5.0).min(1.0);
        glob[11] = (self.kyotaku as f32 / 5.0).min(1.0);
        glob[12] = ((self.wall_rem.max(0) as f32) / 70.0).min(1.0);
        glob[13] = if self.wall_rem <= 16 { 1.0 } else { 0.0 };
        glob[14] = if self.wall_rem <= 8 { 1.0 } else { 0.0 };
        glob[15] = if self.bakaze_idx >= 2 || (self.bakaze_idx == 1 && kyoku == 4) {
            1.0
        } else {
            0.0
        };

        let my_score = self.scores[seat_us];
        let my_rank = self
            .scores
            .iter()
            .enumerate()
            .filter(|&(i, &sc)| sc > my_score || (sc == my_score && i < seat_us))
            .count();
        glob[16 + my_rank] = 1.0;

        for rel in 0..4 {
            let s_abs = (seat_us + rel) % 4;
            let b = 20 + rel * 7;
            glob[b] = ((self.scores[s_abs] as f32 - 25000.0) / 30000.0).clamp(-2.0, 2.0);
            glob[b + 1] = ((self.scores[s_abs] - my_score) as f32 / 25000.0).clamp(-2.0, 2.0);
            glob[b + 2] = if s_abs == usize::from(self.oya) {
                1.0
            } else {
                0.0
            };
            glob[b + 3] = if self.riichi_abs[s_abs] { 1.0 } else { 0.0 };
            glob[b + 4] = if self.riichi_abs[s_abs] {
                (f32::from(self.riichi_turn_abs[s_abs]) / 18.0).min(1.0)
            } else {
                0.0
            };
            glob[b + 5] = (self.melds_abs[s_abs].len() as f32 / 4.0).min(1.0);
            glob[b + 6] = (self.rivers[s_abs].len() as f32 / 18.0).min(1.0);
        }

        let mut dora_in_hand = 0u32;
        for t in 0..34 {
            dora_in_hand += (u32::from(self.counts34[t]) + u32::from(own_meld_cnt[t]))
                * u32::from(dora_mult[t]);
        }
        let aka_total: u32 = self.aka_hand.iter().filter(|&&b| b).count() as u32
            + self.own_meld_aka.iter().filter(|&&b| b).count() as u32;
        glob[48] = if self.own_open_melds == 0 { 1.0 } else { 0.0 };
        glob[49] = if fam == FAM_POST_CALL_DISCARD {
            1.0
        } else {
            0.0
        };
        glob[50] = (f32::from(cur_sh.max(0)) / 6.0).min(1.0);
        glob[51] = ((dora_in_hand + aka_total) as f32 / 8.0).min(1.0);
        glob[52] = if mask[37] { 1.0 } else { 0.0 };
        let offered_rel = if fam == FAM_CALL_RESPONSE {
            self.offered_from_rel
        } else {
            None
        };
        glob[53] = if offered_rel == Some(1) { 1.0 } else { 0.0 };
        glob[54] = if offered_rel == Some(2) { 1.0 } else { 0.0 };
        glob[55] = if offered_rel == Some(3) { 1.0 } else { 0.0 };

        let mut board_u8 = [[0u8; 34]; 84];
        for c in 0..84 {
            for t in 0..34 {
                board_u8[c][t] = quantize_u8(board[c][t]);
            }
        }
        (board_u8, glob, cur_sh)
    }

    fn build_opponent_tile_features(&self) -> OppTileFeatures {
        let mut vis = self.counts34;
        let mut seen_red = self.aka_hand;
        for &f37 in &self.indicators37 {
            let t = face37_to_t34(f37);
            vis[t] = vis[t].saturating_add(1);
            if f37 >= 34 {
                seen_red[usize::from(f37 - 34)] = true;
            }
        }
        for s in 0..4 {
            for r in &self.rivers[s] {
                if !r.claimed_abs {
                    let t = face37_to_t34(r.face37);
                    vis[t] = vis[t].saturating_add(1);
                    if r.face37 >= 34 {
                        seen_red[usize::from(r.face37 - 34)] = true;
                    }
                }
            }
            for m in &self.melds_abs[s] {
                for &f37 in &m.tiles37[..usize::from(m.len)] {
                    let t = face37_to_t34(f37);
                    vis[t] = vis[t].saturating_add(1);
                    if f37 >= 34 {
                        seen_red[usize::from(f37 - 34)] = true;
                    }
                }
            }
        }
        let mut unseen = [0u8; 34];
        for t in 0..34 {
            unseen[t] = 4u8.saturating_sub(vis[t]);
        }
        let unknown_red = [
            if seen_red[0] { 0.0 } else { 1.0 },
            if seen_red[1] { 0.0 } else { 1.0 },
            if seen_red[2] { 0.0 } else { 1.0 },
        ];

        let mut count = [[0u8; 34]; 4];
        let mut hand_f = [[false; 34]; 4];
        let mut draw_f = [[false; 34]; 4];
        let mut earliest: [[Option<usize>; 34]; 4] = [[None; 34]; 4];
        let mut after_own_riichi = [[false; 34]; 4];
        let mut passed = [[false; 34]; 4];
        let mut since_last = [[false; 34]; 4];
        let mut discards = [0usize; 4];
        let mut riichi_at: [Option<usize>; 4] = [None; 4];
        let mut riichi_tile: [Option<usize>; 4] = [None; 4];
        let mut last_hand: [Option<usize>; 4] = [None; 4];
        let mut streak = [0usize; 4];
        let mut before_riichi: [Vec<bool>; 4] = std::array::from_fn(|_| Vec::with_capacity(24));
        let mut riichi_tsumogiri = [false; 4];

        for &ev in &self.pub_events {
            if let PubEvent::Discard {
                actor,
                f37,
                origin,
                decl_r,
            } = ev
            {
                let s = usize::from((actor + 4 - self.seat) % 4);
                let t = face37_to_t34(f37);
                let idx = discards[s];
                discards[s] += 1;
                count[s][t] += 1;
                if earliest[s][t].is_none() {
                    earliest[s][t] = Some(idx);
                }
                match origin {
                    DiscardOrigin::Hand => {
                        hand_f[s][t] = true;
                        streak[s] = 0;
                    }
                    DiscardOrigin::Draw => {
                        draw_f[s][t] = true;
                        streak[s] += 1;
                    }
                    DiscardOrigin::Unknown => {
                        streak[s] = 0;
                    }
                }
                if riichi_at[s].is_some() {
                    after_own_riichi[s][t] = true;
                }
                if decl_r {
                    riichi_at[s] = Some(idx);
                    riichi_tile[s] = Some(t);
                    riichi_tsumogiri[s] = origin == DiscardOrigin::Draw;
                } else if riichi_at[s].is_none() {
                    if origin == DiscardOrigin::Hand {
                        last_hand[s] = Some(t);
                    }
                    before_riichi[s].push(origin == DiscardOrigin::Draw);
                }
                since_last[s] = [false; 34];
                for o in 0..4 {
                    if o != s {
                        if riichi_at[o].is_some() {
                            passed[o][t] = true;
                        }
                        since_last[o][t] = true;
                    }
                }
            }
        }

        let mut dora = [0.0f32; 34];
        for &f37 in &self.indicators37 {
            dora[DORA_NEXT[face37_to_t34(f37)]] += 1.0;
        }
        let mut visible_melds = [0u8; 34];
        for s_abs in 0..4 {
            for m in &self.melds_abs[s_abs] {
                for &f37 in &m.tiles37[..usize::from(m.len)] {
                    visible_melds[face37_to_t34(f37)] += 1;
                }
            }
        }

        let dealer_rel = usize::from((self.oya + 4 - self.seat) % 4);
        let round_wind = 27 + usize::from(self.bakaze_idx);
        let mut out = Box::new([[[0.0f32; 75]; 34]; 3]);

        for rel_i in 0..3 {
            let s = rel_i + 1;
            let s_abs = (usize::from(self.seat) + s) % 4;
            let mut melded = [0u8; 34];
            let mut meld_suits = [0.0f32; 4];
            let mut meld_honours = false;
            for m in &self.melds_abs[s_abs] {
                for &f37 in &m.tiles37[..usize::from(m.len)] {
                    let t = face37_to_t34(f37);
                    melded[t] += 1;
                    meld_suits[(t / 9).min(3)] += 1.0;
                    if t >= 27 {
                        meld_honours = true;
                    }
                }
            }
            let meld_tiles: f32 = meld_suits.iter().sum();
            let mut river_suits = [0.0f32; 4];
            for t in 0..34 {
                river_suits[(t / 9).min(3)] += f32::from(count[s][t]);
            }
            let river_total: f32 = river_suits.iter().sum();

            let since_riichi = riichi_at[s].map_or(0, |ra| discards[s] - ra);
            let mut other_riichi = 0usize;
            for o in 1..=3 {
                if o != s
                    && self.riichi_status[(usize::from(self.seat) + o) % 4] != RiichiStatus::None
                {
                    other_riichi += 1;
                }
            }
            let seat_wind = 27 + ((s_abs + 4 - usize::from(self.oya)) % 4);
            let br = &before_riichi[s];
            let recent_start = br.len().saturating_sub(6);
            let recent_tsumogiri = br[recent_start..].iter().filter(|&&b| b).count() as f32 / 6.0;
            let n_melds = self.melds_abs[s_abs].len();
            let concealed_slots = 13i32 - 3 * n_melds as i32;
            let riichi_idx = self.riichi_status[s_abs] as usize;
            let score_s = self.scores[s_abs] as f32;
            let is_dealer = if dealer_rel == s { 1.0 } else { 0.0 };

            let is_safe = |tt: usize| -> bool { count[s][tt] > 0 || passed[s][tt] };

            for t in 0..34 {
                let v = &mut out[rel_i][t];
                let suit = (t / 9).min(3);
                v[suit] = 1.0;
                if t < 27 {
                    v[4 + (t % 9)] = 1.0;
                }
                if (27..31).contains(&t) {
                    v[13] = 1.0;
                }
                if t >= 31 {
                    v[14] = 1.0;
                }
                if t == seat_wind {
                    v[15] = 1.0;
                }
                if t == round_wind {
                    v[16] = 1.0;
                }
                v[17] = dora[t] / 4.0;
                v[18] = f32::from(unseen[t]) / 4.0;
                if unseen[t] == 0 {
                    v[19] = 1.0;
                }
                if unseen[t] == 1 {
                    v[20] = 1.0;
                }
                if t < 27 {
                    let r = t % 9;
                    let b = t - r;
                    if r >= 2 {
                        v[21] = f32::from(unseen[b + r - 2]) / 4.0;
                    }
                    if r >= 1 {
                        v[22] = f32::from(unseen[b + r - 1]) / 4.0;
                    }
                    if r <= 7 {
                        v[23] = f32::from(unseen[b + r + 1]) / 4.0;
                    }
                    if r <= 6 {
                        v[24] = f32::from(unseen[b + r + 2]) / 4.0;
                    }
                }
                v[25] = f32::from(count[s][t]) / 4.0;
                if hand_f[s][t] {
                    v[26] = 1.0;
                }
                if draw_f[s][t] {
                    v[27] = 1.0;
                }
                if let Some(e) = earliest[s][t] {
                    v[28] = (e + 1) as f32 / 24.0;
                    if e < 6 {
                        v[29] = 1.0;
                    }
                }
                if after_own_riichi[s][t] {
                    v[30] = 1.0;
                }
                if passed[s][t] {
                    v[31] = 1.0;
                }
                if since_last[s][t] {
                    v[32] = 1.0;
                }
                let mut other_cnt = 0u8;
                for (o, seat_count) in count.iter().enumerate() {
                    if o != s {
                        other_cnt += seat_count[t];
                    }
                }
                v[33] = f32::from(other_cnt) / 4.0;

                if t < 27 {
                    let r = t % 9;
                    let b = t - r;
                    let p_lo = if r >= 3 { Some(b + r - 3) } else { None };
                    let p_hi = if r <= 5 { Some(b + r + 3) } else { None };
                    let s_lo = p_lo.is_some_and(is_safe);
                    let s_hi = p_hi.is_some_and(is_safe);
                    if s_lo {
                        v[34] = 1.0;
                    }
                    if s_hi {
                        v[35] = 1.0;
                    }
                    let ex = usize::from(p_lo.is_some()) + usize::from(p_hi.is_some());
                    let ht = usize::from(s_lo) + usize::from(s_hi);
                    if ht == ex {
                        v[36] = 1.0;
                    }
                    if ht > 0 && ht < ex {
                        v[37] = 1.0;
                    }
                    if r >= 2 && count[s][b + r - 2] > 0 {
                        v[38] = 1.0;
                    }
                    if r >= 1 && count[s][b + r - 1] > 0 {
                        v[39] = 1.0;
                    }
                    if r <= 7 && count[s][b + r + 1] > 0 {
                        v[40] = 1.0;
                    }
                    if r <= 6 && count[s][b + r + 2] > 0 {
                        v[41] = 1.0;
                    }
                }
                if let Some(rt) = riichi_tile[s] {
                    if rt == t {
                        v[45] = 1.0;
                    } else if t < 27 && rt < 27 && (t / 9) == (rt / 9) {
                        let diff = (t % 9) as isize - (rt % 9) as isize;
                        if (-3..=3).contains(&diff) {
                            v[(45isize + diff) as usize] = 1.0;
                        }
                    }
                }
                if let Some(lh) = last_hand[s] {
                    if lh == t {
                        v[52] = 1.0;
                    } else if t < 27 && lh < 27 && (t / 9) == (lh / 9) {
                        let diff = (t % 9) as isize - (lh % 9) as isize;
                        if (-3..=3).contains(&diff) {
                            v[(52isize + diff) as usize] = 1.0;
                        }
                    }
                }
                v[56] = f32::from(melded[t]) / 4.0;
                v[57] = if meld_tiles > 0.0 {
                    meld_suits[suit] / meld_tiles
                } else {
                    0.0
                };
                v[58] = if river_total > 0.0 {
                    river_suits[suit] / river_total
                } else {
                    0.0
                };
                v[59] = f32::from(visible_melds[t]) / 4.0;
                v[60 + riichi_idx] = 1.0;
                v[63] = n_melds as f32 / 4.0;
                v[64] = discards[s] as f32 / 24.0;
                v[65] = concealed_slots as f32 / 13.0;
                v[66] = since_riichi as f32 / 24.0;
                v[67] = streak[s] as f32 / 8.0;
                v[68] = is_dealer;
                v[69] = other_riichi as f32 / 2.0;
                v[70] = self.wall_rem as f32 / 70.0;
                v[71] = score_s / 100000.0;
                if meld_honours {
                    v[72] = 1.0;
                }
                if riichi_tsumogiri[s] {
                    v[73] = 1.0;
                }
                v[74] = recent_tsumogiri;
            }
        }

        (out, unknown_red, unseen)
    }

    fn compute_extra_defense_tile_channels(
        &self,
        tiles75: &[[[f32; 75]; 34]; 3],
    ) -> [[f32; 34]; 8] {
        let mut extra = [[0.0f32; 34]; 8];
        let mut last_change = [-1isize; 3];
        for (idx, &ev) in self.pub_events.iter().enumerate() {
            match ev {
                PubEvent::Discard { actor, origin, .. } => {
                    let rel = usize::from((actor + 4 - self.seat) % 4);
                    if (1..=3).contains(&rel) && origin != DiscardOrigin::Draw {
                        last_change[rel - 1] = idx as isize;
                    }
                }
                PubEvent::Meld { actor, .. } | PubEvent::KanDeclared { actor, .. } => {
                    let rel = usize::from((actor + 4 - self.seat) % 4);
                    if (1..=3).contains(&rel) {
                        last_change[rel - 1] = idx as isize;
                    }
                }
                _ => {}
            }
        }
        for (idx, &ev) in self.pub_events.iter().enumerate() {
            if let PubEvent::Discard { actor, f37, .. } = ev {
                let rel = usize::from((actor + 4 - self.seat) % 4);
                let t34 = face37_to_t34(f37);
                for oi in 0..3 {
                    if rel != oi + 1 && (idx as isize) > last_change[oi] {
                        extra[oi][t34] = 1.0;
                    }
                }
            }
        }

        for t in 0..34 {
            let mut r_near = false;
            let mut l_near = false;
            for opp_tiles in tiles75 {
                if opp_tiles[t][43..48].iter().sum::<f32>() > 0.0 {
                    r_near = true;
                }
                if opp_tiles[t][50..55].iter().sum::<f32>() > 0.0 {
                    l_near = true;
                }
            }
            if r_near {
                extra[3][t] = 1.0;
            }
            if l_near {
                extra[4][t] = 1.0;
            }
            extra[5][t] = tiles75[0][t][19];
            extra[6][t] = tiles75[0][t][20];
        }

        for s in 0..3 {
            let b = s * 9;
            for r in 0..9 {
                let mut m = f32::INFINITY;
                if r > 0 {
                    m = m.min(tiles75[0][b + r - 1][18]);
                }
                if r < 8 {
                    m = m.min(tiles75[0][b + r + 1][18]);
                }
                extra[7][b + r] = if m.is_finite() { m } else { 0.0 };
            }
        }
        extra
    }

    fn build_event_seq_v5(&self) -> ([[u8; EV_SEQ_DIM_V5]; EV_SEQ_LEN_V5], [f32; 3]) {
        let mut seq = [[0u8; EV_SEQ_DIM_V5]; EV_SEQ_LEN_V5];
        let mut opp_pushed = [0.0f32; 3];

        let mut turns = [0u8; 4];
        let mut riichi_active = [false; 4];
        let mut river_masks = [0u64; 4];
        let mut passed_after_r = [0u64; 4];
        let mut dora_mask = 0u64;
        let mut prev_was_draw_by: i8 = -1;

        let mut prev_suit = [-1i8; 4];
        let mut prev_rank = [-1i8; 4];
        let mut suit_cnts = [[0u8; 3]; 4];
        let mut suit_run = [0u8; 4];

        let viewer_us = usize::from(self.seat);
        let mut packed_rows: Vec<[u8; EV_SEQ_DIM_V5]> = Vec::with_capacity(self.pub_events.len());

        for &ev in &self.pub_events {
            match ev {
                PubEvent::Draw { actor } => {
                    prev_was_draw_by = actor as i8;
                }
                PubEvent::Dora { f37 } => {
                    dora_mask |= 1u64 << DORA_NEXT[face37_to_t34(f37)];
                    packed_rows.push([1, 4, 8, f37, 0, 0, 0, 0, 0, 18, 0, 18, 0, 0, 0, 0, 4, 37]);
                }
                PubEvent::RiichiEstablished { actor } => {
                    let a = usize::from(actor);
                    riichi_active[a] = true;
                    let rel = (actor + 4 - self.seat) % 4;
                    let sc = suit_cnts[a];
                    let s_max = sc[0].max(sc[1]).max(sc[2]).min(12);
                    let s_min = sc[0].min(sc[1]).min(sc[2]).min(12);
                    let s_dist = u8::from(sc[0] > 0) + u8::from(sc[1] > 0) + u8::from(sc[2] > 0);
                    packed_rows.push([
                        1,
                        rel,
                        7,
                        0,
                        0,
                        1,
                        turns[a].min(24),
                        0,
                        0,
                        18,
                        0,
                        18,
                        s_max,
                        s_min,
                        s_dist,
                        suit_run[a].min(8),
                        4,
                        37,
                    ]);
                    prev_was_draw_by = -1;
                }
                PubEvent::Discard {
                    actor,
                    f37,
                    origin,
                    decl_r,
                } => {
                    let a = usize::from(actor);
                    let t34 = face37_to_t34(f37);
                    let bit = 1u64 << t34;
                    let rel = (actor + 4 - self.seat) % 4;
                    let actor_t = turns[a].min(24);
                    let mut other_r = 0u8;
                    let mut safe_cnt = 0u8;
                    for o in 0..4 {
                        if o != a && riichi_active[o] {
                            other_r += 1;
                            if ((river_masks[o] | passed_after_r[o]) & bit) != 0 {
                                safe_cnt += 1;
                            }
                        }
                    }
                    let any_gb = safe_cnt > 0;
                    let all_gb = other_r > 0 && safe_cnt == other_r;
                    let push = other_r > 0 && safe_cnt < other_r;
                    let is_d = (dora_mask & bit) != 0 || f37 >= 34;
                    let after_draw = prev_was_draw_by == actor as i8;
                    let flags = u8::from(is_d)
                        | (u8::from(other_r > 0) << 1)
                        | (u8::from(any_gb) << 2)
                        | (u8::from(all_gb) << 3)
                        | (u8::from(push) << 4)
                        | (u8::from(after_draw) << 5);
                    if push && (1..=3).contains(&rel) {
                        opp_pushed[usize::from(rel - 1)] =
                            (opp_pushed[usize::from(rel - 1)] + 0.34).min(1.0);
                    }

                    let (ss_a, da, ss_v, dv) = if t34 < 27 {
                        let cur_s = (t34 / 9) as i8;
                        let cur_r = (t34 % 9) as i8;
                        let ps_a = prev_suit[a];
                        let (sa, d_a, run_a) = if ps_a == cur_s {
                            (
                                1u8,
                                (cur_r - prev_rank[a] + 8) as u8,
                                (suit_run[a] + 1).min(8),
                            )
                        } else if ps_a >= 0 {
                            (0u8, 17u8, 1u8)
                        } else {
                            (0u8, 18u8, 1u8)
                        };
                        let ps_v = prev_suit[viewer_us];
                        let (sv, d_v) = if ps_v == cur_s {
                            (1u8, (cur_r - prev_rank[viewer_us] + 8) as u8)
                        } else if ps_v >= 0 {
                            (0u8, 17u8)
                        } else {
                            (0u8, 18u8)
                        };
                        suit_cnts[a][cur_s as usize] =
                            suit_cnts[a][cur_s as usize].saturating_add(1);
                        prev_suit[a] = cur_s;
                        prev_rank[a] = cur_r;
                        suit_run[a] = run_a;
                        (sa, d_a, sv, d_v)
                    } else {
                        prev_suit[a] = -1;
                        prev_rank[a] = -1;
                        suit_run[a] = 0;
                        (0, 18, 0, 18)
                    };

                    let sc = suit_cnts[a];
                    let s_max = sc[0].max(sc[1]).max(sc[2]).min(12);
                    let s_min = sc[0].min(sc[1]).min(sc[2]).min(12);
                    let s_dist = u8::from(sc[0] > 0) + u8::from(sc[1] > 0) + u8::from(sc[2] > 0);
                    packed_rows.push([
                        1,
                        rel,
                        1,
                        f37,
                        origin as u8,
                        u8::from(decl_r),
                        actor_t,
                        flags,
                        ss_a,
                        da,
                        ss_v,
                        dv,
                        s_max,
                        s_min,
                        s_dist,
                        suit_run[a],
                        4,
                        37,
                    ]);

                    turns[a] = turns[a].saturating_add(1);
                    river_masks[a] |= bit;
                    for o in 0..4 {
                        if o != a && riichi_active[o] {
                            passed_after_r[o] |= bit;
                        }
                    }
                    if decl_r {
                        riichi_active[a] = true;
                    }
                    prev_was_draw_by = -1;
                }
                PubEvent::Meld {
                    actor,
                    kind,
                    len,
                    tiles37,
                    src,
                } => {
                    let a = usize::from(actor);
                    let rel = (actor + 4 - self.seat) % 4;
                    let k_code = 2 + kind.reader_idx() as u8;
                    let f37 = tiles37[0];
                    let t34 = face37_to_t34(f37);
                    let (ss_a, da, ss_v, dv) = if t34 < 27 {
                        let cur_s = (t34 / 9) as i8;
                        let cur_r = (t34 % 9) as i8;
                        let ps_a = prev_suit[a];
                        let (sa, d_a) = if ps_a == cur_s {
                            (1u8, (cur_r - prev_rank[a] + 8) as u8)
                        } else if ps_a >= 0 {
                            (0u8, 17u8)
                        } else {
                            (0u8, 18u8)
                        };
                        let ps_v = prev_suit[viewer_us];
                        let (sv, d_v) = if ps_v == cur_s {
                            (1u8, (cur_r - prev_rank[viewer_us] + 8) as u8)
                        } else if ps_v >= 0 {
                            (0u8, 17u8)
                        } else {
                            (0u8, 18u8)
                        };
                        (sa, d_a, sv, d_v)
                    } else {
                        (0, 18, 0, 18)
                    };
                    let sc = suit_cnts[a];
                    let s_max = sc[0].max(sc[1]).max(sc[2]).min(12);
                    let s_min = sc[0].min(sc[1]).min(sc[2]).min(12);
                    let s_dist = u8::from(sc[0] > 0) + u8::from(sc[1] > 0) + u8::from(sc[2] > 0);
                    let src_rel = if let Some(s_abs) = src
                        && kind != PubMeldKind::ClosedKan
                    {
                        (s_abs + 4 - self.seat) % 4
                    } else {
                        4
                    };
                    let min_t34 = if kind == PubMeldKind::Chi && len > 0 {
                        tiles37[..usize::from(len)]
                            .iter()
                            .map(|&f| face37_to_t34(f) as u8)
                            .min()
                            .unwrap_or(37)
                    } else {
                        37
                    };
                    packed_rows.push([
                        1,
                        rel,
                        k_code,
                        f37,
                        0,
                        0,
                        turns[a].min(24),
                        0,
                        ss_a,
                        da,
                        ss_v,
                        dv,
                        s_max,
                        s_min,
                        s_dist,
                        suit_run[a],
                        src_rel,
                        min_t34,
                    ]);
                    prev_was_draw_by = -1;
                }
                PubEvent::KanDeclared { .. } => {
                    prev_was_draw_by = -1;
                }
            }
        }

        let start = packed_rows.len().saturating_sub(EV_SEQ_LEN_V5);
        for (i, row) in packed_rows[start..].iter().enumerate() {
            seq[i] = *row;
        }
        (seq, opp_pushed)
    }
}

#[inline]
fn quantize_u8(val: f32) -> u8 {
    (val * 255.0).round_ties_even().clamp(0.0, 255.0) as u8
}

fn compute_suji(genbutsu: &[bool; 34]) -> [f32; 34] {
    let mut suji = [0.0f32; 34];
    for s in 0..3 {
        let b = s * 9;
        if genbutsu[b + 3] {
            suji[b] = 1.0;
            suji[b + 6] = 1.0;
        }
        if genbutsu[b + 4] {
            suji[b + 1] = 1.0;
            suji[b + 7] = 1.0;
        }
        if genbutsu[b + 5] {
            suji[b + 2] = 1.0;
            suji[b + 8] = 1.0;
        }
        suji[b + 3] =
            0.5 * f32::from(u8::from(genbutsu[b])) + 0.5 * f32::from(u8::from(genbutsu[b + 6]));
        suji[b + 4] =
            0.5 * f32::from(u8::from(genbutsu[b + 1])) + 0.5 * f32::from(u8::from(genbutsu[b + 7]));
        suji[b + 5] =
            0.5 * f32::from(u8::from(genbutsu[b + 2])) + 0.5 * f32::from(u8::from(genbutsu[b + 8]));
    }
    suji
}

fn compute_efficiency_channels_lut(
    counts34: &[u8; 34],
    meld_counts: &[u8; 34],
    unseen34: &[u8; 34],
    dora_mult: &[u8; 34],
    legal_disc34: &[bool; 34],
    can_riichi: bool,
    own_river_mask34: u64,
) -> (i8, [[f32; 34]; 8]) {
    let mut eff = [[0.0f32; 34]; 8];
    let lut = luts();
    let n_tiles: usize = counts34.iter().map(|&c| usize::from(c)).sum();
    let n_meld = 4usize.saturating_sub(n_tiles / 3);
    let base_codes = encode34(counts34);
    let cur_sh = lut.shanten(counts34, &base_codes, n_meld);
    let mut owned = std::array::from_fn(|k| counts34[k] + meld_counts[k]);

    if n_tiles % 3 == 2 {
        let mut post_sh = [99i8; 34];
        let mut post_uk = [0u32; 34];
        let mut post_dora_uk = [0u32; 34];
        let mut riichi_ok = [false; 34];
        let mut best_sh = 99i8;

        let mut c_work = *counts34;
        let mut codes_work = base_codes;

        for t in 0..34 {
            if !legal_disc34[t] || c_work[t] == 0 {
                continue;
            }
            c_work[t] -= 1;
            let st = (t / 9).min(3);
            codes_work[st] -= POW34[t];
            let sh = lut.shanten(&c_work, &codes_work, n_meld);
            post_sh[t] = sh;
            if sh < best_sh {
                best_sh = sh;
            }
            c_work[t] += 1;
            codes_work[st] += POW34[t];
        }

        let mut max_uk_at_best = 0u32;
        for t in 0..34 {
            if best_sh < 99 && post_sh[t] <= best_sh + 1 && c_work[t] > 0 {
                c_work[t] -= 1;
                let st = (t / 9).min(3);
                codes_work[st] -= POW34[t];
                let base_sh = post_sh[t];
                let mut uk = 0u32;
                let mut duk = 0u32;
                for draw_t in 0..34 {
                    let rem = unseen34[draw_t];
                    if rem == 0 || c_work[draw_t] >= 4 {
                        continue;
                    }
                    c_work[draw_t] += 1;
                    let sd = (draw_t / 9).min(3);
                    codes_work[sd] += POW34[draw_t];
                    let nsh = lut.shanten(&c_work, &codes_work, n_meld);
                    if nsh < base_sh {
                        uk += u32::from(rem);
                        if dora_mult[draw_t] > 0 {
                            duk += u32::from(rem) * u32::from(dora_mult[draw_t]);
                        }
                        if base_sh == 0 {
                            eff[4][draw_t] = 1.0;
                        }
                    }
                    c_work[draw_t] -= 1;
                    codes_work[sd] -= POW34[draw_t];
                }
                post_uk[t] = uk;
                post_dora_uk[t] = duk;
                if base_sh == best_sh && uk > max_uk_at_best {
                    max_uk_at_best = uk;
                }
                if can_riichi && base_sh == 0 {
                    owned[t] -= 1;
                    riichi_ok[t] = lut.wait_mask_34(&c_work, &codes_work, n_meld, &owned) != 0;
                    owned[t] += 1;
                }
                c_work[t] += 1;
                codes_work[st] += POW34[t];
            }
        }

        for t in 0..34 {
            if post_sh[t] < 99 {
                eff[0][t] = if post_sh[t] == best_sh { 1.0 } else { 0.0 };
                eff[1][t] = f32::from((post_sh[t] - best_sh).min(2)) / 2.0;
                eff[2][t] = (post_uk[t] as f32 / 40.0).min(1.0);
                eff[3][t] = if post_sh[t] == best_sh && max_uk_at_best > 0 {
                    post_uk[t] as f32 / max_uk_at_best as f32
                } else {
                    0.0
                };
                eff[6][t] = if riichi_ok[t] { 1.0 } else { 0.0 };
                eff[7][t] = (post_dora_uk[t] as f32 / 8.0).min(1.0);
            }
        }
    } else if cur_sh == 0 {
        let wmask = lut.wait_mask_34(counts34, &base_codes, n_meld, &owned);
        let mut rem = wmask;
        while rem != 0 {
            let draw_t = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            eff[4][draw_t] = 1.0;
        }
    }

    let mut rm = own_river_mask34;
    while rm != 0 {
        let t = rm.trailing_zeros() as usize;
        rm &= rm - 1;
        eff[5][t] = 1.0;
    }

    (cur_sh, eff)
}

fn build_event_payload(ev: PubEvent, viewer_abs: u8) -> [f32; READER_EVENT_DIM] {
    let mut x = [0.0f32; READER_EVENT_DIM];
    match ev {
        PubEvent::Draw { actor } => {
            let rel = usize::from((actor + 4 - viewer_abs) % 4);
            x[rel] = 1.0;
            x[4] = 1.0;
        }
        PubEvent::Discard {
            actor,
            f37,
            origin,
            decl_r,
        } => {
            let rel = usize::from((actor + 4 - viewer_abs) % 4);
            x[rel] = 1.0;
            x[5] = 1.0;
            x[10 + usize::from(f37)] = 1.0;
            x[47 + origin as usize] = 1.0;
            if decl_r {
                x[97] = 1.0;
            }
        }
        PubEvent::Meld {
            actor,
            kind,
            len,
            tiles37,
            src,
        }
        | PubEvent::KanDeclared {
            actor,
            kind,
            len,
            tiles37,
            src,
        } => {
            let rel = usize::from((actor + 4 - viewer_abs) % 4);
            x[rel] = 1.0;
            x[6] = 1.0;
            if matches!(ev, PubEvent::KanDeclared { .. }) {
                x[98] = 1.0;
            }
            if let Some(src_abs) = src {
                let src_rel = usize::from((src_abs + 4 - viewer_abs) % 4);
                x[50 + src_rel] = 1.0;
                x[91] = 1.0;
            }
            for &f37 in &tiles37[..usize::from(len)] {
                x[54 + usize::from(f37)] += 0.25;
            }
            x[92 + kind.reader_idx()] = 1.0;
        }
        PubEvent::RiichiEstablished { actor } => {
            let rel = usize::from((actor + 4 - viewer_abs) % 4);
            x[rel] = 1.0;
            x[8] = 1.0;
        }
        PubEvent::Dora { f37 } => {
            x[9] = 1.0;
            x[10 + usize::from(f37)] = 1.0;
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use arena_engine::state_4p::GameState;
    use arena_engine::state_4p::legal_actions::GameStateLegalActions;

    #[test]
    fn tracker_runs_full_game_zero_json_without_panics() {
        let mut st = GameState::new(0, false, Some(42), 0, GameRule::default_tenhou());
        let mut trackers = [
            OnlineV5Tracker::new(0),
            OnlineV5Tracker::new(1),
            OnlineV5Tracker::new(2),
            OnlineV5Tracker::new(3),
        ];
        let mut cursors = [0usize; 4];
        let mut decisions = 0usize;

        while !st.is_done {
            let mut acts = std::collections::HashMap::new();
            for &pid in &st.active_players {
                let p = usize::from(pid);
                let now = st.events.len();
                trackers[p].feed_engine_events(&st.events[cursors[p]..now], &st.rule);
                cursors[p] = now;

                let legals = st._get_legal_actions_internal(pid);
                let payload = trackers[p].prepare_decision(&legals, &st.rule);
                if let Some(feat) = payload.features {
                    decisions += 1;
                    // Sanity checks: finite values & legal mask matches
                    assert!(feat.g_pre.iter().all(|v| v.is_finite()));
                    assert!(feat.call_feat.iter().flatten().all(|v| v.is_finite()));
                    assert!(
                        feat.r_tiles
                            .iter()
                            .flatten()
                            .flatten()
                            .all(|v| v.is_finite())
                    );
                    assert!(feat.mask_46.iter().any(|&b| b));
                }
                if let Some(a) = legals.first() {
                    acts.insert(pid, a.clone());
                }
            }
            st.step(&acts);
        }
        assert!(decisions >= 5);
    }

    #[test]
    fn on_ankan_does_not_mark_own_meld_aka_without_red_tile() {
        let mut tr = OnlineV5Tracker::new(0);
        let ok = tr.feed_mjai_value(&serde_json::json!({
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000, 25000, 25000, 25000],
            "dora_marker": "1m",
            "tehais": [["5m", "5m", "5m", "5m", "1p", "2p", "3p", "4p", "5p", "6p", "7s", "8s", "9s"], [], [], []]
        }));
        assert!(ok);
        assert!(tr.feed_mjai_value(&serde_json::json!({
            "type": "ankan",
            "actor": 0,
            "consumed": ["5m", "5m", "5m", "5m"]
        })));
        assert_eq!(tr.own_meld_aka, [false; 3]);
    }

    #[test]
    fn mjai_start_kyoku_tracks_multi_aka_hand_counts() {
        let mut tr = OnlineV5Tracker::new(0);
        assert!(tr.feed_mjai_value(&serde_json::json!({
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000, 25000, 25000, 25000],
            "dora_marker": "1m",
            "tehais": [["5pr", "5pr", "1m", "2m", "3m", "4m", "5m", "6m", "7m", "1s", "2s", "3s", "4s"], [], [], []]
        })));
        assert_eq!(tr.aka_hand_cnt[1], 2);
        assert!(tr.aka_hand[1]);
        assert!(tr.feed_mjai_value(&serde_json::json!({
            "type": "dahai",
            "actor": 0,
            "pai": "5pr",
            "tsumogiri": false
        })));
        assert_eq!(tr.aka_hand_cnt[1], 1);
        assert!(tr.aka_hand[1], "second red 5p must remain tracked in hand");
    }
}
