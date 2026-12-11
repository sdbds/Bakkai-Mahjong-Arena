//! Standard 4P MJAI logs -> verified Mahjong decision & ground-truth hand records.
use crate::style_tally::StyleTallyTracker;
use arena_rules::mjai_replay::MjaiReplay;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub const NATIVE_LABEL_SOURCE: &str = "mjai-native-replay-v1";
pub const STANDARD_YONMA_DOMAIN: &str = "standard.yonma";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GameSplit {
    Train,
    Calibration,
    Test,
}
impl GameSplit {
    pub fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Calibration => "calibration",
            Self::Test => "test",
        }
    }
}
pub type Stats = BTreeMap<String, usize>;

#[derive(Clone, Debug, Serialize)]
pub struct KyokuRejection {
    pub game_id: String,
    pub kyoku_id: String,
    pub event_id: usize,
    pub reason: String,
}

fn hash64(text: &str) -> u64 {
    let digest = Sha256::digest(text.as_bytes());
    u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

fn sample_uniform_hash(threshold: u64, mut make_key: impl FnMut(u64) -> String) -> u64 {
    let mut attempt = 0u64;
    loop {
        let draw = hash64(&make_key(attempt));
        if draw >= threshold {
            return draw;
        }
        attempt = attempt.wrapping_add(1);
    }
}

fn canonical_split_tile(pai: &str) -> String {
    face(pai).map(mjai).unwrap_or_else(|_| pai.to_owned())
}

pub fn split_of(events: &[Value], test_per_mille: u64, cal_per_mille: u64) -> Option<GameSplit> {
    let first = events.iter().find(|e| e["type"] == "start_kyoku")?;
    let tehais: Vec<Vec<String>> = first["tehais"]
        .as_array()?
        .iter()
        .map(|hand| {
            let mut tiles: Vec<String> = hand
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|t| t.as_str().map(canonical_split_tile))
                        .collect()
                })
                .unwrap_or_default();
            tiles.sort_unstable();
            tiles
        })
        .collect();
    let dora_marker = first["dora_marker"]
        .as_str()
        .map(|s| json!(canonical_split_tile(s)))
        .unwrap_or_else(|| first["dora_marker"].clone());
    let key = json!([tehais, dora_marker, first["scores"]]).to_string();
    let bucket = hash64(&key) % 1000;
    Some(if bucket < test_per_mille {
        GameSplit::Test
    } else if bucket < test_per_mille.saturating_add(cal_per_mille) {
        GameSplit::Calibration
    } else {
        GameSplit::Train
    })
}

fn face(pai: &str) -> Result<u8, String> {
    let honours = ["E", "S", "W", "N", "P", "F", "C"];
    if let Some(i) = honours.iter().position(|h| *h == pai) {
        return Ok(27 + i as u8);
    }
    match pai.as_bytes() {
        [n @ b'1'..=b'7', b'z'] => Ok(27 + (n - b'1')),
        [b'0', b'm'] => Ok(34),
        [b'0', b'p'] => Ok(35),
        [b'0', b's'] => Ok(36),
        [b'5', b'm', b'r'] => Ok(34),
        [b'5', b'p', b'r'] => Ok(35),
        [b'5', b's', b'r'] => Ok(36),
        [n @ b'1'..=b'9', b'm'] => Ok(n - b'1'),
        [n @ b'1'..=b'9', b'p'] => Ok(9 + (n - b'1')),
        [n @ b'1'..=b'9', b's'] => Ok(18 + (n - b'1')),
        _ => Err(format!("tile:{pai}")),
    }
}

fn mjai(face: u8) -> String {
    match face {
        34 => "5mr".into(),
        35 => "5pr".into(),
        36 => "5sr".into(),
        27..34 => ["E", "S", "W", "N", "P", "F", "C"][usize::from(face - 27)].into(),
        f => format!("{}{}", f % 9 + 1, ["m", "p", "s"][usize::from(f / 9)]),
    }
}

fn kind_of(face: u8) -> u8 {
    if face >= 34 {
        [4, 13, 22][usize::from(face - 34)]
    } else {
        face
    }
}

#[derive(Clone)]
struct Meld {
    kind: &'static str,
    tiles: Vec<u8>,
    source: Option<usize>,
    called_index: Option<u8>,
}

enum Public {
    Dora(u8),
    Draw(usize),
    Discard(usize, u8, &'static str, bool),
    RiichiEstablished(usize),
    Meld(usize, Meld),
    KanDeclared(usize, Meld),
}

#[derive(Clone, Copy)]
enum Prev {
    Draw(usize, u8),
    Call(usize),
}

struct Kyoku {
    oya: usize,
    round_wind: u64,
    kyoku: u8,
    honba: u64,
    sticks: u64,
    scores: [i64; 4],
    river: [Vec<Value>; 4],
    melds: [Vec<Meld>; 4],
    riichi: [&'static str; 4],
    pending_riichi: [bool; 4],
    indicators: Vec<u8>,
    events: Vec<Public>,
    live_wall: i64,
    prev: Option<Prev>,
}

fn rel(s: usize, a: usize) -> usize {
    (s + 4 - a) % 4
}

fn meld_json(m: &Meld, a: usize) -> Value {
    let mut obj = json!({"kind": m.kind, "tiles": m.tiles, "source": m.source.map(|s| rel(s, a))});
    if let Some(ci) = m.called_index {
        obj["called_index"] = json!(ci);
    }
    obj
}

fn event_json(e: &Public, a: usize) -> Value {
    match e {
        Public::Dora(f) => json!({"kind": "Dora", "face": f}),
        Public::Draw(s) => json!({"kind": "Draw", "actor": rel(*s, a)}),
        Public::RiichiEstablished(s) => json!({"kind": "RiichiEstablished", "actor": rel(*s, a)}),
        Public::Discard(s, f, origin, declares) => json!({"kind": "Discard", "actor": rel(*s, a),
            "face": f, "origin": origin, "declares_riichi": declares}),
        Public::Meld(s, m) => {
            json!({"kind": "Meld", "actor": rel(*s, a), "meld": meld_json(m, a)})
        }
        Public::KanDeclared(s, m) => {
            json!({"kind": "KanDeclared", "actor": rel(*s, a), "meld": meld_json(m, a)})
        }
    }
}

fn str_field<'a>(e: &'a Value, key: &str) -> Result<&'a str, String> {
    e[key].as_str().ok_or_else(|| format!("field:{key}"))
}
fn seat_field(e: &Value, key: &str) -> Result<usize, String> {
    e[key]
        .as_u64()
        .filter(|&s| s < 4)
        .map(|s| s as usize)
        .ok_or_else(|| format!("field:{key}"))
}
fn faces(e: &Value, key: &str) -> Result<Vec<u8>, String> {
    e[key]
        .as_array()
        .ok_or_else(|| format!("field:{key}"))?
        .iter()
        .map(|t| face(t.as_str().unwrap_or("")))
        .collect()
}
fn rep(r: Result<impl Sized, &'static str>) -> Result<(), String> {
    r.map(|_| ()).map_err(str::to_owned)
}

fn hand_contains_all(hand: &[u8], needed: &[u8]) -> bool {
    let mut counts = [0u8; 37];
    for &t in hand {
        if let Some(slot) = counts.get_mut(usize::from(t)) {
            *slot = slot.saturating_add(1);
        }
    }
    for &t in needed {
        match counts.get_mut(usize::from(t)) {
            Some(slot) if *slot > 0 => *slot -= 1,
            _ => return false,
        }
    }
    true
}

impl Kyoku {
    fn start(e: &Value) -> Result<Self, String> {
        let wind = ["E", "S", "W", "N"];
        let round_wind = wind
            .iter()
            .position(|w| e["bakaze"] == *w)
            .ok_or("field:bakaze")? as u64;
        let scores: Vec<i64> = e["scores"]
            .as_array()
            .filter(|s| s.len() == 4)
            .ok_or("field:scores")?
            .iter()
            .map(|s| s.as_i64().ok_or("field:scores"))
            .collect::<Result<_, _>>()?;
        let indicator = face(str_field(e, "dora_marker")?)?;
        let kyoku = e["kyoku"]
            .as_u64()
            .filter(|&k| (1..=4).contains(&k))
            .ok_or("field:kyoku")? as u8;
        Ok(Self {
            oya: seat_field(e, "oya")?,
            round_wind,
            kyoku,
            honba: e["honba"].as_u64().ok_or("field:honba")?,
            sticks: e["kyotaku"].as_u64().ok_or("field:kyotaku")?,
            scores: scores.try_into().map_err(|_| "field:scores")?,
            river: Default::default(),
            melds: Default::default(),
            riichi: ["None"; 4],
            pending_riichi: [false; 4],
            indicators: vec![indicator],
            events: vec![Public::Dora(indicator)],
            live_wall: 70,
            prev: None,
        })
    }

    fn claim(&mut self, target: usize, tile: u8) -> Result<(), String> {
        let last = self.river[target]
            .last_mut()
            .ok_or("claimed-tile-missing")?;
        if last["face"].as_u64() != Some(u64::from(tile)) || last["claimed"] == true {
            return Err("claimed-tile-missing".into());
        }
        last["claimed"] = json!(true);
        Ok(())
    }

    fn reader_context(
        &self,
        replay: &MjaiReplay,
        actor: usize,
        event_id: usize,
    ) -> Result<Value, String> {
        let source_state_event_id = event_id.checked_sub(1).ok_or("reader-no-source-event")?;
        let opponents = (1..4)
            .map(|offset| {
                let seat = (actor + offset) % 4;
                let furiten = replay.furiten(seat)?;
                if furiten.reached != (self.riichi[seat] != "None") {
                    return Err("reader-riichi-state-mismatch");
                }
                Ok(json!({
                    "concealed": replay.concealed_faces(seat)?,
                    "source_state_event_id": source_state_event_id,
                    "native_shanten": replay.shanten(seat)?,
                    "furiten": furiten,
                }))
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        Ok(json!({"schema": "defense-reader-context-v1", "opponents": opponents}))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "build discard records from shared replay state and per-sample identifiers and weights"
    )]
    fn decision(
        &self,
        replay: &MjaiReplay,
        game_id: &str,
        kyoku: usize,
        event_id: usize,
        split: GameSplit,
        inclusion: f64,
        a: usize,
        discarded: u8,
    ) -> Result<Value, String> {
        let current_draw = match self.prev {
            Some(Prev::Draw(s, f)) if s == a => Some(f),
            Some(Prev::Call(s)) if s == a => None,
            _ => return Err("no-preceding-draw-or-call".into()),
        };
        let own = replay.concealed_faces(a)?;
        if own.len() != 14 - 3 * self.melds[a].len() {
            return Err("own-hand-size".into());
        }
        if current_draw.is_some_and(|d| !own.contains(&d)) || !own.contains(&discarded) {
            return Err("discard-or-draw-not-in-hand".into());
        }
        if self.live_wall != i64::from(replay.drawable()) {
            return Err("live-wall-mismatch".into());
        }
        let declares = self.pending_riichi[a];
        let keys: Vec<(u8, bool)> = if self.riichi[a] == "Established" {
            vec![(current_draw.ok_or("riichi-without-draw")?, false)]
        } else {
            let mut kuikae_forb = [false; 34];
            if current_draw.is_none()
                && let Some(last_m) = self.melds[a].last()
                && matches!(last_m.kind, "Chi" | "Pon")
                && let Some(c_idx) = last_m.called_index.map(usize::from)
                && let Some(&called_f) = last_m.tiles.get(c_idx)
            {
                let ct = usize::from(kind_of(called_f));
                kuikae_forb[ct] = true;
                if last_m.kind == "Chi" && ct < 27 {
                    let mut mt: Vec<usize> = last_m
                        .tiles
                        .iter()
                        .map(|&x| usize::from(kind_of(x)))
                        .collect();
                    mt.sort_unstable();
                    if mt.first() == Some(&ct) && (ct % 9) <= 5 {
                        kuikae_forb[ct + 3] = true;
                    } else if mt.last() == Some(&ct) && (ct % 9) >= 3 {
                        kuikae_forb[ct - 3] = true;
                    }
                }
            }
            let unique_faces: Vec<u8> = own
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .filter(|&f| !kuikae_forb[usize::from(kind_of(f))])
                .collect();
            let mut keys: Vec<_> = unique_faces.iter().map(|&f| (f, false)).collect();
            let is_closed = self.melds[a].iter().all(|m| m.kind == "ClosedKan");
            if declares
                || (current_draw.is_some()
                    && is_closed
                    && self.scores[a] >= 1000
                    && self.live_wall >= 4)
            {
                let mut c34 = [0u8; 34];
                for &f in &own {
                    let t = usize::from(kind_of(f));
                    c34[t] = c34[t].saturating_add(1);
                }
                let n_meld = self.melds[a].len();
                let lut = arena_lut::lut::luts();
                for &f in &unique_faces {
                    let t = usize::from(kind_of(f));
                    if c34[t] == 0 {
                        continue;
                    }
                    c34[t] -= 1;
                    let codes = arena_lut::lut::encode34(&c34);
                    let is_tenpai = lut.shanten(&c34, &codes, n_meld) == 0;
                    c34[t] += 1;
                    if is_tenpai {
                        keys.push((f, true));
                    }
                }
            }
            keys
        };
        if !keys.contains(&(discarded, declares)) {
            return Err("recorded-key-not-candidate".into());
        }
        let seats: Vec<Value> = (0..4)
            .map(|r| {
                let s = (a + r) % 4;
                json!({
                    "discards": self.river[s],
                    "melds": self.melds[s].iter().map(|m| meld_json(m, a)).collect::<Vec<_>>(),
                    "riichi": self.riichi[s],
                    "concealed_slots": (if r == 0 { 14 } else { 13 }) - 3 * self.melds[s].len(),
                    "wind": rel(s, self.oya),
                    "score": self.scores[s],
                })
            })
            .collect();
        let (mut counts, mut waits, mut opp_melds) = (Vec::new(), Vec::new(), Vec::new());
        for j in 1..4 {
            let s = (a + j) % 4;
            let c = replay.concealed_types(s)?;
            if usize::from(c.iter().copied().sum::<u8>()) != 13 - 3 * self.melds[s].len() {
                return Err("opponent-hand-size".into());
            }
            if i64::from(replay.score(s)?) != self.scores[s] {
                return Err("score-mismatch".into());
            }
            counts.push(c.to_vec());
            waits.push(replay.shape_waits(s)?.to_vec());
            opp_melds.push(
                self.melds[s]
                    .iter()
                    .map(|m| m.tiles.clone())
                    .collect::<Vec<_>>(),
            );
        }
        let ron = keys
            .iter()
            .map(|&(f, declares)| {
                let eligible = (1..4)
                    .map(|j| replay.can_ron((a + j) % 4, a, &mjai(f)))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(json!({"face": f, "declares_riichi": declares, "eligible": eligible}))
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        Ok(json!({
            "game_id": game_id,
            "kyoku_id": format!("{game_id}:{kyoku}"),
            "event_id": event_id,
            "split": split.name(),
            "viewer_seat": a,
            "event_sequence": self.events.len(),
            "inclusion_probability": inclusion,
            "selected": {"face": discarded, "declares_riichi": declares},
            "observation": {
                "seats": seats,
                "own_hand": own,
                "current_draw": current_draw,
                "round_wind": self.round_wind,
                "kyoku": self.kyoku,
                "dealer": rel(self.oya, a),
                "actor": 0,
                "phase": if current_draw.is_some() { "AfterDraw" } else { "AfterCall" },
                "honba": self.honba,
                "riichi_sticks": self.sticks,
                "live_wall_remaining": self.live_wall,
                "unseen_dead_wall_slots": 14usize.saturating_sub(self.indicators.len()),
                "dora_indicators": self.indicators,
                "history_complete": true,
                "events": self.events.iter().map(|e| event_json(e, a)).collect::<Vec<_>>(),
                "candidates": keys.iter().map(|&(f, r)| json!({"face": f, "declares_riichi": r}))
                    .collect::<Vec<_>>(),
            },
            "labels": {
                "counts": counts,
                "db_waits": waits,
                "opponent_melds": opp_melds,
                "ron": ron,
                "source": NATIVE_LABEL_SOURCE,
            },
        }))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "match the discard record sampling inputs while selecting the responding seat"
    )]
    fn call_response_decision(
        &self,
        replay: &MjaiReplay,
        game_id: &str,
        kyoku: usize,
        event_id: usize,
        split: GameSplit,
        inclusion: f64,
        viewer: usize,
    ) -> Result<Value, String> {
        let own = replay.concealed_faces(viewer)?;
        if own.len() != 13 - 3 * self.melds[viewer].len() {
            return Err("call-response-own-hand-size".into());
        }
        if self.live_wall != i64::from(replay.drawable()) {
            return Err("live-wall-mismatch".into());
        }
        let seats: Vec<Value> = (0..4)
            .map(|r| {
                let s = (viewer + r) % 4;
                json!({
                    "discards": self.river[s],
                    "melds": self.melds[s].iter().map(|m| meld_json(m, viewer)).collect::<Vec<_>>(),
                    "riichi": self.riichi[s],
                    "concealed_slots": 13 - 3 * self.melds[s].len(),
                    "wind": rel(s, self.oya),
                    "score": self.scores[s],
                })
            })
            .collect();
        let (mut counts, mut waits, mut opp_melds) = (Vec::new(), Vec::new(), Vec::new());
        for j in 1..4 {
            let s = (viewer + j) % 4;
            let c = replay.concealed_types(s)?;
            if usize::from(c.iter().copied().sum::<u8>()) != 13 - 3 * self.melds[s].len() {
                return Err("opponent-hand-size".into());
            }
            if i64::from(replay.score(s)?) != self.scores[s] {
                return Err("score-mismatch".into());
            }
            counts.push(c.to_vec());
            waits.push(replay.shape_waits(s)?.to_vec());
            opp_melds.push(
                self.melds[s]
                    .iter()
                    .map(|m| m.tiles.clone())
                    .collect::<Vec<_>>(),
            );
        }
        Ok(json!({
            "game_id": game_id,
            "kyoku_id": format!("{game_id}:{kyoku}"),
            "event_id": event_id,
            "split": split.name(),
            "viewer_seat": viewer,
            "event_sequence": self.events.len(),
            "inclusion_probability": inclusion,
            "observation": {
                "seats": seats,
                "own_hand": own,
                "current_draw": Value::Null,
                "round_wind": self.round_wind,
                "kyoku": self.kyoku,
                "dealer": rel(self.oya, viewer),
                "actor": Value::Null,
                "phase": "CallResponse",
                "honba": self.honba,
                "riichi_sticks": self.sticks,
                "live_wall_remaining": self.live_wall,
                "unseen_dead_wall_slots": 14usize.saturating_sub(self.indicators.len()),
                "dora_indicators": self.indicators,
                "history_complete": true,
                "events": self.events.iter().map(|e| event_json(e, viewer)).collect::<Vec<_>>(),
                "candidates": [],
            },
            "labels": {
                "counts": counts,
                "db_waits": waits,
                "opponent_melds": opp_melds,
                "ron": [],
                "source": NATIVE_LABEL_SOURCE,
            },
        }))
    }

    fn public(&mut self, e: &Value, kind: &str, replay: &MjaiReplay) -> Result<(), String> {
        match kind {
            "tsumo" => {
                let a = seat_field(e, "actor")?;
                self.live_wall -= 1;
                self.events.push(Public::Draw(a));
                self.prev = Some(Prev::Draw(a, face(str_field(e, "pai")?)?));
            }
            "dahai" => {
                let a = seat_field(e, "actor")?;
                let f = face(str_field(e, "pai")?)?;
                let tsumogiri = e["tsumogiri"].as_bool().ok_or("field:tsumogiri")?;
                let own = replay.concealed_faces(a).map_err(str::to_owned)?;
                if own.len() != 14 - 3 * self.melds[a].len() {
                    return Err("own-hand-size".into());
                }
                if !own.contains(&f) {
                    return Err("discard-or-draw-not-in-hand".into());
                }
                let valid_origin = if tsumogiri {
                    matches!(self.prev, Some(Prev::Draw(pa, drawn)) if pa == a && drawn == f)
                } else {
                    match self.prev {
                        Some(Prev::Call(pa)) if pa == a => self.riichi[a] != "Established",
                        Some(Prev::Draw(pa, drawn)) if pa == a => {
                            if !own.contains(&drawn) {
                                return Err("discard-or-draw-not-in-hand".into());
                            }
                            if self.riichi[a] == "Established" {
                                false
                            } else if drawn == f {
                                own.iter().filter(|&&t| t == f).count() >= 2
                            } else {
                                true
                            }
                        }
                        _ => false,
                    }
                };
                if !valid_origin {
                    return Err("invalid-tsumogiri".into());
                }
                let origin = if tsumogiri { "Draw" } else { "Hand" };
                self.river[a].push(json!({"face": f, "origin": origin, "claimed": false}));
                self.events
                    .push(Public::Discard(a, f, origin, self.pending_riichi[a]));
                if self.pending_riichi[a] && self.riichi[a] == "None" {
                    self.riichi[a] = "Pending";
                }
                self.prev = None;
            }
            "reach" => self.pending_riichi[seat_field(e, "actor")?] = true,
            "reach_accepted" => {
                let a = seat_field(e, "actor")?;
                self.pending_riichi[a] = false;
                self.riichi[a] = "Established";
                self.scores[a] -= 1000;
                self.sticks += 1;
                self.events.push(Public::RiichiEstablished(a));
            }
            "chi" | "pon" | "daiminkan" => {
                let (a, target) = (seat_field(e, "actor")?, seat_field(e, "target")?);
                let called = face(str_field(e, "pai")?)?;
                let consumed = faces(e, "consumed")?;
                let own = replay.concealed_faces(a).map_err(str::to_owned)?;
                if !hand_contains_all(&own, &consumed) {
                    return Err("consumed-not-in-hand".into());
                }
                self.claim(target, called)?;
                let mut tiles = Vec::with_capacity(4);
                tiles.push(called);
                tiles.extend(consumed);
                let kind = match kind {
                    "chi" => "Chi",
                    "pon" => "Pon",
                    _ => "OpenKan",
                };
                let meld = Meld {
                    kind,
                    tiles,
                    source: Some(target),
                    called_index: Some(0),
                };
                self.melds[a].push(meld.clone());
                self.events.push(Public::Meld(a, meld));
                self.prev = (kind != "OpenKan").then_some(Prev::Call(a));
            }
            "ankan" => {
                let a = seat_field(e, "actor")?;
                let consumed = faces(e, "consumed")?;
                let own = replay.concealed_faces(a).map_err(str::to_owned)?;
                if !hand_contains_all(&own, &consumed) {
                    return Err("consumed-not-in-hand".into());
                }
                let meld = Meld {
                    kind: "ClosedKan",
                    tiles: consumed,
                    source: None,
                    called_index: None,
                };
                self.events.push(Public::KanDeclared(a, meld.clone()));
                self.melds[a].push(meld.clone());
                self.events.push(Public::Meld(a, meld));
                self.prev = None;
            }
            "kakan" => {
                let a = seat_field(e, "actor")?;
                let added = face(str_field(e, "pai")?)?;
                let own = replay.concealed_faces(a).map_err(str::to_owned)?;
                if !own.contains(&added) {
                    return Err("kakan-not-in-hand".into());
                }
                let pon = self.melds[a]
                    .iter_mut()
                    .find(|m| {
                        m.kind == "Pon" && m.tiles.iter().all(|&t| kind_of(t) == kind_of(added))
                    })
                    .ok_or("added-kan-without-pon")?;
                let mut tiles = pon.tiles.clone();
                tiles.push(added);
                let declared = Meld {
                    kind: "AddedKan",
                    tiles,
                    source: pon.source,
                    called_index: pon.called_index,
                };
                *pon = declared.clone();
                self.events.push(Public::KanDeclared(a, declared.clone()));
                self.events.push(Public::Meld(a, declared));
                self.prev = None;
            }
            "dora" => {
                let f = face(str_field(e, "dora_marker")?)?;
                self.indicators.push(f);
                self.events.push(Public::Dora(f));
            }
            _ => {}
        }
        Ok(())
    }
}

enum Sampling<'a> {
    Legacy(Option<usize>),
    TrainStages {
        seed: u64,
        per_stage: usize,
        slice: usize,
    },
    TrainStagesMulti {
        seed: u64,
        per_stage: usize,
        slices: &'a [usize],
    },
}

fn stage_samples(
    game_id: &str,
    kyoku: usize,
    events: &[Value],
    discards: &[usize],
    seed: u64,
) -> Result<[Option<(usize, usize)>; 3], String> {
    let mut ordinal = [0usize; 4];
    let mut pools = [Vec::new(), Vec::new(), Vec::new()];
    for &i in discards {
        let seat = seat_field(&events[i], "actor")?;
        let stage = (ordinal[seat] / 6).min(2);
        ordinal[seat] += 1;
        pools[stage].push(i);
    }
    Ok(std::array::from_fn(|stage| {
        let pool = &pools[stage];
        if pool.is_empty() {
            return None;
        }
        let n = pool.len() as u64;
        let threshold = n.wrapping_neg() % n;
        let draw = sample_uniform_hash(threshold, |attempt| {
            format!("mjai-stage-v1:{seed}:{game_id}:{kyoku}:{stage}:{attempt}")
        });
        Some((pool[(draw % n) as usize], pool.len()))
    }))
}

fn stage_samples_k_slice(
    game_id: &str,
    kyoku: usize,
    events: &[Value],
    discards: &[usize],
    seed: u64,
    per_stage: usize,
    slice: usize,
) -> Result<Vec<(usize, usize, usize)>, String> {
    if per_stage == 0 {
        return Err("stage-per-band-must-be-positive".into());
    }
    if per_stage == 1 && slice == 0 {
        let mut selected = stage_samples(game_id, kyoku, events, discards, seed)?
            .into_iter()
            .flatten()
            .map(|(event, n)| (event, 1usize, n))
            .collect::<Vec<_>>();
        selected.sort_unstable_by_key(|&(event, _, _)| event);
        return Ok(selected);
    }
    let start = slice
        .checked_mul(per_stage)
        .ok_or_else(|| "stage-slice-overflow".to_owned())?;
    let mut ordinal = [0usize; 4];
    let mut pools = [Vec::new(), Vec::new(), Vec::new()];
    for &i in discards {
        let seat = seat_field(&events[i], "actor")?;
        let stage = (ordinal[seat] / 6).min(2);
        ordinal[seat] += 1;
        pools[stage].push(i);
    }
    let mut selected = Vec::with_capacity(per_stage.min(discards.len()).saturating_mul(3));
    for (stage, mut pool) in pools.into_iter().enumerate() {
        let n = pool.len();
        if n == 0 {
            continue;
        }
        let k = per_stage.min(n);
        if k < n {
            let shuffle_steps = if start.saturating_add(k) <= n {
                (start + k).min(n - 1)
            } else {
                n - 1
            };
            for step in 0..shuffle_steps {
                let rem = (n - step) as u64;
                let threshold = rem.wrapping_neg() % rem;
                let draw = sample_uniform_hash(threshold, |attempt| {
                    format!("mjai-stage-v2:{seed}:{game_id}:{kyoku}:{stage}:{step}:{attempt}")
                });
                let pick = step + (draw % rem) as usize;
                pool.swap(step, pick);
            }
            for j in 0..k {
                selected.push((pool[(start + j) % n], k, n));
            }
        } else {
            for event in pool {
                selected.push((event, k, n));
            }
        }
    }
    selected.sort_unstable_by_key(|&(event, _, _)| event);
    Ok(selected)
}

fn stage_samples_k_slices(
    game_id: &str,
    kyoku: usize,
    events: &[Value],
    discards: &[usize],
    seed: u64,
    per_stage: usize,
    slices: &[usize],
) -> Result<Vec<(usize, usize, usize, u64)>, String> {
    if per_stage == 0 {
        return Err("stage-per-band-must-be-positive".into());
    }
    if slices.is_empty() || slices.len() > 64 {
        return Err("stage-slices-must-have-1-to-64-entries".into());
    }
    for (i, &s) in slices.iter().enumerate() {
        if slices[..i].contains(&s) {
            return Err("duplicate-stage-slice".into());
        }
    }
    let starts: Vec<usize> = slices
        .iter()
        .map(|&s| {
            s.checked_mul(per_stage)
                .ok_or_else(|| "stage-slice-overflow".to_owned())
        })
        .collect::<Result<_, _>>()?;

    let v1_slice0 = if per_stage == 1 && slices.contains(&0) {
        Some(stage_samples(game_id, kyoku, events, discards, seed)?)
    } else {
        None
    };

    let mut ordinal = [0usize; 4];
    let mut pools = [Vec::new(), Vec::new(), Vec::new()];
    for &i in discards {
        let seat = seat_field(&events[i], "actor")?;
        let stage = (ordinal[seat] / 6).min(2);
        ordinal[seat] += 1;
        pools[stage].push(i);
    }
    let all_mask = u64::MAX >> (64 - slices.len());
    let mut selected = Vec::with_capacity(
        per_stage
            .min(discards.len())
            .saturating_mul(3)
            .saturating_mul(slices.len())
            .min(discards.len()),
    );
    for (stage, mut pool) in pools.into_iter().enumerate() {
        let n = pool.len();
        if n == 0 {
            continue;
        }
        let k = per_stage.min(n);
        if k == n {
            for event in pool {
                selected.push((event, k, n, all_mask));
            }
            continue;
        }
        let mut shuffle_steps = 0usize;
        for (pos, &start) in starts.iter().enumerate() {
            if per_stage == 1 && slices[pos] == 0 {
                continue;
            }
            let needed = if start.saturating_add(k) <= n {
                (start + k).min(n - 1)
            } else {
                n - 1
            };
            shuffle_steps = shuffle_steps.max(needed);
        }
        for step in 0..shuffle_steps {
            let rem = (n - step) as u64;
            let threshold = rem.wrapping_neg() % rem;
            let draw = sample_uniform_hash(threshold, |attempt| {
                format!("mjai-stage-v2:{seed}:{game_id}:{kyoku}:{stage}:{step}:{attempt}")
            });
            let pick = step + (draw % rem) as usize;
            pool.swap(step, pick);
        }
        let mut by_event: BTreeMap<usize, u64> = BTreeMap::new();
        for (pos, &start) in starts.iter().enumerate() {
            let bit = 1u64 << pos;
            if per_stage == 1 && slices[pos] == 0 {
                if let Some(Some((event, _))) = v1_slice0.as_ref().map(|arr| arr[stage]) {
                    *by_event.entry(event).or_default() |= bit;
                }
            } else {
                for j in 0..k {
                    *by_event.entry(pool[(start + j) % n]).or_default() |= bit;
                }
            }
        }
        for (event, mask) in by_event {
            selected.push((event, k, n, mask));
        }
    }
    selected.sort_unstable_by_key(|&(event, _, _, _)| event);
    Ok(selected)
}

pub fn export_game(
    game_id: &str,
    events: &[Value],
    split: GameSplit,
    per_kyoku: Option<usize>,
    stats: &mut Stats,
) -> Vec<Value> {
    export_game_inner(
        game_id,
        events,
        split,
        Sampling::Legacy(per_kyoku),
        stats,
        None,
    )
}

pub fn export_game_reader_v2(
    game_id: &str,
    events: &[Value],
    split: GameSplit,
    per_kyoku: Option<usize>,
    stats: &mut Stats,
    rejected: &mut Vec<KyokuRejection>,
) -> Vec<Value> {
    export_game_inner(
        game_id,
        events,
        split,
        Sampling::Legacy(per_kyoku),
        stats,
        Some(rejected),
    )
}

pub fn export_game_reader_v2_staged_train(
    game_id: &str,
    events: &[Value],
    seed: u64,
    stats: &mut Stats,
    rejected: &mut Vec<KyokuRejection>,
) -> Vec<Value> {
    export_game_reader_v2_staged_train_k(game_id, events, seed, 1, stats, rejected)
}

pub fn export_game_reader_v2_staged_train_k(
    game_id: &str,
    events: &[Value],
    seed: u64,
    per_stage: usize,
    stats: &mut Stats,
    rejected: &mut Vec<KyokuRejection>,
) -> Vec<Value> {
    export_game_reader_v2_staged_train_k_slice(game_id, events, seed, per_stage, 0, stats, rejected)
}

pub fn export_game_reader_v2_staged_train_k_slice(
    game_id: &str,
    events: &[Value],
    seed: u64,
    per_stage: usize,
    slice: usize,
    stats: &mut Stats,
    rejected: &mut Vec<KyokuRejection>,
) -> Vec<Value> {
    assert!(per_stage >= 1, "per_stage must be at least 1");
    export_game_inner(
        game_id,
        events,
        GameSplit::Train,
        Sampling::TrainStages {
            seed,
            per_stage,
            slice,
        },
        stats,
        Some(rejected),
    )
}

pub fn export_game_reader_v2_staged_train_k_slices(
    game_id: &str,
    events: &[Value],
    seed: u64,
    per_stage: usize,
    slices: &[usize],
    stats: &mut Stats,
    rejected: &mut Vec<KyokuRejection>,
) -> Vec<(Value, u64)> {
    export_game_reader_v3_staged_train_k_slices(
        game_id, events, seed, per_stage, slices, 0, stats, rejected,
    )
}

pub fn export_game_reader_v3(
    game_id: &str,
    events: &[Value],
    split: GameSplit,
    per_kyoku: Option<usize>,
    call_response_per_kyoku: usize,
    stats: &mut Stats,
    rejected: &mut Vec<KyokuRejection>,
) -> Vec<Value> {
    export_game_inner_masked(
        game_id,
        events,
        split,
        Sampling::Legacy(per_kyoku),
        call_response_per_kyoku,
        stats,
        Some(rejected),
    )
    .into_iter()
    .map(|(record, _)| record)
    .collect()
}

#[expect(
    clippy::too_many_arguments,
    reason = "retain the public single-slice reader API with separate statistics and rejection sinks"
)]
pub fn export_game_reader_v3_staged_train_k_slice(
    game_id: &str,
    events: &[Value],
    seed: u64,
    per_stage: usize,
    slice: usize,
    call_response_per_kyoku: usize,
    stats: &mut Stats,
    rejected: &mut Vec<KyokuRejection>,
) -> Vec<Value> {
    assert!(per_stage >= 1, "per_stage must be at least 1");
    export_game_inner_masked(
        game_id,
        events,
        GameSplit::Train,
        Sampling::TrainStages {
            seed,
            per_stage,
            slice,
        },
        call_response_per_kyoku,
        stats,
        Some(rejected),
    )
    .into_iter()
    .map(|(record, _)| record)
    .collect()
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirror the single-slice reader API while sampling multiple slices in one pass"
)]
pub fn export_game_reader_v3_staged_train_k_slices(
    game_id: &str,
    events: &[Value],
    seed: u64,
    per_stage: usize,
    slices: &[usize],
    call_response_per_kyoku: usize,
    stats: &mut Stats,
    rejected: &mut Vec<KyokuRejection>,
) -> Vec<(Value, u64)> {
    assert!(per_stage >= 1, "per_stage must be at least 1");
    assert!(
        !slices.is_empty() && slices.len() <= 64,
        "slices must contain 1..=64 entries"
    );
    export_game_inner_masked(
        game_id,
        events,
        GameSplit::Train,
        Sampling::TrainStagesMulti {
            seed,
            per_stage,
            slices,
        },
        call_response_per_kyoku,
        stats,
        Some(rejected),
    )
}

/// Compact per-decision style payload for upgrading existing `CompactV4` train slices.
#[derive(Clone, Copy, Debug)]
pub struct StyleSample {
    pub kyoku_idx: u16,
    pub round_info_low6: u8,
    pub honba_clamped: u8,
    pub is_call_response: u8,
    pub slice_mask: u64,
    pub completed_hands: u8,
    pub live_bytes: [u8; 126],
    pub prior_bytes: [u8; 126],
}

#[inline]
fn pack_style_bytes_126(tallies: &[crate::style_tally::StyleTally; 3]) -> [u8; 126] {
    let mut out = [0u8; 126];
    for (oi, t) in tallies.iter().enumerate() {
        let act = crate::style_tally::pack_opp_hist_active21(&crate::style_tally::opp_hist_row(t));
        for (k, &fv) in act.iter().enumerate() {
            let off = (oi * 21 + k) * 2;
            out[off..off + 2].copy_from_slice(&crate::dtb4::f32_to_f16_bits(fv).to_le_bytes());
        }
    }
    out
}

/// Style-only replay for multi-slice train exports: uses the exact same
/// `stage_samples_k_slices`, `call_response_samples`, `MjaiReplay`/`Kyoku` validation,
/// and `StyleTallyTracker` causal boundaries as `export_game_reader_v3_staged_train_k_slices`,
/// skipping `reader_teacher`.
pub fn export_game_style_only_staged_train_k_slices(
    game_id: &str,
    events: &[Value],
    seed: u64,
    per_stage: usize,
    slices: &[usize],
    call_response_per_kyoku: usize,
) -> Result<Vec<StyleSample>, String> {
    if per_stage < 1 {
        return Err("per_stage must be at least 1".into());
    }
    if slices.is_empty() || slices.len() > 64 {
        return Err("slices must contain 1..=64 entries".into());
    }
    let winds = ["E", "S", "W", "N"];
    let mut out = Vec::new();
    let mut replay = MjaiReplay::new();
    let mut style_tracker = StyleTallyTracker::new();
    let starts: Vec<usize> = (0..events.len())
        .filter(|&i| events[i]["type"] == "start_kyoku")
        .collect();

    for (kyoku, &begin) in starts.iter().enumerate() {
        let end = starts.get(kyoku + 1).copied().unwrap_or(events.len());
        let discards: Vec<usize> = (begin..end)
            .filter(|&i| events[i]["type"] == "dahai")
            .collect();
        let mut kyoku_style = style_tracker.clone();
        let mut kyoku_samples = Vec::new();
        let walked = (|| -> Result<(), String> {
            let start_ev = &events[begin];
            let round_wind = winds
                .iter()
                .position(|w| start_ev["bakaze"] == *w)
                .ok_or("field:bakaze")?
                .min(3) as u8;
            let kyoku_num = start_ev["kyoku"]
                .as_u64()
                .filter(|&k| (1..=4).contains(&k))
                .ok_or("field:kyoku")? as u8;
            let oya = seat_field(start_ev, "oya")?;
            let honba_clamped = start_ev["honba"].as_u64().ok_or("field:honba")?.min(10) as u8;

            let call_keep = call_response_samples(
                game_id,
                kyoku,
                events,
                begin,
                &discards,
                end,
                seed,
                call_response_per_kyoku,
                slices,
            )?;
            let keep: BTreeMap<usize, u64> =
                stage_samples_k_slices(game_id, kyoku, events, &discards, seed, per_stage, slices)?
                    .into_iter()
                    .map(|(i, _, _, mask)| (i, mask))
                    .collect();

            let snap = |st: &StyleTallyTracker, viewer: usize| match (
                st.opp_tallies(viewer),
                st.opp_prior_tallies(viewer),
                st.completed_hands(),
            ) {
                (Some(live), Some(prior), Some(ch)) => (
                    ch,
                    pack_style_bytes_126(&live),
                    pack_style_bytes_126(&prior),
                ),
                _ => (255u8, [0u8; 126], [0u8; 126]),
            };

            let mut state = Kyoku::start(start_ev)?;
            for (i, e) in events.iter().enumerate().take(end).skip(begin) {
                let kind = e["type"].as_str().unwrap_or("");
                if kind == "dahai" {
                    for ev in events[i + 1..end]
                        .iter()
                        .take_while(|event| event["type"] == "hora" || event["type"] == "dora")
                    {
                        if ev["type"] != "hora" {
                            continue;
                        }
                        let actor = seat_field(e, "actor")?;
                        let winner = seat_field(ev, "actor")?;
                        if seat_field(ev, "target")? != actor
                            || winner == actor
                            || !replay.can_ron(winner, actor, str_field(e, "pai")?)?
                        {
                            return Err("recorded-ron-not-eligible".into());
                        }
                    }
                }
                if let Some(&mask) = keep.get(&i) {
                    let a = seat_field(e, "actor")?;
                    let f = face(str_field(e, "pai")?)?;
                    let _ =
                        state.decision(&replay, game_id, kyoku, i, GameSplit::Train, 1.0, a, f)?;
                    let _ = state.reader_context(&replay, a, i)?;
                    let dealer_rel = ((oya + 4 - a) % 4) as u8;
                    let ri_low6 = round_wind | ((kyoku_num - 1) << 2) | (dealer_rel << 4);
                    let (completed_hands, live_bytes, prior_bytes) = snap(&kyoku_style, a);
                    kyoku_samples.push(StyleSample {
                        kyoku_idx: kyoku as u16,
                        round_info_low6: ri_low6,
                        honba_clamped,
                        is_call_response: 0,
                        slice_mask: mask,
                        completed_hands,
                        live_bytes,
                        prior_bytes,
                    });
                }
                state.public(e, kind, &replay)?;
                rep(replay.apply(e))?;
                kyoku_style.observe_mjai(e).map_err(|err| err.to_string())?;
                if let Some(call_entries) = call_keep.get(&i) {
                    for &(viewer, _, mask) in call_entries {
                        let _ = state.call_response_decision(
                            &replay,
                            game_id,
                            kyoku,
                            i,
                            GameSplit::Train,
                            1.0,
                            viewer,
                        )?;
                        let _ = state.reader_context(&replay, viewer, i + 1)?;
                        let dealer_rel = ((oya + 4 - viewer) % 4) as u8;
                        let ri_low6 = round_wind | ((kyoku_num - 1) << 2) | (dealer_rel << 4);
                        let (completed_hands, live_bytes, prior_bytes) = snap(&kyoku_style, viewer);
                        kyoku_samples.push(StyleSample {
                            kyoku_idx: kyoku as u16,
                            round_info_low6: ri_low6,
                            honba_clamped,
                            is_call_response: 1,
                            slice_mask: mask,
                            completed_hands,
                            live_bytes,
                            prior_bytes,
                        });
                    }
                }
            }
            Ok(())
        })();

        match walked {
            Ok(()) => {
                style_tracker = kyoku_style;
                out.extend(kyoku_samples);
            }
            Err(_) => {
                style_tracker.invalidate();
                replay = MjaiReplay::new();
            }
        }
    }
    Ok(out)
}

pub fn discard_stage_bands(events: &[Value]) -> Result<Vec<Option<usize>>, String> {
    let mut bands = vec![None; events.len()];
    let mut ordinal = [0usize; 4];
    for (i, event) in events.iter().enumerate() {
        match event["type"].as_str() {
            Some("start_kyoku") => ordinal = [0usize; 4],
            Some("dahai") => {
                let seat = seat_field(event, "actor")?;
                let stage = (ordinal[seat] / 6).min(2);
                ordinal[seat] += 1;
                bands[i] = Some(stage);
            }
            _ => {}
        }
    }
    Ok(bands)
}

fn export_game_inner(
    game_id: &str,
    events: &[Value],
    split: GameSplit,
    sampling: Sampling<'_>,
    stats: &mut Stats,
    rejected: Option<&mut Vec<KyokuRejection>>,
) -> Vec<Value> {
    export_game_inner_masked(game_id, events, split, sampling, 0, stats, rejected)
        .into_iter()
        .map(|(record, _)| record)
        .collect()
}

type CallResponseSample = (usize, f64, u64);
type CallResponseSampleMap = BTreeMap<usize, Vec<CallResponseSample>>;

#[expect(
    clippy::too_many_arguments,
    reason = "reuse indexed discard ranges across independently seeded response samples"
)]
fn call_response_samples(
    game_id: &str,
    kyoku: usize,
    events: &[Value],
    begin: usize,
    discards: &[usize],
    end: usize,
    seed: u64,
    per_kyoku: usize,
    slices: &[usize],
) -> Result<CallResponseSampleMap, String> {
    if per_kyoku == 0 {
        return Ok(BTreeMap::new());
    }
    let mut riichi_pool = Vec::new();
    let mut normal_pool = Vec::new();
    let mut pending = [false; 4];
    let mut prev_pos = begin;
    for &i in discards {
        for ev in &events[prev_pos.min(i)..i] {
            if ev["type"] == "reach" {
                if let Ok(a) = seat_field(ev, "actor") {
                    pending[a] = true;
                }
            } else if ev["type"] == "reach_accepted"
                && let Ok(a) = seat_field(ev, "actor")
            {
                pending[a] = false;
            }
        }
        prev_pos = i;
        let actor = seat_field(&events[i], "actor")?;
        let is_riichi_decl = pending[actor];
        pending[actor] = false;
        let _ = end;
        if is_riichi_decl {
            riichi_pool.push((i, actor));
        } else {
            normal_pool.push((i, actor));
        }
    }
    let mut out: CallResponseSampleMap = BTreeMap::new();
    let mut by_key: BTreeMap<(usize, usize), (f64, u64)> = BTreeMap::new();
    for (pos, &slice) in slices.iter().enumerate() {
        let bit = 1u64 << pos;
        let mut chosen = Vec::new();
        let mut rem = per_kyoku;
        if !riichi_pool.is_empty() && rem > 0 {
            let mut rp = riichi_pool.clone();
            rp.sort_by_key(|&(idx, _)| {
                hash64(&format!(
                    "mjai-call-r:{seed}:{game_id}:{kyoku}:{slice}:{idx}"
                ))
            });
            let k = rem.min(rp.len());
            for &(idx, actor) in &rp[..k] {
                let offset = 1
                    + (hash64(&format!(
                        "mjai-call-v:{seed}:{game_id}:{kyoku}:{slice}:{idx}"
                    )) % 3) as usize;
                chosen.push((idx, (actor + offset) % 4, 1.0));
            }
            rem -= k;
        }
        if !normal_pool.is_empty() && rem > 0 {
            let mut np = normal_pool.clone();
            np.sort_by_key(|&(idx, _)| {
                hash64(&format!(
                    "mjai-call-n:{seed}:{game_id}:{kyoku}:{slice}:{idx}"
                ))
            });
            let k = rem.min(np.len());
            for &(idx, actor) in &np[..k] {
                let offset = 1
                    + (hash64(&format!(
                        "mjai-call-v:{seed}:{game_id}:{kyoku}:{slice}:{idx}"
                    )) % 3) as usize;
                chosen.push((idx, (actor + offset) % 4, 1.0));
            }
        }
        for (idx, viewer, inc) in chosen {
            by_key
                .entry((idx, viewer))
                .and_modify(|(_, m)| *m |= bit)
                .or_insert((inc, bit));
        }
    }
    for ((idx, viewer), (inc, mask)) in by_key {
        out.entry(idx).or_default().push((viewer, inc, mask));
    }
    Ok(out)
}

fn attach_style_snapshot(obs: &mut Value, style: &StyleTallyTracker, viewer: usize) {
    if let (Some(live), Some(prior), Some(completed)) = (
        style.opp_tallies(viewer),
        style.opp_prior_tallies(viewer),
        style.completed_hands(),
    ) {
        obs["opp_tallies"] = json!(live);
        obs["opp_prior_tallies"] = json!(prior);
        obs["completed_hands"] = json!(completed);
    }
}

fn export_game_inner_masked(
    game_id: &str,
    events: &[Value],
    split: GameSplit,
    sampling: Sampling<'_>,
    call_response_per_kyoku: usize,
    stats: &mut Stats,
    mut rejected: Option<&mut Vec<KyokuRejection>>,
) -> Vec<(Value, u64)> {
    let mut out = Vec::new();
    let mut replay = MjaiReplay::new();
    let mut style_tracker = StyleTallyTracker::new();
    let starts: Vec<usize> = (0..events.len())
        .filter(|&i| events[i]["type"] == "start_kyoku")
        .collect();
    for (kyoku, &begin) in starts.iter().enumerate() {
        let end = starts.get(kyoku + 1).copied().unwrap_or(events.len());
        let discards: Vec<usize> = (begin..end)
            .filter(|&i| events[i]["type"] == "dahai")
            .collect();
        let mut records: Vec<(Value, u64)> = Vec::new();
        let mut event_id = begin;
        let mut kyoku_style = style_tracker.clone();
        let walked = (|| -> Result<(), String> {
            let single_slice: [usize; 1];
            let (call_seed, call_slices): (u64, &[usize]) = match sampling {
                Sampling::TrainStages { seed, slice, .. } => {
                    single_slice = [slice];
                    (seed, &single_slice)
                }
                Sampling::TrainStagesMulti { seed, slices, .. } => (seed, slices),
                Sampling::Legacy(_) => (42, &[0usize]),
            };
            let call_keep = call_response_samples(
                game_id,
                kyoku,
                events,
                begin,
                &discards,
                end,
                call_seed,
                call_response_per_kyoku,
                call_slices,
            )?;
            let keep: BTreeMap<usize, (f64, u64)> = match sampling {
                Sampling::Legacy(per_kyoku) => {
                    let mut ranked = discards.clone();
                    if let Some(k) =
                        per_kyoku.filter(|&k| split == GameSplit::Train && k < ranked.len())
                    {
                        ranked.sort_by_key(|i| hash64(&format!("{game_id}:{kyoku}:{i}")));
                        ranked.truncate(k);
                    }
                    let inclusion = ranked.len() as f64 / discards.len().max(1) as f64;
                    ranked.into_iter().map(|i| (i, (inclusion, 1u64))).collect()
                }
                Sampling::TrainStages {
                    seed,
                    per_stage,
                    slice,
                } => stage_samples_k_slice(
                    game_id, kyoku, events, &discards, seed, per_stage, slice,
                )?
                .into_iter()
                .map(|(i, k, n)| (i, (k as f64 / n as f64, 1u64)))
                .collect(),
                Sampling::TrainStagesMulti {
                    seed,
                    per_stage,
                    slices,
                } => stage_samples_k_slices(
                    game_id, kyoku, events, &discards, seed, per_stage, slices,
                )?
                .into_iter()
                .map(|(i, k, n, mask)| (i, (k as f64 / n as f64, mask)))
                .collect(),
            };
            let mut state = Kyoku::start(&events[begin])?;
            for i in begin..end {
                event_id = i;
                let e = &events[i];
                let kind = e["type"].as_str().unwrap_or("");
                if rejected.is_some() && kind == "dahai" {
                    for (offset, ev) in events[i + 1..end]
                        .iter()
                        .take_while(|event| event["type"] == "hora" || event["type"] == "dora")
                        .enumerate()
                    {
                        if ev["type"] != "hora" {
                            continue;
                        }
                        event_id = i + 1 + offset;
                        let actor = seat_field(e, "actor")?;
                        let winner = seat_field(ev, "actor")?;
                        if seat_field(ev, "target")? != actor
                            || winner == actor
                            || !replay.can_ron(winner, actor, str_field(e, "pai")?)?
                        {
                            return Err("recorded-ron-not-eligible".into());
                        }
                    }
                    event_id = i;
                }
                if let Some(&(inclusion, mask)) = keep.get(&i) {
                    let a = seat_field(e, "actor")?;
                    let f = face(str_field(e, "pai")?)?;
                    let mut record =
                        state.decision(&replay, game_id, kyoku, i, split, inclusion, a, f)?;
                    attach_style_snapshot(&mut record["observation"], &kyoku_style, a);
                    if rejected.is_some() {
                        record["labels"]["reader_context"] = state.reader_context(&replay, a, i)?;
                    }
                    records.push((record, mask));
                }
                state.public(e, kind, &replay)?;
                rep(replay.apply(e))?;
                kyoku_style.observe_mjai(e).map_err(|err| err.to_string())?;
                if let Some(call_entries) = call_keep.get(&i) {
                    for &(viewer, inclusion, mask) in call_entries {
                        let mut record = state.call_response_decision(
                            &replay, game_id, kyoku, i, split, inclusion, viewer,
                        )?;
                        attach_style_snapshot(&mut record["observation"], &kyoku_style, viewer);
                        if rejected.is_some() {
                            record["labels"]["reader_context"] =
                                state.reader_context(&replay, viewer, i + 1)?;
                        }
                        records.push((record, mask));
                    }
                }
            }
            Ok(())
        })();
        match walked {
            Ok(()) => {
                style_tracker = kyoku_style;
                for i in begin + 1..end {
                    let e = &events[i];
                    if e["type"] != "hora" || e["actor"] == e["target"] {
                        continue;
                    }
                    let mut prev_idx = i - 1;
                    while prev_idx > begin
                        && (events[prev_idx]["type"] == "hora"
                            || events[prev_idx]["type"] == "dora")
                    {
                        prev_idx -= 1;
                    }
                    if events[prev_idx]["type"] != "dahai" {
                        continue;
                    }
                    let (Ok(winner), Ok(loser)) = (seat_field(e, "actor"), seat_field(e, "target"))
                    else {
                        continue;
                    };
                    let Some((r, _)) = records.iter().find(|(r, _)| {
                        r["event_id"] == json!(prev_idx)
                            && r["observation"]["phase"] != "CallResponse"
                    }) else {
                        continue;
                    };
                    let selected = &r["selected"];
                    let eligible = r["labels"]["ron"]
                        .as_array()
                        .and_then(|c| {
                            c.iter().find(|c| {
                                c["face"] == selected["face"]
                                    && c["declares_riichi"] == selected["declares_riichi"]
                            })
                        })
                        .map(|c| c["eligible"][rel(winner, loser) - 1] == true);
                    let tag = if eligible == Some(true) {
                        "audit:ron-labelled-eligible"
                    } else {
                        "audit:ron-NOT-eligible"
                    };
                    *stats.entry(tag.into()).or_default() += 1;
                }
                *stats.entry("kyoku".into()).or_default() += 1;
                *stats
                    .entry(format!("records:{}", split.name()))
                    .or_default() += records.len();
                out.extend(records);
            }
            Err(reason) => {
                style_tracker.invalidate();
                *stats.entry(format!("skip-kyoku:{reason}")).or_default() += 1;
                if let Some(audit) = rejected.as_mut() {
                    audit.push(KyokuRejection {
                        game_id: game_id.to_owned(),
                        kyoku_id: format!("{game_id}:{kyoku}"),
                        event_id,
                        reason,
                    });
                }
                replay = MjaiReplay::new();
            }
        }
    }
    out
}
