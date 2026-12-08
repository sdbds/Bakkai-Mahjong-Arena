mod candidates;
mod native;
pub mod score;
mod state;
pub mod wall;

use candidates::Catalog;
use native::{Choice, Frame, Meld, Tile, faces};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};

const CONTRACT: &str = "bakkai.rules-view.1";

pub struct Sources {
    ids: Box<dyn FnMut() -> String + Send>,
    dice: Box<dyn FnMut() -> u8 + Send>,
    used: HashSet<String>,
    opening_dice: Option<std::array::IntoIter<u8, 4>>,
    opening_reserved: bool,
}
impl Sources {
    pub fn new(
        ids: impl FnMut() -> String + Send + 'static,
        dice: impl FnMut() -> u8 + Send + 'static,
    ) -> Self {
        Self {
            ids: Box::new(ids),
            dice: Box::new(dice),
            used: HashSet::new(),
            opening_dice: None,
            opening_reserved: false,
        }
    }
    pub fn fresh_id(&mut self) -> Result<String, &'static str> {
        let id = (self.ids)();
        if !valid_id(&id) || !self.used.insert(id.clone()) {
            return Err("invalid or colliding projection ID");
        }
        Ok(id)
    }
    pub fn roll_die(&mut self) -> Result<u8, &'static str> {
        let die = self
            .opening_dice
            .as_mut()
            .and_then(Iterator::next)
            .unwrap_or_else(|| (self.dice)());
        if !(1..=6).contains(&die) {
            return Err("invalid die");
        }
        Ok(die)
    }
    pub fn reserve_opening_dice(&mut self) -> Result<[u8; 4], &'static str> {
        if self.opening_reserved {
            return Err("opening dice already reserved");
        }
        self.opening_reserved = true;
        let dice = [
            self.roll_die()?,
            self.roll_die()?,
            self.roll_die()?,
            self.roll_die()?,
        ];
        self.opening_dice = Some(dice.into_iter());
        Ok(dice)
    }
}
pub fn valid_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    bytes.len() == 36
        && bytes[14] == b'4'
        && b"89ab".contains(&bytes[19])
        && bytes.iter().enumerate().all(|(i, b)| {
            if [8, 13, 18, 23].contains(&i) {
                *b == b'-'
            } else {
                b.is_ascii_digit() || (b'a'..=b'f').contains(b)
            }
        })
}
pub fn valid_selection(value: &Value) -> bool {
    value.as_object().is_some_and(|obj| {
        obj.len() == 2
            && ["decisionId", "actionId"]
                .iter()
                .all(|key| obj.get(*key).and_then(Value::as_str).is_some_and(valid_id))
    })
}
pub fn validate_engine_frame(
    value: &Value,
    mode: crate::profiles::Mode,
) -> Result<(), &'static str> {
    Frame::parse(value, mode.as_str(), mode.seat_count()).map(|_| ())
}
pub(super) fn rotate<T>(mut values: Vec<T>, initial: usize) -> Vec<T> {
    values.rotate_right(initial);
    values
}

#[derive(Debug)]
pub struct Batch {
    pub stages: Vec<Vec<Value>>,
    pub updates: Vec<Option<Value>>,
    pub reviews: BTreeMap<String, Value>,
    pub recording: Vec<Value>,
}
impl Batch {
    pub fn for_seat(&self, seat: usize) -> Result<Option<&Value>, &'static str> {
        self.updates
            .get(seat)
            .map(Option::as_ref)
            .ok_or("invalid recipient seat")
    }
    pub fn stages_for_seat(&self, seat: usize) -> Result<&[Value], &'static str> {
        self.stages
            .get(seat)
            .map(Vec::as_slice)
            .ok_or("invalid recipient seat")
    }
    pub fn review_for(&self, hand_id: &str) -> Option<&Value> {
        self.reviews.get(hand_id)
    }
}
struct PublicEvent {
    audience: Option<usize>,
    event: Value,
}
fn emit(
    events: &mut Vec<PublicEvent>,
    sources: &mut Sources,
    hand_id: &Value,
    kind: &str,
    data: Value,
    audience: Option<usize>,
) -> Result<(), &'static str> {
    events.push(PublicEvent { audience, event: json!({"contractVersion":CONTRACT,"eventId":sources.fresh_id()?,"handId":hand_id,"type":kind,"data":data}) });
    Ok(())
}

type WaitsCacheEntry = (String, Vec<Tile>, usize, Vec<u8>);

pub struct Projector {
    mode: String,
    profile: String,
    n: usize,
    initial: usize,
    seat_dice: [u8; 2],
    key: Option<String>,
    hand: Value,
    ids: HashMap<String, String>,
    index: i64,
    base: Value,
    pending_kita: Value,
    pending_kan: Value,
    added: HashMap<String, Tile>,
    ippatsu: Vec<bool>,
    missed_doujun: Vec<bool>,
    missed_riichi: Vec<bool>,
    pending_dahai: Option<(usize, Tile)>,
    first_cycle: bool,
    waits_cache: Vec<Option<WaitsCacheEntry>>,
    hint_cache: Vec<
        Option<(
            crate::tenpai_hint::TenpaiHintInput,
            Option<crate::tenpai_hint::TenpaiHint>,
        )>,
    >,
    catalogs: Vec<Catalog>,
    raw_views: Vec<Value>,
    views: Vec<Value>,
    faulted: bool,
    ended: bool,
    recording: bool,
}
impl Projector {
    pub fn new(mode: &str, sources: &mut Sources) -> Result<Self, &'static str> {
        let n = match mode {
            "yonma" => 4,
            "sanma" => 3,
            _ => return Err("unsupported rules profile"),
        };
        let seat_dice = [sources.roll_die()?, sources.roll_die()?];
        Ok(Self {
            mode: mode.to_owned(),
            profile: format!("bakkai.riichienv.{mode}.1"),
            n,
            initial: (seat_dice[0] as usize + seat_dice[1] as usize - 1) % n,
            seat_dice,
            key: None,
            hand: Value::Null,
            ids: HashMap::new(),
            index: -1,
            base: Value::Null,
            pending_kita: Value::Null,
            pending_kan: Value::Null,
            added: HashMap::new(),
            ippatsu: vec![false; n],
            missed_doujun: vec![false; n],
            missed_riichi: vec![false; n],
            pending_dahai: None,
            first_cycle: true,
            waits_cache: vec![None; n],
            hint_cache: vec![None; n],
            catalogs: (0..n).map(|_| Catalog::default()).collect(),
            raw_views: vec![Value::Null; n],
            views: vec![Value::Null; n],
            faulted: false,
            ended: false,
            recording: false,
        })
    }
    pub fn new_recording(mode: &str, sources: &mut Sources) -> Result<Self, &'static str> {
        let mut projector = Self::new(mode, sources)?;
        projector.recording = true;
        Ok(projector)
    }
    pub fn initial_dealer(&self) -> usize {
        self.initial
    }
    pub fn seat_dice(&self) -> [u8; 2] {
        self.seat_dice
    }
    pub fn view_for(&self, seat: usize) -> Result<&Value, &'static str> {
        if seat >= self.n {
            return Err("invalid-seat");
        }
        if self.faulted || self.views[seat].is_null() {
            return Err("unavailable");
        }
        Ok(&self.views[seat])
    }
    pub fn resolve(&self, seat: usize, selection: &Value) -> Result<Value, &'static str> {
        if self.faulted || self.ended || self.key.is_none() {
            return Err("unavailable");
        }
        if seat >= self.n {
            return Err("invalid-seat");
        }
        if !valid_selection(selection) {
            return Err("invalid-command");
        }
        self.catalogs[(seat + self.n - self.initial) % self.n].resolve(selection)
    }
    pub fn publish(
        &mut self,
        frames: &[Value],
        menus: &[Value],
        sources: &mut Sources,
    ) -> Result<Batch, &'static str> {
        if self.faulted {
            return Err("unavailable");
        }
        let result = self.publish_inner(frames, menus, sources);
        if result.is_err() {
            self.faulted = true;
            self.raw_views.fill(Value::Null);
            self.views.fill(Value::Null);
            self.catalogs.clear();
        }
        result
    }
    fn publish_inner(
        &mut self,
        frames: &[Value],
        menus: &[Value],
        sources: &mut Sources,
    ) -> Result<Batch, &'static str> {
        if frames.is_empty() || menus.len() != self.n {
            return Err("invalid engine transition");
        }
        let mut stages = vec![vec![]; self.n];
        let mut all_events: Vec<Vec<Value>> = vec![vec![]; self.n];
        let mut raw_views = self.raw_views.clone();
        let mut views = self.views.clone();
        let mut reviews = BTreeMap::new();
        let mut recording = Vec::new();
        for (index, value) in frames.iter().enumerate() {
            let frame = Frame::parse(value, &self.mode, self.n)?;
            let (base, events) = self.apply(&frame, sources)?;
            if let Some((disc_actor, disc_tile)) = self.pending_dahai.take() {
                if index + 1 == frames.len() && frame.phase == "playing" {
                    let has_ron: Vec<bool> = menus
                        .iter()
                        .map(|m| {
                            m.as_array()
                                .is_some_and(|arr| arr.iter().any(|c| c["kind"] == "Ron"))
                        })
                        .collect();
                    self.mark_missed_discard(&frame, disc_actor, disc_tile, &has_ron)?;
                    if has_ron.iter().any(|&b| b) {
                        self.pending_dahai = Some((disc_actor, disc_tile));
                    }
                } else {
                    self.mark_missed_discard(&frame, disc_actor, disc_tile, &vec![false; self.n])?;
                }
            }
            if frame.review.is_some() {
                reviews.insert(
                    base["hand"]["handId"]
                        .as_str()
                        .ok_or("missing hand ID")?
                        .to_owned(),
                    self.review(&frame, &base)?,
                );
            }
            let mut next_raw = vec![Value::Null; self.n];
            let mut next = vec![Value::Null; self.n];
            for (raw, menu) in menus.iter().enumerate() {
                let seat = self.seat(raw);
                let choices: Vec<Choice> = if index + 1 == frames.len() && frame.phase == "playing"
                {
                    serde_json::from_value(menu.clone()).map_err(|_| "invalid engine candidates")?
                } else {
                    vec![]
                };
                let catalog = &mut self.catalogs[raw];
                catalog.update(raw, &frame, choices.clone(), &base, self.initial, sources)?;
                let mut raw_view = base.clone();
                raw_view["viewerSeat"] = json!(seat);
                raw_view["self"] = catalog.own.clone();
                raw_view["decision"] = catalog.decision.clone();
                let mut view = raw_view.clone();
                if frame.phase == "playing"
                    && let Some(hint) = self.tenpai_hint_for_seat(raw, &frame, &choices)?
                {
                    view["tenpaiHint"] =
                        serde_json::to_value(hint).map_err(|_| "invalid tenpai hint")?;
                }
                let recipient_events: Vec<Value> = events
                    .iter()
                    .filter(|e| e.audience.is_none_or(|s| s == seat))
                    .map(|e| e.event.clone())
                    .collect();
                all_events[seat].extend(recipient_events.clone());
                if !recipient_events.is_empty() || raw_views[seat] != raw_view {
                    stages[seat].push(json!({"view":view,"events":recipient_events}));
                }
                next_raw[seat] = raw_view;
                next[seat] = view;
            }
            if self.recording {
                let aka = frame.aka_counts;
                let hands = frame
                    .players
                    .iter()
                    .map(|p| {
                        json!({
                            "concealed": faces(&p.concealed_ids, aka),
                            "drawn": p.drawn_id.map(|t| t.face(aka)),
                        })
                    })
                    .collect();
                let public: Vec<_> = events
                    .iter()
                    .filter(|e| e.audience.is_none())
                    .map(|e| e.event.clone())
                    .collect();
                let mut row = json!({"kind":"step","state":base,"hands":rotate(hands,self.initial),"events":public,"engineFrame":value,"views":next_raw});
                if public.iter().any(|e| e["type"] == "HandStarted") {
                    row["wall"] = json!(wall::recorded_order(&frame)?);
                }
                recording.push(row);
            }
            raw_views = next_raw;
            views = next;
            self.ended = frame.phase == "match-ended";
        }
        let updates = views
            .iter()
            .enumerate()
            .map(|(seat, view)| {
                (!all_events[seat].is_empty() || raw_views[seat] != self.raw_views[seat])
                    .then(|| json!({"view":view,"events":all_events[seat]}))
            })
            .collect();
        self.raw_views = raw_views;
        self.views = views;
        Ok(Batch {
            stages,
            updates,
            reviews,
            recording,
        })
    }
    fn wait_kinds_for(
        &mut self,
        mode: crate::profiles::Mode,
        raw: usize,
        frame: &Frame,
    ) -> Result<&[u8], &'static str> {
        let p = &frame.players[raw];
        let hit = self.waits_cache[raw].as_ref().is_some_and(|(k, c, m, _)| {
            *k == frame.hand_key && *c == p.concealed_ids && *m == p.melds.len()
        });
        if !hit {
            let tiles: Vec<u8> = p.concealed_ids.iter().map(|&t| u8::from(t)).collect();
            let melds = Self::hand_melds(&p.melds)?;
            let waits = crate::tenpai_hint::wait_kinds_13(mode, &tiles, &melds);
            self.waits_cache[raw] = Some((
                frame.hand_key.clone(),
                p.concealed_ids.clone(),
                p.melds.len(),
                waits,
            ));
        }
        self.waits_cache[raw]
            .as_ref()
            .map(|entry| entry.3.as_slice())
            .ok_or("waits cache missing after populate")
    }
    fn mark_missed_discard(
        &mut self,
        frame: &Frame,
        actor: usize,
        tile: Tile,
        exclude_ron: &[bool],
    ) -> Result<(), &'static str> {
        let mode = crate::profiles::Mode::from_profile_id(&self.profile)?;
        let kind = tile.kind();
        for s in 0..self.n {
            if s == actor || exclude_ron.get(s).copied().unwrap_or(false) {
                continue;
            }
            if frame.players[s].drawn_id.is_some() {
                continue;
            }
            if self.wait_kinds_for(mode, s, frame)?.contains(&kind) {
                self.missed_doujun[s] = true;
                if frame.players[s].riichi_state == "established" {
                    self.missed_riichi[s] = true;
                }
            }
        }
        Ok(())
    }
    fn hand_melds(melds: &[Meld]) -> Result<Vec<crate::hand_analysis::HandMeld>, &'static str> {
        melds
            .iter()
            .map(|m| {
                let kind = match m.kind.as_str() {
                    "Chi" => crate::notation::MeldKind::Chi,
                    "Pon" => crate::notation::MeldKind::Pon,
                    "KanOpen" => crate::notation::MeldKind::KanOpen,
                    "KanClosed" => crate::notation::MeldKind::KanClosed,
                    "KanAdded" => crate::notation::MeldKind::KanAdded,
                    _ => return Err("invalid meld kind"),
                };
                Ok(crate::hand_analysis::HandMeld {
                    kind,
                    tile_ids: m.tile_ids.iter().map(|&t| u8::from(t)).collect(),
                })
            })
            .collect()
    }
    fn tenpai_hint_for_seat(
        &mut self,
        raw: usize,
        frame: &Frame,
        choices: &[Choice],
    ) -> Result<Option<crate::tenpai_hint::TenpaiHint>, &'static str> {
        let mode = crate::profiles::Mode::from_profile_id(&self.profile)?;
        let has_discard_choices = choices
            .iter()
            .any(|c| matches!(c.kind.as_str(), "Discard" | "RiichiDiscard"));
        if !has_discard_choices && self.wait_kinds_for(mode, raw, frame)?.is_empty() {
            return Ok(None);
        }
        let player = &frame.players[raw];
        let catalog = &self.catalogs[raw];
        let concealed = player
            .concealed_ids
            .iter()
            .map(|&t| Ok((catalog.reference(t)?, u8::from(t))))
            .collect::<Result<Vec<_>, &'static str>>()?;
        let drawn = player
            .drawn_id
            .map(|t| Ok((catalog.reference(t)?, u8::from(t))))
            .transpose()?;
        let melds = Self::hand_melds(&player.melds)?;
        let mut visible_outside_own: Vec<u8> = frame
            .wall
            .visible_indicator_ids
            .iter()
            .map(|&t| u8::from(t))
            .collect();
        for p in &frame.players {
            visible_outside_own.extend(p.river.iter().map(|r| u8::from(r.tile_id)));
            visible_outside_own.extend(p.north_ids.iter().map(|&t| u8::from(t)));
            if p.seat != raw {
                for m in &p.melds {
                    visible_outside_own.extend(m.tile_ids.iter().map(|&t| u8::from(t)));
                }
            }
        }
        if (!self.pending_kan.is_null() || !self.pending_kita.is_null())
            && let Some(ev) = frame.events.last()
        {
            visible_outside_own.extend(ev.physical_tile_ids.iter().map(|&t| u8::from(t)));
        }
        let own_river_kinds: Vec<u8> = player.river.iter().map(|r| r.tile_id.kind()).collect();
        let riichi_established = matches!(player.riichi_state.as_str(), "pending" | "established");
        let double_riichi = player.riichi_level == 2
            || (!riichi_established && self.first_cycle && player.river.is_empty());
        let ippatsu_eligible =
            (self.ippatsu[raw] || player.riichi_state == "pending") && player.drawn_id.is_none();
        let mut seen_tiles = HashSet::new();
        let mut discard_candidates = Vec::new();
        for choice in choices {
            if matches!(choice.kind.as_str(), "Discard" | "RiichiDiscard") {
                let tile = choice.tile_id.ok_or("missing candidate tile")?;
                if seen_tiles.insert(tile) {
                    let riichi_allowed = choices
                        .iter()
                        .any(|c| c.kind == "RiichiDiscard" && c.tile_id == Some(tile));
                    discard_candidates.push(crate::tenpai_hint::DiscardCandidate {
                        tile_ref: catalog.reference(tile)?,
                        tile_id: u8::from(tile),
                        riichi_allowed,
                    });
                }
            }
        }
        let input = crate::tenpai_hint::TenpaiHintInput {
            mode,
            round_wind: frame.round.round_wind,
            seat_wind: ((raw + self.n - frame.round.dealer_seat) % self.n) as u8,
            wall_remaining: frame.wall.remaining_draw_count,
            player_score: player.score,
            concealed,
            drawn,
            melds,
            kita_count: player.north_ids.len() as u8,
            indicators: frame
                .wall
                .visible_indicator_ids
                .iter()
                .map(|&t| u8::from(t))
                .collect(),
            visible_outside_own,
            own_river_kinds,
            missed_agari: self.missed_doujun[raw] || self.missed_riichi[raw],
            riichi_established,
            double_riichi,
            ippatsu_eligible,
            discard_candidates,
        };
        if let Some((cached_in, cached_out)) = &self.hint_cache[raw]
            && *cached_in == input
        {
            return Ok(cached_out.clone());
        }
        let out = crate::tenpai_hint::compute_tenpai_hint(&input)?;
        self.hint_cache[raw] = Some((input, out.clone()));
        Ok(out)
    }
    fn seat(&self, raw: usize) -> usize {
        (raw + self.initial) % self.n
    }
    fn id(&mut self, key: String, sources: &mut Sources) -> Result<String, &'static str> {
        if let Some(id) = self.ids.get(&key) {
            return Ok(id.clone());
        }
        let id = sources.fresh_id()?;
        self.ids.insert(key, id.clone());
        Ok(id)
    }
    fn extraction(
        &mut self,
        raw: usize,
        tile: Tile,
        aka: [u8; 3],
        sources: &mut Sources,
    ) -> Result<Value, &'static str> {
        Ok(
            json!({"extractionId":self.id(format!("north:{raw}:{}",u8::from(tile)),sources)?,"seatId":self.seat(raw),"tile":tile.face(aka)}),
        )
    }
    fn meld(
        &mut self,
        raw: &Meld,
        frame: &Frame,
        sources: &mut Sources,
    ) -> Result<Value, &'static str> {
        let mut tiles = raw.tile_ids.clone();
        let mut called_index = None;
        let mut added_index = None;
        let mut river_id = None;
        if raw.kind != "KanClosed" {
            let source = raw.from_seat.ok_or("missing meld source")?;
            let called = raw.called_tile_id.ok_or("missing called tile")?;
            let river = frame.players[source]
                .river
                .iter()
                .find(|r| r.tile_id == called)
                .ok_or("meld source river is missing")?;
            river_id = Some(self.id(format!("river:{source}:{}", river.index), sources)?);
            if raw.kind == "Chi" {
                tiles.sort();
                called_index = tiles.iter().position(|id| *id == called);
            } else {
                let added = if raw.kind == "KanAdded" {
                    Some(
                        *self
                            .added
                            .get(&raw.id)
                            .filter(|t| tiles.contains(t))
                            .ok_or("added kan provenance is missing")?,
                    )
                } else {
                    None
                };
                tiles.retain(|id| *id != called && Some(*id) != added);
                tiles.sort();
                tiles.push(called);
                if let Some(id) = added {
                    tiles.push(id);
                }
                called_index = Some(if raw.kind == "KanOpen" { 3 } else { 2 });
                added_index = (raw.kind == "KanAdded").then_some(3);
            }
        }
        Ok(
            json!({"meldId":self.id(format!("meld:{}",raw.id),sources)?,"kind":raw.kind,"tiles":faces(&tiles, frame.aka_counts),
            "sourceSeat":raw.from_seat.map(|s| self.seat(s)),"calledIndex":called_index,"addedIndex":added_index,"riverId":river_id}),
        )
    }
    fn commit_pending(
        &mut self,
        seats: &[Value],
        frame: &Frame,
        hand_id: &Value,
        events: &mut Vec<PublicEvent>,
        sources: &mut Sources,
    ) -> Result<(), &'static str> {
        if !self.pending_kita.is_null() {
            let p = &self.pending_kita;
            let seat = p["seatId"].as_u64().ok_or("invalid pending kita")? as usize;
            if seats[seat]["northExtractions"]
                .as_array()
                .ok_or("missing extractions")?
                .iter()
                .any(|e| e["extractionId"] == p["extractionId"])
            {
                emit(
                    events,
                    sources,
                    hand_id,
                    "KitaCommitted",
                    self.pending_kita.take(),
                    None,
                )?;
            }
        }
        if !self.pending_kan.is_null() {
            let p = &self.pending_kan;
            let seat = p["seatId"].as_u64().ok_or("invalid pending kan")? as usize;
            let meld = seats[seat]["melds"]
                .as_array()
                .ok_or("missing melds")?
                .iter()
                .find(|m| {
                    m["kind"] == p["kind"]
                        && if !p["targetMeldId"].is_null() {
                            m["meldId"] == p["targetMeldId"]
                        } else {
                            m["tiles"] == p["tiles"]
                        }
                });
            if let Some(meld) = meld.filter(|_| frame.pending_kan.is_null()) {
                emit(
                    events,
                    sources,
                    hand_id,
                    "MeldCommitted",
                    json!({"seatId":seat,"meld":meld}),
                    None,
                )?;
                self.pending_kan = Value::Null;
            }
        }
        Ok(())
    }
    fn review(&self, frame: &Frame, base: &Value) -> Result<Value, &'static str> {
        let mut waiters = Vec::new();
        for r in frame.review.as_ref().ok_or("missing review")? {
            if r.seat >= self.n || r.wait_kinds.iter().any(|k| *k >= 34) {
                return Err("invalid review waits");
            }
            if !r.wait_kinds.is_empty() {
                let seat = self.seat(r.seat);
                waiters.push(json!({"seatId":seat,"wind":base["seats"][seat]["wind"],"kinds":r.wait_kinds.iter().map(|k|Tile::try_from(k*4).map(Tile::normal)).collect::<Result<Vec<_>,_>>()?}));
            }
        }
        waiters.sort_by_key(|w| w["seatId"].as_u64());
        let mut hits = Vec::new();
        let mut add = |tile: Tile, location: Value| {
            let normal = json!(tile.normal());
            let seats: Vec<Value> = waiters
                .iter()
                .filter(|w| {
                    w["kinds"].as_array().is_some_and(|k| k.contains(&normal))
                        && (location["kind"] != "Hand" || w["seatId"] != location["seatId"])
                })
                .map(|w| w["seatId"].clone())
                .collect();
            if !seats.is_empty() {
                hits.push(json!({"location":location,"seats":seats}));
            }
        };
        let opening = &base["hand"]["opening"];
        for id in &frame.wall.remaining_ids {
            let mut location = wall::slot(
                self.n,
                opening["cutSide"].as_u64().ok_or("missing cut side")? as usize,
                opening["cutStackFromRight"]
                    .as_u64()
                    .ok_or("missing cut stack")? as usize,
                wall::offset(frame, *id)?,
            )?;
            location["kind"] = json!("Wall");
            add(*id, location);
        }
        for p in &frame.players {
            for (index, id) in p
                .concealed_ids
                .iter()
                .chain(p.drawn_id.as_ref())
                .enumerate()
            {
                add(
                    *id,
                    json!({"kind":"Hand","seatId":self.seat(p.seat),"index":index}),
                );
            }
        }
        Ok(json!({"handId":base["hand"]["handId"],"waiters":waiters,"hits":hits}))
    }
}
