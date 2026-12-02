use crate::profiles::Mode;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{cmp::Ordering, collections::BTreeMap, fmt, str::FromStr};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(try_from = "String", into = "String")]
pub struct Face {
    suit: u8,
    rank: u8,
}
impl TryFrom<String> for Face {
    type Error = &'static str;
    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}
impl From<Face> for String {
    fn from(value: Face) -> Self {
        value.to_string()
    }
}
impl FromStr for Face {
    type Err = &'static str;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let bytes = value.as_bytes();
        if bytes.len() != 2 {
            return Err("invalid hand tile");
        }
        let suit = b"mpsz"
            .iter()
            .position(|s| *s == bytes[0])
            .ok_or("invalid tile suit")? as u8;
        if !bytes[1].is_ascii_digit() || (suit == 3 && !(b'1'..=b'7').contains(&bytes[1])) {
            return Err("invalid tile rank");
        }
        Ok(Self {
            suit,
            rank: bytes[1] - b'0',
        })
    }
}
impl fmt::Display for Face {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", b"mpsz"[self.suit as usize] as char, self.rank)
    }
}
impl Ord for Face {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.kind(), self.rank != 0).cmp(&(other.kind(), other.rank != 0))
    }
}
impl PartialOrd for Face {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Face {
    pub fn kind(self) -> u8 {
        self.suit * 9 + self.normal().rank - 1
    }
    pub fn normal(self) -> Self {
        Self {
            rank: if self.rank == 0 { 5 } else { self.rank },
            ..self
        }
    }
    pub fn is_red(self) -> bool {
        self.rank == 0
    }
    pub fn suit(self) -> u8 {
        self.suit
    }
    pub fn rank(self) -> u8 {
        self.rank
    }
    pub fn allowed(self, mode: Mode) -> bool {
        mode == Mode::Yonma || self.suit != 0 || [1, 9].contains(&self.rank)
    }
    pub fn from_kind(kind: u8) -> Result<Self, &'static str> {
        if kind >= 34 {
            return Err("invalid tile kind");
        }
        Ok(Self {
            suit: kind / 9,
            rank: kind % 9 + 1,
        })
    }
    pub fn from_physical(id: u8) -> Result<Self, &'static str> {
        if id >= 136 {
            return Err("invalid physical tile");
        }
        let mut face = Self::from_kind(id / 4)?;
        if [16, 52, 88].contains(&id) {
            face.rank = 0;
        }
        Ok(face)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum MeldKind {
    Chi,
    Pon,
    KanOpen,
    KanClosed,
    KanAdded,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MeldNotation {
    pub notation: String,
    pub tiles: Vec<Face>,
    pub kind: MeldKind,
    pub called_index: Option<usize>,
    pub direction: Option<char>,
    pub added_index: Option<usize>,
}
pub fn parse_meld(value: &str) -> Result<MeldNotation, &'static str> {
    let bytes = value.as_bytes();
    if bytes.len() < 4 || !value.is_ascii() {
        return Err("invalid meld notation");
    }
    let suit = b"mpsz"
        .iter()
        .position(|s| *s == bytes[0])
        .ok_or("invalid meld suit")? as u8;
    let mut tokens = Vec::new();
    let mut index = 1;
    while index < bytes.len() {
        let rank = bytes[index];
        if !rank.is_ascii_digit() || (suit == 3 && !(b'1'..=b'7').contains(&rank)) {
            return Err("invalid meld rank");
        }
        index += 1;
        let direction = bytes.get(index).copied().filter(|b| b"+=-".contains(b));
        if direction.is_some() {
            index += 1;
        }
        tokens.push((rank, direction));
    }
    if tokens.iter().filter(|t| t.1.is_some()).count() > 1 {
        return Err("multiple called tiles");
    }
    let rank = |byte: u8| if byte == b'0' { 5 } else { byte - b'0' };
    let called = tokens.iter().position(|t| t.1.is_some());
    let same = tokens.iter().all(|t| rank(t.0) == rank(tokens[0].0));
    let kind = if tokens.len() == 3 && same && called == Some(2) {
        tokens[..2].sort_by(|a, b| b.cmp(a));
        MeldKind::Pon
    } else if tokens.len() == 4 && same && [None, Some(2), Some(3)].contains(&called) {
        let end = called.unwrap_or(4);
        tokens[..end].sort_by(|a, b| b.cmp(a));
        match called {
            None => MeldKind::KanClosed,
            Some(2) => MeldKind::KanAdded,
            _ => MeldKind::KanOpen,
        }
    } else {
        if tokens.len() != 3 || suit == 3 || !called.is_some_and(|i| tokens[i].1 == Some(b'-')) {
            return Err("invalid meld shape");
        }
        tokens.sort_by_key(|t| rank(t.0));
        if rank(tokens[0].0) + 1 != rank(tokens[1].0) || rank(tokens[1].0) + 1 != rank(tokens[2].0)
        {
            return Err("invalid sequence meld");
        }
        MeldKind::Chi
    };
    let called = tokens.iter().position(|t| t.1.is_some());
    let mut notation = String::from(bytes[0] as char);
    for &(rank, direction) in &tokens {
        notation.push(rank as char);
        if let Some(d) = direction {
            notation.push(d as char);
        }
    }
    Ok(MeldNotation {
        notation,
        tiles: tokens
            .iter()
            .map(|t| Face {
                suit,
                rank: t.0 - b'0',
            })
            .collect(),
        kind,
        called_index: called,
        direction: called.and_then(|i| tokens[i].1).map(char::from),
        added_index: (kind == MeldKind::KanAdded).then_some(3),
    })
}
pub fn describe_meld(mode: Mode, actor: usize, value: &str) -> Result<Value, &'static str> {
    let meld = parse_meld(value)?;
    if actor >= mode.seat_count()
        || meld.notation != value
        || meld.tiles.iter().any(|t| !t.allowed(mode))
        || (mode == Mode::Sanma && meld.kind == MeldKind::Chi)
    {
        return Err("unavailable meld");
    }
    let source = meld
        .direction
        .map(|d| source_seat(mode, actor, d))
        .transpose()?;
    Ok(
        json!({"kind":meld.kind,"tiles":meld.tiles,"sourceSeat":source,"calledIndex":meld.called_index,"addedIndex":meld.added_index}),
    )
}
pub fn source_seat(mode: Mode, actor: usize, direction: char) -> Result<usize, &'static str> {
    let n = mode.seat_count();
    if actor >= n {
        return Err("invalid source seat");
    }
    let distance = match direction {
        '+' => 1,
        '-' => n - 1,
        '=' if n == 4 => 2,
        _ => return Err("unavailable source direction"),
    };
    Ok((actor + distance) % n)
}
pub fn direction_for(mode: Mode, source: usize, actor: usize) -> Result<char, &'static str> {
    let n = mode.seat_count();
    if source >= n || actor >= n || source == actor {
        return Err("invalid claim seats");
    }
    let distance = (source + n - actor) % n;
    Ok(if distance == 1 {
        '+'
    } else if distance == n - 1 {
        '-'
    } else {
        '='
    })
}
pub fn dora_for(mode: Mode, indicator: Face) -> Result<Face, &'static str> {
    if !indicator.allowed(mode) {
        return Err("indicator is absent from this mode");
    }
    let face = indicator.normal();
    let rank = match (face.suit, face.rank) {
        (0, 1) if mode == Mode::Sanma => 9,
        (0, 9) if mode == Mode::Sanma => 1,
        (3, 4) => 1,
        (3, 7) => 5,
        (_, 9) => 1,
        (_, r) => r + 1,
    };
    Ok(Face { rank, ..face })
}

pub struct PhysicalAllocator {
    mode: Mode,
    used: [bool; 136],
}
impl PhysicalAllocator {
    pub fn new(mode: Mode) -> Self {
        Self {
            mode,
            used: [false; 136],
        }
    }
    pub fn allocate(&mut self, face: Face) -> Result<u8, &'static str> {
        if !face.allowed(self.mode) {
            return Err("invalid hand tile");
        }
        let base = face.kind() * 4;
        let copies = if face.is_red() {
            0..1
        } else if face.suit < 3 && face.rank == 5 {
            1..4
        } else {
            0..4
        };
        let id = copies
            .map(|c| base + c)
            .find(|id| !self.used[*id as usize])
            .ok_or("too many physical copies")?;
        self.used[id as usize] = true;
        Ok(id)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileHand {
    mode: Mode,
    tiles: Vec<Face>,
    drawn: Option<Face>,
    melds: Vec<MeldNotation>,
    riichi: bool,
    post_call: bool,
}
impl TileHand {
    pub fn discard(
        &self,
        tile: Face,
        from_draw: bool,
        declare: bool,
    ) -> Result<Self, &'static str> {
        if from_draw && self.drawn != Some(tile) {
            return Err("discard does not match drawn tile");
        }
        let mut hand = self.remove_tiles(&[tile])?;
        hand.riichi |= declare;
        Ok(hand)
    }
    pub fn draw(&self, tile: Face) -> Result<Self, &'static str> {
        if self.drawn.is_some() || self.post_call {
            return Err("draw already pending");
        }
        let mut tiles = self.tiles.clone();
        tiles.push(tile);
        Self::new(
            self.mode,
            tiles,
            Some(tile),
            self.melds.clone(),
            self.riichi,
            false,
        )
    }
    pub fn call(&self, notation: &str) -> Result<Self, &'static str> {
        let meld = parse_meld(notation)?;
        if !matches!(meld.kind, MeldKind::Chi | MeldKind::Pon | MeldKind::KanOpen) {
            return Err("invalid call transformation");
        }
        let consumed = meld
            .tiles
            .iter()
            .enumerate()
            .filter(|(i, _)| Some(*i) != meld.called_index)
            .map(|(_, t)| *t)
            .collect::<Vec<_>>();
        let mut hand = self.remove_tiles(&consumed)?;
        hand.post_call = meld.kind != MeldKind::KanOpen;
        hand.melds.push(meld);
        Self::new(
            hand.mode,
            hand.tiles,
            hand.drawn,
            hand.melds,
            hand.riichi,
            hand.post_call,
        )
    }
    pub fn kan(&self, notation: &str) -> Result<Self, &'static str> {
        let meld = parse_meld(notation)?;
        let mut hand = if meld.kind == MeldKind::KanClosed {
            let mut hand = self.remove_tiles(&meld.tiles)?;
            hand.melds.push(meld);
            hand
        } else if meld.kind == MeldKind::KanAdded {
            let index = self
                .melds
                .iter()
                .position(|m| {
                    m.kind == MeldKind::Pon
                        && m.notation == meld.notation[..meld.notation.len() - 1]
                })
                .ok_or("invalid added-kan transformation")?;
            let mut hand = self.remove_tiles(&[meld.tiles[3]])?;
            hand.melds[index] = meld;
            hand
        } else {
            return Err("invalid kan transformation");
        };
        hand.post_call = false;
        Self::new(
            hand.mode,
            hand.tiles,
            hand.drawn,
            hand.melds,
            hand.riichi,
            hand.post_call,
        )
    }
    pub fn remove_tiles(&self, remove: &[Face]) -> Result<Self, &'static str> {
        let mut tiles = self.tiles.clone();
        for tile in remove {
            let index = tiles
                .iter()
                .position(|t| t == tile)
                .ok_or("tile absent from hand")?;
            tiles.remove(index);
        }
        Self::new(
            self.mode,
            tiles,
            None,
            self.melds.clone(),
            self.riichi,
            false,
        )
    }
    pub fn closed(&self) -> bool {
        self.melds.iter().all(|m| m.kind == MeldKind::KanClosed)
    }
    pub fn physical_input(
        &self,
        visible: &[Face],
    ) -> Result<crate::hand_analysis::AnalyzeRequest, &'static str> {
        let mut allocate = PhysicalAllocator::new(self.mode);
        let tiles = self
            .tiles
            .iter()
            .map(|t| allocate.allocate(*t))
            .collect::<Result<Vec<_>, _>>()?;
        let melds = self
            .melds
            .iter()
            .map(|m| {
                Ok(crate::hand_analysis::HandMeld {
                    kind: m.kind,
                    tile_ids: m
                        .tiles
                        .iter()
                        .map(|t| allocate.allocate(*t))
                        .collect::<Result<Vec<_>, _>>()?,
                })
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        Ok(crate::hand_analysis::AnalyzeRequest {
            mode: self.mode,
            tiles,
            melds,
            visible_tiles: visible
                .iter()
                .map(|t| allocate.allocate(*t))
                .collect::<Result<Vec<_>, _>>()?,
        })
    }

    pub fn decode(mode: Mode, value: &str) -> Result<Self, &'static str> {
        if value.len() > 100 || !value.is_ascii() {
            return Err("invalid hand notation");
        }
        let mut parts = value.split(',');
        let head = parts.next().ok_or("missing hand")?;
        let mut parts = parts.collect::<Vec<_>>();
        let post_call = parts.last() == Some(&"");
        if post_call {
            parts.pop();
        }
        let riichi = head.ends_with('*');
        let body = if riichi {
            &head[..head.len() - 1]
        } else {
            head
        };
        let mut tiles = Vec::new();
        let bytes = body.as_bytes();
        let mut index = 0;
        while index < bytes.len() {
            let suit = b"mpsz"
                .iter()
                .position(|s| *s == bytes[index])
                .ok_or("invalid hand suit")? as u8;
            index += 1;
            let start = index;
            while index < bytes.len() && bytes[index].is_ascii_digit() {
                let rank = bytes[index] - b'0';
                if suit == 3 && !(1..=7).contains(&rank) {
                    return Err("invalid honor tile");
                }
                tiles.push(Face { suit, rank });
                index += 1;
            }
            if index == start {
                return Err("empty tile group");
            }
        }
        let melds = parts
            .into_iter()
            .map(parse_meld)
            .collect::<Result<Vec<_>, _>>()?;
        let drawn = if !post_call && tiles.len() + melds.len() * 3 == 14 {
            tiles.last().copied()
        } else {
            None
        };
        let hand = Self::new(mode, tiles, drawn, melds, riichi, post_call)?;
        if hand.to_string() != value {
            return Err("noncanonical hand notation");
        }
        Ok(hand)
    }
    pub fn new(
        mode: Mode,
        mut tiles: Vec<Face>,
        drawn: Option<Face>,
        melds: Vec<MeldNotation>,
        riichi: bool,
        post_call: bool,
    ) -> Result<Self, &'static str> {
        if tiles.len() > 14 || melds.len() > 4 || drawn.is_some_and(|t| !tiles.contains(&t)) {
            return Err("invalid hand data");
        }
        for meld in &melds {
            if parse_meld(&meld.notation)? != *meld {
                return Err("meld data disagrees with notation");
            }
        }
        let mut allocate = PhysicalAllocator::new(mode);
        for tile in tiles.iter().chain(melds.iter().flat_map(|m| &m.tiles)) {
            allocate.allocate(*tile)?;
        }
        if mode == Mode::Sanma && melds.iter().any(|m| m.kind == MeldKind::Chi) {
            return Err("chi unavailable in sanma");
        }
        tiles.sort();
        Ok(Self {
            mode,
            tiles,
            drawn,
            melds,
            riichi,
            post_call,
        })
    }
    pub fn mode(&self) -> Mode {
        self.mode
    }
    pub fn tiles(&self) -> &[Face] {
        &self.tiles
    }
    pub fn drawn(&self) -> Option<Face> {
        self.drawn
    }
    pub fn melds(&self) -> &[MeldNotation] {
        &self.melds
    }
    pub fn riichi(&self) -> bool {
        self.riichi
    }
    pub fn post_call(&self) -> bool {
        self.post_call
    }
    pub fn split(&self) -> (Vec<Face>, Option<Face>) {
        let mut concealed = self.tiles.clone();
        if let Some(drawn) = self.drawn {
            if let Some(index) = concealed.iter().position(|t| *t == drawn) {
                concealed.remove(index);
            }
        }
        (concealed, self.drawn)
    }
    pub fn counts(&self) -> BTreeMap<String, u8> {
        let mut counts = BTreeMap::new();
        for suit in 0..4 {
            for rank in 1..=if suit == 3 { 7 } else { 9 } {
                counts.insert(Face { suit, rank }.to_string(), 0);
            }
            if suit < 3 {
                counts.insert(Face { suit, rank: 0 }.to_string(), 0);
            }
        }
        for tile in &self.tiles {
            *counts.entry(tile.to_string()).or_default() += 1;
        }
        counts
    }
}
impl fmt::Display for TileHand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (concealed, drawn) = self.split();
        for suit in 0..4 {
            let ranks: Vec<u8> = concealed
                .iter()
                .filter(|t| t.suit == suit)
                .map(|t| t.rank)
                .collect();
            if !ranks.is_empty() {
                write!(f, "{}", b"mpsz"[suit as usize] as char)?;
                for rank in ranks {
                    write!(f, "{rank}")?;
                }
            }
        }
        if let Some(tile) = drawn {
            write!(f, "{tile}")?;
        }
        if self.riichi {
            write!(f, "*")?;
        }
        for meld in &self.melds {
            write!(f, ",{}", meld.notation)?;
        }
        if self.post_call {
            write!(f, ",")?;
        }
        Ok(())
    }
}
