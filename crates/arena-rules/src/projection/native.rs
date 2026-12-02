use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
#[serde(try_from = "u8", into = "u8")]
pub(super) struct Tile(u8);

impl TryFrom<u8> for Tile {
    type Error = &'static str;
    fn try_from(id: u8) -> Result<Self, Self::Error> {
        if id < 136 {
            Ok(Self(id))
        } else {
            Err("invalid physical tile")
        }
    }
}
impl From<Tile> for u8 {
    fn from(tile: Tile) -> Self {
        tile.0
    }
}
impl Tile {
    pub fn kind(self) -> u8 {
        self.0 / 4
    }
    pub fn is_aka(self, aka: [u8; 3]) -> bool {
        let copy = self.0 % 4;
        match self.kind() {
            4 => copy < aka[0],
            13 => copy < aka[1],
            22 => copy < aka[2],
            _ => false,
        }
    }
    pub fn face(self, aka: [u8; 3]) -> String {
        let suit = b"mpsz"[(self.kind() / 9) as usize] as char;
        let rank = if self.is_aka(aka) {
            0
        } else {
            self.kind() % 9 + 1
        };
        format!("{suit}{rank}")
    }
    pub fn normal(self) -> String {
        format!(
            "{}{}",
            b"mpsz"[(self.kind() / 9) as usize] as char,
            self.kind() % 9 + 1
        )
    }
}
pub(super) fn faces(tiles: &[Tile], aka: [u8; 3]) -> Vec<String> {
    tiles.iter().map(|t| t.face(aka)).collect()
}

const fn default_aka_counts() -> [u8; 3] {
    [1, 1, 1]
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Round {
    pub round_wind: u8,
    pub hand_number: u8,
    pub dealer_seat: usize,
    pub honba: u32,
    pub riichi_sticks: u32,
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Frame {
    pub schema: String,
    pub revision: u32,
    pub mode: String,
    #[serde(default = "default_aka_counts")]
    pub aka_counts: [u8; 3],
    pub hand_key: String,
    pub phase: String,
    pub turn_seat: usize,
    pub response_window: bool,
    pub round: Round,
    pub pending_kan: Value,
    pub players: Vec<Player>,
    pub wall: Wall,
    pub events: Vec<Event>,
    pub hand_results: Vec<Value>,
    pub match_result: Option<MatchResult>,
    pub review: Option<Vec<Review>>,
}
#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Player {
    pub seat: usize,
    pub concealed_ids: Vec<Tile>,
    pub drawn_id: Option<Tile>,
    pub melds: Vec<Meld>,
    pub river: Vec<River>,
    pub north_ids: Vec<Tile>,
    pub score: i32,
    pub riichi_level: u8,
    pub riichi_state: String,
}
#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Meld {
    pub id: String,
    pub kind: String,
    pub tile_ids: Vec<Tile>,
    pub called_tile_id: Option<Tile>,
    pub from_seat: Option<usize>,
}
#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct River {
    pub index: usize,
    pub tile_id: Tile,
    pub from_draw: bool,
    pub riichi_declaration: bool,
    pub called_by: Option<usize>,
}
#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Wall {
    pub initial_order: Vec<Tile>,
    pub remaining_ids: Vec<Tile>,
    pub replacement_draw_ids: Vec<Tile>,
    pub visible_indicator_ids: Vec<Tile>,
    pub remaining_draw_count: usize,
}
#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Event {
    pub index: i64,
    pub mjai: Value,
    pub physical_tile_ids: Vec<Tile>,
}
#[derive(Clone, Deserialize)]
pub(super) struct MatchResult {
    pub scores: Vec<i32>,
    pub ranks: Vec<u8>,
}
#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Review {
    pub seat: usize,
    pub wait_kinds: Vec<u8>,
}
#[derive(Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(super) struct Choice {
    pub id: String,
    pub kind: String,
    pub tile_id: Option<Tile>,
    pub consume_ids: Vec<Tile>,
    pub source_seat: Option<usize>,
    pub source_tile_id: Option<Tile>,
}

impl Frame {
    pub fn parse(value: &Value, mode: &str, n: usize) -> Result<Self, &'static str> {
        let frame: Self =
            serde_json::from_value(value.clone()).map_err(|_| "invalid engine frame")?;
        if frame.schema != "bakkai.riichienv.frame.1"
            || frame.mode != mode
            || frame.players.len() != n
            || frame.round.dealer_seat >= n
            || frame.round.round_wind > 3
            || frame.turn_seat >= n
            || !["playing", "hand-ended", "match-ended"].contains(&frame.phase.as_str())
            || frame.players.iter().enumerate().any(|(seat, p)| {
                p.seat != seat
                    || p.melds.iter().any(|m| m.from_seat.is_some_and(|s| s >= n))
                    || p.river.iter().any(|r| r.called_by.is_some_and(|s| s >= n))
            })
        {
            return Err("invalid engine frame shape");
        }
        Ok(frame)
    }
}
