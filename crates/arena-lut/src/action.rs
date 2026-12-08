//! Game phases, discrete action types, `Action` / `Action3P`, and rule-aware `ActionEncoder`.

use std::fmt::Write;
use std::ops::{Deref, DerefMut};

use serde::{Deserialize, Serialize};

use crate::errors::{ArenaError, ArenaResult};
use crate::parser::tid_to_mjai_with_rule;
use crate::rule::GameRule;

pub const ACTION_SPACE_4P: usize = 82;
pub const ACTION_SPACE_3P: usize = 60;
pub const ACTION_SPACE_3P_AKA: usize = 62;

const TILE34_TO_COMPACT: [u8; 34] = [
    0, // type  0: 1m
    255, 255, 255, 255, 255, 255, 255, // type 1-7: 2m-8m (invalid)
    1,   // type  8: 9m
    2, 3, 4, 5, 6, 7, 8, 9, 10, // type  9-17: 1p-9p
    11, 12, 13, 14, 15, 16, 17, 18, 19, // type 18-26: 1s-9s
    20, 21, 22, 23, // type 27-30: ESWN
    24, 25, 26, // type 31-33: PFC
];

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Phase {
    WaitAct = 0,
    WaitResponse = 1,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActionType {
    Discard = 0,
    Chi = 1,
    Pon = 2,
    Daiminkan = 3,
    Ron = 4,
    Riichi = 5,
    Tsumo = 6,
    Pass = 7,
    Ankan = 8,
    Kakan = 9,
    KyushuKyuhai = 10,
    Kita = 11,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Action {
    pub action_type: ActionType,
    pub tile: Option<u8>,
    pub consume_tiles: Vec<u8>,
    pub actor: Option<u8>,
}

impl Action {
    pub fn new(
        r#type: ActionType,
        tile: Option<u8>,
        consume_tiles: Vec<u8>,
        actor: Option<u8>,
    ) -> Self {
        let mut sorted_consume = consume_tiles;
        sorted_consume.sort();
        Self {
            action_type: r#type,
            tile,
            consume_tiles: sorted_consume,
            actor,
        }
    }

    pub fn to_mjai(&self) -> String {
        self.to_mjai_with_rule(&GameRule::default_tenhou())
    }

    /// Zero-`serde_json` MJAI formatting for an action.
    pub fn to_mjai_with_rule(&self, rule: &GameRule) -> String {
        let type_str = match self.action_type {
            ActionType::Discard => "dahai",
            ActionType::Chi => "chi",
            ActionType::Pon => "pon",
            ActionType::Daiminkan => "daiminkan",
            ActionType::Ankan => "ankan",
            ActionType::Kakan => "kakan",
            ActionType::Riichi => "reach",
            ActionType::Tsumo | ActionType::Ron => "hora",
            ActionType::KyushuKyuhai => "ryukyoku",
            ActionType::Kita => "kita",
            ActionType::Pass => "none",
        };

        let mut out = String::with_capacity(64);
        out.push('{');
        if let Some(actor) = self.actor {
            let _ = write!(out, "\"actor\":{actor},");
        }
        if !self.consume_tiles.is_empty() {
            out.push_str("\"consumed\":[");
            for (i, &t) in self.consume_tiles.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('"');
                out.push_str(&tid_to_mjai_with_rule(t, rule));
                out.push('"');
            }
            out.push_str("],");
        }
        if let Some(t) = self.tile
            && self.action_type != ActionType::Tsumo
            && self.action_type != ActionType::Ron
            && self.action_type != ActionType::Riichi
        {
            out.push_str("\"pai\":\"");
            out.push_str(&tid_to_mjai_with_rule(t, rule));
            out.push_str("\",");
        }
        let _ = write!(out, "\"type\":\"{type_str}\"}}");
        out
    }

    /// Resolve an abbreviated kakan against a legal candidate.
    pub fn resolve_kakan(&self, legal: &Self) -> Option<Self> {
        if self.action_type != ActionType::Kakan
            || legal.action_type != ActionType::Kakan
            || (self.tile.is_none() && self.consume_tiles.is_empty())
            || self.tile.is_some_and(|tile| legal.tile != Some(tile))
            || (!self.consume_tiles.is_empty() && self.consume_tiles != legal.consume_tiles)
        {
            return None;
        }
        Some(legal.clone())
    }

    pub fn repr(&self) -> String {
        format!(
            "Action(action_type={:?}, tile={:?}, consume_tiles={:?}, actor={:?})",
            self.action_type, self.tile, self.consume_tiles, self.actor
        )
    }

    pub fn encode(&self) -> ArenaResult<i32> {
        match self.action_type {
            ActionType::Discard => {
                if let Some(tile) = self.tile {
                    Ok((tile as i32) / 4)
                } else {
                    Err(ArenaError::InvalidAction {
                        message: "Discard action requires a tile".to_string(),
                    })
                }
            }
            ActionType::Riichi => Ok(37),
            ActionType::Chi => {
                if let Some(target) = self.tile {
                    let target_34 = (target as i32) / 4;
                    let mut tiles_34: Vec<i32> =
                        self.consume_tiles.iter().map(|&x| (x as i32) / 4).collect();
                    tiles_34.push(target_34);
                    tiles_34.sort();
                    tiles_34.dedup();
                    if tiles_34.len() != 3 {
                        return Err(ArenaError::InvalidAction {
                            message: format!(
                                "Invalid Chi tiles: target={target}, consumed={:?}",
                                self.consume_tiles
                            ),
                        });
                    }
                    if target_34 == tiles_34[0] {
                        Ok(38)
                    } else if target_34 == tiles_34[1] {
                        Ok(39)
                    } else {
                        Ok(40)
                    }
                } else {
                    Err(ArenaError::InvalidAction {
                        message: "Chi action requires a target tile".to_string(),
                    })
                }
            }
            ActionType::Pon => Ok(41),
            ActionType::Daiminkan => {
                if let Some(tile) = self.tile {
                    Ok(42 + (tile as i32) / 4)
                } else {
                    Err(ArenaError::InvalidAction {
                        message: "Daiminkan action requires a tile".to_string(),
                    })
                }
            }
            ActionType::Ankan | ActionType::Kakan => {
                if let Some(first) = self.consume_tiles.first() {
                    Ok(42 + (*first as i32) / 4)
                } else {
                    Err(ArenaError::InvalidAction {
                        message: "Ankan/Kakan action requires consumed tiles".to_string(),
                    })
                }
            }
            ActionType::Ron | ActionType::Tsumo => Ok(79),
            ActionType::KyushuKyuhai => Ok(80),
            ActionType::Pass => Ok(81),
            ActionType::Kita => Err(ArenaError::InvalidAction {
                message: "Kita action is not valid in 4-player mode".to_string(),
            }),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionEncoder {
    FourPlayer,
    ThreePlayer,
}

impl ActionEncoder {
    #[inline]
    pub const fn from_num_players(n: u8) -> Self {
        match n {
            3 => Self::ThreePlayer,
            _ => Self::FourPlayer,
        }
    }

    #[inline]
    pub const fn action_space_size(&self) -> usize {
        self.action_space_size_with_aka(false)
    }

    #[inline]
    pub const fn action_space_size_with_aka(&self, preserve_aka: bool) -> usize {
        match self {
            Self::FourPlayer => ACTION_SPACE_4P,
            Self::ThreePlayer => {
                if preserve_aka {
                    ACTION_SPACE_3P_AKA
                } else {
                    ACTION_SPACE_3P
                }
            }
        }
    }

    pub fn encode(&self, action: &Action) -> ArenaResult<i32> {
        match self {
            Self::FourPlayer => action.encode(),
            Self::ThreePlayer => Self::encode_3p(action),
        }
    }

    pub fn encode_with_rule(
        &self,
        action: &Action,
        rule: &GameRule,
        preserve_aka: bool,
    ) -> ArenaResult<i32> {
        if preserve_aka
            && action.action_type == ActionType::Discard
            && let Some(tile) = action.tile
            && rule.is_aka_tile(tile)
        {
            match (self, tile / 4) {
                (Self::FourPlayer, 4) => return Ok(34),
                (Self::FourPlayer, 13) => return Ok(35),
                (Self::FourPlayer, 22) => return Ok(36),
                (Self::ThreePlayer, 13) => return Ok(60),
                (Self::ThreePlayer, 22) => return Ok(61),
                _ => {}
            }
        }
        self.encode(action)
    }

    fn encode_3p(action: &Action) -> ArenaResult<i32> {
        match action.action_type {
            ActionType::Discard => {
                if let Some(tile) = action.tile {
                    let tile_type = (tile / 4) as usize;
                    if tile_type >= 34 {
                        return Err(ArenaError::InvalidAction {
                            message: format!("Invalid tile type {tile_type} for 3P encode"),
                        });
                    }
                    let compact = TILE34_TO_COMPACT[tile_type];
                    if compact == 255 {
                        return Err(ArenaError::InvalidAction {
                            message: format!(
                                "Tile type {tile_type} (manzu 2-8) is not valid in 3P mode"
                            ),
                        });
                    }
                    Ok(compact as i32)
                } else {
                    Err(ArenaError::InvalidAction {
                        message: "Discard action requires a tile".to_string(),
                    })
                }
            }
            ActionType::Riichi => Ok(27),
            ActionType::Chi => Err(ArenaError::InvalidAction {
                message: "Chi is not allowed in 3P mode".to_string(),
            }),
            ActionType::Pon => Ok(28),
            ActionType::Daiminkan => {
                if let Some(tile) = action.tile {
                    let tile_type = (tile / 4) as usize;
                    if tile_type >= 34 {
                        return Err(ArenaError::InvalidAction {
                            message: format!("Invalid tile type {tile_type} for 3P encode"),
                        });
                    }
                    let compact = TILE34_TO_COMPACT[tile_type];
                    if compact == 255 {
                        return Err(ArenaError::InvalidAction {
                            message: format!(
                                "Tile type {tile_type} (manzu 2-8) is not valid in 3P mode"
                            ),
                        });
                    }
                    Ok(29 + compact as i32)
                } else {
                    Err(ArenaError::InvalidAction {
                        message: "Daiminkan action requires a tile".to_string(),
                    })
                }
            }
            ActionType::Ankan | ActionType::Kakan => {
                if let Some(first) = action.consume_tiles.first() {
                    let tile_type = (*first / 4) as usize;
                    if tile_type >= 34 {
                        return Err(ArenaError::InvalidAction {
                            message: format!("Invalid tile type {tile_type} for 3P encode"),
                        });
                    }
                    let compact = TILE34_TO_COMPACT[tile_type];
                    if compact == 255 {
                        return Err(ArenaError::InvalidAction {
                            message: format!(
                                "Tile type {tile_type} (manzu 2-8) is not valid in 3P mode"
                            ),
                        });
                    }
                    Ok(29 + compact as i32)
                } else {
                    Err(ArenaError::InvalidAction {
                        message: "Ankan/Kakan action requires consumed tiles".to_string(),
                    })
                }
            }
            ActionType::Ron | ActionType::Tsumo => Ok(56),
            ActionType::KyushuKyuhai => Ok(57),
            ActionType::Pass => Ok(58),
            ActionType::Kita => Ok(59),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(transparent)]
pub struct Action3P(pub Action);

impl Deref for Action3P {
    type Target = Action;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Action3P {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<Action3P> for Action {
    #[inline]
    fn from(a: Action3P) -> Self {
        a.0
    }
}

impl Action3P {
    pub fn from_action(action: Action) -> Self {
        Action3P(action)
    }

    pub fn encode(&self) -> ArenaResult<i32> {
        ActionEncoder::ThreePlayer.encode(&self.0)
    }

    pub fn repr(&self) -> String {
        format!(
            "Action3P(action_type={:?}, tile={:?}, consume_tiles={:?}, actor={:?})",
            self.0.action_type, self.0.tile, self.0.consume_tiles, self.0.actor
        )
    }
}
