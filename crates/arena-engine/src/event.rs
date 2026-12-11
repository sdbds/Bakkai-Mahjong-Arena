//! Typed zero-JSON `EngineEvent` stream with lazy MJAI rendering and O(1) `EventWord32` packing.

use std::fmt::Write;

use arena_lut::bitpack::{DrawReason, EventOpcode, EventWord32, MeldKindCompact, MeldPack32};
use arena_lut::parser::tid_to_mjai_with_rule;
use arena_lut::rule::GameRule;
use serde::{Deserialize, Serialize};

/// Lossless, zero-JSON event emitted by `GameState4P` and `GameState3P`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EngineEvent {
    StartGame,
    StartKyoku {
        bakaze: u8, // 0=E, 1=S, 2=W, 3=N
        kyoku: u8,  // 1..=4
        honba: u8,
        kyotaku: u32,
        oya: u8,
        dora_marker: u8,
        scores: [i32; 4],
        tehais: [Vec<u8>; 4],
        num_players: u8,
    },
    Tsumo {
        actor: u8,
        pai: u8,
        rinshan: bool,
    },
    Dahai {
        actor: u8,
        pai: u8,
        tsumogiri: bool,
        riichi: bool,
    },
    Chi {
        actor: u8,
        target: u8,
        pai: u8,
        consumed: [u8; 2],
    },
    Pon {
        actor: u8,
        target: u8,
        pai: u8,
        consumed: [u8; 2],
    },
    Daiminkan {
        actor: u8,
        target: u8,
        pai: u8,
        consumed: [u8; 3],
    },
    Ankan {
        actor: u8,
        pai: u8,
        consumed: [u8; 4],
    },
    Kakan {
        actor: u8,
        pai: u8,
        consumed: [u8; 3],
        #[serde(default)]
        source_seat: Option<u8>,
    },
    Kita {
        actor: u8,
        pai: u8,
    },
    Reach {
        actor: u8,
    },
    ReachAccepted {
        actor: u8,
    },
    Dora {
        dora_marker: u8,
    },
    Hora {
        actor: u8,
        target: u8,
        #[serde(default)]
        win_tile: u8,
        tsumo: bool,
        deltas: [i32; 4],
        ura_markers: Vec<u8>,
        num_players: u8,
    },
    Ryukyoku {
        reason: String,
        draw_reason: DrawReason,
        deltas: [i32; 4],
        num_players: u8,
    },
    EndKyoku,
    EndGame {
        deltas: [i32; 4],
        scores: [i32; 4],
        num_players: u8,
    },
}

impl EngineEvent {
    /// Pack into a compact 32-bit `EventWord32` when representable on the wire.
    pub fn to_event_word32(&self, rule: &GameRule, num_players: u8) -> Option<EventWord32> {
        match *self {
            Self::StartKyoku {
                bakaze,
                kyoku,
                honba,
                kyotaku,
                oya,
                dora_marker,
                ..
            } => Some(EventWord32::kyoku_start(
                oya,
                dora_marker,
                bakaze,
                kyoku.saturating_sub(1),
                u16::from(honba),
                kyotaku.min(127) as u16,
            )),
            Self::Tsumo {
                actor,
                pai,
                rinshan,
            } => Some(EventWord32::tsumo(actor, pai, rinshan)),
            Self::Dahai {
                actor,
                pai,
                tsumogiri,
                riichi,
            } => Some(EventWord32::dahai(actor, pai, tsumogiri, riichi, 0, 0, 0)),
            Self::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                let mp = MeldPack32::pack_physical(
                    MeldKindCompact::Chi,
                    actor,
                    num_players,
                    Some(target),
                    Some(pai),
                    &consumed,
                    rule,
                    0,
                )
                .ok()?;
                Some(EventWord32::meld(actor, pai, mp))
            }
            Self::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                let mp = MeldPack32::pack_physical(
                    MeldKindCompact::Pon,
                    actor,
                    num_players,
                    Some(target),
                    Some(pai),
                    &consumed,
                    rule,
                    0,
                )
                .ok()?;
                Some(EventWord32::meld(actor, pai, mp))
            }
            Self::Daiminkan {
                actor,
                target,
                pai,
                consumed,
            } => {
                let mp = MeldPack32::pack_physical(
                    MeldKindCompact::Daiminkan,
                    actor,
                    num_players,
                    Some(target),
                    Some(pai),
                    &consumed,
                    rule,
                    0,
                )
                .ok()?;
                Some(EventWord32::meld(actor, pai, mp))
            }
            Self::Ankan {
                actor,
                pai,
                consumed,
            } => {
                let mp = MeldPack32::pack_physical(
                    MeldKindCompact::Ankan,
                    actor,
                    num_players,
                    None,
                    None,
                    &consumed,
                    rule,
                    0,
                )
                .ok()?;
                Some(EventWord32::meld(actor, pai, mp))
            }
            Self::Kakan {
                actor,
                pai,
                consumed,
                source_seat,
            } => {
                let mp = MeldPack32::pack_physical(
                    MeldKindCompact::Kakan,
                    actor,
                    num_players,
                    source_seat,
                    Some(pai),
                    &consumed,
                    rule,
                    0,
                )
                .ok()?;
                Some(EventWord32::meld(actor, pai, mp))
            }
            Self::Kita { actor, pai } => Some(EventWord32::kita(actor, pai, false, 0)),
            Self::Dora { dora_marker } => Some(EventWord32::dora(dora_marker)),
            Self::ReachAccepted { actor } => Some(EventWord32::riichi_accepted(actor)),
            Self::Hora {
                actor, win_tile, ..
            } => Some(EventWord32::hora(actor, win_tile, 0)),
            Self::Ryukyoku { draw_reason, .. } => Some(EventWord32::ryukyoku(0, draw_reason)),
            Self::StartGame | Self::Reach { .. } | Self::EndKyoku | Self::EndGame { .. } => None,
        }
    }

    /// Mask hidden opponent information for `viewer` (`Some(seat)`), or omniscient (`None`),
    /// and render directly to an exact MJAI JSON line with zero `serde_json` overhead.
    pub fn render_mjai(&self, viewer: Option<u8>, rule: &GameRule) -> String {
        let mut s = String::with_capacity(96);
        match self {
            Self::StartGame => s.push_str("{\"type\":\"start_game\"}"),
            Self::StartKyoku {
                bakaze,
                kyoku,
                honba,
                kyotaku,
                oya,
                dora_marker,
                scores,
                tehais,
                num_players,
            } => {
                let np = usize::from(*num_players);
                let bakaze_str = match bakaze % 4 {
                    0 => "E",
                    1 => "S",
                    2 => "W",
                    _ => "N",
                };
                let dora_str = tid_to_mjai_with_rule(*dora_marker, rule);
                let _ = write!(
                    s,
                    "{{\"bakaze\":\"{bakaze_str}\",\"dora_marker\":\"{dora_str}\",\"honba\":{honba},\"kyoku\":{kyoku},\"kyotaku\":{kyotaku},\"oya\":{oya},\"scores\":["
                );
                for (i, &sc) in scores.iter().take(np).enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    let _ = write!(s, "{sc}");
                }
                s.push_str("],\"tehais\":[");
                for (i, tehai) in tehais.iter().take(np).enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    s.push('[');
                    let hide = viewer.is_some_and(|v| usize::from(v) != i);
                    for (j, &t) in tehai.iter().enumerate() {
                        if j > 0 {
                            s.push(',');
                        }
                        if hide {
                            s.push_str("\"?\"");
                        } else {
                            let _ = write!(s, "\"{}\"", tid_to_mjai_with_rule(t, rule));
                        }
                    }
                    s.push(']');
                }
                s.push_str("],\"type\":\"start_kyoku\"}");
            }
            Self::Tsumo { actor, pai, .. } => {
                let hide = viewer.is_some_and(|v| v != *actor);
                if hide {
                    let _ = write!(s, "{{\"actor\":{actor},\"pai\":\"?\",\"type\":\"tsumo\"}}");
                } else {
                    let p = tid_to_mjai_with_rule(*pai, rule);
                    let _ = write!(
                        s,
                        "{{\"actor\":{actor},\"pai\":\"{p}\",\"type\":\"tsumo\"}}"
                    );
                }
            }
            Self::Dahai {
                actor,
                pai,
                tsumogiri,
                ..
            } => {
                let p = tid_to_mjai_with_rule(*pai, rule);
                let _ = write!(
                    s,
                    "{{\"actor\":{actor},\"pai\":\"{p}\",\"tsumogiri\":{tsumogiri},\"type\":\"dahai\"}}"
                );
            }
            Self::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                let p = tid_to_mjai_with_rule(*pai, rule);
                let c0 = tid_to_mjai_with_rule(consumed[0], rule);
                let c1 = tid_to_mjai_with_rule(consumed[1], rule);
                let _ = write!(
                    s,
                    "{{\"actor\":{actor},\"consumed\":[\"{c0}\",\"{c1}\"],\"pai\":\"{p}\",\"target\":{target},\"type\":\"chi\"}}"
                );
            }
            Self::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                let p = tid_to_mjai_with_rule(*pai, rule);
                let c0 = tid_to_mjai_with_rule(consumed[0], rule);
                let c1 = tid_to_mjai_with_rule(consumed[1], rule);
                let _ = write!(
                    s,
                    "{{\"actor\":{actor},\"consumed\":[\"{c0}\",\"{c1}\"],\"pai\":\"{p}\",\"target\":{target},\"type\":\"pon\"}}"
                );
            }
            Self::Daiminkan {
                actor,
                target,
                pai,
                consumed,
            } => {
                let p = tid_to_mjai_with_rule(*pai, rule);
                let c0 = tid_to_mjai_with_rule(consumed[0], rule);
                let c1 = tid_to_mjai_with_rule(consumed[1], rule);
                let c2 = tid_to_mjai_with_rule(consumed[2], rule);
                let _ = write!(
                    s,
                    "{{\"actor\":{actor},\"consumed\":[\"{c0}\",\"{c1}\",\"{c2}\"],\"pai\":\"{p}\",\"target\":{target},\"type\":\"daiminkan\"}}"
                );
            }
            Self::Ankan {
                actor,
                pai,
                consumed,
            } => {
                let p = tid_to_mjai_with_rule(*pai, rule);
                let c0 = tid_to_mjai_with_rule(consumed[0], rule);
                let c1 = tid_to_mjai_with_rule(consumed[1], rule);
                let c2 = tid_to_mjai_with_rule(consumed[2], rule);
                let c3 = tid_to_mjai_with_rule(consumed[3], rule);
                let _ = write!(
                    s,
                    "{{\"actor\":{actor},\"consumed\":[\"{c0}\",\"{c1}\",\"{c2}\",\"{c3}\"],\"pai\":\"{p}\",\"type\":\"ankan\"}}"
                );
            }
            Self::Kakan {
                actor,
                pai,
                consumed,
                ..
            } => {
                let p = tid_to_mjai_with_rule(*pai, rule);
                let c0 = tid_to_mjai_with_rule(consumed[0], rule);
                let c1 = tid_to_mjai_with_rule(consumed[1], rule);
                let c2 = tid_to_mjai_with_rule(consumed[2], rule);
                let _ = write!(
                    s,
                    "{{\"actor\":{actor},\"consumed\":[\"{c0}\",\"{c1}\",\"{c2}\"],\"pai\":\"{p}\",\"type\":\"kakan\"}}"
                );
            }
            Self::Kita { actor, pai } => {
                let p = tid_to_mjai_with_rule(*pai, rule);
                let _ = write!(s, "{{\"actor\":{actor},\"pai\":\"{p}\",\"type\":\"kita\"}}");
            }
            Self::Reach { actor } => {
                let _ = write!(s, "{{\"actor\":{actor},\"type\":\"reach\"}}");
            }
            Self::ReachAccepted { actor } => {
                let _ = write!(s, "{{\"actor\":{actor},\"type\":\"reach_accepted\"}}");
            }
            Self::Dora { dora_marker } => {
                let p = tid_to_mjai_with_rule(*dora_marker, rule);
                let _ = write!(s, "{{\"dora_marker\":\"{p}\",\"type\":\"dora\"}}");
            }
            Self::Hora {
                actor,
                target,
                win_tile,
                tsumo,
                deltas,
                ura_markers,
                num_players,
            } => {
                let np = usize::from(*num_players);
                let _ = write!(s, "{{\"actor\":{actor},\"deltas\":[");
                for (i, &d) in deltas.iter().take(np).enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    let _ = write!(s, "{d}");
                }
                let pai = tid_to_mjai_with_rule(*win_tile, rule);
                let _ = write!(s, "],\"pai\":\"{pai}\",\"target\":{target},");
                if *tsumo {
                    s.push_str("\"tsumo\":true,");
                }
                s.push_str("\"type\":\"hora\",\"ura_markers\":[");
                for (i, &u) in ura_markers.iter().enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    let _ = write!(s, "\"{}\"", tid_to_mjai_with_rule(u, rule));
                }
                s.push_str("]}");
            }
            Self::Ryukyoku {
                reason,
                deltas,
                num_players,
                ..
            } => {
                let np = usize::from(*num_players);
                s.push_str("{\"deltas\":[");
                for (i, &d) in deltas.iter().take(np).enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    let _ = write!(s, "{d}");
                }
                let _ = write!(s, "],\"reason\":\"{reason}\",\"type\":\"ryukyoku\"}}");
            }
            Self::EndKyoku => s.push_str("{\"type\":\"end_kyoku\"}"),
            Self::EndGame {
                deltas,
                scores,
                num_players,
            } => {
                if viewer.is_some() {
                    // Strict minimal MJAI `end_game` for live Mortal/libriichi bots.
                    s.push_str("{\"type\":\"end_game\"}");
                } else {
                    let np = usize::from(*num_players);
                    s.push_str("{\"deltas\":[");
                    for (i, &d) in deltas.iter().take(np).enumerate() {
                        if i > 0 {
                            s.push(',');
                        }
                        let _ = write!(s, "{d}");
                    }
                    s.push_str("],\"scores\":[");
                    for (i, &sc) in scores.iter().take(np).enumerate() {
                        if i > 0 {
                            s.push(',');
                        }
                        let _ = write!(s, "{sc}");
                    }
                    s.push_str("],\"type\":\"end_game\"}");
                }
            }
        }
        s
    }

    #[inline]
    pub fn opcode_hint(&self) -> Option<EventOpcode> {
        match self {
            Self::StartKyoku { .. } => Some(EventOpcode::KyokuStart),
            Self::Tsumo { rinshan: false, .. } => Some(EventOpcode::Tsumo),
            Self::Tsumo { rinshan: true, .. } => Some(EventOpcode::RinshanTsumo),
            Self::Dahai { .. } => Some(EventOpcode::Dahai),
            Self::Chi { .. } => Some(EventOpcode::Chi),
            Self::Pon { .. } => Some(EventOpcode::Pon),
            Self::Daiminkan { .. } => Some(EventOpcode::Daiminkan),
            Self::Ankan { .. } => Some(EventOpcode::Ankan),
            Self::Kakan { .. } => Some(EventOpcode::Kakan),
            Self::Kita { .. } => Some(EventOpcode::Kita),
            Self::Dora { .. } => Some(EventOpcode::Dora),
            Self::ReachAccepted { .. } => Some(EventOpcode::RiichiAccepted),
            Self::Hora { .. } => Some(EventOpcode::Hora),
            Self::Ryukyoku { .. } => Some(EventOpcode::Ryukyoku),
            _ => None,
        }
    }
}
