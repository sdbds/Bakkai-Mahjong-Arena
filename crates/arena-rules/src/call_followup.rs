use crate::{
    notation::{Face, MeldKind, MeldNotation, TileHand, parse_meld},
    profiles::Mode,
};
use arena_engine::replay_types::MjaiEvent;
use arena_engine::state_3p::legal_actions::GameState3PLegalActions;
use arena_engine::state_4p::legal_actions::GameStateLegalActions;
use arena_engine::variant::GameStateVariant;
use arena_lut::{
    action::ActionType,
    parser::{mjai_to_tid, tid_to_mjai},
    rule::GameRule,
};
use serde_json::json;
use std::collections::BTreeSet;

fn mjai(tile: Face) -> String {
    tid_to_mjai(tile.kind() * 4 + u8::from(tile.suit() < 3 && tile.rank() == 5))
}

/// Simulate only the caller's public call and own tiles. The engine owns kuikae.
pub fn legal_discards(hand: &TileHand, call: &MeldNotation) -> Result<Vec<Face>, &'static str> {
    if !matches!(call.kind, MeldKind::Chi | MeldKind::Pon)
        || (hand.mode() == Mode::Sanma && call.kind == MeldKind::Chi)
        || hand.riichi()
        || hand.drawn().is_some()
        || hand.post_call()
        || hand.tiles().len() + hand.melds().len() * 3 != 13
        || parse_meld(&call.notation)? != *call
    {
        return Err("unavailable call continuation");
    }
    hand.call(&call.notation)?;
    let called = call.called_index.ok_or("missing called tile")?;
    let consumed = call
        .tiles
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != called)
        .map(|(_, t)| mjai(*t))
        .collect::<Vec<_>>();
    let event: MjaiEvent = serde_json::from_value(json!({
        "type":if call.kind == MeldKind::Chi {"chi"} else {"pon"},
        "actor":0,"target":hand.mode().seat_count()-1,
        "pai":mjai(call.tiles[called]),"consumed":consumed
    }))
    .map_err(|_| "invalid call event")?;
    // MJAI represents equal normal copies with the same ID; use that mapping
    // on both sides of the engine event handler's exact-copy removal.
    let tiles = hand
        .tiles()
        .iter()
        .map(|t| mjai_to_tid(&mjai(*t)).ok_or("invalid call tile"))
        .collect::<Result<Vec<_>, _>>()?;
    let mut state = GameStateVariant::new(
        if hand.mode() == Mode::Sanma { 5 } else { 2 },
        true,
        Some(0),
        0,
        if hand.mode() == Mode::Sanma {
            GameRule::default_sanma_tenhou()
        } else {
            GameRule::default_tenhou()
        },
    );
    let actions = match &mut state {
        GameStateVariant::FourPlayer(s) => {
            s.players[0].hand = tiles;
            s.players[0].sync_cache();
            s.apply_mjai_event(event);
            s._get_legal_actions_internal(0)
        }
        GameStateVariant::ThreePlayer(s) => {
            s.players[0].hand = tiles;
            s.players[0].sync_cache();
            s.apply_mjai_event(event);
            s._get_legal_actions_internal(0)
        }
    };
    actions
        .into_iter()
        .filter(|a| a.action_type == ActionType::Discard)
        .map(|a| Face::from_physical(a.tile.ok_or("missing discard tile")?))
        .collect::<Result<BTreeSet<_>, _>>()
        .map(|tiles| tiles.into_iter().collect())
}
