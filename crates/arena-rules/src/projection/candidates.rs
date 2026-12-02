use super::{
    Sources,
    native::{Choice, Frame, Tile, faces},
};
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct Catalog {
    pub own: Value,
    pub decision: Value,
    signature: Option<(String, Vec<Tile>, Option<Tile>)>,
    key: Option<(u32, Vec<Choice>, String)>,
    commands: HashMap<String, Value>,
    refs: HashMap<Tile, String>,
}
impl Catalog {
    pub fn update(
        &mut self,
        raw: usize,
        frame: &Frame,
        choices: Vec<Choice>,
        base: &Value,
        initial: usize,
        sources: &mut Sources,
    ) -> Result<(), &'static str> {
        let player = &frame.players[raw];
        let aka = frame.aka_counts;
        let signature = (
            frame.hand_key.clone(),
            player.concealed_ids.clone(),
            player.drawn_id,
        );
        if self.signature.as_ref() != Some(&signature) {
            self.refs.clear();
            let hand_id = sources.fresh_id()?;
            let mut tile = |id: Tile| -> Result<Value, &'static str> {
                let reference = sources.fresh_id()?;
                self.refs.insert(id, reference.clone());
                Ok(json!({"ref": reference, "tile": id.face(aka)}))
            };
            let concealed = player
                .concealed_ids
                .iter()
                .map(|id| tile(*id))
                .collect::<Result<Vec<_>, _>>()?;
            let drawn = player.drawn_id.map(tile).transpose()?;
            self.own = json!({"handViewId": hand_id, "concealed": concealed, "drawn": drawn});
            self.signature = Some(signature);
        }
        if choices.is_empty() {
            self.decision = Value::Null;
            self.key = None;
            self.commands.clear();
            return Ok(());
        }
        let key = (
            frame.revision,
            choices.clone(),
            self.own["handViewId"]
                .as_str()
                .ok_or("missing hand ID")?
                .to_owned(),
        );
        if self.key.as_ref() == Some(&key) {
            return Ok(());
        }
        self.commands.clear();
        let n = frame.players.len();
        let viewer = (raw + initial) % n;
        let reference = |tile: Tile| {
            self.refs
                .get(&tile)
                .cloned()
                .ok_or("missing physical hand reference")
        };
        let river_target = |choice: &Choice| -> Result<Value, &'static str> {
            let source = choice
                .source_seat
                .filter(|seat| *seat < n)
                .ok_or("missing candidate source")?;
            let seat = (source + initial) % n;
            let river = base["seats"][seat]["river"]
                .as_array()
                .and_then(|r| r.last())
                .ok_or("missing candidate river target")?;
            if river["tile"]
                != choice
                    .source_tile_id
                    .ok_or("missing candidate source tile")?
                    .face(aka)
                || !river["calledBy"].is_null()
            {
                return Err("invalid candidate river target");
            }
            Ok(json!({"kind":"RiverTile","seatId":seat,"riverId":river["riverId"]}))
        };
        let mut actions = Vec::with_capacity(choices.len());
        for choice in &choices {
            let action_id = sources.fresh_id()?;
            self.commands.insert(
                action_id.clone(),
                json!({"revision":frame.revision,"seat":raw,"candidateId":choice.id}),
            );
            let mut action = json!({"actionId":action_id,"kind":choice.kind});
            match choice.kind.as_str() {
                "Discard" | "RiichiDiscard" | "Kita" => {
                    let tile = choice.tile_id.ok_or("missing candidate tile")?;
                    action["tileRef"] = json!(reference(tile)?);
                    action["tile"] = json!(tile.face(aka));
                    if choice.kind != "Kita" {
                        action["fromDraw"] = json!(Some(tile) == player.drawn_id);
                    }
                }
                "Tsumo" => {
                    action["tileRef"] =
                        json!(reference(player.drawn_id.ok_or("missing winning draw")?)?)
                }
                "AbortNine" | "Pass" => (),
                "Ron" => {
                    action["target"] = if !base["pendingKita"].is_null() {
                        let p = &base["pendingKita"];
                        json!({"kind":"Kita","seatId":p["seatId"],"extractionId":p["extractionId"]})
                    } else if !base["pendingKan"].is_null() {
                        let p = &base["pendingKan"];
                        json!({"kind":"Kan","seatId":p["seatId"],"kanId":p["kanId"]})
                    } else {
                        river_target(choice)?
                    }
                }
                "Chi" | "Pon" | "KanOpen" | "KanClosed" | "KanAdded" => {
                    action["consumeRefs"] = json!(
                        choice
                            .consume_ids
                            .iter()
                            .map(|id| reference(*id))
                            .collect::<Result<Vec<_>, _>>()?
                    );
                    if choice.kind == "KanAdded" {
                        let tile = choice.tile_id.ok_or("missing added kan tile")?;
                        let index = player
                            .melds
                            .iter()
                            .position(|m| {
                                m.kind == "Pon"
                                    && m.tile_ids
                                        .first()
                                        .is_some_and(|id| id.kind() == tile.kind())
                            })
                            .ok_or("missing candidate pon target")?;
                        action["tile"] = json!(tile.face(aka));
                        action["target"] = json!({"kind":"Meld","seatId":viewer,"meldId":base["seats"][viewer]["melds"][index]["meldId"]});
                    } else {
                        let mut tiles = choice.consume_ids.clone();
                        if choice.kind != "KanClosed" {
                            let source = choice.source_tile_id.ok_or("missing meld source tile")?;
                            tiles.push(source);
                            if choice.kind == "Chi" {
                                tiles.sort();
                            }
                            action["calledIndex"] = json!(
                                tiles
                                    .iter()
                                    .position(|id| *id == source)
                                    .ok_or("missing called tile")?
                            );
                            action["target"] = river_target(choice)?;
                        }
                        action["tiles"] = json!(faces(&tiles, aka));
                    }
                }
                _ => return Err("unknown engine candidate"),
            }
            actions.push(action);
        }
        self.decision = json!({"decisionId":sources.fresh_id()?,"kind":if frame.response_window {"Respond"} else {"OwnTurn"},"actions":actions});
        self.key = Some(key);
        Ok(())
    }

    pub fn reference(&self, tile: Tile) -> Result<String, &'static str> {
        self.refs
            .get(&tile)
            .cloned()
            .ok_or("missing physical hand reference")
    }

    pub fn resolve(&self, selection: &Value) -> Result<Value, &'static str> {
        if selection["decisionId"] != self.decision["decisionId"] {
            return Err("stale-decision");
        }
        self.commands
            .get(selection["actionId"].as_str().ok_or("invalid-command")?)
            .cloned()
            .ok_or("invalid-action")
    }
}
