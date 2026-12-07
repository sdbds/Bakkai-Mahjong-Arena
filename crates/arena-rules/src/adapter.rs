use crate::{
    game::Game,
    projection::{Batch, Projector, Sources},
};
use serde_json::{Value, json};

pub struct RulesAdapter {
    pub(crate) game: Option<Game>,
    pub(crate) projector: Option<Projector>,
    started: bool,
    recording_seed: Option<String>,
}
pub struct Submission {
    pub receipt: Value,
    pub transition: Option<Batch>,
}
impl Submission {
    fn rejected(reason: &'static str) -> Self {
        Self {
            receipt: json!({"accepted":false,"reason":reason}),
            transition: None,
        }
    }
}
impl RulesAdapter {
    pub fn new(game: Game) -> Self {
        Self {
            game: Some(game),
            projector: None,
            started: false,
            recording_seed: None,
        }
    }
    pub fn recording(mode: &str, seed: &str) -> Result<Self, &'static str> {
        let mut adapter = Self::new(Game::new(mode, seed)?);
        adapter.recording_seed = Some(seed.to_ascii_lowercase());
        Ok(adapter)
    }
    pub fn recording_with_rule(
        mode: &str,
        round_mode: &str,
        seed: &str,
        rule: arena_lut::rule::GameRule,
    ) -> Result<Self, &'static str> {
        let mut adapter = Self::new(Game::with_rule(mode, round_mode, seed, rule)?);
        adapter.recording_seed = Some(seed.to_ascii_lowercase());
        Ok(adapter)
    }
    pub fn game(&self) -> Option<&Game> {
        self.game.as_ref()
    }
    pub fn is_recording(&self) -> bool {
        self.recording_seed.is_some()
    }
    pub fn start(&mut self, sources: &mut Sources) -> Result<Batch, &'static str> {
        if self.started || self.game.is_none() {
            return Err("unavailable");
        }
        self.started = true;
        let result = (|| {
            let game = self.game.as_ref().ok_or("unavailable")?;
            let mut projector = if self.recording_seed.is_some() {
                Projector::new_recording(&game.mode, sources)?
            } else {
                Projector::new(&game.mode, sources)?
            };
            let menus = (0..game.state.num_players())
                .map(|seat| game.choices(seat))
                .collect::<Vec<_>>();
            let mut batch = projector.publish(&[game.read()], &menus, sources)?;
            if let Some(seed) = &self.recording_seed {
                batch.recording.insert(0,json!({"kind":"engine","setup":{"seedHex":seed,"seatDice":projector.seat_dice()}}));
            }
            self.projector = Some(projector);
            Ok(batch)
        })();
        if result.is_err() {
            self.dispose();
        }
        result
    }
    pub fn view_for(&self, seat: usize) -> Result<&Value, &'static str> {
        self.projector.as_ref().ok_or("unavailable")?.view_for(seat)
    }
    /// Exact recipient-owned missed-win state, in projected seat coordinates.
    /// No hidden hand or other recipient's private evidence is returned.
    pub fn own_win_flags_for(&self, seat: usize) -> Result<Value, &'static str> {
        let projector = self.projector.as_ref().ok_or("unavailable")?;
        let view = projector.view_for(seat)?;
        let n = view["seatCount"].as_u64().ok_or("invalid seat count")? as usize;
        let initial = projector.initial_dealer();
        let hand_id = view["hand"]["handId"]
            .as_str()
            .ok_or("missing recipient hand")?;
        if view["viewerSeat"].as_u64() != Some(seat as u64) {
            return Err("invalid recipient binding");
        }
        if seat >= n {
            return Err("invalid recipient seat");
        }
        let raw = (seat + n - initial) % n;
        let game = self.game.as_ref().ok_or("unavailable")?;
        crate::game::with_state!(game, state, {
            let own = state.players.get(raw).ok_or("invalid recipient seat")?;
            Ok(
                json!({"viewerSeat":seat,"handId":hand_id,"temporaryMissedRon":own.missed_agari_doujun,"riichiPass":own.missed_agari_riichi}),
            )
        })
    }
    pub fn engine_frame(&self) -> Result<Value, &'static str> {
        Ok(self.game.as_ref().ok_or("unavailable")?.read())
    }
    /// Trusted replicas also commit to submitted but unresolved calls, not just public progress.
    pub fn replica_state(&self) -> Result<Value, &'static str> {
        Ok(self.game.as_ref().ok_or("unavailable")?.replica_state())
    }
    pub fn submit_for(
        &mut self,
        seat: usize,
        selection: &Value,
        sources: &mut Sources,
    ) -> Submission {
        let Some(projector) = self.projector.as_mut() else {
            return Submission::rejected("unavailable");
        };
        let command = match projector.resolve(seat, selection) {
            Ok(command) => command,
            Err(reason) => return Submission::rejected(reason),
        };
        let result = (|| {
            let action_index = projector.view_for(seat)?["decision"]["actions"]
                .as_array()
                .and_then(|a| {
                    a.iter()
                        .position(|a| a["actionId"] == selection["actionId"])
                })
                .ok_or("missing selected action")?;
            let game = self.game.as_mut().ok_or("unavailable")?;
            let before = game.read();
            let revision = command["revision"]
                .as_u64()
                .ok_or("invalid internal command")? as u32;
            let raw = command["seat"].as_u64().ok_or("invalid internal command")? as u8;
            let outcome = game.submit(
                revision,
                raw,
                command["candidateId"]
                    .as_str()
                    .ok_or("invalid internal command")?,
            )?;
            if outcome["accepted"] != true {
                if game.read() != before {
                    return Err("rejected engine input changed authority");
                }
                return Ok(Submission::rejected("invalid-action"));
            }
            let menus = (0..game.state.num_players())
                .map(|seat| game.choices(seat))
                .collect::<Vec<_>>();
            let mut batch = projector.publish(
                outcome["frames"]
                    .as_array()
                    .ok_or("missing engine frames")?,
                &menus,
                sources,
            )?;
            if self.recording_seed.is_some() {
                batch.recording.insert(0, json!({"kind":"input","command":{"command":command,"seatId":seat,"actionIndex":action_index}}));
            }
            Ok(Submission {
                receipt: json!({"accepted":true,"reason":null}),
                transition: Some(batch),
            })
        })();
        match result {
            Ok(out) => out,
            Err(_) => {
                self.dispose();
                Submission::rejected("unavailable")
            }
        }
    }
    pub fn dispose(&mut self) {
        self.game = None;
        self.projector = None;
        self.started = true;
    }
}

#[cfg(test)]
mod own_win_flags_tests {
    use super::*;
    use arena_engine::variant::GameStateVariant;
    #[test]
    fn own_flags_map_raw_seats_and_are_bound_to_current_recipient_hand() {
        let mut game = Game::new("yonma", "000000000000002a").unwrap();
        if let GameStateVariant::FourPlayer(state) = &mut game.state {
            state.players[0].missed_agari_doujun = true;
            state.players[0].missed_agari_riichi = true;
            state.players[2].missed_agari_doujun = false;
        }
        let mut adapter = RulesAdapter::new(game);
        assert!(adapter.own_win_flags_for(0).is_err());
        let mut counter = 0u64;
        let mut sources = Sources::new(
            move || {
                counter += 1;
                format!("00000000-0000-4000-8000-{counter:012x}")
            },
            || 1,
        );
        adapter.start(&mut sources).unwrap();
        assert_eq!(adapter.view_for(0).unwrap()["initialDealerSeat"], 1);
        let own = adapter.own_win_flags_for(1).unwrap();
        assert_eq!(own["temporaryMissedRon"], true);
        assert_eq!(own["riichiPass"], true);
        assert_eq!(own["viewerSeat"], 1);
        assert_eq!(
            own["handId"],
            adapter.view_for(1).unwrap()["hand"]["handId"]
        );
        assert_eq!(
            adapter.own_win_flags_for(3).unwrap()["temporaryMissedRon"],
            false
        );
        assert!(adapter.own_win_flags_for(4).is_err());
        adapter.dispose();
        assert!(adapter.own_win_flags_for(1).is_err());
    }
}
