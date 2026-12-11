use super::*;

impl Projector {
    pub(super) fn apply(
        &mut self,
        frame: &Frame,
        sources: &mut Sources,
    ) -> Result<(Value, Vec<PublicEvent>), &'static str> {
        if self.key.as_ref() != Some(&frame.hand_key) {
            self.key = Some(frame.hand_key.clone());
            self.ids.clear();
            self.added.clear();
            self.index = -1;
            self.base = Value::Null;
            self.pending_kita = Value::Null;
            self.pending_kan = Value::Null;
            self.ippatsu.fill(false);
            self.pending_kita_break_ippatsu = false;
            self.missed_doujun.fill(false);
            self.missed_riichi.fill(false);
            self.pending_dahai = None;
            self.first_cycle = true;
            self.waits_cache.fill(None);
            self.hint_cache.fill(None);
            let dice = [sources.roll_die()?, sources.roll_die()?];
            let dealer = self.seat(frame.round.dealer_seat);
            self.hand = serde_json::to_value(&frame.round).map_err(|_| "invalid round")?;
            self.hand["handId"] = json!(sources.fresh_id()?);
            self.hand["dealerSeat"] = json!(dealer);
            self.hand["opening"] = wall::opening_plan(self.n, dealer, self.seat_dice, dice)?;
        }
        let fresh: Vec<_> = frame
            .events
            .iter()
            .filter(|e| e.index > self.index)
            .collect();
        for event in &fresh {
            if event.mjai["type"] == "kakan" {
                let id = *event.physical_tile_ids.last().ok_or("missing added tile")?;
                let actor = event.mjai["actor"]
                    .as_u64()
                    .filter(|s| *s < self.n as u64)
                    .ok_or("invalid kan actor")? as usize;
                let meld = frame.players[actor]
                    .melds
                    .iter()
                    .find(|m| m.tile_ids.iter().any(|t| t.kind() == id.kind()))
                    .ok_or("added kan meld is missing")?;
                self.added.insert(meld.id.clone(), id);
            }
        }
        let mut hand = self.hand.clone();
        hand["riichiSticks"] = json!(frame.round.riichi_sticks);
        let hand_id = hand["handId"].clone();
        let aka = frame.aka_counts;
        let mut seats = Vec::with_capacity(self.n);
        for p in &frame.players {
            let seat = self.seat(p.seat);
            let riichi = match p.riichi_state.as_str() {
                "none" => "None",
                "pending" => "Pending",
                "established" => "Established",
                _ => return Err("invalid riichi state"),
            };
            let mut river = Vec::new();
            for r in &p.river {
                river.push(json!({"riverId":self.id(format!("river:{}:{}",p.seat,r.index),sources)?,"tile":r.tile_id.face(aka),"fromDraw":r.from_draw,"riichiDeclaration":r.riichi_declaration,"calledBy":r.called_by.map(|s|self.seat(s))}));
            }
            let melds = p
                .melds
                .iter()
                .map(|m| self.meld(m, frame, sources))
                .collect::<Result<Vec<_>, _>>()?;
            let mut north = Vec::new();
            for id in &p.north_ids {
                let mut entry = self.extraction(p.seat, *id, aka, sources)?;
                entry
                    .as_object_mut()
                    .ok_or("invalid extraction")?
                    .remove("seatId");
                north.push(entry);
            }
            seats.push(json!({"seatId":seat,"anchorIndex":seat,"wind":(p.seat+self.n-frame.round.dealer_seat)%self.n,
                "handCount":p.concealed_ids.len()+usize::from(p.drawn_id.is_some()),"hasDrawnTile":p.drawn_id.is_some(),"riichi":riichi,"river":river,"melds":melds,"northExtractions":north}));
        }
        let mut seats = rotate(seats, self.initial);
        let result = if let Some(r) = &frame.match_result {
            if r.scores.len() != self.n || r.ranks.len() != self.n {
                return Err("invalid match result");
            }
            let mut result = json!({"points":rotate(r.scores.clone(),self.initial),"rank":rotate(r.ranks.clone(),self.initial),"reason":"engine-complete"});
            if let Some(tenths) = crate::placement::Placement::for_seats(self.n)
                .and_then(|p| p.tenths(&r.scores, &r.ranks))
            {
                result["placementTenths"] = json!(rotate(tenths, self.initial));
            }
            result
        } else {
            Value::Null
        };
        let mut events = Vec::new();
        let mut reveals = Vec::new();
        let mut won = 0;
        let mut drawn = 0;
        for event in fresh {
            let raw = &event.mjai;
            let ids = &event.physical_tile_ids;
            let actor = raw
                .get("actor")
                .map(|v| {
                    v.as_u64()
                        .filter(|s| *s < self.n as u64)
                        .map(|s| s as usize)
                        .ok_or("invalid event actor")
                })
                .transpose()?;
            let seat = actor.map(|s| self.seat(s));
            let kind = raw["type"].as_str().ok_or("missing engine event type")?;
            if self.pending_kita_break_ippatsu
                && !matches!(kind, "hora" | "dora" | "end_kyoku" | "end_game")
            {
                self.ippatsu.fill(false);
                self.pending_kita_break_ippatsu = false;
            }
            if !matches!(kind, "reach_accepted" | "hora" | "end_kyoku" | "end_game")
                && let Some((disc_actor, disc_tile)) = self.pending_dahai.take()
            {
                self.mark_missed_discard(frame, disc_actor, disc_tile, &vec![false; self.n])?;
            }
            match kind {
                "start_game" | "reach" | "end_kyoku" => (),
                "start_kyoku" => {
                    let points: Vec<i32> = serde_json::from_value(raw["scores"].clone())
                        .map_err(|_| "invalid start scores")?;
                    if points.len() != self.n || ids.len() != self.n * 13 {
                        return Err("invalid dealt hand");
                    }
                    emit(
                        &mut events,
                        sources,
                        &hand_id,
                        "HandStarted",
                        json!({"hand":self.hand,"points":rotate(points,self.initial),"indicator":frame.wall.visible_indicator_ids.first().ok_or("missing initial indicator")?.face(aka)}),
                        None,
                    )?;
                    for s in 0..self.n {
                        let public = self.seat(s);
                        emit(
                            &mut events,
                            sources,
                            &hand_id,
                            "OwnHandDealt",
                            json!({"seatId":public,"tiles":faces(&ids[s*13..s*13+13], aka)}),
                            Some(public),
                        )?;
                    }
                }
                "tsumo" => {
                    if let Some(a) = actor {
                        self.missed_doujun[a] = false;
                    }
                    let seat = seat.ok_or("missing draw actor")?;
                    let id = *ids.first().ok_or("missing draw tile")?;
                    self.commit_pending(&seats, frame, &hand_id, &mut events, sources)?;
                    emit(
                        &mut events,
                        sources,
                        &hand_id,
                        "TileDrawn",
                        json!({"seatId":seat,"rinshan":frame.wall.replacement_draw_ids.contains(&id),"handCount":seats[seat]["handCount"],"wallRemaining":frame.wall.remaining_draw_count,"wallOffset":wall::offset(frame,id)?}),
                        None,
                    )?;
                    emit(
                        &mut events,
                        sources,
                        &hand_id,
                        "OwnTileDrawn",
                        json!({"seatId":seat,"tile":id.face(aka)}),
                        Some(seat),
                    )?;
                }
                "dahai" => {
                    let actor = actor.ok_or("missing discard actor")?;
                    let seat = self.seat(actor);
                    let id = ids.first().ok_or("missing discard tile")?;
                    self.ippatsu[actor] = false;
                    self.missed_doujun[actor] = false;
                    self.pending_dahai = Some((actor, *id));
                    let index = frame.players[actor]
                        .river
                        .iter()
                        .position(|r| r.tile_id == *id)
                        .ok_or("discard provenance is missing")?;
                    let mut discard = seats[seat]["river"][index].clone();
                    discard["calledBy"] = Value::Null;
                    emit(
                        &mut events,
                        sources,
                        &hand_id,
                        "TileDiscarded",
                        json!({"seatId":seat,"discard":discard}),
                        None,
                    )?;
                }
                "reach_accepted" => {
                    let actor = actor.ok_or("missing riichi actor")?;
                    self.ippatsu[actor] = true;
                    emit(
                        &mut events,
                        sources,
                        &hand_id,
                        "RiichiEstablished",
                        json!({"seatId":self.seat(actor),"level":frame.players[actor].riichi_level}),
                        None,
                    )?;
                }
                "chi" | "pon" | "daiminkan" => {
                    let actor = actor.ok_or("missing meld actor")?;
                    self.ippatsu.fill(false);
                    self.pending_kita_break_ippatsu = false;
                    self.missed_doujun[actor] = false;
                    self.first_cycle = false;
                    let seat = self.seat(actor);
                    let index = frame.players[actor]
                        .melds
                        .iter()
                        .position(|m| ids.iter().all(|id| m.tile_ids.contains(id)))
                        .ok_or("committed meld provenance is missing")?;
                    emit(
                        &mut events,
                        sources,
                        &hand_id,
                        "MeldCommitted",
                        json!({"seatId":seat,"meld":seats[seat]["melds"][index]}),
                        None,
                    )?;
                }
                "ankan" | "kakan" => {
                    let actor = actor.ok_or("missing kan actor")?;
                    self.ippatsu.fill(false);
                    self.pending_kita_break_ippatsu = false;
                    self.first_cycle = false;
                    let seat = self.seat(actor);
                    let id = ids.first().ok_or("missing kan tile")?;
                    let kind = if raw["type"] == "ankan" {
                        "KanClosed"
                    } else {
                        "KanAdded"
                    };
                    let target = if kind == "KanAdded" {
                        self.base["seats"][seat]["melds"].as_array().and_then(|ms| {
                            ms.iter().find(|m| {
                                m["kind"] == "Pon"
                                    && m["tiles"][0]
                                        .as_str()
                                        .is_some_and(|t| t.replace('0', "5") == id.normal())
                            })
                        })
                    } else {
                        None
                    };
                    if kind == "KanAdded" && target.is_none() {
                        return Err("declared kan pon is missing");
                    }
                    let tiles = if let Some(target) = target {
                        let mut ts = target["tiles"]
                            .as_array()
                            .ok_or("missing pon tiles")?
                            .clone();
                        ts.push(json!(ids.last().ok_or("missing added kan tile")?.face(aka)));
                        json!(ts)
                    } else {
                        json!(faces(ids, aka))
                    };
                    self.pending_kan = json!({"kanId":sources.fresh_id()?,"seatId":seat,"kind":kind,"tiles":tiles,"targetMeldId":target.map(|t|t["meldId"].clone())});
                    if kind == "KanAdded" {
                        let added_id = *ids.last().ok_or("missing added kan tile")?;
                        self.pending_dahai = Some((actor, added_id));
                    }
                    if !frame.players[actor]
                        .melds
                        .iter()
                        .any(|m| m.tile_ids.iter().any(|t| t.kind() == id.kind()))
                        && frame.pending_kan.is_null()
                    {
                        return Err("declared kan is missing");
                    }
                    emit(
                        &mut events,
                        sources,
                        &hand_id,
                        "KanDeclared",
                        json!({"proposal":self.pending_kan}),
                        None,
                    )?;
                }
                "kita" => {
                    let actor = actor.ok_or("missing kita actor")?;
                    let id = *ids.first().ok_or("missing kita tile")?;
                    self.pending_kita_break_ippatsu = true;
                    self.first_cycle = false;
                    self.pending_dahai = Some((actor, id));
                    self.pending_kita = self.extraction(actor, id, aka, sources)?;
                    emit(
                        &mut events,
                        sources,
                        &hand_id,
                        "KitaDeclared",
                        self.pending_kita.clone(),
                        None,
                    )?;
                }
                "dora" => {
                    self.commit_pending(&seats, frame, &hand_id, &mut events, sources)?;
                    let id = *ids.first().ok_or("missing indicator")?;
                    emit(
                        &mut events,
                        sources,
                        &hand_id,
                        "DoraRevealed",
                        json!({"indicator":id.face(aka),"wallOffset":wall::offset(frame,id)?}),
                        None,
                    )?;
                }
                "hora" => {
                    self.pending_dahai = None;
                    if !self.pending_kita.is_null() {
                        emit(
                            &mut events,
                            sources,
                            &hand_id,
                            "KitaRobbed",
                            self.pending_kita.take(),
                            None,
                        )?;
                    }
                    if !self.pending_kan.is_null() {
                        emit(
                            &mut events,
                            sources,
                            &hand_id,
                            "KanRobbed",
                            json!({"seatId":self.pending_kan["seatId"],"kanId":self.pending_kan["kanId"],"tile":ids.first().ok_or("missing robbed tile")?.face(aka)}),
                            None,
                        )?;
                        self.pending_kan = Value::Null;
                    }
                    for p in &mut seats {
                        if p["riichi"] == "Pending" {
                            emit(
                                &mut events,
                                sources,
                                &hand_id,
                                "RiichiCancelled",
                                json!({"seatId":p["seatId"],"reason":"ron"}),
                                None,
                            )?;
                            p["riichi"] = json!("None");
                        }
                    }
                    let native = frame
                        .hand_results
                        .iter()
                        .filter(|r| r["type"] == "win")
                        .nth(won)
                        .ok_or("missing win result")?;
                    won += 1;
                    if native["winnerSeat"] != raw["actor"] {
                        return Err("win order disagrees with engine results");
                    }
                    let data = score::win(frame, native, self.initial)?;
                    reveals.push(data["reveal"].clone());
                    emit(&mut events, sources, &hand_id, "HandWon", data, None)?;
                }
                "ryukyoku" => {
                    let native = frame
                        .hand_results
                        .iter()
                        .filter(|r| r["type"] == "draw")
                        .nth(drawn)
                        .ok_or("missing draw result")?;
                    drawn += 1;
                    let data = score::draw(frame, native, self.initial, self.n)?;
                    let cancel_reason = data["reason"].as_str().unwrap_or("triple-ron");
                    if !self.pending_kan.is_null() {
                        emit(
                            &mut events,
                            sources,
                            &hand_id,
                            "KanCancelled",
                            json!({"seatId":self.pending_kan["seatId"],"kanId":self.pending_kan["kanId"],"reason":cancel_reason}),
                            None,
                        )?;
                        self.pending_kan = Value::Null;
                    }
                    for p in &mut seats {
                        if p["riichi"] == "Pending" {
                            emit(
                                &mut events,
                                sources,
                                &hand_id,
                                "RiichiCancelled",
                                json!({"seatId":p["seatId"],"reason":cancel_reason}),
                                None,
                            )?;
                            p["riichi"] = json!("None");
                        }
                    }
                    reveals.extend(
                        data["reveals"]
                            .as_array()
                            .ok_or("missing draw reveals")?
                            .clone(),
                    );
                    emit(&mut events, sources, &hand_id, "HandDrawn", data, None)?;
                }
                "end_game" => {
                    if result.is_null() {
                        return Err("missing match result");
                    }
                    emit(
                        &mut events,
                        sources,
                        &hand_id,
                        "MatchEnded",
                        json!({"result":result}),
                        None,
                    )?;
                }
                _ => return Err("unknown engine event"),
            }
            self.index = event.index;
        }
        self.commit_pending(&seats, frame, &hand_id, &mut events, sources)?;
        let wall = wall::project(frame, self.initial, self.base["wall"]["lastDraw"].clone())?;
        let ended = frame.phase == "match-ended";
        let base = json!({"contractVersion":CONTRACT,"adapterVersion":"bakkai-riichienv-adapter.1","profileId":self.profile,"runtimeVersion":"bakkai-riichienv-runtime.1",
            "seatCount":self.n,"tableLayoutId":"bakkai.square-four-anchors.1","initialDealerSeat":self.initial,"status":if ended {"Ended"} else {"Playing"},"hand":hand,
            "turnSeat":(!ended).then(||self.seat(frame.turn_seat)),"points":rotate(frame.players.iter().map(|p|p.score).collect(),self.initial),"wallRemaining":frame.wall.remaining_draw_count,
            "indicators":faces(&frame.wall.visible_indicator_ids, aka),"seats":seats,"reveals":if reveals.is_empty() {self.base.get("reveals").cloned().unwrap_or(json!([]))} else {json!(reveals)},
            "pendingKan":self.pending_kan,"pendingKita":self.pending_kita,"wall":wall,"result":result});
        self.base = base.clone();
        Ok((base, events))
    }
}
