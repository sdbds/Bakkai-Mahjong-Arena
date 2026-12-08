//! Model-agnostic public state feature projections (`defense-flat-v1` & tile evidence).
use crate::{observation::*, schema::*};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DefenseFeatures {
    pub flat: Vec<f32>,
    pub prefix_summary: Vec<f32>,
    pub events: Vec<Vec<f32>>,
    pub candidates: Vec<CandidateKey>,
    pub feature_hash: String,
    pub window: usize,
}

impl DefenseFeatures {
    pub fn lean(self) -> Self {
        Self {
            flat: Vec::new(),
            prefix_summary: Vec::new(),
            events: Vec::new(),
            ..self
        }
    }
    pub fn is_lean(&self) -> bool {
        self.flat.is_empty()
    }
}

fn flag(v: bool) -> f32 {
    if v { 1. } else { 0. }
}
fn onehot(out: &mut Vec<f32>, n: usize, index: usize) {
    out.extend((0..n).map(|i| flag(i == index)));
}
fn types<'a>(faces: impl Iterator<Item = &'a TileFace>) -> [f32; 34] {
    let mut out = [0.; 34];
    for f in faces {
        out[f.tile_type().index()] += 0.25;
    }
    out
}

pub fn build_features(
    observation: &ValidatedObservation,
    window: usize,
) -> Result<DefenseFeatures> {
    require(window > 0 && window <= 4096, "invalid event window")?;
    let p = observation.public();
    let inv = observation.inventory();
    let mut x = Vec::with_capacity(FLAT_DIM);
    x.extend(types(p.own_hand.iter()));
    let mut reds = [0.; 3];
    for f in &p.own_hand {
        if let Some(s) = f.red_suit() {
            reds[s] += 1.;
        }
    }
    x.extend(reds);
    x.extend((0..37).map(|i| flag(p.current_draw.is_some_and(|f| f.index() == i))));
    x.push(flag(p.current_draw.is_some()));
    x.extend(inv.unknown().iter().map(|&v| f32::from(v) / 4.));
    x.extend(inv.unknown_red().iter().map(|&v| f32::from(v)));
    for seat in &p.seats {
        x.extend(types(seat.discards.iter().map(|d| &d.face)));
        for source in 0..3 {
            x.extend(types(
                seat.discards
                    .iter()
                    .filter(|d| d.origin.index() == source)
                    .map(|d| &d.face),
            ));
        }
        for kind in 0..5 {
            x.extend(types(
                seat.melds
                    .iter()
                    .filter(|m| m.kind.index() == kind)
                    .flat_map(|m| m.tiles.iter()),
            ));
        }
        let mut sources = [0.; 4];
        for m in &seat.melds {
            if let Some(s) = m.source {
                sources[s.index()] += 0.25;
            }
        }
        x.extend(sources);
        onehot(&mut x, 3, seat.riichi.index());
        x.push(seat.discards.len() as f32 / 136.);
        x.push(f32::from(seat.concealed_slots) / 14.);
        onehot(&mut x, 4, seat.wind.index());
    }
    onehot(&mut x, 4, p.round_wind.index());
    onehot(&mut x, 4, p.dealer.index());
    onehot(&mut x, 5, p.actor.map_or(4, RelativeSeat::index));
    onehot(
        &mut x,
        2,
        match p.phase {
            DecisionPhase::AfterDraw => 0,
            DecisionPhase::AfterCall | DecisionPhase::CallResponse => 1,
        },
    );
    x.extend(p.seats.iter().map(|s| s.score as f32 / 100000.));
    x.extend([
        f32::from(p.honba) / 100.,
        f32::from(p.riichi_sticks) / 100.,
        f32::from(p.live_wall_remaining) / 70.,
    ]);
    x.extend(types(p.dora_indicators.iter()));
    let mut reds = [0.; 3];
    for f in &p.dora_indicators {
        if let Some(s) = f.red_suit() {
            reds[s] += 1.;
        }
    }
    x.extend(reds);
    x.push(flag(p.history_complete));
    require(x.len() == FLAT_DIM, "flat schema dimension mismatch")?;
    let boundary = p.events.len().saturating_sub(window);
    let prefix_summary = summarize_prefix(&p.events[..boundary], p.history_complete);
    let events = p.events[boundary..].iter().map(event_payload).collect();
    let feature_hash = digest(&(FEATURE_SCHEMA, EVENT_SCHEMA, window, p))?;
    Ok(DefenseFeatures {
        flat: x,
        prefix_summary,
        events,
        candidates: p.candidates.clone(),
        feature_hash,
        window,
    })
}

pub fn summarize_prefix(events: &[PublicEvent], history_complete: bool) -> Vec<f32> {
    let mut x = vec![0.; PREFIX_DIM];
    for event in events {
        match event {
            PublicEvent::Discard {
                actor,
                face,
                origin,
                declares_riichi,
            } => {
                x[actor.index() * 120 + origin.index() * 37 + face.index()] += 1. / 136.;
                if *declares_riichi {
                    x[actor.index() * 120 + 117] += 1.;
                }
            }
            PublicEvent::KanDeclared { actor, .. } => x[actor.index() * 120 + 119] += 0.25,
            PublicEvent::Meld { actor, meld } => {
                x[actor.index() * 120 + 111 + meld.kind.index()] += 0.25
            }
            PublicEvent::Draw { actor } => x[actor.index() * 120 + 116] += 1. / 136.,
            PublicEvent::RiichiDeclared { actor } => x[actor.index() * 120 + 117] += 1.,
            PublicEvent::RiichiEstablished { actor } => x[actor.index() * 120 + 118] += 1.,
            PublicEvent::Dora { face } => x[480 + face.index()] += 0.25,
        }
    }
    x[517] = events.len() as f32 / 136.;
    x[518] = flag(!history_complete);
    x
}

pub fn event_payload(event: &PublicEvent) -> Vec<f32> {
    let mut x = vec![0.; EVENT_DIM];
    let (actor, kind) = match event {
        PublicEvent::Draw { actor } => (Some(*actor), 0),
        PublicEvent::Discard { actor, .. } => (Some(*actor), 1),
        PublicEvent::Meld { actor, .. } | PublicEvent::KanDeclared { actor, .. } => {
            (Some(*actor), 2)
        }
        PublicEvent::RiichiDeclared { actor } => (Some(*actor), 3),
        PublicEvent::RiichiEstablished { actor } => (Some(*actor), 4),
        PublicEvent::Dora { .. } => (None, 5),
    };
    if let Some(a) = actor {
        x[a.index()] = 1.;
    }
    x[4 + kind] = 1.;
    match event {
        PublicEvent::Discard {
            face,
            origin,
            declares_riichi,
            ..
        } => {
            x[10 + face.index()] = 1.;
            x[47 + origin.index()] = 1.;
            x[97] = flag(*declares_riichi);
        }
        PublicEvent::Dora { face } => x[10 + face.index()] = 1.,
        PublicEvent::Meld { meld, .. } | PublicEvent::KanDeclared { meld, .. } => {
            x[98] = flag(matches!(event, PublicEvent::KanDeclared { .. }));
            if let Some(s) = meld.source {
                x[50 + s.index()] = 1.;
                x[91] = 1.;
            }
            for f in &meld.tiles {
                x[54 + f.index()] += 0.25;
            }
            x[92 + meld.kind.index()] = 1.;
        }
        _ => {}
    }
    x
}

pub fn opponent_tile_features(observation: &ValidatedObservation) -> Result<Vec<f32>> {
    let p = observation.public();
    require(
        p.history_complete,
        "opponent tile features require a complete public prefix",
    )?;
    let unseen = observation.inventory().unknown();
    let mut count = [[0u8; 34]; 4];
    let mut hand = [[false; 34]; 4];
    let mut draw = [[false; 34]; 4];
    let mut earliest = [[None::<usize>; 34]; 4];
    let mut after_own_riichi = [[false; 34]; 4];
    let mut passed = [[false; 34]; 4];
    let mut since_last = [[false; 34]; 4];
    let mut discards = [0usize; 4];
    let mut riichi_at = [None::<usize>; 4];
    let mut riichi_tile = [None::<usize>; 4];
    let mut last_hand = [None::<usize>; 4];
    let mut streak = [0usize; 4];
    let mut before_riichi: [Vec<bool>; 4] = Default::default();
    let mut riichi_tsumogiri = [false; 4];
    for event in &p.events {
        let PublicEvent::Discard {
            actor,
            face,
            origin,
            declares_riichi,
        } = event
        else {
            continue;
        };
        let (s, t) = (actor.index(), face.tile_type().index());
        let index = discards[s];
        discards[s] += 1;
        count[s][t] = count[s][t].saturating_add(1);
        earliest[s][t].get_or_insert(index);
        match origin {
            DiscardOrigin::Hand => {
                hand[s][t] = true;
                streak[s] = 0;
            }
            DiscardOrigin::Draw => {
                draw[s][t] = true;
                streak[s] += 1;
            }
            DiscardOrigin::Unknown => streak[s] = 0,
        }
        if riichi_at[s].is_some() {
            after_own_riichi[s][t] = true;
        }
        if *declares_riichi {
            riichi_at[s] = Some(index);
            riichi_tile[s] = Some(t);
            riichi_tsumogiri[s] = *origin == DiscardOrigin::Draw;
        } else if riichi_at[s].is_none() {
            if *origin == DiscardOrigin::Hand {
                last_hand[s] = Some(t);
            }
            before_riichi[s].push(*origin == DiscardOrigin::Draw);
        }
        since_last[s] = [false; 34];
        for o in (0..4).filter(|&o| o != s) {
            if riichi_at[o].is_some() {
                passed[o][t] = true;
            }
            since_last[o][t] = true;
        }
    }
    let mut dora = [0f32; 34];
    for f in &p.dora_indicators {
        let t = f.tile_type().index();
        let next = match t {
            0..27 => t - t % 9 + (t % 9 + 1) % 9,
            27..31 => 27 + (t - 27 + 1) % 4,
            _ => 31 + (t - 31 + 1) % 3,
        };
        dora[next] += 1.;
    }
    let near = |t: usize, d: isize| -> Option<usize> {
        let r = (t % 9) as isize + d;
        (t < 27 && (0..9).contains(&r)).then(|| t - t % 9 + r as usize)
    };
    let offset = |x: &mut Vec<f32>, t: usize, reference: Option<usize>| {
        let mut slot = [0f32; 7];
        if let Some(r) = reference {
            if r == t {
                slot[3] = 1.;
            } else if t < 27 && r < 27 && t / 9 == r / 9 {
                let d = (t % 9) as isize - (r % 9) as isize;
                if d.abs() <= 3 {
                    slot[(d + 3) as usize] = 1.;
                }
            }
        }
        x.extend(slot);
    };
    let mut visible_melds = [0u8; 34];
    for f in p
        .seats
        .iter()
        .flat_map(|s| s.melds.iter())
        .flat_map(|m| m.tiles.iter())
    {
        visible_melds[f.tile_type().index()] += 1;
    }
    let mut x = Vec::with_capacity(3 * 34 * TILE_FEATURE_DIM);
    for s in 1..4 {
        let seat = &p.seats[s];
        let mut melded = [0u8; 34];
        let mut meld_suits = [0f32; 4];
        let mut meld_honours = false;
        for f in seat.melds.iter().flat_map(|m| m.tiles.iter()) {
            let t = f.tile_type().index();
            melded[t] += 1;
            meld_suits[(t / 9).min(3)] += 1.;
            meld_honours |= t >= 27;
        }
        let meld_tiles: f32 = meld_suits.iter().sum();
        let mut river_suits = [0f32; 4];
        for (t, &c) in count[s].iter().enumerate() {
            river_suits[(t / 9).min(3)] += f32::from(c);
        }
        let river: f32 = river_suits.iter().sum();
        let safe = |t: usize| count[s][t] > 0 || passed[s][t];
        let since_riichi = riichi_at[s].map_or(0, |r| discards[s] - r);
        let other_riichi = (1..4)
            .filter(|&o| o != s && p.seats[o].riichi != RiichiState::None)
            .count();
        let (seat_wind, round_wind) = (27 + seat.wind.index(), 27 + p.round_wind.index());
        let recent = &before_riichi[s][before_riichi[s].len().saturating_sub(6)..];
        let recent_tsumogiri = recent.iter().filter(|&&d| d).count() as f32 / 6.;
        for t in 0..34 {
            let suit = (t / 9).min(3);
            onehot(&mut x, 4, suit);
            let mut rank = [0f32; 9];
            if t < 27 {
                rank[t % 9] = 1.;
            }
            x.extend(rank);
            x.push(flag((27..31).contains(&t)));
            x.push(flag(t >= 31));
            x.push(flag(t == seat_wind));
            x.push(flag(t == round_wind));
            x.push(dora[t] / 4.);
            x.push(f32::from(unseen[t]) / 4.);
            x.push(flag(unseen[t] == 0));
            x.push(flag(unseen[t] == 1));
            for d in [-2, -1, 1, 2] {
                x.push(near(t, d).map_or(0., |n| f32::from(unseen[n]) / 4.));
            }
            x.push(f32::from(count[s][t]) / 4.);
            x.push(flag(hand[s][t]));
            x.push(flag(draw[s][t]));
            x.push(earliest[s][t].map_or(0., |i| (i + 1) as f32 / 24.));
            x.push(flag(earliest[s][t].is_some_and(|i| i < 6)));
            x.push(flag(after_own_riichi[s][t]));
            x.push(flag(passed[s][t]));
            x.push(flag(since_last[s][t]));
            let others: u16 = (0..4)
                .filter(|&o| o != s)
                .map(|o| u16::from(count[o][t]))
                .sum();
            x.push(f32::from(others) / 4.);
            let partners = [near(t, -3), near(t, 3)];
            for n in partners {
                x.push(flag(n.is_some_and(safe)));
            }
            let existing = partners.iter().flatten().count();
            let hits = partners.iter().flatten().filter(|&&n| safe(n)).count();
            x.push(flag(t < 27 && hits == existing));
            x.push(flag(hits > 0 && hits < existing));
            for d in [-2, -1, 1, 2] {
                x.push(flag(near(t, d).is_some_and(|n| count[s][n] > 0)));
            }
            offset(&mut x, t, riichi_tile[s]);
            offset(&mut x, t, last_hand[s]);
            x.push(f32::from(melded[t]) / 4.);
            x.push(if meld_tiles > 0. {
                meld_suits[suit] / meld_tiles
            } else {
                0.
            });
            x.push(if river > 0. {
                river_suits[suit] / river
            } else {
                0.
            });
            x.push(f32::from(visible_melds[t]) / 4.);
            onehot(&mut x, 3, seat.riichi.index());
            x.push(seat.melds.len() as f32 / 4.);
            x.push(discards[s] as f32 / 24.);
            x.push(f32::from(seat.concealed_slots) / 13.);
            x.push(since_riichi as f32 / 24.);
            x.push(streak[s] as f32 / 8.);
            x.push(flag(p.dealer.index() == s));
            x.push(other_riichi as f32 / 2.);
            x.push(f32::from(p.live_wall_remaining) / 70.);
            x.push(seat.score as f32 / 100000.);
            x.push(flag(meld_honours));
            x.push(flag(riichi_tsumogiri[s]));
            x.push(recent_tsumogiri);
        }
    }
    require(
        x.len() == 3 * 34 * TILE_FEATURE_DIM,
        "opponent tile schema dimension mismatch",
    )?;
    Ok(x)
}

pub fn tile_features_with_dim(observation: &ValidatedObservation, dim: usize) -> Result<Vec<f32>> {
    require(
        dim > 0 && dim <= TILE_FEATURE_DIM,
        "invalid tile feature prefix dim",
    )?;
    let full = opponent_tile_features(observation)?;
    if dim == TILE_FEATURE_DIM {
        return Ok(full);
    }
    Ok(full
        .chunks_exact(TILE_FEATURE_DIM)
        .flat_map(|token| token[..dim].iter().copied())
        .collect())
}
