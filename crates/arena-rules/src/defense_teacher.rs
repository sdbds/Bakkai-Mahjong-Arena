//! Privileged offline teacher. No acceptance policy or payment labels are inferred.
//! The no-claim proof is tied to `identity::UPSTREAM_REV`: in state/mod.rs,
//! `_resolve_discard` writes dahai, enumerates ALL three opponents into
//! current_claims, and either enters WaitResponse or automatically advances.
//! There is no response submission in this helper. Automatic draw/settlement
//! therefore certifies that this exact enumeration was empty. Never infer a
//! negative label merely from an absent menu in an arbitrary engine frame.
use crate::{adapter::RulesAdapter, game::Game, identity, notation::Face};
use arena_engine::{event::EngineEvent, variant::GameStateVariant};
use arena_lut::{
    action::{ActionType, Phase},
    rule::GameRule,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fmt, time::Instant};

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CandidateKey {
    pub face: String,
    pub declares_riichi: bool,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "outcome")]
pub enum Transition {
    ResponseWindow,
    VerifiedNoClaim(NoClaimOutcome),
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum NoClaimOutcome {
    Continue,
    Terminal,
    NewHand,
}
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CandidateCosts {
    pub clone_ns: u64,
    pub execute_ns: u64,
    pub eligibility_ns: u64,
}
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeRonCandidate {
    pub action_key: CandidateKey,
    pub native_candidate_id: String,
    pub action_id: String,
    pub tile_kind: u8,
    pub eligible: [bool; 3],
    pub valid: [bool; 3],
    pub joint_valid: bool,
    pub mask: Option<u8>,
    pub transition: Transition,
    pub costs: CandidateCosts,
}
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeRonBatch {
    pub schema: String,
    pub revision: u32,
    pub decision_id: String,
    pub hand_id: String,
    pub native_rule_hash: String,
    pub upstream_rev: String,
    pub viewer_seat: usize,
    /// Array index is projected seat; value is native raw seat.
    pub raw_seat_by_projected: [u8; 4],
    /// Mask bit order: next, opposite, previous, in projected coordinates.
    pub opponent_seats: [usize; 3],
    pub candidates: Vec<NativeRonCandidate>,
    pub authority_digest_before: String,
    pub authority_digest_after: String,
    pub elapsed_ns: u64,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TeacherError(pub &'static str);
impl fmt::Display for TeacherError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for TeacherError {}
impl From<&'static str> for TeacherError {
    fn from(s: &'static str) -> Self {
        Self(s)
    }
}
fn nanos(t: Instant) -> u64 {
    t.elapsed().as_nanos().min(u64::MAX as u128) as u64
}
fn digest(v: &Value) -> Result<String, TeacherError> {
    arena_json::digest(v).map_err(|_| TeacherError("teacher-digest"))
}

impl RulesAdapter {
    /// Full current-cut audit, including runtime missed-win flags and raw log,
    /// represented only by a digest. This is deliberately not a restore format.
    fn defense_authority_digest(&self) -> Result<String, TeacherError> {
        let game = self.game.as_ref().ok_or("teacher-unavailable")?;
        let projector = self.projector.as_ref().ok_or("teacher-unavailable")?;
        let GameStateVariant::FourPlayer(s) = &game.state else {
            return Err("teacher-unsupported-mode".into());
        };
        let views = (0..4)
            .map(|i| projector.view_for(i).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        let flags = s
            .players
            .iter()
            .map(|p| json!([p.missed_agari_doujun, p.missed_agari_riichi]))
            .collect::<Vec<_>>();
        digest(
            &json!({"frame":game.read(),"views":views,"flags":flags,"log":s.events,
            "menus":(0..4).map(|i|game.choices(i)).collect::<Vec<_>>() }),
        )
    }

    pub fn defense_ron_labels(
        &self,
        viewer_seat: usize,
        decision_id: &str,
    ) -> Result<NativeRonBatch, TeacherError> {
        let native_rule_hash = identity::rule_hash("yonma")
            .map_err(|_| TeacherError("teacher-rule-hash"))?;
        self.defense_ron_labels_with_identity(
            viewer_seat,
            decision_id,
            native_rule_hash,
            identity::UPSTREAM_REV.into(),
        )
    }

    pub fn defense_ron_labels_with_identity(
        &self,
        viewer_seat: usize,
        decision_id: &str,
        native_rule_hash: String,
        upstream_rev: String,
    ) -> Result<NativeRonBatch, TeacherError> {
        let started = Instant::now();
        let game = self.game.as_ref().ok_or("teacher-unavailable")?;
        let projector = self.projector.as_ref().ok_or("teacher-unavailable")?;
        let GameStateVariant::FourPlayer(state) = &game.state else {
            return Err("teacher-unsupported-mode".into());
        };
        if game.mode != "yonma"
            || state.game_mode != 2
            || serde_json::to_value(&state.rule).ok()
                != serde_json::to_value(GameRule::default_tenhou()).ok()
        {
            return Err("teacher-rule-mismatch".into());
        }
        if viewer_seat >= 4 {
            return Err("teacher-invalid-seat".into());
        }
        let view = projector.view_for(viewer_seat)?;
        let decision = &view["decision"];
        if view["viewerSeat"].as_u64() != Some(viewer_seat as u64)
            || view["seatCount"] != 4
            || decision["decisionId"].as_str() != Some(decision_id)
        {
            return Err("teacher-binding-mismatch".into());
        }
        let raw_seat_by_projected =
            std::array::from_fn(|i| ((i + 4 - projector.initial_dealer()) % 4) as u8);
        let raw = raw_seat_by_projected[viewer_seat];
        if decision["kind"] != "OwnTurn"
            || state.phase != Phase::WaitAct
            || state.is_done
            || state.current_player != raw
            || state.active_players != vec![raw]
            || game.active_seats() != vec![raw]
            || state.pending_kan.is_some()
            || state.wall.rinshan_draw_count >= 4
        {
            return Err("teacher-unsupported-cut".into());
        }
        let hand_id = view["hand"]["handId"]
            .as_str()
            .ok_or("teacher-missing-hand")?
            .to_owned();
        let actions = decision["actions"].as_array().ok_or("teacher-empty-menu")?;
        let original_digest = self.defense_authority_digest()?;
        let opponent_seats = std::array::from_fn(|i| (viewer_seat + i + 1) % 4);
        let mut candidates = Vec::new();
        let mut equivalent = BTreeMap::new();
        for action in actions
            .iter()
            .filter(|a| a["kind"] == "Discard" || a["kind"] == "RiichiDiscard")
        {
            // Resolve on the authoritative original catalog, with no sources or
            // projector clone. Game::submit executes the entire native sequence.
            let command = projector.resolve(
                viewer_seat,
                &json!({"decisionId":decision_id,"actionId":action["actionId"]}),
            )?;
            if command["revision"].as_u64() != Some(game.revision as u64)
                || command["seat"].as_u64() != Some(raw as u64)
            {
                return Err("teacher-command-binding".into());
            }
            let id = command["candidateId"]
                .as_str()
                .ok_or("teacher-missing-candidate")?;
            let menu = game.choices(raw);
            let native = menu
                .as_array()
                .and_then(|a| a.iter().find(|c| c["id"] == id))
                .ok_or("teacher-missing-candidate")?;
            let tile = native["tileId"]
                .as_u64()
                .filter(|i| *i < 136)
                .ok_or("teacher-invalid-tile")? as u8;
            let face = Face::from_physical(tile)?;
            if action["tile"] != face.to_string() || action["kind"] != native["kind"] {
                return Err("teacher-candidate-binding".into());
            }
            let clone_start = Instant::now();
            let mut branch = game.clone();
            let clone_ns = nanos(clone_start);
            let execute_start = Instant::now();
            let outcome = branch.submit(game.revision, raw, id)?;
            let execute_ns = nanos(execute_start);
            if outcome["accepted"] != true
                || branch.revision
                    != game
                        .revision
                        .checked_add(1)
                        .ok_or("teacher-revision-overflow")?
            {
                return Err("teacher-pending-or-rejected".into());
            }
            let read_start = Instant::now();
            let (eligible, transition) = read_branch(
                game,
                &branch,
                raw,
                tile,
                &raw_seat_by_projected,
                &opponent_seats,
            )?;
            let eligibility_ns = nanos(read_start);
            let action_key = CandidateKey {
                face: face.to_string(),
                declares_riichi: action["kind"] == "RiichiDiscard",
            };
            let key = (action_key.face.clone(), action_key.declares_riichi);
            if equivalent
                .insert(key, eligible)
                .is_some_and(|previous| previous != eligible)
            {
                return Err("teacher-physical-equivalence-failed".into());
            }
            let mask = eligible
                .iter()
                .enumerate()
                .fold(0, |m, (i, &b)| m | ((b as u8) << i));
            candidates.push(NativeRonCandidate {
                action_key,
                native_candidate_id: id.to_owned(),
                action_id: action["actionId"]
                    .as_str()
                    .ok_or("teacher-missing-action")?
                    .to_owned(),
                tile_kind: tile / 4,
                eligible,
                valid: [true; 3],
                joint_valid: true,
                mask: Some(mask),
                transition,
                costs: CandidateCosts {
                    clone_ns,
                    execute_ns,
                    eligibility_ns,
                },
            });
        }
        if candidates.is_empty() {
            return Err("teacher-no-discards".into());
        }
        let after = self.defense_authority_digest()?;
        if after != original_digest {
            return Err("teacher-authority-changed".into());
        }
        Ok(NativeRonBatch {
            schema: "bakkai.native-defense-ron.1".into(),
            revision: game.revision,
            decision_id: decision_id.into(),
            hand_id,
            native_rule_hash,
            upstream_rev,
            viewer_seat,
            raw_seat_by_projected,
            opponent_seats,
            candidates,
            authority_digest_before: original_digest,
            authority_digest_after: after,
            elapsed_ns: nanos(started),
        })
    }
}

fn read_branch(
    original: &Game,
    branch: &Game,
    raw: u8,
    tile: u8,
    mapping: &[u8; 4],
    opponents: &[usize; 3],
) -> Result<([bool; 3], Transition), TeacherError> {
    let (GameStateVariant::FourPlayer(before), GameStateVariant::FourPlayer(after)) =
        (&original.state, &branch.state)
    else {
        return Err("teacher-unsupported-mode".into());
    };
    if after.last_error.is_some()
        || after.events.len() <= before.events.len()
        || after.events[..before.events.len()] != before.events[..]
    {
        return Err("teacher-unproven-log".into());
    }
    let delta = &after.events[before.events.len()..];
    let discards = delta
        .iter()
        .filter_map(|e| match *e {
            EngineEvent::Dahai { actor, pai, .. } => Some((actor, pai)),
            _ => None,
        })
        .collect::<Vec<_>>();
    if discards.len() != 1 || discards[0] != (raw, tile) {
        return Err("teacher-unproven-discard".into());
    }
    if delta.iter().any(|e| {
        matches!(
            e,
            EngineEvent::Hora { .. }
                | EngineEvent::Chi { .. }
                | EngineEvent::Pon { .. }
                | EngineEvent::Daiminkan { .. }
                | EngineEvent::Kakan { .. }
                | EngineEvent::Ankan { .. }
        )
    }) {
        return Err("teacher-unexpected-response".into());
    }
    if after.phase == Phase::WaitResponse && after.wall.hand_index == before.wall.hand_index {
        if after.last_discard != Some((raw, tile))
            || after.current_claims.is_empty()
            || after.active_players.is_empty()
        {
            return Err("teacher-unproven-response".into());
        }
        let mut eligible = [false; 3];
        for (i, &seat) in opponents.iter().enumerate() {
            let native = mapping[seat];
            let claims = after.current_claims.get(&native);
            if claims.is_some() != after.active_players.contains(&native) {
                return Err("teacher-claim-active-mismatch".into());
            }
            let menu = branch.choices(native);
            let menu = menu.as_array().ok_or("teacher-invalid-menu")?;
            let ron = menu.iter().any(|a| a["kind"] == "Ron");
            let native_ron =
                claims.is_some_and(|a| a.iter().any(|a| a.action_type == ActionType::Ron));
            if ron != native_ron || (claims.is_some() && menu.is_empty()) {
                return Err("teacher-incomplete-response".into());
            }
            eligible[i] = ron;
        }
        return Ok((eligible, Transition::ResponseWindow));
    }
    // The ONLY automatic path after _resolve_discard's complete enumeration
    // has zero claims. Check positive transition evidence and the exact
    // preceding dahai, rather than examining a possibly new hand's menus.
    let transition = if after.wall.hand_index != before.wall.hand_index {
        if !delta.iter().any(|e| matches!(e, EngineEvent::EndKyoku))
            || !delta
                .iter()
                .any(|e| matches!(e, EngineEvent::StartKyoku { .. }))
        {
            return Err("teacher-unproven-new-hand".into());
        }
        NoClaimOutcome::NewHand
    } else if after.is_done {
        if !delta.iter().any(|e| matches!(e, EngineEvent::EndKyoku)) {
            return Err("teacher-unproven-terminal".into());
        }
        NoClaimOutcome::Terminal
    } else if after.phase == Phase::WaitAct
        && after.current_player == (raw + 1) % 4
        && after.last_discard == Some((raw, tile))
        && after.current_claims.is_empty()
        && delta
            .iter()
            .any(|e| matches!(e, EngineEvent::Tsumo { actor, .. } if *actor == (raw + 1) % 4))
    {
        NoClaimOutcome::Continue
    } else {
        return Err("teacher-unproven-automatic-transition".into());
    };
    Ok(([false; 3], Transition::VerifiedNoClaim(transition)))
}

#[cfg(test)]
mod transition_tests {
    use super::*;
    /// Constructed upstream states deliberately bypass public projection; these
    /// tests isolate classification of automatic native transitions.
    #[test]
    fn automatic_exhaustive_draw_and_match_end_are_positive_transition_evidence() {
        for terminal in [false, true] {
            let mut game = Game::new("yonma", "000000000000002a").unwrap();
            if let GameStateVariant::FourPlayer(state) = &mut game.state {
                state.wall.drawable_count = 0;
                // Bankruptcy causes native match completion on settlement.
                if terminal {
                    state.players[1].score = -50000;
                }
            }
            let original = Game::from_state("yonma", game.state, game.initial_order);
            let mut verified = false;
            for candidate in original
                .choices(0)
                .as_array()
                .unwrap()
                .iter()
                .filter(|c| c["kind"] == "Discard")
            {
                let mut branch = original.clone();
                branch
                    .submit(original.revision, 0, candidate["id"].as_str().unwrap())
                    .unwrap();
                let result = read_branch(
                    &original,
                    &branch,
                    0,
                    candidate["tileId"].as_u64().unwrap() as u8,
                    &[0, 1, 2, 3],
                    &[1, 2, 3],
                )
                .unwrap();
                if let Transition::VerifiedNoClaim(outcome) = result.1 {
                    assert_eq!(result.0, [false; 3]);
                    assert_eq!(
                        outcome,
                        if terminal {
                            NoClaimOutcome::Terminal
                        } else {
                            NoClaimOutcome::NewHand
                        }
                    );
                    verified = true;
                    break;
                }
            }
            assert!(verified);
        }
    }
    #[test]
    fn automatic_abortive_draw_is_verified_before_new_hand_menus() {
        let mut game = Game::new("yonma", "000000000000002a").unwrap();
        if let GameStateVariant::FourPlayer(s) = &mut game.state {
            // Native four-riichi abort, exercised on a constructed boundary.
            for p in &mut s.players {
                p.riichi_declared = true;
            }
        }
        let original = Game::from_state("yonma", game.state, game.initial_order);
        let choices = original.choices(0);
        let c = choices
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["kind"] == "Discard")
            .unwrap();
        let mut branch = original.clone();
        branch.submit(0, 0, c["id"].as_str().unwrap()).unwrap();
        let result = read_branch(
            &original,
            &branch,
            0,
            c["tileId"].as_u64().unwrap() as u8,
            &[0, 1, 2, 3],
            &[1, 2, 3],
        )
        .unwrap();
        assert_eq!(
            result,
            (
                [false; 3],
                Transition::VerifiedNoClaim(NoClaimOutcome::NewHand)
            )
        );
    }
}
