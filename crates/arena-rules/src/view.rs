use crate::{notation::Face, profiles::Mode, projection::valid_id};
use serde_json::Value;
use std::collections::HashMap;

const MAX: i64 = 9_007_199_254_740_991;
fn record(v: &Value, keys: &[&str]) -> bool {
    v.as_object()
        .is_some_and(|o| o.len() == keys.len() && keys.iter().all(|k| o.contains_key(*k)))
}
fn list(v: &Value, min: usize, max: usize, check: impl Fn(&Value) -> bool) -> bool {
    v.as_array()
        .is_some_and(|a| a.len() >= min && a.len() <= max && a.iter().all(check))
}
fn array(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or(&[])
}
fn int(v: &Value, min: i64, max: i64) -> bool {
    v.as_i64().is_some_and(|n| n >= min && n <= max)
}
fn number(v: &Value) -> usize {
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0)
}
fn id(v: &Value) -> bool {
    v.as_str().is_some_and(valid_id)
}
fn unique(values: &[Value]) -> bool {
    values
        .iter()
        .enumerate()
        .all(|(i, v)| !values[..i].contains(v))
}
fn unique_by(values: &[Value], key: &str) -> bool {
    unique(&values.iter().map(|v| v[key].clone()).collect::<Vec<_>>())
}
fn nullable(v: &Value, check: impl Fn(&Value) -> bool) -> bool {
    v.is_null() || check(v)
}
fn seat(v: &Value, mode: Mode) -> bool {
    int(v, 0, mode.seat_count() as i64 - 1)
}
fn tile(v: &Value, mode: Mode) -> bool {
    v.as_str()
        .and_then(|s| s.parse::<Face>().ok())
        .is_some_and(|t| t.allowed(mode))
}
fn tiles(v: &Value, mode: Mode, min: usize, max: usize) -> bool {
    list(v, min, max, |v| tile(v, mode))
}
fn normal(v: &Value) -> Option<Face> {
    v.as_str()
        .and_then(|s| s.parse::<Face>().ok())
        .map(Face::normal)
}
fn vector(v: &Value, mode: Mode) -> bool {
    list(v, mode.seat_count(), mode.seat_count(), |v| {
        int(v, -MAX, MAX)
    })
}
fn total(mode: Mode) -> usize {
    if mode == Mode::Sanma { 108 } else { 136 }
}
fn opening(v: &Value, dealer: usize) -> bool {
    let dice = |v: &Value| list(v, 2, 2, |d| int(d, 1, 6));
    record(
        v,
        &[
            "layoutId",
            "seatDice",
            "cutDice",
            "cutSide",
            "cutStackFromRight",
        ],
    ) && v["layoutId"] == "bakkai.saki-wall.2"
        && dice(&v["seatDice"])
        && dice(&v["cutDice"])
        && int(&v["cutSide"], 0, 3)
        && number(&v["cutSide"])
            == (dealer + number(&v["cutDice"][0]) + number(&v["cutDice"][1]) - 1) % 4
        && int(&v["cutStackFromRight"], 2, 12)
        && number(&v["cutStackFromRight"]) == number(&v["cutDice"][0]) + number(&v["cutDice"][1])
}
fn hand(v: &Value, mode: Mode) -> bool {
    let mut keys = vec![
        "handId",
        "roundWind",
        "handNumber",
        "dealerSeat",
        "honba",
        "riichiSticks",
    ];
    if v.get("opening").is_some() {
        keys.push("opening");
    }
    record(v, &keys)
        && id(&v["handId"])
        && int(&v["roundWind"], 0, 3)
        && int(&v["handNumber"], 1, mode.seat_count() as i64)
        && seat(&v["dealerSeat"], mode)
        && int(&v["honba"], 0, MAX)
        && int(&v["riichiSticks"], 0, MAX / 1000)
        && v.get("opening")
            .is_none_or(|o| opening(o, number(&v["dealerSeat"])))
}
fn own(v: &Value, mode: Mode) -> bool {
    let tile_ref =
        |v: &Value| record(v, &["ref", "tile"]) && id(&v["ref"]) && tile(&v["tile"], mode);
    if !record(v, &["handViewId", "concealed", "drawn"])
        || !id(&v["handViewId"])
        || !list(&v["concealed"], 0, 14, tile_ref)
        || !nullable(&v["drawn"], tile_ref)
    {
        return false;
    }
    let mut all = array(&v["concealed"]).to_vec();
    if !v["drawn"].is_null() {
        all.push(v["drawn"].clone());
    }
    all.len() <= 14
        && unique_by(&all, "ref")
        && all.iter().all(|x| {
            all.iter()
                .filter(|y| normal(&y["tile"]) == normal(&x["tile"]))
                .count()
                <= 4
                && (!x["tile"].as_str().is_some_and(|t| t.ends_with('0'))
                    || all.iter().filter(|y| y["tile"] == x["tile"]).count() <= 4)
        })
}
fn group(v: &Value, kind: &str, mode: Mode) -> bool {
    let count = if ["Chi", "Pon"].contains(&kind) { 3 } else { 4 };
    if !tiles(v, mode, count, count) {
        return false;
    }
    let values: Vec<Face> = array(v).iter().filter_map(normal).collect();
    if kind != "Chi" {
        return values.iter().all(|t| *t == values[0]);
    }
    let mut ranks = values.iter().map(|t| t.rank()).collect::<Vec<_>>();
    ranks.sort();
    mode == Mode::Yonma
        && values[0].suit() != 3
        && values.iter().all(|t| t.suit() == values[0].suit())
        && ranks[1] == ranks[0] + 1
        && ranks[2] == ranks[1] + 1
}
fn meld(v: &Value, mode: Mode, owner: usize) -> bool {
    let kind = v["kind"].as_str().unwrap_or("");
    if !record(
        v,
        &[
            "meldId",
            "kind",
            "tiles",
            "sourceSeat",
            "calledIndex",
            "addedIndex",
            "riverId",
        ],
    ) || !id(&v["meldId"])
        || !["Chi", "Pon", "KanOpen", "KanClosed", "KanAdded"].contains(&kind)
        || !group(&v["tiles"], kind, mode)
    {
        return false;
    }
    if kind == "KanClosed" {
        return ["sourceSeat", "calledIndex", "addedIndex", "riverId"]
            .iter()
            .all(|k| v[*k].is_null());
    }
    seat(&v["sourceSeat"], mode)
        && number(&v["sourceSeat"]) != owner
        && id(&v["riverId"])
        && (if kind == "Chi" {
            number(&v["sourceSeat"]) == (owner + mode.seat_count() - 1) % mode.seat_count()
                && int(&v["calledIndex"], 0, 2)
        } else {
            v["calledIndex"] == if kind == "KanOpen" { 3 } else { 2 }
        })
        && (if kind == "KanAdded" {
            v["addedIndex"] == 3
        } else {
            v["addedIndex"].is_null()
        })
}
fn extraction(v: &Value, mode: Mode, with_seat: bool) -> bool {
    mode == Mode::Sanma
        && record(
            v,
            if with_seat {
                &["extractionId", "seatId", "tile"]
            } else {
                &["extractionId", "tile"]
            },
        )
        && id(&v["extractionId"])
        && v["tile"] == "z4"
        && (!with_seat || seat(&v["seatId"], mode))
}
fn seat_view(v: &Value, mode: Mode) -> bool {
    if !record(
        v,
        &[
            "seatId",
            "anchorIndex",
            "wind",
            "handCount",
            "hasDrawnTile",
            "river",
            "melds",
            "riichi",
            "northExtractions",
        ],
    ) || !seat(&v["seatId"], mode)
        || v["anchorIndex"] != v["seatId"]
        || !seat(&v["wind"], mode)
        || !int(&v["handCount"], 0, 14)
        || !v["hasDrawnTile"].is_boolean()
        || (v["hasDrawnTile"] == true && v["handCount"] == 0)
        || !["None", "Pending", "Established"]
            .iter()
            .any(|s| v["riichi"] == *s)
    {
        return false;
    }
    let owner = number(&v["seatId"]);
    list(&v["river"], 0, total(mode), |r| river(r, mode, owner))
        && unique_by(array(&v["river"]), "riverId")
        && list(&v["melds"], 0, 4, |m| meld(m, mode, owner))
        && unique_by(array(&v["melds"]), "meldId")
        && list(
            &v["northExtractions"],
            0,
            if mode == Mode::Sanma { 4 } else { 0 },
            |n| extraction(n, mode, false),
        )
        && unique_by(array(&v["northExtractions"]), "extractionId")
}
fn wall(v: &Value, mode: Mode) -> bool {
    let offsets = |a: &Value| {
        list(a, 0, total(mode), |i| int(i, 0, total(mode) as i64 - 1))
            && array(a)
                .windows(2)
                .all(|pair| number(&pair[0]) < number(&pair[1]))
    };
    if !record(
        v,
        &[
            "layoutId",
            "occupiedOffsets",
            "liveOffsets",
            "deadOffsets",
            "indicators",
            "lastDraw",
        ],
    ) || v["layoutId"] != "bakkai.saki-wall.2"
        || !["occupiedOffsets", "liveOffsets", "deadOffsets"]
            .iter()
            .all(|k| offsets(&v[*k]))
    {
        return false;
    }
    let mut combined = array(&v["liveOffsets"]).to_vec();
    combined.extend_from_slice(array(&v["deadOffsets"]));
    combined.sort_by_key(number);
    array(&v["occupiedOffsets"]) == combined
        && list(&v["indicators"], 1, 5, |i| {
            record(i, &["offset", "tile"])
                && int(&i["offset"], 0, total(mode) as i64 - 1)
                && tile(&i["tile"], mode)
                && array(&v["occupiedOffsets"]).contains(&i["offset"])
        })
        && unique_by(array(&v["indicators"]), "offset")
        && nullable(&v["lastDraw"], |d| {
            record(d, &["offset", "kind", "seatId"])
                && int(&d["offset"], 0, total(mode) as i64 - 1)
                && ["Live", "Rinshan"].iter().any(|k| d["kind"] == *k)
                && seat(&d["seatId"], mode)
                && !array(&v["occupiedOffsets"]).contains(&d["offset"])
        })
}
fn target<'a>(t: &Value, view: &'a Value, mode: Mode, kind: &str) -> Option<&'a Value> {
    let field = match kind {
        "RiverTile" => "riverId",
        "Kan" => "kanId",
        "Kita" => "extractionId",
        "Meld" => "meldId",
        _ => return None,
    };
    if !record(t, &["kind", "seatId", field])
        || t["kind"] != kind
        || !seat(&t["seatId"], mode)
        || !id(&t[field])
    {
        return None;
    }
    let other = t["seatId"] != view["viewerSeat"];
    match kind {
        "RiverTile" if other && t["seatId"] == view["turnSeat"] => {
            array(&view["seats"][number(&t["seatId"])]["river"])
                .last()
                .filter(|r| r["riverId"] == t["riverId"] && r["calledBy"].is_null())
        }
        "Kan" if other => Some(&view["pendingKan"])
            .filter(|p| p["seatId"] == t["seatId"] && p["kanId"] == t["kanId"]),
        "Kita" if other && mode == Mode::Sanma => Some(&view["pendingKita"])
            .filter(|p| p["seatId"] == t["seatId"] && p["extractionId"] == t["extractionId"]),
        "Meld" if !other => array(&view["seats"][number(&t["seatId"])]["melds"])
            .iter()
            .find(|m| m["meldId"] == t["meldId"] && m["kind"] == "Pon"),
        _ => None,
    }
}
fn action(a: &Value, v: &Value, mode: Mode, refs: &HashMap<String, Value>) -> bool {
    if !id(&a["actionId"]) {
        return false;
    }
    let own = v["decision"]["kind"] == "OwnTurn";
    let lookup = |key: &str| refs.get(a[key].as_str().unwrap_or(""));
    let consume = |rs: &Value, faces: Vec<Value>| {
        if !list(rs, faces.len(), faces.len(), id) || !unique(array(rs)) {
            return false;
        }
        let mut actual = Vec::new();
        for r in array(rs) {
            let Some(tile) = refs.get(r.as_str().unwrap_or("")) else {
                return false;
            };
            actual.push(tile.clone());
        }
        let mut expected = faces;
        actual.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
        expected.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
        actual == expected
    };
    match a["kind"].as_str().unwrap_or("") {
        "Kita" => {
            mode == Mode::Sanma
                && own
                && record(a, &["actionId", "kind", "tileRef", "tile"])
                && id(&a["tileRef"])
                && a["tile"] == "z4"
                && lookup("tileRef") == Some(&a["tile"])
                && (v["seats"][number(&v["viewerSeat"])]["riichi"] != "Established"
                    || v["self"]["drawn"]["ref"] == a["tileRef"])
        }
        "Discard" | "RiichiDiscard" => {
            own && record(a, &["actionId", "kind", "tileRef", "tile", "fromDraw"])
                && id(&a["tileRef"])
                && tile(&a["tile"], mode)
                && lookup("tileRef") == Some(&a["tile"])
                && a["fromDraw"].as_bool() == Some(v["self"]["drawn"]["ref"] == a["tileRef"])
        }
        "Tsumo" => {
            own && record(a, &["actionId", "kind", "tileRef"])
                && id(&a["tileRef"])
                && a["tileRef"] == v["self"]["drawn"]["ref"]
        }
        "AbortNine" => own && record(a, &["actionId", "kind"]),
        "Pass" => !own && record(a, &["actionId", "kind"]),
        "Ron" => {
            !own && record(a, &["actionId", "kind", "target"])
                && ["RiverTile", "Kan", "Kita"].iter().any(|kind| {
                    a["target"]["kind"] == *kind && target(&a["target"], v, mode, kind).is_some()
                })
        }
        "Chi" | "Pon" | "KanOpen" => {
            let kind = a["kind"].as_str().unwrap_or("");
            if own
                || !record(
                    a,
                    &[
                        "actionId",
                        "kind",
                        "consumeRefs",
                        "tiles",
                        "calledIndex",
                        "target",
                    ],
                )
                || !group(&a["tiles"], kind, mode)
            {
                return false;
            }
            let Some(t) = target(&a["target"], v, mode, "RiverTile") else {
                return false;
            };
            int(&a["calledIndex"], 0, array(&a["tiles"]).len() as i64 - 1)
                && t["tile"] == a["tiles"][number(&a["calledIndex"])]
                && (kind != "Chi"
                    || number(&a["target"]["seatId"])
                        == (number(&v["viewerSeat"]) + mode.seat_count() - 1) % mode.seat_count())
                && consume(
                    &a["consumeRefs"],
                    array(&a["tiles"])
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != number(&a["calledIndex"]))
                        .map(|(_, t)| t.clone())
                        .collect(),
                )
        }
        "KanClosed" => {
            own && record(a, &["actionId", "kind", "consumeRefs", "tiles"])
                && group(&a["tiles"], "KanClosed", mode)
                && consume(&a["consumeRefs"], array(&a["tiles"]).to_vec())
        }
        "KanAdded" => {
            own && record(a, &["actionId", "kind", "consumeRefs", "tile", "target"])
                && tile(&a["tile"], mode)
                && target(&a["target"], v, mode, "Meld").is_some_and(|t| {
                    normal(&a["tile"]) == normal(&t["tiles"][0])
                        && consume(&a["consumeRefs"], vec![a["tile"].clone()])
                })
        }
        _ => false,
    }
}

pub fn validate_view(v: &Value) -> Result<Mode, &'static str> {
    let mode = Mode::from_profile_id(
        v["profileId"]
            .as_str()
            .ok_or("invalid current rules view")?,
    )?;
    if valid(v, mode) {
        Ok(mode)
    } else {
        Err("invalid current rules view")
    }
}
fn reveal(v: &Value, mode: Mode) -> bool {
    record(v, &["seatId", "concealed", "winningTile"])
        && seat(&v["seatId"], mode)
        && tiles(&v["concealed"], mode, 0, 14)
        && nullable(&v["winningTile"], |t| tile(t, mode))
        && array(&v["concealed"]).len() + usize::from(!v["winningTile"].is_null()) <= 14
}
fn proposal(v: &Value, mode: Mode) -> bool {
    record(v, &["kanId", "seatId", "kind", "tiles", "targetMeldId"])
        && id(&v["kanId"])
        && seat(&v["seatId"], mode)
        && ["KanClosed", "KanAdded"]
            .iter()
            .any(|k| v["kind"] == *k && group(&v["tiles"], k, mode))
        && if v["kind"] == "KanClosed" {
            v["targetMeldId"].is_null()
        } else {
            id(&v["targetMeldId"])
        }
}
fn river(v: &Value, mode: Mode, owner: usize) -> bool {
    record(
        v,
        &[
            "riverId",
            "tile",
            "fromDraw",
            "riichiDeclaration",
            "calledBy",
        ],
    ) && id(&v["riverId"])
        && tile(&v["tile"], mode)
        && v["fromDraw"].is_boolean()
        && v["riichiDeclaration"].is_boolean()
        && nullable(&v["calledBy"], |s| seat(s, mode) && number(s) != owner)
}
fn result(v: &Value, mode: Mode) -> bool {
    // placementTenths is optional: older records leave it out.
    (if v.get("placementTenths").is_some() {
        record(v, &["points", "rank", "reason", "placementTenths"])
            && vector(&v["placementTenths"], mode)
    } else {
        record(v, &["points", "rank", "reason"])
    }) && vector(&v["points"], mode)
        && list(&v["rank"], mode.seat_count(), mode.seat_count(), |r| {
            int(r, 1, mode.seat_count() as i64)
        })
        && unique(array(&v["rank"]))
        && v["reason"] == "engine-complete"
}
// The fu kinds a breakdown may carry (bakkai_rules::fu).
const FU_KINDS: [&str; 15] = [
    "base",
    "chiitoitsu",
    "pinfuTsumo",
    "menzenRon",
    "tsumo",
    "pair",
    "kanchan",
    "penchan",
    "tanki",
    "openTriplet",
    "closedTriplet",
    "openKan",
    "closedKan",
    "openRonMinimum",
    "roundUp",
];
fn score(v: &Value, mode: Mode, winner: usize) -> bool {
    // fuParts is optional: older records and hands without a breakdown leave it out.
    let parts = v.get("fuParts");
    (if parts.is_some() {
        record(
            v,
            &["fu", "han", "yakumanUnits", "basePoints", "yaku", "fuParts"],
        ) && list(&v["fuParts"], 1, 16, |p| {
            record(p, &["kind", "fu", "tile"])
                && p["kind"].as_str().is_some_and(|k| FU_KINDS.contains(&k))
                && int(&p["fu"], 1, 110)
                && nullable(&p["tile"], |t| tile(t, mode))
        }) && v["fu"].as_u64()
            == Some(
                array(&v["fuParts"])
                    .iter()
                    .filter_map(|p| p["fu"].as_u64())
                    .sum(),
            )
    } else {
        record(v, &["fu", "han", "yakumanUnits", "basePoints", "yaku"])
    }) && ["fu", "han", "yakumanUnits"]
        .iter()
        .all(|k| nullable(&v[*k], |x| int(x, 0, MAX)))
        && int(&v["basePoints"], 0, MAX)
        && list(&v["yaku"], 1, 64, |y| {
            record(y, &["name", "han", "yakumanUnits", "responsibleSeat"])
                && y["name"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty() && s.encode_utf16().count() <= 64)
                && ((int(&y["han"], 1, MAX) && y["yakumanUnits"].is_null())
                    || (y["han"].is_null() && int(&y["yakumanUnits"], 1, MAX)))
                && nullable(&y["responsibleSeat"], |s| {
                    seat(s, mode) && number(s) != winner && !y["yakumanUnits"].is_null()
                })
        })
}
pub fn validate_event(e: &Value, mode: Mode, viewer: usize) -> Result<(), &'static str> {
    let valid = || {
        if viewer >= mode.seat_count()
            || !record(e, &["contractVersion", "eventId", "handId", "type", "data"])
            || e["contractVersion"] != "bakkai.rules-view.1"
            || !id(&e["eventId"])
            || !id(&e["handId"])
        {
            return false;
        }
        let d = &e["data"];
        let s = |x: &Value| seat(x, mode);
        match e["type"].as_str() {
            Some("HandStarted") => {
                record(d, &["hand", "points", "indicator"])
                    && hand(&d["hand"], mode)
                    && d["hand"]["handId"] == e["handId"]
                    && vector(&d["points"], mode)
                    && tile(&d["indicator"], mode)
            }
            Some("OwnHandDealt") => {
                record(d, &["seatId", "tiles"])
                    && d["seatId"] == viewer
                    && tiles(&d["tiles"], mode, 13, 13)
            }
            Some("TileDrawn") => {
                record(
                    d,
                    &[
                        "seatId",
                        "rinshan",
                        "handCount",
                        "wallRemaining",
                        "wallOffset",
                    ],
                ) && s(&d["seatId"])
                    && d["rinshan"].is_boolean()
                    && int(&d["handCount"], 1, 14)
                    && int(
                        &d["wallRemaining"],
                        0,
                        (total(mode) - 13 * mode.seat_count() - 14) as i64,
                    )
                    && int(&d["wallOffset"], 0, total(mode) as i64 - 1)
            }
            Some("OwnTileDrawn") => {
                record(d, &["seatId", "tile"]) && d["seatId"] == viewer && tile(&d["tile"], mode)
            }
            Some("TileDiscarded") => {
                record(d, &["seatId", "discard"])
                    && s(&d["seatId"])
                    && river(&d["discard"], mode, number(&d["seatId"]))
            }
            Some("MeldCommitted") => {
                record(d, &["seatId", "meld"])
                    && s(&d["seatId"])
                    && meld(&d["meld"], mode, number(&d["seatId"]))
            }
            Some("KanDeclared") => record(d, &["proposal"]) && proposal(&d["proposal"], mode),
            Some("KanRobbed") => {
                record(d, &["seatId", "kanId", "tile"])
                    && s(&d["seatId"])
                    && id(&d["kanId"])
                    && tile(&d["tile"], mode)
            }
            Some("KanCancelled") => {
                record(d, &["seatId", "kanId", "reason"])
                    && s(&d["seatId"])
                    && id(&d["kanId"])
                    && matches!(
                        d["reason"].as_str(),
                        Some(
                            "exhaustive"
                                | "nagashi"
                                | "nine-kinds"
                                | "four-riichi"
                                | "four-winds"
                                | "four-kans"
                                | "triple-ron"
                        )
                    )
            }
            Some("KitaDeclared" | "KitaCommitted" | "KitaRobbed") => extraction(d, mode, true),
            Some("RiichiEstablished") => {
                record(d, &["seatId", "level"]) && s(&d["seatId"]) && int(&d["level"], 1, 2)
            }
            Some("RiichiCancelled") => {
                record(d, &["seatId", "reason"])
                    && s(&d["seatId"])
                    && matches!(
                        d["reason"].as_str(),
                        Some(
                            "ron"
                                | "exhaustive"
                                | "nagashi"
                                | "nine-kinds"
                                | "four-riichi"
                                | "four-winds"
                                | "four-kans"
                                | "triple-ron"
                        )
                    )
            }
            Some("DoraRevealed") => {
                record(d, &["indicator", "wallOffset"])
                    && tile(&d["indicator"], mode)
                    && int(&d["wallOffset"], 0, total(mode) as i64 - 1)
            }
            Some("HandWon") => {
                record(
                    d,
                    &[
                        "winnerSeat",
                        "sourceSeat",
                        "reveal",
                        "score",
                        "deltas",
                        "uraIndicators",
                    ],
                ) && s(&d["winnerSeat"])
                    && nullable(&d["sourceSeat"], |x| s(x) && *x != d["winnerSeat"])
                    && reveal(&d["reveal"], mode)
                    && d["reveal"]["seatId"] == d["winnerSeat"]
                    && !d["reveal"]["winningTile"].is_null()
                    && score(&d["score"], mode, number(&d["winnerSeat"]))
                    && vector(&d["deltas"], mode)
                    && tiles(&d["uraIndicators"], mode, 0, 5)
            }
            Some("HandDrawn") => {
                let seats = |v: &Value| list(v, 0, mode.seat_count(), s) && unique(array(v));
                if !record(
                    d,
                    &[
                        "reason",
                        "qualifyingSeats",
                        "tenpaiSeats",
                        "reveals",
                        "deltas",
                    ],
                ) || !seats(&d["qualifyingSeats"])
                    || !seats(&d["tenpaiSeats"])
                    || !list(&d["reveals"], 0, mode.seat_count(), |r| {
                        reveal(r, mode) && r["winningTile"].is_null()
                    })
                    || !vector(&d["deltas"], mode)
                {
                    return false;
                }
                match d["reason"].as_str() {
                    Some("exhaustive") => {
                        array(&d["qualifyingSeats"]).is_empty()
                            && array(&d["reveals"])
                                .iter()
                                .map(|r| r["seatId"].clone())
                                .collect::<Vec<_>>()
                                == array(&d["tenpaiSeats"])
                    }
                    Some("nagashi") => {
                        !array(&d["qualifyingSeats"]).is_empty()
                            && array(&d["tenpaiSeats"]).is_empty()
                            && array(&d["reveals"]).is_empty()
                    }
                    Some(
                        reason @ ("nine-kinds" | "four-riichi" | "four-winds" | "four-kans"
                        | "triple-ron"),
                    ) => {
                        ["qualifyingSeats", "tenpaiSeats", "reveals"]
                            .iter()
                            .all(|k| array(&d[*k]).is_empty())
                            && array(&d["deltas"]).iter().all(|x| *x == 0)
                            && (mode == Mode::Yonma
                                || !["four-riichi", "four-winds", "triple-ron"].contains(&reason))
                    }
                    _ => false,
                }
            }
            Some("MatchEnded") => record(d, &["result"]) && result(&d["result"], mode),
            _ => false,
        }
    };
    if valid() {
        Ok(())
    } else {
        Err("invalid current rules event")
    }
}
fn tenpai_hint(h: &Value, mode: Mode, refs: &HashMap<String, Value>) -> bool {
    let tier = |t: &Value| {
        ["mangan", "haneman", "baiman", "sanbaiman", "yakuman"]
            .iter()
            .any(|k| t == *k)
    };
    let cond = |c: &Value| match c["kind"].as_str() {
        Some("riichi" | "declared") => record(c, &["kind"]),
        Some("tiles") => {
            record(c, &["kind", "tiles"])
                && tiles(&c["tiles"], mode, 1, 34)
                && unique(array(&c["tiles"]))
        }
        _ => false,
    };
    let yaku = |y: &Value| {
        record(y, &["name", "han", "yakuman", "cond"])
            && y["name"]
                .as_str()
                .is_some_and(|s| !s.is_empty() && s.encode_utf16().count() <= 64)
            && ((int(&y["han"], 1, MAX) && y["yakuman"].is_null())
                || (y["han"].is_null() && int(&y["yakuman"], 1, MAX)))
            && nullable(&y["cond"], cond)
    };
    let wait = |w: &Value| {
        record(
            w,
            &[
                "tile",
                "left",
                "ron",
                "basePoints",
                "baseTier",
                "maxPoints",
                "maxTier",
            ],
        ) && tile(&w["tile"], mode)
            && !w["tile"].as_str().is_some_and(|s| s.ends_with('0'))
            && int(&w["left"], 0, 4)
            && w["ron"].is_boolean()
            && nullable(&w["basePoints"], |x| int(x, 0, MAX))
            && nullable(&w["baseTier"], tier)
            && nullable(&w["maxPoints"], |x| int(x, 0, MAX))
            && nullable(&w["maxTier"], tier)
    };
    let preview = |p: &Value| {
        record(
            p,
            &[
                "waits",
                "certain",
                "possible",
                "certainHan",
                "possibleHan",
                "minTier",
                "maxTier",
                "furiten",
                "karaten",
                "luck",
            ],
        ) && list(&p["waits"], 1, 34, wait)
            && unique_by(array(&p["waits"]), "tile")
            && list(&p["certain"], 0, 64, yaku)
            && list(&p["possible"], 0, 64, yaku)
            && nullable(&p["certainHan"], |x| int(x, 0, MAX))
            && nullable(&p["possibleHan"], |x| int(x, 0, MAX))
            && nullable(&p["minTier"], tier)
            && nullable(&p["maxTier"], tier)
            && p["furiten"].is_boolean()
            && p["karaten"].is_boolean()
            && p["luck"].is_boolean()
    };
    record(h, &["discards", "previews", "riichiPreviews", "current"])
        && list(&h["discards"], 0, 14, |r| {
            id(r) && refs.contains_key(r.as_str().unwrap_or(""))
        })
        && unique(array(&h["discards"]))
        && h["previews"].as_object().is_some_and(|m| {
            m.len() == array(&h["discards"]).len()
                && array(&h["discards"])
                    .iter()
                    .all(|r| r.as_str().is_some_and(|k| m.get(k).is_some_and(preview)))
        })
        && h["riichiPreviews"].as_object().is_some_and(|m| {
            m.iter().all(|(k, p)| {
                array(&h["discards"])
                    .iter()
                    .any(|r| r.as_str() == Some(k.as_str()))
                    && preview(p)
            })
        })
        && nullable(&h["current"], preview)
        && (!array(&h["discards"]).is_empty() || !h["current"].is_null())
}
fn valid(v: &Value, mode: Mode) -> bool {
    let n = mode.seat_count();
    let mut keys = vec![
        "contractVersion",
        "adapterVersion",
        "profileId",
        "runtimeVersion",
        "viewerSeat",
        "seatCount",
        "tableLayoutId",
        "initialDealerSeat",
        "status",
        "hand",
        "turnSeat",
        "points",
        "wallRemaining",
        "indicators",
        "seats",
        "reveals",
        "pendingKan",
        "self",
        "decision",
        "result",
        "pendingKita",
        "wall",
    ];
    if v.get("tenpaiHint").is_some() {
        keys.push("tenpaiHint");
    }
    if !record(v, &keys)
        || v["contractVersion"] != "bakkai.rules-view.1"
        || v["adapterVersion"] != "bakkai-riichienv-adapter.1"
        || v["runtimeVersion"] != "bakkai-riichienv-runtime.1"
        || v["tableLayoutId"] != "bakkai.square-four-anchors.1"
        || v["seatCount"] != n
        || !seat(&v["viewerSeat"], mode)
        || !seat(&v["initialDealerSeat"], mode)
        || !["Playing", "Ended"].iter().any(|s| v["status"] == *s)
        || !hand(&v["hand"], mode)
        || !nullable(&v["turnSeat"], |s| seat(s, mode))
        || !vector(&v["points"], mode)
        || !int(&v["wallRemaining"], 0, (total(mode) - 13 * n - 14) as i64)
        || !tiles(&v["indicators"], mode, 1, 5)
        || !list(&v["seats"], n, n, |s| seat_view(s, mode))
        || !own(&v["self"], mode)
    {
        return false;
    }
    if !list(&v["reveals"], 0, n, |r| reveal(r, mode))
        || !unique_by(array(&v["reveals"]), "seatId")
        || !nullable(&v["pendingKita"], |p| extraction(p, mode, true))
        || !nullable(&v["pendingKan"], |p| proposal(p, mode))
        || !wall(&v["wall"], mode)
        || number(&v["wallRemaining"]) != array(&v["wall"]["liveOffsets"]).len()
        || array(&v["indicators"])
            != array(&v["wall"]["indicators"])
                .iter()
                .map(|i| i["tile"].clone())
                .collect::<Vec<_>>()
        || (!v["pendingKita"].is_null() && !v["pendingKan"].is_null())
    {
        return false;
    }
    if !array(&v["seats"]).iter().enumerate().all(|(i, s)| {
        s["seatId"] == i && number(&s["wind"]) == (i + n - number(&v["hand"]["dealerSeat"])) % n
    }) || number(&v["hand"]["dealerSeat"])
        != (number(&v["initialDealerSeat"]) + number(&v["hand"]["handNumber"]) - 1) % n
    {
        return false;
    }
    if let Some(o) = v["hand"].get("opening")
        && (number(&o["seatDice"][0]) + number(&o["seatDice"][1]) - 1) % n
            != number(&v["initialDealerSeat"])
    {
        return false;
    }
    let own_seat = &v["seats"][number(&v["viewerSeat"])];
    if number(&own_seat["handCount"])
        != array(&v["self"]["concealed"]).len() + usize::from(!v["self"]["drawn"].is_null())
        || own_seat["hasDrawnTile"].as_bool() != Some(!v["self"]["drawn"].is_null())
    {
        return false;
    }
    for (group, key) in [
        ("river", "riverId"),
        ("melds", "meldId"),
        ("northExtractions", "extractionId"),
    ] {
        let ids: Vec<Value> = array(&v["seats"])
            .iter()
            .flat_map(|s| array(&s[group]).iter().map(|item| item[key].clone()))
            .collect();
        if !unique(&ids)
            || (group == "northExtractions"
                && (ids.len() > 4
                    || (!v["pendingKita"].is_null()
                        && ids.contains(&v["pendingKita"]["extractionId"]))))
        {
            return false;
        }
    }
    for s in array(&v["seats"]) {
        for m in array(&s["melds"]) {
            if !m["sourceSeat"].is_null()
                && !array(&v["seats"][number(&m["sourceSeat"])]["river"])
                    .iter()
                    .any(|r| {
                        r["riverId"] == m["riverId"]
                            && r["calledBy"] == s["seatId"]
                            && r["tile"] == m["tiles"][number(&m["calledIndex"])]
                    })
            {
                return false;
            }
        }
    }
    if v["pendingKan"]["kind"] == "KanAdded" {
        let p = &v["pendingKan"];
        if !array(&v["seats"][number(&p["seatId"])]["melds"])
            .iter()
            .any(|m| {
                m["meldId"] == p["targetMeldId"]
                    && m["kind"] == "Pon"
                    && array(&m["tiles"]) == &array(&p["tiles"])[..3]
            })
        {
            return false;
        }
    }
    if v["status"] == "Ended" {
        let r = &v["result"];
        return v["decision"].is_null()
            && v.get("tenpaiHint").is_none_or(Value::is_null)
            && result(r, mode)
            && r["points"] == v["points"]
            && v["turnSeat"].is_null()
            && v["pendingKan"].is_null()
            && v["pendingKita"].is_null();
    }
    if !v["result"].is_null() {
        return false;
    }
    let mut refs: HashMap<String, Value> = array(&v["self"]["concealed"])
        .iter()
        .map(|t| {
            (
                t["ref"].as_str().unwrap_or("").to_owned(),
                t["tile"].clone(),
            )
        })
        .collect();
    if !v["self"]["drawn"].is_null() {
        let t = &v["self"]["drawn"];
        refs.insert(
            t["ref"].as_str().unwrap_or("").to_owned(),
            t["tile"].clone(),
        );
    }
    if !v
        .get("tenpaiHint")
        .is_none_or(|h| nullable(h, |x| tenpai_hint(x, mode, &refs)))
    {
        return false;
    }
    if v["decision"].is_null() {
        return true;
    }
    let d = &v["decision"];
    if !record(d, &["decisionId", "kind", "actions"])
        || !id(&d["decisionId"])
        || !["OwnTurn", "Respond"].iter().any(|k| d["kind"] == *k)
        || (if d["kind"] == "OwnTurn" {
            v["turnSeat"] != v["viewerSeat"]
        } else {
            v["turnSeat"] == v["viewerSeat"]
        })
    {
        return false;
    }
    list(&d["actions"], 1, 256, |a| action(a, v, mode, &refs))
        && unique_by(array(&d["actions"]), "actionId")
}
