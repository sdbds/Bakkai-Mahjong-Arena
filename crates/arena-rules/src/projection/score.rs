use super::{
    native::{Frame, Tile, faces},
    rotate,
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Win {
    winner_seat: usize,
    source_seat: Option<usize>,
    concealed_ids: Vec<Tile>,
    winning_tile_id: Tile,
    deltas: Vec<i32>,
    ura_ids: Vec<Tile>,
    score: Score,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Score {
    yaku_ids: Vec<u32>,
    yaku_names: Vec<String>,
    yaku_units: Vec<u32>,
    bonus_counts: Value,
    pao_seat: Option<usize>,
    yakuman: bool,
    han: u32,
    fu: u32,
    #[serde(default)]
    fu_parts: Option<Vec<FuPart>>,
    base_points: u32,
}
#[derive(Deserialize)]
struct FuPart {
    kind: String,
    fu: u32,
    tile: Option<String>,
}
pub struct YakuDetail {
    pub name: String,
    pub han: Option<u32>,
    pub yakuman_units: Option<u32>,
}

pub fn annotate_yaku(
    id: u32,
    raw_name: &str,
    yakuman_unit: u32,
    closed: bool,
    round_wind: u8,
    seat_wind: u8,
    bonus: [Option<u32>; 4],
) -> Result<YakuDetail, &'static str> {
    let winds = ["\u{6771}", "\u{5357}", "\u{897f}", "\u{5317}"];
    let mut name = raw_name.to_owned();
    let han = match id {
        0..=14 | 30 => Some(1),
        15..=25 => Some(if [15, 16, 17].contains(&id) && !closed {
            1
        } else {
            2
        }),
        26..=28 => Some(if id != 28 && !closed { 2 } else { 3 }),
        29 => Some(if closed { 6 } else { 5 }),
        31..=34 => Some(bonus[(id - 31) as usize].ok_or("missing bonus count")?),
        _ => None,
    };
    let yakuman_units = (id >= 35).then_some(yakuman_unit);
    if (7..=9).contains(&id) {
        name = format!(
            "\u{7ffb}\u{724c} {}",
            ["\u{767d}", "\u{767c}", "\u{4e2d}"][(id - 7) as usize]
        );
    }
    if id == 10 {
        name = format!(
            "\u{81ea}\u{98a8} {}",
            winds.get(seat_wind as usize).ok_or("invalid seat wind")?
        );
    }
    if id == 11 {
        name = format!(
            "\u{5834}\u{98a8} {}",
            winds.get(round_wind as usize).ok_or("invalid round wind")?
        );
    }
    if name.is_empty() || han == Some(0) {
        return Err("invalid engine yaku detail");
    }
    Ok(YakuDetail {
        name,
        han,
        yakuman_units,
    })
}

pub(super) fn win(frame: &Frame, value: &Value, initial: usize) -> Result<Value, &'static str> {
    let result: Win =
        serde_json::from_value(value.clone()).map_err(|_| "invalid engine win result")?;
    let n = frame.players.len();
    let seat = |raw: usize| (raw + initial) % n;
    let player = frame
        .players
        .get(result.winner_seat)
        .ok_or("invalid winning seat")?;
    let closed = player.melds.iter().all(|m| m.kind == "KanClosed");
    let s = result.score;
    if s.yaku_ids.len() != s.yaku_names.len()
        || s.yaku_ids.len() != s.yaku_units.len()
        || result.deltas.len() != n
        || result.source_seat.is_some_and(|s| s >= n)
        || s.pao_seat.is_some_and(|s| s >= n)
    {
        return Err("invalid engine score shape");
    }
    let seat_wind = ((result.winner_seat + n - frame.round.dealer_seat) % n) as u8;
    let bonus =
        ["dora", "aka", "ura", "kita"].map(|key| s.bonus_counts[key].as_u64().map(|v| v as u32));
    let mut yaku = Vec::new();
    let mut units = 0;
    let mut total_han = 0;
    for (index, &id) in s.yaku_ids.iter().enumerate() {
        let detail = annotate_yaku(
            id,
            &s.yaku_names[index],
            s.yaku_units[index],
            closed,
            frame.round.round_wind,
            seat_wind,
            bonus,
        )?;
        units += detail.yakuman_units.unwrap_or(0);
        total_han += detail.han.unwrap_or(0);
        yaku.push(json!({"name":detail.name,"han":detail.han,"yakumanUnits":detail.yakuman_units,"responsibleSeat":s.pao_seat.filter(|_| [37,50].contains(&id)).map(seat)}));
    }
    if (if s.yakuman { units * 13 } else { total_han }) != s.han {
        return Err("engine yaku annotations disagree with its score");
    }
    // The fu breakdown, when the engine has one, must add up to its total.
    let fu_parts = match &s.fu_parts {
        Some(parts) if !s.yakuman => {
            if parts.iter().map(|p| p.fu).sum::<u32>() != s.fu {
                return Err("engine fu breakdown disagrees with its score");
            }
            Some(
                parts
                    .iter()
                    .map(|p| json!({"kind":p.kind,"fu":p.fu,"tile":p.tile}))
                    .collect::<Vec<_>>(),
            )
        }
        _ => None,
    };
    let mut score = json!({"fu":(!s.yakuman).then_some(s.fu),"han":(!s.yakuman).then_some(s.han),"yakumanUnits":s.yakuman.then_some(units),"basePoints":s.base_points,"yaku":yaku});
    if let Some(parts) = fu_parts {
        score["fuParts"] = Value::Array(parts);
    }
    let aka = frame.aka_counts;
    Ok(
        json!({"winnerSeat":seat(result.winner_seat),"sourceSeat":result.source_seat.map(seat),
        "reveal":{"seatId":seat(result.winner_seat),"concealed":faces(&result.concealed_ids, aka),"winningTile":result.winning_tile_id.face(aka)},
        "score":score,
        "deltas":rotate(result.deltas,initial),"uraIndicators":if player.riichi_state == "established" {faces(&result.ura_ids, aka)} else {Vec::new()}}),
    )
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Draw {
    reason: String,
    deltas: Vec<i32>,
    qualifying_seats: Vec<usize>,
    tenpai_seats: Vec<usize>,
    reveals: Vec<Reveal>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Reveal {
    seat: usize,
    concealed_ids: Vec<Tile>,
}
pub(super) fn draw(
    frame: &Frame,
    value: &Value,
    initial: usize,
    n: usize,
) -> Result<Value, &'static str> {
    let result: Draw =
        serde_json::from_value(value.clone()).map_err(|_| "invalid engine draw result")?;
    let reason = match result.reason.as_str() {
        "exhaustive_draw" => "exhaustive",
        "nagashimangan" => "nagashi",
        "kyushu_kyuhai" => "nine-kinds",
        "suucha_riichi" | "suuchariichi" => "four-riichi",
        "sufuurenta" => "four-winds",
        "suukansansen" => "four-kans",
        "sanchaho" => "triple-ron",
        _ => return Err("unknown engine draw reason"),
    };
    if result.deltas.len() != n
        || result
            .qualifying_seats
            .iter()
            .chain(&result.tenpai_seats)
            .any(|s| *s >= n)
        || result.reveals.iter().any(|r| r.seat >= n)
    {
        return Err("invalid engine draw seats");
    }
    let by_seat = |values: Vec<usize>| {
        let mut out: Vec<usize> = values.into_iter().map(|s| (s + initial) % n).collect();
        out.sort();
        out
    };
    let mut reveals = Vec::new();
    if reason == "exhaustive" {
        for r in result.reveals {
            reveals.push(json!({"seatId":(r.seat+initial)%n,"concealed":faces(&r.concealed_ids, frame.aka_counts),"winningTile":null}));
        }
        reveals.sort_by_key(|r| r["seatId"].as_u64());
    }
    Ok(
        json!({"reason":reason,"qualifyingSeats":if reason=="nagashi" {by_seat(result.qualifying_seats)} else {vec![]},
        "tenpaiSeats":if reason=="exhaustive" {by_seat(result.tenpai_seats)} else {vec![]},"reveals":reveals,"deltas":rotate(result.deltas,initial)}),
    )
}
