use super::native::{Frame, Tile};
use serde_json::{Value, json};

pub const LAYOUT_ID: &str = "bakkai.saki-wall.2";

pub(super) fn recorded_order(frame: &Frame) -> Result<Vec<String>, &'static str> {
    let count = if frame.mode == "sanma" { 108 } else { 136 };
    if frame.wall.initial_order.len() != count {
        return Err("invalid recorded wall");
    }
    let mut wall = vec![String::new(); count];
    for tile in &frame.wall.initial_order {
        wall[offset(frame, *tile)?] = tile.face(frame.aka_counts);
    }
    Ok(wall)
}

pub fn opening_plan(
    seat_count: usize,
    dealer: usize,
    seat_dice: [u8; 2],
    cut_dice: [u8; 2],
) -> Result<Value, &'static str> {
    if ![3, 4].contains(&seat_count)
        || dealer >= seat_count
        || seat_dice
            .iter()
            .chain(&cut_dice)
            .any(|d| !(1..=6).contains(d))
    {
        return Err("invalid opening dice");
    }
    let sum = cut_dice[0] as usize + cut_dice[1] as usize;
    Ok(
        json!({"layoutId":LAYOUT_ID,"seatDice":seat_dice,"cutDice":cut_dice,"cutSide":(dealer+sum-1)%4,"cutStackFromRight":sum}),
    )
}

pub(super) fn offset(frame: &Frame, tile: Tile) -> Result<usize, &'static str> {
    let index = frame
        .wall
        .initial_order
        .iter()
        .position(|id| *id == tile)
        .ok_or("missing engine wall provenance")?;
    Ok(if index >= if frame.mode == "sanma" { 90 } else { 122 } {
        index ^ 1
    } else {
        index
    })
}

pub(super) fn project(
    frame: &Frame,
    initial: usize,
    mut last_draw: Value,
) -> Result<Value, &'static str> {
    let wall = &frame.wall;
    let live_start = wall
        .remaining_ids
        .len()
        .checked_sub(wall.remaining_draw_count)
        .ok_or("invalid engine wall occupancy")?;
    let offsets = |tiles: &[Tile]| -> Result<Vec<usize>, &'static str> {
        let mut result = tiles
            .iter()
            .map(|id| offset(frame, *id))
            .collect::<Result<Vec<_>, _>>()?;
        result.sort();
        Ok(result)
    };
    for event in &frame.events {
        if event.mjai["type"] == "tsumo" {
            let id = *event.physical_tile_ids.first().ok_or("missing draw tile")?;
            let actor = event.mjai["actor"]
                .as_u64()
                .filter(|s| *s < frame.players.len() as u64)
                .ok_or("invalid draw seat")? as usize;
            last_draw = json!({"offset":offset(frame,id)?,"kind":if wall.replacement_draw_ids.contains(&id) {"Rinshan"} else {"Live"},"seatId":(actor+initial)%frame.players.len()});
        }
    }
    Ok(
        json!({"layoutId":LAYOUT_ID,"occupiedOffsets":offsets(&wall.remaining_ids)?,"liveOffsets":offsets(&wall.remaining_ids[live_start..])?,
        "deadOffsets":offsets(&wall.remaining_ids[..live_start])?,"indicators":wall.visible_indicator_ids.iter().map(|id| Ok(json!({"offset":offset(frame,*id)?,"tile":id.face(frame.aka_counts)}))).collect::<Result<Vec<Value>, &'static str>>()?,"lastDraw":last_draw}),
    )
}

pub fn slot(
    seat_count: usize,
    cut_side: usize,
    cut_stack: usize,
    offset: usize,
) -> Result<Value, &'static str> {
    let stacks = match seat_count {
        4 => [17, 17, 17, 17],
        3 => [14, 13, 14, 13],
        _ => return Err("invalid wall seat count"),
    };
    let total = stacks.iter().sum::<usize>() * 2;
    if cut_side >= 4 || !(2..=12).contains(&cut_stack) || offset >= total {
        return Err("invalid wall slot");
    }
    let mut starts = [0; 4];
    for side in 1..4 {
        starts[side] = starts[side - 1] + stacks[side - 1] * 2;
    }
    let start = starts[cut_side] + 2 * (stacks[cut_side] - cut_stack);
    let ring = (start + offset) % total;
    let side = (0..4)
        .rfind(|side| starts[*side] <= ring)
        .ok_or("invalid wall ring")?;
    let local = ring - starts[side];
    Ok(json!({"side":side,"stack":stacks[side]-1-local/2,"layer":1-local%2}))
}
