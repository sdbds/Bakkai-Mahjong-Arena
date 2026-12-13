//! Leak-free tenpai hint projection for `bakkai.riichi-duel.r1`.
//!
//! Computes waits, remaining unseen counts (`left`, treating the 56 sealed tiles as unseen),
//! R1 Ron & 4P-total Tsumo payouts, and Japanese yaku summaries matching `SessionRuleSchema.TenpaiHint`.

use crate::projection::score::annotate_yaku;
use arena_engine::duel::{
    DuelAction, ModePublicView, ModeSeatPrivateView, PublicMeld, RiichiDuelRules, SeatView,
};
use arena_lut::{
    Meld, MeldType, Tile136, TileKind, Wind,
    duel_value::{self, DuelPayoutKind, DuelValueContext, HandInput, HandValue, KiriagePolicy},
    yaku,
};

fn tile_kind_face(kind: TileKind) -> String {
    let raw = kind.get();
    let suit = b"mpsz"[(raw / 9) as usize] as char;
    let rank = raw % 9 + 1;
    format!("{suit}{rank}")
}
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap};

fn to_lut_melds(melds: &[PublicMeld]) -> Vec<Meld> {
    melds
        .iter()
        .map(|m| {
            let opened = !matches!(m.meld_type, MeldType::Ankan);
            let from_who = m.from_seat.map_or(-1, |s| s.index() as i8);
            Meld::new(
                m.meld_type,
                m.tiles.iter().map(|t| t.get()).collect(),
                opened,
                from_who,
                m.called_tile.map(|t| t.get()),
            )
        })
        .collect()
}

fn score_tier(val: &HandValue, rules: &RiichiDuelRules) -> Option<&'static str> {
    if !val.has_shape || !val.has_yaku {
        return None;
    }
    if val.yakuman_mult > 0 || (rules.kazoe_yakuman && val.han >= 13) {
        return Some("yakuman");
    }
    match val.han {
        h if h >= 11 => Some("sanbaiman"),
        8..=10 => Some("baiman"),
        6 | 7 => Some("haneman"),
        5 => Some("mangan"),
        4 if val.fu >= 40 || (rules.kiriage_four_han_30_fu && val.fu == 30) => Some("mangan"),
        3 if val.fu >= 70 || (rules.kiriage_three_han_60_fu && val.fu == 60) => Some("mangan"),
        _ => None,
    }
}

fn tier_rank(tier: &str) -> u8 {
    match tier {
        "mangan" => 1,
        "haneman" => 2,
        "baiman" => 3,
        "sanbaiman" => 4,
        "yakuman" => 5,
        _ => 0,
    }
}

fn visible_counts(view: &SeatView, own_hand: &[Tile136]) -> [u8; 34] {
    let mut vis = [0u8; 34];
    for &t in own_hand {
        vis[t.kind().as_usize()] = vis[t.kind().as_usize()].saturating_add(1);
    }
    for s in &view.public.seats {
        for r in &s.river {
            if !r.called {
                vis[r.tile.kind().as_usize()] = vis[r.tile.kind().as_usize()].saturating_add(1);
            }
        }
        for m in &s.melds {
            for &t in &m.tiles {
                vis[t.kind().as_usize()] = vis[t.kind().as_usize()].saturating_add(1);
            }
        }
    }
    if let ModePublicView::Riichi {
        dora_indicators, ..
    } = &view.public.mode
    {
        for &ind in dora_indicators {
            vis[ind.kind().as_usize()] = vis[ind.kind().as_usize()].saturating_add(1);
        }
    }
    vis
}

/// Marks every concrete tile entity visible to the viewing seat: its own concealed hand, all
/// rivers, all melds and the dora indicators. Sealed tiles, the opponent's concealed hand, the
/// live/rinshan walls and ura indicators are never marked.
fn visible_tile_mask(view: &SeatView, own_hand: &[Tile136]) -> [bool; 136] {
    let mut mask = [false; 136];
    let mut mark = |t: Tile136| {
        if let Some(slot) = mask.get_mut(t.as_usize()) {
            *slot = true;
        }
    };
    for &t in own_hand {
        mark(t);
    }
    for s in &view.public.seats {
        for r in &s.river {
            mark(r.tile);
        }
        for m in &s.melds {
            for &t in &m.tiles {
                mark(t);
            }
        }
    }
    if let ModePublicView::Riichi {
        dora_indicators, ..
    } = &view.public.mode
    {
        for &ind in dora_indicators {
            mark(ind);
        }
    }
    mask
}

fn pick_unowned_copy(
    kind: TileKind,
    used: &[bool; 136],
    prefer_aka: bool,
    aka: [u8; 3],
) -> Tile136 {
    let base = kind.get() * 4;
    let aka_count = match kind.get() {
        4 => aka[0],
        13 => aka[1],
        22 => aka[2],
        _ => 0,
    };
    let copies: Vec<Tile136> = (0..4u8)
        .filter_map(|c| Tile136::new(base + c))
        .filter(|t| !used.get(t.as_usize()).copied().unwrap_or(false))
        .collect();
    if prefer_aka && aka_count > 0 {
        if let Some(&t) = copies.iter().find(|t| t.get() - base < aka_count) {
            return t;
        }
    } else if let Some(&t) = copies.iter().find(|t| t.get() - base >= aka_count) {
        return t;
    }
    copies.first().copied().unwrap_or_else(|| kind.tile_copy(3))
}

pub fn annotated_yaku_entries(
    val: &HandValue,
    closed: bool,
    round_wind: u8,
    seat_wind: u8,
) -> Vec<(String, Option<u32>, Option<u32>)> {
    let bonus = [
        (val.dora_han > 0).then_some(u32::from(val.dora_han)),
        (val.aka_han > 0).then_some(u32::from(val.aka_han)),
        (val.ura_han > 0).then_some(u32::from(val.ura_han)),
        None,
    ];
    let mut ids: Vec<u32> = Vec::with_capacity(val.yaku_ids.len() + 3);
    for &yid in &val.yaku_ids {
        if val.yakuman_mult > 0 && (31..=34).contains(&yid) {
            continue;
        }
        if (31..=34).contains(&yid) && ids.contains(&yid) {
            continue;
        }
        if yid == 31 && val.dora_han == 0
            || yid == 32 && val.aka_han == 0
            || yid == 33 && val.ura_han == 0
            || yid == 34
        {
            continue;
        }
        ids.push(yid);
    }
    if val.yakuman_mult == 0 {
        if val.dora_han > 0 && !ids.contains(&yaku::ID_DORA) {
            ids.push(yaku::ID_DORA);
        }
        if val.aka_han > 0 && !ids.contains(&yaku::ID_AKADORA) {
            ids.push(yaku::ID_AKADORA);
        }
        if val.ura_han > 0 && !ids.contains(&yaku::ID_URADORA) {
            ids.push(yaku::ID_URADORA);
        }
    }
    let mut out = Vec::with_capacity(ids.len());
    for yid in ids {
        let raw_name = yaku::get_yaku_by_id(yid)
            .map(|y| y.name)
            .unwrap_or_default();
        if let Ok(detail) = annotate_yaku(yid, &raw_name, 1, closed, round_wind, seat_wind, bonus) {
            out.push((detail.name, detail.han, detail.yakuman_units));
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "preview each wait using the same visibility masks and precomputed meld views"
)]
fn build_preview(
    concealed13: &[Tile136],
    melds: &[PublicMeld],
    lut_melds: &[Meld],
    dora_indicators: &[Tile136],
    visible: &[u8; 34],
    visible_mask: &[bool; 136],
    own_river_kinds: &[bool; 34],
    extra_furiten: bool,
    round_wind: Wind,
    seat_wind: Wind,
    is_dealer: bool,
    already_riichi: bool,
    assume_riichi: bool,
    rules: &RiichiDuelRules,
) -> Option<Value> {
    let waits = duel_value::structural_waits(concealed13, lut_melds);
    if waits.is_empty() {
        return None;
    }
    let closed = melds.iter().all(|m| matches!(m.meld_type, MeldType::Ankan));
    let aka = [rules.aka_man, rules.aka_pin, rules.aka_sou];
    let kiriage = KiriagePolicy {
        four_han_30_fu: rules.kiriage_four_han_30_fu,
        three_han_60_fu: rules.kiriage_three_han_60_fu,
    };
    let furiten = extra_furiten || waits.iter().any(|w| own_river_kinds[w.as_usize()]);
    let mut wait_entries = Vec::with_capacity(waits.len());
    let mut karaten = true;
    let mut all_luck_only = true;
    let mut min_tier: Option<&'static str> = None;
    let mut has_untiered_wait = false;
    let mut max_tier: Option<&'static str> = None;
    let mut max_wait_han: u32 = 0;

    // Track yaku across winning waits: name -> (per-wait (face, han, yakuman), is_assumed_riichi)
    type YakuWaitEntry = (Vec<(String, Option<u32>, Option<u32>)>, bool);
    let mut yaku_map: BTreeMap<String, YakuWaitEntry> = BTreeMap::new();
    let total_waits = waits.len();
    let effective_riichi = already_riichi || assume_riichi;

    for &wk in &waits {
        let face = tile_kind_face(wk);
        let left = 4u8.saturating_sub(visible[wk.as_usize()]);
        if left > 0 {
            karaten = false;
        }
        let normal_win = pick_unowned_copy(wk, visible_mask, false, aka);
        let aka_win = pick_unowned_copy(wk, visible_mask, true, aka);

        let eval = |win_tile: Tile136, is_tsumo: bool| -> HandValue {
            let input = HandInput {
                concealed_tiles: concealed13.to_vec(),
                melds: lut_melds.to_vec(),
                win_tile,
                dora_indicators: dora_indicators.to_vec(),
                ura_indicators: Vec::new(),
            };
            let ctx = DuelValueContext {
                is_tsumo,
                riichi: effective_riichi,
                round_wind: Some(round_wind),
                seat_wind: Some(seat_wind),
                is_dealer,
                allow_kuitan: rules.kuitan_allowed,
                aka_man: rules.aka_man,
                aka_pin: rules.aka_pin,
                aka_sou: rules.aka_sou,
                ura_dora_enabled: false,
                ..DuelValueContext::default()
            };
            duel_value::evaluate(&input, &ctx)
        };

        let ron_norm = eval(normal_win, false);
        let tsumo_norm = eval(normal_win, true);
        let ron_aka = if aka_win != normal_win {
            eval(aka_win, false)
        } else {
            ron_norm.clone()
        };
        let tsumo_aka = if aka_win != normal_win {
            eval(aka_win, true)
        } else {
            tsumo_norm.clone()
        };

        let can_ron = ron_norm.has_yaku && !furiten;
        if can_ron || tsumo_norm.has_yaku {
            all_luck_only = false;
        }

        let payout_ron = |v: &HandValue| -> Option<u32> {
            v.has_yaku.then(|| {
                duel_value::duel_payout(
                    v,
                    is_dealer,
                    DuelPayoutKind::RonTotal,
                    kiriage,
                    rules.kazoe_yakuman,
                )
            })
        };
        let payout_tsumo = |v: &HandValue| -> Option<u32> {
            let kind = if rules.tsumo_uses_four_player_total {
                DuelPayoutKind::FourPlayerTsumoTotal
            } else {
                DuelPayoutKind::RonTotal
            };
            v.has_yaku
                .then(|| duel_value::duel_payout(v, is_dealer, kind, kiriage, rules.kazoe_yakuman))
        };

        let base_val = if can_ron {
            Some(&ron_norm)
        } else if tsumo_norm.has_yaku {
            Some(&tsumo_norm)
        } else {
            None
        };
        let base_points = if can_ron {
            payout_ron(&ron_norm)
        } else {
            payout_tsumo(&tsumo_norm)
        };
        let base_tier = base_val.and_then(|v| score_tier(v, rules));

        let candidates = [
            (
                (!furiten).then(|| payout_ron(&ron_norm)).flatten(),
                (!furiten).then(|| score_tier(&ron_norm, rules)).flatten(),
            ),
            (
                (!furiten).then(|| payout_ron(&ron_aka)).flatten(),
                (!furiten).then(|| score_tier(&ron_aka, rules)).flatten(),
            ),
            (payout_tsumo(&tsumo_norm), score_tier(&tsumo_norm, rules)),
            (payout_tsumo(&tsumo_aka), score_tier(&tsumo_aka, rules)),
        ];
        let max_points = candidates.iter().filter_map(|(p, _)| *p).max();
        let wait_max_tier = candidates
            .iter()
            .filter_map(|(_, t)| *t)
            .max_by_key(|t| tier_rank(t));

        if let Some(bt) = base_tier {
            min_tier = Some(match min_tier {
                None => bt,
                Some(prev) if tier_rank(bt) < tier_rank(prev) => bt,
                Some(prev) => prev,
            });
        } else {
            has_untiered_wait = true;
        }
        if let Some(mt) = wait_max_tier {
            max_tier = Some(match max_tier {
                None => mt,
                Some(prev) if tier_rank(mt) > tier_rank(prev) => mt,
                Some(prev) => prev,
            });
        }

        if let Some(bv) = base_val {
            let entries = annotated_yaku_entries(bv, closed, round_wind as u8, seat_wind as u8);
            let mut wait_han: u32 = 0;
            for (name, han, ym) in entries {
                if let Some(h) = han {
                    wait_han = wait_han.saturating_add(h);
                }
                let is_riichi_yaku = assume_riichi && !already_riichi && name == "立直";
                let e = yaku_map
                    .entry(name)
                    .or_insert_with(|| (Vec::new(), is_riichi_yaku));
                if !e.0.iter().any(|(f, _, _)| *f == face) {
                    e.0.push((face.clone(), han, ym));
                }
            }
            max_wait_han = max_wait_han.max(wait_han);
        }

        wait_entries.push(json!({
            "tile": face,
            "left": left,
            "ron": can_ron,
            "basePoints": base_points,
            "baseTier": base_tier,
            "maxPoints": max_points,
            "maxTier": wait_max_tier,
        }));
    }

    if has_untiered_wait {
        min_tier = None;
    }

    let mut certain = Vec::new();
    let mut possible = Vec::new();
    let mut certain_han: u32 = 0;
    let mut any_yakuman = false;
    for (name, (occs, is_assumed_riichi)) in yaku_map {
        if occs.iter().any(|(_, _, ym)| ym.is_some()) {
            any_yakuman = true;
        }
        let min_h = occs.iter().filter_map(|(_, h, _)| *h).min();
        let max_h = occs.iter().filter_map(|(_, h, _)| *h).max();
        let max_ym = occs.iter().filter_map(|(_, _, u)| *u).max();
        if occs.len() == total_waits && !is_assumed_riichi {
            if let (Some(lo), Some(hi)) = (min_h, max_h)
                && hi > lo
            {
                // Variable han (e.g. dora on only some waits): split into guaranteed + possible.
                certain_han = certain_han.saturating_add(lo);
                certain.push(json!({
                    "name": name,
                    "han": lo,
                    "yakuman": Value::Null,
                    "cond": null,
                }));
                let extra_tiles: Vec<&String> = occs
                    .iter()
                    .filter(|(_, h, _)| *h > Some(lo))
                    .map(|(f, _, _)| f)
                    .collect();
                possible.push(json!({
                    "name": name,
                    "han": hi - lo,
                    "yakuman": Value::Null,
                    "cond": { "kind": "tiles", "tiles": extra_tiles },
                }));
            } else {
                if let Some(h) = min_h {
                    certain_han = certain_han.saturating_add(h);
                }
                certain.push(json!({
                    "name": name,
                    "han": min_h,
                    "yakuman": max_ym,
                    "cond": null,
                }));
            }
        } else {
            let cond = if is_assumed_riichi {
                json!({ "kind": "riichi" })
            } else {
                let faces: Vec<&String> = occs.iter().map(|(f, _, _)| f).collect();
                json!({ "kind": "tiles", "tiles": faces })
            };
            possible.push(json!({
                "name": name,
                "han": max_h,
                "yakuman": max_ym,
                "cond": cond,
            }));
        }
    }

    let extra_han = max_wait_han.saturating_sub(certain_han);
    let certain_han_val = (!any_yakuman && certain_han > 0).then_some(certain_han);
    let possible_han_val = (!any_yakuman && extra_han > 0).then_some(extra_han);

    Some(json!({
        "waits": wait_entries,
        "certain": certain,
        "possible": possible,
        "certainHan": certain_han_val,
        "possibleHan": possible_han_val,
        "minTier": min_tier,
        "maxTier": max_tier,
        "furiten": furiten,
        "karaten": karaten,
        "luck": all_luck_only,
    }))
}

/// Build the `tenpaiHint` object for `view.seat`, returning `None` when not tenpai / no tenpai discard.
pub fn compute_tenpai_hint(
    view: &SeatView,
    rules: &RiichiDuelRules,
    tile_refs: &HashMap<Tile136, String>,
    legal_actions: Option<&[DuelAction]>,
    extra_furiten: bool,
) -> Option<Value> {
    if view.public.finished {
        return None;
    }
    let (own_hand, doujun_furiten, riichi_furiten) = match &view.private {
        ModeSeatPrivateView::Riichi {
            own_hand,
            doujun_furiten,
            riichi_furiten,
            ..
        } => (own_hand.as_slice(), *doujun_furiten, *riichi_furiten),
        _ => return None,
    };
    let me = &view.public.seats[view.seat.index()];
    // In 2P Riichi (`duel/riichi.rs`), normal live-wall draws always clear `doujun_furiten`,
    // so seeing `doujun_furiten == true` with an open meld (Chi/Pon with `just_drawn == None`
    // or Daiminkan/Kakan rinshan with `just_drawn == Some(...)`) means this is a post-call
    // discard where `doujun_furiten` persists until the next normal draw.
    let post_call_doujun = doujun_furiten
        && me
            .melds
            .iter()
            .any(|m| !matches!(m.meld_type, MeldType::Ankan));
    let post_discard_extra_furiten = extra_furiten || riichi_furiten || post_call_doujun;
    let current_extra_furiten = extra_furiten || doujun_furiten || riichi_furiten;
    let (round_wind, dora_indicators) = match &view.public.mode {
        ModePublicView::Riichi {
            round_wind,
            dora_indicators,
            ..
        } => (*round_wind, dora_indicators.as_slice()),
        _ => return None,
    };
    let seat_wind = me.seat_wind.unwrap_or(Wind::East);
    let is_dealer = view.seat == view.public.dealer;
    let lut_melds = to_lut_melds(&me.melds);
    let visible = visible_counts(view, own_hand);
    let visible_mask = visible_tile_mask(view, own_hand);

    let mut own_river_kinds = [false; 34];
    for r in &me.river {
        own_river_kinds[r.tile.kind().as_usize()] = true;
    }

    let mut discards = Vec::new();
    let mut previews = Map::new();
    let mut riichi_previews = Map::new();

    if let Some(actions) = legal_actions
        && own_hand.len() + me.melds.len() * 3 == 14
    {
        let mut discardable: Vec<(Tile136, bool)> = Vec::new();
        for act in actions {
            if let DuelAction::Discard { tile, riichi } = *act {
                if let Some(entry) = discardable.iter_mut().find(|(t, _)| *t == tile) {
                    entry.1 |= riichi;
                } else {
                    discardable.push((tile, riichi));
                }
            }
        }
        for (tile, can_riichi) in discardable {
            let Some(tref) = tile_refs.get(&tile) else {
                continue;
            };
            let rem: Vec<Tile136> = own_hand.iter().copied().filter(|&t| t != tile).collect();
            if rem.len() + me.melds.len() * 3 != 13 {
                continue;
            }
            let mut river_after = own_river_kinds;
            river_after[tile.kind().as_usize()] = true;
            if let Some(prev) = build_preview(
                &rem,
                &me.melds,
                &lut_melds,
                dora_indicators,
                &visible,
                &visible_mask,
                &river_after,
                post_discard_extra_furiten,
                round_wind,
                seat_wind,
                is_dealer,
                me.riichi,
                false,
                rules,
            ) {
                discards.push(Value::String(tref.clone()));
                previews.insert(tref.clone(), prev);
                if can_riichi
                    && let Some(rprev) = build_preview(
                        &rem,
                        &me.melds,
                        &lut_melds,
                        dora_indicators,
                        &visible,
                        &visible_mask,
                        &river_after,
                        post_discard_extra_furiten,
                        round_wind,
                        seat_wind,
                        is_dealer,
                        me.riichi,
                        true,
                        rules,
                    )
                {
                    riichi_previews.insert(tref.clone(), rprev);
                }
            }
        }
    }

    let current = if own_hand.len() + me.melds.len() * 3 == 13 {
        build_preview(
            own_hand,
            &me.melds,
            &lut_melds,
            dora_indicators,
            &visible,
            &visible_mask,
            &own_river_kinds,
            current_extra_furiten,
            round_wind,
            seat_wind,
            is_dealer,
            me.riichi,
            false,
            rules,
        )
    } else {
        None
    };

    if discards.is_empty() && current.is_none() {
        return None;
    }

    Some(json!({
        "discards": discards,
        "previews": previews,
        "riichiPreviews": riichi_previews,
        "current": current,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arena_engine::duel::{DuelSeat, PublicRiverTile, PublicSeatState, PublicView};

    fn tile(kind: u8, copy: u8) -> Tile136 {
        Tile136::new(kind * 4 + copy).expect("valid tile")
    }

    fn seat_state(
        seat: DuelSeat,
        wind: Wind,
        riichi: bool,
        river: Vec<Tile136>,
    ) -> PublicSeatState {
        PublicSeatState {
            seat,
            score: 25_000,
            seat_wind: Some(wind),
            hand_count: 13,
            riichi,
            river: river
                .into_iter()
                .map(|t| PublicRiverTile {
                    tile: t,
                    tsumogiri: false,
                    riichi_declared: false,
                    called: false,
                })
                .collect(),
            melds: Vec::new(),
            hand_locked: false,
            spare_pool_count: 0,
        }
    }

    /// Seat0 (non-dealer, South) in riichi holding `own_hand`; Seat1 is dealer with `opp_river`.
    fn view_for(own_hand: Vec<Tile136>, opp_river: Vec<Tile136>, dora: Vec<Tile136>) -> SeatView {
        SeatView {
            seat: DuelSeat::Seat0,
            public: PublicView {
                preset_id: "bakkai.riichi-duel.r1".to_string(),
                hand_index: 0,
                dealer: DuelSeat::Seat1,
                honba: 0,
                kyotaku: 0,
                seats: [
                    seat_state(DuelSeat::Seat0, Wind::South, true, Vec::new()),
                    seat_state(DuelSeat::Seat1, Wind::East, false, opp_river),
                ],
                finished: false,
                mode: ModePublicView::Riichi {
                    round_wind: Wind::East,
                    hand_number: 0,
                    live_wall_remaining: 20,
                    dead_wall_remaining: 14,
                    sealed_wall_count: 56,
                    dora_indicators: dora,
                    kan_count: 0,
                    pending_ankan: None,
                },
            },
            private: ModeSeatPrivateView::Riichi {
                own_hand,
                just_drawn: None,
                doujun_furiten: false,
                riichi_furiten: false,
            },
        }
    }

    fn current_hint(view: &SeatView, rules: &RiichiDuelRules) -> Value {
        let hint = compute_tenpai_hint(view, rules, &HashMap::new(), None, false)
            .expect("tenpai hint for 13-tile hand");
        hint["current"].clone()
    }

    /// 123m 456m 789m 4p6p 44s: single kanchan wait on 5p, riichi only (no dora in hand).
    fn kanchan_5p_hand() -> Vec<Tile136> {
        vec![
            tile(0, 1),
            tile(1, 1),
            tile(2, 1),
            tile(3, 1),
            tile(4, 1),
            tile(5, 1),
            tile(6, 1),
            tile(7, 1),
            tile(8, 1),
            tile(12, 1),
            tile(14, 1),
            tile(21, 1),
            tile(21, 2),
        ]
    }

    fn u64_of(v: &Value) -> u64 {
        v.as_u64().expect("numeric value")
    }

    #[test]
    fn visible_red_five_in_opponent_river_excludes_aka_bonus() {
        let rules = RiichiDuelRules::r1_default();
        // Control: red 5p (copy 0) still unseen -> best case includes the aka han.
        let open = current_hint(&view_for(kanchan_5p_hand(), Vec::new(), Vec::new()), &rules);
        let open_wait = &open["waits"][0];
        assert_eq!(open_wait["tile"], "p5");
        assert!(
            u64_of(&open_wait["maxPoints"]) > u64_of(&open_wait["basePoints"]),
            "unseen red five must raise maxPoints above basePoints"
        );

        // Red 5p visible in the opponent river: no aka bonus is possible any more, so the best
        // case (tsumo without aka) is strictly below the unseen-red best case, and the base is
        // unchanged.
        let seen = current_hint(
            &view_for(kanchan_5p_hand(), vec![tile(13, 0)], Vec::new()),
            &rules,
        );
        let seen_wait = &seen["waits"][0];
        assert_eq!(seen_wait["basePoints"], open_wait["basePoints"]);
        assert!(
            u64_of(&seen_wait["maxPoints"]) < u64_of(&open_wait["maxPoints"]),
            "visible red five must remove the aka bonus from maxPoints"
        );
    }

    #[test]
    fn three_visible_normal_fives_force_base_points_to_use_the_red_five() {
        let rules = RiichiDuelRules::r1_default();
        let open = current_hint(&view_for(kanchan_5p_hand(), Vec::new(), Vec::new()), &rules);
        let open_base = u64_of(&open["waits"][0]["basePoints"]);

        let river = vec![tile(13, 1), tile(13, 2), tile(13, 3)];
        // Own hand holds 4p/6p only; the three normal 5p copies are all visible.
        let hint = current_hint(&view_for(kanchan_5p_hand(), river, Vec::new()), &rules);
        let wait = &hint["waits"][0];
        assert_eq!(wait["left"], 1);
        assert!(
            u64_of(&wait["basePoints"]) > open_base,
            "only the red five remains, so basePoints must include the aka han"
        );
        assert_eq!(wait["basePoints"], wait["maxPoints"]);
    }

    /// 1m + 23m 456m 789m + 45p(+) 44s with riichi: two-sided wait on 3p/6p where the hand already
    /// holds one dora (1m) and exactly one wait tile is also dora.
    fn two_sided_dora_hint(indicators: Vec<Tile136>) -> Value {
        let hand = vec![
            tile(0, 1),
            tile(1, 1),
            tile(2, 1),
            tile(3, 1),
            tile(4, 1),
            tile(5, 1),
            tile(6, 1),
            tile(7, 1),
            tile(8, 1),
            tile(12, 1),
            tile(13, 1),
            tile(21, 1),
            tile(21, 2),
        ];
        // 123m is not 1m-based dora unless an indicator for 1m is present (9m -> 1m).
        let mut dora = vec![tile(8, 3)];
        dora.extend(indicators);
        current_hint(
            &view_for(hand, Vec::new(), dora),
            &RiichiDuelRules::r1_default(),
        )
    }

    fn assert_variable_dora(current: &Value, dora_face: &str) {
        let possible = current["possible"].as_array().expect("possible array");
        let split = possible
            .iter()
            .find(|e| e["cond"]["tiles"] == json!([dora_face]))
            .unwrap_or_else(|| panic!("possible dora entry keyed to {dora_face}: {current}"));
        assert_eq!(split["han"], 1, "extra dora is +1 han");
        let name = split["name"].as_str().expect("yaku name");
        let certain = current["certain"].as_array().expect("certain array");
        let base = certain
            .iter()
            .find(|e| e["name"] == name)
            .unwrap_or_else(|| panic!("certain base dora entry {name}: {current}"));
        assert_eq!(base["han"], 1, "base dora from the hand is guaranteed");
        assert!(base["cond"].is_null());
        assert_eq!(u64_of(&current["possibleHan"]), 1);
    }

    #[test]
    fn two_sided_wait_with_only_the_second_wait_dora_splits_certain_and_possible() {
        // Indicator 5p -> dora 6p (higher wait).
        let current = two_sided_dora_hint(vec![tile(13, 3)]);
        assert_eq!(current["waits"].as_array().map(Vec::len), Some(2));
        assert_variable_dora(&current, "p6");
    }

    #[test]
    fn two_sided_wait_with_only_the_first_wait_dora_splits_certain_and_possible() {
        // Indicator 2p -> dora 3p (lower wait).
        let current = two_sided_dora_hint(vec![tile(10, 3)]);
        assert_eq!(current["waits"].as_array().map(Vec::len), Some(2));
        assert_variable_dora(&current, "p3");
    }

    fn hv(han: u8, fu: u8) -> HandValue {
        HandValue {
            has_shape: true,
            has_yaku: true,
            han,
            fu,
            ..HandValue::default()
        }
    }

    #[test]
    fn score_tier_honors_kiriage_and_kazoe_yakuman_flags() {
        let mut rules = RiichiDuelRules::r1_default();
        assert_eq!(score_tier(&hv(4, 30), &rules), None);
        assert_eq!(score_tier(&hv(3, 60), &rules), None);
        assert_eq!(score_tier(&hv(4, 40), &rules), Some("mangan"));
        assert_eq!(score_tier(&hv(3, 70), &rules), Some("mangan"));
        assert_eq!(score_tier(&hv(13, 30), &rules), Some("yakuman"));

        rules.kiriage_four_han_30_fu = true;
        assert_eq!(score_tier(&hv(4, 30), &rules), Some("mangan"));
        assert_eq!(score_tier(&hv(3, 60), &rules), None);

        rules.kiriage_three_han_60_fu = true;
        assert_eq!(score_tier(&hv(3, 60), &rules), Some("mangan"));

        rules.kazoe_yakuman = false;
        assert_eq!(score_tier(&hv(13, 30), &rules), Some("sanbaiman"));
        assert_eq!(score_tier(&hv(12, 30), &rules), Some("sanbaiman"));
        let yakuman = HandValue {
            yakuman_mult: 1,
            ..hv(13, 30)
        };
        assert_eq!(score_tier(&yakuman, &rules), Some("yakuman"));
    }

    #[test]
    fn compute_tenpai_hint_honors_private_view_furiten_flags() {
        let rules = RiichiDuelRules::r1_default();
        let hand13 = kanchan_5p_hand();
        let extra = tile(30, 0);
        let mut hand14 = hand13.clone();
        hand14.push(extra);
        let tile_refs = HashMap::from([(extra, "t_extra".to_owned())]);
        let actions = [DuelAction::Discard {
            tile: extra,
            riichi: false,
        }];

        let with_flags = |hand: Vec<Tile136>, doujun: bool, riichi: bool| {
            let mut v = view_for(hand, Vec::new(), Vec::new());
            if let ModeSeatPrivateView::Riichi {
                doujun_furiten,
                riichi_furiten,
                ..
            } = &mut v.private
            {
                *doujun_furiten = doujun;
                *riichi_furiten = riichi;
            }
            v
        };

        let cur_doujun = compute_tenpai_hint(
            &with_flags(hand13.clone(), true, false),
            &rules,
            &HashMap::new(),
            None,
            false,
        )
        .expect("tenpai hint");
        assert_eq!(cur_doujun["current"]["furiten"], json!(true));

        let disc_doujun = compute_tenpai_hint(
            &with_flags(hand14.clone(), true, false),
            &rules,
            &tile_refs,
            Some(&actions),
            false,
        )
        .expect("discard tenpai hint");
        assert_eq!(disc_doujun["previews"]["t_extra"]["furiten"], json!(false));

        let cur_riichi = compute_tenpai_hint(
            &with_flags(hand13, false, true),
            &rules,
            &HashMap::new(),
            None,
            false,
        )
        .expect("tenpai hint");
        assert_eq!(cur_riichi["current"]["furiten"], json!(true));

        let disc_riichi = compute_tenpai_hint(
            &with_flags(hand14, false, true),
            &rules,
            &tile_refs,
            Some(&actions),
            false,
        )
        .expect("discard tenpai hint");
        assert_eq!(disc_riichi["previews"]["t_extra"]["furiten"], json!(true));

        // Post-Daiminkan: open meld present AND `just_drawn == Some(rinshan_tile)` ->
        // `doujun_furiten` must persist across the discard preview.
        let mut daiminkan_hand = vec![
            tile(1, 0),
            tile(2, 0),
            tile(3, 0),
            tile(10, 0),
            tile(11, 0),
            tile(12, 0),
            tile(19, 0),
            tile(20, 0),
            tile(21, 0),
            tile(27, 0),
            tile(31, 0),
        ];
        let extra_rinshan = daiminkan_hand[10];
        let mut dm_view = with_flags(daiminkan_hand.clone(), true, false);
        dm_view.public.seats[0].melds.push(PublicMeld {
            meld_type: MeldType::Daiminkan,
            tiles: vec![tile(0, 0), tile(0, 1), tile(0, 2), tile(0, 3)],
            from_seat: Some(DuelSeat::Seat1),
            called_tile: Some(tile(0, 3)),
        });
        if let ModeSeatPrivateView::Riichi { just_drawn, .. } = &mut dm_view.private {
            *just_drawn = Some(extra_rinshan);
        }
        daiminkan_hand.truncate(10);
        let dm_refs = HashMap::from([(extra_rinshan, "t_rinshan".to_string())]);
        let dm_actions = vec![DuelAction::Discard {
            tile: extra_rinshan,
            riichi: false,
        }];
        let dm_hint = compute_tenpai_hint(&dm_view, &rules, &dm_refs, Some(&dm_actions), false)
            .expect("daiminkan discard hint");
        assert_eq!(
            dm_hint["previews"]["t_rinshan"]["furiten"],
            json!(true),
            "post-daiminkan discard preview must preserve doujun_furiten even with just_drawn=Some"
        );
    }

    #[test]
    fn furiten_uses_tsumo_base_and_mutually_exclusive_waits_do_not_sum_possible_han() {
        let rules = RiichiDuelRules::r1_default();
        let mut view = view_for(kanchan_5p_hand(), vec![tile(13, 0)], Vec::new());
        let non_furiten = current_hint(&view, &rules);
        if let ModeSeatPrivateView::Riichi { doujun_furiten, .. } = &mut view.private {
            *doujun_furiten = true;
        }
        let furiten = current_hint(&view, &rules);
        assert_eq!(furiten["waits"][0]["ron"], json!(false));
        assert!(
            u64_of(&furiten["waits"][0]["basePoints"])
                > u64_of(&non_furiten["waits"][0]["basePoints"]),
            "furiten closed hand must report tsumo basePoints (including menzen tsumo)"
        );

        // Two-sided wait on 3p/6p where 3p has +1 dora and 6p has +1 dora (different indicators):
        // each wait gets only +1 han above certainHan (never +2 summed across mutually exclusive waits).
        let both_dora = two_sided_dora_hint(vec![tile(10, 3), tile(13, 3)]);
        assert_eq!(both_dora["possibleHan"], Value::Null);
    }
}
