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

fn score_tier(val: &HandValue) -> Option<&'static str> {
    if !val.has_shape || !val.has_yaku {
        return None;
    }
    if val.yakuman_mult > 0 || val.han >= 13 {
        return Some("yakuman");
    }
    match val.han {
        11 | 12 => Some("sanbaiman"),
        8..=10 => Some("baiman"),
        6 | 7 => Some("haneman"),
        5 => Some("mangan"),
        4 if val.fu >= 40 => Some("mangan"),
        3 if val.fu >= 70 => Some("mangan"),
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

fn pick_unowned_copy(kind: TileKind, used: &[Tile136], prefer_aka: bool, aka: [u8; 3]) -> Tile136 {
    let base = kind.get() * 4;
    let aka_count = match kind.get() {
        4 => aka[0],
        13 => aka[1],
        22 => aka[2],
        _ => 0,
    };
    let copies: Vec<Tile136> = (0..4u8)
        .filter_map(|c| Tile136::new(base + c))
        .filter(|t| !used.contains(t))
        .collect();
    if prefer_aka && aka_count > 0 {
        if let Some(&t) = copies.iter().find(|t| t.get() - base < aka_count) {
            return t;
        }
    } else if let Some(&t) = copies.iter().find(|t| t.get() - base >= aka_count) {
        return t;
    }
    copies
        .first()
        .copied()
        .unwrap_or_else(|| Tile136::new(base + 3).unwrap())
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

#[allow(clippy::too_many_arguments)]
fn build_preview(
    concealed13: &[Tile136],
    melds: &[PublicMeld],
    lut_melds: &[Meld],
    dora_indicators: &[Tile136],
    visible: &[u8; 34],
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
    let mut owned_tiles: Vec<Tile136> = concealed13.to_vec();
    for m in melds {
        owned_tiles.extend_from_slice(&m.tiles);
    }

    let furiten = extra_furiten || waits.iter().any(|w| own_river_kinds[w.as_usize()]);
    let mut wait_entries = Vec::with_capacity(waits.len());
    let mut karaten = true;
    let mut all_luck_only = true;
    let mut min_tier: Option<&'static str> = None;
    let mut max_tier: Option<&'static str> = None;

    // Track yaku across winning waits: name -> (han, yakuman, count_in_ron, tiles)
    let mut yaku_map: BTreeMap<String, (Option<u32>, Option<u32>, Vec<String>, bool)> =
        BTreeMap::new();
    let total_waits = waits.len();
    let effective_riichi = already_riichi || assume_riichi;

    for &wk in &waits {
        let face = tile_kind_face(wk);
        let left = 4u8.saturating_sub(visible[wk.as_usize()]);
        if left > 0 {
            karaten = false;
        }
        let normal_win = pick_unowned_copy(wk, &owned_tiles, false, aka);
        let aka_win = pick_unowned_copy(wk, &owned_tiles, true, aka);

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

        let can_ron = ron_norm.has_yaku;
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
        let base_tier = base_val.and_then(score_tier);

        let candidates = [
            (payout_ron(&ron_norm), score_tier(&ron_norm)),
            (payout_ron(&ron_aka), score_tier(&ron_aka)),
            (payout_tsumo(&tsumo_norm), score_tier(&tsumo_norm)),
            (payout_tsumo(&tsumo_aka), score_tier(&tsumo_aka)),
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
            for (name, han, ym) in entries {
                let is_riichi_yaku = assume_riichi && !already_riichi && name == "立直";
                let e = yaku_map
                    .entry(name)
                    .or_insert_with(|| (han, ym, Vec::new(), is_riichi_yaku));
                if !e.2.contains(&face) {
                    e.2.push(face.clone());
                }
            }
        }

        wait_entries.push(json!({
            "tile": face,
            "left": left,
            "ron": can_ron && !furiten,
            "basePoints": base_points,
            "baseTier": base_tier,
            "maxPoints": max_points,
            "maxTier": wait_max_tier,
        }));
    }

    let mut certain = Vec::new();
    let mut possible = Vec::new();
    let mut certain_han: u32 = 0;
    let mut possible_han: u32 = 0;
    let mut any_yakuman = false;
    for (name, (han, ym, w_tiles, is_assumed_riichi)) in yaku_map {
        if ym.is_some() {
            any_yakuman = true;
        }
        if w_tiles.len() == total_waits && !is_assumed_riichi {
            if let Some(h) = han {
                certain_han = certain_han.saturating_add(h);
            }
            certain.push(json!({
                "name": name,
                "han": han,
                "yakuman": ym,
                "cond": null,
            }));
        } else {
            if let Some(h) = han {
                possible_han = possible_han.saturating_add(h);
            }
            let cond = if is_assumed_riichi {
                json!({ "kind": "riichi" })
            } else {
                json!({ "kind": "tiles", "tiles": w_tiles })
            };
            possible.push(json!({
                "name": name,
                "han": han,
                "yakuman": ym,
                "cond": cond,
            }));
        }
    }

    let certain_han_val = (!any_yakuman && certain_han > 0).then_some(certain_han);
    let possible_han_val = (!any_yakuman && possible_han > 0).then_some(certain_han + possible_han);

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
    let own_hand = match &view.private {
        ModeSeatPrivateView::Riichi { own_hand, .. } => own_hand.as_slice(),
        _ => return None,
    };
    let (round_wind, dora_indicators) = match &view.public.mode {
        ModePublicView::Riichi {
            round_wind,
            dora_indicators,
            ..
        } => (*round_wind, dora_indicators.as_slice()),
        _ => return None,
    };
    let me = &view.public.seats[view.seat.index()];
    let seat_wind = me.seat_wind.unwrap_or(Wind::East);
    let is_dealer = view.seat == view.public.dealer;
    let lut_melds = to_lut_melds(&me.melds);
    let visible = visible_counts(view, own_hand);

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
                &river_after,
                extra_furiten,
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
                        &river_after,
                        extra_furiten,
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
            &own_river_kinds,
            extra_furiten,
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
