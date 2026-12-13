//! Two-player Ten (《天》二人攻防战 — 2025-03 East-West attack/defense target).
//!
//! Phase A race-to-declare (`Declare { discard, riichi }`), Phase B atomic two-guess defense
//! (`Guess { kinds }`) + up to 5 attacker draws, off-table reward ledger, 100,000 target, and 8-minute clock.

use std::collections::VecDeque;

use arena_lut::duel_value::{
    self, DuelPayoutKind, DuelValueContext, HandInput, HandValue, KiriagePolicy,
};
use arena_lut::lut::{POW34, luts};
use arena_lut::{Meld, MeldType, Tile136, TileKind, Wind};

use super::core::{DuelMode, WallSource};
use super::inventory::{TileInventory, TileZone, Wall136};
use super::view::{
    ModePublicView, ModeSeatPrivateView, PublicEvent, PublicMeld, PublicRiverTile, PublicSeatState,
    PublicView, RequestPrompt, SeatView,
};
use super::{
    DuelAction, DuelError, DuelPreset, DuelResult, DuelRuleset, DuelSeat, MatchEndReason,
    TenDuelRules,
};

#[derive(Debug, Clone)]
struct TenSeatState {
    hand: Vec<Tile136>,
    melds: Vec<PublicMeld>,
    river: Vec<PublicRiverTile>,
    just_drawn: Option<Tile136>,
    riichi: bool,
    discarded_kinds_mask: u64,
    forbidden_kuikae_mask: u64,
    discards_in_phase_a: u8,
}

impl TenSeatState {
    fn new(hand: Vec<Tile136>) -> Self {
        Self {
            hand,
            melds: Vec::new(),
            river: Vec::new(),
            just_drawn: None,
            riichi: false,
            discarded_kinds_mask: 0,
            forbidden_kuikae_mask: 0,
            discards_in_phase_a: 0,
        }
    }

    fn is_menzen(&self) -> bool {
        self.melds
            .iter()
            .all(|m| matches!(m.meld_type, MeldType::Ankan))
    }

    fn lut_melds(&self) -> Vec<Meld> {
        self.melds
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
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TenPhase {
    PhaseAWaitAct {
        seat: DuelSeat,
    },
    PhaseAWaitCallResponse {
        discarder: DuelSeat,
        tile: Tile136,
    },
    PhaseBDefenderGuess {
        attacker: DuelSeat,
        defender: DuelSeat,
    },
    PhaseBAttackerDraw {
        attacker: DuelSeat,
        defender: DuelSeat,
        draws_used_in_cycle: u8,
    },
    Finished,
}

#[derive(Debug, Clone)]
enum TenHandOutcome {
    DefenderHit {
        defender: DuelSeat,
    },
    AttackerTsumo {
        attacker: DuelSeat,
        value: HandValue,
    },
    Draw {
        reason: &'static str,
    },
}

#[derive(Debug, Clone)]
struct TenHand {
    dealer: DuelSeat,
    seats: [TenSeatState; 2],
    live_wall: VecDeque<Tile136>,
    rinshan_wall: VecDeque<Tile136>,
    omote_dora_pool: [Tile136; 5],
    ura_dora_pool: [Tile136; 5],
    dead_replacements: Vec<Tile136>,
    sealed_wall: Vec<Tile136>,
    inventory: TileInventory,

    round_wind: Wind,
    dora_revealed: usize,
    total_kans: u8,
    is_rinshan_turn: bool,
    attacker: Option<DuelSeat>,
    attacker_waits: Vec<TileKind>,
    defender_guesses_history: Vec<(TileKind, bool)>,
    prior_wrong_guess_mask: u64,
    /// Post-discard Phase A draw not yet revealed by any public action of the drawer.
    unannounced_phase_a_draw: Option<DuelSeat>,

    phase: TenPhase,
    outcome: Option<TenHandOutcome>,
}

impl TenHand {
    fn validate_rules(rules: &TenDuelRules) -> Result<(), DuelError> {
        let live_len = rules.live_wall_size as usize;
        if live_len == 0
            || 26 + live_len > 122
            || rules.dead_wall_size != 14
            || rules.phase_a_max_turns == 0
            || rules.defender_guesses_per_round != 2
            || rules.attacker_draws_per_round == 0
            || rules.aka_man > 4
            || rules.aka_pin > 4
            || rules.aka_sou > 4
            || rules.riichi_deposit < 0
        {
            return Err(DuelError::InvalidRuleset);
        }
        Ok(())
    }

    fn open(
        rules: &TenDuelRules,
        wall: Wall136,
        hand_index: u32,
        dealer: DuelSeat,
        honba: u32,
        kyotaku: u32,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<Self, DuelError> {
        Self::validate_rules(rules)?;
        let live_len = rules.live_wall_size as usize;
        let non_dealer = dealer.other();
        let dealer_init = wall.0[0..13].to_vec();
        let non_dealer_init = wall.0[13..26].to_vec();
        let live_wall: VecDeque<Tile136> = wall.0[26..26 + live_len].iter().copied().collect();
        let sealed_wall = wall.0[26 + live_len..122].to_vec();
        let rinshan_wall: VecDeque<Tile136> = wall.0[122..126].iter().copied().collect();
        let mut omote_dora_pool = [wall.0[0]; 5];
        omote_dora_pool.copy_from_slice(&wall.0[126..131]);
        let mut ura_dora_pool = [wall.0[0]; 5];
        ura_dora_pool.copy_from_slice(&wall.0[131..136]);

        let mut assignments = Vec::with_capacity(136);
        for &t in &dealer_init {
            assignments.push((t, TileZone::Hand(dealer)));
        }
        for &t in &non_dealer_init {
            assignments.push((t, TileZone::Hand(non_dealer)));
        }
        for &t in &live_wall {
            assignments.push((t, TileZone::LiveWall));
        }
        for &t in &sealed_wall {
            assignments.push((t, TileZone::SealedWall));
        }
        for &t in &rinshan_wall {
            assignments.push((t, TileZone::DeadWall));
        }
        for &t in &omote_dora_pool {
            assignments.push((t, TileZone::DeadWall));
        }
        for &t in &ura_dora_pool {
            assignments.push((t, TileZone::DeadWall));
        }
        let inventory = TileInventory::from_assignments(&assignments)?;

        let mut seats = [TenSeatState::new(Vec::new()), TenSeatState::new(Vec::new())];
        seats[dealer.index()] = TenSeatState::new(dealer_init);
        seats[non_dealer.index()] = TenSeatState::new(non_dealer_init);

        let mut hand = Self {
            dealer,
            seats,
            live_wall,
            rinshan_wall,
            omote_dora_pool,
            ura_dora_pool,
            dead_replacements: Vec::new(),
            sealed_wall,
            inventory,
            round_wind: Self::round_wind_for_hand(rules, hand_index),
            dora_revealed: 1,
            total_kans: 0,
            is_rinshan_turn: false,
            attacker: None,
            attacker_waits: Vec::new(),
            defender_guesses_history: Vec::new(),
            prior_wrong_guess_mask: 0,
            unannounced_phase_a_draw: None,
            phase: TenPhase::PhaseAWaitAct { seat: dealer },
            outcome: None,
        };

        public_events.push(PublicEvent::HandStarted {
            hand_index,
            dealer,
            honba,
            kyotaku,
            dora_indicators: hand.dora_indicators(),
        });

        hand.draw_phase_a(dealer)?;
        hand.verify_inventory()?;
        Ok(hand)
    }

    fn round_wind_for_hand(rules: &TenDuelRules, hand_index: u32) -> Wind {
        if rules.round_wind_fixed_east {
            Wind::East
        } else {
            match (hand_index / 2) % 4 {
                0 => Wind::East,
                1 => Wind::South,
                2 => Wind::West,
                _ => Wind::North,
            }
        }
    }

    fn reveal_kan_dora(&mut self, public_events: &mut Vec<PublicEvent>) {
        if self.dora_revealed < self.omote_dora_pool.len() {
            let ind = self.omote_dora_pool[self.dora_revealed];
            self.dora_revealed += 1;
            public_events.push(PublicEvent::DoraRevealed { indicator: ind });
        }
    }

    fn dora_indicators(&self) -> Vec<Tile136> {
        self.omote_dora_pool[..self.dora_revealed].to_vec()
    }

    fn ura_indicators(&self) -> Vec<Tile136> {
        self.ura_dora_pool[..self.dora_revealed].to_vec()
    }

    #[inline]
    fn seat_wind(&self, seat: DuelSeat) -> Wind {
        if seat == self.dealer {
            Wind::East
        } else {
            Wind::South
        }
    }

    #[inline]
    fn is_aka_tile(&self, rules: &TenDuelRules, tile: Tile136) -> bool {
        let raw = tile.get();
        if (16..20).contains(&raw) {
            (raw - 16) < rules.aka_man
        } else if (52..56).contains(&raw) {
            (raw - 52) < rules.aka_pin
        } else if (88..92).contains(&raw) {
            (raw - 88) < rules.aka_sou
        } else {
            false
        }
    }

    fn verify_inventory(&self) -> Result<(), DuelError> {
        let mut melds0 = Vec::new();
        for m in &self.seats[0].melds {
            melds0.extend_from_slice(&m.tiles);
        }
        let mut melds1 = Vec::new();
        for m in &self.seats[1].melds {
            melds1.extend_from_slice(&m.tiles);
        }
        let river0: Vec<Tile136> = self.seats[0]
            .river
            .iter()
            .filter(|r| !r.called)
            .map(|r| r.tile)
            .collect();
        let river1: Vec<Tile136> = self.seats[1]
            .river
            .iter()
            .filter(|r| !r.called)
            .map(|r| r.tile)
            .collect();
        let live: Vec<Tile136> = self.live_wall.iter().copied().collect();
        let mut dead = Vec::with_capacity(14);
        dead.extend(self.rinshan_wall.iter().copied());
        dead.extend_from_slice(&self.omote_dora_pool);
        dead.extend_from_slice(&self.ura_dora_pool);
        dead.extend_from_slice(&self.dead_replacements);

        self.inventory.verify_partition(&[
            (TileZone::Hand(DuelSeat::Seat0), &self.seats[0].hand),
            (TileZone::Hand(DuelSeat::Seat1), &self.seats[1].hand),
            (TileZone::Meld(DuelSeat::Seat0), &melds0),
            (TileZone::Meld(DuelSeat::Seat1), &melds1),
            (TileZone::River(DuelSeat::Seat0), &river0),
            (TileZone::River(DuelSeat::Seat1), &river1),
            (TileZone::LiveWall, &live),
            (TileZone::DeadWall, &dead),
            (TileZone::SealedWall, &self.sealed_wall),
        ])
    }

    fn draw_phase_a(&mut self, seat: DuelSeat) -> Result<(), DuelError> {
        let Some(tile) = self.live_wall.pop_front() else {
            self.outcome = Some(TenHandOutcome::Draw {
                reason: "phase_a_wall_exhausted",
            });
            self.phase = TenPhase::Finished;
            return Ok(());
        };
        self.inventory
            .move_tile(tile, TileZone::LiveWall, TileZone::Hand(seat))?;
        let st = &mut self.seats[seat.index()];
        st.hand.push(tile);
        st.just_drawn = Some(tile);
        st.forbidden_kuikae_mask = 0;
        self.is_rinshan_turn = false;
        self.phase = TenPhase::PhaseAWaitAct { seat };
        Ok(())
    }

    fn draw_phase_b_attacker(
        &mut self,
        attacker: DuelSeat,
        defender: DuelSeat,
        next_draw_num: u8,
    ) -> Result<(), DuelError> {
        let Some(tile) = self.live_wall.pop_front() else {
            self.outcome = Some(TenHandOutcome::Draw {
                reason: "phase_b_wall_exhausted",
            });
            self.phase = TenPhase::Finished;
            return Ok(());
        };
        self.inventory
            .move_tile(tile, TileZone::LiveWall, TileZone::Hand(attacker))?;
        let st = &mut self.seats[attacker.index()];
        st.hand.push(tile);
        st.just_drawn = Some(tile);
        self.is_rinshan_turn = false;
        self.phase = TenPhase::PhaseBAttackerDraw {
            attacker,
            defender,
            draws_used_in_cycle: next_draw_num,
        };
        Ok(())
    }

    fn evaluate_tsumo(
        &self,
        rules: &TenDuelRules,
        seat: DuelSeat,
        win_tile: Tile136,
        override_hand: Option<&[Tile136]>,
        override_riichi: Option<bool>,
        allow_accidental: bool,
    ) -> HandValue {
        let st = &self.seats[seat.index()];
        let riichi = override_riichi.unwrap_or(st.riichi);
        let hand_tiles = override_hand.map_or_else(|| st.hand.clone(), |s| s.to_vec());
        let haitei = allow_accidental && !self.is_rinshan_turn && self.live_wall.is_empty();
        let rinshan = allow_accidental && self.is_rinshan_turn;
        let ura = if riichi && allow_accidental {
            self.ura_indicators()
        } else {
            Vec::new()
        };
        let input = HandInput {
            concealed_tiles: hand_tiles,
            melds: st.lut_melds(),
            win_tile,
            dora_indicators: self.dora_indicators(),
            ura_indicators: ura,
        };
        let ctx = DuelValueContext {
            is_tsumo: true,
            riichi,
            double_riichi: false,
            ippatsu: false,
            haitei,
            houtei: false,
            rinshan,
            chankan: false,
            tsumo_first_turn: false,
            round_wind: Some(self.round_wind),
            seat_wind: Some(self.seat_wind(seat)),
            is_dealer: seat == self.dealer,
            allow_kuitan: true,
            aka_man: rules.aka_man,
            aka_pin: rules.aka_pin,
            aka_sou: rules.aka_sou,
            ura_dora_enabled: allow_accidental,
            sanshoku_tsuukan_han: 0,
            sanshoku_tsuukan_kuisagari: true,
            double_yakuman_kokushi_13: false,
            double_yakuman_suuankou_tanki: false,
            double_yakuman_junsei_chuuren: false,
            double_yakuman_daisuushii: false,
        };
        duel_value::evaluate(&input, &ctx)
    }

    /// Returns the valid winning waits if `seat` declares with `(discard, riichi)`, or empty if illegal.
    fn declare_valid_waits(
        &self,
        rules: &TenDuelRules,
        scores: [i32; 2],
        seat: DuelSeat,
        discard: Tile136,
        riichi: bool,
    ) -> Vec<TileKind> {
        let st = &self.seats[seat.index()];
        if riichi && (!st.is_menzen() || scores[seat.index()] < rules.riichi_deposit) {
            return Vec::new();
        }
        if (st.forbidden_kuikae_mask & (1u64 << discard.kind().get())) != 0 {
            return Vec::new();
        }
        let mut rem = Vec::with_capacity(st.hand.len().saturating_sub(1));
        let mut removed = false;
        for &h in &st.hand {
            if !removed && h == discard {
                removed = true;
            } else {
                rem.push(h);
            }
        }
        if !removed {
            return Vec::new();
        }
        let melds = st.lut_melds();
        let waits = duel_value::structural_waits(&rem, &melds);
        if waits.is_empty() {
            return Vec::new();
        }
        // Furiten check MUST include the declaration discard itself!
        let new_discard_mask = st.discarded_kinds_mask | (1u64 << discard.kind().get());
        if waits
            .iter()
            .any(|wk| (new_discard_mask & (1u64 << wk.get())) != 0)
        {
            return Vec::new();
        }
        // At least one wait must have a real yaku without hypothetical accidental yaku
        // (rinshan/chankan/haitei/houtei disallowed; menzen tsumo allowed).
        let mut any_yaku = false;
        for &wk in &waits {
            // Construct a non-conflicting tile of kind `wk` for evaluation (prefer non-aka copy 3).
            let probe = wk.tile_copy(3);
            let v = self.evaluate_tsumo(rules, seat, probe, Some(&rem), Some(riichi), false);
            if v.has_shape && v.has_yaku {
                any_yaku = true;
                break;
            }
        }
        if !any_yaku {
            return Vec::new();
        }
        waits
    }

    fn can_phase_b_ankan(&self, rules: &TenDuelRules, attacker: DuelSeat, kind: TileKind) -> bool {
        if self.live_wall.is_empty() || self.total_kans >= 4 {
            return false;
        }
        let st = &self.seats[attacker.index()];
        let Some(drawn) = st.just_drawn else {
            return false;
        };
        if rules.phase_b_ankan_drawn_only && drawn.kind() != kind {
            return false;
        }
        let mut counts = [0u8; 34];
        let mut codes = [0u32; 4];
        for &t in &st.hand {
            let k = t.kind().as_usize();
            counts[k] += 1;
            codes[(k / 9).min(3)] += POW34[k];
        }
        if counts[kind.as_usize()] != 4 {
            return false;
        }
        let mut full_counts = counts;
        for m in &st.melds {
            for &t in &m.tiles {
                let k = t.kind().as_usize();
                full_counts[k] = full_counts[k].saturating_add(1);
            }
        }
        if drawn.kind() == kind
            && !luts().can_post_riichi_ankan_with_full_counts(
                &counts,
                &codes,
                &full_counts,
                kind.get(),
                st.melds.len(),
                false,
            )
        {
            return false;
        }
        // Executing Ankan removes ONLY the 4 copies of `kind`; when kanning a pre-existing quad
        // (`drawn.kind() != kind`), `drawn` remains in the 3*(4-(n_meld+1))+1 concealed hand!
        let post_hand: Vec<Tile136> = st
            .hand
            .iter()
            .copied()
            .filter(|t| t.kind() != kind)
            .collect();
        let mut post_melds = st.lut_melds();
        let quad: Vec<u8> = st
            .hand
            .iter()
            .filter(|t| t.kind() == kind)
            .map(|t| t.get())
            .collect();
        post_melds.push(Meld::new(MeldType::Ankan, quad, false, -1, None));
        let post_waits = duel_value::structural_waits(&post_hand, &post_melds);
        !post_waits.is_empty() && post_waits == self.attacker_waits
    }

    fn legal_phase_a_act(
        &self,
        rules: &TenDuelRules,
        scores: [i32; 2],
        seat: DuelSeat,
    ) -> Vec<DuelAction> {
        let st = &self.seats[seat.index()];
        let mut actions = Vec::new();
        let mut sorted = st.hand.clone();
        sorted.sort();
        for &tile in &sorted {
            if (st.forbidden_kuikae_mask & (1u64 << tile.kind().get())) != 0 {
                continue;
            }
            actions.push(DuelAction::Discard {
                tile,
                riichi: false,
            });
            if !self
                .declare_valid_waits(rules, scores, seat, tile, false)
                .is_empty()
            {
                actions.push(DuelAction::Declare {
                    discard: tile,
                    riichi: false,
                });
            }
            if !self
                .declare_valid_waits(rules, scores, seat, tile, true)
                .is_empty()
            {
                actions.push(DuelAction::Declare {
                    discard: tile,
                    riichi: true,
                });
            }
        }
        // Phase A Ankan/Kakan when after draw
        if st.just_drawn.is_some() && !self.live_wall.is_empty() && self.total_kans < 4 {
            let mut kc = [0u8; 34];
            for &t in &st.hand {
                kc[t.kind().as_usize()] += 1;
            }
            for (k, &cnt) in kc.iter().enumerate() {
                if cnt == 4
                    && let Some(kind) = TileKind::new(k as u8)
                {
                    actions.push(DuelAction::Ankan { kind });
                }
            }
            for m in &st.melds {
                if m.meld_type == MeldType::Pon
                    && let Some(first) = m.tiles.first()
                {
                    let pk = first.kind();
                    if let Some(&tile) = st.hand.iter().find(|t| t.kind() == pk) {
                        actions.push(DuelAction::Kakan { tile });
                    }
                }
            }
        }
        actions.sort();
        actions.dedup();
        actions
    }

    fn has_legal_discard_after(
        &self,
        hand: &[Tile136],
        removed: &[Tile136],
        forbidden: u64,
    ) -> bool {
        hand.iter()
            .any(|t| !removed.contains(t) && (forbidden & (1u64 << t.kind().get())) == 0)
    }

    fn canonical_reps(&self, rules: &TenDuelRules, sorted: &[Tile136]) -> Vec<Tile136> {
        let mut out = Vec::new();
        if let Some(&a) = sorted.iter().find(|&&t| self.is_aka_tile(rules, t)) {
            out.push(a);
        }
        if let Some(&n) = sorted.iter().find(|&&t| !self.is_aka_tile(rules, t)) {
            out.push(n);
        }
        out
    }

    fn legal_phase_a_calls(
        &self,
        rules: &TenDuelRules,
        responder: DuelSeat,
        tile: Tile136,
    ) -> Vec<DuelAction> {
        if self.live_wall.is_empty() {
            return Vec::new();
        }
        let st = &self.seats[responder.index()];
        let mut actions = Vec::new();
        let k = tile.kind();
        let mut same: Vec<Tile136> = st.hand.iter().copied().filter(|t| t.kind() == k).collect();
        same.sort();
        if same.len() >= 2 {
            let forbidden = 1u64 << k.get();
            let mut seen_aka = [false; 4];
            for i in 0..same.len() {
                for j in (i + 1)..same.len() {
                    let pair = [same[i], same[j]];
                    let aka = usize::from(self.is_aka_tile(rules, pair[0]))
                        + usize::from(self.is_aka_tile(rules, pair[1]));
                    if !seen_aka[aka] && self.has_legal_discard_after(&st.hand, &pair, forbidden) {
                        seen_aka[aka] = true;
                        actions.push(DuelAction::Pon { consumed: pair });
                    }
                }
            }
        }
        if same.len() == 3 && !self.live_wall.is_empty() && self.total_kans < 4 {
            actions.push(DuelAction::Daiminkan {
                consumed: [same[0], same[1], same[2]],
            });
        }
        if k.get() < 27 {
            let suit = k.suit();
            let rank = k.rank();
            let base = suit * 9;
            let pats: &[(i8, i8, Option<u8>)] = &[
                (-2, -1, rank.checked_sub(3)),
                (-1, 1, None),
                (1, 2, (rank + 3 < 9).then_some(rank + 3)),
            ];
            for &(d1, d2, opp) in pats {
                let r1 = rank as i8 + d1;
                let r2 = rank as i8 + d2;
                if !(0..9).contains(&r1) || !(0..9).contains(&r2) {
                    continue;
                }
                let (Some(k1), Some(k2)) = (
                    TileKind::new(base + r1 as u8),
                    TileKind::new(base + r2 as u8),
                ) else {
                    continue;
                };
                let mut c1: Vec<Tile136> =
                    st.hand.iter().copied().filter(|t| t.kind() == k1).collect();
                let mut c2: Vec<Tile136> =
                    st.hand.iter().copied().filter(|t| t.kind() == k2).collect();
                c1.sort();
                c2.sort();
                if c1.is_empty() || c2.is_empty() {
                    continue;
                }
                let mut forbidden = 1u64 << k.get();
                if let Some(o) = opp {
                    forbidden |= 1u64 << (base + o);
                }
                for a in self.canonical_reps(rules, &c1) {
                    for b in self.canonical_reps(rules, &c2) {
                        let mut pair = [a, b];
                        pair.sort();
                        if self.has_legal_discard_after(&st.hand, &pair, forbidden) {
                            actions.push(DuelAction::Chi { consumed: pair });
                        }
                    }
                }
            }
        }
        if !actions.is_empty() {
            actions.push(DuelAction::Pass);
            actions.sort();
            actions.dedup();
        }
        actions
    }

    fn legal_phase_b_attacker_actions(
        &self,
        rules: &TenDuelRules,
        attacker: DuelSeat,
        draws_used_in_cycle: u8,
    ) -> Vec<DuelAction> {
        let st = &self.seats[attacker.index()];
        let mut actions = Vec::new();
        if let Some(drawn) = st.just_drawn {
            let v = self.evaluate_tsumo(rules, attacker, drawn, None, None, true);
            if v.has_shape && v.has_yaku {
                actions.push(DuelAction::Tsumo);
            }
            actions.push(DuelAction::Discard {
                tile: drawn,
                riichi: false,
            });
            if rules.phase_b_fifth_draw_ankan_extra_draw
                || draws_used_in_cycle < rules.attacker_draws_per_round
            {
                let mut kc = [0u8; 34];
                for &t in &st.hand {
                    kc[t.kind().as_usize()] += 1;
                }
                for (k, &cnt) in kc.iter().enumerate() {
                    if cnt == 4
                        && let Some(kind) = TileKind::new(k as u8)
                        && self.can_phase_b_ankan(rules, attacker, kind)
                    {
                        actions.push(DuelAction::Ankan { kind });
                    }
                }
            }
        }
        actions.sort();
        actions.dedup();
        actions
    }
}

#[derive(Clone)]
pub(crate) struct TenMatch {
    rules: TenDuelRules,
    initial_dealer: DuelSeat,
    dealer: DuelSeat,
    scores: [i32; 2],
    honba: u32,
    kyotaku: u32,
    hand_index: u32,
    active_elapsed_ms: u64,
    in_settlement: bool,
    pending_next_honba: Option<u32>,
    current_hand: TenHand,
    finished_result: Option<DuelResult>,
}

impl TenMatch {
    pub(crate) fn open(
        rules: TenDuelRules,
        initial_dealer: DuelSeat,
        wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<Self, DuelError> {
        TenHand::validate_rules(&rules)?;
        let scores = [rules.starting_score, rules.starting_score];
        let wall = wall_source.next_wall()?;
        let current_hand = TenHand::open(&rules, wall, 0, initial_dealer, 0, 0, public_events)?;
        Ok(Self {
            rules,
            initial_dealer,
            dealer: initial_dealer,
            scores,
            honba: 0,
            kyotaku: 0,
            hand_index: 0,
            active_elapsed_ms: 0,
            in_settlement: false,
            pending_next_honba: None,
            current_hand,
            finished_result: None,
        })
    }

    fn finish_match(&mut self, reason: MatchEndReason, public_events: &mut Vec<PublicEvent>) {
        self.in_settlement = true;
        self.pending_next_honba = None;
        let rem_pot = (self.kyotaku as i32) * self.rules.riichi_deposit;
        if rem_pot > 0 {
            if self.scores[0] > self.scores[1] {
                self.scores[0] += rem_pot;
            } else if self.scores[1] > self.scores[0] {
                self.scores[1] += rem_pot;
            } else {
                let half = rem_pot / 2;
                self.scores[0] += half;
                self.scores[1] += half;
            }
            self.kyotaku = 0;
        }
        let winner = if self.scores[0] > self.scores[1] {
            Some(DuelSeat::Seat0)
        } else if self.scores[1] > self.scores[0] {
            Some(DuelSeat::Seat1)
        } else {
            None
        };
        public_events.push(PublicEvent::MatchFinished {
            final_scores: self.scores,
            winner,
            reason: format!("{reason:?}"),
        });
        self.finished_result = Some(DuelResult {
            preset_id: self.rules.preset_id.clone(),
            final_scores: self.scores,
            winner,
            hands_played: self.hand_index + 1,
            end_reason: reason,
        });
    }

    fn settle_hand(&mut self, public_events: &mut Vec<PublicEvent>) -> Result<(), DuelError> {
        let Some(outcome) = self.current_hand.outcome.clone() else {
            return Ok(());
        };
        let honba_bonus = (self.honba as i32) * self.rules.honba_bonus;
        let pot_bonus = (self.kyotaku as i32) * self.rules.riichi_deposit;
        let mut deltas = [0i32; 2];
        let (summary, next_honba, winner_seat) = match outcome {
            TenHandOutcome::DefenderHit { defender } => {
                let base = if defender == self.dealer {
                    self.rules.defender_hit_base_oya
                } else {
                    self.rules.defender_hit_base_ko
                };
                // Off-table reward: ONLY defender increases, attacker delta == 0!
                deltas[defender.index()] = base + honba_bonus + pot_bonus;
                self.kyotaku = 0;
                (
                    format!("ten_defender_hit:{:?}", defender),
                    0,
                    Some(defender),
                )
            }
            TenHandOutcome::AttackerTsumo { attacker, value } => {
                let payout_kind = if self.rules.tsumo_uses_four_player_total {
                    DuelPayoutKind::FourPlayerTsumoTotal
                } else {
                    DuelPayoutKind::RonTotal
                };
                let base = duel_value::duel_payout(
                    &value,
                    attacker == self.dealer,
                    payout_kind,
                    KiriagePolicy::default(),
                    true,
                ) as i32;
                deltas[attacker.index()] = base + honba_bonus + pot_bonus;
                self.kyotaku = 0;
                (
                    format!(
                        "ten_attacker_tsumo:{:?}:{}h{}f",
                        attacker, value.han, value.fu
                    ),
                    0,
                    Some(attacker),
                )
            }
            TenHandOutcome::Draw { reason } => (format!("ten_draw:{reason}"), self.honba + 1, None),
        };

        self.scores[0] += deltas[0];
        self.scores[1] += deltas[1];
        public_events.push(PublicEvent::HandSettled {
            hand_index: self.hand_index,
            score_deltas: deltas,
            scores_after: self.scores,
            kyotaku_after: self.kyotaku,
            summary,
        });

        // 1. Instant win at target_score (100,000)!
        if let Some(w) = winner_seat
            && self.scores[w.index()] >= self.rules.target_score
        {
            self.finish_match(
                MatchEndReason::TargetScoreReached { seat: w },
                public_events,
            );
            return Ok(());
        }

        // 2. 8-minute clock limit: finishes current hand, does NOT open a new hand!
        if self.active_elapsed_ms >= self.rules.time_limit_ms {
            self.finish_match(MatchEndReason::TimeLimitReached, public_events);
            return Ok(());
        }

        // 3. Pause on the inter-hand settlement screen (active clock paused until `advance_settlement`).
        self.in_settlement = true;
        self.pending_next_honba = Some(next_honba);
        Ok(())
    }
}

impl DuelMode for TenMatch {
    fn preset_id(&self) -> &'static str {
        DuelPreset::BakkaiTenEastWest202503V1.id()
    }

    fn ruleset(&self) -> DuelRuleset {
        DuelRuleset::Ten(self.rules.clone())
    }

    fn initial_dealer(&self) -> DuelSeat {
        self.initial_dealer
    }

    fn hand_index(&self) -> u32 {
        self.hand_index
    }

    fn is_finished(&self) -> bool {
        self.finished_result.is_some()
    }

    fn result(&self) -> Option<DuelResult> {
        self.finished_result.clone()
    }

    fn active_prompt(&self, seat: DuelSeat) -> Option<RequestPrompt> {
        if self.is_finished() || self.in_settlement {
            return None;
        }
        match self.current_hand.phase {
            TenPhase::PhaseAWaitAct { seat: active } if active == seat => {
                Some(RequestPrompt::Discrete {
                    actions: self
                        .current_hand
                        .legal_phase_a_act(&self.rules, self.scores, seat),
                })
            }
            TenPhase::PhaseAWaitCallResponse { discarder, tile } if discarder.other() == seat => {
                let actions = self
                    .current_hand
                    .legal_phase_a_calls(&self.rules, seat, tile);
                if actions.is_empty() {
                    None
                } else {
                    Some(RequestPrompt::Discrete { actions })
                }
            }
            TenPhase::PhaseBDefenderGuess { defender, .. } if defender == seat => {
                let valid_kinds = if self.rules.allow_repeat_prior_wrong_guess {
                    TileKind::ALL.to_vec()
                } else {
                    TileKind::ALL
                        .iter()
                        .copied()
                        .filter(|k| {
                            (self.current_hand.prior_wrong_guess_mask & (1u64 << k.get())) == 0
                        })
                        .collect()
                };
                Some(RequestPrompt::GuessTwoKinds { valid_kinds })
            }
            TenPhase::PhaseBAttackerDraw {
                attacker,
                draws_used_in_cycle,
                ..
            } if attacker == seat => Some(RequestPrompt::Discrete {
                actions: self.current_hand.legal_phase_b_attacker_actions(
                    &self.rules,
                    attacker,
                    draws_used_in_cycle,
                ),
            }),
            _ => None,
        }
    }

    fn apply_action(
        &mut self,
        seat: DuelSeat,
        action: DuelAction,
        _wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        if self.is_finished() {
            return Err(DuelError::MatchFinished);
        }
        if self.in_settlement {
            return Err(DuelError::StaleRequest);
        }
        let snapshot = self.clone();
        let res = (|| -> Result<(), DuelError> {
            match self.current_hand.phase.clone() {
                TenPhase::PhaseAWaitAct { seat: active } if active == seat => {
                    let legal = self
                        .current_hand
                        .legal_phase_a_act(&self.rules, self.scores, seat);
                    if !legal.contains(&action) {
                        return Err(DuelError::IllegalAction);
                    }
                    self.current_hand.unannounced_phase_a_draw = None;
                    match action {
                        DuelAction::Discard {
                            tile,
                            riichi: false,
                        } => {
                            let idx = seat.index();
                            let tsumogiri = self.current_hand.seats[idx].just_drawn == Some(tile);
                            let pos = self.current_hand.seats[idx]
                                .hand
                                .iter()
                                .position(|&t| t == tile)
                                .ok_or(DuelError::IllegalAction)?;
                            self.current_hand.seats[idx].hand.remove(pos);
                            self.current_hand.seats[idx].just_drawn = None;
                            self.current_hand.seats[idx].forbidden_kuikae_mask = 0;
                            self.current_hand.seats[idx].discarded_kinds_mask |=
                                1u64 << tile.kind().get();
                            self.current_hand.seats[idx].discards_in_phase_a += 1;
                            self.current_hand.inventory.move_tile(
                                tile,
                                TileZone::Hand(seat),
                                TileZone::River(seat),
                            )?;
                            self.current_hand.seats[idx].river.push(PublicRiverTile {
                                tile,
                                tsumogiri,
                                riichi_declared: false,
                                called: false,
                            });
                            public_events.push(PublicEvent::Discard {
                                seat,
                                tile,
                                tsumogiri,
                                riichi: false,
                            });

                            // 18-turn no-declaration limit check
                            if self.current_hand.seats[0].discards_in_phase_a
                                >= self.rules.phase_a_max_turns
                                && self.current_hand.seats[1].discards_in_phase_a
                                    >= self.rules.phase_a_max_turns
                            {
                                self.current_hand.outcome = Some(TenHandOutcome::Draw {
                                    reason: "phase_a_18_turns",
                                });
                                self.current_hand.phase = TenPhase::Finished;
                            } else {
                                let opp = seat.other();
                                let calls =
                                    self.current_hand
                                        .legal_phase_a_calls(&self.rules, opp, tile);
                                if !calls.is_empty() {
                                    self.current_hand.phase = TenPhase::PhaseAWaitCallResponse {
                                        discarder: seat,
                                        tile,
                                    };
                                } else {
                                    self.current_hand.draw_phase_a(opp)?;
                                    if matches!(
                                        self.current_hand.phase,
                                        TenPhase::PhaseAWaitAct { seat: s } if s == opp
                                    ) {
                                        self.current_hand.unannounced_phase_a_draw = Some(opp);
                                    }
                                }
                            }
                        }
                        DuelAction::Declare { discard, riichi } => {
                            let waits = self.current_hand.declare_valid_waits(
                                &self.rules,
                                self.scores,
                                seat,
                                discard,
                                riichi,
                            );
                            if waits.is_empty() {
                                return Err(DuelError::IllegalAction);
                            }
                            let idx = seat.index();
                            let tsumogiri =
                                self.current_hand.seats[idx].just_drawn == Some(discard);
                            let pos = self.current_hand.seats[idx]
                                .hand
                                .iter()
                                .position(|&t| t == discard)
                                .ok_or(DuelError::IllegalAction)?;
                            self.current_hand.seats[idx].hand.remove(pos);
                            self.current_hand.seats[idx].just_drawn = None;
                            self.current_hand.seats[idx].forbidden_kuikae_mask = 0;
                            self.current_hand.seats[idx].discarded_kinds_mask |=
                                1u64 << discard.kind().get();
                            self.current_hand.inventory.move_tile(
                                discard,
                                TileZone::Hand(seat),
                                TileZone::River(seat),
                            )?;
                            self.current_hand.seats[idx].river.push(PublicRiverTile {
                                tile: discard,
                                tsumogiri,
                                riichi_declared: riichi,
                                called: false,
                            });
                            if riichi {
                                self.scores[idx] -= self.rules.riichi_deposit;
                                self.kyotaku += 1;
                                self.current_hand.seats[idx].riichi = true;
                            }
                            self.current_hand.attacker = Some(seat);
                            self.current_hand.attacker_waits = waits;
                            public_events.push(PublicEvent::TenDeclared {
                                attacker: seat,
                                discard,
                                riichi,
                            });
                            // Atomic transition: NO call/ron window on declaration discard! Defender acts first!
                            self.current_hand.phase = TenPhase::PhaseBDefenderGuess {
                                attacker: seat,
                                defender: seat.other(),
                            };
                        }
                        DuelAction::Ankan { kind } => {
                            let idx = seat.index();
                            let mut quad = Vec::with_capacity(4);
                            let mut rem =
                                Vec::with_capacity(self.current_hand.seats[idx].hand.len());
                            for &t in &self.current_hand.seats[idx].hand {
                                if t.kind() == kind && quad.len() < 4 {
                                    quad.push(t);
                                } else {
                                    rem.push(t);
                                }
                            }
                            if quad.len() != 4 {
                                return Err(DuelError::IllegalAction);
                            }
                            quad.sort();
                            for &t in &quad {
                                self.current_hand.inventory.move_tile(
                                    t,
                                    TileZone::Hand(seat),
                                    TileZone::Meld(seat),
                                )?;
                            }
                            let meld = PublicMeld {
                                meld_type: MeldType::Ankan,
                                tiles: quad,
                                called_tile: None,
                                from_seat: None,
                            };
                            self.current_hand.seats[idx].hand = rem;
                            self.current_hand.seats[idx].melds.push(meld.clone());
                            self.current_hand.total_kans += 1;
                            public_events.push(PublicEvent::MeldDeclared { seat, meld });
                            self.current_hand.reveal_kan_dora(public_events);
                            let rin = self
                                .current_hand
                                .rinshan_wall
                                .pop_front()
                                .ok_or(DuelError::IllegalAction)?;
                            let repl = self
                                .current_hand
                                .live_wall
                                .pop_back()
                                .ok_or(DuelError::IllegalAction)?;
                            self.current_hand.inventory.move_tile(
                                repl,
                                TileZone::LiveWall,
                                TileZone::DeadWall,
                            )?;
                            self.current_hand.dead_replacements.push(repl);
                            self.current_hand.inventory.move_tile(
                                rin,
                                TileZone::DeadWall,
                                TileZone::Hand(seat),
                            )?;
                            self.current_hand.seats[idx].hand.push(rin);
                            self.current_hand.seats[idx].just_drawn = Some(rin);
                            self.current_hand.is_rinshan_turn = true;
                        }
                        DuelAction::Kakan { tile } => {
                            let idx = seat.index();
                            let pos = self.current_hand.seats[idx]
                                .hand
                                .iter()
                                .position(|&t| t == tile)
                                .ok_or(DuelError::IllegalAction)?;
                            self.current_hand.seats[idx].hand.remove(pos);
                            self.current_hand.inventory.move_tile(
                                tile,
                                TileZone::Hand(seat),
                                TileZone::Meld(seat),
                            )?;
                            let pon = self.current_hand.seats[idx]
                                .melds
                                .iter_mut()
                                .find(|m| {
                                    m.meld_type == MeldType::Pon
                                        && m.tiles.first().is_some_and(|t| t.kind() == tile.kind())
                                })
                                .ok_or(DuelError::IllegalAction)?;
                            pon.meld_type = MeldType::Kakan;
                            pon.tiles.push(tile);
                            pon.tiles.sort();
                            let updated = pon.clone();
                            self.current_hand.total_kans += 1;
                            public_events.push(PublicEvent::MeldDeclared {
                                seat,
                                meld: updated,
                            });
                            self.current_hand.reveal_kan_dora(public_events);
                            let rin = self
                                .current_hand
                                .rinshan_wall
                                .pop_front()
                                .ok_or(DuelError::IllegalAction)?;
                            let repl = self
                                .current_hand
                                .live_wall
                                .pop_back()
                                .ok_or(DuelError::IllegalAction)?;
                            self.current_hand.inventory.move_tile(
                                repl,
                                TileZone::LiveWall,
                                TileZone::DeadWall,
                            )?;
                            self.current_hand.dead_replacements.push(repl);
                            self.current_hand.inventory.move_tile(
                                rin,
                                TileZone::DeadWall,
                                TileZone::Hand(seat),
                            )?;
                            self.current_hand.seats[idx].hand.push(rin);
                            self.current_hand.seats[idx].just_drawn = Some(rin);
                            self.current_hand.is_rinshan_turn = true;
                        }
                        _ => return Err(DuelError::IllegalAction),
                    }
                }
                TenPhase::PhaseAWaitCallResponse { discarder, tile }
                    if discarder.other() == seat =>
                {
                    let legal = self
                        .current_hand
                        .legal_phase_a_calls(&self.rules, seat, tile);
                    if !legal.contains(&action) {
                        return Err(DuelError::IllegalAction);
                    }
                    match action {
                        DuelAction::Pass => {
                            self.current_hand.draw_phase_a(seat)?;
                            if matches!(
                                self.current_hand.phase,
                                TenPhase::PhaseAWaitAct { seat: s } if s == seat
                            ) {
                                self.current_hand.unannounced_phase_a_draw = Some(seat);
                            }
                        }
                        DuelAction::Chi { consumed } => {
                            let k = tile.kind();
                            let mut kp = [consumed[0].kind().get(), consumed[1].kind().get()];
                            kp.sort();
                            let mut forbidden = 1u64 << k.get();
                            if k.get() < kp[0] && kp[1] % 9 < 8 {
                                forbidden |= 1u64 << (kp[1] + 1);
                            } else if k.get() > kp[1] && kp[0] % 9 > 0 {
                                forbidden |= 1u64 << (kp[0] - 1);
                            }
                            self.claim_phase_a_meld(
                                seat,
                                discarder,
                                tile,
                                MeldType::Chi,
                                &consumed,
                                forbidden,
                                public_events,
                            )?;
                            self.current_hand.phase = TenPhase::PhaseAWaitAct { seat };
                        }
                        DuelAction::Pon { consumed } => {
                            let forbidden = 1u64 << tile.kind().get();
                            self.claim_phase_a_meld(
                                seat,
                                discarder,
                                tile,
                                MeldType::Pon,
                                &consumed,
                                forbidden,
                                public_events,
                            )?;
                            self.current_hand.phase = TenPhase::PhaseAWaitAct { seat };
                        }
                        DuelAction::Daiminkan { consumed } => {
                            self.claim_phase_a_meld(
                                seat,
                                discarder,
                                tile,
                                MeldType::Daiminkan,
                                &consumed,
                                0,
                                public_events,
                            )?;
                            self.current_hand.total_kans += 1;
                            self.current_hand.reveal_kan_dora(public_events);
                            let rin = self
                                .current_hand
                                .rinshan_wall
                                .pop_front()
                                .ok_or(DuelError::IllegalAction)?;
                            let repl = self
                                .current_hand
                                .live_wall
                                .pop_back()
                                .ok_or(DuelError::IllegalAction)?;
                            self.current_hand.inventory.move_tile(
                                repl,
                                TileZone::LiveWall,
                                TileZone::DeadWall,
                            )?;
                            self.current_hand.dead_replacements.push(repl);
                            self.current_hand.inventory.move_tile(
                                rin,
                                TileZone::DeadWall,
                                TileZone::Hand(seat),
                            )?;
                            self.current_hand.seats[seat.index()].hand.push(rin);
                            self.current_hand.seats[seat.index()].just_drawn = Some(rin);
                            self.current_hand.is_rinshan_turn = true;
                            self.current_hand.phase = TenPhase::PhaseAWaitAct { seat };
                        }
                        _ => return Err(DuelError::IllegalAction),
                    }
                }
                TenPhase::PhaseBDefenderGuess { attacker, defender } if defender == seat => {
                    let DuelAction::Guess { kinds: [g0, g1] } = action else {
                        return Err(DuelError::IllegalAction);
                    };
                    if !self.rules.allow_duplicate_guess && g0 == g1 {
                        return Err(DuelError::IllegalAction);
                    }
                    if !self.rules.allow_repeat_prior_wrong_guess
                        && (((self.current_hand.prior_wrong_guess_mask & (1u64 << g0.get())) != 0)
                            || ((self.current_hand.prior_wrong_guess_mask & (1u64 << g1.get()))
                                != 0))
                    {
                        return Err(DuelError::IllegalAction);
                    }
                    // Sequential reveal of atomic two-guess submission.
                    let hit0 = self.current_hand.attacker_waits.contains(&g0);
                    self.current_hand.defender_guesses_history.push((g0, hit0));
                    public_events.push(PublicEvent::TenGuessRevealed {
                        defender,
                        kind: g0,
                        hit: hit0,
                    });
                    if hit0 {
                        if !self.rules.hide_second_guess_on_first_hit {
                            let hit1 = self.current_hand.attacker_waits.contains(&g1);
                            self.current_hand.defender_guesses_history.push((g1, hit1));
                            public_events.push(PublicEvent::TenGuessRevealed {
                                defender,
                                kind: g1,
                                hit: hit1,
                            });
                        }
                        self.current_hand.outcome = Some(TenHandOutcome::DefenderHit { defender });
                        self.current_hand.phase = TenPhase::Finished;
                    } else {
                        self.current_hand.prior_wrong_guess_mask |= 1u64 << g0.get();
                        let hit1 = self.current_hand.attacker_waits.contains(&g1);
                        self.current_hand.defender_guesses_history.push((g1, hit1));
                        public_events.push(PublicEvent::TenGuessRevealed {
                            defender,
                            kind: g1,
                            hit: hit1,
                        });
                        if hit1 {
                            self.current_hand.outcome =
                                Some(TenHandOutcome::DefenderHit { defender });
                            self.current_hand.phase = TenPhase::Finished;
                        } else {
                            self.current_hand.prior_wrong_guess_mask |= 1u64 << g1.get();
                            // Both guesses missed: if 0 live tiles remain, attacker gets 0 draws -> immediate draw!
                            if self.current_hand.live_wall.is_empty() {
                                self.current_hand.outcome = Some(TenHandOutcome::Draw {
                                    reason: "phase_b_zero_live_wall",
                                });
                                self.current_hand.phase = TenPhase::Finished;
                            } else {
                                self.current_hand
                                    .draw_phase_b_attacker(attacker, defender, 1)?;
                            }
                        }
                    }
                }
                TenPhase::PhaseBAttackerDraw {
                    attacker,
                    defender,
                    draws_used_in_cycle,
                } if attacker == seat => {
                    let legal = self.current_hand.legal_phase_b_attacker_actions(
                        &self.rules,
                        attacker,
                        draws_used_in_cycle,
                    );
                    if !legal.contains(&action) {
                        return Err(DuelError::IllegalAction);
                    }
                    match action {
                        DuelAction::Tsumo => {
                            let drawn = self.current_hand.seats[attacker.index()]
                                .just_drawn
                                .ok_or(DuelError::IllegalAction)?;
                            let value = self.current_hand.evaluate_tsumo(
                                &self.rules,
                                attacker,
                                drawn,
                                None,
                                None,
                                true,
                            );
                            self.current_hand.outcome =
                                Some(TenHandOutcome::AttackerTsumo { attacker, value });
                            self.current_hand.phase = TenPhase::Finished;
                        }
                        DuelAction::Ankan { kind } => {
                            let idx = attacker.index();
                            let mut quad = Vec::with_capacity(4);
                            let mut rem =
                                Vec::with_capacity(self.current_hand.seats[idx].hand.len());
                            for &t in &self.current_hand.seats[idx].hand {
                                if t.kind() == kind && quad.len() < 4 {
                                    quad.push(t);
                                } else {
                                    rem.push(t);
                                }
                            }
                            quad.sort();
                            for &t in &quad {
                                self.current_hand.inventory.move_tile(
                                    t,
                                    TileZone::Hand(attacker),
                                    TileZone::Meld(attacker),
                                )?;
                            }
                            let meld = PublicMeld {
                                meld_type: MeldType::Ankan,
                                tiles: quad,
                                called_tile: None,
                                from_seat: None,
                            };
                            self.current_hand.seats[idx].hand = rem;
                            self.current_hand.seats[idx].melds.push(meld.clone());
                            self.current_hand.total_kans += 1;
                            public_events.push(PublicEvent::MeldDeclared {
                                seat: attacker,
                                meld,
                            });
                            self.current_hand.reveal_kan_dora(public_events);
                            let rin = self
                                .current_hand
                                .rinshan_wall
                                .pop_front()
                                .ok_or(DuelError::IllegalAction)?;
                            let repl = self
                                .current_hand
                                .live_wall
                                .pop_back()
                                .ok_or(DuelError::IllegalAction)?;
                            self.current_hand.inventory.move_tile(
                                repl,
                                TileZone::LiveWall,
                                TileZone::DeadWall,
                            )?;
                            self.current_hand.dead_replacements.push(repl);
                            self.current_hand.inventory.move_tile(
                                rin,
                                TileZone::DeadWall,
                                TileZone::Hand(attacker),
                            )?;
                            self.current_hand.seats[idx].hand.push(rin);
                            self.current_hand.seats[idx].just_drawn = Some(rin);
                            self.current_hand.is_rinshan_turn = true;
                            let next_count = if self.rules.phase_b_fifth_draw_ankan_extra_draw {
                                draws_used_in_cycle
                            } else {
                                draws_used_in_cycle
                                    .saturating_add(1)
                                    .min(self.rules.attacker_draws_per_round)
                            };
                            self.current_hand.phase = TenPhase::PhaseBAttackerDraw {
                                attacker,
                                defender,
                                draws_used_in_cycle: next_count,
                            };
                        }
                        DuelAction::Discard {
                            tile,
                            riichi: false,
                        } => {
                            let idx = attacker.index();
                            let pos = self.current_hand.seats[idx]
                                .hand
                                .iter()
                                .position(|&t| t == tile)
                                .ok_or(DuelError::IllegalAction)?;
                            self.current_hand.seats[idx].hand.remove(pos);
                            self.current_hand.seats[idx].just_drawn = None;
                            self.current_hand.inventory.move_tile(
                                tile,
                                TileZone::Hand(attacker),
                                TileZone::River(attacker),
                            )?;
                            self.current_hand.seats[idx].river.push(PublicRiverTile {
                                tile,
                                tsumogiri: true,
                                riichi_declared: false,
                                called: false,
                            });
                            public_events.push(PublicEvent::Discard {
                                seat: attacker,
                                tile,
                                tsumogiri: true,
                                riichi: false,
                            });
                            if self.current_hand.live_wall.is_empty() {
                                self.current_hand.outcome = Some(TenHandOutcome::Draw {
                                    reason: "phase_b_wall_exhausted",
                                });
                                self.current_hand.phase = TenPhase::Finished;
                            } else if draws_used_in_cycle >= self.rules.attacker_draws_per_round {
                                // 5 draws exhausted without winning: MUST return to Defender Guess!
                                self.current_hand.phase =
                                    TenPhase::PhaseBDefenderGuess { attacker, defender };
                            } else {
                                self.current_hand.draw_phase_b_attacker(
                                    attacker,
                                    defender,
                                    draws_used_in_cycle + 1,
                                )?;
                            }
                        }
                        _ => return Err(DuelError::IllegalAction),
                    }
                }
                _ => return Err(DuelError::StaleRequest),
            }

            self.current_hand.verify_inventory()?;
            if self.current_hand.outcome.is_some() {
                self.settle_hand(public_events)?;
            }
            Ok(())
        })();
        if res.is_err() {
            *self = snapshot;
        }
        res
    }

    fn advance_active_ms(&mut self, delta_ms: u64) -> Result<(), DuelError> {
        // Advancing clock during settlement (inter-hand or post-match) is a no-op returning Ok(()).
        if self.is_finished() || self.in_settlement {
            return Ok(());
        }
        self.active_elapsed_ms = self.active_elapsed_ms.saturating_add(delta_ms);
        Ok(())
    }

    fn active_elapsed_ms(&self) -> u64 {
        self.active_elapsed_ms
    }

    fn is_in_settlement(&self) -> bool {
        self.in_settlement && !self.is_finished()
    }

    fn advance_settlement(
        &mut self,
        wall_source: &mut WallSource,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        if self.is_finished() {
            return Err(DuelError::MatchFinished);
        }
        let Some(next_honba) = self.pending_next_honba else {
            return Err(DuelError::IllegalAction);
        };
        if !self.in_settlement {
            return Err(DuelError::IllegalAction);
        }
        let mut draft = self.clone();
        let next_wall = wall_source.next_wall()?;
        draft.honba = next_honba;
        draft.dealer = draft.dealer.other();
        draft.hand_index += 1;
        draft.in_settlement = false;
        draft.pending_next_honba = None;
        draft.current_hand = TenHand::open(
            &draft.rules,
            next_wall,
            draft.hand_index,
            draft.dealer,
            draft.honba,
            draft.kyotaku,
            public_events,
        )?;
        *self = draft;
        Ok(())
    }

    fn public_view(&self) -> PublicView {
        self.projected_public_view(None)
    }

    fn seat_view(&self, seat: DuelSeat) -> SeatView {
        let st = &self.current_hand.seats[seat.index()];
        let mut own_hand = st.hand.clone();
        own_hand.sort();
        SeatView {
            seat,
            public: self.projected_public_view(Some(seat)),
            private: ModeSeatPrivateView::Ten {
                own_hand,
                just_drawn: st.just_drawn,
            },
        }
    }
}

impl TenMatch {
    fn projected_public_view(&self, viewer: Option<DuelSeat>) -> PublicView {
        let mask_unannounced = !self.is_finished()
            && !self.in_settlement
            && self.current_hand.unannounced_phase_a_draw.is_some()
            && viewer != self.current_hand.unannounced_phase_a_draw;
        let make_seat = |seat: DuelSeat| {
            let st = &self.current_hand.seats[seat.index()];
            let mut hand_count = st.hand.len() as u8;
            if mask_unannounced && self.current_hand.unannounced_phase_a_draw == Some(seat) {
                hand_count = hand_count.saturating_sub(1);
            }
            PublicSeatState {
                seat,
                score: self.scores[seat.index()],
                seat_wind: Some(self.current_hand.seat_wind(seat)),
                hand_count,
                riichi: st.riichi,
                river: st.river.clone(),
                melds: st.melds.clone(),
                hand_locked: false,
                spare_pool_count: 0,
            }
        };
        let (phase_a_turns, draws_used) = (
            self.current_hand.seats[0]
                .discards_in_phase_a
                .min(self.current_hand.seats[1].discards_in_phase_a),
            match self.current_hand.phase {
                TenPhase::PhaseBAttackerDraw {
                    draws_used_in_cycle,
                    ..
                } => draws_used_in_cycle,
                _ => 0,
            },
        );
        let mut live_wall_remaining = self.current_hand.live_wall.len() as u8;
        if mask_unannounced {
            live_wall_remaining = live_wall_remaining.saturating_add(1);
        }
        PublicView {
            preset_id: self.rules.preset_id.clone(),
            hand_index: self.hand_index,
            dealer: self.dealer,
            honba: self.honba,
            kyotaku: self.kyotaku,
            seats: [make_seat(DuelSeat::Seat0), make_seat(DuelSeat::Seat1)],
            finished: self.is_finished(),
            mode: ModePublicView::Ten {
                round_wind: self.current_hand.round_wind,
                hand_number: self.hand_index,
                phase_a_turns,
                live_wall_remaining,
                dora_indicators: self.current_hand.dora_indicators(),
                attacker: self.current_hand.attacker,
                defender_guesses_history: self.current_hand.defender_guesses_history.clone(),
                attacker_draws_used_in_cycle: draws_used,
                active_elapsed_ms: self.active_elapsed_ms,
                time_limit_ms: self.rules.time_limit_ms,
                in_settlement: self.in_settlement,
            },
        }
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "apply a phase A call with explicit river source, consumed tiles and discard restrictions"
    )]
    fn claim_phase_a_meld(
        &mut self,
        claimer: DuelSeat,
        discarder: DuelSeat,
        tile: Tile136,
        meld_type: MeldType,
        consumed: &[Tile136],
        forbidden: u64,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        let last = self.current_hand.seats[discarder.index()]
            .river
            .last_mut()
            .ok_or(DuelError::IllegalAction)?;
        if last.tile != tile || last.called {
            return Err(DuelError::IllegalAction);
        }
        last.called = true;
        self.current_hand.inventory.move_tile(
            tile,
            TileZone::River(discarder),
            TileZone::Meld(claimer),
        )?;
        let mut meld_tiles = vec![tile];
        for &ct in consumed {
            let pos = self.current_hand.seats[claimer.index()]
                .hand
                .iter()
                .position(|&t| t == ct)
                .ok_or(DuelError::IllegalAction)?;
            self.current_hand.seats[claimer.index()].hand.remove(pos);
            self.current_hand.inventory.move_tile(
                ct,
                TileZone::Hand(claimer),
                TileZone::Meld(claimer),
            )?;
            meld_tiles.push(ct);
        }
        meld_tiles.sort();
        let meld = PublicMeld {
            meld_type,
            tiles: meld_tiles,
            called_tile: Some(tile),
            from_seat: Some(discarder),
        };
        let st = &mut self.current_hand.seats[claimer.index()];
        st.melds.push(meld.clone());
        st.just_drawn = None;
        st.forbidden_kuikae_mask = forbidden;
        public_events.push(PublicEvent::MeldDeclared {
            seat: claimer,
            meld,
        });
        Ok(())
    }
}
