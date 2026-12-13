//! Single-hand state machine for Bakkai ordinary two-player Riichi (`R1`).
//!
//! Consumes `DuelAction` (Task 1) and `arena_lut::duel_value` (Task 2), validates 136-tile
//! entity conservation on every state transition, and outputs `HandOutcome` without rotating dealer.

use std::collections::VecDeque;

use arena_lut::duel_value::{self, DuelValueContext, HandInput, HandValue};
use arena_lut::lut::{POW34, luts};
use arena_lut::yaku::{ID_KOKUSHI, ID_KOKUSHI_13};
use arena_lut::{Meld, MeldType, Tile136, TileKind, Wind};
use serde::{Deserialize, Serialize};

use super::inventory::{
    RIICHI_LIVE_WALL_SLICE, RIICHI_OMOTE_DORA_SLICE, RIICHI_RINSHAN_SLICE,
    RIICHI_SEALED_WALL_SLICE, RIICHI_URA_DORA_SLICE, TileInventory, TileZone, Wall136,
};
use super::view::{
    AnkanDeclaration, ModePublicView, ModeSeatPrivateView, PublicEvent, PublicMeld,
    PublicRiverTile, PublicSeatState, PublicView, RequestPrompt, SeatView,
};
use super::{DuelAction, DuelError, DuelSeat, RiichiDuelRules};

/// Abortive draw causes supported by R1 (no suufon renda, no suucha riichi, no sanchaho).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AbortiveDrawReason {
    KyuushuKyuuhai { seat: DuelSeat },
    Suukaikan,
}

/// Terminal outcome of a single R1 hand (consumed by `riichi_match.rs` for point settlement & rotation).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HandOutcome {
    Tsumo {
        winner: DuelSeat,
        value: HandValue,
        riichi_sticks_added: u32,
        riichi_paid_by_seat: [bool; 2],
    },
    Ron {
        winner: DuelSeat,
        loser: DuelSeat,
        value: HandValue,
        chankan: bool,
        riichi_sticks_added: u32,
        riichi_paid_by_seat: [bool; 2],
    },
    ExhaustiveDraw {
        tenpai: [bool; 2],
        riichi_sticks_added: u32,
        riichi_paid_by_seat: [bool; 2],
    },
    AbortiveDraw {
        reason: AbortiveDrawReason,
        riichi_sticks_added: u32,
        riichi_paid_by_seat: [bool; 2],
    },
}

#[derive(Debug, Clone)]
struct SeatHandState {
    hand: Vec<Tile136>,
    melds: Vec<PublicMeld>,
    river: Vec<PublicRiverTile>,
    just_drawn: Option<Tile136>,
    riichi: bool,
    double_riichi: bool,
    ippatsu: bool,
    discarded_kinds_mask: u64,
    doujun_furiten: bool,
    riichi_furiten: bool,
    forbidden_kuikae_mask: u64,
}

impl SeatHandState {
    fn new(hand: Vec<Tile136>) -> Self {
        Self {
            hand,
            melds: Vec::new(),
            river: Vec::new(),
            just_drawn: None,
            riichi: false,
            double_riichi: false,
            ippatsu: false,
            discarded_kinds_mask: 0,
            doujun_furiten: false,
            riichi_furiten: false,
            forbidden_kuikae_mask: 0,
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

    fn waits(&self) -> Vec<TileKind> {
        duel_value::structural_waits(&self.hand, &self.lut_melds())
    }

    fn is_furiten(&self, waits: &[TileKind]) -> bool {
        if self.doujun_furiten || self.riichi_furiten {
            return true;
        }
        waits
            .iter()
            .any(|wk| (self.discarded_kinds_mask & (1u64 << wk.get())) != 0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RiichiPhase {
    WaitAct {
        seat: DuelSeat,
    },
    WaitDiscardResponse {
        discarder: DuelSeat,
        tile: Tile136,
        pending_riichi: bool,
        was_first_turn_at_discard: bool,
        was_last_discard: bool,
        responder_waited_on_tile: bool,
    },
    WaitChankan {
        kan_seat: DuelSeat,
        tile: Tile136,
        is_ankan: bool,
        kind: TileKind,
        can_ron: bool,
        responder_waited_on_tile: bool,
    },
    Finished,
}

/// Single-hand R1 referee state machine.
#[derive(Debug, Clone)]
pub struct RiichiHand {
    rules: RiichiDuelRules,
    round_wind: Wind,
    hand_number: u8,
    hand_index: u32,
    dealer: DuelSeat,
    scores: [i32; 2],
    honba: u32,
    kyotaku: u32,
    riichi_sticks_added: u32,
    riichi_paid_by_seat: [bool; 2],

    seats: [SeatHandState; 2],
    live_wall: VecDeque<Tile136>,
    rinshan_wall: VecDeque<Tile136>,
    omote_dora_pool: [Tile136; 5],
    ura_dora_pool: [Tile136; 5],
    dead_replacements: Vec<Tile136>,
    sealed_wall: [Tile136; 56],
    inventory: TileInventory,

    dora_revealed: usize,
    pending_kan_dora: usize,
    draws_taken: u8,
    normal_draws_taken: u8,
    any_call_or_kan: bool,
    is_rinshan_turn: bool,
    kans_by_seat: [u8; 2],
    pending_suukaikan: bool,
    /// Post-discard normal draw not yet revealed by any public action of the drawer.
    unannounced_post_discard_draw: Option<DuelSeat>,
    /// Pending riichi accepted immediately after discard/pass (before opponent acts publicly).
    unannounced_riichi_accepted: Option<DuelSeat>,
    /// Deferred kan-dora revealed internally for the post-discard drawer, held back from
    /// `public_events` and opponent `projected_public_view` until the drawer acts publicly (`R4-10`).
    unannounced_kan_dora_count: usize,

    phase: RiichiPhase,
    outcome: Option<HandOutcome>,
}

impl RiichiHand {
    pub fn validate_rules(rules: &RiichiDuelRules) -> Result<(), DuelError> {
        if rules.live_wall_budget != 40
            || rules.dead_wall_size != 14
            || rules.sealed_wall_size != 56
            || rules.aka_man > 4
            || rules.aka_pin > 4
            || rules.aka_sou > 4
            || rules.riichi_deposit < 0
        {
            return Err(DuelError::InvalidRuleset);
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "open a hand from a supplied wall and explicit starting match state for replay"
    )]
    pub fn open(
        rules: RiichiDuelRules,
        wall: Wall136,
        round_wind: Wind,
        hand_number: u8,
        hand_index: u32,
        dealer: DuelSeat,
        scores: [i32; 2],
        honba: u32,
        kyotaku: u32,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<Self, DuelError> {
        Self::validate_rules(&rules)?;
        let non_dealer = dealer.other();
        let dealer_init = wall.0[0..13].to_vec();
        let non_dealer_init = wall.0[13..26].to_vec();
        let live_wall: VecDeque<Tile136> = wall.0[RIICHI_LIVE_WALL_SLICE].iter().copied().collect();
        let rinshan_wall: VecDeque<Tile136> =
            wall.0[RIICHI_RINSHAN_SLICE].iter().copied().collect();

        let mut omote_dora_pool = [wall.0[0]; 5];
        omote_dora_pool.copy_from_slice(&wall.0[RIICHI_OMOTE_DORA_SLICE]);
        let mut ura_dora_pool = [wall.0[0]; 5];
        ura_dora_pool.copy_from_slice(&wall.0[RIICHI_URA_DORA_SLICE]);
        let mut sealed_wall = [wall.0[0]; 56];
        sealed_wall.copy_from_slice(&wall.0[RIICHI_SEALED_WALL_SLICE]);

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
        for &t in &rinshan_wall {
            assignments.push((t, TileZone::DeadWall));
        }
        for &t in &omote_dora_pool {
            assignments.push((t, TileZone::DeadWall));
        }
        for &t in &ura_dora_pool {
            assignments.push((t, TileZone::DeadWall));
        }
        for &t in &sealed_wall {
            assignments.push((t, TileZone::SealedWall));
        }
        let inventory = TileInventory::from_assignments(&assignments)?;

        let mut seats = [
            SeatHandState::new(Vec::new()),
            SeatHandState::new(Vec::new()),
        ];
        seats[dealer.index()] = SeatHandState::new(dealer_init);
        seats[non_dealer.index()] = SeatHandState::new(non_dealer_init);

        let mut hand = Self {
            rules,
            round_wind,
            hand_number,
            hand_index,
            dealer,
            scores,
            honba,
            kyotaku,
            riichi_sticks_added: 0,
            riichi_paid_by_seat: [false, false],
            seats,
            live_wall,
            rinshan_wall,
            omote_dora_pool,
            ura_dora_pool,
            dead_replacements: Vec::new(),
            sealed_wall,
            inventory,
            dora_revealed: 1,
            pending_kan_dora: 0,
            draws_taken: 0,
            normal_draws_taken: 0,
            any_call_or_kan: false,
            is_rinshan_turn: false,
            kans_by_seat: [0, 0],
            pending_suukaikan: false,
            unannounced_post_discard_draw: None,
            unannounced_riichi_accepted: None,
            unannounced_kan_dora_count: 0,
            phase: RiichiPhase::WaitAct { seat: dealer },
            outcome: None,
        };

        public_events.push(PublicEvent::HandStarted {
            hand_index,
            dealer,
            honba,
            kyotaku,
            dora_indicators: hand.dora_indicators(),
        });

        // Dealer takes first draw immediately from the 40-tile live wall (leaving 39).
        hand.draw_normal(dealer)?;
        hand.verify_inventory()?;
        Ok(hand)
    }

    pub fn outcome(&self) -> Option<&HandOutcome> {
        self.outcome.as_ref()
    }

    pub fn is_finished(&self) -> bool {
        self.outcome.is_some()
    }

    pub fn live_wall_remaining(&self) -> u8 {
        self.live_wall.len() as u8
    }

    pub fn draws_taken(&self) -> u8 {
        self.draws_taken
    }

    pub fn scores(&self) -> [i32; 2] {
        self.scores
    }

    pub fn kyotaku(&self) -> u32 {
        self.kyotaku
    }

    pub fn dora_indicators(&self) -> Vec<Tile136> {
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
    fn is_first_turn_uninterrupted(&self) -> bool {
        !self.any_call_or_kan && self.normal_draws_taken <= 2
    }

    #[inline]
    fn total_kans(&self) -> u8 {
        self.kans_by_seat[0] + self.kans_by_seat[1]
    }

    #[inline]
    fn is_aka_tile(&self, tile: Tile136) -> bool {
        let raw = tile.get();
        if (16..20).contains(&raw) {
            (raw - 16) < self.rules.aka_man
        } else if (52..56).contains(&raw) {
            (raw - 52) < self.rules.aka_pin
        } else if (88..92).contains(&raw) {
            (raw - 88) < self.rules.aka_sou
        } else {
            false
        }
    }

    fn evaluate_win(
        &self,
        seat: DuelSeat,
        win_tile: Tile136,
        is_tsumo: bool,
        chankan: bool,
    ) -> HandValue {
        let st = &self.seats[seat.index()];
        let haitei = is_tsumo && !self.is_rinshan_turn && self.live_wall.is_empty();
        let houtei = !is_tsumo && !chankan && self.live_wall.is_empty();
        let rinshan = is_tsumo && self.is_rinshan_turn;
        let tsumo_first_turn = is_tsumo && self.is_first_turn_uninterrupted();
        let ura = if st.riichi && self.rules.ura_dora_enabled {
            self.ura_indicators()
        } else {
            Vec::new()
        };
        let input = HandInput {
            concealed_tiles: st.hand.clone(),
            melds: st.lut_melds(),
            win_tile,
            dora_indicators: self.dora_indicators(),
            ura_indicators: ura,
        };
        let ctx = DuelValueContext {
            is_tsumo,
            riichi: st.riichi,
            double_riichi: st.double_riichi,
            ippatsu: st.ippatsu,
            haitei,
            houtei,
            rinshan,
            chankan,
            tsumo_first_turn,
            round_wind: Some(self.round_wind),
            seat_wind: Some(self.seat_wind(seat)),
            is_dealer: seat == self.dealer,
            allow_kuitan: self.rules.kuitan_allowed,
            aka_man: self.rules.aka_man,
            aka_pin: self.rules.aka_pin,
            aka_sou: self.rules.aka_sou,
            ura_dora_enabled: self.rules.ura_dora_enabled,
            sanshoku_tsuukan_han: 0,
            sanshoku_tsuukan_kuisagari: true,
            double_yakuman_kokushi_13: false,
            double_yakuman_suuankou_tanki: false,
            double_yakuman_junsei_chuuren: false,
            double_yakuman_daisuushii: false,
        };
        duel_value::evaluate(&input, &ctx)
    }

    fn draw_normal(&mut self, seat: DuelSeat) -> Result<(), DuelError> {
        let Some(tile) = self.live_wall.pop_front() else {
            return self.finish_exhaustive_draw();
        };
        self.inventory
            .move_tile(tile, TileZone::LiveWall, TileZone::Hand(seat))?;
        let st = &mut self.seats[seat.index()];
        st.hand.push(tile);
        st.just_drawn = Some(tile);
        // General minogashi (doujun furiten) clears ONLY on a normal draw from the live wall.
        st.doujun_furiten = false;
        st.forbidden_kuikae_mask = 0;
        self.draws_taken += 1;
        self.normal_draws_taken += 1;
        self.is_rinshan_turn = false;
        self.phase = RiichiPhase::WaitAct { seat };
        Ok(())
    }

    fn draw_rinshan(&mut self, seat: DuelSeat) -> Result<(), DuelError> {
        let Some(rinshan_tile) = self.rinshan_wall.pop_front() else {
            return Err(DuelError::IllegalAction);
        };
        let Some(repl) = self.live_wall.pop_back() else {
            return Err(DuelError::IllegalAction);
        };
        self.inventory
            .move_tile(repl, TileZone::LiveWall, TileZone::DeadWall)?;
        self.dead_replacements.push(repl);

        self.inventory
            .move_tile(rinshan_tile, TileZone::DeadWall, TileZone::Hand(seat))?;
        let st = &mut self.seats[seat.index()];
        st.hand.push(rinshan_tile);
        st.just_drawn = Some(rinshan_tile);
        // NOTE: Rinshan draw (including after Daiminkan) does NOT clear general minogashi!
        st.forbidden_kuikae_mask = 0;
        self.draws_taken += 1;
        self.is_rinshan_turn = true;
        self.phase = RiichiPhase::WaitAct { seat };
        Ok(())
    }

    fn flush_pending_kan_dora(&mut self, public_events: &mut Vec<PublicEvent>) {
        if !self.rules.kan_dora_enabled {
            self.pending_kan_dora = 0;
            return;
        }
        while self.pending_kan_dora > 0 && self.dora_revealed < 5 {
            self.pending_kan_dora -= 1;
            let ind = self.omote_dora_pool[self.dora_revealed];
            self.dora_revealed += 1;
            public_events.push(PublicEvent::DoraRevealed { indicator: ind });
        }
    }

    fn flush_pending_kan_dora_unannounced(&mut self) {
        if !self.rules.kan_dora_enabled {
            self.pending_kan_dora = 0;
            return;
        }
        while self.pending_kan_dora > 0 && self.dora_revealed < 5 {
            self.pending_kan_dora -= 1;
            self.dora_revealed += 1;
            self.unannounced_kan_dora_count += 1;
        }
    }

    fn emit_unannounced_kan_dora(&mut self, public_events: &mut Vec<PublicEvent>) {
        if self.unannounced_kan_dora_count > 0 {
            let start = self
                .dora_revealed
                .saturating_sub(self.unannounced_kan_dora_count);
            for idx in start..self.dora_revealed {
                public_events.push(PublicEvent::DoraRevealed {
                    indicator: self.omote_dora_pool[idx],
                });
            }
            self.unannounced_kan_dora_count = 0;
        }
    }

    fn reveal_one_kan_dora_immediately(&mut self, public_events: &mut Vec<PublicEvent>) {
        if self.rules.kan_dora_enabled && self.dora_revealed < 5 {
            let ind = self.omote_dora_pool[self.dora_revealed];
            self.dora_revealed += 1;
            public_events.push(PublicEvent::DoraRevealed { indicator: ind });
        }
    }

    fn finish_exhaustive_draw(&mut self) -> Result<(), DuelError> {
        let t0 = !self.seats[0].waits().is_empty();
        let t1 = !self.seats[1].waits().is_empty();
        self.outcome = Some(HandOutcome::ExhaustiveDraw {
            tenpai: [t0, t1],
            riichi_sticks_added: self.riichi_sticks_added,
            riichi_paid_by_seat: self.riichi_paid_by_seat,
        });
        self.phase = RiichiPhase::Finished;
        Ok(())
    }

    fn finish_abortive(&mut self, reason: AbortiveDrawReason) {
        self.outcome = Some(HandOutcome::AbortiveDraw {
            reason,
            riichi_sticks_added: self.riichi_sticks_added,
            riichi_paid_by_seat: self.riichi_paid_by_seat,
        });
        self.phase = RiichiPhase::Finished;
    }

    fn establish_pending_riichi(
        &mut self,
        seat: DuelSeat,
        was_first_turn_at_discard: bool,
        called_on_declaration: bool,
    ) {
        let idx = seat.index();
        self.scores[idx] -= self.rules.riichi_deposit;
        self.kyotaku += 1;
        self.riichi_sticks_added += 1;
        self.riichi_paid_by_seat[idx] = true;
        let st = &mut self.seats[idx];
        st.riichi = true;
        st.double_riichi = was_first_turn_at_discard;
        st.ippatsu = !called_on_declaration;
    }

    fn can_declare_kyuushu(&self, seat: DuelSeat) -> bool {
        if !self.rules.kyuushu_kyuuhai_enabled || !self.is_first_turn_uninterrupted() {
            return false;
        }
        let st = &self.seats[seat.index()];
        if st.just_drawn.is_none() || !st.melds.is_empty() {
            return false;
        }
        let mut seen = 0u64;
        for &t in &st.hand {
            let k = t.kind();
            if k.is_terminal_or_honor() {
                seen |= 1u64 << k.get();
            }
        }
        seen.count_ones() >= 9
    }

    fn can_post_riichi_ankan_for(&self, seat: DuelSeat, kind: TileKind) -> bool {
        let st = &self.seats[seat.index()];
        let Some(drawn) = st.just_drawn else {
            return false;
        };
        if drawn.kind() != kind {
            return false;
        }
        let mut counts = [0u8; 34];
        let mut codes = [0u32; 4];
        for &t in &st.hand {
            let k = t.kind().as_usize();
            counts[k] += 1;
            codes[(k / 9).min(3)] += POW34[k];
        }
        let mut full_counts = counts;
        for m in &st.melds {
            for &t in &m.tiles {
                let k = t.kind().as_usize();
                full_counts[k] = full_counts[k].saturating_add(1);
            }
        }
        if !luts().can_post_riichi_ankan_with_full_counts(
            &counts,
            &codes,
            &full_counts,
            kind.get(),
            st.melds.len(),
            false,
        ) {
            return false;
        }
        // Also ensure full-count structural waits match before & after (guards 5th-copy pseudo-waits).
        let mut pre_hand = st.hand.clone();
        if let Some(pos) = pre_hand.iter().position(|&t| t == drawn) {
            pre_hand.remove(pos);
        }
        let pre_waits = duel_value::structural_waits(&pre_hand, &st.lut_melds());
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
        !pre_waits.is_empty() && pre_waits == post_waits
    }

    fn legal_wait_act_actions(&self, seat: DuelSeat) -> Vec<DuelAction> {
        let st = &self.seats[seat.index()];
        let mut actions = Vec::new();

        // 1. Tsumo (only when just_drawn is present)
        if let Some(drawn) = st.just_drawn {
            let v = self.evaluate_win(seat, drawn, true, false);
            if v.has_shape && v.has_yaku {
                actions.push(DuelAction::Tsumo);
            }
        }

        // 2. Kyuushu Kyuuhai
        if self.can_declare_kyuushu(seat) {
            actions.push(DuelAction::KyuushuKyuuhai);
        }

        // 3. Ankan / Kakan (only after a draw, when live wall has replenishment and total kans < 4)
        if st.just_drawn.is_some() && !self.live_wall.is_empty() && self.total_kans() < 4 {
            let mut kind_counts = [0u8; 34];
            for &t in &st.hand {
                kind_counts[t.kind().as_usize()] += 1;
            }
            for (k_idx, &cnt) in kind_counts.iter().enumerate() {
                if cnt == 4
                    && let Some(kind) = TileKind::new(k_idx as u8)
                    && (!st.riichi || self.can_post_riichi_ankan_for(seat, kind))
                {
                    actions.push(DuelAction::Ankan { kind });
                }
            }
            if !st.riichi {
                for m in &st.melds {
                    if m.meld_type == MeldType::Pon
                        && let Some(first) = m.tiles.first()
                    {
                        let pon_kind = first.kind();
                        if let Some(&tile) = st.hand.iter().find(|t| t.kind() == pon_kind) {
                            actions.push(DuelAction::Kakan { tile });
                        }
                    }
                }
            }
        }

        // 4. Discards
        if st.riichi {
            if let Some(drawn) = st.just_drawn {
                actions.push(DuelAction::Discard {
                    tile: drawn,
                    riichi: false,
                });
            }
        } else {
            let can_ever_riichi = st.just_drawn.is_some()
                && st.is_menzen()
                && self.scores[seat.index()] >= self.rules.riichi_deposit
                && self.live_wall.len() >= 2
                && !self.pending_suukaikan;
            let melds_lut = if can_ever_riichi {
                st.lut_melds()
            } else {
                Vec::new()
            };

            let riichi_kind_mask: u64 = if can_ever_riichi {
                let n_meld = melds_lut.len();
                let mut concealed_counts = [0u8; 34];
                let mut full_counts = [0u8; 34];
                let mut codes = [0u32; 4];
                let mut valid = true;
                for &t in &st.hand {
                    let k = t.kind().as_usize();
                    if concealed_counts[k] >= 4 {
                        valid = false;
                        break;
                    }
                    concealed_counts[k] += 1;
                    full_counts[k] += 1;
                    codes[(k / 9).min(3)] += arena_lut::lut::POW34[k];
                }
                if valid {
                    for m in &melds_lut {
                        for &tid in &m.tiles {
                            let k = usize::from(tid / 4);
                            if k < 34 {
                                full_counts[k] = full_counts[k].saturating_add(1).min(4);
                            }
                        }
                    }
                    let lut = arena_lut::lut::luts();
                    let mut mask = 0u64;
                    for k in 0..34 {
                        if concealed_counts[k] == 0 {
                            continue;
                        }
                        concealed_counts[k] -= 1;
                        full_counts[k] = full_counts[k].saturating_sub(1);
                        let s = (k / 9).min(3);
                        codes[s] -= arena_lut::lut::POW34[k];
                        if lut.wait_mask_34(&concealed_counts, &codes, n_meld, &full_counts) != 0 {
                            mask |= 1u64 << k;
                        }
                        concealed_counts[k] += 1;
                        full_counts[k] = full_counts[k].saturating_add(1).min(4);
                        codes[s] += arena_lut::lut::POW34[k];
                    }
                    mask
                } else {
                    0
                }
            } else {
                0
            };

            let mut sorted_hand = st.hand.clone();
            sorted_hand.sort();
            for &tile in &sorted_hand {
                if self.rules.kuikae_forbidden
                    && (st.forbidden_kuikae_mask & (1u64 << tile.kind().get())) != 0
                {
                    continue;
                }
                actions.push(DuelAction::Discard {
                    tile,
                    riichi: false,
                });
                if (riichi_kind_mask & (1u64 << tile.kind().get())) != 0 {
                    actions.push(DuelAction::Discard { tile, riichi: true });
                }
            }
        }

        actions.sort();
        actions.dedup();
        actions
    }

    fn has_legal_discard_after_removing(
        &self,
        hand: &[Tile136],
        removed: &[Tile136],
        forbidden_mask: u64,
    ) -> bool {
        if !self.rules.kuikae_forbidden {
            return hand.len() > removed.len();
        }
        hand.iter()
            .any(|t| !removed.contains(t) && (forbidden_mask & (1u64 << t.kind().get())) == 0)
    }

    fn legal_discard_response_actions(
        &self,
        responder: DuelSeat,
        discard_tile: Tile136,
        was_last_discard: bool,
    ) -> Vec<DuelAction> {
        let st = &self.seats[responder.index()];
        let mut actions = Vec::new();

        // 1. Ron (allowed even on last discard -> Houtei)
        let waits = st.waits();
        if !st.is_furiten(&waits) {
            let v = self.evaluate_win(responder, discard_tile, false, false);
            if v.has_shape && v.has_yaku {
                actions.push(DuelAction::Ron);
            }
        }

        // 2. Calls (forbidden on last discard, during pending suukaikan, or while riichi)
        if !was_last_discard && !self.pending_suukaikan && !st.riichi {
            let k = discard_tile.kind();
            let mut same_kind: Vec<Tile136> =
                st.hand.iter().copied().filter(|t| t.kind() == k).collect();
            same_kind.sort();

            // Pon (distinguish red vs non-red combinations canonically)
            if same_kind.len() >= 2 {
                let forbidden = 1u64 << k.get();
                let mut seen_aka_counts = [false; 4];
                for i in 0..same_kind.len() {
                    for j in (i + 1)..same_kind.len() {
                        let pair = [same_kind[i], same_kind[j]];
                        let aka_cnt = usize::from(self.is_aka_tile(pair[0]))
                            + usize::from(self.is_aka_tile(pair[1]));
                        if !seen_aka_counts[aka_cnt]
                            && self.has_legal_discard_after_removing(&st.hand, &pair, forbidden)
                        {
                            seen_aka_counts[aka_cnt] = true;
                            actions.push(DuelAction::Pon { consumed: pair });
                        }
                    }
                }
            }

            // Daiminkan
            if same_kind.len() == 3 && !self.live_wall.is_empty() && self.total_kans() < 4 {
                actions.push(DuelAction::Daiminkan {
                    consumed: [same_kind[0], same_kind[1], same_kind[2]],
                });
            }

            // Chi (in 2-player, opponent is always kamicha!)
            if k.get() < 27 {
                let suit = k.suit();
                let rank = k.rank();
                let base = suit * 9;
                let patterns: &[(i8, i8, Option<u8>)] = &[
                    (-2, -1, rank.checked_sub(3)), // high end: (r-2, r-1) + r -> forbids r and r-3
                    (-1, 1, None),                 // kanchan: (r-1, r+1) + r -> forbids r only
                    (1, 2, (rank + 3 < 9).then_some(rank + 3)), // low end: r + (r+1, r+2) -> forbids r and r+3
                ];
                for &(d1, d2, opp_rank) in patterns {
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
                    if let Some(or) = opp_rank {
                        forbidden |= 1u64 << (base + or);
                    }
                    // Keep lowest copy per aka/non-aka class for k1 and k2
                    let reps1 = self.canonical_kind_reps(&c1);
                    let reps2 = self.canonical_kind_reps(&c2);
                    for a in reps1 {
                        for b in &reps2 {
                            let mut pair = [a, *b];
                            pair.sort();
                            if self.has_legal_discard_after_removing(&st.hand, &pair, forbidden) {
                                actions.push(DuelAction::Chi { consumed: pair });
                            }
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

    fn canonical_kind_reps(&self, sorted_tiles: &[Tile136]) -> Vec<Tile136> {
        let mut reps = Vec::new();
        if let Some(&aka) = sorted_tiles.iter().find(|&&t| self.is_aka_tile(t)) {
            reps.push(aka);
        }
        if let Some(&normal) = sorted_tiles.iter().find(|&&t| !self.is_aka_tile(t)) {
            reps.push(normal);
        }
        reps
    }

    fn can_chankan(&self, responder: DuelSeat, tile: Tile136, is_ankan: bool) -> bool {
        if is_ankan && !self.rules.allows_ron_on_ankan_for_kokushi_musou {
            return false;
        }
        let st = &self.seats[responder.index()];
        let waits = st.waits();
        if st.is_furiten(&waits) {
            return false;
        }
        let v = self.evaluate_win(responder, tile, false, true);
        if !v.has_shape || !v.has_yaku {
            return false;
        }
        if is_ankan {
            v.yaku_ids.contains(&ID_KOKUSHI) || v.yaku_ids.contains(&ID_KOKUSHI_13)
        } else {
            true
        }
    }

    pub fn active_prompt(&self, seat: DuelSeat) -> Option<RequestPrompt> {
        match self.phase {
            RiichiPhase::WaitAct { seat: active } if active == seat => {
                Some(RequestPrompt::Discrete {
                    actions: self.legal_wait_act_actions(seat),
                })
            }
            RiichiPhase::WaitDiscardResponse {
                discarder,
                tile,
                was_last_discard,
                ..
            } if discarder.other() == seat => {
                let actions = self.legal_discard_response_actions(seat, tile, was_last_discard);
                if actions.is_empty() {
                    None
                } else {
                    Some(RequestPrompt::Discrete { actions })
                }
            }
            RiichiPhase::WaitChankan {
                kan_seat, can_ron, ..
            } if kan_seat.other() == seat => {
                let mut actions = vec![DuelAction::Pass];
                if can_ron {
                    actions.push(DuelAction::Ron);
                }
                Some(RequestPrompt::Discrete { actions })
            }
            _ => None,
        }
    }

    pub fn apply_action(
        &mut self,
        seat: DuelSeat,
        action: DuelAction,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        // Uniform validation against legal actions first (no state mutation on error!).
        let Some(RequestPrompt::Discrete { actions }) = self.active_prompt(seat) else {
            return Err(DuelError::StaleRequest);
        };
        if !actions.contains(&action) {
            return Err(DuelError::IllegalAction);
        }

        match self.phase.clone() {
            RiichiPhase::WaitAct { seat: active } if active == seat => {
                self.handle_wait_act(seat, action, public_events)?;
            }
            RiichiPhase::WaitDiscardResponse {
                discarder,
                tile,
                pending_riichi,
                was_first_turn_at_discard,
                was_last_discard,
                responder_waited_on_tile,
            } if discarder.other() == seat => {
                self.handle_discard_response(
                    seat,
                    discarder,
                    tile,
                    pending_riichi,
                    was_first_turn_at_discard,
                    was_last_discard,
                    responder_waited_on_tile,
                    action,
                    public_events,
                )?;
            }
            RiichiPhase::WaitChankan {
                kan_seat,
                tile,
                is_ankan,
                kind,
                can_ron,
                responder_waited_on_tile,
            } if kan_seat.other() == seat => {
                self.handle_chankan_response(
                    seat,
                    kan_seat,
                    tile,
                    is_ankan,
                    kind,
                    can_ron,
                    responder_waited_on_tile,
                    action,
                    public_events,
                )?;
            }
            _ => return Err(DuelError::StaleRequest),
        }

        self.verify_inventory()?;
        Ok(())
    }

    fn handle_wait_act(
        &mut self,
        seat: DuelSeat,
        action: DuelAction,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        // The active seat is now emitting a public action, so any previously unannounced
        // post-discard draw / riichi acceptance / deferred kan-dora becomes public (`R4-10`).
        self.unannounced_post_discard_draw = None;
        self.unannounced_riichi_accepted = None;
        self.emit_unannounced_kan_dora(public_events);
        match action {
            DuelAction::Tsumo => {
                let drawn = self.seats[seat.index()]
                    .just_drawn
                    .ok_or(DuelError::IllegalAction)?;
                let value = self.evaluate_win(seat, drawn, true, false);
                self.outcome = Some(HandOutcome::Tsumo {
                    winner: seat,
                    value,
                    riichi_sticks_added: self.riichi_sticks_added,
                    riichi_paid_by_seat: self.riichi_paid_by_seat,
                });
                self.phase = RiichiPhase::Finished;
                Ok(())
            }
            DuelAction::KyuushuKyuuhai => {
                self.finish_abortive(AbortiveDrawReason::KyuushuKyuuhai { seat });
                Ok(())
            }
            DuelAction::Ankan { kind } => {
                // Defer flushing prior pending kan dora into `complete_ankan` (after WaitChankan).
                let sample_tile = *self.seats[seat.index()]
                    .hand
                    .iter()
                    .find(|t| t.kind() == kind)
                    .ok_or(DuelError::IllegalAction)?;
                public_events.push(PublicEvent::AnkanDeclared(AnkanDeclaration { seat, kind }));
                let opp = seat.other();
                // Branch ONLY on public facts (rule flag + terminal/honor kind + opp has no melds)
                // so the kan player can never infer from immediate dora flip / prompt whether opp
                // actually holds a Kokushi Musou chankan wait!
                if self.rules.allows_ron_on_ankan_for_kokushi_musou
                    && kind.is_terminal_or_honor()
                    && self.seats[opp.index()].melds.is_empty()
                {
                    let can_ron = self.can_chankan(opp, sample_tile, true);
                    self.phase = RiichiPhase::WaitChankan {
                        kan_seat: seat,
                        tile: sample_tile,
                        is_ankan: true,
                        kind,
                        can_ron,
                        responder_waited_on_tile: false,
                    };
                    return Ok(());
                }
                self.complete_ankan(seat, kind, public_events)
            }
            DuelAction::Kakan { tile } => {
                // Defer flushing prior pending kan dora into `complete_kakan` (after WaitChankan).
                let opp = seat.other();
                // Branch ONLY on public river furiten: if opp has never publicly discarded `tile.kind()`,
                // open WaitChankan unconditionally so Kakan never leaks opp's hidden hand; if opp already
                // discarded `tile.kind()` (always true in 2P when Pon came from opp), opp is publicly
                // discard-furiten on `tile.kind()` so Chankan is publicly impossible.
                let opp_publicly_discarded_kind = (self.seats[opp.index()].discarded_kinds_mask
                    & (1u64 << tile.kind().get()))
                    != 0;
                if !opp_publicly_discarded_kind {
                    let can_ron = self.can_chankan(opp, tile, false);
                    let responder_waited_on_tile =
                        self.seats[opp.index()].waits().contains(&tile.kind());
                    self.phase = RiichiPhase::WaitChankan {
                        kan_seat: seat,
                        tile,
                        is_ankan: false,
                        kind: tile.kind(),
                        can_ron,
                        responder_waited_on_tile,
                    };
                    return Ok(());
                }
                self.complete_kakan(seat, tile, public_events)
            }
            DuelAction::Discard { tile, riichi } => {
                // Defer flushing pending kan dora until Ron / Suukaikan / exhaustive draw are ruled out.
                let was_first_turn = self.is_first_turn_uninterrupted();
                let idx = seat.index();
                let tsumogiri = self.seats[idx].just_drawn == Some(tile);

                // If riichi player discards a self-drawn winning wait tile, permanent riichi furiten triggers!
                if self.seats[idx].riichi
                    && let Some(drawn) = self.seats[idx].just_drawn
                {
                    let mut pre = self.seats[idx].hand.clone();
                    if let Some(p) = pre.iter().position(|&t| t == drawn) {
                        pre.remove(p);
                    }
                    let waits = duel_value::structural_waits(&pre, &self.seats[idx].lut_melds());
                    if waits.contains(&drawn.kind()) {
                        self.seats[idx].riichi_furiten = true;
                    }
                }

                // Clear own ippatsu after discarding on own turn.
                self.seats[idx].ippatsu = false;
                self.seats[idx].forbidden_kuikae_mask = 0;

                let pos = self.seats[idx]
                    .hand
                    .iter()
                    .position(|&t| t == tile)
                    .ok_or(DuelError::IllegalAction)?;
                self.seats[idx].hand.remove(pos);
                self.seats[idx].just_drawn = None;
                self.inventory
                    .move_tile(tile, TileZone::Hand(seat), TileZone::River(seat))?;
                self.seats[idx].discarded_kinds_mask |= 1u64 << tile.kind().get();
                self.seats[idx].river.push(PublicRiverTile {
                    tile,
                    tsumogiri,
                    riichi_declared: riichi,
                    called: false,
                });
                self.is_rinshan_turn = false;

                public_events.push(PublicEvent::Discard {
                    seat,
                    tile,
                    tsumogiri,
                    riichi,
                });

                let opp = seat.other();
                let opp_waits = self.seats[opp.index()].waits();
                let responder_waited_on_tile = opp_waits.contains(&tile.kind());
                let was_last_discard = self.live_wall.is_empty();

                let resp_actions = self.legal_discard_response_actions(opp, tile, was_last_discard);
                if !resp_actions.is_empty() {
                    self.phase = RiichiPhase::WaitDiscardResponse {
                        discarder: seat,
                        tile,
                        pending_riichi: riichi,
                        was_first_turn_at_discard: was_first_turn,
                        was_last_discard,
                        responder_waited_on_tile,
                    };
                    return Ok(());
                }

                // No legal response: apply missed-wait furiten if opp had a yaku-less wait on tile.
                if responder_waited_on_tile {
                    self.seats[opp.index()].doujun_furiten = true;
                    if self.seats[opp.index()].riichi {
                        self.seats[opp.index()].riichi_furiten = true;
                    }
                }
                if riichi {
                    self.establish_pending_riichi(seat, was_first_turn, false);
                }

                // Suukaikan takes priority over exhaustive draw even when live wall reached 0!
                if self.pending_suukaikan {
                    self.finish_abortive(AbortiveDrawReason::Suukaikan);
                    return Ok(());
                }
                if was_last_discard {
                    return self.finish_exhaustive_draw();
                }
                self.flush_pending_kan_dora_unannounced();
                self.draw_normal(opp)?;
                self.unannounced_post_discard_draw = Some(opp);
                if riichi {
                    self.unannounced_riichi_accepted = Some(seat);
                }
                Ok(())
            }
            _ => Err(DuelError::IllegalAction),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "resolve the discard using the captured response window rather than re-reading mutable state"
    )]
    fn handle_discard_response(
        &mut self,
        responder: DuelSeat,
        discarder: DuelSeat,
        tile: Tile136,
        pending_riichi: bool,
        was_first_turn_at_discard: bool,
        was_last_discard: bool,
        responder_waited_on_tile: bool,
        action: DuelAction,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        match action {
            DuelAction::Ron => {
                // Declaration tile Ron'd -> pending riichi does NOT establish (no 1,000 paid)!
                let value = self.evaluate_win(responder, tile, false, false);
                self.outcome = Some(HandOutcome::Ron {
                    winner: responder,
                    loser: discarder,
                    value,
                    chankan: false,
                    riichi_sticks_added: self.riichi_sticks_added,
                    riichi_paid_by_seat: self.riichi_paid_by_seat,
                });
                self.phase = RiichiPhase::Finished;
                Ok(())
            }
            DuelAction::Pass => {
                if responder_waited_on_tile {
                    self.seats[responder.index()].doujun_furiten = true;
                    if self.seats[responder.index()].riichi {
                        self.seats[responder.index()].riichi_furiten = true;
                    }
                }
                if pending_riichi {
                    self.establish_pending_riichi(discarder, was_first_turn_at_discard, false);
                }
                if self.pending_suukaikan {
                    self.finish_abortive(AbortiveDrawReason::Suukaikan);
                    return Ok(());
                }
                if was_last_discard {
                    return self.finish_exhaustive_draw();
                }
                self.flush_pending_kan_dora_unannounced();
                self.draw_normal(responder)?;
                self.unannounced_post_discard_draw = Some(responder);
                if pending_riichi {
                    self.unannounced_riichi_accepted = Some(discarder);
                }
                Ok(())
            }
            DuelAction::Chi { consumed } => {
                if responder_waited_on_tile {
                    self.seats[responder.index()].doujun_furiten = true;
                }
                if pending_riichi {
                    self.establish_pending_riichi(discarder, was_first_turn_at_discard, true);
                }
                self.any_call_or_kan = true;
                self.seats[0].ippatsu = false;
                self.seats[1].ippatsu = false;

                // Compute chi kuikae forbidden kinds
                let k = tile.kind();
                let mut k_pair = [consumed[0].kind().get(), consumed[1].kind().get()];
                k_pair.sort();
                let mut forbidden = 1u64 << k.get();
                if k.get() < k_pair[0] && k_pair[1] % 9 < 8 {
                    forbidden |= 1u64 << (k_pair[1] + 1);
                } else if k.get() > k_pair[1] && k_pair[0] % 9 > 0 {
                    forbidden |= 1u64 << (k_pair[0] - 1);
                }

                self.flush_pending_kan_dora(public_events);
                self.claim_discard_into_meld(
                    responder,
                    discarder,
                    tile,
                    MeldType::Chi,
                    &consumed,
                    forbidden,
                    public_events,
                )?;
                self.phase = RiichiPhase::WaitAct { seat: responder };
                Ok(())
            }
            DuelAction::Pon { consumed } => {
                if responder_waited_on_tile {
                    self.seats[responder.index()].doujun_furiten = true;
                }
                if pending_riichi {
                    self.establish_pending_riichi(discarder, was_first_turn_at_discard, true);
                }
                self.any_call_or_kan = true;
                self.seats[0].ippatsu = false;
                self.seats[1].ippatsu = false;

                let forbidden = 1u64 << tile.kind().get();
                self.flush_pending_kan_dora(public_events);
                self.claim_discard_into_meld(
                    responder,
                    discarder,
                    tile,
                    MeldType::Pon,
                    &consumed,
                    forbidden,
                    public_events,
                )?;
                self.phase = RiichiPhase::WaitAct { seat: responder };
                Ok(())
            }
            DuelAction::Daiminkan { consumed } => {
                // Choosing Daiminkan while waiting on the discarded tile triggers general minogashi.
                // The rinshan draw clears it only when `rules.daiminkan_clears_doujun_furiten` is
                // true (frozen R1 default is false, so it normally stays set).
                if responder_waited_on_tile {
                    self.seats[responder.index()].doujun_furiten = true;
                }
                if pending_riichi {
                    self.establish_pending_riichi(discarder, was_first_turn_at_discard, true);
                }
                self.any_call_or_kan = true;
                self.seats[0].ippatsu = false;
                self.seats[1].ippatsu = false;

                self.flush_pending_kan_dora(public_events);
                self.claim_discard_into_meld(
                    responder,
                    discarder,
                    tile,
                    MeldType::Daiminkan,
                    &consumed,
                    0,
                    public_events,
                )?;
                self.record_kan_opened(responder);
                self.pending_kan_dora += 1;
                self.draw_rinshan(responder)?;
                if self.rules.daiminkan_clears_doujun_furiten {
                    self.seats[responder.index()].doujun_furiten = false;
                }
                Ok(())
            }
            _ => Err(DuelError::IllegalAction),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "apply one meld with explicit tile ownership, kuikae restrictions and public event output"
    )]
    fn claim_discard_into_meld(
        &mut self,
        claimer: DuelSeat,
        discarder: DuelSeat,
        tile: Tile136,
        meld_type: MeldType,
        consumed: &[Tile136],
        forbidden_kuikae_mask: u64,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        // Mark discard as called in discarder's river history and move entity River -> Meld.
        let last_river = self.seats[discarder.index()]
            .river
            .last_mut()
            .ok_or(DuelError::IllegalAction)?;
        if last_river.tile != tile || last_river.called {
            return Err(DuelError::IllegalAction);
        }
        last_river.called = true;
        self.inventory
            .move_tile(tile, TileZone::River(discarder), TileZone::Meld(claimer))?;

        let mut meld_tiles = Vec::with_capacity(consumed.len() + 1);
        meld_tiles.push(tile);
        for &ct in consumed {
            let pos = self.seats[claimer.index()]
                .hand
                .iter()
                .position(|&t| t == ct)
                .ok_or(DuelError::IllegalAction)?;
            self.seats[claimer.index()].hand.remove(pos);
            self.inventory
                .move_tile(ct, TileZone::Hand(claimer), TileZone::Meld(claimer))?;
            meld_tiles.push(ct);
        }
        meld_tiles.sort();

        let meld = PublicMeld {
            meld_type,
            tiles: meld_tiles,
            called_tile: Some(tile),
            from_seat: Some(discarder),
        };
        let st = &mut self.seats[claimer.index()];
        st.melds.push(meld.clone());
        st.just_drawn = None;
        st.forbidden_kuikae_mask = forbidden_kuikae_mask;
        public_events.push(PublicEvent::MeldDeclared {
            seat: claimer,
            meld,
        });
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "use the kan window's saved wait and ron eligibility when resolving the response"
    )]
    fn handle_chankan_response(
        &mut self,
        responder: DuelSeat,
        kan_seat: DuelSeat,
        tile: Tile136,
        is_ankan: bool,
        kind: TileKind,
        can_ron: bool,
        responder_waited_on_tile: bool,
        action: DuelAction,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        match action {
            DuelAction::Ron if can_ron => {
                // Robbed kan never completed -> no kan dora flipped, no rinshan, no suukaikan!
                let value = self.evaluate_win(responder, tile, false, true);
                self.outcome = Some(HandOutcome::Ron {
                    winner: responder,
                    loser: kan_seat,
                    value,
                    chankan: true,
                    riichi_sticks_added: self.riichi_sticks_added,
                    riichi_paid_by_seat: self.riichi_paid_by_seat,
                });
                self.phase = RiichiPhase::Finished;
                Ok(())
            }
            DuelAction::Pass => {
                // Only apply missed-chankan furiten if the responder actually had a chankan wait
                // (passing a non-Kokushi [Pass]-only Ankan window must never trigger furiten!).
                if can_ron || (!is_ankan && responder_waited_on_tile) {
                    self.seats[responder.index()].doujun_furiten = true;
                    if self.seats[responder.index()].riichi {
                        self.seats[responder.index()].riichi_furiten = true;
                    }
                }
                if is_ankan {
                    self.complete_ankan(kan_seat, kind, public_events)
                } else {
                    self.complete_kakan(kan_seat, tile, public_events)
                }
            }
            _ => Err(DuelError::IllegalAction),
        }
    }

    fn complete_ankan(
        &mut self,
        seat: DuelSeat,
        kind: TileKind,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        self.any_call_or_kan = true;
        self.seats[0].ippatsu = false;
        self.seats[1].ippatsu = false;

        let mut quad = Vec::with_capacity(4);
        let mut remaining = Vec::with_capacity(self.seats[seat.index()].hand.len());
        for &t in &self.seats[seat.index()].hand {
            if t.kind() == kind && quad.len() < 4 {
                quad.push(t);
            } else {
                remaining.push(t);
            }
        }
        if quad.len() != 4 {
            return Err(DuelError::IllegalAction);
        }
        quad.sort();
        for &t in &quad {
            self.inventory
                .move_tile(t, TileZone::Hand(seat), TileZone::Meld(seat))?;
        }
        let meld = PublicMeld {
            meld_type: MeldType::Ankan,
            tiles: quad,
            called_tile: None,
            from_seat: None,
        };
        let st = &mut self.seats[seat.index()];
        st.hand = remaining;
        st.melds.push(meld.clone());
        st.just_drawn = None;
        public_events.push(PublicEvent::MeldDeclared { seat, meld });

        self.record_kan_opened(seat);
        // Flush any prior deferred kan dora on chained kan now that Chankan passed.
        self.flush_pending_kan_dora(public_events);
        // Tenhou timing: Ankan reveals kan dora immediately before rinshan draw!
        self.reveal_one_kan_dora_immediately(public_events);
        self.draw_rinshan(seat)
    }

    fn complete_kakan(
        &mut self,
        seat: DuelSeat,
        tile: Tile136,
        public_events: &mut Vec<PublicEvent>,
    ) -> Result<(), DuelError> {
        self.any_call_or_kan = true;
        self.seats[0].ippatsu = false;
        self.seats[1].ippatsu = false;

        let idx = seat.index();
        let pos = self.seats[idx]
            .hand
            .iter()
            .position(|&t| t == tile)
            .ok_or(DuelError::IllegalAction)?;
        self.seats[idx].hand.remove(pos);
        self.inventory
            .move_tile(tile, TileZone::Hand(seat), TileZone::Meld(seat))?;

        let pon = self.seats[idx]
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
        let updated_meld = pon.clone();
        self.seats[idx].just_drawn = None;
        public_events.push(PublicEvent::MeldDeclared {
            seat,
            meld: updated_meld,
        });

        self.record_kan_opened(seat);
        // Flush any prior deferred kan dora on chained kan now that Chankan passed.
        self.flush_pending_kan_dora(public_events);
        self.pending_kan_dora += 1;
        self.draw_rinshan(seat)
    }

    fn record_kan_opened(&mut self, seat: DuelSeat) {
        self.kans_by_seat[seat.index()] += 1;
        if self.total_kans() == 4 && self.kans_by_seat[0] > 0 && self.kans_by_seat[1] > 0 {
            self.pending_suukaikan = true;
        }
    }

    pub fn verify_inventory(&self) -> Result<(), DuelError> {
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

    fn projected_public_view(&self, finished_match: bool, viewer: Option<DuelSeat>) -> PublicView {
        let mask_unannounced = !finished_match
            && !self.is_finished()
            && self.unannounced_post_discard_draw.is_some()
            && viewer != self.unannounced_post_discard_draw;
        let make_seat = |seat: DuelSeat| {
            let st = &self.seats[seat.index()];
            let mut hand_count = st.hand.len() as u8;
            let mut score = self.scores[seat.index()];
            let mut riichi = st.riichi;
            if mask_unannounced {
                if self.unannounced_post_discard_draw == Some(seat) {
                    hand_count = hand_count.saturating_sub(1);
                }
                if self.unannounced_riichi_accepted == Some(seat) {
                    riichi = false;
                    score += self.rules.riichi_deposit;
                }
            }
            PublicSeatState {
                seat,
                score,
                seat_wind: Some(self.seat_wind(seat)),
                hand_count,
                riichi,
                river: st.river.clone(),
                melds: st.melds.clone(),
                hand_locked: false,
                spare_pool_count: 0,
            }
        };
        let dead_len = self.rinshan_wall.len()
            + self.omote_dora_pool.len()
            + self.ura_dora_pool.len()
            + self.dead_replacements.len();
        let mut live_wall_remaining = self.live_wall.len() as u8;
        let mut kyotaku = self.kyotaku;
        if mask_unannounced {
            live_wall_remaining = live_wall_remaining.saturating_add(1);
            if self.unannounced_riichi_accepted.is_some() {
                kyotaku = kyotaku.saturating_sub(1);
            }
        }
        let mut dora_indicators = self.dora_indicators();
        if mask_unannounced && self.unannounced_kan_dora_count > 0 {
            let keep = dora_indicators
                .len()
                .saturating_sub(self.unannounced_kan_dora_count);
            dora_indicators.truncate(keep);
        }
        PublicView {
            preset_id: self.rules.preset_id.clone(),
            hand_index: self.hand_index,
            dealer: self.dealer,
            honba: self.honba,
            kyotaku,
            seats: [make_seat(DuelSeat::Seat0), make_seat(DuelSeat::Seat1)],
            finished: finished_match,
            mode: ModePublicView::Riichi {
                round_wind: self.round_wind,
                hand_number: self.hand_number,
                live_wall_remaining,
                dead_wall_remaining: dead_len as u8,
                sealed_wall_count: self.sealed_wall.len() as u8,
                dora_indicators,
                kan_count: self.total_kans(),
                pending_ankan: match self.phase {
                    RiichiPhase::WaitChankan {
                        kan_seat,
                        kind,
                        is_ankan: true,
                        ..
                    } => Some(AnkanDeclaration {
                        seat: kan_seat,
                        kind,
                    }),
                    _ => None,
                },
            },
        }
    }

    pub fn public_view(&self, finished_match: bool) -> PublicView {
        self.projected_public_view(finished_match, None)
    }

    pub fn seat_view(&self, seat: DuelSeat, finished_match: bool) -> SeatView {
        let st = &self.seats[seat.index()];
        let mut own_hand = st.hand.clone();
        own_hand.sort();
        SeatView {
            seat,
            public: self.projected_public_view(finished_match, Some(seat)),
            private: ModeSeatPrivateView::Riichi {
                own_hand,
                just_drawn: st.just_drawn,
                doujun_furiten: st.doujun_furiten,
                riichi_furiten: st.riichi_furiten,
            },
        }
    }
}
