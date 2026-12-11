"""Experimental GPU-resident closed-hand (`menzen`) MahJax sandbox (`GpuMahjaxEnv`).

> **Scope Warning — Experimental Closed-Hand Sandbox (Not an Official Referee)**:
> `GpuMahjaxEnv` is an ultra-high-throughput GPU research sandbox restricted to **closed-hand
> (`menzen`) 4P play** (`38` discrete actions — **no Chi/Pon/Kan open calls** — and simplified
> closed-hand yaku/fu point estimation). Do **not** use `GpuMahjaxEnv` for official tournament
> adjudication, replay validation, or full-rule match evaluation; use `RiichiEnv`, `VecEnv`,
> or `ArenaGame` for exact Riichi Mahjong rules and scoring.
> (Note: `GpuHandEvaluator` and `bakkai_arena.cache.decode_compact_v4_cuda` *are* bit-exact.)

Action space (`38` discrete actions):
  - `0..33`: Discard tile type `0..33`
  - `34`: Declare Riichi (followed on the same seat's next step by a tenpai discard)
  - `35`: Tsumo win
  - `36`: Ron win (during response window)
  - `37`: Pass (during response window)
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from ..rules import GameRule, preset_rule
from .evaluator import GpuHandEvaluator, NOT_IN_HAND_SHANTEN, _require_torch

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

GPU_ACTION_SPACE = 38
ACT_RIICHI = 34
ACT_TSUMO = 35
ACT_RON = 36
ACT_PASS = 37


@dataclass(frozen=True)
class GpuObservation:
    """VRAM-resident observation views for all `B` vectorized tables.

    On an auto-reset step, `done` flags ended games and `terminal_scores[done]`
    holds their final scores. The other fields already describe the new games.
    """

    active_seat: torch.Tensor       # [B] int64 (seat currently acting)
    phase: torch.Tensor             # [B] uint8 (0=WaitAct, 1=WaitResponse)
    hand_counts: torch.Tensor       # [B, 34] uint8 (active seat's concealed hand)
    shanten: torch.Tensor           # [B] int8 (active seat's exact shanten)
    scores: torch.Tensor            # [B, 4] int32
    riichi: torch.Tensor            # [B, 4] bool
    rivers: torch.Tensor            # [B, 4, 34] uint8 (discard counts per seat)
    dora_indicator: torch.Tensor    # [B] int64 (0..33 tile kind)
    wall_remaining: torch.Tensor    # [B] int32 (0..70)
    legal_mask: torch.Tensor        # [B, 38] bool
    done: torch.Tensor              # [B] bool
    terminal_scores: torch.Tensor | None = None  # [B, 4] int32 when auto-reset ran


class GpuMahjaxEnv:
    """Experimental closed-hand (`menzen`) GPU vectorized sandbox (38 actions, no open calls, approximate scoring).

    For authoritative full-rule simulation & adjudication, use `VecEnv`, `RiichiEnv`, or `ArenaGame`.
    """

    IS_OFFICIAL_REFEREE: bool = False
    SUPPORTS_OPEN_MELDS: bool = False

    def __init__(
        self,
        num_envs: int,
        *,
        device: str | Any | None = None,
        rule: GameRule | str | None = None,
        auto_reset: bool = False,
    ) -> None:
        _require_torch()
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.num_envs = int(num_envs)
        self.rule = preset_rule(rule) if isinstance(rule, str) else (rule or GameRule.default_tenhou())
        self.auto_reset = bool(auto_reset)
        self.evaluator = GpuHandEvaluator(device=self.device)
        self.device = self.evaluator.device

        b = self.num_envs
        self.walls = torch.zeros((b, 136), dtype=torch.uint8, device=self.device)
        self.wall_ptr = torch.zeros((b,), dtype=torch.int64, device=self.device)
        self.hands = torch.zeros((b, 4, 34), dtype=torch.uint8, device=self.device)
        self.hands_aka = torch.zeros((b, 4, 3), dtype=torch.uint8, device=self.device)
        self.rivers = torch.zeros((b, 4, 34), dtype=torch.uint8, device=self.device)
        self.discards_seq = torch.full((b, 4, 24), -1, dtype=torch.int8, device=self.device)
        self.discard_cnt = torch.zeros((b, 4), dtype=torch.int64, device=self.device)
        self.scores = torch.zeros((b, 4), dtype=torch.int32, device=self.device)
        self.riichi = torch.zeros((b, 4), dtype=torch.bool, device=self.device)
        self.riichi_stage = torch.zeros((b, 4), dtype=torch.bool, device=self.device)
        self.pending_riichi_seat = torch.full((b,), -1, dtype=torch.int64, device=self.device)
        self.pending_ron_mask = torch.zeros((b, 4), dtype=torch.bool, device=self.device)
        self.riichi_sticks = torch.zeros((b,), dtype=torch.int32, device=self.device)
        self.turn_seat = torch.zeros((b,), dtype=torch.int64, device=self.device)
        self.active_seat = torch.zeros((b,), dtype=torch.int64, device=self.device)
        self.phase = torch.zeros((b,), dtype=torch.uint8, device=self.device)
        self.drawn_kind = torch.full((b,), -1, dtype=torch.int64, device=self.device)
        self.last_discard_kind = torch.full((b,), -1, dtype=torch.int64, device=self.device)
        self.dora_indicator = torch.zeros((b,), dtype=torch.int64, device=self.device)
        self.done = torch.zeros((b,), dtype=torch.bool, device=self.device)

        self._env_idx = torch.arange(b, dtype=torch.long, device=self.device)
        self._seat_bits = torch.tensor([1, 2, 4, 8], device=self.device)
        self._tenpai_pool: int | None = None
        self._tile34_grid = torch.arange(34, dtype=torch.long, device=self.device).unsqueeze(0)
        self._dora_next = torch.tensor(
            [
                1, 2, 3, 4, 5, 6, 7, 8, 0,
                10, 11, 12, 13, 14, 15, 16, 17, 9,
                19, 20, 21, 22, 23, 24, 25, 26, 18,
                28, 29, 30, 27, 32, 33, 31,
            ],
            dtype=torch.long,
            device=self.device,
        )

    def _is_aka_tid(self, tids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kind = tids // 4
        copy = tids % 4
        m_aka = (kind == 4) & (copy < int(self.rule.aka_man))
        p_aka = (kind == 13) & (copy < int(self.rule.aka_pin))
        s_aka = (kind == 22) & (copy < int(self.rule.aka_sou))
        return m_aka, p_aka, s_aka

    def _reset_subset(self, mask: torch.Tensor, generator: torch.Generator | None = None) -> None:
        idx = torch.nonzero(mask, as_tuple=True)[0]
        m = idx.numel()
        if m == 0:
            return
        noise = torch.rand((m, 136), device=self.device, generator=generator)
        perm = torch.argsort(noise, dim=1).to(torch.uint8)  # [M, 136]
        self.walls[idx] = perm

        self.hands[idx] = 0
        self.hands_aka[idx] = 0
        self.rivers[idx] = 0
        self.discards_seq[idx] = -1
        self.discard_cnt[idx] = 0
        self.scores[idx] = int(self.rule.effective_starting_score(4))
        self.riichi[idx] = False
        self.riichi_stage[idx] = False
        self.pending_riichi_seat[idx] = -1
        self.pending_ron_mask[idx] = False
        self.riichi_sticks[idx] = 0
        self.turn_seat[idx] = 0
        self.active_seat[idx] = 0
        self.phase[idx] = 0
        self.last_discard_kind[idx] = -1
        self.done[idx] = False

        # Deal 13 tiles per player (`0..52`) + 14th tile to seat 0 (`52`), dora indicator at `135 - 4 = 131`
        for s in range(4):
            dealt = perm[:, s * 13:(s + 1) * 13].to(torch.long)  # [M, 13]
            kinds = dealt // 4
            hist = torch.zeros((m, 34), dtype=torch.uint8, device=self.device)
            hist.scatter_add_(1, kinds, torch.ones_like(dealt, dtype=torch.uint8))
            self.hands[idx, s] = hist
            ma, pa, sa = self._is_aka_tid(dealt)
            self.hands_aka[idx, s, 0] = ma.sum(dim=1).to(torch.uint8)
            self.hands_aka[idx, s, 1] = pa.sum(dim=1).to(torch.uint8)
            self.hands_aka[idx, s, 2] = sa.sum(dim=1).to(torch.uint8)

        first_draw = perm[:, 52].to(torch.long)
        fk = first_draw // 4
        self.hands[idx, 0, fk] += 1
        ma, pa, sa = self._is_aka_tid(first_draw)
        self.hands_aka[idx, 0, 0] += ma.to(torch.uint8)
        self.hands_aka[idx, 0, 1] += pa.to(torch.uint8)
        self.hands_aka[idx, 0, 2] += sa.to(torch.uint8)

        self.drawn_kind[idx] = fk
        self.wall_ptr[idx] = 53
        self.dora_indicator[idx] = (perm[:, 131].to(torch.long)) // 4

    def reset(self, seed: int | None = None) -> GpuObservation:
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))
        all_mask = torch.ones((self.num_envs,), dtype=torch.bool, device=self.device)
        self._reset_subset(all_mask, generator=gen)
        return self.observe()

    def observe(self) -> GpuObservation:
        b = self.num_envs
        act_s = self.active_seat
        active_hands = self.hands[self._env_idx, act_s]  # [B, 34]
        sh = self.evaluator.batch_shanten(active_hands)  # [B]
        wall_rem = (122 - self.wall_ptr).clamp_min(0).to(torch.int32)

        legal = torch.zeros((b, GPU_ACTION_SPACE), dtype=torch.bool, device=self.device)
        wait_act = (self.phase == 0) & (~self.done)
        wait_resp = (self.phase == 1) & (~self.done)

        if wait_act.any():
            in_riichi = self.riichi[self._env_idx, act_s]
            in_rstage = self.riichi_stage[self._env_idx, act_s]

            # Post-discard shanten for Riichi / riichi_stage filtering
            disc_sh = self.evaluator.batch_discard_shanten(active_hands)  # [B, 34]
            tenpai_disc = disc_sh == 0
            any_tenpai_disc = tenpai_disc.any(dim=1)

            # Normal turn: any tile in hand
            normal_turn = wait_act & (~in_riichi) & (~in_rstage)
            legal[:, :34] |= normal_turn.unsqueeze(1) & (active_hands > 0)

            # Riichi stage: only tenpai-preserving discards
            rstage_turn = wait_act & in_rstage
            legal[:, :34] |= rstage_turn.unsqueeze(1) & tenpai_disc

            # Already riichi: forced tsumogiri of drawn_kind
            riichi_turn = wait_act & in_riichi
            dk_clamped = self.drawn_kind.clamp(0, 33)
            drawn_onehot = self._tile34_grid == dk_clamped.unsqueeze(1)
            legal[:, :34] |= riichi_turn.unsqueeze(1) & drawn_onehot

            # Riichi declaration: closed, not yet riichi, score >= 1000, wall_rem >= 4, has tenpai discard
            act_scores = self.scores[self._env_idx, act_s]
            can_riichi = normal_turn & (act_scores >= 1000) & (wall_rem >= 4) & any_tenpai_disc
            legal[:, ACT_RIICHI] = can_riichi

            # Tsumo win: shanten == -1 (closed 14-tile hand always has at least Menzen Tsumo yaku!)
            legal[:, ACT_TSUMO] = wait_act & (~in_rstage) & (sh == -1)

        if wait_resp.any():
            legal[:, ACT_RON] = wait_resp
            legal[:, ACT_PASS] = wait_resp

        # For done envs (when auto_reset=False), allow ACT_PASS as a safe no-op
        legal[:, ACT_PASS] |= self.done

        return GpuObservation(
            active_seat=act_s.clone(),
            phase=self.phase.clone(),
            hand_counts=active_hands.clone(),
            shanten=sh,
            scores=self.scores.clone(),
            riichi=self.riichi.clone(),
            rivers=self.rivers.clone(),
            dora_indicator=self.dora_indicator.clone(),
            wall_remaining=wall_rem,
            legal_mask=legal,
            done=self.done.clone(),
        )

    def _estimate_closed_win_points(
        self,
        env_rows: torch.Tensor,
        winner_seats: torch.Tensor,
        win_hands_14: torch.Tensor,
        is_tsumo: bool,
    ) -> torch.Tensor:
        """Fast closed-hand GPU scoring (riichi + tsumo + tanyao + yakuhai + dora + aka, with kiriage option)."""
        dora_tile = self._dora_next[self.dora_indicator[env_rows]]
        dora_cnt = win_hands_14.gather(1, dora_tile.unsqueeze(1)).squeeze(1).to(torch.int32)
        aka_cnt = self.hands_aka[env_rows, winner_seats].sum(dim=-1, dtype=torch.int32)
        riichi_han = self.riichi[env_rows, winner_seats].to(torch.int32)
        tsumo_han = 1 if is_tsumo else 0

        # Tanyao: zero terminals/honors
        yaochu_sum = win_hands_14[:, self.evaluator._yaochu].sum(dim=-1)
        tanyao_han = (yaochu_sum == 0).to(torch.int32)
        dragon_han = (win_hands_14[:, 31:34] >= 3).sum(dim=-1, dtype=torch.int32)

        han = (riichi_han + tsumo_han + tanyao_han + dragon_han + dora_cnt + aka_cnt).clamp(1, 13)
        if not self.rule.kazoe_yakuman:
            han = han.clamp_max(12)

        # Standard 30/40 fu closed base points
        fu = 30 if is_tsumo else 40
        base = torch.empty_like(han)
        low_mask = han <= 4
        bp_low = fu * (1 << (han.clamp(1, 4) + 2))
        if self.rule.kiriage_mangan:
            bp_low = torch.where((han == 4) & (fu == 30), torch.full_like(bp_low, 2000), bp_low)
        bp_low = bp_low.clamp_max(2000)

        bp_high = torch.where(
            han == 5,
            2000,
            torch.where(
                han <= 7,
                3000,
                torch.where(han <= 10, 4000, torch.where(han <= 12, 6000, 8000)),
            ),
        )
        base = torch.where(low_mask, bp_low, bp_high)
        is_oya = winner_seats == 0
        mult = torch.where(is_oya, 6, 4)
        return ((base * mult + 99) // 100) * 100

    def step(self, actions: torch.Tensor | list[int]) -> GpuObservation:
        act = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        if act.shape != (self.num_envs,):
            raise ValueError(f"expected actions shape ({self.num_envs},), got {tuple(act.shape)}")

        live = ~self.done
        wait_act = live & (self.phase == 0)
        wait_resp = live & (self.phase == 1)

        # 1. Handle Riichi declaration (`ACT_RIICHI`): transition same seat into `riichi_stage = True`
        do_riichi = wait_act & (act == ACT_RIICHI)
        if do_riichi.any():
            r_idx = torch.nonzero(do_riichi, as_tuple=True)[0]
            r_seat = self.active_seat[r_idx]
            r_hands = self.hands[r_idx, r_seat]
            any_tenpai_disc = (self.evaluator.batch_discard_shanten(r_hands) == 0).any(dim=1)
            wall_rem_r = (122 - self.wall_ptr[r_idx]).clamp_min(0)
            valid_r = (
                (~self.riichi[r_idx, r_seat])
                & (~self.riichi_stage[r_idx, r_seat])
                & (self.scores[r_idx, r_seat] >= 1000)
                & (wall_rem_r >= 4)
                & any_tenpai_disc
            )
            if valid_r.any():
                self.riichi_stage[r_idx[valid_r], r_seat[valid_r]] = True

        # 2. Handle Tsumo win (`ACT_TSUMO`)
        do_tsumo = wait_act & (act == ACT_TSUMO)
        if do_tsumo.any():
            t_idx = torch.nonzero(do_tsumo, as_tuple=True)[0]
            w_seat = self.active_seat[t_idx]
            w_hands = self.hands[t_idx, w_seat]
            valid_t = (~self.riichi_stage[t_idx, w_seat]) & (self.evaluator.batch_shanten(w_hands) == -1)
            if valid_t.any():
                t_idx = t_idx[valid_t]
                w_seat = w_seat[valid_t]
                w_hands = w_hands[valid_t]
                pts = self._estimate_closed_win_points(t_idx, w_seat, w_hands, is_tsumo=True)
                is_oya_win = w_seat == 0
                oya_share = (((pts + 2) // 3 + 99) // 100) * 100
                ko_from_oya = (((pts + 1) // 2 + 99) // 100) * 100
                ko_from_ko = (((pts + 3) // 4 + 99) // 100) * 100
                total_gain = torch.where(is_oya_win, oya_share * 3, ko_from_oya + ko_from_ko * 2)
                for s in range(4):
                    is_w = w_seat == s
                    pay = ko_from_oya if s == 0 else torch.where(is_oya_win, oya_share, ko_from_ko)
                    self.scores[t_idx, s] += torch.where(
                        is_w,
                        total_gain + self.riichi_sticks[t_idx] * 1000,
                        -pay,
                    )
                self.riichi_sticks[t_idx] = 0
                self.pending_riichi_seat[t_idx] = -1
                self.pending_ron_mask[t_idx] = False
                self.done[t_idx] = True

        # 3. Handle Ron response (`WaitResponse`: `ACT_RON` vs `ACT_PASS`)
        if wait_resp.any():
            resp_ron = wait_resp & (act == ACT_RON)
            if resp_ron.any():
                r_idx = torch.nonzero(resp_ron, as_tuple=True)[0]
                w_seat = self.active_seat[r_idx]
                loser = self.turn_seat[r_idx]
                win_k = self.last_discard_kind[r_idx].clamp(0, 33)
                w_hands = self.hands[r_idx, w_seat].clone()
                w_hands[torch.arange(r_idx.numel(), device=self.device), win_k] += 1
                pts = self._estimate_closed_win_points(r_idx, w_seat, w_hands, is_tsumo=False)
                self.scores[r_idx, w_seat] += pts + self.riichi_sticks[r_idx] * 1000
                self.scores[r_idx, loser] -= pts
                self.riichi_sticks[r_idx] = 0
                self.pending_riichi_seat[r_idx] = -1
                self.pending_ron_mask[r_idx] = False
                self.done[r_idx] = True

            resp_pass = wait_resp & (act == ACT_PASS)
            if resp_pass.any():
                p_idx = torch.nonzero(resp_pass, as_tuple=True)[0]
                cur_s = self.active_seat[p_idx]
                self.pending_ron_mask[p_idx, cur_s] = False
                next_ron = torch.full((p_idx.numel(),), -1, dtype=torch.long, device=self.device)
                p_turn = self.turn_seat[p_idx]
                for rel in (1, 2, 3):
                    cand_s = (p_turn + rel) % 4
                    elig = self.pending_ron_mask[p_idx, cand_s]
                    next_ron = torch.where((next_ron < 0) & elig, cand_s, next_ron)
                has_more = next_ron >= 0
                if has_more.any():
                    self.active_seat[p_idx[has_more]] = next_ron[has_more]
                if (~has_more).any():
                    done_resp = p_idx[~has_more]
                    self._finalize_pending_riichi(done_resp)
                    self._advance_to_next_draw(done_resp)

        # 4. Handle Discards (`0..33`)
        do_disc = wait_act & (act >= 0) & (act < 34)
        if do_disc.any():
            d_idx = torch.nonzero(do_disc, as_tuple=True)[0]
            d_seat = self.active_seat[d_idx]
            d_kind = act[d_idx]
            valid_disc = self.hands[d_idx, d_seat, d_kind] > 0
            in_riichi = self.riichi[d_idx, d_seat]
            has_drawn = self.drawn_kind[d_idx] >= 0
            valid_disc = valid_disc & (~(in_riichi & has_drawn) | (d_kind == self.drawn_kind[d_idx]))
            in_rstage = self.riichi_stage[d_idx, d_seat]
            if in_rstage.any():
                rs_pos = torch.nonzero(in_rstage, as_tuple=True)[0]
                rs_hands = self.hands[d_idx[rs_pos], d_seat[rs_pos]]
                rs_disc_sh = self.evaluator.batch_discard_shanten(rs_hands)
                rs_ok = rs_disc_sh[torch.arange(rs_pos.numel(), device=self.device), d_kind[rs_pos]] == 0
                valid_disc[rs_pos] &= rs_ok
            if not valid_disc.all():
                d_idx = d_idx[valid_disc]
                d_seat = d_seat[valid_disc]
                d_kind = d_kind[valid_disc]
        else:
            d_idx = torch.empty((0,), dtype=torch.long, device=self.device)
            d_seat = d_idx
            d_kind = d_idx

        if d_idx.numel() > 0:
            m_arange = torch.arange(d_idx.numel(), device=self.device)

            self.hands[d_idx, d_seat, d_kind] -= 1
            # Keep red-five counts bounded by remaining 5m/5p/5s counts in hand
            fives_rem = self.hands[d_idx, d_seat][:, [4, 13, 22]]
            self.hands_aka[d_idx, d_seat] = torch.minimum(self.hands_aka[d_idx, d_seat], fives_rem)
            self.rivers[d_idx, d_seat, d_kind] += 1
            dc = self.discard_cnt[d_idx, d_seat].clamp_max(23)
            self.discards_seq[d_idx, d_seat, dc] = d_kind.to(torch.int8)
            self.discard_cnt[d_idx, d_seat] += 1
            self.last_discard_kind[d_idx] = d_kind

            # Defer riichi commitment & 1,000-pt stick deposit until Ron adjudication passes.
            was_stage = self.riichi_stage[d_idx, d_seat]
            if was_stage.any():
                st_rows = d_idx[was_stage]
                st_seats = d_seat[was_stage]
                self.riichi_stage[st_rows, st_seats] = False
                self.pending_riichi_seat[st_rows] = st_seats

            # Check if any opponent can Ron on `d_kind` (riichi + non-furiten wait on `d_kind`, or tanyao/yakuhai wait)
            self.pending_ron_mask[d_idx] = False
            ron_seat = torch.full((d_idx.numel(),), -1, dtype=torch.long, device=self.device)
            for rel in (1, 2, 3):
                opp_s = (d_seat + rel) % 4
                opp_hands = self.hands[d_idx, opp_s]
                waits = self.evaluator.batch_wait_mask(opp_hands)  # [M, 34]
                waits_on_disc = waits[m_arange, d_kind]
                # Furiten check: none of the opponent's waits may appear in opponent's river
                opp_riv = self.rivers[d_idx, opp_s] > 0
                is_furiten = (waits & opp_riv).any(dim=1)
                # Yaku check: riichi declared OR tanyao
                plus_hand = opp_hands.clone()
                plus_hand[m_arange, d_kind] += 1
                has_tanyao = plus_hand[:, self.evaluator._yaochu].sum(dim=1) == 0
                has_dragon = (plus_hand[:, 31:34] >= 3).any(dim=1)
                has_yaku = self.riichi[d_idx, opp_s] | has_tanyao | has_dragon
                can_ron = waits_on_disc & (~is_furiten) & has_yaku
                self.pending_ron_mask[d_idx, opp_s] = can_ron
                ron_seat = torch.where((ron_seat < 0) & can_ron, opp_s, ron_seat)

            has_ronner = ron_seat >= 0
            if has_ronner.any():
                r_sub = d_idx[has_ronner]
                self.phase[r_sub] = 1
                self.active_seat[r_sub] = ron_seat[has_ronner]
            if (~has_ronner).any():
                no_r_sub = d_idx[~has_ronner]
                self._finalize_pending_riichi(no_r_sub)
                self._advance_to_next_draw(no_r_sub)

        if self.auto_reset and self.done.any():
            ended = self.done.clone()
            terminal_scores = self.scores.clone()
            self._reset_subset(ended)
            return replace(self.observe(), done=ended, terminal_scores=terminal_scores)

        return self.observe()

    def _finalize_pending_riichi(self, env_rows: torch.Tensor) -> None:
        if env_rows.numel() == 0:
            return
        pr_seat = self.pending_riichi_seat[env_rows]
        has_pr = pr_seat >= 0
        if has_pr.any():
            rows = env_rows[has_pr]
            seats = pr_seat[has_pr]
            self.riichi[rows, seats] = True
            self.scores[rows, seats] -= 1000
            self.riichi_sticks[rows] += 1
            self.pending_riichi_seat[rows] = -1

    def _advance_to_next_draw(self, env_rows: torch.Tensor) -> None:
        if env_rows.numel() == 0:
            return
        exhausted = self.wall_ptr[env_rows] >= 122
        if exhausted.any():
            ex_rows = env_rows[exhausted]
            # Exhaustive draw tenpai settlement (`effective_tenpai_pool(4)`)
            flat_hands = self.hands[ex_rows].reshape(-1, 34)
            tp = (self.evaluator.batch_shanten(flat_hands) == 0).reshape(-1, 4)
            pool = int(self.rule.effective_tenpai_pool(4))
            if pool != self._tenpai_pool:
                self._tenpai_table = torch.tensor(
                    self.rule._tenpai_deltas_4p(), dtype=torch.int32, device=self.device
                )
                self._tenpai_pool = pool
            self.scores[ex_rows] += self._tenpai_table[(tp * self._seat_bits).sum(dim=1)]
            self.done[ex_rows] = True

        cont = env_rows[~exhausted]
        if cont.numel() > 0:
            next_s = (self.turn_seat[cont] + 1) % 4
            ptr = self.wall_ptr[cont]
            tid = self.walls[cont, ptr].to(torch.long)
            tk = tid // 4
            self.wall_ptr[cont] = ptr + 1
            self.turn_seat[cont] = next_s
            self.active_seat[cont] = next_s
            self.phase[cont] = 0
            self.drawn_kind[cont] = tk
            self.hands[cont, next_s, tk] += 1
            ma, pa, sa = self._is_aka_tid(tid)
            self.hands_aka[cont, next_s, 0] += ma.to(torch.uint8)
            self.hands_aka[cont, next_s, 1] += pa.to(torch.uint8)
            self.hands_aka[cont, next_s, 2] += sa.to(torch.uint8)


__all__ = [
    "ACT_PASS",
    "ACT_RIICHI",
    "ACT_RON",
    "ACT_TSUMO",
    "GPU_ACTION_SPACE",
    "GpuMahjaxEnv",
    "GpuObservation",
]
