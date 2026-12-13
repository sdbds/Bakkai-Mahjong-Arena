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
import numpy as np

from ..rules import GameRule, preset_rule
from .evaluator import (
    GpuHandEvaluator,
    NOT_IN_HAND_SHANTEN,
    _HAS_CUPY,
    _ptr,
    _require_torch,
    cp,
)

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

GPU_ACTION_SPACE = 38
ACT_RIICHI = 34
ACT_TSUMO = 35
ACT_RON = 36
ACT_PASS = 37


_CUDA_ENV_SRC = r"""
extern "C" {

__global__ void mahjax_env_legal_kernel(
    const unsigned char* __restrict__ active_hands,   // [B, 34]
    const signed char* __restrict__ sh,               // [B]
    const signed char* __restrict__ disc_sh,          // [B, 34]
    const long long* __restrict__ active_seat,        // [B]
    const unsigned char* __restrict__ phase,          // [B]
    const unsigned char* __restrict__ done,           // [B]
    const unsigned char* __restrict__ riichi,         // [B, 4]
    const unsigned char* __restrict__ riichi_stage,   // [B, 4]
    const int* __restrict__ scores,                   // [B, 4]
    const long long* __restrict__ wall_ptr,           // [B]
    const long long* __restrict__ drawn_kind,         // [B]
    int B,
    int* __restrict__ out_wall_rem,                   // [B]
    unsigned char* __restrict__ out_legal             // [B, 38]
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    int wrem = (int)(122LL - wall_ptr[b]);
    if (wrem < 0) wrem = 0;
    out_wall_rem[b] = wrem;

    bool is_done = (done[b] != 0);
    unsigned char ph = phase[b];
    bool wait_act = (!is_done) && (ph == 0);
    bool wait_resp = (!is_done) && (ph == 1);

    unsigned char* leg = out_legal + (size_t)b * 38;
    if (!wait_act) {
        #pragma unroll
        for (int k = 0; k < 36; ++k) leg[k] = 0;
        leg[36] = wait_resp ? 1 : 0;
        leg[37] = (wait_resp || is_done) ? 1 : 0;
        return;
    }

    int s = (int)active_seat[b];
    size_t bs = (size_t)b * 4 + (size_t)s;
    bool in_r = (riichi[bs] != 0);
    bool in_rs = (riichi_stage[bs] != 0);
    bool normal = (!in_r) && (!in_rs);
    int dk = (int)drawn_kind[b];
    if (dk < 0) dk = 0;
    if (dk > 33) dk = 33;

    const unsigned char* ah = active_hands + (size_t)b * 34;
    const signed char* ds = disc_sh + (size_t)b * 34;
    bool any_tp = false;
    #pragma unroll
    for (int k = 0; k < 34; ++k) {
        bool is_tp = (ds[k] == 0);
        if (is_tp) any_tp = true;
        unsigned char ok = 0;
        if ((normal && ah[k] > 0) || (in_rs && is_tp) || (in_r && k == dk)) {
            ok = 1;
        }
        leg[k] = ok;
    }
    leg[34] = (normal && scores[bs] >= 1000 && wrem >= 4 && any_tp) ? 1 : 0;
    leg[35] = (!in_rs && sh[b] == -1) ? 1 : 0;
    leg[36] = 0;
    leg[37] = 0;
}

__global__ void mahjax_env_discard_prep_kernel(
    const long long* __restrict__ act,                // [B]
    const unsigned char* __restrict__ phase,          // [B]
    const unsigned char* __restrict__ done,           // [B]
    const long long* __restrict__ active_seat,        // [B]
    const long long* __restrict__ drawn_kind,         // [B]
    const unsigned char* __restrict__ riichi,         // [B, 4]
    unsigned char* __restrict__ riichi_stage,         // [B, 4]
    long long* __restrict__ pending_riichi_seat,      // [B]
    unsigned char* __restrict__ hands,                // [B, 4, 34]
    unsigned char* __restrict__ hands_aka,            // [B, 4, 3]
    unsigned char* __restrict__ rivers,               // [B, 4, 34]
    signed char* __restrict__ discards_seq,           // [B, 4, 24]
    long long* __restrict__ discard_cnt,              // [B, 4]
    long long* __restrict__ last_discard_kind,        // [B]
    const unsigned char* __restrict__ rstage_ok_ptr,  // [B] or nullptr
    int B,
    unsigned char* __restrict__ out_valid_disc,       // [B]
    unsigned char* __restrict__ out_opp_hands_3b      // [3, B, 34]
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    long long a = act[b];
    int s = (int)active_seat[b];
    size_t bs = (size_t)b * 4 + (size_t)s;
    bool vd = (done[b] == 0) && (phase[b] == 0) && (a >= 0) && (a < 34);
    int dk = vd ? (int)a : 0;
    unsigned char* my_h = hands + bs * 34;

    if (vd) {
        if (my_h[dk] == 0) vd = false;
        if (riichi[bs] != 0 && drawn_kind[b] >= 0 && dk != (int)drawn_kind[b]) vd = false;
        if (riichi_stage[bs] != 0 && (rstage_ok_ptr == nullptr || rstage_ok_ptr[b] == 0)) vd = false;
    }

    out_valid_disc[b] = vd ? 1 : 0;
    if (vd) {
        my_h[dk] -= 1;
        unsigned char* aka = hands_aka + bs * 3;
        if (aka[0] > my_h[4]) aka[0] = my_h[4];
        if (aka[1] > my_h[13]) aka[1] = my_h[13];
        if (aka[2] > my_h[22]) aka[2] = my_h[22];
        rivers[bs * 34 + dk] += 1;
        long long dc = discard_cnt[bs];
        int dc_c = dc > 23 ? 23 : (int)dc;
        discards_seq[bs * 24 + dc_c] = (signed char)dk;
        discard_cnt[bs] = dc + 1;
        last_discard_kind[b] = (long long)dk;
        if (riichi_stage[bs] != 0) {
            riichi_stage[bs] = 0;
            pending_riichi_seat[b] = (long long)s;
        }
    }

    for (int rel = 0; rel < 3; ++rel) {
        int os = (s + rel + 1) & 3;
        const unsigned char* src = hands + ((size_t)b * 4 + (size_t)os) * 34;
        unsigned char* dst = out_opp_hands_3b + ((size_t)rel * (size_t)B + (size_t)b) * 34;
        if (vd) {
            #pragma unroll
            for (int k = 0; k < 34; ++k) dst[k] = src[k];
        } else {
            #pragma unroll
            for (int k = 0; k < 34; ++k) dst[k] = 0;
        }
    }
}

__global__ void mahjax_env_ron_and_advance_kernel(
    const unsigned char* __restrict__ valid_disc,     // [B]
    const unsigned char* __restrict__ pass_done,      // [B] or nullptr
    const long long* __restrict__ act,                // [B]
    const unsigned char* __restrict__ waits_3b,       // [3, B, 34]
    unsigned char* __restrict__ hands,                // [B, 4, 34]
    unsigned char* __restrict__ hands_aka,            // [B, 4, 3]
    const unsigned char* __restrict__ rivers,         // [B, 4, 34]
    unsigned char* __restrict__ riichi,               // [B, 4]
    int* __restrict__ scores,                         // [B, 4]
    int* __restrict__ riichi_sticks,                  // [B]
    long long* __restrict__ pending_riichi_seat,      // [B]
    unsigned char* __restrict__ pending_ron_mask,     // [B, 4]
    const unsigned char* __restrict__ walls,          // [B, 136]
    long long* __restrict__ wall_ptr,                 // [B]
    long long* __restrict__ turn_seat,                // [B]
    long long* __restrict__ active_seat,              // [B]
    unsigned char* __restrict__ phase,                // [B]
    long long* __restrict__ drawn_kind,               // [B]
    const unsigned char* __restrict__ done,           // [B]
    int aka_m,
    int aka_p,
    int aka_s,
    int B,
    unsigned char* __restrict__ out_exhausted,        // [B]
    int* __restrict__ out_flags                       // [2]: [0]=any_exhausted, [1]=any_done
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    bool vd = (valid_disc[b] != 0);
    bool adv = (pass_done != nullptr && pass_done[b] != 0);

    if (vd) {
        int s = (int)active_seat[b];
        int dk = (int)act[b];
        unsigned char* prm = pending_ron_mask + (size_t)b * 4;
        prm[0] = 0; prm[1] = 0; prm[2] = 0; prm[3] = 0;
        int ron_seat = -1;
        bool disc_not_yaochu = (dk != 0 && dk != 8 && dk != 9 && dk != 17 && dk != 18 && dk < 26);

        for (int rel = 0; rel < 3; ++rel) {
            int os = (s + rel + 1) & 3;
            const unsigned char* wm = waits_3b + ((size_t)rel * (size_t)B + (size_t)b) * 34;
            bool can_ron = false;
            if (wm[dk] != 0) {
                size_t bos = (size_t)b * 4 + (size_t)os;
                const unsigned char* riv = rivers + bos * 34;
                bool furiten = false;
                for (int k = 0; k < 34; ++k) {
                    if (wm[k] != 0 && riv[k] > 0) { furiten = true; break; }
                }
                if (!furiten) {
                    bool yaku = (riichi[bos] != 0);
                    if (!yaku) {
                        const unsigned char* oh = hands + bos * 34;
                        if (disc_not_yaochu) {
                            int ys = (int)oh[0] + (int)oh[8] + (int)oh[9] + (int)oh[17]
                                   + (int)oh[18] + (int)oh[26] + (int)oh[27] + (int)oh[28]
                                   + (int)oh[29] + (int)oh[30] + (int)oh[31] + (int)oh[32] + (int)oh[33];
                            if (ys == 0) yaku = true;
                        }
                        if (!yaku) {
                            for (int d = 31; d < 34; ++d) {
                                if ((int)oh[d] + (dk == d ? 1 : 0) >= 3) { yaku = true; break; }
                            }
                        }
                    }
                    if (yaku) can_ron = true;
                }
            }
            prm[os] = can_ron ? 1 : 0;
            if (ron_seat < 0 && can_ron) ron_seat = os;
        }

        if (ron_seat >= 0) {
            phase[b] = 1;
            active_seat[b] = (long long)ron_seat;
        } else {
            adv = true;
        }
    }

    unsigned char is_ex = 0;
    if (adv) {
        long long prs = pending_riichi_seat[b];
        if (prs >= 0) {
            size_t bpr = (size_t)b * 4 + (size_t)prs;
            riichi[bpr] = 1;
            scores[bpr] -= 1000;
            riichi_sticks[b] += 1;
            pending_riichi_seat[b] = -1;
        }
        long long ptr = wall_ptr[b];
        if (ptr >= 122) {
            is_ex = 1;
            atomicOr(out_flags + 0, 1);
        } else {
            int ns = ((int)turn_seat[b] + 1) & 3;
            int tid = (int)walls[(size_t)b * 136 + (size_t)ptr];
            int tk = tid >> 2;
            int copy = tid & 3;
            wall_ptr[b] = ptr + 1;
            turn_seat[b] = (long long)ns;
            active_seat[b] = (long long)ns;
            phase[b] = 0;
            drawn_kind[b] = (long long)tk;
            size_t bns = (size_t)b * 4 + (size_t)ns;
            hands[bns * 34 + tk] += 1;
            if (tk == 4 && copy < aka_m) hands_aka[bns * 3 + 0] += 1;
            else if (tk == 13 && copy < aka_p) hands_aka[bns * 3 + 1] += 1;
            else if (tk == 22 && copy < aka_s) hands_aka[bns * 3 + 2] += 1;
        }
    }

    out_exhausted[b] = is_ex;
    if (done[b] != 0 || is_ex != 0) {
        atomicOr(out_flags + 1, 1);
    }
}

} // extern "C"
"""

_COMPILED_ENV_MODULE: Any = None
_COMPILED_ENV_KERNELS: tuple[Any, Any, Any] | None = None


def _get_env_cupy_kernels() -> tuple[Any, Any, Any]:
    global _COMPILED_ENV_MODULE, _COMPILED_ENV_KERNELS
    if _COMPILED_ENV_KERNELS is None:
        _COMPILED_ENV_MODULE = cp.RawModule(code=_CUDA_ENV_SRC, options=("-std=c++14",))
        _COMPILED_ENV_KERNELS = (
            _COMPILED_ENV_MODULE.get_function("mahjax_env_legal_kernel"),
            _COMPILED_ENV_MODULE.get_function("mahjax_env_discard_prep_kernel"),
            _COMPILED_ENV_MODULE.get_function("mahjax_env_ron_and_advance_kernel"),
        )
    return _COMPILED_ENV_KERNELS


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
        self._use_fused_cuda = bool(_HAS_CUPY and self.evaluator.prefer_cupy and self.device.type == "cuda")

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
        self._env_idx_3b = self._env_idx.unsqueeze(0).expand(3, b)
        self._seat_bits = torch.tensor([1, 2, 4, 8], device=self.device)
        self._seat_onehot = torch.eye(4, dtype=torch.bool, device=self.device)
        self._fives_idx = torch.tensor([4, 13, 22], dtype=torch.long, device=self.device)
        self._rel_123 = torch.tensor([1, 2, 3], dtype=torch.long, device=self.device)
        self._dragon_ids = torch.tensor([31, 32, 33], dtype=torch.long, device=self.device)
        is_yaochu_34 = torch.zeros((34,), dtype=torch.bool, device=self.device)
        is_yaochu_34[self.evaluator._yaochu] = True
        self._is_yaochu_34 = is_yaochu_34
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
        # Reusable scratch buffers for fused CUDA step kernels (zero per-step allocation)
        if self._use_fused_cuda:
            self._scratch_valid_disc = torch.empty((b,), dtype=torch.uint8, device=self.device)
            self._scratch_opp_hands_3b = torch.empty((3 * b, 34), dtype=torch.uint8, device=self.device)
            self._scratch_exhausted = torch.empty((b,), dtype=torch.uint8, device=self.device)
            self._scratch_flags = torch.zeros((2,), dtype=torch.int32, device=self.device)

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
        dealt_all = perm[:, :52].to(torch.long).reshape(m, 4, 13)  # [M, 4, 13]
        kinds_all = dealt_all // 4
        hist_all = torch.zeros((m, 4, 34), dtype=torch.uint8, device=self.device)
        hist_all.scatter_add_(2, kinds_all, torch.ones((m, 4, 13), dtype=torch.uint8, device=self.device))
        self.hands[idx] = hist_all
        ma_all, pa_all, sa_all = self._is_aka_tid(dealt_all)
        self.hands_aka[idx, :, 0] = ma_all.sum(dim=2).to(torch.uint8)
        self.hands_aka[idx, :, 1] = pa_all.sum(dim=2).to(torch.uint8)
        self.hands_aka[idx, :, 2] = sa_all.sum(dim=2).to(torch.uint8)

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
        active_hands = self.hands[self._env_idx, act_s]  # [B, 34] (already newly allocated)
        sh = self.evaluator.batch_shanten(active_hands, validate=False)  # [B]
        disc_sh = self.evaluator.batch_discard_shanten(active_hands, validate=False)  # [B, 34]

        if self._use_fused_cuda:
            k_legal, _, _ = _get_env_cupy_kernels()
            wall_rem = torch.empty((b,), dtype=torch.int32, device=self.device)
            legal_u8 = torch.empty((b, GPU_ACTION_SPACE), dtype=torch.uint8, device=self.device)
            block = 256
            grid = (b + block - 1) // block
            self.evaluator._run_cupy_stream(
                k_legal,
                (grid,),
                (block,),
                (
                    _ptr(active_hands),
                    _ptr(sh),
                    _ptr(disc_sh),
                    _ptr(act_s),
                    _ptr(self.phase),
                    _ptr(self.done),
                    _ptr(self.riichi),
                    _ptr(self.riichi_stage),
                    _ptr(self.scores),
                    _ptr(self.wall_ptr),
                    _ptr(self.drawn_kind),
                    np.int32(b),
                    _ptr(wall_rem),
                    _ptr(legal_u8),
                ),
            )
            legal = legal_u8.view(torch.bool)
        else:
            wall_rem = (122 - self.wall_ptr).clamp_min(0).to(torch.int32)
            wait_act = (self.phase == 0) & (~self.done)
            wait_resp = (self.phase == 1) & (~self.done)

            in_riichi = self.riichi[self._env_idx, act_s]
            in_rstage = self.riichi_stage[self._env_idx, act_s]
            tenpai_disc = disc_sh == 0
            any_tenpai_disc = tenpai_disc.any(dim=1)

            normal_turn = wait_act & (~in_riichi) & (~in_rstage)
            rstage_turn = wait_act & in_rstage
            riichi_turn = wait_act & in_riichi

            dk_clamped = self.drawn_kind.clamp(0, 33)
            drawn_onehot = self._tile34_grid == dk_clamped.unsqueeze(1)

            legal = torch.empty((b, GPU_ACTION_SPACE), dtype=torch.bool, device=self.device)
            legal[:, :34] = (
                (normal_turn.unsqueeze(1) & (active_hands > 0))
                | (rstage_turn.unsqueeze(1) & tenpai_disc)
                | (riichi_turn.unsqueeze(1) & drawn_onehot)
            )
            act_scores = self.scores[self._env_idx, act_s]
            legal[:, ACT_RIICHI] = normal_turn & (act_scores >= 1000) & (wall_rem >= 4) & any_tenpai_disc
            legal[:, ACT_TSUMO] = wait_act & (~in_rstage) & (sh == -1)
            legal[:, ACT_RON] = wait_resp
            legal[:, ACT_PASS] = wait_resp | self.done

        return GpuObservation(
            active_seat=act_s.clone(),
            phase=self.phase.clone(),
            hand_counts=active_hands,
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
        low_mask = han <= 4
        bp_low = fu * (1 << (han.clamp(1, 4) + 2))
        if self.rule.kiriage_mangan:
            bp_low = torch.where((han == 4) & (fu == 30), 2000, bp_low)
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

    def _settle_exhausted(self, ex_rows: torch.Tensor) -> None:
        pool = int(self.rule.effective_tenpai_pool(4))
        if pool != self._tenpai_pool:
            self._tenpai_table = torch.tensor(
                self.rule._tenpai_deltas_4p(), dtype=torch.int32, device=self.device
            )
            self._tenpai_pool = pool
        flat_hands = self.hands[ex_rows].reshape(-1, 34)
        tp = (self.evaluator.batch_shanten(flat_hands, validate=False) == 0).reshape(-1, 4)
        self.scores[ex_rows] += self._tenpai_table[(tp * self._seat_bits).sum(dim=1)]
        self.done[ex_rows] = True

    def step(self, actions: torch.Tensor | list[int]) -> GpuObservation:
        act = torch.as_tensor(actions, dtype=torch.long, device=self.device).contiguous()
        b = self.num_envs
        if act.shape != (b,):
            raise ValueError(f"expected actions shape ({b},), got {tuple(act.shape)}")

        env_idx = self._env_idx
        live = ~self.done
        wait_act = live & (self.phase == 0)
        wait_resp = live & (self.phase == 1)
        act_s = self.active_seat
        in_rstage_act = self.riichi_stage[env_idx, act_s]

        # Single packed [4] reduction gates all rare branches (1 tiny transfer instead of 10+ syncs).
        do_riichi = wait_act & (act == ACT_RIICHI)
        do_tsumo = wait_act & (act == ACT_TSUMO)
        do_disc = wait_act & (act >= 0) & (act < 34)
        rstage_disc = do_disc & in_rstage_act
        has_riichi, has_tsumo, has_resp, has_rstage = (
            torch.stack((do_riichi, do_tsumo, wait_resp, rstage_disc), dim=0).any(dim=1).tolist()
        )

        # 1. Rare path: Riichi declaration (`ACT_RIICHI`)
        if has_riichi:
            r_idx = torch.nonzero(do_riichi, as_tuple=True)[0]
            r_seat = act_s[r_idx]
            r_hands = self.hands[r_idx, r_seat]
            any_tenpai_disc = (self.evaluator.batch_discard_shanten(r_hands, validate=False) == 0).any(dim=1)
            wall_rem_r = (122 - self.wall_ptr[r_idx]).clamp_min(0)
            valid_r = (
                (~self.riichi[r_idx, r_seat])
                & (~self.riichi_stage[r_idx, r_seat])
                & (self.scores[r_idx, r_seat] >= 1000)
                & (wall_rem_r >= 4)
                & any_tenpai_disc
            )
            self.riichi_stage[r_idx, r_seat] |= valid_r

        # 2. Rare path: Tsumo win (`ACT_TSUMO`)
        if has_tsumo:
            t_idx = torch.nonzero(do_tsumo, as_tuple=True)[0]
            w_seat = act_s[t_idx]
            w_hands = self.hands[t_idx, w_seat]
            valid_t = (~self.riichi_stage[t_idx, w_seat]) & (
                self.evaluator.batch_shanten(w_hands, validate=False) == -1
            )
            if valid_t.any():
                t_idx = t_idx[valid_t]
                w_seat = w_seat[valid_t]
                w_hands = w_hands[valid_t]
                pts_t = self._estimate_closed_win_points(t_idx, w_seat, w_hands, is_tsumo=True)
                is_oya_win = w_seat == 0
                oya_share = (((pts_t + 2) // 3 + 99) // 100) * 100
                ko_from_oya = (((pts_t + 1) // 2 + 99) // 100) * 100
                ko_from_ko = (((pts_t + 3) // 4 + 99) // 100) * 100
                total_gain = torch.where(is_oya_win, oya_share * 3, ko_from_oya + ko_from_ko * 2)
                m_t = t_idx.numel()
                pay_ko = torch.where(is_oya_win, oya_share, ko_from_ko).unsqueeze(1).expand(m_t, 3)
                pay_all = torch.cat([ko_from_oya.unsqueeze(1), pay_ko], dim=1)
                gain_all = (total_gain + self.riichi_sticks[t_idx] * 1000).unsqueeze(1)
                self.scores[t_idx] += torch.where(self._seat_onehot[w_seat], gain_all, -pay_all)
                self.riichi_sticks[t_idx] = 0
                self.pending_riichi_seat[t_idx] = -1
                self.pending_ron_mask[t_idx] = False
                self.done[t_idx] = True

        # 3. Rare path: Ron response (`WaitResponse`: `ACT_RON` vs `ACT_PASS`)
        pass_done: torch.Tensor | None = None
        if has_resp:
            resp_ron = wait_resp & (act == ACT_RON)
            if resp_ron.any():
                r_idx = torch.nonzero(resp_ron, as_tuple=True)[0]
                w_seat = act_s[r_idx]
                loser = self.turn_seat[r_idx]
                win_k = self.last_discard_kind[r_idx].clamp(0, 33)
                w_hands = self.hands[r_idx, w_seat] + self.evaluator._eye34_u8[win_k]
                pts_r = self._estimate_closed_win_points(r_idx, w_seat, w_hands, is_tsumo=False)
                self.scores[r_idx, w_seat] += pts_r + self.riichi_sticks[r_idx] * 1000
                self.scores[r_idx, loser] -= pts_r
                self.riichi_sticks[r_idx] = 0
                self.pending_riichi_seat[r_idx] = -1
                self.pending_ron_mask[r_idx] = False
                self.done[r_idx] = True

            resp_pass = wait_resp & (act == ACT_PASS)
            if resp_pass.any():
                seat_oh = self._seat_onehot[act_s]
                self.pending_ron_mask &= ~(resp_pass.unsqueeze(1) & seat_oh)
                next_ron = torch.full((b,), -1, dtype=torch.long, device=self.device)
                for rel in (1, 2, 3):
                    cand_s = (self.turn_seat + rel) & 3
                    elig = self.pending_ron_mask[env_idx, cand_s]
                    next_ron = torch.where((next_ron < 0) & elig, cand_s, next_ron)
                pass_more = resp_pass & (next_ron >= 0)
                pass_done = resp_pass & (next_ron < 0)
                self.active_seat = torch.where(pass_more, next_ron, self.active_seat)

        # 4 & 5. Hot path: Discard + batched [3*B, 34] opponent Ron check + next draw
        if self._use_fused_cuda:
            rstage_ok_u8: torch.Tensor | None = None
            if has_rstage:
                rs_idx = torch.nonzero(rstage_disc, as_tuple=True)[0]
                rs_hands = self.hands[rs_idx, act_s[rs_idx]]
                rs_disc_sh = self.evaluator.batch_discard_shanten(rs_hands, validate=False)
                rs_ok = rs_disc_sh[torch.arange(rs_idx.numel(), device=self.device), act[rs_idx]] == 0
                rstage_ok_u8 = torch.zeros((b,), dtype=torch.uint8, device=self.device)
                rstage_ok_u8[rs_idx] = rs_ok.to(torch.uint8)

            _, k_prep, k_ron_adv = _get_env_cupy_kernels()
            block = 256
            grid = (b + block - 1) // block
            self.evaluator._run_cupy_stream(
                k_prep,
                (grid,),
                (block,),
                (
                    _ptr(act),
                    _ptr(self.phase),
                    _ptr(self.done),
                    _ptr(self.active_seat),
                    _ptr(self.drawn_kind),
                    _ptr(self.riichi),
                    _ptr(self.riichi_stage),
                    _ptr(self.pending_riichi_seat),
                    _ptr(self.hands),
                    _ptr(self.hands_aka),
                    _ptr(self.rivers),
                    _ptr(self.discards_seq),
                    _ptr(self.discard_cnt),
                    _ptr(self.last_discard_kind),
                    0 if rstage_ok_u8 is None else _ptr(rstage_ok_u8),
                    np.int32(b),
                    _ptr(self._scratch_valid_disc),
                    _ptr(self._scratch_opp_hands_3b),
                ),
            )
            waits_3b = self.evaluator.batch_wait_mask(self._scratch_opp_hands_3b, validate=False)
            self._scratch_flags.zero_()
            pass_done_u8 = None if pass_done is None else pass_done.contiguous()
            self.evaluator._run_cupy_stream(
                k_ron_adv,
                (grid,),
                (block,),
                (
                    _ptr(self._scratch_valid_disc),
                    0 if pass_done_u8 is None else _ptr(pass_done_u8),
                    _ptr(act),
                    _ptr(waits_3b),
                    _ptr(self.hands),
                    _ptr(self.hands_aka),
                    _ptr(self.rivers),
                    _ptr(self.riichi),
                    _ptr(self.scores),
                    _ptr(self.riichi_sticks),
                    _ptr(self.pending_riichi_seat),
                    _ptr(self.pending_ron_mask),
                    _ptr(self.walls),
                    _ptr(self.wall_ptr),
                    _ptr(self.turn_seat),
                    _ptr(self.active_seat),
                    _ptr(self.phase),
                    _ptr(self.drawn_kind),
                    _ptr(self.done),
                    np.int32(int(self.rule.aka_man)),
                    np.int32(int(self.rule.aka_pin)),
                    np.int32(int(self.rule.aka_sou)),
                    np.int32(b),
                    _ptr(self._scratch_exhausted),
                    _ptr(self._scratch_flags),
                ),
            )
            any_ex, any_done = self._scratch_flags.tolist()
            if any_ex:
                ex_rows = torch.nonzero(self._scratch_exhausted != 0, as_tuple=True)[0]
                self._settle_exhausted(ex_rows)
                any_done = 1
            if self.auto_reset and any_done:
                ended = self.done.clone()
                terminal_scores = self.scores.clone()
                self._reset_subset(ended)
                return replace(self.observe(), done=ended, terminal_scores=terminal_scores)
            return self.observe()

        # Pure-PyTorch fallback (CPU or CUDA without CuPy)
        act_hands = self.hands[env_idx, act_s]
        in_riichi_act = self.riichi[env_idx, act_s]
        d_kind = act.clamp(0, 33)
        has_tile = act_hands[env_idx, d_kind] > 0
        has_drawn = self.drawn_kind >= 0
        riichi_ok = ~(in_riichi_act & has_drawn) | (d_kind == self.drawn_kind)
        valid_disc = do_disc & has_tile & riichi_ok
        if has_rstage:
            rs_idx = torch.nonzero(valid_disc & in_rstage_act, as_tuple=True)[0]
            if rs_idx.numel() > 0:
                rs_hands = self.hands[rs_idx, act_s[rs_idx]]
                rs_disc_sh = self.evaluator.batch_discard_shanten(rs_hands, validate=False)
                rs_ok = rs_disc_sh[torch.arange(rs_idx.numel(), device=self.device), d_kind[rs_idx]] == 0
                valid_disc[rs_idx] &= rs_ok
        vd_u8 = valid_disc.to(torch.uint8)

        self.hands[env_idx, act_s, d_kind] = self.hands[env_idx, act_s, d_kind] - vd_u8
        fives_rem = self.hands[env_idx.unsqueeze(1), act_s.unsqueeze(1), self._fives_idx.unsqueeze(0)]
        cur_aka = self.hands_aka[env_idx, act_s]
        self.hands_aka[env_idx, act_s] = torch.where(valid_disc.unsqueeze(1), torch.minimum(cur_aka, fives_rem), cur_aka)
        self.rivers[env_idx, act_s, d_kind] = self.rivers[env_idx, act_s, d_kind] + vd_u8
        dc = self.discard_cnt[env_idx, act_s].clamp_max(23)
        cur_dseq = self.discards_seq[env_idx, act_s, dc]
        self.discards_seq[env_idx, act_s, dc] = torch.where(valid_disc, d_kind.to(torch.int8), cur_dseq)
        self.discard_cnt[env_idx, act_s] = self.discard_cnt[env_idx, act_s] + valid_disc.to(torch.int64)
        self.last_discard_kind = torch.where(valid_disc, d_kind, self.last_discard_kind)

        if has_rstage:
            was_stage = valid_disc & in_rstage_act
            self.riichi_stage &= ~(was_stage.unsqueeze(1) & self._seat_onehot[act_s])
            self.pending_riichi_seat = torch.where(was_stage, act_s, self.pending_riichi_seat)

        opp_seats = (act_s.unsqueeze(0) + self._rel_123.unsqueeze(1)) & 3
        opp_hands = self.hands[self._env_idx_3b, opp_seats]
        waits_3b = self.evaluator.batch_wait_mask(opp_hands.reshape(3 * b, 34), validate=False).reshape(3, b, 34)
        d_kind_3b = d_kind.unsqueeze(0).expand(3, b)
        waits_on_disc = waits_3b.gather(2, d_kind_3b.unsqueeze(2)).squeeze(2)
        opp_riv = self.rivers[self._env_idx_3b, opp_seats] > 0
        is_furiten = (waits_3b & opp_riv).any(dim=2)
        has_tanyao = (opp_hands[:, :, self.evaluator._yaochu].sum(dim=2) == 0) & (
            ~self._is_yaochu_34[d_kind].unsqueeze(0)
        )
        drag_add = (d_kind_3b.unsqueeze(2) == self._dragon_ids).to(torch.uint8)
        has_dragon = ((opp_hands[:, :, 31:34] + drag_add) >= 3).any(dim=2)
        has_yaku = self.riichi[self._env_idx_3b, opp_seats] | has_tanyao | has_dragon
        can_ron_rel = valid_disc.unsqueeze(0) & waits_on_disc & (~is_furiten) & has_yaku

        self.pending_ron_mask &= (~valid_disc).unsqueeze(1)
        new_ron_mask = torch.zeros((b, 4), dtype=torch.bool, device=self.device)
        new_ron_mask.scatter_(1, opp_seats.transpose(0, 1), can_ron_rel.transpose(0, 1))
        self.pending_ron_mask |= new_ron_mask

        ron_seat = torch.full((b,), -1, dtype=torch.long, device=self.device)
        ron_seat = torch.where(can_ron_rel[2], opp_seats[2], ron_seat)
        ron_seat = torch.where(can_ron_rel[1], opp_seats[1], ron_seat)
        ron_seat = torch.where(can_ron_rel[0], opp_seats[0], ron_seat)

        disc_has_ron = valid_disc & (ron_seat >= 0)
        disc_no_ron = valid_disc & (ron_seat < 0)
        self.phase = torch.where(disc_has_ron, torch.ones_like(self.phase), self.phase)
        self.active_seat = torch.where(disc_has_ron, ron_seat, self.active_seat)

        advance_mask = disc_no_ron if pass_done is None else (pass_done | disc_no_ron)
        pr_s = self.pending_riichi_seat
        has_pr = advance_mask & (pr_s >= 0)
        if has_pr.any():
            pr_oh = self._seat_onehot[pr_s.clamp(0, 3)]
            pr_mask = has_pr.unsqueeze(1) & pr_oh
            self.riichi |= pr_mask
            self.scores -= pr_mask.to(torch.int32) * 1000
            self.riichi_sticks += has_pr.to(torch.int32)
            self.pending_riichi_seat = torch.where(has_pr, -1, pr_s)

        exhausted = advance_mask & (self.wall_ptr >= 122)
        cont = advance_mask & (self.wall_ptr < 122)
        if exhausted.any():
            self._settle_exhausted(torch.nonzero(exhausted, as_tuple=True)[0])

        next_s = (self.turn_seat + 1) & 3
        ptr = self.wall_ptr.clamp(0, 135)
        tid = self.walls[env_idx, ptr].to(torch.long)
        tk = tid // 4
        cont_u8 = cont.to(torch.uint8)
        self.wall_ptr = torch.where(cont, self.wall_ptr + 1, self.wall_ptr)
        self.turn_seat = torch.where(cont, next_s, self.turn_seat)
        self.active_seat = torch.where(cont, next_s, self.active_seat)
        self.phase = torch.where(cont, torch.zeros_like(self.phase), self.phase)
        self.drawn_kind = torch.where(cont, tk, self.drawn_kind)
        self.hands[env_idx, next_s, tk] = self.hands[env_idx, next_s, tk] + cont_u8
        ma, pa, sa = self._is_aka_tid(tid)
        aka_add = torch.stack([ma, pa, sa], dim=1).to(torch.uint8) * cont_u8.unsqueeze(1)
        self.hands_aka[env_idx, next_s] = self.hands_aka[env_idx, next_s] + aka_add

        if self.auto_reset and self.done.any():
            ended = self.done.clone()
            terminal_scores = self.scores.clone()
            self._reset_subset(ended)
            return replace(self.observe(), done=ended, terminal_scores=terminal_scores)

        return self.observe()


__all__ = [
    "ACT_PASS",
    "ACT_RIICHI",
    "ACT_RON",
    "ACT_TSUMO",
    "GPU_ACTION_SPACE",
    "GpuMahjaxEnv",
    "GpuObservation",
]
