"""CUDA GPU-accelerated MahJax Base-5 hand evaluator (`GpuHandEvaluator`).

Uploads the exact Rust-generated Base-5 lookup tables (`SHANTEN_LUT` 17.4 MiB,
`HAND_LUT` 238 KiB, `SUIT_CAP_LUT` 1.86 MiB) into GPU VRAM once per device, and
evaluates batched shanten, 34-way post-discard shanten, 34-way tenpai wait masks,
and tile acceptance (`ukeire`) via fused CUDA `RawKernel`s (with an automatic
pure-PyTorch vectorized tensor fallback when CuPy is unavailable or running on CPU).
"""

from __future__ import annotations

from typing import Any
import numpy as np

from ..consts import NUM_TILE_TYPES, YAOCHU_INDICES
from ..lut import export_luts_numpy

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

SUIT_SIZE = 1_953_125
NOT_IN_HAND_SHANTEN = 14

_POW9_LIST = [5 ** k for k in range(8, -1, -1)]
_POW7_LIST = [5 ** k for k in range(6, -1, -1)]
_POW34_LIST = _POW9_LIST * 3 + _POW7_LIST

try:
    import cupy as cp

    _HAS_CUPY = True
except Exception:  # pragma: no cover
    cp = None
    _HAS_CUPY = False


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            "PyTorch is required for `bakkai_arena.gpu`. "
            "Install `bakkai-mahjong-arena[gpu]` (or `[torch]`), or use `bakkai_arena.battle` / `VecEnv` for pure-CPU deployment."
        )


def cuda_kernels_available() -> bool:
    return bool(_HAS_TORCH and _HAS_CUPY and torch.cuda.is_available())


_CUDA_MAHJAX_SRC = r"""
extern "C" {

__constant__ int c_pow9[9] = {390625, 78125, 15625, 3125, 625, 125, 25, 5, 1};
__constant__ int c_pow34[34] = {
    390625, 78125, 15625, 3125, 625, 125, 25, 5, 1,
    390625, 78125, 15625, 3125, 625, 125, 25, 5, 1,
    390625, 78125, 15625, 3125, 625, 125, 25, 5, 1,
    15625, 3125, 625, 125, 25, 5, 1
};
__constant__ int c_yaochu[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};

__device__ __forceinline__ int ordinary_cost_dev(
    const signed char* __restrict__ shanten_lut,
    const int codes[4],
    int need
) {
    int dp_no[5] = {0, 1000, 1000, 1000, 1000};
    int dp_yes[5] = {1000, 1000, 1000, 1000, 1000};

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const signed char* row = shanten_lut + ((size_t)codes[s] * 9);
        int no_s[5];
        int yes_s[5];
        no_s[0] = 0;
        yes_s[0] = (int)row[4];
        for (int m = 1; m <= need; ++m) {
            no_s[m] = no_s[m - 1] + (int)row[m - 1];
            yes_s[m] = yes_s[m - 1] + (int)row[4 + m];
        }

        int next_no[5] = {1000, 1000, 1000, 1000, 1000};
        int next_yes[5] = {1000, 1000, 1000, 1000, 1000};
        for (int used = 0; used <= need; ++used) {
            int b_no = dp_no[used];
            int b_yes = dp_yes[used];
            for (int add = 0; add <= need - used; ++add) {
                int tot = used + add;
                int v_no = b_no + no_s[add];
                if (v_no < next_no[tot]) next_no[tot] = v_no;
                int v_y1 = b_yes + no_s[add];
                int v_y2 = b_no + yes_s[add];
                int v_yes = v_y1 < v_y2 ? v_y1 : v_y2;
                if (v_yes < next_yes[tot]) next_yes[tot] = v_yes;
            }
        }
        for (int m = 0; m <= need; ++m) {
            dp_no[m] = next_no[m];
            dp_yes[m] = next_yes[m];
        }
    }
    return dp_yes[need];
}

__device__ __forceinline__ int eval_shanten_dev(
    const signed char* __restrict__ shanten_lut,
    const unsigned char* c,
    const int codes[4],
    int n_meld
) {
    int need = 4 - n_meld;
    if (need < 0) need = 0;
    int best = ordinary_cost_dev(shanten_lut, codes, need);
    if (n_meld == 0) {
        int kinds = 0, pairs = 0;
        #pragma unroll
        for (int k = 0; k < 34; ++k) {
            unsigned char v = c[k];
            if (v > 0) kinds += 1;
            if (v >= 2) pairs += 1;
        }
        int extra = (7 - kinds) > 0 ? (7 - kinds) : 0;
        int chiitoi = 7 - pairs + extra;
        if (chiitoi < best) best = chiitoi;

        int o_kinds = 0, o_pair = 0;
        #pragma unroll
        for (int i = 0; i < 13; ++i) {
            unsigned char v = c[c_yaochu[i]];
            if (v > 0) o_kinds += 1;
            if (v >= 2) o_pair = 1;
        }
        int kokushi = 14 - o_kinds - o_pair;
        if (kokushi < best) best = kokushi;
    }
    return best - 1;
}

__device__ __forceinline__ bool is_valid_suit_dev(
    const unsigned int* __restrict__ hand_lut,
    int suit_code
) {
    if (suit_code < 0 || suit_code >= 1953125) return false;
    int w = suit_code >> 5;
    int b = suit_code & 31;
    return ((hand_lut[w] >> b) & 1u) != 0u;
}

__global__ void mahjax_shanten_kernel(
    const signed char* __restrict__ shanten_lut,
    const unsigned char* __restrict__ counts,
    const unsigned char* __restrict__ n_melds,
    int B,
    signed char* __restrict__ out
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    const unsigned char* src = counts + ((size_t)b * 34);
    unsigned char c[34];
    for (int k = 0; k < 34; ++k) c[k] = src[k] > 4 ? 4 : src[k];
    int codes[4];
    for (int s = 0; s < 3; ++s) {
        int acc = 0;
        int base = s * 9;
        for (int r = 0; r < 9; ++r) acc = acc * 5 + (int)c[base + r];
        codes[s] = acc;
    }
    int h_acc = 0;
    for (int r = 0; r < 7; ++r) h_acc = h_acc * 5 + (int)c[27 + r];
    codes[3] = 1953125 + h_acc;

    int nm = n_melds != nullptr ? (int)n_melds[b] : 0;
    if (nm > 4) nm = 4;
    out[b] = (signed char)eval_shanten_dev(shanten_lut, c, codes, nm);
}

__global__ void mahjax_discard_shanten_kernel(
    const signed char* __restrict__ shanten_lut,
    const unsigned char* __restrict__ counts,
    const unsigned char* __restrict__ n_melds,
    int B,
    signed char* __restrict__ out34
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    unsigned char c[34];
    const unsigned char* src = counts + ((size_t)b * 34);
    for (int k = 0; k < 34; ++k) c[k] = src[k] > 4 ? 4 : src[k];

    int base_codes[4];
    for (int s = 0; s < 3; ++s) {
        int acc = 0;
        for (int r = 0; r < 9; ++r) acc = acc * 5 + (int)c[s * 9 + r];
        base_codes[s] = acc;
    }
    int h_acc = 0;
    for (int r = 0; r < 7; ++r) h_acc = h_acc * 5 + (int)c[27 + r];
    base_codes[3] = 1953125 + h_acc;

    int nm = n_melds != nullptr ? (int)n_melds[b] : 0;
    if (nm > 4) nm = 4;
    signed char* dst = out34 + ((size_t)b * 34);

    for (int k = 0; k < 34; ++k) {
        if (c[k] == 0) {
            dst[k] = 14;
            continue;
        }
        c[k] -= 1;
        int s_idx = k < 27 ? (k / 9) : 3;
        int mod_codes[4] = {base_codes[0], base_codes[1], base_codes[2], base_codes[3]};
        mod_codes[s_idx] -= c_pow34[k];
        dst[k] = (signed char)eval_shanten_dev(shanten_lut, c, mod_codes, nm);
        c[k] += 1;
    }
}

__global__ void mahjax_wait_mask_kernel(
    const unsigned int* __restrict__ hand_lut,
    const unsigned char* __restrict__ counts,
    const unsigned char* __restrict__ n_melds,
    const unsigned char* __restrict__ owned,
    int B,
    unsigned char* __restrict__ out_mask
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    const unsigned char* src = counts + ((size_t)b * 34);
    unsigned char c[34];
    for (int k = 0; k < 34; ++k) c[k] = src[k] > 4 ? 4 : src[k];
    const unsigned char* ow = owned != nullptr ? (owned + ((size_t)b * 34)) : c;
    unsigned char* dst = out_mask + ((size_t)b * 34);
    for (int k = 0; k < 34; ++k) dst[k] = 0;

    int nm = n_melds != nullptr ? (int)n_melds[b] : 0;
    if (nm > 4) nm = 4;
    int total_tiles = 0;
    for (int k = 0; k < 34; ++k) total_tiles += (int)c[k];
    if (total_tiles != (4 - nm) * 3 + 1) return;
    int codes[3];
    int suit_rem[4];
    for (int s = 0; s < 3; ++s) {
        int acc = 0, sum_s = 0;
        for (int r = 0; r < 9; ++r) {
            int v = (int)c[s * 9 + r];
            acc = acc * 5 + v;
            sum_s += v;
        }
        codes[s] = acc;
        suit_rem[s] = sum_s % 3;
    }
    int h_sum = 0, h_pairs = 0;
    bool h_bad = false;
    for (int r = 0; r < 7; ++r) {
        int v = (int)c[27 + r];
        h_sum += v;
        if (v == 1 || v == 4) h_bad = true;
        else if (v == 2) h_pairs += 1;
    }
    suit_rem[3] = h_sum % 3;

    bool base_ok[4];
    for (int s = 0; s < 3; ++s) {
        base_ok[s] = (suit_rem[s] != 1) && is_valid_suit_dev(hand_lut, codes[s]);
    }
    base_ok[3] = !h_bad && ((suit_rem[3] == 0 && h_pairs == 0) || (suit_rem[3] == 2 && h_pairs == 1));

    for (int ts = 0; ts < 4; ++ts) {
        int new_rem = (suit_rem[ts] + 1) % 3;
        if (new_rem == 1) continue;
        bool others_ok = true;
        int pair_cnt = (new_rem == 2) ? 1 : 0;
        for (int os = 0; os < 4; ++os) {
            if (os != ts) {
                if (!base_ok[os]) { others_ok = false; break; }
                if (suit_rem[os] == 2) pair_cnt += 1;
            }
        }
        if (!others_ok || pair_cnt != 1) continue;

        if (ts < 3) {
            int start = ts * 9;
            for (int r = 0; r < 9; ++r) {
                int k = start + r;
                if (ow[k] >= 4 || c[k] >= 4) continue;
                if (is_valid_suit_dev(hand_lut, codes[ts] + c_pow9[r])) {
                    dst[k] = 1;
                }
            }
        } else {
            for (int r = 0; r < 7; ++r) {
                int k = 27 + r;
                if (ow[k] >= 4 || c[k] >= 4) continue;
                int hp = 0;
                bool hok = true;
                for (int hr = 0; hr < 7; ++hr) {
                    int nc = (int)c[27 + hr] + (hr == r ? 1 : 0);
                    if (nc == 1 || nc == 4) { hok = false; break; }
                    if (nc == 2) hp += 1;
                }
                if (hok && hp == ((new_rem == 2) ? 1 : 0)) {
                    dst[k] = 1;
                }
            }
        }
    }

    if (nm == 0) {
        int pairs = 0, single_k = -1;
        bool ok_chiitoi = true;
        for (int k = 0; k < 34; ++k) {
            int v = (int)c[k];
            if (v == 2) pairs += 1;
            else if (v == 1) {
                if (single_k < 0) single_k = k;
                else { ok_chiitoi = false; break; }
            } else if (v != 0) {
                ok_chiitoi = false; break;
            }
        }
        if (ok_chiitoi && pairs == 6 && single_k >= 0 && ow[single_k] < 4) {
            dst[single_k] = 1;
        }

        int y_sum = 0;
        for (int i = 0; i < 13; ++i) y_sum += (int)c[c_yaochu[i]];
        if (y_sum == 13) {
            int missing = -1, missing_cnt = 0;
            bool has_pair = false, bad = false;
            for (int i = 0; i < 13; ++i) {
                int k = c_yaochu[i];
                int v = (int)c[k];
                if (v == 0) { missing = k; missing_cnt += 1; }
                else if (v == 2) has_pair = true;
                else if (v > 2) { bad = true; break; }
            }
            if (!bad) {
                if (missing_cnt == 0 && !has_pair) {
                    for (int i = 0; i < 13; ++i) {
                        int k = c_yaochu[i];
                        if (ow[k] < 4) dst[k] = 1;
                    }
                } else if (missing_cnt == 1 && has_pair && missing >= 0 && ow[missing] < 4) {
                    dst[missing] = 1;
                }
            }
        }
    }
}

} // extern "C"
"""

_COMPILED_MODULE: Any = None
_COMPILED_KERNELS: tuple[Any, Any, Any] | None = None
_EXT_STREAM_CACHE: dict[tuple[int, int], Any] = {}
_EXT_STREAM_CACHE_MAX = 64


def _get_cupy_kernels() -> tuple[Any, Any, Any]:
    global _COMPILED_MODULE, _COMPILED_KERNELS
    if _COMPILED_KERNELS is None:
        _COMPILED_MODULE = cp.RawModule(code=_CUDA_MAHJAX_SRC, options=("-std=c++14",))
        _COMPILED_KERNELS = (
            _COMPILED_MODULE.get_function("mahjax_shanten_kernel"),
            _COMPILED_MODULE.get_function("mahjax_discard_shanten_kernel"),
            _COMPILED_MODULE.get_function("mahjax_wait_mask_kernel"),
        )
    return _COMPILED_KERNELS


def _get_ext_stream(dev_idx: int, torch_stream: Any) -> Any:
    key = (dev_idx, int(torch_stream.cuda_stream))
    ext = _EXT_STREAM_CACHE.get(key)
    if ext is None:
        if len(_EXT_STREAM_CACHE) >= _EXT_STREAM_CACHE_MAX:
            _EXT_STREAM_CACHE.clear()
        if hasattr(cp.cuda.Stream, "from_external") and hasattr(torch_stream, "__cuda_stream__"):
            ext = cp.cuda.Stream.from_external(torch_stream)
        else:
            ext = cp.cuda.ExternalStream(torch_stream.cuda_stream)
        _EXT_STREAM_CACHE[key] = ext
    return ext


def _ptr(t: torch.Tensor) -> int:
    return int(t.data_ptr())


class GpuHandEvaluator:
    """GPU-resident MahJax Base-5 hand evaluator with CUDA RawKernel + PyTorch tensor backends."""

    def __init__(self, device: str | Any | None = None, *, prefer_cupy: bool = True) -> None:
        _require_torch()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.prefer_cupy = bool(prefer_cupy and _HAS_CUPY and self.device.type == "cuda")

        luts = export_luts_numpy()
        # Upload exact Rust-generated LUTs to target device once and pin resolved GPU index.
        self.shanten_lut = torch.from_numpy(luts["shanten_lut"].copy()).to(self.device)
        self.device = self.shanten_lut.device
        self.suit_cap_lut = torch.from_numpy(luts["suit_cap_lut"].copy()).to(self.device)
        self.hand_lut_i32 = torch.from_numpy(luts["hand_lut"].view(np.int32).copy()).to(self.device)

        self._pow9 = torch.tensor(_POW9_LIST, dtype=torch.int64, device=self.device)
        self._pow7 = torch.tensor(_POW7_LIST, dtype=torch.int64, device=self.device)
        self._pow34 = torch.tensor(_POW34_LIST, dtype=torch.int64, device=self.device)
        self._yaochu = torch.tensor(YAOCHU_INDICES, dtype=torch.long, device=self.device)
        self._eye34_u8 = torch.eye(34, dtype=torch.uint8, device=self.device)

    def _run_cupy_stream(self, fn: Any, grid: tuple[int], block: tuple[int], args: tuple[Any, ...]) -> None:
        dev_idx = torch.cuda.current_device() if self.device.index is None else int(self.device.index)
        torch_stream = torch.cuda.current_stream(dev_idx)
        with cp.cuda.Device(dev_idx):
            with _get_ext_stream(dev_idx, torch_stream):
                fn(grid, block, args)

    def _encode_codes_torch(self, counts: torch.Tensor) -> torch.Tensor:
        """Vectorized Base-5 suit encoding `[..., 34] -> [..., 4] int64`."""
        c64 = counts.to(torch.int64)
        suits = (c64[..., :27].reshape(*c64.shape[:-1], 3, 9) * self._pow9).sum(dim=-1)
        honors = SUIT_SIZE + (c64[..., 27:34] * self._pow7).sum(dim=-1, keepdim=True)
        return torch.cat([suits, honors], dim=-1)

    def _shanten_torch(self, counts: torch.Tensor, n_melds: torch.Tensor | None = None) -> torch.Tensor:
        """Pure-PyTorch vectorized Base-5 LUT shanten (identical math to CUDA kernel, works on CPU & CUDA)."""
        b = counts.shape[0]
        if b == 0:
            return torch.empty((0,), dtype=torch.int8, device=self.device)
        codes = self._encode_codes_torch(counts)  # [B, 4]
        rows = self.shanten_lut[codes].to(torch.int32)  # [B, 4, 9]

        zero = torch.zeros((b, 4, 1), dtype=torch.int32, device=self.device)
        no = torch.cat([zero, torch.cumsum(rows[:, :, :4], dim=-1)], dim=-1)  # [B, 4, 5]
        yes = torch.cat(
            [rows[:, :, 4:5], rows[:, :, 4:5] + torch.cumsum(rows[:, :, 5:9], dim=-1)],
            dim=-1,
        )  # [B, 4, 5]

        dp_no = torch.full((b, 5), 1000, dtype=torch.int32, device=self.device)
        dp_yes = torch.full((b, 5), 1000, dtype=torch.int32, device=self.device)
        dp_no[:, 0] = 0

        for s in range(4):
            next_no = torch.full((b, 5), 1000, dtype=torch.int32, device=self.device)
            next_yes = torch.full((b, 5), 1000, dtype=torch.int32, device=self.device)
            for used in range(5):
                for add in range(5 - used):
                    tot = used + add
                    next_no[:, tot] = torch.minimum(next_no[:, tot], dp_no[:, used] + no[:, s, add])
                    cand_y = torch.minimum(
                        dp_yes[:, used] + no[:, s, add],
                        dp_no[:, used] + yes[:, s, add],
                    )
                    next_yes[:, tot] = torch.minimum(next_yes[:, tot], cand_y)
            dp_no, dp_yes = next_no, next_yes

        if n_melds is None:
            best = dp_yes[:, 4]
            closed = torch.ones((b,), dtype=torch.bool, device=self.device)
        else:
            need = (4 - n_melds.to(torch.long)).clamp(0, 4)
            best = dp_yes.gather(1, need.unsqueeze(1)).squeeze(1)
            closed = n_melds == 0

        kinds = (counts > 0).sum(dim=-1, dtype=torch.int32)
        pairs = (counts >= 2).sum(dim=-1, dtype=torch.int32)
        chiitoi = 7 - pairs + (7 - kinds).clamp_min(0)

        yc = counts[:, self._yaochu]
        o_kinds = (yc > 0).sum(dim=-1, dtype=torch.int32)
        o_pair = (yc >= 2).any(dim=-1).to(torch.int32)
        kokushi = 14 - o_kinds - o_pair

        special = torch.minimum(chiitoi, kokushi)
        best = torch.where(closed, torch.minimum(best, special), best)
        return (best - 1).to(torch.int8)

    def _to_u8(
        self,
        data: torch.Tensor | np.ndarray,
        name: str,
        max_val: int = 4,
        *,
        validate: bool = True,
    ) -> torch.Tensor:
        if not isinstance(data, torch.Tensor):
            arr = np.asarray(data)
            if validate:
                if arr.dtype.kind not in ("i", "u"):
                    raise ValueError(f"{name} must have an integer dtype, got {arr.dtype}")
                if arr.size > 0:
                    if arr.dtype.kind == "i" and int(arr.min()) < 0:
                        raise ValueError(f"{name} values must be in 0..{max_val}")
                    if int(arr.max()) > max_val:
                        raise ValueError(f"{name} values must be in 0..{max_val}")
            return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.uint8)).to(device=self.device)
        if data.dtype == torch.bool or data.is_floating_point() or data.is_complex():
            raise ValueError(f"{name} must have an integer dtype, got {data.dtype}")
        t_dev = data if data.device == self.device else data.to(device=self.device)
        if validate and t_dev.numel() > 0:
            if t_dev.is_signed():
                if bool(((t_dev < 0) | (t_dev > max_val)).any()):
                    raise ValueError(f"{name} values must be in 0..{max_val}")
            elif bool((t_dev > max_val).any()):
                raise ValueError(f"{name} values must be in 0..{max_val}")
        if t_dev.dtype == torch.uint8 and t_dev.is_contiguous():
            return t_dev
        return t_dev.to(dtype=torch.uint8).contiguous()

    def _to_validated_u8(
        self,
        data: torch.Tensor | np.ndarray,
        name: str,
        max_val: int = 4,
    ) -> torch.Tensor:
        return self._to_u8(data, name, max_val, validate=True)

    @staticmethod
    def _validate_batch_inputs(
        c: torch.Tensor,
        nm_t: torch.Tensor | None = None,
        ow_t: torch.Tensor | None = None,
        vis_t: torch.Tensor | None = None,
    ) -> None:
        b = c.shape[0]
        if nm_t is not None and nm_t.shape != (b,):
            raise ValueError(f"expected n_melds shape ({b},), got {tuple(nm_t.shape)}")
        if ow_t is not None and ow_t.shape != (b, NUM_TILE_TYPES):
            raise ValueError(f"expected owned_b34 shape ({b}, {NUM_TILE_TYPES}), got {tuple(ow_t.shape)}")
        if vis_t is not None and vis_t.shape != (b, NUM_TILE_TYPES):
            raise ValueError(f"expected visible_b34 shape ({b}, {NUM_TILE_TYPES}), got {tuple(vis_t.shape)}")

    def batch_shanten(
        self,
        counts_b34: torch.Tensor | np.ndarray,
        n_melds: torch.Tensor | np.ndarray | None = None,
        *,
        validate: bool = True,
    ) -> torch.Tensor:
        """Evaluate exact shanten (`-1..=8`) for `B` hands `[B, 34]` on GPU."""
        c = self._to_u8(counts_b34, "counts_b34", 4, validate=validate)
        if c.ndim != 2 or c.shape[1] != NUM_TILE_TYPES:
            raise ValueError(f"expected (B, 34), got {tuple(c.shape)}")
        b = c.shape[0]
        nm_t = None if n_melds is None else self._to_u8(n_melds, "n_melds", 4, validate=validate)
        self._validate_batch_inputs(c, nm_t=nm_t)
        if b == 0:
            return torch.empty((0,), dtype=torch.int8, device=self.device)

        if self.prefer_cupy and c.is_cuda:
            k_shanten, _, _ = _get_cupy_kernels()
            out = torch.empty((b,), dtype=torch.int8, device=self.device)
            block = 256
            grid = (b + block - 1) // block
            self._run_cupy_stream(
                k_shanten,
                (grid,),
                (block,),
                (
                    _ptr(self.shanten_lut),
                    _ptr(c),
                    0 if nm_t is None else _ptr(nm_t),
                    np.int32(b),
                    _ptr(out),
                ),
            )
            return out

        return self._shanten_torch(c, nm_t)

    def batch_discard_shanten(
        self,
        counts_b34: torch.Tensor | np.ndarray,
        n_melds: torch.Tensor | np.ndarray | None = None,
        *,
        validate: bool = True,
    ) -> torch.Tensor:
        """Evaluate post-discard shanten `[B, 34] int8` (`14` sentinel for absent tiles) on GPU."""
        c = self._to_u8(counts_b34, "counts_b34", 4, validate=validate)
        if c.ndim != 2 or c.shape[1] != NUM_TILE_TYPES:
            raise ValueError(f"expected (B, 34), got {tuple(c.shape)}")
        b = c.shape[0]
        nm_t = None if n_melds is None else self._to_u8(n_melds, "n_melds", 4, validate=validate)
        self._validate_batch_inputs(c, nm_t=nm_t)
        if b == 0:
            return torch.empty((0, 34), dtype=torch.int8, device=self.device)

        if self.prefer_cupy and c.is_cuda:
            _, k_disc, _ = _get_cupy_kernels()
            out = torch.empty((b, 34), dtype=torch.int8, device=self.device)
            block = 256
            grid = (b + block - 1) // block
            self._run_cupy_stream(
                k_disc,
                (grid,),
                (block,),
                (
                    _ptr(self.shanten_lut),
                    _ptr(c),
                    0 if nm_t is None else _ptr(nm_t),
                    np.int32(b),
                    _ptr(out),
                ),
            )
            return out

        # Pure-PyTorch fallback: expand `[B, 34, 34]` for present tiles
        present = c > 0  # [B, 34]
        mod = (c.unsqueeze(1).to(torch.int16) - self._eye34_u8.unsqueeze(0).to(torch.int16)).clamp_min(0).to(torch.uint8)
        flat_mod = mod.reshape(b * 34, 34)
        flat_nm = None if nm_t is None else nm_t.unsqueeze(1).expand(b, 34).reshape(b * 34)
        flat_sh = self._shanten_torch(flat_mod, flat_nm).reshape(b, 34)
        sentinel = torch.full_like(flat_sh, NOT_IN_HAND_SHANTEN)
        return torch.where(present, flat_sh, sentinel)

    def _is_valid_suit_torch(self, suit_codes: torch.Tensor) -> torch.Tensor:
        w = suit_codes >> 5
        bit = (suit_codes & 31).to(torch.int32)
        words = self.hand_lut_i32[w]
        return ((words >> bit) & 1) != 0

    def batch_wait_mask(
        self,
        counts_b34: torch.Tensor | np.ndarray,
        n_melds: torch.Tensor | np.ndarray | None = None,
        owned_b34: torch.Tensor | np.ndarray | None = None,
        *,
        validate: bool = True,
    ) -> torch.Tensor:
        """Compute exact 34-tile structural wait masks `[B, 34] bool` for 13-tile hands on GPU."""
        c = self._to_u8(counts_b34, "counts_b34", 4, validate=validate)
        if c.ndim != 2 or c.shape[1] != NUM_TILE_TYPES:
            raise ValueError(f"expected (B, 34), got {tuple(c.shape)}")
        b = c.shape[0]
        nm_t = None if n_melds is None else self._to_u8(n_melds, "n_melds", 4, validate=validate)
        ow_t = None if owned_b34 is None else self._to_u8(owned_b34, "owned_b34", 4, validate=validate)
        self._validate_batch_inputs(c, nm_t=nm_t, ow_t=ow_t)
        if b == 0:
            return torch.empty((0, 34), dtype=torch.bool, device=self.device)

        if self.prefer_cupy and c.is_cuda:
            _, _, k_wait = _get_cupy_kernels()
            out_u8 = torch.empty((b, 34), dtype=torch.uint8, device=self.device)
            block = 256
            grid = (b + block - 1) // block
            self._run_cupy_stream(
                k_wait,
                (grid,),
                (block,),
                (
                    _ptr(self.hand_lut_i32),
                    _ptr(c),
                    0 if nm_t is None else _ptr(nm_t),
                    0 if ow_t is None else _ptr(ow_t),
                    np.int32(b),
                    _ptr(out_u8),
                ),
            )
            return out_u8.view(torch.bool)

        # Vectorized PyTorch fallback: test adding each tile k in 0..34 (`shanten == -1`)
        ow = c if ow_t is None else ow_t
        expected_tiles = 13 if nm_t is None else ((4 - nm_t.to(torch.int32)) * 3 + 1)
        valid_hand_len = c.sum(dim=1, dtype=torch.int32) == expected_tiles
        can_add = (ow < 4) & (c < 4) & valid_hand_len.unsqueeze(1)
        plus1 = (c.unsqueeze(1) + self._eye34_u8.unsqueeze(0)).clamp_max(4)  # [B, 34, 34]
        flat_nm = None if nm_t is None else nm_t.unsqueeze(1).expand(b, 34).reshape(b * 34)
        sh_after = self._shanten_torch(plus1.reshape(b * 34, 34), flat_nm).reshape(b, 34)
        return can_add & (sh_after == -1)

    def batch_ukeire(
        self,
        counts_b34: torch.Tensor | np.ndarray,
        visible_b34: torch.Tensor | np.ndarray | None = None,
        n_melds: torch.Tensor | np.ndarray | None = None,
        *,
        validate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(discard_shanten [B, 34] int8, ukeire_counts [B, 34] uint8)` for 14-tile hands.

        Wait-for-tenpai / shanten-advancing tile acceptance counts are computed on GPU.
        """
        c = self._to_u8(counts_b34, "counts_b34", 4, validate=validate)
        if c.ndim != 2 or c.shape[1] != NUM_TILE_TYPES:
            raise ValueError(f"expected (B, 34), got {tuple(c.shape)}")
        b = c.shape[0]
        nm_t = None if n_melds is None else self._to_u8(n_melds, "n_melds", 4, validate=validate)
        vis_u8 = None if visible_b34 is None else self._to_u8(visible_b34, "visible_b34", 4, validate=validate)
        self._validate_batch_inputs(c, nm_t=nm_t, vis_t=vis_u8)
        disc_sh = self.batch_discard_shanten(c, n_melds=nm_t, validate=False)  # [B, 34]
        if vis_u8 is None:
            rem = (4 - c.to(torch.int16)).clamp_min(0)  # [B, 34]
        else:
            rem = (4 - vis_u8.to(torch.int16)).clamp_min(0)

        # 1. For tenpai discards (`disc_sh == 0`), exact waits give exact ukeire in one wait pass!
        is_tenpai_disc = disc_sh == 0  # [B, 34]
        ukeire = torch.zeros((b, 34), dtype=torch.uint8, device=self.device)
        if is_tenpai_disc.any():
            rows_idx, k_idx = torch.nonzero(is_tenpai_disc, as_tuple=True)
            sub_hands = c[rows_idx].clone()
            sub_hands[torch.arange(rows_idx.numel(), device=self.device), k_idx] -= 1
            sub_nm = None if nm_t is None else nm_t[rows_idx]
            waits = self.batch_wait_mask(sub_hands, n_melds=sub_nm, validate=False)  # [M, 34]
            sub_rem = rem[rows_idx]
            uke_vals = (waits.to(torch.int16) * sub_rem).sum(dim=-1).clamp(0, 255).to(torch.uint8)
            ukeire[rows_idx, k_idx] = uke_vals

        # 2. For non-tenpai valid discards (`1 <= disc_sh < NOT_IN_HAND_SHANTEN`), count all unseen
        #    tiles `t` whose draw strictly reduces shanten (`sh_after < disc_sh`).
        is_higher_sh = (disc_sh > 0) & (disc_sh < NOT_IN_HAND_SHANTEN)
        if is_higher_sh.any():
            rows_idx, k_idx = torch.nonzero(is_higher_sh, as_tuple=True)
            m_total = rows_idx.numel()
            sub_hands = c[rows_idx].clone()
            sub_hands[torch.arange(m_total, device=self.device), k_idx] -= 1
            sub_rem = rem[rows_idx]  # [M, 34]
            sub_target = disc_sh[rows_idx, k_idx]  # [M]
            sub_nm = None if nm_t is None else nm_t[rows_idx]

            # Chunk to keep temporary `[chunk * 34, 34]` tensor memory bounded on GPU
            chunk_size = 2048
            uke_hi = torch.empty((m_total,), dtype=torch.uint8, device=self.device)
            for start in range(0, m_total, chunk_size):
                end = min(start + chunk_size, m_total)
                ch_h = sub_hands[start:end]  # [C, 34]
                ch_rem = sub_rem[start:end]  # [C, 34]
                ch_tgt = sub_target[start:end].unsqueeze(1)  # [C, 1]
                ch_c = end - start
                can_add = (ch_h < 4) & (ch_rem > 0)
                plus1 = (ch_h.unsqueeze(1) + self._eye34_u8.unsqueeze(0)).clamp_max(4)  # [C, 34, 34]
                ch_nm = None if sub_nm is None else sub_nm[start:end].unsqueeze(1).expand(ch_c, 34).reshape(ch_c * 34)
                sh_after = self.batch_shanten(
                    plus1.reshape(ch_c * 34, 34), n_melds=ch_nm, validate=False
                ).reshape(ch_c, 34)
                adv = can_add & (sh_after < ch_tgt)
                uke_hi[start:end] = (adv.to(torch.int16) * ch_rem).sum(dim=-1).clamp(0, 255).to(torch.uint8)
            ukeire[rows_idx, k_idx] = uke_hi

        return disc_sh, ukeire


__all__ = [
    "NOT_IN_HAND_SHANTEN",
    "SUIT_SIZE",
    "GpuHandEvaluator",
    "cuda_kernels_available",
]
