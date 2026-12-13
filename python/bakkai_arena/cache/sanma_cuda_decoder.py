"""GPU-resident `CompactV5-Sanma` decoder using fused CuPy `RawModule` + single pre-zeroed VRAM arena."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from . import _cuda_kernel_v5_sanma_src as _ksrc
from .sanma_codec import CompactV5SanmaCodec
from .sanma_schema import (
    CAND_SANMA_DIM,
    DEFAULT_WINDOW_SANMA,
    EVENT_SANMA_DIM,
    GLOBAL_CTX_SANMA_DIM,
    HEADER_V5_SANMA_BYTES,
    OPP_COUNT_3P,
    OPP_CTX_SANMA_DIM,
    OPP_HIST_DIM,
    PREFIX_SANMA_DIM,
    SANMA27_COUNT,
    SANMA29_COUNT,
    STYLE_MODES,
    STYLE_PRIOR_SANMA_BYTES,
    TILE_SANMA_DIM,
)

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    import cupy as cp

    _HAS_CUPY = True
except Exception:  # pragma: no cover
    cp = None  # type: ignore[assignment]
    _HAS_CUPY = False

_EXT_STREAM_CACHE: dict[tuple[int, int], Any] = {}
_EXT_STREAM_CACHE_MAX = 64
_ONE_BOOL_CACHE: dict[int, Any] = {}


def cuda_decode_v5_sanma_available() -> bool:
    return bool(_HAS_TORCH and _HAS_CUPY and torch.cuda.is_available())


@lru_cache(maxsize=1)
def _get_sanma_kernels() -> tuple[Any, Any]:
    if not (_HAS_TORCH and _HAS_CUPY):
        raise ImportError("CUDA CompactV5-Sanma decoding requires `torch` and `cupy`.")
    mod = cp.RawModule(code=_ksrc.CUDA_KERNEL_V5_SANMA_SRC, options=("--std=c++14",))
    return (
        mod.get_function("decode_compact_v5_sanma_fp32_kernel"),
        mod.get_function("decode_compact_v5_sanma_compact_kernel"),
    )


def _get_ext_stream(cp_dev_id: int, pt_stream: Any) -> Any:
    key = (cp_dev_id, int(pt_stream.cuda_stream))
    ext = _EXT_STREAM_CACHE.get(key)
    if ext is None:
        if len(_EXT_STREAM_CACHE) >= _EXT_STREAM_CACHE_MAX:
            _EXT_STREAM_CACHE.clear()
        if hasattr(cp.cuda.Stream, "from_external") and hasattr(pt_stream, "__cuda_stream__"):
            ext = cp.cuda.Stream.from_external(pt_stream)
        else:
            ext = cp.cuda.ExternalStream(pt_stream.cuda_stream)
        _EXT_STREAM_CACHE[key] = ext
    return ext


def _get_one_bool(dev: Any) -> Any:
    idx = int(dev.index)
    t = _ONE_BOOL_CACHE.get(idx)
    if t is None or t.device != dev:
        with torch.inference_mode(False), torch.no_grad():
            t = _ONE_BOOL_CACHE[idx] = torch.ones((1,), dtype=torch.bool, device=dev)
    return t


def _count_events_in_buffer(buf: bytes | bytearray | memoryview | np.ndarray, nb: int) -> int:
    i = 0
    cnt = 0
    while i < nb:
        b0 = int(buf[i])
        i += 1
        if b0 >= 0xC0:
            if i >= nb:
                break
            nt = int(buf[i]) & 0xF
            i += 1 + nt
        elif b0 >= 0x80:
            if i >= nb:
                break
            i += 1
        cnt += 1
    return cnt


def _count_events_and_cands(ev_blobs: list[bytes], var_blobs: list[bytes]) -> tuple[int, int]:
    max_l = 1
    for b in ev_blobs:
        cnt = _count_events_in_buffer(b, len(b))
        if cnt > max_l:
            max_l = cnt
    max_k = 1
    for vb in var_blobs:
        if vb and vb[0] > max_k:
            max_k = vb[0]
    return max_l, max_k


def _count_events_matrix(ev_mat_np: np.ndarray, ev_lens_np: np.ndarray) -> int:
    max_l = 1
    n = int(ev_mat_np.shape[0])
    stride = int(ev_mat_np.shape[1])
    for i in range(n):
        el = int(ev_lens_np[i])
        if el < 0 or el > stride:
            raise ValueError(f"ev_lens[{i}]={el} out of range [0, {stride}]")
        if el > 0:
            cnt = _count_events_in_buffer(memoryview(ev_mat_np[i])[:el], el)
            if cnt > max_l:
                max_l = cnt
    return max_l


_COMPACT_F16_KEYS = (
    "tiles",
    "global_ctx",
    "opp_ctx",
    "opp_hist",
    "events",
    "prefix",
    "candidates",
)
_COMPACT_BOOL_KEYS = (
    "event_valid",
    "wait_target",
    "tenpai_target",
    "ron_target",
    "base_win_target",
    "yaku_target",
    "shape_target",
)
_COMPACT_U8_KEYS = (
    "count_target",
    "shanten_target",
    "han_target",
    "fu_target",
)


def decode_compact_v5_sanma_cuda(
    headers: np.ndarray | dict[str, Any],
    var_blobs: list[bytes] | str | Any = None,
    ev_blobs: list[bytes] | None = None,
    *,
    style_prior: np.ndarray | None = None,
    style_mode: str = "live",
    window: int | None = None,
    device: str | Any = "cuda",
    compact: bool = False,
) -> dict[str, Any]:
    """Decode raw `CompactV5-Sanma` bytes directly into GPU VRAM tensors via a fused CuPy kernel.

    Accepts either `(headers, var_blobs, ev_blobs, ...)` or a packed raw batch dict produced by
    `ArenaSanmaLanceStorageAdapter.raw_batch` as `(raw_batch, device, compact=...)`.
    """
    if not cuda_decode_v5_sanma_available():
        raise RuntimeError("CUDA CompactV5-Sanma decoder unavailable on this host")
    if style_mode not in STYLE_MODES:
        raise ValueError(f"style_mode must be one of {STYLE_MODES}, got {style_mode!r}")

    with torch.no_grad():
        is_packed_dict = isinstance(headers, dict)
        if is_packed_dict:
            raw = headers
            if var_blobs is not None and ev_blobs is None:
                device = var_blobs

        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("decode_compact_v5_sanma_cuda requires a CUDA device")
        dev_idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
        dev = torch.device("cuda", dev_idx)

        d_evo = None
        d_varo = None
        d_evl = None
        d_varl = None
        ev_stride = 0
        var_stride = 0

        if is_packed_dict:
            raw = headers
            win = (
                int(raw["window"])
                if (window is None and "window" in raw)
                else (DEFAULT_WINDOW_SANMA if window is None else int(window))
            )
            if win < 1:
                raise ValueError(f"window must be >= 1, got {win}")

            def _as_u8_tensor(val: Any) -> torch.Tensor:
                if isinstance(val, torch.Tensor):
                    return val.to(dtype=torch.uint8) if val.dtype != torch.uint8 else val
                arr = np.asarray(val, dtype=np.uint8)
                if not arr.flags.writeable:
                    arr = arr.copy()
                return torch.from_numpy(np.ascontiguousarray(arr))

            def _as_i32_tensor(val: Any) -> torch.Tensor:
                if isinstance(val, torch.Tensor):
                    return val.to(dtype=torch.int32) if val.dtype != torch.int32 else val
                arr = np.asarray(val, dtype=np.int32)
                if not arr.flags.writeable:
                    arr = arr.copy()
                return torch.from_numpy(np.ascontiguousarray(arr))

            hdr_t = _as_u8_tensor(raw["header_bytes"])
            if hdr_t.ndim != 2 or int(hdr_t.shape[1]) != HEADER_V5_SANMA_BYTES:
                raise ValueError(
                    f"header_bytes must have shape [N, {HEADER_V5_SANMA_BYTES}], got {tuple(hdr_t.shape)}"
                )
            n = int(hdr_t.shape[0])

            ev_t = _as_u8_tensor(raw["ev_bytes"])
            ev_l_t = _as_i32_tensor(raw["ev_lens"])
            var_t = _as_u8_tensor(raw["var_bytes"])
            var_l_t = _as_i32_tensor(raw["var_lens"])

            if ev_t.ndim != 2 or int(ev_t.shape[0]) != n:
                raise ValueError(f"ev_bytes must have shape [{n}, W], got {tuple(ev_t.shape)}")
            if var_t.ndim != 2 or int(var_t.shape[0]) != n:
                raise ValueError(f"var_bytes must have shape [{n}, W], got {tuple(var_t.shape)}")
            if ev_l_t.ndim != 1 or int(ev_l_t.shape[0]) != n:
                raise ValueError(f"ev_lens must have shape [{n}], got {tuple(ev_l_t.shape)}")
            if var_l_t.ndim != 1 or int(var_l_t.shape[0]) != n:
                raise ValueError(f"var_lens must have shape [{n}], got {tuple(var_l_t.shape)}")

            ev_stride = int(ev_t.shape[1])
            var_stride = int(var_t.shape[1])

            if n > 0:
                if ev_l_t.device.type == "cpu":
                    el_min = int(ev_l_t.min().item())
                    el_max = int(ev_l_t.max().item())
                    if el_min < 0 or el_max > ev_stride:
                        raise ValueError(f"ev_lens values out of range [0, {ev_stride}]: [{el_min}, {el_max}]")
                if var_l_t.device.type == "cpu":
                    vl_min = int(var_l_t.min().item())
                    vl_max = int(var_l_t.max().item())
                    if vl_min < 0 or vl_max > var_stride:
                        raise ValueError(f"var_lens values out of range [0, {var_stride}]: [{vl_min}, {vl_max}]")

                if "raw_ev_counts" in raw:
                    rec = raw["raw_ev_counts"]
                    raw_max_l = int(rec.max().item()) if isinstance(rec, torch.Tensor) else int(np.max(rec))
                else:
                    ev_np = ev_t.detach().cpu().contiguous().numpy()
                    ev_l_np = ev_l_t.detach().cpu().numpy()
                    el_min = int(ev_l_np.min())
                    el_max = int(ev_l_np.max())
                    if el_min < 0 or el_max > ev_stride:
                        raise ValueError(f"ev_lens values out of range [0, {ev_stride}]: [{el_min}, {el_max}]")
                    raw_max_l = _count_events_matrix(ev_np, ev_l_np)
                max_l = max(1, min(raw_max_l, win))

                if "cand_widths" in raw:
                    cw = raw["cand_widths"]
                    max_k = max(1, int(cw.max().item()) if isinstance(cw, torch.Tensor) else int(np.max(cw)))
                elif var_stride > 0:
                    nz_var = var_l_t > 0
                    if bool(nz_var.any()):
                        max_k = max(1, int(var_t[nz_var, 0].max().item()))
                    else:
                        max_k = 1
                else:
                    max_k = 1
            else:
                max_l, max_k = 1, 1

            sp_u8 = raw.get("style_prior_bytes")
            if sp_u8 is not None and style_mode == "prior":
                sp_t = _as_u8_tensor(sp_u8)
                if sp_t.ndim != 2 or tuple(sp_t.shape) != (n, STYLE_PRIOR_SANMA_BYTES):
                    raise ValueError(
                        f"style_prior_bytes must have shape ({n}, {STYLE_PRIOR_SANMA_BYTES}), got {tuple(sp_t.shape)}"
                    )
                d_sp = sp_t.to(device=dev, non_blocking=True).contiguous()
            else:
                d_sp = None
                if sp_u8 is None and style_mode == "prior":
                    style_mode = "live"

            d_h = hdr_t.to(device=dev, non_blocking=True).contiguous()
            d_ev = ev_t.to(device=dev, non_blocking=True).contiguous()
            d_evl = ev_l_t.to(device=dev, non_blocking=True).contiguous()
            d_var = var_t.to(device=dev, non_blocking=True).contiguous()
            d_varl = var_l_t.to(device=dev, non_blocking=True).contiguous()
        else:
            if var_blobs is None or ev_blobs is None:
                raise ValueError("var_blobs and ev_blobs are required when headers is not a packed dict")
            win = DEFAULT_WINDOW_SANMA if window is None else int(window)
            if win < 1:
                raise ValueError(f"window must be >= 1, got {win}")
            n = len(headers)
            if len(var_blobs) != n or len(ev_blobs) != n:
                raise ValueError(
                    f"Sanma batch length mismatch: headers={n}, var_blobs={len(var_blobs)}, ev_blobs={len(ev_blobs)}"
                )
            raw_max_l, max_k = _count_events_and_cands(ev_blobs, var_blobs) if n > 0 else (1, 1)
            max_l = max(1, min(raw_max_l, win))

            h_arr = np.ascontiguousarray(headers).view(np.uint8).reshape(n, HEADER_V5_SANMA_BYTES)
            if not h_arr.flags.writeable:
                h_arr = h_arr.copy()
            d_h = torch.from_numpy(h_arr).to(device=dev, non_blocking=True)

            if style_prior is not None and style_mode == "prior":
                sp_arr = np.ascontiguousarray(style_prior).view(np.uint8).reshape(n, STYLE_PRIOR_SANMA_BYTES)
                if not sp_arr.flags.writeable:
                    sp_arr = sp_arr.copy()
                d_sp = torch.from_numpy(sp_arr).to(device=dev, non_blocking=True)
            else:
                d_sp = None
                if style_prior is None and style_mode == "prior":
                    style_mode = "live"

            ev_offs = np.empty(n + 1, dtype=np.uint32)
            var_offs = np.empty(n + 1, dtype=np.uint32)
            ev_offs[0] = 0
            var_offs[0] = 0
            if n > 0:
                np.cumsum(np.fromiter((len(b) for b in ev_blobs), dtype=np.uint32, count=n), out=ev_offs[1:])
                np.cumsum(np.fromiter((len(b) for b in var_blobs), dtype=np.uint32, count=n), out=var_offs[1:])
            # Writable bytearray join avoids PyTorch non-writable buffer warning and extra copy.
            ev_buf = bytearray().join(ev_blobs)
            var_buf = bytearray().join(var_blobs)
            ev_cat = np.frombuffer(ev_buf if ev_buf else bytearray(1), dtype=np.uint8)
            var_cat = np.frombuffer(var_buf if var_buf else bytearray(1), dtype=np.uint8)

            d_ev = torch.from_numpy(ev_cat).to(device=dev, non_blocking=True)
            d_evo = torch.from_numpy(ev_offs.view(np.int32)).to(device=dev, non_blocking=True)
            d_var = torch.from_numpy(var_cat).to(device=dev, non_blocking=True)
            d_varo = torch.from_numpy(var_offs.view(np.int32)).to(device=dev, non_blocking=True)

        sm_int = {"live": 0, "prior": 1, "zero": 2}[style_mode]

        # Single 16-byte-aligned pre-zeroed VRAM arena (1 memset instead of 29, 0 post-cast kernels!)
        feat_dt = torch.float16 if compact else torch.float32
        feat_sz = 2 if compact else 4
        flag_dt = torch.bool if compact else torch.float32
        flag_sz = 1 if compact else 4
        idx_dt = torch.uint8 if compact else torch.int64
        idx_sz = 1 if compact else 8

        # Exact kernel argument order (28 output buffers)
        specs: tuple[tuple[str, tuple[int, ...], Any, int], ...] = (
            ("tiles", (n, OPP_COUNT_3P, SANMA27_COUNT, TILE_SANMA_DIM), feat_dt, feat_sz),
            ("global_ctx", (n, GLOBAL_CTX_SANMA_DIM), feat_dt, feat_sz),
            ("opp_ctx", (n, OPP_COUNT_3P, OPP_CTX_SANMA_DIM), feat_dt, feat_sz),
            ("events", (n, max_l, EVENT_SANMA_DIM), feat_dt, feat_sz),
            ("event_valid", (n, max_l), flag_dt, flag_sz),
            ("prefix", (n, PREFIX_SANMA_DIM), feat_dt, feat_sz),
            ("candidates", (n, max_k, CAND_SANMA_DIM), feat_dt, feat_sz),
            ("candidate_valid", (n, max_k), torch.bool, 1),
            ("opp_hist", (n, OPP_COUNT_3P, OPP_HIST_DIM), feat_dt, feat_sz),
            ("count_target", (n, OPP_COUNT_3P, SANMA27_COUNT), idx_dt, idx_sz),
            ("count_support", (n, OPP_COUNT_3P, SANMA27_COUNT, 5), torch.bool, 1),
            ("wait_target", (n, OPP_COUNT_3P, SANMA27_COUNT), flag_dt, flag_sz),
            ("tenpai_target", (n, OPP_COUNT_3P), flag_dt, flag_sz),
            ("shanten_target", (n, OPP_COUNT_3P), idx_dt, idx_sz),
            ("shanten_valid", (n, OPP_COUNT_3P), torch.bool, 1),
            ("ron_target", (n, max_k, OPP_COUNT_3P), flag_dt, flag_sz),
            ("ron_valid", (n, max_k, OPP_COUNT_3P), torch.bool, 1),
            ("shape_target", (n, OPP_COUNT_3P, SANMA29_COUNT, 7), flag_dt, flag_sz),
            ("shape_valid", (n, OPP_COUNT_3P, SANMA29_COUNT, 7), torch.bool, 1),
            ("base_win_target", (n, OPP_COUNT_3P, SANMA29_COUNT, 2), flag_dt, flag_sz),
            ("base_win_valid", (n, OPP_COUNT_3P, SANMA29_COUNT, 2), torch.bool, 1),
            ("yaku_target", (n, OPP_COUNT_3P, SANMA29_COUNT, 2, 35), flag_dt, flag_sz),
            ("yaku_valid", (n, OPP_COUNT_3P, SANMA29_COUNT, 2, 35), torch.bool, 1),
            ("han_target", (n, OPP_COUNT_3P, SANMA29_COUNT, 2), idx_dt, idx_sz),
            ("han_valid", (n, OPP_COUNT_3P, SANMA29_COUNT, 2), torch.bool, 1),
            ("fu_target", (n, OPP_COUNT_3P, SANMA29_COUNT, 2), idx_dt, idx_sz),
            ("fu_valid", (n, OPP_COUNT_3P, SANMA29_COUNT, 2), torch.bool, 1),
            ("inverse_probability", (n,), torch.float32, 4),
        )

        cur_off = 0
        layout_offs: list[tuple[str, tuple[int, ...], Any, int, int]] = []
        for name, shp, dt, elem_sz in specs:
            cur_off = (cur_off + 15) & ~15
            nbytes = int(np.prod(shp)) * elem_sz
            layout_offs.append((name, shp, dt, cur_off, nbytes))
            cur_off += nbytes

        arena = torch.zeros((cur_off,), dtype=torch.uint8, device=dev) if cur_off > 0 else torch.empty((0,), dtype=torch.uint8, device=dev)
        out: dict[str, Any] = {}
        arena_base_ptr = int(arena.data_ptr())
        out_ptrs: list[int] = []
        for name, shp, dt, off, nbytes in layout_offs:
            sl = arena[off : off + nbytes]
            out[name] = sl.view(dt).reshape(shp)
            out_ptrs.append(arena_base_ptr + off)

        if n > 0:
            k_fp32, k_compact = _get_sanma_kernels()
            kernel = k_compact if compact else k_fp32
            pt_stream = torch.cuda.current_stream(dev)
            with cp.cuda.Device(dev_idx), _get_ext_stream(dev_idx, pt_stream):
                args = (
                    int(d_h.data_ptr()),
                    0 if d_sp is None else int(d_sp.data_ptr()),
                    int(d_ev.data_ptr()),
                    0 if d_evo is None else int(d_evo.data_ptr()),
                    0 if d_evl is None else int(d_evl.data_ptr()),
                    np.int32(ev_stride),
                    int(d_var.data_ptr()),
                    0 if d_varo is None else int(d_varo.data_ptr()),
                    0 if d_varl is None else int(d_varl.data_ptr()),
                    np.int32(var_stride),
                    np.int32(n),
                    np.int32(max_l),
                    np.int32(max_k),
                    np.int32(sm_int),
                    np.int32(win),
                    *out_ptrs,
                )
                kernel((n,), (64,), args)

        sv_b = out["shanten_valid"]
        out["count_valid"] = _get_one_bool(dev).expand(n, OPP_COUNT_3P, SANMA27_COUNT)
        out["wait_valid"] = sv_b.unsqueeze(-1).expand(n, OPP_COUNT_3P, SANMA27_COUNT)
        out["tenpai_valid"] = sv_b
        return out


def verify_cuda_decode_v5_sanma_parity(
    headers: np.ndarray,
    var_blobs: list[bytes],
    ev_blobs: list[bytes],
    *,
    style_prior: np.ndarray | None = None,
    style_mode: str = "live",
    window: int = DEFAULT_WINDOW_SANMA,
    compact: bool = False,
    atol: float = 1e-5,
) -> dict[str, float]:
    """Verify CuPy CUDA decoded tensors match pure-NumPy `CompactV5SanmaCodec` on every key."""
    cpu = CompactV5SanmaCodec().decode(
        headers, var_blobs, ev_blobs, style_prior=style_prior, style_mode=style_mode, window=window, as_torch=False
    )
    if compact:
        for k in _COMPACT_F16_KEYS:
            cpu[k] = cpu[k].astype(np.float16)
        for k in _COMPACT_BOOL_KEYS:
            cpu[k] = cpu[k].astype(np.bool_)
        for k in _COMPACT_U8_KEYS:
            cpu[k] = cpu[k].astype(np.uint8)
    gpu = decode_compact_v5_sanma_cuda(
        headers,
        var_blobs,
        ev_blobs,
        style_prior=style_prior,
        style_mode=style_mode,
        window=window,
        compact=compact,
    )
    diffs: dict[str, float] = {}
    for k, ref in cpu.items():
        got = gpu[k].detach().cpu().numpy()
        if got.dtype != ref.dtype:
            raise AssertionError(f"CUDA V5-Sanma dtype mismatch on {k!r}: got {got.dtype}, expected {ref.dtype}")
        if ref.dtype == np.bool_ or np.issubdtype(ref.dtype, np.integer):
            if not np.array_equal(ref, got):
                mism = int(np.sum(ref != got))
                raise AssertionError(f"CUDA V5-Sanma parity mismatch on integer/bool key {k!r}: {mism} diffs")
            diffs[k] = 0.0
        elif compact and ref.dtype == np.float16:
            if not np.array_equal(ref.view(np.uint16), got.view(np.uint16)):
                err = float(np.max(np.abs(ref.astype(np.float32) - got.astype(np.float32)))) if ref.size else 0.0
                if err > atol:
                    raise AssertionError(
                        f"CUDA V5-Sanma compact fp16 mismatch on {k!r}: max_err={err:.6e} > {atol}"
                    )
                diffs[k] = err
            else:
                diffs[k] = 0.0
        else:
            err = float(np.max(np.abs(ref.astype(np.float32) - got.astype(np.float32)))) if ref.size else 0.0
            diffs[k] = err
            if err > atol:
                raise AssertionError(f"CUDA V5-Sanma parity mismatch on float key {k!r}: max_err={err:.6e} > {atol}")
    return diffs
