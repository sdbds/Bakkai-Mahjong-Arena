"""GPU-resident `CompactV5-Sanma` decoder using CuPy `RawKernel` + DLPack."""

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


def cuda_decode_v5_sanma_available() -> bool:
    return bool(_HAS_TORCH and _HAS_CUPY and torch.cuda.is_available())


@lru_cache(maxsize=1)
def _get_sanma_kernel():
    if not (_HAS_TORCH and _HAS_CUPY):
        raise ImportError("CUDA CompactV5-Sanma decoding requires `torch` and `cupy`.")
    return cp.RawKernel(
        _ksrc.CUDA_KERNEL_V5_SANMA_SRC,
        "decode_compact_v5_sanma_kernel",
        options=("--std=c++14",),
    )


def _count_events_and_cands(ev_blobs: list[bytes], var_blobs: list[bytes]) -> tuple[int, int]:
    max_l = 1
    for b in ev_blobs:
        i = 0
        cnt = 0
        nb = len(b)
        while i < nb:
            b0 = b[i]
            i += 1
            if b0 >= 0xC0:
                if i >= nb:
                    break
                nt = b[i] & 0xF
                i += 1 + nt
            elif b0 >= 0x80:
                if i >= nb:
                    break
                i += 1
            cnt += 1
        if cnt > max_l:
            max_l = cnt
    max_k = 1
    for vb in var_blobs:
        if vb and vb[0] > max_k:
            max_k = vb[0]
    return max_l, max_k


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
    """Decode raw `CompactV5-Sanma` bytes directly into GPU VRAM tensors via CuPy + DLPack.

    Accepts either `(headers, var_blobs, ev_blobs, ...)` or a packed raw batch dict produced by
    `ArenaSanmaLanceStorageAdapter.raw_batch` as `(raw_batch, device, compact=...)`.
    """
    if not cuda_decode_v5_sanma_available():
        raise RuntimeError("CUDA CompactV5-Sanma decoder unavailable on this host")
    if style_mode not in STYLE_MODES:
        raise ValueError(f"style_mode must be one of {STYLE_MODES}, got {style_mode!r}")
    if isinstance(headers, dict):
        raw = headers
        if var_blobs is not None and ev_blobs is None:
            device = var_blobs
        win = int(raw["window"]) if (window is None and "window" in raw) else (DEFAULT_WINDOW_SANMA if window is None else int(window))
        if win < 1:
            raise ValueError(f"window must be >= 1, got {win}")
        hdr_u8 = raw["header_bytes"]
        hdr_np = hdr_u8.detach().cpu().numpy() if isinstance(hdr_u8, torch.Tensor) else np.asarray(hdr_u8, dtype=np.uint8)
        n = int(hdr_np.shape[0])
        sp_u8 = raw.get("style_prior_bytes")
        if sp_u8 is not None:
            sp_np = sp_u8.detach().cpu().numpy() if isinstance(sp_u8, torch.Tensor) else np.asarray(sp_u8, dtype=np.uint8)
            sp_bytes = np.ascontiguousarray(sp_np, dtype=np.uint8).reshape(n * STYLE_PRIOR_SANMA_BYTES)
        else:
            sp_bytes = np.zeros(n * STYLE_PRIOR_SANMA_BYTES, dtype=np.uint8)
            # Packed raw batches without style_prior_bytes already bake prior selection into header_bytes.
            if style_mode == "prior":
                style_mode = "live"
        h_bytes = np.ascontiguousarray(hdr_np, dtype=np.uint8).reshape(n * HEADER_V5_SANMA_BYTES)
        ev_mat = raw["ev_bytes"].detach().cpu().numpy() if isinstance(raw["ev_bytes"], torch.Tensor) else np.asarray(raw["ev_bytes"], dtype=np.uint8)
        ev_lens = raw["ev_lens"].detach().cpu().numpy() if isinstance(raw["ev_lens"], torch.Tensor) else np.asarray(raw["ev_lens"], dtype=np.int64)
        var_mat = raw["var_bytes"].detach().cpu().numpy() if isinstance(raw["var_bytes"], torch.Tensor) else np.asarray(raw["var_bytes"], dtype=np.uint8)
        var_lens = raw["var_lens"].detach().cpu().numpy() if isinstance(raw["var_lens"], torch.Tensor) else np.asarray(raw["var_lens"], dtype=np.int64)
        if ev_mat.ndim != 2 or int(ev_mat.shape[0]) != n:
            raise ValueError(f"ev_bytes must have shape [{n}, W], got {tuple(ev_mat.shape)}")
        if var_mat.ndim != 2 or int(var_mat.shape[0]) != n:
            raise ValueError(f"var_bytes must have shape [{n}, W], got {tuple(var_mat.shape)}")
        if ev_lens.ndim != 1 or int(ev_lens.shape[0]) != n:
            raise ValueError(f"ev_lens must have shape [{n}], got {tuple(ev_lens.shape)}")
        if var_lens.ndim != 1 or int(var_lens.shape[0]) != n:
            raise ValueError(f"var_lens must have shape [{n}], got {tuple(var_lens.shape)}")
        ev_width = int(ev_mat.shape[1])
        var_width = int(var_mat.shape[1])
        ev_blobs_list: list[bytes] = []
        var_blobs_list: list[bytes] = []
        for i in range(n):
            el = int(ev_lens[i])
            vl = int(var_lens[i])
            if el < 0 or el > ev_width:
                raise ValueError(f"ev_lens[{i}]={el} out of range [0, {ev_width}]")
            if vl < 0 or vl > var_width:
                raise ValueError(f"var_lens[{i}]={vl} out of range [0, {var_width}]")
            ev_blobs_list.append(ev_mat[i, :el].tobytes())
            var_blobs_list.append(var_mat[i, :vl].tobytes())
        if n == 0:
            max_l, max_k = 1, 1
        else:
            raw_max_l = int(raw["raw_ev_counts"].max().item()) if "raw_ev_counts" in raw else _count_events_and_cands(ev_blobs_list, var_blobs_list)[0]
            max_l = max(1, min(raw_max_l, win))
            max_k = max(1, int(raw["cand_widths"].max().item())) if "cand_widths" in raw else _count_events_and_cands(ev_blobs_list, var_blobs_list)[1]
    else:
        if var_blobs is None or ev_blobs is None:
            raise ValueError("var_blobs and ev_blobs are required when headers is not a packed dict")
        win = DEFAULT_WINDOW_SANMA if window is None else int(window)
        if win < 1:
            raise ValueError(f"window must be >= 1, got {win}")
        n = len(headers)
        ev_blobs_list = ev_blobs
        var_blobs_list = var_blobs
        raw_max_l, max_k = _count_events_and_cands(ev_blobs_list, var_blobs_list) if n > 0 else (1, 1)
        max_l = max(1, min(raw_max_l, win))
        h_bytes = np.ascontiguousarray(headers).view(np.uint8).reshape(n * HEADER_V5_SANMA_BYTES)
        if style_prior is not None:
            sp_bytes = np.ascontiguousarray(style_prior).view(np.uint8).reshape(n * STYLE_PRIOR_SANMA_BYTES)
        else:
            sp_bytes = np.zeros(n * STYLE_PRIOR_SANMA_BYTES, dtype=np.uint8)
            if style_mode == "prior":
                style_mode = "live"

    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("decode_compact_v5_sanma_cuda requires a CUDA device")
    dev_idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    dev = torch.device("cuda", dev_idx)
    sm_int = {"live": 0, "prior": 1, "zero": 2}[style_mode]

    ev_offs = np.zeros(n + 1, dtype=np.uint32)
    var_offs = np.zeros(n + 1, dtype=np.uint32)
    for i, (eb, vb) in enumerate(zip(ev_blobs_list, var_blobs_list, strict=True)):
        ev_offs[i + 1] = ev_offs[i] + len(eb)
        var_offs[i + 1] = var_offs[i] + len(vb)
    ev_cat = np.frombuffer(b"".join(ev_blobs_list) or b"\x00", dtype=np.uint8)
    var_cat = np.frombuffer(b"".join(var_blobs_list) or b"\x00", dtype=np.uint8)

    def _u8(arr: np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=dev, non_blocking=True)

    d_h = _u8(h_bytes)
    d_sp = _u8(sp_bytes)
    d_ev = _u8(ev_cat)
    d_evo = torch.from_numpy(ev_offs.view(np.int32)).to(device=dev, non_blocking=True)
    d_var = _u8(var_cat)
    d_varo = torch.from_numpy(var_offs.view(np.int32)).to(device=dev, non_blocking=True)

    out = {
        "tiles": torch.zeros((n, OPP_COUNT_3P, SANMA27_COUNT, TILE_SANMA_DIM), dtype=torch.float32, device=dev),
        "global_ctx": torch.zeros((n, GLOBAL_CTX_SANMA_DIM), dtype=torch.float32, device=dev),
        "opp_ctx": torch.zeros((n, OPP_COUNT_3P, OPP_CTX_SANMA_DIM), dtype=torch.float32, device=dev),
        "events": torch.zeros((n, max_l, EVENT_SANMA_DIM), dtype=torch.float32, device=dev),
        "event_valid": torch.zeros((n, max_l), dtype=torch.float32, device=dev),
        "prefix": torch.zeros((n, PREFIX_SANMA_DIM), dtype=torch.float32, device=dev),
        "candidates": torch.zeros((n, max_k, CAND_SANMA_DIM), dtype=torch.float32, device=dev),
        "candidate_valid": torch.zeros((n, max_k), dtype=torch.uint8, device=dev),
        "opp_hist": torch.zeros((n, OPP_COUNT_3P, OPP_HIST_DIM), dtype=torch.float32, device=dev),
        "count_target": torch.zeros((n, OPP_COUNT_3P, SANMA27_COUNT), dtype=torch.int64, device=dev),
        "count_support": torch.zeros((n, OPP_COUNT_3P, SANMA27_COUNT, 5), dtype=torch.uint8, device=dev),
        "wait_target": torch.zeros((n, OPP_COUNT_3P, SANMA27_COUNT), dtype=torch.float32, device=dev),
        "tenpai_target": torch.zeros((n, OPP_COUNT_3P), dtype=torch.float32, device=dev),
        "shanten_target": torch.zeros((n, OPP_COUNT_3P), dtype=torch.int64, device=dev),
        "shanten_valid": torch.zeros((n, OPP_COUNT_3P), dtype=torch.uint8, device=dev),
        "ron_target": torch.zeros((n, max_k, OPP_COUNT_3P), dtype=torch.float32, device=dev),
        "ron_valid": torch.zeros((n, max_k, OPP_COUNT_3P), dtype=torch.uint8, device=dev),
        "shape_target": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 7), dtype=torch.float32, device=dev),
        "shape_valid": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 7), dtype=torch.uint8, device=dev),
        "base_win_target": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=torch.float32, device=dev),
        "base_win_valid": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=torch.uint8, device=dev),
        "yaku_target": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2, 35), dtype=torch.float32, device=dev),
        "yaku_valid": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2, 35), dtype=torch.uint8, device=dev),
        "han_target": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=torch.int64, device=dev),
        "han_valid": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=torch.uint8, device=dev),
        "fu_target": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=torch.int64, device=dev),
        "fu_valid": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=torch.uint8, device=dev),
        "inverse_probability": torch.zeros((n,), dtype=torch.float32, device=dev),
    }

    if n > 0:
        kernel = _get_sanma_kernel()
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        with cp.cuda.Device(dev_idx), cp.cuda.ExternalStream(stream_ptr):
            args = (
                cp.from_dlpack(d_h),
                cp.from_dlpack(d_sp),
                cp.from_dlpack(d_ev),
                cp.from_dlpack(d_evo),
                cp.from_dlpack(d_var),
                cp.from_dlpack(d_varo),
                np.int32(n),
                np.int32(max_l),
                np.int32(max_k),
                np.int32(sm_int),
                np.int32(win),
                cp.from_dlpack(out["tiles"]),
                cp.from_dlpack(out["global_ctx"]),
                cp.from_dlpack(out["opp_ctx"]),
                cp.from_dlpack(out["events"]),
                cp.from_dlpack(out["event_valid"]),
                cp.from_dlpack(out["prefix"]),
                cp.from_dlpack(out["candidates"]),
                cp.from_dlpack(out["candidate_valid"]),
                cp.from_dlpack(out["opp_hist"]),
                cp.from_dlpack(out["count_target"]),
                cp.from_dlpack(out["count_support"]),
                cp.from_dlpack(out["wait_target"]),
                cp.from_dlpack(out["tenpai_target"]),
                cp.from_dlpack(out["shanten_target"]),
                cp.from_dlpack(out["shanten_valid"]),
                cp.from_dlpack(out["ron_target"]),
                cp.from_dlpack(out["ron_valid"]),
                cp.from_dlpack(out["shape_target"]),
                cp.from_dlpack(out["shape_valid"]),
                cp.from_dlpack(out["base_win_target"]),
                cp.from_dlpack(out["base_win_valid"]),
                cp.from_dlpack(out["yaku_target"]),
                cp.from_dlpack(out["yaku_valid"]),
                cp.from_dlpack(out["han_target"]),
                cp.from_dlpack(out["han_valid"]),
                cp.from_dlpack(out["fu_target"]),
                cp.from_dlpack(out["fu_valid"]),
                cp.from_dlpack(out["inverse_probability"]),
            )
            kernel((n,), (64,), args)

    for bk in (
        "candidate_valid",
        "count_support",
        "shanten_valid",
        "ron_valid",
        "shape_valid",
        "base_win_valid",
        "yaku_valid",
        "han_valid",
        "fu_valid",
    ):
        out[bk] = out[bk].bool()
    sv_b = out["shanten_valid"]
    out["count_valid"] = sv_b.unsqueeze(-1).expand(n, OPP_COUNT_3P, SANMA27_COUNT)
    out["wait_valid"] = sv_b.unsqueeze(-1).expand(n, OPP_COUNT_3P, SANMA27_COUNT)
    out["tenpai_valid"] = sv_b
    if compact:
        for k in _COMPACT_F16_KEYS:
            out[k] = out[k].to(dtype=torch.float16)
        for k in _COMPACT_BOOL_KEYS:
            out[k] = out[k].bool()
        for k in _COMPACT_U8_KEYS:
            out[k] = out[k].to(dtype=torch.uint8)
    return out


def verify_cuda_decode_v5_sanma_parity(
    headers: np.ndarray,
    var_blobs: list[bytes],
    ev_blobs: list[bytes],
    *,
    style_prior: np.ndarray | None = None,
    style_mode: str = "live",
    window: int = DEFAULT_WINDOW_SANMA,
    atol: float = 1e-5,
) -> dict[str, float]:
    """Verify CuPy CUDA decoded tensors match pure-NumPy `CompactV5SanmaCodec` on every key."""
    cpu = CompactV5SanmaCodec().decode(
        headers, var_blobs, ev_blobs, style_prior=style_prior, style_mode=style_mode, window=window, as_torch=False
    )
    gpu = decode_compact_v5_sanma_cuda(
        headers, var_blobs, ev_blobs, style_prior=style_prior, style_mode=style_mode, window=window
    )
    diffs: dict[str, float] = {}
    for k, ref in cpu.items():
        got = gpu[k].detach().cpu().numpy()
        if ref.dtype == np.bool_ or np.issubdtype(ref.dtype, np.integer):
            if not np.array_equal(ref, got):
                mism = int(np.sum(ref != got))
                raise AssertionError(f"CUDA V5-Sanma parity mismatch on integer/bool key {k!r}: {mism} diffs")
            diffs[k] = 0.0
        else:
            err = float(np.max(np.abs(ref.astype(np.float32) - got.astype(np.float32)))) if ref.size else 0.0
            diffs[k] = err
            if err > atol:
                raise AssertionError(f"CUDA V5-Sanma parity mismatch on float key {k!r}: max_err={err:.6e} > {atol}")
    return diffs
