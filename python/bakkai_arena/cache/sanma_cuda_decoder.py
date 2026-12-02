"""GPU-resident `CompactV5-Sanma` decoder using CuPy `RawKernel` + DLPack."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from . import _cuda_kernel_v5_sanma_src as _ksrc
from .sanma_codec import CompactV5SanmaCodec
from .sanma_schema import (
    CAND_SANMA_DIM,
    EVENT_SANMA_DIM,
    GLOBAL_CTX_SANMA_DIM,
    HEADER_V5_SANMA_BYTES,
    OPP_COUNT_3P,
    OPP_CTX_SANMA_DIM,
    OPP_HIST_DIM,
    PREFIX_SANMA_DIM,
    SANMA27_COUNT,
    SANMA29_COUNT,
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
                nt = b[i] & 0xF
                i += 1 + nt
            elif b0 >= 0x80:
                i += 1
            cnt += 1
        if cnt > max_l:
            max_l = cnt
    max_k = 1
    for vb in var_blobs:
        if vb and vb[0] > max_k:
            max_k = vb[0]
    return max_l, max_k


def decode_compact_v5_sanma_cuda(
    headers: np.ndarray | dict[str, Any],
    var_blobs: list[bytes] | str | Any = None,
    ev_blobs: list[bytes] | None = None,
    *,
    style_prior: np.ndarray | None = None,
    style_mode: str = "live",
    device: str | Any = "cuda",
    compact: bool = False,
) -> dict[str, Any]:
    """Decode raw `CompactV5-Sanma` bytes directly into GPU VRAM tensors via CuPy + DLPack.

    Accepts either `(headers, var_blobs, ev_blobs, ...)` or a packed raw batch dict produced by
    `ArenaSanmaLanceStorageAdapter.raw_batch` as `(raw_batch, device, compact=...)`.
    """
    if not cuda_decode_v5_sanma_available():
        raise RuntimeError("CUDA CompactV5-Sanma decoder unavailable on this host")
    if isinstance(headers, dict):
        raw = headers
        if var_blobs is not None and ev_blobs is None:
            device = var_blobs
        hdr_u8 = raw["header_bytes"]
        hdr_np = hdr_u8.detach().cpu().numpy() if isinstance(hdr_u8, torch.Tensor) else np.asarray(hdr_u8, dtype=np.uint8)
        n = int(hdr_np.shape[0])
        sp_u8 = raw.get("style_prior_bytes")
        if sp_u8 is not None:
            sp_np = sp_u8.detach().cpu().numpy() if isinstance(sp_u8, torch.Tensor) else np.asarray(sp_u8, dtype=np.uint8)
            sp_bytes = np.ascontiguousarray(sp_np, dtype=np.uint8).reshape(n * STYLE_PRIOR_SANMA_BYTES)
        else:
            sp_bytes = np.zeros(n * STYLE_PRIOR_SANMA_BYTES, dtype=np.uint8)
        h_bytes = np.ascontiguousarray(hdr_np, dtype=np.uint8).reshape(n * HEADER_V5_SANMA_BYTES)
        ev_mat = raw["ev_bytes"].detach().cpu().numpy() if isinstance(raw["ev_bytes"], torch.Tensor) else np.asarray(raw["ev_bytes"], dtype=np.uint8)
        ev_lens = raw["ev_lens"].detach().cpu().numpy() if isinstance(raw["ev_lens"], torch.Tensor) else np.asarray(raw["ev_lens"], dtype=np.int32)
        var_mat = raw["var_bytes"].detach().cpu().numpy() if isinstance(raw["var_bytes"], torch.Tensor) else np.asarray(raw["var_bytes"], dtype=np.uint8)
        var_lens = raw["var_lens"].detach().cpu().numpy() if isinstance(raw["var_lens"], torch.Tensor) else np.asarray(raw["var_lens"], dtype=np.int32)
        ev_blobs_list = [ev_mat[i, : int(ev_lens[i])].tobytes() for i in range(n)]
        var_blobs_list = [var_mat[i, : int(var_lens[i])].tobytes() for i in range(n)]
        max_l = max(1, int(raw["raw_ev_counts"].max().item())) if "raw_ev_counts" in raw else _count_events_and_cands(ev_blobs_list, var_blobs_list)[0]
        max_k = max(1, int(raw["cand_widths"].max().item())) if "cand_widths" in raw else _count_events_and_cands(ev_blobs_list, var_blobs_list)[1]
        # Packed raw batches from ArenaSanmaLanceStorageAdapter already bake style_mode into header_bytes.
        style_mode = "live"
    else:
        assert var_blobs is not None and ev_blobs is not None
        n = len(headers)
        ev_blobs_list = ev_blobs
        var_blobs_list = var_blobs
        max_l, max_k = _count_events_and_cands(ev_blobs_list, var_blobs_list)
        h_bytes = np.ascontiguousarray(headers).view(np.uint8).reshape(n * HEADER_V5_SANMA_BYTES)
        if style_prior is not None:
            sp_bytes = np.ascontiguousarray(style_prior).view(np.uint8).reshape(n * STYLE_PRIOR_SANMA_BYTES)
        else:
            sp_bytes = np.zeros(n * STYLE_PRIOR_SANMA_BYTES, dtype=np.uint8)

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
        "base_win_valid": torch.ones((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=torch.uint8, device=dev),
        "yaku_target": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2, 35), dtype=torch.float32, device=dev),
        "yaku_valid": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2, 35), dtype=torch.uint8, device=dev),
        "han_target": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=torch.int64, device=dev),
        "han_valid": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=torch.uint8, device=dev),
        "fu_target": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=torch.int64, device=dev),
        "fu_valid": torch.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=torch.uint8, device=dev),
        "inverse_probability": torch.zeros((n,), dtype=torch.float32, device=dev),
    }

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
    one_t = torch.ones((1,), dtype=torch.bool, device=dev)
    out["count_valid"] = one_t.view(1, 1, 1).expand(n, OPP_COUNT_3P, SANMA27_COUNT)
    out["wait_valid"] = one_t.view(1, 1, 1).expand(n, OPP_COUNT_3P, SANMA27_COUNT)
    out["tenpai_valid"] = one_t.view(1, 1).expand(n, OPP_COUNT_3P)
    return out


def verify_cuda_decode_v5_sanma_parity(
    headers: np.ndarray,
    var_blobs: list[bytes],
    ev_blobs: list[bytes],
    *,
    style_prior: np.ndarray | None = None,
    style_mode: str = "live",
    atol: float = 1e-5,
) -> dict[str, float]:
    """Verify CuPy CUDA decoded tensors match pure-NumPy `CompactV5SanmaCodec` on every key."""
    cpu = CompactV5SanmaCodec().decode(
        headers, var_blobs, ev_blobs, style_prior=style_prior, style_mode=style_mode, as_torch=False
    )
    gpu = decode_compact_v5_sanma_cuda(
        headers, var_blobs, ev_blobs, style_prior=style_prior, style_mode=style_mode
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
