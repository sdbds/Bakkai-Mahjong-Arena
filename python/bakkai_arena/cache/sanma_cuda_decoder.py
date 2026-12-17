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
    GLOBAL_CTX_SANMA_V62_DIM,
    HEADER_V5_SANMA_BYTES,
    OPP_COUNT_3P,
    OPP_CTX_SANMA_DIM,
    OPP_CTX_SANMA_V62_DIM,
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
def _get_sanma_kernels() -> tuple[Any, Any, Any, Any]:
    if not (_HAS_TORCH and _HAS_CUPY):
        raise ImportError("CUDA CompactV5-Sanma decoding requires `torch` and `cupy`.")
    mod = cp.RawModule(code=_ksrc.CUDA_KERNEL_V5_SANMA_SRC, options=("--std=c++14",))
    return (
        mod.get_function("decode_compact_v5_sanma_fp32_kernel"),
        mod.get_function("decode_compact_v5_sanma_compact_kernel"),
        mod.get_function("decode_compact_v5_sanma_v62_fp32_kernel"),
        mod.get_function("decode_compact_v5_sanma_v62_compact_kernel"),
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


def _count_events_csr(ev_data_np: np.ndarray, ev_offs_np: np.ndarray) -> int:
    max_l = 1
    n = max(0, int(ev_offs_np.shape[0]) - 1)
    mv = memoryview(ev_data_np).cast("B")
    total = len(mv)
    for i in range(n):
        s = int(ev_offs_np[i])
        e = int(ev_offs_np[i + 1])
        if s > e or e > total:
            raise ValueError(f"CSR ev_offs[{i}]={s}..{e} out of range [0, {total}]")
        if e > s:
            cnt = _count_events_in_buffer(mv[s:e], e - s)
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


def _as_u8_tensor(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        return val.to(dtype=torch.uint8) if val.dtype != torch.uint8 else val
    arr = np.asarray(val, dtype=np.uint8)
    if not arr.flags.writeable:
        arr = arr.copy()
    return torch.from_numpy(np.ascontiguousarray(arr))


def _as_i32_tensor(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        return val.to(dtype=torch.int32) if val.dtype != torch.int32 else val
    arr = np.asarray(val, dtype=np.int32)
    if not arr.flags.writeable:
        arr = arr.copy()
    return torch.from_numpy(np.ascontiguousarray(arr))


def _as_u32_as_i32_tensor(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        if val.dtype == torch.bool or val.is_floating_point() or val.is_complex():
            raise ValueError(f"CSR offset tensor must have integer dtype, got {val.dtype}")
        if val.dtype == torch.int32:
            return val
        if val.dtype == torch.uint32:
            return val.contiguous().view(torch.int32)
        if val.dtype in (torch.int64, torch.uint64):
            v_cpu = val.detach().cpu().numpy()
            if v_cpu.size > 0 and (int(v_cpu.min()) < 0 or int(v_cpu.max()) > 0xFFFF_FFFF):
                raise ValueError("CSR offset tensor values out of uint32 range [0, 2^32 - 1]")
            arr_u32 = np.ascontiguousarray(v_cpu, dtype=np.uint32)
            return torch.from_numpy(arr_u32.view(np.int32)).to(device=val.device)
        if val.dtype in (torch.int8, torch.int16) and val.numel() > 0:
            if int(val.detach().amin().item()) < 0:
                raise ValueError("CSR offset tensor values out of uint32 range [0, 2^32 - 1]")
        return val.to(dtype=torch.int32)
    arr_raw = np.asarray(val)
    if arr_raw.dtype == np.bool_ or not np.issubdtype(arr_raw.dtype, np.integer):
        raise ValueError(f"CSR offset array must have integer dtype, got {arr_raw.dtype}")
    if arr_raw.size > 0 and arr_raw.dtype != np.uint32:
        if int(arr_raw.min()) < 0 or int(arr_raw.max()) > 0xFFFF_FFFF:
            raise ValueError("CSR offset array values out of uint32 range [0, 2^32 - 1]")
    arr = np.asarray(arr_raw, dtype=np.uint32)
    if not arr.flags.writeable:
        arr = arr.copy()
    return torch.from_numpy(np.ascontiguousarray(arr).view(np.int32))


def decode_compact_v5_sanma_cuda(
    headers: np.ndarray | dict[str, Any],
    var_blobs: list[bytes] | str | Any = None,
    ev_blobs: list[bytes] | None = None,
    *,
    style_prior: np.ndarray | None = None,
    style_mode: str = "live",
    window: int | None = None,
    schema_version: int | None = None,
    device: str | Any = "cuda",
    compact: bool = False,
    compact_width_pad: int | None = None,
    return_predecoded_events: bool = False,
    drop_raw_events: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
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
            packed_win = int(raw["window"]) if raw.get("window") is not None else None
            win = (
                packed_win
                if (window is None and packed_win is not None)
                else (DEFAULT_WINDOW_SANMA if window is None else int(window))
            )
            if win < 1:
                raise ValueError(f"window must be >= 1, got {win}")
            # H2: Clamped raw_ev_counts are invalid if caller requests a LARGER window than packed_win.
            # M1: compact_ev_counts is evaluated after raw_max_l is known so packed_win=None with
            # raw_max_l > win does not trust untruncated counts.
            trust_raw_ev_counts = packed_win is None or win <= packed_win
            trust_compact_ev_counts = False

            hdr_t = _as_u8_tensor(raw["header_bytes"])
            if hdr_t.ndim != 2 or int(hdr_t.shape[1]) != HEADER_V5_SANMA_BYTES:
                raise ValueError(
                    f"header_bytes must have shape [N, {HEADER_V5_SANMA_BYTES}], got {tuple(hdr_t.shape)}"
                )
            n = int(hdr_t.shape[0])
            is_csr_dict = ("ev_offs" in raw) and ("var_offs" in raw)

            if is_csr_dict:
                ev_t = _as_u8_tensor(raw["ev_bytes"])
                ev_o_t = _as_u32_as_i32_tensor(raw["ev_offs"])
                var_t = _as_u8_tensor(raw["var_bytes"])
                var_o_t = _as_u32_as_i32_tensor(raw["var_offs"])
                if ev_t.ndim != 1:
                    raise ValueError(f"CSR ev_bytes must be 1D, got {tuple(ev_t.shape)}")
                if var_t.ndim != 1:
                    raise ValueError(f"CSR var_bytes must be 1D, got {tuple(var_t.shape)}")
                if ev_o_t.ndim != 1 or int(ev_o_t.shape[0]) != n + 1:
                    raise ValueError(f"CSR ev_offs must have shape [{n + 1}], got {tuple(ev_o_t.shape)}")
                if var_o_t.ndim != 1 or int(var_o_t.shape[0]) != n + 1:
                    raise ValueError(f"CSR var_offs must have shape [{n + 1}], got {tuple(var_o_t.shape)}")
                if int(ev_t.numel()) > 0xFFFF_FFFF:
                    raise ValueError(f"CSR ev_bytes exceeds uint32 limit ({int(ev_t.numel())} bytes)")
                if int(var_t.numel()) > 0xFFFF_FFFF:
                    raise ValueError(f"CSR var_bytes exceeds uint32 limit ({int(var_t.numel())} bytes)")
                # H2: Pass CSR byte capacities via `ev_stride`/`var_stride` (reinterpreted as uint32_t in CUDA)
                # so pre-transferred GPU-resident CSR tensors are always bounds-clamped inside the kernel.
                ev_stride = int(ev_t.numel())
                var_stride = int(var_t.numel())
                if n > 0:
                    if ev_o_t.device.type == "cpu":
                        eo_np = ev_o_t.numpy().view(np.uint32)
                        if int(eo_np[-1]) > int(ev_t.numel()) or bool((eo_np[1:] < eo_np[:-1]).any()):
                            raise ValueError("CSR ev_offs out of range or non-monotonic")
                    if var_o_t.device.type == "cpu":
                        vo_np = var_o_t.numpy().view(np.uint32)
                        if int(vo_np[-1]) > int(var_t.numel()) or bool((vo_np[1:] < vo_np[:-1]).any()):
                            raise ValueError("CSR var_offs out of range or non-monotonic")

                    if trust_raw_ev_counts and "max_raw_ev_count" in raw:
                        raw_max_l = int(raw["max_raw_ev_count"])
                    elif trust_raw_ev_counts and "raw_ev_counts" in raw:
                        rec = raw["raw_ev_counts"]
                        if isinstance(rec, torch.Tensor) and rec.device.type != "cpu":
                            raise ValueError("raw_ev_counts must stay on CPU (or provide scalar max_raw_ev_count)")
                        raw_max_l = int(rec.max().item()) if isinstance(rec, torch.Tensor) else int(np.max(rec))
                    else:
                        ev_np = ev_t.detach().cpu().contiguous().numpy()
                        eo_np = ev_o_t.detach().cpu().numpy().view(np.uint32)
                        if int(eo_np[-1]) > int(ev_np.size) or bool((eo_np[1:] < eo_np[:-1]).any()):
                            raise ValueError("CSR ev_offs out of range or non-monotonic")
                        raw_max_l = _count_events_csr(ev_np, eo_np)
                    max_l = max(1, min(raw_max_l, win))
                    trust_compact_ev_counts = (
                        (packed_win is not None and win == packed_win)
                        or (packed_win is None and raw_max_l <= win)
                    )

                    if "max_cand_width" in raw:
                        max_k = max(1, int(raw["max_cand_width"]))
                    elif "cand_widths" in raw:
                        cw = raw["cand_widths"]
                        if isinstance(cw, torch.Tensor) and cw.device.type != "cpu":
                            raise ValueError("cand_widths must stay on CPU (or provide scalar max_cand_width)")
                        max_k = max(1, int(cw.max().item()) if isinstance(cw, torch.Tensor) else int(np.max(cw)))
                    else:
                        vo_np = var_o_t.detach().cpu().numpy().view(np.uint32)
                        var_np = var_t.detach().cpu().numpy()
                        if int(vo_np[-1]) > int(var_np.size) or bool((vo_np[1:] < vo_np[:-1]).any()):
                            raise ValueError("CSR var_offs out of range or non-monotonic")
                        nz = vo_np[1:] > vo_np[:-1]
                        max_k = max(1, int(var_np[vo_np[:-1][nz]].max())) if bool(nz.any()) else 1
                else:
                    max_l, max_k = 1, 1

                d_ev = (
                    ev_t.to(device=dev, non_blocking=True).contiguous()
                    if ev_t.numel() > 0
                    else torch.zeros((1,), dtype=torch.uint8, device=dev)
                )
                d_evo = ev_o_t.to(device=dev, non_blocking=True).contiguous()
                d_var = (
                    var_t.to(device=dev, non_blocking=True).contiguous()
                    if var_t.numel() > 0
                    else torch.zeros((1,), dtype=torch.uint8, device=dev)
                )
                d_varo = var_o_t.to(device=dev, non_blocking=True).contiguous()
            else:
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

                    if trust_raw_ev_counts and "max_raw_ev_count" in raw:
                        raw_max_l = int(raw["max_raw_ev_count"])
                    elif trust_raw_ev_counts and "raw_ev_counts" in raw:
                        rec = raw["raw_ev_counts"]
                        if isinstance(rec, torch.Tensor) and rec.device.type != "cpu":
                            raise ValueError("raw_ev_counts must stay on CPU (or provide scalar max_raw_ev_count)")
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
                    trust_compact_ev_counts = (
                        (packed_win is not None and win == packed_win)
                        or (packed_win is None and raw_max_l <= win)
                    )

                    if "max_cand_width" in raw:
                        max_k = max(1, int(raw["max_cand_width"]))
                    elif "cand_widths" in raw:
                        cw = raw["cand_widths"]
                        if isinstance(cw, torch.Tensor) and cw.device.type != "cpu":
                            raise ValueError("cand_widths must stay on CPU (or provide scalar max_cand_width)")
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

                d_ev = ev_t.to(device=dev, non_blocking=True).contiguous()
                d_evl = ev_l_t.to(device=dev, non_blocking=True).contiguous()
                d_var = var_t.to(device=dev, non_blocking=True).contiguous()
                d_varl = var_l_t.to(device=dev, non_blocking=True).contiguous()

            sp_u8 = raw.get("style_prior_bytes")
            if style_mode == "prior":
                if sp_u8 is None:
                    raise ValueError("style_mode='prior' requires style_prior_bytes")
                sp_t = _as_u8_tensor(sp_u8)
                if sp_t.ndim != 2 or tuple(sp_t.shape) != (n, STYLE_PRIOR_SANMA_BYTES):
                    raise ValueError(
                        f"style_prior_bytes must have shape ({n}, {STYLE_PRIOR_SANMA_BYTES}), got {tuple(sp_t.shape)}"
                    )
                d_sp = sp_t.to(device=dev, non_blocking=True).contiguous()
            else:
                d_sp = None

            d_h = hdr_t.to(device=dev, non_blocking=True).contiguous()
            if schema_version is not None:
                v62 = int(schema_version) >= 3
            elif raw.get("schema_version") is not None:
                v62 = int(raw["schema_version"]) >= 3
            elif n > 0:
                if hdr_t.device.type == "cpu":
                    v62_flags = (hdr_t[:, 204] & 0x08) != 0
                    v62 = bool(v62_flags[0].item())
                    if bool((v62_flags != v62).any().item()):
                        raise ValueError("mixed V6.1 and V6.2 rows in single Sanma CUDA decode batch")
                else:
                    v62 = bool((int(hdr_t[0, 204].item()) & 0x08) != 0)
            else:
                v62 = False
            if v62 and n > 0 and hdr_t.device.type == "cpu":
                if not bool(((hdr_t[:, 204] & 0x0C) == 0x0C).all().item()):
                    raise ValueError("schema_version=3 requested on headers missing V6.2 score/schema bits")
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
            if schema_version is not None:
                v62 = int(schema_version) >= 3
            elif n > 0:
                v62_flags = (h_arr[:, 204] & 0x08) != 0
                v62 = bool(v62_flags[0])
                if bool((v62_flags != v62).any()):
                    raise ValueError("mixed V6.1 and V6.2 rows in single Sanma CUDA decode batch")
            else:
                v62 = False
            if v62 and n > 0:
                if not bool(((h_arr[:, 204] & 0x0C) == 0x0C).all()):
                    raise ValueError("schema_version=3 requested on headers missing V6.2 score/schema bits")
            d_h = torch.from_numpy(h_arr).to(device=dev, non_blocking=True)

            if style_mode == "prior":
                if style_prior is None:
                    raise ValueError("style_mode='prior' requires style_prior")
                sp_arr = np.ascontiguousarray(style_prior).view(np.uint8).reshape(n, STYLE_PRIOR_SANMA_BYTES)
                if not sp_arr.flags.writeable:
                    sp_arr = sp_arr.copy()
                d_sp = torch.from_numpy(sp_arr).to(device=dev, non_blocking=True)
            else:
                d_sp = None

            ev_offs = np.empty(n + 1, dtype=np.uint32)
            var_offs = np.empty(n + 1, dtype=np.uint32)
            ev_offs[0] = 0
            var_offs[0] = 0
            if n > 0:
                ev_lens64 = np.fromiter((len(b) for b in ev_blobs), dtype=np.uint64, count=n)
                var_lens64 = np.fromiter((len(b) for b in var_blobs), dtype=np.uint64, count=n)
                if int(ev_lens64.sum()) > 0xFFFF_FFFF:
                    raise ValueError(f"CSR ev_blobs payload exceeds uint32 limit ({int(ev_lens64.sum())} bytes)")
                if int(var_lens64.sum()) > 0xFFFF_FFFF:
                    raise ValueError(f"CSR var_blobs payload exceeds uint32 limit ({int(var_lens64.sum())} bytes)")
                np.cumsum(ev_lens64.astype(np.uint32, copy=False), out=ev_offs[1:])
                np.cumsum(var_lens64.astype(np.uint32, copy=False), out=var_offs[1:])
            # Writable bytearray join avoids PyTorch non-writable buffer warning and extra copy.
            ev_buf = bytearray().join(ev_blobs)
            var_buf = bytearray().join(var_blobs)
            ev_stride = len(ev_buf)
            var_stride = len(var_buf)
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

        # Exact kernel argument order (28 output slots; optional nullptr slots skip dense VRAM allocation).
        # - shape_valid uses compact 1-ch [N, 2, 29] expanded to [N, 2, 29, 7] (stride-0).
        # - yaku_valid is omitted (nullptr) and aliased as stride-0 expand of han_valid (unlocking
        #   35x faster `_yaku_decision_mean_compact_sanma`).
        # - In compact=True mode, han_valid is omitted (nullptr) and aliased directly to bool base_win_target.
        # L5 + P0 #3: Allocate raw `events`/`event_valid` OUTSIDE the monolithic `arena` whenever
        # `drop_raw_events=True`: if `not return_predecoded_events`, omit allocation entirely (nullptr);
        # if `return_predecoded_events`, use a dedicated temporary buffer freed immediately after compaction.
        g_dim = GLOBAL_CTX_SANMA_V62_DIM if v62 else GLOBAL_CTX_SANMA_DIM
        oc_dim = OPP_CTX_SANMA_V62_DIM if v62 else OPP_CTX_SANMA_DIM
        separate_ev_buf = bool(drop_raw_events and return_predecoded_events and n > 0)
        omit_ev_buf = bool(drop_raw_events and (not return_predecoded_events))
        ev_spec_shp = None if (omit_ev_buf or separate_ev_buf) else (n, max_l, EVENT_SANMA_DIM)
        evv_spec_shp = None if (omit_ev_buf or separate_ev_buf) else (n, max_l)
        pref_spec_shp = None if v62 else (n, PREFIX_SANMA_DIM)

        specs: tuple[tuple[str, tuple[int, ...] | None, Any, int], ...] = (
            ("tiles", (n, OPP_COUNT_3P, SANMA27_COUNT, TILE_SANMA_DIM), feat_dt, feat_sz),
            ("global_ctx", (n, g_dim), feat_dt, feat_sz),
            ("opp_ctx", (n, OPP_COUNT_3P, oc_dim), feat_dt, feat_sz),
            ("events", ev_spec_shp, feat_dt, feat_sz),
            ("event_valid", evv_spec_shp, flag_dt, flag_sz),
            ("prefix", pref_spec_shp, feat_dt, feat_sz),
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
            ("_shape_valid_1", (n, OPP_COUNT_3P, SANMA29_COUNT), torch.bool, 1),
            ("base_win_target", (n, OPP_COUNT_3P, SANMA29_COUNT, 2), flag_dt, flag_sz),
            ("base_win_valid", (n, OPP_COUNT_3P, SANMA29_COUNT, 2), torch.bool, 1),
            ("yaku_target", (n, OPP_COUNT_3P, SANMA29_COUNT, 2, 35), flag_dt, flag_sz),
            ("_yaku_valid_skip", None, torch.bool, 0),
            ("han_target", (n, OPP_COUNT_3P, SANMA29_COUNT, 2), idx_dt, idx_sz),
            ("_han_valid_skip" if compact else "han_valid", None if compact else (n, OPP_COUNT_3P, SANMA29_COUNT, 2), torch.bool, 0 if compact else 1),
            ("fu_target", (n, OPP_COUNT_3P, SANMA29_COUNT, 2), idx_dt, idx_sz),
            ("fu_valid", (n, OPP_COUNT_3P, SANMA29_COUNT, 2), torch.bool, 1),
            ("inverse_probability", (n,), torch.float32, 4),
        )

        cur_off = 0
        layout_offs: list[tuple[str, tuple[int, ...] | None, Any, int, int]] = []
        for name, shp, dt, elem_sz in specs:
            if shp is None:
                layout_offs.append((name, None, dt, 0, 0))
                continue
            cur_off = (cur_off + 15) & ~15
            nbytes = int(np.prod(shp)) * elem_sz
            layout_offs.append((name, shp, dt, cur_off, nbytes))
            cur_off += nbytes

        arena = torch.zeros((cur_off,), dtype=torch.uint8, device=dev) if cur_off > 0 else torch.empty((0,), dtype=torch.uint8, device=dev)
        out: dict[str, Any] = {}
        arena_base_ptr = int(arena.data_ptr())
        out_ptrs: list[int] = []
        ev_tmp_events = None
        ev_tmp_valid = None
        if separate_ev_buf:
            ev_tmp_events = torch.zeros((n, max_l, EVENT_SANMA_DIM), dtype=feat_dt, device=dev)
            ev_tmp_valid = torch.zeros((n, max_l), dtype=flag_dt, device=dev)
        for name, shp, dt, off, nbytes in layout_offs:
            if shp is None:
                if separate_ev_buf and name == "events":
                    out_ptrs.append(int(ev_tmp_events.data_ptr()))
                elif separate_ev_buf and name == "event_valid":
                    out_ptrs.append(int(ev_tmp_valid.data_ptr()))
                else:
                    out_ptrs.append(0)
                continue
            sl = arena[off : off + nbytes]
            out[name] = sl.view(dt).reshape(shp)
            out_ptrs.append(arena_base_ptr + off)

        if n > 0:
            k_fp32, k_compact, k_v62_fp32, k_v62_compact = _get_sanma_kernels()
            if v62:
                kernel = k_v62_compact if compact else k_v62_fp32
            else:
                kernel = k_compact if compact else k_fp32
            pt_stream = torch.cuda.current_stream(dev)
            ev_stride_arg = np.int32(ev_stride if ev_stride < 0x8000_0000 else ev_stride - 0x1_0000_0000)
            var_stride_arg = np.int32(var_stride if var_stride < 0x8000_0000 else var_stride - 0x1_0000_0000)
            with cp.cuda.Device(dev_idx), _get_ext_stream(dev_idx, pt_stream):
                args = (
                    int(d_h.data_ptr()),
                    0 if d_sp is None else int(d_sp.data_ptr()),
                    int(d_ev.data_ptr()),
                    0 if d_evo is None else int(d_evo.data_ptr()),
                    0 if d_evl is None else int(d_evl.data_ptr()),
                    ev_stride_arg,
                    int(d_var.data_ptr()),
                    0 if d_varo is None else int(d_varo.data_ptr()),
                    0 if d_varl is None else int(d_varl.data_ptr()),
                    var_stride_arg,
                    np.int32(n),
                    np.int32(max_l),
                    np.int32(max_k),
                    np.int32(sm_int),
                    np.int32(win),
                    *out_ptrs,
                )
                kernel((n,), (64,), args)

        shape_v1 = out.pop("_shape_valid_1")
        out["shape_valid"] = shape_v1.unsqueeze(-1).expand(n, OPP_COUNT_3P, SANMA29_COUNT, 7)
        if compact:
            out["han_valid"] = out["base_win_target"]
        out["yaku_valid"] = out["han_valid"].unsqueeze(-1).expand(n, OPP_COUNT_3P, SANMA29_COUNT, 2, 35)
        sv_b = out["shanten_valid"]
        out["count_valid"] = _get_one_bool(dev).expand(n, OPP_COUNT_3P, SANMA27_COUNT)
        out["wait_valid"] = sv_b.unsqueeze(-1).expand(n, OPP_COUNT_3P, SANMA27_COUNT)
        out["tenpai_valid"] = sv_b
        if return_predecoded_events:
            from defense_reader.event_state_sanma import (
                EVENT_STATE_SANMA_FIELDS,
                compact_events_sanma,
                event_state_v6_sanma,
            )

            if n == 0:
                eff_w = max(1, int(compact_width_pad)) if compact_width_pad is not None else 1
                predecoded = dict(
                    ev_c=torch.empty((0, eff_w, EVENT_SANMA_DIM), dtype=torch.float32, device=dev),
                    ev_v_c=torch.empty((0, eff_w), dtype=torch.bool, device=dev),
                    after_draw=torch.empty((0, eff_w), dtype=torch.bool, device=dev),
                    at_draw=torch.empty((0,), dtype=torch.bool, device=dev),
                    after_call=torch.empty((0, eff_w), dtype=torch.bool, device=dev),
                    after_kita=torch.empty((0, eff_w), dtype=torch.bool, device=dev),
                    event_state_sanma=torch.empty(
                        (0, eff_w, len(EVENT_STATE_SANMA_FIELDS)), dtype=torch.float32, device=dev
                    ),
                )
            else:
                ev_src = ev_tmp_events if separate_ev_buf else out["events"]
                ev_v = ev_tmp_valid if separate_ev_buf else out["event_valid"]
                ev_f = ev_src.float()
                req_comp_w: int | None = None
                if is_packed_dict and trust_compact_ev_counts and "compact_ev_counts" in raw:
                    cec = raw["compact_ev_counts"]
                    if isinstance(cec, torch.Tensor):
                        if cec.device.type == "cpu":
                            req_comp_w = max(1, int(cec.max().item()))
                    else:
                        req_comp_w = max(1, int(np.max(cec)))
                if compact_width_pad is not None:
                    pad_w = max(1, int(compact_width_pad))
                    if req_comp_w is None:
                        req_comp_w = max(1, int((ev_v.bool() & ~(ev_f[..., 3] > 0.5)).sum(1).amax().item()))
                    # H1: Match V4 pad-floor semantics (never silently truncate trailing non-Draw events!).
                    eff_w = max(req_comp_w, pad_w)
                else:
                    eff_w = req_comp_w
                ev_c, ev_v_c, after_draw, at_draw, after_call, after_kita = compact_events_sanma(
                    ev_f, ev_v, eff_w
                )
                del ev_f, ev_src, ev_tmp_events, ev_tmp_valid
                es_sanma = (
                    event_state_v6_sanma(
                        ev_c,
                        None,
                        ev_v_c,
                        after_call=after_call,
                        after_kita=after_kita,
                        kita_kakan_passed=True,
                        rule_kita_ron=(out["global_ctx"][:, 21] > 0.5),
                    )
                    if v62
                    else event_state_v6_sanma(
                        ev_c, out["prefix"].float(), ev_v_c, after_call=after_call, after_kita=after_kita
                    )
                )
                predecoded = dict(
                    ev_c=ev_c,
                    ev_v_c=ev_v_c,
                    after_draw=after_draw,
                    at_draw=at_draw,
                    after_call=after_call,
                    after_kita=after_kita,
                    event_state_sanma=es_sanma,
                )
            if drop_raw_events:
                out.pop("events", None)
                out.pop("event_valid", None)
            return out, predecoded
        if drop_raw_events:
            out.pop("events", None)
            out.pop("event_valid", None)
        return out


def verify_cuda_decode_v5_sanma_parity(
    headers: np.ndarray,
    var_blobs: list[bytes],
    ev_blobs: list[bytes],
    *,
    style_prior: np.ndarray | None = None,
    style_mode: str = "live",
    window: int = DEFAULT_WINDOW_SANMA,
    schema_version: int | None = None,
    compact: bool = False,
    atol: float = 1e-5,
) -> dict[str, float]:
    """Verify CuPy CUDA decoded tensors match pure-NumPy `CompactV5SanmaCodec` on every key."""
    cpu = CompactV5SanmaCodec().decode(
        headers,
        var_blobs,
        ev_blobs,
        style_prior=style_prior,
        style_mode=style_mode,
        window=window,
        schema_version=schema_version,
        as_torch=False,
    )
    if compact:
        for k in _COMPACT_F16_KEYS:
            if k in cpu:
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
        schema_version=schema_version,
        compact=compact,
    )
    if set(cpu.keys()) != set(gpu.keys()):
        raise AssertionError(
            f"CUDA V5-Sanma key mismatch: cpu={sorted(cpu.keys())} vs gpu={sorted(gpu.keys())}"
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
