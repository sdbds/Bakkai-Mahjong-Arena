"""GPU-resident `CompactV4` decoder using CuPy `RawKernel` + DLPack (`bakkai_arena.cache.cuda_decoder`).

Transfers raw `CompactV4` bytes (`header[214B] + ev_bytes + var_bytes`) to CUDA and
reconstructs all `CompactV4` feature & ground-truth label tensors directly in GPU VRAM
with zero extra copies and zero neural model coupling.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any
import numpy as np

from .codec import (
    _CAND_TABLE,
    _CSLOTS,
    _DIV3,
    _DIV4,
    _DIV5,
    _DIV8,
    _DIV24,
    _DIV70,
    _DORA_NEXT,
    _FACE_TO_TYPE,
    _NEAR_SRC,
    _NEAR_VALID,
    _POPCOUNT,
    _SUJI_EXISTING,
    _SUJI_P0_SRC,
    _SUJI_P0_VALID,
    _SUJI_P1_SRC,
    _SUJI_P1_VALID,
    _TILE_V6_ID_12,
    CompactV4Codec,
)
from .schema import FU_CLASSES, HEADER_V4_BYTES, HEADER_V4_DTYPE, compact_v4_layout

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


def cuda_decode_v4_available() -> bool:
    return bool(_HAS_TORCH and _HAS_CUPY and torch.cuda.is_available())


def _require_gpu_deps() -> None:
    if not _HAS_TORCH or not _HAS_CUPY:
        raise ImportError(
            "GPU CompactV4 decoding requires `torch` and `cupy`. "
            "Install them via `pip install bakkai-mahjong-arena[gpu]`."
        )


def _build_lut_blob_bytes() -> bytes:
    parts = [
        np.asarray(_FACE_TO_TYPE, dtype=np.uint8),
        np.zeros(3, dtype=np.uint8),
        np.asarray(_DORA_NEXT, dtype=np.uint8),
        np.zeros(6, dtype=np.uint8),
        np.stack(_NEAR_VALID, axis=0).astype(np.uint8).reshape(-1),
        np.stack(_NEAR_SRC, axis=0).astype(np.uint8).reshape(-1),
        _SUJI_P0_VALID.astype(np.uint8),
        _SUJI_P0_SRC.astype(np.uint8),
        _SUJI_P1_VALID.astype(np.uint8),
        _SUJI_P1_SRC.astype(np.uint8),
        _SUJI_EXISTING.astype(np.uint8),
        np.zeros(6, dtype=np.uint8),
        _DIV3.view(np.uint16),
        _DIV4.view(np.uint16),
        _DIV5.view(np.uint16),
        _DIV8.view(np.uint16),
        _DIV24.view(np.uint16),
        _DIV70.view(np.uint16),
        _CSLOTS.view(np.uint16),
        np.zeros(3, dtype=np.uint16),
        _TILE_V6_ID_12.view(np.uint16).reshape(-1),
        _CAND_TABLE.view(np.uint16).reshape(-1),
    ]
    blob = b"".join(np.ascontiguousarray(p).tobytes() for p in parts)
    assert len(blob) == 11736
    return blob


_LUT_BLOB_CPU = _build_lut_blob_bytes()
_LUT_GPU_CACHE: dict[int, Any] = {}
_LUT_CUPY_CACHE: dict[int, tuple[Any, Any]] = {}
_ONE_BOOL_CACHE: dict[int, Any] = {}
_ONE_F32_CACHE: dict[int, Any] = {}
_EXT_STREAM_CACHE: dict[tuple[int, int], Any] = {}
_EXT_STREAM_CACHE_MAX = 64
_V4_LAYOUT = None


from . import _cuda_kernel_v4_src as _ksrc  # noqa: E402


@lru_cache(maxsize=1)
def _get_decode_kernel():
    _require_gpu_deps()
    return cp.RawKernel(_ksrc.CUDA_KERNEL_SRC, "decode_compact_v4_kernel", options=("--std=c++14",))


def _dlpack_ptr(tensor) -> tuple[Any, int]:
    view = cp.from_dlpack(tensor)
    if view.data.ptr != tensor.data_ptr():
        raise RuntimeError("DLPack view did not alias PyTorch tensor memory")
    return view, int(view.device.id)


def _get_v4_layout():
    global _V4_LAYOUT
    if _V4_LAYOUT is None:
        _V4_LAYOUT = compact_v4_layout()
    return _V4_LAYOUT


def _resolve_cuda_device(device) -> Any:
    _require_gpu_deps()
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("decode_compact_v4_cuda requires a CUDA device")
    idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    return torch.device("cuda", idx)


def _get_lut_dlpack(device) -> tuple[Any, Any]:
    resolved = _resolve_cuda_device(device)
    idx = int(resolved.index)
    t = _LUT_GPU_CACHE.get(idx)
    if t is None or t.device != resolved:
        with torch.inference_mode(False), torch.no_grad():
            arr = np.frombuffer(_LUT_BLOB_CPU, dtype=np.uint8).copy()
            t = torch.from_numpy(arr).to(device=resolved, non_blocking=False)
            _LUT_GPU_CACHE[idx] = t
            _LUT_CUPY_CACHE.pop(idx, None)
    cached = _LUT_CUPY_CACHE.get(idx)
    if cached is not None and cached[0] is t:
        return cached
    view, _ = _dlpack_ptr(t)
    _LUT_CUPY_CACHE[idx] = (t, view)
    return t, view


def _get_one_bool(dev):
    resolved = _resolve_cuda_device(dev)
    idx = int(resolved.index)
    t = _ONE_BOOL_CACHE.get(idx)
    if t is None or t.device != resolved:
        with torch.inference_mode(False), torch.no_grad():
            t = _ONE_BOOL_CACHE[idx] = torch.ones((1,), dtype=torch.bool, device=resolved)
    return t


def _get_one_f32(dev):
    resolved = _resolve_cuda_device(dev)
    idx = int(resolved.index)
    t = _ONE_F32_CACHE.get(idx)
    if t is None or t.device != resolved:
        with torch.inference_mode(False), torch.no_grad():
            t = _ONE_F32_CACHE[idx] = torch.ones((1,), dtype=torch.float32, device=resolved)
    return t


def _get_ext_stream(cp_dev_id: int, pt_stream):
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


def pack_raw_v4_blobs(
    headers: np.ndarray,
    var_blobs: list[bytes | memoryview],
    ev_blobs: list[bytes | memoryview],
    *,
    max_fu: int | None = None,
    as_torch: bool = True,
) -> dict[str, Any]:
    """Pack `(headers, var_blobs, ev_blobs)` into contiguous host byte arrays/tensors + length metadata."""
    max_fu_limit = len(FU_CLASSES) - 1
    max_fu_val = max_fu_limit if max_fu is None else int(max_fu)
    if not (0 <= max_fu_val <= max_fu_limit):
        raise ValueError(f"invalid CompactV4 max_fu={max_fu_val}; expected 0..{max_fu_limit}")
    headers = np.ascontiguousarray(headers, dtype=HEADER_V4_DTYPE)
    n_rows = len(headers)
    if n_rows < 1:
        raise ValueError("cannot pack an empty CompactV4 batch")
    ev_lens = np.fromiter((len(b) for b in ev_blobs), dtype=np.int32, count=n_rows)
    var_lens = np.fromiter((len(b) for b in var_blobs), dtype=np.int32, count=n_rows)
    cand_widths = np.fromiter((b[0] if len(b) else 0 for b in var_blobs), dtype=np.int32, count=n_rows)
    raw_ev_counts = np.empty(n_rows, dtype=np.int32)
    compact_ev_counts = np.empty(n_rows, dtype=np.int32)

    max_ev_b = max(1, int(ev_lens.max()))
    max_var_b = max(1, int(var_lens.max()))
    ev_mat = np.zeros((n_rows, max_ev_b), dtype=np.uint8)
    var_mat = np.zeros((n_rows, max_var_b), dtype=np.uint8)
    check_fu_cap = max_fu_val < max_fu_limit
    popcount = _POPCOUNT

    for i in range(n_rows):
        eb = ev_blobs[i]
        el = int(ev_lens[i])
        if el:
            ev_mat[i, :el] = np.frombuffer(eb, dtype=np.uint8, count=el)
        vb = var_blobs[i]
        vl = int(var_lens[i])
        if vl:
            var_mat[i, :vl] = np.frombuffer(vb, dtype=np.uint8, count=vl)
            if check_fu_cap:
                p = 0
                w = vb[p]
                p += 1 + w
                if p < vl:
                    nr = vb[p]
                    p += 1 + nr
                    if p + 13 <= vl:
                        nnz = sum(popcount[x] for x in vb[p : p + 13])
                        p += 13 + ((nnz * 2 + 7) // 8 if nnz else 0)
                        if p < vl:
                            p += 1 + vb[p]
                            if p < vl:
                                p += 1 + 2 * vb[p]
                                if p < vl:
                                    nw = vb[p]
                                    p += 1
                                    if p + 7 * nw <= vl:
                                        for k in range(nw):
                                            fu_code = vb[p + 7 * k + 6] >> 5
                                            if fu_code <= 6 and fu_code > max_fu_val:
                                                raise ValueError(
                                                    f"CompactV4 fu_code={fu_code} exceeds manifest max_fu={max_fu_val}"
                                                )
        pos = 0
        raw_c = 0
        comp_c = 0
        while pos < el:
            b0 = eb[pos]
            raw_c += 1
            if b0 < 0x80:
                if b0 >= 0x04:
                    comp_c += 1
                pos += 1
            elif b0 < 0xC0:
                comp_c += 1
                pos += 2
            else:
                comp_c += 1
                step = 2 + (eb[pos + 1] & 0x0F) if pos + 1 < el else 2
                pos += step
        raw_ev_counts[i] = raw_c
        compact_ev_counts[i] = comp_c

    hdr_u8 = headers.view(np.uint8).reshape(n_rows, HEADER_V4_BYTES).copy()
    inv_prob = np.ascontiguousarray(headers["inverse_probability"], dtype=np.float32).copy()
    np_out = dict(
        _raw_v4=np.full((n_rows,), 2 if check_fu_cap else 1, dtype=np.uint8),
        max_fu=np.full((n_rows,), max_fu_val, dtype=np.uint8),
        header_bytes=hdr_u8,
        ev_bytes=ev_mat,
        ev_lens=ev_lens,
        var_bytes=var_mat,
        var_lens=var_lens,
        raw_ev_counts=raw_ev_counts,
        compact_ev_counts=compact_ev_counts,
        cand_widths=cand_widths,
        inverse_probability=inv_prob,
    )
    if not as_torch:
        return np_out
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required when `as_torch=True` in `pack_raw_v4_blobs`.")
    return {k: torch.from_numpy(v) for k, v in np_out.items()}


def decode_compact_v4_cuda(
    raw_batch: dict[str, Any],
    device: Any = "cuda",
    *,
    compact: bool = True,
    columns: list[str] | tuple[str, ...] | None = None,
    event_window_pad: int = 1,
    compact_width_pad: int | None = None,
    candidate_buckets: tuple[int, ...] | None = None,
    return_predecoded_events: bool = False,
    max_fu: int | None = None,
):
    """Decode a raw `CompactV4` byte batch directly on `device` using PyTorch's current CUDA stream."""
    _require_gpu_deps()
    with torch.no_grad():
        dev = _resolve_cuda_device(device)
        layout = _get_v4_layout()
        if columns is not None:
            if len(columns) == 0:
                raise ValueError("unknown CompactV4 column")
            unknown_cols = set(columns) - set(layout)
            if unknown_cols:
                raise ValueError(f"unknown CompactV4 column: {sorted(unknown_cols)}")
        selected = set(layout if columns is None else columns)
        max_fu_limit = len(FU_CLASSES) - 1

        def _as_torch_cpu(val):
            return val if isinstance(val, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(val))

        raw_batch = {k: _as_torch_cpu(v) for k, v in raw_batch.items()}
        if max_fu is not None:
            max_fu_val = int(max_fu)
        elif "max_fu" in raw_batch:
            mf_t = raw_batch["max_fu"]
            if mf_t.device.type == "cpu":
                mf_np = mf_t.numpy()
                mf_min = int(mf_np.min())
                mf_max = int(mf_np.max())
            else:
                mf_min = int(mf_t.min().item())
                mf_max = int(mf_t.max().item())
            if mf_min != mf_max:
                raise ValueError("cannot decode mixed legacy 5-class and 7-class CompactV4 rows in one batch")
            max_fu_val = mf_min
        else:
            max_fu_val = max_fu_limit
        if not (0 <= max_fu_val <= max_fu_limit):
            raise ValueError(f"invalid CompactV4 max_fu={max_fu_val}; expected 0..{max_fu_limit}")
        hdr_raw = raw_batch["header_bytes"]
        ev_raw = raw_batch["ev_bytes"]
        var_raw = raw_batch["var_bytes"]
        if hdr_raw.dtype != torch.uint8 or hdr_raw.ndim != 2 or int(hdr_raw.shape[1]) != HEADER_V4_BYTES:
            raise ValueError(
                f"header_bytes must be uint8 with shape [B, {HEADER_V4_BYTES}], "
                f"got dtype={hdr_raw.dtype}, shape={tuple(hdr_raw.shape)}"
            )
        if ev_raw.dtype != torch.uint8 or ev_raw.ndim != 2:
            raise ValueError(f"ev_bytes must be 2-D uint8, got dtype={ev_raw.dtype}, shape={tuple(ev_raw.shape)}")
        if var_raw.dtype != torch.uint8 or var_raw.ndim != 2:
            raise ValueError(f"var_bytes must be 2-D uint8, got dtype={var_raw.dtype}, shape={tuple(var_raw.shape)}")

        raw_ev_counts = raw_batch["raw_ev_counts"]
        compact_ev_counts = raw_batch["compact_ev_counts"]
        cand_widths = raw_batch["cand_widths"]
        ev_lens = raw_batch["ev_lens"]
        var_lens = raw_batch["var_lens"]
        inverse_probability = raw_batch["inverse_probability"]
        n_rows = int(hdr_raw.shape[0])
        if n_rows < 1:
            raise ValueError("cannot decode an empty CompactV4 batch")
        if int(ev_raw.shape[0]) != n_rows:
            raise ValueError(f"ev_bytes batch mismatch: expected {n_rows}, got {int(ev_raw.shape[0])}")
        if int(var_raw.shape[0]) != n_rows:
            raise ValueError(f"var_bytes batch mismatch: expected {n_rows}, got {int(var_raw.shape[0])}")
        if ev_lens.ndim != 1 or int(ev_lens.shape[0]) != n_rows:
            raise ValueError(f"ev_lens must have shape [{n_rows}], got {tuple(ev_lens.shape)}")
        if var_lens.ndim != 1 or int(var_lens.shape[0]) != n_rows:
            raise ValueError(f"var_lens must have shape [{n_rows}], got {tuple(var_lens.shape)}")
        if inverse_probability.ndim != 1 or int(inverse_probability.shape[0]) != n_rows:
            raise ValueError(
                f"inverse_probability must have shape [{n_rows}], got {tuple(inverse_probability.shape)}"
            )
        kernel = _get_decode_kernel()

        max_ev = (
            max(1, int(raw_ev_counts.numpy().max()))
            if raw_ev_counts.device.type == "cpu"
            else max(1, int(raw_batch["ev_bytes"].shape[1]))
        )
        if event_window_pad > 1:
            max_ev = -(-max_ev // event_window_pad) * event_window_pad

        max_comp = (
            max(1, int(compact_ev_counts.numpy().max()))
            if compact_ev_counts.device.type == "cpu"
            else max_ev
        )
        if compact_width_pad is not None and compact_width_pad > max_comp:
            max_comp = int(compact_width_pad)

        max_cand = max(1, int(cand_widths.numpy().max())) if cand_widths.device.type == "cpu" else 74
        if candidate_buckets:
            for b in candidate_buckets:
                if max_cand <= b:
                    max_cand = b
                    break

        hdr_gpu = hdr_raw.to(dev, non_blocking=True).contiguous()
        ev_gpu = ev_raw.to(dev, non_blocking=True).contiguous()
        ev_lens_gpu = raw_batch["ev_lens"].to(dev, dtype=torch.int32, non_blocking=True).contiguous()
        var_gpu = var_raw.to(dev, non_blocking=True).contiguous()
        var_lens_gpu = raw_batch["var_lens"].to(dev, dtype=torch.int32, non_blocking=True).contiguous()
        inv_prob_gpu = raw_batch["inverse_probability"].to(dev, dtype=torch.float32, non_blocking=True).contiguous()

        need_events = bool(selected & {"events", "event_valid"})
        need_prefix = "prefix" in selected
        need_bwin_t = bool(selected & {"base_win_target", "yaku_valid", "han_valid"})

        # Partition arena into dense (100% kernel-overwritten, no memset) followed by
        # sparse (zero-initialized via a single `.zero_()` slice).
        dense_specs: list[tuple[str, tuple[int, ...], int]] = []
        sparse_specs: list[tuple[str, tuple[int, ...], int]] = []
        if "tiles" in selected:
            dense_specs.append(("tiles", (n_rows, 3, 34, 92), 2))
        if "global_ctx" in selected:
            sparse_specs.append(("gctx", (n_rows, 36), 2))
        if "opp_ctx" in selected:
            sparse_specs.append(("octx", (n_rows, 3, 36), 2))
        if "opp_hist" in selected:
            sparse_specs.append(("ohist", (n_rows, 3, 32), 2))
        if "candidates" in selected:
            sparse_specs.append(("cand", (n_rows, max_cand, 36), 2))
        if need_prefix:
            sparse_specs.append(("prefix", (n_rows, 519), 2))
        if need_events:
            sparse_specs.append(("events", (n_rows, max_ev, 104), 2))
        if return_predecoded_events:
            sparse_specs.append(("ev_c", (n_rows, max_comp, 104), 2))
            sparse_specs.append(("ev_st", (n_rows, max_comp, 22), 2))

        dense_u8 = [
            ("count_sup", (n_rows, 3, 34, 5), "count_support" in selected),
            ("unk_red", (n_rows, 3), "unknown_red" in selected),
            ("comp_h", (n_rows,), "completed_hands" in selected),
            ("tenpai_t", (n_rows, 3), "tenpai_target" in selected),
            ("shanten_t", (n_rows, 3), "shanten_target" in selected),
            ("shanten_v", (n_rows, 3), "shanten_valid" in selected),
            ("tf", (n_rows, 3, 34), return_predecoded_events),
        ]
        for k_name, shp, needed in dense_u8:
            if needed:
                dense_specs.append((k_name, shp, 1))

        sparse_u8 = [
            ("cand_val", (n_rows, max_cand), "candidate_valid" in selected),
            ("ron_t", (n_rows, max_cand, 3), "ron_target" in selected),
            ("ron_v", (n_rows, max_cand, 3), "ron_valid" in selected),
            ("count_t", (n_rows, 3, 34), "count_target" in selected),
            ("wait_t", (n_rows, 3, 34), "wait_target" in selected),
            ("bwin_t", (n_rows, 3, 37, 2), need_bwin_t),
            ("yaku_t", (n_rows, 3, 37, 2, 35), "yaku_target" in selected),
            ("shape_t", (n_rows, 3, 37, 7), "shape_target" in selected),
            ("shape_v", (n_rows, 3, 37), "shape_valid" in selected),
            ("han_t", (n_rows, 3, 37, 2), "han_target" in selected),
            ("fu_t", (n_rows, 3, 37, 2), "fu_target" in selected),
            ("fu_v", (n_rows, 3, 37, 2), "fu_valid" in selected),
        ]
        for k_name, shp, needed in sparse_u8:
            if needed:
                sparse_specs.append((k_name, shp, 1))
        if need_events:
            sparse_specs.append(("ev_val", (n_rows, max_ev), 1))
        if return_predecoded_events:
            for k_name, shp in (
                ("ev_vc", (n_rows, max_comp)),
                ("ad", (n_rows, max_comp)),
                ("ac", (n_rows, max_comp)),
                ("atd", (n_rows,)),
                ("ck", (n_rows,)),
                ("ank_ck", (n_rows,)),
                ("ck_face", (n_rows,)),
                ("kan_actor", (n_rows, 3)),
                ("disc_resp", (n_rows,)),
                ("disc_face", (n_rows,)),
                ("disc_actor", (n_rows, 3)),
                ("intr", (n_rows, 3)),
                ("unintr", (n_rows, 3)),
            ):
                sparse_specs.append((k_name, shp, 1))

        offsets_arena: list[tuple[str, tuple[int, ...], int, int, int]] = []
        cur_off = 0
        for k_name, shp, elem_sz in dense_specs:
            if elem_sz == 2:
                cur_off = (cur_off + 15) & ~15
            n_bytes = int(np.prod(shp)) * elem_sz
            offsets_arena.append((k_name, shp, elem_sz, cur_off, n_bytes))
            cur_off += n_bytes
        zero_start = (cur_off + 15) & ~15
        cur_off = zero_start
        for k_name, shp, elem_sz in sparse_specs:
            if elem_sz == 2:
                cur_off = (cur_off + 15) & ~15
            n_bytes = int(np.prod(shp)) * elem_sz
            offsets_arena.append((k_name, shp, elem_sz, cur_off, n_bytes))
            cur_off += n_bytes

        arena = torch.empty((max(1, cur_off),), dtype=torch.uint8, device=dev)
        if cur_off > zero_start:
            arena[zero_start:cur_off].zero_()
        bufs: dict[str, Any] = {}
        for k_name, shp, elem_sz, off, n_bytes in offsets_arena:
            sl = arena[off : off + n_bytes]
            bufs[k_name] = (sl.view(torch.uint16) if elem_sz == 2 else sl).reshape(shp)

        buf_offs = {k_name: off for k_name, _, _, off, _ in offsets_arena}

        fu_err_gpu = None
        if max_fu_val < max_fu_limit:
            fu_prechecked = (
                max_fu is None
                and "_raw_v4" in raw_batch
                and raw_batch["_raw_v4"].device.type == "cpu"
                and bool((raw_batch["_raw_v4"].numpy() == 2).all())
            )
            if not fu_prechecked:
                fu_err_gpu = torch.zeros((1,), dtype=torch.int32, device=dev)

        if cur_off > 0 or fu_err_gpu is not None:
            cp_dev_id = int(dev.index)
            pt_stream = torch.cuda.current_stream(dev)
            with cp.cuda.Device(cp_dev_id):
                ext_stream = _get_ext_stream(cp_dev_id, pt_stream)
                with ext_stream:
                    lut_gpu, _ = _get_lut_dlpack(dev)
                    arena_base_ptr = int(arena.data_ptr())

                    def arena_ptr(name: str) -> int:
                        off = buf_offs.get(name)
                        return 0 if off is None else (arena_base_ptr + off)

                    def raw_ptr(t) -> int:
                        return 0 if t is None else int(t.data_ptr())

                    args = (
                        int(lut_gpu.data_ptr()),
                        raw_ptr(hdr_gpu),
                        raw_ptr(ev_gpu),
                        raw_ptr(ev_lens_gpu),
                        int(ev_gpu.shape[1]),
                        raw_ptr(var_gpu),
                        raw_ptr(var_lens_gpu),
                        int(var_gpu.shape[1]),
                        int(max_ev if need_events else 0),
                        int(max_comp if return_predecoded_events else 0),
                        int(max_cand),
                        arena_ptr("tiles"),
                        arena_ptr("gctx"),
                        arena_ptr("octx"),
                        arena_ptr("ohist"),
                        arena_ptr("comp_h"),
                        arena_ptr("prefix"),
                        arena_ptr("unk_red"),
                        arena_ptr("events"),
                        arena_ptr("ev_val"),
                        arena_ptr("ev_c"),
                        arena_ptr("ev_st"),
                        arena_ptr("ev_vc"),
                        arena_ptr("ad"),
                        arena_ptr("ac"),
                        arena_ptr("atd"),
                        arena_ptr("tf"),
                        arena_ptr("ck"),
                        arena_ptr("ank_ck"),
                        arena_ptr("ck_face"),
                        arena_ptr("kan_actor"),
                        arena_ptr("disc_resp"),
                        arena_ptr("disc_face"),
                        arena_ptr("disc_actor"),
                        arena_ptr("intr"),
                        arena_ptr("unintr"),
                        arena_ptr("cand"),
                        arena_ptr("cand_val"),
                        arena_ptr("ron_t"),
                        arena_ptr("ron_v"),
                        arena_ptr("count_t"),
                        arena_ptr("count_sup"),
                        arena_ptr("wait_t"),
                        arena_ptr("tenpai_t"),
                        arena_ptr("shanten_t"),
                        arena_ptr("shanten_v"),
                        arena_ptr("bwin_t"),
                        arena_ptr("yaku_t"),
                        arena_ptr("shape_t"),
                        arena_ptr("shape_v"),
                        arena_ptr("han_t"),
                        arena_ptr("fu_t"),
                        arena_ptr("fu_v"),
                        int(max_fu_val),
                        raw_ptr(fu_err_gpu),
                    )
                    kernel((n_rows,), (128,), args)
        if fu_err_gpu is not None:
            bad_fu = int(fu_err_gpu.item())
            if bad_fu > max_fu_val:
                raise ValueError(f"CompactV4 fu_code={bad_fu} exceeds manifest max_fu={max_fu_val}")

        one_mask = _get_one_bool(dev) if compact else _get_one_f32(dev)
        all_tensors: dict[str, Any] = dict(
            count_valid=one_mask.expand(n_rows, 3, 34),
            wait_valid=one_mask.expand(n_rows, 3, 34),
            tenpai_valid=one_mask.expand(n_rows, 3),
            inverse_probability=inv_prob_gpu,
            base_win_valid=one_mask.expand(n_rows, 3, 37, 2),
        )
        if "tiles" in bufs:
            all_tensors["tiles"] = bufs["tiles"].view(torch.float16)
        if "gctx" in bufs:
            all_tensors["global_ctx"] = bufs["gctx"].view(torch.float16)
        if "octx" in bufs:
            all_tensors["opp_ctx"] = bufs["octx"].view(torch.float16)
        if "ohist" in bufs:
            all_tensors["opp_hist"] = bufs["ohist"].view(torch.float16)
        if "comp_h" in bufs:
            all_tensors["completed_hands"] = bufs["comp_h"]
        if "cand" in bufs:
            all_tensors["candidates"] = bufs["cand"].view(torch.float16)
        if "cand_val" in bufs:
            all_tensors["candidate_valid"] = bufs["cand_val"].view(torch.bool)
        if "count_t" in bufs:
            all_tensors["count_target"] = bufs["count_t"]
        if "count_sup" in bufs:
            all_tensors["count_support"] = bufs["count_sup"].view(torch.bool)
        if "wait_t" in bufs:
            all_tensors["wait_target"] = bufs["wait_t"].view(torch.bool)
        if "tenpai_t" in bufs:
            all_tensors["tenpai_target"] = bufs["tenpai_t"].view(torch.bool)
        if "ron_t" in bufs:
            all_tensors["ron_target"] = bufs["ron_t"].view(torch.bool)
        if "ron_v" in bufs:
            all_tensors["ron_valid"] = bufs["ron_v"].view(torch.bool)
        if "shanten_t" in bufs:
            all_tensors["shanten_target"] = bufs["shanten_t"]
        if "shanten_v" in bufs:
            all_tensors["shanten_valid"] = bufs["shanten_v"].view(torch.bool)
        if "bwin_t" in bufs:
            bwin_t = bufs["bwin_t"].view(torch.bool)
            if not compact:
                bwin_t = bwin_t.float()
            all_tensors["base_win_target"] = bwin_t
            all_tensors["yaku_valid"] = bwin_t[..., None].expand(n_rows, 3, 37, 2, 35)
            all_tensors["han_valid"] = bwin_t
        if "yaku_t" in bufs:
            all_tensors["yaku_target"] = bufs["yaku_t"].view(torch.bool)
        if "shape_t" in bufs:
            all_tensors["shape_target"] = bufs["shape_t"].view(torch.bool)
        if "shape_v" in bufs:
            shape_v_base = bufs["shape_v"].view(torch.bool)
            if not compact:
                shape_v_base = shape_v_base.float()
            all_tensors["shape_valid"] = shape_v_base[..., None].expand(n_rows, 3, 37, 7)
        if "han_t" in bufs:
            all_tensors["han_target"] = bufs["han_t"]
        if "fu_t" in bufs:
            all_tensors["fu_target"] = bufs["fu_t"]
        if "fu_v" in bufs:
            all_tensors["fu_valid"] = bufs["fu_v"].view(torch.bool)
        if "unk_red" in bufs:
            all_tensors["unknown_red"] = bufs["unk_red"].view(torch.bool)
        if need_prefix:
            all_tensors["prefix"] = bufs["prefix"].view(torch.float16)
        if need_events:
            all_tensors["events"] = bufs["events"].view(torch.float16)
            all_tensors["event_valid"] = bufs["ev_val"].view(torch.bool)

        torch_dtypes = {
            "float16": torch.float16,
            "float32": torch.float32,
            "uint8": torch.uint8,
            "int64": torch.int64,
            "bool": torch.bool,
        }
        out = {}
        for name in (layout if columns is None else columns):
            spec = layout[name]
            target_dt = torch_dtypes[spec["dtype"] if compact else spec["model_dtype"]]
            t = all_tensors[name]
            out[name] = t if t.dtype == target_dt else t.to(dtype=target_dt)

        if not return_predecoded_events:
            return out

        ev_c_t = bufs["ev_c"].view(torch.float16)
        ev_st_t = bufs["ev_st"].view(torch.float16)
        if not compact:
            ev_c_t = ev_c_t.float()
            ev_st_t = ev_st_t.float()
        predecoded = dict(
            ev_c=ev_c_t,
            ev_v_c=bufs["ev_vc"].view(torch.bool),
            after_draw=bufs["ad"].view(torch.bool),
            after_call=bufs["ac"].view(torch.bool),
            at_draw=bufs["atd"].view(torch.bool),
            event_state_v6=ev_st_t,
            event_priors=dict(
                temp_furiten=bufs["tf"].view(torch.bool),
                is_chankan_win=bufs["ck"].view(torch.bool),
                is_ankan_chankan=bufs["ank_ck"].view(torch.bool),
                chankan_face=bufs["ck_face"].view(torch.int8),
                kan_actor_opp=bufs["kan_actor"].view(torch.bool),
                is_disc_resp=bufs["disc_resp"].view(torch.bool),
                disc_resp_face=bufs["disc_face"].view(torch.int8),
                disc_actor_opp=bufs["disc_actor"].view(torch.bool),
                interrupted_riichi=bufs["intr"].view(torch.bool),
                uninterrupted_first_r=bufs["unintr"].view(torch.bool),
            ),
        )
        return out, predecoded


def verify_cuda_decode_v4_parity(headers, var_blobs, ev_blobs, device: Any = "cuda") -> None:
    """Assert 100% bit-level parity between `decode_compact_v4_cuda` and CPU `CompactV4Codec.decode`."""
    _require_gpu_deps()
    codec = CompactV4Codec()
    cpu_ref = codec.decode(headers, var_blobs, ev_blobs, compact=True, as_torch=True)
    raw = pack_raw_v4_blobs(headers, var_blobs, ev_blobs, as_torch=True)
    gpu_out = decode_compact_v4_cuda(raw, device, compact=True, return_predecoded_events=False)

    for name, ref_t in cpu_ref.items():
        got_t = gpu_out[name].cpu()
        assert got_t.shape == ref_t.shape, f"shape mismatch on {name}: {got_t.shape} vs {ref_t.shape}"
        assert got_t.dtype == ref_t.dtype, f"dtype mismatch on {name}: {got_t.dtype} vs {ref_t.dtype}"
        ref_b = ref_t.contiguous().view(torch.uint8)
        got_b = got_t.contiguous().view(torch.uint8)
        if not torch.equal(got_b, ref_b):
            diff_idx = torch.nonzero(got_b != ref_b, as_tuple=False)[0].tolist()
            raise AssertionError(f"bitwise mismatch on {name} at byte index {diff_idx}")
