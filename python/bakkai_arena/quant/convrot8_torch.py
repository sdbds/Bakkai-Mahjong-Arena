"""PyTorch ConvRot8 W8A8 quantization (`ConvRotLinear`, Triton CUDA kernels, and weight bundle I/O).

Implements Regular Hadamard block rotation, per-output-channel symmetric INT8 weight
quantization, and CPU/CUDA `torch._int_mm` W8A8 inference following the ConvRot algorithm.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import shutil
import tempfile
import threading
import uuid
import weakref
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .convrot8_math import (
    DEFAULT_CONVROT_MAX_ROTATION_SIZE,
    _is_power_of_four,
    linear_is_convrot8_eligible,
    rotation_size_for,
)

# Real, integer, and boolean dtypes supported for safetensors persistence in v1.
# Complex dtypes (e.g. complex64/complex128) are explicitly excluded.
_SUPPORTED_PERSIST_DTYPES: frozenset[torch.dtype] = frozenset(
    {
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.float64,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bool,
    }
)

_HADAMARD_CPU_CACHE: dict[int, torch.Tensor] = {}
_HADAMARD_DEV_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _is_fake_tensor(t: torch.Tensor) -> bool:
    return type(t).__name__ == "FakeTensor" or bool(getattr(t, "_is_fake", False))


def _is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    fn = getattr(compiler, "is_compiling", None) if compiler is not None else None
    if callable(fn):
        return bool(fn())
    dynamo = getattr(torch, "_dynamo", None)
    fn_dyn = getattr(dynamo, "is_compiling", None) if dynamo is not None else None
    return bool(fn_dyn()) if callable(fn_dyn) else False


def _is_exporting() -> bool:
    in_onnx = bool(torch.onnx.is_in_onnx_export()) if hasattr(torch.onnx, "is_in_onnx_export") else False
    compiler = getattr(torch, "compiler", None)
    fn = getattr(compiler, "is_exporting", None) if compiler is not None else None
    in_export = bool(fn()) if callable(fn) else False
    return in_onnx or in_export


def _compiler_disable(fn):
    compiler = getattr(torch, "compiler", None)
    dec = getattr(compiler, "disable", None) if compiler is not None else None
    return dec(fn) if callable(dec) else fn


def _can_cache_hadamard(dev: torch.device) -> bool:
    if _is_compiling() or _is_exporting():
        return False
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            if torch.cuda.is_current_stream_capturing():
                return False
        except Exception:
            pass
    return True


def _build_regular_hadamard_cpu(rot_size: int) -> torch.Tensor:
    """Build symmetric self-inverse Regular Hadamard matrix `H_r` (`H_r^T = H_r`, `H_r^2 = I_r`)."""
    r = int(rot_size)
    if not _is_power_of_four(r):
        raise ValueError(f"rot_size must be a power of 4, got {rot_size}")
    if r == 1:
        return torch.ones((1, 1), dtype=torch.float32)
    r4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    matrix = r4
    while matrix.shape[0] < r:
        matrix = torch.kron(matrix, r4)
    return (matrix / (r**0.5)).contiguous()


def _regular_hadamard_cpu(rot_size: int) -> torch.Tensor:
    r = int(rot_size)
    if not _can_cache_hadamard(torch.device("cpu")):
        return _build_regular_hadamard_cpu(r)
    cached = _HADAMARD_CPU_CACHE.get(r)
    if cached is not None and (not cached.is_inference()) and (not _is_fake_tensor(cached)):
        return cached
    with torch.inference_mode(False):
        mat = _build_regular_hadamard_cpu(r)
    if not _is_fake_tensor(mat):
        _HADAMARD_CPU_CACHE[r] = mat
    return mat


def _resolve_device(device: torch.device | str) -> torch.device:
    """Normalize unindexed `'cuda'` to the active CUDA device index (`cuda:<current>`)."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def regular_hadamard(
    rot_size: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return cached Regular Hadamard rotation matrix `H_r` on `(device, dtype)`."""
    r = int(rot_size)
    if not _is_power_of_four(r):
        raise ValueError(f"rot_size must be a power of 4, got {rot_size}")
    dev = _resolve_device(device)
    key = (r, str(dev), dtype)
    can_cache = _can_cache_hadamard(dev)
    if can_cache:
        cached = _HADAMARD_DEV_CACHE.get(key)
        if cached is not None and (not cached.is_inference()) and (not _is_fake_tensor(cached)):
            return cached
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            if _is_compiling() or _is_exporting() or torch.cuda.is_current_stream_capturing():
                with torch.inference_mode(False):
                    if r == 1:
                        return torch.ones((1, 1), device=dev, dtype=dtype)
                    r4 = torch.ones((4, 4), device=dev, dtype=torch.float32) - 2.0 * torch.eye(
                        4, device=dev, dtype=torch.float32
                    ).flip(1)
                    mat_c = r4
                    while mat_c.shape[0] < r:
                        mat_c = torch.kron(mat_c, r4)
                    return (mat_c / (r**0.5)).to(dtype=dtype).contiguous()
        except ValueError:
            raise
        except Exception:
            pass
    if can_cache:
        with torch.inference_mode(False):
            mat = _regular_hadamard_cpu(r).to(device=dev, dtype=dtype).contiguous()
        if not _is_fake_tensor(mat):
            _HADAMARD_DEV_CACHE[key] = mat
        return mat
    return _build_regular_hadamard_cpu(r).to(device=dev, dtype=dtype).contiguous()


def rotate(tensor: torch.Tensor, rot_size: int) -> torch.Tensor:
    """Apply block-diagonal self-inverse Regular Hadamard rotation `H_{rot_size}` along the last axis."""
    r = int(rot_size)
    if not _is_power_of_four(r):
        raise ValueError(f"rot_size must be a power of 4, got {rot_size}")
    if r == 1:
        return tensor
    if tensor.ndim == 0 or tensor.shape[-1] % r != 0:
        raise ValueError(f"Last dimension of shape {tuple(tensor.shape)} must be divisible by rot_size={r}")
    matrix = regular_hadamard(r, tensor.device, tensor.dtype)
    shape = tensor.shape
    blocks = tensor.reshape(-1, shape[-1] // r, r)
    return torch.matmul(blocks, matrix).reshape(shape)


def quantize_int8_rows(tensor: torch.Tensor, qmax: int = 127) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric INT8 quantization (`scales = max(|row|) / qmax`, zero rows safe)."""
    values = tensor.float()
    if values.ndim != 2:
        raise ValueError(f"Expected 2D tensor for row quantization, got shape {tuple(values.shape)}")
    if values.shape[0] == 0:
        return (
            torch.empty(values.shape, dtype=torch.int8, device=tensor.device),
            torch.empty((0,), dtype=torch.float32, device=tensor.device),
        )
    if not _is_fake_tensor(values) and not _is_exporting():
        if not bool(torch.isfinite(values).all()):
            raise ValueError("quantize_int8_rows requires finite input values (no NaN or Inf)")
    if values.shape[1] == 0:
        return (
            torch.empty(values.shape, dtype=torch.int8, device=tensor.device),
            torch.ones((values.shape[0],), dtype=torch.float32, device=tensor.device),
        )
    scales = values.abs().amax(dim=1) / float(qmax)
    if not _is_fake_tensor(scales) and not _is_exporting():
        if not bool(torch.isfinite(scales).all()):
            raise ValueError("quantize_int8_rows produced non-finite quantization scales")
    scales = torch.where(scales > 0, scales, torch.ones_like(scales))
    qdata = torch.round(values / scales[:, None]).clamp(-qmax, qmax).to(torch.int8)
    return qdata, scales


def quantize_weight(
    weight: torch.Tensor,
    max_rotation_size: int = DEFAULT_CONVROT_MAX_ROTATION_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Rotate 2D linear weight `[out, in]` with ConvRot8 `H_r` and quantize per-output-channel to INT8."""
    if weight.ndim != 2:
        raise ValueError(f"ConvRot8 weights must be rank 2, got shape {tuple(weight.shape)}")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    if not linear_is_convrot8_eligible(in_features, out_features, max_rotation_size):
        raise ValueError(
            f"ConvRot8 requires in_features % 16 == 0, out_features % 8 == 0, and rot_size >= 16; "
            f"got weight shape ({out_features}, {in_features}) with max_rotation_size={max_rotation_size}"
        )
    rot_size = rotation_size_for(in_features, max_rotation_size)
    with torch.autocast(weight.device.type, enabled=False):
        qdata, scales = quantize_int8_rows(rotate(weight.float(), rot_size))
    return qdata, scales, rot_size


try:
    import triton as _triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAS_TRITON = True
except ImportError:
    _triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    libdevice = None  # type: ignore[assignment]
    _HAS_TRITON = False

_int8_kernels: tuple[Any, Any] | None = None

if _HAS_TRITON:

    @_triton.jit
    def _int8_act_quant_kernel(
        x_ptr,
        q_ptr,
        scales_ptr,
        rows,
        width,
        QMAX: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = row * width
        if row < rows:
            max_values = tl.zeros((BLOCK_K,), tl.float32)
            for column_start in range(0, width, BLOCK_K):
                offsets = column_start + tl.arange(0, BLOCK_K).to(tl.int64)
                values = tl.load(x_ptr + base + offsets, mask=offsets < width, other=0.0).to(tl.float32)
                max_values = tl.maximum(max_values, tl.abs(values))
            absolute_max = tl.max(max_values, axis=0)
            raw_scale = absolute_max / QMAX
            scale = tl.where(raw_scale > 0.0, raw_scale, 1.0)
            for column_start in range(0, width, BLOCK_K):
                offsets = column_start + tl.arange(0, BLOCK_K).to(tl.int64)
                mask = offsets < width
                values = tl.load(x_ptr + base + offsets, mask=mask, other=0.0).to(tl.float32)
                quantized = libdevice.rint(values / scale)
                quantized = tl.minimum(tl.maximum(quantized, -1.0 * QMAX), 1.0 * QMAX)
                tl.store(q_ptr + base + offsets, quantized.to(tl.int8), mask=mask)
            tl.store(scales_ptr + row, scale)
        else:
            zeros = tl.zeros((BLOCK_K,), tl.int8)
            for column_start in range(0, width, BLOCK_K):
                offsets = column_start + tl.arange(0, BLOCK_K).to(tl.int64)
                tl.store(q_ptr + base + offsets, zeros, mask=offsets < width)
            tl.store(scales_ptr + row, 1.0)

    @_triton.jit
    def _int8_epilogue_kernel(
        accum_ptr,
        activation_scales_ptr,
        weight_scales_ptr,
        bias_ptr,
        output_ptr,
        width,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        column_block = tl.program_id(1).to(tl.int64)
        offsets = column_block * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offsets < width
        accum = tl.load(accum_ptr + row * width + offsets, mask=mask, other=0).to(tl.float32)
        activation_scale = tl.load(activation_scales_ptr + row)
        weight_scale = tl.load(weight_scales_ptr + offsets, mask=mask, other=0.0)
        output = accum * (activation_scale * weight_scale)
        if HAS_BIAS:
            output += tl.load(bias_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        tl.store(output_ptr + row * width + offsets, output.to(output_ptr.dtype.element_ty), mask=mask)

    _int8_kernels = (_int8_act_quant_kernel, _int8_epilogue_kernel)


def _triton_available() -> bool:
    return _HAS_TRITON


def _get_int8_kernels() -> tuple[Any, Any]:
    if _int8_kernels is None:
        raise RuntimeError("Triton is not installed; INT8 Triton kernels are unavailable.")
    return _int8_kernels


_NULL_CTX = contextlib.nullcontext()


def _cuda_dev_ctx(dev: torch.device):
    if _is_compiling() or _is_exporting():
        return _NULL_CTX
    idx = dev.index
    if idx is None or idx == torch.cuda.current_device():
        return _NULL_CTX
    return torch.cuda.device(dev)


def quantize_int8_rows_fused(
    tensor: torch.Tensor,
    qmax: int = 127,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton per-row symmetric INT8 activation quantizer with 32-row padding for `torch._int_mm`."""
    rows, width = tensor.shape[0], tensor.shape[1]
    if rows == 0:
        return (
            torch.empty((0, int(width)), dtype=torch.int8, device=tensor.device),
            torch.empty((0,), dtype=torch.float32, device=tensor.device),
        )
    padded_rows = ((rows + 31) // 32) * 32
    if tensor.is_cuda and _triton_available() and not _is_exporting():
        width_i = int(width)
        quantized = torch.empty((padded_rows, width_i), dtype=torch.int8, device=tensor.device)
        scales = torch.empty(padded_rows, dtype=torch.float32, device=tensor.device)
        activation_kernel, _ = _get_int8_kernels()
        block_k = min(2048, 1 << max(0, width_i - 1).bit_length())
        num_warps = 2 if block_k <= 64 else (4 if block_k <= 512 else 8)
        with _cuda_dev_ctx(tensor.device):
            activation_kernel[(padded_rows,)](
                tensor.resolve_neg().contiguous(),
                quantized,
                scales,
                rows,
                width_i,
                QMAX=qmax,
                BLOCK_K=block_k,
                num_warps=num_warps,
            )
        return quantized, scales

    quantized, scales = quantize_int8_rows(tensor, qmax)
    pad_r = padded_rows - rows
    quantized = F.pad(quantized, (0, 0, 0, pad_r))
    scales = F.pad(scales, (0, pad_r), value=1.0)
    return quantized, scales


def _int8_epilogue(
    accum: torch.Tensor,
    activation_scales: torch.Tensor,
    weight_scales: torch.Tensor,
    bias: torch.Tensor | None,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    needs_grad = torch.is_grad_enabled() and (
        activation_scales.requires_grad
        or weight_scales.requires_grad
        or (bias is not None and bias.requires_grad)
    )
    if accum.is_cuda and _triton_available() and not _is_exporting() and not needs_grad:
        rows, width = accum.shape[0], int(accum.shape[1])
        output = torch.empty((rows, width), dtype=output_dtype, device=accum.device)
        _, epilogue_kernel = _get_int8_kernels()
        accum_c = accum.resolve_neg().contiguous()
        act_s_c = activation_scales.resolve_neg().contiguous()
        w_s_c = weight_scales.resolve_neg().contiguous()
        bias_c = bias.resolve_neg().contiguous() if bias is not None else act_s_c
        with _cuda_dev_ctx(accum_c.device):
            epilogue_kernel[(rows, (width + 1023) // 1024)](
                accum_c,
                act_s_c,
                w_s_c,
                bias_c,
                output,
                width,
                HAS_BIAS=bias is not None,
                BLOCK_N=1024,
                num_warps=4,
            )
        return output

    output = accum.float() * (activation_scales[:, None] * weight_scales[None, :])
    if bias is not None:
        output = output + bias.float()
    return output.to(output_dtype)


_INT8_MM_SUPPORTED_CACHE: dict[tuple[str, int | None], bool] = {}


@_compiler_disable
def _probe_int8_mm_supported(device_type: str, device_index: int | None) -> bool:
    if not hasattr(torch, "_int_mm"):
        return False
    if device_type == "cpu":
        codes = torch.full((32, 64), 127, dtype=torch.int8, device="cpu")
        codes[1::2].neg_()
        try:
            accum = torch._int_mm(codes, codes.t())
        except (RuntimeError, NotImplementedError):
            return False
        wide = codes.int()
        return torch.equal(accum, wide @ wide.t())
    if device_type != "cuda" or not torch.cuda.is_available():
        return False
    device = torch.device(device_type, device_index)
    try:
        left = torch.zeros((32, 64), dtype=torch.int8, device=device)
        right = torch.zeros((64, 32), dtype=torch.int8, device=device)
        torch._int_mm(left, right)
    except (RuntimeError, NotImplementedError):
        return False
    return True


def int8_mm_supported(device_type: str, device_index: int | None) -> bool:
    """Cached INT8 matmul capability probe safe under `torch.compile` and `torch.export`."""
    key = (device_type, device_index)
    cached = _INT8_MM_SUPPORTED_CACHE.get(key)
    if cached is not None:
        return cached
    if _is_compiling() or _is_exporting():
        if device_type == "cuda":
            return bool(hasattr(torch, "_int_mm") and torch.cuda.is_available())
        return False
    ok = _probe_int8_mm_supported(device_type, device_index)
    _INT8_MM_SUPPORTED_CACHE[key] = ok
    return ok


def _warm_device_support(dev: torch.device | None) -> None:
    if dev is None or dev.type not in ("cpu", "cuda"):
        return
    if _is_compiling() or _is_exporting():
        return
    if dev.type == "cuda" and not torch.cuda.is_available():
        return
    try:
        int8_mm_supported(dev.type, dev.index)
    except Exception:
        pass


def _cpu_int8_mm(codes: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, str]:
    if (not _is_exporting()) and int8_mm_supported("cpu", codes.device.index):
        try:
            return torch._int_mm(codes.resolve_neg().contiguous(), weight.resolve_neg().contiguous().t()), "cpu_int8"
        except torch.OutOfMemoryError:
            raise
        except (NotImplementedError, RuntimeError):
            pass
    return codes.int() @ weight.int().t(), "cpu_int8_reference"


def _convrot_projection(
    x: torch.Tensor,
    rot_size: int,
    qdata: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, str]:
    out_dtype = (
        torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
    )
    rotated_x = rotate(x, rot_size)
    out_features, in_features = qdata.shape
    cpu = x.device.type == "cpu"
    exporting = _is_exporting()
    if (not exporting) and (not cpu) and not (
        x.is_cuda
        and in_features % 8 == 0
        and out_features % 8 == 0
        and int8_mm_supported(x.device.type, x.device.index)
    ):
        weight = (qdata.float() * scales[:, None]).to(out_dtype)
        bias = bias.to(out_dtype) if bias is not None else None
        return F.linear(rotated_x.to(out_dtype), weight, bias), "dequantized"

    flat = rotated_x.reshape(-1, in_features)
    shape = (*x.shape[:-1], out_features)
    rows = flat.shape[0]
    if (not exporting) and rows == 0:
        backend = "cuda_int8"
        if cpu:
            backend = "cpu_int8" if int8_mm_supported("cpu", x.device.index) else "cpu_int8_reference"
        return x.new_empty(shape, dtype=out_dtype), backend
    if exporting:
        codes, act_scales = quantize_int8_rows(flat)
        accum = codes.float() @ qdata.float().t()
        backend = "export_int8_reference"
    elif cpu:
        codes, act_scales = quantize_int8_rows(flat)
        accum, backend = _cpu_int8_mm(codes, qdata)
    else:
        codes, act_scales = quantize_int8_rows_fused(flat)
        accum = torch._int_mm(codes, qdata.resolve_neg().contiguous().t())[:rows]
        act_scales = act_scales[:rows]
        backend = "cuda_int8"
    output = _int8_epilogue(accum, act_scales, scales, bias, out_dtype)
    return output.reshape(shape), backend


class ConvRotLinear(nn.Linear):
    """Drop-in ConvRot8 W8A8 `nn.Linear` replacement with CPU and CUDA inference."""

    is_convrot8_quantized = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool,
        rot_size: int,
        original_dtype: torch.dtype,
        device: torch.device | str | None = None,
    ) -> None:
        nn.Module.__init__(self)
        in_f = int(in_features)
        out_f = int(out_features)
        r = int(rot_size)
        if in_f <= 0 or out_f <= 0:
            raise ValueError(f"in_features and out_features must be > 0, got ({in_f}, {out_f})")
        if r < 1 or (r & (r - 1)) != 0 or ((r.bit_length() - 1) % 2) != 0:
            raise ValueError(f"rot_size must be a power of 4, got {rot_size}")
        if in_f % r != 0:
            raise ValueError(f"in_features ({in_f}) must be divisible by rot_size ({r})")
        self.in_features = in_f
        self.out_features = out_f
        self.cr8_rot_size = r
        self.original_dtype = original_dtype
        self.last_backend = "not_run"
        self.register_buffer(
            "cr8_qdata",
            torch.empty((out_f, in_f), dtype=torch.int8, device=device),
        )
        self.register_buffer(
            "cr8_scales",
            torch.empty(out_f, dtype=torch.float32, device=device),
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_f, dtype=original_dtype, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)
        self.eval()
        if not _is_fake_tensor(self.cr8_qdata):
            _warm_device_support(self.cr8_qdata.device)

    def _apply(self, fn, recurse: bool = True):
        self.__dict__.pop("_cr8_cat_cache", None)
        orig_scales = self._buffers.get("cr8_scales")
        preserve_scales = isinstance(orig_scales, torch.Tensor) and not orig_scales.is_meta
        if self.bias is not None:
            ret = super()._apply(fn, recurse=recurse)
            if self.bias is not None and self.bias.is_floating_point():
                self.original_dtype = self.bias.dtype
            new_scales = self._buffers.get("cr8_scales")
            if isinstance(new_scales, torch.Tensor) and new_scales.dtype != torch.float32:
                if preserve_scales:
                    self._buffers["cr8_scales"] = orig_scales.to(device=new_scales.device, dtype=torch.float32)
                else:
                    self._buffers["cr8_scales"] = new_scales.to(dtype=torch.float32)
            if not _is_fake_tensor(self.cr8_qdata):
                _warm_device_support(self.cr8_qdata.device)
            return ret
        try:
            probe = fn(torch.empty(0, dtype=self.original_dtype, device=self.cr8_qdata.device))
            if isinstance(probe, torch.Tensor) and probe.is_floating_point():
                self.original_dtype = probe.dtype
        except Exception:
            pass
        ret = super()._apply(fn, recurse=recurse)
        new_scales = self._buffers.get("cr8_scales")
        if isinstance(new_scales, torch.Tensor) and new_scales.dtype != torch.float32:
            if preserve_scales:
                self._buffers["cr8_scales"] = orig_scales.to(device=new_scales.device, dtype=torch.float32)
            else:
                self._buffers["cr8_scales"] = new_scales.to(dtype=torch.float32)
        if not _is_fake_tensor(self.cr8_qdata):
            _warm_device_support(self.cr8_qdata.device)
        return ret

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        self.__dict__.pop("_cr8_cat_cache", None)
        # Decode legacy uint8 [out_f * 4] `cr8_scales` buffers transparently to FP32 [out_f].
        scales_key = prefix + "cr8_scales"
        if scales_key in state_dict:
            inc = state_dict[scales_key]
            if isinstance(inc, torch.Tensor):
                if inc.dtype == torch.uint8 and inc.numel() == self.out_features * 4:
                    state_dict = dict(state_dict)
                    state_dict[scales_key] = inc.contiguous().view(torch.float32).reshape(self.out_features)
                elif inc.dtype != torch.float32:
                    state_dict = dict(state_dict)
                    state_dict[scales_key] = inc.to(dtype=torch.float32)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if self.bias is not None and self.bias.is_floating_point():
            self.original_dtype = self.bias.dtype
        if isinstance(self._buffers.get("cr8_scales"), torch.Tensor) and self.cr8_scales.dtype != torch.float32:
            self._buffers["cr8_scales"] = self.cr8_scales.to(dtype=torch.float32)
        if not _is_fake_tensor(self.cr8_qdata):
            _warm_device_support(self.cr8_qdata.device)

    @classmethod
    def from_quantized(
        cls,
        *,
        qdata: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None,
        rot_size: int,
        original_dtype: torch.dtype,
    ) -> ConvRotLinear:
        if qdata.ndim != 2:
            raise ValueError(f"ConvRotLinear qdata must be 2D [out, in], got shape {tuple(qdata.shape)}")
        if qdata.dtype != torch.int8:
            raise TypeError(f"ConvRotLinear qdata must have dtype torch.int8, got {qdata.dtype}")
        out_f, in_f = int(qdata.shape[0]), int(qdata.shape[1])
        if scales.numel() != out_f or scales.ndim not in (1, 2) or (scales.ndim == 2 and tuple(scales.shape) != (out_f, 1)):
            raise ValueError(f"ConvRotLinear scales must have shape ({out_f},) or ({out_f}, 1), got {tuple(scales.shape)}")
        if bias is not None and (bias.ndim != 1 or int(bias.shape[0]) != out_f):
            raise ValueError(f"ConvRotLinear bias must have shape ({out_f},), got {tuple(bias.shape)}")
        with torch.inference_mode(False), torch.no_grad():
            layer = cls(
                in_f,
                out_f,
                bias=bias is not None,
                rot_size=rot_size,
                original_dtype=original_dtype,
                device=qdata.device,
            )
            layer.cr8_qdata.copy_(qdata.detach())
            layer.cr8_scales.copy_(
                scales.detach().reshape(out_f).to(device=qdata.device, dtype=torch.float32).contiguous()
            )
            if bias is not None and layer.bias is not None:
                layer.bias.copy_(bias.detach().to(dtype=original_dtype, device=qdata.device))
        return layer

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        max_rotation_size: int = DEFAULT_CONVROT_MAX_ROTATION_SIZE,
    ) -> ConvRotLinear:
        qdata, scales, rot_size = quantize_weight(linear.weight.detach(), max_rotation_size=max_rotation_size)
        return cls.from_quantized(
            qdata=qdata,
            scales=scales,
            bias=(linear.bias.detach() if linear.bias is not None else None),
            rot_size=rot_size,
            original_dtype=linear.weight.dtype,
        )

    @property
    def scales(self) -> torch.Tensor:
        return self.cr8_scales

    @property
    def weight(self) -> torch.Tensor:
        rotated_weight = self.cr8_qdata.float() * self.scales[:, None]
        return rotate(rotated_weight, self.cr8_rot_size).to(self.original_dtype)

    def _forward_impl(self, x: torch.Tensor, *, include_bias: bool = True) -> torch.Tensor:
        output, self.last_backend = _convrot_projection(
            x, self.cr8_rot_size, self.cr8_qdata, self.scales, self.bias if include_bias else None,
        )
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x, include_bias=True)


def _tensor_cache_key(t: torch.Tensor) -> tuple[Any, ...]:
    return (
        t.data_ptr(),
        t._version,
        tuple(t.shape),
        tuple(t.stride()),
        bool(t.is_neg()),
        t.dtype,
        t.device,
    )


def convrot_linear_cat(
    x: torch.Tensor,
    linears: Sequence[nn.Linear],
    *,
    include_bias: bool = True,
) -> torch.Tensor:
    """Shared-rotation W8A8 multi-projection helper replacing `F.linear(x, torch.cat([m.weight]))`."""
    if not linears:
        raise ValueError("convrot_linear_cat requires at least one linear layer")
    first = linears[0]
    all_cr = all(isinstance(m, ConvRotLinear) for m in linears)
    if all_cr and len({m.cr8_rot_size for m in linears}) == 1:
        needs_grad = torch.is_grad_enabled() and (
            (include_bias and any(m.bias is not None and m.bias.requires_grad for m in linears))
            or any(m.cr8_scales.requires_grad for m in linears)
        )
        can_cache = (
            not any(m.training for m in linears)
            and not needs_grad
            and _can_cache_hadamard(x.device)
            and not any(
                _is_fake_tensor(m.cr8_qdata)
                or _is_fake_tensor(m.cr8_scales)
                or (include_bias and m.bias is not None and _is_fake_tensor(m.bias))
                for m in linears
            )
        )
        qdata_cat: torch.Tensor | None = None
        scales_cat: torch.Tensor | None = None
        bias_cat: torch.Tensor | None = None
        cache_key = None
        src_entries: list[tuple[ConvRotLinear, torch.Tensor, torch.Tensor, torch.Tensor | None]] | None = None
        if can_cache:
            src_entries = [
                (m, m.cr8_qdata, m.cr8_scales, (m.bias if include_bias else None))
                for m in linears
            ]
            cache_key = (
                bool(include_bias),
                x.device,
                tuple(
                    (
                        id(m),
                        _tensor_cache_key(q),
                        _tensor_cache_key(s),
                        None if b is None else _tensor_cache_key(b),
                    )
                    for m, q, s, b in src_entries
                ),
            )
            cat_cache: (
                dict[
                    Any,
                    tuple[
                        tuple[
                            tuple[
                                weakref.ref[nn.Module],
                                weakref.ref[torch.Tensor],
                                weakref.ref[torch.Tensor],
                                weakref.ref[torch.Tensor] | None,
                            ],
                            ...,
                        ],
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor | None,
                    ],
                ]
                | None
            ) = first.__dict__.get("_cr8_cat_cache")
            if cat_cache is not None:
                hit = cat_cache.get(cache_key)
                if hit is not None:
                    refs, c_q, c_s, c_b = hit
                    if len(refs) == len(src_entries) and all(
                        m_ref() is m
                        and q_ref() is q
                        and s_ref() is s
                        and ((b_ref is None and b is None) or (b_ref is not None and b_ref() is b))
                        for (m_ref, q_ref, s_ref, b_ref), (m, q, s, b) in zip(refs, src_entries)
                    ):
                        qdata_cat, scales_cat, bias_cat = c_q, c_s, c_b
                    else:
                        cat_cache.pop(cache_key, None)

        if qdata_cat is None:
            has_any_bias = include_bias and any(m.bias is not None for m in linears)
            if can_cache:
                assert src_entries is not None
                with torch.inference_mode(False), torch.no_grad():
                    if has_any_bias:
                        bias_cat = torch.cat(
                            [
                                (
                                    b.detach().to(device=x.device, dtype=torch.float32)
                                    if b is not None
                                    else torch.zeros(m.out_features, device=x.device, dtype=torch.float32)
                                )
                                for m, _, _, b in src_entries
                            ],
                            dim=0,
                        )
                    qdata_cat = torch.cat([q.detach() for _, q, _, _ in src_entries], dim=0)
                    scales_cat = torch.cat([s.detach() for _, _, s, _ in src_entries], dim=0)
                cat_cache = first.__dict__.get("_cr8_cat_cache")
                if cat_cache is None or len(cat_cache) >= 4:
                    cat_cache = {}
                    first.__dict__["_cr8_cat_cache"] = cat_cache
                entry_refs = tuple(
                    (
                        weakref.ref(m),
                        weakref.ref(q),
                        weakref.ref(s),
                        weakref.ref(b) if b is not None else None,
                    )
                    for m, q, s, b in src_entries
                )
                cat_cache[cache_key] = (entry_refs, qdata_cat, scales_cat, bias_cat)
            else:
                if has_any_bias:
                    bias_cat = torch.cat(
                        [
                            (
                                m.bias.to(device=x.device, dtype=torch.float32)
                                if m.bias is not None
                                else torch.zeros(m.out_features, device=x.device, dtype=torch.float32)
                            )
                            for m in linears
                        ],
                        dim=0,
                    )
                qdata_cat = torch.cat([m.cr8_qdata for m in linears], dim=0)
                scales_cat = torch.cat([m.scales for m in linears], dim=0)
        assert scales_cat is not None
        out, backend = _convrot_projection(x, first.cr8_rot_size, qdata_cat, scales_cat, bias_cat)
        for m in linears:
            m.last_backend = backend
        return out
    ac_on = torch.is_autocast_enabled(x.device.type)
    out_dtype = torch.get_autocast_dtype(x.device.type) if ac_on else x.dtype
    outs: list[torch.Tensor] = []
    for m in linears:
        if isinstance(m, ConvRotLinear):
            y_m = m._forward_impl(x, include_bias=include_bias)
        else:
            w_m = m.weight
            x_m = x if (x.dtype == w_m.dtype or ac_on) else x.to(w_m.dtype)
            b_m = m.bias if include_bias else None
            if b_m is not None and (not ac_on) and b_m.dtype != w_m.dtype:
                b_m = b_m.to(w_m.dtype)
            y_m = F.linear(x_m, w_m, b_m)
        outs.append(y_m if y_m.dtype == out_dtype else y_m.to(out_dtype))
    return torch.cat(outs, dim=-1)


def has_convrot8_modules(model: nn.Module) -> bool:
    """Return True if `model` (or any submodule) contains a `ConvRotLinear` layer."""
    return any(isinstance(m, ConvRotLinear) for m in model.modules())


def _is_fsdp_wrapper(mod: nn.Module) -> bool:
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel
        if isinstance(mod, FullyShardedDataParallel):
            return True
    except Exception:
        pass
    try:
        from torch.distributed.fsdp import FSDPModule
        if isinstance(mod, FSDPModule):
            return True
    except Exception:
        pass
    return type(mod).__name__ in ("FullyShardedDataParallel", "FSDPModule")


def _unwrap_framework_wrapper(model: nn.Module) -> nn.Module:
    """Unwrap recognized non-sharded wrappers (`OptimizedModule`, `DataParallel`, `DDP`).

    Rejects FSDP wrappers with `TypeError` and never strips arbitrary user `.module` attributes.
    """
    raw: nn.Module = model
    optimized_cls: tuple[type, ...] = ()
    try:
        from torch._dynamo.eval_frame import OptimizedModule
        optimized_cls = (OptimizedModule,)
    except Exception:
        pass

    while True:
        if _is_fsdp_wrapper(raw):
            raise TypeError(
                f"Cannot quantize FSDP-wrapped module ({type(raw).__name__}) directly; "
                "materialize full unsharded weights first."
            )
        if optimized_cls and isinstance(raw, optimized_cls):
            raw = raw._orig_mod
            continue
        if isinstance(raw, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
            raw = raw.module
            continue
        return raw


def _replace_module(root: nn.Module, dotted_name: str, replacement: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)


def _walk_module_aliases(root: nn.Module) -> list[tuple[str, nn.Module, nn.Module | None, str | None]]:
    """Collect every `(dotted_path, module, parent, attr)` including shared-module aliases."""
    entries: list[tuple[str, nn.Module, nn.Module | None, str | None]] = [("", root, None, None)]

    def _visit(mod: nn.Module, prefix: str, active: set[int]) -> None:
        for child_name, child in mod._modules.items():
            if child is None:
                continue
            path = f"{prefix}.{child_name}" if prefix else child_name
            entries.append((path, child, mod, child_name))
            cid = id(child)
            if cid not in active:
                active.add(cid)
                _visit(child, path, active)
                active.remove(cid)

    _visit(root, "", {id(root)})
    return entries


def _unique_param_and_logical_stats(root: nn.Module) -> tuple[int, int]:
    """Count unique logical parameter elements and bytes without double-counting shared weights."""
    total_params = 0
    orig_bytes = 0
    seen_tensors: set[int] = set()
    for p in root.parameters():
        pid = id(p)
        if pid in seen_tensors:
            continue
        seen_tensors.add(pid)
        total_params += int(p.numel())
        orig_bytes += int(p.numel()) * int(p.element_size())
    seen_qdata: set[int] = set()
    for mod in root.modules():
        if isinstance(mod, ConvRotLinear):
            qid = id(mod.cr8_qdata)
            if qid in seen_qdata:
                continue
            seen_qdata.add(qid)
            w_elems = int(mod.in_features * mod.out_features)
            total_params += w_elems
            orig_bytes += w_elems * torch.empty((), dtype=mod.original_dtype).element_size()
    return total_params, orig_bytes


def _validate_persistable_state(
    root: nn.Module,
    *,
    shared_mod_aliases: Mapping[str, str] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str], dict[str, torch.Tensor], list[str]]:
    """Validate dtypes and non-overlapping tensor storage on canonical state_dict entries."""
    raw_sd = root.state_dict()
    if shared_mod_aliases is None:
        mod_aliases: dict[str, str] = {}
        seen_mod_id: dict[int, str] = {}
        for m_path, m_obj, _, _ in _walk_module_aliases(root):
            mid = id(m_obj)
            if mid in seen_mod_id:
                mod_aliases[m_path] = seen_mod_id[mid]
            else:
                seen_mod_id[mid] = m_path
        shared_mod_aliases = mod_aliases

    shared_obj_aliases, canonical_pool = _collect_object_aliases(root, set(raw_sd.keys()), shared_mod_aliases)
    alias_mod_prefixes = tuple(f"{a}." for a in shared_mod_aliases)
    canonical_keys: list[str] = []
    seen_storage: dict[tuple[str, int | None, int], str] = {}
    for k in raw_sd:
        if any(k.startswith(p) for p in alias_mod_prefixes) or k in shared_obj_aliases:
            continue
        canonical_keys.append(k)
        t = canonical_pool.get(k, raw_sd[k])
        if t.dtype not in _SUPPORTED_PERSIST_DTYPES:
            raise TypeError(
                f"Unsupported dtype {t.dtype} for tensor {k!r}: v1 ConvRot8 weight bundles support "
                f"real floating-point, integer, and boolean tensors only (complex tensors are unsupported)."
            )
        # Skip zero-byte storage so independent empty tensors (data_ptr == 0) never collide.
        st_obj = t.untyped_storage()
        if t.is_meta or t.numel() == 0 or st_obj.nbytes() == 0:
            continue
        storage_group = (t.device.type, t.device.index, int(st_obj.data_ptr()))
        prev = seen_storage.get(storage_group)
        if prev is not None:
            raise ValueError(
                f"Unsupported shared or overlapping storage between tensors {prev!r} and {k!r}; "
                "only identical tied module/Parameter/Buffer objects are supported in v1."
            )
        seen_storage[storage_group] = k
    return raw_sd, shared_obj_aliases, canonical_pool, canonical_keys


def quantize_module_convrot8(
    model: nn.Module,
    *,
    max_rotation_size: int = DEFAULT_CONVROT_MAX_ROTATION_SIZE,
    min_weight_elems: int = 4096,
    protected_substrings: Sequence[str] = (),
    inplace: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Convert eligible standard `nn.Linear` layers in `model` to `ConvRotLinear`.

    - Preserves exact identity for shared `nn.Linear` module aliases (`q.left is q.right`).
    - Quantizes weights shared across distinct `nn.Linear` layers once and shares their
      `cr8_qdata` and `cr8_scales` buffers while keeping independent biases.
    - Only converts exact `type(mod) is nn.Linear` (and preserves existing `ConvRotLinear`);
      custom `nn.Linear` subclasses are skipped as `"subclass"`.
    """
    prot = tuple(s.lower() for s in protected_substrings)
    raw = _unwrap_framework_wrapper(model)

    # Pre-save raw tensor validation on the ORIGINAL model BEFORE any deepcopy / .cpu() / .contiguous().
    _validate_persistable_state(raw)

    with torch.inference_mode(False), torch.no_grad():
        target = raw if inplace else copy.deepcopy(raw)
        if hasattr(target, "unfuse_for_training"):
            target.unfuse_for_training()
        target.eval()

    total_params, orig_bytes = _unique_param_and_logical_stats(target)

    # Walk full tree preserving all module aliases.
    entries = _walk_module_aliases(target)
    mod_paths_by_id: dict[int, list[tuple[str, nn.Module | None, str | None]]] = {}
    mod_by_id: dict[int, nn.Module] = {}
    for path, mod, parent, attr in entries:
        mid = id(mod)
        mod_by_id[mid] = mod
        mod_paths_by_id.setdefault(mid, []).append((path, parent, attr))

    # Group all modules sharing any Parameter object (including nn.Embedding tied to nn.Linear)
    # so protection propagates across tied weights and shared Linear weights are quantized once.
    weight_sharers: dict[int, list[int]] = {}
    for mid, mod in mod_by_id.items():
        for param in mod._parameters.values():
            if param is not None:
                weight_sharers.setdefault(id(param), []).append(mid)

    protected_weight_ids: set[int] = set()
    for wid, mids in weight_sharers.items():
        for mid in mids:
            for path, _, _ in mod_paths_by_id[mid]:
                lname = path.lower()
                if any(sub in lname for sub in prot):
                    protected_weight_ids.add(wid)
                    break

    quantized_modules: dict[str, dict[str, Any]] = {}
    skipped_modules: dict[str, str] = {}
    shared_module_aliases: dict[str, str] = {}
    quantized_weight_cache: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
    quantized_params = 0
    counted_qdata_ids: set[int] = set()

    for mid, mod in mod_by_id.items():
        paths = mod_paths_by_id[mid]
        canonical_path = paths[0][0]
        if isinstance(mod, ConvRotLinear):
            qid = id(mod.cr8_qdata)
            if qid not in counted_qdata_ids:
                counted_qdata_ids.add(qid)
                quantized_params += int(mod.in_features * mod.out_features)
            quantized_modules[canonical_path] = {
                "in_features": int(mod.in_features),
                "out_features": int(mod.out_features),
                "rot_size": int(mod.cr8_rot_size),
                "original_dtype": str(mod.original_dtype).removeprefix("torch."),
                "bias": mod.bias is not None,
            }
            for alias_path, _, _ in paths[1:]:
                shared_module_aliases[alias_path] = canonical_path
            continue

        if isinstance(mod, nn.Linear) and type(mod) is not nn.Linear:
            for path, _, _ in paths:
                skipped_modules[path] = "subclass"
            continue

        if type(mod) is not nn.Linear:
            continue

        wid = id(mod.weight)
        if wid in protected_weight_ids:
            for path, _, _ in paths:
                skipped_modules[path] = "protected"
            continue
        if (mod.in_features * mod.out_features) < int(min_weight_elems):
            for path, _, _ in paths:
                skipped_modules[path] = "small"
            continue
        if not linear_is_convrot8_eligible(mod.in_features, mod.out_features, max_rotation_size):
            for path, _, _ in paths:
                skipped_modules[path] = "shape"
            continue

        cached_q = quantized_weight_cache.get(wid)
        if cached_q is None:
            cr_layer = ConvRotLinear.from_linear(mod, max_rotation_size=max_rotation_size)
            quantized_weight_cache[wid] = (cr_layer.cr8_qdata, cr_layer.cr8_scales, cr_layer.cr8_rot_size)
        else:
            shared_qdata, shared_scales, rot_size = cached_q
            with torch.inference_mode(False), torch.no_grad():
                cr_layer = ConvRotLinear(
                    mod.in_features,
                    mod.out_features,
                    bias=mod.bias is not None,
                    rot_size=rot_size,
                    original_dtype=mod.weight.dtype,
                    device=shared_qdata.device,
                )
                cr_layer._buffers["cr8_qdata"] = shared_qdata
                cr_layer._buffers["cr8_scales"] = shared_scales
                if mod.bias is not None and cr_layer.bias is not None:
                    cr_layer.bias.copy_(mod.bias.detach().to(dtype=mod.weight.dtype, device=shared_qdata.device))

        if canonical_path == "":
            target = cr_layer
        else:
            for _, parent, attr in paths:
                assert parent is not None and attr is not None
                setattr(parent, attr, cr_layer)

        qid = id(cr_layer.cr8_qdata)
        if qid not in counted_qdata_ids:
            counted_qdata_ids.add(qid)
            quantized_params += int(mod.in_features * mod.out_features)

        quantized_modules[canonical_path] = {
            "in_features": int(mod.in_features),
            "out_features": int(mod.out_features),
            "rot_size": int(cr_layer.cr8_rot_size),
            "original_dtype": str(mod.weight.dtype).removeprefix("torch."),
            "bias": mod.bias is not None,
        }
        for alias_path, _, _ in paths[1:]:
            shared_module_aliases[alias_path] = canonical_path

    target.eval()
    seen_sd_ids: set[int] = set()
    quant_bytes = 0
    for t in target.state_dict().values():
        tid = id(t)
        if tid not in seen_sd_ids:
            seen_sd_ids.add(tid)
            quant_bytes += int(t.numel()) * int(t.element_size())

    manifest: dict[str, Any] = {
        "format_version": 1,
        "quantization": "convrot8",
        "max_rotation_size": int(max_rotation_size),
        "min_weight_elems": int(min_weight_elems),
        "quantized_modules": quantized_modules,
        "skipped_linear_modules": skipped_modules,
        "quantized_module_count": len(quantized_modules),
        "quantized_parameter_count": int(quantized_params),
        "total_parameter_count": int(total_params),
        "quantized_parameter_fraction": (quantized_params / total_params if total_params else 0.0),
        "original_tensor_bytes": int(orig_bytes),
        "quantized_tensor_bytes": int(quant_bytes),
    }
    if shared_module_aliases:
        manifest["shared_module_aliases"] = shared_module_aliases
    return target, manifest


def _collect_object_aliases(
    root: nn.Module,
    persisted_keys: set[str],
    shared_module_aliases: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, torch.Tensor]]:
    """Discover tied `Parameter` / `Buffer` Python objects and select canonical keys strictly from persisted keys."""
    entries = _walk_module_aliases(root)
    alias_mod_prefixes = tuple(f"{a}." for a in shared_module_aliases)
    alias_mod_set = set(shared_module_aliases.keys())

    # Map id(obj) -> list of (dotted_key, is_persisted, tensor)
    by_obj_id: dict[int, list[tuple[str, bool, torch.Tensor]]] = {}
    all_persisted_tensors: dict[str, torch.Tensor] = {}

    for mod_path, mod, _, _ in entries:
        if mod_path in alias_mod_set or any(mod_path.startswith(p) for p in alias_mod_prefixes):
            continue
        prefix = f"{mod_path}." if mod_path else ""
        for pname, param in mod._parameters.items():
            if param is None:
                continue
            key = f"{prefix}{pname}"
            pers = key in persisted_keys
            if pers:
                all_persisted_tensors[key] = param
            by_obj_id.setdefault(id(param), []).append((key, pers, param))
        for bname, buf in mod._buffers.items():
            if buf is None:
                continue
            key = f"{prefix}{bname}"
            pers = key in persisted_keys
            if pers:
                all_persisted_tensors[key] = buf
            by_obj_id.setdefault(id(buf), []).append((key, pers, buf))

    shared_object_aliases: dict[str, str] = {}
    for occurrences in by_obj_id.values():
        if len(occurrences) < 2:
            continue
        # Canonical key MUST come from actually persisted keys in state_dict().
        persisted_occ = [occ for occ in occurrences if occ[1]]
        if not persisted_occ:
            continue
        canonical_key = persisted_occ[0][0]
        for key, _, _ in occurrences:
            if key != canonical_key:
                shared_object_aliases[key] = canonical_key
    return shared_object_aliases, all_persisted_tensors


def _get_parent_and_attr(root: nn.Module, dotted_key: str) -> tuple[nn.Module, str]:
    parts = dotted_key.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _get_param_or_buffer(root: nn.Module, dotted_key: str) -> torch.Tensor:
    parent, attr = _get_parent_and_attr(root, dotted_key)
    if attr in parent._parameters and parent._parameters[attr] is not None:
        return parent._parameters[attr]
    if attr in parent._buffers and parent._buffers[attr] is not None:
        return parent._buffers[attr]
    raise KeyError(f"Parameter or buffer {dotted_key!r} not found on model")


def _rebind_param_or_buffer(root: nn.Module, alias_key: str, target_obj: torch.Tensor) -> None:
    parent, attr = _get_parent_and_attr(root, alias_key)
    if attr in parent._parameters:
        if not isinstance(target_obj, nn.Parameter):
            raise TypeError(
                f"Cannot bind parameter {alias_key!r} to non-Parameter object {type(target_obj).__name__}"
            )
        parent._parameters[attr] = target_obj
    elif attr in parent._buffers:
        parent._buffers[attr] = target_obj
    else:
        raise KeyError(f"Alias target {alias_key!r} is neither a parameter nor a buffer")


def save_convrot8_weights(
    model: nn.Module,
    output_dir: Path | str,
    *,
    max_rotation_size: int = DEFAULT_CONVROT_MAX_ROTATION_SIZE,
    min_weight_elems: int = 4096,
    protected_substrings: Sequence[str] = (),
    extra_manifest: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Quantize `model` (if not already quantized) and save `model.safetensors` + `convrot_config.json`.

    Supports real floating-point, integer, and boolean tensors (complex tensors are rejected).
    Preserves exact identity for tied modules and tied `Parameter`/`Buffer` objects; rejects
    partially overlapping or unaliased shared-storage views with a clear `ValueError`.
    """
    import safetensors.torch as st

    out_d = Path(output_dir).resolve()
    if out_d.exists() and any(out_d.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {out_d}")
    out_d.parent.mkdir(parents=True, exist_ok=True)

    raw = _unwrap_framework_wrapper(model)

    with torch.inference_mode(False), torch.no_grad():
        q_model, manifest = quantize_module_convrot8(
            raw,
            max_rotation_size=max_rotation_size,
            min_weight_elems=min_weight_elems,
            protected_substrings=protected_substrings,
            inplace=False,
        )

    if extra_manifest:
        extra = dict(extra_manifest)
        reserved_manifest_keys = set(manifest.keys()) | {"shared_module_aliases", "shared_object_aliases"}
        conflicts = sorted(reserved_manifest_keys.intersection(extra.keys()))
        if conflicts:
            raise ValueError(f"extra_manifest cannot override reserved manifest keys: {conflicts}")
        manifest.update(extra)

    shared_mod_aliases: dict[str, str] = dict(manifest.get("shared_module_aliases", {}))
    raw_sd, shared_obj_aliases, canonical_pool, canonical_keys = _validate_persistable_state(
        q_model, shared_mod_aliases=shared_mod_aliases
    )
    if shared_obj_aliases:
        manifest["shared_object_aliases"] = shared_obj_aliases

    # Materialize lazy neg views before writing safetensors.
    sd_cpu: dict[str, torch.Tensor] = {}
    for k in canonical_keys:
        t = canonical_pool.get(k, raw_sd[k])
        sd_cpu[k] = t.detach().resolve_neg().cpu().contiguous()

    stage_root = Path(tempfile.mkdtemp(prefix=".convrot8-stage-", dir=out_d.parent))
    stage_d = stage_root / "bundle"
    stage_d.mkdir()
    try:
        st.save_file(sd_cpu, str(stage_d / "model.safetensors"), metadata={"format": "pt", "quantization": "convrot8"})
        (stage_d / "convrot_config.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if not out_d.exists():
            os.replace(stage_d, out_d)
        else:
            bak_d = out_d.parent / f".{out_d.name}.bak-{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex[:8]}"
            if bak_d.exists():
                shutil.rmtree(bak_d, ignore_errors=True)
            os.replace(out_d, bak_d)
            try:
                os.replace(stage_d, out_d)
            except Exception:
                os.replace(bak_d, out_d)
                raise
            shutil.rmtree(bak_d, ignore_errors=True)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    return manifest


def load_convrot8_weights(
    model: nn.Module,
    bundle_dir: Path | str,
    *,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Install `ConvRotLinear` layers onto `model` and load weights from `bundle_dir`.

    Uses `strict=True, assign=True` to validate all keys and preserve saved parameter dtypes
    (FP32/BF16/FP16), and restores exact Python object identity for tied modules and
    tied `Parameter`/`Buffer` objects.
    """
    import safetensors.torch as st

    b_dir = Path(bundle_dir).resolve()
    manifest = json.loads((b_dir / "convrot_config.json").read_text(encoding="utf-8"))
    if manifest.get("quantization") != "convrot8" or manifest.get("format_version") != 1:
        raise ValueError(f"Invalid ConvRot8 bundle manifest in {b_dir}")

    shared_mod_aliases: dict[str, str] = dict(manifest.get("shared_module_aliases", {}))
    shared_obj_aliases: dict[str, str] = dict(manifest.get("shared_object_aliases", {}))

    with torch.inference_mode(False), torch.no_grad():
        target = _unwrap_framework_wrapper(model).eval()
        installed_cr: dict[str, ConvRotLinear] = {}

        for module_name, spec in manifest["quantized_modules"].items():
            orig = target if module_name == "" else target.get_submodule(module_name)
            if not isinstance(orig, nn.Linear):
                raise TypeError(f"Expected nn.Linear at {module_name!r}, got {type(orig).__name__}")
            orig_dt = getattr(torch, str(spec["original_dtype"]))
            cr = ConvRotLinear(
                int(spec["in_features"]),
                int(spec["out_features"]),
                bias=bool(spec["bias"]),
                rot_size=int(spec["rot_size"]),
                original_dtype=orig_dt,
                device="cpu",
            )
            installed_cr[module_name] = cr
            if module_name == "":
                target = cr
            else:
                _replace_module(target, module_name, cr)

        for alias_mod, canonical_mod in shared_mod_aliases.items():
            if canonical_mod in installed_cr:
                _replace_module(target, alias_mod, installed_cr[canonical_mod])
            else:
                _replace_module(target, alias_mod, target.get_submodule(canonical_mod))

        dev = _resolve_device(device)
        state = st.load_file(str(b_dir / "model.safetensors"), device=str(dev))
        target.to(dev)

        # Expand persisted module aliases and object aliases into state dict so
        # load_state_dict(strict=True, assign=True) validates every key PyTorch expects.
        expected_keys = set(target.state_dict().keys())
        expanded_state = dict(state)
        for alias_mod, canonical_mod in shared_mod_aliases.items():
            alias_prefix = f"{alias_mod}."
            canon_prefix = f"{canonical_mod}."
            for k, v in list(state.items()):
                if k.startswith(canon_prefix):
                    ak = alias_prefix + k[len(canon_prefix) :]
                    if ak in expected_keys and ak not in expanded_state:
                        expanded_state[ak] = v
        for alias_key, canonical_key in shared_obj_aliases.items():
            if alias_key in expected_keys and alias_key not in expanded_state:
                if canonical_key not in expanded_state:
                    raise RuntimeError(
                        f"ConvRot8 bundle missing canonical tensor {canonical_key!r} for alias {alias_key!r}"
                    )
                expanded_state[alias_key] = expanded_state[canonical_key]

        target.load_state_dict(expanded_state, strict=True, assign=True)

        # Rebind tied Parameter/Buffer objects (including non-persistent buffers pointing to persisted objects)
        # so exact Python object identity (`is`) is restored across subsequent `.double()` / in-place ops.
        for alias_key, canonical_key in shared_obj_aliases.items():
            canonical_obj = _get_param_or_buffer(target, canonical_key)
            _rebind_param_or_buffer(target, alias_key, canonical_obj)

        target.eval()
    return target, manifest
