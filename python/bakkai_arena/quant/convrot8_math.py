"""Pure-NumPy Regular Hadamard rotation and ConvRot8 W8A8 weight quantization math.

Implements the block-diagonal Regular Hadamard rotation (power-of-four block sizes
built via Kronecker products of the 4x4 regular Hadamard matrix) and per-row symmetric
INT8 quantization with zero dependency on PyTorch, ONNX, or safetensors.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

CONVROT_BLOCK: int = 16
DEFAULT_CONVROT_MAX_ROTATION_SIZE: int = 256

_R4 = np.array(
    [
        [1.0, 1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0, 1.0],
    ],
    dtype=np.float32,
)


def largest_pow4_divisor(value: int) -> int:
    """Return the largest power-of-four integer dividing positive `value`."""
    val = int(value)
    if val <= 0:
        raise ValueError(f"A power-of-four divisor requires a positive dimension, got {value}")
    divisor = 1
    while val >= 4 and val % 4 == 0:
        val //= 4
        divisor *= 4
    return divisor


def rotation_size_for(
    in_features: int,
    max_rotation_size: int = DEFAULT_CONVROT_MAX_ROTATION_SIZE,
) -> int:
    """Select the largest power-of-four ConvRot8 block size `<= max_rotation_size` dividing `in_features`."""
    max_r = int(max_rotation_size)
    if max_r <= 0:
        raise ValueError(f"max_rotation_size must be positive, got {max_rotation_size}")
    pow4_cap = 1
    while pow4_cap * 4 <= max_r:
        pow4_cap *= 4
    return min(pow4_cap, largest_pow4_divisor(int(in_features)))


def linear_is_convrot8_eligible(
    in_features: int,
    out_features: int,
    max_rotation_size: int = DEFAULT_CONVROT_MAX_ROTATION_SIZE,
) -> bool:
    """Check ConvRot8 shape eligibility (`in % 16 == 0`, `out % 8 == 0`, `rot_size >= 16`)."""
    in_f = int(in_features)
    out_f = int(out_features)
    return (
        in_f > 0
        and out_f > 0
        and in_f % CONVROT_BLOCK == 0
        and out_f % 8 == 0
        and rotation_size_for(in_f, max_rotation_size) >= CONVROT_BLOCK
    )


def _is_power_of_four(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0 and ((n.bit_length() - 1) % 2 == 0)


@lru_cache(maxsize=None)
def regular_hadamard_numpy(rot_size: int) -> np.ndarray:
    """Return a cached read-only FP32 Regular Hadamard matrix `H_r` (`H_r^T = H_r`, `H_r^2 = I_r`)."""
    r = int(rot_size)
    if not _is_power_of_four(r):
        raise ValueError(f"rot_size must be a power of 4, got {rot_size}")
    if r == 1:
        mat = np.ones((1, 1), dtype=np.float32)
        mat.setflags(write=False)
        return mat
    mat = _R4
    while mat.shape[0] < r:
        mat = np.kron(mat, _R4)
    out = np.ascontiguousarray(mat / np.float32(r**0.5), dtype=np.float32)
    out.setflags(write=False)
    return out


def rotate_numpy(tensor: np.ndarray, rot_size: int) -> np.ndarray:
    """Apply block-diagonal self-inverse Regular Hadamard rotation `H_{rot_size}` along the last axis."""
    arr = np.asarray(tensor, dtype=np.float32)
    r = int(rot_size)
    if not _is_power_of_four(r):
        raise ValueError(f"rot_size must be a power of 4, got {rot_size}")
    if r == 1:
        return arr
    if arr.ndim == 0 or arr.shape[-1] % r != 0:
        raise ValueError(f"Last dimension of shape {arr.shape} must be divisible by rot_size={r}")
    matrix = regular_hadamard_numpy(r)
    shape = arr.shape
    blocks = arr.reshape(-1, shape[-1] // r, r)
    return np.ascontiguousarray((blocks @ matrix).reshape(shape), dtype=np.float32)


def quantize_int8_rows_numpy(
    tensor: np.ndarray,
    qmax: int = 127,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT8 quantization (`scales = max(|row|) / qmax`, zero rows safe)."""
    arr = np.asarray(tensor, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for row quantization, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return (
            np.empty(arr.shape, dtype=np.int8),
            np.empty((0,), dtype=np.float32),
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("quantize_int8_rows_numpy requires finite input values (no NaN or Inf)")
    if arr.shape[1] == 0:
        return (
            np.empty(arr.shape, dtype=np.int8),
            np.ones((arr.shape[0],), dtype=np.float32),
        )
    scales = np.max(np.abs(arr), axis=1) / np.float32(qmax)
    if not bool(np.all(np.isfinite(scales))):
        raise ValueError("quantize_int8_rows_numpy produced non-finite quantization scales")
    scales = np.where(scales > 0.0, scales, np.float32(1.0)).astype(np.float32, copy=False)
    qdata = np.clip(np.rint(arr / scales[:, None]), -qmax, qmax).astype(np.int8)
    return np.ascontiguousarray(qdata), np.ascontiguousarray(scales)


def quantize_weight_numpy(
    weight_out_in: np.ndarray,
    max_rotation_size: int = DEFAULT_CONVROT_MAX_ROTATION_SIZE,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Rotate 2D linear weight `[out, in]` with ConvRot8 `H_r` and quantize per-output-channel to INT8."""
    arr = np.asarray(weight_out_in, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"ConvRot8 weights must be rank 2, got shape {arr.shape}")
    out_features, in_features = int(arr.shape[0]), int(arr.shape[1])
    if not linear_is_convrot8_eligible(in_features, out_features, max_rotation_size):
        raise ValueError(
            f"ConvRot8 requires in_features % 16 == 0, out_features % 8 == 0, and rot_size >= 16; "
            f"got ({out_features}, {in_features}) with max_rotation_size={max_rotation_size}"
        )
    rot_size = rotation_size_for(in_features, max_rotation_size)
    w_rot = rotate_numpy(arr, rot_size)
    qdata, scales = quantize_int8_rows_numpy(w_rot, qmax=127)
    return qdata, scales, rot_size
