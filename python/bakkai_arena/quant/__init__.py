"""ConvRot8 W8A8 quantization subpackage (pure-NumPy math, ONNX graph rewriting, and PyTorch/Triton kernels)."""

from __future__ import annotations

import importlib
from typing import Any

from . import convrot8_math
from .convrot8_math import (
    CONVROT_BLOCK,
    DEFAULT_CONVROT_MAX_ROTATION_SIZE,
    largest_pow4_divisor,
    linear_is_convrot8_eligible,
    quantize_int8_rows_numpy,
    quantize_weight_numpy,
    regular_hadamard_numpy,
    rotate_numpy,
    rotation_size_for,
)

_LAZY_SUBMODULES = {
    "convrot8_onnx": ".convrot8_onnx",
    "convrot8_torch": ".convrot8_torch",
}

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "quantize_convrot8_onnx": (".convrot8_onnx", "quantize_convrot8_onnx"),
    "ConvRotLinear": (".convrot8_torch", "ConvRotLinear"),
    "convrot_linear_cat": (".convrot8_torch", "convrot_linear_cat"),
    "has_convrot8_modules": (".convrot8_torch", "has_convrot8_modules"),
    "int8_mm_supported": (".convrot8_torch", "int8_mm_supported"),
    "load_convrot8_weights": (".convrot8_torch", "load_convrot8_weights"),
    "quantize_int8_rows": (".convrot8_torch", "quantize_int8_rows"),
    "quantize_int8_rows_fused": (".convrot8_torch", "quantize_int8_rows_fused"),
    "quantize_module_convrot8": (".convrot8_torch", "quantize_module_convrot8"),
    "quantize_weight": (".convrot8_torch", "quantize_weight"),
    "regular_hadamard": (".convrot8_torch", "regular_hadamard"),
    "rotate": (".convrot8_torch", "rotate"),
    "save_convrot8_weights": (".convrot8_torch", "save_convrot8_weights"),
}

__all__ = [
    "CONVROT_BLOCK",
    "DEFAULT_CONVROT_MAX_ROTATION_SIZE",
    "ConvRotLinear",
    "convrot8_math",
    "convrot8_onnx",
    "convrot8_torch",
    "convrot_linear_cat",
    "has_convrot8_modules",
    "int8_mm_supported",
    "largest_pow4_divisor",
    "linear_is_convrot8_eligible",
    "load_convrot8_weights",
    "quantize_convrot8_onnx",
    "quantize_int8_rows",
    "quantize_int8_rows_fused",
    "quantize_int8_rows_numpy",
    "quantize_module_convrot8",
    "quantize_weight",
    "quantize_weight_numpy",
    "regular_hadamard",
    "regular_hadamard_numpy",
    "rotate",
    "rotate_numpy",
    "rotation_size_for",
    "save_convrot8_weights",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(_LAZY_SUBMODULES[name], __name__)
        globals()[name] = mod
        return mod
    if name in _LAZY_ATTRS:
        mod_path, attr = _LAZY_ATTRS[name]
        mod = importlib.import_module(mod_path, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
