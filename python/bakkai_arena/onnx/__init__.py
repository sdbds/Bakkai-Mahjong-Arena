"""Generic ONNX graph optimization, shared-weight packing, verification, CPU runtime, and PyTorch export."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_SUBMODULES = {
    "export": ".export",
    "packing": ".packing",
    "passes": ".passes",
    "runtime": ".runtime",
    "verify": ".verify",
}

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "assert_no_control_flow_subgraphs": (".passes", "assert_no_control_flow_subgraphs"),
    "compress_weights_to_fp16": (".passes", "compress_weights_to_fp16"),
    "compress_weights_to_fp16_with_stats": (".passes", "compress_weights_to_fp16_with_stats"),
    "detect_batch_dependence": (".passes", "detect_batch_dependence"),
    "embed_metadata": (".passes", "embed_metadata"),
    "fold_static_weight_concats": (".passes", "fold_static_weight_concats"),
    "fold_static_weight_transposes": (".passes", "fold_static_weight_transposes"),
    "fuse_ort_contrib_ops": (".passes", "fuse_ort_contrib_ops"),
    "fuse_simplified_layernorm": (".passes", "fuse_simplified_layernorm"),
    "has_control_flow_subgraphs": (".passes", "has_control_flow_subgraphs"),
    "infer_tensor_last_dims": (".passes", "infer_tensor_last_dims"),
    "infer_tensor_shapes": (".passes", "infer_tensor_shapes"),
    "lower_gemm_to_matmul_add": (".passes", "lower_gemm_to_matmul_add"),
    "optimize_and_quantize_onnx": (".passes", "optimize_and_quantize_onnx"),
    "select_matmul_nodes_for_quantization": (".passes", "select_matmul_nodes_for_quantization"),
    "strip_debug_metadata": (".passes", "strip_debug_metadata"),
    "uses_ort_extensions": (".passes", "uses_ort_extensions"),
    "file_record": (".packing", "file_record"),
    "pack_onnx_bundle": (".packing", "pack_onnx_bundle"),
    "sha256_file": (".packing", "sha256_file"),
    "write_split_graphs": (".packing", "write_split_graphs"),
    "verify_bundle": (".verify", "verify_bundle"),
    "ModelSpec": (".runtime", "ModelSpec"),
    "SharedOnnxRuntime": (".runtime", "SharedOnnxRuntime"),
    "collect_protected_weight_fingerprints": (".export", "collect_protected_weight_fingerprints"),
    "export_torch_to_onnx": (".export", "export_torch_to_onnx"),
    "verify_onnx_parity": (".export", "verify_onnx_parity"),
}

__all__ = sorted([*_LAZY_SUBMODULES.keys(), *_LAZY_ATTRS.keys()])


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
