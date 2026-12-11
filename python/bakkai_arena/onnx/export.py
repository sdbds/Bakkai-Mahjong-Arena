"""Generic PyTorch -> ONNX export, protected weight fingerprinting, and ORT parity verification."""

from __future__ import annotations

import hashlib
import inspect
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx

from ..quant.convrot8_math import DEFAULT_CONVROT_MAX_ROTATION_SIZE
from .passes import embed_metadata, optimize_and_quantize_onnx, strip_debug_metadata, uses_ort_extensions


def collect_protected_weight_fingerprints(
    model: Any,
    protected_substrings: Sequence[str],
) -> set[tuple[tuple[int, ...], bytes]]:
    """Collect `(shape, sha256)` fingerprints (original and transposed) for 2D protected parameters/buffers."""
    prot = tuple(s.lower() for s in protected_substrings)
    fps: set[tuple[tuple[int, ...], bytes]] = set()
    if not prot:
        return fps
    items = list(model.named_parameters()) + list(model.named_buffers())
    for name, tensor in items:
        if tensor is None or not tensor.is_floating_point() or tensor.ndim != 2:
            continue
        lname = name.lower()
        if not any(sub in lname for sub in prot):
            continue
        arr = np.ascontiguousarray(tensor.detach().cpu().float().numpy(), dtype=np.float32)
        fps.add((arr.shape, hashlib.sha256(arr.tobytes()).digest()))
        arr_t = np.ascontiguousarray(arr.T, dtype=np.float32)
        fps.add((arr_t.shape, hashlib.sha256(arr_t.tobytes()).digest()))
    return fps


def verify_onnx_parity(
    onnx_path: Path | str,
    input_feed: Mapping[str, np.ndarray],
    reference_outputs: Mapping[str, np.ndarray] | Sequence[np.ndarray],
    *,
    output_names: Sequence[str] | None = None,
    atol: float = 1e-3,
    providers: Sequence[str] = ("CPUExecutionProvider",),
) -> dict[str, float]:
    """Run an ONNX file in ORT and verify max absolute error against reference NumPy arrays."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=list(providers))
    names = list(output_names) if output_names is not None else [o.name for o in sess.get_outputs()]
    ort_outs = sess.run(names, dict(input_feed))
    if isinstance(reference_outputs, Mapping):
        refs = [np.asarray(reference_outputs[n]) for n in names]
    else:
        refs = [np.asarray(r) for r in reference_outputs]
    if len(refs) != len(ort_outs):
        raise ValueError(f"Expected {len(ort_outs)} reference outputs, got {len(refs)}")
    diffs: dict[str, float] = {}
    for name, ref_np, got_np in zip(names, refs, ort_outs, strict=True):
        if ref_np.shape != got_np.shape:
            raise ValueError(
                f"ONNX parity shape mismatch on {name!r}: expected {ref_np.shape}, got {got_np.shape}"
            )
        if ref_np.size == 0:
            diffs[name] = 0.0
            continue
        if np.issubdtype(ref_np.dtype, np.integer) and np.issubdtype(got_np.dtype, np.integer):
            diff = float(np.max(np.abs(ref_np.astype(np.int64) - got_np.astype(np.int64))))
        else:
            diff = float(np.max(np.abs(ref_np.astype(np.float64) - got_np.astype(np.float64))))
        diffs[name] = diff
        if not np.isfinite(diff) or diff > float(atol):
            raise ValueError(f"ONNX parity mismatch on {name!r}: max_diff={diff:.6f} > atol={atol}")
    return diffs


def _ensure_dynamo_export_supported() -> None:
    import torch

    sig = inspect.signature(torch.onnx.export)
    if "dynamo" not in sig.parameters:
        raise RuntimeError(
            "torch.onnx.export(..., dynamo=True) is unavailable in this PyTorch version. "
            "Install bakkai-mahjong-arena[export] (torch>=2.15.0, onnxscript>=0.7.2) or pass dynamo=False."
        )
    try:
        import onnxscript  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "onnxscript is required for dynamo=True ONNX export. "
            "Install bakkai-mahjong-arena[export] (onnxscript>=0.7.2) or pass dynamo=False."
        ) from exc


def export_torch_to_onnx(
    model: Any,
    sample_inputs: tuple[Any, ...] | Any,
    output_path: Path | str,
    *,
    input_names: Sequence[str],
    output_names: Sequence[str],
    dynamic_shapes: Any = None,
    opset_version: int = 20,
    dynamo: bool = True,
    quantize_convrot8: bool = False,
    convrot8_act_mode: str = "per_row",
    convrot8_weight_dtype: str = "int8",
    convrot8_max_rotation_size: int = DEFAULT_CONVROT_MAX_ROTATION_SIZE,
    weight_fp16: bool = False,
    fp16_min_elements: int = 256,
    fp16_max_abs: float = 65000.0,
    ort_simplified_layernorm: bool = False,
    ort_contrib_fusion: bool = False,
    protected_substrings: Sequence[str] = (),
    strip_metadata: bool = True,
    metadata: Mapping[str, Any] | None = None,
    verify: bool = True,
    atol: float | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Export a PyTorch `nn.Module` to a single self-contained ONNX file with optional ConvRot8/FP16 passes."""
    import torch

    from ..quant.convrot8_torch import has_convrot8_modules

    if has_convrot8_modules(model):
        raise TypeError(
            "export_torch_to_onnx expects an unquantized float model; "
            "pass quantize_convrot8=True to quantize the exported ONNX graph."
        )
    if quantize_convrot8 and weight_fp16:
        raise ValueError("quantize_convrot8 and weight_fp16 are mutually exclusive")
    if dynamo:
        _ensure_dynamo_export_supported()

    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    args = sample_inputs if isinstance(sample_inputs, tuple) else (sample_inputs,)
    prot_fps = collect_protected_weight_fingerprints(model, protected_substrings)

    with tempfile.TemporaryDirectory(prefix=".onnx-export-", dir=out_p.parent) as tmp:
        tmp_onnx = Path(tmp) / out_p.name
        export_kwargs: dict[str, Any] = {
            "input_names": list(input_names),
            "output_names": list(output_names),
            "opset_version": int(opset_version),
        }
        if dynamo:
            export_kwargs["dynamo"] = True
            if dynamic_shapes is not None:
                export_kwargs["dynamic_shapes"] = dynamic_shapes
            prog = torch.onnx.export(model, args, **export_kwargs)
            prog.save(str(tmp_onnx))
        else:
            if dynamic_shapes is not None:
                raise ValueError("dynamic_shapes is only supported when dynamo=True")
            if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                export_kwargs["dynamo"] = False
            torch.onnx.export(model, args, str(tmp_onnx), **export_kwargs)

        mp = onnx.load(str(tmp_onnx), load_external_data=True)
        mp, stats = optimize_and_quantize_onnx(
            mp,
            quantize_convrot8=quantize_convrot8,
            convrot8_act_mode=convrot8_act_mode,
            convrot8_weight_dtype=convrot8_weight_dtype,
            convrot8_max_rotation_size=convrot8_max_rotation_size,
            weight_fp16=weight_fp16,
            fp16_min_elements=fp16_min_elements,
            fp16_max_abs=fp16_max_abs,
            ort_simplified_layernorm=ort_simplified_layernorm,
            ort_contrib_fusion=ort_contrib_fusion,
            protected_substrings=protected_substrings,
            protected_fingerprints=prot_fps,
        )
        if strip_metadata:
            strip_debug_metadata(mp)
        if metadata:
            embed_metadata(mp, metadata)
        onnx.save_model(mp, str(tmp_onnx), save_as_external_data=False)

        if verify:
            loaded = onnx.load(str(tmp_onnx), load_external_data=False)
            if not uses_ort_extensions(loaded):
                onnx.checker.check_model(loaded, full_check=True)
            with torch.inference_mode():
                ref = model(*args)
            ref_tuple = ref if isinstance(ref, (tuple, list)) else (ref,)
            feed = {name: t.detach().cpu().numpy() for name, t in zip(input_names, args, strict=True)}
            eff_atol = (
                (1.0e-1 if quantize_convrot8 else (1.5e-2 if weight_fp16 else 1e-3))
                if atol is None
                else float(atol)
            )
            stats["parity_max_diff"] = verify_onnx_parity(
                tmp_onnx,
                feed,
                [r.detach().cpu().numpy() for r in ref_tuple],
                output_names=output_names,
                atol=eff_atol,
            )

        os.replace(tmp_onnx, out_p)
        Path(f"{out_p}.data").unlink(missing_ok=True)

    stats["row_independent"] = False if (quantize_convrot8 and convrot8_act_mode == "per_tensor") else None
    return out_p, stats
