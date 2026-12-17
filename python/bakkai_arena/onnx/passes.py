"""Generic ONNX graph optimization, folding, fusion, and metadata passes (NumPy + ONNX only)."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, helper, numpy_helper

from ..quant.convrot8_math import DEFAULT_CONVROT_MAX_ROTATION_SIZE, linear_is_convrot8_eligible

_STANDARD_DOMAINS = ("", "ai.onnx")
_FUSED_MATMUL_DTYPES = frozenset(
    {TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16, TensorProto.DOUBLE}
)
_QUICK_GELU_DTYPES = frozenset({TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16})


def _is_standard_op(node: onnx.NodeProto, op_type: str) -> bool:
    return node.domain in _STANDARD_DOMAINS and node.op_type == op_type


def has_control_flow_subgraphs(model_proto: onnx.ModelProto) -> bool:
    """Return True if any node in `model_proto.graph` carries a subgraph attribute (`If`/`Loop`/`Scan`)."""
    for node in model_proto.graph.node:
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH or attr.type == AttributeProto.GRAPHS:
                return True
    return False


def assert_no_control_flow_subgraphs(model_proto: onnx.ModelProto, *, pass_name: str = "ONNX pass") -> None:
    """Raise `ValueError` if `model_proto` contains control-flow subgraphs."""
    if has_control_flow_subgraphs(model_proto):
        raise ValueError(
            f"{pass_name} does not support graphs containing control-flow subgraphs (If/Loop/Scan)"
        )


def uses_ort_extensions(model_proto: onnx.ModelProto) -> bool:
    """Return True if `model_proto` contains ORT-specific ops (`SimplifiedLayerNormalization` or `com.microsoft`)."""
    if any(op.domain == "com.microsoft" for op in model_proto.opset_import):
        return True
    for node in model_proto.graph.node:
        if node.domain == "com.microsoft":
            return True
        if node.domain in _STANDARD_DOMAINS and node.op_type == "SimplifiedLayerNormalization":
            return True
    return False


def detect_batch_dependence(model_proto: onnx.ModelProto) -> bool | None:
    """Return `False` when known batch-dependent ops (`DynamicQuantizeLinear`) exist, else `None` (unknown).

    Absence of `DynamicQuantizeLinear` does NOT prove a graph is row-independent.
    """
    for node in model_proto.graph.node:
        if _is_standard_op(node, "DynamicQuantizeLinear"):
            return False
    return None


def _collect_used_names(graph: onnx.GraphProto) -> set[str]:
    used: set[str] = {i.name for i in graph.initializer if i.name}
    used.update(vi.name for vi in graph.input if vi.name)
    used.update(vo.name for vo in graph.output if vo.name)
    for n in graph.node:
        used.update(inp for inp in n.input if inp)
        used.update(out for out in n.output if out)
    return used


def _collect_used_node_names(graph: onnx.GraphProto) -> set[str]:
    return {n.name for n in graph.node if n.name}


def _alloc_name(used: set[str], base: str) -> str:
    cand = base
    idx = 0
    while cand in used:
        idx += 1
        cand = f"{base}_{idx}"
    used.add(cand)
    return cand


def _collect_tensor_dtypes(model_proto: onnx.ModelProto) -> dict[str, int]:
    dtypes: dict[str, int] = {}

    def _record_vi(vi: onnx.ValueInfoProto) -> None:
        if vi.name and vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type:
            dtypes.setdefault(vi.name, int(vi.type.tensor_type.elem_type))

    for init in model_proto.graph.initializer:
        if init.name and init.data_type:
            dtypes[init.name] = int(init.data_type)

    inferred = model_proto
    try:
        inferred = onnx.shape_inference.infer_shapes(model_proto)
    except Exception:
        pass
    for coll in (inferred.graph.input, inferred.graph.value_info, inferred.graph.output):
        for vi in coll:
            _record_vi(vi)
    for coll in (model_proto.graph.input, model_proto.graph.value_info, model_proto.graph.output):
        for vi in coll:
            _record_vi(vi)
    return dtypes


def infer_tensor_shapes(model_proto: onnx.ModelProto) -> dict[str, tuple[int | str, ...]]:
    """Infer static/symbolic tensor shapes via `onnx.shape_inference`."""
    shapes: dict[str, tuple[int | str, ...]] = {}

    def _collect(mp: onnx.ModelProto) -> None:
        g = mp.graph
        for vi in list(g.input) + list(g.value_info) + list(g.output):
            if not vi.type.HasField("tensor_type"):
                continue
            tt = vi.type.tensor_type
            if tt.HasField("shape") and len(tt.shape.dim) >= 1:
                dims: list[int | str] = []
                ok = True
                for d in tt.shape.dim:
                    if d.HasField("dim_value") and d.dim_value > 0:
                        dims.append(int(d.dim_value))
                    elif d.HasField("dim_param") and d.dim_param:
                        dims.append(str(d.dim_param))
                    else:
                        ok = False
                        break
                if ok:
                    shapes[vi.name] = tuple(dims)
        for init in g.initializer:
            if len(init.dims) >= 1:
                shapes[init.name] = tuple(int(v) for v in init.dims)

    _collect(model_proto)
    try:
        inferred = onnx.shape_inference.infer_shapes(model_proto)
        _collect(inferred)
    except Exception:
        pass
    return shapes


def infer_tensor_last_dims(model_proto: onnx.ModelProto) -> dict[str, int]:
    """Infer static trailing dimension `C` for ONNX graph tensors."""
    shapes = infer_tensor_shapes(model_proto)
    return {k: int(v[-1]) for k, v in shapes.items() if v and isinstance(v[-1], int) and v[-1] > 0}


def strip_debug_metadata(model_proto: onnx.ModelProto) -> onnx.ModelProto:
    """Recursively clear node `metadata_props` across `model_proto.graph` and any nested subgraphs."""

    def _clear_graph(graph: onnx.GraphProto) -> None:
        for node in graph.node:
            node.ClearField("metadata_props")
            for attr in node.attribute:
                if attr.type == AttributeProto.GRAPH:
                    _clear_graph(attr.g)
                elif attr.type == AttributeProto.GRAPHS:
                    for sub in attr.graphs:
                        _clear_graph(sub)

    _clear_graph(model_proto.graph)
    return model_proto


def embed_metadata(model_proto: onnx.ModelProto, metadata: Mapping[str, Any]) -> onnx.ModelProto:
    """Upsert string key/value pairs into `model_proto.metadata_props` and return `model_proto`."""
    existing = {p.key: p for p in model_proto.metadata_props}
    for key, value in metadata.items():
        skey = str(key)
        sval = str(value)
        if skey in existing:
            existing[skey].value = sval
        else:
            prop = model_proto.metadata_props.add()
            prop.key = skey
            prop.value = sval
            existing[skey] = prop
    return model_proto


def fold_static_weight_concats(
    model_proto: onnx.ModelProto,
    *,
    protected_substrings: Sequence[str] = (),
) -> int:
    """Constant-fold standard-domain `Concat(init_0, init_1, ...)` over non-overridable initializers."""
    assert_no_control_flow_subgraphs(model_proto, pass_name="fold_static_weight_concats")
    prot = tuple(s.lower() for s in protected_substrings)
    graph = model_proto.graph
    graph_inputs = {vi.name for vi in graph.input if vi.name}
    graph_outputs = {vo.name for vo in graph.output if vo.name}
    total_folded = 0
    while True:
        inits = {i.name: i for i in graph.initializer}
        used_names = _collect_used_names(graph)
        remap: dict[str, str] = {}
        kept_nodes: list[onnx.NodeProto] = []
        folded_pass = 0
        for n in graph.node:
            if (
                _is_standard_op(n, "Concat")
                and len(n.input) >= 2
                and len(n.output) == 1
                and n.output[0] not in graph_outputs
                and all((inp in inits and inp not in graph_inputs) for inp in n.input)
            ):
                axis = 0
                for a in n.attribute:
                    if a.name == "axis":
                        axis = int(a.i)
                arrs = [numpy_helper.to_array(inits[inp]) for inp in n.input]
                if arrs and all(a.dtype == arrs[0].dtype and a.ndim == arrs[0].ndim for a in arrs):
                    arr_cat = np.concatenate(arrs, axis=axis)
                    prot_src = (
                        next((inp for inp in n.input if any(sub in inp.lower() for sub in prot)), None)
                        if prot
                        else None
                    )
                    base_name = prot_src if prot_src is not None else n.input[0]
                    cand = _alloc_name(used_names, f"{base_name}__cat")
                    graph.initializer.append(numpy_helper.from_array(arr_cat, name=cand))
                    remap[n.output[0]] = cand
                    folded_pass += 1
                    continue
            kept_nodes.append(n)
        if folded_pass == 0:
            break
        for n in kept_nodes:
            for j, inp in enumerate(n.input):
                if inp in remap:
                    n.input[j] = remap[inp]
        del graph.node[:]
        graph.node.extend(kept_nodes)
        live_refs: set[str] = graph_outputs | graph_inputs
        for n in graph.node:
            live_refs.update(inp for inp in n.input if inp)
        kept_inits = [i for i in graph.initializer if i.name in live_refs]
        del graph.initializer[:]
        graph.initializer.extend(kept_inits)
        total_folded += folded_pass
    return total_folded


def fold_static_weight_transposes(model_proto: onnx.ModelProto) -> int:
    """Constant-fold standard-domain `Transpose(static_initializer)` nodes into pre-transposed initializers."""
    assert_no_control_flow_subgraphs(model_proto, pass_name="fold_static_weight_transposes")
    graph = model_proto.graph
    inits = {i.name: i for i in graph.initializer}
    graph_inputs = {vi.name for vi in graph.input if vi.name}
    graph_outputs = {vo.name for vo in graph.output if vo.name}
    used_names = _collect_used_names(graph)
    folded_cache: dict[tuple[str, tuple[int, ...]], str] = {}
    remap: dict[str, str] = {}
    kept_nodes: list[onnx.NodeProto] = []
    folded = 0
    for n in graph.node:
        if (
            _is_standard_op(n, "Transpose")
            and len(n.input) == 1
            and len(n.output) == 1
            and n.input[0] in inits
            and n.input[0] not in graph_inputs
            and n.output[0] not in graph_outputs
        ):
            src = n.input[0]
            arr = numpy_helper.to_array(inits[src])
            perm = None
            for a in n.attribute:
                if a.name == "perm":
                    perm = tuple(int(v) for v in a.ints)
            if perm is None:
                perm = tuple(reversed(range(arr.ndim)))
            key = (src, perm)
            new_name = folded_cache.get(key)
            if new_name is None:
                arr_t = np.transpose(arr, axes=perm).copy()
                cand = _alloc_name(used_names, f"{src}__T")
                graph.initializer.append(numpy_helper.from_array(arr_t, name=cand))
                folded_cache[key] = cand
                new_name = cand
            remap[n.output[0]] = new_name
            folded += 1
            continue
        kept_nodes.append(n)
    if folded > 0:
        for n in kept_nodes:
            for j, inp in enumerate(n.input):
                if inp in remap:
                    n.input[j] = remap[inp]
        del graph.node[:]
        graph.node.extend(kept_nodes)
        live_refs: set[str] = graph_outputs | graph_inputs
        for n in graph.node:
            live_refs.update(inp for inp in n.input if inp)
        kept_inits = [i for i in graph.initializer if i.name in live_refs]
        del graph.initializer[:]
        graph.initializer.extend(kept_inits)
    return folded


def lower_gemm_to_matmul_add(
    model_proto: onnx.ModelProto,
    *,
    nodes_to_lower: Iterable[str] | None = None,
) -> int:
    """Lower standard-domain `Gemm(A, B, [C], transA=0, alpha=1.0, beta=1.0)` with non-overridable static `B`
    into `MatMul(A, B_use)` + optional `Add(., C)`."""
    assert_no_control_flow_subgraphs(model_proto, pass_name="lower_gemm_to_matmul_add")
    sel: set[str] | None = None if nodes_to_lower is None else set(nodes_to_lower)
    if sel is not None and not sel:
        return 0

    graph = model_proto.graph
    inits = {i.name: i for i in graph.initializer}
    graph_inputs = {vi.name for vi in graph.input if vi.name}
    graph_outputs = {vo.name for vo in graph.output if vo.name}
    used_names = _collect_used_names(graph)
    used_node_names = _collect_used_node_names(graph)
    transposed_cache: dict[str, str] = {}
    new_nodes: list[onnx.NodeProto] = []
    lowered = 0

    for idx, n in enumerate(graph.node):
        if _is_standard_op(n, "Gemm") and (sel is None or n.name in sel) and len(n.input) >= 2:
            b_name = n.input[1]
            if b_name in inits:
                if b_name in graph_inputs:
                    if sel is not None:
                        raise ValueError(
                            f"Gemm node {n.name!r} uses overridable graph-input weight {b_name!r} "
                            "and cannot be lowered with offline weight folding"
                        )
                    new_nodes.append(n)
                    continue
                attrs = {a.name: a for a in n.attribute}
                alpha = float(attrs["alpha"].f) if "alpha" in attrs else 1.0
                beta = float(attrs["beta"].f) if "beta" in attrs else 1.0
                trans_a = int(attrs["transA"].i) if "transA" in attrs else 0
                trans_b = int(attrs["transB"].i) if "transB" in attrs else 0
                has_bias = len(n.input) >= 3 and bool(n.input[2])
                if trans_a == 0 and alpha == 1.0 and (not has_bias or beta == 1.0):
                    if trans_b == 1:
                        b_use = transposed_cache.get(b_name)
                        if b_use is None:
                            arr = numpy_helper.to_array(inits[b_name]).T.copy()
                            cand = _alloc_name(used_names, f"{b_name}__bT")
                            graph.initializer.append(numpy_helper.from_array(arr, name=cand))
                            transposed_cache[b_name] = cand
                            b_use = cand
                    else:
                        b_use = b_name
                    base_node_name = n.name if n.name else f"gemm_{idx}"
                    mm_node_name = _alloc_name(used_node_names, f"{base_node_name}__mm")
                    if has_bias:
                        mm_out = _alloc_name(used_names, f"{n.output[0]}__mm")
                        add_node_name = _alloc_name(used_node_names, f"{base_node_name}__add")
                        new_nodes.append(helper.make_node("MatMul", [n.input[0], b_use], [mm_out], name=mm_node_name))
                        new_nodes.append(
                            helper.make_node("Add", [mm_out, n.input[2]], [n.output[0]], name=add_node_name)
                        )
                    else:
                        new_nodes.append(
                            helper.make_node("MatMul", [n.input[0], b_use], [n.output[0]], name=mm_node_name)
                        )
                    lowered += 1
                    continue
        new_nodes.append(n)

    if lowered == 0:
        return 0

    del graph.node[:]
    graph.node.extend(new_nodes)
    live_refs: set[str] = graph_outputs | graph_inputs
    for n in graph.node:
        live_refs.update(inp for inp in n.input if inp)
    kept_inits = [i for i in graph.initializer if i.name in live_refs]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)
    return lowered


def compress_weights_to_fp16_with_stats(
    model_proto: onnx.ModelProto,
    *,
    min_elements: int = 256,
    max_abs: float = 65000.0,
    min_ndim: int = 2,
    exclude_names: set[str] | frozenset[str] | Sequence[str] | None = None,
) -> tuple[onnx.ModelProto, dict[str, int]]:
    """Store large FP32 static weight initializers as FP16 + leading `Cast(FLOAT16 -> FLOAT)`."""
    assert_no_control_flow_subgraphs(model_proto, pass_name="compress_weights_to_fp16")
    graph = model_proto.graph
    graph_inputs = {vi.name for vi in graph.input if vi.name}
    graph_outputs = {vo.name for vo in graph.output if vo.name}
    excluded = set(exclude_names) if exclude_names is not None else set()
    used_names = _collect_used_names(graph)
    used_node_names = _collect_used_node_names(graph)

    init_map: dict[str, onnx.TensorProto] = {}
    cast_nodes: list[onnx.NodeProto] = []
    converted = 0
    kept_fp32 = 0

    for init in graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        if (
            init.name in graph_inputs
            or init.name in graph_outputs
            or init.name in excluded
            or len(init.dims) < int(min_ndim)
        ):
            kept_fp32 += 1
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < int(min_elements):
            kept_fp32 += 1
            continue
        if not np.isfinite(arr).all():
            kept_fp32 += 1
            continue
        if arr.size > 0 and float(np.max(np.abs(arr))) > float(max_abs):
            kept_fp32 += 1
            continue
        f16_name = _alloc_name(used_names, f"{init.name}__fp16")
        node_name = _alloc_name(used_node_names, f"Cast_{init.name}__fp16_to_fp32")
        init_map[init.name] = numpy_helper.from_array(arr.astype(np.float16), name=f16_name)
        cast_nodes.append(
            helper.make_node("Cast", inputs=[f16_name], outputs=[init.name], name=node_name, to=TensorProto.FLOAT)
        )
        converted += 1

    if converted > 0:
        new_inits = [init_map.get(i.name, i) for i in graph.initializer]
        del graph.initializer[:]
        graph.initializer.extend(new_inits)
        old_nodes = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes + old_nodes)

    return model_proto, {"converted_fp16": converted, "kept_fp32": kept_fp32}


def compress_weights_to_fp16(
    model_proto: onnx.ModelProto,
    *,
    min_elements: int = 256,
    max_abs: float = 65000.0,
    min_ndim: int = 2,
    exclude_names: set[str] | frozenset[str] | Sequence[str] | None = None,
) -> tuple[onnx.ModelProto, int]:
    """Store large FP32 static weight initializers as FP16 + leading `Cast(FLOAT16 -> FLOAT)`."""
    mp, stats = compress_weights_to_fp16_with_stats(
        model_proto,
        min_elements=min_elements,
        max_abs=max_abs,
        min_ndim=min_ndim,
        exclude_names=exclude_names,
    )
    return mp, stats["converted_fp16"]


def select_matmul_nodes_for_quantization(
    model_proto: onnx.ModelProto,
    *,
    protected_substrings: Sequence[str] = (),
    protected_fingerprints: set[tuple[tuple[int, ...], bytes]] | None = None,
    min_dim: int = 32,
    min_weight_elems: int = 4096,
    op_types: Sequence[str] = ("MatMul", "Gemm"),
    require_convrot8_eligible: bool = False,
    max_rotation_size: int = DEFAULT_CONVROT_MAX_ROTATION_SIZE,
) -> list[str]:
    """Select standard-domain FP32 `MatMul`/`Gemm` nodes with non-overridable 2D static weights."""
    prot = tuple(s.lower() for s in protected_substrings)
    allowed_ops = set(op_types)
    graph = model_proto.graph
    init_by_name = {i.name: i for i in graph.initializer}
    graph_inputs = {vi.name for vi in graph.input if vi.name}
    producer_by_out = {o: n for n in graph.node for o in n.output if o}
    dtypes = _collect_tensor_dtypes(model_proto)

    selected: list[str] = []
    for n in graph.node:
        if n.domain not in _STANDARD_DOMAINS or n.op_type not in allowed_ops or not n.name or len(n.input) < 2:
            continue
        x_in = n.input[0]
        x_dt = dtypes.get(x_in)
        if x_dt is not None and x_dt != TensorProto.FLOAT:
            continue
        w_name = n.input[1]
        direct_weight = w_name in init_by_name
        transposed = False
        unwrap_ok = True
        if not direct_weight:
            # Unwrap leading standard 2D Transpose / FLOAT-preserving Cast on static weight initializers.
            for _ in range(3):
                if w_name in init_by_name:
                    break
                prod = producer_by_out.get(w_name)
                if prod is None or prod.domain not in _STANDARD_DOMAINS or len(prod.input) < 1:
                    unwrap_ok = False
                    break
                if prod.op_type == "Transpose":
                    perm_attr = next((a for a in prod.attribute if a.name == "perm"), None)
                    if perm_attr is None:
                        transposed = not transposed
                    else:
                        perm = list(perm_attr.ints)
                        if perm == [1, 0]:
                            transposed = not transposed
                        elif perm != [0, 1]:
                            unwrap_ok = False
                            break
                    w_name = prod.input[0]
                elif prod.op_type == "Cast":
                    to_attr = next((a for a in prod.attribute if a.name == "to"), None)
                    if to_attr is None or int(to_attr.i) != TensorProto.FLOAT:
                        unwrap_ok = False
                        break
                    w_name = prod.input[0]
                else:
                    unwrap_ok = False
                    break
        if not unwrap_ok or w_name in graph_inputs:
            continue
        init = init_by_name.get(w_name)
        if init is None or init.data_type != TensorProto.FLOAT or len(init.dims) != 2:
            continue
        d0, d1 = int(init.dims[0]), int(init.dims[1])
        if min(d0, d1) < int(min_dim) or (d0 * d1) < int(min_weight_elems):
            continue
        if require_convrot8_eligible:
            if not direct_weight:
                continue
            if n.op_type == "MatMul":
                k_dim, n_dim = d0, d1
            else:
                attrs = {a.name: a for a in n.attribute}
                tb = int(attrs["transB"].i) if "transB" in attrs else 0
                k_dim, n_dim = (d1, d0) if tb == 1 else (d0, d1)
            if not linear_is_convrot8_eligible(k_dim, n_dim, max_rotation_size):
                continue
        lname = f"{n.name} {w_name}".lower()
        if prot and any(p in lname for p in prot):
            continue
        if protected_fingerprints:
            arr_i = np.ascontiguousarray(numpy_helper.to_array(init), dtype=np.float32)
            if (arr_i.shape, hashlib.sha256(arr_i.tobytes()).digest()) in protected_fingerprints:
                continue
        selected.append(n.name)
    return selected


def fuse_simplified_layernorm(
    model_proto: onnx.ModelProto,
    *,
    min_dim: int = 64,
    known_last_dims: Mapping[str, int] | None = None,
) -> tuple[onnx.ModelProto, int]:
    """Fuse decomposed FP32 RMSNorm subgraphs into ORT `SimplifiedLayerNormalization` (`domain=""`)."""
    assert_no_control_flow_subgraphs(model_proto, pass_name="fuse_simplified_layernorm")
    graph = model_proto.graph
    graph_inputs = {vi.name for vi in graph.input if vi.name}
    graph_outs = {vo.name for vo in graph.output if vo.name}
    init_map = {i.name: i for i in graph.initializer if i.name not in graph_inputs}
    shapes = infer_tensor_shapes(model_proto)
    last_dims = {k: int(v[-1]) for k, v in shapes.items() if v and isinstance(v[-1], int) and v[-1] > 0}
    if known_last_dims:
        for k, v in known_last_dims.items():
            last_dims.setdefault(k, int(v))
    dtypes = _collect_tensor_dtypes(model_proto)

    const_vals: dict[str, np.ndarray] = {}
    for i in graph.initializer:
        if i.name in graph_inputs:
            continue
        if i.data_type in (TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.INT64):
            try:
                const_vals[i.name] = numpy_helper.to_array(i)
            except Exception:
                pass
    for n in graph.node:
        if _is_standard_op(n, "Constant") and n.output:
            for a in n.attribute:
                if a.name == "value" and a.t is not None:
                    try:
                        const_vals[n.output[0]] = numpy_helper.to_array(a.t)
                    except Exception:
                        pass

    consumers: dict[str, list[onnx.NodeProto]] = {}
    for n in graph.node:
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(n)
    producer = {o: n for n in graph.node for o in n.output if o}
    used_names = _collect_used_names(graph)
    used_node_names = _collect_used_node_names(graph)

    def _scalar_val(name: str, target_rank: int | None) -> float | None:
        arr = const_vals.get(name)
        if arr is None or arr.size != 1:
            return None
        if arr.ndim == 0:
            return float(arr.item())
        if target_rank is not None and arr.ndim <= target_rank and all(d == 1 for d in arr.shape):
            return float(arr.reshape(-1)[0])
        return None

    def _is_last_axis_rm(rm_node: onnx.NodeProto) -> bool:
        if not _is_standard_op(rm_node, "ReduceMean"):
            return False
        axes = None
        keepdims = 1
        for a in rm_node.attribute:
            if a.name == "axes":
                axes = list(a.ints)
            elif a.name == "keepdims":
                keepdims = int(a.i)
        if axes is None and len(rm_node.input) >= 2:
            arr = const_vals.get(rm_node.input[1])
            if arr is not None:
                axes = [int(v) for v in arr.reshape(-1)]
        return axes == [-1] and keepdims == 1

    to_remove: set[int] = set()
    replacements: dict[int, onnx.NodeProto] = {}
    new_inits: list[onnx.TensorProto] = []
    shared_unit_scale_by_dim: dict[int, str] = {}
    node_idx = {id(n): idx for idx, n in enumerate(graph.node)}
    fused_count = 0

    for idx, n in enumerate(graph.node):
        if idx in to_remove or not _is_standard_op(n, "Mul") or len(n.input) != 2:
            continue
        a_in, b_in = n.input[0], n.input[1]
        for x_in, r_in in ((a_in, b_in), (b_in, a_in)):
            # Require provably FP32 input so FP64/FP16/unknown-dtype graphs are never altered.
            if dtypes.get(x_in) != TensorProto.FLOAT:
                continue
            x_shape = shapes.get(x_in)
            x_rank = len(x_shape) if x_shape is not None else None
            r_node = producer.get(r_in)
            if r_node is None or len(consumers.get(r_in, ())) != 1:
                continue
            sqrt_name = None
            if _is_standard_op(r_node, "Reciprocal") and len(r_node.input) == 1:
                sqrt_name = r_node.input[0]
            elif _is_standard_op(r_node, "Div") and len(r_node.input) == 2:
                if _scalar_val(r_node.input[0], x_rank) == 1.0:
                    sqrt_name = r_node.input[1]
            if sqrt_name is None or len(consumers.get(sqrt_name, ())) != 1:
                continue
            sqrt_node = producer.get(sqrt_name)
            if sqrt_node is None or not _is_standard_op(sqrt_node, "Sqrt"):
                continue
            add_name = sqrt_node.input[0]
            if len(consumers.get(add_name, ())) != 1:
                continue
            add_node = producer.get(add_name)
            if add_node is None or not _is_standard_op(add_node, "Add") or len(add_node.input) != 2:
                continue
            eps_val = _scalar_val(add_node.input[1], x_rank)
            rm_name = add_node.input[0]
            if eps_val is None:
                eps_val = _scalar_val(add_node.input[0], x_rank)
                rm_name = add_node.input[1]
            if eps_val is None or not math.isfinite(eps_val) or eps_val <= 0.0 or len(consumers.get(rm_name, ())) != 1:
                continue
            rm_node = producer.get(rm_name)
            if rm_node is None or not _is_last_axis_rm(rm_node):
                continue
            sq_name = rm_node.input[0]
            if len(consumers.get(sq_name, ())) != 1:
                continue
            if any(t in graph_outs for t in (r_in, sqrt_name, add_name, rm_name, sq_name)):
                continue
            sq_node = producer.get(sq_name)
            if sq_node is None:
                continue
            sq_ok = (
                _is_standard_op(sq_node, "Mul")
                and len(sq_node.input) == 2
                and sq_node.input[0] == x_in
                and sq_node.input[1] == x_in
            ) or (
                _is_standard_op(sq_node, "Pow")
                and len(sq_node.input) == 2
                and sq_node.input[0] == x_in
                and _scalar_val(sq_node.input[1], x_rank) == 2.0
            )
            if not sq_ok:
                continue

            x_last_dim = last_dims.get(x_in)
            if x_last_dim is None:
                x_last_dim = last_dims.get(n.output[0])

            final_node = n
            scale_name: str | None = None
            out_name = n.output[0]
            norm_dim: int | None = x_last_dim
            cons_after = consumers.get(out_name, ())
            if (
                len(cons_after) == 1
                and out_name not in graph_outs
                and _is_standard_op(cons_after[0], "Mul")
                and len(cons_after[0].input) == 2
            ):
                m2 = cons_after[0]
                other = m2.input[1] if m2.input[0] == out_name else m2.input[0]
                w_init = init_map.get(other)
                if (
                    w_init is not None
                    and w_init.data_type == TensorProto.FLOAT
                    and len(w_init.dims) == 1
                    and x_last_dim is not None
                    and int(w_init.dims[0]) == int(x_last_dim)
                ):
                    scale_name = other
                    norm_dim = int(w_init.dims[0])
                    final_node = m2
                    out_name = m2.output[0]

            if min_dim > 0 and (norm_dim is None or norm_dim < min_dim):
                continue
            if scale_name is None:
                if norm_dim is None or norm_dim <= 0:
                    continue
                dim_key = int(norm_dim)
                sc_cached = shared_unit_scale_by_dim.get(dim_key)
                if sc_cached is None:
                    sc_name = _alloc_name(used_names, f"__sln_unit_scale_{dim_key}")
                    new_inits.append(numpy_helper.from_array(np.ones((dim_key,), dtype=np.float32), name=sc_name))
                    shared_unit_scale_by_dim[dim_key] = sc_name
                    sc_cached = sc_name
                scale_name = sc_cached

            sln_name = _alloc_name(used_node_names, f"SimplifiedLayerNorm_{fused_count}")
            sln_node = helper.make_node(
                "SimplifiedLayerNormalization",
                inputs=[x_in, scale_name],
                outputs=[out_name],
                name=sln_name,
                axis=-1,
                epsilon=float(eps_val),
                stash_type=1,
            )
            for dead in (sq_node, rm_node, add_node, sqrt_node, r_node, n):
                to_remove.add(node_idx[id(dead)])
            if final_node is not n:
                to_remove.add(node_idx[id(final_node)])
            replacements[node_idx[id(final_node)]] = sln_node
            fused_count += 1
            break

    if fused_count > 0:
        graph.initializer.extend(new_inits)
        rebuilt = []
        for idx, n in enumerate(graph.node):
            if idx in replacements:
                rebuilt.append(replacements[idx])
            elif idx not in to_remove:
                rebuilt.append(n)
        del graph.node[:]
        graph.node.extend(rebuilt)
    return model_proto, fused_count


def fuse_ort_contrib_ops(
    model_proto: onnx.ModelProto,
    *,
    known_shapes: Mapping[str, tuple[int | str, ...]] | None = None,
) -> tuple[onnx.ModelProto, dict[str, int]]:
    """Fuse safe ORT `com.microsoft` contrib ops (`FusedMatMul`, `QuickGelu`, and FP32 `SkipSimplifiedLayerNormalization`)."""
    assert_no_control_flow_subgraphs(model_proto, pass_name="fuse_ort_contrib_ops")
    graph = model_proto.graph
    shapes = infer_tensor_shapes(model_proto)
    if known_shapes:
        shapes.update(known_shapes)
    dtypes = _collect_tensor_dtypes(model_proto)
    graph_outs = {vo.name for vo in graph.output if vo.name}
    inits = {i.name: i for i in graph.initializer}
    used_node_names = _collect_used_node_names(graph)

    def _rebuild_maps():
        cons: dict[str, list[onnx.NodeProto]] = {}
        prod: dict[str, onnx.NodeProto] = {}
        nidx: dict[int, int] = {}
        for idx, n in enumerate(graph.node):
            nidx[id(n)] = idx
            for o in n.output:
                if o:
                    prod[o] = n
            for inp in n.input:
                if inp:
                    cons.setdefault(inp, []).append(n)
        return prod, cons, nidx

    counts = {"fused_matmul": 0, "quick_gelu": 0, "skip_sln": 0}

    # Pass 1: `MatMul(A, Transpose(B, perm=[..., r-1, r-2]))` -> `com.microsoft.FusedMatMul`
    producer, consumers, node_idx = _rebuild_maps()
    to_remove: set[int] = set()
    replacements: dict[int, onnx.NodeProto] = {}
    for idx, n in enumerate(graph.node):
        if idx in to_remove or not _is_standard_op(n, "MatMul") or len(n.input) != 2:
            continue
        a_in, b_in = n.input[0], n.input[1]
        if a_in in inits or b_in in inits:
            continue
        tr_node = producer.get(b_in)
        if (
            tr_node is None
            or not _is_standard_op(tr_node, "Transpose")
            or len(tr_node.input) != 1
            or len(consumers.get(b_in, ())) != 1
            or b_in in graph_outs
        ):
            continue
        a_dt = dtypes.get(a_in)
        b_src = tr_node.input[0]
        b_dt = dtypes.get(b_src)
        if a_dt not in _FUSED_MATMUL_DTYPES or b_dt != a_dt:
            continue
        sh_a = shapes.get(a_in)
        if sh_a is None or len(sh_a) < 2:
            continue
        perm = None
        for a in tr_node.attribute:
            if a.name == "perm":
                perm = [int(v) for v in a.ints]
        if perm is None or len(perm) < 2:
            continue
        r = len(perm)
        if perm != list(range(r - 2)) + [r - 1, r - 2]:
            continue
        fm_name = _alloc_name(used_node_names, f"FusedMatMul_{counts['fused_matmul']}")
        fm_node = helper.make_node(
            "FusedMatMul",
            inputs=[a_in, b_src],
            outputs=[n.output[0]],
            name=fm_name,
            domain="com.microsoft",
            transA=0,
            transB=1,
            alpha=1.0,
        )
        to_remove.add(node_idx[id(tr_node)])
        to_remove.add(idx)
        replacements[idx] = fm_node
        counts["fused_matmul"] += 1
    if counts["fused_matmul"] > 0:
        rebuilt = []
        for idx, n in enumerate(graph.node):
            if idx in replacements:
                rebuilt.append(replacements[idx])
            elif idx not in to_remove:
                rebuilt.append(n)
        del graph.node[:]
        graph.node.extend(rebuilt)

    # Pass 2: `Mul(x, Sigmoid(x))` -> `com.microsoft.QuickGelu(x, alpha=1.0)`
    producer, consumers, node_idx = _rebuild_maps()
    to_remove = set()
    replacements = {}
    for idx, n in enumerate(graph.node):
        if idx in to_remove or not _is_standard_op(n, "Mul") or len(n.input) != 2:
            continue
        a_in, b_in = n.input[0], n.input[1]
        for x_in, s_in in ((a_in, b_in), (b_in, a_in)):
            if dtypes.get(x_in) not in _QUICK_GELU_DTYPES:
                continue
            s_node = producer.get(s_in)
            if (
                s_node is not None
                and _is_standard_op(s_node, "Sigmoid")
                and len(s_node.input) == 1
                and s_node.input[0] == x_in
                and len(consumers.get(s_in, ())) == 1
                and s_in not in graph_outs
            ):
                qg_name = _alloc_name(used_node_names, f"QuickGelu_{counts['quick_gelu']}")
                qg_node = helper.make_node(
                    "QuickGelu",
                    inputs=[x_in],
                    outputs=[n.output[0]],
                    name=qg_name,
                    domain="com.microsoft",
                    alpha=1.0,
                )
                to_remove.add(node_idx[id(s_node)])
                to_remove.add(idx)
                replacements[idx] = qg_node
                counts["quick_gelu"] += 1
                break
    if counts["quick_gelu"] > 0:
        rebuilt = []
        for idx, n in enumerate(graph.node):
            if idx in replacements:
                rebuilt.append(replacements[idx])
            elif idx not in to_remove:
                rebuilt.append(n)
        del graph.node[:]
        graph.node.extend(rebuilt)

    # Pass 3: FP32 `Add(a, b) -> SimplifiedLayerNormalization(., gamma)` -> `com.microsoft.SkipSimplifiedLayerNormalization`
    producer, consumers, node_idx = _rebuild_maps()
    to_remove = set()
    replacements = {}
    consumed_adds: set[int] = set()
    for idx, n in enumerate(graph.node):
        if idx in to_remove or not _is_standard_op(n, "SimplifiedLayerNormalization") or len(n.input) < 2:
            continue
        # Never drop additional outputs (e.g., inv_std) that are exported or consumed.
        if any(o and (o in graph_outs or consumers.get(o)) for o in n.output[1:]):
            continue
        x_in, gamma_in = n.input[0], n.input[1]
        add_node = producer.get(x_in)
        if (
            add_node is None
            or not _is_standard_op(add_node, "Add")
            or len(add_node.input) != 2
            or x_in in graph_outs
            or node_idx[id(add_node)] in consumed_adds
        ):
            continue
        a_in, b_in = add_node.input[0], add_node.input[1]
        if a_in in inits or b_in in inits:
            continue
        # FP32-only in v1 to preserve FP16 intermediate addition overflow semantics.
        if (
            dtypes.get(a_in) != TensorProto.FLOAT
            or dtypes.get(b_in) != TensorProto.FLOAT
            or dtypes.get(gamma_in) != TensorProto.FLOAT
        ):
            continue
        sh_a = shapes.get(a_in)
        sh_b = shapes.get(b_in)
        if (
            sh_a is None
            or sh_b is None
            or sh_a != sh_b
            or len(sh_a) not in (2, 3)
            or not isinstance(sh_a[-1], int)
            or sh_a[-1] <= 0
        ):
            continue
        axis_val = -1
        eps_val = 1e-5  # Standard ONNX/ORT SimplifiedLayerNormalization effective default
        for a in n.attribute:
            if a.name == "axis":
                axis_val = int(a.i)
            elif a.name == "epsilon":
                eps_val = float(a.f)
        if axis_val not in (-1, len(sh_a) - 1):
            continue
        gamma_shape = shapes.get(gamma_in)
        if gamma_shape is None or len(gamma_shape) != 1 or gamma_shape[0] != sh_a[-1]:
            continue
        other_cons = [c for c in consumers.get(x_in, ()) if id(c) != id(n)]
        if other_cons and gamma_in not in inits:
            continue
        out_list = [n.output[0], "", "", x_in] if other_cons else [n.output[0]]
        ssln_name = _alloc_name(used_node_names, f"SkipSLN_{counts['skip_sln']}")
        ssln_node = helper.make_node(
            "SkipSimplifiedLayerNormalization",
            inputs=[a_in, b_in, gamma_in],
            outputs=out_list,
            name=ssln_name,
            domain="com.microsoft",
            epsilon=eps_val,
        )
        add_idx = node_idx[id(add_node)]
        consumed_adds.add(add_idx)
        to_remove.add(add_idx)
        to_remove.add(idx)
        place_idx = add_idx if other_cons else idx
        replacements[place_idx] = ssln_node
        counts["skip_sln"] += 1
    if counts["skip_sln"] > 0:
        rebuilt = []
        for idx, n in enumerate(graph.node):
            if idx in replacements:
                rebuilt.append(replacements[idx])
            elif idx not in to_remove:
                rebuilt.append(n)
        del graph.node[:]
        graph.node.extend(rebuilt)

    if sum(counts.values()) > 0:
        if not any(op.domain == "com.microsoft" for op in model_proto.opset_import):
            model_proto.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    return model_proto, counts


def optimize_and_quantize_onnx(
    model_proto: onnx.ModelProto,
    *,
    fold_concats: bool = True,
    fold_transposes: bool = True,
    quantize_convrot8: bool = False,
    convrot8_act_mode: str = "per_row",
    convrot8_weight_dtype: str = "int8",
    convrot8_max_rotation_size: int = DEFAULT_CONVROT_MAX_ROTATION_SIZE,
    weight_fp16: bool = False,
    fp16_min_elements: int = 256,
    fp16_max_abs: float = 65000.0,
    ort_simplified_layernorm: bool = False,
    sln_min_dim: int = 64,
    ort_contrib_fusion: bool = False,
    protected_substrings: Sequence[str] = (),
    protected_fingerprints: set[tuple[tuple[int, ...], bytes]] | None = None,
    min_dim: int = 32,
    min_weight_elems: int = 4096,
) -> tuple[onnx.ModelProto, dict[str, Any]]:
    """Run the standard ONNX optimization and optional ConvRot8/FP16 pipeline on `model_proto`."""
    if quantize_convrot8 and weight_fp16:
        raise ValueError("quantize_convrot8 and weight_fp16 are mutually exclusive")
    assert_no_control_flow_subgraphs(model_proto, pass_name="optimize_and_quantize_onnx")
    need_shapes = bool(ort_simplified_layernorm or ort_contrib_fusion)
    known_shapes = infer_tensor_shapes(model_proto) if need_shapes else None
    known_last_dims = (
        {k: int(v[-1]) for k, v in known_shapes.items() if v and isinstance(v[-1], int) and v[-1] > 0}
        if known_shapes is not None
        else None
    )

    concats_folded = (
        fold_static_weight_concats(model_proto, protected_substrings=protected_substrings)
        if fold_concats
        else 0
    )
    transposes_folded = fold_static_weight_transposes(model_proto) if fold_transposes else 0
    quantized_nodes = 0
    fp16_converted = 0

    if quantize_convrot8:
        from ..quant.convrot8_onnx import quantize_convrot8_onnx

        gemms_to_lower = set(
            select_matmul_nodes_for_quantization(
                model_proto,
                protected_substrings=protected_substrings,
                protected_fingerprints=protected_fingerprints,
                min_dim=min_dim,
                min_weight_elems=min_weight_elems,
                op_types=("Gemm",),
                require_convrot8_eligible=True,
                max_rotation_size=convrot8_max_rotation_size,
            )
        )
        if gemms_to_lower:
            lower_gemm_to_matmul_add(model_proto, nodes_to_lower=gemms_to_lower)
        nodes_q = select_matmul_nodes_for_quantization(
            model_proto,
            protected_substrings=protected_substrings,
            protected_fingerprints=protected_fingerprints,
            min_dim=min_dim,
            min_weight_elems=min_weight_elems,
            op_types=("MatMul",),
            require_convrot8_eligible=True,
            max_rotation_size=convrot8_max_rotation_size,
        )
        if nodes_q:
            model_proto, quantized_nodes = quantize_convrot8_onnx(
                model_proto,
                nodes_q,
                act_mode=convrot8_act_mode,
                weight_dtype=convrot8_weight_dtype,
                max_rotation_size=convrot8_max_rotation_size,
            )
    elif weight_fp16:
        model_proto, fp16_converted = compress_weights_to_fp16(
            model_proto, min_elements=fp16_min_elements, max_abs=fp16_max_abs
        )

    sln_fused = 0
    if ort_simplified_layernorm:
        model_proto, sln_fused = fuse_simplified_layernorm(
            model_proto, min_dim=sln_min_dim, known_last_dims=known_last_dims
        )
    contrib_counts = {"fused_matmul": 0, "quick_gelu": 0, "skip_sln": 0}
    if ort_contrib_fusion:
        model_proto, contrib_counts = fuse_ort_contrib_ops(model_proto, known_shapes=known_shapes)

    return model_proto, {
        "concats_folded": concats_folded,
        "transposes_folded": transposes_folded,
        "convrot8_quantized_nodes": quantized_nodes,
        "weight_fp16_tensors": fp16_converted,
        "ort_sln_fused_count": sln_fused,
        "ort_fused_matmul_count": contrib_counts["fused_matmul"],
        "ort_quick_gelu_count": contrib_counts["quick_gelu"],
        "ort_skip_sln_count": contrib_counts["skip_sln"],
    }
