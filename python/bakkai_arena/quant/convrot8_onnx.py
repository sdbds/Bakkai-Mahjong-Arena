"""ONNX graph-level ConvRot8 W8A8 quantization (`MatMul` -> rotated `MatMulInteger`).

Depends only on NumPy, ONNX, and `.convrot8_math` (zero PyTorch dependency).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, helper, numpy_helper

from .convrot8_math import (
    DEFAULT_CONVROT_MAX_ROTATION_SIZE,
    linear_is_convrot8_eligible,
    quantize_weight_numpy,
    regular_hadamard_numpy,
)

_STANDARD_DOMAINS = ("", "ai.onnx")


def _has_control_flow_subgraphs(graph: onnx.GraphProto) -> bool:
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH or attr.type == AttributeProto.GRAPHS:
                return True
    return False


def _default_opset_version(model_proto: onnx.ModelProto) -> int:
    for op in model_proto.opset_import:
        if op.domain in _STANDARD_DOMAINS:
            return int(op.version)
    return 0


def _collect_tensor_meta(
    model_proto: onnx.ModelProto,
) -> tuple[dict[str, int], dict[str, tuple[int | str | None, ...]]]:
    dtypes: dict[str, int] = {}
    shapes: dict[str, tuple[int | str | None, ...]] = {}

    def _record_vi(vi: onnx.ValueInfoProto) -> None:
        if not vi.name or not vi.type.HasField("tensor_type"):
            return
        tt = vi.type.tensor_type
        if tt.elem_type:
            dtypes.setdefault(vi.name, int(tt.elem_type))
        if tt.HasField("shape"):
            dims: list[int | str | None] = []
            for d in tt.shape.dim:
                if d.HasField("dim_value"):
                    dims.append(int(d.dim_value))
                elif d.HasField("dim_param") and d.dim_param:
                    dims.append(str(d.dim_param))
                else:
                    dims.append(None)
            shapes.setdefault(vi.name, tuple(dims))

    for init in model_proto.graph.initializer:
        dtypes[init.name] = int(init.data_type)
        shapes[init.name] = tuple(int(d) for d in init.dims)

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
    return dtypes, shapes


def _all_non_last_dims_static_positive(shape: tuple[int | str | None, ...] | None) -> bool:
    if shape is None or len(shape) < 2:
        return False
    return all(isinstance(d, int) and d > 0 for d in shape[:-1])


def quantize_convrot8_onnx(
    model_proto: onnx.ModelProto,
    nodes_to_quantize: Iterable[str],
    *,
    act_mode: str = "per_row",
    weight_dtype: str = "int8",
    max_rotation_size: int = DEFAULT_CONVROT_MAX_ROTATION_SIZE,
    reshape_allowzero: bool | None = None,
) -> tuple[onnx.ModelProto, int]:
    """Rewrite selected FP32 standard-domain `MatMul(X, W_T)` nodes into ConvRot8 W8A8 `MatMulInteger`.

    Args:
        model_proto: In-memory `onnx.ModelProto` to rewrite in place.
        nodes_to_quantize: Exact node names of eligible FP32 `MatMul` nodes to quantize.
        act_mode: `"per_row"` (requires opset >= 18) or `"per_tensor"` (requires opset >= 11).
        weight_dtype: `"int8"` (U8S8 `MatMulInteger(uint8, int8)` with `b_zp=0`) or
            `"uint8"` (U8U8 `MatMulInteger(uint8, uint8)` with `q_w' = q_w + 128, b_zp = 128`).
        max_rotation_size: Upper bound on Regular Hadamard block size (clamped to a power of 4).
        reshape_allowzero: Whether to emit `allowzero=1` on the shape-restoring `Reshape`.
            `None` (default) enables `allowzero=1` when `opset >= 14` (supporting empty sequences),
            and on opset 11-13 preserves the original `MatMul` unless all non-last dims are
            provably static positive integers. Pass `False` to omit `allowzero` for legacy
            byte-identical serialization; pass `True` to require `opset >= 14` and emit `allowzero=1`.
    """
    if act_mode not in ("per_row", "per_tensor"):
        raise ValueError(f"act_mode must be 'per_row' or 'per_tensor', got {act_mode!r}")
    if weight_dtype not in ("int8", "uint8"):
        raise ValueError(f"weight_dtype must be 'int8' or 'uint8', got {weight_dtype!r}")

    graph = model_proto.graph
    if _has_control_flow_subgraphs(graph):
        raise ValueError(
            "quantize_convrot8_onnx does not support graphs containing control-flow subgraphs (If/Loop/Scan)"
        )

    opset = _default_opset_version(model_proto)
    min_opset = 18 if act_mode == "per_row" else 11
    if opset < min_opset:
        raise ValueError(
            f"ConvRot8 ONNX act_mode={act_mode!r} requires default ONNX opset >= {min_opset}, got {opset}"
        )
    if reshape_allowzero is True and opset < 14:
        raise ValueError(
            f"reshape_allowzero=True requires default ONNX opset >= 14 (Reshape allowzero), got {opset}"
        )

    sel_list = list(nodes_to_quantize)
    if not sel_list:
        return model_proto, 0
    sel = set(sel_list)

    inits = {i.name: i for i in graph.initializer}
    graph_inputs = {vi.name for vi in graph.input}
    dtypes, shapes = _collect_tensor_meta(model_proto)

    # Validate every explicitly requested node upfront before mutating the graph.
    matched_nodes: dict[str, list[onnx.NodeProto]] = {}
    for n in graph.node:
        if n.name in sel:
            matched_nodes.setdefault(n.name, []).append(n)
    missing = [name for name in sel_list if name not in matched_nodes]
    if missing:
        raise ValueError(f"Requested node(s) not found in graph: {missing[:5]}")

    for name in sel_list:
        nodes_for_name = matched_nodes[name]
        if len(nodes_for_name) != 1:
            raise ValueError(
                f"Requested node name {name!r} is ambiguous (matched {len(nodes_for_name)} nodes)"
            )
        n = nodes_for_name[0]
        if n.domain not in _STANDARD_DOMAINS or n.op_type != "MatMul":
            raise ValueError(
                f"Node {name!r} must be a standard-domain MatMul, got domain={n.domain!r} op_type={n.op_type!r}"
            )
        if len(n.input) != 2:
            raise ValueError(f"Node {name!r} must have 2 inputs, got {len(n.input)}")
        x_in, w_name = n.input[0], n.input[1]
        if w_name not in inits:
            raise ValueError(f"Node {name!r} weight {w_name!r} is not a graph initializer")
        if w_name in graph_inputs:
            raise ValueError(
                f"Node {name!r} weight {w_name!r} is also a graph input (overridable default weight cannot be quantized offline)"
            )
        w_init = inits[w_name]
        if w_init.data_type != TensorProto.FLOAT:
            raise ValueError(
                f"Node {name!r} weight {w_name!r} must be FLOAT, got data_type={w_init.data_type}"
            )
        if len(w_init.dims) != 2:
            raise ValueError(
                f"Node {name!r} weight {w_name!r} must be 2D, got dims={list(w_init.dims)}"
            )
        k, n_out = int(w_init.dims[0]), int(w_init.dims[1])
        if not linear_is_convrot8_eligible(k, n_out, max_rotation_size):
            raise ValueError(
                f"Node {name!r} weight shape ({k}, {n_out}) is not ConvRot8-eligible "
                f"for max_rotation_size={max_rotation_size}"
            )
        w_vals = numpy_helper.to_array(w_init)
        if not bool(np.all(np.isfinite(w_vals))):
            raise ValueError(f"Node {name!r} weight {w_name!r} contains non-finite values (NaN or Inf)")
        x_dt = dtypes.get(x_in)
        if x_dt is not None and x_dt != TensorProto.FLOAT:
            raise ValueError(
                f"Node {name!r} activation input {x_in!r} must be FLOAT, got data_type={x_dt}"
            )

    emit_allowzero = (opset >= 14) if reshape_allowzero is None else bool(reshape_allowzero)

    used_tensors: set[str] = (
        set(inits.keys())
        | graph_inputs
        | {vo.name for vo in graph.output if vo.name}
        | {inp for n in graph.node for inp in n.input if inp}
        | {out for n in graph.node for out in n.output if out}
    )
    used_node_names: set[str] = {n.name for n in graph.node if n.name}

    def _uniq(base: str) -> str:
        cand = base
        idx = 0
        while cand in used_tensors:
            idx += 1
            cand = f"{base}_{idx}"
        used_tensors.add(cand)
        return cand

    def _uniq_node_name(base: str) -> str:
        cand = base
        idx = 0
        while cand in used_node_names:
            idx += 1
            cand = f"{base}_{idx}"
        used_node_names.add(cand)
        return cand

    h_inits: dict[int, str] = {}

    def _get_h(r: int) -> str:
        if r not in h_inits:
            nm = _uniq(f"__cr8_H{r}")
            graph.initializer.append(numpy_helper.from_array(regular_hadamard_numpy(r), name=nm))
            h_inits[r] = nm
        return h_inits[r]

    sc_cache: dict[tuple[str, float, str], str] = {}

    def _get_sc(val: float | int, dt: Any, tag: str) -> str:
        key = (tag, float(val), str(dt))
        if key not in sc_cache:
            nm = _uniq(f"__cr8_{tag}")
            graph.initializer.append(numpy_helper.from_array(np.array(val, dtype=dt), name=nm))
            sc_cache[key] = nm
        return sc_cache[key]

    vec_cache: dict[tuple[str, tuple[int, ...]], str] = {}

    def _get_i64_vec(vals: list[int], tag: str) -> str:
        key = (tag, tuple(vals))
        if key not in vec_cache:
            nm = _uniq(f"__cr8_{tag}")
            graph.initializer.append(numpy_helper.from_array(np.array(vals, dtype=np.int64), name=nm))
            vec_cache[key] = nm
        return vec_cache[key]

    rot_cache: dict[tuple[str, int], str] = {}
    qact_cache: dict[tuple[str, str], tuple[str, str, str]] = {}
    new_nodes: list[onnx.NodeProto] = []
    q_count = 0

    def _emit_rotate(x_name: str, k: int, r: int) -> str:
        key = (x_name, r)
        if key in rot_cache:
            return rot_cache[key]
        sh_orig = _uniq(f"{x_name}__cr8_sh")
        new_nodes.append(helper.make_node("Shape", [x_name], [sh_orig]))
        restore_kwargs = {"allowzero": 1} if emit_allowzero else {}
        if r == 256:
            h16 = _get_h(16)
            sh4 = _get_i64_vec([-1, k // 256, 16, 16], f"sh256_{k}")
            x4 = _uniq(f"{x_name}__cr8_r4")
            y1 = _uniq(f"{x_name}__cr8_m1")
            y1t = _uniq(f"{x_name}__cr8_t1")
            y2 = _uniq(f"{x_name}__cr8_m2")
            y2t = _uniq(f"{x_name}__cr8_t2")
            xr = _uniq(f"{x_name}__cr8_rot")
            new_nodes.append(helper.make_node("Reshape", [x_name, sh4], [x4]))
            new_nodes.append(helper.make_node("MatMul", [x4, h16], [y1]))
            new_nodes.append(helper.make_node("Transpose", [y1], [y1t], perm=[0, 1, 3, 2]))
            new_nodes.append(helper.make_node("MatMul", [y1t, h16], [y2]))
            new_nodes.append(helper.make_node("Transpose", [y2], [y2t], perm=[0, 1, 3, 2]))
            new_nodes.append(helper.make_node("Reshape", [y2t, sh_orig], [xr], **restore_kwargs))
        else:
            hr = _get_h(r)
            sh3 = _get_i64_vec([-1, k // r, r], f"sh{r}_{k}")
            x3 = _uniq(f"{x_name}__cr8_r3")
            ym = _uniq(f"{x_name}__cr8_mm")
            xr = _uniq(f"{x_name}__cr8_rot")
            new_nodes.append(helper.make_node("Reshape", [x_name, sh3], [x3]))
            new_nodes.append(helper.make_node("MatMul", [x3, hr], [ym]))
            new_nodes.append(helper.make_node("Reshape", [ym, sh_orig], [xr], **restore_kwargs))
        rot_cache[key] = xr
        return xr

    def _emit_quant_act(xr_name: str) -> tuple[str, str, str]:
        key = (xr_name, act_mode)
        if key in qact_cache:
            return qact_cache[key]
        if act_mode == "per_tensor":
            xq = _uniq(f"{xr_name}__dql_q")
            xs = _uniq(f"{xr_name}__dql_s")
            xz = _uniq(f"{xr_name}__dql_z")
            new_nodes.append(helper.make_node("DynamicQuantizeLinear", [xr_name], [xq, xs, xz]))
            res = (xq, xs, xz)
        else:
            # Preserve exact scalar initializer order and tags (c127 -> ... -> zp128 -> ax_m1).
            c127 = _get_sc(127.0, np.float32, "c127")
            cinv127 = _get_sc(1.0 / 127.0, np.float32, "cinv127")
            c128 = _get_sc(128.0, np.float32, "c128")
            c1 = _get_sc(1.0, np.float32, "c1")
            c255 = _get_sc(255.0, np.float32, "c255")
            ceps = _get_sc(1e-12, np.float32, "ceps")
            zp128 = _get_sc(128, np.uint8, "zp128")
            ax_m1 = _get_i64_vec([-1], "ax_m1")
            xabs = _uniq(f"{xr_name}__abs")
            xmax = _uniq(f"{xr_name}__amax")
            xmax_s = _uniq(f"{xr_name}__amaxs")
            inv_s = _uniq(f"{xr_name}__invs")
            xs = _uniq(f"{xr_name}__asc")
            xmul = _uniq(f"{xr_name}__mul")
            xrnd = _uniq(f"{xr_name}__rnd")
            xsh = _uniq(f"{xr_name}__sh")
            xclp = _uniq(f"{xr_name}__clp")
            xq = _uniq(f"{xr_name}__qu8")
            new_nodes.append(helper.make_node("Abs", [xr_name], [xabs]))
            new_nodes.append(helper.make_node("ReduceMax", [xabs, ax_m1], [xmax], keepdims=1))
            new_nodes.append(helper.make_node("Max", [xmax, ceps], [xmax_s]))
            new_nodes.append(helper.make_node("Div", [c127, xmax_s], [inv_s]))
            new_nodes.append(helper.make_node("Mul", [xmax_s, cinv127], [xs]))
            new_nodes.append(helper.make_node("Mul", [xr_name, inv_s], [xmul]))
            new_nodes.append(helper.make_node("Round", [xmul], [xrnd]))
            new_nodes.append(helper.make_node("Add", [xrnd, c128], [xsh]))
            new_nodes.append(helper.make_node("Clip", [xsh, c1, c255], [xclp]))
            new_nodes.append(helper.make_node("Cast", [xclp], [xq], to=TensorProto.UINT8))
            res = (xq, xs, zp128)
        qact_cache[key] = res
        return res

    quant_w_cache: dict[tuple[str, int, str], tuple[str, str, int]] = {}
    z_i8: str | None = None
    for n in graph.node:
        if n.name in sel:
            x_in, w_name = n.input[0], n.input[1]
            if opset < 14 and reshape_allowzero is None:
                if not _all_non_last_dims_static_positive(shapes.get(x_in)):
                    # Opset 11-13 lacks Reshape(allowzero=1); preserve original MatMul if empty dims are possible.
                    new_nodes.append(n)
                    continue

            w_t = numpy_helper.to_array(inits[w_name]).astype(np.float32, copy=False)  # [K, N]
            k = int(w_t.shape[0])
            w_key = (w_name, int(max_rotation_size), weight_dtype)
            cached_w = quant_w_cache.get(w_key)
            if cached_w is not None:
                qw_name, sw_name, rot_size = cached_w
            else:
                qw_nk, sw_n, rot_size = quantize_weight_numpy(w_t.T, max_rotation_size=max_rotation_size)
                qw_kn = np.ascontiguousarray(qw_nk.T)  # [K, N] int8
                if weight_dtype == "uint8":
                    qw_kn = np.ascontiguousarray((qw_kn.astype(np.int16) + 128).astype(np.uint8))
                qw_name = _uniq(f"{w_name}__cr8_q")
                sw_name = _uniq(f"{w_name}__cr8_s")
                graph.initializer.append(numpy_helper.from_array(qw_kn, name=qw_name))
                graph.initializer.append(numpy_helper.from_array(sw_n, name=sw_name))
                quant_w_cache[w_key] = (qw_name, sw_name, rot_size)

            if weight_dtype == "int8":
                if z_i8 is None:
                    z_i8 = _get_sc(0, np.int8, "zi8")

            xr = _emit_rotate(x_in, k, rot_size)
            xq, xs, xz = _emit_quant_act(xr)

            if weight_dtype == "int8":
                z_w = z_i8
            elif act_mode == "per_row":
                # Reuse the identical scalar uint8(128) constant (`__cr8_zp128`) emitted by `_emit_quant_act`.
                z_w = xz
            else:
                # Keep dynamic `DynamicQuantizeLinear` activation zero-point `xz` intact; use dedicated constant 128 for weights.
                z_w = _get_sc(128, np.uint8, "zp128")

            mm_i32 = _uniq(f"{n.output[0]}__cr8_i32")
            mm_f32 = _uniq(f"{n.output[0]}__cr8_f32")
            mmi_name = _uniq_node_name(f"{n.name}__cr8_mmi") if n.name else ""
            new_nodes.append(
                helper.make_node(
                    "MatMulInteger",
                    [xq, qw_name, xz, z_w],
                    [mm_i32],
                    name=mmi_name,
                )
            )
            new_nodes.append(helper.make_node("Cast", [mm_i32], [mm_f32], to=TensorProto.FLOAT))
            if act_mode == "per_tensor":
                sc_c = _uniq(f"{n.output[0]}__cr8_sc")
                new_nodes.append(helper.make_node("Mul", [xs, sw_name], [sc_c]))
                new_nodes.append(helper.make_node("Mul", [mm_f32, sc_c], [n.output[0]]))
            else:
                # Multiply `mm_f32 * sw_name [N]` first, then `* xs [..., 1]`.
                mm_sw = _uniq(f"{n.output[0]}__cr8_sw")
                new_nodes.append(helper.make_node("Mul", [mm_f32, sw_name], [mm_sw]))
                new_nodes.append(helper.make_node("Mul", [mm_sw, xs], [n.output[0]]))
            q_count += 1
            continue
        new_nodes.append(n)

    if q_count > 0:
        del graph.node[:]
        graph.node.extend(new_nodes)
        live_refs: set[str] = {o.name for o in graph.output if o.name} | graph_inputs
        for n in graph.node:
            live_refs.update(inp for inp in n.input if inp)
        kept_inits = [i for i in graph.initializer if i.name in live_refs]
        del graph.initializer[:]
        graph.initializer.extend(kept_inits)
    return model_proto, q_count
