"""Tests for MahJax LUT parity (CPU + PyTorch + CUDA RawKernel) and GpuMahjaxEnv."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import bakkai_arena as ba
from bakkai_arena.gpu import GpuHandEvaluator, GpuMahjaxEnv, cuda_kernels_available


def _sample_random_hands(rng: np.random.Generator, n: int, tiles_per_hand: int) -> np.ndarray:
    out = np.zeros((n, 34), dtype=np.uint8)
    deck = np.arange(136, dtype=np.int32)
    for i in range(n):
        drawn = rng.choice(deck, size=tiles_per_hand, replace=False)
        for tid in drawn:
            out[i, tid // 4] += 1
    return out


def test_mahjax_cpu_and_torch_lut_exact_parity() -> None:
    rng = np.random.default_rng(2026)
    hands14 = _sample_random_hands(rng, 128, 14)
    hands13 = _sample_random_hands(rng, 128, 13)

    # Special edge-case hands: Chiitoitsu tenpai, Kokushi 13-wait, Standard Pinfu agari
    hands13[0] = ba.convert.mpsz_to_counts34("113355p224466s7z")
    hands13[1] = ba.convert.mpsz_to_counts34("19m19p19s1234567z")
    hands14[0] = ba.convert.mpsz_to_counts34("123456m234p56788s")

    rust_sh14 = ba.batch_shanten_cpu(hands14)
    ev_cpu = GpuHandEvaluator(device="cpu", prefer_cupy=False)
    torch_sh14 = ev_cpu.batch_shanten(hands14).cpu().numpy()
    np.testing.assert_array_equal(rust_sh14, torch_sh14)
    assert rust_sh14[0] == -1

    # Check wait_mask_34 parity on all 128 13-tile hands
    torch_waits = ev_cpu.batch_wait_mask(hands13).cpu().numpy()
    for i in range(len(hands13)):
        mask_u64 = ba.wait_mask_34(hands13[i])
        expected = np.array([(mask_u64 >> k) & 1 == 1 for k in range(34)], dtype=bool)
        np.testing.assert_array_equal(torch_waits[i], expected)


def test_gpu_mahjax_env_cpu_fallback_rollout() -> None:
    env = GpuMahjaxEnv(64, device="cpu", rule="mleague", auto_reset=False)
    obs = env.reset(seed=123)
    assert obs.hand_counts.shape == (64, 34)
    for _ in range(90):
        if bool(obs.done.all()):
            break
        actions = obs.legal_mask.to(torch.int32).argmax(dim=1)
        obs = env.step(actions)
    assert int(obs.done.sum()) > 0


def test_auto_reset_returns_terminal_scores_and_preserves_ongoing_tables() -> None:
    env = GpuMahjaxEnv(2, device="cpu", rule=ba.GameRule(tenpai_pool=2000), auto_reset=True)
    obs = env.reset(seed=123)
    # Seat 0 discards 5m and keeps a thirteen-sided wait. Only table 0 is exhausted.
    env.wall_ptr[0] = 122
    env.hands[0, 0] = torch.from_numpy(ba.convert.mpsz_to_counts34("159m19p19s1234567z"))
    env.hands[0, 1:] = torch.from_numpy(ba.convert.mpsz_to_counts34("12m19p19s1234567z"))
    obs = env.step([4, int(obs.legal_mask[1].int().argmax())])
    assert obs.done.tolist() == [True, False]
    assert obs.terminal_scores[0].tolist() == [27000, 24300, 24300, 24400]
    assert obs.scores[0].tolist() == [25000] * 4
    assert obs.wall_remaining.tolist() == [69, 68]
    assert not env.observe().done.any()
    next_obs = env.step(obs.legal_mask.int().argmax(dim=1))
    assert not next_obs.done.any() and next_obs.terminal_scores is None
    assert obs.done.tolist() == [True, False]


@pytest.mark.cuda
def test_cuda_rawkernel_and_gpu_mahjax_env_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")

    rng = np.random.default_rng(999)
    hands14 = _sample_random_hands(rng, 512, 14)
    hands13 = _sample_random_hands(rng, 512, 13)
    hands13[0] = ba.convert.mpsz_to_counts34("19m19p19s1234567z")
    hands13[1] = ba.convert.mpsz_to_counts34("112233p445566s1z")

    ev_torch = GpuHandEvaluator(device="cuda", prefer_cupy=False)
    ev_cuda = GpuHandEvaluator(device="cuda", prefer_cupy=True)
    if cuda_kernels_available():
        assert ev_cuda.prefer_cupy is True

    # 1. Exact shanten parity (Rust CPU vs CUDA Torch vs CUDA RawKernel)
    rust_sh = ba.batch_shanten_cpu(hands14)
    sh_torch = ev_torch.batch_shanten(hands14).cpu().numpy()
    sh_cuda = ev_cuda.batch_shanten(hands14).cpu().numpy()
    np.testing.assert_array_equal(rust_sh, sh_torch)
    np.testing.assert_array_equal(rust_sh, sh_cuda)

    # 2. Exact 34-way post-discard shanten parity
    disc_torch = ev_torch.batch_discard_shanten(hands14).cpu().numpy()
    disc_cuda = ev_cuda.batch_discard_shanten(hands14).cpu().numpy()
    np.testing.assert_array_equal(disc_torch, disc_cuda)

    # 3. Exact 34-way tenpai wait mask parity
    w_torch = ev_torch.batch_wait_mask(hands13).cpu().numpy()
    w_cuda = ev_cuda.batch_wait_mask(hands13).cpu().numpy()
    np.testing.assert_array_equal(w_torch, w_cuda)

    # 4. Pure-VRAM 1,024-table vectorized GpuMahjaxEnv rollout
    gpu_env = GpuMahjaxEnv(1024, device="cuda", rule="tenhou", auto_reset=True)
    obs = gpu_env.reset(seed=2026)
    assert obs.hand_counts.is_cuda and obs.legal_mask.is_cuda
    for _ in range(32):
        actions = obs.legal_mask.to(torch.int32).argmax(dim=1)
        obs = gpu_env.step(actions)
    torch.cuda.synchronize()
    assert obs.scores.shape == (1024, 4)


def test_onnx_passes_pipeline_regressions() -> None:
    """M-7 regressions: mutual exclusion, Gemm direct-weight check, bias-free beta, and FusedMatMul 1D guard."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    from bakkai_arena.onnx.passes import (
        fuse_ort_contrib_ops,
        lower_gemm_to_matmul_add,
        optimize_and_quantize_onnx,
        select_matmul_nodes_for_quantization,
    )

    # 1. optimize_and_quantize_onnx must reject quantize_convrot8=True + weight_fp16=True
    w = numpy_helper.from_array(np.ones((32, 32), dtype=np.float32), name="W")
    g_simple = helper.make_graph(
        [helper.make_node("MatMul", ["X", "W"], ["Y"], name="mm0")],
        "g_simple",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 32])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 32])],
        initializer=[w],
    )
    m_simple = helper.make_model(g_simple, opset_imports=[helper.make_opsetid("", 17)])
    with pytest.raises(ValueError, match="mutually exclusive"):
        optimize_and_quantize_onnx(m_simple, quantize_convrot8=True, weight_fp16=True)

    # 2. select_matmul_nodes_for_quantization(require_convrot8_eligible=True) rejects indirect Gemm weights
    w1 = numpy_helper.from_array(np.ones((64, 64), dtype=np.float32), name="W1")
    w2 = numpy_helper.from_array(np.ones((64, 64), dtype=np.float32), name="W2")
    g_gemm = helper.make_graph(
        [
            helper.make_node("Transpose", ["W1"], ["W1_t"], name="tr_w1", perm=[1, 0]),
            helper.make_node("Gemm", ["X", "W1_t"], ["Y1"], name="gemm_indirect", transB=0),
            helper.make_node("Gemm", ["Y1", "W2"], ["Y2"], name="gemm_direct", transB=1),
        ],
        "g_gemm",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 64])],
        [helper.make_tensor_value_info("Y2", TensorProto.FLOAT, [2, 64])],
        initializer=[w1, w2],
    )
    m_gemm = helper.make_model(g_gemm, opset_imports=[helper.make_opsetid("", 17)])
    selected_cr8 = select_matmul_nodes_for_quantization(
        m_gemm, op_types=("Gemm",), require_convrot8_eligible=True, min_dim=16, min_weight_elems=256
    )
    assert selected_cr8 == ["gemm_direct"]

    # 3. lower_gemm_to_matmul_add ignores beta when Gemm has no bias input, keeps biased beta != 1 un-lowered
    w_a = numpy_helper.from_array(np.ones((16, 16), dtype=np.float32), name="Wa")
    w_b = numpy_helper.from_array(np.ones((16, 16), dtype=np.float32), name="Wb")
    bias_b = numpy_helper.from_array(np.ones((16,), dtype=np.float32), name="Bb")
    g_beta = helper.make_graph(
        [
            helper.make_node("Gemm", ["X", "Wa"], ["H"], name="gemm_nobias", alpha=1.0, beta=0.0, transB=1),
            helper.make_node("Gemm", ["H", "Wb", "Bb"], ["Y"], name="gemm_badbeta", alpha=1.0, beta=2.0, transB=1),
        ],
        "g_beta",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 16])],
        initializer=[w_a, w_b, bias_b],
    )
    m_beta = helper.make_model(g_beta, opset_imports=[helper.make_opsetid("", 17)])
    lowered = lower_gemm_to_matmul_add(m_beta)
    assert lowered == 1
    op_types = [n.op_type for n in m_beta.graph.node]
    assert op_types == ["MatMul", "Gemm"]

    # 4. fuse_ort_contrib_ops does NOT fuse 1D left operand A with Transpose(B) into FusedMatMul
    g_1d = helper.make_graph(
        [
            helper.make_node("Transpose", ["B"], ["B_t"], name="tr_b", perm=[1, 0]),
            helper.make_node("MatMul", ["A_1d", "B_t"], ["Y_1d"], name="mm_1d"),
        ],
        "g_1d",
        [
            helper.make_tensor_value_info("A_1d", TensorProto.FLOAT, [16]),
            helper.make_tensor_value_info("B", TensorProto.FLOAT, [8, 16]),
        ],
        [helper.make_tensor_value_info("Y_1d", TensorProto.FLOAT, [8])],
    )
    m_1d = helper.make_model(g_1d, opset_imports=[helper.make_opsetid("", 17)])
    _, counts_1d = fuse_ort_contrib_ops(m_1d)
    assert counts_1d["fused_matmul"] == 0
    assert [n.op_type for n in m_1d.graph.node] == ["Transpose", "MatMul"]

    g_2d = helper.make_graph(
        [
            helper.make_node("Transpose", ["B"], ["B_t"], name="tr_b", perm=[1, 0]),
            helper.make_node("MatMul", ["A_2d", "B_t"], ["Y_2d"], name="mm_2d"),
        ],
        "g_2d",
        [
            helper.make_tensor_value_info("A_2d", TensorProto.FLOAT, [4, 16]),
            helper.make_tensor_value_info("B", TensorProto.FLOAT, [8, 16]),
        ],
        [helper.make_tensor_value_info("Y_2d", TensorProto.FLOAT, [4, 8])],
    )
    m_2d = helper.make_model(g_2d, opset_imports=[helper.make_opsetid("", 17)])
    _, counts_2d = fuse_ort_contrib_ops(m_2d)
    assert counts_2d["fused_matmul"] == 1
    assert any(n.op_type == "FusedMatMul" and n.domain == "com.microsoft" for n in m_2d.graph.node)


def test_convrot8_embedding_weight_sharing_and_cat_cache() -> None:
    """L-4 & P1 regressions: nn.Embedding weight sharing protection, non-contiguous qdata, and cat cache."""
    import torch.nn as nn

    from bakkai_arena.quant.convrot8_torch import (
        ConvRotLinear,
        convrot_linear_cat,
        quantize_module_convrot8,
    )

    class _TiedNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 32)
            self.lm_head = nn.Linear(32, 32, bias=False)
            self.lm_head.weight = self.emb.weight  # weight tied with nn.Embedding!
            self.q_proj = nn.Linear(32, 32, bias=True)
            self.k_proj = nn.Linear(32, 32, bias=True)

    torch.manual_seed(0)
    net = _TiedNet().eval()
    q_net, report = quantize_module_convrot8(
        net,
        protected_substrings=("emb",),
        min_weight_elems=256,
        inplace=True,
    )
    assert q_net is net
    assert isinstance(net.lm_head, nn.Linear), "lm_head tied to protected nn.Embedding must not be quantized"
    assert isinstance(net.q_proj, ConvRotLinear)
    assert isinstance(net.k_proj, ConvRotLinear)
    assert len(report["quantized_modules"]) == 2

    # Non-contiguous cr8_qdata + eval cache hit & invalidation on mutation
    x = torch.randn(4, 32)
    ref = torch.cat([net.q_proj(x), net.k_proj(x)], dim=-1)
    y1 = convrot_linear_cat(x, [net.q_proj, net.k_proj])
    y2 = convrot_linear_cat(x, [net.q_proj, net.k_proj])
    assert torch.allclose(y1, ref, atol=1e-5)
    assert torch.allclose(y2, ref, atol=1e-5)

    # Make cr8_qdata non-contiguous (transposed stride) -> must still work via .contiguous().t()
    net.q_proj._buffers["cr8_qdata"] = net.q_proj.cr8_qdata.t().contiguous().t()
    assert not net.q_proj.cr8_qdata.is_contiguous()
    y_nc = convrot_linear_cat(x, [net.q_proj, net.k_proj])
    assert torch.allclose(y_nc, ref, atol=1e-5)

    # Mutate cr8_scales -> cache must invalidate and reflect updated output
    with torch.no_grad():
        net.q_proj.cr8_scales.mul_(2.0)
    ref_mut = torch.cat([net.q_proj(x), net.k_proj(x)], dim=-1)
    y_mut = convrot_linear_cat(x, [net.q_proj, net.k_proj])
    assert torch.allclose(y_mut, ref_mut, atol=1e-5)
    assert not torch.allclose(y_mut, ref, atol=1e-3)


def test_convrot_linear_cat_stride_neg_aliasing_and_eval_bias_grad() -> None:
    """Bug 1 regressions: .t() stride aliasing, lazy-neg aliasing, and eval()+enable_grad() bias gradients."""
    import gc
    import torch.nn as nn

    from bakkai_arena.quant.convrot8_torch import ConvRotLinear, convrot_linear_cat

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(123)
        c0 = ConvRotLinear.from_linear(nn.Linear(32, 32, bias=True)).to(dev).eval()
        c1 = ConvRotLinear.from_linear(nn.Linear(32, 32, bias=True)).to(dev).eval()
        x = torch.randn(4, 32, device=dev)

        # Ensure c1.cr8_qdata is asymmetric so transposing changes outputs materially.
        assert not torch.equal(c1.cr8_qdata, c1.cr8_qdata.t())

        # (b) .t() stride-aliasing on c1._buffers["cr8_qdata"] (same data_ptr, _version, shape; swapped stride)
        y_orig = convrot_linear_cat(x, [c0, c1])
        ref_orig = torch.cat([c0(x), c1(x)], dim=-1)
        assert torch.allclose(y_orig, ref_orig, atol=1e-4)

        orig_ptr = c1.cr8_qdata.data_ptr()
        orig_ver = c1.cr8_qdata._version
        c1._buffers["cr8_qdata"] = c1.cr8_qdata.t()
        assert c1.cr8_qdata.data_ptr() == orig_ptr
        assert c1.cr8_qdata._version == orig_ver
        assert c1.cr8_qdata.stride() == (1, 32)

        y_trans = convrot_linear_cat(x, [c0, c1])
        ref_trans = torch.cat([c0(x), c1(x)], dim=-1)
        assert torch.allclose(y_trans, ref_trans, atol=1e-4)
        assert not torch.allclose(y_trans, y_orig, atol=1e-2)

        # Lazy-neg aliasing on c1._buffers["cr8_scales"] (same data_ptr, _version, shape, stride; is_neg=True)
        if hasattr(torch, "_neg_view"):
            s_ptr = c1.cr8_scales.data_ptr()
            s_ver = c1.cr8_scales._version
            c1._buffers["cr8_scales"] = torch._neg_view(c1.cr8_scales)
            assert c1.cr8_scales.data_ptr() == s_ptr
            assert c1.cr8_scales._version == s_ver
            assert c1.cr8_scales.is_neg()

            y_neg = convrot_linear_cat(x, [c0, c1])
            ref_neg = torch.cat([c0(x), c1(x)], dim=-1)
            assert torch.allclose(y_neg, ref_neg, atol=1e-4)
            assert not torch.allclose(y_neg, y_trans, atol=1e-2)

        # (c) eval() + torch.enable_grad() must never detach gradients on m.bias (even after warming cache)
        c0_g = ConvRotLinear.from_linear(nn.Linear(32, 32, bias=True)).to(dev).eval()
        c1_g = ConvRotLinear.from_linear(nn.Linear(32, 32, bias=True)).to(dev).eval()
        c0_g.bias.requires_grad_(True)
        c1_g.bias.requires_grad_(True)

        # Warm cache under no_grad first to prove cached entries are bypassed when grad is enabled.
        with torch.no_grad():
            _ = convrot_linear_cat(x, [c0_g, c1_g], include_bias=True)
        assert "_cr8_cat_cache" in c0_g.__dict__ and len(c0_g.__dict__["_cr8_cat_cache"]) == 1

        with torch.enable_grad():
            c0_g.zero_grad(set_to_none=True)
            c1_g.zero_grad(set_to_none=True)
            y_grad = convrot_linear_cat(x, [c0_g, c1_g], include_bias=True)
            assert y_grad.requires_grad
            y_grad.sum().backward()
        assert c0_g.bias.grad is not None
        assert c1_g.bias.grad is not None
        expected_grad = torch.full_like(c0_g.bias, float(x.shape[0]))
        assert torch.allclose(c0_g.bias.grad, expected_grad, atol=1e-5)
        assert torch.allclose(c1_g.bias.grad, expected_grad, atol=1e-5)

        # (a-cpu/cuda) non-first-module load_state_dict(..., assign=True) invalidates stale cache on c0
        c0_a = ConvRotLinear.from_linear(nn.Linear(64, 64, bias=True)).to(dev).eval()
        c1_a = ConvRotLinear.from_linear(nn.Linear(64, 64, bias=True)).to(dev).eval()
        x64 = torch.randn(4, 64, device=dev)
        y_before = convrot_linear_cat(x64, [c0_a, c1_a])
        new_sd = {
            "cr8_qdata": torch.full((64, 64), -7, dtype=torch.int8, device=dev),
            "cr8_scales": c1_a.cr8_scales.detach().clone(),
            "bias": c1_a.bias.detach().clone(),
        }
        c1_a.load_state_dict(new_sd, assign=True)
        del new_sd
        gc.collect()
        y_after = convrot_linear_cat(x64, [c0_a, c1_a])
        ref_after = torch.cat([c0_a(x64), c1_a(x64)], dim=-1)
        assert torch.allclose(y_after, ref_after, atol=1e-4)
        assert not torch.allclose(y_after, y_before, atol=1e-2)


@pytest.mark.cuda
def test_convrot_linear_cat_cuda_pointer_aba_regression() -> None:
    """Bug 1(a) regression: CUDA caching allocator Pointer ABA on non-first module load_state_dict(assign=True)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")
    import gc
    import torch.nn as nn

    from bakkai_arena.quant.convrot8_torch import ConvRotLinear, convrot_linear_cat

    torch.manual_seed(42)
    torch.cuda.empty_cache()
    c0 = ConvRotLinear.from_linear(nn.Linear(64, 64, bias=True)).cuda().eval()
    c1 = ConvRotLinear.from_linear(nn.Linear(64, 64, bias=True)).cuda().eval()
    x = torch.randn(4, 64, device="cuda")

    y0 = convrot_linear_cat(x, [c0, c1])
    old_q_ptr = c1.cr8_qdata.data_ptr()
    old_q_ver = c1.cr8_qdata._version
    keep_s, keep_b = c1.cr8_scales, c1.bias

    # Stage replacement payload on CPU first, then free old c1.cr8_qdata into the CUDA caching allocator.
    replacement_cpu = torch.full((64, 64), -7, dtype=torch.int8)
    tmp_q = torch.full((64, 64), 3, dtype=torch.int8, device="cuda")
    c1.load_state_dict({"cr8_qdata": tmp_q, "cr8_scales": keep_s, "bias": keep_b}, assign=True)
    del tmp_q
    gc.collect()

    # Drain lower-address free blocks of the same size class until CUDA caching allocator hands back old_q_ptr (ABA).
    hold: list[torch.Tensor] = []
    new_q: torch.Tensor | None = None
    for _ in range(32):
        cand = replacement_cpu.to("cuda")
        if cand.data_ptr() == old_q_ptr:
            new_q = cand
            break
        hold.append(cand)
    del hold
    assert new_q is not None and new_q.data_ptr() == old_q_ptr, (
        "expected CUDA caching allocator to reuse freed data_ptr for ABA test"
    )
    assert new_q._version == old_q_ver

    c1.load_state_dict({"cr8_qdata": new_q, "cr8_scales": keep_s, "bias": keep_b}, assign=True)
    del new_q

    y_aba = convrot_linear_cat(x, [c0, c1])
    ref_aba = torch.cat([c0(x), c1(x)], dim=-1)
    assert torch.allclose(y_aba, ref_aba, atol=1e-4)
    assert not torch.allclose(y_aba, y0, atol=1e-2)


def test_gpu_evaluator_validate_flag_and_cpu_cuda_env_step_parity() -> None:
    """P0 regression: GpuHandEvaluator validate=False parity and bit-exact CPU vs CUDA GpuMahjaxEnv stepping."""
    rng = np.random.default_rng(77)
    hands14 = _sample_random_hands(rng, 64, 14)
    hands13 = _sample_random_hands(rng, 64, 13)
    ev_cpu = GpuHandEvaluator(device="cpu", prefer_cupy=False)

    assert torch.equal(ev_cpu.batch_shanten(hands14, validate=True), ev_cpu.batch_shanten(hands14, validate=False))
    assert torch.equal(
        ev_cpu.batch_discard_shanten(hands14, validate=True),
        ev_cpu.batch_discard_shanten(hands14, validate=False),
    )
    assert torch.equal(ev_cpu.batch_wait_mask(hands13, validate=True), ev_cpu.batch_wait_mask(hands13, validate=False))

    bad = hands14.astype(np.int32).copy()
    bad[0, 0] = 256
    with pytest.raises(ValueError):
        ev_cpu.batch_shanten(bad, validate=True)

    if not torch.cuda.is_available():
        return

    ev_cuda = GpuHandEvaluator(device="cuda", prefer_cupy=True)
    h14_gpu = torch.from_numpy(hands14).cuda()
    h13_gpu = torch.from_numpy(hands13).cuda()
    assert torch.equal(ev_cuda.batch_shanten(h14_gpu, validate=True), ev_cuda.batch_shanten(h14_gpu, validate=False))
    assert torch.equal(
        ev_cuda.batch_discard_shanten(h14_gpu, validate=True),
        ev_cuda.batch_discard_shanten(h14_gpu, validate=False),
    )
    assert torch.equal(ev_cuda.batch_wait_mask(h13_gpu, validate=True), ev_cuda.batch_wait_mask(h13_gpu, validate=False))

    # Step-by-step CPU vs fused CUDA parity from identical initial deal (CPU vs CUDA Philox RNG streams differ)
    cpu_env = GpuMahjaxEnv(32, device="cpu", rule="tenhou", auto_reset=False)
    gpu_env = GpuMahjaxEnv(32, device="cuda", rule="tenhou", auto_reset=False)
    o_c = cpu_env.reset(seed=2027)
    gpu_env.reset(seed=2027)
    for attr in (
        "walls",
        "wall_ptr",
        "hands",
        "hands_aka",
        "rivers",
        "discards_seq",
        "discard_cnt",
        "scores",
        "riichi",
        "riichi_stage",
        "pending_riichi_seat",
        "pending_ron_mask",
        "riichi_sticks",
        "turn_seat",
        "active_seat",
        "phase",
        "last_discard_kind",
        "dora_indicator",
        "done",
    ):
        getattr(gpu_env, attr).copy_(getattr(cpu_env, attr).to("cuda"))
    o_g = gpu_env.observe()
    for step_idx in range(70):
        assert torch.equal(o_c.legal_mask, o_g.legal_mask.cpu()), f"legal_mask mismatch at step {step_idx}"
        assert torch.equal(o_c.scores, o_g.scores.cpu()), f"scores mismatch at step {step_idx}"
        assert torch.equal(o_c.done, o_g.done.cpu()), f"done mismatch at step {step_idx}"
        assert torch.equal(cpu_env.hands, gpu_env.hands.cpu()), f"hands mismatch at step {step_idx}"
        assert torch.equal(cpu_env.riichi, gpu_env.riichi.cpu()), f"riichi mismatch at step {step_idx}"
        if bool(o_c.done.all()):
            break
        # Pick highest-index legal action (triggers Tsumo/Riichi/Ron whenever available!)
        rev_idx = torch.arange(o_c.legal_mask.shape[1], dtype=torch.int32)
        acts = (o_c.legal_mask.to(torch.int32) * (rev_idx + 1)).argmax(dim=1)
        o_c = cpu_env.step(acts)
        o_g = gpu_env.step(acts.cuda())
    assert int(o_c.done.sum()) > 0
