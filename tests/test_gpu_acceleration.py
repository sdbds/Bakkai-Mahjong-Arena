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
