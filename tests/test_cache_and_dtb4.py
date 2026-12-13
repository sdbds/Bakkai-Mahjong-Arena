"""End-to-end tests for Rust `DTB4` export, `CompactV4Codec`, Lance 2.2 store, and CUDA decoding."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

import bakkai_arena as ba


def _sample_mjai_game_jsonl(seed: int = 42) -> tuple[list[dict], str]:
    env = ba.RiichiEnv("4p-red-east", seed=seed, rule="tenhou")
    obs = env.reset()
    while not env.done():
        acts = {pid: o.legal_actions()[0] for pid, o in obs.items() if o.legal_actions()}
        obs = env.step(acts)
    events = env.mjai_log
    jsonl = "\n".join(json.dumps(ev, separators=(",", ":")) for ev in events) + "\n"
    return events, jsonl


def test_rust_dtb4_export_and_python_codec_bitwise_roundtrip() -> None:
    _, mjai_jsonl = _sample_mjai_game_jsonl(seed=42)
    dtb4 = ba.cache.export_mjai_game_dtb4(
        "arena-dtb4-seed42",
        mjai_jsonl,
        split="train",
        per_kyoku=4,
        call_response_per_kyoku=2,
        chunk_size=16,
    )
    assert dtb4.startswith(b"DTB4")

    packets = list(ba.cache.iter_dtb4_packets(dtb4))
    assert len(packets) >= 1

    all_hdrs = []
    all_vars: list[bytes] = []
    all_evs: list[bytes] = []
    for pkt in packets:
        assert pkt["architecture"] == "compact-v4"
        assert pkt["split"] == "train"
        h, vb, eb = ba.cache.unpack_dtb4_packet_blobs(pkt)
        all_hdrs.append(h)
        all_vars.extend(vb)
        all_evs.extend(eb)

    headers = np.concatenate(all_hdrs, axis=0)
    assert len(headers) >= 4

    codec = ba.cache.CompactV4Codec()
    decoded_np = codec.decode(headers, all_vars, all_evs, compact=True, as_torch=False)
    assert decoded_np["tiles"].shape == (len(headers), 3, 34, 92)
    assert decoded_np["global_ctx"].shape == (len(headers), 36)
    assert decoded_np["opp_ctx"].shape == (len(headers), 3, 36)
    assert decoded_np["opp_hist"].shape == (len(headers), 3, 32)
    assert decoded_np["prefix"].shape == (len(headers), 519)

    # Full bitwise round-trip back to HEADER_V4 + var + events!
    re_hdrs, re_vars, re_evs = codec.encode(decoded_np, verify_roundtrip=True)
    assert np.array_equal(re_hdrs.view(np.uint8), headers.view(np.uint8))
    assert re_vars == all_vars
    assert re_evs == all_evs

    # Also check as_torch=True parity if PyTorch is installed
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        decoded_pt = codec.decode(headers, all_vars, all_evs, compact=True, as_torch=True)
        for col, arr_np in decoded_np.items():
            arr_pt = decoded_pt[col].cpu().numpy()
            assert np.array_equal(
                np.ascontiguousarray(arr_np).view(np.uint8),
                np.ascontiguousarray(arr_pt).view(np.uint8),
            ), f"PyTorch vs NumPy mismatch on {col}"


def test_cli_arena_cache_export_on_gzip_archive(tmp_path: Path) -> None:
    cli_bin = Path(__file__).resolve().parent.parent / "target" / "release" / "arena-cache-export.exe"
    if not cli_bin.exists():
        pytest.skip("arena-cache-export.exe not built yet")

    _, mjai_jsonl = _sample_mjai_game_jsonl(seed=108)
    gz_path = tmp_path / "sample_archive.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"game_id": "cli-game-0108", "log": mjai_jsonl}) + "\n")

    proc = subprocess.run(
        [
            str(cli_bin),
            "--mjai-raw",
            str(gz_path),
            "--split",
            "train",
            "--per-kyoku",
            "3",
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI stderr:\n{proc.stderr.decode('utf-8', errors='replace')}"
    assert proc.stdout.startswith(b"DTB4")
    pkts = list(ba.cache.iter_dtb4_packets(proc.stdout))
    assert sum(int(p["rows"]) for p in pkts) >= 2


def test_lance_v4_roundtrip_and_existing_cache_readback(tmp_path: Path) -> None:
    pytest.importorskip("lance")
    pytest.importorskip("pyarrow")

    _, mjai_jsonl = _sample_mjai_game_jsonl(seed=77)
    dtb4 = ba.cache.export_mjai_game_dtb4("lance-game-77", mjai_jsonl, split="train", per_kyoku=4)
    out_dir = tmp_path / "compact_v4_test_cache"

    stats = ba.cache.write_dtb4_stream_to_lance(
        dtb4,
        out_dir,
        row_encoding="zstd",
        verify_roundtrip=True,
        readback_samples=4,
    )
    assert stats["rows"] >= 4
    assert stats["readback_rows_verified"] >= 1

    for mode in ("live", "prior", "zero"):
        store = ba.cache.open_compact_lance_v4(out_dir, style_mode=mode, as_torch=False)
        try:
            b = store.batch([0, 1])
            assert b["tiles"].shape == (2, 3, 34, 92)
            if mode == "zero":
                assert np.all(b["opp_hist"] == 0)
        finally:
            store.close()

    # Optional read-only compatibility smoke check against an external CompactV4 Lance dataset
    # when `BAKKAI_EXISTING_LANCE_CACHE_DIR` is explicitly provided in the environment.
    existing_cal_env = os.environ.get("BAKKAI_EXISTING_LANCE_CACHE_DIR", "").strip()
    if existing_cal_env:
        existing_cal = Path(existing_cal_env)
        if (existing_cal / "manifest.json").exists():
            prod_store = ba.cache.open_compact_lance_v4(
                existing_cal, compact=True, style_mode="live", as_torch=False
            )
            try:
                assert len(prod_store) > 0
                n_take = min(4, len(prod_store))
                sample = prod_store.batch(list(range(n_take)))
                assert sample["tiles"].shape == (n_take, 3, 34, 92)
                assert sample["fu_target"].shape == (n_take, 3, 37, 2)
                raw = prod_store.raw_batch(list(range(n_take)), as_torch=False)
                assert raw["header_bytes"].shape == (n_take, ba.cache.HEADER_V4_BYTES)
            finally:
                prod_store.close()


@pytest.mark.cuda
def test_cuda_decode_compact_v4_bitwise_parity() -> None:
    if not ba.cache.cuda_decode_v4_available():
        pytest.skip("CUDA + CuPy + PyTorch required for GPU CompactV4 decode test")

    _, mjai_jsonl = _sample_mjai_game_jsonl(seed=99)
    dtb4 = ba.cache.export_mjai_game_dtb4(
        "cuda-dtb4-seed99",
        mjai_jsonl,
        split="train",
        per_kyoku=6,
        call_response_per_kyoku=2,
    )
    pkt = next(ba.cache.iter_dtb4_packets(dtb4))
    headers, var_blobs, ev_blobs = ba.cache.unpack_dtb4_packet_blobs(pkt)

    ba.cache.verify_cuda_decode_v4_parity(headers, var_blobs, ev_blobs, device="cuda")

    raw = ba.cache.pack_raw_v4_blobs(headers, var_blobs, ev_blobs, as_torch=True)
    out, pre = ba.cache.decode_compact_v4_cuda(
        raw,
        device="cuda",
        compact=False,
        return_predecoded_events=True,
    )
    assert out["tiles"].dtype == __import__("torch").float32
    assert pre["ev_c"].shape[0] == len(headers)
    assert pre["event_state_v6"].shape[2] == 22


@pytest.mark.cuda
def test_cuda_decode_compact_v4_poisoned_arena_and_max_fu_guard() -> None:
    """Verify partial-zero arena leaves zero uninitialized bytes and max_fu guard enforces manifest cap."""
    if not ba.cache.cuda_decode_v4_available():
        pytest.skip("CUDA + CuPy + PyTorch required for GPU CompactV4 decode test")
    import torch

    _, mjai_jsonl = _sample_mjai_game_jsonl(seed=105)
    dtb4 = ba.cache.export_mjai_game_dtb4(
        "cuda-dtb4-seed105",
        mjai_jsonl,
        split="train",
        per_kyoku=8,
        call_response_per_kyoku=2,
    )
    pkt = next(ba.cache.iter_dtb4_packets(dtb4))
    headers, var_blobs, ev_blobs = ba.cache.unpack_dtb4_packet_blobs(pkt)

    # Poison caching allocator memory with 0xA5 so any uninitialized byte in dense arena would fail parity
    poison = torch.full((32 * 1024 * 1024,), 0xA5, dtype=torch.uint8, device="cuda")
    del poison
    ba.cache.verify_cuda_decode_v4_parity(headers, var_blobs, ev_blobs, device="cuda")

    # Verify return_predecoded_events=True determinism across two different allocator poisons
    raw = ba.cache.pack_raw_v4_blobs(headers, var_blobs, ev_blobs, as_torch=True)
    out1, pre1 = ba.cache.decode_compact_v4_cuda(raw, device="cuda", compact=True, return_predecoded_events=True)
    poison2 = torch.full((32 * 1024 * 1024,), 0x5A, dtype=torch.uint8, device="cuda")
    del poison2
    out2, pre2 = ba.cache.decode_compact_v4_cuda(raw, device="cuda", compact=True, return_predecoded_events=True)
    for col in out1:
        assert torch.equal(out1[col].contiguous().view(torch.uint8), out2[col].contiguous().view(torch.uint8))
    for k, v1 in pre1.items():
        if isinstance(v1, dict):
            for sk, sv1 in v1.items():
                assert torch.equal(sv1.contiguous().view(torch.uint8), pre2[k][sk].contiguous().view(torch.uint8))
        else:
            assert torch.equal(v1.contiguous().view(torch.uint8), pre2[k].contiguous().view(torch.uint8))

    # Verify max_fu < 6 guard rejects any row whose actual fu_code exceeds max_fu
    fu_valid = out1["fu_valid"].cpu().numpy()
    fu_target = out1["fu_target"].cpu().numpy()
    if bool(fu_valid.any()):
        max_present = int(fu_target[fu_valid].max())
        if max_present > 0:
            with pytest.raises(ValueError, match="exceeds manifest max_fu"):
                ba.cache.decode_compact_v4_cuda(raw, device="cuda", compact=True, max_fu=max_present - 1)
