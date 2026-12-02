"""Unit & CUDA parity tests for native Zero-JSON Tenhou Sanma `.mjlog` -> `BKR1` -> `DTB5` -> NumPy / CUDA."""

from __future__ import annotations

import numpy as np
import pytest

import bakkai_arena as ba
from bakkai_arena.bkr import BkrReplay
from bakkai_arena.cache import (
    CompactV5SanmaCodec,
    cuda_decode_v5_sanma_available,
    export_bkr_sanma_dtb5,
    export_mjlog_sanma_dtb5,
    iter_dtb5_packets,
    unpack_dtb5_packet_blobs,
    verify_cuda_decode_v5_sanma_parity,
)

SAMPLE_SANMA_XML = r"""<mjloggm ver="2.3">
<GO type="184" lobby="0"/>
<INIT seed="0,0,0,1,2,2" ten="350,350,350,0" oya="0" hai0="0,1,32,33,36,37,40,44,52,56,60,72,120" hai1="41,45,48,53,57,61,76,80,84,88,92,96,108" hai2="38,39,68,69,73,74,104,105,112,113,116,117,124"/>
<T109/><D109/>
<U110/><REACH who="1" step="1"/><E110/><REACH who="1" step="2"/>
<V121/><N who="2" m="31008"/><V125/><F125/>
<T3/><D0/>
<U111/>
<AGARI ba="0,1" hai="41,45,48,53,57,61,76,80,84,88,92,96,108,111" machi="111" ten="30,8000,1" yaku="1,1,0,1,52,1,54,1" doraHai="2" doraHaiUra="118" who="1" fromWho="1" sc="350,-40,340,70,350,-20,0,0" owari="310,-19.0,410,31.0,330,-12.0"/>
</mjloggm>"""


def test_sanma_mjlog_bkr_dtb5_roundtrip_and_numpy_decode():
    bkr = BkrReplay.from_tenhou_sanma_xml(SAMPLE_SANMA_XML)
    assert bkr.kyoku_count == 1

    dtb5_from_bkr = export_bkr_sanma_dtb5("sanma-001", bkr.to_bytes(), call_response_per_kyoku=2)
    dtb5_direct = export_mjlog_sanma_dtb5("sanma-001", SAMPLE_SANMA_XML, call_response_per_kyoku=2)
    assert dtb5_from_bkr == dtb5_direct

    pkts = list(iter_dtb5_packets(dtb5_direct))
    assert len(pkts) == 1
    pkt = pkts[0]
    assert pkt["meta"]["mode"] == "sanma"
    assert pkt["meta"]["tile_count"] == 27
    assert pkt["meta"]["opp_count"] == 2

    headers, var_blobs, ev_blobs = unpack_dtb5_packet_blobs(pkt)
    batch = CompactV5SanmaCodec().decode(
        headers, var_blobs, ev_blobs, style_prior=pkt["style_prior"], style_mode="live", as_torch=False
    )
    n = len(headers)
    assert n >= 5
    assert batch["tiles"].shape == (n, 2, 27, 96)
    assert batch["global_ctx"].shape == (n, 40)
    assert batch["opp_ctx"].shape == (n, 2, 40)
    assert batch["events"].shape[0] == n and batch["events"].shape[2] == 84
    assert batch["prefix"].shape == (n, 326)
    assert batch["opp_hist"].shape == (n, 2, 32)
    assert batch["wait_target"].shape == (n, 2, 27)
    assert batch["base_win_target"].shape == (n, 2, 29, 2)
    assert batch["yaku_target"].shape == (n, 2, 29, 2, 35)
    # 1m/9m isolated terminals (`18, 19`) must have zero suji/near channels (`20..24`, `45..49`)
    assert np.all(batch["tiles"][:, :, 18:20, 20:24] == 0.0)
    assert np.all(batch["tiles"][:, :, 18:20, 45:49] == 0.0)
    # Kita event must be encoded in events channel 6 and reflected in table_kita / opp_kita_tile
    assert np.any(batch["events"][..., 6] > 0.5)
    assert np.any(batch["global_ctx"][:, 18] > 0.0)
    # Verify seat 1's riichi tenpai wait on East (20 in Sanma27) is captured in labels
    assert np.any(batch["wait_target"][:, :, 20] > 0.5)

    # Bug 2 regression: INIT dora indicator `1m` (idx 18) -> `9m` (idx 19) is dora on EVERY decoded row!
    assert np.allclose(batch["global_ctx"][:, 16], 1.0 / 5.0, atol=1e-6)
    assert np.allclose(batch["tiles"][:, :, 18, 26], 0.25, atol=1e-6)
    assert np.allclose(batch["tiles"][:, :, 19, 16], 0.25, atol=1e-6)

    # Bug 4 regression: ALL discard rows (including all-negative Ron rows) have ron_eligible=True,
    # header flags bit 1 set, and ron_valid=True on every valid candidate; CallResponse rows have bit 1 = 0.
    has_cands = batch["candidate_valid"].any(axis=1)
    assert has_cands.any()
    saw_all_neg_discard = False
    for i in range(n):
        ron_flag = bool((int(headers[i]["flags"]) >> 1) & 1)
        meta_ron_elig = bool(pkt["meta"]["ron_eligible"][i])
        if has_cands[i]:
            assert meta_ron_elig is True
            assert ron_flag is True
            cv = batch["candidate_valid"][i]
            assert bool(batch["ron_valid"][i, cv, :].all())
            if float(batch["ron_target"][i, cv, :].sum()) == 0.0:
                saw_all_neg_discard = True
        else:
            assert meta_ron_elig is False
            assert ron_flag is False
            assert not bool(batch["ron_valid"][i].any())
    assert saw_all_neg_discard, "expected at least one all-negative discard row with ron_eligible=True"


@pytest.mark.cuda
def test_sanma_compact_v5_cuda_decode_parity():
    if not cuda_decode_v5_sanma_available():
        pytest.skip("CUDA/CuPy unavailable")
    dtb5 = export_mjlog_sanma_dtb5("sanma-cuda-001", SAMPLE_SANMA_XML, call_response_per_kyoku=2)
    pkt = next(iter_dtb5_packets(dtb5))
    headers, var_blobs, ev_blobs = unpack_dtb5_packet_blobs(pkt)
    for sm in ("live", "prior", "zero"):
        diffs = verify_cuda_decode_v5_sanma_parity(
            headers, var_blobs, ev_blobs, style_prior=pkt["style_prior"], style_mode=sm, atol=1e-5
        )
        assert max(diffs.values()) <= 1e-5
