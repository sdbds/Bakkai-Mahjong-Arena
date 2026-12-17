"""Unit & CUDA parity tests for native Zero-JSON Sanma replay XML -> `BKR1` -> `DTB5` -> NumPy / CUDA."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest

import bakkai_arena as ba
from bakkai_arena.bkr import BkrReplay
from bakkai_arena.cache import (
    CompactLanceV5SanmaStorage,
    CompactV5SanmaCodec,
    cuda_decode_v5_sanma_available,
    export_bkr_sanma_dtb5,
    export_xml_sanma_dtb5,
    iter_dtb5_packets,
    unpack_dtb5_packet_blobs,
    verify_cuda_decode_v5_sanma_parity,
    write_dtb5_stream_to_lance,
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


@pytest.mark.parametrize("go_type", [186, 188])
def test_generic_sanma_bkr_with_incompatible_teacher_rules_cannot_export_dtb5(go_type):
    xml = SAMPLE_SANMA_XML.replace('type="184"', f'type="{go_type}"')
    replay = BkrReplay.from_tenhou_xml(xml)
    assert replay.kyoku_count == 1
    with pytest.raises(ValueError, match="DTB5 requires"):
        replay.export_sanma_dtb5("non-standard")


def test_sanma_xml_bkr_dtb5_roundtrip_and_numpy_decode():
    bkr = BkrReplay.from_tenhou_sanma_xml(SAMPLE_SANMA_XML)
    assert bkr.kyoku_count == 1

    dtb5_from_bkr = export_bkr_sanma_dtb5("sanma-001", bkr.to_bytes(), call_response_per_kyoku=2)
    dtb5_direct = export_xml_sanma_dtb5("sanma-001", SAMPLE_SANMA_XML, call_response_per_kyoku=2)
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
    dtb5 = export_xml_sanma_dtb5("sanma-cuda-001", SAMPLE_SANMA_XML, call_response_per_kyoku=2)
    pkt = next(iter_dtb5_packets(dtb5))
    headers, var_blobs, ev_blobs = unpack_dtb5_packet_blobs(pkt)
    for sm in ("live", "prior", "zero"):
        diffs = verify_cuda_decode_v5_sanma_parity(
            headers, var_blobs, ev_blobs, style_prior=pkt["style_prior"], style_mode=sm, atol=1e-5
        )
        assert max(diffs.values()) <= 1e-5


def _tenhou_pon_m(base_t34: int, unused_copy: int, called_pos: int, from_rel: int) -> int:
    """Encode a Tenhou XML Pon `m` bitfield."""
    t = base_t34 * 3 + called_pos
    return (t << 9) | (unused_copy << 5) | (1 << 3) | from_rel


def _tenhou_kakan_m(base_t34: int, added_copy: int, called_pos: int, from_rel: int) -> int:
    """Encode a Tenhou XML Kakan (AddedKan) `m` bitfield."""
    t = base_t34 * 3 + called_pos
    return (t << 9) | (added_copy << 5) | (1 << 4) | from_rel


# Tenhou Sanma XML where dora indicator is 4p (tid=48 -> 5p is dora), Seat 1 pons three black 5p (53,54,55)
# off Seat 0's discard of 53, discards 124, then draws red 0p (tid=52) and declares Kakan on 0p!
SAMPLE_SANMA_KAKAN_XML = (
    '<mjloggm ver="2.3">\n'
    '<GO type="184" lobby="0"/>\n'
    '<INIT seed="0,0,0,1,2,48" ten="350,350,350,0" oya="0" '
    'hai0="53,0,1,2,32,33,34,36,37,38,39,41,42" '
    'hai1="54,55,40,44,49,76,84,92,96,100,60,61,124" '
    'hai2="56,57,58,62,64,65,66,68,69,70,71,108,109"/>\n'
    '<T43/><D53/>\n'
    f'<N who="1" m="{_tenhou_pon_m(13, 0, 0, 3)}"/><E124/>\n'
    '<V110/><F110/>\n'
    '<T3/><D3/>\n'
    '<U52/>'
    f'<N who="1" m="{_tenhou_kakan_m(13, 0, 0, 3)}"/><U80/>\n'
    '<AGARI ba="0,0" hai="40,44,49,60,61,76,80,84,92,96,100" '
    f'm="{_tenhou_kakan_m(13, 0, 0, 3)}" machi="80" ten="40,9000,1" '
    'yaku="4,1,8,1,52,4,54,1" doraHai="48" who="1" fromWho="1" '
    'sc="350,-60,350,90,350,-30,0,0" owari="290,-16.0,440,34.0,320,-18.0"/>\n'
    '</mjloggm>'
)


def test_sanma_kakan_sidecar_encodes_the_added_five_as_a_kan_not_a_pass():
    replay = BkrReplay.from_tenhou_xml(SAMPLE_SANMA_KAKAN_XML)
    rows = replay.extract_sidecar().records
    added = rows[rows["chosen_tid"] == 52]
    assert added["actor_seat"].tolist() == [1]
    assert added["chosen_action_id"].tolist() == [35]  # 29 + 6 (compact 5p)


@pytest.fixture
def pending_kan_packets():
    dtb5 = export_xml_sanma_dtb5("sanma-kakan-001", SAMPLE_SANMA_KAKAN_XML, call_response_per_kyoku=4)
    pkt = next(iter_dtb5_packets(dtb5))
    headers, var_blobs, ev_blobs = unpack_dtb5_packet_blobs(pkt)
    prior = pkt["style_prior"]
    r = np.flatnonzero(headers["self_flags"] & 0x80)[0]
    # Decoder-only ClosedKan sample: 4p indicator, then seat 1 declares four 5p including red.
    ev_ck = bytes([0x43, 0xDB, 0x44, 4, 4, 4, 27])
    return (
        pkt["meta"],
        (headers, var_blobs, ev_blobs, prior),
        (headers[r : r + 1], [var_blobs[r]], [ev_ck], prior[r : r + 1]),
    )


def test_sanma_pending_kan_dora_red5_and_teacher_labels(pending_kan_packets):
    meta, (headers, var_blobs, ev_blobs, prior), ankan = pending_kan_packets
    assert meta["teacher_version"] == "native-reader-sanma-v1.1"
    batch = CompactV5SanmaCodec().decode(
        headers, var_blobs, ev_blobs, style_prior=prior, style_mode="live", as_torch=False
    )

    # Locate the Kakan CallResponse rows (`global_ctx[:, 23] == 1` & `global_ctx[:, 39] == 1`)
    kakan_rows = np.where((batch["global_ctx"][:, 23] > 0.5) & (batch["global_ctx"][:, 39] > 0.5))[0]
    assert len(kakan_rows) == 2, f"expected 2 opponent CallResponse rows on Kakan, got {len(kakan_rows)}"

    # For each viewer (Seat 0 -> opp 0 is Seat 1; Seat 2 -> opp 1 is Seat 1), check Seat 1's features & labels:
    for r in kakan_rows:
        # Find which opponent declared the pending Kakan from the last valid event (ch 5=Meld, ch 77=AddedKan, ch 80=Decl)
        ev_v = batch["event_valid"][r] > 0.5
        last_ev = batch["events"][r, np.where(ev_v)[0][-1]]
        assert last_ev[5] > 0.5 and last_ev[77] > 0.5 and last_ev[80] > 0.5
        kan_oi = 0 if last_ev[1] > 0.5 else 1
        other_oi = 1 - kan_oi

        # 3 black 5p Pon (3 dora) + pending red 0p Kakan (+1 normal dora + 1 red5) = 5 visible meld dora!
        assert np.isclose(batch["opp_ctx"][r, kan_oi, 30], 5.0 / 8.0, atol=1e-6)
        assert np.isclose(batch["opp_ctx"][r, kan_oi, 33], 5.0 / 12.0, atol=1e-6)
        assert np.isclose(batch["opp_ctx"][r, kan_oi, 28], 0.5, atol=1e-6)
        assert np.isclose(batch["opp_ctx"][r, kan_oi, 6], 10.0 / 13.0, atol=1e-6)
        assert batch["tiles"][r, kan_oi, 4, 89] == 1.0
        assert batch["tiles"][r, other_oi, 4, 92] == 1.0
        assert batch["tiles"][r, kan_oi, 4, 17] == 0.0  # all 4 copies of 5p visible

        # Teacher han_target on Tsumo of 3s (Sanma29=11) must be 6 han (Tanyao 1 + 5 dora); han >= 5 -> fu_valid=False
        assert batch["base_win_target"][r, kan_oi, 11, 1] == 1.0
        assert batch["han_target"][r, kan_oi, 11, 1] == 6
        assert bool(batch["fu_valid"][r, kan_oi, 11, 1]) is False

    headers, var_blobs, ev_blobs, prior = ankan
    batch_ck = CompactV5SanmaCodec().decode(headers, var_blobs, ev_blobs, style_prior=prior)
    assert np.isclose(batch_ck["opp_ctx"][0, 0, 30], 5.0 / 8.0, atol=1e-6)
    assert np.isclose(batch_ck["opp_ctx"][0, 0, 33], 5.0 / 12.0, atol=1e-6)
    assert np.isclose(batch_ck["opp_ctx"][0, 0, 28], 0.5, atol=1e-6)
    assert np.isclose(batch_ck["opp_ctx"][0, 0, 6], 10.0 / 13.0, atol=1e-6)  # concealed slots reduced 13 -> 10
    assert batch_ck["tiles"][0, 0, 4, 89] == 1.0
    assert batch_ck["tiles"][0, 1, 4, 92] == 1.0
    assert batch_ck["tiles"][0, 0, 4, 17] == 0.0


@pytest.mark.cuda
def test_sanma_pending_kan_cuda_parity(pending_kan_packets):
    if not cuda_decode_v5_sanma_available():
        pytest.skip("CUDA/CuPy unavailable")
    _, kakan, ankan = pending_kan_packets
    for headers, var_blobs, ev_blobs, prior in (kakan, ankan):
        diffs = verify_cuda_decode_v5_sanma_parity(
            headers, var_blobs, ev_blobs, style_prior=prior, style_mode="live", atol=1e-5
        )
        assert max(diffs.values()) <= 1e-5


def test_sanma_lance_does_not_publish_mixed_teacher_versions(tmp_path):
    pytest.importorskip("lance")
    packet = export_xml_sanma_dtb5("teacher-versions", SAMPLE_SANMA_XML)
    end = 8 + int.from_bytes(packet[4:8], "little")
    meta = json.loads(packet[8:end])

    def packet_with_version(version, group_tag="g0"):
        header = dict(meta)
        header["groups"] = [f"{group_tag}:{g}" for g in meta["groups"]]
        header["decision_ids"] = [f"{group_tag}:{d}" for d in meta["decision_ids"]]
        if version is None:
            del header["teacher_version"]
        else:
            header["teacher_version"] = version
        encoded = json.dumps(header).encode()
        return b"DTB5" + len(encoded).to_bytes(4, "little") + encoded + packet[end:]

    old = packet_with_version("native-reader-sanma-v1.0", "g0")
    unversioned = packet_with_version(None, "g1")
    new_a = packet_with_version("native-reader-sanma-v1.1", "g2")
    new_b = packet_with_version("native-reader-sanma-v1.1", "g3")
    manifest = write_dtb5_stream_to_lance(old + unversioned, tmp_path, rows_per_batch=1)
    assert manifest["teacher_version"] == "native-reader-sanma-v1.0"
    version = CompactLanceV5SanmaStorage(tmp_path).dataset.version

    for stream in (new_a + unversioned, old + new_a):
        with pytest.raises((ValueError, OSError), match="teacher_version"):
            write_dtb5_stream_to_lance(io.BytesIO(stream), tmp_path, rows_per_batch=1)
        storage = CompactLanceV5SanmaStorage(tmp_path)
        assert storage.dataset.version == version
        assert storage.manifest == manifest

    manifest = write_dtb5_stream_to_lance(new_a + new_b, tmp_path, rows_per_batch=1)
    assert manifest["teacher_version"] == "native-reader-sanma-v1.1"
    assert len(CompactLanceV5SanmaStorage(tmp_path)) == 2 * meta["rows"]
    with pytest.raises((ValueError, OSError), match="zero rows"):
        write_dtb5_stream_to_lance(b"", tmp_path)
    assert CompactLanceV5SanmaStorage(tmp_path).manifest == manifest


def test_sanma_codec_bounds_validation_and_count_valid_parity():
    """M-11 regression: sanma_codec validates header/var_blob bounds and keeps count_valid independent of shanten_valid."""
    dtb5 = export_xml_sanma_dtb5("sanma-bounds-001", SAMPLE_SANMA_XML, call_response_per_kyoku=2)
    pkt = next(iter_dtb5_packets(dtb5))
    headers, var_blobs, ev_blobs = unpack_dtb5_packet_blobs(pkt)
    prior = pkt["style_prior"]
    codec = CompactV5SanmaCodec()

    # 1. Invalid header scalars (rw=3, kyoku_0=3, self_rank=3, opp_r=3, opp_rank=3) must raise ValueError
    for field_mut in (
        lambda h: h.__setitem__("round_info", np.uint16((int(h["round_info"]) & ~3) | 3)),
        lambda h: h.__setitem__("round_info", np.uint16((int(h["round_info"]) & ~(3 << 2)) | (3 << 2))),
        lambda h: h.__setitem__("round_info", np.uint16((int(h["round_info"]) & ~(3 << 13)) | (3 << 13))),
        lambda h: h["opp_meta"].__setitem__(0, np.uint8((int(h["opp_meta"][0]) & ~3) | 3)),
        lambda h: h["opp_meta"].__setitem__(0, np.uint8((int(h["opp_meta"][0]) & ~(3 << 2)) | (3 << 2))),
    ):
        bad_h = headers[:1].copy()
        field_mut(bad_h[0])
        with pytest.raises(ValueError):
            codec.decode(bad_h, var_blobs[:1], ev_blobs[:1], style_prior=prior[:1], as_torch=False)

    # 2. Truncated var_blob, trailing garbage byte, and invalid candidate f29=29 must raise ValueError
    with pytest.raises(ValueError):
        codec.decode(headers[:1], [var_blobs[0][:-1]], ev_blobs[:1], style_prior=prior[:1], as_torch=False)
    with pytest.raises(ValueError):
        codec.decode(headers[:1], [var_blobs[0] + b"\x00"], ev_blobs[:1], style_prior=prior[:1], as_torch=False)
    bad_f29 = bytearray(var_blobs[0])
    if bad_f29[0] == 0:
        bad_f29 = bytearray([1, 29]) + bad_f29[1:]
    else:
        bad_f29[1] = 29
    with pytest.raises(ValueError):
        codec.decode(headers[:1], [bytes(bad_f29)], ev_blobs[:1], style_prior=prior[:1], as_torch=False)

    # 3. Clear shanten_valid bit (bit 4 of opp_meta) -> count_valid stays True, wait/tenpai/base_win valid become False
    h_nosh = headers[:2].copy()
    h_nosh[0]["opp_meta"][0] = np.uint8(int(h_nosh[0]["opp_meta"][0]) & ~(1 << 4))
    cpu_out = codec.decode(h_nosh, var_blobs[:2], ev_blobs[:2], style_prior=prior[:2], as_torch=False)
    assert bool(cpu_out["shanten_valid"][0, 0]) is False
    assert bool(cpu_out["count_valid"][0, 0].all()) is True
    assert bool(cpu_out["wait_valid"][0, 0].any()) is False
    assert bool(cpu_out["tenpai_valid"][0, 0]) is False
    assert bool(cpu_out["base_win_valid"][0, 0].any()) is False

    if cuda_decode_v5_sanma_available():
        diffs = verify_cuda_decode_v5_sanma_parity(
            h_nosh, var_blobs[:2], ev_blobs[:2], style_prior=prior[:2], style_mode="live", atol=0.0
        )
        assert max(diffs.values()) == 0.0


@pytest.mark.cuda
def test_sanma_compact_v5_cuda_compact_and_packed_dict_parity():
    """M-11 & P0 regression: exact CPU vs CUDA parity for compact=True/False, window=4, and packed 2D dict inputs."""
    if not cuda_decode_v5_sanma_available():
        pytest.skip("CUDA/CuPy unavailable")
    import torch

    from bakkai_arena.cache import decode_compact_v5_sanma_cuda

    dtb5 = export_xml_sanma_dtb5("sanma-cuda-compact", SAMPLE_SANMA_XML, call_response_per_kyoku=2)
    pkt = next(iter_dtb5_packets(dtb5))
    headers, var_blobs, ev_blobs = unpack_dtb5_packet_blobs(pkt)
    prior = pkt["style_prior"]
    n = len(headers)

    # Build packed 2D dict WITHOUT precomputed raw_ev_counts/cand_widths to exercise single-pass sizing too
    ev_lens = np.fromiter((len(b) for b in ev_blobs), dtype=np.int32, count=n)
    var_lens = np.fromiter((len(b) for b in var_blobs), dtype=np.int32, count=n)
    ev_mat = np.zeros((n, max(1, int(ev_lens.max()))), dtype=np.uint8)
    var_mat = np.zeros((n, max(1, int(var_lens.max()))), dtype=np.uint8)
    for i in range(n):
        if ev_lens[i]:
            ev_mat[i, : ev_lens[i]] = np.frombuffer(ev_blobs[i], dtype=np.uint8)
        if var_lens[i]:
            var_mat[i, : var_lens[i]] = np.frombuffer(var_blobs[i], dtype=np.uint8)

    raw_dict = {
        "header_bytes": torch.from_numpy(headers.view(np.uint8).reshape(n, -1).copy()),
        "ev_bytes": torch.from_numpy(ev_mat),
        "ev_lens": torch.from_numpy(ev_lens),
        "var_bytes": torch.from_numpy(var_mat),
        "var_lens": torch.from_numpy(var_lens),
        "style_prior_bytes": torch.from_numpy(prior.view(np.uint8).reshape(n, -1).copy()),
    }

    for compact in (False, True):
        for window in (160, 4):
            cpu_ref = CompactV5SanmaCodec().decode(
                headers,
                var_blobs,
                ev_blobs,
                window=window,
                style_prior=prior,
                style_mode="live",
                as_torch=True,
            )
            gpu_from_blobs = decode_compact_v5_sanma_cuda(
                headers,
                var_blobs,
                ev_blobs,
                style_prior=prior,
                device="cuda",
                window=window,
                style_mode="live",
                compact=compact,
            )
            gpu_from_dict = decode_compact_v5_sanma_cuda(
                raw_dict,
                device="cuda",
                window=window,
                style_mode="live",
                compact=compact,
            )
            for name, ref_t in cpu_ref.items():
                for label, got_t in (("blobs", gpu_from_blobs[name].cpu()), ("dict", gpu_from_dict[name].cpu())):
                    assert got_t.shape == ref_t.shape, f"{label} shape mismatch on {name}"
                    if compact:
                        exp_t = ref_t.to(dtype=got_t.dtype)
                        if got_t.dtype == torch.float16:
                            assert float((got_t.float() - exp_t.float()).abs().max().item()) <= 1e-3, (
                                f"{label} fp16 diff on {name}"
                            )
                        else:
                            assert torch.equal(got_t, exp_t), (
                                f"{label} compact mismatch on {name} (window={window})"
                            )
                    else:
                        assert got_t.dtype == ref_t.dtype, f"{label} dtype mismatch on {name}"
                        if ref_t.dtype == torch.float32:
                            assert float((got_t - ref_t).abs().max().item()) <= 1e-5, f"{label} diff on {name}"
                        else:
                            assert torch.equal(got_t, ref_t), f"{label} bitwise mismatch on {name} (window={window})"


def test_sanma_count_events_matrix_rejects_out_of_bounds_lengths():
    """Bug 3 unit regression: _count_events_matrix validates 0 <= el <= stride (ValueError, never IndexError)."""
    from bakkai_arena.cache.sanma_cuda_decoder import _count_events_matrix

    ev_mat = np.zeros((2, 8), dtype=np.uint8)
    with pytest.raises(ValueError, match="out of range"):
        _count_events_matrix(ev_mat, np.array([58, 0], dtype=np.int32))
    with pytest.raises(ValueError, match="out of range"):
        _count_events_matrix(ev_mat, np.array([0, -1], dtype=np.int32))


@pytest.mark.cuda
def test_sanma_compact_v5_cuda_packed_dict_prior_and_ev_lens_validation():
    """Bug 2 & Bug 3 regressions: packed-dict style_prior_bytes parity/validation and CUDA ev_lens bounds check."""
    if not cuda_decode_v5_sanma_available():
        pytest.skip("CUDA/CuPy unavailable")
    import torch

    from bakkai_arena.cache import decode_compact_v5_sanma_cuda
    from bakkai_arena.cache.sanma_schema import STYLE_PRIOR_SANMA_BYTES

    dtb5 = export_xml_sanma_dtb5("sanma-cuda-packed-val", SAMPLE_SANMA_XML, call_response_per_kyoku=2)
    pkt = next(iter_dtb5_packets(dtb5))
    headers, var_blobs, ev_blobs = unpack_dtb5_packet_blobs(pkt)
    n = len(headers)
    assert n >= 2

    # Populate distinct non-zero float16 values in style_prior so style_mode="prior" differs from "live".
    prior = pkt["style_prior"].copy()
    rng = np.random.default_rng(2026)
    prior["opp_hist_packed"] = rng.uniform(0.1, 0.9, size=(n, 2, 32)).astype(np.float16)

    ev_lens = np.fromiter((len(b) for b in ev_blobs), dtype=np.int32, count=n)
    var_lens = np.fromiter((len(b) for b in var_blobs), dtype=np.int32, count=n)
    ev_stride = max(1, int(ev_lens.max()))
    var_stride = max(1, int(var_lens.max()))
    ev_mat = np.zeros((n, ev_stride), dtype=np.uint8)
    var_mat = np.zeros((n, var_stride), dtype=np.uint8)
    for i in range(n):
        if ev_lens[i]:
            ev_mat[i, : ev_lens[i]] = np.frombuffer(ev_blobs[i], dtype=np.uint8)
        if var_lens[i]:
            var_mat[i, : var_lens[i]] = np.frombuffer(var_blobs[i], dtype=np.uint8)

    sp_bytes = prior.view(np.uint8).reshape(n, STYLE_PRIOR_SANMA_BYTES).copy()
    raw_dict = {
        "header_bytes": torch.from_numpy(headers.view(np.uint8).reshape(n, -1).copy()),
        "ev_bytes": torch.from_numpy(ev_mat),
        "ev_lens": torch.from_numpy(ev_lens),
        "var_bytes": torch.from_numpy(var_mat),
        "var_lens": torch.from_numpy(var_lens),
        "style_prior_bytes": torch.from_numpy(sp_bytes),
    }

    # Bug 2(a): packed-dict style_mode="prior" with valid (n, 100) style_prior_bytes matches CPU bit-exact on opp_hist
    for compact in (False, True):
        cpu_prior = CompactV5SanmaCodec().decode(
            headers, var_blobs, ev_blobs, style_prior=prior, style_mode="prior", as_torch=True
        )
        gpu_live = decode_compact_v5_sanma_cuda(raw_dict, device="cuda", style_mode="live", compact=compact)
        gpu_prior = decode_compact_v5_sanma_cuda(raw_dict, device="cuda", style_mode="prior", compact=compact)
        assert not torch.equal(gpu_prior["opp_hist"].cpu(), gpu_live["opp_hist"].cpu())
        for name, ref_t in cpu_prior.items():
            got_t = gpu_prior[name].cpu()
            assert got_t.shape == ref_t.shape, f"shape mismatch on {name}"
            if compact:
                exp_t = ref_t.to(dtype=got_t.dtype)
                if name == "opp_hist":
                    assert torch.equal(got_t.view(torch.uint16), exp_t.view(torch.uint16)), (
                        "compact prior opp_hist must be bit-exact with CPU"
                    )
                elif got_t.dtype == torch.float16:
                    assert float((got_t.float() - exp_t.float()).abs().max().item()) <= 1e-3, f"fp16 diff on {name}"
                else:
                    assert torch.equal(got_t, exp_t), f"compact mismatch on {name}"
            else:
                assert got_t.dtype == ref_t.dtype, f"dtype mismatch on {name}"
                if name == "opp_hist":
                    assert torch.equal(got_t, ref_t), "fp32 prior opp_hist must be bit-exact with CPU"
                elif ref_t.dtype == torch.float32:
                    assert float((got_t - ref_t).abs().max().item()) <= 1e-5, f"fp32 diff on {name}"
                else:
                    assert torch.equal(got_t, ref_t), f"bitwise mismatch on {name}"

    # Bug 2(b): undersized (1, 100) or malformed style_prior_bytes must raise ValueError before kernel launch
    bad_sp_dict = dict(raw_dict)
    bad_sp_dict["style_prior_bytes"] = torch.from_numpy(sp_bytes[:1].copy())
    with pytest.raises(ValueError, match="style_prior_bytes"):
        decode_compact_v5_sanma_cuda(bad_sp_dict, device="cuda", style_mode="prior")

    bad_sp_1d = dict(raw_dict)
    bad_sp_1d["style_prior_bytes"] = torch.from_numpy(sp_bytes.reshape(-1).copy())
    with pytest.raises(ValueError, match="style_prior_bytes"):
        decode_compact_v5_sanma_cuda(bad_sp_1d, device="cuda", style_mode="prior")

    # Bug 3: CUDA ev_lens with ev_lens[0] = ev_stride + 50 (and raw_ev_counts omitted) must raise ValueError, not IndexError
    bad_ev_lens_cuda = torch.from_numpy(ev_lens.copy()).cuda()
    bad_ev_lens_cuda[0] = ev_stride + 50
    cuda_dict_oob = {
        "header_bytes": raw_dict["header_bytes"].cuda(),
        "ev_bytes": raw_dict["ev_bytes"].cuda(),
        "ev_lens": bad_ev_lens_cuda,
        "var_bytes": raw_dict["var_bytes"].cuda(),
        "var_lens": raw_dict["var_lens"].cuda(),
        "style_prior_bytes": raw_dict["style_prior_bytes"].cuda(),
    }
    assert "raw_ev_counts" not in cuda_dict_oob
    with pytest.raises(ValueError, match="ev_lens"):
        decode_compact_v5_sanma_cuda(cuda_dict_oob, device="cuda", style_mode="prior")

    neg_ev_lens_cuda = torch.from_numpy(ev_lens.copy()).cuda()
    neg_ev_lens_cuda[0] = -1
    cuda_dict_neg = dict(cuda_dict_oob, ev_lens=neg_ev_lens_cuda)
    with pytest.raises(ValueError, match="ev_lens"):
        decode_compact_v5_sanma_cuda(cuda_dict_neg, device="cuda", style_mode="prior")


def test_sanma_lance_store_integrity_rollback_and_zero_copy_unit(tmp_path, monkeypatch):
    """M-15 regression (runs without live `lance`): Arrow zero-copy, integrity checks, bounded Session, rollback, index dedup."""
    pa = pytest.importorskip("pyarrow")
    from pathlib import Path
    import types
    from typing import Any

    from bakkai_arena.cache import sanma_lance_store as sls
    from bakkai_arena.cache.sanma_schema import HEADER_V5_SANMA_BYTES, STYLE_PRIOR_SANMA_BYTES

    packet = export_xml_sanma_dtb5("sanma-m15", SAMPLE_SANMA_XML, call_response_per_kyoku=2)
    end = 8 + int.from_bytes(packet[4:8], "little")
    meta = json.loads(packet[8:end])
    pkt = next(iter_dtb5_packets(packet))
    headers, var_blobs, ev_blobs = unpack_dtb5_packet_blobs(pkt)
    prior = pkt["style_prior"]
    n = len(headers)

    # 1. Zero-copy Arrow buffer extraction including sliced arrays
    hdr_arr = sls._fixed_size_binary_from_ndarray(pa, headers, HEADER_V5_SANMA_BYTES, "header")
    sp_arr = sls._fixed_size_binary_from_ndarray(pa, prior, STYLE_PRIOR_SANMA_BYTES, "style_prior")
    np.testing.assert_array_equal(sls.arrow_to_headers_v5_sanma(hdr_arr).view(np.uint8), headers.view(np.uint8))
    np.testing.assert_array_equal(sls.arrow_to_headers_v5_sanma(hdr_arr.slice(1)).view(np.uint8), headers[1:].view(np.uint8))
    np.testing.assert_array_equal(sls.arrow_to_style_prior_v5_sanma(sp_arr.slice(1)).view(np.uint8), prior[1:].view(np.uint8))

    def _rewrite_meta(mutator):
        m = json.loads(json.dumps(meta))
        mutator(m)
        enc = json.dumps(m).encode()
        return b"DTB5" + len(enc).to_bytes(4, "little") + enc + packet[end:]

    # Build lightweight in-memory fake lance shim to exercise full write_dtb5_stream_to_lance + raw_batch logic
    stored_tables: dict[str, Any] = {}
    captured_kwargs: dict[str, Any] = {}
    captured_sessions: list[dict[str, int]] = []
    commit_fail_exc: list[BaseException | None] = [None]

    class _FakeSession:
        def __init__(self, *, index_cache_size_bytes: int, metadata_cache_size_bytes: int):
            captured_sessions.append(
                {
                    "index_cache_size_bytes": index_cache_size_bytes,
                    "metadata_cache_size_bytes": metadata_cache_size_bytes,
                }
            )

    class _FakeFrag:
        def __init__(self, idx: int, tbl):
            self.idx = idx
            self.tbl = tbl

        def to_json(self):
            return {"id": self.idx}

        @classmethod
        def from_json(cls, s: str):
            return json.loads(s)

    class _FakeOverwrite:
        def __init__(self, schema, fragments):
            self.schema = schema
            self.fragments = fragments

    class _FakeDataset:
        def __init__(self, path, table, version=1):
            self.path = str(path)
            self._table = table
            self.version = version
            self.take_calls: list[list[int]] = []

        def count_rows(self):
            return self._table.num_rows

        def take(self, indices, columns=None):
            self.take_calls.append(list(indices))
            sub = self._table.take(indices)
            return sub.select(columns) if columns is not None else sub

        @classmethod
        def commit(cls, path, op, read_version=0):
            if commit_fail_exc[0] is not None:
                raise commit_fail_exc[0]
            tbl = stored_tables[str(path)]
            (Path(path) / "committed.marker").write_text("ok", encoding="utf-8")
            return cls(path, tbl, version=read_version + 1)

    def _fake_write_fragments(reader, ds_dir, **kwargs):
        captured_kwargs.clear()
        captured_kwargs.update(kwargs)
        batches = list(reader)
        tbl = pa.Table.from_batches(batches, schema=kwargs["schema"])
        stored_tables[str(ds_dir)] = tbl
        return [_FakeFrag(0, tbl)]

    fake_lance = types.SimpleNamespace(
        Session=_FakeSession,
        LanceDataset=_FakeDataset,
        LanceOperation=types.SimpleNamespace(Overwrite=_FakeOverwrite),
        dataset=lambda path, version=None, session=None: _FakeDataset(path, stored_tables[str(path)], version=version or 1),
    )
    monkeypatch.setattr(sls, "_require_lance", lambda: (pa, fake_lance, _FakeFrag, _fake_write_fragments))

    # 2. Valid write verifies bounded Session(0, 0), max_rows_per_file, max_bytes_per_file, and manifest
    out_dir = tmp_path / "sanma_ds"
    manifest = sls.write_dtb5_stream_to_lance(
        packet, out_dir, rows_per_batch=2, max_rows_per_file=512, max_bytes_per_file=1 << 20
    )
    assert manifest["rows"] == n
    assert captured_sessions[-1] == {"index_cache_size_bytes": 0, "metadata_cache_size_bytes": 0}
    assert captured_kwargs["max_rows_per_file"] == 512
    assert captured_kwargs["max_bytes_per_file"] == 1 << 20
    # Copy stored table key to final swapped ds_path so fake lance.dataset can open it
    stored_tables[str(out_dir / "data.lance")] = next(iter(stored_tables.values()))

    # 3. Duplicate decision_id, missing group prefix, and non-contiguous groups are rejected
    dup_pkt = _rewrite_meta(lambda m: m["decision_ids"].__setitem__(1, m["decision_ids"][0]))
    with pytest.raises(ValueError, match="duplicate decision ID"):
        sls.write_dtb5_stream_to_lance(dup_pkt, tmp_path / "bad_dup")

    bad_prefix = _rewrite_meta(lambda m: m["decision_ids"].__setitem__(0, "wrong-prefix:0"))
    with pytest.raises(ValueError, match="missing gameplay group prefix"):
        sls.write_dtb5_stream_to_lance(bad_prefix, tmp_path / "bad_pref")

    if n >= 3:
        non_contig = _rewrite_meta(
            lambda m: (
                m.__setitem__("groups", ["gA", "gB", "gA"] + ["gA"] * (n - 3)),
                m.__setitem__("decision_ids", [f"{g}:d{i}" for i, g in enumerate(["gA", "gB", "gA"] + ["gA"] * (n - 3))]),
            )
        )
        with pytest.raises(ValueError, match="non-contiguous"):
            sls.write_dtb5_stream_to_lance(non_contig, tmp_path / "bad_noncontig")

    # 4. BaseException (KeyboardInterrupt) rollback preserves existing data.lance and cleans tmp dirs
    commit_fail_exc[0] = KeyboardInterrupt("simulated interrupt")
    with pytest.raises(KeyboardInterrupt):
        sls.write_dtb5_stream_to_lance(packet, out_dir)
    commit_fail_exc[0] = None
    assert (out_dir / "data.lance" / "committed.marker").exists()
    assert not list(out_dir.glob(".data.lance.tmp-*"))
    assert not list(out_dir.glob(".data.lance.bak-*"))

    # 5. raw_batch deduplicates repeated indices and rejects out-of-bounds indices
    storage = sls.CompactLanceV5SanmaStorage(out_dir)
    r_hdrs, r_vars, r_evs, r_sp = storage.raw_batch([1, 0, 1])
    assert storage.dataset.take_calls[-1] == [0, 1]  # deduplicated take!
    assert len(r_hdrs) == 3 and len(r_vars) == 3 and len(r_evs) == 3 and len(r_sp) == 3
    np.testing.assert_array_equal(r_hdrs[0:1].view(np.uint8), r_hdrs[2:3].view(np.uint8))
    np.testing.assert_array_equal(r_hdrs[1:2].view(np.uint8), headers[0:1].view(np.uint8))
    assert r_vars[0] == var_blobs[1] and r_vars[2] == var_blobs[1] and r_evs[1] == ev_blobs[0]
    with pytest.raises(IndexError):
        storage.raw_batch([0, n])
    with pytest.raises(IndexError):
        storage.raw_batch([-1])


def test_sanma_ordinary_discard_call_response_export_decode_and_stats():
    from bakkai_arena.cache import export_sanma_with_audit

    buf, stats, counts = export_sanma_with_audit(
        "sanma-dc-001",
        SAMPLE_SANMA_KAKAN_XML,
        split="dev",
        call_response_per_kyoku=64,
        discard_call_response_per_kyoku=64,
        include_counts=True,
    )
    assert stats["kyokus_rejected"] == 0
    assert stats["call_response_rows_rejected"] == 0
    assert stats["discard_call_rows"] == 1
    assert stats["kakan_declared_rows"] == 2
    assert stats["call_response_rows"] == 3
    assert stats["rows_emitted"] == 7
    assert counts is not None and len(counts["decision_id"]) == 7

    pkt = next(iter_dtb5_packets(buf))
    headers, var_blobs, ev_blobs = unpack_dtb5_packet_blobs(pkt)
    batch = CompactV5SanmaCodec().decode(
        headers, var_blobs, ev_blobs, style_prior=pkt["style_prior"], style_mode="live", as_torch=False
    )
    dc_rows = np.where(
        (batch["global_ctx"][:, 23] > 0.5)
        & (batch["global_ctx"][:, 38] < 0.5)
        & (batch["global_ctx"][:, 39] < 0.5)
    )[0]
    assert len(dc_rows) == 1
    r = int(dc_rows[0])
    assert ":call:s1" in pkt["meta"]["decision_ids"][r]
    assert not bool(batch["candidate_valid"][r].any())
    assert not bool(batch["ron_valid"][r].any())
    assert bool(batch["wait_valid"][r].all())
    ev_v = batch["event_valid"][r] > 0.5
    last_ev = batch["events"][r, np.where(ev_v)[0][-1]]
    assert last_ev[4] > 0.5  # Discard event at tail
    assert last_ev[2] > 0.5  # Seat 0 relative to viewer Seat 1 is rel seat 2 (kamicha)
    # 5p (t27=4) must NOT be marked passed for Seat 2 (opp 0 for viewer 1) during live CallResponse
    assert batch["tiles"][r, 0, 4, 37] == 0.0
    assert batch["tiles"][r, 0, 4, 38] == 0.0

    # BKR1 path produces byte-for-byte identical DTB5 packet
    bkr = BkrReplay.from_tenhou_sanma_xml(SAMPLE_SANMA_KAKAN_XML)
    buf_bkr = bkr.export_sanma_dtb5(
        "sanma-dc-001", split="dev", call_response_per_kyoku=64, discard_call_response_per_kyoku=64
    )
    assert buf_bkr == buf


@pytest.mark.cuda
def test_sanma_ordinary_discard_call_response_cuda_parity():
    if not cuda_decode_v5_sanma_available():
        pytest.skip("CUDA/CuPy unavailable")
    dtb5 = export_xml_sanma_dtb5(
        "sanma-dc-cuda-001",
        SAMPLE_SANMA_KAKAN_XML,
        split="dev",
        call_response_per_kyoku=64,
        discard_call_response_per_kyoku=64,
    )
    pkt = next(iter_dtb5_packets(dtb5))
    headers, var_blobs, ev_blobs = unpack_dtb5_packet_blobs(pkt)
    for sm in ("live", "prior", "zero"):
        diffs = verify_cuda_decode_v5_sanma_parity(
            headers, var_blobs, ev_blobs, style_prior=pkt["style_prior"], style_mode=sm, atol=1e-5
        )
        assert max(diffs.values()) <= 1e-5


def test_sanma_v62_schema_v3_codec_lance_kita_passed_and_non_latching_kuikae(tmp_path):
    from bakkai_arena.cache import (
        COMPACT_LANCE_V5_SANMA_SCHEMA_V3,
        COMPACT_V5_SANMA_PACKET_SCHEMA_V3,
        FEATURE_SCHEMA_SANMA_V62,
        STYLE_SCHEMA_SANMA_V3,
        export_sanma_with_audit,
    )

    buf, stats, counts = export_sanma_with_audit(
        "sanma-v62-001",
        SAMPLE_SANMA_XML,
        split="train",
        per_kyoku=None,
        call_response_per_kyoku=4,
        discard_call_response_per_kyoku=4,
        include_counts=True,
        schema_version=3,
        importance_sample=False,
    )
    assert stats["kyokus_rejected"] == 0
    assert counts is not None and counts["tally_dim"] == 29
    assert counts["live29"].shape == (stats["rows_emitted"], 2, 29)
    assert counts["prior29"].shape == (stats["rows_emitted"], 2, 29)

    pkt = next(iter_dtb5_packets(buf))
    assert pkt["meta"]["packet_schema"] == COMPACT_V5_SANMA_PACKET_SCHEMA_V3
    assert pkt["meta"]["feature_schema"] == FEATURE_SCHEMA_SANMA_V62
    assert pkt["meta"]["style_schema"] == STYLE_SCHEMA_SANMA_V3
    assert pkt["meta"]["teacher_version"] == "native-reader-sanma-v1.2"

    headers, var_blobs, ev_blobs = unpack_dtb5_packet_blobs(pkt)
    batch = CompactV5SanmaCodec().decode(
        headers, var_blobs, ev_blobs, style_prior=pkt["style_prior"], style_mode="live", as_torch=False
    )
    n = len(headers)
    assert "prefix" not in batch, "V6.2 6-input protocol must omit dead prefix"
    assert batch["global_ctx"].shape == (n, 48)
    assert batch["opp_ctx"].shape == (n, 2, 48)
    assert batch["tiles"].shape == (n, 2, 27, 96)

    # Post-Kita discard row for seat 0: seat 1 (opp 0) is in Riichi and passed seat 2's committed Kita -> North (23) passed_after_riichi=1!
    post_kita_rows = [
        i for i, d in enumerate(pkt["meta"]["decision_ids"])
        if d.endswith(":s0") and ":kita:" not in d and ":call:" not in d
    ]
    assert len(post_kita_rows) >= 2
    r_pk = post_kita_rows[-1]
    assert batch["tiles"][r_pk, 0, 23, 36] == 1.0
    assert batch["tiles"][r_pk, 0, 23, 37] == 1.0
    assert batch["tiles"][r_pk, 0, 23, 38] == 1.0
    # Viewer exact tobi proximity (35k -> 0.0) & 40k gap ((40k-35k)/20k = 0.25)
    assert np.isclose(batch["global_ctx"][r_pk, 44], 0.0, atol=1e-6)
    assert np.isclose(batch["global_ctx"][r_pk, 45], 0.25, atol=1e-6)
    # Opp 0 (seat 1, 34k) vs Opp 1 (seat 2, 35k): score diff = -1000 / 25000 = -0.04
    assert np.isclose(batch["opp_ctx"][r_pk, 0, 46], -1000.0 / 25000.0, atol=1e-6)
    assert np.isclose(batch["opp_ctx"][r_pk, 1, 46], 1000.0 / 25000.0, atol=1e-6)

    # Pending KitaDeclared CallResponse row for viewer 0: opp 1 (seat 2) has opp_ctx[:, 47] == 1.0!
    kita_rows = [i for i, d in enumerate(pkt["meta"]["decision_ids"]) if ":kita:s0" in d]
    assert len(kita_rows) == 1
    assert batch["opp_ctx"][kita_rows[0], 0, 47] == 0.0
    assert batch["opp_ctx"][kita_rows[0], 1, 47] == 1.0

    # Non-latching kuikae_blocked on SAMPLE_SANMA_KAKAN_XML (after Seat 1's Pon of 5p + post-Pon discard E124,
    # subsequent rows for viewer 0/2 MUST have kuikae_blocked[5p]=0.0, unlike V6.1 which latched it to 1.0!)
    buf_k = export_xml_sanma_dtb5("sanma-v62-kakan", SAMPLE_SANMA_KAKAN_XML, call_response_per_kyoku=4, schema_version=3)
    pkt_k = next(iter_dtb5_packets(buf_k))
    hk, vk, ek = unpack_dtb5_packet_blobs(pkt_k)
    bk = CompactV5SanmaCodec().decode(hk, vk, ek, style_prior=pkt_k["style_prior"], style_mode="live", as_torch=False)
    assert np.all(bk["tiles"][:, :, :, 84] == 0.0), "V6.2 kuikae_blocked must clear after post-Pon discard"

    # Lance v3 roundtrip
    pytest.importorskip("lance")
    manifest = write_dtb5_stream_to_lance(buf, tmp_path, rows_per_batch=4)
    assert manifest["schema"] == COMPACT_LANCE_V5_SANMA_SCHEMA_V3
    assert manifest["feature_schema"] == FEATURE_SCHEMA_SANMA_V62
    assert manifest["style_schema"] == STYLE_SCHEMA_SANMA_V3
    assert manifest["schema_version"] == 3
    storage = CompactLanceV5SanmaStorage(tmp_path)
    assert storage.schema_version == 3
    dec = storage.decode_batch(list(range(n)), as_torch=False)
    assert "prefix" not in dec
    assert dec["global_ctx"].shape == (n, 48)
    assert np.allclose(dec["global_ctx"], batch["global_ctx"], atol=1e-6)
    assert np.allclose(dec["opp_ctx"], batch["opp_ctx"], atol=1e-6)


@pytest.mark.cuda
def test_sanma_v62_cuda_decode_parity_fp32_and_compact():
    if not cuda_decode_v5_sanma_available():
        pytest.skip("CUDA/CuPy unavailable")
    for name, xml in (("kita", SAMPLE_SANMA_XML), ("kakan", SAMPLE_SANMA_KAKAN_XML)):
        dtb5 = export_xml_sanma_dtb5(
            f"sanma-v62-cuda-{name}",
            xml,
            split="dev",
            call_response_per_kyoku=64,
            discard_call_response_per_kyoku=64,
            schema_version=3,
        )
        pkt = next(iter_dtb5_packets(dtb5))
        headers, var_blobs, ev_blobs = unpack_dtb5_packet_blobs(pkt)
        for compact in (False, True):
            for sm in ("live", "prior", "zero"):
                diffs = verify_cuda_decode_v5_sanma_parity(
                    headers,
                    var_blobs,
                    ev_blobs,
                    style_prior=pkt["style_prior"],
                    style_mode=sm,
                    schema_version=3,
                    compact=compact,
                    atol=1e-3 if compact else 1e-5,
                )
                assert max(diffs.values()) <= (1e-3 if compact else 1e-5)
