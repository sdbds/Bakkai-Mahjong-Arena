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

    def packet_with_version(version):
        header = dict(meta)
        if version is None:
            del header["teacher_version"]
        else:
            header["teacher_version"] = version
        encoded = json.dumps(header).encode()
        return b"DTB5" + len(encoded).to_bytes(4, "little") + encoded + packet[end:]

    old = packet_with_version("native-reader-sanma-v1.0")
    unversioned = packet_with_version(None)
    new = packet_with_version("native-reader-sanma-v1.1")
    manifest = write_dtb5_stream_to_lance(old + unversioned, tmp_path, rows_per_batch=1)
    assert manifest["teacher_version"] == "native-reader-sanma-v1.0"
    version = CompactLanceV5SanmaStorage(tmp_path).dataset.version

    for stream in (new + unversioned, old + new):
        with pytest.raises((ValueError, OSError), match="teacher_version"):
            write_dtb5_stream_to_lance(io.BytesIO(stream), tmp_path, rows_per_batch=1)
        storage = CompactLanceV5SanmaStorage(tmp_path)
        assert storage.dataset.version == version
        assert storage.manifest == manifest

    manifest = write_dtb5_stream_to_lance(new + new, tmp_path, rows_per_batch=1)
    assert manifest["teacher_version"] == "native-reader-sanma-v1.1"
    assert len(CompactLanceV5SanmaStorage(tmp_path)) == 2 * meta["rows"]
    with pytest.raises((ValueError, OSError), match="zero rows"):
        write_dtb5_stream_to_lance(b"", tmp_path)
    assert CompactLanceV5SanmaStorage(tmp_path).manifest == manifest
