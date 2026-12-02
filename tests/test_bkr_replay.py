"""Unit and regression tests for the proprietary binary ``.bkr`` (``BKR1``) replay & sidecar format."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import bakkai_arena as ba
from bakkai_arena.bkr import (
    BKR_HEADER_BYTES,
    SIDECAR_DTYPE,
    SIDECAR_FRAME_BYTES,
    BkrReplay,
    batch_extract_bkr_sidecars,
    load_bkr,
    save_bkr,
)


def _play_arena_match(
    *,
    mode: str = "yonma",
    round_mode: str = "east",
    seed_hex: str = "000000000000002a",
    rule: str | ba.GameRule = "tenhou",
    record_pass_meta: bool = False,
    include_sidecar: bool = False,
) -> ba.ArenaGame:
    game = ba.ArenaGame(
        mode=mode,
        round_mode=round_mode,
        seed_hex=seed_hex,
        rule=rule,
        record_bkr=True,
        record_pass_meta=record_pass_meta,
        include_sidecar=include_sidecar,
    )
    step = 0
    while not game.done() and step < 4000:
        rev = game.revision
        for req in game.pending_requests():
            cands = req["candidates"]
            # Take wins when available, pass call windows to exercise CallPassMeta, else discard first tile
            chosen = next(
                (c for c in cands if c["kind"] in ("Tsumo", "Ron")),
                next((c for c in cands if c["kind"] == "Pass"), cands[0]),
            )
            game.submit(rev, req["seat"], chosen["id"], dt_ms=150)
        step += 1
    assert game.done()
    return game


def test_arena_game_live_bkr_compact_and_pass_meta_switch(tmp_path: Path) -> None:
    g_compact = _play_arena_match(
        mode="yonma",
        round_mode="south",
        seed_hex="000000000000002a",
        record_pass_meta=False,
        include_sidecar=False,
    )
    bkr_compact = g_compact.export_bkr()
    assert bkr_compact is not None
    assert not bkr_compact.has_sidecar
    assert not bkr_compact.record_pass_meta
    # Full 4-player hanchan must be ultra-compact (< 12 KB raw!)
    assert BKR_HEADER_BYTES < len(bkr_compact) < 12_000

    g_human = _play_arena_match(
        mode="yonma",
        round_mode="south",
        seed_hex="000000000000002a",
        record_pass_meta=True,
        include_sidecar=False,
    )
    bkr_human = g_human.export_bkr()
    assert bkr_human is not None
    assert bkr_human.record_pass_meta
    assert len(bkr_human) >= len(bkr_compact)

    # Save & load both raw `.bkr` and compressed `.bkr.gz`
    p_raw = tmp_path / "match.bkr"
    p_gz = tmp_path / "match.bkr.gz"
    save_bkr(p_raw, bkr_compact)
    gz_size = save_bkr(p_gz, bkr_compact)
    assert gz_size < len(bkr_compact)
    assert load_bkr(p_raw).to_bytes() == bkr_compact.to_bytes()
    assert load_bkr(p_gz).to_bytes() == bkr_compact.to_bytes()

    # SHA-256 cryptographic seal must reject any 1-bit payload corruption
    tampered = bytearray(bkr_compact.to_bytes())
    tampered[len(tampered) // 2] ^= 0x04
    with pytest.raises(ValueError, match="SHA-256"):
        BkrReplay(tampered).to_dict()


def test_bkr_optional_sidecar_alignment_and_zero_copy_bitmasks() -> None:
    assert SIDECAR_DTYPE.itemsize == SIDECAR_FRAME_BYTES == 384

    game = _play_arena_match(
        mode="yonma",
        round_mode="east",
        seed_hex="0000000000000011",
        record_pass_meta=True,
        include_sidecar=False,
    )
    compact = game.export_bkr()
    assert compact is not None and not compact.has_sidecar

    with_sc = compact.with_sidecar()
    assert with_sc.has_sidecar
    assert with_sc.sidecar_offset % 64 == 0
    assert with_sc.sidecar_frame_count > 20
    assert with_sc.without_sidecar().to_bytes() == compact.to_bytes()

    # Recomputed sidecar from compact stream must match inline zero-copy sidecar byte-for-byte!
    batch_recomputed = compact.extract_sidecar()
    batch_inline = with_sc.extract_sidecar()
    assert len(batch_recomputed) == len(batch_inline) == with_sc.sidecar_frame_count
    assert np.array_equal(batch_recomputed.records, batch_inline.records)

    # Verify Base-5 LUT range (`0..5^9` for suits, `5^9..5^9+5^7` for honors) & uint64 bitset invariants
    hb5 = batch_inline.hands_base5
    assert np.all(hb5[:, :, :3] < 1_953_125)
    assert np.all((hb5[:, :, 3] >= 1_953_125) & (hb5[:, :, 3] < 1_953_125 + 78_125))

    # Every Pon/Kan bit must be a subset of `present_masks64` (`bits 0..33`)
    pres34 = batch_inline.present_masks64 & ((1 << 34) - 1)
    assert np.all((batch_inline.pon_masks64 & ~pres34) == 0)
    assert np.all((batch_inline.kan_masks64 & ~batch_inline.pon_masks64) == 0)

    # Furiten check over entire batch is a single vectorized bitwise `&`!
    furiten_flags = (batch_inline.wait_masks64 & batch_inline.safe_masks64) != 0
    assert furiten_flags.shape == (len(batch_inline), 4)

    # Keyframe O(1) seek matches sidecar Base-5 codes
    first_rec = batch_inline.records[0]
    seeked = compact.seek(int(first_rec["kyoku_idx"]), int(first_rec["event_idx"]))
    assert np.array_equal(np.asarray(seeked["handsBase5"], dtype=np.uint32), first_rec["hands_base5"])


def test_bkr_sanma_mjai_tenhou_and_dtb4_cache_pipeline() -> None:
    # 1. Sanma (3P) match live `.bkr` + inline sidecar
    g3 = _play_arena_match(
        mode="sanma",
        round_mode="single",
        seed_hex="0000000000000009",
        rule="sanma_tenhou",
        include_sidecar=True,
    )
    bkr3 = g3.export_bkr()
    assert bkr3 is not None and bkr3.has_sidecar
    sc3 = bkr3.extract_sidecar()
    # Sanma never enables Chi (`chi_masks64 == 0`)
    assert np.all(sc3.chi_masks64 == 0)

    # 2. Tenhou XML -> BkrReplay -> MJAI validation
    h0 = ",".join(str(i) for i in range(0, 13))
    h1 = ",".join(str(i) for i in range(13, 26))
    h2 = ",".join(str(i) for i in range(26, 39))
    h3 = ",".join(str(i) for i in range(39, 52))
    xml = (
        f'<mjloggm ver="2.3">'
        f'<INIT seed="0,0,0,0,0,52" ten="250,250,250,250" oya="0" hai0="{h0}" hai1="{h1}" hai2="{h2}" hai3="{h3}"/>'
        f'<T53/><D0/><U54/><E13/><RYUUKYOKU sc="250,0,250,0,250,0,250,0" owari="250,0,250,0,250,0,250,0"/>'
        f'</mjloggm>'
    )
    bkr_from_xml = BkrReplay.from_tenhou_xml(xml)
    mjai_events = bkr_from_xml.to_mjai()
    assert ba.replay.validate_mjai(mjai_events) == len(mjai_events)

    # 3. Rayon parallel multi-game batch sidecar extraction + direct `.bkr` -> `DTB4` cache export
    g4 = _play_arena_match(mode="yonma", round_mode="single", seed_hex="0000000000000033")
    bkr4 = g4.export_bkr()
    assert bkr4 is not None

    merged = batch_extract_bkr_sidecars([bkr_from_xml, bkr4])
    assert merged.game_offsets is not None
    assert len(merged.game_offsets) == 3
    assert int(merged.game_offsets[-1]) == len(merged)

    dtb4_bytes = bkr4.export_dtb4("bkr-dtb4-smoke", split="train", per_kyoku=4)
    assert dtb4_bytes.startswith(b"DTB4")
    packets = list(ba.cache.iter_dtb4_packets(dtb4_bytes))
    assert len(packets) >= 1
