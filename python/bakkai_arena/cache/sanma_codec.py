"""Pure-NumPy / zero-copy PyTorch codec for `CompactV5-Sanma` (`DTB5`) packets.

Bit-exact companion to Rust `arena-cache::{features_v6_sanma, dtb5_sanma}`:
unpacks `HEADER_V5_SANMA` (`180B`) + `events-v3-sanma` opcodes + sparse `var_blob`
into native 27-tile / 29-face / 2-opponent tensors with zero neural model coupling.
"""

from __future__ import annotations

import json
import struct
from typing import Any, BinaryIO, Iterator

import numpy as np

from .codec import _read_exact
from .sanma_schema import (
    CAND_SANMA_DIM,
    COMPACT_V5_SANMA_PACKET_SCHEMA,
    COMPACT_V5_SANMA_PACKET_SCHEMA_V3,
    DEFAULT_WINDOW_SANMA,
    EVENT_ENCODING_SANMA_V3,
    EVENT_SANMA_DIM,
    FEATURE_SCHEMA_SANMA_V6,
    FEATURE_SCHEMA_SANMA_V62,
    FU_CLASSES,
    GLOBAL_CTX_SANMA_DIM,
    GLOBAL_CTX_SANMA_V62_DIM,
    HEADER_V5_SANMA_BYTES,
    HEADER_V5_SANMA_DTYPE,
    LABEL_SCHEMA_SANMA_V1,
    OPP_COUNT_3P,
    OPP_CTX_SANMA_DIM,
    OPP_CTX_SANMA_V62_DIM,
    OPP_HIST_DIM,
    OPP_HIST_SANMA_ACTIVE_COLS,
    OPP_HIST_SANMA_ACTIVE_DIM,
    PREFIX_SANMA_DIM,
    SANMA27_COUNT,
    SANMA27_NORTH,
    SANMA29_COUNT,
    SANMA29_TO_SANMA27,
    SEAT_COUNT_3P,
    STYLE_PRIOR_SANMA_BYTES,
    STYLE_PRIOR_SANMA_DTYPE,
    STYLE_SCHEMA_SANMA_V2,
    STYLE_SCHEMA_SANMA_V3,
    TILE_SANMA_DIM,
    WAIT_SHAPES,
    YAKU,
)

# Sanma27 dora successor (`1m(18) <-> 9m(19)` directly)
_DORA_NEXT_27 = np.array(
    [
        1, 2, 3, 4, 5, 6, 7, 8, 0,         # 1p..9p
        10, 11, 12, 13, 14, 15, 16, 17, 9, # 1s..9s
        19, 18,                             # 1m <-> 9m
        21, 22, 23, 20,                     # E->S->W->N->E
        25, 26, 24,                         # P->F->C->P
    ],
    dtype=np.uint8,
)
_FACE29_TO_TYPE27 = np.array(SANMA29_TO_SANMA27, dtype=np.uint8)
_SCORE_COLS = (15, 16, 17, 21, 22, 23, 24, 25, 26)
_SUIT_BUCKET_27 = np.array([0] * 9 + [1] * 9 + [2, 2] + [3] * 7, dtype=np.uint8)


def _near_27(t: int, d: int) -> int | None:
    if t >= 18:
        return None
    suit = t // 9
    rank = (t % 9) + d
    if 0 <= rank < 9:
        return suit * 9 + rank
    return None


def unpack_opp_hist_sanma_32(packed: np.ndarray) -> np.ndarray:
    """Expand `[..., 2, 32]` fp16 raw Sanma V2 style cols -> `[..., 2, 32]` fp32."""
    p = np.asarray(packed, dtype=np.float32)
    if p.shape[-1] != OPP_HIST_DIM:
        raise ValueError(f"expected trailing opp_hist dim {OPP_HIST_DIM}, got {p.shape}")
    return np.ascontiguousarray(p, dtype=np.float32)


def unpack_opp_hist_sanma_25(packed: np.ndarray) -> np.ndarray:
    """Compatibility helper; dispatches `[..., 32]` raw32 directly or rejects stale 25-col payloads."""
    p = np.asarray(packed, dtype=np.float32)
    if p.shape[-1] == OPP_HIST_DIM:
        return unpack_opp_hist_sanma_32(p)
    raise ValueError(
        f"Sanma V2 requires 32 packed opp_hist columns ({STYLE_SCHEMA_SANMA_V2}), got shape {p.shape}"
    )


_MAX_DTB5_META_BYTES = 64 << 20
_MAX_DTB5_BLOB_BYTES = 1 << 30
_MAX_DTB5_ROWS = 1 << 20


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _seat_draws_left_sanma(live_wall: int, actor_rel: int, seat: int) -> int:
    next_draw = (actor_rel % 3 + 1) % 3
    offset = (seat % 3 + 3 - next_draw) % 3
    return ((live_wall - 1 - offset) // 3 + 1) if live_wall > offset else 0


def _validate_dtb5_meta(meta: Any) -> tuple[int, int, int]:
    if not isinstance(meta, dict):
        raise ValueError("DTB5 packet metadata must be a JSON object")
    pkt_schema = meta.get("packet_schema")
    feat_schema = meta.get("feature_schema")
    is_v2 = pkt_schema == COMPACT_V5_SANMA_PACKET_SCHEMA and feat_schema == FEATURE_SCHEMA_SANMA_V6
    is_v3 = pkt_schema == COMPACT_V5_SANMA_PACKET_SCHEMA_V3 and feat_schema == FEATURE_SCHEMA_SANMA_V62
    if (
        not (is_v2 or is_v3)
        or meta.get("event_encoding") != EVENT_ENCODING_SANMA_V3
        or meta.get("label_schema") != LABEL_SCHEMA_SANMA_V1
        or meta.get("mode") != "sanma"
        or meta.get("split") not in ("train", "dev", "calibration", "test")
        or not _is_strict_int(meta.get("window"))
        or not 1 <= meta["window"] <= 4096
    ):
        raise ValueError("unsupported compact v5 Sanma packet identity")
    tv = meta.get("teacher_version")
    if tv is not None and (not isinstance(tv, str) or not tv):
        raise ValueError("invalid teacher_version in compact v5 Sanma packet")
    expected_dims = (
        ("tile_count", SANMA27_COUNT),
        ("face_count", SANMA29_COUNT),
        ("opp_count", OPP_COUNT_3P),
        ("header_bytes", HEADER_V5_SANMA_BYTES),
        ("style_prior_bytes", STYLE_PRIOR_SANMA_BYTES),
        ("opp_hist_active_dim", OPP_HIST_SANMA_ACTIVE_DIM),
    )
    for key, expected in expected_dims:
        if key in meta and (not _is_strict_int(meta[key]) or meta[key] != expected):
            raise ValueError(f"invalid {key} in compact v5 Sanma packet: {meta[key]!r}")
    expected_style = STYLE_SCHEMA_SANMA_V3 if is_v3 else STYLE_SCHEMA_SANMA_V2
    if "style_schema" in meta and meta["style_schema"] != expected_style:
        raise ValueError(f"unsupported style_schema in compact v5 Sanma packet: {meta['style_schema']!r}")
    axes = meta.get("reader_axes")
    if (
        not isinstance(axes, dict)
        or set(axes.keys()) != {"yaku", "shape", "fu"}
        or axes.get("yaku") != list(YAKU)
        or axes.get("shape") != list(WAIT_SHAPES)
        or axes.get("fu") != list(FU_CLASSES)
    ):
        raise ValueError("compact v5 Sanma packet has mismatched reader_axes")
    n = meta.get("rows")
    var_len = meta.get("var_bytes")
    ev_len = meta.get("ev_bytes")
    if (
        not _is_strict_int(n)
        or not 0 <= n <= _MAX_DTB5_ROWS
        or not _is_strict_int(var_len)
        or not 0 <= var_len <= _MAX_DTB5_BLOB_BYTES
        or not _is_strict_int(ev_len)
        or not 0 <= ev_len <= _MAX_DTB5_BLOB_BYTES
    ):
        raise ValueError("invalid compact v5 Sanma packet row/byte dimensions")
    for list_key in ("decision_ids", "groups", "cheap_eligible", "ron_eligible"):
        vals = meta.get(list_key)
        if not isinstance(vals, list) or len(vals) != n:
            raise ValueError(f"invalid {list_key} length in compact v5 Sanma packet")
    return n, var_len, ev_len


def _validate_dtb5_payload(
    headers: np.ndarray,
    style_prior: np.ndarray,
    var_offs: np.ndarray,
    ev_offs: np.ndarray,
    var_data: bytes,
    ev_data: bytes,
    var_len: int,
    ev_len: int,
) -> None:
    if len(var_data) != var_len:
        raise ValueError(f"truncated DTB5 var_data: expected {var_len} bytes, got {len(var_data)}")
    if len(ev_data) != ev_len:
        raise ValueError(f"truncated DTB5 ev_data: expected {ev_len} bytes, got {len(ev_data)}")
    if int(var_offs[0]) != 0 or int(var_offs[-1]) != var_len or bool((var_offs[1:] < var_offs[:-1]).any()):
        raise ValueError("invalid var_offs in compact v5 Sanma packet")
    if int(ev_offs[0]) != 0 or int(ev_offs[-1]) != ev_len or bool((ev_offs[1:] < ev_offs[:-1]).any()):
        raise ValueError("invalid ev_offs in compact v5 Sanma packet")
    if len(headers) > 0:
        inv_p = headers["inverse_probability"]
        if not bool(np.isfinite(inv_p).all()) or bool((inv_p < 1.0).any()):
            raise ValueError("invalid inverse_probability in compact v5 Sanma packet")
        if not bool(np.isfinite(style_prior["opp_hist_packed"]).all()):
            raise ValueError("nonfinite style_prior in compact v5 Sanma packet")


def _read_exact_or_raise(stream: BinaryIO, nbytes: int, label: str) -> bytes:
    data = _read_exact(stream, nbytes)
    if len(data) != nbytes:
        raise ValueError(f"truncated DTB5 {label}: expected {nbytes} bytes, got {len(data)}")
    return data


def iter_dtb5_packets(stream_or_bytes: bytes | bytearray | memoryview | BinaryIO | Iterator[bytes]) -> Iterator[dict[str, Any]]:
    """Yield decoded raw `DTB5` (`CompactV5-Sanma`) packets from bytes, a binary stream, or an iterable of DTB5 buffers."""
    if not isinstance(stream_or_bytes, (bytes, bytearray, memoryview)) and not hasattr(stream_or_bytes, "read"):
        for chunk in stream_or_bytes:
            if chunk:
                yield from iter_dtb5_packets(chunk)
        return
    if isinstance(stream_or_bytes, (bytes, bytearray, memoryview)):
        mv = memoryview(stream_or_bytes).cast("B")
        pos = 0
        total = len(mv)

        def _take(nbytes: int, label: str) -> memoryview:
            nonlocal pos
            end = pos + nbytes
            if nbytes < 0 or end > total:
                raise ValueError(f"truncated DTB5 {label} at offset {pos}: need {nbytes} bytes, {total - pos} remain")
            sl = mv[pos:end]
            pos = end
            return sl

        while pos < total:
            magic = bytes(_take(4, "magic"))
            if magic != b"DTB5":
                raise ValueError(f"expected DTB5 magic at offset {pos - 4}, got {magic!r}")
            meta_len = struct.unpack("<I", _take(4, "header length"))[0]
            if not 2 <= meta_len <= _MAX_DTB5_META_BYTES:
                raise ValueError(f"invalid DTB5 metadata length: {meta_len}")
            meta = json.loads(bytes(_take(meta_len, "metadata")).decode("utf-8"))
            n, var_len, ev_len = _validate_dtb5_meta(meta)
            headers = np.frombuffer(_take(n * HEADER_V5_SANMA_BYTES, "headers"), dtype=HEADER_V5_SANMA_DTYPE, count=n).copy()
            style_prior = np.frombuffer(
                _take(n * STYLE_PRIOR_SANMA_BYTES, "style_prior"), dtype=STYLE_PRIOR_SANMA_DTYPE, count=n
            ).copy()
            var_offs = np.frombuffer(_take((n + 1) * 4, "var_offs"), dtype="<u4", count=n + 1).copy()
            ev_offs = np.frombuffer(_take((n + 1) * 4, "ev_offs"), dtype="<u4", count=n + 1).copy()
            var_data = bytes(_take(var_len, "var_data"))
            ev_data = bytes(_take(ev_len, "ev_data"))
            _validate_dtb5_payload(headers, style_prior, var_offs, ev_offs, var_data, ev_data, var_len, ev_len)
            yield {
                "meta": meta,
                "headers": headers,
                "style_prior": style_prior,
                "var_offs": var_offs,
                "ev_offs": ev_offs,
                "var_data": var_data,
                "ev_data": ev_data,
            }
        return

    while True:
        magic = _read_exact(stream_or_bytes, 4)
        if not magic:
            break
        if len(magic) != 4:
            raise ValueError(f"truncated DTB5 magic: expected 4 bytes, got {len(magic)}")
        if magic != b"DTB5":
            raise ValueError(f"expected DTB5 magic, got {magic!r}")
        meta_len = struct.unpack("<I", _read_exact_or_raise(stream_or_bytes, 4, "header length"))[0]
        if not 2 <= meta_len <= _MAX_DTB5_META_BYTES:
            raise ValueError(f"invalid DTB5 metadata length: {meta_len}")
        meta = json.loads(_read_exact_or_raise(stream_or_bytes, meta_len, "metadata").decode("utf-8"))
        n, var_len, ev_len = _validate_dtb5_meta(meta)
        headers = np.frombuffer(
            _read_exact_or_raise(stream_or_bytes, n * HEADER_V5_SANMA_BYTES, "headers"),
            dtype=HEADER_V5_SANMA_DTYPE,
            count=n,
        ).copy()
        style_prior = np.frombuffer(
            _read_exact_or_raise(stream_or_bytes, n * STYLE_PRIOR_SANMA_BYTES, "style_prior"),
            dtype=STYLE_PRIOR_SANMA_DTYPE,
            count=n,
        ).copy()
        var_offs = np.frombuffer(
            _read_exact_or_raise(stream_or_bytes, (n + 1) * 4, "var_offs"),
            dtype="<u4",
            count=n + 1,
        ).copy()
        ev_offs = np.frombuffer(
            _read_exact_or_raise(stream_or_bytes, (n + 1) * 4, "ev_offs"),
            dtype="<u4",
            count=n + 1,
        ).copy()
        var_data = _read_exact_or_raise(stream_or_bytes, var_len, "var_data")
        ev_data = _read_exact_or_raise(stream_or_bytes, ev_len, "ev_data")
        _validate_dtb5_payload(headers, style_prior, var_offs, ev_offs, var_data, ev_data, var_len, ev_len)
        yield {
            "meta": meta,
            "headers": headers,
            "style_prior": style_prior,
            "var_offs": var_offs,
            "ev_offs": ev_offs,
            "var_data": var_data,
            "ev_data": ev_data,
        }


def unpack_dtb5_packet_blobs(pkt: dict[str, Any]) -> tuple[np.ndarray, list[bytes], list[bytes]]:
    headers = pkt["headers"]
    vo = pkt["var_offs"]
    eo = pkt["ev_offs"]
    vd = pkt["var_data"]
    ed = pkt["ev_data"]
    n = len(headers)
    var_blobs = [vd[int(vo[i]) : int(vo[i + 1])] for i in range(n)]
    ev_blobs = [ed[int(eo[i]) : int(eo[i + 1])] for i in range(n)]
    return headers, var_blobs, ev_blobs


def _decode_event_stream(ev_bytes: bytes) -> list[tuple[Any, ...]]:
    out: list[tuple[Any, ...]] = []
    i = 0
    n = len(ev_bytes)
    while i < n:
        b0 = ev_bytes[i]
        i += 1
        if b0 < 0x14:
            actor = b0 & 3
            if not (0 <= actor < 3):
                raise ValueError(f"Sanma event actor out of range: {actor}")
            if b0 < 0x04:
                out.append(("draw", actor))
            elif b0 < 0x08:
                out.append(("rdecl", actor))
            elif b0 < 0x0C:
                out.append(("rest", actor))
            elif b0 < 0x10:
                out.append(("kita", actor))
            else:
                out.append(("kitadecl", actor))
        elif 0x14 <= b0 < 0x40:
            raise ValueError(f"reserved Sanma event opcode 0x{b0:02x}")
        elif 0x40 <= b0 < 0x80:
            f29 = b0 & 0x3F
            if f29 >= SANMA29_COUNT:
                raise ValueError(f"Sanma dora face29 out of range: {f29}")
            out.append(("dora", f29))
        elif 0x80 <= b0 < 0xC0:
            if i >= n:
                raise ValueError("truncated Sanma discard event")
            f29 = ev_bytes[i]
            i += 1
            if f29 >= SANMA29_COUNT:
                raise ValueError(f"Sanma discard face29 out of range: {f29}")
            actor = (b0 >> 3) & 3
            origin = (b0 >> 1) & 3
            if not (0 <= actor < 3):
                raise ValueError(f"Sanma discard actor out of range: {actor}")
            if not (0 <= origin < 3):
                raise ValueError(f"Sanma discard origin out of range: {origin}")
            rdecl = bool(b0 & 1)
            out.append(("disc", actor, f29, origin, rdecl))
        else:
            if i >= n:
                raise ValueError("truncated Sanma meld event header")
            b1 = ev_bytes[i]
            i += 1
            actor = (b0 >> 4) & 3
            is_kan = bool((b0 >> 3) & 1)
            mk = b0 & 7
            if not (0 <= actor < 3):
                raise ValueError(f"Sanma meld actor out of range: {actor}")
            if not (0 <= mk < 4):
                raise ValueError(f"Sanma meld kind out of range: {mk}")
            src_raw = (b1 >> 4) & 0xF
            src = None if src_raw >= 3 else src_raw
            nt = b1 & 0xF
            if i + nt > n:
                raise ValueError("truncated Sanma meld event payload")
            tiles = tuple(ev_bytes[i : i + nt])
            if not all(0 <= f < SANMA29_COUNT for f in tiles):
                raise ValueError(f"Sanma meld tile face29 out of range: {tiles}")
            i += nt
            out.append(("kandecl" if is_kan else "meld", actor, mk, src, tiles))
    return out


class CompactV5SanmaCodec:
    """Reference pure-NumPy (and optional PyTorch) decoder for `CompactV5-Sanma` rows."""

    def decode(
        self,
        headers: np.ndarray,
        var_blobs: list[bytes],
        ev_blobs: list[bytes],
        *,
        style_prior: np.ndarray | None = None,
        style_mode: str = "live",
        window: int = DEFAULT_WINDOW_SANMA,
        schema_version: int | None = None,
        as_torch: bool = False,
    ) -> dict[str, Any]:
        win = DEFAULT_WINDOW_SANMA if window is None else int(window)
        if win < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        n = len(headers)
        if len(var_blobs) != n or len(ev_blobs) != n:
            raise ValueError(
                f"Sanma batch length mismatch: headers={n}, var_blobs={len(var_blobs)}, ev_blobs={len(ev_blobs)}"
            )
        if style_prior is not None and len(style_prior) != n:
            raise ValueError(f"Sanma style_prior length mismatch: expected {n}, got {len(style_prior)}")

        if schema_version is None:
            if n > 0:
                v62_flags = (headers["pad"][:, 6] & 0x08) != 0
                v62 = bool(v62_flags[0])
                if bool((v62_flags != v62).any()):
                    raise ValueError("mixed V6.1 and V6.2 rows in single Sanma decode batch")
            else:
                v62 = False
        else:
            v62 = int(schema_version) >= 3
            if v62 and n > 0:
                if not bool(((headers["pad"][:, 6] & 0x0C) == 0x0C).all()):
                    raise ValueError("schema_version=3 requested on headers missing V6.2 score/schema bits")

        g_dim = GLOBAL_CTX_SANMA_V62_DIM if v62 else GLOBAL_CTX_SANMA_DIM
        oc_dim = OPP_CTX_SANMA_V62_DIM if v62 else OPP_CTX_SANMA_DIM
        parsed_evs = [_decode_event_stream(b) for b in ev_blobs]
        max_l = max((min(len(e), win) for e in parsed_evs), default=1)
        max_l = max(1, max_l)

        # First pass over var_blobs for max candidate width
        max_k = 1
        for vb in var_blobs:
            if vb:
                max_k = max(max_k, vb[0])

        tiles = np.zeros((n, OPP_COUNT_3P, SANMA27_COUNT, TILE_SANMA_DIM), dtype=np.float32)
        global_ctx = np.zeros((n, g_dim), dtype=np.float32)
        opp_ctx = np.zeros((n, OPP_COUNT_3P, oc_dim), dtype=np.float32)
        events = np.zeros((n, max_l, EVENT_SANMA_DIM), dtype=np.float32)
        event_valid = np.zeros((n, max_l), dtype=np.float32)
        prefix = None if v62 else np.zeros((n, PREFIX_SANMA_DIM), dtype=np.float32)
        candidates = np.zeros((n, max_k, CAND_SANMA_DIM), dtype=np.float32)
        cand_valid = np.zeros((n, max_k), dtype=np.bool_)
        opp_hist = np.zeros((n, OPP_COUNT_3P, OPP_HIST_DIM), dtype=np.float32)

        # Labels
        count_target = np.zeros((n, OPP_COUNT_3P, SANMA27_COUNT), dtype=np.int64)
        count_support = np.zeros((n, OPP_COUNT_3P, SANMA27_COUNT, 5), dtype=np.bool_)
        wait_target = np.zeros((n, OPP_COUNT_3P, SANMA27_COUNT), dtype=np.float32)
        tenpai_target = np.zeros((n, OPP_COUNT_3P), dtype=np.float32)
        shanten_target = np.zeros((n, OPP_COUNT_3P), dtype=np.int64)
        shanten_valid = np.zeros((n, OPP_COUNT_3P), dtype=np.bool_)
        ron_target = np.zeros((n, max_k, OPP_COUNT_3P), dtype=np.float32)
        ron_valid = np.zeros((n, max_k, OPP_COUNT_3P), dtype=np.bool_)
        shape_target = np.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 7), dtype=np.float32)
        shape_valid = np.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 7), dtype=np.bool_)
        base_win_target = np.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=np.float32)
        base_win_valid = np.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=np.bool_)
        yaku_target = np.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2, 35), dtype=np.float32)
        yaku_valid = np.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2, 35), dtype=np.bool_)
        han_target = np.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=np.int64)
        han_valid = np.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=np.bool_)
        fu_target = np.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=np.int64)
        fu_valid = np.zeros((n, OPP_COUNT_3P, SANMA29_COUNT, 2), dtype=np.bool_)
        inv_prob = np.zeros((n,), dtype=np.float32)

        for row_i in range(n):
            hdr = headers[row_i]
            flags = int(hdr["flags"])
            rinfo = int(hdr["round_info"])
            sflags = int(hdr["self_flags"])

            hist_incomplete = bool(flags & 1)
            ron_present = bool((flags >> 1) & 1)
            unk_red = [bool((flags >> 2) & 1), bool((flags >> 3) & 1)]
            domain_alt = bool((flags >> 4) & 1)
            rule_tsumo_zon = bool((flags >> 5) & 1)
            phase = (flags >> 6) & 3

            rw = rinfo & 3
            kyoku_0 = (rinfo >> 2) & 3
            dealer = (rinfo >> 4) & 3
            live_wall = (rinfo >> 6) & 0x3F
            under_40k = bool((rinfo >> 12) & 1)
            self_rank = (rinfo >> 13) & 3
            rule_honba_200 = bool((rinfo >> 15) & 1)
            if rw >= 3:
                raise ValueError(f"Sanma round_wind out of range: {rw}")
            if kyoku_0 >= 3:
                raise ValueError(f"Sanma kyoku out of range: {kyoku_0}")
            if dealer >= 3:
                raise ValueError(f"Sanma dealer out of range: {dealer}")
            if self_rank >= 3:
                raise ValueError(f"Sanma self_rank out of range: {self_rank}")

            honba = int(hdr["honba"])
            sticks = int(hdr["riichi_sticks"])
            pot_bonus_norm = float(hdr["pot_bonus_norm"])
            own_r5 = [bool(sflags & 1), bool((sflags >> 1) & 1)]
            self_riichi = (sflags >> 2) & 3
            if self_riichi >= 3:
                raise ValueError(f"Sanma self_riichi out of range: {self_riichi}")
            self_is_open = bool((sflags >> 4) & 1)
            rule_kita_ron = bool((sflags >> 5) & 1)
            is_kita_win = bool((sflags >> 6) & 1)
            is_kan_win = bool((sflags >> 7) & 1)
            inv_prob[row_i] = float(hdr["inverse_probability"])

            # Unpack own_hand counts [27] from 11 bytes (27*3 bits LE)
            oh_bytes = hdr["own_hand_packed"]
            own_cnt = np.zeros(SANMA27_COUNT, dtype=np.int32)
            bp = 0
            for t in range(SANMA27_COUNT):
                v = 0
                for b in range(3):
                    if (int(oh_bytes[bp >> 3]) >> (bp & 7)) & 1:
                        v |= 1 << b
                    bp += 1
                if v > 4:
                    raise ValueError(f"Sanma own_hand count out of range at tile {t}: {v}")
                own_cnt[t] = v

            # Style history
            if style_mode == "zero":
                pass
            elif style_mode == "prior":
                if style_prior is None:
                    raise ValueError("style_mode='prior' requires style_prior")
                opp_hist[row_i] = unpack_opp_hist_sanma_32(style_prior[row_i]["opp_hist_packed"])
            elif style_mode == "live":
                opp_hist[row_i] = unpack_opp_hist_sanma_32(hdr["opp_hist_packed"])
            else:
                raise ValueError(f"unsupported Sanma style_mode: {style_mode!r}")

            # Replay events to reconstruct exact public tile facts & event features
            evs = parsed_evs[row_i]
            disc_cnt = [0, 0, 0]
            global_disc = 0
            river_cnt = np.zeros((3, SANMA27_COUNT), dtype=np.int32)
            hand_cut = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            draw_cut = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            earliest_p = np.full((3, SANMA27_COUNT), -1, dtype=np.int32)
            latest_p = np.full((3, SANMA27_COUNT), -1, dtype=np.int32)
            earliest_g = np.full((3, SANMA27_COUNT), -1, dtype=np.int32)
            latest_g = np.full((3, SANMA27_COUNT), -1, dtype=np.int32)
            after_own_r = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            passed_after_r = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            since_last = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            passed_hchg = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            passed_pre_r = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            before_fm = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            after_fm = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            after_lm = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            before_fk = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            after_fk = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            after_lk = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            post_k_hc = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)

            riichi_at = [-1, -1, -1]
            riichi_tile = [-1, -1, -1]
            riichi_tsumo = [False, False, False]
            last_hand = [-1, -1, -1]
            last_meld_d = [-1, -1, -1]
            streak = [0, 0, 0]
            recent_tsumo: list[list[bool]] = [[], [], []]
            first_meld_g = [0, 0, 0]
            last_meld_g = [0, 0, 0]
            disc_since_m = [0, 0, 0]
            has_meld = [False, False, False]
            first_kita_g = [0, 0, 0]
            last_kita_g = [0, 0, 0]
            disc_since_k = [0, 0, 0]
            has_kita = [False, False, False]
            post_kita_pend = [False, False, False]
            open_meld_pend_disc = [False, False, False]
            pending_pon_kuikae = [-1, -1, -1]
            pending_kita_actor = -1

            dora_ind = np.zeros(SANMA27_COUNT, dtype=np.int32)
            dora_cnt = np.zeros(SANMA27_COUNT, dtype=np.int32)
            n_dora_ind = 0
            ind_red5 = [False, False]

            melded_total = np.zeros((3, SANMA27_COUNT), dtype=np.int32)
            melded_kind = np.zeros((3, 4, SANMA27_COUNT), dtype=np.int32)
            vis_melds_tbl = np.zeros(SANMA27_COUNT, dtype=np.int32)
            called_in_meld = np.zeros((3, SANMA27_COUNT), dtype=np.int32)
            consumed_in_meld = np.zeros((3, SANMA27_COUNT), dtype=np.int32)
            meld_suits = np.zeros((3, 4), dtype=np.int32)
            meld_cnts = [0, 0, 0]
            open_melds = [0, 0, 0]
            meld_red5 = [[False, False], [False, False], [False, False]]
            meld_honours = [False, False, False]
            kuikae_blk = np.zeros((3, SANMA27_COUNT), dtype=np.bool_)
            kita_cnt = [0, 0, 0]
            pending_kita_cnt = 0

            river_red5 = [[False, False], [False, False], [False, False]]
            river_red5_hand = [[False, False], [False, False], [False, False]]
            unclaimed_river_red5 = [[False, False], [False, False], [False, False]]
            last_disc_info: tuple[int, int, int] | None = None
            unclaimed_river_cnt = np.zeros(SANMA27_COUNT, dtype=np.int32)
            committed_meld_faces: list[list[tuple[int, tuple[int, ...]]]] = [[], [], []]
            pend_kan_info: tuple[int, int, tuple[int, ...]] | None = None
            total_ev = len(evs)
            keep_from = max(0, total_ev - win)
            meld_cnt_prefix = [0, 0, 0]
            pref = None if prefix is None else prefix[row_i]
            last_turn_ev_idx: int | None = None
            for scan_i in range(total_ev - 1, -1, -1):
                if evs[scan_i][0] not in ("dora", "rdecl", "rest"):
                    last_turn_ev_idx = scan_i
                    break

            for e_i, ev in enumerate(evs):
                in_prefix = e_i < keep_from
                out_i = e_i - keep_from
                if not in_prefix and out_i < max_l:
                    event_valid[row_i, out_i] = 1.0
                    erow: np.ndarray | None = events[row_i, out_i]
                else:
                    erow = None
                et = ev[0]
                if et == "draw":
                    s = ev[1]
                    if erow is not None:
                        erow[s] = 1.0
                        erow[3] = 1.0
                elif et == "disc":
                    s, f29, origin, rdecl = ev[1], ev[2], ev[3], ev[4]
                    t = int(_FACE29_TO_TYPE27[f29])
                    if erow is not None:
                        erow[s] = 1.0
                        erow[4] = 1.0
                        erow[10 + f29] = 1.0
                        erow[39 + origin] = 1.0
                        if rdecl:
                            erow[79] = 1.0
                    if post_kita_pend[s]:
                        if erow is not None:
                            erow[83] = 1.0
                        post_kita_pend[s] = False
                        if origin == 0:
                            post_k_hc[s, t] = True

                    pt = disc_cnt[s]
                    disc_cnt[s] += 1
                    global_disc += 1
                    gt = global_disc
                    river_cnt[s, t] += 1
                    unclaimed_river_cnt[t] += 1
                    last_disc_info = (s, f29, t)
                    if rdecl and riichi_at[s] < 0:
                        passed_pre_r[s, :] = passed_hchg[s, :]
                    if origin == 0:
                        hand_cut[s, t] = True
                        last_hand[s] = t
                        streak[s] = 0
                        passed_hchg[s, :] = False
                    elif origin == 1:
                        draw_cut[s, t] = True
                        streak[s] += 1
                    else:
                        streak[s] = 0
                        passed_hchg[s, :] = False
                    if open_meld_pend_disc[s]:
                        last_meld_d[s] = t
                        open_meld_pend_disc[s] = False
                    pending_pon_kuikae[s] = -1
                    if earliest_p[s, t] < 0:
                        earliest_p[s, t] = pt
                    latest_p[s, t] = pt
                    if earliest_g[s, t] < 0:
                        earliest_g[s, t] = gt
                    latest_g[s, t] = gt
                    if riichi_at[s] < 0:
                        recent_tsumo[s].append(origin == 1)
                        if len(recent_tsumo[s]) > 6:
                            recent_tsumo[s].pop(0)
                    else:
                        after_own_r[s, t] = True
                    if rdecl and riichi_at[s] < 0:
                        riichi_at[s] = pt
                        riichi_tile[s] = t
                        riichi_tsumo[s] = origin == 1
                    if has_meld[s]:
                        after_fm[s, t] = True
                        after_lm[s, t] = True
                        disc_since_m[s] += 1
                    else:
                        before_fm[s, t] = True
                    if has_kita[s]:
                        after_fk[s, t] = True
                        after_lk[s, t] = True
                        disc_since_k[s] += 1
                    else:
                        before_fk[s, t] = True
                    if f29 in (27, 28):
                        su = 0 if f29 == 27 else 1
                        river_red5[s][su] = True
                        unclaimed_river_red5[s][su] = True
                        if origin == 0:
                            river_red5_hand[s][su] = True
                    since_last[s, :] = False
                    is_unpassed_call_trigger = phase == 2 and last_turn_ev_idx == e_i
                    if not is_unpassed_call_trigger:
                        for o in range(3):
                            if o == s:
                                continue
                            since_last[o, t] = True
                            passed_hchg[o, t] = True
                            if riichi_at[o] >= 0:
                                passed_after_r[o, t] = True
                    if in_prefix and pref is not None:
                        base = s * 98
                        pref[base + f29] += 0.25
                        if origin == 0:
                            pref[base + 29 + f29] += 0.25
                        pref[base + 95] += 1.0 / 20.0
                elif et in ("meld", "kandecl"):
                    s, mk, src, mtiles = ev[1], ev[2], ev[3], ev[4]
                    is_kd = et == "kandecl"
                    if erow is not None:
                        erow[s] = 1.0
                        erow[5] = 1.0
                        pf = None
                        if mk == 2 and mtiles:
                            pf = mtiles[-1]
                        elif mk in (0, 1) and mtiles:
                            pf = mtiles[0]
                        if pf is not None:
                            erow[10 + pf] = 1.0
                            if pf in (27, 28):
                                erow[81] = 1.0
                        if src is not None:
                            erow[42 + src] = 1.0
                            erow[74] = 1.0
                        has_r = False
                        for f29 in mtiles:
                            erow[45 + f29] += 0.25
                            if f29 in (27, 28):
                                has_r = True
                        erow[75 + mk] = 1.0
                        if is_kd:
                            erow[80] = 1.0
                        if has_r:
                            erow[82] = 1.0

                    if not is_kd:
                        if not has_meld[s]:
                            has_meld[s] = True
                            first_meld_g[s] = max(global_disc, 1)
                        last_meld_g[s] = max(global_disc, 1)
                        disc_since_m[s] = 0
                        after_lm[s, :] = False
                        passed_hchg[s, :] = False
                        if mk in (0, 1):
                            # Claimed last discard
                            if last_disc_info is not None:
                                ds, df29, dt = last_disc_info
                                unclaimed_river_cnt[dt] = max(0, unclaimed_river_cnt[dt] - 1)
                                if df29 in (27, 28):
                                    unclaimed_river_red5[ds][0 if df29 == 27 else 1] = False
                        if mk in (0, 1, 2):
                            open_meld_pend_disc[s] = True
                        if mk == 0 and mtiles:
                            pending_pon_kuikae[s] = int(_FACE29_TO_TYPE27[mtiles[0]])
                        else:
                            pending_pon_kuikae[s] = -1
                        if mk == 2:
                            if mtiles:
                                added_t = int(_FACE29_TO_TYPE27[mtiles[-1]])
                                for o in range(3):
                                    if o != s:
                                        since_last[o, added_t] = True
                                        passed_hchg[o, added_t] = True
                                        if riichi_at[o] >= 0:
                                            passed_after_r[o, added_t] = True
                                # Upgrade existing Pon into AddedKan
                                bt = int(_FACE29_TO_TYPE27[mtiles[0]])
                                for mi in range(len(committed_meld_faces[s])):
                                    if committed_meld_faces[s][mi][0] == 0 and int(_FACE29_TO_TYPE27[committed_meld_faces[s][mi][1][0]]) == bt:
                                        committed_meld_faces[s][mi] = (2, mtiles)
                                        break
                        else:
                            committed_meld_faces[s].append((mk, mtiles))
                            meld_cnts[s] += 1
                            if mk != 3:
                                open_melds[s] += 1
                        if in_prefix and pref is not None:
                            base = s * 98
                            for f29 in mtiles:
                                pref[base + 58 + f29] += 0.25
                            pref[base + 87 + mk] += 0.25
                            pref[base + 96] += 0.25
                            if mk != 2:
                                meld_cnt_prefix[s] += 1
                    elif e_i == last_turn_ev_idx:
                        pend_kan_info = (s, mk, mtiles)
                elif et == "kita":
                    s = ev[1]
                    if erow is not None:
                        erow[s] = 1.0
                        erow[6] = 1.0
                        erow[10 + SANMA27_NORTH] = 1.0
                    kita_cnt[s] += 1
                    if not has_kita[s]:
                        has_kita[s] = True
                        first_kita_g[s] = max(global_disc, 1)
                    last_kita_g[s] = max(global_disc, 1)
                    disc_since_k[s] = 0
                    after_lk[s, :] = False
                    post_kita_pend[s] = True
                    if v62:
                        passed_hchg[s, :] = False
                        if rule_kita_ron:
                            for o in range(3):
                                if o == s:
                                    continue
                                since_last[o, SANMA27_NORTH] = True
                                passed_hchg[o, SANMA27_NORTH] = True
                                if riichi_at[o] >= 0:
                                    passed_after_r[o, SANMA27_NORTH] = True
                    if in_prefix and pref is not None:
                        pref[s * 98 + 91] += 0.25
                elif et == "kitadecl":
                    s = ev[1]
                    if erow is not None:
                        erow[s] = 1.0
                        erow[6] = 1.0
                        erow[10 + SANMA27_NORTH] = 1.0
                        erow[80] = 1.0
                    if phase == 2 and e_i == last_turn_ev_idx:
                        pending_kita_cnt = 1
                        pending_kita_actor = s
                elif et == "rdecl":
                    s = ev[1]
                    if erow is not None:
                        erow[s] = 1.0
                        erow[7] = 1.0
                    if in_prefix and pref is not None:
                        base = s * 98
                        pref[base + 92] = 0.0
                        pref[base + 93] = 1.0
                        pref[base + 94] = 0.0
                elif et == "rest":
                    s = ev[1]
                    if erow is not None:
                        erow[s] = 1.0
                        erow[8] = 1.0
                    if in_prefix and pref is not None:
                        base = s * 98
                        pref[base + 92] = 0.0
                        pref[base + 93] = 0.0
                        pref[base + 94] = 1.0
                elif et == "dora":
                    f29 = ev[1]
                    if erow is not None:
                        erow[9] = 1.0
                        erow[10 + f29] = 1.0
                    t = int(_FACE29_TO_TYPE27[f29])
                    dora_ind[t] += 1
                    dora_cnt[int(_DORA_NEXT_27[t])] += 1
                    n_dora_ind += 1
                    if f29 in (27, 28):
                        ind_red5[0 if f29 == 27 else 1] = True
                    if in_prefix and pref is not None:
                        pref[294 + f29] += 0.25

            if keep_from > 0 and pref is not None:
                for s in range(SEAT_COUNT_3P):
                    base = s * 98
                    if pref[base + 93] == 0.0 and pref[base + 94] == 0.0:
                        pref[base + 92] = 1.0
                    cslots_kf = max(1, 13 - 3 * meld_cnt_prefix[s])
                    pref[base + 97] = cslots_kf / 13.0
                pref[323] = min(keep_from / 160.0, 2.0)

            # Summarize committed melds
            meld_vis_dora = [0, 0, 0]
            for s in range(3):
                m_list = committed_meld_faces[s]
                for mi, (mk, mtiles) in enumerate(m_list):
                    pf = mtiles[-1] if mk == 2 else (mtiles[0] if mk in (0, 1) else None)
                    marked = False
                    for f29 in mtiles:
                        t = int(_FACE29_TO_TYPE27[f29])
                        melded_total[s, t] += 1
                        melded_kind[s, mk, t] += 1
                        vis_melds_tbl[t] += 1
                        meld_suits[s, int(_SUIT_BUCKET_27[t])] += 1
                        if t >= 20:
                            meld_honours[s] = True
                        meld_vis_dora[s] += int(dora_cnt[t])
                        if f29 in (27, 28):
                            meld_red5[s][0 if f29 == 27 else 1] = True
                            meld_vis_dora[s] += 1
                        if not marked and f29 == pf:
                            called_in_meld[s, t] += 1
                            marked = True
                        else:
                            consumed_in_meld[s, t] += 1
                    if (not v62) and mi + 1 == len(m_list) and mk == 0 and pf is not None:
                        kuikae_blk[s, int(_FACE29_TO_TYPE27[pf])] = True
                if v62 and pending_pon_kuikae[s] >= 0:
                    kuikae_blk[s, pending_pon_kuikae[s]] = True

            # Include pending CallResponse KanDeclared (AddedKan / ClosedKan) in visible melds, dora, and red-5
            pend_ckan_seat = -1
            if phase == 2 and pend_kan_info is not None:
                ks, kmk, ktiles = pend_kan_info
                if kmk == 2 and ktiles:
                    extra_f29: tuple[int, ...] = (ktiles[-1],)
                elif kmk == 3 and ktiles:
                    pend_ckan_seat = ks
                    extra_f29 = ktiles
                else:
                    extra_f29 = ()
                for f29 in extra_f29:
                    t = int(_FACE29_TO_TYPE27[f29])
                    vis_melds_tbl[t] += 1
                    meld_vis_dora[ks] += int(dora_cnt[t])
                    if f29 in (27, 28):
                        meld_red5[ks][0 if f29 == 27 else 1] = True
                        meld_vis_dora[ks] += 1

            table_kita = kita_cnt[0] + kita_cnt[1] + kita_cnt[2] + pending_kita_cnt
            vis = own_cnt + unclaimed_river_cnt + vis_melds_tbl + dora_ind
            vis[SANMA27_NORTH] += table_kita
            unknown = np.clip(4 - vis, 0, 4)

            if hist_incomplete and pref is not None:
                pref[324] = 1.0

            # Populate global_ctx [40] (or [48] in V6.2)
            g = global_ctx[row_i]
            g[rw] = 1.0
            g[3 + kyoku_0] = 1.0
            g[6] = (rw * 3.0 + kyoku_0) / 5.0
            is_al = (rw == 1 and kyoku_0 == 2) or rw >= 2
            is_s2p = (rw == 1 and kyoku_0 >= 1) or rw >= 2
            g[7] = float(is_al)
            g[8] = float(is_s2p)
            g[9] = float(under_40k)
            g[10] = honba / 5.0
            g[11] = sticks / 5.0
            g[12] = pot_bonus_norm
            g[13] = live_wall / 55.0
            g[14] = float(live_wall <= 12)
            g[15] = float(live_wall <= 6)
            g[16] = n_dora_ind / 5.0
            g[17] = kita_cnt[0] / 4.0
            g[18] = table_kita / 4.0
            g[19] = float(rule_tsumo_zon)
            g[20] = float(rule_honba_200)
            g[21] = float(rule_kita_ron)
            g[22] = float(domain_alt)
            g[23] = float(phase == 2)
            g[24] = float(phase == 1)
            g[25] = float(self_riichi == 2)
            g[26] = float(self_riichi == 1)
            self_sr = max(0, disc_cnt[0] - riichi_at[0]) if riichi_at[0] >= 0 else 0
            g[27] = min(self_sr / 20.0, 2.0)
            g[28] = meld_cnts[0] / 4.0
            g[29] = float(self_is_open)
            g[30] = float(dealer == 0)
            g[31] = float(hdr["self_score_norm"])
            g[32 + self_rank] = 1.0
            g[35] = min(disc_cnt[0] / 20.0, 2.0)
            g[36] = min(streak[0], 8) / 8.0
            g[37] = (int(meld_red5[0][0]) + int(meld_red5[0][1])) / 2.0
            g[38] = float(is_kita_win)
            g[39] = float(is_kan_win)
            v62_scores = [0, 0, 0]
            v62_actor_rel = 0
            if v62:
                pad_b = hdr["pad"]
                sc100 = np.frombuffer(pad_b[:6].tobytes(), dtype="<i2")
                v62_scores = [int(sc100[0]) * 100, int(sc100[1]) * 100, int(sc100[2]) * 100]
                v62_actor_rel = int(pad_b[6]) & 3
                unseen_dora = int(np.dot(unknown, dora_cnt)) + int(unk_red[0]) + int(unk_red[1])
                own_hand_dora = int(np.dot(own_cnt, dora_cnt)) + int(own_r5[0]) + int(own_r5[1])
                own_kita_dora = kita_cnt[0] * (1 + int(dora_cnt[SANMA27_NORTH]))
                g[40] = min(unseen_dora / 12.0, 2.0)
                g[41] = unknown[SANMA27_NORTH] / 4.0
                g[42] = dora_cnt[SANMA27_NORTH] / 4.0
                g[43] = min((own_hand_dora + meld_vis_dora[0] + own_kita_dora) / 12.0, 2.0)
                g[44] = max(0.0, min((12000 - v62_scores[0]) / 12000.0, 1.5))
                g[45] = max(-2.0, min((40000 - v62_scores[0]) / 20000.0, 2.5))
                g[46] = _seat_draws_left_sanma(live_wall, v62_actor_rel, 0) / 19.0
                g[47] = float(river_cnt[1, SANMA27_NORTH] > 0 or river_cnt[2, SANMA27_NORTH] > 0)

            opp_riichis = [int(hdr["opp_meta"][oi]) & 3 for oi in range(2)]
            all_riichi_on = [self_riichi != 0, opp_riichis[0] != 0, opp_riichis[1] != 0]

            # Populate opp_ctx [2, 40] and tiles [2, 27, 96]
            for oi in range(OPP_COUNT_3P):
                s = oi + 1
                om = int(hdr["opp_meta"][oi])
                opp_r = om & 3
                opp_rank = (om >> 2) & 3
                if opp_r >= 3:
                    raise ValueError(f"Sanma opp_riichi out of range: {opp_r}")
                if opp_rank >= 3:
                    raise ValueError(f"Sanma opp_rank out of range: {opp_rank}")
                sv = bool((om >> 4) & 1)
                shanten_valid[row_i, oi] = sv
                base_win_valid[row_i, oi, :, :] = sv
                tenpai_target[row_i, oi] = float((om >> 5) & 1)
                al_top_d = bool((om >> 6) & 1)
                shanten_target[row_i, oi] = int(hdr["shanten"][oi])

                oc = opp_ctx[row_i, oi]
                oc[opp_r] = 1.0
                oc[3] = meld_cnts[s] / 4.0
                oc[4] = open_melds[s] / 4.0
                oc[5] = min(disc_cnt[s] / 20.0, 2.0)
                cslots = max(1, 13 - 3 * (meld_cnts[s] + (1 if pend_ckan_seat == s else 0)))
                oc[6] = cslots / 13.0
                sr = max(0, disc_cnt[s] - riichi_at[s]) if riichi_at[s] >= 0 else 0
                oc[7] = min(sr / 20.0, 2.0)
                oc[8] = min(streak[s], 8) / 8.0
                oc[9] = float(dealer == s)
                oc[10] = sum(1 for o in range(3) if o != s and all_riichi_on[o]) / 2.0
                oc[11] = float(meld_honours[s])
                oc[12] = float(riichi_tsumo[s])
                if recent_tsumo[s]:
                    oc[13] = sum(recent_tsumo[s]) / len(recent_tsumo[s])
                    oc[14] = len(recent_tsumo[s]) / 6.0
                sc_blk = hdr["opp_score_block"][oi]
                for k, col in enumerate(_SCORE_COLS):
                    oc[col] = float(sc_blk[k])
                oc[18 + opp_rank] = 1.0
                oc[27] = float(al_top_d)
                oc[28] = (int(meld_red5[s][0]) + int(meld_red5[s][1])) / 2.0
                oc[29] = (int(river_red5[s][0]) + int(river_red5[s][1])) / 2.0
                oc[30] = min(meld_vis_dora[s] / 8.0, 2.0)
                k_han = kita_cnt[s] * (1 + int(dora_cnt[SANMA27_NORTH]))
                oc[31] = kita_cnt[s] / 4.0
                oc[32] = min(k_han / 8.0, 2.0)
                oc[33] = min((meld_vis_dora[s] + k_han) / 12.0, 2.0)
                oc[34] = min(first_meld_g[s] / 55.0, 2.0)
                oc[35] = min(last_meld_g[s] / 55.0, 2.0)
                oc[36] = min(disc_since_m[s] / 20.0, 2.0)
                oc[37] = min(first_kita_g[s] / 55.0, 2.0)
                oc[38] = min(last_kita_g[s] / 55.0, 2.0)
                oc[39] = min(disc_since_k[s] / 20.0, 2.0)
                if v62:
                    other_opp = 3 - s
                    oc[40] = max(0.0, min((12000 - v62_scores[s]) / 12000.0, 1.5))
                    oc[41] = max(-2.0, min((40000 - v62_scores[s]) / 20000.0, 2.5))
                    oc[42] = float(river_cnt[s, SANMA27_NORTH] > 0)
                    oc[43] = float(after_own_r[s, SANMA27_NORTH])
                    oc[44] = min(streak[s] / 18.0, 1.5)
                    oc[45] = _seat_draws_left_sanma(live_wall, v62_actor_rel, s) / 19.0
                    oc[46] = max(-2.0, min((v62_scores[s] - v62_scores[other_opp]) / 25000.0, 2.0))
                    oc[47] = float(pending_kita_actor == s)

                seat_wind = (s + 3 - dealer) % 3
                m_sum = max(1.0, float(meld_suits[s].sum()))
                r_suits = np.zeros(4, dtype=np.int32)
                for t in range(SANMA27_COUNT):
                    r_suits[int(_SUIT_BUCKET_27[t])] += river_cnt[s, t]
                r_sum = max(1.0, float(r_suits.sum()))

                for t in range(SANMA27_COUNT):
                    tr = tiles[row_i, oi, t]
                    u = int(unknown[t])
                    u_cap = min(u, cslots, 4)
                    count_support[row_i, oi, t, : u_cap + 1] = True
                    if t < 18:
                        tr[0] = 1.0
                        tr[2 + (t % 9)] = 1.0
                    elif t == 18:
                        tr[1] = 1.0
                        tr[2] = 1.0
                    elif t == 19:
                        tr[1] = 1.0
                        tr[10] = 1.0
                    elif t < 23:
                        tr[11] = 1.0
                    elif t == 23:
                        tr[12] = 1.0
                    else:
                        tr[13] = 1.0
                    if t == 20 + seat_wind:
                        tr[14] = 1.0
                    if t == 20 + rw:
                        tr[15] = 1.0
                    tr[16] = dora_cnt[t] / 4.0
                    tr[17] = u / 4.0
                    tr[18] = float(u == 0)
                    tr[19] = float(u == 1)
                    for di, d in enumerate((-2, -1, 1, 2)):
                        nt = _near_27(t, d)
                        if nt is not None:
                            tr[20 + di] = unknown[nt] / 4.0
                            if river_cnt[s, nt] > 0:
                                tr[49 + di] = 1.0
                    tr[24] = own_cnt[t] / 4.0
                    tr[25] = max(0, 4 - u - int(own_cnt[t])) / 4.0
                    tr[26] = dora_ind[t] / 4.0
                    tr[27] = river_cnt[s, t] / 4.0
                    tr[28] = float(hand_cut[s, t])
                    tr[29] = float(draw_cut[s, t])
                    if earliest_p[s, t] >= 0:
                        tr[30] = min((earliest_p[s, t] + 1) / 20.0, 2.0)
                        tr[31] = float(earliest_p[s, t] < 5)
                    if latest_p[s, t] >= 0:
                        tr[32] = min((latest_p[s, t] + 1) / 20.0, 2.0)
                    if earliest_g[s, t] >= 0:
                        tr[33] = min(earliest_g[s, t] / 55.0, 2.0)
                    if latest_g[s, t] >= 0:
                        tr[34] = min(latest_g[s, t] / 55.0, 2.0)
                    tr[35] = float(after_own_r[s, t])
                    tr[36] = float(passed_after_r[s, t])
                    tr[37] = float(since_last[s, t])
                    tr[38] = float(passed_hchg[s, t])
                    tr[39] = float(riichi_at[s] >= 0 and passed_pre_r[s, t])
                    tr[40] = float(before_fm[s, t])
                    tr[41] = float(after_fm[s, t])
                    tr[42] = float(after_lm[s, t])
                    tr[43] = float(after_lk[s, t])
                    tr[44] = sum(int(river_cnt[o, t]) for o in range(3) if o != s) / 4.0
                    if t < 18:
                        ex, hi = 0, 0
                        m3 = _near_27(t, -3)
                        if m3 is not None:
                            ex += 1
                            if river_cnt[s, m3] > 0 or passed_after_r[s, m3]:
                                tr[45] = 1.0
                                hi += 1
                        p3 = _near_27(t, 3)
                        if p3 is not None:
                            ex += 1
                            if river_cnt[s, p3] > 0 or passed_after_r[s, p3]:
                                tr[46] = 1.0
                                hi += 1
                        tr[47] = float(ex > 0 and hi == ex)
                        tr[48] = float(0 < hi < ex)
                    for base_o, anc in ((53, riichi_tile[s]), (60, last_hand[s]), (67, last_meld_d[s])):
                        if anc >= 0:
                            if t < 18 and anc < 18 and (t // 9) == (anc // 9):
                                diff = (t % 9) - (anc % 9)
                                if -3 <= diff <= 3:
                                    tr[base_o + diff + 3] = 1.0
                            elif t >= 18 and t == anc:
                                tr[base_o + 3] = 1.0
                    tr[74] = melded_total[s, t] / 4.0
                    for mk in range(4):
                        tr[75 + mk] = melded_kind[s, mk, t] / 4.0
                    sb = int(_SUIT_BUCKET_27[t])
                    tr[79] = meld_suits[s, sb] / m_sum
                    tr[80] = r_suits[sb] / r_sum
                    tr[81] = vis_melds_tbl[t] / 4.0
                    tr[82] = called_in_meld[s, t] / 4.0
                    tr[83] = consumed_in_meld[s, t] / 4.0
                    tr[84] = float(kuikae_blk[s, t])
                    if t == SANMA27_NORTH:
                        tr[85] = kita_cnt[s] / 4.0
                        tr[86] = table_kita / 4.0
                    if t in (4, 13):
                        su = 0 if t == 4 else 1
                        tr[87] = float(unk_red[su])
                        tr[88] = float(own_r5[su])
                        tr[89] = float(meld_red5[s][su])
                        tr[90] = float(river_red5[s][su])
                        tr[91] = float(river_red5_hand[s][su])
                        other_v = ind_red5[su] or any(
                            meld_red5[o][su] or unclaimed_river_red5[o][su]
                            for o in range(3)
                            if o != s
                        )
                        tr[92] = float(other_v)
                    tr[93] = float(after_fk[s, t])
                    tr[94] = float(before_fk[s, t])
                    tr[95] = float(post_k_hc[s, t])

            # Decode var_blob with strict bounds and trailing-byte validation
            vb = var_blobs[row_i]
            vlen = len(vb)
            vp = 0
            if vp >= vlen:
                raise ValueError("truncated compact v5 Sanma var payload: missing candidate width")
            w = vb[vp]
            vp += 1
            if vp + w > vlen:
                raise ValueError("truncated compact v5 Sanma var payload: candidates")
            for ci in range(w):
                code = vb[vp]
                vp += 1
                f29 = code & 0x3F
                if f29 >= SANMA29_COUNT:
                    raise ValueError(f"Sanma candidate face29 out of range: {f29}")
                rdecl = bool((code >> 6) & 1)
                t27 = int(_FACE29_TO_TYPE27[f29])
                candidates[row_i, ci, t27] = 1.0
                if f29 in (27, 28):
                    candidates[row_i, ci, 27] = 1.0
                if rdecl:
                    candidates[row_i, ci, 28] = 1.0
                cand_valid[row_i, ci] = True
                ron_valid[row_i, ci, :] = ron_present

            if vp >= vlen:
                raise ValueError("truncated compact v5 Sanma var payload: missing ron count")
            nr = vb[vp]
            vp += 1
            if vp + nr > vlen:
                raise ValueError("truncated compact v5 Sanma var payload: ron targets")
            for _ in range(nr):
                flat = vb[vp]
                vp += 1
                ci, oi = divmod(flat, OPP_COUNT_3P)
                if ci >= w:
                    raise ValueError(f"Sanma ron target candidate index out of range: {ci} >= {w}")
                ron_target[row_i, ci, oi] = 1.0

            if vp + 7 > vlen:
                raise ValueError("truncated compact v5 Sanma var payload: count mask")
            cmask = vb[vp : vp + 7]
            vp += 7
            if cmask[6] >> 6:
                raise ValueError("invalid upper bits in compact v5 Sanma count mask")
            nz_slots: list[int] = []
            for flat in range(OPP_COUNT_3P * SANMA27_COUNT):
                if (cmask[flat >> 3] >> (flat & 7)) & 1:
                    nz_slots.append(flat)
            n_cb = (len(nz_slots) * 2 + 7) // 8
            if vp + n_cb > vlen:
                raise ValueError("truncated compact v5 Sanma var payload: count values")
            cbytes = vb[vp : vp + n_cb]
            vp += n_cb
            for idx_nz, flat in enumerate(nz_slots):
                bp2 = idx_nz * 2
                val = ((cbytes[bp2 >> 3] >> (bp2 & 7)) & 3) + 1
                oi, t = divmod(flat, SANMA27_COUNT)
                count_target[row_i, oi, t] = val

            if vp >= vlen:
                raise ValueError("truncated compact v5 Sanma var payload: missing wait count")
            nw = vb[vp]
            vp += 1
            if vp + nw > vlen:
                raise ValueError("truncated compact v5 Sanma var payload: wait targets")
            for _ in range(nw):
                flat = vb[vp]
                vp += 1
                if flat >= OPP_COUNT_3P * SANMA27_COUNT:
                    raise ValueError(f"Sanma wait slot out of range: {flat}")
                oi, t = divmod(flat, SANMA27_COUNT)
                wait_target[row_i, oi, t] = 1.0

            if vp >= vlen:
                raise ValueError("truncated compact v5 Sanma var payload: missing shape count")
            ns = vb[vp]
            vp += 1
            if vp + 2 * ns > vlen:
                raise ValueError("truncated compact v5 Sanma var payload: shape targets")
            for _ in range(ns):
                slot = vb[vp]
                smask = vb[vp + 1]
                vp += 2
                if slot >= OPP_COUNT_3P * SANMA29_COUNT:
                    raise ValueError(f"Sanma shape slot out of range: {slot}")
                oi, f29 = divmod(slot, SANMA29_COUNT)
                shape_valid[row_i, oi, f29, :] = True
                for sh in range(7):
                    if (smask >> sh) & 1:
                        shape_target[row_i, oi, f29, sh] = 1.0

            if vp >= vlen:
                raise ValueError("truncated compact v5 Sanma var payload: missing win count")
            nwin = vb[vp]
            vp += 1
            if vp + 7 * nwin > vlen:
                raise ValueError("truncated compact v5 Sanma var payload: win records")
            for _ in range(nwin):
                rec = vb[vp : vp + 7]
                vp += 7
                ws = rec[0]
                han = rec[1]
                if ws >= OPP_COUNT_3P * SANMA29_COUNT * 2:
                    raise ValueError(f"Sanma win slot out of range: {ws}")
                oi, rem = divmod(ws, SANMA29_COUNT * 2)
                f29, method = divmod(rem, 2)
                base_win_target[row_i, oi, f29, method] = 1.0
                han_target[row_i, oi, f29, method] = han  # 1..13 (matches defense_reader HAN_V3_CLASSES)
                han_valid[row_i, oi, f29, method] = True
                yaku_valid[row_i, oi, f29, method, :] = True
                ymask = int.from_bytes(rec[2:7], "little") & ((1 << 35) - 1)
                for y in range(35):
                    if (ymask >> y) & 1:
                        yaku_target[row_i, oi, f29, method, y] = 1.0
                fu_code = (rec[6] >> 5) & 7
                if fu_code < 7:
                    fu_target[row_i, oi, f29, method] = fu_code
                    fu_valid[row_i, oi, f29, method] = True

            if vp != vlen:
                raise ValueError(f"compact v5 Sanma var payload length mismatch: consumed {vp}, got {vlen}")

        # `dtb5_sanma.rs` always encodes concealed `count_target` unconditionally (`cheap_eligible=True`),
        # while wait/tenpai/shanten/base_win labels are gated on per-opponent `shanten_valid`.
        count_valid = np.ones((n, OPP_COUNT_3P, SANMA27_COUNT), dtype=np.bool_)
        wait_valid = np.broadcast_to(shanten_valid[:, :, None], (n, OPP_COUNT_3P, SANMA27_COUNT)).copy()
        tenpai_valid = shanten_valid.copy()

        out: dict[str, Any] = {
            "tiles": tiles,
            "global_ctx": global_ctx,
            "opp_ctx": opp_ctx,
            "events": events,
            "event_valid": event_valid,
            **({} if prefix is None else {"prefix": prefix}),
            "candidates": candidates,
            "candidate_valid": cand_valid,
            "opp_hist": opp_hist,
            "count_target": count_target,
            "count_support": count_support,
            "count_valid": count_valid,
            "wait_target": wait_target,
            "wait_valid": wait_valid,
            "tenpai_target": tenpai_target,
            "tenpai_valid": tenpai_valid,
            "shanten_target": shanten_target,
            "shanten_valid": shanten_valid,
            "ron_target": ron_target,
            "ron_valid": ron_valid,
            "shape_target": shape_target,
            "shape_valid": shape_valid,
            "base_win_target": base_win_target,
            "base_win_valid": base_win_valid,
            "yaku_target": yaku_target,
            "yaku_valid": yaku_valid,
            "han_target": han_target,
            "han_valid": han_valid,
            "fu_target": fu_target,
            "fu_valid": fu_valid,
            "inverse_probability": inv_prob,
        }
        if as_torch:
            import torch

            return {k: torch.from_numpy(v) for k, v in out.items()}
        return out
