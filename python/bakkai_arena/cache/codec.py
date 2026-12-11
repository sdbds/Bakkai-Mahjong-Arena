"""Pure-NumPy (and optional zero-copy PyTorch) `CompactV4` codec & `DTB4` packet parser.

Contains **zero** neural network / model architecture dependencies and runs natively on
pure-CPU NumPy environments without requiring `torch`, `pyarrow`, or `pylance`.
"""

from __future__ import annotations

import io
import json
import struct
from typing import Any, BinaryIO, Iterator

import numpy as np

from .schema import (
    COMPACT_V4_PACKET_SCHEMA,
    EVENT_ENCODING_V2,
    FEATURE_SCHEMA_V6,
    FU_CLASSES,
    FU_CLASSES_LEGACY_5,
    HEADER_V4_BYTES,
    HEADER_V4_DTYPE,
    LABEL_SCHEMA_V3,
    OPP_HIST_ACTIVE_COLS,
    OPP_HIST_RESERVED_COLS,
    STYLE_PRIOR_BYTES,
    STYLE_PRIOR_DTYPE,
    WAIT_SHAPES,
    YAKU,
    compact_v4_layout,
)

try:
    import orjson as _orjson

    def _json_loads(raw: bytes | str) -> Any:
        return _orjson.loads(raw)
except Exception:  # pragma: no cover

    def _json_loads(raw: bytes | str) -> Any:
        return json.loads(raw)


_FACE_TO_TYPE = tuple(range(34)) + (4, 13, 22)
_RED_TYPE_TO_FACE = np.full(34, -1, dtype=np.int16)
_RED_TYPE_TO_FACE[4] = 34
_RED_TYPE_TO_FACE[13] = 35
_RED_TYPE_TO_FACE[22] = 36

_DORA_NEXT = tuple(
    [t - (t % 9) + ((t % 9 + 1) % 9) for t in range(27)]
    + [27 + ((t - 27 + 1) % 4) for t in range(27, 31)]
    + [31 + ((t - 31 + 1) % 3) for t in range(31, 34)]
)

_TILE_V6_ID_12 = np.zeros((34, 12), dtype=np.float16)
for _t in range(34):
    if _t < 27:
        _TILE_V6_ID_12[_t, 0] = 1.0
        _TILE_V6_ID_12[_t, 1 + (_t % 9)] = 1.0
    elif _t < 31:
        _TILE_V6_ID_12[_t, 10] = 1.0
    else:
        _TILE_V6_ID_12[_t, 11] = 1.0

_NEAR_OFFSETS = (-2, -1, 1, 2)
_NEAR_VALID: list[np.ndarray] = []
_NEAR_SRC: list[np.ndarray] = []
for _d in _NEAR_OFFSETS:
    _v = np.zeros(34, dtype=bool)
    _s = np.zeros(34, dtype=np.int64)
    for _t in range(27):
        _r = (_t % 9) + _d
        if 0 <= _r < 9:
            _v[_t] = True
            _s[_t] = _t - (_t % 9) + _r
    _NEAR_VALID.append(_v)
    _NEAR_SRC.append(_s)

_SUJI_P0_VALID = np.array([t < 27 and (t % 9) >= 3 for t in range(34)], dtype=bool)
_SUJI_P0_SRC = np.array([t - 3 if (t < 27 and (t % 9) >= 3) else 0 for t in range(34)], dtype=np.int64)
_SUJI_P1_VALID = np.array([t < 27 and (t % 9) <= 5 for t in range(34)], dtype=bool)
_SUJI_P1_SRC = np.array([t + 3 if (t < 27 and (t % 9) <= 5) else 0 for t in range(34)], dtype=np.int64)
_SUJI_EXISTING = _SUJI_P0_VALID.astype(np.int8) + _SUJI_P1_VALID.astype(np.int8)
_IS_SUITED = np.arange(34) < 27
_SUIT_EXPAND = np.array([0] * 9 + [1] * 9 + [2] * 9 + [3] * 7, dtype=np.int64)

_CAND_TABLE = np.zeros((128, 36), dtype=np.float16)
for _face in range(37):
    _tt = _FACE_TO_TYPE[_face]
    for _riichi in (0, 1):
        _code = _face | (_riichi << 6)
        _CAND_TABLE[_code, _tt] = 1.0
        if _face >= 34:
            _CAND_TABLE[_code, 34] = 1.0
        if _riichi:
            _CAND_TABLE[_code, 35] = 1.0

_OFFSET_TABLE = np.zeros((256, 34, 7), dtype=np.float16)
for _ref in range(34):
    _OFFSET_TABLE[_ref, _ref, 3] = 1.0
    if _ref < 27:
        for _d in (-3, -2, -1, 1, 2, 3):
            _r = (_ref % 9) + _d
            if 0 <= _r < 9:
                _OFFSET_TABLE[_ref, _ref - (_ref % 9) + _r, _d + 3] = 1.0

_SHAPE7_TABLE = np.unpackbits(
    np.arange(128, dtype=np.uint8)[:, None], axis=1, count=7, bitorder="little"
).astype(bool)

_DIV3 = (np.arange(4, dtype=np.float32) / np.float32(3.0)).astype(np.float16)
_DIV4 = (np.arange(16, dtype=np.float32) / np.float32(4.0)).astype(np.float16)
_DIV5 = (np.arange(16, dtype=np.float32) / np.float32(5.0)).astype(np.float16)
_DIV6 = (np.arange(7, dtype=np.float32) / np.float32(6.0)).astype(np.float16)
_DIV8 = (np.arange(32, dtype=np.float32) / np.float32(8.0)).astype(np.float16)
_DIV24 = (np.arange(256, dtype=np.float32) / np.float32(24.0)).astype(np.float16)
_DIV70 = (np.arange(256, dtype=np.float32) / np.float32(70.0)).astype(np.float16)
_CSLOTS = ((np.float32(13.0) - np.float32(3.0) * np.arange(5, dtype=np.float32)) / np.float32(13.0)).astype(
    np.float16
)

_DIVMOD_37 = tuple(divmod(s, 37) for s in range(111))
_DIVMOD_WIN = tuple((s // 74, (s % 74) // 2, s & 1) for s in range(222))
_POPCOUNT = bytes(bin(x).count("1") for x in range(256))
_SCORE_COLS = (15, 16, 17, 22, 23, 24, 25, 26, 27)
_RED_FIVE_TYPES = (4, 13, 22)


def _to_numpy(val: Any, dtype: Any = None) -> np.ndarray:
    if hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
        arr = val.detach().cpu().numpy()
    else:
        arr = np.asarray(val)
    return arr if dtype is None else arr.astype(dtype, copy=False)


def pack_opp_hist_21(opp_hist: Any) -> np.ndarray:
    """Validate `[N, 3, 32]` `opp_hist` and extract lossless `[N, 3, 21]` `float16` active slots."""
    oh = _to_numpy(opp_hist)
    oh16 = np.ascontiguousarray(oh, dtype=np.float16)
    if oh16.ndim != 3 or oh16.shape[1:] != (3, 32) or not np.isfinite(oh16).all():
        raise ValueError("opp_hist must be finite [N, 3, 32]")
    res = oh16[:, :, OPP_HIST_RESERVED_COLS]
    if np.any(res != 0) or np.signbit(res).any():
        raise ValueError("opp_hist reserved channels must be +0.0")
    if not np.array_equal(oh16[:, :, 27].view(np.uint16), oh16[:, :, 0].view(np.uint16)):
        raise ValueError("opp_hist channel 27 must equal channel 0")
    return np.ascontiguousarray(oh16[:, :, OPP_HIST_ACTIVE_COLS])


def unpack_opp_hist_21(packed_f16: np.ndarray) -> np.ndarray:
    """Expand `[N, 3, 21]` `float16` active slots into `[N, 3, 32]` `float16`."""
    p = np.asarray(packed_f16, dtype=np.float16)
    out = np.zeros((len(p), 3, 32), dtype=np.float16)
    out[:, :, OPP_HIST_ACTIVE_COLS] = p
    out[:, :, 27] = p[:, :, 0]
    return out


def _pack_3bit_34(arr_u8: np.ndarray) -> np.ndarray:
    bits = np.stack([(arr_u8 & 1) != 0, (arr_u8 & 2) != 0, (arr_u8 & 4) != 0], axis=-1).reshape(len(arr_u8), 102)
    return np.packbits(bits, axis=1, bitorder="little")


def _unpack_3bit_34(packed: np.ndarray) -> np.ndarray:
    bits = np.unpackbits(packed, axis=1, count=102, bitorder="little").reshape(len(packed), 34, 3)
    return (bits[..., 0] | (bits[..., 1] << 1) | (bits[..., 2] << 2)).astype(np.uint8)


def encode_events_v4_batch(events_f16: Any, event_valid: Any) -> list[bytes]:
    """Vectorized batch encoder for `(N, W, 104)` float16 public events -> `list[bytes]`."""
    events_f16 = _to_numpy(events_f16, np.float16)
    event_valid = _to_numpy(event_valid, bool)
    n_rows = len(events_f16)
    if events_f16.ndim != 3 or events_f16.shape[2] != 104 or event_valid.shape != events_f16.shape[:2]:
        raise ValueError("invalid event batch shape for v4 opcode encoding")
    ev_lengths = event_valid.sum(1).astype(np.int64)
    if not np.array_equal(event_valid, np.arange(events_f16.shape[1])[None, :] < ev_lengths[:, None]):
        raise ValueError("event_valid must be a contiguous valid prefix")
    if np.any(events_f16[~event_valid] != 0) or np.signbit(events_f16[~event_valid]).any():
        raise ValueError("nonzero event padding")

    flat = events_f16[event_valid]
    total = len(flat)
    if total == 0:
        return [b""] * n_rows

    if np.signbit(flat).any() or not np.isin(flat, [0.0, 0.25, 0.5, 0.75, 1.0]).all():
        raise ValueError("event values must be nonnegative exact quarter multiples")

    kind_slice = flat[:, 4:10]
    if ((kind_slice == 1.0).sum(1) != 1).any() or ((kind_slice != 0.0) & (kind_slice != 1.0)).any():
        raise ValueError("event must have exactly one valid kind flag")
    kinds = kind_slice.argmax(1)

    non_dora = kinds != 5
    actor_slice = flat[:, 0:4]
    if non_dora.any() and ((actor_slice[non_dora] == 1.0).sum(1) != 1).any():
        raise ValueError("non-dora event must encode one actor")
    actors = actor_slice.argmax(1)

    dora_m = kinds == 5
    disc_m = kinds == 1
    meld_m = kinds == 2
    face_m = dora_m | disc_m
    if face_m.any() and ((flat[face_m, 10:47] == 1.0).sum(1) != 1).any():
        raise ValueError("dora/discard event must encode one face")
    faces = flat[:, 10:47].argmax(1)
    if disc_m.any() and ((flat[disc_m, 47:50] == 1.0).sum(1) != 1).any():
        raise ValueError("discard event must encode one origin")
    origins = flat[:, 47:50].argmax(1)
    riichi_f = (flat[:, 97] == 1.0).astype(np.uint8)

    b0 = np.empty(total, dtype=np.uint8)
    b1 = np.zeros(total, dtype=np.uint8)
    b0[kinds == 0] = actors[kinds == 0]
    b0[kinds == 3] = 0x04 | actors[kinds == 3]
    b0[kinds == 4] = 0x08 | actors[kinds == 4]
    b0[dora_m] = 0x40 | faces[dora_m]
    b0[disc_m] = 0x80 | (actors[disc_m] << 3) | (origins[disc_m] << 1) | riichi_f[disc_m]
    b1[disc_m] = faces[disc_m]

    meld_payloads: dict[int, bytes] = {}
    if meld_m.any():
        meld_indices = np.flatnonzero(meld_m)
        mf = flat[meld_indices]
        mk_slice = mf[:, 92:97]
        if ((mk_slice == 1.0).sum(1) != 1).any():
            raise ValueError("meld event must encode one meld kind")
        mk = mk_slice.argmax(1)
        is_kan = (mf[:, 98] == 1.0).astype(np.uint8)
        has_src = mf[:, 91] == 1.0
        if has_src.any() and ((mf[has_src, 50:54] == 1.0).sum(1) != 1).any():
            raise ValueError("sourced meld event must encode one source seat")
        src = np.where(has_src, mf[:, 50:54].argmax(1), 4)
        tcounts = np.rint(mf[:, 54:91].astype(np.float32) * 4.0).astype(np.int32)
        pf_slice = mf[:, 10:47]
        pf_sum = (pf_slice == 1.0).sum(1)
        pf_arg = pf_slice.argmax(1)
        for j, ev_i in enumerate(meld_indices.tolist()):
            tile_list: list[int] = []
            row_tc = tcounts[j]
            for f_idx in np.flatnonzero(row_tc).tolist():
                tile_list.extend([f_idx] * int(row_tc[f_idx]))
            if len(tile_list) > 15:
                raise ValueError("meld event exceeds 15 tile entries")
            mk_j = int(mk[j])
            if pf_sum[j] == 1:
                pf = int(pf_arg[j])
                if pf not in tile_list:
                    raise ValueError("meld primary face not present in meld tiles")
                tile_list.remove(pf)
                if mk_j == 3:
                    tile_list.append(pf)
                else:
                    tile_list.insert(0, pf)
            elif pf_sum[j] == 0:
                if mk_j in (0, 1, 2) and tile_list:
                    tile_list[0] |= 0x80
            else:
                raise ValueError("meld event encodes multiple primary faces")
            head0 = 0xC0 | (int(actors[ev_i]) << 4) | (int(is_kan[j]) << 3) | mk_j
            head1 = (int(src[j]) << 4) | len(tile_list)
            meld_payloads[ev_i] = bytes([head0, head1, *tile_list])

    b0_list = b0.tolist()
    b1_list = b1.tolist()
    kinds_list = kinds.tolist()
    result: list[bytes] = [b""] * n_rows
    pos = 0
    for r, length in enumerate(ev_lengths.tolist()):
        end = pos + length
        out = bytearray()
        for k in range(pos, end):
            kd = kinds_list[k]
            if kd == 1:
                out.append(b0_list[k])
                out.append(b1_list[k])
            elif kd == 2:
                out.extend(meld_payloads[k])
            else:
                out.append(b0_list[k])
        result[r] = bytes(out)
        pos = end
    return result


def _decode_events_and_state(payloads, need_events_tensor: bool, phases=None):
    """Single-pass decode of `events_v4` opcodes into optional `(N, W, 104)` tensor + per-row public state."""
    n_rows = len(payloads)
    row_lens = np.empty(n_rows, dtype=np.int32)

    if need_events_tensor:
        total_bytes = sum(len(p) for p in payloads)
        cap = max(16, total_bytes)
        ev_row = np.empty(cap, dtype=np.int32)
        ev_slot = np.empty(cap, dtype=np.int32)
        ev_b0 = np.empty(cap, dtype=np.uint8)
        ev_b1 = np.empty(cap, dtype=np.uint8)
        meld_ev_idx: list[int] = []
        meld_faces: list[int] = []
        meld_pf_ev: list[int] = []
        meld_pf_face: list[int] = []
        meld_chi_ev: list[int] = []
        meld_chi_role: list[int] = []
        meld_has_red_ev: list[int] = []
        meld_pf_red_ev: list[int] = []

    count = np.zeros((n_rows, 4, 34), dtype=np.uint8)
    hand_cut = np.zeros((n_rows, 4, 34), dtype=bool)
    draw_cut = np.zeros((n_rows, 4, 34), dtype=bool)
    earliest_personal = np.zeros((n_rows, 4, 34), dtype=np.uint8)
    latest_personal = np.zeros((n_rows, 4, 34), dtype=np.uint8)
    earliest_global = np.zeros((n_rows, 4, 34), dtype=np.uint8)
    latest_global = np.zeros((n_rows, 4, 34), dtype=np.uint8)
    after_own_riichi = np.zeros((n_rows, 4, 34), dtype=bool)
    passed_after_riichi = np.zeros((n_rows, 4, 34), dtype=bool)
    since_last = np.zeros((n_rows, 4, 34), dtype=bool)
    passed_hand_chg = np.zeros((n_rows, 4, 34), dtype=bool)
    passed_pre_riichi = np.zeros((n_rows, 4, 34), dtype=bool)
    before_first_meld = np.zeros((n_rows, 4, 34), dtype=bool)
    after_first_meld = np.zeros((n_rows, 4, 34), dtype=bool)
    after_last_meld = np.zeros((n_rows, 4, 34), dtype=bool)
    river_red5 = np.zeros((n_rows, 4, 3), dtype=bool)
    river_red5_hand = np.zeros((n_rows, 4, 3), dtype=bool)
    unclaimed_river_red5 = np.zeros((n_rows, 4, 3), dtype=bool)
    unclaimed_river_cnt = np.zeros((n_rows, 34), dtype=np.uint8)

    discards = np.zeros((n_rows, 4), dtype=np.uint8)
    riichi_at = np.full((n_rows, 4), -1, dtype=np.int16)
    riichi_tile = np.full((n_rows, 4), 255, dtype=np.uint8)
    riichi_tsumogiri = np.zeros((n_rows, 4), dtype=bool)
    last_hand = np.full((n_rows, 4), 255, dtype=np.uint8)
    last_meld_discard = np.full((n_rows, 4), 255, dtype=np.uint8)
    streak = np.zeros((n_rows, 4), dtype=np.uint8)
    recent_rate = np.zeros((n_rows, 4), dtype=np.float32)
    recent_fill = np.zeros((n_rows, 4), dtype=np.float32)

    first_meld_global = np.zeros((n_rows, 4), dtype=np.uint8)
    last_meld_global = np.zeros((n_rows, 4), dtype=np.uint8)
    discards_since_last_meld = np.zeros((n_rows, 4), dtype=np.uint8)
    post_last_meld_streak = np.zeros((n_rows, 4), dtype=np.uint8)

    dora_ind = np.zeros((n_rows, 34), dtype=np.uint8)
    dora_cnt = np.zeros((n_rows, 34), dtype=np.uint8)
    dora_ind_len = np.zeros(n_rows, dtype=np.uint8)
    ind_red5 = np.zeros((n_rows, 3), dtype=bool)

    visible_melds = np.zeros((n_rows, 34), dtype=np.uint8)
    meld_red5 = np.zeros((n_rows, 4, 3), dtype=bool)
    meld_count = np.zeros((n_rows, 4), dtype=np.uint8)
    open_meld_count = np.zeros((n_rows, 4), dtype=np.uint8)
    meld_visible_dora = np.zeros((n_rows, 4), dtype=np.uint8)
    pending_ckan_opp = np.zeros((n_rows, 3), dtype=bool)

    opp_melded_total = np.zeros((n_rows, 3, 34), dtype=np.uint8)
    opp_melded_kind = np.zeros((n_rows, 3, 5, 34), dtype=np.uint8)
    opp_called_in_meld = np.zeros((n_rows, 3, 34), dtype=np.uint8)
    opp_consumed_in_meld = np.zeros((n_rows, 3, 34), dtype=np.uint8)
    opp_called_chi_pos = np.zeros((n_rows, 3, 3, 34), dtype=bool)
    opp_kuikae_blocked = np.zeros((n_rows, 3, 34), dtype=bool)

    f2t = _FACE_TO_TYPE
    dnext = _DORA_NEXT
    idx = 0

    for r, buf in enumerate(payloads):
        is_call_resp_row = bool(phases[r] == 2) if phases is not None else False
        pos = 0
        end = len(buf)
        slot = 0
        g_disc = 0
        c_melds = [0, 0, 0, 0]
        awaiting_post = [False, False, False, False]
        before_riichi: list[list[bool]] = [[], [], [], []]
        rivers: list[list[list[Any]]] = [[], [], [], []]
        melds: list[list[list[Any]]] = [[], [], [], []]
        r_disc = [0, 0, 0, 0]
        r_riichi_at = [-1, -1, -1, -1]
        r_streak = [0, 0, 0, 0]
        r_dslm = [0, 0, 0, 0]
        r_plms = [0, 0, 0, 0]
        r_dora_n = 0
        pend_kan_s = -1
        pend_kan_mk = -1
        pend_kan_tlist = None

        cnt_r = count[r]
        hc_r = hand_cut[r]
        dc_r = draw_cut[r]
        ep_r = earliest_personal[r]
        lp_r = latest_personal[r]
        eg_r = earliest_global[r]
        lg_r = latest_global[r]
        aor_r = after_own_riichi[r]
        par_r = passed_after_riichi[r]
        sl_r = since_last[r]
        phc_r = passed_hand_chg[r]
        ppr_r = passed_pre_riichi[r]
        bfm_r = before_first_meld[r]
        afm_r = after_first_meld[r]
        alm_r = after_last_meld[r]

        while pos < end:
            b0 = buf[pos]
            if need_events_tensor:
                ev_row[idx] = r
                ev_slot[idx] = slot
                ev_b0[idx] = b0
            if b0 < 0x80:
                if b0 < 0x04:
                    pend_kan_s = -1
                elif b0 >= 0x40:
                    f = b0 & 0x3F
                    if f >= 37:
                        raise ValueError(f"invalid dora face in v4 event opcode: {f}")
                    t = f2t[f]
                    dora_ind[r, t] += 1
                    dora_cnt[r, dnext[t]] += 1
                    r_dora_n += 1
                    if f >= 34:
                        ind_red5[r, f - 34] = True
                elif b0 >= 0x0C:
                    raise ValueError(f"invalid 1-byte v4 event opcode: {b0:#x}")
                pos += 1
            elif b0 < 0xC0:
                pend_kan_s = -1
                if pos + 2 > end:
                    raise ValueError("truncated discard event opcode")
                f = buf[pos + 1]
                if f >= 37:
                    raise ValueError("invalid discard face in v4 event opcode")
                if need_events_tensor:
                    ev_b1[idx] = f
                s = (b0 >> 3) & 3
                orig = (b0 >> 1) & 3
                decl_r = (b0 & 1) != 0
                t = f2t[f]
                p_idx = r_disc[s]
                g_idx = g_disc
                r_disc[s] = p_idx + 1
                g_disc = g_idx + 1

                rivers[s].append([f, False])
                cnt_r[s, t] += 1
                if ep_r[s, t] == 0:
                    ep_r[s, t] = p_idx + 1
                lp_r[s, t] = p_idx + 1
                if eg_r[s, t] == 0:
                    eg_r[s, t] = g_idx + 1
                lg_r[s, t] = g_idx + 1

                if f >= 34:
                    su = f - 34
                    river_red5[r, s, su] = True
                    if orig == 0:
                        river_red5_hand[r, s, su] = True

                if c_melds[s] == 0:
                    bfm_r[s, t] = True
                else:
                    afm_r[s, t] = True
                    alm_r[s, t] = True
                    r_dslm[s] += 1
                    if orig == 1:
                        r_plms[s] += 1
                    else:
                        r_plms[s] = 0

                if awaiting_post[s]:
                    last_meld_discard[r, s] = t
                    awaiting_post[s] = False

                if decl_r:
                    ppr_r[s] = phc_r[s]

                if orig == 0:
                    hc_r[s, t] = True
                    r_streak[s] = 0
                    phc_r[s] = False
                elif orig == 1:
                    dc_r[s, t] = True
                    r_streak[s] += 1
                else:
                    r_streak[s] = 0
                    phc_r[s] = False

                if r_riichi_at[s] >= 0:
                    aor_r[s, t] = True
                if decl_r:
                    r_riichi_at[s] = p_idx
                    riichi_tile[r, s] = t
                    riichi_tsumogiri[r, s] = orig == 1
                elif r_riichi_at[s] < 0:
                    if orig == 0:
                        last_hand[r, s] = t
                    before_riichi[s].append(orig == 1)

                sl_r[s] = False
                has_later_turn_act = False
                if is_call_resp_row:
                    scan_p = pos + 2
                    while scan_p < end:
                        nb0 = buf[scan_p]
                        if nb0 < 0x04 or nb0 >= 0x80:
                            has_later_turn_act = True
                            break
                        scan_p += 1
                if not (is_call_resp_row and not has_later_turn_act):
                    for o in range(4):
                        if o != s:
                            if r_riichi_at[o] >= 0:
                                par_r[o, t] = True
                            sl_r[o, t] = True
                            phc_r[o, t] = True
                pos += 2
            else:
                if pos + 2 > end:
                    raise ValueError("truncated meld event header")
                b1 = buf[pos + 1]
                nt = b1 & 0x0F
                mk = b0 & 7
                src = b1 >> 4
                if pos + 2 + nt > end or mk >= 5 or src > 4:
                    raise ValueError("invalid or truncated v4 meld event opcode")
                s = (b0 >> 4) & 3
                is_kan_decl = ((b0 >> 3) & 1) != 0
                raw_tlist = list(buf[pos + 2 : pos + 2 + nt])
                has_no_called = bool(mk in (0, 1, 2) and nt > 0 and (raw_tlist[0] & 0x80))
                tlist = [raw_tlist[0] & 0x7F, *raw_tlist[1:]] if has_no_called else raw_tlist
                if any(f >= 37 for f in tlist):
                    raise ValueError("invalid meld tile face in v4 event opcode")
                if need_events_tensor:
                    ev_b1[idx] = b1
                    has_red = False
                    for f in tlist:
                        meld_ev_idx.append(idx)
                        meld_faces.append(f)
                        if f >= 34:
                            has_red = True
                    if has_red:
                        meld_has_red_ev.append(idx)
                    pf = None
                    if mk in (0, 1, 2) and nt > 0 and not has_no_called:
                        pf = tlist[0]
                    elif mk == 3 and nt > 0:
                        pf = tlist[-1]
                    if pf is not None:
                        meld_pf_ev.append(idx)
                        meld_pf_face.append(pf)
                        if pf >= 34:
                            meld_pf_red_ev.append(idx)
                        if mk == 0:
                            min_t = min(f2t[f] for f in tlist)
                            role = min(2, f2t[pf] - min_t)
                            meld_chi_ev.append(idx)
                            meld_chi_role.append(role)
                if not is_kan_decl:
                    pend_kan_s = -1
                    phc_r[s] = False
                    if mk != 3:
                        c_melds[s] += 1
                    g_mark = g_disc if g_disc > 0 else 1
                    if first_meld_global[r, s] == 0:
                        first_meld_global[r, s] = g_mark
                    last_meld_global[r, s] = g_mark
                    alm_r[s] = False
                    r_dslm[s] = 0
                    r_plms[s] = 0
                    if mk in (0, 1):
                        awaiting_post[s] = True
                    if mk in (0, 1, 2):
                        if has_no_called:
                            if src < 4 and tlist:
                                for entry in reversed(rivers[src]):
                                    if not entry[1] and entry[0] in tlist:
                                        entry[1] = True
                                        break
                            melds[s].append([mk, tlist, None])
                        else:
                            if len(tlist) == 0:
                                raise ValueError("empty tile list in open meld event")
                            called = tlist[0]
                            if src < 4:
                                for entry in reversed(rivers[src]):
                                    if entry[0] == called and not entry[1]:
                                        entry[1] = True
                                        break
                            melds[s].append([mk, tlist, 0])
                    elif mk == 4:
                        melds[s].append([mk, tlist, None])
                    else:
                        if len(tlist) == 0:
                            raise ValueError("empty tile list in AddedKan meld event")
                        added = tlist[-1]
                        added_t = f2t[added]
                        for o in range(4):
                            if o != s:
                                if r_riichi_at[o] >= 0:
                                    par_r[o, added_t] = True
                                sl_r[o, added_t] = True
                                phc_r[o, added_t] = True
                        for m_entry in melds[s]:
                            if m_entry[0] == 1 and f2t[m_entry[1][0]] == added_t:
                                m_entry[0] = 3
                                m_entry[1] = m_entry[1] + [added]
                                break
                elif mk in (3, 4):
                    pend_kan_s = s
                    pend_kan_mk = mk
                    pend_kan_tlist = tlist
                else:
                    pend_kan_s = -1
                pos += 2 + nt
            idx += 1
            slot += 1

        row_lens[r] = slot
        dora_ind_len[r] = r_dora_n
        for s in range(4):
            discards[r, s] = r_disc[s]
            riichi_at[r, s] = r_riichi_at[s]
            streak[r, s] = r_streak[s]
            discards_since_last_meld[r, s] = r_dslm[s]
            post_last_meld_streak[r, s] = r_plms[s]
            br = before_riichi[s][-6:]
            if br:
                recent_rate[r, s] = sum(br) / float(len(br))
                recent_fill[r, s] = len(br) / 6.0
            for rf, claimed in rivers[s]:
                if not claimed:
                    unclaimed_river_cnt[r, f2t[rf]] += 1
                    if rf >= 34:
                        unclaimed_river_red5[r, s, rf - 34] = True
            s_melds = melds[s]
            meld_count[r, s] = len(s_melds)
            open_cnt = 0
            vis_dora = 0
            for mi, (mk, mtiles, c_idx) in enumerate(s_melds):
                if mk != 4:
                    open_cnt += 1
                is_last = mi + 1 == len(s_melds)
                for ti, mf in enumerate(mtiles):
                    mt = f2t[mf]
                    visible_melds[r, mt] += 1
                    vis_dora += int(dora_cnt[r, mt])
                    if mf >= 34:
                        meld_red5[r, s, mf - 34] = True
                        vis_dora += 1
                    if s > 0:
                        oi = s - 1
                        opp_melded_total[r, oi, mt] += 1
                        opp_melded_kind[r, oi, mk, mt] += 1
                        if c_idx == ti:
                            opp_called_in_meld[r, oi, mt] += 1
                        else:
                            opp_consumed_in_meld[r, oi, mt] += 1
                if s > 0 and c_idx is not None and c_idx < len(mtiles):
                    oi = s - 1
                    ct = f2t[mtiles[c_idx]]
                    if mk == 0:
                        min_t = min(f2t[f] for f in mtiles)
                        role = min(2, ct - min_t)
                        opp_called_chi_pos[r, oi, role, ct] = True
                        if is_last:
                            opp_kuikae_blocked[r, oi, ct] = True
                            if role == 0 and (min_t % 9) + 3 <= 8:
                                opp_kuikae_blocked[r, oi, min_t + 3] = True
                            elif role == 2 and (min_t % 9) >= 1:
                                opp_kuikae_blocked[r, oi, min_t - 1] = True
                    elif mk == 1 and is_last:
                        opp_kuikae_blocked[r, oi, ct] = True
            open_meld_count[r, s] = open_cnt
            meld_visible_dora[r, s] = vis_dora

        if is_call_resp_row and pend_kan_s >= 0 and pend_kan_tlist:
            extra_faces = None
            if pend_kan_mk == 4:
                extra_faces = pend_kan_tlist
                if pend_kan_s > 0:
                    pending_ckan_opp[r, pend_kan_s - 1] = True
            elif pend_kan_mk == 3:
                tgt_t = f2t[pend_kan_tlist[0]]
                pon_tiles = None
                for m_entry in melds[pend_kan_s]:
                    if m_entry[0] == 1 and m_entry[1] and f2t[m_entry[1][0]] == tgt_t:
                        pon_tiles = list(m_entry[1])
                        break
                if pon_tiles is not None:
                    extra_faces = []
                    for kf in pend_kan_tlist:
                        if kf in pon_tiles:
                            pon_tiles.remove(kf)
                        else:
                            extra_faces.append(kf)
                else:
                    extra_faces = [pend_kan_tlist[-1]]
            if extra_faces:
                for ef in extra_faces:
                    et = f2t[ef]
                    visible_melds[r, et] += 1
                    meld_visible_dora[r, pend_kan_s] += int(dora_cnt[r, et])
                    if ef >= 34:
                        meld_red5[r, pend_kan_s, ef - 34] = True
                        meld_visible_dora[r, pend_kan_s] += 1

    events_out = None
    valid_out = None
    if need_events_tensor:
        width = max(1, int(row_lens.max())) if n_rows else 1
        events_out = np.zeros((n_rows, width, 104), dtype=np.float16)
        valid_out = np.arange(width)[None, :] < row_lens[:, None]
        if idx > 0:
            er = ev_row[:idx]
            es = ev_slot[:idx]
            b0 = ev_b0[:idx]
            b1 = ev_b1[:idx]

            m = b0 < 0x04
            if m.any():
                events_out[er[m], es[m], b0[m]] = 1.0
                events_out[er[m], es[m], 4] = 1.0
            m = (b0 >= 0x04) & (b0 < 0x08)
            if m.any():
                events_out[er[m], es[m], b0[m] & 3] = 1.0
                events_out[er[m], es[m], 7] = 1.0
            m = (b0 >= 0x08) & (b0 < 0x0C)
            if m.any():
                events_out[er[m], es[m], b0[m] & 3] = 1.0
                events_out[er[m], es[m], 8] = 1.0
            m = (b0 >= 0x40) & (b0 < 0x80)
            if m.any():
                events_out[er[m], es[m], 9] = 1.0
                events_out[er[m], es[m], 10 + (b0[m] & 0x3F)] = 1.0
            m = (b0 >= 0x80) & (b0 < 0xC0)
            if m.any():
                bm = b0[m]
                rm, sm = er[m], es[m]
                events_out[rm, sm, (bm >> 3) & 3] = 1.0
                events_out[rm, sm, 5] = 1.0
                events_out[rm, sm, 10 + b1[m]] = 1.0
                events_out[rm, sm, 47 + ((bm >> 1) & 3)] = 1.0
                ri = (bm & 1) != 0
                if ri.any():
                    events_out[rm[ri], sm[ri], 97] = 1.0
            m = b0 >= 0xC0
            if m.any():
                bm = b0[m]
                b1m = b1[m]
                rm, sm = er[m], es[m]
                events_out[rm, sm, (bm >> 4) & 3] = 1.0
                events_out[rm, sm, 6] = 1.0
                events_out[rm, sm, 92 + (bm & 7)] = 1.0
                kd = ((bm >> 3) & 1) != 0
                if kd.any():
                    events_out[rm[kd], sm[kd], 98] = 1.0
                src = b1m >> 4
                hs = src < 4
                if hs.any():
                    events_out[rm[hs], sm[hs], 50 + src[hs]] = 1.0
                    events_out[rm[hs], sm[hs], 91] = 1.0
                if meld_ev_idx:
                    mi = np.asarray(meld_ev_idx, dtype=np.int32)
                    mf = np.asarray(meld_faces, dtype=np.int32)
                    np.add.at(events_out, (er[mi], es[mi], 54 + mf), np.float16(0.25))
                if meld_pf_ev:
                    pi = np.asarray(meld_pf_ev, dtype=np.int32)
                    pf = np.asarray(meld_pf_face, dtype=np.int32)
                    events_out[er[pi], es[pi], 10 + pf] = 1.0
                if meld_chi_ev:
                    ci = np.asarray(meld_chi_ev, dtype=np.int32)
                    cr = np.asarray(meld_chi_role, dtype=np.int32)
                    events_out[er[ci], es[ci], 99 + cr] = 1.0
                if meld_pf_red_ev:
                    pri = np.asarray(meld_pf_red_ev, dtype=np.int32)
                    events_out[er[pri], es[pri], 102] = 1.0
                if meld_has_red_ev:
                    hri = np.asarray(meld_has_red_ev, dtype=np.int32)
                    events_out[er[hri], es[hri], 103] = 1.0

    state = dict(
        count=count,
        hand_cut=hand_cut,
        draw_cut=draw_cut,
        earliest_personal=earliest_personal,
        latest_personal=latest_personal,
        earliest_global=earliest_global,
        latest_global=latest_global,
        after_own_riichi=after_own_riichi,
        passed_after_riichi=passed_after_riichi,
        since_last=since_last,
        passed_hand_chg=passed_hand_chg,
        passed_pre_riichi=passed_pre_riichi,
        before_first_meld=before_first_meld,
        after_first_meld=after_first_meld,
        after_last_meld=after_last_meld,
        river_red5=river_red5,
        river_red5_hand=river_red5_hand,
        unclaimed_river_red5=unclaimed_river_red5,
        unclaimed_river_cnt=unclaimed_river_cnt,
        discards=discards,
        riichi_at=riichi_at,
        riichi_tile=riichi_tile,
        riichi_tsumogiri=riichi_tsumogiri,
        last_hand=last_hand,
        last_meld_discard=last_meld_discard,
        streak=streak,
        recent_rate=recent_rate,
        recent_fill=recent_fill,
        first_meld_global=first_meld_global,
        last_meld_global=last_meld_global,
        discards_since_last_meld=discards_since_last_meld,
        post_last_meld_streak=post_last_meld_streak,
        dora_ind=dora_ind,
        dora_cnt=dora_cnt,
        dora_ind_len=dora_ind_len,
        ind_red5=ind_red5,
        visible_melds=visible_melds,
        meld_red5=meld_red5,
        meld_count=meld_count,
        open_meld_count=open_meld_count,
        meld_visible_dora=meld_visible_dora,
        pending_ckan_opp=pending_ckan_opp,
        opp_melded_total=opp_melded_total,
        opp_melded_kind=opp_melded_kind,
        opp_called_in_meld=opp_called_in_meld,
        opp_consumed_in_meld=opp_consumed_in_meld,
        opp_called_chi_pos=opp_called_chi_pos,
        opp_kuikae_blocked=opp_kuikae_blocked,
    )
    return events_out, valid_out, state


def decode_events_v4_batch(payloads) -> tuple[np.ndarray, np.ndarray]:
    """Decode compact v4 opcode payloads into `(N, max_len, 104)` float16 and `(N, max_len)` bool."""
    events, valid, _ = _decode_events_and_state(payloads, need_events_tensor=True)
    return events, valid


class CompactV4Codec:
    """Bit-exact encoder/decoder for `CompactV4` Mahjong dataset caches.

    Supports pure-NumPy output (`as_torch=False`, default — zero PyTorch dependency!)
    as well as zero-copy stride-0 PyTorch tensor views (`as_torch=True`).
    """

    def __init__(self) -> None:
        self.layout = compact_v4_layout()

    def encode(
        self, values: dict[str, Any], *, verify_roundtrip: bool = True
    ) -> tuple[np.ndarray, list[bytes], list[bytes]]:
        """Encode a batch dict (NumPy arrays or PyTorch tensors) into `(headers, var_blobs, ev_blobs)`."""

        def arr(name: str, dtype: Any = None) -> np.ndarray:
            return _to_numpy(values[name], dtype)

        tiles = arr("tiles", np.float16)
        global_ctx = arr("global_ctx", np.float16)
        opp_ctx = arr("opp_ctx", np.float16)
        prefix = arr("prefix", np.float16)
        events = arr("events", np.float16)
        event_valid = arr("event_valid", bool)
        unknown_red = arr("unknown_red", bool)
        candidates = arr("candidates", np.float16)
        candidate_valid = arr("candidate_valid", bool)
        ron_target = arr("ron_target", bool)
        ron_valid = arr("ron_valid", bool)
        count_target = arr("count_target", np.uint8)
        count_valid = arr("count_valid", bool)
        wait_target = arr("wait_target", bool)
        wait_valid = arr("wait_valid", bool)
        tenpai_target = arr("tenpai_target", bool)
        tenpai_valid = arr("tenpai_valid", bool)
        shanten_target = arr("shanten_target", np.uint8)
        shanten_valid = arr("shanten_valid", bool)
        base_win_target = arr("base_win_target", bool)
        base_win_valid = arr("base_win_valid", bool)
        yaku_target = arr("yaku_target", bool)
        yaku_valid = arr("yaku_valid", bool)
        shape_target = arr("shape_target", bool)
        shape_valid = arr("shape_valid", bool)
        han_t = arr("han_target", np.uint8)
        han_valid = arr("han_valid", bool)
        fu_t = arr("fu_target", np.uint8)
        fu_valid = arr("fu_valid", bool)
        inv_prob = arr("inverse_probability", np.float32)

        n_rows = len(tiles)
        if n_rows < 1:
            raise ValueError("empty batch")
        if tiles.shape[1:] != (3, 34, 92) or global_ctx.shape[1:] != (36,) or opp_ctx.shape[1:] != (3, 36):
            raise ValueError("invalid defense-v6 tensor shape")
        if (
            not np.isfinite(tiles).all()
            or not np.isfinite(global_ctx).all()
            or not np.isfinite(opp_ctx).all()
            or not np.isfinite(inv_prob).all()
        ):
            raise ValueError("nonfinite defense-v6 feature or inverse_probability")
        if (
            np.any(prefix[:, :518] != 0)
            or np.signbit(prefix).any()
            or not np.isin(prefix[:, 518], [0.0, 1.0]).all()
        ):
            raise ValueError("nonempty/truncated history prefix cannot be omitted in CompactV4")
        if (
            (shanten_target > 8).any()
            or (count_target > 4).any()
            or (han_t > 13).any()
            or (fu_t >= len(FU_CLASSES)).any()
        ):
            raise ValueError("shanten/count/han/fu target out of legal reader-v3 domain")

        ev_blobs = encode_events_v4_batch(events, event_valid)

        cand_widths = candidate_valid.sum(1).astype(np.int64)
        is_call_window = global_ctx[:, 20] != 0
        if ((cand_widths == 0) & ~is_call_window).any() or (cand_widths > 74).any():
            raise ValueError("invalid candidate width")
        if not np.array_equal(candidate_valid, np.arange(candidate_valid.shape[1])[None, :] < cand_widths[:, None]):
            raise ValueError("candidate_valid must be a contiguous valid prefix")
        if candidate_valid.any():
            valid_cands = candidates[candidate_valid]
            if ((valid_cands[:, :34] == 1.0).sum(1) != 1).any():
                raise ValueError("candidate must have one-hot tile type")
        cand_tt = candidates[:, :, :34].argmax(-1)
        cand_is_red = candidates[:, :, 34] != 0.0
        if (cand_is_red & candidate_valid & (_RED_TYPE_TO_FACE[cand_tt] < 0)).any():
            raise ValueError("red flag on non-five candidate")
        cand_face = np.where(cand_is_red, _RED_TYPE_TO_FACE[cand_tt], cand_tt)
        cand_codes = (cand_face | ((candidates[:, :, 35] != 0.0).astype(np.int16) << 6)).astype(np.uint8)

        if not (count_valid.all() and wait_valid.all() and tenpai_valid.all() and base_win_valid.all()):
            raise ValueError("CompactV4 requires fully verified count/wait/tenpai/base_win masks")
        if ((tenpai_target != (shanten_target == 0)) & shanten_valid).any():
            raise ValueError("tenpai_target differs from shanten_target == 0 on verified shanten")
        if ((shanten_target != 0) & ~shanten_valid).any():
            raise ValueError("nonzero shanten_target outside shanten_valid")
        ron_present = ron_valid.reshape(n_rows, -1).any(1)
        expected_rv = np.broadcast_to(
            np.where(ron_present[:, None, None], candidate_valid[:, :, None], False), ron_valid.shape
        )
        if not np.array_equal(ron_valid, expected_rv):
            raise ValueError("ron_valid must be all-false or broadcast(candidate_valid)")
        if (ron_target & ~ron_valid).any():
            raise ValueError("positive ron_target outside ron_valid")
        if not np.array_equal(yaku_valid, np.broadcast_to(base_win_target[..., None], yaku_valid.shape)):
            raise ValueError("yaku_valid differs from base_win_target")
        if not np.array_equal(han_valid, base_win_target):
            raise ValueError("reader-v3 han_valid must equal base_win_target")
        if (fu_valid & (~base_win_target | (han_t > 4))).any():
            raise ValueError("reader-v3 fu_valid outside base_win_target & (han <= 4)")
        if not np.array_equal(shape_valid, np.broadcast_to(shape_valid[..., :1], shape_valid.shape)):
            raise ValueError("shape_valid differs across shape axis")
        if (shape_target & ~shape_valid).any() or (yaku_target & ~yaku_valid).any():
            raise ValueError("positive shape/yaku label outside valid mask")
        if ((han_t != 0) & ~han_valid).any() or ((han_t == 0) & han_valid).any():
            raise ValueError("han_target zero/nonzero mismatch with han_valid")
        if ((fu_t != 0) & ~fu_valid).any():
            raise ValueError("nonzero fu_target outside fu_valid")

        headers = np.zeros(n_rows, dtype=HEADER_V4_DTYPE)
        prefix_inc = prefix[:, 518] != 0
        red_codes = (
            unknown_red[:, 0].astype(np.uint8)
            | (unknown_red[:, 1].astype(np.uint8) << 1)
            | (unknown_red[:, 2].astype(np.uint8) << 2)
        )
        domain_ml = (global_ctx[:, 19] != 0).astype(np.uint8)
        phase = np.where(is_call_window, 2, np.where(global_ctx[:, 21] != 0, 1, 0)).astype(np.uint8)
        headers["flags"] = (
            (prefix_inc.astype(np.uint8) & 1)
            | (ron_present.astype(np.uint8) << 1)
            | (red_codes << 2)
            | (domain_ml << 5)
            | (phase << 6)
        )

        round_wind = global_ctx[:, 0:4].argmax(-1).astype(np.uint16)
        kyoku_m1 = global_ctx[:, 4:8].argmax(-1).astype(np.uint16)
        self_is_dealer = global_ctx[:, 27] != 0
        dealer = np.where(self_is_dealer, 0, 1 + opp_ctx[:, :, 9].argmax(-1)).astype(np.uint16)
        live_wall = np.rint(global_ctx[:, 14].astype(np.float32) * 70.0).astype(np.int32)
        if (live_wall < 0).any() or (live_wall > 70).any():
            raise ValueError("live_wall out of 0..70 domain")
        under_30k = (global_ctx[:, 18] != 0).astype(np.uint16)
        self_rank = global_ctx[:, 29:33].argmax(-1).astype(np.uint16)
        headers["round_info"] = (
            round_wind
            | (kyoku_m1 << 2)
            | (dealer << 4)
            | (live_wall.astype(np.uint16) << 6)
            | (under_30k << 13)
            | (self_rank << 14)
        )

        honba = np.rint(global_ctx[:, 11].astype(np.float32) * 5.0).astype(np.int32)
        sticks = np.rint(global_ctx[:, 12].astype(np.float32) * 5.0).astype(np.int32)
        if (honba < 0).any() or (honba > 10).any() or (sticks < 0).any() or (sticks > 10).any():
            raise ValueError("honba or riichi_sticks out of 0..10 clamped domain")
        headers["honba"] = honba.astype(np.uint8)
        headers["riichi_sticks"] = sticks.astype(np.uint8)
        headers["pot_bonus_norm"] = global_ctx[:, 13]

        own_r5 = tiles[:, 0, _RED_FIVE_TYPES, 87] != 0
        self_riichi = np.where(global_ctx[:, 22] != 0, 2, np.where(global_ctx[:, 23] != 0, 1, 0)).astype(np.uint8)
        self_open = (global_ctx[:, 26] != 0).astype(np.uint8)
        headers["self_flags"] = (
            own_r5[:, 0].astype(np.uint8)
            | (own_r5[:, 1].astype(np.uint8) << 1)
            | (own_r5[:, 2].astype(np.uint8) << 2)
            | (self_riichi << 3)
            | (self_open << 5)
        )

        opp_riichi = opp_ctx[:, :, 0:3].argmax(-1).astype(np.uint8)
        opp_rank = opp_ctx[:, :, 18:22].argmax(-1).astype(np.uint8)
        top_dealer = (opp_ctx[:, :, 28] != 0).astype(np.uint8)
        headers["opp_meta"] = (
            opp_riichi
            | (opp_rank << 2)
            | (shanten_valid.astype(np.uint8) << 4)
            | (tenpai_target.astype(np.uint8) << 5)
            | (top_dealer << 6)
        )
        headers["shanten"] = shanten_target
        headers["inverse_probability"] = inv_prob

        own_hand_cnt = np.rint(tiles[:, 0, :, 22].astype(np.float32) * 4.0).astype(np.int32)
        if (own_hand_cnt < 0).any() or (own_hand_cnt > 4).any():
            raise ValueError("own_hand tile counts out of 0..4 domain")
        headers["own_hand_packed"] = _pack_3bit_34(own_hand_cnt.astype(np.uint8))
        headers["self_score_norm"] = global_ctx[:, 28]
        headers["opp_score_block"] = opp_ctx[:, :, _SCORE_COLS]
        if "completed_hands" in values:
            ch_arr = arr("completed_hands", np.uint8)
            if ch_arr.shape != (n_rows,):
                raise ValueError("completed_hands must have shape [N]")
            headers["completed_hands"] = ch_arr
        else:
            headers["completed_hands"] = np.uint8(255)
        if "opp_hist" in values:
            headers["opp_hist_packed"] = pack_opp_hist_21(values["opp_hist"])
        else:
            headers["opp_hist_packed"] = np.float16(0.0)

        ct_flat = count_target.reshape(n_rows, 102)
        cmask_all = ct_flat != 0
        cmask_packed = np.packbits(cmask_all, axis=1, bitorder="little")
        wait_flat = wait_target.reshape(n_rows, 102)
        shape_v_flat = shape_valid[..., 0].reshape(n_rows, 111)
        shape_m7_all = np.packbits(shape_target.reshape(n_rows, 111, 7), axis=-1, bitorder="little")[..., 0]

        def _pack_bool_slots(mat_b: np.ndarray) -> list[bytes]:
            rr, cc = np.nonzero(mat_b)
            grouped = [b""] * n_rows
            if len(rr):
                vals = cc.astype(np.uint8)
                st_idx = np.r_[0, np.flatnonzero(np.diff(rr)) + 1]
                sp_idx = np.r_[st_idx[1:], len(rr)]
                for a, z in zip(st_idx.tolist(), sp_idx.tolist()):
                    grouped[int(rr[a])] = vals[a:z].tobytes()
            return grouped

        wait_grp = _pack_bool_slots(wait_flat)

        ron_grp = [b""] * n_rows
        ron_flat = ron_target.reshape(n_rows, -1)
        rr, cc = np.nonzero(ron_flat)
        if len(rr):
            rvals = cc.astype(np.uint8)
            st_idx = np.r_[0, np.flatnonzero(np.diff(rr)) + 1]
            sp_idx = np.r_[st_idx[1:], len(rr)]
            for a, z in zip(st_idx.tolist(), sp_idx.tolist()):
                ron_grp[int(rr[a])] = rvals[a:z].tobytes()

        ct_vals_grp = [b""] * n_rows
        rr, cc = np.nonzero(cmask_all)
        if len(rr):
            vals = (ct_flat[rr, cc] - 1).astype(np.uint8)
            st_idx = np.r_[0, np.flatnonzero(np.diff(rr)) + 1]
            sp_idx = np.r_[st_idx[1:], len(rr)]
            for a, z in zip(st_idx.tolist(), sp_idx.tolist()):
                seg = vals[a:z]
                rem = len(seg) & 3
                if rem:
                    seg = np.pad(seg, (0, 4 - rem))
                q = seg.reshape(-1, 4)
                packed = q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)
                ct_vals_grp[int(rr[a])] = packed.tobytes()

        sh_grp = [b""] * n_rows
        rr, cc = np.nonzero(shape_v_flat)
        if len(rr):
            pairs = np.empty((len(rr), 2), dtype=np.uint8)
            pairs[:, 0] = cc.astype(np.uint8)
            pairs[:, 1] = shape_m7_all[rr, cc]
            st_idx = np.r_[0, np.flatnonzero(np.diff(rr)) + 1]
            sp_idx = np.r_[st_idx[1:], len(rr)]
            for a, z in zip(st_idx.tolist(), sp_idx.tolist()):
                sh_grp[int(rr[a])] = pairs[a:z].tobytes()

        bw_flat = base_win_target.reshape(n_rows, 222)
        win_r, win_s = np.nonzero(bw_flat)
        win_by_row: list[tuple[int, bytes] | None] = [None] * n_rows
        if len(win_r):
            yaku_sel = yaku_target.reshape(n_rows, 222, 35)[win_r, win_s]
            yaku_packed = np.packbits(yaku_sel, axis=1, bitorder="little")
            han_sel = han_t.reshape(n_rows, 222)[win_r, win_s]
            fu_v_sel = fu_valid.reshape(n_rows, 222)[win_r, win_s]
            fu_t_sel = fu_t.reshape(n_rows, 222)[win_r, win_s]
            fu_code = np.where(fu_v_sel, fu_t_sel, np.uint8(7)).astype(np.uint8)
            yaku_packed[:, 4] |= fu_code << 5
            win_recs = np.empty((len(win_r), 7), dtype=np.uint8)
            win_recs[:, 0] = win_s.astype(np.uint8)
            win_recs[:, 1] = han_sel
            win_recs[:, 2:7] = yaku_packed
            starts = np.r_[0, np.flatnonzero(np.diff(win_r)) + 1]
            stops = np.r_[starts[1:], len(win_r)]
            for a, z in zip(starts.tolist(), stops.tolist()):
                win_by_row[int(win_r[a])] = (z - a, win_recs[a:z].tobytes())

        cmask_bytes = cmask_packed.tobytes()
        cand_bytes = cand_codes.tobytes()
        cand_stride = cand_codes.shape[1]
        cand_widths_list = cand_widths.tolist()

        var_blobs: list[bytes] = [b""] * n_rows
        for i in range(n_rows):
            b = bytearray()
            w = cand_widths_list[i]
            b.append(w)
            if w:
                b.extend(cand_bytes[i * cand_stride : i * cand_stride + w])
            g = ron_grp[i]
            b.append(len(g))
            b.extend(g)
            b.extend(cmask_bytes[i * 13 : (i + 1) * 13])
            b.extend(ct_vals_grp[i])
            g = wait_grp[i]
            b.append(len(g))
            b.extend(g)
            g = sh_grp[i]
            b.append(len(g) // 2)
            b.extend(g)
            wg = win_by_row[i]
            if wg is not None:
                b.append(wg[0])
                b.extend(wg[1])
            else:
                b.append(0)
            var_blobs[i] = bytes(b)

        if verify_roundtrip:
            restored = self.decode(headers, var_blobs, ev_blobs, compact=True, as_torch=False)
            for name, item in self.layout.items():
                if name == "opp_hist" and "opp_hist" not in values:
                    expected = np.zeros((n_rows, 3, 32), dtype=np.float16)
                elif name == "completed_hands" and "completed_hands" not in values:
                    expected = np.full(n_rows, 255, dtype=np.uint8)
                else:
                    expected = arr(name, item["dtype"])
                actual = restored[name]
                if name in ("events", "event_valid", "candidates", "candidate_valid", "ron_target", "ron_valid"):
                    width = min(expected.shape[1], actual.shape[1])
                    if expected.shape[1] > width and np.any(expected[:, width:] != 0):
                        raise ValueError(f"compact v4 roundtrip truncated nonzero padding: {name}")
                    if actual.shape[1] > width and np.any(actual[:, width:] != 0):
                        raise ValueError(f"compact v4 roundtrip created nonzero padding: {name}")
                    expected, actual = expected[:, :width], actual[:, :width]
                if not np.array_equal(
                    np.ascontiguousarray(expected).view(np.uint8),
                    np.ascontiguousarray(actual).view(np.uint8),
                ):
                    raise ValueError(f"compact v4 bitwise roundtrip mismatch: {name}")

        return headers, var_blobs, ev_blobs

    def decode(
        self,
        headers: np.ndarray,
        var_blobs: list[bytes | memoryview],
        ev_blobs: list[bytes | memoryview],
        *,
        compact: bool = False,
        columns: list[str] | tuple[str, ...] | None = None,
        max_fu: int | None = None,
        as_torch: bool = False,
    ) -> dict[str, Any]:
        """Decode `CompactV4` rows into a dict of NumPy arrays (`as_torch=False`) or PyTorch tensors (`as_torch=True`)."""
        max_fu_val = (len(FU_CLASSES) - 1) if max_fu is None else int(max_fu)
        headers = np.asarray(headers, dtype=HEADER_V4_DTYPE)
        n_rows = len(headers)
        if n_rows < 1 or len(var_blobs) != n_rows or ev_blobs is None or len(ev_blobs) != n_rows:
            raise ValueError("header/var/events row count mismatch")
        selected = set(self.layout if columns is None else columns)
        if not selected or not selected <= set(self.layout):
            raise ValueError("unknown CompactV4 column")

        flags = headers["flags"]
        phase = (flags >> 6) & 3
        need_events_tensor = bool(selected & {"events", "event_valid"})
        need_tiles = "tiles" in selected
        need_global = "global_ctx" in selected
        need_opp = "opp_ctx" in selected
        need_count_support = "count_support" in selected
        need_ev_state = need_events_tensor or need_tiles or need_global or need_opp or need_count_support
        if need_ev_state:
            events_out, ev_valid_out, st = _decode_events_and_state(
                ev_blobs, need_events_tensor=need_events_tensor, phases=phase
            )
        else:
            events_out = ev_valid_out = st = None

        prefix_inc = (flags & 1) != 0
        ron_present = ((flags >> 1) & 1) != 0
        unknown_red = ((flags[:, None] >> np.array([2, 3, 4], dtype=np.uint8)) & 1) != 0
        domain_ml = ((flags >> 5) & 1) != 0

        ri = headers["round_info"]
        round_w = (ri & 3).astype(np.int64)
        kyoku_m1 = ((ri >> 2) & 3).astype(np.int64)
        dealer = ((ri >> 4) & 3).astype(np.int64)
        live_w = ((ri >> 6) & 0x7F).astype(np.int64)
        under_30k = ((ri >> 13) & 1) != 0
        self_rank = ((ri >> 14) & 3).astype(np.int64)

        sf = headers["self_flags"]
        own_hand_red5 = ((sf[:, None] >> np.array([0, 1, 2], dtype=np.uint8)) & 1) != 0
        self_riichi = ((sf >> 3) & 3).astype(np.int64)
        self_is_open = ((sf >> 5) & 1) != 0

        om = headers["opp_meta"]
        opp_riichi = (om & 3).astype(np.int64)
        opp_rank = ((om >> 2) & 3).astype(np.int64)
        shanten_valid_arr = ((om >> 4) & 1) != 0
        tenpai_target_arr = ((om >> 5) & 1) != 0
        all_last_top_dealer = ((om >> 6) & 1) != 0

        if need_tiles or need_count_support:
            own_hand_cnt = _unpack_3bit_34(headers["own_hand_packed"])
            pub_vis = st["dora_ind"] + st["unclaimed_river_cnt"] + st["visible_melds"]
            unseen = np.clip(4 - own_hand_cnt.astype(np.int16) - pub_vis.astype(np.int16), 0, 4).astype(np.uint8)
        else:
            own_hand_cnt = pub_vis = unseen = None

        rows_idx = np.arange(n_rows)
        all_arrays: dict[str, np.ndarray] = {}

        if need_global:
            global_ctx = np.zeros((n_rows, 36), dtype=np.float16)
            global_ctx[rows_idx, round_w] = 1.0
            global_ctx[rows_idx, 4 + kyoku_m1] = 1.0
            global_ctx[:, 8] = (
                (np.minimum(round_w, 2) * 4 + kyoku_m1).astype(np.float32) / np.float32(7.0)
            ).astype(np.float16)
            is_all_last = ((round_w == 1) & (kyoku_m1 == 3)) | (round_w >= 2)
            is_south3_plus = ((round_w == 1) & (kyoku_m1 >= 2)) | (round_w >= 2)
            global_ctx[:, 9] = is_all_last
            global_ctx[:, 10] = is_south3_plus
            global_ctx[:, 11] = _DIV5[np.minimum(headers["honba"], 15)]
            global_ctx[:, 12] = _DIV5[np.minimum(headers["riichi_sticks"], 15)]
            global_ctx[:, 13] = headers["pot_bonus_norm"]
            global_ctx[:, 14] = _DIV70[live_w]
            global_ctx[:, 15] = live_w <= 16
            global_ctx[:, 16] = live_w <= 8
            global_ctx[:, 17] = _DIV5[np.minimum(st["dora_ind_len"], 15)]
            global_ctx[:, 18] = under_30k
            global_ctx[:, 19] = domain_ml
            global_ctx[:, 20] = phase == 2
            global_ctx[:, 21] = phase == 1
            self_ra = st["riichi_at"][:, 0]
            self_since_r = np.where(self_ra >= 0, np.maximum(0, st["discards"][:, 0].astype(np.int16) - self_ra), 0)
            global_ctx[:, 22] = self_riichi == 2
            global_ctx[:, 23] = self_riichi == 1
            global_ctx[:, 24] = _DIV24[self_since_r]
            global_ctx[:, 25] = _DIV4[st["meld_count"][:, 0]]
            global_ctx[:, 26] = self_is_open
            global_ctx[:, 27] = dealer == 0
            global_ctx[:, 28] = headers["self_score_norm"]
            global_ctx[rows_idx, 29 + self_rank] = 1.0
            global_ctx[:, 33] = _DIV24[st["discards"][:, 0]]
            global_ctx[:, 34] = _DIV8[np.minimum(st["streak"][:, 0], 8)]
            global_ctx[:, 35] = _DIV3[st["meld_red5"][:, 0].sum(-1)]
            all_arrays["global_ctx"] = global_ctx

        opp_m_len = st["meld_count"][:, 1:4] if (need_opp or need_count_support) else None
        opp_ra = st["riichi_at"][:, 1:4] if (need_opp or need_tiles) else None
        if need_opp:
            opp_ctx = np.zeros((n_rows, 3, 36), dtype=np.float16)
            all_riichi_active = np.concatenate([(self_riichi != 0)[:, None], opp_riichi != 0], axis=1).astype(np.int32)
            total_riichi = all_riichi_active.sum(1, keepdims=True)
            for oi in range(3):
                s = oi + 1
                opp_ctx[rows_idx, oi, opp_riichi[:, oi]] = 1.0
                opp_ctx[rows_idx, oi, 18 + opp_rank[:, oi]] = 1.0
                opp_ctx[:, oi, 9] = dealer == s
                opp_ctx[:, oi, 10] = _DIV3[total_riichi[:, 0] - all_riichi_active[:, s]]
            opp_open_len = st["open_meld_count"][:, 1:4]
            opp_disc = st["discards"][:, 1:4]
            opp_since_r = np.where(opp_ra >= 0, np.maximum(0, opp_disc.astype(np.int16) - opp_ra), 0)
            opp_ctx[:, :, 3] = _DIV4[opp_m_len]
            opp_ctx[:, :, 4] = _DIV4[opp_open_len]
            opp_ctx[:, :, 5] = _DIV24[opp_disc]
            opp_cslot_idx = np.minimum(opp_m_len + st["pending_ckan_opp"].astype(np.uint8), 4)
            opp_ctx[:, :, 6] = _CSLOTS[opp_cslot_idx]
            opp_ctx[:, :, 7] = _DIV24[opp_since_r]
            opp_ctx[:, :, 8] = _DIV8[np.minimum(st["streak"][:, 1:4], 8)]
            opp_ctx[:, :, 11] = st["opp_melded_total"][:, :, 27:34].sum(-1) > 0
            opp_ctx[:, :, 12] = st["riichi_tsumogiri"][:, 1:4]
            opp_ctx[:, :, 13] = st["recent_rate"][:, 1:4].astype(np.float16)
            opp_ctx[:, :, 14] = st["recent_fill"][:, 1:4].astype(np.float16)
            opp_ctx[:, :, _SCORE_COLS] = headers["opp_score_block"]
            opp_ctx[:, :, 28] = all_last_top_dealer
            opp_ctx[:, :, 29] = _DIV3[st["meld_red5"][:, 1:4].sum(-1)]
            opp_ctx[:, :, 30] = _DIV3[st["river_red5"][:, 1:4].sum(-1)]
            opp_ctx[:, :, 31] = np.minimum(
                st["meld_visible_dora"][:, 1:4].astype(np.float32) / np.float32(8.0), np.float32(2.0)
            ).astype(np.float16)
            opp_ctx[:, :, 32] = _DIV70[st["first_meld_global"][:, 1:4]]
            opp_ctx[:, :, 33] = _DIV70[st["last_meld_global"][:, 1:4]]
            opp_ctx[:, :, 34] = _DIV24[st["discards_since_last_meld"][:, 1:4]]
            opp_ctx[:, :, 35] = _DIV8[np.minimum(st["post_last_meld_streak"][:, 1:4], 8)]
            all_arrays["opp_ctx"] = opp_ctx

        if need_tiles:
            tiles = np.zeros((n_rows, 3, 34, 92), dtype=np.float16)
            tiles[:, :, :, 0:12] = _TILE_V6_ID_12
            for oi in range(3):
                s = oi + 1
                seat_w = (s + 4 - dealer) & 3
                tiles[rows_idx, oi, 27 + seat_w, 12] = 1.0
            tiles[rows_idx, :, 27 + round_w, 13] = 1.0
            tiles[:, :, :, 14] = _DIV4[st["dora_cnt"]][:, None, :]

            u4 = _DIV4[unseen]
            tiles[:, :, :, 15] = u4[:, None, :]
            tiles[:, :, :, 16] = (unseen == 0)[:, None, :]
            tiles[:, :, :, 17] = (unseen == 1)[:, None, :]
            for k in range(4):
                v = _NEAR_VALID[k]
                tiles[:, :, v, 18 + k] = u4[:, None, _NEAR_SRC[k][v]]
            tiles[:, :, :, 22] = _DIV4[own_hand_cnt][:, None, :]
            tiles[:, :, :, 23] = _DIV4[pub_vis][:, None, :]
            tiles[:, :, :, 24] = _DIV4[st["dora_ind"]][:, None, :]

            cnt_opp = st["count"][:, 1:4]
            tiles[:, :, :, 25] = _DIV4[cnt_opp]
            tiles[:, :, :, 26] = st["hand_cut"][:, 1:4]
            tiles[:, :, :, 27] = st["draw_cut"][:, 1:4]
            ep_opp = st["earliest_personal"][:, 1:4]
            tiles[:, :, :, 28] = _DIV24[ep_opp]
            tiles[:, :, :, 29] = (ep_opp > 0) & (ep_opp <= 6)
            tiles[:, :, :, 30] = _DIV24[st["latest_personal"][:, 1:4]]
            tiles[:, :, :, 31] = _DIV70[st["earliest_global"][:, 1:4]]
            tiles[:, :, :, 32] = _DIV70[st["latest_global"][:, 1:4]]
            tiles[:, :, :, 33] = st["after_own_riichi"][:, 1:4]
            par_opp = st["passed_after_riichi"][:, 1:4]
            tiles[:, :, :, 34] = par_opp
            tiles[:, :, :, 35] = st["since_last"][:, 1:4]
            tiles[:, :, :, 36] = st["passed_hand_chg"][:, 1:4]
            tiles[:, :, :, 37] = (opp_ra >= 0)[:, :, None] & st["passed_pre_riichi"][:, 1:4]
            tiles[:, :, :, 38] = st["before_first_meld"][:, 1:4]
            tiles[:, :, :, 39] = st["after_first_meld"][:, 1:4]
            tiles[:, :, :, 40] = st["after_last_meld"][:, 1:4]
            tot_river = st["count"].sum(1, keepdims=True)
            tiles[:, :, :, 41] = _DIV4[tot_river - cnt_opp]

            cnt_pos = cnt_opp > 0
            safe = cnt_pos | par_opp
            s0 = np.where(_SUJI_P0_VALID[None, None, :], safe[:, :, _SUJI_P0_SRC], False)
            s1 = np.where(_SUJI_P1_VALID[None, None, :], safe[:, :, _SUJI_P1_SRC], False)
            hits = s0.astype(np.int8) + s1.astype(np.int8)
            tiles[:, :, :, 42] = s0
            tiles[:, :, :, 43] = s1
            tiles[:, :, :, 44] = _IS_SUITED[None, None, :] & (hits == _SUJI_EXISTING[None, None, :])
            tiles[:, :, :, 45] = (hits > 0) & (hits < _SUJI_EXISTING[None, None, :])

            for k in range(4):
                v = _NEAR_VALID[k]
                tiles[:, :, v, 46 + k] = cnt_pos[:, :, _NEAR_SRC[k][v]]

            tiles[:, :, :, 50:57] = _OFFSET_TABLE[st["riichi_tile"][:, 1:4]]
            tiles[:, :, :, 57:64] = _OFFSET_TABLE[st["last_hand"][:, 1:4]]
            tiles[:, :, :, 64:71] = _OFFSET_TABLE[st["last_meld_discard"][:, 1:4]]

            om_tot = st["opp_melded_total"]
            tiles[:, :, :, 71] = _DIV4[om_tot]
            for k_idx in range(5):
                tiles[:, :, :, 72 + k_idx] = _DIV4[st["opp_melded_kind"][:, :, k_idx]]
            ms = np.stack(
                [
                    om_tot[:, :, 0:9].sum(-1),
                    om_tot[:, :, 9:18].sum(-1),
                    om_tot[:, :, 18:27].sum(-1),
                    om_tot[:, :, 27:34].sum(-1),
                ],
                axis=-1,
            ).astype(np.float32)
            mt = ms.sum(-1, keepdims=True)
            ms_ratio = np.where(mt > 0, ms / np.maximum(mt, np.float32(1.0)), np.float32(0.0)).astype(np.float16)
            tiles[:, :, :, 77] = ms_ratio[:, :, _SUIT_EXPAND]

            rs = np.stack(
                [
                    cnt_opp[:, :, 0:9].sum(-1),
                    cnt_opp[:, :, 9:18].sum(-1),
                    cnt_opp[:, :, 18:27].sum(-1),
                    cnt_opp[:, :, 27:34].sum(-1),
                ],
                axis=-1,
            ).astype(np.float32)
            rt = rs.sum(-1, keepdims=True)
            rs_ratio = np.where(rt > 0, rs / np.maximum(rt, np.float32(1.0)), np.float32(0.0)).astype(np.float16)
            tiles[:, :, :, 78] = rs_ratio[:, :, _SUIT_EXPAND]
            tiles[:, :, :, 79] = _DIV4[st["visible_melds"]][:, None, :]
            tiles[:, :, :, 80] = _DIV4[st["opp_called_in_meld"]]
            tiles[:, :, :, 81] = _DIV4[st["opp_consumed_in_meld"]]
            for role in range(3):
                tiles[:, :, :, 82 + role] = st["opp_called_chi_pos"][:, :, role]
            tiles[:, :, :, 85] = st["opp_kuikae_blocked"]

            seat_vis_r5 = st["meld_red5"] | st["unclaimed_river_red5"]
            any_vis_cnt = seat_vis_r5.sum(1)
            for su, t5 in enumerate(_RED_FIVE_TYPES):
                tiles[:, :, t5, 86] = unknown_red[:, None, su]
                tiles[:, :, t5, 87] = own_hand_red5[:, None, su]
                tiles[:, :, t5, 88] = st["meld_red5"][:, 1:4, su]
                tiles[:, :, t5, 89] = st["river_red5"][:, 1:4, su]
                tiles[:, :, t5, 90] = st["river_red5_hand"][:, 1:4, su]
                other_vis = st["ind_red5"][:, None, su] | (
                    (any_vis_cnt[:, None, su] - seat_vis_r5[:, 1:4, su].astype(np.int32)) > 0
                )
                tiles[:, :, t5, 91] = other_vis
            all_arrays["tiles"] = tiles

        _var_cols = {
            "candidates",
            "candidate_valid",
            "ron_target",
            "ron_valid",
            "count_target",
            "wait_target",
            "base_win_target",
            "yaku_target",
            "yaku_valid",
            "shape_target",
            "shape_valid",
            "han_target",
            "han_valid",
            "fu_target",
            "fu_valid",
        }
        if selected & _var_cols:
            need_count_t = "count_target" in selected
            need_wait_t = "wait_target" in selected
            need_shape = bool(selected & {"shape_target", "shape_valid"})
            need_win_meta = bool(
                selected & {"base_win_target", "yaku_valid", "han_valid", "han_target", "fu_target", "fu_valid"}
            )
            need_yaku_t = "yaku_target" in selected
            need_cands = bool(selected & {"candidates", "candidate_valid", "ron_target", "ron_valid"})

            count_target = np.zeros((n_rows, 3, 34), dtype=np.uint8) if need_count_t else None
            wait_target = np.zeros((n_rows, 3, 34), dtype=bool) if need_wait_t else None
            shape_valid_37 = np.zeros((n_rows, 3, 37), dtype=bool) if need_shape else None
            shape_target = np.zeros((n_rows, 3, 37, 7), dtype=bool) if ("shape_target" in selected) else None
            base_win_target = np.zeros((n_rows, 3, 37, 2), dtype=bool) if need_win_meta else None
            yaku_target = np.zeros((n_rows, 3, 37, 2, 35), dtype=bool) if need_yaku_t else None
            han_target = np.zeros((n_rows, 3, 37, 2), dtype=np.uint8) if ("han_target" in selected) else None
            fu_target = np.zeros((n_rows, 3, 37, 2), dtype=np.uint8) if ("fu_target" in selected) else None
            fu_valid = np.zeros((n_rows, 3, 37, 2), dtype=bool) if ("fu_valid" in selected) else None

            cand_widths = np.empty(n_rows, dtype=np.int32) if need_cands else None
            cand_codes_list: list[Any] | None = [None] * n_rows if ("candidates" in selected) else None
            ron_sparse_list: list[Any] | None = [None] * n_rows if ("ron_target" in selected) else None
            cmask_buf = bytearray(n_rows * 13) if need_count_t else None
            cval_chunks: list[tuple[int, int, Any]] | None = [] if need_count_t else None
            win_coords_r: list[int] = []
            win_coords_o: list[int] = []
            win_coords_t: list[int] = []
            win_coords_m: list[int] = []
            win_yaku_bytes = bytearray()

            divmod37 = _DIVMOD_37
            divmod_win = _DIVMOD_WIN
            shape7 = _SHAPE7_TABLE
            popcount = _POPCOUNT

            for i, vb in enumerate(var_blobs):
                p = 0
                w = vb[p]
                p += 1
                if need_cands:
                    cand_widths[i] = w
                    if cand_codes_list is not None:
                        cand_codes_list[i] = vb[p : p + w]
                p += w
                nr = vb[p]
                p += 1
                if ron_sparse_list is not None:
                    ron_sparse_list[i] = vb[p : p + nr]
                p += nr
                cm = vb[p : p + 13]
                p += 13
                nnz = sum(popcount[x] for x in cm)
                if need_count_t:
                    cmask_buf[i * 13 : (i + 1) * 13] = cm
                    if nnz:
                        nbytes = (nnz * 2 + 7) // 8
                        cval_chunks.append((i, nnz, vb[p : p + nbytes]))
                        p += nbytes
                elif nnz:
                    p += (nnz * 2 + 7) // 8
                n = vb[p]
                p += 1
                if n:
                    if need_wait_t:
                        wt_flat = wait_target[i].reshape(102)
                        for k in range(p, p + n):
                            wt_flat[vb[k]] = True
                    p += n
                n = vb[p]
                p += 1
                if need_shape:
                    for _ in range(n):
                        o, t = divmod37[vb[p]]
                        m7 = vb[p + 1]
                        p += 2
                        shape_valid_37[i, o, t] = True
                        if shape_target is not None:
                            shape_target[i, o, t] = shape7[m7]
                else:
                    p += 2 * n
                n = vb[p]
                p += 1
                if need_win_meta or need_yaku_t:
                    for _ in range(n):
                        o, t, meth = divmod_win[vb[p]]
                        hv = vb[p + 1]
                        b4 = vb[p + 6]
                        fu_code = b4 >> 5
                        if base_win_target is not None:
                            base_win_target[i, o, t, meth] = True
                        if han_target is not None:
                            han_target[i, o, t, meth] = hv
                        if fu_code <= 6:
                            if fu_code > max_fu_val:
                                raise ValueError(
                                    f"CompactV4 fu_code={fu_code} exceeds manifest max_fu={max_fu_val} "
                                    "(legacy 5-class vs 7-class mismatch)"
                                )
                            if fu_valid is not None:
                                fu_valid[i, o, t, meth] = True
                            if fu_target is not None:
                                fu_target[i, o, t, meth] = fu_code
                        if need_yaku_t:
                            win_coords_r.append(i)
                            win_coords_o.append(o)
                            win_coords_t.append(t)
                            win_coords_m.append(meth)
                            win_yaku_bytes.extend(vb[p + 2 : p + 6])
                            win_yaku_bytes.append(b4 & 0x1F)
                        p += 7
                else:
                    p += 7 * n
                if p != len(vb):
                    raise ValueError("compact v4 var payload length mismatch")

            if need_count_t:
                cmasks = np.unpackbits(
                    np.frombuffer(cmask_buf, dtype=np.uint8).reshape(n_rows, 13),
                    axis=1,
                    count=102,
                    bitorder="little",
                ).astype(bool)
                if cval_chunks:
                    ct_flat = count_target.reshape(n_rows, 102)
                    for row_i, nnz, raw_v in cval_chunks:
                        raw_arr = np.frombuffer(raw_v, dtype=np.uint8)
                        unpacked = np.empty(len(raw_arr) * 4, dtype=np.uint8)
                        unpacked[0::4] = (raw_arr & 3) + 1
                        unpacked[1::4] = ((raw_arr >> 2) & 3) + 1
                        unpacked[2::4] = ((raw_arr >> 4) & 3) + 1
                        unpacked[3::4] = ((raw_arr >> 6) & 3) + 1
                        ct_flat[row_i, cmasks[row_i]] = unpacked[:nnz]
                all_arrays["count_target"] = count_target

            if need_yaku_t:
                if win_coords_r:
                    y_unpacked = np.unpackbits(
                        np.frombuffer(win_yaku_bytes, dtype=np.uint8).reshape(-1, 5),
                        axis=1,
                        count=35,
                        bitorder="little",
                    ).astype(bool)
                    yaku_target[win_coords_r, win_coords_o, win_coords_t, win_coords_m] = y_unpacked
                all_arrays["yaku_target"] = yaku_target

            if need_cands:
                max_w = max(1, int(cand_widths.max()))
                candidate_valid = np.arange(max_w)[None, :] < cand_widths[:, None]
                all_arrays["candidate_valid"] = candidate_valid
                if cand_codes_list is not None:
                    candidates = np.zeros((n_rows, max_w, 36), dtype=np.float16)
                    total_c = int(cand_widths.sum())
                    if total_c:
                        all_codes = np.frombuffer(b"".join(cand_codes_list), dtype=np.uint8)
                        candidates[candidate_valid] = _CAND_TABLE[all_codes]
                    all_arrays["candidates"] = candidates
                if ron_sparse_list is not None:
                    ron_target = np.zeros((n_rows, max_w, 3), dtype=bool)
                    for i in range(n_rows):
                        rb = ron_sparse_list[i]
                        if rb:
                            ridx = np.frombuffer(rb, dtype=np.uint8)
                            ron_target[i, ridx // 3, ridx % 3] = True
                    all_arrays["ron_target"] = ron_target
                ron_valid_2d = np.where(ron_present[:, None], candidate_valid, False) if "ron_valid" in selected else None
            else:
                max_w = 0
                ron_valid_2d = None

            if need_wait_t:
                all_arrays["wait_target"] = wait_target
            if base_win_target is not None:
                all_arrays["base_win_target"] = base_win_target
            if shape_target is not None:
                all_arrays["shape_target"] = shape_target
            if han_target is not None:
                all_arrays["han_target"] = han_target
            if fu_target is not None:
                all_arrays["fu_target"] = fu_target
            if fu_valid is not None:
                all_arrays["fu_valid"] = fu_valid
        else:
            max_w = 0
            ron_valid_2d = None
            base_win_target = None
            shape_valid_37 = None

        if need_count_support:
            cslots_int = (13 - 3 * opp_m_len.astype(np.int32)) - 3 * st["pending_ckan_opp"].astype(np.int32)
            max_k = np.minimum(unseen[:, None, :].astype(np.int32), cslots_int[:, :, None])
            all_arrays["count_support"] = np.arange(5, dtype=np.int32)[None, None, None, :] <= max_k[..., None]
        if "tenpai_target" in selected:
            all_arrays["tenpai_target"] = tenpai_target_arr
        if "inverse_probability" in selected:
            all_arrays["inverse_probability"] = headers["inverse_probability"].copy()
        if "shanten_target" in selected:
            all_arrays["shanten_target"] = headers["shanten"].copy()
        if "shanten_valid" in selected:
            all_arrays["shanten_valid"] = shanten_valid_arr
        if "opp_hist" in selected:
            all_arrays["opp_hist"] = unpack_opp_hist_21(headers["opp_hist_packed"])
        if "completed_hands" in selected:
            all_arrays["completed_hands"] = headers["completed_hands"].copy()
        if "unknown_red" in selected:
            all_arrays["unknown_red"] = unknown_red
        if "prefix" in selected:
            prefix = np.zeros((n_rows, 519), dtype=np.float16)
            prefix[:, 518] = prefix_inc
            all_arrays["prefix"] = prefix
        if need_events_tensor:
            all_arrays["events"] = events_out
            all_arrays["event_valid"] = ev_valid_out

        _const_ones_shapes = {
            "count_valid": (n_rows, 3, 34),
            "wait_valid": (n_rows, 3, 34),
            "tenpai_valid": (n_rows, 3),
            "base_win_valid": (n_rows, 3, 37, 2),
        }

        if not as_torch:
            np_result: dict[str, np.ndarray] = {}
            for name in (self.layout if columns is None else columns):
                item = self.layout[name]
                dtype = item["dtype"] if compact else item["model_dtype"]
                if name in _const_ones_shapes:
                    np_result[name] = np.broadcast_to(np.ones((1,), dtype=dtype), _const_ones_shapes[name])
                elif name == "yaku_valid":
                    bwt = np.ascontiguousarray(base_win_target, dtype=dtype)
                    np_result[name] = np.broadcast_to(bwt[..., None], (n_rows, 3, 37, 2, 35))
                elif name in ("han_valid", "base_win_target"):
                    np_result[name] = np.ascontiguousarray(base_win_target, dtype=dtype)
                elif name == "shape_valid":
                    sv = np.ascontiguousarray(shape_valid_37, dtype=dtype)
                    np_result[name] = np.broadcast_to(sv[..., None], (n_rows, 3, 37, 7))
                elif name == "ron_valid":
                    rv = np.ascontiguousarray(ron_valid_2d, dtype=dtype)
                    np_result[name] = np.broadcast_to(rv[..., None], (n_rows, max_w, 3))
                else:
                    np_result[name] = np.ascontiguousarray(all_arrays[name], dtype=dtype)
            return np_result

        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "PyTorch is required when `as_torch=True`. Install `bakkai-mahjong-arena[torch]` "
                "or pass `as_torch=False` for pure-NumPy CPU decoding."
            ) from exc

        _torch_dtypes = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bool": torch.bool,
            "uint8": torch.uint8,
            "int64": torch.int64,
        }
        bwin_t_cache: dict[str, Any] = {}
        result: dict[str, Any] = {}
        for name in (self.layout if columns is None else columns):
            item = self.layout[name]
            dtype = item["dtype"] if compact else item["model_dtype"]
            if name in _const_ones_shapes:
                result[name] = torch.ones((1,), dtype=_torch_dtypes[dtype]).expand(_const_ones_shapes[name])
            elif name == "yaku_valid":
                bwt = bwin_t_cache.get(dtype)
                if bwt is None:
                    bwt = torch.from_numpy(np.ascontiguousarray(base_win_target, dtype=dtype))
                    bwin_t_cache[dtype] = bwt
                result[name] = bwt.unsqueeze(-1).expand(n_rows, 3, 37, 2, 35)
            elif name in ("han_valid", "base_win_target"):
                bwt = bwin_t_cache.get(dtype)
                if bwt is None:
                    bwt = torch.from_numpy(np.ascontiguousarray(base_win_target, dtype=dtype))
                    bwin_t_cache[dtype] = bwt
                result[name] = bwt
            elif name == "shape_valid":
                result[name] = (
                    torch.from_numpy(np.ascontiguousarray(shape_valid_37, dtype=dtype))
                    .unsqueeze(-1)
                    .expand(n_rows, 3, 37, 7)
                )
            elif name == "ron_valid":
                result[name] = (
                    torch.from_numpy(np.ascontiguousarray(ron_valid_2d, dtype=dtype))
                    .unsqueeze(-1)
                    .expand(n_rows, max_w, 3)
                )
            else:
                result[name] = torch.from_numpy(np.ascontiguousarray(all_arrays[name], dtype=dtype))
        return result


def _read_exact(stream: BinaryIO, nbytes: int) -> bytes:
    if nbytes == 0:
        return b""
    chunk = stream.read(nbytes)
    if chunk is None:
        return b""
    if len(chunk) == nbytes:
        return chunk
    buf = bytearray(chunk)
    while len(buf) < nbytes:
        more = stream.read(nbytes - len(buf))
        if not more:
            break
        buf.extend(more)
    return bytes(buf)


def iter_dtb4_packets(stream: BinaryIO | bytes) -> Iterator[dict[str, Any]]:
    """Iterate over `DTB4` (`defense-compact-v4-packet-v2`) packets from a binary stream or bytes.

    Decoupled from neural model classes: treats `header["architecture"]` as an opaque non-empty
    tag string so both legacy and standalone `DTB4` streams parse identically.
    """
    if isinstance(stream, (bytes, bytearray, memoryview)):
        stream = io.BytesIO(stream)
    valid_fu_axes = (list(FU_CLASSES), list(FU_CLASSES_LEGACY_5))
    while True:
        magic = _read_exact(stream, 4)
        if not magic:
            return
        if magic != b"DTB4":
            raise ValueError(f"expected DTB4 packet magic, got {magic!r}")
        len_raw = _read_exact(stream, 4)
        if len(len_raw) != 4:
            raise EOFError("truncated compact v4 packet length")
        (header_len,) = struct.unpack("<I", len_raw)
        if not 2 <= header_len <= (64 << 20):
            raise ValueError(f"invalid compact v4 header length: {header_len}")
        header_raw = _read_exact(stream, header_len)
        if len(header_raw) != header_len:
            raise EOFError("truncated compact v4 packet header")
        header = _json_loads(header_raw)

        if (
            header.get("schema") != COMPACT_V4_PACKET_SCHEMA
            or not isinstance(header.get("architecture"), str)
            or not header["architecture"]
            or header.get("split") not in ("train", "dev", "calibration", "test")
            or header.get("feature_schema") != FEATURE_SCHEMA_V6
            or header.get("label_schema") != LABEL_SCHEMA_V3
            or header.get("input_projection") != "v6_factored"
            or header.get("event_encoding") != EVENT_ENCODING_V2
            or not isinstance(header.get("window"), int)
            or not 1 <= header["window"] <= 4096
        ):
            raise ValueError("unsupported compact v4 packet identity")

        axes = header.get("reader_axes")
        if (
            not isinstance(header.get("teacher_version"), str)
            or not header["teacher_version"]
            or not isinstance(axes, dict)
            or axes.get("yaku") != list(YAKU)
            or axes.get("shape") != list(WAIT_SHAPES)
            or axes.get("fu") not in valid_fu_axes
            or set(axes.keys()) != {"yaku", "shape", "fu"}
        ):
            raise ValueError("reader-v3 requires a teacher identity and matching yaku/shape/fu axes")

        n = header.get("rows")
        var_bytes = header.get("var_bytes")
        ev_bytes = header.get("ev_bytes")
        if (
            not isinstance(n, int)
            or not 1 <= n <= 4096
            or not isinstance(var_bytes, int)
            or not 0 <= var_bytes <= (1 << 30)
            or not isinstance(ev_bytes, int)
            or not 0 <= ev_bytes <= (1 << 30)
        ):
            raise ValueError("invalid compact v4 packet byte/row dimensions")
        for key in ("groups", "decisions"):
            vals = header.get(key)
            if not isinstance(vals, list) or len(vals) != n or any(not isinstance(s, str) or not s for s in vals):
                raise ValueError(f"invalid {key} in compact v4 packet")

        headers_nbytes = n * HEADER_V4_BYTES
        prior_nbytes = n * STYLE_PRIOR_BYTES
        offs_nbytes = (n + 1) * 4
        cov_nbytes = n * 8
        headers_raw = _read_exact(stream, headers_nbytes)
        prior_raw = _read_exact(stream, prior_nbytes)
        var_offs_raw = _read_exact(stream, offs_nbytes)
        ev_offs_raw = _read_exact(stream, offs_nbytes)
        cov_raw = _read_exact(stream, cov_nbytes)
        var_data_raw = _read_exact(stream, var_bytes)
        ev_data_raw = _read_exact(stream, ev_bytes)
        if (
            len(headers_raw) != headers_nbytes
            or len(prior_raw) != prior_nbytes
            or len(var_offs_raw) != offs_nbytes
            or len(ev_offs_raw) != offs_nbytes
            or len(cov_raw) != cov_nbytes
            or len(var_data_raw) != var_bytes
            or len(ev_data_raw) != ev_bytes
        ):
            raise EOFError("truncated compact v4 packet payload")

        headers = np.frombuffer(headers_raw, dtype=HEADER_V4_DTYPE, count=n)
        style_priors = np.frombuffer(prior_raw, dtype=STYLE_PRIOR_DTYPE, count=n)
        if not np.isfinite(style_priors["opp_hist_packed"]).all():
            raise ValueError("nonfinite style_prior in compact v4 packet")
        var_offs = np.frombuffer(var_offs_raw, dtype="<u4", count=n + 1)
        if var_offs.ctypes.data % 4 != 0:
            var_offs = np.array(var_offs, copy=True)
        ev_offs = np.frombuffer(ev_offs_raw, dtype="<u4", count=n + 1)
        if ev_offs.ctypes.data % 4 != 0:
            ev_offs = np.array(ev_offs, copy=True)
        cov_counts = np.frombuffer(cov_raw, dtype="<u2", count=n * 4)
        if cov_counts.ctypes.data % 2 != 0:
            cov_counts = np.array(cov_counts, copy=True)
        cov_counts = cov_counts.reshape(n, 4)

        if int(var_offs[0]) != 0 or int(var_offs[-1]) != var_bytes or (var_offs[1:] < var_offs[:-1]).any():
            raise ValueError("invalid var_offs in compact v4 packet")
        if int(ev_offs[0]) != 0 or int(ev_offs[-1]) != ev_bytes or (ev_offs[1:] < ev_offs[:-1]).any():
            raise ValueError("invalid ev_offs in compact v4 packet")
        inv_p = headers["inverse_probability"]
        if not np.isfinite(inv_p).all() or (inv_p < 1.0).any():
            raise ValueError("invalid inverse inclusion probability in compact v4 packet")

        header["headers"] = headers
        header["headers_raw"] = headers_raw
        header["style_priors"] = style_priors
        header["prior_raw"] = prior_raw
        header["var_offs"] = var_offs
        header["var_offs_raw"] = var_offs_raw
        header["ev_offs"] = ev_offs
        header["ev_offs_raw"] = ev_offs_raw
        header["cov_counts"] = cov_counts
        header["var_data_raw"] = var_data_raw
        header["ev_data_raw"] = ev_data_raw
        header["max_fu"] = len(axes["fu"]) - 1
        yield header


def unpack_dtb4_packet_blobs(packet: dict[str, Any]) -> tuple[np.ndarray, list[bytes], list[bytes]]:
    """Slice a parsed `DTB4` packet dict into `(headers, var_blobs, ev_blobs)`."""
    n = int(packet["rows"])
    var_offs = packet["var_offs"]
    ev_offs = packet["ev_offs"]
    var_mv = memoryview(packet["var_data_raw"])
    ev_mv = memoryview(packet["ev_data_raw"])
    var_blobs = [bytes(var_mv[int(var_offs[i]) : int(var_offs[i + 1])]) for i in range(n)]
    ev_blobs = [bytes(ev_mv[int(ev_offs[i]) : int(ev_offs[i + 1])]) for i in range(n)]
    return packet["headers"], var_blobs, ev_blobs
