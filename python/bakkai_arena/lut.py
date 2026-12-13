"""Python interface to the Rust MahJax Base-5 LUT evaluator and tactical V5 solvers."""

from __future__ import annotations

from functools import lru_cache
from typing import Any
import numpy as np

from . import _native


def _unpack_v5_dict(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, tuple) and len(v) == 3 and isinstance(v[0], (bytes, bytearray)):
            buf, dtype, shape = v
            out[k] = np.frombuffer(buf, dtype=np.dtype(dtype)).reshape(shape)
        else:
            out[k] = v
    return out


def _to_validated_u8(data: Any, name: str, max_val: int = 4) -> np.ndarray:
    arr = np.asarray(data)
    if arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"{name} must have an integer dtype, got {arr.dtype}")
    if arr.size > 0:
        if arr.dtype.kind == "i" and int(arr.min()) < 0:
            raise ValueError(f"{name} values must be in 0..{max_val}")
        if int(arr.max()) > max_val:
            raise ValueError(f"{name} values must be in 0..{max_val}")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _validate_n_meld(n_meld: int) -> int:
    if isinstance(n_meld, (bool, np.bool_)) or not isinstance(n_meld, (int, np.integer)):
        raise ValueError(f"n_meld must be an integer in 0..4, got {type(n_meld).__name__}")
    nm = int(n_meld)
    if not 0 <= nm <= 4:
        raise ValueError(f"n_meld must be in 0..4, got {nm}")
    return nm


def shanten_34(counts_34: np.ndarray | list[int], n_meld: int = 0) -> int:
    arr = _to_validated_u8(counts_34, "counts_34", 4)
    if arr.shape != (34,):
        raise ValueError(f"expected shape (34,), got {arr.shape}")
    return int(_native.mahjax_shanten(arr.tolist(), _validate_n_meld(n_meld)))


def shanten_34_3p(counts_34: np.ndarray | list[int], n_meld: int = 0) -> int:
    arr = _to_validated_u8(counts_34, "counts_34", 4)
    if arr.shape != (34,):
        raise ValueError(f"expected shape (34,), got {arr.shape}")
    return int(_native.mahjax_shanten_3p(arr.tolist(), _validate_n_meld(n_meld)))


def wait_mask_34(
    counts_34: np.ndarray | list[int],
    n_meld: int = 0,
    owned_34: np.ndarray | list[int] | None = None,
) -> int:
    arr = _to_validated_u8(counts_34, "counts_34", 4)
    if arr.shape != (34,):
        raise ValueError(f"expected shape (34,), got {arr.shape}")
    ow = None
    if owned_34 is not None:
        ow_arr = _to_validated_u8(owned_34, "owned_34", 4)
        if ow_arr.shape != (34,):
            raise ValueError(f"expected owned_34 shape (34,), got {ow_arr.shape}")
        ow = ow_arr.tolist()
    return int(_native.mahjax_wait_mask(arr.tolist(), _validate_n_meld(n_meld), ow))


def wait_mask_34_3p(
    counts_34: np.ndarray | list[int],
    n_meld: int = 0,
    owned_34: np.ndarray | list[int] | None = None,
) -> int:
    arr = _to_validated_u8(counts_34, "counts_34", 4)
    if arr.shape != (34,):
        raise ValueError(f"expected shape (34,), got {arr.shape}")
    ow = None
    if owned_34 is not None:
        ow_arr = _to_validated_u8(owned_34, "owned_34", 4)
        if ow_arr.shape != (34,):
            raise ValueError(f"expected owned_34 shape (34,), got {ow_arr.shape}")
        ow = ow_arr.tolist()
    return int(_native.mahjax_wait_mask_3p(arr.tolist(), _validate_n_meld(n_meld), ow))


def waits_34(
    counts_34: np.ndarray | list[int],
    n_meld: int = 0,
    owned_34: np.ndarray | list[int] | None = None,
) -> list[int]:
    mask = wait_mask_34(counts_34, n_meld=n_meld, owned_34=owned_34)
    return [k for k in range(34) if (mask >> k) & 1]


def waits_34_3p(
    counts_34: np.ndarray | list[int],
    n_meld: int = 0,
    owned_34: np.ndarray | list[int] | None = None,
) -> list[int]:
    mask = wait_mask_34_3p(counts_34, n_meld=n_meld, owned_34=owned_34)
    return [k for k in range(34) if (mask >> k) & 1]


def batch_shanten_cpu(
    counts_b34: np.ndarray,
    n_melds: np.ndarray | None = None,
) -> np.ndarray:
    arr = _to_validated_u8(counts_b34, "counts_b34", 4)
    if arr.ndim != 2 or arr.shape[1] != 34:
        raise ValueError(f"expected shape (B, 34), got {arr.shape}")
    nm_bytes = None
    if n_melds is not None:
        nm_arr = _to_validated_u8(n_melds, "n_melds", 4)
        if nm_arr.shape != (arr.shape[0],):
            raise ValueError(f"expected n_melds shape ({arr.shape[0]},), got {nm_arr.shape}")
        nm_bytes = nm_arr.tobytes()
    raw = _native.mahjax_batch_shanten(arr.tobytes(), nm_bytes)
    return np.frombuffer(raw, dtype=np.int8).copy()


def batch_shanten_3p_cpu(
    counts_b34: np.ndarray,
    n_melds: np.ndarray | None = None,
) -> np.ndarray:
    arr = _to_validated_u8(counts_b34, "counts_b34", 4)
    if arr.ndim != 2 or arr.shape[1] != 34:
        raise ValueError(f"expected shape (B, 34), got {arr.shape}")
    nm_bytes = None
    if n_melds is not None:
        nm_arr = _to_validated_u8(n_melds, "n_melds", 4)
        if nm_arr.shape != (arr.shape[0],):
            raise ValueError(f"expected n_melds shape ({arr.shape[0]},), got {nm_arr.shape}")
        nm_bytes = nm_arr.tobytes()
    raw = _native.mahjax_batch_shanten_3p(arr.tobytes(), nm_bytes)
    return np.frombuffer(raw, dtype=np.int8).copy()


def batch_ukeire_4p_cpu(
    counts_b34: np.ndarray,
    unseen_b34: np.ndarray | None = None,
    n_melds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(shanten [B] int8, ukeire [B] uint16)` for standing 4P hands across ALL shanten >= 0."""
    arr = _to_validated_u8(counts_b34, "counts_b34", 4)
    if arr.ndim != 2 or arr.shape[1] != 34:
        raise ValueError(f"expected shape (B, 34), got {arr.shape}")
    unseen_bytes = None
    if unseen_b34 is not None:
        u_arr = _to_validated_u8(unseen_b34, "unseen_b34", 4)
        if u_arr.shape != arr.shape:
            raise ValueError(f"expected unseen_b34 shape {arr.shape}, got {u_arr.shape}")
        unseen_bytes = u_arr.tobytes()
    nm_bytes = None
    if n_melds is not None:
        nm_arr = _to_validated_u8(n_melds, "n_melds", 4)
        if nm_arr.shape != (arr.shape[0],):
            raise ValueError(f"expected n_melds shape ({arr.shape[0]},), got {nm_arr.shape}")
        nm_bytes = nm_arr.tobytes()
    sh_raw, uke_raw = _native.mahjax_batch_ukeire_4p(arr.tobytes(), unseen_bytes, nm_bytes)
    return (
        np.frombuffer(sh_raw, dtype=np.int8).copy(),
        np.frombuffer(uke_raw, dtype="<u2").copy(),
    )


def compute_deep_self_features(
    counts_34: np.ndarray | list[int],
    aka_hand: tuple[bool, bool, bool] | list[bool],
    own_melds: list[dict[str, Any]],
    unseen_34: np.ndarray | list[int],
    dora_inds_37: list[int],
    dora_mult_34: np.ndarray | list[int],
    legal_disc_34: np.ndarray | list[bool],
    own_river_mask: int,
    seat: int,
    oya: int,
    bakaze_idx: int,
    kyoku: int,
    scores: list[int] | tuple[int, int, int, int],
    cur_sh: int,
    own_mid_tedashi: int = 0,
    own_early_honors: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(tile_f [12, 34] float32, glob_f [28] float32)` tactical self features in Rust."""
    c_u8 = _to_validated_u8(counts_34, "counts_34", 4)
    u_u8 = _to_validated_u8(unseen_34, "unseen_34", 4)
    dm_u8 = _to_validated_u8(dora_mult_34, "dora_mult_34", 255)
    t_bytes, g_bytes = _native.compute_deep_self_features(
        c_u8.tolist(),
        [bool(x) for x in aka_hand],
        own_melds,
        u_u8.tolist(),
        [int(x) for x in dora_inds_37],
        dm_u8.tolist(),
        [bool(x) for x in legal_disc_34],
        int(own_river_mask),
        int(seat),
        int(oya),
        int(bakaze_idx),
        int(kyoku),
        [int(x) for x in scores],
        int(cur_sh),
        int(own_mid_tedashi),
        int(own_early_honors),
    )
    return (
        np.frombuffer(t_bytes, dtype="<f4").reshape(12, 34).copy(),
        np.frombuffer(g_bytes, dtype="<f4").reshape(28).copy(),
    )


def compute_call_lookahead(
    counts_34: np.ndarray | list[int],
    aka_hand: tuple[bool, bool, bool] | list[bool],
    own_melds: list[dict[str, Any]],
    unseen_34: np.ndarray | list[int],
    dora_inds_37: list[int],
    dora_mult_34: np.ndarray | list[int],
    mask_46: np.ndarray | list[bool],
    is_call_response: bool,
    offered_t34: int | None,
    offered_is_red: bool,
    seat: int,
    oya: int,
    bakaze_idx: int,
    cur_sh: int,
    kan_mask: np.ndarray | list[bool] | None = None,
    is_riichi: bool = False,
) -> np.ndarray:
    """Compute `[5, 10] float32` post-call lookahead features in Rust."""
    c_u8 = _to_validated_u8(counts_34, "counts_34", 4)
    u_u8 = _to_validated_u8(unseen_34, "unseen_34", 4)
    dm_u8 = _to_validated_u8(dora_mult_34, "dora_mult_34", 255)
    km = None if kan_mask is None else [bool(x) for x in kan_mask]
    raw = _native.compute_call_lookahead(
        c_u8.tolist(),
        [bool(x) for x in aka_hand],
        own_melds,
        u_u8.tolist(),
        [int(x) for x in dora_inds_37],
        dm_u8.tolist(),
        [bool(x) for x in mask_46],
        bool(is_call_response),
        None if offered_t34 is None else int(offered_t34),
        bool(offered_is_red),
        int(seat),
        int(oya),
        int(bakaze_idx),
        int(cur_sh),
        km,
        bool(is_riichi),
    )
    return np.frombuffer(raw, dtype="<f4").reshape(5, 10).copy()


class OnlineV5Tracker:
    """Rust-accelerated V5 incremental feature tracker (standalone MJAI or event-fed)."""

    def __init__(self, seat: int) -> None:
        self._native = _native.OnlineV5Tracker(int(seat))

    def reset_hand(self) -> None:
        self._native.reset_hand()

    def feed_mjai_str(self, json_str: str) -> bool:
        return bool(self._native.feed_mjai_str(json_str))

    def feed_mjai_batch(self, lines: list[str]) -> int:
        return int(self._native.feed_mjai_batch(lines))

    def prepare_decision(
        self,
        legal_actions: list[_native.Action],
        rule: _native.GameRule | None = None,
    ) -> tuple[_native.Action | None, dict[str, Any] | None]:
        imm, raw = self._native.prepare_decision(legal_actions, rule)
        return imm, _unpack_v5_dict(raw)

    def build_features(
        self,
        mask_46: np.ndarray | list[bool],
        kan_mask: np.ndarray | list[bool] | None = None,
    ) -> dict[str, Any]:
        km = None if kan_mask is None else [bool(x) for x in kan_mask]
        raw = self._native.build_features([bool(x) for x in mask_46], km)
        out = _unpack_v5_dict(raw)
        assert out is not None
        return out

    @property
    def seat(self) -> int:
        return int(self._native.seat)

    @property
    def oya(self) -> int:
        return int(self._native.oya)

    @property
    def bakaze_idx(self) -> int:
        return int(self._native.bakaze_idx)

    @property
    def kyoku(self) -> int:
        return int(self._native.kyoku)

    @property
    def honba(self) -> int:
        return int(self._native.honba)

    @property
    def kyotaku(self) -> int:
        return int(self._native.kyotaku)

    @property
    def scores(self) -> list[int]:
        return list(self._native.scores)

    @property
    def wall_rem(self) -> int:
        return int(self._native.wall_rem)

    @property
    def counts34(self) -> np.ndarray:
        return np.asarray(self._native.counts34, dtype=np.uint8)


@lru_cache(maxsize=1)
def export_luts_numpy() -> dict[str, np.ndarray]:
    """Load the exact Rust-generated MahJax Base-5 LUTs as read-only NumPy arrays."""
    raw = _native.mahjax_export_luts()
    shanten_lut = np.frombuffer(raw["shanten_lut"], dtype=np.int8).reshape(-1, 9).copy()
    suit_cap_lut = np.frombuffer(raw["suit_cap_lut"], dtype=np.uint8).copy()
    hand_lut = np.frombuffer(raw["hand_lut"], dtype="<u4").copy()
    shanten_lut.setflags(write=False)
    suit_cap_lut.setflags(write=False)
    hand_lut.setflags(write=False)
    return {
        "shanten_lut": shanten_lut,
        "suit_cap_lut": suit_cap_lut,
        "hand_lut": hand_lut,
    }


__all__ = [
    "OnlineV5Tracker",
    "batch_shanten_3p_cpu",
    "batch_shanten_cpu",
    "batch_ukeire_4p_cpu",
    "compute_call_lookahead",
    "compute_deep_self_features",
    "export_luts_numpy",
    "shanten_34",
    "shanten_34_3p",
    "wait_mask_34",
    "wait_mask_34_3p",
    "waits_34",
    "waits_34_3p",
]
