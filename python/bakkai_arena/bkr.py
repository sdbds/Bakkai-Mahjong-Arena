"""Proprietary binary ``.bkr`` (``BKR1``) replay container & zero-copy LUT-5 / ``uint64`` bitmask batch API."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import _native
from .rules import GameRule, preset_rule


def _events_to_jsonl(events: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n" for ev in events)


def _jsonl_to_events(jsonl_text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in jsonl_text.splitlines() if line.strip()]

BKR_MAGIC = b"BKR1"
MAX_GZIP_DECOMPRESSED_BYTES = 128 * 1024 * 1024


def _read_gzip_limited(path: Path, *, max_bytes: int = MAX_GZIP_DECOMPRESSED_BYTES) -> bytes:
    """Stream-decompress a gzip file while enforcing a strict upper bound on output size."""
    if max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")
    chunks: list[bytes] = []
    total = 0
    with gzip.open(path, "rb") as fh:
        while True:
            chunk = fh.read(min(1024 * 1024, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"decompressed gzip payload exceeds limit of {max_bytes} bytes")
            chunks.append(chunk)
    return b"".join(chunks)
BKR_HEADER_BYTES = 128
KYOKU_KEYFRAME_BYTES = 256
SIDECAR_FRAME_BYTES = 384
BKR_SIDECAR_VERSION_MINOR = 1
BKR_FOOTER_BYTES = 64

SIDECAR_DTYPE = np.dtype(
    [
        ("kyoku_idx", "<u2"),
        ("event_idx", "<u2"),
        ("actor_seat", "u1"),
        ("turn_count", "u1"),
        ("live_wall", "u1"),
        ("phase_kind", "u1"),
        ("scores", "<i4", (4,)),
        ("hands_base5", "<u4", (4, 4)),
        ("public_unseen_base5", "<u4", (4,)),
        ("melds_packed", "<u4", (4, 4)),
        ("present_masks64", "<u8", (4,)),
        ("wait_masks64", "<u8", (4,)),
        ("safe_masks64", "<u8", (4,)),
        ("pon_masks64", "<u8", (4,)),
        ("chi_masks64", "<u8", (4,)),
        ("kan_masks64", "<u8", (4,)),
        ("exhausted_mask64", "<u8"),
        ("dora_indicators", "u1", (5,)),
        ("kita_copy_masks", "u1", (4,)),
        ("riichi_state_packed", "u1"),
        ("chosen_action_id", "u1"),
        ("chosen_tid", "u1"),
        ("honba", "u1"),
        ("riichi_sticks", "u1"),
        ("pass_seats_mask", "u1"),
        ("reserved", "u1"),
    ],
    align=False,
)
assert SIDECAR_DTYPE.itemsize == SIDECAR_FRAME_BYTES


@dataclass(frozen=True)
class BkrSidecarBatch:
    """Zero-copy structured NumPy view over ``N × 384 B`` aligned ``SidecarFrame`` records."""

    records: np.ndarray              # [N] SIDECAR_DTYPE (384 B/row)
    game_offsets: np.ndarray | None = None  # [G + 1] uint32 when loaded from a multi-game batch

    def __len__(self) -> int:
        return int(self.records.shape[0])

    @property
    def hands_base5(self) -> np.ndarray:
        return self.records["hands_base5"]

    @property
    def public_unseen_base5(self) -> np.ndarray:
        return self.records["public_unseen_base5"]

    @property
    def melds_packed(self) -> np.ndarray:
        return self.records["melds_packed"]

    @property
    def present_masks64(self) -> np.ndarray:
        return self.records["present_masks64"]

    @property
    def wait_masks64(self) -> np.ndarray:
        return self.records["wait_masks64"]

    @property
    def safe_masks64(self) -> np.ndarray:
        return self.records["safe_masks64"]

    @property
    def pon_masks64(self) -> np.ndarray:
        return self.records["pon_masks64"]

    @property
    def chi_masks64(self) -> np.ndarray:
        return self.records["chi_masks64"]

    @property
    def kan_masks64(self) -> np.ndarray:
        return self.records["kan_masks64"]

    @property
    def exhausted_mask64(self) -> np.ndarray:
        return self.records["exhausted_mask64"]

    @property
    def scores(self) -> np.ndarray:
        return self.records["scores"]

    @property
    def chosen_action_id(self) -> np.ndarray:
        return self.records["chosen_action_id"]

    def to_torch(
        self,
        device: str | Any = "cpu",
        *,
        pin_memory: bool = False,
        non_blocking: bool = True,
    ) -> dict[str, Any]:
        """Upload Base-5 LUT codes, packed melds, and ``uint64`` bitmasks (stored as ``int64`` bitwise views) to PyTorch."""
        import torch

        dev = torch.device(device)
        out: dict[str, torch.Tensor] = {}
        u64_fields = (
            "present_masks64",
            "wait_masks64",
            "safe_masks64",
            "pon_masks64",
            "chi_masks64",
            "kan_masks64",
            "exhausted_mask64",
        )
        u32_fields = ("hands_base5", "public_unseen_base5", "melds_packed")
        other_fields = (
            "kyoku_idx",
            "event_idx",
            "actor_seat",
            "turn_count",
            "live_wall",
            "phase_kind",
            "scores",
            "dora_indicators",
            "kita_copy_masks",
            "riichi_state_packed",
            "chosen_action_id",
            "chosen_tid",
            "honba",
            "riichi_sticks",
            "pass_seats_mask",
        )

        def _ship(arr: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(np.ascontiguousarray(arr))
            if pin_memory and dev.type == "cuda":
                t = t.pin_memory()
            if dev.type != "cpu":
                t = t.to(device=dev, non_blocking=non_blocking)
            return t

        for name in u64_fields:
            # Bitwise-exact int64 view (preserves all 64 bits for bitwise `&`, `|`, `>>` on CUDA)
            out[name] = _ship(self.records[name].view(np.int64))
        for name in u32_fields:
            out[name] = _ship(self.records[name].astype(np.int64))
        for name in other_fields:
            arr = self.records[name]
            if arr.dtype == np.uint16:
                arr = arr.astype(np.int32)
            out[name] = _ship(arr)
        return out


class BkrReplay:
    """Immutable wrapper around a verified ``BKR1`` binary ``.bkr`` replay."""

    def __init__(self, data: bytes | bytearray | memoryview) -> None:
        raw = bytes(data)
        if len(raw) < BKR_HEADER_BYTES + BKR_FOOTER_BYTES:
            raise ValueError(
                f"truncated BKR1 stream: len={len(raw)} < minimum {BKR_HEADER_BYTES + BKR_FOOTER_BYTES}"
            )
        if not raw.startswith(BKR_MAGIC):
            raise ValueError("invalid BKR1 header magic")
        self._bytes = raw
        self._decoded_cache: dict[str, Any] | None = None

    @classmethod
    def load(cls, path: str | Path, *, max_gzip_bytes: int = MAX_GZIP_DECOMPRESSED_BYTES) -> BkrReplay:
        p = Path(path)
        raw = _read_gzip_limited(p, max_bytes=max_gzip_bytes) if p.suffix.lower() == ".gz" else p.read_bytes()
        return cls(raw)

    def save(self, path: str | Path) -> int:
        p = Path(path)
        if p.suffix.lower() == ".gz":
            compressed = gzip.compress(self._bytes, compresslevel=6)
            p.write_bytes(compressed)
            return len(compressed)
        p.write_bytes(self._bytes)
        return len(self._bytes)

    @classmethod
    def from_mjai(
        cls,
        events_or_jsonl: list[dict[str, Any]] | str,
        *,
        rule: GameRule | str | None = None,
        record_pass_meta: bool = False,
        include_sidecar: bool = False,
        saki_table_variant: bool = False,
    ) -> BkrReplay:
        text = events_or_jsonl if isinstance(events_or_jsonl, str) else _events_to_jsonl(events_or_jsonl)
        resolved = preset_rule(rule) if isinstance(rule, str) else rule
        raw = _native.mjai_jsonl_to_bkr_bytes(
            text,
            rule=resolved,
            record_pass_meta=bool(record_pass_meta),
            include_sidecar=bool(include_sidecar),
            saki_table_variant=bool(saki_table_variant),
        )
        return cls(raw)

    @classmethod
    def from_tenhou_xml(
        cls,
        xml_text: str,
        *,
        record_pass_meta: bool = False,
        include_sidecar: bool = False,
    ) -> BkrReplay:
        raw = _native.tenhou_xml_to_bkr_bytes(
            xml_text,
            record_pass_meta=bool(record_pass_meta),
            include_sidecar=bool(include_sidecar),
        )
        return cls(raw)

    @classmethod
    def from_tenhou_sanma_xml(
        cls,
        xml_text: str,
        *,
        record_pass_meta: bool = False,
        include_sidecar: bool = False,
    ) -> BkrReplay:
        """Strictly parse a Tenhou Hanchan Red-Dora Sanma `.mjlog` XML directly into `BKR1` (zero JSON)."""
        raw = _native.tenhou_sanma_xml_to_bkr_bytes(
            xml_text,
            record_pass_meta=bool(record_pass_meta),
            include_sidecar=bool(include_sidecar),
        )
        return cls(raw)

    def to_bytes(self) -> bytes:
        return self._bytes

    def __len__(self) -> int:
        return len(self._bytes)

    def to_dict(self) -> dict[str, Any]:
        if self._decoded_cache is None:
            self._decoded_cache = json.loads(_native.bkr_decode_json(self._bytes))
        return self._decoded_cache

    @property
    def has_sidecar(self) -> bool:
        return bool((self._bytes[7] & 0x02) != 0)

    @property
    def sidecar_preserves_aka(self) -> bool:
        return bool((self._bytes[7] & 0x40) != 0)

    @property
    def record_pass_meta(self) -> bool:
        return bool((self._bytes[7] & 0x01) != 0)

    @property
    def kyoku_count(self) -> int:
        return int.from_bytes(self._bytes[104:106], "little")

    @property
    def num_kyokus(self) -> int:
        return self.kyoku_count

    @property
    def sidecar_offset(self) -> int:
        return int.from_bytes(self._bytes[120:124], "little")

    @property
    def sidecar_frame_count(self) -> int:
        return int.from_bytes(self._bytes[124:128], "little")

    def with_sidecar(self, *, preserve_aka_actions: bool = False) -> BkrReplay:
        return BkrReplay(
            _native.bkr_with_sidecar_bytes(
                self._bytes,
                preserve_aka_actions=bool(preserve_aka_actions),
            )
        )

    def without_sidecar(self) -> BkrReplay:
        return BkrReplay(_native.bkr_without_sidecar_bytes(self._bytes))

    def to_mjai_jsonl(self) -> str:
        return str(_native.bkr_bytes_to_mjai_jsonl(self._bytes))

    def to_mjai(self) -> list[dict[str, Any]]:
        return _jsonl_to_events(self.to_mjai_jsonl())

    def seek(self, kyoku_idx: int, event_idx: int) -> dict[str, Any]:
        """O(1) keyframe seek to ``(kyoku_idx, event_idx)`` returning table state, Base-5 codes, and ``u64`` masks."""
        return json.loads(
            _native.bkr_seek_state_json(self._bytes, int(kyoku_idx), int(event_idx))
        )

    def extract_sidecar(self, *, preserve_aka_actions: bool = False) -> BkrSidecarBatch:
        """Extract all decision-point ``SidecarFrame``s (zero-copy view when inline sidecar matches!)."""
        want_aka = bool(preserve_aka_actions)
        # BKR 1.0 sidecars must be reconstructed by the native reader before use.
        if (
            self.has_sidecar
            and self._bytes[5] >= BKR_SIDECAR_VERSION_MINOR
            and self.sidecar_frame_count > 0
            and self.sidecar_preserves_aka == want_aka
        ):
            # Verify cryptographic SHA-256 seal once, then slice directly into `self._bytes` with zero copy!
            if self._decoded_cache is None:
                self._decoded_cache = json.loads(_native.bkr_decode_json(self._bytes))
            start = self.sidecar_offset
            end = start + self.sidecar_frame_count * SIDECAR_FRAME_BYTES
            arr = np.frombuffer(
                memoryview(self._bytes)[start:end],
                dtype=SIDECAR_DTYPE,
            )
            return BkrSidecarBatch(records=arr)

        buf, count = _native.bkr_extract_sidecar_bytes(
            self._bytes,
            preserve_aka_actions=want_aka,
        )
        arr = np.frombuffer(buf, dtype=SIDECAR_DTYPE, count=int(count))
        return BkrSidecarBatch(records=arr)

    def export_dtb4(
        self,
        game_id: str,
        *,
        split: str = "train",
        per_kyoku: int | None = None,
        stage_per_band: int | None = None,
        stage_seed: int = 42,
        stage_slice: int = 0,
        call_response_per_kyoku: int = 0,
        window: int = 256,
        chunk_size: int = 128,
        format_tag: str = "compact-v4",
    ) -> bytes:
        """Export this ``.bkr`` replay directly into ``CompactV4`` (``DTB4``) binary cache packets."""
        return bytes(
            _native.export_bkr_game_dtb4(
                str(game_id),
                self._bytes,
                split=split,
                per_kyoku=per_kyoku,
                stage_per_band=stage_per_band,
                stage_seed=int(stage_seed),
                stage_slice=int(stage_slice),
                call_response_per_kyoku=int(call_response_per_kyoku),
                window=int(window),
                chunk_size=int(chunk_size),
                format_tag=format_tag,
            )
        )

    def export_sanma_dtb5(
        self,
        game_id: str,
        *,
        split: str = "train",
        per_kyoku: int | None = None,
        call_response_per_kyoku: int = 2,
        discard_call_response_per_kyoku: int = 0,
        window: int = 160,
        chunk_size: int = 128,
        seed: int = 42,
        format_tag: str = "compact-v5-sanma",
        schema_version: int = 2,
        importance_sample: bool = False,
    ) -> bytes:
        """Export to DTB5, which requires open tanyao and one red five each in pinzu and souzu."""
        return bytes(
            _native.export_bkr_sanma_dtb5(
                str(game_id),
                self._bytes,
                split=split,
                per_kyoku=per_kyoku,
                call_response_per_kyoku=int(call_response_per_kyoku),
                discard_call_response_per_kyoku=int(discard_call_response_per_kyoku),
                window=int(window),
                chunk_size=int(chunk_size),
                seed=int(seed),
                format_tag=format_tag,
                schema_version=int(schema_version),
                importance_sample=bool(importance_sample),
            )
        )


def load_bkr(path: str | Path) -> BkrReplay:
    return BkrReplay.load(path)


def save_bkr(path: str | Path, replay: BkrReplay | bytes | bytearray) -> int:
    bkr = replay if isinstance(replay, BkrReplay) else BkrReplay(replay)
    return bkr.save(path)


def batch_extract_bkr_sidecars(
    replays: list[BkrReplay | bytes],
    *,
    preserve_aka_actions: bool = False,
) -> BkrSidecarBatch:
    """Rayon-parallel batch decoder converting many ``.bkr`` blobs into a single contiguous ``BkrSidecarBatch``."""
    blobs = [r.to_bytes() if isinstance(r, BkrReplay) else bytes(r) for r in replays]
    flat_buf, offsets = _native.bkr_batch_extract_sidecar_bytes(
        blobs,
        preserve_aka_actions=bool(preserve_aka_actions),
    )
    arr = np.frombuffer(flat_buf, dtype=SIDECAR_DTYPE)
    off_arr = np.asarray(offsets, dtype=np.uint32)
    return BkrSidecarBatch(records=arr, game_offsets=off_arr)


__all__ = [
    "BKR_FOOTER_BYTES",
    "BKR_HEADER_BYTES",
    "BKR_MAGIC",
    "KYOKU_KEYFRAME_BYTES",
    "SIDECAR_DTYPE",
    "SIDECAR_FRAME_BYTES",
    "BkrReplay",
    "BkrSidecarBatch",
    "batch_extract_bkr_sidecars",
    "load_bkr",
    "save_bkr",
]
