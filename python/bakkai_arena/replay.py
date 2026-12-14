"""Replay toolkit supporting MJAI JSONL/gzip, Majsoul, Tenhou XML & archives, and SHA-256 journals."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

from . import _native
from .rules import GameRule, preset_rule

MjaiReplay = _native.MjaiReplay
MjSoulReplay = _native.MjSoulReplay


MAX_MJAI_GZIP_DECOMPRESSED_BYTES = 256 * 1024 * 1024


def _read_gzip_limited(path: Path, *, max_bytes: int = MAX_MJAI_GZIP_DECOMPRESSED_BYTES) -> bytes:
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


def load_mjai(
    path: str | Path,
    *,
    max_decompressed_bytes: int = MAX_MJAI_GZIP_DECOMPRESSED_BYTES,
) -> list[dict[str, Any]]:
    p = Path(path)
    if p.suffix.lower() == ".gz":
        raw = _read_gzip_limited(p, max_bytes=max_decompressed_bytes)
        text = raw.decode("utf-8")
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_mjai(path: str | Path, events: list[dict[str, Any]]) -> None:
    p = Path(path)
    text = "".join(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n" for ev in events)
    if p.suffix.lower() == ".gz":
        with gzip.open(p, "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        p.write_text(text, encoding="utf-8")


def events_to_jsonl(events: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n" for ev in events)


def jsonl_to_events(jsonl_text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in jsonl_text.splitlines() if line.strip()]


def validate_mjai(
    events_or_jsonl: list[dict[str, Any]] | str,
    *,
    rule: GameRule | str | None = None,
) -> int:
    text = events_or_jsonl if isinstance(events_or_jsonl, str) else events_to_jsonl(events_or_jsonl)
    resolved = preset_rule(rule) if isinstance(rule, str) else rule
    return int(_native.validate_mjai_jsonl(text, resolved))


def mask_mjai_for_seat(events_or_jsonl: list[dict[str, Any]] | str, viewer_seat: int) -> list[dict[str, Any]]:
    text = events_or_jsonl if isinstance(events_or_jsonl, str) else events_to_jsonl(events_or_jsonl)
    masked_text = _native.mask_mjai_for_seat_jsonl(text, int(viewer_seat))
    return jsonl_to_events(masked_text)


def deal_fingerprint(events_or_jsonl: list[dict[str, Any]] | str) -> str | None:
    text = events_or_jsonl if isinstance(events_or_jsonl, str) else events_to_jsonl(events_or_jsonl)
    return _native.deal_fingerprint_jsonl(text)


def convert_tenhou_xml(xml_text: str) -> list[dict[str, Any]]:
    """Convert a native Tenhou ``<mjloggm>`` XML string into standard MJAI event dicts."""
    jsonl = _native.tenhou_xml_to_mjai_jsonl(xml_text)
    return jsonl_to_events(jsonl)


def parse_tenhou_archive_line(line: str) -> dict[str, Any]:
    """Parse one Tenhou JSONL archive row ``{"game_id": ..., "log": ...}``."""
    return json.loads(_native.parse_tenhou_archive_json(line))


def _coerce_replay_bytes(data: bytes | bytearray | memoryview | str) -> bytes:
    if isinstance(data, str):
        return data.encode("utf-8")
    return bytes(data)


def detect_replay_format(data: bytes | bytearray | memoryview | str) -> str | None:
    """Detect replay format (``bkr``, ``holojong``, ``riichicity``, ``tenhou-xml``, ``mjai``)."""
    return _native.detect_replay_format_bytes(_coerce_replay_bytes(data))


def extract_holojong_players(data: bytes | bytearray | memoryview) -> list[str]:
    """Decode a hololive mahjong ``.rec`` binary and return seat-ordered player names."""
    return list(_native.extract_holojong_players_bytes(bytes(data)))


def convert_holojong_rec(data: bytes | bytearray | memoryview) -> list[dict[str, Any]]:
    """Convert a hololive mahjong ``.rec`` binary into canonical MJAI event dicts."""
    jsonl = _native.holojong_rec_to_mjai_jsonl(bytes(data))
    return jsonl_to_events(jsonl)


def convert_riichicity_json(json_text: str) -> list[dict[str, Any]]:
    """Convert a Riichi City (麻雀一番街) JSON replay string into canonical MJAI event dicts."""
    jsonl = _native.riichicity_json_to_mjai_jsonl(json_text)
    return jsonl_to_events(jsonl)


def convert_replay_to_bkr(
    data: bytes | bytearray | memoryview | str,
    *,
    format: str | None = None,
    rule: GameRule | str | None = None,
    record_pass_meta: bool = False,
    include_sidecar: bool = False,
) -> tuple[str, BkrReplay]:
    """Unified entrypoint: convert any supported replay into ``(detected_format, BkrReplay)``."""
    resolved = preset_rule(rule) if isinstance(rule, str) else rule
    fmt, raw = _native.convert_replay_to_bkr_bytes(
        _coerce_replay_bytes(data),
        format=format,
        rule=resolved,
        record_pass_meta=record_pass_meta,
        include_sidecar=include_sidecar,
    )
    return str(fmt), BkrReplay(bytes(raw))


def convert_replay_to_mjai(
    data: bytes | bytearray | memoryview | str,
    *,
    format: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Unified entrypoint: convert any supported replay into ``(detected_format, mjai_events)``."""
    fmt, jsonl = _native.convert_replay_to_mjai_jsonl(
        _coerce_replay_bytes(data),
        format=format,
    )
    return str(fmt), jsonl_to_events(jsonl)


class ReplayJournal:
    """Tamper-evident SHA-256 hash-chained replay journal."""

    def __init__(self) -> None:
        self._writer = _native.ReplayJournalWriter()

    def push(self, row: dict[str, Any]) -> str:
        return str(self._writer.push_json(json.dumps(row, ensure_ascii=False)))

    @property
    def chain_hash(self) -> str:
        return str(self._writer.chain_hash())

    @property
    def status(self) -> str:
        return str(self._writer.status())

    def to_bytes(self) -> bytes:
        return bytes(self._writer.to_bytes())

    @staticmethod
    def verify(journal_bytes: bytes | bytearray) -> dict[str, Any]:
        return json.loads(_native.verify_replay_journal_json(bytes(journal_bytes)))


from .bkr import BkrReplay, BkrSidecarBatch, batch_extract_bkr_sidecars, load_bkr, save_bkr  # noqa: E402


__all__ = [
    "BkrReplay",
    "BkrSidecarBatch",
    "MjSoulReplay",
    "MjaiReplay",
    "ReplayJournal",
    "batch_extract_bkr_sidecars",
    "convert_holojong_rec",
    "convert_replay_to_bkr",
    "convert_replay_to_mjai",
    "convert_riichicity_json",
    "convert_tenhou_xml",
    "deal_fingerprint",
    "detect_replay_format",
    "events_to_jsonl",
    "extract_holojong_players",
    "jsonl_to_events",
    "load_bkr",
    "load_mjai",
    "mask_mjai_for_seat",
    "parse_tenhou_archive_line",
    "save_bkr",
    "save_mjai",
    "validate_mjai",
]
