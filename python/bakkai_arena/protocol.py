"""Stateless RiichiLab-style match protocol, `BAP1` zero-JSON binary wire protocol,
and `MjaiBotAdapter` edge compatibility bridge (`bakkai_arena.protocol`).

Separates authoritative Mahjong rule execution, private-information masking, request/revision
tokens, lossless candidate menus (including red-five vs normal-five actions), and timeout
fallbacks from downstream server concerns (rooms, authentication, clocks, reconnection, persistence).
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Any, Callable

import numpy as np

PROTOCOL_VERSION = "bakkai.arena.protocol.v1"
PUBLIC_SNAPSHOT_SCHEMA = "bakkai.arena.public-snapshot.v1"
SEAT_VIEW_SCHEMA = "bakkai.arena.seat-view.v1"

BAP_DECISION_MAGIC = b"BAP1"
BAP_ACTION_MAGIC = b"BAPA"
BAP_RECEIPT_MAGIC = b"BAPR"
BAP_DECISION_HEADER_BYTES = 256
BAP_CANDIDATE_BYTES = 16
BAP_ACTION_BYTES = 24
BAP_RECEIPT_BYTES = 32

CANDIDATE_KIND_CODES: dict[int, str] = {
    0: "Discard",
    1: "RiichiDiscard",
    2: "Chi",
    3: "Pon",
    4: "KanOpen",
    5: "KanClosed",
    6: "KanAdded",
    7: "Kita",
    8: "Tsumo",
    9: "Ron",
    10: "AbortNine",
    11: "Pass",
}

BAP_STATUS_CODES: dict[int, str] = {
    0: "rejected",
    1: "applied",
    2: "accepted_pending",
}

BAP_REASON_CODES: dict[int, str | None] = {
    0: None,
    1: "invalid-seat",
    2: "stale-revision",
    3: "match-hash-mismatch",
    4: "already-submitted",
    5: "inactive-seat",
    6: "invalid-candidate",
}

# Exact 256-byte cache-line aligned NumPy structured dtype matching Rust `BapDecisionHeader`.
BAP_HEADER_DTYPE = np.dtype(
    [
        ("magic", "S4"),
        ("match_id_hash", "<u8"),
        ("revision", "<u4"),
        ("deadline_ms", "<u8"),
        ("default_idx", "<u2"),
        ("candidate_count", "<u2"),
        ("event_window_len", "<u2"),
        ("seat", "u1"),
        ("num_players", "u1"),
        ("phase", "u1"),
        ("round_wind", "u1"),
        ("oya", "u1"),
        ("honba", "u1"),
        ("riichi_sticks", "u1"),
        ("wall_remaining", "u1"),
        ("shanten", "i1"),
        ("drawn_tid", "u1"),
        ("last_discard_seat", "u1"),
        ("last_discard_tid", "u1"),
        ("riichi_packed", "u1"),
        ("concealed_len", "u1"),
        ("concealed_tids", "u1", (14,)),
        ("dora_indicators", "u1", (5,)),
        ("furiten_flags", "u1"),
        ("scores", "<i4", (4,)),
        ("own_hand_base5", "<u4", (4,)),
        ("public_unseen_base5", "<u4", (4,)),
        ("melds_packed", "<u4", (4, 4)),
        ("own_present_mask64", "<u8"),
        ("own_wait_mask64", "<u8"),
        ("safe_masks64", "<u8", (4,)),
        ("own_pon_mask64", "<u8"),
        ("own_chi_mask64", "<u8"),
        ("own_kan_mask64", "<u8"),
        ("exhausted_mask64", "<u8"),
    ],
    align=False,
)
assert BAP_HEADER_DTYPE.itemsize == BAP_DECISION_HEADER_BYTES

# Exact 16-byte NumPy structured dtype matching Rust `BapCandidate`.
BAP_CANDIDATE_DTYPE = np.dtype(
    [
        ("candidate_idx", "<u2"),
        ("action_id_aka", "u1"),
        ("kind_code", "u1"),
        ("tile_id", "u1"),
        ("source_seat", "u1"),
        ("source_tid", "u1"),
        ("flags", "u1"),
        ("consume_ids", "u1", (4,)),
        ("_pad", "u1", (4,)),
    ],
    align=False,
)
assert BAP_CANDIDATE_DTYPE.itemsize == BAP_CANDIDATE_BYTES

_ACTION_STRUCT = struct.Struct("<4sBBHQII")
_RECEIPT_STRUCT = struct.Struct("<4sBBBBQIIBB6x")
assert _ACTION_STRUCT.size == BAP_ACTION_BYTES
assert _RECEIPT_STRUCT.size == BAP_RECEIPT_BYTES


def make_request_id(match_id: str, revision: int, seat: int) -> str:
    """Return the canonical request identifier ``{match_id}:rev{revision}:seat{seat}``."""
    return f"{match_id}:rev{int(revision)}:seat{int(seat)}"


def unpack_event_word32(word: int) -> tuple[int, int, int, int]:
    """Unpack ``EventWord32`` into ``(opcode, actor, tid, payload18)``."""
    w = int(word) & 0xFFFF_FFFF
    return (w & 0xF, (w >> 4) & 0x3, (w >> 6) & 0xFF, (w >> 14) & 0x3_FFFF)


def hash_match_id64(match_id: str) -> int:
    """Deterministic 64-bit FNV-1a hash matching Rust ``arena_rules::binary_protocol::hash_match_id64``."""
    h = 0xCBF2_9CE4_8422_2325
    for b in match_id.encode("utf-8"):
        h ^= b
        h = (h * 0x0100_0000_01B3) & 0xFFFF_FFFF_FFFF_FFFF
    return h


def encode_binary_action(
    match_id: str | int,
    revision: int,
    seat: int,
    candidate_idx: int,
    *,
    dt_ms: int = 0,
    verify_match_hash: bool = True,
) -> bytes:
    """Pack a fixed ``24-byte`` ``BAPA`` binary action submission packet."""
    mh = int(match_id) if isinstance(match_id, int) else hash_match_id64(match_id)
    flags = 1 if verify_match_hash else 0
    return _ACTION_STRUCT.pack(
        BAP_ACTION_MAGIC,
        int(seat) & 0xFF,
        flags,
        int(candidate_idx) & 0xFFFF,
        mh & 0xFFFF_FFFF_FFFF_FFFF,
        int(revision) & 0xFFFF_FFFF,
        int(dt_ms) & 0xFFFF_FFFF,
    )


@dataclass(frozen=True)
class BinaryActionReceipt:
    """Decoded ``32-byte`` ``BAPR`` binary receipt."""

    seat: int
    accepted: bool
    status_code: int
    status: str
    reason_code: int
    reason: str | None
    match_id_hash: int
    submitted_revision: int
    current_revision: int
    active_seats_mask: int
    match_ended: bool

    @property
    def active_seats(self) -> tuple[int, ...]:
        return tuple(s for s in range(4) if (self.active_seats_mask >> s) & 1)


def decode_binary_receipt(raw: bytes | memoryview) -> BinaryActionReceipt:
    """Unpack a ``32-byte`` ``BAPR`` binary receipt packet in `< 1 µs`."""
    mv = memoryview(raw)
    if len(mv) != BAP_RECEIPT_BYTES:
        raise ValueError(f"expected {BAP_RECEIPT_BYTES}-byte BAPR receipt, got {len(mv)}")
    (
        magic,
        seat,
        accepted,
        status_code,
        reason_code,
        match_id_hash,
        submitted_rev,
        current_rev,
        active_mask,
        match_ended,
    ) = _RECEIPT_STRUCT.unpack(mv)
    if magic != BAP_RECEIPT_MAGIC:
        raise ValueError(f"invalid BAPR receipt magic: {magic!r}")
    return BinaryActionReceipt(
        seat=int(seat),
        accepted=bool(accepted),
        status_code=int(status_code),
        status=BAP_STATUS_CODES.get(int(status_code), "rejected"),
        reason_code=int(reason_code),
        reason=BAP_REASON_CODES.get(int(reason_code), "invalid-candidate"),
        match_id_hash=int(match_id_hash),
        submitted_revision=int(submitted_rev),
        current_revision=int(current_rev),
        active_seats_mask=int(active_mask),
        match_ended=bool(match_ended),
    )


@dataclass(frozen=True)
class BinaryDecisionView:
    """Zero-copy NumPy view over a ``BAP1`` binary decision packet."""

    raw: bytes
    header: np.void              # Scalar record of BAP_HEADER_DTYPE (256 B)
    candidates: np.ndarray       # [K] structured array of BAP_CANDIDATE_DTYPE (16 B each)
    event_words: np.ndarray      # [W] uint32 seat-masked EventWord32 stream

    @classmethod
    def from_bytes(cls, raw: bytes) -> "BinaryDecisionView":
        if len(raw) < BAP_DECISION_HEADER_BYTES or raw[:4] != BAP_DECISION_MAGIC:
            raise ValueError("invalid BAP1 binary decision packet")
        hdr = np.frombuffer(raw, dtype=BAP_HEADER_DTYPE, count=1, offset=0)[0]
        k = int(hdr["candidate_count"])
        w = int(hdr["event_window_len"])
        expected = BAP_DECISION_HEADER_BYTES + k * BAP_CANDIDATE_BYTES + w * 4
        if len(raw) != expected:
            raise ValueError(f"truncated/corrupt BAP1 packet: len={len(raw)} != expected={expected}")
        cands = np.frombuffer(
            raw,
            dtype=BAP_CANDIDATE_DTYPE,
            count=k,
            offset=BAP_DECISION_HEADER_BYTES,
        )
        ev_offset = BAP_DECISION_HEADER_BYTES + k * BAP_CANDIDATE_BYTES
        events = np.frombuffer(raw, dtype=np.dtype("<u4"), count=w, offset=ev_offset)
        return cls(raw=raw, header=hdr, candidates=cands, event_words=events)

    @property
    def revision(self) -> int:
        return int(self.header["revision"])

    @property
    def seat(self) -> int:
        return int(self.header["seat"])

    @property
    def default_idx(self) -> int:
        return int(self.header["default_idx"])

    @property
    def match_id_hash(self) -> int:
        return int(self.header["match_id_hash"])

    def encode_reply(self, candidate_idx: int, *, dt_ms: int = 0) -> bytes:
        """Build a 24-byte ``BAPA`` reply directly from this packet's header metadata."""
        return encode_binary_action(
            int(self.header["match_id_hash"]),
            int(self.header["revision"]),
            int(self.header["seat"]),
            int(candidate_idx),
            dt_ms=dt_ms,
        )

    def to_torch(self, device: str | Any = "cpu") -> dict[str, Any]:
        """Materialize key bitpacked arrays as PyTorch tensors for GPU inference servers."""
        import torch

        dev = torch.device(device)
        h = self.header
        return {
            "own_hand_base5": torch.as_tensor(np.array(h["own_hand_base5"], dtype=np.int64), device=dev),
            "public_unseen_base5": torch.as_tensor(
                np.array(h["public_unseen_base5"], dtype=np.int64), device=dev
            ),
            "melds_packed": torch.as_tensor(np.array(h["melds_packed"], dtype=np.int64), device=dev),
            "scores": torch.as_tensor(np.array(h["scores"], dtype=np.int32), device=dev),
            "own_present_mask64": torch.as_tensor(
                np.asarray(h["own_present_mask64"], dtype=np.uint64).view(np.int64).copy(),
                device=dev,
            ),
            "own_wait_mask64": torch.as_tensor(
                np.asarray(h["own_wait_mask64"], dtype=np.uint64).view(np.int64).copy(),
                device=dev,
            ),
            "safe_masks64": torch.as_tensor(
                np.ascontiguousarray(h["safe_masks64"], dtype=np.uint64).view(np.int64).copy(),
                device=dev,
            ),
            "action_ids_aka": torch.as_tensor(
                np.array(self.candidates["action_id_aka"], dtype=np.int64), device=dev
            ),
            "event_words": torch.as_tensor(np.array(self.event_words, dtype=np.int64), device=dev),
        }


@dataclass(frozen=True)
class CandidateOption:
    id: str
    kind: str
    tile_id: int | None
    pai: str | None
    consume_ids: tuple[int, ...]
    consumed: tuple[str, ...]
    source_seat: int | None
    source_pai: str | None
    tsumogiri: bool
    riichi: bool

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CandidateOption":
        return cls(
            id=str(d["id"]),
            kind=str(d["kind"]),
            tile_id=None if d.get("tileId") is None else int(d["tileId"]),
            pai=None if d.get("pai") is None else str(d["pai"]),
            consume_ids=tuple(int(x) for x in d.get("consumeIds", ())),
            consumed=tuple(str(x) for x in d.get("consumed", ())),
            source_seat=None if d.get("sourceSeat") is None else int(d["sourceSeat"]),
            source_pai=None if d.get("sourcePai") is None else str(d["sourcePai"]),
            tsumogiri=bool(d.get("tsumogiri", False)),
            riichi=bool(d.get("riichi", False)),
        )


@dataclass(frozen=True)
class DecisionRequest:
    protocol: str
    match_id: str
    request_id: str
    revision: int
    seat: int
    phase: str
    deadline_ms: int | None
    default_candidate_id: str
    candidates: tuple[CandidateOption, ...]
    view: dict[str, Any]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DecisionRequest":
        if d.get("protocol") != PROTOCOL_VERSION:
            raise ValueError(f"unsupported protocol version: {d.get('protocol')!r}")
        return cls(
            protocol=str(d["protocol"]),
            match_id=str(d["matchId"]),
            request_id=str(d["requestId"]),
            revision=int(d["revision"]),
            seat=int(d["seat"]),
            phase=str(d["phase"]),
            deadline_ms=None if d.get("deadlineMs") is None else int(d["deadlineMs"]),
            default_candidate_id=str(d["defaultCandidateId"]),
            candidates=tuple(CandidateOption.from_dict(c) for c in d.get("candidates", ())),
            view=dict(d["view"]),
        )


@dataclass(frozen=True)
class ActionReceipt:
    protocol: str
    match_id: str
    request_id: str
    seat: int
    submitted_revision: int
    current_revision: int
    accepted: bool
    status: str
    reason: str | None
    candidate_id: str
    active_seats: tuple[int, ...]
    match_ended: bool

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ActionReceipt":
        if d.get("protocol") != PROTOCOL_VERSION:
            raise ValueError(f"unsupported protocol version: {d.get('protocol')!r}")
        return cls(
            protocol=str(d["protocol"]),
            match_id=str(d["matchId"]),
            request_id=str(d["requestId"]),
            seat=int(d["seat"]),
            submitted_revision=int(d["submittedRevision"]),
            current_revision=int(d["currentRevision"]),
            accepted=bool(d["accepted"]),
            status=str(d["status"]),
            reason=None if d.get("reason") is None else str(d["reason"]),
            candidate_id=str(d.get("candidateId", "")),
            active_seats=tuple(int(s) for s in d.get("activeSeats", ())),
            match_ended=bool(d.get("matchEnded", False)),
        )


class MjaiBotAdapter:
    """Edge compatibility wrapper bridging legacy Mortal / MJAI bots onto ``ArenaGame``
    without polluting the core native protocol with MJAI string serialization.

    ``bot`` may be either:
    - a callable ``bot(events: list[dict[str, Any]]) -> dict[str, Any]`` returning an MJAI action dict, or
    - an object with ``.react(events_jsonl: str) -> str`` (Mortal/Librosriichi ``Bot.react`` convention).
    """

    def __init__(self, seat: int, bot: Callable[[list[dict[str, Any]]], dict[str, Any]] | Any) -> None:
        self.seat = int(seat)
        self.bot = bot
        self._mjai_cursor = 0
        self._skip_next_own_reach = False

    def reset_cursor(self) -> None:
        self._mjai_cursor = 0
        self._skip_next_own_reach = False

    def _consume_events(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self._skip_next_own_reach and events:
            first = events[0]
            if first.get("type") == "reach" and first.get("actor") == self.seat:
                events = events[1:]
            self._skip_next_own_reach = False
        return events

    def _invoke_bot(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        import json

        if not events:
            return {"type": "none"}
        if hasattr(self.bot, "react") and callable(self.bot.react):
            out_raw = '{"type":"none"}'
            for ev in events:
                line = json.dumps(ev, separators=(",", ":"))
                res = self.bot.react(line)
                if res:
                    out_raw = str(res)
            parsed = json.loads(out_raw) if out_raw else {"type": "none"}
            if not isinstance(parsed, dict):
                raise ValueError("expected JSON object from MJAI bot")
            return parsed
        out = self.bot(events)
        if out is None:
            return {"type": "none"}
        if not isinstance(out, dict):
            raise ValueError("expected dict action from MJAI bot")
        return dict(out)

    @staticmethod
    def match_mjai_action_to_candidate(
        mjai_act: dict[str, Any],
        candidates: list[dict[str, Any]] | tuple[CandidateOption, ...],
        default_candidate_id: str,
        *,
        declared_reach: bool = False,
    ) -> str:
        opts = [
            c if isinstance(c, CandidateOption) else CandidateOption.from_dict(c)
            for c in candidates
        ]
        t = str(mjai_act.get("type", "none"))
        if t == "none":
            for c in opts:
                if c.kind == "Pass":
                    return c.id
            return default_candidate_id
        if t == "hora":
            for c in opts:
                if c.kind in ("Tsumo", "Ron"):
                    return c.id
        elif t == "ryukyoku":
            for c in opts:
                if c.kind == "AbortNine":
                    return c.id
        elif t in ("kita", "nuki", "nukidora"):
            for c in opts:
                if c.kind == "Kita":
                    return c.id
        elif t == "dahai":
            want_kind = "RiichiDiscard" if declared_reach else "Discard"
            pai = mjai_act.get("pai")
            tsumo = bool(mjai_act.get("tsumogiri", False))
            for c in opts:
                if c.kind == want_kind and c.pai == pai and c.tsumogiri == tsumo:
                    return c.id
            for c in opts:
                if c.kind == want_kind and c.pai == pai:
                    return c.id
        elif t in ("chi", "pon", "daiminkan"):
            kind_map = {"chi": "Chi", "pon": "Pon", "daiminkan": "KanOpen"}
            want_kind = kind_map[t]
            want_cons = sorted(str(x) for x in mjai_act.get("consumed", ()))
            for c in opts:
                if c.kind == want_kind and sorted(c.consumed) == want_cons:
                    return c.id
        elif t == "ankan":
            want_cons = sorted(str(x) for x in mjai_act.get("consumed", ()))
            for c in opts:
                if c.kind == "KanClosed" and sorted(c.consumed) == want_cons:
                    return c.id
        elif t == "kakan":
            pai = mjai_act.get("pai")
            for c in opts:
                if c.kind == "KanAdded" and c.pai == pai:
                    return c.id
        return default_candidate_id

    def select_candidate_id(self, game: Any, *, deadline_ms: int | None = None) -> tuple[int, str] | None:
        """Fetch incremental MJAI events for ``self.seat`` via ``include_mjai=True`` and map the
        bot's MJAI reply to `(revision, candidate_id)` (or `None` if ``self.seat`` is inactive).
        """
        req = game.decision_request(
            self.seat,
            deadline_ms=deadline_ms,
            include_mjai=True,
            since_mjai_idx=self._mjai_cursor,
        )
        if req is None:
            return None
        view = req["view"]
        events = self._consume_events(list(view.get("mjaiEvents", ())))
        self._mjai_cursor = int(view.get("nextLogIndex", self._mjai_cursor))

        act = self._invoke_bot(events)
        cands = req["candidates"]

        def _cand_kind(cand: Any) -> str:
            return cand.kind if isinstance(cand, CandidateOption) else str(cand.get("kind", ""))

        def _cand_id(cand: Any) -> str:
            return cand.id if isinstance(cand, CandidateOption) else str(cand.get("id", ""))

        declared_reach = False
        can_riichi = any(_cand_kind(c) == "RiichiDiscard" for c in cands)
        if act.get("type") == "reach" and can_riichi:
            declared_reach = True
            act = self._invoke_bot([{"type": "reach", "actor": self.seat}])

        cid = self.match_mjai_action_to_candidate(
            act,
            cands,
            req["defaultCandidateId"],
            declared_reach=declared_reach,
        )
        if declared_reach and any(_cand_id(c) == cid and _cand_kind(c) == "RiichiDiscard" for c in cands):
            self._skip_next_own_reach = True
        return int(req["revision"]), cid

    def flush_events(self, game: Any) -> list[dict[str, Any]]:
        """Deliver any unseen trailing MJAI events (e.g., final `hora`/`ryukyoku`, `end_kyoku`,
        `end_game`) to ``self.bot`` and advance the cursor.
        """
        view = game.seat_view(
            self.seat,
            include_mjai=True,
            since_mjai_idx=self._mjai_cursor,
        )
        events = self._consume_events(list(view.get("mjaiEvents", ())))
        self._mjai_cursor = int(view.get("nextLogIndex", self._mjai_cursor))
        if events:
            self._invoke_bot(events)
        return events

    def step_if_active(self, game: Any, *, dt_ms: int = 0) -> dict[str, Any] | None:
        """Select and submit an action onto ``game`` if ``self.seat`` is currently active."""
        if game.done():
            self.flush_events(game)
            return None
        picked = self.select_candidate_id(game)
        if picked is None:
            return None
        rev, cid = picked
        return game.submit(rev, self.seat, cid, dt_ms=dt_ms)


__all__ = [
    "BAP_ACTION_BYTES",
    "BAP_ACTION_MAGIC",
    "BAP_CANDIDATE_BYTES",
    "BAP_CANDIDATE_DTYPE",
    "BAP_DECISION_HEADER_BYTES",
    "BAP_DECISION_MAGIC",
    "BAP_HEADER_DTYPE",
    "BAP_RECEIPT_BYTES",
    "BAP_RECEIPT_MAGIC",
    "CANDIDATE_KIND_CODES",
    "PROTOCOL_VERSION",
    "PUBLIC_SNAPSHOT_SCHEMA",
    "SEAT_VIEW_SCHEMA",
    "ActionReceipt",
    "BinaryActionReceipt",
    "BinaryDecisionView",
    "CandidateOption",
    "DecisionRequest",
    "MjaiBotAdapter",
    "decode_binary_receipt",
    "encode_binary_action",
    "hash_match_id64",
    "make_request_id",
    "unpack_event_word32",
]
