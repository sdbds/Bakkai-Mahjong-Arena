"""Ladder Matchmaker, Action-Clocked `RoomRunner`, Built-in Anchor Bot Participants,
and Live Spectator Hub (`bakkai_arena.server.matchmaker`).
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field, replace
import inspect
import ipaddress
import json
import logging
import secrets
import time
from typing import Any

import numpy as np

from ..lut import shanten_34, shanten_34_3p
from ..protocol import (
    BinaryDecisionView,
    MjaiBotAdapter,
    decode_binary_receipt,
)
from ..rules import preset_rule
from ..vec_env import ArenaGame
from .oauth import OAuthConfig
from .store import (
    BUILTIN_ANCHORS,
    PT_SCALE,
    RATING_SYSTEM_NAME,
    VALID_ARENA_MODES,
    ArenaStore,
    BotProfile,
    is_bot_allowed_in_mode,
    normalize_mode,
)

logger = logging.getLogger(__name__)


class _BotDisconnectedError(ConnectionError):
    """Internal signal raised when a remote bot connection closes mid-turn."""

# Heuristic middle-tile utility matching `battle.FastShantenAgent`
_TILE_PENALTY = [
    1, 2, 3, 4, 5, 4, 3, 2, 1,
    1, 2, 3, 4, 5, 4, 3, 2, 1,
    1, 2, 3, 4, 5, 4, 3, 2, 1,
    0, 0, 0, 0, 0, 0, 0,
]


def _now_ms() -> int:
    return int(time.time() * 1000)


def _parse_json_object_reply(raw: Any, label: str = "JSON reply") -> dict[str, Any]:
    if isinstance(raw, (bytes, bytearray)):
        parsed = json.loads(raw.decode("utf-8"))
    elif isinstance(raw, str):
        parsed = json.loads(raw)
    elif isinstance(raw, dict):
        parsed = raw
    else:
        raise ValueError(f"expected JSON object for {label}")
    if not isinstance(parsed, dict):
        raise ValueError(f"expected JSON object for {label}")
    return parsed


@dataclass
class ArenaServerConfig:
    mode: str = "yonma"              # Default mode when client omits `?mode=`: "yonma" (4P) or "sanma" (3P)
    round_mode: str = "south"        # "south" (hanchan), "east", or "single"
    rule_preset: str | None = None   # Rule preset for default `mode` ("tenhou" / "sanma_tenhou")
    yonma_rule_preset: str | None = None  # Explicit rule preset for 4P Yonma arena
    sanma_rule_preset: str | None = None  # Explicit rule preset for 3P Sanma arena
    base_turn_ms: int = 5_000        # Per-decision base thinking clock (5s)
    bank_ms: int = 15_000            # Per-match reserve time bank (15s)
    disconnect_auto_win: bool = True  # Auto-execute Tsumo/Ron when a disconnected/timed-out seat can win
    anchor_fill_after_sec: float = 0.8  # Fill remaining ladder seats with built-in anchors after wait
    max_concurrent_rooms: int = 32
    send_timeout_sec: float = 2.0    # Per-frame WebSocket write timeout (Slowloris protection)
    ws_max_size: int = 256 * 1024    # Max inbound WebSocket frame size in bytes (256 KiB)
    max_spectators_global: int = 256
    max_spectators_per_room: int = 128
    max_spectators_per_ip: int = 16  # Per-IP concurrent spectator cap across global & room streams
    admin_token: str | None = None   # Admin token for `/api/bots/register` (closed by default unless configured)
    allow_open_registration: bool = False  # Explicit opt-in to allow unauthenticated bot registration
    root_path: str = ""              # Optional reverse-proxy URL prefix (e.g. "/arena")
    trusted_proxies: tuple[str, ...] = ("127.0.0.1", "::1")  # Proxy IPs/CIDRs trusted for forwarded headers
    spectator_delay_sec: float = 0.0  # Optional delay (seconds) on live spectator snapshots
    require_account: bool = False    # Require user account login before creating a Bot API key
    max_bots_per_user: int = 2       # Max bots a single user account may own
    max_bots_per_mode: int | None = 1  # Max bots per arena mode (1 yonma + 1 sanma; None disables)
    replay_retention_days: int | None = 30  # Delete `.bkr` files older than N days (None/0 disables)
    replay_max_total_bytes: int | None = 2 * 1024 * 1024 * 1024  # Total `.bkr` disk cap (2 GiB; None/0 disables)
    oauth: OAuthConfig = field(default_factory=OAuthConfig.from_env)
    oauth_http_transport: Any = None  # Optional httpx.AsyncBaseTransport for deterministic testing

    def __post_init__(self) -> None:
        self.mode = normalize_mode(self.mode)
        if not self.rule_preset:
            self.rule_preset = "sanma_tenhou" if self.mode == "sanma" else "tenhou"
        if not self.yonma_rule_preset:
            self.yonma_rule_preset = self.rule_preset if self.mode == "yonma" else "tenhou"
        if not self.sanma_rule_preset:
            self.sanma_rule_preset = self.rule_preset if self.mode == "sanma" else "sanma_tenhou"
        # Validate rule presets early so typos fail fast at server startup
        preset_rule(self.yonma_rule_preset)
        preset_rule(self.sanma_rule_preset)
        rp = (self.root_path or "").strip()
        if rp and not rp.startswith("/"):
            rp = "/" + rp
        self.root_path = rp.rstrip("/")
        raw_proxies = self.trusted_proxies
        if isinstance(raw_proxies, str):
            entries = [p.strip() for p in raw_proxies.split(",") if p.strip()]
        else:
            entries = [str(p).strip() for p in raw_proxies if str(p).strip()]
        for entry in entries:
            ipaddress.ip_network(entry, strict=False)
        self.trusted_proxies = tuple(entries)
        self.spectator_delay_sec = max(0.0, float(self.spectator_delay_sec))
        self.ws_max_size = max(1024, int(self.ws_max_size))
        self.max_spectators_per_ip = max(1, int(self.max_spectators_per_ip))
        if self.replay_retention_days is not None and int(self.replay_retention_days) <= 0:
            self.replay_retention_days = None
        if self.replay_max_total_bytes is not None and int(self.replay_max_total_bytes) <= 0:
            self.replay_max_total_bytes = None

    def rule_for_mode(self, mode: str) -> str:
        m = normalize_mode(mode, default=self.mode)
        return self.sanma_rule_preset or "sanma_tenhou" if m == "sanma" else self.yonma_rule_preset or "tenhou"


class BuiltinAnchorPlayer:
    """In-process zero-latency baseline bot (`Anchor-FastShanten`, `Anchor-ShantenDama`, `Anchor-Tsumogiri`)
    stepping directly over `ArenaGame` bit-packed candidates.
    """

    def __init__(self, bot_id: str) -> None:
        self.bot_id = bot_id
        self.declare_riichi = bot_id == "anchor-fast-shanten"
        self.tsumogiri_only = bot_id == "anchor-tsumogiri"

    def choose_candidate(self, game: ArenaGame, seat: int) -> str:
        req = game.decision_request(seat)
        if req is None:
            return ""
        cands = req["candidates"]
        default_cid = str(req["defaultCandidateId"])

        # 1. Always take Tsumo / Ron win!
        for c in cands:
            if c["kind"] in ("Tsumo", "Ron"):
                return str(c["id"])

        if self.tsumogiri_only:
            return default_cid

        # 2. Extract Kita in 3P if available
        for c in cands:
            if c["kind"] == "Kita":
                return str(c["id"])

        # 3. Declare Riichi if enabled and legal
        if self.declare_riichi:
            riichi_cands = [c for c in cands if c["kind"] == "RiichiDiscard"]
            if riichi_cands:
                return str(riichi_cands[0]["id"])

        # 4. Pass on opponent call windows
        if req["phase"] == "Respond":
            for c in cands:
                if c["kind"] == "Pass":
                    return str(c["id"])
            return default_cid

        # 5. Minimize shanten across all legal Discard candidates via O(1) MahJax LUT!
        disc_cands = [c for c in cands if c["kind"] == "Discard" and c.get("tileId") is not None]
        if not disc_cands:
            return default_cid

        own_hand = req["view"]["ownHand"]
        all_ids = list(own_hand["concealedIds"])
        if own_hand.get("drawnId") is not None:
            all_ids.append(int(own_hand["drawnId"]))

        counts = np.zeros(34, dtype=np.uint8)
        for tid in all_ids:
            counts[int(tid) // 4] += 1
        players_view = req["view"]["players"]
        is_sanma = len(players_view) == 3
        n_meld = len(players_view[seat]["melds"])
        sh_fn = shanten_34_3p if is_sanma else shanten_34

        best_cid = default_cid
        best_cost = 10_000_000
        for c in disc_cands:
            tid = int(c["tileId"])
            k34 = tid // 4
            if counts[k34] == 0:
                continue
            counts[k34] -= 1
            sh = sh_fn(counts, n_meld=n_meld)
            counts[k34] += 1
            is_aka = str(c.get("pai", "")).endswith("r")
            cost = int(sh) * 16 + _TILE_PENALTY[k34] + (2 if is_aka else 0)
            if cost < best_cost:
                best_cost = cost
                best_cid = str(c["id"])
        return best_cid


@dataclass
class RemoteBotConnection:
    """Live WebSocket connection for an authenticated remote AI bot (`bap1` | `json` | `mjai`)."""

    profile: BotProfile
    wire_mode: str                   # "bap1" | "json" | "mjai"
    ws: Any                          # FastAPI / Starlette WebSocket
    mode: str = "yonma"              # Arena division: "yonma" | "sanma"
    auto_queue: bool = True
    active_match_id: str | None = None
    active_seat: int | None = None
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending_reply: asyncio.Future[Any] | None = None
    incoming_replies: asyncio.Queue[Any] = field(default_factory=lambda: asyncio.Queue(maxsize=32))
    accepting_replies: bool = False
    closed: bool = False

    def deliver_reply(self, payload: Any) -> None:
        if self.pending_reply is not None and not self.pending_reply.done():
            self.pending_reply.set_result(payload)
            return
        if self.accepting_replies:
            if self.incoming_replies.full():
                try:
                    self.incoming_replies.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self.incoming_replies.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def drain_replies(self) -> None:
        while not self.incoming_replies.empty():
            try:
                self.incoming_replies.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def send_json(self, obj: dict[str, Any], *, timeout: float = 2.0) -> None:
        if self.closed:
            return
        payload = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        async with self.send_lock:
            if self.closed:
                return
            await asyncio.wait_for(self.ws.send_text(payload), timeout=max(0.05, timeout))

    async def send_bytes(self, data: bytes, *, timeout: float = 2.0) -> None:
        if self.closed:
            return
        async with self.send_lock:
            if self.closed:
                return
            await asyncio.wait_for(self.ws.send_bytes(data), timeout=max(0.05, timeout))


@dataclass
class ActiveRoomState:
    match_id: str
    mode: str
    round_mode: str
    rule_preset: str
    seed_hex: str
    started_at_ms: int
    game: ArenaGame
    seat_profiles: list[BotProfile]
    bank_remaining_ms: list[int]
    timeouts: list[int]
    total_steps: int = 0
    event_cursors: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    mjai_cursors: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    mjai_skip_own_reach: list[bool] = field(default_factory=lambda: [False, False, False, False])
    _spec_kyoku_key: tuple[Any, ...] | None = field(default=None, init=False, repr=False)
    _spec_bank_ms: list[int] = field(default_factory=list, init=False, repr=False)
    _spec_timeouts: list[int] = field(default_factory=list, init=False, repr=False)
    _last_public_summary: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _last_public_key: tuple[Any, ...] | None = field(default=None, init=False, repr=False)
    _spec_history: deque[tuple[float, dict[str, Any]]] = field(default_factory=deque, init=False, repr=False)
    _cached_spec_obj: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _cached_spec_json: str | None = field(default=None, init=False, repr=False)

    def _build_public_summary(self, *, delay_sec: float = 0.0) -> dict[str, Any]:
        snap = dict(self.game.snapshot())
        is_done = bool(snap.get("done") or snap.get("matchResult") is not None)
        in_response_window = bool(snap.get("responseWindow"))
        rnd = snap.get("round") or {}
        kyoku_key = (
            rnd.get("roundWind"),
            rnd.get("handNumber"),
            rnd.get("honba"),
            rnd.get("dealerSeat"),
        )
        if self._spec_kyoku_key != kyoku_key or len(self._spec_bank_ms) != len(self.seat_profiles):
            self._spec_kyoku_key = kyoku_key
            self._spec_bank_ms = list(self.bank_remaining_ms)
            self._spec_timeouts = list(self.timeouts)

        if in_response_window and not is_done and self._last_public_summary is not None:
            current = self._last_public_summary
        else:
            shown_bank = self.bank_remaining_ms if is_done else self._spec_bank_ms
            shown_timeouts = self.timeouts if is_done else self._spec_timeouts
            pub_key = (
                self.total_steps,
                snap.get("revision"),
                is_done,
                kyoku_key,
                tuple(shown_bank),
                tuple(shown_timeouts),
            )
            if (
                not in_response_window
                and self._last_public_summary is not None
                and self._last_public_key == pub_key
            ):
                current = self._last_public_summary
            else:
                # Always hide response-window pauses, active responder seats, and live mid-kyoku clock decay.
                snap["responseWindow"] = False
                snap["activeSeats"] = []
                current = {
                    "matchId": self.match_id,
                    "mode": self.mode,
                    "roundMode": self.round_mode,
                    "rulePreset": self.rule_preset,
                    "startedAtMs": self.started_at_ms,
                    "totalSteps": self.total_steps,
                    "seats": [
                        {
                            "seat": i,
                            "botId": p.bot_id,
                            "name": p.name,
                            "rating": round(p.rating, 2),
                            "mu": round(p.mu, 2),
                            "sigma": round(p.sigma, 2),
                            "ordinal": round(p.ordinal, 2),
                            "isAnchor": p.is_anchor,
                            "bankMs": shown_bank[i],
                            "timeouts": shown_timeouts[i],
                        }
                        for i, p in enumerate(self.seat_profiles)
                    ],
                    "snapshot": snap,
                }
                if not in_response_window or is_done:
                    self._last_public_summary = current
                    self._last_public_key = pub_key

        if delay_sec > 0.0:
            now_mono = time.monotonic()
            cur_rev = current["snapshot"].get("revision")
            if (
                not self._spec_history
                or self._spec_history[-1][1].get("totalSteps") != current["totalSteps"]
                or self._spec_history[-1][1].get("snapshot", {}).get("revision") != cur_rev
            ):
                self._spec_history.append((now_mono, current))
            cutoff = now_mono - float(delay_sec)
            while len(self._spec_history) >= 2 and self._spec_history[1][0] <= cutoff:
                self._spec_history.popleft()
            if len(self._spec_history) > 2048:
                # Keep index 0 anchored until an entry reaches `cutoff`, thinning only
                # intermediate snapshots so capping never jumps ahead into live state.
                items = list(self._spec_history)
                self._spec_history = deque([items[0], *items[1:-1:2], items[-1]])
            return self._spec_history[0][1]
        return current

    def spectator_summary(self, *, delay_sec: float = 0.0) -> dict[str, Any]:
        src = self._build_public_summary(delay_sec=delay_sec)
        return {
            **src,
            "seats": [dict(s) for s in src["seats"]],
            "snapshot": dict(src["snapshot"]),
        }

    def spectator_snapshot_json(self, *, delay_sec: float = 0.0) -> str:
        src = self._build_public_summary(delay_sec=delay_sec)
        if self._cached_spec_obj is src and self._cached_spec_json is not None:
            return self._cached_spec_json
        payload = json.dumps(
            {
                "type": "room_snapshot",
                "mode": self.mode,
                "room": src,
            },
            separators=(",", ":"),
            ensure_ascii=False,
        )
        self._cached_spec_obj = src
        self._cached_spec_json = payload
        return payload


class _SpectatorSession:
    """Per-spectator bounded non-blocking send queue drained by a dedicated writer task."""

    __slots__ = ("ws", "queue", "task", "is_global", "mode_filter", "match_id", "client_ip", "closed")

    def __init__(
        self,
        ws: Any,
        *,
        is_global: bool = False,
        mode_filter: str | None = None,
        match_id: str | None = None,
        client_ip: str = "",
        maxsize: int = 4,
    ) -> None:
        self.ws = ws
        self.queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=maxsize)
        self.task: asyncio.Task[None] | None = None
        self.is_global = is_global
        self.mode_filter = mode_filter
        self.match_id = match_id
        self.client_ip = client_ip
        self.closed = False

    def enqueue(self, payload: str) -> bool:
        if self.closed:
            return False
        if self.queue.full():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self.queue.put_nowait(payload)
            return True
        except asyncio.QueueFull:
            return False


class ArenaCoordinator:
    """Central asynchronous coordinator managing connected bots, separate Yonma/Sanma
    ladder matchmaking queues, action-clocked `ArenaGame` rooms, reconnect binding,
    and mode-scoped live spectator streams.
    """

    def __init__(self, store: ArenaStore, config: ArenaServerConfig | None = None) -> None:
        self.store = store
        self.config = config or ArenaServerConfig()
        self.connections: dict[str, RemoteBotConnection] = {}
        self.ladder_queues: dict[str, dict[str, float]] = {m: {} for m in VALID_ARENA_MODES}
        self.active_rooms: dict[str, ActiveRoomState] = {}
        self.room_tasks: dict[str, asyncio.Task[None]] = {}
        self.spectators_global: dict[Any, str | None] = {}
        self.spectators_room: dict[str, set[Any]] = {}
        self._spectator_sessions: dict[Any, _SpectatorSession] = {}
        self._spectator_ip_counts: dict[str, int] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._anchors = {bid: BuiltinAnchorPlayer(bid) for bid, _, _, _, _ in BUILTIN_ANCHORS}
        self._matchmaker_task: asyncio.Task[None] | None = None
        self._conn_gen_seq: int = 0
        self._conn_gen: dict[str, int] = {}
        self._pause_gen_seq: int = 0
        self._pause_gen: dict[str, int] = {}
        self._shutdown = False

    def _schedule_ws_close(self, ws: Any, *, code: int = 1000, reason: str = "") -> None:
        close_fn = getattr(ws, "close", None)
        if not callable(close_fn):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _do_close() -> None:
            try:
                res = close_fn(code=code, reason=reason)
                if inspect.isawaitable(res):
                    await asyncio.wait_for(res, timeout=min(1.0, self.config.send_timeout_sec))
            except Exception:
                pass

        task = loop.create_task(_do_close())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _start_spectator_writer(self, session: _SpectatorSession) -> None:
        if session.closed or (session.task is not None and not session.task.done()):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._spectator_writer_loop(session))
        session.task = task
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _spectator_writer_loop(self, session: _SpectatorSession) -> None:
        try:
            while not session.closed and not self._shutdown:
                payload = await session.queue.get()
                if payload is None or session.closed:
                    break
                try:
                    await asyncio.wait_for(
                        session.ws.send_text(payload),
                        timeout=max(0.05, self.config.send_timeout_sec),
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    self._evict_spectator_session(
                        session, close_code=1008, close_reason="slow consumer"
                    )
                    break
        except asyncio.CancelledError:
            pass

    def _evict_spectator_session(
        self,
        session: _SpectatorSession,
        *,
        close_code: int | None = None,
        close_reason: str = "",
    ) -> None:
        ws = session.ws
        session.closed = True
        removed = self._spectator_sessions.pop(ws, None)
        if removed is not None and removed.client_ip:
            cur = self._spectator_ip_counts.get(removed.client_ip, 0)
            if cur <= 1:
                self._spectator_ip_counts.pop(removed.client_ip, None)
            else:
                self._spectator_ip_counts[removed.client_ip] = cur - 1
        if session.is_global:
            self.spectators_global.pop(ws, None)
        if session.match_id is not None:
            subs = self.spectators_room.get(session.match_id)
            if subs is not None:
                subs.discard(ws)
                if not subs and self.spectators_room.get(session.match_id) is subs:
                    self.spectators_room.pop(session.match_id, None)
        cur_task: asyncio.Task[Any] | None = None
        try:
            cur_task = asyncio.current_task()
        except RuntimeError:
            cur_task = None
        if session.task is not None and not session.task.done() and session.task is not cur_task:
            session.task.cancel()
        if close_code is not None:
            self._schedule_ws_close(ws, code=close_code, reason=close_reason)

    def can_accept_spectator_ip(self, client_ip: str) -> bool:
        if not client_ip:
            return True
        return self._spectator_ip_counts.get(client_ip, 0) < self.config.max_spectators_per_ip

    def register_global_spectator(
        self, ws: Any, mode: str | None, *, client_ip: str = ""
    ) -> _SpectatorSession:
        existing = self._spectator_sessions.get(ws)
        if existing is not None:
            self._evict_spectator_session(existing)
        self.spectators_global[ws] = mode
        session = _SpectatorSession(
            ws, is_global=True, mode_filter=mode, client_ip=client_ip, maxsize=4
        )
        self._spectator_sessions[ws] = session
        if client_ip:
            self._spectator_ip_counts[client_ip] = self._spectator_ip_counts.get(client_ip, 0) + 1
        self._start_spectator_writer(session)
        return session

    def unregister_global_spectator(self, ws: Any) -> None:
        self.spectators_global.pop(ws, None)
        session = self._spectator_sessions.get(ws)
        if session is not None:
            self._evict_spectator_session(session)

    def register_room_spectator(
        self, match_id: str, ws: Any, *, client_ip: str = ""
    ) -> set[Any]:
        existing = self._spectator_sessions.get(ws)
        if existing is not None:
            self._evict_spectator_session(existing)
        subs = self.spectators_room.setdefault(match_id, set())
        subs.add(ws)
        session = _SpectatorSession(
            ws, is_global=False, match_id=match_id, client_ip=client_ip, maxsize=4
        )
        self._spectator_sessions[ws] = session
        if client_ip:
            self._spectator_ip_counts[client_ip] = self._spectator_ip_counts.get(client_ip, 0) + 1
        self._start_spectator_writer(session)
        return subs

    def unregister_room_spectator(
        self,
        match_id: str,
        ws: Any,
        subs: set[Any] | None = None,
    ) -> None:
        target_subs = subs if subs is not None else self.spectators_room.get(match_id)
        if target_subs is not None:
            target_subs.discard(ws)
            if not target_subs and self.spectators_room.get(match_id) is target_subs:
                self.spectators_room.pop(match_id, None)
        session = self._spectator_sessions.get(ws)
        if session is not None:
            self._evict_spectator_session(session)

    def enqueue_spectator_text(self, ws: Any, payload: str) -> bool:
        """Non-blocking bounded enqueue onto ``ws``'s dedicated writer queue (drops oldest if full)."""
        session = self._spectator_sessions.get(ws)
        if session is None or session.closed:
            return False
        self._start_spectator_writer(session)
        return session.enqueue(payload)

    async def send_spectator_text(
        self,
        ws: Any,
        payload: str,
        *,
        timeout: float | None = None,
        match_id: str | None = None,
        is_global: bool = False,
    ) -> None:
        """Non-blocking compatibility wrapper that enqueues ``payload`` to ``ws``'s writer task."""
        if is_global and ws not in self.spectators_global:
            return
        if match_id is not None:
            cur_subs = self.spectators_room.get(match_id)
            if cur_subs is None or ws not in cur_subs:
                return
        self.enqueue_spectator_text(ws, payload)

    @property
    def ladder_queue(self) -> dict[str, float]:
        """Compatibility alias for the default arena's matchmaking queue."""
        return self.ladder_queues[self.config.mode]

    def queued_count(self, mode: str | None = None) -> int:
        if mode is None:
            return sum(len(q) for q in self.ladder_queues.values())
        return len(self.ladder_queues[normalize_mode(mode, default=self.config.mode)])

    def is_queued(self, bot_id: str, mode: str | None = None) -> bool:
        if mode is None:
            return any(bot_id in q for q in self.ladder_queues.values())
        return bot_id in self.ladder_queues[normalize_mode(mode, default=self.config.mode)]

    def leave_queue(self, bot_id: str) -> None:
        for q in self.ladder_queues.values():
            q.pop(bot_id, None)

    async def start(self) -> None:
        self._shutdown = False
        if self._matchmaker_task is None or self._matchmaker_task.done():
            self._matchmaker_task = asyncio.create_task(self._matchmaker_loop())

    async def stop(self) -> None:
        self._shutdown = True
        if self._matchmaker_task is not None:
            self._matchmaker_task.cancel()
            try:
                await self._matchmaker_task
            except asyncio.CancelledError:
                pass
        for t in list(self.room_tasks.values()):
            t.cancel()
        if self.room_tasks:
            await asyncio.gather(*self.room_tasks.values(), return_exceptions=True)
        spec_tasks: list[asyncio.Task[Any]] = []
        for sess in list(self._spectator_sessions.values()):
            if sess.task is not None:
                spec_tasks.append(sess.task)
            self._evict_spectator_session(sess)
        if spec_tasks:
            await asyncio.gather(*spec_tasks, return_exceptions=True)
        while self._bg_tasks:
            bg_list = list(self._bg_tasks)
            self._bg_tasks.difference_update(bg_list)
            for bt in bg_list:
                bt.cancel()
            await asyncio.gather(*bg_list, return_exceptions=True)

    def enqueue_bot(self, bot_id: str, mode: str | None = None) -> bool:
        conn = self.connections.get(bot_id)
        if (
            conn is None
            or conn.closed
            or conn.active_match_id is not None
            or conn.profile.is_disabled
            or conn.profile.is_paused
        ):
            return False
        arena_mode = normalize_mode(mode or conn.mode, default=self.config.mode)
        if not is_bot_allowed_in_mode(conn.profile, arena_mode):
            return False
        conn.mode = arena_mode
        for m, q in self.ladder_queues.items():
            if m != arena_mode:
                q.pop(bot_id, None)
        q_target = self.ladder_queues[arena_mode]
        if bot_id not in q_target:
            q_target[bot_id] = time.monotonic()
        return True

    async def attach_connection(self, conn: RemoteBotConnection) -> None:
        bid = conn.profile.bot_id
        conn.mode = normalize_mode(conn.mode, default=self.config.mode)
        self._conn_gen_seq += 1
        my_gen = self._conn_gen_seq
        self._conn_gen[bid] = my_gen
        old = self.connections.get(bid)
        old_to_close: Any = None
        if old is not None and old is not conn:
            self.connections.pop(bid, None)
            self.leave_queue(bid)
            if not old.closed:
                old.closed = True
                old.active_match_id = None
                old.active_seat = None
                old.accepting_replies = False
                old.drain_replies()
                if old.pending_reply is not None and not old.pending_reply.done():
                    old.pending_reply.set_exception(_BotDisconnectedError("replaced by newer connection"))
                old_to_close = old.ws

        if self._conn_gen.get(bid) != my_gen or conn.closed or self._shutdown:
            conn.closed = True
            conn.accepting_replies = False
            conn.drain_replies()
            if old_to_close is not None:
                self._schedule_ws_close(old_to_close, code=4409, reason="replaced by newer connection")
            self._schedule_ws_close(conn.ws, code=4409, reason="replaced by newer connection")
            return

        # Register and rebind active match synchronously BEFORE closing `old.ws` so live rooms
        # never observe an empty slot during mid-match reconnects.
        for mid, room in self.active_rooms.items():
            for seat_idx, sp in enumerate(room.seat_profiles):
                if sp.bot_id == bid:
                    conn.active_match_id = mid
                    conn.active_seat = seat_idx
                    conn.mode = room.mode
                    room.event_cursors[seat_idx] = 0
                    room.mjai_cursors[seat_idx] = 0  # Resync full kyoku log on MJAI reconnect
                    room.mjai_skip_own_reach[seat_idx] = False
                    break

        self.connections[bid] = conn
        if (
            conn.active_match_id is None
            and conn.auto_queue
            and not conn.profile.is_disabled
            and not conn.profile.is_paused
        ):
            self.enqueue_bot(bid, mode=conn.mode)

        if old_to_close is not None:
            self._schedule_ws_close(old_to_close, code=4409, reason="replaced by newer connection")

    async def revoke_bot_connection(
        self, bot_id: str, *, reason: str = "api key rotated", code: int = 4401
    ) -> None:
        """Immediately disconnect any live WebSocket session belonging to ``bot_id``."""
        self._conn_gen_seq += 1
        self._conn_gen[bot_id] = self._conn_gen_seq
        conn = self.connections.get(bot_id)
        if conn is None:
            return
        self.detach_connection(conn, close_ws=False)
        try:
            await asyncio.wait_for(
                conn.ws.close(code=code, reason=reason),
                timeout=min(1.0, self.config.send_timeout_sec),
            )
        except Exception:
            pass

    async def disable_bot_connection(self, bot_id: str, *, reason: str = "bot is disabled") -> None:
        """Dequeue ``bot_id`` immediately; close idle connection (4403), or let active match finish without re-queueing."""
        self._conn_gen_seq += 1
        self._conn_gen[bot_id] = self._conn_gen_seq
        self.leave_queue(bot_id)
        conn = self.connections.get(bot_id)
        if conn is None:
            return
        conn.auto_queue = False
        conn.profile = replace(conn.profile, is_disabled=True)
        if conn.active_match_id is None:
            await self.revoke_bot_connection(bot_id, reason=reason, code=4403)

    def enable_bot_connection(self, bot_id: str) -> None:
        """Clear cached disabled flag on a live mid-match connection if re-enabled before match end."""
        conn = self.connections.get(bot_id)
        if conn is not None and not conn.closed and conn.profile.is_disabled:
            conn.profile = replace(conn.profile, is_disabled=False)

    def pause_bot_connection(self, bot_id: str) -> None:
        """Owner self-pause: dequeue immediately and prevent auto-requeue without closing the WS."""
        self._pause_gen_seq += 1
        self._pause_gen[bot_id] = self._pause_gen_seq
        self.leave_queue(bot_id)
        conn = self.connections.get(bot_id)
        if conn is not None and not conn.closed:
            conn.profile = replace(conn.profile, is_paused=True)

    def unpause_bot_connection(self, bot_id: str) -> None:
        """Clear owner self-pause on a live connection (never clears an admin ban `is_disabled`)."""
        self._pause_gen_seq += 1
        self._pause_gen[bot_id] = self._pause_gen_seq
        conn = self.connections.get(bot_id)
        if conn is not None and not conn.closed:
            conn.profile = replace(conn.profile, is_paused=False)
            if (
                conn.auto_queue
                and conn.active_match_id is None
                and not conn.profile.is_disabled
            ):
                self.enqueue_bot(bot_id, mode=conn.mode)

    def detach_connection(
        self,
        conn: RemoteBotConnection,
        *,
        close_ws: bool = True,
        close_code: int = 1008,
        close_reason: str = "connection closed",
    ) -> None:
        was_closed = conn.closed
        conn.closed = True
        conn.active_match_id = None
        conn.active_seat = None
        conn.accepting_replies = False
        conn.drain_replies()
        if conn.pending_reply is not None and not conn.pending_reply.done():
            conn.pending_reply.set_exception(_BotDisconnectedError("connection closed"))
        bid = conn.profile.bot_id
        if self.connections.get(bid) is conn:
            self.connections.pop(bid, None)
            self.leave_queue(bid)
        if close_ws and not was_closed:
            self._schedule_ws_close(conn.ws, code=close_code, reason=close_reason)

    async def _matchmaker_loop(self) -> None:
        while not self._shutdown:
            try:
                for arena_mode in VALID_ARENA_MODES:
                    await self._try_form_matches(arena_mode)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("matchmaker loop error")
            await asyncio.sleep(0.1)

    async def _try_form_matches(self, arena_mode: str) -> None:
        if len(self.active_rooms) >= self.config.max_concurrent_rooms:
            return
        np_needed = 3 if arena_mode == "sanma" else 4
        queue = self.ladder_queues[arena_mode]
        # Prune disconnected, disabled, paused, or mode-ineligible bots from queue
        for bid in list(queue.keys()):
            c = self.connections.get(bid)
            if (
                c is None
                or c.closed
                or c.active_match_id is not None
                or c.mode != arena_mode
                or c.profile.is_disabled
                or c.profile.is_paused
                or not is_bot_allowed_in_mode(c.profile, arena_mode)
            ):
                queue.pop(bid, None)

        if not queue:
            return

        now_mono = time.monotonic()
        queued_snapshot = list(queue.items())
        pause_gens_before = {bid: self._pause_gen.get(bid, 0) for bid, _ in queued_snapshot}
        profiles_by_id = await asyncio.to_thread(
            self.store.get_bots_batch,
            [bid for bid, _ in queued_snapshot],
            mode=arena_mode,
        )
        # Re-verify eligibility after thread hop so disconnected or unqueued bots are skipped
        queued_profiles: list[tuple[float, BotProfile, float]] = []
        for bid, q_ts in queued_snapshot:
            if bid not in queue:
                continue
            c = self.connections.get(bid)
            if (
                c is None
                or c.closed
                or c.active_match_id is not None
                or c.mode != arena_mode
                or c.profile.is_disabled
                or c.profile.is_paused
            ):
                queue.pop(bid, None)
                continue
            prof = profiles_by_id.get(bid)
            if prof is not None:
                if (
                    self._pause_gen.get(bid, 0) == pause_gens_before.get(bid, 0)
                    and prof.is_paused != c.profile.is_paused
                ):
                    c.profile = replace(c.profile, is_paused=prof.is_paused)
                if (
                    prof.is_disabled
                    or prof.is_paused
                    or not is_bot_allowed_in_mode(prof, arena_mode)
                ):
                    queue.pop(bid, None)
                    continue
                jitter = (secrets.randbelow(40) - 20) / 10.0
                queued_profiles.append((prof.rating + jitter, prof, q_ts))
        queued_profiles.sort(key=lambda x: x[0], reverse=True)

        # Launch full human/external-bot tables immediately (pop only after spawn_room succeeds!)
        while (
            len(queued_profiles) >= np_needed
            and len(self.active_rooms) < self.config.max_concurrent_rooms
        ):
            group = [item[1] for item in queued_profiles[:np_needed]]
            queued_profiles = queued_profiles[np_needed:]
            mid = await self.spawn_room(group, mode=arena_mode, require_queued=True)
            if mid is not None:
                for p in group:
                    queue.pop(p.bot_id, None)

        # If 1..np_needed-1 external bots have waited >= `anchor_fill_after_sec`, fill remaining seats with Anchors!
        if (
            self.config.anchor_fill_after_sec >= 0
            and not self.store.builtin_anchors_disabled()
            and 0 < len(queued_profiles) < np_needed
            and len(self.active_rooms) < self.config.max_concurrent_rooms
        ):
            oldest_wait = max(now_mono - item[2] for item in queued_profiles)
            if oldest_wait >= self.config.anchor_fill_after_sec:
                human_chosen = [item[1] for item in queued_profiles]
                anchor_ids = [bid for bid, _, _, _, _ in BUILTIN_ANCHORS]
                anchors_by_id = await asyncio.to_thread(
                    self.store.get_bots_batch,
                    anchor_ids,
                    mode=arena_mode,
                )
                # Re-verify still queued & eligible after thread hop
                human_chosen = [
                    p
                    for p in human_chosen
                    if p.bot_id in queue
                    and (c := self.connections.get(p.bot_id)) is not None
                    and not c.closed
                    and not c.profile.is_disabled
                    and not c.profile.is_paused
                    and c.active_match_id is None
                    and c.mode == arena_mode
                ]
                if not human_chosen:
                    return
                available_anchors = [
                    anchors_by_id[bid]
                    for bid in anchor_ids
                    if bid in anchors_by_id
                    and not anchors_by_id[bid].is_disabled
                    and not anchors_by_id[bid].is_paused
                ]
                if not available_anchors:
                    return
                chosen = list(human_chosen)
                idx = 0
                while len(chosen) < np_needed:
                    chosen.append(available_anchors[idx % len(available_anchors)])
                    idx += 1
                mid = await self.spawn_room(chosen, mode=arena_mode, require_queued=True)
                if mid is not None:
                    for p in human_chosen:
                        queue.pop(p.bot_id, None)

    async def spawn_room(
        self,
        profiles: list[BotProfile],
        *,
        mode: str | None = None,
        seed_hex: str | None = None,
        require_queued: bool = False,
    ) -> str | None:
        np_cnt = len(profiles)
        inferred_mode = "sanma" if np_cnt == 3 else "yonma"
        arena_mode = normalize_mode(mode, default=inferred_mode if mode is None else self.config.mode)
        # Refresh per-arena OpenSkill ratings off the event loop so snapshots carry exact mode-scoped mu/sigma
        pause_gens_before = {p.bot_id: self._pause_gen.get(p.bot_id, 0) for p in profiles}
        refreshed_map = await asyncio.to_thread(
            self.store.get_bots_batch,
            [p.bot_id for p in profiles],
            mode=arena_mode,
        )
        refreshed = [refreshed_map.get(p.bot_id, p) for p in profiles]
        queue = self.ladder_queues[arena_mode]
        for p in refreshed:
            if p.is_disabled:
                queue.pop(p.bot_id, None)
                if require_queued:
                    logger.warning("skipping room spawn: bot %s is disabled", p.bot_id)
                    return None
                raise ValueError(f"bot {p.bot_id!r} is disabled")
            if p.is_paused:
                queue.pop(p.bot_id, None)
                conn = self.connections.get(p.bot_id)
                if (
                    conn is not None
                    and not conn.closed
                    and self._pause_gen.get(p.bot_id, 0) == pause_gens_before.get(p.bot_id, 0)
                    and not conn.profile.is_paused
                ):
                    conn.profile = replace(conn.profile, is_paused=True)
                if require_queued:
                    logger.warning("skipping room spawn: bot %s is paused", p.bot_id)
                    return None
                raise ValueError(f"bot {p.bot_id!r} is paused")
            if not is_bot_allowed_in_mode(p, arena_mode):
                queue.pop(p.bot_id, None)
                if require_queued:
                    logger.warning(
                        "skipping room spawn: bot %s (mode_hint=%s) is not allowed in %s",
                        p.bot_id,
                        p.mode_hint,
                        arena_mode,
                    )
                    return None
                raise ValueError(f"bot {p.bot_id!r} is registered for {p.mode_hint} mode only")
        if require_queued:
            if self._shutdown or len(self.active_rooms) >= self.config.max_concurrent_rooms:
                return None
            for p in refreshed:
                if p.is_anchor and p.bot_id in self._anchors:
                    continue
                conn = self.connections.get(p.bot_id)
                if (
                    p.bot_id not in queue
                    or conn is None
                    or conn.closed
                    or conn.profile.is_disabled
                    or conn.profile.is_paused
                    or conn.active_match_id is not None
                    or conn.mode != arena_mode
                ):
                    return None
        # Randomize seat assignment so East/South/West/North seat wind is unbiased!
        order = list(range(np_cnt))
        for i in range(np_cnt - 1, 0, -1):
            j = secrets.randbelow(i + 1)
            order[i], order[j] = order[j], order[i]
        seated = [refreshed[k] for k in order]

        s_hex = seed_hex or secrets.token_hex(8)
        match_id = f"m-{int(time.time())}-{secrets.token_hex(3)}"
        rule_preset = self.config.rule_for_mode(arena_mode)
        game = ArenaGame(
            mode=arena_mode,
            round_mode=self.config.round_mode,
            seed_hex=s_hex,
            rule=rule_preset,
            match_id=match_id,
            record_bkr=True,
            record_pass_meta=True,
            include_sidecar=False,
        )
        room = ActiveRoomState(
            match_id=match_id,
            mode=arena_mode,
            round_mode=self.config.round_mode,
            rule_preset=rule_preset,
            seed_hex=s_hex,
            started_at_ms=_now_ms(),
            game=game,
            seat_profiles=seated,
            bank_remaining_ms=[int(self.config.bank_ms) for _ in range(np_cnt)],
            timeouts=[0 for _ in range(np_cnt)],
            event_cursors=[0 for _ in range(np_cnt)],
            mjai_cursors=[0 for _ in range(np_cnt)],
        )

        # Register the room, bind connections, and hand ownership to `_run_room_lifecycle`
        # before any client I/O so startup disconnects cannot orphan rooms or stuck bots.
        bound_conns: list[RemoteBotConnection] = []
        try:
            self.active_rooms[match_id] = room
            for seat_idx, p in enumerate(seated):
                conn = self.connections.get(p.bot_id)
                if conn is not None and not conn.closed and conn.active_match_id is None:
                    conn.active_match_id = match_id
                    conn.active_seat = seat_idx
                    conn.mode = arena_mode
                    conn.drain_replies()
                    bound_conns.append(conn)

            if self.config.spectator_delay_sec > 0.0:
                room.spectator_summary(delay_sec=self.config.spectator_delay_sec)
            task = asyncio.create_task(self._run_room_lifecycle(room))
            self.room_tasks[match_id] = task
            for p in seated:
                self.leave_queue(p.bot_id)
        except BaseException:
            self.active_rooms.pop(match_id, None)
            self.room_tasks.pop(match_id, None)
            popped_subs = self.spectators_room.pop(match_id, None)
            if popped_subs:
                for ws in popped_subs:
                    sess = self._spectator_sessions.get(ws)
                    if sess is not None:
                        self._evict_spectator_session(
                            sess, close_code=1011, close_reason="room aborted"
                        )
            for conn in bound_conns:
                if conn.active_match_id == match_id:
                    conn.active_match_id = None
                    conn.active_seat = None
            raise

        await self._broadcast_spectators(room)
        return match_id

    async def _send_match_start(self, room: ActiveRoomState) -> None:
        mid = room.match_id
        send_timeout = max(1.0, self.config.base_turn_ms / 1000.0)
        opponents = [sp.name for sp in room.seat_profiles]

        async def _notify_seat(seat_idx: int, prof: BotProfile) -> None:
            conn = self.connections.get(prof.bot_id)
            if (
                conn is None
                or conn.closed
                or conn.active_match_id != mid
                or conn.wire_mode != "json"
            ):
                return
            try:
                await asyncio.wait_for(
                    conn.send_json(
                        {
                            "type": "match_start",
                            "matchId": mid,
                            "seat": seat_idx,
                            "mode": room.mode,
                            "roundMode": room.round_mode,
                            "rulePreset": room.rule_preset,
                            "opponents": opponents,
                        },
                        timeout=send_timeout,
                    ),
                    timeout=send_timeout,
                )
            except Exception:
                self.detach_connection(conn)

        await asyncio.gather(
            *(_notify_seat(i, p) for i, p in enumerate(room.seat_profiles))
        )

    async def _run_room_lifecycle(self, room: ActiveRoomState) -> None:
        game = room.game
        mid = room.match_id
        try:
            await self._send_match_start(room)
            while not game.done() and not self._shutdown:
                active = list(game.active_seats)
                if not active:
                    break
                rev = game.revision
                # Query all simultaneously active seats in parallel (e.g., multi-player call window!)
                await asyncio.gather(*(self._prompt_and_commit_seat(room, rev, s) for s in active))
                room.total_steps += 1
                if room.total_steps % 2 == 0 or game.done():
                    await self._broadcast_spectators(room)
                # Yield briefly to keep event loop responsive
                await asyncio.sleep(0)

            if game.done():
                ended_ms = _now_ms()
                snap = game.snapshot()
                m_res = snap["matchResult"]
                scores = list(m_res["scores"])
                ranks = list(m_res["ranks"])
                payoffs = list(m_res["payoffsPt"])

                try:
                    def _export_and_record() -> dict[str, Any]:
                        bkr_obj = game.export_bkr(ended_at_ms=ended_ms)
                        bkr_bytes = b"" if bkr_obj is None else bkr_obj.to_bytes()
                        return self.store.record_finished_match(
                            match_id=mid,
                            mode=room.mode,
                            round_mode=room.round_mode,
                            rule_preset=room.rule_preset,
                            seed_hex=room.seed_hex,
                            started_at_ms=room.started_at_ms,
                            ended_at_ms=ended_ms,
                            total_steps=room.total_steps,
                            seat_bot_ids=[p.bot_id for p in room.seat_profiles],
                            scores=scores,
                            ranks_1based=ranks,
                            payoffs_pt=payoffs,
                            seat_timeouts=list(room.timeouts),
                            bkr_bytes=bkr_bytes,
                        )

                    summary = await asyncio.to_thread(_export_and_record)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("failed to persist finished match %s; continuing room teardown", mid)
                    summary = {
                        "matchId": mid,
                        "mode": room.mode,
                        "roundMode": room.round_mode,
                        "rulePreset": room.rule_preset,
                        "startedAtMs": room.started_at_ms,
                        "endedAtMs": ended_ms,
                        "totalSteps": int(room.total_steps),
                        "bkrSizeBytes": 0,
                        "bkrSha256": "",
                        "persisted": False,
                        "ratingSystem": RATING_SYSTEM_NAME,
                        "ptUnit": "pt",
                        "ptScale": int(PT_SCALE),
                        "seats": [
                            {
                                "seat": i,
                                "botId": p.bot_id,
                                "name": p.name,
                                "isAnchor": p.is_anchor,
                                "score": int(scores[i]),
                                "rank": int(ranks[i]),
                                "payoffPt": int(payoffs[i]),
                                "payoffRawPoints": int(payoffs[i]),
                                "payoffPtUnit": "raw_points",
                                "pt": round(int(payoffs[i]) / PT_SCALE, 1),
                                "ptUnit": "pt",
                                "ptScale": int(PT_SCALE),
                                "timeouts": int(room.timeouts[i]),
                            }
                            for i, p in enumerate(room.seat_profiles)
                        ],
                    }

                # Notify connected bots concurrently with per-socket send timeouts & auto-requeue!
                send_to = self.config.send_timeout_sec

                async def _notify_match_end(seat_idx: int, prof: BotProfile) -> None:
                    conn = self.connections.get(prof.bot_id)
                    if conn is None or conn.closed or conn.active_match_id != mid:
                        return
                    conn.active_match_id = None
                    conn.active_seat = None
                    try:
                        if conn.wire_mode in ("json", "bap1"):
                            await conn.send_json({"type": "match_end", "summary": summary}, timeout=send_to)
                        elif conn.wire_mode == "mjai":
                            view = game.seat_view(
                                seat_idx,
                                include_mjai=True,
                                since_mjai_idx=room.mjai_cursors[seat_idx],
                            )
                            trailing_events = list(view.get("mjaiEvents", ()))
                            next_mjai_idx = int(
                                view.get("nextLogIndex", room.mjai_cursors[seat_idx])
                            )
                            consumed_skip_reach = False
                            if room.mjai_skip_own_reach[seat_idx] and trailing_events:
                                first_ev = trailing_events[0]
                                if (
                                    first_ev.get("type") == "reach"
                                    and first_ev.get("actor") == seat_idx
                                ):
                                    trailing_events.pop(0)
                                consumed_skip_reach = True
                            if not trailing_events or trailing_events[-1].get("type") != "end_game":
                                trailing_events.append({"type": "end_game"})
                            await conn.send_json(
                                {
                                    "type": "end_game",
                                    "seat": seat_idx,
                                    "events": trailing_events,
                                    "summary": summary,
                                },
                                timeout=send_to,
                            )
                            room.mjai_cursors[seat_idx] = next_mjai_idx
                            if consumed_skip_reach:
                                room.mjai_skip_own_reach[seat_idx] = False
                    except Exception:
                        self.detach_connection(conn)
                        return
                    if conn.profile.is_disabled and not conn.closed:
                        await self.revoke_bot_connection(
                            prof.bot_id, reason="bot is disabled", code=4403
                        )
                    elif (
                        conn.auto_queue
                        and not conn.closed
                        and not conn.profile.is_paused
                    ):
                        self.enqueue_bot(prof.bot_id)

                await asyncio.gather(
                    *(_notify_match_end(i, p) for i, p in enumerate(room.seat_profiles)),
                    return_exceptions=True,
                )

                await self._broadcast_global_event({"type": "match_finished", "match": summary})
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("unhandled room lifecycle error for match %s", mid)
        finally:
            self.active_rooms.pop(mid, None)
            self.room_tasks.pop(mid, None)
            popped_subs = self.spectators_room.pop(mid, None)
            if popped_subs:
                for ws in popped_subs:
                    sess = self._spectator_sessions.get(ws)
                    if sess is not None:
                        self._evict_spectator_session(
                            sess, close_code=1000, close_reason="match finished"
                        )
            for p in room.seat_profiles:
                conn = self.connections.get(p.bot_id)
                if conn is None:
                    continue
                was_in_this_match = conn.active_match_id == mid
                if was_in_this_match:
                    conn.active_match_id = None
                    conn.active_seat = None
                    if conn.pending_reply is not None and not conn.pending_reply.done():
                        conn.pending_reply.cancel()
                if (
                    conn.profile.is_disabled
                    and not conn.closed
                    and (was_in_this_match or conn.active_match_id is None)
                ):
                    async def _revoke_if_still_disabled(
                        bot_id: str = p.bot_id,
                        target_conn: RemoteBotConnection = conn,
                    ) -> None:
                        if self.connections.get(bot_id) is target_conn and target_conn.profile.is_disabled:
                            await self.revoke_bot_connection(bot_id, reason="bot is disabled", code=4403)

                    rev_task = asyncio.create_task(_revoke_if_still_disabled())
                    self._bg_tasks.add(rev_task)
                    rev_task.add_done_callback(self._bg_tasks.discard)
                elif (
                    was_in_this_match
                    and conn.auto_queue
                    and not conn.closed
                    and not conn.profile.is_paused
                    and not self._shutdown
                ):
                    self.enqueue_bot(p.bot_id)

    def _apply_disconnect_fallback(
        self,
        room: ActiveRoomState,
        rev: int,
        seat: int,
        *,
        allow_auto_win: bool = True,
    ) -> None:
        """Apply fallback action for a disconnected or timed-out seat.

        When ``disconnect_auto_win`` is enabled and the engine offers a legal
        ``Tsumo`` or ``Ron`` candidate (i.e. the seat is already tenpai with a
        valid yaku and not furiten for Ron), execute the win automatically
        instead of tsumogiri/passing. Otherwise fall back to the canonical
        timeout action (``Pass`` in ``Respond``, tsumogiri in ``OwnTurn``).
        """
        game = room.game
        if game.revision != rev:
            return
        if allow_auto_win and self.config.disconnect_auto_win:
            try:
                cands = game.candidates(seat)
            except Exception:
                cands = []
            win_cid = next(
                (str(c["id"]) for c in cands if c.get("kind") in ("Tsumo", "Ron")),
                None,
            )
            if win_cid is not None:
                rcpt = game.submit(rev, seat, win_cid, dt_ms=0)
                if rcpt.get("accepted"):
                    return
        if game.revision == rev:
            game.apply_timeout(seat, expected_revision=rev)

    async def _prompt_and_commit_seat(self, room: ActiveRoomState, rev: int, seat: int) -> None:
        game = room.game
        prof = room.seat_profiles[seat]

        # Case 1: Built-in Anchor Bot (runs synchronously in < 0.2 ms)
        if prof.is_anchor and prof.bot_id in self._anchors:
            cid = self._anchors[prof.bot_id].choose_candidate(game, seat)
            if cid:
                game.submit(rev, seat, cid, dt_ms=1)
            else:
                game.apply_timeout(seat, expected_revision=rev)
            return

        # Case 2: Remote Bot over WebSocket (`bap1` | `json` | `mjai`)
        conn = self.connections.get(prof.bot_id)
        if (
            conn is None
            or conn.closed
            or conn.active_match_id != room.match_id
            or conn.active_seat != seat
        ):
            room.timeouts[seat] += 1
            self._apply_disconnect_fallback(room, rev, seat, allow_auto_win=True)
            return

        budget_ms = self.config.base_turn_ms + room.bank_remaining_ms[seat]
        deadline_ms = _now_ms() + budget_ms
        t0 = time.monotonic()

        try:
            committed_at = None
            if conn.wire_mode == "bap1":
                committed_at = await self._exchange_bap1(room, conn, seat, rev, deadline_ms, budget_ms)
            elif conn.wire_mode == "mjai":
                await self._exchange_mjai(room, conn, seat, rev, deadline_ms, budget_ms)
            else:
                committed_at = await self._exchange_json(room, conn, seat, rev, deadline_ms, budget_ms)

            stopped_at = committed_at if committed_at is not None else time.monotonic()
            spent_ms = int((stopped_at - t0) * 1000)
            over_base = max(0, spent_ms - self.config.base_turn_ms)
            room.bank_remaining_ms[seat] = max(0, room.bank_remaining_ms[seat] - over_base)
        except asyncio.CancelledError:
            raise
        except _BotDisconnectedError:
            # Mid-turn disconnect or reconnect: preserve remaining bank and auto-win if tenpai win is legal
            room.timeouts[seat] += 1
            self._apply_disconnect_fallback(room, rev, seat, allow_auto_win=True)
        except asyncio.TimeoutError:
            room.bank_remaining_ms[seat] = 0
            room.timeouts[seat] += 1
            self._apply_disconnect_fallback(room, rev, seat, allow_auto_win=True)
        except Exception as exc:
            spent_ms = int((time.monotonic() - t0) * 1000)
            over_base = max(0, spent_ms - self.config.base_turn_ms)
            room.bank_remaining_ms[seat] = max(0, room.bank_remaining_ms[seat] - over_base)
            room.timeouts[seat] += 1
            is_transport_drop = conn.closed or not isinstance(
                exc, (ValueError, TypeError, KeyError, json.JSONDecodeError)
            )
            self._apply_disconnect_fallback(room, rev, seat, allow_auto_win=is_transport_drop)

    async def _await_ws_reply(self, conn: RemoteBotConnection, timeout_sec: float) -> Any:
        if conn.closed:
            raise _BotDisconnectedError("connection closed")
        if not conn.incoming_replies.empty():
            return conn.incoming_replies.get_nowait()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        conn.pending_reply = fut
        try:
            return await asyncio.wait_for(fut, timeout=max(0.001, timeout_sec))
        finally:
            if conn.pending_reply is fut:
                conn.pending_reply = None

    @staticmethod
    def _extract_json_submitted_revision(
        reply: dict[str, Any],
        match_id: str,
        seat: int,
    ) -> int | None:
        raw_rev = reply.get("revision")
        if isinstance(raw_rev, int) and not isinstance(raw_rev, bool):
            return raw_rev
        req_id = reply.get("requestId")
        prefix = f"{match_id}:rev"
        suffix = f":seat{seat}"
        if isinstance(req_id, str) and req_id.startswith(prefix) and req_id.endswith(suffix):
            mid_part = req_id[len(prefix) : -len(suffix)]
            if mid_part.isdigit():
                return int(mid_part)
        cid = reply.get("candidateId")
        if isinstance(cid, str):
            parts = cid.split(":")
            if len(parts) == 3 and parts[0].isdigit() and parts[1] == str(seat):
                return int(parts[0])
        return None

    async def _send_bot_bytes(
        self, conn: RemoteBotConnection, data: bytes, *, timeout: float
    ) -> None:
        if conn.closed:
            raise _BotDisconnectedError("connection closed")
        try:
            await conn.send_bytes(data, timeout=timeout)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.detach_connection(
                conn,
                close_code=1008 if isinstance(exc, asyncio.TimeoutError) else 1011,
                close_reason="outbound send failed",
            )
            raise _BotDisconnectedError(f"outbound send failed: {exc}") from exc
        if conn.closed:
            raise _BotDisconnectedError("connection closed")

    async def _send_bot_json(
        self, conn: RemoteBotConnection, obj: dict[str, Any], *, timeout: float
    ) -> None:
        if conn.closed:
            raise _BotDisconnectedError("connection closed")
        try:
            await conn.send_json(obj, timeout=timeout)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.detach_connection(
                conn,
                close_code=1008 if isinstance(exc, asyncio.TimeoutError) else 1011,
                close_reason="outbound send failed",
            )
            raise _BotDisconnectedError(f"outbound send failed: {exc}") from exc
        if conn.closed:
            raise _BotDisconnectedError("connection closed")

    async def _send_committed_receipt(
        self, conn: RemoteBotConnection, payload: bytes | dict[str, Any]
    ) -> float:
        # A committed action cannot be retried or charged for receipt delivery.
        committed_at = time.monotonic()
        conn.accepting_replies = False
        try:
            if isinstance(payload, bytes):
                await conn.send_bytes(payload, timeout=self.config.send_timeout_sec)
            else:
                await conn.send_json(payload, timeout=self.config.send_timeout_sec)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Failed to send committed action receipt to %s", conn.profile.bot_id, exc_info=True)
            self.detach_connection(
                conn,
                close_code=1008 if isinstance(exc, asyncio.TimeoutError) else 1011,
                close_reason="receipt send failed",
            )
        return committed_at

    async def _exchange_bap1(
        self,
        room: ActiveRoomState,
        conn: RemoteBotConnection,
        seat: int,
        rev: int,
        deadline_ms: int,
        budget_ms: int,
    ) -> float | None:
        pkt = room.game.binary_decision_request(seat, deadline_ms=deadline_ms, max_event_window=64)
        if pkt is None:
            return
        conn.drain_replies()
        conn.accepting_replies = True
        try:
            deadline_mono = time.monotonic() + max(0.02, budget_ms / 1000.0)
            send_to = min(self.config.send_timeout_sec, max(0.05, budget_ms / 1000.0))
            await self._send_bot_bytes(conn, pkt, timeout=send_to)
            stale_ignored = 0
            max_stale_ignored = 16
            while room.game.revision == rev:
                remaining = deadline_mono - time.monotonic()
                if remaining <= 0:
                    raise asyncio.TimeoutError("decision clock expired")
                raw_reply = await self._await_ws_reply(conn, remaining)
                if not isinstance(raw_reply, (bytes, bytearray)):
                    raise ValueError("expected 24-byte BAPA binary frame")
                rcpt_bytes = room.game.submit_binary(
                    bytes(raw_reply),
                    expected_seat=seat,
                    expected_revision=rev,
                    expected_match_id=room.match_id,
                )
                rcpt = decode_binary_receipt(rcpt_bytes)
                if rcpt.accepted:
                    return await self._send_committed_receipt(conn, rcpt_bytes)
                await self._send_bot_bytes(conn, rcpt_bytes, timeout=self.config.send_timeout_sec)
                if rcpt.reason == "stale-revision" and rcpt.submitted_revision < rev:
                    stale_ignored += 1
                    if stale_ignored <= max_stale_ignored:
                        continue
                if room.game.revision == rev:
                    room.timeouts[seat] += 1
                    room.game.apply_timeout(seat, expected_revision=rev)
                return
        finally:
            conn.accepting_replies = False
            conn.drain_replies()

    async def _exchange_json(
        self,
        room: ActiveRoomState,
        conn: RemoteBotConnection,
        seat: int,
        rev: int,
        deadline_ms: int,
        budget_ms: int,
    ) -> float | None:
        req = room.game.decision_request(
            seat,
            deadline_ms=deadline_ms,
            since_event_idx=room.event_cursors[seat],
            include_mjai=False,
        )
        if req is None:
            return
        next_event_idx = int(req["view"]["nextEventIndex"])
        conn.drain_replies()
        conn.accepting_replies = True
        try:
            deadline_mono = time.monotonic() + max(0.02, budget_ms / 1000.0)
            send_to = min(self.config.send_timeout_sec, max(0.05, budget_ms / 1000.0))
            await self._send_bot_json(conn, {"type": "decision_request", "request": req}, timeout=send_to)
            if not conn.closed and self.connections.get(conn.profile.bot_id) is conn:
                room.event_cursors[seat] = next_event_idx
            stale_ignored = 0
            max_stale_ignored = 16
            while room.game.revision == rev:
                remaining = deadline_mono - time.monotonic()
                if remaining <= 0:
                    raise asyncio.TimeoutError("decision clock expired")
                reply = _parse_json_object_reply(
                    await self._await_ws_reply(conn, remaining),
                    "JSON decision reply",
                )
                cid = str(reply.get("candidateId", req["defaultCandidateId"]))
                dt_ms = int(reply.get("dtMs", 0))
                submitted_rev = self._extract_json_submitted_revision(reply, room.match_id, seat)
                rcpt = room.game.submit(
                    rev if submitted_rev is None else submitted_rev,
                    seat,
                    cid,
                    request_id=reply.get("requestId"),
                    dt_ms=dt_ms,
                )
                payload = {"type": "action_receipt", "receipt": rcpt}
                if rcpt["accepted"]:
                    return await self._send_committed_receipt(conn, payload)
                await self._send_bot_json(conn, payload, timeout=self.config.send_timeout_sec)
                if rcpt["reason"] in ("stale-revision", "request-id-mismatch"):
                    stale_ignored += 1
                    if stale_ignored <= max_stale_ignored:
                        continue
                if room.game.revision == rev:
                    room.timeouts[seat] += 1
                    room.game.apply_timeout(seat, expected_revision=rev)
                return
        finally:
            conn.accepting_replies = False
            conn.drain_replies()

    async def _exchange_mjai(
        self,
        room: ActiveRoomState,
        conn: RemoteBotConnection,
        seat: int,
        rev: int,
        deadline_ms: int,
        budget_ms: int,
    ) -> None:
        req = room.game.decision_request(
            seat,
            deadline_ms=deadline_ms,
            include_mjai=True,
            since_mjai_idx=room.mjai_cursors[seat],
        )
        if req is None:
            return
        view = req["view"]
        events = list(view.get("mjaiEvents", ()))
        next_mjai_idx = int(view.get("nextLogIndex", room.mjai_cursors[seat]))
        consumed_skip_reach = False
        if room.mjai_skip_own_reach[seat] and events:
            first_ev = events[0]
            if first_ev.get("type") == "reach" and first_ev.get("actor") == seat:
                events.pop(0)
            consumed_skip_reach = True

        conn.drain_replies()
        conn.accepting_replies = True
        try:
            deadline_mono = time.monotonic() + max(0.02, budget_ms / 1000.0)
            send_to = min(self.config.send_timeout_sec, max(0.05, budget_ms / 1000.0))
            await self._send_bot_json(conn, {"type": "mjai_batch", "seat": seat, "events": events}, timeout=send_to)
            if not conn.closed and self.connections.get(conn.profile.bot_id) is conn:
                room.mjai_cursors[seat] = next_mjai_idx
                if consumed_skip_reach:
                    room.mjai_skip_own_reach[seat] = False
            remaining = deadline_mono - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError("decision clock expired")
            reply = await self._await_ws_reply(conn, remaining)
            act = _parse_json_object_reply(reply, "MJAI reply")

            declared_reach = False
            can_riichi = any(c.get("kind") == "RiichiDiscard" for c in req["candidates"])
            if act.get("type") == "reach" and can_riichi:
                declared_reach = True
                remaining = deadline_mono - time.monotonic()
                if remaining <= 0:
                    raise asyncio.TimeoutError("decision clock expired")
                await self._send_bot_json(
                    conn,
                    {"type": "mjai_batch", "seat": seat, "events": [{"type": "reach", "actor": seat}]},
                    timeout=min(self.config.send_timeout_sec, max(0.05, remaining)),
                )
                remaining = deadline_mono - time.monotonic()
                if remaining <= 0:
                    raise asyncio.TimeoutError("decision clock expired")
                reply2 = await self._await_ws_reply(conn, remaining)
                act = _parse_json_object_reply(reply2, "MJAI reach discard reply")

            cid = MjaiBotAdapter.match_mjai_action_to_candidate(
                act,
                req["candidates"],
                req["defaultCandidateId"],
                declared_reach=declared_reach,
            )
            rcpt = room.game.submit(rev, seat, cid)
            if rcpt.get("accepted"):
                if declared_reach and any(
                    c.get("id") == cid and c.get("kind") == "RiichiDiscard"
                    for c in req["candidates"]
                ):
                    room.mjai_skip_own_reach[seat] = True
                return
            if room.game.revision == rev:
                room.timeouts[seat] += 1
                room.game.apply_timeout(seat, expected_revision=rev)
        finally:
            conn.accepting_replies = False
            conn.drain_replies()

    async def _broadcast_spectators(self, room: ActiveRoomState) -> None:
        room_subs = self.spectators_room.get(room.match_id)
        matching_globals = [
            ws
            for ws, mode_filter in list(self.spectators_global.items())
            if mode_filter is None or mode_filter == room.mode
        ]
        if not room_subs and not matching_globals:
            if self.config.spectator_delay_sec > 0.0:
                room._build_public_summary(delay_sec=self.config.spectator_delay_sec)
            return
        payload = room.spectator_snapshot_json(delay_sec=self.config.spectator_delay_sec)
        for ws in list(room_subs or ()):
            self.enqueue_spectator_text(ws, payload)
        for ws in matching_globals:
            self.enqueue_spectator_text(ws, payload)

    async def _broadcast_global_event(self, obj: dict[str, Any]) -> None:
        if not self.spectators_global:
            return
        ev_mode = obj.get("mode")
        if ev_mode is None and isinstance(obj.get("match"), dict):
            ev_mode = obj["match"].get("mode")
        payload = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        for ws, mode_filter in list(self.spectators_global.items()):
            if mode_filter is not None and ev_mode is not None and mode_filter != ev_mode:
                continue
            self.enqueue_spectator_text(ws, payload)
