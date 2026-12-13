"""Headless FastAPI HTTP + Dual-Mode (`BAP1` Binary / JSON / MJAI) WebSocket AI Arena Gateway."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
import hmac
import ipaddress
import json
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any
from urllib.parse import urlencode

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse, RedirectResponse
from pydantic import BaseModel, Field

from ..bkr import BkrReplay
from .matchmaker import ArenaCoordinator, ArenaServerConfig, RemoteBotConnection
from .mlai_roster import resolve_official_bot_id
from .oauth import (
    OAUTH_PROVIDERS,
    OAUTH_STATE_TTL_MS,
    OAuthError,
    build_authorize_url,
    exchange_code_and_fetch_profile,
    generate_code_verifier,
)
from .store import (
    RATING_SYSTEM_NAME,
    SESSION_TTL_MS,
    VALID_ARENA_MODES,
    ArenaStore,
    UserAccount,
    hash_api_key,
    is_bot_allowed_in_mode,
    normalize_mode,
)
from .style import STYLE_WINDOW_MATCHES, style_quadrant_schema

_SESSION_COOKIE_NAME = "bakkai_session"
_OAUTH_STATE_COOKIE_NAME = "bakkai_oauth_state"
_WS_BEARER_SUBPROTOCOL_PREFIX = "bakkai.bearer."

logger = logging.getLogger(__name__)


class RegisterBotRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=48)
    protocolHint: str = Field(default="bap1", pattern="^(bap1|json|mjai)$")
    modeHint: str = Field(default="yonma", pattern="^(yonma|sanma|both)$")
    # Post-strip canonical limit (100 chars) is enforced in `store.normalize_bot_description` with HTTP 400.
    description: str = Field(default="", max_length=200)


class UpdateBotRequest(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=48)
    # Post-strip canonical limit (100 chars) is enforced in `store.normalize_bot_description` with HTTP 400.
    description: str | None = Field(default=None, max_length=200)
    isDisabled: bool | None = Field(default=None)
    isPaused: bool | None = Field(default=None)


class AuthCredentialsRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=8, max_length=128)


class UpdateProfileRequest(BaseModel):
    # Post-strip canonical limit (32 chars) is enforced in `store.normalize_display_name` with HTTP 400.
    displayName: str | None = Field(default=None, min_length=1, max_length=64)
    isAnonymous: bool | None = None


class SyncMlaiLeaderboardRequest(BaseModel):
    mode: str = Field(default="yonma", pattern="^(yonma|sanma)$")
    bots: list[dict[str, Any]] = Field(default_factory=list)


class _SlidingWindowLimiter:
    """Bounded in-memory per-IP rate limiter for public auth and registration endpoints."""

    def __init__(self, *, max_buckets: int = 16_384) -> None:
        self._lock = threading.Lock()
        self._max_buckets = max(256, int(max_buckets))
        self._buckets: dict[tuple[str, str], tuple[deque[float], float]] = {}
        self._last_prune = time.monotonic()

    def _prune_locked(self, now: float) -> None:
        stale = [
            k
            for k, (q, win) in self._buckets.items()
            if not q or q[-1] <= now - win
        ]
        for k in stale:
            self._buckets.pop(k, None)
        while len(self._buckets) >= self._max_buckets:
            # Drop the oldest inserted bucket to keep memory strictly bounded
            oldest_key = next(iter(self._buckets))
            self._buckets.pop(oldest_key, None)
        self._last_prune = now

    def assert_not_limited(self, bucket: str, key: str, *, limit: int, window_sec: float) -> None:
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            entry = self._buckets.get((bucket, key))
            if entry is None:
                return
            q, _ = entry
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                raise HTTPException(
                    status_code=429,
                    detail="too many requests; please try again later",
                )

    def record(self, bucket: str, key: str, *, window_sec: float) -> None:
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            if now - self._last_prune >= 60.0 or len(self._buckets) >= self._max_buckets:
                self._prune_locked(now)
            bkey = (bucket, key)
            entry = self._buckets.get(bkey)
            if entry is None:
                q: deque[float] = deque()
                self._buckets[bkey] = (q, window_sec)
            else:
                q, prev_win = entry
                if window_sec > prev_win:
                    self._buckets[bkey] = (q, window_sec)
            while q and q[0] <= cutoff:
                q.popleft()
            q.append(now)

    def check(self, bucket: str, key: str, *, limit: int, window_sec: float) -> None:
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            if now - self._last_prune >= 60.0 or len(self._buckets) >= self._max_buckets:
                self._prune_locked(now)
            bkey = (bucket, key)
            entry = self._buckets.get(bkey)
            if entry is None:
                q: deque[float] = deque()
                self._buckets[bkey] = (q, window_sec)
            else:
                q, prev_win = entry
                if window_sec > prev_win:
                    self._buckets[bkey] = (q, window_sec)
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                raise HTTPException(
                    status_code=429,
                    detail="too many requests; please try again later",
                )
            q.append(now)


_DEFAULT_TRUSTED_PROXIES: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("127.0.0.1/32"),
    ipaddress.ip_network("::1/128"),
)
_SAFE_DISPOSITION_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _trusted_proxy_networks(
    cfg: ArenaServerConfig | None,
) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    if cfg is None:
        return _DEFAULT_TRUSTED_PROXIES
    nets = getattr(cfg, "_compiled_trusted_proxies", None)
    if nets is None:
        nets = tuple(ipaddress.ip_network(entry, strict=False) for entry in cfg.trusted_proxies)
        cfg._compiled_trusted_proxies = nets  # type: ignore[attr-defined]
    return nets


def _is_trusted_proxy(peer: str, cfg: ArenaServerConfig | None = None) -> bool:
    if not peer:
        return False
    try:
        addr = ipaddress.ip_address(peer.strip())
    except ValueError:
        return False
    candidates = [addr]
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        candidates.append(addr.ipv4_mapped)
    nets = _trusted_proxy_networks(cfg)
    return any(cand.version == net.version and cand in net for cand in candidates for net in nets)


def _is_valid_host_header(host: str) -> bool:
    if not host or len(host) > 255:
        return False
    for ch in host:
        o = ord(ch)
        if o <= 0x20 or o == 0x7F or ch in "/\\@?#":
            return False
    return True


def _sanitize_download_stem(match_id: str) -> str:
    cleaned = _SAFE_DISPOSITION_RE.sub("_", str(match_id or "")).strip("._")
    return cleaned[:128] if cleaned else "replay"


def _const_time_eq(a: str, b: str) -> bool:
    """UTF-8 constant-time string comparison safe for non-ASCII inputs."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def _normalize_rate_limit_ip(raw_ip: str) -> str:
    """Normalize IPv4-mapped IPv6 addresses to IPv4 and IPv6 addresses to `/64` prefixes."""
    s = (raw_ip or "").strip()
    if "%" in s:
        s = s.split("%", 1)[0].strip()
    if not s:
        return "unknown"
    try:
        addr = ipaddress.ip_address(s)
    except ValueError:
        return s
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return str(addr.ipv4_mapped)
        return str(ipaddress.IPv6Network((addr, 64), strict=False))
    return str(addr)


def _client_ip(request: Request | WebSocket, cfg: ArenaServerConfig | None = None) -> str:
    peer = request.client.host if request.client else "unknown"
    if _is_trusted_proxy(peer, cfg):
        xff_vals = (
            request.headers.getlist("x-forwarded-for")
            if hasattr(request.headers, "getlist")
            else [request.headers.get("x-forwarded-for", "")]
        )
        xff = ",".join(xff_vals).strip()
        if xff:
            # Walk right-to-left skipping trusted proxies to find the real client hop
            # while blocking client-side XFF spoofing.
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            for hop in reversed(parts):
                if not _is_trusted_proxy(hop, cfg):
                    return hop
            if parts:
                return parts[0]
        xri = request.headers.get("x-real-ip", "").strip()
        if xri:
            return xri
    return peer


def _rate_limit_ip(request: Request | WebSocket, cfg: ArenaServerConfig | None = None) -> str:
    return _normalize_rate_limit_ip(_client_ip(request, cfg))


def _is_https_request(request: Request, cfg: ArenaServerConfig | None = None) -> bool:
    if request.url.scheme == "https":
        return True
    peer = request.client.host if request.client else ""
    if _is_trusted_proxy(peer, cfg):
        parts = [p.strip().lower() for p in request.headers.get("x-forwarded-proto", "").split(",") if p.strip()]
        return bool(parts and parts[-1] == "https")
    return False


def _extract_session_token(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    cookie_tok = request.cookies.get(_SESSION_COOKIE_NAME, "")
    return cookie_tok.strip() if cookie_tok else ""


def _set_session_cookie(
    response: Response,
    token: str,
    request: Request,
    root_path: str,
    cfg: ArenaServerConfig | None = None,
) -> None:
    response.set_cookie(
        key=_SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_MS // 1000,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request, cfg),
        path=root_path or "/",
    )


def _clear_session_cookie(
    response: Response,
    request: Request,
    root_path: str,
    cfg: ArenaServerConfig | None = None,
) -> None:
    response.delete_cookie(
        key=_SESSION_COOKIE_NAME,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request, cfg),
        path=root_path or "/",
    )


def _set_oauth_state_cookie(
    response: Response,
    state: str,
    request: Request,
    root_path: str,
    cfg: ArenaServerConfig | None = None,
) -> None:
    response.set_cookie(
        key=_OAUTH_STATE_COOKIE_NAME,
        value=state,
        max_age=OAUTH_STATE_TTL_MS // 1000,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request, cfg),
        path=root_path or "/",
    )


def _clear_oauth_state_cookie(
    response: Response,
    request: Request,
    root_path: str,
    cfg: ArenaServerConfig | None = None,
) -> None:
    response.delete_cookie(
        key=_OAUTH_STATE_COOKIE_NAME,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request, cfg),
        path=root_path or "/",
    )


def _resolve_public_base_url(request: Request, cfg: ArenaServerConfig) -> str:
    if cfg.oauth.public_base_url:
        return cfg.oauth.public_base_url
    peer = request.client.host if request.client else ""
    scheme = "https" if _is_https_request(request, cfg) else request.url.scheme
    host = ""
    if _is_trusted_proxy(peer, cfg):
        xfh_parts = [p.strip() for p in request.headers.get("x-forwarded-host", "").split(",") if p.strip()]
        if xfh_parts and _is_valid_host_header(xfh_parts[-1]):
            host = xfh_parts[-1]
    if not host:
        raw_host = request.headers.get("host", "").strip()
        if _is_valid_host_header(raw_host):
            host = raw_host
        elif _is_valid_host_header(request.url.netloc):
            host = request.url.netloc
        else:
            raise HTTPException(status_code=400, detail="invalid Host header")
    return f"{scheme}://{host}{cfg.root_path}".rstrip("/")


def _app_home_url(root_path: str, query: dict[str, str], *, return_to: str = "") -> str:
    if return_to in ("bots", "console"):
        base = f"{root_path}/{return_to}" if root_path else f"/{return_to}"
    else:
        base = f"{root_path}/" if root_path else "/"
    return f"{base}?{urlencode(query)}" if query else base


def _extract_ws_token(ws: WebSocket) -> tuple[str, str | None]:
    """Extract a Bot API key from ``Authorization: Bearer <key>`` or the
    ``Sec-WebSocket-Protocol`` header (``bakkai.bearer.<key>``).

    Query-string tokens (``?token=...``) are intentionally rejected so long-lived
    credentials never leak into access logs, proxy logs, or browser referrers.
    """
    auth = ws.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip(), None
    raw_protos = ws.headers.get("sec-websocket-protocol", "")
    if raw_protos:
        protos = [p.strip() for p in raw_protos.split(",") if p.strip()]
        matched_proto: str | None = None
        token = ""
        preferred_reply: str | None = None
        for proto in protos:
            if proto.lower().startswith(_WS_BEARER_SUBPROTOCOL_PREFIX):
                cand = proto[len(_WS_BEARER_SUBPROTOCOL_PREFIX) :].strip()
                if cand and not token:
                    token = cand
                    matched_proto = proto
            elif preferred_reply is None:
                preferred_reply = proto
        if token:
            return token, (preferred_reply or matched_proto)
    return "", None


def _ws_message_size_bytes(msg: dict[str, Any]) -> int:
    raw_b = msg.get("bytes")
    if raw_b is not None:
        return len(raw_b)
    txt = msg.get("text")
    if txt is not None:
        return len(txt.encode("utf-8"))
    return 0


def _load_leaderboard_and_styles(
    store: ArenaStore,
    *,
    mode: str,
    limit: int,
    include_unranked: bool,
    window_matches: int,
) -> tuple[list[Any], dict[str, Any]]:
    profiles = store.list_leaderboard(
        mode=mode,
        limit=limit,
        include_unranked=include_unranked,
    )
    style_map = store.get_bot_styles_batch(
        [p.bot_id for p in profiles],
        mode=mode,
        window_matches=window_matches,
    )
    return profiles, style_map


def create_arena_app(
    data_dir: str | Path = "./arena_data",
    config: ArenaServerConfig | None = None,
) -> FastAPI:
    cfg = config or ArenaServerConfig()
    store = ArenaStore(
        data_dir,
        replay_retention_days=cfg.replay_retention_days,
        replay_max_total_bytes=cfg.replay_max_total_bytes,
    )
    coordinator = ArenaCoordinator(store, cfg)
    auth_limiter = _SlidingWindowLimiter()
    public_limiter = _SlidingWindowLimiter()
    rooms_cache: dict[str | None, tuple[float, tuple[str, ...], list[dict[str, Any]]]] = {}

    def _check_admin_token(client_ip: str, x_admin_token: str | None, *, required: bool) -> bool:
        rl_key = _normalize_rate_limit_ip(client_ip)
        if required or x_admin_token is not None:
            auth_limiter.assert_not_limited("admin_token_fail", rl_key, limit=15, window_sec=300.0)
        is_admin = (
            cfg.admin_token is not None
            and x_admin_token is not None
            and _const_time_eq(x_admin_token, cfg.admin_token)
        )
        if not is_admin and (required or x_admin_token is not None):
            auth_limiter.record("admin_token_fail", rl_key, window_sec=300.0)
            raise HTTPException(status_code=403, detail="invalid or missing X-Admin-Token")
        return is_admin

    def _check_analytics_limit(request: Request) -> None:
        public_limiter.check("public_analytics", _rate_limit_ip(request, cfg), limit=120, window_sec=60.0)

    def _endpoints_payload(mode_hint: str | None = None) -> dict[str, Any]:
        prefix = cfg.root_path
        default_m = mode_hint if mode_hint in VALID_ARENA_MODES else cfg.mode
        return {
            "bap1": f"{prefix}/ws/bap1",
            "json": f"{prefix}/ws/play?wire=json",
            "mjai": f"{prefix}/ws/mjai",
            "defaultMode": default_m,
            "byMode": {
                "yonma": {
                    "bap1": f"{prefix}/ws/bap1?mode=yonma",
                    "json": f"{prefix}/ws/play?wire=json&mode=yonma",
                    "mjai": f"{prefix}/ws/mjai?mode=yonma",
                },
                "sanma": {
                    "bap1": f"{prefix}/ws/bap1?mode=sanma",
                    "json": f"{prefix}/ws/play?wire=json&mode=sanma",
                    "mjai": f"{prefix}/ws/mjai?mode=sanma",
                },
            },
        }

    async def _current_user(request: Request) -> UserAccount | None:
        tok = _extract_session_token(request)
        if not tok:
            return None
        return await asyncio.to_thread(store.authenticate_session, tok)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if cfg.allow_open_registration and not cfg.require_account:
            if cfg.admin_token is None:
                logger.warning(
                    "SECURITY WARNING: open anonymous bot registration is enabled "
                    "(allow_open_registration=True without admin_token or require_account); "
                    "anyone can register bots on POST /api/bots/register."
                )
            else:
                logger.warning(
                    "SECURITY WARNING: open anonymous bot registration is enabled "
                    "(allow_open_registration=True without require_account, even though admin_token "
                    "is also configured); anyone can register bots on POST /api/bots/register."
                )
        elif cfg.admin_token is None and not cfg.require_account:
            logger.warning(
                "Bot registration is disabled by default (403) because neither admin_token, "
                "require_account, nor allow_open_registration is configured."
            )
        if cfg.replay_retention_days is not None or cfg.replay_max_total_bytes is not None:
            try:
                await asyncio.to_thread(store.prune_replays, sweep_orphans=True)
            except Exception:
                logger.warning("startup replay retention sweep failed", exc_info=True)
        try:
            await asyncio.to_thread(store.backfill_match_styles)
        except Exception:
            logger.warning("startup style backfill failed", exc_info=True)
        await coordinator.start()
        try:
            yield
        finally:
            await coordinator.stop()
            await asyncio.to_thread(store.close)

    app = FastAPI(
        title="Bakkai Mahjong AI Arena",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.coordinator = coordinator
    app.state.config = cfg
    app.state.auth_limiter = auth_limiter
    app.state.public_limiter = public_limiter

    @app.get("/")
    async def index_metadata() -> dict[str, Any]:
        return {
            "service": "bakkai-mahjong-arena",
            "version": "0.2.0",
            "headless": True,
            "defaultMode": cfg.mode,
            "roundMode": cfg.round_mode,
            "ratingSystem": RATING_SYSTEM_NAME,
            "rootPath": cfg.root_path,
            "requireAccount": cfg.require_account,
            "maxBotsPerUser": cfg.max_bots_per_user,
            "oauthProviders": cfg.oauth.enabled_map(),
            "endpoints": _endpoints_payload(),
        }

    @app.get("/api/status")
    async def get_status(
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
    ) -> dict[str, Any]:
        arenas: dict[str, dict[str, Any]] = {}
        for m in VALID_ARENA_MODES:
            online_m = sum(
                1 for c in coordinator.connections.values() if not c.closed and c.mode == m
            )
            rooms_m = sum(1 for r in coordinator.active_rooms.values() if r.mode == m)
            arenas[m] = {
                "mode": m,
                "seatCount": 3 if m == "sanma" else 4,
                "roundMode": cfg.round_mode,
                "rulePreset": cfg.rule_for_mode(m),
                "onlineBots": online_m,
                "queuedBots": coordinator.queued_count(m),
                "activeRooms": rooms_m,
            }
        selected = normalize_mode(mode, default=cfg.mode)
        sel_info = arenas[selected]
        return {
            "service": "bakkai-mahjong-arena",
            "headless": True,
            "mode": selected,
            "defaultMode": cfg.mode,
            "roundMode": cfg.round_mode,
            "rulePreset": sel_info["rulePreset"],
            "ratingSystem": RATING_SYSTEM_NAME,
            "baseTurnMs": cfg.base_turn_ms,
            "bankMs": cfg.bank_ms,
            "disconnectAutoWin": cfg.disconnect_auto_win,
            "anchorFillAfterSec": cfg.anchor_fill_after_sec,
            "onlineBots": len(coordinator.connections) if mode is None else sel_info["onlineBots"],
            "queuedBots": coordinator.queued_count(None if mode is None else selected),
            "activeRooms": len(coordinator.active_rooms) if mode is None else sel_info["activeRooms"],
            "arenas": arenas,
            "registrationProtected": bool(cfg.require_account or not cfg.allow_open_registration),
            "openRegistration": bool(cfg.allow_open_registration and not cfg.require_account),
            "requireAccount": cfg.require_account,
            "maxBotsPerUser": cfg.max_bots_per_user,
            "oauthProviders": cfg.oauth.enabled_map(),
            "rootPath": cfg.root_path,
        }

    @app.post("/api/auth/register")
    async def auth_register(
        body: AuthCredentialsRequest,
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        if not cfg.require_account and not cfg.allow_open_registration:
            raise HTTPException(status_code=403, detail="account registration is disabled")
        auth_limiter.check("auth_register", _rate_limit_ip(request, cfg), limit=20, window_sec=600.0)
        try:
            user, session_token = await asyncio.to_thread(
                store.register_user, body.username, body.password
            )
        except ValueError as exc:
            msg = str(exc)
            code = 409 if "already registered" in msg else 400
            raise HTTPException(status_code=code, detail=msg) from exc
        _set_session_cookie(response, session_token, request, cfg.root_path, cfg)
        return {
            "user": user.to_dict(),
            "sessionToken": session_token,
            "bots": [],
            "identities": [],
            "oauthProviders": cfg.oauth.enabled_map(),
            "maxBotsPerUser": cfg.max_bots_per_user,
        }

    @app.post("/api/auth/login")
    async def auth_login(
        body: AuthCredentialsRequest,
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        auth_limiter.check("auth_login", _rate_limit_ip(request, cfg), limit=30, window_sec=300.0)
        res = await asyncio.to_thread(store.login_user, body.username, body.password)
        if res is None:
            raise HTTPException(status_code=401, detail="invalid username or password")
        user, session_token = res
        bots, identities = await asyncio.to_thread(
            lambda: (store.list_user_bots(user.user_id), store.list_user_identities(user.user_id))
        )
        _set_session_cookie(response, session_token, request, cfg.root_path, cfg)
        return {
            "user": user.to_dict(),
            "sessionToken": session_token,
            "bots": bots,
            "identities": identities,
            "oauthProviders": cfg.oauth.enabled_map(),
            "maxBotsPerUser": cfg.max_bots_per_user,
        }

    @app.post("/api/auth/logout")
    async def auth_logout(request: Request, response: Response) -> dict[str, Any]:
        tok = _extract_session_token(request)
        if tok:
            await asyncio.to_thread(store.revoke_session, tok)
        _clear_session_cookie(response, request, cfg.root_path, cfg)
        return {"ok": True}

    @app.get("/api/auth/me")
    async def auth_me(request: Request) -> dict[str, Any]:
        user = await _current_user(request)
        providers_map = cfg.oauth.enabled_map()
        common = {
            "oauthProviders": providers_map,
            "requireAccount": cfg.require_account,
            "registrationProtected": bool(cfg.require_account or not cfg.allow_open_registration),
            "openRegistration": bool(cfg.allow_open_registration and not cfg.require_account),
            "maxBotsPerUser": cfg.max_bots_per_user,
            "maxBotsPerMode": cfg.max_bots_per_mode,
            "endpoints": _endpoints_payload(),
        }
        if user is None:
            return {
                "authenticated": False,
                "user": None,
                "bots": [],
                "identities": [],
                "modeQuota": None,
                **common,
            }
        bots, identities, mode_quota = await asyncio.to_thread(
            lambda: (
                store.list_user_bots(user.user_id),
                store.list_user_identities(user.user_id),
                store.get_user_mode_quota(user.user_id, max_per_mode=cfg.max_bots_per_mode),
            )
        )
        return {
            "authenticated": True,
            "user": user.to_dict(),
            "bots": bots,
            "identities": identities,
            "modeQuota": mode_quota,
            **common,
        }

    @app.patch("/api/auth/me")
    async def auth_update_me(body: UpdateProfileRequest, request: Request) -> dict[str, Any]:
        user = await _current_user(request)
        if user is None:
            raise HTTPException(status_code=401, detail="account sign-in required")
        if body.displayName is None and body.isAnonymous is None:
            raise HTTPException(status_code=400, detail="no profile fields specified")
        auth_limiter.check("auth_profile_update", _rate_limit_ip(request, cfg), limit=30, window_sec=600.0)
        try:
            updated = await asyncio.to_thread(
                store.update_user_profile,
                user.user_id,
                display_name=body.displayName,
                is_anonymous=body.isAnonymous,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, "user": updated.to_dict()}

    @app.get("/api/auth/oauth/{provider}/start")
    async def oauth_start(
        provider: str,
        request: Request,
        return_to: str = Query(default="", pattern="^(|bots|console)$"),
    ) -> RedirectResponse:
        p = provider.strip().lower()
        if p not in OAUTH_PROVIDERS:
            raise HTTPException(status_code=404, detail="unsupported oauth provider")
        prov_cfg = cfg.oauth.get(p)
        if prov_cfg is None:
            raise HTTPException(
                status_code=503,
                detail=f"oauth provider {p!r} is not configured on this server",
            )
        auth_limiter.check("oauth_start", _rate_limit_ip(request, cfg), limit=40, window_sec=300.0)

        current = await _current_user(request)
        code_verifier = generate_code_verifier()
        state = await asyncio.to_thread(
            store.create_oauth_state,
            p,
            code_verifier,
            link_user_id=current.user_id if current is not None else None,
            return_to=return_to,
        )
        redirect_uri = f"{_resolve_public_base_url(request, cfg)}/api/auth/oauth/{p}/callback"
        authorize_url = build_authorize_url(
            prov_cfg,
            redirect_uri=redirect_uri,
            state=state,
            code_verifier=code_verifier,
        )
        resp = RedirectResponse(url=authorize_url, status_code=302)
        _set_oauth_state_cookie(resp, state, request, cfg.root_path, cfg)
        return resp

    @app.get("/api/auth/oauth/{provider}/callback")
    async def oauth_callback(
        provider: str,
        request: Request,
        code: str | None = Query(default=None),
        state: str | None = Query(default=None),
        error: str | None = Query(default=None),
    ) -> RedirectResponse:
        p = provider.strip().lower()
        dest_return = ""

        def _err_redirect(err_code: str, ret: str = "") -> RedirectResponse:
            r = RedirectResponse(
                url=_app_home_url(
                    cfg.root_path,
                    {"auth_error": err_code, "auth_provider": p},
                    return_to=ret or dest_return,
                ),
                status_code=302,
            )
            _clear_oauth_state_cookie(r, request, cfg.root_path, cfg)
            return r

        if p not in OAUTH_PROVIDERS:
            return _err_redirect("unsupported_provider")
        prov_cfg = cfg.oauth.get(p)
        if prov_cfg is None:
            return _err_redirect("provider_unconfigured")
        auth_limiter.check("oauth_callback", _rate_limit_ip(request, cfg), limit=40, window_sec=300.0)

        cookie_state = request.cookies.get(_OAUTH_STATE_COOKIE_NAME, "")
        if error:
            if state and cookie_state and _const_time_eq(cookie_state, state):
                consumed = await asyncio.to_thread(store.consume_oauth_state, state, p)
                if consumed is not None:
                    dest_return = consumed.get("return_to", "")
            return _err_redirect("cancelled" if error == "access_denied" else "provider_error")
        if not code or not state:
            return _err_redirect("invalid_state")

        if not cookie_state or not _const_time_eq(cookie_state, state):
            return _err_redirect("invalid_state")

        state_rec = await asyncio.to_thread(store.consume_oauth_state, state, p)
        if state_rec is None:
            return _err_redirect("invalid_state")
        dest_return = state_rec.get("return_to", "")

        link_user_id: str | None = state_rec["link_user_id"]
        if link_user_id is not None:
            cur = await _current_user(request)
            if cur is None or cur.user_id != link_user_id:
                return _err_redirect("session_changed")

        redirect_uri = f"{_resolve_public_base_url(request, cfg)}/api/auth/oauth/{p}/callback"
        try:
            profile = await exchange_code_and_fetch_profile(
                prov_cfg,
                code=code,
                code_verifier=state_rec["code_verifier"],
                redirect_uri=redirect_uri,
                transport=cfg.oauth_http_transport,
            )
        except OAuthError as exc:
            return _err_redirect(exc.code)

        try:
            _user, session_token, _created = await asyncio.to_thread(
                store.upsert_oauth_user,
                profile,
                link_user_id=link_user_id,
                allow_create=bool(cfg.require_account or cfg.allow_open_registration),
            )
        except PermissionError as exc:
            err_msg = str(exc) or "identity_in_use"
            if err_msg == "account registration is disabled":
                return _err_redirect("registration_disabled")
            return _err_redirect(err_msg)
        except LookupError:
            return _err_redirect("session_changed")

        query = {"auth_ok": p}
        if link_user_id is not None:
            query["auth_linked"] = "1"
        resp = RedirectResponse(
            url=_app_home_url(cfg.root_path, query, return_to=dest_return),
            status_code=302,
        )
        _clear_oauth_state_cookie(resp, request, cfg.root_path, cfg)
        _set_session_cookie(resp, session_token, request, cfg.root_path, cfg)
        return resp

    @app.get("/api/leaderboard")
    async def get_leaderboard(
        request: Request,
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
        limit: int = Query(default=100, ge=1, le=500),
        include_unranked: bool = Query(default=True),
    ) -> dict[str, Any]:
        _check_analytics_limit(request)
        arena_mode = normalize_mode(mode, default=cfg.mode)
        profiles, style_map = await asyncio.to_thread(
            lambda: _load_leaderboard_and_styles(
                store,
                mode=arena_mode,
                limit=limit,
                include_unranked=include_unranked,
                window_matches=STYLE_WINDOW_MATCHES,
            )
        )
        rows = []
        official_rank = 0
        for prof in profiles:
            d = prof.to_dict()
            if prof.games_played > 0:
                official_rank += 1
                d["ranked"] = True
                d["rank"] = official_rank
            else:
                d["ranked"] = False
                d["rank"] = None
            conn = coordinator.connections.get(prof.bot_id)
            in_this_arena = conn is not None and not conn.closed and conn.mode == arena_mode
            d["online"] = bool(prof.is_anchor or in_this_arena)
            d["inQueue"] = coordinator.is_queued(prof.bot_id, arena_mode)
            d["activeMatchId"] = (
                conn.active_match_id if (in_this_arena and conn is not None) else None
            )
            style_prof = style_map.get(prof.bot_id)
            if style_prof is not None:
                d["style"] = style_prof.to_dict()
            rows.append(d)
        disabled_ids = await asyncio.to_thread(store.list_disabled_bot_ids)
        return {
            "mode": arena_mode,
            "rulePreset": cfg.rule_for_mode(arena_mode),
            "ratingSystem": RATING_SYSTEM_NAME,
            "ptUnit": "pt",
            "ptScale": 1000,
            "styleWindowMatches": STYLE_WINDOW_MATCHES,
            "styleQuadrants": style_quadrant_schema(),
            "disabledBotIds": disabled_ids,
            "bots": rows,
        }

    @app.get("/api/styles")
    async def get_styles_overview(
        request: Request,
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
        limit: int = Query(default=100, ge=1, le=500),
        window: int = Query(default=STYLE_WINDOW_MATCHES, ge=1, le=1000),
        include_unranked: bool = Query(default=False),
    ) -> dict[str, Any]:
        _check_analytics_limit(request)
        arena_mode = normalize_mode(mode, default=cfg.mode)
        profiles, style_map = await asyncio.to_thread(
            lambda: _load_leaderboard_and_styles(
                store,
                mode=arena_mode,
                limit=limit,
                include_unranked=include_unranked,
                window_matches=window,
            )
        )
        by_archetype: dict[str, int] = {
            "open_speed": 0,
            "balanced": 0,
            "riichi_attack": 0,
            "menzen_power": 0,
            "observing": 0,
        }
        by_guardian: dict[str, int] = {
            "青龙": 0,
            "朱雀": 0,
            "白虎": 0,
            "玄武": 0,
        }
        entries = []
        official_rank = 0
        for prof in profiles:
            if prof.games_played > 0:
                official_rank += 1
                rank_val: int | None = official_rank
            else:
                rank_val = None
            st = style_map[prof.bot_id]
            by_archetype[st.archetype] = by_archetype.get(st.archetype, 0) + 1
            if st.guardian in by_guardian:
                by_guardian[st.guardian] += 1
            entries.append(
                {
                    "botId": prof.bot_id,
                    "name": prof.name,
                    **({"names": dict(prof.names)} if prof.names else {}),
                    "isAnchor": prof.is_anchor,
                    "isOfficial": prof.is_official or prof.is_anchor,
                    "isMlModel": prof.is_ml_model,
                    "isFoundation": prof.is_foundation,
                    "rank": rank_val,
                    "rating": round(prof.rating, 2),
                    "games": prof.games_played,
                    "style": st.to_dict(),
                }
            )
        return {
            "mode": arena_mode,
            "rulePreset": cfg.rule_for_mode(arena_mode),
            "windowMatches": int(window),
            "quadrants": style_quadrant_schema(),
            "distribution": {
                "byArchetype": by_archetype,
                "byGuardian": by_guardian,
            },
            "bots": entries,
        }

    @app.get("/api/rankings/metrics")
    async def get_metric_rankings_overview(
        request: Request,
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
        period: str = Query(default="all", max_length=24),
        start_date: str | None = Query(default=None, max_length=16),
        end_date: str | None = Query(default=None, max_length=16),
        top: int | None = Query(default=None, ge=1, le=50),
    ) -> dict[str, Any]:
        _check_analytics_limit(request)
        arena_mode = normalize_mode(mode, default=cfg.mode)
        try:
            return await asyncio.to_thread(
                lambda: store.get_metric_rankings_overview(
                    mode=arena_mode,
                    period=period,
                    start_date=start_date,
                    end_date=end_date,
                    top_override=top,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/rankings/metrics/{metric_key}")
    async def get_single_metric_ranking(
        metric_key: str,
        request: Request,
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
        period: str = Query(default="all", max_length=24),
        start_date: str | None = Query(default=None, max_length=16),
        end_date: str | None = Query(default=None, max_length=16),
        limit: int = Query(default=200, ge=1, le=500),
    ) -> dict[str, Any]:
        _check_analytics_limit(request)
        arena_mode = normalize_mode(mode, default=cfg.mode)
        try:
            data = await asyncio.to_thread(
                lambda: store.get_single_metric_ranking(
                    metric_key,
                    mode=arena_mode,
                    period=period,
                    start_date=start_date,
                    end_date=end_date,
                    limit=limit,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if data is None:
            raise HTTPException(status_code=404, detail=f"Unknown ranking metric: {metric_key}")
        return data

    @app.get("/api/bots/official")
    async def list_official_bots(
        request: Request,
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
        include_anchors: bool = Query(default=True),
        include_mlai: bool = Query(default=True),
    ) -> dict[str, Any]:
        public_limiter.check("official_bots", _rate_limit_ip(request, cfg), limit=180, window_sec=60.0)
        arena_mode = normalize_mode(mode, default=cfg.mode)
        profiles = await asyncio.to_thread(
            store.list_official_bots,
            mode=arena_mode,
            include_anchors=include_anchors,
            include_mlai=include_mlai,
        )
        entries = []
        for prof in profiles:
            d = prof.to_dict()
            conn = coordinator.connections.get(prof.bot_id)
            in_mode = conn is not None and not conn.closed and conn.mode == arena_mode
            d["online"] = bool(prof.is_anchor or in_mode)
            d["inQueue"] = coordinator.is_queued(prof.bot_id, arena_mode)
            d["activeMatchId"] = conn.active_match_id if (in_mode and conn is not None) else None
            entries.append(d)
        return {
            "mode": arena_mode,
            "rulePreset": cfg.rule_for_mode(arena_mode),
            "count": len(entries),
            "bots": entries,
        }

    @app.get("/api/admin/bots")
    async def admin_list_bots(
        request: Request,
        x_admin_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = await _current_user(request)
        tok_admin = _check_admin_token(_client_ip(request, cfg), x_admin_token, required=False)
        if not (tok_admin or (user is not None and user.is_admin)):
            raise HTTPException(
                status_code=403 if user is not None else 401,
                detail="administrator privileges required",
            )
        bots = await asyncio.to_thread(store.list_all_bots_for_admin)
        for b in bots:
            conn = coordinator.connections.get(b["botId"])
            alive = conn is not None and not conn.closed
            b["online"] = bool(alive)
            b["activeMatchId"] = conn.active_match_id if alive else None
        return {"count": len(bots), "bots": bots}

    @app.get("/api/bots/{bot_id}")
    async def get_bot_detail(
        bot_id: str,
        request: Request,
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
        limit: int = Query(default=30, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        history_limit: int = Query(default=100, ge=1, le=500),
        window: int = Query(default=STYLE_WINDOW_MATCHES, ge=1, le=1000),
    ) -> dict[str, Any]:
        _check_analytics_limit(request)
        arena_mode = normalize_mode(mode, default=cfg.mode)
        canon_id = resolve_official_bot_id(bot_id)
        user = await _current_user(request)
        detail = await asyncio.to_thread(
            store.get_bot_detail,
            canon_id,
            mode=arena_mode,
            match_limit=limit,
            match_offset=offset,
            history_limit=history_limit,
            style_window=window,
            viewer_user_id=user.user_id if user is not None else None,
            viewer_is_admin=bool(user is not None and user.is_admin),
        )
        if detail is None:
            raise HTTPException(status_code=404, detail=f"bot {bot_id!r} not found")
        conn = coordinator.connections.get(canon_id)
        is_anchor = bool(detail["bot"].get("isAnchor"))
        is_disabled = bool(detail["bot"].get("isDisabled"))
        for m_key, m_info in detail.get("modes", {}).items():
            in_m = conn is not None and not conn.closed and conn.mode == m_key
            m_info["online"] = bool((is_anchor and not is_disabled) or in_m)
            m_info["inQueue"] = coordinator.is_queued(canon_id, m_key)
            m_info["activeMatchId"] = conn.active_match_id if (in_m and conn is not None) else None
        in_primary = conn is not None and not conn.closed and conn.mode == arena_mode
        detail["bot"]["online"] = bool((is_anchor and not is_disabled) or in_primary)
        detail["bot"]["inQueue"] = coordinator.is_queued(canon_id, arena_mode)
        detail["bot"]["activeMatchId"] = (
            conn.active_match_id if (in_primary and conn is not None) else None
        )
        detail["rulePreset"] = cfg.rule_for_mode(arena_mode)
        return detail

    @app.get("/api/bots/{bot_id}/matches")
    async def list_bot_matches(
        bot_id: str,
        request: Request,
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
        limit: int = Query(default=30, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        public_limiter.check("matches_list", _rate_limit_ip(request, cfg), limit=180, window_sec=60.0)
        canon_id = resolve_official_bot_id(bot_id)
        prof = await asyncio.to_thread(store.get_bot, canon_id, mode=mode or cfg.mode)
        if prof is None:
            raise HTTPException(status_code=404, detail=f"bot {bot_id!r} not found")
        matches, total = await asyncio.to_thread(
            store.list_bot_matches,
            canon_id,
            mode=mode,
            limit=limit,
            offset=offset,
        )
        return {
            "botId": canon_id,
            "mode": mode,
            "total": total,
            "limit": limit,
            "offset": offset,
            "ratingSystem": RATING_SYSTEM_NAME,
            "ptUnit": "pt",
            "ptScale": 1000,
            "matches": matches,
        }

    @app.get("/api/bots/{bot_id}/style")
    async def get_bot_style(
        bot_id: str,
        request: Request,
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
        window: int = Query(default=STYLE_WINDOW_MATCHES, ge=1, le=1000),
    ) -> dict[str, Any]:
        _check_analytics_limit(request)
        arena_mode = normalize_mode(mode, default=cfg.mode)
        canon_id = resolve_official_bot_id(bot_id)
        prof, style_prof = await asyncio.to_thread(
            lambda: (
                store.get_bot(canon_id, mode=arena_mode),
                store.get_bot_style(canon_id, mode=arena_mode, window_matches=window),
            )
        )
        if prof is None or style_prof is None:
            raise HTTPException(status_code=404, detail=f"bot {bot_id!r} not found")
        return {
            "bot": prof.to_dict(),
            "mode": arena_mode,
            "windowMatches": int(window),
            "style": style_prof.to_dict(),
            "quadrants": style_quadrant_schema(),
        }

    @app.get("/api/bots/{bot_id}/head-to-head")
    async def list_bot_head_to_head(
        bot_id: str,
        request: Request,
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
        limit: int = Query(default=120, ge=1, le=300),
    ) -> dict[str, Any]:
        _check_analytics_limit(request)
        arena_mode = normalize_mode(mode, default=cfg.mode)
        canon_id = resolve_official_bot_id(bot_id)
        payload = await asyncio.to_thread(
            store.list_bot_head_to_head,
            canon_id,
            mode=arena_mode,
            limit=limit,
        )
        if payload is None:
            raise HTTPException(status_code=404, detail=f"bot {bot_id!r} not found")
        payload["rulePreset"] = cfg.rule_for_mode(arena_mode)
        return payload

    @app.get("/api/bots/{bot_id}/head-to-head/{opponent_id}")
    async def get_bot_head_to_head_detail(
        bot_id: str,
        opponent_id: str,
        request: Request,
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
        match_limit: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        _check_analytics_limit(request)
        arena_mode = normalize_mode(mode, default=cfg.mode)
        self_id = resolve_official_bot_id(bot_id)
        opp_id = resolve_official_bot_id(opponent_id)
        if self_id == opp_id:
            raise HTTPException(status_code=400, detail="opponent_id must differ from bot_id")
        payload = await asyncio.to_thread(
            store.get_bot_head_to_head_detail,
            self_id,
            opp_id,
            mode=arena_mode,
            match_limit=match_limit,
        )
        if payload is None:
            raise HTTPException(status_code=404, detail="bot or opponent not found")
        payload["rulePreset"] = cfg.rule_for_mode(arena_mode)
        return payload

    @app.post("/api/admin/bots/{bot_id}/issue-key")
    async def admin_issue_official_bot_key(
        bot_id: str,
        request: Request,
        x_admin_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_admin_token(_client_ip(request, cfg), x_admin_token, required=True)
        canon_id = resolve_official_bot_id(bot_id)
        try:
            prof, api_key = await asyncio.to_thread(store.issue_official_bot_api_key, canon_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        await coordinator.revoke_bot_connection(canon_id, reason="official api key rotated")
        return {
            "bot": prof.to_dict(),
            "apiKey": api_key,
            "endpoints": _endpoints_payload(prof.mode_hint),
        }

    @app.post("/api/admin/mlai/sync")
    async def admin_sync_mlai_leaderboard(
        body: SyncMlaiLeaderboardRequest,
        request: Request,
        x_admin_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_admin_token(_client_ip(request, cfg), x_admin_token, required=True)
        try:
            return await asyncio.to_thread(
                store.sync_mlai_leaderboard,
                body.bots,
                mode=body.mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/bots/register")
    async def register_bot(
        body: RegisterBotRequest,
        request: Request,
        x_admin_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        client_ip = _client_ip(request, cfg)
        user = await _current_user(request)
        user_is_admin = bool(user is not None and user.is_admin)
        admin_required = (
            not user_is_admin
            and cfg.admin_token is not None
            and not cfg.require_account
            and not cfg.allow_open_registration
        )
        is_admin = _check_admin_token(client_ip, x_admin_token, required=admin_required) or user_is_admin
        if cfg.admin_token is None and not cfg.require_account and not cfg.allow_open_registration and not is_admin:
            raise HTTPException(
                status_code=403,
                detail=(
                    "bot registration is disabled by default; configure admin_token, "
                    "require_account, or explicitly enable allow_open_registration"
                ),
            )
        if cfg.require_account and not is_admin and user is None:
            raise HTTPException(
                status_code=401,
                detail="please register and sign in to an account before creating a bot API key",
            )
        if not is_admin:
            auth_limiter.check("bot_register", _rate_limit_ip(request, cfg), limit=30, window_sec=600.0)
        try:
            prof, api_key = await asyncio.to_thread(
                store.register_bot,
                body.name,
                protocol_hint=body.protocolHint,
                mode_hint=body.modeHint,
                description=body.description,
                owner_user_id=user.user_id if user is not None else None,
                max_bots_per_user=None if is_admin else (cfg.max_bots_per_user if user is not None else None),
                max_bots_per_mode=None if is_admin else (cfg.max_bots_per_mode if user is not None else None),
            )
        except ValueError as exc:
            msg = str(exc)
            status = (
                409
                if ("already registered" in msg or "quota reached" in msg or "reserved official" in msg)
                else 400
            )
            raise HTTPException(status_code=status, detail=msg) from exc
        return {
            "bot": prof.to_dict(include_private_owner=user is not None),
            "apiKey": api_key,
            "endpoints": _endpoints_payload(body.modeHint),
        }

    @app.patch("/api/bots/{bot_id}")
    async def update_bot_profile(
        bot_id: str,
        body: UpdateBotRequest,
        request: Request,
        x_admin_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = await _current_user(request)
        client_ip = _client_ip(request, cfg)
        tok_admin = _check_admin_token(client_ip, x_admin_token, required=False)
        is_admin = tok_admin or bool(user is not None and user.is_admin)
        if user is None and not tok_admin:
            raise HTTPException(status_code=401, detail="account sign-in required")
        if (
            body.name is None
            and body.description is None
            and body.isDisabled is None
            and body.isPaused is None
        ):
            raise HTTPException(status_code=400, detail="no bot fields specified")
        if not is_admin:
            auth_limiter.check("bot_update", _rate_limit_ip(request, cfg), limit=30, window_sec=600.0)
        try:
            prof = await asyncio.to_thread(
                store.update_bot_profile,
                bot_id,
                owner_user_id=user.user_id if user is not None else None,
                name=body.name,
                description=body.description,
                is_disabled=body.isDisabled,
                is_paused=body.isPaused,
                is_admin=is_admin,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            status = 409 if "already registered" in str(exc) else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        if body.isDisabled is True:
            await coordinator.disable_bot_connection(prof.bot_id, reason="bot is disabled")
        elif body.isDisabled is False:
            coordinator.enable_bot_connection(prof.bot_id)
        if body.isPaused is True:
            coordinator.pause_bot_connection(prof.bot_id)
        elif body.isPaused is False:
            coordinator.unpause_bot_connection(prof.bot_id)
        return {"ok": True, "bot": prof.to_dict(include_private_owner=True)}

    @app.post("/api/bots/{bot_id}/rotate-key")
    async def rotate_bot_key(bot_id: str, request: Request) -> dict[str, Any]:
        user = await _current_user(request)
        if user is None:
            raise HTTPException(status_code=401, detail="account sign-in required")
        auth_limiter.check("bot_rotate", _rate_limit_ip(request, cfg), limit=30, window_sec=600.0)
        try:
            prof, api_key = await asyncio.to_thread(
                store.rotate_bot_api_key, bot_id, owner_user_id=user.user_id
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        await coordinator.revoke_bot_connection(bot_id, reason="api key rotated")
        return {
            "bot": prof.to_dict(),
            "apiKey": api_key,
            "endpoints": _endpoints_payload(prof.mode_hint),
        }

    @app.get("/api/rooms")
    async def list_active_rooms(
        request: Request,
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
    ) -> dict[str, Any]:
        public_limiter.check("rooms_list", _rate_limit_ip(request, cfg), limit=120, window_sec=60.0)
        now_mono = time.monotonic()
        room_ids = tuple(coordinator.active_rooms.keys())
        cached = rooms_cache.get(mode)
        if cached is not None and cached[1] == room_ids and (now_mono - cached[0]) < 0.25:
            return {"mode": mode, "rooms": cached[2]}
        rooms = [
            r.spectator_summary(delay_sec=cfg.spectator_delay_sec)
            for r in coordinator.active_rooms.values()
            if mode is None or r.mode == mode
        ]
        rooms_cache[mode] = (now_mono, room_ids, rooms)
        return {"mode": mode, "rooms": rooms}

    @app.get("/api/matches")
    async def list_matches(
        request: Request,
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
        bot_id: str | None = Query(default=None),
        limit: int = Query(default=30, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        public_limiter.check("matches_list", _rate_limit_ip(request, cfg), limit=180, window_sec=60.0)
        if bot_id:
            canon_id = resolve_official_bot_id(bot_id)
            matches, total = await asyncio.to_thread(
                store.list_bot_matches,
                canon_id,
                mode=mode,
                limit=limit,
                offset=offset,
            )
            return {
                "mode": mode,
                "botId": canon_id,
                "total": total,
                "limit": limit,
                "offset": offset,
                "ratingSystem": RATING_SYSTEM_NAME,
                "ptUnit": "pt",
                "ptScale": 1000,
                "matches": matches,
            }
        matches = await asyncio.to_thread(store.list_recent_matches, limit=limit, mode=mode)
        return {
            "mode": mode,
            "ratingSystem": RATING_SYSTEM_NAME,
            "ptUnit": "pt",
            "ptScale": 1000,
            "matches": matches,
        }

    @app.get("/api/matches/{match_id}/detail")
    async def get_match_detail(match_id: str, request: Request) -> dict[str, Any]:
        _check_analytics_limit(request)
        detail = await asyncio.to_thread(store.get_match_detail, match_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"match {match_id!r} not found")
        return detail

    @app.get("/api/matches/{match_id}/bkr")
    async def download_match_bkr(match_id: str, request: Request) -> Response:
        public_limiter.check("match_bkr", _rate_limit_ip(request, cfg), limit=120, window_sec=60.0)
        try:
            raw = await asyncio.to_thread(store.get_match_bkr_bytes, match_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"corrupt replay payload: {exc}") from exc
        if not raw:
            raise HTTPException(status_code=404, detail="replay not found")
        safe_stem = _sanitize_download_stem(match_id)
        return Response(
            content=raw,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{safe_stem}.bkr"'},
        )

    @app.get("/api/matches/{match_id}/mjai", response_class=PlainTextResponse)
    async def download_match_mjai(match_id: str, request: Request) -> PlainTextResponse:
        public_limiter.check("match_mjai", _rate_limit_ip(request, cfg), limit=60, window_sec=60.0)
        try:
            raw = await asyncio.to_thread(store.get_match_bkr_bytes, match_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"corrupt replay payload: {exc}") from exc
        if not raw:
            raise HTTPException(status_code=404, detail="replay not found")
        try:
            jsonl = await asyncio.to_thread(lambda: BkrReplay(raw).to_mjai_jsonl())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"corrupt replay payload: {exc}") from exc
        return PlainTextResponse(content=jsonl, media_type="application/x-ndjson")

    async def _handle_bot_ws(
        ws: WebSocket,
        wire_mode: str,
        auto_queue: bool,
        mode: str | None,
    ) -> None:
        rl_ip = _rate_limit_ip(ws, cfg)
        try:
            auth_limiter.check("ws_bot", rl_ip, limit=120, window_sec=60.0)
        except HTTPException:
            await ws.close(code=1013, reason="too many connections")
            return
        if "token" in ws.query_params:
            await ws.close(
                code=4401,
                reason="query token not allowed; use Authorization header or Sec-WebSocket-Protocol",
            )
            return
        key, chosen_subprotocol = _extract_ws_token(ws)
        pre_auth_seq = coordinator._conn_gen_seq
        prof = await asyncio.to_thread(store.authenticate_bot, key, mode=mode, create_rating_row=False)
        if prof is None:
            await ws.close(code=4401, reason="invalid api key")
            return
        if prof.is_disabled:
            await ws.close(code=4403, reason="bot is disabled")
            return

        if mode is not None:
            arena_mode = normalize_mode(mode, default=cfg.mode)
        elif prof.mode_hint in VALID_ARENA_MODES:
            arena_mode = prof.mode_hint
        else:
            arena_mode = cfg.mode
        if not is_bot_allowed_in_mode(prof, arena_mode):
            await ws.close(code=4403, reason=f"bot is registered for {prof.mode_hint} mode only")
            return
        key_hash = hash_api_key(key)
        prof = await asyncio.to_thread(
            store.touch_bot_mode,
            prof.bot_id,
            arena_mode,
            expected_api_key_hash=key_hash,
        )
        if prof is None:
            await ws.close(code=4401, reason="invalid api key")
            return
        if prof.is_disabled:
            await ws.close(code=4403, reason="bot is disabled")
            return

        if chosen_subprotocol is not None:
            await ws.accept(subprotocol=chosen_subprotocol)
        else:
            await ws.accept()
        for _ in range(8):
            if coordinator._conn_gen.get(prof.bot_id, 0) > pre_auth_seq:
                latest = await asyncio.to_thread(
                    store.authenticate_bot, key, mode=arena_mode, create_rating_row=False
                )
                if latest is None or latest.bot_id != prof.bot_id:
                    await ws.close(code=4401, reason="api key rotated")
                elif latest.is_disabled:
                    await ws.close(code=4403, reason="bot is disabled")
                else:
                    await ws.close(code=4409, reason="replaced by newer connection")
                return
            pause_gen_before = coordinator._pause_gen.get(prof.bot_id, 0)
            refreshed = await asyncio.to_thread(store.get_bot, prof.bot_id, mode=arena_mode)
            if refreshed is None:
                await ws.close(code=4401, reason="invalid api key")
                return
            if coordinator._conn_gen.get(prof.bot_id, 0) > pre_auth_seq:
                continue
            if refreshed.is_disabled:
                await ws.close(code=4403, reason="bot is disabled")
                return
            prof = refreshed
            if coordinator._pause_gen.get(prof.bot_id, 0) == pause_gen_before:
                break
        else:
            if coordinator._conn_gen.get(prof.bot_id, 0) > pre_auth_seq:
                latest = await asyncio.to_thread(
                    store.authenticate_bot, key, mode=arena_mode, create_rating_row=False
                )
                if latest is None or latest.bot_id != prof.bot_id:
                    await ws.close(code=4401, reason="api key rotated")
                elif latest.is_disabled:
                    await ws.close(code=4403, reason="bot is disabled")
                else:
                    await ws.close(code=4409, reason="replaced by newer connection")
                return
        conn = RemoteBotConnection(
            profile=prof,
            wire_mode=wire_mode,
            ws=ws,
            mode=arena_mode,
            auto_queue=auto_queue,
        )
        await coordinator.attach_connection(conn)
        if conn.closed or coordinator.connections.get(prof.bot_id) is not conn:
            return
        if wire_mode == "json":
            try:
                await conn.send_json(
                    {
                        "type": "welcome",
                        "mode": conn.mode,
                        "rulePreset": cfg.rule_for_mode(conn.mode),
                        "bot": prof.to_dict(),
                        "queued": coordinator.is_queued(prof.bot_id, conn.mode),
                        "reconnectedMatchId": conn.active_match_id,
                    },
                    timeout=cfg.send_timeout_sec,
                )
            except Exception:
                coordinator.detach_connection(conn)
                return

        try:
            while not conn.closed and coordinator.connections.get(prof.bot_id) is conn:
                msg = await ws.receive()
                if conn.closed or coordinator.connections.get(prof.bot_id) is not conn:
                    break
                msg_type = msg.get("type")
                if msg_type == "websocket.disconnect":
                    break
                if _ws_message_size_bytes(msg) > cfg.ws_max_size:
                    try:
                        await ws.close(code=1009, reason="message too big")
                    except Exception:
                        pass
                    break
                if msg.get("bytes") is not None:
                    raw_b: bytes = msg["bytes"]
                    conn.deliver_reply(raw_b)
                elif msg.get("text") is not None:
                    txt: str = msg["text"]
                    # Check lightweight control commands first (`ping` / `enqueue` / `leave_queue`)
                    if txt.startswith("{"):
                        try:
                            parsed = json.loads(txt)
                        except Exception:
                            parsed = None
                        if isinstance(parsed, dict):
                            m_kind = parsed.get("type")
                            if m_kind == "ping":
                                await conn.send_json({"type": "pong"}, timeout=cfg.send_timeout_sec)
                                continue
                            if m_kind == "enqueue":
                                if conn.profile.is_disabled:
                                    conn.auto_queue = False
                                    await conn.send_json(
                                        {"type": "enqueued", "queued": False, "mode": conn.mode, "error": "bot is disabled"},
                                        timeout=cfg.send_timeout_sec,
                                    )
                                    continue
                                if conn.profile.is_paused:
                                    await conn.send_json(
                                        {"type": "enqueued", "queued": False, "mode": conn.mode, "error": "bot is paused"},
                                        timeout=cfg.send_timeout_sec,
                                    )
                                    continue
                                req_mode = parsed.get("mode")
                                target_mode = req_mode if req_mode in VALID_ARENA_MODES else conn.mode
                                if not is_bot_allowed_in_mode(prof, target_mode):
                                    await conn.send_json(
                                        {
                                            "type": "enqueued",
                                            "queued": False,
                                            "mode": conn.mode,
                                            "error": f"bot is registered for {prof.mode_hint} mode only",
                                        },
                                        timeout=cfg.send_timeout_sec,
                                    )
                                    continue
                                conn.auto_queue = True
                                ok = coordinator.enqueue_bot(prof.bot_id, mode=target_mode)
                                await conn.send_json(
                                    {"type": "enqueued", "queued": ok, "mode": conn.mode},
                                    timeout=cfg.send_timeout_sec,
                                )
                                continue
                            if m_kind == "stop_auto_queue":
                                conn.auto_queue = False
                                await conn.send_json(
                                    {"type": "auto_queue_stopped"},
                                    timeout=cfg.send_timeout_sec,
                                )
                                continue
                            if m_kind == "leave_queue":
                                conn.auto_queue = False
                                coordinator.leave_queue(prof.bot_id)
                                await conn.send_json(
                                    {"type": "left_queue"},
                                    timeout=cfg.send_timeout_sec,
                                )
                                continue
                    conn.deliver_reply(txt)
        except (WebSocketDisconnect, asyncio.TimeoutError, RuntimeError):
            pass
        finally:
            coordinator.detach_connection(conn, close_ws=False)

    @app.websocket("/ws/bap1")
    async def ws_bap1_endpoint(
        ws: WebSocket,
        auto_queue: bool = Query(default=True),
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
    ) -> None:
        await _handle_bot_ws(ws, "bap1", auto_queue, mode)

    @app.websocket("/ws/mjai")
    async def ws_mjai_endpoint(
        ws: WebSocket,
        auto_queue: bool = Query(default=True),
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
    ) -> None:
        await _handle_bot_ws(ws, "mjai", auto_queue, mode)

    @app.websocket("/ws/play")
    async def ws_play_endpoint(
        ws: WebSocket,
        wire: str = Query(default="json", pattern="^(bap1|json|mjai)$"),
        auto_queue: bool = Query(default=True),
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
    ) -> None:
        await _handle_bot_ws(ws, wire, auto_queue, mode)

    @app.websocket("/ws/spectate")
    async def ws_spectate_global(
        ws: WebSocket,
        mode: str | None = Query(default=None, pattern="^(yonma|sanma)$"),
    ) -> None:
        rl_ip = _rate_limit_ip(ws, cfg)
        try:
            public_limiter.check("ws_spectate", rl_ip, limit=120, window_sec=60.0)
        except HTTPException:
            await ws.close(code=1013, reason="too many spectator connections")
            return
        if len(coordinator.spectators_global) >= cfg.max_spectators_global:
            await ws.close(code=1013, reason="spectator capacity reached")
            return
        if not coordinator.can_accept_spectator_ip(rl_ip):
            await ws.close(code=1013, reason="per-ip spectator limit reached")
            return
        await ws.accept()
        if len(coordinator.spectators_global) >= cfg.max_spectators_global:
            await ws.close(code=1013, reason="spectator capacity reached")
            return
        if not coordinator.can_accept_spectator_ip(rl_ip):
            await ws.close(code=1013, reason="per-ip spectator limit reached")
            return
        coordinator.register_global_spectator(ws, mode, client_ip=rl_ip)
        spectator_max_bytes = min(cfg.ws_max_size, 4096)
        try:
            rooms = [
                r.spectator_summary(delay_sec=cfg.spectator_delay_sec)
                for r in coordinator.active_rooms.values()
                if mode is None or r.mode == mode
            ]
            coordinator.enqueue_spectator_text(
                ws,
                json.dumps(
                    {
                        "type": "initial_rooms",
                        "mode": mode,
                        "rooms": rooms,
                    },
                    separators=(",", ":"),
                    ensure_ascii=False,
                ),
            )
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if _ws_message_size_bytes(msg) > spectator_max_bytes:
                    try:
                        await ws.close(code=1009, reason="message too big")
                    except Exception:
                        pass
                    break
        except (WebSocketDisconnect, asyncio.TimeoutError, RuntimeError):
            pass
        finally:
            coordinator.unregister_global_spectator(ws)

    @app.websocket("/ws/spectate/{match_id}")
    async def ws_spectate_room(ws: WebSocket, match_id: str) -> None:
        rl_ip = _rate_limit_ip(ws, cfg)
        try:
            public_limiter.check("ws_spectate", rl_ip, limit=120, window_sec=60.0)
        except HTTPException:
            await ws.close(code=1013, reason="too many spectator connections")
            return
        room = coordinator.active_rooms.get(match_id)
        if room is None:
            await ws.close(code=4404, reason="room not found")
            return
        existing_subs = coordinator.spectators_room.get(match_id)
        if existing_subs is not None and len(existing_subs) >= cfg.max_spectators_per_room:
            await ws.close(code=1013, reason="room spectator capacity reached")
            return
        if not coordinator.can_accept_spectator_ip(rl_ip):
            await ws.close(code=1013, reason="per-ip spectator limit reached")
            return
        await ws.accept()
        cur_room = coordinator.active_rooms.get(match_id)
        if cur_room is None:
            await ws.close(code=4404, reason="room not found")
            return
        existing_subs = coordinator.spectators_room.get(match_id)
        if existing_subs is not None and len(existing_subs) >= cfg.max_spectators_per_room:
            await ws.close(code=1013, reason="room spectator capacity reached")
            return
        if not coordinator.can_accept_spectator_ip(rl_ip):
            await ws.close(code=1013, reason="per-ip spectator limit reached")
            return
        subs = coordinator.register_room_spectator(match_id, ws, client_ip=rl_ip)
        spectator_max_bytes = min(cfg.ws_max_size, 4096)
        try:
            coordinator.enqueue_spectator_text(
                ws,
                cur_room.spectator_snapshot_json(delay_sec=cfg.spectator_delay_sec),
            )
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if _ws_message_size_bytes(msg) > spectator_max_bytes:
                    try:
                        await ws.close(code=1009, reason="message too big")
                    except Exception:
                        pass
                    break
        except (WebSocketDisconnect, asyncio.TimeoutError, RuntimeError):
            pass
        finally:
            coordinator.unregister_room_spectator(match_id, ws, subs)

    return app
