"""SQLite WAL Persistence, `.bkr` Replay Archive, and Dual-Arena OpenSkill (Plackett-Luce) Rating Store."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time
from typing import Any, Iterator
import unicodedata

from .mlai_roster import (
    FOUNDATION_CF_MATCH_SUFFIXES,
    OFFICIAL_MLAI_BOTS,
    OFFICIAL_MLAI_BY_ID,
    is_reserved_official_bot_id,
    resolve_official_bot_id,
)
from .oauth import OAUTH_STATE_TTL_MS, OAuthProfile
from .openskill import (
    ANCHOR_PINNED_MU,
    ANCHOR_PINNED_SIGMA,
    KAPPA_DEFAULT,
    MU_DEFAULT,
    SIGMA_DEFAULT,
    OpenSkillRating,
    ordinal as openskill_ordinal,
    rate_ffa,
)
from .style import (
    ALL_STYLE_COLUMNS,
    CAREER_STAT_LOWER_IS_BETTER,
    EXTENDED_STYLE_COLUMNS,
    MIN_STYLE_DISCARDS,
    MIN_STYLE_KYOKUS,
    RANKING_CATEGORIES,
    RANKING_METRICS,
    STYLE_WINDOW_MATCHES,
    BotStyleProfile,
    MatchSeatStyleStats,
    StyleAxisScale,
    attach_luck_deviation_scores,
    classify_bot_style,
    compute_flat_ranking_metrics,
    compute_style_axis_scale,
    extract_match_analytics_from_bkr,
    extract_match_style_stats_from_bkr,
    style_quadrant_schema,
    summarize_career_stats,
    summarize_matchup_metrics,
    wilson_ci95,
)


def _style_agg_select_sql(alias: str = "") -> str:
    pfx = f"{alias}." if alias else ""
    parts: list[str] = []
    for col in ALL_STYLE_COLUMNS:
        fn = "MAX" if col == "max_win_pts" else "SUM"
        parts.append(f"COALESCE({fn}({pfx}{col}), 0) AS {col}")
    return ",\n                    ".join(parts)


def _cf_single_bot_sql(bot_col: str, match_col: str) -> str:
    """Allow normal matches for any bot, and each foundation bot's OWN counterfactual
    matches only for that foundation bot (isolating pros and distinct foundations).
    """
    not_cf = " AND ".join(
        f"{match_col} NOT LIKE '%{suf}%'" for _bid, suf in FOUNDATION_CF_MATCH_SUFFIXES
    )
    own_cf = " OR ".join(
        f"({bot_col} = '{bid}' AND {match_col} LIKE '%{suf}%')"
        for bid, suf in FOUNDATION_CF_MATCH_SUFFIXES
    )
    return f"(({not_cf}) OR {own_cf})"


def _cf_pair_bots_sql(bot_a_expr: str, bot_b_expr: str, match_col: str) -> str:
    """For pairwise H2H / direct Ron queries, allow normal matches for any pair and
    allow foundation F's counterfactual matches only when F is one of the two bots.
    """
    not_cf = " AND ".join(
        f"{match_col} NOT LIKE '%{suf}%'" for _bid, suf in FOUNDATION_CF_MATCH_SUFFIXES
    )
    own_cf = " OR ".join(
        f"(({bot_a_expr} = '{bid}' OR {bot_b_expr} = '{bid}') AND {match_col} LIKE '%{suf}%')"
        for bid, suf in FOUNDATION_CF_MATCH_SUFFIXES
    )
    return f"(({not_cf}) OR {own_cf})"


def _cf_pair_filter_for_ids(self_id: str, opp_id: str, match_col: str) -> str:
    """Return an AND-prefixed SQL filter excluding counterfactual match families
    whose owning foundation bot is neither `self_id` nor `opp_id`.
    """
    excluded = [
        f"{match_col} NOT LIKE '%{suf}%'"
        for bid, suf in FOUNDATION_CF_MATCH_SUFFIXES
        if self_id != bid and opp_id != bid
    ]
    return (" AND " + " AND ".join(excluded)) if excluded else ""


def _style_stats_from_row(row: sqlite3.Row) -> MatchSeatStyleStats:
    return MatchSeatStyleStats(**{col: int(row[col] or 0) for col in ALL_STYLE_COLUMNS})

logger = logging.getLogger(__name__)
_UNSET: Any = object()


PT_SCALE = 1000.0  # 1,000 raw Mahjong score points == 1.0 leaderboard pt
SESSION_TTL_MS = 30 * 24 * 60 * 60 * 1000  # 30 days
VALID_ARENA_MODES: tuple[str, str] = ("yonma", "sanma")
RATING_SYSTEM_NAME = "openskill-plackett-luce"
_USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,31}$")
MAX_DISPLAY_NAME_LEN = 32
MAX_BOT_DESCRIPTION_LEN = 100


def normalize_display_name(raw: str) -> str:
    """Validate and collapse whitespace in a user-chosen public nickname (1–32 chars, Unicode allowed)."""
    cleaned = re.sub(r"\s+", " ", str(raw or "").strip())
    if not cleaned:
        raise ValueError("display name cannot be empty")
    if len(cleaned) > MAX_DISPLAY_NAME_LEN:
        raise ValueError(f"display name must be at most {MAX_DISPLAY_NAME_LEN} characters")
    if any(unicodedata.category(ch) in ("Cc", "Cf", "Cs") for ch in cleaned):
        raise ValueError("display name contains disallowed control characters")
    return cleaned


def normalize_bot_name(raw: str) -> str:
    """Validate a challenger bot's unique public name (2–48 chars, no control characters)."""
    cleaned = re.sub(r"\s+", " ", str(raw or "").strip())
    if not (2 <= len(cleaned) <= 48):
        raise ValueError("bot name must be between 2 and 48 characters")
    if any(unicodedata.category(ch) in ("Cc", "Cf", "Cs") for ch in cleaned):
        raise ValueError("bot name contains disallowed control characters")
    if is_reserved_official_bot_id(cleaned):
        raise ValueError(f"bot name {cleaned!r} uses a reserved official bot identifier")
    return cleaned


def normalize_bot_description(raw: str) -> str:
    """Validate an optional public introduction shown on the bot detail page (0–100 chars)."""
    text = str(raw or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) > MAX_BOT_DESCRIPTION_LEN:
        raise ValueError(f"bot description must be at most {MAX_BOT_DESCRIPTION_LEN} characters")
    if any(ch != "\n" and unicodedata.category(ch) in ("Cc", "Cf", "Cs") for ch in text):
        raise ValueError("bot description contains disallowed control characters")
    return text


_PUBLIC_OWNER_USERNAME_SQL = """
    CASE
        WHEN u.is_anonymous = 1 THEN NULL
        WHEN u.password_hash = '!oauth-only' AND EXISTS (
            SELECT 1 FROM user_identities ui
            WHERE ui.user_id = u.user_id AND ui.provider = 'google'
        ) THEN NULL
        ELSE u.username
    END AS owner_username,
    COALESCE(u.is_anonymous, 0) AS owner_is_anonymous
""".strip()


def _now_ms() -> int:
    return int(time.time() * 1000)


def normalize_mode(mode: str | None, default: str = "yonma") -> str:
    m = (mode or default).strip().lower()
    if m not in VALID_ARENA_MODES:
        raise ValueError(f"unsupported arena mode {mode!r}; expected 'yonma' or 'sanma'")
    return m


def is_bot_allowed_in_mode(prof: BotProfile, arena_mode: str) -> bool:
    """Return True when ``prof`` is authorized to connect, queue, or play in ``arena_mode``."""
    if prof.is_official or prof.is_anchor:
        return True
    if prof.mode_hint in VALID_ARENA_MODES:
        return arena_mode == prof.mode_hint
    return True


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(f"bakkai.arena.key.v1:{api_key}".encode("utf-8")).hexdigest()


def hash_session_token(session_token: str) -> str:
    return hashlib.sha256(f"bakkai.arena.session.v1:{session_token}".encode("utf-8")).hexdigest()


def hash_oauth_state(state: str) -> str:
    return hashlib.sha256(f"bakkai.arena.oauth_state.v1:{state}".encode("utf-8")).hexdigest()


def _sanitize_oauth_username(raw: str, provider: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", (raw or "").strip())
    cleaned = re.sub(r"^[^A-Za-z0-9]+", "", cleaned)
    cleaned = cleaned[:26]
    if len(cleaned) >= 3 and _USERNAME_RE.match(cleaned):
        return cleaned
    return f"{provider}_{secrets.token_hex(4)}"


_SCRYPT_N = 32768
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_MAXMEM = 128 * 1024 * 1024
_SCRYPT_HARD_MEM_CAP = 256 * 1024 * 1024
_DUMMY_PASSWORD_SALT = b"bakkai-dummy-slt"
_SCRYPT_SEMAPHORE = threading.BoundedSemaphore(4)


def _run_dummy_scrypt(password: str) -> None:
    with _SCRYPT_SEMAPHORE:
        hashlib.scrypt(
            password.encode("utf-8"),
            salt=_DUMMY_PASSWORD_SALT,
            n=_SCRYPT_N,
            r=_SCRYPT_R,
            p=_SCRYPT_P,
            maxmem=_SCRYPT_MAXMEM,
            dklen=32,
        )


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    with _SCRYPT_SEMAPHORE:
        dk = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=_SCRYPT_N,
            r=_SCRYPT_R,
            p=_SCRYPT_P,
            maxmem=_SCRYPT_MAXMEM,
            dklen=32,
        )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    parts = stored_hash.split("$")
    try:
        if len(parts) == 3 and parts[0] == "scrypt":
            n, r, p = 16384, 8, 1
            salt_hex, dk_hex = parts[1], parts[2]
        elif len(parts) == 6 and parts[0] == "scrypt":
            n = int(parts[1])
            r = int(parts[2])
            p = int(parts[3])
            if (
                not (1024 <= n <= (1 << 20))
                or (n & (n - 1)) != 0
                or not (1 <= r <= 32)
                or not (1 <= p <= 16)
                or 128 * n * r > _SCRYPT_HARD_MEM_CAP
            ):
                raise ValueError("unsupported scrypt parameters")
            salt_hex, dk_hex = parts[4], parts[5]
        else:
            raise ValueError("invalid stored password hash format")
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
        if not salt or not expected:
            raise ValueError("empty salt or digest")
    except ValueError:
        _run_dummy_scrypt(password)
        return False
    req_maxmem = max(_SCRYPT_MAXMEM, 128 * r * (n + p + 16))
    with _SCRYPT_SEMAPHORE:
        dk = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            maxmem=req_maxmem,
            dklen=len(expected),
        )
    return hmac.compare_digest(dk, expected)


@dataclass(frozen=True)
class UserAccount:
    user_id: str
    username: str
    created_at_ms: int
    last_login_ms: int
    has_password: bool = True
    display_name: str = ""
    is_anonymous: bool = False
    is_admin: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "userId": self.user_id,
            "username": self.username,
            "displayName": self.display_name,
            "isAnonymous": self.is_anonymous,
            "isAdmin": self.is_admin,
            "createdAtMs": self.created_at_ms,
            "lastLoginMs": self.last_login_ms,
            "hasPassword": self.has_password,
        }


@dataclass(frozen=True)
class BotProfile:
    bot_id: str
    name: str
    is_anchor: bool
    pinned_rating: bool
    protocol_hint: str
    mode: str
    mode_hint: str
    mu: float
    sigma: float
    games_played: int
    total_pt: float
    mean_pt: float
    ci95_pt: float
    avg_rank: float
    rank_counts: tuple[int, int, int, int]
    timeouts: int
    created_at_ms: int
    last_seen_ms: int
    owner_user_id: str | None = None
    owner_username: str | None = None
    owner_is_anonymous: bool = False
    description: str = ""
    is_official: bool = False
    is_ml_model: bool = False
    is_foundation: bool = False
    model_id: str | None = None
    names: dict[str, str] | None = None
    is_disabled: bool = False
    is_paused: bool = False

    @property
    def ordinal(self) -> float:
        return openskill_ordinal(self.mu, self.sigma)

    @property
    def rating(self) -> float:
        """Conservative OpenSkill skill rating ``mu - 3 * sigma``."""
        return self.ordinal

    @property
    def rating_rd(self) -> float:
        """OpenSkill skill uncertainty ``sigma``."""
        return self.sigma

    def to_dict(self, *, include_private_owner: bool = False) -> dict[str, Any]:
        g = max(1, self.games_played)
        ord_val = self.ordinal
        hide_owner = self.owner_is_anonymous and not include_private_owner
        out: dict[str, Any] = {
            "botId": self.bot_id,
            "name": self.name,
            "description": self.description,
            "isAnchor": self.is_anchor,
            "isOfficial": self.is_official or self.is_anchor,
            "isMlModel": self.is_ml_model,
            "isFoundation": self.is_foundation,
            "isDisabled": self.is_disabled,
            "isPaused": self.is_paused,
            "pinnedRating": self.pinned_rating,
            "protocolHint": self.protocol_hint,
            "mode": self.mode,
            "modeHint": self.mode_hint,
            "ownerUserId": None if hide_owner else self.owner_user_id,
            "ownerUsername": None if hide_owner else self.owner_username,
            "ratingSystem": RATING_SYSTEM_NAME,
            "mu": round(self.mu, 2),
            "sigma": round(self.sigma, 2),
            "ordinal": round(ord_val, 2),
            "rating": round(ord_val, 2),
            "displayRating": round(1500.0 + 20.0 * ord_val),
            "ratingRd": round(self.sigma, 2),
            "games": self.games_played,
            "ranked": self.games_played > 0,
            "ptUnit": "pt",
            "ptScale": int(PT_SCALE),
            "totalPt": round(self.total_pt / PT_SCALE, 1),
            "meanPt": round(self.mean_pt / PT_SCALE, 2),
            "ci95Pt": round(self.ci95_pt / PT_SCALE, 2),
            "totalRawPoints": round(self.total_pt, 1),
            "meanRawPoints": round(self.mean_pt, 2),
            "ci95RawPoints": round(self.ci95_pt, 2),
            "avgRank": round(self.avg_rank, 3) if self.games_played > 0 else 0.0,
            "rankCounts": list(self.rank_counts),
            "top1Rate": round(self.rank_counts[0] / g, 4) if self.games_played > 0 else 0.0,
            "fourthRate": round(self.rank_counts[3] / g, 4) if self.games_played > 0 else 0.0,
            "lastPlaceRate": round(
                (self.rank_counts[2] if self.mode == "sanma" else self.rank_counts[3]) / g, 4
            )
            if self.games_played > 0
            else 0.0,
            "timeouts": self.timeouts,
            "createdAtMs": self.created_at_ms,
            "lastSeenMs": self.last_seen_ms,
        }
        if self.model_id:
            out["modelId"] = self.model_id
        if self.names:
            out["names"] = dict(self.names)
        return out


BUILTIN_ANCHORS: tuple[tuple[str, str, float, float, bool], ...] = (
    # (bot_id, display_name, initial_mu, initial_sigma, pinned_rating)
    ("anchor-fast-shanten", "Anchor-FastShanten", ANCHOR_PINNED_MU, ANCHOR_PINNED_SIGMA, False),
    ("anchor-shanten-dama", "Anchor-ShantenDama", 23.0, 4.0, False),
    ("anchor-tsumogiri", "Anchor-Tsumogiri", 18.0, 4.0, False),
)


class ArenaStore:
    """Thread-safe SQLite WAL database + `.bkr` binary replay directory manager
    with independent Yonma (4P) and Sanma (3P) OpenSkill Plackett-Luce ratings.
    """

    def __init__(
        self,
        data_dir: str | Path,
        *,
        replay_retention_days: int | None = None,
        replay_max_total_bytes: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.replays_dir = self.data_dir / "replays"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.replays_dir.mkdir(parents=True, exist_ok=True)
        self.replay_retention_days: int | None = (
            int(replay_retention_days)
            if replay_retention_days is not None and int(replay_retention_days) > 0
            else None
        )
        self.replay_max_total_bytes: int | None = (
            int(replay_max_total_bytes)
            if replay_max_total_bytes is not None and int(replay_max_total_bytes) > 0
            else None
        )
        self.db_path = self.data_dir / "arena.db"
        self._lock = threading.RLock()
        self._prune_lock = threading.Lock()
        self._write_gen = 0
        self._analytics_gen = 0
        self._reader_lock = threading.Lock()
        self._reader_cond = threading.Condition(self._reader_lock)
        self._reader_idle: list[sqlite3.Connection] = []
        self._reader_in_use: int = 0
        self._reader_pool_max: int = 8
        self._closed: bool = False
        self._cache_lock = threading.Lock()
        self._analytics_cache: dict[tuple[Any, ...], tuple[int, float, Any]] = {}
        self._analytics_cache_max = 128
        self._analytics_cache_ttl_sec = 5.0
        self._staged_bkr_local = threading.local()
        self._tls = threading.local()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._ensure_builtin_anchors()
        self._ensure_official_mlai_bots()

    def _resolve_replay_path(self, rel_path: str) -> Path:
        """Resolve ``rel_path`` and verify it stays strictly within ``self.replays_dir``."""
        if not rel_path or "\x00" in rel_path:
            raise ValueError(f"invalid replay path: {rel_path!r}")
        root = self.replays_dir.resolve()
        candidate = (self.data_dir / rel_path).resolve()
        if candidate == root or not candidate.is_relative_to(root):
            raise ValueError(f"replay path escapes replays directory: {rel_path!r}")
        return candidate

    def _cache_version(self) -> int:
        return self._analytics_gen

    def _snapshot_ver_for_conn(self, conn: sqlite3.Connection | None) -> int | None:
        if conn is None:
            return None
        if getattr(self._tls, "snapshot_conn", None) is conn:
            val = getattr(self._tls, "snapshot_ver", None)
            if isinstance(val, int):
                return val
        return None

    def _cache_get(self, key: tuple[Any, ...], *, ver: int | None = None) -> tuple[bool, Any]:
        target_ver = self._cache_version() if ver is None else ver
        now = time.monotonic()
        with self._cache_lock:
            entry = self._analytics_cache.get(key)
            if entry is not None:
                e_ver, e_ts, e_val = entry
                if e_ver == target_ver and (now - e_ts) <= self._analytics_cache_ttl_sec:
                    return True, e_val
                if e_ver < target_ver or (now - e_ts) > self._analytics_cache_ttl_sec:
                    self._analytics_cache.pop(key, None)
        return False, None

    def _cache_set(self, key: tuple[Any, ...], ver: int, value: Any) -> None:
        if self._analytics_gen != ver:
            return
        now = time.monotonic()
        with self._cache_lock:
            if self._analytics_gen != ver:
                return
            existing = self._analytics_cache.get(key)
            if existing is not None and existing[0] > ver:
                return
            if len(self._analytics_cache) >= self._analytics_cache_max and key not in self._analytics_cache:
                oldest = next(iter(self._analytics_cache))
                self._analytics_cache.pop(oldest, None)
            self._analytics_cache[key] = (ver, now, value)

    @contextmanager
    def _read_conn(self) -> Iterator[sqlite3.Connection]:
        """Yield a pooled read-only SQLite WAL connection without holding ``self._lock``."""
        if str(self.db_path) == ":memory:":
            with self._lock:
                yield self._conn
            return
        with self._reader_cond:
            if self._closed:
                raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
            conn = self._reader_idle.pop() if self._reader_idle else None
            self._reader_in_use += 1
        if conn is None:
            try:
                uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
                new_conn = sqlite3.connect(
                    uri,
                    uri=True,
                    timeout=5.0,
                    isolation_level=None,
                    check_same_thread=False,
                )
                try:
                    new_conn.row_factory = sqlite3.Row
                    new_conn.execute("PRAGMA busy_timeout=5000;")
                    new_conn.execute("PRAGMA query_only=ON;")
                    new_conn.execute("PRAGMA temp_store=MEMORY;")
                    new_conn.execute("PRAGMA cache_size=-65536;")
                except BaseException:
                    new_conn.close()
                    raise
                conn = new_conn
            except BaseException:
                with self._reader_cond:
                    self._reader_in_use -= 1
                    self._reader_cond.notify_all()
                raise
        try:
            yield conn
        finally:
            need_close = False
            in_tx = False
            try:
                in_tx = bool(conn.in_transaction)
            except sqlite3.Error:
                in_tx = True
            with self._reader_cond:
                if self._closed or in_tx or len(self._reader_idle) >= self._reader_pool_max:
                    need_close = True
                else:
                    self._reader_idle.append(conn)
                    self._reader_in_use -= 1
                    self._reader_cond.notify_all()
            if need_close:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
                finally:
                    with self._reader_cond:
                        self._reader_in_use -= 1
                        self._reader_cond.notify_all()

    @contextmanager
    def _read_snapshot(self) -> Iterator[sqlite3.Connection]:
        """Yield a pooled read-only connection inside a point-in-time deferred WAL snapshot."""
        with self._read_conn() as conn:
            prev_ver = getattr(self._tls, "snapshot_ver", None)
            prev_conn = getattr(self._tls, "snapshot_conn", None)
            if str(self.db_path) == ":memory:":
                self._tls.snapshot_ver = self._analytics_gen
                self._tls.snapshot_conn = conn
                try:
                    yield conn
                finally:
                    self._tls.snapshot_ver = prev_ver
                    self._tls.snapshot_conn = prev_conn
                return
            snap_ver = self._analytics_gen
            conn.execute("BEGIN DEFERRED")
            self._tls.snapshot_ver = snap_ver
            self._tls.snapshot_conn = conn
            try:
                yield conn
            finally:
                self._tls.snapshot_ver = prev_ver
                self._tls.snapshot_conn = prev_conn
                if conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass

    def close(self) -> None:
        with self._reader_cond:
            self._closed = True
            readers = self._reader_idle[:]
            self._reader_idle.clear()
            while self._reader_in_use > 0:
                self._reader_cond.wait()
            if self._reader_idle:
                readers.extend(self._reader_idle)
                self._reader_idle.clear()
        for rconn in readers:
            try:
                rconn.close()
            except sqlite3.Error:
                pass
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA temp_store=MEMORY;")
            self._conn.execute("PRAGMA cache_size=-65536;")
            self._conn.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    username_lower TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    display_name TEXT NOT NULL DEFAULT '',
                    created_at_ms INTEGER NOT NULL,
                    last_login_ms INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_sessions (
                    session_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL,
                    expires_at_ms INTEGER NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS user_identities (
                    provider TEXT NOT NULL,
                    provider_user_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    provider_username TEXT NOT NULL DEFAULT '',
                    display_name TEXT NOT NULL DEFAULT '',
                    email TEXT NOT NULL DEFAULT '',
                    avatar_url TEXT NOT NULL DEFAULT '',
                    created_at_ms INTEGER NOT NULL,
                    updated_at_ms INTEGER NOT NULL,
                    PRIMARY KEY (provider, provider_user_id),
                    UNIQUE (user_id, provider),
                    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS oauth_states (
                    state_hash TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    code_verifier TEXT NOT NULL,
                    link_user_id TEXT,
                    return_to TEXT NOT NULL DEFAULT '',
                    created_at_ms INTEGER NOT NULL,
                    expires_at_ms INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bots (
                    bot_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    api_key_hash TEXT UNIQUE,
                    owner_user_id TEXT,
                    is_anchor INTEGER NOT NULL DEFAULT 0,
                    is_official INTEGER NOT NULL DEFAULT 0,
                    is_ml_model INTEGER NOT NULL DEFAULT 0,
                    is_foundation INTEGER NOT NULL DEFAULT 0,
                    model_id TEXT,
                    names_json TEXT,
                    pinned_rating INTEGER NOT NULL DEFAULT 0,
                    protocol_hint TEXT NOT NULL DEFAULT 'bap1',
                    mode_hint TEXT NOT NULL DEFAULT 'yonma',
                    description TEXT NOT NULL DEFAULT '',
                    is_disabled INTEGER NOT NULL DEFAULT 0,
                    is_paused INTEGER NOT NULL DEFAULT 0,
                    created_at_ms INTEGER NOT NULL,
                    last_seen_ms INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bot_ratings (
                    bot_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    mu REAL NOT NULL DEFAULT {MU_DEFAULT},
                    sigma REAL NOT NULL DEFAULT {SIGMA_DEFAULT},
                    games_played INTEGER NOT NULL DEFAULT 0,
                    total_pt REAL NOT NULL DEFAULT 0.0,
                    sum_sq_pt REAL NOT NULL DEFAULT 0.0,
                    rank1 INTEGER NOT NULL DEFAULT 0,
                    rank2 INTEGER NOT NULL DEFAULT 0,
                    rank3 INTEGER NOT NULL DEFAULT 0,
                    rank4 INTEGER NOT NULL DEFAULT 0,
                    timeouts INTEGER NOT NULL DEFAULT 0,
                    last_seen_ms INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (bot_id, mode),
                    FOREIGN KEY (bot_id) REFERENCES bots(bot_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS matches (
                    match_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    round_mode TEXT NOT NULL,
                    rule_preset TEXT NOT NULL,
                    seed_hex TEXT NOT NULL,
                    started_at_ms INTEGER NOT NULL,
                    ended_at_ms INTEGER NOT NULL,
                    total_steps INTEGER NOT NULL,
                    bkr_relpath TEXT NOT NULL,
                    bkr_size_bytes INTEGER NOT NULL,
                    bkr_sha256 TEXT NOT NULL DEFAULT '',
                    seats_json TEXT NOT NULL,
                    meta_json TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS bot_match_styles (
                    match_id TEXT NOT NULL,
                    seat INTEGER NOT NULL,
                    bot_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    ended_at_ms INTEGER NOT NULL,
                    kyokus INTEGER NOT NULL DEFAULT 0,
                    discards INTEGER NOT NULL DEFAULT 0,
                    tedashi INTEGER NOT NULL DEFAULT 0,
                    open_hands INTEGER NOT NULL DEFAULT 0,
                    open_melds INTEGER NOT NULL DEFAULT 0,
                    riichi INTEGER NOT NULL DEFAULT 0,
                    facing_riichi INTEGER NOT NULL DEFAULT 0,
                    pushes INTEGER NOT NULL DEFAULT 0,
                    folds INTEGER NOT NULL DEFAULT 0,
                    wins INTEGER NOT NULL DEFAULT 0,
                    win_pts_sum INTEGER NOT NULL DEFAULT 0,
                    deal_ins INTEGER NOT NULL DEFAULT 0,
                    deal_in_pts_sum INTEGER NOT NULL DEFAULT 0,
                    tenpai_kyokus INTEGER NOT NULL DEFAULT 0,
                    mangan_wins INTEGER NOT NULL DEFAULT 0,
                    tsumo_wins INTEGER NOT NULL DEFAULT 0,
                    dama_wins INTEGER NOT NULL DEFAULT 0,
                    riichi_wins INTEGER NOT NULL DEFAULT 0,
                    open_wins INTEGER NOT NULL DEFAULT 0,
                    win_turn_sum INTEGER NOT NULL DEFAULT 0,
                    riichi_turn_sum INTEGER NOT NULL DEFAULT 0,
                    first_riichi INTEGER NOT NULL DEFAULT 0,
                    ryukyoku_kyokus INTEGER NOT NULL DEFAULT 0,
                    ryukyoku_tenpai INTEGER NOT NULL DEFAULT 0,
                    deal_in_after_riichi INTEGER NOT NULL DEFAULT 0,
                    deal_in_while_open INTEGER NOT NULL DEFAULT 0,
                    max_win_pts INTEGER NOT NULL DEFAULT 0,
                    haneman_wins INTEGER NOT NULL DEFAULT 0,
                    yakuman_wins INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (match_id, seat),
                    FOREIGN KEY (match_id) REFERENCES matches(match_id) ON DELETE CASCADE,
                    FOREIGN KEY (bot_id) REFERENCES bots(bot_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS bot_match_pair_events (
                    match_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    ended_at_ms INTEGER NOT NULL,
                    loser_bot_id TEXT NOT NULL,
                    winner_bot_id TEXT NOT NULL,
                    deal_in_count INTEGER NOT NULL DEFAULT 0,
                    deal_in_pts_sum INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (match_id, loser_bot_id, winner_bot_id),
                    FOREIGN KEY (match_id) REFERENCES matches(match_id) ON DELETE CASCADE,
                    FOREIGN KEY (loser_bot_id) REFERENCES bots(bot_id) ON DELETE CASCADE,
                    FOREIGN KEY (winner_bot_id) REFERENCES bots(bot_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS bot_match_participants (
                    match_id TEXT NOT NULL,
                    seat INTEGER NOT NULL,
                    bot_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    ended_at_ms INTEGER NOT NULL,
                    score INTEGER NOT NULL DEFAULT 0,
                    rank INTEGER NOT NULL DEFAULT 0,
                    payoff_pt INTEGER NOT NULL DEFAULT 0,
                    ordinal_after REAL,
                    ordinal_delta REAL,
                    timeouts INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (match_id, seat),
                    FOREIGN KEY (match_id) REFERENCES matches(match_id) ON DELETE CASCADE,
                    FOREIGN KEY (bot_id) REFERENCES bots(bot_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_matches_ended ON matches(ended_at_ms DESC);
                CREATE INDEX IF NOT EXISTS idx_matches_mode_ended ON matches(mode, ended_at_ms DESC);
                DROP INDEX IF EXISTS idx_matches_bkr_active;
                CREATE INDEX IF NOT EXISTS idx_matches_bkr_active_bytes
                    ON matches(ended_at_ms ASC, bkr_size_bytes) WHERE bkr_relpath != '';
                CREATE INDEX IF NOT EXISTS idx_bot_match_styles_lookup
                    ON bot_match_styles(bot_id, mode, ended_at_ms DESC, match_id DESC);
                CREATE INDEX IF NOT EXISTS idx_bot_match_styles_mode_bot_ended
                    ON bot_match_styles(mode, bot_id, ended_at_ms DESC, match_id DESC);
                CREATE INDEX IF NOT EXISTS idx_bot_match_styles_mode_ended
                    ON bot_match_styles(mode, ended_at_ms);
                CREATE INDEX IF NOT EXISTS idx_bot_match_participants_lookup
                    ON bot_match_participants(bot_id, mode, ended_at_ms DESC, match_id DESC);
                CREATE INDEX IF NOT EXISTS idx_bot_match_participants_mode_ended
                    ON bot_match_participants(mode, ended_at_ms);
                CREATE INDEX IF NOT EXISTS idx_bot_match_participants_match
                    ON bot_match_participants(mode, match_id, bot_id);
                CREATE INDEX IF NOT EXISTS idx_bot_match_participants_seat
                    ON bot_match_participants(bot_id, mode, seat);
                CREATE INDEX IF NOT EXISTS idx_bot_match_pair_fwd
                    ON bot_match_pair_events(mode, loser_bot_id, winner_bot_id);
                CREATE INDEX IF NOT EXISTS idx_bot_match_pair_rev
                    ON bot_match_pair_events(mode, winner_bot_id, loser_bot_id);
                CREATE INDEX IF NOT EXISTS idx_bot_ratings_mode ON bot_ratings(mode);
                CREATE INDEX IF NOT EXISTS idx_user_sessions_user ON user_sessions(user_id);
                CREATE INDEX IF NOT EXISTS idx_user_sessions_exp ON user_sessions(expires_at_ms);
                CREATE INDEX IF NOT EXISTS idx_user_identities_user ON user_identities(user_id);
                CREATE INDEX IF NOT EXISTS idx_oauth_states_exp ON oauth_states(expires_at_ms);
                """
            )
            user_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(users)").fetchall()
            }
            if "display_name" not in user_cols:
                self._conn.execute("ALTER TABLE users ADD COLUMN display_name TEXT NOT NULL DEFAULT ''")
            if "is_anonymous" not in user_cols:
                self._conn.execute("ALTER TABLE users ADD COLUMN is_anonymous INTEGER NOT NULL DEFAULT 0")
            if "is_admin" not in user_cols:
                self._conn.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER NOT NULL DEFAULT 0")

            bot_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(bots)").fetchall()
            }
            if "description" not in bot_cols:
                self._conn.execute("ALTER TABLE bots ADD COLUMN description TEXT NOT NULL DEFAULT ''")
            if "is_disabled" not in bot_cols:
                self._conn.execute("ALTER TABLE bots ADD COLUMN is_disabled INTEGER NOT NULL DEFAULT 0")
            if "is_paused" not in bot_cols:
                self._conn.execute("ALTER TABLE bots ADD COLUMN is_paused INTEGER NOT NULL DEFAULT 0")

            match_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(matches)").fetchall()
            }
            if "bkr_sha256" not in match_cols:
                self._conn.execute("ALTER TABLE matches ADD COLUMN bkr_sha256 TEXT NOT NULL DEFAULT ''")
            if "meta_json" not in match_cols:
                self._conn.execute("ALTER TABLE matches ADD COLUMN meta_json TEXT NOT NULL DEFAULT ''")

            style_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(bot_match_styles)").fetchall()
            }
            for extra_col in EXTENDED_STYLE_COLUMNS:
                if extra_col not in style_cols:
                    self._conn.execute(
                        f"ALTER TABLE bot_match_styles ADD COLUMN {extra_col} INTEGER NOT NULL DEFAULT 0"
                    )

            bot_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(bots)").fetchall()
            }
            if "owner_user_id" not in bot_cols:
                self._conn.execute("ALTER TABLE bots ADD COLUMN owner_user_id TEXT")
            if "mode_hint" not in bot_cols:
                self._conn.execute("ALTER TABLE bots ADD COLUMN mode_hint TEXT NOT NULL DEFAULT 'yonma'")
            if "is_official" not in bot_cols:
                self._conn.execute("ALTER TABLE bots ADD COLUMN is_official INTEGER NOT NULL DEFAULT 0")
            if "is_ml_model" not in bot_cols:
                self._conn.execute("ALTER TABLE bots ADD COLUMN is_ml_model INTEGER NOT NULL DEFAULT 0")
            if "is_foundation" not in bot_cols:
                self._conn.execute("ALTER TABLE bots ADD COLUMN is_foundation INTEGER NOT NULL DEFAULT 0")
            if "model_id" not in bot_cols:
                self._conn.execute("ALTER TABLE bots ADD COLUMN model_id TEXT")
            if "names_json" not in bot_cols:
                self._conn.execute("ALTER TABLE bots ADD COLUMN names_json TEXT")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_bots_owner ON bots(owner_user_id)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_bots_official ON bots(is_official, is_ml_model)")

            oauth_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(oauth_states)").fetchall()
            }
            if "return_to" not in oauth_cols:
                self._conn.execute("ALTER TABLE oauth_states ADD COLUMN return_to TEXT NOT NULL DEFAULT ''")

            self._backfill_match_participants_locked()
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys=ON;")

    def builtin_anchors_disabled(self) -> bool:
        """Return True when built-in anchor bots are disabled via sentinel file or env var."""
        return (self.data_dir / ".no_builtin_anchors").exists() or os.environ.get(
            "ARENA_DISABLE_BUILTIN_ANCHORS", ""
        ).strip().lower() in ("1", "true", "yes", "on")

    def _ensure_builtin_anchors(self) -> None:
        if self.builtin_anchors_disabled():
            return
        now = _now_ms()
        with self._lock, self._conn:
            for bid, name, mu, sigma, pinned in BUILTIN_ANCHORS:
                self._conn.execute(
                    """
                    INSERT INTO bots (
                        bot_id, name, api_key_hash, is_anchor, is_official,
                        is_ml_model, is_foundation, pinned_rating,
                        protocol_hint, mode_hint, created_at_ms, last_seen_ms
                    ) VALUES (?, ?, NULL, 1, 1, 0, 0, ?, 'builtin', 'both', ?, ?)
                    ON CONFLICT(bot_id) DO UPDATE SET
                        is_official = 1,
                        pinned_rating = excluded.pinned_rating
                    """,
                    (bid, name, int(pinned), now, now),
                )
                for arena_mode in VALID_ARENA_MODES:
                    self._conn.execute(
                        """
                        INSERT INTO bot_ratings (
                            bot_id, mode, mu, sigma, last_seen_ms
                        ) VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(bot_id, mode) DO NOTHING
                        """,
                        (bid, arena_mode, float(mu), float(sigma), now),
                    )

    def _migrate_legacy_foundation_id_locked(self) -> None:
        """Migrate any pre-existing official `'foundation'` bot row to canonical `'pro_00'`."""
        legacy = self._conn.execute(
            "SELECT * FROM bots WHERE bot_id = 'foundation'"
        ).fetchone()
        if legacy is None:
            return
        target = self._conn.execute(
            "SELECT bot_id FROM bots WHERE bot_id = 'pro_00'"
        ).fetchone()
        if target is None:
            self._conn.execute(
                "UPDATE bots SET bot_id = 'pro_00', model_id = 'pro_00', is_foundation = 1, is_official = 1, is_ml_model = 1 WHERE bot_id = 'foundation'"
            )
            self._conn.execute(
                "UPDATE OR REPLACE bot_ratings SET bot_id = 'pro_00' WHERE bot_id = 'foundation'"
            )
        else:
            self._conn.execute(
                "DELETE FROM bot_ratings WHERE bot_id = 'foundation' AND mode IN (SELECT mode FROM bot_ratings WHERE bot_id = 'pro_00' AND games_played > 0)"
            )
            self._conn.execute(
                "UPDATE OR REPLACE bot_ratings SET bot_id = 'pro_00' WHERE bot_id = 'foundation'"
            )
            self._conn.execute("DELETE FROM bots WHERE bot_id = 'foundation'")
        self._conn.execute(
            "UPDATE OR IGNORE bot_match_participants SET bot_id = 'pro_00' WHERE bot_id = 'foundation'"
        )
        self._conn.execute("DELETE FROM bot_match_participants WHERE bot_id = 'foundation'")
        self._conn.execute(
            "UPDATE OR IGNORE bot_match_styles SET bot_id = 'pro_00' WHERE bot_id = 'foundation'"
        )
        self._conn.execute("DELETE FROM bot_match_styles WHERE bot_id = 'foundation'")
        self._conn.execute(
            "UPDATE OR IGNORE bot_match_pair_events SET loser_bot_id = 'pro_00' WHERE loser_bot_id = 'foundation'"
        )
        self._conn.execute(
            "UPDATE OR IGNORE bot_match_pair_events SET winner_bot_id = 'pro_00' WHERE winner_bot_id = 'foundation'"
        )
        self._conn.execute(
            "DELETE FROM bot_match_pair_events WHERE loser_bot_id = 'foundation' OR winner_bot_id = 'foundation'"
        )

    def _ensure_official_mlai_bots(self) -> None:
        """Reserve canonical leading official Bot IDs (`pro_00`..`pro_56`)
        for BAKKAI's official MLAI models (`pro_00` is the neutral base foundation model).

        Only the `bots` registry row is seeded up-front; a `bot_ratings` row is
        created when an official MLAI bot plays a match or receives synced stats,
        keeping unplayed retired pros from cluttering fresh leaderboards while
        ensuring `/api/bots/pro_xx` and `/api/bots/official` work immediately.
        """
        now = _now_ms()
        # Deterministic early timestamps keep official MLAI slots ordered cleanly
        # at the front of the registry (`pro_00`, `pro_01`..`pro_56`).
        base_created_ms = max(1, now - 10_000)
        with self._lock:
            has_legacy = (
                self._conn.execute("SELECT 1 FROM bots WHERE bot_id = 'foundation'").fetchone()
                is not None
            )
            if has_legacy:
                self._conn.execute("PRAGMA foreign_keys=OFF;")
                try:
                    with self._conn:
                        self._migrate_legacy_foundation_id_locked()
                    self._write_gen += 1
                    self._analytics_gen += 1
                finally:
                    self._conn.execute("PRAGMA foreign_keys=ON;")
        with self._lock, self._conn:
            for idx, spec in enumerate(OFFICIAL_MLAI_BOTS):
                names_blob = json.dumps(spec.names, ensure_ascii=False, separators=(",", ":"))
                # Guard against an existing non-official bot already using the short name
                conflict = self._conn.execute(
                    "SELECT bot_id FROM bots WHERE name = ? AND bot_id != ?",
                    (spec.name, spec.bot_id),
                ).fetchone()
                stored_name = spec.name if conflict is None else f"{spec.name} ({spec.bot_id})"
                self._conn.execute(
                    """
                    INSERT INTO bots (
                        bot_id, name, api_key_hash, owner_user_id,
                        is_anchor, is_official, is_ml_model, is_foundation,
                        model_id, names_json, pinned_rating,
                        protocol_hint, mode_hint, created_at_ms, last_seen_ms
                    ) VALUES (?, ?, NULL, NULL, 0, 1, 1, ?, ?, ?, 0, 'ml-sim', 'yonma', ?, ?)
                    ON CONFLICT(bot_id) DO UPDATE SET
                        is_official = 1,
                        is_ml_model = 1,
                        is_foundation = excluded.is_foundation,
                        model_id = excluded.model_id,
                        names_json = COALESCE(bots.names_json, excluded.names_json)
                    """,
                    (
                        spec.bot_id,
                        stored_name,
                        int(spec.is_foundation),
                        spec.model_id,
                        names_blob,
                        base_created_ms + idx,
                        now,
                    ),
                )

    @staticmethod
    def _row_to_user(r: sqlite3.Row) -> UserAccount:
        keys = set(r.keys())
        return UserAccount(
            user_id=str(r["user_id"]),
            username=str(r["username"]),
            created_at_ms=int(r["created_at_ms"]),
            last_login_ms=int(r["last_login_ms"]),
            has_password=str(r["password_hash"]).startswith("scrypt$"),
            display_name=str(r["display_name"] or "") if "display_name" in keys else "",
            is_anonymous=bool(r["is_anonymous"]) if "is_anonymous" in keys and r["is_anonymous"] else False,
            is_admin=bool(r["is_admin"]) if "is_admin" in keys and r["is_admin"] else False,
        )

    @staticmethod
    def _row_to_profile(r: sqlite3.Row, *, mode: str = "yonma") -> BotProfile:
        keys = set(r.keys())
        g = int(r["games_played"]) if "games_played" in keys and r["games_played"] is not None else 0
        tot_pt = float(r["total_pt"]) if "total_pt" in keys and r["total_pt"] is not None else 0.0
        sq_pt = float(r["sum_sq_pt"]) if "sum_sq_pt" in keys and r["sum_sq_pt"] is not None else 0.0
        mean_pt = tot_pt / g if g > 0 else 0.0
        if g > 1:
            var = max(0.0, (sq_pt - g * mean_pt * mean_pt) / (g - 1))
            ci95 = 1.96 * math.sqrt(var / g)
        else:
            ci95 = 0.0
        rc = (
            int(r["rank1"]) if "rank1" in keys and r["rank1"] is not None else 0,
            int(r["rank2"]) if "rank2" in keys and r["rank2"] is not None else 0,
            int(r["rank3"]) if "rank3" in keys and r["rank3"] is not None else 0,
            int(r["rank4"]) if "rank4" in keys and r["rank4"] is not None else 0,
        )
        avg_rk = (rc[0] * 1 + rc[1] * 2 + rc[2] * 3 + rc[3] * 4) / g if g > 0 else 0.0
        owner_uid = r["owner_user_id"] if "owner_user_id" in keys else None
        owner_uname = r["owner_username"] if "owner_username" in keys else None
        mu_val = float(r["mu"]) if "mu" in keys and r["mu"] is not None else MU_DEFAULT
        sigma_val = float(r["sigma"]) if "sigma" in keys and r["sigma"] is not None else SIGMA_DEFAULT
        mode_val = str(r["mode"]) if "mode" in keys and r["mode"] is not None else mode
        mode_hint = str(r["mode_hint"]) if "mode_hint" in keys and r["mode_hint"] is not None else "yonma"
        last_seen = (
            int(r["rating_last_seen_ms"])
            if "rating_last_seen_ms" in keys and r["rating_last_seen_ms"]
            else int(r["last_seen_ms"])
        )
        is_anchor = bool(r["is_anchor"])
        is_official = bool(r["is_official"]) if "is_official" in keys and r["is_official"] is not None else is_anchor
        is_ml_model = bool(r["is_ml_model"]) if "is_ml_model" in keys and r["is_ml_model"] is not None else False
        is_foundation = bool(r["is_foundation"]) if "is_foundation" in keys and r["is_foundation"] is not None else False
        model_id_raw = r["model_id"] if "model_id" in keys else None
        names_parsed: dict[str, str] | None = None
        if "names_json" in keys and r["names_json"]:
            try:
                loaded_names = json.loads(str(r["names_json"]))
                if isinstance(loaded_names, dict):
                    names_parsed = {str(k): str(v) for k, v in loaded_names.items() if v}
            except ValueError:
                names_parsed = None
        return BotProfile(
            bot_id=str(r["bot_id"]),
            name=str(r["name"]),
            is_anchor=is_anchor,
            pinned_rating=bool(r["pinned_rating"]),
            protocol_hint=str(r["protocol_hint"]),
            mode=mode_val,
            mode_hint=mode_hint,
            mu=mu_val,
            sigma=sigma_val,
            games_played=g,
            total_pt=tot_pt,
            mean_pt=mean_pt,
            ci95_pt=ci95,
            avg_rank=avg_rk,
            rank_counts=rc,
            timeouts=int(r["timeouts"]) if "timeouts" in keys and r["timeouts"] is not None else 0,
            created_at_ms=int(r["created_at_ms"]),
            last_seen_ms=last_seen,
            owner_user_id=str(owner_uid) if owner_uid is not None else None,
            owner_username=str(owner_uname) if owner_uname is not None else None,
            owner_is_anonymous=bool(r["owner_is_anonymous"]) if "owner_is_anonymous" in keys and r["owner_is_anonymous"] else False,
            description=str(r["description"] or "") if "description" in keys and r["description"] is not None else "",
            is_official=is_official or is_anchor,
            is_ml_model=is_ml_model,
            is_foundation=is_foundation,
            model_id=str(model_id_raw) if model_id_raw else None,
            names=names_parsed,
            is_disabled=bool(r["is_disabled"]) if "is_disabled" in keys and r["is_disabled"] else False,
            is_paused=bool(r["is_paused"]) if "is_paused" in keys and r["is_paused"] else False,
        )

    def _ensure_rating_row_locked(self, bot_id: str, mode: str, now: int) -> None:
        m = normalize_mode(mode)
        anchor_defaults = {bid: (mu, sigma) for bid, _, mu, sigma, _ in BUILTIN_ANCHORS}
        mu0, sigma0 = anchor_defaults.get(bot_id, (MU_DEFAULT, SIGMA_DEFAULT))
        self._conn.execute(
            """
            INSERT INTO bot_ratings (bot_id, mode, mu, sigma, last_seen_ms)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(bot_id, mode) DO NOTHING
            """,
            (bot_id, m, float(mu0), float(sigma0), now),
        )

    def _issue_session_locked(self, user_id: str, now: int) -> str:
        self._conn.execute("DELETE FROM user_sessions WHERE expires_at_ms <= ?", (now,))
        session_token = f"bks_{secrets.token_urlsafe(32)}"
        sess_hash = hash_session_token(session_token)
        self._conn.execute(
            """
            INSERT INTO user_sessions (session_hash, user_id, created_at_ms, expires_at_ms)
            VALUES (?, ?, ?, ?)
            """,
            (sess_hash, user_id, now, now + SESSION_TTL_MS),
        )
        return session_token

    def register_user(self, username: str, password: str) -> tuple[UserAccount, str]:
        """Register a new user account and return ``(user, plaintext_session_token)``."""
        clean_user = username.strip()
        if not _USERNAME_RE.match(clean_user):
            raise ValueError(
                "username must be 3-32 characters starting with a letter/digit (allowed: A-Z, a-z, 0-9, _, ., -)"
            )
        if not (8 <= len(password) <= 128):
            raise ValueError("password must be between 8 and 128 characters")
        user_id = f"usr-{secrets.token_hex(6)}"
        pw_hash = hash_password(password)
        now = _now_ms()
        with self._lock, self._conn:
            try:
                self._conn.execute(
                    """
                    INSERT INTO users (
                        user_id, username, username_lower, password_hash, created_at_ms, last_login_ms
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (user_id, clean_user, clean_user.lower(), pw_hash, now, now),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"username {clean_user!r} is already registered") from exc
            session_token = self._issue_session_locked(user_id, now)
            row = self._conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return self._row_to_user(row), session_token

    def login_user(self, username: str, password: str) -> tuple[UserAccount, str] | None:
        """Authenticate username + password and return ``(user, plaintext_session_token)`` or ``None``."""
        clean_user = username.strip().lower()
        if not clean_user or not password:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE username_lower = ?",
                (clean_user,),
            ).fetchone()
        if row is None:
            _run_dummy_scrypt(password)
            return None
        if not verify_password(password, str(row["password_hash"])):
            return None
        now = _now_ms()
        with self._lock, self._conn:
            self._conn.execute("UPDATE users SET last_login_ms = ? WHERE user_id = ?", (now, row["user_id"]))
            session_token = self._issue_session_locked(str(row["user_id"]), now)
            updated = self._conn.execute("SELECT * FROM users WHERE user_id = ?", (row["user_id"],)).fetchone()
        return self._row_to_user(updated), session_token

    def authenticate_session(self, session_token: str) -> UserAccount | None:
        if not session_token:
            return None
        sh = hash_session_token(session_token)
        now = _now_ms()
        with self._read_conn() as conn:
            row = conn.execute(
                """
                SELECT u.* FROM user_sessions s
                JOIN users u ON u.user_id = s.user_id
                WHERE s.session_hash = ? AND s.expires_at_ms > ?
                """,
                (sh, now),
            ).fetchone()
        return None if row is None else self._row_to_user(row)

    def revoke_session(self, session_token: str) -> None:
        if not session_token:
            return
        sh = hash_session_token(session_token)
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM user_sessions WHERE session_hash = ?", (sh,))

    def update_user_profile(
        self,
        user_id: str,
        *,
        display_name: str | None = None,
        is_anonymous: bool | None = None,
    ) -> UserAccount:
        """Update editable user profile fields (`display_name` and/or `is_anonymous`)."""
        sets: list[str] = []
        params: list[Any] = []
        if display_name is not None:
            sets.append("display_name = ?")
            params.append(normalize_display_name(display_name))
        if is_anonymous is not None:
            sets.append("is_anonymous = ?")
            params.append(1 if bool(is_anonymous) else 0)
        if not sets:
            raise ValueError("no profile fields specified")
        params.append(str(user_id))
        with self._lock, self._conn:
            cur = self._conn.execute(
                f"UPDATE users SET {', '.join(sets)} WHERE user_id = ?",
                params,
            )
            if cur.rowcount == 0:
                raise LookupError("user_not_found")
            row = self._conn.execute(
                "SELECT * FROM users WHERE user_id = ?",
                (str(user_id),),
            ).fetchone()
        assert row is not None
        return self._row_to_user(row)

    def update_user_display_name(self, user_id: str, display_name: str) -> UserAccount:
        """Update a user's editable public nickname without altering login `username` or OAuth links."""
        return self.update_user_profile(user_id, display_name=display_name)

    def create_oauth_state(
        self,
        provider: str,
        code_verifier: str,
        *,
        link_user_id: str | None = None,
        return_to: str = "",
        ttl_ms: int = OAUTH_STATE_TTL_MS,
    ) -> str:
        """Create and persist a single-use OAuth CSRF state + PKCE verifier; return plaintext state."""
        state = secrets.token_urlsafe(32)
        st_hash = hash_oauth_state(state)
        now = _now_ms()
        clean_ret = return_to if return_to in ("bots", "console") else ""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM oauth_states WHERE expires_at_ms <= ?", (now,))
            self._conn.execute(
                """
                INSERT INTO oauth_states (
                    state_hash, provider, code_verifier, link_user_id, return_to, created_at_ms, expires_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (st_hash, provider, code_verifier, link_user_id, clean_ret, now, now + int(ttl_ms)),
            )
        return state

    def consume_oauth_state(self, state: str, provider: str) -> dict[str, Any] | None:
        """Atomically consume a single-use OAuth state row if valid and unexpired."""
        if not state:
            return None
        st_hash = hash_oauth_state(state)
        now = _now_ms()
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM oauth_states WHERE expires_at_ms <= ?", (now,))
            row = self._conn.execute(
                """
                SELECT provider, code_verifier, link_user_id, return_to, expires_at_ms
                FROM oauth_states
                WHERE state_hash = ?
                """,
                (st_hash,),
            ).fetchone()
            if row is None:
                return None
            self._conn.execute("DELETE FROM oauth_states WHERE state_hash = ?", (st_hash,))
            if str(row["provider"]) != provider or int(row["expires_at_ms"]) <= now:
                return None
            return {
                "provider": str(row["provider"]),
                "code_verifier": str(row["code_verifier"]),
                "link_user_id": str(row["link_user_id"]) if row["link_user_id"] else None,
                "return_to": str(row["return_to"] or ""),
            }

    def list_user_identities(self, user_id: str) -> list[dict[str, Any]]:
        """List OAuth identities linked to a user account."""
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT provider, provider_username, display_name, avatar_url, created_at_ms, updated_at_ms
                FROM user_identities
                WHERE user_id = ?
                ORDER BY created_at_ms ASC
                """,
                (user_id,),
            ).fetchall()
        return [
            {
                "provider": str(r["provider"]),
                "username": "" if str(r["provider"]) == "google" else str(r["provider_username"]),
                "displayName": str(r["display_name"]),
                "avatarUrl": str(r["avatar_url"]),
                "linkedAtMs": int(r["created_at_ms"]),
            }
            for r in rows
        ]

    def upsert_oauth_user(
        self,
        profile: OAuthProfile,
        *,
        link_user_id: str | None = None,
        allow_create: bool = True,
    ) -> tuple[UserAccount, str, bool]:
        """Sign in, link, or auto-register a user from a verified ``OAuthProfile``.

        Returns ``(user, plaintext_session_token, created_new_user)``.
        Raises ``PermissionError`` if the identity is already linked to a different user,
        the user already has a different account linked for the same provider, or
        ``allow_create`` is ``False`` when no existing linked user or ``link_user_id`` applies.
        """
        now = _now_ms()
        with self._lock, self._conn:
            ident = self._conn.execute(
                "SELECT * FROM user_identities WHERE provider = ? AND provider_user_id = ?",
                (profile.provider, profile.provider_user_id),
            ).fetchone()
            if ident is not None:
                existing_uid = str(ident["user_id"])
                if link_user_id is not None and link_user_id != existing_uid:
                    raise PermissionError("identity_in_use")
                self._conn.execute(
                    """
                    UPDATE user_identities
                    SET provider_username = ?, display_name = ?, email = ?, avatar_url = ?, updated_at_ms = ?
                    WHERE provider = ? AND provider_user_id = ?
                    """,
                    (
                        profile.username,
                        profile.display_name,
                        profile.email,
                        profile.avatar_url,
                        now,
                        profile.provider,
                        profile.provider_user_id,
                    ),
                )
                self._conn.execute("UPDATE users SET last_login_ms = ? WHERE user_id = ?", (now, existing_uid))
                session_token = self._issue_session_locked(existing_uid, now)
                u_row = self._conn.execute("SELECT * FROM users WHERE user_id = ?", (existing_uid,)).fetchone()
                assert u_row is not None
                return self._row_to_user(u_row), session_token, False

            if link_user_id is not None:
                u_row = self._conn.execute("SELECT * FROM users WHERE user_id = ?", (link_user_id,)).fetchone()
                if u_row is None:
                    raise LookupError("user_not_found")
                same_prov = self._conn.execute(
                    "SELECT provider_user_id FROM user_identities WHERE user_id = ? AND provider = ?",
                    (link_user_id, profile.provider),
                ).fetchone()
                if same_prov is not None:
                    raise PermissionError("provider_already_linked")
                self._conn.execute(
                    """
                    INSERT INTO user_identities (
                        provider, provider_user_id, user_id, provider_username, display_name,
                        email, avatar_url, created_at_ms, updated_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        profile.provider,
                        profile.provider_user_id,
                        link_user_id,
                        profile.username,
                        profile.display_name,
                        profile.email,
                        profile.avatar_url,
                        now,
                        now,
                    ),
                )
                self._conn.execute("UPDATE users SET last_login_ms = ? WHERE user_id = ?", (now, link_user_id))
                session_token = self._issue_session_locked(link_user_id, now)
                updated = self._conn.execute("SELECT * FROM users WHERE user_id = ?", (link_user_id,)).fetchone()
                assert updated is not None
                return self._row_to_user(updated), session_token, False

            if not allow_create:
                raise PermissionError("account registration is disabled")

            # Auto-register a new passwordless account with a clean unique username
            base_name = _sanitize_oauth_username(profile.username or profile.display_name, profile.provider)
            chosen_name = base_name
            for attempt in range(20):
                exists = self._conn.execute(
                    "SELECT 1 FROM users WHERE username_lower = ?",
                    (chosen_name.lower(),),
                ).fetchone()
                if exists is None:
                    break
                suffix = secrets.token_hex(2 if attempt < 10 else 3)
                chosen_name = f"{base_name[: 31 - len(suffix)]}_{suffix}"
            else:
                chosen_name = f"{profile.provider}_{secrets.token_hex(6)}"

            user_id = f"usr-{secrets.token_hex(6)}"
            self._conn.execute(
                """
                INSERT INTO users (
                    user_id, username, username_lower, password_hash, created_at_ms, last_login_ms
                ) VALUES (?, ?, ?, '!oauth-only', ?, ?)
                """,
                (user_id, chosen_name, chosen_name.lower(), now, now),
            )
            self._conn.execute(
                """
                INSERT INTO user_identities (
                    provider, provider_user_id, user_id, provider_username, display_name,
                    email, avatar_url, created_at_ms, updated_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile.provider,
                    profile.provider_user_id,
                    user_id,
                    profile.username,
                    profile.display_name,
                    profile.email,
                    profile.avatar_url,
                    now,
                    now,
                ),
            )
            session_token = self._issue_session_locked(user_id, now)
            u_row = self._conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            assert u_row is not None
            return self._row_to_user(u_row), session_token, True

    def list_user_bots(self, user_id: str) -> list[dict[str, Any]]:
        """List owned bots along with independent Yonma and Sanma rating summaries."""
        with self._read_snapshot() as conn:
            bot_rows = conn.execute(
                f"""
                SELECT b.*, {_PUBLIC_OWNER_USERNAME_SQL}
                FROM bots b
                LEFT JOIN users u ON u.user_id = b.owner_user_id
                WHERE b.owner_user_id = ? AND b.is_anchor = 0
                ORDER BY b.created_at_ms DESC
                """,
                (user_id,),
            ).fetchall()
            if not bot_rows:
                return []
            bot_ids = [str(br["bot_id"]) for br in bot_rows]
            ratings_by_bot: dict[str, dict[str, sqlite3.Row]] = {}
            chunk_size = 400
            for start in range(0, len(bot_ids), chunk_size):
                chunk = bot_ids[start : start + chunk_size]
                ph = ",".join("?" for _ in chunk)
                r_rows = conn.execute(
                    f"SELECT * FROM bot_ratings WHERE bot_id IN ({ph})",
                    chunk,
                ).fetchall()
                for rr in r_rows:
                    ratings_by_bot.setdefault(str(rr["bot_id"]), {})[str(rr["mode"])] = rr

        out: list[dict[str, Any]] = []
        for br in bot_rows:
            bid = str(br["bot_id"])
            mh = str(br["mode_hint"] or "yonma")
            primary_mode = "sanma" if mh == "sanma" else "yonma"
            bot_ratings = ratings_by_bot.get(bid, {})
            merged: dict[str, Any] = dict(br)
            pr = bot_ratings.get(primary_mode)
            if pr is not None:
                merged["mode"] = pr["mode"]
                merged["mu"] = pr["mu"]
                merged["sigma"] = pr["sigma"]
                merged["games_played"] = pr["games_played"]
                merged["total_pt"] = pr["total_pt"]
                merged["sum_sq_pt"] = pr["sum_sq_pt"]
                merged["rank1"] = pr["rank1"]
                merged["rank2"] = pr["rank2"]
                merged["rank3"] = pr["rank3"]
                merged["rank4"] = pr["rank4"]
                merged["timeouts"] = pr["timeouts"]
                merged["rating_last_seen_ms"] = pr["last_seen_ms"]
            primary = self._row_to_profile(merged, mode=primary_mode)  # type: ignore[arg-type]
            d = primary.to_dict(include_private_owner=True)
            ratings_map: dict[str, dict[str, Any]] = {}
            for m in VALID_ARENA_MODES:
                r_row = bot_ratings.get(m)
                if r_row is not None:
                    mu = float(r_row["mu"])
                    sg = float(r_row["sigma"])
                    ratings_map[m] = {
                        "mode": m,
                        "mu": round(mu, 2),
                        "sigma": round(sg, 2),
                        "ordinal": round(openskill_ordinal(mu, sg), 2),
                        "games": int(r_row["games_played"]),
                    }
            d["ratings"] = ratings_map
            out.append(d)
        return out

    def _count_user_mode_slots_on_conn(self, conn: sqlite3.Connection, user_id: str) -> dict[str, int]:
        rows = conn.execute(
            "SELECT mode_hint FROM bots WHERE owner_user_id = ? AND is_anchor = 0 AND is_official = 0",
            (user_id,),
        ).fetchall()
        counts = {"yonma": 0, "sanma": 0}
        for r in rows:
            mh = str(r["mode_hint"] or "yonma").strip().lower()
            if mh == "both":
                counts["yonma"] += 1
                counts["sanma"] += 1
            elif mh == "sanma":
                counts["sanma"] += 1
            else:
                counts["yonma"] += 1
        return counts

    def _count_user_mode_slots_locked(self, user_id: str) -> dict[str, int]:
        return self._count_user_mode_slots_on_conn(self._conn, user_id)

    def get_user_mode_quota(self, user_id: str, *, max_per_mode: int | None = 1) -> dict[str, dict[str, int | None]]:
        """Return per-arena slot usage for `user_id` (`both`-mode bots occupy 1 slot in each mode)."""
        with self._read_conn() as conn:
            slots = self._count_user_mode_slots_on_conn(conn, user_id)
        lim = int(max_per_mode) if (max_per_mode is not None and int(max_per_mode) > 0) else None
        return {
            "yonma": {"used": slots["yonma"], "max": lim},
            "sanma": {"used": slots["sanma"], "max": lim},
        }

    def register_bot(
        self,
        name: str,
        *,
        protocol_hint: str = "bap1",
        mode_hint: str = "yonma",
        description: str = "",
        custom_api_key: str | None = None,
        owner_user_id: str | None = None,
        max_bots_per_user: int | None = None,
        max_bots_per_mode: int | None = None,
    ) -> tuple[BotProfile, str]:
        """Register a new Challenger AI Bot and return ``(profile, plaintext_api_key)``."""
        clean_name = normalize_bot_name(name)
        clean_desc = normalize_bot_description(description)
        clean_mode = (mode_hint or "yonma").strip().lower()
        if clean_mode not in ("yonma", "sanma", "both"):
            raise ValueError("mode_hint must be 'yonma', 'sanma', or 'both'")
        api_key = custom_api_key or f"bka_{secrets.token_urlsafe(24)}"
        key_hash = hash_api_key(api_key)
        bot_id = f"bot-{secrets.token_hex(6)}"
        now = _now_ms()
        seed_modes = VALID_ARENA_MODES if clean_mode == "both" else (clean_mode,)
        primary_mode = "sanma" if clean_mode == "sanma" else "yonma"
        with self._lock, self._conn:
            if owner_user_id is not None and max_bots_per_mode is not None and max_bots_per_mode > 0:
                slots = self._count_user_mode_slots_locked(owner_user_id)
                for req_m in seed_modes:
                    if slots[req_m] >= max_bots_per_mode:
                        raise ValueError(
                            f"account {req_m} bot quota reached (max {max_bots_per_mode} per mode)"
                        )
            if owner_user_id is not None and max_bots_per_user is not None and max_bots_per_user > 0:
                cnt_row = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM bots WHERE owner_user_id = ? AND is_anchor = 0 AND is_official = 0",
                    (owner_user_id,),
                ).fetchone()
                if int(cnt_row["c"]) >= max_bots_per_user:
                    raise ValueError(f"account bot quota reached (max {max_bots_per_user} bots per account)")
            try:
                self._conn.execute(
                    """
                    INSERT INTO bots (
                        bot_id, name, description, api_key_hash, owner_user_id, is_anchor, pinned_rating,
                        protocol_hint, mode_hint, created_at_ms, last_seen_ms
                    ) VALUES (?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?)
                    """,
                    (bot_id, clean_name, clean_desc, key_hash, owner_user_id, protocol_hint, clean_mode, now, now),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"bot name {clean_name!r} or key already registered") from exc
            for m in seed_modes:
                self._ensure_rating_row_locked(bot_id, m, now)
            prof = self._get_bot_locked(bot_id, primary_mode)
            assert prof is not None
        return prof, api_key

    def set_user_admin(self, user_id: str, is_admin: bool) -> UserAccount:
        """Grant or revoke administrator privileges for ``user_id``."""
        flag = 1 if is_admin else 0
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE users SET is_admin = ? WHERE user_id = ?",
                (flag, user_id),
            )
            if cur.rowcount == 0:
                raise LookupError(f"user {user_id!r} not found")
            self._write_gen += 1
            row = self._conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            assert row is not None
        return self._row_to_user(row)

    def list_disabled_bot_ids(self) -> list[str]:
        """Return canonical IDs of all currently disabled bots."""
        with self._read_conn() as conn:
            rows = conn.execute(
                "SELECT bot_id FROM bots WHERE COALESCE(is_disabled, 0) != 0 ORDER BY bot_id ASC"
            ).fetchall()
        return [str(r["bot_id"]) for r in rows]

    def list_all_bots_for_admin(self) -> list[dict[str, Any]]:
        """List all registered bots for the administrator management view."""
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT b.bot_id, b.name, b.names_json, b.is_anchor, b.is_official,
                       b.is_ml_model, b.is_foundation, COALESCE(b.is_disabled, 0) AS is_disabled,
                       COALESCE(b.is_paused, 0) AS is_paused,
                       b.mode_hint, b.protocol_hint, b.owner_user_id, b.created_at_ms, b.last_seen_ms,
                       u.username AS owner_username,
                       ry.games_played AS yonma_games, ry.mu AS yonma_mu, ry.sigma AS yonma_sigma,
                       rs.games_played AS sanma_games, rs.mu AS sanma_mu, rs.sigma AS sanma_sigma
                FROM bots b
                LEFT JOIN users u ON u.user_id = b.owner_user_id
                LEFT JOIN bot_ratings ry ON ry.bot_id = b.bot_id AND ry.mode = 'yonma'
                LEFT JOIN bot_ratings rs ON rs.bot_id = b.bot_id AND rs.mode = 'sanma'
                ORDER BY COALESCE(b.is_disabled, 0) DESC,
                         b.is_official ASC,
                         b.is_foundation DESC,
                         b.created_at_ms DESC,
                         b.bot_id ASC
                """
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            names_parsed: dict[str, str] | None = None
            if r["names_json"]:
                try:
                    ld = json.loads(str(r["names_json"]))
                    if isinstance(ld, dict):
                        names_parsed = {str(k): str(v) for k, v in ld.items() if v}
                except ValueError:
                    names_parsed = None
            yg = int(r["yonma_games"] or 0)
            sg = int(r["sanma_games"] or 0)
            y_disp = (
                round(1500.0 + 20.0 * openskill_ordinal(float(r["yonma_mu"]), float(r["yonma_sigma"])))
                if r["yonma_mu"] is not None and yg > 0
                else None
            )
            s_disp = (
                round(1500.0 + 20.0 * openskill_ordinal(float(r["sanma_mu"]), float(r["sanma_sigma"])))
                if r["sanma_mu"] is not None and sg > 0
                else None
            )
            out.append(
                {
                    "botId": str(r["bot_id"]),
                    "name": str(r["name"]),
                    "names": names_parsed,
                    "isAnchor": bool(r["is_anchor"]),
                    "isOfficial": bool(r["is_official"] or r["is_anchor"]),
                    "isMlModel": bool(r["is_ml_model"]),
                    "isFoundation": bool(r["is_foundation"]),
                    "isDisabled": bool(r["is_disabled"]),
                    "isPaused": bool(r["is_paused"]),
                    "modeHint": str(r["mode_hint"] or "yonma"),
                    "protocolHint": str(r["protocol_hint"] or "bap1"),
                    "ownerUserId": str(r["owner_user_id"]) if r["owner_user_id"] else None,
                    "ownerUsername": str(r["owner_username"]) if r["owner_username"] else None,
                    "createdAtMs": int(r["created_at_ms"] or 0),
                    "lastSeenMs": int(r["last_seen_ms"] or 0),
                    "yonmaGames": yg,
                    "sanmaGames": sg,
                    "yonmaDisplayRating": y_disp,
                    "sanmaDisplayRating": s_disp,
                }
            )
        return out

    def update_bot_profile(
        self,
        bot_id: str,
        *,
        owner_user_id: str | None = None,
        name: str | None = None,
        description: str | None = None,
        is_disabled: bool | None = None,
        is_paused: bool | None = None,
        is_admin: bool = False,
    ) -> BotProfile:
        """Update a bot's `name`, `description`, admin ban (`is_disabled`), and/or owner pause (`is_paused`)."""
        canon_id = resolve_official_bot_id(bot_id)
        sets: list[str] = []
        params: list[Any] = []
        clean_name: str | None = None
        if name is not None:
            clean_name = normalize_bot_name(name)
            sets.append("name = ?")
            params.append(clean_name)
        if description is not None:
            sets.append("description = ?")
            params.append(normalize_bot_description(description))
        if is_disabled is not None:
            sets.append("is_disabled = ?")
            params.append(1 if is_disabled else 0)
        if is_paused is not None:
            sets.append("is_paused = ?")
            params.append(1 if is_paused else 0)
        if not sets:
            raise ValueError("no bot fields specified")
        with self._lock:
            with self._conn:
                row = self._conn.execute(
                    "SELECT bot_id, owner_user_id, mode_hint, is_anchor, is_official FROM bots WHERE bot_id = ?",
                    (canon_id,),
                ).fetchone()
                if row is None:
                    raise LookupError(f"bot {bot_id!r} not found")
                is_protected = bool(row["is_anchor"] or row["is_official"])
                if not is_admin:
                    if is_protected:
                        raise LookupError(f"bot {bot_id!r} not found")
                    if not owner_user_id or str(row["owner_user_id"] or "") != owner_user_id:
                        raise PermissionError("you do not own this bot")
                    if is_disabled is not None:
                        raise PermissionError("only administrators can disable or re-enable bots")
                elif is_protected and (name is not None or description is not None):
                    raise PermissionError("official bot name/description cannot be edited here")
                try:
                    self._conn.execute(
                        f"UPDATE bots SET {', '.join(sets)} WHERE bot_id = ?",
                        [*params, canon_id],
                    )
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"bot name {clean_name!r} already registered") from exc
                primary_mode = "sanma" if str(row["mode_hint"] or "yonma") == "sanma" else "yonma"
                prof = self._get_bot_locked(canon_id, primary_mode)
                assert prof is not None
            self._write_gen += 1
            self._analytics_gen += 1
        return prof

    def rotate_bot_api_key(self, bot_id: str, *, owner_user_id: str) -> tuple[BotProfile, str]:
        """Rotate a Bot's API key (verifying ownership) and return ``(profile, new_plaintext_api_key)``."""
        new_key = f"bka_{secrets.token_urlsafe(24)}"
        new_hash = hash_api_key(new_key)
        now = _now_ms()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM bots WHERE bot_id = ? AND is_anchor = 0 AND is_official = 0",
                (bot_id,),
            ).fetchone()
            if row is None:
                raise LookupError(f"bot {bot_id!r} not found")
            if str(row["owner_user_id"] or "") != owner_user_id:
                raise PermissionError("you do not own this bot")
            self._conn.execute(
                "UPDATE bots SET api_key_hash = ?, last_seen_ms = ? WHERE bot_id = ?",
                (new_hash, now, bot_id),
            )
            primary_mode = "sanma" if str(row["mode_hint"] or "yonma") == "sanma" else "yonma"
            prof = self._get_bot_locked(bot_id, primary_mode)
            assert prof is not None
        return prof, new_key

    def issue_official_bot_api_key(
        self,
        bot_id: str,
        *,
        custom_api_key: str | None = None,
    ) -> tuple[BotProfile, str]:
        """Admin-only helper to issue or rotate a WebSocket API key for an official
        MLAI bot (`foundation`, `pro_01`..`pro_56`) so it can compete live on the ladder.
        """
        canon_id = resolve_official_bot_id(bot_id)
        new_key = custom_api_key or f"bka_ml_{secrets.token_urlsafe(24)}"
        new_hash = hash_api_key(new_key)
        now = _now_ms()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT bot_id, mode_hint FROM bots WHERE bot_id = ? AND is_official = 1 AND is_anchor = 0",
                (canon_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"official MLAI bot {bot_id!r} not found")
            self._conn.execute(
                "UPDATE bots SET api_key_hash = ?, last_seen_ms = ? WHERE bot_id = ?",
                (new_hash, now, canon_id),
            )
            primary_mode = "sanma" if str(row["mode_hint"]) == "sanma" else "yonma"
            prof = self._get_bot_locked(canon_id, primary_mode)
            assert prof is not None
        return prof, new_key

    def list_official_bots(
        self,
        *,
        mode: str = "yonma",
        include_anchors: bool = True,
        include_mlai: bool = True,
        include_disabled: bool = False,
    ) -> list[BotProfile]:
        """List all official BAKKAI bots (anchors and/or MLAI `foundation`, `pro_01`..`pro_56`),
        preserving canonical official ID slot ordering.
        """
        m = normalize_mode(mode)
        filters = ["b.is_official = 1"]
        if not include_anchors:
            filters.append("b.is_anchor = 0")
        if not include_mlai:
            filters.append("b.is_ml_model = 0")
        if not include_disabled:
            filters.append("COALESCE(b.is_disabled, 0) = 0")
        where_sql = " AND ".join(filters)
        with self._read_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT b.*,
                       {_PUBLIC_OWNER_USERNAME_SQL},
                       r.mode AS mode,
                       r.mu AS mu,
                       r.sigma AS sigma,
                       r.games_played AS games_played,
                       r.total_pt AS total_pt,
                       r.sum_sq_pt AS sum_sq_pt,
                       r.rank1 AS rank1,
                       r.rank2 AS rank2,
                       r.rank3 AS rank3,
                       r.rank4 AS rank4,
                       r.timeouts AS timeouts,
                       r.last_seen_ms AS rating_last_seen_ms
                FROM bots b
                LEFT JOIN users u ON u.user_id = b.owner_user_id
                LEFT JOIN bot_ratings r ON r.bot_id = b.bot_id AND r.mode = ?
                WHERE {where_sql}
                ORDER BY b.is_ml_model DESC,
                         b.is_foundation DESC,
                         b.created_at_ms ASC,
                         b.bot_id ASC
                """,
                (m,),
            ).fetchall()
        return [self._row_to_profile(r, mode=m) for r in rows]

    def sync_mlai_leaderboard(
        self,
        entries: list[dict[str, Any]],
        *,
        mode: str = "yonma",
    ) -> dict[str, Any]:
        """Atomically sync official MLAI shadow-sim rating snapshots (e.g. from
        `mleague-sim/leaderboard.json`) into the canonical official bots
        (`foundation`, `pro_01`..`pro_56`) in `bot_ratings`.

        Accepts either canonical `botId` (`pro_44`, `foundation`) or legacy
        `mleague-ml-pro_44` / `modelId` fields. Non-official entries are skipped.
        """
        m = normalize_mode(mode)
        now = _now_ms()
        updated_ids: list[str] = []
        skipped_ids: list[str] = []
        with self._lock:
            with self._conn:
                for item in entries:
                    if not isinstance(item, dict):
                        continue
                    raw_id = str(item.get("botId") or item.get("modelId") or "").strip()
                    canon_id = resolve_official_bot_id(raw_id)
                    if canon_id not in OFFICIAL_MLAI_BY_ID:
                        alt_id = resolve_official_bot_id(str(item.get("modelId") or "").strip())
                        if alt_id in OFFICIAL_MLAI_BY_ID:
                            canon_id = alt_id
                        else:
                            if raw_id:
                                skipped_ids.append(raw_id)
                            continue
                    def _parse_int_val(raw_v: Any, field_name: str, bid: str) -> int:
                        if isinstance(raw_v, bool):
                            raise ValueError(f"invalid integer for {field_name} on bot {bid!r}")
                        if isinstance(raw_v, int):
                            return raw_v
                        if isinstance(raw_v, str):
                            s_v = raw_v.strip()
                            if not s_v:
                                raise ValueError(f"invalid integer for {field_name} on bot {bid!r}")
                            try:
                                return int(s_v)
                            except ValueError as exc:
                                raise ValueError(f"invalid integer for {field_name} on bot {bid!r}") from exc
                        if isinstance(raw_v, float) and math.isfinite(raw_v) and raw_v.is_integer():
                            return int(raw_v)
                        raise ValueError(f"invalid integer for {field_name} on bot {bid!r}")

                    def _parse_finite(raw_v: Any, field_name: str, bid: str) -> float:
                        if isinstance(raw_v, bool):
                            raise ValueError(f"invalid number for {field_name} on bot {bid!r}")
                        try:
                            fv = float(raw_v)
                        except (TypeError, ValueError) as exc:
                            raise ValueError(f"invalid number for {field_name} on bot {bid!r}") from exc
                        if not math.isfinite(fv):
                            raise ValueError(f"non-finite value for {field_name} on bot {bid!r}")
                        return fv

                    raw_games = item.get("games", item.get("games_played", 0))
                    games = _parse_int_val(0 if raw_games is None else raw_games, "games", canon_id)
                    if games < 0:
                        raise ValueError(f"games must be >= 0 for bot {canon_id!r}")
                    raw_mu = item.get("mu", MU_DEFAULT)
                    mu = _parse_finite(MU_DEFAULT if raw_mu is None else raw_mu, "mu", canon_id)
                    if not (-1000.0 <= mu <= 1000.0):
                        raise ValueError(f"mu must be within [-1000, 1000] for bot {canon_id!r}")
                    raw_sigma = item.get("sigma", item.get("ratingRd", SIGMA_DEFAULT))
                    sigma = _parse_finite(SIGMA_DEFAULT if raw_sigma is None else raw_sigma, "sigma", canon_id)
                    if not (0.0 < sigma <= 1000.0):
                        raise ValueError(f"sigma must be within (0, 1000] for bot {canon_id!r}")
                    pt_unit = str(item.get("ptUnit") or "pt").lower()
                    raw_scale = item.get("ptScale")
                    pt_scale = _parse_finite(PT_SCALE if raw_scale in (None, "") else raw_scale, "ptScale", canon_id)
                    if pt_scale <= 0.0:
                        raise ValueError(f"ptScale must be > 0 for bot {canon_id!r}")
                    scale_mul = pt_scale if pt_unit == "pt" else 1.0
                    if "totalRawPoints" in item and item["totalRawPoints"] is not None:
                        total_raw = _parse_finite(item["totalRawPoints"], "totalRawPoints", canon_id)
                    else:
                        raw_total = item.get("totalPt", 0.0)
                        total_raw = _parse_finite(0.0 if raw_total is None else raw_total, "totalPt", canon_id) * scale_mul
                    if not math.isfinite(total_raw):
                        raise ValueError(f"non-finite total points for bot {canon_id!r}")
                    mean_raw = total_raw / games if games > 0 else 0.0
                    if "ci95RawPoints" in item and item["ci95RawPoints"] is not None:
                        ci95_raw = max(0.0, _parse_finite(item["ci95RawPoints"], "ci95RawPoints", canon_id))
                    else:
                        raw_ci = item.get("ci95Pt", 0.0)
                        ci95_raw = max(0.0, _parse_finite(0.0 if raw_ci is None else raw_ci, "ci95Pt", canon_id) * scale_mul)
                    try:
                        if games > 1:
                            var_raw = ((ci95_raw / 1.96) ** 2) * games
                            sum_sq_raw = var_raw * (games - 1) + games * (mean_raw ** 2)
                        elif games == 1:
                            sum_sq_raw = total_raw ** 2
                        else:
                            sum_sq_raw = 0.0
                    except OverflowError as exc:
                        raise ValueError(f"overflow computing score variance for bot {canon_id!r}") from exc
                    if not (math.isfinite(mean_raw) and math.isfinite(ci95_raw) and math.isfinite(sum_sq_raw)):
                        raise ValueError(f"non-finite summary statistics for bot {canon_id!r}")
                    rc_raw = item.get("rankCounts")
                    if rc_raw is None:
                        rc_raw = [0, 0, 0, 0]
                    elif not isinstance(rc_raw, (list, tuple)):
                        raise ValueError(f"rankCounts must be a list for bot {canon_id!r}")
                    rc: list[int] = []
                    for i in range(4):
                        cnt_i = _parse_int_val(rc_raw[i], f"rankCounts[{i}]", canon_id) if i < len(rc_raw) else 0
                        if cnt_i < 0:
                            raise ValueError(f"rankCounts[{i}] must be >= 0 for bot {canon_id!r}")
                        rc.append(cnt_i)
                    raw_to = item.get("timeouts", 0)
                    timeouts = _parse_int_val(0 if raw_to is None else raw_to, "timeouts", canon_id)
                    if timeouts < 0:
                        raise ValueError(f"timeouts must be >= 0 for bot {canon_id!r}")
                    raw_ls = item.get("lastSeenMs")
                    last_seen = _parse_int_val(now if raw_ls is None else raw_ls, "lastSeenMs", canon_id)

                    names = item.get("names")
                    if isinstance(names, dict) and names:
                        names_json = json.dumps(
                            {str(k): str(v) for k, v in names.items() if v},
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        self._conn.execute(
                            "UPDATE bots SET names_json = ?, last_seen_ms = MAX(last_seen_ms, ?) WHERE bot_id = ?",
                            (names_json, last_seen, canon_id),
                        )
                    else:
                        self._conn.execute(
                            "UPDATE bots SET last_seen_ms = MAX(last_seen_ms, ?) WHERE bot_id = ?",
                            (last_seen, canon_id),
                        )

                    self._conn.execute(
                        """
                        INSERT INTO bot_ratings (
                            bot_id, mode, mu, sigma, games_played, total_pt, sum_sq_pt,
                            rank1, rank2, rank3, rank4, timeouts, last_seen_ms
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(bot_id, mode) DO UPDATE SET
                            mu = excluded.mu,
                            sigma = excluded.sigma,
                            games_played = excluded.games_played,
                            total_pt = excluded.total_pt,
                            sum_sq_pt = excluded.sum_sq_pt,
                            rank1 = excluded.rank1,
                            rank2 = excluded.rank2,
                            rank3 = excluded.rank3,
                            rank4 = excluded.rank4,
                            timeouts = excluded.timeouts,
                            last_seen_ms = excluded.last_seen_ms
                        """,
                        (
                            canon_id,
                            m,
                            mu,
                            sigma,
                            games,
                            total_raw,
                            sum_sq_raw,
                            rc[0],
                            rc[1],
                            rc[2],
                            rc[3],
                            timeouts,
                            last_seen,
                        ),
                    )
                    updated_ids.append(canon_id)
            if updated_ids:
                self._write_gen += 1
                self._analytics_gen += 1
        return {
            "mode": m,
            "updatedCount": len(updated_ids),
            "updatedBotIds": updated_ids,
            "skippedCount": len(skipped_ids),
        }

    def authenticate_bot(
        self,
        api_key: str,
        *,
        mode: str | None = None,
        create_rating_row: bool = True,
    ) -> BotProfile | None:
        if not api_key:
            return None
        kh = hash_api_key(api_key)
        if not create_rating_row:
            with self._read_snapshot() as conn:
                row = conn.execute("SELECT bot_id, mode_hint FROM bots WHERE api_key_hash = ?", (kh,)).fetchone()
                if row is None:
                    return None
                bid = str(row["bot_id"])
                mh = str(row["mode_hint"] or "yonma")
                resolved_mode = normalize_mode(mode, default="sanma" if mh == "sanma" else "yonma")
                return self._get_bot_on_conn(conn, bid, resolved_mode)
        now = _now_ms()
        with self._lock, self._conn:
            row = self._conn.execute("SELECT * FROM bots WHERE api_key_hash = ?", (kh,)).fetchone()
            if row is None:
                return None
            bid = str(row["bot_id"])
            mh = str(row["mode_hint"] or "yonma")
            resolved_mode = normalize_mode(mode, default="sanma" if mh == "sanma" else "yonma")
            if row["is_disabled"]:
                return self._get_bot_locked(bid, resolved_mode)
            self._ensure_rating_row_locked(bid, resolved_mode, now)
            self._conn.execute("UPDATE bots SET last_seen_ms = ? WHERE bot_id = ?", (now, bid))
            self._write_gen += 1
            return self._get_bot_locked(bid, resolved_mode)

    def touch_bot_mode(
        self,
        bot_id: str,
        mode: str,
        *,
        api_key: str | None = None,
        expected_api_key_hash: str | None = None,
    ) -> BotProfile | None:
        """Ensure the bot's mode rating row exists and update ``last_seen_ms`` post-authorization.

        When ``api_key`` or ``expected_api_key_hash`` is supplied, atomically verifies the
        bot's ``api_key_hash`` inside the write transaction so a concurrent key rotation fails
        closed with ``None``.
        """
        resolved_mode = normalize_mode(mode)
        want_hash = (
            expected_api_key_hash
            if expected_api_key_hash is not None
            else (hash_api_key(api_key) if api_key is not None else None)
        )
        now = _now_ms()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT bot_id, is_disabled, api_key_hash FROM bots WHERE bot_id = ?",
                (bot_id,),
            ).fetchone()
            if row is None:
                return None
            if want_hash is not None:
                cur_hash = str(row["api_key_hash"] or "")
                if not cur_hash or not hmac.compare_digest(
                    cur_hash.encode("utf-8"), want_hash.encode("utf-8")
                ):
                    return None
            if row["is_disabled"]:
                return self._get_bot_locked(bot_id, resolved_mode)
            self._ensure_rating_row_locked(bot_id, resolved_mode, now)
            self._conn.execute("UPDATE bots SET last_seen_ms = ? WHERE bot_id = ?", (now, bot_id))
            self._write_gen += 1
            return self._get_bot_locked(bot_id, resolved_mode)

    def _get_bot_on_conn(
        self, conn: sqlite3.Connection, bot_id: str, mode: str = "yonma"
    ) -> BotProfile | None:
        m = normalize_mode(mode)
        canon_id = resolve_official_bot_id(bot_id)
        row = conn.execute(
            f"""
            SELECT b.*,
                   {_PUBLIC_OWNER_USERNAME_SQL},
                   r.mode AS mode,
                   r.mu AS mu,
                   r.sigma AS sigma,
                   r.games_played AS games_played,
                   r.total_pt AS total_pt,
                   r.sum_sq_pt AS sum_sq_pt,
                   r.rank1 AS rank1,
                   r.rank2 AS rank2,
                   r.rank3 AS rank3,
                   r.rank4 AS rank4,
                   r.timeouts AS timeouts,
                   r.last_seen_ms AS rating_last_seen_ms
            FROM bots b
            LEFT JOIN users u ON u.user_id = b.owner_user_id
            LEFT JOIN bot_ratings r ON r.bot_id = b.bot_id AND r.mode = ?
            WHERE b.bot_id = ?
            """,
            (m, canon_id),
        ).fetchone()
        return None if row is None else self._row_to_profile(row, mode=m)

    def _get_bot_locked(self, bot_id: str, mode: str = "yonma") -> BotProfile | None:
        return self._get_bot_on_conn(self._conn, bot_id, mode)

    def _get_bots_batch_on_conn(
        self, conn: sqlite3.Connection, bot_ids: list[str], *, mode: str = "yonma"
    ) -> dict[str, BotProfile]:
        m = normalize_mode(mode)
        if not bot_ids:
            return {}
        canon_by_orig: dict[str, str] = {}
        unique_canon: list[str] = []
        seen_canon: set[str] = set()
        for bid in bot_ids:
            if not bid or bid in canon_by_orig:
                continue
            cid = resolve_official_bot_id(bid)
            canon_by_orig[bid] = cid
            if cid not in seen_canon:
                seen_canon.add(cid)
                unique_canon.append(cid)
        if not unique_canon:
            return {}
        by_canon: dict[str, BotProfile] = {}
        chunk_size = 400
        for start in range(0, len(unique_canon), chunk_size):
            chunk = unique_canon[start : start + chunk_size]
            ph = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"""
                SELECT b.*,
                       {_PUBLIC_OWNER_USERNAME_SQL},
                       r.mode AS mode,
                       r.mu AS mu,
                       r.sigma AS sigma,
                       r.games_played AS games_played,
                       r.total_pt AS total_pt,
                       r.sum_sq_pt AS sum_sq_pt,
                       r.rank1 AS rank1,
                       r.rank2 AS rank2,
                       r.rank3 AS rank3,
                       r.rank4 AS rank4,
                       r.timeouts AS timeouts,
                       r.last_seen_ms AS rating_last_seen_ms
                FROM bots b
                LEFT JOIN users u ON u.user_id = b.owner_user_id
                LEFT JOIN bot_ratings r ON r.bot_id = b.bot_id AND r.mode = ?
                WHERE b.bot_id IN ({ph})
                """,
                [m, *chunk],
            ).fetchall()
            for r in rows:
                prof = self._row_to_profile(r, mode=m)
                by_canon[prof.bot_id] = prof
        return {orig: by_canon[cid] for orig, cid in canon_by_orig.items() if cid in by_canon}

    def get_bot(self, bot_id: str, *, mode: str = "yonma") -> BotProfile | None:
        with self._read_conn() as conn:
            return self._get_bot_on_conn(conn, bot_id, mode)

    def get_bots_batch(self, bot_ids: list[str], *, mode: str = "yonma") -> dict[str, BotProfile]:
        """Fetch multiple mode-scoped bot profiles in batched SQL queries over the WAL read pool."""
        with self._read_conn() as conn:
            return self._get_bots_batch_on_conn(conn, bot_ids, mode=mode)

    def list_leaderboard(
        self,
        *,
        mode: str = "yonma",
        limit: int = 100,
        include_unranked: bool = True,
        include_disabled: bool = False,
    ) -> list[BotProfile]:
        m = normalize_mode(mode)
        conds = ["r.mode = ?"]
        if not include_unranked:
            conds.append("r.games_played > 0")
        if not include_disabled:
            conds.append("COALESCE(b.is_disabled, 0) = 0")
        where_clause = "WHERE " + " AND ".join(conds)
        with self._read_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT b.*,
                       {_PUBLIC_OWNER_USERNAME_SQL},
                       r.mode AS mode,
                       r.mu AS mu,
                       r.sigma AS sigma,
                       r.games_played AS games_played,
                       r.total_pt AS total_pt,
                       r.sum_sq_pt AS sum_sq_pt,
                       r.rank1 AS rank1,
                       r.rank2 AS rank2,
                       r.rank3 AS rank3,
                       r.rank4 AS rank4,
                       r.timeouts AS timeouts,
                       r.last_seen_ms AS rating_last_seen_ms
                FROM bots b
                LEFT JOIN users u ON u.user_id = b.owner_user_id
                JOIN bot_ratings r ON r.bot_id = b.bot_id
                {where_clause}
                ORDER BY (CASE WHEN r.games_played > 0 THEN 0 ELSE 1 END) ASC,
                         (r.mu - 3.0 * r.sigma) DESC,
                         r.mu DESC,
                         r.total_pt DESC,
                         r.games_played DESC,
                         b.is_anchor DESC,
                         b.created_at_ms ASC,
                         b.bot_id ASC
                LIMIT ?
                """,
                (m, int(limit)),
            ).fetchall()
        return [self._row_to_profile(r, mode=m) for r in rows]

    @staticmethod
    def _normalize_seat_record(rec: dict[str, Any]) -> dict[str, Any]:
        out = dict(rec)
        raw_pts = int(out.get("payoffRawPoints", out.get("payoffPt", 0)))
        out["payoffPt"] = raw_pts
        out["payoffRawPoints"] = raw_pts
        out["payoffPtUnit"] = "raw_points"
        out["pt"] = round(raw_pts / PT_SCALE, 1)
        out["ptUnit"] = "pt"
        out["ptScale"] = int(PT_SCALE)
        return out

    @classmethod
    def _match_row_to_summary(cls, r: sqlite3.Row) -> dict[str, Any]:
        raw_seats = json.loads(r["seats_json"])
        seats = [cls._normalize_seat_record(s) for s in raw_seats]
        out: dict[str, Any] = {
            "matchId": str(r["match_id"]),
            "mode": str(r["mode"]),
            "roundMode": str(r["round_mode"]),
            "rulePreset": str(r["rule_preset"]),
            "startedAtMs": int(r["started_at_ms"]),
            "endedAtMs": int(r["ended_at_ms"]),
            "totalSteps": int(r["total_steps"]),
            "bkrSizeBytes": int(r["bkr_size_bytes"]),
            "bkrSha256": str(r["bkr_sha256"]),
            "ratingSystem": RATING_SYSTEM_NAME,
            "ptUnit": "pt",
            "ptScale": int(PT_SCALE),
            "seats": seats,
        }
        keys = set(r.keys())
        raw_meta = r["meta_json"] if "meta_json" in keys else ""
        if raw_meta:
            try:
                meta = json.loads(str(raw_meta))
                if isinstance(meta, dict):
                    for mk, mv in meta.items():
                        if mk not in out:
                            out[mk] = mv
            except ValueError:
                pass
        return out

    @staticmethod
    def _stage_bkr_temp_file(
        target: Path,
        bkr_bytes: bytes,
        expected_sha256: str,
    ) -> Path:
        """Write, flush, fsync, and SHA-256-verify a staged `.bkr` temp file outside SQLite locks."""
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.parent / f".{target.name}.{secrets.token_hex(6)}.tmp"
        try:
            with open(tmp_path, "wb") as fh:
                fh.write(bkr_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            actual_sha = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
            if actual_sha != expected_sha256:
                raise OSError(f"replay digest verification failed after write for {target.name}")
            return tmp_path
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def _publish_bkr_for_uncommitted_match(
        self,
        target: Path,
        bkr_bytes: bytes,
        expected_sha256: str,
    ) -> bool:
        staged_map = getattr(self._staged_bkr_local, "entries", None)
        staged_entry = staged_map.pop(str(target), None) if isinstance(staged_map, dict) else None
        if target.is_file():
            try:
                existing_sha = hashlib.sha256(target.read_bytes()).hexdigest()
            except OSError:
                existing_sha = ""
            if existing_sha == expected_sha256:
                if staged_entry is not None:
                    staged_entry[0].unlink(missing_ok=True)
                return False
        if (
            staged_entry is not None
            and staged_entry[1] == expected_sha256
            and staged_entry[0].is_file()
        ):
            tmp_path = staged_entry[0]
        else:
            if staged_entry is not None:
                staged_entry[0].unlink(missing_ok=True)
            tmp_path = self._stage_bkr_temp_file(target, bkr_bytes, expected_sha256)
        try:
            try:
                os.link(tmp_path, target)
            except (FileExistsError, OSError):
                os.replace(tmp_path, target)
        finally:
            tmp_path.unlink(missing_ok=True)
        return True

    def _rate_match_locked(
        self, arena_mode: str, ended_at_ms: int, seat_bot_ids: list[str],
        ranks_1based: list[int], payoffs_pt: list[int], seat_timeouts: list[int],
    ) -> tuple[list[BotProfile], list[dict[str, float]]]:
        """Apply one rated result inside the caller's transaction, including all seat statistics."""
        profiles: list[BotProfile] = []
        for raw_bid in seat_bot_ids:
            bid = resolve_official_bot_id(raw_bid)
            exists_row = self._conn.execute("SELECT bot_id FROM bots WHERE bot_id = ?", (bid,)).fetchone()
            if exists_row is None:
                raise ValueError(f"unknown bot_id {raw_bid!r} in match result")
            self._ensure_rating_row_locked(bid, arena_mode, ended_at_ms)
            prof = self._get_bot_locked(bid, arena_mode)
            assert prof is not None
            profiles.append(prof)

        # OpenSkill Plackett-Luce FFA multiplayer update (4P Yonma or 3P Sanma)
        pre_ratings = [OpenSkillRating(mu=p.mu, sigma=p.sigma) for p in profiles]
        pin_flags = [p.pinned_rating for p in profiles]
        post_ratings = rate_ffa(pre_ratings, ranks_1based, pinned=pin_flags)

        # Aggregate updates when the same canonical bot_id occupies multiple seats.
        seats_by_bot: dict[str, list[int]] = {}
        for s, p in enumerate(profiles):
            seats_by_bot.setdefault(p.bot_id, []).append(s)
        sigma_floor = math.sqrt(KAPPA_DEFAULT)
        final_ratings: dict[str, OpenSkillRating] = {}
        for bid, idxs in seats_by_bot.items():
            if len(idxs) == 1:
                final_ratings[bid] = post_ratings[idxs[0]]
            else:
                s0 = idxs[0]
                pre = pre_ratings[s0]
                if pin_flags[s0]:
                    final_ratings[bid] = pre
                else:
                    mu_new = pre.mu + sum(post_ratings[s].mu - pre.mu for s in idxs)
                    pre_var = pre.sigma ** 2
                    var_new = pre_var + sum((post_ratings[s].sigma ** 2) - pre_var for s in idxs)
                    sigma_new = max(sigma_floor, math.sqrt(max(1e-12, var_new)))
                    if sigma_new > pre.sigma:
                        sigma_new = pre.sigma
                    final_ratings[bid] = OpenSkillRating(mu=mu_new, sigma=sigma_new)

        history = []
        for s, p in enumerate(profiles):
            rk = int(ranks_1based[s])
            pt = float(payoffs_pt[s])
            rk_inc = [1 if rk == idx else 0 for idx in (1, 2, 3, 4)]
            agg_rating = final_ratings[p.bot_id]
            self._conn.execute(
                """
                UPDATE bot_ratings SET
                    mu = ?,
                    sigma = ?,
                    games_played = games_played + 1,
                    total_pt = total_pt + ?,
                    sum_sq_pt = sum_sq_pt + ?,
                    rank1 = rank1 + ?,
                    rank2 = rank2 + ?,
                    rank3 = rank3 + ?,
                    rank4 = rank4 + ?,
                    timeouts = timeouts + ?,
                    last_seen_ms = MAX(last_seen_ms, ?)
                WHERE bot_id = ? AND mode = ?
                """,
                (
                    agg_rating.mu,
                    agg_rating.sigma,
                    pt,
                    pt * pt,
                    rk_inc[0],
                    rk_inc[1],
                    rk_inc[2],
                    rk_inc[3],
                    int(seat_timeouts[s]),
                    ended_at_ms,
                    p.bot_id,
                    arena_mode,
                ),
            )
            self._conn.execute(
                "UPDATE bots SET last_seen_ms = MAX(last_seen_ms, ?) WHERE bot_id = ?",
                (ended_at_ms, p.bot_id),
            )

            ord_before = pre_ratings[s].ordinal
            ord_after = agg_rating.ordinal
            history.append({
                "muBefore": round(pre_ratings[s].mu, 2),
                "sigmaBefore": round(pre_ratings[s].sigma, 2),
                "ordinalBefore": round(ord_before, 2),
                "muAfter": round(agg_rating.mu, 2),
                "sigmaAfter": round(agg_rating.sigma, 2),
                "ordinalAfter": round(ord_after, 2),
                "ordinalDelta": round(ord_after - ord_before, 2),
                "ratingBefore": round(ord_before, 2),
                "ratingAfter": round(ord_after, 2),
                "ratingDelta": round(ord_after - ord_before, 2),
            })
        return profiles, history

    def record_finished_match(
        self,
        *,
        match_id: str,
        mode: str,
        round_mode: str,
        rule_preset: str,
        seed_hex: str,
        started_at_ms: int,
        ended_at_ms: int,
        total_steps: int,
        seat_bot_ids: list[str],
        scores: list[int],
        ranks_1based: list[int],
        payoffs_pt: list[int],
        seat_timeouts: list[int],
        bkr_bytes: bytes,
        seat_style_stats: list[MatchSeatStyleStats] | None = None,
        pair_deal_ins: dict[tuple[int, int], tuple[int, int]] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Idempotently persist `.bkr` replay to disk and atomically update OpenSkill ratings, `pt` stats, and per-match style tallies."""
        arena_mode = normalize_mode(mode)
        day_str = time.strftime("%Y-%m-%d", time.gmtime(ended_at_ms / 1000.0))
        rel_path = f"replays/{day_str}/{match_id}.bkr" if bkr_bytes else ""
        full_bkr_path = self._resolve_replay_path(rel_path) if rel_path else None
        bkr_sha256 = hashlib.sha256(bkr_bytes).hexdigest() if bkr_bytes else str((meta or {}).get("bkrSha256") or "")
        bkr_size = len(bkr_bytes) if bkr_bytes else int((meta or {}).get("bkrSizeBytes") or 0)
        np_cnt = len(seat_bot_ids)
        resolved_styles: list[MatchSeatStyleStats] | None = (
            seat_style_stats if seat_style_stats is not None and len(seat_style_stats) == np_cnt else None
        )
        resolved_pairs: dict[tuple[int, int], tuple[int, int]] | None = pair_deal_ins
        if (resolved_styles is None or resolved_pairs is None) and bkr_bytes:
            analytics = extract_match_analytics_from_bkr(bkr_bytes, num_players=np_cnt)
            if analytics is not None:
                if resolved_styles is None:
                    resolved_styles = analytics[0]
                if resolved_pairs is None:
                    resolved_pairs = analytics[1]
        meta_blob = json.dumps(meta, ensure_ascii=False, separators=(",", ":")) if meta else ""

        with self._read_conn() as rconn:
            pre_existing = rconn.execute(
                "SELECT * FROM matches WHERE match_id = ?",
                (match_id,),
            ).fetchone()
        if pre_existing is not None:
            return self._match_row_to_summary(pre_existing)

        staged_tmp: Path | None = None
        staged_key: str | None = None
        if full_bkr_path is not None:
            staged_tmp = self._stage_bkr_temp_file(full_bkr_path, bkr_bytes, bkr_sha256)
            staged_key = str(full_bkr_path)
            staged_map = getattr(self._staged_bkr_local, "entries", None)
            if not isinstance(staged_map, dict):
                staged_map = {}
                self._staged_bkr_local.entries = staged_map
            staged_map[staged_key] = (staged_tmp, bkr_sha256)

        try:
            with self._lock:
                existing = self._conn.execute(
                    "SELECT * FROM matches WHERE match_id = ?",
                    (match_id,),
                ).fetchone()
                if existing is not None:
                    return self._match_row_to_summary(existing)

                created_bkr_path: Path | None = None
                in_tx = False
                try:
                    self._conn.execute("BEGIN IMMEDIATE")
                    in_tx = True

                    existing = self._conn.execute(
                        "SELECT * FROM matches WHERE match_id = ?",
                        (match_id,),
                    ).fetchone()
                    if existing is not None:
                        self._conn.rollback()
                        in_tx = False
                        return self._match_row_to_summary(existing)

                    profiles, history = self._rate_match_locked(
                        arena_mode, ended_at_ms, seat_bot_ids, ranks_1based, payoffs_pt, seat_timeouts
                    )
                    seat_records = []
                    for s in range(np_cnt):
                        p = profiles[s]
                        rk = int(ranks_1based[s])
                        raw_payoff = int(payoffs_pt[s])
                        seat_entry: dict[str, Any] = {
                            "seat": s,
                            "botId": p.bot_id,
                            "name": p.name,
                            "isAnchor": p.is_anchor,
                            "isOfficial": p.is_official or p.is_anchor,
                            "isMlModel": p.is_ml_model,
                            "score": int(scores[s]),
                            "rank": rk,
                            "payoffPt": raw_payoff,
                            "payoffRawPoints": raw_payoff,
                            "payoffPtUnit": "raw_points",
                            "pt": round(raw_payoff / PT_SCALE, 1),
                            "ptUnit": "pt",
                            "ptScale": int(PT_SCALE),
                            **history[s],
                            "timeouts": int(seat_timeouts[s]),
                        }
                        if p.model_id:
                            seat_entry["modelId"] = p.model_id
                        if p.names:
                            seat_entry["names"] = dict(p.names)
                        seat_records.append(seat_entry)

                    self._conn.execute(
                        """
                        INSERT INTO matches (
                            match_id, mode, round_mode, rule_preset, seed_hex,
                            started_at_ms, ended_at_ms, total_steps, bkr_relpath,
                            bkr_size_bytes, bkr_sha256, seats_json, meta_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            match_id,
                            arena_mode,
                            round_mode,
                            rule_preset,
                            seed_hex,
                            started_at_ms,
                            ended_at_ms,
                            int(total_steps),
                            rel_path,
                            bkr_size,
                            bkr_sha256,
                            json.dumps(seat_records, ensure_ascii=False),
                            meta_blob,
                        ),
                    )

                    self._insert_match_participants_locked(
                        match_id=match_id,
                        mode=arena_mode,
                        ended_at_ms=ended_at_ms,
                        seat_records=seat_records,
                    )

                    canon_seat_ids = [p.bot_id for p in profiles]
                    if resolved_styles is not None and len(resolved_styles) == np_cnt:
                        self._insert_match_styles_locked(
                            match_id=match_id,
                            mode=arena_mode,
                            ended_at_ms=ended_at_ms,
                            seat_bot_ids=canon_seat_ids,
                            seat_styles=resolved_styles,
                        )

                    if resolved_pairs:
                        self._insert_match_pair_events_locked(
                            match_id=match_id,
                            mode=arena_mode,
                            ended_at_ms=ended_at_ms,
                            seat_bot_ids=canon_seat_ids,
                            pair_deal_ins=resolved_pairs,
                        )

                    if full_bkr_path is not None and self._publish_bkr_for_uncommitted_match(
                        full_bkr_path, bkr_bytes, bkr_sha256
                    ):
                        created_bkr_path = full_bkr_path

                    self._conn.commit()
                    self._write_gen += 1
                    self._analytics_gen += 1
                    in_tx = False
                except sqlite3.IntegrityError:
                    if in_tx and self._conn.in_transaction:
                        self._conn.rollback()
                    existing = self._conn.execute(
                        "SELECT * FROM matches WHERE match_id = ?",
                        (match_id,),
                    ).fetchone()
                    if existing is None and created_bkr_path is not None:
                        created_bkr_path.unlink(missing_ok=True)
                    if existing is not None:
                        return self._match_row_to_summary(existing)
                    raise
                except BaseException:
                    if in_tx and self._conn.in_transaction:
                        self._conn.rollback()
                    if created_bkr_path is not None:
                        created_bkr_path.unlink(missing_ok=True)
                    raise
        finally:
            if staged_key is not None:
                staged_map = getattr(self._staged_bkr_local, "entries", None)
                if isinstance(staged_map, dict):
                    staged_map.pop(staged_key, None)
            if staged_tmp is not None:
                staged_tmp.unlink(missing_ok=True)

        if self.replay_retention_days is not None or self.replay_max_total_bytes is not None:
            try:
                self.prune_replays(exclude_match_id=match_id)
            except Exception:
                logger.warning("replay retention pruning failed after match %s", match_id, exc_info=True)

        return {
            "matchId": match_id,
            "mode": arena_mode,
            "roundMode": round_mode,
            "rulePreset": rule_preset,
            "startedAtMs": started_at_ms,
            "endedAtMs": ended_at_ms,
            "totalSteps": int(total_steps),
            "bkrSizeBytes": bkr_size,
            "bkrSha256": bkr_sha256,
            "ratingSystem": RATING_SYSTEM_NAME,
            "ptUnit": "pt",
            "ptScale": int(PT_SCALE),
            "seats": seat_records,
            **(meta if isinstance(meta, dict) else {}),
        }

    def _unlink_replay_relpath(self, rel_path: str) -> tuple[bool, int] | None:
        """Return (removed, bytes) for a resolved deletion, or None to keep the reference."""
        try:
            path = self._resolve_replay_path(rel_path)
        except ValueError:
            logger.warning("skipping replay path outside replays directory: %r", rel_path)
            return None
        try:
            freed = int(path.stat().st_size)
            path.unlink()
        except FileNotFoundError:
            return False, 0
        except OSError:
            logger.warning("failed to remove expired replay file %s", path, exc_info=True)
            return None
        root = self.replays_dir.resolve()
        parent = path.parent.resolve()
        try:
            if parent != root and parent.is_relative_to(root) and parent.is_dir():
                parent.rmdir()
        except OSError:
            pass
        return True, freed

    def prune_replays(
        self,
        *,
        now_ms: int | None = None,
        max_age_days: int | None = _UNSET,
        max_total_bytes: int | None = _UNSET,
        exclude_match_id: str | None = None,
        sweep_orphans: bool = False,
    ) -> dict[str, int]:
        """Enforce replay retention limits (age in days and/or total byte cap) by removing
        oldest `.bkr` files from disk while preserving match metadata and OpenSkill ratings.
        """
        age_days = self.replay_retention_days if max_age_days is _UNSET else max_age_days
        if age_days is not None and int(age_days) <= 0:
            age_days = None
        max_bytes = self.replay_max_total_bytes if max_total_bytes is _UNSET else max_total_bytes
        if max_bytes is not None and int(max_bytes) <= 0:
            max_bytes = None

        cur_ms = _now_ms() if now_ms is None else int(now_ms)
        deleted_files = 0
        freed_bytes = 0

        with self._prune_lock:
            # 1. Age-based retention pruning: clear bkr_relpath in SQLite BEFORE unlinking on disk,
            #    and restore bkr_relpath if unlink fails due to transient OSError/PermissionError.
            if age_days is not None:
                cutoff_ms = cur_ms - int(age_days) * 86_400_000
                with self._lock, self._conn:
                    rows = self._conn.execute(
                        """
                        SELECT match_id, bkr_relpath
                        FROM matches
                        WHERE bkr_relpath != '' AND ended_at_ms < ?
                        ORDER BY ended_at_ms ASC, match_id ASC
                        """,
                        (cutoff_ms,),
                    ).fetchall()
                    age_targets = [
                        (str(row["match_id"]), str(row["bkr_relpath"]))
                        for row in rows
                        if exclude_match_id is None or str(row["match_id"]) != exclude_match_id
                    ]
                    if age_targets:
                        self._conn.executemany(
                            "UPDATE matches SET bkr_relpath = '' WHERE match_id = ?",
                            [(mid,) for mid, _ in age_targets],
                        )
                restore_age: list[tuple[str, str]] = []
                for mid, rel_p in age_targets:
                    outcome = self._unlink_replay_relpath(rel_p)
                    if outcome is None:
                        restore_age.append((rel_p, mid))
                        continue
                    removed, f_bytes = outcome
                    if removed:
                        deleted_files += 1
                        freed_bytes += f_bytes
                if restore_age:
                    with self._lock, self._conn:
                        self._conn.executemany(
                            "UPDATE matches SET bkr_relpath = ? WHERE match_id = ? AND bkr_relpath = ''",
                            restore_age,
                        )
                if len(restore_age) < len(age_targets):
                    with self._lock:
                        self._write_gen += 1

            # 2. Total-size retention pruning (oldest matches first, clear DB before unlink)
            size_targets: list[tuple[str, str]] = []
            with self._lock, self._conn:
                total_bytes = int(
                    self._conn.execute(
                        "SELECT COALESCE(SUM(bkr_size_bytes), 0) FROM matches WHERE bkr_relpath != ''"
                    ).fetchone()[0]
                )
                if max_bytes is not None and total_bytes > int(max_bytes):
                    rows = self._conn.execute(
                        """
                        SELECT match_id, bkr_relpath, bkr_size_bytes
                        FROM matches
                        WHERE bkr_relpath != ''
                        ORDER BY ended_at_ms ASC, match_id ASC
                        """
                    ).fetchall()
                    projected = total_bytes
                    for row in rows:
                        if projected <= int(max_bytes):
                            break
                        mid = str(row["match_id"])
                        if exclude_match_id is not None and mid == exclude_match_id:
                            continue
                        projected = max(0, projected - int(row["bkr_size_bytes"]))
                        size_targets.append((mid, str(row["bkr_relpath"])))
                    if size_targets:
                        self._conn.executemany(
                            "UPDATE matches SET bkr_relpath = '' WHERE match_id = ?",
                            [(mid,) for mid, _ in size_targets],
                        )
            if size_targets:
                restore_size: list[tuple[str, str]] = []
                for mid, rel_p in size_targets:
                    outcome = self._unlink_replay_relpath(rel_p)
                    if outcome is None:
                        restore_size.append((rel_p, mid))
                        continue
                    removed, f_bytes = outcome
                    if removed:
                        deleted_files += 1
                        freed_bytes += f_bytes
                with self._lock, self._conn:
                    if restore_size:
                        self._conn.executemany(
                            "UPDATE matches SET bkr_relpath = ? WHERE match_id = ? AND bkr_relpath = ''",
                            restore_size,
                        )
                    if len(restore_size) < len(size_targets):
                        self._write_gen += 1
                    total_bytes = int(
                        self._conn.execute(
                            "SELECT COALESCE(SUM(bkr_size_bytes), 0) FROM matches WHERE bkr_relpath != ''"
                        ).fetchone()[0]
                    )

            # 3. Optional startup orphan/tmp file sweep (respects a 5-minute grace period)
            if sweep_orphans and self.replays_dir.is_dir():
                with self._read_conn() as rconn:
                    known = {
                        str(r["bkr_relpath"]).replace("\\", "/")
                        for r in rconn.execute(
                            "SELECT bkr_relpath FROM matches WHERE bkr_relpath != ''"
                        ).fetchall()
                    }
                grace_cutoff_sec = (cur_ms / 1000.0) - 300.0
                for p in list(self.replays_dir.rglob("*")):
                    if not p.is_file():
                        continue
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    rel = p.relative_to(self.data_dir).as_posix()
                    if p.name.endswith(".tmp") and st.st_mtime < grace_cutoff_sec:
                        try:
                            p.unlink(missing_ok=True)
                            deleted_files += 1
                            freed_bytes += int(st.st_size)
                        except OSError:
                            pass
                    elif p.suffix == ".bkr" and rel not in known and st.st_mtime < grace_cutoff_sec:
                        if age_days is not None or max_bytes is not None:
                            try:
                                p.unlink(missing_ok=True)
                                deleted_files += 1
                                freed_bytes += int(st.st_size)
                            except OSError:
                                pass
                for d in sorted(self.replays_dir.rglob("*"), reverse=True):
                    if d.is_dir():
                        try:
                            d.rmdir()
                        except OSError:
                            pass

        return {
            "deletedFiles": deleted_files,
            "freedBytes": freed_bytes,
            "remainingBytes": total_bytes,
        }

    def list_recent_matches(
        self,
        *,
        limit: int = 30,
        mode: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._read_conn() as conn:
            cf_filter = "meta_json NOT LIKE '%\"isFoundationCounterfactual\":true%'"
            if mode is not None:
                m = normalize_mode(mode)
                rows = conn.execute(
                    f"SELECT * FROM matches WHERE mode = ? AND {cf_filter} ORDER BY ended_at_ms DESC LIMIT ?",
                    (m, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT * FROM matches WHERE {cf_filter} ORDER BY ended_at_ms DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [self._match_row_to_summary(r) for r in rows]

    def get_match_bkr_bytes(self, match_id: str) -> bytes | None:
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT bkr_relpath, bkr_sha256 FROM matches WHERE match_id = ?",
                (match_id,),
            ).fetchone()
        if row is None:
            return None
        rel = str(row["bkr_relpath"] or "")
        if not rel:
            return None
        path = self._resolve_replay_path(rel)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return None
        expected_sha = str(row["bkr_sha256"] or "")
        if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha:
            raise ValueError(f"replay SHA-256 mismatch for match {match_id!r}")
        return raw

    def _insert_match_styles_locked(
        self,
        *,
        match_id: str,
        mode: str,
        ended_at_ms: int,
        seat_bot_ids: list[str],
        seat_styles: list[MatchSeatStyleStats],
        seat_indices: list[int] | None = None,
    ) -> None:
        cols_sql = ", ".join(ALL_STYLE_COLUMNS)
        qmarks = ", ".join("?" for _ in range(5 + len(ALL_STYLE_COLUMNS)))
        indices = seat_indices if seat_indices is not None else list(range(len(seat_styles)))
        rows = [
            (
                match_id,
                seat_idx,
                seat_bot_ids[seat_idx],
                mode,
                int(ended_at_ms),
                *(int(getattr(seat_styles[seat_idx], col)) for col in ALL_STYLE_COLUMNS),
            )
            for seat_idx in indices
        ]
        if not rows:
            return
        self._conn.executemany(
            f"INSERT OR REPLACE INTO bot_match_styles "
            f"(match_id, seat, bot_id, mode, ended_at_ms, {cols_sql}) "
            f"VALUES ({qmarks})",
            rows,
        )

    def _insert_match_pair_events_locked(
        self,
        *,
        match_id: str,
        mode: str,
        ended_at_ms: int,
        seat_bot_ids: list[str],
        pair_deal_ins: dict[tuple[int, int], tuple[int, int]],
    ) -> None:
        agg: dict[tuple[str, str], list[int]] = {}
        n_seats = len(seat_bot_ids)
        for (loser_seat, winner_seat), (cnt, pts) in pair_deal_ins.items():
            if not (0 <= loser_seat < n_seats and 0 <= winner_seat < n_seats):
                continue
            loser_id = resolve_official_bot_id(seat_bot_ids[loser_seat])
            winner_id = resolve_official_bot_id(seat_bot_ids[winner_seat])
            if not loser_id or not winner_id or loser_id == winner_id or cnt <= 0:
                continue
            cur = agg.get((loser_id, winner_id))
            if cur is None:
                agg[(loser_id, winner_id)] = [int(cnt), int(pts)]
            else:
                cur[0] += int(cnt)
                cur[1] += int(pts)
        if not agg:
            return
        rows = [
            (match_id, mode, int(ended_at_ms), lid, wid, v[0], v[1])
            for (lid, wid), v in agg.items()
        ]
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO bot_match_pair_events (
                match_id, mode, ended_at_ms, loser_bot_id, winner_bot_id,
                deal_in_count, deal_in_pts_sum
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    def _get_bot_style_on_conn(
        self,
        conn: sqlite3.Connection,
        bot_id: str,
        *,
        mode: str = "yonma",
        window_matches: int = STYLE_WINDOW_MATCHES,
    ) -> BotStyleProfile | None:
        m = normalize_mode(mode)
        win_n = max(1, int(window_matches))
        canon_id = resolve_official_bot_id(bot_id)
        exists = conn.execute(
            "SELECT 1 FROM bots WHERE bot_id = ?",
            (canon_id,),
        ).fetchone()
        if exists is None:
            return None
        row = conn.execute(
            f"""
            SELECT
                COUNT(*) AS matches_analyzed,
                COALESCE(SUM(kyokus), 0) AS kyokus,
                COALESCE(SUM(discards), 0) AS discards,
                COALESCE(SUM(tedashi), 0) AS tedashi,
                COALESCE(SUM(open_hands), 0) AS open_hands,
                COALESCE(SUM(open_melds), 0) AS open_melds,
                COALESCE(SUM(riichi), 0) AS riichi,
                COALESCE(SUM(facing_riichi), 0) AS facing_riichi,
                COALESCE(SUM(pushes), 0) AS pushes,
                COALESCE(SUM(folds), 0) AS folds,
                COALESCE(SUM(wins), 0) AS wins,
                COALESCE(SUM(win_pts_sum), 0) AS win_pts_sum,
                COALESCE(SUM(deal_ins), 0) AS deal_ins,
                COALESCE(SUM(deal_in_pts_sum), 0) AS deal_in_pts_sum
            FROM (
                SELECT *
                FROM bot_match_styles
                WHERE bot_id = ? AND mode = ?
                  AND {_cf_single_bot_sql("bot_id", "match_id")}
                ORDER BY ended_at_ms DESC, match_id DESC
                LIMIT ?
            )
            """,
            (canon_id, m, win_n),
        ).fetchone()
        axis_scale = self._get_style_axis_scale_on_conn(conn, m, win_n)
        agg = MatchSeatStyleStats(
            kyokus=int(row["kyokus"]),
            discards=int(row["discards"]),
            tedashi=int(row["tedashi"]),
            open_hands=int(row["open_hands"]),
            open_melds=int(row["open_melds"]),
            riichi=int(row["riichi"]),
            facing_riichi=int(row["facing_riichi"]),
            pushes=int(row["pushes"]),
            folds=int(row["folds"]),
            wins=int(row["wins"]),
            win_pts_sum=int(row["win_pts_sum"]),
            deal_ins=int(row["deal_ins"]),
            deal_in_pts_sum=int(row["deal_in_pts_sum"]),
        )
        return classify_bot_style(
            agg,
            matches_analyzed=int(row["matches_analyzed"]),
            mode=m,
            window_matches=win_n,
            axis_scale=axis_scale,
        )

    def get_bot_style(
        self,
        bot_id: str,
        *,
        mode: str = "yonma",
        window_matches: int = STYLE_WINDOW_MATCHES,
    ) -> BotStyleProfile | None:
        """Compute a bot's 4-quadrant style profile over its most recent `window_matches` (default 300)."""
        with self._read_snapshot() as conn:
            return self._get_bot_style_on_conn(conn, bot_id, mode=mode, window_matches=window_matches)

    def _get_style_axis_scale_on_conn(
        self, conn: sqlite3.Connection, mode: str, window_matches: int
    ) -> StyleAxisScale:
        """Compute (with generation-keyed TTL caching) the shared `(furoRate, dealinRate)` pool scale."""
        cache_key = ("axis_scale", mode, int(window_matches))
        snap_ver = self._snapshot_ver_for_conn(conn)
        ver = snap_ver if snap_ver is not None else self._cache_version()
        hit, cached = self._cache_get(cache_key, ver=ver)
        if hit:
            return cached
        rows = conn.execute(
            f"""
            WITH ranked AS (
                SELECT
                    s.bot_id, s.kyokus, s.discards, s.open_hands, s.deal_ins,
                    ROW_NUMBER() OVER (
                        PARTITION BY s.bot_id
                        ORDER BY s.ended_at_ms DESC, s.match_id DESC
                    ) AS rn
                FROM bot_match_styles s
                JOIN bots b ON b.bot_id = s.bot_id
                WHERE s.mode = ?
                  AND COALESCE(b.is_disabled, 0) = 0
                  AND {_cf_single_bot_sql("s.bot_id", "s.match_id")}
            )
            SELECT
                COUNT(*) AS matches_analyzed,
                COALESCE(SUM(kyokus), 0) AS kyokus,
                COALESCE(SUM(discards), 0) AS discards,
                COALESCE(SUM(open_hands), 0) AS open_hands,
                COALESCE(SUM(deal_ins), 0) AS deal_ins
            FROM ranked
            WHERE rn <= ?
            GROUP BY bot_id
            """,
            (mode, window_matches),
        ).fetchall()
        pool_rates: list[tuple[float, float]] = []
        for r in rows:
            n_m = int(r["matches_analyzed"])
            k = int(r["kyokus"])
            disc = int(r["discards"])
            if n_m <= 0 or k <= 0 or (k < MIN_STYLE_KYOKUS and disc < MIN_STYLE_DISCARDS):
                continue
            oh = max(0, min(k, int(r["open_hands"])))
            di = max(0, int(r["deal_ins"]))
            pool_rates.append((oh / k, di / k))
        scale = compute_style_axis_scale(pool_rates, mode=mode)
        if self._analytics_gen == ver:
            self._cache_set(cache_key, ver, scale)
        return scale

    def _get_style_axis_scale_locked(self, mode: str, window_matches: int) -> StyleAxisScale:
        """Compute the shared dynamic `(furoRate, dealinRate)` pool scale for `(mode, window_matches)`."""
        return self._get_style_axis_scale_on_conn(self._conn, mode, window_matches)

    def _get_bot_styles_batch_on_conn(
        self,
        conn: sqlite3.Connection,
        bot_ids: list[str],
        *,
        mode: str = "yonma",
        window_matches: int = STYLE_WINDOW_MATCHES,
    ) -> dict[str, BotStyleProfile]:
        m = normalize_mode(mode)
        win_n = max(1, int(window_matches))
        unique_ids = list(dict.fromkeys(str(bid) for bid in bot_ids if bid))
        if not unique_ids:
            return {}

        agg_by_id: dict[str, tuple[int, MatchSeatStyleStats]] = {}
        chunk_size = 400
        for start in range(0, len(unique_ids), chunk_size):
            chunk = unique_ids[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"""
                WITH ranked AS (
                    SELECT
                        bot_id, kyokus, discards, tedashi, open_hands, open_melds,
                        riichi, facing_riichi, pushes, folds,
                        wins, win_pts_sum, deal_ins, deal_in_pts_sum,
                        ROW_NUMBER() OVER (
                            PARTITION BY bot_id
                            ORDER BY ended_at_ms DESC, match_id DESC
                        ) AS rn
                    FROM bot_match_styles
                    WHERE mode = ? AND bot_id IN ({placeholders})
                      AND {_cf_single_bot_sql("bot_id", "match_id")}
                )
                SELECT
                    bot_id,
                    COUNT(*) AS matches_analyzed,
                    COALESCE(SUM(kyokus), 0) AS kyokus,
                    COALESCE(SUM(discards), 0) AS discards,
                    COALESCE(SUM(tedashi), 0) AS tedashi,
                    COALESCE(SUM(open_hands), 0) AS open_hands,
                    COALESCE(SUM(open_melds), 0) AS open_melds,
                    COALESCE(SUM(riichi), 0) AS riichi,
                    COALESCE(SUM(facing_riichi), 0) AS facing_riichi,
                    COALESCE(SUM(pushes), 0) AS pushes,
                    COALESCE(SUM(folds), 0) AS folds,
                    COALESCE(SUM(wins), 0) AS wins,
                    COALESCE(SUM(win_pts_sum), 0) AS win_pts_sum,
                    COALESCE(SUM(deal_ins), 0) AS deal_ins,
                    COALESCE(SUM(deal_in_pts_sum), 0) AS deal_in_pts_sum
                FROM ranked
                WHERE rn <= ?
                GROUP BY bot_id
                """,
                [m, *chunk, win_n],
            ).fetchall()
            for row in rows:
                bid = str(row["bot_id"])
                agg_by_id[bid] = (
                    int(row["matches_analyzed"]),
                    MatchSeatStyleStats(
                        kyokus=int(row["kyokus"]),
                        discards=int(row["discards"]),
                        tedashi=int(row["tedashi"]),
                        open_hands=int(row["open_hands"]),
                        open_melds=int(row["open_melds"]),
                        riichi=int(row["riichi"]),
                        facing_riichi=int(row["facing_riichi"]),
                        pushes=int(row["pushes"]),
                        folds=int(row["folds"]),
                        wins=int(row["wins"]),
                        win_pts_sum=int(row["win_pts_sum"]),
                        deal_ins=int(row["deal_ins"]),
                        deal_in_pts_sum=int(row["deal_in_pts_sum"]),
                    ),
                )
        axis_scale = self._get_style_axis_scale_on_conn(conn, m, win_n)

        out: dict[str, BotStyleProfile] = {}
        empty = MatchSeatStyleStats()
        for bid in unique_ids:
            hit = agg_by_id.get(bid)
            if hit is None:
                out[bid] = classify_bot_style(
                    empty,
                    matches_analyzed=0,
                    mode=m,
                    window_matches=win_n,
                    axis_scale=axis_scale,
                )
            else:
                n_matches, agg = hit
                out[bid] = classify_bot_style(
                    agg,
                    matches_analyzed=n_matches,
                    mode=m,
                    window_matches=win_n,
                    axis_scale=axis_scale,
                )
        return out

    def get_bot_styles_batch(
        self,
        bot_ids: list[str],
        *,
        mode: str = "yonma",
        window_matches: int = STYLE_WINDOW_MATCHES,
    ) -> dict[str, BotStyleProfile]:
        """Batch-compute 4-quadrant style profiles over each bot's most recent `window_matches` (default 300)."""
        if not bot_ids:
            return {}
        with self._read_snapshot() as conn:
            return self._get_bot_styles_batch_on_conn(
                conn, bot_ids, mode=mode, window_matches=window_matches
            )

    def backfill_match_styles(self, *, limit: int | None = None) -> dict[str, int]:
        """Populate `bot_match_styles` for historical matches whose `.bkr` replays remain on disk."""
        with self._read_conn() as conn:
            sql = """
                SELECT m.match_id, m.mode, m.ended_at_ms, m.bkr_relpath, m.bkr_sha256, m.seats_json
                FROM matches m
                WHERE m.bkr_relpath != ''
                  AND NOT EXISTS (
                      SELECT 1 FROM bot_match_styles s WHERE s.match_id = m.match_id
                  )
                ORDER BY m.ended_at_ms DESC, m.match_id DESC
            """
            params: list[Any] = []
            if limit is not None and int(limit) > 0:
                sql += " LIMIT ?"
                params.append(int(limit))
            pending = conn.execute(sql, params).fetchall()

        scanned = 0
        populated = 0
        skipped = 0
        for row in pending:
            scanned += 1
            rel = str(row["bkr_relpath"] or "")
            if not rel:
                skipped += 1
                continue
            try:
                path = self._resolve_replay_path(rel)
            except ValueError:
                skipped += 1
                continue
            if not path.is_file():
                skipped += 1
                continue
            try:
                raw = path.read_bytes()
            except OSError:
                skipped += 1
                continue
            expected_sha = str(row["bkr_sha256"] or "")
            if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha:
                skipped += 1
                continue
            try:
                seats = json.loads(row["seats_json"])
                seats_sorted = sorted(seats, key=lambda s: int(s["seat"]))
                seat_bot_ids = [str(s["botId"]) for s in seats_sorted]
            except Exception:
                skipped += 1
                continue
            analytics = extract_match_analytics_from_bkr(raw, num_players=len(seat_bot_ids))
            if analytics is None or len(analytics[0]) != len(seat_bot_ids):
                skipped += 1
                continue
            styles, pairs = analytics
            with self._lock:
                with self._conn:
                    self._insert_match_styles_locked(
                        match_id=str(row["match_id"]),
                        mode=str(row["mode"]),
                        ended_at_ms=int(row["ended_at_ms"]),
                        seat_bot_ids=seat_bot_ids,
                        seat_styles=styles,
                    )
                    if pairs:
                        self._insert_match_pair_events_locked(
                            match_id=str(row["match_id"]),
                            mode=str(row["mode"]),
                            ended_at_ms=int(row["ended_at_ms"]),
                            seat_bot_ids=seat_bot_ids,
                            pair_deal_ins=pairs,
                        )
                self._write_gen += 1
                self._analytics_gen += 1
            populated += 1

        return {"scanned": scanned, "populated": populated, "skipped": skipped}

    def _insert_match_participants_locked(
        self,
        *,
        match_id: str,
        mode: str,
        ended_at_ms: int,
        seat_records: list[dict[str, Any]],
    ) -> None:
        rows = [
            (
                match_id,
                int(rec.get("seat", idx)),
                str(rec["botId"]),
                mode,
                int(ended_at_ms),
                int(rec.get("score", 0)),
                int(rec.get("rank", 0)),
                int(rec.get("payoffRawPoints", rec.get("payoffPt", 0))),
                float(rec["ordinalAfter"]) if rec.get("ordinalAfter") is not None else None,
                float(rec["ordinalDelta"]) if rec.get("ordinalDelta") is not None else None,
                int(rec.get("timeouts", 0)),
            )
            for idx, rec in enumerate(seat_records)
            if rec.get("botId")
        ]
        if rows:
            self._conn.executemany(
                """
                INSERT OR IGNORE INTO bot_match_participants (
                    match_id, seat, bot_id, mode, ended_at_ms,
                    score, rank, payoff_pt, ordinal_after, ordinal_delta, timeouts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def _backfill_match_participants_locked(self) -> None:
        missing = self._conn.execute(
            """
            SELECT m.match_id, m.mode, m.ended_at_ms, m.seats_json
            FROM matches m
            WHERE NOT EXISTS (
                SELECT 1 FROM bot_match_participants p WHERE p.match_id = m.match_id
            )
            """
        ).fetchall()
        for row in missing:
            try:
                seats = json.loads(row["seats_json"])
            except Exception:
                continue
            if isinstance(seats, list):
                self._insert_match_participants_locked(
                    match_id=str(row["match_id"]),
                    mode=str(row["mode"]),
                    ended_at_ms=int(row["ended_at_ms"]),
                    seat_records=seats,
                )

    @staticmethod
    def _safe_public_provider_url(provider: str, provider_username: str) -> str:
        handle = (provider_username or "").strip().lstrip("@")
        if not handle or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", handle):
            return ""
        if provider == "github":
            return f"https://github.com/{handle}"
        if provider == "x":
            return f"https://x.com/{handle}"
        return ""

    def _get_bot_developer_on_conn(
        self,
        conn: sqlite3.Connection,
        *,
        owner_user_id: str | None,
        is_anchor: bool,
        is_official: bool = False,
        is_ml_model: bool = False,
    ) -> dict[str, Any]:
        if is_anchor or is_official or is_ml_model:
            official_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM bots WHERE is_official = 1 OR is_anchor = 1"
                ).fetchone()[0]
            )
            return {
                "type": "official_mlai" if is_ml_model else "builtin",
                "userId": None,
                "username": "BAKKAI",
                "displayName": "BAKKAI MLAI Official" if is_ml_model else "BAKKAI Arena Official",
                "avatarUrl": "",
                "joinedAtMs": None,
                "botCount": official_count,
                "identities": [],
            }
        if not owner_user_id:
            return {
                "type": "unclaimed",
                "userId": None,
                "username": None,
                "displayName": "Independent Developer",
                "avatarUrl": "",
                "joinedAtMs": None,
                "botCount": None,
                "identities": [],
            }
        u_row = conn.execute(
            "SELECT user_id, username, display_name, password_hash, is_anonymous, created_at_ms FROM users WHERE user_id = ?",
            (owner_user_id,),
        ).fetchone()
        if u_row is None:
            return {
                "type": "unclaimed",
                "userId": None,
                "username": None,
                "displayName": "Independent Developer",
                "avatarUrl": "",
                "joinedAtMs": None,
                "botCount": None,
                "identities": [],
            }
        if bool(u_row["is_anonymous"]):
            return {
                "type": "anonymous",
                "userId": None,
                "username": None,
                "displayName": "Anonymous Developer",
                "avatarUrl": "",
                "joinedAtMs": None,
                "botCount": None,
                "identities": [],
            }
        id_rows = conn.execute(
            """
            SELECT provider, provider_username, display_name, avatar_url
            FROM user_identities
            WHERE user_id = ?
            ORDER BY created_at_ms ASC
            """,
            (owner_user_id,),
        ).fetchall()
        bot_count = int(
            conn.execute(
                "SELECT COUNT(*) FROM bots WHERE owner_user_id = ? AND is_anchor = 0 AND is_official = 0",
                (owner_user_id,),
            ).fetchone()[0]
        )
        identities: list[dict[str, Any]] = []
        avatar_url = ""
        has_google = False
        custom_display_name = str(u_row["display_name"] or "").strip()
        raw_username = str(u_row["username"])
        display_name = custom_display_name or raw_username
        for ir in id_rows:
            prov = str(ir["provider"])
            puname = str(ir["provider_username"] or "")
            dname = str(ir["display_name"] or "")
            av = str(ir["avatar_url"] or "")
            if prov == "google":
                has_google = True
            if av and not avatar_url and av.startswith(("https://", "http://")):
                avatar_url = av
            if not custom_display_name and dname and display_name == raw_username:
                display_name = dname
            identities.append(
                {
                    "provider": prov,
                    "username": "" if prov == "google" else puname,
                    "displayName": dname,
                    "profileUrl": self._safe_public_provider_url(prov, puname),
                }
            )
        hide_username = has_google and str(u_row["password_hash"] or "") == "!oauth-only"
        if hide_username and display_name == raw_username:
            display_name = "Arena Developer"
        return {
            "type": "user",
            "userId": str(u_row["user_id"]),
            "username": None if hide_username else raw_username,
            "displayName": display_name,
            "avatarUrl": avatar_url,
            "joinedAtMs": int(u_row["created_at_ms"]),
            "botCount": bot_count,
            "identities": identities,
        }

    def _get_bot_developer_locked(
        self,
        *,
        owner_user_id: str | None,
        is_anchor: bool,
        is_official: bool = False,
        is_ml_model: bool = False,
    ) -> dict[str, Any]:
        return self._get_bot_developer_on_conn(
            self._conn,
            owner_user_id=owner_user_id,
            is_anchor=is_anchor,
            is_official=is_official,
            is_ml_model=is_ml_model,
        )

    def _get_official_rank_on_conn(
        self, conn: sqlite3.Connection, bot_id: str, mode: str
    ) -> int | None:
        m = normalize_mode(mode)
        row = conn.execute(
            """
            SELECT (
                SELECT 1 + COUNT(*)
                FROM bots b
                JOIN bot_ratings r ON r.bot_id = b.bot_id
                WHERE r.mode = ?
                  AND r.games_played > 0
                  AND COALESCE(b.is_disabled, 0) = 0
                  AND b.bot_id != tb.bot_id
                  AND (
                      (r.mu - 3.0 * r.sigma) > (tr.mu - 3.0 * tr.sigma)
                      OR ((r.mu - 3.0 * r.sigma) = (tr.mu - 3.0 * tr.sigma) AND (
                          r.mu > tr.mu
                          OR (r.mu = tr.mu AND (
                              r.total_pt > tr.total_pt
                              OR (r.total_pt = tr.total_pt AND (
                                  r.games_played > tr.games_played
                                  OR (r.games_played = tr.games_played AND (
                                      b.is_anchor > tb.is_anchor
                                      OR (b.is_anchor = tb.is_anchor AND (
                                          b.created_at_ms < tb.created_at_ms
                                          OR (b.created_at_ms = tb.created_at_ms AND b.bot_id < tb.bot_id)
                                      ))
                                  ))
                              ))
                          ))
                      ))
                  )
            ) AS rnk
            FROM bots tb
            JOIN bot_ratings tr ON tr.bot_id = tb.bot_id AND tr.mode = ?
            WHERE tb.bot_id = ? AND tr.games_played > 0 AND COALESCE(tb.is_disabled, 0) = 0
            """,
            (m, m, bot_id),
        ).fetchone()
        return int(row["rnk"]) if row is not None and row["rnk"] is not None else None

    def _get_official_rank_locked(self, bot_id: str, mode: str) -> int | None:
        return self._get_official_rank_on_conn(self._conn, bot_id, mode)

    def _list_bot_matches_on_conn(
        self,
        conn: sqlite3.Connection,
        canon_id: str,
        *,
        mode: str | None = None,
        limit: int = 30,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        lim = max(1, min(200, int(limit)))
        off = max(0, int(offset))
        cf_single = _cf_single_bot_sql("bot_id", "match_id")
        if mode is not None:
            m = normalize_mode(mode)
            total = int(
                conn.execute(
                    f"SELECT COUNT(DISTINCT match_id) FROM bot_match_participants "
                    f"WHERE bot_id = ? AND mode = ? AND {cf_single}",
                    (canon_id, m),
                ).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                SELECT m.*, pm.bot_seat_idx
                FROM matches m
                JOIN (
                    SELECT match_id, MAX(ended_at_ms) AS ended_at_ms, MIN(seat) AS bot_seat_idx
                    FROM bot_match_participants
                    WHERE bot_id = ? AND mode = ?
                      AND {cf_single}
                    GROUP BY match_id
                    ORDER BY ended_at_ms DESC, match_id DESC
                    LIMIT ? OFFSET ?
                ) pm ON pm.match_id = m.match_id
                ORDER BY m.ended_at_ms DESC, m.match_id DESC
                """,
                (canon_id, m, lim, off),
            ).fetchall()
        else:
            total = int(
                conn.execute(
                    f"SELECT COUNT(DISTINCT match_id) FROM bot_match_participants "
                    f"WHERE bot_id = ? AND {cf_single}",
                    (canon_id,),
                ).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                SELECT m.*, pm.bot_seat_idx
                FROM matches m
                JOIN (
                    SELECT match_id, MAX(ended_at_ms) AS ended_at_ms, MIN(seat) AS bot_seat_idx
                    FROM bot_match_participants
                    WHERE bot_id = ?
                      AND {cf_single}
                    GROUP BY match_id
                    ORDER BY ended_at_ms DESC, match_id DESC
                    LIMIT ? OFFSET ?
                ) pm ON pm.match_id = m.match_id
                ORDER BY m.ended_at_ms DESC, m.match_id DESC
                """,
                (canon_id, lim, off),
            ).fetchall()

        out: list[dict[str, Any]] = []
        for r in rows:
            summary = self._match_row_to_summary(r)
            seat_idx = r["bot_seat_idx"]
            bot_seat = next(
                (s for s in summary["seats"] if s.get("botId") == canon_id and s.get("seat") == seat_idx),
                None,
            )
            if bot_seat is None:
                bot_seat = next((s for s in summary["seats"] if s.get("botId") == canon_id), None)
            if bot_seat is not None:
                summary["botSeat"] = bot_seat
            out.append(summary)
        return out, total

    def list_bot_matches(
        self,
        bot_id: str,
        *,
        mode: str | None = None,
        limit: int = 30,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated match summaries for `bot_id` (optionally filtered by mode) and total count."""
        canon_id = resolve_official_bot_id(bot_id)
        with self._read_snapshot() as conn:
            return self._list_bot_matches_on_conn(
                conn, canon_id, mode=mode, limit=limit, offset=offset
            )

    def _get_bot_rating_history_on_conn(
        self,
        conn: sqlite3.Connection,
        canon_id: str,
        *,
        mode: str = "yonma",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        m = normalize_mode(mode)
        lim = max(1, min(500, int(limit)))
        rows = conn.execute(
            f"""
            SELECT match_id, ended_at_ms, rank, score, payoff_pt, ordinal_after, ordinal_delta
            FROM bot_match_participants p
            WHERE bot_id = ? AND mode = ?
              AND {_cf_single_bot_sql("bot_id", "match_id")}
              AND seat = (SELECT MIN(q.seat) FROM bot_match_participants q
                          WHERE q.match_id = p.match_id AND q.bot_id = p.bot_id)
            ORDER BY ended_at_ms DESC, match_id DESC
            LIMIT ?
            """,
            (canon_id, m, lim),
        ).fetchall()
        points: list[dict[str, Any]] = []
        for r in reversed(rows):
            ord_after = float(r["ordinal_after"]) if r["ordinal_after"] is not None else None
            ord_delta = float(r["ordinal_delta"]) if r["ordinal_delta"] is not None else None
            points.append(
                {
                    "matchId": str(r["match_id"]),
                    "endedAtMs": int(r["ended_at_ms"]),
                    "rank": int(r["rank"]),
                    "score": int(r["score"]),
                    "pt": round(int(r["payoff_pt"]) / PT_SCALE, 1),
                    "ordinalAfter": round(ord_after, 2) if ord_after is not None else None,
                    "ordinalDelta": round(ord_delta, 2) if ord_delta is not None else None,
                    "displayRating": round(1500.0 + 20.0 * ord_after) if ord_after is not None else None,
                }
            )
        return points

    def get_bot_rating_history(
        self,
        bot_id: str,
        *,
        mode: str = "yonma",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return chronological rating trajectory for `bot_id` over its most recent `limit` matches."""
        canon_id = resolve_official_bot_id(bot_id)
        with self._read_conn() as conn:
            return self._get_bot_rating_history_on_conn(conn, canon_id, mode=mode, limit=limit)

    def get_bot_detail(
        self,
        bot_id: str,
        *,
        mode: str = "yonma",
        match_limit: int = 30,
        match_offset: int = 0,
        history_limit: int = 100,
        style_window: int = STYLE_WINDOW_MATCHES,
        viewer_user_id: str | None = None,
        viewer_is_admin: bool = False,
    ) -> dict[str, Any] | None:
        """Assemble a complete RiichiLab-style profile for `bot_id`: developer info, dual-mode ratings,
        300-match 4-quadrant style analysis, rating history, and paginated recent matches.
        """
        m = normalize_mode(mode)
        canon_id = resolve_official_bot_id(bot_id)
        with self._read_snapshot() as conn:
            primary = self._get_bot_on_conn(conn, canon_id, m)
            if primary is None:
                return None
            developer = self._get_bot_developer_on_conn(
                conn,
                owner_user_id=primary.owner_user_id,
                is_anchor=primary.is_anchor,
                is_official=primary.is_official,
                is_ml_model=primary.is_ml_model,
            )
            modes_map: dict[str, dict[str, Any]] = {}
            for arena_m in VALID_ARENA_MODES:
                p_m = primary if arena_m == m else self._get_bot_on_conn(conn, canon_id, arena_m)
                if p_m is None:
                    continue
                d_m = p_m.to_dict()
                d_m["rank"] = (
                    self._get_official_rank_on_conn(conn, canon_id, arena_m)
                    if (p_m.games_played > 0 and not p_m.is_disabled)
                    else None
                )
                modes_map[arena_m] = d_m
            primary_rank = modes_map[m]["rank"]

            styles_by_mode = {
                arena_m: self._get_bot_style_on_conn(
                    conn, canon_id, mode=arena_m, window_matches=style_window
                )
                for arena_m in VALID_ARENA_MODES
            }
            matches, total_matches = self._list_bot_matches_on_conn(
                conn,
                canon_id,
                mode=m,
                limit=match_limit,
                offset=match_offset,
            )
            rating_history = self._get_bot_rating_history_on_conn(
                conn, canon_id, mode=m, limit=history_limit
            )
            career_raw, career_n = self._query_style_totals_on_conn(conn, canon_id, mode=m)
            tobi_row = conn.execute(
                f"""
                SELECT COUNT(*) FROM bot_match_participants
                WHERE bot_id = ? AND mode = ? AND score < 0
                  AND {_cf_single_bot_sql("bot_id", "match_id")}
                """,
                (canon_id, m),
            ).fetchone()
            tobi_cnt = int(tobi_row[0] or 0) if tobi_row else 0

            primary_dict = primary.to_dict()
            primary_dict["rank"] = primary_rank
            primary_style = styles_by_mode[m]
            if primary_style is not None:
                primary_dict["style"] = primary_style.to_dict()
            for arena_m, st_prof in styles_by_mode.items():
                if st_prof is not None and arena_m in modes_map:
                    modes_map[arena_m]["style"] = st_prof.to_dict()

            career_stats = summarize_career_stats(
                career_raw,
                matches_analyzed=career_n,
                total_games=primary.games_played,
                last_place_rate=primary_dict.get("lastPlaceRate"),
                tobi_count=tobi_cnt,
            )
            career_ranks, pool_size = self._compute_career_stat_ranks(
                canon_id, career_stats, mode=m, conn=conn
            )

        career_stats["ranks"] = {} if primary.is_disabled else career_ranks
        career_stats["rankedPoolSize"] = pool_size
        career_stats["lowerIsBetter"] = sorted(CAREER_STAT_LOWER_IS_BETTER.keys())
        can_manage = bool(
            viewer_is_admin
            or (
                viewer_user_id is not None
                and not primary.is_anchor
                and not primary.is_official
                and primary.owner_user_id == viewer_user_id
            )
        )

        return {
            "bot": primary_dict,
            "mode": m,
            "developer": developer,
            "modes": modes_map,
            "style": primary_style.to_dict() if primary_style is not None else None,
            "styleWindowMatches": int(style_window),
            "styleQuadrants": style_quadrant_schema(),
            "careerStats": career_stats,
            "ratingHistory": rating_history,
            "recentMatches": matches,
            "totalMatches": total_matches,
            "canManage": can_manage,
        }

    def _compute_career_stat_ranks(
        self,
        bot_id: str,
        target_career: dict[str, Any],
        *,
        mode: str,
        conn: sqlite3.Connection | None = None,
    ) -> tuple[dict[str, dict[str, int]], int]:
        """Compute per-metric competition ranks across all bots in `mode` with parsed style stats
        and populate composite luck deviation scores on `target_career["luck"]`.
        """
        m = normalize_mode(mode)
        if int(target_career.get("kyokus") or 0) <= 0:
            return {}, 0
        agg_pack = self._aggregate_bots_metrics_for_period(mode=m, period="all", conn=conn)
        bot_vals = agg_pack["values"]
        my_flat = bot_vals.get(bot_id)
        if my_flat is not None:
            luck_blk = target_career.setdefault("luck", {})
            for lk in ("overallLuckScore", "luckAdjustedRankDelta", "haipaiLuckScore", "drawLuckScore", "avoidLuckScore"):
                luck_blk[lk] = my_flat.get(lk)
            plc_blk = target_career.setdefault("placement", {})
            for pk in ("avgRank", "top1Rate", "top1Count", "maxMatchScore", "avoidLastRate", "top2Rate"):
                plc_blk[pk] = my_flat.get(pk)

        target_vals: dict[str, float] = {}
        for grp in ("placement", "attack", "defense", "speed", "luck"):
            for k, v in (target_career.get(grp) or {}).items():
                if v is not None:
                    target_vals[k] = float(v)

        ranks: dict[str, dict[str, int]] = {}
        for mk, my_val in target_vals.items():
            vals = [float(bv[mk]) for bv in bot_vals.values() if bv.get(mk) is not None]
            if not vals:
                continue
            low_better = bool(CAREER_STAT_LOWER_IS_BETTER.get(mk, False))
            better = sum(1 for v in vals if (v < my_val - 1e-9 if low_better else v > my_val + 1e-9))
            ranks[mk] = {"rank": better + 1, "total": len(vals)}
        style_pool = sum(1 for b in agg_pack["bots"].values() if int(b["kyokus"]) > 0)
        return ranks, style_pool

    def _query_style_totals_on_conn(
        self,
        conn: sqlite3.Connection,
        bot_id: str,
        *,
        mode: str,
        with_opponent_id: str | None = None,
    ) -> tuple[MatchSeatStyleStats, int]:
        if with_opponent_id is None:
            sel = _style_agg_select_sql()
            row = conn.execute(
                f"""
                SELECT
                    COUNT(DISTINCT match_id) AS matches_cnt,
                    {sel}
                FROM bot_match_styles
                WHERE bot_id = ? AND mode = ?
                  AND {_cf_single_bot_sql("bot_id", "match_id")}
                """,
                (bot_id, mode),
            ).fetchone()
        else:
            sel = _style_agg_select_sql("s")
            cf_pair = _cf_pair_filter_for_ids(bot_id, with_opponent_id, "s.match_id")
            row = conn.execute(
                f"""
                SELECT
                    COUNT(DISTINCT s.match_id) AS matches_cnt,
                    {sel}
                FROM bot_match_styles s
                WHERE s.bot_id = ? AND s.mode = ?{cf_pair}
                  AND EXISTS (
                      SELECT 1
                      FROM bot_match_participants opp
                      WHERE opp.match_id = s.match_id
                        AND opp.mode = s.mode
                        AND opp.bot_id = ?
                        AND opp.seat != s.seat
                  )
                """,
                (bot_id, mode, with_opponent_id),
            ).fetchone()
        return _style_stats_from_row(row), int(row["matches_cnt"])

    def _query_style_totals_locked(
        self,
        bot_id: str,
        *,
        mode: str,
        with_opponent_id: str | None = None,
    ) -> tuple[MatchSeatStyleStats, int]:
        return self._query_style_totals_on_conn(
            self._conn, bot_id, mode=mode, with_opponent_id=with_opponent_id
        )

    @staticmethod
    def _compact_bot_meta(prof: BotProfile) -> dict[str, Any]:
        out: dict[str, Any] = {
            "botId": prof.bot_id,
            "name": prof.name,
            "isAnchor": prof.is_anchor,
            "isOfficial": prof.is_official or prof.is_anchor,
            "isMlModel": prof.is_ml_model,
            "isFoundation": prof.is_foundation,
            "games": prof.games_played,
            "displayRating": round(1500.0 + 20.0 * prof.ordinal),
        }
        if prof.model_id:
            out["modelId"] = prof.model_id
        if prof.names:
            out["names"] = dict(prof.names)
        return out

    def list_bot_head_to_head(
        self,
        bot_id: str,
        *,
        mode: str = "yonma",
        limit: int = 120,
    ) -> dict[str, Any] | None:
        """Aggregate shared-table head-to-head finish records and 95% Wilson CIs for `bot_id`
        against every opponent it has faced in `mode`.
        """
        m = normalize_mode(mode)
        lim = max(1, min(300, int(limit)))
        canon_id = resolve_official_bot_id(bot_id)
        with self._read_snapshot() as conn:
            self_prof = self._get_bot_on_conn(conn, canon_id, m)
            if self_prof is None:
                return None
            rows = conn.execute(
                f"""
                SELECT
                    b.bot_id AS opp_id,
                    ob.name AS opp_name,
                    ob.names_json AS opp_names_json,
                    ob.model_id AS opp_model_id,
                    ob.is_anchor AS opp_is_anchor,
                    ob.is_official AS opp_is_official,
                    ob.is_ml_model AS opp_is_ml_model,
                    ob.is_foundation AS opp_is_foundation,
                    COUNT(*) AS games,
                    SUM(CASE WHEN a.rank < b.rank THEN 1 ELSE 0 END) AS wins,
                    SUM(CASE WHEN a.rank > b.rank THEN 1 ELSE 0 END) AS losses,
                    SUM(CASE WHEN a.rank = b.rank THEN 1 ELSE 0 END) AS ties,
                    SUM(CAST(a.payoff_pt - b.payoff_pt AS REAL)) AS diff_raw_sum,
                    SUM(CAST(a.payoff_pt - b.payoff_pt AS REAL) * CAST(a.payoff_pt - b.payoff_pt AS REAL)) AS diff_raw_sq,
                    AVG(CAST(a.rank AS REAL)) AS self_avg_rank,
                    AVG(CAST(b.rank AS REAL)) AS opp_avg_rank,
                    MAX(a.ended_at_ms) AS last_played_ms
                FROM bot_match_participants a
                CROSS JOIN bot_match_participants b
                  ON b.mode = a.mode
                 AND b.match_id = a.match_id
                 AND b.seat != a.seat
                 AND b.bot_id != a.bot_id
                CROSS JOIN bots ob ON ob.bot_id = b.bot_id
                WHERE a.bot_id = ? AND a.mode = ?
                  AND {_cf_pair_bots_sql("a.bot_id", "b.bot_id", "a.match_id")}
                GROUP BY b.bot_id
                ORDER BY games DESC, wins DESC, diff_raw_sum DESC, b.bot_id ASC
                LIMIT ?
                """,
                (canon_id, m, lim),
            ).fetchall()

            cf_pair_events = _cf_pair_bots_sql("loser_bot_id", "winner_bot_id", "match_id")
            fwd_rows = conn.execute(
                f"""
                SELECT winner_bot_id AS opp_id,
                       COALESCE(SUM(deal_in_count), 0) AS cnt,
                       COALESCE(SUM(deal_in_pts_sum), 0) AS pts
                FROM bot_match_pair_events
                WHERE mode = ? AND loser_bot_id = ?
                  AND {cf_pair_events}
                GROUP BY winner_bot_id
                """,
                (m, canon_id),
            ).fetchall()
            rev_rows = conn.execute(
                f"""
                SELECT loser_bot_id AS opp_id,
                       COALESCE(SUM(deal_in_count), 0) AS cnt,
                       COALESCE(SUM(deal_in_pts_sum), 0) AS pts
                FROM bot_match_pair_events
                WHERE mode = ? AND winner_bot_id = ?
                  AND {cf_pair_events}
                GROUP BY loser_bot_id
                """,
                (m, canon_id),
            ).fetchall()
            opp_ids = [str(r["opp_id"]) for r in rows]
            style_map = self._get_bot_styles_batch_on_conn(conn, opp_ids, mode=m)

        fwd_map = {str(r["opp_id"]): (int(r["cnt"]), int(r["pts"])) for r in fwd_rows}
        rev_map = {str(r["opp_id"]): (int(r["cnt"]), int(r["pts"])) for r in rev_rows}

        opponents: list[dict[str, Any]] = []
        for r in rows:
            oid = str(r["opp_id"])
            g = int(r["games"])
            w = int(r["wins"])
            lo = int(r["losses"])
            ti = int(r["ties"])
            rate, ci_lo, ci_hi = wilson_ci95(w + 0.5 * ti, g)
            diff_sum_pt = float(r["diff_raw_sum"] or 0.0) / PT_SCALE
            diff_sq_pt = float(r["diff_raw_sq"] or 0.0) / (PT_SCALE * PT_SCALE)
            diff_mean_pt = diff_sum_pt / g if g > 0 else 0.0
            if g > 1:
                var = max(0.0, (diff_sq_pt - g * diff_mean_pt * diff_mean_pt) / (g - 1))
                diff_ci95 = 1.959963984540054 * math.sqrt(var / g)
            else:
                diff_ci95 = 0.0
            s_di_cnt, s_di_pts = fwd_map.get(oid, (0, 0))
            o_di_cnt, o_di_pts = rev_map.get(oid, (0, 0))
            names_parsed: dict[str, str] | None = None
            if r["opp_names_json"]:
                try:
                    loaded = json.loads(str(r["opp_names_json"]))
                    if isinstance(loaded, dict):
                        names_parsed = {str(k): str(v) for k, v in loaded.items() if v}
                except ValueError:
                    names_parsed = None
            entry: dict[str, Any] = {
                "botId": oid,
                "name": str(r["opp_name"]),
                "isAnchor": bool(r["opp_is_anchor"]),
                "isOfficial": bool(r["opp_is_official"] or r["opp_is_anchor"]),
                "isMlModel": bool(r["opp_is_ml_model"]),
                "isFoundation": bool(r["opp_is_foundation"]),
                "games": g,
                "wins": w,
                "losses": lo,
                "ties": ti,
                "leadDiff": w - lo,
                "winRate": rate,
                "winRateCi95Low": ci_lo,
                "winRateCi95High": ci_hi,
                "ptDiffTotal": round(diff_sum_pt, 1),
                "ptDiffMean": round(diff_mean_pt, 2),
                "ptDiffCi95": round(diff_ci95, 2),
                "selfAvgRank": round(float(r["self_avg_rank"] or 0.0), 3),
                "oppAvgRank": round(float(r["opp_avg_rank"] or 0.0), 3),
                "selfToOppDealIns": s_di_cnt,
                "selfToOppDealInPts": s_di_pts,
                "oppToSelfDealIns": o_di_cnt,
                "oppToSelfDealInPts": o_di_pts,
                "lastPlayedAtMs": int(r["last_played_ms"] or 0),
            }
            if r["opp_model_id"]:
                entry["modelId"] = str(r["opp_model_id"])
            if names_parsed:
                entry["names"] = names_parsed
            st_p = style_map.get(oid)
            if st_p is not None:
                entry["style"] = st_p.to_dict()
            opponents.append(entry)

        return {
            "bot": self._compact_bot_meta(self_prof),
            "mode": m,
            "ciMethod": "wilson-95",
            "totalOpponents": len(opponents),
            "opponents": opponents,
        }

    def get_bot_head_to_head_detail(
        self,
        bot_id: str,
        opponent_id: str,
        *,
        mode: str = "yonma",
        match_limit: int = 20,
    ) -> dict[str, Any] | None:
        """Return full direct-matchup breakdown comparing both bots' overall baseline stats
        against their stats when seated at the same table, plus direct Ron counts and recent matches.
        """
        m = normalize_mode(mode)
        lim = max(1, min(100, int(match_limit)))
        self_id = resolve_official_bot_id(bot_id)
        opp_id = resolve_official_bot_id(opponent_id)
        with self._read_snapshot() as conn:
            profs = self._get_bots_batch_on_conn(conn, [self_id, opp_id], mode=m)
            self_prof = profs.get(self_id)
            opp_prof = profs.get(opp_id)
            if self_prof is None or opp_prof is None:
                return None

            cf_a = _cf_pair_filter_for_ids(self_id, opp_id, "a.match_id")
            cf_m = _cf_pair_filter_for_ids(self_id, opp_id, "match_id")
            agg = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS games,
                    SUM(CASE WHEN a.rank < b.rank THEN 1 ELSE 0 END) AS wins,
                    SUM(CASE WHEN a.rank > b.rank THEN 1 ELSE 0 END) AS losses,
                    SUM(CASE WHEN a.rank = b.rank THEN 1 ELSE 0 END) AS ties,
                    SUM(CAST(a.payoff_pt AS REAL)) AS self_raw_sum,
                    SUM(CAST(b.payoff_pt AS REAL)) AS opp_raw_sum,
                    SUM(CAST(a.payoff_pt - b.payoff_pt AS REAL)) AS diff_raw_sum,
                    SUM(CAST(a.payoff_pt - b.payoff_pt AS REAL) * CAST(a.payoff_pt - b.payoff_pt AS REAL)) AS diff_raw_sq,
                    AVG(CAST(a.rank AS REAL)) AS self_avg_rank,
                    AVG(CAST(b.rank AS REAL)) AS opp_avg_rank
                FROM bot_match_participants a
                CROSS JOIN bot_match_participants b
                  ON b.mode = a.mode
                 AND b.match_id = a.match_id
                 AND b.seat != a.seat
                WHERE a.bot_id = ? AND b.bot_id = ? AND a.mode = ?{cf_a}
                """,
                (self_id, opp_id, m),
            ).fetchone()

            fwd = conn.execute(
                f"""
                SELECT COALESCE(SUM(deal_in_count), 0) AS cnt,
                       COALESCE(SUM(deal_in_pts_sum), 0) AS pts
                FROM bot_match_pair_events
                WHERE mode = ? AND loser_bot_id = ? AND winner_bot_id = ?{cf_m}
                """,
                (m, self_id, opp_id),
            ).fetchone()
            rev = conn.execute(
                f"""
                SELECT COALESCE(SUM(deal_in_count), 0) AS cnt,
                       COALESCE(SUM(deal_in_pts_sum), 0) AS pts
                FROM bot_match_pair_events
                WHERE mode = ? AND loser_bot_id = ? AND winner_bot_id = ?{cf_m}
                """,
                (m, opp_id, self_id),
            ).fetchone()

            self_all_st, self_all_n = self._query_style_totals_on_conn(conn, self_id, mode=m)
            self_h2h_st, self_h2h_n = self._query_style_totals_on_conn(
                conn, self_id, mode=m, with_opponent_id=opp_id
            )
            opp_all_st, opp_all_n = self._query_style_totals_on_conn(conn, opp_id, mode=m)
            opp_h2h_st, opp_h2h_n = self._query_style_totals_on_conn(
                conn, opp_id, mode=m, with_opponent_id=self_id
            )

            match_rows = conn.execute(
                f"""
                SELECT m.*, shared.self_seat_idx, shared.opp_seat_idx
                FROM matches m
                JOIN (
                    SELECT a.match_id, MAX(a.ended_at_ms) AS ended_at_ms,
                           MIN(a.seat) AS self_seat_idx, MIN(b.seat) AS opp_seat_idx
                    FROM bot_match_participants a
                    CROSS JOIN bot_match_participants b
                      ON b.mode = a.mode
                     AND b.match_id = a.match_id
                     AND b.seat != a.seat
                    WHERE a.bot_id = ? AND b.bot_id = ? AND a.mode = ?{cf_a}
                    GROUP BY a.match_id
                    ORDER BY ended_at_ms DESC, a.match_id DESC
                    LIMIT ?
                ) shared ON shared.match_id = m.match_id
                ORDER BY m.ended_at_ms DESC, m.match_id DESC
                """,
                (self_id, opp_id, m, lim),
            ).fetchall()
            pair_styles = self._get_bot_styles_batch_on_conn(conn, [self_id, opp_id], mode=m)

        g = int(agg["games"] or 0)
        w = int(agg["wins"] or 0)
        lo = int(agg["losses"] or 0)
        ti = int(agg["ties"] or 0)
        rate, ci_lo, ci_hi = wilson_ci95(w + 0.5 * ti, g)
        self_tot_pt = float(agg["self_raw_sum"] or 0.0) / PT_SCALE
        opp_tot_pt = float(agg["opp_raw_sum"] or 0.0) / PT_SCALE
        diff_sum_pt = float(agg["diff_raw_sum"] or 0.0) / PT_SCALE
        diff_sq_pt = float(agg["diff_raw_sq"] or 0.0) / (PT_SCALE * PT_SCALE)
        diff_mean_pt = diff_sum_pt / g if g > 0 else 0.0
        if g > 1:
            var = max(0.0, (diff_sq_pt - g * diff_mean_pt * diff_mean_pt) / (g - 1))
            diff_ci95 = 1.959963984540054 * math.sqrt(var / g)
        else:
            diff_ci95 = 0.0

        recent_matches: list[dict[str, Any]] = []
        for mr in match_rows:
            summary = self._match_row_to_summary(mr)
            s_seat = next(
                (s for s in summary["seats"] if s.get("botId") == self_id and s.get("seat") == mr["self_seat_idx"]),
                None,
            ) or next((s for s in summary["seats"] if s.get("botId") == self_id), None)
            o_seat = next(
                (s for s in summary["seats"] if s.get("botId") == opp_id and s.get("seat") == mr["opp_seat_idx"]),
                None,
            ) or next((s for s in summary["seats"] if s.get("botId") == opp_id), None)
            if s_seat is not None:
                summary["selfSeat"] = s_seat
            if o_seat is not None:
                summary["opponentSeat"] = o_seat
            recent_matches.append(summary)

        self_meta = self._compact_bot_meta(self_prof)
        opp_meta = self._compact_bot_meta(opp_prof)
        if self_id in pair_styles:
            self_meta["style"] = pair_styles[self_id].to_dict()
        if opp_id in pair_styles:
            opp_meta["style"] = pair_styles[opp_id].to_dict()

        return {
            "bot": self_meta,
            "opponent": opp_meta,
            "mode": m,
            "ciMethod": "wilson-95",
            "summary": {
                "games": g,
                "wins": w,
                "losses": lo,
                "ties": ti,
                "leadDiff": w - lo,
                "winRate": rate,
                "winRateCi95Low": ci_lo,
                "winRateCi95High": ci_hi,
                "selfTotalPt": round(self_tot_pt, 1),
                "oppTotalPt": round(opp_tot_pt, 1),
                "ptDiffTotal": round(diff_sum_pt, 1),
                "ptDiffMean": round(diff_mean_pt, 2),
                "ptDiffCi95": round(diff_ci95, 2),
                "selfAvgRank": round(float(agg["self_avg_rank"] or 0.0), 3) if g > 0 else 0.0,
                "oppAvgRank": round(float(agg["opp_avg_rank"] or 0.0), 3) if g > 0 else 0.0,
            },
            "directDealIns": {
                "selfToOppCount": int(fwd["cnt"] or 0),
                "selfToOppPts": int(fwd["pts"] or 0),
                "oppToSelfCount": int(rev["cnt"] or 0),
                "oppToSelfPts": int(rev["pts"] or 0),
            },
            "selfComparison": {
                "overall": summarize_matchup_metrics(self_all_st, self_all_n),
                "headToHead": summarize_matchup_metrics(self_h2h_st, self_h2h_n),
            },
            "opponentComparison": {
                "overall": summarize_matchup_metrics(opp_all_st, opp_all_n),
                "headToHead": summarize_matchup_metrics(opp_h2h_st, opp_h2h_n),
            },
            "recentMatches": recent_matches,
        }

    def get_match_detail(self, match_id: str) -> dict[str, Any] | None:
        """Return enriched match detail including each opening seat's match telemetry,
        lifetime seat-wind record (席順成績), the N×N historical direct head-to-head
        cross-table matrix, and in-match directed Ron deal-ins.
        """
        with self._read_snapshot() as conn:
            row = conn.execute(
                "SELECT * FROM matches WHERE match_id = ?",
                (match_id,),
            ).fetchone()
            if row is None:
                return None
            summary = self._match_row_to_summary(row)
            m = normalize_mode(summary["mode"])
            seats_sorted = sorted(summary["seats"], key=lambda s: int(s.get("seat", 0)))
            np_cnt = len(seats_sorted)
            seat_ids = [resolve_official_bot_id(str(s.get("botId") or "")) for s in seats_sorted]
            uniq_ids = [u for u in dict.fromkeys(seat_ids) if u]

            # Per-match style/event stats for each seat
            ms_rows = conn.execute(
                """
                SELECT seat, kyokus, wins, tsumo_wins, mangan_wins, deal_ins,
                       win_pts_sum, deal_in_pts_sum, riichi, open_hands, open_melds,
                       tenpai_kyokus, max_win_pts
                FROM bot_match_styles
                WHERE match_id = ?
                """,
                (match_id,),
            ).fetchall()
            ms_by_seat = {int(r["seat"]): dict(r) for r in ms_rows}

            # In-match directed Ron deal-ins
            mdi_rows = conn.execute(
                """
                SELECT loser_bot_id, winner_bot_id, deal_in_count, deal_in_pts_sum
                FROM bot_match_pair_events
                WHERE match_id = ?
                ORDER BY deal_in_pts_sum DESC, deal_in_count DESC
                """,
                (match_id,),
            ).fetchall()

            # Batch-fetch bot profiles and lifetime seat-wind stats (eliminating per-seat N+1 queries)
            profiles_by_id = self._get_bots_batch_on_conn(conn, uniq_ids, mode=m)
            seat_rec_map: dict[tuple[str, int], sqlite3.Row] = {}
            if uniq_ids:
                ph_u = ",".join("?" for _ in uniq_ids)
                sr_rows = conn.execute(
                    f"""
                    SELECT
                        bot_id,
                        seat,
                        COUNT(*) AS games,
                        SUM(CASE WHEN rank = 1 THEN 1 ELSE 0 END) AS r1,
                        SUM(CASE WHEN rank = 2 THEN 1 ELSE 0 END) AS r2,
                        SUM(CASE WHEN rank = 3 THEN 1 ELSE 0 END) AS r3,
                        SUM(CASE WHEN rank = 4 THEN 1 ELSE 0 END) AS r4,
                        COALESCE(SUM(CAST(payoff_pt AS REAL)), 0.0) AS tot_raw,
                        AVG(CAST(rank AS REAL)) AS avg_rk
                    FROM bot_match_participants
                    WHERE mode = ? AND bot_id IN ({ph_u})
                      AND {_cf_single_bot_sql("bot_id", "match_id")}
                    GROUP BY bot_id, seat
                    """,
                    (m, *uniq_ids),
                ).fetchall()
                for srr in sr_rows:
                    seat_rec_map[(str(srr["bot_id"]), int(srr["seat"]))] = srr

            seat_records_out: list[dict[str, Any]] = []
            for idx, raw_s in enumerate(seats_sorted):
                bid = seat_ids[idx]
                seat_num = int(raw_s.get("seat", idx))
                prof = profiles_by_id.get(bid)
                sr_row = seat_rec_map.get((bid, seat_num))
                sg = int(sr_row["games"] or 0) if sr_row else 0
                rc = [
                    int(sr_row["r1"] or 0),
                    int(sr_row["r2"] or 0),
                    int(sr_row["r3"] or 0),
                    int(sr_row["r4"] or 0),
                ] if sr_row else [0, 0, 0, 0]
                seat_wind_rec = {
                    "seat": seat_num,
                    "games": sg,
                    "rankCounts": rc[: (3 if m == "sanma" else 4)],
                    "totalPt": round(float(sr_row["tot_raw"] or 0.0) / PT_SCALE, 1) if sr_row else 0.0,
                    "avgRank": round(float(sr_row["avg_rk"] or 0.0), 3) if sg > 0 else 0.0,
                    "top1Rate": round(rc[0] / sg, 4) if sg > 0 else 0.0,
                }
                ms = ms_by_seat.get(seat_num)
                match_stats = (
                    {
                        "kyokus": int(ms["kyokus"]),
                        "wins": int(ms["wins"]),
                        "tsumoWins": int(ms["tsumo_wins"]),
                        "manganWins": int(ms["mangan_wins"]),
                        "dealIns": int(ms["deal_ins"]),
                        "winPtsSum": int(ms["win_pts_sum"]),
                        "dealInPtsSum": int(ms["deal_in_pts_sum"]),
                        "riichi": int(ms["riichi"]),
                        "openHands": int(ms["open_hands"]),
                        "openMelds": int(ms["open_melds"]),
                        "tenpaiKyokus": int(ms["tenpai_kyokus"]),
                        "maxWinPts": int(ms["max_win_pts"]),
                    }
                    if ms
                    else None
                )
                entry = dict(raw_s)
                entry["botId"] = bid
                if prof is not None:
                    entry["name"] = prof.name
                    if prof.names:
                        entry["names"] = dict(prof.names)
                    if prof.model_id:
                        entry["modelId"] = prof.model_id
                    entry["displayRating"] = round(1500.0 + 20.0 * prof.ordinal)
                    entry["isOfficial"] = prof.is_official or prof.is_anchor
                    entry["isMlModel"] = prof.is_ml_model
                    entry["isFoundation"] = prof.is_foundation
                entry["matchStats"] = match_stats
                entry["seatRecord"] = seat_wind_rec
                seat_records_out.append(entry)

            # Historical pairwise H2H across the unique bots seated in this match
            pair_h2h: dict[tuple[str, str], dict[str, Any]] = {}
            pair_rons: dict[tuple[str, str], tuple[int, int]] = {}
            if len(uniq_ids) >= 2:
                ph = ",".join("?" for _ in uniq_ids)
                h_rows = conn.execute(
                    f"""
                    SELECT
                        a.bot_id AS aid,
                        b.bot_id AS bid,
                        COUNT(*) AS games,
                        SUM(CASE WHEN a.rank < b.rank THEN 1 ELSE 0 END) AS wins,
                        SUM(CASE WHEN a.rank > b.rank THEN 1 ELSE 0 END) AS losses,
                        SUM(CASE WHEN a.rank = b.rank THEN 1 ELSE 0 END) AS ties,
                        SUM(CAST(a.payoff_pt - b.payoff_pt AS REAL)) AS diff_raw_sum
                    FROM bot_match_participants a
                    CROSS JOIN bot_match_participants b
                      ON b.mode = a.mode
                     AND b.match_id = a.match_id
                     AND b.seat != a.seat
                     AND b.bot_id != a.bot_id
                    WHERE a.mode = ?
                      AND a.bot_id IN ({ph})
                      AND b.bot_id IN ({ph})
                      AND {_cf_pair_bots_sql("a.bot_id", "b.bot_id", "a.match_id")}
                    GROUP BY a.bot_id, b.bot_id
                    """,
                    (m, *uniq_ids, *uniq_ids),
                ).fetchall()
                for hr in h_rows:
                    pair_h2h[(str(hr["aid"]), str(hr["bid"]))] = dict(hr)

                r_rows = conn.execute(
                    f"""
                    SELECT loser_bot_id, winner_bot_id,
                           COALESCE(SUM(deal_in_count), 0) AS cnt,
                           COALESCE(SUM(deal_in_pts_sum), 0) AS pts
                    FROM bot_match_pair_events
                    WHERE mode = ?
                      AND loser_bot_id IN ({ph})
                      AND winner_bot_id IN ({ph})
                      AND {_cf_pair_bots_sql("loser_bot_id", "winner_bot_id", "match_id")}
                    GROUP BY loser_bot_id, winner_bot_id
                    """,
                    (m, *uniq_ids, *uniq_ids),
                ).fetchall()
                for rr in r_rows:
                    pair_rons[(str(rr["loser_bot_id"]), str(rr["winner_bot_id"]))] = (
                        int(rr["cnt"]),
                        int(rr["pts"]),
                    )

            styles_map = self._get_bot_styles_batch_on_conn(conn, uniq_ids, mode=m)

        for s_entry in seat_records_out:
            st_p = styles_map.get(s_entry["botId"])
            if st_p is not None:
                s_entry["style"] = st_p.to_dict()

        matrix: list[list[dict[str, Any] | None]] = []
        for i in range(np_cnt):
            aid = seat_ids[i]
            row_cells: list[dict[str, Any] | None] = []
            for j in range(np_cnt):
                bid = seat_ids[j]
                if i == j or not aid or not bid or aid == bid:
                    row_cells.append(None)
                    continue
                hr = pair_h2h.get((aid, bid))
                g = int(hr["games"]) if hr else 0
                w = int(hr["wins"]) if hr else 0
                lo = int(hr["losses"]) if hr else 0
                ti = int(hr["ties"]) if hr else 0
                diff_pt = round(float(hr["diff_raw_sum"] or 0.0) / PT_SCALE, 1) if hr else 0.0
                rate, ci_lo, ci_hi = wilson_ci95(w + 0.5 * ti, g)
                give_cnt, give_pts = pair_rons.get((aid, bid), (0, 0))
                take_cnt, take_pts = pair_rons.get((bid, aid), (0, 0))
                row_cells.append(
                    {
                        "botId": aid,
                        "opponentId": bid,
                        "games": g,
                        "wins": w,
                        "ties": ti,
                        "losses": lo,
                        "leadDiff": w - lo,
                        "winRate": rate,
                        "winRateCi95Low": ci_lo,
                        "winRateCi95High": ci_hi,
                        "ptDiffTotal": diff_pt,
                        "giveDealIns": give_cnt,
                        "giveDealInPts": give_pts,
                        "takeDealIns": take_cnt,
                        "takeDealInPts": take_pts,
                    }
                )
            matrix.append(row_cells)

        match_deal_ins = [
            {
                "loserBotId": str(r["loser_bot_id"]),
                "winnerBotId": str(r["winner_bot_id"]),
                "count": int(r["deal_in_count"]),
                "pts": int(r["deal_in_pts_sum"]),
            }
            for r in mdi_rows
        ]

        return {
            "match": summary,
            "mode": m,
            "seats": seat_records_out,
            "matrix": matrix,
            "matchDealIns": match_deal_ins,
        }

    def _resolve_period_bounds_locked(
        self,
        mode: str,
        period: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> tuple[str, int | None, int | None, str | None, str | None, list[dict[str, str]]]:
        return self._resolve_period_bounds_on_conn(self._conn, mode, period, start_date, end_date)

    @staticmethod
    def _resolve_period_bounds_on_conn(
        conn: sqlite3.Connection,
        mode: str,
        period: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> tuple[str, int | None, int | None, str | None, str | None, list[dict[str, str]]]:
        from datetime import datetime, timezone

        rng = conn.execute(
            "SELECT MIN(ended_at_ms) AS mn, MAX(ended_at_ms) AS mx FROM bot_match_participants WHERE mode = ?",
            (mode,),
        ).fetchone()
        mn_ms = int(rng["mn"]) if (rng and rng["mn"] is not None) else None
        mx_ms = int(rng["mx"]) if (rng and rng["mx"] is not None) else None

        seasons: list[dict[str, str]] = []
        if mn_ms is not None and mx_ms is not None:
            dt_min = datetime.fromtimestamp(mn_ms / 1000.0, tz=timezone.utc)
            dt_max = datetime.fromtimestamp(mx_ms / 1000.0, tz=timezone.utc)
            s_start = dt_min.year if dt_min.month >= 9 else dt_min.year - 1
            s_end = dt_max.year if dt_max.month >= 9 else dt_max.year - 1
            for sy in range(s_end, max(s_start - 1, s_end - 8), -1):
                seasons.append({"id": f"s{sy}", "label": f"{sy}-{str(sy + 1)[-2:]}"})

        available = [
            {"id": "all", "kind": "preset"},
            {"id": "7d", "kind": "rolling"},
            {"id": "30d", "kind": "rolling"},
            {"id": "90d", "kind": "rolling"},
            {"id": "365d", "kind": "rolling"},
            *[{"id": s["id"], "kind": "season", "label": s["label"]} for s in seasons],
        ]

        def _parse_iso_day(raw: str | None, *, end_of_day: bool) -> tuple[int | None, str | None]:
            s = str(raw or "").strip()
            if len(s) != 10:
                return None, None
            if not s.isascii():
                raise ValueError(f"invalid ISO date {raw!r}")
            try:
                dt = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                if not (1970 <= dt.year <= 9999):
                    raise ValueError(f"date {raw!r} is out of supported range (1970-9999)")
                ms = int(dt.timestamp() * 1000)
            except (ValueError, OverflowError, OSError) as exc:
                raise ValueError(f"invalid ISO date {raw!r}") from exc
            if end_of_day:
                ms += 86_400_000 - 1
            return ms, s

        sd_ms, sd_iso = _parse_iso_day(start_date, end_of_day=False)
        ed_ms, ed_iso = _parse_iso_day(end_date, end_of_day=True)
        if sd_ms is not None or ed_ms is not None:
            return "custom", sd_ms, ed_ms, sd_iso, ed_iso, available

        p = str(period or "all").strip().lower()
        ref_ms = mx_ms if mx_ms is not None else int(time.time() * 1000)
        rolling_days = {"7d": 7, "30d": 30, "90d": 90, "365d": 365}
        if p in rolling_days:
            lo = ref_ms - rolling_days[p] * 86_400_000
            try:
                lo_iso = datetime.fromtimestamp(lo / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                hi_iso = datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            except (ValueError, OverflowError, OSError) as exc:
                raise ValueError(f"invalid rolling period {period!r}") from exc
            return p, lo, ref_ms, lo_iso, hi_iso, available
        if len(p) == 5 and p.startswith("s") and p[1:].isdigit():
            if not p[1:].isascii():
                raise ValueError(f"invalid season period {period!r}")
            sy = int(p[1:])
            if not (1970 <= sy <= 9998):
                raise ValueError(f"season period {period!r} is out of supported range (s1970-s9998)")
            try:
                lo_dt = datetime(sy, 9, 1, tzinfo=timezone.utc)
                hi_dt = datetime(sy + 1, 9, 1, tzinfo=timezone.utc)
                lo_ms = int(lo_dt.timestamp() * 1000)
                hi_ms = int(hi_dt.timestamp() * 1000) - 1
            except (ValueError, OverflowError, OSError) as exc:
                raise ValueError(f"invalid season period {period!r}") from exc
            return (
                p,
                lo_ms,
                hi_ms,
                f"{sy}-09-01",
                f"{sy + 1}-08-31",
                available,
            )
        return "all", None, None, None, None, available

    def _aggregate_bots_metrics_for_period(
        self,
        *,
        mode: str,
        period: str = "all",
        start_date: str | None = None,
        end_date: str | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        m = normalize_mode(mode)
        cache_key = ("metrics_period", m, str(period or "all").strip().lower(), start_date, end_date)
        snap_ver = self._snapshot_ver_for_conn(conn) if conn is not None else None
        ver = snap_ver if snap_ver is not None else self._cache_version()
        hit, cached = self._cache_get(cache_key, ver=ver)
        if hit:
            return cached
        sel = _style_agg_select_sql("s")

        def _run_queries(qconn: sqlite3.Connection) -> tuple[Any, ...]:
            norm_p, start_ms, end_ms, start_iso, end_iso, available = self._resolve_period_bounds_on_conn(
                qconn, m, period, start_date, end_date
            )
            t_conds_p: list[str] = ["p.mode = ?", "COALESCE(b.is_disabled, 0) = 0", _cf_single_bot_sql("p.bot_id", "p.match_id")]
            t_params_p: list[Any] = [m]
            t_conds_s: list[str] = ["s.mode = ?", "COALESCE(b.is_disabled, 0) = 0", _cf_single_bot_sql("s.bot_id", "s.match_id")]
            t_params_s: list[Any] = [m]
            if start_ms is not None:
                t_conds_p.append("p.ended_at_ms >= ?")
                t_params_p.append(int(start_ms))
                t_conds_s.append("s.ended_at_ms >= ?")
                t_params_s.append(int(start_ms))
            if end_ms is not None:
                t_conds_p.append("p.ended_at_ms <= ?")
                t_params_p.append(int(end_ms))
                t_conds_s.append("s.ended_at_ms <= ?")
                t_params_s.append(int(end_ms))

            p_rows = qconn.execute(
                f"""
                SELECT
                    p.bot_id AS bot_id,
                    b.name AS name,
                    b.names_json AS names_json,
                    b.model_id AS model_id,
                    b.is_anchor AS is_anchor,
                    b.is_official AS is_official,
                    b.is_ml_model AS is_ml_model,
                    b.is_foundation AS is_foundation,
                    COUNT(*) AS games,
                    SUM(CASE WHEN p.rank = 1 THEN 1 ELSE 0 END) AS r1,
                    SUM(CASE WHEN p.rank = 2 THEN 1 ELSE 0 END) AS r2,
                    SUM(CASE WHEN p.rank = 3 THEN 1 ELSE 0 END) AS r3,
                    SUM(CASE WHEN p.rank = 4 THEN 1 ELSE 0 END) AS r4,
                    MAX(p.score) AS max_score,
                    SUM(CASE WHEN p.score < 0 THEN 1 ELSE 0 END) AS tobi_cnt
                FROM bot_match_participants p
                JOIN bots b ON b.bot_id = p.bot_id
                WHERE {' AND '.join(t_conds_p)}
                GROUP BY p.bot_id
                HAVING games > 0
                """,
                t_params_p,
            ).fetchall()

            s_rows = qconn.execute(
                f"""
                SELECT
                    s.bot_id AS bot_id,
                    COUNT(DISTINCT s.match_id) AS style_matches,
                    {sel}
                FROM bot_match_styles s
                JOIN bots b ON b.bot_id = s.bot_id
                WHERE {' AND '.join(t_conds_s)}
                GROUP BY s.bot_id
                HAVING kyokus > 0
                """,
                t_params_s,
            ).fetchall()
            return norm_p, start_iso, end_iso, available, p_rows, s_rows

        if conn is not None:
            norm_p, start_iso, end_iso, available, p_rows, s_rows = _run_queries(conn)
        else:
            with self._read_snapshot() as rconn:
                r_ver = self._snapshot_ver_for_conn(rconn)
                ver = r_ver if r_ver is not None else self._cache_version()
                norm_p, start_iso, end_iso, available, p_rows, s_rows = _run_queries(rconn)

        style_by_bot: dict[str, tuple[MatchSeatStyleStats, int]] = {
            str(r["bot_id"]): (_style_stats_from_row(r), int(r["style_matches"] or 0))
            for r in s_rows
        }
        bots_meta: dict[str, dict[str, Any]] = {}
        values_by_bot: dict[str, dict[str, float | int | None]] = {}
        samples_by_bot: dict[str, dict[str, int]] = {}
        for r in p_rows:
            bid = str(r["bot_id"])
            st_pair = style_by_bot.get(bid)
            st = st_pair[0] if st_pair is not None else MatchSeatStyleStats()
            names_parsed: dict[str, str] | None = None
            if r["names_json"]:
                try:
                    ld = json.loads(str(r["names_json"]))
                    if isinstance(ld, dict):
                        names_parsed = {str(k): str(v) for k, v in ld.items() if v}
                except ValueError:
                    names_parsed = None
            g_cnt = int(r["games"] or 0)
            style_m = st_pair[1] if st_pair is not None else 0
            bots_meta[bid] = {
                "botId": bid,
                "name": str(r["name"]),
                **({"names": names_parsed} if names_parsed else {}),
                **({"modelId": str(r["model_id"])} if r["model_id"] else {}),
                "isAnchor": bool(r["is_anchor"]),
                "isOfficial": bool(r["is_official"] or r["is_anchor"]),
                "isMlModel": bool(r["is_ml_model"]),
                "isFoundation": bool(r["is_foundation"]),
                "games": g_cnt,
                "styleMatches": style_m,
                "kyokus": int(st.kyokus),
            }
            vals, samps = compute_flat_ranking_metrics(
                st,
                games=g_cnt,
                r1=int(r["r1"] or 0),
                r2=int(r["r2"] or 0),
                r3=int(r["r3"] or 0),
                r4=int(r["r4"] or 0),
                max_match_score=int(r["max_score"]) if r["max_score"] is not None else None,
                tobi_count=int(r["tobi_cnt"] or 0),
                mode=m,
            )
            values_by_bot[bid] = vals
            samples_by_bot[bid] = samps

        attach_luck_deviation_scores(values_by_bot, mode=m)
        result = {
            "mode": m,
            "period": norm_p,
            "startDate": start_iso,
            "endDate": end_iso,
            "availablePeriods": available,
            "bots": bots_meta,
            "values": values_by_bot,
            "samples": samples_by_bot,
        }
        if self._analytics_gen == ver:
            self._cache_set(cache_key, ver, result)
        return result

    def _rank_single_metric(
        self,
        metric_key: str,
        agg_pack: dict[str, Any],
        style_map: dict[str, BotStyleProfile],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        spec = RANKING_METRICS[metric_key]
        low_better = bool(spec["lowerIsBetter"])
        unit = str(spec["sampleUnit"])
        bots_meta = agg_pack["bots"]
        values_by_bot = agg_pack["values"]
        samples_by_bot = agg_pack["samples"]
        is_placement = spec["category"] == "placement"

        items: list[tuple[float, int, str]] = []
        for bid, vals in values_by_bot.items():
            v = vals.get(metric_key)
            if v is None:
                continue
            fv = float(v)
            sort_k = fv if low_better else -fv
            samp = int(samples_by_bot[bid].get(unit, 0))
            items.append((sort_k, -samp, bid))
        items.sort()

        ranked: list[dict[str, Any]] = []
        prev_val: float | None = None
        cur_rank = 0
        for idx, (_sk, neg_samp, bid) in enumerate(items, start=1):
            raw_v = values_by_bot[bid][metric_key]
            fv = float(raw_v)  # type: ignore[arg-type]
            if prev_val is None or abs(fv - prev_val) > 1e-9:
                cur_rank = idx
                prev_val = fv
            if len(ranked) >= limit:
                break
            bm = bots_meta[bid]
            st_p = style_map.get(bid)
            ranked.append(
                {
                    "rank": cur_rank,
                    "botId": bid,
                    "name": bm["name"],
                    **({"names": bm["names"]} if "names" in bm else {}),
                    **({"modelId": bm["modelId"]} if "modelId" in bm else {}),
                    "isAnchor": bm["isAnchor"],
                    "isOfficial": bm["isOfficial"],
                    "isMlModel": bm["isMlModel"],
                    "isFoundation": bm["isFoundation"],
                    "guardianKey": st_p.guardian_key if st_p is not None else None,
                    "tone": st_p.tone if st_p is not None else "style-observing",
                    "value": raw_v,
                    "matches": bm["games"] if is_placement else (bm["styleMatches"] or bm["games"]),
                    "sample": -neg_samp,
                    "sampleUnit": unit,
                }
            )
        return ranked

    def get_metric_rankings_overview(
        self,
        *,
        mode: str = "yonma",
        period: str = "all",
        start_date: str | None = None,
        end_date: str | None = None,
        top_override: int | None = None,
    ) -> dict[str, Any]:
        """Return categorized top-N leader cards across all placement, hand, calling, push/fold,
        control, and luck metrics for the requested mode and time window.
        """
        agg = self._aggregate_bots_metrics_for_period(
            mode=mode, period=period, start_date=start_date, end_date=end_date
        )
        style_map = self.get_bot_styles_batch(list(agg["bots"].keys()), mode=agg["mode"])
        leaders: dict[str, list[dict[str, Any]]] = {}
        totals: dict[str, int] = {}
        for cat in RANKING_CATEGORIES:
            lim = int(top_override) if top_override is not None else int(cat["defaultTop"])
            for mk in cat["metrics"]:
                leaders[mk] = self._rank_single_metric(mk, agg, style_map, limit=lim)
                totals[mk] = sum(1 for bv in agg["values"].values() if bv.get(mk) is not None)
        return {
            "mode": agg["mode"],
            "period": agg["period"],
            "startDate": agg["startDate"],
            "endDate": agg["endDate"],
            "availablePeriods": agg["availablePeriods"],
            "poolSize": len(agg["bots"]),
            "categories": [
                {"id": c["id"], "defaultTop": c["defaultTop"], "metrics": list(c["metrics"])}
                for c in RANKING_CATEGORIES
            ],
            "metrics": {k: {"key": k, **v} for k, v in RANKING_METRICS.items()},
            "metricPoolSizes": totals,
            "leaders": leaders,
        }

    def get_single_metric_ranking(
        self,
        metric_key: str,
        *,
        mode: str = "yonma",
        period: str = "all",
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any] | None:
        """Return full site-wide sorted ranking for one metric over the requested mode and period."""
        spec = RANKING_METRICS.get(metric_key)
        if spec is None:
            return None
        agg = self._aggregate_bots_metrics_for_period(
            mode=mode, period=period, start_date=start_date, end_date=end_date
        )
        style_map = self.get_bot_styles_batch(list(agg["bots"].keys()), mode=agg["mode"])
        rows = self._rank_single_metric(metric_key, agg, style_map, limit=max(1, min(500, int(limit))))
        total_eligible = sum(1 for bv in agg["values"].values() if bv.get(metric_key) is not None)
        return {
            "mode": agg["mode"],
            "period": agg["period"],
            "startDate": agg["startDate"],
            "endDate": agg["endDate"],
            "availablePeriods": agg["availablePeriods"],
            "metric": {"key": metric_key, **spec},
            "categories": [
                {"id": c["id"], "defaultTop": c["defaultTop"], "metrics": list(c["metrics"])}
                for c in RANKING_CATEGORIES
            ],
            "metrics": {k: {"key": k, **v} for k, v in RANKING_METRICS.items()},
            "total": total_eligible,
            "rows": rows,
        }
