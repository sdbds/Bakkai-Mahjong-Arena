"""OAuth 2.0 + PKCE (S256) provider helpers for GitHub, Google, and X (Twitter).

Credentials are read strictly from environment variables and never hardcoded:
- ``ARENA_OAUTH_GITHUB_CLIENT_ID`` / ``ARENA_OAUTH_GITHUB_CLIENT_SECRET``
- ``ARENA_OAUTH_GOOGLE_CLIENT_ID`` / ``ARENA_OAUTH_GOOGLE_CLIENT_SECRET``
- ``ARENA_OAUTH_X_CLIENT_ID`` / ``ARENA_OAUTH_X_CLIENT_SECRET`` (secret optional for public PKCE apps)
- ``ARENA_PUBLIC_BASE_URL`` (optional canonical external base URL, e.g. ``https://arena.example.com/arena``)
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import os
import secrets
from typing import Any
from urllib.parse import urlencode

import httpx

OAUTH_PROVIDERS: tuple[str, ...] = ("github", "google", "x")
OAUTH_STATE_TTL_MS = 10 * 60 * 1000  # 10 minutes
_USER_AGENT = "Bakkai-Mahjong-Arena/0.1"


class OAuthError(RuntimeError):
    """Sanitized OAuth failure suitable for mapping to a safe redirect error code."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


@dataclass(frozen=True)
class OAuthProviderConfig:
    provider: str
    client_id: str
    client_secret: str = ""

    @property
    def configured(self) -> bool:
        if not self.client_id:
            return False
        if self.provider in ("github", "google"):
            return bool(self.client_secret)
        # X OAuth 2.0 supports both confidential (client_id + client_secret) and public PKCE (client_id only)
        return True


@dataclass(frozen=True)
class OAuthConfig:
    github: OAuthProviderConfig | None = None
    google: OAuthProviderConfig | None = None
    x: OAuthProviderConfig | None = None
    public_base_url: str = ""

    @classmethod
    def from_env(cls) -> OAuthConfig:
        def _load(provider: str, prefix: str) -> OAuthProviderConfig | None:
            cid = os.environ.get(f"{prefix}_CLIENT_ID", "").strip()
            csec = os.environ.get(f"{prefix}_CLIENT_SECRET", "").strip()
            if not cid:
                return None
            cfg = OAuthProviderConfig(provider=provider, client_id=cid, client_secret=csec)
            return cfg if cfg.configured else None

        pub_base = os.environ.get("ARENA_PUBLIC_BASE_URL", "").strip().rstrip("/")
        return cls(
            github=_load("github", "ARENA_OAUTH_GITHUB"),
            google=_load("google", "ARENA_OAUTH_GOOGLE"),
            x=_load("x", "ARENA_OAUTH_X"),
            public_base_url=pub_base,
        )

    def get(self, provider: str) -> OAuthProviderConfig | None:
        p = provider.strip().lower()
        cfg = getattr(self, p, None) if p in OAUTH_PROVIDERS else None
        if cfg is not None and cfg.configured:
            return cfg
        return None

    def enabled_map(self) -> dict[str, bool]:
        return {p: self.get(p) is not None for p in OAUTH_PROVIDERS}

    def any_enabled(self) -> bool:
        return any(self.enabled_map().values())


@dataclass(frozen=True)
class OAuthProfile:
    provider: str
    provider_user_id: str
    username: str
    display_name: str
    email: str = ""
    avatar_url: str = ""


def generate_code_verifier() -> str:
    """Generate a high-entropy RFC 7636 PKCE code_verifier (43-128 unreserved chars)."""
    return secrets.token_urlsafe(48)


def code_challenge_s256(code_verifier: str) -> str:
    """Compute RFC 7636 ``S256`` code_challenge = BASE64URL(SHA256(code_verifier))."""
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def build_authorize_url(
    provider_cfg: OAuthProviderConfig,
    *,
    redirect_uri: str,
    state: str,
    code_verifier: str,
) -> str:
    """Build the provider's OAuth 2.0 + PKCE (S256) authorization redirect URL."""
    challenge = code_challenge_s256(code_verifier)
    p = provider_cfg.provider
    if p == "github":
        params = {
            "client_id": provider_cfg.client_id,
            "redirect_uri": redirect_uri,
            "scope": "read:user user:email",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        return f"https://github.com/login/oauth/authorize?{urlencode(params)}"
    if p == "google":
        params = {
            "client_id": provider_cfg.client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "prompt": "select_account",
        }
        return f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"
    if p == "x":
        params = {
            "response_type": "code",
            "client_id": provider_cfg.client_id,
            "redirect_uri": redirect_uri,
            "scope": "users.read",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        return f"https://x.com/i/oauth2/authorize?{urlencode(params)}"
    raise OAuthError("unsupported_provider", f"unsupported provider {p!r}")


async def exchange_code_and_fetch_profile(
    provider_cfg: OAuthProviderConfig,
    *,
    code: str,
    code_verifier: str,
    redirect_uri: str,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout_sec: float = 15.0,
) -> OAuthProfile:
    """Exchange an authorization code + PKCE verifier for a normalized ``OAuthProfile``."""
    client_kwargs: dict[str, Any] = {"timeout": timeout_sec, "follow_redirects": False}
    if transport is not None:
        client_kwargs["transport"] = transport

    try:
        async with httpx.AsyncClient(**client_kwargs) as client:
            if provider_cfg.provider == "github":
                return await _exchange_github(client, provider_cfg, code, code_verifier, redirect_uri)
            if provider_cfg.provider == "google":
                return await _exchange_google(client, provider_cfg, code, code_verifier, redirect_uri)
            if provider_cfg.provider == "x":
                return await _exchange_x(client, provider_cfg, code, code_verifier, redirect_uri)
            raise OAuthError("unsupported_provider")
    except OAuthError:
        raise
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise OAuthError("exchange_failed", "oauth upstream exchange failed") from exc


async def _exchange_github(
    client: httpx.AsyncClient,
    cfg: OAuthProviderConfig,
    code: str,
    code_verifier: str,
    redirect_uri: str,
) -> OAuthProfile:
    tok_res = await client.post(
        "https://github.com/login/oauth/access_token",
        headers={"Accept": "application/json", "User-Agent": _USER_AGENT},
        data={
            "client_id": cfg.client_id,
            "client_secret": cfg.client_secret,
            "code": code,
            "redirect_uri": redirect_uri,
            "code_verifier": code_verifier,
        },
    )
    if tok_res.status_code != 200:
        raise OAuthError("exchange_failed")
    tok_json = tok_res.json()
    if not isinstance(tok_json, dict):
        raise OAuthError("exchange_failed")
    access_token = str(tok_json.get("access_token") or "").strip()
    if not access_token:
        raise OAuthError("exchange_failed")

    user_res = await client.get(
        "https://api.github.com/user",
        headers={
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": _USER_AGENT,
        },
    )
    if user_res.status_code != 200:
        raise OAuthError("profile_failed")
    u = user_res.json()
    if not isinstance(u, dict):
        raise OAuthError("profile_failed")
    uid = str(u.get("id") or "").strip()
    if not uid:
        raise OAuthError("profile_failed")
    login = str(u.get("login") or "").strip()
    display_name = str(u.get("name") or login or "").strip()
    email = str(u.get("email") or "").strip()
    avatar = str(u.get("avatar_url") or "").strip()
    return OAuthProfile(
        provider="github",
        provider_user_id=uid,
        username=login,
        display_name=display_name,
        email=email,
        avatar_url=avatar,
    )


async def _exchange_google(
    client: httpx.AsyncClient,
    cfg: OAuthProviderConfig,
    code: str,
    code_verifier: str,
    redirect_uri: str,
) -> OAuthProfile:
    tok_res = await client.post(
        "https://oauth2.googleapis.com/token",
        headers={"Accept": "application/json", "User-Agent": _USER_AGENT},
        data={
            "client_id": cfg.client_id,
            "client_secret": cfg.client_secret,
            "code": code,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
            "code_verifier": code_verifier,
        },
    )
    if tok_res.status_code != 200:
        raise OAuthError("exchange_failed")
    tok_json = tok_res.json()
    if not isinstance(tok_json, dict):
        raise OAuthError("exchange_failed")
    access_token = str(tok_json.get("access_token") or "").strip()
    if not access_token:
        raise OAuthError("exchange_failed")

    user_res = await client.get(
        "https://openidconnect.googleapis.com/v1/userinfo",
        headers={
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        },
    )
    if user_res.status_code != 200:
        raise OAuthError("profile_failed")
    u = user_res.json()
    if not isinstance(u, dict):
        raise OAuthError("profile_failed")
    sub = str(u.get("sub") or "").strip()
    if not sub:
        raise OAuthError("profile_failed")
    email = str(u.get("email") or "").strip()
    name = str(u.get("name") or "").strip()
    picture = str(u.get("picture") or "").strip()
    preferred = name or "Google User"
    return OAuthProfile(
        provider="google",
        provider_user_id=sub,
        username="",
        display_name=preferred,
        email=email,
        avatar_url=picture,
    )


async def _exchange_x(
    client: httpx.AsyncClient,
    cfg: OAuthProviderConfig,
    code: str,
    code_verifier: str,
    redirect_uri: str,
) -> OAuthProfile:
    headers = {"Accept": "application/json", "User-Agent": _USER_AGENT}
    form: dict[str, str] = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri,
        "code_verifier": code_verifier,
    }
    if cfg.client_secret:
        basic_raw = f"{cfg.client_id}:{cfg.client_secret}".encode("utf-8")
        headers["Authorization"] = f"Basic {base64.b64encode(basic_raw).decode('ascii')}"
    else:
        form["client_id"] = cfg.client_id

    tok_res = await client.post(
        "https://api.x.com/2/oauth2/token",
        headers=headers,
        data=form,
    )
    if tok_res.status_code != 200:
        raise OAuthError("exchange_failed")
    tok_json = tok_res.json()
    if not isinstance(tok_json, dict):
        raise OAuthError("exchange_failed")
    access_token = str(tok_json.get("access_token") or "").strip()
    if not access_token:
        raise OAuthError("exchange_failed")

    user_res = await client.get(
        "https://api.x.com/2/users/me",
        params={"user.fields": "profile_image_url,name,username"},
        headers={
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        },
    )
    if user_res.status_code != 200:
        raise OAuthError("profile_failed")
    payload = user_res.json()
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        raise OAuthError("profile_failed")
    uid = str(data.get("id") or "").strip()
    if not uid:
        raise OAuthError("profile_failed")
    handle = str(data.get("username") or "").strip()
    name = str(data.get("name") or handle or "").strip()
    avatar = str(data.get("profile_image_url") or "").strip()
    return OAuthProfile(
        provider="x",
        provider_user_id=uid,
        username=handle,
        display_name=name,
        email="",
        avatar_url=avatar,
    )
