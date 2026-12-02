"""Bakkai Mahjong AI Arena Server & Remote Bot Client SDK (`bakkai_arena.server`)."""

from __future__ import annotations

from .app import create_arena_app
from .client import SubprocessMjaiBot, register_bot_http, run_bap1_bot, run_mjai_bot
from .matchmaker import ArenaCoordinator, ArenaServerConfig
from .oauth import OAuthConfig, OAuthProviderConfig
from .store import BUILTIN_ANCHORS, ArenaStore, BotProfile

__all__ = [
    "BUILTIN_ANCHORS",
    "ArenaCoordinator",
    "ArenaServerConfig",
    "ArenaStore",
    "BotProfile",
    "OAuthConfig",
    "OAuthProviderConfig",
    "SubprocessMjaiBot",
    "create_arena_app",
    "register_bot_http",
    "run_bap1_bot",
    "run_mjai_bot",
]
