"""Bakkai Mahjong AI Arena Server & Remote Bot Client SDK (`bakkai_arena.server`)."""

from __future__ import annotations

from .app import create_arena_app
from .client import SubprocessMjaiBot, register_bot_http, run_bap1_bot, run_mjai_bot
from .matchmaker import ArenaCoordinator, ArenaServerConfig
from .mlai_roster import (
    OFFICIAL_MLAI_BOTS,
    OFFICIAL_MLAI_BY_ID,
    OfficialMlaiBotSpec,
    is_reserved_official_bot_id,
    resolve_official_bot_id,
)
from .oauth import OAuthConfig, OAuthProviderConfig
from .store import BUILTIN_ANCHORS, ArenaStore, BotProfile
from .style import (
    STYLE_QUADRANT_SPECS,
    STYLE_WINDOW_MATCHES,
    BotStyleProfile,
    MatchSeatStyleStats,
    classify_bot_style,
    extract_match_analytics_from_bkr,
    extract_match_analytics_from_mjai,
    extract_match_style_stats_from_bkr,
    extract_match_style_stats_from_mjai,
    style_quadrant_schema,
    summarize_matchup_metrics,
    wilson_ci95,
)

__all__ = [
    "BUILTIN_ANCHORS",
    "OFFICIAL_MLAI_BOTS",
    "OFFICIAL_MLAI_BY_ID",
    "OfficialMlaiBotSpec",
    "ArenaCoordinator",
    "ArenaServerConfig",
    "ArenaStore",
    "BotProfile",
    "BotStyleProfile",
    "MatchSeatStyleStats",
    "OAuthConfig",
    "OAuthProviderConfig",
    "STYLE_QUADRANT_SPECS",
    "STYLE_WINDOW_MATCHES",
    "SubprocessMjaiBot",
    "classify_bot_style",
    "create_arena_app",
    "extract_match_analytics_from_bkr",
    "extract_match_analytics_from_mjai",
    "extract_match_style_stats_from_bkr",
    "extract_match_style_stats_from_mjai",
    "is_reserved_official_bot_id",
    "register_bot_http",
    "resolve_official_bot_id",
    "run_bap1_bot",
    "run_mjai_bot",
    "style_quadrant_schema",
    "summarize_matchup_metrics",
    "wilson_ci95",
]
