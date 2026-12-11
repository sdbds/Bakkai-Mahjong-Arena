"""CLI Entrypoint for Starting the Bakkai AI Arena Server (`bakkai-arena-server`)."""

from __future__ import annotations

import argparse
import os
import sys

import uvicorn

from .app import create_arena_app
from .matchmaker import ArenaServerConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bakkai-arena-server",
        description="Headless Lightweight Zero-Middleware Bakkai Riichi Mahjong AI Arena Server",
    )
    p.add_argument("--host", default=os.environ.get("ARENA_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("ARENA_PORT", "8765")))
    p.add_argument("--data-dir", default=os.environ.get("ARENA_DATA_DIR", "./arena_data"))
    p.add_argument("--mode", choices=["yonma", "sanma"], default=os.environ.get("ARENA_MODE", "yonma"))
    p.add_argument(
        "--round-mode",
        choices=["south", "east", "single"],
        default=os.environ.get("ARENA_ROUND_MODE", "south"),
    )
    p.add_argument(
        "--rule",
        default=os.environ.get("ARENA_RULE") or None,
        help="Rule preset for the default mode (default: tenhou for yonma, sanma_tenhou for sanma)",
    )
    p.add_argument(
        "--yonma-rule",
        default=os.environ.get("ARENA_YONMA_RULE") or None,
        help="Rule preset for the 4P Yonma arena (default: tenhou)",
    )
    p.add_argument(
        "--sanma-rule",
        default=os.environ.get("ARENA_SANMA_RULE") or None,
        help="Rule preset for the 3P Sanma arena (default: sanma_tenhou)",
    )
    p.add_argument("--base-turn-ms", type=int, default=int(os.environ.get("ARENA_BASE_TURN_MS", "5000")))
    p.add_argument("--bank-ms", type=int, default=int(os.environ.get("ARENA_BANK_MS", "15000")))
    p.add_argument(
        "--no-disconnect-auto-win",
        dest="disconnect_auto_win",
        action="store_false",
        default=os.environ.get("ARENA_DISCONNECT_AUTO_WIN", "true").strip().lower()
        not in ("0", "false", "no", "off"),
        help="Disable automatic Tsumo/Ron protection for disconnected or timed-out bots",
    )
    p.add_argument(
        "--anchor-fill-sec",
        type=float,
        default=float(os.environ.get("ARENA_ANCHOR_FILL_SEC", "1.0")),
        help="Seconds to wait in ladder queue before auto-filling remaining seats with built-in Anchor bots",
    )
    p.add_argument("--max-rooms", type=int, default=int(os.environ.get("ARENA_MAX_ROOMS", "32")))
    p.add_argument(
        "--ws-max-size",
        type=int,
        default=int(os.environ.get("ARENA_WS_MAX_SIZE", str(256 * 1024))),
        help="Maximum inbound WebSocket frame size in bytes (default: 262144 / 256 KiB)",
    )
    p.add_argument(
        "--admin-token",
        default=os.environ.get("ARENA_ADMIN_TOKEN") or None,
        help="X-Admin-Token required to call POST /api/bots/register",
    )
    p.add_argument(
        "--allow-open-registration",
        action="store_true",
        default=os.environ.get("ARENA_ALLOW_OPEN_REGISTRATION", "").strip().lower()
        in ("1", "true", "yes", "on"),
        help="Explicitly allow unauthenticated POST /api/bots/register without admin_token or require_account",
    )
    p.add_argument(
        "--root-path",
        default=os.environ.get("ARENA_ROOT_PATH", ""),
        help="Optional URL prefix when served behind a reverse proxy (e.g. /arena)",
    )
    p.add_argument(
        "--trusted-proxies",
        default=os.environ.get("ARENA_TRUSTED_PROXIES", "127.0.0.1,::1"),
        help="Comma-separated trusted reverse-proxy IPs or CIDRs allowed to supply forwarded headers",
    )
    p.add_argument(
        "--spectator-delay-sec",
        type=float,
        default=float(os.environ.get("ARENA_SPECTATOR_DELAY_SEC", "0.0")),
        help="Optional delay in seconds applied to live spectator room snapshots (default: 0.0)",
    )
    p.add_argument(
        "--require-account",
        action="store_true",
        default=os.environ.get("ARENA_REQUIRE_ACCOUNT", "").strip().lower() in ("1", "true", "yes", "on"),
        help="Require users to register/sign in to an account before creating a Bot API key",
    )
    p.add_argument(
        "--max-bots-per-user",
        type=int,
        default=int(os.environ.get("ARENA_MAX_BOTS_PER_USER", "2")),
        help="Maximum total number of bots each user account can create",
    )
    p.add_argument(
        "--max-bots-per-mode",
        type=int,
        default=int(os.environ.get("ARENA_MAX_BOTS_PER_MODE", "1")),
        help="Maximum number of bots each user account can create per arena mode (0 disables)",
    )
    p.add_argument(
        "--replay-retention-days",
        type=int,
        default=int(os.environ.get("ARENA_REPLAY_RETENTION_DAYS", "30")),
        help="Delete .bkr replays older than N days (0 disables age pruning; default: 30)",
    )
    p.add_argument(
        "--replay-max-mb",
        type=int,
        default=int(os.environ.get("ARENA_REPLAY_MAX_MB", "2048")),
        help="Maximum total .bkr replay storage in MiB (0 disables size cap; default: 2048)",
    )
    return p


def resolve_rule_preset(mode: str, rule: str | None) -> str:
    if rule:
        return rule
    return "sanma_tenhou" if mode == "sanma" else "tenhou"


def config_from_args(args: argparse.Namespace) -> ArenaServerConfig:
    retention_days = int(args.replay_retention_days)
    max_mb = int(args.replay_max_mb)
    return ArenaServerConfig(
        mode=args.mode,
        round_mode=args.round_mode,
        rule_preset=resolve_rule_preset(args.mode, args.rule),
        yonma_rule_preset=args.yonma_rule,
        sanma_rule_preset=args.sanma_rule,
        base_turn_ms=args.base_turn_ms,
        bank_ms=args.bank_ms,
        disconnect_auto_win=bool(args.disconnect_auto_win),
        anchor_fill_after_sec=args.anchor_fill_sec,
        max_concurrent_rooms=args.max_rooms,
        ws_max_size=max(1024, int(args.ws_max_size)),
        admin_token=args.admin_token,
        allow_open_registration=bool(args.allow_open_registration),
        root_path=args.root_path,
        trusted_proxies=tuple(
            entry.strip() for entry in str(args.trusted_proxies or "").split(",") if entry.strip()
        ),
        spectator_delay_sec=max(0.0, float(args.spectator_delay_sec)),
        require_account=bool(args.require_account),
        max_bots_per_user=max(1, int(args.max_bots_per_user)),
        max_bots_per_mode=int(args.max_bots_per_mode) if int(args.max_bots_per_mode) > 0 else None,
        replay_retention_days=retention_days if retention_days > 0 else None,
        replay_max_total_bytes=max_mb * 1024 * 1024 if max_mb > 0 else None,
    )


def resolve_ws_backend() -> str:
    """Select ``websockets-sansio`` (uvicorn >= 0.35.0) when available, else fall back to ``websockets``."""
    ws_protocols = getattr(getattr(uvicorn, "config", None), "WS_PROTOCOLS", None)
    if isinstance(ws_protocols, dict) and "websockets-sansio" not in ws_protocols:
        return "websockets"
    return "websockets-sansio"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)
    app = create_arena_app(data_dir=args.data_dir, config=cfg)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ws=resolve_ws_backend(),
        ws_max_size=cfg.ws_max_size,
        root_path=cfg.root_path,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
