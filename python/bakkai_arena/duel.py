"""Local two-player Mahjong duel runner backed by the Rust referee (`arena-engine::duel`).

Bots receive strictly seat-masked `(view, request)` dictionaries and never observe opponent
hidden tiles, walls, seeds, or private audit archives.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from . import _native

FROZEN_PRESETS: tuple[str, ...] = tuple(_native.duel_frozen_presets())
ALL_PRESETS: tuple[str, ...] = tuple(_native.duel_all_presets())


@dataclass(frozen=True)
class DuelMatchResult:
    """Public summary and spectator-safe public replay of a completed two-player duel."""

    preset_id: str
    end_reason: Any
    final_scores: list[int]
    winner: int | None
    hands_played: int
    public_replay: dict[str, Any]


class FirstLegalDuelBot:
    """Deterministic model-free baseline bot: wins when offered, passes calls, else first legal action."""

    def select_action(self, view: dict[str, Any], request: dict[str, Any]) -> Any:
        prompt = request["prompt"]
        if "Discrete" in prompt:
            actions = prompt["Discrete"]["actions"]
            for pref in ("Tsumo", "Ron", "Pass"):
                if pref in actions:
                    return pref
            return actions[0]
        if "BuildHand13" in prompt:
            pool = prompt["BuildHand13"]["pool"]
            return {"LockHand13": {"tiles": pool[:13]}}
        if "GuessTwoKinds" in prompt:
            kinds = prompt["GuessTwoKinds"]["valid_kinds"]
            return {"Guess": {"kinds": [kinds[0], kinds[1]]}}
        raise ValueError(f"unsupported duel prompt: {prompt!r}")


class TsumogiriDuelBot:
    """Deterministic model-free baseline bot: wins when offered, passes calls, else tsumogiri."""

    def select_action(self, view: dict[str, Any], request: dict[str, Any]) -> Any:
        prompt = request["prompt"]
        if "Discrete" in prompt:
            actions = prompt["Discrete"]["actions"]
            for pref in ("Tsumo", "Ron", "Pass"):
                if pref in actions:
                    return pref
            priv = view.get("private", {})
            for mode_key in ("Riichi", "Ten"):
                if mode_key in priv and priv[mode_key].get("just_drawn") is not None:
                    jd = priv[mode_key]["just_drawn"]
                    cand = {"Discard": {"tile": jd, "riichi": False}}
                    if cand in actions:
                        return cand
            return actions[-1]
        if "BuildHand13" in prompt:
            pool = prompt["BuildHand13"]["pool"]
            return {"LockHand13": {"tiles": pool[:13]}}
        if "GuessTwoKinds" in prompt:
            kinds = prompt["GuessTwoKinds"]["valid_kinds"]
            return {"Guess": {"kinds": [kinds[0], kinds[1]]}}
        raise ValueError(f"unsupported duel prompt: {prompt!r}")


def _invoke_bot(bot: Any, view: dict[str, Any], request: dict[str, Any]) -> Any:
    if hasattr(bot, "select_action") and callable(bot.select_action):
        return bot.select_action(view, request)
    if callable(bot):
        return bot(view, request)
    raise TypeError("duel bot must be callable(view, request) or implement select_action(view, request)")


def _poll_scripted_clock(clock: Any, seat: int, request: dict[str, Any]) -> tuple[int, bool]:
    if hasattr(clock, "next_tick") and callable(clock.next_tick):
        tick = clock.next_tick(seat, request)
    elif callable(clock):
        tick = clock(seat, request)
    else:
        raise TypeError("clock must be None, callable(seat, request), or implement next_tick(seat, request)")

    if isinstance(tick, bool):
        raise TypeError("clock tick must be int delta_ms or dict, not bool")
    if isinstance(tick, int):
        if tick < 0:
            raise ValueError("clock delta_ms must be non-negative")
        return tick, False
    if isinstance(tick, dict):
        delta = int(tick.get("delta_ms", 0))
        if delta < 0:
            raise ValueError("clock delta_ms must be non-negative")
        timed_out = bool(tick.get("timeout", False))
        return delta, timed_out
    raise TypeError(f"unsupported clock tick value: {tick!r}")


def _run_native_match(
    native_match: _native.NativeDuelMatch,
    bots: Sequence[Any],
    *,
    clock: Any = None,
) -> DuelMatchResult:
    if len(bots) != 2:
        raise ValueError(f"play_local requires exactly 2 bots, got {len(bots)}")

    while not native_match.is_finished():
        if native_match.is_in_settlement():
            if clock is not None and hasattr(clock, "on_settlement"):
                settle_delta = int(clock.on_settlement())
                if settle_delta < 0:
                    raise ValueError("clock delta_ms must be non-negative")
                if settle_delta > 0:
                    native_match.advance_active_ms(settle_delta)
            native_match.advance_settlement()
            continue
        progressed = False
        for seat in (0, 1):
            req_json = native_match.request_json(seat)
            if req_json is None:
                continue
            req = json.loads(req_json)
            view = json.loads(native_match.seat_view_json(seat))

            if clock is None:
                t0 = time.monotonic_ns()
                action = _invoke_bot(bots[seat], view, req)
                delta_ms = max(0, (time.monotonic_ns() - t0) // 1_000_000)
                timed_out = False
            else:
                delta_ms, timed_out = _poll_scripted_clock(clock, seat, req)
                action = None if timed_out else _invoke_bot(bots[seat], view, req)

            if delta_ms > 0:
                native_match.advance_active_ms(delta_ms)

            req_id_json = json.dumps(req["id"])
            if timed_out:
                native_match.timeout_json(seat, req_id_json)
            else:
                native_match.submit_json(seat, req_id_json, json.dumps(action))
            progressed = True
            break

        if not progressed:
            raise RuntimeError("duel referee stalled with no active seat before completion")

    settlement_json, pub_json = native_match.finish_public_replay_json()
    settlement = json.loads(settlement_json)
    pub_replay = json.loads(pub_json)
    winner_raw = settlement.get("winner")
    winner = 0 if winner_raw == "Seat0" else (1 if winner_raw == "Seat1" else None)

    return DuelMatchResult(
        preset_id=settlement["preset_id"],
        end_reason=settlement["end_reason"],
        final_scores=list(settlement["final_scores"]),
        winner=winner,
        hands_played=int(settlement["hands_played"]),
        public_replay=pub_replay,
    )


def play_local(
    preset: str,
    bots: Sequence[Any],
    *,
    seed: int | None = None,
    clock: Any = None,
) -> DuelMatchResult:
    """Run a local two-player CPU duel for a frozen public preset ID.

    Each bot receives only its own seat-masked `(view, request)` and never observes opponent
    hidden tiles, full walls, seeds, or the private referee audit trail.
    """
    if len(bots) != 2:
        raise ValueError(f"play_local requires exactly 2 bots, got {len(bots)}")
    native_match = _native.NativeDuelMatch(preset, seed=seed, walls=None)
    return _run_native_match(native_match, bots, clock=clock)


def _play_local_with_walls(
    preset: str,
    bots: Sequence[Any],
    walls: Sequence[Sequence[int]],
    *,
    clock: Any = None,
) -> DuelMatchResult:
    """Internal test helper: run a frozen preset on explicit fixed 136-tile walls."""
    if len(bots) != 2:
        raise ValueError(f"play_local requires exactly 2 bots, got {len(bots)}")
    wall_list = [list(w) for w in walls]
    native_match = _native.NativeDuelMatch(preset, seed=None, walls=wall_list)
    return _run_native_match(native_match, bots, clock=clock)


def public_prefix_canonical_bytes(public_replay: dict[str, Any], event_count: int) -> bytes:
    """Return canonical UTF-8 JSON bytes for `(header, events[:event_count])` via Rust `arena-json`."""
    return bytes(_native.duel_public_prefix_canonical_bytes(json.dumps(public_replay), event_count))


__all__ = [
    "ALL_PRESETS",
    "FROZEN_PRESETS",
    "DuelMatchResult",
    "FirstLegalDuelBot",
    "TsumogiriDuelBot",
    "play_local",
    "public_prefix_canonical_bytes",
]
