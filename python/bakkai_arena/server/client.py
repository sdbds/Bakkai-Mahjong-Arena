"""Remote Bot Client SDK for Connecting GPU Inference Servers & Legacy MJAI/Mortal Bots
to the Bakkai AI Arena (`bakkai_arena.server.client`).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import subprocess
import time
from typing import Any, Awaitable, Callable
import urllib.parse
import urllib.request

from ..protocol import (
    BAP_DECISION_MAGIC,
    BAP_RECEIPT_MAGIC,
    BinaryActionReceipt,
    BinaryDecisionView,
    decode_binary_receipt,
)


DEFAULT_HTTP_USER_AGENT = "bakkai-arena-client/1.0"
_NEED_EVENT_LOOP = object()


def register_bot_http(
    server_http_url: str,
    name: str,
    *,
    protocol_hint: str = "bap1",
    admin_token: str | None = None,
    user_agent: str = DEFAULT_HTTP_USER_AGENT,
) -> dict[str, Any]:
    """Register a bot via `POST /api/bots/register` and return ``{"bot": ..., "apiKey": ...}``."""
    parsed = urllib.parse.urlparse(server_http_url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"server_http_url must use http or https scheme with a valid host, got {server_http_url!r}"
        )
    url = server_http_url.rstrip("/") + "/api/bots/register"
    payload = json.dumps({"name": name, "protocolHint": protocol_hint}).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": user_agent,
    }
    if admin_token is not None:
        headers["X-Admin-Token"] = admin_token
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


class SubprocessMjaiBot:
    """Wraps a standalone MJAI `stdin/stdout` executable (e.g., a compiled Mortal binary)
    so it can connect directly to `/ws/mjai`.
    """

    def __init__(self, command: list[str]) -> None:
        self.proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def react(self, events_jsonl: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        out_line = '{"type":"none"}'
        for line in events_jsonl.splitlines():
            if not line.strip():
                continue
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
            out_line = self.proc.stdout.readline().strip() or '{"type":"none"}'
        return out_line

    def close(self) -> None:
        for stream in (self.proc.stdin, self.proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if self.proc.poll() is None:
            try:
                self.proc.terminate()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    self.proc.kill()
                except OSError:
                    pass
                self.proc.wait(timeout=2.0)


def _ws_connect_kwargs(api_key: str, *, max_size: int = 4 * 1024 * 1024) -> dict[str, Any]:
    """Build ``websockets.connect`` kwargs passing ``Authorization: Bearer`` in headers
    so long-lived API keys never appear in WebSocket URL query strings or server access logs.
    """
    import websockets

    headers = {"Authorization": f"Bearer {api_key}"}
    params = inspect.signature(websockets.connect).parameters
    header_param = "additional_headers" if "additional_headers" in params else "extra_headers"
    return {"max_size": max_size, header_param: headers}


async def run_bap1_bot(
    ws_url: str,
    api_key: str,
    policy_fn: Callable[[BinaryDecisionView], int | Awaitable[int]],
    *,
    max_matches: int | None = None,
    on_receipt: Callable[[BinaryActionReceipt], Any] | None = None,
    on_match_end: Callable[[dict[str, Any]], Any] | None = None,
) -> list[BinaryActionReceipt]:
    """Connect a GPU/CPU model to ``/ws/bap1`` using zero-JSON ``BAP1`` binary frames.

    ``policy_fn(view: BinaryDecisionView) -> int`` returns the chosen ``candidate_idx`` (`0..K-1`).

    When ``max_matches`` is finite, all receipts across those matches are accumulated and returned.
    When ``max_matches is None`` (long-running daemon mode), receipts are streamed to ``on_receipt``
    if supplied and the internal list only retains at most the latest match so memory stays bounded.
    """
    if max_matches is not None and max_matches <= 0:
        return []

    import websockets

    sep = "&" if "?" in ws_url else "?"
    auto_q = "true" if max_matches is None else "false"
    full_url = f"{ws_url}{sep}auto_queue={auto_q}"
    receipts: list[BinaryActionReceipt] = []
    matches_done = 0
    reset_on_next_receipt = False

    async with websockets.connect(full_url, **_ws_connect_kwargs(api_key)) as ws:
        if max_matches is not None:
            await ws.send(json.dumps({"type": "enqueue"}))
            await ws.send(json.dumps({"type": "stop_auto_queue"}))
        while True:
            frame = await ws.recv()
            if isinstance(frame, (bytes, bytearray)):
                if frame[:4] == BAP_DECISION_MAGIC:
                    t0 = time.perf_counter()
                    view = BinaryDecisionView.from_bytes(bytes(frame))
                    res = policy_fn(view)
                    cand_idx = int(await res) if inspect.isawaitable(res) else int(res)
                    dt_ms = int((time.perf_counter() - t0) * 1000)
                    await ws.send(view.encode_reply(cand_idx, dt_ms=dt_ms))
                elif frame[:4] == BAP_RECEIPT_MAGIC:
                    rcpt = decode_binary_receipt(frame)
                    if on_receipt is not None:
                        cb_res = on_receipt(rcpt)
                        if inspect.isawaitable(cb_res):
                            await cb_res
                    if max_matches is None:
                        if reset_on_next_receipt:
                            receipts.clear()
                            reset_on_next_receipt = False
                        if on_receipt is None:
                            receipts.append(rcpt)
                    else:
                        receipts.append(rcpt)
            else:
                msg = json.loads(frame)
                if msg.get("type") == "match_end":
                    matches_done += 1
                    if on_match_end is not None:
                        cb_res = on_match_end(msg)
                        if inspect.isawaitable(cb_res):
                            await cb_res
                    if max_matches is None:
                        reset_on_next_receipt = True
                    elif matches_done >= max_matches:
                        break
                    else:
                        await ws.send(json.dumps({"type": "enqueue"}))
                        await ws.send(json.dumps({"type": "stop_auto_queue"}))
    return receipts


async def _feed_mjai_bot(bot: Any, events: list[dict[str, Any]]) -> str:
    """Deliver MJAI events to `bot` using single-event `.react(line)` (Mortal/libriichi convention)
    or batch callable `bot(events)`.
    """
    if not events:
        return '{"type":"none"}'
    if hasattr(bot, "react") and callable(bot.react):
        lines = [json.dumps(ev, separators=(",", ":")) for ev in events]
        try:
            unwrapped_react = inspect.unwrap(bot.react)
        except ValueError:
            unwrapped_react = bot.react
        is_async_react = (
            inspect.iscoroutinefunction(bot.react)
            or inspect.iscoroutinefunction(unwrapped_react)
            or inspect.iscoroutinefunction(getattr(bot.react, "__call__", None))
        )
        if is_async_react:
            last_out: Any = None
            for line in lines:
                last_out = await bot.react(line)
            return str(last_out) if last_out else '{"type":"none"}'

        def _run_sync_batch() -> tuple[bool, Any, int]:
            last: Any = None
            for idx, line in enumerate(lines):
                try:
                    out = bot.react(line)
                except RuntimeError as exc:
                    if idx == 0 and "no running event loop" in str(exc).lower():
                        return True, _NEED_EVENT_LOOP, 0
                    raise
                if inspect.isawaitable(out):
                    return True, out, idx + 1
                last = out
            return False, last, len(lines)

        is_aw, res, next_idx = await asyncio.to_thread(_run_sync_batch)
        if is_aw:
            last_out = None if res is _NEED_EVENT_LOOP else await res
            for line in lines[next_idx:]:
                step = bot.react(line)
                last_out = await step if inspect.isawaitable(step) else step
            return str(last_out) if last_out else '{"type":"none"}'
        return str(res) if res else '{"type":"none"}'
    res = bot(events)
    act = await res if inspect.isawaitable(res) else res
    return json.dumps(act or {"type": "none"}, separators=(",", ":"))


async def run_mjai_bot(
    ws_url: str,
    api_key: str,
    bot: Any,
    *,
    max_matches: int | None = None,
) -> int:
    """Connect a Mortal / MJAI bot (with single-event ``.react(line) -> str`` or ``fn(events) -> dict``)
    to ``/ws/mjai`` on the Arena server.
    """
    if max_matches is not None and max_matches <= 0:
        return 0

    import websockets

    sep = "&" if "?" in ws_url else "?"
    auto_q = "true" if max_matches is None else "false"
    full_url = f"{ws_url}{sep}auto_queue={auto_q}"
    matches_done = 0

    async with websockets.connect(full_url, **_ws_connect_kwargs(api_key)) as ws:
        if max_matches is not None:
            await ws.send(json.dumps({"type": "enqueue"}))
            await ws.send(json.dumps({"type": "stop_auto_queue"}))
        while True:
            raw = await ws.recv()
            msg = json.loads(raw)
            m_type = msg.get("type")
            if m_type == "mjai_batch":
                events = list(msg.get("events", ()))
                reply_str = await _feed_mjai_bot(bot, events)
                if msg.get("expectReply", True):
                    await ws.send(reply_str)
            elif m_type == "end_game":
                trailing = list(msg.get("events", ()))
                if not trailing:
                    trailing = [{"type": "end_game"}]
                elif trailing[-1].get("type") != "end_game":
                    trailing.append({"type": "end_game"})
                await _feed_mjai_bot(bot, trailing)
                matches_done += 1
                if max_matches is not None and matches_done >= max_matches:
                    break
                if max_matches is not None:
                    await ws.send(json.dumps({"type": "enqueue"}))
                    await ws.send(json.dumps({"type": "stop_auto_queue"}))
    return matches_done
