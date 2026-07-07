"""
app/broker/dhan/websocket.py
============================
Dhan Market Feed WebSocket client.

Handles:
- Subscribing to real-time tick data (LTP, Depth, Full Quote)
- Auto-reconnect with exponential back-off
- Dispatching ticks to Redis pub/sub for consumption by strategy engine

Dhan WebSocket API docs:
  https://dhanhq.co/docs/v2/market-feed/
"""
import asyncio
import json
import struct
from collections.abc import Callable
from decimal import Decimal
from enum import IntEnum
from typing import Any

import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

from app.config.settings import get_settings
from app.utils.logger import get_logger
from app.utils.redis_client import get_redis

log = get_logger(__name__)
settings = get_settings()

TICK_CHANNEL = "trading:ticks"  # Redis channel for real-time ticks


class FeedType(IntEnum):
    """Dhan market feed subscription types."""
    TICKER = 15
    QUOTE = 17
    FULL = 19
    DEPTH = 21


class DhanMarketFeed:
    """
    Async WebSocket client for Dhan real-time market feed.

    Usage:
        feed = DhanMarketFeed()
        await feed.subscribe({"NSE_EQ": ["RELIANCE", "INFY"]})
        await feed.connect()   # runs indefinitely, reconnects on drop
    """

    _MAX_RECONNECT_DELAY = 60  # seconds

    def __init__(self) -> None:
        self._subscriptions: dict[str, list[str]] = {}
        self._ws: Any = None
        self._running = False
        self._tick_handlers: list[Callable[[dict[str, Any]], None]] = []

    def add_tick_handler(self, handler: Callable[[dict[str, Any]], None]) -> None:
        """Register a callback invoked on every tick."""
        self._tick_handlers.append(handler)

    def subscribe(self, instruments: dict[str, list[str]]) -> None:
        """
        Queue instruments for subscription.
        instruments: {"NSE_EQ": ["RELIANCE", "INFY"], "NSE_FNO": ["NIFTY24..."]}
        """
        for exchange, symbols in instruments.items():
            self._subscriptions.setdefault(exchange, []).extend(symbols)

    async def connect(self) -> None:
        """Connect and maintain WebSocket, reconnecting on drop."""
        self._running = True
        delay = 1
        while self._running:
            try:
                await self._run_session()
                delay = 1  # reset after clean session
            except (ConnectionClosed, WebSocketException, OSError) as exc:
                log.warning("Market feed disconnected, reconnecting", error=str(exc), delay=delay)
                await asyncio.sleep(delay)
                delay = min(delay * 2, self._MAX_RECONNECT_DELAY)
            except asyncio.CancelledError:
                log.info("Market feed cancelled")
                break

    async def disconnect(self) -> None:
        self._running = False
        if self._ws:
            await self._ws.close()
        log.info("Market feed disconnected")

    # ── Internal ──────────────────────────────────────────────────────────────

    async def _run_session(self) -> None:
        url = settings.dhan_ws_url
        headers = {
            "access-token": settings.dhan_access_token,
            "client-id": settings.dhan_client_id,
        }
        async with websockets.connect(url, additional_headers=headers) as ws:
            self._ws = ws
            log.info("Market feed WebSocket connected", url=url)

            # Send subscriptions
            await self._send_subscriptions(ws)

            # Listen for ticks
            async for raw_message in ws:
                if isinstance(raw_message, bytes):
                    tick = self._parse_binary_tick(raw_message)
                else:
                    tick = json.loads(raw_message)

                if tick:
                    await self._dispatch_tick(tick)

    async def _send_subscriptions(self, ws: Any) -> None:
        """Send subscription packets for all registered instruments."""
        for exchange, symbols in self._subscriptions.items():
            for symbol in symbols:
                sub_packet = json.dumps({
                    "RequestCode": FeedType.TICKER,
                    "InstrumentCount": 1,
                    "InstrumentList": [
                        {"ExchangeSegment": exchange, "SecurityId": symbol}
                    ],
                })
                await ws.send(sub_packet)
                log.debug("Subscribed to feed", exchange=exchange, symbol=symbol)

    def _parse_binary_tick(self, data: bytes) -> dict[str, Any] | None:
        """
        Parse Dhan binary market feed packet.
        Packet structure: [feed_type:1B][exchange:2B][security_id:4B][ltp:4B][...]
        Simplified parser — extend for full quote / depth packets.
        """
        if len(data) < 11:
            return None
        try:
            feed_type = data[0]
            # exchange_id = struct.unpack(">H", data[1:3])[0]
            security_id = struct.unpack(">I", data[3:7])[0]
            ltp = struct.unpack(">f", data[7:11])[0]
            return {
                "type": "tick",
                "feed_type": feed_type,
                "security_id": str(security_id),
                "ltp": round(float(ltp), 2),
            }
        except (struct.error, IndexError):
            return None

    async def _dispatch_tick(self, tick: dict[str, Any]) -> None:
        """Push tick to Redis and invoke local handlers."""
        try:
            r = await get_redis()
            await r.publish(TICK_CHANNEL, json.dumps(tick))
        except Exception as exc:
            log.error("Failed to publish tick to Redis", error=str(exc))

        for handler in self._tick_handlers:
            try:
                handler(tick)
            except Exception as exc:
                log.error("Tick handler error", error=str(exc))
