"""
app/utils/redis_client.py
=========================
Async Redis client wrapper using aioredis.

Provides:
- Connection pool management
- Simple get/set/delete helpers
- Pub/Sub channel helpers for real-time signal passing
- Order queue helpers (FIFO via Redis List)
"""
import json
from typing import Any, Optional

import redis.asyncio as aioredis

from app.config.settings import get_settings
from app.utils.logger import get_logger

log = get_logger(__name__)
settings = get_settings()

_redis_pool: Optional[aioredis.Redis] = None


async def get_redis() -> aioredis.Redis:
    """Return (and lazily create) the shared async Redis connection pool."""
    global _redis_pool
    if _redis_pool is None:
        _redis_pool = await aioredis.from_url(
            str(settings.redis_url),
            encoding="utf-8",
            decode_responses=True,
            max_connections=20,
        )
        log.info("Redis connection pool created", url=str(settings.redis_url).split("@")[-1])
    return _redis_pool


async def close_redis() -> None:
    """Close the Redis connection pool on shutdown."""
    global _redis_pool
    if _redis_pool:
        await _redis_pool.aclose()
        _redis_pool = None
        log.info("Redis connection closed")


# ── Generic helpers ───────────────────────────────────────────────────────────

async def cache_set(key: str, value: Any, ttl_seconds: int = 300) -> None:
    """Serialise value to JSON and store with TTL."""
    r = await get_redis()
    await r.set(key, json.dumps(value), ex=ttl_seconds)


async def cache_get(key: str) -> Optional[Any]:
    """Retrieve and deserialise a JSON-cached value."""
    r = await get_redis()
    raw = await r.get(key)
    return json.loads(raw) if raw is not None else None


async def cache_delete(key: str) -> None:
    r = await get_redis()
    await r.delete(key)


# ── Order queue (FIFO) ────────────────────────────────────────────────────────
ORDER_QUEUE_KEY = "order_queue"


async def enqueue_order(order: dict[str, Any]) -> None:
    """Push an order dict to the tail of the order queue."""
    r = await get_redis()
    await r.rpush(ORDER_QUEUE_KEY, json.dumps(order))
    log.debug("Order enqueued", order_id=order.get("order_id"))


async def dequeue_order() -> Optional[dict[str, Any]]:
    """
    Pop an order from the head of the queue.
    Returns None if queue is empty.
    """
    r = await get_redis()
    raw = await r.lpop(ORDER_QUEUE_KEY)
    return json.loads(raw) if raw else None


async def queue_length() -> int:
    r = await get_redis()
    return await r.llen(ORDER_QUEUE_KEY)


# ── Pub/Sub ───────────────────────────────────────────────────────────────────
SIGNAL_CHANNEL = "trading:signals"


async def publish_signal(signal: dict[str, Any]) -> None:
    """Broadcast a trading signal to all subscribers."""
    r = await get_redis()
    await r.publish(SIGNAL_CHANNEL, json.dumps(signal))
    log.debug("Signal published", strategy=signal.get("strategy"))
