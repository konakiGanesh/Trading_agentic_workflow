"""
tests/conftest.py
=================
Shared pytest fixtures for the entire test suite.
"""
import asyncio
from decimal import Decimal
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient


# ── Override settings for tests ───────────────────────────────────────────────
@pytest.fixture(autouse=True, scope="session")
def mock_settings(monkeypatch_session=None):
    """Patch settings so tests don't need a real .env file."""
    import os
    os.environ.setdefault("SECRET_KEY", "a" * 64)
    os.environ.setdefault("WEBHOOK_SECRET", "test-webhook-secret-1234")
    os.environ.setdefault("DHAN_CLIENT_ID", "test_client")
    os.environ.setdefault("DHAN_ACCESS_TOKEN", "test_token")
    os.environ.setdefault(
        "DATABASE_URL",
        "postgresql+asyncpg://test:test@localhost:5432/test_trading",
    )
    os.environ.setdefault("REDIS_URL", "redis://localhost:6379/1")
    os.environ.setdefault("APP_ENV", "development")
    os.environ.setdefault("ENABLE_LIVE_TRADING", "false")


@pytest.fixture(scope="session")
def event_loop_policy():
    return asyncio.DefaultEventLoopPolicy()


@pytest_asyncio.fixture
async def mock_redis():
    """Mock Redis client for unit tests."""
    with patch("app.utils.redis_client._redis_pool") as mock_pool:
        mock_pool.set = AsyncMock()
        mock_pool.get = AsyncMock(return_value=None)
        mock_pool.delete = AsyncMock()
        mock_pool.rpush = AsyncMock()
        mock_pool.lpop = AsyncMock(return_value=None)
        mock_pool.llen = AsyncMock(return_value=0)
        mock_pool.publish = AsyncMock()
        yield mock_pool


@pytest_asyncio.fixture
async def mock_db():
    """Mock database session."""
    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.flush = AsyncMock()
    mock_session.commit = AsyncMock()
    mock_session.rollback = AsyncMock()
    mock_session.close = AsyncMock()
    return mock_session


@pytest.fixture
def sample_webhook_payload() -> dict:
    return {
        "secret": "test-webhook-secret-1234",
        "strategy": "EMA_CROSS",
        "symbol": "RELIANCE",
        "exchange": "NSE_EQ",
        "action": "BUY",
        "price": "2450.50",
        "quantity": 10,
        "sl": "2420.00",
        "target": "2500.00",
        "timeframe": "15m",
        "comment": "Test signal",
    }


@pytest.fixture
def sample_ohlcv_df():
    """Create a sample OHLCV DataFrame with 100 bars."""
    import numpy as np
    import pandas as pd

    n = 100
    rng = np.random.default_rng(42)
    closes = 1000 + rng.normal(0, 10, n).cumsum()
    opens = closes + rng.normal(0, 5, n)
    highs = np.maximum(opens, closes) + rng.uniform(0, 10, n)
    lows = np.minimum(opens, closes) - rng.uniform(0, 10, n)
    volumes = rng.integers(100_000, 1_000_000, n).astype(float)

    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="Asia/Kolkata")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=idx,
    )
