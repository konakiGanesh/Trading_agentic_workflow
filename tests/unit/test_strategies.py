"""
tests/unit/test_strategies.py
==============================
Unit tests for the strategy framework.
"""
import numpy as np
import pandas as pd
import pytest

from app.strategies.base import SignalAction, StrategyConfig
from app.strategies.ema_cross import EMACrossStrategy


def make_df(n: int = 100, trend: str = "up") -> pd.DataFrame:
    """Create synthetic OHLCV data."""
    rng = np.random.default_rng(42)
    if trend == "up":
        closes = 1000 + np.arange(n) * 0.5 + rng.normal(0, 2, n)
    elif trend == "down":
        closes = 1000 - np.arange(n) * 0.5 + rng.normal(0, 2, n)
    else:
        closes = 1000 + rng.normal(0, 5, n)

    opens = closes + rng.normal(0, 1, n)
    highs = np.maximum(opens, closes) + rng.uniform(0, 5, n)
    lows = np.minimum(opens, closes) - rng.uniform(0, 5, n)
    volumes = rng.integers(100_000, 500_000, n).astype(float)

    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=idx,
    )


class TestEMACrossStrategy:
    def _make_strategy(self, params=None):
        config = StrategyConfig(
            symbol="RELIANCE",
            exchange="NSE_EQ",
            timeframe="15m",
            params=params or {},
        )
        s = EMACrossStrategy(config)
        s.validate()
        return s

    def test_validate_bad_params(self):
        """fast >= slow must raise ValueError."""
        with pytest.raises(ValueError):
            EMACrossStrategy(
                StrategyConfig(
                    "RELIANCE", "NSE_EQ", params={"fast_period": 21, "slow_period": 9}
                )
            ).validate()

    def test_insufficient_data_returns_none(self):
        s = self._make_strategy()
        df = make_df(5)
        assert s.generate_signal(df) is None

    def test_returns_signal_or_none_on_valid_data(self, sample_ohlcv_df):
        s = self._make_strategy()
        result = s.generate_signal(sample_ohlcv_df)
        # Result is either None or a valid StrategySignal
        if result is not None:
            assert result.action in (SignalAction.BUY, SignalAction.SELL)
            assert result.sl is not None
            assert result.target is not None
            assert 0.0 <= result.confidence <= 1.0

    def test_signal_has_positive_rr(self, sample_ohlcv_df):
        """If a signal is generated, RR ratio must be > 0."""
        s = self._make_strategy()
        result = s.generate_signal(sample_ohlcv_df)
        if result is not None:
            rr = result.risk_reward
            assert rr is not None
            assert rr > 0

    def test_missing_column_raises(self):
        s = self._make_strategy()
        df = pd.DataFrame({"open": [1], "high": [2], "low": [0.5]})  # missing close/volume
        with pytest.raises(ValueError, match="Missing columns"):
            s.generate_signal(df)
