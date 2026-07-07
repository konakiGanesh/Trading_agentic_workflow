"""
tests/unit/test_indicators.py
==============================
Unit tests for all indicator modules.
"""
import numpy as np
import pandas as pd
import pytest

from app.indicators.oscillators import macd, rsi, stochastic
from app.indicators.trend import atr, donchian, ema, sma, supertrend
from app.indicators.volatility import bollinger_bands, historical_volatility
from app.indicators.volume import cmf, obv, vwap


@pytest.fixture
def ohlcv():
    rng = np.random.default_rng(1)
    n = 100
    closes = 1000 + rng.normal(0, 10, n).cumsum()
    opens = closes + rng.normal(0, 2, n)
    highs = np.maximum(opens, closes) + rng.uniform(0, 5, n)
    lows = np.minimum(opens, closes) - rng.uniform(0, 5, n)
    vols = rng.integers(100_000, 500_000, n).astype(float)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="Asia/Kolkata")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=idx,
    )


class TestTrendIndicators:
    def test_ema_length(self, ohlcv):
        result = ema(ohlcv["close"], 9)
        assert len(result) == len(ohlcv)

    def test_ema_no_nan_after_warmup(self, ohlcv):
        result = ema(ohlcv["close"], 9)
        assert result.iloc[9:].isna().sum() == 0

    def test_atr_positive(self, ohlcv):
        result = atr(ohlcv, 14)
        assert (result.dropna() > 0).all()

    def test_supertrend_direction_values(self, ohlcv):
        result = supertrend(ohlcv, period=10, multiplier=3.0)
        assert result["direction"].isin([0, 1, -1]).all()

    def test_donchian_upper_ge_lower(self, ohlcv):
        result = donchian(ohlcv, period=20)
        valid = result.dropna()
        assert (valid["upper"] >= valid["lower"]).all()


class TestOscillators:
    def test_rsi_bounds(self, ohlcv):
        result = rsi(ohlcv["close"], 14)
        valid = result.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_macd_columns(self, ohlcv):
        result = macd(ohlcv["close"])
        assert "macd" in result.columns
        assert "signal" in result.columns
        assert "histogram" in result.columns

    def test_stochastic_bounds(self, ohlcv):
        result = stochastic(ohlcv)
        valid = result.dropna()
        assert (valid["k"] >= 0).all() and (valid["k"] <= 100).all()


class TestVolatility:
    def test_bb_upper_above_lower(self, ohlcv):
        result = bollinger_bands(ohlcv["close"], period=20)
        valid = result.dropna()
        assert (valid["upper"] > valid["lower"]).all()

    def test_hv_positive(self, ohlcv):
        result = historical_volatility(ohlcv["close"], 20)
        assert (result.dropna() > 0).all()


class TestVolumeIndicators:
    def test_vwap_positive(self, ohlcv):
        result = vwap(ohlcv)
        assert (result.dropna() > 0).all()

    def test_obv_length(self, ohlcv):
        result = obv(ohlcv)
        assert len(result) == len(ohlcv)

    def test_cmf_bounds(self, ohlcv):
        result = cmf(ohlcv, 20)
        valid = result.dropna()
        assert (valid >= -1).all() and (valid <= 1).all()
