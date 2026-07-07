"""
app/ai/models/regime_detector.py
==================================
Market Regime Detection.

Identifies whether the market is in a:
  TRENDING_UP   : Strong uptrend
  TRENDING_DOWN : Strong downtrend
  RANGING       : Sideways / low volatility consolidation
  VOLATILE      : High volatility, no clear direction

Method:
  1. ADX (>25 = trending, <20 = ranging)
  2. Historical Volatility percentile rank
  3. Simple HMM-style rule: EMA alignment + ATR expansion

Usage:
    regime = detect_regime(df)
    if regime == MarketRegime.RANGING:
        # prefer mean-reversion strategies
"""
from __future__ import annotations

from enum import Enum

import numpy as np
import pandas as pd

from app.indicators.oscillators import rsi
from app.indicators.trend import atr, ema
from app.indicators.volatility import historical_volatility


class MarketRegime(str, Enum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING = "RANGING"
    VOLATILE = "VOLATILE"
    UNKNOWN = "UNKNOWN"


def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index."""
    high = df["high"]
    low = df["low"]
    close = df["close"]

    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    _atr = atr(df, period)
    plus_di = 100 * (plus_dm.ewm(alpha=1 / period, adjust=False).mean() / (_atr + 1e-10))
    minus_di = 100 * (minus_dm.ewm(alpha=1 / period, adjust=False).mean() / (_atr + 1e-10))

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    return dx.ewm(alpha=1 / period, adjust=False).mean()


def detect_regime(df: pd.DataFrame, period: int = 14) -> MarketRegime:
    """
    Classify the current market regime using the last row of df.

    Args:
        df: OHLCV DataFrame (≥ 2×period rows recommended)
        period: lookback period for indicators

    Returns:
        MarketRegime enum value
    """
    if len(df) < period * 2 + 5:
        return MarketRegime.UNKNOWN

    adx_series = _adx(df, period)
    adx_val = float(adx_series.iloc[-1])
    hv = float(historical_volatility(df["close"], period).iloc[-1])
    hv_pct_rank = float(
        (historical_volatility(df["close"], period) <= hv).mean()
    )  # percentile rank [0,1]

    ema_fast = float(ema(df["close"], 9).iloc[-1])
    ema_slow = float(ema(df["close"], 21).iloc[-1])
    close = float(df["close"].iloc[-1])

    # High volatility + no trend direction
    if hv_pct_rank > 0.85 and adx_val < 25:
        return MarketRegime.VOLATILE

    # Trending: ADX > 25
    if adx_val >= 25:
        if close > ema_fast > ema_slow:
            return MarketRegime.TRENDING_UP
        if close < ema_fast < ema_slow:
            return MarketRegime.TRENDING_DOWN
        return MarketRegime.TRENDING_UP if ema_fast > ema_slow else MarketRegime.TRENDING_DOWN

    # Ranging: ADX < 20
    return MarketRegime.RANGING


def regime_strategy_map() -> dict[MarketRegime, list[str]]:
    """
    Recommended strategy types for each regime.
    Used by the strategy engine to select appropriate strategies.
    """
    return {
        MarketRegime.TRENDING_UP: ["EMA_CROSS", "SUPERTREND", "ORB"],
        MarketRegime.TRENDING_DOWN: ["EMA_CROSS", "SUPERTREND"],
        MarketRegime.RANGING: ["RSI", "BOLLINGER", "VWAP"],
        MarketRegime.VOLATILE: ["ORB", "BOLLINGER"],
        MarketRegime.UNKNOWN: [],
    }
