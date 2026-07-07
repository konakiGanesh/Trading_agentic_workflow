"""
app/indicators/trend.py
=======================
Reusable trend indicators.

All functions are pure (stateless) — they accept a DataFrame and return
a Series or DataFrame. No side effects, fully vectorised with pandas/numpy.

Available:
  ema(df, period)           - Exponential Moving Average
  sma(df, period)           - Simple Moving Average
  supertrend(df, period, mult) - Supertrend (Olivier Seban)
  donchian(df, period)      - Donchian Channel (high/low/mid)
  ichimoku(df)              - Ichimoku Cloud components
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average."""
    return series.rolling(period).mean()


def wma(series: pd.Series, period: int) -> pd.Series:
    """Weighted Moving Average (linearly weighted)."""
    weights = np.arange(1, period + 1, dtype=float)
    return series.rolling(period).apply(
        lambda x: np.dot(x, weights) / weights.sum(), raw=True
    )


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Average True Range.
    df must have columns: high, low, close.
    """
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def supertrend(
    df: pd.DataFrame,
    period: int = 10,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """
    Supertrend indicator (Olivier Seban, 2009).

    Returns a DataFrame with columns:
      supertrend  : the supertrend line value
      direction   : 1 for bullish, -1 for bearish
      signal      : 'BUY' | 'SELL' | None (only on crossover bars)

    Algorithm:
      hl2 = (high + low) / 2
      upper_band = hl2 + mult * ATR
      lower_band = hl2 - mult * ATR
      Supertrend follows price: switches from upper to lower when price
      closes above the upper band, and vice versa.
    """
    _atr = atr(df, period)
    hl2 = (df["high"] + df["low"]) / 2.0

    raw_upper = hl2 + multiplier * _atr
    raw_lower = hl2 - multiplier * _atr

    n = len(df)
    upper = raw_upper.copy()
    lower = raw_lower.copy()
    st = pd.Series(np.nan, index=df.index)
    direction = pd.Series(0, index=df.index)

    for i in range(1, n):
        # Adjust bands to never widen in the current trend
        prev_upper = upper.iloc[i - 1]
        prev_lower = lower.iloc[i - 1]
        curr_close = df["close"].iloc[i]
        prev_close = df["close"].iloc[i - 1]

        upper.iloc[i] = (
            min(raw_upper.iloc[i], prev_upper)
            if prev_close <= prev_upper
            else raw_upper.iloc[i]
        )
        lower.iloc[i] = (
            max(raw_lower.iloc[i], prev_lower)
            if prev_close >= prev_lower
            else raw_lower.iloc[i]
        )

        prev_st = st.iloc[i - 1]

        if np.isnan(prev_st) or prev_st == prev_upper:
            # Was bearish
            if curr_close <= upper.iloc[i]:
                st.iloc[i] = upper.iloc[i]
                direction.iloc[i] = -1
            else:
                st.iloc[i] = lower.iloc[i]
                direction.iloc[i] = 1
        else:
            # Was bullish
            if curr_close >= lower.iloc[i]:
                st.iloc[i] = lower.iloc[i]
                direction.iloc[i] = 1
            else:
                st.iloc[i] = upper.iloc[i]
                direction.iloc[i] = -1

    # Signal only on direction change
    prev_dir = direction.shift(1)
    signal = pd.Series(None, index=df.index, dtype=object)
    signal[(direction == 1) & (prev_dir == -1)] = "BUY"
    signal[(direction == -1) & (prev_dir == 1)] = "SELL"

    return pd.DataFrame(
        {"supertrend": st, "direction": direction, "signal": signal},
        index=df.index,
    )


def donchian(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """
    Donchian Channel.
    Returns: upper (period high), lower (period low), mid.
    """
    upper = df["high"].rolling(period).max()
    lower = df["low"].rolling(period).min()
    mid = (upper + lower) / 2.0
    return pd.DataFrame({"upper": upper, "lower": lower, "mid": mid}, index=df.index)


def ichimoku(
    df: pd.DataFrame,
    tenkan_period: int = 9,
    kijun_period: int = 26,
    senkou_b_period: int = 52,
    displacement: int = 26,
) -> pd.DataFrame:
    """
    Ichimoku Kinko Hyo components.
    Returns: tenkan_sen, kijun_sen, senkou_a, senkou_b, chikou_span.
    """
    def mid(h: pd.Series, l: pd.Series, p: int) -> pd.Series:
        return (h.rolling(p).max() + l.rolling(p).min()) / 2.0

    tenkan = mid(df["high"], df["low"], tenkan_period)
    kijun = mid(df["high"], df["low"], kijun_period)
    senkou_a = ((tenkan + kijun) / 2.0).shift(displacement)
    senkou_b = mid(df["high"], df["low"], senkou_b_period).shift(displacement)
    chikou = df["close"].shift(-displacement)

    return pd.DataFrame(
        {
            "tenkan_sen": tenkan,
            "kijun_sen": kijun,
            "senkou_a": senkou_a,
            "senkou_b": senkou_b,
            "chikou_span": chikou,
        },
        index=df.index,
    )
