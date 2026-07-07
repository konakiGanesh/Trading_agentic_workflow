"""
app/indicators/volatility.py
=============================
Volatility indicators.

Available:
  bollinger_bands(series, period, std_dev) - BB upper/lower/mid/%B/bandwidth
  keltner_channel(df, ...)                 - Keltner Channel
  historical_volatility(series, period)    - Rolling HV (annualised)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.indicators.trend import atr, ema


def bollinger_bands(
    series: pd.Series,
    period: int = 20,
    std_dev: float = 2.0,
) -> pd.DataFrame:
    """
    Bollinger Bands (John Bollinger).

    Returns:
      upper, mid (SMA), lower, pct_b (%B), bandwidth
    """
    mid = series.rolling(period).mean()
    std = series.rolling(period).std(ddof=0)

    upper = mid + std_dev * std
    lower = mid - std_dev * std
    pct_b = (series - lower) / (upper - lower + 1e-10)
    bandwidth = (upper - lower) / (mid + 1e-10)

    return pd.DataFrame(
        {
            "upper": upper,
            "mid": mid,
            "lower": lower,
            "pct_b": pct_b,
            "bandwidth": bandwidth,
        },
        index=series.index,
    )


def keltner_channel(
    df: pd.DataFrame,
    ema_period: int = 20,
    atr_period: int = 10,
    multiplier: float = 2.0,
) -> pd.DataFrame:
    """
    Keltner Channel.
    mid = EMA(close), upper/lower = mid ± mult × ATR.
    """
    mid = ema(df["close"], ema_period)
    _atr = atr(df, atr_period)
    upper = mid + multiplier * _atr
    lower = mid - multiplier * _atr
    return pd.DataFrame({"upper": upper, "mid": mid, "lower": lower}, index=df.index)


def historical_volatility(series: pd.Series, period: int = 20) -> pd.Series:
    """
    Historical (realised) volatility — annualised.
    Uses log-return standard deviation × √252 (trading days).
    """
    log_ret = np.log(series / series.shift(1))
    return log_ret.rolling(period).std() * np.sqrt(252)
