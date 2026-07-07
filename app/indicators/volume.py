"""
app/indicators/volume.py
=========================
Volume-based indicators.

Available:
  vwap(df)                     - VWAP (intraday, resets each session)
  obv(df)                      - On-Balance Volume
  volume_profile(df, bins)     - Volume at Price distribution
  cmf(df, period)              - Chaikin Money Flow
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def vwap(df: pd.DataFrame) -> pd.Series:
    """
    Volume Weighted Average Price.

    Assumes df.index is a tz-aware DatetimeIndex.
    Resets the cumulative calculation at the start of each trading day.

    Formula: cumsum(tp × volume) / cumsum(volume)
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    tp_vol = tp * df["volume"]

    # Group by date to reset intraday
    if hasattr(df.index, "date"):
        dates = pd.Series(df.index.date, index=df.index)
    else:
        dates = pd.Series(["all"] * len(df), index=df.index)

    cum_tp_vol = tp_vol.groupby(dates).cumsum()
    cum_vol = df["volume"].groupby(dates).cumsum()
    return cum_tp_vol / cum_vol


def obv(df: pd.DataFrame) -> pd.Series:
    """
    On-Balance Volume (Granville, 1963).
    Cumulative volume signed by price direction.
    """
    direction = np.sign(df["close"].diff()).fillna(0)
    return (direction * df["volume"]).cumsum()


def volume_profile(
    df: pd.DataFrame,
    bins: int = 20,
) -> pd.DataFrame:
    """
    Volume Profile — volume traded at each price level.

    Returns a DataFrame with:
      price_level  : mid-price of each bin
      volume       : total volume traded in that price range
      pct_volume   : % of total volume
    """
    price_range = np.linspace(df["low"].min(), df["high"].max(), bins + 1)
    volumes = np.zeros(bins)

    for i in range(bins):
        lo, hi = price_range[i], price_range[i + 1]
        mask = (df["close"] >= lo) & (df["close"] < hi)
        volumes[i] = df.loc[mask, "volume"].sum()

    total = volumes.sum() or 1.0
    return pd.DataFrame(
        {
            "price_level": (price_range[:-1] + price_range[1:]) / 2.0,
            "volume": volumes,
            "pct_volume": volumes / total * 100.0,
        }
    )


def cmf(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Chaikin Money Flow.
    Values in [-1, 1]; positive = buying pressure, negative = selling.
    """
    hl_range = df["high"] - df["low"]
    mf_mult = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / (hl_range + 1e-10)
    mf_vol = mf_mult * df["volume"]
    return mf_vol.rolling(period).sum() / df["volume"].rolling(period).sum()
