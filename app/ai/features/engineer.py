"""
app/ai/features/engineer.py
============================
Feature Engineering for ML signal filtering.

Transforms raw OHLCV DataFrames into ML feature vectors.
All features are:
  - Normalised (returns/ratios, not absolute prices)
  - Look-ahead safe (only use past data)
  - Computationally efficient (vectorised)

Feature groups:
  1. Price-action features (returns, gaps, range ratios)
  2. Momentum features (RSI, MACD, Stochastic)
  3. Trend features (EMA alignment, Supertrend direction)
  4. Volatility features (ATR ratio, BB width, HV)
  5. Volume features (VWAP deviation, CMF, OBV delta)
  6. Market microstructure (body/range ratio, wick ratios)
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from app.indicators.oscillators import macd, rsi, stochastic
from app.indicators.trend import atr, ema, supertrend
from app.indicators.volatility import bollinger_bands, historical_volatility
from app.indicators.volume import cmf, obv


def engineer_features(df: pd.DataFrame, forward_bars: int = 3) -> pd.DataFrame:
    """
    Build ML feature matrix from OHLCV data.

    Args:
        df: OHLCV DataFrame (DatetimeIndex)
        forward_bars: Number of bars ahead to define the target label

    Returns:
        Feature DataFrame with all indicators and a 'label' column.
        label = 1 if close[t+forward_bars] > close[t] else 0.
        The last `forward_bars` rows will have NaN labels (drop before training).
    """
    df = df.copy()

    # ── 1. Price-action features ──────────────────────────────────────────
    df["ret_1"] = df["close"].pct_change(1)
    df["ret_3"] = df["close"].pct_change(3)
    df["ret_5"] = df["close"].pct_change(5)
    df["ret_10"] = df["close"].pct_change(10)
    df["gap"] = (df["open"] - df["close"].shift(1)) / df["close"].shift(1)
    df["range_pct"] = (df["high"] - df["low"]) / df["close"]
    df["body_pct"] = (df["close"] - df["open"]).abs() / (df["high"] - df["low"] + 1e-10)

    # ── 2. Momentum features ──────────────────────────────────────────────
    df["rsi_14"] = rsi(df["close"], 14) / 100.0  # normalise to [0,1]
    df["rsi_7"] = rsi(df["close"], 7) / 100.0
    df["rsi_slope"] = df["rsi_14"].diff(3)

    _macd = macd(df["close"])
    df["macd_hist"] = _macd["histogram"]
    df["macd_hist_norm"] = _macd["histogram"] / (df["close"] + 1e-10)
    df["macd_cross"] = (
        (_macd["macd"] > _macd["signal"]).astype(int)
        - (_macd["macd"] < _macd["signal"]).astype(int)
    )

    stoch = stochastic(df)
    df["stoch_k"] = stoch["k"] / 100.0
    df["stoch_d"] = stoch["d"] / 100.0
    df["stoch_kd_diff"] = df["stoch_k"] - df["stoch_d"]

    # ── 3. Trend features ─────────────────────────────────────────────────
    for span in [9, 21, 50, 200]:
        df[f"ema_{span}_dist"] = (df["close"] - ema(df["close"], span)) / df["close"]

    df["ema_alignment"] = (
        (df[f"ema_9_dist"] > df[f"ema_21_dist"]).astype(int)
        + (df[f"ema_21_dist"] > df[f"ema_50_dist"]).astype(int)
    ) / 2.0  # 0, 0.5, or 1.0

    st_df = supertrend(df, period=10, multiplier=3.0)
    df["st_direction"] = st_df["direction"].clip(-1, 1)  # -1 or 1

    # ── 4. Volatility features ────────────────────────────────────────────
    _atr = atr(df, 14)
    df["atr_pct"] = _atr / df["close"]
    df["atr_ratio_21"] = _atr / (_atr.rolling(21).mean() + 1e-10)  # ATR vs its average

    bb = bollinger_bands(df["close"], period=20, std_dev=2.0)
    df["bb_width"] = bb["bandwidth"]
    df["bb_pct_b"] = bb["pct_b"].clip(-0.5, 1.5)
    df["bb_width_ratio"] = bb["bandwidth"] / (bb["bandwidth"].rolling(20).mean() + 1e-10)

    df["hv_20"] = historical_volatility(df["close"], 20)

    # ── 5. Volume features ────────────────────────────────────────────────
    df["vol_ma20"] = df["volume"].rolling(20).mean()
    df["vol_ratio"] = df["volume"] / (df["vol_ma20"] + 1e-10)
    df["vol_trend"] = df["volume"].pct_change(5)
    df["cmf_20"] = cmf(df, 20)
    df["obv_norm"] = obv(df).pct_change(5).fillna(0).clip(-1, 1)

    # ── 6. Candle pattern features ────────────────────────────────────────
    df["upper_wick"] = (df["high"] - df[["open", "close"]].max(axis=1)) / (df["high"] - df["low"] + 1e-10)
    df["lower_wick"] = (df[["open", "close"]].min(axis=1) - df["low"]) / (df["high"] - df["low"] + 1e-10)
    df["bullish_candle"] = (df["close"] > df["open"]).astype(float)

    # ── Target label ──────────────────────────────────────────────────────
    df["label"] = (df["close"].shift(-forward_bars) > df["close"]).astype(float)
    df.loc[df.index[-forward_bars:], "label"] = float("nan")

    return df


FEATURE_COLUMNS = [
    "ret_1", "ret_3", "ret_5", "ret_10", "gap", "range_pct", "body_pct",
    "rsi_14", "rsi_7", "rsi_slope",
    "macd_hist_norm", "macd_cross",
    "stoch_k", "stoch_d", "stoch_kd_diff",
    "ema_9_dist", "ema_21_dist", "ema_50_dist", "ema_200_dist", "ema_alignment",
    "st_direction",
    "atr_pct", "atr_ratio_21",
    "bb_width", "bb_pct_b", "bb_width_ratio", "hv_20",
    "vol_ratio", "vol_trend", "cmf_20", "obv_norm",
    "upper_wick", "lower_wick", "bullish_candle",
]
