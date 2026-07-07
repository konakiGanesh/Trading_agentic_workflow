"""
app/strategies/rsi.py
=====================
RSI Divergence + Oversold/Overbought Strategy
===============================================

Academic Background
-------------------
Wilder's RSI (1978) combined with price/RSI divergence is documented in
Constance Brown's "Technical Analysis for the Trading Professional" (1999).
RSI divergence (price makes new high/low but RSI does not) is a widely
studied leading indicator of reversals.

Modes:
  1. LEVELS: Classic oversold (<30) → BUY, overbought (>70) → SELL.
  2. DIVERGENCE: Bullish/bearish divergence detection over a lookback window.

Market Conditions
-----------------
Levels: Works in ranging/sideways markets; avoid in strong trends.
Divergence: Works at trend turning points; false signals in whipsaw.

Expected Metrics
----------------
Win Rate       : 45–55% (levels), 40–50% (divergence)
Profit Factor  : 1.2–1.6
Timeframe      : 15m, 1H, 4H

Parameters
----------
rsi_period      : RSI period (default 14)
overbought      : Overbought level (default 70)
oversold        : Oversold level (default 30)
atr_period      : ATR period (default 14)
atr_sl_mult     : SL mult (default 1.5)
atr_tp_mult     : TP mult (default 2.5)
mode            : 'LEVELS' | 'DIVERGENCE' (default LEVELS)
div_lookback    : Bars to scan for divergence (default 14)
"""
import numpy as np
import pandas as pd

from app.indicators.oscillators import rsi as compute_rsi
from app.indicators.trend import atr
from app.strategies.base import BaseStrategy, SignalAction, StrategyConfig, StrategySignal


class RSIStrategy(BaseStrategy):
    """RSI-based mean reversion strategy with optional divergence detection."""

    default_params = {
        "rsi_period": 14,
        "overbought": 70,
        "oversold": 30,
        "atr_period": 14,
        "atr_sl_mult": 1.5,
        "atr_tp_mult": 2.5,
        "mode": "LEVELS",
        "div_lookback": 14,
    }

    def validate(self) -> None:
        if self.params["mode"] not in ("LEVELS", "DIVERGENCE"):
            raise ValueError("mode must be 'LEVELS' or 'DIVERGENCE'")
        if self.params["oversold"] >= self.params["overbought"]:
            raise ValueError("oversold must be < overbought")

    def generate_signal(self, df: pd.DataFrame) -> StrategySignal | None:
        self._required_columns(df, ["open", "high", "low", "close", "volume"])

        rsi_p = self.params["rsi_period"]
        atr_p = self.params["atr_period"]
        lookback = self.params["div_lookback"]

        if not self._min_bars(df, max(rsi_p, atr_p, lookback) + 5):
            return None

        df = df.copy()
        df["rsi"] = compute_rsi(df["close"], rsi_p)
        df["atr"] = atr(df, atr_p)

        if self.params["mode"] == "LEVELS":
            return self._levels_signal(df)
        return self._divergence_signal(df)

    # ── Levels mode ───────────────────────────────────────────────────────────

    def _levels_signal(self, df: pd.DataFrame) -> StrategySignal | None:
        last = df.iloc[-1]
        prev = df.iloc[-2]

        rsi_val = float(last["rsi"])
        prev_rsi = float(prev["rsi"])
        close = float(last["close"])
        _atr = float(last["atr"])
        sl_m = self.params["atr_sl_mult"]
        tp_m = self.params["atr_tp_mult"]

        # RSI crosses UP through oversold → BUY
        if prev_rsi < self.params["oversold"] and rsi_val >= self.params["oversold"]:
            confidence = round(1.0 - rsi_val / 100.0, 4)  # lower RSI = higher confidence
            return StrategySignal(
                action=SignalAction.BUY,
                symbol=self.config.symbol,
                price=close,
                sl=round(close - sl_m * _atr, 2),
                target=round(close + tp_m * _atr, 2),
                confidence=confidence,
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"rsi": round(rsi_val, 2), "mode": "LEVELS"},
            )

        # RSI crosses DOWN through overbought → SELL
        if prev_rsi > self.params["overbought"] and rsi_val <= self.params["overbought"]:
            confidence = round(rsi_val / 100.0, 4)  # higher RSI = higher short confidence
            return StrategySignal(
                action=SignalAction.SELL,
                symbol=self.config.symbol,
                price=close,
                sl=round(close + sl_m * _atr, 2),
                target=round(close - tp_m * _atr, 2),
                confidence=confidence,
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"rsi": round(rsi_val, 2), "mode": "LEVELS"},
            )

        return None

    # ── Divergence mode ───────────────────────────────────────────────────────

    def _divergence_signal(self, df: pd.DataFrame) -> StrategySignal | None:
        lookback = self.params["div_lookback"]
        window = df.iloc[-lookback:]

        if len(window) < lookback:
            return None

        close_arr = window["close"].values
        rsi_arr = window["rsi"].values

        last_close = float(df.iloc[-1]["close"])
        last_rsi = float(df.iloc[-1]["rsi"])
        _atr = float(df.iloc[-1]["atr"])
        sl_m = self.params["atr_sl_mult"]
        tp_m = self.params["atr_tp_mult"]

        # Bullish divergence: price makes lower low, RSI makes higher low
        if (
            last_close == float(np.min(close_arr))
            and last_rsi > float(rsi_arr[np.argmin(close_arr[:-1])])
            and last_rsi < 45  # confirm in oversold territory
        ):
            return StrategySignal(
                action=SignalAction.BUY,
                symbol=self.config.symbol,
                price=last_close,
                sl=round(last_close - sl_m * _atr, 2),
                target=round(last_close + tp_m * _atr, 2),
                confidence=0.7,
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"rsi": round(last_rsi, 2), "mode": "DIVERGENCE_BULL"},
            )

        # Bearish divergence: price makes higher high, RSI makes lower high
        if (
            last_close == float(np.max(close_arr))
            and last_rsi < float(rsi_arr[np.argmax(close_arr[:-1])])
            and last_rsi > 55  # confirm in overbought territory
        ):
            return StrategySignal(
                action=SignalAction.SELL,
                symbol=self.config.symbol,
                price=last_close,
                sl=round(last_close + sl_m * _atr, 2),
                target=round(last_close - tp_m * _atr, 2),
                confidence=0.7,
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"rsi": round(last_rsi, 2), "mode": "DIVERGENCE_BEAR"},
            )

        return None
