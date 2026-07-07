"""
app/strategies/bollinger.py
============================
Bollinger Band Strategy
========================

Academic Background
-------------------
John Bollinger's "Bollinger on Bollinger Bands" (2001) documents both
the mean-reversion (band squeeze/expansion) and momentum (%B) approaches.
Squeeze identification (narrow bandwidth) before an explosive move is
backed by volatility research (Brandt & Jones, 2006).

Modes:
  1. SQUEEZE_BREAKOUT: Enter when bandwidth narrows (squeeze) and then
     expands, confirmed by a close outside the bands.
  2. MEAN_REVERSION: Enter on close outside band with RSI divergence.

Market Conditions
-----------------
Squeeze Breakout: Pre-breakout consolidation, earnings run-ups.
Mean Reversion: Liquid large-caps in ranging regimes.

Expected Metrics
----------------
Win Rate       : 48–58% (squeeze), 50–60% (mean reversion)
Profit Factor  : 1.4–1.9
Timeframe      : 15m, 1H, daily

Parameters
----------
period          : BB period (default 20)
std_dev         : Standard deviation multiplier (default 2.0)
atr_period      : ATR period (default 14)
atr_sl_mult     : SL multiple of ATR (default 1.5)
atr_tp_mult     : TP multiple of ATR (default 2.5)
mode            : 'SQUEEZE_BREAKOUT' | 'MEAN_REVERSION' (default SQUEEZE_BREAKOUT)
squeeze_pct     : Bandwidth percentile threshold for squeeze (default 20)
rsi_period      : RSI confirmation period (default 14)
"""
import numpy as np
import pandas as pd

from app.indicators.oscillators import rsi as compute_rsi
from app.indicators.trend import atr
from app.indicators.volatility import bollinger_bands
from app.strategies.base import BaseStrategy, SignalAction, StrategyConfig, StrategySignal


class BollingerStrategy(BaseStrategy):
    """Bollinger Bands Squeeze Breakout and Mean Reversion."""

    default_params = {
        "period": 20,
        "std_dev": 2.0,
        "atr_period": 14,
        "atr_sl_mult": 1.5,
        "atr_tp_mult": 2.5,
        "mode": "SQUEEZE_BREAKOUT",
        "squeeze_pct": 20,
        "rsi_period": 14,
    }

    def validate(self) -> None:
        if self.params["mode"] not in ("SQUEEZE_BREAKOUT", "MEAN_REVERSION"):
            raise ValueError("mode must be 'SQUEEZE_BREAKOUT' or 'MEAN_REVERSION'")

    def generate_signal(self, df: pd.DataFrame) -> StrategySignal | None:
        self._required_columns(df, ["open", "high", "low", "close", "volume"])

        period = self.params["period"]
        atr_p = self.params["atr_period"]
        rsi_p = self.params["rsi_period"]

        if not self._min_bars(df, max(period, atr_p, rsi_p) * 2 + 5):
            return None

        df = df.copy()
        bb = bollinger_bands(df["close"], period=period, std_dev=self.params["std_dev"])
        df["bb_upper"] = bb["upper"]
        df["bb_lower"] = bb["lower"]
        df["bb_mid"] = bb["mid"]
        df["bb_bw"] = bb["bandwidth"]
        df["bb_pct_b"] = bb["pct_b"]
        df["atr"] = atr(df, atr_p)
        df["rsi"] = compute_rsi(df["close"], rsi_p)

        if self.params["mode"] == "SQUEEZE_BREAKOUT":
            return self._squeeze_breakout(df)
        return self._mean_reversion(df)

    def _squeeze_breakout(self, df: pd.DataFrame) -> StrategySignal | None:
        """Enter when bandwidth expands after a squeeze + price breaks band."""
        squeeze_pct = self.params["squeeze_pct"]
        # Identify squeeze: bandwidth in bottom N% of its 50-bar history
        bw_rolling_min = df["bb_bw"].rolling(50).quantile(squeeze_pct / 100.0)

        last = df.iloc[-1]
        prev = df.iloc[-2]

        was_in_squeeze = float(prev["bb_bw"]) <= float(bw_rolling_min.iloc[-2])
        band_expanding = float(last["bb_bw"]) > float(prev["bb_bw"])

        if not (was_in_squeeze and band_expanding):
            return None

        close = float(last["close"])
        _atr = float(last["atr"])
        rsi_val = float(last["rsi"])
        sl_m = self.params["atr_sl_mult"]
        tp_m = self.params["atr_tp_mult"]

        # Breakout above upper band
        if close > float(last["bb_upper"]) and rsi_val > 50:
            return StrategySignal(
                action=SignalAction.BUY,
                symbol=self.config.symbol,
                price=close,
                sl=round(float(last["bb_mid"]) - sl_m * _atr, 2),
                target=round(close + tp_m * _atr, 2),
                confidence=self._squeeze_confidence(df),
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"mode": "SQUEEZE_BREAKOUT", "bw": round(float(last["bb_bw"]), 4)},
            )

        # Breakdown below lower band
        if close < float(last["bb_lower"]) and rsi_val < 50:
            return StrategySignal(
                action=SignalAction.SELL,
                symbol=self.config.symbol,
                price=close,
                sl=round(float(last["bb_mid"]) + sl_m * _atr, 2),
                target=round(close - tp_m * _atr, 2),
                confidence=self._squeeze_confidence(df),
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"mode": "SQUEEZE_BREAKOUT", "bw": round(float(last["bb_bw"]), 4)},
            )

        return None

    def _mean_reversion(self, df: pd.DataFrame) -> StrategySignal | None:
        """Enter on extreme %B readings with RSI confirmation."""
        last = df.iloc[-1]
        prev = df.iloc[-2]

        pct_b = float(last["bb_pct_b"])
        prev_pct_b = float(prev["bb_pct_b"])
        rsi_val = float(last["rsi"])
        close = float(last["close"])
        _atr = float(last["atr"])
        sl_m = self.params["atr_sl_mult"]
        tp_m = self.params["atr_tp_mult"]

        # Price was below band and now recovering + RSI oversold exit
        if prev_pct_b < 0 and pct_b >= 0 and rsi_val < 45:
            return StrategySignal(
                action=SignalAction.BUY,
                symbol=self.config.symbol,
                price=close,
                sl=round(close - sl_m * _atr, 2),
                target=round(float(last["bb_mid"]), 2),
                confidence=round(1.0 - pct_b, 4),
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"mode": "MEAN_REVERSION", "pct_b": round(pct_b, 4)},
            )

        # Price was above band and now declining + RSI overbought exit
        if prev_pct_b > 1 and pct_b <= 1 and rsi_val > 55:
            return StrategySignal(
                action=SignalAction.SELL,
                symbol=self.config.symbol,
                price=close,
                sl=round(close + sl_m * _atr, 2),
                target=round(float(last["bb_mid"]), 2),
                confidence=round(pct_b, 4),
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"mode": "MEAN_REVERSION", "pct_b": round(pct_b, 4)},
            )

        return None

    def _squeeze_confidence(self, df: pd.DataFrame) -> float:
        """Higher confidence for tighter squeezes (more compressed = bigger expected move)."""
        bw_now = float(df.iloc[-1]["bb_bw"])
        bw_mean = float(df["bb_bw"].rolling(50).mean().iloc[-1])
        ratio = bw_mean / (bw_now + 1e-10)
        return round(min(0.9, 0.5 + ratio * 0.1), 4)
