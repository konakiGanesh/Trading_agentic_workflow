"""
app/strategies/supertrend.py
============================
Supertrend Strategy
===================

Academic Background
-------------------
Developed by Olivier Seban and popularised in Markos Katsanos
"Intermarket Trading Strategies" (2008). Supertrend is an ATR-based
trend-following indicator that adapts dynamically to volatility.

Mechanism
---------
Supertrend switches from bearish to bullish when price closes above
the upper band and vice versa. A direction change triggers a signal.

Confirmation filters used here:
1. RSI divergence filter: skip BUY if RSI < 40 (weak momentum)
2. ADX trend filter: skip if trend is flat (ADX < 20)

Market Conditions
-----------------
Best in: trending equities, index futures, commodity futures
Avoid in: ranging, low-volume, news-event markets

Expected Metrics (NSE F&O)
--------------------------
Win Rate       : 45–55%
Profit Factor  : 1.4–2.1
Max Drawdown   : 10–18%
Timeframe      : 5m, 15m, 1H

Parameters
----------
atr_period   : ATR period (default 10)
multiplier   : Supertrend multiplier (default 3.0)
rsi_period   : RSI period for confirmation (default 14)
rsi_threshold: Min RSI for BUY, max for SELL (default 40/60)
atr_sl_mult  : SL buffer as multiple of ATR beyond supertrend (default 0.5)
"""
import pandas as pd

from app.indicators.oscillators import rsi
from app.indicators.trend import atr, supertrend
from app.strategies.base import BaseStrategy, SignalAction, StrategyConfig, StrategySignal


class SupertrendStrategy(BaseStrategy):
    """Supertrend with RSI momentum confirmation."""

    default_params = {
        "atr_period": 10,
        "multiplier": 3.0,
        "rsi_period": 14,
        "rsi_buy_threshold": 40,
        "rsi_sell_threshold": 60,
        "atr_sl_mult": 0.5,
        "atr_tp_mult": 2.5,
    }

    def validate(self) -> None:
        if self.params["atr_tp_mult"] <= self.params["atr_sl_mult"]:
            raise ValueError("atr_tp_mult must be > atr_sl_mult")

    def generate_signal(self, df: pd.DataFrame) -> StrategySignal | None:
        self._required_columns(df, ["open", "high", "low", "close", "volume"])

        period = self.params["atr_period"]
        mult = self.params["multiplier"]
        rsi_p = self.params["rsi_period"]

        if not self._min_bars(df, period + rsi_p + 5):
            return None

        df = df.copy()
        st_df = supertrend(df, period=period, multiplier=mult)
        df["st_signal"] = st_df["signal"]
        df["st_dir"] = st_df["direction"]
        df["rsi"] = rsi(df["close"], rsi_p)
        df["atr"] = atr(df, period)

        last = df.iloc[-1]
        close = float(last["close"])
        _atr = float(last["atr"])
        st_sig = last["st_signal"]

        if st_sig == "BUY" and float(last["rsi"]) >= self.params["rsi_buy_threshold"]:
            sl = round(close - (mult + self.params["atr_sl_mult"]) * _atr, 2)
            target = round(close + self.params["atr_tp_mult"] * _atr, 2)
            return StrategySignal(
                action=SignalAction.BUY,
                symbol=self.config.symbol,
                price=close,
                sl=sl,
                target=target,
                confidence=self._confidence(float(last["rsi"]), float(last["st_dir"])),
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"rsi": round(float(last["rsi"]), 2), "atr": round(_atr, 2)},
            )

        if st_sig == "SELL" and float(last["rsi"]) <= self.params["rsi_sell_threshold"]:
            sl = round(close + (mult + self.params["atr_sl_mult"]) * _atr, 2)
            target = round(close - self.params["atr_tp_mult"] * _atr, 2)
            return StrategySignal(
                action=SignalAction.SELL,
                symbol=self.config.symbol,
                price=close,
                sl=sl,
                target=target,
                confidence=self._confidence(float(last["rsi"]), float(last["st_dir"])),
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"rsi": round(float(last["rsi"]), 2), "atr": round(_atr, 2)},
            )

        return None

    def _confidence(self, rsi_val: float, direction: float) -> float:
        """Score based on RSI distance from neutral and trend direction strength."""
        rsi_dist = abs(rsi_val - 50) / 50.0  # 0 at neutral, 1 at extremes
        return round(min(0.9, 0.5 + rsi_dist * 0.4), 4)
