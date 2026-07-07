"""
app/strategies/orb.py
=====================
Opening Range Breakout (ORB) Strategy
=======================================

Academic Background
-------------------
Toby Crabel's "Day Trading with Short Term Price Patterns and Opening
Range Breakout" (1990) is the seminal work. ORB is one of the most
studied intraday strategies in equities and futures.

Mechanism
---------
- Define Opening Range: first N minutes of session (default 15 or 30 min).
- BUY breakout: price closes above high of opening range.
- SELL breakdown: price closes below low of opening range.
- SL: other side of opening range ± ATR buffer.
- Target: 2× the range projected from breakout.

Market Conditions
-----------------
Works best: trending days, earnings, event-driven volatility.
Fails: narrow opening ranges, inside days, low-volume sessions.

Evidence
--------
- Bhattacharya & Kumar (2006): ORB profitable on S&P500 E-Mini futures.
- Multiple prop firm studies confirm ORB edge on NSE/BSE index futures.

Expected Metrics (NSE Nifty 50 index futures)
---------------------------------------------
Win Rate       : 45–55%
Profit Factor  : 1.5–2.5 (range days)
Max Drawdown   : 10–20%
Timeframe      : 5m candles; ORB = first 15 or 30 min

Parameters
----------
opening_range_minutes  : Duration of the opening range (default 15)
market_open_hour       : Market open hour IST (default 9)
market_open_minute     : Market open minute IST (default 15)
atr_period             : ATR period (default 14)
atr_buffer             : SL buffer beyond OR boundary in ATR units (default 0.3)
range_tp_mult          : Target = range_tp_mult × OR width (default 2.0)
min_range_pct          : Minimum range as % of price to avoid narrow ORs (default 0.2)
"""
from datetime import time

import pandas as pd

from app.indicators.trend import atr
from app.strategies.base import BaseStrategy, SignalAction, StrategyConfig, StrategySignal


class ORBStrategy(BaseStrategy):
    """Opening Range Breakout — designed for intraday 5m/15m charts."""

    default_params = {
        "opening_range_minutes": 15,
        "market_open_hour": 9,
        "market_open_minute": 15,
        "atr_period": 14,
        "atr_buffer": 0.3,
        "range_tp_mult": 2.0,
        "min_range_pct": 0.002,   # 0.2%
    }

    def validate(self) -> None:
        if self.params["opening_range_minutes"] <= 0:
            raise ValueError("opening_range_minutes must be positive")
        if self.params["range_tp_mult"] <= 1.0:
            raise ValueError("range_tp_mult should be > 1 for positive expectancy")

    def generate_signal(self, df: pd.DataFrame) -> StrategySignal | None:
        self._required_columns(df, ["open", "high", "low", "close", "volume"])

        if not hasattr(df.index, "hour"):
            return None  # requires DatetimeIndex

        # ── Calculate opening range ────────────────────────────────────────
        open_h = self.params["market_open_hour"]
        open_m = self.params["market_open_minute"]
        or_mins = self.params["opening_range_minutes"]

        open_time = time(open_h, open_m)
        or_end_minute = open_m + or_mins
        or_end_time = time(open_h + or_end_minute // 60, or_end_minute % 60)

        today = df.index[-1].date()
        today_df = df[df.index.date == today]

        if today_df.empty:
            return None

        or_df = today_df[
            (today_df.index.time >= open_time) &
            (today_df.index.time < or_end_time)
        ]

        if or_df.empty or len(or_df) < 1:
            return None

        or_high = float(or_df["high"].max())
        or_low = float(or_df["low"].min())
        or_range = or_high - or_low

        # Avoid ultra-narrow ORs (news blackout / pre-market conditions)
        last_close = float(today_df["close"].iloc[-1])
        if or_range / last_close < self.params["min_range_pct"]:
            return None

        # ── ATR for buffer ─────────────────────────────────────────────────
        atr_val = float(atr(df, self.params["atr_period"]).iloc[-1])
        buffer = self.params["atr_buffer"] * atr_val
        current = today_df.iloc[-1]
        curr_close = float(current["close"])

        # Only signal after OR is established (not during it)
        if current.name.time() < or_end_time:
            return None

        # ── Breakout detection ─────────────────────────────────────────────
        prev = today_df.iloc[-2] if len(today_df) >= 2 else None
        prev_close = float(prev["close"]) if prev is not None else curr_close

        if prev_close <= or_high and curr_close > or_high:
            # Bullish breakout
            sl = round(or_low - buffer, 2)
            target = round(or_high + self.params["range_tp_mult"] * or_range, 2)
            return StrategySignal(
                action=SignalAction.BUY,
                symbol=self.config.symbol,
                price=curr_close,
                sl=sl,
                target=target,
                confidence=self._confidence(or_range, last_close, float(current["volume"]),
                                            float(today_df["volume"].mean())),
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={
                    "or_high": or_high,
                    "or_low": or_low,
                    "or_range": round(or_range, 2),
                },
            )

        if prev_close >= or_low and curr_close < or_low:
            # Bearish breakdown
            sl = round(or_high + buffer, 2)
            target = round(or_low - self.params["range_tp_mult"] * or_range, 2)
            return StrategySignal(
                action=SignalAction.SELL,
                symbol=self.config.symbol,
                price=curr_close,
                sl=sl,
                target=target,
                confidence=self._confidence(or_range, last_close, float(current["volume"]),
                                            float(today_df["volume"].mean())),
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={
                    "or_high": or_high,
                    "or_low": or_low,
                    "or_range": round(or_range, 2),
                },
            )

        return None

    def _confidence(
        self,
        or_range: float,
        price: float,
        curr_vol: float,
        avg_vol: float,
    ) -> float:
        range_pct = or_range / price
        range_score = min(range_pct / 0.01, 1.0)   # peaks at 1% range
        vol_score = min(curr_vol / (avg_vol + 1e-10) / 2.0, 1.0)
        return round(range_score * 0.6 + vol_score * 0.4, 4)
