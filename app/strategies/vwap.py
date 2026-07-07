"""
app/strategies/vwap.py
======================
VWAP Mean Reversion & Trend Strategy
======================================

Academic Background
-------------------
VWAP (Volume Weighted Average Price) is the institutional benchmark for
intraday execution quality (Berkowitz, Logue & Noser, 1988). Price
deviation from VWAP and subsequent reversion is a well-documented
microstructure phenomenon.

Two modes (selectable via params):
  1. MEAN_REVERSION: Enter when price deviates ≥ N×ATR from VWAP, target VWAP.
  2. BREAKOUT: Enter when price breaks above/below VWAP with volume confirmation.

Market Conditions
-----------------
Mean Reversion works best: liquid large-caps (NIFTY50 stocks), index ETFs
Breakout works best: volatile mid-caps, post-news moves

Expected Metrics
----------------
Win Rate       : 50–60% (mean-reversion), 40–50% (breakout)
Profit Factor  : 1.3–1.8
Max Drawdown   : 8–15%
Timeframe      : 1m, 5m, 15m (intraday only; VWAP resets daily)

Parameters
----------
mode              : 'MEAN_REVERSION' | 'BREAKOUT' (default MEAN_REVERSION)
dev_threshold_atr : Entry when price is this many ATRs from VWAP (default 1.5)
atr_period        : ATR period (default 14)
atr_sl_mult       : SL multiple of ATR (default 1.0)
atr_tp_mult       : TP multiple of ATR (default 2.0)
min_volume_ratio  : Minimum volume vs avg for confirmation (default 1.2)
"""
import pandas as pd

from app.indicators.trend import atr
from app.indicators.volume import vwap as compute_vwap
from app.strategies.base import BaseStrategy, SignalAction, StrategyConfig, StrategySignal


class VWAPStrategy(BaseStrategy):
    """VWAP Mean Reversion / Breakout strategy."""

    default_params = {
        "mode": "MEAN_REVERSION",
        "dev_threshold_atr": 1.5,
        "atr_period": 14,
        "atr_sl_mult": 1.0,
        "atr_tp_mult": 2.0,
        "min_volume_ratio": 1.2,
        "volume_ma_period": 20,
    }

    def validate(self) -> None:
        if self.params["mode"] not in ("MEAN_REVERSION", "BREAKOUT"):
            raise ValueError("mode must be 'MEAN_REVERSION' or 'BREAKOUT'")
        if self.params["atr_tp_mult"] <= self.params["atr_sl_mult"]:
            raise ValueError("atr_tp_mult must be > atr_sl_mult")

    def generate_signal(self, df: pd.DataFrame) -> StrategySignal | None:
        self._required_columns(df, ["open", "high", "low", "close", "volume"])

        atr_p = self.params["atr_period"]
        vol_p = self.params["volume_ma_period"]

        if not self._min_bars(df, max(atr_p, vol_p) + 2):
            return None

        df = df.copy()
        df["vwap"] = compute_vwap(df)
        df["atr"] = atr(df, atr_p)
        df["vol_ma"] = df["volume"].rolling(vol_p).mean()

        last = df.iloc[-1]
        prev = df.iloc[-2]

        close = float(last["close"])
        _vwap = float(last["vwap"])
        _atr = float(last["atr"])
        vol_ratio = float(last["volume"]) / (float(last["vol_ma"]) + 1e-10)
        dev = close - _vwap
        dev_atr = abs(dev) / (_atr + 1e-10)

        if self.params["mode"] == "MEAN_REVERSION":
            return self._mean_reversion_signal(
                close, _vwap, _atr, dev, dev_atr, vol_ratio
            )
        else:
            return self._breakout_signal(
                df, close, _vwap, _atr, vol_ratio
            )

    def _mean_reversion_signal(
        self,
        close: float,
        vwap_val: float,
        _atr: float,
        dev: float,
        dev_atr: float,
        vol_ratio: float,
    ) -> StrategySignal | None:
        thresh = self.params["dev_threshold_atr"]
        sl_m = self.params["atr_sl_mult"]
        tp_m = self.params["atr_tp_mult"]
        min_vol = self.params["min_volume_ratio"]

        if dev_atr < thresh or vol_ratio < min_vol:
            return None

        confidence = round(min(0.9, 0.5 + (dev_atr - thresh) * 0.1), 4)

        if dev > 0:
            # Price far above VWAP → SHORT back to VWAP
            sl = round(close + sl_m * _atr, 2)
            target = round(vwap_val, 2)
            return StrategySignal(
                action=SignalAction.SELL,
                symbol=self.config.symbol,
                price=close,
                sl=sl,
                target=target,
                confidence=confidence,
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"vwap": round(vwap_val, 2), "deviation_atr": round(dev_atr, 2)},
            )
        else:
            # Price far below VWAP → LONG back to VWAP
            sl = round(close - sl_m * _atr, 2)
            target = round(vwap_val, 2)
            return StrategySignal(
                action=SignalAction.BUY,
                symbol=self.config.symbol,
                price=close,
                sl=sl,
                target=target,
                confidence=confidence,
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"vwap": round(vwap_val, 2), "deviation_atr": round(dev_atr, 2)},
            )

    def _breakout_signal(
        self,
        df: pd.DataFrame,
        close: float,
        vwap_val: float,
        _atr: float,
        vol_ratio: float,
    ) -> StrategySignal | None:
        prev = df.iloc[-2]
        sl_m = self.params["atr_sl_mult"]
        tp_m = self.params["atr_tp_mult"]
        min_vol = self.params["min_volume_ratio"]

        if vol_ratio < min_vol:
            return None

        prev_close = float(prev["close"])
        prev_vwap = float(prev["vwap"])

        # Bullish VWAP cross
        if prev_close < prev_vwap and close > vwap_val:
            return StrategySignal(
                action=SignalAction.BUY,
                symbol=self.config.symbol,
                price=close,
                sl=round(vwap_val - sl_m * _atr, 2),
                target=round(close + tp_m * _atr, 2),
                confidence=min(0.85, 0.6 + (vol_ratio - 1) * 0.1),
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"vwap": round(vwap_val, 2), "vol_ratio": round(vol_ratio, 2)},
            )

        # Bearish VWAP cross
        if prev_close > prev_vwap and close < vwap_val:
            return StrategySignal(
                action=SignalAction.SELL,
                symbol=self.config.symbol,
                price=close,
                sl=round(vwap_val + sl_m * _atr, 2),
                target=round(close - tp_m * _atr, 2),
                confidence=min(0.85, 0.6 + (vol_ratio - 1) * 0.1),
                timeframe=self.config.timeframe,
                strategy_name=self.name,
                metadata={"vwap": round(vwap_val, 2), "vol_ratio": round(vol_ratio, 2)},
            )

        return None
