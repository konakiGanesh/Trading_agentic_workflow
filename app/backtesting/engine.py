"""
app/backtesting/engine.py
=========================
Core Backtesting Engine.

Features:
- Event-driven bar-by-bar simulation (avoids look-ahead bias)
- Supports any strategy that implements BaseStrategy
- Realistic execution: slippage on market orders, partial fills
- SL / Target / Trailing SL management
- Walk-Forward Validation (in-sample / out-of-sample split)
- Monte Carlo simulation via metrics module
- Full PerformanceMetrics output

Usage:
    engine = BacktestEngine(strategy, config)
    result = engine.run(df)
    print(result.metrics.sharpe_ratio)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from app.backtesting.metrics import PerformanceMetrics, compute_metrics, run_monte_carlo
from app.strategies.base import BaseStrategy, SignalAction, StrategySignal

# Realistic slippage: 0.05% for equities, 0.02% for index futures
_SLIPPAGE_PCT = 0.0005
# Commission per trade (round-trip): 0.03% typical for India discount brokers
_COMMISSION_PCT = 0.0003


@dataclass
class BacktestTrade:
    entry_bar: int
    entry_price: float
    side: str       # BUY | SELL
    quantity: int
    sl: float | None
    target: float | None
    exit_bar: int | None = None
    exit_price: float | None = None
    pnl: float | None = None
    exit_reason: str | None = None


@dataclass
class BacktestResult:
    strategy_name: str
    symbol: str
    timeframe: str
    in_sample_period: tuple[str, str] = ("", "")
    out_sample_period: tuple[str, str] = ("", "")
    trades: list[BacktestTrade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=pd.Series)
    metrics: PerformanceMetrics = field(default_factory=PerformanceMetrics)
    mc_95_drawdown: float = 0.0
    mc_median_equity: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        m = self.metrics
        return {
            "strategy": self.strategy_name,
            "symbol": self.symbol,
            "total_trades": m.total_trades,
            "win_rate": round(m.win_rate * 100, 2),
            "profit_factor": round(m.profit_factor, 3),
            "sharpe_ratio": round(m.sharpe_ratio, 3),
            "sortino_ratio": round(m.sortino_ratio, 3),
            "calmar_ratio": round(m.calmar_ratio, 3),
            "max_drawdown_pct": round(m.max_drawdown_pct, 2),
            "total_return_pct": round(m.total_return_pct, 2),
            "cagr_pct": round(m.cagr_pct, 2),
            "expectancy": round(m.expectancy, 2),
            "avg_trade": round(m.avg_trade, 2),
            "mc_95_drawdown": round(self.mc_95_drawdown, 2),
        }


class BacktestEngine:
    """
    Bar-by-bar backtesting engine — zero look-ahead bias.

    For each bar i:
      1. Check existing open trade for SL/Target/Trail exit
      2. Generate signal from strategy on bars[0..i]
      3. Open new trade if signal and no open trade
    """

    def __init__(
        self,
        strategy: BaseStrategy,
        initial_capital: float = 100_000.0,
        slippage_pct: float = _SLIPPAGE_PCT,
        commission_pct: float = _COMMISSION_PCT,
        trail_sl_pct: float | None = None,  # trailing SL as % of close; None = disabled
        max_open_trades: int = 1,
    ) -> None:
        self._strategy = strategy
        self._capital = initial_capital
        self._initial_capital = initial_capital
        self._slippage = slippage_pct
        self._commission = commission_pct
        self._trail_pct = trail_sl_pct
        self._max_open = max_open_trades

    def run(self, df: pd.DataFrame, min_bars_warmup: int = 50) -> BacktestResult:
        """
        Run full backtest on df.

        Args:
            df: OHLCV DataFrame (DatetimeIndex, columns: open/high/low/close/volume)
            min_bars_warmup: Skip signal generation for first N bars (indicator warmup)
        """
        equity: list[float] = [self._capital]
        open_trade: BacktestTrade | None = None
        closed_trades: list[BacktestTrade] = []
        capital = self._capital
        peak_capital = capital

        for i in range(min_bars_warmup, len(df)):
            bar = df.iloc[i]
            high = float(bar["high"])
            low = float(bar["low"])
            close = float(bar["close"])

            # ── Step 1: Check exits for open trade ────────────────────────
            if open_trade is not None:
                exit_price, exit_reason = self._check_exit(open_trade, high, low, close)

                if exit_price is not None:
                    # Apply slippage to exit
                    exit_price = self._apply_slippage(exit_price, "SELL" if open_trade.side == "BUY" else "BUY")
                    pnl = self._calc_pnl(open_trade, exit_price)
                    commission = close * open_trade.quantity * self._commission * 2
                    pnl -= commission

                    open_trade.exit_bar = i
                    open_trade.exit_price = exit_price
                    open_trade.pnl = pnl
                    open_trade.exit_reason = exit_reason

                    capital += pnl
                    peak_capital = max(peak_capital, capital)
                    closed_trades.append(open_trade)
                    open_trade = None

                elif self._trail_pct is not None and open_trade.side == "BUY":
                    # Update trailing SL
                    new_trail = close * (1 - self._trail_pct)
                    if open_trade.sl is None or new_trail > open_trade.sl:
                        open_trade.sl = round(new_trail, 2)

            # ── Step 2: Generate signal ───────────────────────────────────
            if open_trade is None and len(closed_trades) <= self._max_open:
                window = df.iloc[: i + 1]
                try:
                    signal = self._strategy.generate_signal(window)
                except Exception:
                    signal = None

                if signal is not None and signal.action in (SignalAction.BUY, SignalAction.SELL):
                    entry_price = self._apply_slippage(
                        signal.price, signal.action.value
                    )
                    qty = self._size_position(entry_price, signal.sl, capital)

                    if qty > 0:
                        open_trade = BacktestTrade(
                            entry_bar=i,
                            entry_price=entry_price,
                            side=signal.action.value,
                            quantity=qty,
                            sl=signal.sl,
                            target=signal.target,
                        )

            equity.append(capital)

        # ── Force-close any open trade at end ─────────────────────────────
        if open_trade is not None:
            last_close = float(df.iloc[-1]["close"])
            pnl = self._calc_pnl(open_trade, last_close)
            open_trade.exit_bar = len(df) - 1
            open_trade.exit_price = last_close
            open_trade.pnl = pnl
            open_trade.exit_reason = "END_OF_DATA"
            capital += pnl
            closed_trades.append(open_trade)
            equity.append(capital)

        # ── Build result ──────────────────────────────────────────────────
        eq_series = pd.Series(equity, dtype=float)
        pnls = pd.Series([t.pnl or 0.0 for t in closed_trades], dtype=float)

        metrics = compute_metrics(pnls, eq_series)

        # Monte Carlo
        if len(pnls) > 10:
            mc_dd, mc_eq = run_monte_carlo(pnls, initial_capital=self._initial_capital)
            metrics.mc_95_drawdown = mc_dd
            metrics.mc_median_final_equity = mc_eq
        else:
            mc_dd, mc_eq = 0.0, float(eq_series.iloc[-1])

        return BacktestResult(
            strategy_name=self._strategy.name,
            symbol=self._strategy.config.symbol,
            timeframe=self._strategy.config.timeframe,
            trades=closed_trades,
            equity_curve=eq_series,
            metrics=metrics,
            mc_95_drawdown=mc_dd,
            mc_median_equity=mc_eq,
            params=self._strategy.params,
        )

    def walk_forward(
        self,
        df: pd.DataFrame,
        n_splits: int = 5,
        train_pct: float = 0.7,
        min_bars_warmup: int = 50,
    ) -> list[BacktestResult]:
        """
        Walk-Forward Validation.

        Splits data into n_splits windows, each with train_pct in-sample
        and (1-train_pct) out-of-sample. Returns results for each OOS period.

        This tests whether the strategy is robust or curve-fit.
        """
        results: list[BacktestResult] = []
        window_size = len(df) // n_splits

        for fold in range(n_splits):
            start = fold * window_size
            end = start + window_size
            if end > len(df):
                break

            fold_df = df.iloc[start:end]
            split_idx = int(len(fold_df) * train_pct)
            oos_df = fold_df.iloc[split_idx:]

            if len(oos_df) < min_bars_warmup + 10:
                continue

            # Use full fold for warmup (in-sample trains indicators)
            engine = BacktestEngine(
                self._strategy,
                initial_capital=self._initial_capital,
                slippage_pct=self._slippage,
                commission_pct=self._commission,
                trail_sl_pct=self._trail_pct,
            )
            result = engine.run(fold_df, min_bars_warmup=split_idx)
            result.in_sample_period = (
                str(fold_df.index[0].date()), str(fold_df.index[split_idx - 1].date())
            )
            result.out_sample_period = (
                str(oos_df.index[0].date()), str(oos_df.index[-1].date())
            )
            results.append(result)

        return results

    # ── Private helpers ───────────────────────────────────────────────────────

    def _check_exit(
        self,
        trade: BacktestTrade,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float | None, str | None]:
        """Return (exit_price, reason) or (None, None) if no exit."""
        if trade.side == "BUY":
            if trade.sl is not None and low <= trade.sl:
                return trade.sl, "SL_HIT"
            if trade.target is not None and high >= trade.target:
                return trade.target, "TARGET_HIT"
        else:  # SELL
            if trade.sl is not None and high >= trade.sl:
                return trade.sl, "SL_HIT"
            if trade.target is not None and low <= trade.target:
                return trade.target, "TARGET_HIT"
        return None, None

    def _apply_slippage(self, price: float, side: str) -> float:
        slip = price * self._slippage
        return round(price + slip if side == "BUY" else price - slip, 2)

    def _calc_pnl(self, trade: BacktestTrade, exit_price: float) -> float:
        if trade.side == "BUY":
            return (exit_price - trade.entry_price) * trade.quantity
        return (trade.entry_price - exit_price) * trade.quantity

    def _size_position(
        self,
        entry: float,
        sl: float | None,
        capital: float,
        max_risk_pct: float = 0.01,
    ) -> int:
        """Fixed-fraction position sizing: risk 1% of capital per trade."""
        if sl is None or sl <= 0:
            sl_dist = entry * 0.01  # fallback: 1% of price
        else:
            sl_dist = abs(entry - sl)

        if sl_dist <= 0 or entry <= 0:
            return 1

        risk_amount = capital * max_risk_pct
        qty = int(risk_amount / sl_dist)
        return max(1, qty)
