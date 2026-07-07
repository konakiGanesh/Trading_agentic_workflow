"""
app/backtesting/metrics.py
==========================
Performance metrics for backtesting results.

All functions accept a pandas Series of trade P&L values (returns).
Returns typed dataclasses for clean consumption by the backtesting engine.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class PerformanceMetrics:
    """Complete set of performance statistics for a strategy backtest."""

    # ── Return metrics ────────────────────────────────────────────────────
    total_return_pct: float = 0.0
    annualised_return_pct: float = 0.0
    cagr_pct: float = 0.0

    # ── Risk metrics ──────────────────────────────────────────────────────
    max_drawdown_pct: float = 0.0
    max_drawdown_duration_bars: int = 0
    volatility_annualised: float = 0.0

    # ── Risk-adjusted returns ─────────────────────────────────────────────
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    omega_ratio: float = 0.0

    # ── Trade statistics ──────────────────────────────────────────────────
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    avg_trade: float = 0.0
    best_trade: float = 0.0
    worst_trade: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    avg_holding_bars: float = 0.0

    # ── Monte Carlo ───────────────────────────────────────────────────────
    mc_95_drawdown: float = 0.0
    mc_median_final_equity: float = 0.0


def compute_metrics(
    trade_pnls: pd.Series,
    equity_curve: pd.Series,
    risk_free_rate: float = 0.06,  # 6% annual (approximate RBI repo rate)
    trading_days_per_year: int = 252,
    avg_holding_bars: float = 0.0,
) -> PerformanceMetrics:
    """
    Compute all performance metrics from a series of trade P&Ls and equity curve.

    Args:
        trade_pnls: Series of individual trade P&L values (INR amounts).
        equity_curve: Series of equity values over time.
        risk_free_rate: Annual risk-free rate for Sharpe/Sortino computation.
        trading_days_per_year: Used for annualisation.
        avg_holding_bars: Average bars held per trade (for reporting).
    """
    m = PerformanceMetrics()

    if len(trade_pnls) == 0 or equity_curve.empty:
        return m

    # ── Returns ───────────────────────────────────────────────────────────
    initial = float(equity_curve.iloc[0])
    final = float(equity_curve.iloc[-1])

    m.total_return_pct = ((final - initial) / initial) * 100 if initial > 0 else 0.0
    n_bars = len(equity_curve)
    years = n_bars / (trading_days_per_year * 6.5 * 4)  # approx 15-min bars/year
    years = max(years, 1 / trading_days_per_year)
    m.cagr_pct = ((final / initial) ** (1 / years) - 1) * 100 if initial > 0 else 0.0
    m.annualised_return_pct = m.cagr_pct

    # ── Drawdown ──────────────────────────────────────────────────────────
    rolling_peak = equity_curve.cummax()
    drawdown = (equity_curve - rolling_peak) / rolling_peak
    m.max_drawdown_pct = float(drawdown.min()) * 100

    # Drawdown duration
    in_dd = drawdown < 0
    dd_duration = _max_consecutive_true(in_dd)
    m.max_drawdown_duration_bars = dd_duration

    # ── Volatility ────────────────────────────────────────────────────────
    pct_returns = equity_curve.pct_change().dropna()
    bars_per_year = trading_days_per_year * 6.5 * 4  # 15-min bars
    m.volatility_annualised = float(pct_returns.std()) * math.sqrt(bars_per_year) * 100

    # ── Sharpe ────────────────────────────────────────────────────────────
    rf_per_bar = risk_free_rate / bars_per_year
    excess = pct_returns - rf_per_bar
    m.sharpe_ratio = float(excess.mean() / (excess.std() + 1e-10) * math.sqrt(bars_per_year))

    # ── Sortino ───────────────────────────────────────────────────────────
    downside = excess[excess < 0]
    downside_std = float(downside.std()) if len(downside) > 0 else 1e-10
    m.sortino_ratio = float(
        excess.mean() / (downside_std + 1e-10) * math.sqrt(bars_per_year)
    )

    # ── Calmar ────────────────────────────────────────────────────────────
    m.calmar_ratio = (
        m.cagr_pct / abs(m.max_drawdown_pct) if m.max_drawdown_pct != 0 else 0.0
    )

    # ── Trade statistics ──────────────────────────────────────────────────
    m.total_trades = len(trade_pnls)
    winners = trade_pnls[trade_pnls > 0]
    losers = trade_pnls[trade_pnls <= 0]

    m.winning_trades = len(winners)
    m.losing_trades = len(losers)
    m.win_rate = m.winning_trades / m.total_trades if m.total_trades > 0 else 0.0

    gross_profit = float(winners.sum()) if len(winners) > 0 else 0.0
    gross_loss = abs(float(losers.sum())) if len(losers) > 0 else 0.0
    m.profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    m.avg_win = float(winners.mean()) if len(winners) > 0 else 0.0
    m.avg_loss = float(losers.mean()) if len(losers) > 0 else 0.0
    m.avg_trade = float(trade_pnls.mean())
    m.best_trade = float(trade_pnls.max())
    m.worst_trade = float(trade_pnls.min())

    m.expectancy = m.win_rate * m.avg_win + (1 - m.win_rate) * m.avg_loss

    # Consecutive wins/losses
    m.max_consecutive_wins = _max_consecutive_true(trade_pnls > 0)
    m.max_consecutive_losses = _max_consecutive_true(trade_pnls <= 0)

    m.avg_holding_bars = avg_holding_bars

    # ── Omega ratio ───────────────────────────────────────────────────────
    threshold = rf_per_bar
    gains = (pct_returns - threshold).clip(lower=0).sum()
    losses = (threshold - pct_returns).clip(lower=0).sum()
    m.omega_ratio = float(gains / losses) if losses > 0 else float("inf")

    return m


def run_monte_carlo(
    trade_pnls: pd.Series,
    initial_capital: float = 100_000,
    n_simulations: int = 1000,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """
    Monte Carlo simulation via random resampling of trades.

    Returns:
        (max_drawdown_at_confidence, median_final_equity)
    """
    if len(trade_pnls) == 0:
        return 0.0, initial_capital

    rng = np.random.default_rng(42)
    max_drawdowns: list[float] = []
    final_equities: list[float] = []

    for _ in range(n_simulations):
        shuffled = rng.choice(trade_pnls.values, size=len(trade_pnls), replace=True)
        equity = np.cumsum(np.insert(shuffled, 0, initial_capital))
        peak = np.maximum.accumulate(equity)
        dd = (equity - peak) / (peak + 1e-10)
        max_drawdowns.append(float(dd.min()))
        final_equities.append(float(equity[-1]))

    mc_dd = float(np.percentile(max_drawdowns, (1 - confidence) * 100))
    mc_median = float(np.median(final_equities))
    return mc_dd * 100, mc_median


def _max_consecutive_true(series: pd.Series) -> int:
    """Return the length of the longest True run in a boolean Series."""
    if series.empty:
        return 0
    max_count = count = 0
    for val in series:
        if val:
            count += 1
            max_count = max(max_count, count)
        else:
            count = 0
    return max_count
