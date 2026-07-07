"""
tests/unit/test_backtesting.py
===============================
Unit tests for the backtesting engine and metrics.
"""
import numpy as np
import pandas as pd
import pytest

from app.backtesting.engine import BacktestEngine, BacktestResult
from app.backtesting.metrics import PerformanceMetrics, compute_metrics, run_monte_carlo
from app.strategies.base import StrategyConfig
from app.strategies.ema_cross import EMACrossStrategy


def make_trending_df(n: int = 500, direction: float = 0.3) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    closes = 1000 + np.arange(n) * direction + rng.normal(0, 3, n)
    opens = closes + rng.normal(0, 1, n)
    highs = np.maximum(opens, closes) + rng.uniform(0, 5, n)
    lows = np.minimum(opens, closes) - rng.uniform(0, 5, n)
    vols = rng.integers(100_000, 500_000, n).astype(float)
    idx = pd.date_range("2023-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=idx,
    )


@pytest.fixture
def strategy():
    config = StrategyConfig("RELIANCE", "NSE_EQ", "15m")
    s = EMACrossStrategy(config)
    s.validate()
    return s


class TestBacktestEngine:
    def test_run_returns_result(self, strategy):
        df = make_trending_df(300)
        engine = BacktestEngine(strategy, initial_capital=100_000)
        result = engine.run(df, min_bars_warmup=50)
        assert isinstance(result, BacktestResult)
        assert result.strategy_name == "EMACrossStrategy"

    def test_equity_curve_starts_at_capital(self, strategy):
        df = make_trending_df(300)
        engine = BacktestEngine(strategy, initial_capital=100_000)
        result = engine.run(df)
        assert float(result.equity_curve.iloc[0]) == 100_000.0

    def test_all_trades_have_pnl(self, strategy):
        df = make_trending_df(300)
        engine = BacktestEngine(strategy)
        result = engine.run(df)
        for trade in result.closed_trades:
            assert trade.pnl is not None

    def test_walk_forward_returns_multiple_results(self, strategy):
        df = make_trending_df(1000)
        engine = BacktestEngine(strategy)
        results = engine.walk_forward(df, n_splits=3, train_pct=0.7)
        assert len(results) >= 1

    def test_summary_keys_present(self, strategy):
        df = make_trending_df(300)
        engine = BacktestEngine(strategy)
        result = engine.run(df)
        summary = result.summary()
        required = ["win_rate", "profit_factor", "sharpe_ratio", "max_drawdown_pct"]
        for key in required:
            assert key in summary


class TestMetrics:
    def test_empty_returns_zero_metrics(self):
        m = compute_metrics(pd.Series([], dtype=float), pd.Series([], dtype=float))
        assert m.total_trades == 0
        assert m.sharpe_ratio == 0.0

    def test_positive_trades_positive_metrics(self):
        pnls = pd.Series([100.0, 200.0, -50.0, 150.0, -30.0] * 10)
        equity = pd.Series(100_000 + pnls.cumsum())
        m = compute_metrics(pnls, equity)
        assert m.total_trades == 50
        assert m.winning_trades == 30
        assert m.win_rate == pytest.approx(0.6, abs=0.01)
        assert m.profit_factor > 1.0

    def test_monte_carlo_returns_tuple(self):
        pnls = pd.Series([100.0, -50.0] * 50)
        mc_dd, mc_eq = run_monte_carlo(pnls, initial_capital=100_000, n_simulations=100)
        assert mc_dd <= 0.0 or mc_dd == 0.0
        assert mc_eq > 0
