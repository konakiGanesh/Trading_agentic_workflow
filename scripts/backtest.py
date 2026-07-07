#!/usr/bin/env python
"""
scripts/backtest.py
===================
CLI tool for running strategy backtests.

Usage:
  python scripts/backtest.py --strategy EMA_CROSS --symbol RELIANCE.NS --timeframe 15m --period 1y

Options:
  --strategy    : Strategy name (EMA_CROSS | SUPERTREND | RSI | VWAP | ORB | BOLLINGER)
  --symbol      : yfinance symbol (e.g., RELIANCE.NS, NIFTY50.NS)
  --timeframe   : Candle timeframe (1m | 5m | 15m | 30m | 1H | 1D)
  --period      : Historical period (1mo | 3mo | 6mo | 1y | 2y | 5y)
  --capital     : Initial capital in INR (default 100000)
  --walk-forward: Run walk-forward validation
  --params      : JSON string of strategy params (e.g., '{"fast_period": 9}')
"""
import argparse
import json
import sys
from pathlib import Path

# Ensure app is on path when running from repo root
sys.path.insert(0, str(Path(__file__).parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Trading Agent Backtester")
    parser.add_argument("--strategy", required=True, help="Strategy name")
    parser.add_argument("--symbol", default="RELIANCE.NS", help="yfinance symbol")
    parser.add_argument("--timeframe", default="15m", help="Candle timeframe")
    parser.add_argument("--period", default="1y", help="Historical period")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Initial capital INR")
    parser.add_argument("--walk-forward", action="store_true", help="Run walk-forward validation")
    parser.add_argument("--params", type=str, default="{}", help="Strategy params JSON")
    args = parser.parse_args()

    from app.backtesting.data_loader import load_yfinance
    from app.backtesting.engine import BacktestEngine
    from app.strategies.base import StrategyConfig
    from app.strategies.engine import STRATEGY_CATALOGUE

    # ── Validate strategy ─────────────────────────────────────────────────
    klass = STRATEGY_CATALOGUE.get(args.strategy)
    if klass is None:
        print(f"ERROR: Unknown strategy '{args.strategy}'")
        print(f"Available: {list(STRATEGY_CATALOGUE.keys())}")
        sys.exit(1)

    # ── Load data ─────────────────────────────────────────────────────────
    print(f"\nLoading {args.symbol} [{args.timeframe}] for period {args.period}...")
    try:
        df = load_yfinance(args.symbol, timeframe=args.timeframe, period=args.period)
    except ImportError:
        print("ERROR: yfinance not installed. Run: pip install yfinance")
        sys.exit(1)

    print(f"Loaded {len(df)} bars ({df.index[0].date()} to {df.index[-1].date()})")

    # ── Build strategy ────────────────────────────────────────────────────
    params = json.loads(args.params)
    config = StrategyConfig(
        symbol=args.symbol,
        exchange="NSE_EQ",
        timeframe=args.timeframe,
        params=params,
    )
    strategy = klass(config)
    try:
        strategy.validate()
    except ValueError as e:
        print(f"ERROR: Invalid strategy params: {e}")
        sys.exit(1)

    engine = BacktestEngine(strategy, initial_capital=args.capital)

    # ── Run backtest ──────────────────────────────────────────────────────
    if args.walk_forward:
        print(f"\nRunning Walk-Forward Validation (5 folds)...")
        results = engine.walk_forward(df, n_splits=5)
        for i, r in enumerate(results, 1):
            s = r.summary()
            print(f"\nFold {i} | OOS: {r.out_sample_period[0]} → {r.out_sample_period[1]}")
            _print_summary(s)
    else:
        print(f"\nRunning full backtest...")
        result = engine.run(df)
        s = result.summary()
        _print_summary(s)
        print(f"\nMonte Carlo (95th pct worst drawdown): {result.mc_95_drawdown:.2f}%")
        print(f"Monte Carlo (median final equity):      ₹{result.mc_median_equity:,.2f}")

        # ── Live eligibility check ─────────────────────────────────────────
        from app.paper.engine import PaperSessionStats
        # Build a mock stats object from backtest results to reuse the gate logic
        from app.config.settings import get_settings
        settings = get_settings()
        m = result.metrics
        eligible = (
            m.total_trades >= settings.paper_min_trades_for_live
            and m.win_rate >= settings.paper_min_win_rate
            and m.profit_factor >= settings.paper_min_profit_factor
            and abs(m.max_drawdown_pct) <= settings.paper_max_drawdown_pct
        )
        print(f"\nLive trading gate: {'✓ ELIGIBLE' if eligible else '✗ NOT eligible'}")


def _print_summary(s: dict) -> None:
    print(f"  Trades       : {s['total_trades']}")
    print(f"  Win Rate     : {s['win_rate']:.1f}%")
    print(f"  Profit Factor: {s['profit_factor']:.2f}")
    print(f"  Sharpe Ratio : {s['sharpe_ratio']:.2f}")
    print(f"  Sortino Ratio: {s['sortino_ratio']:.2f}")
    print(f"  Calmar Ratio : {s['calmar_ratio']:.2f}")
    print(f"  Max Drawdown : {s['max_drawdown_pct']:.2f}%")
    print(f"  Total Return : {s['total_return_pct']:.2f}%")
    print(f"  CAGR         : {s['cagr_pct']:.2f}%")
    print(f"  Expectancy   : ₹{s['expectancy']:.2f}")


if __name__ == "__main__":
    main()
