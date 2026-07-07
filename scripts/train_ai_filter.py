#!/usr/bin/env python
"""
scripts/train_ai_filter.py
==========================
Train the AI signal filter on historical data.

Usage:
  python scripts/train_ai_filter.py --symbol RELIANCE.NS --timeframe 15m --period 2y

After training, models are saved to app/ai/models/weights/
and will be loaded automatically by the trading agent.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AI Signal Filter")
    parser.add_argument("--symbol", default="RELIANCE.NS")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--period", default="2y")
    parser.add_argument("--forward-bars", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.55)
    args = parser.parse_args()

    from app.backtesting.data_loader import load_yfinance
    from app.ai.training.trainer import SignalFilterTrainer

    print(f"\nLoading data: {args.symbol} [{args.timeframe}] {args.period}...")
    try:
        df = load_yfinance(args.symbol, timeframe=args.timeframe, period=args.period)
    except ImportError:
        print("ERROR: yfinance not installed. Run: pip install yfinance")
        sys.exit(1)

    print(f"Loaded {len(df)} bars")

    trainer = SignalFilterTrainer(
        forward_bars=args.forward_bars,
        lgbm_threshold=args.threshold,
    )
    print(f"\nTraining signal filter (forward_bars={args.forward_bars}, threshold={args.threshold})...")
    trained_filter = trainer.train(df)

    print(f"\nTraining complete.")
    print(f"Model ready: {trained_filter.is_trained}")
    print(f"Models saved to: app/ai/models/weights/")


if __name__ == "__main__":
    main()
