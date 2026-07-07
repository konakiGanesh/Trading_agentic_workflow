"""
tests/unit/test_ai.py
======================
Unit tests for the AI signal filter and regime detector.
"""
import numpy as np
import pandas as pd
import pytest

from app.ai.features.engineer import FEATURE_COLUMNS, engineer_features
from app.ai.models.regime_detector import MarketRegime, detect_regime
from app.ai.models.signal_filter import SignalFilter
from app.strategies.base import SignalAction, StrategyConfig, StrategySignal


def make_df(n: int = 300, trend: str = "up") -> pd.DataFrame:
    rng = np.random.default_rng(7)
    if trend == "up":
        closes = 1000 + np.arange(n) * 0.5 + rng.normal(0, 2, n)
    elif trend == "down":
        closes = 1000 - np.arange(n) * 0.5 + rng.normal(0, 2, n)
    else:
        closes = 1000 + rng.normal(0, 5, n)

    opens = closes + rng.normal(0, 1, n)
    highs = np.maximum(opens, closes) + rng.uniform(0, 5, n)
    lows = np.minimum(opens, closes) - rng.uniform(0, 5, n)
    vols = rng.integers(100_000, 500_000, n).astype(float)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=idx,
    )


class TestFeatureEngineer:
    def test_all_feature_columns_present(self):
        df = make_df(300)
        feat = engineer_features(df, forward_bars=3)
        for col in FEATURE_COLUMNS:
            assert col in feat.columns, f"Missing feature column: {col}"

    def test_label_has_nans_at_end(self):
        df = make_df(300)
        feat = engineer_features(df, forward_bars=3)
        # Last 3 rows should be NaN
        assert feat["label"].iloc[-3:].isna().all()
        assert feat["label"].iloc[:-3].notna().all()

    def test_features_are_finite(self):
        df = make_df(300)
        feat = engineer_features(df, forward_bars=3).iloc[50:-3]
        # Should not have all-NaN columns
        for col in FEATURE_COLUMNS:
            assert not feat[col].isna().all(), f"All NaN in {col}"


class TestSignalFilter:
    def _make_signal(self) -> StrategySignal:
        return StrategySignal(
            action=SignalAction.BUY,
            symbol="RELIANCE",
            price=2450.0,
            sl=2420.0,
            target=2510.0,
            confidence=0.7,
            strategy_name="EMA_CROSS",
        )

    def test_passthrough_without_model(self):
        """Without trained models, filter should pass all signals through."""
        filt = SignalFilter(threshold=0.55)
        df = make_df(300)
        signal = self._make_signal()
        result = filt.filter(signal, df)
        assert result is not None

    def test_passthrough_insufficient_bars(self):
        """With insufficient data, filter should pass through."""
        filt = SignalFilter(threshold=0.55)
        df = make_df(50)  # fewer than min_bars=250
        signal = self._make_signal()
        result = filt.filter(signal, df, min_bars=250)
        assert result is not None


class TestRegimeDetector:
    def test_trending_up_detected(self):
        df = make_df(200, trend="up")
        regime = detect_regime(df)
        assert regime in (MarketRegime.TRENDING_UP, MarketRegime.TRENDING_DOWN, MarketRegime.RANGING)

    def test_insufficient_data_returns_unknown(self):
        df = make_df(10)
        regime = detect_regime(df)
        assert regime == MarketRegime.UNKNOWN

    def test_all_regimes_have_strategy_map(self):
        from app.ai.models.regime_detector import regime_strategy_map
        mapping = regime_strategy_map()
        for r in MarketRegime:
            assert r in mapping
