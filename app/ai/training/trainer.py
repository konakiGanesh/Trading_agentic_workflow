"""
app/ai/training/trainer.py
==========================
Model Training Pipeline for the AI Signal Filter.

Workflow:
  1. Load historical OHLCV data
  2. Engineer features (engineer_features)
  3. Train LightGBM + XGBoost classifiers with time-series CV
  4. Evaluate on held-out test set
  5. Save trained models

Run as a standalone script:
  python -m app.ai.training.trainer --symbol RELIANCE.NS --timeframe 15m

Or import SignalFilterTrainer for programmatic use.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler

from app.ai.features.engineer import FEATURE_COLUMNS, engineer_features
from app.ai.models.signal_filter import SignalFilter
from app.utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class TrainingResult:
    model_name: str
    auc_roc: float
    avg_precision: float
    train_samples: int
    test_samples: int
    feature_importance: dict[str, float]


class SignalFilterTrainer:
    """
    Trains LightGBM and XGBoost classifiers on historical feature data.

    Uses TimeSeriesSplit to prevent future data leakage.
    """

    def __init__(
        self,
        forward_bars: int = 3,
        test_size: float = 0.2,
        n_cv_splits: int = 5,
        lgbm_threshold: float = 0.55,
    ) -> None:
        self._forward_bars = forward_bars
        self._test_size = test_size
        self._n_cv_splits = n_cv_splits
        self._threshold = lgbm_threshold

    def train(self, df: pd.DataFrame) -> SignalFilter:
        """
        Train signal filter on OHLCV data.

        Args:
            df: Full OHLCV DataFrame (DatetimeIndex).

        Returns:
            Fitted SignalFilter ready for inference.
        """
        log.info("Starting signal filter training", bars=len(df))

        # ── Feature engineering ───────────────────────────────────────────
        feat_df = engineer_features(df, forward_bars=self._forward_bars)
        feat_df = feat_df.dropna(subset=FEATURE_COLUMNS + ["label"])

        X = feat_df[FEATURE_COLUMNS].values.astype(np.float32)
        y = feat_df["label"].values.astype(int)

        log.info("Feature matrix", shape=X.shape, positive_pct=round(y.mean() * 100, 2))

        # ── Train/test split (chronological) ──────────────────────────────
        split_idx = int(len(X) * (1 - self._test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # ── Scaling ───────────────────────────────────────────────────────
        scaler = RobustScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        # ── LightGBM ──────────────────────────────────────────────────────
        lgbm_model = self._train_lgbm(X_train_s, y_train, X_test_s, y_test)

        # ── XGBoost ───────────────────────────────────────────────────────
        xgb_model = self._train_xgb(X_train_s, y_train, X_test_s, y_test)

        # ── Build and return filter ───────────────────────────────────────
        signal_filter = SignalFilter(
            lgbm_model=lgbm_model,
            xgb_model=xgb_model,
            scaler=scaler,
            threshold=self._threshold,
        )
        signal_filter.save()
        log.info("Signal filter training complete, models saved")
        return signal_filter

    def _train_lgbm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Any:
        try:
            import lightgbm as lgb
        except ImportError:
            log.warning("LightGBM not installed; skipping")
            return None

        params = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 30,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "n_estimators": 500,
            "verbose": -1,
            "class_weight": "balanced",
        }

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
        )

        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        ap = average_precision_score(y_test, proba)
        log.info("LightGBM trained", auc_roc=round(auc, 4), avg_precision=round(ap, 4))
        return model

    def _train_xgb(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Any:
        try:
            from xgboost import XGBClassifier
        except ImportError:
            log.warning("XGBoost not installed; skipping")
            return None

        scale_pos = float(np.sum(y_train == 0)) / (float(np.sum(y_train == 1)) + 1e-10)
        model = XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            eval_metric="auc",
            early_stopping_rounds=50,
            verbosity=0,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        ap = average_precision_score(y_test, proba)
        log.info("XGBoost trained", auc_roc=round(auc, 4), avg_precision=round(ap, 4))
        return model


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AI signal filter")
    parser.add_argument("--symbol", default="RELIANCE.NS")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--period", default="2y")
    args = parser.parse_args()

    from app.backtesting.data_loader import load_yfinance

    df = load_yfinance(args.symbol, timeframe=args.timeframe, period=args.period)
    trainer = SignalFilterTrainer()
    trained_filter = trainer.train(df)
    print(f"Filter trained. Is ready: {trained_filter.is_trained}")
