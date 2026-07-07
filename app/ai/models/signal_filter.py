"""
app/ai/models/signal_filter.py
===============================
AI Signal Filter — XGBoost / LightGBM Ensemble.

Purpose:
  Filter low-probability signals before order placement.
  Takes a pre-generated StrategySignal + current OHLCV window
  and returns an enriched signal with ML confidence score.

Architecture:
  - Primary model: LightGBM (faster, lower memory)
  - Secondary model: XGBoost (higher accuracy on structured data)
  - Ensemble: weighted average of both probabilities
  - Threshold: configurable; signals below threshold are dropped

Training:
  Use SignalFilterTrainer (app/ai/training/trainer.py) to fit on
  historical data. Models saved as .pkl files in app/ai/models/weights/.

Usage:
    filt = SignalFilter.load()
    signal = filt.filter(signal, df_window)
    if signal is None:
        pass  # filtered out by AI
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.ai.features.engineer import FEATURE_COLUMNS, engineer_features
from app.strategies.base import StrategySignal
from app.utils.logger import get_logger

log = get_logger(__name__)

WEIGHTS_DIR = Path("app/ai/models/weights")
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

_LGB_PATH = WEIGHTS_DIR / "lgbm_signal_filter.pkl"
_XGB_PATH = WEIGHTS_DIR / "xgb_signal_filter.pkl"
_SCALER_PATH = WEIGHTS_DIR / "scaler.pkl"


class SignalFilter:
    """
    Ensemble ML signal filter.

    Accepts a StrategySignal + the OHLCV window that generated it.
    Returns the signal with an updated confidence score, or None
    if the ML probability is below the threshold.
    """

    def __init__(
        self,
        lgbm_model: Any | None = None,
        xgb_model: Any | None = None,
        scaler: Any | None = None,
        threshold: float = 0.55,
        lgbm_weight: float = 0.5,
    ) -> None:
        self._lgbm = lgbm_model
        self._xgb = xgb_model
        self._scaler = scaler
        self._threshold = threshold
        self._lgbm_weight = lgbm_weight
        self._xgb_weight = 1.0 - lgbm_weight

    # ── Public API ────────────────────────────────────────────────────────────

    def filter(
        self,
        signal: StrategySignal,
        df: pd.DataFrame,
        min_bars: int = 250,
    ) -> StrategySignal | None:
        """
        Apply ML filter to a strategy signal.

        Returns the original signal with updated confidence,
        or None if ML confidence is below threshold.
        """
        if self._lgbm is None and self._xgb is None:
            # No model loaded — pass through all signals
            return signal

        if len(df) < min_bars:
            return signal

        try:
            prob = self._predict_proba(df)
        except Exception as exc:
            log.warning("AI filter prediction error", error=str(exc))
            return signal

        if prob < self._threshold:
            log.debug(
                "Signal filtered by AI",
                symbol=signal.symbol,
                strategy=signal.strategy_name,
                prob=round(prob, 4),
                threshold=self._threshold,
            )
            return None

        # Update confidence as weighted combination
        signal.confidence = round(0.4 * signal.confidence + 0.6 * prob, 4)
        signal.metadata["ai_prob"] = round(prob, 4)
        signal.metadata["ai_filtered"] = True
        return signal

    def _predict_proba(self, df: pd.DataFrame) -> float:
        """Run feature engineering and return ensemble probability."""
        feat_df = engineer_features(df, forward_bars=0)
        row = feat_df.iloc[-1][FEATURE_COLUMNS].fillna(0).values.reshape(1, -1)

        if self._scaler is not None:
            row = self._scaler.transform(row)

        probs: list[float] = []

        if self._lgbm is not None:
            p = self._lgbm.predict_proba(row)[0][1]
            probs.append(float(p) * self._lgbm_weight)

        if self._xgb is not None:
            p = self._xgb.predict_proba(row)[0][1]
            probs.append(float(p) * self._xgb_weight)

        return sum(probs) / (self._lgbm_weight * (self._lgbm is not None) + self._xgb_weight * (self._xgb is not None) + 1e-10)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self) -> None:
        """Save models to disk."""
        if self._lgbm is not None:
            with open(_LGB_PATH, "wb") as f:
                pickle.dump(self._lgbm, f)
        if self._xgb is not None:
            with open(_XGB_PATH, "wb") as f:
                pickle.dump(self._xgb, f)
        if self._scaler is not None:
            with open(_SCALER_PATH, "wb") as f:
                pickle.dump(self._scaler, f)
        log.info("AI signal filter models saved", path=str(WEIGHTS_DIR))

    @classmethod
    def load(cls, threshold: float = 0.55) -> "SignalFilter":
        """Load models from disk (returns empty filter if not found)."""
        lgbm = xgb = scaler = None

        if _LGB_PATH.exists():
            with open(_LGB_PATH, "rb") as f:
                lgbm = pickle.load(f)
            log.info("Loaded LightGBM signal filter")

        if _XGB_PATH.exists():
            with open(_XGB_PATH, "rb") as f:
                xgb = pickle.load(f)
            log.info("Loaded XGBoost signal filter")

        if _SCALER_PATH.exists():
            with open(_SCALER_PATH, "rb") as f:
                scaler = pickle.load(f)

        return cls(lgbm_model=lgbm, xgb_model=xgb, scaler=scaler, threshold=threshold)

    @property
    def is_trained(self) -> bool:
        return self._lgbm is not None or self._xgb is not None
