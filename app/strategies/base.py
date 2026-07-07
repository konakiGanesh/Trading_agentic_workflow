"""
app/strategies/base.py
======================
Abstract Strategy Interface.

All trading strategies must extend BaseStrategy.
The strategy engine discovers and manages instances of this class.

Key design:
- Stateless signal generation: strategy receives a DataFrame of OHLCV data
  and returns a Signal (or None if no signal).
- Each strategy declares its required parameters via `default_params`.
- Strategies can optionally implement `on_tick()` for real-time processing.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any

import pandas as pd


class SignalAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    EXIT_LONG = "EXIT_LONG"
    EXIT_SHORT = "EXIT_SHORT"


@dataclass
class StrategySignal:
    """Output of a strategy's signal generation."""
    action: SignalAction
    symbol: str
    price: float
    sl: float | None = None
    target: float | None = None
    confidence: float = 0.5          # 0.0 – 1.0
    timeframe: str = "15m"
    strategy_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def risk_reward(self) -> float | None:
        if self.sl is None or self.target is None or self.price <= 0:
            return None
        risk = abs(self.price - self.sl)
        reward = abs(self.target - self.price)
        return reward / risk if risk > 0 else None


@dataclass
class StrategyConfig:
    """Runtime configuration passed to a strategy."""
    symbol: str
    exchange: str
    timeframe: str = "15m"
    params: dict[str, Any] = field(default_factory=dict)


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies.

    Lifecycle:
        1. __init__(config)    — store config, set defaults
        2. validate()          — validate params, raise ValueError if invalid
        3. generate_signal(df) — analyse OHLCV DataFrame → StrategySignal | None
        4. on_tick(tick)       — optional real-time tick processing
    """

    # Subclasses declare their default hyper-parameters here.
    default_params: dict[str, Any] = {}

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config
        # Merge defaults with overrides
        self.params: dict[str, Any] = {**self.default_params, **config.params}
        self._signal_count = 0

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def validate(self) -> None:
        """Validate parameters. Raise ValueError for invalid config."""
        pass  # Override in subclass if needed

    @abstractmethod
    def generate_signal(self, df: pd.DataFrame) -> StrategySignal | None:
        """
        Analyse OHLCV data and return a signal.

        Args:
            df: DataFrame with columns: open, high, low, close, volume
                Index: DatetimeTzAware

        Returns:
            StrategySignal if a trade signal is generated, else None.
        """

    def on_tick(self, tick: dict[str, Any]) -> StrategySignal | None:
        """
        Optional: process a real-time tick.
        Default implementation is a no-op.
        """
        return None

    def _required_columns(self, df: pd.DataFrame, cols: list[str]) -> None:
        """Helper: raise if required OHLCV columns are absent."""
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{self.name}: Missing columns {missing}")

    def _min_bars(self, df: pd.DataFrame, n: int) -> bool:
        """Return False (no signal) if not enough data."""
        if len(df) < n:
            return False
        return True
