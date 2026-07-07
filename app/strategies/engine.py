"""
app/strategies/engine.py
========================
Strategy Engine — discovery, registration, and signal routing.

Responsibilities:
- Registry of all active strategies (keyed by name)
- Run all strategies on incoming OHLCV data and aggregate signals
- Optional confidence-weighted "voting" for consensus signals
- Filter signals through AI module (if enabled)
- Forward approved signals to execution queue
"""
from typing import Any

import pandas as pd

from app.config.settings import get_settings
from app.strategies.base import BaseStrategy, SignalAction, StrategyConfig, StrategySignal
from app.strategies.bollinger import BollingerStrategy
from app.strategies.ema_cross import EMACrossStrategy
from app.strategies.orb import ORBStrategy
from app.strategies.rsi import RSIStrategy
from app.strategies.supertrend import SupertrendStrategy
from app.strategies.vwap import VWAPStrategy
from app.utils.logger import get_logger
from app.utils.redis_client import enqueue_order, publish_signal

log = get_logger(__name__)
settings = get_settings()

# ── Strategy catalogue ────────────────────────────────────────────────────────
# Register new strategies here. Key = strategy name used in webhook payloads.
STRATEGY_CATALOGUE: dict[str, type[BaseStrategy]] = {
    "EMA_CROSS": EMACrossStrategy,
    "SUPERTREND": SupertrendStrategy,
    "VWAP": VWAPStrategy,
    "RSI": RSIStrategy,
    "ORB": ORBStrategy,
    "BOLLINGER": BollingerStrategy,
}


class StrategyEngine:
    """
    Manages strategy instances and orchestrates signal generation.

    Usage:
        engine = StrategyEngine()
        engine.register("EMA_CROSS", "RELIANCE", "NSE_EQ", "15m")
        signals = await engine.run("RELIANCE", df)
    """

    def __init__(self) -> None:
        # { (strategy_name, symbol, timeframe): BaseStrategy instance }
        self._strategies: dict[tuple[str, str, str], BaseStrategy] = {}

    def register(
        self,
        strategy_name: str,
        symbol: str,
        exchange: str,
        timeframe: str = "15m",
        params: dict[str, Any] | None = None,
    ) -> BaseStrategy:
        """
        Instantiate and register a strategy for a symbol/timeframe pair.
        Idempotent — re-registering replaces the existing instance.
        """
        klass = STRATEGY_CATALOGUE.get(strategy_name)
        if klass is None:
            raise ValueError(
                f"Unknown strategy '{strategy_name}'. "
                f"Available: {list(STRATEGY_CATALOGUE.keys())}"
            )

        config = StrategyConfig(
            symbol=symbol,
            exchange=exchange,
            timeframe=timeframe,
            params=params or {},
        )
        instance = klass(config)
        instance.validate()

        key = (strategy_name, symbol, timeframe)
        self._strategies[key] = instance
        log.info(
            "Strategy registered",
            strategy=strategy_name,
            symbol=symbol,
            timeframe=timeframe,
        )
        return instance

    def deregister(self, strategy_name: str, symbol: str, timeframe: str = "15m") -> None:
        key = (strategy_name, symbol, timeframe)
        self._strategies.pop(key, None)
        log.info("Strategy deregistered", strategy=strategy_name, symbol=symbol)

    def list_strategies(self) -> list[dict[str, str]]:
        return [
            {"strategy": k[0], "symbol": k[1], "timeframe": k[2]}
            for k in self._strategies
        ]

    async def run_all(
        self,
        symbol: str,
        df: pd.DataFrame,
        timeframe: str = "15m",
        mode: str = "PAPER",
    ) -> list[StrategySignal]:
        """
        Run every registered strategy for (symbol, timeframe) against df.
        Returns list of generated signals (may be empty).
        Signals are also published to Redis.
        """
        signals: list[StrategySignal] = []

        for (strat_name, sym, tf), instance in self._strategies.items():
            if sym != symbol or tf != timeframe:
                continue
            try:
                signal = instance.generate_signal(df)
                if signal is not None and signal.action != SignalAction.HOLD:
                    signal.strategy_name = strat_name
                    signals.append(signal)
                    await self._forward_signal(signal, mode)
            except Exception as exc:
                log.error(
                    "Strategy error",
                    strategy=strat_name,
                    symbol=symbol,
                    error=str(exc),
                    exc_info=True,
                )

        return signals

    async def vote(
        self,
        symbol: str,
        df: pd.DataFrame,
        timeframe: str = "15m",
        min_consensus: float = 0.6,
        mode: str = "PAPER",
    ) -> StrategySignal | None:
        """
        Confidence-weighted voting across all strategies for a symbol.

        min_consensus: fraction of total confidence-weight that must agree.
        Returns a consensus signal or None.
        """
        signals = await self.run_all(symbol, df, timeframe, mode)
        if not signals:
            return None

        buy_weight = sum(s.confidence for s in signals if s.action == SignalAction.BUY)
        sell_weight = sum(s.confidence for s in signals if s.action == SignalAction.SELL)
        total_weight = sum(s.confidence for s in signals)

        if total_weight == 0:
            return None

        if buy_weight / total_weight >= min_consensus:
            # Pick highest-confidence BUY signal as the representative
            representative = max(
                (s for s in signals if s.action == SignalAction.BUY),
                key=lambda s: s.confidence,
            )
            representative.confidence = round(buy_weight / total_weight, 4)
            return representative

        if sell_weight / total_weight >= min_consensus:
            representative = max(
                (s for s in signals if s.action == SignalAction.SELL),
                key=lambda s: s.confidence,
            )
            representative.confidence = round(sell_weight / total_weight, 4)
            return representative

        return None

    # ── Private ───────────────────────────────────────────────────────────────

    async def _forward_signal(self, signal: StrategySignal, mode: str) -> None:
        """Push signal to Redis for consumption by execution engine."""
        payload = {
            "source": "strategy_engine",
            "strategy": signal.strategy_name,
            "symbol": signal.symbol,
            "action": signal.action.value,
            "price": signal.price,
            "sl": signal.sl,
            "target": signal.target,
            "confidence": signal.confidence,
            "timeframe": signal.timeframe,
            "mode": mode,
        }
        await publish_signal(payload)
        log.info(
            "Signal generated",
            strategy=signal.strategy_name,
            symbol=signal.symbol,
            action=signal.action.value,
            confidence=signal.confidence,
        )
