"""
app/portfolio/manager.py
========================
Portfolio Manager — aggregates positions, P&L, and statistics.

Reads from the database and provides a clean in-memory view of the
current portfolio state. Updated on trade open/close events.

Responsibilities:
- Aggregate open positions across strategies
- Compute total unrealised and realised P&L
- Track daily, weekly, monthly performance
- Enforce capital allocation per strategy
- Provide data to the dashboard API
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any


@dataclass
class PortfolioSnapshot:
    """Point-in-time snapshot of the portfolio."""
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    total_capital: float = 0.0
    available_capital: float = 0.0
    used_margin: float = 0.0
    total_unrealised_pnl: float = 0.0
    total_realised_pnl_today: float = 0.0
    open_positions: int = 0
    positions: list[dict[str, Any]] = field(default_factory=list)
    strategy_allocation: dict[str, float] = field(default_factory=dict)


@dataclass
class DailyStats:
    date: date = field(default_factory=date.today)
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    realised_pnl: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0

    @property
    def win_rate(self) -> float:
        return self.winning_trades / self.total_trades if self.total_trades else 0.0

    @property
    def profit_factor(self) -> float:
        return abs(self.gross_profit / self.gross_loss) if self.gross_loss else float("inf")


class PortfolioManager:
    """
    In-memory portfolio state.

    Singleton per trading session. Updated by the execution engine
    on every trade open/close event.
    """

    def __init__(self, initial_capital: float) -> None:
        self._initial_capital = initial_capital
        self._capital = initial_capital
        self._positions: dict[str, dict[str, Any]] = {}  # symbol → position dict
        self._daily_stats = DailyStats()
        self._strategy_capital_pct: dict[str, float] = {}  # strategy → max % allocation

    # ── Position management ───────────────────────────────────────────────────

    def open_position(
        self,
        symbol: str,
        strategy: str,
        side: str,
        quantity: int,
        entry_price: float,
        sl: float | None = None,
        target: float | None = None,
    ) -> None:
        cost = entry_price * quantity
        self._capital -= cost
        self._positions[symbol] = {
            "symbol": symbol,
            "strategy": strategy,
            "side": side,
            "quantity": quantity,
            "entry_price": entry_price,
            "current_price": entry_price,
            "unrealised_pnl": 0.0,
            "sl": sl,
            "target": target,
            "cost": cost,
        }

    def close_position(self, symbol: str, exit_price: float) -> float:
        if symbol not in self._positions:
            return 0.0
        pos = self._positions.pop(symbol)
        qty = pos["quantity"]
        entry = pos["entry_price"]
        side = pos["side"]

        pnl = (exit_price - entry) * qty if side == "BUY" else (entry - exit_price) * qty
        self._capital += pos["cost"] + pnl

        # Update daily stats
        self._daily_stats.total_trades += 1
        if pnl > 0:
            self._daily_stats.winning_trades += 1
            self._daily_stats.gross_profit += pnl
        else:
            self._daily_stats.losing_trades += 1
            self._daily_stats.gross_loss += abs(pnl)
        self._daily_stats.realised_pnl += pnl

        return pnl

    def update_prices(self, prices: dict[str, float]) -> None:
        """Update unrealised P&L for all open positions."""
        for symbol, price in prices.items():
            if symbol in self._positions:
                pos = self._positions[symbol]
                pos["current_price"] = price
                qty = pos["quantity"]
                entry = pos["entry_price"]
                side = pos["side"]
                pos["unrealised_pnl"] = (
                    (price - entry) * qty if side == "BUY" else (entry - price) * qty
                )

    # ── Snapshot ──────────────────────────────────────────────────────────────

    def snapshot(self) -> PortfolioSnapshot:
        total_unrealised = sum(p["unrealised_pnl"] for p in self._positions.values())
        used_margin = sum(p["cost"] for p in self._positions.values())

        strategy_alloc: dict[str, float] = {}
        for pos in self._positions.values():
            strat = pos["strategy"]
            strategy_alloc[strat] = strategy_alloc.get(strat, 0.0) + pos["cost"]

        return PortfolioSnapshot(
            total_capital=self._capital + total_unrealised + used_margin,
            available_capital=self._capital,
            used_margin=used_margin,
            total_unrealised_pnl=total_unrealised,
            total_realised_pnl_today=self._daily_stats.realised_pnl,
            open_positions=len(self._positions),
            positions=list(self._positions.values()),
            strategy_allocation=strategy_alloc,
        )

    @property
    def daily_stats(self) -> DailyStats:
        return self._daily_stats

    def reset_daily(self) -> None:
        self._daily_stats = DailyStats()
