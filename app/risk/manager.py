"""
app/risk/manager.py
===================
Central Risk Management Engine.

Enforces:
1. Max Daily Loss (circuit breaker on total P&L)
2. Max Drawdown (rolling peak-to-trough)
3. Max Consecutive Losses (auto-shutdown trigger)
4. Max Open Positions limit
5. Position Sizing (ATR-based + Kelly Criterion)
6. Per-trade risk limit (% of capital)
7. Circuit Breaker (halts all trading when thresholds breached)

This is a purely in-memory layer — no async DB calls in hot path.
State is reconstructed from DB at startup.
"""
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.config.settings import get_settings
from app.utils.logger import get_audit_logger, get_logger

log = get_logger(__name__)
audit = get_audit_logger()
settings = get_settings()


@dataclass
class RiskState:
    """Mutable session-level risk tracking state."""
    starting_capital: float = field(default_factory=lambda: settings.default_capital)
    current_capital: float = field(default_factory=lambda: settings.default_capital)
    peak_capital: float = field(default_factory=lambda: settings.default_capital)
    daily_pnl: float = 0.0
    open_positions: int = 0
    consecutive_losses: int = 0
    total_trades: int = 0
    winning_trades: int = 0
    circuit_broken: bool = False      # Halts all new orders
    halt_reason: str | None = None


class RiskManager:
    """
    Stateful risk engine. Single instance per trading session.

    Call `check_order(...)` before every order to gate execution.
    Call `record_trade(...)` after every closed trade to update state.
    """

    def __init__(self, capital: float | None = None) -> None:
        cap = capital or settings.default_capital
        self._state = RiskState(
            starting_capital=cap,
            current_capital=cap,
            peak_capital=cap,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def check_order(
        self,
        symbol: str,
        quantity: int,
        entry_price: float,
        sl_price: float | None = None,
    ) -> tuple[bool, str]:
        """
        Gate an order before execution.

        Returns:
            (allowed: bool, reason: str)
        """
        state = self._state

        # 1. Circuit breaker
        if state.circuit_broken:
            return False, f"Circuit breaker active: {state.halt_reason}"

        # 2. Daily loss limit
        daily_loss_pct = (-state.daily_pnl / state.starting_capital) * 100
        if daily_loss_pct >= settings.max_daily_loss_pct:
            self._trip_circuit_breaker(
                f"Daily loss {daily_loss_pct:.2f}% ≥ limit {settings.max_daily_loss_pct}%"
            )
            return False, state.halt_reason  # type: ignore[return-value]

        # 3. Drawdown check
        drawdown_pct = (
            (state.peak_capital - state.current_capital) / state.peak_capital
        ) * 100
        if drawdown_pct >= settings.max_drawdown_pct:
            self._trip_circuit_breaker(
                f"Drawdown {drawdown_pct:.2f}% ≥ limit {settings.max_drawdown_pct}%"
            )
            return False, state.halt_reason  # type: ignore[return-value]

        # 4. Consecutive losses
        if state.consecutive_losses >= settings.max_consecutive_losses:
            self._trip_circuit_breaker(
                f"Consecutive losses {state.consecutive_losses} ≥ limit {settings.max_consecutive_losses}"
            )
            return False, state.halt_reason  # type: ignore[return-value]

        # 5. Max open positions
        if state.open_positions >= settings.max_open_positions:
            return False, f"Max open positions {settings.max_open_positions} reached"

        # 6. Per-trade risk
        if sl_price is not None:
            risk_amount = abs(entry_price - sl_price) * quantity
            risk_pct = (risk_amount / state.current_capital) * 100
            if risk_pct > settings.max_risk_per_trade_pct:
                return (
                    False,
                    f"Trade risk {risk_pct:.2f}% exceeds limit {settings.max_risk_per_trade_pct}%",
                )

        return True, "OK"

    def calculate_position_size(
        self,
        entry_price: float,
        sl_price: float,
        atr: float | None = None,
    ) -> int:
        """
        ATR-based position sizing.

        Risk per trade = max_risk_per_trade_pct % of capital.
        SL distance = |entry - sl| (or 1.5×ATR if no SL provided).
        Qty = risk_amount / sl_distance (floored to lot size 1).
        """
        capital = self._state.current_capital
        max_risk_amount = capital * (settings.max_risk_per_trade_pct / 100)

        sl_distance: float
        if sl_price > 0 and entry_price > 0:
            sl_distance = abs(entry_price - sl_price)
        elif atr is not None and atr > 0:
            sl_distance = 1.5 * atr
        else:
            # Fallback: 1% of entry price
            sl_distance = entry_price * 0.01

        if sl_distance <= 0:
            return 1

        qty = int(max_risk_amount / sl_distance)
        return max(1, qty)

    def record_trade_opened(self, symbol: str) -> None:
        self._state.open_positions += 1
        log.debug("Position opened", symbol=symbol, open=self._state.open_positions)

    def record_trade_closed(self, symbol: str, pnl: float) -> None:
        """Update state after a trade closes."""
        state = self._state
        state.open_positions = max(0, state.open_positions - 1)
        state.daily_pnl += pnl
        state.current_capital += pnl
        state.total_trades += 1

        if pnl > 0:
            state.winning_trades += 1
            state.consecutive_losses = 0
            state.peak_capital = max(state.peak_capital, state.current_capital)
        else:
            state.consecutive_losses += 1

        log.info(
            "Trade closed",
            symbol=symbol,
            pnl=pnl,
            daily_pnl=state.daily_pnl,
            consecutive_losses=state.consecutive_losses,
        )

    def reset_daily(self) -> None:
        """Reset daily P&L counter (call at market open each day)."""
        self._state.daily_pnl = 0.0
        self._state.circuit_broken = False
        self._state.halt_reason = None
        log.info("Risk state daily reset")

    def reset_circuit_breaker(self, reason: str) -> None:
        """Manually reset circuit breaker (operator action)."""
        audit.info(
            '{"event": "circuit_breaker_reset", "reason": "%s"}' % reason
        )
        self._state.circuit_broken = False
        self._state.halt_reason = None
        log.warning("Circuit breaker manually reset", reason=reason)

    @property
    def state(self) -> RiskState:
        return self._state

    @property
    def is_trading_halted(self) -> bool:
        return self._state.circuit_broken

    # ── Private ───────────────────────────────────────────────────────────────

    def _trip_circuit_breaker(self, reason: str) -> None:
        self._state.circuit_broken = True
        self._state.halt_reason = reason
        audit.info(
            '{"event": "circuit_breaker_tripped", "reason": "%s"}' % reason
        )
        log.critical("CIRCUIT BREAKER TRIPPED", reason=reason)
