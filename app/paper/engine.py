"""
app/paper/engine.py
===================
Paper Trading Engine.

Simulates order execution against real-time or historical prices without
risking real capital. All trades are recorded to the database with
mode=PAPER.

Features:
- Simulated market and limit order fills
- Stop-Loss and Target management with trailing SL
- Realistic slippage model
- Session statistics tracking
- Live eligibility gate (500 trades, metrics thresholds)
"""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from uuid import uuid4

from app.config.settings import get_settings
from app.database.models import OrderSide, TradeMode
from app.risk.manager import RiskManager
from app.utils.logger import get_audit_logger, get_logger

log = get_logger(__name__)
audit = get_audit_logger()
settings = get_settings()

# Simulated slippage: 0.05% of price for market orders
_MARKET_SLIPPAGE_PCT = 0.0005


@dataclass
class PaperOrder:
    """Simulated order in the paper trading engine."""
    order_id: str = field(default_factory=lambda: str(uuid4()))
    signal_id: str | None = None
    symbol: str = ""
    exchange: str = ""
    side: str = ""           # BUY | SELL
    order_type: str = ""     # MARKET | LIMIT
    quantity: int = 0
    price: float = 0.0       # requested price
    fill_price: float = 0.0  # simulated fill price
    sl: float | None = None
    target: float | None = None
    strategy: str = ""
    status: str = "PENDING"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    filled_at: datetime | None = None


@dataclass
class PaperPosition:
    """Open paper trading position."""
    position_id: str = field(default_factory=lambda: str(uuid4()))
    symbol: str = ""
    exchange: str = ""
    strategy: str = ""
    side: str = ""
    quantity: int = 0
    entry_price: float = 0.0
    current_price: float = 0.0
    sl: float | None = None
    target: float | None = None
    trail_sl: float | None = None
    unrealised_pnl: float = 0.0
    opened_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class PaperSessionStats:
    """Running stats for the current paper trading session."""
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: float = 0.0
    max_drawdown_pct: float = 0.0
    consecutive_losses: int = 0
    max_consecutive_losses: int = 0
    gross_profit: float = 0.0
    gross_loss: float = 0.0

    @property
    def win_rate(self) -> float:
        return self.winning_trades / self.total_trades if self.total_trades else 0.0

    @property
    def profit_factor(self) -> float:
        return (
            abs(self.gross_profit / self.gross_loss) if self.gross_loss != 0 else float("inf")
        )

    @property
    def expectancy(self) -> float:
        if self.total_trades == 0:
            return 0.0
        avg_win = self.gross_profit / self.winning_trades if self.winning_trades else 0
        avg_loss = self.gross_loss / self.losing_trades if self.losing_trades else 0
        return (self.win_rate * avg_win) + ((1 - self.win_rate) * avg_loss)

    def is_live_eligible(self) -> tuple[bool, list[str]]:
        """Check all thresholds for live trading promotion."""
        failures: list[str] = []
        if self.total_trades < settings.paper_min_trades_for_live:
            failures.append(
                f"Trades {self.total_trades} < required {settings.paper_min_trades_for_live}"
            )
        if self.win_rate < settings.paper_min_win_rate:
            failures.append(
                f"Win rate {self.win_rate:.1%} < required {settings.paper_min_win_rate:.1%}"
            )
        if self.profit_factor < settings.paper_min_profit_factor:
            failures.append(
                f"Profit factor {self.profit_factor:.2f} < required {settings.paper_min_profit_factor}"
            )
        if self.max_drawdown_pct > settings.paper_max_drawdown_pct:
            failures.append(
                f"Drawdown {self.max_drawdown_pct:.2f}% > limit {settings.paper_max_drawdown_pct}%"
            )
        return len(failures) == 0, failures


class PaperTradingEngine:
    """
    Simulated trading engine for risk-free strategy validation.

    Thread-safety: asyncio single-event-loop; no locking needed.
    """

    def __init__(self, capital: float | None = None) -> None:
        self._capital = capital or settings.paper_trading_capital
        self._initial_capital = self._capital
        self._peak_capital = self._capital
        self._positions: dict[str, PaperPosition] = {}  # symbol → position
        self._closed_trades: list[dict[str, Any]] = []
        self._stats = PaperSessionStats()
        self._risk = RiskManager(capital=self._capital)

    # ── Public API ────────────────────────────────────────────────────────────

    async def process_signal(self, signal: dict[str, Any]) -> PaperOrder | None:
        """
        Convert a signal dict into a simulated order.
        Returns the order if executed, None if rejected by risk manager.
        """
        symbol = signal["symbol"]
        action = signal["action"]
        price = float(signal["price"])
        sl = float(signal["sl"]) if signal.get("sl") else None
        target = float(signal.get("target") or 0) or None
        strategy = signal.get("strategy", "unknown")
        signal_id = signal.get("signal_id")

        # ── Position sizing ───────────────────────────────────────────────
        qty = signal.get("quantity") or self._risk.calculate_position_size(
            entry_price=price,
            sl_price=sl or 0,
        )

        # ── Risk check ────────────────────────────────────────────────────
        allowed, reason = self._risk.check_order(symbol, qty, price, sl)
        if not allowed:
            log.warning("Paper order rejected by risk", symbol=symbol, reason=reason)
            return None

        # ── Simulate fill ─────────────────────────────────────────────────
        fill_price = self._simulate_fill(action, price)

        order = PaperOrder(
            signal_id=signal_id,
            symbol=symbol,
            exchange=signal.get("exchange", "NSE_EQ"),
            side=action,
            order_type="MARKET",
            quantity=qty,
            price=price,
            fill_price=fill_price,
            sl=sl,
            target=target,
            strategy=strategy,
            status="FILLED",
            filled_at=datetime.now(timezone.utc),
        )

        # ── Update position ───────────────────────────────────────────────
        if action == "BUY":
            self._open_position(order)
        elif action == "SELL":
            await self._close_position(symbol, fill_price, reason="SIGNAL_EXIT")

        audit.info(
            '{"event": "paper_order", "symbol": "%s", "side": "%s", '
            '"qty": %d, "fill": %.2f, "sl": %s, "target": %s}'
            % (symbol, action, qty, fill_price, sl, target)
        )
        return order

    async def update_prices(self, prices: dict[str, float]) -> None:
        """
        Called each tick/bar with latest prices.
        Checks SL/Target/TrailingStop for all open positions.
        """
        for symbol, price in prices.items():
            if symbol not in self._positions:
                continue
            pos = self._positions[symbol]
            pos.current_price = price
            pos.unrealised_pnl = self._calc_pnl(pos)

            # Trailing SL update
            if pos.side == "BUY" and pos.trail_sl is not None:
                if price > pos.entry_price:
                    new_trail = price * 0.98  # 2% trail
                    pos.trail_sl = max(pos.trail_sl, new_trail)

            await self._check_exit_conditions(symbol, price)

        # Update drawdown
        total_val = self._capital + sum(p.unrealised_pnl for p in self._positions.values())
        self._peak_capital = max(self._peak_capital, total_val)
        dd_pct = ((self._peak_capital - total_val) / self._peak_capital) * 100
        self._stats.max_drawdown_pct = max(self._stats.max_drawdown_pct, dd_pct)

    @property
    def positions(self) -> dict[str, PaperPosition]:
        return dict(self._positions)

    @property
    def stats(self) -> PaperSessionStats:
        return self._stats

    @property
    def capital(self) -> float:
        return self._capital

    # ── Private ───────────────────────────────────────────────────────────────

    def _simulate_fill(self, side: str, price: float) -> float:
        """Apply realistic slippage to market order fill."""
        slip = price * _MARKET_SLIPPAGE_PCT
        return round(price + slip if side == "BUY" else price - slip, 2)

    def _calc_pnl(self, pos: PaperPosition) -> float:
        if pos.side == "BUY":
            return (pos.current_price - pos.entry_price) * pos.quantity
        return (pos.entry_price - pos.current_price) * pos.quantity

    def _open_position(self, order: PaperOrder) -> None:
        cost = order.fill_price * order.quantity
        if cost > self._capital:
            log.warning("Insufficient capital for paper trade", symbol=order.symbol, cost=cost)
            return
        self._capital -= cost
        self._positions[order.symbol] = PaperPosition(
            symbol=order.symbol,
            exchange=order.exchange,
            strategy=order.strategy,
            side="BUY",
            quantity=order.quantity,
            entry_price=order.fill_price,
            current_price=order.fill_price,
            sl=order.sl,
            target=order.target,
        )
        self._risk.record_trade_opened(order.symbol)
        log.info("Paper position opened", symbol=order.symbol, price=order.fill_price, qty=order.quantity)

    async def _close_position(self, symbol: str, exit_price: float, reason: str) -> None:
        if symbol not in self._positions:
            return
        pos = self._positions.pop(symbol)
        pnl = self._calc_pnl_at(pos, exit_price)
        self._capital += (pos.entry_price * pos.quantity) + pnl

        # Update stats
        self._stats.total_trades += 1
        if pnl > 0:
            self._stats.winning_trades += 1
            self._stats.gross_profit += pnl
            self._stats.consecutive_losses = 0
        else:
            self._stats.losing_trades += 1
            self._stats.gross_loss += pnl
            self._stats.consecutive_losses += 1
            self._stats.max_consecutive_losses = max(
                self._stats.max_consecutive_losses, self._stats.consecutive_losses
            )
        self._stats.total_pnl += pnl
        self._risk.record_trade_closed(symbol, pnl)

        trade_record = {
            "symbol": symbol,
            "strategy": pos.strategy,
            "side": pos.side,
            "quantity": pos.quantity,
            "entry_price": pos.entry_price,
            "exit_price": exit_price,
            "pnl": pnl,
            "exit_reason": reason,
            "closed_at": datetime.now(timezone.utc).isoformat(),
        }
        self._closed_trades.append(trade_record)
        audit.info(str(trade_record).replace("'", '"'))
        log.info("Paper position closed", symbol=symbol, pnl=pnl, reason=reason)

    def _calc_pnl_at(self, pos: PaperPosition, price: float) -> float:
        if pos.side == "BUY":
            return (price - pos.entry_price) * pos.quantity
        return (pos.entry_price - price) * pos.quantity

    async def _check_exit_conditions(self, symbol: str, price: float) -> None:
        """Check SL, Target, and Trailing SL hit conditions."""
        if symbol not in self._positions:
            return
        pos = self._positions[symbol]

        if pos.side == "BUY":
            # SL hit
            effective_sl = max(
                pos.sl or 0,
                pos.trail_sl or 0,
            )
            if effective_sl > 0 and price <= effective_sl:
                await self._close_position(symbol, effective_sl, "SL_HIT")
                return
            # Target hit
            if pos.target and price >= pos.target:
                await self._close_position(symbol, pos.target, "TARGET_HIT")
        else:
            # Short: SL above entry
            if pos.sl and price >= pos.sl:
                await self._close_position(symbol, pos.sl, "SL_HIT")
                return
            if pos.target and price <= pos.target:
                await self._close_position(symbol, pos.target, "TARGET_HIT")
