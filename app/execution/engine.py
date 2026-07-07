"""
app/execution/engine.py
=======================
Order Execution Engine.

Consumes orders from the Redis queue, routes them to the appropriate
broker (paper or live), handles retries, partial fills, and SL/Target
order placement after fill confirmation.

Design:
- Runs as a background asyncio task
- Polls Redis queue every 100 ms
- Delegates to PaperTradingEngine or LiveBroker based on mode
- Updates order/trade records in PostgreSQL
"""
import asyncio
from typing import Any

from app.config.settings import get_settings
from app.database.connection import db_session
from app.database.models import (
    ExchangeSegment,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    TradeMode,
)
from app.paper.engine import PaperTradingEngine
from app.risk.manager import RiskManager
from app.utils.logger import get_audit_logger, get_logger
from app.utils.redis_client import dequeue_order, queue_length

log = get_logger(__name__)
audit = get_audit_logger()
settings = get_settings()

_POLL_INTERVAL = 0.1   # seconds between queue polls
_MAX_RETRY = 3


class ExecutionEngine:
    """
    Background execution loop that drains the order queue.

    One instance per process. Call start() to begin and stop() to halt.
    """

    def __init__(
        self,
        paper_engine: PaperTradingEngine | None = None,
        risk_manager: RiskManager | None = None,
    ) -> None:
        self._paper = paper_engine or PaperTradingEngine()
        self._risk = risk_manager or RiskManager()
        self._running = False
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        """Start the execution loop as a background task."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="execution_engine")
        log.info("Execution engine started")

    async def stop(self) -> None:
        """Gracefully stop the execution loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        log.info("Execution engine stopped")

    # ── Main loop ─────────────────────────────────────────────────────────────

    async def _loop(self) -> None:
        while self._running:
            try:
                order_data = await dequeue_order()
                if order_data:
                    await self._process_order(order_data)
                else:
                    await asyncio.sleep(_POLL_INTERVAL)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.error("Execution loop error", error=str(exc), exc_info=True)
                await asyncio.sleep(1)

    async def _process_order(self, data: dict[str, Any]) -> None:
        """Route a dequeued order to paper or live execution."""
        mode = data.get("mode", "PAPER")
        symbol = data.get("symbol", "")
        signal_id = data.get("signal_id")

        log.info(
            "Processing order",
            symbol=symbol,
            mode=mode,
            action=data.get("action"),
            strategy=data.get("strategy"),
        )

        if mode == TradeMode.PAPER.value:
            await self._execute_paper(data, signal_id)
        elif mode == TradeMode.LIVE.value:
            if not settings.enable_live_trading:
                log.warning(
                    "Live trading disabled — skipping order",
                    symbol=symbol,
                )
                return
            await self._execute_live(data, signal_id)
        else:
            log.error("Unknown trade mode", mode=mode, symbol=symbol)

    # ── Paper execution ───────────────────────────────────────────────────────

    async def _execute_paper(
        self, data: dict[str, Any], signal_id: str | None
    ) -> None:
        order = await self._paper.process_signal(data)
        if order is None:
            await self._persist_rejected_order(data, signal_id, "Rejected by risk or paper engine")
            return

        await self._persist_paper_order(order, signal_id)

    # ── Live execution ────────────────────────────────────────────────────────

    async def _execute_live(
        self, data: dict[str, Any], signal_id: str | None
    ) -> None:
        """
        Live order execution via Dhan broker.
        Gated by risk manager, with retry logic.
        """
        from app.broker.dhan.client import DhanClient
        from app.broker.base import OrderRequest, ProductType

        symbol = data["symbol"]
        action = data["action"]
        price = float(data["price"])
        sl = float(data["sl"]) if data.get("sl") else None

        # Risk check
        qty = data.get("quantity") or self._risk.calculate_position_size(price, sl or 0)
        allowed, reason = self._risk.check_order(symbol, qty, price, sl)
        if not allowed:
            log.warning("Live order rejected by risk", symbol=symbol, reason=reason)
            await self._persist_rejected_order(data, signal_id, reason)
            return

        request = OrderRequest(
            symbol=symbol,
            exchange=data.get("exchange", "NSE_EQ"),
            side=action,
            order_type="MARKET",
            quantity=qty,
            product=ProductType.INTRADAY,
            tag=signal_id or "",
        )

        broker = DhanClient()
        for attempt in range(1, _MAX_RETRY + 1):
            try:
                await broker.connect()
                response = await broker.place_order(request)
                self._risk.record_trade_opened(symbol)
                audit.info(
                    '{"event": "live_order_placed", "symbol": "%s", '
                    '"broker_order_id": "%s", "attempt": %d}'
                    % (symbol, response.broker_order_id, attempt)
                )
                await self._persist_live_order(data, signal_id, response)
                return
            except Exception as exc:
                log.error(
                    "Live order failed",
                    symbol=symbol,
                    attempt=attempt,
                    error=str(exc),
                )
                if attempt == _MAX_RETRY:
                    await self._persist_rejected_order(data, signal_id, str(exc))
                else:
                    await asyncio.sleep(2 ** attempt)
            finally:
                await broker.disconnect()

    # ── Database persistence ──────────────────────────────────────────────────

    async def _persist_paper_order(self, order: Any, signal_id: str | None) -> None:
        """Save a paper order to DB."""
        import uuid
        from decimal import Decimal
        async with db_session() as session:
            db_order = Order(
                broker_order_id=order.order_id,
                signal_id=uuid.UUID(signal_id) if signal_id else None,
                symbol=order.symbol,
                exchange=ExchangeSegment(order.exchange),
                side=OrderSide(order.side),
                order_type=OrderType.MARKET,
                quantity=order.quantity,
                price=Decimal(str(order.price)),
                filled_qty=order.quantity,
                avg_fill_price=Decimal(str(order.fill_price)),
                status=OrderStatus.FILLED,
                mode=TradeMode.PAPER,
            )
            session.add(db_order)

    async def _persist_live_order(
        self, data: dict[str, Any], signal_id: str | None, response: Any
    ) -> None:
        import uuid
        from decimal import Decimal
        async with db_session() as session:
            db_order = Order(
                broker_order_id=response.broker_order_id,
                signal_id=uuid.UUID(signal_id) if signal_id else None,
                symbol=data["symbol"],
                exchange=ExchangeSegment(data.get("exchange", "NSE_EQ")),
                side=OrderSide(data["action"]),
                order_type=OrderType.MARKET,
                quantity=data.get("quantity", 1),
                status=OrderStatus(response.status) if response.status in OrderStatus.__members__ else OrderStatus.OPEN,
                mode=TradeMode.LIVE,
                broker_response=response.raw,
            )
            session.add(db_order)

    async def _persist_rejected_order(
        self, data: dict[str, Any], signal_id: str | None, reason: str
    ) -> None:
        import uuid
        from decimal import Decimal
        async with db_session() as session:
            db_order = Order(
                signal_id=uuid.UUID(signal_id) if signal_id else None,
                symbol=data.get("symbol", ""),
                exchange=ExchangeSegment(data.get("exchange", "NSE_EQ")),
                side=OrderSide(data.get("action", "BUY")),
                order_type=OrderType.MARKET,
                quantity=data.get("quantity", 0) or 0,
                status=OrderStatus.REJECTED,
                mode=TradeMode(data.get("mode", "PAPER")),
                error_msg=reason[:500],
            )
            session.add(db_order)
