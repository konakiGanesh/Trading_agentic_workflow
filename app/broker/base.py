"""
app/broker/base.py
==================
Abstract Broker Interface.

Every broker integration (Dhan, Zerodha, etc.) must implement this interface.
The execution engine works only against this abstraction — no broker-specific
code leaks into the rest of the application.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Any


class ProductType(str, Enum):
    INTRADAY = "INTRADAY"
    DELIVERY = "DELIVERY"
    MARGIN = "MARGIN"
    MTF = "MTF"


@dataclass(frozen=True)
class OrderRequest:
    """Immutable order request sent to the broker."""
    symbol: str
    exchange: str
    side: str              # BUY | SELL
    order_type: str        # MARKET | LIMIT | SL | SL-M
    quantity: int
    product: ProductType = ProductType.INTRADAY
    price: Decimal | None = None
    trigger_price: Decimal | None = None
    tag: str | None = None  # correlation tag for the signal


@dataclass
class OrderResponse:
    """Broker response after placing/modifying an order."""
    broker_order_id: str
    status: str
    message: str
    raw: dict[str, Any]


@dataclass
class Position:
    """Live position as reported by broker."""
    symbol: str
    exchange: str
    product: str
    quantity: int          # positive = long, negative = short
    avg_price: Decimal
    ltp: Decimal
    pnl: Decimal
    day_buy_qty: int
    day_sell_qty: int
    raw: dict[str, Any]


@dataclass
class Funds:
    """Available funds / margins."""
    available_balance: Decimal
    used_margin: Decimal
    total_balance: Decimal
    raw: dict[str, Any]


class AbstractBroker(ABC):
    """All broker adapters must implement this interface."""

    # ── Lifecycle ─────────────────────────────────────────────
    @abstractmethod
    async def connect(self) -> None:
        """Authenticate / establish session."""

    @abstractmethod
    async def disconnect(self) -> None:
        """Clean up resources."""

    # ── Orders ────────────────────────────────────────────────
    @abstractmethod
    async def place_order(self, request: OrderRequest) -> OrderResponse:
        """Place a new order."""

    @abstractmethod
    async def modify_order(
        self,
        broker_order_id: str,
        *,
        quantity: int | None = None,
        price: Decimal | None = None,
        trigger_price: Decimal | None = None,
    ) -> OrderResponse:
        """Modify an existing pending order."""

    @abstractmethod
    async def cancel_order(self, broker_order_id: str) -> OrderResponse:
        """Cancel a pending order."""

    @abstractmethod
    async def get_order_status(self, broker_order_id: str) -> dict[str, Any]:
        """Poll order status from broker."""

    @abstractmethod
    async def get_order_book(self) -> list[dict[str, Any]]:
        """All orders for the current session."""

    # ── Positions & Funds ────────────────────────────────────
    @abstractmethod
    async def get_positions(self) -> list[Position]:
        """Current open positions."""

    @abstractmethod
    async def get_funds(self) -> Funds:
        """Available capital and margin details."""

    # ── Market Data ───────────────────────────────────────────
    @abstractmethod
    async def get_ltp(self, symbol: str, exchange: str) -> Decimal:
        """Last traded price for a symbol."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """True if the broker session is active."""
