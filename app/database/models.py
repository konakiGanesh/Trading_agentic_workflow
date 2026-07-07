"""
app/database/models.py
======================
SQLAlchemy ORM models for all persistent entities.

Tables:
- signals        : Raw TradingView webhook payloads
- orders         : All orders sent to broker
- trades         : Completed trade lifecycle (entry → exit)
- positions      : Open positions snapshot
- strategy_stats : Rolling statistics per strategy
"""
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum as PyEnum

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy import Enum as SAEnum
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.database.connection import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ── Enumerations ──────────────────────────────────────────────────────────────

class OrderSide(str, PyEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, PyEnum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    SL = "SL"
    SL_M = "SL-M"


class OrderStatus(str, PyEnum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


class TradeMode(str, PyEnum):
    PAPER = "PAPER"
    LIVE = "LIVE"
    BACKTEST = "BACKTEST"


class ExchangeSegment(str, PyEnum):
    NSE_EQ = "NSE_EQ"
    NSE_FNO = "NSE_FNO"
    BSE_EQ = "BSE_EQ"
    MCX = "MCX"


# ── Models ────────────────────────────────────────────────────────────────────

class Signal(Base):
    """Raw incoming signal from TradingView or internal strategy."""
    __tablename__ = "signals"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    strategy: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    symbol: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(SAEnum(ExchangeSegment), nullable=False)
    action: Mapped[str] = mapped_column(SAEnum(OrderSide), nullable=False)
    price: Mapped[Decimal] = mapped_column(Numeric(18, 4), nullable=False)
    quantity: Mapped[int | None] = mapped_column(Integer)
    sl: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    target: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    confidence: Mapped[float | None] = mapped_column(Numeric(5, 4))
    ai_filtered: Mapped[bool] = mapped_column(Boolean, default=False)
    raw_payload: Mapped[dict] = mapped_column(JSONB, nullable=False)
    processed: Mapped[bool] = mapped_column(Boolean, default=False)
    mode: Mapped[str] = mapped_column(SAEnum(TradeMode), nullable=False, default=TradeMode.PAPER)

    orders: Mapped[list["Order"]] = relationship("Order", back_populates="signal")


class Order(Base):
    """Single order placed at broker."""
    __tablename__ = "orders"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    broker_order_id: Mapped[str | None] = mapped_column(String(100), unique=True, index=True)
    signal_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("signals.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )
    symbol: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(SAEnum(ExchangeSegment), nullable=False)
    side: Mapped[str] = mapped_column(SAEnum(OrderSide), nullable=False)
    order_type: Mapped[str] = mapped_column(SAEnum(OrderType), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    price: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    trigger_price: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    filled_qty: Mapped[int] = mapped_column(Integer, default=0)
    avg_fill_price: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    status: Mapped[str] = mapped_column(SAEnum(OrderStatus), nullable=False, default=OrderStatus.PENDING)
    mode: Mapped[str] = mapped_column(SAEnum(TradeMode), nullable=False, default=TradeMode.PAPER)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    error_msg: Mapped[str | None] = mapped_column(Text)
    broker_response: Mapped[dict | None] = mapped_column(JSONB)

    signal: Mapped["Signal | None"] = relationship("Signal", back_populates="orders")
    trade: Mapped["Trade | None"] = relationship("Trade", back_populates="entry_order", foreign_keys="Trade.entry_order_id")


class Trade(Base):
    """Complete trade lifecycle from entry to exit."""
    __tablename__ = "trades"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    entry_order_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("orders.id"), nullable=False)
    exit_order_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("orders.id"))
    symbol: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(SAEnum(ExchangeSegment), nullable=False)
    strategy: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    side: Mapped[str] = mapped_column(SAEnum(OrderSide), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    entry_price: Mapped[Decimal] = mapped_column(Numeric(18, 4), nullable=False)
    exit_price: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    sl: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    target: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    pnl: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    pnl_pct: Mapped[float | None] = mapped_column(Numeric(8, 4))
    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    mode: Mapped[str] = mapped_column(SAEnum(TradeMode), nullable=False, default=TradeMode.PAPER)
    is_open: Mapped[bool] = mapped_column(Boolean, default=True)
    exit_reason: Mapped[str | None] = mapped_column(String(100))  # SL_HIT | TARGET_HIT | MANUAL | TRAIL_SL

    entry_order: Mapped["Order"] = relationship("Order", foreign_keys=[entry_order_id], back_populates="trade")
    exit_order: Mapped["Order | None"] = relationship("Order", foreign_keys=[exit_order_id])


class Position(Base):
    """Live snapshot of a single open position."""
    __tablename__ = "positions"
    __table_args__ = (UniqueConstraint("symbol", "mode", name="uq_position_symbol_mode"),)

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    symbol: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(SAEnum(ExchangeSegment), nullable=False)
    strategy: Mapped[str] = mapped_column(String(100), nullable=False)
    side: Mapped[str] = mapped_column(SAEnum(OrderSide), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    avg_price: Mapped[Decimal] = mapped_column(Numeric(18, 4), nullable=False)
    current_price: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    unrealised_pnl: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    sl: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    target: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    trail_sl: Mapped[Decimal | None] = mapped_column(Numeric(18, 4))
    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_updated: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)
    mode: Mapped[str] = mapped_column(SAEnum(TradeMode), nullable=False, default=TradeMode.PAPER)


class StrategyStats(Base):
    """Rolling per-strategy performance statistics."""
    __tablename__ = "strategy_stats"
    __table_args__ = (UniqueConstraint("strategy", "mode", name="uq_strategy_mode"),)

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    strategy: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    mode: Mapped[str] = mapped_column(SAEnum(TradeMode), nullable=False)
    total_trades: Mapped[int] = mapped_column(Integer, default=0)
    winning_trades: Mapped[int] = mapped_column(Integer, default=0)
    losing_trades: Mapped[int] = mapped_column(Integer, default=0)
    win_rate: Mapped[float | None] = mapped_column(Numeric(6, 4))
    profit_factor: Mapped[float | None] = mapped_column(Numeric(10, 4))
    total_pnl: Mapped[Decimal] = mapped_column(Numeric(18, 4), default=Decimal("0"))
    max_drawdown_pct: Mapped[float | None] = mapped_column(Numeric(8, 4))
    sharpe_ratio: Mapped[float | None] = mapped_column(Numeric(8, 4))
    expectancy: Mapped[float | None] = mapped_column(Numeric(10, 4))
    consecutive_losses: Mapped[int] = mapped_column(Integer, default=0)
    last_updated: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)
    is_live_eligible: Mapped[bool] = mapped_column(Boolean, default=False)
