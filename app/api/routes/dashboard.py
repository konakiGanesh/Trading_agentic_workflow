"""
app/api/routes/dashboard.py
============================
Dashboard API — live portfolio, P&L, orders, signals, performance.

Endpoints:
  GET /dashboard/overview      - Portfolio snapshot
  GET /dashboard/positions     - Open positions
  GET /dashboard/trades        - Trade history (paginated)
  GET /dashboard/orders        - Order book
  GET /dashboard/signals       - Recent signals
  GET /dashboard/performance   - Strategy performance metrics
  GET /dashboard/risk          - Risk state
  GET /dashboard/equity-chart  - Equity curve data (for Plotly)
"""
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.connection import get_db
from app.database.models import Order, Position, Signal, StrategyStats, Trade, TradeMode
from app.utils.logger import get_logger

router = APIRouter(prefix="/dashboard", tags=["dashboard"])
log = get_logger(__name__)


# ── Overview ──────────────────────────────────────────────────────────────────

@router.get("/overview", summary="Portfolio overview")
async def get_overview(
    mode: str = Query("PAPER", description="PAPER | LIVE"),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """High-level portfolio summary."""
    trade_mode = TradeMode(mode)

    # Open positions count
    pos_result = await db.execute(
        select(Position).where(Position.mode == trade_mode)
    )
    positions = pos_result.scalars().all()

    # Today's trades
    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    trades_result = await db.execute(
        select(Trade).where(
            Trade.mode == trade_mode,
            Trade.opened_at >= today_start,
        )
    )
    today_trades = trades_result.scalars().all()

    realised_pnl = sum(float(t.pnl or 0) for t in today_trades if not t.is_open)
    unrealised_pnl = sum(float(p.unrealised_pnl or 0) for p in positions)

    return {
        "mode": mode,
        "open_positions": len(positions),
        "realised_pnl_today": round(realised_pnl, 2),
        "unrealised_pnl": round(unrealised_pnl, 2),
        "total_pnl_today": round(realised_pnl + unrealised_pnl, 2),
        "trades_today": len(today_trades),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ── Positions ─────────────────────────────────────────────────────────────────

@router.get("/positions", summary="Open positions")
async def get_positions(
    mode: str = Query("PAPER"),
    db: AsyncSession = Depends(get_db),
) -> list[dict[str, Any]]:
    result = await db.execute(
        select(Position)
        .where(Position.mode == TradeMode(mode))
        .order_by(desc(Position.opened_at))
    )
    positions = result.scalars().all()
    return [
        {
            "id": str(p.id),
            "symbol": p.symbol,
            "exchange": p.exchange,
            "strategy": p.strategy,
            "side": p.side,
            "quantity": p.quantity,
            "avg_price": float(p.avg_price),
            "current_price": float(p.current_price or 0),
            "unrealised_pnl": float(p.unrealised_pnl or 0),
            "sl": float(p.sl) if p.sl else None,
            "target": float(p.target) if p.target else None,
            "trail_sl": float(p.trail_sl) if p.trail_sl else None,
            "opened_at": p.opened_at.isoformat(),
        }
        for p in positions
    ]


# ── Trades ────────────────────────────────────────────────────────────────────

@router.get("/trades", summary="Trade history")
async def get_trades(
    mode: str = Query("PAPER"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    result = await db.execute(
        select(Trade)
        .where(Trade.mode == TradeMode(mode))
        .order_by(desc(Trade.opened_at))
        .limit(limit)
        .offset(offset)
    )
    trades = result.scalars().all()
    return {
        "trades": [
            {
                "id": str(t.id),
                "symbol": t.symbol,
                "strategy": t.strategy,
                "side": t.side,
                "quantity": t.quantity,
                "entry_price": float(t.entry_price),
                "exit_price": float(t.exit_price) if t.exit_price else None,
                "pnl": float(t.pnl) if t.pnl else None,
                "pnl_pct": float(t.pnl_pct) if t.pnl_pct else None,
                "is_open": t.is_open,
                "exit_reason": t.exit_reason,
                "opened_at": t.opened_at.isoformat(),
                "closed_at": t.closed_at.isoformat() if t.closed_at else None,
            }
            for t in trades
        ],
        "limit": limit,
        "offset": offset,
    }


# ── Orders ────────────────────────────────────────────────────────────────────

@router.get("/orders", summary="Order book")
async def get_orders(
    mode: str = Query("PAPER"),
    limit: int = Query(50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> list[dict[str, Any]]:
    result = await db.execute(
        select(Order)
        .where(Order.mode == TradeMode(mode))
        .order_by(desc(Order.created_at))
        .limit(limit)
    )
    orders = result.scalars().all()
    return [
        {
            "id": str(o.id),
            "broker_order_id": o.broker_order_id,
            "symbol": o.symbol,
            "side": o.side,
            "order_type": o.order_type,
            "quantity": o.quantity,
            "price": float(o.price) if o.price else None,
            "filled_qty": o.filled_qty,
            "avg_fill_price": float(o.avg_fill_price) if o.avg_fill_price else None,
            "status": o.status,
            "error_msg": o.error_msg,
            "created_at": o.created_at.isoformat(),
        }
        for o in orders
    ]


# ── Signals ───────────────────────────────────────────────────────────────────

@router.get("/signals", summary="Recent signals")
async def get_signals(
    limit: int = Query(50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> list[dict[str, Any]]:
    result = await db.execute(
        select(Signal)
        .order_by(desc(Signal.received_at))
        .limit(limit)
    )
    signals = result.scalars().all()
    return [
        {
            "id": str(s.id),
            "strategy": s.strategy,
            "symbol": s.symbol,
            "exchange": s.exchange,
            "action": s.action,
            "price": float(s.price),
            "sl": float(s.sl) if s.sl else None,
            "target": float(s.target) if s.target else None,
            "confidence": float(s.confidence) if s.confidence else None,
            "ai_filtered": s.ai_filtered,
            "processed": s.processed,
            "mode": s.mode,
            "received_at": s.received_at.isoformat(),
        }
        for s in signals
    ]


# ── Strategy Performance ──────────────────────────────────────────────────────

@router.get("/performance", summary="Strategy performance")
async def get_performance(
    mode: str = Query("PAPER"),
    db: AsyncSession = Depends(get_db),
) -> list[dict[str, Any]]:
    result = await db.execute(
        select(StrategyStats).where(StrategyStats.mode == TradeMode(mode))
    )
    stats = result.scalars().all()
    return [
        {
            "strategy": s.strategy,
            "total_trades": s.total_trades,
            "win_rate": round(float(s.win_rate or 0) * 100, 2),
            "profit_factor": round(float(s.profit_factor or 0), 3),
            "total_pnl": float(s.total_pnl or 0),
            "max_drawdown_pct": float(s.max_drawdown_pct or 0),
            "sharpe_ratio": float(s.sharpe_ratio or 0),
            "expectancy": float(s.expectancy or 0),
            "is_live_eligible": s.is_live_eligible,
            "last_updated": s.last_updated.isoformat(),
        }
        for s in stats
    ]


# ── Equity Chart ──────────────────────────────────────────────────────────────

@router.get("/equity-chart", summary="Equity curve for charting")
async def get_equity_chart(
    mode: str = Query("PAPER"),
    strategy: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """
    Returns cumulative P&L time series for a Plotly line chart.
    Format: { timestamps: [...], equity: [...] }
    """
    query = (
        select(Trade.closed_at, Trade.pnl)
        .where(
            Trade.mode == TradeMode(mode),
            Trade.is_open == False,  # noqa: E712
            Trade.pnl.isnot(None),
        )
    )
    if strategy:
        query = query.where(Trade.strategy == strategy)
    query = query.order_by(Trade.closed_at)

    result = await db.execute(query)
    rows = result.all()

    if not rows:
        return {"timestamps": [], "equity": [], "cumulative_pnl": []}

    timestamps = [r.closed_at.isoformat() for r in rows]
    pnls = [float(r.pnl) for r in rows]

    cum_pnl = []
    running = 0.0
    for p in pnls:
        running += p
        cum_pnl.append(round(running, 2))

    return {
        "timestamps": timestamps,
        "pnl_per_trade": pnls,
        "cumulative_pnl": cum_pnl,
    }
