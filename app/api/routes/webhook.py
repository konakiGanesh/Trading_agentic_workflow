"""
app/api/routes/webhook.py
=========================
TradingView Webhook Receiver.

Responsibilities:
- Validate HMAC-SHA256 webhook secret header
- Parse and validate the alert payload via Pydantic
- Persist the signal to PostgreSQL
- Enqueue the order to Redis for async execution
- Return immediate 200 to TradingView (strict < 3 s requirement)

TradingView alert JSON format expected:
{
  "secret":    "your-webhook-secret",
  "strategy":  "EMA_CROSS",
  "symbol":    "RELIANCE",
  "exchange":  "NSE_EQ",
  "action":    "BUY",
  "price":     "2450.50",
  "quantity":  10,
  "sl":        "2420.00",
  "target":    "2500.00",
  "timeframe": "15m",
  "comment":   "optional free-text"
}
"""
import hashlib
import hmac
import json
from datetime import datetime, timezone
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import get_settings
from app.database.connection import get_db
from app.database.models import ExchangeSegment, OrderSide, Signal, TradeMode
from app.utils.logger import get_audit_logger, get_logger
from app.utils.redis_client import enqueue_order, publish_signal

router = APIRouter(prefix="/webhook", tags=["webhook"])
log = get_logger(__name__)
audit = get_audit_logger()
settings = get_settings()


# ── Pydantic request model ────────────────────────────────────────────────────

class WebhookPayload(BaseModel):
    """Validated TradingView webhook payload."""

    secret: str = Field(..., description="Shared webhook secret for validation")
    strategy: str = Field(..., min_length=1, max_length=100)
    symbol: str = Field(..., min_length=1, max_length=50)
    exchange: ExchangeSegment
    action: OrderSide
    price: float = Field(..., gt=0)
    quantity: int | None = Field(None, gt=0)
    sl: float | None = Field(None, gt=0)
    target: float | None = Field(None, gt=0)
    timeframe: str | None = Field(None, max_length=20)
    comment: str | None = Field(None, max_length=500)

    @field_validator("symbol", mode="before")
    @classmethod
    def _upper_symbol(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("price", "sl", "target", mode="before")
    @classmethod
    def _to_float(cls, v: Any) -> Any:
        if isinstance(v, str):
            return float(v.replace(",", ""))
        return v


class WebhookResponse(BaseModel):
    status: str
    signal_id: str
    queued: bool
    message: str


# ── Secret validation ─────────────────────────────────────────────────────────

def _validate_secret(payload_secret: str) -> None:
    """
    Compare the secret in the payload against the configured webhook secret
    using a constant-time comparison to prevent timing attacks.
    """
    expected = settings.webhook_secret.encode()
    received = payload_secret.encode()
    if not hmac.compare_digest(
        hashlib.sha256(expected).digest(),
        hashlib.sha256(received).digest(),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid webhook secret",
        )


# ── Route ─────────────────────────────────────────────────────────────────────

@router.post(
    "/tradingview",
    response_model=WebhookResponse,
    status_code=status.HTTP_200_OK,
    summary="Receive TradingView alert",
    description="Accepts a JSON alert from TradingView Pine Script strategy.",
)
async def receive_tradingview_alert(
    request: Request,
    body: Annotated[WebhookPayload, Body()],
    db: AsyncSession = Depends(get_db),
) -> WebhookResponse:
    """
    Entry point for all TradingView alerts.

    Flow:
    1. Validate webhook secret (constant-time compare)
    2. Determine trade mode (paper / live) from settings
    3. Persist signal to PostgreSQL
    4. Enqueue to Redis order queue
    5. Publish to Redis pub/sub for real-time dashboard
    6. Return 200 immediately
    """
    # 1. Validate secret
    _validate_secret(body.secret)

    # 2. Determine mode
    mode = (
        TradeMode.LIVE
        if settings.enable_live_trading
        else TradeMode.PAPER
    )

    # 3. Persist signal
    raw_payload = body.model_dump()
    raw_payload.pop("secret", None)  # Never persist the secret

    signal = Signal(
        strategy=body.strategy,
        symbol=body.symbol,
        exchange=body.exchange,
        action=body.action,
        price=body.price,
        quantity=body.quantity,
        sl=body.sl,
        target=body.target,
        raw_payload=raw_payload,
        mode=mode,
    )
    db.add(signal)
    await db.flush()  # get the generated id before commit

    signal_id = str(signal.id)

    # 4. Enqueue order
    order_payload: dict[str, Any] = {
        "signal_id": signal_id,
        "strategy": body.strategy,
        "symbol": body.symbol,
        "exchange": body.exchange.value,
        "action": body.action.value,
        "price": body.price,
        "quantity": body.quantity,
        "sl": body.sl,
        "target": body.target,
        "mode": mode.value,
        "received_at": datetime.now(timezone.utc).isoformat(),
    }
    await enqueue_order(order_payload)

    # 5. Pub/Sub broadcast
    await publish_signal(order_payload)

    # 6. Audit log
    audit.info(json.dumps({
        "event": "signal_received",
        "signal_id": signal_id,
        "strategy": body.strategy,
        "symbol": body.symbol,
        "action": body.action.value,
        "mode": mode.value,
    }))

    log.info(
        "Webhook received",
        signal_id=signal_id,
        strategy=body.strategy,
        symbol=body.symbol,
        action=body.action.value,
        mode=mode.value,
    )

    return WebhookResponse(
        status="ok",
        signal_id=signal_id,
        queued=True,
        message=f"Signal accepted for {body.symbol} [{body.action.value}]",
    )


@router.get("/health", tags=["health"], summary="Webhook health check")
async def webhook_health() -> dict[str, str]:
    return {"status": "healthy", "service": "webhook"}
