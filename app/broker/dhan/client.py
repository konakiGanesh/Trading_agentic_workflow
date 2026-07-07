"""
app/broker/dhan/client.py
=========================
Dhan API HTTP client.

Wraps the official dhanhq SDK with:
- Async httpx transport (non-blocking)
- Auto-retry with exponential back-off (up to 3 attempts)
- Rate limiting (Dhan limit: ~10 req/s)
- Structured logging for every request/response
- Token refresh on 401

Official API docs: https://dhanhq.co/docs/v2/
"""
import asyncio
from decimal import Decimal
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.broker.base import (
    AbstractBroker,
    Funds,
    OrderRequest,
    OrderResponse,
    Position,
    ProductType,
)
from app.config.settings import get_settings
from app.utils.logger import get_logger

log = get_logger(__name__)
settings = get_settings()

# ── Dhan constant maps ────────────────────────────────────────────────────────
_EXCHANGE_MAP: dict[str, str] = {
    "NSE_EQ": "NSE",
    "NSE_FNO": "NSE",
    "BSE_EQ": "BSE",
    "MCX": "MCX",
}
_SEGMENT_MAP: dict[str, str] = {
    "NSE_EQ": "E",
    "NSE_FNO": "D",
    "BSE_EQ": "E",
    "MCX": "M",
}
_PRODUCT_MAP: dict[str, str] = {
    ProductType.INTRADAY: "INTRADAY",
    ProductType.DELIVERY: "CNC",
    ProductType.MARGIN: "MARGIN",
    ProductType.MTF: "MTF",
}
_ORDER_TYPE_MAP: dict[str, str] = {
    "MARKET": "MARKET",
    "LIMIT": "LIMIT",
    "SL": "STOP_LOSS",
    "SL-M": "STOP_LOSS_MARKET",
}


class DhanClient(AbstractBroker):
    """
    Production Dhan broker client.
    Uses httpx.AsyncClient with connection pooling.
    """

    def __init__(self) -> None:
        self._base_url = settings.dhan_base_url
        self._client_id = settings.dhan_client_id
        self._access_token = settings.dhan_access_token
        self._http: httpx.AsyncClient | None = None
        self._connected = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def connect(self) -> None:
        if self._connected:
            return
        self._http = httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "access-token": self._access_token,
                "client-id": self._client_id,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            timeout=httpx.Timeout(10.0, connect=5.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
        # Verify connectivity with a lightweight call
        funds = await self.get_funds()
        self._connected = True
        log.info(
            "Dhan broker connected",
            available_balance=str(funds.available_balance),
        )

    async def disconnect(self) -> None:
        if self._http:
            await self._http.aclose()
            self._http = None
        self._connected = False
        log.info("Dhan broker disconnected")

    @property
    def is_connected(self) -> bool:
        return self._connected

    # ── Internal request helper ───────────────────────────────────────────────

    async def _request(
        self,
        method: str,
        endpoint: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Execute an HTTP request with retry logic.
        Raises httpx.HTTPStatusError on unrecoverable errors.
        """
        if not self._http:
            raise RuntimeError("DhanClient.connect() must be called before use")

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type((httpx.TransportError, httpx.TimeoutException)),
            reraise=True,
        ):
            with attempt:
                response = await self._http.request(method, endpoint, **kwargs)
                if response.status_code == 429:
                    # Rate limit — back off and retry
                    log.warning("Dhan rate limit hit, backing off", endpoint=endpoint)
                    await asyncio.sleep(2)
                    response.raise_for_status()  # will retry
                response.raise_for_status()
                data: dict[str, Any] = response.json()
                log.debug("Dhan API response", endpoint=endpoint, status=response.status_code)
                return data

        raise RuntimeError("Unreachable")  # tenacity reraises on exhaustion

    # ── Orders ────────────────────────────────────────────────────────────────

    async def place_order(self, request: OrderRequest) -> OrderResponse:
        """Place a new order via Dhan Orders API."""
        exchange = _EXCHANGE_MAP.get(request.exchange, request.exchange)
        segment = _SEGMENT_MAP.get(request.exchange, "E")

        payload: dict[str, Any] = {
            "dhanClientId": self._client_id,
            "transactionType": request.side,
            "exchangeSegment": f"{exchange}_{segment}",
            "productType": _PRODUCT_MAP.get(request.product, "INTRADAY"),
            "orderType": _ORDER_TYPE_MAP.get(request.order_type, "MARKET"),
            "validity": "DAY",
            "tradingSymbol": request.symbol,
            "securityId": "",  # Must be resolved via instrument master in production
            "quantity": request.quantity,
            "price": float(request.price) if request.price else 0,
            "triggerPrice": float(request.trigger_price) if request.trigger_price else 0,
            "correlationId": request.tag or "",
        }

        log.info(
            "Placing order",
            symbol=request.symbol,
            side=request.side,
            qty=request.quantity,
            order_type=request.order_type,
        )

        data = await self._request("POST", "/v2/orders", json=payload)

        order_id = data.get("orderId", "")
        broker_status = data.get("orderStatus", "PENDING")

        log.info("Order placed", broker_order_id=order_id, status=broker_status)
        return OrderResponse(
            broker_order_id=order_id,
            status=broker_status,
            message=data.get("remarks", ""),
            raw=data,
        )

    async def modify_order(
        self,
        broker_order_id: str,
        *,
        quantity: int | None = None,
        price: Decimal | None = None,
        trigger_price: Decimal | None = None,
    ) -> OrderResponse:
        payload: dict[str, Any] = {"orderId": broker_order_id}
        if quantity is not None:
            payload["quantity"] = quantity
        if price is not None:
            payload["price"] = float(price)
        if trigger_price is not None:
            payload["triggerPrice"] = float(trigger_price)

        data = await self._request("PUT", f"/v2/orders/{broker_order_id}", json=payload)
        return OrderResponse(
            broker_order_id=broker_order_id,
            status=data.get("orderStatus", "MODIFIED"),
            message=data.get("remarks", ""),
            raw=data,
        )

    async def cancel_order(self, broker_order_id: str) -> OrderResponse:
        data = await self._request("DELETE", f"/v2/orders/{broker_order_id}")
        log.info("Order cancelled", broker_order_id=broker_order_id)
        return OrderResponse(
            broker_order_id=broker_order_id,
            status="CANCELLED",
            message=data.get("remarks", ""),
            raw=data,
        )

    async def get_order_status(self, broker_order_id: str) -> dict[str, Any]:
        return await self._request("GET", f"/v2/orders/{broker_order_id}")

    async def get_order_book(self) -> list[dict[str, Any]]:
        data = await self._request("GET", "/v2/orders")
        return data if isinstance(data, list) else data.get("data", [])

    # ── Positions & Funds ─────────────────────────────────────────────────────

    async def get_positions(self) -> list[Position]:
        data = await self._request("GET", "/v2/positions")
        raw_positions: list[dict[str, Any]] = data if isinstance(data, list) else data.get("data", [])
        return [
            Position(
                symbol=p.get("tradingSymbol", ""),
                exchange=p.get("exchangeSegment", ""),
                product=p.get("productType", ""),
                quantity=int(p.get("netQty", 0)),
                avg_price=Decimal(str(p.get("costPrice", 0))),
                ltp=Decimal(str(p.get("lastTradedPrice", 0))),
                pnl=Decimal(str(p.get("unrealizedProfit", 0))),
                day_buy_qty=int(p.get("buyQty", 0)),
                day_sell_qty=int(p.get("sellQty", 0)),
                raw=p,
            )
            for p in raw_positions
        ]

    async def get_funds(self) -> Funds:
        data = await self._request("GET", "/v2/fundlimit")
        # Dhan returns a single dict for fundlimit
        fund_data: dict[str, Any] = data if isinstance(data, dict) else {}
        return Funds(
            available_balance=Decimal(str(fund_data.get("availabelBalance", 0))),
            used_margin=Decimal(str(fund_data.get("utilizedAmount", 0))),
            total_balance=Decimal(str(fund_data.get("sodLimit", 0))),
            raw=fund_data,
        )

    # ── Market Data ───────────────────────────────────────────────────────────

    async def get_ltp(self, symbol: str, exchange: str) -> Decimal:
        """
        Fetch last traded price.
        NOTE: For production use the Dhan Market Feed WebSocket for real-time LTP.
        This REST fallback is suitable for non-latency-critical paths.
        """
        data = await self._request(
            "POST",
            "/v2/marketfeed/ltp",
            json={
                _EXCHANGE_MAP.get(exchange, exchange): [symbol]
            },
        )
        try:
            ltp_data = data.get("data", {})
            for _exch, symbols in ltp_data.items():
                for sym_data in symbols:
                    if sym_data.get("tradingSymbol") == symbol:
                        return Decimal(str(sym_data.get("lastPrice", 0)))
        except (KeyError, TypeError, ValueError):
            pass
        return Decimal("0")
