# AI Trading Agent

> Production-grade, AI-powered automated trading platform built on FastAPI, Dhan API, Redis, and PostgreSQL.

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                         TradingView                                  │
│                    (Pine Script Alerts)                              │
└─────────────────────────────┬────────────────────────────────────────┘
                              │ HTTPS Webhook
                              ▼
┌──────────────────────────────────────────────────────────────────────┐
│                     Nginx (Rate Limiting)                            │
└─────────────────────────────┬────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────────┐
│                    FastAPI Application                               │
│  ┌──────────────┐  ┌───────────────┐  ┌──────────────────────────┐  │
│  │  Webhook API  │  │  Strategy API  │  │    Dashboard API         │  │
│  └──────┬───────┘  └───────────────┘  └──────────────────────────┘  │
│         │                                                            │
│         ▼                                                            │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                   Redis Order Queue                          │   │
│  └───────────────────────┬──────────────────────────────────────┘   │
│                          │                                           │
│                          ▼                                           │
│  ┌───────────────────────────────────────────────────────────────┐   │
│  │                  Execution Engine                             │   │
│  │   ┌──────────────────┐     ┌────────────────────────────┐    │   │
│  │   │  Risk Manager     │     │  Paper / Live Engine       │    │   │
│  │   └──────────────────┘     └────────────┬───────────────┘    │   │
│  └────────────────────────────────────────┼────────────────────┘   │
│                                           │                         │
│                              ┌────────────▼────────────┐           │
│                              │    Dhan Broker API       │           │
│                              └─────────────────────────┘           │
└──────────────────────────────────────────────────────────────────────┘
                              │
          ┌───────────────────┼─────────────────────┐
          ▼                   ▼                      ▼
   ┌─────────────┐   ┌───────────────┐    ┌──────────────────┐
   │ PostgreSQL  │   │    Redis       │    │   Prometheus /   │
   │ (trades,    │   │  (queue,       │    │    Grafana        │
   │  orders,    │   │   pub/sub,     │    │  (monitoring)    │
   │  signals)   │   │   cache)       │    │                  │
   └─────────────┘   └───────────────┘    └──────────────────┘
```

## Project Structure

```
trading-agent/
├── app/
│   ├── main.py                    # FastAPI entry point
│   ├── api/routes/
│   │   └── webhook.py             # TradingView webhook receiver
│   ├── broker/
│   │   ├── base.py                # Abstract broker interface
│   │   └── dhan/
│   │       ├── client.py          # Dhan HTTP API client
│   │       └── websocket.py       # Real-time market feed
│   ├── strategies/
│   │   ├── base.py                # Abstract strategy interface
│   │   ├── engine.py              # Strategy registry & signal routing
│   │   └── ema_cross.py           # EMA Crossover strategy
│   ├── risk/
│   │   └── manager.py             # Circuit breaker, position sizing
│   ├── paper/
│   │   └── engine.py              # Paper trading simulation
│   ├── execution/
│   │   └── engine.py              # Order execution loop
│   ├── database/
│   │   ├── connection.py          # Async SQLAlchemy
│   │   └── models.py              # ORM models
│   ├── config/
│   │   └── settings.py            # Pydantic Settings
│   └── utils/
│       ├── logger.py              # Structured JSON logging
│       └── redis_client.py        # Redis helpers
├── tests/
│   ├── conftest.py
│   └── unit/
│       ├── test_webhook.py
│       ├── test_risk.py
│       ├── test_strategies.py
│       └── test_paper_engine.py
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── prometheus.yml
│   └── nginx/nginx.conf
├── requirements.txt
├── pyproject.toml
└── .env.example
```

## Implemented Modules (Phase 1)

| Module | Status | Description |
|--------|--------|-------------|
| Configuration | ✅ | Pydantic Settings, validated, type-safe |
| Webhook Receiver | ✅ | HMAC-safe secret validation, Pydantic payload |
| Database Models | ✅ | Signal, Order, Trade, Position, StrategyStats |
| Redis Queue | ✅ | FIFO order queue, pub/sub signals |
| Dhan Broker Client | ✅ | Async httpx, retry, all order types |
| Dhan WebSocket Feed | ✅ | Real-time ticks, auto-reconnect |
| Risk Manager | ✅ | Circuit breaker, daily loss, drawdown, sizing |
| Strategy Base | ✅ | Abstract interface for unlimited strategies |
| EMA Cross Strategy | ✅ | ATR SL/TP, volume filter, confidence scoring |
| Strategy Engine | ✅ | Registry, voting, confidence-weighted consensus |
| Paper Trading Engine | ✅ | Simulation, slippage, SL/Target/TrailSL |
| Execution Engine | ✅ | Queue consumer, paper + live routing, retry |
| Structured Logging | ✅ | JSON logs, audit trail, sensitive masking |
| Docker Stack | ✅ | App + PG + Redis + Prometheus + Grafana + Nginx |
| Unit Tests | ✅ | Webhook, Risk, Strategies, Paper Engine |

## Roadmap

- [ ] Supertrend, VWAP, RSI, MACD, Bollinger, ORB strategies
- [ ] Backtesting engine (vectorbt + walk-forward validation)
- [ ] AI signal filter (XGBoost/LightGBM)
- [ ] Regime detection (Hidden Markov Model)
- [ ] Dashboard (FastAPI + Plotly)
- [ ] Alembic migrations
- [ ] Live trading engine (post 500 paper trades)

## Quick Start

```bash
# 1. Clone
git clone https://github.com/konakiGanesh/Trading_agentic_workflow.git
cd Trading_agentic_workflow

# 2. Configure
cp .env.example .env
# Edit .env — fill in Dhan credentials and secrets

# 3. Run with Docker
cd docker
docker-compose up -d

# 4. Test webhook (from TradingView alert message body)
curl -X POST http://localhost/api/v1/webhook/tradingview \
  -H "Content-Type: application/json" \
  -d '{
    "secret": "your-webhook-secret",
    "strategy": "EMA_CROSS",
    "symbol": "RELIANCE",
    "exchange": "NSE_EQ",
    "action": "BUY",
    "price": "2450.50",
    "sl": "2420.00",
    "target": "2500.00",
    "timeframe": "15m"
  }'
```

## TradingView Pine Script Alert Setup

In your Pine Script strategy, send alerts as JSON:

```pinescript
alertcondition(longCondition, title="BUY", message='{"secret":"YOUR_SECRET","strategy":"EMA_CROSS","symbol":"{{ticker}}","exchange":"NSE_EQ","action":"BUY","price":"{{close}}","sl":"{{plot_0}}","target":"{{plot_1}}","timeframe":"{{interval}}"}')
```

Point the alert webhook URL to: `https://your-domain.com/api/v1/webhook/tradingview`

## Risk Management

The platform enforces hard limits **before** every order:

| Guard | Default | Description |
|-------|---------|-------------|
| Daily Loss | 2% | Circuit breaker - halts all trading |
| Max Drawdown | 5% | Rolling peak-to-trough halt |
| Consecutive Losses | 5 | Halt after N losses in a row |
| Max Open Positions | 5 | No new trades when full |
| Per-Trade Risk | 1% | ATR-based position sizing |

## Live Trading Gate

Live trading is **disabled by default** and gated behind strict criteria:

```
Minimum 500 paper trades
Win Rate ≥ 45%
Profit Factor ≥ 1.5
Max Drawdown < 8%
```

Set `ENABLE_LIVE_TRADING=true` in `.env` only after all gates pass.

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

## Security

- Webhook secret validated via constant-time HMAC comparison
- No secrets logged (structlog processor redacts sensitive keys)
- All credentials in `.env` (never committed)
- Nginx rate limiting: 30 req/s
- Non-root Docker user
- CORS restricted to localhost in development

## License

MIT — for educational and personal use. Do your own due diligence before trading real capital.