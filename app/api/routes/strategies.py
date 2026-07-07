"""
app/api/routes/strategies.py
============================
Strategy Management API.

Endpoints:
  GET  /strategies/          - List registered strategies
  POST /strategies/register  - Register a new strategy instance
  DELETE /strategies/{name}  - Deregister a strategy
  POST /strategies/run       - Manually trigger a strategy signal
  POST /strategies/backtest  - Run a quick backtest
"""
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.strategies.base import StrategyConfig
from app.strategies.engine import STRATEGY_CATALOGUE, StrategyEngine
from app.utils.logger import get_logger

router = APIRouter(prefix="/strategies", tags=["strategies"])
log = get_logger(__name__)

# Global engine instance (replaced by app.state in production)
_engine = StrategyEngine()


class RegisterStrategyRequest(BaseModel):
    strategy_name: str
    symbol: str
    exchange: str = "NSE_EQ"
    timeframe: str = "15m"
    params: dict[str, Any] = Field(default_factory=dict)


class BacktestRequest(BaseModel):
    strategy_name: str
    symbol: str = "RELIANCE.NS"
    timeframe: str = "15m"
    period: str = "1y"
    params: dict[str, Any] = Field(default_factory=dict)
    initial_capital: float = Field(100_000.0, gt=0)


@router.get("/", summary="List registered strategies")
async def list_strategies() -> list[dict[str, str]]:
    return _engine.list_strategies()


@router.get("/catalogue", summary="Available strategy names")
async def get_catalogue() -> list[str]:
    return list(STRATEGY_CATALOGUE.keys())


@router.post("/register", status_code=status.HTTP_201_CREATED, summary="Register strategy")
async def register_strategy(req: RegisterStrategyRequest) -> dict[str, str]:
    try:
        instance = _engine.register(
            strategy_name=req.strategy_name,
            symbol=req.symbol,
            exchange=req.exchange,
            timeframe=req.timeframe,
            params=req.params,
        )
        return {
            "status": "registered",
            "strategy": req.strategy_name,
            "symbol": req.symbol,
            "timeframe": req.timeframe,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.delete("/{strategy_name}", summary="Deregister strategy")
async def deregister_strategy(
    strategy_name: str,
    symbol: str,
    timeframe: str = "15m",
) -> dict[str, str]:
    _engine.deregister(strategy_name, symbol, timeframe)
    return {"status": "deregistered", "strategy": strategy_name}


@router.post("/backtest", summary="Run quick backtest")
async def run_backtest(req: BacktestRequest) -> dict[str, Any]:
    """
    Run a backtest using yfinance data (dev/testing only).
    For production use the backtesting engine directly with Dhan data.
    """
    try:
        from app.backtesting.data_loader import load_yfinance
        from app.backtesting.engine import BacktestEngine
        from app.strategies.engine import STRATEGY_CATALOGUE
        from app.strategies.base import StrategyConfig

        klass = STRATEGY_CATALOGUE.get(req.strategy_name)
        if klass is None:
            raise HTTPException(status_code=400, detail=f"Unknown strategy: {req.strategy_name}")

        df = load_yfinance(req.symbol, timeframe=req.timeframe, period=req.period)

        config = StrategyConfig(
            symbol=req.symbol,
            exchange="NSE_EQ",
            timeframe=req.timeframe,
            params=req.params,
        )
        strategy = klass(config)
        strategy.validate()

        engine = BacktestEngine(strategy, initial_capital=req.initial_capital)
        result = engine.run(df)

        return {
            "summary": result.summary(),
            "mc_95_drawdown": round(result.mc_95_drawdown, 2),
            "mc_median_equity": round(result.mc_median_equity, 2),
        }
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"yfinance not installed: {exc}",
        )
    except Exception as exc:
        log.error("Backtest error", error=str(exc), exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))
