"""
tests/unit/test_paper_engine.py
================================
Unit tests for the Paper Trading Engine.
"""
import asyncio
import pytest

from app.paper.engine import PaperTradingEngine, PaperSessionStats


@pytest.fixture
def engine(monkeypatch):
    import app.paper.engine as pe
    import app.risk.manager as rm
    monkeypatch.setattr(pe.settings, "paper_trading_capital", 100_000.0)
    monkeypatch.setattr(rm.settings, "default_capital", 100_000.0)
    monkeypatch.setattr(rm.settings, "max_daily_loss_pct", 10.0)
    monkeypatch.setattr(rm.settings, "max_drawdown_pct", 20.0)
    monkeypatch.setattr(rm.settings, "max_risk_per_trade_pct", 2.0)
    monkeypatch.setattr(rm.settings, "max_open_positions", 5)
    monkeypatch.setattr(rm.settings, "max_consecutive_losses", 10)
    monkeypatch.setattr(pe.settings, "paper_min_trades_for_live", 500)
    monkeypatch.setattr(pe.settings, "paper_min_win_rate", 0.45)
    monkeypatch.setattr(pe.settings, "paper_min_profit_factor", 1.5)
    monkeypatch.setattr(pe.settings, "paper_max_drawdown_pct", 8.0)
    return PaperTradingEngine(capital=100_000.0)


BUY_SIGNAL = {
    "signal_id": "test-signal-1",
    "strategy": "EMA_CROSS",
    "symbol": "RELIANCE",
    "exchange": "NSE_EQ",
    "action": "BUY",
    "price": 2450.0,
    "quantity": 10,
    "sl": 2420.0,
    "target": 2510.0,
    "mode": "PAPER",
}


@pytest.mark.asyncio
async def test_process_buy_signal_opens_position(engine):
    order = await engine.process_signal(BUY_SIGNAL)
    assert order is not None
    assert order.side == "BUY"
    assert "RELIANCE" in engine.positions


@pytest.mark.asyncio
async def test_target_hit_closes_position(engine):
    await engine.process_signal(BUY_SIGNAL)
    assert "RELIANCE" in engine.positions

    # Simulate price hitting target
    await engine.update_prices({"RELIANCE": 2510.0})
    assert "RELIANCE" not in engine.positions
    assert engine.stats.total_trades == 1
    assert engine.stats.winning_trades == 1


@pytest.mark.asyncio
async def test_sl_hit_closes_position(engine):
    await engine.process_signal(BUY_SIGNAL)
    await engine.update_prices({"RELIANCE": 2419.0})  # below SL
    assert "RELIANCE" not in engine.positions
    assert engine.stats.losing_trades == 1


@pytest.mark.asyncio
async def test_capital_deducted_on_open(engine):
    initial_capital = engine.capital
    await engine.process_signal(BUY_SIGNAL)
    assert engine.capital < initial_capital


@pytest.mark.asyncio
async def test_capital_restored_on_close(engine):
    await engine.process_signal(BUY_SIGNAL)
    capital_after_open = engine.capital
    await engine.update_prices({"RELIANCE": 2510.0})  # target hit
    assert engine.capital > capital_after_open  # recovered + profit


def test_stats_not_live_eligible_without_trades(engine):
    eligible, reasons = engine.stats.is_live_eligible()
    assert eligible is False
    assert any("Trades" in r for r in reasons)


def test_slippage_applied_to_fill():
    engine = PaperTradingEngine(capital=1_000_000.0)
    fill = engine._simulate_fill("BUY", 1000.0)
    assert fill > 1000.0  # slippage makes fill slightly worse

    fill_sell = engine._simulate_fill("SELL", 1000.0)
    assert fill_sell < 1000.0
