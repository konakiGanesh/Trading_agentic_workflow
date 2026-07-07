"""
tests/unit/test_risk.py
=======================
Unit tests for the Risk Management Engine.
"""
import pytest

from app.risk.manager import RiskManager, RiskState


@pytest.fixture
def risk(monkeypatch):
    """RiskManager with 100,000 capital and tight test limits."""
    # Patch settings to predictable values
    import app.risk.manager as rm
    monkeypatch.setattr(rm.settings, "max_daily_loss_pct", 2.0)
    monkeypatch.setattr(rm.settings, "max_drawdown_pct", 5.0)
    monkeypatch.setattr(rm.settings, "max_risk_per_trade_pct", 1.0)
    monkeypatch.setattr(rm.settings, "max_open_positions", 3)
    monkeypatch.setattr(rm.settings, "max_consecutive_losses", 3)
    monkeypatch.setattr(rm.settings, "default_capital", 100_000.0)
    return RiskManager(capital=100_000.0)


class TestRiskCheckOrder:
    def test_normal_order_allowed(self, risk):
        allowed, reason = risk.check_order("RELIANCE", 10, 2450.0, 2420.0)
        assert allowed is True
        assert reason == "OK"

    def test_max_positions_breached(self, risk):
        risk._state.open_positions = 3
        allowed, reason = risk.check_order("RELIANCE", 10, 2450.0, 2420.0)
        assert allowed is False
        assert "Max open positions" in reason

    def test_daily_loss_circuit_breaker(self, risk):
        risk._state.daily_pnl = -2001.0  # > 2% of 100k
        allowed, reason = risk.check_order("RELIANCE", 10, 2450.0, 2420.0)
        assert allowed is False
        assert risk.is_trading_halted

    def test_consecutive_losses_halt(self, risk):
        risk._state.consecutive_losses = 3
        allowed, reason = risk.check_order("RELIANCE", 10, 2450.0, 2420.0)
        assert allowed is False
        assert risk.is_trading_halted

    def test_per_trade_risk_exceeded(self, risk):
        # Risk = |2450 - 2350| * 100 = 10,000 = 10% of capital
        allowed, reason = risk.check_order("RELIANCE", 100, 2450.0, 2350.0)
        assert allowed is False
        assert "risk" in reason.lower()

    def test_circuit_breaker_blocks_all(self, risk):
        risk._state.circuit_broken = True
        risk._state.halt_reason = "Test halt"
        allowed, reason = risk.check_order("INFY", 5, 1500.0, 1480.0)
        assert allowed is False
        assert "Circuit breaker" in reason


class TestPositionSizing:
    def test_atr_based_sizing(self, risk):
        # Risk = 1% of 100k = 1000; SL distance = 30
        # Expected qty = floor(1000/30) = 33
        qty = risk.calculate_position_size(2450.0, 2420.0)
        assert qty == 33

    def test_fallback_sizing_no_sl(self, risk):
        qty = risk.calculate_position_size(1000.0, 0.0)
        assert qty >= 1

    def test_min_qty_is_one(self, risk):
        # Very wide SL → tiny qty → should floor to 1
        qty = risk.calculate_position_size(100.0, 0.0, atr=200.0)
        assert qty >= 1


class TestTradeRecording:
    def test_winning_trade_resets_consecutive(self, risk):
        risk._state.consecutive_losses = 2
        risk.record_trade_closed("RELIANCE", pnl=500.0)
        assert risk._state.consecutive_losses == 0
        assert risk._state.winning_trades == 1

    def test_losing_trade_increments_consecutive(self, risk):
        risk.record_trade_closed("RELIANCE", pnl=-200.0)
        assert risk._state.consecutive_losses == 1

    def test_daily_reset(self, risk):
        risk._state.daily_pnl = -5000.0
        risk._state.circuit_broken = True
        risk.reset_daily()
        assert risk._state.daily_pnl == 0.0
        assert risk._state.circuit_broken is False
