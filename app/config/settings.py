"""
app/config/settings.py
======================
Centralised, validated configuration using Pydantic Settings.

All values are loaded from environment variables (or .env file).
Sensitive values are never logged.
"""
from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, RedisDsn, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Core application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ──────────────────────────────────────────
    app_env: Literal["development", "paper", "live"] = "development"
    app_name: str = "AI_Trading_Agent"
    app_host: str = "0.0.0.0"
    app_port: int = Field(8000, ge=1024, le=65535)
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # ── Security ─────────────────────────────────────────────
    secret_key: str = Field(..., min_length=32)
    webhook_secret: str = Field(..., min_length=8)
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = Field(1440, ge=1)

    # ── Dhan Broker ──────────────────────────────────────────
    dhan_client_id: str
    dhan_access_token: str
    dhan_base_url: str = "https://api.dhan.co"
    dhan_ws_url: str = "wss://api-feed.dhan.co"

    # ── PostgreSQL ───────────────────────────────────────────
    database_url: PostgresDsn

    # ── Redis ────────────────────────────────────────────────
    redis_url: RedisDsn

    # ── Risk Management ──────────────────────────────────────
    max_daily_loss_pct: float = Field(2.0, gt=0, le=100)
    max_drawdown_pct: float = Field(5.0, gt=0, le=100)
    max_risk_per_trade_pct: float = Field(1.0, gt=0, le=100)
    max_open_positions: int = Field(5, ge=1)
    max_consecutive_losses: int = Field(5, ge=1)
    default_capital: float = Field(100000.0, gt=0)

    # ── Paper Trading ─────────────────────────────────────────
    paper_trading_capital: float = Field(100000.0, gt=0)
    paper_min_trades_for_live: int = Field(500, ge=1)
    paper_min_win_rate: float = Field(0.45, ge=0, le=1)
    paper_min_profit_factor: float = Field(1.5, ge=1)
    paper_max_drawdown_pct: float = Field(8.0, gt=0, le=100)

    # ── Feature Flags ─────────────────────────────────────────
    enable_ai_filter: bool = False
    enable_live_trading: bool = False  # Gated - never True without validation
    enable_paper_trading: bool = True
    enable_backtesting: bool = True

    # ── Prometheus ────────────────────────────────────────────
    prometheus_port: int = 9090
    grafana_port: int = 3000

    @field_validator("dhan_access_token", "secret_key", mode="before")
    @classmethod
    def _not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Value must not be empty")
        return v

    @model_validator(mode="after")
    def _live_trading_guard(self) -> "AppSettings":
        """Live trading may only be enabled when not in development."""
        if self.enable_live_trading and self.app_env == "development":
            raise ValueError(
                "enable_live_trading cannot be True in development environment"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached singleton settings instance."""
    return AppSettings()
