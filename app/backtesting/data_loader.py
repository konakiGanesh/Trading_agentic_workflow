"""
app/backtesting/data_loader.py
==============================
Historical OHLCV data loader for backtesting.

Sources supported:
  1. CSV files (local)
  2. Dhan API (live historical via REST)
  3. yfinance (for non-Indian instruments / dev/testing)

All sources normalise to a standard OHLCV DataFrame:
  Index:   DatetimeIndex (UTC or IST aware)
  Columns: open, high, low, close, volume (all float64)
"""
from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import pandas as pd

from app.utils.logger import get_logger

log = get_logger(__name__)

TimeframeStr = Literal["1m", "5m", "15m", "30m", "1H", "4H", "1D"]

_TF_PANDAS_FREQ: dict[str, str] = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1H": "1H",
    "4H": "4H",
    "1D": "1D",
}

# Dhan API timeframe codes
_TF_DHAN: dict[str, str] = {
    "1m": "1",
    "5m": "5",
    "15m": "15",
    "30m": "30",
    "1H": "60",
    "1D": "D",
}


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to lowercase ohlcv and drop NaN rows."""
    df.columns = [c.lower().strip() for c in df.columns]
    rename = {}
    for col in df.columns:
        if "open" in col:
            rename[col] = "open"
        elif "high" in col:
            rename[col] = "high"
        elif "low" in col:
            rename[col] = "low"
        elif "close" in col and "adj" not in col:
            rename[col] = "close"
        elif "vol" in col:
            rename[col] = "volume"
    df = df.rename(columns=rename)
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df = df.dropna()
    df = df[df["volume"] > 0]
    df = df.sort_index()
    return df


# ── CSV loader ────────────────────────────────────────────────────────────────

def load_csv(
    path: str | Path,
    datetime_col: str = "datetime",
    tz: str = "Asia/Kolkata",
) -> pd.DataFrame:
    """
    Load OHLCV data from a CSV file.

    Expected CSV columns (case-insensitive):
      datetime, open, high, low, close, volume
    """
    df = pd.read_csv(str(path), parse_dates=[datetime_col])
    df = df.set_index(datetime_col)

    if df.index.tzinfo is None:
        df.index = df.index.tz_localize(tz)
    else:
        df.index = df.index.tz_convert(tz)

    df = _normalise(df)
    log.info("Loaded CSV data", path=str(path), rows=len(df))
    return df


# ── yfinance loader (dev/testing) ─────────────────────────────────────────────

def load_yfinance(
    symbol: str,
    timeframe: TimeframeStr = "15m",
    period: str = "60d",
    tz: str = "Asia/Kolkata",
) -> pd.DataFrame:
    """
    Download historical OHLCV from yfinance.

    For NSE stocks append .NS (e.g., 'RELIANCE.NS').
    Requires: pip install yfinance
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("yfinance not installed. Run: pip install yfinance")

    freq = _TF_PANDAS_FREQ.get(timeframe, "15min")
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=freq, auto_adjust=True)

    if df.empty:
        raise ValueError(f"No data returned for {symbol}")

    df.index = df.index.tz_convert(tz)
    df = _normalise(df)
    log.info("Loaded yfinance data", symbol=symbol, rows=len(df))
    return df


# ── Dhan API historical loader ────────────────────────────────────────────────

async def load_dhan(
    security_id: str,
    exchange_segment: str,
    timeframe: TimeframeStr,
    from_date: datetime,
    to_date: datetime,
) -> pd.DataFrame:
    """
    Fetch historical OHLCV from Dhan API.

    Args:
        security_id: Dhan security ID (e.g., '1333' for HDFC Bank)
        exchange_segment: 'NSE_EQ' | 'NSE_FNO' | 'BSE_EQ'
        timeframe: candle timeframe
        from_date: start datetime
        to_date: end datetime
    """
    import httpx
    from app.config.settings import get_settings
    settings = get_settings()

    # Dhan uses separate endpoints for intraday vs historical daily
    if timeframe == "1D":
        endpoint = f"{settings.dhan_base_url}/v2/charts/historical"
    else:
        endpoint = f"{settings.dhan_base_url}/v2/charts/intraday"

    payload = {
        "securityId": security_id,
        "exchangeSegment": exchange_segment,
        "instrument": "EQUITY",
        "interval": _TF_DHAN.get(timeframe, "15"),
        "fromDate": from_date.strftime("%Y-%m-%d"),
        "toDate": to_date.strftime("%Y-%m-%d"),
    }

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            endpoint,
            json=payload,
            headers={
                "access-token": settings.dhan_access_token,
                "client-id": settings.dhan_client_id,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()

    # Dhan returns arrays: open[], high[], low[], close[], volume[], timestamp[]
    timestamps = data.get("timestamp", [])
    opens = data.get("open", [])
    highs = data.get("high", [])
    lows = data.get("low", [])
    closes = data.get("close", [])
    volumes = data.get("volume", [])

    if not timestamps:
        raise ValueError(f"No data returned for security_id={security_id}")

    idx = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("Asia/Kolkata")
    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=idx,
    ).astype(float)
    df = df.dropna().sort_index()

    log.info(
        "Loaded Dhan historical data",
        security_id=security_id,
        rows=len(df),
        timeframe=timeframe,
    )
    return df


# ── Resampler ─────────────────────────────────────────────────────────────────

def resample(df: pd.DataFrame, target_timeframe: TimeframeStr) -> pd.DataFrame:
    """
    Resample a higher-resolution OHLCV DataFrame to a lower frequency.
    E.g., 1m → 15m, 15m → 1H.
    """
    freq = _TF_PANDAS_FREQ[target_timeframe]
    ohlc = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    return df.resample(freq).agg(ohlc).dropna()
