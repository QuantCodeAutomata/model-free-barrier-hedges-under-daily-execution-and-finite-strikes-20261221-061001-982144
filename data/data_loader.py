"""Market-data loading: underlying daily bars (QuantX Dataloader) and listed option chains (Massive REST).

All market data of the repository enters through this module. Raw downloads are cached under
``/tmp/qca_cache`` (outside the repository).
"""

import datetime as dt
import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
MASSIVE_ROOT = "https://api.massive.com"
CACHE_DIR = Path(os.environ.get("QCA_CACHE_DIR", "/tmp/qca_cache"))
RETRY_STATUSES = {429, 500, 502, 503, 504}
FIELDS = ("open", "high", "low", "close", "volume")


class DataloaderError(RuntimeError):
    """A failed Dataloader or Massive request, or a load that returned nothing usable."""


def _keys() -> tuple[str, str]:
    load_dotenv()
    dl, ms = os.environ.get("DATALOADER_API_KEY"), os.environ.get("MASSIVE_API_KEY")
    if not dl or not ms:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    return dl, ms


def _dataloader_post(route: str, body: dict) -> dict:
    dl, ms = _keys()
    headers = {"Authorization": f"Bearer {dl}"}
    if route == "/fetch-ohlcvs":
        headers["X-Massive-Api-Key"] = ms
    for attempt in range(4):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        r = requests.post(API_ROOT + route, json=body, headers=headers, timeout=900)
        if r.status_code not in RETRY_STATUSES or attempt == 3:
            break
        time.sleep(5 * 2**attempt)
    if r.status_code != 200:
        raise DataloaderError(f"{route}: HTTP {r.status_code} {r.text[:200]}")
    return r.json()


def load_underlying_bars(ticker: str, start: str, end: str, adjust_dividends: bool = False,
                         use_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    """Daily OHLCV bars of one underlying from the Dataloader.

    Bars are split-adjusted and, unless ``adjust_dividends`` is True, NOT dividend-adjusted: option strikes
    are quoted in the unadjusted share unit, so spot must be too. Returns (bars indexed by New-York
    trading date with columns open/high/low/close/volume, ticker_details of the load).
    """
    key = hashlib.sha256(f"{ticker}|{start}|{end}|{adjust_dividends}".encode()).hexdigest()[:16]
    path, meta_path = CACHE_DIR / f"bars_{key}.pkl", CACHE_DIR / f"bars_{key}.json"
    if use_cache and path.exists() and meta_path.exists():
        return pd.read_pickle(path), json.loads(meta_path.read_text())
    body = {"tickers": [ticker], "timeframe": "1d", "start_date": start, "end_date": end,
            "source": "massive", "adjust_dividends": adjust_dividends, "yahoo_backstop": False}
    ans = _dataloader_post("/fetch-ohlcvs", body)["result"]
    if ans.get("data_stored"):
        raise DataloaderError("unexpected stored answer for a single ticker")
    df = pd.DataFrame(ans["ohlcv_df"]["rows"])
    if df.empty:
        raise DataloaderError(f"no bars for {ticker}")
    ts = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York")
    df.index = ts.dt.normalize().dt.tz_localize(None)
    df.index.name = "date"
    df = df[list(FIELDS)].astype(float).dropna(subset=["close"])
    details = ans.get("ticker_details") or []
    meta = {"ticker_details": details}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)
    meta_path.write_text(json.dumps(meta, default=str))
    return df, meta


_SESSION = requests.Session()
_SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32))


def _massive_get(url: str, params: dict | None = None) -> dict:
    """GET against Massive REST with bounded retries; the key is sent as a bearer header."""
    _, ms = _keys()
    for attempt in range(5):
        r = _SESSION.get(url, params=params, headers={"Authorization": f"Bearer {ms}"}, timeout=60)
        if r.status_code not in RETRY_STATUSES or attempt == 4:
            break
        time.sleep(float(r.headers.get("Retry-After") or 1.5 * 2**attempt))
    if r.status_code != 200:
        raise DataloaderError(f"massive GET {url.split('?')[0]}: HTTP {r.status_code} {r.text[:150]}")
    return r.json()


def third_friday(year: int, month: int) -> dt.date:
    """Standard monthly option expiry candidate: the third Friday of the month."""
    d = dt.date(year, month, 1)
    first_friday = d + dt.timedelta(days=(4 - d.weekday()) % 7)
    return first_friday + dt.timedelta(days=14)


def list_contracts(underlying: str, expiry: dt.date, strike_lo: float, strike_hi: float) -> pd.DataFrame:
    """Standard listed contracts (100 shares) of ``underlying`` expiring on ``expiry`` with strikes in range.

    Columns: ticker, contract_type (call/put), strike, expiry. Empty if nothing was listed that day.
    """
    params = {"underlying_ticker": underlying, "expiration_date": expiry.isoformat(), "expired": "true",
              "strike_price.gte": strike_lo, "strike_price.lte": strike_hi, "limit": 1000}
    rows, url, seen = [], f"{MASSIVE_ROOT}/v3/reference/options/contracts", set()
    while url and url not in seen:
        seen.add(url)
        ans = _massive_get(url, params)
        rows += ans.get("results", [])
        url, params = ans.get("next_url"), None
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["ticker", "contract_type", "strike", "expiry"])
    df = df[(df["shares_per_contract"] == 100) & df["ticker"].str.startswith(f"O:{underlying}{expiry:%y%m%d}")]
    out = df.rename(columns={"strike_price": "strike", "expiration_date": "expiry"})
    return out[["ticker", "contract_type", "strike", "expiry"]].reset_index(drop=True)


def _contract_bars(ticker: str, start: str, end: str) -> pd.DataFrame:
    url = f"{MASSIVE_ROOT}/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}"
    ans = _massive_get(url, {"adjusted": "false", "sort": "asc", "limit": 5000})
    res = ans.get("results") or []
    if not res:
        return pd.DataFrame(columns=["date", "close", "volume", "vwap"])
    df = pd.DataFrame(res)
    # daily aggregate stamps are Unix milliseconds at midnight New York time
    date = pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_convert("America/New_York").dt.normalize()
    return pd.DataFrame({"date": date.dt.tz_localize(None), "close": df["c"].astype(float),
                         "volume": df["v"].astype(float), "vwap": df["vw"].astype(float)})


def load_chain(underlying: str, expiry: dt.date, first_day: str, spot_ref: float, band: float,
               workers: int = 12, use_cache: bool = True) -> pd.DataFrame:
    """Daily option-contract prices of one expiry: the chain panel.

    Strikes within ``band`` (fraction) of ``spot_ref`` are fetched for ``first_day``..expiry. A contract
    contributes a row only on days it traded (an absent bar is not a zero bar). Columns: date,
    contract_type, strike, close, volume, vwap. ``close`` plays the role of the settlement price.
    """
    key = f"{underlying}_{expiry:%Y%m%d}_{first_day}_{band}_{round(spot_ref, 1)}"
    path = CACHE_DIR / f"chain_{key}.pkl"
    if use_cache and path.exists():
        return pd.read_pickle(path)
    cons = list_contracts(underlying, expiry, spot_ref * (1 - band), spot_ref * (1 + band))
    frames = []
    if len(cons):
        def one(i: int) -> pd.DataFrame:
            c = cons.iloc[i]
            b = _contract_bars(c["ticker"], first_day, expiry.isoformat())
            b["contract_type"], b["strike"] = c["contract_type"], float(c["strike"])
            return b
        with ThreadPoolExecutor(workers) as pool:
            frames = list(pool.map(one, range(len(cons))))
    out = (pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames)
           else pd.DataFrame(columns=["date", "close", "volume", "vwap", "contract_type", "strike"]))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out.to_pickle(path)
    return out


def load_stock_vwap(ticker: str, start: str, end: str) -> pd.Series:
    """Daily volume-weighted average price of an underlying (Massive aggregates; the Dataloader serves no VWAP)."""
    path = CACHE_DIR / f"vwap_{ticker}_{start}_{end}.pkl"
    if path.exists():
        return pd.read_pickle(path)["vwap"]
    url = f"{MASSIVE_ROOT}/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}"
    res = _massive_get(url, {"adjusted": "false", "sort": "asc", "limit": 50000}).get("results") or []
    if not res:
        raise DataloaderError(f"no VWAP for {ticker}")
    df = pd.DataFrame(res)
    date = pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_convert("America/New_York").dt.normalize()
    s = pd.Series(df["vw"].astype(float).to_numpy(), index=date.dt.tz_localize(None), name="vwap")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    s.to_frame().to_pickle(path)
    return s


def monthly_expiries(start: str, end: str) -> list[dt.date]:
    """Third-Friday expiry candidates between two ISO dates (inclusive by month)."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    return [third_friday(p.year, p.month) for p in pd.period_range(s, e, freq="M")
            if s.date() <= third_friday(p.year, p.month) <= e.date()]
