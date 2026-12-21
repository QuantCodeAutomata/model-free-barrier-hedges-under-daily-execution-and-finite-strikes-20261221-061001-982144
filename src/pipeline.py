"""Shared pipeline: download chains, screen units, cache the panel of units (outside the repository)."""

import datetime as dt
import logging
import pickle
import time

import pandas as pd

from data import data_loader as dl
from src import config
from src.panel import Unit, build_units

log = logging.getLogger(__name__)
BARS_START = "2013-06-01"  # underlying history start (covers the 500-day volatility band before the first pricing day)


def load_bars(ticker: str) -> pd.DataFrame:
    """Daily OHLCV of the underlying, split-adjusted but not dividend-adjusted (option strikes are unadjusted)."""
    bars, meta = dl.load_underlying_bars(ticker, BARS_START, "2026-12-31", adjust_dividends=False)
    src = {d.get("data_source") for d in meta["ticker_details"]}
    if src - {"massive"}:
        log.warning("%s bars from non-Massive source: %s", ticker, src)
    return bars


def expiry_dates(bars: pd.DataFrame) -> list[pd.Timestamp]:
    """Monthly (third-Friday) expiries inside the sample; a holiday Friday moves to the previous trading day."""
    out = []
    for e in dl.monthly_expiries(config.SAMPLE_START, config.SAMPLE_END):
        t = pd.Timestamp(e)
        if t > bars.index[-1]:
            continue
        while t not in bars.index and t > bars.index[0]:
            t -= pd.Timedelta(days=1)
        out.append(t)
    return out


def build_ticker_panel(ticker: str, use_cache: bool = True) -> tuple[list[Unit], dict]:
    """Screened units of one chain over the whole sample, with screen counts per expiry (cached in /tmp)."""
    path = dl.CACHE_DIR / f"units_{ticker}_{config.SAMPLE_START}_{config.SAMPLE_END}_{config.PRICING_WINDOW_DAYS}_{config.STRIKE_BAND}.pkl"
    if use_cache and path.exists():
        return pickle.loads(path.read_bytes())
    bars = load_bars(ticker)
    units: list[Unit] = []
    counts: dict = {"pairs": 0, "pass_volume": 0, "pass_D": 0, "pass": 0, "expiries": 0, "no_contracts": 0}
    t0 = time.time()
    for T in expiry_dates(bars):
        start = T - pd.Timedelta(days=config.PRICING_WINDOW_DAYS + 5)
        if start < bars.index[0]:
            continue
        first = bars.index[bars.index >= start][0]
        chain = dl.load_chain(ticker, T.date(), first.date().isoformat(), float(bars.loc[first, "close"]),
                              config.STRIKE_BAND)
        counts["expiries"] += 1
        if chain.empty:
            counts["no_contracts"] += 1
            continue
        u, st = build_units(ticker, T.date(), chain, bars)
        units += u
        for k, v in st.items():
            counts[k] += v
    log.info("%s: %d units of %d pairs in %.0fs", ticker, len(units), counts["pairs"], time.time() - t0)
    dl.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps((units, counts)))
    return units, counts


def build_panel(tickers: list[str] | None = None) -> tuple[list[Unit], pd.DataFrame]:
    """Units of all chains plus a per-chain table of screen counts (pairs, pass shares)."""
    tickers = tickers or config.CHAINS
    units, rows = [], []
    for tk in tickers:
        u, c = build_ticker_panel(tk)
        units += u
        rows.append({"chain": tk, **c})
    return units, pd.DataFrame(rows)
