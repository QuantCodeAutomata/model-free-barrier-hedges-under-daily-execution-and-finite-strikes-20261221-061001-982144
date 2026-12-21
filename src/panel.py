"""Screened option units: parity screen (paper Sec. 4), synthetic forward path, unit records.

A unit is one (underlying, pricing day, expiry) pair that passes the screen. All prices are in the option's
quoting unit; the normalisation to forward units (k = K/F_hat, c = C/(D_hat*F_hat)) is applied in the consumers.
"""

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from src import bs, config


@dataclass
class Unit:
    """One screened pricing-day/expiry pair with its listed chain and realised window (t+1..T)."""

    underlying: str
    expiry: pd.Timestamp
    pricing_day: pd.Timestamp
    spot0: float  # underlying close on the pricing day (share unit of the chain)
    F: float  # parity forward F_hat
    D: float  # parity discount factor D_hat
    max_resid_ticks: float  # largest parity residual in ticks
    n_strikes: int  # doubly traded strikes passing the volume screen
    call_k: np.ndarray  # strikes of calls that traded on the pricing day
    call_px: np.ndarray  # their settlement prices
    call_vol: np.ndarray
    put_k: np.ndarray
    put_px: np.ndarray
    put_vol: np.ndarray
    atm_iv: float  # Black implied volatility at the doubly traded strike nearest F_hat (OTM leg)
    win_dates: np.ndarray  # trading days t+1..T (datetime64[ns])
    win_open: np.ndarray
    win_high: np.ndarray
    win_low: np.ndarray
    win_close: np.ndarray
    win_fwd: np.ndarray  # synthetic forward F_s of each window day, NaN when no admissible pair
    win_fwd_pairs: np.ndarray  # number of admissible pairs behind each F_s
    win_tau: np.ndarray  # years to expiry of each window day (calendar/365)
    tau0: float  # years from pricing day to expiry

    @property
    def spot_T(self) -> float:
        return float(self.win_close[-1])

    @property
    def x0(self) -> float:
        """Forward-normalised spot S_0/F_hat."""
        return self.spot0 / self.F

    @property
    def carry(self) -> float:
        """Implied carry c = -ln(x0)/tau0 (paper Sec. 5.3)."""
        return -np.log(self.x0) / self.tau0


def parity_fit(strikes: np.ndarray, call: np.ndarray, put: np.ndarray) -> tuple[float, float, float]:
    """Theil-Sen parity fit y_i = C(K_i) - P(K_i) = D*F - D*K_i (paper Sec. 4).

    Returns (D_hat, F_hat, max |residual|) with D_hat = -median pairwise slope and D_hat*F_hat = median
    intercept y_i - slope*K_i.
    """
    y = call - put
    slope = theilslopes(y, strikes)[0]
    D = -slope
    intercept = float(np.median(y - slope * strikes))
    resid = np.abs(y - (intercept + slope * strikes)).max()
    return float(D), float(intercept / D), float(resid)


def _matrices(chain: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Date x strike matrices of closes and volumes, per contract type; NaN where the contract did not trade."""
    out = {}
    for typ in ("call", "put"):
        sub = chain[(chain["contract_type"] == typ) & (chain["volume"] > 0)]
        out[f"{typ}_px"] = sub.pivot_table(index="date", columns="strike", values="close", aggfunc="last")
        out[f"{typ}_vol"] = sub.pivot_table(index="date", columns="strike", values="volume", aggfunc="sum")
    strikes = sorted(set().union(*[m.columns for m in out.values()]))
    dates = sorted(set().union(*[m.index for m in out.values()]))
    return {k: m.reindex(index=dates, columns=strikes) for k, m in out.items()}


def synthetic_forward(day: pd.Timestamp, spot_close: float, D_s: float, mats: dict[str, pd.DataFrame]) -> tuple[float, int]:
    """Synthetic forward of one day from admissible call/put pairs by parity: F = K + (C - P)/D_s.

    Admissible: both legs traded with at least FWD_MIN_VOLUME contracts. The median over the FWD_PAIRS strikes
    nearest the day's close is used. Returns (forward, number of admissible pairs); NaN when none.
    """
    if day not in mats["call_px"].index or day not in mats["put_px"].index:
        return float("nan"), 0
    c, p = mats["call_px"].loc[day], mats["put_px"].loc[day]
    cv, pv = mats["call_vol"].loc[day], mats["put_vol"].loc[day]
    ok = c.notna() & p.notna() & (cv >= config.FWD_MIN_VOLUME) & (pv >= config.FWD_MIN_VOLUME)
    if not ok.any():
        return float("nan"), 0
    K = np.asarray(c.index[ok], dtype=float)
    near = np.argsort(np.abs(K - spot_close))[: config.FWD_PAIRS]
    F = K[near] + (c[ok].to_numpy()[near] - p[ok].to_numpy()[near]) / D_s
    return float(np.median(F)), int(ok.sum())


def _atm_iv(F: float, D: float, tau: float, k: np.ndarray, call: np.ndarray, put: np.ndarray) -> float:
    """Implied volatility of the OTM leg at the doubly traded strike nearest the forward."""
    i = int(np.argmin(np.abs(k - F)))
    if k[i] >= F:
        return bs.implied_vol(call[i] / D, F, k[i], tau, True)
    return bs.implied_vol(put[i] / D, F, k[i], tau, False)


def build_units(underlying: str, expiry: dt.date, chain: pd.DataFrame, bars: pd.DataFrame) -> tuple[list[Unit], dict]:
    """Screen every pricing day of one expiry and return the passing units plus screen counts.

    ``chain`` is the long chain table from the data loader, ``bars`` the underlying's daily OHLCV (unadjusted for
    dividends). Pricing days are the trading days within PRICING_WINDOW_DAYS before expiry and strictly before it;
    the expiry date must be a trading day of ``bars`` (a unit enters only if it expires inside the panel).
    """
    T = pd.Timestamp(expiry)
    stats = {"pairs": 0, "pass_volume": 0, "pass_D": 0, "pass": 0}
    if chain.empty or T not in bars.index:
        return [], stats
    mats = _matrices(chain)
    days = bars.index[(bars.index >= T - pd.Timedelta(days=config.PRICING_WINDOW_DAYS)) & (bars.index <= T)]
    units: list[Unit] = []
    call_px, put_px, call_vol, put_vol = mats["call_px"], mats["put_px"], mats["call_vol"], mats["put_vol"]
    for t in days[:-1]:
        stats["pairs"] += 1
        if t not in call_px.index or t not in put_px.index:
            continue
        c, p, cv, pv = call_px.loc[t], put_px.loc[t], call_vol.loc[t], put_vol.loc[t]
        both = c.notna() & p.notna() & (cv >= config.MIN_VOLUME) & (pv >= config.MIN_VOLUME)
        if both.sum() < config.MIN_STRIKES:
            continue
        stats["pass_volume"] += 1
        k = np.asarray(c.index[both], dtype=float)
        D, F, resid = parity_fit(k, c[both].to_numpy(), p[both].to_numpy())
        if not (config.D_MIN <= D <= config.D_MAX):
            continue
        stats["pass_D"] += 1
        if resid > config.RESID_TICKS * config.TICK + 1e-12:
            continue
        stats["pass"] += 1
        tau0 = (T - t).days / 365.0
        win = bars.loc[(bars.index > t) & (bars.index <= T)]
        tau_s = np.array([(T - d).days / 365.0 for d in win.index])
        fwd = np.full(len(win), np.nan)
        npairs = np.zeros(len(win), dtype=int)
        for j, (d, row) in enumerate(win.iterrows()):
            D_s = D ** (tau_s[j] / tau0)
            fwd[j], npairs[j] = synthetic_forward(d, float(row["close"]), D_s, mats)
        tc, tp = c.notna() & (cv > 0), p.notna() & (pv > 0)
        iv = _atm_iv(F, D, tau0, k, c[both].to_numpy(), p[both].to_numpy())
        units.append(Unit(
            underlying=underlying, expiry=T, pricing_day=t, spot0=float(bars.loc[t, "close"]), F=F, D=D,
            max_resid_ticks=resid / config.TICK, n_strikes=int(both.sum()),
            call_k=np.asarray(c.index[tc], dtype=float), call_px=c[tc].to_numpy(), call_vol=cv[tc].to_numpy(),
            put_k=np.asarray(p.index[tp], dtype=float), put_px=p[tp].to_numpy(), put_vol=pv[tp].to_numpy(),
            atm_iv=iv, win_dates=win.index.to_numpy(), win_open=win["open"].to_numpy(), win_high=win["high"].to_numpy(),
            win_low=win["low"].to_numpy(), win_close=win["close"].to_numpy(), win_fwd=fwd, win_fwd_pairs=npairs,
            win_tau=tau_s, tau0=tau0))
    return units, stats
