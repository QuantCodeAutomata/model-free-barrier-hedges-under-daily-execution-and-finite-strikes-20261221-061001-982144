"""Cells of the uncertain-volatility experiment: weekly pricing days, volatility band, boxes, model-free comparator.

Paper S12.2: pricing day = first trading day of each Wednesday-to-Tuesday week with units for two expiries; the
expiry is the nearest screened one at least UV_MIN_DAYS calendar days away; the band is the 1st-99th percentile of
five-day realised volatility over the previous 500 trading days (at least 120 observations).
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from src import config, hedge, uvm
from src.panel import Unit

TRADING_DAYS = 252  # trading days per year for annualised realised volatility (paper S12.2)
RV_DAYS = 5  # days of the realised-volatility window (paper S12.2)
BOX_MARGIN_TICKS = 0.01  # Robinson margin above which the band is compatible with the listed prices, in ticks (paper S12.2)
WEEK_ANCHOR = pd.Timestamp("2016-01-06")  # a Wednesday: weeks run Wednesday to Tuesday (paper S12.2)


def realised_vol(close: pd.Series) -> pd.Series:
    """Five-day realised volatility, annualised: sqrt(252/5 * sum of squared daily log returns)."""
    r2 = np.log(close).diff() ** 2
    return np.sqrt(TRADING_DAYS / RV_DAYS * r2.rolling(RV_DAYS).sum())


def vol_band(rv: pd.Series, day: pd.Timestamp) -> tuple[float, float] | None:
    """1st and 99th percentile of the five-day realised volatility over the UV_RV_WINDOW days up to ``day``; None if too few."""
    hist = rv.loc[:day].iloc[-config.UV_RV_WINDOW:].dropna()
    if len(hist) < config.UV_RV_MIN_OBS:
        return None
    lo, hi = np.percentile(hist, config.UV_BAND_PCT)
    return float(lo), float(hi)


def band_violated(rv: pd.Series, band: tuple[float, float], start: pd.Timestamp, end: pd.Timestamp) -> bool:
    """True when a five-day realised volatility in (start, end] leaves the band (out-of-sample check)."""
    path = rv.loc[start:end].iloc[1:].dropna()
    return bool(((path < band[0]) | (path > band[1])).any())


def weekly_cells(units: list[Unit]) -> list[tuple[Unit, pd.Timestamp]]:
    """Weekly cells of one chain: (unit of the nearest expiry >= UV_MIN_DAYS away, second-nearest screened expiry).

    A week (Wednesday to Tuesday) contributes its first pricing day with units for at least two expiries.
    """
    by_day: dict[pd.Timestamp, list[Unit]] = {}
    for u in units:
        by_day.setdefault(u.pricing_day, []).append(u)
    out: list[tuple[Unit, pd.Timestamp]] = []
    seen_weeks: set[int] = set()
    for day in sorted(by_day):
        us = sorted(by_day[day], key=lambda u: u.expiry)
        week = (day - WEEK_ANCHOR).days // 7
        if len(us) < 2 or week in seen_weeks:
            continue
        seen_weeks.add(week)
        far = [u for u in us if (u.expiry - u.pricing_day).days >= config.UV_MIN_DAYS]
        if far:
            out.append((far[0], us[1].expiry))
    return out


def model_free_bound(u: Unit, b: float, otm_only: bool = True, shift_ticks: float = 0.0) -> float:
    """Proposition-2 upper bound at the box midpoints (listed settlement prices), capped at 1.

    ``otm_only`` builds the call curve from the same information as the band problem: listed calls at k >= 1 and, at
    k < 1, calls implied from the listed puts by parity c = p + 1 - k; otherwise all listed calls enter. ``shift_ticks``
    moves every listed price (e.g. to the upper box end).
    """
    shift = shift_ticks * config.TICK / (u.D * u.F)
    kc, cc = u.call_k / u.F, u.call_px / (u.D * u.F) + shift
    if otm_only:
        kp, pp = u.put_k / u.F, u.put_px / (u.D * u.F) + shift
        k = np.r_[kp[kp < 1.0], kc[kc >= 1.0]]
        c = np.r_[pp[kp < 1.0] + 1.0 - kp[kp < 1.0], cc[kc >= 1.0]]
        kc, cc = k, c
    ratio = hedge.best_strike(kc, cc, b, True)[0]
    return float(min(ratio, 1.0)) if np.isfinite(ratio) else float("nan")


def option_set(u: Unit, otm_only: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward-normalised strikes, prices (C/(D F), P/(D F)) and call flags of the traded options; optionally only OTM ones."""
    k = np.r_[u.call_k, u.put_k] / u.F
    px = np.r_[u.call_px, u.put_px] / (u.D * u.F)
    is_call = np.r_[np.ones(len(u.call_k), bool), np.zeros(len(u.put_k), bool)]
    if otm_only:
        keep = (is_call & (k >= 1.0)) | (~is_call & (k <= 1.0))
        k, px, is_call = k[keep], px[keep], is_call[keep]
    return k, px, is_call


def box_margin(u: Unit, grid: uvm.Grid, otm_only: bool) -> float:
    """Static Robinson margin in ticks: the largest uniform shrink of the half-tick boxes (negative: the shortfall).

    LP over probability vectors on the grid with mean one whose option prices lie within (0.5 - m) ticks of the listed
    ones, maximising m; ignores the volatility band and the time structure, so it is an upper bound of the margin.
    """
    k, px, is_call = option_set(u, otm_only)
    g = uvm.option_payoffs(k, is_call, grid.x)
    n, m = len(grid.x), len(k)
    tick = config.TICK / (u.D * u.F)
    A = np.vstack([np.hstack([g, tick * np.ones((m, 1))]), np.hstack([-g, tick * np.ones((m, 1))])])
    b_ub = np.r_[px + 0.5 * tick, -px + 0.5 * tick]
    A_eq = np.vstack([np.r_[np.ones(n), 0.0], np.r_[grid.x, 0.0]])
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=A, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0, 1.0],
                  bounds=[(0, None)] * n + [(None, 0.5)], method="highs")
    return float(res.x[-1])


def half_width(margin: float) -> float:
    """Box half-width in ticks used for the dual: the paper's half tick shrunk by the Robinson margin when the chain is
    compatible, else widened to the static feasibility limit plus UV_REPAIR_SLACK_TICKS."""
    if margin > BOX_MARGIN_TICKS:
        return 0.5 - BOX_MARGIN_TICKS
    return 0.5 - margin + config.UV_REPAIR_SLACK_TICKS


def cell_problem(u: Unit, band: tuple[float, float], grid: uvm.Grid, h: float, half_ticks: float,
                 otm_only: bool = True) -> uvm.Problem:
    """Dual problem of a unit: listed options with boxes price +/- half_ticks ticks (forward units)."""
    k, px, is_call = option_set(u, otm_only)
    half = half_ticks * config.TICK / (u.D * u.F)
    return uvm.Problem(grid=grid, payoff=uvm.option_payoffs(k, is_call, grid.x), lo=np.maximum(px - half, 0.0),
                       hi=px + half, sig_lo=band[0], sig_hi=band[1], T=u.tau0, h=h)


def start_multipliers(u: Unit, b: float, prob: uvm.Problem) -> np.ndarray:
    """Dual start (mu_plus, mu_minus): zero multipliers."""
    return np.zeros(2 * len(prob.lo))


def extrapolate(v_coarse: float, v_fine: float, h_coarse: float, h_fine: float, order: float) -> float:
    """Value at h = 0 assuming V_h = V_0 - c h^order, from two step sizes (Richardson)."""
    return v_fine + (v_fine - v_coarse) * h_fine**order / (h_coarse**order - h_fine**order)


def convergence_slope(values: np.ndarray, steps: np.ndarray, reference: float) -> float:
    """Slope of log|V_h - V_ref| on log h over the coarser step sizes (paper S12.2); NaN if an error is zero."""
    err = np.abs(np.asarray(values, float) - reference)
    if np.any(err <= 0) or np.any(~np.isfinite(err)):
        return float("nan")
    return float(np.polyfit(np.log(steps), np.log(err), 1)[0])
