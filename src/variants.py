"""Execution-timing variants, trading-cost variants and the fill of dropped touches (paper Sec. 5.4, S5.23, E5-E7).

All functions act on the episode table of ``hedge.build_episodes`` (one row per unit x barrier). The shortfall of a
variant is recomputed from the terminal value of the hedge with the forward leg executed at the variant's price
(``hedge.terminal_value``): V = lam (max(+-(S_T - K), 0) +- (F_x - S_T)) (upper: +, lower: -), shortfall max(0, 1 - V).
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src import config, hedge
from src.panel import Unit

TIMING_VARIANTS = ("next_settlement", "next_open_basis", "touch_spot_close", "next_open_spot")  # paper S5.23 order


def shortfall_from_fill(ep: pd.DataFrame, fill: np.ndarray, extra_cost: np.ndarray | float = 0.0) -> np.ndarray:
    """Payoff-unit shortfall max(0, 1 - V + extra_cost) with the forward leg executed at ``fill`` (price per share).

    ``extra_cost`` is a cost in payoff units charged on the terminal value (zero for the frictionless hedge).
    """
    sign = np.where(ep["side"].to_numpy() == "up", 1.0, -1.0)
    s_t, K, lam = (ep[c].to_numpy() for c in ("S_T", "K", "lam"))
    value = lam * (np.maximum(sign * (s_t - K), 0.0) + sign * (fill - s_t))
    return np.maximum(0.0, 1.0 - value + extra_cost)


def variant_fill(ep: pd.DataFrame, variant: str, delay: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Forward-leg price of an execution-timing variant and the mask of episodes on which it is defined.

    Variants (``delay`` = 1, the day after the touch; ``delay`` = 0 gives the baseline fill for every variant):
      next_settlement: next window day's synthetic forward F_next;
      next_open_basis: next-day spot open scaled by the touch-day ratio F_s/S_c, i.e. open_next * F_s / S_c (the
        touch-day synthetic basis is assumed to persist overnight);
      touch_spot_close: touch-day spot close S_c (removes the basis);
      next_open_spot: next-day spot open (no basis; the paper's upper bound).
    A touch on the expiry day has no next day and keeps the touch-day fill F_s (the touch-day spot close equals the
    settlement there). The mask is False where the next-day quantity is missing.
    """
    if variant not in TIMING_VARIANTS:
        raise ValueError(variant)
    base = ep["F_s"].to_numpy(float)
    if delay == 0:
        return base, np.ones(len(ep), dtype=bool)
    last = (ep["j"] == ep["n_win"] - 1).to_numpy()
    if variant == "touch_spot_close":
        fill = ep["S_c"].to_numpy(float)
    elif variant == "next_settlement":
        fill = ep["F_next"].to_numpy(float)
    elif variant == "next_open_basis":
        fill = ep["open_next"].to_numpy(float) * base / ep["S_c"].to_numpy(float)
    else:
        fill = ep["open_next"].to_numpy(float)
    if variant != "touch_spot_close":
        fill = np.where(last, base, fill)
    return fill, np.isfinite(fill)


def cost_per_leg(ep: pd.DataFrame, h_ticks: float | np.ndarray = 0.0, venue: np.ndarray | None = None,
                 fee_ticks: float = 0.0) -> np.ndarray:
    """Cost in payoff units of trading both legs: COST_LEGS * lambda * (price shortfall per leg, USD per share).

    The per-leg price shortfall is h_ticks * TICK (symmetric half-spread of h ticks), plus a per-contract fee of
    ``fee_ticks`` ticks, plus ``venue`` (USD per share, one value per episode) if given. The option leg trades lambda
    calls at inception and the forward leg lambda units at the touch; the cost is charged undiscounted on the
    terminal value and leaves the premium unchanged.
    """
    per_leg = (np.asarray(h_ticks) + fee_ticks) * config.TICK
    if venue is not None:
        per_leg = per_leg + venue
    return config.COST_LEGS * ep["lam"].to_numpy() * per_leg


def pooled_p90_premium(ep: pd.DataFrame, extra_cost: np.ndarray | float = 0.0) -> float:
    """Pooled p90 in premium units of the shortfall with the baseline forward fill and a terminal-value cost."""
    sf = shortfall_from_fill(ep, ep["F_s"].to_numpy(float), extra_cost)
    return float(np.quantile(sf / ep["pi"].to_numpy(), 0.9))


def break_even_ticks(ep: pd.DataFrame, shift: float = config.P90_SHIFT_TARGET, h_max: float = 1000.0) -> float:
    """Symmetric per-leg tick cost h at which the pooled p90 (premium units) rises by ``shift``; NaN if above h_max."""
    base = pooled_p90_premium(ep)
    f = lambda h: pooled_p90_premium(ep, cost_per_leg(ep, h)) - base - shift
    return float(brentq(f, 0.0, h_max)) if f(h_max) > 0 else float("nan")


def venue_difference(units: list[Unit], q: float = config.VENUE_QUANTILE) -> float:
    """Quantile q of |F_s/S_c - exp(c tau_s)| S_c over all unit-days of a chain (USD per share).

    F_s/S_c is the synthetic-forward-to-close ratio of a window day and exp(c tau_s) the ratio implied by the
    pricing-day carry; the product with the close is the venue difference between the option-implied and the
    underlying close price, used as a per-leg charge.
    """
    d = []
    for u in units:
        ok = np.isfinite(u.win_fwd)
        d.append(np.abs(u.win_fwd[ok] / u.win_close[ok] - np.exp(u.carry * u.win_tau[ok])) * u.win_close[ok])
    return float(np.quantile(np.concatenate(d), q))


def fill_forward(S_c: float, F_prev: float, S_prev: float, expiry_day: bool) -> float:
    """Synthetic forward of a dropped touch day: S_c on the expiry day, else S_c F_prev/S_prev (previous forward
    scaled by the close change, i.e. the previous forward-to-close ratio is carried to the touch day)."""
    return S_c if expiry_day else S_c * F_prev / S_prev


def fill_dropped(df: pd.DataFrame, units: list[Unit]) -> pd.DataFrame:
    """Episode table with the dropped touches (touched, no synthetic forward) filled; adds the column ``filled``.

    The previous forward is that of the latest earlier window day with an admissible pair, or the pricing-day parity
    forward F_hat with the pricing-day close when there is none. Rows already closed are unchanged.
    """
    by_key = {(u.underlying, u.expiry, u.pricing_day): u for u in units}
    out = df.copy()
    out["filled"] = out["dropped"].astype(bool)
    for i in np.flatnonzero(out["filled"].to_numpy()):
        r = out.iloc[i]
        u = by_key[(r["chain"], r["expiry"], r["pricing_day"])]
        j = int(r["j"])
        prev = np.flatnonzero(np.isfinite(u.win_fwd[:j]))
        F_prev, S_prev = (u.win_fwd[prev[-1]], u.win_close[prev[-1]]) if len(prev) else (u.F, u.spot0)
        Fx = fill_forward(float(r["S_c"]), float(F_prev), float(S_prev), j == len(u.win_close) - 1)
        up = r["side"] == "up"
        V = hedge.terminal_value(float(r["S_T"]), float(r["K"]), float(r["lam"]), Fx, up)
        out.iloc[i, out.columns.get_loc("F_s")] = Fx
        out.iloc[i, out.columns.get_loc("V")] = V
        out.iloc[i, out.columns.get_loc("shortfall")] = max(0.0, 1.0 - V)
    out["shortfall_prem"] = out["shortfall"] / out["pi"]
    return out
