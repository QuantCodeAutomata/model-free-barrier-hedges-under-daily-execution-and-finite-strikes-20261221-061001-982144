"""Capped linear program for the DNT upper bound and minimal chain repairs (paper Sec. 2 'The linear program', Sec. 6).

The program prices the cheapest portfolio of listed calls, listed puts and forward legs entered at the two barriers
that dominates the upper semicontinuous envelope of the DNT payoff, in forward units (a forward costs nothing).
Solver: HiGHS through ``scipy.optimize.linprog``.
"""

from typing import NamedTuple

import numpy as np
from scipy.optimize import linprog

from src import config


class LPResult(NamedTuple):
    """Solution of the capped program."""

    value: float  # cheapest dominating cost in forward units (NaN when the solver does not return an optimum)
    status: int  # scipy status code (0 optimal, 2 infeasible, 3 unbounded)
    cap_binds: bool  # some leg of the reported optimum sits at the cap
    positions: np.ndarray  # calls, puts, forward at the lower barrier, forward at the upper barrier


def put_prices(k: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Listed put prices in forward units implied by parity at the call strikes: p = c - 1 + k."""
    return c - 1.0 + k


def knots(k: np.ndarray, b: float, bb: float, extra: float = config.LP_EXTRA_KNOT) -> np.ndarray:
    """Knots {0} U K U {b, bb} U {extra * K_max} (paper Sec. 2)."""
    return np.unique(np.concatenate([[0.0], k, [b, bb, extra * k.max()]]))


def _payoff_matrix(y: np.ndarray, k: np.ndarray, b: float, bb: float) -> np.ndarray:
    """Terminal payoffs of the unit legs at y: calls, puts, lower-barrier forward (y-b), upper-barrier forward (y-bb)."""
    calls = np.maximum(y[:, None] - k[None, :], 0.0)
    puts = np.maximum(k[None, :] - y[:, None], 0.0)
    return np.hstack([calls, puts, (y - b)[:, None], (y - bb)[:, None]])


def _constraint_rows(k: np.ndarray, b: float, bb: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows G with G @ x >= r for x = (calls, puts, x_L, x_U): dominance on the four path classes at the knots.

    Classes: no touch (y in [b, bb], payoff one), lower touched only (y <= bb), upper touched only (y >= b) and both
    touched (any y), the last three with payoff zero; the last two end with an asymptotic-slope row beyond the
    last knot.
    """
    kn = knots(k, b, bb)
    pay = _payoff_matrix(kn, k, b, bb)
    n = len(k)
    forward_l = np.zeros(2 * n + 2)
    forward_l[2 * n] = 1.0
    forward_u = np.zeros(2 * n + 2)
    forward_u[2 * n + 1] = 1.0
    option = pay.copy()
    option[:, 2 * n:] = 0.0
    inside = (kn >= b) & (kn <= bb)
    low = kn <= bb
    high = kn >= b
    rows, rhs = [], []

    def add(mask: np.ndarray, legs: tuple[bool, bool], level: float) -> None:
        g = option[mask].copy()
        if legs[0]:
            g[:, 2 * n] = pay[mask, 2 * n]
        if legs[1]:
            g[:, 2 * n + 1] = pay[mask, 2 * n + 1]
        rows.append(g)
        rhs.append(np.full(g.shape[0], level))

    add(inside, (False, False), 1.0)
    add(low, (True, False), 0.0)
    add(high, (False, True), 0.0)
    add(np.ones(len(kn), dtype=bool), (True, True), 0.0)
    slope = np.concatenate([np.ones(n), np.zeros(n), [0.0, 0.0]])
    rows += [(slope + forward_u)[None, :], (slope + forward_l + forward_u)[None, :]]
    rhs += [np.zeros(1), np.zeros(1)]
    return np.vstack(rows), np.concatenate(rhs), kn


def solve_dnt_lp(k: np.ndarray, c: np.ndarray, b: float, bb: float, cap: float = config.LP_CAP,
                 option_cost: float = 0.0) -> LPResult:
    """Capped program for the DNT upper bound on the chain (k, c) in forward units.

    ``option_cost`` is the cost h per contract added to every option leg (a long contract costs price + h, a short
    one earns price - h; forward legs are free). Positions of every leg lie in [-cap, cap].
    """
    n = len(k)
    g, r, _ = _constraint_rows(k, b, bb)
    price = np.concatenate([c, put_prices(k, c)])
    if option_cost > 0.0:
        m = g.shape[1]
        gs = np.hstack([g, -g[:, : 2 * n]])
        cost = np.concatenate([price + option_cost, np.zeros(2), -price + option_cost])
        bounds = [(0, cap)] * (2 * n) + [(-cap, cap)] * 2 + [(0, cap)] * (2 * n)
        cost = np.concatenate([price + option_cost, np.zeros(2), -price + option_cost])
        res = linprog(cost, A_ub=-gs, b_ub=-r, bounds=bounds, method="highs")
        x = res.x[:m] - np.concatenate([res.x[m:], np.zeros(2)]) if res.status == 0 else np.full(m, np.nan)
    else:
        cost = np.concatenate([price, np.zeros(2)])
        res = linprog(cost, A_ub=-g, b_ub=-r, bounds=[(-cap, cap)] * (2 * n + 2), method="highs")
        x = res.x if res.status == 0 else np.full(2 * n + 2, np.nan)
    if res.status != 0:
        return LPResult(float("nan"), int(res.status), False, x)
    return LPResult(float(res.fun), 0, bool(np.any(np.abs(x) >= cap - 1e-7)), x)


def dominance_slack(x: np.ndarray, k: np.ndarray, b: float, bb: float,
                    points: int = config.DNT_DENSE_POINTS) -> float:
    """Smallest value of (portfolio payoff - envelope payoff) over a dense sample of all path classes.

    A non-negative value (up to the solver tolerance) confirms dominance between the knots, including the region
    beyond the last knot where the slope is checked at a far point.
    """
    kn = knots(k, b, bb)
    grid = np.unique(np.concatenate([np.linspace(lo, hi, points) for lo, hi in zip(kn[:-1], kn[1:])]
                                    + [[kn[-1] * 10.0, kn[-1] * 100.0]]))
    pay = _payoff_matrix(grid, k, b, bb)
    n = len(k)
    opt = pay[:, : 2 * n] @ x[: 2 * n]
    fl, fu = pay[:, 2 * n] * x[2 * n], pay[:, 2 * n + 1] * x[2 * n + 1]
    inside = (grid >= b) & (grid <= bb)
    return float(min((opt - 1.0)[inside].min(), (opt + fl)[grid <= bb].min(), (opt + fu)[grid >= b].min(),
                     (opt + fl + fu).min()))


def no_arbitrage_slack(k: np.ndarray, c: np.ndarray) -> float:
    """Most negative violation of the finite-chain no-arbitrage conditions on a call curve (zero if free).

    Conditions: c >= max(1-k, 0), convexity of the points (0, 1), (k_i, c_i), and a non-positive last slope.
    """
    kk = np.concatenate([[0.0], k])
    cc = np.concatenate([[1.0], c])
    slopes = np.diff(cc) / np.diff(kk)
    parts = [np.min(c - np.maximum(1.0 - k, 0.0)), np.min(np.diff(slopes), initial=0.0), -slopes[-1]]
    return float(min(min(parts), 0.0))


def repair_support(k: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Support-function repair: lower convex hull (largest convex minorant) of the points, clipped to the bounds.

    Prices are first clipped to [max(1-k, 0), 1]; the greatest convex minorant of those points together with
    (0, 1) is taken; the part right of its minimum is flattened (non-increasing curve); finally the maximum with
    max(1-k, 0) keeps convexity and restores the lower arbitrage bound.
    """
    kk = np.concatenate([[0.0], k])
    y = np.concatenate([[1.0], np.clip(c, np.maximum(1.0 - k, 0.0), 1.0)])
    hull: list[int] = []
    for i in range(len(kk)):
        while len(hull) >= 2 and (y[hull[-1]] - y[hull[-2]]) * (kk[i] - kk[hull[-1]]) >= (
                y[i] - y[hull[-1]]) * (kk[hull[-1]] - kk[hull[-2]]):
            hull.pop()
        hull.append(i)
    g = np.interp(kk, kk[hull], y[hull])
    g[np.argmin(g):] = g.min()
    return np.maximum(g[1:], np.maximum(1.0 - k, 0.0))


def repair_lp(k: np.ndarray, c: np.ndarray, norm: str) -> np.ndarray:
    """Minimal repair of the call curve in the L1 or L-infinity norm (Cohen et al. 2020) by a linear program.

    Constraints: c' >= max(1-k, 0), convex through (0, 1), last slope <= 0. ``norm`` is 'l1' or 'linf'.
    """
    n = len(k)
    kk = np.concatenate([[0.0], k])
    h = np.diff(kk)
    rows = np.zeros((n, n))
    rhs = np.zeros(n)
    for m in range(n - 1):
        rows[m, m] += 1.0 / h[m] + 1.0 / h[m + 1]
        rows[m, m + 1] -= 1.0 / h[m + 1]
        if m == 0:
            rhs[0] = 1.0 / h[0]
        else:
            rows[m, m - 1] -= 1.0 / h[m]
    rows[n - 1, n - 1], rows[n - 1, n - 2] = 1.0, -1.0
    lower = np.maximum(1.0 - k, 0.0)
    extra = n if norm == "l1" else 1
    eye = np.eye(n)
    tcol = np.eye(n) if norm == "l1" else np.ones((n, 1))
    a = np.vstack([np.hstack([rows, np.zeros((n, extra))]), np.hstack([eye, -tcol]), np.hstack([-eye, -tcol])])
    b_ub = np.concatenate([rhs, c, -c])
    obj = np.concatenate([np.zeros(n), np.ones(extra) if norm == "l1" else [1.0]])
    bounds = [(lo, None) for lo in lower] + [(0, None)] * extra
    res = linprog(obj, A_ub=a, b_ub=b_ub, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"repair LP failed with status {res.status}")
    return np.maximum(res.x[:n], lower)


def repair_curve(k: np.ndarray, c: np.ndarray, method: str) -> np.ndarray:
    """Repaired call curve by 'support', 'l1' or 'linf'."""
    if method == "support":
        return repair_support(k, c)
    return repair_lp(k, c, method)


def repair_size(c: np.ndarray, c_rep: np.ndarray) -> tuple[float, float]:
    """(maximum absolute change, sum of absolute changes) of a repair in forward-unit prices."""
    d = np.abs(c_rep - c)
    return float(d.max()), float(d.sum())
