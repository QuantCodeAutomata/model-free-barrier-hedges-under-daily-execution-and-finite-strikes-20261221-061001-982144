"""Bounds on the double-barrier touch events of a continuous martingale from a call curve (paper Sec. 6).

Forward units: X_0 = 1, barriers b < 1 < bbar. The four events partition the paths:
p (no barrier touched), q (upper touched, lower not), qt (lower touched, upper not), r (both touched).

Sharp bounds given a marginal mu (Cox-Oblój 2011a Props 2.1/2.3, Thms 2.2/2.4; Cox-Oblój 2015 Thms 2.2/2.4) are
computed as a linear program over the decomposition of mu into the five path classes
P, Q, Qt, Ru (upper first, then lower), Rd (lower first, then upper). By optional stopping at the barrier hitting
times a decomposition is the terminal law of a continuous uniformly integrable martingale started at 1 iff
  supp P in (b, bbar), supp Q in (b, inf), supp Qt in (-inf, bbar),
  E[X; Ru] = b |Ru|,  E[X; Rd] = bbar |Rd|,
  E[X; Q] = bbar |Q| + (bbar - b) |Ru|,  E[X; Qt] = b |Qt| - (bbar - b) |Rd|.
Bounds are suprema/infima (not necessarily attained).

Conservative bounds use only the listed calls (convexified curve at its vertices), cash, the forward and forward
positions opened at the first touch of each barrier (size depending on whether the other barrier was touched
before): the superhedge (upper bound) or subhedge (lower bound) with the smallest (largest) price, a linear
program. A call struck at a barrier that is not listed is thereby replaced by the listed strikes that make the
payoff dominate in the required direction, i.e. it is priced at the end of its feasible interval that is conservative.
"""

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

EVENTS = ("p", "q", "qt", "r")  # partition events: no touch, upper only, lower only, both
CLASSES = ("P", "Q", "Qt", "Ru", "Rd")  # path classes of the decomposition
CLASS_WEIGHT = {"p": (1, 0, 0, 0, 0), "q": (0, 1, 0, 0, 0), "qt": (0, 0, 1, 0, 0), "r": (0, 0, 0, 1, 1),
                "up": (0, 1, 0, 1, 1), "down": (0, 0, 1, 1, 1)}  # event indicator per class; 'up'/'down' = upper/lower barrier touched (q+r / qt+r)
LP_METHODS = ("highs", "highs-ds", "highs-ipm")  # scipy HiGHS solvers tried in turn when one returns an unrecognised status
SUPPORT_TOL = 1e-12  # tolerance for atoms at a barrier (not specified in the paper)


def _solve(*args, **kwargs):
    """scipy.optimize.linprog with the solvers of LP_METHODS tried until one reports success."""
    for method in LP_METHODS:
        res = linprog(*args, method=method, **kwargs)
        if res.status == 0:
            break
    return res


def _allowed(x: np.ndarray, b: float, bbar: float) -> np.ndarray:
    """Boolean (5, n): class j may carry the atom at x (open supports of the decomposition)."""
    return np.vstack([(x > b + SUPPORT_TOL) & (x < bbar - SUPPORT_TOL), x > b + SUPPORT_TOL, x < bbar - SUPPORT_TOL,
                      np.ones_like(x, dtype=bool), np.ones_like(x, dtype=bool)])


def sharp_bound(x: np.ndarray, m: np.ndarray, b: float, bbar: float, event: str, upper: bool) -> tuple[float, np.ndarray]:
    """Sharp upper (or lower) bound of P(event) given the atomic marginal (x, m); returns (value, class masses (5, n)).

    NaN value if the linear program is infeasible (marginal inconsistent with the barriers).
    """
    n = len(x)
    allowed = _allowed(x, b, bbar)
    w = np.repeat(np.asarray(CLASS_WEIGHT[event], dtype=float), n)
    cost = -w if upper else w
    eye = sp.identity(n, format="csr")
    mass_rows = sp.hstack([eye] * 5, format="csr")
    mom = np.zeros((4, 5 * n))
    mom[0, 3 * n:4 * n] = x - b  # Ru
    mom[1, 4 * n:5 * n] = x - bbar  # Rd
    mom[2, n:2 * n] = x - bbar  # Q
    mom[2, 3 * n:4 * n] = -(bbar - b)
    mom[3, 2 * n:3 * n] = x - b  # Qt
    mom[3, 4 * n:5 * n] = bbar - b
    A = sp.vstack([mass_rows, sp.csr_matrix(mom)], format="csr")
    rhs = np.concatenate([m, np.zeros(4)])
    ub = np.where(allowed.ravel(), np.inf, 0.0)
    res = _solve(cost, A_eq=A, b_eq=rhs, bounds=np.column_stack([np.zeros(5 * n), ub]))
    if res.status != 0:
        return float("nan"), np.full((5, n), np.nan)
    val = float(w @ res.x)
    return val, res.x.reshape(5, n)


def one_touch_family(xv: np.ndarray, cv: np.ndarray, bbar: float) -> float:
    """Family G^I: one-touch bound min over vertices K < bbar of c(K)/(bbar - K) (K = 0 gives 1/bbar)."""
    m = xv < bbar
    return float(np.min(cv[m] / (bbar - xv[m])))


def ruin_family(b: float, bbar: float) -> float:
    """Gambler's-ruin constant (1 - b)/(bbar - b): upper bound on P(upper barrier touched first)."""
    return (1.0 - b) / (bbar - b)


def _nodes(xv: np.ndarray, b: float, bbar: float, lo: float, hi: float) -> np.ndarray:
    """Evaluation nodes of a piecewise-linear payoff on [lo, hi] (hi may be inf)."""
    pts = np.concatenate([xv, [0.0, b, bbar]])
    pts = pts[(pts >= lo) & (pts <= hi)]
    return np.unique(np.concatenate([pts, [lo] if np.isfinite(lo) else [], [hi] if np.isfinite(hi) else []]))


def conservative_bound(xv: np.ndarray, cv: np.ndarray, b: float, bbar: float, event: str, upper: bool) -> float:
    """Cheapest listed-instrument superhedge (upper) or dearest subhedge (lower) of the event indicator.

    Variables: cash, forward weight, weights of the calls at the vertices xv[1:], forward positions
    (Du1, Du2, Dd1, Dd2) opened at the first upper touch (lower not yet / already touched) and the first lower
    touch (upper not yet / already touched). The payoff of each path class must dominate (upper) or be dominated
    by (lower) the event indicator on the class's support.
    """
    K = xv[1:]
    nk = len(K)
    nv = 2 + nk + 4
    big = np.inf
    # class: (support lo, hi, index of dynamic positions in the payoff)
    spec = [(b, bbar, ()), (b, big, (2 + nk,)), (0.0, bbar, (4 + nk,)), (0.0, big, (2 + nk, 5 + nk)), (0.0, big, (4 + nk, 3 + nk))]
    sig = {2 + nk: bbar, 3 + nk: bbar, 4 + nk: b, 5 + nk: b}
    rows, rhs = [], []
    target = np.asarray(CLASS_WEIGHT[event], dtype=float)
    sgn = -1.0 if upper else 1.0  # upper: payoff >= t  <=>  -payoff <= -t
    for j, (lo, hi, dyn) in enumerate(spec):
        for x in _nodes(xv, b, bbar, lo, hi):
            row = np.zeros(nv)
            row[0], row[1] = 1.0, x
            row[2:2 + nk] = np.maximum(x - K, 0.0)
            for d in dyn:
                row[d] = x - sig[d]
            rows.append(sgn * row)
            rhs.append(sgn * target[j])
        if hi == big:
            slope = np.zeros(nv)
            slope[1] = 1.0
            slope[2:2 + nk] = 1.0
            slope[list(dyn)] = 1.0
            rows.append(sgn * slope)
            rhs.append(0.0)
    price = np.zeros(nv)
    price[0], price[1] = 1.0, 1.0
    price[2:2 + nk] = cv[1:]
    res = _solve(price if upper else -price, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=[(None, None)] * nv)
    if res.status != 0:
        return float("nan")
    return float(price @ res.x)


def z_star(x: np.ndarray, sol: np.ndarray) -> float:
    """Quantile location z* on which the sharp upper bound of q turns.

    Lowest atom that the optimal decomposition assigns to class Q (upper touched, lower never); when the bound is
    zero (the marginal's support ends below the upper barrier) the top of the support.
    """
    up = sol[1]
    return float(x[up > SUPPORT_TOL].min()) if (up > SUPPORT_TOL).any() else float(x[-1])


def family_selected(cons: float, g1: float, g3: float, tol: float) -> str:
    """Family attaining the conservative upper bound of q: I (one-touch), III (gambler's ruin), else II (two-barrier)."""
    if abs(cons - g1) <= tol:
        return "I"
    return "III" if abs(cons - g3) <= tol else "II"


def case_label(sharp: float, cons: float, g1: float, tol: float) -> str:
    """Case of the sharp upper bound of q: II sharp = one-touch family, III sharp = another conservative family, I sharp below."""
    if sharp < cons - tol:
        return "I"
    return "II" if abs(cons - g1) <= tol else "III"
