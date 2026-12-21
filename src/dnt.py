"""Finite-strike double no-touch (DNT) bounds of Cox and Oblój (2011b) in forward units (paper Sec. 2, 3, 6).

Notation: strikes ``k`` (ascending, forward units K/F), call prices ``c`` (C/(D F)), barriers ``b`` < 1 < ``bb``
(lower, upper). The claim pays one if the forward stays strictly between the barriers up to expiry.
"""

from typing import NamedTuple

import numpy as np
from scipy import special, stats as sst

from src import config
from src.panel import Unit


class AssumptionA(NamedTuple):
    """Clauses of Assumption (A) (Cox and Oblój 2011b, p. 589; paper Sec. 3)."""

    lower_ok: bool  # b > k_2
    between_ok: bool  # at least two listed strikes strictly between the barriers
    upper_ok: bool  # bb < k_{N-1}
    price_ok: bool  # 1 > c(k_1) > c(k_{N-1}) > 0

    @property
    def holds(self) -> bool:
        return self.lower_ok and self.between_ok and self.upper_ok and self.price_ok


class UpperTerms(NamedTuple):
    """The three terms of the minimum in (4.16) and the barrier digitals behind them."""

    t1: float  # no-continuity term D_bar(b) - D_(bb)
    h2: float  # min over listed K > b of H^II(K)
    h3: float  # min over listed K < bb (and K = 0) of H^III(K)
    d_lower: float  # largest digital value at the lower barrier
    d_upper: float  # smallest digital value at the upper barrier

    @property
    def value(self) -> float:
        return min(self.t1, self.h2, self.h3)


def unit_curve(u: Unit) -> tuple[np.ndarray, np.ndarray]:
    """Call curve of a unit in forward units: k = K/F, c = C/(D F), strikes ascending and unique."""
    order = np.argsort(u.call_k)
    k = np.asarray(u.call_k, dtype=float)[order] / u.F
    c = np.asarray(u.call_px, dtype=float)[order] / (u.D * u.F)
    keep = np.concatenate([[True], np.diff(k) > 0])
    return k[keep], c[keep]


def check_assumption_a(k: np.ndarray, c: np.ndarray, b: float, bb: float) -> AssumptionA:
    """Evaluate the four clauses of Assumption (A) on a chain with at least four listed strikes."""
    n = len(k)
    if n < 4:
        return AssumptionA(False, False, False, False)
    between = int(np.sum((k > b) & (k < bb)))
    return AssumptionA(b > k[1], between >= 2, bb < k[n - 2], bool(1 > c[0] > c[n - 2] > 0))


def failure_clauses(a: AssumptionA) -> tuple[bool, bool, bool, bool]:
    """Failure flags (lower barrier near chain end, upper near chain end, too few between, price clause)."""
    return (not a.lower_ok, not a.upper_ok, not a.between_ok, not a.price_ok)


def barrier_is_listed(k: np.ndarray, x: float, tol: float = config.DNT_COINCIDE_TOL) -> bool:
    """True when the barrier x coincides with a listed strike."""
    return bool(np.min(np.abs(k - x)) <= tol)


def _bracket(k: np.ndarray, x: float) -> int:
    """Index i with k[i] < x < k[i+1]."""
    return int(np.searchsorted(k, x) - 1)


def convex_extension(k: np.ndarray, c: np.ndarray, x: float) -> tuple[float, float]:
    """Smallest and largest convex-consistent call value at an unlisted point (Cox and Oblój 2011b, (4.12)-(4.15)).

    The smallest convex extension is the maximum of the extensions of the two adjacent chords (the chord through
    the two strikes below x and the chord through the two strikes above x); the largest is the chord through the
    two neighbouring strikes. Missing neighbours are skipped.
    """
    i = _bracket(k, x)
    lines = []
    if i >= 1:
        lines.append(c[i] + (c[i] - c[i - 1]) / (k[i] - k[i - 1]) * (x - k[i]))
    if i + 2 < len(k):
        lines.append(c[i + 1] + (c[i + 2] - c[i + 1]) / (k[i + 2] - k[i + 1]) * (x - k[i + 1]))
    chord = c[i] + (c[i + 1] - c[i]) / (k[i + 1] - k[i]) * (x - k[i])
    return float(max(lines)) if lines else float(chord), float(chord)


def barrier_digitals(k: np.ndarray, c: np.ndarray, b: float, bb: float) -> tuple[float, float, float, float]:
    """Conservative-end barrier quantities (Cox and Oblój 2011b, (4.12)-(4.15), conservative-end convention).

    Returns (D_bar(b), D_(bb), C_(b), C_(bb)): the largest digital value mu((b, inf)) at the lower barrier, the
    smallest digital mu([bb, inf)) at the upper barrier, and the smallest convex-extension call values at both.
    Both extremes use the smallest convex extension: the digital is the chord slope to the adjacent listed strike.
    """
    cb, _ = convex_extension(k, c, b)
    cbb, _ = convex_extension(k, c, bb)
    i, j = _bracket(k, b), _bracket(k, bb)
    d_lower = (c[i] - cb) / (b - k[i])
    d_upper = (cbb - c[j + 1]) / (k[j + 1] - bb)
    return float(d_lower), float(d_upper), cb, cbb


def upper_terms(k: np.ndarray, c: np.ndarray, b: float, bb: float) -> UpperTerms:
    """Terms of the DNT upper bound (Cox and Oblój 2011b, Thm. 4.8, eq. (4.16)); needs (A) and unlisted barriers.

    T1 = D_bar(b) - D_(bb) superhedges with the static digitals. The dynamic families add a forward entered at one
    barrier. H^II(K), K > b: calls 1/(K-b) at K, forward sold at the lower barrier,
    ``D_bar(b) + (c(K) - C_(b) + 1 - b)/(K - b)``. H^III(K), K < bb: puts 1/(bb-K) at K, forward bought at the upper
    barrier, ``(c(K) - C_(bb) + bb - 1)/(bb - K) - D_(bb)``; K = 0 (c = 1) is admitted as in the one-touch case.
    """
    d_lower, d_upper, cb, cbb = barrier_digitals(k, c, b, bb)
    t1 = d_lower - d_upper
    up = k > b
    h2 = float(np.min(d_lower + (c[up] - cb + 1.0 - b) / (k[up] - b))) if up.any() else np.inf
    ks = np.concatenate([[0.0], k[k < bb]])
    cs = np.concatenate([[1.0], c[k < bb]])
    h3 = float(np.min((cs - cbb + bb - 1.0) / (bb - ks) - d_upper))
    return UpperTerms(float(t1), h2, h3, d_lower, d_upper)


def upper_bound(k: np.ndarray, c: np.ndarray, b: float, bb: float) -> float:
    """Closed-form DNT upper bound (4.16) in forward units."""
    return upper_terms(k, c, b, bb).value


def one_touch_up_cost(k: np.ndarray, c: np.ndarray, bb: float, option_cost: float = 0.0) -> float:
    """Cheapest one-touch (upper barrier) superhedge min_{k_i<bb} (c_i + h)/(bb - k_i), with k_0 = 0 costing 1/bb."""
    below = k < bb
    cost = (c[below] + option_cost) / (bb - k[below])
    return float(min(1.0, 1.0 / bb, cost.min() if cost.size else np.inf))


def one_touch_down_cost(k: np.ndarray, c: np.ndarray, b: float, option_cost: float = 0.0) -> float:
    """Cheapest one-touch (lower barrier) superhedge min_{k_i>b} (p_i + h)/(k_i - b) with puts from parity; at most 1."""
    above = k > b
    puts = c[above] - 1.0 + k[above]
    cost = (puts + option_cost) / (k[above] - b)
    return float(min(1.0, cost.min() if cost.size else np.inf))


def lower_bound(k: np.ndarray, c: np.ndarray, b: float, bb: float, option_cost: float = 0.0) -> float:
    """DNT lower bound: one minus the two one-touch superhedges, floored at zero (cf. Cox and Oblój 2011b, (4.10)).

    The no-touch event contains the complement of the union of the two touch events, so the sum of the cheapest
    dominating one-touch portfolios gives a tradable subhedge; ``option_cost`` is the per-contract cost h (forward
    units) charged on every listed option leg.
    """
    return max(0.0, 1.0 - one_touch_up_cost(k, c, bb, option_cost) - one_touch_down_cost(k, c, b, option_cost))


def black_dnt_price(sigma: float, tau: float, b: float, bb: float, n_images: int = 12) -> float:
    """Flat-volatility Black-Scholes DNT probability for a driftless forward started at one (image series).

    The log-forward is Brownian with drift -sigma^2/2 and volatility sigma. The density killed at the barriers is the
    reflection series of Gaussians; against the Girsanov weight exp(-x/2 - sigma^2 tau/8) each image integrates in
    closed form over (ln b, ln bb).
    """
    s = sigma * np.sqrt(tau)
    lo, hi = np.log(b), np.log(bb)
    w = hi - lo
    n = np.arange(-n_images, n_images + 1)
    alpha = -0.5

    def image(m: np.ndarray) -> np.ndarray:
        shift = alpha * s * s
        return np.exp(alpha * m + 0.5 * (alpha * s) ** 2) * (
            special.ndtr((hi - m - shift) / s) - special.ndtr((lo - m - shift) / s))

    total = np.sum(image(2 * n * w) - image(2 * hi - 2 * n * w))
    return float(np.exp(-sigma**2 * tau / 8.0) * total)


def black_call_curve(k: np.ndarray, sigma: float, tau: float) -> np.ndarray:
    """Flat-volatility Black call prices in forward units for forward 1."""
    s = sigma * np.sqrt(tau)
    d1 = (-np.log(k) + 0.5 * s * s) / s
    return sst.norm.cdf(d1) - k * sst.norm.cdf(d1 - s)
