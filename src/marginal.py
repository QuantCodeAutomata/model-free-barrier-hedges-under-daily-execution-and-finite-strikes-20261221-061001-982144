"""Implied terminal marginals of a listed call curve in forward units (paper Sec. 6, double-barrier experiments).

The call curve c(k) = E[(X - k)^+] (X = S_T/F_hat, E X = 1) is built from the traded calls: it is convexified
(greatest convex minorant through the anchor c(0) = 1 and the listed points, floored at the intrinsic value,
non-increasing) and the wing beyond the last listed strike is the last chord extended to the axis.

* ``atomic_marginal``: second derivative of the convexified curve = atoms at the slope changes (atom at 0 when the
  first chord is flatter than -1, atom at the axis crossing of the wing).
* ``density_marginal``: piecewise-constant positive density between listed strikes whose call function matches
  the listed prices (bounded least squares on segment masses; a square linear system when the solution is positive).
"""

import numpy as np
from scipy.optimize import lsq_linear

DENSITY_FLOOR = 1e-12  # minimum segment mass of the positive density (not specified in the paper)
SPLIT_SEGMENTS = 2  # equal sub-segments per interval between consecutive vertices (extra freedom for positivity; not specified in the paper)
TAIL_SEGMENTS = 3  # equal-width segments of the density between the top vertex and twice the wing-end distance (not specified in the paper)


def convexify(k: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (k_v, c_v) of the convexified call curve, starting at (0, 1) and ending at the last vertex.

    Prices are floored at the intrinsic value max(1 - k, 0); the lower convex hull is taken over the anchor and
    the listed points; trailing vertices reached with a non-negative slope are dropped (the curve must decrease).
    """
    order = np.argsort(k)
    kk = np.asarray(k, dtype=float)[order]
    cc = np.asarray(c, dtype=float)[order]
    m = (kk > 0) & (cc > 0)
    kk, cc = kk[m], np.maximum(cc[m], 1.0 - kk[m])
    xs, ys = [0.0], [1.0]
    for x, y in zip(kk, cc):
        while len(xs) >= 2 and (ys[-1] - ys[-2]) * (x - xs[-1]) >= (y - ys[-1]) * (xs[-1] - xs[-2]):
            xs.pop()
            ys.pop()
        xs.append(float(x))
        ys.append(float(y))
    while len(xs) > 2 and ys[-1] >= ys[-2]:
        xs.pop()
        ys.pop()
    return np.array(xs), np.array(ys)


def curve_value(xv: np.ndarray, cv: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Convexified call curve at strikes ``k`` (linear between vertices, last chord extended to the axis)."""
    s_last = (cv[-1] - cv[-2]) / (xv[-1] - xv[-2])
    z = xv[-1] - cv[-1] / s_last
    k = np.asarray(k, dtype=float)
    inner = np.interp(k, xv, cv)
    wing = np.where(k < z, cv[-1] + s_last * (k - xv[-1]), 0.0)
    return np.where(k <= xv[-1], inner, wing)


def atomic_marginal(k: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Atoms (locations x, masses m) of the marginal implied by the convexified curve; sum m = 1, sum m x = 1."""
    xv, cv = convexify(k, c)
    slope = np.diff(cv) / np.diff(xv)
    z = xv[-1] - cv[-1] / slope[-1]
    jumps = np.diff(np.concatenate([[-1.0], slope, [slope[-1], 0.0]]))
    x = np.concatenate([xv, [z]])
    keep = jumps > 1e-15
    return x[keep], jumps[keep]


def wing_end(k: np.ndarray, c: np.ndarray) -> float:
    """Axis crossing of the last chord (largest atom location of the atomic marginal)."""
    xv, cv = convexify(k, c)
    return float(xv[-1] - cv[-1] * (xv[-1] - xv[-2]) / (cv[-1] - cv[-2]))


def call_of_atoms(x: np.ndarray, m: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Call prices E[(X - k)^+] of an atomic marginal at strikes ``k``."""
    return (m[None, :] * np.maximum(x[None, :] - np.asarray(k, dtype=float)[:, None], 0.0)).sum(axis=1)


def density_marginal(k: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Piecewise-constant positive density matching the convexified prices at the listed strikes.

    Segments: [0, k_1], ..., [k_{n-1}, k_n] and TAIL_SEGMENTS equal pieces from k_n to the wing end of the atomic
    marginal. Segment masses g_j >= DENSITY_FLOOR solve  sum_j g_j (mid_j - k_i)^+ = c(k_i),  sum g = 1,
    sum g mid = 1  (uniform mass inside a segment). Returns (edges, masses, distortion) with distortion the
    largest absolute price error at the listed strikes against the convexified curve.
    """
    xv, cv = convexify(k, c)
    knots = xv
    z = wing_end(k, c)
    inner = [np.linspace(lo, hi, SPLIT_SEGMENTS + 1)[:-1] for lo, hi in zip(knots[:-1], knots[1:])]
    edges = np.concatenate([*inner, np.linspace(knots[-1], knots[-1] + 2.0 * (z - knots[-1]), TAIL_SEGMENTS + 1)])
    mid = 0.5 * (edges[:-1] + edges[1:])
    strikes = knots[1:]
    target = curve_value(xv, cv, strikes)
    A = np.vstack([np.maximum(mid[None, :] - strikes[:, None], 0.0) * (edges[None, :-1] >= strikes[:, None] - 1e-15),
                   np.ones_like(mid), mid])
    y = np.concatenate([target, [1.0, 1.0]])
    sol = lsq_linear(A, y, bounds=(DENSITY_FLOOR, np.inf), method="bvls", tol=1e-15, max_iter=1000)
    g = sol.x
    dist = float(np.abs(A[: len(strikes)] @ g - target).max()) if len(strikes) else 0.0
    return edges, g, dist


def density_atoms(edges: np.ndarray, g: np.ndarray, breaks: tuple[float, ...], bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Centroid atoms of a piecewise-uniform marginal, each segment split at ``breaks`` and into ``bins`` pieces."""
    pts = np.unique(np.concatenate([edges, [b for b in breaks if edges[0] < b < edges[-1]]]))
    seg = np.clip(np.searchsorted(edges, 0.5 * (pts[:-1] + pts[1:])) - 1, 0, len(g) - 1)
    xs, ms = [], []
    for lo, hi, j in zip(pts[:-1], pts[1:], seg):
        cut = np.linspace(lo, hi, bins + 1)
        xs.append(0.5 * (cut[:-1] + cut[1:]))
        ms.append(np.full(bins, g[j] * (hi - lo) / (edges[j + 1] - edges[j]) / bins))
    return np.concatenate(xs), np.concatenate(ms)


def unit_curve(call_k: np.ndarray, call_px: np.ndarray, F: float, D: float) -> tuple[np.ndarray, np.ndarray]:
    """Listed calls in forward units: k = K/F_hat, c = C/(D_hat F_hat)."""
    return np.asarray(call_k, dtype=float) / F, np.asarray(call_px, dtype=float) / (D * F)


def curve_distortion(k: np.ndarray, c: np.ndarray) -> float:
    """Largest absolute move of a listed price caused by convexification (0 for an arbitrage-free chain)."""
    xv, cv = convexify(k, c)
    k = np.asarray(k, dtype=float)
    m = k > 0
    return float(np.abs(curve_value(xv, cv, k[m]) - np.asarray(c, dtype=float)[m]).max())
