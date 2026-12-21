"""Uncertain-volatility one-touch bound with option constraints: PDE inner problem and Lagrangian dual (paper S12.2).

Model: dX = sigma_t X dW, sigma_t in [sigma_low, sigma_high], X the forward-normalised price (X_0 = 1), one-touch
paid at T when the barrier b is reached, monitored at the time steps. Listed options at T are constrained to boxes
(two inequalities each). The upper bound is the Lagrangian dual (Avellaneda-Paras 1996; Pfeiffer-Tan-Zhou 2021,
Ex. 2.5):  D(mu) = u_mu(0, 1) + sum_j max(mu_j hi_j, mu_j lo_j),
u_mu = sup_sigma E[1_touch - sum_j mu_j g_j(X_T)], convex in mu with subgradient -E*[g_j(X_T)] + (hi_j or lo_j).

Inner problem: implicit finite differences on a log-price grid with martingale-preserving up/down rates
(positive coefficients, hence monotone), policy iteration (Howard) at every time step. The barrier is checked at the
time steps only: after each step the nodes at or above the first grid point at or above ln b are absorbed with value
1 plus the post-touch problem w = sup E[-sum_j mu_j g_j(X_T)], solved on the whole grid. The optimal discrete policies
give the exact subgradient by forward (adjoint) sweeps.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import linprog

from src import config, hedge

POLICY_ITER_MAX = 200  # cap of Howard iterations per time step (numerical safeguard)
TIE_TOL = 1e-8  # |L v| below this keeps the previous control (avoids cycling on rounding noise; L v is O(rate * value difference))
BUNDLE_TOL = 1e-6  # stop when the model decrease at the stability center is below tol (1 + |f|) (not specified in the paper)
BUNDLE_MAX_ITER = 400  # oracle-call cap of the multiplier optimisation (not specified in the paper)
BUNDLE_RADIUS = 5.0  # initial trust-region half-width of the multipliers (not specified in the paper)
BUNDLE_RADIUS_MIN = 1e-4  # smallest trust-region half-width (not specified in the paper)
BUNDLE_RADIUS_MAX = 2000.0  # largest trust-region half-width (not specified in the paper)
BUNDLE_SERIOUS = 0.1  # fraction of the model decrease required for a serious step (Kiwiel 1990)
BUNDLE_MAX_CUTS = 400  # cuts kept in the bundle (not specified in the paper)


@dataclass


class Grid:
    """Log-price grid y_i = (i - i0) step, barrier node ib (first node at or above ln b)."""

    y: np.ndarray
    step: float
    i0: int
    ib: int

    @property
    def x(self) -> np.ndarray:
        return np.exp(self.y)


def make_grid(ln_b: float, step: float = config.UV_GRID_STEP, ln_max: float = config.UV_LNX_MAX) -> Grid:
    """Grid on [-ln_max, ln_max] containing x = 1; the barrier node is the first grid point at or above ln b."""
    m = int(round(ln_max / step))
    y = step * np.arange(-m, m + 1)
    ib = int(np.argmax(y >= ln_b - 1e-12))
    return Grid(y=y, step=step, i0=m, ib=ib)


def barrier_offset(grid: Grid, ln_b: float) -> float:
    """Distance of the barrier node above ln b."""
    return float(grid.y[grid.ib] - ln_b)


def corrected_step(ln_b: float, offset: float = 0.0012, step0: float = config.UV_GRID_STEP) -> float:
    """Grid step placing a node ``offset`` above ln b, nearest to ``step0`` (paper S12.2: 0.00508 for b = 1.10)."""
    k = max(int(round((ln_b + offset) / step0)), 1)
    return (ln_b + offset) / k


def rates(step: float) -> tuple[float, float]:
    """Up/down jump rates per unit of sigma^2 that keep exp(y) a martingale and the log variance equal to sigma^2."""
    e, ei = np.exp(step), np.exp(-step)
    return float((1 - ei) / (e - ei) / step**2), float((e - 1) / (e - ei) / step**2)


@njit(cache=True)


def _thomas(lo, di, up, rhs, out, cp, dp):
    """Tridiagonal solve (diagonally dominant, no pivoting)."""
    n = rhs.shape[0]
    cp[0] = up[0] / di[0]
    dp[0] = rhs[0] / di[0]
    for i in range(1, n):
        den = di[i] - lo[i] * cp[i - 1]
        cp[i] = up[i] / den
        dp[i] = (rhs[i] - lo[i] * dp[i - 1]) / den
    out[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        out[i] = dp[i] - cp[i] * out[i + 1]


@njit(cache=True)


def _system(pol, s2lo, s2hi, ru, rd, h, lo, di, up):
    """Tridiagonal matrix I - h sigma^2 L with frozen end nodes (control pol[i] = 1 -> sigma_high)."""
    n = pol.shape[0]
    for i in range(n):
        if i == 0 or i == n - 1:
            lo[i] = 0.0
            di[i] = 1.0
            up[i] = 0.0
        else:
            s2 = s2hi if pol[i] == 1 else s2lo
            lo[i] = -h * s2 * rd
            up[i] = -h * s2 * ru
            di[i] = 1.0 + h * s2 * (ru + rd)


@njit(cache=True)


def _policy(v, pol, ru, rd):
    """Update the control from the sign of L v (sigma_high where L v > 0); returns True when it changed."""
    changed = False
    for i in range(1, v.shape[0] - 1):
        lv = ru * (v[i + 1] - v[i]) + rd * (v[i - 1] - v[i])
        new = pol[i]
        if lv > TIE_TOL:
            new = 1
        elif lv < -TIE_TOL:
            new = 0
        if new != pol[i]:
            pol[i] = new
            changed = True
    return changed


@njit(cache=True)


def _step_solve(v_next, pol, s2lo, s2hi, ru, rd, h, lo, di, up, out, cp, dp):
    """One implicit step v = v_next + h sup_sigma sigma^2 L v by policy iteration (control updated in ``pol``)."""
    _policy(v_next, pol, ru, rd)
    for _ in range(POLICY_ITER_MAX):
        _system(pol, s2lo, s2hi, ru, rd, h, lo, di, up)
        _thomas(lo, di, up, v_next, out, cp, dp)
        if not _policy(out, pol, ru, rd):
            break


@njit(cache=True)


def _solve_transposed(pol, s2lo, s2hi, ru, rd, h, rhs, out, lo, di, up, tlo, tup, cp, dp):
    """Solve M' x = rhs for the step matrix M of the control ``pol``."""
    n = pol.shape[0]
    _system(pol, s2lo, s2hi, ru, rd, h, lo, di, up)
    tlo[0] = 0.0
    tup[n - 1] = 0.0
    for i in range(1, n):
        tlo[i] = up[i - 1]
    for i in range(n - 1):
        tup[i] = lo[i + 1]
    _thomas(tlo, di, tup, rhs, out, cp, dp)


@njit(cache=True)


def _inner(psi, n, i0, ib, ru, rd, s2lo, s2hi, h, nsteps):
    """Value u(0, x=1), distribution of X_T and touch probability under the optimal control."""
    lo, di, up = np.empty(n), np.empty(n), np.empty(n)
    tlo, tup, cp, dp = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    pol_w = np.ones((nsteps, n), dtype=np.int8)
    pol_u = np.ones((nsteps, n), dtype=np.int8)
    wall = np.empty((nsteps + 1, n))
    wall[nsteps] = -psi
    for k in range(nsteps - 1, -1, -1):
        _step_solve(wall[k + 1], pol_w[k], s2lo, s2hi, ru, rd, h, lo, di, up, wall[k], cp, dp)
    u = -psi.copy()
    u[ib:] += 1.0
    un = np.empty(n)
    for k in range(nsteps - 1, -1, -1):
        _step_solve(u, pol_u[k], s2lo, s2hi, ru, rd, h, lo, di, up, un, cp, dp)
        u[:] = un
        u[ib:] = 1.0 + wall[k][ib:]
    u0 = u[i0]
    r = np.zeros(n)
    r[i0] = 1.0
    q = np.empty(n)
    y = np.zeros(n)
    yn = np.empty(n)
    ptouch = 0.0
    for k in range(1, nsteps + 1):
        _solve_transposed(pol_u[k - 1], s2lo, s2hi, ru, rd, h, r, q, lo, di, up, tlo, tup, cp, dp)
        r[:] = q
        r[ib:] = 0.0
        for i in range(ib, n):
            y[i] += q[i]
            ptouch += q[i]
        if k < nsteps:
            _solve_transposed(pol_w[k], s2lo, s2hi, ru, rd, h, y, yn, lo, di, up, tlo, tup, cp, dp)
            y[:] = yn
    return u0, r + y, ptouch


def inner_problem(psi: np.ndarray, grid: Grid, sig_lo: float, sig_hi: float, T: float, h: float
                  ) -> tuple[float, np.ndarray, float]:
    """Solve u = sup E[1_touch - psi(X_T)] on ``grid`` with time step ~h (N = round(T/h) steps of size T/N).

    Returns (u(0, 1), distribution of X_T over the grid nodes under the optimal control, touch probability under it).
    The value equals ptouch - dist . psi.
    """
    nsteps = max(int(round(T / h)), 1)
    ru, rd = rates(grid.step)
    return _inner(np.ascontiguousarray(psi, dtype=float), len(grid.y), grid.i0, grid.ib, ru, rd, sig_lo**2, sig_hi**2,
                  T / nsteps, nsteps)


@dataclass


class Problem:
    """Dual problem of one cell: option payoffs on the grid, price boxes (forward units) and the volatility band."""

    grid: Grid
    payoff: np.ndarray  # (n_options, n_nodes) option payoffs g_j(x_i)
    lo: np.ndarray  # lower box ends
    hi: np.ndarray  # upper box ends
    sig_lo: float
    sig_hi: float
    T: float  # years to expiry
    h: float  # time step in years


@dataclass


class DualResult:
    """Outcome of the multiplier optimisation."""

    value: float  # best dual value (upper bound of the discrete problem)
    x: np.ndarray  # multipliers (mu_plus, mu_minus)
    feasible: bool  # False when a dual point below zero certifies that the band cannot fit the boxes
    converged: bool
    n_oracle: int
    ptouch: float  # touch probability under the control of the best point (not a bound)


def option_payoffs(k: np.ndarray, is_call: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Call (x - k)^+ and put (k - x)^+ payoffs of every option on the grid nodes."""
    kk = k[:, None]
    return np.where(is_call[:, None], np.maximum(x[None, :] - kk, 0.0), np.maximum(kk - x[None, :], 0.0))


def dual_oracle(xx: np.ndarray, prob: Problem) -> tuple[float, np.ndarray, float]:
    """Dual value and a subgradient at (mu_plus, mu_minus) >= 0: two inequalities per option (paper S12.2).

    f = u_mu + hi . mu_plus - lo . mu_minus with mu = mu_plus - mu_minus; the inner control problem is solved by
    ``inner_problem``; the subgradient uses the distribution of X_T under its optimal control.
    """
    d = len(prob.lo)
    mu = xx[:d] - xx[d:]
    u0, dist, pt = inner_problem(mu @ prob.payoff, prob.grid, prob.sig_lo, prob.sig_hi, prob.T, prob.h)
    eg = prob.payoff @ dist
    f = u0 + prob.hi @ xx[:d] - prob.lo @ xx[d:]
    return float(f), np.concatenate([prob.hi - eg, eg - prob.lo]), pt


def _cut_step(xc: np.ndarray, radius: float, G: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """min r s.t. r >= c_k + G_k . y (cuts), max(0, xc - radius) <= y <= xc + radius, by HiGHS.

    Returns (y, r, cut multipliers).
    """
    m, n = G.shape
    cost = np.r_[np.zeros(n), 1.0]
    A = np.hstack([G, -np.ones((m, 1))])
    bounds = [(max(0.0, v - radius), v + radius) for v in xc] + [(None, None)]
    res = linprog(cost, A_ub=A, b_ub=-c, bounds=bounds, method="highs")
    return res.x[:n], float(res.x[n]), np.maximum(-res.ineqlin.marginals, 0.0)


def cutting_plane(prob: Problem, x0: np.ndarray, tol: float = BUNDLE_TOL, max_iter: int = BUNDLE_MAX_ITER,
                  radius: float = BUNDLE_RADIUS, stop_below: float | None = 0.0) -> DualResult:
    """Trust-region cutting-plane (bundle) method for min_{x >= 0} f(x) = dual value, LP master by HiGHS.

    The model is the maximum of the subgradient cuts, minimised over a box around the stability center. A serious
    step needs BUNDLE_SERIOUS of the model decrease (Kiwiel 1990); the box doubles after a serious step that reaches
    its border and halves after a null step. The search stops with ``feasible`` False at a point whose dual value is
    below ``stop_below``: weak duality gives dual >= primal >= 0 when the boxes admit a model.
    """
    xc = x0.copy()
    fc, gc, pt = dual_oracle(xc, prob)
    X, F, G = [xc.copy()], [fc], [gc]
    n_or = 1
    for _ in range(max_iter):
        if stop_below is not None and fc < stop_below:
            return DualResult(fc, xc, False, True, n_or, pt)
        Ga = np.array(G)
        y, r, alpha = _cut_step(xc, radius, Ga, np.array(F) - np.einsum("kj,kj->k", Ga, np.array(X)))
        decrease = fc - r
        if decrease <= tol * (1.0 + abs(fc)):
            if radius >= BUNDLE_RADIUS_MAX or np.abs(y - xc).max() < 0.99 * radius:
                return DualResult(fc, xc, True, True, n_or, pt)
            radius *= 2.0
            continue
        fy, gy, pty = dual_oracle(y, prob)
        n_or += 1
        X.append(y), F.append(fy), G.append(gy)
        if fc - fy >= BUNDLE_SERIOUS * decrease:
            if np.abs(y - xc).max() >= 0.99 * radius:
                radius = min(radius * 2.0, BUNDLE_RADIUS_MAX)
            xc, fc, pt = y, fy, pty
        else:
            radius = max(radius / 2.0, BUNDLE_RADIUS_MIN)
        if len(X) > BUNDLE_MAX_CUTS:
            keep = np.unique(np.r_[np.argsort(-np.r_[alpha, 1.0])[:BUNDLE_MAX_CUTS // 2], len(X) - 1])
            X, F, G = [X[i] for i in keep], [F[i] for i in keep], [G[i] for i in keep]
    return DualResult(fc, xc, True, False, n_or, pt)
