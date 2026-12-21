"""Simulated daily panels from GBM and Merton jump diffusion, and the one-touch hedge run on them (paper Sec. 5.3, E3).

Daily closes are simulated exactly on the unit's own window dates; within-day extremes come from the Brownian bridge
in closed form (Glasserman 2003, Sec. 6.4): for a bridge between log closes x0 -> x1 over dt with volatility sigma,
P(max >= m) = exp(-2 (m - x0)(m - x1) / (sigma^2 dt)) for m >= max(x0, x1), inverted by one uniform draw. For the
jump model the bridge is applied on the diffusion segments between the (exact, Poisson) jump times.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm, poisson

from src import config

POISSON_TERMS = 40  # terms of the Merton series (Merton 1976); the Poisson tail beyond is below 1e-15 for lambda*tau <= 3


@dataclass
class Draws:
    """Base random numbers of one block of replicates (shared by every model and statistic: common random numbers)."""

    z: np.ndarray  # standard normals of the daily diffusion increments, (R, n)
    u_max: np.ndarray  # uniforms in (0, 1] for the bridge maxima, (R, n)
    u_min: np.ndarray  # uniforms in (0, 1] for the bridge minima, (R, n)
    jump_rng: np.random.Generator  # generator of the jump counts, times and sizes (independent of the base draws)


def make_draws(seed: int, unit_id: int, block: int, n_rep: int, n_steps: int) -> Draws:
    """Draws determined by (seed, unit_id, block): identical across calls and across models."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, unit_id, block]))
    z = rng.standard_normal((n_rep, n_steps))
    u1 = 1.0 - rng.random((n_rep, n_steps))
    u2 = 1.0 - rng.random((n_rep, n_steps))
    return Draws(z, u1, u2, np.random.default_rng(np.random.SeedSequence([seed, unit_id, block, 1])))


def bridge_extreme(dx: np.ndarray, var: np.ndarray, u: np.ndarray, upper: bool) -> np.ndarray:
    """Max (``upper``) or min of a Brownian bridge relative to its start, by inversion of the closed-form law.

    ``dx`` is the bridge increment x1 - x0, ``var`` = sigma^2 dt the diffusion variance of the segment and ``u`` a
    uniform in (0, 1]. Max: M = (dx + sqrt(dx^2 - 2 var ln u)) / 2; min: m = (dx - sqrt(dx^2 - 2 var ln u)) / 2.
    """
    root = np.sqrt(dx * dx - 2.0 * var * np.log(u))
    return 0.5 * (dx + root) if upper else 0.5 * (dx - root)


def merton_kappa() -> float:
    """Mean relative jump E[exp(J) - 1] of the Merton model."""
    return float(np.exp(config.MERTON_MEAN_JUMP + 0.5 * config.MERTON_JUMP_VOL**2) - 1.0)


def _jump_days(rel_close: np.ndarray, rel_max: np.ndarray, rel_min: np.ndarray, rows: np.ndarray, cols: np.ndarray,
               counts: np.ndarray, dts: np.ndarray, drift: float, sigma: float, rng: np.random.Generator) -> None:
    """Overwrite the day increment and extremes of days with at least one jump (in place, relative to the day start)."""
    k, m = len(rows), int(counts.max())
    pad = np.arange(m)[None, :] >= counts[:, None]
    t = np.sort(np.where(pad, 1.0, rng.random((k, m))), axis=1)
    t = np.concatenate([np.zeros((k, 1)), t, np.ones((k, 1))], axis=1)
    seg = np.diff(t, axis=1) * dts[cols][:, None]
    jumps = rng.normal(config.MERTON_MEAN_JUMP, config.MERTON_JUMP_VOL, (k, m))
    jumps = np.concatenate([np.where(pad, 0.0, jumps), np.zeros((k, 1))], axis=1)
    dxs = drift * seg + sigma * np.sqrt(seg) * rng.standard_normal(seg.shape)
    end = np.cumsum(dxs + jumps, axis=1) - jumps
    start = end - dxs
    u = 1.0 - rng.random(seg.shape)
    var = sigma**2 * seg
    rel_max[rows, cols] = (start + bridge_extreme(dxs, var, u, True)).max(axis=1)
    u = 1.0 - rng.random(seg.shape)
    rel_min[rows, cols] = (start + bridge_extreme(dxs, var, u, False)).min(axis=1)
    rel_close[rows, cols] = end[:, -1]


def simulate_paths(spot0: float, carry: float, sigma: float, dts: np.ndarray, draws: Draws,
                   jumps: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Daily closes, highs and lows (R, n) of GBM (or Merton when ``jumps``) with E[S_t] = S0 exp(carry t).

    ``sigma`` is the diffusion volatility (annualised, calendar years); ``dts`` the year fractions of the daily steps.
    GBM: log drift nu = carry - sigma^2/2 (paper Sec. 5.3). Merton: nu = carry - sigma^2/2 - lambda*kappa so that the
    forward is unchanged; jump counts are Poisson(lambda dt) per day with uniform jump times.
    """
    n_rep, n = draws.z.shape
    lam = config.MERTON_INTENSITY if jumps else 0.0
    drift = carry - 0.5 * sigma**2 - lam * merton_kappa()
    rel_close = drift * dts[None, :] + sigma * np.sqrt(dts)[None, :] * draws.z
    var = sigma**2 * dts[None, :]
    rel_max = bridge_extreme(rel_close, var, draws.u_max, True)
    rel_min = bridge_extreme(rel_close, var, draws.u_min, False)
    if jumps:
        counts = draws.jump_rng.poisson(lam * dts[None, :], size=(n_rep, n))
        rows, cols = np.nonzero(counts)
        if len(rows):
            _jump_days(rel_close, rel_max, rel_min, rows, cols, counts[rows, cols], dts, drift, sigma, draws.jump_rng)
    log_close = np.log(spot0) + np.cumsum(rel_close, axis=1)
    log_start = log_close - rel_close
    return np.exp(log_close), np.exp(log_start + rel_max), np.exp(log_start + rel_min)


def merton_forward_call(tau: float, sigma: float, strike_ratio: float = 1.0) -> float:
    """Merton (1976) call on a unit forward, undiscounted, strike K/F = ``strike_ratio`` (Poisson mixture of Black prices).

    Given n jumps, log S_T is normal with variance sigma^2 tau + n s^2 and conditional forward
    exp(-lambda kappa tau + n (m + s^2/2)); the unconditional forward is exactly 1 (the drift is compensated).
    """
    lam, m, s = config.MERTON_INTENSITY, config.MERTON_MEAN_JUMP, config.MERTON_JUMP_VOL
    n = np.arange(POISSON_TERMS)
    w = poisson.pmf(n, lam * tau)
    fwd = np.exp(-lam * merton_kappa() * tau + n * (m + 0.5 * s * s))
    tv = np.sqrt(sigma**2 * tau + n * s * s)
    d1 = (np.log(fwd / strike_ratio) + 0.5 * tv**2) / tv
    return float((w * (fwd * norm.cdf(d1) - strike_ratio * norm.cdf(d1 - tv))).sum())


def calibrate_merton_sigma(atm_iv: float, tau: float) -> float:
    """Diffusion volatility such that the Merton ATM (strike = forward) Black-implied volatility equals ``atm_iv``.

    Solves Merton price(sigma) = Black ATM price(atm_iv) = 2 Phi(atm_iv sqrt(tau)/2) - 1 by Brent's method; raises
    ValueError when even a vanishing diffusion part prices above the market (jump part alone too expensive).
    """
    target = 2.0 * norm.cdf(0.5 * atm_iv * np.sqrt(tau)) - 1.0
    f = lambda s: merton_forward_call(tau, s) - target
    lo = 1e-6
    if f(lo) > 0:
        raise ValueError("jump part alone exceeds the market ATM price")
    return float(brentq(f, lo, atm_iv, xtol=1e-10))


def merton_implied_vol(tau: float, sigma: float) -> float:
    """Black ATM implied volatility of the Merton model with diffusion volatility ``sigma``."""
    price = merton_forward_call(tau, sigma)
    return float(2.0 * norm.ppf(0.5 * (price + 1.0)) / np.sqrt(tau))


def hedge_outcomes(closes: np.ndarray, highs: np.ndarray, lows: np.ndarray, tau: np.ndarray, carry: float,
                   B: np.ndarray, K: np.ndarray, lam: np.ndarray, pi: np.ndarray, up: np.ndarray) -> dict[str, np.ndarray]:
    """Touch rule and hedge of every cell on every simulated path (paper Sec. 2, 5.3).

    Cells are (m,) arrays of barrier B, hedge strike K, lambda, premium pi (payoff units) and side ``up``; paths are
    (R, n). The touch day is the first day whose high (low) reaches B; the forward leg is executed at the touch-day
    model forward S_c exp(carry tau_s) ('forward') or at the close S_c ('spot'). Returns arrays (m, R): ``touched``,
    ``timing`` = lam max(0, B - S_c)/pi (mirror for down), ``fwd`` and ``spot`` = shortfall/pi with the leg at the
    forward / spot close.
    """
    n_rep, n = closes.shape
    upc = up[:, None, None]
    hit = np.where(upc, highs[None] >= B[:, None, None], lows[None] <= B[:, None, None])
    touched = hit.any(axis=2)
    j = hit.argmax(axis=2)
    s_c = closes[np.arange(n_rep)[None, :], j]
    s_t = closes[:, -1][None, :]
    sign = np.where(up, 1.0, -1.0)[:, None]
    Bc, Kc, lc, pc = B[:, None], K[:, None], lam[:, None], pi[:, None]
    timing = lc * np.maximum(0.0, sign * (Bc - s_c)) / pc
    payoff = np.maximum(sign * (s_t - Kc), 0.0)

    def shortfall(leg: np.ndarray) -> np.ndarray:
        value = lc * (payoff + sign * (leg - s_t))
        return np.maximum(0.0, 1.0 - value) / pc

    return {"touched": touched, "timing": timing, "fwd": shortfall(s_c * np.exp(carry * tau[j])),
            "spot": shortfall(s_c)}


CONVENTIONS = ("sim_step", "sqrt252", "density")  # annualisation of a daily standard deviation (paper S5.17)
STAT_NAMES = ("timing", "fwd", "spot")


def annualise(daily_std: float, convention: str, dt: float, n_returns: int, span_years: float) -> float:
    """Annualised volatility from a daily standard deviation.

    sim_step: per-step variance of the simulation equals the realised daily variance (daily_std / sqrt(dt));
    sqrt252: daily_std sqrt(252); density: trading days per year of the estimation window, n_returns / span_years.
    """
    if convention == "sim_step":
        return daily_std / np.sqrt(dt)
    if convention == "sqrt252":
        return daily_std * np.sqrt(252.0)
    if convention == "density":
        return daily_std * np.sqrt(n_returns / span_years)
    raise ValueError(convention)


@dataclass
class SimUnit:
    """Everything the simulation needs of one unit, with its hedge cells (barrier, strike, lambda, premium, side)."""

    unit_id: int
    spot0: float
    carry: float
    dts: np.ndarray  # year fractions of the window steps
    tau: np.ndarray  # years to expiry of each window day
    atm_iv: float
    n_steps: int
    sigma: dict[str, float]  # diffusion volatility by null name (NaN when undefined)
    B: np.ndarray
    K: np.ndarray
    lam: np.ndarray
    pi: np.ndarray
    up: np.ndarray


def realised_stats(ep) -> dict[str, np.ndarray]:
    """Realised timing, forward and spot tails of touched episodes in premium units (same definitions as the null)."""
    sign = np.where(ep["side"].to_numpy() == "up", 1.0, -1.0)
    B = (ep["b"] * ep["F"]).to_numpy()
    s_c, s_t, K, lam, pi = (ep[c].to_numpy() for c in ("S_c", "S_T", "K", "lam", "pi"))
    timing = lam * np.maximum(0.0, sign * (B - s_c)) / pi
    value = lam * (np.maximum(sign * (s_t - K), 0.0) + sign * (s_c - s_t))
    return {"timing": timing, "fwd": ep["shortfall_prem"].to_numpy(), "spot": np.maximum(0.0, 1.0 - value) / pi}


def run_unit(su: SimUnit, null: str, seed: int, block: int, n_rep: int) -> dict[str, np.ndarray] | None:
    """One null on one unit: per touched (cell, replicate) the replicate index and the three tail values.

    ``null`` is a key of ``su.sigma`` and starts with 'merton' for the jump model. Returns None when no cell touches.
    """
    sigma = su.sigma[null]
    draws = make_draws(seed, su.unit_id, block, n_rep, su.n_steps)
    c, h, lo = simulate_paths(su.spot0, su.carry, sigma, su.dts, draws, null.startswith("merton"))
    out = hedge_outcomes(c, h, lo, su.tau, su.carry, su.B, su.K, su.lam, su.pi, su.up)
    cell, rep = np.nonzero(out["touched"])
    if len(rep) == 0:
        return None
    return {"rep": rep.astype(np.int32), **{k: out[k][cell, rep].astype(np.float32) for k in STAT_NAMES}}
