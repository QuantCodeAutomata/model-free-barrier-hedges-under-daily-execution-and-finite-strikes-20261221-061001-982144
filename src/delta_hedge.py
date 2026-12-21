"""Black-Scholes daily delta hedge of the one-touch, flat-volatility and smile arms (paper Sec. 5.2, benchmark).

The hedger sells one unit of cash paid at expiry T if the spot touches the barrier. All amounts are in payoff
units at time T: a premium paid at the pricing day is carried to T at the parity discount factor (premium / D_hat),
so the Black-Scholes price of the arm is the first-passage probability P of the drifted Brownian motion
(Rubinstein-Reiner 1991, cash at expiry) and the model forward S*exp(c*tau) matches the chain's forward.
The forward position is rebalanced at every close to the one-touch delta and unwound at the touch day's synthetic
forward F_s (the forward leg of the model-free arm is executed at the same price). Forward P&L is settled at T.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtr
from scipy.stats import norm

from src import bs, config, hedge, pipeline, stats
from src.panel import Unit

MODES = ("flat", "smile")  # volatility choices of the delta arm: ATM implied vol / implied vol at the barrier strike
CACHE_DIR = Path("/tmp/qca_cache")  # intermediate per-episode arm results (outside the repository)


def first_passage(S: np.ndarray, B: float, sigma: float, tau: np.ndarray, c: float, up: bool) -> tuple[np.ndarray, np.ndarray]:
    """First-passage probability of B and its spot derivative (cash-at-expiry one-touch, undiscounted).

    Log-spot has drift nu = c - sigma^2/2; the barrier is mirrored for a lower barrier. Returns (P, dP/dS) at spot(s)
    S and remaining time(s) tau > 0 (Rubinstein-Reiner 1991; derivative uses phi(h2) exp(kappa d) = phi(h1)).
    """
    S, tau = np.asarray(S, dtype=float), np.asarray(tau, dtype=float)
    d = np.log(B / S) if up else np.log(S / B)
    mu = (c - 0.5 * sigma**2) * (1.0 if up else -1.0)
    s = sigma * np.sqrt(tau)
    h1, h2 = (-d + mu * tau) / s, (-d - mu * tau) / s
    kappa = 2.0 * mu / sigma**2
    tail = np.exp(kappa * d + log_ndtr(h2))
    p = np.minimum(ndtr(h1) + tail, 1.0)
    dp_dd = -2.0 * norm.pdf(h1) / s + kappa * tail
    return p, (-dp_dd if up else dp_dd) / S


def forward_hedge_pnl(S: np.ndarray, tau: np.ndarray, F: np.ndarray, B: float, sigma: float, c: float,
                      up: bool) -> tuple[float, float, float]:
    """Delta-hedge of one short one-touch over decision points 0..m-1: returns (premium P, forward P&L, initial delta).

    ``S``, ``tau``: spot and remaining years at the m rebalancing closes; ``F``: forward prices at those closes and
    at the closing/unwinding point (length m + 1). The forward position at close i is dP/dS * exp(-c*tau_i) units
    (delta with respect to the forward) and earns n_i * (F_{i+1} - F_i), settled at T.
    """
    p, dS = first_passage(S, B, sigma, tau, c, up)
    n = dS * np.exp(-c * tau)
    return float(p[0]), float(np.sum(n * np.diff(F))), float(n[0])


def forward_path(u: Unit) -> np.ndarray:
    """Forward prices at the pricing close and at each window close: F_hat, then the synthetic forward F_s.

    Where a day has no synthetic forward the last forward/spot ratio is carried forward (the pricing-day ratio is
    F_hat/S_0). The last window day is left as the synthetic forward; untouched episodes close at the spot (F_T = S_T).
    """
    ratio = np.where(np.isfinite(u.win_fwd), u.win_fwd / u.win_close, np.nan)
    ratio = np.concatenate([[u.F / u.spot0], ratio])
    idx = np.maximum.accumulate(np.where(np.isfinite(ratio), np.arange(len(ratio)), 0))
    path = np.concatenate([[u.spot0], u.win_close]) * ratio[idx]
    path[1:] = np.where(np.isfinite(u.win_fwd), u.win_fwd, path[1:])
    return path


def barrier_implied_vol(u: Unit, B: float, up: bool) -> tuple[float, bool]:
    """Black implied vol of the listed option nearest the barrier on the required side (paper smile benchmark).

    Upper barrier: calls with strike >= B; lower: puts with strike <= B. Falls back to the nearest listed strike
    anywhere (OTM leg) when no option beyond the barrier has a defined implied vol. Returns (vol, used_fallback).
    """
    def vol(k: float, px: float, call: bool) -> float:
        return bs.implied_vol(px / u.D, u.F, k, u.tau0, call)

    ks, px = (u.call_k, u.call_px) if up else (u.put_k, u.put_px)
    beyond = np.flatnonzero(ks >= B) if up else np.flatnonzero(ks <= B)
    for i in beyond[np.argsort(np.abs(ks[beyond] - B))]:
        v = vol(ks[i], px[i], up)
        if np.isfinite(v):
            return v, False
    cand = [(abs(k - B), k, p, True) for k, p in zip(u.call_k, u.call_px) if k >= u.F]
    cand += [(abs(k - B), k, p, False) for k, p in zip(u.put_k, u.put_px) if k < u.F]
    for _, k, p, call in sorted(cand):
        v = vol(k, p, call)
        if np.isfinite(v):
            return v, True
    return float("nan"), True


def delta_arm(units: list[Unit], ep: pd.DataFrame, mode: str = "flat") -> pd.DataFrame:
    """Delta-hedge results aligned with the rows of ``ep`` (episodes of ``hedge.build_episodes(units)``).

    Columns: sigma (diffusion vol), price (BS one-touch price, payoff units at T), pnl (forward trading P&L),
    delta0 (initial forward delta), fallback (smile arm: nearest-strike fallback used). NaN where the cell is
    through the barrier at pricing, a touched cell has no touch-day forward, or no volatility is defined.
    """
    if mode not in MODES:
        raise ValueError(mode)
    by_key = {(u.expiry, u.pricing_day): u for u in units}
    paths: dict[tuple, np.ndarray] = {}
    out = np.full((len(ep), 4), np.nan)
    fallback = np.zeros(len(ep), dtype=bool)
    cols = ep[["expiry", "pricing_day", "side", "b", "through0", "touched", "j"]].to_numpy()
    for r, (exp, pday, side, b, through, touched, j) in enumerate(cols):
        if through or (touched and not np.isfinite(ep["F_s"].iat[r])):
            continue
        u = by_key[(exp, pday)]
        up = side == "up"
        B = b * u.F
        if mode == "flat":
            sigma = u.atm_iv
        else:
            sigma, fallback[r] = barrier_implied_vol(u, B, up)
        if not (np.isfinite(sigma) and sigma > 0):
            continue
        F = paths.get((exp, pday))
        if F is None:
            F = paths[(exp, pday)] = forward_path(u)
        S = np.concatenate([[u.spot0], u.win_close])
        tau = np.concatenate([[u.tau0], u.win_tau])
        if touched:
            m = int(j) + 1
            Fv = F[: m + 1]
        else:
            m = len(u.win_close)
            Fv = np.concatenate([F[:-1], [u.spot_T]])
        price, pnl, d0 = forward_hedge_pnl(S[:m], tau[:m], Fv, B, sigma, u.carry, up)
        out[r] = sigma, price, pnl, d0
    res = pd.DataFrame(out, columns=["sigma", "price", "pnl", "delta0"], index=ep.index)
    res["fallback"] = fallback
    return res


def model_free_value(ep: pd.DataFrame) -> np.ndarray:
    """Terminal value V at T of the model-free hedge (options plus forward leg); NaN for touched cells without F_s."""
    up = (ep["side"] == "up").to_numpy()
    intrinsic = np.where(up, np.maximum(ep["S_T"] - ep["K"], 0.0), np.maximum(ep["K"] - ep["S_T"], 0.0))
    v = ep["lam"].to_numpy() * intrinsic
    touched = ep["touched"].to_numpy()
    return np.where(touched, ep["V"].to_numpy() if "V" in ep else np.nan, v)


def arm_outcome(ep: pd.DataFrame, arm: pd.DataFrame, premium: np.ndarray | str) -> pd.DataFrame:
    """P&L and shortfall of the delta arm: premium + forward P&L - payoff, with the payoff 1 if touched else 0.

    ``premium`` is 'own' (the arm's BS price), 'equal' (model-free bound min(ratio, 1)) or an array in payoff units.
    Shortfall = max(0, -P&L): the amount by which the hedger falls short (the shortfall of the model-free arm in
    hedge.py is max(0, 1 - V) on touched cells).
    """
    if isinstance(premium, str):
        premium = {"own": arm["price"].to_numpy(), "equal": ep["bound"].to_numpy()}[premium]
    pl = premium + arm["pnl"].to_numpy() - ep["touched"].to_numpy().astype(float)
    return pd.DataFrame({"premium": premium, "pnl": pl, "shortfall": np.maximum(0.0, -pl)}, index=ep.index)


def chain_arm(ticker: str, mode: str = "flat", use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(episodes, delta arm) of one chain, cached in /tmp so that several experiments reuse the same arm."""
    stamp = max(Path(__file__).stat().st_mtime, Path(hedge.__file__).stat().st_mtime)
    path = CACHE_DIR / f"delta_{mode}_{ticker}_{config.SAMPLE_START}_{config.PRICING_WINDOW_DAYS}.pkl"
    if use_cache and path.exists() and path.stat().st_mtime > stamp:
        return pickle.loads(path.read_bytes())
    units, _ = pipeline.build_ticker_panel(ticker)
    ep = hedge.build_episodes(units)
    res = (ep, delta_arm(units, ep, mode))
    path.write_bytes(pickle.dumps(res))
    return res


def load_arms(mode: str = "flat", tickers: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Episodes and delta-arm results of the requested chains (default: all twelve), built chain by chain."""
    parts = [chain_arm(t, mode) for t in (config.CHAINS if tickers is None else tickers)]
    ep = pd.concat([p[0] for p in parts], ignore_index=True)
    arm = pd.concat([p[1] for p in parts], ignore_index=True)
    return ep, arm


def valid_cells(ep: pd.DataFrame, arm: pd.DataFrame) -> np.ndarray:
    """Cells usable by both arms: not through at pricing, a defined volatility, and closed if touched."""
    closed = ~ep["touched"] | ep["shortfall"].notna()
    return (~ep["through0"] & closed & arm["price"].notna()).to_numpy()


def diff_record(a: np.ndarray, b: np.ndarray, labels: np.ndarray, n_boot: int, delta: float = config.DELTA_ES10) -> dict:
    """ES10(a) - ES10(b) with studentized 90/95% and percentile 90% paired cluster-bootstrap intervals and the verdict."""
    r = stats.es_diff_studentized(a, b, labels, n_boot=n_boot)
    return {"n": len(a), "clusters": r["n_clusters"], "es_a": stats.es(a), "es_b": stats.es(b), "diff": r["estimate"],
            "se": r["se"], "stud90_lo": r["stud_90"][0], "stud90_hi": r["stud_90"][1], "stud95_lo": r["stud_95"][0],
            "stud95_hi": r["stud_95"][1], "pct90_lo": r["pct_90"][0], "pct90_hi": r["pct_90"][1],
            "state": stats.five_state(r["stud_90"], r["stud_95"], delta)}
