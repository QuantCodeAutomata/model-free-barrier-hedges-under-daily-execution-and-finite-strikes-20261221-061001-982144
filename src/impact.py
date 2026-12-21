"""Size-dependent impact on the forward leg and execution schedules (paper S12.1).

Propagator impact G_ij = kappa exp(-rho (i - j)) (Neuman et al. 2023, eqs. (2.3)-(2.4)); schedules IMM, TWAP_K and
the one-signed optimised schedule OPT / OPT-S, solved exactly by enumerating the support sets of the KKT system.
Schedules are fractions w of the leg q = s Vbar. With c = Y sigma_D P sqrt(s) the price shift at the fill of day i is
c (L w)_i (linear) or c (L sqrt(w))_i (concave: square root of each day's trade), L_ij = exp(-rho (i - j)), j <= i,
so that executing everything at once moves the price by c under both models.
"""

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data import data_loader as dl
from src import config, hedge, pipeline
from src.panel import Unit

KKT_TOL = 1e-9  # tolerance of the sign checks of the KKT enumeration (numerical, relative to O(1) scaled problems)
SPLIT_RATIO_MIN = 1.5  # volume-weighted price / close above which a ratio is read as an unadjusted share split
BASIS_TOL = 0.08  # relative deviation of the 21-day median VWAP/close ratio that is removed as an adjustment mismatch


@dataclass
class ExecInputs:
    """Per-episode execution inputs; row = touched episode, columns = days 0 (touch) .. IMPACT_MAX_DAYS - 1."""

    chain: np.ndarray
    touch_day: np.ndarray  # datetime64[ns]
    up: np.ndarray  # True for an upper barrier (short forward leg)
    lam: np.ndarray
    K: np.ndarray
    S_T: np.ndarray
    barrier: np.ndarray  # spot barrier level B = b * F_hat
    open0: np.ndarray  # touch-day open
    close: np.ndarray  # (N, H) closes of the touch day and the following days (padded with the touch-day close)
    vwap: np.ndarray  # (N, H) volume-weighted average prices (padded with the touch-day VWAP)
    ratio: np.ndarray  # (N, H) synthetic forward / close, last available ratio carried
    n_avail: np.ndarray  # days from the touch day to expiry inclusive
    sigma: np.ndarray  # daily volatility of the twenty days before the touch (log returns)
    price: np.ndarray  # previous close P
    vbar: np.ndarray  # twenty-day average volume before the touch
    shortfall: np.ndarray  # hedge shortfall of the episode with the touch-day close fill and no impact

    def take(self, mask: np.ndarray) -> "ExecInputs":
        """Subset of the episodes."""
        return ExecInputs(**{k: v[mask] for k, v in self.__dict__.items()})

    def __len__(self) -> int:
        return len(self.chain)


def concat(parts: list[ExecInputs]) -> ExecInputs:
    """Concatenate episode inputs along the episode axis."""
    return ExecInputs(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in parts[0].__dict__})


def adjusted_vwap(ticker: str, bars: pd.DataFrame) -> pd.Series:
    """Daily VWAP on the bar index, with split and basis mismatches against the adjusted closes removed.

    The VWAP series is unadjusted while the bars are split-adjusted: a 21-day rolling median of VWAP/close further
    than BASIS_TOL from one is divided out (rounded to the nearest half for ratios from SPLIT_RATIO_MIN).
    """
    v = dl.load_stock_vwap(ticker, str(bars.index[0].date()), "2026-12-31").reindex(bars.index)
    f = (v / bars["close"]).rolling(21, center=True, min_periods=1).median()
    f = f.where(f < SPLIT_RATIO_MIN, np.round(f * 2) / 2)
    return v / f.where((f - 1).abs() > BASIS_TOL, 1.0)


def chain_inputs(ticker: str, units: list[Unit], ep: pd.DataFrame, bars: pd.DataFrame) -> ExecInputs:
    """Execution inputs of the touched episodes of one chain (rows of ``ep`` with finite synthetic forward)."""
    H, W = config.IMPACT_MAX_DAYS, config.IMPACT_VOL_WINDOW
    vwap_s = adjusted_vwap(ticker, bars)
    by_key = {(u.expiry, u.pricing_day): u for u in units}
    idx = {d: i for i, d in enumerate(bars.index)}
    close, vw = bars["close"].to_numpy(), vwap_s.to_numpy()
    logret = np.diff(np.log(close), prepend=np.nan)
    vol = bars["volume"].to_numpy(dtype=float)
    cols = {k: [] for k in ("close", "vwap", "ratio", "n_avail", "sigma", "price", "vbar", "open0")}
    for r in ep.itertuples():
        u = by_key[(r.expiry, r.pricing_day)]
        j, p = int(r.j), idx[pd.Timestamp(r.touch_day)]
        n = len(u.win_close) - j
        m = min(n, H)
        days = [idx[pd.Timestamp(d)] for d in u.win_dates[j:j + m]]
        rat = u.win_fwd[j:j + m] / u.win_close[j:j + m]
        rat = pd.Series(rat).ffill().to_numpy()
        pad = H - m
        cols["close"].append(np.r_[u.win_close[j:j + m], np.full(pad, u.win_close[j])])
        cols["vwap"].append(np.r_[vw[days], np.full(pad, vw[days[0]])])
        cols["ratio"].append(np.r_[rat, np.full(pad, rat[0])])
        cols["n_avail"].append(n)
        cols["sigma"].append(np.std(logret[p - W:p], ddof=1))
        cols["price"].append(close[p - 1])
        cols["vbar"].append(vol[p - W:p].mean())
        cols["open0"].append(u.win_open[j])
    arr = {k: np.array(v) for k, v in cols.items()}
    return ExecInputs(
        chain=np.full(len(ep), ticker), touch_day=ep["touch_day"].to_numpy(), up=(ep["side"] == "up").to_numpy(),
        lam=ep["lam"].to_numpy(), K=ep["K"].to_numpy(), S_T=ep["S_T"].to_numpy(), barrier=(ep["b"] * ep["F"]).to_numpy(),
        shortfall=ep["shortfall"].to_numpy(), **arr)


def load_inputs(tickers: list[str] | None = None) -> ExecInputs:
    """Execution inputs of the benchmark sample (touched, not through at inception) of all chains, chain by chain."""
    parts = []
    for tk in tickers or config.CHAINS:
        units, _ = pipeline.build_ticker_panel(tk)
        ep = hedge.benchmark_sample(hedge.touched_panel(hedge.build_episodes(units)))
        parts.append(chain_inputs(tk, units, ep, pipeline.load_bars(tk)))
    return concat(parts)


def decay_rate(half_life_days: float) -> float:
    """rho = ln 2 / half-life."""
    return float(np.log(2.0) / half_life_days)


def decay_matrix(n: int, rho: float) -> np.ndarray:
    """Lower-triangular L_ij = exp(-rho (i - j)), j <= i."""
    i = np.arange(n)
    d = i[:, None] - i[None, :]
    return np.where(d >= 0, np.exp(-rho * np.maximum(d, 0)), 0.0)


def propagator_matrix(n: int, rho: float) -> np.ndarray:
    """Symmetric propagator G / kappa with entries exp(-rho |i - j|) (positive definite)."""
    i = np.arange(n)
    return np.exp(-rho * np.abs(i[:, None] - i[None, :]))


def inventory_matrix(n: int) -> np.ndarray:
    """M_jk = min(j, k): sum over days of the squared remaining inventory X_i = sum_{j > i} w_j equals w' M w."""
    i = np.arange(n)
    return np.minimum(i[:, None], i[None, :]).astype(float)


def penalty_weight(A: float, sigma: np.ndarray, price: np.ndarray, vbar: np.ndarray, s: float, Y: float) -> np.ndarray:
    """a = A sigma_D P q / (Y sqrt(s)) with q = s Vbar: inventory penalty relative to the propagator cost kappa q^2."""
    return A * sigma * price * s * vbar / (Y * np.sqrt(s))


def solve_kkt(H: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Exact minimiser of (1/2) w'Hw - f'w over w >= 0, sum w = 1 by enumeration of the support sets.

    ``H`` (N, n, n) positive definite, ``f`` (N, n). For every support S the equality-constrained system
    H_SS w_S + lam 1 = f_S, 1'w_S = 1 is solved; the support is optimal when w_S >= 0 and the off-support
    gradients satisfy (Hw - f)_j >= -lam. Among valid supports the one with the lowest objective is kept.
    """
    N, n = f.shape
    best, best_obj = np.zeros((N, n)), np.full(N, np.inf)
    for m in range(1, n + 1):
        for S in itertools.combinations(range(n), m):
            S = list(S)
            A = np.zeros((N, m + 1, m + 1))
            A[:, :m, :m] = H[:, S][:, :, S]
            A[:, :m, m] = A[:, m, :m] = 1.0
            rhs = np.concatenate([f[:, S], np.ones((N, 1))], axis=1)
            sol = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
            w = np.zeros((N, n))
            w[:, S] = sol[:, :m]
            grad = np.einsum("nij,nj->ni", H, w) - f
            off = [j for j in range(n) if j not in S]
            ok = (sol[:, :m] >= -KKT_TOL).all(axis=1)
            if off:
                ok &= (grad[:, off] + sol[:, [m]] >= -KKT_TOL).all(axis=1)
            obj = 0.5 * np.einsum("ni,ni->n", w, np.einsum("nij,nj->ni", H, w)) - (f * w).sum(axis=1)
            upd = ok & (obj < best_obj)
            best[upd], best_obj[upd] = w[upd], obj[upd]
    return best


def opt_schedule(a: np.ndarray, n_eff: np.ndarray, rho: float, drift: np.ndarray | None = None,
                 sigma_y: np.ndarray | None = None) -> np.ndarray:
    """OPT (``drift`` None) or OPT-S schedules as fractions of the leg, zero-padded to IMPACT_MAX_DAYS days.

    Minimises w'gw + a w'Mw - b'w with g = G/kappa, b_i = m_i / (Y sigma_D sqrt(s)) the favourable expected drift m_i
    (relative, cumulative by day i after the touch) in units of the peak impact ``sigma_y`` = Y sigma_D sqrt(s)
    (Neuman et al. 2023, signal term of (2.3)); the schedule has at most OPT_HORIZON_DAYS days.
    """
    H = config.IMPACT_MAX_DAYS
    out = np.zeros((len(a), H))
    for n in np.unique(n_eff):
        sel = n_eff == n
        g, M = propagator_matrix(n, rho), inventory_matrix(n)
        Hm = 2.0 * (g[None] + a[sel][:, None, None] * M[None])
        f = np.zeros((sel.sum(), n)) if drift is None else drift[None, :n] / sigma_y[sel][:, None]
        out[sel, :n] = solve_kkt(Hm, f)
    return out


def twap_schedule(n_avail: np.ndarray, K: int) -> np.ndarray:
    """Equal split over K days truncated at expiry, zero-padded to IMPACT_MAX_DAYS days."""
    H = config.IMPACT_MAX_DAYS
    m = np.minimum(n_avail, K)
    return np.where(np.arange(H)[None, :] < m[:, None], 1.0 / m[:, None], 0.0)


def imm_schedule(n: int) -> np.ndarray:
    """Everything at the touch-day close."""
    w = np.zeros((n, config.IMPACT_MAX_DAYS))
    w[:, 0] = 1.0
    return w


def price_shift(w: np.ndarray, rho: float, concave: bool) -> np.ndarray:
    """Impact at the fill of each day in units of the peak impact c: (L w)_i or (L sqrt(w))_i."""
    L = decay_matrix(w.shape[1], rho)
    return (np.sqrt(w) if concave else w) @ L.T


def touch_fill(inp: ExecInputs, kind: str) -> np.ndarray:
    """Touch-day fill price (before impact): close (paper), barrier price with gap (idealised) or day VWAP."""
    if kind == "close":
        return inp.close[:, 0]
    if kind == "vwap":
        return inp.vwap[:, 0]
    if kind == "barrier":
        return np.where(inp.up, np.maximum(inp.barrier, inp.open0), np.minimum(inp.barrier, inp.open0))
    raise ValueError(kind)


def forward_fill(inp: ExecInputs, w: np.ndarray, s: float, Y: float, rho: float, concave: bool,
                 fill: str = "close") -> np.ndarray:
    """Average forward price of the schedule ``w`` net of impact (adverse: lowers a sale, raises a purchase)."""
    base = np.concatenate([touch_fill(inp, fill)[:, None], inp.vwap[:, 1:]], axis=1)
    c = Y * inp.sigma * inp.price * np.sqrt(s)
    shift = c[:, None] * price_shift(w, rho, concave)
    sign = np.where(inp.up, -1.0, 1.0)[:, None]
    return (w * (base + sign * shift) * inp.ratio).sum(axis=1)


def shortfall(inp: ExecInputs, Fx: np.ndarray) -> np.ndarray:
    """max(0, 1 - V) with V = lam (max(S_T - K, 0) + Fx - S_T) (upper) or lam (max(K - S_T, 0) + S_T - Fx) (lower)."""
    V = np.where(inp.up, inp.lam * (np.maximum(inp.S_T - inp.K, 0.0) + Fx - inp.S_T),
                 inp.lam * (np.maximum(inp.K - inp.S_T, 0.0) + inp.S_T - Fx))
    return np.maximum(0.0, 1.0 - V)


def favourable_drift(inp: ExecInputs, days: int) -> np.ndarray:
    """Mean cumulative favourable relative move of the fill price by day i = 0..days (estimated on ``inp``).

    Day 0 is the touch-day close fill and later days the VWAP fills, each converted to a forward price; favourable
    is a higher price for a sale (upper barrier) and a lower price for a purchase (lower barrier).
    """
    fwd = np.concatenate([inp.close[:, :1], inp.vwap[:, 1:]], axis=1) * inp.ratio
    rel = fwd[:, :days + 1] / fwd[:, :1] - 1.0
    ok = inp.n_avail[:, None] > np.arange(days + 1)[None, :]
    sign = np.where(inp.up, 1.0, -1.0)[:, None]
    return np.array([(sign * rel)[ok[:, i], i].mean() for i in range(days + 1)])
