"""One-touch model-free superhedge (paper Sec. 2, Prop. 2) executed on realised daily paths.

Upper barrier: buy lambda = 1/(B - K*) calls at a listed strike K* < B minimising c(k_i)/(b - k_i) over the positive
listed strikes, sell lambda forwards at the touch day's synthetic forward F_s. Lower barrier mirrors with puts and
a long forward. Terminal value V (at T) of the hedged portfolio is compared with the unit payoff; the shortfall is
max(0, 1 - V). All premium quantities are in payoff units of the one-touch (one unit of cash at T).
"""

import numpy as np
import pandas as pd

from src import config, pipeline
from src.panel import Unit


def best_strike(k: np.ndarray, c: np.ndarray, b: float, up: bool) -> tuple[float, float, float]:
    """Cheapest listed strike for the barrier b in forward units (paper Sec. 2).

    Upper: minimise c(k_i)/(b - k_i) over positive listed k_i < b (calls c); lower: minimise p(k_i)/(k_i - b) over
    listed k_i > b (puts p). The zero-strike term and cash are excluded. Returns (ratio, k*, c(k*)) or NaNs.
    """
    if up:
        m = (k > 0) & (k < b) & (c > 0)
        if not m.any():
            return float("nan"), float("nan"), float("nan")
        r = c[m] / (b - k[m])
    else:
        m = (k > b) & (c > 0)
        if not m.any():
            return float("nan"), float("nan"), float("nan")
        r = c[m] / (k[m] - b)
    i = int(np.argmin(r))
    return float(r[i]), float(k[m][i]), float(c[m][i])


def terminal_value(S_T: float, K: float, lam: float, Fx: float, up: bool) -> float:
    """Terminal value at T of the option leg plus the forward leg executed at price Fx (per unit of payoff)."""
    if up:
        return lam * (max(S_T - K, 0.0) + Fx - S_T)
    return lam * (max(K - S_T, 0.0) + S_T - Fx)


def first_cross(u: Unit, level: float, up: bool) -> int:
    """Index in the window of the first day whose high (low) reaches ``level``; -1 if none (paper Sec. 2 monitoring)."""
    hit = (u.win_high >= level) if up else (u.win_low <= level)
    return int(np.argmax(hit)) if hit.any() else -1


def normalised_chain(u: Unit, up: bool) -> tuple[np.ndarray, np.ndarray]:
    """Strikes k = K/F_hat and prices c = C/(D_hat F_hat) of the calls (upper) or puts (lower) that traded."""
    if up:
        return u.call_k / u.F, u.call_px / (u.D * u.F)
    return u.put_k / u.F, u.put_px / (u.D * u.F)


def _next(arr: np.ndarray, j: int) -> float:
    return float(arr[j + 1]) if j + 1 < len(arr) else float("nan")


def cell_record(u: Unit, b: float, up: bool, level: float | None = None, trigger_level: float | None = None) -> dict | None:
    """Hedge and realised outcome of one cell (unit x barrier).

    ``b`` prices the bound (forward units); the event is the first window day whose high/low reaches ``level``
    (default b*F_hat in price units, the spot event of the paper's Sec. 2). Returns None when no listed strike
    can build the hedge.
    """
    k, c = normalised_chain(u, up)
    ratio, ks, cs = best_strike(k, c, b, up)
    if not np.isfinite(ratio):
        return None
    B = b * u.F
    K = ks * u.F
    lam = 1.0 / (B - K) if up else 1.0 / (K - B)
    ev_level = B if level is None else level
    j = first_cross(u, ev_level, up)
    rec = {
        "chain": u.underlying, "expiry": u.expiry, "pricing_day": u.pricing_day, "side": "up" if up else "down",
        "b": b, "x0": u.x0, "F": u.F, "D": u.D, "tau0": u.tau0, "K": K, "k_star": ks, "lam": lam,
        "ratio": ratio, "bound": min(ratio, 1.0), "pi": u.D * ratio, "atm_iv": u.atm_iv,
        "through0": (u.x0 >= b) if up else (u.x0 <= b), "touched": j >= 0, "S_T": u.spot_T,
    }
    if j >= 0:
        rec.update({
            "j": j, "touch_day": pd.Timestamp(u.win_dates[j]), "S_c": float(u.win_close[j]),
            "F_s": float(u.win_fwd[j]), "tau_s": float(u.win_tau[j]), "n_win": len(u.win_close),
            "F_next": _next(u.win_fwd, j), "open_next": _next(u.win_open, j), "close_next": _next(u.win_close, j),
        })
        if np.isfinite(rec["F_s"]):
            V = terminal_value(u.spot_T, K, lam, rec["F_s"], up)
            rec["shortfall"] = max(0.0, 1.0 - V)
            rec["V"] = V
    return rec


def build_episodes(units: list[Unit], barriers_up: list[float] | None = None,
                   barriers_down: list[float] | None = None) -> pd.DataFrame:
    """All cells of the panel with realised hedge outcomes (one row per unit x barrier; untouched cells included)."""
    barriers_up = config.BARRIERS_UP if barriers_up is None else barriers_up
    barriers_down = config.BARRIERS_DOWN if barriers_down is None else barriers_down
    rows = []
    for u in units:
        for up, bs in ((True, barriers_up), (False, barriers_down)):
            for b in bs:
                r = cell_record(u, b, up)
                if r is not None:
                    rows.append(r)
    df = pd.DataFrame(rows)
    df["cluster"] = df["expiry"].dt.strftime("%Y-%m")
    df["group"] = df["chain"].map(config.CHAIN_GROUP)
    df["shortfall_prem"] = df["shortfall"] / df["pi"]
    df["dropped"] = df["touched"] & ~np.isfinite(df["F_s"].astype(float)) if "F_s" in df else False
    return df


def touched_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Closed touched episodes with an executable forward leg (paper Sec. 5.1: 'touched panel')."""
    return df[df["touched"] & df["shortfall"].notna()].reset_index(drop=True)


def benchmark_sample(ep: pd.DataFrame) -> pd.DataFrame:
    """Touched episodes not already through at the pricing day (paper Sec. 4 benchmark sample)."""
    return ep[~ep["through0"]].reset_index(drop=True)


def touch_gap(ep: pd.DataFrame) -> pd.Series:
    """Gap d = B - F_s (upper barrier) or F_s - B (lower barrier) between barrier and touch-day synthetic forward."""
    B = ep["b"] * ep["F"]
    return pd.Series(np.where(ep["side"] == "up", B - ep["F_s"], ep["F_s"] - B), index=ep.index)


def upper_bound_check(ep: pd.DataFrame, tol: float = 1e-9) -> pd.Series:
    """Shortfall <= lambda * max(0, d) on every episode (paper Sec. 5.3)."""
    return ep["shortfall"] <= ep["lam"] * np.maximum(0.0, touch_gap(ep)) + tol


def load_episodes(tickers: list[str] | None = None) -> pd.DataFrame:
    """Episode table of the screened panel (all cells, touched or not), built from the shared panel cache."""
    units, _ = pipeline.build_panel(tickers)
    return build_episodes(units)


def cheapest_of_three(ep: pd.DataFrame) -> pd.DataFrame:
    """Recompute episodes with the cheapest of the K* hedge, the zero-strike hedge and cash (paper Sec. 5.1 sensitivity).

    Zero-strike hedge (upper barrier only): 1/B forwards-worth of underlying, forward-normalised cost 1/b and terminal
    value F_s/B. Cash costs D per unit payoff and never falls short. The premium is that of the chosen hedge.
    """
    out = ep.copy()
    up = out["side"] == "up"
    zero_ratio = np.where(up, 1.0 / out["b"], np.inf)
    ratio = np.minimum(np.minimum(out["ratio"], zero_ratio), 1.0)
    use_cash = (ratio == 1.0) & (out["ratio"] > 1.0) & (zero_ratio > 1.0)
    use_zero = (zero_ratio < out["ratio"]) & (zero_ratio < 1.0)
    B = out["b"] * out["F"]
    sf = out["shortfall"].copy()
    sf[use_zero] = np.maximum(0.0, 1.0 - out["F_s"] / B)[use_zero]
    sf[use_cash] = 0.0
    out["shortfall"] = sf
    out["pi"] = out["D"] * ratio
    out["shortfall_prem"] = sf / out["pi"]
    return out
