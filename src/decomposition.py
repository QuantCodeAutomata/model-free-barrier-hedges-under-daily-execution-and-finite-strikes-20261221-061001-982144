"""Timing / spot-forward basis decomposition of the one-touch shortfall bound and the carry check (paper Sec. 5.3).

For a touched episode with touch-day forward F_s and touch-day close S_c, the shortfall is bounded by lam*max(0, d)
with d = B - F_s (upper barrier) or F_s - B (lower barrier), B = b*F_hat. The gap splits as
lam*d = lam*(B - S_c) [timing] + lam*(S_c - F_s) [basis], signs reversed on the lower barrier.
"""

import numpy as np
import pandas as pd

from src import config, stats

PARTS = ["lam_d", "timing", "basis"]


def side_sign(ep: pd.DataFrame) -> np.ndarray:
    """+1 for upper-barrier episodes, -1 for lower-barrier episodes."""
    return np.where(ep["side"] == "up", 1.0, -1.0)


def decompose(ep: pd.DataFrame) -> pd.DataFrame:
    """Columns lam_d = lam*d, timing = lam*(B - S_c), basis = lam*(S_c - F_s) in payoff units (signs reversed below).

    Requires columns side, b, F, lam, S_c, F_s; ``b`` is the barrier in forward units that the hedge was priced at.
    """
    sg = side_sign(ep)
    B = ep["b"].to_numpy() * ep["F"].to_numpy()
    lam = ep["lam"].to_numpy()
    S_c, F_s = ep["S_c"].to_numpy(), ep["F_s"].to_numpy()
    return pd.DataFrame({"lam_d": lam * sg * (B - F_s), "timing": lam * sg * (B - S_c),
                         "basis": lam * sg * (S_c - F_s)}, index=ep.index)


def timing_share(parts: pd.DataFrame) -> np.ndarray:
    """Per-episode timing share timing/(lam*d), NaN where the gap is not positive."""
    gap = parts["lam_d"].to_numpy()
    return np.where(gap > 0, parts["timing"].to_numpy() / np.where(gap > 0, gap, 1.0), np.nan)


def amount_weighted_share(timing: np.ndarray, basis: np.ndarray) -> float:
    """sum(timing+)/sum(timing+ + basis+) with negative parts set to zero; NaN if both vanish."""
    t, b = np.maximum(timing, 0.0), np.maximum(basis, 0.0)
    tot = t.sum() + b.sum()
    return float(t.sum() / tot) if tot > 0 else float("nan")


def basis_only_share(timing: np.ndarray, basis: np.ndarray) -> float:
    """Share of episodes whose positive gap is carried by the basis alone (timing <= 0 < basis)."""
    return float(np.mean((timing <= 0) & (basis > 0))) if len(timing) else float("nan")


def shortfall_equals_bound(ep: pd.DataFrame, tol: float = config.DECOMP_BOUND_TOL, itm_only: bool = False) -> float:
    """Share of positive-gap episodes whose realised shortfall equals lam*d (paper Sec. 5.3: 98.0%).

    The identity holds exactly when the option leg finishes in the money; ``itm_only`` restricts to those episodes
    (requires columns S_T and K).
    """
    parts = decompose(ep)
    sel = parts["lam_d"] > 0
    if itm_only:
        sel &= np.where(ep["side"] == "up", ep["S_T"] >= ep["K"], ep["S_T"] <= ep["K"])
    return float((np.abs(ep["shortfall"] - parts["lam_d"])[sel] <= tol).mean())


def tail_mask(x: np.ndarray, frac: float = config.TAIL_DECILE) -> np.ndarray:
    """Boolean mask of the ceil(frac*n) largest entries of x."""
    n = len(x)
    m = max(1, int(np.ceil(frac * n)))
    mask = np.zeros(n, dtype=bool)
    mask[np.argpartition(-x, m - 1)[:m]] = True
    return mask


def tail_timing_median(rank: np.ndarray, share: np.ndarray, frac: float = config.TAIL_DECILE) -> float:
    """Median timing share over the tail decile of ``rank`` (episodes without a positive gap enter as NaN)."""
    return float(np.nanmedian(share[tail_mask(rank, frac)]))


def tail_summary(ep: pd.DataFrame, rank_col: str = "shortfall_prem", frac: float = config.TAIL_DECILE,
                 n_boot: int = config.N_BOOT_RUN, seed: int = config.BOOT_SEED) -> dict[str, float]:
    """Tail-decile decomposition statistics of one group (paper Sec. 5.3).

    The tail is the ``frac`` largest values of ``rank_col``. Timing and basis medians are in premium units
    (divided by the hedge premium pi). The percentile cluster-bootstrap interval of the tail-decile median timing
    share resamples expiry-month clusters and recomputes the tail on every replicate.
    """
    parts = decompose(ep)
    share = timing_share(parts)
    rank = ep[rank_col].to_numpy()
    tail = tail_mask(rank, frac)
    pi = ep["pi"].to_numpy()
    t, b = parts["timing"].to_numpy(), parts["basis"].to_numpy()
    pos = parts["lam_d"].to_numpy() > 0
    out = {
        "n_episodes": len(ep), "n_tail": int(tail.sum()), "n_clusters": int(ep["cluster"].nunique()),
        "positive_share": float((ep["shortfall"] > 0).mean()),
        "p90_premium": float(np.quantile(ep["shortfall_prem"], 0.9)),
        "tail_timing_median_prem": float(np.median(t[tail] / pi[tail])),
        "tail_basis_median_prem": float(np.median(b[tail] / pi[tail])),
        "tail_timing_median_payoff": float(np.median(t[tail])),
        "tail_basis_median_payoff": float(np.median(b[tail])),
        "tail_share_median": float(np.nanmedian(share[tail])),
        "tail_share_amount_weighted": amount_weighted_share(t[tail], b[tail]),
        "tail_basis_only_share": basis_only_share(t[tail], b[tail]),
        "posgap_share_median": float(np.nanmedian(share[pos])) if pos.any() else float("nan"),
        "posgap_share_amount_weighted": amount_weighted_share(t[pos], b[pos]),
        "bound_equal_share": shortfall_equals_bound(ep),
    }
    if n_boot > 0 and out["n_clusters"] > 1:
        reps = stats.cluster_bootstrap(ep["cluster"].to_numpy(), lambda idx: tail_timing_median(rank[idx], share[idx], frac),
                                       n_boot, seed)
        lo, hi = stats.percentile_ci(reps)
        out["tail_share_median_ci90_lo"], out["tail_share_median_ci90_hi"] = float(lo), float(hi)
    return out


def group_masks(ep: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean masks by group x side, by group, by side and pooled."""
    masks: dict[str, np.ndarray] = {}
    for g in sorted(ep["group"].unique()):
        for s in ("up", "down"):
            masks[f"{g}_{s}"] = ((ep["group"] == g) & (ep["side"] == s)).to_numpy()
        masks[f"{g}_all"] = (ep["group"] == g).to_numpy()
    for s in ("up", "down"):
        masks[f"side_{s}"] = (ep["side"] == s).to_numpy()
    masks["all"] = np.ones(len(ep), dtype=bool)
    return masks


def carry_pair(ep: pd.DataFrame, min_tau: float = config.DECOMP_MIN_TAU) -> pd.DataFrame:
    """Pricing-day carry c_0 = -ln(x_0)/tau_0 and trigger-day carry c_s = ln(F_s/S_c)/tau_s per episode.

    Episodes with tau_s <= ``min_tau`` (trigger on the expiry date) are dropped. Both carries are annualised.
    """
    ok = ep["tau_s"].to_numpy() > min_tau
    e = ep[ok]
    c0 = -np.log(e["x0"].to_numpy()) / e["tau0"].to_numpy()
    cs = np.log(e["F_s"].to_numpy() / e["S_c"].to_numpy()) / e["tau_s"].to_numpy()
    return pd.DataFrame({"c0": c0, "cs": cs, "dc": cs - c0}, index=e.index)


def carry_summary(ep: pd.DataFrame, min_tau: float = config.DECOMP_MIN_TAU) -> dict[str, float]:
    """Carry-stability statistics of the trigger-day carry against the pricing-day carry (paper Sec. 5.3)."""
    cp = carry_pair(ep, min_tau)
    c0, cs, dc = cp["c0"].to_numpy(), cp["cs"].to_numpy(), cp["dc"].to_numpy()
    nz = c0 != 0
    return {
        "n_episodes": len(cp),
        "dc_median": float(np.median(dc)), "dc_p10": float(np.quantile(dc, 0.1)), "dc_p90": float(np.quantile(dc, 0.9)),
        "dc_iqr": float(np.quantile(dc, 0.75) - np.quantile(dc, 0.25)),
        "abs_c0_median": float(np.median(np.abs(c0))),
        "same_sign_share": float((np.sign(cs[nz]) == np.sign(c0[nz])).mean()),
        "moves_more_than_abs_c0_share": float((np.abs(dc) > np.abs(c0)).mean()),
    }


def forward_below_spot_share(ep: pd.DataFrame) -> dict[str, float]:
    """Share of pricing-day units (chain, expiry, pricing day) with F_hat < S_0, and the median pricing-day carry."""
    u = ep.drop_duplicates(["chain", "expiry", "pricing_day"])
    return {"n_units": len(u), "forward_below_spot_share": float((u["x0"] > 1).mean()),
            "c0_median": float(np.median(-np.log(u["x0"]) / u["tau0"]))}
