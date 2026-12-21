"""Exp 11: does fixing a marginal narrow the double-touch interval? Sharp bounds on r under two constructed marginals.

r = both barriers touched. Cells = screened unit x all nine (lower, upper) pairs of config.LOWER_BARRIERS x
config.UPPER_BARRIERS (forward units). Interval widths under (i) the conservative bounds from listed instruments,
(ii) the sharp bounds given the atomic marginal of the convexified chain, (iii) the sharp bounds given the
piecewise-constant positive density matching the prices. Also the partition check over the events p, q, qt, r.

Run: python -m exp.exp11_marginal [--full]
"""

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from src import config, marginal, pipeline, stats, touch_bounds as tb

TOL = config.BOUND_TOL  # coincidence tolerance (probability units)
PAIRS = list(itertools.product(config.LOWER_BARRIERS, config.UPPER_BARRIERS))  # all nine pairs (paper Sec. 6)
TRIPLES = list(itertools.combinations(tb.EVENTS, 3))  # any three of the four partition events


def cell_bounds(x: np.ndarray, m: np.ndarray, xv: np.ndarray, cv: np.ndarray, dens: tuple[np.ndarray, np.ndarray, float],
                b: float, bb: float) -> dict:
    """Bounds on all four events and the r bounds under the three constructions for one barrier pair."""
    edges, g, _ = dens
    xd, md = marginal.density_atoms(edges, g, (b, bb), config.DENSITY_BINS)
    rec = {"b": b, "bb": bb}
    for ev in tb.EVENTS:
        for up, tag in ((False, "lo"), (True, "hi")):
            rec[f"cons_{ev}_{tag}"] = tb.conservative_bound(xv, cv, b, bb, ev, up)
            rec[f"atom_{ev}_{tag}"] = tb.sharp_bound(x, m, b, bb, ev, up)[0]
    for up, tag in ((False, "lo"), (True, "hi")):
        rec[f"dens_r_{tag}"] = tb.sharp_bound(xd, md, b, bb, "r", up)[0]
    return rec


def partition_flags(rec: dict, prefix: str) -> tuple[bool, bool, bool]:
    """(each lower <= upper, any three lowers sum <= 1, all four lowers sum <= 1) for the bounds ``prefix`` ('cons'/'atom')."""
    lo = {ev: rec[f"{prefix}_{ev}_lo"] for ev in tb.EVENTS}
    hi = {ev: rec[f"{prefix}_{ev}_hi"] for ev in tb.EVENTS}
    ordered = all(lo[e] <= hi[e] + TOL for e in tb.EVENTS)
    triples = all(sum(lo[e] for e in t) <= 1 + TOL for t in TRIPLES)
    return ordered, triples, sum(lo.values()) <= 1 + TOL


def chain_cells(ticker: str, step: int) -> pd.DataFrame:
    """Cells of one chain (every ``step``-th unit) with bound records."""
    units, _ = pipeline.build_ticker_panel(ticker)
    units = sorted(units, key=lambda u: (u.pricing_day, u.expiry))
    rows = []
    for u in units[::step]:
        k, c = marginal.unit_curve(u.call_k, u.call_px, u.F, u.D)
        xv, cv = marginal.convexify(k, c)
        x, m = marginal.atomic_marginal(k, c)
        dens = marginal.density_marginal(k, c)
        for b, bb in PAIRS:
            rec = cell_bounds(x, m, xv, cv, dens, b, bb)
            rows.append({"chain": ticker, "month": f"{u.expiry:%Y-%m}", "dens_distortion": dens[2],
                         "curve_distortion_ticks": marginal.curve_distortion(k, c) * u.D * u.F / config.TICK, **rec})
    return pd.DataFrame(rows)


def width_ratio_median(ratio: np.ndarray, idx: np.ndarray) -> float:
    """Median of the ratios at rows ``idx`` (NaN rows ignored)."""
    return float(np.nanmedian(ratio[idx]))


def summarise(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Headline statistics and the by-chain table."""
    w_cons = df.cons_r_hi - df.cons_r_lo
    w_atom = df.atom_r_hi - df.atom_r_lo
    w_dens = df.dens_r_hi - df.dens_r_lo
    pos = (w_cons > TOL).to_numpy()
    ratio = np.where(pos, (w_atom / w_cons.where(w_cons > TOL)).to_numpy(), np.nan)
    ratio_d = np.where(pos, (w_dens / w_cons.where(w_cons > TOL)).to_numpy(), np.nan)
    labels = df.month.to_numpy()
    reps = stats.cluster_bootstrap(labels, lambda idx: width_ratio_median(ratio, idx), config.EXP11_BOOT)
    lo, hi = stats.percentile_ci(reps, config.CI_LEVEL)
    coincide = ((df.atom_r_hi - df.cons_r_hi).abs() <= TOL) & ((df.atom_r_lo - df.cons_r_lo).abs() <= TOL)
    flags = {p: np.array([partition_flags(r, p) for r in df.to_dict("records")]) for p in ("cons", "atom")}
    out = {
        "n_cells": int(len(df)), "n_cells_with_unsolved_bound": int(df.isna().any(axis=1).sum()), "n_cells_positive_conservative_width": int(pos.sum()),
        "median_width_conservative": float(w_cons.median()), "median_width_atomic": float(w_atom.median()),
        "median_width_density": float(w_dens.median()),
        "ratio_atomic_median": float(np.nanmedian(ratio)), "ratio_atomic_ci90_lo": float(lo), "ratio_atomic_ci90_hi": float(hi),
        "ratio_atomic_q1": float(np.nanquantile(ratio, 0.25)), "ratio_atomic_p90": float(np.nanquantile(ratio, 0.9)),
        "ratio_density_median": float(np.nanmedian(ratio_d)), "ratio_density_q1": float(np.nanquantile(ratio_d, 0.25)),
        "ratio_density_p90": float(np.nanquantile(ratio_d, 0.9)),
        "share_atomic_equals_conservative_interval": float(coincide.mean()),
        "share_trivial_conservative_lower": float((df.cons_r_lo <= TOL).mean()),
        "share_trivial_atomic_lower": float((df.atom_r_lo <= TOL).mean()),
        "density_distortion_median": float(df.dens_distortion.median()), "density_distortion_max": float(df.dens_distortion.max()),
        "share_curve_moved_over_one_tick": float((df.curve_distortion_ticks > config.CLEAN_TOL_TICKS).mean()),
        "median_curve_distortion_ticks": float(df.curve_distortion_ticks.median()),
        "n_atomic_width_exceeds_conservative": int((w_atom > w_cons + TOL).sum()),
        "n_density_width_exceeds_atomic": int((w_dens > w_atom + TOL).sum()),
    }
    for p, f in flags.items():
        out[f"partition_{p}_lower_le_upper_holds"] = int(f[:, 0].sum())
        out[f"partition_{p}_three_sum_le_1_holds"] = int(f[:, 1].sum())
        out[f"partition_{p}_four_sum_le_1_holds"] = int(f[:, 2].sum())
        out[f"partition_{p}_checked"] = int(len(f))
    rows = []
    for ch, g in df.groupby("chain"):
        i = np.flatnonzero((df.chain == ch).to_numpy())
        rows.append({"chain": ch, "n_cells": len(g), "ratio_atomic_median": float(np.nanmedian(ratio[i])),
                     "ratio_density_median": float(np.nanmedian(ratio_d[i])), "median_width_conservative": float(w_cons.iloc[i].median()),
                     "median_width_atomic": float(w_atom.iloc[i].median()), "median_width_density": float(w_dens.iloc[i].median()),
                     "share_atomic_equals_conservative_interval": float(coincide.iloc[i].mean()),
                     "share_trivial_conservative_lower": float((g.cons_r_lo <= TOL).mean())})
    return out, pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use every unit (paper configuration)")
    step = config.EXP11_STEP_FULL if ap.parse_args().full else config.EXP11_STEP_RUN
    df = pd.concat([chain_cells(t, step) for t in config.CHAINS], ignore_index=True)
    out, by_chain = summarise(df)
    out["unit_step"] = step
    out["unit_step_paper"] = config.EXP11_STEP_FULL
    by_chain.to_csv("results/exp11_by_chain.csv", index=False)
    with open("results/exp11_summary.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    print(by_chain.to_string())


if __name__ == "__main__":
    main()
