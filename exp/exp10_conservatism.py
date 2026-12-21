"""Exp 10: where the conservatism lives: sharp vs conservative upper bound on the one-sided double-barrier event q.

q = upper barrier touched, lower barrier not touched. Cells = screened unit x diagonal barrier pair
(config.BOUND_PAIRS_DIAGONAL). Sharp bounds are computed given the atomic marginal implied by the convexified chain;
conservative bounds use listed instruments only (src.touch_bounds). Also the time-bias comparison of the case-I share
between each chain's earliest clean units and the rest (paper Sec. 7).

Run: python -m exp.exp10_conservatism [--full]
"""

import argparse
import json

import numpy as np
import pandas as pd

from src import config, marginal, pipeline, stats, touch_bounds as tb

TOL = config.BOUND_TOL  # coincidence tolerance (probability units)
EARLY_UNITS = config.EARLIEST_CLEAN_UNITS  # earliest clean units per chain (paper Sec. 7)
DELTA = config.TIME_BIAS_DELTA  # equivalence margin (paper Sec. 7)
PAIRS = config.BOUND_PAIRS_DIAGONAL
CELL_COLS = ["chain", "month", "early", "sharp_hi", "cons_hi", "sharp_lo", "cons_lo", "g1", "g3", "z_star", "top_strike"]


def unit_cells(u) -> list[dict]:
    """Bounds on q of one unit for each barrier pair."""
    k, c = marginal.unit_curve(u.call_k, u.call_px, u.F, u.D)
    xv, cv = marginal.convexify(k, c)
    x, m = marginal.atomic_marginal(k, c)
    out = []
    for b, bb in PAIRS:
        hi, sol = tb.sharp_bound(x, m, b, bb, "q", True)
        lo, _ = tb.sharp_bound(x, m, b, bb, "q", False)
        out.append({"sharp_hi": hi, "sharp_lo": lo, "cons_hi": tb.conservative_bound(xv, cv, b, bb, "q", True),
                    "cons_lo": tb.conservative_bound(xv, cv, b, bb, "q", False), "g1": tb.one_touch_family(xv, cv, bb),
                    "g3": tb.ruin_family(b, bb), "z_star": tb.z_star(x, sol), "top_strike": float(k.max())})
    return out


def chain_cells(ticker: str, step: int) -> pd.DataFrame:
    """Cells of one chain (every ``step``-th unit); ``early`` flags the earliest clean units of the whole chain."""
    units, _ = pipeline.build_ticker_panel(ticker)
    units = sorted(units, key=lambda u: (u.pricing_day, u.expiry))
    clean = np.array([marginal.curve_distortion(*marginal.unit_curve(u.call_k, u.call_px, u.F, u.D))
                      <= config.CLEAN_TOL_TICKS * config.TICK / (u.D * u.F) + 1e-15 and len(u.call_k) >= config.MIN_STRIKES
                      for u in units])
    early_idx = set(np.flatnonzero(clean)[:EARLY_UNITS])
    rows = []
    for i in range(0, len(units), step):
        u = units[i]
        for cell in unit_cells(u):
            rows.append({"chain": ticker, "month": f"{u.expiry:%Y-%m}", "early": i in early_idx, **cell})
    return pd.DataFrame(rows)


def quantile(v: np.ndarray, p: float) -> float:
    """Quantile of ``v``; NaN when empty."""
    return float(np.quantile(v, p)) if len(v) else float("nan")


def share_stats(df: pd.DataFrame) -> dict:
    """Headline statistics of the sharp-versus-conservative comparison of q."""
    gap = df["cons_hi"] - df["sharp_hi"]
    case = np.array([tb.case_label(s, c, g, TOL) for s, c, g in zip(df.sharp_hi, df.cons_hi, df.g1)])
    fam = np.array([tb.family_selected(c, g1, g3, TOL) for c, g1, g3 in zip(df.cons_hi, df.g1, df.g3)])
    one = case == "I"
    zs, top = df.z_star.to_numpy()[one], df.top_strike.to_numpy()[one]
    lo_gap = df["sharp_lo"] - df["cons_lo"]
    return {
        "n_cells": int(len(df)), "n_cells_with_unsolved_bound": int(df.isna().any(axis=1).sum()), "share_sharp_equals_conservative": float((gap.abs() <= TOL).mean()),
        "share_case_I": float(one.mean()), "share_case_II": float((case == "II").mean()), "share_case_III": float((case == "III").mean()),
        "case_I_gap_median": quantile(gap[one], 0.5), "case_I_gap_p90": quantile(gap[one], 0.9), "case_I_gap_max": float(gap[one].max()) if one.any() else float("nan"),
        "case_I_share_sharp_zero": float((df.sharp_hi[one] <= TOL).mean()) if one.any() else float("nan"),
        "z_star_above_top_strike_share": float((zs > top).mean()) if one.any() else float("nan"),
        "z_star_min": float(zs.min()) if one.any() else float("nan"), "z_star_median": quantile(zs, 0.5),
        "z_star_max": float(zs.max()) if one.any() else float("nan"),
        "conservative_family_I": int((fam == "I").sum()), "conservative_family_II": int((fam == "II").sum()),
        "conservative_family_III": int((fam == "III").sum()),
        "lower_gap_median": quantile(lo_gap, 0.5), "lower_gap_p90": quantile(lo_gap, 0.9), "lower_coincident_share": float((lo_gap.abs() <= TOL).mean()),
        "min_gap_conservative_minus_sharp_upper": float(gap.min()), "min_gap_sharp_minus_conservative_lower": float(lo_gap.min()),
    }


def case1_indicator(df: pd.DataFrame) -> np.ndarray:
    """1 where the sharp upper bound lies below the conservative one (case I)."""
    return ((df.cons_hi - df.sharp_hi) > TOL).to_numpy().astype(float)


def weighted_difference(y: np.ndarray, chain: np.ndarray, early: np.ndarray, scheme: str) -> float:
    """Within-chain difference early minus rest of the mean of ``y`` with chain weights.

    ``scheme`` 'early' weights chains by their early cells (standardised to the early arm); 'mh' uses the
    Mantel-Haenszel weights n_e n_r/(n_e + n_r) (Greenland-Robins 1985).
    """
    num = den = 0.0
    for ch in np.unique(chain):
        e, r = early & (chain == ch), ~early & (chain == ch)
        ne, nr = e.sum(), r.sum()
        if ne == 0 or nr == 0:
            continue
        w = float(ne) if scheme == "early" else ne * nr / (ne + nr)
        num += w * (y[e].mean() - y[r].mean())
        den += w
    return num / den if den > 0 else float("nan")


def lpm_difference(y: np.ndarray, chain: np.ndarray, early: np.ndarray, labels: np.ndarray) -> tuple[float, float, float, float, float]:
    """Linear probability model y ~ early + chain effects: coefficient with 90% and 95% wild cluster intervals (Webb weights)."""
    a = early.astype(float)
    a_t = a - pd.Series(a).groupby(chain).transform("mean").to_numpy()
    y_t = y - pd.Series(y).groupby(chain).transform("mean").to_numpy()
    s = float((a_t**2).sum())
    beta = float((a_t * y_t).sum() / s)
    scores = len(y) * a_t * (y_t - beta * a_t) / s + beta
    _, lo90, hi90 = stats.wild_cluster_ci(scores, labels, 0.90, config.EXP10_WILD_BOOT)
    _, lo95, hi95 = stats.wild_cluster_ci(scores, labels, 0.95, config.EXP10_WILD_BOOT)
    return beta, lo90, hi90, lo95, hi95


def time_bias(df: pd.DataFrame) -> list[dict]:
    """Case-I share on the earliest clean units against the rest: primary, Mantel-Haenszel and linear-probability estimates."""
    y = case1_indicator(df)
    chain = df.chain.to_numpy()
    early = df.early.to_numpy()
    labels = np.where(early, "early|", "rest|") + df.month.to_numpy()
    rows = []
    for scheme, name in [("early", "weighted_within_chain_early_weights"), ("mh", "mantel_haenszel")]:
        est = weighted_difference(y, chain, early, scheme)
        reps = stats.cluster_bootstrap(labels, lambda idx, s=scheme: weighted_difference(y[idx], chain[idx], early[idx], s), config.N_BOOT_RUN)
        lo90, hi90 = stats.percentile_ci(reps, 0.90)
        lo95, hi95 = stats.percentile_ci(reps, 0.95)
        rows.append({"estimator": name, "estimate": est, "ci90_lo": float(lo90), "ci90_hi": float(hi90), "ci95_lo": float(lo95),
                     "ci95_hi": float(hi95)})
    beta, lo90, hi90, lo95, hi95 = lpm_difference(y, chain, early, labels)
    rows.append({"estimator": "linear_probability_wild_cluster", "estimate": beta, "ci90_lo": lo90, "ci90_hi": hi90,
                 "ci95_lo": lo95, "ci95_hi": hi95})
    for r in rows:
        r["verdict_vs_delta"] = stats.five_state((r["ci90_lo"], r["ci90_hi"]), (r["ci95_lo"], r["ci95_hi"]), DELTA)
        r["delta"] = DELTA
        r["share_case_I_early"] = float(y[early].mean())
        r["share_case_I_rest"] = float(y[~early].mean())
        r["n_cells_early"] = int(early.sum())
        r["n_cells_rest"] = int((~early).sum())
        r["n_clusters"] = int(len(np.unique(labels)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use every unit (paper configuration)")
    step_full, step_run = config.EXP10_STEP_FULL, config.EXP10_STEP_RUN
    step = step_full if ap.parse_args().full else step_run
    frames = [chain_cells(t, step) for t in config.CHAINS]
    df = pd.concat(frames, ignore_index=True)
    out = {"unit_step": step, "unit_step_paper": step_full, "pairs": PAIRS, **share_stats(df),
           "earliest_arm": {k: v for k, v in share_stats(df[df.early]).items() if k in ("n_cells", "share_sharp_equals_conservative", "share_case_I")}}
    by_chain = pd.DataFrame([{"chain": ch, **{k: v for k, v in share_stats(g).items()
                                             if k in ("n_cells", "share_sharp_equals_conservative", "share_case_I", "share_case_II",
                                                      "share_case_III", "case_I_gap_median", "z_star_above_top_strike_share",
                                                      "lower_gap_median", "lower_coincident_share")}}
                             for ch, g in df.groupby("chain")])
    by_chain.to_csv("results/exp10_by_chain.csv", index=False)
    tbias = pd.DataFrame(time_bias(df))
    tbias.to_csv("results/exp10_time_bias.csv", index=False)
    with open("results/exp10_summary.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    print(tbias.to_string())


if __name__ == "__main__":
    main()
