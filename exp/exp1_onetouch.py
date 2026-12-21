"""Exp 1: one-touch superhedge executed on realised daily paths: shortfall distribution and criteria (paper Sec. 5.1).

Run: python -m exp.exp1_onetouch
"""

import json

import numpy as np
import pandas as pd

from src import config, hedge, stats

QS = (0.5, 0.75, 0.9, 0.95)


def premium_stats(x: np.ndarray) -> dict[str, float]:
    return {f"p{int(q * 100)}": float(np.quantile(x, q)) for q in QS}


def pooled_stat_fn(ep: pd.DataFrame):
    sp = ep["shortfall_prem"].to_numpy()
    sh = ep["shortfall"].to_numpy()
    zero = (sh == 0).astype(float)
    gap = hedge.touch_gap(ep).to_numpy()
    clean = ((sh == 0) & (gap <= 0)).astype(float)
    over = ((sh == 0) & (gap > 0)).astype(float)

    def f(idx: np.ndarray) -> np.ndarray:
        return np.array([*(np.quantile(sp[idx], q) for q in QS), np.quantile(sh[idx], 0.9), stats.es(sh[idx]),
                         zero[idx].mean(), clean[idx].mean(), over[idx].mean()])
    return f


def main() -> None:
    df = hedge.load_episodes()
    ep = hedge.touched_panel(df)
    bench = hedge.benchmark_sample(ep)
    ok = hedge.upper_bound_check(ep)
    print("episodes (cells)", len(df), "touched", int(df.touched.sum()), "closed touched", len(ep),
          "dropped (no synthetic forward)", int((df.touched & df.shortfall.isna()).sum()),
          "benchmark", len(bench), "clusters", ep.cluster.nunique(), "bound holds", ok.mean())
    assert ok.all(), "shortfall exceeds lambda*max(0,d)"

    names = ["p50", "p75", "p90", "p95", "payoff_p90", "payoff_ES10", "zero_share", "clean_crossing_share", "overhedged_share"]
    out: dict = {"n_cells": len(df), "n_touched_closed": len(ep), "n_benchmark": len(bench),
                 "n_dropped": int((df.touched & df.shortfall.isna()).sum()), "n_clusters": int(ep.cluster.nunique()),
                 "bound_holds_share": float(ok.mean())}
    rows = []
    for label, sub in [("pooled", ep), ("pooled_benchmark", bench)]:
        f = pooled_stat_fn(sub)
        est = f(np.arange(len(sub)))
        reps = stats.cluster_bootstrap(sub["cluster"].to_numpy(), f)
        lo, hi = stats.percentile_ci(reps)
        for n, e, l, h in zip(names, est, lo, hi):
            rows.append({"sample": label, "stat": n, "estimate": e, "ci90_lo": l, "ci90_hi": h})
    pd.DataFrame(rows).to_csv("results/exp1_pooled.csv", index=False)

    chain_rows = []
    for ch, sub in ep.groupby("chain"):
        q = premium_stats(sub["shortfall_prem"].to_numpy())
        chain_rows.append({"chain": ch, "episodes": len(sub), "clusters": sub.cluster.nunique(),
                           "kish_clusters": stats.kish_effective_clusters(sub.cluster.to_numpy()), **q,
                           "payoff_p90": float(np.quantile(sub.shortfall, 0.9)),
                           "payoff_ES10": stats.es(sub.shortfall.to_numpy()),
                           "zero_share": float((sub.shortfall == 0).mean()),
                           "median_le_10pct": q["p50"] <= config.MEDIAN_CRITERION,
                           "p90_le_10pct": q["p90"] <= config.P90_CRITERION})
    pd.DataFrame(chain_rows).to_csv("results/exp1_by_chain.csv", index=False)

    bar = []
    for (side, b), sub in ep.groupby(["side", "b"]):
        bar.append({"side": side, "b": b, "episodes": len(sub),
                    "p90_premium": float(np.quantile(sub.shortfall_prem, 0.9)),
                    "p90_payoff": float(np.quantile(sub.shortfall, 0.9))})
    pd.DataFrame(bar).to_csv("results/exp1_by_barrier.csv", index=False)

    sens = hedge.cheapest_of_three(ep)
    f = pooled_stat_fn(sens)
    out["cheapest_of_three"] = dict(zip(names, map(float, f(np.arange(len(sens))))))
    json.dump(out, open("results/exp1_summary.json", "w"), indent=2)
    print(json.dumps(out, indent=2))
    print(pd.read_csv("results/exp1_pooled.csv").to_string())
    print(pd.read_csv("results/exp1_by_chain.csv").to_string())
    print(pd.read_csv("results/exp1_by_barrier.csv").to_string())


if __name__ == "__main__":
    main()
