"""Exp 3: smile-consistent benchmark: delta hedge with the implied vol of the listed option nearest each barrier (paper Sec. 5.2).

Run: python -m exp.exp3_smile [--full]
"""

import argparse
import json

import numpy as np
import pandas as pd

from src import config, delta_hedge

N_BOOT_FULL = config.N_BOOT_PAPER  # bootstrap replicates of the paper (paper Sec. 4)
N_BOOT_RUN = config.N_BOOT_RUN  # bootstrap replicates of the default run (not specified in the paper beyond 2000)
GROUPS = {"held-out": config.CHAINS_HELDOUT, "seen": config.CHAINS_SEEN, "all twelve": config.CHAINS}  # paper Sec. 5.2 readings
PAPER = {"vol_ratio_median": 1.009, "vol_ratio_share_above": 0.660, "fallback_share": 0.013, "own_diff": (0.0080, -0.0156, 0.0321),
         "equal_diff": (-0.0370, -0.0581, -0.0133), "es10_model_free": 0.264, "es10_smile_own": 0.272,
         "es10_smile_equal": 0.227, "gap_median": 0.0639, "gap_removed": 0.115}  # paper values, Chinese data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help=f"use the paper's {N_BOOT_FULL} bootstrap replicates")
    n_boot = N_BOOT_FULL if ap.parse_args().full else N_BOOT_RUN
    ep, flat = delta_hedge.load_arms("flat")
    ep2, smile = delta_hedge.load_arms("smile")
    assert ep.index.equals(ep2.index) and (ep["pricing_day"] == ep2["pricing_day"]).all()
    ok = delta_hedge.valid_cells(ep, flat) & delta_hedge.valid_cells(ep, smile)
    touched = (ep["touched"] & ep["shortfall"].notna()).to_numpy() & ok
    ratio = (smile["sigma"] / flat["sigma"]).to_numpy()
    gap_smile, gap_flat = (ep["bound"] - smile["price"]).to_numpy(), (ep["bound"] - flat["price"]).to_numpy()

    rows, vol_rows, gap_rows = [], [], []
    for g, chains in GROUPS.items():
        gm = ep["chain"].isin(chains).to_numpy()
        m = ok & gm
        vol_rows.append({"group": g, "cells": int(m.sum()), "median_vol_ratio": float(np.median(ratio[m])),
                         "share_above_atm": float((ratio[m] > 1).mean()), "fallback_share": float(smile["fallback"][m].mean()),
                         "median_smile_vol": float(smile["sigma"][m].median()), "median_atm_vol": float(flat["sigma"][m].median())})
        med_smile, med_flat = float(np.median(gap_smile[m])), float(np.median(gap_flat[m]))
        gap_rows.append({"group": g, "cells": int(m.sum()), "median_gap_smile": med_smile, "median_gap_flat": med_flat,
                         "share_of_flat_gap_removed": 1.0 - med_smile / med_flat,
                         "median_smile_price": float(np.median(smile["price"][m])), "median_flat_price": float(np.median(flat["price"][m]))})
        t = touched & gm
        sub = ep[t]
        labels = sub["cluster"].to_numpy()
        for prem in ("equal", "own"):
            for arm_name, arm in (("smile", smile), ("flat", flat)):
                out = delta_hedge.arm_outcome(sub, arm[t], prem)
                rec = delta_hedge.diff_record(out["shortfall"].to_numpy(), sub["shortfall"].to_numpy(), labels, n_boot)
                rows.append({"group": g, "arm": arm_name, "premium": prem, "confirmatory": g == "held-out", **rec})
    diffs = pd.DataFrame(rows).rename(columns={"es_a": "es10_delta", "es_b": "es10_model_free", "diff": "es10_diff"})
    vols, gaps = pd.DataFrame(vol_rows), pd.DataFrame(gap_rows)
    diffs.to_csv("results/exp3_es10_diff.csv", index=False)
    vols.to_csv("results/exp3_vol_ratio.csv", index=False)
    gaps.to_csv("results/exp3_premium_gap.csv", index=False)
    summary = {"n_cells": len(ep), "n_usable_cells": int(ok.sum()), "n_benchmark_sample": int(touched.sum()),
               "n_boot": n_boot, "delta": config.DELTA_ES10, "paper_values_chinese_data": PAPER,
               "fallback_share_all_cells": float(smile["fallback"][ok].mean()),
               "etf_index_split": "not available: all twelve chains are ETF options"}
    json.dump(summary, open("results/exp3_summary.json", "w"), indent=2)
    pd.set_option("display.width", 250)
    for t in (diffs, vols, gaps):
        print(t.round(4).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
