"""Exp 7: spot-envelope repricing, worst-case constant barrier for a spot-barrier exposure (paper Sec. 5.3).

Run: python -m exp.exp7_envelope [--full]
"""

import argparse
import json

import numpy as np
import pandas as pd

from src import config, decomposition, envelope, hedge, pipeline, stats

N_BOOT_PAPER = config.N_BOOT_PAPER  # bootstrap replicates of the paper (paper Sec. 5.1)
N_BOOT_RUN = config.N_BOOT_RUN  # bootstrap replicates of the default run (not specified in the paper)
KEYS = ["chain", "expiry", "pricing_day", "side", "b"]
COLS = ["premium_ratio_median", "premium_ratio_mean", "p90_prem_env", "p90_prem_base", "zero_share_env",
        "zero_share_base", "es10_env", "es10_base"]


def gate_check(units: list, cells: pd.DataFrame) -> dict[str, float]:
    """Baseline columns of the envelope cells against hedge.build_episodes (the envelope switched off)."""
    base = hedge.build_episodes(units)
    m = cells.merge(base, on=KEYS, suffixes=("", "_ref"))
    both_nan = m["shortfall_0"].isna() & m["shortfall_ref"].isna()
    d_short = np.where(both_nan, 0.0, np.abs(m["shortfall_0"] - m["shortfall_ref"]))
    return {"n_cells": len(m), "max_abs_pi": float(np.abs(m["pi_0"] - m["pi_ref"]).max()),
            "max_abs_lam": float(np.abs(m["lam_0"] - m["lam_ref"]).max()),
            "max_abs_shortfall": float(np.nanmax(d_short)),
            "n_nan_mismatch": int((m["shortfall_0"].isna() != m["shortfall_ref"].isna()).sum())}


def pooled_stat(bench: pd.DataFrame):
    """Vector statistic (see COLS) of the benchmark sample, evaluated on a resampled row index."""
    ratio, pe, pb = bench["premium_ratio"].to_numpy(), bench["shortfall_prem"].to_numpy(), bench["shortfall_prem_0"].to_numpy()
    se, sb = bench["shortfall"].to_numpy(), bench["shortfall_0"].to_numpy()

    def f(idx: np.ndarray) -> np.ndarray:
        return np.array([np.median(ratio[idx]), ratio[idx].mean(), np.quantile(pe[idx], 0.9), np.quantile(pb[idx], 0.9),
                         (se[idx] == 0).mean(), (sb[idx] == 0).mean(), stats.es(se[idx]), stats.es(sb[idx])])
    return f


def timing_stats(bench: pd.DataFrame) -> dict[str, float]:
    """Timing share over positive-gap episodes of the enveloped hedge (barrier beta) and of the baseline (barrier b)."""
    out = {}
    views = {"env": bench.assign(b=bench["beta"]), "base": bench.assign(lam=bench["lam_0"], S_c=bench["S_c_0"], F_s=bench["F_s_0"])}
    for name, v in views.items():
        parts = decomposition.decompose(v)
        pos = (parts["lam_d"] > 0).to_numpy()
        share = decomposition.timing_share(parts)
        out[f"timing_share_median_{name}"] = float(np.nanmedian(share[pos]))
        out[f"timing_share_amount_weighted_{name}"] = decomposition.amount_weighted_share(
            parts["timing"].to_numpy()[pos], parts["basis"].to_numpy()[pos])
        out[f"n_positive_gap_{name}"] = int(pos.sum())
    return out


def group_row(bench: pd.DataFrame, cells: pd.DataFrame, n_boot: int) -> dict:
    """All exp-7 statistics of one group."""
    f = pooled_stat(bench)
    est = f(np.arange(len(bench)))
    reps = stats.cluster_bootstrap(bench["cluster"].to_numpy(), f, n_boot)
    lo, hi = stats.percentile_ci(reps)
    row = {"n_benchmark": len(bench), "n_clusters": int(bench["cluster"].nunique())}
    row.update(dict(zip(COLS, map(float, est))))
    for i, c in enumerate(COLS):
        row[f"{c}_ci90_lo"], row[f"{c}_ci90_hi"] = float(lo[i]), float(hi[i])
    row.update(timing_stats(bench))
    trig = cells[cells["trig"] & cells["F_s"].notna()]
    false = trig[~trig["event"]]
    row.update({
        "n_cells": len(cells), "trigger_at_pricing_share": float(cells["trigger_at_pricing"].mean()),
        "x0_differs_from_one_share": float((cells["beta"] != cells["b"]).mean()),
        "n_env_triggered": len(trig), "false_trigger_share": float(len(false) / len(trig)),
        "false_trigger_mean_shortfall": float(false["false_shortfall"].mean()) if len(false) else float("nan"),
        "false_trigger_mean_shortfall_all_triggered": float(false["false_shortfall"].sum() / len(trig)),
        "event_without_trigger": int((cells["event"] & ~cells["trig"]).sum()),
        "premium_env_ge_base_share": float((bench["pi"] >= bench["pi_0"] - 1e-12).mean())})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's bootstrap replicate count")
    n_boot = N_BOOT_PAPER if ap.parse_args().full else N_BOOT_RUN

    parts, gates = [], []
    for ch in config.CHAINS:
        units, _ = pipeline.build_ticker_panel(ch)
        cells = envelope.build_envelope_cells(units)
        gates.append(gate_check(units, cells))
        parts.append(cells)
        print(ch, "units", len(units), "cells", len(cells), flush=True)
    cells = pd.concat(parts, ignore_index=True)
    bench = envelope.benchmark_cells(cells)
    gate = {k: (max(g[k] for g in gates) if k.startswith("max") else sum(g[k] for g in gates)) for k in gates[0]}
    assert gate["max_abs_pi"] == 0 and gate["max_abs_shortfall"] == 0 and gate["n_nan_mismatch"] == 0, gate

    rows, masks_b = [], decomposition.group_masks(bench)
    for name, m in decomposition.group_masks(cells).items():
        mb = masks_b[name]
        rows.append({"group": name, **group_row(bench[mb].reset_index(drop=True), cells[m], n_boot)})
    out_df = pd.DataFrame(rows)
    out_df.to_csv("results/exp7_envelope_by_group.csv", index=False)

    by_chain = []
    for ch, sub in bench.groupby("chain"):
        by_chain.append({"chain": ch, "n_benchmark": len(sub), "premium_ratio_median": float(sub["premium_ratio"].median()),
                         "p90_prem_env": float(np.quantile(sub["shortfall_prem"], 0.9)),
                         "p90_prem_base": float(np.quantile(sub["shortfall_prem_0"], 0.9)),
                         "es10_env": stats.es(sub["shortfall"].to_numpy()), "es10_base": stats.es(sub["shortfall_0"].to_numpy())})
    pd.DataFrame(by_chain).to_csv("results/exp7_envelope_by_chain.csv", index=False)

    summary = {"n_cells": len(cells), "n_benchmark": len(bench), "n_boot": n_boot, "index_groups_available": False,
               "gate_envelope_off_vs_baseline": gate, "envelope_barrier_convention": {
                   "upper": "b*min(1, 1/x0)", "lower": "b*max(1, 1/x0)"}}
    json.dump(summary, open("results/exp7_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    pd.set_option("display.width", 250)
    print(out_df.T.to_string())
    print(pd.read_csv("results/exp7_envelope_by_chain.csv").to_string())


if __name__ == "__main__":
    main()
