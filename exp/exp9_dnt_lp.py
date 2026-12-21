"""Exp 9: two finite-strike routes to the DNT upper bound: closed form vs capped LP, repairs, nesting, cost (paper Sec. 6).

Run: python -m exp.exp9_dnt_lp [--full]
"""

import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")  # single-threaded solver: the machine is shared

import numpy as np
import pandas as pd

from src import config, dnt, dnt_lp, dnt_panel, pipeline, stats

METHODS = ["support", "l1", "linf"]  # chain repairs (paper Sec. 6, S5)
PAPER_RAW_NESTED = 0.543  # share of raw cells where the closed form lies below the LP (paper Sec. 6)
PAPER_SPEARMAN = 0.864  # Spearman(raw violation, repair) (paper Sec. 6, pre-registered threshold 0.3)
PAPER_AGREE = (0.968, 0.970)  # closed form and LP agree on this share of repaired cells (paper S9.3)
PAPER_BS = 0.861  # share of cells with Black-Scholes price at or below the LP bound (paper Sec. 6)
PAPER_COST = (96, 133, 30483)  # negative upper bounds, inversions, cells under one tick of cost (paper Sec. 6)
PAPER_CONSISTENCY = (42, 26253)  # lower > upper violations before tolerance / cells (paper Sec. 6)
EQUAL_TOL = 1e-12  # tolerance for strict inequalities between bounds (forward units; not specified in the paper)


def consistency_tolerance(cell: dnt_panel.Cell) -> float:
    """Tolerance 2 * tick * max_K 1/|K - barrier| in forward units (paper Sec. 6)."""
    gaps = np.minimum(np.abs(cell.k - cell.b), np.abs(cell.k - cell.bb))
    return config.NESTING_TOL_FACTOR * config.TICK / cell.scale / float(gaps.min())


def cell_record(cell: dnt_panel.Cell) -> dict:
    """All bounds of one cell with unlisted barriers: raw and repaired closed forms and programs, cost arm, BS."""
    a = dnt.check_assumption_a(cell.k, cell.c, cell.b, cell.bb)
    rec: dict = {"chain": cell.unit.underlying, "cluster": cell.cluster, "A": a.holds,
                 "free": dnt_lp.no_arbitrage_slack(cell.k, cell.c) >= -EQUAL_TOL, "bs": dnt_panel.black_scholes_dnt(cell)}
    lp = dnt_lp.solve_dnt_lp(cell.k, cell.c, cell.b, cell.bb)
    rec.update(lp_raw=lp.value, cap_raw=lp.cap_binds, status_raw=lp.status,
               dom_raw=dnt_lp.dominance_slack(lp.positions, cell.k, cell.b, cell.bb) if lp.status == 0 else np.nan)
    rec["closed_raw"] = dnt.upper_bound(cell.k, cell.c, cell.b, cell.bb) if a.holds else np.nan
    rec["lower_raw"] = dnt.lower_bound(cell.k, cell.c, cell.b, cell.bb)
    rec["tol"] = consistency_tolerance(cell)
    h = config.DNT_COST_TICKS * config.TICK / cell.scale
    cost = dnt_lp.solve_dnt_lp(cell.k, cell.c, cell.b, cell.bb, option_cost=h)
    rec.update(lp_cost=cost.value, status_cost=cost.status,
               lower_cost=dnt.lower_bound(cell.k, cell.c, cell.b, cell.bb, option_cost=h))
    for m in METHODS:
        rep = dnt_lp.repair_curve(cell.k, cell.c, m)
        size_max, size_l1 = dnt_lp.repair_size(cell.c, rep)
        r = dnt_lp.solve_dnt_lp(cell.k, rep, cell.b, cell.bb)
        rec.update({f"size_{m}": size_max, f"sizel1_{m}": size_l1, f"lp_{m}": r.value, f"cap_{m}": r.cap_binds,
                    f"status_{m}": r.status, f"free_{m}": dnt_lp.no_arbitrage_slack(cell.k, rep) >= -EQUAL_TOL,
                    f"dom_{m}": dnt_lp.dominance_slack(r.positions, cell.k, cell.b, cell.bb) if r.status == 0 else np.nan,
                    f"closed_{m}": dnt.upper_bound(cell.k, rep, cell.b, cell.bb) if a.holds else np.nan})
    return rec


def chain_records(ticker: str, step: int) -> tuple[pd.DataFrame, int, int]:
    """Records of one chain; returns (records, cells computed, cells skipped for a listed barrier)."""
    units, _ = pipeline.build_ticker_panel(ticker)
    rows, skipped = [], 0
    for cell in dnt_panel.iter_cells(units, step):
        if cell.listed_barrier:
            skipped += 1
            continue
        row = cell_record(cell)
        row.update(year=cell.unit.pricing_day.year, scale=cell.scale)
        rows.append(row)
    return pd.DataFrame(rows), len(rows), skipped


def nesting_table(df: pd.DataFrame) -> pd.DataFrame:
    """Closed form <= LP on the common cells (A holds, barriers unlisted, both values defined), by arm."""
    rows = []
    for arm, lp_col, cl_col in [("raw", "lp_raw", "closed_raw")] + [(m, f"lp_{m}", f"closed_{m}") for m in METHODS]:
        com = df[df["A"] & df[lp_col].notna() & df[cl_col].notna()]
        viol = (com[cl_col] - com[lp_col]).clip(lower=0.0)
        bad = viol > config.DNT_NEST_TOL
        agree = (com[cl_col] - com[lp_col]).abs() <= config.DNT_AGREE_TOL
        allc = df[df[lp_col].notna()]
        rows.append({"arm": arm, "n_cells_lp": len(allc), "n_common": len(com),
                     "nested_share": float(1.0 - bad.mean()), "n_violations": int(bad.sum()),
                     "max_violation": float(viol.max()), "median_violation_when_violated": float(viol[bad].median()) if bad.any() else 0.0,
                     "agree_share": float(agree.mean()), "cap_binds_share_all": float(allc[f"cap_{'raw' if arm == 'raw' else arm}"].mean()),
                     "cap_binds_share_common": float(com[f"cap_{'raw' if arm == 'raw' else arm}"].mean()),
                     "paper_nested_share": PAPER_RAW_NESTED if arm == "raw" else 1.0})
    return pd.DataFrame(rows)


def repair_table(df: pd.DataFrame) -> pd.DataFrame:
    """Repair size in ticks over the cells a repair changes (maximum and summed absolute price change)."""
    rows = []
    for m in METHODS:
        for kind, col in [("max", f"size_{m}"), ("sum", f"sizel1_{m}")]:
            ticks = df[col] * df["scale"] / config.TICK
            ch = ticks[ticks > 1e-9]
            rows.append({"method": m, "measure": kind, "n_cells": len(df), "n_changed": len(ch),
                         "median_ticks": float(ch.median()), "p90_ticks": float(ch.quantile(0.9)),
                         "max_ticks": float(ch.max()), "share_free_after": float(df[f"free_{m}"].mean())})
    return pd.DataFrame(rows)


def spearman_rows(df: pd.DataFrame) -> list[dict]:
    """Spearman between the raw nesting violation and the repair size on violated cells, cluster-bootstrap CI."""
    com = df[df["A"] & df["lp_raw"].notna() & df["closed_raw"].notna()]
    viol = (com["closed_raw"] - com["lp_raw"])
    sub = com[viol > config.DNT_NEST_TOL]
    v = (sub["closed_raw"] - sub["lp_raw"]).to_numpy()
    out = []
    for m in METHODS:
        size = sub[f"size_{m}"].to_numpy()
        est = stats.spearman(v, size)
        reps = stats.cluster_bootstrap(sub["cluster"].to_numpy(), lambda i: stats.spearman(v[i], size[i]),
                                       config.DNT_LP_BOOT)
        lo, hi = stats.percentile_ci(reps)
        out.append({"repair": m, "n_cells": len(sub), "n_clusters": int(sub["cluster"].nunique()), "spearman": est,
                    "ci90_lo": float(lo), "ci90_hi": float(hi), "threshold": config.SPEARMAN_THRESHOLD,
                    "passes": bool(est >= config.SPEARMAN_THRESHOLD and lo > 0), "paper_spearman": PAPER_SPEARMAN})
    return out


def consistency_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Lower <= upper on (A) cells, with and without the tolerance, all and on raw chains free of arbitrage."""
    rows = []
    a = df[df["A"]]
    for scope, sub in [("A_cells", a), ("A_cells_arbitrage_free_raw_chain", a[a["free"]])]:
        gap = sub["lower_raw"] - sub["closed_raw"]
        rows.append({"scope": scope, "n_cells": len(sub), "violations_before_tolerance": int((gap > EQUAL_TOL).sum()),
                     "violations_after_tolerance": int((gap > sub["tol"]).sum()),
                     "median_tolerance": float(sub["tol"].median()),
                     "paper_before": PAPER_CONSISTENCY[0], "paper_cells": PAPER_CONSISTENCY[1], "paper_after": 0})
    return pd.DataFrame(rows)


def cost_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Negative upper bounds and lower > upper inversions with one tick of cost per option contract, by chain."""
    d = df[df["lp_cost"].notna()].copy()
    d["neg"] = d["lp_cost"] < -EQUAL_TOL
    d["inv"] = d["lower_cost"] > d["lp_cost"] + EQUAL_TOL
    d["anomaly"] = d["neg"] | d["inv"]
    d["linf_over_tick"] = d["size_linf"] * d["scale"] / config.TICK > config.DNT_COST_TICKS
    rows = []
    for ch, g in [*d.groupby("chain"), ("pooled", d)]:
        an = g[g["anomaly"]]
        rows.append({"chain": ch, "n_cells": len(g), "n_negative_upper": int(g["neg"].sum()),
                     "n_inversions": int(g["inv"].sum()), "n_anomalies_with_linf_repair_le_cost": int((~an["linf_over_tick"]).sum()),
                     "n_cells_linf_repair_over_cost": int(g["linf_over_tick"].sum()),
                     "paper_negative": PAPER_COST[0] if ch == "pooled" else np.nan,
                     "paper_inversions": PAPER_COST[1] if ch == "pooled" else np.nan,
                     "paper_cells": PAPER_COST[2] if ch == "pooled" else np.nan})
    return pd.DataFrame(rows)


def bs_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Share of cells with the flat-volatility Black-Scholes DNT price at or below the program's upper bound."""
    rows = []
    for arm, col in [("raw", "lp_raw")] + [(m, f"lp_{m}") for m in METHODS]:
        d = df[df["bs"].notna() & df[col].notna()]
        rows.append({"arm": arm, "n_cells": len(d), "share_bs_le_upper": float((d["bs"] <= d[col] + EQUAL_TOL).mean()),
                     "paper_share": PAPER_BS, "frozen_expectation": 0.99})
    return pd.DataFrame(rows)


def by_chain_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Per-chain nesting, agreement and cap shares on the common cells (raw and L-infinity repaired chain)."""
    rows = []
    for ch, g in df.groupby("chain"):
        row = {"chain": ch, "n_cells": len(g), "n_A": int(g["A"].sum())}
        for arm, lp_col, cl_col in [("raw", "lp_raw", "closed_raw"), ("linf", "lp_linf", "closed_linf")]:
            com = g[g["A"] & g[lp_col].notna() & g[cl_col].notna()]
            row[f"nested_share_{arm}"] = float(((com[cl_col] - com[lp_col]) <= config.DNT_NEST_TOL).mean()) if len(com) else np.nan
            row[f"agree_share_{arm}"] = float(((com[cl_col] - com[lp_col]).abs() <= config.DNT_AGREE_TOL).mean()) if len(com) else np.nan
            row[f"cap_binds_share_{arm}"] = float(g[f"cap_{arm}"].mean())
        row["median_repair_linf_ticks"] = float((g["size_linf"] * g["scale"] / config.TICK).median())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="use every unit (paper configuration)")
    args = parser.parse_args()
    step = config.DNT_LP_FULL_STEP if args.full else config.DNT_LP_RUN_STEP
    t0 = time.time()
    parts, n_done, n_skip = [], 0, 0
    for ticker in config.CHAINS:
        rec, n, s = chain_records(ticker, step)
        parts.append(rec)
        n_done += n
        n_skip += s
    df = pd.concat(parts, ignore_index=True)
    elapsed = time.time() - t0

    nest, rep, cons, cost, bs, chain = (nesting_table(df), repair_table(df), consistency_rows(df), cost_rows(df),
                                        bs_rows(df), by_chain_rows(df))
    sp = pd.DataFrame(spearman_rows(df))
    for name, tab in [("nesting", nest), ("repair", rep), ("consistency", cons), ("cost", cost), ("bs", bs),
                      ("by_chain", chain), ("spearman", sp)]:
        tab.to_csv(f"results/exp9_{name}.csv", index=False)
    dom = {c: float(df[c].min()) for c in ["dom_raw", *[f"dom_{m}" for m in METHODS]]}
    summary = {"step": step, "full": args.full, "unit_fraction": 1.0 / step, "cells_computed": n_done,
               "cells_skipped_listed_barrier": n_skip, "runtime_seconds": elapsed,
               "estimated_full_runtime_seconds": elapsed * step, "solver": "scipy.optimize.linprog method=highs",
               "lp_cap": config.LP_CAP, "min_dominance_slack": dom,
               "lp_not_optimal": {c: int((df[c] != 0).sum()) for c in ["status_raw", "status_cost", *[f"status_{m}" for m in METHODS]]},
               "paper": {"raw_nested": PAPER_RAW_NESTED, "spearman": PAPER_SPEARMAN, "agree": PAPER_AGREE, "bs": PAPER_BS,
                         "cost": PAPER_COST, "consistency": PAPER_CONSISTENCY}}
    with open("results/exp9_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for tab in (nest, rep, sp, cons, cost, bs):
        print(tab.round(5).to_string(), "\n")
    print(json.dumps({k: summary[k] for k in ["step", "cells_computed", "runtime_seconds", "estimated_full_runtime_seconds"]}))


if __name__ == "__main__":
    main()
