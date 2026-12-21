"""Exp 13: uncertain-volatility band on the one-touch upper bound (paper S12.2).

Run: python -m exp.exp13_uvm            (UV_CELLS_RUN cells, UV_SUBSAMPLE_RUN subsample)
     python -m exp.exp13_uvm --full     (all cells, UV_SUBSAMPLE_PAPER-sized subsample; several hours)
"""

import argparse
import json
import time

import numpy as np
import pandas as pd

from src import config, pipeline, uvm, uvm_cells

STEPS_MAIN = config.UV_STEPS_PER_YEAR  # steps per year of every solved cell (paper S12.2)
STEPS_SUB = config.UV_STEPS_SUBSAMPLE  # extra steps per year of the subsample (paper S12.2)
FAIL_TOL = 1e-9  # a band bound above the comparator by more than this is a solver failure (paper S12.2)
CORRECTED_BARRIER = 1.10  # barrier whose grid is corrected (paper S12.2)


def evenly_spaced(n_total: int, n_pick: int) -> np.ndarray:
    """Deterministic indices spread evenly over range(n_total)."""
    if n_pick >= n_total:
        return np.arange(n_total)
    return np.unique(np.round(np.linspace(0, n_total - 1, n_pick)).astype(int))


def collect_cells() -> pd.DataFrame:
    """Static facts of every weekly cell, chain by chain (no PDE): band, margins, comparators, out-of-sample check."""
    rows = []
    grid = uvm.make_grid(np.log(config.UV_BARRIERS[0]))
    for chain in config.CHAINS:
        units, _ = pipeline.build_ticker_panel(chain)
        rv = uvm_cells.realised_vol(pipeline.load_bars(chain)["close"])
        last = rv.dropna().index[-1]
        for u, e2 in uvm_cells.weekly_cells(units):
            band = uvm_cells.vol_band(rv, u.pricing_day)
            if band is None:
                continue
            m_otm = uvm_cells.box_margin(u, grid, True)
            row = {"chain": chain, "pricing_day": u.pricing_day, "expiry": u.expiry, "band_lo": band[0], "band_hi": band[1],
                   "tau0": u.tau0, "margin_all": uvm_cells.box_margin(u, grid, False), "margin_otm": m_otm,
                   "half_ticks": uvm_cells.half_width(m_otm), "violated": np.nan}
            if e2 <= last:
                row["violated"] = float(uvm_cells.band_violated(rv, band, u.pricing_day, e2))
            for b in config.UV_BARRIERS:
                row[f"mf_otm_{b}"] = uvm_cells.model_free_bound(u, b, True)
                row[f"mf_all_{b}"] = uvm_cells.model_free_bound(u, b, False)
                row[f"mf_hi_{b}"] = uvm_cells.model_free_bound(u, b, True, row["half_ticks"])
            rows.append(row)
        print(chain, "cells", sum(r["chain"] == chain for r in rows), flush=True)
    return pd.DataFrame(rows)


def solve(u, row: pd.Series, b: float, step: float, n_steps: int) -> uvm.DualResult:
    """Dual bound of one cell at barrier b, grid step and n_steps time steps per year."""
    grid = uvm.make_grid(np.log(b), step)
    prob = uvm_cells.cell_problem(u, (row.band_lo, row.band_hi), grid, 1.0 / n_steps, row.half_ticks)
    return uvm.cutting_plane(prob, uvm_cells.start_multipliers(u, b, prob))


def solve_cells(cells: pd.DataFrame, run_idx: np.ndarray, sub_idx: set[int]) -> pd.DataFrame:
    """Solve the selected cells; one record per (cell, barrier, grid, steps per year)."""
    out = []
    sel = cells.iloc[run_idx]
    for chain, grp in sel.groupby("chain", sort=False):
        units, _ = pipeline.build_ticker_panel(chain)
        by_key = {(u.pricing_day, u.expiry): u for u in units}
        for idx, row in grp.iterrows():
            u = by_key[(row.pricing_day, row.expiry)]
            for b in config.UV_BARRIERS:
                grids = [("original", config.UV_GRID_STEP)]
                if b == CORRECTED_BARRIER and idx in sub_idx:
                    grids.append(("corrected", uvm.corrected_step(np.log(b), config.UV_BARRIER_OFFSET)))
                for name, step in grids:
                    for n in STEPS_MAIN + (STEPS_SUB if idx in sub_idx and name == "original" else []):
                        if name == "corrected" and n not in STEPS_MAIN:
                            continue
                        t0 = time.time()
                        r = solve(u, row, b, step, n)
                        out.append({"cell": idx, "chain": chain, "b": b, "grid": name, "n_steps": n, "value": r.value,
                                    "feasible": r.feasible, "converged": r.converged, "n_oracle": r.n_oracle,
                                    "seconds": time.time() - t0})
        print(chain, len(out), "records", flush=True)
    return pd.DataFrame(out)


def summarise(cells: pd.DataFrame, rec: pd.DataFrame) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Aggregate tables and the summary dictionary."""
    tabs: dict[str, pd.DataFrame] = {}
    summ: dict = {"cells_total": len(cells), "cells_paper": config.UV_CELLS_PAPER, "cells_solved": int(rec.cell.nunique()),
                  "subsample_cells": int(rec[rec.n_steps.isin(STEPS_SUB)].cell.nunique()),
                  "subsample_paper": config.UV_SUBSAMPLE_PAPER}
    summ["static_feasible_all_options_literal"] = float((cells.margin_all > uvm_cells.BOX_MARGIN_TICKS).mean())
    summ["static_feasible_otm_literal"] = float((cells.margin_otm > uvm_cells.BOX_MARGIN_TICKS).mean())
    summ["median_repair_half_ticks"] = float(cells.half_ticks.median())
    summ["median_margin_all_ticks"] = float(cells.margin_all.median())
    vio = cells.violated.dropna()
    summ["oos_violation"] = {"n_cells": int(len(vio)), "n_violated": int(vio.sum()), "share": float(vio.mean())}
    summ["oos_violation_by_chain"] = cells.dropna(subset=["violated"]).groupby("chain").violated.mean().to_dict()
    summ["band_median"] = [float(cells.band_lo.median()), float(cells.band_hi.median())]
    summ["paper_expected"] = {"feasible": "1,240 of 1,246", "narrowing_h0": "1.5-2.7%", "narrowing_daily_b1.05": "~5%",
                              "narrowing_daily_b1.10_corrected": "4.9%", "slopes": "1.23 / 1.27",
                              "oos_violation": "55.3% (657 of 1,187)"}

    full = rec[rec.grid == "original"].merge(cells.reset_index().rename(columns={"index": "cell"}), on=["cell", "chain"])
    full["mf_otm"] = np.where(full.b == 1.05, full["mf_otm_1.05"], full["mf_otm_1.1"])
    full["mf_all"] = np.where(full.b == 1.05, full["mf_all_1.05"], full["mf_all_1.1"])
    full["mf_hi"] = np.where(full.b == 1.05, full["mf_hi_1.05"], full["mf_hi_1.1"])
    full["literal"] = full.margin_otm > uvm_cells.BOX_MARGIN_TICKS
    ok = full.feasible & full.converged
    full["narrow"] = np.where(ok, 1 - full.value / full.mf_otm, np.nan)
    full["narrow_all"] = np.where(ok, 1 - full.value / full.mf_all, np.nan)
    full["fail"] = ok & (full.value > full.mf_otm + FAIL_TOL)
    full["fail_hi"] = ok & (full.value > full.mf_hi + FAIL_TOL)

    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "n_cells": len(g), "feasible_share": g.feasible.mean(), "converged_share": g.converged.mean(),
            "literal_boxes_share": g.literal.mean(), "median_value": g.value[g.feasible].median(),
            "median_mf_otm": g.mf_otm[g.feasible].median(), "median_narrowing": g.narrow.median(),
            "q25_narrowing": g.narrow.quantile(0.25), "q75_narrowing": g.narrow.quantile(0.75),
            "median_narrowing_vs_listed_calls": g.narrow_all.median(),
            "median_narrowing_literal_boxes": g.narrow[g.literal].median(), "n_literal_feasible": int((g.literal & g.feasible).sum()),
            "failures_above_mf": int(g.fail.sum()), "failures_above_mf_upper_box": int(g.fail_hi.sum()),
            "median_oracle_calls": g.n_oracle.median(), "median_seconds": g.seconds.median()})

    tabs["exp13_by_barrier"] = full.groupby(["b", "n_steps"]).apply(agg, include_groups=False).reset_index().assign(grid="original")
    by_chain = full[full.n_steps == STEPS_MAIN[0]].groupby(["chain", "b"]).apply(agg, include_groups=False).reset_index()
    tabs["exp13_by_chain"] = by_chain

    wide = full[full.feasible].pivot_table(index=["cell", "b"], columns="n_steps", values="value")
    sub = wide.dropna(subset=[STEPS_MAIN[0], STEPS_MAIN[1]] + STEPS_SUB) if STEPS_SUB else wide.dropna()
    mf = full.drop_duplicates(["cell", "b"]).set_index(["cell", "b"]).mf_otm
    conv, ext = [], []
    for b, g in sub.groupby(level="b"):
        steps = np.array([1.0 / n for n in [STEPS_MAIN[0]] + STEPS_SUB])
        ref = g[STEPS_MAIN[1]]
        slopes = [uvm_cells.convergence_slope(g.loc[i, [STEPS_MAIN[0]] + STEPS_SUB].to_numpy(), steps, ref.loc[i])
                  for i in g.index]
        conv.append({"b": b, "n_cells": len(g), "median_slope": float(np.nanmedian(slopes)),
                     "slope_if_order_half": float(np.polyfit(np.log(steps), np.log(steps**0.5 - (1 / STEPS_MAIN[1])**0.5), 1)[0]),
                     "slope_if_order_one": float(np.polyfit(np.log(steps), np.log(steps - 1 / STEPS_MAIN[1]), 1)[0])})
        mfb = mf.loc[g.index]
        for order in config.UV_EXTRAP_ORDERS:
            v0 = uvm_cells.extrapolate(g[STEPS_MAIN[0]], g[STEPS_MAIN[1]], 1 / STEPS_MAIN[0], 1 / STEPS_MAIN[1], order)
            nar = 1 - v0 / mfb
            ext.append({"b": b, "order": order, "n_cells": len(g), "median_narrowing_h0": float(nar.median()),
                        "q25": float(nar.quantile(0.25)), "q75": float(nar.quantile(0.75)),
                        "n_extrapolated_above_mf": int((v0 > mfb + FAIL_TOL).sum())})
        for n in STEPS_MAIN:
            ext.append({"b": b, "order": f"h=1/{n}", "n_cells": len(g), "median_narrowing_h0": float((1 - g[n] / mfb).median()),
                        "q25": float((1 - g[n] / mfb).quantile(0.25)), "q75": float((1 - g[n] / mfb).quantile(0.75)),
                        "n_extrapolated_above_mf": int((g[n] > mfb + FAIL_TOL).sum())})
    tabs["exp13_convergence"] = pd.DataFrame(conv)
    tabs["exp13_extrapolation"] = pd.DataFrame(ext)

    corr = rec[(rec.grid == "corrected")].merge(
        rec[(rec.grid == "original") & (rec.b == CORRECTED_BARRIER)], on=["cell", "n_steps", "b"], suffixes=("_c", "_o"))
    corr = corr.merge(full.drop_duplicates("cell")[["cell", "mf_otm_1.1"]], on="cell")
    cr = []
    for n, g in corr.groupby("n_steps"):
        ok2 = g.feasible_c & g.feasible_o
        cr.append({"n_steps": n, "n_cells": int(ok2.sum()),
                   "median_narrowing_corrected": float((1 - g.value_c / g["mf_otm_1.1"])[ok2].median()),
                   "median_narrowing_original": float((1 - g.value_o / g["mf_otm_1.1"])[ok2].median())})
    tabs["exp13_grid_correction"] = pd.DataFrame(cr)
    summ["solver_failures_total"] = int(full.fail.sum())
    summ["solver_failures_above_upper_box_mf"] = int(full.fail_hi.sum())
    summ["infeasible_band_records"] = int((~full.feasible).sum())
    summ["records"] = len(full)
    summ["total_solver_seconds"] = float(rec.seconds.sum())
    return summ, tabs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="paper configuration: all cells, subsample of UV_SUBSAMPLE_PAPER")
    args = ap.parse_args()
    cells = collect_cells()
    n_run = len(cells) if args.full else config.UV_CELLS_RUN
    n_sub = config.UV_SUBSAMPLE_PAPER if args.full else config.UV_SUBSAMPLE_RUN
    run_idx = evenly_spaced(len(cells), n_run)
    sub_idx = set(run_idx[evenly_spaced(len(run_idx), n_sub)].tolist())
    rec = solve_cells(cells, run_idx, sub_idx)
    summ, tabs = summarise(cells, rec)
    summ["full_run"] = bool(args.full)
    summ["cells_run_config"] = {"paper": config.UV_CELLS_PAPER, "executed": int(len(run_idx))}
    for name, df in tabs.items():
        df.to_csv(f"results/{name}.csv", index=False)
        print(name)
        print(df.round(4).to_string())
    json.dump(summ, open("results/exp13_summary.json", "w"), indent=2, default=float)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
