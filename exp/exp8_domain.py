"""Exp 8: domain of the finite-strike double-no-touch theorem, Assumption (A) and the continuity premise (paper Sec. 6).

Run: python -m exp.exp8_domain
"""

import json

import numpy as np
import pandas as pd

from src import config, dnt, dnt_panel, pipeline, stats

PAPER_POOLED_A = 0.729  # pooled share of cells with (A) (paper Sec. 6)
PAPER_EARLY_A, PAPER_LATE_A = 0.242, 0.777  # pooled (A) share 2015-2019 and from 2020 (paper Sec. 6)
PAPER_GAP_SHARE = 0.293  # pooled share of (A) cells with a gap day (paper Sec. 6 / S5.22)
PAPER_CHANGE_SHARE = 0.0027  # share of (A) cells where replacing the bound by T1 changes it (paper S5.22)
LATE_FIRST_YEAR = config.EARLY_LAST_YEAR + 1  # first pricing year of the late period (paper: 2020)
T1_TOL = 1e-12  # numerical tolerance when comparing the terms of the minimum (forward units; not specified in the paper)


def chain_records(ticker: str) -> pd.DataFrame:
    """Per-cell clause, grid and continuity records of one chain (kept in memory only)."""
    units, _ = pipeline.build_ticker_panel(ticker)
    rows = []
    for cell in dnt_panel.iter_cells(units):
        a = dnt.check_assumption_a(cell.k, cell.c, cell.b, cell.bb)
        lower_f, upper_f, between_f, price_f = dnt.failure_clauses(a)
        row = {"chain": ticker, "cluster": cell.cluster, "year": cell.unit.pricing_day.year, "b": cell.b,
               "A": a.holds, "fail_lower": lower_f, "fail_upper": upper_f, "fail_between": between_f,
               "fail_price": price_f, "n_strikes": len(cell.k), "n_between": cell.n_between,
               "listed": cell.listed_barrier, "gap": np.nan, "t1_min": np.nan, "t1_changes": np.nan}
        if a.holds and not row["listed"]:
            terms = dnt.upper_terms(cell.k, cell.c, cell.b, cell.bb)
            row["gap"] = dnt_panel.has_gap_day(cell.unit, cell.b, cell.bb)
            row["t1_min"] = terms.t1 <= min(terms.h2, terms.h3) + T1_TOL
            row["t1_changes"] = terms.value < terms.t1 - T1_TOL
        rows.append(row)
    return pd.DataFrame(rows)


def share_row(df: pd.DataFrame) -> dict:
    """Share of (A) cells with a wild cluster interval, the clause failure shares and the grid medians."""
    a = df["A"].to_numpy(dtype=float)
    mean, lo, hi = stats.wild_cluster_ci(a, df["cluster"].to_numpy(), config.CI_LEVEL, config.DNT_WILD_BOOT)
    fail = df[~df["A"]]
    row = {"n_cells": len(df), "n_clusters": int(df["cluster"].nunique()), "share_A": mean, "ci90_lo": lo,
           "ci90_hi": hi, "n_fail": len(fail),
           "median_strikes": float(df["n_strikes"].median()), "median_between": float(df["n_between"].median())}
    for name in ("lower", "upper", "between", "price"):
        row[f"fail_{name}_share"] = float(fail[f"fail_{name}"].mean()) if len(fail) else float("nan")
    return row


def continuity_row(df: pd.DataFrame) -> dict:
    """Gap-day audit and T1 role on the (A) cells with unlisted barriers."""
    aa = df[df["A"] & ~df["listed"]]
    gap = aa["gap"].astype(bool)
    n_gap = int(gap.sum())
    return {"n_A_unlisted": len(aa), "n_A_listed_barrier": int((df["A"] & df["listed"]).sum()),
            "gap_share": float(gap.mean()) if len(aa) else float("nan"),
            "t1_min_share": float(aa["t1_min"].astype(bool).mean()) if len(aa) else float("nan"),
            "n_gap": n_gap, "n_t1_changes_gap": int((aa["t1_changes"].astype(bool) & gap).sum()),
            "t1_change_share_of_gap": float((aa["t1_changes"].astype(bool) & gap).sum() / n_gap) if n_gap else float("nan"),
            "t1_change_share_of_A": float((aa["t1_changes"].astype(bool) & gap).sum() / len(aa)) if len(aa) else float("nan")}


def main() -> None:
    df = pd.concat([chain_records(t) for t in config.CHAINS], ignore_index=True)
    by_chain = pd.DataFrame([{"chain": t, **share_row(g), **continuity_row(g)} for t, g in df.groupby("chain")])
    by_chain = by_chain.set_index("chain").loc[config.CHAINS].reset_index()
    pooled = pd.DataFrame([{"scope": "pooled", **share_row(df), **continuity_row(df)}])

    df["period"] = np.where(df["year"] <= config.EARLY_LAST_YEAR, "early", "late")
    early_counts = df[df["period"] == "early"].groupby("chain").size()
    focus = str(early_counts.idxmax())
    period_rows = []
    for scope, sub in [("pooled", df), (focus, df[df["chain"] == focus])]:
        for per, g in sub.groupby("period"):
            period_rows.append({"scope": scope, "period": per, **share_row(g)})
    period = pd.DataFrame(period_rows)
    by_chain.to_csv("results/exp8_by_chain.csv", index=False)
    pooled.to_csv("results/exp8_pooled.csv", index=False)
    period.to_csv("results/exp8_period.csv", index=False)

    early = df[df["period"] == "early"]
    summary = {
        "n_cells": len(df), "n_units_cells_per_pair": {str(b): int((df["b"] == b).sum()) for b in config.LOWER_BARRIERS},
        "pooled_share_A": float(pooled["share_A"].iloc[0]), "paper_pooled_share_A": PAPER_POOLED_A,
        "by_chain_min": [by_chain.loc[by_chain["share_A"].idxmin(), "chain"], float(by_chain["share_A"].min())],
        "by_chain_max": [by_chain.loc[by_chain["share_A"].idxmax(), "chain"], float(by_chain["share_A"].max())],
        "early_period": f"pricing years up to {config.EARLY_LAST_YEAR}", "focus_chain": focus,
        "focus_chain_share_of_early_cells": float(early_counts.max() / len(early)),
        "paper_early_late_share_A": [PAPER_EARLY_A, PAPER_LATE_A],
        "paper_gap_share": PAPER_GAP_SHARE, "paper_t1_change_share": PAPER_CHANGE_SHARE,
        "paper_fail_shares": {"lower": 0.609, "upper": 0.574, "between": 0.029, "price": 0.0},
        "ci_level": config.CI_LEVEL, "wild_boot": config.DNT_WILD_BOOT,
    }
    with open("results/exp8_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    pd.set_option("display.width", 250)
    print(pooled.T)
    print(by_chain[["chain", "n_cells", "share_A", "ci90_lo", "ci90_hi", "gap_share", "t1_min_share"]])
    print(period[["scope", "period", "n_cells", "share_A", "ci90_lo", "ci90_hi", "median_strikes", "median_between"]])


if __name__ == "__main__":
    main()
