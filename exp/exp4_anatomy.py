"""Exp 4: anatomy of the one-touch shortfall tail, timing versus spot-forward basis (paper Sec. 5.3).

Run: python -m exp.exp4_anatomy [--full]
"""

import argparse
import json

import pandas as pd

from src import config, decomposition, hedge

N_BOOT_PAPER = config.N_BOOT_PAPER  # bootstrap replicates of the paper (paper Sec. 5.1)
N_BOOT_RUN = config.N_BOOT_RUN  # bootstrap replicates of the default run (not specified in the paper)
RANK_COLUMNS = ["shortfall_prem", "shortfall"]  # tail ranked by premium-unit (paper headline) and payoff-unit shortfall


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's bootstrap replicate count")
    n_boot = N_BOOT_PAPER if ap.parse_args().full else N_BOOT_RUN

    df = hedge.load_episodes()
    ep = hedge.touched_panel(df)
    gap = hedge.touch_gap(ep)
    pos = gap > 0
    eq = decomposition.shortfall_equals_bound(ep)
    eq_itm = decomposition.shortfall_equals_bound(ep, itm_only=True)
    print("touched closed", len(ep), "positive gap", int(pos.sum()), "shortfall == bound on positive gap", eq)

    masks = decomposition.group_masks(ep)
    rows, carry_rows = [], []
    for name, m in masks.items():
        sub = ep[m].reset_index(drop=True)
        for rank_col in RANK_COLUMNS:
            rows.append({"group": name, "rank_by": rank_col, **decomposition.tail_summary(sub, rank_col, n_boot=n_boot)})
        units = df[_unit_mask(df, name)]
        carry_rows.append({"group": name, **decomposition.carry_summary(sub),
                           **decomposition.forward_below_spot_share(units)})
    pd.DataFrame(rows).to_csv("results/exp4_tail_decomposition.csv", index=False)
    pd.DataFrame(carry_rows).to_csv("results/exp4_carry.csv", index=False)

    out = {"n_cells": len(df), "n_touched_closed": len(ep), "n_positive_gap": int(pos.sum()),
           "shortfall_equals_bound_share_positive_gap": eq,
           "shortfall_equals_bound_share_positive_gap_option_itm": eq_itm, "n_boot": n_boot,
           "index_groups_available": False, "groups": sorted(ep["group"].unique().tolist())}
    json.dump(out, open("results/exp4_summary.json", "w"), indent=2)
    print(json.dumps(out, indent=2))
    pd.set_option("display.width", 250)
    print(pd.read_csv("results/exp4_tail_decomposition.csv").T.to_string())
    print(pd.read_csv("results/exp4_carry.csv").T.to_string())


def _unit_mask(df: pd.DataFrame, name: str) -> pd.Series:
    """Cells of the full episode table belonging to the group label of ``decomposition.group_masks``."""
    if name == "all":
        return pd.Series(True, index=df.index)
    if name.startswith("side_"):
        return df["side"] == name[5:]
    g, s = name.rsplit("_", 1)
    return (df["group"] == g) & ((df["side"] == s) if s != "all" else True)


if __name__ == "__main__":
    main()
