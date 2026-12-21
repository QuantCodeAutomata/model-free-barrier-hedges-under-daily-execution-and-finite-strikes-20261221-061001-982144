"""Exp 2: Black-Scholes daily delta hedge vs the model-free one-touch superhedge on the same realised paths (paper Sec. 5.2).

Run: python -m exp.exp2_benchmark [--full]
"""

import argparse
import json

import numpy as np
import pandas as pd

from src import config, delta_hedge, hedge, stats

N_BOOT_FULL = config.N_BOOT_PAPER  # bootstrap replicates of the paper (paper Sec. 4)
N_BOOT_RUN = config.N_BOOT_RUN  # bootstrap replicates of the default run (not specified in the paper beyond 2000)
CVAR_LEVEL = 0.01  # tail fraction of the CVaR99 of the all-cell P&L block (paper Sec. 5.2)
GROUPS = {"held-out": config.CHAINS_HELDOUT, "seen": config.CHAINS_SEEN, "all twelve": config.CHAINS}  # paper Sec. 5.2 readings
PREMIUMS = ("equal", "own")  # equal premium (model-free bound) and own model price conventions (paper Sec. 5.2)
PAPER = {"equal_heldout": (-0.025, -0.049, 0.002), "own_heldout": (0.037, 0.012, 0.065), "gap_median": 0.074,
         "gap_share": 0.144, "mf_pnl": (0.103, 0.185), "own_pnl": (0.052, 0.277), "equal_pnl": (0.125, 0.209)}  # paper values, Chinese data


def group_masks(ep: pd.DataFrame) -> dict[str, np.ndarray]:
    return {g: ep["chain"].isin(chains).to_numpy() for g, chains in GROUPS.items()}


def es_difference_table(ep: pd.DataFrame, arm: pd.DataFrame, ok: np.ndarray, n_boot: int) -> pd.DataFrame:
    """ES10(delta) - ES10(model-free) on the benchmark sample per group, premium convention and model-free hedge."""
    touched = (ep["touched"] & ep["shortfall"].notna()).to_numpy() & ok
    chosen = hedge.cheapest_of_three(ep)
    rows = []
    for g, gm in group_masks(ep).items():
        m = touched & gm
        sub, sub_arm = ep[m], arm[m]
        labels = sub["cluster"].to_numpy()
        for variant, mf in (("k_star", sub), ("cheapest_of_three", chosen[m])):
            for prem in PREMIUMS:
                premium = mf["pi"].to_numpy() / sub["D"].to_numpy() if prem == "equal" and variant != "k_star" else prem
                out = delta_hedge.arm_outcome(sub, sub_arm, premium)
                rec = delta_hedge.diff_record(out["shortfall"].to_numpy(), mf["shortfall"].to_numpy(), labels, n_boot)
                rows.append({"group": g, "model_free_hedge": variant, "premium": prem,
                             "confirmatory": g == "held-out", **rec})
    return pd.DataFrame(rows).rename(columns={"es_a": "es10_delta", "es_b": "es10_model_free", "diff": "es10_diff"})


def premium_gap_table(ep: pd.DataFrame, arm: pd.DataFrame, ok: np.ndarray) -> pd.DataFrame:
    """Model-free bound minus BS one-touch price over all not-through cells, per group (payoff units)."""
    gap = (ep["bound"] - arm["price"]).to_numpy()
    pos = (arm["price"] > 0).to_numpy()
    rows = []
    for g, gm in group_masks(ep).items():
        m = ok & gm
        rows.append({"group": g, "cells": int(m.sum()), "median_bound": float(np.median(ep["bound"][m])),
                     "median_bs_price": float(np.median(arm["price"][m])), "median_gap": float(np.median(gap[m])),
                     "median_gap_share_of_price": float(np.median(gap[m & pos] / arm["price"].to_numpy()[m & pos])),
                     "median_gap_over_median_price": float(np.median(gap[m]) / np.median(arm["price"][m])),
                     "mean_gap": float(gap[m].mean())})
    return pd.DataFrame(rows)


def pnl_table(ep: pd.DataFrame, arm: pd.DataFrame, ok: np.ndarray, n_boot: int) -> pd.DataFrame:
    """All-cell P&L block: mean P&L, ES10 and CVaR99 of the loss for the three arms over all not-through cells.

    P&L = hedge terminal value (premium plus trading P&L) minus the payoff (1 if touched at T, else 0); the model-free
    hedge is funded by its own cost, so its P&L is V - payoff. Losses are -P&L.
    """
    touched = ep["touched"].to_numpy().astype(float)
    pnl = {"model_free": model_free_pnl(ep),
           "delta_own_price": delta_hedge.arm_outcome(ep, arm, "own")["pnl"].to_numpy(),
           "delta_equal_premium": delta_hedge.arm_outcome(ep, arm, "equal")["pnl"].to_numpy()}
    rows = []
    for g, gm in group_masks(ep).items():
        m = ok & gm & np.isfinite(pnl["model_free"])
        lab = ep["cluster"].to_numpy()[m]
        for name, x in pnl.items():
            loss = -x[m]
            reps = stats.cluster_bootstrap(lab, lambda i, loss=loss: [stats.es(loss[i]), -loss[i].mean()], n_boot=n_boot)
            lo, hi = np.nanquantile(reps, [0.05, 0.95], axis=0)
            rows.append({"group": g, "arm": name, "cells": int(m.sum()), "touched_share": float(touched[m].mean()),
                         "mean_pnl": float(x[m].mean()), "mean_pnl_ci90_lo": lo[1], "mean_pnl_ci90_hi": hi[1],
                         "es10_loss": stats.es(loss), "es10_ci90_lo": lo[0], "es10_ci90_hi": hi[0],
                         "cvar99_loss": stats.es(loss, CVAR_LEVEL)})
    return pd.DataFrame(rows)


def model_free_pnl(ep: pd.DataFrame) -> np.ndarray:
    """P&L of the model-free arm: hedge terminal value minus payoff; NaN for touched cells without a forward leg."""
    return delta_hedge.model_free_value(ep) - ep["touched"].to_numpy().astype(float)


def tail_advantage(pnl: pd.DataFrame, gap: pd.DataFrame, diffs: pd.DataFrame) -> list[dict]:
    """Tail advantage of the model-free arm per unit of extra premium (ES10 of own-price delta minus model-free,
    divided by the mean premium gap), on all not-through cells and on the benchmark sample."""
    rows = []
    for g in GROUPS:
        p = pnl[pnl["group"] == g].set_index("arm")["es10_loss"]
        mean_gap = float(gap.loc[gap["group"] == g, "mean_gap"].iloc[0])
        d = diffs[(diffs["group"] == g) & (diffs["model_free_hedge"] == "k_star") & (diffs["premium"] == "own")].iloc[0]
        rows.append({"group": g, "allcell_tail_advantage": float(p["delta_own_price"] - p["model_free"]),
                     "allcell_per_premium": float((p["delta_own_price"] - p["model_free"]) / mean_gap),
                     "benchmark_tail_advantage": float(d["es10_diff"]),
                     "benchmark_per_premium": float(d["es10_diff"] / mean_gap)})
    return rows


def chain_table(ep: pd.DataFrame, arm: pd.DataFrame, ok: np.ndarray) -> pd.DataFrame:
    """ES10 levels of the three arms on the benchmark sample, per chain."""
    touched = (ep["touched"] & ep["shortfall"].notna()).to_numpy() & ok
    own, eq = (delta_hedge.arm_outcome(ep, arm, p)["shortfall"].to_numpy() for p in PREMIUMS[::-1])
    rows = []
    for ch in config.CHAINS:
        m = touched & (ep["chain"] == ch).to_numpy()
        rows.append({"chain": ch, "group": "held-out" if ch in config.CHAINS_HELDOUT else "seen", "episodes": int(m.sum()),
                     "es10_model_free": stats.es(ep["shortfall"].to_numpy()[m]), "es10_delta_own": stats.es(own[m]),
                     "es10_delta_equal": stats.es(eq[m]), "median_bs_price": float(np.median(arm["price"][m]))})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help=f"use the paper's {N_BOOT_FULL} bootstrap replicates")
    n_boot = N_BOOT_FULL if ap.parse_args().full else N_BOOT_RUN
    ep, arm = delta_hedge.load_arms("flat")
    ok = delta_hedge.valid_cells(ep, arm)
    bench = hedge.benchmark_sample(hedge.touched_panel(ep))
    print("cells", len(ep), "not-through usable cells", int(ok.sum()), "benchmark sample", len(bench),
          "usable benchmark", int((ok & (ep["touched"] & ep["shortfall"].notna()).to_numpy()).sum()))

    diffs = es_difference_table(ep, arm, ok, n_boot)
    gap = premium_gap_table(ep, arm, ok)
    pnl = pnl_table(ep, arm, ok, n_boot)
    adv = pd.DataFrame(tail_advantage(pnl, gap, diffs))
    by_chain = chain_table(ep, arm, ok)
    diffs.to_csv("results/exp2_es10_diff.csv", index=False)
    gap.to_csv("results/exp2_premium_gap.csv", index=False)
    pnl.to_csv("results/exp2_allcell_pnl.csv", index=False)
    adv.to_csv("results/exp2_tail_advantage.csv", index=False)
    by_chain.to_csv("results/exp2_by_chain.csv", index=False)
    summary = {"n_cells": len(ep), "n_not_through_usable": int(ok.sum()), "n_benchmark_sample": len(bench),
               "n_boot": n_boot, "delta": config.DELTA_ES10, "paper_values_chinese_data": PAPER,
               "etf_index_split": "not available: all twelve chains are ETF options",
               "median_atm_iv": float(arm["sigma"][ok].median())}
    json.dump(summary, open("results/exp2_summary.json", "w"), indent=2)
    pd.set_option("display.width", 250)
    for t in (diffs, gap, pnl, adv, by_chain):
        print(t.round(4).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
