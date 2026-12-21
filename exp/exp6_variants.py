"""Exp 6: execution timing variants, trading costs, venue reference prices and dropped touches (paper Sec. 5.4, S5.23).

Run: python -m exp.exp6_variants
"""

import json

import numpy as np
import pandas as pd

from src import config, hedge, pipeline, stats, variants

VENUE_QUANTILES = (0.5, config.VENUE_QUANTILE)  # venue close-minus-settlement quantiles charged per leg (paper S5.23: p50, p75)
SHARE_REFERENCE = 0.10  # share above the kept p90 expected without selection (paper S5.6, E5)
P90 = 0.9  # quantile of the pooled tail statistic (paper Sec. 5.1)
DELTAS = (config.DELTA_TIMING, config.DELTA_ES10)  # delta of the timing readings: 0.05 (paper S5.23) and 0.02 alongside
TIMING_LABELS = {"next_settlement": "next-day settlement", "next_open_basis": "next-day open with basis ratio",
                 "touch_spot_close": "touch-day spot close", "next_open_spot": "next-day spot open (upper bound)"}


def load_panel() -> tuple[pd.DataFrame, dict[float, dict[str, float]]]:
    """Episode table of all chains with dropped touches filled, plus the venue quantiles of every chain."""
    frames, venue = [], {q: {} for q in VENUE_QUANTILES}
    for tk in config.CHAINS:
        units, _ = pipeline.build_ticker_panel(tk)
        df = variants.fill_dropped(hedge.build_episodes(units), units)
        for q in VENUE_QUANTILES:
            venue[q][tk] = variants.venue_difference(units, q)
        frames.append(df)
    return pd.concat(frames, ignore_index=True), venue


def timing_block(ep: pd.DataFrame) -> pd.DataFrame:
    """Shift in pooled ES10 (payoff units) of each timing variant against the baseline with five-state readings."""
    base_all = ep["shortfall"].to_numpy()
    for v in variants.TIMING_VARIANTS:
        fill, _ = variants.variant_fill(ep, v, delay=0)
        assert np.abs(variants.shortfall_from_fill(ep, fill) - base_all).max() < 1e-12, "delay 0 must equal the baseline"
    rows = []
    for v in variants.TIMING_VARIANTS:
        fill, ok = variants.variant_fill(ep, v)
        sub = ep[ok]
        a = variants.shortfall_from_fill(sub, fill[ok])
        b = sub["shortfall"].to_numpy()
        res = stats.es_diff_studentized(a, b, sub["cluster"].to_numpy(), config.EXEC_BOOT)
        row = {"variant": TIMING_LABELS[v], "n_episodes": len(sub), "n_undefined": int((~ok).sum()),
               "es10_baseline": stats.es(b), "es10_variant": stats.es(a), "shift": res["estimate"],
               "pct90_lo": res["pct_90"][0], "pct90_hi": res["pct_90"][1],
               "pct95_lo": res["pct_95"][0], "pct95_hi": res["pct_95"][1],
               "stud90_lo": res["stud_90"][0], "stud90_hi": res["stud_90"][1]}
        for d in DELTAS:
            row[f"reading_delta_{d}"] = stats.five_state(res["pct_90"], res["pct_95"], d)
        rows.append(row)
    return pd.DataFrame(rows)


def cost_block(ep: pd.DataFrame, venue: dict[float, dict[str, float]]) -> tuple[pd.DataFrame, dict]:
    """Pooled p90 (premium units) under tick costs, the per-contract fee and the venue difference per leg."""
    base = variants.pooled_p90_premium(ep)
    rows = [{"scenario": f"h = {h} ticks per leg", "p90_premium": variants.pooled_p90_premium(ep, variants.cost_per_leg(ep, h))}
            for h in config.TICK_COSTS]
    rows.append({"scenario": f"fee {config.FEE_TICKS} ticks per leg",
                 "p90_premium": variants.pooled_p90_premium(ep, variants.cost_per_leg(ep, 0.0, fee_ticks=config.FEE_TICKS))})
    for q, per_chain in venue.items():
        v = ep["chain"].map(per_chain).to_numpy()
        rows.append({"scenario": f"venue difference quantile {q} per leg",
                     "p90_premium": variants.pooled_p90_premium(ep, variants.cost_per_leg(ep, 0.0, venue=v))})
    out = pd.DataFrame(rows)
    out["shift_vs_h0"] = out["p90_premium"] - base
    return out, {"p90_h0": base, "break_even_ticks": variants.break_even_ticks(ep), "break_even_shift": config.P90_SHIFT_TARGET}


def dropped_block(df: pd.DataFrame) -> dict:
    """Share of filled dropped touches above the kept pooled p90 and the effect of pooling them (paper S5.6, E5)."""
    kept = hedge.touched_panel(df[~df["filled"]])
    filled = df[df["filled"]]
    q90 = float(np.quantile(kept["shortfall_prem"], P90))
    above = (filled["shortfall_prem"].to_numpy() > q90).astype(float)
    labels = filled["cluster"].to_numpy()
    mean, lo90, hi90 = stats.wild_cluster_ci(above, labels, 0.90, config.DROPPED_BOOT)
    _, lo95, hi95 = stats.wild_cluster_ci(above, labels, 0.95, config.DROPPED_BOOT)
    pooled = pd.concat([kept, filled])
    return {
        "n_kept": len(kept), "n_filled": len(filled), "n_filled_clusters": int(filled["cluster"].nunique()),
        "n_filled_expiry_day": int((filled["j"] == filled["n_win"] - 1).sum()), "share_filled_of_touched": len(filled) / len(pooled),
        "kept_p90_premium": q90, "share_above_kept_p90": mean, "share_ci90": [lo90, hi90], "share_ci95": [lo95, hi95],
        "reference_share": SHARE_REFERENCE,
        "reading_vs_reference": stats.five_state((lo90 - SHARE_REFERENCE, hi90 - SHARE_REFERENCE),
                                                 (lo95 - SHARE_REFERENCE, hi95 - SHARE_REFERENCE), config.DELTA_TIMING),
        "payoff_p90_kept": float(np.quantile(kept["shortfall"], P90)), "payoff_p90_pooled": float(np.quantile(pooled["shortfall"], P90)),
        "payoff_es10_kept": stats.es(kept["shortfall"].to_numpy()), "payoff_es10_pooled": stats.es(pooled["shortfall"].to_numpy())}


def main() -> None:
    df, venue = load_panel()
    ep = hedge.touched_panel(df[~df["filled"]])
    print("cells", len(df), "touched closed (all, incl. through at pricing)", len(ep), "dropped filled", int(df["filled"].sum()))
    timing = timing_block(ep)
    timing.to_csv("results/exp6_timing.csv", index=False)
    costs, cost_info = cost_block(ep, venue)
    costs.to_csv("results/exp6_costs.csv", index=False)
    pd.DataFrame([{"chain": c, **{f"venue_q{q}_usd": venue[q][c] for q in venue}} for c in config.CHAINS]).to_csv(
        "results/exp6_venue_by_chain.csv", index=False)
    dropped = dropped_block(df)
    out = {"n_touched_closed": len(ep), "timing": timing.to_dict("records"), "costs": cost_info, "dropped": dropped}
    json.dump(out, open("results/exp6_summary.json", "w"), indent=2)
    pd.DataFrame([{k: v for k, v in dropped.items() if not isinstance(v, list)}]).to_csv("results/exp6_dropped.csv", index=False)
    print(timing.to_string())
    print(costs.to_string())
    print(json.dumps({"costs": cost_info, "dropped": dropped}, indent=2))


if __name__ == "__main__":
    main()
