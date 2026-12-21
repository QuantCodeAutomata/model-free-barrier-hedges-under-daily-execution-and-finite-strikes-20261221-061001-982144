"""Exp 12: size-dependent impact on the forward leg, immediate execution vs optimised splits (paper S12.1).

Run: python -m exp.exp12_impact
"""

import json

import numpy as np
import pandas as pd

from src import config, impact, stats

SIZES = config.PARTICIPATION  # leg sizes s (paper S12.1)
MODELS = ["linear", "concave"]  # impact models (paper S12.1)
TWAP_KS = sorted(set(config.TWAP_SPLITS + config.TWAP_SPLITS_SENS))  # equal-split horizons evaluated
COMPARISONS = [("IMM", "OPT")] + [(f"TWAP{k}", "OPT") for k in TWAP_KS] + [("OPT", "OPT-S")]  # verdicts (paper S12.1)
PAPER_DRIFT = [0.5, 1.0, 1.0, 1.0]  # shape of the OPT-S drift by day 1..4 relative to IMPACT_DRIFT_PAPER (ramp to day 2 assumed; not specified in the paper)
PAPER_EXPECTED = {  # paper S12.1 table (ES10, linear unless noted) and verdicts
    "es10_IMM_0.1%": 0.240, "es10_IMM_1%": 0.256, "es10_TWAP5_0.1%": 0.281, "IMM-OPT_linear_0.1%": 0.0087,
    "IMM-OPT_linear_1%": 0.0153, "IMM-OPT_concave_1%": 0.0118, "OPT-OPT-S_linear_1%": -0.0370,
    "OPT-OPT-S_concave_1%": -0.0380}


def touch_month(inp: impact.ExecInputs) -> np.ndarray:
    """Touch-month cluster labels."""
    return np.asarray(pd.DatetimeIndex(inp.touch_day).strftime("%Y-%m"))


def penalties_per_chain(dev: impact.ExecInputs, s: float, Y: float, rho: float) -> dict[str, float]:
    """Penalty of the grid minimising the development-sample ES10 of OPT (linear model), by chain with development episodes."""
    out = {}
    for ch in np.unique(dev.chain):
        sub = dev.take(dev.chain == ch)
        ne = np.minimum(sub.n_avail, config.OPT_HORIZON_DAYS)
        es = []
        for A in config.IMPACT_PENALTY_GRID:
            w = impact.opt_schedule(impact.penalty_weight(A, sub.sigma, sub.price, sub.vbar, s, Y), ne, rho)
            es.append(stats.es(impact.shortfall(sub, impact.forward_fill(sub, w, s, Y, rho, False))))
        out[str(ch)] = config.IMPACT_PENALTY_GRID[int(np.argmin(es))]
    return out


def strategy_shortfalls(inp: impact.ExecInputs, s: float, Y: float, rho: float, A: np.ndarray, drift: np.ndarray,
                        fill: str) -> dict[str, dict[str, np.ndarray]]:
    """Shortfall of every strategy under each impact model: {model: {strategy: shortfall}}."""
    n_eff = np.minimum(inp.n_avail, config.OPT_HORIZON_DAYS)
    a = impact.penalty_weight(A, inp.sigma, inp.price, inp.vbar, s, Y)
    sched = {"IMM": impact.imm_schedule(len(inp))}
    sched.update({f"TWAP{k}": impact.twap_schedule(inp.n_avail, k) for k in TWAP_KS})
    sched["OPT"] = impact.opt_schedule(a, n_eff, rho)
    sched["OPT-S"] = impact.opt_schedule(a, n_eff, rho, drift, Y * inp.sigma * np.sqrt(s))
    return {m: {k: impact.shortfall(inp, impact.forward_fill(inp, w, s, Y, rho, m == "concave", fill))
                for k, w in sched.items()} for m in MODELS}


def scenario_rows(name: str, inp: impact.ExecInputs, Y: float, half_life: float, fill: str, A_by_size: dict,
                  drift: np.ndarray) -> tuple[list[dict], list[dict]]:
    """ES10 rows and verdict rows of one scenario."""
    rho = impact.decay_rate(half_life)
    labels = touch_month(inp)
    es_rows, v_rows = [], []
    for s in SIZES:
        res = strategy_shortfalls(inp, s, Y, rho, A_by_size[s], drift, fill)
        for model, sf in res.items():
            for strat, x in sf.items():
                es_rows.append({"scenario": name, "size": s, "model": model, "strategy": strat, "es10": stats.es(x)})
            for first, second in COMPARISONS:
                r = stats.es_diff_studentized(sf[first], sf[second], labels)
                v_rows.append({
                    "scenario": name, "size": s, "model": model, "comparison": f"{first}-{second}",
                    "estimate": r["estimate"], "stud90_lo": r["stud_90"][0], "stud90_hi": r["stud_90"][1],
                    "stud95_lo": r["stud_95"][0], "stud95_hi": r["stud_95"][1], "pct90_lo": r["pct_90"][0],
                    "pct90_hi": r["pct_90"][1], "reading_delta0.02": stats.five_state(r["stud_90"], r["stud_95"], config.DELTA_ES10),
                    "reading_delta0.05": stats.five_state(r["stud_90"], r["stud_95"], config.DELTA_EXECUTION),
                    "n_episodes": len(inp), "n_clusters": r["n_clusters"]})
    return es_rows, v_rows


def book_truncation(inp: impact.ExecInputs) -> impact.ExecInputs:
    """Book arm: episodes of the same chain, touch day and side share one order; the window ends at the earliest expiry."""
    key = pd.DataFrame({"c": inp.chain, "d": inp.touch_day, "u": inp.up})
    n_min = pd.Series(inp.n_avail).groupby([key["c"], key["d"], key["u"]]).transform("min").to_numpy()
    out = inp.take(np.ones(len(inp), dtype=bool))
    out.n_avail = n_min
    return out


def main() -> None:
    inp = impact.load_inputs()
    td = pd.DatetimeIndex(inp.touch_day)
    dev = inp.take(np.asarray(td < config.IMPACT_START))
    ho = inp.take(np.asarray((td >= config.IMPACT_START) & (td <= config.IMPACT_END)))
    days = config.OPT_HORIZON_DAYS - 1
    drift = impact.favourable_drift(dev, days)
    drift_paper = np.r_[0.0, np.array(PAPER_DRIFT) * config.IMPACT_DRIFT_PAPER]
    A_main = {s: np.full(len(ho), config.OPT_PENALTY[s]) for s in SIZES}
    rho0 = impact.decay_rate(config.IMPACT_HALF_LIFE_DAYS)
    A_chain = {s: penalties_per_chain(dev, s, config.IMPACT_Y, rho0) for s in SIZES}
    A_etf = {s: np.array([A_chain[s].get(str(c), config.OPT_PENALTY[s]) for c in ho.chain]) for s in SIZES}

    Y0, hl0 = config.IMPACT_Y, config.IMPACT_HALF_LIFE_DAYS
    scen = [("main", ho, Y0, hl0, "close", A_main, drift),
            ("fill_barrier_gap", ho, Y0, hl0, "barrier", A_main, drift),
            ("fill_vwap", ho, Y0, hl0, "vwap", A_main, drift),
            ("lower_barrier_only", ho.take(~ho.up), Y0, hl0, "close", {s: A[~ho.up] for s, A in A_main.items()}, drift),
            ("upper_barrier_only", ho.take(ho.up), Y0, hl0, "close", {s: A[ho.up] for s, A in A_main.items()}, drift),
            ("penalty_per_etf", ho, Y0, hl0, "close", A_etf, drift),
            ("book_truncation", book_truncation(ho), Y0, hl0, "close", A_main, drift),
            ("drift_paper_magnitude", ho, Y0, hl0, "close", A_main, drift_paper)]
    scen += [(f"Y={y}", ho, y, hl0, "close", A_main, drift) for y in config.IMPACT_Y_SENS]
    scen += [(f"half_life={h}", ho, Y0, h, "close", A_main, drift) for h in config.IMPACT_HALF_LIFE_SENS]
    es_rows, v_rows = [], []
    for name, sub, y, h, fill, A, dr in scen:
        e, v = scenario_rows(name, sub, y, h, fill, A, dr)
        es_rows += e
        v_rows += v
        print(name, len(sub), flush=True)
    es_df, v_df = pd.DataFrame(es_rows), pd.DataFrame(v_rows)
    es_df.to_csv("results/exp12_es10.csv", index=False)
    v_df.to_csv("results/exp12_verdicts.csv", index=False)

    lab = touch_month(ho)
    counts = pd.Series(lab).value_counts()
    out = {
        "n_episodes_total": len(inp), "n_development": len(dev), "n_heldout": len(ho),
        "n_heldout_upper": int(ho.up.sum()), "n_heldout_lower": int((~ho.up).sum()),
        "n_touch_month_clusters": int(counts.size), "top3_cluster_share": float(counts.iloc[:3].sum() / counts.sum()),
        "kish_effective_clusters": stats.kish_effective_clusters(lab),
        "n_episodes_by_chain": {str(c): int((ho.chain == c).sum()) for c in np.unique(ho.chain)},
        "median_vbar_shares": float(np.median(ho.vbar)),
        "drift_development_by_day": drift.tolist(), "drift_paper_magnitude_by_day": drift_paper.tolist(),
        "drift_development_upper": impact.favourable_drift(dev.take(dev.up), days).tolist(),
        "drift_development_lower": impact.favourable_drift(dev.take(~dev.up), days).tolist(),
        "penalty_per_etf": {f"{s}": A_chain[s] for s in SIZES},
        "max_abs_diff_imm_vs_hedge_shortfall": float(np.abs(
            impact.shortfall(ho, ho.close[:, 0] * ho.ratio[:, 0]) - ho.shortfall).max()),
        "paper_expected": PAPER_EXPECTED, "index_futures_arm": "not reproducible: no index chains in the panel",
    }
    json.dump(out, open("results/exp12_summary.json", "w"), indent=2)
    main_es = es_df[es_df.scenario == "main"].pivot_table(index=["size", "model"], columns="strategy", values="es10")
    print(json.dumps(out, indent=1))
    print(main_es.round(4).to_string())
    print(v_df[v_df.scenario == "main"].round(4).to_string())


if __name__ == "__main__":
    main()
