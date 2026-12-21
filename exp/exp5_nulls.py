"""Exp 5: discretization benchmark, GBM and Merton jump-diffusion nulls for the timing tail (paper Sec. 5.3, E3, E12).

Run: python -m exp.exp5_nulls [--full] [--chains GLD,TLT]
"""

import argparse
import json
import resource
import time

import numpy as np
import pandas as pd

from src import config, hedge, pipeline, simulate, stats

N_REP_RUN = config.N_REPLICATES_RUN  # replicate panels executed (paper Sec. 5.3: 500; --full uses N_REP_PAPER)
N_REP_PAPER = config.N_REPLICATES_PAPER  # paper's replicate count (paper Sec. 5.3)
UNIT_STEP_RUN = config.NULL_UNIT_STEP_RUN  # every n-th unit of a chain in the executed run (paper: all units)
UNIT_STEP_FULL = config.NULL_UNIT_STEP_FULL  # every n-th unit with --full (paper: all units)
P90 = 0.9  # quantile of the pooled tail statistics (paper Sec. 5.3: pooled p90)
NULLS = ("gbm_implied", "merton_implied", "gbm_w2_sim_step", "gbm_w2_sqrt252", "gbm_w2_density", "gbm_w1_sim_step",
         "gbm_w1_sqrt252")  # nulls run: M1, M2, W2 under three annualisations, W1 under two (paper Sec. 5.3, S5.17)
W1_NULLS = ("gbm_w1_sim_step", "gbm_w1_sqrt252")  # nulls using the unit's own window (look-ahead diagnostic)
POP_ALL, POP_W1, POP_RESTRICTED = "all", "w1_defined", "restricted"  # populations of the readings (paper S5.17)
BRIDGE_RANGE_RATIO = 2.0 * np.sqrt(2.0 / np.pi)  # E[high-low range] / (sigma sqrt(dt)) of a driftless Brownian path (Parkinson 1980)
LABELS = {"timing": "timing p90", "fwd": "with basis, forward", "spot": "with basis, spot"}  # paper Sec. 5.3 labels


def realised_vol_sigmas(u, closes: pd.Series) -> dict[str, float]:
    """Diffusion volatilities of the realised-volatility nulls of one unit (W2: 60 days before pricing, W1: own window)."""
    n = len(u.win_close)
    dt = u.tau0 / n
    out = {}
    pos = closes.index.get_loc(u.pricing_day)
    if pos < config.RV_WINDOW:
        for conv in simulate.CONVENTIONS:
            out[f"gbm_w2_{conv}"] = float("nan")
    else:
        pre = closes.iloc[pos - config.RV_WINDOW: pos + 1]
        s2 = np.log(pre.to_numpy()[1:] / pre.to_numpy()[:-1]).std(ddof=1)
        span = (pre.index[-1] - pre.index[0]).days / 365.0
        for conv in simulate.CONVENTIONS:
            out[f"gbm_w2_{conv}"] = simulate.annualise(s2, conv, dt, config.RV_WINDOW, span)
    own = np.log(np.concatenate([[u.spot0], u.win_close])[1:] / np.concatenate([[u.spot0], u.win_close])[:-1])
    s1 = own.std(ddof=1) if n >= 2 else float("nan")
    for conv in ("sim_step", "sqrt252"):
        out[f"gbm_w1_{conv}"] = simulate.annualise(s1, conv, dt, n, u.tau0) if n >= 2 else float("nan")
    return out


def range_ratio(ticker: str) -> float:
    """Mean daily log(high/low) over the standard deviation of daily log close-to-close returns of the underlying."""
    b = pipeline.load_bars(ticker)
    return float(np.log(b["high"] / b["low"]).mean() / np.log(b["close"]).diff().std())


def build_sim_units(ticker: str, step: int, first_id: int) -> tuple[list[simulate.SimUnit], pd.DataFrame, int]:
    """Simulation units of one chain and the realised touched benchmark episodes of the same units (with unit ids)."""
    units, _ = pipeline.build_ticker_panel(ticker)
    units = units[::step]
    closes = pipeline.load_bars(ticker)["close"]
    ep = hedge.build_episodes(units)
    ep = ep[~ep["through0"]]
    cells = {k: g for k, g in ep.groupby(["expiry", "pricing_day"])}
    sims, uid_of = [], {}
    uid = first_id
    for u in units:
        g = cells.get((u.expiry, u.pricing_day))
        if g is None:
            continue
        n = len(u.win_close)
        dts = -np.diff(np.concatenate([[u.tau0], u.win_tau]))
        sigma = {"gbm_implied": u.atm_iv, **realised_vol_sigmas(u, closes)}
        try:
            sigma["merton_implied"] = simulate.calibrate_merton_sigma(u.atm_iv, u.tau0)
        except ValueError:
            sigma["merton_implied"] = float("nan")
        sims.append(simulate.SimUnit(
            uid, u.spot0, u.carry, dts, u.win_tau, u.atm_iv, n, sigma, (g["b"] * g["F"]).to_numpy(), g["K"].to_numpy(),
            g["lam"].to_numpy(), g["pi"].to_numpy(), (g["side"] == "up").to_numpy()))
        uid_of[(u.expiry, u.pricing_day)] = uid
        uid += 1
    ep = hedge.benchmark_sample(hedge.touched_panel(ep))
    ep["uid"] = [uid_of[(e, p)] for e, p in zip(ep["expiry"], ep["pricing_day"])]
    return sims, ep, uid


def pooled_quantiles(rep: np.ndarray, vals: np.ndarray, n_rep: int) -> np.ndarray:
    """Pooled p90 of ``vals`` within each replicate (NaN for a replicate without touches)."""
    order = np.argsort(rep, kind="stable")
    cuts = np.searchsorted(rep[order], np.arange(1, n_rep))
    return np.array([np.quantile(g, P90) if len(g) else np.nan for g in np.split(vals[order], cuts)])


def run_null(sims: list[simulate.SimUnit], null: str, n_rep: int, pops: tuple[str, ...]) -> dict[tuple[str, str], np.ndarray]:
    """Null distribution (n_rep,) of the three pooled p90 per population, simulated in blocks of replicates."""
    keep = [s for s in sims if np.isfinite(s.sigma[null])]
    flags = {POP_ALL: lambda s: True, POP_W1: lambda s: s.n_steps >= 2,
             POP_RESTRICTED: lambda s: s.n_steps >= config.RESTRICTED_MIN_CLOSES}
    out = {(p, k): [] for p in pops for k in simulate.STAT_NAMES}
    for block, start in enumerate(range(0, n_rep, config.NULL_BLOCK)):
        nb = min(config.NULL_BLOCK, n_rep - start)
        parts = {p: [] for p in pops}
        for s in keep:
            res = simulate.run_unit(s, null, config.NULL_SEED, block, nb)
            if res is None:
                continue
            for p in pops:
                if flags[p](s):
                    parts[p].append(res)
        for p in pops:
            rep = np.concatenate([r["rep"] for r in parts[p]])
            for k in simulate.STAT_NAMES:
                out[(p, k)].append(pooled_quantiles(rep, np.concatenate([r[k] for r in parts[p]]), nb))
    return {key: np.concatenate(v) for key, v in out.items()}


def realised_table(ep: pd.DataFrame, sims: list[simulate.SimUnit], null: str, pop: str) -> pd.DataFrame:
    """Realised touched benchmark episodes of the units entering a null and a population."""
    ok = {s.unit_id for s in sims if np.isfinite(s.sigma[null])}
    n_win = ep["n_win"]
    mask = ep["uid"].isin(ok)
    if pop == POP_W1:
        mask &= n_win >= 2
    elif pop == POP_RESTRICTED:
        mask &= n_win >= config.RESTRICTED_MIN_CLOSES
    return ep[mask]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="paper configuration: 500 replicates, all units")
    ap.add_argument("--chains", default=None, help="comma-separated subset of chains (smoke runs)")
    args = ap.parse_args()
    n_rep = N_REP_PAPER if args.full else N_REP_RUN
    step = UNIT_STEP_FULL if args.full else UNIT_STEP_RUN
    chains = args.chains.split(",") if args.chains else config.CHAINS
    t0 = time.time()
    sims, eps, uid = [], [], 0
    n_units_all = 0
    for tk in chains:
        n_units_all += len(pipeline.build_ticker_panel(tk)[0])
        s, e, uid = build_sim_units(tk, step, uid)
        sims += s
        eps.append(e)
    ep = pd.concat(eps, ignore_index=True)
    print("units simulated", len(sims), "of", n_units_all, "benchmark touched episodes", len(ep), "load s", round(time.time() - t0))

    real_ci: dict[tuple[str, str, str], tuple[float, float, float]] = {}
    rows, calib = [], {}
    for null in NULLS:
        t1 = time.time()
        pops = (POP_W1, POP_RESTRICTED) if null in W1_NULLS else (POP_ALL, POP_W1, POP_RESTRICTED)
        dist = run_null(sims, null, n_rep, pops)
        for pop in pops:
            sub = realised_table(ep, sims, null, pop)
            real = simulate.realised_stats(sub)
            labels = sub["cluster"].to_numpy()
            for k in simulate.STAT_NAMES:
                key = (null, pop, k)
                est = float(np.quantile(real[k], P90))
                if (pop, k, len(sub)) not in real_ci:
                    reps = stats.cluster_bootstrap(labels, lambda i, x=real[k]: np.quantile(x[i], P90),
                                                   config.NULL_REALISED_BOOT)
                    real_ci[(pop, k, len(sub))] = tuple(stats.percentile_ci(reps))
                lo, hi = real_ci[(pop, k, len(sub))]
                d = dist[(pop, k)]
                q_lo, q_hi = np.nanquantile(d, config.NULL_QUANTILES)
                rows.append({
                    "null": null, "population": pop, "statistic": LABELS[k], "n_realised_episodes": len(sub),
                    "realised": est, "realised_ci90_lo": lo, "realised_ci90_hi": hi,
                    "null_q025": q_lo, "null_q975": q_hi, "null_mean": float(np.nanmean(d)),
                    "share_null_ge_realised": float(np.mean(d >= est)),
                    "verdict": "below" if est < q_lo else ("above" if est > q_hi else "inside"),
                    "realised_minus_null_mean": est - float(np.nanmean(d))})
        print(null, "done in", round(time.time() - t1), "s")
    pd.DataFrame(rows).to_csv("results/exp5_null.csv", index=False)

    sig = pd.DataFrame([{"gbm_implied": s.sigma["gbm_implied"], "merton_implied": s.sigma["merton_implied"],
                         "gbm_w2": s.sigma["gbm_w2_sim_step"]} for s in sims])
    summary = {
        "replicates": n_rep, "replicates_paper": N_REP_PAPER, "full": args.full, "unit_step": step,
        "units_simulated": len(sims), "units_total": n_units_all, "unit_fraction": len(sims) / n_units_all,
        "benchmark_touched_episodes": len(ep), "chains": chains,
        "units_restricted": int(sum(s.n_steps >= config.RESTRICTED_MIN_CLOSES for s in sims)),
        "merton_calibration_failures": int(sig["merton_implied"].isna().sum()),
        "units_without_w2": int(sig["gbm_w2"].isna().sum()),
        "mean_diffusion_vol": {c: float(sig[c].mean(skipna=True)) for c in ("gbm_implied", "merton_implied", "gbm_w2")},
        "runtime_seconds": time.time() - t0, "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    pd.DataFrame([{"chain": tk, "range_ratio_realised": range_ratio(tk), "range_ratio_bridge": BRIDGE_RANGE_RATIO}
                  for tk in chains]).to_csv("results/exp5_range_ratio.csv", index=False)
    json.dump(summary, open("results/exp5_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print(pd.read_csv("results/exp5_null.csv").to_string())


if __name__ == "__main__":
    main()
