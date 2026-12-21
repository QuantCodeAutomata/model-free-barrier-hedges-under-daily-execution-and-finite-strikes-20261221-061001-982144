# Replication of "Model-free barrier hedges under daily execution and finite strikes"

**Paper:** Wanyu Zhang, *Model-free barrier hedges under daily execution and finite strikes*, arXiv:2612.31083 (2026), https://arxiv.org/abs/2612.31083

**Replication data:** twelve US ETF option chains (2016-2026), not the paper's twelve Chinese Tushare Pro chains. All numbers below are aggregates copied from the files in `results/`; "derived" marks values computed from two such numbers. Verdicts apply the paper's thresholds mechanically (reproduced: inside the paper's interval/range, or within 10% of the paper's value with the same sign and the same qualitative result; not reproduced: opposite sign, more than 50% away, outside a stated range, or the qualitative result fails; otherwise partially reproduced). Because the data differ, a gap does not by itself indicate an error in either study.

## 1. Overview

### Data used and data in the paper

| | Paper | Replication |
|---|---|---|
| Option chains | 12 Chinese chains: nine ETF-option chains and three CFFEX index-option chains (Tushare Pro) | 12 US ETF option chains (no index-option group) |
| Chains | 510050, 000300, 159919 inspected; nine held-out | Confirmatory (nine): XLF, EFA, SLV, HYG, GDX, FXI, XLU, EWZ, KRE; inspected (three): GLD, TLT, EEM |
| Option prices and volumes | exchange settlement prices and volumes | daily close and volume of each contract (Massive REST) used as settlement price and volume; American-style exercise |
| Underlying | exchange index / ETF bars | daily bars from the QuantX Dataloader (split-adjusted, not dividend-adjusted, so that spot and strikes are in the same unit) |
| Sample | 2015-2026 | expiry months 2016-01 to 2026-09 (129 monthly expiries per chain; 123 for GDX) |
| Screened panel | 67,320 pairs, 18,774 units (27.9% pass) | 48,129 pairs, 21,073 units (43.8% pass), 1,542 chain-expiries (`screen_summary.csv`) |
| Episodes | 97,155 touched episodes (91,119 in the benchmark sample), 136 clusters | 91,473 touched episodes (90,540 in the benchmark sample), 129 expiry-month clusters, 210,689 cells (`exp1_summary.json`) |

The strike band around the first-day spot is 0.40 (not specified in the paper). XLU is kept but contributes only 134 screened units (4.6% of its pairs pass; 37 pairs have no listed contracts); the other chains pass between 22.6% (GLD) and 80.2% (SLV) of their pairs (`screen_summary.csv`).

### Executed configuration and the paper's configuration

| Experiment | Executed | Paper configuration | Command for the paper configuration | Approx. runtime of the executed run |
|---|---|---|---|---|
| exp_1 | 1,000 bootstrap replicates | 2,000 replicates | no `--full` flag; the replicate count is set in `src/config.py` (1,000 -> 2,000) | 0.5 min |
| exp_2 | `--full`: 2,000 replicates | 2,000 replicates | `python -m exp.exp2_benchmark --full` | about 3 min |
| exp_3 | `--full`: 2,000 replicates | 2,000 replicates | `python -m exp.exp3_smile --full` | about 2.3 min |
| exp_4 | `--full`: 2,000 replicates | 2,000 replicates | `python -m exp.exp4_anatomy --full` | about 0.6 min |
| exp_5 | `--full`: 500 simulated panels, all units; realized-value bootstrap 1,000 | 500 replicates, 2,000 bootstrap | `python -m exp.exp5_nulls --full` | 10.6 min (`exp5_summary.json`) |
| exp_6 | 1,000 paired bootstrap replicates (ES10 shifts); 2,000 wild replicates (dropped touches) | 2,000 replicates | no `--full` flag; set in `src/config.py` | about 0.7 min |
| exp_7 | `--full`: 2,000 replicates | 2,000 replicates | `python -m exp.exp7_envelope --full` | about 1.6 min |
| exp_8 | all units, 2,000 wild replicates | same | `python -m exp.exp8_domain` | about 3 min |
| exp_9 | all units; Spearman bootstrap 1,000 | all units; 2,000 | `python -m exp.exp9_dnt_lp --full` (all units; the replicate count is set in `src/config.py`) | 15 min (`exp9_summary.json`) |
| exp_10 | all units; 1,000 bootstrap replicates for the time-bias arm | all units; 2,000 | `python -m exp.exp10_conservatism --full` (all units; replicate count in `src/config.py`) | about 9 min |
| exp_11 | every 4th unit of each chain; 1,000 bootstrap replicates | all units; 2,000 | `python -m exp.exp11_marginal --full` | about 7.5 min at every 16th unit; about 30 min at every 4th unit; all units: about 2 h (linear extrapolation, not run) |
| exp_12 | all held-out episodes; 1,000 bootstrap replicates | 2,000 | no `--full` flag; replicate count in `src/config.py` | about 8 min |
| exp_13 | 150 of 2,434 cells; subsample 30 cells | 1,246 cells; subsample 135 cells | `python -m exp.exp13_uvm --full` | 20 min of solver time for 150 cells; all 2,434 cells: about 5.5 h (linear extrapolation, not run) |

The paper's full configuration exceeded the replication's time limit for exp_11 (all units, nine barrier pairs) and exp_13 (all cells), which therefore run on a subsample; the bootstrap replicate counts of exp_1, exp_6, exp_9, exp_10, exp_11 and exp_12 were also reduced from 2,000 to 1,000 (for exp_9 and exp_10 `--full` only selects all units, which the executed run already uses, and leaves the replicate count unchanged). Runtimes are read from the run logs and summary files; extrapolations are linear in the number of units or cells.

### Verdict summary

| Experiment | Reproduced | Partially reproduced | Not reproduced | Not computable here |
|---|---|---|---|---|
| exp_1 | 6 | 11 | 2 | 0 |
| exp_2 | 6 | 8 | 3 | 1 |
| exp_3 | 4 | 5 | 7 | 0 |
| exp_4 | 4 | 8 | 6 | 2 |
| exp_5 | 2 | 2 | 3 | 1 |
| exp_6 | 1 | 3 | 10 | 2 |
| exp_7 | 3 | 7 | 4 | 1 |
| exp_8 | 3 | 9 | 6 | 1 |
| exp_9 | 14 | 0 | 9 | 1 |
| exp_10 | 0 | 3 | 12 | 0 |
| exp_11 | 3 | 2 | 4 | 0 |
| exp_12 | 4 | 3 | 7 | 1 |
| exp_13 | 2 | 3 | 4 | 1 |
| total | 52 | 64 | 77 | 11 |

Counts are of table rows (several rows measure the same quantity on different samples); rows marked n/a (sample sizes) are excluded.

## 2. Results by experiment

### exp_1: One-touch superhedge executed on realized daily paths: shortfall distribution and frozen criteria

**What it tests.** Executes the finite-strike one-touch superhedge on realized daily paths (touch observed at the daily close, forward leg traded at the touch-day synthetic forward) and reports the shortfall in premium and payoff units against the frozen criteria (median and p90 shortfall-to-premium <= 10%).

**Executed configuration.** All twelve chains, all units; 1,000 cluster-bootstrap replicates (expiry-month clusters; paper: 2,000). One-touch barriers 1.01/1.02/1.03/1.05/1.08 above and 0.99/0.98/0.97/0.95/0.92 below the forward. The benchmark sample excludes episodes already through the barrier at inception.

**Result files** (`results/`): exp1_summary.json, exp1_pooled.csv, exp1_by_chain.csv, exp1_by_barrier.csv, screen_summary.csv.

| Metric | Paper | Replication | Rel. diff. | Verdict | File |
|---|---|---|---|---|---|
| Pooled median shortfall / premium | 0.0000 | 0.0000 [0.0000, 0.0000] |  | reproduced | exp1_pooled.csv |
| Median criterion (<= 10%) | passes (uninformative) | passes on 12 of 12 chains |  | reproduced | exp1_by_chain.csv |
| Zero-shortfall share of touched episodes | 51.5% (90% CI 49.2%-54.0%) | 59.7% [58.8%, 60.6%] | +16.0% | partially reproduced | exp1_pooled.csv |
| Clean-crossing share | 47.9% | 56.1% [55.2%, 56.8%] | +17.1% | partially reproduced | exp1_pooled.csv |
| Over-hedged share | 3.6% | 3.7% [3.4%, 3.9%] | +1.8% | reproduced | exp1_pooled.csv |
| Touched panel (episodes) | 97,155 | 91,473 | -5.8% | n/a (sample size) | exp1_summary.json |
| Benchmark sample (episodes) | 91,119 | 90,540 | -0.6% | n/a (sample size) | exp1_summary.json |
| Clusters | 136 | 129 | -5.1% | n/a (sample size) | exp1_summary.json |
| Premium-unit p75 (pooled) | 0.081 (0.074-0.088) | 0.0624 [0.058, 0.067] | -23.0% | partially reproduced | exp1_pooled.csv |
| Premium-unit p90 (pooled) | 0.192 (0.178-0.211) | 0.2226 [0.209, 0.237] | +16.0% | partially reproduced | exp1_pooled.csv |
| Premium-unit p95 (pooled) | 0.309 (0.279-0.344) | 0.4311 [0.397, 0.469] | +39.5% | partially reproduced | exp1_pooled.csv |
| Payoff-unit p90 (pooled) | 0.148 (0.140-0.158) | 0.1451 [0.138, 0.153] | -1.9% | reproduced | exp1_pooled.csv |
| Payoff-unit ES10 (pooled) | 0.265 (0.248-0.284) | 0.3588 [0.314, 0.408] | +35.4% | partially reproduced | exp1_pooled.csv |
| Premium-unit p90 <= 10% criterion | fails on all twelve chains | fails on 12 of 12 chains |  | reproduced | exp1_by_chain.csv |
| Payoff-unit p90 at barrier 1.01 (up) | 0.132 | 0.0953 (premium-unit p90 0.110) | -27.8% | partially reproduced | exp1_by_barrier.csv |
| Payoff-unit p90 at barrier 1.08 (up) | 0.429 | 0.1851 (premium-unit p90 0.680) | -56.9% | not reproduced | exp1_by_barrier.csv |
| Payoff-unit p90 at barrier 0.99 (down) | 0.103 | 0.1456 (premium-unit p90 0.165) | +41.3% | partially reproduced | exp1_by_barrier.csv |
| Payoff-unit p90 at barrier 0.92 (down) | 0.305 | 0.3553 (premium-unit p90 1.536) | +16.5% | partially reproduced | exp1_by_barrier.csv |
| Tail rises with barrier distance | yes, both sides | yes, both sides (payoff-unit p90 rises monotonically from 1.01 to 1.08 and from 0.99 to 0.92) |  | reproduced | exp1_by_barrier.csv |
| Cheapest-of-three hedge, pooled p90 | 0.181 | 0.2172 | +20.0% | partially reproduced | exp1_summary.json |
| Cheapest-of-three hedge, payoff ES10 | 0.243 | 0.3508 | +44.3% | partially reproduced | exp1_summary.json |
| Screen pass share of pairs | 27.9% of 67,320 pairs | 43.8% of 48,129 pairs (computed from sums) | +56.9% | not reproduced | screen_summary.csv |
| Screened units | 18,774 | 21,073 | +12.2% | n/a (sample size) | screen_summary.csv |

Verdict tally (table rows with a verdict): reproduced 6, partially reproduced 11, not reproduced 2, not computable here 0.

The qualitative findings of the paper hold: the pooled median shortfall is zero, the p90 criterion fails on every chain and the tail grows with barrier distance on both sides. Upper-tail levels are above the paper's: the premium-unit p90 (0.2226) and the payoff-unit ES10 (0.3588) lie above the paper's intervals, and the zero-shortfall share (59.7%) is above the paper's 90% interval. The payoff-unit p90 (0.1451) is inside the paper's interval. The tail at the farthest downside barrier (0.92) is the largest departure (payoff-unit p90 0.3553 vs 0.305). Cause not identified. The screen passes a larger share of pairs (43.8% vs 27.9%).

### exp_2: Benchmark: Black-Scholes daily delta hedge vs the model-free one-touch superhedge on the same realized paths

**What it tests.** Compares the superhedge with a Black-Scholes daily delta hedge on the same paths, at equal premium and at the delta hedge's own model price, through ES10 differences with an equivalence margin of 0.02.

**Executed configuration.** Held-out chains only for the headline rows (nine chains); all twelve for descriptive rows. `--full`: 2,000 bootstrap replicates (executed with `--full`). Equivalence margin delta = 0.02.

**Result files** (`results/`): exp2_summary.json, exp2_es10_diff.csv, exp2_premium_gap.csv, exp2_allcell_pnl.csv, exp2_tail_advantage.csv, exp2_by_chain.csv.

| Metric | Paper | Replication | Rel. diff. | Verdict | File |
|---|---|---|---|---|---|
| Held-out ES10 difference, equal premium (delta hedge minus superhedge) | -0.025, 90% [-0.049, 0.002]; inconclusive | -0.0525 [-0.342, 0.016]; inconclusive | -109.8% | partially reproduced (near zero: the gap of 0.027 is about one half-width (0.0255) of the paper's interval; same reading, inconclusive) | exp2_es10_diff.csv |
| Held-out ES10 difference, own model price | +0.037, 90% [0.012, 0.065]; nonzero, not beyond 0.02 | 0.0165 [-0.269, 0.085]; inconclusive | -55.3% | partially reproduced (inside the paper's interval, but the reading is inconclusive rather than nonzero) | exp2_es10_diff.csv |
| Held-out episodes | 45,338 | 76,325 | +68.3% | n/a (sample size) | exp2_es10_diff.csv |
| Clusters | 77 | 129 | +67.5% | n/a (sample size) | exp2_es10_diff.csv |
| Premium gap, median (payoff units), held-out | 0.074 | 0.0692 | -6.5% | reproduced | exp2_premium_gap.csv |
| Premium gap as share of BS price, held-out | 14.4% | 15.1% | +5.0% | reproduced | exp2_premium_gap.csv |
| Premium gap, median (payoff units), all twelve | 0.074 | 0.0668 | -9.7% | reproduced | exp2_premium_gap.csv |
| Premium gap as share of BS price, all twelve | 14.4% | 15.8% | +9.7% | reproduced | exp2_premium_gap.csv |
| Premium-gap cells | 170,796 | 164,986 held-out; 212,096 all twelve |  | n/a (sample size) | exp2_premium_gap.csv |
| All-cell mean PnL, superhedge | 0.103 | 0.127 held-out; 0.116 all twelve | +12.7% | partially reproduced (verdict on all twelve; held-out gives the same verdict) | exp2_allcell_pnl.csv |
| All-cell ES10 loss, superhedge | 0.185 | 0.231 held-out; 0.212 all twelve | +14.7% | partially reproduced (verdict on all twelve; held-out gives the same verdict) | exp2_allcell_pnl.csv |
| All-cell mean PnL, delta hedge, own price | 0.052 | 0.044 held-out; 0.041 all twelve | -21.3% | partially reproduced (verdict on all twelve; held-out gives the same verdict) | exp2_allcell_pnl.csv |
| All-cell ES10 loss, delta hedge, own price | 0.277 | 0.320 held-out; 0.314 all twelve | +13.5% | partially reproduced (verdict on all twelve; held-out gives the same verdict) | exp2_allcell_pnl.csv |
| All-cell mean PnL, delta hedge, equal premium | 0.125 | 0.112 held-out; 0.107 all twelve | -14.8% | partially reproduced (verdict on all twelve; held-out gives the same verdict) | exp2_allcell_pnl.csv |
| All-cell ES10 loss, delta hedge, equal premium | 0.209 | 0.251 held-out; 0.247 all twelve | +18.2% | partially reproduced (verdict on all twelve; held-out gives the same verdict) | exp2_allcell_pnl.csv |
| All-cell ES10 difference, equal premium (held-out) | +0.024, [-0.003, 0.056] | +0.0202 (computed from the held-out ES10 levels; no interval computed) | -15.8% | reproduced | exp2_allcell_pnl.csv |
| All-cell ES10 difference, own price (held-out) | +0.092, [0.065, 0.124] | +0.0892 (computed from the held-out ES10 levels; no interval computed) | -3.1% | reproduced | exp2_tail_advantage.csv |
| Cheapest hedge, ES10 difference, equal premium (held-out) | -0.021, [-0.045, 0.006] | +0.0578 [0.037, 0.089]; beyond | +375.0% | not reproduced | exp2_es10_diff.csv |
| Cheapest hedge, ES10 difference, own price (held-out) | +0.041, [0.016, 0.069] | +0.1266 [0.105, 0.159]; beyond | +208.8% | not reproduced | exp2_es10_diff.csv |
| ETF group: delta hedge worse by more than +delta (0.0586 beyond +delta) | ETF +0.0586, beyond +delta | the panel is ETF-only: held-out equal premium -0.0525 and own price +0.0165, both inconclusive; none beyond +delta |  | not reproduced | exp2_es10_diff.csv |
| Index group (downside +0.0857; upside -0.0634) | as stated | no index chains |  | not reproduced (no index chains) | - |

Verdict tally (table rows with a verdict): reproduced 6, partially reproduced 8, not reproduced 3, not computable here 1.

The sign pattern of the paper (delta hedge worse than the superhedge in the tail at own model price, about equal at equal premium) is present at the point-estimate level, but the held-out intervals are far wider than the paper's (e.g. [-0.269, 0.085] at own price) and both held-out readings are inconclusive; the paper's own-price reading is nonzero-not-beyond-delta. The all-cell ES10 difference over the held-out chains is +0.0892 at own price and +0.0202 at equal premium (derived from exp2_allcell_pnl.csv; no intervals computed). For the cheapest-of-three hedge the replication gives beyond-delta differences of the opposite sign at equal premium (+0.0578 vs -0.021). Cause not identified. The premium gap (0.0692, 15.1% of the Black-Scholes price) matches the paper's 0.074 and 14.4% within 10%.

### exp_3: Smile-consistent benchmark: delta hedge repriced at the barrier-strike implied volatility

**What it tests.** Repeats the delta-hedge comparison with the volatility set at the barrier strike (smile-consistent) instead of the flat at-the-money volatility.

**Executed configuration.** Same as exp_2 (executed with `--full`, 2,000 replicates); ATM volatility from contracts with volume >= 1.

**Result files** (`results/`): exp3_summary.json, exp3_es10_diff.csv, exp3_premium_gap.csv, exp3_vol_ratio.csv.

| Metric | Paper | Replication | Rel. diff. | Verdict | File |
|---|---|---|---|---|---|
| Barrier-strike volatility / ATM, median (held-out) | 1.009 | 1.036 | +2.6% | reproduced | exp3_vol_ratio.csv |
| Share of cells above ATM (held-out) | 66.0% | 65.3% | -1.0% | reproduced | exp3_vol_ratio.csv |
| Fallback share of cells (held-out) | 1.3% | 10.2% | +684.4% | not reproduced | exp3_vol_ratio.csv |
| Barrier-strike volatility / ATM, median (all twelve) | 1.009 | 1.043 | +3.4% | reproduced | exp3_vol_ratio.csv |
| Share of cells above ATM (all twelve) | 66.0% | 67.1% | +1.7% | reproduced | exp3_vol_ratio.csv |
| Fallback share of cells (all twelve) | 1.3% | 8.8% | +580.2% | not reproduced | exp3_vol_ratio.csv |
| Premium gap after smile repricing, median (held-out) | 0.0639 | 0.0460 | -28.0% | partially reproduced | exp3_premium_gap.csv |
| Share of flat gap removed (held-out) | 11.5% | 33.6% | +191.7% | not reproduced | exp3_premium_gap.csv |
| Premium gap after smile repricing, median (all twelve) | 0.0639 | 0.0404 | -36.8% | partially reproduced | exp3_premium_gap.csv |
| Share of flat gap removed (all twelve) | 11.5% | 39.6% | +244.2% | not reproduced | exp3_premium_gap.csv |
| Held-out ES10 difference, flat delta hedge, own price | +0.0372 | +0.0165 [-0.269, 0.085]; inconclusive | -55.5% | not reproduced | exp3_es10_diff.csv |
| Held-out ES10 difference, smile delta hedge, own price | +0.0080, [-0.0156, 0.0321]; inconclusive | -0.0325 [-0.343, 0.033]; inconclusive | -506.3% | not reproduced | exp3_es10_diff.csv |
| Held-out ES10 difference, smile delta hedge, equal premium | -0.0370, [-0.0581, -0.0133] | -0.0772 [-0.390, -0.011]; nonzero-not-beyond | -108.7% | not reproduced | exp3_es10_diff.csv |
| Held-out ES10 level, model-free (superhedge) | 0.264 | 0.385 | +45.9% | partially reproduced | exp3_es10_diff.csv |
| Held-out ES10 level, smile delta hedge, own price | 0.272 | 0.353 | +29.7% | partially reproduced | exp3_es10_diff.csv |
| Held-out ES10 level, smile delta hedge, equal premium | 0.227 | 0.308 | +35.7% | partially reproduced | exp3_es10_diff.csv |

Verdict tally (table rows with a verdict): reproduced 4, partially reproduced 5, not reproduced 7, not computable here 0.

The volatility at the barrier strike is above the at-the-money volatility on about two thirds of the cells, as in the paper (65.3% vs 66.0%); the median ratio is 1.036 (paper 1.009). The fallback share (10.2% held-out) is much higher than the paper's 1.3%, and the share of the flat premium gap removed by the smile (33.6% held-out) is about three times the paper's 11.5%; cause not identified. All held-out ES10 intervals here are much wider than the paper's.

### exp_4: Anatomy of the one-touch shortfall tail: timing vs spot-forward basis decomposition

**What it tests.** Splits each shortfall into a timing component (daily execution) and a spot-forward basis component, and checks how stable the carry is between pricing and touch.

**Executed configuration.** All twelve chains; executed with `--full` (2,000 replicates). The tail is the top decile of premium-unit shortfall.

**Result files** (`results/`): exp4_summary.json, exp4_tail_decomposition.csv, exp4_carry.csv.

| Metric | Paper | Replication | Rel. diff. | Verdict | File |
|---|---|---|---|---|---|
| Shortfall equals the bound on positive-gap episodes | 98.0% | 89.2% | -9.0% | reproduced | exp4_summary.json |
| Tail-decile median timing share, ETFs (pooled) | 0.873 (0.830-0.905) | 0.963 [0.948, 0.976] | +10.4% | partially reproduced | exp4_tail_decomposition.csv |
| Per-episode timing share, ETF upside | 0.87 | 1.029 | +18.3% | partially reproduced | exp4_tail_decomposition.csv |
| Per-episode timing share, ETF downside | 0.85 | 0.916 | +7.8% | reproduced | exp4_tail_decomposition.csv |
| Amount-weighted timing share, ETF upside | 0.82 | 0.898 | +9.5% | reproduced | exp4_tail_decomposition.csv |
| Amount-weighted timing share, ETF downside | 0.82 | 0.334 | -59.3% | not reproduced | exp4_tail_decomposition.csv |
| Basis-only share of the tail, ETF upside | 0.04-0.06 | 0.032 |  | not reproduced | exp4_tail_decomposition.csv |
| Basis-only share of the tail, ETF downside | 0.04-0.06 | 0.165 |  | not reproduced | exp4_tail_decomposition.csv |
| Median timing share over all positive-gap episodes, ETFs | 0.644 | 0.930 | +44.4% | partially reproduced | exp4_tail_decomposition.csv |
| Index group (timing 0.24/0.48 upside, basis median 0.276, 0.26 basis-only; tail-decile 0.396 (0.305-0.511); positive-gap 0.225) | as stated | no index chains |  | not reproduced (no index chains) | - |
| Episodes in the carry analysis | 97,153 | 88,259 | -9.2% | n/a (sample size) | exp4_carry.csv |
| Carry sign preserved | 80% | 70.5% | -11.9% | partially reproduced | exp4_carry.csv |
| Median change in carry c_s - c_0 (per year) | -0.0003 | +0.0019 |  | reproduced (near zero: the difference of 0.0022 is small against the paper's interquartile width of 0.021) | exp4_carry.csv |
| p10 of the carry change | -0.043 | -0.0619 | -43.9% | partially reproduced | exp4_carry.csv |
| p90 of the carry change | +0.028 | +0.0804 | +187.0% | not reproduced | exp4_carry.csv |
| Interquartile width of the carry change | 0.021 ([-0.012, +0.009]) | 0.0491 | +134.0% | not reproduced | exp4_carry.csv |
| Median |c_0| (per year) | 0.020 | 0.0265 | +32.5% | partially reproduced | exp4_carry.csv |
| Share of episodes where the carry moves by more than |c_0| | 38.0% | 49.7% | +30.9% | partially reproduced | exp4_carry.csv |
| ETF units with the forward below spot | 36.2% | 31.0% | -14.4% | partially reproduced | exp4_carry.csv |
| Median carry c_0, ETF units (per year) | +0.008 | +0.0164 | +104.8% | not reproduced | exp4_carry.csv |
| Index units with the forward below spot (68.3%; median carry -1.9% per year) | as stated | no index chains |  | not reproduced (no index chains) | - |

Verdict tally (table rows with a verdict): reproduced 4, partially reproduced 8, not reproduced 6, not computable here 2.

The decomposition agrees with the paper that the shortfall tail is dominated by timing (tail-decile median timing share 0.963 against the paper's 0.873; upside per-episode share above 1 means the basis component is negative in the median). The amount-weighted share is 0.898 upside but 0.334 downside, against 0.82 on both sides in the paper, and the basis-only share of the tail is 3.2% upside and 16.5% downside against 4-6%. Carry statistics: the sign is preserved less often (70.5% vs 80%) and the carry change is more dispersed (interquartile width 0.0491 vs 0.021). The share of ETF episodes whose forward lies below spot is 31.0% (paper, ETF units: 36.2%). Cause not identified.

### exp_5: Discretization benchmark: GBM and Merton jump-diffusion nulls for the timing tail

**What it tests.** Simulates GBM and Merton jump-diffusion nulls (1 jump per year, mean log-jump -0.05, jump volatility 0.08) with the same daily observation grid and compares the realized timing-tail p90 with the null range [2.5%, 97.5%]; realized-volatility recalibrations (W1/W2) are included.

**Executed configuration.** Executed with `--full`: 500 simulated panels (paper: 500), all 21,073 units; 1,000 bootstrap replicates for the realized values (paper: 2,000). Null range [2.5%, 97.5%] of the simulated panels. ETF group = all twelve chains (there is no index group).

**Result files** (`results/`): exp5_summary.json, exp5_null.csv, exp5_range_ratio.csv.

| Metric | Paper | Replication | Rel. diff. | Verdict | File |
|---|---|---|---|---|---|
| Realized timing p90, ETFs | 0.160 | 0.2283 [0.218, 0.239] | +42.7% | partially reproduced | exp5_null.csv |
| Timing p90 against the GBM null (ETF) | realized below null [0.171, 0.190] | realized 0.2283 below null [0.3826, 0.3953]; 100.0% of null panels at or above |  | reproduced (reading: below) | exp5_null.csv |
| Timing p90 against the Merton null (ETF) | inside null [0.146, 0.164]; 12.4% of null panels at or above | below null [0.3404, 0.3520]; 100.0% of null panels at or above |  | not reproduced (reading: below, not inside) | exp5_null.csv |
| Timing p90 with basis at the forward (ETF) | realized 0.180; compatible with the GBM null [0.172, 0.195]; weak excess over the Merton null [0.152, 0.173] | realized 0.2070; GBM null [0.3388, 0.3502]: below; Merton null [0.3076, 0.3173]: below; 100.0% of null panels at or above |  | not reproduced (reading: below both nulls) | exp5_null.csv |
| Timing p90 with basis at spot (ETF) | excess over the null on both groups | realized 0.1994; GBM null [0.3284, 0.3391]: below; Merton null [0.2970, 0.3071]: below; 100.0% of null panels at or above |  | not reproduced (reading: below both nulls) | exp5_null.csv |
| Realized timing p90 with basis at the forward, ETFs | 0.180 | 0.2070 | +15.0% | partially reproduced | exp5_null.csv |
| RV-calibrated GBM null W2 (ETF) | realized 0.160 below [0.165, 0.184]; Pr = 0.998 | realized 0.2284 below [0.3984, 0.4127] (simulation-step variant); 100.0% of null panels at or above |  | reproduced (reading: below) | exp5_null.csv |
| Index group (realized 0.133, 0.194 with basis; null ranges; W2 lower edge, Pr = 0.972) | as stated | no index chains |  | not reproduced (no index chains) | - |
| Range ratio (mean daily log(high/low) over the s.d. of close-to-close returns) | - | realized 0.725-1.247 by chain; Brownian-bridge value 1.596; all twelve chains below it |  | additional diagnostic | exp5_range_ratio.csv |

Verdict tally (table rows with a verdict): reproduced 2, partially reproduced 2, not reproduced 3, not computable here 1.

The realized timing p90 (0.2283) lies below the GBM and Merton null ranges in every null variant and population in the file (all-unit population: null ranges 0.297-0.413), and 100% of null panels are at or above it in the rows shown above. The paper finds realized values below the GBM null but inside the Merton null; here they are also below the Merton null. The null levels themselves are about twice the paper's ([0.3826, 0.3953] vs [0.171, 0.190] for GBM). Cause not identified. For reference, the mean daily log(high/low) over the standard deviation of close-to-close returns of the underlying is 0.725-1.247 by chain, against 1.596 for a Brownian bridge (exp5_range_ratio.csv).

### exp_6: Execution timing variants, trading costs, venue reference prices and dropped touches

**What it tests.** Re-executes the hedge with alternative timing rules (next-day settlement, touch-day spot close, next-day open), per-leg trading costs, venue reference prices and fills for dropped touches.

**Executed configuration.** All twelve chains; 1,000 paired cluster-bootstrap replicates for the ES10 shifts, 2,000 wild-cluster replicates for the dropped-touch share. Costs per leg: 0, 0.5, 1, 2 ticks (tick = USD 0.01), a fee of 15 ticks per leg, and the venue-difference quantiles 0.5 and 0.75; two legs are charged per hedge.

**Result files** (`results/`): exp6_summary.json, exp6_timing.csv, exp6_costs.csv, exp6_dropped.csv, exp6_venue_by_chain.csv.

| Metric | Paper | Replication | Rel. diff. | Verdict | File |
|---|---|---|---|---|---|
| ES10 shift, Next-day settlement | +0.0750 (+0.0600 to +0.0890) | +0.2005 [0.186, 0.215]; reading at 0.05: beyond | +167.4% | not reproduced | exp6_timing.csv |
| ES10 shift, Touch-day spot close | -0.0600 (-0.0730 to -0.0470) | -0.0776 [-0.154, -0.041]; reading at 0.05: nonzero-not-beyond | -29.4% | partially reproduced | exp6_timing.csv |
| ES10 shift, Next-day open with basis ratio | +0.0266 (+0.0196 to +0.0338) | +0.1177 [0.106, 0.129]; reading at 0.05: beyond | +342.5% | not reproduced | exp6_timing.csv |
| ES10 shift, Next-day spot open | -0.0330 (-0.0462 to -0.0199) | +0.0449 [-0.026, 0.081]; reading at 0.05: inconclusive | +236.0% | not reproduced | exp6_timing.csv |
| Reading of the next-day settlement shift | beyond 0.05 | beyond 0.05 |  | reproduced (reading) | exp6_timing.csv |
| Pooled p90 at 1 tick per leg (level) | 0.1956 (from 0.1924) | 0.2458 (from 0.2226) | +25.6% | partially reproduced | exp6_costs.csv |
| Pooled p90 shift at 1 tick per leg | +0.0032 | +0.0231 | +623.0% | not reproduced | exp6_costs.csv |
| Ticks per leg that move the pooled p90 by 0.02 | about 6.5 | 0.868 | -86.7% | not reproduced | exp6_summary.json |
| Pooled p90 under 1% proportional cost | 0.2119 | not computed |  | not reproduced (not computed) | - |
| Pooled p90 with the per-contract fee (ETF = pooled) | 0.220 (ETF 0.182 to 0.233) | 0.6904 (a fee of 15 ticks of USD 0.01) | +213.8% | not reproduced | exp6_costs.csv |
| Pooled p90 with venue reference prices, quantile 0.75 (replication: option-implied forward vs underlying close) | 0.261 | 0.3920 | +50.2% | not reproduced | exp6_costs.csv |
| Pooled p90 with venue reference prices, quantile 0.5 (replication: option-implied forward vs underlying close) | 0.1976 | 0.3043 | +54.0% | not reproduced | exp6_costs.csv |
| Dropped touches filled (count) | 1,781 | 68 | -96.2% | n/a (sample size) | exp6_dropped.csv |
| Filled episodes above the kept p90 (share; reference 0.10) | 0.287 [0.211, 0.359]; above 0.10 | 0.162 [0.064, 0.276]; inconclusive vs 0.10 | -43.6% | partially reproduced (above 0.10 as in the paper, but the interval includes 0.10 and the estimate is below the paper's interval; only 68 episodes) | exp6_dropped.csv |
| Pooling the filled episodes, payoff p90 shift | 0.148 to 0.151 (+0.003) | 0.1451 to 0.1452 (+0.00007) | -97.5% | not reproduced | exp6_dropped.csv |
| Pooling the filled episodes, payoff ES10 shift | 0.265 to 0.278 (+0.013) | 0.3588 to 0.3588 (-0.00003) | -100.2% | not reproduced | exp6_dropped.csv |
| Venue-specific results (Shanghai / Shenzhen reference prices) | as stated | not computed |  | not reproduced (no exchange venue reference prices) | - |

Verdict tally (table rows with a verdict): reproduced 1, partially reproduced 3, not reproduced 10, not computable here 2.

Timing variants: the sign of the touch-day spot close shift (-0.0776) and the 'beyond 0.05' reading of the next-day settlement shift agree with the paper, but the next-day settlement (+0.2005) and next-day open (+0.1177) shifts are much larger than the paper's, and the next-day spot open shift has the opposite sign (+0.0449 vs -0.0330) with an inconclusive reading. Cost levels: the break-even is 0.868 ticks per leg against about 6.5 in the paper, and the per-contract fee raises the pooled p90 from 0.2226 to 0.6904 (paper 0.220); cause not identified. Dropped touches are rare here (68 episodes, 0.07% of touched episodes) against 1,781 in the paper, so the pooled-payoff changes are negligible.

### exp_7: Spot envelope repricing: worst-case constant barrier for a spot-barrier exposure

**What it tests.** Re-prices the exposure at the worst-case constant barrier implied by the spot envelope and compares premium, tail and trigger behaviour with the baseline barrier.

**Executed configuration.** Executed with `--full` (2,000 bootstrap replicates); all twelve chains; barrier grid as in exp_1.

**Result files** (`results/`): exp7_summary.json, exp7_envelope_by_group.csv, exp7_envelope_by_chain.csv.

| Metric | Paper | Replication | Rel. diff. | Verdict | File |
|---|---|---|---|---|---|
| Median envelope/baseline premium ratio, pooled | 1.0063 (+0.63%) | 1.0003 [1.000, 1.001] |  | partially reproduced (near zero: same sign (premium not lower), but the replication median is +0.03% against the paper's +0.63%) | exp7_envelope_by_group.csv |
| Median premium ratio, ETF upside | 1.000 | 1.000 | +0.0% | reproduced | exp7_envelope_by_group.csv |
| Median premium ratio, ETF downside | 1.018 | 1.016 [1.013, 1.020] | -0.2% | reproduced | exp7_envelope_by_group.csv |
| Pooled p90, baseline (premium units) | 0.186 | 0.207 | +11.3% | partially reproduced | exp7_envelope_by_group.csv |
| Pooled p90, envelope | 0.159 | 0.194 | +21.9% | partially reproduced | exp7_envelope_by_group.csv |
| Reduction of the pooled p90 | 0.027 | 0.0133 (computed from the two p90 values) | -50.9% | not reproduced | exp7_envelope_by_group.csv |
| Zero-shortfall share, baseline | 0.538 | 0.603 | +12.0% | partially reproduced | exp7_envelope_by_group.csv |
| Zero-shortfall share, envelope | 0.547 | 0.609 | +11.3% | partially reproduced | exp7_envelope_by_group.csv |
| ES10, baseline | 0.251 | 0.284 | +13.1% | partially reproduced | exp7_envelope_by_group.csv |
| ES10, envelope | 0.232 (lower) | 0.286 (higher than baseline) | +23.4% | not reproduced (the envelope does not lower the ES10) | exp7_envelope_by_group.csv |
| Timing share (median, positive-gap episodes), envelope | 0.54 | 0.938; amount-weighted 0.817 | +73.7% | not reproduced | exp7_envelope_by_group.csv |
| Trigger already holds at pricing, share of episodes | 8.6% | 0.9% | -89.6% | not reproduced | exp7_envelope_by_group.csv |
| Envelope triggers without a spot event, share of triggered cells | 2.46% | 2.27% | -7.9% | reproduced | exp7_envelope_by_group.csv |
| Mean shortfall of those false triggers | 0.0006 | 0.0009 | +44.9% | partially reproduced | exp7_envelope_by_group.csv |
| Envelope-triggered cells | 99,804 | 93,097 | -6.7% | n/a (sample size) | exp7_envelope_by_group.csv |
| Benchmark episodes | 91,117 | 90,512 | -0.7% | n/a (sample size) | exp7_envelope_by_group.csv |
| Index group (premium ratios 1.047 upside, 1.000 downside; 21.7% and 5.9% on index upside) | as stated | no index chains |  | not reproduced (no index chains) | - |

Verdict tally (table rows with a verdict): reproduced 3, partially reproduced 7, not reproduced 4, not computable here 1.

The envelope leaves the median premium nearly unchanged (ratio 1.0003; paper 1.0063) and lowers the pooled p90 by 0.0133 (paper 0.027), but raises the ES10 slightly (0.286 vs 0.284) where the paper reports a fall (0.251 to 0.232). The share of episodes with the trigger already holding at pricing is 0.9% (paper 8.6%). The false-trigger share (2.27%) matches the paper's 2.46% within 10%. Cause not identified.

### exp_8: Domain of the finite-strike double-no-touch theorem: Assumption (A) and the continuity premise on real chains

**What it tests.** Measures on how many (pricing day, lower barrier, upper barrier) cells Assumption (A) of the finite-strike double-no-touch theorem holds (clause failures, price clause, strikes between the barriers) and audits the continuity premise (gap days, T1 term).

**Executed configuration.** All twelve chains, all units, lower barriers 0.90/0.92/0.95 and upper barriers 1.05/1.08/1.10 (nine pairs), 2,000 wild-cluster bootstrap replicates, 90% intervals. Early period = pricing years up to 2019 (the panel starts in 2016), late period = from 2020.

**Result files** (`results/`): exp8_summary.json, exp8_pooled.csv, exp8_period.csv, exp8_by_chain.csv.

| Metric | Paper | Replication | Rel. diff. | Verdict | File |
|---|---|---|---|---|---|
| Pooled share of cells with Assumption (A) | 72.9% (CI 0.705-0.754) | 50.5% [48.8%, 52.3%] | -30.7% | partially reproduced | exp8_pooled.csv |
| Failures: lower barrier within two strikes of the chain end (share of failing cells) | 60.9% | 72.3% | +18.7% | partially reproduced | exp8_pooled.csv |
| Failures: upper barrier within two strikes of the chain end | 57.4% | 51.4% | -10.4% | partially reproduced | exp8_pooled.csv |
| Failures: fewer than two strikes between the barriers | 2.9% | 0.47% | -83.7% | not reproduced | exp8_pooled.csv |
| Failures: price clause | 0% (never fails) | 0.42% of failing cells (132 cells) |  | partially reproduced (near zero, but the clause does fail on some cells) | exp8_pooled.csv |
| Share of cells with (A) by chain, lowest | 36.7% (510050) | 0.6% (HYG) |  | not reproduced | exp8_by_chain.csv |
| Share of cells with (A) by chain, highest | 91.0% (588000) | 86.8% (GDX) |  | reproduced | exp8_by_chain.csv |
| (A) share, early period (paper: 2015-2019; replication: pricing years up to 2019) | 24.2% (0.172-0.312) | 40.4% [38.7%, 42.2%] | +66.9% | not reproduced | exp8_period.csv |
| (A) share, late period (from 2020) | 77.7% (0.762-0.792) | 58.2% [56.7%, 59.7%] | -25.1% | partially reproduced | exp8_period.csv |
| (A) share rises from the early to the late period | yes | yes (40.4% to 58.2%) |  | reproduced | exp8_period.csv |
| Within-chain rise, 510050 (23.6% to 51.3%) | as stated | no 510050 chain; the chain with the most early cells, SLV: 63.8% to 96.2% |  | not reproduced (no 510050 chain) | exp8_period.csv |
| Median listed strikes, early period | 11 | 14 | +27.3% | partially reproduced | exp8_period.csv |
| Median listed strikes, late period | 15 | 17 | +13.3% | partially reproduced | exp8_period.csv |
| Median strikes between the barriers, pooled | 7 | 8 | +14.3% | partially reproduced | exp8_pooled.csv |
| Gap days on (A) cells, pooled share | 29.3% | 25.5% | -12.8% | partially reproduced | exp8_pooled.csv |
| Gap-day share by chain, highest | 36.7% (000300) | 35.4% (EWZ) |  | reproduced | exp8_by_chain.csv |
| T1 attains the minimum on (A) cells, by chain, lowest | 76% (range 76-98%) | 29.4% (HYG) |  | not reproduced | exp8_by_chain.csv |
| T1 attains the minimum on (A) cells, by chain, highest | 98% | 70.9% (GDX) |  | not reproduced | exp8_by_chain.csv |
| Replacing the bound by T1 raises it, share of (A) cells, pooled | 0.27% (range 0.00-1.57%) | 6.80% |  | not reproduced | exp8_pooled.csv |
| Cells | 53,361 cells / 17,787 units | 47,457 | n/a | n/a (sample size) | exp8_pooled.csv |

Verdict tally (table rows with a verdict): reproduced 3, partially reproduced 9, not reproduced 6, not computable here 1.

Assumption (A) holds on 50.5% of cells (paper 72.9%, interval 70.5-75.4%); the rise from the early to the late period (40.4% to 58.2%) is present as in the paper, but both levels differ. The failure pattern is dominated by the barrier-within-two-strikes clauses as in the paper (72.3% lower, 51.4% upper). The share of cells with (A) varies from 0.6% (HYG) to 86.8% (GDX) by chain. The share of (A) cells where replacing the bound by T1 raises it is 6.80% (paper 0.27%). Strike range: in a separate check on one slice (SLV, 2023) widening the strike band around the first-day spot from 0.15 to 0.40 raised the (A) share from 0.285 to 0.951; that check is not stored in results/. Other gaps: cause not identified.

### exp_9: Two finite-strike routes to the DNT upper bound: closed form vs capped linear program, chain repair, nesting and cost residual

**What it tests.** Computes the DNT upper bound by the closed form and by a capped linear program (cap 200 contracts per leg, extra knot at 1.5 times the top strike) on raw and repaired (support / L1 / Linf) chains and checks nesting, agreement, the cost residual and a flat Black-Scholes sanity check.

**Executed configuration.** All units (no subsampling), nine barrier pairs; 1,000 bootstrap replicates for the Spearman interval (paper: 2,000). HiGHS linear programs; runtime 901 s.

**Result files** (`results/`): exp9_summary.json, exp9_nesting.csv, exp9_repair.csv, exp9_spearman.csv, exp9_consistency.csv, exp9_cost.csv, exp9_bs.csv, exp9_by_chain.csv.

| Metric | Paper | Replication | Rel. diff. | Verdict | File |
|---|---|---|---|---|---|
| Repaired chains (support) nest (closed form <= LP) | 100% | 100.0% | +0.0% | reproduced | exp9_nesting.csv |
| Repaired chains (l1) nest (closed form <= LP) | 100% | 100.0% | +0.0% | reproduced | exp9_nesting.csv |
| Repaired chains (linf) nest (closed form <= LP) | 100% | 100.0% | +0.0% | reproduced | exp9_nesting.csv |
| Raw settlement chains nest | 54.3% | 4.0% | -92.7% | not reproduced | exp9_nesting.csv |
| Spearman(violation, repair size), support | 0.864 (threshold 0.3 met) | 0.876 [0.870, 0.882] | +1.4% | reproduced | exp9_spearman.csv |
| Spearman(violation, repair size), l1 | 0.864 (threshold 0.3 met) | 0.868 [0.862, 0.874] | +0.5% | reproduced | exp9_spearman.csv |
| Spearman(violation, repair size), linf | 0.864 (threshold 0.3 met) | 0.873 [0.868, 0.879] | +1.1% | reproduced | exp9_spearman.csv |
| Mean violation of the repaired chains | 4.62e-5 (CI [4.11, 4.93]e-5) | maximum 1.1e-12 / 2.5e-12 / 6.4e-12 (support / L1 / Linf); mean not reported |  | not reproduced (replication violations are numerically zero) | exp9_nesting.csv |
| Lower <= upper violations before tolerance, share of cells | 0.16% (42 of 26,253) | 26.01% (8,299 of 31,910) | +16156.6% | not reproduced | exp9_consistency.csv |
| Lower <= upper violations after tolerance | 0 | 4,811 of 31,910 (15.1%); 0 of 732 cells with an arbitrage-free raw chain |  | not reproduced | exp9_consistency.csv |
| Closed form and LP agree, repaired chain (support) | 96.8-97.0% | 92.2% |  | reproduced | exp9_nesting.csv |
| Closed form and LP agree, repaired chain (l1) | 96.8-97.0% | 92.6% |  | reproduced | exp9_nesting.csv |
| Closed form and LP agree, repaired chain (linf) | 96.8-97.0% | 96.3% |  | reproduced | exp9_nesting.csv |
| Cap binds on repaired cells | 99.8% | 100.0% | +0.2% | reproduced | exp9_nesting.csv |
| Cost arm (1 tick): negative upper bounds, share of cells | 0.31% (96 of 30,483) | 57.6% (36,362 of 63,170) | +18177.8% | not reproduced | exp9_cost.csv |
| Cost arm (1 tick): inversions, share of cells | 0.44% (133 of 30,483) | 71.9% (45,446 of 63,170) | +16388.9% | not reproduced | exp9_cost.csv |
| Median repair size, support (ticks; measure 'max') | 0.80 | 11.33 | +1316.7% | not reproduced | exp9_repair.csv |
| Median repair size, l1 (ticks; measure 'max') | 0.97 | 10.58 | +991.1% | not reproduced | exp9_repair.csv |
| Median repair size, linf (ticks; measure 'max') | 0.50 | 7.50 | +1400.0% | not reproduced | exp9_repair.csv |
| 510050 closing-price arm (9,087 cells: 123 negative upper bounds, 293 inversions vs 31 and 125 at settlement) | as stated | no 510050 chain; all replication option prices are daily closes |  | not reproduced (no 510050 chain) | - |
| Flat BS price <= upper bound (support repair) | 86.1% (expected >= 99%, not met) | 86.4% | +0.4% | reproduced | exp9_bs.csv |
| Flat BS price <= upper bound (L1 repair) | 86.1% (expected >= 99%, not met) | 85.4% | -0.8% | reproduced | exp9_bs.csv |
| Flat BS price <= upper bound (Linf repair) | 86.1% (expected >= 99%, not met) | 89.7% | +4.2% | reproduced | exp9_bs.csv |
| The >= 99% expectation for the flat BS check | not met | not met (86.4% / 85.4% / 89.7%; raw chains 14.2%) |  | reproduced | exp9_bs.csv |
| Cells | 53,592 | 47,457 | n/a | n/a (sample size) | exp9_summary.json |

Verdict tally (table rows with a verdict): reproduced 14, partially reproduced 0, not reproduced 9, not computable here 1.

Qualitative findings reproduced: repaired chains nest 100% for all three repairs, the Spearman association between the raw violation and the repair size is 0.87-0.88 (threshold 0.3 met; paper 0.864), the cap binds on all repaired cells and the flat Black-Scholes check fails the >= 99% expectation as in the paper (85.4%-89.7% vs 86.1%). Not reproduced: raw chains nest on only 4.0% (paper 54.3%), the lower<=upper consistency violations (26.0% of (A) cells before tolerance) are far more frequent than the paper's 0.16%, the cost arm gives negative upper bounds on 57.6% of cells (paper 0.31%) and the repair medians are 7.5-11.3 ticks against 0.5-0.97. Closed form and LP agree on 92.2%-96.3% of the (A) cells (paper 96.8-97.0%). Cause not identified. The repair median in the file is reported for two measures (max and sum); the table uses 'max'.

### exp_10: Where the conservatism lives: sharp vs conservative upper bound on the one-sided double-barrier event q

**What it tests.** Compares the sharp and the conservative upper bound on the one-sided double-barrier event q (cases I-III), the location of the worst-case point z*, the lower-bound gap, and a time-bias arm (earliest units against the rest).

**Executed configuration.** All units, three diagonal pairs (0.90, 1.05), (0.92, 1.08), (0.95, 1.10); 63,219 cells; time-bias arm with the earliest 120 clean units per chain.

**Result files** (`results/`): exp10_summary.json, exp10_time_bias.csv, exp10_by_chain.csv.

| Metric | Paper | Replication | Rel. diff. | Verdict | File |
|---|---|---|---|---|---|
| Sharp = conservative upper bound, share of cells | 94.25% of 88,743 | 80.76% of 63,219 | -14.3% | partially reproduced | exp10_summary.json |
| Same, earliest-units arm | 94.45% | 80.93% | -14.3% | partially reproduced | exp10_summary.json |
| Case II share | 47.4% | 71.3% | +50.3% | not reproduced | exp10_summary.json |
| Case III share | 46.9% | 9.5% | -79.7% | not reproduced | exp10_summary.json |
| Case I share | 5.75% | 19.24% | +234.5% | not reproduced | exp10_summary.json |
| Case-I gap, median | 0.040 | 0.0081 | -79.9% | not reproduced | exp10_summary.json |
| Case-I gap, p90 | 0.097 | 0.0385 | -60.3% | not reproduced | exp10_summary.json |
| Case-I gap, maximum | 0.243 | 0.6667 | +174.3% | not reproduced | exp10_summary.json |
| z* above the top strike, share of case-I cells | 86.9% (4,435 cells) | 36.8% | -57.6% | not reproduced | exp10_summary.json |
| z* (forward units), median | 1.28 (range 1.14-2.38) | 1.051 (range 0.904-1.286) |  | not reproduced | exp10_summary.json |
| Conservative family selected (cells) | G^II 4,402; G^I 702 | over all 63,219 cells: G^I 56,994, G^II 31, G^III 6,194 |  | not reproduced (counts over all cells, not case-I cells; not like-for-like) | exp10_summary.json |
| q lower-bound gap, median | 0.038 | 0.0095 | -74.9% | not reproduced | exp10_summary.json |
| q lower-bound gap, p90 | 0.089 | 0.0766 | -13.9% | partially reproduced | exp10_summary.json |
| Lower bounds coincident | 2.42% | 31.5% | +1203.2% | not reproduced | exp10_summary.json |
| Time bias, weighted within-chain difference in the case-I share | +0.0015, 90% [-0.028, 0.030]; inconclusive | -0.0611 [-0.085, -0.040]; beyond (delta = 0.02) |  | not reproduced (opposite sign, and the reading is beyond delta instead of inconclusive) | exp10_time_bias.csv |

Verdict tally (table rows with a verdict): reproduced 0, partially reproduced 3, not reproduced 12, not computable here 0.

Sharp equals conservative on 80.76% of cells (paper 94.25%); case I is 19.24% (paper 5.75%), case II 71.25% (47.4%), case III 9.51% (46.9%). Case-I gaps are smaller than the paper's (median 0.0081 vs 0.040), z* is more often inside the strike range (36.8% above the top strike vs 86.9%), and the lower bound coincides on 31.5% of cells (paper 2.42%). The time-bias estimator is -0.0611 with a 90% interval [-0.085, -0.040], i.e. beyond the margin of 0.02, whereas the paper reports +0.0015 and inconclusive. Cause not identified.

### exp_11: Does fixing a marginal narrow the double-touch interval? Sharp r bounds under two constructed marginals

**What it tests.** Builds two constructed marginals (density and atomic) and measures how much fixing a marginal narrows the interval of the double-touch event r relative to the conservative interval.

**Executed configuration.** Executed with every 4th unit of each chain (a 1-in-4 subsample) and nine barrier pairs; the paper's configuration uses all units. 1,000 bootstrap replicates (paper: 2,000).

**Result files** (`results/`): exp11_summary.json, exp11_by_chain.csv.

| Metric | Paper | Replication | Rel. diff. | Verdict | File |
|---|---|---|---|---|---|
| Median interval width, density marginal | 0.145 | 0.0268 | -81.5% | not reproduced | exp11_summary.json |
| Median interval width, atomic marginal | 0.146 | 0.0294 | -79.9% | not reproduced | exp11_summary.json |
| Median interval width, conservative | 0.147 | 0.0311 | -78.9% | not reproduced | exp11_summary.json |
| Density sharp width / conservative width, median (90% CI) | 0.983 (0.981-0.985) | 0.941 (cluster CI not computed for the density ratio) | -4.3% | reproduced (within 10%, same direction; interval of the paper not covered) | exp11_summary.json |
| Density ratio, Q1 / p90 | 0.922 / 0.998 | 0.824 / 0.990 | -10.7% / -0.8% | partially reproduced | exp11_summary.json |
| Density ratio by chain, range | 94.1%-99.4% | 0.897-0.966 on the nine chains with a positive conservative width; 0.373 (EFA) and 0.0 (HYG) where the conservative width is near zero (see exp11_by_chain.csv) | n/a | not reproduced | exp11_by_chain.csv |
| Atomic ratio, median; share of cells where atomic and conservative coincide | 1.000; about half of cells | 1.000; 66.0% of cells | 0.0%; +32% on the share | partially reproduced | exp11_summary.json |
| Lower r bound trivial | 94.8% of 160,083 cells | 98.5% of the 47,457 cells (atomic marginal: 96.4%) | +3.9% | reproduced (within 10%) | exp11_summary.json |
| Partition checks | hold everywhere | hold on all 47,457 cells (conservative and atomic) | n/a | reproduced | exp11_summary.json |
| Cells | 101,337 | 47,457 | n/a | n/a (sample size) | exp11_summary.json |

The median widths are about five times smaller than the paper's; the cause of this gap in absolute width is not identified. The qualitative result of the paper holds: the sharp interval given either marginal is only slightly narrower than the conservative one (density ratio median 0.941, atomic 1.000), the ordering of the widths (density < atomic < conservative) is the paper's, and the lower bound is trivial on almost all cells. The 47,457 cells are a 1-in-4 unit subsample of the panel (cells of the paper: 101,337 and 160,083).

### exp_12: Size-dependent impact on the forward leg: immediate execution vs optimized multi-day splits (MS2)

**What it tests.** Evaluates ES10 of the forward leg under linear and concave propagator impact (participation 0.1% and 1% of average daily volume, half-life 1 day) for immediate execution, equal splits (2, 3, 5, 10 days) and optimized splits (OPT, and OPT-S with a retracement drift).

**Executed configuration.** Held-out touch days 2024-01-01 to 2026-06-30 (17,463 episodes, 30 touch-month clusters); development sample before 2024 (71,978 episodes) used to choose inventory penalties; 1,000 bootstrap replicates. Linear and concave impact; sensitivity scenarios (Y = 0.5/2.0, half-life 0.5/2.0, VWAP fill, lower/upper barrier only, penalty per ETF, book arm, barrier-gap fill, paper-magnitude drift) are in the files below.

**Result files** (`results/`): exp12_summary.json, exp12_es10.csv, exp12_verdicts.csv.

| Metric | Paper | Replication | Rel. diff. | Verdict | File |
|---|---|---|---|---|---|
| ES10 of immediate execution, s = 0.1% of daily volume (linear impact) | 0.240 | 0.292 | +21.7% | partially reproduced | exp12_es10.csv |
| ES10 of immediate execution, s = 1% | 0.256 | 0.319 | +24.4% | partially reproduced | exp12_es10.csv |
| Rise of the immediate-execution ES10 from 0.1% to 1% | 0.016 | 0.0263 (computed from the two ES10 values) | +64.6% | not reproduced | exp12_es10.csv |
| ES10 of the 5-day equal split, s = 0.1% | 0.281 | 0.449 | +59.9% | not reproduced | exp12_es10.csv |
| 5-day split worse than immediate execution | yes (0.281 vs 0.240) | yes (0.449 vs 0.292) |  | reproduced (reading) | exp12_es10.csv |
| IMM minus OPT ES10 difference, s = 0.1%, linear | +0.0087 [0.0027, 0.0181] | +0.0041 [0.0007, 0.0082]; reading at 0.02: equivalent | -53.2% | reproduced | exp12_verdicts.csv |
| IMM minus OPT ES10 difference, s = 0.1%, concave | +0.0081 [0.0020, 0.0176] | +0.0035 [0.0000, 0.0076]; reading at 0.02: equivalent | -57.0% | reproduced | exp12_verdicts.csv |
| IMM minus OPT ES10 difference, s = 1%, linear | +0.0153 (1%: model-dependent) | +0.0031 [-0.0047, 0.0131]; reading at 0.02: equivalent | -79.4% | not reproduced | exp12_verdicts.csv |
| IMM minus OPT ES10 difference, s = 1%, concave | +0.0118 (1%: model-dependent) | -0.0013 [-0.0093, 0.0087]; reading at 0.02: equivalent | -111.0% | not reproduced | exp12_verdicts.csv |
| TWAP2 minus OPT ES10 difference, s = 1%, linear | equivalent to zero | +0.0410 [0.0288, 0.0490]; beyond |  | not reproduced (reading is beyond delta, not equivalent) | exp12_verdicts.csv |
| OPT minus OPT-S ES10 difference, s = 1%, linear | -0.0370 [-0.0567, -0.0200]; beyond -delta | -0.0116 [-0.0152, -0.0074]; equivalent-and-nonzero | +68.5% | not reproduced | exp12_verdicts.csv |
| OPT minus OPT-S ES10 difference, s = 1%, concave | -0.0380 | -0.0126 [-0.0161, -0.0083]; equivalent-and-nonzero | +66.9% | not reproduced | exp12_verdicts.csv |
| Fill at the barrier: sign of IMM minus OPT (negative: immediate execution best) | -0.011 to -0.031 | -0.0353 to -0.0039 (all four size/model cases negative) |  | partially reproduced (sign reversal reproduced; the 0.1% cases (-0.0039, -0.0045) lie outside the paper's range) | exp12_verdicts.csv |
| Book arm: largest change of the IMM-OPT and OPT-OPT-S differences | < 0.002 | 0.0005 (largest change over all twelve comparisons: 0.0107, TWAP10-OPT) |  | reproduced (IMM-OPT and OPT-OPT-S only; TWAP10-OPT changes by 0.0107) | exp12_verdicts.csv |
| Held-out episodes | 23,678 | 17,463 | -26.2% | n/a (sample size) | exp12_summary.json |
| Touch-month clusters | 30 | 30 | +0.0% | n/a (sample size) | exp12_summary.json |
| Index arm (no gain) and futures arm | as stated | no index chains; no futures |  | not reproduced (no index chains) | exp12_summary.json |

Verdict tally (table rows with a verdict): reproduced 4, partially reproduced 3, not reproduced 7, not computable here 1.

The sign and ordering of the paper's findings are reproduced: optimized splits lower the ES10 slightly at 0.1% participation (+0.0041 and +0.0035, inside the paper's intervals), equal splits are much worse than immediate execution (5-day split 0.449 vs 0.292), the barrier-gap fill reverses the sign of IMM minus OPT (-0.0353 to -0.0039), and the book arm changes the IMM-OPT and OPT-OPT-S differences by at most 0.0005. Differences: the ES10 levels are higher (0.292/0.319 vs 0.240/0.256), the 1% IMM-OPT differences are about zero (+0.0031, -0.0013) rather than +0.0153 and +0.0118, TWAP2-OPT at 1% is 'beyond' (+0.0410) rather than equivalent, and OPT minus OPT-S at 1% is -0.0116 (equivalent and nonzero) rather than -0.0370 (beyond). Cause not identified.

### exp_13: A volatility band on the one-touch bound: uncertain-volatility model with listed options as constraints (EXP17)

**What it tests.** Solves the uncertain-volatility band (volatility between the 1st and 99th percentile of five-day realized volatility) on a ln x grid with listed options as constraints, for one-touch barriers 1.05 and 1.10, at 252 and 2016 steps per year, with an extrapolation and a barrier-grid correction on a subsample.

**Executed configuration.** 150 of 2,434 panel cells solved (evenly spaced; paper: 1,246 cells), a 30-cell subsample with 504 and 1,008 steps per year (paper: 135 cells); barriers 1.05 and 1.10; extrapolation orders 0.5/0.75/1.0; barrier-offset correction 0.0012 for b = 1.10. Solver time 1,214 s.

**Result files** (`results/`): exp13_summary.json, exp13_by_barrier.csv, exp13_by_chain.csv, exp13_convergence.csv, exp13_extrapolation.csv, exp13_grid_correction.csv.

| Metric | Paper | Replication | Rel. diff. | Verdict | File |
|---|---|---|---|---|---|
| Cells with a feasible band (share of solved cells; h = 1/252) | 99.5% (1,240 of 1,246) | 63.3% of 150 solved cells (both barriers); 62.0% at h = 1/2016 | -36.4% | partially reproduced | exp13_by_barrier.csv |
| Infeasible cells confined to the STAR 50 chains | six failures, all STAR 50 | feasible share by chain (b = 1.05) from 0.0% (XLU, 1 cell) to 87.5% (KRE); not confined to a few chains |  | not reproduced (no STAR 50 chains) | exp13_by_chain.csv |
| Median narrowing of the one-touch upper bound after extrapolation to h -> 0, b = 1.05 (orders 0.5-1.0) | about 2% (1.5-2.7% by order) | 0.3% to 1.1% (order 0.75: 0.9%) |  | not reproduced | exp13_extrapolation.csv |
| Median narrowing of the one-touch upper bound after extrapolation to h -> 0, b = 1.1 (orders 0.5-1.0) | about 2% (1.5-2.7% by order) | 4.9% to 5.9% (order 0.75: 5.6%) |  | not reproduced | exp13_extrapolation.csv |
| Median narrowing at daily steps (h = 1/252), b = 1.05 | about 5% | 3.6% | -28.7% | partially reproduced | exp13_by_barrier.csv |
| Median narrowing at daily steps, b = 1.10, corrected grid | 4.9% | 1.3% (18 cells) | -73.7% | not reproduced | exp13_grid_correction.csv |
| Median narrowing at daily steps, b = 1.10, original grid (paper: 13.3%, superseded value) | 13.3% | 8.6% on the grid-correction subsample; 8.9% on all solved cells |  | n/a (superseded value) | exp13_grid_correction.csv |
| Convergence slope, median, b = 1.05 | 1.23 | 1.297 | +5.5% | reproduced | exp13_convergence.csv |
| Convergence slope, median, b = 1.10 | 1.27 | 1.302 | +2.5% | reproduced | exp13_convergence.csv |
| Solver failures (band value above the model-free bound), share of rows | 0.40% (10 of 2,492) | 9.2% (66 of 720 rows at the original grid) | +2184.3% | not reproduced | exp13_summary.json |
| Out-of-sample band violation, two-expiry cells | 55.3% (657 of 1,187) | 28.1% (683 of 2,434) | -49.3% | partially reproduced | exp13_summary.json |
| Cells in the full panel / cells solved | 1,246 | 2,434 in the panel; 150 solved (subsample 30 cells with extra step sizes) | +95.3% | n/a (sample size) | exp13_summary.json |

Verdict tally (table rows with a verdict): reproduced 2, partially reproduced 3, not reproduced 4, not computable here 1.

Run on 150 of the 2,434 panel cells. The band narrows the one-touch upper bound by 0.3%-1.1% (b = 1.05) and 4.9%-5.9% (b = 1.10) after extrapolation, against about 2% (1.5%-2.7%) in the paper; the feasible share is 63.3% against 99.5%; the convergence slopes (1.297 and 1.302) match the paper's 1.23 and 1.27 within 10%. The out-of-sample violation share is 28.1% against 55.3%. The corrected-grid narrowing at b = 1.10 (1.3%) is far below the paper's 4.9%, while the original-grid reading (8.6% on the subsample) is below the paper's superseded 13.3%. Cause not identified. The feasible share by chain ranges from 0.0% (XLU, 1 cell) to 87.5% (KRE).

## 3. Deviations from the paper

### Data

| Item | Paper | Replication |
|---|---|---|
| Option chains | 12 Chinese chains (Tushare Pro): ETF options and three CFFEX index options | 12 US ETF option chains; no index-option group, hence no ETF/index split (all ETF/index comparisons are ETF-only) |
| Chains | held-out set = all chains except 510050, 000300, 159919 | confirmatory (nine): XLF, EFA, SLV, HYG, GDX, FXI, XLU, EWZ, KRE; inspected (three): GLD, TLT, EEM. The held-out/inspected split therefore differs from the paper's (the paper's inspected set contains an index chain) |
| Option price and volume | exchange settlement price and settlement-day volume | daily close and volume of each listed contract, used as settlement price and volume |
| Exercise style | European (put-call parity forward and discount factor) | American-style options; the parity fit is applied as if exercise were European, and early-exercise value is not modelled. No result file isolates its effect |
| Tick | exchange tick of the Chinese contracts | USD 0.01 (a tick-denominated quantity such as a cost of 1 tick or a repair of 0.5 ticks refers to this tick) |
| Sample | 2015-2026 | 2016-2026 (expiry months 2016-01 to 2026-09); the early period of the period split is therefore pricing years up to 2019 instead of 2015-2019 |
| Underlying | index / ETF bars | QuantX Dataloader daily bars, split-adjusted and not dividend-adjusted so that spot and strikes are in the same unit. The provider's `data_source` field reads "massive" for all twelve underlyings in the cached provider responses (checked outside `results/`); it is not recorded in any file in `results/`. No underlying was found to come from a different source |
| Strike band | not specified | 0.40 around the first-day spot of each chain. In a separate check on one slice (SLV, 2023, not stored in `results/`), widening the strike band from 0.15 to 0.40 raised the share of cells with Assumption (A) from 0.285 to 0.951, i.e. the strike range of the chain matters for exp_8-exp_10; whether it explains the remaining differences is not isolated |
| Instruments excluded | - | none. XLU is retained although few of its contracts are listed (37 pairs have no contracts; 134 screened units; 10 clusters in exp_8); GDX has 123 monthly expiries instead of 129 (`screen_summary.csv`) |

### Reductions of the configuration

See the configuration table in section 1: exp_11 runs on every 4th unit instead of all units, exp_13 on 150 of 2,434 cells (30 instead of 135 subsample cells), and the bootstrap replicate counts of exp_1, exp_6, exp_9, exp_10, exp_11 and exp_12 are 1,000 instead of 2,000. exp_2, exp_3, exp_4, exp_5 and exp_7 run with the paper's replicate counts (`--full`).

### Interpretations of details the paper does not specify

| Detail | Value used |
|---|---|
| Pricing days | drawn in the 45 calendar days before each monthly (third-Friday) expiry |
| Synthetic forward on the touch day | the three strikes nearest the touch-day close, each leg traded at least once (volume >= 1) |
| ATM volatility (exp_3) | contracts with volume >= 1 |
| Shortfall equals the bound (exp_4) | within 1e-9 in payoff units; trigger-day carry needs a remaining life of at least 1e-9 years |
| Bootstrap seeds and blocks | fixed seeds; simulated null panels in blocks of 100 |
| Dropped-touch bootstrap (exp_6) | 2,000 wild-cluster replicates |
| Venue difference (exp_6) | quantile of \|F_s / S_c - exp(c tau_s)\| S_c over all unit-days of a chain (option-implied forward against the underlying close); the paper uses exchange venue reference prices |
| Cost fee (exp_6) | CNY 15 per contract expressed as 15 ticks per leg (the paper's CNY 15 fee against a CNY 1 tick on ETF options) |
| Piecewise-constant density marginal (exp_11) | 8 sub-intervals per segment; 2 sub-segments per interval between vertices; 3 segments in the tail; density floor 1e-12 |
| Clean unit (exp_10) | the convexified curve moves no listed price by more than 1 tick |
| Tolerances (exp_8-exp_10) | barrier coincides with a listed strike within 1e-9 (forward units); closed form and LP agree within 1e-6; closed form <= LP tested with a numerical tolerance of 1e-7 besides the paper's 2 tick max_K 1/\|K - barrier\|; dominance slack 1e-9; 25 dense points per knot interval |
| Impact penalty (exp_12) | inventory penalty 1e-5 (0.1%) and 1e-6 (1%) from the paper; a penalty-per-ETF grid {1e-7, 1e-6, 1e-5, 1e-4} chosen on the development sample for the sensitivity scenario; drift ramp 0.5, 1, 1, 1 times 0.0022 for the OPT-S sensitivity |
| Uncertain-volatility solver (exp_13) | bundle method with at most 400 oracle calls and 400 cuts; a slack of 0.25 tick added to the static feasibility limit when the half-tick boxes cannot be met (American-style settlement prices) |
| exp_13 cell count | 2,434 cells in the US panel against 1,246 in the paper; 150 evenly spaced cells solved |

### Where the implementation differs from the experiment text

- exp_5: the "ETF" rows use all twelve chains; there is no index group, so none of the paper's index null rows can be formed.
- exp_6: venue reference prices are replaced by the option-implied forward against underlying close difference (above); the 1% proportional cost scenario is not implemented; 68 dropped touches are filled (paper: 1,781).
- exp_7: the spot envelope uses the barrier b min(1, 1/x0) for upper and b max(1, 1/x0) for lower barriers (`exp7_summary.json`); with the envelope switched off the baseline is reproduced exactly (maximum absolute difference 0 in premium, contracts and shortfall).
- exp_9: the repair-size medians exist for two measures (maximum and sum over strikes) in `exp9_repair.csv`; the paper's measure is not specified and the comparison table uses the maximum. The cost arm covers all twelve chains (63,170 cells), not ten, and there is no closing-price arm because all replication option prices are closes.
- exp_12: no futures arm, no index arm; the book arm is implemented as one order per chain, touch day and side with the window ending at the earliest expiry.
- exp_13: the band uses all listed options as constraints with the half-tick boxes and the slack above; the paper's STAR 50 failures cannot occur.

## 4. Not reproduced for substantive reasons

| Item | Reason |
|---|---|
| Index-chain groups (CFFEX index options): the index rows of exp_2, exp_4, exp_5, exp_7 and the index arm of exp_12; ETF/index splits | no index-option chains in the panel; index options were not available from the data provider used. Every such metric is marked "not reproduced (no index chains)" |
| Chinese exchange-specific items: SSE/SZSE venue reference prices (exp_6 venue-specific numbers of 0.261 and 0.1976) | the replication has no venue reference prices; it uses an option-implied forward against the underlying close, a different quantity, so the numbers are shown but are not a like-for-like test |
| 1% proportional cost (exp_6, 0.2119) | not implemented |
| Futures arm of exp_12 | no futures leg in the panel |
| STAR 50 failures of exp_13 (six of 1,246 cells) | no STAR 50 chains; infeasible cells in the replication are spread over the US chains (feasible share by chain from 0.0% (XLU, 1 cell) to 87.5% (KRE) at b = 1.05) |
| 510050-specific results: the within-chain rise of (A) (23.6% to 51.3%), the 510050 closing-price arm of exp_9, the by-chain extremes of exp_8 named for 510050, 588000 and 000300 | the chains do not exist in the replication panel; the replication's extremes are reported by US chain in the exp_8 table |
| Sample sizes (97,155 touched episodes, 1,781 dropped touches, 1,246 cells, etc.) | the US panel has different counts by construction; shown in the tables as sample sizes and not scored |
