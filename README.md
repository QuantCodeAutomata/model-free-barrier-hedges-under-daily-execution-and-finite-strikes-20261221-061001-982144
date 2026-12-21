# Model-free barrier hedges under daily execution and finite strikes

Replication of Wanyu Zhang, *Model-free barrier hedges under daily execution and finite strikes*
(arXiv:2612.31083, 2026), https://arxiv.org/abs/2612.31083.

The paper executes the finite-strike model-free one-touch superhedge (Azéma–Yor / Brown–Hobson–Rogers) and the
double-barrier (Cox–Obłój) bounds on realised daily paths of listed option chains, and measures the shortfall of the
executed hedge in premium and payoff units. The repository implements thirteen experiments:

| Script | Content (paper section) |
|---|---|
| `exp.exp1_onetouch` | One-touch superhedge executed on realised daily paths: shortfall distribution, frozen criteria (Sec. 5.1) |
| `exp.exp2_benchmark` | Black-Scholes daily delta hedge vs the superhedge, equal premium and own model price (Sec. 5.2) |
| `exp.exp3_smile` | Smile-consistent benchmark, volatility at the barrier strike (Sec. 5.2, S5.18) |
| `exp.exp4_anatomy` | Timing vs spot-forward basis decomposition of the shortfall tail, carry stability (Sec. 5.3) |
| `exp.exp5_nulls` | GBM and Merton jump-diffusion nulls for the timing tail, realised-volatility recalibration (Sec. 5.3) |
| `exp.exp6_variants` | Execution timing variants, trading costs, venue reference prices, dropped touches (Sec. 5.4) |
| `exp.exp7_envelope` | Spot envelope repricing (Sec. 5.4) |
| `exp.exp8_domain` | Domain of Assumption (A) of the double-no-touch bounds, continuity audit (Sec. 6) |
| `exp.exp9_dnt_lp` | Closed form vs capped linear program for the DNT upper bound, repairs, nesting, cost arm (Sec. 6) |
| `exp.exp10_conservatism` | Sharp vs conservative upper bound on the one-sided double-barrier event q (Sec. 7) |
| `exp.exp11_marginal` | Sharp double-touch (r) bounds under two constructed marginals (Sec. 7) |
| `exp.exp12_impact` | Size-dependent impact on the forward leg, immediate vs optimised splits (S12.1) |
| `exp.exp13_uvm` | Uncertain-volatility band on the one-touch bound (S12.2) |

## Data

The paper's twelve Chinese option chains come from Tushare Pro, which is not available here. The panel is rebuilt on
twelve US ETF option chains (nine confirmatory: XLF, EFA, SLV, HYG, GDX, FXI, XLU, EWZ, KRE; three inspected:
GLD, TLT, EEM), 2016-2026. Underlying daily bars come from the QuantX Dataloader (`POST /fetch-ohlcvs`, not
dividend-adjusted because option strikes are unadjusted); listed contracts and their daily bars come from Massive
REST. All loading is in `data/data_loader.py`; downloads are cached under `/tmp/qca_cache`. The screens of the paper
(strikes with both legs traded at least ten contracts, at least three strikes, Theil–Sen parity fit,
D_hat in [0.95, 1.02], residuals within twenty ticks) are applied in `src/panel.py`. There is no index-option group:
the ETF/index splits of the paper are reported for the ETF group only. Deviations are listed in `results/RESULTS.md`.

Copy `.env.example` to `.env` and fill in `DATALOADER_API_KEY` and `MASSIVE_API_KEY`.

## Usage

```
pip install -r requirements.txt
python -m pytest -m "not market_data"      # unit tests on synthetic inputs
python -m pytest                            # adds the live-data tests (keys required)
python -m exp.build_panel                   # download and screen the chains (cached), writes results/screen_summary.csv
python -m exp.exp1_onetouch                 # ... and likewise for each experiment above
bash reproduce.sh                           # tests, panel and all experiments in the executed configuration
```

`src/config.py` holds every parameter. Several experiments run a reduced configuration by default (bootstrap
replicates, simulated panels, unit subsamples, number of uncertain-volatility cells); `--full` selects the paper's
values where the experiment accepts it (`exp1_onetouch`, `exp2_benchmark`, `exp3_smile`, `exp4_anatomy`,
`exp5_nulls`, `exp7_envelope`, `exp9_dnt_lp`, `exp10_conservatism`, `exp11_marginal`, `exp13_uvm`). Results (aggregate
tables and a summary JSON per experiment) are written to `results/`; `results/RESULTS.md` compares them with the paper.
