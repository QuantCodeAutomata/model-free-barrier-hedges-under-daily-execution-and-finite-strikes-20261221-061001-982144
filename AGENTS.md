# Guide for coding agents

Replication of Wanyu Zhang, *Model-free barrier hedges under daily execution and finite strikes* (arXiv:2612.31083, 2026):
the finite-strike model-free one-touch superhedge executed on realised daily paths, a Black-Scholes delta-hedge benchmark,
double-barrier (Cox–Obłój) bounds, execution/impact variants and an uncertain-volatility band. Thirteen experiments.

## Layout
- `src/` flat library modules (`config.py` holds every parameter; `panel.py`/`pipeline.py` build the screened panel; `hedge.py`,
  `touch_bounds.py`, `bs.py`, `delta_hedge.py`, `decomposition.py`, `variants.py`, `envelope.py`, `simulate.py`, `dnt*.py`,
  `dnt_lp.py`, `marginal.py`, `impact.py`, `uvm*.py`, `stats.py`).
- `exp/` one script per experiment (`python -m exp.<name>`), plus `exp/build_panel.py`.
- `data/data_loader.py` the only market-data access (QuantX Dataloader for underlying bars, Massive REST for option contracts and bars);
  downloads are cached outside the repository (`/tmp/qca_cache`).
- `tests/` pytest suite; live-data tests are marked `market_data` and skipped without keys.
- `results/` aggregate tables, summary JSON and `RESULTS.md` (findings, deviations, items not reproduced).

## Commands
```
pip install -r requirements.txt
python -m pytest -m "not market_data"
python -m exp.build_panel
python -m exp.exp1_onetouch            # likewise exp2_benchmark ... exp13_uvm
python -m exp.exp5_nulls --full        # paper configuration (also exp2, 3, 4, 7, 9, 10, 11, 13)
bash reproduce.sh
```

## Conventions
- Parameters only in `src/config.py` (paper value and executed value kept as adjacent variables; `--full` selects the paper values).
- Data only through `data/`; API keys (`DATALOADER_API_KEY`, `MASSIVE_API_KEY`) only in an uncommitted `.env`.
- No raw or market-derived time series, `.html` plots or caches in the repository; `results/` holds aggregate tables and static images only.
- Experiment commands overwrite the files in `results/`; after a rerun, check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.
