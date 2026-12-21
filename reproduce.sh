#!/usr/bin/env bash
# Runs the tests and every experiment (executed configuration); `--full` flags select the paper configuration.
set -u
python -m pytest -q -m "not market_data"
python -m exp.build_panel
for e in exp1_onetouch exp2_benchmark exp3_smile exp4_anatomy exp5_nulls exp6_variants exp7_envelope \
         exp8_domain exp9_dnt_lp exp10_conservatism exp11_marginal exp12_impact exp13_uvm; do
  python -m exp.$e
done
