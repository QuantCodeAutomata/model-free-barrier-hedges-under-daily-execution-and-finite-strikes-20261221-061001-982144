"""Timing / basis decomposition of the shortfall bound and the carry check (paper Sec. 5.3), synthetic episodes."""

import numpy as np
import pandas as pd

from src import decomposition, hedge


def episodes() -> pd.DataFrame:
    """One upper and one lower episode at F_hat = 100 with hand-computed gaps."""
    return pd.DataFrame({
        "side": ["up", "down"], "b": [1.05, 0.95], "F": [100.0, 100.0], "lam": [0.1, 0.2],
        "S_c": [104.0, 96.0], "F_s": [103.5, 96.5], "K": [95.0, 105.0], "S_T": [110.0, 90.0],
        "shortfall": [0.15, 0.3], "x0": [1.0, 1.0], "tau0": [0.1, 0.1], "tau_s": [0.05, 0.05],
        "chain": ["GLD"] * 2, "expiry": pd.to_datetime(["2020-01-17"] * 2), "pricing_day": pd.to_datetime(["2019-12-20"] * 2)})


def test_timing_plus_basis_equals_lam_times_gap_on_both_sides() -> None:
    parts = decomposition.decompose(episodes())
    assert np.allclose(parts["timing"] + parts["basis"], parts["lam_d"])
    assert np.allclose(parts["lam_d"], [0.1 * 1.5, 0.2 * 1.5])


def test_downside_signs_are_reversed() -> None:
    parts = decomposition.decompose(episodes())
    assert np.isclose(parts["timing"][0], 0.1 * (105 - 104)) and np.isclose(parts["basis"][0], 0.1 * (104 - 103.5))
    assert np.isclose(parts["timing"][1], 0.2 * (96 - 95)) and np.isclose(parts["basis"][1], 0.2 * (96.5 - 96))


def test_gap_agrees_with_hedge_touch_gap() -> None:
    ep = episodes()
    parts = decomposition.decompose(ep)
    assert np.allclose(parts["lam_d"], ep["lam"] * hedge.touch_gap(ep))


def test_timing_share_is_nan_without_positive_gap() -> None:
    ep = episodes()
    ep.loc[0, "F_s"] = 106.0
    share = decomposition.timing_share(decomposition.decompose(ep))
    assert np.isnan(share[0]) and np.isclose(share[1], 1.0 / 1.5)


def test_amount_weighted_share_is_in_unit_interval_and_ignores_negative_parts() -> None:
    rng = np.random.default_rng(0)
    t, b = rng.normal(size=500), rng.normal(size=500)
    assert 0.0 <= decomposition.amount_weighted_share(t, b) <= 1.0
    assert decomposition.amount_weighted_share(np.array([2.0, -5.0]), np.array([-1.0, 2.0])) == 0.5


def test_basis_only_share_counts_nonpositive_timing_with_positive_basis() -> None:
    assert decomposition.basis_only_share(np.array([-0.1, 0.0, 0.2, 0.3]), np.array([0.3, 0.1, 0.1, -0.1])) == 0.5


def test_tail_mask_selects_the_largest_tenth() -> None:
    x = np.arange(100.0)
    m = decomposition.tail_mask(x, 0.10)
    assert m.sum() == 10 and x[m].min() == 90.0


def test_shortfall_equals_bound_when_option_finishes_in_the_money() -> None:
    ep = episodes()
    ep["lam"] = 0.1
    for i, up in enumerate((True, False)):
        V = hedge.terminal_value(ep.loc[i, "S_T"], ep.loc[i, "K"], 0.1, ep.loc[i, "F_s"], up)
        ep.loc[i, "shortfall"] = max(0.0, 1.0 - V)
    assert decomposition.shortfall_equals_bound(ep) == 1.0
    assert decomposition.shortfall_equals_bound(ep, itm_only=True) == 1.0


def test_carry_pair_signs_and_values() -> None:
    ep = episodes()
    ep["x0"] = [np.exp(-0.04 * 0.1), np.exp(0.03 * 0.1)]
    ep["F_s"] = ep["S_c"] * np.exp(np.array([0.05, 0.02]) * 0.05)
    cp = decomposition.carry_pair(ep)
    assert np.allclose(cp["c0"], [0.04, -0.03]) and np.allclose(cp["cs"], [0.05, 0.02])
    cs = decomposition.carry_summary(ep)
    assert cs["same_sign_share"] == 0.5
    assert cs["moves_more_than_abs_c0_share"] == 0.5
    assert np.isclose(cs["abs_c0_median"], 0.035)


def test_carry_pair_drops_expiry_day_triggers() -> None:
    ep = episodes()
    ep.loc[0, "tau_s"] = 0.0
    assert len(decomposition.carry_pair(ep)) == 1


def test_forward_below_spot_share_counts_units_once() -> None:
    ep = pd.concat([episodes()] * 2, ignore_index=True)
    ep["x0"] = [1.01, 1.01, 1.01, 1.01]
    out = decomposition.forward_below_spot_share(ep)
    assert out["n_units"] == 1 and out["forward_below_spot_share"] == 1.0 and out["c0_median"] < 0


def test_tail_summary_on_random_episodes_is_consistent() -> None:
    rng = np.random.default_rng(1)
    n = 400
    d = rng.normal(0.5, 1.0, n)
    ep = pd.DataFrame({"side": rng.choice(["up", "down"], n), "b": 1.0, "F": 100.0, "lam": 0.1,
                       "S_c": 100.0 + rng.normal(0, 0.3, n), "pi": 0.2, "cluster": rng.choice(list("abcdefgh"), n)})
    ep["F_s"] = np.where(ep["side"] == "up", 100.0 - d, 100.0 + d)
    ep["shortfall"] = np.maximum(0.0, 0.1 * d)
    ep["shortfall_prem"] = ep["shortfall"] / ep["pi"]
    ep["K"], ep["S_T"] = 90.0, 100.0
    ep.loc[ep["side"] == "down", "K"] = 110.0
    s = decomposition.tail_summary(ep, n_boot=50)
    assert s["n_tail"] == 40 and 0.0 <= s["tail_share_amount_weighted"] <= 1.0
    assert s["tail_share_median_ci90_lo"] <= s["tail_share_median_ci90_hi"]
