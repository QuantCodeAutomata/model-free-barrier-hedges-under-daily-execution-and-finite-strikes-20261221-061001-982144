import numpy as np

from src import bs, stats


def test_implied_vol_roundtrip():
    p = bs.black_forward_price(100, 105, 0.25, 0.3, True)
    assert abs(bs.implied_vol(p, 100, 105, 0.3, True) - 0.25) < 1e-6
    p = bs.black_forward_price(100, 95, 0.4, 0.2, False)
    assert abs(bs.implied_vol(p, 100, 95, 0.2, False) - 0.4) < 1e-6


def test_implied_vol_out_of_bounds_nan():
    assert np.isnan(bs.implied_vol(0.0, 100, 105, 0.3, True))


def test_one_touch_limits_and_monotone():
    lo = bs.one_touch_cash_at_expiry(1.0, 1.02, 0.2, 0.1, 0.0)
    hi = bs.one_touch_cash_at_expiry(1.0, 1.10, 0.2, 0.1, 0.0)
    assert 0 < hi < lo <= 1
    assert bs.one_touch_cash_at_expiry(1.0, 0.9, 0.0001 + 0.2, 1e-4, 0.0) < 1e-6


def test_one_touch_driftless_reflection():
    # zero log drift: P(touch) = 2*(1 - N(a/s))
    from scipy.stats import norm
    sig, tau, B = 0.2, 0.25, 1.05
    got = bs.one_touch_cash_at_expiry(1.0, B, sig, tau, 0.5 * sig**2)
    assert abs(got - 2 * (1 - norm.cdf(np.log(B) / (sig * np.sqrt(tau))))) < 1e-10


def test_one_touch_matches_simulation():
    rng = np.random.default_rng(1)
    sig, tau, c, B, n = 0.3, 0.5, 0.03, 1.1, 2000
    z = rng.standard_normal((20000, n))
    dt = tau / n
    path = np.cumsum((c - 0.5 * sig**2) * dt + sig * np.sqrt(dt) * z, axis=1)
    mc = (path.max(axis=1) >= np.log(B)).mean()
    assert abs(mc - bs.one_touch_cash_at_expiry(1.0, B, sig, tau, c)) < 0.015
    mcd = (path.min(axis=1) <= np.log(0.9)).mean()
    assert abs(mcd - bs.one_touch_cash_at_expiry(1.0, 0.9, sig, tau, c)) < 0.015


def test_es_worst_tenth():
    x = np.arange(100.0)
    assert stats.es(x) == np.mean(np.arange(90, 100))
    assert np.isnan(stats.es(np.array([])))


def test_es_fractional_boundary():
    assert abs(stats.es(np.array([1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), 0.1) - 1.0 / 3.1) < 1e-12


def test_five_state_rule():
    assert stats.five_state((-0.01, 0.01), (-0.012, 0.012), 0.02) == "equivalent"
    assert stats.five_state((-0.049, 0.002), (-0.0534, 0.0082), 0.02) == "inconclusive"
    assert stats.five_state((0.012, 0.065), (0.005, 0.07), 0.02) == "nonzero-not-beyond"
    assert stats.five_state((0.03, 0.06), (0.02, 0.07), 0.02) == "beyond"


def test_cluster_bootstrap_and_diff_detects_shift():
    rng = np.random.default_rng(0)
    n = 600
    lab = rng.integers(0, 30, n)
    b = rng.exponential(0.2, n)
    a = b + 0.1 + 0.02 * rng.standard_normal(n)
    r = stats.es_diff_studentized(a, b, lab, n_boot=200)
    assert r["estimate"] > 0.02 and r["stud_90"][0] > 0
    assert stats.kish_effective_clusters(lab) <= 30


def test_wild_cluster_ci_contains_mean():
    rng = np.random.default_rng(2)
    v = (rng.random(500) < 0.3).astype(float)
    lab = rng.integers(0, 20, 500)
    m, lo, hi = stats.wild_cluster_ci(v, lab)
    assert lo < m < hi
