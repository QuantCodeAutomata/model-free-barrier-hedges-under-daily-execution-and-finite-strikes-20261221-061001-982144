"""Tests of the simulated nulls: bridge extremes, martingale property, Merton calibration, hedge on simulated paths."""

import numpy as np
import pytest
from scipy import stats as sst

from src import bs, simulate

DTS = np.full(5, 0.1 / 5)


def test_bridge_max_follows_closed_form_law() -> None:
    dx, var = 0.1, 0.04
    u = 1.0 - np.random.default_rng(1).random(40000)
    m = simulate.bridge_extreme(np.full(u.shape, dx), np.full(u.shape, var), u, True)
    assert (m >= max(0.0, dx) - 1e-12).all()
    cdf = lambda x: np.where(x > max(0.0, dx), 1.0 - np.exp(-2.0 * x * (x - dx) / var), 0.0)
    assert sst.kstest(m, cdf).pvalue > 0.01
    # P(max >= level) = exp(-2 (m-x0)(m-x1)/var)
    assert abs((m >= 0.3).mean() - np.exp(-2 * 0.3 * 0.2 / var)) < 0.01


def test_bridge_min_mirrors_max() -> None:
    u = 1.0 - np.random.default_rng(2).random(1000)
    dx, var = np.full(u.shape, -0.07), np.full(u.shape, 0.03)
    assert np.allclose(simulate.bridge_extreme(dx, var, u, False), -simulate.bridge_extreme(-dx, var, u, True))


@pytest.mark.parametrize("jumps", [False, True])
def test_simulated_forward_is_martingale(jumps: bool) -> None:
    c, tau0 = 0.04, 0.1
    d = simulate.make_draws(3, 0, 0, 100000, 5)
    closes, highs, lows = simulate.simulate_paths(100.0, c, 0.25, DTS, d, jumps)
    tau = tau0 - np.cumsum(DTS)
    fwd = closes * np.exp(c * tau)[None, :]
    target = 100.0 * np.exp(c * tau0)
    se = fwd.std(axis=0) / np.sqrt(len(fwd))
    assert (np.abs(fwd.mean(axis=0) - target) < 4.5 * se).all()
    assert (highs >= closes).all() and (lows <= closes).all()


def test_jump_days_keep_extremes_ordered() -> None:
    d = simulate.make_draws(4, 1, 0, 5000, 2)
    dts = np.array([3.0, 3.0])
    closes, highs, lows = simulate.simulate_paths(100.0, 0.0, 0.2, dts, d, jumps=True)
    prev = np.concatenate([np.full((5000, 1), 100.0), closes[:, :-1]], axis=1)
    assert (highs >= np.maximum(closes, prev) - 1e-9).all() and (lows <= np.minimum(closes, prev) + 1e-9).all()
    assert abs(closes[:, -1].mean() / 100.0 - 1.0) < 0.03


@pytest.mark.parametrize("iv,tau", [(0.15, 0.05), (0.2, 0.1), (0.4, 0.5)])
def test_merton_calibration_matches_atm_implied_vol(iv: float, tau: float) -> None:
    sigma = simulate.calibrate_merton_sigma(iv, tau)
    assert sigma < iv
    assert simulate.merton_implied_vol(tau, sigma) == pytest.approx(iv, abs=1e-8)


def test_merton_price_reduces_to_black_without_jump_variance() -> None:
    price = simulate.merton_forward_call(0.25, 0.3)
    assert price >= bs.black_forward_price(1.0, 1.0, 0.3, 0.25)


def test_common_random_numbers_identical_across_calls() -> None:
    a = simulate.make_draws(7, 12, 0, 50, 6)
    b = simulate.make_draws(7, 12, 0, 50, 6)
    pa = simulate.simulate_paths(100.0, 0.01, 0.2, np.full(6, 0.01), a, True)
    pb = simulate.simulate_paths(100.0, 0.01, 0.2, np.full(6, 0.01), b, True)
    assert all(np.array_equal(x, y) for x, y in zip(pa, pb))
    other = simulate.make_draws(7, 13, 0, 50, 6)
    assert not np.array_equal(a.z, other.z)
    assert not np.array_equal(a.z, simulate.make_draws(7, 12, 1, 50, 6).z)


@pytest.mark.parametrize("up", [True, False])
def test_touch_frequency_matches_first_passage_probability(up: bool) -> None:
    c, sigma, tau0 = 0.03, 0.25, 0.1
    B = 104.0 if up else 96.0
    d = simulate.make_draws(5, 0, 0, 100000, 5)
    closes, highs, lows = simulate.simulate_paths(100.0, c, sigma, DTS, d)
    freq = (highs.max(axis=1) >= B).mean() if up else (lows.min(axis=1) <= B).mean()
    exact = bs.one_touch_cash_at_expiry(100.0, B, sigma, tau0, c)
    assert freq == pytest.approx(exact, abs=4.5 * np.sqrt(exact * (1 - exact) / 100000))


def test_hedge_outcomes_hand_example() -> None:
    closes = np.array([[100.0, 103.0, 101.0]])
    highs = np.array([[101.0, 105.0, 102.0]])
    lows = np.array([[99.0, 100.0, 100.0]])
    tau = np.array([0.02, 0.01, 0.0])
    out = simulate.hedge_outcomes(closes, highs, lows, tau, 0.0, B=np.array([104.0, 110.0, 90.0]),
                                  K=np.array([100.0, 100.0, 95.0]), lam=np.array([0.25, 0.25, 0.25]),
                                  pi=np.array([0.5, 0.5, 0.5]), up=np.array([True, True, False]))
    assert out["touched"][:, 0].tolist() == [True, False, False]
    assert out["timing"][0, 0] == pytest.approx(0.25 * (104.0 - 103.0) / 0.5)
    # V = lam (max(S_T - K, 0) + F_x - S_T) with S_T = 101, K = 100, F_x = 103 -> 0.25 * (1 + 2) = 0.75
    assert out["fwd"][0, 0] == pytest.approx((1.0 - 0.75) / 0.5)
    assert out["spot"][0, 0] == out["fwd"][0, 0]


def test_forward_leg_carries_touch_day_basis() -> None:
    closes = np.array([[100.0, 103.0, 101.0]])
    out = simulate.hedge_outcomes(closes, np.array([[101.0, 105.0, 104.0]]), closes - 3.0, np.array([0.02, 0.01, 0.0]), 0.5,
                                  B=np.array([102.0]), K=np.array([100.0]), lam=np.array([0.1]), pi=np.array([1.0]),
                                  up=np.array([True]))
    fwd_leg = 103.0 * np.exp(0.5 * 0.01)
    assert out["fwd"][0, 0] == pytest.approx(max(0.0, 1.0 - 0.1 * (1.0 + fwd_leg - 101.0)))
