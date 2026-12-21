"""Tests of the closed-form DNT bounds, Assumption (A) and the convex extension on synthetic curves."""

import numpy as np
import pytest

from src import dnt

STRIKES = np.array([0.80, 0.85, 0.88, 0.92, 0.95, 0.98, 1.00, 1.02, 1.05, 1.08, 1.12, 1.15, 1.20])
SIGMA, TAU = 0.25, 0.2
BARRIERS = [(0.935, 1.1), (0.915, 1.075), (0.905, 1.065)]


def black_curve(sigma: float = SIGMA, tau: float = TAU) -> np.ndarray:
    return dnt.black_call_curve(STRIKES, sigma, tau)


def test_assumption_a_holds_on_wide_chain() -> None:
    a = dnt.check_assumption_a(STRIKES, black_curve(), 0.935, 1.1)
    assert a.holds and all(not f for f in dnt.failure_clauses(a))


def test_assumption_a_lower_barrier_clause() -> None:
    k = np.array([0.90, 0.95, 1.0, 1.05, 1.10, 1.15])
    c = dnt.black_call_curve(k, SIGMA, TAU)
    assert not dnt.check_assumption_a(k, c, 0.93, 1.07).lower_ok  # 0.93 < k_2 = 0.95
    assert dnt.check_assumption_a(k, c, 0.96, 1.07).lower_ok


def test_assumption_a_upper_barrier_clause() -> None:
    k = np.array([0.90, 0.95, 1.0, 1.05, 1.10, 1.15])
    c = dnt.black_call_curve(k, SIGMA, TAU)
    assert not dnt.check_assumption_a(k, c, 0.92, 1.12).upper_ok  # 1.12 > k_{N-1} = 1.10
    assert dnt.check_assumption_a(k, c, 0.92, 1.09).upper_ok


def test_assumption_a_needs_two_strikes_between_barriers() -> None:
    k = np.array([0.80, 0.85, 0.90, 1.0, 1.10, 1.20, 1.25])
    c = dnt.black_call_curve(k, SIGMA, TAU)
    a = dnt.check_assumption_a(k, c, 0.95, 1.15)  # only 1.0 and 1.10 lie between
    assert a.between_ok
    assert not dnt.check_assumption_a(k, c, 0.95, 1.05).between_ok  # only 1.0
    assert dnt.failure_clauses(dnt.check_assumption_a(k, c, 0.95, 1.05))[2]


def test_assumption_a_price_clause() -> None:
    c = black_curve()
    flat = c.copy()
    flat[-2:] = 0.0
    assert dnt.check_assumption_a(STRIKES, c, 0.935, 1.1).price_ok
    assert not dnt.check_assumption_a(STRIKES, flat, 0.935, 1.1).price_ok  # c(k_{N-1}) = 0
    one = c.copy()
    one[0] = 1.0
    assert not dnt.check_assumption_a(STRIKES, one, 0.935, 1.1).price_ok  # c(k_1) = 1


def test_barrier_listed_detection() -> None:
    assert dnt.barrier_is_listed(STRIKES, 0.95)
    assert not dnt.barrier_is_listed(STRIKES, 0.935)


@pytest.mark.parametrize("b,bb", BARRIERS)
def test_convex_extension_brackets_true_call(b: float, bb: float) -> None:
    c = black_curve()
    for x in (b, bb):
        low, chord = dnt.convex_extension(STRIKES, c, x)
        true = dnt.black_call_curve(np.array([x]), SIGMA, TAU)[0]
        assert low - 1e-12 <= true <= chord + 1e-12
        i = np.searchsorted(STRIKES, x) - 1
        left = c[i] + (c[i] - c[i - 1]) / (STRIKES[i] - STRIKES[i - 1]) * (x - STRIKES[i])
        assert low >= left - 1e-15


@pytest.mark.parametrize("b,bb", BARRIERS)
def test_barrier_digitals_bracket_true_digitals(b: float, bb: float) -> None:
    from scipy.stats import norm
    s = SIGMA * np.sqrt(TAU)

    def digital(x: float) -> float:
        return float(norm.cdf((-np.log(x) - 0.5 * s * s) / s))

    d_lower, d_upper, _, _ = dnt.barrier_digitals(STRIKES, black_curve(), b, bb)
    assert d_lower >= digital(b) - 1e-12
    assert d_upper <= digital(bb) + 1e-12


@pytest.mark.parametrize("b,bb", BARRIERS)
def test_bounds_ordered_and_contain_black_scholes_price(b: float, bb: float) -> None:
    c = black_curve()
    lower, upper = dnt.lower_bound(STRIKES, c, b, bb), dnt.upper_bound(STRIKES, c, b, bb)
    price = dnt.black_dnt_price(SIGMA, TAU, b, bb)
    assert 0.0 <= lower <= price + 1e-12
    assert price <= upper + 1e-12 <= 1.0 + 1e-9
    assert lower <= upper


def test_upper_bound_is_minimum_of_three_terms() -> None:
    t = dnt.upper_terms(STRIKES, black_curve(), 0.935, 1.1)
    assert t.value == min(t.t1, t.h2, t.h3)


def test_upper_bound_decreases_when_barriers_tighten() -> None:
    c = black_curve()
    wide = dnt.upper_bound(STRIKES, c, 0.915, 1.075)
    narrow = dnt.upper_bound(STRIKES, c, 0.935, 1.055)
    assert narrow <= wide


def test_lower_bound_cost_lowers_bound() -> None:
    c = black_curve()
    assert dnt.lower_bound(STRIKES, c, 0.915, 1.075, option_cost=0.002) <= dnt.lower_bound(STRIKES, c, 0.915, 1.075)


def test_black_dnt_price_limits_and_monotonicity() -> None:
    assert dnt.black_dnt_price(0.2, 0.25, 0.01, 100.0) == pytest.approx(1.0, abs=1e-9)
    assert dnt.black_dnt_price(1e-3, 0.25, 0.9, 1.1) == pytest.approx(1.0, abs=1e-9)
    prices = [dnt.black_dnt_price(0.2, 0.25, 1 - w, 1 + w) for w in (0.05, 0.1, 0.2)]
    assert prices[0] < prices[1] < prices[2]
    assert dnt.black_dnt_price(0.4, 0.25, 0.9, 1.1) < dnt.black_dnt_price(0.2, 0.25, 0.9, 1.1)


def test_black_dnt_price_matches_monte_carlo() -> None:
    rng = np.random.default_rng(7)
    n_paths, n_steps, sigma, tau = 20000, 2000, 0.3, 0.25
    dt = tau / n_steps
    x = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    for _ in range(n_steps):
        x += -0.5 * sigma**2 * dt + sigma * np.sqrt(dt) * rng.standard_normal(n_paths)
        alive &= (x > np.log(0.9)) & (x < np.log(1.1))
    assert dnt.black_dnt_price(sigma, tau, 0.9, 1.1) == pytest.approx(alive.mean(), abs=0.015)
