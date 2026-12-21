"""Tests of the uncertain-volatility solver and cell helpers (paper S12.2)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from src import bs, config, uvm, uvm_cells

SIGMA, TAU, BARRIER = 0.3, 0.1, 1.05


@pytest.fixture(scope="module")
def grid() -> uvm.Grid:
    return uvm.make_grid(np.log(BARRIER))


def zero_psi(grid: uvm.Grid) -> np.ndarray:
    return np.zeros(len(grid.y))


def test_collapsed_band_matches_black_scholes_one_touch(grid):
    h = 1 / 2016
    value, dist, touch = uvm.inner_problem(zero_psi(grid), grid, SIGMA, SIGMA, TAU, h)
    node = np.exp(grid.y[grid.ib])
    shifted = node * np.exp(0.5826 * SIGMA * np.sqrt(h))  # Broadie-Glasserman-Kou discrete-monitoring shift
    exact = bs.one_touch_cash_at_expiry(1.0, shifted, SIGMA, TAU, 0.0)
    assert value == pytest.approx(touch, abs=1e-10)
    assert abs(value - exact) < 0.015
    assert dist.sum() == pytest.approx(1.0, abs=1e-9)


def test_discrete_monitoring_converges_upwards_to_continuous(grid):
    values = [uvm.inner_problem(zero_psi(grid), grid, SIGMA, SIGMA, TAU, 1 / n)[0] for n in (252, 504, 1008, 2016)]
    node = np.exp(grid.y[grid.ib])
    continuous = bs.one_touch_cash_at_expiry(1.0, node, SIGMA, TAU, 0.0)
    assert all(a < b for a, b in zip(values, values[1:]))
    assert values[-1] < continuous


def test_terminal_distribution_is_a_martingale(grid):
    _, dist, _ = uvm.inner_problem(zero_psi(grid), grid, 0.15, 0.30, TAU, 1 / 252)
    assert (dist >= -1e-12).all()
    assert dist @ grid.x == pytest.approx(1.0, abs=2e-3)


def test_value_is_monotone_in_the_terminal_payoff_and_the_band(grid):
    rng = np.random.default_rng(0)
    psi = np.maximum(grid.x - 1.0, 0.0)
    bump = np.abs(rng.normal(size=len(grid.y))) * 0.01
    low = uvm.inner_problem(psi, grid, 0.15, 0.30, TAU, 1 / 252)[0]
    high = uvm.inner_problem(psi + bump, grid, 0.15, 0.30, TAU, 1 / 252)[0]
    assert high <= low + 1e-12
    narrow = uvm.inner_problem(zero_psi(grid), grid, 0.2, 0.2, TAU, 1 / 252)[0]
    wide = uvm.inner_problem(zero_psi(grid), grid, 0.1, 0.3, TAU, 1 / 252)[0]
    top = uvm.inner_problem(zero_psi(grid), grid, 0.3, 0.3, TAU, 1 / 252)[0]
    assert narrow <= wide + 1e-12 and top <= wide + 1e-12


def test_jump_rates_are_positive_and_reproduce_variance():
    ru, rd = uvm.rates(0.005)
    assert ru > 0 and rd > 0
    assert (ru + rd) * 0.005**2 == pytest.approx(1.0, rel=1e-6)
    assert (ru * (np.exp(0.005) - 1) + rd * (np.exp(-0.005) - 1)) == pytest.approx(0.0, abs=1e-9)


def small_problem(grid: uvm.Grid, h: float = 1 / 252, half: float = 1e-3) -> tuple[uvm.Problem, float]:
    """Two options priced by a constant-volatility model inside the band; boxes of half-width ``half``."""
    k = np.array([0.95, 1.05])
    is_call = np.array([True, True])
    payoff = uvm.option_payoffs(k, is_call, grid.x)
    _, dist, touch = uvm.inner_problem(zero_psi(grid), grid, 0.2, 0.2, TAU, h)
    price = payoff @ dist
    prob = uvm.Problem(grid, payoff, price - half, price + half, 0.1, 0.3, TAU, h)
    return prob, touch


def test_dual_bound_dominates_primal_price_of_a_feasible_model(grid):
    prob, primal = small_problem(grid)
    res = uvm.cutting_plane(prob, np.zeros(4), stop_below=None)
    assert res.feasible and res.converged
    assert res.value >= primal - 1e-8
    unconstrained = uvm.inner_problem(zero_psi(grid), grid, 0.1, 0.3, TAU, 1 / 252)[0]
    assert res.value <= unconstrained + 1e-8


def test_subgradient_inequality_and_finite_difference(grid):
    prob, _ = small_problem(grid)
    rng = np.random.default_rng(1)
    x = np.abs(rng.normal(size=4)) * 2.0
    f, g, _ = uvm.dual_oracle(x, prob)
    for _ in range(10):
        y = np.abs(rng.normal(size=4)) * 3.0
        fy, _, _ = uvm.dual_oracle(y, prob)
        assert fy >= f + g @ (y - x) - 1e-9
    d = np.abs(rng.normal(size=4))
    eps = 1e-8
    f_eps, _, _ = uvm.dual_oracle(x + eps * d, prob)
    assert (f_eps - f) / eps == pytest.approx(g @ d, abs=1e-4)


def test_cutting_plane_matches_direct_minimisation_on_a_tiny_problem(grid):
    prob, _ = small_problem(grid, half=2e-3)
    res = uvm.cutting_plane(prob, np.zeros(4), stop_below=None)
    direct = minimize(lambda x: uvm.dual_oracle(np.abs(x), prob)[0], np.full(4, 1.0), method="Powell",
                      options={"xtol": 1e-6, "ftol": 1e-10, "maxiter": 4000})
    assert res.value <= direct.fun + 1e-6
    assert res.value == pytest.approx(direct.fun, abs=2e-3)


def test_infeasible_boxes_are_detected(grid):
    prob, _ = small_problem(grid)
    shifted = uvm.Problem(prob.grid, prob.payoff, prob.lo + 0.2, prob.hi + 0.2, prob.sig_lo, prob.sig_hi, prob.T, prob.h)
    res = uvm.cutting_plane(shifted, np.zeros(4))
    assert not res.feasible


def test_corrected_step_places_a_node_just_above_the_barrier():
    ln_b = np.log(1.10)
    step = uvm.corrected_step(ln_b)
    assert step == pytest.approx(0.00508, abs=2e-5)
    g = uvm.make_grid(ln_b, step)
    assert uvm.barrier_offset(g, ln_b) == pytest.approx(config.UV_BARRIER_OFFSET, abs=1e-9)
    assert g.y[g.i0] == 0.0
    misplaced = uvm.make_grid(ln_b)
    assert uvm.barrier_offset(misplaced, ln_b) == pytest.approx(0.0047, abs=2e-4)


def test_richardson_extrapolation_recovers_the_limit_and_slope():
    v0, c = 0.4, 0.8
    for order in (0.5, 0.75, 1.0):
        hs = np.array([1 / 252, 1 / 504, 1 / 1008])
        v = v0 - c * hs**order
        assert uvm_cells.extrapolate(v[0], v[2], hs[0], hs[2], order) == pytest.approx(v0, abs=1e-12)
        ref = v0 - c * (1 / 2016) ** order
        slope = uvm_cells.convergence_slope(v, hs, ref)
        assert 0.5 < slope < 1.6


def test_vol_band_and_violation_on_synthetic_returns():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2020-01-01", periods=700)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), index=idx)
    rv = uvm_cells.realised_vol(close)
    lo, hi = uvm_cells.vol_band(rv, idx[600])
    assert 0 < lo < hi
    assert uvm_cells.vol_band(rv, idx[100]) is None
    assert not uvm_cells.band_violated(rv, (0.0, 10.0), idx[600], idx[650])
    assert uvm_cells.band_violated(rv, (10.0, 20.0), idx[600], idx[650])


def test_weekly_cells_pick_first_day_per_week_and_nearest_far_expiry():
    def unit(day: str, exp: str) -> SimpleNamespace:
        return SimpleNamespace(pricing_day=pd.Timestamp(day), expiry=pd.Timestamp(exp))

    units = [unit("2024-01-03", "2024-01-12"), unit("2024-01-03", "2024-01-26"), unit("2024-01-03", "2024-02-16"),
             unit("2024-01-04", "2024-01-26"), unit("2024-01-04", "2024-02-16"), unit("2024-01-10", "2024-02-16")]
    cells = uvm_cells.weekly_cells(units)
    assert len(cells) == 1
    first, second = cells[0]
    assert first.expiry == pd.Timestamp("2024-01-26") and second == pd.Timestamp("2024-01-26")


def make_unit(shift_ticks: float = 0.0) -> SimpleNamespace:
    k = np.arange(0.9, 1.1001, 0.01)
    sigma, tau, F, D = 0.2, 0.1, 100.0, 1.0
    calls = np.array([bs.black_forward_price(1.0, kk, sigma, tau, True) for kk in k]) * F
    puts = np.array([bs.black_forward_price(1.0, kk, sigma, tau, False) for kk in k]) * F
    calls[3] += shift_ticks * config.TICK
    return SimpleNamespace(F=F, D=D, call_k=k * F, call_px=calls, put_k=k * F, put_px=puts)


def test_box_margin_positive_for_model_prices_and_negative_for_a_mispriced_option(grid):
    clean = uvm_cells.box_margin(make_unit(), grid, otm_only=False)
    bad = uvm_cells.box_margin(make_unit(shift_ticks=8.0), grid, otm_only=False)
    assert clean > uvm_cells.BOX_MARGIN_TICKS
    assert bad < 0
    assert uvm_cells.half_width(clean) == pytest.approx(0.5 - uvm_cells.BOX_MARGIN_TICKS)
    assert uvm_cells.half_width(bad) == pytest.approx(0.5 - bad + config.UV_REPAIR_SLACK_TICKS)


def test_model_free_bound_is_capped_and_shifts_with_prices():
    u = make_unit()
    base = uvm_cells.model_free_bound(u, 1.05, otm_only=True)
    assert 0 < base <= 1
    assert uvm_cells.model_free_bound(u, 1.05, otm_only=True, shift_ticks=0.5) > base
    assert uvm_cells.model_free_bound(u, 1.05, otm_only=False) == pytest.approx(base, rel=0.05)
