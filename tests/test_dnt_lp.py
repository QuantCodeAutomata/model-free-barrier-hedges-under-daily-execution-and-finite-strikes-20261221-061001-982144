"""Tests of the capped DNT linear program, the chain repairs and the nesting with the closed form."""

import numpy as np
import pytest

from src import dnt, dnt_lp

STRIKES = np.array([0.80, 0.85, 0.88, 0.92, 0.95, 0.98, 1.00, 1.02, 1.05, 1.08, 1.12, 1.15, 1.20])
SIGMA, TAU = 0.25, 0.2
BARRIERS = [(0.935, 1.1), (0.915, 1.075), (0.905, 1.065)]


def black_curve() -> np.ndarray:
    return dnt.black_call_curve(STRIKES, SIGMA, TAU)


def arbitrage_curve() -> np.ndarray:
    c = black_curve().copy()
    c[5] += 0.004
    c[8] -= 0.003
    return c


@pytest.mark.parametrize("b,bb", BARRIERS)
def test_lp_dominates_black_scholes_price(b: float, bb: float) -> None:
    res = dnt_lp.solve_dnt_lp(STRIKES, black_curve(), b, bb)
    assert res.status == 0
    assert res.value >= dnt.black_dnt_price(SIGMA, TAU, b, bb) - 1e-9


@pytest.mark.parametrize("b,bb", BARRIERS)
def test_lp_above_lower_bound_and_dominance_between_knots(b: float, bb: float) -> None:
    c = black_curve()
    res = dnt_lp.solve_dnt_lp(STRIKES, c, b, bb)
    assert res.value >= dnt.lower_bound(STRIKES, c, b, bb) - 1e-9
    assert dnt_lp.dominance_slack(res.positions, STRIKES, b, bb) >= -1e-7


def test_closed_form_nested_in_capped_lp_and_equal_uncapped_on_clean_curves() -> None:
    rng = np.random.default_rng(3)
    checked = 0
    for _ in range(300):
        k = np.unique(np.round(np.sort(rng.uniform(0.7, 1.4, rng.integers(6, 14))), 3))
        w, sig, tau = rng.dirichlet(np.ones(3)), rng.uniform(0.05, 0.8, 3), rng.uniform(0.02, 1.0)
        c = sum(wi * dnt.black_call_curve(k, s, tau) for wi, s in zip(w, sig))
        b, bb = rng.uniform(0.7, 0.97), rng.uniform(1.03, 1.3)
        if dnt.barrier_is_listed(k, b) or dnt.barrier_is_listed(k, bb) or not dnt.check_assumption_a(k, c, b, bb).holds:
            continue
        closed = dnt.upper_bound(k, c, b, bb)
        capped = dnt_lp.solve_dnt_lp(k, c, b, bb).value
        free = dnt_lp.solve_dnt_lp(k, c, b, bb, cap=1e5).value
        assert closed <= capped + 1e-7
        assert free == pytest.approx(closed, abs=1e-5)
        assert dnt.lower_bound(k, c, b, bb) <= closed + 1e-9
        checked += 1
    assert checked > 50


def test_smaller_cap_never_lowers_the_bound() -> None:
    b, bb = BARRIERS[0]
    loose = dnt_lp.solve_dnt_lp(STRIKES, black_curve(), b, bb, cap=500).value
    tight = dnt_lp.solve_dnt_lp(STRIKES, black_curve(), b, bb, cap=50).value
    assert tight >= loose - 1e-9


def test_option_cost_raises_the_bound() -> None:
    b, bb = BARRIERS[1]
    c = black_curve()
    assert dnt_lp.solve_dnt_lp(STRIKES, c, b, bb, option_cost=0.002).value >= dnt_lp.solve_dnt_lp(STRIKES, c, b, bb).value


def test_clean_curve_has_no_arbitrage_and_repairs_leave_it_unchanged() -> None:
    c = black_curve()
    assert dnt_lp.no_arbitrage_slack(STRIKES, c) == 0.0
    for method in ("support", "l1", "linf"):
        np.testing.assert_allclose(dnt_lp.repair_curve(STRIKES, c, method), c, atol=1e-9)


@pytest.mark.parametrize("method", ["support", "l1", "linf"])
def test_repairs_remove_arbitrage(method: str) -> None:
    c = arbitrage_curve()
    assert dnt_lp.no_arbitrage_slack(STRIKES, c) < -1e-4
    rep = dnt_lp.repair_curve(STRIKES, c, method)
    assert dnt_lp.no_arbitrage_slack(STRIKES, rep) >= -1e-9


def test_repair_optimality_ordering() -> None:
    c = arbitrage_curve()
    sizes = {m: dnt_lp.repair_size(c, dnt_lp.repair_curve(STRIKES, c, m)) for m in ("support", "l1", "linf")}
    assert sizes["linf"][0] <= sizes["l1"][0] + 1e-9 and sizes["linf"][0] <= sizes["support"][0] + 1e-9
    assert sizes["l1"][1] <= sizes["linf"][1] + 1e-9 and sizes["l1"][1] <= sizes["support"][1] + 1e-9


def test_support_repair_clips_to_lower_arbitrage_bound() -> None:
    k = np.array([0.8, 0.9, 1.0, 1.1])
    c = np.array([0.15, 0.12, 0.06, 0.02])  # c(0.8) < 1 - 0.8
    rep = dnt_lp.repair_curve(k, c, "support")
    assert np.all(rep >= np.maximum(1 - k, 0) - 1e-12)
    assert dnt_lp.no_arbitrage_slack(k, rep) >= -1e-12


@pytest.mark.parametrize("b,bb", BARRIERS)
def test_raw_arbitrage_breaks_nesting_and_repair_restores_it(b: float, bb: float) -> None:
    c = arbitrage_curve()
    assert dnt.check_assumption_a(STRIKES, c, b, bb).holds
    raw_lp = dnt_lp.solve_dnt_lp(STRIKES, c, b, bb).value
    assert raw_lp <= dnt.upper_bound(STRIKES, c, b, bb) + 1e-9
    for method in ("support", "l1", "linf"):
        rep = dnt_lp.repair_curve(STRIKES, c, method)
        assert dnt.upper_bound(STRIKES, rep, b, bb) <= dnt_lp.solve_dnt_lp(STRIKES, rep, b, bb).value + 1e-7


def test_one_tick_cost_removes_inversions_when_repair_below_cost() -> None:
    b, bb = BARRIERS[0]
    c = arbitrage_curve()
    eta = dnt_lp.repair_size(c, dnt_lp.repair_curve(STRIKES, c, "linf"))[0]
    upper = dnt_lp.solve_dnt_lp(STRIKES, c, b, bb, option_cost=1.05 * eta).value
    lower = dnt.lower_bound(STRIKES, c, b, bb, option_cost=1.05 * eta)
    assert upper >= -1e-9 and lower <= upper + 1e-7


@pytest.mark.market_data
def test_nesting_on_repaired_market_chains() -> None:
    from src import config, dnt_panel, pipeline
    units, _ = pipeline.build_ticker_panel(config.CHAINS_SEEN[0])
    checked = 0
    for cell in dnt_panel.iter_cells(units, step=40):
        if cell.listed_barrier or not dnt.check_assumption_a(cell.k, cell.c, cell.b, cell.bb).holds:
            continue
        rep = dnt_lp.repair_curve(cell.k, cell.c, "linf")
        assert dnt.upper_bound(cell.k, rep, cell.b, cell.bb) <= dnt_lp.solve_dnt_lp(cell.k, rep, cell.b, cell.bb).value + 1e-7
        checked += 1
    assert checked > 0
