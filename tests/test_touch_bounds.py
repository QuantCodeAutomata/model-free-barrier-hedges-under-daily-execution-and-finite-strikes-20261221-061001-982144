"""Tests of the double-barrier bounds on synthetic Black-Scholes chains (known marginal)."""

import itertools

import numpy as np
import pytest

from src import marginal, touch_bounds as tb
from tests.test_marginal import STRIKES, black_call

PAIRS = [(0.90, 1.05), (0.92, 1.08), (0.95, 1.10), (0.90, 1.10)]
TOL = 1e-8


@pytest.fixture(scope="module")
def chain() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c = black_call(STRIKES)
    xv, cv = marginal.convexify(STRIKES, c)
    x, m = marginal.atomic_marginal(STRIKES, c)
    return xv, cv, x, m


def all_bounds(chain, b: float, bb: float) -> dict:
    xv, cv, x, m = chain
    out = {}
    for ev in tb.EVENTS:
        out[ev] = {"sharp": (tb.sharp_bound(x, m, b, bb, ev, False)[0], tb.sharp_bound(x, m, b, bb, ev, True)[0]),
                   "cons": (tb.conservative_bound(xv, cv, b, bb, ev, False), tb.conservative_bound(xv, cv, b, bb, ev, True))}
    return out


@pytest.mark.parametrize("b,bb", PAIRS)
def test_bounds_are_ordered_and_conservative_encloses_sharp(chain, b: float, bb: float) -> None:
    res = all_bounds(chain, b, bb)
    for ev in tb.EVENTS:
        slo, shi = res[ev]["sharp"]
        clo, chi = res[ev]["cons"]
        assert -TOL <= clo <= slo + TOL and slo <= shi + TOL and shi <= chi + TOL and chi <= 1 + TOL


@pytest.mark.parametrize("b,bb", PAIRS)
def test_partition_lower_bounds_sum_to_at_most_one(chain, b: float, bb: float) -> None:
    res = all_bounds(chain, b, bb)
    for kind in ("sharp", "cons"):
        lows = {ev: res[ev][kind][0] for ev in tb.EVENTS}
        assert sum(lows.values()) <= 1 + TOL
        for three in itertools.combinations(tb.EVENTS, 3):
            assert sum(lows[e] for e in three) <= 1 + TOL


@pytest.mark.parametrize("b,bb", PAIRS)
def test_q_conservative_upper_is_dominated_by_one_touch_and_ruin_families(chain, b: float, bb: float) -> None:
    xv, cv, x, m = chain
    cons = tb.conservative_bound(xv, cv, b, bb, "q", True)
    g1, g3 = tb.one_touch_family(xv, cv, bb), tb.ruin_family(b, bb)
    assert cons <= min(g1, g3) + TOL
    assert abs(g3 - (1 - b) / (bb - b)) < 1e-15


@pytest.mark.parametrize("b,bb", PAIRS)
def test_one_touch_family_is_sharp_for_black_scholes_chain(chain, b: float, bb: float) -> None:
    xv, cv, x, m = chain
    sharp, _ = tb.sharp_bound(x, m, b, bb, "q", True)
    g1 = tb.one_touch_family(xv, cv, bb)
    assert abs(sharp - g1) < 1e-8
    assert tb.case_label(sharp, tb.conservative_bound(xv, cv, b, bb, "q", True), g1, 1e-9) == "II"
    assert tb.family_selected(g1, g1, tb.ruin_family(b, bb), 1e-9) == "I"


def test_degenerate_marginal_never_touches_a_barrier() -> None:
    x, m = np.array([1.0]), np.array([1.0])
    for ev, val in zip(tb.EVENTS, (1.0, 0.0, 0.0, 0.0)):
        assert abs(tb.sharp_bound(x, m, 0.9, 1.1, ev, True)[0] - val) < 1e-12
        assert abs(tb.sharp_bound(x, m, 0.9, 1.1, ev, False)[0] - val) < 1e-12


def test_support_below_upper_barrier_gives_zero_upper_touch_bound() -> None:
    m = np.array([0.3, 0.3, 0.4])
    x = np.array([0.95, 1.0, (1.0 - 0.3 * 0.95 - 0.3 * 1.0) / 0.4])
    assert tb.sharp_bound(x, m, 0.9, 1.08, "q", True)[0] < 1e-12
    assert tb.sharp_bound(x, m, 0.9, 1.08, "r", True)[0] < 1e-12


def test_simulated_gbm_event_frequencies_lie_inside_the_bounds(chain) -> None:
    rng = np.random.default_rng(7)
    n_path, n_step, sigma = 20000, 600, 0.07
    dt = 1.0 / n_step
    b, bb = 0.95, 1.05
    freq = {ev: 0.0 for ev in tb.EVENTS}
    for _ in range(4):
        w = np.cumsum(rng.standard_normal((n_path // 4, n_step)) * np.sqrt(dt), axis=1) * sigma
        x = np.exp(w - 0.5 * sigma**2 * dt * np.arange(1, n_step + 1))
        up, dn = (x.max(axis=1) >= bb), (x.min(axis=1) <= b)
        for ev, ind in zip(tb.EVENTS, (~up & ~dn, up & ~dn, ~up & dn, up & dn)):
            freq[ev] += ind.mean() / 4
    res = all_bounds(chain, b, bb)
    for ev in tb.EVENTS:
        assert res[ev]["cons"][0] - 0.02 <= freq[ev] <= res[ev]["cons"][1] + 0.02


@pytest.mark.parametrize("b,bb", PAIRS)
def test_sharp_single_barrier_touch_equals_brown_hobson_rogers_bound(chain, b: float, bb: float) -> None:
    xv, cv, x, m = chain
    assert abs(tb.sharp_bound(x, m, b, bb, "up", True)[0] - tb.one_touch_family(xv, cv, bb)) < 1e-8
    put = cv - 1.0 + xv
    mk = xv > b
    assert abs(tb.sharp_bound(x, m, b, bb, "down", True)[0] - np.min(put[mk] / (xv[mk] - b))) < 1e-8


def test_case_one_when_support_ends_below_upper_barrier(chain) -> None:
    xv, cv, _, _ = chain
    m = np.array([0.3, 0.3, 0.4])
    x = np.array([0.95, 1.0, (1.0 - 0.3 * 0.95 - 0.3 * 1.0) / 0.4])
    sharp = tb.sharp_bound(x, m, 0.9, 1.08, "q", True)[0]
    cons = tb.conservative_bound(xv, cv, 0.9, 1.08, "q", True)
    assert tb.case_label(sharp, cons, tb.one_touch_family(xv, cv, 1.08), 1e-9) == "I"
    assert tb.z_star(x, tb.sharp_bound(x, m, 0.9, 1.08, "q", True)[1]) == x[-1]
