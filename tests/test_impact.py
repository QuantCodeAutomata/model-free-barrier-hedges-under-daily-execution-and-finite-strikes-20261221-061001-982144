"""Tests of the propagator impact model and the execution schedules (paper S12.1)."""

import cvxpy as cp
import numpy as np
import pytest
from scipy.optimize import minimize

from src import config, hedge, impact

H = config.IMPACT_MAX_DAYS


def random_problem(rng: np.random.Generator, n: int, with_drift: bool) -> tuple[np.ndarray, np.ndarray]:
    """Hessian and linear term of (1/2) w'Hw - f'w for the OPT objective with random penalty and drift."""
    rho = impact.decay_rate(rng.uniform(0.5, 2.0))
    a = rng.uniform(0.0, 20.0)
    Hm = 2.0 * (impact.propagator_matrix(n, rho) + a * impact.inventory_matrix(n))
    f = rng.uniform(0.0, 6.0, n) if with_drift else np.zeros(n)
    return Hm, f


def make_inputs(n: int, up: bool, sigma: float = 0.01, ratio: float = 1.001) -> impact.ExecInputs:
    """Synthetic episode inputs with flat prices."""
    ones = np.ones(n)
    close = np.full((n, H), 100.0)
    return impact.ExecInputs(
        chain=np.array(["TST"] * n), touch_day=np.array(["2024-03-01"] * n, dtype="datetime64[ns]"), up=np.full(n, up),
        lam=20 * ones, K=95 * ones, S_T=100 * ones, barrier=105 * ones, open0=100 * ones, close=close, vwap=close.copy(),
        ratio=np.full((n, H), ratio), n_avail=np.full(n, 8), sigma=sigma * ones, price=100 * ones, vbar=1e6 * ones,
        shortfall=np.zeros(n))


@pytest.mark.parametrize("n", [2, 5, 10])
@pytest.mark.parametrize("half_life", [0.5, 1.0, 2.0])
def test_propagator_is_positive_definite(n: int, half_life: float) -> None:
    g = impact.propagator_matrix(n, impact.decay_rate(half_life))
    assert np.allclose(g, g.T)
    assert np.linalg.eigvalsh(g).min() > 0


def test_half_life_halves_the_kernel() -> None:
    assert np.isclose(np.exp(-impact.decay_rate(1.0)), 0.5)


@pytest.mark.parametrize("with_drift", [False, True])
def test_kkt_solution_equals_scipy_and_cvxpy(with_drift: bool) -> None:
    rng = np.random.default_rng(1)
    for _ in range(12):
        n = int(rng.integers(2, 6))
        Hm, f = random_problem(rng, n, with_drift)
        w = impact.solve_kkt(Hm[None], f[None])[0]
        assert np.isclose(w.sum(), 1.0) and (w >= -1e-12).all()
        x = cp.Variable(n)
        cp.Problem(cp.Minimize(0.5 * cp.quad_form(x, cp.psd_wrap(Hm)) - f @ x), [x >= 0, cp.sum(x) == 1]).solve(
            solver=cp.OSQP, eps_abs=1e-10, eps_rel=1e-10, max_iter=200000)
        sl = minimize(lambda v: 0.5 * v @ Hm @ v - f @ v, np.full(n, 1.0 / n), jac=lambda v: Hm @ v - f,
                      bounds=[(0, None)] * n, constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1}],
                      method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
        assert np.allclose(w, x.value, atol=1e-5)
        assert np.allclose(w, sl.x, atol=1e-5)


def test_kkt_batch_matches_single_problems() -> None:
    rng = np.random.default_rng(2)
    probs = [random_problem(rng, 4, True) for _ in range(6)]
    batch = impact.solve_kkt(np.stack([p[0] for p in probs]), np.stack([p[1] for p in probs]))
    for i, (Hm, f) in enumerate(probs):
        assert np.allclose(batch[i], impact.solve_kkt(Hm[None], f[None])[0])


def test_opt_without_penalty_or_drift_is_interior_and_penalty_pushes_to_immediate() -> None:
    rho = impact.decay_rate(1.0)
    n_eff = np.array([5, 5, 5])
    w = impact.opt_schedule(np.array([0.0, 1.0, 1e6]), n_eff, rho)
    assert np.allclose(w.sum(axis=1), 1.0) and (w >= 0).all()
    assert w[0, :5].min() > 0 and w[0, 0] < 0.5
    assert w[1, 0] > w[0, 0]
    assert w[2, 0] > 0.999


def test_opt_s_waits_for_favourable_drift() -> None:
    rho = impact.decay_rate(1.0)
    a, n = np.array([1.0]), np.array([5])
    sigma_y = np.array([0.01 * np.sqrt(0.01)])
    late = impact.opt_schedule(a, n, rho, np.array([0, 0, 0, 0.004, 0.004]), sigma_y)
    plain = impact.opt_schedule(a, n, rho)
    assert late[0, 3:5].sum() > plain[0, 3:5].sum()


def test_opt_is_feasible_and_truncated_at_expiry() -> None:
    w = impact.opt_schedule(np.array([2.0, 2.0]), np.array([2, 5]), impact.decay_rate(1.0))
    assert np.allclose(w.sum(axis=1), 1.0) and (w >= 0).all()
    assert (w[0, 2:] == 0).all()


@pytest.mark.parametrize("K", [2, 3, 5, 10])
def test_twap_is_feasible_and_truncated(K: int) -> None:
    n_avail = np.array([1, 2, 4, 20])
    w = impact.twap_schedule(n_avail, K)
    assert np.allclose(w.sum(axis=1), 1.0) and (w >= 0).all()
    assert np.array_equal((w > 0).sum(axis=1), np.minimum(n_avail, K))
    assert np.allclose(w[w > 0], np.repeat(1.0 / np.minimum(n_avail, K), np.minimum(n_avail, K)))


def test_linear_impact_cost_is_convex() -> None:
    rng = np.random.default_rng(3)
    g = impact.propagator_matrix(6, impact.decay_rate(1.0))
    for _ in range(50):
        u, v = rng.dirichlet(np.ones(6), 2)
        t = rng.uniform()
        cost = lambda x: x @ g @ x
        assert cost(t * u + (1 - t) * v) <= t * cost(u) + (1 - t) * cost(v) + 1e-12


@pytest.mark.parametrize("concave", [False, True])
def test_immediate_execution_moves_price_by_peak_impact(concave: bool) -> None:
    w = impact.imm_schedule(1)
    assert np.isclose(impact.price_shift(w, impact.decay_rate(1.0), concave)[0, 0], 1.0)


def test_concave_impact_exceeds_linear_for_splits() -> None:
    w = impact.twap_schedule(np.array([5]), 5)
    rho = impact.decay_rate(1.0)
    assert (impact.price_shift(w, rho, True) >= impact.price_shift(w, rho, False) - 1e-12).all()


def test_adverse_impact_lowers_sale_and_raises_purchase() -> None:
    rho = impact.decay_rate(1.0)
    for up in (True, False):
        inp = make_inputs(1, up)
        w = impact.imm_schedule(1)
        no_impact = impact.forward_fill(inp, w, 1e-12, 1.0, rho, False)[0]
        net = impact.forward_fill(inp, w, 0.01, 1.0, rho, False)[0]
        assert np.isclose(no_impact, 100.0 * 1.001, atol=1e-6)
        assert (net < no_impact) if up else (net > no_impact)
        assert np.isclose(net, (100.0 + (-1 if up else 1) * 1.0 * 0.01 * 100 * np.sqrt(0.01)) * 1.001, rtol=1e-9)


def test_shortfall_matches_hedge_terminal_value() -> None:
    inp = make_inputs(2, True)
    Fx = np.array([101.0, 99.0])
    sf = impact.shortfall(inp, Fx)
    ref = [max(0.0, 1.0 - hedge.terminal_value(100.0, 95.0, 20.0, f, True)) for f in Fx]
    assert np.allclose(sf, ref)
    low = make_inputs(2, False)
    ref = [max(0.0, 1.0 - hedge.terminal_value(100.0, 95.0, 20.0, f, False)) for f in Fx]
    assert np.allclose(impact.shortfall(low, Fx), ref)


def test_touch_fill_variants_and_gap() -> None:
    inp = make_inputs(2, True)
    inp.open0 = np.array([100.0, 108.0])
    assert np.allclose(impact.touch_fill(inp, "barrier"), [105.0, 108.0])
    assert np.allclose(impact.touch_fill(inp, "close"), 100.0)


def test_penalty_weight_scales_with_size_and_volatility() -> None:
    a1 = impact.penalty_weight(1e-5, np.array([0.01]), np.array([50.0]), np.array([1e7]), 0.001, 1.0)
    a2 = impact.penalty_weight(1e-5, np.array([0.02]), np.array([50.0]), np.array([1e7]), 0.001, 1.0)
    assert np.isclose(a2 / a1, 2.0)
    assert np.isclose(a1[0], 1e-5 * 0.01 * 50 * 1e7 * np.sqrt(0.001))
