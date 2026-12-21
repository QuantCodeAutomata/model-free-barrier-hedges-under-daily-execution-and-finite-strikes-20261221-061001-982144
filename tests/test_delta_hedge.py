"""Tests of the Black-Scholes delta-hedge arm on simulated paths and synthetic units."""

import numpy as np
import pandas as pd
import pytest

from src import bs, delta_hedge as dh, hedge, stats
from src.panel import Unit

SIGMA, C, TAU0 = 0.25, 0.03, 0.25


def gbm_paths(n_paths: int, n_steps: int, tau0: float = TAU0, sigma: float = SIGMA, c: float = C, seed: int = 1) -> np.ndarray:
    """Spot paths (n_paths, n_steps + 1) with S_0 = 100 and drift c (the model forward is S*exp(c*tau))."""
    rng = np.random.default_rng(seed)
    dt = tau0 / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    inc = (c - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    return 100.0 * np.exp(np.concatenate([np.zeros((n_paths, 1)), np.cumsum(inc, axis=1)], axis=1))


def hedged_pnl(paths: np.ndarray, B: float, up: bool, premium: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Hedged P&L (premium + forward P&L - payoff) of the daily delta hedge on every path; also the touch flags."""
    n_steps = paths.shape[1] - 1
    tau = TAU0 * (1 - np.arange(n_steps + 1) / n_steps)
    pl, touched = np.empty(len(paths)), np.zeros(len(paths), dtype=bool)
    price = float("nan")
    for i, S in enumerate(paths):
        hit = (S >= B) if up else (S <= B)
        j = int(np.argmax(hit)) if hit.any() else None
        m = j if j is not None else n_steps
        F = S[: m + 1] * np.exp(C * tau[: m + 1])
        price, pnl, _ = dh.forward_hedge_pnl(S[:m], tau[:m], F, B, SIGMA, C, up)
        pl[i] = (price if premium is None else premium) + pnl - (1.0 if j is not None else 0.0)
        touched[i] = j is not None
    return pl, touched, price


@pytest.mark.parametrize("up,B", [(True, 108.0), (False, 93.0)])
def test_first_passage_matches_closed_form(up: bool, B: float) -> None:
    p, _ = dh.first_passage(np.array([100.0]), B, SIGMA, np.array([TAU0]), C, up)
    assert p[0] == pytest.approx(bs.one_touch_cash_at_expiry(100.0, B, SIGMA, TAU0, C), rel=1e-10)


@pytest.mark.parametrize("up,B", [(True, 108.0), (False, 93.0)])
def test_delta_matches_finite_difference(up: bool, B: float) -> None:
    S, h = np.array([100.0]), 1e-4
    _, d = dh.first_passage(S, B, SIGMA, np.array([TAU0]), C, up)
    pu, _ = dh.first_passage(S + h, B, SIGMA, np.array([TAU0]), C, up)
    pd_, _ = dh.first_passage(S - h, B, SIGMA, np.array([TAU0]), C, up)
    assert d[0] == pytest.approx((pu[0] - pd_[0]) / (2 * h), rel=1e-5)


def test_price_matches_monte_carlo_first_passage() -> None:
    paths = gbm_paths(20000, 1000)
    mc = (paths.max(axis=1) >= 108.0).mean()
    p, _ = dh.first_passage(np.array([100.0]), 108.0, SIGMA, np.array([TAU0]), C, True)
    assert mc == pytest.approx(p[0], abs=0.02)


def test_symmetric_up_down_barriers_mirror() -> None:
    c = 0.5 * SIGMA**2
    a = 0.08
    S = np.array([100.0, 97.0])
    tau = np.array([TAU0, 0.1])
    pu, du = dh.first_passage(S, 100.0 * np.exp(a), SIGMA, tau, c, True)
    pdn, dd = dh.first_passage(100.0**2 / S, 100.0 * np.exp(-a), SIGMA, tau, c, False)
    np.testing.assert_allclose(pu, pdn, rtol=1e-10)
    np.testing.assert_allclose(du * S**2, -dd * 100.0**2, rtol=1e-8)


@pytest.mark.parametrize("up,B", [(True, 108.0), (False, 93.0)])
def test_delta_hedge_replicates_at_model_price(up: bool, B: float) -> None:
    paths = gbm_paths(2000, 1500, seed=3)
    pl, touched, price = hedged_pnl(paths, B, up)
    assert 0.05 < touched.mean() < 0.95
    assert abs(pl.mean()) < 0.015
    assert pl.std() < 0.12


def test_undercharged_premium_loses_the_gap() -> None:
    paths = gbm_paths(500, 800, seed=4)
    pl, _, price = hedged_pnl(paths, 108.0, True)
    pl_low, _, _ = hedged_pnl(paths, 108.0, True, premium=price - 0.05)
    assert pl_low.mean() == pytest.approx(pl.mean() - 0.05, abs=1e-12)


def test_equal_premium_shortfall_not_above_own_price_when_bound_exceeds_price() -> None:
    rng = np.random.default_rng(5)
    n = 500
    price = rng.uniform(0.1, 0.8, n)
    ep = pd.DataFrame({"bound": price + rng.uniform(0.0, 0.2, n), "touched": rng.random(n) < 0.5})
    arm = pd.DataFrame({"price": price, "pnl": rng.normal(0.0, 0.4, n)})
    own, eq = dh.arm_outcome(ep, arm, "own"), dh.arm_outcome(ep, arm, "equal")
    assert (eq["shortfall"] <= own["shortfall"] + 1e-15).all()
    assert (eq["shortfall"] >= 0).all()
    assert stats.es(eq["shortfall"].to_numpy()) <= stats.es(own["shortfall"].to_numpy())


def test_arm_outcome_shortfall_is_hedge_value_below_payoff() -> None:
    ep = pd.DataFrame({"bound": [0.5, 0.5, 0.5], "touched": [True, True, False]})
    arm = pd.DataFrame({"price": [0.4, 0.4, 0.4], "pnl": [0.3, 0.7, -0.6]})
    out = dh.arm_outcome(ep, arm, "equal")
    np.testing.assert_allclose(out["pnl"], [-0.2, 0.2, -0.1])
    np.testing.assert_allclose(out["shortfall"], [0.2, 0.0, 0.1])


def test_es10_difference_properties() -> None:
    rng = np.random.default_rng(6)
    x = rng.exponential(0.2, 400)
    labels = np.repeat(np.arange(20), 20).astype(str)
    assert stats.es(x + 0.3) == pytest.approx(stats.es(x) + 0.3)
    assert stats.es(x) >= x.mean()
    same = stats.es_diff_studentized(x, x, labels, n_boot=50)
    assert same["estimate"] == pytest.approx(0.0)
    res = stats.es_diff_studentized(x + 0.1, x, labels, n_boot=200)
    assert res["estimate"] == pytest.approx(0.1)
    assert res["stud_90"][0] < 0.1 < res["stud_90"][1]
    assert stats.five_state(res["stud_90"], res["stud_95"], 0.02) in {"beyond", "nonzero-not-beyond", "inconclusive"}


def make_unit(n_days: int = 8, seed: int = 7, touch_level: float = 1.02) -> Unit:
    """Synthetic screened unit with Black prices at ATM vol; the window path is a GBM with a gap of missing forwards."""
    tau0, spot0, F, D = 30 / 365, 100.0, 100.4, 0.998
    rng = np.random.default_rng(seed)
    close = spot0 * np.exp(np.cumsum(rng.normal(0.003, 0.01, n_days)))
    tau = np.array([(30 - d - 1) / 365 for d in range(n_days)])
    fwd = close * F / spot0
    fwd[2] = np.nan
    ks = np.arange(90.0, 115.0, 1.0)
    call = np.array([D * bs.black_forward_price(F, k, 0.2, tau0, True) for k in ks])
    put = np.array([D * bs.black_forward_price(F, k, 0.2, tau0, False) for k in ks])
    return Unit(underlying="TST", expiry=pd.Timestamp("2020-02-21"), pricing_day=pd.Timestamp("2020-01-22"), spot0=spot0,
                F=F, D=D, max_resid_ticks=0.0, n_strikes=len(ks), call_k=ks, call_px=call, call_vol=np.full(len(ks), 50.0),
                put_k=ks, put_px=put, put_vol=np.full(len(ks), 50.0), atm_iv=0.2,
                win_dates=pd.date_range("2020-01-23", periods=n_days).to_numpy(), win_open=close, win_high=close * 1.004,
                win_low=close * 0.996, win_close=close, win_fwd=fwd, win_fwd_pairs=np.ones(n_days, dtype=int), win_tau=tau,
                tau0=tau0)


def test_forward_path_carries_ratio_over_missing_forward() -> None:
    u = make_unit()
    path = dh.forward_path(u)
    assert path[0] == u.F
    assert path[3] / u.win_close[2] == pytest.approx(path[2] / u.win_close[1])
    assert path[1] == pytest.approx(u.win_fwd[0])


def test_barrier_implied_vol_uses_option_beyond_the_barrier_and_recovers_vol() -> None:
    u = make_unit()
    sigma, fb = dh.barrier_implied_vol(u, 105.3, True)
    assert not fb and sigma == pytest.approx(0.2, abs=1e-4)
    sigma, fb = dh.barrier_implied_vol(u, 95.5, False)
    assert not fb and sigma == pytest.approx(0.2, abs=1e-4)
    sigma, fb = dh.barrier_implied_vol(u, 130.0, True)
    assert fb and sigma == pytest.approx(0.2, abs=1e-3)


def test_delta_arm_on_synthetic_unit_is_consistent_with_core_hedge() -> None:
    u = make_unit()
    ep = hedge.build_episodes([u])
    assert ep["touched"].any() and (~ep["touched"]).any()
    arm = dh.delta_arm([u], ep, "flat")
    ok = ~ep["through0"]
    assert arm.loc[ok, ["price", "pnl"]].notna().all().all()
    r = ep[ep["touched"] & ok].index[0]
    F = dh.forward_path(u)
    j = int(ep.loc[r, "j"])
    S = np.concatenate([[u.spot0], u.win_close])
    tau = np.concatenate([[u.tau0], u.win_tau])
    price, pnl, _ = dh.forward_hedge_pnl(S[: j + 1], tau[: j + 1], F[: j + 2], ep.loc[r, "b"] * u.F, 0.2, u.carry,
                                         ep.loc[r, "side"] == "up")
    assert arm.loc[r, "price"] == pytest.approx(price) and arm.loc[r, "pnl"] == pytest.approx(pnl)
    smile = dh.delta_arm([u], ep, "smile")
    assert smile["sigma"].notna().all()
