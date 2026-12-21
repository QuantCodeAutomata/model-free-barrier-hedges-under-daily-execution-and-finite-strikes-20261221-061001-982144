"""Tests of the execution-timing variants, the cost variants and the fill of dropped touches."""

import numpy as np
import pandas as pd
import pytest

from src import bs, config, hedge, variants
from src.panel import Unit


def synthetic_ep() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400
    S_c = rng.uniform(95, 105, n)
    return pd.DataFrame({
        "side": np.where(rng.random(n) < 0.5, "up", "down"), "S_T": S_c + rng.normal(0, 2, n), "S_c": S_c,
        "K": rng.uniform(96, 104, n), "lam": rng.uniform(0.05, 0.4, n), "pi": rng.uniform(0.1, 0.5, n),
        "F_s": S_c * 1.001, "F_next": S_c * 1.002 + rng.normal(0, 0.5, n), "open_next": S_c + rng.normal(0, 0.5, n),
        "j": rng.integers(0, 10, n), "n_win": 10})


def test_shortfall_from_fill_matches_hedge_terminal_value() -> None:
    ep = synthetic_ep()
    sf = variants.shortfall_from_fill(ep, ep["F_s"].to_numpy())
    ref = [max(0.0, 1.0 - hedge.terminal_value(r.S_T, r.K, r.lam, r.F_s, r.side == "up")) for r in ep.itertuples()]
    assert np.allclose(sf, ref)


@pytest.mark.parametrize("variant", variants.TIMING_VARIANTS)
def test_timing_variants_reduce_to_baseline_when_delay_is_zero(variant: str) -> None:
    ep = synthetic_ep()
    fill, ok = variants.variant_fill(ep, variant, delay=0)
    assert ok.all() and np.array_equal(fill, ep["F_s"].to_numpy())


def test_timing_variant_definitions_and_expiry_day_keeps_touch_fill() -> None:
    ep = synthetic_ep()
    ep.loc[0, "j"] = ep.loc[0, "n_win"] - 1
    base = ep["F_s"].to_numpy()
    last = (ep["j"] == ep["n_win"] - 1).to_numpy()
    assert last[0] and not last.all()
    for variant, expected in {"next_settlement": ep["F_next"], "touch_spot_close": ep["S_c"],
                              "next_open_basis": ep["open_next"] * ep["F_s"] / ep["S_c"],
                              "next_open_spot": ep["open_next"]}.items():
        fill, ok = variants.variant_fill(ep, variant)
        expected = expected.to_numpy().copy()
        if variant != "touch_spot_close":
            expected[last] = base[last]
        assert np.allclose(fill, expected) and ok.all()


def test_undefined_next_day_is_masked() -> None:
    ep = synthetic_ep()
    ep.loc[3, "F_next"] = np.nan
    _, ok = variants.variant_fill(ep, "next_settlement")
    assert not ok[3] and ok.sum() == len(ep) - 1


def test_cost_is_monotone_in_ticks_and_break_even_hits_target() -> None:
    ep = synthetic_ep()
    p90 = [variants.pooled_p90_premium(ep, variants.cost_per_leg(ep, h)) for h in (0.0, 0.5, 1.0, 2.0, 5.0)]
    assert all(b >= a for a, b in zip(p90, p90[1:])) and p90[-1] > p90[0]
    h = variants.break_even_ticks(ep, 0.02)
    assert variants.pooled_p90_premium(ep, variants.cost_per_leg(ep, h)) - p90[0] == pytest.approx(0.02, abs=1e-6)


def test_cost_formula_on_hand_example() -> None:
    ep = synthetic_ep().iloc[:2]
    cost = variants.cost_per_leg(ep, 2.0)
    assert np.allclose(cost, config.COST_LEGS * ep["lam"].to_numpy() * 2.0 * config.TICK)
    assert np.allclose(variants.cost_per_leg(ep, 0.0, venue=np.array([0.1, 0.2])),
                       config.COST_LEGS * ep["lam"].to_numpy() * np.array([0.1, 0.2]))


def test_fill_forward_formula() -> None:
    assert variants.fill_forward(101.0, 100.4, 100.0, expiry_day=False) == pytest.approx(101.0 * 1.004)
    assert variants.fill_forward(101.0, 100.4, 100.0, expiry_day=True) == 101.0


def black_unit(win_fwd: list[float], win_high: list[float], win_close: list[float]) -> Unit:
    F, D, tau0 = 100.0, 1.0, 0.1
    k = np.arange(90.0, 111.0)
    call = np.array([bs.black_forward_price(F, x, 0.2, tau0, True) for x in k])
    put = np.array([bs.black_forward_price(F, x, 0.2, tau0, False) for x in k])
    n = len(win_close)
    return Unit(
        underlying="TST", expiry=pd.Timestamp("2020-03-20"), pricing_day=pd.Timestamp("2020-03-10"), spot0=100.0, F=F, D=D,
        max_resid_ticks=0.0, n_strikes=len(k), call_k=k, call_px=call, call_vol=np.full(len(k), 50.0), put_k=k, put_px=put,
        put_vol=np.full(len(k), 50.0), atm_iv=0.2, win_dates=pd.date_range("2020-03-11", periods=n).to_numpy(),
        win_open=np.array(win_close), win_high=np.array(win_high), win_low=np.full(n, 90.0), win_close=np.array(win_close),
        win_fwd=np.array(win_fwd), win_fwd_pairs=np.ones(n, dtype=int), win_tau=np.linspace(0.08, 0.0, n), tau0=tau0)


def closed_unit() -> Unit:
    return black_unit([100.2, 100.4, 101.9], [100.5, 104.0, 101.0], [100.0, 103.0, 101.5])


def build(units: list[Unit]) -> pd.DataFrame:
    return hedge.build_episodes(units, barriers_up=[1.03], barriers_down=[])


def test_dropped_touch_is_filled_from_previous_forward_scaled_by_close_change() -> None:
    u = black_unit([100.2, np.nan, 101.9], [100.5, 104.0, 101.0], [100.0, 103.0, 101.5])
    u.pricing_day = pd.Timestamp("2020-03-09")
    df = build([closed_unit(), u])
    assert df["dropped"].tolist() == [False, True]
    out = variants.fill_dropped(df, [closed_unit(), u])
    assert out["filled"].tolist() == [False, True]
    Fx = 103.0 * 100.2 / 100.0
    assert out["F_s"].iloc[1] == pytest.approx(Fx)
    r = out.iloc[1]
    V = r["lam"] * (max(101.5 - r["K"], 0.0) + Fx - 101.5)
    assert r["shortfall"] == pytest.approx(max(0.0, 1.0 - V)) and r["shortfall_prem"] == pytest.approx(r["shortfall"] / r["pi"])


def test_dropped_touch_on_expiry_day_is_filled_at_the_spot_close() -> None:
    u = black_unit([100.2, 100.4, np.nan], [100.5, 101.0, 104.0], [100.0, 100.5, 103.2])
    u.pricing_day = pd.Timestamp("2020-03-09")
    out = variants.fill_dropped(build([closed_unit(), u]), [closed_unit(), u])
    assert out["F_s"].iloc[1] == pytest.approx(103.2)


def test_dropped_touch_without_earlier_forward_uses_pricing_day_forward() -> None:
    u = black_unit([np.nan, 101.0, 101.2], [104.0, 102.0, 101.0], [103.0, 101.5, 101.4])
    u.pricing_day = pd.Timestamp("2020-03-09")
    out = variants.fill_dropped(build([closed_unit(), u]), [closed_unit(), u])
    assert out["F_s"].iloc[1] == pytest.approx(103.0 * u.F / u.spot0)


def test_kept_rows_are_unchanged_by_the_fill() -> None:
    u = closed_unit()
    df = build([u])
    out = variants.fill_dropped(df, [u])
    assert not out["filled"].any() and np.array_equal(out["shortfall"], df["shortfall"])
