"""Spot-envelope repricing (paper Sec. 5.3): barrier formulas, reproduction gate and premium ordering on synthetic chains."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import bs, envelope, hedge
from src.panel import Unit

F, D, TAU = 100.0, 0.99, 0.1
STRIKES = np.arange(80.0, 121.0, 1.0)


def make_unit(x0: float, highs: list[float], lows: list[float], fwd: list[float], closes: list[float] | None = None) -> Unit:
    """Unit with Black(25%) chain on forward 100 and a hand-set window."""
    call = np.array([D * bs.black_forward_price(F, k, 0.25, TAU, True) for k in STRIKES])
    put = np.array([D * bs.black_forward_price(F, k, 0.25, TAU, False) for k in STRIKES])
    n = len(highs)
    closes = closes if closes is not None else [0.5 * (h + lo) for h, lo in zip(highs, lows)]
    return Unit(
        underlying="GLD", expiry=pd.Timestamp("2020-02-21"), pricing_day=pd.Timestamp("2020-01-17"), spot0=x0 * F, F=F, D=D,
        max_resid_ticks=0.0, n_strikes=len(STRIKES), call_k=STRIKES, call_px=call, call_vol=np.ones(len(STRIKES)),
        put_k=STRIKES, put_px=put, put_vol=np.ones(len(STRIKES)), atm_iv=0.25,
        win_dates=pd.date_range("2020-01-21", periods=n).to_numpy(), win_open=np.array(closes), win_high=np.array(highs, dtype=float),
        win_low=np.array(lows, dtype=float), win_close=np.array(closes, dtype=float), win_fwd=np.array(fwd, dtype=float),
        win_fwd_pairs=np.ones(n, dtype=int), win_tau=np.linspace(TAU, 0.01, n), tau0=TAU)


def test_envelope_barrier_formulas() -> None:
    assert envelope.envelope_barrier(1.05, 1.02, True) == pytest.approx(1.05 / 1.02)
    assert envelope.envelope_barrier(1.05, 0.98, True) == 1.05
    assert envelope.envelope_barrier(0.95, 0.98, False) == pytest.approx(0.95 / 0.98)
    assert envelope.envelope_barrier(0.95, 1.02, False) == 0.95
    assert envelope.envelope_barrier(1.05, 1.0, True) == 1.05 and envelope.envelope_barrier(0.95, 1.0, False) == 0.95


def test_envelope_is_never_beyond_the_unenveloped_barrier() -> None:
    for x0 in (0.9, 0.99, 1.0, 1.01, 1.1):
        assert envelope.envelope_barrier(1.05, x0, True) <= 1.05
        assert envelope.envelope_barrier(0.95, x0, False) >= 0.95


def test_trigger_condition_at_pricing_matches_spot_beyond_envelope_barrier() -> None:
    for x0 in (0.9, 0.97, 1.0, 1.03, 1.1):
        for b, up in ((1.05, True), (0.95, False)):
            beta = envelope.envelope_barrier(b, x0, up)
            beyond = x0 >= beta if up else x0 <= beta
            assert envelope.trigger_holds_at_pricing(b, x0, up) == beyond
    assert envelope.trigger_holds_at_pricing(1.05, 1.03, True) and not envelope.trigger_holds_at_pricing(1.05, 1.02, True)
    assert envelope.trigger_holds_at_pricing(0.95, 0.97, False) and not envelope.trigger_holds_at_pricing(0.95, 0.98, False)


def path_unit(x0: float) -> Unit:
    return make_unit(x0, [101, 103, 105.5, 104], [99, 100.5, 103, 102], [100.5, 102.5, 104.5, 103.5], [100, 102, 105, 103])


@pytest.mark.parametrize("x0", [0.97, 1.0, 1.03])
@pytest.mark.parametrize("b,up", [(1.05, True), (1.03, True), (0.95, False), (0.97, False)])
def test_switched_off_envelope_reproduces_baseline_cell(x0: float, b: float, up: bool) -> None:
    u = path_unit(x0)
    base = hedge.cell_record(u, b, up)
    rec = envelope.envelope_record(u, b, up, envelope=False)
    assert rec["beta"] == b and rec["trig"] == base["touched"] == rec["event"]
    for key in ("pi", "lam", "K", "ratio", "shortfall", "F_s", "S_c", "V"):
        assert rec.get(key) == base.get(key)


def test_switched_off_envelope_reproduces_build_episodes_table() -> None:
    units = [replace(path_unit(x0), pricing_day=pd.Timestamp("2020-01-17") + pd.Timedelta(days=i)) for i, x0 in enumerate((0.97, 1.0, 1.03))]
    cells = envelope.build_envelope_cells(units)
    ref = hedge.build_episodes(units)
    m = cells.merge(ref, on=["chain", "expiry", "pricing_day", "side", "b"], suffixes=("", "_ref"))
    assert len(m) == len(ref) == len(cells)
    assert np.array_equal(m["pi_0"], m["pi_ref"]) and np.array_equal(m["lam_0"], m["lam_ref"])
    assert np.array_equal(m["shortfall_0"].fillna(-1), m["shortfall_ref"].fillna(-1))


@pytest.mark.parametrize("x0", [0.97, 1.03])
def test_envelope_premium_is_not_below_baseline(x0: float) -> None:
    u = path_unit(x0)
    for b, up in ((1.05, True), (0.95, False)):
        env, base = envelope.envelope_record(u, b, up), envelope.envelope_record(u, b, up, envelope=False)
        assert env["pi"] >= base["pi"] - 1e-15
    gain = [envelope.envelope_record(u, b, up)["pi"] / envelope.envelope_record(u, b, up, envelope=False)["pi"]
            for b, up in ((1.05, True), (0.95, False))]
    assert max(gain) > 1.0


def test_envelope_premium_equals_baseline_at_unit_spot_forward_ratio() -> None:
    u = path_unit(1.0)
    for b, up in ((1.05, True), (0.95, False)):
        assert envelope.envelope_record(u, b, up)["pi"] == envelope.envelope_record(u, b, up, envelope=False)["pi"]


def test_envelope_trigger_precedes_the_spot_event_and_uses_that_days_forward() -> None:
    u = path_unit(1.03)
    rec = envelope.envelope_record(u, 1.05, True)
    beta = 1.05 / 1.03
    assert rec["beta"] == pytest.approx(beta) and rec["event"] and rec["trig"]
    assert rec["j"] == 1 and rec["F_s"] == 102.5
    base = envelope.envelope_record(u, 1.05, True, envelope=False)
    assert base["j"] == 2 and base["j"] >= rec["j"]
    assert rec["lam"] == pytest.approx(1.0 / (beta * F - rec["K"]))


def test_false_trigger_reports_loss_against_zero_payoff() -> None:
    u = make_unit(1.03, [101.5, 102, 102], [100, 101, 101], [101, 101.5, 101.5], [101, 101.5, 101.5])
    rec = envelope.envelope_record(u, 1.05, True)
    assert rec["trig"] and not rec["event"] and "shortfall" not in rec
    assert rec["false_shortfall"] == pytest.approx(max(0.0, -rec["V"])) and rec["false_shortfall"] >= 0.0


def test_event_implies_trigger_on_synthetic_paths() -> None:
    for x0 in (0.96, 1.0, 1.04):
        u = path_unit(x0)
        for b, up in ((1.03, True), (1.05, True), (0.97, False), (0.95, False)):
            rec = envelope.envelope_record(u, b, up)
            assert (not rec["event"]) or rec["trig"]


def test_benchmark_cells_require_event_and_exclude_through_at_pricing() -> None:
    units = [path_unit(x0) for x0 in (0.97, 1.0, 1.03)]
    cells = envelope.build_envelope_cells(units)
    bench = envelope.benchmark_cells(cells)
    assert bench["event"].all() and not bench["through0"].any() and bench["shortfall"].notna().all()
    assert (bench["premium_ratio"] >= 1.0 - 1e-12).all()
