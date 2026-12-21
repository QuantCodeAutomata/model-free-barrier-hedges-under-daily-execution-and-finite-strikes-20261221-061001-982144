"""Tests of the implied marginals (convexified chain, atoms, positive piecewise-constant density)."""

import numpy as np
from scipy.stats import norm

from src import marginal

SIGMA = 0.07  # Black-Scholes total volatility of the synthetic chain
STRIKES = np.arange(0.80, 1.30, 0.01)


def black_call(k: np.ndarray, s: float = SIGMA) -> np.ndarray:
    """Forward-unit Black-Scholes call c(k) = N(d1) - k N(d2)."""
    d1 = (-np.log(k) + s * s / 2) / s
    return norm.cdf(d1) - k * norm.cdf(d1 - s)


def test_atomic_marginal_reproduces_prices_mass_and_mean() -> None:
    x, m = marginal.atomic_marginal(STRIKES, black_call(STRIKES))
    assert abs(m.sum() - 1.0) < 1e-12 and abs((m * x).sum() - 1.0) < 1e-12
    assert np.abs(marginal.call_of_atoms(x, m, STRIKES) - black_call(STRIKES)).max() < 1e-12
    assert (m > 0).all()


def test_atomic_marginal_wing_is_last_chord_extended_to_axis() -> None:
    k = STRIKES
    c = black_call(k)
    x, _ = marginal.atomic_marginal(k, c)
    slope = (c[-1] - c[-2]) / (k[-1] - k[-2])
    assert abs(x[-1] - (k[-1] - c[-1] / slope)) < 1e-12
    assert abs(marginal.wing_end(k, c) - x[-1]) < 1e-12


def test_convexify_removes_a_violating_point_and_keeps_curve_decreasing() -> None:
    k = np.array([0.9, 0.95, 1.0, 1.05, 1.1])
    c = black_call(k)
    c[2] += 0.01
    xv, cv = marginal.convexify(k, c)
    assert (np.diff(np.diff(cv) / np.diff(xv)) > 0).all() and (np.diff(cv) < 0).all()
    assert marginal.curve_distortion(k, c) > 0
    assert marginal.curve_distortion(k, black_call(k)) < 1e-15


def test_convexify_drops_trailing_flat_prices() -> None:
    k = np.array([0.95, 1.0, 1.05, 1.1, 1.15])
    c = np.concatenate([black_call(k[:3]), [0.001, 0.001]])
    xv, cv = marginal.convexify(k, c)
    assert (np.diff(cv) < 0).all()
    x, m = marginal.atomic_marginal(k, c)
    assert abs(m.sum() - 1.0) < 1e-12 and abs((m * x).sum() - 1.0) < 1e-12


def test_density_marginal_is_positive_and_matches_prices() -> None:
    edges, g, dist = marginal.density_marginal(STRIKES, black_call(STRIKES))
    assert dist < 1e-9 and (g > 0).all()
    assert abs(g.sum() - 1.0) < 1e-12
    assert abs((g * 0.5 * (edges[:-1] + edges[1:])).sum() - 1.0) < 1e-12


def test_density_atoms_preserve_mass_mean_and_listed_prices() -> None:
    k = STRIKES
    edges, g, _ = marginal.density_marginal(k, black_call(k))
    x, m = marginal.density_atoms(edges, g, (0.92, 1.08), 4)
    assert abs(m.sum() - 1.0) < 1e-12 and abs((m * x).sum() - 1.0) < 1e-12
    assert np.abs(marginal.call_of_atoms(x, m, k[1:]) - black_call(k[1:])).max() < 1e-9


def test_unit_curve_normalises_to_forward_units() -> None:
    k, c = marginal.unit_curve(np.array([100.0, 110.0]), np.array([4.0, 1.0]), 100.0, 0.98)
    assert np.allclose(k, [1.0, 1.1]) and np.allclose(c, [4.0 / 98.0, 1.0 / 98.0])
