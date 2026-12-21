"""Double-barrier cells built from screened units (paper Sec. 6): one cell per unit and (lower, upper) barrier pair."""

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from src import config, dnt
from src.panel import Unit

BARRIER_PAIRS = list(zip(config.LOWER_BARRIERS, config.UPPER_BARRIERS))  # diagonal (lower, upper) pairs, paper Sec. 6


@dataclass
class Cell:
    """One unit x barrier pair with its call curve in forward units."""

    unit: Unit
    b: float  # lower barrier, forward units
    bb: float  # upper barrier, forward units
    k: np.ndarray  # strikes K/F
    c: np.ndarray  # call prices C/(D F)

    @property
    def scale(self) -> float:
        """Price units per forward unit, D * F."""
        return self.unit.D * self.unit.F

    @property
    def cluster(self) -> str:
        """Expiry month label used for clustering."""
        return self.unit.expiry.strftime("%Y-%m")

    @property
    def n_between(self) -> int:
        """Number of listed strikes strictly between the barriers."""
        return int(np.sum((self.k > self.b) & (self.k < self.bb)))

    @property
    def listed_barrier(self) -> bool:
        """True when a barrier coincides with a listed strike (cell excluded from the theorem)."""
        return dnt.barrier_is_listed(self.k, self.b) or dnt.barrier_is_listed(self.k, self.bb)


def iter_cells(units: list[Unit], step: int = 1) -> Iterator[Cell]:
    """Cells of every ``step``-th unit for all barrier pairs; units with fewer than two call strikes are skipped."""
    for u in units[::step]:
        k, c = dnt.unit_curve(u)
        if len(k) < 2:
            continue
        for b, bb in BARRIER_PAIRS:
            yield Cell(u, b, bb, k, c)


def has_gap_day(u: Unit, b: float, bb: float) -> bool:
    """True when some window day opens beyond a barrier while the previous close lies inside the barriers.

    The previous close of the first window day is the pricing-day spot; barriers sit at b*F and bb*F in price
    units. Such a day is a discrete crossing that the continuity premise of the upper bound rules out.
    """
    lo, hi = b * u.F, bb * u.F
    prev = np.concatenate([[u.spot0], u.win_close[:-1]])
    inside = (prev > lo) & (prev < hi)
    beyond = (u.win_open <= lo) | (u.win_open >= hi)
    return bool(np.any(inside & beyond))


def black_scholes_dnt(cell: Cell) -> float:
    """Flat at-the-money-volatility Black-Scholes DNT probability on the cell's forward measure (NaN if no vol)."""
    u = cell.unit
    if not np.isfinite(u.atm_iv) or u.tau0 <= 0:
        return float("nan")
    return dnt.black_dnt_price(u.atm_iv, u.tau0, cell.b, cell.bb)
