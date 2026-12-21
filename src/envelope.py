"""Spot-envelope repricing of the one-touch hedge for a spot-barrier exposure (paper Sec. 5.3 'envelope').

The exposure pays 1 at T if the spot touches b*F_hat. With the spot-forward ratio x_t = S_t/F_t moving monotonically
between x_0 = S_0/F_hat and 1 (constant carry), a spot touch of B = b*F_hat puts the forward at B/x_t. The forward
barrier that is certain to be reached whenever the spot event occurs is the envelope
    upper: beta = b*min(1, 1/x_0),    lower: beta = b*max(1, 1/x_0);
the bound is repriced and the hedge rebuilt at beta, the hedge is triggered on the first day the spot reaches
beta*F_hat and the forward leg is executed at that day's synthetic forward.
"""

import numpy as np
import pandas as pd

from src import config, hedge
from src.panel import Unit

BASE_FIELDS = ["pi", "lam", "K", "ratio", "shortfall", "S_c", "F_s", "tau_s", "V"]


def envelope_barrier(b: float, x0: float, up: bool) -> float:
    """Envelope barrier beta in forward units: b*min(1, 1/x_0) (upper) or b*max(1, 1/x_0) (lower)."""
    return b * min(1.0, 1.0 / x0) if up else b * max(1.0, 1.0 / x0)


def trigger_holds_at_pricing(b: float, x0: float, up: bool) -> bool:
    """True when the spot already sits beyond the envelope level at pricing: x_0^2 >= b (upper) or x_0^2 <= b (lower)."""
    return x0 * x0 >= b if up else x0 * x0 <= b


def envelope_record(u: Unit, b: float, up: bool, envelope: bool = True) -> dict | None:
    """Hedge of the spot event 'spot touches b*F_hat' built at the envelope barrier beta (beta = b if not ``envelope``).

    The record is :func:`hedge.cell_record` evaluated at beta (premium, strike, trigger day, forward leg and the
    realised shortfall against a unit payoff) with the spot-event outcome added: ``event`` (the spot touched b*F_hat),
    ``trig`` (the hedge was triggered), ``b``, ``beta`` and ``through0`` (the spot event already holds at pricing).
    ``false_shortfall`` is the loss max(0, -V) of a triggered hedge when the spot event does not occur (payoff 0).
    """
    beta = envelope_barrier(b, u.x0, up) if envelope else b
    rec = hedge.cell_record(u, beta, up)
    if rec is None:
        return None
    event = hedge.first_cross(u, b * u.F, up) >= 0
    rec["trig"] = rec.pop("touched")
    rec["event"] = bool(event)
    rec["b"], rec["beta"] = b, beta
    rec["through0"] = (u.x0 >= b) if up else (u.x0 <= b)
    rec["trigger_at_pricing"] = trigger_holds_at_pricing(b, u.x0, up)
    if not rec["event"] and "V" in rec:
        rec["false_shortfall"] = max(0.0, -rec["V"])
    if not rec["event"] and "shortfall" in rec:
        del rec["shortfall"]
    return rec


def build_envelope_cells(units: list[Unit], barriers_up: list[float] | None = None,
                         barriers_down: list[float] | None = None) -> pd.DataFrame:
    """Baseline and enveloped hedge side by side for every cell where both hedges can be built.

    Baseline columns carry the suffix ``_0`` (premium pi_0, lam_0, shortfall_0, ...); the unsuffixed columns belong
    to the envelope hedge. Cells without a listed strike at either barrier are dropped.
    """
    barriers_up = config.BARRIERS_UP if barriers_up is None else barriers_up
    barriers_down = config.BARRIERS_DOWN if barriers_down is None else barriers_down
    rows = []
    for u in units:
        for up, bs in ((True, barriers_up), (False, barriers_down)):
            for b in bs:
                env = envelope_record(u, b, up)
                base = env if env is not None and env["beta"] == b else envelope_record(u, b, up, envelope=False)
                if env is None or base is None:
                    continue
                env["group"] = config.CHAIN_GROUP[u.underlying]
                env.update({f + "_0": base[f] for f in BASE_FIELDS if f in base})
                rows.append(env)
    df = pd.DataFrame(rows)
    df["cluster"] = df["expiry"].dt.strftime("%Y-%m")
    return df


def benchmark_cells(cells: pd.DataFrame) -> pd.DataFrame:
    """Benchmark sample: spot event occurred, not through at pricing, forward leg executable under both hedges."""
    ok = cells["event"] & ~cells["through0"] & cells["shortfall"].notna() & cells["shortfall_0"].notna()
    out = cells[ok].reset_index(drop=True)
    out["shortfall_prem"] = out["shortfall"] / out["pi"]
    out["shortfall_prem_0"] = out["shortfall_0"] / out["pi_0"]
    out["premium_ratio"] = out["pi"] / out["pi_0"]
    return out
