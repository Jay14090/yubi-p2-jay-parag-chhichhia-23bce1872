"""Convert trades to z-spreads over the risk-free curve of the trade date."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lantern.core.config import SolverConfig
from lantern.curve.fit import CurveHistory
from lantern.curve.multi import params_asof, zero_rates_multi
from lantern.pricing import engine
from lantern.pricing.universe import Universe

FloatArray = NDArray[np.float64]
BPS = 1e4


def zero_rates_for_batch(
    batch: engine.Batch, history: CurveHistory, days: NDArray[np.int64]
) -> FloatArray:
    """Per-flow zero rates from the curve in force on each request's day."""
    params = params_asof(history, days)
    return zero_rates_multi(params[batch.flow_req], np.maximum(batch.curve_times, 1e-6))


def trade_spreads(
    trades: pd.DataFrame, universe: Universe, history: CurveHistory, solver: SolverConfig
) -> pd.DataFrame:
    """Add ``z_bps`` (z-spread over the trade-day curve) and ``spread_duration``.

    Trades whose spread cannot be solved inside the solver bracket (for example a defaulted
    bond quoted near recovery) get ``NaN`` and are excluded from modelling by the caller.
    """
    out = trades.copy()
    if out.empty:
        out["z_bps"] = np.empty(0)
        out["spread_duration"] = np.empty(0)
        return out
    bond = out["bond"].to_numpy(dtype=np.int64)
    settle = out["settle"].to_numpy(dtype=np.int64)
    day = out["day"].to_numpy(dtype=np.int64)
    batch = engine.prepare(universe.table, bond, settle)
    zr = zero_rates_for_batch(batch, history, day)
    dirty = out["price"].to_numpy(dtype=np.float64) + batch.accrued
    solved = engine.zspread_from_dirty(
        batch, zr, dirty, solver.spread_tol, solver.max_iter, solver.spread_bracket
    )
    z = np.where(solved.converged, solved.values, np.nan)
    dur = np.full(len(z), np.nan)
    ok = np.isfinite(z)
    dur[ok] = engine.spread_duration(batch, zr, np.nan_to_num(z))[ok]
    out["z_bps"] = z * BPS
    out["spread_duration"] = dur
    return out
