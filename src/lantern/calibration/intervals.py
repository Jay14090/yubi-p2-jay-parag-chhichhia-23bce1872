"""Interval construction in spread, price and yield space, and confidence grades.

Spread intervals are ``y_hat +/- q_l sigma_hat`` for each level ``l``. Price and yield
intervals are their exact images through the pricing function: dirty price is strictly
decreasing in the z-spread, so

    price_lo = P(z_hi),  price_hi = P(z_lo),  yield_lo = Y(price_hi),  yield_hi = Y(price_lo)

with ``P`` the full cash-flow discounting at the as-of curve and ``Y`` the exact yield
solver. A first-order duration map ``P(z) ~ P(z0) - D P_dirty(z0) (z - z0)`` ignores
convexity. For a 15-year 8% annual bond at 300 +/- 300 bps over a flat 7% continuously
compounded zero curve the exact
price interval is [63.65, 106.72] around 81.40; the duration map gives [60.37, 102.44],
misplacing the bounds by 3.3 and 4.3 points and making them symmetric when the exact ones are
-17.8 / +25.3 (``tests/property/test_intervals.py``). Coverage statements made in spread space
carry over to price space only through the exact map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from lantern.core.config import GradeRule, SolverConfig
from lantern.core.errors import CalibrationError
from lantern.pricing import engine

FloatArray = NDArray[np.float64]
BPS = 1e4


@dataclass(frozen=True)
class IntervalSet:
    """Intervals at ``levels`` (columns), one row per valuation."""

    levels: tuple[float, ...]
    spread_lo: FloatArray
    spread_hi: FloatArray
    price_lo: FloatArray
    price_hi: FloatArray
    yield_lo: FloatArray
    yield_hi: FloatArray


def spread_bounds(
    mean: FloatArray, sigma: FloatArray, multipliers: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """(n, L) lower and upper spread bounds in bps; raises if any bound is not finite."""
    half = np.asarray(multipliers) * np.asarray(sigma)[:, None]
    if not np.all(np.isfinite(half)):
        raise CalibrationError(
            "a conformal multiplier is infinite: calibration set too small for the requested level"
        )
    return mean[:, None] - half, mean[:, None] + half


def clean_from_spread(batch: engine.Batch, zero_rates: FloatArray, z_bps: FloatArray) -> FloatArray:
    """Clean price per 100 at z-spread ``z_bps`` over the given per-flow zero rates."""
    return engine.dirty_from_zspread(batch, zero_rates, np.asarray(z_bps) / BPS) - batch.accrued


def yield_from_clean(batch: engine.Batch, clean: FloatArray, solver: SolverConfig) -> FloatArray:
    res = engine.yield_from_dirty(
        batch, clean + batch.accrued, solver.yield_tol, solver.max_iter, solver.yield_bracket
    )
    return res.require("yield from interval price bound")


def map_intervals(
    batch: engine.Batch,
    zero_rates: FloatArray,
    levels: tuple[float, ...],
    lo: FloatArray,
    hi: FloatArray,
    solver: SolverConfig,
) -> IntervalSet:
    """Exact price and yield images of spread intervals (see module docstring)."""
    n_levels = lo.shape[1]
    price_lo, price_hi = np.empty_like(lo), np.empty_like(lo)
    yield_lo, yield_hi = np.empty_like(lo), np.empty_like(lo)
    for j in range(n_levels):
        price_lo[:, j] = clean_from_spread(batch, zero_rates, hi[:, j])
        price_hi[:, j] = clean_from_spread(batch, zero_rates, lo[:, j])
        yield_lo[:, j] = yield_from_clean(batch, price_hi[:, j], solver)
        yield_hi[:, j] = yield_from_clean(batch, price_lo[:, j], solver)
    return IntervalSet(levels, lo, hi, price_lo, price_hi, yield_lo, yield_hi)


def effective_observations(reference_noise_var: FloatArray, latent_var: FloatArray) -> FloatArray:
    """Information in units of reference-size trades: ``sigma_obs^2(q_ref) / Var(latent)``.

    A bond observed by ``k`` independent reference-size trades of its own and nothing else
    would have posterior variance ``sigma_obs^2 / k`` (flat prior), so this is ``k``."""
    return np.asarray(reference_noise_var) / np.maximum(np.asarray(latent_var), 1e-12)


def confidence_grade(
    width_bps: FloatArray, effective_obs: FloatArray, rules: list[GradeRule]
) -> NDArray[np.str_]:
    """First rule with ``width <= max_width_bps`` and ``n_eff >= min_effective_obs``."""
    w = np.asarray(width_bps)
    e = np.asarray(effective_obs)
    out = np.full(len(w), rules[-1].grade, dtype=object)
    assigned = np.zeros(len(w), dtype=bool)
    for rule in rules:
        hit = ~assigned & (w <= rule.max_width_bps) & (e >= rule.min_effective_obs)
        out[hit] = rule.grade
        assigned |= hit
    return out.astype(str)
