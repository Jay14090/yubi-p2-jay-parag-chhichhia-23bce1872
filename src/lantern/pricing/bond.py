"""Scalar pricing of a single bond: the readable reference path.

Discounting follows the street convention used by QuantLib's ``CashFlows::npv`` with a
compounded yield: the discount time of a cash flow is the sum of period year fractions under
the bond's day count, the first (current) period contributing ``yf(s_m, e_m) - yf(s_m, t)``
for settlement ``t``. With yield ``y`` compounded ``f`` times a year,

    DF(T) = (1 + y / f) ** (-f T),     dirty = sum_k CF_k DF(T_k) * 100 / N(t)

where ``N(t)`` is the outstanding notional at settlement (per 100 original face). Accrued
interest is ``c_m * 100 * yf(s_m, t)`` per 100 of outstanding notional and clean = dirty -
accrued. Flows paid on the settlement date belong to the seller and are excluded.

Z-spread pricing discounts off a continuously compounded zero curve ``r(T)`` with times
``T = ACT/365F(t, pay)``: ``DF = exp(-(r(T) + z) T)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from lantern.core.errors import ConventionError, SolverError
from lantern.pricing.cashflows import BondCashflows
from lantern.pricing.daycount import year_fraction

FloatArray = NDArray[np.float64]
ZeroCurve = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True)
class FlowSet:
    """Cash flows remaining after settlement with their yield-discount times."""

    times: FloatArray
    curve_times: FloatArray
    amounts: FloatArray
    outstanding: float
    accrued: float
    compounding: int


def locate(cf: BondCashflows, settle: int) -> int:
    """Index of the period whose payment is the first strictly after settlement."""
    m = int(np.searchsorted(cf.acc_end, settle, side="right"))
    if m >= cf.n_periods:
        raise ConventionError(f"{cf.isin}: settlement {settle} is on or after maturity")
    return m


def flows(cf: BondCashflows, settle: int) -> FlowSet:
    """Remaining flows, discount times and accrued interest at a settlement day."""
    m = locate(cf, settle)
    if settle < int(cf.acc_start[0]):
        raise ConventionError(f"{cf.isin}: settlement {settle} is before the issue date")
    start, rs, re = int(cf.acc_start[m]), int(cf.ref_start[m]), int(cf.ref_end[m])
    if cf.direct_time:
        t0 = year_fraction(cf.dc, settle, int(cf.acc_end[m]))
    else:
        t0 = float(cf.yf[m]) - year_fraction(cf.dc, start, settle, rs, re)
    times = t0 + (np.cumsum(cf.yf[m:]) - cf.yf[m])
    amounts = cf.coupon[m:] + cf.principal[m:]
    outstanding = float(cf.nominal[m])
    accrued_frac = 0.0 if cf.direct_time else year_fraction(cf.dc, start, settle, rs, re)
    accrued = float(cf.rate[m]) * 100.0 * accrued_frac
    curve_times = (cf.acc_end[m:] - settle) / 365.0
    return FlowSet(
        times, curve_times.astype(np.float64), amounts, outstanding, accrued, cf.compounding
    )


def _discount(fs: FlowSet, y: float) -> FloatArray:
    base = 1.0 + y / fs.compounding
    if base <= 0:
        raise SolverError(f"yield {y} is below -compounding frequency")
    return np.asarray(base ** (-fs.compounding * fs.times), dtype=np.float64)


def dirty_from_yield(fs: FlowSet, y: float) -> float:
    return float(np.dot(fs.amounts, _discount(fs, y)) * 100.0 / fs.outstanding)


def clean_from_yield(fs: FlowSet, y: float) -> float:
    return dirty_from_yield(fs, y) - fs.accrued


def dirty_derivative(fs: FlowSet, y: float) -> float:
    """dP/dy of the dirty price per 100 outstanding."""
    base = 1.0 + y / fs.compounding
    df = _discount(fs, y)
    return float(-np.dot(fs.amounts * fs.times, df) / base * 100.0 / fs.outstanding)


def yield_from_dirty(
    fs: FlowSet, dirty: float, tol: float, max_iter: int, bracket: tuple[float, float]
) -> float:
    """Invert the price-yield function: Newton with analytic derivative, Brent fallback.

    Raises :class:`SolverError` if the root is not bracketed or does not converge.
    """
    lo, hi = bracket
    f_lo, f_hi = dirty_from_yield(fs, lo) - dirty, dirty_from_yield(fs, hi) - dirty
    if f_lo * f_hi > 0:
        raise SolverError(f"price {dirty:.6f} has no yield in [{lo}, {hi}]")
    y = 0.05
    for _ in range(max_iter):
        f = dirty_from_yield(fs, y) - dirty
        d = dirty_derivative(fs, y)
        if d >= 0 or not math.isfinite(d):
            break
        step = f / d
        y_new = y - step
        if not lo < y_new < hi:
            break
        y = y_new
        if abs(step) < tol:
            return y
    try:
        root, info = brentq(
            lambda v: dirty_from_yield(fs, v) - dirty,
            lo,
            hi,
            xtol=tol,
            maxiter=max_iter,
            full_output=True,
        )
    except (RuntimeError, ValueError) as exc:
        raise SolverError(f"yield solver failed for price {dirty:.6f}: {exc}") from exc
    if not info.converged:
        raise SolverError(f"yield solver did not converge for price {dirty:.6f}")
    return float(root)


@dataclass(frozen=True)
class RiskMeasures:
    macaulay: float
    modified: float
    convexity: float
    dv01: float


def risk(fs: FlowSet, y: float) -> RiskMeasures:
    """Yield risk measures. DV01 is the dirty price change per 100 for a 1bp yield move."""
    f = fs.compounding
    df = _discount(fs, y)
    pv = fs.amounts * df
    price = float(pv.sum())
    mac = float(np.dot(pv, fs.times) / price)
    modified = mac / (1.0 + y / f)
    convexity = float(np.dot(pv, fs.times * (fs.times + 1.0 / f)) / (1.0 + y / f) ** 2 / price)
    dirty = price * 100.0 / fs.outstanding
    return RiskMeasures(mac, modified, convexity, modified * dirty * 1e-4)


def dirty_from_zspread(fs: FlowSet, curve: ZeroCurve, z: float) -> float:
    t = fs.curve_times
    df = np.exp(-(curve(t) + z) * t)
    return float(np.dot(fs.amounts, df) * 100.0 / fs.outstanding)


def spread_duration(fs: FlowSet, curve: ZeroCurve, z: float) -> float:
    """-(1/P) dP/dz for the z-spread."""
    t = fs.curve_times
    pv = fs.amounts * np.exp(-(curve(t) + z) * t)
    return float(np.dot(pv, t) / pv.sum())


def zspread_from_dirty(
    fs: FlowSet,
    curve: ZeroCurve,
    dirty: float,
    tol: float,
    max_iter: int,
    bracket: tuple[float, float],
) -> float:
    """Constant continuously compounded spread over the zero curve that reprices ``dirty``."""
    lo, hi = bracket

    def g(z: float) -> float:
        return dirty_from_zspread(fs, curve, z) - dirty

    if g(lo) * g(hi) > 0:
        raise SolverError(f"price {dirty:.6f} has no z-spread in [{lo}, {hi}]")
    z = 0.0
    for _ in range(max_iter):
        val = g(z)
        deriv = -spread_duration(fs, curve, z) * (val + dirty)
        step = val / deriv
        z_new = z - step
        if not lo < z_new < hi:
            break
        z = z_new
        if abs(step) < tol:
            return z
    root, info = brentq(g, lo, hi, xtol=tol, maxiter=max_iter, full_output=True)
    if not info.converged:
        raise SolverError(f"z-spread solver did not converge for price {dirty:.6f}")
    return float(root)
