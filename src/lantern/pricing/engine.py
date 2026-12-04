"""Vectorised pricing over a whole universe.

All bonds' periods are concatenated into flat arrays (CSR layout), so a batch of
``(bond, settlement)`` requests expands into one flat array of remaining cash flows and every
price, yield, spread and risk computation is a handful of NumPy reductions. The formulas are
identical to :mod:`lantern.pricing.bond`; tests require both paths to agree to 1e-10.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lantern.core.errors import ConventionError, SolverError
from lantern.pricing.cashflows import BondCashflows
from lantern.pricing.daycount import year_fraction_vec

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
_STRIDE = 1_000_000  # larger than any day-number span in scope


@dataclass(frozen=True)
class CashflowTable:
    """Flat period table for many bonds."""

    isins: tuple[str, ...]
    offsets: IntArray
    dc: IntArray
    compounding: IntArray
    direct: BoolArray
    acc_start: IntArray
    acc_end: IntArray
    ref_start: IntArray
    ref_end: IntArray
    period_years: FloatArray
    yf: FloatArray
    cumyf: FloatArray
    rate: FloatArray
    nominal: FloatArray
    amount: FloatArray
    key: IntArray

    @classmethod
    def from_cashflows(cls, cfs: Sequence[BondCashflows]) -> CashflowTable:
        if not cfs:
            raise ConventionError("cannot build a cash flow table from zero bonds")
        sizes = np.array([cf.n_periods for cf in cfs], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        owner = np.repeat(np.arange(len(cfs), dtype=np.int64), sizes)

        def cat(name: str) -> NDArray[Any]:
            return np.concatenate([getattr(cf, name) for cf in cfs])

        yf = cat("yf").astype(np.float64)
        cum = np.cumsum(yf)
        base = np.repeat(np.concatenate([[0.0], cum[offsets[1:-1] - 1]]), sizes)
        acc_end = cat("acc_end").astype(np.int64)
        return cls(
            isins=tuple(cf.isin for cf in cfs),
            offsets=offsets,
            dc=np.array([cf.dc for cf in cfs], dtype=np.int64),
            compounding=np.array([cf.compounding for cf in cfs], dtype=np.int64),
            direct=np.array([cf.direct_time for cf in cfs], dtype=bool),
            acc_start=cat("acc_start").astype(np.int64),
            acc_end=acc_end,
            ref_start=cat("ref_start").astype(np.int64),
            ref_end=cat("ref_end").astype(np.int64),
            period_years=cat("period_years").astype(np.float64),
            yf=yf,
            cumyf=cum - base,
            rate=cat("rate").astype(np.float64),
            nominal=cat("nominal").astype(np.float64),
            amount=(cat("coupon") + cat("principal")).astype(np.float64),
            key=acc_end + owner * _STRIDE,
        )

    @property
    def n_bonds(self) -> int:
        return len(self.isins)

    def maturity(self) -> IntArray:
        return self.acc_end[self.offsets[1:] - 1]

    def first_day(self) -> IntArray:
        return self.acc_start[self.offsets[:-1]]


@dataclass(frozen=True)
class Batch:
    """Remaining cash flows of ``R`` (bond, settlement) requests, flattened to ``F`` flows."""

    bond: IntArray
    settle: IntArray
    accrued: FloatArray
    compounding: FloatArray
    flow_req: IntArray
    times: FloatArray
    curve_times: FloatArray
    amounts: FloatArray

    @property
    def size(self) -> int:
        return len(self.bond)

    def _sum(self, values: FloatArray) -> FloatArray:
        return np.bincount(self.flow_req, weights=values, minlength=self.size)

    def subset(self, rows: IntArray) -> tuple[Batch, IntArray]:
        """The batch restricted to request ``rows`` (sorted), and the kept flow indices."""
        counts = np.bincount(self.flow_req, minlength=self.size)
        starts = np.cumsum(counts) - counts
        c = counts[rows]
        flows = np.repeat(starts[rows], c) + (
            np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
        )
        sub = Batch(
            self.bond[rows],
            self.settle[rows],
            self.accrued[rows],
            self.compounding[rows],
            np.repeat(np.arange(len(rows), dtype=np.int64), c),
            self.times[flows],
            self.curve_times[flows],
            self.amounts[flows],
        )
        return sub, flows.astype(np.int64)


def prepare(table: CashflowTable, bond: IntArray, settle: IntArray) -> Batch:
    """Expand requests into remaining flows with discount times and accrued interest."""
    bond = np.asarray(bond, dtype=np.int64)
    settle = np.asarray(settle, dtype=np.int64)
    if bond.shape != settle.shape:
        raise ConventionError("bond and settle arrays must have the same shape")
    if (settle < table.first_day()[bond]).any():
        raise ConventionError("settlement before issue date in batch")
    if (settle >= table.maturity()[bond]).any():
        raise ConventionError("settlement on or after maturity in batch")

    m = np.searchsorted(table.key, settle + bond * _STRIDE, side="right").astype(np.int64)
    dc = table.dc[bond]
    direct = table.direct[bond]
    frac = year_fraction_vec(
        dc, table.acc_start[m], settle, table.ref_start[m], table.ref_end[m], table.period_years[m]
    )
    t_direct = year_fraction_vec(
        dc, settle, table.acc_end[m], table.ref_start[m], table.ref_end[m], table.period_years[m]
    )
    t0 = np.where(direct, t_direct, table.yf[m] - frac)
    accrued = np.where(direct, 0.0, table.rate[m] * 100.0 * frac)

    counts = table.offsets[bond + 1] - m
    flow_req = np.repeat(np.arange(len(bond), dtype=np.int64), counts)
    starts = np.cumsum(counts) - counts
    flow_idx = np.repeat(m, counts) + (np.arange(int(counts.sum())) - np.repeat(starts, counts))
    times = t0[flow_req] + table.cumyf[flow_idx] - table.cumyf[m][flow_req]
    curve_times = (table.acc_end[flow_idx] - settle[flow_req]) / 365.0
    amounts = table.amount[flow_idx] * 100.0 / table.nominal[m][flow_req]
    return Batch(
        bond,
        settle,
        accrued,
        table.compounding[bond].astype(np.float64),
        flow_req,
        times,
        curve_times,
        amounts,
    )


def _discount(b: Batch, y: FloatArray) -> FloatArray:
    f = b.compounding[b.flow_req]
    base = 1.0 + np.asarray(y)[b.flow_req] / f
    return np.asarray(np.power(base, -f * b.times), dtype=np.float64)


def dirty_from_yield(b: Batch, y: FloatArray) -> FloatArray:
    return b._sum(b.amounts * _discount(b, y))


def clean_from_yield(b: Batch, y: FloatArray) -> FloatArray:
    return dirty_from_yield(b, y) - b.accrued


def _price_and_slope(b: Batch, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    df = _discount(b, y)
    pv = b.amounts * df
    f = b.compounding[b.flow_req]
    base = 1.0 + np.asarray(y)[b.flow_req] / f
    return b._sum(pv), -b._sum(pv * b.times / base)


@dataclass(frozen=True)
class SolveResult:
    values: FloatArray
    converged: BoolArray

    def require(self, what: str) -> FloatArray:
        """Return the values, raising if any request failed to converge."""
        if not self.converged.all():
            bad = int((~self.converged).sum())
            raise SolverError(f"{what}: {bad} of {len(self.converged)} requests did not converge")
        return self.values


Solver = Callable[[FloatArray], tuple[FloatArray, FloatArray]]


def _safeguarded_newton(
    make_fun: Callable[[IntArray | None], Solver],
    target: FloatArray,
    bracket: tuple[float, float],
    x0: float,
    tol: float,
    max_iter: int,
) -> SolveResult:
    """Solve ``fun(x) = target`` for a decreasing ``fun``: Newton steps kept inside a shrinking
    bracket, with bisection whenever Newton would leave it.

    ``make_fun(rows)`` returns the price-and-slope function restricted to request ``rows``
    (``None`` for all). Whenever fewer than half of the rows still being evaluated are
    unconverged, the evaluation set shrinks to the unconverged ones, so a few slow requests do
    not keep the whole batch busy. The arithmetic for each request is unchanged."""
    n = len(target)
    lo = np.full(n, bracket[0])
    hi = np.full(n, bracket[1])
    fun = make_fun(None)
    g_lo = fun(lo)[0] - target
    g_hi = fun(hi)[0] - target
    valid = (g_lo >= 0) & (g_hi <= 0) & np.isfinite(target)
    x = np.full(n, x0)
    converged = ~valid
    rows = np.arange(n)
    for _ in range(max_iter):
        open_rows = rows[~converged[rows]]
        if len(open_rows) == 0:
            break
        if len(open_rows) < 0.5 * len(rows):
            rows, fun = open_rows, make_fun(open_rows)
        act = ~converged[rows]
        xr, lr, hr = x[rows], lo[rows], hi[rows]
        g, slope = fun(xr)
        g = g - target[rows]
        lr = np.where(act & (g > 0), xr, lr)
        hr = np.where(act & (g <= 0), xr, hr)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = xr - g / slope
        inside = np.isfinite(newton) & (newton > lr) & (newton < hr)
        step_to = np.where(inside, newton, 0.5 * (lr + hr))
        done = act & (np.abs(step_to - xr) < tol)
        x[rows] = np.where(act, step_to, xr)
        lo[rows], hi[rows] = lr, hr
        converged[rows] = converged[rows] | done
    return SolveResult(x, converged & valid)


def yield_from_dirty(
    b: Batch, dirty: FloatArray, tol: float, max_iter: int, bracket: tuple[float, float]
) -> SolveResult:
    def make(rows: IntArray | None) -> Solver:
        sub = b if rows is None else b.subset(rows)[0]
        return lambda y: _price_and_slope(sub, y)

    return _safeguarded_newton(make, np.asarray(dirty, float), bracket, 0.05, tol, max_iter)


def dirty_from_zspread(b: Batch, zero_rates: FloatArray, z: FloatArray) -> FloatArray:
    """Dirty prices discounting off per-flow zero rates plus a per-request spread."""
    t = b.curve_times
    return b._sum(b.amounts * np.exp(-(zero_rates + np.asarray(z)[b.flow_req]) * t))


def _zprice_and_slope(
    b: Batch, zero_rates: FloatArray, z: FloatArray
) -> tuple[FloatArray, FloatArray]:
    t = b.curve_times
    pv = b.amounts * np.exp(-(zero_rates + z[b.flow_req]) * t)
    return b._sum(pv), -b._sum(pv * t)


def zspread_from_dirty(
    b: Batch,
    zero_rates: FloatArray,
    dirty: FloatArray,
    tol: float,
    max_iter: int,
    bracket: tuple[float, float],
) -> SolveResult:
    def make(rows: IntArray | None) -> Solver:
        if rows is None:
            return lambda z: _zprice_and_slope(b, zero_rates, z)
        sub, flows = b.subset(rows)
        zr = zero_rates[flows]
        return lambda z: _zprice_and_slope(sub, zr, z)

    return _safeguarded_newton(make, np.asarray(dirty, float), bracket, 0.0, tol, max_iter)


def spread_duration(b: Batch, zero_rates: FloatArray, z: FloatArray) -> FloatArray:
    price, slope = _zprice_and_slope(b, zero_rates, np.asarray(z, float))
    return np.asarray(-slope / price, dtype=np.float64)


@dataclass(frozen=True)
class BatchRisk:
    macaulay: FloatArray
    modified: FloatArray
    convexity: FloatArray
    dv01: FloatArray


def risk(b: Batch, y: FloatArray) -> BatchRisk:
    y = np.asarray(y, dtype=np.float64)
    f_flow = b.compounding[b.flow_req]
    pv = b.amounts * _discount(b, y)
    price = b._sum(pv)
    mac = b._sum(pv * b.times) / price
    gross = 1.0 + y / b.compounding
    modified = mac / gross
    convexity = b._sum(pv * b.times * (b.times + 1.0 / f_flow)) / gross**2 / price
    return BatchRisk(mac, modified, convexity, modified * price * 1e-4)
