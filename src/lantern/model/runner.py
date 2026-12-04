"""Run the spread filter through time, recording strictly causal predictions.

For every business day ``d`` with trades, in this order:

1. process noise for the business days elapsed since the previous processed day;
2. rating actions dated before ``d`` that have not been applied yet;
3. **predict** every trade of day ``d`` from the state at the close of the previous day;
4. **update** the state with day ``d``'s trades.

A prediction for day ``d`` therefore depends only on trades and rating actions dated before
``d`` (INV-2). Rating actions dated ``d`` are applied before the next day's predictions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lantern.calendar.business import BusinessCalendar
from lantern.core.config import HyperValues, RobustConfig
from lantern.core.ratings import RatingScale
from lantern.model.kalman import NoiseCurve, ObservationBatch, SpreadFilter
from lantern.model.structure import FactorStructure, RatingBook

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
log = logging.getLogger("lantern.model")
NEVER = 9999.0


@dataclass(frozen=True)
class ModelData:
    """Trades in model form (sorted by day, then time) and the static structure."""

    structure: FactorStructure
    scale: RatingScale
    calendar: BusinessCalendar
    bond: IntArray
    day: IntArray
    y: FloatArray
    size_cr: FloatArray
    ratings: pd.DataFrame

    @property
    def n(self) -> int:
        return len(self.bond)


@dataclass
class FilterRun:
    """Causal per-trade predictions and run diagnostics."""

    common_mean: FloatArray
    common_var: FloatArray
    bond_effect: FloatArray
    bond_var: FloatArray
    rating: IntArray
    staleness: FloatArray
    issuer_staleness: FloatArray
    n_prior: IntArray
    loglik: float
    n_loglik: int
    gated: list[tuple[int, float]] = field(default_factory=list)
    clipped: int = 0
    tracked: dict[int, list[tuple[int, float, float]]] = field(default_factory=dict)
    final: SpreadFilter | None = None
    book: RatingBook | None = None
    last_day: int | None = None
    ratings_applied: int = 0
    last_trade: IntArray | None = None
    trade_count: IntArray | None = None

    def predictive(self, noise: NoiseCurve, size_cr: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Mean and variance of a trade of the given size in each predicted bond."""
        mean = self.common_mean + self.bond_effect
        return mean, self.common_var + self.bond_var + noise.variance(size_cr)


def market_start(data: ModelData, init_days: int) -> FloatArray:
    """Initial market factor levels from the first ``init_days`` business days of trades.

    Each node gets the mean spread of trades in its rating bucket weighted by the node's
    interpolation weight, falling back to the bucket mean and then the overall mean. These
    days are inside the burn-in and never scored."""
    st = data.structure
    if data.n == 0:
        return np.zeros(st.n_market)
    first = int(data.day[0])
    last = first + int(np.ceil(init_days * 7 / 5))
    sel = (data.day <= last) & np.isfinite(data.y)
    idx, w = st.loadings(data.bond[sel], data.day[sel], st.bond_rating0[data.bond[sel]])
    y = data.y[sel]
    num = np.bincount(idx[:, 0], weights=w[:, 0] * y, minlength=st.n_market)
    num += np.bincount(idx[:, 1], weights=w[:, 1] * y, minlength=st.n_market)
    den = np.bincount(idx[:, 0], weights=w[:, 0], minlength=st.n_market)
    den += np.bincount(idx[:, 1], weights=w[:, 1], minlength=st.n_market)
    overall = float(np.mean(y)) if len(y) else 0.0
    out = np.full(st.n_market, overall)
    by_bucket = num.reshape(st.n_buckets, st.n_nodes).sum(1) / np.maximum(
        den.reshape(st.n_buckets, st.n_nodes).sum(1), 1e-12
    )
    has_bucket = den.reshape(st.n_buckets, st.n_nodes).sum(1) > 0
    for r in range(st.n_buckets):
        for k in range(st.n_nodes):
            j = r * st.n_nodes + k
            if den[j] > 0.5:
                out[j] = num[j] / den[j]
            elif has_bucket[r]:
                out[j] = by_bucket[r]
    return out


def run_filter(
    data: ModelData,
    hyper: HyperValues,
    noise: NoiseCurve,
    robust: RobustConfig,
    market_mean: FloatArray,
    *,
    loglik_days: tuple[int, int] | None = None,
    until_day: int | None = None,
    track: IntArray | None = None,
    offsets: FloatArray | None = None,
    psd_check_every: int = 25,
    vol_scaling: str = "level",
    covariance: str = "dense",
) -> FilterRun:
    """Filter all trades (or those up to ``until_day``) and return causal predictions.

    ``loglik_days = (lo, hi)`` restricts the accumulated log-likelihood to days in
    ``[lo, hi]``; ``track`` lists bonds whose posterior latent spread is recorded at every
    processed close."""
    st = data.structure
    flt = SpreadFilter(st, hyper, noise, robust, market_mean, vol_scaling, covariance)
    book = RatingBook.start(st, data.scale)
    n = data.n
    run = FilterRun(
        common_mean=np.full(n, np.nan),
        common_var=np.full(n, np.nan),
        bond_effect=np.full(n, np.nan),
        bond_var=np.full(n, np.nan),
        rating=np.zeros(n, dtype=np.int64),
        staleness=np.full(n, NEVER),
        issuer_staleness=np.full(n, NEVER),
        n_prior=np.zeros(n, dtype=np.int64),
        loglik=0.0,
        n_loglik=0,
    )
    off = np.zeros(n) if offsets is None else offsets
    last_trade = np.full(st.n_bonds, -1, dtype=np.int64)
    last_issuer = np.full(len(st.issuer_ids), -1, dtype=np.int64)
    count = np.zeros(st.n_bonds, dtype=np.int64)
    rating_days = data.ratings["day"].to_numpy(dtype=np.int64)
    rating_pos = 0
    tracked = np.asarray(track if track is not None else [], dtype=np.int64)
    run.tracked = {int(b): [] for b in tracked}

    days, starts = np.unique(data.day, return_index=True)
    bounds = [*starts.tolist(), n]
    prev: int | None = None
    for k, d in enumerate(days.tolist()):
        if until_day is not None and d > until_day:
            break
        if prev is not None:
            flt.advance(data.calendar.business_days_between(prev, d))
        hi = int(np.searchsorted(rating_days, d, side="left"))
        if hi > rating_pos:
            for issuer, notches in book.apply(data.ratings.iloc[rating_pos:hi]):
                flt.rating_shock(issuer, notches)
            rating_pos = hi
        sl = slice(bounds[k], bounds[k + 1])
        bond = data.bond[sl]
        rating = book.rating[bond]
        idx, w = st.loadings(bond, d, rating)
        mean, var, b, v = flt.predict(bond, idx, w)
        run.common_mean[sl], run.common_var[sl] = mean + off[sl], var
        run.bond_effect[sl], run.bond_var[sl] = b, v
        run.rating[sl] = rating
        seen = last_trade[bond] >= 0
        run.staleness[sl] = np.where(seen, d - last_trade[bond], NEVER)
        iss = st.bond_issuer[bond]
        run.issuer_staleness[sl] = np.where(last_issuer[iss] >= 0, d - last_issuer[iss], NEVER)
        run.n_prior[sl] = count[bond]

        y = data.y[sl]
        ok = np.isfinite(y)
        batch = ObservationBatch(bond[ok], y[ok], data.size_cr[sl][ok], off[sl][ok], idx[ok], w[ok])
        res = flt.update(batch)
        base = bounds[k]
        positions = np.flatnonzero(ok) + base
        run.gated.extend((int(positions[j]), z) for j, z in res.gated)
        run.clipped += res.clipped
        if loglik_days is None or loglik_days[0] <= d <= loglik_days[1]:
            run.loglik += res.loglik
            run.n_loglik += res.n_obs
        last_trade[bond] = d
        last_issuer[iss] = d
        np.add.at(count, bond, 1)
        flt.check_covariance(full=(k % psd_check_every == 0))
        if len(tracked):
            t_idx, t_w = st.loadings(tracked, d, book.rating[tracked])
            t_mean, t_var, t_b, t_v = flt.predict(tracked, t_idx, t_w)
            for j, bnd in enumerate(tracked.tolist()):
                run.tracked[bnd].append((d, float(t_mean[j] + t_b[j]), float(t_var[j] + t_v[j])))
        prev = d
    run.final, run.book, run.last_day, run.ratings_applied = flt, book, prev, rating_pos
    run.last_trade, run.trade_count = last_trade, count
    return run
