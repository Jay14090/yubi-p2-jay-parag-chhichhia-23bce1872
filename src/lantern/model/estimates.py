"""Latent spread estimates for any set of bonds as of a date at or after the last trade."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from lantern.core.errors import LookAheadError
from lantern.model.covariance import Covariance
from lantern.model.ml import prior_features, scale_features
from lantern.model.pipeline import ModelFit
from lantern.model.runner import NEVER
from lantern.model.structure import DAYS_PER_YEAR

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class SpreadEstimates:
    """Per-bond spread estimates (bps) for a reference-size trade as of ``as_of``."""

    as_of: int
    bond: IntArray
    mean: FloatArray
    var: FloatArray
    sigma: FloatArray
    latent_var: FloatArray
    common_mean: FloatArray
    offset: FloatArray
    bond_effect: FloatArray
    rating: IntArray
    staleness: FloatArray
    issuer_staleness: FloatArray
    n_trades: IntArray
    market: FloatArray
    sector: FloatArray
    issuer: FloatArray
    loadings_idx: IntArray
    loadings_w: FloatArray
    covariance: Covariance


def spread_estimates(
    fit: ModelFit, as_of: int, bonds: IntArray | None = None, rating: IntArray | None = None
) -> SpreadEstimates:
    """Estimate bonds as of the close of ``as_of`` (on or after the last processed day).

    Rating actions dated up to ``as_of`` are applied and process noise is added for the
    business days since the last trade day; the fitted model itself is not modified.
    ``rating`` overrides the rating in force (for what-if analysis and INV-9 tests)."""
    run = fit.run
    if run.final is None or run.book is None or run.last_day is None:
        raise LookAheadError("model has not processed any trades")
    if as_of < run.last_day:
        raise LookAheadError(
            f"as-of day {as_of} precedes the model's last processed day "
            f"{run.last_day}; refit on a snapshot instead"
        )
    st = fit.structure
    flt = copy.deepcopy(run.final)
    book = copy.deepcopy(run.book)
    ratings = fit.data.ratings
    days = ratings["day"].to_numpy(dtype=np.int64)
    hi = int(np.searchsorted(days, as_of, side="right"))
    if hi > run.ratings_applied:
        for issuer, notches in book.apply(ratings.iloc[run.ratings_applied : hi]):
            flt.rating_shock(issuer, notches)
    flt.advance(fit.data.calendar.business_days_between(run.last_day, as_of))

    b = (
        np.arange(st.n_bonds, dtype=np.int64)
        if bonds is None
        else np.asarray(bonds, dtype=np.int64)
    )
    r = book.rating[b] if rating is None else np.asarray(rating, dtype=np.int64)
    idx, w = st.loadings(b, as_of, r)
    common, common_var, effect, effect_var = flt.predict(b, idx, w)
    x = flt.ordered_state()
    market = w[:, 0] * x[idx[:, 0]] + w[:, 1] * x[idx[:, 1]]
    day = np.full(len(b), as_of, dtype=np.int64)
    offset = fit.prior.predict(prior_features(fit.bonds, b, day, r, st.sector_names))
    ref = np.full(len(b), fit.cfg.run.reference_notional_cr)
    latent_var = common_var + effect_var
    var = latent_var + fit.noise.variance(ref)
    assert run.last_trade is not None and run.trade_count is not None
    last = run.last_trade[b]
    staleness = np.where(last >= 0, as_of - last, NEVER).astype(np.float64)
    issuer_last = np.full(len(st.issuer_ids), -1, dtype=np.int64)
    np.maximum.at(issuer_last, st.bond_issuer, run.last_trade)
    il = issuer_last[st.bond_issuer[b]]
    issuer_staleness = np.where(il >= 0, as_of - il, NEVER).astype(np.float64)
    tenor = (st.bond_maturity[b] - as_of) / DAYS_PER_YEAR
    sd = np.sqrt(var)
    feats = scale_features(sd, staleness, issuer_staleness, run.trade_count[b], ref, r, tenor)
    sigma = fit.scale.predict(feats, sd)
    return SpreadEstimates(
        as_of=as_of,
        bond=b,
        mean=common + offset + effect,
        var=var,
        sigma=sigma,
        latent_var=latent_var,
        common_mean=common,
        offset=offset,
        bond_effect=effect,
        rating=r,
        staleness=staleness,
        issuer_staleness=issuer_staleness,
        n_trades=run.trade_count[b],
        market=market,
        sector=x[idx[:, 2]],
        issuer=x[idx[:, 3]],
        loadings_idx=idx,
        loadings_w=w,
        covariance=flt.cov,
    )
