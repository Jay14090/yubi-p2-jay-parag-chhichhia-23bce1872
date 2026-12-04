"""Fit the full spread model on an ingested market and produce causal trade predictions.

Steps (all estimation uses the training block only):

1. z-spreads of every trade over the trade-date curve;
2. chronological splits by trading day (train / calibration / test with purge gaps) and a
   set of cold-start issuers whose trades are withheld until the test block;
3. size-dependent noise curve from same-day trade pairs;
4. filter variance hyperparameters by maximum likelihood;
5. filter pass 1 without a prior, giving each training trade's residual over its systematic
   factors; the monotone structural prior is fitted to those residuals;
6. filter pass 2 with the structural prior as each bond effect's prior mean: the final
   causal predictions;
7. scale model for conformal score normalisation, fitted on training-block errors.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lantern.core.config import HyperValues, LanternConfig
from lantern.core.errors import DataError
from lantern.core.ratings import RatingScale
from lantern.curve.fit import CurveHistory, fit_history
from lantern.ingest.adapters import IngestResult
from lantern.model.estimate import Estimate, estimate_hyper
from lantern.model.kalman import NoiseCurve
from lantern.model.ml import (
    ScaleModel,
    StructuralPrior,
    prior_features,
    scale_features,
)
from lantern.model.noise import fit_noise_curve, same_day_pairs
from lantern.model.runner import FilterRun, ModelData, market_start, run_filter
from lantern.model.spreads import trade_spreads
from lantern.model.structure import DAYS_PER_YEAR, FactorStructure, RatingBook
from lantern.pricing.universe import Universe

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
log = logging.getLogger("lantern.model")
CRORE = 1e7
SPLIT_NAMES = ("burn_in", "train", "purge", "calib", "test")


@dataclass(frozen=True)
class Ablation:
    """Switches for ablation studies; all off is the full model."""

    no_ml: bool = False
    no_size_noise: bool = False
    no_gating: bool = False

    @property
    def name(self) -> str:
        on = [k for k in ("no_ml", "no_size_noise", "no_gating") if getattr(self, k)]
        return "+".join(on) or "full"


@dataclass(frozen=True)
class Splits:
    burn_end: int
    train_end: int
    calib_start: int
    calib_end: int
    test_start: int
    cold_issuers: tuple[int, ...]

    def label(self, day: IntArray) -> NDArray[np.str_]:
        d = np.asarray(day)
        out = np.full(len(d), "purge", dtype="<U7")
        out[d <= self.burn_end] = "burn_in"
        out[(d > self.burn_end) & (d <= self.train_end)] = "train"
        out[(d >= self.calib_start) & (d <= self.calib_end)] = "calib"
        out[d >= self.test_start] = "test"
        return out


def make_splits(days: IntArray, structure: FactorStructure, cfg: LanternConfig) -> Splits:
    """Chronological blocks over the distinct trading days."""
    u = np.unique(days)
    n = len(u)
    sc, ss = cfg.splits, cfg.state_space
    burn = min(ss.burn_in_days, max(n // 10, 1))
    if n < burn + 3 * (sc.purge_days + 2):
        raise DataError(f"only {n} trading days; too few for train/calibration/test blocks")
    usable = n - burn
    t_end = burn + int(usable * sc.train_frac)
    c_start = min(t_end + sc.purge_days + 1, n - 2)
    c_end = burn + int(usable * (sc.train_frac + sc.calib_frac))
    s_start = min(c_end + sc.purge_days + 1, n - 1)
    rng = np.random.default_rng(sc.cold_start_seed)
    n_iss = len(structure.issuer_ids)
    k = round(sc.cold_start_issuer_frac * n_iss)
    cold = tuple(sorted(rng.choice(n_iss, size=k, replace=False).tolist())) if k else ()
    return Splits(
        int(u[burn - 1]), int(u[t_end]), int(u[c_start]), int(u[c_end]), int(u[s_start]), cold
    )


@dataclass
class ModelFit:
    cfg: LanternConfig
    ablation: Ablation
    history: CurveHistory
    structure: FactorStructure
    data: ModelData
    trades: pd.DataFrame
    splits: Splits
    noise: NoiseCurve
    noise_pairs: int
    estimate: Estimate
    market_mean: FloatArray
    prior: StructuralPrior
    scale: ScaleModel
    run: FilterRun
    bonds: pd.DataFrame
    universe: Universe
    timings: dict[str, float] = field(default_factory=dict)
    gated: pd.DataFrame = field(default_factory=pd.DataFrame)


def _model_data(
    trades: pd.DataFrame, structure: FactorStructure, scale: RatingScale, ingest: IngestResult
) -> ModelData:
    return ModelData(
        structure,
        scale,
        ingest.calendar,
        trades["bond"].to_numpy(dtype=np.int64),
        trades["day"].to_numpy(dtype=np.int64),
        trades["z_bps"].to_numpy(dtype=np.float64),
        trades["notional"].to_numpy(dtype=np.float64) / CRORE,
        ingest.market.ratings,
    )


def fit_model(
    ingest: IngestResult,
    cfg: LanternConfig,
    *,
    history: CurveHistory | None = None,
    ablation: Ablation = Ablation(),
    hyper: HyperValues | None = None,
    track: IntArray | None = None,
    hold_out_cold_start: bool = True,
) -> ModelFit:
    """Fit every layer on the training block and predict all trades causally.

    ``hyper`` skips maximum likelihood (used by ablations and stress runs that reuse the
    main fit's hyperparameters); ``track`` lists bonds whose daily latent spread is kept.
    ``hold_out_cold_start`` withholds the cold-start issuers' trades before the test block,
    which only the evaluation wants: live valuation must use every trade it has."""
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    market = ingest.market
    hist = history if history is not None else fit_history(market.curve, cfg.curve)
    timings["curve"] = time.perf_counter() - t0

    t = time.perf_counter()
    spreads = trade_spreads(market.trades, ingest.universe, hist, cfg.solver)
    unsolved = int(spreads["z_bps"].isna().sum())
    if unsolved:
        log.warning("%d trades have no z-spread in the solver bracket; excluded", unsolved)
    scale_ = RatingScale.from_config(cfg.ratings)
    structure = FactorStructure.build(
        market.bonds, ingest.universe.table.maturity(), scale_, cfg.state_space.tenor_nodes
    )
    splits = make_splits(spreads["day"].to_numpy(), structure, cfg)
    issuer = structure.bond_issuer[spreads["bond"].to_numpy()]
    cold = np.isin(issuer, np.array(splits.cold_issuers, dtype=np.int64)) & hold_out_cold_start
    spreads["split"] = splits.label(spreads["day"].to_numpy())
    spreads["cold_start"] = cold
    withheld = cold & (spreads["day"].to_numpy() < splits.test_start)
    trades = spreads.loc[spreads["z_bps"].notna() & ~withheld].reset_index(drop=True)
    data = _model_data(trades, structure, scale_, ingest)
    timings["spreads"] = time.perf_counter() - t

    ss = cfg.state_space
    robust = ss.robust
    cov_kind = ss.covariance_kind(len(structure.issuer_ids))
    if ablation.no_gating:
        robust = robust.model_copy(update={"huber_k": 1e9, "gate_k": 2e9})
    train = (data.day > splits.burn_end) & (data.day <= splits.train_end)

    t = time.perf_counter()
    diff, q1, q2 = same_day_pairs(
        data.bond[train], data.day[train], data.y[train], data.size_cr[train]
    )
    noise, pairs = fit_noise_curve(diff, q1, q2, ss.noise)
    if ablation.no_size_noise:
        noise = NoiseCurve(float(np.mean(noise.variance(data.size_cr[train]))), 0.0, 0.0)
    market_mean = market_start(data, ss.init_days)
    timings["noise"] = time.perf_counter() - t

    t = time.perf_counter()
    if hyper is None:
        est = estimate_hyper(
            data, ss.model_copy(update={"robust": robust}), noise, market_mean, splits.train_end
        )
    else:
        est = Estimate(hyper, float("nan"), float("nan"), 0, 0, 0.0, "supplied")
    timings["mle"] = time.perf_counter() - t

    t = time.perf_counter()
    sectors = structure.sector_names
    if ablation.no_ml:
        prior = StructuralPrior(None, 0)
        offsets = np.zeros(data.n)
    else:
        first = run_filter(
            data,
            est.hyper,
            noise,
            robust,
            market_mean,
            until_day=splits.train_end,
            psd_check_every=ss.psd_check_every,
            vol_scaling=ss.market_vol_scaling,
            covariance=cov_kind,
        )
        n_first = int(np.searchsorted(data.day, splits.train_end, side="right"))
        feats_train = prior_features(
            market.bonds, data.bond[:n_first], data.day[:n_first], first.rating[:n_first], sectors
        )
        resid = data.y[:n_first] - first.common_mean[:n_first]
        resid[~train[:n_first]] = np.nan
        prior = StructuralPrior.fit(feats_train, resid, cfg.ml.prior, cfg.ml.random_state)
        # A trade's prior depends on the rating in force when it is predicted, which the
        # rating book determines identically in every pass.
        rating = causal_ratings(data)
        offsets = prior.predict(prior_features(market.bonds, data.bond, data.day, rating, sectors))
    final = run_filter(
        data,
        est.hyper,
        noise,
        robust,
        market_mean,
        track=track,
        offsets=offsets,
        psd_check_every=ss.psd_check_every,
        vol_scaling=ss.market_vol_scaling,
        covariance=cov_kind,
    )
    timings["filter"] = time.perf_counter() - t

    t = time.perf_counter()
    mean, var = final.predictive(noise, data.size_cr)
    ref = np.full(data.n, cfg.run.reference_notional_cr)
    _, var_ref = final.predictive(noise, ref)
    model_sd = np.sqrt(var)
    tenor = (structure.bond_maturity[data.bond] - data.day) / DAYS_PER_YEAR
    sfeats = scale_features(
        model_sd,
        final.staleness,
        final.issuer_staleness,
        final.n_prior,
        data.size_cr,
        final.rating,
        tenor,
    )
    abs_err = np.abs(data.y - mean)
    abs_err[~train] = np.nan
    scale_model = ScaleModel.fit(sfeats, abs_err, model_sd, cfg.ml.scale, cfg.ml.random_state)
    sigma = scale_model.predict(sfeats, model_sd)
    timings["scale"] = time.perf_counter() - t

    out = trades.copy()
    out["pred_bps"] = mean
    out["model_sd"] = model_sd
    out["model_sd_ref"] = np.sqrt(var_ref)
    out["sigma"] = sigma
    out["offset_bps"] = offsets
    out["staleness"] = final.staleness
    out["issuer_staleness"] = final.issuer_staleness
    out["n_prior"] = final.n_prior
    out["rating_pred"] = final.rating
    out["size_cr"] = data.size_cr
    gated = pd.DataFrame(final.gated, columns=["row", "z"])
    if not gated.empty:
        gated["trade_id"] = out["trade_id"].to_numpy()[gated["row"].to_numpy()]
        gated["isin"] = out["isin"].to_numpy()[gated["row"].to_numpy()]
    out["gated"] = False
    out.loc[gated["row"].to_numpy() if not gated.empty else [], "gated"] = True
    timings["total"] = time.perf_counter() - t0
    return ModelFit(
        cfg=cfg,
        ablation=ablation,
        history=hist,
        structure=structure,
        data=data,
        trades=out,
        splits=splits,
        noise=noise,
        noise_pairs=pairs,
        estimate=est,
        market_mean=market_mean,
        prior=prior,
        scale=scale_model,
        run=final,
        bonds=market.bonds,
        universe=ingest.universe,
        timings=timings,
        gated=gated,
    )


def causal_ratings(data: ModelData) -> IntArray:
    """Rating in force at prediction time for every trade (actions dated before the day)."""
    book = RatingBook.start(data.structure, data.scale)
    out = np.empty(data.n, dtype=np.int64)
    rating_days = data.ratings["day"].to_numpy(dtype=np.int64)
    pos = 0
    days, starts = np.unique(data.day, return_index=True)
    bounds = [*starts.tolist(), data.n]
    for k, d in enumerate(days.tolist()):
        hi = int(np.searchsorted(rating_days, d, side="left"))
        if hi > pos:
            book.apply(data.ratings.iloc[pos:hi])
            pos = hi
        sl = slice(bounds[k], bounds[k + 1])
        out[sl] = book.rating[data.bond[sl]]
    return out
