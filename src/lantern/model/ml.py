"""Machine-learning layer: monotone gradient boosting on bond characteristics.

Two models, both scikit-learn ``HistGradientBoostingRegressor`` with monotone constraints
taken from configuration (finance priors, not learned):

* :class:`StructuralPrior` learns a bond's residual over its systematic factors
  (``y - h'x``: what the market, sector and issuer factors do not explain) from static
  characteristics. Its prediction is the prior mean of the bond effect in the filter, so a
  bond that has never traded starts from what similar bonds trade at, and a new
  subordinated issue does not drag its issuer's factor wide. Increasing in rating (INV-9),
  subordination and decreasing in security and issue size.
* :class:`ScaleModel` learns the expected absolute prediction error from the model's own
  standard deviation and information features. It only normalises conformal scores, so it
  affects interval shape across bonds; the conformal layer sets the overall width.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor

from lantern.core.config import BoosterConfig, ScaleBoosterConfig

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
DAYS_PER_YEAR = 365.25
PRIOR_FEATURES = (
    "rating",
    "tenor",
    "subordinated",
    "secured",
    "log_issue_size",
    "coupon",
    "floating",
    "amortizing",
    "callable",
    "sector",
)
SCALE_FEATURES = (
    "log_model_sd",
    "log_staleness",
    "log_issuer_staleness",
    "log_n_prior",
    "log_trade_size",
    "rating",
    "tenor",
)


def prior_features(
    bonds: pd.DataFrame, bond: IntArray, day: IntArray, rating: IntArray, sectors: tuple[str, ...]
) -> pd.DataFrame:
    """Static characteristics per (bond, day); ``rating`` is the rating in force that day."""
    b = np.asarray(bond, dtype=np.int64)
    sector_code = {s: i for i, s in enumerate(sectors)}
    return pd.DataFrame(
        {
            "rating": np.asarray(rating, dtype=np.float64),
            "tenor": (bonds["maturity_day"].to_numpy()[b] - np.asarray(day)) / DAYS_PER_YEAR,
            "subordinated": (bonds["seniority"].to_numpy()[b] == "subordinated").astype(float),
            "secured": bonds["secured"].to_numpy()[b].astype(float),
            "log_issue_size": np.log(np.maximum(bonds["issue_size_cr"].to_numpy()[b], 1e-3)),
            "coupon": bonds["coupon_rate"].to_numpy()[b].astype(float),
            "floating": (bonds["coupon_type"].to_numpy()[b] != "fixed").astype(float),
            "amortizing": np.array(
                [len(a) > 0 for a in bonds["amortization"].to_numpy()[b]], dtype=float
            ),
            "callable": bonds["callable"].to_numpy()[b].astype(float),
            "sector": np.array(
                [sector_code.get(s, -1) for s in bonds["sector"].to_numpy()[b]], dtype=float
            ),
        }
    )


def winsorize(values: FloatArray, q: float) -> FloatArray:
    """Clip to the ``[q, 1 - q]`` sample quantiles (no-op for ``q = 0``)."""
    if q <= 0 or len(values) == 0:
        return values
    lo, hi = np.quantile(values, [q, 1 - q])
    return np.clip(values, lo, hi)


def _booster(
    cfg: BoosterConfig, columns: list[str], random_state: int, categorical: tuple[str, ...] = ()
) -> HistGradientBoostingRegressor:
    unknown = set(cfg.monotone) - set(columns)
    if unknown:
        raise ValueError(f"monotone constraints on unknown features: {sorted(unknown)}")
    return HistGradientBoostingRegressor(
        loss=cfg.loss,
        learning_rate=cfg.learning_rate,
        max_iter=cfg.max_iter,
        max_leaf_nodes=cfg.max_leaf_nodes,
        min_samples_leaf=cfg.min_samples_leaf,
        l2_regularization=cfg.l2_regularization,
        early_stopping=False,
        monotonic_cst=[cfg.monotone.get(c, 0) for c in columns],
        categorical_features=[c in categorical for c in columns],
        random_state=random_state,
    )


@dataclass
class StructuralPrior:
    model: HistGradientBoostingRegressor | None
    n_train: int

    @classmethod
    def fit(
        cls, features: pd.DataFrame, residual: FloatArray, cfg: BoosterConfig, random_state: int
    ) -> StructuralPrior:
        ok = np.isfinite(residual)
        if ok.sum() < 2 * cfg.min_samples_leaf:
            return cls(None, int(ok.sum()))
        cols = list(PRIOR_FEATURES)
        model = _booster(cfg, cols, random_state, categorical=("sector",))
        model.fit(features.loc[ok, cols], winsorize(residual[ok], cfg.winsorize))
        return cls(model, int(ok.sum()))

    def predict(self, features: pd.DataFrame) -> FloatArray:
        if self.model is None or features.empty:
            return np.zeros(len(features))
        return np.asarray(self.model.predict(features[list(PRIOR_FEATURES)]), dtype=np.float64)


def scale_features(
    model_sd: FloatArray,
    staleness: FloatArray,
    issuer_staleness: FloatArray,
    n_prior: IntArray,
    trade_size: FloatArray,
    rating: IntArray,
    tenor: FloatArray,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "log_model_sd": np.log(np.maximum(model_sd, 1e-6)),
            "log_staleness": np.log1p(np.minimum(staleness, 3650.0)),
            "log_issuer_staleness": np.log1p(np.minimum(issuer_staleness, 3650.0)),
            "log_n_prior": np.log1p(n_prior.astype(float)),
            "log_trade_size": np.log(np.maximum(trade_size, 1e-3)),
            "rating": rating.astype(float),
            "tenor": tenor,
        }
    )


@dataclass
class ScaleModel:
    """Expected absolute error, floored at ``floor_ratio`` times the model sd."""

    model: HistGradientBoostingRegressor | None
    floor_ratio: float
    ratio: float

    @classmethod
    def fit(
        cls,
        features: pd.DataFrame,
        abs_error: FloatArray,
        model_sd: FloatArray,
        cfg: ScaleBoosterConfig,
        random_state: int,
    ) -> ScaleModel:
        ok = np.isfinite(abs_error) & np.isfinite(model_sd)
        ratio = float(np.mean(abs_error[ok]) / np.mean(model_sd[ok])) if ok.any() else 1.0
        if ok.sum() < 2 * cfg.min_samples_leaf:
            return cls(None, cfg.floor_ratio, ratio)
        cols = list(SCALE_FEATURES)
        model = _booster(cfg, cols, random_state)
        model.fit(features.loc[ok, cols], winsorize(abs_error[ok], cfg.winsorize))
        return cls(model, cfg.floor_ratio, ratio)

    def predict(self, features: pd.DataFrame, model_sd: FloatArray) -> FloatArray:
        if self.model is None:
            raw = self.ratio * model_sd
        else:
            raw = np.asarray(self.model.predict(features[list(SCALE_FEATURES)]))
        return np.maximum(raw, self.floor_ratio * model_sd)
