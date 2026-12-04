"""Baseline valuers, all strictly causal (a prediction for day d uses trades before d).

1. ``last_trade``: the bond's last traded spread carried forward (matrix value if it has
   never traded), with a fixed band.
2. ``matrix``: median spread of trades in the same rating bucket and tenor bucket over the
   previous ``window`` trading days, falling back to the rating bucket and then all trades,
   with a fixed band.
3. ``gbm_gaussian``: gradient boosting on bond characteristics plus the two values above,
   trained on the training block, with Gaussian intervals from the residual standard
   deviation on the calibration block (out of sample; no conformal step).

A fixed band's half-width at each level is the conformal quantile of absolute errors on the
calibration block: the most generous reading of "a naive fixed band".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor

from lantern.calibration.conformal import conformal_quantile
from lantern.model.ml import PRIOR_FEATURES, prior_features
from lantern.model.pipeline import ModelFit

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
MATRIX_WINDOW_DAYS = 20
TENOR_EDGES = (1.0, 3.0, 6.0, 12.0)


def last_trade_spread(bond: IntArray, day: IntArray, y: FloatArray) -> FloatArray:
    """Spread of the bond's last trade on an earlier day (NaN if none)."""
    out = np.full(len(bond), np.nan)
    last_value: dict[int, float] = {}
    days, starts = np.unique(day, return_index=True)
    bounds = [*starts.tolist(), len(day)]
    for k in range(len(days)):
        sl = slice(bounds[k], bounds[k + 1])
        b = bond[sl]
        out[sl] = [last_value.get(int(x), np.nan) for x in b]
        for x, v in zip(b.tolist(), y[sl].tolist(), strict=True):
            if np.isfinite(v):
                last_value[x] = v
    return out


def matrix_spread(
    bucket: IntArray,
    tenor: FloatArray,
    day: IntArray,
    y: FloatArray,
    window: int = MATRIX_WINDOW_DAYS,
) -> FloatArray:
    """Median spread by (rating bucket, tenor bucket) over the previous ``window`` days."""
    tb = np.searchsorted(np.asarray(TENOR_EDGES), tenor).astype(np.int64)
    cell = bucket * (len(TENOR_EDGES) + 1) + tb
    out = np.full(len(day), np.nan)
    days, starts = np.unique(day, return_index=True)
    bounds = [*starts.tolist(), len(day)]
    finite = np.isfinite(y)
    for k in range(len(days)):
        lo = bounds[max(0, k - window)]
        hi = bounds[k]
        if hi == lo:
            continue
        sl = slice(bounds[k], bounds[k + 1])
        hist = slice(lo, hi)
        ok = finite[hist]
        hc, hb, hy = cell[hist][ok], bucket[hist][ok], y[hist][ok]
        if len(hy) == 0:
            continue
        frame = pd.DataFrame({"c": hc, "b": hb, "y": hy})
        by_cell = frame.groupby("c")["y"].median()
        by_bucket = frame.groupby("b")["y"].median()
        overall = float(np.median(hy))
        c_today, b_today = cell[sl], bucket[sl]
        value = by_cell.reindex(c_today).to_numpy()
        fallback = by_bucket.reindex(b_today).to_numpy()
        value = np.where(np.isfinite(value), value, fallback)
        out[sl] = np.where(np.isfinite(value), value, overall)
    return out


def fixed_band(abs_err_calib: FloatArray, levels: tuple[float, ...]) -> FloatArray:
    """Half-widths per level from calibration-block absolute errors."""
    e = abs_err_calib[np.isfinite(abs_err_calib)]
    return np.maximum.accumulate(np.array([conformal_quantile(e, lv) for lv in levels]))


def baseline_predictions(fit: ModelFit) -> dict[str, FloatArray]:
    """Point predictions of every baseline for every modelled trade."""
    t = fit.trades
    bond = t["bond"].to_numpy(dtype=np.int64)
    day = t["day"].to_numpy(dtype=np.int64)
    y = t["z_bps"].to_numpy(dtype=np.float64)
    st = fit.structure
    bucket = st.bucket_of_rating[t["rating_pred"].to_numpy(dtype=np.int64)]
    tenor = (st.bond_maturity[bond] - day) / 365.25
    matrix = matrix_spread(bucket, tenor, day, y)
    last = last_trade_spread(bond, day, y)
    carried = np.where(np.isfinite(last), last, matrix)
    return {"last_trade": carried, "matrix": matrix, "last_raw": last}


def gbm_baseline(
    fit: ModelFit,
    preds: dict[str, FloatArray],
    train: NDArray[np.bool_],
    calib: NDArray[np.bool_],
    levels: tuple[float, ...],
) -> tuple[FloatArray, FloatArray]:
    """(prediction, (n, L) half-widths) of the gradient-boosting Gaussian baseline.

    The residual spread is measured on the calibration block: in-sample residuals of a
    boosted model are optimistic and would make the baseline's intervals too narrow."""
    t = fit.trades
    feats = prior_features(
        fit.bonds,
        t["bond"].to_numpy(dtype=np.int64),
        t["day"].to_numpy(dtype=np.int64),
        t["rating_pred"].to_numpy(dtype=np.int64),
        fit.structure.sector_names,
    )
    feats["last_spread"] = preds["last_raw"]
    feats["matrix_spread"] = preds["matrix"]
    feats["log_staleness"] = np.log1p(np.minimum(t["staleness"].to_numpy(), 3650.0))
    cols = [*PRIOR_FEATURES, "last_spread", "matrix_spread", "log_staleness"]
    y = t["z_bps"].to_numpy(dtype=np.float64)
    ok = train & np.isfinite(y)
    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        categorical_features=[c == "sector" for c in cols],
        random_state=fit.cfg.ml.random_state,
        early_stopping=False,
    )
    model.fit(feats.loc[ok, cols], y[ok])
    pred = np.asarray(model.predict(feats[cols]), dtype=np.float64)
    held = calib & np.isfinite(y)
    sd = float(np.std(y[held] - pred[held])) if held.any() else float(np.std(y[ok] - pred[ok]))
    half = np.array([norm.ppf(0.5 + lv / 2) * sd for lv in levels])
    return pred, np.tile(half, (len(pred), 1))
