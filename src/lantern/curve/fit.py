"""Daily risk-free curve fitting with diagnostics and parameter uncertainty.

Each day's government quotes are fitted in the yield domain. On most days only the four
betas are re-estimated by Gauss-Newton with an analytic Jacobian, the decay parameters held
at the previous day's values; this keeps the curve stable from day to day (the decay
parameters are weakly identified and otherwise jump around) and costs about a millisecond.
All six parameters are refitted by bounded nonlinear least squares every
``refit_taus_every`` days or whenever the betas-only fit is rejected (RMSE above
``refit_rmse_bps``, ill-conditioning, or negative forwards). Nelson-Siegel (one hump)
replaces Nelson-Siegel-Svensson when there are too few quotes, the two decay parameters are
closer than ``min_tau_gap`` (the extra hump is not identified) or the Jacobian is
ill-conditioned.

Uncertainty: with residual variance ``s^2 = max(SSR / (n - p), floor^2)`` the covariance of
the estimated parameters is ``C = s^2 (J^T J)^-1``. The zero-rate gradient
``g(t) = dr(t)/dtheta`` gives ``Cov(r(t1), r(t2)) = g(t1)^T C g(t2)``, which the valuation
layer propagates to prices by the delta method.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import least_squares

from lantern.core.config import CurveConfig
from lantern.core.errors import CurveError
from lantern.curve import nss

FloatArray = NDArray[np.float64]
log = logging.getLogger("lantern.curve")
_START_TAUS = ((0.7, 4.0), (1.5, 8.0), (3.0, 12.0), (1.0, 20.0))
_NS_MASK = (True, True, True, False, True, False)


@dataclass(frozen=True)
class CurveFit:
    """A fitted curve. ``params`` is ``[b0, b1, b2, b3, tau1, tau2]`` (``b3 = 0`` for NS).

    ``free_mask`` marks the parameters estimated on this day; ``cov`` is their covariance.
    """

    day: int
    params: FloatArray
    model: str
    cov: FloatArray
    rmse_bps: float
    max_abs_bps: float
    n_quotes: int
    condition: float
    free_mask: tuple[bool, ...]
    carried_forward: bool = False

    @property
    def betas(self) -> FloatArray:
        return np.asarray(self.params[:4])

    @property
    def taus(self) -> tuple[float, float]:
        return float(self.params[4]), float(self.params[5])

    def zero(self, t: FloatArray) -> FloatArray:
        return nss.zero_rates(self.betas, self.taus, t)

    def discount(self, t: FloatArray) -> FloatArray:
        return nss.discount(self.betas, self.taus, t)

    def gradient(self, t: FloatArray, step: float) -> FloatArray:
        """``dr(t)/dtheta`` for the estimated parameters, shape (len(t), n_free)."""
        t = np.asarray(t, dtype=np.float64)
        b1, b2, b3, tau1, tau2 = (float(x) for x in self.params[1:6])
        load = nss.loadings(t, tau1, tau2)
        up1, dn1 = nss.loadings(t, tau1 + step, tau2), nss.loadings(t, tau1 - step, tau2)
        up2, dn2 = nss.loadings(t, tau1, tau2 + step), nss.loadings(t, tau1, tau2 - step)
        cols = [
            load[:, 0],
            load[:, 1],
            load[:, 2],
            load[:, 3],
            (b1 * (up1[:, 1] - dn1[:, 1]) + b2 * (up1[:, 2] - dn1[:, 2])) / (2 * step),
            b3 * (up2[:, 3] - dn2[:, 3]) / (2 * step),
        ]
        return np.column_stack([c for c, f in zip(cols, self.free_mask, strict=True) if f])

    def zero_variance(self, t: FloatArray, step: float) -> FloatArray:
        g = self.gradient(t, step)
        return np.asarray(np.einsum("ij,jk,ik->i", g, self.cov, g))


def _expand(theta: FloatArray, model: str) -> FloatArray:
    if model == "NSS":
        return np.asarray(theta, dtype=np.float64)
    return np.array([theta[0], theta[1], theta[2], 0.0, theta[3], theta[3] + 1.0])


def _rates(params: FloatArray, tenors: FloatArray, cfg: CurveConfig) -> FloatArray:
    taus = (float(params[4]), float(params[5]))
    if cfg.quote_type == "zero":
        return nss.zero_rates(params[:4], taus, tenors)
    return nss.par_yields(params[:4], taus, tenors, cfg.quote_frequency)


def _rates_and_beta_jacobian(
    params: FloatArray, tenors: FloatArray, cfg: CurveConfig
) -> tuple[FloatArray, FloatArray]:
    taus = (float(params[4]), float(params[5]))
    if cfg.quote_type == "zero":
        return nss.zero_rates(params[:4], taus, tenors), nss.loadings(tenors, *taus)
    return nss.par_yields_and_jacobian(params[:4], taus, tenors, cfg.quote_frequency)


def _forward_ok(params: FloatArray, cfg: CurveConfig) -> bool:
    """Discount factors positive and non-increasing (forwards non-negative) out to the
    configured maximum tenor."""
    t = np.linspace(1e-3, cfg.max_tenor_check, 400)
    log_df = -nss.zero_rates(params[:4], (float(params[4]), float(params[5])), t) * t
    return bool(np.all(np.isfinite(log_df))) and bool(np.all(np.diff(log_df) <= 1e-12))


def _condition(jac: FloatArray) -> float:
    sv = np.linalg.svd(jac, compute_uv=False)
    return float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")


def _make_fit(
    day: int,
    params: FloatArray,
    model: str,
    jac: FloatArray,
    resid_bps: FloatArray,
    mask: tuple[bool, ...],
    cfg: CurveConfig,
) -> CurveFit:
    n, p = len(resid_bps), int(sum(mask))
    sigma2 = max(
        float(np.sum((resid_bps / 1e4) ** 2)) / max(n - p, 1), (cfg.noise_floor_bps / 1e4) ** 2
    )
    return CurveFit(
        day,
        params,
        model,
        sigma2 * np.linalg.pinv(jac.T @ jac),
        float(np.sqrt(np.mean(resid_bps**2))),
        float(np.max(np.abs(resid_bps))),
        n,
        _condition(jac),
        mask,
    )


def _betas_only(
    day: int, tenors: FloatArray, yields: FloatArray, cfg: CurveConfig, previous: CurveFit
) -> CurveFit | None:
    """Gauss-Newton on the betas with yesterday's decay parameters; None if rejected."""
    keep = [0, 1, 2] if previous.model == "NS" else [0, 1, 2, 3]
    params = previous.params.copy()
    for _ in range(cfg.max_gauss_newton):
        fitted, jac = _rates_and_beta_jacobian(params, tenors, cfg)
        step, *_ = np.linalg.lstsq(jac[:, keep], yields - fitted, rcond=None)
        params[keep] += step
        if np.max(np.abs(step)) < 1e-13:
            break
    fitted, jac = _rates_and_beta_jacobian(params, tenors, cfg)
    resid = (fitted - yields) * 1e4
    jac = jac[:, keep]
    if (
        float(np.sqrt(np.mean(resid**2))) > cfg.refit_rmse_bps
        or _condition(jac) > cfg.max_condition
        or not _forward_ok(params, cfg)
    ):
        return None
    mask = tuple(i in keep for i in range(6))
    return _make_fit(day, params, previous.model, jac, resid, mask, cfg)


def _initial(tenors: FloatArray, yields: FloatArray, model: str) -> FloatArray:
    best, best_err = np.empty(0), np.inf
    for tau1, tau2 in _START_TAUS:
        load = nss.loadings(tenors, tau1, tau2)
        design = load if model == "NSS" else load[:, :3]
        betas, *_ = np.linalg.lstsq(design, yields, rcond=None)
        err = float(np.sum((design @ betas - yields) ** 2))
        if err < best_err:
            best_err = err
            taus = [tau1, tau2] if model == "NSS" else [tau1]
            best = np.concatenate([betas, taus])
    return best


def _full(
    day: int,
    tenors: FloatArray,
    yields: FloatArray,
    cfg: CurveConfig,
    model: str,
    previous: CurveFit | None,
) -> tuple[CurveFit | None, str]:
    lo_t, hi_t = cfg.tau_bounds
    if model == "NSS":
        lower = np.array([-0.5, -1.0, -1.0, -1.0, lo_t, lo_t])
        upper = np.array([1.0, 1.0, 1.0, 1.0, hi_t, hi_t])
        start = (
            previous.params.copy()
            if previous is not None and previous.model == "NSS"
            else (_initial(tenors, yields, model))
        )
    else:
        lower = np.array([-0.5, -1.0, -1.0, lo_t])
        upper = np.array([1.0, 1.0, 1.0, hi_t])
        start = (
            previous.params[[0, 1, 2, 4]]
            if previous is not None
            else _initial(tenors, yields, model)
        )
    x0 = np.clip(start, lower + 1e-9, upper - 1e-9)
    res = least_squares(
        lambda th: _rates(_expand(th, model), tenors, cfg) - yields,
        x0,
        bounds=(lower, upper),
        method="trf",
        x_scale="jac",
        xtol=1e-12,
        ftol=1e-14,
        gtol=1e-14,
        max_nfev=400,
    )
    params = _expand(np.asarray(res.x, dtype=np.float64), model)
    jac = np.asarray(res.jac, dtype=np.float64)
    resid = (_rates(params, tenors, cfg) - yields) * 1e4
    rmse = float(np.sqrt(np.mean(resid**2)))
    if model == "NSS" and abs(params[4] - params[5]) < cfg.min_tau_gap:
        return None, "NSS decay parameters not separated"
    if _condition(jac) > cfg.max_condition:
        return None, f"{model} ill-conditioned"
    if not _forward_ok(params, cfg):
        return None, f"{model} implies negative forward rates"
    if rmse > cfg.max_rmse_bps:
        return None, f"{model} RMSE {rmse:.2f} bps above {cfg.max_rmse_bps}"
    mask = (True,) * 6 if model == "NSS" else _NS_MASK
    return _make_fit(day, params, model, jac, resid, mask, cfg), ""


def fit_curve(
    day: int,
    tenors: FloatArray,
    yields: FloatArray,
    cfg: CurveConfig,
    previous: CurveFit | None = None,
    refit_taus: bool = True,
) -> CurveFit:
    """Fit one day's quotes. Raises :class:`CurveError` if no acceptable fit exists.

    With a previous fit and ``refit_taus`` false, only the betas are re-estimated unless that
    fit is rejected, in which case all parameters are refitted.
    """
    tenors = np.asarray(tenors, dtype=np.float64)
    yields = np.asarray(yields, dtype=np.float64)
    order = np.argsort(tenors)
    tenors, yields = tenors[order], yields[order]
    n = len(tenors)
    if n < cfg.min_quotes_ns:
        raise CurveError(f"day {day}: {n} quotes, need at least {cfg.min_quotes_ns}")
    if (
        previous is not None
        and not refit_taus
        and (previous.model == "NS" or n >= cfg.min_quotes_nss)
    ):
        quick = _betas_only(day, tenors, yields, cfg, previous)
        if quick is not None:
            return quick
    failures: list[str] = []
    for model in ["NSS", "NS"] if n >= cfg.min_quotes_nss else ["NS"]:
        fit, why = _full(day, tenors, yields, cfg, model, previous)
        if fit is not None:
            return fit
        failures.append(why)
    raise CurveError(f"day {day}: no acceptable curve fit ({'; '.join(failures)})")


@dataclass(frozen=True)
class CurveHistory:
    """Curve fits by day with as-of lookup."""

    days: tuple[int, ...]
    fits: tuple[CurveFit, ...]

    def asof(self, day: int) -> CurveFit:
        """The latest fit dated on or before ``day``."""
        idx = int(np.searchsorted(np.asarray(self.days), day, side="right")) - 1
        if idx < 0:
            raise CurveError(f"no curve fitted on or before day {day}")
        return self.fits[idx]


def fit_history(curve_frame: pd.DataFrame, cfg: CurveConfig) -> CurveHistory:
    """Fit every day of a curve frame (columns day, tenor_years, yld; sorted by day)."""
    day_arr = curve_frame["day"].to_numpy(dtype=np.int64)
    tenor = curve_frame["tenor_years"].to_numpy(dtype=np.float64)
    yld = curve_frame["yld"].to_numpy(dtype=np.float64)
    unique, starts = np.unique(day_arr, return_index=True)
    bounds = [*starts.tolist(), len(day_arr)]
    days: list[int] = []
    fits: list[CurveFit] = []
    previous: CurveFit | None = None
    since_refit = 0
    for k, d in enumerate(unique.tolist()):
        sl = slice(bounds[k], bounds[k + 1])
        refit = previous is None or since_refit >= cfg.refit_taus_every
        try:
            fit = fit_curve(d, tenor[sl], yld[sl], cfg, previous, refit_taus=refit)
            since_refit = 0 if fit.free_mask[4] else since_refit + 1
        except CurveError as exc:
            if cfg.on_failure == "raise" or previous is None:
                raise
            log.warning("curve fit failed, carrying forward: %s", exc)
            fit = CurveFit(
                d,
                previous.params,
                previous.model,
                previous.cov,
                previous.rmse_bps,
                previous.max_abs_bps,
                previous.n_quotes,
                previous.condition,
                previous.free_mask,
                carried_forward=True,
            )
        days.append(d)
        fits.append(fit)
        previous = fit
    return CurveHistory(tuple(days), tuple(fits))
