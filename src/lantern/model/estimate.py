"""Maximum-likelihood estimation of the filter's variance hyperparameters.

The Gaussian prediction-error decomposition of the filter gives the exact log-likelihood of
the training trades for a given set of process-noise and prior variances. It is maximised
over the configured subset (log scale, box bounds) with L-BFGS-B and a numerical gradient,
for a bounded number of iterations: each evaluation is a full filter pass, so the iteration
cap is what keeps the whole run inside its time budget. Only days up to ``train_end`` are
filtered, so validation and test trades never influence the hyperparameters.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from lantern.core.config import HyperValues, StateSpaceConfig
from lantern.model.kalman import NoiseCurve
from lantern.model.runner import ModelData, run_filter

FloatArray = NDArray[np.float64]
log = logging.getLogger("lantern.model")


@dataclass(frozen=True)
class Estimate:
    hyper: HyperValues
    loglik_per_obs: float
    start_loglik_per_obs: float
    n_eval: int
    iterations: int
    seconds: float
    message: str


def estimate_hyper(
    data: ModelData,
    cfg: StateSpaceConfig,
    noise: NoiseCurve,
    market_mean: FloatArray,
    train_end: int,
    start: HyperValues | None = None,
) -> Estimate:
    base = start or cfg.hyper_init
    names = list(cfg.estimate)
    if not names or cfg.mle_max_iter == 0:
        return Estimate(base, float("nan"), float("nan"), 0, 0, 0.0, "estimation disabled")
    first = int(data.day[0])
    burn = first + int(np.ceil(cfg.init_days * 7 / 5))
    window_lo = max(burn, train_end - int(np.ceil(cfg.mle_window_days * 7 / 5)))
    lo = np.log([cfg.hyper_bounds[n][0] for n in names])
    hi = np.log([cfg.hyper_bounds[n][1] for n in names])
    x0 = np.clip(np.log([getattr(base, n) for n in names]), lo, hi)
    n_eval = 0

    def hyper_of(theta: FloatArray) -> HyperValues:
        return base.model_copy(update=dict(zip(names, np.exp(theta).tolist(), strict=True)))

    def objective(theta: FloatArray) -> float:
        nonlocal n_eval
        n_eval += 1
        run = run_filter(
            data,
            hyper_of(theta),
            noise,
            cfg.robust,
            market_mean,
            loglik_days=(window_lo, train_end),
            until_day=train_end,
            psd_check_every=10 * cfg.psd_check_every,
            vol_scaling=cfg.market_vol_scaling,
            covariance=cfg.covariance_kind(len(data.structure.issuer_ids)),
        )
        return -run.loglik / max(run.n_loglik, 1)

    t0 = time.perf_counter()
    f0 = objective(x0)
    res = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=list(zip(lo, hi, strict=True)),
        options={"maxiter": cfg.mle_max_iter, "eps": 1e-3},
    )
    fitted = hyper_of(np.asarray(res.x))
    log.info(
        "hyperparameters estimated in %d evaluations: %s",
        n_eval,
        {n: round(getattr(fitted, n), 4) for n in names},
    )
    return Estimate(
        fitted,
        -float(res.fun),
        -f0,
        n_eval,
        int(res.nit),
        time.perf_counter() - t0,
        str(res.message),
    )
