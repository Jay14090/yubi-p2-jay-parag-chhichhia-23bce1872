"""Estimate the size-dependent observation noise curve from same-day repeat trades.

Two trades ``k, l`` in the same bond on the same day observe (to first order) the same latent
spread, so ``y_k - y_l ~ N(0, s2(q_k) + s2(q_l))`` with ``s2(q) = a + c / q^beta``. Consecutive
same-day pairs are fitted by Gaussian maximum likelihood in two passes: pairs more than
``trim_z`` standard deviations out under the first fit (bad prints, outliers) are dropped
before the second, so they cannot inflate the curve. (A Student-t likelihood was tried
first; on Gaussian data its variance-matched estimate was biased upward by about 37%,
see the audit log.) This needs no state-space pass, which keeps the
filter likelihood free of the noise parameters and cheap to maximise.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from lantern.core.config import NoiseConfig
from lantern.model.kalman import NoiseCurve

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
log = logging.getLogger("lantern.model")
TRIM_Z = 4.0


def same_day_pairs(
    bond: IntArray, day: IntArray, y: FloatArray, size_cr: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Differences and sizes of consecutive trades in the same bond on the same day.

    Inputs must be sorted by time within each (bond, day) group's original order."""
    order = np.lexsort((np.arange(len(bond)), day, bond))
    b, d, yy, q = bond[order], day[order], y[order], size_cr[order]
    same = (b[1:] == b[:-1]) & (d[1:] == d[:-1])
    return yy[1:][same] - yy[:-1][same], q[1:][same], q[:-1][same]


def fit_noise_curve(
    diff: FloatArray, q1: FloatArray, q2: FloatArray, cfg: NoiseConfig
) -> tuple[NoiseCurve, int]:
    """Maximum-likelihood noise curve; falls back to the configured start if pairs are few."""
    n = len(diff)
    if n < cfg.min_pairs:
        log.info("only %d same-day pairs; noise curve kept at configured start", n)
        return NoiseCurve(*cfg.init), n
    (lo_a, hi_a), (lo_c, hi_c), (lo_b, hi_b) = cfg.bounds

    def unpack(theta: FloatArray) -> tuple[float, float, float]:
        return float(np.exp(theta[0])), float(np.expm1(theta[1])), float(theta[2])

    def nll(theta: FloatArray, d: FloatArray, a1: FloatArray, a2: FloatArray) -> float:
        a, c, beta = unpack(theta)
        var = 2 * a + c * (a1**-beta + a2**-beta)
        return 0.5 * float(np.sum(np.log(var) + d**2 / var))

    a0, c0, b0 = cfg.init
    x0 = np.array([np.log(a0), np.log1p(c0), b0])
    bounds = [(np.log(lo_a), np.log(hi_a)), (np.log1p(lo_c), np.log1p(hi_c)), (lo_b, hi_b)]
    s1, s2 = np.maximum(q1, 1e-6), np.maximum(q2, 1e-6)
    keep = np.ones(n, dtype=bool)
    res = minimize(nll, x0, args=(diff, s1, s2), method="L-BFGS-B", bounds=bounds)
    a, c, beta = unpack(np.asarray(res.x))
    keep = np.abs(diff) <= TRIM_Z * np.sqrt(2 * a + c * (s1**-beta + s2**-beta))
    res = minimize(
        nll, res.x, args=(diff[keep], s1[keep], s2[keep]), method="L-BFGS-B", bounds=bounds
    )
    return NoiseCurve(*unpack(np.asarray(res.x))), int(keep.sum())
