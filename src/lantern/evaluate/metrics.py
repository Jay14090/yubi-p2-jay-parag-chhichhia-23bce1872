"""Point, interval and distributional scoring rules.

All functions take arrays aligned by observation; spreads in bps.

* Coverage with a Wilson score interval for the binomial proportion.
* Interval (Winkler) score at level ``1 - a``: ``(u - l) + (2/a)(l - y)1[y < l]
  + (2/a)(y - u)1[y > u]``; lower is better, proper for the central interval.
* CRPS from a predictive quantile function on a grid ``tau_k = (k - 0.5) / K``:
  ``CRPS ~ (2/K) sum_k rho_tau(y - Q(tau_k))`` with the pinball loss ``rho``; exact as
  ``K -> inf`` and proper.
* PIT: predictive CDF at the outcome; uniform when the predictive distribution is calibrated.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

FloatArray = NDArray[np.float64]
Z95 = 1.959963984540054


@dataclass(frozen=True)
class Proportion:
    k: int
    n: int
    rate: float
    lo: float
    hi: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "covered": self.k,
            "n": self.n,
            "coverage": self.rate,
            "ci_lo": self.lo,
            "ci_hi": self.hi,
        }


def wilson(k: int, n: int, z: float = Z95) -> Proportion:
    """Proportion with a Wilson score interval (95% by default)."""
    if n == 0:
        return Proportion(0, 0, math.nan, math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return Proportion(k, n, p, max(0.0, centre - half), min(1.0, centre + half))


def coverage(y: FloatArray, lo: FloatArray, hi: FloatArray) -> Proportion:
    inside = (y >= lo) & (y <= hi)
    return wilson(int(inside.sum()), len(y))


def interval_score(y: FloatArray, lo: FloatArray, hi: FloatArray, level: float) -> FloatArray:
    a = 1.0 - level
    return np.asarray((hi - lo) + (2 / a) * np.maximum(lo - y, 0) + (2 / a) * np.maximum(y - hi, 0))


def crps_from_quantiles(
    y: FloatArray, quantile_fn: Callable[[float], FloatArray], n_grid: int = 99
) -> FloatArray:
    """CRPS per observation from ``quantile_fn(tau) -> (n,)`` predictive quantiles."""
    total = np.zeros(len(y))
    for k in range(n_grid):
        tau = (k + 0.5) / n_grid
        q = quantile_fn(tau)
        diff = y - q
        total += np.maximum(tau * diff, (tau - 1) * diff)
    return 2.0 * total / n_grid


def crps_gaussian(y: FloatArray, mean: FloatArray, sd: FloatArray) -> FloatArray:
    """Closed-form CRPS of N(mean, sd^2)."""
    z = (y - mean) / sd
    return np.asarray(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi)))


def point_errors(y: FloatArray, pred: FloatArray) -> dict[str, float]:
    e = np.asarray(y) - np.asarray(pred)
    if len(e) == 0:
        return {"n": 0, "mae": math.nan, "rmse": math.nan, "median_ae": math.nan, "bias": math.nan}
    return {
        "n": len(e),
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "median_ae": float(np.median(np.abs(e))),
        "bias": float(np.mean(e)),
    }


def pit_histogram(pit: FloatArray, bins: int = 10) -> list[float]:
    counts, _ = np.histogram(np.clip(pit, 0, 1), bins=bins, range=(0, 1))
    return [float(c) / max(len(pit), 1) for c in counts]
