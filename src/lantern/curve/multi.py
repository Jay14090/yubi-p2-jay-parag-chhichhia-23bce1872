"""Evaluate many fitted curves at once: one parameter vector per point."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from lantern.curve.fit import CurveHistory

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _l1(x: FloatArray) -> FloatArray:
    out = np.empty_like(x)
    small = x < 1e-8
    out[~small] = -np.expm1(-x[~small]) / x[~small]
    out[small] = 1.0 - x[small] / 2.0
    return out


def zero_rates_multi(params: FloatArray, t: FloatArray) -> FloatArray:
    """Zero rates for rows of ``[b0, b1, b2, b3, tau1, tau2]`` at matching times ``t``."""
    t = np.asarray(t, dtype=np.float64)
    x1, x2 = t / params[:, 4], t / params[:, 5]
    l1, l2 = _l1(x1), _l1(x2)
    return np.asarray(
        params[:, 0]
        + params[:, 1] * l1
        + params[:, 2] * (l1 - np.exp(-x1))
        + params[:, 3] * (l2 - np.exp(-x2))
    )


def params_asof(history: CurveHistory, days: IntArray) -> FloatArray:
    """Parameter rows of the latest curve on or before each day."""
    table = np.array([f.params for f in history.fits])
    pos = np.searchsorted(np.asarray(history.days), np.asarray(days), side="right") - 1
    if (pos < 0).any():
        raise ValueError("a requested day precedes the first fitted curve")
    return np.asarray(table[pos])
