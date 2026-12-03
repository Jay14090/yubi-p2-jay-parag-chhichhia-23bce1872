"""Nelson-Siegel-Svensson zero curve.

Continuously compounded zero rate at maturity ``t`` (years):

    r(t) = b0 + b1 L1(t/tau1) + b2 C(t/tau1) + b3 C(t/tau2)

with loadings ``L1(x) = (1 - e^-x) / x`` and ``C(x) = L1(x) - e^-x``. Nelson-Siegel is the
special case ``b3 = 0``. Discount factors are ``exp(-r(t) t)``.

Par yields used for government quotes are defined on an equally spaced grid: for tenor ``T``
and frequency ``f``, ``n = max(1, round(T f))`` payments at ``t_k = k T / n`` and

    par(T) = (1 - DF(T)) / sum_k (T / n) DF(t_k).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _l1(x: FloatArray) -> FloatArray:
    out = np.ones_like(x)
    small = x < 1e-8
    xs = x[~small]
    out[~small] = -np.expm1(-xs) / xs
    out[small] = 1.0 - x[small] / 2.0
    return out


def loadings(t: FloatArray, tau1: float, tau2: float) -> FloatArray:
    """Matrix ``[1, L1, C1, C2]`` of shape (len(t), 4)."""
    t = np.asarray(t, dtype=np.float64)
    x1, x2 = t / tau1, t / tau2
    l1, l2 = _l1(x1), _l1(x2)
    return np.column_stack([np.ones_like(t), l1, l1 - np.exp(-x1), l2 - np.exp(-x2)])


def zero_rates(betas: FloatArray, taus: tuple[float, float], t: FloatArray) -> FloatArray:
    return np.asarray(loadings(t, taus[0], taus[1]) @ np.asarray(betas, dtype=np.float64))


def discount(betas: FloatArray, taus: tuple[float, float], t: FloatArray) -> FloatArray:
    t = np.asarray(t, dtype=np.float64)
    return np.asarray(np.exp(-zero_rates(betas, taus, t) * t))


def par_grid(tenors: FloatArray, frequency: int) -> tuple[FloatArray, FloatArray, IntArray]:
    """Payment times, accrual weights and owning-tenor index for par-yield evaluation."""
    times: list[FloatArray] = []
    weights: list[FloatArray] = []
    owner: list[IntArray] = []
    for i, tenor in enumerate(np.asarray(tenors, dtype=np.float64)):
        n = max(1, round(tenor * frequency))
        times.append(tenor * np.arange(1, n + 1) / n)
        weights.append(np.full(n, tenor / n))
        owner.append(np.full(n, i, dtype=np.int64))
    return np.concatenate(times), np.concatenate(weights), np.concatenate(owner)


def par_yields(
    betas: FloatArray, taus: tuple[float, float], tenors: FloatArray, frequency: int
) -> FloatArray:
    tenors = np.asarray(tenors, dtype=np.float64)
    times, weights, owner = par_grid(tenors, frequency)
    annuity = np.bincount(
        owner, weights=weights * discount(betas, taus, times), minlength=len(tenors)
    )
    return np.asarray((1.0 - discount(betas, taus, tenors)) / annuity)


def par_yields_and_jacobian(
    betas: FloatArray, taus: tuple[float, float], tenors: FloatArray, frequency: int
) -> tuple[FloatArray, FloatArray]:
    """Par yields and their analytic Jacobian with respect to the four betas.

    With ``dDF(t)/db_j = -t L_j(t) DF(t)`` and annuity ``A = sum_k w_k DF(t_k)``:
    ``dpar/db_j = [T L_j(T) DF(T) + par * sum_k w_k t_k L_j(t_k) DF(t_k)] / A``.
    """
    tenors = np.asarray(tenors, dtype=np.float64)
    times, weights, owner = par_grid(tenors, frequency)
    load_k = loadings(times, *taus)
    df_k = np.exp(-(load_k @ betas) * times)
    load_t = loadings(tenors, *taus)
    df_t = np.exp(-(load_t @ betas) * tenors)
    n = len(tenors)
    annuity = np.bincount(owner, weights=weights * df_k, minlength=n)
    par = (1.0 - df_t) / annuity
    jac = np.empty((n, 4))
    for j in range(4):
        dsum = np.bincount(owner, weights=weights * times * load_k[:, j] * df_k, minlength=n)
        jac[:, j] = (tenors * load_t[:, j] * df_t + par * dsum) / annuity
    return np.asarray(par), jac
