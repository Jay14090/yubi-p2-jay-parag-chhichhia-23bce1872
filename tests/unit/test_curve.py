from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lantern.core.config import LanternConfig
from lantern.core.errors import CurveError
from lantern.curve import nss
from lantern.curve.fit import fit_curve, fit_history

TENORS = np.array([0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 20, 30], dtype=float)
TRUE = np.array([0.071, -0.013, 0.010, 0.006])
TAUS = (1.8, 9.0)


def quotes(
    betas: np.ndarray = TRUE,
    taus: tuple[float, float] = TAUS,
    noise_bps: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return nss.par_yields(betas, taus, TENORS, 2) + rng.normal(0, noise_bps / 1e4, len(TENORS))


def test_par_jacobian_matches_finite_differences() -> None:
    _, jac = nss.par_yields_and_jacobian(TRUE, TAUS, TENORS, 2)
    h = 1e-7
    for j in range(4):
        up, dn = TRUE.copy(), TRUE.copy()
        up[j] += h
        dn[j] -= h
        numeric = (nss.par_yields(up, TAUS, TENORS, 2) - nss.par_yields(dn, TAUS, TENORS, 2)) / (
            2 * h
        )
        np.testing.assert_allclose(jac[:, j], numeric, rtol=1e-6, atol=1e-9)


def test_exact_quotes_are_repriced(cfg: LanternConfig) -> None:
    fit = fit_curve(0, TENORS, quotes(), cfg.curve)
    assert fit.model == "NSS"
    assert fit.rmse_bps < 1e-3
    t = np.array([1.0, 5.0, 10.0, 25.0])
    np.testing.assert_allclose(fit.zero(t), nss.zero_rates(TRUE, TAUS, t), atol=2e-6)


def test_noisy_fit_has_noise_sized_residuals_and_honest_uncertainty(cfg: LanternConfig) -> None:
    errors, sds = [], []
    t = np.array([2.0, 5.0, 10.0])
    for seed in range(40):
        fit = fit_curve(0, TENORS, quotes(noise_bps=1.0, seed=seed), cfg.curve)
        assert fit.rmse_bps < 2.5
        errors.append((fit.zero(t) - nss.zero_rates(TRUE, TAUS, t)) * 1e4)
        sds.append(np.sqrt(fit.zero_variance(t, cfg.curve.gradient_step)) * 1e4)
    ratio = np.std(np.array(errors), axis=0) / np.mean(np.array(sds), axis=0)
    assert np.all((ratio > 0.4) & (ratio < 2.5))


@settings(max_examples=60, deadline=None)
@given(
    st.floats(0.03, 0.12), st.floats(-0.04, 0.03), st.floats(-0.03, 0.03), st.floats(-0.02, 0.02)
)
def test_discount_factors_positive_and_non_increasing(
    cfg: LanternConfig, b0: float, b1: float, b2: float, b3: float
) -> None:
    """Curve invariant: any accepted fit has DF in (0, 1] and non-increasing in maturity."""
    betas = np.array([b0, b1, b2, b3])
    t = np.linspace(0.01, 50, 500)
    if np.any(np.diff(-nss.zero_rates(betas, TAUS, t) * t) > 0):
        return
    try:
        fit = fit_curve(0, TENORS, quotes(betas), cfg.curve)
    except CurveError:
        return
    df = fit.discount(t)
    assert np.all(df > 0)
    assert np.all(np.diff(df) <= 1e-12)


def test_ns_fallback_with_few_quotes(cfg: LanternConfig) -> None:
    sub = np.array([0, 3, 6, 10, 14])
    fit = fit_curve(0, TENORS[sub], quotes()[sub], cfg.curve)
    assert fit.model == "NS"
    assert fit.params[3] == 0.0
    assert fit.cov.shape == (4, 4)


def test_too_few_quotes_raise(cfg: LanternConfig) -> None:
    with pytest.raises(CurveError, match="need at least"):
        fit_curve(0, TENORS[:3], quotes()[:3], cfg.curve)


def test_garbage_quotes_raise(cfg: LanternConfig) -> None:
    rng = np.random.default_rng(1)
    with pytest.raises(CurveError, match="no acceptable"):
        fit_curve(0, TENORS, rng.uniform(0.0, 0.3, len(TENORS)), cfg.curve)


def _frame(days: int, bad_day: int | None = None) -> pd.DataFrame:
    rows = []
    for d in range(days):
        y = quotes(TRUE + np.array([0.0001 * np.sin(d / 5), 0, 0, 0]), noise_bps=0.5, seed=d)
        if d == bad_day:
            y = y[:3]
        for k, v in zip(TENORS[: len(y)], y, strict=False):
            rows.append({"day": d, "tenor_years": k, "yld": v})
    return pd.DataFrame(rows)


def test_history_warm_start_is_stable_and_asof(cfg: LanternConfig) -> None:
    hist = fit_history(_frame(30), cfg.curve)
    t = np.array([1.0, 5.0, 10.0])
    zeros = np.array([f.zero(t) for f in hist.fits]) * 1e4
    assert np.median(np.abs(np.diff(zeros, axis=0))) < 1.0  # bps; quote noise is 0.5 bps
    taus = np.array([f.taus for f in hist.fits])
    assert len(np.unique(taus[:, 0])) <= 3  # decay parameters refitted only periodically
    assert hist.asof(10).day == 10
    assert hist.asof(1000).day == 29
    with pytest.raises(CurveError):
        hist.asof(-1)


def test_failed_day_is_carried_forward_or_raises(cfg: LanternConfig) -> None:
    hist = fit_history(_frame(10, bad_day=5), cfg.curve)
    assert hist.fits[5].carried_forward
    np.testing.assert_array_equal(hist.fits[5].params, hist.fits[4].params)
    strict = cfg.curve.model_copy(update={"on_failure": "raise"})
    with pytest.raises(CurveError):
        fit_history(_frame(10, bad_day=5), strict)


def test_gradient_matches_finite_differences(cfg: LanternConfig) -> None:
    fit = fit_curve(0, TENORS, quotes(noise_bps=0.5), cfg.curve)
    t = np.array([0.5, 3.0, 12.0])
    g = fit.gradient(t, 1e-6)
    h = 1e-6
    for j in range(6):
        up, dn = fit.params.copy(), fit.params.copy()
        up[j] += h
        dn[j] -= h
        numeric = (
            nss.zero_rates(up[:4], (up[4], up[5]), t) - nss.zero_rates(dn[:4], (dn[4], dn[5]), t)
        ) / (2 * h)
        np.testing.assert_allclose(g[:, j], numeric, rtol=1e-4, atol=1e-8)
