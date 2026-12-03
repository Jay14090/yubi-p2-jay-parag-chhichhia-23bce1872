from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.isotonic import IsotonicRegression

from lantern.core.config import LanternConfig
from lantern.model.kalman import isotonic_increasing
from lantern.model.ml import PRIOR_FEATURES, ScaleModel, StructuralPrior, scale_features


def _features(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "rating": rng.integers(0, 12, n).astype(float),
            "tenor": rng.uniform(0.2, 15, n),
            "subordinated": (rng.random(n) < 0.2).astype(float),
            "secured": (rng.random(n) < 0.4).astype(float),
            "log_issue_size": rng.normal(5, 1, n),
            "coupon": rng.uniform(0.06, 0.12, n),
            "floating": (rng.random(n) < 0.1).astype(float),
            "amortizing": (rng.random(n) < 0.1).astype(float),
            "callable": (rng.random(n) < 0.1).astype(float),
            "sector": rng.integers(0, 5, n).astype(float),
        }
    )


@pytest.fixture(scope="module")
def prior(cfg: LanternConfig) -> StructuralPrior:
    x = _features(4000, 0)
    rng = np.random.default_rng(1)
    # Deliberately noisy and partly non-monotone target: the constraints must still hold.
    y = (
        8 * x["rating"]
        + 40 * x["subordinated"]
        - 15 * x["secured"]
        - 6 * x["log_issue_size"]
        + 10 * np.sin(x["rating"])
        + rng.normal(0, 25, len(x))
    )
    return StructuralPrior.fit(x, y.to_numpy(), cfg.ml.prior, cfg.ml.random_state)


@settings(max_examples=50, deadline=None)
@given(st.integers(0, 10_000), st.integers(0, 10), st.integers(1, 6))
def test_prior_is_monotone_in_rating(prior: StructuralPrior, seed: int, r: int, step: int) -> None:
    """INV-9 (ML half): with every other characteristic fixed, a worse rating never gives a
    lower structural prior."""
    x = _features(50, seed)
    lo, hi = x.copy(), x.copy()
    lo["rating"] = float(r)
    hi["rating"] = float(min(r + step, 17))
    assert np.all(prior.predict(hi) >= prior.predict(lo) - 1e-9)


def test_prior_respects_other_finance_constraints(prior: StructuralPrior) -> None:
    x = _features(300, 9)
    for col, sign in (("subordinated", 1), ("secured", -1)):
        a, b = x.copy(), x.copy()
        a[col], b[col] = 0.0, 1.0
        assert np.all(sign * (prior.predict(b) - prior.predict(a)) >= -1e-9)
    big = x.assign(log_issue_size=x["log_issue_size"] + 1.0)
    assert np.all(prior.predict(big) <= prior.predict(x) + 1e-9)


def test_prior_with_too_little_data_is_zero(cfg: LanternConfig) -> None:
    x = _features(10, 0)
    p = StructuralPrior.fit(x, np.ones(10), cfg.ml.prior, 0)
    assert p.model is None
    np.testing.assert_array_equal(p.predict(x), np.zeros(10))
    assert list(x.columns) == list(PRIOR_FEATURES)


def test_scale_model_floor_and_monotone_sd(cfg: LanternConfig) -> None:
    rng = np.random.default_rng(2)
    n = 3000
    sd = rng.uniform(5, 50, n)
    stale = rng.integers(0, 200, n).astype(float)
    feats = scale_features(
        sd,
        stale,
        stale,
        rng.integers(0, 50, n),
        rng.lognormal(1, 1, n),
        rng.integers(0, 12, n),
        rng.uniform(0.5, 10, n),
    )
    abs_err = np.abs(rng.normal(0, sd * (1 + stale / 200)))
    model = ScaleModel.fit(feats, abs_err, sd, cfg.ml.scale, 0)
    pred = model.predict(feats, sd)
    assert np.all(pred >= cfg.ml.scale.floor_ratio * sd - 1e-12)
    wider = scale_features(
        sd * 1.5,
        stale,
        stale,
        feats["log_n_prior"].to_numpy().astype(int),
        np.exp(feats["log_trade_size"].to_numpy()),
        feats["rating"].to_numpy().astype(int),
        feats["tenor"].to_numpy(),
    )
    wider["log_n_prior"] = feats["log_n_prior"]
    assert np.all(model.predict(wider, sd * 1.5) >= pred - 1e-9)


@settings(max_examples=100, deadline=None)
@given(
    st.lists(st.floats(-100, 100), min_size=1, max_size=8),
    st.lists(st.floats(0.01, 10), min_size=8, max_size=8),
)
def test_isotonic_matches_reference(values: list[float], weights: list[float]) -> None:
    y = np.array(values)
    w = np.array(weights[: len(values)])
    ours = isotonic_increasing(y, w)
    ref = IsotonicRegression().fit(np.arange(len(y)), y, sample_weight=w).predict(np.arange(len(y)))
    np.testing.assert_allclose(ours, ref, atol=1e-9)
    assert np.all(np.diff(ours) >= -1e-12)
