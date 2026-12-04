from __future__ import annotations

import math

import numpy as np
import pytest

from lantern.core.config import LanternConfig
from lantern.core.errors import CovarianceError
from lantern.model.kalman import NoiseCurve, ObservationBatch, SpreadFilter, market_vol_scale
from lantern.model.noise import fit_noise_curve, same_day_pairs
from tests.strategies import tiny_structure


def _filter(cfg: LanternConfig, n_issuers: int = 1, **hyper: float) -> SpreadFilter:
    st, _ = tiny_structure(cfg, n_issuers=n_issuers)
    h = cfg.state_space.hyper_init.model_copy(update=hyper)
    return SpreadFilter(
        st, h, NoiseCurve(0.5, 0.0, 0.0), cfg.state_space.robust, np.zeros(st.n_market)
    )


def _obs(flt: SpreadFilter, bonds: list[int], ys: list[float], day: int = 0) -> ObservationBatch:
    st = flt.structure
    b = np.array(bonds)
    idx, w = st.loadings(b, day, st.bond_rating0[b])
    return ObservationBatch(b, np.array(ys, float), np.ones(len(b)), np.zeros(len(b)), idx, w)


def test_hand_worked_single_update(cfg: LanternConfig) -> None:
    """Hand-worked example. States (market m, sector s, issuer i) start at 0 with variances
        (2, 1, 1); the bond effect has variance 0.5 and noise R = 0.5. One trade y = 5 (z = 2.2,
    inside the Huber threshold) gives

            S = 2 + 1 + 1 + 0.5 + 0.5 = 5,  nu = 5
            m = 2/5 * 5 = 2,  s = i = 1/5 * 5 = 1,  b = 0.5/5 * 5 = 0.5
            Var(m) = 2 - 2*2/5 = 1.2,  Cov(m, i) = 0 - 2*1/5 = -0.4,  Var(b) = 0.5 - 0.25/5 = 0.45
            loglik = -(log 5 + 25/5 + log 2 pi) / 2
    """
    flt = _filter(cfg, p0_market=2.0, p0_sector=1.0, p0_issuer=1.0, p0_bond=0.5)
    batch = _obs(flt, [0], [5.0])
    res = flt.update(batch)
    st = flt.structure
    m, s, i = int(batch.idx[0, 0]), st.sector_offset, st.issuer_offset
    assert flt.x[m] == pytest.approx(2.0)
    assert flt.x[s] == pytest.approx(1.0)
    assert flt.x[i] == pytest.approx(1.0)
    assert flt.b[0] == pytest.approx(0.5)
    assert flt.P[m, m] == pytest.approx(1.2)
    assert flt.P[m, i] == pytest.approx(-0.4)
    assert flt.v[0] == pytest.approx(0.45)
    assert res.loglik == pytest.approx(-0.5 * (math.log(5) + 5 + math.log(2 * math.pi)))


def test_two_bond_batch_matches_textbook_kalman(cfg: LanternConfig) -> None:
    """The batched update equals the dense textbook Kalman update on the augmented state
    (factors plus bond effects) when bond effects start uncorrelated with the factors."""
    flt = _filter(cfg, n_issuers=2, p0_market=3.0, p0_sector=2.0, p0_issuer=1.5, p0_bond=0.7)
    st = flt.structure
    rng = np.random.default_rng(0)
    a = rng.normal(size=(st.dim, st.dim))
    flt.P = a @ a.T / st.dim + np.eye(st.dim)
    flt.x = rng.normal(size=st.dim)
    batch = _obs(flt, [0, 2], [3.0, -1.0])
    d, nb = st.dim, st.n_bonds
    X = np.concatenate([flt.x, flt.b])
    P = np.zeros((d + nb, d + nb))
    P[:d, :d] = flt.P
    P[d:, d:] = np.diag(flt.v)
    H = np.zeros((2, d + nb))
    for row in range(2):
        for c in range(4):
            H[row, batch.idx[row, c]] += batch.w[row, c]
        H[row, d + batch.bond[row]] = 1.0
    R = np.diag([0.5, 0.5])
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    X_post = X + K @ (batch.y - H @ X)
    P_post = (np.eye(d + nb) - K @ H) @ P
    flt.update(batch)
    np.testing.assert_allclose(flt.x, X_post[:d], atol=1e-10)
    np.testing.assert_allclose(flt.b, X_post[d:], atol=1e-10)
    np.testing.assert_allclose(flt.P, P_post[:d, :d], atol=1e-10)
    np.testing.assert_allclose(flt.v, np.diag(P_post)[d:], atol=1e-10)


def test_same_day_trades_are_precision_weighted(cfg: LanternConfig) -> None:
    flt_a = _filter(cfg)
    flt_b = _filter(cfg)
    flt_a.update(_obs(flt_a, [0, 0], [10.0, 20.0]))
    st = flt_b.structure
    idx, w = st.loadings(np.array([0]), 0, st.bond_rating0[[0]])
    flt_b.noise = NoiseCurve(0.25, 0.0, 0.0)
    flt_b.update(ObservationBatch(np.array([0]), np.array([15.0]), np.ones(1), np.zeros(1), idx, w))
    np.testing.assert_allclose(flt_a.x, flt_b.x, atol=1e-12)


def test_advance_and_rating_shock_inflate_variance(cfg: LanternConfig) -> None:
    flt = _filter(cfg, q_market=2.0, q_issuer=3.0, q_bond=0.1, rating_shock=50.0)
    before, v0 = np.diag(flt.P).copy(), flt.v.copy()
    flt.advance(3)
    st = flt.structure
    assert flt.P[0, 0] == pytest.approx(before[0] + 6.0)
    assert flt.P[st.issuer_offset, st.issuer_offset] == pytest.approx(
        before[st.issuer_offset] + 9.0
    )
    np.testing.assert_allclose(flt.v, v0 + 0.3)
    flt.rating_shock(0, 2)
    assert flt.P[st.issuer_offset, st.issuer_offset] == pytest.approx(
        before[st.issuer_offset] + 9.0 + 100.0
    )


def test_non_finite_or_indefinite_covariance_raises(cfg: LanternConfig) -> None:
    """INV-14: a broken covariance raises a typed error instead of producing NaN."""
    flt = _filter(cfg)
    flt.P[0, 0] = np.nan
    with pytest.raises(CovarianceError, match="non-finite"):
        flt.check_covariance(full=False)
    flt = _filter(cfg)
    flt.P[0, 1] = flt.P[1, 0] = 10 * flt.P[0, 0]
    with pytest.raises(CovarianceError, match="positive semi-definite"):
        flt.check_covariance(full=True)
    flt = _filter(cfg)
    batch = _obs(flt, [0], [1.0])
    j = int(batch.idx[0, 0])
    flt.P[j, j] = -1e6
    with pytest.raises(CovarianceError, match="not positive definite"):
        flt.update(batch)


def test_noise_curve_recovers_size_dependence(cfg: LanternConfig) -> None:
    rng = np.random.default_rng(3)
    a, c, beta = 9.0, 200.0, 0.8
    n = 40000
    bond = rng.integers(0, 400, n)
    day = rng.integers(0, 20, n)
    q = rng.lognormal(0.5, 1.0, n)
    latent = rng.normal(0, 50, (400, 20))[bond, day]
    y = latent + rng.normal(0, np.sqrt(a + c / q**beta))
    diff, q1, q2 = same_day_pairs(bond, day, y, q)
    curve, pairs = fit_noise_curve(diff, q1, q2, cfg.state_space.noise)
    assert pairs > 30000
    for size in (0.5, 5.0, 50.0):
        true = a + c / size**beta
        assert curve.variance(np.array([size]))[0] == pytest.approx(true, rel=0.08)


def test_noise_curve_falls_back_with_few_pairs(cfg: LanternConfig) -> None:
    curve, pairs = fit_noise_curve(np.ones(3), np.ones(3), np.ones(3), cfg.state_space.noise)
    assert pairs == 3
    assert (curve.a, curve.c, curve.beta) == tuple(cfg.state_space.noise.init)


def test_market_vol_scale_follows_bucket_level(cfg: LanternConfig) -> None:

    st, _ = tiny_structure(cfg)
    levels = np.linspace(50.0, 600.0, st.n_buckets)
    mm = np.repeat(levels, st.n_nodes)
    scale = market_vol_scale(st, mm).reshape(st.n_buckets, st.n_nodes)
    assert np.all(np.diff(scale[:, 0]) > 0)
    assert np.allclose(scale, scale[:, :1])
    np.testing.assert_allclose(np.exp(np.mean(np.log(np.sqrt(scale[:, 0])))), 1.0)
    np.testing.assert_allclose(market_vol_scale(st, mm, "none"), 1.0)
