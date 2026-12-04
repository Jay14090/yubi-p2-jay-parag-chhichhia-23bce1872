"""Dense and factor-structured state covariances (INV-14 for both representations)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as hs

from lantern.core.config import LanternConfig
from lantern.core.errors import CovarianceError
from lantern.model.covariance import DenseCovariance, FactorCovariance
from lantern.model.kalman import NoiseCurve, ObservationBatch, SpreadFilter
from tests.strategies import tiny_structure


def _pair(cfg: LanternConfig, n_issuers: int, sectors: tuple[str, ...] = ("S0", "S1")):  # type: ignore[no-untyped-def]
    st, _ = tiny_structure(cfg, n_issuers=n_issuers, nodes=(1.0, 5.0, 10.0), sectors=sectors)
    h = cfg.state_space.hyper_init
    make = lambda kind: SpreadFilter(  # noqa: E731
        st,
        h,
        NoiseCurve(4.0, 0.0, 0.0),
        cfg.state_space.robust,
        np.full(st.n_market, 100.0),
        covariance=kind,
    )
    return st, make("dense"), make("factor")


def _batch(st, bonds: np.ndarray, ys: np.ndarray) -> ObservationBatch:  # type: ignore[no-untyped-def]
    idx, w = st.loadings(bonds, 0, st.bond_rating0[bonds])
    n = len(bonds)
    return ObservationBatch(bonds, ys, np.ones(n), np.zeros(n), idx, w)


def _run(st, flt: SpreadFilter, days: list[tuple[np.ndarray, np.ndarray]]) -> None:  # type: ignore[no-untyped-def]
    for bonds, ys in days:
        flt.advance(1)
        flt.update(_batch(st, bonds, ys))
        flt.check_covariance(full=True)


def test_single_issuer_factor_equals_dense(cfg: LanternConfig) -> None:
    """With one issuer there are no issuer-issuer covariances, so both are exact."""
    st, dense, factor = _pair(cfg, 1, ("S0",))
    rng = np.random.default_rng(0)
    days = [(rng.integers(0, st.n_bonds, 3), 100 + rng.normal(0, 5, 3)) for _ in range(30)]
    _run(st, dense, days)
    _run(st, factor, days)
    np.testing.assert_allclose(factor.x, dense.x, atol=1e-9)
    np.testing.assert_allclose(factor.P, dense.P, atol=1e-9)
    np.testing.assert_allclose(factor.v, dense.v, atol=1e-12)


def test_first_update_keeps_exact_blocks(cfg: LanternConfig) -> None:
    """From the shared diagonal prior, one update leaves S, C and every variance exact."""
    st, dense, factor = _pair(cfg, 4)
    bonds = np.array([0, 2, 5, 7])
    ys = np.array([110.0, 95.0, 120.0, 101.0])
    dense.update(_batch(st, bonds, ys))
    factor.update(_batch(st, bonds, ys))
    ns = st.issuer_offset
    np.testing.assert_allclose(factor.x, dense.x, atol=1e-10)
    np.testing.assert_allclose(factor.P[:ns, :], dense.P[:ns, :], atol=1e-10)
    np.testing.assert_allclose(np.diag(factor.P), np.diag(dense.P), atol=1e-10)


def test_factor_tracks_dense_closely(cfg: LanternConfig) -> None:
    st, dense, factor = _pair(cfg, 6)
    rng = np.random.default_rng(3)
    days = [(rng.integers(0, st.n_bonds, 4), 100 + rng.normal(0, 8, 4)) for _ in range(60)]
    _run(st, dense, days)
    _run(st, factor, days)
    # States are only weakly identified here (market, sector and issuer split one spread),
    # so compare what is identified: every bond's predicted spread and its uncertainty.
    bonds = np.arange(st.n_bonds)
    idx, w = st.loadings(bonds, 0, st.bond_rating0)
    m_d, v_d, b_d, u_d = dense.predict(bonds, idx, w, ordered=False)
    m_f, v_f, b_f, u_f = factor.predict(bonds, idx, w, ordered=False)
    sd_d = np.sqrt(v_d + u_d)
    # Six issuers in two sectors is the worst case for the approximation (issuer-issuer
    # covariance is large next to the systematic part); measured: <= 0.62 sd, sd +3..9%.
    assert np.max(np.abs((m_f + b_f) - (m_d + b_d)) / sd_d) < 0.75
    ratio = np.sqrt(v_f + u_f) / sd_d
    assert np.all((ratio > 0.97) & (ratio < 1.15))


@settings(max_examples=25, deadline=None)
@given(seed=hs.integers(0, 10_000), n_issuers=hs.integers(2, 7))
def test_factor_representation_stays_psd_and_consistent(
    cfg: LanternConfig, seed: int, n_issuers: int
) -> None:
    """INV-14 for the factor representation: implied matrix PSD, accessors agree with it."""
    st, _, factor = _pair(cfg, n_issuers)
    rng = np.random.default_rng(seed)
    for _ in range(25):
        factor.advance(int(rng.integers(1, 4)))
        if rng.random() < 0.1:
            factor.rating_shock(int(rng.integers(0, n_issuers)), 2)
        k = int(rng.integers(1, st.n_bonds + 1))
        bonds = rng.choice(st.n_bonds, size=k, replace=False)
        factor.update(_batch(st, bonds, 100 + rng.normal(0, 10, k)))
    cov = factor.cov
    assert isinstance(cov, FactorCovariance)
    full = cov.dense()
    assert np.linalg.eigvalsh(full)[0] > -1e-8 * np.max(np.diag(full))
    assert np.min(cov.residual()) >= -1e-9
    idx, w = st.loadings(np.arange(st.n_bonds), 0, st.bond_rating0)
    expect = sum(full[:, idx[:, c]] * w[:, c] for c in range(idx.shape[1]))
    np.testing.assert_allclose(cov.columns(idx, w), expect, atol=1e-9)
    a = rng.integers(0, cov.dim, (5, 1))
    b = rng.integers(0, cov.dim, (1, 7))
    np.testing.assert_allclose(cov.entries(a, b), full[a, b], atol=1e-9)


def test_broken_factor_covariance_raises(cfg: LanternConfig) -> None:
    """INV-14: typed errors, never NaN, for both representations."""
    for cov in (DenseCovariance(np.ones(5)), FactorCovariance(np.ones(5), 3)):
        cov.add_at(1, np.nan)
        with pytest.raises(CovarianceError, match="non-finite"):
            cov.check(full=False)
    cov = FactorCovariance(np.ones(5), 3)
    cov.S[0, 1] = cov.S[1, 0] = 5.0
    with pytest.raises(CovarianceError, match="positive semi-definite"):
        cov.check(full=True)
    cov = FactorCovariance(np.ones(5), 3)
    cov.C[0, 0] = 2.0  # C' S^-1 C = 4 > D = 1: negative residual variance
    with pytest.raises(CovarianceError, match="residual variance negative"):
        cov.check(full=True)
