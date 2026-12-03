from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from lantern.core.config import LanternConfig
from lantern.model.kalman import NoiseCurve, ObservationBatch, SpreadFilter
from tests.strategies import tiny_structure


def _filter(cfg: LanternConfig, seed: int, n_trades: int) -> SpreadFilter:
    """A filter for 3 issuers in 2 sectors after ``n_trades`` random trades and days."""
    structure, _ = tiny_structure(
        cfg, n_issuers=3, bonds_per_issuer=2, nodes=(2.0, 10.0), sectors=("S0", "S1")
    )
    flt = SpreadFilter(
        structure,
        cfg.state_space.hyper_init,
        NoiseCurve(16.0, 100.0, 0.5),
        cfg.state_space.robust,
        np.full(structure.n_market, 150.0),
    )
    rng = np.random.default_rng(seed)
    for _ in range(n_trades):
        bond = rng.integers(0, structure.n_bonds, size=1)
        flt.advance(int(rng.integers(0, 4)))
        flt.update(_batch(flt, bond, 150.0 + rng.normal(0, 30, 1), rng.lognormal(1, 1, 1)))
    return flt


def _batch(flt: SpreadFilter, bond: np.ndarray, y: np.ndarray, q: np.ndarray) -> ObservationBatch:
    st = flt.structure
    idx, w = st.loadings(bond, 0, st.bond_rating0[bond])
    return ObservationBatch(bond, y, q, np.zeros(len(bond)), idx, w)


def _predictive_var(flt: SpreadFilter) -> np.ndarray:
    st = flt.structure
    bonds = np.arange(st.n_bonds)
    idx, w = st.loadings(bonds, 0, st.bond_rating0[bonds])
    _, var, _, v = flt.predict(bonds, idx, w)
    return var + v


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 10_000), st.integers(0, 12), st.integers(1, 30))
def test_variance_never_falls_without_information(
    cfg: LanternConfig, seed: int, n: int, days: int
) -> None:
    """INV-7: with no new trades, every bond's predictive variance is non-decreasing as the
    as-of date moves forward (random-walk states, non-negative process noise)."""
    flt = _filter(cfg, seed, n)
    before = _predictive_var(flt)
    for _ in range(days):
        flt.advance(1)
        after = _predictive_var(flt)
        assert np.all(after >= before - 1e-9 * np.abs(before))
        before = after


@settings(max_examples=40, deadline=None)
@given(
    st.integers(0, 10_000),
    st.integers(0, 12),
    st.integers(0, 5),
    st.floats(-80.0, 80.0),
    st.floats(0.1, 100.0),
)
def test_trade_never_increases_other_bonds_variance(
    cfg: LanternConfig, seed: int, n: int, bond: int, move: float, size: float
) -> None:
    """INV-8: a new trade in bond A never increases the posterior variance of any bond B
    (shared factors gain information; bond B's own effect is untouched)."""
    flt = _filter(cfg, seed, n)
    before = _predictive_var(flt)
    b = np.array([bond])
    idx, w = flt.structure.loadings(b, 0, flt.structure.bond_rating0[b])
    mean, _, eff, _ = flt.predict(b, idx, w)
    flt.update(_batch(flt, b, mean + eff + move, np.array([size])))
    after = _predictive_var(flt)
    assert np.all(after <= before + 1e-9 * np.abs(before))


@settings(max_examples=60, deadline=None)
@given(
    st.integers(0, 10_000),
    st.integers(0, 12),
    st.integers(0, 5),
    st.floats(0.5, 1e4),
    st.sampled_from([-1.0, 1.0]),
)
def test_single_outlier_moves_states_by_bounded_amount(
    cfg: LanternConfig, seed: int, n: int, bond: int, sds: float, sign: float
) -> None:
    """INV-11: one trade moves any factor (issuer factors included) by at most
    ``huber_k`` prior standard deviations, and by nothing at all beyond ``gate_k``."""
    flt = _filter(cfg, seed, n)
    robust = cfg.state_space.robust
    b = np.array([bond])
    st = flt.structure
    idx, w = st.loadings(b, 0, st.bond_rating0[b])
    mean, var, eff, v = flt.predict(b, idx, w)
    sd = float(np.sqrt(var + v + flt.noise.variance(np.ones(1)))[0])
    x0, prior_sd = flt.x.copy(), np.sqrt(np.diag(flt.P)).copy()
    res = flt.update(_batch(flt, b, mean + eff + sign * sds * sd, np.ones(1)))
    moved = np.abs(flt.x - x0)
    assert np.all(moved <= robust.huber_k * prior_sd * (1 + 1e-9))
    if sds > robust.gate_k:
        assert res.gated
        assert np.all(moved == 0)
