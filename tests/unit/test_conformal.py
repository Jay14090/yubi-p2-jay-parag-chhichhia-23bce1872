from __future__ import annotations

import math

import numpy as np
import pytest

from lantern.calibration.conformal import (
    ACIState,
    Calibrator,
    conformal_quantile,
    staleness_band,
)
from lantern.calibration.intervals import confidence_grade, effective_observations
from lantern.core.config import LanternConfig
from lantern.core.errors import CalibrationError


def test_quantile_uses_finite_sample_correction() -> None:
    s = np.arange(1, 10, dtype=float)  # n = 9
    assert conformal_quantile(s, 0.9) == 9.0  # k = ceil(10 * 0.9) = 9
    assert conformal_quantile(s, 0.8) == 8.0  # k = ceil(8.0) = 8
    assert conformal_quantile(s[:8], 0.9) == math.inf  # k = ceil(8.1) = 9 > n
    # Without the (n + 1) correction the 0.9 quantile of 1..9 would be 8.2, not 9.
    assert conformal_quantile(np.empty(0), 0.5) == math.inf


def test_quantile_is_order_free_and_monotone_in_level() -> None:
    rng = np.random.default_rng(0)
    s = rng.exponential(size=500)
    qs = [conformal_quantile(s, lv) for lv in (0.5, 0.8, 0.9, 0.95, 0.99)]
    assert qs == sorted(qs)
    assert conformal_quantile(rng.permutation(s), 0.9) == conformal_quantile(s, 0.9)


def test_staleness_bands() -> None:
    edges = [3.0, 10.0, 30.0, 90.0]
    band = staleness_band(np.array([0, 2.9, 3, 9, 10, 89, 90, 9999.0]), edges)
    assert band.tolist() == [0, 0, 1, 1, 2, 3, 4, 4]


def _calibrator(cfg: LanternConfig, n: int = 4000, seed: int = 0) -> Calibrator:
    rng = np.random.default_rng(seed)
    band = rng.integers(0, 5, n)
    bucket = rng.integers(0, 5, n)
    bucket[(band == 4) & (bucket == 4)] = 3  # stale high yield: empty group
    scores = np.abs(rng.normal(0, 1 + 0.2 * band))
    return Calibrator.fit(scores, band, bucket, 5, 5, cfg.calibration)


def test_backoff_and_staleness_monotonicity(cfg: LanternConfig) -> None:
    cal = _calibrator(cfg)
    assert cal.stats[(4, 4)].source == "rating"
    assert cal.stats[(0, 0)].source == "group"
    t = cal.table(0.9)
    assert np.all(np.diff(t, axis=0) >= 0)
    assert np.all(np.isfinite(t))


def test_backoff_order_rating_then_staleness_then_global(cfg: LanternConfig) -> None:
    rng = np.random.default_rng(1)
    n = 3000
    band = rng.integers(0, 5, n)
    bucket = rng.integers(0, 4, n)
    bucket[:20] = 4  # a rating bucket too small to stand alone
    band[:20] = 0
    cal = Calibrator.fit(np.abs(rng.normal(size=n)), band, bucket, 5, 5, cfg.calibration)
    assert cal.stats[(0, 4)].source == "staleness"
    assert cal.stats[(0, 4)].n == int(np.sum(band == 0))
    tiny = Calibrator.fit(
        np.abs(rng.normal(size=40)), np.zeros(40, int), np.zeros(40, int), 5, 5, cfg.calibration
    )
    assert tiny.stats[(1, 1)].source == "global"


def test_tables_nested_across_levels(cfg: LanternConfig) -> None:
    """INV-6 (nesting): multipliers are non-decreasing in the level for every group."""
    cal = _calibrator(cfg)
    for mondrian in (True, False):
        t = cal.tables(mondrian=mondrian)
        assert np.all(np.diff(t, axis=0) >= 0)
    m = cal.multipliers(np.array([0, 4]), np.array([1, 4]))
    assert m.shape == (2, 3)


def test_too_few_scores_raise(cfg: LanternConfig) -> None:
    with pytest.raises(CalibrationError, match="cannot support"):
        Calibrator.fit(np.ones(5), np.zeros(5, int), np.zeros(5, int), 1, 1, cfg.calibration)


def test_aci_moves_toward_target(cfg: LanternConfig) -> None:
    state = ACIState.start(cfg.calibration)
    start = np.array(state.current())
    state.update(np.ones((100, 3), dtype=bool))  # everything missed: widen
    assert np.all(np.array(state.current()) > start)
    for _ in range(2000):
        state.update(np.zeros((100, 3), dtype=bool))  # nothing missed: narrow, to the floor
    assert np.all(np.array(state.current()) >= cfg.calibration.aci.min_level)
    assert list(state.current()) == sorted(state.current())


def test_grades_and_effective_observations(cfg: LanternConfig) -> None:
    rules = cfg.calibration.grades
    grades = confidence_grade(
        np.array([30, 30, 70, 150, 500.0]), np.array([3, 0.1, 1, 0, 50.0]), rules
    )
    assert grades.tolist() == ["A", "C", "B", "C", "D"]
    np.testing.assert_allclose(effective_observations(np.array([100.0]), np.array([25.0])), [4])
