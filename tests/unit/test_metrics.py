from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from lantern.evaluate import metrics
from lantern.evaluate.baselines import fixed_band, last_trade_spread, matrix_spread


def test_wilson_interval() -> None:
    p = metrics.wilson(90, 100)
    assert p.rate == 0.9
    assert p.lo == pytest.approx(0.8256, abs=1e-3)
    assert p.hi == pytest.approx(0.9448, abs=1e-3)
    assert np.isnan(metrics.wilson(0, 0).rate)


def test_interval_score_penalises_misses() -> None:
    y = np.array([0.0, 5.0, -5.0])
    s = metrics.interval_score(y, np.full(3, -1.0), np.full(3, 1.0), 0.9)
    np.testing.assert_allclose(s, [2.0, 2.0 + 20 * 4, 2.0 + 20 * 4])


def test_crps_quantile_grid_matches_gaussian_closed_form() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 2000)
    mean, sd = np.zeros(2000), np.full(2000, 1.3)
    exact = metrics.crps_gaussian(y, mean, sd)
    approx = metrics.crps_from_quantiles(y, lambda tau: mean + sd * norm.ppf(tau), n_grid=400)
    assert np.mean(approx) == pytest.approx(np.mean(exact), rel=5e-3)


def test_point_errors_and_pit() -> None:
    e = metrics.point_errors(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 5.0]))
    assert e["mae"] == pytest.approx(1.0)
    assert e["bias"] == pytest.approx(-1 / 3)
    assert sum(metrics.pit_histogram(np.random.default_rng(1).random(1000))) == pytest.approx(1)


def test_baselines_use_only_earlier_days() -> None:
    bond = np.array([0, 1, 0, 0, 1, 0])
    day = np.array([1, 1, 2, 2, 3, 4])
    y = np.array([10.0, 50.0, 20.0, 30.0, 60.0, 40.0])
    last = last_trade_spread(bond, day, y)
    # Day-2 trades see only day 1 (not each other); the day-4 trade sees the day-2 close.
    np.testing.assert_array_equal(last, [np.nan, np.nan, 10.0, 10.0, 50.0, 30.0])
    mtx = matrix_spread(np.zeros(6, dtype=np.int64), np.full(6, 5.0), day, y, window=1)
    np.testing.assert_array_equal(mtx[:2], [np.nan, np.nan])
    assert mtx[2] == 30.0 and mtx[3] == 30.0  # median of the day-1 trades
    assert mtx[4] == 25.0  # median of day 2 only (window of one day)
    mtx_future = matrix_spread(
        np.zeros(6, dtype=np.int64), np.full(6, 5.0), day, np.where(day >= 4, 1e6, y), window=1
    )
    np.testing.assert_array_equal(mtx_future[:5], mtx[:5])


def test_fixed_band_is_nested() -> None:
    band = fixed_band(np.abs(np.random.default_rng(2).normal(0, 10, 500)), (0.8, 0.9, 0.95))
    assert np.all(np.diff(band) >= 0)
