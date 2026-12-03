from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from lantern.core.config import LanternConfig
from lantern.core.dates import to_days
from lantern.model.kalman import NoiseCurve
from lantern.model.runner import NEVER, ModelData, market_start, run_filter
from tests.strategies import sample_calendar, tiny_structure

START = to_days(dt.date(2025, 3, 3))


def _data(
    cfg: LanternConfig, seed: int = 0, n: int = 200, ratings: pd.DataFrame | None = None
) -> ModelData:
    structure, scale = tiny_structure(
        cfg, n_issuers=3, bonds_per_issuer=2, nodes=(2.0, 10.0), sectors=("S0", "S1")
    )
    cal = sample_calendar()
    rng = np.random.default_rng(seed)
    business = [d for d in range(START, START + 120) if cal.is_business_day(d)]
    day = np.sort(rng.choice(business, n))
    bond = rng.integers(0, structure.n_bonds - 1, n)  # the last bond never trades
    y = 150 + 20 * structure.bond_issuer[bond] + rng.normal(0, 8, n)
    if ratings is None:
        ratings = pd.DataFrame(
            {
                "day": pd.Series(dtype=np.int64),
                "issuer_id": [],
                "old_rating": [],
                "new_rating": [],
                "agency": [],
            }
        )
    return ModelData(
        structure,
        scale,
        cal,
        bond.astype(np.int64),
        day.astype(np.int64),
        y,
        rng.lognormal(1, 1, n),
        ratings,
    )


def _run(cfg: LanternConfig, data: ModelData):
    ss = cfg.state_space
    return run_filter(
        data,
        ss.hyper_init,
        NoiseCurve(16.0, 100.0, 0.5),
        ss.robust,
        market_start(data, ss.init_days),
    )


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 1000), st.integers(20, 180), st.floats(-500, 500))
def test_predictions_ignore_future_trades(
    cfg: LanternConfig, seed: int, cut: int, shift: float
) -> None:
    """INV-2 (model layer): predictions for trades on or before day t are unchanged when
    every later trade is altered. Market initialisation uses the first days only, so the
    cut is kept after the initialisation window."""
    base = _data(cfg, seed)
    t = int(base.day[cut])
    if t <= int(base.day[0]) + int(np.ceil(cfg.state_space.init_days * 7 / 5)):
        return
    later = base.day > t
    altered = ModelData(
        base.structure,
        base.scale,
        base.calendar,
        base.bond,
        base.day,
        np.where(later, base.y + shift, base.y),
        base.size_cr,
        base.ratings,
    )
    a, b = _run(cfg, base), _run(cfg, altered)
    keep = ~later
    np.testing.assert_array_equal(a.common_mean[keep], b.common_mean[keep])
    np.testing.assert_array_equal(a.common_var[keep], b.common_var[keep])
    np.testing.assert_array_equal(a.bond_effect[keep], b.bond_effect[keep])


def test_rating_action_applies_from_next_day_even_with_same_day_trade(cfg: LanternConfig) -> None:
    """Edge case: a rating action and a trade on the same day. The trade is predicted with
    the old rating (the action is known only at that day's close); later trades of the
    issuer load on the new rating bucket with an inflated issuer variance."""
    data = _data(cfg)
    issuer0 = data.bond < 2
    first_trade_day = int(data.day[issuer0][len(data.day[issuer0]) // 2])
    ratings = pd.DataFrame(
        {
            "day": [first_trade_day],
            "issuer_id": ["I0"],
            "old_rating": ["AA"],
            "new_rating": ["BBB"],
            "agency": ["X"],
        }
    )
    with_action = ModelData(
        data.structure,
        data.scale,
        data.calendar,
        data.bond,
        data.day,
        data.y,
        data.size_cr,
        ratings,
    )
    plain, shocked = _run(cfg, data), _run(cfg, with_action)
    old = data.scale.ordinal("AA")
    same_day = issuer0 & (data.day == first_trade_day)
    after = issuer0 & (data.day > first_trade_day)
    assert np.all(shocked.rating[same_day] == old)
    assert np.all(shocked.rating[after] == data.scale.ordinal("BBB"))
    np.testing.assert_array_equal(plain.common_mean[same_day], shocked.common_mean[same_day])
    nxt = np.flatnonzero(after)[0]
    assert shocked.common_var[nxt] > plain.common_var[nxt]


def test_staleness_and_never_traded_bond(cfg: LanternConfig) -> None:
    data = _data(cfg)
    run = _run(cfg, data)
    first_day = {}
    for b, d in zip(data.bond.tolist(), data.day.tolist(), strict=True):
        first_day.setdefault(b, d)
    on_first_day = np.array([first_day[b] == d for b, d in zip(data.bond, data.day, strict=True)])
    assert np.all(run.staleness[on_first_day] == NEVER)  # nothing known before that day
    assert np.all(run.staleness[~on_first_day] < NEVER)
    never = data.structure.n_bonds - 1
    tracked = _track(cfg, data, never)
    days = [d for d, _, _ in tracked]
    var = [v for _, _, v in tracked]
    assert days == sorted(set(data.day.tolist()))
    assert all(np.isfinite(var))


def _track(cfg: LanternConfig, data: ModelData, bond: int) -> list[tuple[int, float, float]]:
    ss = cfg.state_space
    run = run_filter(
        data,
        ss.hyper_init,
        NoiseCurve(16.0, 100.0, 0.5),
        ss.robust,
        market_start(data, ss.init_days),
        track=np.array([bond]),
    )
    return run.tracked[bond]
