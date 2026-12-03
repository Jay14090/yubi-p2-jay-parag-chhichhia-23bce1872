"""Statistical tests of the calibration layer on large simulated samples.

Fixed seeds make them deterministic; tolerances are binomial bands (z = 4) so a correct
implementation passes with overwhelming probability for any seed, and an implementation
missing the finite-sample correction or the grouping fails."""

from __future__ import annotations

import numpy as np

from lantern.calibration.conformal import ACIState, Calibrator
from lantern.core.config import LanternConfig

Z = 4.0


def _band(p: float, n: int) -> float:
    return Z * np.sqrt(p * (1 - p) / n)


def _sample(rng: np.random.Generator, n: int, stale_boost: float = 1.0):  # type: ignore[no-untyped-def]
    band = rng.integers(0, 5, n)
    bucket = rng.integers(0, 5, n)
    sigma_hat = rng.uniform(5, 40, n)
    true_sd = sigma_hat * np.where(band == 4, stale_boost, 1.0)
    err = rng.standard_t(5, n) * true_sd
    return np.abs(err) / sigma_hat, band, bucket


def test_marginal_coverage_meets_guarantee(cfg: LanternConfig) -> None:
    """INV-12: on exchangeable data, coverage is at least the level and at most
    level + 1/(n+1), up to binomial sampling error, at every configured level."""
    rng = np.random.default_rng(12)
    cal_s, cal_b, cal_r = _sample(rng, 3000)
    test_s, test_b, test_r = _sample(rng, 60000)
    cal = Calibrator.fit(cal_s, cal_b, cal_r, 5, 5, cfg.calibration)
    for mondrian in (False, True):
        m = cal.multipliers(test_b, test_r, mondrian=mondrian)
        covered = test_s[:, None] <= m
        for j, level in enumerate(cfg.calibration.levels):
            c = covered[:, j].mean()
            # The guarantee averages over calibration sets too; one calibration draw adds
            # sd ~ sqrt(level (1-level) / n_cal) on top of test sampling error.
            n_eff = 3000 if not mondrian else 3000 // 25
            slack = _band(level, 60000) + Z * np.sqrt(level * (1 - level) / n_eff)
            assert c >= level - slack, (mondrian, level, c)
            assert c <= level + 1 / (n_eff + 1) + slack, (mondrian, level, c)


def test_mondrian_fixes_stale_bucket_undercoverage(cfg: LanternConfig) -> None:
    """Scale model underestimates stale bonds' error by 1.8x: marginal conformal hides the
    stale band's undercoverage; Mondrian restores coverage inside the band."""
    rng = np.random.default_rng(3)
    cal_s, cal_b, cal_r = _sample(rng, 6000, stale_boost=1.8)
    test_s, test_b, test_r = _sample(rng, 60000, stale_boost=1.8)
    cal = Calibrator.fit(cal_s, cal_b, cal_r, 5, 5, cfg.calibration)
    stale = test_b == 4
    j = cfg.calibration.levels.index(0.9)
    static = (test_s[:, None] <= cal.multipliers(test_b, test_r, mondrian=False))[:, j]
    mond = (test_s[:, None] <= cal.multipliers(test_b, test_r, mondrian=True))[:, j]
    assert static[stale].mean() < 0.9 - 0.05
    assert mond[stale].mean() >= 0.9 - _band(0.9, int(stale.sum())) - Z * np.sqrt(
        0.09 / (6000 / 25)
    )


def test_aci_recovers_coverage_after_shift(cfg: LanternConfig) -> None:
    """Errors scale up 1.7x halfway through the test stream. Static conformal undercovers
    for the rest of the stream; ACI's long-run coverage after the shift returns to near the
    target."""
    rng = np.random.default_rng(5)
    cal_s, cal_b, cal_r = _sample(rng, 4000)
    cal = Calibrator.fit(cal_s, cal_b, cal_r, 5, 5, cfg.calibration)
    j = cfg.calibration.levels.index(0.9)
    days, per_day = 400, 60
    aci = ACIState.start(cfg.calibration)
    static_hits, aci_hits = [], []
    for day in range(days):
        s, b, r = _sample(rng, per_day)
        if day >= days // 2:
            s = s * 1.7
        static_m = cal.multipliers(b, r, mondrian=True)
        aci_m = cal.multipliers(b, r, levels=aci.current(), mondrian=True)
        if day >= days // 2:
            static_hits.append((s <= static_m[:, j]).mean())
            aci_hits.append((s <= aci_m[:, j]).mean())
        aci.update(s[:, None] > aci_m)
    late_static = float(np.mean(static_hits[50:]))
    late_aci = float(np.mean(aci_hits[50:]))
    assert late_static < 0.80
    assert abs(late_aci - 0.9) < 0.03
