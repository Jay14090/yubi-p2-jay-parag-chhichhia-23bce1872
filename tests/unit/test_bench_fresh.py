"""Aggregation of the untouched-market evaluation in ``lantern bench``."""

from __future__ import annotations

import pytest

from lantern.bench.harness import FRESH_METHODS, fresh_summary


def _run(mae: float, covered: int, n: int, crps: float | None) -> dict[str, object]:
    row = {
        "mae_bps": mae,
        "mae_vs_truth_bps": mae / 2,
        "coverage_90": {"covered": covered, "n": n},
        "width_90_bps": 60.0,
        "crps_bps": crps,
    }
    return {"seed": 1, "n_test": n, "methods": dict.fromkeys(FRESH_METHODS, row)}


def test_coverage_is_pooled_and_means_skip_missing() -> None:
    out = fresh_summary([_run(10.0, 90, 100, 8.0), _run(20.0, 270, 300, None)])
    m = out["lantern_mondrian"]
    assert m["coverage_90"] == pytest.approx(360 / 400)  # pooled, not the mean of 0.9 and 0.9
    assert m["mae_bps"] == pytest.approx(15.0)
    assert m["mae_vs_truth_bps"] == pytest.approx(7.5)
    assert m["crps_bps"] == pytest.approx(8.0)
