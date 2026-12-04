"""The demo run writes every output, and the HTML report is self-contained."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from lantern.app import RunResult, run_pipeline, write_outputs
from lantern.core.config import LanternConfig
from lantern.report.html import write_report


@pytest.fixture(scope="module")
def run(small_market: Path, small_cfg: LanternConfig) -> RunResult:
    return run_pipeline(
        small_cfg,
        small_market / "data",
        small_market / "truth",
        ablations=False,
        scenarios=("credit_event",),
    )


def test_outputs_written_and_consistent(run: RunResult, tmp_path: Path) -> None:
    paths = write_outputs(run, tmp_path)
    for p in paths.values():
        assert p.exists()
    vals = pd.read_csv(paths["valuations"])
    assert len(vals) == run.results["valuation"]["n"] > 0
    assert vals["isin"].is_unique
    assert (vals["spread_lo_90"] <= vals["z_spread_bps"]).all()
    assert (vals["z_spread_bps"] <= vals["spread_hi_90"]).all()
    results = json.loads(paths["results"].read_text())
    assert results["meta"]["config_hash"] == vals["config_hash"].iloc[0]
    assert "credit_event" in results["stress"]
    cc = results["backtest"]["calibration_curve"]
    assert len(cc["levels"]) == len(cc["static"]) == len(cc["mondrian"])


def test_report_is_self_contained(run: RunResult, tmp_path: Path) -> None:
    html = write_report(run, tmp_path / "report.html").read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    # no external resources of any kind: scripts, styles, images, fonts or fetches
    assert not re.search(r"""(src|href)\s*=\s*["'](https?:)?//""", html)
    assert "@import" not in html and "fetch(" not in html
    assert html.count("<svg") >= 8
    for section in (
        "overview",
        "universe",
        "bonds",
        "calibration",
        "baselines",
        "stress",
        "sanity",
        "meta",
    ):
        assert f'id="{section}"' in html
    for isin in run.valuations["isin"].head(5):
        assert isin in html
