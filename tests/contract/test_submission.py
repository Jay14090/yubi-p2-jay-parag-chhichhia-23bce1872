"""SUBMISSION.md and README.md follow the required template and quote only measured numbers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from lantern.core.config import load_config

ROOT = Path(__file__).resolve().parents[2]
SUBMISSION = (ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
HEADER = (
    "Submission Header: Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration",
    "Candidate Name: Jay Parag Chhichhia",
    "Institution & Roll Identifier: VIT Chennai | 23BCE1872",
    "GitHub Repository Link: https://github.com/Jay14090/yubi-challenge-jay-chhichhia",
    "Target Commit Hash: ",
)
SECTIONS = (
    "1. Problem Definition",
    "2. Solution Approach with usecase",
    "3. User Interface Design",
    "4. System Architecture & Technical Approach",
    "5. Invariants, Concurrency & Edge Conditions",
    "6. Empirical Benchmarks & Performance Metrics",
    "7. Trade-Off Analysis & Scalability Limits",
    "8. AI Assistance Audit Log",
)
# Figures in section 6 that are not benchmark outputs: hardware, data sizes, the Docker timing
# measured with `make run` (README), counts and labels.
NOT_MEASURED = {"12650", "16", "11", "3.12", "55", "30", "90", "1.0e-9", "100"}


def _numbers(obj: Any) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, int | float):
        return [float(obj)]
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _numbers(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _numbers(v)]
    return []


def test_word_limit() -> None:
    assert len(SUBMISSION.split()) <= 800


def test_header_and_sections_in_order() -> None:
    lines = SUBMISSION.splitlines()
    for k, head in enumerate(HEADER):
        assert lines[k].startswith(head)
    pos = [SUBMISSION.find(f"## {s}") for s in SECTIONS]
    assert all(p >= 0 for p in pos) and pos == sorted(pos)


def test_benchmark_numbers_come_from_results_json() -> None:
    results = json.loads((ROOT / "bench" / "results.json").read_text(encoding="utf-8"))
    measured = _numbers(results)
    section = SUBMISSION.split("## 6.")[1].split("## 7.")[0]
    missing = []
    for token in re.findall(r"(?<![\w.])\d[\d,]*\.?\d*(?:e-?\d+)?", section):
        text = token.rstrip(".").replace(",", "")
        if text in NOT_MEASURED or not text:
            continue
        value = float(text)
        decimals = len(text.split(".")[1]) if "." in text else 0
        tol = 0.5 * 10**-decimals + 1e-12
        scales = (1.0, 1e-3)  # "100k" and "20k" bond counts
        if not any(
            abs(m * s - value) <= tol or abs(m - value * 1000) < 1 for m in measured for s in scales
        ):
            missing.append(token)
    assert not missing, f"numbers in section 6 not found in bench/results.json: {missing}"


def test_readme_has_one_command_and_config_validates() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "```\nmake run\n```" in readme
    assert "docker build" in readme and "--network none" in readme
    load_config(ROOT / "config" / "default.yaml")


ROWS = {
    "Lantern, Mondrian": "lantern_mondrian",
    "Lantern, ACI": "lantern_aci",
    "last trade": "last_trade",
    "rating matrix": "matrix",
    "GBM, Gaussian": "gbm_gaussian",
}


def test_headline_table_matches_results_exactly() -> None:
    methods = json.loads((ROOT / "bench" / "results.json").read_text(encoding="utf-8"))[
        "model_quality"
    ]["methods"]
    seen = 0
    for line in SUBMISSION.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] not in ROWS:
            continue
        m = methods[ROWS[cells[0]]]
        expected = (
            m["spread"]["mae"],
            m["spread_vs_truth"]["mae"],
            m["coverage"]["0.90"]["coverage"],
            m["mean_width_bps"]["0.90"],
            m.get("crps_bps"),
        )
        for cell, value in zip(cells[1:], expected, strict=True):
            if cell == "–":
                assert value is None
                continue
            decimals = len(cell.split(".")[1]) if "." in cell else 0
            assert round(value, decimals) == float(cell), (cells[0], cell, value)
        seen += 1
    assert seen == len(ROWS)
