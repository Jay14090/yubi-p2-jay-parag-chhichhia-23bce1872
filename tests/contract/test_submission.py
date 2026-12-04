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
    "GitHub Repository Link: https://github.com/Jay14090/yubi-p2-jay-parag-chhichhia-23bce1872",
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
NOT_MEASURED = {"12650", "16", "11", "3.12", "49", "90", "1.0e-9", "100"}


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


def _at(results: dict[str, Any], path: str) -> float:
    node: Any = results
    for key in path.split("/"):
        node = node[key]
    return float(node)


MQ, FR = "model_quality/methods", "fresh/summary"
# (text quoted in SUBMISSION.md, the number inside it, its path in bench/results.json)
CLAIMS = (
    ("1,500 bonds", "1500", "model_quality/data/n_bonds"),
    ("250 issuers", "250", "model_quality/data/n_issuers"),
    ("520 days", "520", "filter/n_days"),
    ("29,277 modelled trades", "29277", "filter/n_trades"),
    ("Test block 4,576 trades", "4576", "model_quality/n_test"),
    ("one ISIN in 25 ms", "25", "latency/single_isin/p50_ms"),
    ("AAA 0.889", "0.889", f"{MQ}/lantern_aci/by_rating/AAA/coverage"),
    ("HY 0.810", "0.810", f"{MQ}/lantern_aci/by_rating/HY/coverage"),
    ("staleness 90d+ 0.947", "0.947", f"{MQ}/lantern_aci/by_staleness/90d+/coverage"),
    ("cold-start issuers 0.94", "0.94", f"{MQ}/lantern_aci/cold_start/coverage"),
    ("MAE 15.42", "15.42", f"{FR}/lantern_mondrian/mae_bps"),
    ("(truth 6.90)", "6.90", f"{FR}/lantern_mondrian/mae_vs_truth_bps"),
    ("last trade 22.97", "22.97", f"{FR}/last_trade/mae_bps"),
    ("GBM 23.75", "23.75", f"{FR}/gbm_gaussian/mae_bps"),
    ("Mondrian 0.913", "0.913", f"{FR}/lantern_mondrian/coverage_90"),
    ("ACI 0.900", "0.900", f"{FR}/lantern_aci/coverage_90"),
    ("CRPS 11.46", "11.46", f"{FR}/lantern_mondrian/crps_bps"),
    ("vs 19.47", "19.47", f"{FR}/gbm_gaussian/crps_bps"),
    ("fit 9.4 s", "9.4", "scale/100k_bonds_250d/fit_s"),
    ("valuation 2.8 s", "2.8", "scale/100k_bonds_250d/valuation_s"),
    ("27,021 bonds/s", "27021", "scale/100k_bonds_250d/valuation_bonds_per_s"),
    ("fit 135 s", "135", "scale/20k_bonds_750d_mle/fit_s"),
    ("344 µs per trade", "344", "scale/100k_bonds_250d/filter_per_trade_us"),
    ("4.8 s per 250-day pass", "4.8", "scale/100k_bonds_250d/filter_pass_s"),
    ("49 passes", "49", "model_quality/model/mle/evaluations"),
    ("HY coverage 0.78", "0.78", f"{MQ}/lantern_mondrian/by_rating/HY/coverage"),
)


def test_each_claim_matches_its_json_path() -> None:
    results = json.loads((ROOT / "bench" / "results.json").read_text(encoding="utf-8"))
    for text, number, path in CLAIMS:
        assert text in SUBMISSION, f"claim not in SUBMISSION.md: {text!r}"
        assert number in text.replace(",", ""), (text, number)
        decimals = len(number.split(".")[1]) if "." in number else 0
        value = _at(results, path)
        assert round(value, decimals) == float(number), (text, path, value)


def test_results_were_produced_with_the_shipped_config() -> None:
    results = json.loads((ROOT / "bench" / "results.json").read_text(encoding="utf-8"))
    shipped = load_config(ROOT / "config" / "default.yaml").hash()
    assert results["model_quality"]["data"]["config_hash"] == shipped
