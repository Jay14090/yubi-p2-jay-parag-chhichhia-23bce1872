"""Run orchestration shared by the CLI, the benchmarks and the report."""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lantern.core.config import LanternConfig
from lantern.core.dates import from_days
from lantern.evaluate.backtest import Backtest, price_space, run_backtest, summarise
from lantern.evaluate.stress import SCENARIOS, run_scenario
from lantern.evaluate.truth import load_showcase_truth, load_trade_truth
from lantern.ingest.adapters import IngestResult, load_market
from lantern.model.pipeline import Ablation, ModelFit, fit_model
from lantern.valuation import LiveCalibration, live_calibration, value_universe

log = logging.getLogger("lantern")
ABLATIONS = (Ablation(no_ml=True), Ablation(no_size_noise=True), Ablation(no_gating=True))
LIBRARIES = ("numpy", "scipy", "pandas", "scikit-learn", "pydantic", "jinja2", "pyarrow")


@dataclass
class RunResult:
    cfg: LanternConfig
    ingest: IngestResult
    fit: ModelFit
    backtest: Backtest
    live: LiveCalibration
    valuations: pd.DataFrame
    results: dict[str, Any]
    truth_trades: pd.DataFrame | None = None
    truth_showcase: pd.DataFrame | None = None
    tracked: dict[str, list[tuple[int, float, float]]] = field(default_factory=dict)


def _cpu_model() -> str:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if sys.platform == "win32":
        try:
            import winreg  # noqa: PLC0415 (Windows only)

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def _ram_gb() -> float | None:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024**2, 1)
        except OSError:
            return None
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415 (Windows only)

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong),
                ("avail", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("avail_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("avail_virtual", ctypes.c_ulonglong),
                ("ext", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return float(round(status.total / 1024**3, 1))
    return None


def environment() -> dict[str, Any]:
    libs = {}
    for name in LIBRARIES:
        try:
            libs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            libs[name] = "absent"
    return {
        "cpu": _cpu_model(),
        "logical_cores": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "libraries": libs,
    }


def json_safe(value: Any) -> Any:
    """Recursively convert to JSON-native types; non-finite floats become None."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    return value


def default_track(ingest: IngestResult, n: int = 12) -> np.ndarray:
    """Bonds for drill-down charts when no showcase list exists: half the most traded, half
    spread over the activity distribution (so stale bonds are shown too)."""
    counts = ingest.market.trades["bond"].value_counts()
    if counts.empty:
        return np.empty(0, dtype=np.int64)
    top = counts.index[: n // 2].tolist()
    rest = counts.index[n // 2 :]
    picks = (
        [rest[int(q * (len(rest) - 1))] for q in np.linspace(0.2, 1.0, n - len(top))]
        if len(rest)
        else []
    )
    return np.array(sorted(set(top + picks)), dtype=np.int64)


def run_pipeline(
    cfg: LanternConfig,
    data_dir: Path,
    truth_dir: Path | None = None,
    *,
    ablations: bool = True,
    stress: bool = True,
    scenarios: tuple[str, ...] = SCENARIOS,
) -> RunResult:
    """Load, fit, backtest, value the universe and (optionally) run ablations and stress."""
    timings: dict[str, float] = {}
    t_all = time.perf_counter()
    t = time.perf_counter()
    ingest = load_market(data_dir, cfg)
    timings["ingest"] = time.perf_counter() - t
    truth_trades = load_trade_truth(truth_dir) if truth_dir is not None else None
    truth_showcase = load_showcase_truth(truth_dir) if truth_dir is not None else None
    if truth_showcase is not None:
        track = ingest.universe.index_of(sorted(truth_showcase["isin"].unique()))
        track = track[track >= 0]
    else:
        track = default_track(ingest)

    t = time.perf_counter()
    fit = fit_model(ingest, cfg, track=track)
    timings["fit"] = time.perf_counter() - t
    t = time.perf_counter()
    abl = (
        {
            f"ablation_{a.name}": fit_model(
                ingest, cfg, history=fit.history, hyper=fit.estimate.hyper, ablation=a
            )
            for a in ABLATIONS
        }
        if ablations
        else {}
    )
    timings["ablations"] = time.perf_counter() - t
    t = time.perf_counter()
    bt = run_backtest(fit, abl)
    summary = summarise(bt, truth_trades)
    for name in ("lantern_mondrian", "last_trade", "matrix", "gbm_gaussian"):
        summary["methods"][name]["price"] = price_space(bt, name)
    timings["backtest"] = time.perf_counter() - t
    t = time.perf_counter()
    # The evaluation fit withholds cold-start issuers' early trades; the live valuation
    # refits with every trade, reusing the estimated hyperparameters.
    live_fit = fit_model(
        ingest, cfg, history=fit.history, hyper=fit.estimate.hyper, hold_out_cold_start=False
    )
    live = live_calibration(live_fit)
    valuations = value_universe(live_fit, live)
    timings["valuation"] = time.perf_counter() - t
    stress_results = {}
    t = time.perf_counter()
    if stress:
        for name in scenarios:
            stress_results[name] = run_scenario(ingest, cfg, fit, name, bt)
    timings["stress"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t_all

    m = ingest.market
    hist = fit.history
    rmse = np.array([f.rmse_bps for f in hist.fits])
    results = {
        "meta": {
            "model_version": cfg.run.model_version,
            "config_hash": cfg.hash(),
            "seed": cfg.run.seed,
            "data_dir": str(data_dir),
            "first_trade_date": str(from_days(int(m.trades["day"].min()))),
            "last_trade_date": str(from_days(int(m.trades["day"].max()))),
            "n_bonds": len(m.bonds),
            "n_issuers": int(m.bonds["issuer_id"].nunique()),
            "n_trades": len(m.trades),
            "n_quarantined": len(ingest.quarantine),
            "n_rating_actions": len(m.ratings),
            "inferences": ingest.inferences,
            "splits": {
                k: str(from_days(v)) for k, v in vars(fit.splits).items() if k != "cold_issuers"
            },
            "n_cold_start_issuers": len(fit.splits.cold_issuers),
            "timings_s": timings,
            "model_timings_s": fit.timings,
            "environment": environment(),
        },
        "curve": {
            "days": len(hist.fits),
            "rmse_bps_median": float(np.median(rmse)),
            "rmse_bps_max": float(np.max(rmse)),
            "nss_share": float(np.mean([f.model == "NSS" for f in hist.fits])),
            "carried_forward": int(sum(f.carried_forward for f in hist.fits)),
        },
        "model": {
            "noise_curve": {
                "a": fit.noise.a,
                "c": fit.noise.c,
                "beta": fit.noise.beta,
                "pairs": fit.noise_pairs,
            },
            "hyper": fit.estimate.hyper.model_dump(),
            "mle": {
                "loglik_per_obs": fit.estimate.loglik_per_obs,
                "start_loglik_per_obs": fit.estimate.start_loglik_per_obs,
                "evaluations": fit.estimate.n_eval,
                "seconds": fit.estimate.seconds,
            },
            "gated_trades": len(fit.gated),
            "prior_train_rows": fit.prior.n_train,
        },
        "backtest": summary,
        "live_levels": list(live.levels()),
        "valuation": {
            "as_of": str(valuations["as_of"].iloc[0]),
            "n": len(valuations),
            "grades": {
                g: int(n)
                for g, n in valuations["confidence_grade"].value_counts().sort_index().items()
            },
            "flags": {
                f: int(n)
                for f, n in valuations["method_flags"]
                .str.split(";")
                .explode()
                .value_counts()
                .sort_index()
                .items()
            },
        },
        "stress": stress_results,
    }
    tracked = {}
    if track is not None and fit.run.tracked:
        for b, rows in fit.run.tracked.items():
            tracked[str(fit.bonds.index[b])] = rows
    return RunResult(
        cfg,
        ingest,
        fit,
        bt,
        live,
        valuations,
        json_safe(results),
        truth_trades,
        truth_showcase,
        tracked,
    )


def write_outputs(res: RunResult, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "valuations": out_dir / "valuations.csv",
        "results": out_dir / "results.json",
        "quarantine": out_dir / res.cfg.ingest.quarantine_file,
        "gated": out_dir / "gated_trades.csv",
    }
    res.valuations.to_csv(paths["valuations"], index=False, float_format="%.10g")
    paths["results"].write_text(
        json.dumps(res.results, indent=2, sort_keys=True), encoding="utf-8", newline="\n"
    )
    res.ingest.quarantine.to_csv(paths["quarantine"], index=False)
    res.fit.gated.to_csv(paths["gated"], index=False)
    return paths
