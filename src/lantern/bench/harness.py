"""``lantern bench``: measure everything the README and SUBMISSION quote.

Sections of ``bench/results.json`` (``results.md`` renders the same numbers):

* ``environment``: CPU, cores, RAM, OS, Python and library versions;
* ``model_quality``: the full sample run (walk-forward accuracy, calibration, cold start,
  ablations, stress) with fixed seeds, so these numbers reproduce exactly;
* ``latency``: single-ISIN valuation p50/p95/p99 and a 100-ISIN batch on the sample fit;
* ``filter``: Kalman time per trade and per day, dense and factor covariance, on the sample;
* ``pricing``: QuantLib parity on a seeded random universe and vectorised vs scalar speed;
* ``scale``: synthetic universes of 1k / 20k / 100k bonds (one year) and 20k bonds over
  three years with maximum likelihood: ingest, fit, filter, valuation throughput.

Timings are wall-clock on the recorded machine and vary between runs; everything else is
deterministic given the seeds.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lantern.app import RunResult, environment, json_safe, run_pipeline
from lantern.bench.bonds import random_bond_terms
from lantern.calendar.business import load_calendar
from lantern.core.config import HyperValues, LanternConfig
from lantern.core.dates import from_days
from lantern.ingest.adapters import load_market
from lantern.model.pipeline import ModelFit, fit_model
from lantern.model.runner import run_filter
from lantern.pricing import bond as scalar
from lantern.pricing import engine
from lantern.pricing.cashflows import build_cashflows
from lantern.synth.market import generate, write_output
from lantern.valuation import LiveCalibration, live_calibration, value_universe

log = logging.getLogger("lantern.bench")


@dataclass(frozen=True)
class Tier:
    bonds: int
    days: int
    seed: int
    mle: bool = False

    @property
    def name(self) -> str:
        return f"{self.bonds // 1000}k_bonds_{self.days}d" + ("_mle" if self.mle else "")


TIERS = (
    Tier(1_000, 250, 101),
    Tier(20_000, 250, 102),
    Tier(100_000, 250, 103),
    Tier(20_000, 750, 104, mle=True),
)
QUICK_TIERS = (Tier(1_000, 250, 101), Tier(5_000, 250, 102))

# Seeds first run after the design and configuration were frozen (2026-12-04). The sample
# test block informed several design choices (docs/ai-audit-log.md, incident 7); these
# markets did not, so they are the untouched out-of-sample check.
FRESH_SEEDS = (2027, 2028, 2029)
FRESH_METHODS = (
    "lantern_mondrian",
    "lantern_static",
    "lantern_aci",
    "last_trade",
    "matrix",
    "gbm_gaussian",
)


def _timed[T](fn: Callable[[], T]) -> tuple[T, float]:
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def _percentiles(seconds: list[float]) -> dict[str, float]:
    ms = np.asarray(seconds) * 1e3
    return {
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "mean_ms": float(ms.mean()),
        "n": len(ms),
    }


# ----- model quality ----------------------------------------------------------------------
METHOD_ORDER = (
    "lantern_static",
    "lantern_mondrian",
    "lantern_aci",
    "last_trade",
    "matrix",
    "gbm_gaussian",
    "ablation_no_ml",
    "ablation_no_size_noise",
    "ablation_no_gating",
)


def model_quality(res: RunResult) -> dict[str, Any]:
    bt = res.results["backtest"]
    methods = {k: bt["methods"][k] for k in METHOD_ORDER if k in bt["methods"]}
    ref = methods["lantern_mondrian"]

    def delta(name: str) -> dict[str, float]:
        m = methods[name]
        out = {
            "mae_bps": m["spread"]["mae"] - ref["spread"]["mae"],
            "coverage_90": m["coverage"]["0.90"]["coverage"] - ref["coverage"]["0.90"]["coverage"],
            "width_90_bps": m["mean_width_bps"]["0.90"] - ref["mean_width_bps"]["0.90"],
            "interval_score_90": m["interval_score"]["0.90"] - ref["interval_score"]["0.90"],
        }
        if "spread_vs_truth" in m and "spread_vs_truth" in ref:
            out["mae_vs_truth_bps"] = m["spread_vs_truth"]["mae"] - ref["spread_vs_truth"]["mae"]
        return out

    ablations = {
        "no_ml": delta("ablation_no_ml"),
        "no_size_noise": delta("ablation_no_size_noise"),
        "no_gating": delta("ablation_no_gating"),
        "no_mondrian": delta("lantern_static"),
    }
    stress = {
        name: {
            "static_coverage_90": r["lantern_mondrian"]["post_coverage_90"],
            "aci_coverage_90": r["lantern_aci"]["post_coverage_90"],
            "static_width_90": r["lantern_mondrian"]["post_mean_width_90"],
            "aci_width_90": r["lantern_aci"]["post_mean_width_90"],
            "post_mae_bps": r["lantern_mondrian"]["post_mae"],
            **{k: r[k] for k in ("issuer_effect", "drought") if k in r},
        }
        for name, r in res.results.get("stress", {}).items()
    }
    return {
        "data": {
            k: res.results["meta"][k]
            for k in (
                "data_dir",
                "n_bonds",
                "n_issuers",
                "n_trades",
                "first_trade_date",
                "last_trade_date",
                "seed",
                "config_hash",
                "splits",
            )
        },
        "n_test": bt["n_test"],
        "n_calibration": bt["n_calibration"],
        "methods": methods,
        "calibration_curve": bt["calibration_curve"],
        "ablation_deltas_vs_mondrian": ablations,
        "stress": stress,
        "valuation": res.results["valuation"],
        "live_levels": res.results["live_levels"],
        "model": res.results["model"],
        "fit_timings_s": res.results["meta"]["timings_s"],
    }


# ----- latency and filter cost ------------------------------------------------------------
def latency(fit: ModelFit, live: LiveCalibration, n: int = 200, seed: int = 5) -> dict[str, Any]:
    """Single-ISIN requests (full row incl. intervals, grade and comparables) and a batch."""
    day = int(fit.run.last_day)  # type: ignore[arg-type]
    alive = fit.universe.bonds.index[fit.universe.alive(day)].tolist()
    rng = np.random.default_rng(seed)
    picks = rng.choice(alive, size=n, replace=True)
    value_universe(fit, live, isins=[str(picks[0])])  # warm caches
    single = []
    for isin in picks:
        t = time.perf_counter()
        value_universe(fit, live, isins=[str(isin)])
        single.append(time.perf_counter() - t)
    batch = rng.choice(alive, size=min(100, len(alive)), replace=False).tolist()
    batch_s = [_timed(lambda: value_universe(fit, live, isins=batch))[1] for _ in range(10)]
    return {
        "single_isin": _percentiles(single),
        "batch_100_isins": _percentiles(batch_s),
        "universe_size": len(alive),
    }


def filter_cost(fit: ModelFit) -> dict[str, Any]:
    """One full filter pass with the fitted hyperparameters, per covariance representation."""
    ss = fit.cfg.state_space
    out: dict[str, Any] = {
        "n_trades": int(fit.data.n),
        "n_days": len(np.unique(fit.data.day)),
        "state_dim": int(fit.structure.dim),
    }
    for kind in ("dense", "factor"):
        t = time.perf_counter()
        run_filter(
            fit.data,
            fit.estimate.hyper,
            fit.noise,
            ss.robust,
            fit.market_mean,
            psd_check_every=ss.psd_check_every,
            vol_scaling=ss.market_vol_scaling,
            covariance=kind,
        )
        sec = time.perf_counter() - t
        out[kind] = {
            "pass_s": sec,
            "per_trade_us": sec / out["n_trades"] * 1e6,
            "per_day_ms": sec / out["n_days"] * 1e3,
        }
    return out


# ----- pricing core -----------------------------------------------------------------------
def pricing(cfg: LanternConfig, n_parity: int = 3000, n_speed: int = 20_000) -> dict[str, Any]:
    cal = load_calendar(cfg.conventions.calendar_file, cfg.conventions.weekend_days)
    bdc, eom = cfg.conventions.maturity_bdc, cfg.conventions.end_of_month
    out: dict[str, Any] = {}
    try:
        from lantern.bench import oracle  # noqa: PLC0415 (QuantLib is dev-only)
    except ImportError:
        oracle = None  # type: ignore[assignment]
    rng = np.random.default_rng(20261204)
    if oracle is not None:
        terms, yields = random_bond_terms(rng, n_parity)
        cfs = [build_cashflows(t, cal, bdc, eom) for t in terms]
        settles = np.array(
            [
                int(cf.acc_start[0])
                + int(rng.random() * (int(cf.maturity) - 1 - int(cf.acc_start[0])))
                for cf in cfs
            ]
        )
        table = engine.CashflowTable.from_cashflows(cfs)
        batch = engine.prepare(table, np.arange(len(cfs)), settles)
        clean = engine.clean_from_yield(batch, np.array(yields))
        qcal = oracle.ql_calendar(cal)
        d_price, d_acc, d_yield = [], [], []
        for k, t in enumerate(terms):
            qb = oracle.ql_bond(t, qcal, bdc, eom)
            settle = from_days(int(settles[k]))
            qc, qa = oracle.ql_prices(qb, t, settle, yields[k])
            d_price.append(abs(clean[k] - qc))
            d_acc.append(abs(batch.accrued[k] - qa))
            if k < 500 and qc > 0:
                fs = scalar.flows(cfs[k], int(settles[k]))
                mine = scalar.yield_from_dirty(fs, qc + fs.accrued, 1e-14, 200, (-0.5, 5.0))
                d_yield.append(abs(mine - oracle.ql_yield(qb, t, settle, qc)))
        out["quantlib_parity"] = {
            "n_bonds": n_parity,
            "max_abs_clean_price_diff": float(max(d_price)),
            "max_abs_accrued_diff": float(max(d_acc)),
            "n_yield_checks": len(d_yield),
            "max_abs_yield_diff": float(max(d_yield)),
            "quantlib_version": oracle.QUANTLIB_VERSION,
        }
    else:
        out["quantlib_parity"] = {"available": False, "reason": "QuantLib not installed"}

    terms, yields = random_bond_terms(np.random.default_rng(7), n_speed)
    cfs = [build_cashflows(t, cal, bdc, eom) for t in terms]
    settles = np.array(
        [int(cf.acc_start[0]) + (int(cf.maturity) - int(cf.acc_start[0])) // 3 for cf in cfs]
    )
    y = np.array(yields)
    table = engine.CashflowTable.from_cashflows(cfs)
    batch, prep_s = _timed(lambda: engine.prepare(table, np.arange(n_speed), settles))
    clean_v, vec_price_s = _timed(lambda: engine.clean_from_yield(batch, y))
    _, vec_yield_s = _timed(
        lambda: engine.yield_from_dirty(
            batch,
            clean_v + batch.accrued,
            cfg.solver.yield_tol,
            cfg.solver.max_iter,
            cfg.solver.yield_bracket,
        )
    )
    m = min(n_speed, 3000)
    flowsets = [scalar.flows(cfs[k], int(settles[k])) for k in range(m)]
    _, sc_price_s = _timed(
        lambda: [scalar.clean_from_yield(fs, y[k]) for k, fs in enumerate(flowsets)]
    )
    _, sc_yield_s = _timed(
        lambda: [
            scalar.yield_from_dirty(
                fs,
                clean_v[k] + fs.accrued,
                cfg.solver.yield_tol,
                cfg.solver.max_iter,
                cfg.solver.yield_bracket,
            )
            for k, fs in enumerate(flowsets)
        ]
    )
    out["vectorised_vs_scalar"] = {
        "n_bonds": n_speed,
        "scalar_sample": m,
        "vectorised_prepare_s": prep_s,
        "price_from_yield": {
            "vectorised_us_per_bond": vec_price_s / n_speed * 1e6,
            "scalar_us_per_bond": sc_price_s / m * 1e6,
            "speedup": (sc_price_s / m) / (vec_price_s / n_speed),
        },
        "yield_from_price": {
            "vectorised_us_per_bond": vec_yield_s / n_speed * 1e6,
            "scalar_us_per_bond": sc_yield_s / m * 1e6,
            "speedup": (sc_yield_s / m) / (vec_yield_s / n_speed),
        },
    }
    return out


# ----- scale --------------------------------------------------------------------------------
def scale_tier(cfg: LanternConfig, tier: Tier, hyper: HyperValues, work: Path) -> dict[str, Any]:
    data, truth = work / tier.name / "data", work / tier.name / "truth"
    out_synth, synth_s = _timed(
        lambda: generate(cfg, n_bonds=tier.bonds, n_days=tier.days, seed=tier.seed)
    )
    write_output(out_synth, data, truth)
    ingest, ingest_s = _timed(lambda: load_market(data, cfg))
    fit, fit_s = _timed(lambda: fit_model(ingest, cfg, hyper=None if tier.mle else hyper))
    cost = filter_cost_single(fit)
    live, calib_s = _timed(lambda: live_calibration(fit))
    vals, value_s = _timed(lambda: value_universe(fit, live, comparables=False))
    n_cmp = min(len(vals), 2000)
    _, cmp_s = _timed(lambda: value_universe(fit, live, isins=vals["isin"].head(n_cmp).tolist()))
    m = out_synth.manifest
    days = len(np.unique(fit.data.day))
    result = {
        "bonds": int(m["n_bonds"]),
        "issuers": len(fit.structure.issuer_ids),
        "trades": int(m["n_trades"]),
        "trading_days": days,
        "dates": f"{m['first_date']} .. {m['last_date']}",
        "seed": tier.seed,
        "covariance": cfg.state_space.covariance_kind(len(fit.structure.issuer_ids)),
        "state_dim": int(fit.structure.dim),
        "hyperparameters": "estimated (MLE)" if tier.mle else "supplied from the sample fit",
        "synth_s": synth_s,
        "ingest_s": ingest_s,
        "fit_s": fit_s,
        "fit_timings_s": fit.timings,
        "filter_pass_s": cost["pass_s"],
        "filter_per_trade_us": cost["pass_s"] / max(fit.data.n, 1) * 1e6,
        "filter_per_day_ms": cost["pass_s"] / days * 1e3,
        "curve_per_day_ms": fit.timings["curve"] / days * 1e3,
        "calibration_s": calib_s,
        "valued_bonds": len(vals),
        "valuation_s": value_s,
        "valuation_bonds_per_s": len(vals) / value_s,
        "valuation_with_comparables_per_bond_ms": cmp_s / n_cmp * 1e3,
        "daily_update_s": (cost["pass_s"] + fit.timings["curve"]) / days + value_s,
    }
    shutil.rmtree(work / tier.name, ignore_errors=True)
    log.info("tier %s: %s", tier.name, {k: result[k] for k in ("bonds", "fit_s", "valuation_s")})
    return result


def filter_cost_single(fit: ModelFit) -> dict[str, float]:
    ss = fit.cfg.state_space
    kind = ss.covariance_kind(len(fit.structure.issuer_ids))
    _, sec = _timed(
        lambda: run_filter(
            fit.data,
            fit.estimate.hyper,
            fit.noise,
            ss.robust,
            fit.market_mean,
            psd_check_every=ss.psd_check_every,
            vol_scaling=ss.market_vol_scaling,
            covariance=kind,
        )
    )
    return {"pass_s": sec}


# ----- fresh markets ------------------------------------------------------------------------
def fresh_market(cfg: LanternConfig, seed: int, work: Path) -> dict[str, Any]:
    """Backtest on a newly simulated sample-sized market with the frozen configuration."""
    data, truth = work / f"fresh_{seed}" / "data", work / f"fresh_{seed}" / "truth"
    write_output(generate(cfg, seed=seed), data, truth)
    res = run_pipeline(cfg, data, truth, ablations=False, stress=False)
    bt = res.results["backtest"]
    methods = {}
    for name in FRESH_METHODS:
        m = bt["methods"][name]
        methods[name] = {
            "mae_bps": m["spread"]["mae"],
            "mae_vs_truth_bps": m.get("spread_vs_truth", {}).get("mae"),
            "coverage_90": m["coverage"]["0.90"],
            "width_90_bps": m["mean_width_bps"]["0.90"],
            "crps_bps": m.get("crps_bps"),
        }
    shutil.rmtree(work / f"fresh_{seed}", ignore_errors=True)
    return {"seed": seed, "n_test": bt["n_test"], "methods": methods}


def fresh_summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-method means over the fresh markets (coverage pooled over all test trades)."""
    out: dict[str, Any] = {}
    for name in FRESH_METHODS:
        rows = [r["methods"][name] for r in runs]
        covered = sum(r["coverage_90"]["covered"] for r in rows)
        n = sum(r["coverage_90"]["n"] for r in rows)
        crps = [r["crps_bps"] for r in rows if r["crps_bps"] is not None]
        truth = [r["mae_vs_truth_bps"] for r in rows if r["mae_vs_truth_bps"] is not None]
        out[name] = {
            "mae_bps": float(np.mean([r["mae_bps"] for r in rows])),
            "mae_vs_truth_bps": float(np.mean(truth)) if truth else None,
            "coverage_90": covered / n,
            "width_90_bps": float(np.mean([r["width_90_bps"] for r in rows])),
            "crps_bps": float(np.mean(crps)) if crps else None,
        }
    return out


# ----- driver -------------------------------------------------------------------------------
def run_bench(
    cfg: LanternConfig,
    data_dir: Path,
    truth_dir: Path | None,
    *,
    tiers: tuple[Tier, ...] = TIERS,
    fresh_seeds: tuple[int, ...] = FRESH_SEEDS,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = run_pipeline(cfg, data_dir, truth_dir)
    results: dict[str, Any] = {
        "environment": environment(),
        "model_quality": model_quality(res),
        "latency": latency(res.fit, res.live),
        "filter": filter_cost(res.fit),
        "pricing": pricing(cfg),
    }
    work = Path(tempfile.mkdtemp(prefix="lantern-bench-"))
    try:
        runs = [fresh_market(cfg, seed, work) for seed in fresh_seeds]
        results["fresh"] = {"runs": runs, "summary": fresh_summary(runs)} if runs else {}
        results["scale"] = {t.name: scale_tier(cfg, t, res.fit.estimate.hyper, work) for t in tiers}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    results["bench_seconds"] = time.perf_counter() - t0
    return json_safe(results)  # type: ignore[no-any-return]
