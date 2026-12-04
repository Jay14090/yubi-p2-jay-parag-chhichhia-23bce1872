"""Build the static HTML report from a run: universe, drill-downs, calibration, stress,
synthetic sanity checks and run metadata. Every chart is inline SVG; nothing is fetched."""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape
from scipy.stats import norm

from lantern.app import RunResult
from lantern.core.dates import from_days
from lantern.report.svg import PALETTE, Band, Bars, Chart, Line, Points, Rule

UNIVERSE_COLUMNS = (
    "isin",
    "issuer_id",
    "sector",
    "rating",
    "clean_price",
    "ytm",
    "z_spread_bps",
    "spread_lo_90",
    "spread_hi_90",
    "price_lo_90",
    "price_hi_90",
    "confidence_grade",
    "staleness_days",
    "effective_observations",
    "method_flags",
)
GAUSS = {0.80: norm.ppf(0.90), 0.90: norm.ppf(0.95), 0.95: norm.ppf(0.975)}


def _fmt(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _drilldown(res: RunResult, isin: str, rows: list[tuple[int, float, float]]) -> dict[str, Any]:
    fit = res.fit
    days = np.array([r[0] for r in rows], dtype=float)
    mean = np.array([r[1] for r in rows])
    ref_var = fit.noise.variance(np.array([res.cfg.run.reference_notional_cr]))[0]
    sd = np.sqrt(np.array([r[2] for r in rows]) + ref_var)
    t0 = float(days.min()) if len(days) else 0.0
    x = (days - t0) / 365.25
    chart = Chart(
        width=760,
        height=320,
        title=f"{isin}: spread (bps), model bands",
        x_label=f"years since {from_days(int(t0)) if len(days) else ''}",
        y_label="z-spread (bps)",
    )
    for (_level, z), opacity in zip(
        sorted(GAUSS.items(), reverse=True), (0.12, 0.18, 0.26), strict=True
    ):
        chart.add(Band(x, mean - z * sd, mean + z * sd, PALETTE[0], opacity))
    chart.add(Line(x, mean, PALETTE[0]), "filter mean")
    if res.truth_showcase is not None:
        tr = res.truth_showcase[res.truth_showcase["isin"] == isin]
        if not tr.empty:
            td = np.array(
                [(pd.Timestamp(d).date() - from_days(0)).days for d in tr["date"]], dtype=float
            )
            keep = (td >= t0) & (td <= days.max())
            chart.add(
                Line(
                    (td[keep] - t0) / 365.25,
                    tr["true_z_bps"].to_numpy()[keep],
                    PALETTE[2],
                    dash=True,
                ),
                "true latent (synthetic)",
            )
    trades = fit.trades[fit.trades["isin"] == isin]
    if not trades.empty:
        size = np.sqrt(trades["size_cr"].to_numpy()) * 1.2 + 1.5
        chart.add(
            Points(
                (trades["day"].to_numpy() - t0) / 365.25,
                trades["z_bps"].to_numpy(),
                PALETTE[1],
                np.minimum(size, 9.0),
            ),
            "trades (size = notional)",
        )
    issuer = fit.bonds.loc[isin, "issuer_id"]
    acts = fit.data.ratings[fit.data.ratings["issuer_id"] == issuer]
    for _, a in acts.iterrows():
        if len(days) and t0 <= a["day"] <= days.max():
            chart.add(
                Rule(
                    x=(a["day"] - t0) / 365.25,
                    color="#7c3aed",
                    label=f"{a['old_rating']} to {a['new_rating']}",
                )
            )
    val = res.valuations[res.valuations["isin"] == isin]
    decomposition, comparables, summary = "", [], {}
    if not val.empty:
        v = val.iloc[0]
        parts = ["market", "sector", "issuer", "bond", "ml"]
        values = [float(v[f"driver_{p}_bps"]) for p in parts]
        decomposition = (
            Chart(width=420, height=220, title="Spread decomposition (bps)", x_labels=parts)
            .add(Bars(values, PALETTE[4]))
            .render()
        )
        comparables = json.loads(v["comparables"])
        summary = {
            k: _fmt(v[k])
            for k in (
                "clean_price",
                "z_spread_bps",
                "spread_lo_90",
                "spread_hi_90",
                "price_lo_90",
                "price_hi_90",
                "confidence_grade",
                "staleness_days",
                "effective_observations",
                "method_flags",
            )
        }
    return {
        "isin": isin,
        "chart": chart.render(),
        "decomposition": decomposition,
        "comparables": comparables,
        "summary": summary,
        "issuer": issuer,
        "rating": fit.bonds.loc[isin, "rating"],
    }


def _calibration_charts(results: dict[str, Any]) -> dict[str, str]:
    bt = results["backtest"]
    cc = bt["calibration_curve"]
    curve = Chart(
        width=420,
        height=320,
        title="Calibration curve (test block)",
        x_label="nominal level",
        y_label="empirical coverage",
    )
    curve.add(Line(cc["levels"], cc["levels"], "#9ca3af", dash=True), "ideal")
    curve.add(Line(cc["levels"], cc["static"], PALETTE[1]), "static")
    curve.add(Line(cc["levels"], cc["mondrian"], PALETTE[0]), "Mondrian")
    pit = bt["methods"]["lantern_mondrian"].get("pit_histogram", [])
    pit_chart = Chart(
        width=420,
        height=260,
        title="PIT histogram (Mondrian)",
        x_labels=[f"{i / 10:.1f}" for i in range(10)],
        y_label="share",
    )
    pit_chart.add(Bars(pit, PALETTE[0])).add(Rule(y=0.1))
    bands = list(bt["methods"]["lantern_mondrian"]["by_staleness"])
    width = Chart(
        width=520,
        height=280,
        title="90% interval width vs staleness",
        x_labels=bands,
        y_label="mean width (bps)",
    )
    for k, (name, label) in enumerate(
        (("lantern_static", "static"), ("lantern_mondrian", "Mondrian"), ("lantern_aci", "ACI"))
    ):
        vals = [bt["methods"][name]["by_staleness"][b]["mean_width_bps"] for b in bands]
        width.add(
            Bars(
                [v if v is not None else float("nan") for v in vals],
                PALETTE[k],
                offset=(k - 1) * 0.27,
                bar_width=0.25,
            ),
            label,
        )
    cov = Chart(
        width=520,
        height=280,
        title="90% coverage by staleness band",
        x_labels=bands,
        y_label="coverage",
    )
    for k, (name, label) in enumerate(
        (("lantern_static", "static"), ("lantern_mondrian", "Mondrian"), ("lantern_aci", "ACI"))
    ):
        vals = [bt["methods"][name]["by_staleness"][b]["coverage"] for b in bands]
        cov.add(
            Bars(
                [v if v is not None else float("nan") for v in vals],
                PALETTE[k],
                offset=(k - 1) * 0.27,
                bar_width=0.25,
            ),
            label,
        )
    cov.add(Rule(y=0.9))
    path = bt["aci_level_path"]
    aci = Chart(
        width=520,
        height=240,
        title="ACI level for the 90% interval",
        x_label="test-block trading day",
        y_label="adaptive level",
    )
    aci.add(Line(list(range(len(path["level"]))), path["level"], PALETTE[2])).add(Rule(y=0.9))
    return {
        "curve": curve.render(),
        "pit": pit_chart.render(),
        "width": width.render(),
        "coverage": cov.render(),
        "aci": aci.render(),
    }


def _stress_charts(results: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for name, r in results.get("stress", {}).items():
        weeks = r["weekly_coverage_90"]
        chart = Chart(
            width=520,
            height=240,
            title=f"{name}: weekly 90% coverage after shock",
            x_label="weeks after start",
            y_label="coverage",
        )
        xs = [w["week"] for w in weeks]
        chart.add(Line(xs, [w["static"] for w in weeks], PALETTE[1]), "static (Mondrian)")
        chart.add(Line(xs, [w["adaptive"] for w in weeks], PALETTE[0]), "adaptive (ACI)")
        base = [w.get("base_static") for w in weeks]
        chart.add(
            Line(xs, [b if b is not None else float("nan") for b in base], "#9ca3af", dash=True),
            "static, no stress",
        )
        chart.add(Rule(y=0.9))
        out.append({"name": name, "chart": chart.render(), "result": r})
    return out


def _sanity_charts(res: RunResult) -> dict[str, str]:
    fit, charts = res.fit, {}
    hist = fit.history
    days = np.array(hist.days, dtype=float)
    rmse = Chart(
        width=520,
        height=240,
        title="Risk-free curve fit RMSE",
        x_label="years from first curve date",
        y_label="RMSE (bps)",
    )
    rmse.add(Line((days - days[0]) / 365.25, [f.rmse_bps for f in hist.fits], PALETTE[0]))
    charts["curve_rmse"] = rmse.render()
    counts = fit.trades["bond"].value_counts().to_numpy()
    edges = [1, 2, 5, 10, 20, 50, 100, 200, 500, 10**9]
    hist_counts = [int(((counts >= a) & (counts < b)).sum()) for a, b in pairwise(edges)]
    labels = [f"{a}-{b - 1}" if b < 10**9 else f"{a}+" for a, b in pairwise(edges)]
    act = Chart(
        width=520,
        height=240,
        title="Trades per bond (heavy-tailed activity)",
        x_labels=labels,
        y_label="bonds",
    )
    act.add(Bars(hist_counts, PALETTE[3]))
    charts["activity"] = act.render()
    q = np.geomspace(0.01, 100, 60)
    noise = Chart(
        width=420,
        height=240,
        title="Fitted observation noise sd",
        x_label="log10 trade size (crore)",
        y_label="sd (bps)",
    )
    noise.add(Line(np.log10(q), np.sqrt(fit.noise.variance(q)), PALETTE[1]))
    charts["noise"] = noise.render()
    if res.truth_trades is not None:
        test = res.backtest.test.merge(
            res.truth_trades[["trade_id", "true_z_bps"]], on="trade_id", how="left"
        )
        sample = test.sample(min(len(test), 1500), random_state=0)
        lo = float(np.nanmin(sample["true_z_bps"]))
        hi = float(np.nanpercentile(sample["true_z_bps"], 99.5))
        sc = Chart(
            width=420,
            height=360,
            title="Test trades: estimate vs true latent spread",
            x_label="true latent (bps)",
            y_label="Lantern estimate (bps)",
        )
        sc.add(Line([lo, hi], [lo, hi], "#9ca3af", dash=True))
        keep = sample["true_z_bps"] <= hi
        sc.add(
            Points(
                sample.loc[keep, "true_z_bps"].to_numpy(),
                sample.loc[keep, "pred_bps"].to_numpy(),
                PALETTE[0],
                opacity=0.35,
            )
        )
        charts["truth_scatter"] = sc.render()
    return charts


def build_context(res: RunResult) -> dict[str, Any]:
    results = res.results
    universe = res.valuations[list(UNIVERSE_COLUMNS)].copy()
    rows = [
        [_fmt(v, 4) if isinstance(v, float) else str(v) for v in r]
        for r in universe.itertuples(index=False)
    ]
    drill = [
        _drilldown(res, isin, rows_)
        for isin, rows_ in sorted(res.tracked.items())
        if isin in set(res.valuations["isin"])
    ]
    return {
        "results": results,
        "meta": results["meta"],
        "bt": results["backtest"],
        "universe_columns": UNIVERSE_COLUMNS,
        "universe_rows": rows,
        "drilldowns": drill,
        "calibration": _calibration_charts(results),
        "stress": _stress_charts(results),
        "sanity": _sanity_charts(res),
        "fmt": _fmt,
        "has_truth": res.truth_trades is not None,
        "config_yaml": json.dumps(res.cfg.model_dump(mode="json"), indent=1),
    }


def render(res: RunResult) -> str:
    env = Environment(
        loader=PackageLoader("lantern.report", "templates"),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template("report.html.j2").render(**build_context(res))


def write_report(res: RunResult, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(res), encoding="utf-8")
    return path
