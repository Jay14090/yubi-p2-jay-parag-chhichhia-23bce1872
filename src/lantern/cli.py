"""Command-line interface."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from lantern.core.config import load_config
from lantern.core.errors import LanternError

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Lantern valuation engine")
config_app = typer.Typer(no_args_is_help=True, help="Configuration utilities")
app.add_typer(config_app, name="config")
console = Console()

CONFIG_OPTION = typer.Option(Path("config/default.yaml"), "--config", "-c", help="YAML config")


@config_app.command("validate")
def config_validate(config: Path = CONFIG_OPTION) -> None:
    """Validate a configuration file and print its hash."""
    try:
        cfg = load_config(config)
    except LanternError as exc:
        console.print(f"[red]invalid:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"valid  config_hash={cfg.hash()}  model_version={cfg.run.model_version}")


@app.command()
def synth(
    bonds: int | None = typer.Option(None, help="number of bonds (default: config)"),
    issuers: int | None = typer.Option(None, help="number of issuers (default: scaled)"),
    days: int | None = typer.Option(None, help="business days to simulate"),
    seed: int | None = typer.Option(None, help="random seed (default: config run.seed)"),
    out: Path = typer.Option(Path("data/synth"), help="directory for public files"),
    truth: Path | None = typer.Option(None, help="directory for hidden truth"),
    config: Path = CONFIG_OPTION,
) -> None:
    """Simulate a synthetic market with hidden ground truth."""
    from lantern.synth import generate, write_output

    cfg = load_config(config)
    result = generate(cfg, n_bonds=bonds, n_issuers=issuers, n_days=days, seed=seed)
    truth_dir = truth if truth is not None else out.parent / "truth" / out.name
    write_output(result, out, truth_dir)
    m = result.manifest
    console.print(
        f"wrote {m['n_bonds']} bonds, {m['n_trades']} trades, {m['n_rating_actions']} rating "
        f"actions ({m['first_date']} .. {m['last_date']}) to {out}; truth in {truth_dir}"
    )


DATA_OPTION = typer.Option(Path("data/sample"), "--data", "-d", help="market data directory")
TRUTH_OPTION = typer.Option(
    Path("data/truth/sample"), "--truth", help="hidden truth (synthetic data only; optional)"
)
OUT_OPTION = typer.Option(Path("out"), "--out", "-o", help="output directory")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _truth_or_none(truth: Path | None) -> Path | None:
    return truth if truth is not None and truth.is_dir() else None


def _summary_table(results: dict[str, Any]) -> Table:
    bt = results["backtest"]
    table = Table(
        title=f"Walk-forward test block: {bt['n_test']} trades, "
        f"{bt['n_calibration']} calibration scores"
    )
    for col in (
        "method",
        "MAE bps",
        "MAE vs truth",
        "cov 80",
        "cov 90",
        "cov 95",
        "width 90",
        "CRPS",
    ):
        table.add_column(col, justify="right" if col != "method" else "left")
    for name, m in bt["methods"].items():
        truth = m.get("spread_vs_truth", {}).get("mae")
        cov = m["coverage"]
        table.add_row(
            name,
            f"{m['spread']['mae']:.2f}",
            "-" if truth is None else f"{truth:.2f}",
            *(f"{cov[k]['coverage']:.3f}" for k in ("0.80", "0.90", "0.95")),
            f"{m['mean_width_bps']['0.90']:.1f}",
            "-" if m.get("crps_bps") is None else f"{m['crps_bps']:.2f}",
        )
    return table


@app.command()
def run(
    data: Path = DATA_OPTION,
    truth: Path | None = TRUTH_OPTION,
    out: Path = OUT_OPTION,
    config: Path = CONFIG_OPTION,
    stress: bool = typer.Option(True, help="run the stress scenarios"),
    ablations: bool = typer.Option(True, help="run the model ablations"),
    report: bool = typer.Option(True, help="write the HTML report"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Demo: load data, fit, walk-forward evaluate, value the universe, write the report."""
    from lantern.app import run_pipeline, write_outputs

    _setup_logging(verbose)
    started = time.perf_counter()
    try:
        cfg = load_config(config)
        res = run_pipeline(cfg, data, _truth_or_none(truth), ablations=ablations, stress=stress)
        paths = write_outputs(res, out)
        if report:
            from lantern.report.html import write_report

            paths["report"] = write_report(res, out / "report.html")
    except LanternError as exc:
        console.print(f"[red]error:[/red] {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1) from exc
    console.print(_summary_table(res.results))
    meta, val = res.results["meta"], res.results["valuation"]
    console.print(
        f"valued {val['n']} bonds as of {val['as_of']}  grades {val['grades']}  "
        f"live levels {[round(x, 3) for x in res.results['live_levels']]}"
    )
    console.print(
        f"data {meta['first_trade_date']} .. {meta['last_trade_date']}, {meta['n_bonds']} bonds, "
        f"{meta['n_trades']} trades, {meta['n_quarantined']} quarantined; "
        f"config {meta['config_hash']}"
    )
    for name, path in paths.items():
        console.print(f"  {name:11s} {path}")
    console.print(f"finished in {time.perf_counter() - started:.1f} s")


@app.command()
def value(
    as_of: str | None = typer.Option(None, "--as-of", help="valuation date (default: last trade)"),
    isin: list[str] | None = typer.Option(None, "--isin", help="value only these ISINs"),
    data: Path = DATA_OPTION,
    out: Path | None = typer.Option(None, "--out", "-o", help="CSV path (default: print)"),
    config: Path = CONFIG_OPTION,
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Value the universe (or some ISINs) as of a date, using only data known by then."""
    from lantern.core.dates import parse_date, to_days
    from lantern.ingest.adapters import load_market
    from lantern.valuation import value_as_of

    _setup_logging(verbose)
    try:
        cfg = load_config(config)
        ingest = load_market(data, cfg)
        day = (
            int(ingest.market.trades["day"].max()) if as_of is None else to_days(parse_date(as_of))
        )
        frame = value_as_of(ingest, cfg, day, isin or None)
    except LanternError as exc:
        console.print(f"[red]error:[/red] {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1) from exc
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, index=False, float_format="%.10g")
        console.print(f"wrote {len(frame)} valuations to {out}")
        return
    cols = [
        "isin",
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
    ]
    table = Table(title=f"Valuations as of {frame['as_of'].iloc[0]}")
    for col in cols:
        table.add_column(col)
    for _, row in frame.head(50).iterrows():
        table.add_row(
            *(f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c]) for c in cols)
        )
    console.print(table)
    if len(frame) > 50:
        console.print(f"... {len(frame) - 50} more rows; use --out to write them all")


@app.command()
def backtest(
    data: Path = DATA_OPTION,
    truth: Path | None = TRUTH_OPTION,
    out: Path = OUT_OPTION,
    config: Path = CONFIG_OPTION,
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Full walk-forward evaluation with baselines and ablations (no stress, no report)."""
    from lantern.app import run_pipeline, write_outputs

    _setup_logging(verbose)
    try:
        res = run_pipeline(load_config(config), data, _truth_or_none(truth), stress=False)
        write_outputs(res, out)
    except LanternError as exc:
        console.print(f"[red]error:[/red] {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1) from exc
    console.print(_summary_table(res.results))


@app.command()
def stress(
    scenario: str = typer.Option(
        "all", help="rate_shock|rate_twist|credit_event|sector_stress|liquidity_drought|all"
    ),
    data: Path = DATA_OPTION,
    out: Path = OUT_OPTION,
    config: Path = CONFIG_OPTION,
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run stress scenarios and compare static and adaptive conformal coverage."""
    from lantern.app import json_safe
    from lantern.evaluate.backtest import run_backtest
    from lantern.evaluate.stress import SCENARIOS, run_scenario
    from lantern.ingest.adapters import load_market
    from lantern.model.pipeline import fit_model

    _setup_logging(verbose)
    names = SCENARIOS if scenario == "all" else (scenario,)
    try:
        cfg = load_config(config)
        ingest = load_market(data, cfg)
        base = fit_model(ingest, cfg)
        base_bt = run_backtest(base)
        results = {n: run_scenario(ingest, cfg, base, n, base_bt) for n in names}
    except (LanternError, ValueError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    out.mkdir(parents=True, exist_ok=True)
    (out / "stress.json").write_text(json.dumps(json_safe(results), indent=2), encoding="utf-8")
    table = Table(title="Stress: coverage of 90% intervals after the shock")
    for col in ("scenario", "static", "adaptive (ACI)", "static width", "ACI width"):
        table.add_column(col)
    for n, r in results.items():
        s, a = r["lantern_mondrian"], r["lantern_aci"]
        table.add_row(
            n,
            f"{s['post_coverage_90']['coverage']:.3f}",
            f"{a['post_coverage_90']['coverage']:.3f}",
            f"{s['post_mean_width_90']:.1f}",
            f"{a['post_mean_width_90']:.1f}",
        )
    console.print(table)
    console.print(f"wrote {out / 'stress.json'}")


@app.command()
def bench(
    data: Path = DATA_OPTION,
    truth: Path | None = TRUTH_OPTION,
    out: Path = typer.Option(Path("bench"), help="directory for results.json and results.md"),
    quick: bool = typer.Option(False, help="small scale tiers only (1k and 5k bonds)"),
    config: Path = CONFIG_OPTION,
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Measure accuracy, calibration, latency, filter cost, pricing parity and scale."""
    from lantern.app import json_safe
    from lantern.bench.harness import QUICK_TIERS, TIERS, run_bench
    from lantern.bench.markdown import render

    _setup_logging(verbose)
    t0 = time.perf_counter()
    try:
        cfg = load_config(config)
        results = run_bench(cfg, data, _truth_or_none(truth), tiers=QUICK_TIERS if quick else TIERS)
    except LanternError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(json_safe(results), indent=2) + "\n", encoding="utf-8"
    )
    (out / "results.md").write_text(render(results), encoding="utf-8")
    console.print(
        f"wrote {out / 'results.json'} and {out / 'results.md'} in {time.perf_counter() - t0:.0f} s"
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
