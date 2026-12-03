"""Command-line interface."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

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


def main() -> None:
    app()


if __name__ == "__main__":
    main()
