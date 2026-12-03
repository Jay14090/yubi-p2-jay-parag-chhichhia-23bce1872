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


def main() -> None:
    app()


if __name__ == "__main__":
    main()
