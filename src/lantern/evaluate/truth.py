"""Hidden ground truth of synthetic markets. Evaluation only: inference never imports this
(enforced by the INV-13 test)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_trade_truth(truth_dir: str | Path) -> pd.DataFrame | None:
    """True latent spreads per trade id, or None when the directory has no truth."""
    path = Path(truth_dir) / "trades_truth.parquet"
    if not path.is_file():
        return None
    frame = pd.read_parquet(path)
    frame["trade_id"] = frame["trade_id"].astype(str)
    return frame


def load_showcase_truth(truth_dir: str | Path) -> pd.DataFrame | None:
    path = Path(truth_dir) / "showcase_truth.parquet"
    return pd.read_parquet(path) if path.is_file() else None
