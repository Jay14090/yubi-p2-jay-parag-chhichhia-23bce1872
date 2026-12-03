"""File readers and column-name normalisation."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from lantern.core.errors import DataError

SUFFIXES = (".csv", ".parquet", ".pq", ".jsonl", ".json", ".ndjson")


def read_table(path: Path) -> pd.DataFrame:
    """Read a CSV, Parquet or JSON-lines file into a frame of raw values."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            return pd.read_csv(
                path,
                comment="#",
                dtype=str,
                keep_default_na=False,
                na_values=["", "NA", "NaN", "null", "None"],
            )
        if suffix in (".parquet", ".pq"):
            return pd.read_parquet(path)
        if suffix in (".jsonl", ".json", ".ndjson"):
            return pd.read_json(path, lines=True, dtype=False)
    except (ValueError, OSError) as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc
    raise DataError(f"unsupported file type {path.suffix!r} for {path}")


def find_table(directory: Path, stem: str) -> Path | None:
    """Locate ``<stem>.<ext>`` in a directory for any supported extension."""
    for suffix in SUFFIXES:
        candidate = directory / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def canonical(name: str) -> str:
    """Lower-case, trim, and join words with underscores: 'Coupon (%)' -> 'coupon_(%)'."""
    text = re.sub(r"\s+", "_", str(name).strip().lower())
    return re.sub(r"[^a-z0-9_%()]", "", text)


def normalise_columns(
    frame: pd.DataFrame, aliases: dict[str, list[str]]
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Rename recognised columns to their canonical names.

    Returns the renamed frame and a map ``canonical -> original header`` for the columns that
    were renamed. Unknown extra columns are kept untouched and later ignored.
    """
    lookup = {canonical(a): target for target, names in aliases.items() for a in names}
    renames: dict[str, str] = {}
    taken: set[str] = set()
    for col in frame.columns:
        target = lookup.get(canonical(col), canonical(col))
        if target in taken:
            continue
        taken.add(target)
        renames[col] = target
    out = frame[list(renames)].rename(columns=renames)
    origin = {v: k for k, v in renames.items() if canonical(k) != v or k != v}
    return out, origin
