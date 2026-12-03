"""Configuration schema.

Every convention, threshold and hyperparameter bound lives in YAML (``config/default.yaml``).
The schema below has no defaults on purpose: a config file that omits a field is rejected,
so no numeric choice can hide in Python code.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from lantern.core.errors import ConfigError

DayCountName = Literal["ACT/ACT-ICMA", "ACT/365F", "ACT/360", "30/360", "30E/360"]
BdcName = Literal["following", "modified_following", "preceding", "unadjusted"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RunConfig(_Strict):
    model_version: str
    seed: int
    timezone: str
    reference_notional_cr: float = Field(gt=0)


class ConventionsConfig(_Strict):
    default_day_count: DayCountName
    default_frequency: Literal[0, 1, 2, 4, 12]
    default_bdc: BdcName
    maturity_bdc: BdcName
    weekend_days: list[int]
    end_of_month: bool
    settlement_days: int = Field(ge=0, le=5)
    zero_coupon_compounding: Literal[1, 2, 4, 12]
    face_value: float = Field(gt=0)
    calendar_file: str


class SolverConfig(_Strict):
    yield_tol: float = Field(gt=0)
    spread_tol: float = Field(gt=0)
    max_iter: int = Field(gt=0)
    yield_bracket: tuple[float, float]
    spread_bracket: tuple[float, float]


class RatingsConfig(_Strict):
    scale: list[str]
    buckets: dict[str, list[str]]
    aliases: dict[str, str]

    @model_validator(mode="after")
    def _buckets_cover_scale(self) -> RatingsConfig:
        covered = [r for members in self.buckets.values() for r in members]
        if sorted(covered) != sorted(self.scale):
            raise ValueError("rating buckets must partition the rating scale exactly")
        order = {r: i for i, r in enumerate(self.scale)}
        last = -1
        for members in self.buckets.values():
            idx = sorted(order[r] for r in members)
            if idx[0] <= last or idx != list(range(idx[0], idx[-1] + 1)):
                raise ValueError("rating buckets must be contiguous and listed best to worst")
            last = idx[-1]
        return self


class IngestConfig(_Strict):
    max_abs_yield: float = Field(gt=0)
    min_clean_price: float = Field(gt=0)
    max_clean_price: float = Field(gt=0)
    max_coupon_rate: float = Field(gt=0)
    quarantine_file: str
    price_yield_conflict: float = Field(gt=0)
    default_sector: str
    default_seniority: Literal["senior", "subordinated"]
    default_secured: bool
    default_issue_size_cr: float = Field(gt=0)
    default_notional_cr: float = Field(gt=0)
    default_agency: str
    column_aliases: dict[str, list[str]]


class LanternConfig(_Strict):
    run: RunConfig
    conventions: ConventionsConfig
    solver: SolverConfig
    ratings: RatingsConfig
    ingest: IngestConfig

    def hash(self) -> str:
        """Stable short hash of the full configuration, recorded on every valuation."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> LanternConfig:
    """Load and validate a YAML configuration, optionally deep-merging overrides."""
    file = Path(path)
    if not file.is_file():
        raise ConfigError(f"config file not found: {file}")
    try:
        raw = yaml.safe_load(file.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"config file {file} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"config file {file} must contain a mapping at top level")
    if overrides:
        raw = _deep_merge(raw, overrides)
    try:
        return LanternConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration in {file}:\n{exc}") from exc
