"""Configuration schema.

Every convention, threshold and hyperparameter bound lives in YAML (``config/default.yaml``).
The schema below has no defaults on purpose: a config file that omits a field is rejected,
so no numeric choice can hide in Python code.
"""

from __future__ import annotations

import hashlib
import json
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np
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


class CurveConfig(_Strict):
    quote_type: Literal["par", "zero"]
    quote_frequency: Literal[1, 2, 4]
    tau_bounds: tuple[float, float]
    min_tau_gap: float = Field(ge=0)
    max_condition: float = Field(gt=1)
    max_rmse_bps: float = Field(gt=0)
    noise_floor_bps: float = Field(gt=0)
    min_quotes_nss: int = Field(ge=6)
    min_quotes_ns: int = Field(ge=4)
    max_tenor_check: float = Field(gt=0)
    on_failure: Literal["carry_forward", "raise"]
    gradient_step: float = Field(gt=0)
    refit_taus_every: int = Field(gt=0)
    refit_rmse_bps: float = Field(gt=0)
    max_gauss_newton: int = Field(gt=0)


class HyperValues(_Strict):
    q_market: float = Field(gt=0)
    q_sector: float = Field(gt=0)
    q_issuer: float = Field(gt=0)
    q_bond: float = Field(ge=0)
    p0_market: float = Field(gt=0)
    p0_sector: float = Field(gt=0)
    p0_issuer: float = Field(gt=0)
    p0_bond: float = Field(gt=0)
    rating_shock: float = Field(ge=0)


class NoiseConfig(_Strict):
    min_pairs: int = Field(gt=0)
    init: tuple[float, float, float]
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


class RobustConfig(_Strict):
    huber_k: float = Field(gt=0)
    gate_k: float = Field(gt=0)


class StateSpaceConfig(_Strict):
    tenor_nodes: list[float]
    init_days: int = Field(gt=0)
    burn_in_days: int = Field(ge=0)
    hyper_init: HyperValues
    hyper_bounds: dict[str, tuple[float, float]]
    estimate: list[str]
    mle_max_iter: int = Field(ge=0)
    mle_window_days: int = Field(gt=0)
    noise: NoiseConfig
    robust: RobustConfig
    psd_check_every: int = Field(gt=0)
    market_vol_scaling: Literal["level", "none"] = "level"
    covariance: Literal["dense", "factor", "auto"] = "auto"
    factor_above_issuers: int = Field(default=600, ge=0)

    def covariance_kind(self, n_issuers: int) -> str:
        """``auto`` keeps the exact dense covariance up to ``factor_above_issuers``."""
        if self.covariance != "auto":
            return self.covariance
        return "factor" if n_issuers > self.factor_above_issuers else "dense"

    @model_validator(mode="after")
    def _check(self) -> StateSpaceConfig:
        nodes = self.tenor_nodes
        if len(nodes) < 2 or nodes[0] <= 0 or any(b <= a for a, b in pairwise(nodes)):
            raise ValueError("tenor_nodes must be at least two strictly increasing positive tenors")
        unknown = set(self.estimate) - set(HyperValues.model_fields)
        if unknown:
            raise ValueError(f"unknown hyperparameters to estimate: {sorted(unknown)}")
        missing = set(self.estimate) - set(self.hyper_bounds)
        if missing:
            raise ValueError(f"estimated hyperparameters need bounds: {sorted(missing)}")
        for name, (lo, hi) in self.hyper_bounds.items():
            if not 0 < lo < hi:
                raise ValueError(f"hyper_bounds.{name} must satisfy 0 < lower < upper")
            init = getattr(self.hyper_init, name, None)
            if name in self.estimate and init is not None and not lo <= init <= hi:
                raise ValueError(f"hyper_init.{name}={init} lies outside hyper_bounds {lo, hi}")
        if self.burn_in_days < self.init_days:
            raise ValueError("burn_in_days must be at least init_days")
        if self.robust.gate_k <= self.robust.huber_k:
            raise ValueError("robust.gate_k must exceed robust.huber_k")
        return self


class SplitsConfig(_Strict):
    train_frac: float = Field(gt=0, lt=1)
    calib_frac: float = Field(gt=0, lt=1)
    purge_days: int = Field(ge=0)
    cold_start_issuer_frac: float = Field(ge=0, lt=0.5)
    cold_start_seed: int

    @model_validator(mode="after")
    def _check(self) -> SplitsConfig:
        if self.train_frac + self.calib_frac >= 1:
            raise ValueError("train_frac + calib_frac must leave a test block")
        return self


class BoosterConfig(_Strict):
    max_iter: int = Field(gt=0)
    learning_rate: float = Field(gt=0, le=1)
    max_leaf_nodes: int = Field(ge=2)
    min_samples_leaf: int = Field(gt=0)
    l2_regularization: float = Field(ge=0)
    loss: Literal["absolute_error", "squared_error"]
    winsorize: float = Field(ge=0, lt=0.5)
    monotone: dict[str, Literal[-1, 0, 1]]

    @model_validator(mode="after")
    def _check(self) -> BoosterConfig:
        # scikit-learn refits leaf values for absolute_error after growing each tree,
        # without the monotone constraint; the result is not monotone (audit log #5).
        if self.loss != "squared_error" and any(self.monotone.values()):
            raise ValueError("monotone constraints require loss: squared_error")
        return self


class ScaleBoosterConfig(BoosterConfig):
    floor_ratio: float = Field(gt=0, le=1)


class MLConfig(_Strict):
    prior: BoosterConfig
    scale: ScaleBoosterConfig
    random_state: int


class ACIConfig(_Strict):
    gamma: float = Field(gt=0, lt=1)
    max_level: float = Field(gt=0, lt=1)
    min_level: float = Field(gt=0, lt=1)


class GradeRule(_Strict):
    grade: str
    max_width_bps: float = Field(gt=0)
    min_effective_obs: float = Field(ge=0)


class FlagConfig(_Strict):
    own_recent_days: int = Field(gt=0)
    issuer_recent_days: int = Field(gt=0)
    rating_action_days: int = Field(gt=0)


class ComparablesConfig(_Strict):
    max_count: int = Field(ge=0)
    window_days: int = Field(gt=0)


class CalibrationConfig(_Strict):
    levels: list[float]
    headline_level: float
    staleness_edges_days: list[float]
    min_group_size: int = Field(gt=0)
    aci: ACIConfig
    grades: list[GradeRule]
    flags: FlagConfig
    comparables: ComparablesConfig

    @model_validator(mode="after")
    def _check(self) -> CalibrationConfig:
        lv = self.levels
        if not lv or lv != sorted(lv) or len(set(lv)) != len(lv) or lv[0] <= 0 or lv[-1] >= 1:
            raise ValueError("levels must be distinct, increasing and inside (0, 1)")
        if self.headline_level not in lv:
            raise ValueError("headline_level must be one of levels")
        edges = self.staleness_edges_days
        if edges != sorted(edges) or any(e <= 0 for e in edges):
            raise ValueError("staleness_edges_days must be positive and increasing")
        if not self.grades or not np.isinf(self.grades[-1].max_width_bps):
            raise ValueError("the last grade rule must accept any width (max_width_bps: .inf)")
        if self.grades[-1].min_effective_obs != 0:
            raise ValueError("the last grade rule must accept any evidence (min_effective_obs: 0)")
        if not self.aci.min_level < min(lv) or not max(lv) < self.aci.max_level:
            raise ValueError("ACI level bounds must bracket the configured levels")
        return self


class SynthCurveConfig(_Strict):
    mean_betas: list[float]
    taus: tuple[float, float]
    ar_phi: float = Field(gt=0, lt=1)
    daily_vol_bps: list[float]
    policy_jump_prob: float = Field(ge=0, le=1)
    policy_jump_bps: float = Field(ge=0)
    quote_tenors: list[float]
    quote_frequency: Literal[1, 2, 4]
    quote_noise_bps: float = Field(ge=0)


class SynthSpreadConfig(_Strict):
    bucket_base_bps: dict[str, float]
    notch_step_bps: float
    tenor_curvature: dict[str, float]
    market_phi: float = Field(gt=0, le=1)
    market_vol_bps: dict[str, float]
    market_common_corr: float = Field(ge=0, le=1)
    sector_phi: float = Field(gt=0, le=1)
    sector_vol_bps: float = Field(ge=0)
    issuer_phi: float = Field(gt=0, le=1)
    issuer_vol_bps: float = Field(ge=0)
    issuer_jump_prob: float = Field(ge=0, le=1)
    issuer_jump_t_dof: float = Field(gt=2)
    issuer_jump_scale_bps: float = Field(ge=0)
    subordinated_bps: float
    unsecured_bps: float
    size_coef_bps: float
    size_ref_cr: float = Field(gt=0)
    zero_coupon_bps: float
    amortizing_bps: float
    bond_idio_sd_bps: float = Field(ge=0)
    liquidity_bps: float = Field(ge=0)


class SynthRegimeConfig(_Strict):
    stress_entry_prob: float = Field(ge=0, le=1)
    stress_exit_prob: float = Field(ge=0, le=1)
    stress_vol_multiplier: float = Field(gt=0)
    stress_liquidity_multiplier: float = Field(gt=0)
    sector_episode_day: float = Field(ge=0, le=1)
    sector_episode_sector: str
    sector_episode_bps: float
    sector_episode_ramp_days: int = Field(gt=0)
    sector_episode_decay: float = Field(gt=0, le=1)
    sector_episode_liquidity: float = Field(gt=0)


class SynthRatingConfig(_Strict):
    downgrade_prob_annual: dict[str, float]
    upgrade_prob_annual: dict[str, float]
    multi_notch_prob: float = Field(ge=0, le=1)
    jump_bps_per_notch: float
    default_prob_annual_hy: float = Field(ge=0, le=1)
    recovery_price: float = Field(gt=0, lt=100)
    agencies: list[str]


class SynthTradingConfig(_Strict):
    trades_per_day: float = Field(gt=0)
    activity_lognormal_sd: float = Field(ge=0)
    size_elasticity: float
    on_the_run_days: int = Field(ge=0)
    on_the_run_boost: float = Field(ge=1)
    rating_activity: dict[str, float]
    institutional_share: float = Field(ge=0, le=1)
    institutional_cr_lognormal: tuple[float, float]
    retail_cr_lognormal: tuple[float, float]
    noise_a_bps2: float = Field(ge=0)
    noise_c_bps2: float = Field(ge=0)
    noise_beta: float = Field(ge=0)
    outlier_prob: float = Field(ge=0, le=1)
    outlier_bps: tuple[float, float]
    price_only_share: float = Field(ge=0, le=1)
    yield_only_share: float = Field(ge=0, le=1)


class SynthConfig(_Strict):
    n_bonds: int = Field(gt=0)
    n_issuers: int = Field(gt=0)
    start_date: str
    n_days: int = Field(gt=10)
    sectors: list[str]
    bucket_weights: dict[str, float]
    bonds_per_issuer_pareto: float = Field(gt=0)
    tenor_years: tuple[int, int]
    frequency_weights: dict[str, float]
    zero_share: float = Field(ge=0, le=1)
    amortizing_share: float = Field(ge=0, le=1)
    day_count_weights: dict[DayCountName, float]
    bdc_weights: dict[BdcName, float]
    subordinated_share: float = Field(ge=0, le=1)
    secured_share: float = Field(ge=0, le=1)
    issue_size_cr_lognormal: tuple[float, float]
    curve: SynthCurveConfig
    spreads: SynthSpreadConfig
    regimes: SynthRegimeConfig
    ratings: SynthRatingConfig
    trading: SynthTradingConfig
    showcase_bonds: int = Field(ge=0)


class LanternConfig(_Strict):
    run: RunConfig
    conventions: ConventionsConfig
    solver: SolverConfig
    ratings: RatingsConfig
    ingest: IngestConfig
    curve: CurveConfig
    state_space: StateSpaceConfig
    splits: SplitsConfig
    ml: MLConfig
    calibration: CalibrationConfig
    synth: SynthConfig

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
