from __future__ import annotations

from pathlib import Path

import pytest

from lantern.core.config import LanternConfig, load_config
from lantern.ingest.adapters import load_market
from lantern.model.pipeline import ModelFit, fit_model
from lantern.synth.market import generate, write_output

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def cfg() -> LanternConfig:
    return load_config(DEFAULT_CONFIG)


@pytest.fixture(scope="session")
def small_market(tmp_path_factory: pytest.TempPathFactory, cfg: LanternConfig) -> Path:
    """A small synthetic market (data dir) shared by model and pipeline tests."""
    base = tmp_path_factory.mktemp("small_market")
    out = generate(cfg, n_bonds=160, n_issuers=30, n_days=170, seed=5)
    write_output(out, base / "data", base / "truth")
    return base


@pytest.fixture(scope="session")
def small_cfg(cfg: LanternConfig) -> LanternConfig:
    """Default config with a cheap hyperparameter search, for tests."""
    ss = cfg.state_space.model_copy(update={"mle_max_iter": 1, "burn_in_days": 20, "init_days": 10})
    return cfg.model_copy(update={"state_space": ss})


@pytest.fixture(scope="session")
def small_fit(small_market: Path, small_cfg: LanternConfig) -> ModelFit:
    ingest = load_market(small_market / "data", small_cfg)
    return fit_model(ingest, small_cfg)
