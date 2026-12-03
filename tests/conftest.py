from __future__ import annotations

from pathlib import Path

import pytest

from lantern.core.config import LanternConfig, load_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def cfg() -> LanternConfig:
    return load_config(DEFAULT_CONFIG)
