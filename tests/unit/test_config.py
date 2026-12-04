from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from lantern.core.config import LanternConfig, load_config
from lantern.core.errors import ConfigError
from tests.conftest import DEFAULT_CONFIG


def test_default_config_validates_and_hash_is_stable() -> None:
    a = load_config(DEFAULT_CONFIG)
    b = load_config(DEFAULT_CONFIG)
    assert a.hash() == b.hash()
    assert len(a.hash()) == 16


def test_override_changes_hash() -> None:
    base = load_config(DEFAULT_CONFIG)
    changed = load_config(DEFAULT_CONFIG, {"run": {"seed": 99}})
    assert changed.run.seed == 99
    assert changed.hash() != base.hash()


def test_missing_field_is_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    del raw["solver"]["max_iter"]
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="max_iter"):
        load_config(path)


def test_unknown_field_is_rejected() -> None:
    with pytest.raises(ConfigError):
        load_config(DEFAULT_CONFIG, {"solver": {"magic": 1}})


def test_rating_buckets_must_partition_scale() -> None:
    with pytest.raises(ConfigError, match="partition"):
        load_config(DEFAULT_CONFIG, {"ratings": {"scale": ["AAA", "AA"]}})


def test_missing_file() -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config("does/not/exist.yaml")


ADVERSARIAL = {
    "levels out of order": ("calibration", "levels", [0.95, 0.8, 0.9]),
    "headline not a level": ("calibration", "headline_level", 0.85),
    "level of one": ("calibration", "levels", [0.8, 0.9, 1.0]),
    "staleness edges out of order": ("calibration", "staleness_edges_days", [10, 3, 30, 90]),
    "empty Mondrian groups": ("calibration", "min_group_size", 0),
    "one tenor node": ("state_space", "tenor_nodes", [3.0]),
    "zero tenor node": ("state_space", "tenor_nodes", [0.0, 3.0, 6.0]),
    "negative factor threshold": ("state_space", "factor_above_issuers", -5),
    "negative settlement": ("conventions", "settlement_days", -1),
}


@pytest.mark.parametrize("case", sorted(ADVERSARIAL))
def test_adversarial_configs_are_rejected(case: str) -> None:
    section, key, value = ADVERSARIAL[case]
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw[section][key] = value
    with pytest.raises(ValidationError):
        LanternConfig.model_validate(raw)


@pytest.mark.parametrize(
    ("name", "bounds", "init"),
    [("q_market", [400.0, 0.01], None), ("q_market", [0.0, 4.0], None), ("q_market", None, 1e3)],
)
def test_inconsistent_hyperparameter_bounds_are_rejected(
    name: str, bounds: list[float] | None, init: float | None
) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if bounds is not None:
        raw["state_space"]["hyper_bounds"][name] = bounds
    if init is not None:
        raw["state_space"]["hyper_init"][name] = init
    with pytest.raises(ValidationError):
        LanternConfig.model_validate(raw)
