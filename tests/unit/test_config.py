from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from lantern.core.config import load_config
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
