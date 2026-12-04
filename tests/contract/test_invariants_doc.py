"""docs/invariants.md and the test suite name the same invariants."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _ids_in_tests() -> set[int]:
    found: set[int] = set()
    for path in (ROOT / "tests").rglob("test_*.py"):
        if "contract" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.Module):
                doc = ast.get_docstring(node) or ""
                found |= {int(i) for i in re.findall(r"INV-(\d+)", doc)}
    return found


def test_every_invariant_is_documented_and_tested() -> None:
    doc = (ROOT / "docs" / "invariants.md").read_text(encoding="utf-8")
    documented = {int(i) for i in re.findall(r"^\| INV-(\d+) ", doc, flags=re.M)}
    assert documented == set(range(1, 15))
    assert _ids_in_tests() == documented
