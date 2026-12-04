"""INV-13: inference code paths cannot import or read ground-truth data."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "lantern"
INFERENCE_PACKAGES = ("core", "calendar", "ingest", "pricing", "curve", "model", "calibration")
INFERENCE_MODULES = ("valuation.py",)
FORBIDDEN_IMPORTS = ("lantern.synth", "lantern.evaluate", "lantern.bench", "lantern.report")


def _inference_files() -> list[Path]:
    files = [p for pkg in INFERENCE_PACKAGES for p in (SRC / pkg).rglob("*.py")]
    files += [SRC / name for name in INFERENCE_MODULES]
    assert files, "inference packages not found"
    return files


def test_inference_packages_never_import_truth_producers() -> None:
    """INV-13: no inference module imports the simulator, evaluation, bench or report."""
    for path in _inference_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                assert not name.startswith(FORBIDDEN_IMPORTS), f"{path} imports {name}"


def _docstring_nodes(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                ids.add(id(body[0].value))
    return ids


def test_inference_packages_never_reference_truth() -> None:
    """INV-13: no identifier or string literal in inference code mentions truth data."""
    for path in _inference_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = _docstring_nodes(tree)
        for node in ast.walk(tree):
            text = ""
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in docstrings:
                    continue
                text = node.value
            elif isinstance(node, ast.Name):
                text = node.id
            elif isinstance(node, ast.Attribute):
                text = node.attr
            elif isinstance(node, ast.arg):
                text = node.arg
            assert "truth" not in text.lower(), f"{path}: {text[:60]!r}"
