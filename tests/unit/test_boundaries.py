"""Enforce architectural module boundaries: core/ and io/ must not import Qt."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

FORBIDDEN_PREFIXES = ("PySide6", "PySide2", "PyQt6", "PyQt5", "qtpy")
REPO_ROOT = Path(__file__).resolve().parents[2]
PURE_PACKAGES = [
    REPO_ROOT / "src" / "comix_imgedit" / "core",
    REPO_ROOT / "src" / "comix_imgedit" / "io",
]


def _collect_py_files() -> list[Path]:
    files: list[Path] = [REPO_ROOT / "src" / "comix_imgedit" / "contracts.py"]
    for pkg in PURE_PACKAGES:
        if pkg.exists():
            files.extend(sorted(pkg.rglob("*.py")))
    return files


def _find_qt_imports(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(FORBIDDEN_PREFIXES):
                    hits.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith(FORBIDDEN_PREFIXES):
                hits.append(f"line {node.lineno}: from {node.module} import ...")
    return hits


@pytest.mark.parametrize("py_file", _collect_py_files(), ids=lambda p: p.name)
def test_no_qt_imports_in_pure_layers(py_file: Path) -> None:
    hits = _find_qt_imports(py_file)
    assert not hits, f"Forbidden Qt import(s) in {py_file}: {hits}"
