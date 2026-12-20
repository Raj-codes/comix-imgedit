"""Shared pytest fixtures and environment configuration."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_FIXTURES_DIR = REPO_ROOT / "test-image"
SCHEMA_PATH = REPO_ROOT / "docs" / "schema" / "manifest.v1.schema.json"


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def schema_path() -> Path:
    return SCHEMA_PATH


@pytest.fixture
def denmark_panel_path() -> Path:
    path = REAL_FIXTURES_DIR / "denmark_manga_panel.png"
    if not path.exists():
        pytest.skip(f"Local fixture absent: {path}")
    return path


@pytest.fixture
def portrait_fixture_path() -> Path:
    path = REAL_FIXTURES_DIR / "image_6139b41b.png"
    if not path.exists():
        pytest.skip(f"Local fixture absent: {path}")
    return path
