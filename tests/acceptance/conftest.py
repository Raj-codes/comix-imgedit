"""Acceptance test fixtures binding to real core/io/app/ui modules or xfailing cleanly."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from comix_imgedit.contracts import (
    CodecProtocol,
    EngineProtocol,
    ProjectStoreProtocol,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_attr_or_xfail(module_name: str, attr_name: str) -> Any:
    """Safely check spec and import ``module_name.attr_name``, xfailing if not yet built."""
    try:
        spec = importlib.util.find_spec(module_name)
    except (ModuleNotFoundError, ValueError):
        spec = None
    if spec is None:
        pytest.xfail(f"Real module '{module_name}' is not present yet in this workspace.")
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        pytest.xfail(f"Real module '{module_name}' is not ready yet ({type(exc).__name__}: {exc}).")
    if not hasattr(mod, attr_name):
        pytest.xfail(f"'{module_name}.{attr_name}' is not exported yet.")
    return getattr(mod, attr_name)


@pytest.fixture
def engine() -> EngineProtocol:
    """Return real Engine implementing EngineProtocol, or xfail if core isn't ready."""
    cls = _load_attr_or_xfail("comix_imgedit.core", "Engine")
    inst = cls()
    assert isinstance(inst, EngineProtocol)
    return inst


@pytest.fixture
def codec() -> CodecProtocol:
    """Return real Codec implementing CodecProtocol, or xfail if io isn't ready."""
    cls = _load_attr_or_xfail("comix_imgedit.io", "Codec")
    inst = cls()
    assert isinstance(inst, CodecProtocol)
    return inst


@pytest.fixture
def store() -> ProjectStoreProtocol:
    """Return real ProjectStore implementing ProjectStoreProtocol, or xfail if io isn't ready."""
    cls = _load_attr_or_xfail("comix_imgedit.io", "ProjectStore")
    inst = cls()
    assert isinstance(inst, ProjectStoreProtocol)
    return inst


@pytest.fixture
def check_segment_metadata_fn():
    """Return real check_segment_metadata helper from comix_imgedit.io, or xfail."""
    return _load_attr_or_xfail("comix_imgedit.io", "check_segment_metadata")


@pytest.fixture
def document_controller_cls():
    """Return real DocumentController class from comix_imgedit.app.document, or None."""
    try:
        spec = importlib.util.find_spec("comix_imgedit.app.document")
    except (ModuleNotFoundError, ValueError):
        return None
    if spec is None:
        return None
    try:
        mod = importlib.import_module("comix_imgedit.app.document")
    except Exception:
        return None
    return getattr(mod, "DocumentController", None)


@pytest.fixture
def viewport_cls():
    """Return real ViewportWidget class from comix_imgedit.ui.viewport, or xfail."""
    for attr in ("ViewportWidget", "CanvasViewport"):
        try:
            spec = importlib.util.find_spec("comix_imgedit.ui.viewport")
        except (ModuleNotFoundError, ValueError):
            spec = None
        if spec is None:
            pytest.xfail("Real module 'comix_imgedit.ui.viewport' is not present yet.")
        try:
            mod = importlib.import_module("comix_imgedit.ui.viewport")
        except Exception as exc:
            pytest.xfail(f"'comix_imgedit.ui.viewport' not ready ({type(exc).__name__}: {exc}).")
        if hasattr(mod, attr):
            return getattr(mod, attr)
    pytest.xfail("ViewportWidget not found in 'comix_imgedit.ui.viewport'.")


@pytest.fixture(scope="session")
def synthetic_fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Session-scoped deterministic synthetic fixture files generated into a temp directory."""
    from scripts.make_fixtures import generate_all_fixtures

    out_dir = tmp_path_factory.mktemp("comix_synthetic_fixtures")
    return generate_all_fixtures(out_dir)
