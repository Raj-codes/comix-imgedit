"""Application orchestration package for Comix ImgEdit."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from comix_imgedit.app.document import (
    DocumentController,
    ReplaceSegmentCommand,
    UndoCommand,
    UndoStack,
)

if TYPE_CHECKING:
    from comix_imgedit.app.krita import PieceFileWatcher, detect_krita_path, launch_krita

__all__ = [
    "DocumentController",
    "PieceFileWatcher",
    "ReplaceSegmentCommand",
    "UndoCommand",
    "UndoStack",
    "detect_krita_path",
    "launch_krita",
]


def __getattr__(name: str) -> Any:
    if name in {"PieceFileWatcher", "detect_krita_path", "launch_krita"}:
        from comix_imgedit.app import krita

        return getattr(krita, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
