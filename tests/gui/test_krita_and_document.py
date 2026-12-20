"""Unit & Qt watcher tests for DocumentController and Krita integration helpers."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from comix_imgedit.app.document import DocumentController, ReplaceSegmentCommand
from comix_imgedit.app.krita import PieceFileWatcher, detect_krita_path, launch_krita
from comix_imgedit.contracts import (
    PNG_TEXT_KEY,
    CanonicalRaster,
    ComixError,
    ErrorCode,
    RectI,
    SegmentState,
)
from comix_imgedit.testing.fakes import FakeCodec, FakeEngine, FakeProjectStore


def _make_unique_rgba(w: int, h: int) -> np.ndarray:
    xs = np.broadcast_to(np.arange(w, dtype=np.uint32)[None, :], (h, w))
    ys = np.broadcast_to(np.arange(h, dtype=np.uint32)[:, None], (h, w))
    r = (xs & 0xFF).astype(np.uint8)
    g = (ys & 0xFF).astype(np.uint8)
    b = (((xs >> 8) * 37 + (ys >> 8) * 73 + (xs ^ ys)) & 0xFF).astype(np.uint8)
    alphas = np.array([0, 1, 127, 254, 255], dtype=np.uint8)
    a = alphas[(xs + ys * 3) % 5]
    zero_a = a == 0
    r = np.where(zero_a & (r == 0), np.uint8(17), r)
    return np.ascontiguousarray(np.stack([r, g, b, a], axis=-1))


def test_document_controller_qt_free_and_command_uses_no_ndarrays(tmp_path: Path) -> None:
    codec = FakeCodec()
    src_path = tmp_path / "source.png"
    base = _make_unique_rgba(128, 96)
    codec.save_png(base, src_path)

    doc = DocumentController(
        engine=FakeEngine(),
        codec=codec,
        store=FakeProjectStore(),
    )
    doc.open_image(src_path, project_dir=tmp_path / "proj")
    base_sha = doc.composite_sha256()

    seg = doc.add_rect_segment(RectI(20, 16, 32, 24))
    assert seg.state == SegmentState.DRAFT

    piece_path = doc.export_segment(seg.id)
    assert piece_path.is_file()
    assert seg.state == SegmentState.EXPORTED

    with pytest.raises(ComixError) as locked_exc:
        doc.update_draft_rect(seg.id, RectI(10, 10, 32, 24))
    assert locked_exc.value.code == ErrorCode.E_INVALID_GEOMETRY

    dup = doc.duplicate_as_new_segment(seg.id)
    assert dup.id != seg.id
    assert dup.state == SegmentState.DRAFT
    doc.update_draft_rect(dup.id, RectI(24, 18, 16, 16))
    assert dup.bbox == RectI(24, 18, 16, 16)

    edited = doc.extract_segment_current_patch(seg.id).copy()
    edited[0, 0] = (250, 12, 99, 255)
    edited_path = tmp_path / "edited.png"
    codec.save_png(edited, edited_path)

    cand, stats = doc.prepare_replace(seg.id, edited_path)
    assert doc.composite_sha256() == base_sha
    assert stats.changed_inside_mask == 1
    assert stats.changed_outside_mask == 0

    doc.apply_replace(seg.id, cand, source_name="edited.png")
    replaced_sha = doc.composite_sha256()
    assert replaced_sha != base_sha
    assert doc.composite_raster is not None
    assert tuple(doc.composite_raster[16, 20]) == (250, 12, 99, 255)

    assert len(doc.undo_stack.commands) == 1
    cmd = doc.undo_stack.commands[0]
    assert isinstance(cmd, ReplaceSegmentCommand)
    for val in vars(cmd).values():
        assert not isinstance(val, np.ndarray)

    doc.undo()
    assert doc.composite_sha256() == base_sha
    doc.redo()
    assert doc.composite_sha256() == replaced_sha


def test_prepare_replace_rejects_project_mismatch_and_icc_warning(tmp_path: Path) -> None:
    class MetadataCodec(FakeCodec):
        def __init__(self) -> None:
            self.forced_meta: dict[str, str] = {}
            self.forced_icc: bytes | None = None

        def decode_image(
            self,
            path: Path,
            *,
            confirm_16bit_downconvert: bool = False,
        ) -> CanonicalRaster:
            r = super().decode_image(path, confirm_16bit_downconvert=confirm_16bit_downconvert)
            r.text_metadata.update(self.forced_meta)
            r.icc_profile = self.forced_icc
            return r

    mcodec = MetadataCodec()
    src_path = tmp_path / "src.png"
    mcodec.save_png(_make_unique_rgba(64, 64), src_path)

    doc = DocumentController(codec=mcodec)
    doc.open_image(src_path, project_dir=tmp_path / "proj")
    seg = doc.add_rect_segment(RectI(8, 8, 16, 16))
    piece = doc.export_segment(seg.id)
    sha_before = doc.composite_sha256()

    mcodec.forced_meta = {PNG_TEXT_KEY: "other-project-id/s9999"}
    with pytest.raises(ComixError) as exc:
        doc.prepare_replace(seg.id, piece)
    assert exc.value.code == ErrorCode.E_PROJECT_MISMATCH
    assert doc.composite_sha256() == sha_before

    mcodec.forced_meta = {}
    mcodec.forced_icc = b"FAKE_ICC_PROFILE_BYTES"
    _cand, stats = doc.prepare_replace(seg.id, piece)
    assert not stats.profile_match
    assert any("ICC" in w for w in stats.warnings)
    assert doc.composite_sha256() == sha_before


def test_detect_and_launch_krita(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_krita = tmp_path / "Programs" / "Krita (x64)" / "bin" / "krita.exe"
    fake_krita.parent.mkdir(parents=True)
    fake_krita.write_bytes(b"MZ")

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    with patch("comix_imgedit.app.krita.Path.is_file") as mock_is_file:
        def _only_tmp(self_path: Path) -> bool:
            return str(self_path) == str(fake_krita)

        mock_is_file.side_effect = _only_tmp
        # Actually call directly using monkeypatched LOCALAPPDATA when standard paths absent
    detected = detect_krita_path()
    # Either real Krita on host or our fake_krita in LOCALAPPDATA is found
    assert detected is not None and detected.name.lower().startswith("krita")

    sample_png = tmp_path / "s0001.png"
    sample_png.write_bytes(b"png")
    with patch("subprocess.Popen") as mock_popen:
        mock_proc = MagicMock()
        mock_popen.return_value = mock_proc
        proc = launch_krita(fake_krita, sample_png)
        assert proc is mock_proc
        mock_popen.assert_called_once()
        call_args, call_kwargs = mock_popen.call_args
        assert call_args == ([str(fake_krita), str(sample_png)],)
        assert "QT_QPA_PLATFORM" not in call_kwargs.get("env", {})


def test_piece_file_watcher_atomic_temp_rename_save(qtbot, tmp_path: Path) -> None:
    pieces_dir = tmp_path / "pieces"
    pieces_dir.mkdir()
    target = pieces_dir / "s0001.png"
    target.write_bytes(b"\x89PNG\r\n\x1a\ninitial")

    watcher = PieceFileWatcher(target, debounce_ms=80)
    try:
        with qtbot.waitSignal(watcher.file_saved, timeout=3000) as blocker:
            tmp_save = pieces_dir / "s0001.png.krita_tmp"
            tmp_save.write_bytes(b"\x89PNG\r\n\x1a\nupdated_atomic_payload")
            os.replace(tmp_save, target)

        assert Path(blocker.args[0]).resolve() == target.resolve()
    finally:
        watcher.stop()


def test_document_py_has_zero_qt_imports() -> None:
    import ast

    doc_file = Path(__file__).resolve().parents[2] / "src" / "comix_imgedit" / "app" / "document.py"
    tree = ast.parse(doc_file.read_text(encoding="utf-8"), filename=str(doc_file))
    forbidden = ("PySide6", "PySide2", "PyQt6", "PyQt5", "qtpy")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden), (
                    f"Qt import in document.py: {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden), (
                f"Qt import in document.py: {node.module}"
            )
