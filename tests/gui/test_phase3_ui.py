"""GUI tests for Phase 3 generator dialog, feather/context margin, ROI, and inspector polish."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QDialog

from comix_imgedit.contracts import RectI, SegmentKind
from comix_imgedit.core import Engine
from comix_imgedit.io import Codec, ProjectStore
from comix_imgedit.ui.generator_panel import GeneratorDialog
from comix_imgedit.ui.main_window import MainWindow


def _make_sample_png(path: Path, w: int = 320, h: int = 240) -> Path:
    arr = np.full((h, w, 4), [60, 90, 140, 255], dtype=np.uint8)
    Codec().save_png(arr, path)
    return path


def test_generator_dialog_modes_and_params(qtbot) -> None:
    dlg = GeneratorDialog(1000, 800, active_roi=RectI(100, 50, 600, 400))
    qtbot.addWidget(dlg)

    dlg.set_mode("grid_rows_cols")
    p_grid = dlg.get_params()
    assert p_grid["type"] == "grid_rows_cols"
    assert p_grid["rows"] == 3 and p_grid["cols"] == 3
    assert p_grid["roi"] == RectI(100, 50, 600, 400)
    assert not dlg.seed_spin.isEnabled()

    dlg.set_mode("grid_tiles")
    dlg.merge_remainder_check.setChecked(True)
    p_tile = dlg.get_params()
    assert p_tile["type"] == "grid_tiles" and p_tile["merge_remainder"] is True

    dlg.set_mode("bsp_rects")
    assert dlg.seed_spin.isEnabled()
    p_bsp = dlg.get_params()
    assert p_bsp["type"] == "bsp_rects" and p_bsp["seed"] == 20261220

    dlg.set_mode("jigsaw_grid")
    p_jig = dlg.get_params()
    assert p_jig["type"] == "jigsaw_grid" and p_jig["tab_ratio"] == 0.22
    dlg.reject()
    assert dlg.result() == QDialog.DialogCode.Rejected


def test_feather_disabled_in_partition_mode_and_context_margin_clamps(
    qtbot, tmp_path: Path
) -> None:
    img_path = _make_sample_png(tmp_path / "sample.png", 320, 240)
    win = MainWindow(engine=Engine(), codec=Codec(), store=ProjectStore())
    qtbot.addWidget(win)
    win.show()
    win.open_image_path(img_path)

    # Patch mode: feather OFF by default, enabled to opt in
    seg = win.controller.add_rect_segment(RectI(4, 4, 40, 40), name="Cheek")
    win.select_segment(seg.id)
    assert win.inspector.feather_check.isChecked() is False
    assert win.inspector.feather_check.isEnabled() is True

    # Context margin expands export_rect and clamps cleanly to canvas (0, 0)
    win.controller.set_segment_context_margin(seg.id, 10)
    assert seg.export_rect == RectI(0, 0, 54, 54)

    # Partition mode disables independent feathering
    win.apply_generator_params("jigsaw_grid", rows=2, cols=2, seed=42, tab_ratio=0.2)
    assert win.controller.manifest is not None
    assert win.controller.manifest.mode == "partition"
    assert win.inspector.feather_check.isEnabled() is False
    assert "Never independently feather" in win.inspector.feather_check.toolTip()

    # ROI set & clear round-trip
    assert win.controller.roi is None
    win.inspector.roi_btn.click()
    assert win.controller.roi is not None
    assert win.viewport.roi == win.controller.roi
    win.inspector.roi_clear_btn.click()
    assert win.controller.roi is None
    assert win.viewport.roi is None


def test_segment_row_two_line_layout_no_truncation(qtbot, tmp_path: Path) -> None:
    img_path = _make_sample_png(tmp_path / "sample2.png", 320, 240)
    win = MainWindow(engine=Engine(), codec=Codec(), store=ProjectStore())
    qtbot.addWidget(win)
    win.resize(1280, 780)
    win.show()
    win.open_image_path(img_path)

    seg = win.controller.add_rect_segment(RectI(10, 10, 80, 60), name="Cheek")
    seg.kind = SegmentKind.BEZIER
    win.controller.export_segment(seg.id)
    win.select_segment(seg.id)
    win._sync_segments_ui()

    rows = win.inspector.row_widgets()
    assert len(rows) == 1
    assert rows[0].kind_badge.text() == "Bézier"
    assert rows[0].row_lock_badge.text() == "Locked"
    assert rows[0].status_chip.text() == "Exported"
    assert win.inspector.width() >= 332


def test_output_folder_default_change_and_open(qtbot, tmp_path: Path) -> None:
    from comix_imgedit.ui.main_window import DEFAULT_OUTPUT_DIR

    assert DEFAULT_OUTPUT_DIR == Path(r"B:\Graphics\Krita\comix-edit")

    custom_dir = tmp_path / "custom_out"
    win = MainWindow(
        engine=Engine(), codec=Codec(), store=ProjectStore(), output_dir=custom_dir
    )
    qtbot.addWidget(win)

    opened: list[Path] = []
    win._open_folder_fn = lambda p: opened.append(Path(p))
    assert win.output_dir == custom_dir

    win.output_folder_btn.click()
    assert custom_dir.is_dir()
    assert opened == [custom_dir]

    new_dir = tmp_path / "changed_out"
    win.set_output_dir(new_dir, persist=False)
    assert win.output_dir == new_dir
    assert str(new_dir) in win.output_folder_btn.toolTip()
    assert str(new_dir) in win.change_output_btn.toolTip()
