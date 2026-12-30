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


def test_generator_dialog_generate_and_export_all_button(qtbot) -> None:
    dlg_plain = GeneratorDialog(640, 480)
    qtbot.addWidget(dlg_plain)
    dlg_plain.set_mode("grid_tiles")
    dlg_plain.tile_w_spin.setValue(160)
    dlg_plain.tile_h_spin.setValue(160)
    dlg_plain.generate_btn.click()
    assert dlg_plain.result() == QDialog.DialogCode.Accepted
    assert dlg_plain.should_export_all() is False
    assert dlg_plain.result_params()["type"] == "grid_tiles"

    dlg_exp = GeneratorDialog(640, 480)
    qtbot.addWidget(dlg_exp)
    dlg_exp.set_mode("grid_rows_cols")
    dlg_exp.grid_rows_spin.setValue(2)
    dlg_exp.grid_cols_spin.setValue(3)
    dlg_exp.generate_and_export_btn.click()
    assert dlg_exp.result() == QDialog.DialogCode.Accepted
    assert dlg_exp.should_export_all() is True
    assert dlg_exp.result_params() == {
        "type": "grid_rows_cols",
        "rows": 2,
        "cols": 3,
        "roi": None,
    }


def test_export_all_pieces_button_in_inspector_and_generate_export_flow(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    from PySide6.QtWidgets import QFileDialog

    from comix_imgedit.contracts import SegmentState

    # Build a unique-pixel synthetic image so we verify pixel-exact batch tile export
    w, h = 120, 90
    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.stack(
        [
            (xx * 2 % 256).astype(np.uint8),
            (yy * 2 % 256).astype(np.uint8),
            ((xx + yy) % 256).astype(np.uint8),
            np.full((h, w), 255, dtype=np.uint8),
        ],
        axis=-1,
    )
    img_path = tmp_path / "tiles_src.png"
    Codec().save_png(arr, img_path)

    win = MainWindow(
        engine=Engine(),
        codec=Codec(),
        store=ProjectStore(),
        output_dir=tmp_path / "out",
    )
    qtbot.addWidget(win)
    win.show()
    win.open_image_path(img_path)

    # Disabled with 0 segments
    assert win.inspector.export_all_segments_btn.isEnabled() is False
    assert win.inspector.export_all_segments_btn.text() == "Export all pieces…"
    assert win.export_all_btn.isEnabled() is False

    # Generate 2x3 tiles (6 pieces) and verify Inspector button enables & shows exact count
    segs = win.apply_generator_params("grid_rows_cols", rows=2, cols=3)
    assert segs is not None and len(segs) == 6
    assert win.inspector.export_all_segments_btn.isEnabled() is True
    assert win.inspector.export_all_segments_btn.text() == "Export all 6 pieces…"
    assert win.export_all_btn.isEnabled() is True

    # Clicking Inspector's "Export all 6 pieces…" exports every tile PNG at once
    export_dir = tmp_path / "exported_tiles"
    export_dir.mkdir()
    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        staticmethod(lambda *args, **kwargs: str(export_dir)),
    )
    win.inspector.export_all_segments_btn.click()

    assert win.controller.manifest is not None
    codec = Codec()
    for seg in win.controller.manifest.segments:
        out_png = export_dir / f"{seg.id.lower()}.png"
        assert out_png.is_file()
        decoded = codec.decode_image(out_png)
        expected = arr[
            seg.bbox.y : seg.bbox.y + seg.bbox.h,
            seg.bbox.x : seg.bbox.x + seg.bbox.w,
        ]
        assert np.array_equal(decoded.data, expected)
        assert seg.state == SegmentState.EXPORTED
    assert "Exported 6 piece(s)" in win.toast.text()
    assert "exported_tiles" in win.toast.text()

    # Also verify one-step generate_and_export_all with jigsaw tiles (writes PNGs + mask PNGs)
    jig_dir = tmp_path / "exported_jigsaw"
    written = win.generate_and_export_all(
        "jigsaw_grid", jig_dir, rows=2, cols=2, seed=7, tab_ratio=0.2
    )
    assert written is not None
    assert len(written) == 8  # 4 piece PNGs + 4 mask PNGs
    for seg in win.controller.manifest.segments:
        assert (jig_dir / f"{seg.id.lower()}.png").is_file()
        assert (jig_dir / f"{seg.id.lower()}.mask.png").is_file()
    assert len(list(jig_dir.glob("s*.png"))) == 8
    assert len(list(jig_dir.glob("s*.mask.png"))) == 4


def test_regenerate_layout_resets_segment_numbering_from_s0001(qtbot, tmp_path: Path) -> None:
    img_path = _make_sample_png(tmp_path / "regen.png", 300, 240)
    win = MainWindow(
        engine=Engine(),
        codec=Codec(),
        store=ProjectStore(),
        output_dir=tmp_path / "out",
    )
    qtbot.addWidget(win)
    win.show()
    win.open_image_path(img_path)

    # First generation: 5x6 = 30 tiles (s0001 .. s0030)
    segs1 = win.apply_generator_params("grid_rows_cols", rows=5, cols=6)
    assert segs1 is not None
    assert [s.id for s in segs1] == [f"s{i:04d}" for i in range(1, 31)]
    assert win.controller.manifest is not None
    assert win.controller.manifest.next_segment_seq == 31

    # Export first layout so pieces/s0001..s0030.png exist on disk
    first_export = tmp_path / "first_export"
    assert win.export_all_to(first_export) is not None
    assert win.controller.project_dir is not None
    assert (win.controller.project_dir / "pieces" / "s0030.png").is_file()

    # Regenerate a different layout: 4x5 = 20 tiles must restart at s0001 .. s0020
    segs2 = win.apply_generator_params("grid_rows_cols", rows=4, cols=5)
    assert segs2 is not None
    assert [s.id for s in segs2] == [f"s{i:04d}" for i in range(1, 21)]
    assert [s.name for s in segs2[:3]] == ["Grid 1", "Grid 2", "Grid 3"]
    assert win.controller.manifest.next_segment_seq == 21
    # Stale piece files from the discarded 30-tile layout are cleaned up
    assert not (win.controller.project_dir / "pieces" / "s0030.png").exists()

    # Regenerating again (e.g. jigsaw 2x2) also starts cleanly at s0001 .. s0004
    segs3 = win.apply_generator_params("jigsaw_grid", rows=2, cols=2, seed=9, tab_ratio=0.2)
    assert segs3 is not None
    assert [s.id for s in segs3] == ["s0001", "s0002", "s0003", "s0004"]
    assert win.controller.manifest.next_segment_seq == 5
