"""Offscreen pytest-qt GUI tests for Phase 2 tools, dialogs, z-order, chips, and workflows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest

from comix_imgedit.contracts import (
    BatchImportReport,
    CoverageReport,
    ErrorCode,
    RectI,
    SegmentKind,
    SegmentState,
)
from comix_imgedit.ui.dialogs import BatchSummaryDialog, ReconstructionDialog
from comix_imgedit.ui.inspector import KIND_LABELS, STATE_CHIP_STYLES, STATE_LABELS
from comix_imgedit.ui.main_window import MainWindow
from comix_imgedit.ui.viewport import ViewportTool, ViewportWidget


def _synthetic_rgba(w: int, h: int) -> np.ndarray:
    xs = np.broadcast_to(np.arange(w, dtype=np.uint32)[None, :], (h, w))
    ys = np.broadcast_to(np.arange(h, dtype=np.uint32)[:, None], (h, w))
    r = ((xs * 5 + 17) & 0xFF).astype(np.uint8)
    g = ((ys * 7 + 31) & 0xFF).astype(np.uint8)
    b = (((xs ^ ys) * 11 + 43) & 0xFF).astype(np.uint8)
    a = np.full((h, w), 255, dtype=np.uint8)
    return np.ascontiguousarray(np.stack([r, g, b, a], axis=-1))


def _mouse_press(widget: ViewportWidget, pt: QPointF) -> None:
    ev = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        pt,
        widget.mapToGlobal(pt.toPoint()),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    widget.event(ev)


def _mouse_move(widget: ViewportWidget, pt: QPointF, *, pressed: bool = True) -> None:
    btns = Qt.MouseButton.LeftButton if pressed else Qt.MouseButton.NoButton
    ev = QMouseEvent(
        QEvent.Type.MouseMove,
        pt,
        widget.mapToGlobal(pt.toPoint()),
        Qt.MouseButton.NoButton,
        btns,
        Qt.KeyboardModifier.NoModifier,
    )
    widget.event(ev)


def _mouse_release(widget: ViewportWidget, pt: QPointF) -> None:
    ev = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        pt,
        widget.mapToGlobal(pt.toPoint()),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    widget.event(ev)


def _mouse_drag(widget: ViewportWidget, start: QPointF, end: QPointF) -> None:
    _mouse_press(widget, start)
    mid = QPointF((start.x() + end.x()) * 0.5, (start.y() + end.y()) * 0.5)
    _mouse_move(widget, mid, pressed=True)
    _mouse_move(widget, end, pressed=True)
    _mouse_release(widget, end)


def test_phase2_tool_shortcuts_switch_tools_and_rail_buttons(qtbot, tmp_path: Path) -> None:
    win = MainWindow()
    qtbot.addWidget(win)
    win.show()

    img_path = tmp_path / "canvas.png"
    win.controller.codec.save_png(_synthetic_rgba(240, 180), img_path)
    assert win.open_image_path(img_path, project_dir=tmp_path / "proj")

    expected_sequence = [
        (Qt.Key.Key_E, ViewportTool.ELLIPSE, win.ellipse_tool_btn),
        (Qt.Key.Key_P, ViewportTool.POLYGON, win.polygon_tool_btn),
        (Qt.Key.Key_B, ViewportTool.BEZIER, win.bezier_tool_btn),
        (Qt.Key.Key_L, ViewportTool.FREEHAND, win.freehand_tool_btn),
        (Qt.Key.Key_C, ViewportTool.CUT, win.cut_tool_btn),
        (Qt.Key.Key_V, ViewportTool.SELECT, win.select_tool_btn),
        (Qt.Key.Key_M, ViewportTool.RECT, win.rect_tool_btn),
    ]

    win.viewport.setFocus()
    for qt_key, expected_tool, expected_btn in expected_sequence:
        assert expected_btn.isEnabled()
        QTest.keyClick(win.viewport, qt_key)
        assert win.viewport.tool == expected_tool
        assert expected_btn.isChecked()


def test_batch_summary_dialog_renders_all_category_counts_and_rejections(qtbot) -> None:
    report = BatchImportReport(
        matched=("s0001.png", "cheek_s0002_edit.png"),
        unchanged=("s0003.png",),
        unmatched=("notes_preview.png", "readme_diagram.png", "sketch.png"),
        rejected={
            "s0004.png": (
                ErrorCode.E_SIZE_MISMATCH,
                "s0004.png is 40x40 px; segment s0004 expects 32x32 px.",
            ),
            "s9999.png": (
                ErrorCode.E_UNKNOWN_ID,
                "Unknown segment ID 's9999' in s9999.png.",
            ),
        },
    )
    dlg = BatchSummaryDialog(report)
    qtbot.addWidget(dlg)
    dlg.show()

    assert "Matched: 2" in dlg.matched_count_label.text()
    assert "Unchanged: 1" in dlg.unchanged_count_label.text()
    assert "Unmatched: 3" in dlg.unmatched_count_label.text()
    assert "Rejected: 2" in dlg.rejected_count_label.text()
    assert dlg.table.rowCount() == 2 + 1 + 3 + 2

    codes_in_table = {
        dlg.table.item(r, 2).text()
        for r in range(dlg.table.rowCount())
        if dlg.table.item(r, 2) is not None
    }
    assert ErrorCode.E_SIZE_MISMATCH.value in codes_in_table
    assert ErrorCode.E_UNKNOWN_ID.value in codes_in_table
    assert not dlg.grab().isNull()


def test_reconstruction_dialog_refuses_export_until_allow_incomplete_checked(
    qtbot,
    tmp_path: Path,
) -> None:
    cov_mask = np.full((80, 120), 255, dtype=np.uint8)
    cov_mask[20:50, 30:70] = 0  # 30 * 40 = 1200 missing pixels
    incomplete_report = CoverageReport(
        canvas_width=120,
        canvas_height=80,
        total_pixels=9600,
        covered_pixels=8400,
        missing_pixels=1200,
        missing_segment_ids=("s0002",),
        missing_counts_by_id={"s0002": 1200},
        coverage_mask=cov_mask,
    )

    exported_calls: list[bool] = []
    out_file = tmp_path / "rebuilt_incomplete.png"

    def _cb(allow_inc: bool) -> Path:
        exported_calls.append(allow_inc)
        return out_file

    dlg = ReconstructionDialog(incomplete_report, export_callback=_cb)
    qtbot.addWidget(dlg)
    dlg.show()

    # Default state: Allow incomplete is OFF, Export button is disabled, try_export refuses
    assert not dlg.allow_incomplete_checkbox.isChecked()
    assert not dlg.export_btn.isEnabled()
    assert not dlg.can_export
    assert dlg.try_export() is False
    assert exported_calls == []
    assert "1,200" in dlg.missing_pixels_label.text()
    assert dlg.missing_ids_list.count() == 1
    assert "s0002" in dlg.missing_ids_list.item(0).text()
    assert not dlg.coverage_preview_pixmap.isNull()

    # Clicking disabled export button does nothing
    QTest.mouseClick(dlg.export_btn, Qt.MouseButton.LeftButton)
    assert exported_calls == []
    assert dlg.exported is False

    # Toggling Allow incomplete ON enables Export button and allows export
    dlg.allow_incomplete_checkbox.setChecked(True)
    assert dlg.allow_incomplete_checkbox.isChecked()
    assert dlg.export_btn.isEnabled()
    assert dlg.can_export

    QTest.mouseClick(dlg.export_btn, Qt.MouseButton.LeftButton)
    assert exported_calls == [True]
    assert dlg.exported is True


def test_multi_segment_z_order_all_six_status_chips_and_vector_cut_tools(
    qtbot,
    tmp_path: Path,
) -> None:
    win = MainWindow()
    qtbot.addWidget(win)
    win.show()

    img_path = tmp_path / "multi.png"
    win.controller.codec.save_png(_synthetic_rgba(300, 220), img_path)
    assert win.open_image_path(img_path, project_dir=tmp_path / "proj.cxproj")

    vp = win.viewport
    vp.set_zoom(1.0)
    vp.set_pan(0.0, 0.0)

    # 1. Draw Rect (s0001)
    s_rect = win.add_rect_segment(RectI(16, 16, 80, 60), name="Panel A")
    assert s_rect is not None and s_rect.kind == SegmentKind.RECT

    # 2. Draw Ellipse interactively (s0002) overlapping Panel A -> triggers overlap indicator
    win.set_active_tool(ViewportTool.ELLIPSE)
    _mouse_drag(vp, vp.canonical_to_view(60, 40), vp.canonical_to_view(140, 100))
    assert win.controller.manifest is not None
    assert len(win.controller.manifest.segments) == 2
    s_ellipse = win.controller.manifest.segments[-1]
    assert s_ellipse.kind == SegmentKind.ELLIPSE
    assert len(vp.overlap_rects) >= 1

    # 3. Draw Polygon interactively + Enter close (s0003)
    win.set_active_tool(ViewportTool.POLYGON)
    for px, py in ((160, 20), (220, 24), (210, 80), (155, 72)):
        _mouse_press(vp, vp.canonical_to_view(px, py))
        _mouse_release(vp, vp.canonical_to_view(px, py))
    QTest.keyClick(vp, Qt.Key.Key_Return)
    s_poly = win.controller.manifest.segments[-1]
    assert s_poly.kind == SegmentKind.POLYGON

    # 4. Draw Bézier interactively with tangent drag + Enter close (s0004)
    win.set_active_tool(ViewportTool.BEZIER)
    for ax, ay in ((30, 120), (100, 115), (95, 185)):
        p_anc = vp.canonical_to_view(ax, ay)
        p_tan = vp.canonical_to_view(ax + 12, ay + 6)
        _mouse_drag(vp, p_anc, p_tan)
    QTest.keyClick(vp, Qt.Key.Key_Return)
    s_bezier = win.controller.manifest.segments[-1]
    assert s_bezier.kind == SegmentKind.BEZIER

    # 5. Draw Freehand stroke interactively (s0005)
    win.set_active_tool(ViewportTool.FREEHAND)
    fh_pts = [(150, 120), (205, 122), (215, 175), (160, 182), (148, 145)]
    _mouse_press(vp, vp.canonical_to_view(*fh_pts[0]))
    for fx, fy in fh_pts[1:]:
        _mouse_move(vp, vp.canonical_to_view(fx, fy), pressed=True)
    _mouse_release(vp, vp.canonical_to_view(*fh_pts[-1]))
    s_free = win.controller.manifest.segments[-1]
    assert s_free.kind == SegmentKind.FREEHAND

    # 6. Cut draft s_rect into two complementary adjacent Partition segments (s0006, s0007)
    win.select_segment(s_rect.id)
    win.set_active_tool(ViewportTool.CUT)
    _mouse_drag(vp, vp.canonical_to_view(10, 46), vp.canonical_to_view(105, 46))
    segs = win.controller.manifest.segments
    assert len(segs) == 6
    part_segs = [s for s in segs if s.kind == SegmentKind.PARTITION]
    assert len(part_segs) == 2
    assert part_segs[0].mask.area_px + part_segs[1].mask.area_px == s_rect.bbox.area

    # Verify all 6 SegmentStates render distinct chips and kind badges cleanly in Inspector
    all_six_states = [
        SegmentState.DRAFT,
        SegmentState.EXPORTED,
        SegmentState.EDITED,
        SegmentState.REPLACED,
        SegmentState.MISSING,
        SegmentState.REJECTED,
    ]
    for seg_obj, st in zip(segs, all_six_states, strict=True):
        win.controller.set_segment_state(seg_obj.id, st)
    win.refresh()

    rows = win.inspector.row_widgets()
    assert len(rows) == 6
    rendered_chips = {r.status_chip.text() for r in rows}
    assert rendered_chips == set(STATE_LABELS.values())
    assert len(set(STATE_CHIP_STYLES.values())) == 6

    rendered_kinds = {r.kind_badge.text() for r in rows}
    assert {
        KIND_LABELS[SegmentKind.ELLIPSE],
        KIND_LABELS[SegmentKind.POLYGON],
        KIND_LABELS[SegmentKind.BEZIER],
        KIND_LABELS[SegmentKind.FREEHAND],
        KIND_LABELS[SegmentKind.PARTITION],
    }.issubset(rendered_kinds)

    # Verify Z-order Up / Down buttons reorder deterministically
    ordered_before = [s.id for s in sorted(segs, key=lambda s: (s.z, s.id))]
    bottom_id = ordered_before[0]
    second_id = ordered_before[1]
    win.select_segment(bottom_id)
    assert win.inspector.z_up_btn.isEnabled()
    assert not win.inspector.z_down_btn.isEnabled()

    QTest.mouseClick(win.inspector.z_up_btn, Qt.MouseButton.LeftButton)
    ordered_after_up = [
        s.id for s in sorted(win.controller.manifest.segments, key=lambda s: (s.z, s.id))
    ]
    assert ordered_after_up[0] == second_id
    assert ordered_after_up[1] == bottom_id

    assert win.inspector.z_down_btn.isEnabled()
    QTest.mouseClick(win.inspector.z_down_btn, Qt.MouseButton.LeftButton)
    ordered_after_down = [
        s.id for s in sorted(win.controller.manifest.segments, key=lambda s: (s.z, s.id))
    ]
    assert ordered_after_down == ordered_before
    assert not win.grab().isNull()


def test_open_project_missing_base_switches_to_reconstruction_and_shows_banner(
    qtbot,
    tmp_path: Path,
) -> None:
    win = MainWindow()
    qtbot.addWidget(win)
    win.show()

    img_path = tmp_path / "orig.png"
    win.controller.codec.save_png(_synthetic_rgba(64, 64), img_path)
    proj_dir = tmp_path / "saved.cxproj"
    assert win.open_image_path(img_path, project_dir=proj_dir)

    s1 = win.add_rect_segment(RectI(0, 0, 32, 64))
    s2 = win.add_rect_segment(RectI(32, 0, 32, 64))
    assert s1 is not None and s2 is not None
    win.export_all_to(tmp_path / "batch_out")
    win.save_project_to(proj_dir)

    # Delete base.png and s0002's piece to trigger incomplete reconstruction mode
    (proj_dir / "base.png").unlink()
    (proj_dir / "pieces" / f"{s2.id}.png").unlink()

    win2 = MainWindow()
    qtbot.addWidget(win2)
    win2.show()
    assert win2.open_project_path(proj_dir)
    assert win2.controller.reconstruction_mode is True
    assert win2.controller.mode == "reconstruction"
    assert win2.error_banner.isVisible()
    assert win2.error_banner.error_code == ErrorCode.E_INCOMPLETE_COVERAGE

    rec_dlg = win2.trigger_rebuild(modal=False, default_out_path=tmp_path / "rebuilt_out.png")
    assert isinstance(rec_dlg, ReconstructionDialog)
    qtbot.addWidget(rec_dlg)
    assert not rec_dlg.export_btn.isEnabled()
    rec_dlg.allow_incomplete_checkbox.setChecked(True)
    assert rec_dlg.export_btn.isEnabled()
    QTest.mouseClick(rec_dlg.export_btn, Qt.MouseButton.LeftButton)
    assert (tmp_path / "rebuilt_out.png").is_file()


def test_batch_folder_import_and_bundle_export_workflow(qtbot, tmp_path: Path) -> None:
    win = MainWindow()
    qtbot.addWidget(win)
    win.show()

    base = _synthetic_rgba(160, 120)
    img_path = tmp_path / "page.png"
    win.controller.codec.save_png(base, img_path)
    assert win.open_image_path(img_path, project_dir=tmp_path / "work.cxproj")

    s1 = win.add_rect_segment(RectI(10, 10, 32, 24))
    s2 = win.add_rect_segment(RectI(60, 40, 28, 28))
    assert s1 is not None and s2 is not None

    batch_dir = tmp_path / "batch_edit"
    exported = win.export_all_to(batch_dir)
    assert exported is not None and len(exported) == 2

    # Modify s1, leave s2 unchanged, add wrong-size s2 duplicate? No, add wrong-size s3 & notes.png
    s3 = win.add_rect_segment(RectI(100, 70, 24, 24))
    assert s3 is not None
    win.export_piece_to(batch_dir / f"{s3.id}.png", seg_id=s3.id)

    p1 = win.controller.codec.decode_image(batch_dir / f"{s1.id}.png").data.copy()
    p1[2, 3] = (255, 0, 128, 255)
    win.controller.codec.save_png(p1, batch_dir / f"{s1.id}.png")

    # Overwrite s3 with wrong dimensions -> rejected (never auto-applied!)
    win.controller.codec.save_png(_synthetic_rgba(19, 19), batch_dir / f"{s3.id}.png")
    # Add unmatched file
    win.controller.codec.save_png(_synthetic_rgba(16, 16), batch_dir / "reference_sheet.png")

    dlg = win.import_batch_folder(batch_dir, modal=False)
    assert isinstance(dlg, BatchSummaryDialog)
    qtbot.addWidget(dlg)

    assert len(dlg.report.matched) == 1
    assert len(dlg.report.unchanged) == 1
    assert len(dlg.report.unmatched) == 1
    assert len(dlg.report.rejected) == 1
    assert win.controller.get_segment(s1.id).state == SegmentState.REPLACED
    assert win.controller.get_segment(s3.id).state == SegmentState.EXPORTED
    assert win.controller.composite_raster is not None
    assert tuple(win.controller.composite_raster[12, 13]) == (255, 0, 128, 255)

    bundle_out = win.export_bundle_to(tmp_path / "portable.cxpz")
    assert bundle_out is not None and bundle_out.is_file()

