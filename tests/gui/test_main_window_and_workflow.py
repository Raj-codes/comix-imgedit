"""Offscreen pytest-qt GUI workflow tests for MainWindow, Viewport, Inspector, and ReplaceReview."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest

from comix_imgedit.contracts import ErrorCode, RectI, SegmentState
from comix_imgedit.testing.fakes import FakeCodec, FakeEngine, FakeProjectStore
from comix_imgedit.ui.main_window import MainWindow
from comix_imgedit.ui.replace_review import ReviewMode
from comix_imgedit.ui.viewport import ViewportTool, ViewportWidget


def _synthetic_rgba(w: int, h: int) -> np.ndarray:
    xs = np.broadcast_to(np.arange(w, dtype=np.uint32)[None, :], (h, w))
    ys = np.broadcast_to(np.arange(h, dtype=np.uint32)[:, None], (h, w))
    r = ((xs * 3 + 11) & 0xFF).astype(np.uint8)
    g = ((ys * 5 + 29) & 0xFF).astype(np.uint8)
    b = (((xs ^ ys) * 7 + 53) & 0xFF).astype(np.uint8)
    a = np.full((h, w), 255, dtype=np.uint8)
    return np.ascontiguousarray(np.stack([r, g, b, a], axis=-1))


def _send_float_mouse_drag(
    widget: ViewportWidget,
    start_view: QPointF,
    end_view: QPointF,
    *,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
) -> None:
    """Send exact subpixel QMouseEvents (press -> move -> release) to test view transforms."""
    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        start_view,
        widget.mapToGlobal(start_view.toPoint()),
        button,
        button,
        Qt.KeyboardModifier.NoModifier,
    )
    mid_view = QPointF(
        (start_view.x() + end_view.x()) * 0.5,
        (start_view.y() + end_view.y()) * 0.5,
    )
    move1 = QMouseEvent(
        QEvent.Type.MouseMove,
        mid_view,
        widget.mapToGlobal(mid_view.toPoint()),
        Qt.MouseButton.NoButton,
        button,
        Qt.KeyboardModifier.NoModifier,
    )
    move2 = QMouseEvent(
        QEvent.Type.MouseMove,
        end_view,
        widget.mapToGlobal(end_view.toPoint()),
        Qt.MouseButton.NoButton,
        button,
        Qt.KeyboardModifier.NoModifier,
    )
    release = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        end_view,
        widget.mapToGlobal(end_view.toPoint()),
        button,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    for ev in (press, move1, move2, release):
        widget.event(ev)


def _make_window(qtbot) -> MainWindow:
    win = MainWindow(
        engine=FakeEngine(),
        codec=FakeCodec(),
        store=FakeProjectStore(),
    )
    qtbot.addWidget(win)
    win.show()
    return win


def test_empty_state_to_open_image_shows_raster(qtbot, tmp_path: Path) -> None:
    win = _make_window(qtbot)
    assert win.center_stack.currentWidget() is win.empty_state_widget
    assert not win.viewport.has_raster
    assert not win.export_piece_btn.isEnabled()
    assert not win.export_image_btn.isEnabled()

    img_arr = _synthetic_rgba(320, 200)
    img_path = tmp_path / "canvas.png"
    FakeCodec().save_png(img_arr, img_path)

    ok = win.open_image_path(img_path, project_dir=tmp_path / "proj")
    assert ok
    assert win.center_stack.currentWidget() is win.viewport
    assert win.viewport.has_raster
    assert win.viewport.canvas_size == (320, 200)
    assert win.viewport.mip_count >= 4
    assert win.export_image_btn.isEnabled()
    assert "320×200" in win.canvas_size_label.text()
    assert "RGBA8 / sRGB" in win.format_label.text()

    # Verify mip selection rule: mip > 0 only when zoom < 1.0, mip == 0 at zoom >= 1.0
    win.viewport.set_zoom(0.25)
    assert win.viewport.select_mip_level() == 2
    win.viewport.set_zoom(1.0)
    assert win.viewport.select_mip_level() == 0
    win.viewport.set_zoom(12.0)
    assert win.viewport.select_mip_level() == 0

    # Render offscreen frame including pixel grid at >= 8x zoom
    rendered = win.grab()
    assert not rendered.isNull()


def test_zoom_independence_at11_simulated_mouse_events(qtbot, tmp_path: Path) -> None:
    """Drawing the same canonical rect at 12.5%, 100%, and 3200% yields identical results."""
    img_arr = _synthetic_rgba(512, 384)
    img_path = tmp_path / "zoom_ref.png"
    FakeCodec().save_png(img_arr, img_path)

    target_x0, target_y0 = 137, 89
    target_x1, target_y1 = 184, 126
    expected_rect = RectI(target_x0, target_y0, target_x1 - target_x0, target_y1 - target_y0)

    inspector_rects: list[RectI] = []
    extracted_patches: list[np.ndarray] = []

    for idx, zoom_factor in enumerate((0.125, 1.0, 32.0)):
        win = _make_window(qtbot)
        win.open_image_path(img_path, project_dir=tmp_path / f"proj_{idx}")
        win.set_active_tool(ViewportTool.RECT)

        vp = win.viewport
        vp.set_zoom(zoom_factor)
        # Center pan near target so view coordinates are realistic at 3200% as well
        vp.set_pan(40.0 - target_x0 * zoom_factor, 30.0 - target_y0 * zoom_factor)
        assert pytest.approx(vp.zoom) == zoom_factor

        # Add small sub-quarter-pixel canonical jitter (< 0.25 px) to verify nearest-int edge snap
        p_start = vp.canonical_to_view(target_x0 + 0.15, target_y0 - 0.12)
        p_end = vp.canonical_to_view(target_x1 - 0.18, target_y1 + 0.14)
        _send_float_mouse_drag(vp, p_start, p_end)

        assert win.controller.manifest is not None
        assert len(win.controller.manifest.segments) == 1
        seg = win.controller.manifest.segments[0]
        assert seg.bbox == expected_rect
        assert win.inspector.rect_values() == expected_rect

        inspector_rects.append(win.inspector.rect_values())
        patch = win.controller.extract_segment_current_patch(seg.id)
        extracted_patches.append(patch)
        win.close()

    assert inspector_rects[0] == inspector_rects[1] == inspector_rects[2] == expected_rect
    assert np.array_equal(extracted_patches[0], extracted_patches[1])
    assert np.array_equal(extracted_patches[1], extracted_patches[2])
    assert np.array_equal(
        extracted_patches[0],
        img_arr[target_y0:target_y1, target_x0:target_x1],
    )


@pytest.mark.parametrize(
    "bad_coords",
    [
        (10, 10, 0, 32),      # zero-area width
        (10, 10, 32, 0),      # zero-area height
        (10, 10, -8, 16),     # negative width
        (-5, 10, 20, 20),     # negative x
        (10, -1, 20, 20),     # negative y
        (240, 10, 30, 20),    # x + w > 256 (out-of-bounds)
        (10, 180, 20, 25),    # y + h > 192 (out-of-bounds)
    ],
)
def test_inspector_rejects_invalid_typed_geometry_without_creating_segment(
    qtbot,
    tmp_path: Path,
    bad_coords: tuple[int, int, int, int],
) -> None:
    win = _make_window(qtbot)
    img_path = tmp_path / "geom_test.png"
    FakeCodec().save_png(_synthetic_rgba(256, 192), img_path)
    win.open_image_path(img_path, project_dir=tmp_path / "proj")
    sha_before = win.controller.composite_sha256()

    bx, by, bw, bh = bad_coords
    win.inspector.x_spin.setValue(bx)
    win.inspector.y_spin.setValue(by)
    win.inspector.w_spin.setValue(bw)
    win.inspector.h_spin.setValue(bh)

    QTest.mouseClick(win.inspector.apply_btn, Qt.MouseButton.LeftButton)

    assert win.error_banner.isVisible()
    assert win.error_banner.error_code == ErrorCode.E_INVALID_GEOMETRY
    assert win.inspector.error_label.isVisible()
    assert win.controller.manifest is not None
    assert len(win.controller.manifest.segments) == 0
    assert win.controller.composite_sha256() == sha_before


def test_replace_review_modes_stats_cancel_apply_and_undo_redo(qtbot, tmp_path: Path) -> None:
    win = _make_window(qtbot)
    codec = FakeCodec()
    base_arr = _synthetic_rgba(240, 180)
    img_path = tmp_path / "comic.png"
    codec.save_png(base_arr, img_path)

    win.open_image_path(img_path, project_dir=tmp_path / "proj")
    base_sha = win.controller.composite_sha256()

    seg = win.add_rect_segment(RectI(60, 40, 32, 24), name="Speech bubble")
    assert seg is not None

    # Attach partial binary mask to verify inside-mask & outside-mask ("will be ignored") stats
    mask = np.zeros((24, 32), dtype=np.uint8)
    mask[4:20, 4:28] = 255
    win.controller.masks[seg.id] = mask

    exported_path = win.export_piece_to(tmp_path / "s0001_out.png", seg_id=seg.id)
    assert exported_path is not None and exported_path.is_file()
    assert win.inspector.is_locked
    assert win.inspector.lock_badge.isVisible()
    assert win.inspector.duplicate_btn.isVisible()

    # Craft replacement PNG with 10 changed pixels inside mask and 5 changed pixels outside mask
    candidate = win.controller.extract_segment_current_patch(seg.id).copy()
    for i in range(10):
        candidate[6, 6 + i] = (255, 10, 20, 255)
    for j in range(5):
        candidate[1, 1 + j] = (40, 250, 90, 255)
    repl_path = tmp_path / "s0001_edited.png"
    codec.save_png(candidate, repl_path)

    # 1. Open Replace Review modal (non-blocking handle) and verify A/B, Swipe, Diff & Stats
    dlg = win.trigger_replace_dialog(repl_path, seg_id=seg.id, modal=False)
    assert dlg is not None and not isinstance(dlg, bool)
    qtbot.addWidget(dlg)

    assert dlg.view_mode == ReviewMode.AB
    assert dlg.ab_showing_replacement is True
    QTest.keyClick(dlg, Qt.Key.Key_Tab)
    assert dlg.ab_showing_replacement is False
    QTest.keyClick(dlg, Qt.Key.Key_Tab)
    assert dlg.ab_showing_replacement is True

    QTest.mouseClick(dlg.swipe_mode_btn, Qt.MouseButton.LeftButton)
    assert dlg.view_mode == ReviewMode.SWIPE
    assert dlg.swipe_slider.isVisible()
    dlg.set_swipe_percent(25)
    assert pytest.approx(dlg.preview_canvas.swipe_ratio) == 0.25
    assert not dlg.grab().isNull()

    QTest.mouseClick(dlg.diff_mode_btn, Qt.MouseButton.LeftButton)
    assert dlg.view_mode == ReviewMode.DIFF
    assert not dlg.grab().isNull()

    assert "10 /" in dlg.inside_mask_label.text()
    assert "5 px" in dlg.outside_mask_label.text()
    assert "will be ignored" in dlg.outside_mask_label.text()
    assert "32×24" in dlg.dimensions_label.text()
    assert "OK" in dlg.bit_depth_label.text()
    assert "Match" in dlg.icc_profile_label.text()

    # 2. Cancel leaves document completely unchanged
    QTest.mouseClick(dlg.cancel_btn, Qt.MouseButton.LeftButton)
    assert win.controller.composite_sha256() == base_sha
    assert win.controller.get_segment(seg.id).state == SegmentState.EXPORTED

    # 3. Re-open and Apply updates composite inside mask only (outside mask untouched!)
    dlg2 = win.trigger_replace_dialog(repl_path, seg_id=seg.id, modal=False)
    assert dlg2 is not None and not isinstance(dlg2, bool)
    qtbot.addWidget(dlg2)
    QTest.mouseClick(dlg2.apply_btn, Qt.MouseButton.LeftButton)

    assert win.controller.get_segment(seg.id).state == SegmentState.REPLACED
    replaced_sha = win.controller.composite_sha256()
    assert replaced_sha != base_sha

    assert win.controller.composite_raster is not None
    # Inside mask pixel at (60 + 6, 40 + 6) updated
    assert tuple(win.controller.composite_raster[46, 66]) == (255, 10, 20, 255)
    # Outside mask pixel at (60 + 1, 40 + 1) strictly equals original base_arr!
    assert tuple(win.controller.composite_raster[41, 61]) == tuple(base_arr[41, 61])

    # 4. Undo / Redo reverts and reapplies bit-for-bit
    assert win.undo_btn.isEnabled()
    QTest.mouseClick(win.undo_btn, Qt.MouseButton.LeftButton)
    assert win.controller.composite_sha256() == base_sha
    assert np.array_equal(win.controller.composite_raster, base_arr)

    assert win.redo_btn.isEnabled()
    QTest.mouseClick(win.redo_btn, Qt.MouseButton.LeftButton)
    assert win.controller.composite_sha256() == replaced_sha
    assert tuple(win.controller.composite_raster[46, 66]) == (255, 10, 20, 255)

    # 5. Off-UI-thread async PNG export writes exact composite
    final_out = tmp_path / "final_export.png"
    with qtbot.waitSignal(win.export_completed, timeout=4000):
        win.export_image_async(final_out)
    decoded_out = codec.decode_image(final_out)
    assert np.array_equal(decoded_out.data, win.controller.composite_raster)


def test_wrong_size_png_triggers_e_size_mismatch_banner_unchanged_hash(
    qtbot,
    tmp_path: Path,
) -> None:
    win = _make_window(qtbot)
    codec = FakeCodec()
    base_arr = _synthetic_rgba(200, 160)
    img_path = tmp_path / "base.png"
    codec.save_png(base_arr, img_path)

    win.open_image_path(img_path, project_dir=tmp_path / "proj")
    sha_before = win.controller.composite_sha256()

    seg = win.add_rect_segment(RectI(40, 30, 32, 32))
    assert seg is not None
    win.export_piece_to(seg_id=seg.id)

    wrong_png = tmp_path / "s0001_wrong.png"
    codec.save_png(_synthetic_rgba(33, 32), wrong_png)

    res = win.trigger_replace_dialog(wrong_png, seg_id=seg.id, modal=False)
    assert res is None
    assert win.error_banner.isVisible()
    assert win.error_banner.error_code == ErrorCode.E_SIZE_MISMATCH
    banner_msg = win.error_banner.text()
    assert "33x32" in banner_msg
    assert "32x32" in banner_msg
    assert "Nothing was applied" in banner_msg
    assert win.controller.composite_sha256() == sha_before
    assert np.array_equal(win.controller.composite_raster, base_arr)


def test_draft_keyboard_nudge_corner_resize_and_dirty_mip_consistency(
    qtbot,
    tmp_path: Path,
) -> None:
    win = _make_window(qtbot)
    base_arr = _synthetic_rgba(257, 193)  # Intentionally odd dims to exercise odd-edge mips
    img_path = tmp_path / "odd_canvas.png"
    FakeCodec().save_png(base_arr, img_path)
    win.open_image_path(img_path, project_dir=tmp_path / "proj")

    seg = win.add_rect_segment(RectI(50, 40, 30, 20))
    assert seg is not None

    # Arrow key nudge 1 px right, Shift+Down 10 px down
    win.viewport.setFocus()
    QTest.keyClick(win.viewport, Qt.Key.Key_Right)
    assert win.controller.get_segment(seg.id).bbox == RectI(51, 40, 30, 20)

    QTest.keyClick(win.viewport, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
    assert win.controller.get_segment(seg.id).bbox == RectI(51, 50, 30, 20)

    # Drag bottom-right corner handle to resize to w=40, h=25
    win.viewport.set_zoom(1.0)
    win.viewport.set_pan(0.0, 0.0)
    se_corner = win.viewport.canonical_to_view(81.0, 70.0)
    new_se = win.viewport.canonical_to_view(91.0, 75.0)
    _send_float_mouse_drag(win.viewport, se_corner, new_se)
    assert win.controller.get_segment(seg.id).bbox == RectI(51, 50, 40, 25)

    # Dirty-rect mip update equals full mip rebuild bit-for-bit across all pyramid levels
    modified_canvas = base_arr.copy()
    dirty_rect = RectI(51, 50, 40, 25)
    modified_canvas[50:75, 51:91] = (200, 90, 30, 255)
    win.viewport.update_region(dirty_rect, modified_canvas)

    fresh_vp = ViewportWidget()
    qtbot.addWidget(fresh_vp)
    fresh_vp.set_raster(modified_canvas, fit=False)

    assert len(win.viewport._level_arrays) == len(fresh_vp._level_arrays)
    for lvl_idx, (inc_arr, full_arr) in enumerate(
        zip(win.viewport._level_arrays, fresh_vp._level_arrays, strict=True)
    ):
        assert np.array_equal(inc_arr, full_arr), f"Mip mismatch at level {lvl_idx}"


def test_viewport_visible_rect_paint_budget_1080p_and_8k(qtbot) -> None:
    import time

    vp = ViewportWidget()
    qtbot.addWidget(vp)
    vp.resize(1280, 720)
    vp.show()

    # 1080x1920 paint budget <= 16 ms
    arr_1080 = np.zeros((1920, 1080, 4), dtype=np.uint8)
    arr_1080[..., 3] = 255
    vp.set_raster(arr_1080, fit=True)
    vp.repaint()  # warm-up
    t0 = time.perf_counter()
    for _ in range(5):
        vp.repaint()
    avg_1080_ms = ((time.perf_counter() - t0) / 5.0) * 1000.0
    assert avg_1080_ms <= 16.0, f"1080x1920 paint took {avg_1080_ms:.2f} ms"

    # 8K (7680x4320) paint budget <= 33 ms
    arr_8k = np.zeros((4320, 7680, 4), dtype=np.uint8)
    arr_8k[..., 3] = 255
    vp.set_raster(arr_8k, fit=True)
    vp.repaint()  # warm-up
    t1 = time.perf_counter()
    for _ in range(5):
        vp.repaint()
    avg_8k_ms = ((time.perf_counter() - t1) / 5.0) * 1000.0
    assert avg_8k_ms <= 33.0, f"8K paint took {avg_8k_ms:.2f} ms"
