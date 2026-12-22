"""GUI tests for Foreground Protection / Fog Masking workflow in MainWindow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt

from comix_imgedit.core import Engine
from comix_imgedit.io import Codec, ProjectStore
from comix_imgedit.ui.main_window import MainWindow
from comix_imgedit.ui.viewport import ViewportTool


def _make_scene_png(path: Path, w: int = 180, h: int = 120) -> np.ndarray:
    xs = np.arange(w, dtype=np.uint16)[None, :]
    ys = np.arange(h, dtype=np.uint16)[:, None]
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[..., 0] = ((xs * 2 + 20) & 0xFF).astype(np.uint8)
    arr[..., 1] = ((ys * 3 + 40) & 0xFF).astype(np.uint8)
    arr[..., 2] = (((xs + ys) * 5) & 0xFF).astype(np.uint8)
    arr[..., 3] = np.where((xs + ys) % 9 == 0, 0, 255).astype(np.uint8)
    Codec().save_png(arr, path)
    return arr


def test_gui_fog_mode_switching_tools_and_full_roundtrip(qtbot, tmp_path: Path) -> None:
    img_path = tmp_path / "portrait.png"
    orig = _make_scene_png(img_path)

    win = MainWindow(
        engine=Engine(),
        codec=Codec(),
        store=ProjectStore(),
        output_dir=tmp_path / "out",
    )
    qtbot.addWidget(win)
    win.show()

    assert win.open_image_path(img_path)
    assert win.workspace_mode == "segments"

    # Switch to Fog Mask mode
    win.mode_fog_btn.click()
    assert win.workspace_mode == "fog"
    assert win.left_rail_stack.currentIndex() == 1
    assert win.right_pane_stack.currentIndex() == 1
    assert win.viewport.tool == ViewportTool.FOG_BRUSH

    # Brush size slider updates viewport radius
    win.fog_panel.brush_size_spin.setValue(18)
    assert win.viewport._fog_brush_radius == 18.0

    # Switch through fog tools
    win.fog_eraser_btn.click()
    assert win.viewport.tool == ViewportTool.FOG_ERASER
    win.fog_cloud_btn.click()
    assert win.viewport.tool == ViewportTool.FOG_CLOUD
    win.fog_circle_btn.click()
    assert win.viewport.tool == ViewportTool.FOG_CIRCLE

    # Create multiple disconnected foreground masks (brush + cloud + polygon + rect)
    assert win.apply_fog_brush([(30.0, 30.0), (50.0, 50.0)], 10.0, erase=False)
    assert win.apply_fog_shape("cloud", {"cx": 135.0, "cy": 45.0, "radius": 18.0})
    assert win.apply_fog_shape(
        "polygon",
        {"points": [(75.0, 70.0), (105.0, 72.0), (95.0, 105.0), (70.0, 98.0)]},
    )
    assert win.apply_fog_shape("rect", {"x": 10, "y": 90, "w": 20, "h": 20})

    # Expand and contract via panel buttons
    px_before = int(np.count_nonzero(win.controller.fog_mask))
    win.fog_panel.morph_step_spin.setValue(2)
    win.fog_panel.expand_btn.click()
    px_exp = int(np.count_nonzero(win.controller.fog_mask))
    assert px_exp > px_before
    win.perform_undo()
    assert int(np.count_nonzero(win.controller.fog_mask)) == px_before

    mask_saved = win.controller.fog_mask.copy()
    prot = mask_saved > 0
    bg = ~prot

    # Verify view mode switching distinguishes Fog Preview vs Opaque Export
    win.fog_panel.view_export_btn.click()
    assert win.controller.fog_view_mode == "export_preview"
    assert "solid white" in win.fog_panel.mode_hint_label.text().lower()
    win.fog_panel.view_fog_btn.click()
    assert win.controller.fog_view_mode == "fog_preview"

    # Export opaque-white masked PNG
    masked_path = tmp_path / "portrait_fog_masked.png"
    assert win.export_fog_masked_to(masked_path) == masked_path
    masked_arr = Codec().decode_image(masked_path).data
    assert np.all(masked_arr[prot] == np.array([255, 255, 255, 255], dtype=np.uint8))
    assert np.array_equal(masked_arr[bg], orig[bg])

    # Externally edit background (and modify inside white fog region too)
    ext_arr = masked_arr.copy()
    ext_arr[..., 1] = np.bitwise_xor(ext_arr[..., 1], np.uint8(0x66))
    ext_path = tmp_path / "portrait_bg_edited.png"
    Codec().save_png(ext_arr, ext_path)

    # Wrong-size file must fail cleanly via ErrorBanner without applying
    wrong_path = tmp_path / "wrong.png"
    Codec().save_png(ext_arr[:, :-3], wrong_path)
    assert win.trigger_fog_reimport_dialog(wrong_path, modal=False) is None
    assert win.error_banner.isVisible()
    assert win.controller.fog_edited_bg is None

    # Reimport valid edited background through FogReimportDialog
    dlg = win.trigger_fog_reimport_dialog(ext_path, modal=False)
    assert dlg is not None
    qtbot.addWidget(dlg)
    dlg.set_preview_mode("diff")
    dlg.set_preview_mode("before")
    qtbot.keyClick(dlg, Qt.Key.Key_Tab)
    assert dlg._mode == "after"
    dlg.accept()

    assert win.controller.fog_edited_bg is not None
    assert win.fog_panel.bg_status_chip.text() == "Edited BG loaded"

    # Toggle Show Fog off -> reveals original foreground over edited background
    win.fog_panel.show_fog_check.setChecked(False)
    assert win.controller.fog_visible is False
    win.fog_panel.view_reconstructed_btn.click()
    assert win.controller.fog_view_mode == "reconstructed"

    # Export final reconstructed PNG and assert exact pixel preservation
    final_path = tmp_path / "portrait_final.png"
    assert win.export_fog_final_to(final_path) == final_path
    final_arr = Codec().decode_image(final_path).data
    assert np.array_equal(final_arr[prot], orig[prot])
    assert np.array_equal(final_arr[bg], ext_arr[bg])

    # Optional boundary blend toggle updates controller & panel cleanly
    win.fog_panel.blend_mode_radio.setChecked(True)
    win.fog_panel.blend_radius_spin.setValue(3)
    assert win.controller.fog_blend_enabled is True
    assert win.controller.fog_blend_radius_px == 3
    win.fog_panel.exact_mode_radio.setChecked(True)
    assert win.controller.fog_blend_enabled is False

    # Save .cxproj, reopen in fresh MainWindow, verify mask + edited BG + exact output preserved
    proj_dir = tmp_path / "portrait_fog.cxproj"
    assert win.save_project_to(proj_dir) == proj_dir

    win2 = MainWindow(
        engine=Engine(),
        codec=Codec(),
        store=ProjectStore(),
        output_dir=tmp_path / "out",
    )
    qtbot.addWidget(win2)
    assert win2.open_project_path(proj_dir)
    win2.set_workspace_mode("fog")
    assert win2.controller.fog_mask is not None
    assert np.array_equal(win2.controller.fog_mask, mask_saved)
    assert Engine().rasters_equal(
        win2.controller.get_fog_reconstructed_raster(), final_arr, "strict"
    )
    assert win2.fog_panel.show_fog_check.isChecked() is False

    # Switch back to Segments mode and verify existing segmentation still works
    win2.set_workspace_mode("segments")
    assert win2.workspace_mode == "segments"
    seg = win2.add_rect_segment(win2.controller.engine.validate_rect(
        __import__("comix_imgedit.contracts", fromlist=["RectI"]).RectI(10, 10, 24, 24),
        180,
        120,
    ))
    assert seg is not None


def test_gui_fog_tool_icons_realtime_stroke_and_low_latency(qtbot, tmp_path: Path) -> None:
    """Verify tool icons, simultaneous real-time painting during drag, and snappy latency."""
    import time

    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent

    # Realistic full-HD canvas (1080x1920) to verify zero-latency responsiveness
    img_path = tmp_path / "hd_scene.png"
    arr = np.full((1920, 1080, 4), [110, 130, 155, 255], dtype=np.uint8)
    Codec().save_png(arr, img_path)

    win = MainWindow(
        engine=Engine(),
        codec=Codec(),
        store=ProjectStore(),
        output_dir=tmp_path / "out",
    )
    qtbot.addWidget(win)
    win.resize(1280, 800)
    win.show()
    assert win.open_image_path(img_path)
    win.mode_fog_btn.click()

    # Every mode & fog tool button must have a crisp non-null vector icon
    assert not win.mode_fog_btn.icon().isNull()
    assert not win.mode_segments_btn.icon().isNull()
    for btn in win._fog_tool_button_map.values():
        assert not btn.icon().isNull()

    vp = win.viewport
    vp.set_fog_brush_radius(28.0)

    def _send_mouse(etype: QEvent.Type, pt: QPointF, btn: Qt.MouseButton, btns: Qt.MouseButton):
        ev = QMouseEvent(
            etype,
            pt,
            vp.mapToGlobal(pt),
            btn,
            btns,
            Qt.KeyboardModifier.NoModifier,
        )
        if etype == QEvent.Type.MouseButtonPress:
            vp.mousePressEvent(ev)
        elif etype == QEvent.Type.MouseMove:
            vp.mouseMoveEvent(ev)
        elif etype == QEvent.Type.MouseButtonRelease:
            vp.mouseReleaseEvent(ev)

    # Start a live brush drag on the 1080x1920 canvas
    p0 = vp.canonical_to_view(300.0, 400.0)
    _send_mouse(
        QEvent.Type.MouseButtonPress, p0, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton
    )
    # Fog pixels MUST appear immediately on press BEFORE mouseRelease!
    assert vp._live_fog_mask is not None
    assert int(vp._live_fog_mask[400, 300]) == 255
    assert vp._fog_overlay_arr is not None
    assert int(vp._fog_overlay_arr[400, 300, 3]) > 0

    move_times_ms: list[float] = []
    for i in range(1, 31):
        pi = vp.canonical_to_view(300.0 + i * 10.0, 400.0 + i * 6.0)
        t0 = time.perf_counter()
        _send_mouse(
            QEvent.Type.MouseMove, pi, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton
        )
        move_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Mid-stroke pixels are already live in the overlay!
    assert int(vp._live_fog_mask[490, 450]) == 255
    assert int(vp._fog_overlay_arr[490, 450, 3]) > 0

    # Release commits cleanly in a single fast delta undo step
    t_rel0 = time.perf_counter()
    p_end = vp.canonical_to_view(600.0, 580.0)
    _send_mouse(
        QEvent.Type.MouseButtonRelease, p_end, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    )
    rel_ms = (time.perf_counter() - t_rel0) * 1000.0

    avg_move_ms = sum(move_times_ms) / len(move_times_ms)
    assert avg_move_ms < 8.0, f"Brush move too slow: {avg_move_ms:.2f} ms"
    assert rel_ms < 25.0, f"Brush release commit too slow: {rel_ms:.2f} ms"
    assert win.controller.fog_mask is not None
    assert int(win.controller.fog_mask[490, 450]) == 255

    # Live Eraser removes pixels simultaneously during drag
    win.fog_eraser_btn.click()
    pe = vp.canonical_to_view(450.0, 490.0)
    _send_mouse(
        QEvent.Type.MouseButtonPress, pe, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton
    )
    assert int(vp._live_fog_mask[490, 450]) == 0
    assert int(vp._fog_overlay_arr[490, 450, 3]) == 0
    _send_mouse(
        QEvent.Type.MouseButtonRelease, pe, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    )
    assert int(win.controller.fog_mask[490, 450]) == 0

    # [ and ] keyboard resize shortcuts work smoothly
    cur_r = win.fog_panel.brush_size_spin.value()
    qtbot.keyClick(vp, Qt.Key.Key_BracketRight)
    assert win.fog_panel.brush_size_spin.value() > cur_r
    qtbot.keyClick(vp, Qt.Key.Key_BracketLeft)
    assert win.fog_panel.brush_size_spin.value() == cur_r

    # Hover + Cloud Stamp live silhouette paint must render cleanly without error
    win.fog_cloud_btn.click()
    vp._hover_view = vp.canonical_to_view(500.0, 600.0)
    vp._has_hover = True
    assert not vp.grab().isNull()
