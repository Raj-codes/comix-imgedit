"""GUI tests for the dedicated Segment Resizer tab and live segmentation integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from comix_imgedit.contracts import ErrorCode, RectI, SegmentKind, SegmentState
from comix_imgedit.core import Engine, rasterize_ellipse
from comix_imgedit.core.resizer import CropAnchor, ResamplingMethod, ResizeFitMode
from comix_imgedit.io import Codec, ProjectStore
from comix_imgedit.ui.main_window import MainWindow


def _write_unique_base(path: Path, w: int = 200, h: int = 160) -> np.ndarray:
    xs = np.arange(w, dtype=np.uint16)[None, :]
    ys = np.arange(h, dtype=np.uint16)[:, None]
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[..., 0] = ((xs * 3 + 10) & 0xFF).astype(np.uint8)
    arr[..., 1] = ((ys * 4 + 20) & 0xFF).astype(np.uint8)
    arr[..., 2] = (((xs ^ ys) * 5) & 0xFF).astype(np.uint8)
    arr[..., 3] = 255
    Codec().save_png(arr, path)
    return arr


def _write_external_art(path: Path, w: int = 180, h: int = 90) -> np.ndarray:
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[:, : w // 2] = [235, 65, 90, 255]
    arr[:, w // 2 :] = [50, 195, 220, 255]
    Codec().save_png(arr, path)
    return arr


def test_segment_resizer_standalone_manual_resize_and_save(qtbot, tmp_path: Path) -> None:
    ext_path = tmp_path / "external_art.png"
    _write_external_art(ext_path, 180, 90)

    win = MainWindow(
        engine=Engine(),
        codec=Codec(),
        store=ProjectStore(),
        output_dir=tmp_path / "out",
    )
    qtbot.addWidget(win)
    win.show()

    # Switch to Segment Resizer tab even before opening a comic canvas
    assert not win.mode_resizer_btn.icon().isNull()
    win.mode_resizer_btn.click()
    assert win.workspace_mode == "resizer"
    assert win.workspace_stack.currentWidget() is win.segment_resizer

    # Import external image
    assert win.import_resizer_image(ext_path)
    sr = win.segment_resizer
    assert sr.source_raster is not None
    assert (sr.width_spin.value(), sr.height_spin.value()) == (180, 90)

    # Lock aspect ratio and enter manual width -> height updates proportionally
    sr.lock_aspect_check.setChecked(True)
    sr.width_spin.setValue(90)
    assert sr.height_spin.value() == 45

    # Unlock aspect ratio, test Fit / Fill / Stretch + Resampling + Save PNG
    sr.lock_aspect_check.setChecked(False)
    sr.width_spin.setValue(60)
    sr.height_spin.setValue(60)
    sr.set_fit_mode(ResizeFitMode.FIT)
    sr.set_resampling_method(ResamplingMethod.NEAREST)
    sr.set_crop_anchor(CropAnchor.CENTER)

    out_png = tmp_path / "saved_resized.png"
    assert win.save_resized_image_to(out_png) == out_png
    saved_arr = Codec().decode_image(out_png).data
    assert saved_arr.shape == (60, 60, 4)
    # Fit of 2:1 into 60x60 has transparent top/bottom 15-px letterbox margins
    assert np.all(saved_arr[:15, :, 3] == 0)
    assert np.all(saved_arr[15:45, :, 3] == 255)


def test_segment_resizer_auto_match_curved_mask_replace_undo_and_persist(
    qtbot, tmp_path: Path
) -> None:
    base_path = tmp_path / "comic_page.png"
    base_arr = _write_unique_base(base_path, 200, 160)
    ext_path = tmp_path / "replacement_panel.png"
    _write_external_art(ext_path, 240, 120)

    win = MainWindow(
        engine=Engine(),
        codec=Codec(),
        store=ProjectStore(),
        output_dir=tmp_path / "out",
    )
    qtbot.addWidget(win)
    win.show()

    assert win.open_image_path(base_path)
    # Create a rect segment (z=1) and a curved ellipse segment (z=2)
    seg_rect = win.add_rect_segment(RectI(15, 20, 50, 40), name="Box")
    assert seg_rect is not None
    ell_mask = rasterize_ellipse(130.0, 90.0, 36.0, 28.0, 200, 160)
    seg_ell = win.add_vector_segment(
        SegmentKind.ELLIPSE,
        {"type": "ellipse", "cx": 130.0, "cy": 90.0, "rx": 36.0, "ry": 28.0},
        mask_full=ell_mask,
        name="Curved Cheek",
    )
    assert seg_ell is not None
    orig_bbox = seg_ell.bbox
    orig_z = seg_ell.z
    orig_mask_crop = win.controller.masks[seg_ell.id].copy()

    # Select curved segment and switch to Segment Resizer tab
    win.select_segment(seg_ell.id)
    win.mode_resizer_btn.click()
    sr = win.segment_resizer
    assert sr.target_segment_id == seg_ell.id
    assert (sr.width_spin.value(), sr.height_spin.value()) == (
        orig_bbox.w,
        orig_bbox.h,
    )

    assert win.import_resizer_image(ext_path)
    sr.set_fit_mode(ResizeFitMode.FILL)
    sr.set_resampling_method(ResamplingMethod.LANCZOS)
    assert sr.last_result is not None
    assert (sr.last_result.target_width, sr.last_result.target_height) == (
        orig_bbox.w,
        orig_bbox.h,
    )

    # Mismatched manual dimensions must be rejected cleanly with E_SIZE_MISMATCH
    sr.auto_match_check.setChecked(False)
    sr.width_spin.setValue(orig_bbox.w + 5)
    sr.replace_seg_btn.click()
    assert win.error_banner.isVisible()
    assert win.error_banner.error_code is ErrorCode.E_SIZE_MISMATCH
    assert Engine().rasters_equal(win.controller.composite_raster, base_arr, "strict")

    # Click 'Match selected segment' and replace immediately!
    sr.match_segment_btn.click()
    assert (sr.width_spin.value(), sr.height_spin.value()) == (orig_bbox.w, orig_bbox.h)
    expected_patch = sr.last_result.raster.copy()

    sr.replace_seg_btn.click()

    # Automatically returned to Segments tab and applied cleanly
    assert win.workspace_mode == "segments"
    updated_seg = win.controller.get_segment(seg_ell.id)
    assert updated_seg.state == SegmentState.REPLACED
    assert updated_seg.bbox == orig_bbox
    assert updated_seg.z == orig_z
    assert updated_seg.kind == SegmentKind.ELLIPSE
    assert np.array_equal(win.controller.masks[seg_ell.id], orig_mask_crop)

    comp = win.controller.composite_raster
    assert comp is not None and comp.shape == base_arr.shape

    # Every pixel outside the curved ellipse mask must stay strictly bit-identical to base_arr!
    outside_full = ell_mask == 0
    inside_full = ell_mask > 0
    assert np.array_equal(comp[outside_full], base_arr[outside_full])
    # Pixels inside the ellipse mask equal the exact resized replacement pixels!
    sub_comp = comp[orig_bbox.y : orig_bbox.y2, orig_bbox.x : orig_bbox.x2]
    assert np.array_equal(sub_comp[orig_mask_crop > 0], expected_patch[orig_mask_crop > 0])
    assert int(np.count_nonzero(inside_full)) > 0

    # Undo restores strictly identical original canvas; Redo reapplies strictly identically
    comp_after_replace = comp.copy()
    assert win.perform_undo()
    assert Engine().rasters_equal(win.controller.composite_raster, base_arr, "strict")
    assert win.perform_redo()
    assert Engine().rasters_equal(win.controller.composite_raster, comp_after_replace, "strict")

    # Project save & reopen retains exact replaced segment & composition
    proj_dir = tmp_path / "resized_proj.cxproj"
    assert win.save_project_to(proj_dir) == proj_dir

    win2 = MainWindow(
        engine=Engine(),
        codec=Codec(),
        store=ProjectStore(),
        output_dir=tmp_path / "out",
    )
    qtbot.addWidget(win2)
    assert win2.open_project_path(proj_dir)
    assert Engine().rasters_equal(win2.controller.composite_raster, comp_after_replace, "strict")
    reopened_seg = win2.controller.get_segment(seg_ell.id)
    assert reopened_seg.bbox == orig_bbox and reopened_seg.z == orig_z
