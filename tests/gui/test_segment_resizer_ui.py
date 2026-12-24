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


def test_segment_resizer_folder_batch_replace_entire_grid_and_undo(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    from PySide6.QtWidgets import QFileDialog

    base_path = tmp_path / "grid_base.png"
    base_arr = _write_unique_base(base_path, 200, 160)

    win = MainWindow(
        engine=Engine(),
        codec=Codec(),
        store=ProjectStore(),
        output_dir=tmp_path / "out",
    )
    qtbot.addWidget(win)
    win.show()
    assert win.open_image_path(base_path)

    # Generate a 2x2 grid (4 segments) covering the entire 200x160 image
    segs = win.apply_generator_params("grid_rows_cols", rows=2, cols=2)
    assert segs is not None and len(segs) == 4
    # Give distinct custom names to verify both ID matching and segment-name matching
    segs[2].name = "Bottom Left Panel"
    segs[3].name = "Bottom Right Panel"
    win._sync_segments_ui()

    # Build a folder of upscaled/different-resolution replacement images + 1 unmatched file
    batch_dir = tmp_path / "upscaled_grid"
    batch_dir.mkdir()
    tile_colors = {
        segs[0].id: [240, 40, 40, 255],
        segs[1].id: [40, 230, 60, 255],
        segs[2].id: [50, 90, 245, 255],
        segs[3].id: [245, 210, 40, 255],
    }
    filenames = {
        segs[0].id: f"{segs[0].id}.png",  # matched by exact ID
        segs[1].id: f"upscaled_{segs[1].id.upper()}_2x.png",  # matched by ID token
        segs[2].id: "Bottom Left Panel.png",  # matched by exact segment name
        segs[3].id: "bottom_right_panel.png",  # matched by normalized segment name
    }
    codec = Codec()
    for seg in segs:
        col = np.array(tile_colors[seg.id], dtype=np.uint8)
        # Deliberately double the dimensions so resizer must resize each tile to its segment WxH
        upscaled = np.broadcast_to(col, (seg.bbox.h * 2, seg.bbox.w * 2, 4)).copy()
        codec.save_png(upscaled, batch_dir / filenames[seg.id])

    # Add an unmatched image file (must be listed, but not replaced)
    extra = np.full((64, 64, 4), [128, 128, 128, 255], dtype=np.uint8)
    codec.save_png(extra, batch_dir / "unmatched_reference.png")

    # Switch to Segment Resizer and choose the folder
    win.set_workspace_mode("resizer")
    sr = win.segment_resizer
    assert sr.folder_panel.isHidden() is True
    assert sr.batch_replace_card.isHidden() is True

    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        staticmethod(lambda *args, **kwargs: str(batch_dir)),
    )
    sr.choose_folder_btn.click()

    # Folder panel lists all 5 images and pops up the Batch Replace option for the 4 matches
    assert sr.folder_panel.isVisible() is True
    assert sr.folder_list.count() == 5
    assert sr.batch_replace_card.isVisible() is True
    assert sr.batch_replace_btn.isEnabled() is True
    assert sr.batch_replace_btn.text() == "Batch Replace 4 Matched Segments"
    assert len(sr.checked_batch_matches()) == 4
    # First matched image is auto-loaded into live preview
    assert sr.source_raster is not None

    # Execute batch replacement of the entire 2x2 grid at once
    sr.set_fit_mode(ResizeFitMode.STRETCH)
    sr.set_resampling_method(ResamplingMethod.NEAREST)
    sr.batch_replace_btn.click()

    # Switched back to Segments tab and every tile pixel matches its replacement color
    assert win.workspace_mode == "segments"
    comp = win.controller.composite_raster
    assert comp is not None
    assert comp.shape == (160, 200, 4)
    for seg in win.controller.manifest.segments:
        assert seg.state == SegmentState.REPLACED
        b = seg.bbox
        expected_color = np.array(tile_colors[seg.id], dtype=np.uint8)
        assert np.all(comp[b.y : b.y2, b.x : b.x2] == expected_color)
    comp_after_batch = comp.copy()

    # One single Ctrl+Z reverts the entire grid cleanly
    assert win.perform_undo() is True
    assert Engine().rasters_equal(win.controller.composite_raster, base_arr, "strict")
    for seg in win.controller.manifest.segments:
        assert seg.state != SegmentState.REPLACED

    # One single Ctrl+Shift+Z reapplies the entire grid cleanly
    assert win.perform_redo() is True
    assert Engine().rasters_equal(win.controller.composite_raster, comp_after_batch, "strict")

    # Project save/reopen persists all 4 batch-replaced grid pieces
    proj_dir = tmp_path / "grid_saved.cxproj"
    assert win.save_project_to(proj_dir) == proj_dir
    win2 = MainWindow(
        engine=Engine(),
        codec=Codec(),
        store=ProjectStore(),
        output_dir=tmp_path / "out",
    )
    qtbot.addWidget(win2)
    assert win2.open_project_path(proj_dir)
    assert Engine().rasters_equal(win2.controller.composite_raster, comp_after_batch, "strict")


def test_segment_resizer_folder_no_matches_hides_batch_popup(qtbot, tmp_path: Path) -> None:
    base_path = tmp_path / "base.png"
    _write_unique_base(base_path, 160, 120)

    unmatched_dir = tmp_path / "no_matches"
    unmatched_dir.mkdir()
    _write_external_art(unmatched_dir / "alpha.png", 80, 60)
    _write_external_art(unmatched_dir / "beta.png", 90, 70)

    win = MainWindow(
        engine=Engine(),
        codec=Codec(),
        store=ProjectStore(),
        output_dir=tmp_path / "out",
    )
    qtbot.addWidget(win)
    win.show()
    assert win.open_image_path(base_path)
    win.add_rect_segment(RectI(10, 10, 50, 50), name="Hero Face")
    win.set_workspace_mode("resizer")

    win.import_resizer_folder(unmatched_dir)
    sr = win.segment_resizer
    assert sr.folder_panel.isVisible() is True
    assert sr.folder_list.count() == 2
    assert sr.batch_replace_card.isHidden() is True
    assert sr.checked_batch_matches() == []
    # First image still loaded for manual preview/resize
    assert sr.source_path is not None and sr.source_path.name == "alpha.png"
