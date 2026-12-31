"""Comprehensive unit & GUI tests for:
1. Fog Background Reimport with Resizing (via Segment Resizer)
2. Multiple Independent Fog Masks (Fog 1, Fog 2, ..., export scopes, snapshots, legacy migration)
3. Segment Deletion (individual & multi-select, keep vs discard edits, undo/redo, persistence)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt

from comix_imgedit.contracts import ErrorCode, RectI, SegmentKind
from comix_imgedit.core import Engine, rasterize_ellipse
from comix_imgedit.core.resizer import CropAnchor, ResamplingMethod, ResizeFitMode
from comix_imgedit.io import Codec, ProjectStore
from comix_imgedit.ui.inspector import DeleteSegmentsDialog
from comix_imgedit.ui.main_window import MainWindow


def _make_unique_canvas(path: Path, w: int = 200, h: int = 160) -> np.ndarray:
    xs = np.arange(w, dtype=np.uint16)[None, :]
    ys = np.arange(h, dtype=np.uint16)[:, None]
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[..., 0] = ((xs * 3 + 15) & 0xFF).astype(np.uint8)
    arr[..., 1] = ((ys * 5 + 25) & 0xFF).astype(np.uint8)
    arr[..., 2] = (((xs ^ ys) * 7 + 5) & 0xFF).astype(np.uint8)
    arr[..., 3] = 255
    Codec().save_png(arr, path)
    return arr


# ---------------------------------------------------------------------------
# 1. FOG BACKGROUND REIMPORT WITH RESIZING
# ---------------------------------------------------------------------------


def test_fog_bg_reimport_with_resizing_preserves_foreground_and_coordinates(
    qtbot, tmp_path: Path
) -> None:
    base_path = tmp_path / "kitchen.png"
    base_arr = _make_unique_canvas(base_path, 200, 160)

    win = MainWindow(
        engine=Engine(), codec=Codec(), store=ProjectStore(), output_dir=tmp_path / "out"
    )
    qtbot.addWidget(win)
    win.show()
    assert win.open_image_path(base_path)
    win.set_workspace_mode("fog")

    # Protect character region in Fog 1
    assert win.apply_fog_shape("rect", {"x": 60, "y": 40, "w": 60, "h": 80})
    masked_path = tmp_path / "kitchen_fog_masked.png"
    assert win.export_fog_masked_to(masked_path) == masked_path

    # External editor saves edited background at a DIFFERENT resolution (400x200 -> 2:1!)
    ext_big = np.empty((200, 400, 4), dtype=np.uint8)
    ext_big[:, :200] = [25, 110, 190, 255]
    ext_big[:, 200:] = [190, 95, 35, 255]
    ext_big_path = tmp_path / "kitchen_bg_400x200.png"
    Codec().save_png(ext_big, ext_big_path)

    # Strict direct reimport must NOT silently crop/stretch
    assert win.trigger_fog_reimport_dialog(ext_big_path, modal=False) is None
    assert win.error_banner.error_code is ErrorCode.E_SIZE_MISMATCH
    assert win.controller.fog_edited_bg is None

    # Open in Segment Resizer in Full Canvas · Fog Background mode
    assert win.open_fog_background_in_resizer(ext_big_path)
    assert win.workspace_mode == "resizer"
    sr = win.segment_resizer
    assert sr.is_fog_bg_target
    assert (sr.width_spin.value(), sr.height_spin.value()) == (200, 160)
    assert sr.mask_preview_check.isEnabled()

    # Select explicit Fit / Fill / Stretch + Resampling with live reconstructed preview
    sr.set_fit_mode(ResizeFitMode.FILL)
    sr.set_crop_anchor(CropAnchor.LEFT)
    sr.set_resampling_method(ResamplingMethod.NEAREST)
    assert sr.last_result is not None
    # Left crop of 400x200 scaled to 320x160 (0.8x): x=[0:160] blue, x=[160:200] orange
    assert np.all(sr.last_result.raster[:, :160] == np.array([25, 110, 190, 255], dtype=np.uint8))
    assert np.all(sr.last_result.raster[:, 160:] == np.array([190, 95, 35, 255], dtype=np.uint8))

    # Manual size mismatch in resizer is also rejected cleanly (never silent stretch)
    sr.auto_match_check.setChecked(False)
    sr.width_spin.setValue(180)
    sr.replace_seg_btn.click()
    assert win.error_banner.isVisible()
    assert win.error_banner.error_code is ErrorCode.E_SIZE_MISMATCH
    assert win.controller.fog_edited_bg is None

    # Match canvas size and confirm Apply as Fog Background
    sr.match_segment_btn.click()
    assert (sr.width_spin.value(), sr.height_spin.value()) == (200, 160)
    sr.replace_seg_btn.click()

    # Automatically switched to Fog Mask tab revealing preserved foreground over resized BG!
    assert win.workspace_mode == "fog"
    assert win.controller.fog_visible is False
    assert win.controller.fog_view_mode == "reconstructed"
    recon = win.controller.get_fog_reconstructed_raster()
    assert recon.shape == base_arr.shape
    # Protected character pixels [40:120, 60:120] are strictly bit-identical to original
    assert np.array_equal(recon[40:120, 60:120], base_arr[40:120, 60:120])
    # Background pixels received the resized external background
    assert np.all(recon[0:30, 0:50] == np.array([25, 110, 190, 255], dtype=np.uint8))

    # Undo/Redo works cleanly for resized fog background
    assert win.perform_undo()
    assert win.controller.fog_edited_bg is None
    assert Engine().rasters_equal(win.controller.get_fog_reconstructed_raster(), base_arr, "strict")
    assert win.perform_redo()
    assert Engine().rasters_equal(win.controller.get_fog_reconstructed_raster(), recon, "strict")


# ---------------------------------------------------------------------------
# 2. MULTIPLE INDEPENDENT FOG MASKS + EXPORT SCOPES + SNAPSHOT RETENTION
# ---------------------------------------------------------------------------


def test_multiple_fog_masks_lifecycle_export_scopes_overlap_and_snapshot_retention(
    qtbot, tmp_path: Path
) -> None:
    base_path = tmp_path / "scene.png"
    base_arr = _make_unique_canvas(base_path, 200, 160)
    codec = Codec()
    engine = Engine()

    win = MainWindow(
        engine=engine, codec=codec, store=ProjectStore(), output_dir=tmp_path / "out"
    )
    qtbot.addWidget(win)
    win.show()
    assert win.open_image_path(base_path)
    win.set_workspace_mode("fog")

    # Auto-created Fog 1
    entries = win.controller.get_fog_mask_entries()
    assert len(entries) == 1 and entries[0].name == "Fog 1"
    f1_id = entries[0].id
    win.apply_fog_shape("rect", {"x": 10, "y": 10, "w": 50, "h": 50})  # [10:60, 10:60]

    # Add Fog 2 (overlapping Fog 1 in [40:60, 40:60]!) and Fog 3 (separate)
    win.fog_panel.add_mask_btn.click()
    entries = win.controller.get_fog_mask_entries()
    assert len(entries) == 2 and entries[1].name == "Fog 2"
    f2_id = entries[1].id
    win.apply_fog_shape("rect", {"x": 40, "y": 40, "w": 50, "h": 50})  # [40:90, 40:90]

    win.fog_panel.add_mask_btn.click()
    entries = win.controller.get_fog_mask_entries()
    assert len(entries) == 3 and entries[2].name == "Fog 3"
    f3_id = entries[2].id
    win.apply_fog_shape("rect", {"x": 130, "y": 90, "w": 40, "h": 40})  # [90:130, 130:170]

    # Rename Fog 2 -> "Heroine" (undoable!)
    win.controller.rename_fog_mask(f2_id, "Heroine")
    assert win.controller.manifest.fog_mask.get_mask_entry(f2_id).name == "Heroine"
    win.perform_undo()
    assert win.controller.manifest.fog_mask.get_mask_entry(f2_id).name == "Fog 2"
    win.perform_redo()
    assert win.controller.manifest.fog_mask.get_mask_entry(f2_id).name == "Heroine"

    # Overlapping Fog 1 + Fog 2 combine consistently without seams or double-counting
    union_12 = win.controller.get_combined_fog_mask([f1_id, f2_id])
    # Area = 2500 + 2500 - 20*20 overlap = 4600 px
    assert int(np.count_nonzero(union_12 > 0)) == 4600

    # Export scope 1: ALL ACTIVE masks (Fog 1 + Heroine + Fog 3)
    exp_all = tmp_path / "exp_all.png"
    assert win.export_fog_masked_to(exp_all, scope="active") == exp_all
    arr_all = codec.decode_image(exp_all).data
    white = np.array([255, 255, 255, 255], dtype=np.uint8)
    assert np.all(arr_all[10:60, 10:60] == white)
    assert np.all(arr_all[40:90, 40:90] == white)
    assert np.all(arr_all[90:130, 130:170] == white)
    assert np.array_equal(arr_all[0:5, 0:5], base_arr[0:5, 0:5])

    # Export scope 2: MULTIPLE SELECTED masks (Fog 1 + Fog 3 only; Heroine stays visible)
    exp_13 = tmp_path / "exp_13.png"
    assert win.export_fog_masked_to(exp_13, scope="multi", mask_ids=[f1_id, f3_id]) == exp_13
    arr_13 = codec.decode_image(exp_13).data
    assert np.all(arr_13[10:60, 10:60] == white)
    assert np.all(arr_13[90:130, 130:170] == white)
    assert np.array_equal(arr_13[70:85, 70:85], base_arr[70:85, 70:85])

    # Export scope 3: SINGLE SELECTED mask (select Fog 1 only)
    win.controller.select_fog_mask(f1_id)
    exp_1 = tmp_path / "exp_1.png"
    assert win.export_fog_masked_to(exp_1, scope="selected") == exp_1
    arr_1 = codec.decode_image(exp_1).data
    assert np.all(arr_1[10:60, 10:60] == white)
    assert np.array_equal(arr_1[90:130, 130:170], base_arr[90:130, 130:170])  # Fog 3 NOT masked

    # NOW change visible masks BEFORE reimporting the Fog-1-only edited background:
    # Deactivate Fog 1 AND delete Fog 1, leaving only Heroine & Fog 3 active!
    win.controller.set_fog_mask_active(f1_id, False)
    win.controller.delete_fog_mask(f1_id)
    assert win.controller.manifest.fog_mask.get_mask_entry(f1_id) is None

    # Externally edit exp_1 (and strip PNG metadata by saving plain PNG without text_metadata!)
    edited_bg = np.full_like(base_arr, [15, 45, 90, 255])
    edited_bg_path = tmp_path / "edited_exp1_stripped.png"
    codec.save_png(edited_bg, edited_bg_path)  # NO comix:fog_export metadata!

    # Reimport: MUST retain Fog 1's exact export snapshot geometry even though Fog 1 was deleted!
    dlg = win.trigger_fog_reimport_dialog(edited_bg_path, modal=False)
    assert dlg is not None
    dlg.accept()

    recon = win.controller.get_fog_reconstructed_raster()
    # Fog 1's original protected pixels are 100% restored!
    assert np.array_equal(recon[10:60, 10:60], base_arr[10:60, 10:60])
    # Fog 3 was NOT in exp_1, so it gets the edited background!
    assert np.all(recon[90:130, 130:170] == np.array([15, 45, 90, 255], dtype=np.uint8))

    # Save .cxproj, reopen in fresh MainWindow, verify all masks + export snapshot persist!
    proj_dir = tmp_path / "multi_fog.cxproj"
    assert win.save_project_to(proj_dir) == proj_dir

    win2 = MainWindow(
        engine=engine, codec=codec, store=ProjectStore(), output_dir=tmp_path / "out"
    )
    qtbot.addWidget(win2)
    assert win2.open_project_path(proj_dir)
    reopened_entries = win2.controller.get_fog_mask_entries()
    assert [e.name for e in reopened_entries] == ["Heroine", "Fog 3"]
    assert engine.rasters_equal(win2.controller.get_fog_reconstructed_raster(), recon, "strict")


def test_legacy_single_mask_project_backward_compatibility(tmp_path: Path) -> None:
    """Projects saved before multi-mask support (single mask_path only) open cleanly as Fog 1."""
    codec = Codec()
    engine = Engine()
    store = ProjectStore()
    _make_unique_canvas(tmp_path / "orig.png", 100, 80)

    proj = tmp_path / "legacy.cxproj"
    manifest = store.init_project(proj, codec.decode_image(tmp_path / "orig.png"), "orig.png")
    legacy_mask = np.zeros((80, 100), dtype=np.uint8)
    legacy_mask[10:40, 20:60] = 255
    (proj / "fog").mkdir(parents=True, exist_ok=True)
    codec.save_mask_png(legacy_mask, proj / "fog" / "protection.mask.png")

    # Write a legacy manifest.json with NO `masks` list or `export_snapshots`
    m_dict = manifest.to_dict()
    m_dict["fog_mask"] = {
        "enabled": True,
        "mask_path": "fog/protection.mask.png",
        "mask_sha256": engine.mask_sha256(legacy_mask),
        "area_px": 1200,
        "edited_background": None,
        "blend_enabled": False,
        "blend_radius_px": 0,
        "view_mode": "fog_preview",
        "operations": [],
    }
    (proj / "manifest.json").write_text(json.dumps(m_dict, indent=2), encoding="utf-8")

    from comix_imgedit.app.document import DocumentController

    ctrl = DocumentController(engine=engine, codec=codec, store=store)
    ctrl.open_project(proj)
    entries = ctrl.get_fog_mask_entries()
    assert len(entries) == 1
    assert entries[0].name == "Fog 1"
    assert np.array_equal(ctrl.fog_mask, legacy_mask)
    ctrl.cleanup()


# ---------------------------------------------------------------------------
# 3. SEGMENT DELETION (INDIVIDUAL & MULTI, KEEP VS DISCARD, UNDO/REDO)
# ---------------------------------------------------------------------------


def test_segment_deletion_individual_multi_keep_vs_discard_undo_and_persist(
    qtbot, tmp_path: Path
) -> None:
    base_path = tmp_path / "comic.png"
    base_arr = _make_unique_canvas(base_path, 200, 160)
    codec = Codec()
    engine = Engine()

    win = MainWindow(
        engine=engine, codec=codec, store=ProjectStore(), output_dir=tmp_path / "out"
    )
    qtbot.addWidget(win)
    win.show()
    assert win.open_image_path(base_path)

    # Add 3 segments: s0001 (Draft rect), s0002 (Replaced rect), s0003 (Replaced curved ellipse)
    s1 = win.add_rect_segment(RectI(10, 10, 30, 30), name="Draft Box")
    s2 = win.add_rect_segment(RectI(60, 10, 40, 40), name="Replaced Box")
    ell_m = rasterize_ellipse(145.0, 90.0, 28.0, 24.0, 200, 160)
    s3 = win.add_vector_segment(
        SegmentKind.ELLIPSE,
        {"type": "ellipse", "cx": 145.0, "cy": 90.0, "rx": 28.0, "ry": 24.0},
        mask_full=ell_m,
        name="Replaced Oval",
    )
    assert s1 and s2 and s3

    # Apply distinct replacement edits to s2 and s3
    red_patch = np.full((40, 40, 4), [240, 30, 30, 255], dtype=np.uint8)
    win.controller.apply_replace(s2.id, red_patch, source_name="red.png")
    green_patch = np.full((s3.bbox.h, s3.bbox.w, 4), [30, 230, 80, 255], dtype=np.uint8)
    win.controller.apply_replace(s3.id, green_patch, source_name="green.png")
    win._sync_segments_ui()

    # 3a. Delete unedited Draft segment s1 via canvas Delete key -> no pixels erased!
    win.select_segment(s1.id)
    qtbot.keyClick(win.viewport, Qt.Key.Key_Delete)
    assert win.controller.manifest.get_segment(s1.id) is None
    assert len(win.controller.manifest.segments) == 2
    assert np.array_equal(win.controller.composite_raster[10:40, 10:40], base_arr[10:40, 10:40])

    # Undo restores s1 cleanly
    assert win.perform_undo()
    assert win.controller.manifest.get_segment(s1.id) is not None
    assert len(win.controller.manifest.segments) == 3

    # 3b. Delete s2 with DISCARD replacement -> segment gone AND pixels revert to untouched base!
    removed = win.delete_segments_by_ids([s2.id], keep_replacement_pixels=False)
    assert removed == [s2.id]
    assert win.controller.manifest.get_segment(s2.id) is None
    assert np.array_equal(win.controller.composite_raster[10:50, 60:100], base_arr[10:50, 60:100])
    # Undo restores s2 AND its red replacement!
    assert win.perform_undo()
    assert win.controller.manifest.get_segment(s2.id) is not None
    assert np.all(win.controller.composite_raster[10:50, 60:100] == [240, 30, 30, 255])

    # 3c. Multi-delete s1 + s3 with KEEP replacement pixels -> segment definitions removed,
    #     s3's green ellipse pixels preserved on canvas, s1's underlying pixels untouched!
    win.inspector.segment_list.item(0).setSelected(True)  # s1
    win.inspector.segment_list.item(2).setSelected(True)  # s3
    assert set(win.inspector.selected_segment_ids()) >= {s1.id, s3.id}

    comp_before_keep = win.controller.composite_raster.copy()
    removed_multi = win.delete_segments_by_ids([s1.id, s3.id], keep_replacement_pixels=True)
    assert set(removed_multi) == {s1.id, s3.id}
    assert [s.id for s in win.controller.manifest.segments] == [s2.id]
    # Canvas looks strictly identical (green ellipse kept, surrounding base untouched!)
    assert engine.rasters_equal(win.controller.composite_raster, comp_before_keep, "strict")

    # Save & reopen project -> deleted segments stay gone AND kept green pixels persist!
    proj_dir = tmp_path / "after_delete.cxproj"
    assert win.save_project_to(proj_dir) == proj_dir
    win2 = MainWindow(
        engine=engine, codec=codec, store=ProjectStore(), output_dir=tmp_path / "out"
    )
    qtbot.addWidget(win2)
    assert win2.open_project_path(proj_dir)
    assert [s.id for s in win2.controller.manifest.segments] == [s2.id]
    assert engine.rasters_equal(win2.controller.composite_raster, comp_before_keep, "strict")

    # Undo on win restores BOTH s1 & s3 AND restores original pre-bake base_raster!
    assert win.perform_undo()
    assert len(win.controller.manifest.segments) == 3
    assert engine.rasters_equal(win.controller.base_raster.data, base_arr, "strict")

    # 3d. Verify DeleteSegmentsDialog choice buttons work properly
    dlg = DeleteSegmentsDialog(total_count=2, replaced_ids=[s2.id])
    qtbot.addWidget(dlg)
    dlg.keep_btn.click()
    assert dlg.choice == "keep"
    dlg2 = DeleteSegmentsDialog(total_count=2, replaced_ids=[s2.id])
    qtbot.addWidget(dlg2)
    dlg2.discard_btn.click()
    assert dlg2.choice == "discard"


def test_delete_all_segments_keep_edited_vs_revert_original_and_undo(
    qtbot, tmp_path: Path
) -> None:
    base_path = tmp_path / "grid_del_all.png"
    base_arr = _make_unique_canvas(base_path, 200, 160)
    codec = Codec()
    engine = Engine()

    win = MainWindow(
        engine=engine, codec=codec, store=ProjectStore(), output_dir=tmp_path / "out"
    )
    qtbot.addWidget(win)
    win.show()
    assert win.open_image_path(base_path)

    # Disabled when 0 segments exist
    assert win.inspector.delete_all_segs_btn.isEnabled() is False

    # Generate a 2x2 partition layout (4 segments) and replace 2 tiles
    segs = win.apply_generator_params("grid_rows_cols", rows=2, cols=2)
    assert segs is not None and len(segs) == 4
    assert win.inspector.delete_all_segs_btn.isEnabled() is True
    assert win.controller.manifest is not None
    assert win.controller.manifest.mode == "partition"

    b0 = segs[0].bbox
    b3 = segs[3].bbox
    patch0 = np.full((b0.h, b0.w, 4), [245, 50, 70, 255], dtype=np.uint8)
    patch3 = np.full((b3.h, b3.w, 4), [40, 210, 235, 255], dtype=np.uint8)
    win.controller.apply_batch_replace(
        {
            segs[0].id: (patch0, "s0001.png"),
            segs[3].id: (patch3, "s0004.png"),
        }
    )
    win._sync_segments_ui()
    comp_with_edits = win.controller.composite_raster.copy()

    # Option 1: Delete segment layout ONLY (keep edited/replaced image)
    removed_keep = win.delete_all_segments(keep_replacement_pixels=True)
    assert len(removed_keep) == 4
    assert len(win.controller.manifest.segments) == 0
    assert win.controller.manifest.mode == "patch"
    assert win.controller.ownership_map is None
    assert win.controller.manifest.next_segment_seq == 1
    assert win.inspector.delete_all_segs_btn.isEnabled() is False
    # Edited/replaced pixels remain intact on canvas!
    assert engine.rasters_equal(win.controller.composite_raster, comp_with_edits, "strict")

    # Single Ctrl+Z restores entire 4-segment partition layout + ownership map + original base!
    assert win.perform_undo() is True
    assert len(win.controller.manifest.segments) == 4
    assert win.controller.manifest.mode == "partition"
    assert win.controller.ownership_map is not None
    assert engine.rasters_equal(win.controller.base_raster.data, base_arr, "strict")
    assert engine.rasters_equal(win.controller.composite_raster, comp_with_edits, "strict")

    # Option 2: Delete segment layout AND revert replaced segments back to original
    removed_revert = win.delete_all_segments(keep_replacement_pixels=False)
    assert len(removed_revert) == 4
    assert len(win.controller.manifest.segments) == 0
    assert win.controller.manifest.mode == "patch"
    assert win.controller.ownership_map is None
    assert win.controller.manifest.next_segment_seq == 1
    # Canvas strictly reverts to the exact original untouched image!
    assert engine.rasters_equal(win.controller.composite_raster, base_arr, "strict")

    # Single Ctrl+Z restores all 4 segments AND both replacement edits again!
    assert win.perform_undo() is True
    assert len(win.controller.manifest.segments) == 4
    assert engine.rasters_equal(win.controller.composite_raster, comp_with_edits, "strict")

    # Redo cleanly re-deletes all segments and reverts to original
    assert win.perform_redo() is True
    assert len(win.controller.manifest.segments) == 0
    assert engine.rasters_equal(win.controller.composite_raster, base_arr, "strict")

    # Drawing a fresh manual segment after Delete All starts cleanly at s0001
    fresh = win.add_rect_segment(RectI(5, 5, 20, 20), name="Fresh")
    assert fresh is not None and fresh.id == "s0001"

    # Verify Delete All choice dialog wording & buttons (both with and without replaced edits)
    dlg_all_rep = DeleteSegmentsDialog(
        total_count=4, replaced_ids=["s0001", "s0004"], delete_all=True
    )
    qtbot.addWidget(dlg_all_rep)
    assert dlg_all_rep.windowTitle() == "Delete All Segments"
    assert "keep edited/replaced image" in dlg_all_rep.keep_btn.text().lower()
    assert "revert" in dlg_all_rep.discard_btn.text().lower()
    dlg_all_rep.keep_btn.click()
    assert dlg_all_rep.choice == "keep"

    dlg_all_plain = DeleteSegmentsDialog(total_count=4, replaced_ids=[], delete_all=True)
    qtbot.addWidget(dlg_all_plain)
    assert dlg_all_plain.keep_btn.isHidden() is True
    dlg_all_plain.discard_btn.click()
    assert dlg_all_plain.choice == "discard"
