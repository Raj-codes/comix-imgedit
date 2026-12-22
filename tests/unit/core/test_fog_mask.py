"""Unit & acceptance tests for Foreground Protection / Fog Masking core + document persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from comix_imgedit.app.document import DocumentController
from comix_imgedit.contracts import ComixError, ErrorCode, RectI
from comix_imgedit.core import (
    Engine,
    apply_circle_mask,
    apply_cloud_stamp,
    apply_ellipse_mask,
    apply_polygon_mask,
    apply_rect_mask,
    auto_segment_subject,
    compute_fog_reimport_stats,
    empty_fog_mask,
    morph_mask,
    paint_brush_stroke,
    reconstruct_with_fog_protection,
    render_fog_export,
    render_fog_preview,
)
from comix_imgedit.io import Codec, ProjectStore


def _make_unique_transparent_image(w: int = 160, h: int = 120) -> np.ndarray:
    """Synthetic RGBA8 fixture encoding (x, y) uniquely with transparent & semi-transparent px."""
    xs = np.arange(w, dtype=np.uint16)[None, :]
    ys = np.arange(h, dtype=np.uint16)[:, None]
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[..., 0] = ((xs * 3 + 17) & 0xFF).astype(np.uint8)
    arr[..., 1] = ((ys * 5 + 29) & 0xFF).astype(np.uint8)
    arr[..., 2] = (((xs ^ ys) * 7 + 11) & 0xFF).astype(np.uint8)
    # Include alpha 0 (with nonzero RGB!), 127 (semi-transparent), and 255 (opaque)
    alpha = np.full((h, w), 255, dtype=np.uint8)
    alpha[(xs + ys) % 11 == 0] = 0
    alpha[(xs + ys) % 13 == 0] = 127
    arr[..., 3] = alpha
    return arr


def test_mask_tools_disconnected_regions_and_eraser() -> None:
    m = empty_fog_mask(160, 120)
    # 1. Rectangular region (subject A)
    m = apply_rect_mask(m, RectI(10, 10, 20, 20))
    assert int(np.count_nonzero(m)) == 400

    # 2. Disconnected circular region (subject B)
    m = apply_circle_mask(m, 120.0, 30.0, 12.0)
    assert m[30, 120] == 255
    assert m[20, 70] == 0  # gap between A and B remains unmasked

    # 3. Irregular polygon + ellipse + cloud stamp + brush stroke
    m = apply_ellipse_mask(m, 45.0, 85.0, 18.0, 10.0)
    m = apply_cloud_stamp(m, 115.0, 90.0, 18.0)
    m = apply_polygon_mask(m, [(70.0, 40.0), (92.0, 46.0), (84.0, 72.0), (66.0, 62.0)])
    m = paint_brush_stroke(m, [(15.0, 60.0), (30.0, 60.0)], radius_px=4.0, erase=False)
    before_erase = int(np.count_nonzero(m))
    assert m[60, 22] == 255
    assert m[90, 115] == 255

    # 4. Eraser carves out cleanly without touching other regions
    m2 = paint_brush_stroke(m, [(15.0, 60.0), (30.0, 60.0)], radius_px=5.0, erase=True)
    assert m2[60, 22] == 0
    assert m2[15, 15] == 255  # rect untouched
    assert m2[90, 115] == 255  # cloud untouched
    assert int(np.count_nonzero(m2)) < before_erase


def test_morph_expand_and_contract() -> None:
    m = apply_rect_mask(empty_fog_mask(80, 80), RectI(30, 30, 20, 20))
    exp = morph_mask(m, 3)
    con = morph_mask(m, -3)
    assert int(np.count_nonzero(exp)) > int(np.count_nonzero(m))
    assert int(np.count_nonzero(con)) < int(np.count_nonzero(m))
    # Expansion strictly contains original; original strictly contains contraction
    assert np.all(exp[m > 0] == 255)
    assert np.all(m[con > 0] == 255)
    assert np.array_equal(morph_mask(m, 0), m)


def test_opaque_white_export_hides_foreground_completely_including_alpha() -> None:
    orig = _make_unique_transparent_image(120, 90)
    mask = apply_rect_mask(empty_fog_mask(120, 90), RectI(25, 20, 40, 35))
    mask = apply_cloud_stamp(mask, 95.0, 60.0, 14.0)

    exported = render_fog_export(orig, mask)
    assert exported.shape == orig.shape
    prot = mask > 0
    bg = ~prot

    # Every protected pixel is strictly opaque white (255, 255, 255, 255) — no FG RGB or alpha leak
    assert np.all(exported[prot] == np.array([255, 255, 255, 255], dtype=np.uint8))
    # Every visible background pixel (including alpha=0 with nonzero RGB) is preserved verbatim
    assert np.array_equal(exported[bg], orig[bg])


def test_exact_preservation_vs_boundary_blending_and_no_white_fog_leak() -> None:
    orig = _make_unique_transparent_image(120, 90)
    mask = apply_circle_mask(empty_fog_mask(120, 90), 60.0, 45.0, 24.0)
    prot = mask > 0
    bg = ~prot

    # External editor paints solid dark teal across ENTIRE image (even over the white fog area!)
    edited_bg = np.empty_like(orig)
    edited_bg[..., 0] = 18
    edited_bg[..., 1] = 64
    edited_bg[..., 2] = 72
    edited_bg[..., 3] = 255

    # Exact preservation (default)
    exact = reconstruct_with_fog_protection(orig, edited_bg, mask, blend_enabled=False)
    assert np.array_equal(exact[prot], orig[prot])
    assert np.array_equal(exact[bg], edited_bg[bg])

    # Boundary blend (optional): deep interior exact, outside exact, boundary band smoothed
    blended = reconstruct_with_fog_protection(
        orig, edited_bg, mask, blend_enabled=True, blend_radius_px=4
    )
    deep_interior = morph_mask(mask, -5) > 0
    assert int(np.count_nonzero(deep_interior)) > 0
    assert np.array_equal(blended[deep_interior], orig[deep_interior])
    assert np.array_equal(blended[bg], edited_bg[bg])
    # Boundary ring differs from exact replacement (and never injects pure white fog)
    ring = prot & (~deep_interior)
    assert not np.array_equal(blended[ring], exact[ring])


def test_preview_modes_distinguish_editing_preview_from_opaque_export() -> None:
    orig = _make_unique_transparent_image(80, 60)
    mask = apply_rect_mask(empty_fog_mask(80, 60), RectI(20, 15, 30, 25))
    edited_bg = orig.copy()
    edited_bg[..., 0] = 10

    p_fog = render_fog_preview(orig, edited_bg, mask, view_mode="fog_preview", fog_visible=True)
    p_exp = render_fog_preview(orig, edited_bg, mask, view_mode="export_preview", fog_visible=True)
    p_hidden = render_fog_preview(orig, edited_bg, mask, view_mode="fog_preview", fog_visible=False)
    p_orig = render_fog_preview(orig, edited_bg, mask, view_mode="original", fog_visible=True)
    p_recon = render_fog_preview(orig, edited_bg, mask, view_mode="reconstructed", fog_visible=True)

    # Fog editing preview is frosted (NOT solid 255 white), whereas export_preview IS solid white
    assert np.all(p_exp[mask > 0] == np.array([255, 255, 255, 255], dtype=np.uint8))
    assert not np.array_equal(p_fog[mask > 0], p_exp[mask > 0])
    # Hiding fog reveals exact reconstructed result (no fog)
    assert np.array_equal(p_hidden, p_recon)
    assert np.array_equal(p_orig, orig)


def test_auto_segment_subject_offline_opaque_and_transparent() -> None:
    # 1. Transparent sprite on transparent canvas
    spr = np.zeros((100, 100, 4), dtype=np.uint8)
    spr[25:75, 30:70] = np.array([220, 90, 40, 255], dtype=np.uint8)
    m_spr = auto_segment_subject(spr, sensitivity=0.5)
    assert int(m_spr[50, 50]) == 255
    assert int(m_spr[5, 5]) == 0

    # 2. Opaque character on bright kitchen wall
    scene = np.full((120, 160, 4), [235, 232, 224, 255], dtype=np.uint8)
    scene[30:105, 55:105] = np.array([45, 55, 140, 255], dtype=np.uint8)
    m_scene = auto_segment_subject(scene, sensitivity=0.5)
    assert int(m_scene[65, 80]) == 255
    assert int(m_scene[5, 5]) == 0


def test_reimport_dimension_mismatch_and_stats() -> None:
    orig = _make_unique_transparent_image(80, 60)
    mask = apply_rect_mask(empty_fog_mask(80, 60), RectI(10, 10, 20, 20))
    bad_rotated = np.zeros((80, 60, 4), dtype=np.uint8)  # swapped W and H!
    with pytest.raises(ComixError) as exc_info:
        compute_fog_reimport_stats(orig, orig, bad_rotated, mask)
    assert exc_info.value.code is ErrorCode.E_SIZE_MISMATCH

    edited = orig.copy()
    edited[0, 0] = np.array([1, 2, 3, 255], dtype=np.uint8)  # bg edit
    edited[15, 15] = np.array([9, 8, 7, 255], dtype=np.uint8)  # inside protected mask
    stats = compute_fog_reimport_stats(orig, orig, edited, mask)
    assert stats.changed_background_px == 1
    assert stats.changed_protected_px == 1
    assert stats.protected_px == 400
    assert stats.background_px == 80 * 60 - 400


def test_document_fog_roundtrip_undo_redo_and_project_persistence(tmp_path: Path) -> None:
    codec = Codec()
    engine = Engine()
    orig = _make_unique_transparent_image(140, 100)
    img_path = tmp_path / "kitchen.png"
    codec.save_png(orig, img_path)

    ctrl = DocumentController(engine=engine, codec=codec, store=ProjectStore())
    ctrl.open_image(img_path)

    # Paint disconnected foreground subjects + undo/redo
    ctrl.apply_fog_shape("rect", {"x": 15, "y": 15, "w": 30, "h": 40})
    ctrl.apply_fog_shape("cloud", {"cx": 100.0, "cy": 55.0, "radius": 18.0})
    mask_both = ctrl.fog_mask.copy()
    assert int(np.count_nonzero(mask_both)) > 1200

    ctrl.undo()
    assert int(np.count_nonzero(ctrl.fog_mask)) == 1200
    ctrl.redo()
    assert np.array_equal(ctrl.fog_mask, mask_both)

    # Export opaque-white masked PNG
    masked_path = tmp_path / "kitchen_fog_masked.png"
    ctrl.export_fog_masked_image(masked_path)
    masked_dec = codec.decode_image(masked_path).data
    prot = mask_both > 0
    bg = ~prot
    assert np.all(masked_dec[prot] == np.array([255, 255, 255, 255], dtype=np.uint8))
    assert np.array_equal(masked_dec[bg], orig[bg])

    # Externally edit background (and even paint over the white mask)
    ext = masked_dec.copy()
    ext[..., 0] = np.bitwise_xor(ext[..., 0], np.uint8(0xAA))
    ext_path = tmp_path / "kitchen_bg_edited.png"
    codec.save_png(ext, ext_path)

    # Reject wrong-size PNG
    bad_path = tmp_path / "wrong_size.png"
    codec.save_png(ext[:, :-1], bad_path)
    with pytest.raises(ComixError) as exc_info:
        ctrl.prepare_fog_background_reimport(bad_path)
    assert exc_info.value.code is ErrorCode.E_SIZE_MISMATCH
    assert ctrl.fog_edited_bg is None

    # Reimport valid edited background
    cand, stats = ctrl.prepare_fog_background_reimport(ext_path)
    assert stats.changed_background_px > 0
    reconstructed = ctrl.apply_fog_background_reimport(cand, ext_path.name)
    assert np.array_equal(reconstructed[prot], orig[prot])
    assert np.array_equal(reconstructed[bg], ext[bg])

    # Undo/redo background replacement
    ctrl.undo()
    assert ctrl.fog_edited_bg is None
    assert engine.rasters_equal(ctrl.get_fog_reconstructed_raster(), orig, "strict")
    ctrl.redo()
    assert ctrl.fog_edited_bg is not None
    assert engine.rasters_equal(ctrl.get_fog_reconstructed_raster(), reconstructed, "strict")

    # Export final PNG and verify bit-exact foreground + edited background
    final_path = tmp_path / "kitchen_final.png"
    ctrl.export_fog_reconstructed_image(final_path)
    final_dec = codec.decode_image(final_path).data
    assert engine.rasters_equal(final_dec, reconstructed, "strict")

    # Persist to .cxproj & .cxpz bundle, reopen, and verify full fidelity
    ctrl.set_fog_visible(False)
    ctrl.set_fog_view_mode("reconstructed")
    ctrl.set_fog_blending(False, 0)
    proj_dir = tmp_path / "kitchen.cxproj"
    ctrl.save_project(proj_dir)
    bundle_path = tmp_path / "kitchen.cxpz"
    ctrl.export_bundle(bundle_path)

    ctrl2 = DocumentController(engine=engine, codec=codec, store=ProjectStore())
    ctrl2.import_bundle(bundle_path, tmp_path / "reopened.cxproj")
    assert ctrl2.fog_mask is not None and np.array_equal(ctrl2.fog_mask, mask_both)
    assert ctrl2.fog_edited_bg is not None and np.array_equal(ctrl2.fog_edited_bg, ext)
    assert ctrl2.fog_visible is False
    assert ctrl2.fog_view_mode == "reconstructed"
    assert engine.rasters_equal(ctrl2.get_fog_reconstructed_raster(), reconstructed, "strict")
    ctrl.cleanup()
    ctrl2.cleanup()
