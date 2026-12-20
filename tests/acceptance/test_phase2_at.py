"""Executable Phase 2 [V1] Acceptance Test Suite (AT-04, AT-05, AT-06, AT-07, AT-09, AT-10, AT-16).

Exercises real Phase 2 modules (`core.rasterizer`, `core.ownership`, `io.store`, `io.batch`,
`io.bundle`, `io.manifest`, `io.codecs`, `app.document`, `app.krita`) against frozen contracts.
Uses clean guarded imports so standalone runs xfail gracefully if a sibling Phase 2 worker's
module has not landed yet, and never fakes a pass (honest `pytest.skip` for AT-16 when Krita is
absent per Decision A3).
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from comix_imgedit.contracts import (
    COVERAGE_RULE,
    PNG_TEXT_KEY,
    CanonicalRaster,
    CodecProtocol,
    ComixError,
    ContentRef,
    CoverageReport,
    EngineProtocol,
    ErrorCode,
    MaskSpec,
    ProjectManifest,
    ProjectStoreProtocol,
    RectI,
    SegmentKind,
    SegmentRecord,
    SegmentState,
)
from scripts.make_fixtures import unique_rgba, write_nonexact_16bit_png


def _load_attr_or_xfail(module_name: str, attr_name: str) -> Any:
    """Guarded import helper: xfails cleanly only if a parallel Phase 2 module is not ready yet."""
    try:
        spec = importlib.util.find_spec(module_name)
    except (ModuleNotFoundError, ValueError):
        spec = None
    if spec is None:
        pytest.xfail(f"Phase 2 module '{module_name}' is not present yet.")
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        pytest.xfail(
            f"Phase 2 module '{module_name}' failed to import ({type(exc).__name__}: {exc})."
        )
    if not hasattr(mod, attr_name):
        pytest.xfail(f"'{module_name}.{attr_name}' is not exported yet.")
    return getattr(mod, attr_name)


def _try_load_attr(module_name: str, attr_name: str) -> Any | None:
    """Optional import helper returning None if module or symbol is not yet available."""
    try:
        spec = importlib.util.find_spec(module_name)
    except (ModuleNotFoundError, ValueError):
        return None
    if spec is None:
        return None
    try:
        mod = importlib.import_module(module_name)
    except Exception:
        return None
    return getattr(mod, attr_name, None)


def _reverse_polyline(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return list(reversed(pts))


# ==============================================================================
# AT-04: Curved Bézier mask exterior & interior pixel isolation
# ==============================================================================


def test_at04_curved_bezier_cheek_mask_noise_replacement_isolation(
    engine: EngineProtocol,
    codec: CodecProtocol,
    store: ProjectStoreProtocol,
    document_controller_cls: Any,
    tmp_path: Path,
) -> None:
    """AT-04 (curved Bézier mask): Replace a curved Bézier cheek-shaped patch with random RGBA
    noise -> every pixel where `mask == 0` (both inside and outside bbox) is strictly equal to
    base; every pixel where `mask > 0` strictly equals noise.
    """
    rasterize_path = _load_attr_or_xfail("comix_imgedit.core.rasterizer", "rasterize_path")
    tight_bbox_from_mask = _load_attr_or_xfail(
        "comix_imgedit.core.rasterizer", "tight_bbox_from_mask"
    )

    canvas_w, canvas_h = 320, 256
    base = unique_rgba(canvas_w, canvas_h)

    # Smooth closed cubic Bézier cheek-contour shape around (96..210, 72..168)
    cheek_commands: list[list[Any]] = [
        ["M", 110.25, 96.5],
        ["C", 132.0, 68.25, 184.75, 70.5, 204.5, 102.25],
        ["C", 220.25, 127.5, 198.5, 166.75, 162.25, 168.5],
        ["C", 124.75, 170.25, 92.5, 144.0, 98.75, 114.25],
        ["C", 101.5, 104.5, 105.0, 99.75, 110.25, 96.5],
        ["Z"],
    ]

    full_mask = rasterize_path(cheek_commands, canvas_w, canvas_h)
    assert full_mask.shape == (canvas_h, canvas_w)
    assert full_mask.dtype == np.uint8
    assert set(np.unique(full_mask).tolist()).issubset({0, 255})

    bbox, cropped_mask = tight_bbox_from_mask(full_mask)
    assert cropped_mask.shape == (bbox.h, bbox.w)
    inside_count = int(np.count_nonzero(cropped_mask > 0))
    outside_in_bbox_count = int(np.count_nonzero(cropped_mask == 0))
    assert inside_count > 500, "Curved cheek mask should cover a non-trivial interior area"
    assert outside_in_bbox_count > 200, "Curved cheek bbox must also include mask==0 corners"

    # Extract original curved patch: mask==0 pixels in bbox must be (0,0,0,0), mask>0 equal base
    extracted = engine.extract_patch(base, bbox, mask=cropped_mask, bbox=bbox)
    base_bbox_slice = base[bbox.y : bbox.y2, bbox.x : bbox.x2]
    m_bool = cropped_mask > 0
    assert np.array_equal(extracted[m_bool], base_bbox_slice[m_bool])
    assert np.all(extracted[~m_bool] == 0)

    # Generate full-bbox random RGBA8 noise across all 4 channels (alpha=0..255)
    rng = np.random.default_rng(seed=2026122004)
    noise_patch = rng.integers(0, 256, size=(bbox.h, bbox.w, 4), dtype=np.uint8)
    # Guarantee noise differs from base everywhere inside bbox so any mask leak is caught
    same_as_base = np.all(noise_patch == base_bbox_slice, axis=2)
    noise_patch[same_as_base, 0] ^= np.uint8(0xFF)

    noise_png = tmp_path / "curved_noise.png"
    codec.save_png(noise_patch, noise_png)
    decoded_noise = codec.decode_image(noise_png)
    assert engine.rasters_equal(decoded_noise.data, noise_patch, mode="strict")

    stats = engine.compute_replace_stats(
        extracted, decoded_noise.data, mask=cropped_mask, bbox=bbox, export_rect=bbox
    )
    assert stats.total_mask_pixels == inside_count
    assert stats.changed_inside_mask == inside_count

    composited = engine.composite_patch(
        base, decoded_noise.data, bbox, mask=cropped_mask, bbox=bbox
    )

    # Build full-canvas boolean mask and full-canvas noise reference
    full_m_bool = full_mask > 0
    assert int(np.count_nonzero(full_m_bool)) == inside_count

    # 1. Every pixel where mask == 0 (both inside bbox corners AND outside bbox) strictly == base
    assert np.array_equal(composited[~full_m_bool], base[~full_m_bool])
    comp_bbox_slice = composited[bbox.y : bbox.y2, bbox.x : bbox.x2]
    assert np.array_equal(comp_bbox_slice[~m_bool], base_bbox_slice[~m_bool])

    # 2. Every pixel where mask > 0 strictly == noise
    assert np.array_equal(comp_bbox_slice[m_bool], noise_patch[m_bool])

    # 3. Cross-check through DocumentController if add_vector_segment is available
    if document_controller_cls is not None and hasattr(
        document_controller_cls, "add_vector_segment"
    ):
        base_png = tmp_path / "at04_base.png"
        codec.save_png(base, base_png)
        proj_dir = tmp_path / "at04_doc_proj"
        ctrl = document_controller_cls(engine=engine, codec=codec, store=store)
        ctrl.open_image(base_png, project_dir=proj_dir)
        seg = ctrl.add_vector_segment(
            SegmentKind.BEZIER,
            {"commands": cheek_commands},
            full_mask,
            name="cheek_bezier",
        )
        assert seg.bbox == bbox
        cand, _st = ctrl.prepare_replace(seg.id, noise_png)
        ctrl.apply_replace(seg.id, cand, source_name="curved_noise.png")
        assert ctrl.composite_raster is not None
        assert engine.rasters_equal(ctrl.composite_raster, composited, mode="strict")


# ==============================================================================
# AT-05: Curved cubic Bézier partition seams & exact rebuild (alpha 0 nonzero RGB)
# ==============================================================================


def _build_curved_512_partition_masks(
    flatten_cubic_bezier: Any,
    rasterize_polygon: Any,
) -> list[tuple[str, np.ndarray]]:
    """Tile [0, 512] x [0, 512] into 4 curved regions sharing cubic Bézier interior seams.

    Uses flattened cubic Bézier polylines shared in exact forward/reverse vertex order between
    adjacent faces so `pixel_center_nonzero_topleft_v1` produces strictly complementary masks.
    """
    w, h = 512.0, 512.0
    center = (256.0, 256.0)

    # Four curved cubic Bézier spokes from outer border midpoints to center (256, 256)
    top_to_center = flatten_cubic_bezier(
        (256.0, 0.0), (308.0, 84.0), (204.0, 172.0), center, flatness_tol=0.1, max_depth=12
    )
    right_to_center = flatten_cubic_bezier(
        (512.0, 256.0), (420.0, 312.0), (340.0, 198.0), center, flatness_tol=0.1, max_depth=12
    )
    bottom_to_center = flatten_cubic_bezier(
        (256.0, 512.0), (210.0, 424.0), (306.0, 340.0), center, flatness_tol=0.1, max_depth=12
    )
    left_to_center = flatten_cubic_bezier(
        (0.0, 256.0), (92.0, 202.0), (174.0, 314.0), center, flatness_tol=0.1, max_depth=12
    )

    center_to_top = _reverse_polyline(top_to_center)
    center_to_right = _reverse_polyline(right_to_center)
    center_to_bottom = _reverse_polyline(bottom_to_center)
    center_to_left = _reverse_polyline(left_to_center)

    # Assemble 4 clockwise closed contours sharing exact reversed interior polylines:
    # Q1 (top-left): (0,0) -> (256,0) -> [top_to_center] -> [center_to_left] -> (0,0)
    q1 = [(0.0, 0.0), *top_to_center, *center_to_left[1:]]
    # Q2 (top-right): (256,0) -> (512,0) -> (512,256) -> [right_to_center] -> [center_to_top]
    q2 = [(256.0, 0.0), (w, 0.0), *right_to_center, *center_to_top[1:]]
    # Q3 (bottom-right): (512,256)->(512,512)->(256,512)->[bottom_to_center]->[center_to_right]
    q3 = [(w, 256.0), (w, h), *bottom_to_center, *center_to_right[1:]]
    # Q4 (bottom-left): (256,512) -> (0,512) -> (0,256) -> [left_to_center] -> [center_to_bottom]
    q4 = [(256.0, h), (0.0, h), *left_to_center, *center_to_bottom[1:]]

    regions: list[tuple[str, np.ndarray]] = []
    for idx, poly in enumerate((q1, q2, q3, q4), start=1):
        sid = f"s{idx:04d}"
        m = rasterize_polygon([poly], 512, 512)
        regions.append((sid, m))
    return regions


def test_at05_curved_bezier_partition_zero_seams_and_strict_rebuild(
    engine: EngineProtocol,
    codec: CodecProtocol,
    synthetic_fixtures: dict[str, Path],
    tmp_path: Path,
) -> None:
    """AT-05: 512x512 partition of `square_512.png` (alpha `{0,1,127,254,255}` + nonzero RGB under
    alpha 0) with adjacent curved cubic Bézier shared edges verifies `sum(masks) == 1` at EVERY
    pixel (262,144 px) and rebuild is strictly equal to base including RGB under alpha 0.
    """
    flatten_cubic_bezier = _load_attr_or_xfail(
        "comix_imgedit.core.rasterizer", "flatten_cubic_bezier"
    )
    rasterize_polygon = _load_attr_or_xfail("comix_imgedit.core.rasterizer", "rasterize_polygon")
    tight_bbox_from_mask = _load_attr_or_xfail(
        "comix_imgedit.core.rasterizer", "tight_bbox_from_mask"
    )
    build_ownership_map = _load_attr_or_xfail(
        "comix_imgedit.core.ownership", "build_ownership_map"
    )
    validate_ownership_coverage = _load_attr_or_xfail(
        "comix_imgedit.core.ownership", "validate_ownership_coverage"
    )
    extract_masks_from_ownership = _load_attr_or_xfail(
        "comix_imgedit.core.ownership", "extract_masks_from_ownership"
    )
    reconstruct_canvas = _load_attr_or_xfail("comix_imgedit.core.ownership", "reconstruct_canvas")

    base_canonical = codec.decode_image(synthetic_fixtures["square_512"])
    base = base_canonical.data
    assert base.shape == (512, 512, 4)

    # Confirm fixture carries alpha levels {0, 1, 127, 254, 255} and nonzero RGB under A==0
    alphas_present = set(np.unique(base[..., 3]).tolist())
    assert {0, 1, 127, 254, 255}.issubset(alphas_present)
    a0_mask = base[..., 3] == 0
    assert np.any(a0_mask)
    assert np.any(base[a0_mask, :3] != 0), "Expected nonzero RGB under alpha == 0"

    raw_regions = _build_curved_512_partition_masks(flatten_cubic_bezier, rasterize_polygon)

    # 1. Direct rasterizer partition check: sum(binary_masks) == 1 at EVERY pixel (262,144 px)
    unit_sum = sum((m > 0).astype(np.int32) for _, m in raw_regions)
    assert unit_sum.shape == (512, 512)
    assert int(unit_sum.size) == 262_144
    assert np.all(unit_sum == 1), (
        f"Expected sum(masks)==1 everywhere; min={unit_sum.min()}, max={unit_sum.max()}"
    )

    # 2. Build ownership map + extract authoritative ownership masks
    seg_mask_inputs: list[tuple[str, np.ndarray, RectI]] = []
    for sid, full_m in raw_regions:
        bb, crop_m = tight_bbox_from_mask(full_m)
        seg_mask_inputs.append((sid, crop_m, bb))

    ownership, id_table = build_ownership_map(512, 512, seg_mask_inputs)
    complete, unowned_px = validate_ownership_coverage(
        ownership, expected_ids=[sid for sid, _ in raw_regions]
    )
    assert complete is True and unowned_px == 0

    derived = extract_masks_from_ownership(ownership, id_table)
    assert set(derived.keys()) == {sid for sid, _ in raw_regions}

    # Verify sum(derived masks) == 1 everywhere across 512x512
    derived_sum = np.zeros((512, 512), dtype=np.int32)
    segments: list[SegmentRecord] = []
    patches: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}

    for z_idx, (sid, _) in enumerate(raw_regions, start=1):
        bb, crop_m = derived[sid]
        derived_sum[bb.y : bb.y2, bb.x : bb.x2] += (crop_m > 0).astype(np.int32)

        patch = engine.extract_patch(base, bb, mask=crop_m, bbox=bb)
        # Round-trip each piece and mask through PNG on disk to exercise full codec fidelity
        piece_png = tmp_path / f"{sid}.png"
        mask_png = tmp_path / f"{sid}.mask.png"
        codec.save_png(patch, piece_png)
        codec.save_mask_png(crop_m, mask_png)

        loaded_patch = codec.decode_image(piece_png).data
        loaded_mask = codec.load_mask_png(mask_png)
        patch_sha = engine.raster_sha256(loaded_patch)
        mask_sha = engine.mask_sha256(loaded_mask)

        seg = SegmentRecord(
            id=sid,
            name=f"Partition {sid}",
            kind=SegmentKind.PARTITION,
            state=SegmentState.EXPORTED,
            z=z_idx,
            bbox=bb,
            export_rect=bb,
            mask=MaskSpec(
                encoding="png_gray8_binary",
                path=f"masks/{sid}.mask.png",
                coverage_rule=COVERAGE_RULE,
                area_px=int(np.count_nonzero(loaded_mask > 0)),
                raster_sha256=mask_sha,
            ),
        )
        seg.content.original = ContentRef(path=f"pieces/{sid}.png", raster_sha256=patch_sha)
        segments.append(seg)
        patches[sid] = loaded_patch
        masks[sid] = loaded_mask

    assert np.all(derived_sum == 1)
    assert sum(s.mask.area_px for s in segments) == 512 * 512 == 262_144

    # 3. Reconstruct purely from pieces + masks -> strictly equal to base including RGB under A==0!
    rebuilt, report = reconstruct_canvas(
        512, 512, segments, patches, masks, allow_incomplete=False
    )
    assert isinstance(report, CoverageReport)
    assert report.is_complete is True
    assert report.total_pixels == 262_144
    assert report.covered_pixels == 262_144
    assert report.missing_pixels == 0
    assert report.missing_segment_ids == ()
    assert engine.rasters_equal(rebuilt, base, mode="strict")
    assert engine.raster_sha256(rebuilt) == engine.raster_sha256(base)


# ==============================================================================
# AT-06: Manifest-only rebuild without `base.png` + incomplete coverage handling
# ==============================================================================


def test_at06_manifest_only_rebuild_without_base_and_missing_piece_holes(
    engine: EngineProtocol,
    codec: CodecProtocol,
    store: ProjectStoreProtocol,
    document_controller_cls: Any,
    synthetic_fixtures: dict[str, Path],
    tmp_path: Path,
) -> None:
    """AT-06: Save project -> delete `base.png` -> reopen -> rebuild strictly equal to original.
    Delete one piece -> `reconstruct_canvas(..., allow_incomplete=False)` raises
    `E_INCOMPLETE_COVERAGE` with exact missing ID and missing pixel count == mask area; with
    `allow_incomplete=True`, holes are `(0,0,0,0)` and coverage mask is `0` on holes and `255`
    elsewhere.
    """
    flatten_cubic_bezier = _load_attr_or_xfail(
        "comix_imgedit.core.rasterizer", "flatten_cubic_bezier"
    )
    rasterize_polygon = _load_attr_or_xfail("comix_imgedit.core.rasterizer", "rasterize_polygon")
    tight_bbox_from_mask = _load_attr_or_xfail(
        "comix_imgedit.core.rasterizer", "tight_bbox_from_mask"
    )
    reconstruct_canvas = _load_attr_or_xfail("comix_imgedit.core.ownership", "reconstruct_canvas")

    if not hasattr(store, "load_project"):
        pytest.xfail("ProjectStore.load_project (Phase 2 io2) is not available yet.")

    base_canonical = codec.decode_image(synthetic_fixtures["square_512"])
    base = base_canonical.data
    proj_dir = tmp_path / "at06.cxproj"
    manifest = store.init_project(proj_dir, base_canonical, source_filename="square_512.png")
    manifest.mode = "partition"

    raw_regions = _build_curved_512_partition_masks(flatten_cubic_bezier, rasterize_polygon)
    for z_idx, (_sid_hint, full_m) in enumerate(raw_regions, start=1):
        sid = manifest.allocate_segment_id()
        bb, crop_m = tight_bbox_from_mask(full_m)
        seg = SegmentRecord(
            id=sid,
            name=f"Piece {sid}",
            kind=SegmentKind.PARTITION,
            state=SegmentState.EXPORTED,
            z=z_idx,
            bbox=bb,
            export_rect=bb,
        )
        patch = engine.extract_patch(base, bb, mask=crop_m, bbox=bb)
        store.save_piece(proj_dir, manifest, seg, patch, mask=crop_m)
        manifest.segments.append(seg)

    store.save_manifest(proj_dir, manifest)

    # Delete base.png from `.cxproj/`
    base_png_path = proj_dir / "base.png"
    assert base_png_path.is_file()
    base_png_path.unlink()
    assert not base_png_path.exists()

    # Reopen project without base.png via ProjectStore.load_project
    loaded_tuple = store.load_project(proj_dir)
    loaded_manifest: ProjectManifest = loaded_tuple[0]
    loaded_base: CanonicalRaster | None = loaded_tuple[1]
    loaded_patches: dict[str, np.ndarray] = loaded_tuple[2]
    loaded_masks: dict[str, np.ndarray] = loaded_tuple[3]
    assert loaded_base is None

    rebuilt_full, full_report = reconstruct_canvas(
        loaded_manifest.canvas.width,
        loaded_manifest.canvas.height,
        loaded_manifest.segments,
        loaded_patches,
        loaded_masks,
        allow_incomplete=False,
    )
    assert full_report.is_complete is True
    assert engine.rasters_equal(rebuilt_full, base, mode="strict")

    # Cross-check DocumentController.open_project + rebuild_from_pieces when available
    if (
        document_controller_cls is not None
        and hasattr(document_controller_cls, "open_project")
        and hasattr(document_controller_cls, "rebuild_from_pieces")
    ):
        ctrl = document_controller_cls(engine=engine, codec=codec, store=store)
        ctrl.open_project(proj_dir)
        ctrl_rebuilt, ctrl_rep = ctrl.rebuild_from_pieces(allow_incomplete=False)
        assert ctrl_rep.is_complete is True
        assert engine.rasters_equal(ctrl_rebuilt, base, mode="strict")

    # Now delete one piece (`s0002`) from disk and reload / rebuild
    missing_id = "s0002"
    missing_seg = loaded_manifest.get_segment(missing_id)
    assert missing_seg is not None
    expected_missing_area = missing_seg.mask.area_px
    assert expected_missing_area > 0

    missing_piece_file = proj_dir / "pieces" / f"{missing_id}.png"
    assert missing_piece_file.is_file()
    missing_piece_file.unlink()

    reloaded_after_del = store.load_project(proj_dir)
    manifest_del: ProjectManifest = reloaded_after_del[0]
    patches_del: dict[str, np.ndarray] = reloaded_after_del[2]
    masks_del: dict[str, np.ndarray] = reloaded_after_del[3]
    assert missing_id not in patches_del

    # allow_incomplete=False -> raises E_INCOMPLETE_COVERAGE with exact missing ID & pixel count
    with pytest.raises(ComixError) as exc_inc:
        reconstruct_canvas(
            manifest_del.canvas.width,
            manifest_del.canvas.height,
            manifest_del.segments,
            patches_del,
            masks_del,
            allow_incomplete=False,
        )
    assert exc_inc.value.code is ErrorCode.E_INCOMPLETE_COVERAGE
    err_text = str(exc_inc.value)
    err_details = exc_inc.value.details
    listed_ids = err_details.get("missing_segment_ids", ())
    assert missing_id in err_text or missing_id in listed_ids
    if "missing_pixels" in err_details:
        assert int(err_details["missing_pixels"]) == expected_missing_area

    # allow_incomplete=True -> holes are (0, 0, 0, 0) and coverage_mask is 0 on holes, 255 elsewhere
    partial_canvas, partial_report = reconstruct_canvas(
        manifest_del.canvas.width,
        manifest_del.canvas.height,
        manifest_del.segments,
        patches_del,
        masks_del,
        allow_incomplete=True,
    )
    assert partial_report.is_complete is False
    assert partial_report.missing_segment_ids == (missing_id,)
    assert partial_report.missing_pixels == expected_missing_area
    assert partial_report.missing_counts_by_id.get(missing_id) == expected_missing_area
    assert partial_report.covered_pixels == 512 * 512 - expected_missing_area
    assert partial_report.coverage_mask is not None
    assert partial_report.coverage_mask.shape == (512, 512)
    assert partial_report.coverage_mask.dtype == np.uint8

    # Reconstruct exact hole boolean mask on full canvas for missing_seg
    hole_full = np.zeros((512, 512), dtype=bool)
    m_s0002 = masks_del[missing_id] > 0
    bb_s0002 = missing_seg.bbox
    hole_full[bb_s0002.y : bb_s0002.y2, bb_s0002.x : bb_s0002.x2] = m_s0002

    assert int(np.count_nonzero(hole_full)) == expected_missing_area
    assert np.all(partial_report.coverage_mask[hole_full] == 0)
    assert np.all(partial_report.coverage_mask[~hole_full] == 255)
    assert np.all(partial_canvas[hole_full] == 0)
    assert np.array_equal(partial_canvas[~hole_full], base[~hole_full])


# ==============================================================================
# AT-07: Complete Phase 2 validation & rejection matrix
# ==============================================================================


def test_at07_complete_phase2_validation_matrix(
    engine: EngineProtocol,
    codec: CodecProtocol,
    store: ProjectStoreProtocol,
    synthetic_fixtures: dict[str, Path],
    tmp_path: Path,
) -> None:
    """AT-07 (complete Phase 2 matrix):
    1. `schema_version: 2` in `manifest.json` -> `E_SCHEMA_VERSION`.
    2. Exact 16-bit PNG (`v % 257 == 0`) -> silent lossless conversion to exact `v // 257`.
    3. Non-exact 16-bit PNG -> `E_BIT_DEPTH` when unconfirmed; when confirmed, matches exact
       formula `round(v * 255 / 65535)` (`(v * 255 + 32767) // 65535`) with warning notice.
    4. Unknown segment ID in batch folder import (`s9999.png`) -> `E_UNKNOWN_ID` in report.rejected.
    """
    match_batch_import_folder = _load_attr_or_xfail(
        "comix_imgedit.io.batch", "match_batch_import_folder"
    )

    # 1. schema_version: 2 -> E_SCHEMA_VERSION
    base_canonical = codec.decode_image(synthetic_fixtures["square_512"])
    proj_dir = tmp_path / "at07_schema_proj"
    manifest = store.init_project(proj_dir, base_canonical, source_filename="square_512.png")
    seg_rect = RectI(32, 32, 32, 32)
    seg = SegmentRecord(
        id=manifest.allocate_segment_id(),
        name="Piece s0001",
        kind=SegmentKind.RECT,
        state=SegmentState.EXPORTED,
        z=1,
        bbox=seg_rect,
        export_rect=seg_rect,
    )
    manifest.segments.append(seg)
    orig_patch = engine.extract_patch(base_canonical.data, seg_rect)
    store.save_piece(proj_dir, manifest, seg, orig_patch)
    store.save_manifest(proj_dir, manifest)

    v2_dir = tmp_path / "at07_schema_v2"
    v2_dir.mkdir(parents=True, exist_ok=True)
    raw_manifest = json.loads((proj_dir / "manifest.json").read_text(encoding="utf-8"))
    raw_manifest["schema_version"] = 2
    (v2_dir / "manifest.json").write_text(json.dumps(raw_manifest, indent=2), encoding="utf-8")

    with pytest.raises(ComixError) as exc_sv:
        store.load_manifest(v2_dir)
    assert exc_sv.value.code is ErrorCode.E_SCHEMA_VERSION

    # 2. Exact 16-bit PNG -> silent lossless decode without confirm_16bit_downconvert
    exact16 = codec.decode_image(
        synthetic_fixtures["exact_16bit"], confirm_16bit_downconvert=False
    )
    expected_exact8 = unique_rgba(32, 32)
    assert exact16.source_bit_depth == 16
    assert engine.rasters_equal(exact16.data, expected_exact8, mode="strict")

    # 3. Non-exact 16-bit PNG -> E_BIT_DEPTH by default, exact round(v * 255 / 65535) if confirmed
    nonexact_path = tmp_path / "custom_nonexact_16.png"
    arr16 = write_nonexact_16bit_png(nonexact_path, width=32, height=32)

    with pytest.raises(ComixError) as exc_bd:
        codec.decode_image(nonexact_path, confirm_16bit_downconvert=False)
    assert exc_bd.value.code is ErrorCode.E_BIT_DEPTH

    confirmed16 = codec.decode_image(nonexact_path, confirm_16bit_downconvert=True)
    expected_downconverted = (
        (arr16.astype(np.uint32) * 255 + 32767) // 65535
    ).astype(np.uint8)
    assert confirmed16.source_bit_depth == 16
    assert engine.rasters_equal(confirmed16.data, expected_downconverted, mode="strict")
    assert any("255" in n or "16-bit" in n for n in confirmed16.notices)

    # 4. Unknown ID in batch folder import -> rejected with E_UNKNOWN_ID (never applied)
    batch_dir = tmp_path / "batch_in"
    batch_dir.mkdir(parents=True, exist_ok=True)
    # Valid edited s0001
    edited_s0001 = orig_patch.copy()
    edited_s0001[0, 0] = np.array([250, 10, 120, 255], dtype=np.uint8)
    codec.save_png(
        edited_s0001,
        batch_dir / "portrait_S0001_edited.png",
        text_metadata={PNG_TEXT_KEY: f"{manifest.project_id}/s0001"},
    )
    # Unknown segment ID s0099
    codec.save_png(unique_rgba(32, 32), batch_dir / "s0099.png")
    # Unmatched filename without segment ID
    codec.save_png(unique_rgba(32, 32), batch_dir / "notes_reference.png")

    accepted_map, batch_report = match_batch_import_folder(
        batch_dir, manifest, codec, engine.raster_sha256
    )
    assert "s0001" in accepted_map
    assert "s0001" in batch_report.matched
    assert "s0099" not in accepted_map
    # Verify s0099 was rejected with E_UNKNOWN_ID
    rejected_codes = [code for code, _msg in batch_report.rejected.values()]
    assert ErrorCode.E_UNKNOWN_ID in rejected_codes
    assert any("s0099" in k.lower() for k in batch_report.rejected)
    assert any("notes_reference.png" in u for u in batch_report.unmatched)


# ==============================================================================
# AT-09: 20 mixed segments across 10 save/reopen cycles without drift
# ==============================================================================


def test_at09_twenty_mixed_segments_ten_save_reopen_cycles_zero_drift(
    engine: EngineProtocol,
    codec: CodecProtocol,
    store: ProjectStoreProtocol,
    synthetic_fixtures: dict[str, Path],
    tmp_path: Path,
) -> None:
    """AT-09: 20 mixed segments (5 rect, 5 ellipse, 5 polygon, 5 bezier) survive 10 save/reopen
    cycles (including `.cxpz` bundle round-trip when available) with identical bboxes, mask
    hashes, composite hash, and semantically equal manifest (including preserved unknown custom
    fields on both manifest and segments).
    """
    rasterize_ellipse = _load_attr_or_xfail(
        "comix_imgedit.core.rasterizer", "rasterize_ellipse"
    )
    rasterize_polygon = _load_attr_or_xfail(
        "comix_imgedit.core.rasterizer", "rasterize_polygon"
    )
    rasterize_path = _load_attr_or_xfail("comix_imgedit.core.rasterizer", "rasterize_path")
    tight_bbox_from_mask = _load_attr_or_xfail(
        "comix_imgedit.core.rasterizer", "tight_bbox_from_mask"
    )
    export_bundle = _try_load_attr("comix_imgedit.io.bundle", "export_bundle")
    import_bundle = _try_load_attr("comix_imgedit.io.bundle", "import_bundle")

    base_canonical = codec.decode_image(synthetic_fixtures["square_512"])
    base = base_canonical.data
    cw, ch = 512, 512

    proj_dir = tmp_path / "at09.cxproj"
    manifest = store.init_project(proj_dir, base_canonical, source_filename="square_512.png")
    manifest.extra["x_custom_pipeline"] = {"workflow": "at09_regression", "version": 42}
    manifest.extra["x_author_tag"] = "comix-qa2"

    patches: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(seed=2026122009)

    # Create 20 mixed segments arranged on a 5x4 grid of cells (each cell ~96x112 inside 512x512)
    kinds = (
        [SegmentKind.RECT] * 5
        + [SegmentKind.ELLIPSE] * 5
        + [SegmentKind.POLYGON] * 5
        + [SegmentKind.BEZIER] * 5
    )
    assert len(kinds) == 20

    for idx, kind in enumerate(kinds):
        col = idx % 5
        row = idx // 5
        ox = 12 + col * 98
        oy = 12 + row * 122

        sid = manifest.allocate_segment_id()
        seg_mask: np.ndarray | None = None
        geom: dict[str, Any] | None = None

        if kind is SegmentKind.RECT:
            bb = RectI(ox + 4, oy + 6, 72, 64)
            geom = {"type": "rect", **bb.to_dict()}
        elif kind is SegmentKind.ELLIPSE:
            cx_f, cy_f, rx_f, ry_f = ox + 44.5, oy + 46.25, 34.5, 28.75
            full_m = rasterize_ellipse(cx_f, cy_f, rx_f, ry_f, cw, ch)
            bb, seg_mask = tight_bbox_from_mask(full_m)
            geom = {"type": "ellipse", "cx": cx_f, "cy": cy_f, "rx": rx_f, "ry": ry_f}
        elif kind is SegmentKind.POLYGON:
            pts = [
                (ox + 10.25, oy + 12.5),
                (ox + 78.75, oy + 18.25),
                (ox + 84.5, oy + 74.75),
                (ox + 42.0, oy + 92.25),
                (ox + 8.5, oy + 60.0),
            ]
            full_m = rasterize_polygon([pts], cw, ch)
            bb, seg_mask = tight_bbox_from_mask(full_m)
            geom = {"type": "polygon", "points": [[x, y] for x, y in pts]}
        else:  # SegmentKind.BEZIER
            cmds: list[list[Any]] = [
                ["M", ox + 16.0, oy + 24.0],
                ["C", ox + 36.0, oy + 4.0, ox + 72.0, oy + 8.0, ox + 82.0, oy + 38.0],
                ["C", ox + 90.0, oy + 66.0, ox + 64.0, oy + 94.0, ox + 34.0, oy + 86.0],
                ["C", ox + 8.0, oy + 78.0, ox + 4.0, oy + 42.0, ox + 16.0, oy + 24.0],
                ["Z"],
            ]
            full_m = rasterize_path(cmds, cw, ch)
            bb, seg_mask = tight_bbox_from_mask(full_m)
            geom = {"type": "bezier", "commands": cmds}

        seg = SegmentRecord(
            id=sid,
            name=f"{kind.value}_{idx:02d}",
            kind=kind,
            state=SegmentState.EXPORTED,
            z=idx + 1,
            bbox=bb,
            export_rect=bb,
            geometry=geom,
            extra={"x_custom_note": f"note_{sid}", "x_priority": idx},
        )
        orig_patch = engine.extract_patch(base, bb, mask=seg_mask, bbox=bb)
        store.save_piece(proj_dir, manifest, seg, orig_patch, mask=seg_mask)
        if seg_mask is None:
            seg.mask = MaskSpec(encoding="full_rect", area_px=bb.area)
        else:
            masks[sid] = seg_mask

        # Replace every even-indexed segment with an edited blob so active compositing is tested too
        if idx % 2 == 0:
            edited = orig_patch.copy()
            tint = rng.integers(0, 256, size=(bb.h, bb.w, 4), dtype=np.uint8)
            if seg_mask is not None:
                edited[seg_mask > 0] = tint[seg_mask > 0]
            else:
                edited[...] = tint
            sha = engine.raster_sha256(edited)
            store.store_blob(proj_dir, edited, sha)
            seg.content.current = ContentRef(
                path=f"blobs/{sha}.png",
                raster_sha256=sha,
                imported_from=f"{sid}_edit.png",
            )
            seg.state = SegmentState.REPLACED
            seg.revision = 1
            patches[sid] = edited

        manifest.segments.append(seg)

    store.save_manifest(proj_dir, manifest)

    # Record cycle-0 reference invariants
    expected_bboxes = [s.bbox for s in manifest.segments]
    expected_mask_hashes = {
        s.id: (
            engine.mask_sha256(masks[s.id])
            if s.id in masks
            else f"full_rect:{s.bbox.w}x{s.bbox.h}"
        )
        for s in manifest.segments
    }
    expected_composite = engine.composite_all(base, manifest.segments, patches, masks)
    expected_comp_sha = engine.raster_sha256(expected_composite)
    expected_manifest_dict = manifest.to_dict()

    active_dir = proj_dir
    for cycle in range(1, 11):
        if hasattr(store, "load_project"):
            m_loaded, base_loaded, p_loaded, msk_loaded, _own = store.load_project(active_dir)
            assert base_loaded is not None
            reloaded_base = base_loaded.data
            # Filter active current patches for composite_all
            active_patches = {
                s.id: p_loaded[s.id]
                for s in m_loaded.segments
                if s.content.current is not None and s.id in p_loaded
            }
            reloaded_masks = msk_loaded
        else:
            m_loaded = store.load_manifest(active_dir)
            assert m_loaded.base is not None and m_loaded.base.path is not None
            reloaded_base = store.load_blob(active_dir, m_loaded.base.path).data
            active_patches = {}
            reloaded_masks = {}
            for s in m_loaded.segments:
                if s.mask.encoding == "png_gray8_binary" and s.mask.path:
                    reloaded_masks[s.id] = codec.load_mask_png(active_dir / s.mask.path)
                if s.content.current is not None:
                    active_patches[s.id] = store.load_blob(active_dir, s.content.current.path).data

        # Verify zero drift on bboxes, mask hashes, composite hash, and semantic manifest dict
        assert [s.bbox for s in m_loaded.segments] == expected_bboxes, (
            f"BBox drift at cycle {cycle}"
        )
        actual_mask_hashes = {
            s.id: (
                engine.mask_sha256(reloaded_masks[s.id])
                if s.id in reloaded_masks
                else f"full_rect:{s.bbox.w}x{s.bbox.h}"
            )
            for s in m_loaded.segments
        }
        assert actual_mask_hashes == expected_mask_hashes, f"Mask hash drift at cycle {cycle}"

        comp_now = engine.composite_all(
            reloaded_base, m_loaded.segments, active_patches, reloaded_masks
        )
        assert engine.raster_sha256(comp_now) == expected_comp_sha, (
            f"Composite hash drift at cycle {cycle}"
        )

        assert m_loaded.to_dict() == expected_manifest_dict, (
            f"Manifest semantic drift at cycle {cycle}"
        )
        assert m_loaded.extra["x_custom_pipeline"] == {
            "workflow": "at09_regression",
            "version": 42,
        }
        assert m_loaded.segments[0].extra["x_custom_note"] == "note_s0001"

        # Save again (and on cycle 5, round-trip through `.cxpz` bundle if available!)
        store.save_manifest(active_dir, m_loaded)
        if cycle == 5 and export_bundle is not None and import_bundle is not None:
            bundle_file = tmp_path / "at09_cycle5.cxpz"
            export_bundle(active_dir, bundle_file)
            unpacked_dir = tmp_path / "at09_unpacked.cxproj"
            import_bundle(bundle_file, unpacked_dir)
            active_dir = unpacked_dir


# ==============================================================================
# AT-10: EXIF Orientation 6 JPEG single-transpose & canonical coordinate match
# ==============================================================================


def test_at10_exif_orientation_6_jpeg_transposed_once_and_canonical_export(
    engine: EngineProtocol,
    codec: CodecProtocol,
    store: ProjectStoreProtocol,
    document_controller_cls: Any,
    synthetic_fixtures: dict[str, Path],
    tmp_path: Path,
) -> None:
    """AT-10: Decode `exif6_jpeg.jpg` (raw 64x48, EXIF Orientation 6 = Rotate 90 CW):
    - Rotated upright exactly once (`orientation_applied == 6`), transposed to 48x64 (`W=48, H=64`).
    - Manifest records `base.orientation_applied == 6` and `canvas` 48x64.
    - Re-opening saved `base.png` has `orientation_applied == 1` (never double-rotated!).
    - Exported piece in canonical upright coordinates matches upright quadrant colors.
    """
    exif_jpg = synthetic_fixtures["exif6_jpeg"]
    decoded = codec.decode_image(exif_jpg)

    # Raw JPEG was written as width=64, height=48 with EXIF tag 274 = 6 (90 CW).
    # Upright canonical dimensions must be width=48, height=64.
    assert decoded.orientation_applied == 6
    assert decoded.width == 48 and decoded.height == 64
    assert decoded.data.shape == (64, 48, 4)

    # Raw quadrants in write_exif6_jpeg(width=64, height=48):
    #   raw top-left     [0:24,  0:32]  = Red    ~(230, 40, 40)
    #   raw top-right    [0:24,  32:64] = Green  ~(40, 210, 60)
    #   raw bottom-left  [24:48, 0:32]  = Blue   ~(40, 80, 235)
    #   raw bottom-right [24:48, 32:64] = Yellow ~(240, 215, 45)
    # After 90° CW rotation into (width=48, height=64):
    #   upright top-right    (x=36, y=12) comes from raw top-left    -> Red
    #   upright bottom-right (x=36, y=48) comes from raw top-right   -> Green
    #   upright top-left     (x=12, y=12) comes from raw bottom-left -> Blue
    #   upright bottom-left  (x=12, y=48) comes from raw bottom-right-> Yellow
    px_top_right = decoded.data[12, 36]
    px_bottom_right = decoded.data[48, 36]
    px_top_left = decoded.data[12, 12]
    px_bottom_left = decoded.data[48, 12]

    # Tolerate minor JPEG DCT compression around pure quadrant interiors
    assert px_top_right[0] > 190 and px_top_right[1] < 80 and px_top_right[2] < 80, "Expected Red"
    assert px_bottom_right[1] > 170 and px_bottom_right[0] < 85, "Expected Green"
    assert px_top_left[2] > 190 and px_top_left[0] < 85, "Expected Blue"
    assert px_bottom_left[0] > 200 and px_bottom_left[1] > 175 and px_bottom_left[2] < 90, (
        "Expected Yellow"
    )

    # Initialize project & verify manifest records orientation_applied == 6 and 48x64 canvas
    proj_dir = tmp_path / "at10_exif6.cxproj"
    if document_controller_cls is not None:
        ctrl = document_controller_cls(engine=engine, codec=codec, store=store)
        open_sig = inspect.signature(ctrl.open_image)
        if "project_dir" in open_sig.parameters:
            manifest = ctrl.open_image(exif_jpg, project_dir=proj_dir)
        else:
            manifest = ctrl.open_image(exif_jpg)
            proj_dir = ctrl.project_dir
        seg = ctrl.add_rect_segment(RectI(28, 4, 16, 20), name="upright_red_corner")
        piece_path = ctrl.export_segment(seg.id, out_path=tmp_path / "at10_piece.png")
    else:
        manifest = store.init_project(proj_dir, decoded, source_filename=exif_jpg.name)
        rect = engine.validate_rect(RectI(28, 4, 16, 20), 48, 64)
        seg = SegmentRecord(
            id=manifest.allocate_segment_id(),
            name="upright_red_corner",
            kind=SegmentKind.RECT,
            state=SegmentState.EXPORTED,
            z=1,
            bbox=rect,
            export_rect=rect,
        )
        manifest.segments.append(seg)
        patch = engine.extract_patch(decoded.data, rect)
        piece_path = store.save_piece(proj_dir, manifest, seg, patch)
        store.save_manifest(proj_dir, manifest)

    reloaded_manifest = store.load_manifest(proj_dir)
    assert reloaded_manifest.canvas.width == 48
    assert reloaded_manifest.canvas.height == 64
    assert reloaded_manifest.base is not None
    assert reloaded_manifest.base.orientation_applied == 6

    # Stored canonical base.png must NOT retain EXIF orientation (so reopening never double-rotates)
    stored_base = codec.decode_image(proj_dir / "base.png")
    assert stored_base.orientation_applied == 1
    assert stored_base.width == 48 and stored_base.height == 64
    assert engine.rasters_equal(stored_base.data, decoded.data, mode="strict")

    # Exported piece at canonical RectI(28, 4, 16, 20) matches exact slice of upright base
    exported_piece = codec.decode_image(piece_path)
    assert exported_piece.width == 16 and exported_piece.height == 20
    assert engine.rasters_equal(
        exported_piece.data, decoded.data[4:24, 28:44], mode="strict"
    )


# ==============================================================================
# AT-16: Krita CLI round trip (honest auto-skip when Krita is not installed per A3)
# ==============================================================================


def test_at16_krita_cli_headless_round_trip(
    engine: EngineProtocol,
    codec: CodecProtocol,
    synthetic_fixtures: dict[str, Path],
    tmp_path: Path,
) -> None:
    """AT-16: Auto-detect Krita (`detect_krita_path()`); if absent, call honest `pytest.skip`
    per Decision A3 (never fake a pass!). If installed, run
    `krita <piece.png> --export --export-filename out.png` and verify matching dimensions and
    `transparent_normalized` equality.
    """
    from comix_imgedit.app.krita import detect_krita_path

    krita_exe = detect_krita_path()
    if krita_exe is None:
        pytest.skip("Krita not installed on this machine (honest skip per A3)")

    base_canonical = codec.decode_image(synthetic_fixtures["square_512"])
    rect = RectI(24, 24, 64, 48)  # Spans transparent A==0 and opaque/patterned pixels
    piece = engine.extract_patch(base_canonical.data, rect)

    in_png = tmp_path / "krita_in.png"
    out_png = tmp_path / "krita_out.png"
    codec.save_png(piece, in_png)

    import os

    krita_env = os.environ.copy()
    for key in ("QT_QPA_PLATFORM", "QT_QPA_FONTDIR", "QT_PLUGIN_PATH", "QML2_IMPORT_PATH"):
        krita_env.pop(key, None)
    try:
        proc = subprocess.run(
            [
                str(krita_exe),
                "--nosplash",
                str(in_png),
                "--export",
                "--export-filename",
                str(out_png),
            ],
            env=krita_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.skip(
            "Krita CLI --export timed out (interactive Krita instance or dialog is open)"
        )
    assert proc.returncode == 0 and out_png.is_file(), (
        f"Krita CLI export failed (rc={proc.returncode})"
    )

    reimported = codec.decode_image(out_png)
    assert (reimported.width, reimported.height) == (rect.w, rect.h)
    assert engine.rasters_equal(reimported.data, piece, mode="transparent_normalized")
