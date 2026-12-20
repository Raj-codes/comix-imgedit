"""Unit tests for binary mask splitting, 16-bit ownership maps, and canvas reconstruction."""

from __future__ import annotations

import numpy as np
import pytest

from comix_imgedit.contracts import (
    COVERAGE_RULE,
    ComixError,
    ContentRef,
    ErrorCode,
    MaskSpec,
    RectI,
    SegmentKind,
    SegmentRecord,
    SegmentState,
)
from comix_imgedit.core import __all__ as core_exports
from comix_imgedit.core import (
    build_ownership_map,
    extract_masks_from_ownership,
    extract_patch,
    flatten_cubic_bezier,
    make_rect_mask,
    mask_area_px,
    raster_sha256,
    rasterize_ellipse,
    rasterize_polygon,
    rasters_equal,
    reconstruct_canvas,
    split_mask_by_cut_line,
    tight_bbox_from_mask,
    validate_ownership_coverage,
)


def _make_rgba_with_alpha_zero_rgb(w: int, h: int) -> np.ndarray:
    """Deterministic RGBA8 test image containing alpha {0, 1, 127, 254, 255} and RGB under A==0."""
    xs = np.arange(w, dtype=np.uint32)[None, :]
    ys = np.arange(h, dtype=np.uint32)[:, None]
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., 0] = ((xs * 17 + ys * 31 + 19) | 1) & 0xFF
    out[..., 1] = ((xs * 53 + ys * 11 + 7) | 2) & 0xFF
    out[..., 2] = ((xs * 29 + ys * 43 + 101) | 4) & 0xFF
    alphas = np.array([0, 1, 127, 254, 255], dtype=np.uint8)
    out[..., 3] = alphas[(xs * 3 + ys * 5) % 5]
    return np.ascontiguousarray(out)


def test_core_exports_keep_phase1_and_add_phase2_symbols() -> None:
    expected = {
        # Phase 1
        "Engine",
        "HEATMAP_INSIDE_RGBA",
        "HEATMAP_OUTSIDE_RGBA",
        "clamp_rect",
        "composite_all",
        "composite_patch",
        "compute_replace_stats",
        "extract_patch",
        "mask_sha256",
        "ownership_sha256",
        "raster_sha256",
        "rasters_equal",
        "rect_edge_snap_targets",
        "snap_drag_rect",
        "snap_point_floor",
        "validate_rect",
        # Phase 2
        "flatten_cubic_bezier",
        "flatten_path_commands",
        "rasterize_polygon",
        "rasterize_ellipse",
        "rasterize_path",
        "tight_bbox_from_mask",
        "make_rect_mask",
        "split_mask_by_cut_line",
        "mask_area_px",
        "build_ownership_map",
        "validate_ownership_coverage",
        "extract_masks_from_ownership",
        "reconstruct_canvas",
    }
    assert expected.issubset(set(core_exports))


def test_make_rect_mask_and_mask_area_px() -> None:
    m = make_rect_mask(RectI(10, 20, 15, 8))
    assert m.shape == (8, 15)
    assert m.dtype == np.uint8
    assert np.all(m == 255)
    assert mask_area_px(m) == 120

    m[0, :5] = 0
    assert mask_area_px(m) == 115

    for bad_rect in (RectI(0, 0, 0, 5), RectI(0, 0, 5, -1)):
        with pytest.raises(ComixError) as exc_info:
            make_rect_mask(bad_rect)
        assert exc_info.value.code is ErrorCode.E_INVALID_GEOMETRY


def test_split_mask_by_cut_line_straight_curved_and_sequential_cuts() -> None:
    full_mask = rasterize_ellipse(48.0, 40.0, 32.0, 26.0, 96, 80)
    orig_area = mask_area_px(full_mask)
    assert orig_area > 1000

    # 1. Interior short segment extended across the mask
    mask_a, mask_b = split_mask_by_cut_line(full_mask, [(40.0, 35.0), (55.0, 45.0)])
    assert np.all((mask_a & mask_b) == 0)
    assert np.array_equal(mask_a | mask_b, full_mask)
    assert mask_area_px(mask_a) + mask_area_px(mask_b) == orig_area

    # 2. Multi-point wavy polyline cut + second perpendicular cut -> 4 complementary pieces
    wavy = [(10.0, 36.0), (35.0, 44.0), (60.0, 32.0), (88.0, 42.0)]
    top_m, bot_m = split_mask_by_cut_line(full_mask, wavy)
    q1, q2 = split_mask_by_cut_line(top_m, [(48.0, 5.0), (46.0, 75.0)])
    q3, q4 = split_mask_by_cut_line(bot_m, [(48.0, 5.0), (46.0, 75.0)])

    pieces = [q1, q2, q3, q4]
    for i in range(len(pieces)):
        assert mask_area_px(pieces[i]) > 0
        for j in range(i + 1, len(pieces)):
            assert np.all((pieces[i] & pieces[j]) == 0)

    union_all = q1 | q2 | q3 | q4
    assert np.array_equal(union_all, full_mask)
    assert sum(mask_area_px(p) for p in pieces) == orig_area


def test_split_mask_by_cut_line_rejects_empty_side_or_invalid_polyline() -> None:
    full_mask = np.zeros((32, 32), dtype=np.uint8)
    full_mask[8:24, 8:24] = 255

    # Cut line completely outside the segment's owned pixels -> one side empty
    with pytest.raises(ComixError) as exc_miss:
        split_mask_by_cut_line(full_mask, [(0.0, 2.0), (32.0, 2.0)])
    assert exc_miss.value.code is ErrorCode.E_INVALID_GEOMETRY

    # Fewer than 2 distinct points
    for bad_line in (
        [],
        [(16.0, 16.0)],
        [(16.0, 16.0), (16.0, 16.0)],
    ):
        with pytest.raises(ComixError) as exc_bad:
            split_mask_by_cut_line(full_mask, bad_line)
        assert exc_bad.value.code is ErrorCode.E_INVALID_GEOMETRY

    # Empty source mask
    with pytest.raises(ComixError) as exc_empty:
        split_mask_by_cut_line(np.zeros((16, 16), dtype=np.uint8), [(0.0, 8.0), (16.0, 8.0)])
    assert exc_empty.value.code is ErrorCode.E_INVALID_GEOMETRY


def _build_four_piece_curved_partition(
    w: int,
    h: int,
) -> list[tuple[str, np.ndarray, RectI]]:
    cx, cy = w * 0.5, h * 0.5
    top = flatten_cubic_bezier((cx, 0.0), (cx + 18.0, cy * 0.4), (cx - 18.0, cy * 0.7), (cx, cy))
    right = flatten_cubic_bezier(
        (float(w), cy), (cx + cx * 0.6, cy + 16.0), (cx + cx * 0.3, cy - 16.0), (cx, cy)
    )
    bottom = flatten_cubic_bezier(
        (cx, float(h)), (cx - 15.0, cy + cy * 0.6), (cx + 15.0, cy + cy * 0.3), (cx, cy)
    )
    left = flatten_cubic_bezier((0.0, cy), (cx * 0.4, cy - 14.0), (cx * 0.7, cy + 14.0), (cx, cy))

    q1 = [(0.0, 0.0), *top, *list(reversed(left))[1:]]
    q2 = [(cx, 0.0), (float(w), 0.0), *right, *list(reversed(top))[1:]]
    q3 = [(float(w), cy), (float(w), float(h)), *bottom, *list(reversed(right))[1:]]
    q4 = [(cx, float(h)), (0.0, float(h)), *left, *list(reversed(bottom))[1:]]

    out: list[tuple[str, np.ndarray, RectI]] = []
    for idx, poly in enumerate((q1, q2, q3, q4), start=1):
        full_m = rasterize_polygon([poly], w, h)
        bb, crop_m = tight_bbox_from_mask(full_m)
        out.append((f"s{idx:04d}", crop_m, bb))
    return out


def test_ownership_map_build_validate_and_extract() -> None:
    w, h = 128, 96
    seg_inputs = _build_four_piece_curved_partition(w, h)
    ownership, id_table = build_ownership_map(w, h, seg_inputs)

    assert ownership.shape == (h, w)
    assert ownership.dtype == np.uint16
    assert id_table == {"1": "s0001", "2": "s0002", "3": "s0003", "4": "s0004"}

    complete, unowned = validate_ownership_coverage(
        ownership, expected_ids=["s0001", "s0002", "s0003", "s0004"]
    )
    assert complete is True
    assert unowned == 0

    # Extra expected ID that owns zero pixels -> complete is False
    complete_extra, unowned_extra = validate_ownership_coverage(
        ownership, expected_ids=["s0001", "s0002", "s0003", "s0004", "s0005"]
    )
    assert complete_extra is False
    assert unowned_extra == 0

    derived = extract_masks_from_ownership(ownership, id_table)
    canvas_sum = np.zeros((h, w), dtype=np.int32)
    for sid, crop_orig, bb_orig in seg_inputs:
        bb_got, crop_got = derived[sid]
        assert bb_got == bb_orig
        assert np.array_equal(crop_got, crop_orig)
        canvas_sum[bb_got.y : bb_got.y2, bb_got.x : bb_got.x2] += (crop_got > 0).astype(np.int32)
    assert np.all(canvas_sum == 1)

    # Punching 5 unowned pixels -> validate_ownership_coverage reports (False, 5)
    with_hole = ownership.copy()
    with_hole[10, 10:15] = 0
    assert validate_ownership_coverage(with_hole) == (False, 5)

    # Duplicate segment ID rejected
    with pytest.raises(ComixError) as exc_dup:
        build_ownership_map(w, h, [seg_inputs[0], seg_inputs[0]])
    assert exc_dup.value.code is ErrorCode.E_INVALID_GEOMETRY

    # Unused label in id_table rejected on extraction
    with pytest.raises(ComixError) as exc_unused:
        extract_masks_from_ownership(ownership, {**id_table, "5": "s0005"})
    assert exc_unused.value.code is ErrorCode.E_INVALID_GEOMETRY


def test_reconstruct_canvas_strict_identity_and_incomplete_holes() -> None:
    w, h = 128, 96
    base = _make_rgba_with_alpha_zero_rgb(w, h)
    assert np.any((base[..., 3] == 0) & np.any(base[..., :3] != 0, axis=2))

    seg_inputs = _build_four_piece_curved_partition(w, h)
    segments: list[SegmentRecord] = []
    patches: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}

    for z_idx, (sid, crop_m, bb) in enumerate(seg_inputs, start=1):
        patch = extract_patch(base, bb, mask=crop_m, bbox=bb)
        area = mask_area_px(crop_m)
        seg = SegmentRecord(
            id=sid,
            name=f"Piece {sid}",
            kind=SegmentKind.PARTITION,
            state=SegmentState.EXPORTED,
            z=z_idx,
            bbox=bb,
            export_rect=bb,
            mask=MaskSpec(
                encoding="png_gray8_binary",
                path=f"masks/{sid}.mask.png",
                coverage_rule=COVERAGE_RULE,
                area_px=area,
            ),
        )
        seg.content.original = ContentRef(
            path=f"pieces/{sid}.png",
            raster_sha256=raster_sha256(patch),
        )
        segments.append(seg)
        patches[sid] = patch
        masks[sid] = crop_m

    # 1. Full base-free reconstruction -> strictly equal to base (including RGB under alpha == 0)
    rebuilt, report = reconstruct_canvas(w, h, segments, patches, masks, allow_incomplete=False)
    assert report.is_complete is True
    assert report.total_pixels == w * h
    assert report.covered_pixels == w * h
    assert report.missing_pixels == 0
    assert report.missing_segment_ids == ()
    assert report.coverage_mask is not None
    assert np.all(report.coverage_mask == 255)
    assert rasters_equal(rebuilt, base, mode="strict")
    assert raster_sha256(rebuilt) == raster_sha256(base)

    # 2. Missing piece s0003 with allow_incomplete=False -> raises E_INCOMPLETE_COVERAGE
    patches_missing = {k: v for k, v in patches.items() if k != "s0003"}
    s0003 = next(s for s in segments if s.id == "s0003")
    expected_hole_area = s0003.mask.area_px

    with pytest.raises(ComixError) as exc_inc:
        reconstruct_canvas(w, h, segments, patches_missing, masks, allow_incomplete=False)
    assert exc_inc.value.code is ErrorCode.E_INCOMPLETE_COVERAGE
    assert exc_inc.value.details["missing_segment_ids"] == ["s0003"]
    assert exc_inc.value.details["missing_pixels"] == expected_hole_area

    # 3. Missing piece s0003 with allow_incomplete=True -> transparent holes + coverage mask
    partial, partial_rep = reconstruct_canvas(
        w, h, segments, patches_missing, masks, allow_incomplete=True
    )
    assert partial_rep.is_complete is False
    assert partial_rep.missing_segment_ids == ("s0003",)
    assert partial_rep.missing_pixels == expected_hole_area
    assert partial_rep.missing_counts_by_id == {"s0003": expected_hole_area}
    assert partial_rep.covered_pixels == w * h - expected_hole_area
    assert partial_rep.coverage_mask is not None

    hole_mask = np.zeros((h, w), dtype=bool)
    hole_mask[s0003.bbox.y : s0003.bbox.y2, s0003.bbox.x : s0003.bbox.x2] = masks["s0003"] > 0
    assert np.all(partial[hole_mask] == 0)
    assert np.array_equal(partial[~hole_mask], base[~hole_mask])
    assert np.all(partial_rep.coverage_mask[hole_mask] == 0)
    assert np.all(partial_rep.coverage_mask[~hole_mask] == 255)
