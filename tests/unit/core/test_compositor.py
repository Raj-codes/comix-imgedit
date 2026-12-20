"""Unit tests for comix_imgedit.core.compositor and Engine."""

from __future__ import annotations

import numpy as np
import pytest

from comix_imgedit.contracts import (
    ComixError,
    ContentRef,
    EngineProtocol,
    ErrorCode,
    RectI,
    SegmentContent,
    SegmentKind,
    SegmentRecord,
    SegmentState,
)
from comix_imgedit.core import (
    HEATMAP_INSIDE_RGBA,
    HEATMAP_OUTSIDE_RGBA,
    Engine,
    composite_all,
    composite_patch,
    compute_replace_stats,
    extract_patch,
    raster_sha256,
    rasters_equal,
)


def make_unique_canvas(w: int, h: int) -> np.ndarray:
    """Deterministic RGBA8 raster encoding unique (x, y) pixels with nonzero RGB under A=0."""
    xs = np.arange(w, dtype=np.uint32)[None, :]
    ys = np.arange(h, dtype=np.uint32)[:, None]
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[..., 0] = (xs + 1) & 0xFF
    arr[..., 1] = (ys + 1) & 0xFF
    arr[..., 2] = (((xs >> 8) * 37 + (ys >> 8) * 73 + (xs ^ ys)) | 1) & 0xFF
    alphas = np.array([0, 1, 127, 254, 255], dtype=np.uint8)
    arr[..., 3] = alphas[(xs * 7 + ys * 13) % 5]
    return arr


def test_engine_implements_protocol() -> None:
    engine = Engine()
    assert isinstance(engine, EngineProtocol)


def test_extract_patch_exact_slice_and_mask_semantics() -> None:
    base = make_unique_canvas(120, 90)
    rect = RectI(35, 22, 24, 18)
    patch = extract_patch(base, rect)
    assert patch.shape == (18, 24, 4)
    assert patch.dtype == np.uint8
    assert patch.flags["C_CONTIGUOUS"]
    assert np.array_equal(patch, base[22:40, 35:59])

    # Mutating patch must never mutate base
    base_before = base.copy()
    patch[0, 0] = (9, 9, 9, 9)
    assert np.array_equal(base, base_before)

    # Binary mask with non-255 positive values must NOT multiply mask into alpha
    mask = np.zeros((18, 24), dtype=np.uint8)
    mask[3:12, 4:19] = 128  # positive non-255 value to verify zero alpha-multiplication
    masked_patch = extract_patch(base, rect, mask=mask)
    expected_sub = base[22:40, 35:59]
    assert np.array_equal(masked_patch[3:12, 4:19], expected_sub[3:12, 4:19])
    outside = mask == 0
    assert np.all(masked_patch[outside] == 0)


def test_extract_patch_preserves_outer_context_margin() -> None:
    base = make_unique_canvas(100, 80)
    bbox = RectI(20, 15, 16, 12)
    export_rect = RectI(16, 11, 24, 20)  # 4px context margin around bbox
    mask = np.zeros((12, 16), dtype=np.uint8)
    mask[2:10, 3:13] = 255

    extracted = extract_patch(base, export_rect, mask=mask, bbox=bbox)
    raw_export = base[11:31, 16:40]

    # Context margin (outside bbox [4:16, 4:20]) keeps source RGBA unchanged
    margin_bool = np.ones((20, 24), dtype=bool)
    margin_bool[4:16, 4:20] = False
    assert np.array_equal(extracted[margin_bool], raw_export[margin_bool])

    # Inside bbox: mask > 0 keeps source RGBA, mask == 0 is (0, 0, 0, 0)
    inner_extracted = extracted[4:16, 4:20]
    inner_source = raw_export[4:16, 4:20]
    assert np.array_equal(inner_extracted[mask > 0], inner_source[mask > 0])
    assert np.all(inner_extracted[mask == 0] == 0)


def test_compute_replace_stats_size_mismatch_and_heatmap() -> None:
    orig = make_unique_canvas(32, 32)
    wrong = make_unique_canvas(33, 32)

    with pytest.raises(ComixError) as exc_info:
        compute_replace_stats(orig, wrong)
    assert exc_info.value.code is ErrorCode.E_SIZE_MISMATCH
    assert "33x32" in exc_info.value.message
    assert "32x32" in exc_info.value.message
    assert exc_info.value.details["expected_width"] == 32
    assert exc_info.value.details["actual_width"] == 33

    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 255  # 16x16 = 256 mask pixels

    repl = orig.copy()
    # Edit 3 pixels inside mask (including 1 pixel where only RGB under alpha=0 changes)
    repl[10, 10] = orig[10, 10] ^ np.array([1, 0, 0, 0], dtype=np.uint8)
    repl[12, 15] = (1, 2, 3, 4)
    repl[20, 20, 3] ^= 0xFF
    # Edit 2 pixels outside mask
    repl[0, 0] = orig[0, 0] ^ np.array([0, 1, 0, 0], dtype=np.uint8)
    repl[31, 31] = orig[31, 31] ^ np.array([0, 0, 1, 0], dtype=np.uint8)

    stats = compute_replace_stats(orig, repl, mask=mask)
    assert stats.changed_inside_mask == 3
    assert stats.changed_outside_mask == 2
    assert stats.total_mask_pixels == 256
    assert stats.width == 32
    assert stats.height == 32
    assert stats.expected_width == 32
    assert stats.expected_height == 32
    assert stats.diff_heatmap is not None
    assert stats.diff_heatmap.shape == (32, 32, 4)
    assert tuple(stats.diff_heatmap[10, 10]) == HEATMAP_INSIDE_RGBA
    assert tuple(stats.diff_heatmap[0, 0]) == HEATMAP_OUTSIDE_RGBA
    assert tuple(stats.diff_heatmap[5, 5]) == (0, 0, 0, 0)


def test_single_pixel_edits_corners_and_center_nonsquare() -> None:
    """1-pixel edits at 4 corners + center of 37x19 patch land at exact (x+u, y+v)."""
    base = make_unique_canvas(200, 150)
    rect = RectI(x=63, y=41, w=37, h=19)
    orig_patch = extract_patch(base, rect)

    probe_coords = [
        (0, 0),
        (rect.w - 1, 0),
        (0, rect.h - 1),
        (rect.w - 1, rect.h - 1),
        (rect.w // 2, rect.h // 2),
    ]
    for u, v in probe_coords:
        edited = orig_patch.copy()
        new_pixel = edited[v, u] ^ np.array([0xFF, 0x55, 0xAA, 0x00], dtype=np.uint8)
        edited[v, u] = new_pixel

        composited = composite_patch(base, edited, rect)
        diff_yx = np.argwhere(np.any(composited != base, axis=2))
        assert len(diff_yx) == 1, f"Expected strictly 1 changed pixel for ({u}, {v}), got {diff_yx}"
        cy, cx = int(diff_yx[0][0]), int(diff_yx[0][1])
        assert (cx, cy) == (rect.x + u, rect.y + v)
        assert np.array_equal(composited[cy, cx], new_pixel)


def test_composite_patch_replace_within_mask_not_porter_duff() -> None:
    """Verify composite_patch performs direct RGBA replacement, NOT alpha blending."""
    canvas = np.full((20, 20, 4), (200, 150, 100, 255), dtype=np.uint8)
    rect = RectI(5, 4, 8, 6)
    mask = np.zeros((6, 8), dtype=np.uint8)
    mask[1:5, 2:6] = 255

    # Semi-transparent and transparent replacement pixels overwrite opaque canvas directly
    patch = np.full((6, 8, 4), (10, 20, 30, 0), dtype=np.uint8)
    patch[2, 3] = (40, 50, 60, 128)
    # Noise outside mask must be completely ignored
    patch[mask == 0] = (99, 88, 77, 255)

    result = composite_patch(canvas, patch, rect, mask=mask)

    # Outside export_rect unchanged
    outside_canvas = np.ones((20, 20), dtype=bool)
    outside_canvas[4:10, 5:13] = False
    assert np.all(result[outside_canvas] == (200, 150, 100, 255))

    # Inside export_rect but outside mask unchanged
    sub_res = result[4:10, 5:13]
    assert np.all(sub_res[mask == 0] == (200, 150, 100, 255))

    # Inside mask replaced verbatim (straight RGBA copy, no Porter-Duff blend)
    assert tuple(sub_res[2, 3]) == (40, 50, 60, 128)
    assert tuple(sub_res[1, 2]) == (10, 20, 30, 0)


def test_composite_all_z_order_and_unedited_overlap_preservation() -> None:
    """Verify ascending (z, id) order and that unedited segments do not overwrite edits."""
    base = make_unique_canvas(80, 60)

    r1 = RectI(10, 10, 30, 30)
    r2 = RectI(20, 20, 30, 30)  # overlaps r1 on [20:40, 20:40]
    r3 = RectI(15, 15, 25, 25)  # higher z, but UNEDITED (exported only, content.current is None)
    r4 = RectI(25, 25, 20, 20)  # same z as r2 (z=2), higher id ("s0004" > "s0002")

    p1 = np.full((30, 30, 4), (255, 0, 0, 255), dtype=np.uint8)
    p2 = np.full((30, 30, 4), (0, 255, 0, 255), dtype=np.uint8)
    p3_orig = extract_patch(base, r3)
    p4 = np.full((20, 20, 4), (0, 0, 255, 255), dtype=np.uint8)

    s1 = SegmentRecord(
        id="s0001",
        name="one",
        kind=SegmentKind.RECT,
        state=SegmentState.REPLACED,
        z=1,
        bbox=r1,
        export_rect=r1,
        content=SegmentContent(
            original=ContentRef(path="pieces/s0001.png", raster_sha256="a" * 64),
            current=ContentRef(path="blobs/p1.png", raster_sha256=raster_sha256(p1)),
        ),
    )
    s2 = SegmentRecord(
        id="s0002",
        name="two",
        kind=SegmentKind.RECT,
        state=SegmentState.REPLACED,
        z=2,
        bbox=r2,
        export_rect=r2,
        content=SegmentContent(
            original=ContentRef(path="pieces/s0002.png", raster_sha256="b" * 64),
            current=ContentRef(path="blobs/p2.png", raster_sha256=raster_sha256(p2)),
        ),
    )
    s3_unedited = SegmentRecord(
        id="s0003",
        name="unedited_top",
        kind=SegmentKind.RECT,
        state=SegmentState.EXPORTED,
        z=99,
        bbox=r3,
        export_rect=r3,
        content=SegmentContent(
            original=ContentRef(path="pieces/s0003.png", raster_sha256=raster_sha256(p3_orig)),
            current=None,
        ),
    )
    s4 = SegmentRecord(
        id="s0004",
        name="tie_break_id",
        kind=SegmentKind.RECT,
        state=SegmentState.REPLACED,
        z=2,
        bbox=r4,
        export_rect=r4,
        content=SegmentContent(
            original=ContentRef(path="pieces/s0004.png", raster_sha256="d" * 64),
            current=ContentRef(path="blobs/p4.png", raster_sha256=raster_sha256(p4)),
        ),
    )

    # Pass segments in deliberately shuffled list order, and include s0003 in patches dict
    out = composite_all(
        base,
        segments=[s4, s3_unedited, s2, s1],
        patches={"s0001": p1, "s0002": p2, "s0003": p3_orig, "s0004": p4},
        masks={},
    )

    # Region only in s1 (12, 12) -> red (not overwritten by unedited s3 at (15..40, 15..40) either!)
    assert tuple(out[12, 12]) == (255, 0, 0, 255)
    assert tuple(out[17, 17]) == (255, 0, 0, 255)  # inside r3_unedited overlap with r1!
    # Region in s1 & s2 but outside s4 (22, 22) -> green (z=2 beats z=1, not clobbered by s3 z=99)
    assert tuple(out[22, 22]) == (0, 255, 0, 255)
    # Region in s2 & s4 (30, 30) -> blue ((z=2, "s0004") beats (z=2, "s0002"))
    assert tuple(out[30, 30]) == (0, 0, 255, 255)
    # Outside all edited segments (5, 5) -> strictly equal to base
    assert rasters_equal(out[:10, :10], base[:10, :10], "strict")
