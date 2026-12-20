"""Unit tests for Phase 3 PRNG, partition generators, feather, and context margin."""

from __future__ import annotations

import numpy as np
import pytest

from comix_imgedit.contracts import ComixError, ErrorCode, RectI
from comix_imgedit.core import (
    SplitMix64,
    composite_patch,
    compute_context_export_rect,
    compute_feather_alpha,
    extract_patch,
    generate_bsp_rects,
    generate_grid_rows_cols,
    generate_grid_tiles,
    generate_jigsaw_grid,
    ownership_sha256,
    rasters_equal,
    reconstruct_canvas,
)


def _unique_rgba(w: int, h: int) -> np.ndarray:
    xs = np.arange(w, dtype=np.uint16)[None, :]
    ys = np.arange(h, dtype=np.uint16)[:, None]
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., 0] = (xs & 0xFF).astype(np.uint8)
    out[..., 1] = (ys & 0xFF).astype(np.uint8)
    out[..., 2] = (((xs >> 8) * 37 + (ys >> 8) * 73 + (xs ^ ys)) & 0xFF).astype(np.uint8)
    alpha_lut = np.array([0, 1, 127, 254, 255], dtype=np.uint8)
    out[..., 3] = alpha_lut[(xs + ys * 3) % 5]
    return np.ascontiguousarray(out)


def test_splitmix64_determinism_and_bounds() -> None:
    a = SplitMix64(123456)
    b = SplitMix64(123456)
    assert [a.next_u64() for _ in range(10)] == [b.next_u64() for _ in range(10)]
    c = SplitMix64(123457)
    assert a.next_u64() != c.next_u64()

    for _ in range(200):
        f = a.next_float()
        assert 0.0 <= f < 1.0
        v = a.randint(7, 13)
        assert 7 <= v <= 13

    with pytest.raises(ValueError):
        a.randint(10, 5)


def test_grid_rows_cols_a4_remainder() -> None:
    own, id_table, segs, masks, spec = generate_grid_rows_cols(1000, 1000, 3, 3)
    assert len(segs) == 9
    assert np.all(own > 0)
    assert spec.type == "grid_rows_cols"
    ordered = sorted(segs, key=lambda s: (s.bbox.y, s.bbox.x))
    assert [s.bbox.w for s in ordered[:3]] == [334, 333, 333]
    assert [ordered[i * 3].bbox.h for i in range(3)] == [334, 333, 333]
    assert sum(s.mask.area_px for s in segs) == 1_000_000
    assert len(id_table) == 9 and len(masks) == 9


def test_grid_tiles_a5_partial_and_merge() -> None:
    own_p, _, segs_p, _, _ = generate_grid_tiles(1000, 1000, 300, 300, merge_remainder=False)
    assert np.all(own_p > 0)
    assert len(segs_p) == 16
    row0 = sorted([s for s in segs_p if s.bbox.y == 0], key=lambda s: s.bbox.x)
    assert [s.bbox.w for s in row0] == [300, 300, 300, 100]

    own_m, _, segs_m, _, _ = generate_grid_tiles(1000, 1000, 300, 300, merge_remainder=True)
    assert np.all(own_m > 0)
    assert len(segs_m) == 9
    row0_m = sorted([s for s in segs_m if s.bbox.y == 0], key=lambda s: s.bbox.x)
    assert [s.bbox.w for s in row0_m] == [300, 300, 400]


def test_bsp_rects_seed_and_roi() -> None:
    roi = RectI(40, 20, 400, 300)
    r1 = generate_bsp_rects(512, 512, 10, 42, min_size=40, max_size=220, roi=roi)
    r2 = generate_bsp_rects(512, 512, 10, 42, min_size=40, max_size=220, roi=roi)
    r3 = generate_bsp_rects(512, 512, 10, 99, min_size=40, max_size=220, roi=roi)

    assert ownership_sha256(r1[0]) == ownership_sha256(r2[0])
    assert ownership_sha256(r1[0]) != ownership_sha256(r3[0])

    own = r1[0]
    assert np.all(own[roi.y : roi.y2, roi.x : roi.x2] > 0)
    outside = np.ones((512, 512), dtype=bool)
    outside[roi.y : roi.y2, roi.x : roi.x2] = False
    assert np.all(own[outside] == 0)

    for seg in r1[2]:
        assert seg.bbox.w >= 40 and seg.bbox.h >= 40
        assert seg.bbox.x >= roi.x and seg.bbox.x2 <= roi.x2
        assert seg.bbox.y >= roi.y and seg.bbox.y2 <= roi.y2


def test_jigsaw_grid_strict_rebuild_and_complementarity() -> None:
    base = _unique_rgba(512, 512)
    own, id_table, segs, masks, spec = generate_jigsaw_grid(512, 512, 4, 4, seed=777)
    assert spec.algorithm_version == "jigsaw_v1"
    assert len(segs) == 16
    assert np.all(own > 0)

    mask_sum = np.zeros((512, 512), dtype=np.int32)
    patches: dict[str, np.ndarray] = {}
    for seg in segs:
        m = masks[seg.id]
        mask_sum[seg.bbox.y : seg.bbox.y2, seg.bbox.x : seg.bbox.x2] += (m > 0).astype(np.int32)
        patches[seg.id] = extract_patch(base, seg.export_rect, mask=m, bbox=seg.bbox)
    assert np.all(mask_sum == 1)

    rebuilt, report = reconstruct_canvas(512, 512, segs, patches, masks)
    assert report.is_complete
    assert rasters_equal(rebuilt, base, mode="strict")


def test_feather_alpha_and_premultiplied_blend() -> None:
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[5:35, 5:35] = 255
    alpha = compute_feather_alpha(mask, radius_px=5)
    assert np.all(alpha[mask == 0] == 0)
    assert np.all(alpha[12:28, 12:28] == 255)
    assert np.any((alpha > 0) & (alpha < 255))

    base = np.full((40, 40, 4), [20, 40, 60, 255], dtype=np.uint8)
    patch = np.full((40, 40, 4), [220, 140, 40, 255], dtype=np.uint8)

    # Feather OFF -> exact copy inside mask
    hard = composite_patch(base, patch, RectI(0, 0, 40, 40), mask=mask, feather_enabled=False)
    assert np.array_equal(hard[mask == 0], base[mask == 0])
    assert np.array_equal(hard[mask > 0], patch[mask > 0])

    # Feather ON -> short-circuit m==0 and m==255; premultiplied float32 in between
    soft = composite_patch(
        base, patch, RectI(0, 0, 40, 40), mask=mask, feather_enabled=True, feather_radius_px=5
    )
    assert np.array_equal(soft[alpha == 0], base[alpha == 0])
    assert np.array_equal(soft[alpha == 255], patch[alpha == 255])

    mid = (alpha > 0) & (alpha < 255)
    m_f = alpha[mid].astype(np.float32) / 255.0
    expected_r = np.clip(np.floor(220.0 * m_f + 20.0 * (1.0 - m_f) + 0.5), 0, 255).astype(np.uint8)
    assert np.array_equal(soft[mid, 0], expected_r)


def test_context_margin_export_and_inner_composite() -> None:
    base = _unique_rgba(64, 64)
    bbox = RectI(10, 10, 16, 16)
    er = compute_context_export_rect(bbox, margin_px=6, canvas_w=64, canvas_h=64)
    assert er == RectI(4, 4, 28, 28)

    # Clamped near canvas border
    er_clamp = compute_context_export_rect(
        RectI(2, 2, 10, 10), margin_px=8, canvas_w=64, canvas_h=64
    )
    assert er_clamp == RectI(0, 0, 20, 20)

    with pytest.raises(ComixError) as exc:
        compute_context_export_rect(bbox, margin_px=-1, canvas_w=64, canvas_h=64)
    assert exc.value.code is ErrorCode.E_INVALID_GEOMETRY

    mask = np.full((16, 16), 255, dtype=np.uint8)
    exported = extract_patch(base, er, mask=mask, bbox=bbox)
    # Outer margin pixel keeps source pixels
    assert np.array_equal(exported[0, 0], base[4, 4])

    # Modify outer margin in exported patch; composite MUST ignore it and only copy inner mask
    edited = exported.copy()
    edited[0, 0] = np.array([255, 0, 255, 255], dtype=np.uint8)
    edited[6, 6] = np.array([0, 255, 0, 255], dtype=np.uint8)  # maps to (10, 10)
    out = composite_patch(base, edited, er, mask=mask, bbox=bbox)
    assert np.array_equal(out[4, 4], base[4, 4])
    assert np.array_equal(out[10, 10], np.array([0, 255, 0, 255], dtype=np.uint8))
