"""Hypothesis property-based tests for pixel-exact round-trip invariants."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from comix_imgedit.contracts import RectI
from comix_imgedit.core import (
    composite_patch,
    extract_patch,
    raster_sha256,
    rasters_equal,
)


def _make_unique_canvas(w: int, h: int) -> np.ndarray:
    xs = np.arange(w, dtype=np.uint32)[None, :]
    ys = np.arange(h, dtype=np.uint32)[:, None]
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[..., 0] = (xs + 1) & 0xFF
    arr[..., 1] = (ys + 1) & 0xFF
    arr[..., 2] = (((xs >> 8) * 37 + (ys >> 8) * 73 + (xs ^ ys)) | 1) & 0xFF
    alphas = np.array([0, 1, 127, 254, 255], dtype=np.uint8)
    arr[..., 3] = alphas[(xs * 7 + ys * 13) % 5]
    return arr


_CANVAS = _make_unique_canvas(256, 192)
_CANVAS_SHA = raster_sha256(_CANVAS)


@st.composite
def valid_rects_with_margin(
    draw: st.DrawFn,
    canvas_w: int = 256,
    canvas_h: int = 192,
) -> tuple[RectI, RectI, np.ndarray | None]:
    x = draw(st.integers(min_value=0, max_value=canvas_w - 1))
    y = draw(st.integers(min_value=0, max_value=canvas_h - 1))
    w = draw(st.integers(min_value=1, max_value=canvas_w - x))
    h = draw(st.integers(min_value=1, max_value=canvas_h - y))
    bbox = RectI(x=x, y=y, w=w, h=h)

    margin = draw(st.integers(min_value=0, max_value=8))
    ex0 = max(0, x - margin)
    ey0 = max(0, y - margin)
    ex1 = min(canvas_w, x + w + margin)
    ey1 = min(canvas_h, y + h + margin)
    export_rect = RectI(x=ex0, y=ey0, w=ex1 - ex0, h=ey1 - ey0)

    use_mask = draw(st.booleans())
    if not use_mask:
        return bbox, export_rect, None

    seed = draw(st.integers(min_value=0, max_value=2**31 - 1))
    rng = np.random.default_rng(seed)
    mask = (rng.integers(0, 2, size=(h, w), dtype=np.uint8) * 255).astype(np.uint8)
    return bbox, export_rect, mask


@settings(max_examples=250, deadline=None)
@given(spec=valid_rects_with_margin())
def test_noop_extract_composite_round_trip_strict_identity(
    spec: tuple[RectI, RectI, np.ndarray | None],
) -> None:
    """For >= 200 random rects (with/without mask & margin), no-op round trip is bit-exact."""
    bbox, export_rect, mask = spec
    patch = extract_patch(_CANVAS, export_rect, mask=mask, bbox=bbox)
    assert patch.shape == (export_rect.h, export_rect.w, 4)

    out = composite_patch(_CANVAS, patch, export_rect, mask=mask, bbox=bbox)
    assert rasters_equal(_CANVAS, out, "strict")
    assert raster_sha256(out) == _CANVAS_SHA
