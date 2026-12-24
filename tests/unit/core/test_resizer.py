"""Unit tests for pure-Python RGBA8 Segment Resizer core."""

from __future__ import annotations

import numpy as np
import pytest

from comix_imgedit.contracts import ComixError, ErrorCode
from comix_imgedit.core.resizer import (
    CropAnchor,
    ResamplingMethod,
    ResizeFitMode,
    resize_rgba8,
)


def _make_quadrant_image(w: int = 80, h: int = 40) -> np.ndarray:
    """2:1 landscape image with colored quadrants for verifying fit/fill/stretch/anchors."""
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[: h // 2, : w // 2] = [240, 40, 40, 255]      # top-left: red
    arr[: h // 2, w // 2 :] = [40, 220, 40, 255]      # top-right: green
    arr[h // 2 :, : w // 2] = [40, 80, 240, 255]      # bottom-left: blue
    arr[h // 2 :, w // 2 :] = [240, 210, 40, 255]     # bottom-right: yellow
    return arr


def test_exact_identity_short_circuit_preserves_every_byte() -> None:
    src = _make_quadrant_image(64, 48)
    src[0, 0] = [12, 34, 56, 0]  # nonzero RGB under alpha 0
    for mode in ResizeFitMode:
        for method in ResamplingMethod:
            res = resize_rgba8(src, 64, 48, fit_mode=mode, resampling=method)
            assert res.raster.shape == (48, 64, 4)
            assert np.array_equal(res.raster, src)


def test_fit_mode_letterboxes_with_transparent_or_custom_padding() -> None:
    src = _make_quadrant_image(80, 40)  # 2:1
    res = resize_rgba8(
        src, 40, 40, fit_mode=ResizeFitMode.FIT, resampling=ResamplingMethod.NEAREST
    )
    assert res.raster.shape == (40, 40, 4)
    assert (res.scaled_width, res.scaled_height) == (40, 20)
    assert (res.offset_x, res.offset_y) == (0, 10)
    # Top and bottom 10-px margins are pure transparent (0,0,0,0)
    assert np.all(res.raster[:10, :] == 0)
    assert np.all(res.raster[30:, :] == 0)
    # Center band is opaque content
    assert np.all(res.raster[10:30, :, 3] == 255)

    # Top anchor places content at y=0
    res_top = resize_rgba8(
        src,
        40,
        40,
        fit_mode=ResizeFitMode.FIT,
        anchor=CropAnchor.TOP,
        pad_rgba=(255, 255, 255, 255),
    )
    assert res_top.offset_y == 0
    assert np.all(res_top.raster[20:, :] == np.array([255, 255, 255, 255], dtype=np.uint8))


def test_fill_crop_mode_and_anchors() -> None:
    src = _make_quadrant_image(80, 40)  # 2:1 -> fill into 40x40 scales to 80x40 and crops x
    res_left = resize_rgba8(
        src, 40, 40, fit_mode=ResizeFitMode.FILL, resampling=ResamplingMethod.NEAREST,
        anchor=CropAnchor.LEFT,
    )
    # Left crop shows strictly red (top) & blue (bottom)
    assert np.array_equal(res_left.raster[5, 5], [240, 40, 40, 255])
    assert np.array_equal(res_left.raster[35, 5], [40, 80, 240, 255])

    res_right = resize_rgba8(
        src, 40, 40, fit_mode=ResizeFitMode.FILL, resampling=ResamplingMethod.NEAREST,
        anchor=CropAnchor.RIGHT,
    )
    # Right crop shows strictly green (top) & yellow (bottom)
    assert np.array_equal(res_right.raster[5, 35], [40, 220, 40, 255])
    assert np.array_equal(res_right.raster[35, 35], [240, 210, 40, 255])


def test_stretch_and_all_resampling_filters() -> None:
    src = _make_quadrant_image(80, 40)
    for method in ResamplingMethod:
        res = resize_rgba8(src, 33, 57, fit_mode=ResizeFitMode.STRETCH, resampling=method)
        assert res.raster.shape == (57, 33, 4)
        assert res.raster.dtype == np.uint8
        # Fully opaque source stays strictly opaque (no cubic/Lanczos alpha ringing)
        assert np.all(res.raster[..., 3] == 255)


def test_transparent_resampling_avoids_dark_halo_fringing() -> None:
    # Bright white disk on transparent (0,0,0,0) background
    src = np.zeros((64, 64, 4), dtype=np.uint8)
    src[16:48, 16:48] = [255, 255, 255, 255]
    res = resize_rgba8(
        src, 32, 32, fit_mode=ResizeFitMode.STRETCH, resampling=ResamplingMethod.LANCZOS
    )
    semi = (res.raster[..., 3] > 20) & (res.raster[..., 3] < 240)
    if np.any(semi):
        # Premultiplied resampling keeps bright edge RGB near white (>= 240), not darkened!
        assert int(res.raster[semi, 0].min()) >= 240


def test_invalid_target_dimensions_raise_error() -> None:
    src = _make_quadrant_image(32, 32)
    with pytest.raises(ComixError) as exc:
        resize_rgba8(src, 0, 32)
    assert exc.value.code is ErrorCode.E_INVALID_GEOMETRY
    with pytest.raises(ComixError) as exc2:
        resize_rgba8(src, 32, -5)
    assert exc2.value.code is ErrorCode.E_INVALID_GEOMETRY


def test_scan_and_match_folder_images_by_id_name_and_guards(tmp_path) -> None:
    from comix_imgedit.contracts import RectI, SegmentKind, SegmentRecord, SegmentState
    from comix_imgedit.core.resizer import scan_and_match_folder_images

    segs = [
        SegmentRecord(
            id="s0001",
            name="Tile 1",
            kind=SegmentKind.RECT,
            state=SegmentState.DRAFT,
            z=1,
            bbox=RectI(0, 0, 50, 50),
            export_rect=RectI(0, 0, 50, 50),
        ),
        SegmentRecord(
            id="s0002",
            name="Left Cheek",
            kind=SegmentKind.RECT,
            state=SegmentState.DRAFT,
            z=2,
            bbox=RectI(50, 0, 50, 50),
            export_rect=RectI(50, 0, 50, 50),
        ),
        SegmentRecord(
            id="s0003",
            name="Top Right Panel",
            kind=SegmentKind.RECT,
            state=SegmentState.DRAFT,
            z=3,
            bbox=RectI(0, 50, 50, 50),
            export_rect=RectI(0, 50, 50, 50),
        ),
        SegmentRecord(
            id="s0004",
            name="Colliding Tile",
            kind=SegmentKind.RECT,
            state=SegmentState.DRAFT,
            z=4,
            bbox=RectI(50, 50, 50, 50),
            export_rect=RectI(50, 50, 50, 50),
        ),
    ]

    for fname in (
        "s0001.png",
        "s0001.mask.png",
        "Left Cheek.png",
        "top_right_panel.jpg",
        "s0004.png",
        "upscaled_S0004.webp",
        "unrelated_bg.png",
        "notes.txt",
    ):
        (tmp_path / fname).write_bytes(b"stub")

    matches = scan_and_match_folder_images(tmp_path, segs)
    by_name = {m.filename: m for m in matches}

    assert "notes.txt" not in by_name
    assert "s0001.mask.png" not in by_name
    assert len(matches) == 6

    assert by_name["s0001.png"].matched_segment_id == "s0001"
    assert by_name["s0001.png"].match_reason == "id"

    assert by_name["Left Cheek.png"].matched_segment_id == "s0002"
    assert by_name["Left Cheek.png"].match_reason == "name"

    assert by_name["top_right_panel.jpg"].matched_segment_id == "s0003"
    assert by_name["top_right_panel.jpg"].match_reason == "name"

    # Duplicate matches for s0004 are flagged and never silently resolved
    assert by_name["s0004.png"].matched_segment_id is None
    assert by_name["s0004.png"].match_reason == "duplicate"
    assert by_name["upscaled_S0004.webp"].matched_segment_id is None
    assert by_name["upscaled_S0004.webp"].match_reason == "duplicate"

    assert by_name["unrelated_bg.png"].matched_segment_id is None
    assert by_name["unrelated_bg.png"].match_reason is None
