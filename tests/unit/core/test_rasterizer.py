"""Unit and property tests for deterministic vector flattening and top-left nonzero rasterizer."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from comix_imgedit.contracts import ComixError, ErrorCode, RectI
from comix_imgedit.core import (
    flatten_cubic_bezier,
    flatten_path_commands,
    rasterize_ellipse,
    rasterize_path,
    rasterize_polygon,
    tight_bbox_from_mask,
)
from comix_imgedit.core import rasterizer as rasterizer_mod


def test_rasterizer_never_imports_pil_imagedraw() -> None:
    """Authoritative masks must never use PIL.ImageDraw.polygon (D3)."""
    src = Path(rasterizer_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("PIL"), f"Forbidden PIL import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("PIL"), f"Forbidden PIL import: {node.module}"


def test_flatten_cubic_bezier_collinear_and_max_depth() -> None:
    pts_line = flatten_cubic_bezier((0.0, 0.0), (10.0, 10.0), (20.0, 20.0), (30.0, 30.0))
    assert pts_line == [(0.0, 0.0), (30.0, 30.0)]

    pts_d0 = flatten_cubic_bezier(
        (0.0, 0.0),
        (0.0, 100.0),
        (100.0, 100.0),
        (100.0, 0.0),
        flatness_tol=0.1,
        max_depth=0,
    )
    assert pts_d0 == [(0.0, 0.0), (100.0, 0.0)]

    pts_curved = flatten_cubic_bezier(
        (0.0, 0.0),
        (0.0, 100.0),
        (100.0, 100.0),
        (100.0, 0.0),
        flatness_tol=0.1,
        max_depth=12,
    )
    assert len(pts_curved) > 16
    assert pts_curved[0] == (0.0, 0.0)
    assert pts_curved[-1] == (100.0, 0.0)


@settings(max_examples=100, deadline=None)
@given(
    coords=st.lists(
        st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        min_size=8,
        max_size=8,
    )
)
def test_flatten_cubic_bezier_exact_reverse_symmetry(coords: list[float]) -> None:
    """Reversing control points yields the exact bit-identical reversed polyline."""
    p0 = (coords[0], coords[1])
    p1 = (coords[2], coords[3])
    p2 = (coords[4], coords[5])
    p3 = (coords[6], coords[7])

    fwd = flatten_cubic_bezier(p0, p1, p2, p3, flatness_tol=0.1, max_depth=12)
    rev = flatten_cubic_bezier(p3, p2, p1, p0, flatness_tol=0.1, max_depth=12)
    assert rev == list(reversed(fwd))


@pytest.mark.parametrize(
    ("kwargs", "pts"),
    [
        ({"flatness_tol": 0.0}, ((0, 0), (1, 1), (2, 2), (3, 3))),
        ({"flatness_tol": -1.0}, ((0, 0), (1, 1), (2, 2), (3, 3))),
        ({"max_depth": -1}, ((0, 0), (1, 1), (2, 2), (3, 3))),
        ({}, ((float("nan"), 0), (1, 1), (2, 2), (3, 3))),
        ({}, ((0, 0), (float("inf"), 1), (2, 2), (3, 3))),
    ],
)
def test_flatten_cubic_bezier_invalid_inputs(
    kwargs: dict[str, float | int],
    pts: tuple[tuple[float, float], ...],
) -> None:
    with pytest.raises(ComixError) as exc_info:
        flatten_cubic_bezier(*pts, **kwargs)  # type: ignore[arg-type]
    assert exc_info.value.code is ErrorCode.E_INVALID_GEOMETRY


def test_flatten_path_commands_multiple_subpaths_and_errors() -> None:
    cmds = [
        ["M", 10.0, 10.0],
        ["L", 50.0, 10.0],
        ["C", 60.0, 20.0, 60.0, 40.0, 50.0, 50.0],
        ["L", 10.0, 50.0],
        ["Z"],
        ["M", 20.0, 20.0],
        ["L", 20.0, 40.0],
        ["L", 40.0, 40.0],
        ["L", 40.0, 20.0],
        ["Z"],
    ]
    subpaths = flatten_path_commands(cmds)
    assert len(subpaths) == 2
    assert len(subpaths[0]) > 4
    assert len(subpaths[1]) == 4

    for bad_cmds in (
        [],
        [["L", 10.0, 10.0]],
        [["C", 1, 2, 3, 4, 5, 6]],
        [["Z"]],
        [["M", 0, 0], ["Q", 5, 5, 10, 10]],
        [["M", 0]],
        [["M", 0, 0], ["Z", 1]],
    ):
        with pytest.raises(ComixError) as exc_info:
            flatten_path_commands(bad_cmds)
        assert exc_info.value.code is ErrorCode.E_INVALID_GEOMETRY


def test_rasterize_polygon_integer_rect_and_topleft_boundary_tie_rule() -> None:
    # Integer rectangle [2, 7) x [3, 9) -> exact slice [3:9, 2:7]
    rect_poly = [(2.0, 3.0), (7.0, 3.0), (7.0, 9.0), (2.0, 9.0)]
    mask = rasterize_polygon([rect_poly], 12, 12)
    expected = np.zeros((12, 12), dtype=np.uint8)
    expected[3:9, 2:7] = 255
    assert np.array_equal(mask, expected)

    # Half-integer rectangle passing directly through pixel centers (2.5..5.5, 1.5..4.5):
    # Top-left rule includes left x=2 (cx=2.5) and top y=1 (cy=1.5),
    # and excludes right x=5 (cx=5.5) and bottom y=4 (cy=4.5) -> [1:4, 2:5].
    half_rect = [(2.5, 1.5), (5.5, 1.5), (5.5, 4.5), (2.5, 4.5)]
    mask_half = rasterize_polygon(half_rect, 8, 8)
    expected_half = np.zeros((8, 8), dtype=np.uint8)
    expected_half[1:4, 2:5] = 255
    assert np.array_equal(mask_half, expected_half)


def test_rasterize_polygon_nonzero_winding_vs_evenodd_and_holes() -> None:
    # Two concentric squares with SAME clockwise winding -> nonzero winding fills interior (255)
    outer_cw = [(2.0, 2.0), (14.0, 2.0), (14.0, 14.0), (2.0, 14.0)]
    inner_cw = [(5.0, 5.0), (11.0, 5.0), (11.0, 11.0), (5.0, 11.0)]
    same_winding = rasterize_polygon([outer_cw, inner_cw], 16, 16)
    assert np.all(same_winding[5:11, 5:11] == 255)

    # Opposite winding inner hole (CCW) -> winding cancels to 0 inside [5:11, 5:11]
    inner_ccw = list(reversed(inner_cw))
    donut = rasterize_polygon([outer_cw, inner_ccw], 16, 16)
    assert np.all(donut[5:11, 5:11] == 0)
    assert int(np.count_nonzero(donut > 0)) == (12 * 12) - (6 * 6)


def test_rasterize_polygon_rejects_fewer_than_three_distinct_vertices() -> None:
    for invalid_subpaths in (
        [],
        [[(0.0, 0.0), (5.0, 5.0)]],
        [[(0.0, 0.0), (5.0, 5.0), (0.0, 0.0)]],
        [[(1.0, 1.0), (1.0, 1.0), (4.0, 4.0)]],
    ):
        with pytest.raises(ComixError) as exc_info:
            rasterize_polygon(invalid_subpaths, 16, 16)
        assert exc_info.value.code is ErrorCode.E_INVALID_GEOMETRY


@settings(max_examples=60, deadline=None)
@given(
    c1x=st.floats(min_value=4.0, max_value=60.0, allow_nan=False, allow_infinity=False),
    c1y=st.floats(min_value=4.0, max_value=60.0, allow_nan=False, allow_infinity=False),
    c2x=st.floats(min_value=4.0, max_value=60.0, allow_nan=False, allow_infinity=False),
    c2y=st.floats(min_value=4.0, max_value=60.0, allow_nan=False, allow_infinity=False),
)
def test_adjacent_curved_bezier_paths_strictly_complementary(
    c1x: float,
    c1y: float,
    c2x: float,
    c2y: float,
) -> None:
    """Two regions sharing a reversed cubic Bézier seam across 64x64 have zero gaps/overlaps."""
    w, h = 64, 64
    left_cmds = [
        ["M", 0.0, 0.0],
        ["L", 32.0, 0.0],
        ["C", c1x, c1y, c2x, c2y, 32.0, float(h)],
        ["L", 0.0, float(h)],
        ["Z"],
    ]
    right_cmds = [
        ["M", 32.0, 0.0],
        ["L", float(w), 0.0],
        ["L", float(w), float(h)],
        ["L", 32.0, float(h)],
        ["C", c2x, c2y, c1x, c1y, 32.0, 0.0],
        ["Z"],
    ]

    mask_left = rasterize_path(left_cmds, w, h)
    mask_right = rasterize_path(right_cmds, w, h)

    assert np.all((mask_left & mask_right) == 0)
    assert np.all((mask_left | mask_right) == 255)
    unit_sum = (mask_left > 0).astype(np.int32) + (mask_right > 0).astype(np.int32)
    assert np.all(unit_sum == 1)


def test_rasterize_ellipse_topleft_tie_rule_and_validation() -> None:
    # Circle centered at pixel center (5.5, 5.5) with radius 5.0:
    # Exact boundary hits (val == 1.0):
    # - Cardinal: (0.5, 5.5) [px < cx -> IN], (10.5, 5.5) [px > cx -> OUT],
    #             (5.5, 0.5) [px == cx, py < cy -> IN], (5.5, 10.5) [px == cx, py > cy -> OUT]
    # - 3-4-5 Pythagorean: (2.5, 1.5) [px < cx -> IN], (8.5, 9.5) [px > cx -> OUT]
    mask = rasterize_ellipse(5.5, 5.5, 5.0, 5.0, 12, 12)
    assert mask.shape == (12, 12)
    assert mask.dtype == np.uint8
    assert mask[5, 5] == 255  # center
    assert mask[5, 0] == 255  # left cardinal tie -> IN
    assert mask[5, 10] == 0  # right cardinal tie -> OUT
    assert mask[0, 5] == 255  # top cardinal tie -> IN
    assert mask[10, 5] == 0  # bottom cardinal tie -> OUT
    assert mask[1, 2] == 255  # (2.5, 1.5) 3-4-5 tie with px < cx -> IN
    assert mask[9, 8] == 0  # (8.5, 9.5) 3-4-5 tie with px > cx -> OUT

    for rx, ry in ((0.0, 5.0), (-2.0, 5.0), (5.0, 0.0), (5.0, -1.0)):
        with pytest.raises(ComixError) as exc_info:
            rasterize_ellipse(5.0, 5.0, rx, ry, 16, 16)
        assert exc_info.value.code is ErrorCode.E_INVALID_GEOMETRY


def test_tight_bbox_from_mask_crops_and_rejects_empty() -> None:
    full = np.zeros((20, 30), dtype=np.uint8)
    full[4:11, 7:19] = 255
    full[4, 7] = 0  # corner 0 still inside tight bbox if other pixels on row 4 / col 7 are 255

    bbox, cropped = tight_bbox_from_mask(full)
    assert bbox == RectI(x=7, y=4, w=12, h=7)
    assert cropped.shape == (7, 12)
    assert cropped.dtype == np.uint8
    assert cropped.flags["C_CONTIGUOUS"]
    assert np.array_equal(cropped, full[4:11, 7:19])

    empty = np.zeros((16, 16), dtype=np.uint8)
    with pytest.raises(ComixError) as exc_info:
        tight_bbox_from_mask(empty)
    assert exc_info.value.code is ErrorCode.E_INVALID_GEOMETRY
