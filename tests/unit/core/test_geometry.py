"""Unit tests for comix_imgedit.core.geometry."""

from __future__ import annotations

import pytest

from comix_imgedit.contracts import (
    ComixError,
    ErrorCode,
    RectI,
    SegmentKind,
    SegmentRecord,
    SegmentState,
)
from comix_imgedit.core.geometry import (
    clamp_rect,
    rect_edge_snap_targets,
    snap_drag_rect,
    snap_point_floor,
    validate_rect,
)


def _make_seg(seg_id: str, rect: RectI, z: int = 1) -> SegmentRecord:
    return SegmentRecord(
        id=seg_id,
        name=seg_id,
        kind=SegmentKind.RECT,
        state=SegmentState.DRAFT,
        z=z,
        bbox=rect,
        export_rect=rect,
    )


def test_validate_rect_accepts_valid_bounds() -> None:
    assert validate_rect(RectI(0, 0, 100, 80), 100, 80) == RectI(0, 0, 100, 80)
    assert validate_rect(RectI(99, 79, 1, 1), 100, 80) == RectI(99, 79, 1, 1)
    assert validate_rect(RectI(10, 20, 37, 19), 100, 80) == RectI(10, 20, 37, 19)


@pytest.mark.parametrize(
    ("rect", "cw", "ch"),
    [
        (RectI(0, 0, 0, 10), 100, 80),
        (RectI(0, 0, 10, 0), 100, 80),
        (RectI(5, 5, -1, 10), 100, 80),
        (RectI(5, 5, 10, -4), 100, 80),
        (RectI(-1, 0, 10, 10), 100, 80),
        (RectI(0, -1, 10, 10), 100, 80),
        (RectI(91, 0, 10, 10), 100, 80),
        (RectI(0, 71, 10, 10), 100, 80),
        (RectI(100, 0, 1, 1), 100, 80),
        (RectI(0, 80, 1, 1), 100, 80),
        (RectI(0, 0, 10, 10), 0, 80),
        (RectI(0, 0, 10, 10), 100, -5),
    ],
)
def test_validate_rect_rejects_invalid(rect: RectI, cw: int, ch: int) -> None:
    with pytest.raises(ComixError) as exc_info:
        validate_rect(rect, cw, ch)
    assert exc_info.value.code is ErrorCode.E_INVALID_GEOMETRY


def test_clamp_rect_clamps_partially_outside() -> None:
    assert clamp_rect(RectI(-10, -5, 30, 25), 100, 80) == RectI(0, 0, 20, 20)
    assert clamp_rect(RectI(85, 65, 30, 40), 100, 80) == RectI(85, 65, 15, 15)
    assert clamp_rect(RectI(-50, -50, 200, 200), 100, 80) == RectI(0, 0, 100, 80)


@pytest.mark.parametrize(
    "rect",
    [
        RectI(100, 10, 20, 20),
        RectI(10, 80, 20, 20),
        RectI(-20, 10, 20, 20),
        RectI(10, -20, 20, 20),
        RectI(10, 10, 0, 10),
        RectI(10, 10, 10, -3),
    ],
)
def test_clamp_rect_rejects_zero_or_negative_result(rect: RectI) -> None:
    with pytest.raises(ComixError) as exc_info:
        clamp_rect(rect, 100, 80)
    assert exc_info.value.code is ErrorCode.E_INVALID_GEOMETRY


def test_snap_point_floor() -> None:
    assert snap_point_floor(12.0, 34.0) == (12, 34)
    assert snap_point_floor(12.999, 0.001) == (12, 0)
    assert snap_point_floor(-0.1, -1.0) == (-1, -1)

    with pytest.raises(ComixError) as exc_info:
        snap_point_floor(float("nan"), 1.0)
    assert exc_info.value.code is ErrorCode.E_INVALID_GEOMETRY

    with pytest.raises(ComixError) as exc_info2:
        snap_point_floor(1.0, float("inf"))
    assert exc_info2.value.code is ErrorCode.E_INVALID_GEOMETRY


def test_snap_drag_rect_rounding_directions_and_clamping() -> None:
    # Forward drag
    assert snap_drag_rect(10.2, 20.4, 42.1, 39.3, 100, 80) == RectI(10, 20, 32, 19)
    # Reverse drag (right-to-left and bottom-to-top)
    assert snap_drag_rect(42.1, 39.3, 10.2, 20.4, 100, 80) == RectI(10, 20, 32, 19)
    # Clamping beyond canvas borders
    assert snap_drag_rect(-15.7, -3.2, 120.4, 95.8, 100, 80) == RectI(0, 0, 100, 80)

    # Zoom-independent canonical drag endpoints (12.5%, 100%, 3200%)
    for zoom in (0.125, 1.0, 32.0):
        sx0, sy0 = 640 * zoom, 300 * zoom
        sx1, sy1 = 672 * zoom, 332 * zoom
        r = snap_drag_rect(sx0 / zoom, sy0 / zoom, sx1 / zoom, sy1 / zoom, 1920, 1080)
        assert r == RectI(640, 300, 32, 32)

    with pytest.raises(ComixError) as exc_info:
        snap_drag_rect(0.0, 0.0, float("nan"), 10.0, 100, 80)
    assert exc_info.value.code is ErrorCode.E_INVALID_GEOMETRY


def test_rect_edge_snap_targets() -> None:
    segs = [
        _make_seg("s0001", RectI(10, 20, 30, 40)),  # x: 10, 40; y: 20, 60
        _make_seg("s0002", RectI(40, 5, 15, 25)),   # x: 40, 55; y: 5, 30
        _make_seg("s0003", RectI(0, 60, 10, 10)),   # x: 0, 10; y: 60, 70
    ]
    xs, ys = rect_edge_snap_targets(segs)
    assert xs == [0, 10, 40, 55]
    assert ys == [5, 20, 30, 60, 70]

    # Exclude s0002 (case-insensitive check)
    xs_ex, ys_ex = rect_edge_snap_targets(segs, exclude_id="S0002")
    assert xs_ex == [0, 10, 40]
    assert ys_ex == [20, 60, 70]

    assert rect_edge_snap_targets([]) == ([], [])
