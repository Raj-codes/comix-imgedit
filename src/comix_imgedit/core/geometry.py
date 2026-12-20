"""Canonical integer geometry, validation, clamping, and coordinate snapping.

Pure Python + NumPy only: must never import Qt.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from comix_imgedit.contracts import ComixError, ErrorCode, RectI, SegmentRecord


def _is_int_like(val: object) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _validate_canvas_dims(canvas_w: int, canvas_h: int) -> tuple[int, int]:
    if not (_is_int_like(canvas_w) and _is_int_like(canvas_h)):
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Canvas dimensions must be integers, got ({canvas_w!r}, {canvas_h!r}).",
        )
    w = int(canvas_w)
    h = int(canvas_h)
    if w <= 0 or h <= 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Canvas dimensions must be positive, got {w}x{h}.",
            details={"canvas_width": w, "canvas_height": h},
        )
    return w, h


def _validate_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Coordinate {name} must be numeric, got {value!r}.",
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Coordinate {name} must be finite, got {value!r}.",
        )
    return fval


def validate_rect(rect: RectI, canvas_w: int, canvas_h: int) -> RectI:
    """Validate that ``rect`` is a positive-area integer rectangle within canvas bounds."""
    cw, ch = _validate_canvas_dims(canvas_w, canvas_h)
    if not (
        _is_int_like(rect.x)
        and _is_int_like(rect.y)
        and _is_int_like(rect.w)
        and _is_int_like(rect.h)
    ):
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Rectangle fields must be integers, got ({rect.x!r}, {rect.y!r}, "
            f"{rect.w!r}, {rect.h!r}).",
        )

    x = int(rect.x)
    y = int(rect.y)
    w = int(rect.w)
    h = int(rect.h)
    normalized = RectI(x=x, y=y, w=w, h=h)
    details = {
        "rect": normalized.to_dict(),
        "canvas_width": cw,
        "canvas_height": ch,
    }

    if w <= 0 or h <= 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Rectangle must have positive width and height, got {w}x{h}.",
            details=details,
        )
    if x < 0 or y < 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Rectangle origin must be non-negative, got ({x}, {y}).",
            details=details,
        )
    if x + w > cw or y + h > ch:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Rectangle ({x}, {y}, {w}, {h}) exceeds canvas bounds {cw}x{ch}.",
            details=details,
        )
    return normalized


def clamp_rect(rect: RectI, canvas_w: int, canvas_h: int) -> RectI:
    """Clamp ``rect`` to ``[0, canvas_w) x [0, canvas_h)``; raise if clamped area is zero."""
    cw, ch = _validate_canvas_dims(canvas_w, canvas_h)
    if not (
        _is_int_like(rect.x)
        and _is_int_like(rect.y)
        and _is_int_like(rect.w)
        and _is_int_like(rect.h)
    ):
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Rectangle fields must be integers, got ({rect.x!r}, {rect.y!r}, "
            f"{rect.w!r}, {rect.h!r}).",
        )

    rx = int(rect.x)
    ry = int(rect.y)
    rw = int(rect.w)
    rh = int(rect.h)

    if rw <= 0 or rh <= 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Cannot clamp non-positive rectangle {rw}x{rh}.",
            details={
                "rect": {"x": rx, "y": ry, "w": rw, "h": rh},
                "canvas_width": cw,
                "canvas_height": ch,
            },
        )

    x0 = max(0, min(cw, rx))
    y0 = max(0, min(ch, ry))
    x1 = max(0, min(cw, rx + rw))
    y1 = max(0, min(ch, ry + rh))
    w = x1 - x0
    h = y1 - y0
    if w <= 0 or h <= 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Rectangle ({rx}, {ry}, {rw}, {rh}) has zero area after clamping to {cw}x{ch}.",
            details={
                "rect": {"x": rx, "y": ry, "w": rw, "h": rh},
                "canvas_width": cw,
                "canvas_height": ch,
            },
        )
    return RectI(x=x0, y=y0, w=w, h=h)


def snap_point_floor(x: float, y: float) -> tuple[int, int]:
    """Snap floating-point canonical coordinates to integer pixel index via ``floor`` (D1)."""
    fx = _validate_finite("x", x)
    fy = _validate_finite("y", y)
    return (math.floor(fx), math.floor(fy))


def snap_drag_rect(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    canvas_w: int,
    canvas_h: int,
) -> RectI:
    """Snap floating-point drag endpoints via nearest-integer ``round``, clamped to canvas (D1)."""
    cw, ch = _validate_canvas_dims(canvas_w, canvas_h)
    fx0 = _validate_finite("x0", x0)
    fy0 = _validate_finite("y0", y0)
    fx1 = _validate_finite("x1", x1)
    fy1 = _validate_finite("y1", y1)

    lo_x = min(fx0, fx1)
    hi_x = max(fx0, fx1)
    lo_y = min(fy0, fy1)
    hi_y = max(fy0, fy1)

    sx0 = max(0, min(cw, int(round(lo_x))))
    sx1 = max(0, min(cw, int(round(hi_x))))
    sy0 = max(0, min(ch, int(round(lo_y))))
    sy1 = max(0, min(ch, int(round(hi_y))))
    return RectI(x=sx0, y=sy0, w=sx1 - sx0, h=sy1 - sy0)


def rect_edge_snap_targets(
    segments: Iterable[SegmentRecord | RectI],
    exclude_id: str | None = None,
) -> tuple[list[int], list[int]]:
    """Return sorted unique ``(x_edges, y_edges)`` from segment bounding boxes."""
    excluded = exclude_id.lower() if exclude_id is not None else None
    xs: set[int] = set()
    ys: set[int] = set()
    for item in segments:
        if isinstance(item, RectI):
            rect = item
        else:
            if excluded is not None and item.id.lower() == excluded:
                continue
            rect = item.bbox
        xs.add(int(rect.x))
        xs.add(int(rect.x2))
        ys.add(int(rect.y))
        ys.add(int(rect.y2))
    return (sorted(xs), sorted(ys))
