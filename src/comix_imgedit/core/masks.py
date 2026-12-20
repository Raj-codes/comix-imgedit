"""Binary mask construction, pixel area accounting, and complementary polyline cut splitting.

Pure Python + NumPy only: must never import Qt.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from comix_imgedit.contracts import ComixError, ErrorCode, RectI
from comix_imgedit.core.geometry import _is_int_like
from comix_imgedit.core.hashing import validate_mask8_array
from comix_imgedit.core.rasterizer import Point2D, _parse_point, rasterize_polygon


def make_rect_mask(rect: RectI) -> np.ndarray:
    """Create a ``(rect.h, rect.w)`` ``uint8`` binary mask filled with ``255``."""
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
    w = int(rect.w)
    h = int(rect.h)
    if w <= 0 or h <= 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Rectangle mask dimensions must be positive, got {w}x{h}.",
            details={"rect": {"x": int(rect.x), "y": int(rect.y), "w": w, "h": h}},
        )
    return np.full((h, w), np.uint8(255), dtype=np.uint8)


def mask_area_px(mask: np.ndarray) -> int:
    """Return the exact number of covered pixels (``mask > 0``) in a binary ``uint8`` mask."""
    validate_mask8_array(mask, "mask")
    return int(np.count_nonzero(mask > 0))


def _ray_box_exit(
    origin: Point2D,
    direction: Point2D,
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
) -> Point2D:
    """Intersect ray ``origin + t * direction`` (``t > 0``) with outer box boundary ``∂B``."""
    ox, oy = origin
    dx, dy = direction

    if dx > 0.0:
        tx = (max_x - ox) / dx
    elif dx < 0.0:
        tx = (min_x - ox) / dx
    else:
        tx = math.inf

    if dy > 0.0:
        ty = (max_y - oy) / dy
    elif dy < 0.0:
        ty = (min_y - oy) / dy
    else:
        ty = math.inf

    t = min(tx, ty)
    if tx <= ty:
        ex = max_x if dx > 0.0 else min_x
        ey = min(max_y, max(min_y, oy + t * dy))
    else:
        ex = min(max_x, max(min_x, ox + t * dx))
        ey = max_y if dy > 0.0 else min_y
    return (ex, ey)


def _box_perim_param(
    pt: Point2D,
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
) -> float:
    """Map a boundary point on ``∂B`` to clockwise perimeter parameter ``[0, 2*(W+H))``."""
    x, y = pt
    bw = max_x - min_x
    bh = max_y - min_y

    if y == min_y and x < max_x:
        return x - min_x
    if x == max_x and y < max_y:
        return bw + (y - min_y)
    if y == max_y and x > min_x:
        return bw + bh + (max_x - x)
    return 2.0 * bw + bh + (max_y - y)


def _build_cut_half_polygon(
    pts: list[Point2D],
    width: int,
    height: int,
) -> list[Point2D]:
    """Close a cut polyline into a half-domain polygon enclosing ``[0, W] x [0, H]``."""
    if len(pts) >= 4 and math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) <= 1e-9:
        return pts[:-1]

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pad = float(max(width, height, 16) * 2 + 16)
    min_x = min(0.0, min(xs)) - pad
    max_x = max(float(width), max(xs)) + pad
    min_y = min(0.0, min(ys)) - pad
    max_y = max(float(height), max(ys)) + pad

    d_start = (pts[0][0] - pts[1][0], pts[0][1] - pts[1][1])
    d_end = (pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1])

    e_start = _ray_box_exit(pts[0], d_start, min_x, min_y, max_x, max_y)
    e_end = _ray_box_exit(pts[-1], d_end, min_x, min_y, max_x, max_y)

    bw = max_x - min_x
    bh = max_y - min_y
    perim = 2.0 * (bw + bh)

    s_start = _box_perim_param(e_start, min_x, min_y, max_x, max_y)
    s_end = _box_perim_param(e_end, min_x, min_y, max_x, max_y)
    span = (s_start - s_end) % perim

    corners: list[tuple[float, Point2D]] = [
        (0.0, (min_x, min_y)),
        (bw, (max_x, min_y)),
        (bw + bh, (max_x, max_y)),
        (2.0 * bw + bh, (min_x, max_y)),
    ]
    cw_between: list[tuple[float, Point2D]] = []
    for sc, corner_pt in corners:
        offset = (sc - s_end) % perim
        if 0.0 < offset < span:
            cw_between.append((offset, corner_pt))
    cw_between.sort(key=lambda item: item[0])

    poly: list[Point2D] = [e_start, *pts]
    if e_end != poly[-1]:
        poly.append(e_end)
    for _, corner_pt in cw_between:
        if corner_pt != poly[-1] and corner_pt != poly[0]:
            poly.append(corner_pt)
    return poly


def split_mask_by_cut_line(
    full_mask: np.ndarray,
    polyline: Sequence[Sequence[Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Split ``full_mask`` into two complementary, disjoint binary masks ``(mask_a, mask_b)``.

    Extends ``polyline`` across the mask domain and partitions owned pixels under
    ``pixel_center_nonzero_topleft_v1``. Guarantees ``(mask_a & mask_b) == 0`` and
    ``(mask_a | mask_b) == full_mask`` (normalized binary ``{0, 255}``), raising
    ``ComixError(ErrorCode.E_INVALID_GEOMETRY, ...)`` if either side is empty.
    """
    validate_mask8_array(full_mask, "full_mask")
    h, w = full_mask.shape
    owned = full_mask > 0
    if not np.any(owned):
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            "Cannot split an empty mask covering zero pixels.",
        )

    if (
        isinstance(polyline, (str, bytes))
        or not isinstance(polyline, Sequence)
        or len(polyline) < 2
    ):
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            "Cut polyline must contain at least 2 points.",
        )

    cleaned: list[Point2D] = []
    for idx, raw_pt in enumerate(polyline):
        pt = _parse_point(raw_pt, f"polyline[{idx}]")
        if not cleaned or math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > 1e-9:
            cleaned.append(pt)

    if len(cleaned) < 2:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            "Cut polyline must contain at least 2 distinct points.",
        )
    if (
        len(cleaned) < 4
        and math.hypot(cleaned[-1][0] - cleaned[0][0], cleaned[-1][1] - cleaned[0][1]) <= 1e-9
    ):
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            "Closed cut polyline must contain at least 3 distinct vertices.",
        )

    poly_a = _build_cut_half_polygon(cleaned, w, h)
    side_a = rasterize_polygon([poly_a], w, h) > 0

    src_binary = np.where(owned, np.uint8(255), np.uint8(0))
    mask_a = np.where(owned & side_a, src_binary, np.uint8(0))
    mask_b = np.where(owned & (~side_a), src_binary, np.uint8(0))

    if not np.any(mask_a > 0) or not np.any(mask_b > 0):
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            "Cut line does not divide the mask into two non-empty pieces.",
            details={
                "area_a_px": int(np.count_nonzero(mask_a > 0)),
                "area_b_px": int(np.count_nonzero(mask_b > 0)),
            },
        )

    return (
        np.ascontiguousarray(mask_a, dtype=np.uint8),
        np.ascontiguousarray(mask_b, dtype=np.uint8),
    )
