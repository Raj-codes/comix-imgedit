"""Deterministic vector path flattening and pixel-center top-left nonzero winding rasterizer.

Implements ``pixel_center_nonzero_topleft_v1`` (Decisions D2 & D3).
Pure Python + NumPy only: must never import Qt or use ``PIL.ImageDraw.polygon`` for
authoritative masks.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from comix_imgedit.contracts import ComixError, ErrorCode, RectI
from comix_imgedit.core.geometry import _is_int_like, _validate_canvas_dims, _validate_finite
from comix_imgedit.core.hashing import validate_mask8_array

Point2D = tuple[float, float]


def _parse_point(pt: Sequence[Any], name: str = "point") -> Point2D:
    """Validate and convert a 2-element coordinate sequence to a finite ``(float, float)``."""
    if isinstance(pt, (str, bytes)) or not isinstance(pt, Sequence) or len(pt) != 2:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"{name} must be a 2-coordinate sequence (x, y), got {pt!r}.",
        )
    x = _validate_finite(f"{name}.x", pt[0])
    y = _validate_finite(f"{name}.y", pt[1])
    return (x, y)


def _validate_subdivision_params(flatness_tol: float, max_depth: int) -> tuple[float, int]:
    tol = _validate_finite("flatness_tol", flatness_tol)
    if tol <= 0.0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"flatness_tol must be positive, got {tol}.",
        )
    if not _is_int_like(max_depth) or int(max_depth) < 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"max_depth must be a non-negative integer, got {max_depth!r}.",
        )
    return tol, int(max_depth)


def _point_to_segment_dist_sq(
    q: Point2D,
    a: Point2D,
    b: Point2D,
) -> float:
    """Squared Euclidean distance from point ``q`` to line segment ``[a, b]``."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    len_sq = dx * dx + dy * dy
    if len_sq == 0.0:
        qx = q[0] - a[0]
        qy = q[1] - a[1]
        return qx * qx + qy * qy
    t = ((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / len_sq
    if t <= 0.0:
        proj_x, proj_y = a
    elif t >= 1.0:
        proj_x, proj_y = b
    else:
        proj_x = a[0] + t * dx
        proj_y = a[1] + t * dy
    ex = q[0] - proj_x
    ey = q[1] - proj_y
    return ex * ex + ey * ey


def _is_bezier_flat(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    p3: Point2D,
    tol_sq: float,
) -> bool:
    """Direction-symmetric flatness test invariant under ``(p0, p1, p2, p3) <-> (p3, p2, p1, p0)``.

    Canonicalizing chord order ``a <= b`` guarantees identical IEEE-754 float64 evaluation when a
    shared cubic Bézier edge is traversed in reverse by an adjacent partition region.
    """
    a, b = (p0, p3) if p0 <= p3 else (p3, p0)
    d1 = _point_to_segment_dist_sq(p1, a, b)
    d2 = _point_to_segment_dist_sq(p2, a, b)
    return max(d1, d2) <= tol_sq


def flatten_cubic_bezier(
    p0: Sequence[float],
    p1: Sequence[float],
    p2: Sequence[float],
    p3: Sequence[float],
    flatness_tol: float = 0.1,
    max_depth: int = 12,
) -> list[Point2D]:
    """Flatten a cubic Bézier curve via deterministic recursive de Casteljau subdivision (D2).

    Returns polyline vertices ``[p0, ..., p3]`` inclusive. Subdivision and flatness evaluation are
    symmetric so ``flatten_cubic_bezier(p3, p2, p1, p0)`` equals the exact reversed list of
    ``flatten_cubic_bezier(p0, p1, p2, p3)``.
    """
    q0 = _parse_point(p0, "p0")
    q1 = _parse_point(p1, "p1")
    q2 = _parse_point(p2, "p2")
    q3 = _parse_point(p3, "p3")
    tol, depth_limit = _validate_subdivision_params(flatness_tol, max_depth)
    tol_sq = tol * tol

    out: list[Point2D] = [q0]

    def _subdivide(
        b0: Point2D,
        b1: Point2D,
        b2: Point2D,
        b3: Point2D,
        depth: int,
    ) -> None:
        if depth >= depth_limit or _is_bezier_flat(b0, b1, b2, b3, tol_sq):
            out.append(b3)
            return

        m01 = ((b0[0] + b1[0]) * 0.5, (b0[1] + b1[1]) * 0.5)
        m12 = ((b1[0] + b2[0]) * 0.5, (b1[1] + b2[1]) * 0.5)
        m23 = ((b2[0] + b3[0]) * 0.5, (b2[1] + b3[1]) * 0.5)
        m012 = ((m01[0] + m12[0]) * 0.5, (m01[1] + m12[1]) * 0.5)
        m123 = ((m12[0] + m23[0]) * 0.5, (m12[1] + m23[1]) * 0.5)
        mid = ((m012[0] + m123[0]) * 0.5, (m012[1] + m123[1]) * 0.5)

        _subdivide(b0, m01, m012, mid, depth + 1)
        _subdivide(mid, m123, m23, b3, depth + 1)

    _subdivide(q0, q1, q2, q3, 0)
    return out


def flatten_path_commands(
    commands: Sequence[Sequence[Any]],
    flatness_tol: float = 0.1,
    max_depth: int = 12,
) -> list[list[Point2D]]:
    """Flatten SVG-style path commands (``M``, ``L``, ``C``, ``Z``) into closed polygon subpaths."""
    tol, depth_limit = _validate_subdivision_params(flatness_tol, max_depth)
    if isinstance(commands, (str, bytes)) or not isinstance(commands, Sequence) or not commands:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            "Path commands must be a non-empty sequence.",
        )

    subpaths: list[list[Point2D]] = []
    current: list[Point2D] | None = None
    start_pt: Point2D | None = None
    cur_pt: Point2D | None = None

    def _finalize_current() -> None:
        nonlocal current
        if current is not None:
            if len(current) > 1 and start_pt is not None and current[-1] == start_pt:
                current.pop()
            if current:
                subpaths.append(current)
            current = None

    for idx, cmd in enumerate(commands):
        if isinstance(cmd, (str, bytes)) or not isinstance(cmd, Sequence) or len(cmd) == 0:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Path command at index {idx} must be a non-empty sequence, got {cmd!r}.",
            )
        op = cmd[0]
        if not isinstance(op, str):
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Path opcode at index {idx} must be a string, got {op!r}.",
            )

        if op == "M":
            if len(cmd) != 3:
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"'M' command at index {idx} expects ['M', x, y], got {cmd!r}.",
                )
            _finalize_current()
            pt = _parse_point((cmd[1], cmd[2]), f"commands[{idx}]")
            current = [pt]
            start_pt = pt
            cur_pt = pt

        elif op == "L":
            if len(cmd) != 3:
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"'L' command at index {idx} expects ['L', x, y], got {cmd!r}.",
                )
            if cur_pt is None or start_pt is None:
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"'L' command at index {idx} requires a preceding 'M' command.",
                )
            if current is None:
                current = [start_pt]
                cur_pt = start_pt
            pt = _parse_point((cmd[1], cmd[2]), f"commands[{idx}]")
            if pt != cur_pt:
                current.append(pt)
            cur_pt = pt

        elif op == "C":
            if len(cmd) != 7:
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"'C' command at index {idx} expects ['C', x1, y1, x2, y2, x, y], got {cmd!r}.",
                )
            if cur_pt is None or start_pt is None:
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"'C' command at index {idx} requires a preceding 'M' command.",
                )
            if current is None:
                current = [start_pt]
                cur_pt = start_pt
            c1 = _parse_point((cmd[1], cmd[2]), f"commands[{idx}].c1")
            c2 = _parse_point((cmd[3], cmd[4]), f"commands[{idx}].c2")
            end = _parse_point((cmd[5], cmd[6]), f"commands[{idx}].end")
            bez_pts = flatten_cubic_bezier(
                cur_pt,
                c1,
                c2,
                end,
                flatness_tol=tol,
                max_depth=depth_limit,
            )
            for bpt in bez_pts[1:]:
                if bpt != current[-1]:
                    current.append(bpt)
            cur_pt = end

        elif op in ("Z", "z"):
            if len(cmd) != 1:
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"'Z' command at index {idx} takes no coordinates, got {cmd!r}.",
                )
            if start_pt is None or (current is None and not subpaths):
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"'Z' command at index {idx} requires a preceding 'M' command.",
                )
            _finalize_current()
            cur_pt = start_pt

        else:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Unsupported path opcode {op!r} at index {idx}; expected 'M', 'L', 'C', or 'Z'.",
            )

    _finalize_current()
    if not subpaths:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            "Path commands produced zero contours.",
        )
    return subpaths


def _normalize_subpaths(
    subpaths: Sequence[Any],
) -> list[list[Point2D]]:
    """Normalize either a single polygon contour or a sequence of contours."""
    if (
        isinstance(subpaths, (str, bytes))
        or not isinstance(subpaths, Sequence)
        or len(subpaths) == 0
    ):
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            "Polygon subpaths must be a non-empty sequence.",
        )

    first = subpaths[0]
    is_single_contour = (
        not isinstance(first, (str, bytes))
        and isinstance(first, Sequence)
        and len(first) == 2
        and isinstance(first[0], (int, float, np.number))
        and not isinstance(first[0], bool)
    )
    raw_contours: Sequence[Any] = [subpaths] if is_single_contour else subpaths

    contours: list[list[Point2D]] = []
    for c_idx, raw_contour in enumerate(raw_contours):
        if (
            isinstance(raw_contour, (str, bytes))
            or not isinstance(raw_contour, Sequence)
            or len(raw_contour) < 3
        ):
            count = len(raw_contour) if isinstance(raw_contour, Sequence) else 0
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Polygon contour {c_idx} must have at least 3 vertices, got {count}.",
            )

        deduped: list[Point2D] = []
        for p_idx, raw_pt in enumerate(raw_contour):
            pt = _parse_point(raw_pt, f"subpaths[{c_idx}][{p_idx}]")
            if not deduped or pt != deduped[-1]:
                deduped.append(pt)
        if len(deduped) > 1 and deduped[-1] == deduped[0]:
            deduped.pop()

        if len(deduped) < 3:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Polygon contour {c_idx} must have at least 3 distinct vertices, "
                f"got {len(deduped)}.",
            )
        contours.append(deduped)

    return contours


def rasterize_polygon(
    subpaths: Sequence[Sequence[Sequence[float]]] | Sequence[Sequence[float]],
    canvas_w: int,
    canvas_h: int,
) -> np.ndarray:
    """Rasterize closed polygon subpath(s) using ``pixel_center_nonzero_topleft_v1`` (D3).

    Returns a C-contiguous ``(canvas_h, canvas_w)`` ``uint8`` binary mask in ``{0, 255}``.
    Shared edges reversed between adjacent polygons evaluate identical canonical ``(y_lo < y_hi)``
    endpoints in float64, yielding strictly disjoint, complementary masks.
    """
    cw, ch = _validate_canvas_dims(canvas_w, canvas_h)
    contours = _normalize_subpaths(subpaths)

    diff = np.zeros((ch, cw + 1), dtype=np.int32)

    for contour in contours:
        n = len(contour)
        for i in range(n):
            x0, y0 = contour[i]
            x1, y1 = contour[(i + 1) % n]
            if y0 == y1:
                continue

            if y0 < y1:
                x_lo, y_lo, x_hi, y_hi = x0, y0, x1, y1
                direction = 1
            else:
                x_lo, y_lo, x_hi, y_hi = x1, y1, x0, y0
                direction = -1

            y_start = max(0, math.ceil(y_lo - 0.5))
            y_end = min(ch, math.ceil(y_hi - 0.5))
            if y_start >= y_end:
                continue

            ys = np.arange(y_start, y_end, dtype=np.intp)
            cys = ys.astype(np.float64) + 0.5
            x_ints = np.float64(x_lo) + (cys - np.float64(y_lo)) * (
                np.float64(x_hi) - np.float64(x_lo)
            ) / (np.float64(y_hi) - np.float64(y_lo))

            ks = np.clip(np.ceil(x_ints - 0.5).astype(np.intp), 0, cw)
            diff[ys, 0] += direction
            diff[ys, ks] -= direction

    winding = np.cumsum(diff[:, :cw], axis=1)
    mask = np.where(winding != 0, np.uint8(255), np.uint8(0))
    return np.ascontiguousarray(mask, dtype=np.uint8)


def rasterize_ellipse(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    canvas_w: int,
    canvas_h: int,
) -> np.ndarray:
    """Rasterize an axis-aligned ellipse under ``pixel_center_nonzero_topleft_v1`` (D3).

    Pixel center ``(x + 0.5, y + 0.5)`` is inside iff
    ``((x + 0.5 - cx) / rx) ** 2 + ((y + 0.5 - cy) / ry) ** 2 < 1.0``, with top-left boundary tie
    rule (``== 1.0`` included iff ``x + 0.5 < cx`` or ``(x + 0.5 == cx and y + 0.5 < cy)``).
    """
    cw, ch = _validate_canvas_dims(canvas_w, canvas_h)
    fcx = _validate_finite("cx", cx)
    fcy = _validate_finite("cy", cy)
    frx = _validate_finite("rx", rx)
    fry = _validate_finite("ry", ry)

    if frx <= 0.0 or fry <= 0.0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Ellipse radii must be strictly positive, got rx={frx}, ry={fry}.",
            details={"cx": fcx, "cy": fcy, "rx": frx, "ry": fry},
        )

    out = np.zeros((ch, cw), dtype=np.uint8)
    x0 = max(0, math.floor(fcx - frx - 1.0))
    x1 = min(cw, math.ceil(fcx + frx + 1.0))
    y0 = max(0, math.floor(fcy - fry - 1.0))
    y1 = min(ch, math.ceil(fcy + fry + 1.0))
    if x0 >= x1 or y0 >= y1:
        return out

    px = np.arange(x0, x1, dtype=np.float64)[np.newaxis, :] + 0.5
    py = np.arange(y0, y1, dtype=np.float64)[:, np.newaxis] + 0.5

    dx_norm = (px - fcx) / frx
    dy_norm = (py - fcy) / fry
    val = dx_norm * dx_norm + dy_norm * dy_norm

    tie = (val == 1.0) & ((px < fcx) | ((px == fcx) & (py < fcy)))
    inside = (val < 1.0) | tie
    out[y0:y1, x0:x1][inside] = np.uint8(255)
    return np.ascontiguousarray(out, dtype=np.uint8)


def rasterize_path(
    commands: Sequence[Sequence[Any]],
    canvas_w: int,
    canvas_h: int,
    flatness_tol: float = 0.1,
    max_depth: int = 12,
) -> np.ndarray:
    """Flatten SVG-style path commands and rasterize onto ``(canvas_h, canvas_w)`` binary mask."""
    cw, ch = _validate_canvas_dims(canvas_w, canvas_h)
    subpaths = flatten_path_commands(commands, flatness_tol=flatness_tol, max_depth=max_depth)
    return rasterize_polygon(subpaths, cw, ch)


def tight_bbox_from_mask(full_mask: np.ndarray) -> tuple[RectI, np.ndarray]:
    """Compute tight ``RectI`` around ``full_mask > 0`` and crop to ``(bbox.h, bbox.w)``.

    Raises ``ComixError(ErrorCode.E_INVALID_GEOMETRY, ...)`` if ``full_mask`` has zero
    nonzero pixels.
    """
    validate_mask8_array(full_mask, "full_mask")
    ys, xs = np.nonzero(full_mask > 0)
    if ys.size == 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            "Empty mask: shape covers zero pixels on canvas.",
        )

    x0 = int(xs.min())
    x1 = int(xs.max()) + 1
    y0 = int(ys.min())
    y1 = int(ys.max()) + 1
    bbox = RectI(x=x0, y=y0, w=x1 - x0, h=y1 - y0)
    cropped = np.where(full_mask[y0:y1, x0:x1] > 0, np.uint8(255), np.uint8(0))
    return bbox, np.ascontiguousarray(cropped, dtype=np.uint8)
