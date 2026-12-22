"""Non-destructive Foreground Protection / Fog Masking engine.

Pure Python + NumPy only: zero Qt imports.

Canonical representation:
- ``mask`` is a C-contiguous ``(H, W) uint8`` array with values in ``{0, 255}``.
  ``255`` marks protected foreground pixels; ``0`` marks editable background pixels.
- Multiple disconnected regions live naturally in the same native-resolution mask.
- Export fills ``mask > 0`` with fully opaque pure white ``(255, 255, 255, 255)`` and
  copies ``mask == 0`` verbatim (never leaking concealed foreground pixels).
- Exact reconstruction copies immutable ``original`` inside ``mask > 0`` and
  ``edited_bg`` inside ``mask == 0`` with zero arithmetic (strict pixel equality).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence

import numpy as np

from comix_imgedit.contracts import ComixError, ErrorCode, FogReimportStats, RectI
from comix_imgedit.core.compositor import compute_feather_alpha
from comix_imgedit.core.hashing import validate_mask8_array, validate_rgba8_array
from comix_imgedit.core.rasterizer import rasterize_ellipse, rasterize_polygon

OPAQUE_WHITE_RGBA = np.array([255, 255, 255, 255], dtype=np.uint8)
FOG_HEATMAP_BG_RGBA: tuple[int, int, int, int] = (52, 211, 153, 175)
FOG_HEATMAP_PROTECTED_RGBA: tuple[int, int, int, int] = (251, 191, 36, 175)

# Relative (dx, dy, r_scale) lobes forming an organic puffy cloud stamp
CLOUD_LOBES: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.08, 0.62),
    (-0.56, 0.14, 0.44),
    (0.56, 0.14, 0.44),
    (-0.34, -0.26, 0.48),
    (0.28, -0.28, 0.46),
    (-0.78, 0.24, 0.30),
    (0.78, 0.24, 0.30),
)
_CLOUD_LOBES = CLOUD_LOBES


def empty_fog_mask(width: int, height: int) -> np.ndarray:
    """Create a blank native-resolution ``(H, W) uint8`` foreground protection mask."""
    if width <= 0 or height <= 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Fog mask dimensions must be positive, got {width}x{height}.",
        )
    return np.zeros((int(height), int(width)), dtype=np.uint8)


def combine_fog_masks(
    masks: Sequence[np.ndarray],
    width: int,
    height: int,
) -> np.ndarray:
    """Return consistent binary union (logical OR) of multiple native-resolution fog masks.

    Overlapping masks are combined idempotently so every protected pixel in any mask
    stays protected without seams or double-blending.
    """
    out = empty_fog_mask(width, height)
    for m in masks:
        validate_mask8_array(m, "fog_mask")
        if m.shape != (height, width):
            raise ComixError(
                ErrorCode.E_SIZE_MISMATCH,
                f"Fog mask shape {m.shape[1]}x{m.shape[0]} does not match canvas {width}x{height}.",
            )
        out[m > 0] = np.uint8(255)
    return out


def _normalize_binary_mask(mask: np.ndarray) -> np.ndarray:
    validate_mask8_array(mask, "fog_mask")
    out = np.empty_like(mask, dtype=np.uint8)
    out[...] = np.where(mask > 0, np.uint8(255), np.uint8(0))
    return np.ascontiguousarray(out, dtype=np.uint8)


def _stamp_disk_inplace(
    mask: np.ndarray, cx: float, cy: float, radius_px: float, fill_val: int
) -> None:
    """Rasterize an exact pixel-center disk onto ``mask`` in place (bounded ROI)."""
    h, w = mask.shape
    r = max(0.5, float(radius_px))
    x0 = max(0, int(math.floor(cx - r)))
    x1 = min(w, int(math.ceil(cx + r)) + 1)
    y0 = max(0, int(math.floor(cy - r)))
    y1 = min(h, int(math.ceil(cy + r)) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy = (np.arange(y0, y1, dtype=np.float64) + 0.5 - cy)[:, None]
    xx = (np.arange(x0, x1, dtype=np.float64) + 0.5 - cx)[None, :]
    hit = (xx * xx + yy * yy) <= (r * r)
    sub = mask[y0:y1, x0:x1]
    sub[hit] = np.uint8(fill_val)


def _stamp_capsule_inplace(
    mask: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    radius_px: float,
    fill_val: int,
) -> RectI | None:
    """Rasterize a continuous capsule segment between ``p0`` and ``p1`` at pixel centers."""
    h, w = mask.shape
    r = max(0.5, float(radius_px))
    x0_f, y0_f = float(p0[0]), float(p0[1])
    x1_f, y1_f = float(p1[0]), float(p1[1])
    dx = x1_f - x0_f
    dy = y1_f - y0_f
    seg_len2 = dx * dx + dy * dy
    bx0 = max(0, int(math.floor(min(x0_f, x1_f) - r)))
    bx1 = min(w, int(math.ceil(max(x0_f, x1_f) + r)) + 1)
    by0 = max(0, int(math.floor(min(y0_f, y1_f) - r)))
    by1 = min(h, int(math.ceil(max(y0_f, y1_f) + r)) + 1)
    if bx1 <= bx0 or by1 <= by0:
        return None
    if seg_len2 < 1e-9:
        _stamp_disk_inplace(mask, x0_f, y0_f, r, fill_val)
        return RectI(bx0, by0, bx1 - bx0, by1 - by0)

    py = (np.arange(by0, by1, dtype=np.float32) + np.float32(0.5))[:, None]
    px = (np.arange(bx0, bx1, dtype=np.float32) + np.float32(0.5))[None, :]
    dx32 = np.float32(dx)
    dy32 = np.float32(dy)
    inv_len2 = np.float32(1.0 / seg_len2)
    t = np.clip(
        ((px - np.float32(x0_f)) * dx32 + (py - np.float32(y0_f)) * dy32) * inv_len2,
        0.0,
        1.0,
    )
    proj_x = np.float32(x0_f) + t * dx32
    proj_y = np.float32(y0_f) + t * dy32
    dist2 = (px - proj_x) ** 2 + (py - proj_y) ** 2
    sub = mask[by0:by1, bx0:bx1]
    sub[dist2 <= np.float32(r * r)] = np.uint8(fill_val)
    return RectI(bx0, by0, bx1 - bx0, by1 - by0)


def stamp_capsule_roi(
    mask: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    radius_px: float,
    *,
    erase: bool = False,
) -> RectI | None:
    """Zero-copy real-time capsule stamp into ``mask``; returns tight dirty canonical RectI."""
    return _stamp_capsule_inplace(mask, p0, p1, float(radius_px), 0 if erase else 255)


def stamp_cloud_roi(
    mask: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    *,
    erase: bool = False,
) -> RectI | None:
    """Zero-copy real-time 7-lobe cloud stamp into ``mask``; returns tight dirty RectI."""
    h, w = mask.shape
    r = max(1.0, float(radius))
    fill_val = 0 if erase else 255
    for dx_f, dy_f, rs in CLOUD_LOBES:
        _stamp_disk_inplace(
            mask,
            float(cx) + dx_f * r,
            float(cy) + dy_f * r,
            max(1.0, rs * r),
            fill_val,
        )
    # Tight outer bound covering all 7 lobes (max reach <= 1.12 * r)
    reach = r * 1.15 + 1.0
    x0 = max(0, int(math.floor(cx - reach)))
    x1 = min(w, int(math.ceil(cx + reach)) + 1)
    y0 = max(0, int(math.floor(cy - reach)))
    y1 = min(h, int(math.ceil(cy + reach)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return RectI(x0, y0, x1 - x0, y1 - y0)


def paint_brush_stroke(
    mask: np.ndarray,
    points: Sequence[tuple[float, float] | Sequence[float]],
    radius_px: float,
    *,
    erase: bool = False,
) -> np.ndarray:
    """Paint or erase a continuous brush stroke onto a copy of ``mask``."""
    out = _normalize_binary_mask(mask)
    if not points:
        return out
    if radius_px <= 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Brush radius must be > 0 px, got {radius_px}.",
        )
    fill_val = 0 if erase else 255
    pts = [(float(p[0]), float(p[1])) for p in points]
    if len(pts) == 1:
        _stamp_disk_inplace(out, pts[0][0], pts[0][1], float(radius_px), fill_val)
        return out
    for a, b in zip(pts[:-1], pts[1:], strict=False):
        _stamp_capsule_inplace(out, a, b, float(radius_px), fill_val)
    return out


def apply_rect_mask(mask: np.ndarray, rect: RectI, *, erase: bool = False) -> np.ndarray:
    """Add or erase a canonical half-open rectangle ``[x, x+w) x [y, y+h)`` on ``mask``."""
    out = _normalize_binary_mask(mask)
    h, w = out.shape
    x0 = max(0, min(w, int(rect.x)))
    y0 = max(0, min(h, int(rect.y)))
    x1 = max(0, min(w, int(rect.x2)))
    y1 = max(0, min(h, int(rect.y2)))
    if x1 <= x0 or y1 <= y0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Rectangle ({rect.x}, {rect.y}, {rect.w}, {rect.h}) has zero overlap with canvas.",
        )
    out[y0:y1, x0:x1] = np.uint8(0 if erase else 255)
    return out


def apply_ellipse_mask(
    mask: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    *,
    erase: bool = False,
) -> np.ndarray:
    """Add or erase an exact pixel-center ellipse onto ``mask``."""
    out = _normalize_binary_mask(mask)
    h, w = out.shape
    shape = rasterize_ellipse(float(cx), float(cy), float(rx), float(ry), w, h)
    if erase:
        out[shape > 0] = np.uint8(0)
    else:
        out[shape > 0] = np.uint8(255)
    return out


def apply_circle_mask(
    mask: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    *,
    erase: bool = False,
) -> np.ndarray:
    """Add or erase an exact pixel-center circle onto ``mask``."""
    return apply_ellipse_mask(mask, cx, cy, radius, radius, erase=erase)


def apply_cloud_stamp(
    mask: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    *,
    erase: bool = False,
) -> np.ndarray:
    """Stamp a puffy multi-lobe cloud silhouette centered at ``(cx, cy)``."""
    out = _normalize_binary_mask(mask)
    if radius <= 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Cloud stamp radius must be > 0 px, got {radius}.",
        )
    fill_val = 0 if erase else 255
    r = float(radius)
    for dx_f, dy_f, rs in _CLOUD_LOBES:
        _stamp_disk_inplace(
            out,
            float(cx) + dx_f * r,
            float(cy) + dy_f * r,
            max(1.0, rs * r),
            fill_val,
        )
    return out


def apply_polygon_mask(
    mask: np.ndarray,
    points: Sequence[tuple[float, float] | Sequence[float]],
    *,
    erase: bool = False,
) -> np.ndarray:
    """Add or erase a polygon or freehand contour using canonical top-left winding."""
    out = _normalize_binary_mask(mask)
    h, w = out.shape
    pts = [(float(p[0]), float(p[1])) for p in points]
    if len(pts) < 3:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Polygon/freehand mask requires at least 3 points, got {len(pts)}.",
        )
    shape = rasterize_polygon([pts], w, h)
    if erase:
        out[shape > 0] = np.uint8(0)
    else:
        out[shape > 0] = np.uint8(255)
    return out


def _chamfer_distance_to_false(binary_true: np.ndarray, max_dist: int) -> np.ndarray:
    """Fast pure-NumPy two-pass 2D Euclidean-approx chamfer distance to nearest False pixel."""
    h, w = binary_true.shape
    inf = float(max_dist + 3)
    dist = np.where(np.pad(binary_true, 1, constant_values=False), inf, 0.0).astype(np.float32)
    d_orth = 1.0
    d_diag = 1.4142135

    for y in range(1, h + 1):
        row = dist[y]
        prev = dist[y - 1]
        cand = np.minimum(prev[1 : w + 1] + d_orth, prev[0:w] + d_diag)
        cand = np.minimum(cand, prev[2 : w + 2] + d_diag)
        np.minimum(row[1 : w + 1], cand, out=row[1 : w + 1])
        for x in range(1, w + 1):
            v = row[x - 1] + d_orth
            if v < row[x]:
                row[x] = v
    for y in range(h, 0, -1):
        row = dist[y]
        nxt = dist[y + 1]
        cand = np.minimum(nxt[1 : w + 1] + d_orth, nxt[0:w] + d_diag)
        cand = np.minimum(cand, nxt[2 : w + 2] + d_diag)
        np.minimum(row[1 : w + 1], cand, out=row[1 : w + 1])
        for x in range(w, 0, -1):
            v = row[x + 1] + d_orth
            if v < row[x]:
                row[x] = v

    return dist[1 : h + 1, 1 : w + 1]


def morph_mask(mask: np.ndarray, delta_px: int) -> np.ndarray:
    """Fast vectorized expand (``delta_px > 0``) or contract (``delta_px < 0``) by ``|delta_px|``.

    Uses alternating 4-connected and 8-connected pure-NumPy morphological passes
    (octagon disk approximation) cropped strictly to the active mask bounding box
    for sub-5ms interactive responsiveness.
    """
    out = _normalize_binary_mask(mask)
    step = int(delta_px)
    if step == 0:
        return out
    inside = out > 0
    if not np.any(inside):
        return out

    h, w = inside.shape
    ys, xs = np.nonzero(inside)
    rad = abs(step)
    pad_margin = rad + 2
    y0 = max(0, int(ys.min()) - pad_margin)
    y1 = min(h, int(ys.max()) + 1 + pad_margin)
    x0 = max(0, int(xs.min()) - pad_margin)
    x1 = min(w, int(xs.max()) + 1 + pad_margin)
    sub = inside[y0:y1, x0:x1].copy()

    if step > 0:
        for i in range(rad):
            p = np.pad(sub, 1, mode="constant", constant_values=False)
            nxt = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            if i % 2 == 1:
                nxt |= p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
            sub = nxt
    else:
        # Preserve pixels touching outer canvas borders while eroding internal mask boundaries
        pad_top = y0 == 0
        pad_bot = y1 == h
        pad_left = x0 == 0
        pad_right = x1 == w
        for i in range(rad):
            sh, sw = sub.shape
            p = np.zeros((sh + 2, sw + 2), dtype=bool)
            p[1:-1, 1:-1] = sub
            if pad_top:
                p[0, 1:-1] = sub[0, :]
            if pad_bot:
                p[-1, 1:-1] = sub[-1, :]
            if pad_left:
                p[1:-1, 0] = sub[:, 0]
            if pad_right:
                p[1:-1, -1] = sub[:, -1]
            p[0, 0] = pad_top and pad_left and sub[0, 0]
            p[0, -1] = pad_top and pad_right and sub[0, -1]
            p[-1, 0] = pad_bot and pad_left and sub[-1, 0]
            p[-1, -1] = pad_bot and pad_right and sub[-1, -1]
            nxt = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
            if i % 2 == 1:
                nxt &= p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:]
            sub = nxt
            if not np.any(sub):
                break

    res = np.zeros((h, w), dtype=np.uint8)
    res[y0:y1, x0:x1] = np.where(sub, np.uint8(255), np.uint8(0))
    return res


def auto_segment_subject(
    raster: np.ndarray,
    *,
    sensitivity: float = 0.5,
    seed_rect: RectI | None = None,
) -> np.ndarray:
    """Offline heuristic subject segmentation (zero external models or network).

    Samples border background colors and performs border-connected flood fill
    plus gentle morphological closing. Intended as a fast starting point that
    can be refined manually with Brush/Eraser/Expand/Contract (does not claim
    perfect separation of fine hair or translucent edges).
    """
    validate_rgba8_array(raster, "raster")
    h, w = raster.shape[:2]
    sens = max(0.05, min(0.95, float(sensitivity)))

    # If the source already has significant transparency, protect non-transparent pixels
    alpha = raster[..., 3]
    transparent_ratio = float(np.count_nonzero(alpha < 16)) / float(h * w)
    if transparent_ratio >= 0.05 and seed_rect is None:
        return np.where(alpha >= 16, np.uint8(255), np.uint8(0)).astype(np.uint8)

    # Work at a capped proxy resolution for very large canvases, then map cleanly if needed
    rgb = raster[..., :3].astype(np.float32)

    if seed_rect is not None:
        x0, y0, x1, y1 = (
            max(0, seed_rect.x),
            max(0, seed_rect.y),
            min(w, seed_rect.x2),
            min(h, seed_rect.y2),
        )
        # Sample ring right outside seed_rect as background reference
        ring_samples = np.concatenate(
            [
                rgb[max(0, y0 - 4) : y0 + 1, x0:x1].reshape(-1, 3),
                rgb[max(0, y1 - 1) : min(h, y1 + 4), x0:x1].reshape(-1, 3),
                rgb[y0:y1, max(0, x0 - 4) : x0 + 1].reshape(-1, 3),
                rgb[y0:y1, max(0, x1 - 1) : min(w, x1 + 4)].reshape(-1, 3),
            ],
            axis=0,
        )
        border_pixels = ring_samples if len(ring_samples) > 0 else rgb[0:1, :].reshape(-1, 3)
    else:
        band = max(2, min(12, min(h, w) // 40))
        border_pixels = np.concatenate(
            [
                rgb[:band, :, :].reshape(-1, 3),
                rgb[-band:, :, :].reshape(-1, 3),
                rgb[:, :band, :].reshape(-1, 3),
                rgb[:, -band:, :].reshape(-1, 3),
            ],
            axis=0,
        )

    bg_median = np.median(border_pixels, axis=0)
    # Perceptually weighted Euclidean color distance to border background median
    weights = np.array([0.30, 0.59, 0.11], dtype=np.float32)
    diff = rgb - bg_median[None, None, :]
    color_dist = np.sqrt(np.sum((diff * diff) * weights[None, None, :], axis=2))

    border_diff = border_pixels - bg_median[None, :]
    border_dist = np.sqrt(np.sum((border_diff * border_diff) * weights[None, :], axis=1))
    bg_spread = float(np.percentile(border_dist, 85)) if len(border_dist) else 8.0

    # Higher sensitivity -> lower threshold -> larger protected subject
    threshold = max(10.0, bg_spread * 1.4 + (1.0 - sens) * 48.0)
    bg_candidate = (color_dist <= threshold) | (alpha < 16)

    # Connected flood fill from image borders so interior pixels of similar color stay protected
    visited_bg = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    # Seed border pixels that match background
    for x in range(w):
        if bg_candidate[0, x] and not visited_bg[0, x]:
            visited_bg[0, x] = True
            queue.append((0, x))
        if bg_candidate[h - 1, x] and not visited_bg[h - 1, x]:
            visited_bg[h - 1, x] = True
            queue.append((h - 1, x))
    for y in range(1, h - 1):
        if bg_candidate[y, 0] and not visited_bg[y, 0]:
            visited_bg[y, 0] = True
            queue.append((y, 0))
        if bg_candidate[y, w - 1] and not visited_bg[y, w - 1]:
            visited_bg[y, w - 1] = True
            queue.append((y, w - 1))

    # Downsample BFS to <= 384px max dim if canvas is large so auto-mask stays < 150 ms
    scale = max(1, int(math.ceil(max(h, w) / 384.0)))
    if scale > 1:
        small_cand = bg_candidate[::scale, ::scale]
        sh, sw = small_cand.shape
        s_vis = np.zeros((sh, sw), dtype=bool)
        sq: deque[tuple[int, int]] = deque()
        for x in range(sw):
            if small_cand[0, x]:
                s_vis[0, x] = True
                sq.append((0, x))
            if small_cand[sh - 1, x]:
                s_vis[sh - 1, x] = True
                sq.append((sh - 1, x))
        for y in range(1, sh - 1):
            if small_cand[y, 0]:
                s_vis[y, 0] = True
                sq.append((y, 0))
            if small_cand[y, sw - 1]:
                s_vis[y, sw - 1] = True
                sq.append((y, sw - 1))
        while sq:
            cy, cx = sq.popleft()
            if cy > 0 and small_cand[cy - 1, cx] and not s_vis[cy - 1, cx]:
                s_vis[cy - 1, cx] = True
                sq.append((cy - 1, cx))
            if cy + 1 < sh and small_cand[cy + 1, cx] and not s_vis[cy + 1, cx]:
                s_vis[cy + 1, cx] = True
                sq.append((cy + 1, cx))
            if cx > 0 and small_cand[cy, cx - 1] and not s_vis[cy, cx - 1]:
                s_vis[cy, cx - 1] = True
                sq.append((cy, cx - 1))
            if cx + 1 < sw and small_cand[cy, cx + 1] and not s_vis[cy, cx + 1]:
                s_vis[cy, cx + 1] = True
                sq.append((cy, cx + 1))
        # Upsample nearest and refine against full-res bg_candidate
        up_bg = np.repeat(np.repeat(s_vis, scale, axis=0), scale, axis=1)[:h, :w]
        visited_bg = up_bg & bg_candidate
    else:
        while queue:
            cy, cx = queue.popleft()
            if cy > 0 and bg_candidate[cy - 1, cx] and not visited_bg[cy - 1, cx]:
                visited_bg[cy - 1, cx] = True
                queue.append((cy - 1, cx))
            if cy + 1 < h and bg_candidate[cy + 1, cx] and not visited_bg[cy + 1, cx]:
                visited_bg[cy + 1, cx] = True
                queue.append((cy + 1, cx))
            if cx > 0 and bg_candidate[cy, cx - 1] and not visited_bg[cy, cx - 1]:
                visited_bg[cy, cx - 1] = True
                queue.append((cy, cx - 1))
            if cx + 1 < w and bg_candidate[cy, cx + 1] and not visited_bg[cy, cx + 1]:
                visited_bg[cy, cx + 1] = True
                queue.append((cy, cx + 1))

    subject = ~visited_bg
    if seed_rect is not None:
        roi_m = np.zeros((h, w), dtype=bool)
        roi_m[
            max(0, seed_rect.y) : min(h, seed_rect.y2),
            max(0, seed_rect.x) : min(w, seed_rect.x2),
        ] = True
        subject &= roi_m

    return np.where(subject, np.uint8(255), np.uint8(0)).astype(np.uint8)


def render_fog_export(background_source: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Render the exportable fog-masked PNG at exact native canvas dimensions.

    Hard invariants:
    - Pixels where ``mask > 0`` become fully opaque pure white ``(255, 255, 255, 255)``.
    - Pixels where ``mask == 0`` are copied verbatim from ``background_source``.
    - Zero concealed foreground RGB or alpha leaks into the exported raster.
    """
    validate_rgba8_array(background_source, "background_source")
    validate_mask8_array(mask, "fog_mask")
    if background_source.shape[:2] != mask.shape:
        raise ComixError(
            ErrorCode.E_SIZE_MISMATCH,
            f"Fog mask {mask.shape[1]}x{mask.shape[0]} does not match canvas "
            f"{background_source.shape[1]}x{background_source.shape[0]}.",
        )
    out = np.ascontiguousarray(background_source.copy())
    out[mask > 0] = OPAQUE_WHITE_RGBA
    return out


def reconstruct_with_fog_protection(
    original: np.ndarray,
    edited_bg: np.ndarray,
    mask: np.ndarray,
    *,
    blend_enabled: bool = False,
    blend_radius_px: int = 0,
) -> np.ndarray:
    """Composite protected original pixels inside ``mask`` over ``edited_bg`` outside it.

    - Exact preservation mode (default, ``blend_enabled=False``): pure integer copy.
      Every protected pixel (``mask > 0``) is bit-identical to ``original``, and every
      background pixel (``mask == 0``) is bit-identical to ``edited_bg``. White export
      fog is never baked into the output.
    - Optional boundary blending mode (``blend_enabled=True`` and ``blend_radius_px > 0``):
      premultiplied float32 transition strictly inside the mask boundary; deep interior
      (``m == 255``) and outer background (``m == 0``) short-circuit to exact copies.
    """
    validate_rgba8_array(original, "original")
    validate_rgba8_array(edited_bg, "edited_bg")
    validate_mask8_array(mask, "fog_mask")

    oh, ow = original.shape[:2]
    eh, ew = edited_bg.shape[:2]
    if (eh, ew) != (oh, ow):
        raise ComixError(
            ErrorCode.E_SIZE_MISMATCH,
            f"Edited background is {ew}x{eh} px; expected {ow}x{oh} px. "
            "Nothing was applied (no automatic stretching or repositioning).",
            details={
                "actual_width": ew,
                "actual_height": eh,
                "expected_width": ow,
                "expected_height": oh,
            },
        )
    if mask.shape != (oh, ow):
        raise ComixError(
            ErrorCode.E_SIZE_MISMATCH,
            f"Fog mask is {mask.shape[1]}x{mask.shape[0]} px; expected {ow}x{oh} px.",
        )

    out = np.ascontiguousarray(edited_bg.copy())
    protected = mask > 0
    if not np.any(protected):
        return out

    if not (blend_enabled and int(blend_radius_px) > 0):
        out[protected] = original[protected]
        return out

    # Boundary blending strictly inside the protected mask
    bin_u8 = np.where(protected, np.uint8(255), np.uint8(0)).astype(np.uint8)
    m_u8 = compute_feather_alpha(bin_u8, int(blend_radius_px))

    full_fg = m_u8 == 255
    out[full_fg] = original[full_fg]

    band = (m_u8 > 0) & (m_u8 < 255)
    if np.any(band):
        m_f = (m_u8[band].astype(np.float32) / np.float32(255.0))[:, None]
        one_m = np.float32(1.0) - m_f
        fg_px = original[band].astype(np.float32)
        bg_px = edited_bg[band].astype(np.float32)
        fa = fg_px[:, 3:4] / np.float32(255.0)
        ba = bg_px[:, 3:4] / np.float32(255.0)

        out_a = fa * m_f + ba * one_m
        num_rgb = fg_px[:, :3] * fa * m_f + bg_px[:, :3] * ba * one_m
        out_rgb = np.zeros_like(num_rgb)
        nz = out_a[:, 0] > 0.0
        out_rgb[nz] = num_rgb[nz] / out_a[nz]

        blended = np.empty_like(fg_px)
        blended[:, :3] = np.clip(np.floor(out_rgb + np.float32(0.5)), 0.0, 255.0)
        blended[:, 3:4] = np.clip(np.floor(out_a * np.float32(255.0) + np.float32(0.5)), 0.0, 255.0)
        out[band] = blended.astype(np.uint8)

    return out


def render_fog_preview(
    original: np.ndarray,
    edited_bg: np.ndarray | None,
    mask: np.ndarray,
    *,
    view_mode: str = "fog_preview",
    fog_visible: bool = True,
    blend_enabled: bool = False,
    blend_radius_px: int = 0,
) -> np.ndarray:
    """Render display buffer for the selected Fog Mask view mode.

    - ``original``: immutable locked original raster.
    - ``reconstructed`` (or any mode when ``fog_visible=False``): protected original
      composited over edited background (or original if no edited background yet).
    - ``export_preview``: WYSIWYG opaque white export mask over active background.
    - ``fog_preview`` (default editing preview): frosted white translucent veil (78%)
      plus crisp icy-cyan contour border so users clearly distinguish editing preview
      from solid white export while still seeing subject boundaries underneath.
    """
    validate_rgba8_array(original, "original")
    validate_mask8_array(mask, "fog_mask")

    if view_mode == "original":
        return np.ascontiguousarray(original.copy())

    bg_src = edited_bg if edited_bg is not None else original
    reconstructed = (
        reconstruct_with_fog_protection(
            original,
            bg_src,
            mask,
            blend_enabled=blend_enabled,
            blend_radius_px=blend_radius_px,
        )
        if edited_bg is not None
        else np.ascontiguousarray(original.copy())
    )

    if view_mode == "reconstructed" or not fog_visible:
        return reconstructed

    if view_mode == "export_preview":
        return render_fog_export(bg_src, mask)

    # Default "fog_preview": frosted translucent white fog + distinct boundary contour
    protected = mask > 0
    if not np.any(protected):
        return reconstructed

    out = reconstructed.copy()
    veil_alpha = np.float32(0.78)
    inv_alpha = np.float32(1.0) - veil_alpha
    # Soft cool-white frosted veil (246, 250, 255) blended over underlying preview
    veil_rgb = np.array([246.0, 250.0, 255.0], dtype=np.float32)
    src_rgb = out[protected, :3].astype(np.float32)
    blended_rgb = np.clip(src_rgb * inv_alpha + veil_rgb * veil_alpha, 0.0, 255.0)
    out[protected, :3] = blended_rgb.astype(np.uint8)
    out[protected, 3] = np.maximum(out[protected, 3], np.uint8(230))

    # 1-px crisp border contour along mask edge for clear visual distinction from opaque export
    pad = np.pad(protected, 1, constant_values=False)
    border = protected & ~(
        pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    )
    out[border] = np.array([56, 189, 248, 255], dtype=np.uint8)
    return out


_OVERLAY_VEIL_RGBA = np.array([246, 250, 255, 200], dtype=np.uint8)
_OVERLAY_BORDER_RGBA = np.array([56, 189, 248, 255], dtype=np.uint8)
_OVERLAY_SECONDARY_VEIL_RGBA = np.array([238, 242, 255, 168], dtype=np.uint8)
_OVERLAY_SECONDARY_BORDER_RGBA = np.array([167, 139, 250, 240], dtype=np.uint8)


def render_fog_overlay_rgba(
    mask: np.ndarray,
    *,
    view_mode: str = "fog_preview",
    fog_visible: bool = True,
    out: np.ndarray | None = None,
    roi: RectI | None = None,
    secondary_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Fast ROI-aware RGBA8 fog overlay buffer for real-time viewport compositing.

    Writes transparent ``(0,0,0,0)`` outside masks and frosted veil + cyan border
    (``fog_preview``) or solid opaque white (``export_preview``) inside the mask.
    When ``secondary_mask`` is provided (other active non-selected fog masks),
    renders them with a soft violet border in ``fog_preview`` and solid white in
    ``export_preview``. When ``out`` and ``roi`` are provided, updates only ``roi``
    expanded by 1 px in place (sub-millisecond per brush move).
    """
    h, w = mask.shape
    if out is None or out.shape != (h, w, 4) or out.dtype != np.uint8:
        buf = np.zeros((h, w, 4), dtype=np.uint8)
        roi = None
    else:
        buf = out

    if not fog_visible or view_mode in ("original", "reconstructed"):
        if roi is None:
            buf.fill(0)
        else:
            x0 = max(0, roi.x - 1)
            y0 = max(0, roi.y - 1)
            x1 = min(w, roi.x2 + 1)
            y1 = min(h, roi.y2 + 1)
            if x1 > x0 and y1 > y0:
                buf[y0:y1, x0:x1].fill(0)
        return buf

    if roi is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0 = max(0, roi.x - 1)
        y0 = max(0, roi.y - 1)
        x1 = min(w, roi.x2 + 1)
        y1 = min(h, roi.y2 + 1)
        if x1 <= x0 or y1 <= y0:
            return buf

    sub_buf = buf[y0:y1, x0:x1]
    sub_mask = mask[y0:y1, x0:x1] > 0
    sub_sec = (
        (secondary_mask[y0:y1, x0:x1] > 0)
        if (secondary_mask is not None and secondary_mask.shape == (h, w))
        else None
    )
    sub_buf.fill(0)

    has_pri = bool(np.any(sub_mask))
    has_sec = bool(sub_sec is not None and np.any(sub_sec))
    if not has_pri and not has_sec:
        return buf

    if view_mode == "export_preview":
        if has_sec and sub_sec is not None:
            sub_buf[sub_sec] = OPAQUE_WHITE_RGBA
        if has_pri:
            sub_buf[sub_mask] = OPAQUE_WHITE_RGBA
        return buf

    ny0 = max(0, y0 - 1)
    ny1 = min(h, y1 + 1)
    nx0 = max(0, x0 - 1)
    nx1 = min(w, x1 + 1)
    nh = y1 - y0
    nw = x1 - x0

    # Render secondary active masks first (lavender contour)
    if has_sec and sub_sec is not None and secondary_mask is not None:
        sub_buf[sub_sec] = _OVERLAY_SECONDARY_VEIL_RGBA
        pad_s = np.zeros((nh + 2, nw + 2), dtype=bool)
        pad_s[
            1 - (y0 - ny0) : 1 + nh + (ny1 - y1),
            1 - (x0 - nx0) : 1 + nw + (nx1 - x1),
        ] = secondary_mask[ny0:ny1, nx0:nx1] > 0
        s_border = sub_sec & ~(
            pad_s[:-2, 1:-1] & pad_s[2:, 1:-1] & pad_s[1:-1, :-2] & pad_s[1:-1, 2:]
        )
        sub_buf[s_border] = _OVERLAY_SECONDARY_BORDER_RGBA

    # Render primary (selected) mask on top (crisp frosted white + cyan contour)
    if has_pri:
        sub_buf[sub_mask] = _OVERLAY_VEIL_RGBA
        pad = np.zeros((nh + 2, nw + 2), dtype=bool)
        pad[
            1 - (y0 - ny0) : 1 + nh + (ny1 - y1),
            1 - (x0 - nx0) : 1 + nw + (nx1 - x1),
        ] = mask[ny0:ny1, nx0:nx1] > 0
        border = sub_mask & ~(
            pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        )
        sub_buf[border] = _OVERLAY_BORDER_RGBA
    return buf


def compute_fog_reimport_stats(
    original: np.ndarray,
    current_bg: np.ndarray,
    candidate_bg: np.ndarray,
    mask: np.ndarray,
) -> FogReimportStats:
    """Validate candidate background dimensions and compute background vs protected diff stats."""
    validate_rgba8_array(original, "original")
    validate_rgba8_array(current_bg, "current_bg")
    validate_rgba8_array(candidate_bg, "candidate_bg")
    validate_mask8_array(mask, "fog_mask")

    oh, ow = original.shape[:2]
    ch, cw = candidate_bg.shape[:2]
    if (ch, cw) != (oh, ow):
        raise ComixError(
            ErrorCode.E_SIZE_MISMATCH,
            f"Reimported background is {cw}x{ch} px; expected {ow}x{oh} px. "
            "Nothing was applied. Keep exact original canvas dimensions in your editor.",
            details={
                "actual_width": cw,
                "actual_height": ch,
                "expected_width": ow,
                "expected_height": oh,
            },
        )

    protected = mask > 0
    background = ~protected
    changed = np.any(candidate_bg != current_bg, axis=2)
    changed_bg = changed & background
    changed_prot = changed & protected

    heatmap = np.zeros((oh, ow, 4), dtype=np.uint8)
    heatmap[changed_bg] = FOG_HEATMAP_BG_RGBA
    heatmap[changed_prot] = FOG_HEATMAP_PROTECTED_RGBA

    return FogReimportStats(
        width=cw,
        height=ch,
        expected_width=ow,
        expected_height=oh,
        changed_background_px=int(np.count_nonzero(changed_bg)),
        changed_protected_px=int(np.count_nonzero(changed_prot)),
        protected_px=int(np.count_nonzero(protected)),
        background_px=int(np.count_nonzero(background)),
        diff_heatmap=heatmap,
    )
