"""Deterministic partition generators for Comix ImgEdit (Phase 3 / V1).

All full-page/ROI splits are derived from a single uint16 ownership map so
adjacent pieces have zero gaps and zero overlaps. Randomness uses the
pure-Python ``SplitMix64`` PRNG exclusively (never Python ``random`` or
``numpy.random``). Pure Python + NumPy only: must never import Qt.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from comix_imgedit.contracts import (
    COVERAGE_RULE,
    ComixError,
    ErrorCode,
    GeneratorSpec,
    MaskSpec,
    RectI,
    SegmentKind,
    SegmentRecord,
    SegmentState,
)
from comix_imgedit.core.geometry import validate_rect
from comix_imgedit.core.hashing import mask_sha256
from comix_imgedit.core.prng import SplitMix64
from comix_imgedit.core.rasterizer import (
    flatten_cubic_bezier,
    rasterize_polygon,
    tight_bbox_from_mask,
)

GRID_ALGORITHM_VERSION = "grid_v1"
TILE_ALGORITHM_VERSION = "tile_v1"
BSP_ALGORITHM_VERSION = "bsp_v1"
JIGSAW_ALGORITHM_VERSION = "jigsaw_v1"

GeneratorResult = tuple[
    np.ndarray,
    dict[str, str],
    list[SegmentRecord],
    dict[str, np.ndarray],
    GeneratorSpec,
]


def _resolve_roi(canvas_w: int, canvas_h: int, roi: RectI | None) -> RectI:
    if canvas_w <= 0 or canvas_h <= 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Canvas dimensions must be positive, got {canvas_w}x{canvas_h}.",
        )
    if roi is None:
        return RectI(0, 0, int(canvas_w), int(canvas_h))
    return validate_rect(roi, canvas_w, canvas_h)


def _split_span_remainder(total: int, count: int) -> list[int]:
    """Decision A4: first ``total % count`` slots get ``base + 1`` pixels."""
    if count < 1 or count > total:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Cannot divide span of {total} px into {count} non-empty pieces.",
        )
    base = total // count
    rem = total % count
    return [base + 1 if i < rem else base for i in range(count)]


def _split_span_tiles(total: int, tile_size: int, *, merge_remainder: bool) -> list[int]:
    """Decision A5: fixed tiles with partial last tile or merge-into-previous."""
    if tile_size < 1:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Tile size must be >= 1 px, got {tile_size}.",
        )
    if tile_size >= total:
        return [total]
    full_count = total // tile_size
    rem = total % tile_size
    spans = [tile_size] * full_count
    if rem > 0:
        if merge_remainder and spans:
            spans[-1] += rem
        else:
            spans.append(rem)
    return spans


def _spans_to_edges(origin: int, spans: list[int]) -> list[int]:
    edges = [origin]
    cur = origin
    for s in spans:
        cur += s
        edges.append(cur)
    return edges


def _finalize_rect_partition(
    canvas_w: int,
    canvas_h: int,
    rects: list[RectI],
    *,
    start_seq: int,
    spec: GeneratorSpec,
    name_prefix: str,
) -> GeneratorResult:
    if len(rects) > 65535:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Ownership map supports at most 65,535 pieces, got {len(rects)}.",
        )
    ownership = np.zeros((canvas_h, canvas_w), dtype=np.uint16)
    id_table: dict[str, str] = {}
    segments: list[SegmentRecord] = []
    masks: dict[str, np.ndarray] = {}

    for idx, rect in enumerate(rects):
        label = idx + 1
        seg_id = f"s{start_seq + idx:04d}"
        ownership[rect.y : rect.y2, rect.x : rect.x2] = np.uint16(label)
        id_table[str(label)] = seg_id
        crop_m = np.full((rect.h, rect.w), 255, dtype=np.uint8)
        masks[seg_id] = crop_m
        area = rect.w * rect.h
        geom = {
            "type": "rect",
            "closed": True,
            "coord_space": "canonical_px",
            "rect": rect.to_dict(),
        }
        segments.append(
            SegmentRecord(
                id=seg_id,
                name=f"{name_prefix} {idx + 1}",
                kind=SegmentKind.PARTITION,
                state=SegmentState.DRAFT,
                z=idx + 1,
                bbox=rect,
                export_rect=rect,
                geometry=geom,
                mask=MaskSpec(
                    encoding="png_gray8_binary",
                    path=f"masks/{seg_id}.mask.png",
                    coverage_rule=COVERAGE_RULE,
                    area_px=area,
                    raster_sha256=mask_sha256(crop_m),
                ),
            )
        )

    return ownership, id_table, segments, masks, spec


def generate_grid_rows_cols(
    canvas_w: int,
    canvas_h: int,
    rows: int,
    cols: int,
    *,
    roi: RectI | None = None,
    start_seq: int = 1,
) -> GeneratorResult:
    """Split canvas or ROI into ``rows x cols`` rectangles using Decision A4 remainder rule."""
    bounds = _resolve_roi(canvas_w, canvas_h, roi)
    if rows < 1 or cols < 1 or rows > bounds.h or cols > bounds.w:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Grid {rows}x{cols} is invalid for region {bounds.w}x{bounds.h} px.",
        )

    col_spans = _split_span_remainder(bounds.w, cols)
    row_spans = _split_span_remainder(bounds.h, rows)
    x_edges = _spans_to_edges(bounds.x, col_spans)
    y_edges = _spans_to_edges(bounds.y, row_spans)

    rects: list[RectI] = []
    for r in range(rows):
        for c in range(cols):
            rects.append(RectI(x_edges[c], y_edges[r], col_spans[c], row_spans[r]))

    spec = GeneratorSpec(
        type="grid_rows_cols",
        seed=0,
        params={
            "rows": int(rows),
            "cols": int(cols),
            "roi": bounds.to_dict() if roi is not None else None,
        },
        algorithm_version=GRID_ALGORITHM_VERSION,
    )
    return _finalize_rect_partition(
        canvas_w, canvas_h, rects, start_seq=start_seq, spec=spec, name_prefix="Grid"
    )


def generate_grid_tiles(
    canvas_w: int,
    canvas_h: int,
    tile_w: int,
    tile_h: int,
    *,
    merge_remainder: bool = False,
    roi: RectI | None = None,
    start_seq: int = 1,
) -> GeneratorResult:
    """Split canvas or ROI into fixed tiles using Decision A5 remainder handling."""
    bounds = _resolve_roi(canvas_w, canvas_h, roi)
    col_spans = _split_span_tiles(bounds.w, tile_w, merge_remainder=merge_remainder)
    row_spans = _split_span_tiles(bounds.h, tile_h, merge_remainder=merge_remainder)
    x_edges = _spans_to_edges(bounds.x, col_spans)
    y_edges = _spans_to_edges(bounds.y, row_spans)

    rects: list[RectI] = []
    for r in range(len(row_spans)):
        for c in range(len(col_spans)):
            rects.append(RectI(x_edges[c], y_edges[r], col_spans[c], row_spans[r]))

    spec = GeneratorSpec(
        type="grid_tiles",
        seed=0,
        params={
            "tile_w": int(tile_w),
            "tile_h": int(tile_h),
            "merge_remainder": bool(merge_remainder),
            "roi": bounds.to_dict() if roi is not None else None,
        },
        algorithm_version=TILE_ALGORITHM_VERSION,
    )
    return _finalize_rect_partition(
        canvas_w, canvas_h, rects, start_seq=start_seq, spec=spec, name_prefix="Tile"
    )


def generate_bsp_rects(
    canvas_w: int,
    canvas_h: int,
    target_pieces: int,
    seed: int,
    *,
    min_size: int = 32,
    max_size: int | None = None,
    roi: RectI | None = None,
    start_seq: int = 1,
) -> GeneratorResult:
    """Seeded guillotine/BSP rectangle partition with SplitMix64 determinism."""
    bounds = _resolve_roi(canvas_w, canvas_h, roi)
    if target_pieces < 1:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"target_pieces must be >= 1, got {target_pieces}.",
        )
    if min_size < 1:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"min_size must be >= 1, got {min_size}.",
        )
    if max_size is not None and max_size < min_size:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"max_size ({max_size}) must be >= min_size ({min_size}).",
        )

    rng = SplitMix64(seed)
    leaves: list[RectI] = [bounds]

    def _can_split_x(r: RectI) -> bool:
        return r.w >= 2 * min_size

    def _can_split_y(r: RectI) -> bool:
        return r.h >= 2 * min_size

    def _split_rect(r: RectI, axis: str) -> tuple[RectI, RectI]:
        if axis == "x":
            lo = r.x + min_size
            hi = r.x2 - min_size
            # Slightly bias toward balanced cuts while staying strictly deterministic
            if max_size is not None and r.w > max_size:
                lo_bal = max(lo, r.x2 - max_size)
                hi_bal = min(hi, r.x + max_size)
                if lo_bal <= hi_bal:
                    lo, hi = lo_bal, hi_bal
            cut = rng.randint(lo, hi)
            return RectI(r.x, r.y, cut - r.x, r.h), RectI(cut, r.y, r.x2 - cut, r.h)
        lo = r.y + min_size
        hi = r.y2 - min_size
        if max_size is not None and r.h > max_size:
            lo_bal = max(lo, r.y2 - max_size)
            hi_bal = min(hi, r.y + max_size)
            if lo_bal <= hi_bal:
                lo, hi = lo_bal, hi_bal
        cut = rng.randint(lo, hi)
        return RectI(r.x, r.y, r.w, cut - r.y), RectI(r.x, cut, r.w, r.y2 - cut)

    # First ensure max_size constraint is enforced when feasible
    if max_size is not None:
        queue: deque[RectI] = deque(leaves)
        enforced: list[RectI] = []
        while queue:
            cur = queue.popleft()
            oversized_x = cur.w > max_size and _can_split_x(cur)
            oversized_y = cur.h > max_size and _can_split_y(cur)
            if oversized_x or oversized_y:
                if oversized_x and oversized_y:
                    axis = "x" if cur.w >= cur.h else "y"
                else:
                    axis = "x" if oversized_x else "y"
                a, b = _split_rect(cur, axis)
                queue.append(a)
                queue.append(b)
            else:
                enforced.append(cur)
        leaves = enforced

    # Then split until target_pieces reached or no rectangle can split further
    while len(leaves) < target_pieces:
        splittable = [
            i for i, r in enumerate(leaves) if _can_split_x(r) or _can_split_y(r)
        ]
        if not splittable:
            break
        # Pick randomly among the largest splittable rectangles for well-proportioned pieces
        splittable.sort(key=lambda i: (-leaves[i].area, leaves[i].y, leaves[i].x))
        pool_n = min(len(splittable), max(1, (len(splittable) + 1) // 2))
        pick_idx = splittable[rng.randint(0, pool_n - 1)]
        rect = leaves.pop(pick_idx)
        cx = _can_split_x(rect)
        cy = _can_split_y(rect)
        if cx and cy:
            if rect.w > rect.h * 1.25:
                axis = "x"
            elif rect.h > rect.w * 1.25:
                axis = "y"
            else:
                axis = "x" if rng.randint(0, 1) == 0 else "y"
        else:
            axis = "x" if cx else "y"
        a, b = _split_rect(rect, axis)
        leaves.append(a)
        leaves.append(b)

    leaves.sort(key=lambda r: (r.y, r.x))
    spec = GeneratorSpec(
        type="bsp_rects",
        seed=int(seed),
        params={
            "target_pieces": int(target_pieces),
            "min_size": int(min_size),
            "max_size": int(max_size) if max_size is not None else None,
            "roi": bounds.to_dict() if roi is not None else None,
        },
        algorithm_version=BSP_ALGORITHM_VERSION,
    )
    return _finalize_rect_partition(
        canvas_w, canvas_h, leaves, start_seq=start_seq, spec=spec, name_prefix="BSP"
    )


def _make_jigsaw_edge_beziers(
    p0: tuple[float, float],
    p1: tuple[float, float],
    rng: SplitMix64,
    tab_ratio: float,
) -> tuple[
    list[tuple[float, float, float, float, float, float]],
    list[tuple[float, float]],
]:
    """Build 3 cubic Bezier segments forming a classic puzzle tab between ``p0`` and ``p1``.

    Returns ``(cubic_commands, flattened_polyline)`` where ``flattened_polyline`` starts
    at ``p0`` and ends strictly at ``p1``. Adjacent pieces reuse the exact reversed
    polyline so canonicalized top-left scanline rasterization yields complementary masks.
    """
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    length = float(np.hypot(dx, dy))
    ux, uy = dx / length, dy / length
    # Unit normal perpendicular to edge
    nx, ny = -uy, ux

    sign = 1.0 if rng.randint(0, 1) == 0 else -1.0
    jitter = (rng.next_float() - 0.5) * 0.06  # subtle deterministic tab-center offset
    center_t = 0.5 + jitter
    neck_half = 0.085
    head_half = 0.145
    depth = tab_ratio * length * sign

    def _pt(t: float, n_off: float) -> tuple[float, float]:
        return (x0 + dx * t + nx * n_off, y0 + dy * t + ny * n_off)

    t_neck_a = center_t - neck_half
    t_neck_b = center_t + neck_half
    t_head_a = center_t - head_half
    t_head_b = center_t + head_half

    # Segment 1: straight-ish approach to tab neck
    s1_c1 = _pt(t_neck_a * 0.65, 0.0)
    s1_c2 = _pt(t_neck_a + 0.02, depth * 0.08)
    s1_end = _pt(t_neck_a, depth * 0.25)

    # Segment 2: rounded bulb head
    s2_c1 = _pt(t_head_a, depth * 0.95)
    s2_c2 = _pt(t_head_b, depth * 0.95)
    s2_end = _pt(t_neck_b, depth * 0.25)

    # Segment 3: return to corner p1
    s3_c1 = _pt(t_neck_b - 0.02, depth * 0.08)
    s3_c2 = _pt(t_neck_b + (1.0 - t_neck_b) * 0.35, 0.0)
    s3_end = p1

    cubics = [
        (s1_c1[0], s1_c1[1], s1_c2[0], s1_c2[1], s1_end[0], s1_end[1]),
        (s2_c1[0], s2_c1[1], s2_c2[0], s2_c2[1], s2_end[0], s2_end[1]),
        (s3_c1[0], s3_c1[1], s3_c2[0], s3_c2[1], s3_end[0], s3_end[1]),
    ]

    poly: list[tuple[float, float]] = [p0]
    cur = p0
    for c1x, c1y, c2x, c2y, ex, ey in cubics:
        pts = flatten_cubic_bezier(cur, (c1x, c1y), (c2x, c2y), (ex, ey))
        # Avoid duplicate start point between joined Beziers
        if len(pts) > 1 and pts[0] == poly[-1]:
            poly.extend(pts[1:])
        else:
            poly.extend(pts)
        cur = (ex, ey)
    poly[-1] = p1
    # Keep unit vectors referenced for clarity? Already used above.
    _ = (ux, uy)
    return cubics, poly


def _reverse_cubics(
    p0: tuple[float, float],
    cubics: list[tuple[float, float, float, float, float, float]],
) -> list[tuple[float, float, float, float, float, float]]:
    rev: list[tuple[float, float, float, float, float, float]] = []
    cur = p0
    segments_with_start = []
    for c in cubics:
        segments_with_start.append((cur, c))
        cur = (c[4], c[5])
    for start, (c1x, c1y, c2x, c2y, _ex, _ey) in reversed(segments_with_start):
        rev.append((c2x, c2y, c1x, c1y, start[0], start[1]))
    return rev


def generate_jigsaw_grid(
    canvas_w: int,
    canvas_h: int,
    rows: int,
    cols: int,
    seed: int,
    *,
    tab_ratio: float = 0.22,
    roi: RectI | None = None,
    start_seq: int = 1,
) -> GeneratorResult:
    """Seeded jigsaw grid whose shared cubic Bezier edges yield exact complementary masks."""
    bounds = _resolve_roi(canvas_w, canvas_h, roi)
    if rows < 1 or cols < 1 or rows > bounds.h or cols > bounds.w:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Jigsaw grid {rows}x{cols} is invalid for region {bounds.w}x{bounds.h} px.",
        )
    if tab_ratio < 0.0 or tab_ratio > 0.45:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"tab_ratio must be in [0.0, 0.45], got {tab_ratio}.",
        )
    if rows * cols > 65535:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Ownership map supports at most 65,535 pieces, got {rows * cols}.",
        )

    col_spans = _split_span_remainder(bounds.w, cols)
    row_spans = _split_span_remainder(bounds.h, rows)
    x_edges = _spans_to_edges(bounds.x, col_spans)
    y_edges = _spans_to_edges(bounds.y, row_spans)

    rng = SplitMix64(seed)

    # Precompute shared horizontal edges: h_edges[r][c] goes left->right for boundary y_edges[r]
    h_cubics: dict[tuple[int, int], list[tuple[float, float, float, float, float, float]]] = {}
    h_polys: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for r in range(rows + 1):
        for c in range(cols):
            p0 = (float(x_edges[c]), float(y_edges[r]))
            p1 = (float(x_edges[c + 1]), float(y_edges[r]))
            if r == 0 or r == rows or tab_ratio == 0.0:
                h_cubics[(r, c)] = []
                h_polys[(r, c)] = [p0, p1]
            else:
                cubics, poly = _make_jigsaw_edge_beziers(p0, p1, rng, tab_ratio)
                h_cubics[(r, c)] = cubics
                h_polys[(r, c)] = poly

    # Precompute shared vertical edges: v_edges[r][c] goes top->bottom for boundary x_edges[c]
    v_cubics: dict[tuple[int, int], list[tuple[float, float, float, float, float, float]]] = {}
    v_polys: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for r in range(rows):
        for c in range(cols + 1):
            p0 = (float(x_edges[c]), float(y_edges[r]))
            p1 = (float(x_edges[c]), float(y_edges[r + 1]))
            if c == 0 or c == cols or tab_ratio == 0.0:
                v_cubics[(r, c)] = []
                v_polys[(r, c)] = [p0, p1]
            else:
                cubics, poly = _make_jigsaw_edge_beziers(p0, p1, rng, tab_ratio)
                v_cubics[(r, c)] = cubics
                v_polys[(r, c)] = poly

    ownership = np.zeros((canvas_h, canvas_w), dtype=np.uint16)
    id_table: dict[str, str] = {}
    segments: list[SegmentRecord] = []
    masks: dict[str, np.ndarray] = {}

    idx = 0
    for r in range(rows):
        for c in range(cols):
            label = idx + 1
            seg_id = f"s{start_seq + idx:04d}"

            # Clockwise closed loop: top (L->R), right (T->B), bottom (R->L), left (B->T)
            top_p = h_polys[(r, c)]
            right_p = v_polys[(r, c + 1)]
            bot_p = list(reversed(h_polys[(r + 1, c)]))
            left_p = list(reversed(v_polys[(r, c)]))

            loop_pts: list[tuple[float, float]] = list(top_p)
            loop_pts.extend(right_p[1:])
            loop_pts.extend(bot_p[1:])
            loop_pts.extend(left_p[1:-1])

            # Build SVG-style editable path commands matching the exact same edges
            tl = (float(x_edges[c]), float(y_edges[r]))
            tr = (float(x_edges[c + 1]), float(y_edges[r]))
            br = (float(x_edges[c + 1]), float(y_edges[r + 1]))
            bl = (float(x_edges[c]), float(y_edges[r + 1]))
            cmds: list[list[object]] = [["M", tl[0], tl[1]]]
            if h_cubics[(r, c)]:
                for cub in h_cubics[(r, c)]:
                    cmds.append(["C", *cub])
            else:
                cmds.append(["L", tr[0], tr[1]])
            if v_cubics[(r, c + 1)]:
                for cub in v_cubics[(r, c + 1)]:
                    cmds.append(["C", *cub])
            else:
                cmds.append(["L", br[0], br[1]])
            if h_cubics[(r + 1, c)]:
                for cub in _reverse_cubics(bl, h_cubics[(r + 1, c)]):
                    cmds.append(["C", *cub])
            else:
                cmds.append(["L", bl[0], bl[1]])
            if v_cubics[(r, c)]:
                for cub in _reverse_cubics(tl, v_cubics[(r, c)]):
                    cmds.append(["C", *cub])
            else:
                cmds.append(["L", tl[0], tl[1]])
            cmds.append(["Z"])

            full_mask = rasterize_polygon([loop_pts], canvas_w, canvas_h)
            bbox, crop_m = tight_bbox_from_mask(full_mask)
            m_bool = crop_m > 0
            ownership[bbox.y : bbox.y2, bbox.x : bbox.x2][m_bool] = np.uint16(label)
            id_table[str(label)] = seg_id
            masks[seg_id] = crop_m
            area = int(np.count_nonzero(m_bool))

            segments.append(
                SegmentRecord(
                    id=seg_id,
                    name=f"Jigsaw r{r + 1}c{c + 1}",
                    kind=SegmentKind.PARTITION,
                    state=SegmentState.DRAFT,
                    z=idx + 1,
                    bbox=bbox,
                    export_rect=bbox,
                    geometry={
                        "type": "path",
                        "closed": True,
                        "fill_rule": "nonzero",
                        "coord_space": "canonical_px",
                        "commands": cmds,
                    },
                    mask=MaskSpec(
                        encoding="png_gray8_binary",
                        path=f"masks/{seg_id}.mask.png",
                        coverage_rule=COVERAGE_RULE,
                        area_px=area,
                        raster_sha256=mask_sha256(crop_m),
                    ),
                )
            )
            idx += 1

    spec = GeneratorSpec(
        type="jigsaw_grid",
        seed=int(seed),
        params={
            "rows": int(rows),
            "cols": int(cols),
            "tab_ratio": float(tab_ratio),
            "roi": bounds.to_dict() if roi is not None else None,
        },
        algorithm_version=JIGSAW_ALGORITHM_VERSION,
    )
    return ownership, id_table, segments, masks, spec
