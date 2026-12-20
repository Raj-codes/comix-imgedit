"""Pixel-exact patch extraction, diff preview statistics, and replace-within-mask compositing.

Pure Python + NumPy only: must never import Qt.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from comix_imgedit.contracts import (
    ComixError,
    EqualityMode,
    ErrorCode,
    RectI,
    ReplacePreviewStats,
    SegmentRecord,
)
from comix_imgedit.core.geometry import (
    clamp_rect,
    rect_edge_snap_targets,
    snap_drag_rect,
    snap_point_floor,
    validate_rect,
)
from comix_imgedit.core.hashing import (
    mask_sha256,
    ownership_sha256,
    raster_sha256,
    rasters_equal,
    validate_mask8_array,
    validate_rgba8_array,
)

# RGBA overlay colors for Replace review diff heatmap
HEATMAP_INSIDE_RGBA: tuple[int, int, int, int] = (255, 80, 60, 180)
HEATMAP_OUTSIDE_RGBA: tuple[int, int, int, int] = (255, 220, 40, 140)


def _validate_bbox_in_export_rect(bbox: RectI, export_rect: RectI) -> tuple[int, int]:
    """Validate that ``bbox`` has positive area and lies inside ``export_rect``."""
    if bbox.w <= 0 or bbox.h <= 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"bbox must have positive width and height, got {bbox.w}x{bbox.h}.",
            details={"bbox": bbox.to_dict(), "export_rect": export_rect.to_dict()},
        )
    if (
        bbox.x < export_rect.x
        or bbox.y < export_rect.y
        or bbox.x2 > export_rect.x2
        or bbox.y2 > export_rect.y2
    ):
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"bbox ({bbox.x}, {bbox.y}, {bbox.w}, {bbox.h}) must lie within "
            f"export_rect ({export_rect.x}, {export_rect.y}, {export_rect.w}, {export_rect.h}).",
            details={"bbox": bbox.to_dict(), "export_rect": export_rect.to_dict()},
        )
    return (bbox.x - export_rect.x, bbox.y - export_rect.y)


def _resolve_bbox_mask(
    mask: np.ndarray,
    target_w: int,
    target_h: int,
    export_w: int,
    export_h: int,
    ox: int,
    oy: int,
) -> np.ndarray:
    """Resolve a binary boolean mask over ``(target_h, target_w)``."""
    validate_mask8_array(mask, "mask")
    mh, mw = mask.shape
    if (mh, mw) == (target_h, target_w):
        return mask > 0
    if (mh, mw) == (export_h, export_w):
        return mask[oy : oy + target_h, ox : ox + target_w] > 0
    raise ComixError(
        ErrorCode.E_SIZE_MISMATCH,
        f"Mask size {mw}x{mh} px does not match expected {target_w}x{target_h} px "
        f"(or export_rect {export_w}x{export_h} px).",
        details={
            "actual_width": mw,
            "actual_height": mh,
            "expected_width": target_w,
            "expected_height": target_h,
        },
    )


def extract_patch(
    base: np.ndarray,
    export_rect: RectI,
    mask: np.ndarray | None = None,
    bbox: RectI | None = None,
) -> np.ndarray:
    """Extract an exact integer RGBA8 slice ``base[y:y+h, x:x+w].copy()``.

    When ``mask`` is provided:
    - Pixels where ``mask > 0`` keep their exact 4-channel RGBA values (alpha is never multiplied).
    - Pixels inside ``bbox`` where ``mask == 0`` are zeroed to ``(0, 0, 0, 0)``.
    - Outer context-margin pixels (when ``bbox != export_rect``) preserve source RGBA.
    """
    validate_rgba8_array(base, "base")
    canvas_h, canvas_w = base.shape[:2]
    er = validate_rect(export_rect, canvas_w, canvas_h)

    if bbox is not None:
        bb = validate_rect(bbox, canvas_w, canvas_h)
        ox, oy = _validate_bbox_in_export_rect(bb, er)
    else:
        bb = er
        ox, oy = 0, 0

    patch = np.ascontiguousarray(base[er.y : er.y2, er.x : er.x2].copy())
    if mask is not None:
        m_bool = _resolve_bbox_mask(mask, bb.w, bb.h, er.w, er.h, ox, oy)
        sub = patch[oy : oy + bb.h, ox : ox + bb.w]
        sub[~m_bool] = 0
    return patch


def compute_replace_stats(
    original: np.ndarray,
    replacement: np.ndarray,
    mask: np.ndarray | None = None,
    bbox: RectI | None = None,
    export_rect: RectI | None = None,
) -> ReplacePreviewStats:
    """Validate replacement dimensions and compute strict 4-channel diff stats + RGBA heatmap."""
    validate_rgba8_array(original, "original")
    validate_rgba8_array(replacement, "replacement")

    eh, ew = original.shape[:2]
    rh, rw = replacement.shape[:2]
    if (rh, rw) != (eh, ew):
        raise ComixError(
            ErrorCode.E_SIZE_MISMATCH,
            f"Replacement is {rw}x{rh} px; expected {ew}x{eh} px.",
            details={
                "actual_width": rw,
                "actual_height": rh,
                "expected_width": ew,
                "expected_height": eh,
            },
        )

    if export_rect is not None:
        if export_rect.w != ew or export_rect.h != eh:
            raise ComixError(
                ErrorCode.E_SIZE_MISMATCH,
                f"export_rect is {export_rect.w}x{export_rect.h} px; expected {ew}x{eh} px.",
                details={
                    "actual_width": export_rect.w,
                    "actual_height": export_rect.h,
                    "expected_width": ew,
                    "expected_height": eh,
                },
            )

    if bbox is not None and export_rect is not None:
        ox, oy = _validate_bbox_in_export_rect(bbox, export_rect)
        if mask is None:
            m_full = np.zeros((eh, ew), dtype=bool)
            m_full[oy : oy + bbox.h, ox : ox + bbox.w] = True
        else:
            m_sub = _resolve_bbox_mask(mask, bbox.w, bbox.h, ew, eh, ox, oy)
            m_full = np.zeros((eh, ew), dtype=bool)
            m_full[oy : oy + bbox.h, ox : ox + bbox.w] = m_sub
    else:
        if mask is None:
            m_full = np.ones((eh, ew), dtype=bool)
        else:
            m_full = _resolve_bbox_mask(mask, ew, eh, ew, eh, 0, 0)

    changed = np.any(original != replacement, axis=2)
    inside_diff = changed & m_full
    outside_diff = changed & (~m_full)

    heatmap = np.zeros((eh, ew, 4), dtype=np.uint8)
    heatmap[inside_diff] = HEATMAP_INSIDE_RGBA
    heatmap[outside_diff] = HEATMAP_OUTSIDE_RGBA

    return ReplacePreviewStats(
        changed_inside_mask=int(np.count_nonzero(inside_diff)),
        changed_outside_mask=int(np.count_nonzero(outside_diff)),
        total_mask_pixels=int(np.count_nonzero(m_full)),
        width=rw,
        height=rh,
        expected_width=ew,
        expected_height=eh,
        diff_heatmap=heatmap,
    )


def compute_context_export_rect(
    bbox: RectI,
    margin_px: int,
    canvas_w: int,
    canvas_h: int,
) -> RectI:
    """Expand ``bbox`` by ``margin_px`` on all sides, clamped strictly to ``[0, W] x [0, H]``."""
    if margin_px < 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Context margin must be >= 0 px, got {margin_px}.",
        )
    bb = validate_rect(bbox, canvas_w, canvas_h)
    if margin_px == 0:
        return bb
    x0 = max(0, bb.x - int(margin_px))
    y0 = max(0, bb.y - int(margin_px))
    x1 = min(canvas_w, bb.x2 + int(margin_px))
    y1 = min(canvas_h, bb.y2 + int(margin_px))
    return RectI(x0, y0, x1 - x0, y1 - y0)


def compute_feather_alpha(binary_mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Compute an 8-bit feather mask strictly inside ``binary_mask > 0``.

    Pure NumPy chamfer/Manhattan-seeded Euclidean distance transform:
    - Every pixel where ``binary_mask == 0`` is guaranteed ``0``.
    - Interior pixels at distance >= ``radius_px`` from outside are guaranteed ``255``.
    """
    validate_mask8_array(binary_mask, "binary_mask")
    inside = binary_mask > 0
    if radius_px <= 0 or not np.any(inside):
        return np.where(inside, np.uint8(255), np.uint8(0)).astype(np.uint8)

    h, w = inside.shape
    # Pad by 1 False pixel so bbox edges touching the mask boundary have distance 1
    inf = float(radius_px + 2)
    dist = np.where(np.pad(inside, 1, constant_values=False), inf, 0.0).astype(np.float32)

    # Exact-feeling two-pass 3-4 chamfer distance (fast in pure NumPy)
    d_orth = 1.0
    d_diag = float(np.sqrt(2.0))
    for _ in range(1):
        for y in range(1, h + 1):
            row = dist[y]
            prev_row = dist[y - 1]
            # Vectorized vertical/diagonal update from row above
            cand = np.minimum(prev_row[1 : w + 1] + d_orth, prev_row[0:w] + d_diag)
            cand = np.minimum(cand, prev_row[2 : w + 2] + d_diag)
            np.minimum(row[1 : w + 1], cand, out=row[1 : w + 1])
            # Left-to-right horizontal propagation (exact, fast on 1D)
            for x in range(1, w + 1):
                left = row[x - 1] + d_orth
                if left < row[x]:
                    row[x] = left
        for y in range(h, 0, -1):
            row = dist[y]
            next_row = dist[y + 1]
            cand = np.minimum(next_row[1 : w + 1] + d_orth, next_row[0:w] + d_diag)
            cand = np.minimum(cand, next_row[2 : w + 2] + d_diag)
            np.minimum(row[1 : w + 1], cand, out=row[1 : w + 1])
            for x in range(w, 0, -1):
                right = row[x + 1] + d_orth
                if right < row[x]:
                    row[x] = right

    inner = dist[1 : h + 1, 1 : w + 1]
    # Scale strictly in [0, 1] inside the mask; outside remains strictly 0
    alpha_f = np.clip((inner - 0.5) / float(radius_px), 0.0, 1.0)
    alpha_u8 = np.floor(alpha_f * 255.0 + 0.5).astype(np.uint8)
    alpha_u8[~inside] = 0
    return alpha_u8


def _composite_patch_inplace(
    out: np.ndarray,
    patch: np.ndarray,
    export_rect: RectI,
    mask: np.ndarray | None = None,
    bbox: RectI | None = None,
    feather_enabled: bool = False,
    feather_radius_px: int = 0,
) -> None:
    """Apply replace-within-mask integer copy (or opt-in premultiplied feather blend)."""
    validate_rgba8_array(patch, "patch")
    canvas_h, canvas_w = out.shape[:2]
    er = validate_rect(export_rect, canvas_w, canvas_h)

    ph, pw = patch.shape[:2]
    if (ph, pw) != (er.h, er.w):
        raise ComixError(
            ErrorCode.E_SIZE_MISMATCH,
            f"Patch is {pw}x{ph} px; expected {er.w}x{er.h} px.",
            details={
                "actual_width": pw,
                "actual_height": ph,
                "expected_width": er.w,
                "expected_height": er.h,
            },
        )

    if bbox is not None:
        target = validate_rect(bbox, canvas_w, canvas_h)
        ox, oy = _validate_bbox_in_export_rect(target, er)
    else:
        target = er
        ox, oy = 0, 0

    sub_patch = patch[oy : oy + target.h, ox : ox + target.w]
    sub_out = out[target.y : target.y2, target.x : target.x2]

    if mask is None:
        if not (feather_enabled and feather_radius_px > 0):
            sub_out[...] = sub_patch
            return
        m_bool = np.ones((target.h, target.w), dtype=bool)
    else:
        m_bool = _resolve_bbox_mask(mask, target.w, target.h, er.w, er.h, ox, oy)

    if not (feather_enabled and feather_radius_px > 0):
        sub_out[m_bool] = sub_patch[m_bool]
        return

    # Opt-in patch-mode feather: premultiplied float32 blend strictly inside binary mask
    bin_u8 = np.where(m_bool, np.uint8(255), np.uint8(0)).astype(np.uint8)
    m_u8 = compute_feather_alpha(bin_u8, int(feather_radius_px))

    # Short-circuit m == 255 (exact copy) and m == 0 (leave base untouched)
    full_copy = m_u8 == 255
    sub_out[full_copy] = sub_patch[full_copy]

    blend = (m_u8 > 0) & (m_u8 < 255)
    if np.any(blend):
        m_f = (m_u8[blend].astype(np.float32) / np.float32(255.0))[:, None]
        one_m = np.float32(1.0) - m_f
        p_px = sub_patch[blend].astype(np.float32)
        b_px = sub_out[blend].astype(np.float32)
        pa = p_px[:, 3:4] / np.float32(255.0)
        ba = b_px[:, 3:4] / np.float32(255.0)

        out_a = pa * m_f + ba * one_m
        num_rgb = p_px[:, :3] * pa * m_f + b_px[:, :3] * ba * one_m
        out_rgb = np.zeros_like(num_rgb)
        nz = out_a[:, 0] > 0.0
        out_rgb[nz] = num_rgb[nz] / out_a[nz]

        blended = np.empty_like(p_px)
        blended[:, :3] = np.clip(np.floor(out_rgb + np.float32(0.5)), 0.0, 255.0)
        blended[:, 3:4] = np.clip(np.floor(out_a * np.float32(255.0) + np.float32(0.5)), 0.0, 255.0)
        sub_out[blend] = blended.astype(np.uint8)


def composite_patch(
    canvas: np.ndarray,
    patch: np.ndarray,
    export_rect: RectI,
    mask: np.ndarray | None = None,
    bbox: RectI | None = None,
    feather_enabled: bool = False,
    feather_radius_px: int = 0,
) -> np.ndarray:
    """Return a new canvas raster with ``patch`` composited using replace-within-mask copy."""
    validate_rgba8_array(canvas, "canvas")
    out = np.ascontiguousarray(canvas.copy())
    _composite_patch_inplace(
        out,
        patch,
        export_rect,
        mask=mask,
        bbox=bbox,
        feather_enabled=feather_enabled,
        feather_radius_px=feather_radius_px,
    )
    return out


def composite_all(
    base: np.ndarray,
    segments: list[SegmentRecord],
    patches: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
) -> np.ndarray:
    """Composite all edited segments (``content.current is not None``) in ascending ``(z, id)``."""
    validate_rgba8_array(base, "base")
    out = np.ascontiguousarray(base.copy())
    active = [seg for seg in segments if seg.content.current is not None and seg.id in patches]
    active.sort(key=lambda seg: (seg.z, seg.id))
    for seg in active:
        _composite_patch_inplace(
            out,
            patches[seg.id],
            seg.export_rect,
            mask=masks.get(seg.id),
            bbox=seg.bbox,
            feather_enabled=seg.feather.enabled,
            feather_radius_px=seg.feather.radius_px,
        )
    return out


class Engine:
    """Authoritative pure-NumPy pixel engine implementing ``EngineProtocol``."""

    def validate_rect(self, rect: RectI, canvas_w: int, canvas_h: int) -> RectI:
        return validate_rect(rect, canvas_w, canvas_h)

    def clamp_rect(self, rect: RectI, canvas_w: int, canvas_h: int) -> RectI:
        return clamp_rect(rect, canvas_w, canvas_h)

    def snap_point_floor(self, x: float, y: float) -> tuple[int, int]:
        return snap_point_floor(x, y)

    def snap_drag_rect(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        canvas_w: int,
        canvas_h: int,
    ) -> RectI:
        return snap_drag_rect(x0, y0, x1, y1, canvas_w, canvas_h)

    def rect_edge_snap_targets(
        self,
        segments: Iterable[SegmentRecord | RectI],
        exclude_id: str | None = None,
    ) -> tuple[list[int], list[int]]:
        return rect_edge_snap_targets(segments, exclude_id=exclude_id)

    def raster_sha256(self, raster: np.ndarray) -> str:
        return raster_sha256(raster)

    def mask_sha256(self, mask: np.ndarray) -> str:
        return mask_sha256(mask)

    def ownership_sha256(self, ownership: np.ndarray) -> str:
        return ownership_sha256(ownership)

    def rasters_equal(
        self,
        a: np.ndarray,
        b: np.ndarray,
        mode: EqualityMode = "strict",
    ) -> bool:
        return rasters_equal(a, b, mode=mode)

    def extract_patch(
        self,
        base: np.ndarray,
        export_rect: RectI,
        mask: np.ndarray | None = None,
        bbox: RectI | None = None,
    ) -> np.ndarray:
        return extract_patch(base, export_rect, mask=mask, bbox=bbox)

    def compute_replace_stats(
        self,
        original: np.ndarray,
        replacement: np.ndarray,
        mask: np.ndarray | None = None,
        bbox: RectI | None = None,
        export_rect: RectI | None = None,
    ) -> ReplacePreviewStats:
        return compute_replace_stats(
            original,
            replacement,
            mask=mask,
            bbox=bbox,
            export_rect=export_rect,
        )

    def composite_patch(
        self,
        canvas: np.ndarray,
        patch: np.ndarray,
        export_rect: RectI,
        mask: np.ndarray | None = None,
        bbox: RectI | None = None,
        feather_enabled: bool = False,
        feather_radius_px: int = 0,
    ) -> np.ndarray:
        return composite_patch(
            canvas,
            patch,
            export_rect,
            mask=mask,
            bbox=bbox,
            feather_enabled=feather_enabled,
            feather_radius_px=feather_radius_px,
        )

    def composite_all(
        self,
        base: np.ndarray,
        segments: list[SegmentRecord],
        patches: dict[str, np.ndarray],
        masks: dict[str, np.ndarray],
    ) -> np.ndarray:
        return composite_all(base, segments, patches, masks)

    def compute_context_export_rect(
        self,
        bbox: RectI,
        margin_px: int,
        canvas_w: int,
        canvas_h: int,
    ) -> RectI:
        return compute_context_export_rect(bbox, margin_px, canvas_w, canvas_h)

    def compute_feather_alpha(self, binary_mask: np.ndarray, radius_px: int) -> np.ndarray:
        return compute_feather_alpha(binary_mask, radius_px)
