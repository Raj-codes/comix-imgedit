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


def _composite_patch_inplace(
    out: np.ndarray,
    patch: np.ndarray,
    export_rect: RectI,
    mask: np.ndarray | None = None,
    bbox: RectI | None = None,
    feather_enabled: bool = False,
    feather_radius_px: int = 0,
) -> None:
    """Apply replace-within-mask integer copy onto ``out`` in place."""
    _ = (feather_enabled, feather_radius_px)  # Phase 3 implements opt-in feathering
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
        sub_out[...] = sub_patch
    else:
        m_bool = _resolve_bbox_mask(mask, target.w, target.h, er.w, er.h, ox, oy)
        sub_out[m_bool] = sub_patch[m_bool]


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
