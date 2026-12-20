"""Partition pixel ownership maps (16-bit labels) and base-free canvas reconstruction.

Pure Python + NumPy only: must never import Qt.
"""

from __future__ import annotations

import numpy as np

from comix_imgedit.contracts import (
    ComixError,
    CoverageReport,
    ErrorCode,
    RectI,
    SegmentRecord,
)
from comix_imgedit.core.compositor import _validate_bbox_in_export_rect
from comix_imgedit.core.geometry import _validate_canvas_dims, validate_rect
from comix_imgedit.core.hashing import (
    validate_mask8_array,
    validate_ownership16_array,
    validate_rgba8_array,
)

MAX_OWNERSHIP_SEGMENTS = 65535


def build_ownership_map(
    canvas_w: int,
    canvas_h: int,
    segment_masks: list[tuple[str, np.ndarray, RectI]],
) -> tuple[np.ndarray, dict[str, str]]:
    """Build a ``(canvas_h, canvas_w)`` ``uint16`` ownership map and ``label -> segment_id`` table.

    Label ``0`` denotes unowned pixels; labels ``1..N`` map to ``segment_id`` under string keys
    ``"1".."N"`` matching ``manifest.v1.schema.json``.
    """
    cw, ch = _validate_canvas_dims(canvas_w, canvas_h)
    if len(segment_masks) > MAX_OWNERSHIP_SEGMENTS:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Ownership map supports at most {MAX_OWNERSHIP_SEGMENTS} segments, "
            f"got {len(segment_masks)}.",
        )

    ownership = np.zeros((ch, cw), dtype=np.uint16)
    id_table: dict[str, str] = {}
    seen_ids: set[str] = set()

    for label, (seg_id, mask, bbox) in enumerate(segment_masks, start=1):
        if not isinstance(seg_id, str) or not seg_id:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Segment ID must be a non-empty string, got {seg_id!r}.",
            )
        if seg_id in seen_ids:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Duplicate segment ID {seg_id!r} in ownership map inputs.",
                details={"segment_id": seg_id},
            )
        seen_ids.add(seg_id)

        bb = validate_rect(bbox, cw, ch)
        validate_mask8_array(mask, f"mask[{seg_id}]")
        if mask.shape == (bb.h, bb.w):
            m_bool = mask > 0
        elif mask.shape == (ch, cw):
            m_bool = mask[bb.y : bb.y2, bb.x : bb.x2] > 0
        else:
            raise ComixError(
                ErrorCode.E_SIZE_MISMATCH,
                f"Mask for segment {seg_id} has shape {mask.shape[1]}x{mask.shape[0]} px; "
                f"expected bbox {bb.w}x{bb.h} px.",
                details={
                    "segment_id": seg_id,
                    "actual_width": int(mask.shape[1]),
                    "actual_height": int(mask.shape[0]),
                    "expected_width": bb.w,
                    "expected_height": bb.h,
                },
            )

        sub_own = ownership[bb.y : bb.y2, bb.x : bb.x2]
        sub_own[m_bool] = np.uint16(label)
        id_table[str(label)] = seg_id

    return np.ascontiguousarray(ownership, dtype=np.uint16), id_table


def validate_ownership_coverage(
    ownership: np.ndarray,
    expected_ids: list[str] | None = None,
) -> tuple[bool, int]:
    """Check whether ``ownership > 0`` everywhere (and matches ``expected_ids`` if provided).

    Returns ``(complete, unowned_px)`` where ``unowned_px`` is the number of zero-label pixels.
    """
    validate_ownership16_array(ownership, "ownership")
    unowned_px = int(np.count_nonzero(ownership == 0))
    if expected_ids is None:
        return (unowned_px == 0, unowned_px)

    if len(expected_ids) == 0:
        return (False, unowned_px)

    if all(isinstance(s, str) and s.isdigit() for s in expected_ids):
        expected_labels = {int(s) for s in expected_ids}
    else:
        expected_labels = set(range(1, len(expected_ids) + 1))

    present_labels = {int(v) for v in np.unique(ownership).tolist() if int(v) != 0}
    complete = (unowned_px == 0) and (present_labels == expected_labels)
    return (complete, unowned_px)


def extract_masks_from_ownership(
    ownership: np.ndarray,
    id_table: dict[str, str],
) -> dict[str, tuple[RectI, np.ndarray]]:
    """Derive tight ``(bbox, binary_mask)`` per segment ID from a 16-bit ownership map.

    Each pixel belongs to at most one label (``ownership == label``), guaranteeing strictly
    disjoint masks whose boolean sum equals ``1`` everywhere when ``ownership`` contains no zeros.
    """
    validate_ownership16_array(ownership, "ownership")
    result: dict[str, tuple[RectI, np.ndarray]] = {}

    for raw_label, seg_id in id_table.items():
        try:
            label = int(raw_label)
        except (TypeError, ValueError) as exc:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Ownership id_table key must be an integer label, got {raw_label!r}.",
            ) from exc

        if label <= 0 or label > MAX_OWNERSHIP_SEGMENTS:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Ownership label must be in 1..{MAX_OWNERSHIP_SEGMENTS}, got {label}.",
            )

        ys, xs = np.nonzero(ownership == np.uint16(label))
        if ys.size == 0:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Segment {seg_id!r} (label {label}) owns zero pixels in ownership map.",
                details={"segment_id": seg_id, "label": label},
            )

        x0 = int(xs.min())
        x1 = int(xs.max()) + 1
        y0 = int(ys.min())
        y1 = int(ys.max()) + 1
        bbox = RectI(x=x0, y=y0, w=x1 - x0, h=y1 - y0)
        cropped = np.where(
            ownership[y0:y1, x0:x1] == np.uint16(label),
            np.uint8(255),
            np.uint8(0),
        )
        result[seg_id] = (bbox, np.ascontiguousarray(cropped, dtype=np.uint8))

    return result


def _resolve_segment_mask_for_reconstruction(
    seg: SegmentRecord,
    masks: dict[str, np.ndarray],
    bb: RectI,
    er: RectI,
    ox: int,
    oy: int,
    canvas_w: int,
    canvas_h: int,
) -> np.ndarray | None:
    """Resolve a ``(bb.h, bb.w)`` boolean mask for ``seg``, or ``None`` if mask is missing."""
    m = masks.get(seg.id)
    if m is None:
        if seg.mask.encoding == "full_rect":
            return np.ones((bb.h, bb.w), dtype=bool)
        return None

    validate_mask8_array(m, f"masks[{seg.id!r}]")
    mh, mw = m.shape
    if (mh, mw) == (bb.h, bb.w):
        return m > 0
    if (mh, mw) == (er.h, er.w):
        return m[oy : oy + bb.h, ox : ox + bb.w] > 0
    if (mh, mw) == (canvas_h, canvas_w):
        return m[bb.y : bb.y2, bb.x : bb.x2] > 0

    raise ComixError(
        ErrorCode.E_SIZE_MISMATCH,
        f"Mask for segment {seg.id} is {mw}x{mh} px; expected {bb.w}x{bb.h} px "
        f"(or export_rect {er.w}x{er.h} px).",
        details={
            "segment_id": seg.id,
            "actual_width": mw,
            "actual_height": mh,
            "expected_width": bb.w,
            "expected_height": bb.h,
        },
    )


def reconstruct_canvas(
    canvas_w: int,
    canvas_h: int,
    segments: list[SegmentRecord],
    patches: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    *,
    allow_incomplete: bool = False,
) -> tuple[np.ndarray, CoverageReport]:
    """Reconstruct a full RGBA8 canvas purely from segments, patches, and masks (no ``base.png``).

    Uncovered pixels remain ``(0, 0, 0, 0)``. If coverage is incomplete and
    ``not allow_incomplete``, raises ``ComixError(ErrorCode.E_INCOMPLETE_COVERAGE, ...)``
    carrying ``missing_segment_ids`` and ``missing_pixels``.
    """
    cw, ch = _validate_canvas_dims(canvas_w, canvas_h)
    canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    covered = np.zeros((ch, cw), dtype=bool)
    missing_ids: list[str] = []
    missing_counts: dict[str, int] = {}

    ordered = sorted(segments, key=lambda s: (s.z, s.id))
    for seg in ordered:
        bb = validate_rect(seg.bbox, cw, ch)
        er = validate_rect(seg.export_rect, cw, ch)
        ox, oy = _validate_bbox_in_export_rect(bb, er)

        m_bool = _resolve_segment_mask_for_reconstruction(
            seg, masks, bb, er, ox, oy, cw, ch
        )
        if m_bool is None:
            fallback_area = int(seg.mask.area_px) if seg.mask.area_px > 0 else bb.area
            missing_ids.append(seg.id)
            missing_counts[seg.id] = fallback_area
            continue

        patch = patches.get(seg.id)
        if patch is None:
            area = int(np.count_nonzero(m_bool))
            missing_ids.append(seg.id)
            missing_counts[seg.id] = area
            continue

        validate_rgba8_array(patch, f"patches[{seg.id!r}]")
        ph, pw = patch.shape[:2]
        if (ph, pw) != (er.h, er.w):
            raise ComixError(
                ErrorCode.E_SIZE_MISMATCH,
                f"Patch for segment {seg.id} is {pw}x{ph} px; expected {er.w}x{er.h} px.",
                details={
                    "segment_id": seg.id,
                    "actual_width": pw,
                    "actual_height": ph,
                    "expected_width": er.w,
                    "expected_height": er.h,
                },
            )

        sub_patch = patch[oy : oy + bb.h, ox : ox + bb.w]
        sub_canvas = canvas[bb.y : bb.y2, bb.x : bb.x2]
        sub_cov = covered[bb.y : bb.y2, bb.x : bb.x2]
        sub_canvas[m_bool] = sub_patch[m_bool]
        sub_cov[m_bool] = True

    total_px = cw * ch
    covered_px = int(np.count_nonzero(covered))
    missing_px = total_px - covered_px
    coverage_mask = np.ascontiguousarray(
        np.where(covered, np.uint8(255), np.uint8(0)),
        dtype=np.uint8,
    )

    report = CoverageReport(
        canvas_width=cw,
        canvas_height=ch,
        total_pixels=total_px,
        covered_pixels=covered_px,
        missing_pixels=missing_px,
        missing_segment_ids=tuple(missing_ids),
        missing_counts_by_id=missing_counts,
        coverage_mask=coverage_mask,
    )

    if not report.is_complete and not allow_incomplete:
        raise ComixError(
            ErrorCode.E_INCOMPLETE_COVERAGE,
            f"Incomplete canvas coverage: {missing_px} missing pixel(s); "
            f"missing segments: {list(report.missing_segment_ids)}.",
            details={
                "missing_segment_ids": list(report.missing_segment_ids),
                "missing_pixels": missing_px,
                "missing_counts_by_id": dict(missing_counts),
                "covered_pixels": covered_px,
                "total_pixels": total_px,
            },
        )

    return np.ascontiguousarray(canvas, dtype=np.uint8), report
