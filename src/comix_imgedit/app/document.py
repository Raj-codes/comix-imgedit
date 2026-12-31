"""Qt-free application controller and content-addressed undo/redo command stack."""

from __future__ import annotations

import copy
import re
import shutil
import tempfile
import uuid
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from comix_imgedit.contracts import (
    COVERAGE_RULE,
    PNG_TEXT_KEY,
    BaseSpec,
    BatchImportReport,
    CanonicalRaster,
    CodecProtocol,
    ComixError,
    ContentRef,
    CoverageReport,
    EngineProtocol,
    ErrorCode,
    FogExportSnapshot,
    FogMaskEntry,
    FogMaskSpec,
    FogReimportStats,
    MaskSpec,
    ProjectManifest,
    ProjectStoreProtocol,
    RectI,
    ReplacePreviewStats,
    SegmentKind,
    SegmentRecord,
    SegmentState,
)
from comix_imgedit.core import Engine
from comix_imgedit.io import Codec, ProjectStore

_SEG_ID_STEM_RE = re.compile(r"(?<![a-z0-9])(s[0-9]{4,})(?![a-z0-9])", re.IGNORECASE)


def _tight_bbox_from_mask_fallback(full_mask: np.ndarray) -> tuple[RectI, np.ndarray]:
    """Fallback tight bbox + cropped uint8 {0, 255} mask if core.rasterizer is not loaded."""
    if full_mask.ndim != 2:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Expected 2D mask array, got shape={full_mask.shape}.",
        )
    ys, xs = np.nonzero(full_mask > 0)
    if ys.size == 0:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            "Empty mask: geometry covers zero pixels inside the canvas.",
        )
    x0 = int(xs.min())
    x1 = int(xs.max()) + 1
    y0 = int(ys.min())
    y1 = int(ys.max()) + 1
    bbox = RectI(x0, y0, x1 - x0, y1 - y0)
    cropped = np.where(full_mask[y0:y1, x0:x1] > 0, np.uint8(255), np.uint8(0))
    return bbox, np.ascontiguousarray(cropped, dtype=np.uint8)


def _tight_bbox_and_crop(full_mask: np.ndarray) -> tuple[RectI, np.ndarray]:
    try:
        from comix_imgedit.core.rasterizer import tight_bbox_from_mask
    except ImportError:
        return _tight_bbox_from_mask_fallback(full_mask)
    return tight_bbox_from_mask(full_mask)


def _split_mask_fallback(
    full_mask: np.ndarray,
    polyline: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Fallback half-plane / polyline cut split if core.masks is not yet available."""
    if len(polyline) < 2:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            "Cut line requires at least 2 points.",
        )
    x0, y0 = polyline[0]
    x1, y1 = polyline[-1]
    dx = x1 - x0
    dy = y1 - y0
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            "Cut line endpoints are identical.",
        )
    h, w = full_mask.shape
    cy = np.arange(h, dtype=np.float64)[:, None] + 0.5
    cx = np.arange(w, dtype=np.float64)[None, :] + 0.5
    side = dx * (cy - y0) - dy * (cx - x0)
    owned = full_mask > 0
    side_a = owned & (side >= 0.0)
    side_b = owned & (~side_a)
    if not np.any(side_a) or not np.any(side_b):
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            "Cut line must divide the selected draft segment into two non-empty pieces.",
        )
    mask_a = np.where(side_a, np.uint8(255), np.uint8(0))
    mask_b = np.where(side_b, np.uint8(255), np.uint8(0))
    return np.ascontiguousarray(mask_a), np.ascontiguousarray(mask_b)


def _reconstruct_canvas_fallback(
    canvas_w: int,
    canvas_h: int,
    segments: list[SegmentRecord],
    patches: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    *,
    allow_incomplete: bool = False,
) -> tuple[np.ndarray, CoverageReport]:
    """Fallback pure-NumPy reconstruction when core.ownership is not yet available."""
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    covered = np.zeros((canvas_h, canvas_w), dtype=bool)
    missing_ids: list[str] = []
    missing_counts: dict[str, int] = {}

    ordered = sorted(segments, key=lambda s: (s.z, s.id))
    for seg in ordered:
        bb = seg.bbox
        er = seg.export_rect
        m = masks.get(seg.id)
        if m is None:
            m_bool = np.ones((bb.h, bb.w), dtype=bool)
        elif m.shape == (bb.h, bb.w):
            m_bool = m > 0
        else:
            oy = bb.y - er.y
            ox = bb.x - er.x
            m_bool = m[oy : oy + bb.h, ox : ox + bb.w] > 0

        if seg.id not in patches:
            area = int(np.count_nonzero(m_bool))
            missing_ids.append(seg.id)
            missing_counts[seg.id] = area
            continue

        patch = patches[seg.id]
        oy = bb.y - er.y
        ox = bb.x - er.x
        sub_patch = patch[oy : oy + bb.h, ox : ox + bb.w]
        sub_canvas = canvas[bb.y : bb.y2, bb.x : bb.x2]
        sub_cov = covered[bb.y : bb.y2, bb.x : bb.x2]
        sub_canvas[m_bool] = sub_patch[m_bool]
        sub_cov[m_bool] = True

    total_px = canvas_w * canvas_h
    cov_px = int(np.count_nonzero(covered))
    miss_px = total_px - cov_px
    cov_mask = np.where(covered, np.uint8(255), np.uint8(0))
    report = CoverageReport(
        canvas_width=canvas_w,
        canvas_height=canvas_h,
        total_pixels=total_px,
        covered_pixels=cov_px,
        missing_pixels=miss_px,
        missing_segment_ids=tuple(missing_ids),
        missing_counts_by_id=missing_counts,
        coverage_mask=np.ascontiguousarray(cov_mask, dtype=np.uint8),
    )
    if not report.is_complete and not allow_incomplete:
        raise ComixError(
            ErrorCode.E_INCOMPLETE_COVERAGE,
            f"Incomplete canvas coverage: {miss_px} missing pixel(s); "
            f"missing segments: {list(report.missing_segment_ids)}.",
            {
                "missing_segment_ids": list(report.missing_segment_ids),
                "missing_pixels": miss_px,
            },
        )
    return canvas, report


class UndoCommand(Protocol):
    """Protocol for reversible document mutations without full-canvas copies."""

    @property
    def description(self) -> str: ...

    def execute(self, doc: DocumentController) -> RectI | None: ...

    def undo(self, doc: DocumentController) -> RectI | None: ...


@dataclass(frozen=True)
class ReplaceSegmentCommand:
    """Undoable segment replacement referencing content-addressed blob hashes only."""

    seg_id: str
    prev_state: SegmentState
    prev_current: ContentRef | None
    prev_revision: int
    new_state: SegmentState
    new_current: ContentRef
    new_revision: int

    @property
    def description(self) -> str:
        return f"Replace {self.seg_id}"

    def execute(self, doc: DocumentController) -> RectI | None:
        seg = doc.get_segment(self.seg_id)
        blob = doc.load_blob_patch(self.new_current.path)
        doc.patches[seg.id] = blob
        seg.content.current = self.new_current
        seg.state = self.new_state
        seg.revision = self.new_revision
        doc.refresh_composite_region(seg.export_rect)
        doc.persist_manifest()
        return seg.export_rect

    def undo(self, doc: DocumentController) -> RectI | None:
        seg = doc.get_segment(self.seg_id)
        if self.prev_current is None:
            if seg.content.original is not None:
                try:
                    doc.patches[seg.id] = doc.load_blob_patch(seg.content.original.path)
                except ComixError:
                    doc.patches.pop(seg.id, None)
            else:
                doc.patches.pop(seg.id, None)
        else:
            doc.patches[seg.id] = doc.load_blob_patch(self.prev_current.path)
        seg.content.current = self.prev_current
        seg.state = self.prev_state
        seg.revision = self.prev_revision
        doc.refresh_composite_region(seg.export_rect)
        doc.persist_manifest()
        return seg.export_rect


@dataclass(frozen=True)
class BatchReplaceSegmentsCommand:
    """Atomic undoable replacement of multiple segments in a single undo/redo step."""

    items: tuple[ReplaceSegmentCommand, ...]
    dirty_rect: RectI

    @property
    def description(self) -> str:
        return f"Batch replace {len(self.items)} segment(s)"

    def execute(self, doc: DocumentController) -> RectI | None:
        for item in self.items:
            seg = doc.get_segment(item.seg_id)
            blob = doc.load_blob_patch(item.new_current.path)
            doc.patches[seg.id] = blob
            seg.content.current = item.new_current
            seg.state = item.new_state
            seg.revision = item.new_revision
        doc.refresh_composite_region(self.dirty_rect)
        doc.persist_manifest()
        return self.dirty_rect

    def undo(self, doc: DocumentController) -> RectI | None:
        for item in reversed(self.items):
            seg = doc.get_segment(item.seg_id)
            if item.prev_current is None:
                if seg.content.original is not None:
                    try:
                        doc.patches[seg.id] = doc.load_blob_patch(seg.content.original.path)
                    except ComixError:
                        doc.patches.pop(seg.id, None)
                else:
                    doc.patches.pop(seg.id, None)
            else:
                doc.patches[seg.id] = doc.load_blob_patch(item.prev_current.path)
            seg.content.current = item.prev_current
            seg.state = item.prev_state
            seg.revision = item.prev_revision
        doc.refresh_composite_region(self.dirty_rect)
        doc.persist_manifest()
        return self.dirty_rect


@dataclass(frozen=True)
class FogMaskEditCommand:
    """Fast undoable fog mask delta storing only the cropped changed bounding box."""

    mask_id: str
    rect: RectI
    prev_crop_z: bytes
    new_crop_z: bytes
    label: str = "Edit fog mask"

    @property
    def description(self) -> str:
        return self.label

    def execute(self, doc: DocumentController) -> RectI | None:
        mask = doc.get_fog_mask_array(self.mask_id)
        r = self.rect
        raw = zlib.decompress(self.new_crop_z)
        crop = np.frombuffer(raw, dtype=np.uint8).reshape((r.h, r.w))
        mask[r.y : r.y2, r.x : r.x2] = crop
        doc._sync_fog_manifest_mask()
        return r

    def undo(self, doc: DocumentController) -> RectI | None:
        mask = doc.get_fog_mask_array(self.mask_id)
        r = self.rect
        raw = zlib.decompress(self.prev_crop_z)
        crop = np.frombuffer(raw, dtype=np.uint8).reshape((r.h, r.w))
        mask[r.y : r.y2, r.x : r.x2] = crop
        doc._sync_fog_manifest_mask()
        return r


@dataclass(frozen=True)
class FogMaskManageCommand:
    """Undoable add / delete / rename / active-toggle operation for independent fog masks."""

    action: str  # "add" | "delete" | "rename" | "toggle"
    mask_id: str
    entry_index: int = -1
    entry_snapshot: dict[str, Any] | None = None
    mask_shape: tuple[int, int] | None = None
    mask_data_z: bytes | None = None
    prev_selected_id: str | None = None
    new_selected_id: str | None = None
    prev_value: Any = None
    new_value: Any = None

    @property
    def description(self) -> str:
        return f"Fog mask {self.action} ({self.mask_id})"

    def execute(self, doc: DocumentController) -> RectI | None:
        assert doc.manifest is not None and doc.manifest.fog_mask is not None
        spec = doc.manifest.fog_mask
        if self.action == "add":
            assert self.entry_snapshot is not None and self.mask_shape is not None
            entry = FogMaskEntry.from_dict(self.entry_snapshot)
            if self.mask_data_z is not None:
                arr = np.frombuffer(zlib.decompress(self.mask_data_z), dtype=np.uint8).reshape(
                    self.mask_shape
                ).copy()
            else:
                arr = np.zeros(self.mask_shape, dtype=np.uint8)
            spec.masks.append(entry)
            doc.fog_masks[entry.id] = arr
            doc.selected_fog_mask_id = self.new_selected_id or entry.id
        elif self.action == "delete":
            spec.masks = [m for m in spec.masks if m.id != self.mask_id]
            doc.fog_masks.pop(self.mask_id, None)
            doc.selected_fog_mask_id = self.new_selected_id
        elif self.action == "rename":
            entry = spec.get_mask_entry(self.mask_id)
            if entry is not None:
                entry.name = str(self.new_value)
        elif self.action == "toggle":
            entry = spec.get_mask_entry(self.mask_id)
            if entry is not None:
                entry.active = bool(self.new_value)
        doc._sync_fog_manifest_mask()
        doc.persist_manifest()
        return doc.canvas_rect()

    def undo(self, doc: DocumentController) -> RectI | None:
        assert doc.manifest is not None and doc.manifest.fog_mask is not None
        spec = doc.manifest.fog_mask
        if self.action == "add":
            spec.masks = [m for m in spec.masks if m.id != self.mask_id]
            doc.fog_masks.pop(self.mask_id, None)
            doc.selected_fog_mask_id = self.prev_selected_id
        elif self.action == "delete":
            assert self.entry_snapshot is not None and self.mask_shape is not None
            entry = FogMaskEntry.from_dict(self.entry_snapshot)
            idx = max(0, min(len(spec.masks), self.entry_index))
            spec.masks.insert(idx, entry)
            assert self.mask_data_z is not None
            arr = np.frombuffer(zlib.decompress(self.mask_data_z), dtype=np.uint8).reshape(
                self.mask_shape
            ).copy()
            doc.fog_masks[entry.id] = arr
            doc.selected_fog_mask_id = self.prev_selected_id
        elif self.action == "rename":
            entry = spec.get_mask_entry(self.mask_id)
            if entry is not None:
                entry.name = str(self.prev_value)
        elif self.action == "toggle":
            entry = spec.get_mask_entry(self.mask_id)
            if entry is not None:
                entry.active = bool(self.prev_value)
        doc._sync_fog_manifest_mask()
        doc.persist_manifest()
        return doc.canvas_rect()


@dataclass(frozen=True)
class FogBackgroundReplaceCommand:
    """Undoable edited background replacement + bound immutable export protection geometry."""

    prev_bg_ref: ContentRef | None
    new_bg_ref: ContentRef | None
    prev_export_id: str | None = None
    new_export_id: str | None = None
    prev_prot_path: str | None = None
    new_prot_path: str | None = None

    @property
    def description(self) -> str:
        return "Reimport fog background"

    def execute(self, doc: DocumentController) -> RectI | None:
        doc._apply_fog_bg_state(self.new_bg_ref, self.new_export_id, self.new_prot_path)
        return doc.canvas_rect()

    def undo(self, doc: DocumentController) -> RectI | None:
        doc._apply_fog_bg_state(self.prev_bg_ref, self.prev_export_id, self.prev_prot_path)
        return doc.canvas_rect()


@dataclass(frozen=True)
class _DeletedSegmentItem:
    index: int
    record_dict: dict[str, Any]
    patch_shape: tuple[int, int, int] | None
    patch_z: bytes | None
    mask_shape: tuple[int, int] | None
    mask_z: bytes | None


@dataclass(frozen=True)
class DeleteSegmentsCommand:
    """Undoable deletion of one or more segments, optionally keeping replacement edits."""

    items: tuple[_DeletedSegmentItem, ...]
    dirty_rect: RectI
    keep_replacement_pixels: bool
    prev_base_crop_z: bytes | None = None
    new_base_crop_z: bytes | None = None
    reset_layout_state: bool = False
    prev_mode: str | None = None
    prev_generator_dict: dict[str, Any] | None = None
    prev_ownership_path: str | None = None
    prev_ownership_id_table: dict[str, str] | None = None
    prev_ownership_shape: tuple[int, int] | None = None
    prev_ownership_z: bytes | None = None
    prev_next_segment_seq: int | None = None

    @property
    def description(self) -> str:
        n = len(self.items)
        mode = "keep pixels" if self.keep_replacement_pixels else "revert to original"
        prefix = "Delete all" if self.reset_layout_state else "Delete"
        return f"{prefix} {n} segment(s) ({mode})"

    def execute(self, doc: DocumentController) -> RectI | None:
        assert doc.manifest is not None
        r = self.dirty_rect
        if (
            self.keep_replacement_pixels
            and self.new_base_crop_z is not None
            and doc.base_raster is not None
        ):
            crop = np.frombuffer(zlib.decompress(self.new_base_crop_z), dtype=np.uint8).reshape(
                (r.h, r.w, 4)
            )
            updated_base = np.ascontiguousarray(doc.base_raster.data, dtype=np.uint8).copy()
            updated_base[r.y : r.y2, r.x : r.x2] = crop
            doc.base_raster = replace(doc.base_raster, data=updated_base)
            doc._persist_base_raster_to_disk()

        del_ids = {str(it.record_dict["id"]) for it in self.items}
        doc.manifest.segments = [s for s in doc.manifest.segments if s.id not in del_ids]
        for sid in del_ids:
            doc.patches.pop(sid, None)
            doc.masks.pop(sid, None)

        if self.reset_layout_state:
            doc.manifest.mode = "patch"
            doc.manifest.generator = None
            doc.manifest.ownership_path = None
            doc.manifest.ownership_id_table = None
            doc.ownership_map = None
            doc.manifest.next_segment_seq = 1

        doc.refresh_composite_region(r)
        doc.persist_manifest()
        return r

    def undo(self, doc: DocumentController) -> RectI | None:
        assert doc.manifest is not None
        r = self.dirty_rect
        if (
            self.keep_replacement_pixels
            and self.prev_base_crop_z is not None
            and doc.base_raster is not None
        ):
            crop = np.frombuffer(zlib.decompress(self.prev_base_crop_z), dtype=np.uint8).reshape(
                (r.h, r.w, 4)
            )
            restored_base = np.ascontiguousarray(doc.base_raster.data, dtype=np.uint8).copy()
            restored_base[r.y : r.y2, r.x : r.x2] = crop
            doc.base_raster = replace(doc.base_raster, data=restored_base)
            doc._persist_base_raster_to_disk()

        if self.reset_layout_state:
            from comix_imgedit.contracts import GeneratorSpec

            if self.prev_mode is not None:
                doc.manifest.mode = self.prev_mode
            doc.manifest.generator = (
                GeneratorSpec.from_dict(copy.deepcopy(self.prev_generator_dict))
                if self.prev_generator_dict is not None
                else None
            )
            doc.manifest.ownership_path = self.prev_ownership_path
            doc.manifest.ownership_id_table = (
                dict(self.prev_ownership_id_table)
                if self.prev_ownership_id_table is not None
                else None
            )
            if self.prev_ownership_z is not None and self.prev_ownership_shape is not None:
                doc.ownership_map = (
                    np.frombuffer(zlib.decompress(self.prev_ownership_z), dtype=np.uint16)
                    .reshape(self.prev_ownership_shape)
                    .copy()
                )
            else:
                doc.ownership_map = None
            if self.prev_next_segment_seq is not None:
                doc.manifest.next_segment_seq = self.prev_next_segment_seq

        for it in sorted(self.items, key=lambda x: x.index):
            seg = SegmentRecord.from_dict(copy.deepcopy(it.record_dict))
            idx = max(0, min(len(doc.manifest.segments), it.index))
            doc.manifest.segments.insert(idx, seg)
            if it.patch_z is not None and it.patch_shape is not None:
                doc.patches[seg.id] = (
                    np.frombuffer(zlib.decompress(it.patch_z), dtype=np.uint8)
                    .reshape(it.patch_shape)
                    .copy()
                )
            if it.mask_z is not None and it.mask_shape is not None:
                doc.masks[seg.id] = (
                    np.frombuffer(zlib.decompress(it.mask_z), dtype=np.uint8)
                    .reshape(it.mask_shape)
                    .copy()
                )

        doc.refresh_composite_region(r)
        doc.persist_manifest()
        return r


@dataclass(frozen=True)
class TransformCanvasCommand:
    """Undoable full-canvas lossless transform backed by content-addressed blobs."""

    prev_blob_path: str
    prev_sha256: str
    new_blob_path: str
    new_sha256: str
    label: str = "Transform canvas"

    @property
    def description(self) -> str:
        return self.label

    def _apply_blob(self, doc: DocumentController, blob_path: str, sha: str) -> RectI | None:
        assert doc.manifest is not None
        assert doc.base_raster is not None
        arr = doc.load_blob_patch(blob_path)
        doc.base_raster = replace(doc.base_raster, data=arr)
        if doc.manifest.base is not None:
            doc.manifest.base = replace(doc.manifest.base, raster_sha256=sha)
        doc._persist_base_raster_to_disk()
        full_rect = doc.canvas_rect()
        if full_rect is not None:
            doc.refresh_composite_region(full_rect)
        doc.persist_manifest()
        return full_rect

    def execute(self, doc: DocumentController) -> RectI | None:
        return self._apply_blob(doc, self.new_blob_path, self.new_sha256)

    def undo(self, doc: DocumentController) -> RectI | None:
        return self._apply_blob(doc, self.prev_blob_path, self.prev_sha256)


class UndoStack:
    """Command-pattern undo/redo stack holding lightweight metadata commands."""

    def __init__(self) -> None:
        self._undo: list[UndoCommand] = []
        self._redo: list[UndoCommand] = []

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_count(self) -> int:
        return len(self._undo)

    @property
    def redo_count(self) -> int:
        return len(self._redo)

    @property
    def commands(self) -> tuple[UndoCommand, ...]:
        return tuple(self._undo)

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()

    def push_and_execute(self, cmd: UndoCommand, doc: DocumentController) -> RectI | None:
        dirty = cmd.execute(doc)
        self._undo.append(cmd)
        self._redo.clear()
        return dirty

    def undo(self, doc: DocumentController) -> RectI | None:
        if not self._undo:
            return None
        cmd = self._undo.pop()
        dirty = cmd.undo(doc)
        self._redo.append(cmd)
        return dirty

    def redo(self, doc: DocumentController) -> RectI | None:
        if not self._redo:
            return None
        cmd = self._redo.pop()
        dirty = cmd.execute(doc)
        self._undo.append(cmd)
        return dirty


class DocumentController:
    """Qt-free document workflow controller built strictly against contracts.py protocols."""

    def __init__(
        self,
        *,
        engine: EngineProtocol | None = None,
        codec: CodecProtocol | None = None,
        store: ProjectStoreProtocol | None = None,
        workspace_root: Path | None = None,
    ) -> None:
        self.engine: EngineProtocol = engine if engine is not None else Engine()
        self.codec: CodecProtocol = codec if codec is not None else Codec()
        self.store: ProjectStoreProtocol = store if store is not None else ProjectStore()
        self._workspace_root = Path(workspace_root) if workspace_root is not None else None
        self._owned_temp_dirs: list[Path] = []

        self.project_dir: Path | None = None
        self.manifest: ProjectManifest | None = None
        self.base_raster: CanonicalRaster | None = None
        self.composite_raster: np.ndarray | None = None
        self.patches: dict[str, np.ndarray] = {}
        self.masks: dict[str, np.ndarray] = {}
        self.ownership_map: np.ndarray | None = None
        self.reconstruction_mode: bool = False
        self.last_coverage_report: CoverageReport | None = None
        self.roi: RectI | None = None
        self.fog_masks: dict[str, np.ndarray] = {}
        self.selected_fog_mask_id: str | None = None
        self.fog_export_snapshots: dict[str, np.ndarray] = {}
        self.fog_applied_protection_mask: np.ndarray | None = None
        self.fog_applied_export_id: str | None = None
        self.fog_edited_bg: np.ndarray | None = None
        self.fog_visible: bool = True
        self.fog_view_mode: str = "fog_preview"
        self.fog_blend_enabled: bool = False
        self.fog_blend_radius_px: int = 0
        self.undo_stack = UndoStack()

    @property
    def fog_mask(self) -> np.ndarray | None:
        """Combined active fog mask union (backward-compatible with single-mask callers)."""
        if not self.fog_masks or self.manifest is None:
            return None
        return self.get_combined_fog_mask()

    @fog_mask.setter
    def fog_mask(self, value: np.ndarray | None) -> None:
        if value is None:
            self.fog_masks.clear()
            self.selected_fog_mask_id = None
            return
        if self.selected_fog_mask_id is None and self.manifest is not None:
            self.ensure_fog_mask()
        if self.selected_fog_mask_id is not None:
            self.fog_masks[self.selected_fog_mask_id] = np.ascontiguousarray(value, dtype=np.uint8)

    @property
    def is_open(self) -> bool:
        return (
            self.manifest is not None
            and self.composite_raster is not None
            and self.project_dir is not None
            and (self.base_raster is not None or self.reconstruction_mode)
        )

    @property
    def mode(self) -> str:
        if self.reconstruction_mode:
            return "reconstruction"
        if self.manifest is not None:
            return str(self.manifest.mode)
        return "patch"

    def composite_sha256(self) -> str:
        self._require_open()
        assert self.composite_raster is not None
        return self.engine.raster_sha256(self.composite_raster)

    def cleanup(self) -> None:
        """Remove any temporary project directories created automatically."""
        while self._owned_temp_dirs:
            d = self._owned_temp_dirs.pop()
            shutil.rmtree(d, ignore_errors=True)

    def open_image(
        self,
        path: Path | str,
        *,
        project_dir: Path | None = None,
        confirm_16bit_downconvert: bool = False,
    ) -> ProjectManifest:
        src_path = Path(path)
        raster = self.codec.decode_image(
            src_path, confirm_16bit_downconvert=confirm_16bit_downconvert
        )
        if project_dir is None:
            if self._workspace_root is not None:
                self._workspace_root.mkdir(parents=True, exist_ok=True)
                proj = Path(tempfile.mkdtemp(prefix="comix_proj_", dir=str(self._workspace_root)))
            else:
                proj = Path(tempfile.mkdtemp(prefix="comix_proj_"))
            self._owned_temp_dirs.append(proj)
        else:
            proj = Path(project_dir)
            proj.mkdir(parents=True, exist_ok=True)

        manifest = self.store.init_project(proj, raster, source_filename=src_path.name)
        self.project_dir = proj
        self.manifest = manifest
        self.base_raster = raster
        self.composite_raster = raster.data.copy()
        self.patches = {}
        self.masks = {}
        self.ownership_map = None
        self.reconstruction_mode = False
        self.last_coverage_report = None
        self.fog_masks = {}
        self.selected_fog_mask_id = None
        self.fog_export_snapshots = {}
        self.fog_applied_protection_mask = None
        self.fog_applied_export_id = None
        self.fog_edited_bg = None
        self.fog_visible = True
        self.fog_view_mode = "fog_preview"
        self.fog_blend_enabled = False
        self.fog_blend_radius_px = 0
        self.undo_stack.clear()
        return manifest

    def get_segment(self, seg_id: str) -> SegmentRecord:
        self._require_open()
        assert self.manifest is not None
        seg = self.manifest.get_segment(seg_id)
        if seg is None:
            raise ComixError(
                ErrorCode.E_UNKNOWN_ID,
                f"Segment '{seg_id}' does not exist in this project.",
                {"segment_id": seg_id},
            )
        return seg

    @staticmethod
    def is_placement_mutable(seg: SegmentRecord) -> bool:
        return (
            seg.state == SegmentState.DRAFT
            and seg.content.original is None
            and seg.content.current is None
        )

    def add_rect_segment(self, rect: RectI, name: str | None = None) -> SegmentRecord:
        self._require_open()
        assert self.manifest is not None
        valid = self.engine.validate_rect(
            rect, self.manifest.canvas.width, self.manifest.canvas.height
        )
        seg_id = self.manifest.allocate_segment_id()
        next_z = max((s.z for s in self.manifest.segments), default=0) + 1
        seg_name = name.strip() if (name and name.strip()) else f"Piece {seg_id}"
        seg = SegmentRecord(
            id=seg_id,
            name=seg_name,
            kind=SegmentKind.RECT,
            state=SegmentState.DRAFT,
            z=next_z,
            bbox=valid,
            export_rect=valid,
            mask=MaskSpec(encoding="full_rect", area_px=valid.area),
        )
        self.manifest.segments.append(seg)
        self.persist_manifest()
        return seg

    def rasterize_geometry(
        self,
        kind: SegmentKind | str,
        geometry: dict[str, Any],
    ) -> np.ndarray:
        """Rasterize vector geometry dict into a full-canvas (H, W) uint8 binary mask."""
        self._require_open()
        assert self.manifest is not None
        cw, ch = self.manifest.canvas.width, self.manifest.canvas.height
        seg_kind = SegmentKind(kind)

        from comix_imgedit.core.rasterizer import (
            rasterize_ellipse,
            rasterize_path,
            rasterize_polygon,
        )

        if seg_kind == SegmentKind.ELLIPSE:
            cx = float(geometry["cx"])
            cy = float(geometry["cy"])
            rx = float(geometry["rx"])
            ry = float(geometry["ry"])
            return rasterize_ellipse(cx, cy, rx, ry, cw, ch)

        if seg_kind in {SegmentKind.POLYGON, SegmentKind.FREEHAND}:
            if "commands" in geometry:
                return rasterize_path(geometry["commands"], cw, ch)
            if "subpaths" in geometry:
                subpaths = [
                    [(float(pt[0]), float(pt[1])) for pt in sp]
                    for sp in geometry["subpaths"]
                ]
                return rasterize_polygon(subpaths, cw, ch)
            pts_raw = geometry.get("points") or geometry.get("vertices") or []
            pts = [(float(pt[0]), float(pt[1])) for pt in pts_raw]
            return rasterize_polygon([pts], cw, ch)

        if seg_kind == SegmentKind.BEZIER:
            commands = geometry.get("commands")
            if not commands:
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    "Bézier geometry requires path 'commands'.",
                )
            return rasterize_path(commands, cw, ch)

        if seg_kind == SegmentKind.RECT:
            r = RectI.from_dict(geometry)
            valid = self.engine.validate_rect(r, cw, ch)
            full = np.zeros((ch, cw), dtype=np.uint8)
            full[valid.y : valid.y2, valid.x : valid.x2] = 255
            return full

        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Unsupported vector geometry kind: {seg_kind}.",
        )

    def add_vector_segment(
        self,
        kind: SegmentKind | str,
        geometry: dict[str, Any] | None,
        mask_full: np.ndarray | None = None,
        name: str | None = None,
    ) -> SegmentRecord:
        """Add a vector/non-rectangular segment with an authoritative binary mask."""
        self._require_open()
        assert self.manifest is not None
        assert self.project_dir is not None

        seg_kind = SegmentKind(kind)
        cw, ch = self.manifest.canvas.width, self.manifest.canvas.height

        if mask_full is None:
            if geometry is None:
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    "Either mask_full or geometry must be provided.",
                )
            resolved_full = self.rasterize_geometry(seg_kind, geometry)
        else:
            arr = np.asarray(mask_full)
            if arr.ndim != 2 or arr.shape != (ch, cw):
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"mask_full shape {arr.shape} does not match canvas {(ch, cw)}.",
                )
            resolved_full = np.where(arr > 0, np.uint8(255), np.uint8(0))

        bbox, cropped_mask = _tight_bbox_and_crop(resolved_full)
        valid_bbox = self.engine.validate_rect(bbox, cw, ch)

        seg_id = self.manifest.allocate_segment_id()
        next_z = max((s.z for s in self.manifest.segments), default=0) + 1
        seg_name = name.strip() if (name and name.strip()) else f"Piece {seg_id}"

        mask_spec = self._persist_segment_mask(seg_id, cropped_mask)
        seg = SegmentRecord(
            id=seg_id,
            name=seg_name,
            kind=seg_kind,
            state=SegmentState.DRAFT,
            z=next_z,
            bbox=valid_bbox,
            export_rect=valid_bbox,
            geometry=dict(geometry) if geometry is not None else None,
            mask=mask_spec,
        )
        self.manifest.segments.append(seg)
        self.persist_manifest()
        return seg

    def cut_segment(
        self,
        seg_id: str,
        polyline: list[tuple[float, float]] | list[list[float]],
    ) -> tuple[SegmentRecord, SegmentRecord]:
        """Split a draft segment into two complementary adjacent segments with new IDs."""
        self._require_open()
        assert self.manifest is not None
        assert self.project_dir is not None

        seg = self.get_segment(seg_id)
        if not self.is_placement_mutable(seg):
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Segment {seg.id} cannot be cut because placement is locked after export.",
                {"segment_id": seg.id, "locked": True},
            )

        cw, ch = self.manifest.canvas.width, self.manifest.canvas.height
        pts = [(float(p[0]), float(p[1])) for p in polyline]
        if len(pts) < 2:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                "Cut polyline must have at least 2 points.",
            )

        full_mask = self._build_full_canvas_mask(seg)
        try:
            from comix_imgedit.core.masks import split_mask_by_cut_line

            mask_a_full, mask_b_full = split_mask_by_cut_line(full_mask, pts)
        except ImportError:
            mask_a_full, mask_b_full = _split_mask_fallback(full_mask, pts)

        bbox_a, crop_a = _tight_bbox_and_crop(mask_a_full)
        bbox_b, crop_b = _tight_bbox_and_crop(mask_b_full)
        bbox_a = self.engine.validate_rect(bbox_a, cw, ch)
        bbox_b = self.engine.validate_rect(bbox_b, cw, ch)

        idx = self.manifest.segments.index(seg)
        self.manifest.segments.pop(idx)
        old_mask = self.masks.pop(seg.id, None)
        if old_mask is not None and seg.mask.path:
            (self.project_dir / seg.mask.path).unlink(missing_ok=True)

        id_a = self.manifest.allocate_segment_id()
        id_b = self.manifest.allocate_segment_id()
        spec_a = self._persist_segment_mask(id_a, crop_a)
        spec_b = self._persist_segment_mask(id_b, crop_b)

        cut_geom_base = {
            "type": "cut_partition",
            "parent_id": seg.id,
            "cut_polyline": [[x, y] for x, y in pts],
        }
        seg_a = SegmentRecord(
            id=id_a,
            name=f"{seg.name} A",
            kind=SegmentKind.PARTITION,
            state=SegmentState.DRAFT,
            z=seg.z,
            bbox=bbox_a,
            export_rect=bbox_a,
            geometry={**cut_geom_base, "side": "A"},
            mask=spec_a,
        )
        seg_b = SegmentRecord(
            id=id_b,
            name=f"{seg.name} B",
            kind=SegmentKind.PARTITION,
            state=SegmentState.DRAFT,
            z=seg.z + 1,
            bbox=bbox_b,
            export_rect=bbox_b,
            geometry={**cut_geom_base, "side": "B"},
            mask=spec_b,
        )
        self.manifest.segments.insert(idx, seg_a)
        self.manifest.segments.insert(idx + 1, seg_b)
        self._renumber_z_deterministic()
        self.persist_manifest()
        return seg_a, seg_b

    def move_segment_z(self, seg_id: str, delta: int) -> SegmentRecord:
        """Move segment up (delta > 0) or down (delta < 0) in deterministic z-order."""
        self._require_open()
        assert self.manifest is not None

        seg = self.get_segment(seg_id)
        if delta == 0 or len(self.manifest.segments) <= 1:
            return seg

        ordered = sorted(self.manifest.segments, key=lambda s: (s.z, s.id))
        cur_idx = ordered.index(seg)
        step = 1 if delta > 0 else -1
        steps = abs(int(delta))
        new_idx = max(0, min(len(ordered) - 1, cur_idx + step * steps))
        if new_idx == cur_idx:
            return seg

        ordered.pop(cur_idx)
        ordered.insert(new_idx, seg)
        for z_val, item in enumerate(ordered, start=1):
            item.z = z_val
        self.manifest.segments = ordered

        self.refresh_composite_region(seg.export_rect)
        self.persist_manifest()
        return seg

    def set_segment_state(
        self,
        seg_id: str,
        state: SegmentState | str,
    ) -> SegmentRecord:
        """Explicitly update a segment's lifecycle status state."""
        self._require_open()
        seg = self.get_segment(seg_id)
        seg.state = SegmentState(state)
        self.persist_manifest()
        return seg

    def update_draft_rect(self, seg_id: str, rect: RectI) -> SegmentRecord:
        self._require_open()
        assert self.manifest is not None
        seg = self.get_segment(seg_id)
        if not self.is_placement_mutable(seg):
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Segment {seg.id} placement is locked after export. "
                "Duplicate as a new segment to adjust coordinates.",
                {"segment_id": seg.id, "locked": True},
            )
        if seg.kind != SegmentKind.RECT and seg.id in self.masks:
            # Allow pure translation of draft non-rect segments when W and H match
            valid = self.engine.validate_rect(
                rect, self.manifest.canvas.width, self.manifest.canvas.height
            )
            if (valid.w, valid.h) != (seg.bbox.w, seg.bbox.h):
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"Vector segment {seg.id} mask size is fixed ({seg.bbox.w}x{seg.bbox.h} px).",
                    {"segment_id": seg.id},
                )
            seg.bbox = valid
            seg.export_rect = valid
            self.persist_manifest()
            return seg

        valid = self.engine.validate_rect(
            rect, self.manifest.canvas.width, self.manifest.canvas.height
        )
        seg.bbox = valid
        seg.export_rect = valid
        seg.mask = MaskSpec(encoding="full_rect", area_px=valid.area)
        self.persist_manifest()
        return seg

    def duplicate_as_new_segment(self, seg_id: str) -> SegmentRecord:
        self._require_open()
        assert self.manifest is not None
        src = self.get_segment(seg_id)
        new_id = self.manifest.allocate_segment_id()
        next_z = max((s.z for s in self.manifest.segments), default=0) + 1

        src_mask = self._get_segment_mask(src)
        if src_mask is not None:
            mask_spec = self._persist_segment_mask(new_id, src_mask.copy())
        else:
            mask_spec = MaskSpec(encoding="full_rect", area_px=src.bbox.area)

        dup = SegmentRecord(
            id=new_id,
            name=f"{src.name} copy",
            kind=src.kind,
            state=SegmentState.DRAFT,
            z=next_z,
            bbox=src.bbox,
            export_rect=src.export_rect,
            geometry=dict(src.geometry) if src.geometry is not None else None,
            mask=mask_spec,
            feather=src.feather,
            context_margin_px=src.context_margin_px,
        )
        self.manifest.segments.append(dup)
        self.persist_manifest()
        return dup

    def save_project(self, project_dir: Path | str | None = None) -> Path:
        """Save project directory (.cxproj), copying assets cleanly when saving to a new path."""
        self._require_open()
        assert self.manifest is not None
        assert self.project_dir is not None

        # Ensure all in-memory masks are written in current project_dir
        for seg in self.manifest.segments:
            if seg.id in self.masks and seg.mask.encoding != "full_rect":
                rel = seg.mask.path or f"masks/{seg.id}.mask.png"
                m_path = self.project_dir / rel
                if not m_path.is_file():
                    self.codec.save_mask_png(self.masks[seg.id], m_path)

        # Persist active fog protection masks & snapshots if present
        if (
            self.fog_masks
            or self.fog_export_snapshots
            or self.fog_applied_protection_mask is not None
        ):
            self._persist_fog_mask_to_disk(self.project_dir)

        target = Path(project_dir) if project_dir is not None else self.project_dir
        if target.resolve() != self.project_dir.resolve():
            target.mkdir(parents=True, exist_ok=True)
            for subdir in ("pieces", "masks", "blobs"):
                (target / subdir).mkdir(parents=True, exist_ok=True)

            for item in self.project_dir.iterdir():
                if item.name == "manifest.json" or item.name.endswith(".tmp"):
                    continue
                dest_item = target / item.name
                if item.is_dir():
                    shutil.copytree(item, dest_item, dirs_exist_ok=True)
                elif item.is_file():
                    shutil.copy2(item, dest_item)

            if (
                self.base_raster is not None
                and self.manifest.base is not None
                and self.manifest.base.path
                and not (target / self.manifest.base.path).is_file()
            ):
                self.codec.save_png(
                    self.base_raster.data,
                    target / self.manifest.base.path,
                    icc_profile=self.base_raster.icc_profile,
                )

            store_blobs = getattr(self.store, "blobs", None)
            if isinstance(store_blobs, dict):
                for (b_dir, b_rel), b_arr in list(store_blobs.items()):
                    if b_dir == self.project_dir:
                        store_blobs[(target, b_rel)] = b_arr.copy()

            self.project_dir = target

        self.store.save_manifest(target, self.manifest)
        return target

    def open_project(self, project_dir: Path | str) -> ProjectManifest:
        """Open an on-disk .cxproj folder; missing base.png switches to reconstruction mode."""
        proj = Path(project_dir)
        if not proj.is_dir():
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                f"Project directory '{proj}' does not exist.",
            )

        manifest: ProjectManifest
        base_raster: CanonicalRaster | None = None
        loaded_patches: dict[str, np.ndarray] = {}
        loaded_masks: dict[str, np.ndarray] = {}
        ownership: np.ndarray | None = None

        load_proj_fn = getattr(self.store, "load_project", None)
        if callable(load_proj_fn):
            manifest, base_raster, loaded_patches, loaded_masks, ownership = load_proj_fn(proj)
        else:
            manifest = self.store.load_manifest(proj)
            if manifest.base and manifest.base.path:
                base_file = proj / manifest.base.path
                if base_file.is_file():
                    base_raster = self.codec.decode_image(base_file)
            for seg in manifest.segments:
                if seg.mask.encoding != "full_rect" and seg.mask.path:
                    mp = proj / seg.mask.path
                    if mp.is_file():
                        loaded_masks[seg.id] = self.codec.load_mask_png(mp)
                if seg.content.current is not None:
                    cp = proj / seg.content.current.path
                    if cp.is_file():
                        loaded_patches[seg.id] = self.store.load_blob(
                            proj, seg.content.current.path
                        ).data
                elif seg.content.original is not None:
                    op = proj / seg.content.original.path
                    if op.is_file():
                        loaded_patches[seg.id] = self.store.load_blob(
                            proj, seg.content.original.path
                        ).data
            if manifest.ownership_path and (proj / manifest.ownership_path).is_file():
                try:
                    from comix_imgedit.io.bundle import load_ownership_png

                    ownership = load_ownership_png(proj / manifest.ownership_path)
                except ImportError:
                    ownership = None

        if ownership is not None and manifest.ownership_id_table:
            missing_mask_segs = [
                s
                for s in manifest.segments
                if s.id not in loaded_masks and s.kind != SegmentKind.RECT
            ]
            if missing_mask_segs:
                try:
                    from comix_imgedit.core.ownership import extract_masks_from_ownership

                    derived = extract_masks_from_ownership(ownership, manifest.ownership_id_table)
                    for seg in missing_mask_segs:
                        if seg.id in derived:
                            _bb, m_arr = derived[seg.id]
                            loaded_masks[seg.id] = m_arr
                except ImportError:
                    pass

        self.project_dir = proj
        self.manifest = manifest
        self.base_raster = base_raster
        self.ownership_map = ownership
        self.masks = {
            sid: np.ascontiguousarray(m, dtype=np.uint8) for sid, m in loaded_masks.items()
        }
        self.patches = {
            sid: np.ascontiguousarray(p, dtype=np.uint8) for sid, p in loaded_patches.items()
        }
        self.fog_masks = {}
        self.selected_fog_mask_id = None
        self.fog_export_snapshots = {}
        self.fog_applied_protection_mask = None
        self.fog_applied_export_id = None
        self.fog_edited_bg = None
        self.fog_visible = True
        self.fog_view_mode = "fog_preview"
        self.fog_blend_enabled = False
        self.fog_blend_radius_px = 0
        if manifest.fog_mask is not None:
            fspec = manifest.fog_mask
            self.fog_visible = bool(fspec.enabled)
            self.fog_view_mode = str(fspec.view_mode or "fog_preview")
            self.fog_blend_enabled = bool(fspec.blend_enabled)
            self.fog_blend_radius_px = int(fspec.blend_radius_px)
            cw_m, ch_m = manifest.canvas.width, manifest.canvas.height

            if fspec.masks:
                for entry in fspec.masks:
                    arr = np.zeros((ch_m, cw_m), dtype=np.uint8)
                    if entry.mask_path:
                        mp = proj / entry.mask_path
                        if mp.is_file():
                            arr = self.codec.load_mask_png(mp)
                    self.fog_masks[entry.id] = np.ascontiguousarray(arr, dtype=np.uint8)
                sel = fspec.selected_mask_id
                if sel and sel in self.fog_masks:
                    self.selected_fog_mask_id = sel
                elif fspec.masks:
                    self.selected_fog_mask_id = fspec.masks[0].id
            elif fspec.mask_path:
                # Backward-compatible migration of legacy single-mask .cxproj into Fog 1
                mp = proj / fspec.mask_path
                if mp.is_file():
                    arr = np.ascontiguousarray(self.codec.load_mask_png(mp), dtype=np.uint8)
                    mid, mname = fspec.allocate_mask_id()
                    fspec.masks.append(
                        FogMaskEntry(
                            id=mid,
                            name=mname,
                            active=True,
                            mask_path=fspec.mask_path,
                            mask_sha256=fspec.mask_sha256,
                            area_px=int(np.count_nonzero(arr > 0)),
                            operations=list(fspec.operations),
                        )
                    )
                    fspec.selected_mask_id = mid
                    self.fog_masks[mid] = arr
                    self.selected_fog_mask_id = mid

            for snap in fspec.export_snapshots:
                if snap.mask_path:
                    sp = proj / snap.mask_path
                    if sp.is_file():
                        self.fog_export_snapshots[snap.export_id] = np.ascontiguousarray(
                            self.codec.load_mask_png(sp), dtype=np.uint8
                        )

            self.fog_applied_export_id = fspec.applied_export_id
            if fspec.applied_protection_mask_path:
                ap = proj / fspec.applied_protection_mask_path
                if ap.is_file():
                    self.fog_applied_protection_mask = np.ascontiguousarray(
                        self.codec.load_mask_png(ap), dtype=np.uint8
                    )
            elif (
                self.fog_applied_export_id
                and self.fog_applied_export_id in self.fog_export_snapshots
            ):
                self.fog_applied_protection_mask = self.fog_export_snapshots[
                    self.fog_applied_export_id
                ].copy()

            if fspec.edited_background is not None:
                bgp = proj / fspec.edited_background.path
                if bgp.is_file():
                    self.fog_edited_bg = np.ascontiguousarray(
                        self.store.load_blob(proj, fspec.edited_background.path).data,
                        dtype=np.uint8,
                    )
        self.undo_stack.clear()

        if base_raster is not None:
            self.reconstruction_mode = False
            self.last_coverage_report = None
            self.composite_raster = self.engine.composite_all(
                base_raster.data,
                manifest.segments,
                self.patches,
                self.masks,
            )
        else:
            self.reconstruction_mode = True
            self.composite_raster = np.zeros(
                (manifest.canvas.height, manifest.canvas.width, 4),
                dtype=np.uint8,
            )
            for seg in manifest.segments:
                if seg.id not in self.patches:
                    seg.state = SegmentState.MISSING
            rebuilt, report = self.rebuild_from_pieces(allow_incomplete=True)
            self.composite_raster = rebuilt
            self.last_coverage_report = report

        return manifest

    def export_bundle(self, bundle_path: Path | str) -> Path:
        """Export the active project directory to a portable .cxpz archive."""
        self._require_open()
        assert self.project_dir is not None
        self.save_project(self.project_dir)
        from comix_imgedit.io.bundle import export_bundle as _io_export_bundle

        return _io_export_bundle(self.project_dir, Path(bundle_path))

    def import_bundle(
        self,
        bundle_path: Path | str,
        dest_dir: Path | str,
    ) -> ProjectManifest:
        """Extract a .cxpz archive into dest_dir and open the project."""
        from comix_imgedit.io.bundle import import_bundle as _io_import_bundle

        extracted = _io_import_bundle(Path(bundle_path), Path(dest_dir))
        return self.open_project(extracted)

    def export_segment(self, seg_id: str, out_path: Path | str | None = None) -> Path:
        self._require_open()
        assert self.manifest is not None
        assert self.project_dir is not None

        seg = self.get_segment(seg_id)
        mask = self._get_segment_mask(seg)
        icc = self._current_icc_profile()

        piece_path = self.project_dir / "pieces" / f"{seg.id}.png"
        if self.base_raster is not None:
            orig_patch = self.engine.extract_patch(
                self.base_raster.data, seg.export_rect, mask=mask, bbox=seg.bbox
            )
            if seg.content.original is None or not piece_path.exists():
                piece_path = self.store.save_piece(
                    self.project_dir, self.manifest, seg, orig_patch, mask=mask
                )
        else:
            if seg.id not in self.patches:
                raise ComixError(
                    ErrorCode.E_INCOMPLETE_COVERAGE,
                    f"Segment {seg.id} has no piece data and base.png is missing.",
                    {"segment_id": seg.id},
                )
            orig_patch = self.patches[seg.id]

        if seg.content.current is None:
            seg.state = SegmentState.EXPORTED
            self.patches[seg.id] = orig_patch.copy()

        active_patch = (
            self.patches[seg.id]
            if (seg.content.current is not None and seg.id in self.patches)
            else orig_patch
        )
        metadata = {PNG_TEXT_KEY: f"{self.manifest.project_id}/{seg.id}"}

        if out_path is not None:
            target = Path(out_path)
            if target.resolve() != piece_path.resolve():
                self.codec.save_png(
                    active_patch,
                    target,
                    icc_profile=icc,
                    text_metadata=metadata,
                )
            result_path = target
        else:
            if seg.content.current is not None and seg.id in self.patches:
                self.codec.save_png(
                    active_patch,
                    piece_path,
                    icc_profile=icc,
                    text_metadata=metadata,
                )
            result_path = piece_path

        self.persist_manifest()
        return result_path

    def export_all(self, out_dir: Path | str | None = None) -> list[Path]:
        """Batch-export all segments as <id>.png (plus <id>.mask.png for non-rect) into out_dir."""
        self._require_open()
        assert self.manifest is not None
        assert self.project_dir is not None

        target_dir = Path(out_dir) if out_dir is not None else (self.project_dir / "pieces")
        target_dir.mkdir(parents=True, exist_ok=True)
        icc = self._current_icc_profile()

        export_patches: dict[str, np.ndarray] = {}
        for seg in sorted(self.manifest.segments, key=lambda s: s.id):
            mask = self._get_segment_mask(seg)
            if self.base_raster is not None:
                orig_patch = self.engine.extract_patch(
                    self.base_raster.data, seg.export_rect, mask=mask, bbox=seg.bbox
                )
                piece_path = self.project_dir / "pieces" / f"{seg.id}.png"
                if seg.content.original is None or not piece_path.is_file():
                    self.store.save_piece(
                        self.project_dir, self.manifest, seg, orig_patch, mask=mask
                    )
                if seg.content.current is None:
                    seg.state = SegmentState.EXPORTED
                    self.patches[seg.id] = orig_patch.copy()
                export_patches[seg.id] = (
                    self.patches[seg.id]
                    if (seg.content.current is not None and seg.id in self.patches)
                    else orig_patch
                )
            elif seg.id in self.patches:
                export_patches[seg.id] = self.patches[seg.id]

        self.persist_manifest()

        try:
            from comix_imgedit.io.batch import export_batch_pieces

            if isinstance(self.store, ProjectStore):
                return export_batch_pieces(
                    self.project_dir,
                    self.manifest,
                    export_patches,
                    self.masks,
                    target_dir,
                    self.store,
                    icc_profile=icc,
                )
        except ImportError:
            pass

        written: list[Path] = []
        for seg in sorted(self.manifest.segments, key=lambda s: s.id):
            if seg.id not in export_patches:
                continue
            sid_lower = seg.id.lower()
            out_png = target_dir / f"{sid_lower}.png"
            meta = {PNG_TEXT_KEY: f"{self.manifest.project_id}/{seg.id}"}
            self.codec.save_png(
                export_patches[seg.id],
                out_png,
                icc_profile=icc,
                text_metadata=meta,
            )
            written.append(out_png)
            mask = self._get_segment_mask(seg)
            if mask is not None and seg.mask.encoding != "full_rect":
                out_mask = target_dir / f"{sid_lower}.mask.png"
                self.codec.save_mask_png(mask, out_mask)
                written.append(out_mask)
        return written

    def import_folder(self, folder_path: Path | str) -> BatchImportReport:
        """Match and validate folder PNGs by segment ID; apply only valid changed matches."""
        self._require_open()
        assert self.manifest is not None

        folder = Path(folder_path)
        if not folder.is_dir():
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                f"Import folder '{folder}' does not exist.",
            )

        try:
            from comix_imgedit.io.batch import match_batch_import_folder

            accepted, report = match_batch_import_folder(
                folder,
                self.manifest,
                self.codec,
                self.engine.raster_sha256,
            )
        except ImportError:
            accepted, report = self._match_batch_import_fallback(folder)

        for seg_id in sorted(accepted.keys()):
            raster = accepted[seg_id]
            self.apply_replace(seg_id, raster, source_name=f"{seg_id}.png")

        return report

    def rebuild_from_pieces(
        self,
        *,
        allow_incomplete: bool = False,
    ) -> tuple[np.ndarray, CoverageReport]:
        """Reconstruct full canvas purely from segment pieces and masks (no base.png needed)."""
        self._require_open()
        assert self.manifest is not None

        available_patches: dict[str, np.ndarray] = {}
        available_masks: dict[str, np.ndarray] = {}

        for seg in self.manifest.segments:
            m = self._get_segment_mask(seg)
            if m is not None:
                available_masks[seg.id] = m

            patch = self._resolve_existing_piece_patch(seg)
            if patch is not None:
                available_patches[seg.id] = patch

        cw, ch = self.manifest.canvas.width, self.manifest.canvas.height
        try:
            from comix_imgedit.core.ownership import reconstruct_canvas

            canvas, report = reconstruct_canvas(
                cw,
                ch,
                self.manifest.segments,
                available_patches,
                available_masks,
                allow_incomplete=allow_incomplete,
            )
        except ImportError:
            canvas, report = _reconstruct_canvas_fallback(
                cw,
                ch,
                self.manifest.segments,
                available_patches,
                available_masks,
                allow_incomplete=allow_incomplete,
            )

        self.last_coverage_report = report
        if self.reconstruction_mode:
            self.composite_raster = canvas.copy()
        return canvas, report

    def extract_segment_current_patch(self, seg_id: str) -> np.ndarray:
        """Return the segment's active patch if replaced/loaded, otherwise extracted base patch."""
        self._require_open()
        seg = self.get_segment(seg_id)
        mask = self._get_segment_mask(seg)

        if seg.content.current is not None and seg.id in self.patches:
            return self._mask_patch_outside_if_needed(seg, self.patches[seg.id], mask)
        if self.base_raster is not None:
            return self.engine.extract_patch(
                self.base_raster.data,
                seg.export_rect,
                mask=mask,
                bbox=seg.bbox,
            )
        if seg.id in self.patches:
            return self._mask_patch_outside_if_needed(seg, self.patches[seg.id], mask)
        return np.zeros((seg.export_rect.h, seg.export_rect.w, 4), dtype=np.uint8)

    def prepare_replace(
        self,
        seg_id: str,
        png_path: Path | str,
        *,
        confirm_16bit_downconvert: bool = False,
    ) -> tuple[CanonicalRaster, ReplacePreviewStats]:
        """Validate and compute diff preview stats for a replacement PNG without mutating state."""
        self._require_open()
        assert self.manifest is not None

        seg = self.get_segment(seg_id)
        src_path = Path(png_path)
        candidate = self.codec.decode_image(
            src_path, confirm_16bit_downconvert=confirm_16bit_downconvert
        )

        tag_value = candidate.text_metadata.get(PNG_TEXT_KEY)
        expected_tag = f"{self.manifest.project_id}/{seg.id}"
        if tag_value is not None and tag_value != expected_tag:
            raise ComixError(
                ErrorCode.E_PROJECT_MISMATCH,
                f"{src_path.name} carries segment tag '{tag_value}', "
                f"expected '{expected_tag}'. Nothing was applied.",
                {
                    "segment_id": seg.id,
                    "expected": expected_tag,
                    "actual": tag_value,
                    "filename": src_path.name,
                },
            )

        exp_w, exp_h = seg.export_rect.w, seg.export_rect.h
        act_w, act_h = candidate.width, candidate.height
        if (act_w, act_h) != (exp_w, exp_h):
            raise ComixError(
                ErrorCode.E_SIZE_MISMATCH,
                f"{src_path.name} is {act_w}x{act_h} px; segment {seg.id} expects "
                f"{exp_w}x{exp_h} px. Nothing was applied. Your editor may have cropped "
                f"or resized the canvas (Krita: Image -> Canvas Size).",
                {
                    "segment_id": seg.id,
                    "filename": src_path.name,
                    "expected_width": exp_w,
                    "expected_height": exp_h,
                    "actual_width": act_w,
                    "actual_height": act_h,
                },
            )

        reference_patch = self.extract_segment_current_patch(seg.id)
        mask = self._get_segment_mask(seg)
        raw_stats = self.engine.compute_replace_stats(
            reference_patch,
            candidate.data,
            mask=mask,
            bbox=seg.bbox,
            export_rect=seg.export_rect,
        )

        base_icc = self._current_icc_profile()
        cand_icc = candidate.icc_profile
        profile_match = base_icc == cand_icc

        warnings_list: list[str] = list(candidate.notices)
        if not profile_match:
            if base_icc is not None and cand_icc is None:
                warnings_list.append(
                    "Replacement PNG has no embedded ICC profile (canvas embeds an ICC profile)."
                )
            elif base_icc is None and cand_icc is not None:
                warnings_list.append(
                    "Replacement PNG embeds an ICC profile while canvas is untagged sRGB."
                )
            else:
                warnings_list.append(
                    "Replacement PNG ICC profile differs from the project canvas ICC profile."
                )

        if raw_stats.changed_outside_mask > 0:
            warnings_list.append(
                f"{raw_stats.changed_outside_mask} changed pixel(s) outside mask will be ignored."
            )

        lossy_16bit = candidate.source_bit_depth == 16 and any(
            ("round" in n.lower() or "loss" in n.lower() or "warn" in n.lower())
            for n in candidate.notices
        )
        bit_depth_ok = not lossy_16bit

        stats = replace(
            raw_stats,
            bit_depth_ok=bit_depth_ok,
            profile_match=profile_match,
            warnings=tuple(warnings_list),
        )
        return candidate, stats

    def compute_preview_region_in_context(
        self, seg_id: str, candidate_patch: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (before_region, after_region) for seg.export_rect in canvas z-order context."""
        self._require_open()
        assert self.composite_raster is not None
        seg = self.get_segment(seg_id)
        r = seg.export_rect
        before_region = self.composite_raster[r.y : r.y2, r.x : r.x2].copy()
        after_region = self._render_region(
            r, override_seg_id=seg.id, override_patch=candidate_patch
        )
        return before_region, after_region

    def apply_replace(
        self,
        seg_id: str,
        replacement_raster: CanonicalRaster | np.ndarray,
        source_name: str | None = None,
    ) -> SegmentRecord:
        self._require_open()
        assert self.manifest is not None
        assert self.project_dir is not None

        seg = self.get_segment(seg_id)
        arr = (
            np.ascontiguousarray(replacement_raster.data, dtype=np.uint8)
            if isinstance(replacement_raster, CanonicalRaster)
            else np.ascontiguousarray(replacement_raster, dtype=np.uint8)
        )

        exp_w, exp_h = seg.export_rect.w, seg.export_rect.h
        if arr.ndim != 3 or arr.shape[2] != 4 or (arr.shape[1], arr.shape[0]) != (exp_w, exp_h):
            act_h = arr.shape[0] if arr.ndim >= 2 else 0
            act_w = arr.shape[1] if arr.ndim >= 2 else 0
            label = source_name or f"{seg.id}.png"
            raise ComixError(
                ErrorCode.E_SIZE_MISMATCH,
                f"{label} is {act_w}x{act_h} px; segment {seg.id} expects {exp_w}x{exp_h} px. "
                "Nothing was applied.",
                {
                    "segment_id": seg.id,
                    "expected_width": exp_w,
                    "expected_height": exp_h,
                    "actual_width": act_w,
                    "actual_height": act_h,
                },
            )

        mask = self._get_segment_mask(seg)
        if seg.content.original is None and self.base_raster is not None:
            orig_patch = self.engine.extract_patch(
                self.base_raster.data, seg.export_rect, mask=mask, bbox=seg.bbox
            )
            self.store.save_piece(self.project_dir, self.manifest, seg, orig_patch, mask=mask)

        clean_arr = self._mask_patch_outside_if_needed(seg, arr, mask)
        sha = self.engine.raster_sha256(clean_arr)
        blob_path = self.store.store_blob(
            self.project_dir,
            clean_arr,
            sha,
            icc_profile=self._current_icc_profile(),
        )
        try:
            rel_path = blob_path.relative_to(self.project_dir).as_posix()
        except ValueError:
            rel_path = f"blobs/{sha}.png"

        new_ref = ContentRef(
            path=rel_path,
            raster_sha256=sha,
            imported_from=source_name,
            imported_at=datetime.now(UTC).isoformat(),
        )

        cmd = ReplaceSegmentCommand(
            seg_id=seg.id,
            prev_state=seg.state,
            prev_current=seg.content.current,
            prev_revision=seg.revision,
            new_state=SegmentState.REPLACED,
            new_current=new_ref,
            new_revision=seg.revision + 1,
        )
        self.undo_stack.push_and_execute(cmd, self)
        return seg

    def apply_batch_replace(
        self,
        replacements: dict[str, tuple[np.ndarray | CanonicalRaster, str | None]],
    ) -> list[SegmentRecord]:
        """Atomically replace multiple segments in a single undoable command."""
        self._require_open()
        assert self.manifest is not None
        assert self.project_dir is not None

        if not replacements:
            return []

        # Phase 1: Validate every target segment and exact patch dimensions up front
        validated: list[tuple[SegmentRecord, np.ndarray, str | None]] = []
        for seg_id, (rep_raster, source_name) in replacements.items():
            seg = self.get_segment(seg_id)
            arr = (
                np.ascontiguousarray(rep_raster.data, dtype=np.uint8)
                if isinstance(rep_raster, CanonicalRaster)
                else np.ascontiguousarray(rep_raster, dtype=np.uint8)
            )
            exp_w, exp_h = seg.export_rect.w, seg.export_rect.h
            if arr.ndim != 3 or arr.shape[2] != 4 or (arr.shape[1], arr.shape[0]) != (exp_w, exp_h):
                act_h = arr.shape[0] if arr.ndim >= 2 else 0
                act_w = arr.shape[1] if arr.ndim >= 2 else 0
                label = source_name or f"{seg.id}.png"
                raise ComixError(
                    ErrorCode.E_SIZE_MISMATCH,
                    f"{label} is {act_w}x{act_h} px; segment {seg.id} expects {exp_w}x{exp_h} px. "
                    "Nothing was applied.",
                    {
                        "segment_id": seg.id,
                        "expected_width": exp_w,
                        "expected_height": exp_h,
                        "actual_width": act_w,
                        "actual_height": act_h,
                    },
                )
            validated.append((seg, arr, source_name))

        # Phase 2: Store original pieces (if draft) and content-addressed replacement blobs
        now_iso = datetime.now(UTC).isoformat()
        icc = self._current_icc_profile()
        sub_cmds: list[ReplaceSegmentCommand] = []
        min_x = min(s.export_rect.x for s, _, _ in validated)
        min_y = min(s.export_rect.y for s, _, _ in validated)
        max_x2 = max(s.export_rect.x2 for s, _, _ in validated)
        max_y2 = max(s.export_rect.y2 for s, _, _ in validated)
        dirty = RectI(min_x, min_y, max_x2 - min_x, max_y2 - min_y)

        for seg, arr, source_name in validated:
            mask = self._get_segment_mask(seg)
            if seg.content.original is None and self.base_raster is not None:
                orig_patch = self.engine.extract_patch(
                    self.base_raster.data, seg.export_rect, mask=mask, bbox=seg.bbox
                )
                self.store.save_piece(self.project_dir, self.manifest, seg, orig_patch, mask=mask)

            clean_arr = self._mask_patch_outside_if_needed(seg, arr, mask)
            sha = self.engine.raster_sha256(clean_arr)
            blob_path = self.store.store_blob(
                self.project_dir,
                clean_arr,
                sha,
                icc_profile=icc,
            )
            try:
                rel_path = blob_path.relative_to(self.project_dir).as_posix()
            except ValueError:
                rel_path = f"blobs/{sha}.png"

            new_ref = ContentRef(
                path=rel_path,
                raster_sha256=sha,
                imported_from=source_name,
                imported_at=now_iso,
            )
            sub_cmds.append(
                ReplaceSegmentCommand(
                    seg_id=seg.id,
                    prev_state=seg.state,
                    prev_current=seg.content.current,
                    prev_revision=seg.revision,
                    new_state=SegmentState.REPLACED,
                    new_current=new_ref,
                    new_revision=seg.revision + 1,
                )
            )

        batch_cmd = BatchReplaceSegmentsCommand(items=tuple(sub_cmds), dirty_rect=dirty)
        self.undo_stack.push_and_execute(batch_cmd, self)
        return [seg for seg, _, _ in validated]

    def undo(self) -> RectI | None:
        self._require_open()
        return self.undo_stack.undo(self)

    def redo(self) -> RectI | None:
        self._require_open()
        return self.undo_stack.redo(self)

    def export_image(self, out_path: Path | str) -> Path:
        self._require_open()
        assert self.composite_raster is not None
        target = Path(out_path)
        self.codec.save_png(
            self.composite_raster,
            target,
            icc_profile=self._current_icc_profile(),
        )
        return target

    def load_blob_patch(self, rel_path: str) -> np.ndarray:
        self._require_open()
        assert self.project_dir is not None
        raster = self.store.load_blob(self.project_dir, rel_path)
        return np.ascontiguousarray(raster.data, dtype=np.uint8)

    def persist_manifest(self) -> None:
        self._require_open()
        assert self.project_dir is not None
        assert self.manifest is not None
        self.store.save_manifest(self.project_dir, self.manifest)

    def refresh_composite_region(self, region: RectI) -> None:
        """Recompute only ``region`` of ``composite_raster`` respecting z-order and masks."""
        self._require_open()
        assert self.composite_raster is not None
        rendered = self._render_region(region)
        self.composite_raster[region.y : region.y2, region.x : region.x2] = rendered

    def _render_region(
        self,
        region: RectI,
        *,
        override_seg_id: str | None = None,
        override_patch: np.ndarray | None = None,
    ) -> np.ndarray:
        assert self.manifest is not None

        if self.base_raster is not None:
            sub_canvas = self.base_raster.data[region.y : region.y2, region.x : region.x2].copy()
        else:
            sub_canvas = np.zeros((region.h, region.w, 4), dtype=np.uint8)

        active: list[SegmentRecord] = []
        for s in self.manifest.segments:
            is_override = override_seg_id is not None and s.id == override_seg_id
            if self.base_raster is not None:
                if is_override or (s.content.current is not None and s.id in self.patches):
                    active.append(s)
            else:
                if is_override or s.id in self.patches:
                    active.append(s)
        active.sort(key=lambda s: (s.z, s.id))

        for s in active:
            patch = (
                override_patch
                if (
                    override_seg_id is not None
                    and s.id == override_seg_id
                    and override_patch is not None
                )
                else self.patches[s.id]
            )
            mask = self._get_segment_mask(s)
            if mask is None:
                ix1 = max(region.x, s.export_rect.x)
                iy1 = max(region.y, s.export_rect.y)
                ix2 = min(region.x2, s.export_rect.x2)
                iy2 = min(region.y2, s.export_rect.y2)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                px1 = ix1 - s.export_rect.x
                py1 = iy1 - s.export_rect.y
                sub_patch = patch[py1 : py1 + (iy2 - iy1), px1 : px1 + (ix2 - ix1)]
                local_rect = RectI(ix1 - region.x, iy1 - region.y, ix2 - ix1, iy2 - iy1)
                sub_canvas = self.engine.composite_patch(
                    sub_canvas,
                    sub_patch,
                    local_rect,
                    mask=None,
                    bbox=local_rect,
                    feather_enabled=s.feather.enabled,
                    feather_radius_px=s.feather.radius_px,
                )
            else:
                mask_rect = (
                    s.bbox
                    if mask.shape[:2] == (s.bbox.h, s.bbox.w)
                    else s.export_rect
                )
                mx1 = max(region.x, mask_rect.x)
                my1 = max(region.y, mask_rect.y)
                mx2 = min(region.x2, mask_rect.x2)
                my2 = min(region.y2, mask_rect.y2)
                if mx2 <= mx1 or my2 <= my1:
                    continue
                sub_patch = patch[
                    my1 - s.export_rect.y : my2 - s.export_rect.y,
                    mx1 - s.export_rect.x : mx2 - s.export_rect.x,
                ]
                sub_mask = mask[
                    my1 - mask_rect.y : my2 - mask_rect.y,
                    mx1 - mask_rect.x : mx2 - mask_rect.x,
                ]
                local_rect = RectI(mx1 - region.x, my1 - region.y, mx2 - mx1, my2 - my1)
                sub_canvas = self.engine.composite_patch(
                    sub_canvas,
                    sub_patch,
                    local_rect,
                    mask=sub_mask,
                    bbox=local_rect,
                    feather_enabled=s.feather.enabled,
                    feather_radius_px=s.feather.radius_px,
                )
        return sub_canvas

    def _persist_segment_mask(self, seg_id: str, cropped_mask: np.ndarray) -> MaskSpec:
        assert self.project_dir is not None
        contig = np.ascontiguousarray(
            np.where(cropped_mask > 0, np.uint8(255), np.uint8(0)), dtype=np.uint8
        )
        area_px = int(np.count_nonzero(contig > 0))
        mask_sha = self.engine.mask_sha256(contig)
        mask_rel = f"masks/{seg_id}.mask.png"
        mask_path = self.project_dir / "masks" / f"{seg_id}.mask.png"
        self.codec.save_mask_png(contig, mask_path)
        self.masks[seg_id] = contig
        return MaskSpec(
            encoding="png_gray8_binary",
            path=mask_rel,
            coverage_rule=COVERAGE_RULE,
            area_px=area_px,
            raster_sha256=mask_sha,
        )

    def _get_segment_mask(self, seg: SegmentRecord) -> np.ndarray | None:
        if seg.id in self.masks:
            return self.masks[seg.id]
        if (
            seg.mask.encoding != "full_rect"
            and seg.mask.path
            and self.project_dir is not None
        ):
            mp = self.project_dir / seg.mask.path
            if mp.is_file():
                loaded = np.ascontiguousarray(self.codec.load_mask_png(mp), dtype=np.uint8)
                self.masks[seg.id] = loaded
                return loaded
        return None

    def _build_full_canvas_mask(self, seg: SegmentRecord) -> np.ndarray:
        assert self.manifest is not None
        cw, ch = self.manifest.canvas.width, self.manifest.canvas.height
        full = np.zeros((ch, cw), dtype=np.uint8)
        m = self._get_segment_mask(seg)
        if m is None:
            full[seg.bbox.y : seg.bbox.y2, seg.bbox.x : seg.bbox.x2] = 255
        elif m.shape == (seg.bbox.h, seg.bbox.w):
            full[seg.bbox.y : seg.bbox.y2, seg.bbox.x : seg.bbox.x2] = np.where(
                m > 0, np.uint8(255), np.uint8(0)
            )
        elif m.shape == (seg.export_rect.h, seg.export_rect.w):
            full[
                seg.export_rect.y : seg.export_rect.y2,
                seg.export_rect.x : seg.export_rect.x2,
            ] = np.where(m > 0, np.uint8(255), np.uint8(0))
        return full

    def _mask_patch_outside_if_needed(
        self,
        seg: SegmentRecord,
        patch: np.ndarray,
        mask: np.ndarray | None,
    ) -> np.ndarray:
        out = np.ascontiguousarray(patch.copy(), dtype=np.uint8)
        if mask is None:
            return out
        oy = seg.bbox.y - seg.export_rect.y
        ox = seg.bbox.x - seg.export_rect.x
        if mask.shape == (seg.bbox.h, seg.bbox.w):
            m_bool = mask > 0
            sub = out[oy : oy + seg.bbox.h, ox : ox + seg.bbox.w]
            sub[~m_bool] = 0
        elif mask.shape == (seg.export_rect.h, seg.export_rect.w):
            out[mask == 0] = 0
        return out

    def _resolve_existing_piece_patch(self, seg: SegmentRecord) -> np.ndarray | None:
        if self.project_dir is not None:
            if seg.content.current is not None:
                p = self.project_dir / seg.content.current.path
                if p.is_file():
                    if seg.id in self.patches:
                        return self.patches[seg.id]
                    loaded = self.load_blob_patch(seg.content.current.path)
                    self.patches[seg.id] = loaded
                    return loaded
                self.patches.pop(seg.id, None)
                return None
            if seg.content.original is not None:
                p = self.project_dir / seg.content.original.path
                if p.is_file():
                    if seg.id in self.patches:
                        return self.patches[seg.id]
                    loaded = self.load_blob_patch(seg.content.original.path)
                    self.patches[seg.id] = loaded
                    return loaded
                self.patches.pop(seg.id, None)
                return None
            fallback = self.project_dir / "pieces" / f"{seg.id}.png"
            if fallback.is_file():
                loaded = np.ascontiguousarray(
                    self.codec.decode_image(fallback).data, dtype=np.uint8
                )
                self.patches[seg.id] = loaded
                return loaded
        return self.patches.get(seg.id)

    def _current_icc_profile(self) -> bytes | None:
        if self.base_raster is not None:
            return self.base_raster.icc_profile
        if (
            self.project_dir is not None
            and self.manifest is not None
            and self.manifest.canvas.icc_profile.embedded
            and self.manifest.canvas.icc_profile.path
        ):
            icc_path = self.project_dir / self.manifest.canvas.icc_profile.path
            if icc_path.is_file():
                try:
                    return icc_path.read_bytes()
                except OSError:
                    return None
        return None

    def _renumber_z_deterministic(self) -> None:
        assert self.manifest is not None
        for idx, s in enumerate(self.manifest.segments, start=1):
            s.z = idx

    def _match_batch_import_fallback(
        self, folder: Path
    ) -> tuple[dict[str, CanonicalRaster], BatchImportReport]:
        assert self.manifest is not None
        png_files = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png"),
            key=lambda p: p.name.lower(),
        )
        matched: list[str] = []
        unmatched: list[str] = []
        unchanged: list[str] = []
        rejected: dict[str, tuple[ErrorCode, str]] = {}
        accepted: dict[str, CanonicalRaster] = {}
        seen_ids: dict[str, str] = {}

        for png_file in png_files:
            m = _SEG_ID_STEM_RE.search(png_file.stem)
            if m is None:
                unmatched.append(png_file.name)
                continue
            sid = m.group(1).lower()
            seg = self.manifest.get_segment(sid)
            if seg is None:
                rejected[png_file.name] = (
                    ErrorCode.E_UNKNOWN_ID,
                    f"Unknown segment ID '{sid}' in {png_file.name}.",
                )
                continue
            if seg.id in seen_ids:
                prev_name = seen_ids[seg.id]
                dup_msg = (
                    f"Duplicate files matching segment {seg.id} ({prev_name}, {png_file.name})."
                )
                if seg.id in accepted:
                    accepted.pop(seg.id, None)
                    if prev_name in matched:
                        matched.remove(prev_name)
                    rejected[prev_name] = (
                        ErrorCode.E_UNKNOWN_ID,
                        dup_msg,
                    )
                rejected[png_file.name] = (
                    ErrorCode.E_UNKNOWN_ID,
                    dup_msg,
                )
                continue
            seen_ids[seg.id] = png_file.name

            try:
                cand = self.codec.decode_image(png_file)
            except ComixError as err:
                rejected[png_file.name] = (err.code, err.message)
                continue

            tag_val = cand.text_metadata.get(PNG_TEXT_KEY)
            expected_tag = f"{self.manifest.project_id}/{seg.id}"
            if tag_val is not None and tag_val != expected_tag:
                rejected[png_file.name] = (
                    ErrorCode.E_PROJECT_MISMATCH,
                    f"{png_file.name} carries tag '{tag_val}', expected '{expected_tag}'.",
                )
                continue

            if (cand.width, cand.height) != (seg.export_rect.w, seg.export_rect.h):
                rejected[png_file.name] = (
                    ErrorCode.E_SIZE_MISMATCH,
                    f"{png_file.name} is {cand.width}x{cand.height} px; "
                    f"expected {seg.export_rect.w}x{seg.export_rect.h} px.",
                )
                continue

            ref_sha: str | None = None
            if seg.content.current is not None:
                ref_sha = seg.content.current.raster_sha256
            elif seg.content.original is not None:
                ref_sha = seg.content.original.raster_sha256
            elif self.base_raster is not None:
                ref_patch = self.extract_segment_current_patch(seg.id)
                ref_sha = self.engine.raster_sha256(ref_patch)

            cand_masked = self._mask_patch_outside_if_needed(
                seg, cand.data, self._get_segment_mask(seg)
            )
            cand_sha = self.engine.raster_sha256(cand_masked)
            if ref_sha is not None and (
                cand_sha == ref_sha or self.engine.raster_sha256(cand.data) == ref_sha
            ):
                unchanged.append(png_file.name)
                continue

            accepted[seg.id] = cand
            matched.append(png_file.name)

        return accepted, BatchImportReport(
            matched=tuple(matched),
            unmatched=tuple(unmatched),
            rejected=rejected,
            unchanged=tuple(unchanged),
        )

    def set_segment_feather(self, seg_id: str, enabled: bool, radius_px: int) -> SegmentRecord:
        """Toggle opt-in patch-mode feather (explicitly disallowed in partition mode)."""
        self._require_open()
        assert self.manifest is not None
        if self.manifest.mode == "partition":
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                "Feathering is disabled in partition mode to prevent adjacent seams.",
            )
        seg = self.get_segment(seg_id)
        radius = max(0, int(radius_px))
        from comix_imgedit.contracts import FeatherSpec

        seg.feather = FeatherSpec(enabled=bool(enabled), radius_px=radius)
        self.refresh_composite_region(seg.export_rect)
        self.persist_manifest()
        return seg

    def set_segment_context_margin(self, seg_id: str, margin_px: int) -> SegmentRecord:
        """Update opt-in context margin on a draft segment, clamping export_rect to canvas."""
        self._require_open()
        assert self.manifest is not None
        seg = self.get_segment(seg_id)
        if (
            seg.state != SegmentState.DRAFT
            or seg.content.original is not None
            or seg.content.current is not None
        ):
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Segment {seg.id} placement is locked; duplicate it as a new segment "
                "to change context margin.",
            )
        if margin_px < 0:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Context margin must be >= 0 px, got {margin_px}.",
            )
        cw, ch = self.manifest.canvas.width, self.manifest.canvas.height
        from comix_imgedit.core.compositor import compute_context_export_rect

        seg.context_margin_px = int(margin_px)
        seg.export_rect = compute_context_export_rect(seg.bbox, int(margin_px), cw, ch)
        if self.base_raster is not None:
            mask = self._get_segment_mask(seg)
            self.patches[seg.id] = self.engine.extract_patch(
                self.base_raster.data, seg.export_rect, mask=mask, bbox=seg.bbox
            )
        self.persist_manifest()
        return seg

    def apply_generator_layout(self, generator_type: str, **params) -> list[SegmentRecord]:
        """Generate and install a deterministic partition ownership layout."""
        self._require_open()
        assert self.manifest is not None
        from comix_imgedit.core.generators import (
            generate_bsp_rects,
            generate_grid_rows_cols,
            generate_grid_tiles,
            generate_jigsaw_grid,
        )

        cw, ch = self.manifest.canvas.width, self.manifest.canvas.height
        roi = params.get("roi")
        # Replacing the full layout starts numbering cleanly from s0001 (not the old tail counter)
        start_seq = 1
        if generator_type == "grid_rows_cols":
            own, id_tbl, segs, masks, spec = generate_grid_rows_cols(
                cw, ch, int(params["rows"]), int(params["cols"]), roi=roi, start_seq=start_seq
            )
        elif generator_type == "grid_tiles":
            own, id_tbl, segs, masks, spec = generate_grid_tiles(
                cw,
                ch,
                int(params["tile_w"]),
                int(params["tile_h"]),
                merge_remainder=bool(params.get("merge_remainder", False)),
                roi=roi,
                start_seq=start_seq,
            )
        elif generator_type == "bsp_rects":
            own, id_tbl, segs, masks, spec = generate_bsp_rects(
                cw,
                ch,
                int(params["target_pieces"]),
                int(params.get("seed", 0)),
                min_size=int(params.get("min_size", 32)),
                max_size=params.get("max_size"),
                roi=roi,
                start_seq=start_seq,
            )
        elif generator_type == "jigsaw_grid":
            own, id_tbl, segs, masks, spec = generate_jigsaw_grid(
                cw,
                ch,
                int(params["rows"]),
                int(params["cols"]),
                int(params.get("seed", 0)),
                tab_ratio=float(params.get("tab_ratio", 0.22)),
                roi=roi,
                start_seq=start_seq,
            )
        else:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Unknown generator type '{generator_type}'.",
            )

        self.manifest.mode = "partition"
        self.manifest.generator = spec
        self.manifest.ownership_path = "ownership.png"
        self.manifest.ownership_id_table = id_tbl
        self.manifest.segments = list(segs)
        self.manifest.next_segment_seq = start_seq + len(segs)
        self.ownership_map = own
        self.masks = dict(masks)
        self.patches = {}
        # Remove stale piece/mask files from any previous discarded layout in this project_dir
        if self.project_dir is not None:
            for sub in ("pieces", "masks"):
                sub_dir = self.project_dir / sub
                if sub_dir.is_dir():
                    for stale in sub_dir.glob("s*.png"):
                        try:
                            stale.unlink()
                        except OSError:
                            pass
        if self.base_raster is not None:
            for seg in segs:
                self.patches[seg.id] = self.engine.extract_patch(
                    self.base_raster.data,
                    seg.export_rect,
                    mask=self.masks.get(seg.id),
                    bbox=seg.bbox,
                )
            self.composite_raster = self.base_raster.data.copy()
        self.undo_stack.clear()
        self.persist_manifest()
        return list(segs)

    # --- Foreground Protection / Fog Masking API ---

    def canvas_rect(self) -> RectI | None:
        if self.manifest is None:
            return None
        return RectI(0, 0, self.manifest.canvas.width, self.manifest.canvas.height)

    def _persist_base_raster_to_disk(self) -> None:
        """Persist updated base_raster to base.png and refresh base sha256 in manifest."""
        if (
            self.project_dir is None
            or self.manifest is None
            or self.base_raster is None
            or self.manifest.base is None
        ):
            return
        rel = self.manifest.base.path or "base.png"
        self.codec.save_png(
            self.base_raster.data,
            self.project_dir / rel,
            icc_profile=self.base_raster.icc_profile,
        )
        self.manifest.base = BaseSpec(
            path=rel,
            raster_sha256=self.engine.raster_sha256(self.base_raster.data),
            source_filename=self.manifest.base.source_filename,
            orientation_applied=self.manifest.base.orientation_applied,
        )

    def delete_segments(
        self,
        seg_ids: Sequence[str],
        *,
        keep_replacement_pixels: bool = False,
    ) -> list[str]:
        """Undoably delete one or more segments without accidentally erasing underlying pixels."""
        self._require_open()
        assert self.manifest is not None
        unique_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in seg_ids:
            seg = self.get_segment(raw_id)
            if seg.id not in seen:
                seen.add(seg.id)
                unique_ids.append(seg.id)
        if not unique_ids:
            return []

        items: list[_DeletedSegmentItem] = []
        target_segs: list[SegmentRecord] = []
        for idx, seg in enumerate(self.manifest.segments):
            if seg.id not in seen:
                continue
            target_segs.append(seg)
            patch = self.patches.get(seg.id)
            mask = self.masks.get(seg.id)
            items.append(
                _DeletedSegmentItem(
                    index=idx,
                    record_dict=seg.to_dict(),
                    patch_shape=(
                        (int(patch.shape[0]), int(patch.shape[1]), int(patch.shape[2]))
                        if patch is not None
                        else None
                    ),
                    patch_z=(
                        zlib.compress(np.ascontiguousarray(patch, dtype=np.uint8).tobytes(), 1)
                        if patch is not None
                        else None
                    ),
                    mask_shape=(
                        (int(mask.shape[0]), int(mask.shape[1])) if mask is not None else None
                    ),
                    mask_z=(
                        zlib.compress(np.ascontiguousarray(mask, dtype=np.uint8).tobytes(), 1)
                        if mask is not None
                        else None
                    ),
                )
            )

        cw, ch = self.manifest.canvas.width, self.manifest.canvas.height
        x0 = max(0, min(s.export_rect.x for s in target_segs))
        y0 = max(0, min(s.export_rect.y for s in target_segs))
        x1 = min(cw, max(s.export_rect.x2 for s in target_segs))
        y1 = min(ch, max(s.export_rect.y2 for s in target_segs))
        dirty = RectI(x0, y0, max(1, x1 - x0), max(1, y1 - y0))

        prev_base_z: bytes | None = None
        new_base_z: bytes | None = None
        replaced_targets = [
            s for s in target_segs if s.content.current is not None and s.id in self.patches
        ]
        if keep_replacement_pixels and replaced_targets and self.base_raster is not None:
            prev_crop = self.base_raster.data[dirty.y : dirty.y2, dirty.x : dirty.x2].copy()
            baked_full = self.engine.composite_all(
                self.base_raster.data,
                replaced_targets,
                self.patches,
                self.masks,
            )
            new_crop = baked_full[dirty.y : dirty.y2, dirty.x : dirty.x2].copy()
            prev_base_z = zlib.compress(
                np.ascontiguousarray(prev_crop, dtype=np.uint8).tobytes(), 1
            )
            new_base_z = zlib.compress(
                np.ascontiguousarray(new_crop, dtype=np.uint8).tobytes(), 1
            )

        deleting_all = len(unique_ids) == len(self.manifest.segments)
        prev_own_shape: tuple[int, int] | None = None
        prev_own_z: bytes | None = None
        if deleting_all and self.ownership_map is not None:
            own_arr = np.ascontiguousarray(self.ownership_map, dtype=np.uint16)
            prev_own_shape = (int(own_arr.shape[0]), int(own_arr.shape[1]))
            prev_own_z = zlib.compress(own_arr.tobytes(), 1)

        cmd = DeleteSegmentsCommand(
            items=tuple(items),
            dirty_rect=dirty,
            keep_replacement_pixels=bool(keep_replacement_pixels and prev_base_z is not None),
            prev_base_crop_z=prev_base_z,
            new_base_crop_z=new_base_z,
            reset_layout_state=deleting_all,
            prev_mode=self.manifest.mode if deleting_all else None,
            prev_generator_dict=(
                self.manifest.generator.to_dict()
                if (deleting_all and self.manifest.generator is not None)
                else None
            ),
            prev_ownership_path=self.manifest.ownership_path if deleting_all else None,
            prev_ownership_id_table=(
                dict(self.manifest.ownership_id_table)
                if (deleting_all and self.manifest.ownership_id_table is not None)
                else None
            ),
            prev_ownership_shape=prev_own_shape,
            prev_ownership_z=prev_own_z,
            prev_next_segment_seq=self.manifest.next_segment_seq if deleting_all else None,
        )
        self.undo_stack.push_and_execute(cmd, self)
        return unique_ids

    def delete_all_segments(self, *, keep_replacement_pixels: bool = False) -> list[str]:
        """Undoably delete all segments at once, keeping edited pixels or reverting to original."""
        self._require_open()
        assert self.manifest is not None
        if not self.manifest.segments:
            return []
        return self.delete_segments(
            [s.id for s in self.manifest.segments],
            keep_replacement_pixels=keep_replacement_pixels,
        )

    def replace_base_canvas_raster(
        self,
        new_raster: np.ndarray,
        *,
        label: str = "Transform canvas",
    ) -> np.ndarray:
        """Undoably replace the base canvas with an exact-same-size RGBA8 raster."""
        self._require_open()
        assert self.manifest is not None
        assert self.project_dir is not None
        if self.base_raster is None:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                "Applying a canvas transform requires a base image (unavailable in "
                "base-free reconstruction mode).",
            )
        arr = np.ascontiguousarray(new_raster, dtype=np.uint8)
        cw, ch = self.manifest.canvas.width, self.manifest.canvas.height
        if arr.ndim != 3 or arr.shape[2] != 4 or (arr.shape[1], arr.shape[0]) != (cw, ch):
            act_w = int(arr.shape[1]) if arr.ndim >= 2 else 0
            act_h = int(arr.shape[0]) if arr.ndim >= 2 else 0
            raise ComixError(
                ErrorCode.E_SIZE_MISMATCH,
                f"Transformed image is {act_w}x{act_h} px; open canvas expects {cw}x{ch} px. "
                "Export as PNG instead, or open the external image as a new canvas.",
                {
                    "expected_width": cw,
                    "expected_height": ch,
                    "actual_width": act_w,
                    "actual_height": act_h,
                },
            )

        icc = self._current_icc_profile()
        prev_arr = np.ascontiguousarray(self.base_raster.data, dtype=np.uint8)
        prev_sha = self.engine.raster_sha256(prev_arr)
        prev_blob = self.store.store_blob(self.project_dir, prev_arr, prev_sha, icc_profile=icc)
        try:
            prev_rel = prev_blob.relative_to(self.project_dir).as_posix()
        except ValueError:
            prev_rel = f"blobs/{prev_sha}.png"

        new_sha = self.engine.raster_sha256(arr)
        new_blob = self.store.store_blob(self.project_dir, arr, new_sha, icc_profile=icc)
        try:
            new_rel = new_blob.relative_to(self.project_dir).as_posix()
        except ValueError:
            new_rel = f"blobs/{new_sha}.png"

        cmd = TransformCanvasCommand(
            prev_blob_path=prev_rel,
            prev_sha256=prev_sha,
            new_blob_path=new_rel,
            new_sha256=new_sha,
            label=label,
        )
        self.undo_stack.push_and_execute(cmd, self)
        assert self.composite_raster is not None
        return self.composite_raster

    def apply_obfuscate_to_canvas(
        self,
        config: Any,
        *,
        direction: str = "forward",
    ) -> np.ndarray:
        """Apply lossless Forward or Reverse obfuscation to the open canvas (undoable)."""
        from comix_imgedit.core.obfuscate import (
            ObfuscateConfig,
            forward_obfuscate,
            reverse_obfuscate,
        )

        self._require_open()
        if self.base_raster is None:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                "Base image is required to apply obfuscation directly to the canvas.",
            )
        cfg = config if isinstance(config, ObfuscateConfig) else ObfuscateConfig.from_dict(config)
        src = (
            self.composite_raster
            if self.composite_raster is not None
            else self.base_raster.data
        )
        if direction == "reverse":
            transformed = reverse_obfuscate(src, cfg)
            lbl = f"Reverse obfuscate ({cfg.to_recipe_code()})"
        else:
            transformed = forward_obfuscate(src, cfg)
            lbl = f"Forward obfuscate ({cfg.to_recipe_code()})"
        return self.replace_base_canvas_raster(transformed, label=lbl)

    # --- Foreground Protection / Multi-Fog Masking workflows ---

    def _ensure_fog_spec(self) -> FogMaskSpec:
        self._require_open()
        assert self.manifest is not None
        if self.manifest.fog_mask is None:
            self.manifest.fog_mask = FogMaskSpec(
                enabled=self.fog_visible,
                mask_path="fog/protection.mask.png",
                blend_enabled=self.fog_blend_enabled,
                blend_radius_px=self.fog_blend_radius_px,
                view_mode=self.fog_view_mode,
            )
        return self.manifest.fog_mask

    def ensure_fog_mask(self) -> np.ndarray:
        """Ensure at least one fog mask ('Fog 1') exists and return the selected mask array."""
        spec = self._ensure_fog_spec()
        assert self.manifest is not None
        cw, ch = self.manifest.canvas.width, self.manifest.canvas.height
        if not spec.masks:
            from comix_imgedit.core.fog_mask import empty_fog_mask

            mid, mname = spec.allocate_mask_id()
            entry = FogMaskEntry(
                id=mid,
                name=mname,
                active=True,
                mask_path=f"fog/{mid}.mask.png",
            )
            spec.masks.append(entry)
            spec.selected_mask_id = mid
            self.fog_masks[mid] = empty_fog_mask(cw, ch)
            self.selected_fog_mask_id = mid
        elif (
            self.selected_fog_mask_id is None
            or self.selected_fog_mask_id not in self.fog_masks
        ):
            self.selected_fog_mask_id = spec.masks[0].id
            spec.selected_mask_id = self.selected_fog_mask_id
        return self.get_fog_mask_array(self.selected_fog_mask_id)

    def get_fog_mask_entries(self) -> list[FogMaskEntry]:
        if self.manifest is None or self.manifest.fog_mask is None:
            return []
        return list(self.manifest.fog_mask.masks)

    def get_fog_mask_array(self, mask_id: str | None = None) -> np.ndarray:
        """Return the mutable native-resolution (H, W) uint8 array for ``mask_id``."""
        self._require_open()
        assert self.manifest is not None
        if not self.fog_masks:
            self.ensure_fog_mask()
        mid = mask_id or self.selected_fog_mask_id
        if not mid or mid not in self.fog_masks:
            raise ComixError(
                ErrorCode.E_UNKNOWN_ID,
                f"Fog mask '{mid}' does not exist in this project.",
                {"fog_mask_id": mid},
            )
        return self.fog_masks[mid]

    def get_combined_fog_mask(self, mask_ids: Sequence[str] | None = None) -> np.ndarray:
        """Return consistent binary union of ``mask_ids`` (or all active masks if None)."""
        from comix_imgedit.core.fog_mask import combine_fog_masks, empty_fog_mask

        self._require_open()
        assert self.manifest is not None
        cw, ch = self.manifest.canvas.width, self.manifest.canvas.height
        spec = self.manifest.fog_mask
        if spec is None or not spec.masks:
            return empty_fog_mask(cw, ch)
        if mask_ids is not None:
            chosen = [self.fog_masks[mid] for mid in mask_ids if mid in self.fog_masks]
        else:
            chosen = [
                self.fog_masks[m.id]
                for m in spec.masks
                if m.active and m.id in self.fog_masks
            ]
        return combine_fog_masks(chosen, cw, ch)

    def get_other_active_fog_masks_union(self, exclude_id: str | None = None) -> np.ndarray | None:
        """Return union of all active masks EXCEPT ``exclude_id`` (for multi-mask overlay)."""
        from comix_imgedit.core.fog_mask import combine_fog_masks

        if self.manifest is None or self.manifest.fog_mask is None:
            return None
        ex = exclude_id or self.selected_fog_mask_id
        others = [
            self.fog_masks[m.id]
            for m in self.manifest.fog_mask.masks
            if m.active and m.id != ex and m.id in self.fog_masks
        ]
        if not others:
            return None
        return combine_fog_masks(others, self.manifest.canvas.width, self.manifest.canvas.height)

    def add_fog_mask(self, name: str | None = None) -> FogMaskEntry:
        """Create a new independent fog mask (auto-named Fog 1, Fog 2, ...) and select it."""
        spec = self._ensure_fog_spec()
        assert self.manifest is not None
        cw, ch = self.manifest.canvas.width, self.manifest.canvas.height
        mid, default_name = spec.allocate_mask_id()
        label = name.strip() if (name and name.strip()) else default_name
        entry = FogMaskEntry(
            id=mid,
            name=label,
            active=True,
            mask_path=f"fog/{mid}.mask.png",
        )
        cmd = FogMaskManageCommand(
            action="add",
            mask_id=mid,
            entry_snapshot=entry.to_dict(),
            mask_shape=(ch, cw),
            prev_selected_id=self.selected_fog_mask_id,
            new_selected_id=mid,
        )
        self.undo_stack.push_and_execute(cmd, self)
        found = spec.get_mask_entry(mid)
        assert found is not None
        return found

    def select_fog_mask(self, mask_id: str) -> FogMaskEntry:
        spec = self._ensure_fog_spec()
        entry = spec.get_mask_entry(mask_id)
        if entry is None:
            raise ComixError(ErrorCode.E_UNKNOWN_ID, f"Fog mask '{mask_id}' not found.")
        self.selected_fog_mask_id = entry.id
        spec.selected_mask_id = entry.id
        return entry

    def rename_fog_mask(self, mask_id: str, new_name: str) -> FogMaskEntry:
        spec = self._ensure_fog_spec()
        entry = spec.get_mask_entry(mask_id)
        if entry is None:
            raise ComixError(ErrorCode.E_UNKNOWN_ID, f"Fog mask '{mask_id}' not found.")
        clean = new_name.strip()
        if not clean or clean == entry.name:
            return entry
        cmd = FogMaskManageCommand(
            action="rename",
            mask_id=entry.id,
            prev_value=entry.name,
            new_value=clean,
        )
        self.undo_stack.push_and_execute(cmd, self)
        found = spec.get_mask_entry(entry.id)
        assert found is not None
        return found

    def set_fog_mask_active(self, mask_id: str, active: bool) -> FogMaskEntry:
        spec = self._ensure_fog_spec()
        entry = spec.get_mask_entry(mask_id)
        if entry is None:
            raise ComixError(ErrorCode.E_UNKNOWN_ID, f"Fog mask '{mask_id}' not found.")
        if bool(active) == bool(entry.active):
            return entry
        cmd = FogMaskManageCommand(
            action="toggle",
            mask_id=entry.id,
            prev_value=entry.active,
            new_value=bool(active),
        )
        self.undo_stack.push_and_execute(cmd, self)
        found = spec.get_mask_entry(entry.id)
        assert found is not None
        return found

    def delete_fog_mask(self, mask_id: str) -> str:
        spec = self._ensure_fog_spec()
        idx = -1
        target: FogMaskEntry | None = None
        for i, m in enumerate(spec.masks):
            if m.id == mask_id:
                idx = i
                target = m
                break
        if target is None:
            raise ComixError(ErrorCode.E_UNKNOWN_ID, f"Fog mask '{mask_id}' not found.")
        arr = self.fog_masks.get(target.id)
        assert arr is not None
        remaining = [m.id for m in spec.masks if m.id != target.id]
        next_sel = (
            self.selected_fog_mask_id
            if (self.selected_fog_mask_id and self.selected_fog_mask_id != target.id)
            else (remaining[max(0, min(idx, len(remaining) - 1))] if remaining else None)
        )
        cmd = FogMaskManageCommand(
            action="delete",
            mask_id=target.id,
            entry_index=idx,
            entry_snapshot=target.to_dict(),
            mask_shape=(int(arr.shape[0]), int(arr.shape[1])),
            mask_data_z=zlib.compress(np.ascontiguousarray(arr, dtype=np.uint8).tobytes(), 1),
            prev_selected_id=self.selected_fog_mask_id,
            new_selected_id=next_sel,
        )
        self.undo_stack.push_and_execute(cmd, self)
        return target.id

    def _persist_fog_mask_to_disk(self, project_dir: Path) -> None:
        assert self.manifest is not None
        if not self.fog_masks and not self.fog_export_snapshots:
            return
        spec = self._ensure_fog_spec()
        (project_dir / "fog").mkdir(parents=True, exist_ok=True)
        for entry in spec.masks:
            arr = self.fog_masks.get(entry.id)
            if arr is None:
                continue
            rel = entry.mask_path or f"fog/{entry.id}.mask.png"
            target = project_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            self.codec.save_mask_png(arr, target)
            entry.mask_path = rel
            entry.mask_sha256 = self.engine.mask_sha256(arr)
            entry.area_px = int(np.count_nonzero(arr > 0))

        combined = self.get_combined_fog_mask()
        comb_rel = spec.mask_path or "fog/protection.mask.png"
        self.codec.save_mask_png(combined, project_dir / comb_rel)
        spec.mask_path = comb_rel
        spec.mask_sha256 = self.engine.mask_sha256(combined)
        spec.area_px = int(np.count_nonzero(combined > 0))
        spec.selected_mask_id = self.selected_fog_mask_id
        spec.enabled = bool(self.fog_visible)
        spec.blend_enabled = bool(self.fog_blend_enabled)
        spec.blend_radius_px = int(self.fog_blend_radius_px)
        spec.view_mode = str(self.fog_view_mode)

        for snap in spec.export_snapshots:
            arr = self.fog_export_snapshots.get(snap.export_id)
            if arr is None:
                continue
            s_rel = snap.mask_path or f"fog/exports/{snap.export_id}.mask.png"
            s_target = project_dir / s_rel
            s_target.parent.mkdir(parents=True, exist_ok=True)
            if not s_target.is_file():
                self.codec.save_mask_png(arr, s_target)
            snap.mask_path = s_rel
            snap.mask_sha256 = self.engine.mask_sha256(arr)
            snap.area_px = int(np.count_nonzero(arr > 0))

        if self.fog_applied_protection_mask is not None and spec.applied_protection_mask_path:
            ap = project_dir / spec.applied_protection_mask_path
            ap.parent.mkdir(parents=True, exist_ok=True)
            self.codec.save_mask_png(self.fog_applied_protection_mask, ap)

    def _sync_fog_manifest_mask(self) -> None:
        """Update in-memory fog manifest stats without blocking interactive painting on PNG I/O."""
        if self.manifest is None or self.manifest.fog_mask is None:
            return
        spec = self.manifest.fog_mask
        for entry in spec.masks:
            arr = self.fog_masks.get(entry.id)
            if arr is not None:
                entry.area_px = int(np.count_nonzero(arr > 0))
        combined = self.get_combined_fog_mask()
        spec.area_px = int(np.count_nonzero(combined > 0))
        spec.selected_mask_id = self.selected_fog_mask_id
        spec.enabled = bool(self.fog_visible)
        spec.blend_enabled = bool(self.fog_blend_enabled)
        spec.blend_radius_px = int(self.fog_blend_radius_px)
        spec.view_mode = str(self.fog_view_mode)

    def _apply_fog_bg_state(
        self,
        ref: ContentRef | None,
        export_id: str | None,
        prot_mask_path: str | None,
    ) -> None:
        assert self.manifest is not None and self.project_dir is not None
        spec = self._ensure_fog_spec()
        spec.edited_background = ref
        spec.applied_export_id = export_id
        spec.applied_protection_mask_path = prot_mask_path
        self.fog_applied_export_id = export_id

        if ref is None:
            self.fog_edited_bg = None
            self.fog_applied_protection_mask = None
        else:
            self.fog_edited_bg = np.ascontiguousarray(
                self.store.load_blob(self.project_dir, ref.path).data, dtype=np.uint8
            )
            if export_id and export_id in self.fog_export_snapshots:
                self.fog_applied_protection_mask = self.fog_export_snapshots[export_id].copy()
            elif prot_mask_path and (self.project_dir / prot_mask_path).is_file():
                self.fog_applied_protection_mask = np.ascontiguousarray(
                    self.codec.load_mask_png(self.project_dir / prot_mask_path), dtype=np.uint8
                )
            else:
                self.fog_applied_protection_mask = self.get_combined_fog_mask()
        self.persist_manifest()

    def _commit_fog_mask_change(
        self,
        new_mask: np.ndarray,
        *,
        label: str,
        operation: dict[str, object] | None = None,
        prev_override: np.ndarray | None = None,
        dirty_hint: RectI | None = None,
        mask_id: str | None = None,
    ) -> np.ndarray:
        self.ensure_fog_mask()
        target_id = mask_id or self.selected_fog_mask_id
        assert target_id is not None
        prev = prev_override if prev_override is not None else self.get_fog_mask_array(target_id)
        if dirty_hint is not None:
            h, w = prev.shape
            x0 = max(0, dirty_hint.x)
            y0 = max(0, dirty_hint.y)
            x1 = min(w, dirty_hint.x2)
            y1 = min(h, dirty_hint.y2)
            if x1 <= x0 or y1 <= y0:
                return self.get_fog_mask_array(target_id)
            prev_sub = prev[y0:y1, x0:x1]
            new_sub = new_mask[y0:y1, x0:x1]
            if np.array_equal(prev_sub, new_sub):
                return self.get_fog_mask_array(target_id)
            diff_rect = RectI(x0, y0, x1 - x0, y1 - y0)
        else:
            diff = prev != new_mask
            if not np.any(diff):
                return self.get_fog_mask_array(target_id)
            ys, xs = np.nonzero(diff)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            diff_rect = RectI(x0, y0, x1 - x0, y1 - y0)
            prev_sub = prev[y0:y1, x0:x1]
            new_sub = new_mask[y0:y1, x0:x1]

        cmd = FogMaskEditCommand(
            mask_id=target_id,
            rect=diff_rect,
            prev_crop_z=zlib.compress(np.ascontiguousarray(prev_sub, dtype=np.uint8).tobytes(), 1),
            new_crop_z=zlib.compress(np.ascontiguousarray(new_sub, dtype=np.uint8).tobytes(), 1),
            label=label,
        )
        self.undo_stack.push_and_execute(cmd, self)
        if (
            operation is not None
            and self.manifest is not None
            and self.manifest.fog_mask is not None
        ):
            entry = self.manifest.fog_mask.get_mask_entry(target_id)
            if entry is not None:
                entry.operations.append(operation)
            self.manifest.fog_mask.operations.append(operation)
        return self.get_fog_mask_array(target_id)

    def commit_fog_mask_direct(
        self,
        prev_mask: np.ndarray,
        new_mask: np.ndarray,
        *,
        label: str,
        operation: dict[str, object] | None = None,
        dirty_hint: RectI | None = None,
        mask_id: str | None = None,
    ) -> np.ndarray:
        """Commit an already-painted real-time fog mask stroke with sub-ms cropped undo delta."""
        return self._commit_fog_mask_change(
            new_mask,
            label=label,
            operation=operation,
            prev_override=prev_mask,
            dirty_hint=dirty_hint,
            mask_id=mask_id,
        )

    def apply_fog_brush(
        self,
        points: list[tuple[float, float]] | list[list[float]],
        radius_px: float,
        *,
        erase: bool = False,
        mask_id: str | None = None,
    ) -> np.ndarray:
        from comix_imgedit.core.fog_mask import paint_brush_stroke

        cur = self.get_fog_mask_array(mask_id) if mask_id else self.ensure_fog_mask()
        nxt = paint_brush_stroke(cur, points, radius_px, erase=erase)
        return self._commit_fog_mask_change(
            nxt,
            label="Erase fog mask" if erase else "Paint fog mask",
            operation={
                "op": "erase_brush" if erase else "brush",
                "radius_px": float(radius_px),
                "point_count": len(points),
            },
            mask_id=mask_id,
        )

    def apply_fog_shape(
        self,
        kind: str,
        geometry: dict[str, object],
        *,
        erase: bool = False,
        mask_id: str | None = None,
    ) -> np.ndarray:
        from comix_imgedit.core.fog_mask import (
            apply_circle_mask,
            apply_cloud_stamp,
            apply_ellipse_mask,
            apply_polygon_mask,
            apply_rect_mask,
        )

        cur = self.get_fog_mask_array(mask_id) if mask_id else self.ensure_fog_mask()
        if kind == "rect":
            rect = RectI.from_dict(geometry)  # type: ignore[arg-type]
            nxt = apply_rect_mask(cur, rect, erase=erase)
        elif kind == "circle":
            nxt = apply_circle_mask(
                cur,
                float(geometry["cx"]),  # type: ignore[arg-type]
                float(geometry["cy"]),  # type: ignore[arg-type]
                float(geometry["radius"]),  # type: ignore[arg-type]
                erase=erase,
            )
        elif kind == "ellipse":
            nxt = apply_ellipse_mask(
                cur,
                float(geometry["cx"]),  # type: ignore[arg-type]
                float(geometry["cy"]),  # type: ignore[arg-type]
                float(geometry["rx"]),  # type: ignore[arg-type]
                float(geometry["ry"]),  # type: ignore[arg-type]
                erase=erase,
            )
        elif kind == "cloud":
            nxt = apply_cloud_stamp(
                cur,
                float(geometry["cx"]),  # type: ignore[arg-type]
                float(geometry["cy"]),  # type: ignore[arg-type]
                float(geometry["radius"]),  # type: ignore[arg-type]
                erase=erase,
            )
        elif kind in ("polygon", "freehand"):
            pts = geometry.get("points")
            if not isinstance(pts, list):
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"Fog shape '{kind}' requires 'points' list.",
                )
            nxt = apply_polygon_mask(cur, pts, erase=erase)
        else:
            raise ComixError(ErrorCode.E_INVALID_GEOMETRY, f"Unsupported fog shape '{kind}'.")

        return self._commit_fog_mask_change(
            nxt,
            label=f"{'Erase' if erase else 'Add'} fog {kind}",
            operation={"op": kind, "erase": bool(erase), "geometry": dict(geometry)},
            mask_id=mask_id,
        )

    def morph_fog_mask(self, delta_px: int, *, mask_id: str | None = None) -> np.ndarray:
        from comix_imgedit.core.fog_mask import morph_mask

        cur = self.get_fog_mask_array(mask_id) if mask_id else self.ensure_fog_mask()
        nxt = morph_mask(cur, int(delta_px))
        action = "Expand" if delta_px > 0 else "Contract"
        return self._commit_fog_mask_change(
            nxt,
            label=f"{action} fog mask ({delta_px:+d} px)",
            operation={"op": "morph", "delta_px": int(delta_px)},
            mask_id=mask_id,
        )

    def auto_segment_fog_subject(
        self,
        *,
        sensitivity: float = 0.5,
        seed_rect: RectI | None = None,
        mask_id: str | None = None,
    ) -> np.ndarray:
        from comix_imgedit.core.fog_mask import auto_segment_subject

        self._require_open()
        if self.base_raster is None:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                "Auto-segmentation requires the original base image.",
            )
        self.ensure_fog_mask()
        nxt = auto_segment_subject(
            self.base_raster.data, sensitivity=sensitivity, seed_rect=seed_rect
        )
        return self._commit_fog_mask_change(
            nxt,
            label="Auto-segment fog subject",
            operation={"op": "auto_segment", "sensitivity": float(sensitivity)},
            mask_id=mask_id,
        )

    def clear_fog_mask(self, *, mask_id: str | None = None) -> np.ndarray:
        from comix_imgedit.core.fog_mask import empty_fog_mask

        cur = self.get_fog_mask_array(mask_id) if mask_id else self.ensure_fog_mask()
        nxt = empty_fog_mask(cur.shape[1], cur.shape[0])
        return self._commit_fog_mask_change(
            nxt,
            label="Clear fog mask",
            operation={"op": "clear"},
            mask_id=mask_id,
        )

    def set_fog_visible(self, visible: bool) -> None:
        self.fog_visible = bool(visible)
        if self.manifest is not None:
            spec = self._ensure_fog_spec()
            spec.enabled = self.fog_visible
            self.persist_manifest()

    def set_fog_view_mode(self, view_mode: str) -> None:
        if view_mode not in ("fog_preview", "export_preview", "original", "reconstructed"):
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY, f"Unsupported fog view_mode '{view_mode}'."
            )
        self.fog_view_mode = view_mode
        if self.manifest is not None:
            spec = self._ensure_fog_spec()
            spec.view_mode = view_mode
            self.persist_manifest()

    def set_fog_blending(self, enabled: bool, radius_px: int) -> None:
        self.fog_blend_enabled = bool(enabled)
        self.fog_blend_radius_px = max(0, int(radius_px))
        if self.manifest is not None:
            spec = self._ensure_fog_spec()
            spec.blend_enabled = self.fog_blend_enabled
            spec.blend_radius_px = self.fog_blend_radius_px
            self.persist_manifest()

    def get_effective_fog_protection_mask(self) -> np.ndarray:
        """Protection geometry governing reconstruction (prefers bound export snapshot)."""
        self._require_open()
        if self.fog_edited_bg is not None and self.fog_applied_protection_mask is not None:
            return self.fog_applied_protection_mask
        return self.get_combined_fog_mask()

    def get_fog_reconstructed_raster(self) -> np.ndarray:
        """Return lossless reconstructed raster (original inside protection + edited_bg outside)."""
        from comix_imgedit.core.fog_mask import reconstruct_with_fog_protection

        self._require_open()
        assert self.base_raster is not None
        if self.fog_edited_bg is None:
            return np.ascontiguousarray(self.base_raster.data.copy())
        mask = self.get_effective_fog_protection_mask()
        return reconstruct_with_fog_protection(
            self.base_raster.data,
            self.fog_edited_bg,
            mask,
            blend_enabled=self.fog_blend_enabled,
            blend_radius_px=self.fog_blend_radius_px,
        )

    def get_fog_underlay_raster(self) -> np.ndarray:
        """Return the base/reconstructed image underneath the real-time fog overlay."""
        self._require_open()
        assert self.base_raster is not None
        if self.fog_view_mode == "original" or self.fog_edited_bg is None:
            return self.base_raster.data
        if self.fog_view_mode == "export_preview" and self.fog_visible:
            return self.fog_edited_bg
        return self.get_fog_reconstructed_raster()

    def get_fog_display_raster(self) -> np.ndarray:
        """Return viewport display buffer for the active fog view mode & visibility."""
        from comix_imgedit.core.fog_mask import render_fog_preview

        self._require_open()
        assert self.base_raster is not None
        if not self.fog_masks:
            self.ensure_fog_mask()
        display_mask = self.get_combined_fog_mask()
        if self.fog_view_mode == "reconstructed" or not self.fog_visible:
            return self.get_fog_reconstructed_raster()
        return render_fog_preview(
            self.base_raster.data,
            self.fog_edited_bg,
            display_mask,
            view_mode=self.fog_view_mode,
            fog_visible=self.fog_visible,
            blend_enabled=self.fog_blend_enabled,
            blend_radius_px=self.fog_blend_radius_px,
        )

    def export_fog_masked_image(
        self,
        out_path: Path | str,
        *,
        scope: str = "active",
        mask_ids: Sequence[str] | None = None,
    ) -> Path:
        """Export opaque-white fog-masked PNG and record its immutable protection snapshot."""
        from comix_imgedit.core.fog_mask import render_fog_export

        self._require_open()
        assert self.manifest is not None and self.base_raster is not None
        assert self.project_dir is not None
        self.ensure_fog_mask()
        spec = self._ensure_fog_spec()

        if mask_ids is not None:
            chosen_ids = [mid for mid in mask_ids if mid in self.fog_masks]
        elif scope == "selected":
            chosen_ids = (
                [self.selected_fog_mask_id]
                if (self.selected_fog_mask_id and self.selected_fog_mask_id in self.fog_masks)
                else []
            )
        else:
            chosen_ids = [m.id for m in spec.masks if m.active and m.id in self.fog_masks]

        union_mask = self.get_combined_fog_mask(chosen_ids)
        bg_src = self.fog_edited_bg if self.fog_edited_bg is not None else self.base_raster.data
        exported = render_fog_export(bg_src, union_mask)

        export_id = f"fx_{uuid.uuid4().hex[:12]}"
        snap_rel = f"fog/exports/{export_id}.mask.png"
        snap_path = self.project_dir / snap_rel
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        self.codec.save_mask_png(union_mask, snap_path)
        self.fog_export_snapshots[export_id] = union_mask.copy()

        target = Path(out_path)
        snap = FogExportSnapshot(
            export_id=export_id,
            mask_ids=chosen_ids,
            mask_path=snap_rel,
            mask_sha256=self.engine.mask_sha256(union_mask),
            area_px=int(np.count_nonzero(union_mask > 0)),
            exported_to=target.name,
            exported_at=datetime.now(UTC).isoformat(),
        )
        spec.export_snapshots.append(snap)
        spec.last_export_id = export_id
        self.persist_manifest()

        self.codec.save_png(
            exported,
            target,
            icc_profile=self._current_icc_profile(),
            text_metadata={"comix:fog_export": f"{self.manifest.project_id}/{export_id}"},
        )
        return target

    def resolve_fog_reimport_protection(
        self,
        candidate: CanonicalRaster | None = None,
        *,
        export_id: str | None = None,
    ) -> tuple[np.ndarray, str | None, str | None]:
        """Resolve exact protection mask for a reimported background."""
        self._require_open()
        assert self.manifest is not None
        spec = self.manifest.fog_mask

        resolved_id: str | None = None
        if export_id and export_id in self.fog_export_snapshots:
            resolved_id = export_id
        elif candidate is not None and candidate.text_metadata:
            tag = candidate.text_metadata.get("comix:fog_export", "")
            if "/" in tag:
                proj_part, exp_part = tag.split("/", 1)
                if proj_part == self.manifest.project_id and exp_part in self.fog_export_snapshots:
                    resolved_id = exp_part

        if (
            resolved_id is None
            and spec is not None
            and spec.last_export_id
            and spec.last_export_id in self.fog_export_snapshots
        ):
            resolved_id = spec.last_export_id

        if resolved_id is not None and spec is not None:
            snap = spec.get_export_snapshot(resolved_id)
            return (
                self.fog_export_snapshots[resolved_id],
                resolved_id,
                snap.mask_path if snap else f"fog/exports/{resolved_id}.mask.png",
            )

        return self.get_combined_fog_mask(), None, None

    def prepare_fog_background_raster_reimport(
        self,
        candidate: CanonicalRaster,
        source_name: str,
        *,
        export_id: str | None = None,
    ) -> tuple[CanonicalRaster, FogReimportStats, np.ndarray, str | None]:
        """Validate an already-decoded (or resized) background raster against export protection."""
        from comix_imgedit.core.fog_mask import compute_fog_reimport_stats

        self._require_open()
        assert self.manifest is not None and self.base_raster is not None
        if candidate.orientation_applied != 1:
            raise ComixError(
                ErrorCode.E_SIZE_MISMATCH,
                f"{source_name} carries non-canonical EXIF orientation "
                f"{candidate.orientation_applied}; save upright canonical PNG instead.",
                {"orientation_applied": candidate.orientation_applied},
            )
        prot_mask, resolved_exp_id, _prot_path = self.resolve_fog_reimport_protection(
            candidate, export_id=export_id
        )
        current_bg = (
            self.fog_edited_bg if self.fog_edited_bg is not None else self.base_raster.data
        )
        raw_stats = compute_fog_reimport_stats(
            self.base_raster.data, current_bg, candidate.data, prot_mask
        )
        base_icc = self._current_icc_profile()
        profile_match = base_icc == candidate.icc_profile
        warnings_list = list(candidate.notices)
        if not profile_match:
            warnings_list.append("Reimported background ICC profile differs from base canvas.")
        stats = FogReimportStats(
            width=raw_stats.width,
            height=raw_stats.height,
            expected_width=raw_stats.expected_width,
            expected_height=raw_stats.expected_height,
            changed_background_px=raw_stats.changed_background_px,
            changed_protected_px=raw_stats.changed_protected_px,
            protected_px=raw_stats.protected_px,
            background_px=raw_stats.background_px,
            bit_depth_ok=candidate.source_bit_depth == 8,
            profile_match=profile_match,
            warnings=tuple(warnings_list),
            diff_heatmap=raw_stats.diff_heatmap,
        )
        return candidate, stats, prot_mask, resolved_exp_id

    def prepare_fog_background_reimport(
        self,
        png_path: Path | str,
        *,
        confirm_16bit_downconvert: bool = False,
        export_id: str | None = None,
    ) -> tuple[CanonicalRaster, FogReimportStats]:
        """Validate dimensions, orientation, ICC, and compute diff for edited background PNG."""
        self._require_open()
        src = Path(png_path)
        candidate = self.codec.decode_image(
            src, confirm_16bit_downconvert=confirm_16bit_downconvert
        )
        cand, stats, _mask, _exp_id = self.prepare_fog_background_raster_reimport(
            candidate, src.name, export_id=export_id
        )
        return cand, stats

    def apply_fog_background_reimport(
        self,
        candidate: CanonicalRaster,
        source_name: str,
        *,
        export_id: str | None = None,
    ) -> np.ndarray:
        """Store edited background blob + immutable export protection mask (undoable)."""
        self._require_open()
        assert self.manifest is not None and self.project_dir is not None
        self.ensure_fog_mask()
        spec = self._ensure_fog_spec()

        if (candidate.width, candidate.height) != (
            self.manifest.canvas.width,
            self.manifest.canvas.height,
        ):
            raise ComixError(
                ErrorCode.E_SIZE_MISMATCH,
                f"{source_name} is {candidate.width}x{candidate.height} px; expected "
                f"{self.manifest.canvas.width}x{self.manifest.canvas.height} px.",
            )

        prot_mask, resolved_exp_id, prot_path = self.resolve_fog_reimport_protection(
            candidate, export_id=export_id
        )
        if prot_path is None:
            snap_id = f"fx_reimp_{uuid.uuid4().hex[:10]}"
            prot_path = f"fog/exports/{snap_id}.mask.png"
            sp = self.project_dir / prot_path
            sp.parent.mkdir(parents=True, exist_ok=True)
            self.codec.save_mask_png(prot_mask, sp)
            self.fog_export_snapshots[snap_id] = prot_mask.copy()
            resolved_exp_id = snap_id
            spec.export_snapshots.append(
                FogExportSnapshot(
                    export_id=snap_id,
                    mask_ids=[m.id for m in spec.masks if m.active],
                    mask_path=prot_path,
                    mask_sha256=self.engine.mask_sha256(prot_mask),
                    area_px=int(np.count_nonzero(prot_mask > 0)),
                    exported_to=source_name,
                    exported_at=datetime.now(UTC).isoformat(),
                )
            )

        sha = self.engine.raster_sha256(candidate.data)
        self.store.store_blob(
            self.project_dir,
            candidate.data,
            sha,
            icc_profile=self._current_icc_profile(),
        )
        new_ref = ContentRef(
            path=f"blobs/{sha}.png",
            raster_sha256=sha,
            imported_from=source_name,
            imported_at=datetime.now(UTC).isoformat(),
        )
        cmd = FogBackgroundReplaceCommand(
            prev_bg_ref=spec.edited_background,
            new_bg_ref=new_ref,
            prev_export_id=spec.applied_export_id,
            new_export_id=resolved_exp_id,
            prev_prot_path=spec.applied_protection_mask_path,
            new_prot_path=prot_path,
        )
        self.undo_stack.push_and_execute(cmd, self)
        return self.get_fog_reconstructed_raster()

    def export_fog_reconstructed_image(self, out_path: Path | str) -> Path:
        """Export final reconstructed lossless PNG (white export fog is NEVER baked in)."""
        self._require_open()
        reconstructed = self.get_fog_reconstructed_raster()
        target = Path(out_path)
        self.codec.save_png(
            reconstructed,
            target,
            icc_profile=self._current_icc_profile(),
        )
        return target

    def _require_open(self) -> None:
        if not self.is_open:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                "No image is currently open.",
            )
