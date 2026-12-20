"""Qt-free application controller and content-addressed undo/redo command stack."""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from comix_imgedit.contracts import (
    PNG_TEXT_KEY,
    CanonicalRaster,
    CodecProtocol,
    ComixError,
    ContentRef,
    EngineProtocol,
    ErrorCode,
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
            doc.patches.pop(seg.id, None)
        else:
            doc.patches[seg.id] = doc.load_blob_patch(self.prev_current.path)
        seg.content.current = self.prev_current
        seg.state = self.prev_state
        seg.revision = self.prev_revision
        doc.refresh_composite_region(seg.export_rect)
        doc.persist_manifest()
        return seg.export_rect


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
        self.undo_stack = UndoStack()

    @property
    def is_open(self) -> bool:
        return (
            self.manifest is not None
            and self.base_raster is not None
            and self.composite_raster is not None
            and self.project_dir is not None
        )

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
        dup = SegmentRecord(
            id=new_id,
            name=f"{src.name} copy",
            kind=src.kind,
            state=SegmentState.DRAFT,
            z=next_z,
            bbox=src.bbox,
            export_rect=src.export_rect,
            geometry=dict(src.geometry) if src.geometry is not None else None,
            mask=MaskSpec(encoding="full_rect", area_px=src.bbox.area),
            feather=src.feather,
            context_margin_px=src.context_margin_px,
        )
        if src.id in self.masks:
            self.masks[new_id] = self.masks[src.id].copy()
        self.manifest.segments.append(dup)
        self.persist_manifest()
        return dup

    def export_segment(self, seg_id: str, out_path: Path | str | None = None) -> Path:
        self._require_open()
        assert self.manifest is not None
        assert self.base_raster is not None
        assert self.project_dir is not None

        seg = self.get_segment(seg_id)
        mask = self.masks.get(seg.id)
        orig_patch = self.engine.extract_patch(
            self.base_raster.data, seg.export_rect, mask=mask, bbox=seg.bbox
        )

        piece_path = self.project_dir / "pieces" / f"{seg.id}.png"
        if seg.content.original is None or not piece_path.exists():
            piece_path = self.store.save_piece(
                self.project_dir, self.manifest, seg, orig_patch, mask=mask
            )
        if seg.content.current is None:
            seg.state = SegmentState.EXPORTED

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
                    icc_profile=self.base_raster.icc_profile,
                    text_metadata=metadata,
                )
            result_path = target
        else:
            if seg.content.current is not None and seg.id in self.patches:
                self.codec.save_png(
                    active_patch,
                    piece_path,
                    icc_profile=self.base_raster.icc_profile,
                    text_metadata=metadata,
                )
            result_path = piece_path

        self.persist_manifest()
        return result_path

    def extract_segment_current_patch(self, seg_id: str) -> np.ndarray:
        """Return the segment's active patch if replaced, otherwise extracted base patch."""
        self._require_open()
        assert self.base_raster is not None
        seg = self.get_segment(seg_id)
        if seg.content.current is not None and seg.id in self.patches:
            return self.patches[seg.id].copy()
        return self.engine.extract_patch(
            self.base_raster.data,
            seg.export_rect,
            mask=self.masks.get(seg.id),
            bbox=seg.bbox,
        )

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
        assert self.base_raster is not None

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
        mask = self.masks.get(seg.id)
        raw_stats = self.engine.compute_replace_stats(
            reference_patch,
            candidate.data,
            mask=mask,
            bbox=seg.bbox,
            export_rect=seg.export_rect,
        )

        base_icc = self.base_raster.icc_profile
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
        assert self.base_raster is not None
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

        if seg.content.original is None:
            mask = self.masks.get(seg.id)
            orig_patch = self.engine.extract_patch(
                self.base_raster.data, seg.export_rect, mask=mask, bbox=seg.bbox
            )
            self.store.save_piece(self.project_dir, self.manifest, seg, orig_patch, mask=mask)

        sha = self.engine.raster_sha256(arr)
        blob_path = self.store.store_blob(
            self.project_dir,
            arr,
            sha,
            icc_profile=self.base_raster.icc_profile,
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

    def undo(self) -> RectI | None:
        self._require_open()
        return self.undo_stack.undo(self)

    def redo(self) -> RectI | None:
        self._require_open()
        return self.undo_stack.redo(self)

    def export_image(self, out_path: Path | str) -> Path:
        self._require_open()
        assert self.composite_raster is not None
        assert self.base_raster is not None
        target = Path(out_path)
        self.codec.save_png(
            self.composite_raster,
            target,
            icc_profile=self.base_raster.icc_profile,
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
        assert self.base_raster is not None
        assert self.manifest is not None

        sub_canvas = self.base_raster.data[region.y : region.y2, region.x : region.x2].copy()
        active: list[SegmentRecord] = []
        for s in self.manifest.segments:
            is_override = override_seg_id is not None and s.id == override_seg_id
            if is_override or (s.content.current is not None and s.id in self.patches):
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
            mask = self.masks.get(s.id)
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

    def _require_open(self) -> None:
        if not self.is_open:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                "No image is currently open.",
            )
