"""Headless, Qt-free MCP server for Comix Fix (comix-imgedit).

Exposes pixel-exact image segmentation, native-size lossless piece export,
non-destructive external-editor (e.g. Krita MCP) round-trip validation and
compositing, deterministic layout generators, and base-free reconstruction over
the Model Context Protocol (stdio by default, optional streamable-http).

Strict invariants:
- Zero Qt imports (fast startup, headless-safe, thread/process friendly).
- Zero stdout noise (all diagnostics go to stderr so stdio JSON-RPC stays clean).
- Structured JSON responses with canonical ErrorCodes on every failure.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from comix_imgedit import __version__
from comix_imgedit.app.document import DocumentController
from comix_imgedit.contracts import (
    ComixError,
    ErrorCode,
    RectI,
    SegmentKind,
    SegmentRecord,
)
from comix_imgedit.core import (
    Engine,
    ownership_sha256,
    rasterize_ellipse,
    rasterize_path,
    rasterize_polygon,
)
from comix_imgedit.io import Codec, ProjectStore

logger = logging.getLogger("comix_imgedit.mcp")

DEFAULT_OUTPUT_DIR = Path(r"B:\Graphics\Krita\comix-edit")
REPO_ROOT = Path(__file__).resolve().parents[2]

MCP_INSTRUCTIONS = (
    "Comix Fix MCP Server: pixel-exact image segmentation, lossless external-editor "
    "round-trip compositing, and non-destructive Foreground Protection / Fog Masking. "
    "Canonical integer coordinates [x, x+w) x [y, y+h) top-left origin. "
    "Patch workflow: open_image -> add_rect_segment / add_shape_segment -> export_piece -> "
    "edit exported PNG in Krita (keep exact width x height!) -> preview_replace -> "
    "apply_replace -> export_image. "
    "Fog Mask workflow: open_image -> fog_edit_mask -> fog_export_masked (opaque white mask) -> "
    "edit background externally -> fog_preview_reimport -> fog_apply_reimport -> "
    "fog_export_reconstructed (exact protected foreground + edited background)."
)


def detect_krita_headless() -> Path | None:
    """Detect Krita executable without importing Qt."""
    candidates: list[Path] = []
    env_override = os.environ.get("COMIX_KRITA_PATH")
    if env_override:
        candidates.append(Path(env_override))
    candidates.extend(
        [
            Path(r"B:\apps\Krita\bin\krita.exe"),
            Path(r"B:\apps\Krita\krita.exe"),
            Path(r"C:\Program Files\Krita (x64)\bin\krita.exe"),
        ]
    )
    prog_files = Path(r"C:\Program Files")
    if prog_files.is_dir():
        candidates.extend(sorted(prog_files.glob("Krita*/bin/krita.exe")))
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        lp = Path(local_appdata) / "Programs"
        if lp.is_dir():
            candidates.extend(sorted(lp.glob("Krita*/bin/krita.exe")))
    which_k = shutil.which("krita")
    if which_k:
        candidates.append(Path(which_k))
    for p in candidates:
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


def _ok(data: dict[str, Any]) -> dict[str, Any]:
    out = {"ok": True}
    out.update(data)
    return out


def _err(
    code: ErrorCode | str,
    message: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "ok": False,
        "error_code": code.value if isinstance(code, ErrorCode) else str(code),
        "message": message,
        "details": details or {},
    }


def _segment_summary(seg: SegmentRecord) -> dict[str, Any]:
    return {
        "id": seg.id,
        "name": seg.name,
        "kind": seg.kind.value if isinstance(seg.kind, SegmentKind) else str(seg.kind),
        "state": seg.state.value,
        "z": int(seg.z),
        "bbox": seg.bbox.to_dict(),
        "export_rect": seg.export_rect.to_dict(),
        "area_px": int(seg.mask.area_px) if seg.mask and seg.mask.area_px > 0 else seg.bbox.area,
        "feather": seg.feather.to_dict(),
        "context_margin_px": int(seg.context_margin_px),
        "revision": int(seg.revision),
        "original_path": seg.content.original.path if seg.content.original else None,
        "current_path": seg.content.current.path if seg.content.current else None,
    }


@dataclass
class _SessionEntry:
    session_id: str
    controller: DocumentController
    output_dir: Path
    temp_extract_dir: Path | None = None


class ComixMCPBackend:
    """Stateful, Qt-free multi-session backend shared by all MCP tool handlers."""

    def __init__(self, default_output_dir: Path | str | None = None) -> None:
        env_out = os.environ.get("COMIX_OUTPUT_DIR")
        if default_output_dir is not None:
            self._default_output_dir = Path(default_output_dir)
        elif env_out:
            self._default_output_dir = Path(env_out)
        else:
            self._default_output_dir = DEFAULT_OUTPUT_DIR

        self._engine = Engine()
        self._codec = Codec()
        self._store = ProjectStore()
        self._sessions: dict[str, _SessionEntry] = {}
        self._active_session_id: str | None = None

    @property
    def default_output_dir(self) -> Path:
        return self._default_output_dir

    def _ensure_dir(self, folder: Path) -> Path:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            return folder
        except OSError:
            fallback = Path.home() / "Pictures" / "comix-edit"
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback

    def _resolve_session(self, session_id: str | None) -> _SessionEntry:
        sid = session_id or self._active_session_id
        if not sid or sid not in self._sessions:
            raise ComixError(
                ErrorCode.E_UNKNOWN_ID,
                f"Session '{sid}' not found. Call open_image or open_project first.",
                {"session_id": sid, "available_sessions": sorted(self._sessions.keys())},
            )
        return self._sessions[sid]

    def _make_controller(self, project_dir: Path | None = None) -> DocumentController:
        return DocumentController(
            engine=self._engine,
            codec=self._codec,
            store=self._store,
            workspace_root=project_dir,
        )

    def status(self) -> dict[str, Any]:
        krita = detect_krita_headless()
        sessions_info = []
        for sid, entry in self._sessions.items():
            m = entry.controller.manifest
            sessions_info.append(
                {
                    "session_id": sid,
                    "mode": m.mode if m else None,
                    "canvas": [m.canvas.width, m.canvas.height] if m else None,
                    "segment_count": len(m.segments) if m else 0,
                    "output_dir": str(entry.output_dir),
                    "project_dir": str(entry.controller.project_dir)
                    if entry.controller.project_dir
                    else None,
                }
            )
        return _ok(
            {
                "server": "comix-fix-mcp",
                "version": __version__,
                "default_output_dir": str(self._default_output_dir),
                "krita_path": str(krita) if krita else None,
                "active_session_id": self._active_session_id,
                "sessions": sessions_info,
            }
        )

    def set_output_dir(self, path: str, session_id: str | None = None) -> dict[str, Any]:
        target = Path(path)
        self._default_output_dir = target
        if session_id and session_id in self._sessions:
            self._sessions[session_id].output_dir = target
        elif self._active_session_id and self._active_session_id in self._sessions:
            self._sessions[self._active_session_id].output_dir = target
        ensured = self._ensure_dir(target)
        return _ok({"output_dir": str(ensured)})

    def open_image(
        self,
        image_path: str,
        *,
        project_dir: str | None = None,
        session_id: str | None = None,
        confirm_16bit_downconvert: bool = False,
    ) -> dict[str, Any]:
        sid = session_id or f"sess_{uuid.uuid4().hex[:8]}"
        pdir = Path(project_dir) if project_dir else None
        ctrl = self._make_controller(project_dir=pdir)
        manifest = ctrl.open_image(
            Path(image_path),
            project_dir=pdir,
            confirm_16bit_downconvert=confirm_16bit_downconvert,
        )
        entry = _SessionEntry(
            session_id=sid,
            controller=ctrl,
            output_dir=self._default_output_dir,
        )
        self._sessions[sid] = entry
        self._active_session_id = sid
        assert ctrl.base_raster is not None and ctrl.composite_raster is not None
        return _ok(
            {
                "session_id": sid,
                "project_id": manifest.project_id,
                "project_dir": str(ctrl.project_dir),
                "output_dir": str(entry.output_dir),
                "mode": manifest.mode,
                "canvas": manifest.canvas.to_dict(),
                "orientation_applied": ctrl.base_raster.orientation_applied,
                "base_sha256": self._engine.raster_sha256(ctrl.base_raster.data),
                "composite_sha256": self._engine.raster_sha256(ctrl.composite_raster),
                "notices": list(ctrl.base_raster.notices),
            }
        )

    def open_project(
        self,
        project_path: str,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        sid = session_id or f"sess_{uuid.uuid4().hex[:8]}"
        src = Path(project_path)
        ctrl = self._make_controller()
        temp_extract: Path | None = None
        if src.is_file() and src.suffix.lower() == ".cxpz":
            temp_extract = Path(tempfile.mkdtemp(prefix="comix_mcp_bundle_"))
            manifest = ctrl.import_bundle(src, temp_extract / "project.cxproj")
        else:
            manifest = ctrl.open_project(src)
        entry = _SessionEntry(
            session_id=sid,
            controller=ctrl,
            output_dir=self._default_output_dir,
            temp_extract_dir=temp_extract,
        )
        self._sessions[sid] = entry
        self._active_session_id = sid
        comp_sha = (
            self._engine.raster_sha256(ctrl.composite_raster)
            if ctrl.composite_raster is not None
            else None
        )
        cov = None
        if ctrl.last_coverage_report is not None:
            r = ctrl.last_coverage_report
            cov = {
                "is_complete": r.is_complete,
                "covered_pixels": r.covered_pixels,
                "missing_pixels": r.missing_pixels,
                "missing_segment_ids": list(r.missing_segment_ids),
            }
        return _ok(
            {
                "session_id": sid,
                "project_id": manifest.project_id,
                "project_dir": str(ctrl.project_dir),
                "mode": manifest.mode,
                "reconstruction_mode": ctrl.reconstruction_mode,
                "has_base": ctrl.base_raster is not None,
                "canvas": manifest.canvas.to_dict(),
                "composite_sha256": comp_sha,
                "coverage": cov,
                "segments": [_segment_summary(s) for s in manifest.segments],
            }
        )

    def inspect_session(self, session_id: str | None = None) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        assert ctrl.manifest is not None
        comp_sha = (
            self._engine.raster_sha256(ctrl.composite_raster)
            if ctrl.composite_raster is not None
            else None
        )
        return _ok(
            {
                "session_id": entry.session_id,
                "project_id": ctrl.manifest.project_id,
                "project_dir": str(ctrl.project_dir) if ctrl.project_dir else None,
                "output_dir": str(entry.output_dir),
                "mode": ctrl.manifest.mode,
                "reconstruction_mode": ctrl.reconstruction_mode,
                "canvas": ctrl.manifest.canvas.to_dict(),
                "composite_sha256": comp_sha,
                "can_undo": ctrl.undo_stack.can_undo,
                "can_redo": ctrl.undo_stack.can_redo,
                "roi": ctrl.roi.to_dict() if ctrl.roi else None,
                "segments": [_segment_summary(s) for s in ctrl.manifest.segments],
            }
        )

    def add_rect_segment(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        *,
        name: str | None = None,
        context_margin_px: int = 0,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        seg = ctrl.add_rect_segment(RectI(int(x), int(y), int(w), int(h)), name=name)
        if context_margin_px > 0:
            seg = ctrl.set_segment_context_margin(seg.id, int(context_margin_px))
        return _ok({"session_id": entry.session_id, "segment": _segment_summary(seg)})

    def add_shape_segment(
        self,
        kind: Literal["ellipse", "polygon", "bezier", "freehand"],
        geometry: dict[str, Any],
        *,
        name: str | None = None,
        context_margin_px: int = 0,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        assert ctrl.manifest is not None
        cw, ch = ctrl.manifest.canvas.width, ctrl.manifest.canvas.height

        if kind == "ellipse":
            for req in ("cx", "cy", "rx", "ry"):
                if req not in geometry:
                    raise ComixError(
                        ErrorCode.E_INVALID_GEOMETRY,
                        f"Ellipse geometry missing required field '{req}'.",
                    )
            mask_full = rasterize_ellipse(
                float(geometry["cx"]),
                float(geometry["cy"]),
                float(geometry["rx"]),
                float(geometry["ry"]),
                cw,
                ch,
            )
            seg_kind = SegmentKind.ELLIPSE
            geom_doc = {"type": "ellipse", "coord_space": "canonical_px", **geometry}
        elif kind in ("polygon", "freehand"):
            pts = geometry.get("points")
            if not isinstance(pts, list) or len(pts) < 3:
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    f"{kind} requires 'points' list with at least 3 [x, y] pairs.",
                )
            poly = [(float(p[0]), float(p[1])) for p in pts]
            mask_full = rasterize_polygon([poly], cw, ch)
            seg_kind = SegmentKind.POLYGON if kind == "polygon" else SegmentKind.FREEHAND
            geom_doc = {
                "type": "polygon",
                "closed": True,
                "coord_space": "canonical_px",
                "points": [[p[0], p[1]] for p in poly],
            }
        elif kind == "bezier":
            cmds = geometry.get("commands")
            if not isinstance(cmds, list) or not cmds:
                raise ComixError(
                    ErrorCode.E_INVALID_GEOMETRY,
                    "bezier geometry requires non-empty 'commands' list (SVG M/L/C/Z).",
                )
            mask_full = rasterize_path(cmds, cw, ch)
            seg_kind = SegmentKind.BEZIER
            geom_doc = {
                "type": "path",
                "closed": True,
                "fill_rule": "nonzero",
                "coord_space": "canonical_px",
                "commands": cmds,
            }
        else:
            raise ComixError(ErrorCode.E_INVALID_GEOMETRY, f"Unsupported shape kind '{kind}'.")

        seg = ctrl.add_vector_segment(seg_kind, geom_doc, mask_full=mask_full, name=name)
        if context_margin_px > 0:
            seg = ctrl.set_segment_context_margin(seg.id, int(context_margin_px))
        return _ok({"session_id": entry.session_id, "segment": _segment_summary(seg)})

    def cut_segment(
        self,
        segment_id: str,
        polyline: list[list[float]],
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        pts = [(float(p[0]), float(p[1])) for p in polyline]
        seg_a, seg_b = entry.controller.cut_segment(segment_id, pts)
        return _ok(
            {
                "session_id": entry.session_id,
                "segments": [_segment_summary(seg_a), _segment_summary(seg_b)],
            }
        )

    def generate_layout(
        self,
        layout_type: Literal["grid_rows_cols", "grid_tiles", "bsp_rects", "jigsaw_grid"],
        *,
        rows: int | None = None,
        cols: int | None = None,
        tile_w: int | None = None,
        tile_h: int | None = None,
        merge_remainder: bool = False,
        target_pieces: int | None = None,
        min_size: int = 32,
        max_size: int | None = None,
        seed: int = 0,
        tab_ratio: float = 0.22,
        roi: dict[str, int] | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        roi_rect = RectI.from_dict(roi) if roi is not None else None
        params: dict[str, Any] = {"roi": roi_rect}
        if layout_type == "grid_rows_cols":
            params.update({"rows": int(rows or 3), "cols": int(cols or 3)})
        elif layout_type == "grid_tiles":
            params.update(
                {
                    "tile_w": int(tile_w or 256),
                    "tile_h": int(tile_h or 256),
                    "merge_remainder": bool(merge_remainder),
                }
            )
        elif layout_type == "bsp_rects":
            params.update(
                {
                    "target_pieces": int(target_pieces or 8),
                    "seed": int(seed),
                    "min_size": int(min_size),
                    "max_size": int(max_size) if max_size is not None else None,
                }
            )
        elif layout_type == "jigsaw_grid":
            params.update(
                {
                    "rows": int(rows or 3),
                    "cols": int(cols or 3),
                    "seed": int(seed),
                    "tab_ratio": float(tab_ratio),
                }
            )
        segs = ctrl.apply_generator_layout(layout_type, **params)
        own_sha = (
            ownership_sha256(ctrl.ownership_map) if ctrl.ownership_map is not None else None
        )
        return _ok(
            {
                "session_id": entry.session_id,
                "mode": ctrl.manifest.mode if ctrl.manifest else "partition",
                "piece_count": len(segs),
                "ownership_sha256": own_sha,
                "generator": (
                    ctrl.manifest.generator.to_dict()
                    if ctrl.manifest and ctrl.manifest.generator
                    else None
                ),
                "segments": [_segment_summary(s) for s in segs],
            }
        )

    def export_piece(
        self,
        segment_id: str,
        *,
        out_path: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        seg = ctrl.get_segment(segment_id)
        if out_path is not None:
            target = Path(out_path)
        else:
            target = self._ensure_dir(entry.output_dir) / f"{seg.id}.png"
        saved = ctrl.export_segment(seg.id, out_path=target)
        decoded = self._codec.decode_image(saved)
        return _ok(
            {
                "session_id": entry.session_id,
                "segment_id": seg.id,
                "path": str(saved),
                "width": decoded.width,
                "height": decoded.height,
                "bbox": seg.bbox.to_dict(),
                "export_rect": seg.export_rect.to_dict(),
                "raster_sha256": self._engine.raster_sha256(decoded.data),
                "state": seg.state.value,
            }
        )

    def export_all_pieces(
        self,
        *,
        out_dir: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        target_dir = Path(out_dir) if out_dir else self._ensure_dir(entry.output_dir)
        written = entry.controller.export_all(out_dir=target_dir)
        return _ok(
            {
                "session_id": entry.session_id,
                "out_dir": str(target_dir),
                "file_count": len(written),
                "files": [str(p) for p in written],
            }
        )

    def preview_replace(
        self,
        segment_id: str,
        png_path: str,
        *,
        save_diff_heatmap_path: str | None = None,
        confirm_16bit_downconvert: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        cand, stats = entry.controller.prepare_replace(
            segment_id,
            Path(png_path),
            confirm_16bit_downconvert=confirm_16bit_downconvert,
        )
        heatmap_saved: str | None = None
        if save_diff_heatmap_path and stats.diff_heatmap is not None:
            hp = Path(save_diff_heatmap_path)
            self._codec.save_png(stats.diff_heatmap, hp)
            heatmap_saved = str(hp)
        return _ok(
            {
                "session_id": entry.session_id,
                "segment_id": segment_id,
                "width": stats.width,
                "height": stats.height,
                "expected_width": stats.expected_width,
                "expected_height": stats.expected_height,
                "changed_inside_mask": stats.changed_inside_mask,
                "changed_outside_mask": stats.changed_outside_mask,
                "total_mask_pixels": stats.total_mask_pixels,
                "bit_depth_ok": stats.bit_depth_ok,
                "profile_match": stats.profile_match,
                "warnings": list(stats.warnings),
                "candidate_sha256": self._engine.raster_sha256(cand.data),
                "diff_heatmap_path": heatmap_saved,
            }
        )

    def apply_replace(
        self,
        segment_id: str,
        png_path: str,
        *,
        feather_radius_px: int | None = None,
        confirm_16bit_downconvert: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        src = Path(png_path)
        cand, stats = ctrl.prepare_replace(
            segment_id,
            src,
            confirm_16bit_downconvert=confirm_16bit_downconvert,
        )
        if feather_radius_px is not None:
            ctrl.set_segment_feather(segment_id, feather_radius_px > 0, int(feather_radius_px))
        seg = ctrl.apply_replace(segment_id, cand, source_name=src.name)
        assert ctrl.composite_raster is not None
        return _ok(
            {
                "session_id": entry.session_id,
                "segment": _segment_summary(seg),
                "changed_inside_mask": stats.changed_inside_mask,
                "changed_outside_mask_ignored": stats.changed_outside_mask,
                "warnings": list(stats.warnings),
                "composite_sha256": self._engine.raster_sha256(ctrl.composite_raster),
                "can_undo": ctrl.undo_stack.can_undo,
            }
        )

    def import_folder_batch(
        self,
        folder_path: str,
        *,
        dry_run: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        assert ctrl.manifest is not None
        if dry_run:
            from comix_imgedit.io.batch import match_batch_import_folder

            _acc, report = match_batch_import_folder(
                Path(folder_path), ctrl.manifest, self._codec, self._engine.raster_sha256
            )
        else:
            report = ctrl.import_folder(Path(folder_path))
        comp_sha = (
            self._engine.raster_sha256(ctrl.composite_raster)
            if ctrl.composite_raster is not None
            else None
        )
        return _ok(
            {
                "session_id": entry.session_id,
                "dry_run": dry_run,
                "matched": list(report.matched),
                "unchanged": list(report.unchanged),
                "unmatched": list(report.unmatched),
                "rejected": {
                    fname: {"error_code": code.value, "message": msg}
                    for fname, (code, msg) in report.rejected.items()
                },
                "composite_sha256": comp_sha,
            }
        )

    def undo_redo(
        self,
        action: Literal["undo", "redo"],
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        dirty = ctrl.undo() if action == "undo" else ctrl.redo()
        comp_sha = (
            self._engine.raster_sha256(ctrl.composite_raster)
            if ctrl.composite_raster is not None
            else None
        )
        return _ok(
            {
                "session_id": entry.session_id,
                "action": action,
                "applied": dirty is not None,
                "dirty_rect": dirty.to_dict() if dirty else None,
                "composite_sha256": comp_sha,
                "can_undo": ctrl.undo_stack.can_undo,
                "can_redo": ctrl.undo_stack.can_redo,
            }
        )

    def export_image(
        self,
        *,
        out_path: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        assert ctrl.manifest is not None and ctrl.composite_raster is not None
        if out_path is not None:
            target = Path(out_path)
        else:
            stem = "exported"
            if ctrl.manifest.base and ctrl.manifest.base.source_filename:
                stem = f"{Path(ctrl.manifest.base.source_filename).stem}_edited"
            target = self._ensure_dir(entry.output_dir) / f"{stem}.png"
        saved = ctrl.export_image(target)
        return _ok(
            {
                "session_id": entry.session_id,
                "path": str(saved),
                "width": int(ctrl.composite_raster.shape[1]),
                "height": int(ctrl.composite_raster.shape[0]),
                "raster_sha256": self._engine.raster_sha256(ctrl.composite_raster),
            }
        )

    def rebuild_from_pieces(
        self,
        *,
        out_path: str | None = None,
        allow_incomplete: bool = False,
        coverage_mask_path: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        rebuilt, report = ctrl.rebuild_from_pieces(allow_incomplete=allow_incomplete)
        saved_img: str | None = None
        saved_cov: str | None = None
        if out_path is not None:
            p = Path(out_path)
            self._codec.save_png(rebuilt, p)
            saved_img = str(p)
        if coverage_mask_path is not None and report.coverage_mask is not None:
            cp = Path(coverage_mask_path)
            self._codec.save_mask_png(report.coverage_mask, cp)
            saved_cov = str(cp)
        return _ok(
            {
                "session_id": entry.session_id,
                "is_complete": report.is_complete,
                "canvas": [report.canvas_width, report.canvas_height],
                "total_pixels": report.total_pixels,
                "covered_pixels": report.covered_pixels,
                "missing_pixels": report.missing_pixels,
                "missing_segment_ids": list(report.missing_segment_ids),
                "missing_counts_by_id": dict(report.missing_counts_by_id),
                "rebuilt_sha256": self._engine.raster_sha256(rebuilt),
                "out_path": saved_img,
                "coverage_mask_path": saved_cov,
            }
        )

    def save_project(
        self,
        dest_path: str,
        *,
        as_bundle: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        target = Path(dest_path)
        if as_bundle or target.suffix.lower() == ".cxpz":
            saved = ctrl.export_bundle(target)
        else:
            saved = ctrl.save_project(target)
        return _ok(
            {
                "session_id": entry.session_id,
                "path": str(saved),
                "is_bundle": as_bundle or target.suffix.lower() == ".cxpz",
            }
        )

    # --- Foreground Protection / Fog Masking backend operations ---

    def _fog_summary(self, ctrl: DocumentController) -> dict[str, Any]:
        assert ctrl.manifest is not None
        cw = ctrl.manifest.canvas.width
        ch = ctrl.manifest.canvas.height
        prot = int(np.count_nonzero(ctrl.fog_mask)) if ctrl.fog_mask is not None else 0
        return {
            "protected_px": prot,
            "total_px": cw * ch,
            "coverage_pct": round(100.0 * prot / max(1, cw * ch), 3),
            "fog_visible": ctrl.fog_visible,
            "view_mode": ctrl.fog_view_mode,
            "blend_enabled": ctrl.fog_blend_enabled,
            "blend_radius_px": ctrl.fog_blend_radius_px,
            "has_edited_background": ctrl.fog_edited_bg is not None,
            "can_undo": ctrl.undo_stack.can_undo,
            "can_redo": ctrl.undo_stack.can_redo,
        }

    def fog_edit_mask(
        self,
        operation: Literal[
            "brush", "rect", "circle", "ellipse", "cloud", "polygon", "freehand",
            "morph", "auto_segment", "clear",
        ],
        *,
        geometry: dict[str, Any] | None = None,
        points: list[list[float]] | None = None,
        radius_px: float = 24.0,
        erase: bool = False,
        delta_px: int = 0,
        sensitivity: float = 0.5,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        if operation == "brush":
            pts = points if points is not None else (geometry or {}).get("points", [])
            ctrl.apply_fog_brush(pts, float(radius_px), erase=bool(erase))
        elif operation == "morph":
            ctrl.morph_fog_mask(int(delta_px))
        elif operation == "auto_segment":
            ctrl.auto_segment_fog_subject(sensitivity=float(sensitivity))
        elif operation == "clear":
            ctrl.clear_fog_mask()
        else:
            geom = dict(geometry or {})
            if points is not None and "points" not in geom:
                geom["points"] = points
            ctrl.apply_fog_shape(operation, geom, erase=bool(erase))
        return _ok({"session_id": entry.session_id, "fog": self._fog_summary(ctrl)})

    def fog_set_options(
        self,
        *,
        fog_visible: bool | None = None,
        view_mode: Literal["fog_preview", "export_preview", "original", "reconstructed"]
        | None = None,
        blend_enabled: bool | None = None,
        blend_radius_px: int | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        if fog_visible is not None:
            ctrl.set_fog_visible(bool(fog_visible))
        if view_mode is not None:
            ctrl.set_fog_view_mode(view_mode)
        if blend_enabled is not None or blend_radius_px is not None:
            be_flag = ctrl.fog_blend_enabled if blend_enabled is None else bool(blend_enabled)
            br_val = ctrl.fog_blend_radius_px if blend_radius_px is None else int(blend_radius_px)
            ctrl.set_fog_blending(be_flag, br_val)
        return _ok({"session_id": entry.session_id, "fog": self._fog_summary(ctrl)})

    def fog_export_masked(
        self,
        *,
        out_path: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        assert ctrl.manifest is not None
        if out_path is not None:
            target = Path(out_path)
        else:
            stem = "canvas"
            if ctrl.manifest.base and ctrl.manifest.base.source_filename:
                stem = Path(ctrl.manifest.base.source_filename).stem
            target = self._ensure_dir(entry.output_dir) / f"{stem}_fog_masked.png"
        saved = ctrl.export_fog_masked_image(target)
        decoded = self._codec.decode_image(saved)
        return _ok(
            {
                "session_id": entry.session_id,
                "path": str(saved),
                "width": decoded.width,
                "height": decoded.height,
                "raster_sha256": self._engine.raster_sha256(decoded.data),
                "fog": self._fog_summary(ctrl),
            }
        )

    def fog_preview_reimport(
        self,
        png_path: str,
        *,
        save_diff_heatmap_path: str | None = None,
        confirm_16bit_downconvert: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        cand, stats = entry.controller.prepare_fog_background_reimport(
            Path(png_path), confirm_16bit_downconvert=confirm_16bit_downconvert
        )
        heatmap_saved: str | None = None
        if save_diff_heatmap_path and stats.diff_heatmap is not None:
            hp = Path(save_diff_heatmap_path)
            self._codec.save_png(stats.diff_heatmap, hp)
            heatmap_saved = str(hp)
        return _ok(
            {
                "session_id": entry.session_id,
                "width": stats.width,
                "height": stats.height,
                "expected_width": stats.expected_width,
                "expected_height": stats.expected_height,
                "changed_background_px": stats.changed_background_px,
                "changed_protected_px": stats.changed_protected_px,
                "protected_px": stats.protected_px,
                "background_px": stats.background_px,
                "bit_depth_ok": stats.bit_depth_ok,
                "profile_match": stats.profile_match,
                "warnings": list(stats.warnings),
                "candidate_sha256": self._engine.raster_sha256(cand.data),
                "diff_heatmap_path": heatmap_saved,
            }
        )

    def fog_apply_reimport(
        self,
        png_path: str,
        *,
        blend_enabled: bool | None = None,
        blend_radius_px: int | None = None,
        confirm_16bit_downconvert: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        src = Path(png_path)
        cand, stats = ctrl.prepare_fog_background_reimport(
            src, confirm_16bit_downconvert=confirm_16bit_downconvert
        )
        if blend_enabled is not None or blend_radius_px is not None:
            be_flag = ctrl.fog_blend_enabled if blend_enabled is None else bool(blend_enabled)
            br_val = ctrl.fog_blend_radius_px if blend_radius_px is None else int(blend_radius_px)
            ctrl.set_fog_blending(be_flag, br_val)
        reconstructed = ctrl.apply_fog_background_reimport(cand, source_name=src.name)
        return _ok(
            {
                "session_id": entry.session_id,
                "changed_background_px": stats.changed_background_px,
                "changed_protected_px_ignored": stats.changed_protected_px,
                "warnings": list(stats.warnings),
                "reconstructed_sha256": self._engine.raster_sha256(reconstructed),
                "fog": self._fog_summary(ctrl),
            }
        )

    def fog_export_reconstructed(
        self,
        *,
        out_path: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        ctrl = entry.controller
        assert ctrl.manifest is not None
        if out_path is not None:
            target = Path(out_path)
        else:
            stem = "canvas"
            if ctrl.manifest.base and ctrl.manifest.base.source_filename:
                stem = Path(ctrl.manifest.base.source_filename).stem
            target = self._ensure_dir(entry.output_dir) / f"{stem}_fog_final.png"
        saved = ctrl.export_fog_reconstructed_image(target)
        reconstructed = ctrl.get_fog_reconstructed_raster()
        return _ok(
            {
                "session_id": entry.session_id,
                "path": str(saved),
                "width": int(reconstructed.shape[1]),
                "height": int(reconstructed.shape[0]),
                "raster_sha256": self._engine.raster_sha256(reconstructed),
                "fog": self._fog_summary(ctrl),
            }
        )

    def close_session(self, session_id: str | None = None) -> dict[str, Any]:
        entry = self._resolve_session(session_id)
        entry.controller.cleanup()
        if entry.temp_extract_dir and entry.temp_extract_dir.exists():
            shutil.rmtree(entry.temp_extract_dir, ignore_errors=True)
        self._sessions.pop(entry.session_id, None)
        if self._active_session_id == entry.session_id:
            self._active_session_id = next(iter(self._sessions), None)
        return _ok({"closed_session_id": entry.session_id})


def _safe_call(fn, *args, **kwargs) -> dict[str, Any]:
    try:
        return fn(*args, **kwargs)
    except ComixError as exc:
        return _err(exc.code, exc.message, exc.details)
    except Exception as exc:  # pragma: no cover - defensive boundary
        logger.exception("Unhandled MCP tool error")
        return _err("E_INTERNAL", f"{type(exc).__name__}: {exc}")


def create_mcp_server(
    backend: ComixMCPBackend | None = None,
) -> tuple[MCPServer, ComixMCPBackend]:
    """Construct and wire the Comix Fix MCPServer with all tools and resources."""
    be = backend or ComixMCPBackend()
    mcp = MCPServer(
        name="comix-fix",
        title="Comix Fix — Pixel-Exact Image Segment Editor",
        description=(
            "Headless pixel-exact image segmentation, native-size lossless piece export, "
            "Krita round-trip validation & compositing, and manifest-only reconstruction."
        ),
        instructions=MCP_INSTRUCTIONS,
        version=__version__,
        log_level="WARNING",
    )

    ro = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)
    mut = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False)

    @mcp.tool(annotations=ro)
    def status() -> dict[str, Any]:
        """Return server status, default output dir, detected Krita path, and active sessions."""
        return _safe_call(be.status)

    @mcp.tool(annotations=mut)
    def set_output_dir(path: str, session_id: str | None = None) -> dict[str, Any]:
        """Change default output folder where pieces and exported images are saved."""
        return _safe_call(be.set_output_dir, path, session_id=session_id)

    @mcp.tool(annotations=mut)
    def open_image(
        image_path: str,
        project_dir: str | None = None,
        session_id: str | None = None,
        confirm_16bit_downconvert: bool = False,
    ) -> dict[str, Any]:
        """Open a PNG/JPEG into canonical straight-alpha RGBA8 and start a session."""
        return _safe_call(
            be.open_image,
            image_path,
            project_dir=project_dir,
            session_id=session_id,
            confirm_16bit_downconvert=confirm_16bit_downconvert,
        )

    @mcp.tool(annotations=mut)
    def open_project(project_path: str, session_id: str | None = None) -> dict[str, Any]:
        """Open an existing .cxproj folder or .cxpz bundle (supports base-free reconstruction)."""
        return _safe_call(be.open_project, project_path, session_id=session_id)

    @mcp.tool(annotations=ro)
    def inspect_session(session_id: str | None = None) -> dict[str, Any]:
        """Inspect active canvas size, mode, composite hash, undo state, and all segments."""
        return _safe_call(be.inspect_session, session_id=session_id)

    @mcp.tool(annotations=mut)
    def add_rect_segment(
        x: int,
        y: int,
        w: int,
        h: int,
        name: str | None = None,
        context_margin_px: int = 0,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a canonical integer rectangular segment [x, x+w) x [y, y+h)."""
        return _safe_call(
            be.add_rect_segment,
            x,
            y,
            w,
            h,
            name=name,
            context_margin_px=context_margin_px,
            session_id=session_id,
        )

    @mcp.tool(annotations=mut)
    def add_shape_segment(
        kind: Literal["ellipse", "polygon", "bezier", "freehand"],
        geometry: dict[str, Any],
        name: str | None = None,
        context_margin_px: int = 0,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a curved/vector segment (ellipse, polygon, bezier, freehand) with exact mask."""
        return _safe_call(
            be.add_shape_segment,
            kind,
            geometry,
            name=name,
            context_margin_px=context_margin_px,
            session_id=session_id,
        )

    @mcp.tool(annotations=mut)
    def cut_segment(
        segment_id: str,
        polyline: list[list[float]],
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Split a Draft segment into two complementary disjoint segments along a polyline."""
        return _safe_call(be.cut_segment, segment_id, polyline, session_id=session_id)

    @mcp.tool(annotations=mut)
    def generate_layout(
        layout_type: Literal["grid_rows_cols", "grid_tiles", "bsp_rects", "jigsaw_grid"],
        rows: int | None = None,
        cols: int | None = None,
        tile_w: int | None = None,
        tile_h: int | None = None,
        merge_remainder: bool = False,
        target_pieces: int | None = None,
        min_size: int = 32,
        max_size: int | None = None,
        seed: int = 0,
        tab_ratio: float = 0.22,
        roi: dict[str, int] | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate a deterministic zero-gap, zero-overlap partition layout and ownership map."""
        return _safe_call(
            be.generate_layout,
            layout_type,
            rows=rows,
            cols=cols,
            tile_w=tile_w,
            tile_h=tile_h,
            merge_remainder=merge_remainder,
            target_pieces=target_pieces,
            min_size=min_size,
            max_size=max_size,
            seed=seed,
            tab_ratio=tab_ratio,
            roi=roi,
            session_id=session_id,
        )

    @mcp.tool(annotations=mut)
    def export_piece(
        segment_id: str,
        out_path: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Export one segment at native pixel size to a lossless PNG (freezes placement)."""
        return _safe_call(be.export_piece, segment_id, out_path=out_path, session_id=session_id)

    @mcp.tool(annotations=mut)
    def export_all_pieces(
        out_dir: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Batch-export every segment (and mask PNGs for non-rect shapes) into a folder."""
        return _safe_call(be.export_all_pieces, out_dir=out_dir, session_id=session_id)

    @mcp.tool(annotations=ro)
    def preview_replace(
        segment_id: str,
        png_path: str,
        save_diff_heatmap_path: str | None = None,
        confirm_16bit_downconvert: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Validate an edited PNG without mutating state; returns exact pixel diff stats."""
        return _safe_call(
            be.preview_replace,
            segment_id,
            png_path,
            save_diff_heatmap_path=save_diff_heatmap_path,
            confirm_16bit_downconvert=confirm_16bit_downconvert,
            session_id=session_id,
        )

    @mcp.tool(annotations=mut)
    def apply_replace(
        segment_id: str,
        png_path: str,
        feather_radius_px: int | None = None,
        confirm_16bit_downconvert: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Validate and composite an edited PNG non-destructively (blob-hashed, undoable)."""
        return _safe_call(
            be.apply_replace,
            segment_id,
            png_path,
            feather_radius_px=feather_radius_px,
            confirm_16bit_downconvert=confirm_16bit_downconvert,
            session_id=session_id,
        )

    @mcp.tool(annotations=mut)
    def import_folder_batch(
        folder_path: str,
        dry_run: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Match and import edited PNGs in a folder strictly by segment ID in filename stem."""
        return _safe_call(
            be.import_folder_batch, folder_path, dry_run=dry_run, session_id=session_id
        )

    @mcp.tool(annotations=mut)
    def undo_redo(
        action: Literal["undo", "redo"],
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Undo or redo the latest segment replacement in a session."""
        return _safe_call(be.undo_redo, action, session_id=session_id)

    @mcp.tool(annotations=mut)
    def export_image(
        out_path: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Export the full composited canvas as a lossless RGBA8 PNG."""
        return _safe_call(be.export_image, out_path=out_path, session_id=session_id)

    @mcp.tool(annotations=mut)
    def rebuild_from_pieces(
        out_path: str | None = None,
        allow_incomplete: bool = False,
        coverage_mask_path: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Reconstruct full canvas purely from segment pieces + manifest (no base.png needed)."""
        return _safe_call(
            be.rebuild_from_pieces,
            out_path=out_path,
            allow_incomplete=allow_incomplete,
            coverage_mask_path=coverage_mask_path,
            session_id=session_id,
        )

    @mcp.tool(annotations=mut)
    def save_project(
        dest_path: str,
        as_bundle: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Save the active session to a .cxproj folder or portable .cxpz ZIP bundle."""
        return _safe_call(be.save_project, dest_path, as_bundle=as_bundle, session_id=session_id)

    @mcp.tool(annotations=mut)
    def fog_edit_mask(
        operation: Literal[
            "brush",
            "rect",
            "circle",
            "ellipse",
            "cloud",
            "polygon",
            "freehand",
            "morph",
            "auto_segment",
            "clear",
        ],
        geometry: dict[str, Any] | None = None,
        points: list[list[float]] | None = None,
        radius_px: float = 24.0,
        erase: bool = False,
        delta_px: int = 0,
        sensitivity: float = 0.5,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Edit the non-destructive Foreground Protection / Fog Mask (undoable)."""
        return _safe_call(
            be.fog_edit_mask,
            operation,
            geometry=geometry,
            points=points,
            radius_px=radius_px,
            erase=erase,
            delta_px=delta_px,
            sensitivity=sensitivity,
            session_id=session_id,
        )

    @mcp.tool(annotations=mut)
    def fog_set_options(
        fog_visible: bool | None = None,
        view_mode: Literal["fog_preview", "export_preview", "original", "reconstructed"]
        | None = None,
        blend_enabled: bool | None = None,
        blend_radius_px: int | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Configure Fog Mask visibility, preview mode, and reconstruction blend."""
        return _safe_call(
            be.fog_set_options,
            fog_visible=fog_visible,
            view_mode=view_mode,
            blend_enabled=blend_enabled,
            blend_radius_px=blend_radius_px,
            session_id=session_id,
        )

    @mcp.tool(annotations=mut)
    def fog_export_masked(
        out_path: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Export full-canvas PNG with protected foreground concealed by opaque white pixels."""
        return _safe_call(be.fog_export_masked, out_path=out_path, session_id=session_id)

    @mcp.tool(annotations=ro)
    def fog_preview_reimport(
        png_path: str,
        save_diff_heatmap_path: str | None = None,
        confirm_16bit_downconvert: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Validate an externally edited background PNG without mutating state."""
        return _safe_call(
            be.fog_preview_reimport,
            png_path,
            save_diff_heatmap_path=save_diff_heatmap_path,
            confirm_16bit_downconvert=confirm_16bit_downconvert,
            session_id=session_id,
        )

    @mcp.tool(annotations=mut)
    def fog_apply_reimport(
        png_path: str,
        blend_enabled: bool | None = None,
        blend_radius_px: int | None = None,
        confirm_16bit_downconvert: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Reimport a validated edited background PNG and keep protected foreground."""
        return _safe_call(
            be.fog_apply_reimport,
            png_path,
            blend_enabled=blend_enabled,
            blend_radius_px=blend_radius_px,
            confirm_16bit_downconvert=confirm_16bit_downconvert,
            session_id=session_id,
        )

    @mcp.tool(annotations=mut)
    def fog_export_reconstructed(
        out_path: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Export final reconstructed lossless PNG (foreground + edited BG; no fog)."""
        return _safe_call(be.fog_export_reconstructed, out_path=out_path, session_id=session_id)

    @mcp.tool(annotations=mut)
    def close_session(session_id: str | None = None) -> dict[str, Any]:
        """Release memory and temporary files for a session."""
        return _safe_call(be.close_session, session_id=session_id)

    # --- Read-only Documentation & Schema Resources ---

    @mcp.resource("comix://docs/howtouse", mime_type="text/markdown")
    def resource_howtouse() -> str:
        p = REPO_ROOT / "howtouse.md"
        return p.read_text(encoding="utf-8") if p.is_file() else "howtouse.md not found."

    @mcp.resource("comix://docs/manifest-v1", mime_type="text/markdown")
    def resource_manifest_doc() -> str:
        p = REPO_ROOT / "docs" / "manifest-v1.md"
        return p.read_text(encoding="utf-8") if p.is_file() else "manifest-v1.md not found."

    @mcp.resource("comix://schema/manifest-v1", mime_type="application/json")
    def resource_manifest_schema() -> str:
        p = REPO_ROOT / "docs" / "schema" / "manifest.v1.schema.json"
        return p.read_text(encoding="utf-8") if p.is_file() else "{}"

    # Keep numpy reference active so type checkers/lints stay clean
    _ = np.uint8
    return mcp, be


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="comix-fix-mcp")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport (default: stdio).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override default output folder (default: B:\\Graphics\\Krita\\comix-edit).",
    )
    args = parser.parse_args(argv)

    # Strictly route all logs to stderr to keep stdio JSON-RPC stream spotless
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    backend = ComixMCPBackend(default_output_dir=args.output_dir)
    server, _ = create_mcp_server(backend)
    server.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
