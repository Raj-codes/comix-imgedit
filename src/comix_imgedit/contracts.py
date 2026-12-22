"""Frozen contracts, data structures, error codes, and protocols for Comix ImgEdit.

Coordinator-owned file. Any modification must be announced as ``CONTRACT CHANGE: ...``.
Pure Python + NumPy only: must never import Qt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

SCHEMA_VERSION = 1
APP_NAME = "comix-imgedit"
APP_VERSION = "0.1.0"
COVERAGE_RULE = "pixel_center_nonzero_topleft_v1"
PNG_TEXT_KEY = "comix:segment"
PIXEL_FORMAT_RGBA8 = "RGBA8"
ALPHA_STRAIGHT = "straight"
COLOR_SPACE_SRGB = "sRGB"

EqualityMode = Literal["strict", "transparent_normalized"]
ProjectMode = Literal["patch", "partition"]


class ErrorCode(StrEnum):
    E_SIZE_MISMATCH = "E_SIZE_MISMATCH"
    E_UNKNOWN_ID = "E_UNKNOWN_ID"
    E_PROJECT_MISMATCH = "E_PROJECT_MISMATCH"
    E_CORRUPT_FILE = "E_CORRUPT_FILE"
    E_BIT_DEPTH = "E_BIT_DEPTH"
    E_PROFILE_MISMATCH = "E_PROFILE_MISMATCH"
    E_INVALID_GEOMETRY = "E_INVALID_GEOMETRY"
    E_INCOMPLETE_COVERAGE = "E_INCOMPLETE_COVERAGE"
    E_SCHEMA_VERSION = "E_SCHEMA_VERSION"


class ComixError(Exception):
    """Structured domain error carrying a canonical ErrorCode."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details: dict[str, Any] = dict(details) if details else {}

    def __str__(self) -> str:
        return f"[{self.code.value}] {self.message}"


class SegmentState(StrEnum):
    DRAFT = "draft"
    EXPORTED = "exported"
    EDITED = "edited"
    REPLACED = "replaced"
    MISSING = "missing"
    REJECTED = "rejected"


class SegmentKind(StrEnum):
    RECT = "rect"
    ELLIPSE = "ellipse"
    POLYGON = "polygon"
    BEZIER = "bezier"
    FREEHAND = "freehand"
    PARTITION = "partition"


@dataclass(frozen=True)
class RectI:
    """Half-open canonical integer rectangle [x, x+w) x [y, y+h)."""

    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    def to_dict(self) -> dict[str, int]:
        return {"x": int(self.x), "y": int(self.y), "w": int(self.w), "h": int(self.h)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RectI:
        return cls(x=int(data["x"]), y=int(data["y"]), w=int(data["w"]), h=int(data["h"]))

    def contains_point(self, px: int, py: int) -> bool:
        return self.x <= px < self.x2 and self.y <= py < self.y2


@dataclass
class CanonicalRaster:
    """Decoded canonical RGBA8 straight-alpha raster (H, W, 4) uint8, C-contiguous."""

    data: np.ndarray
    icc_profile: bytes | None = None
    orientation_applied: int = 1
    notices: tuple[str, ...] = ()
    text_metadata: dict[str, str] = field(default_factory=dict)
    source_bit_depth: int = 8

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)


@dataclass(frozen=True)
class MaskSpec:
    encoding: str = "full_rect"  # "full_rect" | "png_gray8_binary"
    path: str | None = None
    coverage_rule: str = COVERAGE_RULE
    area_px: int = 0
    raster_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.encoding == "full_rect":
            return {"encoding": "full_rect"}
        return {
            "path": self.path,
            "encoding": self.encoding,
            "coverage_rule": self.coverage_rule,
            "area_px": int(self.area_px),
            "raster_sha256": self.raster_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaskSpec:
        enc = str(data.get("encoding", "full_rect"))
        if enc == "full_rect":
            return cls(encoding="full_rect", area_px=int(data.get("area_px", 0)))
        return cls(
            encoding=enc,
            path=data.get("path"),
            coverage_rule=str(data.get("coverage_rule", COVERAGE_RULE)),
            area_px=int(data.get("area_px", 0)),
            raster_sha256=data.get("raster_sha256"),
        )


@dataclass(frozen=True)
class ContentRef:
    path: str
    raster_sha256: str
    imported_from: str | None = None
    imported_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"path": self.path, "raster_sha256": self.raster_sha256}
        if self.imported_from is not None:
            out["imported_from"] = self.imported_from
        if self.imported_at is not None:
            out["imported_at"] = self.imported_at
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContentRef:
        return cls(
            path=str(data["path"]),
            raster_sha256=str(data["raster_sha256"]),
            imported_from=data.get("imported_from"),
            imported_at=data.get("imported_at"),
        )


@dataclass
class SegmentContent:
    original: ContentRef | None = None
    current: ContentRef | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "original": self.original.to_dict() if self.original else None,
            "current": self.current.to_dict() if self.current else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SegmentContent:
        if not data:
            return cls()
        orig = data.get("original")
        curr = data.get("current")
        return cls(
            original=ContentRef.from_dict(orig) if orig else None,
            current=ContentRef.from_dict(curr) if curr else None,
        )


@dataclass(frozen=True)
class FeatherSpec:
    enabled: bool = False
    radius_px: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"enabled": bool(self.enabled), "radius_px": int(self.radius_px)}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> FeatherSpec:
        if not data:
            return cls()
        return cls(
            enabled=bool(data.get("enabled", False)),
            radius_px=int(data.get("radius_px", 0)),
        )


@dataclass
class SegmentRecord:
    id: str
    name: str
    kind: SegmentKind
    state: SegmentState
    z: int
    bbox: RectI
    export_rect: RectI
    geometry: dict[str, Any] | None = None
    mask: MaskSpec = field(default_factory=MaskSpec)
    content: SegmentContent = field(default_factory=SegmentContent)
    feather: FeatherSpec = field(default_factory=FeatherSpec)
    context_margin_px: int = 0
    revision: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.extra)
        out.update(
            {
                "id": self.id,
                "name": self.name,
                "kind": self.kind.value if isinstance(self.kind, SegmentKind) else str(self.kind),
                "state": (
                    self.state.value if isinstance(self.state, SegmentState) else str(self.state)
                ),
                "z": int(self.z),
                "bbox": self.bbox.to_dict(),
                "export_rect": self.export_rect.to_dict(),
                "geometry": self.geometry,
                "mask": self.mask.to_dict(),
                "content": self.content.to_dict(),
                "feather": self.feather.to_dict(),
                "context_margin_px": int(self.context_margin_px),
                "revision": int(self.revision),
            }
        )
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SegmentRecord:
        known = {
            "id",
            "name",
            "kind",
            "state",
            "z",
            "bbox",
            "export_rect",
            "geometry",
            "mask",
            "content",
            "feather",
            "context_margin_px",
            "revision",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            id=str(data["id"]),
            name=str(data.get("name", data["id"])),
            kind=SegmentKind(data["kind"]),
            state=SegmentState(data.get("state", SegmentState.DRAFT.value)),
            z=int(data.get("z", 0)),
            bbox=RectI.from_dict(data["bbox"]),
            export_rect=RectI.from_dict(data.get("export_rect", data["bbox"])),
            geometry=data.get("geometry"),
            mask=MaskSpec.from_dict(data.get("mask", {"encoding": "full_rect"})),
            content=SegmentContent.from_dict(data.get("content")),
            feather=FeatherSpec.from_dict(data.get("feather")),
            context_margin_px=int(data.get("context_margin_px", 0)),
            revision=int(data.get("revision", 0)),
            extra=extra,
        )


@dataclass(frozen=True)
class IccProfileSpec:
    embedded: bool = False
    path: str | None = None
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"embedded": self.embedded, "path": self.path, "sha256": self.sha256}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> IccProfileSpec:
        if not data:
            return cls()
        return cls(
            embedded=bool(data.get("embedded", False)),
            path=data.get("path"),
            sha256=data.get("sha256"),
        )


@dataclass(frozen=True)
class CanvasSpec:
    width: int
    height: int
    pixel_format: str = PIXEL_FORMAT_RGBA8
    alpha: str = ALPHA_STRAIGHT
    color_space: str = COLOR_SPACE_SRGB
    icc_profile: IccProfileSpec = field(default_factory=IccProfileSpec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "pixel_format": self.pixel_format,
            "alpha": self.alpha,
            "color_space": self.color_space,
            "icc_profile": self.icc_profile.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CanvasSpec:
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            pixel_format=str(data.get("pixel_format", PIXEL_FORMAT_RGBA8)),
            alpha=str(data.get("alpha", ALPHA_STRAIGHT)),
            color_space=str(data.get("color_space", COLOR_SPACE_SRGB)),
            icc_profile=IccProfileSpec.from_dict(data.get("icc_profile")),
        )


@dataclass(frozen=True)
class BaseSpec:
    path: str | None
    raster_sha256: str | None
    source_filename: str | None = None
    orientation_applied: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "raster_sha256": self.raster_sha256,
            "source_filename": self.source_filename,
            "orientation_applied": int(self.orientation_applied),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> BaseSpec | None:
        if data is None:
            return None
        return cls(
            path=data.get("path"),
            raster_sha256=data.get("raster_sha256"),
            source_filename=data.get("source_filename"),
            orientation_applied=int(data.get("orientation_applied", 1)),
        )


@dataclass(frozen=True)
class GeneratorSpec:
    type: str
    seed: int
    params: dict[str, Any]
    algorithm_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "seed": int(self.seed),
            "params": dict(self.params),
            "algorithm_version": self.algorithm_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> GeneratorSpec | None:
        if data is None:
            return None
        return cls(
            type=str(data["type"]),
            seed=int(data["seed"]),
            params=dict(data.get("params", {})),
            algorithm_version=str(data.get("algorithm_version", "v1")),
        )


@dataclass
class FogMaskEntry:
    """One independently managed foreground protection / fog mask layer."""

    id: str
    name: str
    active: bool = True
    mask_path: str | None = None
    mask_sha256: str | None = None
    area_px: int = 0
    operations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "active": bool(self.active),
            "mask_path": self.mask_path,
            "mask_sha256": self.mask_sha256,
            "area_px": int(self.area_px),
            "operations": list(self.operations),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FogMaskEntry:
        return cls(
            id=str(data["id"]),
            name=str(data.get("name", data["id"])),
            active=bool(data.get("active", True)),
            mask_path=data.get("mask_path"),
            mask_sha256=data.get("mask_sha256"),
            area_px=int(data.get("area_px", 0)),
            operations=list(data.get("operations", [])),
        )


@dataclass
class FogExportSnapshot:
    """Immutable protection geometry recorded at the moment a fog-masked PNG was exported."""

    export_id: str
    mask_ids: list[str] = field(default_factory=list)
    mask_path: str | None = None
    mask_sha256: str | None = None
    area_px: int = 0
    exported_to: str | None = None
    exported_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "export_id": self.export_id,
            "mask_ids": list(self.mask_ids),
            "mask_path": self.mask_path,
            "mask_sha256": self.mask_sha256,
            "area_px": int(self.area_px),
            "exported_to": self.exported_to,
            "exported_at": self.exported_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FogExportSnapshot:
        return cls(
            export_id=str(data["export_id"]),
            mask_ids=[str(m) for m in data.get("mask_ids", [])],
            mask_path=data.get("mask_path"),
            mask_sha256=data.get("mask_sha256"),
            area_px=int(data.get("area_px", 0)),
            exported_to=data.get("exported_to"),
            exported_at=data.get("exported_at"),
        )


@dataclass
class FogMaskSpec:
    """Persistent non-destructive foreground protection / fog mask metadata.

    Backward compatible with legacy single-mask manifests (``mask_path``) while
    supporting multiple independent masks (``masks``) and immutable export
    protection snapshots (``export_snapshots``).
    """

    enabled: bool = True
    mask_path: str | None = None
    mask_sha256: str | None = None
    area_px: int = 0
    edited_background: ContentRef | None = None
    blend_enabled: bool = False
    blend_radius_px: int = 0
    view_mode: str = "fog_preview"
    operations: list[dict[str, Any]] = field(default_factory=list)
    next_mask_seq: int = 1
    selected_mask_id: str | None = None
    masks: list[FogMaskEntry] = field(default_factory=list)
    export_snapshots: list[FogExportSnapshot] = field(default_factory=list)
    last_export_id: str | None = None
    applied_export_id: str | None = None
    applied_protection_mask_path: str | None = None

    def allocate_mask_id(self) -> tuple[str, str]:
        seq = int(self.next_mask_seq)
        self.next_mask_seq = seq + 1
        return f"fog{seq}", f"Fog {seq}"

    def get_mask_entry(self, mask_id: str) -> FogMaskEntry | None:
        mid = mask_id.lower()
        for entry in self.masks:
            if entry.id.lower() == mid:
                return entry
        return None

    def get_export_snapshot(self, export_id: str) -> FogExportSnapshot | None:
        for snap in self.export_snapshots:
            if snap.export_id == export_id:
                return snap
        return None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "enabled": bool(self.enabled),
            "mask_path": self.mask_path,
            "mask_sha256": self.mask_sha256,
            "area_px": int(self.area_px),
            "edited_background": (
                self.edited_background.to_dict() if self.edited_background else None
            ),
            "blend_enabled": bool(self.blend_enabled),
            "blend_radius_px": int(self.blend_radius_px),
            "view_mode": str(self.view_mode),
            "operations": list(self.operations),
            "next_mask_seq": int(self.next_mask_seq),
            "selected_mask_id": self.selected_mask_id,
            "masks": [m.to_dict() for m in self.masks],
            "export_snapshots": [s.to_dict() for s in self.export_snapshots],
            "last_export_id": self.last_export_id,
            "applied_export_id": self.applied_export_id,
            "applied_protection_mask_path": self.applied_protection_mask_path,
        }
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> FogMaskSpec | None:
        if data is None:
            return None
        bg = data.get("edited_background")
        raw_masks = data.get("masks") or []
        masks = [FogMaskEntry.from_dict(m) for m in raw_masks if isinstance(m, dict)]
        raw_snaps = data.get("export_snapshots") or []
        snaps = [FogExportSnapshot.from_dict(s) for s in raw_snaps if isinstance(s, dict)]
        inferred_seq = max((len(masks) + 1), 1)
        for m in masks:
            if m.id.startswith("fog") and m.id[3:].isdigit():
                inferred_seq = max(inferred_seq, int(m.id[3:]) + 1)
        return cls(
            enabled=bool(data.get("enabled", True)),
            mask_path=data.get("mask_path"),
            mask_sha256=data.get("mask_sha256"),
            area_px=int(data.get("area_px", 0)),
            edited_background=ContentRef.from_dict(bg) if bg else None,
            blend_enabled=bool(data.get("blend_enabled", False)),
            blend_radius_px=int(data.get("blend_radius_px", 0)),
            view_mode=str(data.get("view_mode", "fog_preview")),
            operations=list(data.get("operations", [])),
            next_mask_seq=max(int(data.get("next_mask_seq", inferred_seq)), inferred_seq),
            selected_mask_id=data.get("selected_mask_id"),
            masks=masks,
            export_snapshots=snaps,
            last_export_id=data.get("last_export_id"),
            applied_export_id=data.get("applied_export_id"),
            applied_protection_mask_path=data.get("applied_protection_mask_path"),
        )


@dataclass(frozen=True)
class FogReimportStats:
    """Validation and diff metrics for a reimported background PNG."""

    width: int
    height: int
    expected_width: int
    expected_height: int
    changed_background_px: int
    changed_protected_px: int
    protected_px: int
    background_px: int
    bit_depth_ok: bool = True
    profile_match: bool = True
    warnings: tuple[str, ...] = ()
    diff_heatmap: np.ndarray | None = None


@dataclass
class ProjectManifest:
    project_id: str
    canvas: CanvasSpec
    mode: ProjectMode = "patch"
    schema_version: int = SCHEMA_VERSION
    app_name: str = APP_NAME
    app_version: str = APP_VERSION
    base: BaseSpec | None = None
    coverage_rule: str = COVERAGE_RULE
    generator: GeneratorSpec | None = None
    ownership_path: str | None = None
    ownership_id_table: dict[str, str] | None = None
    fog_mask: FogMaskSpec | None = None
    next_segment_seq: int = 1
    segments: list[SegmentRecord] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def allocate_segment_id(self) -> str:
        seg_id = f"s{self.next_segment_seq:04d}"
        self.next_segment_seq += 1
        return seg_id

    def get_segment(self, segment_id: str) -> SegmentRecord | None:
        sid = segment_id.lower()
        for seg in self.segments:
            if seg.id.lower() == sid:
                return seg
        return None

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.extra)
        out.update(
            {
                "schema_version": int(self.schema_version),
                "project_id": self.project_id,
                "app": {"name": self.app_name, "version": self.app_version},
                "mode": self.mode,
                "canvas": self.canvas.to_dict(),
                "base": self.base.to_dict() if self.base else None,
                "coverage_rule": self.coverage_rule,
                "generator": self.generator.to_dict() if self.generator else None,
                "next_segment_seq": int(self.next_segment_seq),
                "segments": [s.to_dict() for s in self.segments],
            }
        )
        if self.ownership_path is not None:
            out["ownership"] = {
                "path": self.ownership_path,
                "id_table": dict(self.ownership_id_table) if self.ownership_id_table else {},
            }
        if self.fog_mask is not None:
            out["fog_mask"] = self.fog_mask.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectManifest:
        known = {
            "schema_version",
            "project_id",
            "app",
            "mode",
            "canvas",
            "base",
            "coverage_rule",
            "generator",
            "ownership",
            "fog_mask",
            "next_segment_seq",
            "segments",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        app = data.get("app") or {}
        ownership = data.get("ownership") or None
        segments = [SegmentRecord.from_dict(s) for s in data.get("segments", [])]
        max_seq = 0
        for s in segments:
            if s.id.startswith("s") and s.id[1:].isdigit():
                max_seq = max(max_seq, int(s.id[1:]))
        seq = max(int(data.get("next_segment_seq", 1)), max_seq + 1)
        return cls(
            project_id=str(data["project_id"]),
            canvas=CanvasSpec.from_dict(data["canvas"]),
            mode=data.get("mode", "patch"),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            app_name=str(app.get("name", APP_NAME)),
            app_version=str(app.get("version", APP_VERSION)),
            base=BaseSpec.from_dict(data.get("base")),
            coverage_rule=str(data.get("coverage_rule", COVERAGE_RULE)),
            generator=GeneratorSpec.from_dict(data.get("generator")),
            ownership_path=ownership.get("path") if ownership else None,
            ownership_id_table=(
                dict(ownership.get("id_table", {})) if ownership else None
            ),
            fog_mask=FogMaskSpec.from_dict(data.get("fog_mask")),
            next_segment_seq=seq,
            segments=segments,
            extra=extra,
        )


@dataclass(frozen=True)
class ReplacePreviewStats:
    changed_inside_mask: int
    changed_outside_mask: int
    total_mask_pixels: int
    width: int
    height: int
    expected_width: int
    expected_height: int
    bit_depth_ok: bool = True
    profile_match: bool = True
    warnings: tuple[str, ...] = ()
    diff_heatmap: np.ndarray | None = None  # (H, W, 4) uint8 RGBA overlay


@dataclass(frozen=True)
class CoverageReport:
    canvas_width: int
    canvas_height: int
    total_pixels: int
    covered_pixels: int
    missing_pixels: int
    missing_segment_ids: tuple[str, ...]
    missing_counts_by_id: dict[str, int]
    coverage_mask: np.ndarray | None = None  # (H, W) uint8, 255=covered, 0=missing

    @property
    def is_complete(self) -> bool:
        return self.missing_pixels == 0 and len(self.missing_segment_ids) == 0


@dataclass(frozen=True)
class BatchImportReport:
    matched: tuple[str, ...] = ()
    unmatched: tuple[str, ...] = ()
    rejected: dict[str, tuple[ErrorCode, str]] = field(default_factory=dict)
    unchanged: tuple[str, ...] = ()


@runtime_checkable
class EngineProtocol(Protocol):
    def validate_rect(self, rect: RectI, canvas_w: int, canvas_h: int) -> RectI: ...

    def raster_sha256(self, raster: np.ndarray) -> str: ...

    def mask_sha256(self, mask: np.ndarray) -> str: ...

    def rasters_equal(
        self, a: np.ndarray, b: np.ndarray, mode: EqualityMode = "strict"
    ) -> bool: ...

    def extract_patch(
        self,
        base: np.ndarray,
        export_rect: RectI,
        mask: np.ndarray | None = None,
        bbox: RectI | None = None,
    ) -> np.ndarray: ...

    def compute_replace_stats(
        self,
        original: np.ndarray,
        replacement: np.ndarray,
        mask: np.ndarray | None = None,
        bbox: RectI | None = None,
        export_rect: RectI | None = None,
    ) -> ReplacePreviewStats: ...

    def composite_patch(
        self,
        canvas: np.ndarray,
        patch: np.ndarray,
        export_rect: RectI,
        mask: np.ndarray | None = None,
        bbox: RectI | None = None,
        feather_enabled: bool = False,
        feather_radius_px: int = 0,
    ) -> np.ndarray: ...

    def composite_all(
        self,
        base: np.ndarray,
        segments: list[SegmentRecord],
        patches: dict[str, np.ndarray],
        masks: dict[str, np.ndarray],
    ) -> np.ndarray: ...


@runtime_checkable
class CodecProtocol(Protocol):
    def decode_image(
        self,
        path: Path,
        *,
        confirm_16bit_downconvert: bool = False,
    ) -> CanonicalRaster: ...

    def save_png(
        self,
        raster: np.ndarray,
        path: Path,
        *,
        icc_profile: bytes | None = None,
        text_metadata: dict[str, str] | None = None,
        compress_level: int = 6,
    ) -> None: ...

    def save_mask_png(self, mask: np.ndarray, path: Path) -> None: ...

    def load_mask_png(self, path: Path) -> np.ndarray: ...


@runtime_checkable
class ProjectStoreProtocol(Protocol):
    def init_project(
        self,
        project_dir: Path,
        base_raster: CanonicalRaster,
        source_filename: str | None = None,
    ) -> ProjectManifest: ...

    def save_manifest(self, project_dir: Path, manifest: ProjectManifest) -> None: ...

    def load_manifest(self, project_dir: Path) -> ProjectManifest: ...

    def save_piece(
        self,
        project_dir: Path,
        manifest: ProjectManifest,
        segment: SegmentRecord,
        patch: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> Path: ...

    def store_blob(
        self,
        project_dir: Path,
        patch: np.ndarray,
        raster_sha256: str,
        *,
        icc_profile: bytes | None = None,
    ) -> Path: ...

    def load_blob(self, project_dir: Path, rel_path: str) -> CanonicalRaster: ...
