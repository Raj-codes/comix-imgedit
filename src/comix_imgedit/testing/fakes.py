"""Minimal in-memory fakes implementing contracts.py for parallel worker development."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from comix_imgedit.contracts import (
    BaseSpec,
    CanonicalRaster,
    CanvasSpec,
    ComixError,
    ContentRef,
    EqualityMode,
    ErrorCode,
    ProjectManifest,
    RectI,
    ReplacePreviewStats,
    SegmentRecord,
)


def _sha256_rgba8(arr: np.ndarray) -> str:
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = arr.shape[:2]
    header = f"CXR1 RGBA8 {w}x{h}\n".encode("ascii")
    return hashlib.sha256(header + arr.tobytes(order="C")).hexdigest()


def _sha256_mask8(mask: np.ndarray) -> str:
    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    h, w = mask.shape[:2]
    header = f"CXR1 MASK8 {w}x{h}\n".encode("ascii")
    return hashlib.sha256(header + mask.tobytes(order="C")).hexdigest()


class FakeEngine:
    """Straightforward NumPy reference fake for UI and QA tests."""

    def validate_rect(self, rect: RectI, canvas_w: int, canvas_h: int) -> RectI:
        if rect.w <= 0 or rect.h <= 0:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Rectangle must have positive width and height, got {rect.w}x{rect.h}.",
            )
        if rect.x < 0 or rect.y < 0 or rect.x2 > canvas_w or rect.y2 > canvas_h:
            raise ComixError(
                ErrorCode.E_INVALID_GEOMETRY,
                f"Rectangle ({rect.x}, {rect.y}, {rect.w}, {rect.h}) is outside "
                f"canvas bounds {canvas_w}x{canvas_h}.",
            )
        return rect

    def raster_sha256(self, raster: np.ndarray) -> str:
        return _sha256_rgba8(raster)

    def mask_sha256(self, mask: np.ndarray) -> str:
        return _sha256_mask8(mask)

    def rasters_equal(
        self, a: np.ndarray, b: np.ndarray, mode: EqualityMode = "strict"
    ) -> bool:
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if mode == "strict":
            return bool(np.array_equal(a, b))
        alpha_eq = np.array_equal(a[..., 3], b[..., 3])
        if not alpha_eq:
            return False
        opaque = (a[..., 3] != 0) | (b[..., 3] != 0)
        return bool(np.array_equal(a[..., :3][opaque], b[..., :3][opaque]))

    def extract_patch(
        self,
        base: np.ndarray,
        export_rect: RectI,
        mask: np.ndarray | None = None,
        bbox: RectI | None = None,
    ) -> np.ndarray:
        patch = base[export_rect.y : export_rect.y2, export_rect.x : export_rect.x2].copy()
        if mask is not None:
            if bbox is None or bbox == export_rect:
                patch[mask == 0] = 0
            else:
                out = np.zeros_like(patch)
                oy = bbox.y - export_rect.y
                ox = bbox.x - export_rect.x
                sub_m = mask > 0
                out[oy : oy + bbox.h, ox : ox + bbox.w][sub_m] = patch[
                    oy : oy + bbox.h, ox : ox + bbox.w
                ][sub_m]
                return out
        return patch

    def compute_replace_stats(
        self,
        original: np.ndarray,
        replacement: np.ndarray,
        mask: np.ndarray | None = None,
        bbox: RectI | None = None,
        export_rect: RectI | None = None,
    ) -> ReplacePreviewStats:
        eh, ew = original.shape[:2]
        rh, rw = replacement.shape[:2]
        if (rh, rw) != (eh, ew):
            raise ComixError(
                ErrorCode.E_SIZE_MISMATCH,
                f"Got {rw}x{rh} px; expected {ew}x{eh} px.",
            )
        changed = np.any(original != replacement, axis=2)
        if mask is None:
            m_full = np.ones((eh, ew), dtype=bool)
        elif mask.shape == (eh, ew):
            m_full = mask > 0
        else:
            m_full = np.zeros((eh, ew), dtype=bool)
            if bbox is not None and export_rect is not None:
                oy = bbox.y - export_rect.y
                ox = bbox.x - export_rect.x
                m_full[oy : oy + bbox.h, ox : ox + bbox.w] = mask > 0
        inside = int(np.count_nonzero(changed & m_full))
        outside = int(np.count_nonzero(changed & (~m_full)))
        heatmap = np.zeros((eh, ew, 4), dtype=np.uint8)
        heatmap[changed & m_full] = (255, 80, 60, 180)
        heatmap[changed & (~m_full)] = (255, 220, 40, 140)
        return ReplacePreviewStats(
            changed_inside_mask=inside,
            changed_outside_mask=outside,
            total_mask_pixels=int(np.count_nonzero(m_full)),
            width=rw,
            height=rh,
            expected_width=ew,
            expected_height=eh,
            diff_heatmap=heatmap,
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
        out = canvas.copy()
        if mask is None:
            out[export_rect.y : export_rect.y2, export_rect.x : export_rect.x2] = patch
        else:
            target_rect = bbox if bbox is not None else export_rect
            oy = target_rect.y - export_rect.y
            ox = target_rect.x - export_rect.x
            sub_patch = patch[oy : oy + target_rect.h, ox : ox + target_rect.w]
            sub_out = out[target_rect.y : target_rect.y2, target_rect.x : target_rect.x2]
            m = mask > 0
            sub_out[m] = sub_patch[m]
        return out

    def composite_all(
        self,
        base: np.ndarray,
        segments: list[SegmentRecord],
        patches: dict[str, np.ndarray],
        masks: dict[str, np.ndarray],
    ) -> np.ndarray:
        out = base.copy()
        active = [s for s in segments if s.content.current is not None and s.id in patches]
        active.sort(key=lambda s: (s.z, s.id))
        for seg in active:
            out = self.composite_patch(
                out,
                patches[seg.id],
                seg.export_rect,
                mask=masks.get(seg.id),
                bbox=seg.bbox,
            )
        return out


class FakeCodec:
    """Simple Pillow-backed fake codec for UI tests."""

    def decode_image(
        self,
        path: Path,
        *,
        confirm_16bit_downconvert: bool = False,
    ) -> CanonicalRaster:
        try:
            with Image.open(path) as img:
                rgba = img.convert("RGBA")
                arr = np.ascontiguousarray(np.asarray(rgba, dtype=np.uint8))
                icc = img.info.get("icc_profile")
                text = {k: str(v) for k, v in img.info.items() if isinstance(v, str)}
        except Exception as exc:
            raise ComixError(ErrorCode.E_CORRUPT_FILE, f"Failed to read {path}: {exc}") from exc
        return CanonicalRaster(data=arr, icc_profile=icc, text_metadata=text)

    def save_png(
        self,
        raster: np.ndarray,
        path: Path,
        *,
        icc_profile: bytes | None = None,
        text_metadata: dict[str, str] | None = None,
        compress_level: int = 6,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, object] = {"format": "PNG", "compress_level": compress_level}
        if icc_profile:
            kwargs["icc_profile"] = icc_profile
        Image.fromarray(np.ascontiguousarray(raster, dtype=np.uint8), mode="RGBA").save(
            path, **kwargs
        )

    def save_mask_png(self, mask: np.ndarray, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.ascontiguousarray(mask, dtype=np.uint8), mode="L").save(
            path, format="PNG"
        )

    def load_mask_png(self, path: Path) -> np.ndarray:
        with Image.open(path) as img:
            return np.ascontiguousarray(np.asarray(img.convert("L"), dtype=np.uint8))


class FakeProjectStore:
    """In-memory project store fake."""

    def __init__(self) -> None:
        self.manifests: dict[Path, ProjectManifest] = {}
        self.blobs: dict[tuple[Path, str], np.ndarray] = {}

    def init_project(
        self,
        project_dir: Path,
        base_raster: CanonicalRaster,
        source_filename: str | None = None,
    ) -> ProjectManifest:
        manifest = ProjectManifest(
            project_id=str(uuid.uuid4()),
            canvas=CanvasSpec(width=base_raster.width, height=base_raster.height),
            base=BaseSpec(
                path="base.png",
                raster_sha256=_sha256_rgba8(base_raster.data),
                source_filename=source_filename,
                orientation_applied=base_raster.orientation_applied,
            ),
        )
        self.manifests[project_dir] = manifest
        return manifest

    def save_manifest(self, project_dir: Path, manifest: ProjectManifest) -> None:
        self.manifests[project_dir] = manifest

    def load_manifest(self, project_dir: Path) -> ProjectManifest:
        if project_dir not in self.manifests:
            raise ComixError(ErrorCode.E_CORRUPT_FILE, f"No project at {project_dir}")
        return self.manifests[project_dir]

    def save_piece(
        self,
        project_dir: Path,
        manifest: ProjectManifest,
        segment: SegmentRecord,
        patch: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> Path:
        out = project_dir / "pieces" / f"{segment.id}.png"
        sha = _sha256_rgba8(patch)
        segment.content.original = ContentRef(path=f"pieces/{segment.id}.png", raster_sha256=sha)
        self.blobs[(project_dir, f"pieces/{segment.id}.png")] = patch.copy()
        FakeCodec().save_png(patch, out)
        return out

    def store_blob(
        self,
        project_dir: Path,
        patch: np.ndarray,
        raster_sha256: str,
        *,
        icc_profile: bytes | None = None,
    ) -> Path:
        rel = f"blobs/{raster_sha256}.png"
        self.blobs[(project_dir, rel)] = patch.copy()
        out = project_dir / rel
        FakeCodec().save_png(patch, out, icc_profile=icc_profile)
        return out

    def load_blob(self, project_dir: Path, rel_path: str) -> CanonicalRaster:
        key = (project_dir, rel_path)
        if key in self.blobs:
            return CanonicalRaster(data=self.blobs[key].copy())
        return FakeCodec().decode_image(project_dir / rel_path)
