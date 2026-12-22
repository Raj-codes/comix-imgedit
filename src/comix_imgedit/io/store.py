"""On-disk project layout, piece/mask export, ownership persistence, and blob storage.

Pure Python + NumPy + io.codecs + io.manifest + io.bundle only: zero Qt or core dependencies.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import numpy as np

from comix_imgedit.contracts import (
    COVERAGE_RULE,
    PNG_TEXT_KEY,
    BaseSpec,
    CanonicalRaster,
    CanvasSpec,
    ComixError,
    ContentRef,
    ErrorCode,
    IccProfileSpec,
    MaskSpec,
    ProjectManifest,
    SegmentRecord,
)
from comix_imgedit.io.bundle import load_ownership_png, save_ownership_png
from comix_imgedit.io.codecs import Codec
from comix_imgedit.io.manifest import (
    canonical_mask_sha256,
    canonical_raster_sha256,
)
from comix_imgedit.io.manifest import load_manifest as _load_manifest_file
from comix_imgedit.io.manifest import save_manifest as _save_manifest_file


def _atomic_write_bytes(data: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _resolve_project_rel_path(project_dir: Path, rel_path: str) -> Path:
    if not rel_path or "\\" in rel_path or rel_path.startswith("/"):
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Invalid project-relative path {rel_path!r}; expected forward-slash relative path.",
        )
    if len(rel_path) >= 2 and rel_path[1] == ":":
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Absolute drive path {rel_path!r} is not allowed in project store.",
        )
    root = project_dir.resolve()
    resolved = (root / rel_path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Path {rel_path!r} escapes project root {project_dir}.",
        ) from exc
    return resolved


class ProjectStore:
    """Filesystem project store implementing `ProjectStoreProtocol`."""

    def __init__(self, codec: Codec | None = None) -> None:
        self._codec = codec if codec is not None else Codec()

    def _read_project_icc(
        self, project_dir: Path, manifest: ProjectManifest
    ) -> bytes | None:
        icc_spec = manifest.canvas.icc_profile
        if not icc_spec.embedded:
            return None
        if icc_spec.path:
            icc_file = _resolve_project_rel_path(project_dir, icc_spec.path)
            if icc_file.is_file():
                try:
                    return icc_file.read_bytes()
                except OSError:
                    pass
        if manifest.base and manifest.base.path:
            base_file = _resolve_project_rel_path(project_dir, manifest.base.path)
            if base_file.is_file():
                decoded = self._codec.decode_image(base_file)
                return decoded.icc_profile
        return None

    def init_project(
        self,
        project_dir: Path,
        base_raster: CanonicalRaster,
        source_filename: str | None = None,
    ) -> ProjectManifest:
        project_dir = Path(project_dir)
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "pieces").mkdir(parents=True, exist_ok=True)
        (project_dir / "masks").mkdir(parents=True, exist_ok=True)
        (project_dir / "blobs").mkdir(parents=True, exist_ok=True)

        icc_bytes = base_raster.icc_profile
        if icc_bytes:
            icc_rel = "profile.icc"
            _atomic_write_bytes(icc_bytes, project_dir / icc_rel)
            icc_sha = hashlib.sha256(icc_bytes).hexdigest()
            icc_spec = IccProfileSpec(embedded=True, path=icc_rel, sha256=icc_sha)
        else:
            icc_spec = IccProfileSpec(embedded=False, path=None, sha256=None)

        base_rel = "base.png"
        self._codec.save_png(
            base_raster.data,
            project_dir / base_rel,
            icc_profile=icc_bytes,
        )
        base_sha = canonical_raster_sha256(base_raster.data)

        manifest = ProjectManifest(
            project_id=str(uuid.uuid4()),
            canvas=CanvasSpec(
                width=base_raster.width,
                height=base_raster.height,
                icc_profile=icc_spec,
            ),
            base=BaseSpec(
                path=base_rel,
                raster_sha256=base_sha,
                source_filename=source_filename,
                orientation_applied=base_raster.orientation_applied,
            ),
        )
        self.save_manifest(project_dir, manifest)
        return manifest

    def save_manifest(self, project_dir: Path, manifest: ProjectManifest) -> None:
        manifest_path = Path(project_dir) / "manifest.json"
        _save_manifest_file(manifest, manifest_path)

    def load_manifest(self, project_dir: Path) -> ProjectManifest:
        manifest_path = Path(project_dir) / "manifest.json"
        return _load_manifest_file(manifest_path)

    def save_piece(
        self,
        project_dir: Path,
        manifest: ProjectManifest,
        segment: SegmentRecord,
        patch: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> Path:
        project_dir = Path(project_dir)
        pieces_dir = project_dir / "pieces"
        pieces_dir.mkdir(parents=True, exist_ok=True)

        icc_bytes = self._read_project_icc(project_dir, manifest)
        piece_rel = f"pieces/{segment.id}.png"
        piece_path = project_dir / "pieces" / f"{segment.id}.png"

        text_meta = {PNG_TEXT_KEY: f"{manifest.project_id}/{segment.id}"}
        self._codec.save_png(
            patch,
            piece_path,
            icc_profile=icc_bytes,
            text_metadata=text_meta,
        )

        patch_sha = canonical_raster_sha256(patch)
        segment.content.original = ContentRef(
            path=piece_rel,
            raster_sha256=patch_sha,
        )

        if mask is not None:
            self.save_mask(project_dir, segment, mask)

        return piece_path

    def save_mask(
        self,
        project_dir: Path,
        segment: SegmentRecord,
        mask: np.ndarray,
    ) -> Path:
        """Save an 8-bit grayscale mask PNG for `segment` and update `segment.mask`."""
        project_dir = Path(project_dir)
        masks_dir = project_dir / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
        mask_rel = f"masks/{segment.id}.mask.png"
        mask_path = masks_dir / f"{segment.id}.mask.png"
        self._codec.save_mask_png(mask, mask_path)
        mask_sha = canonical_mask_sha256(mask)
        area_px = int(np.count_nonzero(mask > 0))
        coverage = (
            segment.mask.coverage_rule
            if segment.mask and segment.mask.coverage_rule
            else COVERAGE_RULE
        )
        segment.mask = MaskSpec(
            encoding="png_gray8_binary",
            path=mask_rel,
            coverage_rule=coverage,
            area_px=area_px,
            raster_sha256=mask_sha,
        )
        return mask_path

    def load_mask(self, project_dir: Path, rel_path: str) -> np.ndarray:
        """Load an 8-bit grayscale mask PNG from a project-relative path."""
        project_dir = Path(project_dir)
        target = _resolve_project_rel_path(project_dir, rel_path)
        return self._codec.load_mask_png(target)

    def save_ownership(
        self,
        project_dir: Path,
        manifest: ProjectManifest,
        ownership: np.ndarray,
        id_table: dict[str, str] | None = None,
    ) -> Path:
        """Atomically save 16-bit grayscale `ownership.png` and set `manifest.ownership_path`."""
        project_dir = Path(project_dir)
        rel_path = manifest.ownership_path or "ownership.png"
        target = _resolve_project_rel_path(project_dir, rel_path)
        save_ownership_png(ownership, target)
        manifest.ownership_path = rel_path
        if id_table is not None:
            manifest.ownership_id_table = dict(id_table)
        elif manifest.ownership_id_table is None:
            manifest.ownership_id_table = {}
        return target

    def load_ownership(
        self,
        project_dir: Path,
        manifest: ProjectManifest,
    ) -> np.ndarray | None:
        """Load 16-bit grayscale `ownership.png` when `manifest.ownership_path` is set."""
        if not manifest.ownership_path:
            return None
        project_dir = Path(project_dir)
        target = _resolve_project_rel_path(project_dir, manifest.ownership_path)
        if not target.is_file():
            return None
        return load_ownership_png(target)

    def store_blob(
        self,
        project_dir: Path,
        patch: np.ndarray,
        raster_sha256: str,
        *,
        icc_profile: bytes | None = None,
    ) -> Path:
        project_dir = Path(project_dir)
        blobs_dir = project_dir / "blobs"
        blobs_dir.mkdir(parents=True, exist_ok=True)

        blob_path = blobs_dir / f"{raster_sha256}.png"
        if blob_path.is_file():
            return blob_path

        self._codec.save_png(
            patch,
            blob_path,
            icc_profile=icc_profile,
        )
        return blob_path

    def load_blob(self, project_dir: Path, rel_path: str) -> CanonicalRaster:
        project_dir = Path(project_dir)
        target = _resolve_project_rel_path(project_dir, rel_path)
        return self._codec.decode_image(target)

    def save_fog_mask(
        self,
        project_dir: Path,
        manifest: ProjectManifest,
        fog_mask: np.ndarray,
    ) -> Path:
        """Atomically save native-resolution foreground protection mask PNG."""
        from comix_imgedit.contracts import FogMaskSpec

        project_dir = Path(project_dir)
        fog_rel = (
            manifest.fog_mask.mask_path
            if (manifest.fog_mask is not None and manifest.fog_mask.mask_path)
            else "fog/protection.mask.png"
        )
        target = _resolve_project_rel_path(project_dir, fog_rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._codec.save_mask_png(fog_mask, target)
        if manifest.fog_mask is None:
            manifest.fog_mask = FogMaskSpec()
        manifest.fog_mask.mask_path = fog_rel
        manifest.fog_mask.mask_sha256 = canonical_mask_sha256(fog_mask)
        manifest.fog_mask.area_px = int(np.count_nonzero(fog_mask > 0))
        return target

    def load_fog_mask(
        self,
        project_dir: Path,
        manifest: ProjectManifest,
    ) -> np.ndarray | None:
        """Load foreground protection mask PNG if referenced and present."""
        if manifest.fog_mask is None or not manifest.fog_mask.mask_path:
            return None
        target = _resolve_project_rel_path(Path(project_dir), manifest.fog_mask.mask_path)
        if not target.is_file():
            return None
        return self._codec.load_mask_png(target)

    def load_fog_edited_background(
        self,
        project_dir: Path,
        manifest: ProjectManifest,
    ) -> np.ndarray | None:
        """Load persistent edited background blob if referenced and present."""
        if manifest.fog_mask is None or manifest.fog_mask.edited_background is None:
            return None
        target = _resolve_project_rel_path(
            Path(project_dir), manifest.fog_mask.edited_background.path
        )
        if not target.is_file():
            return None
        return np.ascontiguousarray(self._codec.decode_image(target).data, dtype=np.uint8)

    def save_project(
        self,
        project_dir: Path,
        manifest: ProjectManifest,
        *,
        base_raster: CanonicalRaster | None = None,
        patches: dict[str, np.ndarray] | None = None,
        masks: dict[str, np.ndarray] | None = None,
        ownership: np.ndarray | None = None,
        fog_mask: np.ndarray | None = None,
        fog_edited_bg: np.ndarray | None = None,
        source_project_dir: Path | None = None,
    ) -> Path:
        """Persist a full `.cxproj/` layout cleanly, preserving unknown manifest/segment fields.

        Works with or without `base_raster` (manifest-only / piece-only reconstruction projects).
        When `source_project_dir` differs from `project_dir`, existing referenced pieces, masks,
        blobs, ICC profile, base, and ownership files are copied across if not overwritten.
        """
        project_dir = Path(project_dir)
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "pieces").mkdir(parents=True, exist_ok=True)
        (project_dir / "masks").mkdir(parents=True, exist_ok=True)
        (project_dir / "blobs").mkdir(parents=True, exist_ok=True)

        src_root = Path(source_project_dir).resolve() if source_project_dir is not None else None
        dst_root = project_dir.resolve()
        if src_root is not None and src_root != dst_root and src_root.is_dir():
            for subdir in ("pieces", "masks", "blobs", "fog"):
                src_sub = src_root / subdir
                if src_sub.is_dir():
                    for item in src_sub.iterdir():
                        if item.is_file():
                            dst_item = project_dir / subdir / item.name
                            if not dst_item.exists():
                                shutil.copy2(item, dst_item)
            for opt_rel in (
                manifest.canvas.icc_profile.path,
                manifest.base.path if manifest.base else None,
                manifest.ownership_path,
            ):
                if opt_rel:
                    src_opt = _resolve_project_rel_path(src_root, opt_rel)
                    dst_opt = _resolve_project_rel_path(project_dir, opt_rel)
                    if src_opt.is_file() and not dst_opt.exists():
                        dst_opt.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_opt, dst_opt)

        icc_bytes: bytes | None = None
        if base_raster is not None and base_raster.icc_profile is not None:
            icc_bytes = base_raster.icc_profile
            icc_rel = manifest.canvas.icc_profile.path or "profile.icc"
            _atomic_write_bytes(icc_bytes, _resolve_project_rel_path(project_dir, icc_rel))
        else:
            icc_bytes = self._read_project_icc(project_dir, manifest)

        if base_raster is not None and manifest.base is not None and manifest.base.path:
            base_target = _resolve_project_rel_path(project_dir, manifest.base.path)
            if not base_target.is_file():
                self._codec.save_png(
                    base_raster.data,
                    base_target,
                    icc_profile=icc_bytes,
                )

        if masks:
            for seg in manifest.segments:
                mask_arr = masks.get(seg.id)
                if mask_arr is None:
                    continue
                if seg.mask.encoding != "full_rect":
                    mask_rel = seg.mask.path or f"masks/{seg.id}.mask.png"
                    mask_target = _resolve_project_rel_path(project_dir, mask_rel)
                    if not mask_target.is_file():
                        self._codec.save_mask_png(mask_arr, mask_target)
                    mask_sha = canonical_mask_sha256(mask_arr)
                    area_px = int(np.count_nonzero(mask_arr > 0))
                    seg.mask = MaskSpec(
                        encoding="png_gray8_binary",
                        path=mask_rel,
                        coverage_rule=seg.mask.coverage_rule or COVERAGE_RULE,
                        area_px=area_px,
                        raster_sha256=mask_sha,
                    )
                elif not bool(np.all(mask_arr > 0)):
                    self.save_mask(project_dir, seg, mask_arr)

        if patches:
            for seg in manifest.segments:
                patch_arr = patches.get(seg.id)
                if patch_arr is None:
                    continue
                if seg.content.current is not None:
                    cur_target = _resolve_project_rel_path(project_dir, seg.content.current.path)
                    if not cur_target.is_file():
                        self._codec.save_png(
                            patch_arr,
                            cur_target,
                            icc_profile=icc_bytes,
                        )
                elif seg.content.original is not None:
                    orig_target = _resolve_project_rel_path(project_dir, seg.content.original.path)
                    if not orig_target.is_file():
                        text_meta = {PNG_TEXT_KEY: f"{manifest.project_id}/{seg.id}"}
                        self._codec.save_png(
                            patch_arr,
                            orig_target,
                            icc_profile=icc_bytes,
                            text_metadata=text_meta,
                        )

        if ownership is not None:
            self.save_ownership(
                project_dir,
                manifest,
                ownership,
                id_table=manifest.ownership_id_table,
            )

        if fog_mask is not None:
            self.save_fog_mask(project_dir, manifest, fog_mask)
        if (
            fog_edited_bg is not None
            and manifest.fog_mask is not None
            and manifest.fog_mask.edited_background is not None
        ):
            bg_target = _resolve_project_rel_path(
                project_dir, manifest.fog_mask.edited_background.path
            )
            if not bg_target.is_file():
                self._codec.save_png(fog_edited_bg, bg_target, icc_profile=icc_bytes)

        self.save_manifest(project_dir, manifest)
        return project_dir

    def load_project(
        self,
        project_dir: Path,
    ) -> tuple[
        ProjectManifest,
        CanonicalRaster | None,
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        np.ndarray | None,
    ]:
        """Load `(manifest, base_raster_or_none, patches, masks, ownership_or_none)`.

        Works cleanly when `base.png` has been deleted (returns `base_raster = None` while loading
        all available segment patches, non-rect masks, and optional 16-bit `ownership.png`).
        """
        project_dir = Path(project_dir)
        manifest = self.load_manifest(project_dir)

        icc_bytes = self._read_project_icc(project_dir, manifest)

        base_raster: CanonicalRaster | None = None
        if manifest.base is not None and manifest.base.path:
            base_path = _resolve_project_rel_path(project_dir, manifest.base.path)
            if base_path.is_file():
                decoded_base = self._codec.decode_image(base_path)
                if decoded_base.icc_profile is None and icc_bytes is not None:
                    decoded_base.icc_profile = icc_bytes
                decoded_base.orientation_applied = manifest.base.orientation_applied
                base_raster = decoded_base

        patches: dict[str, np.ndarray] = {}
        masks: dict[str, np.ndarray] = {}

        for seg in manifest.segments:
            # Load mask if non-rectangular and present on disk
            if seg.mask.encoding != "full_rect" and seg.mask.path:
                mask_path = _resolve_project_rel_path(project_dir, seg.mask.path)
                if mask_path.is_file():
                    masks[seg.id] = self._codec.load_mask_png(mask_path)

            # Prefer current replacement blob if present; otherwise load original piece if present
            loaded_patch: np.ndarray | None = None
            if seg.content.current is not None and seg.content.current.path:
                cur_path = _resolve_project_rel_path(project_dir, seg.content.current.path)
                if cur_path.is_file():
                    loaded_patch = self._codec.decode_image(cur_path).data
            if (
                loaded_patch is None
                and seg.content.original is not None
                and seg.content.original.path
            ):
                orig_path = _resolve_project_rel_path(project_dir, seg.content.original.path)
                if orig_path.is_file():
                    loaded_patch = self._codec.decode_image(orig_path).data

            if loaded_patch is not None:
                patches[seg.id] = np.ascontiguousarray(loaded_patch, dtype=np.uint8)

        ownership = self.load_ownership(project_dir, manifest)
        return manifest, base_raster, patches, masks, ownership
