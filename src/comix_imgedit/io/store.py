"""On-disk project layout, piece/mask export, and content-addressed blob storage.

Pure Python + NumPy + io.codecs + io.manifest only: zero Qt or core dependencies.
"""

from __future__ import annotations

import hashlib
import os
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
            masks_dir = project_dir / "masks"
            masks_dir.mkdir(parents=True, exist_ok=True)
            mask_rel = f"masks/{segment.id}.mask.png"
            mask_path = project_dir / "masks" / f"{segment.id}.mask.png"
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

        return piece_path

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
