"""Bundle (.cxpz) archive export/import and lossless 16-bit ownership PNG I/O.

Pure Python + NumPy + pypng + stdlib zipfile only: zero Qt or core imports.
"""

from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import png

from comix_imgedit.contracts import ComixError, ErrorCode
from comix_imgedit.io.codecs import PNG_SIGNATURE, _inspect_png_chunks
from comix_imgedit.io.manifest import load_manifest


def save_ownership_png(ownership: np.ndarray, path: Path) -> None:
    """Atomically write a lossless 16-bit grayscale PNG (`uint16`, shape `(H, W)`)."""
    arr = np.ascontiguousarray(ownership)
    if arr.dtype != np.uint16 or arr.ndim != 2:
        raise ValueError(
            "save_ownership_png expects (H, W) uint16 array, "
            f"got shape={arr.shape}, dtype={arr.dtype}"
        )
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"save_ownership_png expects positive dimensions, got {(h, w)}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        writer = png.Writer(
            width=w,
            height=h,
            greyscale=True,
            alpha=False,
            bitdepth=16,
            compression=6,
        )
        with os.fdopen(fd, "wb") as fh:
            writer.write(fh, arr.tolist())
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def load_ownership_png(path: Path) -> np.ndarray:
    """Losslessly load a 16-bit grayscale ownership PNG as C-contiguous `uint16` `(H, W)`."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Cannot read ownership PNG {path}: {exc}",
        ) from exc

    if not raw.startswith(PNG_SIGNATURE):
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Ownership file is not a valid PNG: {path}",
        )

    bit_depth, color_type, _, _ = _inspect_png_chunks(raw, path)
    if bit_depth != 16 or color_type != 0:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Ownership PNG {path} must be 16-bit grayscale (bit_depth=16, color_type=0); "
            f"got bit_depth={bit_depth}, color_type={color_type}.",
        )

    try:
        reader = png.Reader(bytes=raw)
        width, height, rows, info = reader.read()
        if int(info.get("bitdepth", 0)) != 16 or not bool(info.get("greyscale", False)):
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                f"Expected 16-bit grayscale stream in ownership PNG {path}.",
            )
        if bool(info.get("alpha", False)) or int(info.get("planes", 1)) != 1:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                f"Ownership PNG {path} must have a single grayscale plane without alpha.",
            )
        row_arrays = [np.asarray(row, dtype=np.uint16) for row in rows]
        if len(row_arrays) != height:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                f"Row count mismatch in ownership PNG {path}.",
            )
        return np.ascontiguousarray(
            np.vstack(row_arrays).reshape((height, width)),
            dtype=np.uint16,
        )
    except ComixError:
        raise
    except Exception as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Failed to decode 16-bit ownership PNG {path}: {exc}",
        ) from exc


def _validate_archive_member_name(member_name: str, root: Path) -> Path:
    """Validate a zip archive member path against zip-slip, absolute, and drive-letter paths."""
    if not member_name or "\x00" in member_name or "\\" in member_name:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Invalid archive member path {member_name!r} in bundle.",
        )
    if member_name.startswith("/") or (len(member_name) >= 2 and member_name[1] == ":"):
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Absolute archive member path {member_name!r} is forbidden in bundle.",
        )

    posix = PurePosixPath(member_name)
    parts = posix.parts
    if not parts:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Empty archive member path {member_name!r} in bundle.",
        )
    for part in parts:
        if part in ("", ".", "..") or ":" in part:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                f"Unsafe archive path segment {part!r} in member {member_name!r}.",
            )

    resolved_root = root.resolve()
    target = (resolved_root / Path(*parts)).resolve()
    try:
        target.relative_to(resolved_root)
    except ValueError as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Archive member {member_name!r} escapes destination directory.",
        ) from exc
    return target


def export_bundle(project_dir: Path, bundle_path: Path) -> Path:
    """Atomically zip a `.cxproj/` directory into a `.cxpz` bundle with forward-slash paths."""
    project_dir = Path(project_dir)
    bundle_path = Path(bundle_path)

    if not project_dir.is_dir():
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Project directory does not exist: {project_dir}",
        )
    manifest_file = project_dir / "manifest.json"
    if not manifest_file.is_file():
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Project directory {project_dir} is missing manifest.json.",
        )
    # Validate manifest before exporting bundle
    load_manifest(manifest_file)

    resolved_proj = project_dir.resolve()
    resolved_bundle = bundle_path.resolve()

    files_to_pack: list[tuple[Path, str]] = []
    for item in sorted(resolved_proj.rglob("*")):
        if item.is_symlink():
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                f"Symlinks are not permitted inside project directory: {item}",
            )
        if not item.is_file():
            continue
        if item == resolved_bundle:
            continue
        if item.name.startswith(".") and item.name.endswith(".tmp"):
            continue
        rel_posix = item.relative_to(resolved_proj).as_posix()
        files_to_pack.append((item, rel_posix))

    files_to_pack.sort(key=lambda pair: pair[1])

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(bundle_path.parent),
        prefix=f".{bundle_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(
            tmp_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as zf:
            # Ensure standard project subdirectories exist in archive even if empty
            for subdir in ("pieces/", "masks/", "blobs/"):
                if (resolved_proj / subdir.rstrip("/")).is_dir():
                    zinfo = zipfile.ZipInfo(subdir)
                    zinfo.external_attr = (0o40755 << 16) | 0x10
                    zf.writestr(zinfo, b"")
            for src_file, arcname in files_to_pack:
                zf.write(src_file, arcname=arcname)
        os.replace(tmp_path, bundle_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return bundle_path


def import_bundle(bundle_path: Path, dest_dir: Path) -> Path:
    """Safely extract a `.cxpz` bundle into `dest_dir` after validating paths and manifest."""
    bundle_path = Path(bundle_path)
    dest_dir = Path(dest_dir)

    if not bundle_path.is_file():
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Bundle file does not exist: {bundle_path}",
        )

    try:
        zf_ctx = zipfile.ZipFile(bundle_path, mode="r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Invalid or corrupt .cxpz bundle {bundle_path}: {exc}",
        ) from exc

    with zf_ctx as zf:
        infos = zf.infolist()
        saw_manifest = False

        # First pass: validate every member path and symlink attribute before writing anything
        validated_entries: list[tuple[zipfile.ZipInfo, bool]] = []
        probe_root = dest_dir if dest_dir.exists() else dest_dir.parent / (dest_dir.name or "proj")
        for info in infos:
            raw_name = info.filename
            is_dir = info.is_dir()
            clean_name = raw_name[:-1] if (is_dir and raw_name.endswith("/")) else raw_name
            if not clean_name and is_dir:
                raise ComixError(
                    ErrorCode.E_CORRUPT_FILE,
                    "Empty root directory entry in bundle.",
                )
            # Reject Unix symlinks inside zip (S_IFMT == S_IFLNK == 0o120000)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ComixError(
                    ErrorCode.E_CORRUPT_FILE,
                    f"Symlink entry {raw_name!r} is forbidden in bundle.",
                )
            _validate_archive_member_name(clean_name, probe_root)
            if not is_dir and clean_name == "manifest.json":
                saw_manifest = True
            validated_entries.append((info, is_dir))

        if not saw_manifest:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                f"Bundle {bundle_path} does not contain a top-level manifest.json.",
            )

        # Extract into a temporary staging directory beside dest_dir so failed validation
        # leaves no partial extraction behind.
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{dest_dir.name}.import_",
                dir=str(dest_dir.parent),
            )
        )
        try:
            for info, is_dir in validated_entries:
                clean_name = (
                    info.filename[:-1]
                    if (is_dir and info.filename.endswith("/"))
                    else info.filename
                )
                target = _validate_archive_member_name(clean_name, stage_dir)
                if is_dir:
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        payload = zf.read(info)
                    except Exception as exc:
                        raise ComixError(
                            ErrorCode.E_CORRUPT_FILE,
                            f"Corrupt compressed stream for {info.filename!r} "
                            f"in {bundle_path}: {exc}",
                        ) from exc
                    target.write_bytes(payload)

            for subdir in ("pieces", "masks", "blobs"):
                (stage_dir / subdir).mkdir(parents=True, exist_ok=True)

            # Verify manifest.json parses and validates against schema
            load_manifest(stage_dir / "manifest.json")

            # Move validated contents into dest_dir
            dest_dir.mkdir(parents=True, exist_ok=True)
            for item in stage_dir.iterdir():
                dst_item = dest_dir / item.name
                if item.is_dir():
                    if dst_item.exists():
                        import shutil

                        shutil.rmtree(dst_item)
                    os.replace(item, dst_item)
                else:
                    os.replace(item, dst_item)
        finally:
            import shutil

            shutil.rmtree(stage_dir, ignore_errors=True)

    return dest_dir
