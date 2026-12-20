"""Batch folder PNG matching/validation and batch piece export.

Pure Python + NumPy + io.codecs + io.store only: zero Qt or core imports.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np

from comix_imgedit.contracts import (
    PNG_TEXT_KEY,
    BatchImportReport,
    CanonicalRaster,
    CodecProtocol,
    ComixError,
    ErrorCode,
    ProjectManifest,
    SegmentState,
)
from comix_imgedit.io.codecs import check_segment_metadata
from comix_imgedit.io.store import ProjectStore

_SEGMENT_ID_RE = re.compile(r"(?<![a-z0-9])(s[0-9]{4,})(?![a-z0-9])", re.IGNORECASE)


def extract_segment_id_from_stem(stem: str) -> str | None:
    """Extract a canonical lowercase segment ID (e.g. `'s0007'`) from a filename stem.

    Matches `(?<![a-z0-9])(s[0-9]{4,})(?![a-z0-9])` case-insensitively.
    Returns `None` if zero or multiple distinct segment ID tokens appear in `stem`.
    """
    matches = [m.group(1).lower() for m in _SEGMENT_ID_RE.finditer(stem)]
    if not matches:
        return None
    unique_ids = list(dict.fromkeys(matches))
    if len(unique_ids) > 1:
        return None
    return unique_ids[0]


def match_batch_import_folder(
    folder: Path,
    manifest: ProjectManifest,
    codec: CodecProtocol,
    engine_hash_fn: Callable[[np.ndarray], str],
) -> tuple[dict[str, CanonicalRaster], BatchImportReport]:
    """Scan `folder` for `*.png` files, match strictly by segment ID, and validate each candidate.

    Never guesses segment identity by dimensions alone.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Batch import folder does not exist or is not a directory: {folder}",
        )

    png_files = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png"),
        key=lambda p: (p.name.lower(), p.name),
    )

    unmatched: list[str] = []
    rejected: dict[str, tuple[ErrorCode, str]] = {}
    unchanged: list[str] = []
    matched: list[str] = []
    accepted: dict[str, CanonicalRaster] = {}

    # Group files by extracted segment ID first so duplicate ID collisions are detected cleanly
    files_by_seg_id: dict[str, list[Path]] = {}
    for png_path in png_files:
        seg_id = extract_segment_id_from_stem(png_path.stem)
        if seg_id is None:
            unmatched.append(png_path.name)
            continue
        files_by_seg_id.setdefault(seg_id, []).append(png_path)

    for seg_id, candidates in files_by_seg_id.items():
        seg = manifest.get_segment(seg_id)
        if seg is None:
            for p in candidates:
                rejected[p.name] = (
                    ErrorCode.E_UNKNOWN_ID,
                    f"{p.name} references unknown segment ID '{seg_id}' not present in manifest.",
                )
            continue

        if len(candidates) > 1:
            names_str = ", ".join(p.name for p in candidates)
            for p in candidates:
                rejected[p.name] = (
                    ErrorCode.E_UNKNOWN_ID,
                    f"Ambiguous duplicate files matching segment '{seg.id}': {names_str}.",
                )
            continue

        png_path = candidates[0]
        try:
            raster = codec.decode_image(png_path, confirm_16bit_downconvert=False)
        except ComixError as exc:
            rejected[png_path.name] = (exc.code, exc.message)
            continue

        try:
            check_segment_metadata(raster, manifest.project_id, seg.id)
        except ComixError as exc:
            rejected[png_path.name] = (exc.code, exc.message)
            continue

        exp_w, exp_h = seg.export_rect.w, seg.export_rect.h
        act_w, act_h = raster.width, raster.height
        if (act_w, act_h) != (exp_w, exp_h):
            rejected[png_path.name] = (
                ErrorCode.E_SIZE_MISMATCH,
                f"{png_path.name} is {act_w}x{act_h} px; segment {seg.id} expects "
                f"{exp_w}x{exp_h} px.",
            )
            continue

        cand_sha = engine_hash_fn(raster.data)
        ref_sha: str | None = None
        if seg.content.current is not None:
            ref_sha = seg.content.current.raster_sha256
        elif seg.content.original is not None:
            ref_sha = seg.content.original.raster_sha256

        if ref_sha is not None and cand_sha == ref_sha:
            unchanged.append(seg.id)
        else:
            matched.append(seg.id)
            accepted[seg.id] = raster

    report = BatchImportReport(
        matched=tuple(matched),
        unmatched=tuple(unmatched),
        rejected=rejected,
        unchanged=tuple(unchanged),
    )
    return accepted, report


def export_batch_pieces(
    project_dir: Path,
    manifest: ProjectManifest,
    patches: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    out_dir: Path,
    store: ProjectStore,
    *,
    icc_profile: bytes | None = None,
) -> list[Path]:
    """Export `<id>.png` (and `<id>.mask.png` if non-rect) for segments into `out_dir`.

    Uses stable lowercase segment ID filenames (`s0001.png`, `s0001.mask.png`), records
    project-internal `pieces/<id>.png` if not yet persisted, and writes external copies.
    """
    project_dir = Path(project_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_icc = (
        icc_profile
        if icc_profile is not None
        else store._read_project_icc(project_dir, manifest)
    )
    codec = store._codec
    exported_paths: list[Path] = []

    ordered_segments = sorted(manifest.segments, key=lambda s: s.id.lower())
    for seg in ordered_segments:
        sid = seg.id.lower()
        patch = patches.get(seg.id)
        if patch is None:
            patch = patches.get(sid)
        if patch is None:
            # Fall back to stored current or original blob/piece in project_dir if available
            ref = seg.content.current or seg.content.original
            if ref is not None:
                patch = store.load_blob(project_dir, ref.path).data
        if patch is None:
            continue

        mask = masks.get(seg.id)
        if mask is None:
            mask = masks.get(sid)
        if mask is None and seg.mask.encoding != "full_rect" and seg.mask.path:
            mask = store.load_mask(project_dir, seg.mask.path)

        # Ensure original piece & mask are persisted in project_dir if not yet saved
        internal_piece = project_dir / "pieces" / f"{sid}.png"
        if seg.content.original is None or not internal_piece.is_file():
            store.save_piece(project_dir, manifest, seg, patch, mask=mask)
        if seg.content.current is None and seg.state == SegmentState.DRAFT:
            seg.state = SegmentState.EXPORTED

        out_piece = out_dir / f"{sid}.png"
        text_meta = {PNG_TEXT_KEY: f"{manifest.project_id}/{sid}"}
        if out_piece.resolve() != internal_piece.resolve():
            codec.save_png(
                patch,
                out_piece,
                icc_profile=resolved_icc,
                text_metadata=text_meta,
            )
        elif seg.content.current is not None:
            codec.save_png(
                patch,
                out_piece,
                icc_profile=resolved_icc,
                text_metadata=text_meta,
            )
        exported_paths.append(out_piece)

        is_non_rect = seg.mask.encoding != "full_rect" or mask is not None
        if is_non_rect and mask is not None:
            out_mask = out_dir / f"{sid}.mask.png"
            internal_mask = project_dir / "masks" / f"{sid}.mask.png"
            if out_mask.resolve() != internal_mask.resolve() or not internal_mask.is_file():
                codec.save_mask_png(mask, out_mask)
            exported_paths.append(out_mask)

    store.save_manifest(project_dir, manifest)
    return exported_paths
