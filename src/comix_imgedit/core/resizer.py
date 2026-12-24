"""Pure-Python / NumPy / Pillow image resizer for Segment Resizer workflows.

Zero Qt imports. Operates strictly on canonical straight-alpha ``(H, W, 4) uint8``
RGBA8 rasters with explicit aspect-ratio modes (fit, fill/crop, stretch),
premultiplied-alpha-safe resampling, and exact no-op identity when dimensions
already match.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
from PIL import Image

from comix_imgedit.contracts import ComixError, ErrorCode, SegmentRecord
from comix_imgedit.core.hashing import validate_rgba8_array

MAX_RESIZE_DIM = 16384
SUPPORTED_RESIZER_IMAGE_EXTS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)
_SEG_ID_TOKEN_RE = re.compile(r"(?<![a-z0-9])(s[0-9]{4,})(?![a-z0-9])", re.IGNORECASE)
_NAME_NORM_RE = re.compile(r"[\s_\-]+")


class ResizeFitMode(StrEnum):
    FIT = "fit"
    FILL = "fill"
    STRETCH = "stretch"


class ResamplingMethod(StrEnum):
    LANCZOS = "lanczos"
    BICUBIC = "bicubic"
    BILINEAR = "bilinear"
    NEAREST = "nearest"
    BOX = "box"


class CropAnchor(StrEnum):
    CENTER = "center"
    TOP = "top"
    BOTTOM = "bottom"
    LEFT = "left"
    RIGHT = "right"


_PIL_RESAMPLE_MAP: dict[ResamplingMethod, Image.Resampling] = {
    ResamplingMethod.LANCZOS: Image.Resampling.LANCZOS,
    ResamplingMethod.BICUBIC: Image.Resampling.BICUBIC,
    ResamplingMethod.BILINEAR: Image.Resampling.BILINEAR,
    ResamplingMethod.NEAREST: Image.Resampling.NEAREST,
    ResamplingMethod.BOX: Image.Resampling.BOX,
}


@dataclass(frozen=True)
class ResizeResult:
    """Result of a canonical RGBA8 resize operation with exact placement metadata."""

    raster: np.ndarray
    source_width: int
    source_height: int
    target_width: int
    target_height: int
    fit_mode: ResizeFitMode
    resampling: ResamplingMethod
    anchor: CropAnchor
    scaled_width: int
    scaled_height: int
    offset_x: int
    offset_y: int


def _resample_rgba8(
    src: np.ndarray,
    new_w: int,
    new_h: int,
    method: ResamplingMethod,
) -> np.ndarray:
    """Resample canonical straight-alpha RGBA8 safely without dark edge fringing."""
    sh, sw = src.shape[:2]
    if sw == new_w and sh == new_h:
        return np.ascontiguousarray(src.copy(), dtype=np.uint8)

    pil_filter = _PIL_RESAMPLE_MAP[method]
    img = Image.fromarray(np.ascontiguousarray(src, dtype=np.uint8), mode="RGBA")

    if method == ResamplingMethod.NEAREST:
        out_img = img.resize((new_w, new_h), resample=pil_filter)
        return np.ascontiguousarray(np.asarray(out_img, dtype=np.uint8))

    # Fast path for fully opaque images: keep alpha locked at 255 (no cubic/Lanczos ringing)
    if bool(np.all(src[..., 3] == 255)):
        rgb_resized = img.convert("RGB").resize((new_w, new_h), resample=pil_filter)
        rgb_arr = np.asarray(rgb_resized, dtype=np.uint8)
        out = np.empty((new_h, new_w, 4), dtype=np.uint8)
        out[..., :3] = rgb_arr
        out[..., 3] = 255
        return out

    # Images with transparency: resample in premultiplied RGBa to eliminate dark halo fringing
    premul = img.convert("RGBa")
    resized = premul.resize((new_w, new_h), resample=pil_filter).convert("RGBA")
    return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))


def _compute_aligned_offset(container: int, content: int, anchor: CropAnchor, axis: str) -> int:
    """Return integer offset for placing ``content`` inside ``container`` (may be negative)."""
    diff = container - content
    if axis == "x":
        if anchor == CropAnchor.LEFT:
            return 0
        if anchor == CropAnchor.RIGHT:
            return diff
        return diff // 2
    if anchor == CropAnchor.TOP:
        return 0
    if anchor == CropAnchor.BOTTOM:
        return diff
    return diff // 2


def resize_rgba8(
    source: np.ndarray,
    target_width: int,
    target_height: int,
    *,
    fit_mode: ResizeFitMode | str = ResizeFitMode.FILL,
    resampling: ResamplingMethod | str = ResamplingMethod.LANCZOS,
    anchor: CropAnchor | str = CropAnchor.CENTER,
    pad_rgba: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> ResizeResult:
    """Resize canonical RGBA8 ``source`` to exact ``(target_width, target_height)``.

    Modes:
    - ``fit``: preserve aspect ratio inside target bounds; pad margins with ``pad_rgba``.
    - ``fill``: preserve aspect ratio covering target bounds; crop overflow per ``anchor``.
    - ``stretch``: scale independently to exact ``target_width x target_height``.
    """
    validate_rgba8_array(source, "source")
    tw = int(target_width)
    th = int(target_height)
    if tw <= 0 or th <= 0 or tw > MAX_RESIZE_DIM or th > MAX_RESIZE_DIM:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Target dimensions must be between 1 and {MAX_RESIZE_DIM} px, got {tw}x{th}.",
            {"target_width": tw, "target_height": th},
        )

    try:
        mode = ResizeFitMode(fit_mode)
    except ValueError as exc:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Unsupported aspect-ratio fit mode '{fit_mode}'.",
        ) from exc

    try:
        method = ResamplingMethod(resampling)
    except ValueError as exc:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Unsupported resampling method '{resampling}'.",
        ) from exc

    try:
        anc = CropAnchor(anchor)
    except ValueError as exc:
        raise ComixError(
            ErrorCode.E_INVALID_GEOMETRY,
            f"Unsupported crop/alignment anchor '{anchor}'.",
        ) from exc

    sh, sw = int(source.shape[0]), int(source.shape[1])

    # Exact identity short-circuit (zero resampling drift when already matching target size)
    if sw == tw and sh == th:
        return ResizeResult(
            raster=np.ascontiguousarray(source.copy(), dtype=np.uint8),
            source_width=sw,
            source_height=sh,
            target_width=tw,
            target_height=th,
            fit_mode=mode,
            resampling=method,
            anchor=anc,
            scaled_width=tw,
            scaled_height=th,
            offset_x=0,
            offset_y=0,
        )

    if mode == ResizeFitMode.STRETCH:
        out = _resample_rgba8(source, tw, th, method)
        return ResizeResult(
            raster=out,
            source_width=sw,
            source_height=sh,
            target_width=tw,
            target_height=th,
            fit_mode=mode,
            resampling=method,
            anchor=anc,
            scaled_width=tw,
            scaled_height=th,
            offset_x=0,
            offset_y=0,
        )

    if mode == ResizeFitMode.FIT:
        scale = min(tw / float(sw), th / float(sh))
        rw = max(1, min(tw, int(round(sw * scale))))
        rh = max(1, min(th, int(round(sh * scale))))
        scaled = _resample_rgba8(source, rw, rh, method)
        out = np.empty((th, tw, 4), dtype=np.uint8)
        out[...] = np.array(pad_rgba, dtype=np.uint8)
        ox = _compute_aligned_offset(tw, rw, anc, "x")
        oy = _compute_aligned_offset(th, rh, anc, "y")
        out[oy : oy + rh, ox : ox + rw] = scaled
        return ResizeResult(
            raster=out,
            source_width=sw,
            source_height=sh,
            target_width=tw,
            target_height=th,
            fit_mode=mode,
            resampling=method,
            anchor=anc,
            scaled_width=rw,
            scaled_height=rh,
            offset_x=ox,
            offset_y=oy,
        )

    # ResizeFitMode.FILL (cover + crop)
    scale = max(tw / float(sw), th / float(sh))
    rw = max(tw, int(round(sw * scale)))
    rh = max(th, int(round(sh * scale)))
    scaled = _resample_rgba8(source, rw, rh, method)
    # Offset of content relative to target container is <= 0; crop origin is -offset
    ox = _compute_aligned_offset(tw, rw, anc, "x")
    oy = _compute_aligned_offset(th, rh, anc, "y")
    cx0 = max(0, min(rw - tw, -ox))
    cy0 = max(0, min(rh - th, -oy))
    out = np.ascontiguousarray(scaled[cy0 : cy0 + th, cx0 : cx0 + tw], dtype=np.uint8)
    return ResizeResult(
        raster=out,
        source_width=sw,
        source_height=sh,
        target_width=tw,
        target_height=th,
        fit_mode=mode,
        resampling=method,
        anchor=anc,
        scaled_width=rw,
        scaled_height=rh,
        offset_x=-cx0,
        offset_y=-cy0,
    )


@dataclass(frozen=True)
class FolderImageMatch:
    """One image file discovered in a folder and its resolved segment match (if any)."""

    path: Path
    filename: str
    matched_segment_id: str | None
    matched_segment_name: str | None
    match_reason: str | None = None  # "id" | "name" | "duplicate" | "ambiguous" | None


def _normalize_match_name(text: str) -> str:
    return _NAME_NORM_RE.sub("_", text.strip().lower()).strip("_")


def _natural_sort_key(path: Path) -> tuple[object, ...]:
    parts = re.split(r"([0-9]+)", path.name.lower())
    return tuple(int(p) if p.isdigit() else p for p in parts)


def list_folder_images(folder: Path | str) -> list[Path]:
    """List supported image files directly inside ``folder`` (skipping ``*.mask.png``)."""
    root = Path(folder)
    if not root.is_dir():
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Folder does not exist or is not a directory: {root}",
            {"path": str(root)},
        )
    files = [
        p
        for p in root.iterdir()
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_RESIZER_IMAGE_EXTS
        and not p.name.lower().endswith(".mask.png")
    ]
    files.sort(key=_natural_sort_key)
    return files


def match_image_files_to_segments(
    image_paths: Sequence[Path],
    segments: Sequence[SegmentRecord],
) -> list[FolderImageMatch]:
    """Match image filenames deterministically to project segments by ID or unique name.

    Matching priority per file:
    1. Segment ID token in filename stem (e.g. ``s0001.png``, ``tile_s0001_v2.png``).
    2. Exact or separator-normalized segment name (e.g. ``Tile 1.png`` / ``tile_1.png``),
       only when that segment name is unique in ``segments``.
    If multiple files match the same segment ID, all colliding files are marked ``duplicate``
    so ambiguous replacements are never applied silently.
    """
    seg_by_id: dict[str, SegmentRecord] = {s.id.lower(): s for s in segments}
    segs_by_exact_name: dict[str, list[SegmentRecord]] = {}
    segs_by_norm_name: dict[str, list[SegmentRecord]] = {}
    for seg in segments:
        exact = seg.name.strip().lower()
        if exact:
            segs_by_exact_name.setdefault(exact, []).append(seg)
        norm = _normalize_match_name(seg.name)
        if norm:
            segs_by_norm_name.setdefault(norm, []).append(seg)

    prelim: list[tuple[Path, SegmentRecord | None, str | None]] = []
    match_counts: dict[str, int] = {}

    for path in image_paths:
        stem = path.stem
        matched_seg: SegmentRecord | None = None
        reason: str | None = None

        # 1. Segment ID token match
        id_tokens = list(dict.fromkeys(m.group(1).lower() for m in _SEG_ID_TOKEN_RE.finditer(stem)))
        if len(id_tokens) == 1 and id_tokens[0] in seg_by_id:
            matched_seg = seg_by_id[id_tokens[0]]
            reason = "id"
        elif len(id_tokens) > 1:
            known_tokens = [tok for tok in id_tokens if tok in seg_by_id]
            if len(known_tokens) > 1:
                reason = "ambiguous"
            elif len(known_tokens) == 1:
                matched_seg = seg_by_id[known_tokens[0]]
                reason = "id"

        # 2. Segment name match (exact lowercase, then separator-normalized)
        if matched_seg is None and reason is None:
            exact_stem = stem.strip().lower()
            exact_hits = segs_by_exact_name.get(exact_stem, [])
            if len(exact_hits) == 1:
                matched_seg = exact_hits[0]
                reason = "name"
            elif len(exact_hits) > 1:
                reason = "ambiguous"
            else:
                norm_stem = _normalize_match_name(stem)
                norm_hits = segs_by_norm_name.get(norm_stem, []) if norm_stem else []
                if len(norm_hits) == 1:
                    matched_seg = norm_hits[0]
                    reason = "name"
                elif len(norm_hits) > 1:
                    reason = "ambiguous"

        if matched_seg is not None:
            match_counts[matched_seg.id] = match_counts.get(matched_seg.id, 0) + 1
        prelim.append((path, matched_seg, reason))

    results: list[FolderImageMatch] = []
    for path, seg, reason in prelim:
        if seg is not None and match_counts.get(seg.id, 0) > 1:
            results.append(
                FolderImageMatch(
                    path=path,
                    filename=path.name,
                    matched_segment_id=None,
                    matched_segment_name=seg.name,
                    match_reason="duplicate",
                )
            )
        elif seg is not None:
            results.append(
                FolderImageMatch(
                    path=path,
                    filename=path.name,
                    matched_segment_id=seg.id,
                    matched_segment_name=seg.name,
                    match_reason=reason,
                )
            )
        else:
            results.append(
                FolderImageMatch(
                    path=path,
                    filename=path.name,
                    matched_segment_id=None,
                    matched_segment_name=None,
                    match_reason=reason,
                )
            )
    return results


def scan_and_match_folder_images(
    folder: Path | str,
    segments: Sequence[SegmentRecord],
) -> list[FolderImageMatch]:
    """Scan ``folder`` for supported images and match them to ``segments``."""
    return match_image_files_to_segments(list_folder_images(folder), segments)
