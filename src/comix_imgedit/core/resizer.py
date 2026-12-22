"""Pure-Python / NumPy / Pillow image resizer for Segment Resizer workflows.

Zero Qt imports. Operates strictly on canonical straight-alpha ``(H, W, 4) uint8``
RGBA8 rasters with explicit aspect-ratio modes (fit, fill/crop, stretch),
premultiplied-alpha-safe resampling, and exact no-op identity when dimensions
already match.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from PIL import Image

from comix_imgedit.contracts import ComixError, ErrorCode
from comix_imgedit.core.hashing import validate_rgba8_array

MAX_RESIZE_DIM = 16384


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
