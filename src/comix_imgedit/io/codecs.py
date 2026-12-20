"""Lossless image and mask codecs, PNG chunk inspection, and metadata checks.

Pure Python + NumPy + Pillow + pypng only: zero Qt imports.
"""

from __future__ import annotations

import os
import struct
import tempfile
import zlib
from pathlib import Path

import numpy as np
import png
from PIL import Image, ImageOps, PngImagePlugin

from comix_imgedit.contracts import (
    PNG_TEXT_KEY,
    CanonicalRaster,
    ComixError,
    ErrorCode,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

_PNG_COLOR_TYPE_NAMES: dict[int, str] = {
    0: "Gray16",
    2: "RGB16",
    4: "LA16",
    6: "RGBA16",
}


def _atomic_write_bytes(data: bytes, path: Path) -> None:
    path = Path(path)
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


def _atomic_save_pil(
    img: Image.Image,
    path: Path,
    *,
    save_kwargs: dict[str, object],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            img.save(fh, **save_kwargs)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _parse_text_chunk(payload: bytes) -> tuple[str, str] | None:
    sep = payload.find(b"\x00")
    if sep <= 0:
        return None
    key = payload[:sep].decode("latin-1")
    val = payload[sep + 1 :].decode("latin-1")
    return key, val


def _parse_ztxt_chunk(payload: bytes) -> tuple[str, str] | None:
    sep = payload.find(b"\x00")
    if sep <= 0 or sep + 2 > len(payload):
        return None
    key = payload[:sep].decode("latin-1")
    comp_method = payload[sep + 1]
    if comp_method != 0:
        return None
    raw_val = zlib.decompress(payload[sep + 2 :])
    return key, raw_val.decode("latin-1")


def _parse_itxt_chunk(payload: bytes) -> tuple[str, str] | None:
    sep = payload.find(b"\x00")
    if sep <= 0 or sep + 3 > len(payload):
        return None
    key = payload[:sep].decode("latin-1")
    comp_flag = payload[sep + 1]
    comp_method = payload[sep + 2]
    rest = payload[sep + 3 :]
    lang_end = rest.find(b"\x00")
    if lang_end < 0:
        return None
    rest = rest[lang_end + 1 :]
    trans_end = rest.find(b"\x00")
    if trans_end < 0:
        return None
    text_bytes = rest[trans_end + 1 :]
    if comp_flag == 1:
        if comp_method != 0:
            return None
        text_bytes = zlib.decompress(text_bytes)
    elif comp_flag != 0:
        return None
    return key, text_bytes.decode("utf-8", errors="replace")


def _parse_iccp_chunk(payload: bytes) -> bytes | None:
    sep = payload.find(b"\x00")
    if sep < 0 or sep + 2 > len(payload):
        return None
    comp_method = payload[sep + 1]
    if comp_method != 0:
        return None
    return zlib.decompress(payload[sep + 2 :])


def _inspect_png_chunks(
    raw: bytes, path: Path
) -> tuple[int, int, dict[str, str], bytes | None]:
    """Inspect PNG chunks before decoding, validating CRCs and structure.

    Returns ``(bit_depth, color_type, text_metadata, icc_profile)``.
    """
    if len(raw) < 8 or raw[:8] != PNG_SIGNATURE:
        raise ComixError(ErrorCode.E_CORRUPT_FILE, f"Not a valid PNG signature: {path}")

    pos = 8
    n = len(raw)
    saw_ihdr = False
    saw_idat = False
    saw_iend = False
    bit_depth = 8
    color_type = 6
    text_meta: dict[str, str] = {}
    icc_profile: bytes | None = None

    while pos < n:
        if pos + 8 > n:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                f"Truncated PNG chunk header in {path}.",
            )
        length, chunk_type = struct.unpack(">I4s", raw[pos : pos + 8])
        pos += 8
        if pos + length + 4 > n:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                f"Truncated PNG chunk {chunk_type.decode('ascii', 'replace')} in {path}.",
            )
        payload = raw[pos : pos + length]
        expected_crc = struct.unpack(">I", raw[pos + length : pos + length + 4])[0]
        actual_crc = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                f"CRC mismatch in PNG chunk {chunk_type.decode('ascii', 'replace')} in {path}.",
            )
        pos += length + 4

        if not saw_ihdr:
            if chunk_type != b"IHDR" or length != 13:
                raise ComixError(
                    ErrorCode.E_CORRUPT_FILE,
                    f"Missing or invalid PNG IHDR chunk in {path}.",
                )
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            if width <= 0 or height <= 0 or comp != 0 or filt != 0 or interlace not in (0, 1):
                raise ComixError(
                    ErrorCode.E_CORRUPT_FILE,
                    f"Invalid PNG IHDR parameters in {path}.",
                )
            saw_ihdr = True
        elif chunk_type == b"IDAT":
            saw_idat = True
        elif chunk_type == b"tEXt":
            parsed = _parse_text_chunk(payload)
            if parsed is not None:
                text_meta[parsed[0]] = parsed[1]
        elif chunk_type == b"zTXt":
            try:
                parsed = _parse_ztxt_chunk(payload)
            except zlib.error as exc:
                raise ComixError(
                    ErrorCode.E_CORRUPT_FILE, f"Corrupt PNG zTXt chunk in {path}: {exc}"
                ) from exc
            if parsed is not None:
                text_meta[parsed[0]] = parsed[1]
        elif chunk_type == b"iTXt":
            try:
                parsed = _parse_itxt_chunk(payload)
            except zlib.error as exc:
                raise ComixError(
                    ErrorCode.E_CORRUPT_FILE, f"Corrupt PNG iTXt chunk in {path}: {exc}"
                ) from exc
            if parsed is not None:
                text_meta[parsed[0]] = parsed[1]
        elif chunk_type == b"iCCP":
            try:
                icc_profile = _parse_iccp_chunk(payload)
            except zlib.error as exc:
                raise ComixError(
                    ErrorCode.E_CORRUPT_FILE, f"Corrupt PNG iCCP chunk in {path}: {exc}"
                ) from exc
        elif chunk_type == b"IEND":
            saw_iend = True
            break

    if not (saw_ihdr and saw_idat and saw_iend):
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Truncated or incomplete PNG stream in {path}.",
        )

    return bit_depth, color_type, text_meta, icc_profile


def _decode_16bit_png(
    raw: bytes,
    path: Path,
    *,
    color_type: int,
    text_metadata: dict[str, str],
    icc_profile: bytes | None,
    confirm_16bit_downconvert: bool,
) -> CanonicalRaster:
    try:
        reader = png.Reader(bytes=raw)
        width, height, rows, info = reader.asRGBA()
        if int(info.get("bitdepth", 0)) != 16:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                f"Expected 16-bit PNG stream in {path}.",
            )
        row_arrays = [np.asarray(row, dtype=np.uint16) for row in rows]
        if len(row_arrays) != height:
            raise ComixError(
                ErrorCode.E_CORRUPT_FILE,
                f"Row count mismatch in 16-bit PNG {path}.",
            )
        arr16 = np.ascontiguousarray(
            np.vstack(row_arrays).reshape((height, width, 4)),
            dtype=np.uint16,
        )
    except ComixError:
        raise
    except Exception as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Failed to decode 16-bit PNG {path}: {exc}",
        ) from exc

    notices: list[str] = []
    if color_type != 6:
        mode_name = _PNG_COLOR_TYPE_NAMES.get(color_type, f"color_type={color_type}")
        alpha_note = " with opaque alpha" if color_type in (0, 2) else ""
        notices.append(f"Expanded {mode_name} source to RGBA16{alpha_note}.")

    is_exact_8bit = bool(np.all(arr16 % 257 == 0))
    if is_exact_8bit:
        arr8 = np.ascontiguousarray((arr16 // 257).astype(np.uint8))
        notices.append(
            "Converted exact 16-bit PNG (all samples divisible by 257) losslessly to RGBA8."
        )
    else:
        if not confirm_16bit_downconvert:
            raise ComixError(
                ErrorCode.E_BIT_DEPTH,
                f"{path.name} is a 16-bit PNG with non-exact 8-bit sample values; "
                "confirm downconversion to RGBA8 before importing.",
                details={"path": str(path), "bit_depth": 16},
            )
        arr8 = np.ascontiguousarray(
            ((arr16.astype(np.uint32) * 255 + 32767) // 65535).astype(np.uint8)
        )
        notices.append(
            "Warning: Downconverted non-exact 16-bit PNG to RGBA8 via round(v * 255 / 65535)."
        )

    return CanonicalRaster(
        data=arr8,
        icc_profile=icc_profile,
        orientation_applied=1,
        notices=tuple(notices),
        text_metadata=dict(text_metadata),
        source_bit_depth=16,
    )


def decode_image(
    path: Path,
    *,
    confirm_16bit_downconvert: bool = False,
) -> CanonicalRaster:
    """Decode an image file into canonical upright straight-alpha RGBA8."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Cannot read image file {path}: {exc}",
        ) from exc

    if not raw:
        raise ComixError(ErrorCode.E_CORRUPT_FILE, f"Empty image file: {path}")

    is_png = raw.startswith(PNG_SIGNATURE)
    png_bit_depth = 8
    png_text_meta: dict[str, str] = {}
    png_icc: bytes | None = None

    if is_png:
        png_bit_depth, png_color_type, png_text_meta, png_icc = _inspect_png_chunks(raw, path)
        if png_bit_depth == 16:
            return _decode_16bit_png(
                raw,
                path,
                color_type=png_color_type,
                text_metadata=png_text_meta,
                icc_profile=png_icc,
                confirm_16bit_downconvert=confirm_16bit_downconvert,
            )

    try:
        import io as _io

        with Image.open(_io.BytesIO(raw)) as img:
            img.load()
            exif = img.getexif()
            raw_orientation = exif.get(274, 1)
            orientation_applied = (
                int(raw_orientation)
                if isinstance(raw_orientation, int) and 1 <= raw_orientation <= 8
                else 1
            )
            icc_profile: bytes | None = png_icc if is_png else img.info.get("icc_profile")
            if icc_profile is None:
                icc_profile = img.info.get("icc_profile")

            text_meta: dict[str, str] = {}
            for k, v in img.info.items():
                if isinstance(k, str) and isinstance(v, str):
                    text_meta[k] = v
            if is_png:
                text_meta.update(png_text_meta)

            transposed = (
                ImageOps.exif_transpose(img) if orientation_applied != 1 else img
            )
            if transposed is None:
                transposed = img

            src_mode = transposed.mode
            notices: list[str] = []
            if png_bit_depth < 8 and is_png:
                notices.append(f"Expanded {png_bit_depth}-bit PNG ({src_mode}) source to RGBA8.")

            if src_mode == "RGBA":
                rgba_img = transposed
            elif src_mode in ("RGB", "L", "P", "CMYK"):
                has_transparency = "transparency" in transposed.info and src_mode in (
                    "P",
                    "RGB",
                    "L",
                )
                rgba_img = transposed.convert("RGBA")
                if has_transparency:
                    notices.append(
                        f"Expanded {src_mode} source with transparency to RGBA8."
                    )
                else:
                    notices.append(
                        f"Expanded {src_mode} source to RGBA8 with opaque alpha."
                    )
            elif src_mode in ("LA", "PA", "RGBa"):
                rgba_img = transposed.convert("RGBA")
                notices.append(f"Expanded {src_mode} source to RGBA8.")
            elif src_mode in ("I;16", "I;16B", "I;16L", "I"):
                raise ComixError(
                    ErrorCode.E_BIT_DEPTH,
                    f"Unsupported non-8-bit raster mode {src_mode!r} in {path.name}.",
                )
            else:
                rgba_img = transposed.convert("RGBA")
                notices.append(f"Expanded {src_mode} source to RGBA8.")

            arr = np.ascontiguousarray(np.asarray(rgba_img, dtype=np.uint8))
    except ComixError:
        raise
    except Exception as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Failed to decode image {path}: {exc}",
        ) from exc

    if arr.ndim != 3 or arr.shape[2] != 4 or arr.dtype != np.uint8:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Decoded raster has unexpected shape {arr.shape} or dtype {arr.dtype}.",
        )

    return CanonicalRaster(
        data=arr,
        icc_profile=icc_profile,
        orientation_applied=orientation_applied,
        notices=tuple(notices),
        text_metadata=text_meta,
        source_bit_depth=png_bit_depth if is_png else 8,
    )


def save_png(
    raster: np.ndarray,
    path: Path,
    *,
    icc_profile: bytes | None = None,
    text_metadata: dict[str, str] | None = None,
    compress_level: int = 6,
) -> None:
    """Atomically write a lossless straight-alpha RGBA8 PNG without gamma/cHRM tags."""
    arr = np.ascontiguousarray(raster)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(
            f"save_png expects (H, W, 4) uint8 array, got shape={arr.shape}, dtype={arr.dtype}"
        )

    img = Image.fromarray(arr, mode="RGBA")
    pnginfo = PngImagePlugin.PngInfo()
    if text_metadata:
        for key, value in text_metadata.items():
            pnginfo.add_text(str(key), str(value))

    save_kwargs: dict[str, object] = {
        "format": "PNG",
        "pnginfo": pnginfo,
        "compress_level": int(compress_level),
    }
    if icc_profile is not None:
        save_kwargs["icc_profile"] = icc_profile

    _atomic_save_pil(img, Path(path), save_kwargs=save_kwargs)


def save_mask_png(mask: np.ndarray, path: Path) -> None:
    """Atomically write a lossless 8-bit grayscale mask PNG."""
    arr = np.ascontiguousarray(mask)
    if arr.dtype != np.uint8 or arr.ndim != 2:
        raise ValueError(
            f"save_mask_png expects (H, W) uint8 array, got shape={arr.shape}, dtype={arr.dtype}"
        )
    img = Image.fromarray(arr, mode="L")
    _atomic_save_pil(
        img,
        Path(path),
        save_kwargs={"format": "PNG", "compress_level": 6},
    )


def load_mask_png(path: Path) -> np.ndarray:
    """Load an 8-bit grayscale mask PNG losslessly."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Cannot read mask PNG {path}: {exc}",
        ) from exc

    if not raw.startswith(PNG_SIGNATURE):
        raise ComixError(ErrorCode.E_CORRUPT_FILE, f"Mask file is not a valid PNG: {path}")

    _inspect_png_chunks(raw, path)
    try:
        import io as _io

        with Image.open(_io.BytesIO(raw)) as img:
            img.load()
            gray = img if img.mode == "L" else img.convert("L")
            return np.ascontiguousarray(np.asarray(gray, dtype=np.uint8))
    except Exception as exc:
        raise ComixError(
            ErrorCode.E_CORRUPT_FILE,
            f"Failed to decode mask PNG {path}: {exc}",
        ) from exc


def check_segment_metadata(
    raster: CanonicalRaster,
    project_id: str,
    segment_id: str,
) -> None:
    """Validate optional PNG tEXt `comix:segment` provenance metadata.

    If `comix:segment` is absent (e.g., stripped by an external editor), returns cleanly.
    If present and mismatched (case-insensitive on segment ID), raises `E_PROJECT_MISMATCH`.
    """
    actual = raster.text_metadata.get(PNG_TEXT_KEY)
    if actual is None:
        return

    expected = f"{project_id}/{segment_id}"
    parts = actual.split("/", 1)
    if len(parts) != 2:
        raise ComixError(
            ErrorCode.E_PROJECT_MISMATCH,
            f"PNG metadata {PNG_TEXT_KEY}={actual!r} is malformed; expected {expected!r}.",
            details={"expected": expected, "actual": actual},
        )
    actual_proj, actual_seg = parts
    if actual_proj != project_id or actual_seg.lower() != segment_id.lower():
        raise ComixError(
            ErrorCode.E_PROJECT_MISMATCH,
            f"PNG belongs to {actual!r}, expected {expected!r}.",
            details={"expected": expected, "actual": actual},
        )


class Codec:
    """Concrete lossless image & mask codec implementing `CodecProtocol`."""

    def decode_image(
        self,
        path: Path,
        *,
        confirm_16bit_downconvert: bool = False,
    ) -> CanonicalRaster:
        return decode_image(path, confirm_16bit_downconvert=confirm_16bit_downconvert)

    def save_png(
        self,
        raster: np.ndarray,
        path: Path,
        *,
        icc_profile: bytes | None = None,
        text_metadata: dict[str, str] | None = None,
        compress_level: int = 6,
    ) -> None:
        save_png(
            raster,
            path,
            icc_profile=icc_profile,
            text_metadata=text_metadata,
            compress_level=compress_level,
        )

    def save_mask_png(self, mask: np.ndarray, path: Path) -> None:
        save_mask_png(mask, path)

    def load_mask_png(self, path: Path) -> np.ndarray:
        return load_mask_png(path)
