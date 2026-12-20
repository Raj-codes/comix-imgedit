"""Unit tests for lossless image codecs, 16-bit handling, EXIF, ICC, and metadata."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import png
import pytest
from PIL import Image, ImageCms

from comix_imgedit.contracts import (
    PNG_TEXT_KEY,
    CodecProtocol,
    ComixError,
    ErrorCode,
)
from comix_imgedit.io import (
    Codec,
    check_segment_metadata,
    decode_image,
    load_mask_png,
    save_mask_png,
    save_png,
)


def _make_unique_rgba(w: int, h: int) -> np.ndarray:
    """Create RGBA8 with alpha in {0, 1, 127, 254, 255} and nonzero RGB under alpha 0."""
    alphas = np.array([0, 1, 127, 254, 255], dtype=np.uint8)
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            r = ((x * 17 + y * 3 + 11) % 254) + 1  # strictly nonzero 1..254
            g = ((y * 29 + x * 5 + 23) % 254) + 1
            b = (((x ^ y) * 13 + 7) % 254) + 1
            a = int(alphas[(y * w + x) % len(alphas)])
            arr[y, x] = (r, g, b, a)
    return arr


def test_codec_satisfies_protocol() -> None:
    codec = Codec()
    assert isinstance(codec, CodecProtocol)


def test_rgba8_lossless_round_trip_preserves_rgb_under_alpha_zero(tmp_path: Path) -> None:
    arr = _make_unique_rgba(37, 19)
    assert np.any(arr[..., 3] == 0)
    assert np.all(arr[arr[..., 3] == 0, :3] > 0)

    out = tmp_path / "rgba8.png"
    codec = Codec()
    codec.save_png(arr, out)

    # Ensure no gamma or cHRM tags were injected
    chunk_names = [c[0] for c in png.Reader(filename=str(out)).chunks()]
    assert b"gAMA" not in chunk_names
    assert b"cHRM" not in chunk_names

    decoded = codec.decode_image(out)
    assert decoded.data.dtype == np.uint8
    assert decoded.data.flags["C_CONTIGUOUS"]
    assert decoded.shape == (19, 37)
    assert decoded.orientation_applied == 1
    assert decoded.notices == ()
    assert np.array_equal(decoded.data, arr)


def test_rgb_grayscale_la_palette_cmyk_expansion_notices(tmp_path: Path) -> None:
    # RGB
    rgb_arr = np.array([[[10, 20, 30], [200, 150, 100]]], dtype=np.uint8)
    rgb_path = tmp_path / "rgb.png"
    Image.fromarray(rgb_arr, mode="RGB").save(rgb_path, format="PNG")
    dec_rgb = decode_image(rgb_path)
    assert dec_rgb.data.shape == (1, 2, 4)
    assert np.array_equal(dec_rgb.data[..., :3], rgb_arr)
    assert np.all(dec_rgb.data[..., 3] == 255)
    assert any("RGB" in n and "RGBA8" in n for n in dec_rgb.notices)

    # Grayscale L
    l_arr = np.array([[0, 128, 255]], dtype=np.uint8)
    l_path = tmp_path / "gray.png"
    Image.fromarray(l_arr, mode="L").save(l_path, format="PNG")
    dec_l = decode_image(l_path)
    assert dec_l.data.shape == (1, 3, 4)
    assert np.array_equal(dec_l.data[0, :, 0], l_arr[0])
    assert np.array_equal(dec_l.data[0, :, 1], l_arr[0])
    assert np.array_equal(dec_l.data[0, :, 2], l_arr[0])
    assert np.all(dec_l.data[..., 3] == 255)
    assert any("L" in n and "RGBA8" in n for n in dec_l.notices)

    # Grayscale + Alpha LA
    la_arr = np.array([[[42, 0], [200, 128]]], dtype=np.uint8)
    la_path = tmp_path / "la.png"
    Image.fromarray(la_arr, mode="LA").save(la_path, format="PNG")
    dec_la = decode_image(la_path)
    assert dec_la.data.shape == (1, 2, 4)
    assert tuple(dec_la.data[0, 0]) == (42, 42, 42, 0)
    assert tuple(dec_la.data[0, 1]) == (200, 200, 200, 128)
    assert any("LA" in n and "RGBA8" in n for n in dec_la.notices)

    # Palette P
    p_img = Image.new("P", (2, 2))
    palette = [0] * 768
    palette[0:3] = [12, 34, 56]
    palette[3:6] = [90, 180, 240]
    p_img.putpalette(palette)
    p_img.putpixel((0, 0), 0)
    p_img.putpixel((1, 0), 1)
    p_img.putpixel((0, 1), 1)
    p_img.putpixel((1, 1), 0)
    p_path = tmp_path / "palette.png"
    p_img.save(p_path, format="PNG")
    dec_p = decode_image(p_path)
    assert tuple(dec_p.data[0, 0]) == (12, 34, 56, 255)
    assert tuple(dec_p.data[0, 1]) == (90, 180, 240, 255)
    assert any("P" in n and "RGBA8" in n for n in dec_p.notices)

    # CMYK TIFF
    cmyk_img = Image.new("CMYK", (2, 2), (0, 128, 255, 0))
    cmyk_path = tmp_path / "cmyk.tiff"
    cmyk_img.save(cmyk_path, format="TIFF")
    dec_cmyk = decode_image(cmyk_path)
    assert dec_cmyk.data.shape == (2, 2, 4)
    assert np.all(dec_cmyk.data[..., 3] == 255)
    assert any("CMYK" in n and "RGBA8" in n for n in dec_cmyk.notices)


def test_16bit_png_exact_divisible_by_257_converts_silently(tmp_path: Path) -> None:
    src8 = _make_unique_rgba(8, 6)
    src16 = src8.astype(np.uint16) * 257

    p16 = tmp_path / "exact16.png"
    with p16.open("wb") as fh:
        writer = png.Writer(
            width=8,
            height=6,
            greyscale=False,
            alpha=True,
            bitdepth=16,
        )
        writer.write(fh, src16.reshape((6, 8 * 4)).tolist())

    decoded = decode_image(p16, confirm_16bit_downconvert=False)
    assert decoded.source_bit_depth == 16
    assert np.array_equal(decoded.data, src8)
    assert any("257" in n or "16-bit" in n for n in decoded.notices)


def test_16bit_png_non_exact_raises_then_converts_with_exact_formula(tmp_path: Path) -> None:
    # Include boundary and non-multiples of 257
    arr16 = np.array(
        [
            [[0, 1, 128, 65535], [256, 257, 32767, 32768]],
            [[1000, 20000, 45000, 65534], [12345, 54321, 999, 0]],
        ],
        dtype=np.uint16,
    )
    p16 = tmp_path / "nonexact16.png"
    with p16.open("wb") as fh:
        writer = png.Writer(width=2, height=2, greyscale=False, alpha=True, bitdepth=16)
        writer.write(fh, arr16.reshape((2, 2 * 4)).tolist())

    with pytest.raises(ComixError) as exc_info:
        decode_image(p16, confirm_16bit_downconvert=False)
    assert exc_info.value.code is ErrorCode.E_BIT_DEPTH

    decoded = decode_image(p16, confirm_16bit_downconvert=True)
    expected = ((arr16.astype(np.uint32) * 255 + 32767) // 65535).astype(np.uint8)
    assert np.array_equal(decoded.data, expected)
    assert decoded.source_bit_depth == 16
    assert any("Warning" in n or "16-bit" in n for n in decoded.notices)


def test_16bit_png_gray_la_rgb_expansion(tmp_path: Path) -> None:
    # Gray16 exact
    g16 = tmp_path / "gray16.png"
    with g16.open("wb") as fh:
        png.Writer(width=2, height=1, greyscale=True, alpha=False, bitdepth=16).write(
            fh, [[10 * 257, 200 * 257]]
        )
    dec_g = decode_image(g16)
    assert tuple(dec_g.data[0, 0]) == (10, 10, 10, 255)
    assert tuple(dec_g.data[0, 1]) == (200, 200, 200, 255)

    # RGB16 exact
    rgb16 = tmp_path / "rgb16.png"
    with rgb16.open("wb") as fh:
        png.Writer(width=1, height=1, greyscale=False, alpha=False, bitdepth=16).write(
            fh, [[11 * 257, 22 * 257, 33 * 257]]
        )
    dec_rgb = decode_image(rgb16)
    assert tuple(dec_rgb.data[0, 0]) == (11, 22, 33, 255)

    # LA16 exact
    la16 = tmp_path / "la16.png"
    with la16.open("wb") as fh:
        png.Writer(width=1, height=1, greyscale=True, alpha=True, bitdepth=16).write(
            fh, [[77 * 257, 128 * 257]]
        )
    dec_la = decode_image(la16)
    assert tuple(dec_la.data[0, 0]) == (77, 77, 77, 128)


def test_icc_profile_preserved_on_encode_and_decode(tmp_path: Path) -> None:
    profile_bytes = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    arr = _make_unique_rgba(8, 8)
    out = tmp_path / "icc.png"

    save_png(arr, out, icc_profile=profile_bytes)
    decoded = decode_image(out)
    assert decoded.icc_profile == profile_bytes
    assert np.array_equal(decoded.data, arr)


def test_text_comix_segment_round_trip_and_mismatch_checks(tmp_path: Path) -> None:
    arr = _make_unique_rgba(6, 6)
    project_id = "6f1c2a8e-4b7d-4e0a-9d3f-1b2c3d4e5f60"
    seg_id = "s0007"

    with_meta = tmp_path / "with_meta.png"
    save_png(arr, with_meta, text_metadata={PNG_TEXT_KEY: f"{project_id}/{seg_id}"})
    dec = decode_image(with_meta)
    assert dec.text_metadata.get(PNG_TEXT_KEY) == f"{project_id}/{seg_id}"

    # Matching metadata succeeds (including case-insensitive segment ID)
    check_segment_metadata(dec, project_id, "s0007")
    check_segment_metadata(dec, project_id, "S0007")

    # Wrong segment ID -> E_PROJECT_MISMATCH
    with pytest.raises(ComixError) as exc_seg:
        check_segment_metadata(dec, project_id, "s0008")
    assert exc_seg.value.code is ErrorCode.E_PROJECT_MISMATCH

    # Wrong project ID -> E_PROJECT_MISMATCH
    with pytest.raises(ComixError) as exc_proj:
        check_segment_metadata(dec, "other-project", seg_id)
    assert exc_proj.value.code is ErrorCode.E_PROJECT_MISMATCH

    # Absent metadata (editor stripped tEXt) -> allowed cleanly
    no_meta = tmp_path / "no_meta.png"
    save_png(arr, no_meta)
    dec_no_meta = decode_image(no_meta)
    assert PNG_TEXT_KEY not in dec_no_meta.text_metadata
    check_segment_metadata(dec_no_meta, project_id, seg_id)


def test_corrupt_truncated_missing_files_raise_e_corrupt_file(tmp_path: Path) -> None:
    # Missing file
    with pytest.raises(ComixError) as exc_missing:
        decode_image(tmp_path / "does_not_exist.png")
    assert exc_missing.value.code is ErrorCode.E_CORRUPT_FILE

    # Empty file
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ComixError) as exc_empty:
        decode_image(empty)
    assert exc_empty.value.code is ErrorCode.E_CORRUPT_FILE

    # Garbage bytes
    garbage = tmp_path / "garbage.png"
    garbage.write_bytes(b"not an image at all")
    with pytest.raises(ComixError) as exc_garbage:
        decode_image(garbage)
    assert exc_garbage.value.code is ErrorCode.E_CORRUPT_FILE

    # Truncated PNG
    valid = tmp_path / "valid.png"
    save_png(_make_unique_rgba(16, 16), valid)
    raw = valid.read_bytes()
    truncated = tmp_path / "truncated.png"
    truncated.write_bytes(raw[: len(raw) // 2])
    with pytest.raises(ComixError) as exc_trunc:
        decode_image(truncated)
    assert exc_trunc.value.code is ErrorCode.E_CORRUPT_FILE

    # Corrupted CRC in PNG IDAT
    bad_crc = bytearray(raw)
    idat_idx = bad_crc.find(b"IDAT")
    assert idat_idx > 0
    bad_crc[idat_idx + 5] ^= 0xFF
    corrupt_crc = tmp_path / "corrupt_crc.png"
    corrupt_crc.write_bytes(bytes(bad_crc))
    with pytest.raises(ComixError) as exc_crc:
        decode_image(corrupt_crc)
    assert exc_crc.value.code is ErrorCode.E_CORRUPT_FILE


def test_exif_orientation_6_jpeg_transposed_once(tmp_path: Path) -> None:
    # Stored image is 40 wide x 20 tall; top-left quadrant red, bottom-right blue.
    # EXIF orientation 6 means "rotated 90 CW" -> upright is 20 wide x 40 tall.
    stored = np.zeros((20, 40, 3), dtype=np.uint8)
    stored[:10, :10] = (250, 10, 10)  # top-left in stored
    stored[10:, 30:] = (10, 20, 250)  # bottom-right in stored

    img = Image.fromarray(stored, mode="RGB")
    exif = Image.Exif()
    exif[274] = 6
    jpg_path = tmp_path / "exif6.jpg"
    img.save(jpg_path, format="JPEG", quality=100, subsampling=0, exif=exif.tobytes())

    decoded = decode_image(jpg_path)
    assert decoded.orientation_applied == 6
    # Upright dimensions after orientation 6 (rotate 90 CW): width=20, height=40
    assert decoded.width == 20
    assert decoded.height == 40
    assert decoded.shape == (40, 20)

    # Stored top-left (x=2, y=2) rotates 90 CW to upright top-right (x = 20 - 1 - 2 = 17, y = 2)
    r, g, b, a = decoded.data[2, 17]
    assert int(r) > 200 and int(b) < 50 and int(a) == 255

    # Re-saving decoded raster as canonical PNG omits EXIF -> subsequent decode has orientation 1
    saved_png = tmp_path / "canonical.png"
    save_png(decoded.data, saved_png)
    redecoded = decode_image(saved_png)
    assert redecoded.orientation_applied == 1
    assert np.array_equal(redecoded.data, decoded.data)


def test_mask_png_round_trip(tmp_path: Path) -> None:
    mask = np.zeros((15, 21), dtype=np.uint8)
    mask[3:12, 4:18] = 255
    mask_path = tmp_path / "m.mask.png"

    save_mask_png(mask, mask_path)
    loaded = load_mask_png(mask_path)
    assert loaded.dtype == np.uint8
    assert loaded.shape == (15, 21)
    assert loaded.flags["C_CONTIGUOUS"]
    assert np.array_equal(loaded, mask)
