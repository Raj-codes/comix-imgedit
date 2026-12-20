"""Unit tests for comix_imgedit.core.hashing."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from comix_imgedit.core.hashing import (
    mask_sha256,
    ownership_sha256,
    raster_sha256,
    rasters_equal,
)


def _unique_rgba(w: int, h: int) -> np.ndarray:
    xs = np.arange(w, dtype=np.uint32)[None, :]
    ys = np.arange(h, dtype=np.uint32)[:, None]
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., 0] = (xs * 3 + 17) & 0xFF
    out[..., 1] = (ys * 5 + 29) & 0xFF
    out[..., 2] = ((xs ^ ys) + 113) & 0xFF
    alphas = np.array([0, 1, 127, 254, 255], dtype=np.uint8)
    out[..., 3] = alphas[(xs + ys) % 5]
    return out


def test_raster_sha256_matches_cxr1_spec() -> None:
    arr = _unique_rgba(7, 5)
    expected = hashlib.sha256(
        b"CXR1 RGBA8 7x5\n" + np.ascontiguousarray(arr, dtype=np.uint8).tobytes(order="C")
    ).hexdigest()
    assert raster_sha256(arr) == expected

    # Non-contiguous view produces identical hash to contiguous copy
    flipped_view = arr[:, ::-1, :]
    assert not flipped_view.flags["C_CONTIGUOUS"]
    assert raster_sha256(flipped_view) == raster_sha256(flipped_view.copy())

    # Reshaped 5x7 vs 7x5 with identical underlying bytes must hash differently due to WxH header
    reshaped = arr.reshape((7, 5, 4))
    assert raster_sha256(arr) != raster_sha256(reshaped)

    # Single-bit change in RGB under alpha == 0 changes strict canonical hash
    mutated = arr.copy()
    zero_alpha_pos = np.argwhere(mutated[..., 3] == 0)[0]
    y0, x0 = int(zero_alpha_pos[0]), int(zero_alpha_pos[1])
    mutated[y0, x0, 0] ^= 1
    assert raster_sha256(arr) != raster_sha256(mutated)


def test_mask_and_ownership_sha256_match_cxr1_spec() -> None:
    mask = np.array([[0, 255, 0], [255, 255, 0]], dtype=np.uint8)
    expected_mask = hashlib.sha256(b"CXR1 MASK8 3x2\n" + mask.tobytes(order="C")).hexdigest()
    assert mask_sha256(mask) == expected_mask
    assert mask_sha256(mask[:, ::-1]) == mask_sha256(mask[:, ::-1].copy())

    own_le = np.array([[1, 2, 513], [1024, 0, 65535]], dtype="<u2")
    own_be = own_le.astype(">u2")
    expected_own = hashlib.sha256(b"CXR1 OWN16 3x2\n" + own_le.tobytes(order="C")).hexdigest()
    assert ownership_sha256(own_le) == expected_own
    assert ownership_sha256(own_be) == expected_own


def test_hashing_rejects_invalid_shapes_and_dtypes() -> None:
    with pytest.raises(ValueError):
        raster_sha256(np.zeros((10, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        raster_sha256(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        raster_sha256(np.zeros((0, 10, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        raster_sha256(np.zeros((10, 10, 4), dtype=np.uint16))

    with pytest.raises(ValueError):
        mask_sha256(np.zeros((10, 10, 1), dtype=np.uint8))
    with pytest.raises(ValueError):
        mask_sha256(np.zeros((10, 10), dtype=np.uint16))

    with pytest.raises(ValueError):
        ownership_sha256(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        ownership_sha256(np.zeros((10, 10, 2), dtype=np.uint16))


def test_rasters_equal_strict_vs_transparent_normalized() -> None:
    a = _unique_rgba(16, 12)
    b = a.copy()
    assert rasters_equal(a, b, "strict")
    assert rasters_equal(a, b, "transparent_normalized")

    # Mutate nonzero RGB where alpha == 0 (simulating external editor discarding RGB under alpha 0)
    transparent_mask = b[..., 3] == 0
    assert np.any(transparent_mask)
    assert np.any(a[..., :3][transparent_mask] != 0)
    b[..., :3][transparent_mask] = 0

    assert not rasters_equal(a, b, "strict")
    assert rasters_equal(a, b, "transparent_normalized")

    # Mutate RGB where alpha == 1 -> fails both modes
    c = b.copy()
    alpha1_pos = np.argwhere(c[..., 3] == 1)[0]
    c[int(alpha1_pos[0]), int(alpha1_pos[1]), 1] ^= 0x01
    assert not rasters_equal(a, c, "strict")
    assert not rasters_equal(a, c, "transparent_normalized")

    # Mutate alpha from 0 to 1 -> fails both modes
    d = a.copy()
    alpha0_pos = np.argwhere(d[..., 3] == 0)[0]
    d[int(alpha0_pos[0]), int(alpha0_pos[1]), 3] = 1
    assert not rasters_equal(a, d, "strict")
    assert not rasters_equal(a, d, "transparent_normalized")

    # Different dimensions -> False
    assert not rasters_equal(a, _unique_rgba(15, 12), "strict")
    assert not rasters_equal(a, _unique_rgba(15, 12), "transparent_normalized")

    with pytest.raises(ValueError):
        rasters_equal(a, b, "invalid_mode")  # type: ignore[arg-type]
