"""Canonical raster, mask, and ownership SHA-256 hashing and pixel equality checks.

Pure Python + NumPy only: must never import Qt.
"""

from __future__ import annotations

import hashlib

import numpy as np

from comix_imgedit.contracts import EqualityMode


def validate_rgba8_array(raster: np.ndarray, name: str = "raster") -> None:
    """Validate that ``raster`` is a non-empty ``(H, W, 4)`` ``uint8`` NumPy array."""
    if not isinstance(raster, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(raster).__name__}.")
    if raster.dtype != np.uint8:
        raise ValueError(f"{name} must have dtype uint8, got {raster.dtype}.")
    if raster.ndim != 3 or raster.shape[2] != 4:
        raise ValueError(f"{name} must have shape (H, W, 4), got {raster.shape}.")
    if raster.shape[0] <= 0 or raster.shape[1] <= 0:
        raise ValueError(f"{name} must have positive height and width, got {raster.shape}.")


def validate_mask8_array(mask: np.ndarray, name: str = "mask") -> None:
    """Validate that ``mask`` is a non-empty ``(H, W)`` ``uint8`` NumPy array."""
    if not isinstance(mask, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(mask).__name__}.")
    if mask.dtype != np.uint8:
        raise ValueError(f"{name} must have dtype uint8, got {mask.dtype}.")
    if mask.ndim != 2:
        raise ValueError(f"{name} must have shape (H, W), got {mask.shape}.")
    if mask.shape[0] <= 0 or mask.shape[1] <= 0:
        raise ValueError(f"{name} must have positive height and width, got {mask.shape}.")


def validate_ownership16_array(ownership: np.ndarray, name: str = "ownership") -> None:
    """Validate that ``ownership`` is a non-empty ``(H, W)`` ``uint16`` NumPy array."""
    if not isinstance(ownership, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(ownership).__name__}.")
    if ownership.dtype.kind != "u" or ownership.dtype.itemsize != 2:
        raise ValueError(f"{name} must have dtype uint16, got {ownership.dtype}.")
    if ownership.ndim != 2:
        raise ValueError(f"{name} must have shape (H, W), got {ownership.shape}.")
    if ownership.shape[0] <= 0 or ownership.shape[1] <= 0:
        raise ValueError(f"{name} must have positive height and width, got {ownership.shape}.")


def raster_sha256(raster: np.ndarray) -> str:
    """Compute canonical ``CXR1 RGBA8 {w}x{h}\\n`` SHA-256 hex digest (D5)."""
    validate_rgba8_array(raster, "raster")
    h, w, _ = raster.shape
    header = f"CXR1 RGBA8 {w}x{h}\n".encode("ascii")
    payload = np.ascontiguousarray(raster, dtype=np.uint8).tobytes(order="C")
    hasher = hashlib.sha256(header)
    hasher.update(payload)
    return hasher.hexdigest()


def mask_sha256(mask: np.ndarray) -> str:
    """Compute canonical ``CXR1 MASK8 {w}x{h}\\n`` SHA-256 hex digest (D5)."""
    validate_mask8_array(mask, "mask")
    h, w = mask.shape
    header = f"CXR1 MASK8 {w}x{h}\n".encode("ascii")
    payload = np.ascontiguousarray(mask, dtype=np.uint8).tobytes(order="C")
    hasher = hashlib.sha256(header)
    hasher.update(payload)
    return hasher.hexdigest()


def ownership_sha256(ownership: np.ndarray) -> str:
    """Compute canonical ``CXR1 OWN16 {w}x{h}\\n`` little-endian SHA-256 hex digest (D5)."""
    validate_ownership16_array(ownership, "ownership")
    h, w = ownership.shape
    header = f"CXR1 OWN16 {w}x{h}\n".encode("ascii")
    payload = np.ascontiguousarray(ownership, dtype="<u2").tobytes(order="C")
    hasher = hashlib.sha256(header)
    hasher.update(payload)
    return hasher.hexdigest()


def rasters_equal(
    a: np.ndarray,
    b: np.ndarray,
    mode: EqualityMode = "strict",
) -> bool:
    """Compare two RGBA8 rasters under ``strict`` or ``transparent_normalized`` mode (D6)."""
    if mode not in ("strict", "transparent_normalized"):
        raise ValueError(f"Unsupported equality mode: {mode!r}.")
    validate_rgba8_array(a, "a")
    validate_rgba8_array(b, "b")
    if a.shape != b.shape:
        return False
    if mode == "strict":
        return bool(np.array_equal(a, b))

    if not np.array_equal(a[..., 3], b[..., 3]):
        return False
    non_transparent = (a[..., 3] != 0) | (b[..., 3] != 0)
    return bool(np.array_equal(a[..., :3][non_transparent], b[..., :3][non_transparent]))
