"""Persistence, lossless image codecs, manifest schema validation, and project storage.

Pure Python + NumPy + Pillow + pypng + jsonschema only: zero Qt imports.
"""

from __future__ import annotations

from comix_imgedit.io.codecs import (
    Codec,
    check_segment_metadata,
    decode_image,
    load_mask_png,
    save_mask_png,
    save_png,
)
from comix_imgedit.io.manifest import (
    canonical_mask_sha256,
    canonical_raster_sha256,
    load_manifest,
    save_manifest,
)
from comix_imgedit.io.store import ProjectStore

__all__ = [
    "Codec",
    "ProjectStore",
    "canonical_mask_sha256",
    "canonical_raster_sha256",
    "check_segment_metadata",
    "decode_image",
    "load_manifest",
    "load_mask_png",
    "save_manifest",
    "save_mask_png",
    "save_png",
]
