"""Persistence, lossless image codecs, manifest schema validation, bundles, and batch I/O.

Pure Python + NumPy + Pillow + pypng + jsonschema + stdlib zipfile only: zero Qt imports.
"""

from __future__ import annotations

from comix_imgedit.io.batch import (
    export_batch_pieces,
    extract_segment_id_from_stem,
    match_batch_import_folder,
)
from comix_imgedit.io.bundle import (
    export_bundle,
    import_bundle,
    load_ownership_png,
    save_ownership_png,
)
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
    "export_batch_pieces",
    "export_bundle",
    "extract_segment_id_from_stem",
    "import_bundle",
    "load_manifest",
    "load_mask_png",
    "load_ownership_png",
    "match_batch_import_folder",
    "save_manifest",
    "save_mask_png",
    "save_ownership_png",
    "save_png",
]
