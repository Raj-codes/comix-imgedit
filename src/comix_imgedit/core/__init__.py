"""Pure Python + NumPy raster and geometry engine for Comix ImgEdit."""

from __future__ import annotations

from comix_imgedit.core.compositor import (
    HEATMAP_INSIDE_RGBA,
    HEATMAP_OUTSIDE_RGBA,
    Engine,
    composite_all,
    composite_patch,
    compute_replace_stats,
    extract_patch,
)
from comix_imgedit.core.geometry import (
    clamp_rect,
    rect_edge_snap_targets,
    snap_drag_rect,
    snap_point_floor,
    validate_rect,
)
from comix_imgedit.core.hashing import (
    mask_sha256,
    ownership_sha256,
    raster_sha256,
    rasters_equal,
)

__all__ = [
    "Engine",
    "HEATMAP_INSIDE_RGBA",
    "HEATMAP_OUTSIDE_RGBA",
    "clamp_rect",
    "composite_all",
    "composite_patch",
    "compute_replace_stats",
    "extract_patch",
    "mask_sha256",
    "ownership_sha256",
    "raster_sha256",
    "rasters_equal",
    "rect_edge_snap_targets",
    "snap_drag_rect",
    "snap_point_floor",
    "validate_rect",
]
