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
from comix_imgedit.core.masks import (
    make_rect_mask,
    mask_area_px,
    split_mask_by_cut_line,
)
from comix_imgedit.core.ownership import (
    build_ownership_map,
    extract_masks_from_ownership,
    reconstruct_canvas,
    validate_ownership_coverage,
)
from comix_imgedit.core.rasterizer import (
    flatten_cubic_bezier,
    flatten_path_commands,
    rasterize_ellipse,
    rasterize_path,
    rasterize_polygon,
    tight_bbox_from_mask,
)

__all__ = [
    "Engine",
    "HEATMAP_INSIDE_RGBA",
    "HEATMAP_OUTSIDE_RGBA",
    "build_ownership_map",
    "clamp_rect",
    "composite_all",
    "composite_patch",
    "compute_replace_stats",
    "extract_masks_from_ownership",
    "extract_patch",
    "flatten_cubic_bezier",
    "flatten_path_commands",
    "make_rect_mask",
    "mask_area_px",
    "mask_sha256",
    "ownership_sha256",
    "raster_sha256",
    "rasterize_ellipse",
    "rasterize_path",
    "rasterize_polygon",
    "rasters_equal",
    "reconstruct_canvas",
    "rect_edge_snap_targets",
    "snap_drag_rect",
    "snap_point_floor",
    "split_mask_by_cut_line",
    "tight_bbox_from_mask",
    "validate_ownership_coverage",
    "validate_rect",
]
