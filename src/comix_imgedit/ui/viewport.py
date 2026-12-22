"""Pixel-accurate RGBA8 canvas viewport with halving box-filter mip pyramid and vector tools."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, QLineF, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import QMenu, QWidget

from comix_imgedit.contracts import RectI, SegmentKind, SegmentRecord, SegmentState
from comix_imgedit.core.fog_mask import (
    CLOUD_LOBES,
    render_fog_overlay_rgba,
    stamp_capsule_roi,
    stamp_cloud_roi,
)
from comix_imgedit.ui.tool_icons import make_precision_crosshair_cursor, make_tool_pixmap

MIN_ZOOM = 0.02
MAX_ZOOM = 64.0
MAX_MIP_LEVELS = 8
HANDLE_HALF_PX = 4.0
HANDLE_HIT_PX = 7.0
CLOSE_VERTEX_HIT_PX = 10.0
SUPPORTED_DROP_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

# Distinct muted colors for non-selected segment outlines
_SEGMENT_PALETTE = (
    QColor(96, 165, 250, 195),   # blue
    QColor(52, 211, 153, 195),   # emerald
    QColor(251, 191, 36, 195),   # amber
    QColor(192, 132, 252, 195),  # purple
    QColor(244, 114, 182, 195),  # pink
    QColor(56, 189, 248, 195),   # sky
)


class ViewportTool(StrEnum):
    SELECT = "select"
    RECT = "rect"
    PAN = "pan"
    ELLIPSE = "ellipse"
    POLYGON = "polygon"
    BEZIER = "bezier"
    FREEHAND = "freehand"
    CUT = "cut"
    FOG_BRUSH = "fog_brush"
    FOG_ERASER = "fog_eraser"
    FOG_CIRCLE = "fog_circle"
    FOG_CLOUD = "fog_cloud"


class _DragMode(StrEnum):
    NONE = "none"
    PAN = "pan"
    DRAW_RECT = "draw_rect"
    DRAW_ELLIPSE = "draw_ellipse"
    DRAW_FREEHAND = "draw_freehand"
    DRAW_CUT = "draw_cut"
    DRAW_FOG_BRUSH = "draw_fog_brush"
    DRAW_FOG_CLOUD = "draw_fog_cloud"
    DRAW_FOG_CIRCLE = "draw_fog_circle"
    DRAG_BEZIER_HANDLE = "drag_bezier_handle"
    MOVE_DRAFT = "move_draft"
    RESIZE_NW = "resize_nw"
    RESIZE_NE = "resize_ne"
    RESIZE_SW = "resize_sw"
    RESIZE_SE = "resize_se"


@dataclass
class _BezierNode:
    anchor: tuple[float, float]
    in_handle: tuple[float, float]
    out_handle: tuple[float, float]


def _box_downsample_2x(src: np.ndarray) -> np.ndarray:
    """Halve an RGBA8 array with exact 2x2 integer box averaging (handles odd dimensions)."""
    h, w = src.shape[:2]
    oh = (h + 1) // 2
    ow = (w + 1) // 2
    out = np.empty((oh, ow, 4), dtype=np.uint8)
    eh = h // 2
    ew = w // 2
    if eh > 0 and ew > 0:
        c00 = src[0 : 2 * eh : 2, 0 : 2 * ew : 2].astype(np.uint16)
        c01 = src[0 : 2 * eh : 2, 1 : 2 * ew : 2].astype(np.uint16)
        c10 = src[1 : 2 * eh : 2, 0 : 2 * ew : 2].astype(np.uint16)
        c11 = src[1 : 2 * eh : 2, 1 : 2 * ew : 2].astype(np.uint16)
        out[:eh, :ew] = ((c00 + c01 + c10 + c11 + 2) >> 2).astype(np.uint8)
    if w % 2 == 1 and eh > 0:
        r0 = src[0 : 2 * eh : 2, -1].astype(np.uint16)
        r1 = src[1 : 2 * eh : 2, -1].astype(np.uint16)
        out[:eh, ew] = ((r0 + r1 + 1) >> 1).astype(np.uint8)
    if h % 2 == 1 and ew > 0:
        b0 = src[-1, 0 : 2 * ew : 2].astype(np.uint16)
        b1 = src[-1, 1 : 2 * ew : 2].astype(np.uint16)
        out[eh, :ew] = ((b0 + b1 + 1) >> 1).astype(np.uint8)
    if h % 2 == 1 and w % 2 == 1:
        out[eh, ew] = src[-1, -1]
    return out


def _update_downsample_region(
    src: np.ndarray,
    dst: np.ndarray,
    mx0: int,
    my0: int,
    mx1: int,
    my1: int,
) -> None:
    """Recompute only dst[my0:my1, mx0:mx1] from src using 2x2 box averaging."""
    sh, sw = src.shape[:2]
    mx0 = max(0, mx0)
    my0 = max(0, my0)
    mx1 = min(dst.shape[1], mx1)
    my1 = min(dst.shape[0], my1)
    if mx1 <= mx0 or my1 <= my0:
        return

    full_x1 = min(mx1, sw // 2)
    full_y1 = min(my1, sh // 2)
    if full_x1 > mx0 and full_y1 > my0:
        sx0, sx1 = 2 * mx0, 2 * full_x1
        sy0, sy1 = 2 * my0, 2 * full_y1
        c00 = src[sy0:sy1:2, sx0:sx1:2].astype(np.uint16)
        c01 = src[sy0:sy1:2, sx0 + 1 : sx1 : 2].astype(np.uint16)
        c10 = src[sy0 + 1 : sy1 : 2, sx0:sx1:2].astype(np.uint16)
        c11 = src[sy0 + 1 : sy1 : 2, sx0 + 1 : sx1 : 2].astype(np.uint16)
        dst[my0:full_y1, mx0:full_x1] = ((c00 + c01 + c10 + c11 + 2) >> 2).astype(np.uint8)

    if mx1 > sw // 2 and sw % 2 == 1 and full_y1 > my0:
        sy0, sy1 = 2 * my0, 2 * full_y1
        r0 = src[sy0:sy1:2, -1].astype(np.uint16)
        r1 = src[sy0 + 1 : sy1 : 2, -1].astype(np.uint16)
        dst[my0:full_y1, sw // 2] = ((r0 + r1 + 1) >> 1).astype(np.uint8)

    if my1 > sh // 2 and sh % 2 == 1 and full_x1 > mx0:
        sx0, sx1 = 2 * mx0, 2 * full_x1
        b0 = src[-1, sx0:sx1:2].astype(np.uint16)
        b1 = src[-1, sx0 + 1 : sx1 : 2].astype(np.uint16)
        dst[sh // 2, mx0:full_x1] = ((b0 + b1 + 1) >> 1).astype(np.uint8)

    if mx1 > sw // 2 and my1 > sh // 2 and sw % 2 == 1 and sh % 2 == 1:
        dst[sh // 2, sw // 2] = src[-1, -1]


def _wrap_rgba_qimage(arr: np.ndarray) -> QImage:
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, int(arr.strides[0]), QImage.Format.Format_RGBA8888)


def _make_checker_brush(tile_px: int = 12) -> QBrush:
    pm = QPixmap(tile_px * 2, tile_px * 2)
    c_dark = QColor("#202226")
    c_light = QColor("#2a2d33")
    pm.fill(c_dark)
    p = QPainter(pm)
    p.fillRect(0, 0, tile_px, tile_px, c_light)
    p.fillRect(tile_px, tile_px, tile_px, tile_px, c_light)
    p.end()
    return QBrush(pm)


def _make_overlap_stripe_brush() -> QBrush:
    pm = QPixmap(10, 10)
    pm.fill(QColor(245, 158, 11, 28))
    p = QPainter(pm)
    pen = QPen(QColor(251, 191, 36, 130), 1.5)
    p.setPen(pen)
    p.drawLine(0, 10, 10, 0)
    p.drawLine(-5, 5, 5, -5)
    p.drawLine(5, 15, 15, 5)
    p.end()
    return QBrush(pm)


def _extract_mask_outline_edges(
    mask: np.ndarray,
    bbox: RectI,
    max_edges: int = 4000,
) -> list[tuple[float, float, float, float]]:
    """Compute canonical boundary edges (x0, y0, x1, y1) around nonzero pixels of a mask."""
    m = mask > 0
    h, w = m.shape
    step = 1
    if h * w > 512 * 512:
        step = max(1, int(math.ceil(math.sqrt((h * w) / (256 * 256)))))
        m = m[::step, ::step]
        h, w = m.shape

    pad = np.pad(m, 1, mode="constant", constant_values=False)
    cur = pad[1:-1, 1:-1]

    edges: list[tuple[float, float, float, float]] = []
    ox, oy = float(bbox.x), float(bbox.y)

    # Top edges: cur & ~pad[:-2, 1:-1]
    ty, tx = np.nonzero(cur & (~pad[:-2, 1:-1]))
    for y, x in zip(ty.tolist(), tx.tolist(), strict=False):
        edges.append((ox + x * step, oy + y * step, ox + (x + 1) * step, oy + y * step))

    # Bottom edges: cur & ~pad[2:, 1:-1]
    by, bx = np.nonzero(cur & (~pad[2:, 1:-1]))
    for y, x in zip(by.tolist(), bx.tolist(), strict=False):
        edges.append(
            (ox + x * step, oy + (y + 1) * step, ox + (x + 1) * step, oy + (y + 1) * step)
        )

    # Left edges: cur & ~pad[1:-1, :-2]
    ly, lx = np.nonzero(cur & (~pad[1:-1, :-2]))
    for y, x in zip(ly.tolist(), lx.tolist(), strict=False):
        edges.append((ox + x * step, oy + y * step, ox + x * step, oy + (y + 1) * step))

    # Right edges: cur & ~pad[1:-1, 2:]
    ry, rx = np.nonzero(cur & (~pad[1:-1, 2:]))
    for y, x in zip(ry.tolist(), rx.tolist(), strict=False):
        edges.append(
            (ox + (x + 1) * step, oy + y * step, ox + (x + 1) * step, oy + (y + 1) * step)
        )

    if len(edges) > max_edges:
        stride = max(1, len(edges) // max_edges)
        edges = edges[::stride]
    return edges


class ViewportWidget(QWidget):
    """High-speed canonical RGBA8 viewport with exact integer snapping and vector tools."""

    cursor_info = Signal(int, int, object)
    zoom_changed = Signal(float)
    rect_drawn = Signal(object)
    rect_modified = Signal(str, object)
    shape_drawn = Signal(object, object)
    cut_drawn = Signal(str, object)
    segment_selected = Signal(str)
    segment_delete_requested = Signal(str)
    file_dropped = Signal(str)
    file_dropped_on_segment = Signal(str, str)
    tool_changed = Signal(object)
    fog_brush_stroke = Signal(object, float, bool)
    fog_live_stroke_finished = Signal(object, object, str, object, object)
    fog_cloud_stamped = Signal(float, float, float)
    fog_circle_drawn = Signal(float, float, float)
    fog_brush_radius_step = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAcceptDrops(True)
        self.setMinimumSize(240, 180)

        self._level_arrays: list[np.ndarray] = []
        self._level_qimages: list[QImage] = []
        self._canvas_w: int = 0
        self._canvas_h: int = 0

        self._zoom: float = 1.0
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._fit_pending: bool = False

        self._tool: ViewportTool = ViewportTool.RECT
        self._space_held: bool = False
        self._drag_mode: _DragMode = _DragMode.NONE
        self._drag_start_view: QPointF = QPointF()
        self._drag_cur_view: QPointF = QPointF()
        self._hover_view: QPointF = QPointF()
        self._has_hover: bool = False
        self._pan_origin: tuple[float, float] = (0.0, 0.0)
        self._active_orig_rect: RectI | None = None
        self._preview_rect: RectI | None = None

        # Interactive vector/cut preview state (in canonical coordinates)
        self._preview_ellipse: tuple[float, float, float, float] | None = None
        self._poly_points: list[tuple[float, float]] = []
        self._bezier_nodes: list[_BezierNode] = []
        self._freehand_points: list[tuple[float, float]] = []
        self._cut_points: list[tuple[float, float]] = []
        self._fog_mode_active: bool = False
        self._fog_brush_radius: float = 28.0
        self._fog_stroke_points: list[tuple[float, float]] = []
        self._fog_circle_preview: tuple[float, float, float] | None = None
        # Real-time zero-latency fog overlay state (separate from mipmap pyramid)
        self._live_fog_mask: np.ndarray | None = None
        self._secondary_fog_mask: np.ndarray | None = None
        self._primary_fog_active: bool = True
        self._fog_overlay_arr: np.ndarray | None = None
        self._fog_overlay_qimage: QImage | None = None
        self._fog_view_mode: str = "fog_preview"
        self._fog_visible: bool = True
        self._fog_stroke_before: np.ndarray | None = None
        self._fog_stroke_dirty: RectI | None = None
        self._fog_cloud_last_pt: tuple[float, float] | None = None
        self._fog_cloud_count: int = 0
        self._last_cursor_qrect: QRect | None = None

        self._segments: list[SegmentRecord] = []
        self._masks: dict[str, np.ndarray] = {}
        self._selected_id: str | None = None
        self._outline_cache: dict[
            tuple[str, int, int, int, int, str | int],
            list[tuple[float, float, float, float]],
        ] = {}
        self._overlap_rects: list[RectI] = []
        self._roi: RectI | None = None
        self._snap_edges_enabled: bool = False
        self._min_size_px: int = 1
        self._max_size_px: int = 0  # 0 = unbounded

        self._checker_brush: QBrush = _make_checker_brush(10)
        self._overlap_brush: QBrush = _make_overlap_stripe_brush()
        self._ants_offset: float = 0.0
        self._ants_timer = QTimer(self)
        self._ants_timer.setInterval(120)
        self._ants_timer.timeout.connect(self._tick_marching_ants)
        self._enable_ants_animation = os.environ.get("QT_QPA_PLATFORM", "") != "offscreen"

        self._sync_cursor()

    @property
    def has_raster(self) -> bool:
        return bool(self._level_arrays)

    @property
    def canvas_size(self) -> tuple[int, int]:
        return (self._canvas_w, self._canvas_h)

    @property
    def zoom(self) -> float:
        return self._zoom

    @property
    def pan(self) -> tuple[float, float]:
        return (self._pan_x, self._pan_y)

    @property
    def tool(self) -> ViewportTool:
        return self._tool

    @property
    def selected_segment_id(self) -> str | None:
        return self._selected_id

    @property
    def mip_count(self) -> int:
        return len(self._level_arrays)

    @property
    def overlap_rects(self) -> list[RectI]:
        return list(self._overlap_rects)

    def set_tool(self, tool: ViewportTool | str) -> None:
        new_tool = ViewportTool(tool)
        if new_tool != self._tool:
            self.cancel_active_drawing()
            self._tool = new_tool
            self.tool_changed.emit(self._tool)
        else:
            self._tool = new_tool
        self._sync_cursor()
        self.update()

    def cancel_active_drawing(self) -> None:
        if (
            self._drag_mode in {_DragMode.DRAW_FOG_BRUSH, _DragMode.DRAW_FOG_CLOUD}
            and self._fog_stroke_before is not None
            and self._live_fog_mask is not None
        ):
            self._live_fog_mask[...] = self._fog_stroke_before
            if self._fog_stroke_dirty is not None:
                self._refresh_fog_overlay_roi(self._fog_stroke_dirty)
        self._drag_mode = _DragMode.NONE
        self._preview_rect = None
        self._preview_ellipse = None
        self._poly_points.clear()
        self._bezier_nodes.clear()
        self._freehand_points.clear()
        self._cut_points.clear()
        self._fog_stroke_points.clear()
        self._fog_circle_preview = None
        self._fog_stroke_before = None
        self._fog_stroke_dirty = None
        self._fog_cloud_last_pt = None
        self._fog_cloud_count = 0
        self.update()

    def set_raster(self, raster: np.ndarray, *, fit: bool = True) -> None:
        """Load a canonical (H, W, 4) uint8 RGBA8 raster and build its halving mip pyramid."""
        base = np.ascontiguousarray(raster, dtype=np.uint8).copy()
        if base.ndim != 3 or base.shape[2] != 4:
            raise ValueError(f"Expected (H, W, 4) uint8 raster, got shape={base.shape}")
        self._canvas_h, self._canvas_w = int(base.shape[0]), int(base.shape[1])

        self._level_arrays = [base]
        cur = base
        while len(self._level_arrays) < MAX_MIP_LEVELS and (cur.shape[0] >= 2 or cur.shape[1] >= 2):
            if cur.shape[0] == 1 and cur.shape[1] == 1:
                break
            cur = _box_downsample_2x(cur)
            self._level_arrays.append(cur)

        self._level_qimages = [_wrap_rgba_qimage(arr) for arr in self._level_arrays]
        self.cancel_active_drawing()

        if fit:
            if self.width() > 32 and self.height() > 32:
                self.zoom_to_fit()
            else:
                self._fit_pending = True
                self.set_zoom(1.0)
        self.update()

    def update_region(self, rect: RectI, new_composite: np.ndarray) -> None:
        """Dirty-rect update: update only affected level-0 and mip pixels and repaint dirty rect."""
        if not self._level_arrays:
            return
        x0 = max(0, rect.x)
        y0 = max(0, rect.y)
        x1 = min(self._canvas_w, rect.x2)
        y1 = min(self._canvas_h, rect.y2)
        if x1 <= x0 or y1 <= y0:
            return

        lvl0 = self._level_arrays[0]
        if new_composite.shape[:2] == (self._canvas_h, self._canvas_w):
            lvl0[y0:y1, x0:x1] = new_composite[y0:y1, x0:x1]
        elif new_composite.shape[:2] == (rect.h, rect.w):
            lvl0[y0:y1, x0:x1] = new_composite[
                y0 - rect.y : y1 - rect.y,
                x0 - rect.x : x1 - rect.x,
            ]
        else:
            raise ValueError(
                f"new_composite shape {new_composite.shape} matches neither canvas nor rect {rect}"
            )
        self._level_qimages[0] = _wrap_rgba_qimage(lvl0)

        mx0, my0, mx1, my1 = x0, y0, x1, y1
        for k in range(1, len(self._level_arrays)):
            mx0 = mx0 // 2
            my0 = my0 // 2
            mx1 = (mx1 + 1) // 2
            my1 = (my1 + 1) // 2
            _update_downsample_region(
                self._level_arrays[k - 1],
                self._level_arrays[k],
                mx0,
                my0,
                mx1,
                my1,
            )
            self._level_qimages[k] = _wrap_rgba_qimage(self._level_arrays[k])

        dirty_view = self.canonical_rect_to_view(RectI(x0, y0, x1 - x0, y1 - y0))
        pad = 8
        dirty_qrect = QRect(
            int(math.floor(dirty_view.left())) - pad,
            int(math.floor(dirty_view.top())) - pad,
            int(math.ceil(dirty_view.width())) + 2 * pad,
            int(math.ceil(dirty_view.height())) + 2 * pad,
        )
        self.update(dirty_qrect)

    def set_segments(
        self,
        segments: list[SegmentRecord],
        selected_id: str | None = None,
        masks: dict[str, np.ndarray] | None = None,
    ) -> None:
        self._segments = list(segments)
        if masks is not None:
            self._masks = dict(masks)
        self._selected_id = selected_id or None
        self._recompute_overlaps()
        if self._enable_ants_animation and self._selected_id is not None:
            if not self._ants_timer.isActive():
                self._ants_timer.start()
        else:
            self._ants_timer.stop()
        self.update()

    def set_selected_segment(self, seg_id: str | None) -> None:
        self._selected_id = seg_id or None
        if self._enable_ants_animation and self._selected_id is not None:
            if not self._ants_timer.isActive():
                self._ants_timer.start()
        else:
            self._ants_timer.stop()
        self.update()

    def set_pan(self, pan_x: float, pan_y: float) -> None:
        self._pan_x = float(pan_x)
        self._pan_y = float(pan_y)
        self.update()

    def set_zoom(self, zoom: float, anchor_view_pos: QPointF | None = None) -> None:
        clamped = max(MIN_ZOOM, min(MAX_ZOOM, float(zoom)))
        if anchor_view_pos is None:
            anchor_view_pos = QPointF(self.width() * 0.5, self.height() * 0.5)
        cx, cy = self.view_to_canonical(anchor_view_pos.x(), anchor_view_pos.y())
        self._zoom = clamped
        self._pan_x = anchor_view_pos.x() - cx * clamped
        self._pan_y = anchor_view_pos.y() - cy * clamped
        self._fit_pending = False
        self.zoom_changed.emit(self._zoom)
        self.update()

    def zoom_to_fit(self) -> None:
        if self._canvas_w <= 0 or self._canvas_h <= 0:
            return
        avail_w = max(32.0, float(self.width() - 32))
        avail_h = max(32.0, float(self.height() - 32))
        z = min(avail_w / self._canvas_w, avail_h / self._canvas_h)
        z = max(MIN_ZOOM, min(MAX_ZOOM, z))
        self._zoom = z
        self._pan_x = float(math.floor((self.width() - self._canvas_w * z) * 0.5))
        self._pan_y = float(math.floor((self.height() - self._canvas_h * z) * 0.5))
        self._fit_pending = False
        self.zoom_changed.emit(self._zoom)
        self.update()

    def zoom_to_actual(self) -> None:
        """Set zoom to 100% (1.0), centered on canvas or current viewport center."""
        if self._canvas_w <= 0 or self._canvas_h <= 0:
            self.set_zoom(1.0)
            return
        if self._canvas_w <= self.width() and self._canvas_h <= self.height():
            self._zoom = 1.0
            self._pan_x = float(math.floor((self.width() - self._canvas_w) * 0.5))
            self._pan_y = float(math.floor((self.height() - self._canvas_h) * 0.5))
            self._fit_pending = False
            self.zoom_changed.emit(self._zoom)
            self.update()
        else:
            self.set_zoom(1.0)

    def view_to_canonical(self, vx: float, vy: float) -> tuple[float, float]:
        return ((vx - self._pan_x) / self._zoom, (vy - self._pan_y) / self._zoom)

    def widget_to_canonical(self, vx: float, vy: float) -> tuple[float, float]:
        return self.view_to_canonical(vx, vy)

    def canonical_to_view(self, cx: float, cy: float) -> QPointF:
        return QPointF(self._pan_x + cx * self._zoom, self._pan_y + cy * self._zoom)

    def canonical_to_widget(self, cx: float, cy: float) -> QPointF:
        return self.canonical_to_view(cx, cy)

    def canonical_rect_to_view(self, rect: RectI) -> QRectF:
        tl = self.canonical_to_view(rect.x, rect.y)
        return QRectF(tl.x(), tl.y(), rect.w * self._zoom, rect.h * self._zoom)

    def pick_pixel(self, vx: float, vy: float) -> tuple[int, int]:
        """Map view point to integer pixel index via floor (Decision D1)."""
        cx, cy = self.view_to_canonical(vx, vy)
        return (math.floor(cx), math.floor(cy))

    def _clamped_canonical_point(self, pos: QPointF) -> tuple[float, float]:
        cx, cy = self.view_to_canonical(pos.x(), pos.y())
        cx = max(0.0, min(float(self._canvas_w), float(cx)))
        cy = max(0.0, min(float(self._canvas_h), float(cy)))
        return (round(cx, 3), round(cy, 3))

    def set_fog_mode(self, active: bool) -> None:
        self._fog_mode_active = bool(active)
        self.cancel_active_drawing()
        self._sync_cursor()
        self.update()

    def set_fog_brush_radius(self, radius_px: float) -> None:
        self._fog_brush_radius = max(1.0, float(radius_px))
        if self._fog_mode_active:
            self._update_cursor_overlay_region()

    def set_fog_overlay(
        self,
        mask: np.ndarray | None,
        *,
        view_mode: str = "fog_preview",
        fog_visible: bool = True,
        dirty_rect: RectI | None = None,
        secondary_mask: np.ndarray | None = None,
        primary_active: bool = True,
    ) -> None:
        """Update the live fog overlay buffer without rebuilding base image mipmaps."""
        mode_changed = (
            view_mode != self._fog_view_mode
            or bool(fog_visible) != self._fog_visible
            or bool(primary_active) != self._primary_fog_active
        )
        sec_changed = (secondary_mask is None) != (self._secondary_fog_mask is None)
        if not sec_changed and secondary_mask is not None and self._secondary_fog_mask is not None:
            sec_changed = not np.array_equal(secondary_mask, self._secondary_fog_mask)
        self._fog_view_mode = str(view_mode)
        self._fog_visible = bool(fog_visible)
        self._primary_fog_active = bool(primary_active)
        self._secondary_fog_mask = (
            np.ascontiguousarray(secondary_mask, dtype=np.uint8).copy()
            if secondary_mask is not None
            else None
        )
        if mask is None:
            self._live_fog_mask = None
            self._fog_overlay_arr = None
            self._fog_overlay_qimage = None
            self.update()
            return

        h, w = mask.shape
        shape_changed = (
            self._live_fog_mask is None
            or self._live_fog_mask.shape != (h, w)
            or self._fog_overlay_arr is None
            or self._fog_overlay_arr.shape != (h, w, 4)
        )
        render_pri = (
            self._live_fog_mask
            if self._primary_fog_active and self._live_fog_mask is not None
            else np.zeros((h, w), dtype=np.uint8)
        )
        if shape_changed or mode_changed or sec_changed or dirty_rect is None:
            self._live_fog_mask = np.ascontiguousarray(mask, dtype=np.uint8).copy()
            render_pri = (
                self._live_fog_mask
                if self._primary_fog_active
                else np.zeros((h, w), dtype=np.uint8)
            )
            self._fog_overlay_arr = render_fog_overlay_rgba(
                render_pri,
                view_mode=self._fog_view_mode,
                fog_visible=self._fog_visible,
                out=self._fog_overlay_arr if not shape_changed else None,
                roi=None,
                secondary_mask=self._secondary_fog_mask,
            )
            self._fog_overlay_qimage = _wrap_rgba_qimage(self._fog_overlay_arr)
            self.update()
            return

        # Ultra-fast dirty-rect sync
        x0 = max(0, dirty_rect.x)
        y0 = max(0, dirty_rect.y)
        x1 = min(w, dirty_rect.x2)
        y1 = min(h, dirty_rect.y2)
        if x1 > x0 and y1 > y0:
            self._live_fog_mask[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
            self._refresh_fog_overlay_roi(RectI(x0, y0, x1 - x0, y1 - y0))

    def _refresh_fog_overlay_roi(self, dirty: RectI) -> None:
        """Re-render only the dirty canonical region of the fog overlay and repaint it."""
        if self._live_fog_mask is None or self._fog_overlay_arr is None:
            return
        render_pri = (
            self._live_fog_mask
            if self._primary_fog_active
            else np.zeros_like(self._live_fog_mask)
        )
        render_fog_overlay_rgba(
            render_pri,
            view_mode=self._fog_view_mode,
            fog_visible=self._fog_visible,
            out=self._fog_overlay_arr,
            roi=dirty,
            secondary_mask=self._secondary_fog_mask,
        )
        dirty_view = self.canonical_rect_to_view(dirty)
        pad = 10
        dirty_qrect = QRect(
            int(math.floor(dirty_view.left())) - pad,
            int(math.floor(dirty_view.top())) - pad,
            int(math.ceil(dirty_view.width())) + 2 * pad,
            int(math.ceil(dirty_view.height())) + 2 * pad,
        )
        cur_qrect = self._compute_cursor_overlay_qrect()
        if cur_qrect is not None:
            dirty_qrect = dirty_qrect.united(cur_qrect)
        if self._last_cursor_qrect is not None:
            dirty_qrect = dirty_qrect.united(self._last_cursor_qrect)
        self._last_cursor_qrect = cur_qrect
        self.update(dirty_qrect)

    @staticmethod
    def _union_rect(a: RectI | None, b: RectI | None) -> RectI | None:
        if a is None:
            return b
        if b is None:
            return a
        x0 = min(a.x, b.x)
        y0 = min(a.y, b.y)
        x1 = max(a.x2, b.x2)
        y1 = max(a.y2, b.y2)
        return RectI(x0, y0, x1 - x0, y1 - y0)

    def _compute_cursor_overlay_qrect(self) -> QRect | None:
        if not self._fog_mode_active or not self._has_hover:
            return None
        if self._tool in {ViewportTool.FOG_BRUSH, ViewportTool.FOG_ERASER, ViewportTool.FOG_CLOUD}:
            scale = 1.25 if self._tool == ViewportTool.FOG_CLOUD else 1.05
            vr = max(8.0, self._fog_brush_radius * self._zoom * scale)
        else:
            vr = 16.0
        pad = 44.0  # room for floating tool icon badge + outline halo
        return QRect(
            int(math.floor(self._hover_view.x() - vr - pad)),
            int(math.floor(self._hover_view.y() - vr - pad)),
            int(math.ceil((vr + pad) * 2.0)),
            int(math.ceil((vr + pad) * 2.0)),
        )

    def _update_cursor_overlay_region(self) -> None:
        cur = self._compute_cursor_overlay_qrect()
        prev = self._last_cursor_qrect
        self._last_cursor_qrect = cur
        if cur is not None and prev is not None:
            self.update(cur.united(prev))
        elif cur is not None:
            self.update(cur)
        elif prev is not None:
            self.update(prev)
        else:
            self.update()

    def set_roi(self, roi: RectI | None) -> None:
        self._roi = roi
        self.update()

    @property
    def roi(self) -> RectI | None:
        return self._roi

    def set_constraints(self, *, snap_edges: bool, min_size: int = 1, max_size: int = 0) -> None:
        self._snap_edges_enabled = bool(snap_edges)
        self._min_size_px = max(1, int(min_size))
        self._max_size_px = max(0, int(max_size))

    def _apply_edge_snap_x(self, cx: float, exclude_id: str | None = None) -> int:
        val = int(round(cx))
        if self._snap_edges_enabled and self._segments and self._zoom > 0:
            tol = 6.0 / self._zoom
            best = val
            best_d = tol + 1e-6
            for seg in self._segments:
                if exclude_id and seg.id == exclude_id:
                    continue
                for edge in (seg.bbox.x, seg.bbox.x2):
                    d = abs(cx - edge)
                    if d <= best_d:
                        best_d = d
                        best = edge
            val = best
        return val

    def _apply_edge_snap_y(self, cy: float, exclude_id: str | None = None) -> int:
        val = int(round(cy))
        if self._snap_edges_enabled and self._segments and self._zoom > 0:
            tol = 6.0 / self._zoom
            best = val
            best_d = tol + 1e-6
            for seg in self._segments:
                if exclude_id and seg.id == exclude_id:
                    continue
                for edge in (seg.bbox.y, seg.bbox.y2):
                    d = abs(cy - edge)
                    if d <= best_d:
                        best_d = d
                        best = edge
            val = best
        return val

    def snap_drag_edges(
        self,
        vx0: float,
        vy0: float,
        vx1: float,
        vy1: float,
    ) -> RectI | None:
        """Snap view drag endpoints via nearest-integer round clamped to ROI / [0, W] x [0, H]."""
        if self._canvas_w <= 0 or self._canvas_h <= 0:
            return None
        cx0, cy0 = self.view_to_canonical(vx0, vy0)
        cx1, cy1 = self.view_to_canonical(vx1, vy1)
        ix0 = self._apply_edge_snap_x(cx0)
        iy0 = self._apply_edge_snap_y(cy0)
        ix1 = self._apply_edge_snap_x(cx1)
        iy1 = self._apply_edge_snap_y(cy1)

        bx0, by0, bx1, by1 = (
            (self._roi.x, self._roi.y, self._roi.x2, self._roi.y2)
            if self._roi is not None
            else (0, 0, self._canvas_w, self._canvas_h)
        )
        ix0 = max(bx0, min(bx1, ix0))
        iy0 = max(by0, min(by1, iy0))
        ix1 = max(bx0, min(bx1, ix1))
        iy1 = max(by0, min(by1, iy1))
        x_lo, x_hi = (ix0, ix1) if ix0 <= ix1 else (ix1, ix0)
        y_lo, y_hi = (iy0, iy1) if iy0 <= iy1 else (iy1, iy0)
        w = x_hi - x_lo
        h = y_hi - y_lo
        if w <= 0 or h <= 0:
            return None
        if w < self._min_size_px:
            w = min(self._min_size_px, bx1 - x_lo)
        if h < self._min_size_px:
            h = min(self._min_size_px, by1 - y_lo)
        if self._max_size_px > 0:
            w = min(w, self._max_size_px)
            h = min(h, self._max_size_px)
        return RectI(x_lo, y_lo, w, h)

    def _compute_ellipse_from_view_drag(
        self,
        vx0: float,
        vy0: float,
        vx1: float,
        vy1: float,
    ) -> tuple[float, float, float, float] | None:
        if self._canvas_w <= 0 or self._canvas_h <= 0:
            return None
        cx0, cy0 = self.view_to_canonical(vx0, vy0)
        cx1, cy1 = self.view_to_canonical(vx1, vy1)
        x0 = max(0.0, min(float(self._canvas_w), cx0))
        y0 = max(0.0, min(float(self._canvas_h), cy0))
        x1 = max(0.0, min(float(self._canvas_w), cx1))
        y1 = max(0.0, min(float(self._canvas_h), cy1))
        rx = abs(x1 - x0) * 0.5
        ry = abs(y1 - y0) * 0.5
        if rx < 0.5 or ry < 0.5:
            return None
        cx = (x0 + x1) * 0.5
        cy = (y0 + y1) * 0.5
        return (round(cx, 3), round(cy, 3), round(rx, 3), round(ry, 3))

    def select_mip_level(self) -> int:
        """Return 0 whenever zoom >= 1.0; halving mip index only when zoom < 1.0."""
        if not self._level_qimages or self._zoom >= 1.0:
            return 0
        inv = 1.0 / self._zoom
        lvl = int(math.floor(math.log2(inv)))
        return max(0, min(len(self._level_qimages) - 1, lvl))

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._fit_pending and self.width() > 32 and self.height() > 32:
            self.zoom_to_fit()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(event.rect(), QColor("#16171a"))

        if not self._level_qimages or self._canvas_w <= 0 or self._canvas_h <= 0:
            painter.end()
            return

        exposed = QRectF(event.rect())
        canvas_dest = QRectF(
            self._pan_x,
            self._pan_y,
            self._canvas_w * self._zoom,
            self._canvas_h * self._zoom,
        )
        visible_dest = canvas_dest.intersected(exposed)

        if not visible_dest.isEmpty():
            painter.fillRect(visible_dest, self._checker_brush)

            lvl = self.select_mip_level()
            step = 1 << lvl
            qimg = self._level_qimages[lvl]
            mw, mh = qimg.width(), qimg.height()

            cx_min, cy_min = self.view_to_canonical(exposed.left() - 1.0, exposed.top() - 1.0)
            cx_max, cy_max = self.view_to_canonical(exposed.right() + 1.0, exposed.bottom() + 1.0)

            mx0 = max(0, int(math.floor(cx_min / step)))
            my0 = max(0, int(math.floor(cy_min / step)))
            mx1 = min(mw, int(math.ceil(cx_max / step)))
            my1 = min(mh, int(math.ceil(cy_max / step)))

            if mx1 > mx0 and my1 > my0:
                src_rect = QRectF(mx0, my0, mx1 - mx0, my1 - my0)
                dst_rect = QRectF(
                    self._pan_x + (mx0 * step) * self._zoom,
                    self._pan_y + (my0 * step) * self._zoom,
                    (mx1 - mx0) * step * self._zoom,
                    (my1 - my0) * step * self._zoom,
                )
                painter.save()
                painter.setClipRect(visible_dest)
                painter.setRenderHint(
                    QPainter.RenderHint.SmoothPixmapTransform,
                    self._zoom < 1.0,
                )
                painter.drawImage(dst_rect, qimg, src_rect)
                # Real-time zero-latency Fog Mask overlay (clipped strictly to visible region)
                if (
                    self._fog_mode_active
                    and self._fog_visible
                    and self._fog_view_mode in ("fog_preview", "export_preview")
                    and self._fog_overlay_qimage is not None
                ):
                    fx0 = max(0, int(math.floor(cx_min)))
                    fy0 = max(0, int(math.floor(cy_min)))
                    fx1 = min(self._canvas_w, int(math.ceil(cx_max)))
                    fy1 = min(self._canvas_h, int(math.ceil(cy_max)))
                    if fx1 > fx0 and fy1 > fy0:
                        f_src = QRectF(fx0, fy0, fx1 - fx0, fy1 - fy0)
                        f_dst = QRectF(
                            self._pan_x + fx0 * self._zoom,
                            self._pan_y + fy0 * self._zoom,
                            (fx1 - fx0) * self._zoom,
                            (fy1 - fy0) * self._zoom,
                        )
                        painter.setRenderHint(
                            QPainter.RenderHint.SmoothPixmapTransform,
                            self._zoom < 1.0,
                        )
                        painter.drawImage(f_dst, self._fog_overlay_qimage, f_src)
                painter.restore()

            if self._zoom >= 8.0:
                self._paint_pixel_grid(painter, visible_dest, cx_min, cy_min, cx_max, cy_max)

        painter.setPen(QPen(QColor(80, 86, 98, 180), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(canvas_dest)

        if (
            self._segments
            or self._drag_mode != _DragMode.NONE
            or self._has_active_vector_preview()
            or self._fog_mode_active
        ):
            self._paint_segments(painter)
            self._paint_interactive_previews(painter)
        painter.end()

    def _has_active_vector_preview(self) -> bool:
        return bool(
            self._preview_ellipse is not None
            or self._poly_points
            or self._bezier_nodes
            or self._freehand_points
            or self._cut_points
            or self._fog_stroke_points
            or self._fog_circle_preview is not None
            or (self._fog_mode_active and self._has_hover)
        )

    def _paint_pixel_grid(
        self,
        painter: QPainter,
        clip_rect: QRectF,
        cx_min: float,
        cy_min: float,
        cx_max: float,
        cy_max: float,
    ) -> None:
        ix0 = max(0, int(math.floor(cx_min)))
        iy0 = max(0, int(math.floor(cy_min)))
        ix1 = min(self._canvas_w, int(math.ceil(cx_max)))
        iy1 = min(self._canvas_h, int(math.ceil(cy_max)))
        lines: list[QLineF] = []
        top_y = max(clip_rect.top(), self._pan_y + iy0 * self._zoom)
        bot_y = min(clip_rect.bottom(), self._pan_y + iy1 * self._zoom)
        left_x = max(clip_rect.left(), self._pan_x + ix0 * self._zoom)
        right_x = min(clip_rect.right(), self._pan_x + ix1 * self._zoom)

        for x in range(ix0, ix1 + 1):
            vx = self._pan_x + x * self._zoom
            lines.append(QLineF(vx, top_y, vx, bot_y))
        for y in range(iy0, iy1 + 1):
            vy = self._pan_y + y * self._zoom
            lines.append(QLineF(left_x, vy, right_x, vy))

        if lines:
            painter.save()
            painter.setClipRect(clip_rect)
            pen = QPen(QColor(255, 255, 255, 42), 0.0)
            painter.setPen(pen)
            painter.drawLines(lines)
            painter.restore()

    def _paint_segments(self, painter: QPainter) -> None:
        if self._fog_mode_active:
            if self._drag_mode == _DragMode.DRAW_RECT and self._preview_rect is not None:
                painter.save()
                rv = self.canonical_rect_to_view(self._preview_rect)
                painter.setBrush(QColor(246, 250, 255, 165))
                painter.setPen(QPen(QColor(15, 23, 42, 220), 2.2))
                painter.drawRect(rv)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor("#38bdf8"), 1.6, Qt.PenStyle.DashLine))
                painter.drawRect(rv)
                painter.restore()
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        # 1. Overlap preview indicator when patch segments overlap
        if self._overlap_rects:
            ov_pen = QPen(QColor(245, 158, 11, 210), 1.2, Qt.PenStyle.DotLine)
            for ov_rect in self._overlap_rects:
                rv = self.canonical_rect_to_view(ov_rect)
                painter.fillRect(rv, self._overlap_brush)
                painter.setPen(ov_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(rv)

        # 2. Non-selected segment outlines (subtle colored dashed borders + mask outline)
        for idx, seg in enumerate(self._segments):
            if seg.id == self._selected_id:
                continue
            color = _SEGMENT_PALETTE[idx % len(_SEGMENT_PALETTE)]
            dash_pen = QPen(color, 1.2, Qt.PenStyle.DashLine)
            painter.setPen(dash_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)

            mask = self._masks.get(seg.id)
            if mask is not None and seg.kind != SegmentKind.RECT:
                self._paint_mask_outline(painter, seg, mask, dash_pen)
                subtle_bbox_pen = QPen(QColor(color.red(), color.green(), color.blue(), 75), 1.0)
                painter.setPen(subtle_bbox_pen)
                painter.drawRect(self.canonical_rect_to_view(seg.bbox))
            else:
                painter.drawRect(self.canonical_rect_to_view(seg.bbox))

        # 3. Selected segment (crisp highlight for mask outline + bbox/handles)
        selected = self._get_selected_segment()
        if selected is not None:
            active_rect = (
                self._preview_rect
                if (
                    self._preview_rect is not None
                    and self._drag_mode != _DragMode.DRAW_RECT
                )
                else selected.bbox
            )
            is_draft = selected.state == SegmentState.DRAFT
            sel_mask = self._masks.get(selected.id)
            if sel_mask is not None and selected.kind != SegmentKind.RECT:
                shadow_pen = QPen(QColor(15, 17, 21, 230), 2.6)
                hi_pen = QPen(
                    QColor("#60a5fa") if is_draft else QColor("#34d399"),
                    1.6,
                )
                self._paint_mask_outline(painter, selected, sel_mask, shadow_pen)
                self._paint_mask_outline(painter, selected, sel_mask, hi_pen)
            self._paint_high_contrast_box(
                painter,
                self.canonical_rect_to_view(active_rect),
                is_draft=is_draft,
                show_handles=(is_draft and selected.kind == SegmentKind.RECT),
            )

        if self._roi is not None:
            roi_rect = self.canonical_rect_to_view(self._roi)
            roi_pen = QPen(QColor("#22d3ee"), 1.6, Qt.PenStyle.DashLine)
            painter.setPen(roi_pen)
            painter.setBrush(QColor(34, 211, 238, 18))
            painter.drawRect(roi_rect)

        if self._drag_mode == _DragMode.DRAW_RECT and self._preview_rect is not None:
            self._paint_high_contrast_box(
                painter,
                self.canonical_rect_to_view(self._preview_rect),
                is_draft=True,
                show_handles=True,
            )

        painter.restore()

    def _paint_mask_outline(
        self,
        painter: QPainter,
        seg: SegmentRecord,
        mask: np.ndarray,
        pen: QPen,
    ) -> None:
        key = (
            seg.id,
            seg.bbox.x,
            seg.bbox.y,
            seg.bbox.w,
            seg.bbox.h,
            seg.mask.raster_sha256 or id(mask),
        )
        edges = self._outline_cache.get(key)
        if edges is None:
            edges = _extract_mask_outline_edges(mask, seg.bbox)
            if len(self._outline_cache) > 128:
                self._outline_cache.clear()
            self._outline_cache[key] = edges

        if not edges:
            return
        z = self._zoom
        px = self._pan_x
        py = self._pan_y
        lines = [
            QLineF(px + x0 * z, py + y0 * z, px + x1 * z, py + y1 * z)
            for (x0, y0, x1, y1) in edges
        ]
        painter.setPen(pen)
        painter.drawLines(lines)

    def _paint_high_contrast_box(
        self,
        painter: QPainter,
        r_view: QRectF,
        *,
        is_draft: bool,
        show_handles: bool = True,
    ) -> None:
        painter.setBrush(QColor(59, 130, 246, 20) if is_draft else QColor(16, 185, 129, 18))
        base_pen = QPen(QColor(15, 17, 21, 230), 2.0)
        painter.setPen(base_pen)
        painter.drawRect(r_view)

        dash_pen = QPen(
            QColor("#60a5fa") if is_draft else QColor("#fbbf24"),
            1.5,
            Qt.PenStyle.CustomDashLine,
        )
        dash_pen.setDashPattern([5.0, 4.0])
        dash_pen.setDashOffset(self._ants_offset)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(dash_pen)
        painter.drawRect(r_view)

        if show_handles:
            corners = [
                r_view.topLeft(),
                r_view.topRight(),
                r_view.bottomLeft(),
                r_view.bottomRight(),
            ]
            painter.setPen(QPen(QColor("#111318"), 1.2))
            painter.setBrush(QColor("#f8fafc"))
            for pt in corners:
                h_rect = QRectF(
                    pt.x() - HANDLE_HALF_PX,
                    pt.y() - HANDLE_HALF_PX,
                    HANDLE_HALF_PX * 2.0,
                    HANDLE_HALF_PX * 2.0,
                )
                painter.drawRect(h_rect)

    def _paint_interactive_previews(self, painter: QPainter) -> None:
        if not self._has_active_vector_preview():
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # 1. Ellipse preview
        if self._preview_ellipse is not None:
            cx, cy, rx, ry = self._preview_ellipse
            tl = self.canonical_to_view(cx - rx, cy - ry)
            erect = QRectF(tl.x(), tl.y(), 2.0 * rx * self._zoom, 2.0 * ry * self._zoom)
            fill = QColor(246, 250, 255, 165) if self._fog_mode_active else QColor(59, 130, 246, 32)
            painter.setBrush(fill)
            painter.setPen(QPen(QColor("#0f1115"), 2.4))
            painter.drawEllipse(erect)
            painter.setPen(
                QPen(
                    QColor("#38bdf8") if self._fog_mode_active else QColor("#60a5fa"),
                    1.6,
                    Qt.PenStyle.DashLine,
                )
            )
            painter.drawEllipse(erect)

        # 2. Polygon preview
        if self._poly_points:
            vpts = [self.canonical_to_view(x, y) for (x, y) in self._poly_points]
            poly = QPolygonF(vpts)
            if self._fog_mode_active and len(vpts) >= 3:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(246, 250, 255, 130))
                painter.drawPolygon(poly)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#0f1115"), 2.4))
            painter.drawPolyline(poly)
            painter.setPen(QPen(QColor("#38bdf8"), 1.6))
            painter.drawPolyline(poly)
            if self._has_hover:
                painter.setPen(QPen(QColor("#93c5fd"), 1.2, Qt.PenStyle.DashLine))
                painter.drawLine(vpts[-1], self._hover_view)
            painter.setPen(QPen(QColor("#0f1115"), 1.0))
            for idx, vp in enumerate(vpts):
                painter.setBrush(QColor("#fbbf24") if idx == 0 else QColor("#f8fafc"))
                painter.drawEllipse(vp, 3.5, 3.5)

        # 3. Bézier preview with tangent handles
        if self._bezier_nodes:
            path = QPainterPath()
            first_v = self.canonical_to_view(*self._bezier_nodes[0].anchor)
            path.moveTo(first_v)
            for i in range(1, len(self._bezier_nodes)):
                prev_n = self._bezier_nodes[i - 1]
                cur_n = self._bezier_nodes[i]
                c1 = self.canonical_to_view(*prev_n.out_handle)
                c2 = self.canonical_to_view(*cur_n.in_handle)
                p_end = self.canonical_to_view(*cur_n.anchor)
                path.cubicTo(c1, c2, p_end)

            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#0f1115"), 2.4))
            painter.drawPath(path)
            painter.setPen(QPen(QColor("#c084fc"), 1.6))
            painter.drawPath(path)

            if self._has_hover and self._drag_mode != _DragMode.DRAG_BEZIER_HANDLE:
                last_n = self._bezier_nodes[-1]
                preview_p = QPainterPath(self.canonical_to_view(*last_n.anchor))
                preview_p.cubicTo(
                    self.canonical_to_view(*last_n.out_handle),
                    self._hover_view,
                    self._hover_view,
                )
                painter.setPen(QPen(QColor(192, 132, 252, 150), 1.2, Qt.PenStyle.DashLine))
                painter.drawPath(preview_p)

            handle_pen = QPen(QColor("#a855f7"), 1.0)
            for idx, node in enumerate(self._bezier_nodes):
                av = self.canonical_to_view(*node.anchor)
                iv = self.canonical_to_view(*node.in_handle)
                ov = self.canonical_to_view(*node.out_handle)
                painter.setPen(handle_pen)
                painter.drawLine(iv, av)
                painter.drawLine(av, ov)
                painter.setBrush(QColor("#e9d5ff"))
                painter.drawEllipse(iv, 2.5, 2.5)
                painter.drawEllipse(ov, 2.5, 2.5)
                painter.setPen(QPen(QColor("#0f1115"), 1.0))
                painter.setBrush(QColor("#fbbf24") if idx == 0 else QColor("#f8fafc"))
                painter.drawRect(QRectF(av.x() - 3.0, av.y() - 3.0, 6.0, 6.0))

        # 4. Freehand lasso stroke preview
        if self._freehand_points:
            vpts = [self.canonical_to_view(x, y) for (x, y) in self._freehand_points]
            poly = QPolygonF(vpts)
            if self._fog_mode_active:
                painter.setBrush(QColor(246, 250, 255, 150))
                painter.setPen(QPen(QColor("#0f1115"), 2.4))
                painter.drawPolygon(poly)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor("#38bdf8"), 1.7))
                painter.drawPolygon(poly)
            else:
                painter.setBrush(QColor(52, 211, 153, 28))
                painter.setPen(QPen(QColor("#0f1115"), 2.4))
                painter.drawPolyline(poly)
                painter.setPen(QPen(QColor("#34d399"), 1.6))
                painter.drawPolyline(poly)

        # 5. Cut line preview across selected draft segment
        if self._cut_points:
            vpts = [self.canonical_to_view(x, y) for (x, y) in self._cut_points]
            poly = QPolygonF(vpts)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#0f1115"), 2.8))
            painter.drawPolyline(poly)
            painter.setPen(QPen(QColor("#f87171"), 1.8, Qt.PenStyle.DashLine))
            painter.drawPolyline(poly)

        # 6. Fog Mask interactive circle preview & Paint-like real-time cursor + tool icon
        if self._fog_circle_preview is not None:
            cx, cy, r = self._fog_circle_preview
            center = self.canonical_to_view(cx, cy)
            vr = r * self._zoom
            painter.setBrush(QColor(246, 250, 255, 165))
            painter.setPen(QPen(QColor(15, 23, 42, 220), 2.4))
            painter.drawEllipse(center, vr, vr)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#38bdf8"), 1.7, Qt.PenStyle.DashLine))
            painter.drawEllipse(center, vr, vr)

        if self._fog_mode_active and self._has_hover and not self._space_held:
            self._paint_fog_tool_cursor_overlay(painter)

        painter.restore()

    def _paint_fog_tool_cursor_overlay(self, painter: QPainter) -> None:
        """Render exact-scale live footprint (brush/eraser/cloud) + floating tool icon badge."""
        hv = self._hover_view
        tool = self._tool
        is_painting = self._drag_mode in {_DragMode.DRAW_FOG_BRUSH, _DragMode.DRAW_FOG_CLOUD}
        badge_offset = QPointF(14.0, 14.0)

        if tool in {ViewportTool.FOG_BRUSH, ViewportTool.FOG_ERASER}:
            vr = max(2.0, self._fog_brush_radius * self._zoom)
            is_erase = tool == ViewportTool.FOG_ERASER
            accent = QColor("#f87171") if is_erase else QColor("#38bdf8")
            # Active tint inside ring while actively brushing or erasing
            if is_painting:
                tint = QColor(248, 113, 113, 55) if is_erase else QColor(56, 189, 248, 45)
                painter.setBrush(tint)
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(15, 23, 42, 225), 2.6))
            painter.drawEllipse(hv, vr, vr)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(
                QPen(
                    accent,
                    1.8 if is_painting else 1.4,
                    Qt.PenStyle.SolidLine if is_painting else Qt.PenStyle.DashLine,
                )
            )
            painter.drawEllipse(hv, vr, vr)
            # Tuck tool icon cleanly outside bottom-right of ring
            off = min(56.0, max(12.0, vr * 0.72 + 4.0))
            badge_offset = QPointF(off, off)

        elif tool == ViewportTool.FOG_CLOUD:
            vr = max(4.0, self._fog_brush_radius * self._zoom)
            cloud_path = QPainterPath()
            for dx_f, dy_f, rs in CLOUD_LOBES:
                lx = hv.x() + dx_f * vr
                ly = hv.y() + dy_f * vr
                lr = max(2.0, rs * vr)
                cloud_path.addEllipse(QPointF(lx, ly), lr, lr)
            cloud_path = cloud_path.simplified()
            painter.setBrush(
                QColor(246, 250, 255, 110) if is_painting else QColor(246, 250, 255, 45)
            )
            painter.setPen(QPen(QColor(15, 23, 42, 220), 2.4))
            painter.drawPath(cloud_path)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#38bdf8"), 1.6, Qt.PenStyle.DashLine))
            painter.drawPath(cloud_path)
            off = min(64.0, max(14.0, vr * 0.85 + 6.0))
            badge_offset = QPointF(off, off * 0.65)

        if tool == ViewportTool.PAN:
            return

        # Floating crisp circular tool icon badge right beside cursor (Paint-style visual clarity)
        icon_name = tool.value
        accent_hex = "#f87171" if tool == ViewportTool.FOG_ERASER else "#38bdf8"
        pm = make_tool_pixmap(icon_name, size=18, accent_hex=accent_hex)
        bx = hv.x() + badge_offset.x()
        by = hv.y() + badge_offset.y()
        # Keep badge inside widget bounds near edges
        if bx + 26.0 > self.width():
            bx = hv.x() - badge_offset.x() - 24.0
        if by + 26.0 > self.height():
            by = hv.y() - badge_offset.y() - 24.0

        pill_rect = QRectF(bx, by, 24.0, 24.0)
        border_col = QColor(accent_hex) if is_painting else QColor("#475569")
        bg_col = QColor(15, 23, 42, 235) if is_painting else QColor(24, 27, 34, 215)
        painter.setPen(QPen(border_col, 1.5 if is_painting else 1.1))
        painter.setBrush(bg_col)
        painter.drawRoundedRect(pill_rect, 6.0, 6.0)
        painter.drawPixmap(int(round(bx + 3.0)), int(round(by + 3.0)), pm)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus()
        if not self.has_raster:
            super().mousePressEvent(event)
            return

        pos = event.position()
        btn = event.button()

        if btn == Qt.MouseButton.RightButton:
            if self._poly_points or self._bezier_nodes:
                self.cancel_active_drawing()
                event.accept()
                return
            if not self._fog_mode_active:
                px, py = self.pick_pixel(pos.x(), pos.y())
                hit = self._pick_topmost_segment(px, py)
                if hit is not None:
                    if hit.id != self._selected_id:
                        self._selected_id = hit.id
                        self.segment_selected.emit(hit.id)
                        self.update()
                    menu = QMenu(self)
                    del_act = menu.addAction(f"Delete segment '{hit.id}'…")
                    chosen = menu.exec(event.globalPosition().toPoint())
                    if chosen == del_act:
                        self.segment_delete_requested.emit(hit.id)
                    event.accept()
                    return

        is_pan_click = btn == Qt.MouseButton.LeftButton and (
            self._space_held or self._tool == ViewportTool.PAN
        )
        if btn == Qt.MouseButton.MiddleButton or is_pan_click:
            self._drag_mode = _DragMode.PAN
            self._drag_start_view = pos
            self._pan_origin = (self._pan_x, self._pan_y)
            self._sync_cursor()
            event.accept()
            return

        if btn != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return

        selected = self._get_selected_segment()
        if (
            self._tool in {ViewportTool.SELECT, ViewportTool.RECT}
            and selected is not None
            and selected.state == SegmentState.DRAFT
            and selected.kind == SegmentKind.RECT
        ):
            handle_mode = self._hit_test_handles(pos, selected.bbox)
            if handle_mode != _DragMode.NONE:
                self._drag_mode = handle_mode
                self._drag_start_view = pos
                self._active_orig_rect = selected.bbox
                self._preview_rect = selected.bbox
                event.accept()
                return

        if self._tool in {ViewportTool.FOG_BRUSH, ViewportTool.FOG_ERASER}:
            pt = self._clamped_canonical_point(pos)
            self._fog_stroke_points = [pt]
            self._drag_mode = _DragMode.DRAW_FOG_BRUSH
            is_erase = self._tool == ViewportTool.FOG_ERASER
            if self._live_fog_mask is not None:
                self._fog_stroke_before = self._live_fog_mask.copy()
                dirty = stamp_capsule_roi(
                    self._live_fog_mask, pt, pt, self._fog_brush_radius, erase=is_erase
                )
                self._fog_stroke_dirty = dirty
                if dirty is not None:
                    self._refresh_fog_overlay_roi(dirty)
                else:
                    self._update_cursor_overlay_region()
            else:
                self.update()
            event.accept()
            return

        if self._tool == ViewportTool.FOG_CLOUD:
            cx, cy = self._clamped_canonical_point(pos)
            if self._live_fog_mask is not None:
                self._drag_mode = _DragMode.DRAW_FOG_CLOUD
                self._fog_stroke_before = self._live_fog_mask.copy()
                self._fog_cloud_last_pt = (cx, cy)
                self._fog_cloud_count = 1
                dirty = stamp_cloud_roi(self._live_fog_mask, cx, cy, self._fog_brush_radius)
                self._fog_stroke_dirty = dirty
                if dirty is not None:
                    self._refresh_fog_overlay_roi(dirty)
                else:
                    self._update_cursor_overlay_region()
            else:
                self.fog_cloud_stamped.emit(cx, cy, self._fog_brush_radius)
            event.accept()
            return

        if self._tool == ViewportTool.FOG_CIRCLE:
            cx, cy = self._clamped_canonical_point(pos)
            self._drag_mode = _DragMode.DRAW_FOG_CIRCLE
            self._drag_start_view = pos
            self._fog_circle_preview = (cx, cy, 1.0)
            self.update()
            event.accept()
            return

        if self._tool == ViewportTool.RECT:
            self._drag_mode = _DragMode.DRAW_RECT
            self._drag_start_view = pos
            self._drag_cur_view = pos
            self._preview_rect = None
            event.accept()
            return

        if self._tool == ViewportTool.ELLIPSE:
            self._drag_mode = _DragMode.DRAW_ELLIPSE
            self._drag_start_view = pos
            self._drag_cur_view = pos
            self._preview_ellipse = None
            event.accept()
            return

        if self._tool == ViewportTool.POLYGON:
            if len(self._poly_points) >= 3:
                first_v = self.canonical_to_view(*self._poly_points[0])
                if math.hypot(pos.x() - first_v.x(), pos.y() - first_v.y()) <= CLOSE_VERTEX_HIT_PX:
                    self.commit_active_shape()
                    event.accept()
                    return
            pt = self._clamped_canonical_point(pos)
            self._poly_points.append(pt)
            self.update()
            event.accept()
            return

        if self._tool == ViewportTool.BEZIER:
            if len(self._bezier_nodes) >= 2:
                first_v = self.canonical_to_view(*self._bezier_nodes[0].anchor)
                if math.hypot(pos.x() - first_v.x(), pos.y() - first_v.y()) <= CLOSE_VERTEX_HIT_PX:
                    self.commit_active_shape()
                    event.accept()
                    return
            pt = self._clamped_canonical_point(pos)
            self._bezier_nodes.append(_BezierNode(anchor=pt, in_handle=pt, out_handle=pt))
            self._drag_mode = _DragMode.DRAG_BEZIER_HANDLE
            self._drag_start_view = pos
            self.update()
            event.accept()
            return

        if self._tool == ViewportTool.FREEHAND:
            pt = self._clamped_canonical_point(pos)
            self._freehand_points = [pt]
            self._drag_mode = _DragMode.DRAW_FREEHAND
            self.update()
            event.accept()
            return

        if self._tool == ViewportTool.CUT:
            pt = self._clamped_canonical_point(pos)
            self._cut_points = [pt]
            self._drag_mode = _DragMode.DRAW_CUT
            self.update()
            event.accept()
            return

        if self._tool == ViewportTool.SELECT:
            px, py = self.pick_pixel(pos.x(), pos.y())
            hit = self._pick_topmost_segment(px, py)
            if hit is not None:
                if hit.id != self._selected_id:
                    self._selected_id = hit.id
                    self.segment_selected.emit(hit.id)
                if hit.state == SegmentState.DRAFT and hit.kind == SegmentKind.RECT:
                    self._drag_mode = _DragMode.MOVE_DRAFT
                    self._drag_start_view = pos
                    self._active_orig_rect = hit.bbox
                    self._preview_rect = hit.bbox
                self.update()
            else:
                if self._selected_id is not None:
                    self._selected_id = None
                    self.segment_selected.emit("")
                    self.update()
            event.accept()
            return

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if not self.has_raster:
            super().mouseDoubleClickEvent(event)
            return
        if event.button() == Qt.MouseButton.LeftButton and self._tool in {
            ViewportTool.POLYGON,
            ViewportTool.BEZIER,
        }:
            self.commit_active_shape()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._hover_view = pos
        self._has_hover = True
        self._emit_cursor_sample(pos)

        if not self.has_raster:
            super().mouseMoveEvent(event)
            return

        if self._drag_mode == _DragMode.PAN:
            dx = pos.x() - self._drag_start_view.x()
            dy = pos.y() - self._drag_start_view.y()
            self._pan_x = self._pan_origin[0] + dx
            self._pan_y = self._pan_origin[1] + dy
            self.update()
            event.accept()
            return

        if self._drag_mode == _DragMode.DRAW_FOG_BRUSH and self._fog_stroke_points:
            pt = self._clamped_canonical_point(pos)
            lx, ly = self._fog_stroke_points[-1]
            if math.hypot(pt[0] - lx, pt[1] - ly) >= 0.5:
                self._fog_stroke_points.append(pt)
                if self._live_fog_mask is not None:
                    is_erase = self._tool == ViewportTool.FOG_ERASER
                    dirty = stamp_capsule_roi(
                        self._live_fog_mask,
                        (lx, ly),
                        pt,
                        self._fog_brush_radius,
                        erase=is_erase,
                    )
                    self._fog_stroke_dirty = self._union_rect(self._fog_stroke_dirty, dirty)
                    if dirty is not None:
                        self._refresh_fog_overlay_roi(dirty)
                    else:
                        self._update_cursor_overlay_region()
                else:
                    self.update()
            else:
                self._update_cursor_overlay_region()
            event.accept()
            return

        if self._drag_mode == _DragMode.DRAW_FOG_CLOUD and self._live_fog_mask is not None:
            cx, cy = self._clamped_canonical_point(pos)
            min_step = max(4.0, self._fog_brush_radius * 0.55)
            if self._fog_cloud_last_pt is None or (
                math.hypot(cx - self._fog_cloud_last_pt[0], cy - self._fog_cloud_last_pt[1])
                >= min_step
            ):
                self._fog_cloud_last_pt = (cx, cy)
                self._fog_cloud_count += 1
                dirty = stamp_cloud_roi(self._live_fog_mask, cx, cy, self._fog_brush_radius)
                self._fog_stroke_dirty = self._union_rect(self._fog_stroke_dirty, dirty)
                if dirty is not None:
                    self._refresh_fog_overlay_roi(dirty)
                else:
                    self._update_cursor_overlay_region()
            else:
                self._update_cursor_overlay_region()
            event.accept()
            return

        if self._drag_mode == _DragMode.DRAW_FOG_CIRCLE:
            cx0, cy0 = self._clamped_canonical_point(self._drag_start_view)
            cx1, cy1 = self._clamped_canonical_point(pos)
            r = max(1.0, math.hypot(cx1 - cx0, cy1 - cy0))
            self._fog_circle_preview = (cx0, cy0, round(r, 3))
            self.update()
            event.accept()
            return

        if self._drag_mode == _DragMode.DRAW_RECT:
            self._drag_cur_view = pos
            self._preview_rect = self.snap_drag_edges(
                self._drag_start_view.x(),
                self._drag_start_view.y(),
                pos.x(),
                pos.y(),
            )
            self.update()
            event.accept()
            return

        if self._drag_mode == _DragMode.DRAW_ELLIPSE:
            self._drag_cur_view = pos
            self._preview_ellipse = self._compute_ellipse_from_view_drag(
                self._drag_start_view.x(),
                self._drag_start_view.y(),
                pos.x(),
                pos.y(),
            )
            self.update()
            event.accept()
            return

        if self._drag_mode == _DragMode.DRAG_BEZIER_HANDLE and self._bezier_nodes:
            node = self._bezier_nodes[-1]
            hx, hy = self._clamped_canonical_point(pos)
            ax, ay = node.anchor
            node.out_handle = (hx, hy)
            node.in_handle = (round(2.0 * ax - hx, 3), round(2.0 * ay - hy, 3))
            self.update()
            event.accept()
            return

        if self._drag_mode == _DragMode.DRAW_FREEHAND and self._freehand_points:
            pt = self._clamped_canonical_point(pos)
            lx, ly = self._freehand_points[-1]
            if math.hypot(pt[0] - lx, pt[1] - ly) >= 0.75:
                self._freehand_points.append(pt)
                self.update()
            event.accept()
            return

        if self._drag_mode == _DragMode.DRAW_CUT and self._cut_points:
            pt = self._clamped_canonical_point(pos)
            lx, ly = self._cut_points[-1]
            if math.hypot(pt[0] - lx, pt[1] - ly) >= 0.75:
                self._cut_points.append(pt)
                self.update()
            event.accept()
            return

        if self._drag_mode == _DragMode.MOVE_DRAFT and self._active_orig_rect is not None:
            scx, scy = self.view_to_canonical(
                self._drag_start_view.x(), self._drag_start_view.y()
            )
            ccx, ccy = self.view_to_canonical(pos.x(), pos.y())
            dx_px = int(round(ccx - scx))
            dy_px = int(round(ccy - scy))
            orig = self._active_orig_rect
            nx = max(0, min(self._canvas_w - orig.w, orig.x + dx_px))
            ny = max(0, min(self._canvas_h - orig.h, orig.y + dy_px))
            self._preview_rect = RectI(nx, ny, orig.w, orig.h)
            self.update()
            event.accept()
            return

        if (
            self._drag_mode
            in {
                _DragMode.RESIZE_NW,
                _DragMode.RESIZE_NE,
                _DragMode.RESIZE_SW,
                _DragMode.RESIZE_SE,
            }
            and self._active_orig_rect is not None
        ):
            self._preview_rect = self._compute_resized_rect(
                self._drag_mode, self._active_orig_rect, pos
            )
            self.update()
            event.accept()
            return

        if self._poly_points or self._bezier_nodes:
            self.update()
        elif self._fog_mode_active:
            self._update_cursor_overlay_region()

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if not self.has_raster or self._drag_mode == _DragMode.NONE:
            super().mouseReleaseEvent(event)
            return

        pos = event.position()
        mode = self._drag_mode
        self._drag_mode = _DragMode.NONE

        if mode == _DragMode.DRAW_FOG_BRUSH:
            pts = list(self._fog_stroke_points)
            self._fog_stroke_points.clear()
            prev_m = self._fog_stroke_before
            dirty = self._fog_stroke_dirty
            self._fog_stroke_before = None
            self._fog_stroke_dirty = None
            is_erase = self._tool == ViewportTool.FOG_ERASER
            if prev_m is not None and self._live_fog_mask is not None:
                self._update_cursor_overlay_region()
                self.fog_live_stroke_finished.emit(
                    prev_m,
                    self._live_fog_mask.copy(),
                    "Erase fog mask" if is_erase else "Paint fog mask",
                    {
                        "op": "erase_brush" if is_erase else "brush",
                        "radius_px": float(self._fog_brush_radius),
                        "point_count": len(pts),
                    },
                    dirty,
                )
            elif pts:
                self.update()
                self.fog_brush_stroke.emit(pts, self._fog_brush_radius, is_erase)

        elif mode == _DragMode.DRAW_FOG_CLOUD:
            prev_m = self._fog_stroke_before
            dirty = self._fog_stroke_dirty
            stamps = self._fog_cloud_count
            self._fog_stroke_before = None
            self._fog_stroke_dirty = None
            self._fog_cloud_last_pt = None
            self._fog_cloud_count = 0
            self._update_cursor_overlay_region()
            if prev_m is not None and self._live_fog_mask is not None:
                self.fog_live_stroke_finished.emit(
                    prev_m,
                    self._live_fog_mask.copy(),
                    "Stamp fog cloud",
                    {
                        "op": "cloud",
                        "radius_px": float(self._fog_brush_radius),
                        "count": stamps,
                    },
                    dirty,
                )

        elif mode == _DragMode.DRAW_FOG_CIRCLE:
            prev = self._fog_circle_preview
            self._fog_circle_preview = None
            self.update()
            if prev is not None and prev[2] >= 1.0:
                self.fog_circle_drawn.emit(prev[0], prev[1], prev[2])

        elif mode == _DragMode.DRAW_RECT:
            final_rect = self.snap_drag_edges(
                self._drag_start_view.x(),
                self._drag_start_view.y(),
                pos.x(),
                pos.y(),
            )
            self._preview_rect = None
            self.update()
            if final_rect is not None:
                self.rect_drawn.emit(final_rect)

        elif mode == _DragMode.DRAW_ELLIPSE:
            ellipse = self._compute_ellipse_from_view_drag(
                self._drag_start_view.x(),
                self._drag_start_view.y(),
                pos.x(),
                pos.y(),
            )
            self._preview_ellipse = None
            self.update()
            if ellipse is not None:
                cx, cy, rx, ry = ellipse
                self.shape_drawn.emit(
                    SegmentKind.ELLIPSE,
                    {"type": "ellipse", "cx": cx, "cy": cy, "rx": rx, "ry": ry},
                )

        elif mode == _DragMode.DRAG_BEZIER_HANDLE:
            self.update()

        elif mode == _DragMode.DRAW_FREEHAND:
            pt = self._clamped_canonical_point(pos)
            if not self._freehand_points or self._freehand_points[-1] != pt:
                self._freehand_points.append(pt)
            pts = list(self._freehand_points)
            self._freehand_points.clear()
            self.update()
            if len(pts) >= 3:
                self.shape_drawn.emit(
                    SegmentKind.FREEHAND,
                    {"type": "freehand", "points": [[x, y] for (x, y) in pts]},
                )

        elif mode == _DragMode.DRAW_CUT:
            pt = self._clamped_canonical_point(pos)
            if not self._cut_points or self._cut_points[-1] != pt:
                self._cut_points.append(pt)
            pts = list(self._cut_points)
            self._cut_points.clear()
            self.update()
            if len(pts) >= 2 and self._selected_id:
                self.cut_drawn.emit(self._selected_id, pts)

        elif mode in {
            _DragMode.MOVE_DRAFT,
            _DragMode.RESIZE_NW,
            _DragMode.RESIZE_NE,
            _DragMode.RESIZE_SW,
            _DragMode.RESIZE_SE,
        }:
            committed = self._preview_rect
            orig = self._active_orig_rect
            self._preview_rect = None
            self._active_orig_rect = None
            self.update()
            if (
                committed is not None
                and self._selected_id is not None
                and committed != orig
            ):
                self.rect_modified.emit(self._selected_id, committed)

        self._sync_cursor()
        event.accept()

    def commit_active_shape(self) -> bool:
        """Close and emit an in-progress Polygon or Bézier contour."""
        if self._tool == ViewportTool.POLYGON and len(self._poly_points) >= 3:
            pts = [[x, y] for (x, y) in self._poly_points]
            self._poly_points.clear()
            self.update()
            self.shape_drawn.emit(
                SegmentKind.POLYGON,
                {"type": "polygon", "points": pts},
            )
            return True

        if self._tool == ViewportTool.BEZIER and len(self._bezier_nodes) >= 2:
            commands = self._build_closed_bezier_commands(self._bezier_nodes)
            self._bezier_nodes.clear()
            self._drag_mode = _DragMode.NONE
            self.update()
            self.shape_drawn.emit(
                SegmentKind.BEZIER,
                {"type": "bezier", "commands": commands},
            )
            return True

        return False

    @staticmethod
    def _build_closed_bezier_commands(nodes: list[_BezierNode]) -> list[list[Any]]:
        commands: list[list[Any]] = [["M", nodes[0].anchor[0], nodes[0].anchor[1]]]
        n = len(nodes)
        for i in range(n):
            cur_n = nodes[i]
            nxt_n = nodes[(i + 1) % n]
            commands.append(
                [
                    "C",
                    cur_n.out_handle[0],
                    cur_n.out_handle[1],
                    nxt_n.in_handle[0],
                    nxt_n.in_handle[1],
                    nxt_n.anchor[0],
                    nxt_n.anchor[1],
                ]
            )
        commands.append(["Z"])
        return commands

    def leaveEvent(self, event: QEvent) -> None:
        self._has_hover = False
        self.cursor_info.emit(-1, -1, None)
        if self._poly_points or self._bezier_nodes:
            self.update()
        elif self._fog_mode_active:
            self._update_cursor_overlay_region()
        super().leaveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self.has_raster:
            super().wheelEvent(event)
            return
        mods = event.modifiers()
        delta = event.angleDelta().y()
        if mods & Qt.KeyboardModifier.ControlModifier:
            if delta != 0:
                steps = delta / 120.0
                factor = math.pow(1.25, steps)
                self.set_zoom(self._zoom * factor, anchor_view_pos=event.position())
            event.accept()
            return

        dx = event.angleDelta().x()
        dy = event.angleDelta().y()
        self._pan_x += dx * 0.5
        self._pan_y += dy * 0.5
        self.update()
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            self._sync_cursor()
            event.accept()
            return

        if key in {Qt.Key.Key_Return, Qt.Key.Key_Enter}:
            if self.commit_active_shape():
                event.accept()
                return

        if key == Qt.Key.Key_Escape:
            if self._has_active_vector_preview() or self._drag_mode != _DragMode.NONE:
                self.cancel_active_drawing()
                event.accept()
                return

        if key == Qt.Key.Key_0:
            self.zoom_to_fit()
            event.accept()
            return
        if key == Qt.Key.Key_1:
            self.zoom_to_actual()
            event.accept()
            return

        if self._fog_mode_active and key in {Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight}:
            self.fog_brush_radius_step.emit(-1 if key == Qt.Key.Key_BracketLeft else 1)
            event.accept()
            return

        tool_key_map = {
            Qt.Key.Key_V: ViewportTool.SELECT,
            Qt.Key.Key_M: ViewportTool.RECT,
            Qt.Key.Key_E: ViewportTool.ELLIPSE,
            Qt.Key.Key_P: ViewportTool.POLYGON,
            Qt.Key.Key_B: ViewportTool.BEZIER,
            Qt.Key.Key_L: ViewportTool.FREEHAND,
            Qt.Key.Key_C: ViewportTool.CUT,
            Qt.Key.Key_G: ViewportTool.FOG_BRUSH,
            Qt.Key.Key_X: ViewportTool.FOG_ERASER,
        }
        if key in tool_key_map and not (
            event.modifiers()
            & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)
        ):
            target_tool = tool_key_map[key]
            if self._fog_mode_active and target_tool in {
                ViewportTool.SELECT,
                ViewportTool.BEZIER,
                ViewportTool.CUT,
            }:
                super().keyPressEvent(event)
                return
            if not self._fog_mode_active and target_tool in {
                ViewportTool.FOG_BRUSH,
                ViewportTool.FOG_ERASER,
            }:
                super().keyPressEvent(event)
                return
            self.set_tool(target_tool)
            event.accept()
            return

        if key in {Qt.Key.Key_Delete, Qt.Key.Key_Backspace} and not self._fog_mode_active:
            if self._selected_id is not None:
                self.segment_delete_requested.emit(self._selected_id)
                event.accept()
                return

        if key in {
            Qt.Key.Key_Left,
            Qt.Key.Key_Right,
            Qt.Key.Key_Up,
            Qt.Key.Key_Down,
        }:
            selected = self._get_selected_segment()
            if selected is not None and selected.state == SegmentState.DRAFT:
                step = 10 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 1
                dx = -step if key == Qt.Key.Key_Left else (step if key == Qt.Key.Key_Right else 0)
                dy = -step if key == Qt.Key.Key_Up else (step if key == Qt.Key.Key_Down else 0)
                r = selected.bbox
                nx = max(0, min(self._canvas_w - r.w, r.x + dx))
                ny = max(0, min(self._canvas_h - r.h, r.y + dy))
                new_rect = RectI(nx, ny, r.w, r.h)
                if new_rect != r:
                    self.rect_modified.emit(selected.id, new_rect)
                event.accept()
                return

        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            self._sync_cursor()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        path = self._extract_drop_path(event)
        if path is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        path = self._extract_drop_path(event)
        if path is None:
            event.ignore()
            return
        event.acceptProposedAction()
        if self.has_raster and path.lower().endswith(".png"):
            pos = event.position()
            px, py = self.pick_pixel(pos.x(), pos.y())
            hit = self._pick_topmost_segment_bbox(px, py)
            if hit is not None:
                if hit.id != self._selected_id:
                    self._selected_id = hit.id
                    self.segment_selected.emit(hit.id)
                    self.update()
                self.file_dropped_on_segment.emit(hit.id, path)
                return
        self.file_dropped.emit(path)

    @staticmethod
    def _extract_drop_path(event: QDragEnterEvent | QDropEvent) -> str | None:
        mime = event.mimeData()
        if not mime.hasUrls():
            return None
        for url in mime.urls():
            if url.isLocalFile():
                local = url.toLocalFile()
                _, ext = os.path.splitext(local.lower())
                if ext in SUPPORTED_DROP_EXTS:
                    return local
        return None

    def _emit_cursor_sample(self, pos: QPointF) -> None:
        if not self.has_raster:
            self.cursor_info.emit(-1, -1, None)
            return
        px, py = self.pick_pixel(pos.x(), pos.y())
        if 0 <= px < self._canvas_w and 0 <= py < self._canvas_h:
            rgba_arr = self._level_arrays[0][py, px]
            rgba = (
                int(rgba_arr[0]),
                int(rgba_arr[1]),
                int(rgba_arr[2]),
                int(rgba_arr[3]),
            )
            self.cursor_info.emit(px, py, rgba)
        else:
            self.cursor_info.emit(px, py, None)

    def _get_selected_segment(self) -> SegmentRecord | None:
        if self._selected_id is None:
            return None
        for seg in self._segments:
            if seg.id == self._selected_id:
                return seg
        return None

    def _pick_topmost_segment_bbox(self, px: int, py: int) -> SegmentRecord | None:
        hits = [s for s in self._segments if s.bbox.contains_point(px, py)]
        if not hits:
            return None
        hits.sort(key=lambda s: (s.z, s.id))
        return hits[-1]

    def _pick_topmost_segment(self, px: int, py: int) -> SegmentRecord | None:
        candidates = [s for s in self._segments if s.bbox.contains_point(px, py)]
        if not candidates:
            return None
        candidates.sort(key=lambda s: (s.z, s.id), reverse=True)
        for seg in candidates:
            mask = self._masks.get(seg.id)
            if mask is not None and mask.shape == (seg.bbox.h, seg.bbox.w):
                ly = py - seg.bbox.y
                lx = px - seg.bbox.x
                if mask[ly, lx] == 0:
                    continue
            return seg
        return candidates[0]

    def _recompute_overlaps(self) -> None:
        self._overlap_rects.clear()
        n = len(self._segments)
        if n < 2:
            return
        for i in range(n):
            sa = self._segments[i]
            ra = sa.bbox
            for j in range(i + 1, n):
                sb = self._segments[j]
                rb = sb.bbox
                ix0 = max(ra.x, rb.x)
                iy0 = max(ra.y, rb.y)
                ix1 = min(ra.x2, rb.x2)
                iy1 = min(ra.y2, rb.y2)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                ma = self._masks.get(sa.id)
                mb = self._masks.get(sb.id)
                if (
                    ma is not None
                    and mb is not None
                    and ma.shape == (ra.h, ra.w)
                    and mb.shape == (rb.h, rb.w)
                ):
                    sub_a = ma[iy0 - ra.y : iy1 - ra.y, ix0 - ra.x : ix1 - ra.x] > 0
                    sub_b = mb[iy0 - rb.y : iy1 - rb.y, ix0 - rb.x : ix1 - rb.x] > 0
                    ov = sub_a & sub_b
                    if not np.any(ov):
                        continue
                    ys, xs = np.nonzero(ov)
                    ox0 = ix0 + int(xs.min())
                    ox1 = ix0 + int(xs.max()) + 1
                    oy0 = iy0 + int(ys.min())
                    oy1 = iy0 + int(ys.max()) + 1
                    self._overlap_rects.append(RectI(ox0, oy0, ox1 - ox0, oy1 - oy0))
                else:
                    self._overlap_rects.append(RectI(ix0, iy0, ix1 - ix0, iy1 - iy0))

    def _hit_test_handles(self, pos: QPointF, rect: RectI) -> _DragMode:
        rv = self.canonical_rect_to_view(rect)
        candidates = [
            (_DragMode.RESIZE_NW, rv.topLeft()),
            (_DragMode.RESIZE_NE, rv.topRight()),
            (_DragMode.RESIZE_SW, rv.bottomLeft()),
            (_DragMode.RESIZE_SE, rv.bottomRight()),
        ]
        for mode, corner in candidates:
            if (
                abs(pos.x() - corner.x()) <= HANDLE_HIT_PX
                and abs(pos.y() - corner.y()) <= HANDLE_HIT_PX
            ):
                return mode
        return _DragMode.NONE

    def _compute_resized_rect(
        self,
        mode: _DragMode,
        orig: RectI,
        pos: QPointF,
    ) -> RectI:
        cx, cy = self.view_to_canonical(pos.x(), pos.y())
        sx = max(0, min(self._canvas_w, int(round(cx))))
        sy = max(0, min(self._canvas_h, int(round(cy))))
        if mode == _DragMode.RESIZE_NW:
            ax, ay = orig.x2, orig.y2
        elif mode == _DragMode.RESIZE_NE:
            ax, ay = orig.x, orig.y2
        elif mode == _DragMode.RESIZE_SW:
            ax, ay = orig.x2, orig.y
        else:
            ax, ay = orig.x, orig.y

        x0, x1 = (sx, ax) if sx <= ax else (ax, sx)
        y0, y1 = (sy, ay) if sy <= ay else (ay, sy)
        if x1 == x0:
            if x1 < self._canvas_w:
                x1 += 1
            else:
                x0 = max(0, x0 - 1)
        if y1 == y0:
            if y1 < self._canvas_h:
                y1 += 1
            else:
                y0 = max(0, y0 - 1)
        return RectI(x0, y0, x1 - x0, y1 - y0)

    def _tick_marching_ants(self) -> None:
        self._ants_offset = (self._ants_offset + 1.5) % 9.0
        selected = self._get_selected_segment()
        if selected is not None:
            rv = self.canonical_rect_to_view(selected.bbox)
            pad = 8
            self.update(
                QRect(
                    int(math.floor(rv.left())) - pad,
                    int(math.floor(rv.top())) - pad,
                    int(math.ceil(rv.width())) + 2 * pad,
                    int(math.ceil(rv.height())) + 2 * pad,
                )
            )

    def _sync_cursor(self) -> None:
        if self._drag_mode == _DragMode.PAN:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self._space_held or self._tool == ViewportTool.PAN:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif self._fog_mode_active:
            self.setCursor(make_precision_crosshair_cursor())
        elif self._tool in {
            ViewportTool.RECT,
            ViewportTool.ELLIPSE,
            ViewportTool.POLYGON,
            ViewportTool.BEZIER,
            ViewportTool.FREEHAND,
            ViewportTool.CUT,
        }:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
