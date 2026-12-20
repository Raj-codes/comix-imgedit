"""Pixel-accurate RGBA8 canvas viewport with halving box-filter mip pyramid."""

from __future__ import annotations

import math
import os
from enum import StrEnum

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
    QPaintEvent,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from comix_imgedit.contracts import RectI, SegmentRecord, SegmentState

MIN_ZOOM = 0.02
MAX_ZOOM = 64.0
MAX_MIP_LEVELS = 8
HANDLE_HALF_PX = 4.0
HANDLE_HIT_PX = 7.0
SUPPORTED_DROP_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


class ViewportTool(StrEnum):
    SELECT = "select"
    RECT = "rect"
    PAN = "pan"


class _DragMode(StrEnum):
    NONE = "none"
    PAN = "pan"
    DRAW_RECT = "draw_rect"
    MOVE_DRAFT = "move_draft"
    RESIZE_NW = "resize_nw"
    RESIZE_NE = "resize_ne"
    RESIZE_SW = "resize_sw"
    RESIZE_SE = "resize_se"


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


class ViewportWidget(QWidget):
    """High-speed canonical RGBA8 viewport with exact integer snapping and dirty-rect updates."""

    cursor_info = Signal(int, int, object)
    zoom_changed = Signal(float)
    rect_drawn = Signal(object)
    rect_modified = Signal(str, object)
    segment_selected = Signal(str)
    file_dropped = Signal(str)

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
        self._pan_origin: tuple[float, float] = (0.0, 0.0)
        self._active_orig_rect: RectI | None = None
        self._preview_rect: RectI | None = None

        self._segments: list[SegmentRecord] = []
        self._selected_id: str | None = None

        self._checker_brush: QBrush = _make_checker_brush(10)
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

    def set_tool(self, tool: ViewportTool | str) -> None:
        self._tool = ViewportTool(tool)
        self._sync_cursor()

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
        self._preview_rect = None
        self._drag_mode = _DragMode.NONE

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
    ) -> None:
        self._segments = list(segments)
        self._selected_id = selected_id or None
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

    def snap_drag_edges(
        self,
        vx0: float,
        vy0: float,
        vx1: float,
        vy1: float,
    ) -> RectI | None:
        """Snap view drag endpoints via nearest-integer round clamped to [0, W] / [0, H]."""
        if self._canvas_w <= 0 or self._canvas_h <= 0:
            return None
        cx0, cy0 = self.view_to_canonical(vx0, vy0)
        cx1, cy1 = self.view_to_canonical(vx1, vy1)
        ix0 = max(0, min(self._canvas_w, int(round(cx0))))
        iy0 = max(0, min(self._canvas_h, int(round(cy0))))
        ix1 = max(0, min(self._canvas_w, int(round(cx1))))
        iy1 = max(0, min(self._canvas_h, int(round(cy1))))
        x_lo, x_hi = (ix0, ix1) if ix0 <= ix1 else (ix1, ix0)
        y_lo, y_hi = (iy0, iy1) if iy0 <= iy1 else (iy1, iy0)
        w = x_hi - x_lo
        h = y_hi - y_lo
        if w <= 0 or h <= 0:
            return None
        return RectI(x_lo, y_lo, w, h)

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
                painter.restore()

            if self._zoom >= 8.0:
                self._paint_pixel_grid(painter, visible_dest, cx_min, cy_min, cx_max, cy_max)

        painter.setPen(QPen(QColor(80, 86, 98, 180), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(canvas_dest)

        self._paint_segments(painter)
        painter.end()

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
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        for seg in self._segments:
            if seg.id == self._selected_id:
                continue
            r_view = self.canonical_rect_to_view(seg.bbox)
            color = (
                QColor(96, 165, 250, 150)
                if seg.state == SegmentState.DRAFT
                else QColor(52, 211, 153, 150)
            )
            painter.setPen(QPen(color, 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(r_view)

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
            self._paint_high_contrast_box(
                painter,
                self.canonical_rect_to_view(active_rect),
                is_draft=(selected.state == SegmentState.DRAFT),
            )

        if self._drag_mode == _DragMode.DRAW_RECT and self._preview_rect is not None:
            self._paint_high_contrast_box(
                painter,
                self.canonical_rect_to_view(self._preview_rect),
                is_draft=True,
            )

        painter.restore()

    def _paint_high_contrast_box(
        self,
        painter: QPainter,
        r_view: QRectF,
        *,
        is_draft: bool,
    ) -> None:
        painter.setBrush(QColor(59, 130, 246, 24) if is_draft else QColor(16, 185, 129, 20))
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

        if is_draft:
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

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus()
        if not self.has_raster:
            super().mousePressEvent(event)
            return

        pos = event.position()
        btn = event.button()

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
        if selected is not None and selected.state == SegmentState.DRAFT:
            handle_mode = self._hit_test_handles(pos, selected.bbox)
            if handle_mode != _DragMode.NONE:
                self._drag_mode = handle_mode
                self._drag_start_view = pos
                self._active_orig_rect = selected.bbox
                self._preview_rect = selected.bbox
                event.accept()
                return

        if self._tool == ViewportTool.RECT:
            self._drag_mode = _DragMode.DRAW_RECT
            self._drag_start_view = pos
            self._drag_cur_view = pos
            self._preview_rect = None
            event.accept()
            return

        if self._tool == ViewportTool.SELECT:
            px, py = self.pick_pixel(pos.x(), pos.y())
            hit = self._pick_topmost_segment(px, py)
            if hit is not None:
                if hit.id != self._selected_id:
                    self._selected_id = hit.id
                    self.segment_selected.emit(hit.id)
                if hit.state == SegmentState.DRAFT:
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

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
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

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if not self.has_raster or self._drag_mode == _DragMode.NONE:
            super().mouseReleaseEvent(event)
            return

        pos = event.position()
        mode = self._drag_mode
        self._drag_mode = _DragMode.NONE

        if mode == _DragMode.DRAW_RECT:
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

    def leaveEvent(self, event: QEvent) -> None:
        self.cursor_info.emit(-1, -1, None)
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

        if key == Qt.Key.Key_0:
            self.zoom_to_fit()
            event.accept()
            return
        if key == Qt.Key.Key_1:
            self.zoom_to_actual()
            event.accept()
            return
        if key == Qt.Key.Key_V:
            self.set_tool(ViewportTool.SELECT)
            event.accept()
            return
        if key == Qt.Key.Key_M:
            self.set_tool(ViewportTool.RECT)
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
        if path is not None:
            event.acceptProposedAction()
            self.file_dropped.emit(path)
        else:
            event.ignore()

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

    def _pick_topmost_segment(self, px: int, py: int) -> SegmentRecord | None:
        hits = [s for s in self._segments if s.bbox.contains_point(px, py)]
        if not hits:
            return None
        hits.sort(key=lambda s: (s.z, s.id))
        return hits[-1]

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
        elif self._tool == ViewportTool.RECT:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
