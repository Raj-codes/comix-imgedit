"""Modal Replace Review dialog displaying replacement in canvas context (A/B, Swipe, Diff)."""

from __future__ import annotations

import math
from enum import StrEnum

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from comix_imgedit.contracts import RectI, ReplacePreviewStats, SegmentRecord


class ReviewMode(StrEnum):
    AB = "ab"
    SWIPE = "swipe"
    DIFF = "diff"


def _wrap_rgba(arr: np.ndarray) -> QImage:
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, int(arr.strides[0]), QImage.Format.Format_RGBA8888)


def _make_checker_brush(tile: int = 10) -> QBrush:
    pm = QPixmap(tile * 2, tile * 2)
    pm.fill(QColor("#1d1f24"))
    p = QPainter(pm)
    c = QColor("#272a31")
    p.fillRect(0, 0, tile, tile, c)
    p.fillRect(tile, tile, tile, tile, c)
    p.end()
    return QBrush(pm)


class _ContextPreviewWidget(QWidget):
    """Pannable/zoomable context canvas rendering A/B, Swipe, and Diff heatmap views."""

    def __init__(
        self,
        *,
        canvas_raster: np.ndarray,
        export_rect: RectI,
        before_region: np.ndarray,
        after_region: np.ndarray,
        diff_heatmap: np.ndarray | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setMinimumSize(540, 380)
        self.setMouseTracking(True)

        self._canvas_arr = np.ascontiguousarray(canvas_raster, dtype=np.uint8)
        self._canvas_img = _wrap_rgba(self._canvas_arr)
        self._canvas_h, self._canvas_w = self._canvas_arr.shape[:2]

        self._export_rect = export_rect
        self._before_arr = np.ascontiguousarray(before_region, dtype=np.uint8)
        self._before_img = _wrap_rgba(self._before_arr)

        self._after_arr = np.ascontiguousarray(after_region, dtype=np.uint8)
        self._after_img = _wrap_rgba(self._after_arr)

        if diff_heatmap is not None:
            self._diff_arr: np.ndarray | None = np.ascontiguousarray(
                diff_heatmap, dtype=np.uint8
            )
            self._diff_img: QImage | None = _wrap_rgba(self._diff_arr)
        else:
            self._diff_arr = None
            self._diff_img = None

        self._mode: ReviewMode = ReviewMode.AB
        self._ab_show_after: bool = True
        self._swipe_ratio: float = 0.5

        self._zoom: float = 1.0
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._initial_frame_pending: bool = True

        self._panning: bool = False
        self._dragging_swipe: bool = False
        self._drag_start = QPointF()
        self._pan_origin = (0.0, 0.0)
        self._checker = _make_checker_brush(10)

    @property
    def mode(self) -> ReviewMode:
        return self._mode

    @property
    def ab_showing_replacement(self) -> bool:
        return self._ab_show_after

    @property
    def swipe_ratio(self) -> float:
        return self._swipe_ratio

    def set_mode(self, mode: ReviewMode) -> None:
        self._mode = mode
        self.update()

    def set_ab_showing_replacement(self, show_replacement: bool) -> None:
        self._ab_show_after = bool(show_replacement)
        self.update()

    def set_swipe_ratio(self, ratio: float) -> None:
        self._swipe_ratio = max(0.0, min(1.0, float(ratio)))
        self.update()

    def frame_segment(self) -> None:
        """Zoom and center so the edited segment is clear within generous surrounding context."""
        if self._canvas_w <= 0 or self._canvas_h <= 0:
            return
        r = self._export_rect
        ctx_w = min(float(self._canvas_w), max(float(r.w) * 3.5, 280.0))
        ctx_h = min(float(self._canvas_h), max(float(r.h) * 3.5, 220.0))
        avail_w = max(64.0, float(self.width() - 32))
        avail_h = max(64.0, float(self.height() - 32))
        z = min(avail_w / ctx_w, avail_h / ctx_h)
        z = max(0.05, min(24.0, z))
        self._zoom = z
        cx = r.x + r.w * 0.5
        cy = r.y + r.h * 0.5
        self._pan_x = float(math.floor(self.width() * 0.5 - cx * z))
        self._pan_y = float(math.floor(self.height() * 0.5 - cy * z))
        self._initial_frame_pending = False
        self.update()

    def fit_canvas(self) -> None:
        if self._canvas_w <= 0 or self._canvas_h <= 0:
            return
        avail_w = max(64.0, float(self.width() - 28))
        avail_h = max(64.0, float(self.height() - 28))
        z = min(avail_w / self._canvas_w, avail_h / self._canvas_h)
        z = max(0.05, min(24.0, z))
        self._zoom = z
        self._pan_x = float(math.floor((self.width() - self._canvas_w * z) * 0.5))
        self._pan_y = float(math.floor((self.height() - self._canvas_h * z) * 0.5))
        self._initial_frame_pending = False
        self.update()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._initial_frame_pending and self.width() > 64 and self.height() > 64:
            self.frame_segment()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._initial_frame_pending and self.width() > 64 and self.height() > 64:
            self.frame_segment()

        painter = QPainter(self)
        painter.fillRect(event.rect(), QColor("#141619"))

        canvas_dest = QRectF(
            self._pan_x,
            self._pan_y,
            self._canvas_w * self._zoom,
            self._canvas_h * self._zoom,
        )
        r = self._export_rect
        piece_dest = QRectF(
            self._pan_x + r.x * self._zoom,
            self._pan_y + r.y * self._zoom,
            r.w * self._zoom,
            r.h * self._zoom,
        )

        painter.fillRect(canvas_dest, self._checker)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 1.0)

        painter.drawImage(
            canvas_dest,
            self._canvas_img,
            QRectF(0, 0, self._canvas_w, self._canvas_h),
        )
        painter.drawImage(piece_dest, self._before_img, QRectF(0, 0, r.w, r.h))

        if self._mode == ReviewMode.AB:
            if self._ab_show_after:
                painter.drawImage(piece_dest, self._after_img, QRectF(0, 0, r.w, r.h))
        elif self._mode == ReviewMode.SWIPE:
            split_x = piece_dest.left() + piece_dest.width() * self._swipe_ratio
            painter.save()
            right_clip = QRectF(
                split_x,
                piece_dest.top(),
                max(0.0, piece_dest.right() - split_x),
                piece_dest.height(),
            )
            painter.setClipRect(right_clip)
            painter.drawImage(piece_dest, self._after_img, QRectF(0, 0, r.w, r.h))
            painter.restore()

            painter.save()
            painter.setPen(QPen(QColor("#0f172a"), 3.0))
            painter.drawLine(
                QPointF(split_x, piece_dest.top() - 6.0),
                QPointF(split_x, piece_dest.bottom() + 6.0),
            )
            painter.setPen(QPen(QColor("#f8fafc"), 1.5))
            painter.drawLine(
                QPointF(split_x, piece_dest.top() - 6.0),
                QPointF(split_x, piece_dest.bottom() + 6.0),
            )
            painter.restore()
        elif self._mode == ReviewMode.DIFF:
            painter.drawImage(piece_dest, self._after_img, QRectF(0, 0, r.w, r.h))
            if self._diff_img is not None:
                painter.drawImage(piece_dest, self._diff_img, QRectF(0, 0, r.w, r.h))

        painter.setPen(QPen(QColor(15, 23, 42, 220), 2.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(piece_dest)
        dash = QPen(QColor("#60a5fa"), 1.5, Qt.PenStyle.DashLine)
        painter.setPen(dash)
        painter.drawRect(piece_dest)

        self._paint_corner_badge(painter)
        painter.end()

    def _paint_corner_badge(self, painter: QPainter) -> None:
        if self._mode == ReviewMode.AB:
            label = (
                "B · Replacement (in context)"
                if self._ab_show_after
                else "A · Original (in context)"
            )
        elif self._mode == ReviewMode.SWIPE:
            pct = int(round(self._swipe_ratio * 100))
            label = f"Swipe · Left: Original (A) | Right: Replacement (B) ({pct}%)"
        else:
            label = "Diff Heatmap · Red: inside mask | Yellow: outside mask (ignored)"

        painter.save()
        rect = QRectF(10.0, 10.0, min(float(self.width() - 20), 400.0), 26.0)
        painter.setPen(QPen(QColor("#323640"), 1.0))
        painter.setBrush(QColor(22, 24, 29, 220))
        painter.drawRoundedRect(rect, 5.0, 5.0)
        painter.setPen(QColor("#e5e7eb"))
        painter.drawText(
            rect.adjusted(10.0, 0.0, -10.0, 0.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            label,
        )
        painter.restore()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton and self._mode == ReviewMode.SWIPE:
            r = self._export_rect
            piece_left = self._pan_x + r.x * self._zoom
            piece_w = max(1.0, r.w * self._zoom)
            split_x = piece_left + piece_w * self._swipe_ratio
            if abs(pos.x() - split_x) <= 12.0:
                self._dragging_swipe = True
                event.accept()
                return

        if event.button() in {Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton}:
            self._panning = True
            self._drag_start = pos
            self._pan_origin = (self._pan_x, self._pan_y)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._dragging_swipe:
            r = self._export_rect
            piece_left = self._pan_x + r.x * self._zoom
            piece_w = max(1.0, r.w * self._zoom)
            self.set_swipe_ratio((pos.x() - piece_left) / piece_w)
            event.accept()
            return
        if self._panning:
            self._pan_x = self._pan_origin[0] + (pos.x() - self._drag_start.x())
            self._pan_y = self._pan_origin[1] + (pos.y() - self._drag_start.y())
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging_swipe = False
        self._panning = False
        self.setCursor(Qt.CursorShape.ArrowCursor)
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            pos = event.position()
            cx = (pos.x() - self._pan_x) / self._zoom
            cy = (pos.y() - self._pan_y) / self._zoom
            new_z = max(0.05, min(32.0, self._zoom * math.pow(1.25, delta / 120.0)))
            self._zoom = new_z
            self._pan_x = pos.x() - cx * new_z
            self._pan_y = pos.y() - cy * new_z
            self.update()
        event.accept()


class ReplaceReviewDialog(QDialog):
    """Modal review dialog comparing original and replacement patch in canvas context."""

    def __init__(
        self,
        *,
        segment: SegmentRecord,
        canvas_raster: np.ndarray,
        before_region: np.ndarray,
        after_region: np.ndarray,
        stats: ReplacePreviewStats,
        source_name: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.segment = segment
        self.stats = stats
        self.source_name = source_name

        title_src = f" — {source_name}" if source_name else ""
        self.setWindowTitle(f"Review Replacement · {segment.id}{title_src}")
        self.setModal(True)
        self.resize(960, 620)
        self.setStyleSheet(
            "QDialog { background: #1b1d21; color: #e5e7eb; }"
            "QLabel { color: #d1d5db; font-size: 12px; }"
            "QPushButton { background: #2a2d35; color: #e5e7eb; border: 1px solid #3a3e48; "
            "border-radius: 5px; padding: 6px 14px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background: #343842; }"
            "QPushButton:checked { background: #2563eb; color: #ffffff; border-color: #3b82f6; }"
            "QListWidget { background: #16181c; color: #fbbf24; border: 1px solid #2f333c; "
            "border-radius: 4px; font-size: 11px; padding: 4px; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)

        self.ab_mode_btn = QPushButton("A/B (Tab)")
        self.ab_mode_btn.setCheckable(True)
        self.ab_mode_btn.setChecked(True)
        self.swipe_mode_btn = QPushButton("Swipe")
        self.swipe_mode_btn.setCheckable(True)
        self.diff_mode_btn = QPushButton("Diff heatmap")
        self.diff_mode_btn.setCheckable(True)

        self.mode_group.addButton(self.ab_mode_btn)
        self.mode_group.addButton(self.swipe_mode_btn)
        self.mode_group.addButton(self.diff_mode_btn)

        self.ab_mode_btn.clicked.connect(lambda: self.set_view_mode(ReviewMode.AB))
        self.swipe_mode_btn.clicked.connect(lambda: self.set_view_mode(ReviewMode.SWIPE))
        self.diff_mode_btn.clicked.connect(lambda: self.set_view_mode(ReviewMode.DIFF))

        toolbar.addWidget(self.ab_mode_btn)
        toolbar.addWidget(self.swipe_mode_btn)
        toolbar.addWidget(self.diff_mode_btn)

        self.ab_toggle_btn = QPushButton("Showing: B (Replacement)")
        self.ab_toggle_btn.clicked.connect(self.toggle_ab)
        toolbar.addWidget(self.ab_toggle_btn)

        self.swipe_slider = QSlider(Qt.Orientation.Horizontal)
        self.swipe_slider.setRange(0, 100)
        self.swipe_slider.setValue(50)
        self.swipe_slider.setFixedWidth(160)
        self.swipe_slider.setVisible(False)
        self.swipe_slider.valueChanged.connect(self._on_swipe_slider_changed)
        toolbar.addWidget(self.swipe_slider)

        toolbar.addStretch(1)

        self.frame_piece_btn = QPushButton("Frame piece")
        self.fit_canvas_btn = QPushButton("Fit canvas")
        toolbar.addWidget(self.frame_piece_btn)
        toolbar.addWidget(self.fit_canvas_btn)
        root.addLayout(toolbar)

        body = QHBoxLayout()
        body.setSpacing(12)

        self.preview_canvas = _ContextPreviewWidget(
            canvas_raster=canvas_raster,
            export_rect=segment.export_rect,
            before_region=before_region,
            after_region=after_region,
            diff_heatmap=stats.diff_heatmap,
        )
        self.frame_piece_btn.clicked.connect(self.preview_canvas.frame_segment)
        self.fit_canvas_btn.clicked.connect(self.preview_canvas.fit_canvas)
        body.addWidget(self.preview_canvas, stretch=1)

        stats_frame = QFrame()
        stats_frame.setFixedWidth(290)
        stats_frame.setStyleSheet(
            "QFrame { background: #22252b; border: 1px solid #31353e; border-radius: 6px; }"
            "QLabel { border: none; background: transparent; }"
        )
        s_layout = QVBoxLayout(stats_frame)
        s_layout.setContentsMargins(12, 12, 12, 12)
        s_layout.setSpacing(8)

        hdr = QLabel(f"VALIDATION & DIFF · {segment.id}")
        hdr.setStyleSheet("color: #9ca3af; font-size: 11px; font-weight: 700;")
        s_layout.addWidget(hdr)

        self.inside_mask_label = self._add_stat_row(
            s_layout,
            "Changed inside mask",
            f"{stats.changed_inside_mask:,} / {stats.total_mask_pixels:,} px",
        )
        self.outside_mask_label = self._add_stat_row(
            s_layout,
            "Changed outside mask",
            f"{stats.changed_outside_mask:,} px (will be ignored)",
            highlight=(stats.changed_outside_mask > 0),
        )
        dims_ok = (
            stats.width == stats.expected_width and stats.height == stats.expected_height
        )
        self.dimensions_label = self._add_stat_row(
            s_layout,
            "Dimensions",
            f"{stats.width}×{stats.height} px ({'OK' if dims_ok else 'Mismatch'})",
            highlight=not dims_ok,
        )
        self.bit_depth_label = self._add_stat_row(
            s_layout,
            "Bit depth",
            "8-bit lossless (OK)" if stats.bit_depth_ok else "16-bit downconverted (Warning)",
            highlight=not stats.bit_depth_ok,
        )
        self.icc_profile_label = self._add_stat_row(
            s_layout,
            "ICC profile",
            "Match" if stats.profile_match else "Mismatch (warning)",
            highlight=not stats.profile_match,
        )

        warn_hdr = QLabel("WARNINGS & NOTICES")
        warn_hdr.setStyleSheet(
            "color: #9ca3af; font-size: 11px; font-weight: 700; margin-top: 4px;"
        )
        s_layout.addWidget(warn_hdr)

        self.warnings_list = QListWidget()
        if stats.warnings:
            for w in stats.warnings:
                self.warnings_list.addItem(w)
        else:
            self.warnings_list.addItem("None")
            self.warnings_list.setStyleSheet(
                "QListWidget { background: #16181c; color: #9ca3af; border: 1px solid #2f333c; "
                "border-radius: 4px; font-size: 11px; padding: 4px; }"
            )
        s_layout.addWidget(self.warnings_list, stretch=1)

        body.addWidget(stats_frame)
        root.addLayout(body, stretch=1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setStyleSheet(
            "QPushButton { background: #2563eb; color: #ffffff; border: 1px solid #3b82f6; "
            "border-radius: 5px; padding: 7px 20px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background: #1d4ed8; }"
        )
        self.cancel_btn.clicked.connect(self.reject)
        self.apply_btn.clicked.connect(self.accept)
        footer.addWidget(self.cancel_btn)
        footer.addWidget(self.apply_btn)
        root.addLayout(footer)

    @property
    def view_mode(self) -> ReviewMode:
        return self.preview_canvas.mode

    @property
    def ab_showing_replacement(self) -> bool:
        return self.preview_canvas.ab_showing_replacement

    def set_view_mode(self, mode: ReviewMode | str) -> None:
        m = ReviewMode(mode)
        self.preview_canvas.set_mode(m)
        self.ab_mode_btn.setChecked(m == ReviewMode.AB)
        self.swipe_mode_btn.setChecked(m == ReviewMode.SWIPE)
        self.diff_mode_btn.setChecked(m == ReviewMode.DIFF)
        self.ab_toggle_btn.setVisible(m == ReviewMode.AB)
        self.swipe_slider.setVisible(m == ReviewMode.SWIPE)

    def toggle_ab(self) -> None:
        """Toggle A (Original) <-> B (Replacement), activating A/B view mode if needed."""
        if self.preview_canvas.mode != ReviewMode.AB:
            self.set_view_mode(ReviewMode.AB)
        new_state = not self.preview_canvas.ab_showing_replacement
        self.preview_canvas.set_ab_showing_replacement(new_state)
        self.ab_toggle_btn.setText(
            "Showing: B (Replacement)" if new_state else "Showing: A (Original)"
        )

    def set_swipe_percent(self, percent: int) -> None:
        clamped = max(0, min(100, int(percent)))
        self.swipe_slider.setValue(clamped)
        self.preview_canvas.set_swipe_ratio(clamped / 100.0)

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            if event.key() in {Qt.Key.Key_Tab, Qt.Key.Key_Backtab}:
                self.toggle_ab()
                event.accept()
                return True
        return super().event(event)

    def _on_swipe_slider_changed(self, value: int) -> None:
        self.preview_canvas.set_swipe_ratio(value / 100.0)

    @staticmethod
    def _add_stat_row(
        layout: QVBoxLayout,
        title: str,
        value: str,
        *,
        highlight: bool = False,
    ) -> QLabel:
        box = QVBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(1)
        t_lbl = QLabel(title)
        t_lbl.setStyleSheet("color: #9ca3af; font-size: 11px;")
        v_color = "#fbbf24" if highlight else "#f3f4f6"
        v_lbl = QLabel(value)
        v_lbl.setWordWrap(True)
        v_lbl.setStyleSheet(f"color: {v_color}; font-size: 12px; font-weight: 600;")
        box.addWidget(t_lbl)
        box.addWidget(v_lbl)
        layout.addLayout(box)
        return v_lbl
