"""Right-hand inspector for exact integer geometry editing, z-order, and segment status list."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from comix_imgedit.contracts import RectI, SegmentKind, SegmentRecord, SegmentState

SPIN_MIN = -999_999
SPIN_MAX = 999_999

STATE_LABELS: dict[SegmentState, str] = {
    SegmentState.DRAFT: "Draft",
    SegmentState.EXPORTED: "Exported",
    SegmentState.EDITED: "Edited",
    SegmentState.REPLACED: "Replaced",
    SegmentState.MISSING: "Missing",
    SegmentState.REJECTED: "Rejected",
}

# Distinct muted dark-theme chip palettes: (background, foreground, border)
STATE_CHIP_STYLES: dict[SegmentState, tuple[str, str, str]] = {
    SegmentState.DRAFT: ("#1b2638", "#93c5fd", "#2b4263"),
    SegmentState.EXPORTED: ("#2a2416", "#fcd34d", "#5c4a1e"),
    SegmentState.EDITED: ("#261f42", "#c4b5fd", "#483a7d"),
    SegmentState.REPLACED: ("#112e26", "#6ee7b7", "#1e5c4a"),
    SegmentState.MISSING: ("#331d10", "#fdba74", "#6b3818"),
    SegmentState.REJECTED: ("#361417", "#fca5a5", "#73242b"),
}

KIND_LABELS: dict[SegmentKind, str] = {
    SegmentKind.RECT: "Rect",
    SegmentKind.ELLIPSE: "Ellipse",
    SegmentKind.POLYGON: "Polygon",
    SegmentKind.BEZIER: "Bézier",
    SegmentKind.FREEHAND: "Freehand",
    SegmentKind.PARTITION: "Partition",
}


def _segment_area_px(segment: SegmentRecord) -> int:
    if segment.mask and segment.mask.area_px > 0:
        return int(segment.mask.area_px)
    return int(segment.bbox.area)


def _is_segment_locked(segment: SegmentRecord) -> bool:
    return not (
        segment.state == SegmentState.DRAFT
        and segment.content.original is None
        and segment.content.current is None
    )


def _make_thumbnail_pixmap(patch: np.ndarray | None, size: int = 36) -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(QColor("#1c1e22"))
    painter = QPainter(pm)
    half = 6
    c_light = QColor("#262930")
    for y in range(0, size, half):
        for x in range(0, size, half):
            if ((x // half) + (y // half)) % 2 == 0:
                painter.fillRect(x, y, half, half, c_light)

    if patch is not None and patch.ndim == 3 and patch.shape[2] == 4 and patch.size > 0:
        arr = np.ascontiguousarray(patch, dtype=np.uint8)
        h, w = arr.shape[:2]
        qimg = QImage(arr.data, w, h, int(arr.strides[0]), QImage.Format.Format_RGBA8888)
        scaled = QPixmap.fromImage(qimg).scaled(
            size - 4,
            size - 4,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        ox = (size - scaled.width()) // 2
        oy = (size - scaled.height()) // 2
        painter.drawPixmap(ox, oy, scaled)

    painter.setPen(QColor("#363a42"))
    painter.drawRect(0, 0, size - 1, size - 1)
    painter.end()
    return pm


class SegmentRowWidget(QWidget):
    """Compact row showing thumbnail, ID/kind badge, dimensions/area, lock, and status chip."""

    def __init__(
        self,
        segment: SegmentRecord,
        thumbnail: QPixmap,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.segment_id = segment.id
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 5, 6, 5)
        layout.setSpacing(8)

        thumb_lbl = QLabel()
        thumb_lbl.setPixmap(thumbnail)
        thumb_lbl.setFixedSize(36, 36)
        layout.addWidget(thumb_lbl)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        top_line = QHBoxLayout()
        top_line.setContentsMargins(0, 0, 0, 0)
        top_line.setSpacing(5)

        title_lbl = QLabel(f"{segment.id} · {segment.name}")
        title_lbl.setStyleSheet("color: #e6e8ec; font-size: 12px; font-weight: 600;")
        top_line.addWidget(title_lbl)

        kind = SegmentKind(segment.kind)
        kind_text = KIND_LABELS.get(kind, kind.value.title())
        self.kind_badge = QLabel(kind_text)
        self.kind_badge.setStyleSheet(
            "background: #262932; color: #cbd5e1; border: 1px solid #3a3f4d; "
            "border-radius: 3px; padding: 0px 4px; font-size: 10px; font-weight: 600;"
        )
        top_line.addWidget(self.kind_badge)

        locked = _is_segment_locked(segment)
        self.row_lock_badge = QLabel("Locked")
        self.row_lock_badge.setStyleSheet(
            "background: #2b2518; color: #fbbf24; border: 1px solid #6b531c; "
            "border-radius: 3px; padding: 0px 4px; font-size: 10px; font-weight: 600;"
        )
        self.row_lock_badge.setVisible(locked)
        top_line.addWidget(self.row_lock_badge)
        top_line.addStretch(1)

        r = segment.bbox
        area_px = _segment_area_px(segment)
        self.coords_lbl = QLabel(f"z:{segment.z} · {r.w}×{r.h} · {area_px:,} px")
        self.coords_lbl.setStyleSheet("color: #9ca3af; font-size: 11px;")

        text_col.addLayout(top_line)
        text_col.addWidget(self.coords_lbl)
        layout.addLayout(text_col, stretch=1)

        state = SegmentState(segment.state)
        bg, fg, border = STATE_CHIP_STYLES.get(state, ("#1f2937", "#d1d5db", "#374151"))
        chip_text = STATE_LABELS.get(state, state.value.title())
        self.status_chip = QLabel(chip_text)
        self.status_chip.setStyleSheet(
            f"background: {bg}; color: {fg}; border: 1px solid {border}; "
            "border-radius: 4px; padding: 2px 6px; font-size: 11px; font-weight: 600;"
        )
        layout.addWidget(self.status_chip, alignment=Qt.AlignmentFlag.AlignVCenter)


# Keep Phase 1 alias clean
_SegmentRowWidget = SegmentRowWidget


class InspectorWidget(QWidget):
    """Exact integer coordinate inspector, z-order controls, and segment list panel."""

    rect_committed = Signal(str, object)
    duplicate_requested = Signal(str)
    segment_selected = Signal(str)
    z_order_changed = Signal(str, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(296)
        self.setMaximumWidth(348)

        self._document_open: bool = False
        self._selected_id: str | None = None
        self._is_locked: bool = False
        self._selected_is_non_rect: bool = False
        self._segment_count: int = 0
        self._selected_z_index: int = -1
        self._syncing_list: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        geom_header_row = QHBoxLayout()
        geom_title = QLabel("PLACEMENT (PX)")
        geom_title.setStyleSheet(
            "color: #9ca3af; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;"
        )
        geom_header_row.addWidget(geom_title)
        geom_header_row.addStretch(1)

        self.kind_badge = QLabel("Rect")
        self.kind_badge.setStyleSheet(
            "background: #252934; color: #cbd5e1; border: 1px solid #3b4252; "
            "border-radius: 4px; padding: 2px 6px; font-size: 11px; font-weight: 600;"
        )
        self.kind_badge.setVisible(False)
        geom_header_row.addWidget(self.kind_badge)

        self.lock_badge = QLabel("Locked · Exported")
        self.lock_badge.setStyleSheet(
            "background: #2b2518; color: #fbbf24; border: 1px solid #6b531c; "
            "border-radius: 4px; padding: 2px 6px; font-size: 11px; font-weight: 600;"
        )
        self.lock_badge.setVisible(False)
        geom_header_row.addWidget(self.lock_badge)
        root.addLayout(geom_header_row)

        geom_box = QFrame()
        geom_box.setObjectName("inspectorGeomBox")
        geom_box.setStyleSheet(
            "QFrame#inspectorGeomBox { background: #22242a; border: 1px solid #30333b; "
            "border-radius: 6px; }"
        )
        geom_layout = QVBoxLayout(geom_box)
        geom_layout.setContentsMargins(10, 10, 10, 10)
        geom_layout.setSpacing(8)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        self.x_spin = self._create_coord_spinbox()
        self.y_spin = self._create_coord_spinbox()
        self.w_spin = self._create_coord_spinbox(initial=32)
        self.h_spin = self._create_coord_spinbox(initial=32)

        grid.addWidget(self._make_field_label("X"), 0, 0)
        grid.addWidget(self.x_spin, 0, 1)
        grid.addWidget(self._make_field_label("Y"), 0, 2)
        grid.addWidget(self.y_spin, 0, 3)
        grid.addWidget(self._make_field_label("W"), 1, 0)
        grid.addWidget(self.w_spin, 1, 1)
        grid.addWidget(self._make_field_label("H"), 1, 2)
        grid.addWidget(self.h_spin, 1, 3)
        geom_layout.addLayout(grid)

        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(0, 0, 0, 0)
        self.area_label = QLabel("Mask area: —")
        self.area_label.setStyleSheet("color: #9ca3af; font-size: 11px; font-weight: 500;")
        self.z_value_label = QLabel("Z: —")
        self.z_value_label.setStyleSheet("color: #9ca3af; font-size: 11px; font-weight: 500;")
        meta_row.addWidget(self.area_label)
        meta_row.addStretch(1)
        meta_row.addWidget(self.z_value_label)
        geom_layout.addLayout(meta_row)

        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setObjectName("inspectorApplyBtn")
        self.apply_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.apply_btn.clicked.connect(self.commit_rect)
        geom_layout.addWidget(self.apply_btn)

        self.duplicate_btn = QPushButton("Duplicate as new segment")
        self.duplicate_btn.setObjectName("inspectorDuplicateBtn")
        self.duplicate_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.duplicate_btn.setVisible(False)
        self.duplicate_btn.clicked.connect(self._on_duplicate_clicked)
        geom_layout.addWidget(self.duplicate_btn)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(
            "background: #351619; color: #fca5a5; border: 1px solid #7f1d1d; "
            "border-radius: 4px; padding: 6px 8px; font-size: 11px;"
        )
        self.error_label.setVisible(False)
        geom_layout.addWidget(self.error_label)

        root.addWidget(geom_box)

        seg_header_row = QHBoxLayout()
        seg_header_row.setSpacing(6)
        seg_title = QLabel("SEGMENTS")
        seg_title.setStyleSheet(
            "color: #9ca3af; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;"
        )
        self.count_label = QLabel("0")
        self.count_label.setStyleSheet(
            "background: #282b33; color: #9ca3af; border-radius: 4px; "
            "padding: 1px 6px; font-size: 11px;"
        )

        self.z_up_btn = QPushButton("Up ↑")
        self.z_up_btn.setObjectName("zOrderUpBtn")
        self.z_up_btn.setToolTip("Raise selected segment in z-order")
        self.z_up_btn.setStyleSheet("padding: 2px 8px; font-size: 11px;")
        self.z_up_btn.clicked.connect(lambda: self._emit_z_delta(1))

        self.z_down_btn = QPushButton("Down ↓")
        self.z_down_btn.setObjectName("zOrderDownBtn")
        self.z_down_btn.setToolTip("Lower selected segment in z-order")
        self.z_down_btn.setStyleSheet("padding: 2px 8px; font-size: 11px;")
        self.z_down_btn.clicked.connect(lambda: self._emit_z_delta(-1))

        seg_header_row.addWidget(seg_title)
        seg_header_row.addWidget(self.count_label)
        seg_header_row.addStretch(1)
        seg_header_row.addWidget(self.z_up_btn)
        seg_header_row.addWidget(self.z_down_btn)
        root.addLayout(seg_header_row)

        self.segment_list = QListWidget()
        self.segment_list.setObjectName("segmentList")
        self.segment_list.setSpacing(3)
        self.segment_list.currentItemChanged.connect(self._on_current_item_changed)
        root.addWidget(self.segment_list, stretch=1)

        self.hint_label = QLabel(
            "Draft pieces can be nudged, cut, or reordered. "
            "Exporting freezes placement permanently."
        )
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color: #6b7280; font-size: 11px;")
        root.addWidget(self.hint_label)

        self._update_enabled_state()

    @property
    def is_locked(self) -> bool:
        return self._is_locked

    @property
    def selected_segment_id(self) -> str | None:
        return self._selected_id

    def row_widgets(self) -> list[SegmentRowWidget]:
        rows: list[SegmentRowWidget] = []
        for i in range(self.segment_list.count()):
            item = self.segment_list.item(i)
            w = self.segment_list.itemWidget(item)
            if isinstance(w, SegmentRowWidget):
                rows.append(w)
        return rows

    def rect_values(self) -> RectI:
        return RectI(
            x=int(self.x_spin.value()),
            y=int(self.y_spin.value()),
            w=int(self.w_spin.value()),
            h=int(self.h_spin.value()),
        )

    def set_rect_values(self, rect: RectI) -> None:
        for spin, val in (
            (self.x_spin, rect.x),
            (self.y_spin, rect.y),
            (self.w_spin, rect.w),
            (self.h_spin, rect.h),
        ):
            spin.blockSignals(True)
            spin.setValue(int(val))
            spin.blockSignals(False)

    def set_document_open(self, is_open: bool) -> None:
        self._document_open = bool(is_open)
        if not is_open:
            self._selected_id = None
            self._is_locked = False
            self._selected_is_non_rect = False
            self._segment_count = 0
            self._selected_z_index = -1
            self.segment_list.clear()
            self.count_label.setText("0")
            self.area_label.setText("Mask area: —")
            self.z_value_label.setText("Z: —")
            self.clear_inline_error()
        self._update_enabled_state()

    def refresh_segments(
        self,
        segments: list[SegmentRecord],
        *,
        selected_id: str | None,
        thumbnails: dict[str, np.ndarray] | None = None,
    ) -> None:
        self._syncing_list = True
        try:
            self.segment_list.clear()
            ordered = sorted(segments, key=lambda s: (s.z, s.id))
            self._segment_count = len(ordered)
            self.count_label.setText(str(self._segment_count))
            selected_seg: SegmentRecord | None = None
            selected_row = -1

            for idx, seg in enumerate(ordered):
                patch = thumbnails.get(seg.id) if thumbnails else None
                pm = _make_thumbnail_pixmap(patch, 36)
                row_widget = SegmentRowWidget(seg, pm)

                item = QListWidgetItem(self.segment_list)
                item.setData(Qt.ItemDataRole.UserRole, seg.id)
                item.setSizeHint(QSize(244, 50))
                self.segment_list.addItem(item)
                self.segment_list.setItemWidget(item, row_widget)

                if selected_id and seg.id == selected_id:
                    selected_seg = seg
                    selected_row = idx

            if selected_row >= 0 and selected_seg is not None:
                self.segment_list.setCurrentRow(selected_row)
                self._selected_id = selected_seg.id
                self._selected_z_index = selected_row
                self.set_rect_values(selected_seg.bbox)
                self._is_locked = _is_segment_locked(selected_seg)
                kind = SegmentKind(selected_seg.kind)
                self._selected_is_non_rect = kind != SegmentKind.RECT
                self.kind_badge.setText(KIND_LABELS.get(kind, kind.value.title()))
                area_px = _segment_area_px(selected_seg)
                self.area_label.setText(f"Mask area: {area_px:,} px")
                self.z_value_label.setText(f"Z: {selected_seg.z}")
            else:
                self.segment_list.setCurrentRow(-1)
                self._selected_id = None
                self._selected_z_index = -1
                self._is_locked = False
                self._selected_is_non_rect = False
                self.area_label.setText("Mask area: —")
                self.z_value_label.setText("Z: —")
        finally:
            self._syncing_list = False

        self._update_enabled_state()

    def commit_rect(self) -> None:
        """Validate and commit exact integer spinbox values via controller handler."""
        if not self._document_open or self._is_locked:
            return
        self.x_spin.interpretText()
        self.y_spin.interpretText()
        self.w_spin.interpretText()
        self.h_spin.interpretText()
        rect = self.rect_values()
        self.rect_committed.emit(self._selected_id or "", rect)

    def show_inline_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(True)

    def clear_inline_error(self) -> None:
        self.error_label.clear()
        self.error_label.setVisible(False)

    def _create_coord_spinbox(self, initial: int = 0) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(SPIN_MIN, SPIN_MAX)
        spin.setValue(initial)
        spin.setKeyboardTracking(False)
        line_edit = spin.lineEdit()
        if line_edit is not None:
            line_edit.returnPressed.connect(self.commit_rect)
        return spin

    @staticmethod
    def _make_field_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("color: #9ca3af; font-size: 12px; font-weight: 600;")
        return lbl

    def _update_enabled_state(self) -> None:
        editable = self._document_open and not self._is_locked
        self.x_spin.setEnabled(editable)
        self.y_spin.setEnabled(editable)
        size_editable = editable and not (
            self._selected_id is not None and self._selected_is_non_rect
        )
        self.w_spin.setEnabled(size_editable)
        self.h_spin.setEnabled(size_editable)
        self.apply_btn.setEnabled(editable)

        if self._selected_id is None:
            self.apply_btn.setText("Create rect")
        else:
            self.apply_btn.setText("Apply")

        has_sel = self._document_open and self._selected_id is not None
        self.kind_badge.setVisible(has_sel)

        show_lock = has_sel and self._is_locked
        self.lock_badge.setVisible(show_lock)
        self.duplicate_btn.setVisible(show_lock)
        self.duplicate_btn.setEnabled(show_lock)

        can_move_up = (
            has_sel
            and self._segment_count > 1
            and 0 <= self._selected_z_index < (self._segment_count - 1)
        )
        can_move_down = has_sel and self._segment_count > 1 and self._selected_z_index > 0
        self.z_up_btn.setEnabled(can_move_up)
        self.z_down_btn.setEnabled(can_move_down)

    def _emit_z_delta(self, delta: int) -> None:
        if self._selected_id is not None:
            self.z_order_changed.emit(self._selected_id, int(delta))

    def _on_duplicate_clicked(self) -> None:
        if self._selected_id is not None:
            self.duplicate_requested.emit(self._selected_id)

    def _on_current_item_changed(
        self,
        current: QListWidgetItem | None,
        _previous: QListWidgetItem | None,
    ) -> None:
        if self._syncing_list:
            return
        if current is None:
            self._selected_id = None
            self._selected_z_index = -1
            self._is_locked = False
            self._update_enabled_state()
            self.segment_selected.emit("")
            return
        seg_id = str(current.data(Qt.ItemDataRole.UserRole) or "")
        self._selected_id = seg_id or None
        self.clear_inline_error()
        self.segment_selected.emit(seg_id)
