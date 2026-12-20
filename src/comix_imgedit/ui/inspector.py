"""Right-hand inspector for exact integer geometry editing and segment status list."""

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

from comix_imgedit.contracts import RectI, SegmentRecord, SegmentState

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

STATE_CHIP_STYLES: dict[SegmentState, tuple[str, str]] = {
    SegmentState.DRAFT: ("#1e293b", "#93c5fd"),
    SegmentState.EXPORTED: ("#1f2937", "#fcd34d"),
    SegmentState.EDITED: ("#312e81", "#c4b5fd"),
    SegmentState.REPLACED: ("#064e3b", "#6ee7b7"),
    SegmentState.MISSING: ("#451a03", "#fdba74"),
    SegmentState.REJECTED: ("#450a0a", "#fca5a5"),
}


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


class _SegmentRowWidget(QWidget):
    """Compact row showing thumbnail, segment ID/dimensions, and status chip."""

    def __init__(
        self,
        segment: SegmentRecord,
        thumbnail: QPixmap,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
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

        title_lbl = QLabel(f"{segment.id} · {segment.name}")
        title_lbl.setStyleSheet("color: #e6e8ec; font-size: 12px; font-weight: 600;")
        r = segment.bbox
        coords_lbl = QLabel(f"{r.w}×{r.h} px at ({r.x}, {r.y})")
        coords_lbl.setStyleSheet("color: #9ca3af; font-size: 11px;")
        text_col.addWidget(title_lbl)
        text_col.addWidget(coords_lbl)
        layout.addLayout(text_col, stretch=1)

        state = SegmentState(segment.state)
        bg, fg = STATE_CHIP_STYLES.get(state, ("#1f2937", "#d1d5db"))
        chip_text = STATE_LABELS.get(state, state.value.title())
        self.status_chip = QLabel(chip_text)
        self.status_chip.setStyleSheet(
            f"background: {bg}; color: {fg}; border-radius: 4px; "
            "padding: 2px 6px; font-size: 11px; font-weight: 600;"
        )
        layout.addWidget(self.status_chip, alignment=Qt.AlignmentFlag.AlignVCenter)


class InspectorWidget(QWidget):
    """Exact integer coordinate inspector and segment list panel."""

    rect_committed = Signal(str, object)
    duplicate_requested = Signal(str)
    segment_selected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(292)
        self.setMaximumWidth(340)

        self._document_open: bool = False
        self._selected_id: str | None = None
        self._is_locked: bool = False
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
        seg_title = QLabel("SEGMENTS")
        seg_title.setStyleSheet(
            "color: #9ca3af; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;"
        )
        self.count_label = QLabel("0")
        self.count_label.setStyleSheet(
            "background: #282b33; color: #9ca3af; border-radius: 4px; "
            "padding: 1px 6px; font-size: 11px;"
        )
        seg_header_row.addWidget(seg_title)
        seg_header_row.addStretch(1)
        seg_header_row.addWidget(self.count_label)
        root.addLayout(seg_header_row)

        self.segment_list = QListWidget()
        self.segment_list.setObjectName("segmentList")
        self.segment_list.setSpacing(3)
        self.segment_list.currentItemChanged.connect(self._on_current_item_changed)
        root.addWidget(self.segment_list, stretch=1)

        self.hint_label = QLabel(
            "Draft pieces can be nudged or resized. Exporting freezes placement permanently."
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
            self.segment_list.clear()
            self.count_label.setText("0")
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
            self.count_label.setText(str(len(segments)))
            selected_seg: SegmentRecord | None = None
            selected_row = -1

            for idx, seg in enumerate(segments):
                patch = thumbnails.get(seg.id) if thumbnails else None
                pm = _make_thumbnail_pixmap(patch, 36)
                row_widget = _SegmentRowWidget(seg, pm)

                item = QListWidgetItem(self.segment_list)
                item.setData(Qt.ItemDataRole.UserRole, seg.id)
                item.setSizeHint(QSize(240, 48))
                self.segment_list.addItem(item)
                self.segment_list.setItemWidget(item, row_widget)

                if selected_id and seg.id == selected_id:
                    selected_seg = seg
                    selected_row = idx

            if selected_row >= 0 and selected_seg is not None:
                self.segment_list.setCurrentRow(selected_row)
                self._selected_id = selected_seg.id
                self.set_rect_values(selected_seg.bbox)
                self._is_locked = not (
                    selected_seg.state == SegmentState.DRAFT
                    and selected_seg.content.original is None
                    and selected_seg.content.current is None
                )
            else:
                self.segment_list.setCurrentRow(-1)
                self._selected_id = None
                self._is_locked = False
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
        for spin in (self.x_spin, self.y_spin, self.w_spin, self.h_spin):
            spin.setEnabled(editable)
        self.apply_btn.setEnabled(editable)
        if self._selected_id is None:
            self.apply_btn.setText("Create rect")
        else:
            self.apply_btn.setText("Apply")

        show_lock = self._document_open and self._selected_id is not None and self._is_locked
        self.lock_badge.setVisible(show_lock)
        self.duplicate_btn.setVisible(show_lock)
        self.duplicate_btn.setEnabled(show_lock)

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
            self._is_locked = False
            self._update_enabled_state()
            self.segment_selected.emit("")
            return
        seg_id = str(current.data(Qt.ItemDataRole.UserRole) or "")
        self._selected_id = seg_id or None
        self.clear_inline_error()
        self.segment_selected.emit(seg_id)
