"""Right-hand inspector for exact integer geometry, patch options, constraints, and segments."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from comix_imgedit.contracts import RectI, SegmentKind, SegmentRecord, SegmentState
from comix_imgedit.ui.tool_icons import make_tool_icon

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
    """Two-line row avoiding badge truncation: line 1 title + chip, line 2 metadata."""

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
        text_col.setSpacing(3)

        # Line 1: id · name + status chip
        top_line = QHBoxLayout()
        top_line.setContentsMargins(0, 0, 0, 0)
        top_line.setSpacing(6)

        title_lbl = QLabel(f"{segment.id} · {segment.name}")
        title_lbl.setStyleSheet("color: #e6e8ec; font-size: 12px; font-weight: 600;")
        top_line.addWidget(title_lbl, stretch=1)

        state = SegmentState(segment.state)
        bg, fg, border = STATE_CHIP_STYLES.get(state, ("#1f2937", "#d1d5db", "#374151"))
        chip_text = STATE_LABELS.get(state, state.value.title())
        self.status_chip = QLabel(chip_text)
        self.status_chip.setStyleSheet(
            f"background: {bg}; color: {fg}; border: 1px solid {border}; "
            "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 600;"
        )
        top_line.addWidget(self.status_chip)

        # Line 2: kind badge + dims + area + optional Locked badge
        meta_line = QHBoxLayout()
        meta_line.setContentsMargins(0, 0, 0, 0)
        meta_line.setSpacing(5)

        kind = SegmentKind(segment.kind)
        kind_text = KIND_LABELS.get(kind, kind.value.title())
        self.kind_badge = QLabel(kind_text)
        self.kind_badge.setStyleSheet(
            "background: #262932; color: #cbd5e1; border: 1px solid #3a3f4d; "
            "border-radius: 3px; padding: 0px 4px; font-size: 10px; font-weight: 600;"
        )
        meta_line.addWidget(self.kind_badge)

        r = segment.bbox
        area_px = _segment_area_px(segment)
        self.coords_lbl = QLabel(f"z:{segment.z} · {r.w}×{r.h} · {area_px:,} px")
        self.coords_lbl.setStyleSheet("color: #9ca3af; font-size: 10px;")
        meta_line.addWidget(self.coords_lbl)
        meta_line.addStretch(1)

        locked = _is_segment_locked(segment)
        self.row_lock_badge = QLabel("Locked")
        self.row_lock_badge.setStyleSheet(
            "background: #2b2518; color: #fbbf24; border: 1px solid #6b531c; "
            "border-radius: 3px; padding: 0px 4px; font-size: 10px; font-weight: 600;"
        )
        self.row_lock_badge.setVisible(locked)
        meta_line.addWidget(self.row_lock_badge)

        text_col.addLayout(top_line)
        text_col.addLayout(meta_line)
        layout.addLayout(text_col, stretch=1)


_SegmentRowWidget = SegmentRowWidget


class InspectorWidget(QWidget):
    """Exact integer coordinate inspector, patch options, constraints, and segment list."""

    rect_committed = Signal(str, object)
    duplicate_requested = Signal(str)
    segment_selected = Signal(str)
    delete_requested = Signal(object)
    delete_all_requested = Signal()
    export_all_requested = Signal()
    z_order_changed = Signal(str, int)
    feather_changed = Signal(str, bool, int)
    context_margin_changed = Signal(str, int)
    constraints_changed = Signal(bool, int, int)
    roi_toggle_requested = Signal()
    roi_clear_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(332)
        self.setMaximumWidth(376)

        self._document_open: bool = False
        self._project_mode: str = "patch"
        self._selected_id: str | None = None
        self._is_locked: bool = False
        self._selected_is_non_rect: bool = False
        self._segment_count: int = 0
        self._selected_z_index: int = -1
        self._syncing_list: bool = False
        self._syncing_opts: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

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
        geom_layout.setContentsMargins(10, 8, 10, 8)
        geom_layout.setSpacing(6)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(5)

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

        # Opt-in Patch Controls (Feather & Context margin)
        opts_box = QFrame()
        opts_box.setObjectName("inspectorOptsBox")
        opts_box.setStyleSheet(
            "QFrame#inspectorOptsBox { background: #202228; border: 1px solid #2f333c; "
            "border-radius: 6px; }"
        )
        opts_layout = QVBoxLayout(opts_box)
        opts_layout.setContentsMargins(10, 7, 10, 7)
        opts_layout.setSpacing(5)

        opts_title = QLabel("PATCH OPTIONS (OPT-IN)")
        opts_title.setStyleSheet(
            "color: #8b92a0; font-size: 10px; font-weight: 700; letter-spacing: 0.5px;"
        )
        opts_layout.addWidget(opts_title)

        feather_row = QHBoxLayout()
        feather_row.setSpacing(6)
        self.feather_check = QCheckBox("Feather")
        self.feather_check.setStyleSheet("color: #d1d5db; font-size: 11px;")
        self.feather_check.setChecked(False)
        self.feather_check.setToolTip("Opt-in patch-mode feather kept strictly inside the mask.")
        self.feather_radius_spin = QSpinBox()
        self.feather_radius_spin.setRange(0, 64)
        self.feather_radius_spin.setValue(0)
        self.feather_radius_spin.setSuffix(" px")
        self.feather_check.toggled.connect(self._on_feather_ui_changed)
        self.feather_radius_spin.valueChanged.connect(self._on_feather_ui_changed)
        feather_row.addWidget(self.feather_check)
        feather_row.addStretch(1)
        feather_row.addWidget(self.feather_radius_spin)
        opts_layout.addLayout(feather_row)

        margin_row = QHBoxLayout()
        margin_row.setSpacing(6)
        margin_lbl = QLabel("Context margin")
        margin_lbl.setStyleSheet("color: #d1d5db; font-size: 11px;")
        self.margin_spin = QSpinBox()
        self.margin_spin.setRange(0, 128)
        self.margin_spin.setValue(0)
        self.margin_spin.setSuffix(" px")
        self.margin_spin.setToolTip(
            "Export surrounding context pixels while compositing strictly inside the mask."
        )
        self.margin_spin.valueChanged.connect(self._on_margin_ui_changed)
        margin_row.addWidget(margin_lbl)
        margin_row.addStretch(1)
        margin_row.addWidget(self.margin_spin)
        opts_layout.addLayout(margin_row)

        root.addWidget(opts_box)

        # Compact Constraints section
        cons_box = QFrame()
        cons_box.setObjectName("inspectorConsBox")
        cons_box.setStyleSheet(
            "QFrame#inspectorConsBox { background: #202228; border: 1px solid #2f333c; "
            "border-radius: 6px; }"
        )
        cons_layout = QVBoxLayout(cons_box)
        cons_layout.setContentsMargins(10, 7, 10, 7)
        cons_layout.setSpacing(5)

        cons_row1 = QHBoxLayout()
        self.snap_edges_check = QCheckBox("Snap to edges")
        self.snap_edges_check.setStyleSheet("color: #d1d5db; font-size: 11px;")
        self.snap_edges_check.toggled.connect(self._on_constraints_ui_changed)
        self.roi_btn = QPushButton("Set ROI")
        self.roi_btn.setStyleSheet("padding: 2px 8px; font-size: 11px;")
        self.roi_btn.clicked.connect(self.roi_toggle_requested.emit)
        self.roi_clear_btn = QPushButton("Clear")
        self.roi_clear_btn.setStyleSheet("padding: 2px 7px; font-size: 11px;")
        self.roi_clear_btn.setVisible(False)
        self.roi_clear_btn.clicked.connect(self.roi_clear_requested.emit)
        cons_row1.addWidget(self.snap_edges_check)
        cons_row1.addStretch(1)
        cons_row1.addWidget(self.roi_btn)
        cons_row1.addWidget(self.roi_clear_btn)
        cons_layout.addLayout(cons_row1)

        cons_row2 = QHBoxLayout()
        cons_row2.setSpacing(6)
        min_lbl = QLabel("Min")
        min_lbl.setStyleSheet("color: #9ca3af; font-size: 11px;")
        self.min_size_spin = QSpinBox()
        self.min_size_spin.setRange(1, 8192)
        self.min_size_spin.setValue(1)
        self.min_size_spin.valueChanged.connect(self._on_constraints_ui_changed)
        max_lbl = QLabel("Max")
        max_lbl.setStyleSheet("color: #9ca3af; font-size: 11px;")
        self.max_size_spin = QSpinBox()
        self.max_size_spin.setRange(0, 16384)
        self.max_size_spin.setSpecialValueText("Off")
        self.max_size_spin.setValue(0)
        self.max_size_spin.valueChanged.connect(self._on_constraints_ui_changed)
        cons_row2.addWidget(min_lbl)
        cons_row2.addWidget(self.min_size_spin, stretch=1)
        cons_row2.addWidget(max_lbl)
        cons_row2.addWidget(self.max_size_spin, stretch=1)
        cons_layout.addLayout(cons_row2)

        root.addWidget(cons_box)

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

        self.delete_seg_btn = QPushButton("Delete")
        self.delete_seg_btn.setObjectName("deleteSegmentBtn")
        self.delete_seg_btn.setIcon(make_tool_icon("clear", size=12))
        self.delete_seg_btn.setIconSize(QSize(12, 12))
        self.delete_seg_btn.setToolTip("Delete selected segment(s) (Del / Backspace)")
        self.delete_seg_btn.setStyleSheet(
            "QPushButton { padding: 2px 8px; font-size: 11px; color: #fca5a5; }"
            "QPushButton:hover:enabled { background: #4c1d22; border-color: #991b1b; }"
        )
        self.delete_seg_btn.clicked.connect(self._on_delete_clicked)

        seg_header_row.addWidget(seg_title)
        seg_header_row.addWidget(self.count_label)
        seg_header_row.addStretch(1)
        seg_header_row.addWidget(self.z_up_btn)
        seg_header_row.addWidget(self.z_down_btn)
        seg_header_row.addWidget(self.delete_seg_btn)
        root.addLayout(seg_header_row)

        self.segment_list = QListWidget()
        self.segment_list.setObjectName("segmentList")
        self.segment_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.segment_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.segment_list.customContextMenuRequested.connect(self._on_list_context_menu)
        self.segment_list.setSpacing(3)
        self.segment_list.currentItemChanged.connect(self._on_current_item_changed)
        self.segment_list.itemSelectionChanged.connect(self._on_selection_changed)
        self.segment_list.installEventFilter(self)
        root.addWidget(self.segment_list, stretch=1)

        seg_footer_row = QHBoxLayout()
        seg_footer_row.setContentsMargins(0, 0, 0, 0)
        seg_footer_row.setSpacing(6)

        self.export_all_segments_btn = QPushButton("Export all pieces…")
        self.export_all_segments_btn.setObjectName("exportAllSegmentsBtn")
        self.export_all_segments_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_all_segments_btn.setToolTip(
            "Save/export every created segment piece at once as lossless PNGs into a folder"
        )
        self.export_all_segments_btn.setStyleSheet(
            "QPushButton { background: #059669; color: #ffffff; border: 1px solid #10b981; "
            "border-radius: 5px; padding: 6px 8px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover:enabled { background: #047857; }"
            "QPushButton:disabled { background: #1f2228; color: #6b7280; border-color: #2d313b; }"
        )
        self.export_all_segments_btn.clicked.connect(self.export_all_requested.emit)

        self.delete_all_segs_btn = QPushButton("Delete all…")
        self.delete_all_segs_btn.setObjectName("deleteAllSegmentsBtn")
        self.delete_all_segs_btn.setIcon(make_tool_icon("clear", size=12))
        self.delete_all_segs_btn.setIconSize(QSize(12, 12))
        self.delete_all_segs_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_all_segs_btn.setToolTip(
            "Delete all segments at once — choose to keep edited/replaced pixels "
            "or revert back to original (Ctrl+Z undoable)"
        )
        self.delete_all_segs_btn.setStyleSheet(
            "QPushButton { background: #3b181c; color: #fecaca; border: 1px solid #7f1d1d; "
            "border-radius: 5px; padding: 6px 8px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover:enabled { background: #5c1f25; border-color: #b91c1c; }"
            "QPushButton:disabled { background: #1f2228; color: #6b7280; border-color: #2d313b; }"
        )
        self.delete_all_segs_btn.clicked.connect(self.delete_all_requested.emit)

        seg_footer_row.addWidget(self.export_all_segments_btn, stretch=3)
        seg_footer_row.addWidget(self.delete_all_segs_btn, stretch=2)
        root.addLayout(seg_footer_row)

        self._update_enabled_state()

    def selected_segment_ids(self) -> list[str]:
        """Return all currently selected segment IDs in list order."""
        ids: list[str] = []
        for item in self.segment_list.selectedItems():
            sid = item.data(Qt.ItemDataRole.UserRole)
            if sid:
                ids.append(str(sid))
        if not ids and self._selected_id:
            ids.append(self._selected_id)
        return ids

    def _on_selection_changed(self) -> None:
        if self._syncing_list:
            return
        self._update_enabled_state()

    def _on_delete_clicked(self) -> None:
        ids = self.selected_segment_ids()
        if ids:
            self.delete_requested.emit(ids)

    def _on_list_context_menu(self, pos) -> None:
        if self._segment_count <= 0:
            return
        ids = self.selected_segment_ids()
        menu = QMenu(self)
        act_sel = None
        if ids:
            lbl = (
                f"Delete {len(ids)} selected segments…"
                if len(ids) > 1
                else f"Delete '{ids[0]}'…"
            )
            act_sel = menu.addAction(lbl)
        if act_sel is not None:
            menu.addSeparator()
        act_all = menu.addAction(f"Delete all {self._segment_count} segments…")
        chosen = menu.exec(self.segment_list.viewport().mapToGlobal(pos))
        if chosen is not None:
            if chosen == act_sel and ids:
                self.delete_requested.emit(ids)
            elif chosen == act_all:
                self.delete_all_requested.emit()

    def eventFilter(self, obj, event) -> bool:  # type: ignore[override]
        if obj is self.segment_list and event.type() == QEvent.Type.KeyPress:
            if event.key() in {Qt.Key.Key_Delete, Qt.Key.Key_Backspace}:
                self._on_delete_clicked()
                return True
        return super().eventFilter(obj, event)

    @property
    def is_locked(self) -> bool:
        return self._is_locked

    @property
    def selected_segment_id(self) -> str | None:
        return self._selected_id

    def set_project_mode(self, mode: str) -> None:
        self._project_mode = str(mode)
        self._update_enabled_state()

    def set_roi_active(self, roi: RectI | None) -> None:
        if roi is not None:
            self.roi_btn.setText(f"ROI {roi.w}×{roi.h}")
            self.roi_clear_btn.setVisible(True)
        else:
            self.roi_btn.setText("Set ROI")
            self.roi_clear_btn.setVisible(False)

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
                item.setSizeHint(QSize(288, 52))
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

                self._syncing_opts = True
                try:
                    self.feather_check.setChecked(bool(selected_seg.feather.enabled))
                    self.feather_radius_spin.setValue(int(selected_seg.feather.radius_px))
                    self.margin_spin.setValue(int(selected_seg.context_margin_px))
                finally:
                    self._syncing_opts = False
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
        self.apply_btn.setText("Create rect" if self._selected_id is None else "Apply")

        has_sel = self._document_open and self._selected_id is not None
        self.kind_badge.setVisible(has_sel)

        show_lock = has_sel and self._is_locked
        self.lock_badge.setVisible(show_lock)
        self.duplicate_btn.setVisible(show_lock)
        self.duplicate_btn.setEnabled(show_lock)

        is_partition = self._project_mode == "partition"
        feather_allowed = has_sel and not is_partition
        self.feather_check.setEnabled(feather_allowed)
        self.feather_radius_spin.setEnabled(feather_allowed and self.feather_check.isChecked())
        if is_partition:
            self.feather_check.setToolTip("Never independently feather adjacent partition pieces.")
            self.feather_radius_spin.setToolTip(
                "Never independently feather adjacent partition pieces."
            )
        else:
            self.feather_check.setToolTip(
                "Opt-in patch-mode feather kept strictly inside the mask."
            )
        self.margin_spin.setEnabled(has_sel and not self._is_locked)

        self.snap_edges_check.setEnabled(self._document_open)
        self.roi_btn.setEnabled(self._document_open)
        self.min_size_spin.setEnabled(self._document_open)
        self.max_size_spin.setEnabled(self._document_open)

        can_move_up = (
            has_sel
            and self._segment_count > 1
            and 0 <= self._selected_z_index < (self._segment_count - 1)
        )
        can_move_down = has_sel and self._segment_count > 1 and self._selected_z_index > 0
        self.z_up_btn.setEnabled(can_move_up)
        self.z_down_btn.setEnabled(can_move_down)

        sel_ids = self.selected_segment_ids() if self._document_open else []
        self.delete_seg_btn.setEnabled(bool(sel_ids))
        self.delete_seg_btn.setText(
            f"Delete ({len(sel_ids)})" if len(sel_ids) > 1 else "Delete"
        )

        has_any_segs = self._document_open and self._segment_count > 0
        self.export_all_segments_btn.setEnabled(has_any_segs)
        self.delete_all_segs_btn.setEnabled(has_any_segs)
        if self._segment_count > 0:
            noun = "piece" if self._segment_count == 1 else "pieces"
            self.export_all_segments_btn.setText(f"Export all {self._segment_count} {noun}…")
        else:
            self.export_all_segments_btn.setText("Export all pieces…")

    def _on_feather_ui_changed(self) -> None:
        self._update_enabled_state()
        if self._syncing_opts or self._selected_id is None or self._project_mode == "partition":
            return
        self.feather_changed.emit(
            self._selected_id,
            bool(self.feather_check.isChecked()),
            int(self.feather_radius_spin.value()),
        )

    def _on_margin_ui_changed(self, value: int) -> None:
        if self._syncing_opts or self._selected_id is None or self._is_locked:
            return
        self.context_margin_changed.emit(self._selected_id, int(value))

    def _on_constraints_ui_changed(self) -> None:
        self.constraints_changed.emit(
            bool(self.snap_edges_check.isChecked()),
            int(self.min_size_spin.value()),
            int(self.max_size_spin.value()),
        )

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


class DeleteSegmentsDialog(QDialog):
    """Explicit choice dialog when deleting segment(s) or clearing an entire segment layout."""

    def __init__(
        self,
        *,
        total_count: int,
        replaced_ids: list[str],
        delete_all: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.choice: str | None = None  # "keep" | "discard" | None
        self.setWindowTitle(
            "Delete All Segments"
            if delete_all
            else "Delete Segment(s) with Replacement Edits"
        )
        self.setModal(True)
        self.setMinimumWidth(480)
        self.setStyleSheet(
            "QDialog { background: #181a1e; color: #e5e7eb; }"
            "QLabel { color: #d1d5db; font-size: 12px; }"
            "QPushButton { background: #292c34; color: #e5e7eb; border: 1px solid #383c47; "
            "border-radius: 5px; padding: 7px 12px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background: #333742; }"
            "QPushButton#keepBtn { background: #1d4ed8; color: #ffffff; border-color: #3b82f6; }"
            "QPushButton#discardBtn { background: #7f1d1d; color: #fecaca; border-color: #991b1b; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        ids_str = ", ".join(replaced_ids[:6])
        if len(replaced_ids) > 6:
            ids_str += f" (+{len(replaced_ids) - 6} more)"

        if delete_all and replaced_ids:
            msg_html = (
                f"You are deleting <b>all {total_count}</b> segment(s), including "
                f"<b>{len(replaced_ids)}</b> replaced segment(s) ({ids_str}).<br><br>"
                "Choose what to do with the replaced image edits "
                "(both options are undoable with Ctrl+Z):"
            )
            keep_label = "Delete segment layout only (keep edited/replaced image)"
            discard_label = "Delete segment layout & revert replaced segments to original"
        elif delete_all:
            msg_html = (
                f"Delete <b>all {total_count}</b> segment(s) from this layout?<br><br>"
                "The image itself will remain unchanged (undoable with Ctrl+Z)."
            )
            keep_label = ""
            discard_label = f"Delete all {total_count} segment(s) (keep image)"
        else:
            msg_html = (
                f"You are deleting <b>{total_count}</b> segment(s), including "
                f"<b>{len(replaced_ids)}</b> with replacement edits ({ids_str}).<br><br>"
                "Choose how to handle the replaced pixels (both options are undoable with Ctrl+Z "
                "and never erase pixels from the underlying image):"
            )
            keep_label = "Remove segment definition only (keep edited pixels)"
            discard_label = "Discard replacement edit & delete segment"

        msg = QLabel(msg_html)
        msg.setWordWrap(True)
        root.addWidget(msg)

        self.keep_btn = QPushButton(keep_label)
        self.keep_btn.setObjectName("keepBtn")
        self.keep_btn.clicked.connect(self._choose_keep)
        if keep_label:
            root.addWidget(self.keep_btn)
        else:
            self.keep_btn.setVisible(False)

        self.discard_btn = QPushButton(discard_label)
        self.discard_btn.setObjectName("discardBtn")
        self.discard_btn.clicked.connect(self._choose_discard)
        root.addWidget(self.discard_btn)

        cancel_row = QHBoxLayout()
        cancel_row.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        cancel_row.addWidget(self.cancel_btn)
        root.addLayout(cancel_row)

    def _choose_keep(self) -> None:
        self.choice = "keep"
        self.accept()

    def _choose_discard(self) -> None:
        self.choice = "discard"
        self.accept()
