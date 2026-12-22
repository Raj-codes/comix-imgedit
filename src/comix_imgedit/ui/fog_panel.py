"""Dedicated Foreground Protection / Fog Mask inspector panel and background reimport dialog."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from comix_imgedit.contracts import FogMaskEntry, FogReimportStats
from comix_imgedit.ui.tool_icons import make_tool_icon


class FogPanelWidget(QWidget):
    """Right-hand panel for Foreground Protection / Fog Mask controls and round-trip actions."""

    brush_size_changed = Signal(int)
    morph_requested = Signal(int)
    auto_mask_requested = Signal(float)
    clear_mask_requested = Signal()
    fog_visibility_changed = Signal(bool)
    view_mode_changed = Signal(str)
    boundary_mode_changed = Signal(bool, int)
    export_masked_requested = Signal()
    edit_masked_krita_requested = Signal()
    reimport_bg_requested = Signal()
    resize_reimport_bg_requested = Signal()
    export_final_requested = Signal()
    # Multi-mask management signals
    add_mask_requested = Signal()
    mask_selected = Signal(str)
    mask_active_toggled = Signal(str, bool)
    rename_mask_requested = Signal(str, str)
    delete_mask_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(332)
        self.setMaximumWidth(376)

        self._document_open = False
        self._syncing = False
        self._selected_mask_id: str | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)
        scroll.setWidget(content)
        outer.addWidget(scroll)

        # Header
        hdr_row = QHBoxLayout()
        hdr = QLabel("FOG MASK · FOREGROUND PROTECTION")
        hdr.setStyleSheet(
            "color: #93c5fd; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;"
        )
        hdr_row.addWidget(hdr)
        hdr_row.addStretch(1)
        self.bg_status_chip = QLabel("No edited BG")
        self.bg_status_chip.setStyleSheet(
            "background: #242730; color: #9ca3af; border: 1px solid #383c47; "
            "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 600;"
        )
        hdr_row.addWidget(self.bg_status_chip)
        root.addLayout(hdr_row)

        # 0. Multiple Independent Fog Masks card
        masks_box = self._make_card("fogMasksListBox")
        ml = QVBoxLayout(masks_box)
        ml.setContentsMargins(10, 8, 10, 8)
        ml.setSpacing(5)

        m_hdr_row = QHBoxLayout()
        m_hdr_row.setSpacing(4)
        m_lbl = QLabel("FOG MASKS")
        m_lbl.setStyleSheet("color: #9ca3af; font-size: 10px; font-weight: 700;")
        self.mask_count_lbl = QLabel("0")
        self.mask_count_lbl.setStyleSheet(
            "background: #282b33; color: #93c5fd; border-radius: 4px; "
            "padding: 0px 5px; font-size: 10px; font-weight: 600;"
        )
        self.add_mask_btn = QPushButton("+ New")
        self.add_mask_btn.setStyleSheet("padding: 2px 7px; font-size: 11px;")
        self.add_mask_btn.setToolTip("Create a new independent fog mask (Fog 1, Fog 2, ...)")
        self.add_mask_btn.clicked.connect(self.add_mask_requested.emit)

        self.rename_mask_btn = QPushButton("Rename")
        self.rename_mask_btn.setStyleSheet("padding: 2px 7px; font-size: 11px;")
        self.rename_mask_btn.clicked.connect(self._on_rename_mask_clicked)

        self.delete_mask_btn = QPushButton("Delete")
        self.delete_mask_btn.setStyleSheet(
            "QPushButton { padding: 2px 7px; font-size: 11px; color: #fca5a5; }"
            "QPushButton:hover:enabled { background: #4c1d22; border-color: #991b1b; }"
        )
        self.delete_mask_btn.clicked.connect(self._on_delete_mask_clicked)

        m_hdr_row.addWidget(m_lbl)
        m_hdr_row.addWidget(self.mask_count_lbl)
        m_hdr_row.addStretch(1)
        m_hdr_row.addWidget(self.add_mask_btn)
        m_hdr_row.addWidget(self.rename_mask_btn)
        m_hdr_row.addWidget(self.delete_mask_btn)
        ml.addLayout(m_hdr_row)

        self.mask_list = QListWidget()
        self.mask_list.setObjectName("fogMaskList")
        self.mask_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.mask_list.setFixedHeight(98)
        self.mask_list.setStyleSheet(
            "QListWidget { background: #16181c; border: 1px solid #2d3039; "
            "border-radius: 4px; font-size: 11px; color: #e5e7eb; }"
            "QListWidget::item { padding: 3px 4px; }"
            "QListWidget::item:selected { background: #243047; color: #ffffff; }"
        )
        self.mask_list.currentItemChanged.connect(self._on_mask_current_changed)
        self.mask_list.itemChanged.connect(self._on_mask_item_checked)
        self.mask_list.itemDoubleClicked.connect(lambda _it: self._on_rename_mask_clicked())
        ml.addWidget(self.mask_list)
        root.addWidget(masks_box)

        # 1. Brush / Stamp size card
        size_box = self._make_card("fogSizeBox")
        size_layout = QVBoxLayout(size_box)
        size_layout.setContentsMargins(10, 8, 10, 8)
        size_layout.setSpacing(6)

        size_hdr = QHBoxLayout()
        s_lbl = QLabel("BRUSH / STAMP RADIUS")
        s_lbl.setStyleSheet("color: #9ca3af; font-size: 10px; font-weight: 700;")
        self.brush_size_spin = QSpinBox()
        self.brush_size_spin.setRange(1, 250)
        self.brush_size_spin.setValue(28)
        self.brush_size_spin.setSuffix(" px")
        size_hdr.addWidget(s_lbl)
        size_hdr.addStretch(1)
        size_hdr.addWidget(self.brush_size_spin)
        size_layout.addLayout(size_hdr)

        self.brush_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.brush_size_slider.setRange(1, 250)
        self.brush_size_slider.setValue(28)
        size_layout.addWidget(self.brush_size_slider)

        self.brush_size_spin.valueChanged.connect(self._on_size_spin_changed)
        self.brush_size_slider.valueChanged.connect(self._on_size_slider_changed)

        self.stats_label = QLabel("Protected: 0 px (0.0%) · [ / ] resize")
        self.stats_label.setStyleSheet("color: #cbd5e1; font-size: 11px; font-weight: 500;")
        size_layout.addWidget(self.stats_label)
        root.addWidget(size_box)

        # 2. Refinement & Auto-Mask card
        ref_box = self._make_card("fogRefineBox")
        ref_layout = QVBoxLayout(ref_box)
        ref_layout.setContentsMargins(10, 8, 10, 8)
        ref_layout.setSpacing(6)

        ref_lbl = QLabel("MASK REFINEMENT")
        ref_lbl.setStyleSheet("color: #9ca3af; font-size: 10px; font-weight: 700;")
        ref_layout.addWidget(ref_lbl)

        morph_row = QHBoxLayout()
        morph_row.setSpacing(6)
        self.morph_step_spin = QSpinBox()
        self.morph_step_spin.setRange(1, 64)
        self.morph_step_spin.setValue(4)
        self.morph_step_spin.setSuffix(" px")
        self.expand_btn = QPushButton("Expand +")
        self.expand_btn.setIcon(make_tool_icon("expand", size=14))
        self.expand_btn.setIconSize(QSize(14, 14))
        self.contract_btn = QPushButton("Contract −")
        self.contract_btn.setIcon(make_tool_icon("contract", size=14))
        self.contract_btn.setIconSize(QSize(14, 14))
        self.expand_btn.clicked.connect(
            lambda: self.morph_requested.emit(int(self.morph_step_spin.value()))
        )
        self.contract_btn.clicked.connect(
            lambda: self.morph_requested.emit(-int(self.morph_step_spin.value()))
        )
        morph_row.addWidget(self.morph_step_spin)
        morph_row.addWidget(self.expand_btn, stretch=1)
        morph_row.addWidget(self.contract_btn, stretch=1)
        ref_layout.addLayout(morph_row)

        auto_row = QHBoxLayout()
        auto_row.setSpacing(6)
        self.auto_mask_btn = QPushButton("Auto-mask subject")
        self.auto_mask_btn.setIcon(make_tool_icon("auto_mask", size=14))
        self.auto_mask_btn.setIconSize(QSize(14, 14))
        self.auto_mask_btn.setToolTip(
            "Offline border-contrast subject heuristic (no cloud/model downloads). "
            "Refine fine hair or translucent edges manually with Brush & Eraser."
        )
        self.auto_mask_btn.clicked.connect(self._on_auto_mask_clicked)
        self.sensitivity_spin = QSpinBox()
        self.sensitivity_spin.setRange(5, 95)
        self.sensitivity_spin.setValue(50)
        self.sensitivity_spin.setSuffix("%")
        self.sensitivity_spin.setToolTip("Auto-mask sensitivity (higher = larger subject)")
        self.clear_mask_btn = QPushButton("Clear")
        self.clear_mask_btn.setIcon(make_tool_icon("clear", size=14))
        self.clear_mask_btn.setIconSize(QSize(14, 14))
        self.clear_mask_btn.clicked.connect(self.clear_mask_requested.emit)
        auto_row.addWidget(self.auto_mask_btn, stretch=1)
        auto_row.addWidget(self.sensitivity_spin)
        auto_row.addWidget(self.clear_mask_btn)
        ref_layout.addLayout(auto_row)

        auto_note = QLabel(
            "Offline contrast heuristic; refine fine hair & soft edges with Brush/Eraser."
        )
        auto_note.setWordWrap(True)
        auto_note.setStyleSheet("color: #7c8596; font-size: 10px;")
        ref_layout.addWidget(auto_note)
        root.addWidget(ref_box)

        # 3. Preview & Visibility card
        prev_box = self._make_card("fogPreviewBox")
        prev_layout = QVBoxLayout(prev_box)
        prev_layout.setContentsMargins(10, 8, 10, 8)
        prev_layout.setSpacing(6)

        vis_row = QHBoxLayout()
        vis_lbl = QLabel("DISPLAY & PREVIEW")
        vis_lbl.setStyleSheet("color: #9ca3af; font-size: 10px; font-weight: 700;")
        self.show_fog_check = QCheckBox("Show Fog")
        self.show_fog_check.setChecked(True)
        self.show_fog_check.setStyleSheet("color: #e5e7eb; font-size: 11px; font-weight: 600;")
        self.show_fog_check.toggled.connect(self._on_show_fog_toggled)
        vis_row.addWidget(vis_lbl)
        vis_row.addStretch(1)
        vis_row.addWidget(self.show_fog_check)
        prev_layout.addLayout(vis_row)

        self.view_mode_group = QButtonGroup(self)
        self.view_mode_group.setExclusive(True)

        row_a = QHBoxLayout()
        row_a.setSpacing(5)
        self.view_fog_btn = QPushButton("Fog Preview")
        self.view_export_btn = QPushButton("Opaque Export")
        self.view_fog_btn.setToolTip(
            "Translucent frosted white veil + cyan contour (mask-editing preview)."
        )
        self.view_export_btn.setToolTip(
            "Exact solid white (255,255,255,255) preview of the exported masked PNG."
        )
        row_a.addWidget(self.view_fog_btn, stretch=1)
        row_a.addWidget(self.view_export_btn, stretch=1)

        row_b = QHBoxLayout()
        row_b.setSpacing(5)
        self.view_original_btn = QPushButton("Original")
        self.view_reconstructed_btn = QPushButton("Reconstructed")
        self.view_original_btn.setToolTip("Show the untouched immutable original image.")
        self.view_reconstructed_btn.setToolTip(
            "Show protected original foreground over reimported edited background (fog off)."
        )
        row_b.addWidget(self.view_original_btn, stretch=1)
        row_b.addWidget(self.view_reconstructed_btn, stretch=1)

        for btn, mode_key in (
            (self.view_fog_btn, "fog_preview"),
            (self.view_export_btn, "export_preview"),
            (self.view_original_btn, "original"),
            (self.view_reconstructed_btn, "reconstructed"),
        ):
            btn.setCheckable(True)
            btn.setProperty("fogViewMode", mode_key)
            btn.clicked.connect(lambda _chk, m=mode_key: self._on_view_mode_clicked(m))
            self.view_mode_group.addButton(btn)
        self.view_fog_btn.setChecked(True)

        prev_layout.addLayout(row_a)
        prev_layout.addLayout(row_b)

        self.mode_hint_label = QLabel(
            "Editing preview: frosted veil (export writes solid opaque white)."
        )
        self.mode_hint_label.setWordWrap(True)
        self.mode_hint_label.setStyleSheet("color: #93c5fd; font-size: 10px;")
        prev_layout.addWidget(self.mode_hint_label)
        root.addWidget(prev_box)

        # 4. Boundary Preservation vs Blending card
        blend_box = self._make_card("fogBlendBox")
        blend_layout = QVBoxLayout(blend_box)
        blend_layout.setContentsMargins(10, 8, 10, 8)
        blend_layout.setSpacing(5)

        b_lbl = QLabel("RECONSTRUCTION BOUNDARY")
        b_lbl.setStyleSheet("color: #9ca3af; font-size: 10px; font-weight: 700;")
        blend_layout.addWidget(b_lbl)

        self.exact_mode_radio = QRadioButton("Exact preservation (pixel-identical)")
        self.exact_mode_radio.setChecked(True)
        self.exact_mode_radio.setStyleSheet("color: #e5e7eb; font-size: 11px;")

        blend_row = QHBoxLayout()
        self.blend_mode_radio = QRadioButton("Boundary blend")
        self.blend_mode_radio.setStyleSheet("color: #e5e7eb; font-size: 11px;")
        self.blend_radius_spin = QSpinBox()
        self.blend_radius_spin.setRange(1, 24)
        self.blend_radius_spin.setValue(3)
        self.blend_radius_spin.setSuffix(" px")
        self.blend_radius_spin.setEnabled(False)
        blend_row.addWidget(self.blend_mode_radio)
        blend_row.addStretch(1)
        blend_row.addWidget(self.blend_radius_spin)

        self.exact_mode_radio.toggled.connect(self._on_boundary_ui_changed)
        self.blend_mode_radio.toggled.connect(self._on_boundary_ui_changed)
        self.blend_radius_spin.valueChanged.connect(self._on_boundary_ui_changed)

        blend_layout.addWidget(self.exact_mode_radio)
        blend_layout.addLayout(blend_row)
        root.addWidget(blend_box)

        # 5. Round-trip workflow actions card
        act_box = self._make_card("fogActionsBox")
        act_layout = QVBoxLayout(act_box)
        act_layout.setContentsMargins(10, 8, 10, 8)
        act_layout.setSpacing(6)

        act_lbl = QLabel("BACKGROUND ROUND-TRIP")
        act_lbl.setStyleSheet("color: #9ca3af; font-size: 10px; font-weight: 700;")
        act_layout.addWidget(act_lbl)

        scope_row = QHBoxLayout()
        scope_row.setSpacing(6)
        sc_lbl = QLabel("Export masks:")
        sc_lbl.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.export_scope_combo = QComboBox()
        self.export_scope_combo.setStyleSheet(
            "QComboBox { background: #17191d; color: #f3f4f6; border: 1px solid #343842; "
            "border-radius: 4px; padding: 3px 6px; font-size: 11px; }"
            "QComboBox QAbstractItemView { background: #1c1f26; color: #f3f4f6; "
            "selection-background-color: #2563eb; }"
        )
        self.export_scope_combo.addItem("All active masks", "active")
        self.export_scope_combo.addItem("Selected mask only", "selected")
        self.export_scope_combo.addItem("Highlighted masks in list", "multi")
        scope_row.addWidget(sc_lbl)
        scope_row.addWidget(self.export_scope_combo, stretch=1)
        act_layout.addLayout(scope_row)

        self.export_masked_btn = QPushButton("1. Export opaque-white masked PNG")
        self.edit_masked_krita_btn = QPushButton("Edit masked PNG in Krita")
        self.reimport_bg_btn = QPushButton("2. Reimport edited background…")
        self.resize_reimport_bg_btn = QPushButton("Resize & Reimport background…")
        self.resize_reimport_bg_btn.setToolTip(
            "Open an externally edited background in Segment Resizer to resize it "
            "to exact canvas dimensions before applying."
        )
        self.export_final_btn = QPushButton("3. Export final reconstructed PNG")
        self.export_final_btn.setStyleSheet(
            "QPushButton { background: #1d4ed8; color: #ffffff; border-color: #3b82f6; }"
            "QPushButton:hover:enabled { background: #1e40af; }"
            "QPushButton:disabled { background: #212329; color: #636875; border-color: #2b2e36; }"
        )

        self.export_masked_btn.clicked.connect(self.export_masked_requested.emit)
        self.edit_masked_krita_btn.clicked.connect(self.edit_masked_krita_requested.emit)
        self.reimport_bg_btn.clicked.connect(self.reimport_bg_requested.emit)
        self.resize_reimport_bg_btn.clicked.connect(self.resize_reimport_bg_requested.emit)
        self.export_final_btn.clicked.connect(self.export_final_requested.emit)

        act_layout.addWidget(self.export_masked_btn)
        act_layout.addWidget(self.edit_masked_krita_btn)
        act_layout.addWidget(self.reimport_bg_btn)
        act_layout.addWidget(self.resize_reimport_bg_btn)
        act_layout.addWidget(self.export_final_btn)
        root.addWidget(act_box)

        root.addStretch(1)
        self._update_enabled()

    @staticmethod
    def _make_card(obj_name: str) -> QFrame:
        box = QFrame()
        box.setObjectName(obj_name)
        box.setStyleSheet(
            f"QFrame#{obj_name} {{ background: #202228; border: 1px solid #30343e; "
            f"border-radius: 6px; }}"
        )
        return box

    def set_document_open(self, is_open: bool) -> None:
        self._document_open = bool(is_open)
        self._update_enabled()

    def sync_state(
        self,
        *,
        protected_px: int,
        total_px: int,
        has_edited_bg: bool,
        fog_visible: bool,
        view_mode: str,
        blend_enabled: bool,
        blend_radius_px: int,
    ) -> None:
        pct = (100.0 * protected_px / total_px) if total_px > 0 else 0.0
        self.stats_label.setText(f"Protected: {protected_px:,} px ({pct:.1f}%) · [ / ] resize")
        if has_edited_bg:
            self.bg_status_chip.setText("Edited BG loaded")
            self.bg_status_chip.setStyleSheet(
                "background: #112e26; color: #6ee7b7; border: 1px solid #1e5c4a; "
                "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 600;"
            )
        else:
            self.bg_status_chip.setText("No edited BG")
            self.bg_status_chip.setStyleSheet(
                "background: #242730; color: #9ca3af; border: 1px solid #383c47; "
                "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 600;"
            )

        self._syncing = True
        try:
            self.show_fog_check.setChecked(bool(fog_visible))
            btn_map = {
                "fog_preview": self.view_fog_btn,
                "export_preview": self.view_export_btn,
                "original": self.view_original_btn,
                "reconstructed": self.view_reconstructed_btn,
            }
            btn_map.get(view_mode, self.view_fog_btn).setChecked(True)
            self._update_mode_hint(view_mode, fog_visible)
            if blend_enabled:
                self.blend_mode_radio.setChecked(True)
                self.blend_radius_spin.setValue(max(1, int(blend_radius_px)))
            else:
                self.exact_mode_radio.setChecked(True)
            self.blend_radius_spin.setEnabled(self._document_open and bool(blend_enabled))
        finally:
            self._syncing = False

    def _update_mode_hint(self, view_mode: str, fog_visible: bool) -> None:
        if not fog_visible and view_mode in ("fog_preview", "export_preview"):
            self.mode_hint_label.setText("Fog hidden — showing original foreground on active BG.")
        elif view_mode == "export_preview":
            self.mode_hint_label.setText(
                "Opaque Export preview: exact solid white (255,255,255,255) written on export."
            )
        elif view_mode == "original":
            self.mode_hint_label.setText("Immutable original raster (all edits hidden).")
        elif view_mode == "reconstructed":
            self.mode_hint_label.setText(
                "Final reconstruction: protected original foreground + edited background."
            )
        else:
            self.mode_hint_label.setText(
                "Editing preview: frosted veil + cyan outline (export writes solid opaque white)."
            )

    def export_scope(self) -> str:
        return str(self.export_scope_combo.currentData() or "active")

    def highlighted_mask_ids(self) -> list[str]:
        out: list[str] = []
        for item in self.mask_list.selectedItems():
            mid = item.data(Qt.ItemDataRole.UserRole)
            if mid:
                out.append(str(mid))
        return out

    def sync_mask_list(
        self,
        entries: list[FogMaskEntry],
        selected_id: str | None,
    ) -> None:
        self._selected_mask_id = selected_id
        self.mask_count_lbl.setText(str(len(entries)))
        prev_highlighted = set(self.highlighted_mask_ids())
        self._syncing = True
        try:
            self.mask_list.clear()
            sel_row = -1
            for idx, entry in enumerate(entries):
                suffix = "" if entry.active else " · Inactive"
                label = f"{entry.name} ({entry.area_px:,} px{suffix})"
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, entry.id)
                item.setFlags(
                    item.flags()
                    | Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsEnabled
                )
                item.setCheckState(
                    Qt.CheckState.Checked if entry.active else Qt.CheckState.Unchecked
                )
                self.mask_list.addItem(item)
                if entry.id == selected_id:
                    sel_row = idx
                if entry.id in prev_highlighted:
                    item.setSelected(True)
            if sel_row >= 0:
                self.mask_list.setCurrentRow(sel_row)
                if not prev_highlighted:
                    cur_it = self.mask_list.item(sel_row)
                    if cur_it is not None:
                        cur_it.setSelected(True)
        finally:
            self._syncing = False
        self._update_enabled()

    def _on_mask_current_changed(
        self,
        current: QListWidgetItem | None,
        _previous: QListWidgetItem | None,
    ) -> None:
        if self._syncing or current is None:
            return
        mid = current.data(Qt.ItemDataRole.UserRole)
        if mid and str(mid) != self._selected_mask_id:
            self._selected_mask_id = str(mid)
            self.mask_selected.emit(str(mid))

    def _on_mask_item_checked(self, item: QListWidgetItem) -> None:
        if self._syncing:
            return
        mid = item.data(Qt.ItemDataRole.UserRole)
        if mid:
            is_active = item.checkState() == Qt.CheckState.Checked
            self.mask_active_toggled.emit(str(mid), is_active)

    def _on_rename_mask_clicked(self) -> None:
        cur = self.mask_list.currentItem()
        if cur is None:
            return
        mid = str(cur.data(Qt.ItemDataRole.UserRole) or "")
        if not mid:
            return
        old_label = cur.text().split(" (", 1)[0]
        new_name, ok = QInputDialog.getText(
            self, "Rename Fog Mask", "Mask name:", text=old_label
        )
        if ok and new_name.strip():
            self.rename_mask_requested.emit(mid, new_name.strip())

    def _on_delete_mask_clicked(self) -> None:
        cur = self.mask_list.currentItem()
        if cur is None:
            return
        mid = str(cur.data(Qt.ItemDataRole.UserRole) or "")
        if mid:
            self.delete_mask_requested.emit(mid)

    def _update_enabled(self) -> None:
        o = self._document_open
        has_mask = o and self.mask_list.count() > 0
        for w in (
            self.add_mask_btn,
            self.mask_list,
            self.brush_size_spin,
            self.brush_size_slider,
            self.morph_step_spin,
            self.expand_btn,
            self.contract_btn,
            self.auto_mask_btn,
            self.sensitivity_spin,
            self.clear_mask_btn,
            self.show_fog_check,
            self.view_fog_btn,
            self.view_export_btn,
            self.view_original_btn,
            self.view_reconstructed_btn,
            self.exact_mode_radio,
            self.blend_mode_radio,
            self.export_scope_combo,
            self.export_masked_btn,
            self.edit_masked_krita_btn,
            self.reimport_bg_btn,
            self.resize_reimport_bg_btn,
            self.export_final_btn,
        ):
            w.setEnabled(o)
        self.rename_mask_btn.setEnabled(has_mask)
        self.delete_mask_btn.setEnabled(has_mask)
        self.blend_radius_spin.setEnabled(o and self.blend_mode_radio.isChecked())

    def _on_size_spin_changed(self, value: int) -> None:
        self.brush_size_slider.blockSignals(True)
        self.brush_size_slider.setValue(value)
        self.brush_size_slider.blockSignals(False)
        self.brush_size_changed.emit(int(value))

    def _on_size_slider_changed(self, value: int) -> None:
        self.brush_size_spin.blockSignals(True)
        self.brush_size_spin.setValue(value)
        self.brush_size_spin.blockSignals(False)
        self.brush_size_changed.emit(int(value))

    def _on_auto_mask_clicked(self) -> None:
        self.auto_mask_requested.emit(float(self.sensitivity_spin.value()) / 100.0)

    def _on_show_fog_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self.fog_visibility_changed.emit(bool(checked))

    def _on_view_mode_clicked(self, mode_key: str) -> None:
        if self._syncing:
            return
        self._update_mode_hint(mode_key, self.show_fog_check.isChecked())
        self.view_mode_changed.emit(mode_key)

    def _on_boundary_ui_changed(self) -> None:
        self.blend_radius_spin.setEnabled(self._document_open and self.blend_mode_radio.isChecked())
        if self._syncing:
            return
        enabled = self.blend_mode_radio.isChecked()
        radius = int(self.blend_radius_spin.value()) if enabled else 0
        self.boundary_mode_changed.emit(enabled, radius)


def _rgba_to_pixmap(arr: np.ndarray, max_w: int = 640, max_h: int = 520) -> QPixmap:
    c = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = c.shape[:2]
    qimg = QImage(c.data, w, h, int(c.strides[0]), QImage.Format.Format_RGBA8888)
    pm = QPixmap.fromImage(qimg.copy())
    return pm.scaled(
        max_w,
        max_h,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


class FogReimportDialog(QDialog):
    """Modal visual verification dialog before applying a reimported edited background."""

    def __init__(
        self,
        *,
        before_raster: np.ndarray,
        after_raster: np.ndarray,
        stats: FogReimportStats,
        source_name: str,
        blend_enabled: bool,
        blend_radius_px: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Reimport Edited Background — {source_name}")
        self.resize(980, 640)
        self.setStyleSheet(
            "QDialog { background: #181a1e; color: #e5e7eb; }"
            "QLabel { color: #d1d5db; font-size: 12px; }"
            "QPushButton { background: #292c34; color: #e5e7eb; border: 1px solid #383c47; "
            "border-radius: 5px; padding: 6px 14px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background: #333742; }"
            "QPushButton:checked { background: #2563eb; color: #ffffff; border-color: #3b82f6; }"
            "QPushButton#applyBtn { background: #2563eb; color: #ffffff; border-color: #3b82f6; }"
        )

        self._before = np.ascontiguousarray(before_raster, dtype=np.uint8)
        self._after = np.ascontiguousarray(after_raster, dtype=np.uint8)
        self._diff = self._compose_diff_overlay(self._after, stats.diff_heatmap)
        self._mode = "after"

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        top = QHBoxLayout()
        self.btn_after = QPushButton("Reconstructed (After)")
        self.btn_before = QPushButton("Before (Tab)")
        self.btn_diff = QPushButton("Diff Heatmap")
        for b, m in (
            (self.btn_after, "after"),
            (self.btn_before, "before"),
            (self.btn_diff, "diff"),
        ):
            b.setCheckable(True)
            b.clicked.connect(lambda _c, mode=m: self.set_preview_mode(mode))
            top.addWidget(b)
        self.btn_after.setChecked(True)
        top.addStretch(1)
        root.addLayout(top)

        body = QHBoxLayout()
        body.setSpacing(14)

        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(600, 480)
        self.preview_label.setStyleSheet(
            "background: #121418; border: 1px solid #2e323b; border-radius: 6px;"
        )
        body.addWidget(self.preview_label, stretch=1)

        side = QFrame()
        side.setFixedWidth(290)
        side.setStyleSheet(
            "QFrame { background: #202228; border: 1px solid #30343e; border-radius: 6px; }"
        )
        sl = QVBoxLayout(side)
        sl.setContentsMargins(12, 12, 12, 12)
        sl.setSpacing(8)

        title = QLabel("REIMPORT VALIDATION")
        title.setStyleSheet("color: #9ca3af; font-size: 11px; font-weight: 700;")
        sl.addWidget(title)

        mode_str = (
            f"Boundary blend ({blend_radius_px} px)"
            if blend_enabled and blend_radius_px > 0
            else "Exact preservation (pixel-identical)"
        )
        lines = [
            f"<b>Dimensions:</b> {stats.width}×{stats.height} px (OK)",
            f"<b>Mode:</b> {mode_str}",
            f"<b>Edited background px:</b> "
            f"{stats.changed_background_px:,} / {stats.background_px:,}",
            f"<b>Protected FG px:</b> {stats.protected_px:,} (preserved)",
            f"<b>Ignored edits inside FG:</b> {stats.changed_protected_px:,} px",
            f"<b>ICC profile:</b> {'Match' if stats.profile_match else 'Mismatch (assigned)'}",
        ]
        for ln in lines:
            lbl = QLabel(ln)
            lbl.setWordWrap(True)
            sl.addWidget(lbl)

        legend = QLabel(
            "Diff legend: Green = permitted background edit · Amber = inside protected mask "
            "(restored from original)."
        )
        legend.setWordWrap(True)
        legend.setStyleSheet("color: #9ca3af; font-size: 11px;")
        sl.addWidget(legend)

        if stats.warnings:
            warn_lbl = QLabel("Warnings:\n• " + "\n• ".join(stats.warnings))
            warn_lbl.setWordWrap(True)
            warn_lbl.setStyleSheet("color: #fcd34d; font-size: 11px;")
            sl.addWidget(warn_lbl)

        sl.addStretch(1)
        body.addWidget(side)
        root.addLayout(body, stretch=1)

        btns = QHBoxLayout()
        btns.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        self.apply_btn = QPushButton("Apply background")
        self.apply_btn.setObjectName("applyBtn")
        self.apply_btn.setDefault(True)
        self.apply_btn.clicked.connect(self.accept)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.apply_btn)
        root.addLayout(btns)

        QShortcut(QKeySequence(Qt.Key.Key_Tab), self, activated=self._toggle_ab)
        self.set_preview_mode("after")

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Tab:
            self._toggle_ab()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusNextPrevChild(self, _next: bool) -> bool:
        return False

    @staticmethod
    def _compose_diff_overlay(base: np.ndarray, heatmap: np.ndarray | None) -> np.ndarray:
        if heatmap is None:
            return base
        out = base.astype(np.float32)
        ha = (heatmap[..., 3:4].astype(np.float32)) / 255.0
        out[..., :3] = out[..., :3] * (1.0 - ha) + heatmap[..., :3].astype(np.float32) * ha
        return np.ascontiguousarray(np.clip(out, 0.0, 255.0).astype(np.uint8))

    def set_preview_mode(self, mode: str) -> None:
        self._mode = mode
        self.btn_after.setChecked(mode == "after")
        self.btn_before.setChecked(mode == "before")
        self.btn_diff.setChecked(mode == "diff")
        arr = {"before": self._before, "after": self._after, "diff": self._diff}.get(
            mode, self._after
        )
        pm = _rgba_to_pixmap(arr)
        # Render subtle checkerboard backing in case image has transparency
        bg = QPixmap(pm.size())
        bg.fill(QColor("#1e2026"))
        p = QPainter(bg)
        p.drawPixmap(0, 0, pm)
        p.end()
        self.preview_label.setPixmap(bg)

    def _toggle_ab(self) -> None:
        self.set_preview_mode("before" if self._mode != "before" else "after")
