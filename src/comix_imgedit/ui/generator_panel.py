"""Automatic layout generator dialog (Grid, Tile, Seeded BSP, Seeded Jigsaw)."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from comix_imgedit.contracts import RectI


class GeneratorDialog(QDialog):
    """Dark-theme dialog configuring deterministic partition layout generators."""

    MODES: tuple[tuple[str, str], ...] = (
        ("grid_rows_cols", "Grid (rows × cols)"),
        ("grid_tiles", "Grid (tile size)"),
        ("bsp_rects", "Seeded random rectangles (BSP)"),
        ("jigsaw_grid", "Seeded jigsaw grid"),
    )

    def __init__(
        self,
        canvas_w: int,
        canvas_h: int,
        *,
        active_roi: RectI | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Generate Partition Layout")
        self.resize(500, 355)
        self._canvas_w = max(1, int(canvas_w))
        self._canvas_h = max(1, int(canvas_h))
        self._active_roi = active_roi
        self._result_params: dict[str, Any] | None = None
        self._export_after: bool = False

        self.setStyleSheet(
            "QDialog { background: #181a1e; color: #e5e7eb; }"
            "QLabel { color: #d1d5db; font-size: 12px; }"
            "QFrame#genCard { background: #202228; border: 1px solid #30343e; "
            "border-radius: 6px; }"
            "QComboBox, QSpinBox, QDoubleSpinBox { background: #15171b; color: #f3f4f6; "
            "border: 1px solid #383c47; border-radius: 4px; padding: 4px 6px; font-size: 12px; }"
            "QCheckBox { color: #d1d5db; font-size: 12px; }"
            "QPushButton { background: #292c34; color: #e5e7eb; border: 1px solid #383c47; "
            "border-radius: 5px; padding: 6px 14px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background: #333742; }"
            "QPushButton#generateBtn { background: #2563eb; border-color: #3b82f6; "
            "color: #ffffff; }"
            "QPushButton#generateBtn:hover { background: #1d4ed8; }"
            "QPushButton#generateExportBtn { background: #059669; border-color: #10b981; "
            "color: #ffffff; }"
            "QPushButton#generateExportBtn:hover { background: #047857; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        hdr = QLabel("Partition Layout Generator")
        hdr.setStyleSheet("color: #f3f4f6; font-size: 15px; font-weight: 700;")
        root.addWidget(hdr)

        sub = QLabel(
            f"Generates a single ownership map on {self._canvas_w}×{self._canvas_h} px "
            "(zero gaps, zero overlaps). Partition pieces disable independent feathering."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet("color: #9ca3af; font-size: 11px;")
        root.addWidget(sub)

        mode_row = QHBoxLayout()
        mode_lbl = QLabel("Layout mode")
        self.mode_combo = QComboBox()
        for key, label in self.MODES:
            self.mode_combo.addItem(label, userData=key)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_row.addWidget(mode_lbl)
        mode_row.addWidget(self.mode_combo, stretch=1)
        root.addLayout(mode_row)

        card = QFrame()
        card.setObjectName("genCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 12, 12, 12)
        self.param_stack = QStackedWidget()

        # Page 0: Grid rows x cols
        p_grid = QWidget()
        f_grid = QFormLayout(p_grid)
        self.grid_rows_spin = QSpinBox()
        self.grid_rows_spin.setRange(1, max(1, self._canvas_h))
        self.grid_rows_spin.setValue(3)
        self.grid_cols_spin = QSpinBox()
        self.grid_cols_spin.setRange(1, max(1, self._canvas_w))
        self.grid_cols_spin.setValue(3)
        f_grid.addRow("Rows", self.grid_rows_spin)
        f_grid.addRow("Columns", self.grid_cols_spin)
        self.param_stack.addWidget(p_grid)

        # Page 1: Tile size
        p_tile = QWidget()
        f_tile = QFormLayout(p_tile)
        self.tile_w_spin = QSpinBox()
        self.tile_w_spin.setRange(1, self._canvas_w)
        self.tile_w_spin.setValue(min(300, self._canvas_w))
        self.tile_h_spin = QSpinBox()
        self.tile_h_spin.setRange(1, self._canvas_h)
        self.tile_h_spin.setValue(min(300, self._canvas_h))
        self.merge_remainder_check = QCheckBox("Merge remainder into previous tile")
        f_tile.addRow("Tile width (px)", self.tile_w_spin)
        f_tile.addRow("Tile height (px)", self.tile_h_spin)
        f_tile.addRow("", self.merge_remainder_check)
        self.param_stack.addWidget(p_tile)

        # Page 2: Seeded BSP
        p_bsp = QWidget()
        f_bsp = QFormLayout(p_bsp)
        self.bsp_count_spin = QSpinBox()
        self.bsp_count_spin.setRange(1, 512)
        self.bsp_count_spin.setValue(12)
        self.bsp_min_spin = QSpinBox()
        self.bsp_min_spin.setRange(4, min(self._canvas_w, self._canvas_h))
        self.bsp_min_spin.setValue(min(48, self._canvas_w, self._canvas_h))
        self.bsp_max_spin = QSpinBox()
        self.bsp_max_spin.setRange(0, max(self._canvas_w, self._canvas_h))
        self.bsp_max_spin.setSpecialValueText("Unbounded")
        self.bsp_max_spin.setValue(0)
        f_bsp.addRow("Target pieces", self.bsp_count_spin)
        f_bsp.addRow("Min size (px)", self.bsp_min_spin)
        f_bsp.addRow("Max size (px)", self.bsp_max_spin)
        self.param_stack.addWidget(p_bsp)

        # Page 3: Seeded Jigsaw
        p_jig = QWidget()
        f_jig = QFormLayout(p_jig)
        self.jig_rows_spin = QSpinBox()
        self.jig_rows_spin.setRange(1, max(1, self._canvas_h))
        self.jig_rows_spin.setValue(4)
        self.jig_cols_spin = QSpinBox()
        self.jig_cols_spin.setRange(1, max(1, self._canvas_w))
        self.jig_cols_spin.setValue(4)
        self.jig_tab_spin = QDoubleSpinBox()
        self.jig_tab_spin.setRange(0.0, 0.45)
        self.jig_tab_spin.setSingleStep(0.02)
        self.jig_tab_spin.setDecimals(2)
        self.jig_tab_spin.setValue(0.22)
        f_jig.addRow("Rows", self.jig_rows_spin)
        f_jig.addRow("Columns", self.jig_cols_spin)
        f_jig.addRow("Tab ratio", self.jig_tab_spin)
        self.param_stack.addWidget(p_jig)

        card_layout.addWidget(self.param_stack)
        root.addWidget(card)

        seed_row = QHBoxLayout()
        seed_lbl = QLabel("Seed (SplitMix64)")
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)
        self.seed_spin.setValue(20261220)
        seed_row.addWidget(seed_lbl)
        seed_row.addWidget(self.seed_spin, stretch=1)
        root.addLayout(seed_row)

        self.use_roi_check = QCheckBox("Restrict to active ROI")
        if active_roi is not None:
            self.use_roi_check.setText(
                f"Restrict to active ROI ({active_roi.x}, {active_roi.y}, "
                f"{active_roi.w}×{active_roi.h})"
            )
            self.use_roi_check.setChecked(True)
            self.use_roi_check.setEnabled(True)
        else:
            self.use_roi_check.setChecked(False)
            self.use_roi_check.setEnabled(False)
        root.addWidget(self.use_roi_check)

        root.addStretch(1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        self.generate_btn = QPushButton("Generate layout")
        self.generate_btn.setObjectName("generateBtn")
        self.generate_btn.setDefault(True)
        self.generate_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.generate_btn.clicked.connect(self._on_accept)
        self.generate_and_export_btn = QPushButton("Generate & Export All…")
        self.generate_and_export_btn.setObjectName("generateExportBtn")
        self.generate_and_export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.generate_and_export_btn.setToolTip(
            "Generate all tiles/segments and immediately export every piece PNG to a folder."
        )
        self.generate_and_export_btn.clicked.connect(self._on_accept_and_export)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.generate_btn)
        btn_row.addWidget(self.generate_and_export_btn)
        root.addLayout(btn_row)

        self._on_mode_changed(0)

    def set_mode(self, mode_key: str) -> None:
        for i in range(self.mode_combo.count()):
            if str(self.mode_combo.itemData(i)) == mode_key:
                self.mode_combo.setCurrentIndex(i)
                return

    def get_params(self) -> dict[str, Any]:
        mode = str(self.mode_combo.currentData())
        roi = self._active_roi if (self.use_roi_check.isChecked() and self._active_roi) else None
        if mode == "grid_rows_cols":
            return {
                "type": mode,
                "rows": int(self.grid_rows_spin.value()),
                "cols": int(self.grid_cols_spin.value()),
                "roi": roi,
            }
        if mode == "grid_tiles":
            return {
                "type": mode,
                "tile_w": int(self.tile_w_spin.value()),
                "tile_h": int(self.tile_h_spin.value()),
                "merge_remainder": bool(self.merge_remainder_check.isChecked()),
                "roi": roi,
            }
        if mode == "bsp_rects":
            max_v = int(self.bsp_max_spin.value())
            return {
                "type": mode,
                "target_pieces": int(self.bsp_count_spin.value()),
                "seed": int(self.seed_spin.value()),
                "min_size": int(self.bsp_min_spin.value()),
                "max_size": max_v if max_v > 0 else None,
                "roi": roi,
            }
        return {
            "type": mode,
            "rows": int(self.jig_rows_spin.value()),
            "cols": int(self.jig_cols_spin.value()),
            "seed": int(self.seed_spin.value()),
            "tab_ratio": float(self.jig_tab_spin.value()),
            "roi": roi,
        }

    def result_params(self) -> dict[str, Any] | None:
        return self._result_params

    def should_export_all(self) -> bool:
        return self._export_after

    def _on_mode_changed(self, idx: int) -> None:
        self.param_stack.setCurrentIndex(idx)
        mode = str(self.mode_combo.itemData(idx))
        self.seed_spin.setEnabled(mode in {"bsp_rects", "jigsaw_grid"})

    def _on_accept(self) -> None:
        self._export_after = False
        self._result_params = self.get_params()
        self.accept()

    def _on_accept_and_export(self) -> None:
        self._export_after = True
        self._result_params = self.get_params()
        self.accept()
