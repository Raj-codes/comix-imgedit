"""Dedicated Obfuscate / Reverse (Transform & Scramble) tab widget for Comix Fix."""

from __future__ import annotations

import math
import os
import secrets
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from comix_imgedit.contracts import CanonicalRaster, ComixError
from comix_imgedit.core.obfuscate import (
    ChannelPermutation,
    ColorSwitchMode,
    ObfuscateConfig,
    forward_obfuscate,
    inverse_channel_permutation,
    reverse_obfuscate,
)
from comix_imgedit.ui.tool_icons import make_tool_icon
from comix_imgedit.ui.viewport import SUPPORTED_DROP_EXTS


def _make_checker_brush(tile_px: int = 10) -> QBrush:
    pm = QPixmap(tile_px * 2, tile_px * 2)
    pm.fill(QColor("#1e2026"))
    p = QPainter(pm)
    p.fillRect(0, 0, tile_px, tile_px, QColor("#2a2d35"))
    p.fillRect(tile_px, tile_px, tile_px, tile_px, QColor("#2a2d35"))
    p.end()
    return QBrush(pm)


def _rgba_to_qimage_copy(arr: np.ndarray) -> QImage:
    c = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = c.shape[:2]
    return QImage(c.data, w, h, int(c.strides[0]), QImage.Format.Format_RGBA8888).copy()


class _ObfuscatePreviewCanvas(QWidget):
    """High-contrast preview canvas with checkerboard backing and drag-and-drop image load."""

    file_dropped = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumSize(420, 320)
        self._checker = _make_checker_brush(10)
        self._in_qimg: QImage | None = None
        self._out_qimg: QImage | None = None
        self._in_label = ""
        self._out_label = ""
        self._side_by_side = False

    def set_images(
        self,
        inp: np.ndarray | None,
        out: np.ndarray | None,
        *,
        in_label: str = "",
        out_label: str = "",
    ) -> None:
        self._in_qimg = _rgba_to_qimage_copy(inp) if inp is not None else None
        self._out_qimg = _rgba_to_qimage_copy(out) if out is not None else None
        self._in_label = in_label
        self._out_label = out_label
        self.update()

    def set_side_by_side(self, enabled: bool) -> None:
        self._side_by_side = bool(enabled)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.fillRect(event.rect(), QColor("#14161a"))

        if self._out_qimg is None:
            card = QRectF(
                max(24.0, (self.width() - 440.0) * 0.5),
                max(24.0, (self.height() - 180.0) * 0.5),
                min(440.0, self.width() - 48.0),
                min(180.0, self.height() - 48.0),
            )
            p.setPen(QPen(QColor("#383d48"), 2.0, Qt.PenStyle.DashLine))
            p.setBrush(QColor("#1c1f25"))
            p.drawRoundedRect(card, 10.0, 10.0)
            p.setPen(QColor("#cbd5e1"))
            p.drawText(
                card,
                Qt.AlignmentFlag.AlignCenter,
                "Open a main canvas image, or drop / load an external PNG here\n"
                "to apply lossless Forward obfuscation or Reverse restoration.",
            )
            p.end()
            return

        pad = 22.0
        if self._side_by_side and self._in_qimg is not None:
            gap = 16.0
            pane_w = max(80.0, (self.width() - 2.0 * pad - gap) * 0.5)
            pane_h = max(80.0, self.height() - 2.0 * pad - 24.0)
            left_box = QRectF(pad, pad + 20.0, pane_w, pane_h)
            right_box = QRectF(pad + pane_w + gap, pad + 20.0, pane_w, pane_h)
            self._paint_pane(p, left_box, self._in_qimg, self._in_label)
            self._paint_pane(p, right_box, self._out_qimg, self._out_label)
        else:
            box = QRectF(
                pad,
                pad + 20.0,
                self.width() - 2.0 * pad,
                self.height() - 2.0 * pad - 24.0,
            )
            self._paint_pane(p, box, self._out_qimg, self._out_label)
        p.end()

    def _paint_pane(self, p: QPainter, bounds: QRectF, img: QImage, caption: str) -> None:
        iw = max(1, img.width())
        ih = max(1, img.height())
        scale = min(bounds.width() / iw, bounds.height() / ih)
        scale = min(scale, 16.0)
        dw = max(1.0, iw * scale)
        dh = max(1.0, ih * scale)
        dx = bounds.left() + (bounds.width() - dw) * 0.5
        dy = bounds.top() + (bounds.height() - dh) * 0.5
        dest = QRectF(math.floor(dx), math.floor(dy), math.ceil(dw), math.ceil(dh))

        cap_rect = QRectF(bounds.left(), bounds.top() - 20.0, bounds.width(), 18.0)
        p.setPen(QColor("#94a3b8"))
        p.drawText(cap_rect, Qt.AlignmentFlag.AlignCenter, caption)

        p.fillRect(dest, self._checker)
        p.save()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, bool(scale < 1.0))
        p.drawImage(dest, img)
        p.restore()

        p.setPen(QPen(QColor("#4b5563"), 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(dest)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        mime = event.mimeData()
        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    _, ext = os.path.splitext(url.toLocalFile().lower())
                    if ext in SUPPORTED_DROP_EXTS:
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        mime = event.mimeData()
        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    local = url.toLocalFile()
                    _, ext = os.path.splitext(local.lower())
                    if ext in SUPPORTED_DROP_EXTS:
                        event.acceptProposedAction()
                        self.file_dropped.emit(local)
                        return
        event.ignore()


class ObfuscateTabWidget(QWidget):
    """Lossless, reversible Obfuscate / Reverse tab for flip + color-channel scrambling."""

    load_external_requested = Signal()
    file_dropped = Signal(str)
    export_png_requested = Signal()
    apply_canvas_requested = Signal()
    save_preset_requested = Signal()
    load_preset_requested = Signal()
    config_changed = Signal(object)
    recipe_error = Signal(object)
    info_toast = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._direction: str = "forward"  # "forward" | "reverse"
        self._input_source: str = "canvas"  # "canvas" | "external"
        self._canvas_raster: np.ndarray | None = None
        self._canvas_icc: bytes | None = None
        self._canvas_label: str = ""
        self._external_raster: CanonicalRaster | None = None
        self._external_path: Path | None = None
        self._output_raster: np.ndarray | None = None
        self._syncing: bool = False

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Left/center live preview column
        left_col = QVBoxLayout()
        left_col.setContentsMargins(12, 10, 12, 10)
        left_col.setSpacing(8)

        pbar = QHBoxLayout()
        pbar.setSpacing(8)

        self.view_group = QButtonGroup(self)
        self.view_group.setExclusive(True)
        self.view_output_btn = QPushButton("Output Preview")
        self.view_compare_btn = QPushButton("Input | Output")
        self.view_output_btn.setCheckable(True)
        self.view_compare_btn.setCheckable(True)
        self.view_output_btn.setChecked(True)
        self.view_group.addButton(self.view_output_btn)
        self.view_group.addButton(self.view_compare_btn)
        self.view_output_btn.clicked.connect(lambda: self._on_compare_toggled(False))
        self.view_compare_btn.clicked.connect(lambda: self._on_compare_toggled(True))
        pbar.addWidget(self.view_output_btn)
        pbar.addWidget(self.view_compare_btn)

        pbar.addStretch(1)

        self.status_badge = QLabel("No image loaded")
        self.status_badge.setStyleSheet(
            "background: #202228; color: #93c5fd; border: 1px solid #30343e; "
            "border-radius: 4px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
        )
        pbar.addWidget(self.status_badge)
        left_col.addLayout(pbar)

        # Active recipe strip above preview so Reverse always states exactly what is inverted
        self.active_recipe_banner = QLabel("")
        self.active_recipe_banner.setWordWrap(True)
        self.active_recipe_banner.setStyleSheet(
            "background: #1a2333; color: #bfdbfe; border: 1px solid #2b4263; "
            "border-radius: 5px; padding: 5px 10px; font-size: 11px; font-weight: 600;"
        )
        left_col.addWidget(self.active_recipe_banner)

        self.preview_canvas = _ObfuscatePreviewCanvas()
        self.preview_canvas.file_dropped.connect(self.file_dropped.emit)
        left_col.addWidget(self.preview_canvas, stretch=1)

        left_wrap = QWidget()
        left_wrap.setLayout(left_col)
        root.addWidget(left_wrap, stretch=1)

        # Right scrollable controls pane
        right_frame = QFrame()
        right_frame.setObjectName("rightInspectorPane")
        right_frame.setMinimumWidth(360)
        right_frame.setMaximumWidth(396)
        right_outer = QVBoxLayout(right_frame)
        right_outer.setContentsMargins(0, 0, 0, 0)
        right_outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        controls_widget = QWidget()
        controls_widget.setStyleSheet("background: transparent;")
        rc = QVBoxLayout(controls_widget)
        rc.setContentsMargins(12, 10, 12, 10)
        rc.setSpacing(8)

        hdr_row = QHBoxLayout()
        hdr = QLabel("OBFUSCATE / REVERSE")
        hdr.setStyleSheet(
            "color: #93c5fd; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;"
        )
        hdr_row.addWidget(hdr)
        hdr_row.addStretch(1)
        self.mode_chip = QLabel("FORWARD")
        self.mode_chip.setStyleSheet(
            "background: #1b2d4d; color: #93c5fd; border: 1px solid #3b82f6; "
            "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 700;"
        )
        hdr_row.addWidget(self.mode_chip)
        rc.addLayout(hdr_row)

        combo_style = (
            "QComboBox { background: #17191d; color: #f3f4f6; border: 1px solid #343842; "
            "border-radius: 4px; padding: 4px 8px; font-size: 12px; }"
            "QComboBox QAbstractItemView { background: #1c1f26; color: #f3f4f6; "
            "selection-background-color: #2563eb; }"
        )

        # 1. Input Source card
        src_card = self._make_card("obfSrcBox")
        sl = QVBoxLayout(src_card)
        sl.setContentsMargins(10, 8, 10, 8)
        sl.setSpacing(6)
        sl.addWidget(self._make_section_label("INPUT IMAGE"))

        src_mode_row = QHBoxLayout()
        src_mode_row.setSpacing(6)
        self.src_group = QButtonGroup(self)
        self.src_group.setExclusive(True)
        self.use_canvas_btn = QPushButton("Main Canvas")
        self.use_external_btn = QPushButton("External Image")
        self.use_canvas_btn.setCheckable(True)
        self.use_external_btn.setCheckable(True)
        self.use_canvas_btn.setChecked(True)
        self.src_group.addButton(self.use_canvas_btn)
        self.src_group.addButton(self.use_external_btn)
        self.use_canvas_btn.clicked.connect(lambda: self.set_input_source("canvas"))
        self.use_external_btn.clicked.connect(lambda: self.set_input_source("external"))
        src_mode_row.addWidget(self.use_canvas_btn, stretch=1)
        src_mode_row.addWidget(self.use_external_btn, stretch=1)
        sl.addLayout(src_mode_row)

        self.load_external_btn = QPushButton("Load External Image…")
        self.load_external_btn.setIcon(make_tool_icon("mode_obfuscate", size=14))
        self.load_external_btn.setIconSize(QSize(14, 14))
        self.load_external_btn.setToolTip(
            "Load any PNG/JPEG (for example, a newly sketched image from Krita) "
            "to transform or reverse without modifying your open project."
        )
        self.load_external_btn.clicked.connect(self.load_external_requested.emit)
        sl.addWidget(self.load_external_btn)

        self.source_info_label = QLabel("Source: — (open an image or load an external PNG)")
        self.source_info_label.setWordWrap(True)
        self.source_info_label.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        sl.addWidget(self.source_info_label)
        rc.addWidget(src_card)

        # 2. Direction (Forward / Reverse) card
        dir_card = self._make_card("obfDirBox")
        dl = QVBoxLayout(dir_card)
        dl.setContentsMargins(10, 8, 10, 8)
        dl.setSpacing(6)
        dl.addWidget(self._make_section_label("DIRECTION"))

        dir_row = QHBoxLayout()
        dir_row.setSpacing(6)
        self.dir_group = QButtonGroup(self)
        self.dir_group.setExclusive(True)
        self.forward_btn = QPushButton("Apply (Forward)")
        self.reverse_btn = QPushButton("Reverse (Restore)")
        self.forward_btn.setObjectName("obfForwardBtn")
        self.reverse_btn.setObjectName("obfReverseBtn")
        self.forward_btn.setCheckable(True)
        self.reverse_btn.setCheckable(True)
        self.forward_btn.setChecked(True)
        self.forward_btn.setStyleSheet(
            "QPushButton:checked { background: #1d4ed8; color: #ffffff; border-color: #3b82f6; }"
        )
        self.reverse_btn.setStyleSheet(
            "QPushButton:checked { background: #059669; color: #ffffff; border-color: #34d399; }"
        )
        self.dir_group.addButton(self.forward_btn)
        self.dir_group.addButton(self.reverse_btn)
        self.forward_btn.clicked.connect(lambda: self.set_direction("forward"))
        self.reverse_btn.clicked.connect(lambda: self.set_direction("reverse"))
        dir_row.addWidget(self.forward_btn, stretch=1)
        dir_row.addWidget(self.reverse_btn, stretch=1)
        dl.addLayout(dir_row)
        rc.addWidget(dir_card)

        # 3. Reversible Flip Options card
        flip_card = self._make_card("obfFlipBox")
        fl = QVBoxLayout(flip_card)
        fl.setContentsMargins(10, 8, 10, 8)
        fl.setSpacing(5)
        fl.addWidget(self._make_section_label("REVERSIBLE FLIP OPTIONS"))

        self.flip_v_check = QCheckBox("Vertical Flip (upside down)")
        self.flip_v_check.setChecked(True)
        self.flip_v_check.setStyleSheet("color: #e5e7eb; font-size: 12px;")
        self.flip_h_check = QCheckBox("Horizontal Flip (mirror left ↔ right)")
        self.flip_h_check.setChecked(False)
        self.flip_h_check.setStyleSheet("color: #e5e7eb; font-size: 12px;")
        self.flip_v_check.toggled.connect(self._on_config_ui_changed)
        self.flip_h_check.toggled.connect(self._on_config_ui_changed)
        fl.addWidget(self.flip_v_check)
        fl.addWidget(self.flip_h_check)
        rc.addWidget(flip_card)

        # 4. Lossless Color-Channel / Value Switching card
        col_card = self._make_card("obfColorBox")
        cl = QVBoxLayout(col_card)
        cl.setContentsMargins(10, 8, 10, 8)
        cl.setSpacing(6)
        cl.addWidget(self._make_section_label("LOSSLESS COLOR SWITCHING (ALPHA PRESERVED)"))

        self.color_mode_combo = QComboBox()
        self.color_mode_combo.setStyleSheet(combo_style)
        self.color_mode_combo.addItem(
            "RGB Channel Permutation (Preset)", ColorSwitchMode.CHANNEL_PERMUTATION.value
        )
        self.color_mode_combo.addItem(
            "Full Color Randomize (Smooth · White/Black/Grey)",
            ColorSwitchMode.SEEDED_COLOR_SHIFT.value,
        )
        self.color_mode_combo.addItem(
            "Seeded XOR + Bit-Rotation (Reversible)", ColorSwitchMode.SEEDED_XOR.value
        )
        self.color_mode_combo.addItem(
            "Seeded 0–255 Bijective LUT (Max Scramble)", ColorSwitchMode.SEEDED_LUT.value
        )
        self.color_mode_combo.currentIndexChanged.connect(self._on_config_ui_changed)
        cl.addWidget(self.color_mode_combo)

        perm_row = QHBoxLayout()
        perm_row.setSpacing(6)
        perm_lbl = QLabel("RGB Mapping:")
        perm_lbl.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.perm_combo = QComboBox()
        self.perm_combo.setStyleSheet(combo_style)
        for label, perm in (
            ("GBR · (R,G,B)→(G,B,R) [Rev: BRG]", ChannelPermutation.GBR),
            ("BRG · (R,G,B)→(B,R,G) [Rev: GBR]", ChannelPermutation.BRG),
            ("GRB · (R,G,B)→(G,R,B) [Self-inv]", ChannelPermutation.GRB),
            ("RBG · (R,G,B)→(R,B,G) [Self-inv]", ChannelPermutation.RBG),
            ("BGR · (R,G,B)→(B,G,R) [Self-inv]", ChannelPermutation.BGR),
            ("RGB · Identity (No swap)", ChannelPermutation.RGB),
        ):
            self.perm_combo.addItem(label, perm.value)
        self.perm_combo.currentIndexChanged.connect(self._on_config_ui_changed)
        perm_row.addWidget(perm_lbl)
        perm_row.addWidget(self.perm_combo, stretch=1)
        cl.addLayout(perm_row)

        # Seed row (shown for SEEDED_XOR and SEEDED_LUT)
        self.seed_container = QWidget()
        seed_v = QVBoxLayout(self.seed_container)
        seed_v.setContentsMargins(0, 2, 0, 0)
        seed_v.setSpacing(5)

        seed_row = QHBoxLayout()
        seed_row.setSpacing(6)
        seed_lbl = QLabel("Seed:")
        seed_lbl.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)
        self.seed_spin.setValue(20261231)
        self.seed_spin.valueChanged.connect(self._on_config_ui_changed)
        self.random_seed_btn = QPushButton("Random")
        self.random_seed_btn.setStyleSheet("padding: 3px 8px; font-size: 11px;")
        self.random_seed_btn.clicked.connect(self._on_random_seed_clicked)
        seed_row.addWidget(seed_lbl)
        seed_row.addWidget(self.seed_spin, stretch=1)
        seed_row.addWidget(self.random_seed_btn)
        seed_v.addLayout(seed_row)

        # Custom XOR + Bit-Rotation controls (shown only for SEEDED_XOR)
        self.custom_xor_container = QWidget()
        cx_v = QVBoxLayout(self.custom_xor_container)
        cx_v.setContentsMargins(0, 2, 0, 0)
        cx_v.setSpacing(4)

        self.custom_xor_check = QCheckBox("Use custom XOR / bit-rotation keys")
        self.custom_xor_check.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.custom_xor_check.toggled.connect(self._on_config_ui_changed)
        cx_v.addWidget(self.custom_xor_check)

        xor_row = QHBoxLayout()
        xor_row.setSpacing(4)
        xor_lbl = QLabel("XOR:")
        xor_lbl.setStyleSheet("color: #9ca3af; font-size: 11px;")
        self.xor_r_spin = self._make_byte_spin(90)
        self.xor_g_spin = self._make_byte_spin(165)
        self.xor_b_spin = self._make_byte_spin(60)
        xor_row.addWidget(xor_lbl)
        for sp in (self.xor_r_spin, self.xor_g_spin, self.xor_b_spin):
            xor_row.addWidget(sp, stretch=1)
        cx_v.addLayout(xor_row)

        rot_row = QHBoxLayout()
        rot_row.setSpacing(4)
        rot_lbl = QLabel("Rot:")
        rot_lbl.setStyleSheet("color: #9ca3af; font-size: 11px;")
        self.rot_r_spin = self._make_rot_spin(1)
        self.rot_g_spin = self._make_rot_spin(3)
        self.rot_b_spin = self._make_rot_spin(5)
        rot_row.addWidget(rot_lbl)
        for sp in (self.rot_r_spin, self.rot_g_spin, self.rot_b_spin):
            rot_row.addWidget(sp, stretch=1)
        cx_v.addLayout(rot_row)

        self.derived_key_label = QLabel("")
        self.derived_key_label.setStyleSheet("color: #94a3b8; font-size: 10px;")
        cx_v.addWidget(self.derived_key_label)

        seed_v.addWidget(self.custom_xor_container)

        self.neutral_swatch_label = QLabel("")
        self.neutral_swatch_label.setWordWrap(True)
        self.neutral_swatch_label.setStyleSheet("color: #94a3b8; font-size: 10px;")
        seed_v.addWidget(self.neutral_swatch_label)

        cl.addWidget(self.seed_container)
        rc.addWidget(col_card)

        # 5. Recipe Code & JSON Preset card
        rec_card = self._make_card("obfRecipeBox")
        rl = QVBoxLayout(rec_card)
        rl.setContentsMargins(10, 8, 10, 8)
        rl.setSpacing(6)
        rl.addWidget(self._make_section_label("TRANSFORM RECIPE & PRESETS"))

        self.recipe_edit = QLineEdit()
        self.recipe_edit.setObjectName("obfRecipeEdit")
        self.recipe_edit.setStyleSheet(
            "QLineEdit { background: #15171b; color: #a7f3d0; border: 1px solid #343842; "
            "border-radius: 4px; padding: 4px 7px; font-family: Consolas, monospace; "
            "font-size: 11px; }"
        )
        self.recipe_edit.setToolTip(
            "Exact copyable transform recipe. Paste any saved recipe code and click 'Load Code' "
            "to reverse a different external image later."
        )
        rl.addWidget(self.recipe_edit)

        rec_btn_row1 = QHBoxLayout()
        rec_btn_row1.setSpacing(5)
        self.copy_recipe_btn = QPushButton("Copy Recipe")
        self.load_recipe_btn = QPushButton("Load Code")
        self.copy_recipe_btn.clicked.connect(self._on_copy_recipe_clicked)
        self.load_recipe_btn.clicked.connect(self._on_load_recipe_code_clicked)
        rec_btn_row1.addWidget(self.copy_recipe_btn, stretch=1)
        rec_btn_row1.addWidget(self.load_recipe_btn, stretch=1)
        rl.addLayout(rec_btn_row1)

        rec_btn_row2 = QHBoxLayout()
        rec_btn_row2.setSpacing(5)
        self.save_preset_btn = QPushButton("Save JSON…")
        self.load_preset_btn = QPushButton("Load JSON…")
        self.save_preset_btn.clicked.connect(self.save_preset_requested.emit)
        self.load_preset_btn.clicked.connect(self.load_preset_requested.emit)
        rec_btn_row2.addWidget(self.save_preset_btn, stretch=1)
        rec_btn_row2.addWidget(self.load_preset_btn, stretch=1)
        rl.addLayout(rec_btn_row2)
        rc.addWidget(rec_card)

        # 6. Export & Apply card
        act_card = self._make_card("obfActBox")
        al = QVBoxLayout(act_card)
        al.setContentsMargins(10, 8, 10, 8)
        al.setSpacing(6)
        al.addWidget(self._make_section_label("EXPORT OR APPLY"))

        self.export_png_btn = QPushButton("Export Lossless PNG…")
        self.export_png_btn.setObjectName("obfExportBtn")
        self.export_png_btn.setStyleSheet(
            "QPushButton { background: #059669; color: #ffffff; border: 1px solid #10b981; "
            "font-weight: 600; }"
            "QPushButton:hover:enabled { background: #047857; }"
            "QPushButton:disabled { background: #212329; color: #636875; border-color: #2b2e36; }"
        )
        self.export_png_btn.clicked.connect(self.export_png_requested.emit)
        al.addWidget(self.export_png_btn)

        self.apply_canvas_btn = QPushButton("Apply to Main Canvas (Undoable)")
        self.apply_canvas_btn.setObjectName("obfApplyCanvasBtn")
        self.apply_canvas_btn.setStyleSheet(
            "QPushButton { background: #1d4ed8; color: #ffffff; border: 1px solid #3b82f6; "
            "font-weight: 600; }"
            "QPushButton:hover:enabled { background: #1e40af; }"
            "QPushButton:disabled { background: #212329; color: #636875; border-color: #2b2e36; }"
        )
        self.apply_canvas_btn.clicked.connect(self.apply_canvas_requested.emit)
        al.addWidget(self.apply_canvas_btn)

        note = QLabel(
            "Lossless exact pixel math: zero interpolation, alpha channel values preserved, "
            "native canvas size retained. Reverse works on any loaded image."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #7c8596; font-size: 10px;")
        al.addWidget(note)
        rc.addWidget(act_card)

        rc.addStretch(1)
        scroll.setWidget(controls_widget)
        right_outer.addWidget(scroll)
        root.addWidget(right_frame)

        self._refresh_config_visibility()
        self._recompute_preview()

    @staticmethod
    def _make_card(obj_name: str) -> QFrame:
        box = QFrame()
        box.setObjectName(obj_name)
        box.setStyleSheet(
            f"QFrame#{obj_name} {{ background: #202228; border: 1px solid #30343e; "
            f"border-radius: 6px; }}"
        )
        return box

    @staticmethod
    def _make_section_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("color: #9ca3af; font-size: 10px; font-weight: 700;")
        return lbl

    def _make_byte_spin(self, val: int) -> QSpinBox:
        sp = QSpinBox()
        sp.setRange(0, 255)
        sp.setValue(val)
        sp.valueChanged.connect(self._on_config_ui_changed)
        return sp

    def _make_rot_spin(self, val: int) -> QSpinBox:
        sp = QSpinBox()
        sp.setRange(0, 7)
        sp.setValue(val)
        sp.valueChanged.connect(self._on_config_ui_changed)
        return sp

    # --- Public state & API ---

    @property
    def direction(self) -> str:
        return self._direction

    @property
    def input_source(self) -> str:
        return self._input_source

    @property
    def output_raster(self) -> np.ndarray | None:
        return self._output_raster

    @property
    def external_path(self) -> Path | None:
        return self._external_path

    def active_icc_profile(self) -> bytes | None:
        if self._input_source == "external" and self._external_raster is not None:
            return self._external_raster.icc_profile
        return self._canvas_icc

    def active_input_raster(self) -> np.ndarray | None:
        if self._input_source == "external":
            return self._external_raster.data if self._external_raster is not None else None
        return self._canvas_raster

    def active_source_stem(self) -> str:
        if self._input_source == "external" and self._external_path is not None:
            return self._external_path.stem
        if self._canvas_label:
            return Path(self._canvas_label).stem
        return "image"

    def current_config(self) -> ObfuscateConfig:
        mode = ColorSwitchMode(str(self.color_mode_combo.currentData() or "channel_permutation"))
        perm = ChannelPermutation(str(self.perm_combo.currentData() or "GBR"))
        custom_xor: tuple[int, int, int] | None = None
        custom_rot: tuple[int, int, int] | None = None
        if mode == ColorSwitchMode.SEEDED_XOR and self.custom_xor_check.isChecked():
            custom_xor = (
                int(self.xor_r_spin.value()),
                int(self.xor_g_spin.value()),
                int(self.xor_b_spin.value()),
            )
            custom_rot = (
                int(self.rot_r_spin.value()),
                int(self.rot_g_spin.value()),
                int(self.rot_b_spin.value()),
            )
        return ObfuscateConfig(
            flip_vertical=bool(self.flip_v_check.isChecked()),
            flip_horizontal=bool(self.flip_h_check.isChecked()),
            color_mode=mode,
            channel_perm=perm,
            seed=int(self.seed_spin.value()),
            custom_xor_rgb=custom_xor,
            custom_bit_rot=custom_rot,
        )

    def apply_config(self, config: ObfuscateConfig, *, emit_signal: bool = True) -> None:
        """Load an :class:`ObfuscateConfig` into all UI controls and refresh preview."""
        self._syncing = True
        try:
            self.flip_v_check.setChecked(bool(config.flip_vertical))
            self.flip_h_check.setChecked(bool(config.flip_horizontal))
            m_idx = self.color_mode_combo.findData(config.color_mode.value)
            if m_idx >= 0:
                self.color_mode_combo.setCurrentIndex(m_idx)
            p_idx = self.perm_combo.findData(config.channel_perm.value)
            if p_idx >= 0:
                self.perm_combo.setCurrentIndex(p_idx)
            self.seed_spin.setValue(int(config.seed))
            has_custom = config.custom_xor_rgb is not None or config.custom_bit_rot is not None
            self.custom_xor_check.setChecked(has_custom)
            if has_custom:
                xor_rgb, rot_rgb = config.resolved_xor_and_rot()
                self.xor_r_spin.setValue(xor_rgb[0])
                self.xor_g_spin.setValue(xor_rgb[1])
                self.xor_b_spin.setValue(xor_rgb[2])
                self.rot_r_spin.setValue(rot_rgb[0])
                self.rot_g_spin.setValue(rot_rgb[1])
                self.rot_b_spin.setValue(rot_rgb[2])
        finally:
            self._syncing = False
        self._refresh_config_visibility()
        self._recompute_preview()
        if emit_signal:
            self.config_changed.emit(self.current_config())

    def set_direction(self, direction: str) -> None:
        if direction not in ("forward", "reverse"):
            return
        self._direction = direction
        self.forward_btn.setChecked(direction == "forward")
        self.reverse_btn.setChecked(direction == "reverse")
        self._recompute_preview()

    def set_input_source(self, source: str) -> None:
        if source not in ("canvas", "external"):
            return
        self._input_source = source
        self.use_canvas_btn.setChecked(source == "canvas")
        self.use_external_btn.setChecked(source == "external")
        self._update_source_info()
        self._recompute_preview()

    def sync_canvas_raster(
        self,
        raster: np.ndarray | None,
        *,
        label: str = "",
        icc_profile: bytes | None = None,
    ) -> None:
        """Synchronize the currently loaded main canvas image."""
        self._canvas_raster = raster
        self._canvas_label = label
        self._canvas_icc = icc_profile
        self._update_source_info()
        self._recompute_preview()

    def set_external_image(self, raster: CanonicalRaster, path: Path | str) -> None:
        """Load an arbitrary external image (e.g., edited Krita PNG for Reverse mode)."""
        self._external_raster = raster
        self._external_path = Path(path)
        self._input_source = "external"
        self.use_canvas_btn.setChecked(False)
        self.use_external_btn.setChecked(True)
        self._update_source_info()
        self._recompute_preview()

    # --- Internal UI callbacks ---

    def _on_compare_toggled(self, side_by_side: bool) -> None:
        self.view_output_btn.setChecked(not side_by_side)
        self.view_compare_btn.setChecked(side_by_side)
        self.preview_canvas.set_side_by_side(side_by_side)

    def _on_random_seed_clicked(self) -> None:
        self.seed_spin.setValue(secrets.randbelow(2_147_483_647))

    def _on_config_ui_changed(self, *_args) -> None:
        if self._syncing:
            return
        self._refresh_config_visibility()
        self._recompute_preview()
        self.config_changed.emit(self.current_config())

    def _on_copy_recipe_clicked(self) -> None:
        code = self.current_config().to_recipe_code()
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(code)
        self.info_toast.emit(f"Copied recipe code: {code}")

    def _on_load_recipe_code_clicked(self) -> None:
        raw = self.recipe_edit.text().strip()
        try:
            cfg = ObfuscateConfig.from_recipe_code(raw)
        except ComixError as err:
            self.recipe_error.emit(err)
            return
        self.apply_config(cfg)
        self.info_toast.emit(f"Loaded transform recipe {cfg.to_recipe_code()}")

    def _refresh_config_visibility(self) -> None:
        mode = ColorSwitchMode(str(self.color_mode_combo.currentData() or "channel_permutation"))
        is_seeded = mode in (
            ColorSwitchMode.SEEDED_COLOR_SHIFT,
            ColorSwitchMode.SEEDED_XOR,
            ColorSwitchMode.SEEDED_LUT,
        )
        is_xor = mode == ColorSwitchMode.SEEDED_XOR
        self.seed_container.setVisible(is_seeded)
        self.custom_xor_container.setVisible(is_xor)
        self.neutral_swatch_label.setVisible(is_seeded)

        custom_on = is_xor and self.custom_xor_check.isChecked()
        for sp in (
            self.xor_r_spin,
            self.xor_g_spin,
            self.xor_b_spin,
            self.rot_r_spin,
            self.rot_g_spin,
            self.rot_b_spin,
        ):
            sp.setEnabled(custom_on)

    def _update_source_info(self) -> None:
        if self._input_source == "external":
            if self._external_raster is not None and self._external_path is not None:
                r = self._external_raster
                icc_tag = " · ICC" if r.icc_profile else ""
                self.source_info_label.setText(
                    f"<b>External: {self._external_path.name}</b><br>"
                    f"{r.width}×{r.height} px · RGBA8{icc_tag}"
                )
            else:
                self.source_info_label.setText(
                    "External: none loaded (click 'Load External Image…' or drop a PNG)"
                )
        else:
            if self._canvas_raster is not None:
                h, w = self._canvas_raster.shape[:2]
                icc_tag = " · ICC" if self._canvas_icc else ""
                name = self._canvas_label or "Active canvas"
                self.source_info_label.setText(
                    f"<b>Main Canvas: {name}</b><br>{w}×{h} px · RGBA8{icc_tag}"
                )
            else:
                self.source_info_label.setText(
                    "Main Canvas: none open (Open an image or switch to External Image)"
                )

    def _recompute_preview(self) -> None:
        cfg = self.current_config()
        code = cfg.to_recipe_code()
        if self.recipe_edit.text() != code:
            self.recipe_edit.setText(code)

        if cfg.color_mode == ColorSwitchMode.SEEDED_XOR:
            xor_rgb, rot_rgb = cfg.resolved_xor_and_rot()
            self.derived_key_label.setText(
                f"Active key: XOR ({xor_rgb[0]:02X}, {xor_rgb[1]:02X}, {xor_rgb[2]:02X}) · "
                f"Bit-rot ({rot_rgb[0]}, {rot_rgb[1]}, {rot_rgb[2]})"
            )
        if cfg.color_mode in (
            ColorSwitchMode.SEEDED_COLOR_SHIFT,
            ColorSwitchMode.SEEDED_XOR,
            ColorSwitchMode.SEEDED_LUT,
        ):
            probe = np.array([[[0, 0, 0], [128, 128, 128], [255, 255, 255]]], dtype=np.uint8)
            probe_cfg = ObfuscateConfig(
                flip_vertical=False,
                flip_horizontal=False,
                color_mode=cfg.color_mode,
                channel_perm=cfg.channel_perm,
                seed=cfg.seed,
                custom_xor_rgb=cfg.custom_xor_rgb,
                custom_bit_rot=cfg.custom_bit_rot,
            )
            mapped = forward_obfuscate(probe, probe_cfg)[0]
            bk = f"#{mapped[0, 0]:02X}{mapped[0, 1]:02X}{mapped[0, 2]:02X}"
            gy = f"#{mapped[1, 0]:02X}{mapped[1, 1]:02X}{mapped[1, 2]:02X}"
            wh = f"#{mapped[2, 0]:02X}{mapped[2, 1]:02X}{mapped[2, 2]:02X}"
            self.neutral_swatch_label.setText(
                f"Neutrals mapped → Black: {bk} · Grey: {gy} · White: {wh}"
            )

        is_rev = self._direction == "reverse"
        if is_rev:
            self.mode_chip.setText("REVERSE")
            self.mode_chip.setStyleSheet(
                "background: #112e26; color: #6ee7b7; border: 1px solid #10b981; "
                "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 700;"
            )
            self.active_recipe_banner.setText(
                f"REVERSE (RESTORE) — Inverting [{code}]:  {cfg.describe(direction='reverse')}"
            )
            self.active_recipe_banner.setStyleSheet(
                "background: #102921; color: #a7f3d0; border: 1px solid #10b981; "
                "border-radius: 5px; padding: 5px 10px; font-size: 11px; font-weight: 600;"
            )
            self.export_png_btn.setText("Export Restored Lossless PNG…")
            self.apply_canvas_btn.setText("Apply Restored to Main Canvas")
        else:
            self.mode_chip.setText("FORWARD")
            self.mode_chip.setStyleSheet(
                "background: #1b2d4d; color: #93c5fd; border: 1px solid #3b82f6; "
                "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 700;"
            )
            inv_p = inverse_channel_permutation(cfg.channel_perm)
            self.active_recipe_banner.setText(
                f"FORWARD (OBFUSCATE) — [{code}]:  {cfg.describe(direction='forward')} "
                f"  (Reverse perm: {inv_p.value})"
            )
            self.active_recipe_banner.setStyleSheet(
                "background: #1a2333; color: #bfdbfe; border: 1px solid #2b4263; "
                "border-radius: 5px; padding: 5px 10px; font-size: 11px; font-weight: 600;"
            )
            self.export_png_btn.setText("Export Obfuscated Lossless PNG…")
            self.apply_canvas_btn.setText("Apply Obfuscated to Main Canvas")

        inp = self.active_input_raster()
        if inp is None:
            self._output_raster = None
            self.preview_canvas.set_images(None, None)
            self.status_badge.setText("No image loaded")
            self.export_png_btn.setEnabled(False)
            self.apply_canvas_btn.setEnabled(False)
            return

        out = reverse_obfuscate(inp, cfg) if is_rev else forward_obfuscate(inp, cfg)
        self._output_raster = out
        h, w = out.shape[:2]
        self.status_badge.setText(f"{w}×{h} px · RGBA8 · Lossless (Alpha preserved)")
        self.preview_canvas.set_images(
            inp,
            out,
            in_label=f"Input ({w}×{h} px)",
            out_label=f"{'Restored' if is_rev else 'Obfuscated'} ({w}×{h} px)",
        )
        self.export_png_btn.setEnabled(True)
        can_apply_canvas = self._canvas_raster is not None
        self.apply_canvas_btn.setEnabled(can_apply_canvas)
