"""Dedicated Segment Resizer tab widget integrated with Comix Fix segmentation."""

from __future__ import annotations

import math
import os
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
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from comix_imgedit.contracts import (
    CanonicalRaster,
    ComixError,
    ErrorCode,
    SegmentKind,
    SegmentRecord,
)
from comix_imgedit.core.fog_mask import reconstruct_with_fog_protection
from comix_imgedit.core.resizer import (
    MAX_RESIZE_DIM,
    CropAnchor,
    FolderImageMatch,
    ResamplingMethod,
    ResizeFitMode,
    ResizeResult,
    match_image_files_to_segments,
    resize_rgba8,
)
from comix_imgedit.ui.tool_icons import make_tool_icon
from comix_imgedit.ui.viewport import SUPPORTED_DROP_EXTS

FOG_BG_TARGET_ID = "__fog_bg__"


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


def _apply_mask_preview_overlay(
    resized: np.ndarray,
    seg: SegmentRecord,
    seg_mask: np.ndarray | None,
) -> np.ndarray:
    """Visually dim pixels outside a non-rect segment's clipping mask + draw cyan contour."""
    if seg_mask is None or seg.kind == SegmentKind.RECT:
        return resized
    h, w = resized.shape[:2]
    er = seg.export_rect
    bb = seg.bbox
    if (w, h) != (er.w, er.h):
        return resized
    full_m = np.zeros((er.h, er.w), dtype=bool)
    ox = bb.x - er.x
    oy = bb.y - er.y
    if seg_mask.shape == (bb.h, bb.w):
        full_m[oy : oy + bb.h, ox : ox + bb.w] = seg_mask > 0
    elif seg_mask.shape == (er.h, er.w):
        full_m[...] = seg_mask > 0
    else:
        return resized

    out = resized.copy()
    outside = ~full_m
    # Dim outside-mask pixels heavily so the clipping boundary is crystal clear
    out[outside, :3] = (out[outside, :3].astype(np.uint16) // 4).astype(np.uint8)
    out[outside, 3] = np.minimum(out[outside, 3], np.uint8(140))

    # Crisp 1-px cyan contour around kept interior
    pad = np.pad(full_m, 1, constant_values=False)
    border = full_m & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    out[border] = np.array([56, 189, 248, 255], dtype=np.uint8)
    return out


class _ResizerPreviewCanvas(QWidget):
    """High-contrast preview canvas with checkerboard backing and drag-and-drop import."""

    file_dropped = Signal(str)
    folder_dropped = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumSize(420, 320)
        self._checker = _make_checker_brush(10)
        self._orig_qimg: QImage | None = None
        self._resized_qimg: QImage | None = None
        self._orig_label = ""
        self._resized_label = ""
        self._side_by_side = False
        self._nearest_display = False

    def set_images(
        self,
        orig: np.ndarray | None,
        resized: np.ndarray | None,
        *,
        orig_label: str = "",
        resized_label: str = "",
        nearest_display: bool = False,
    ) -> None:
        self._orig_qimg = _rgba_to_qimage_copy(orig) if orig is not None else None
        self._resized_qimg = _rgba_to_qimage_copy(resized) if resized is not None else None
        self._orig_label = orig_label
        self._resized_label = resized_label
        self._nearest_display = bool(nearest_display)
        self.update()

    def set_side_by_side(self, enabled: bool) -> None:
        self._side_by_side = bool(enabled)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.fillRect(event.rect(), QColor("#14161a"))

        if self._resized_qimg is None:
            # Empty dropzone hint
            card = QRectF(
                max(24.0, (self.width() - 420.0) * 0.5),
                max(24.0, (self.height() - 180.0) * 0.5),
                min(420.0, self.width() - 48.0),
                min(180.0, self.height() - 48.0),
            )
            p.setPen(QPen(QColor("#383d48"), 2.0, Qt.PenStyle.DashLine))
            p.setBrush(QColor("#1c1f25"))
            p.drawRoundedRect(card, 10.0, 10.0)
            p.setPen(QColor("#cbd5e1"))
            p.drawText(
                card,
                Qt.AlignmentFlag.AlignCenter,
                "Drop an external image or folder here\n"
                "or click 'Import Image…' / 'Choose Folder…' on the right.",
            )
            p.end()
            return

        pad = 22.0
        if self._side_by_side and self._orig_qimg is not None:
            gap = 16.0
            pane_w = max(80.0, (self.width() - 2.0 * pad - gap) * 0.5)
            pane_h = max(80.0, self.height() - 2.0 * pad - 24.0)
            left_box = QRectF(pad, pad + 20.0, pane_w, pane_h)
            right_box = QRectF(pad + pane_w + gap, pad + 20.0, pane_w, pane_h)
            self._paint_pane(p, left_box, self._orig_qimg, self._orig_label, smooth=True)
            self._paint_pane(
                p,
                right_box,
                self._resized_qimg,
                self._resized_label,
                smooth=not self._nearest_display,
            )
        else:
            box = QRectF(
                pad,
                pad + 20.0,
                self.width() - 2.0 * pad,
                self.height() - 2.0 * pad - 24.0,
            )
            self._paint_pane(
                p,
                box,
                self._resized_qimg,
                self._resized_label,
                smooth=not self._nearest_display,
            )
        p.end()

    def _paint_pane(
        self,
        p: QPainter,
        bounds: QRectF,
        img: QImage,
        caption: str,
        *,
        smooth: bool,
    ) -> None:
        iw = max(1, img.width())
        ih = max(1, img.height())
        scale = min(bounds.width() / iw, bounds.height() / ih)
        # Avoid upscaling huge images beyond 16x; allow small segments to fill nicely
        scale = min(scale, 16.0)
        dw = max(1.0, iw * scale)
        dh = max(1.0, ih * scale)
        dx = bounds.left() + (bounds.width() - dw) * 0.5
        dy = bounds.top() + (bounds.height() - dh) * 0.5
        dest = QRectF(math.floor(dx), math.floor(dy), math.ceil(dw), math.ceil(dh))

        # Caption above box
        cap_rect = QRectF(bounds.left(), bounds.top() - 20.0, bounds.width(), 18.0)
        p.setPen(QColor("#94a3b8"))
        p.drawText(cap_rect, Qt.AlignmentFlag.AlignCenter, caption)

        # Checkerboard + image + crisp frame
        p.fillRect(dest, self._checker)
        p.save()
        p.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform,
            bool(smooth and scale < 1.0),
        )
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
                    local = url.toLocalFile()
                    if os.path.isdir(local):
                        event.acceptProposedAction()
                        return
                    _, ext = os.path.splitext(local.lower())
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
                    if os.path.isdir(local):
                        event.acceptProposedAction()
                        self.folder_dropped.emit(local)
                        return
                    _, ext = os.path.splitext(local.lower())
                    if ext in SUPPORTED_DROP_EXTS:
                        event.acceptProposedAction()
                        self.file_dropped.emit(local)
                        return
        event.ignore()


class SegmentResizerWidget(QWidget):
    """Segment Resizer tab: import external image or folder, resize, save, or batch-replace."""

    import_image_requested = Signal()
    import_folder_requested = Signal()
    file_dropped = Signal(str)
    folder_dropped = Signal(str)
    folder_image_selected = Signal(str)
    batch_replace_requested = Signal(object)
    save_resized_requested = Signal()
    replace_segment_requested = Signal(str)
    apply_fog_bg_requested = Signal(object)
    segment_choice_changed = Signal(str)
    resize_error = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._source_raster: CanonicalRaster | None = None
        self._source_path: Path | None = None
        self._last_result: ResizeResult | None = None

        self._folder_path: Path | None = None
        self._folder_image_paths: list[Path] = []
        self._folder_matches: list[FolderImageMatch] = []
        self._syncing_folder_list: bool = False

        self._segments: list[SegmentRecord] = []
        self._masks: dict[str, np.ndarray] = {}
        self._target_seg_id: str | None = None
        self._canvas_size: tuple[int, int] | None = None
        self._fog_base_raster: np.ndarray | None = None
        self._fog_protection_mask: np.ndarray | None = None
        self._fog_blend_enabled: bool = False
        self._fog_blend_radius_px: int = 0
        self._pending_fog_export_id: str | None = None
        self._syncing = False

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Left collapsible Folder Images & Batch Replacement panel (shown when folder chosen)
        self.folder_panel = QFrame()
        self.folder_panel.setObjectName("resizerFolderPanel")
        self.folder_panel.setMinimumWidth(268)
        self.folder_panel.setMaximumWidth(310)
        self.folder_panel.setStyleSheet(
            "QFrame#resizerFolderPanel { background: #1a1c21; border-right: 1px solid #2e323b; }"
        )
        fl = QVBoxLayout(self.folder_panel)
        fl.setContentsMargins(10, 10, 10, 10)
        fl.setSpacing(7)

        f_hdr_row = QHBoxLayout()
        f_hdr_row.setSpacing(6)
        f_hdr = QLabel("FOLDER IMAGES")
        f_hdr.setStyleSheet(
            "color: #93c5fd; font-size: 10px; font-weight: 700; letter-spacing: 0.6px;"
        )
        self.folder_count_badge = QLabel("0")
        self.folder_count_badge.setStyleSheet(
            "background: #282b33; color: #cbd5e1; border-radius: 4px; "
            "padding: 1px 6px; font-size: 10px; font-weight: 600;"
        )
        self.clear_folder_btn = QPushButton("Close")
        self.clear_folder_btn.setObjectName("clearFolderBtn")
        self.clear_folder_btn.setToolTip("Close folder view and return to single-image mode")
        self.clear_folder_btn.setStyleSheet("padding: 2px 7px; font-size: 10px;")
        self.clear_folder_btn.clicked.connect(self.clear_folder)
        f_hdr_row.addWidget(f_hdr)
        f_hdr_row.addWidget(self.folder_count_badge)
        f_hdr_row.addStretch(1)
        f_hdr_row.addWidget(self.clear_folder_btn)
        fl.addLayout(f_hdr_row)

        self.folder_path_label = QLabel("")
        self.folder_path_label.setWordWrap(True)
        self.folder_path_label.setStyleSheet("color: #cbd5e1; font-size: 11px; font-weight: 600;")
        fl.addWidget(self.folder_path_label)

        self.folder_match_summary = QLabel("0 matched")
        self.folder_match_summary.setStyleSheet(
            "background: #242730; color: #9ca3af; border: 1px solid #383c47; "
            "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: 600;"
        )
        fl.addWidget(self.folder_match_summary)

        self.folder_list = QListWidget()
        self.folder_list.setObjectName("resizerFolderList")
        self.folder_list.setSpacing(2)
        self.folder_list.currentItemChanged.connect(self._on_folder_item_selected)
        self.folder_list.itemChanged.connect(self._on_folder_item_checked_changed)
        fl.addWidget(self.folder_list, stretch=1)

        # Pop-up Batch Replace card: appears automatically when 1+ folder images match segments
        self.batch_replace_card = QFrame()
        self.batch_replace_card.setObjectName("resizerBatchCard")
        self.batch_replace_card.setStyleSheet(
            "QFrame#resizerBatchCard { background: #10261f; border: 1px solid #10b981; "
            "border-radius: 6px; }"
        )
        bl = QVBoxLayout(self.batch_replace_card)
        bl.setContentsMargins(10, 8, 10, 8)
        bl.setSpacing(6)

        b_hdr = QLabel("SEGMENT MATCHES FOUND")
        b_hdr.setStyleSheet(
            "color: #6ee7b7; font-size: 10px; font-weight: 700; letter-spacing: 0.5px;"
        )
        bl.addWidget(b_hdr)

        self.batch_info_label = QLabel("")
        self.batch_info_label.setWordWrap(True)
        self.batch_info_label.setStyleSheet("color: #d1fae5; font-size: 11px;")
        bl.addWidget(self.batch_info_label)

        sel_row = QHBoxLayout()
        sel_row.setSpacing(6)
        self.batch_select_all_btn = QPushButton("Select all")
        self.batch_select_all_btn.setStyleSheet("padding: 2px 8px; font-size: 10px;")
        self.batch_select_all_btn.clicked.connect(lambda: self._set_all_matched_checked(True))
        self.batch_select_none_btn = QPushButton("None")
        self.batch_select_none_btn.setStyleSheet("padding: 2px 8px; font-size: 10px;")
        self.batch_select_none_btn.clicked.connect(lambda: self._set_all_matched_checked(False))
        sel_row.addWidget(self.batch_select_all_btn)
        sel_row.addWidget(self.batch_select_none_btn)
        sel_row.addStretch(1)
        bl.addLayout(sel_row)

        self.batch_replace_btn = QPushButton("Batch Replace Matched Segments")
        self.batch_replace_btn.setObjectName("resizerBatchReplaceBtn")
        self.batch_replace_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.batch_replace_btn.setStyleSheet(
            "QPushButton { background: #059669; color: #ffffff; border: 1px solid #34d399; "
            "border-radius: 5px; padding: 7px 10px; font-size: 12px; font-weight: 700; }"
            "QPushButton:hover:enabled { background: #047857; }"
            "QPushButton:disabled { background: #1f2926; color: #6b7280; border-color: #2f3e38; }"
        )
        self.batch_replace_btn.clicked.connect(self._on_batch_replace_clicked)
        bl.addWidget(self.batch_replace_btn)

        self.batch_replace_card.setVisible(False)
        fl.addWidget(self.batch_replace_card)

        self.folder_panel.setVisible(False)
        root.addWidget(self.folder_panel)

        # Left/center preview column
        left_col = QVBoxLayout()
        left_col.setContentsMargins(12, 10, 12, 10)
        left_col.setSpacing(8)

        # Preview top controls bar
        pbar = QHBoxLayout()
        pbar.setSpacing(8)

        self.view_group = QButtonGroup(self)
        self.view_group.setExclusive(True)
        self.view_resized_btn = QPushButton("Resized Output")
        self.view_compare_btn = QPushButton("Original | Resized")
        self.view_resized_btn.setCheckable(True)
        self.view_compare_btn.setCheckable(True)
        self.view_resized_btn.setChecked(True)
        self.view_group.addButton(self.view_resized_btn)
        self.view_group.addButton(self.view_compare_btn)
        self.view_resized_btn.clicked.connect(lambda: self._on_compare_toggled(False))
        self.view_compare_btn.clicked.connect(lambda: self._on_compare_toggled(True))
        pbar.addWidget(self.view_resized_btn)
        pbar.addWidget(self.view_compare_btn)

        self.mask_preview_check = QCheckBox("Preview segment mask")
        self.mask_preview_check.setChecked(True)
        self.mask_preview_check.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        self.mask_preview_check.toggled.connect(lambda _c: self._recompute_preview())
        pbar.addWidget(self.mask_preview_check)

        pbar.addStretch(1)

        self.summary_badge = QLabel("No external image imported")
        self.summary_badge.setStyleSheet(
            "background: #202228; color: #93c5fd; border: 1px solid #30343e; "
            "border-radius: 4px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
        )
        pbar.addWidget(self.summary_badge)
        left_col.addLayout(pbar)

        self.preview_canvas = _ResizerPreviewCanvas()
        self.preview_canvas.file_dropped.connect(self.file_dropped.emit)
        self.preview_canvas.folder_dropped.connect(self.folder_dropped.emit)
        left_col.addWidget(self.preview_canvas, stretch=1)

        left_wrap = QWidget()
        left_wrap.setLayout(left_col)
        root.addWidget(left_wrap, stretch=1)

        # Right controls pane (matches Inspector / Fog Panel dark card style)
        right_frame = QFrame()
        right_frame.setObjectName("rightInspectorPane")
        right_frame.setMinimumWidth(346)
        right_frame.setMaximumWidth(382)
        rc = QVBoxLayout(right_frame)
        rc.setContentsMargins(12, 10, 12, 10)
        rc.setSpacing(8)

        hdr_row = QHBoxLayout()
        hdr = QLabel("SEGMENT RESIZER")
        hdr.setStyleSheet(
            "color: #93c5fd; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;"
        )
        hdr_row.addWidget(hdr)
        hdr_row.addStretch(1)
        self.match_chip = QLabel("Standalone")
        self.match_chip.setStyleSheet(
            "background: #242730; color: #9ca3af; border: 1px solid #383c47; "
            "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 600;"
        )
        hdr_row.addWidget(self.match_chip)
        rc.addLayout(hdr_row)

        # 1. External Source card
        src_card = self._make_card("resizerSourceBox")
        sl = QVBoxLayout(src_card)
        sl.setContentsMargins(10, 8, 10, 8)
        sl.setSpacing(6)

        src_hdr = QLabel("EXTERNAL IMAGE OR FOLDER")
        src_hdr.setStyleSheet("color: #9ca3af; font-size: 10px; font-weight: 700;")
        sl.addWidget(src_hdr)

        src_btn_row = QHBoxLayout()
        src_btn_row.setSpacing(6)
        self.import_btn = QPushButton("Import Image…")
        self.import_btn.setIcon(make_tool_icon("mode_resizer", size=15))
        self.import_btn.setIconSize(QSize(15, 15))
        self.import_btn.clicked.connect(self.import_image_requested.emit)
        self.choose_folder_btn = QPushButton("Choose Folder…")
        self.choose_folder_btn.setObjectName("chooseFolderBtn")
        self.choose_folder_btn.setToolTip(
            "Choose a folder to scan all images and batch-replace matching segments at once."
        )
        self.choose_folder_btn.clicked.connect(self.import_folder_requested.emit)
        src_btn_row.addWidget(self.import_btn, stretch=1)
        src_btn_row.addWidget(self.choose_folder_btn, stretch=1)
        sl.addLayout(src_btn_row)

        self.source_info_label = QLabel(
            "Original: — (drop image/folder or click Import / Choose Folder)"
        )
        self.source_info_label.setWordWrap(True)
        self.source_info_label.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        sl.addWidget(self.source_info_label)
        rc.addWidget(src_card)

        # 2. Target Dimensions & Segment Sync card
        dim_card = self._make_card("resizerDimBox")
        dl = QVBoxLayout(dim_card)
        dl.setContentsMargins(10, 8, 10, 8)
        dl.setSpacing(6)

        dim_hdr = QLabel("TARGET DIMENSIONS (PX)")
        dim_hdr.setStyleSheet("color: #9ca3af; font-size: 10px; font-weight: 700;")
        dl.addWidget(dim_hdr)

        self.segment_combo = QComboBox()
        self.segment_combo.setStyleSheet(
            "QComboBox { background: #17191d; color: #f3f4f6; border: 1px solid #343842; "
            "border-radius: 4px; padding: 4px 8px; font-size: 12px; }"
            "QComboBox QAbstractItemView { background: #1c1f26; color: #f3f4f6; "
            "selection-background-color: #2563eb; }"
        )
        self.segment_combo.currentIndexChanged.connect(self._on_segment_combo_changed)
        dl.addWidget(self.segment_combo)

        seg_btn_row = QHBoxLayout()
        seg_btn_row.setSpacing(6)
        self.match_segment_btn = QPushButton("Match selected segment")
        self.match_segment_btn.clicked.connect(self.match_target_segment_dimensions)
        self.auto_match_check = QCheckBox("Auto-sync")
        self.auto_match_check.setChecked(True)
        self.auto_match_check.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.auto_match_check.setToolTip(
            "Automatically adopt the selected segment's exact width × height."
        )
        self.auto_match_check.toggled.connect(self._on_auto_match_toggled)
        seg_btn_row.addWidget(self.match_segment_btn, stretch=1)
        seg_btn_row.addWidget(self.auto_match_check)
        dl.addLayout(seg_btn_row)

        wh_row = QHBoxLayout()
        wh_row.setSpacing(6)
        w_lbl = QLabel("W:")
        w_lbl.setStyleSheet("color: #9ca3af; font-weight: 700;")
        self.width_spin = QSpinBox()
        self.width_spin.setRange(1, MAX_RESIZE_DIM)
        self.width_spin.setValue(512)
        self.width_spin.setSuffix(" px")
        h_lbl = QLabel("H:")
        h_lbl.setStyleSheet("color: #9ca3af; font-weight: 700;")
        self.height_spin = QSpinBox()
        self.height_spin.setRange(1, MAX_RESIZE_DIM)
        self.height_spin.setValue(512)
        self.height_spin.setSuffix(" px")
        wh_row.addWidget(w_lbl)
        wh_row.addWidget(self.width_spin, stretch=1)
        wh_row.addWidget(h_lbl)
        wh_row.addWidget(self.height_spin, stretch=1)
        dl.addLayout(wh_row)

        lock_row = QHBoxLayout()
        self.lock_aspect_check = QCheckBox("Lock original aspect ratio (manual)")
        self.lock_aspect_check.setChecked(False)
        self.lock_aspect_check.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        lock_row.addWidget(self.lock_aspect_check)
        lock_row.addStretch(1)
        dl.addLayout(lock_row)

        self.width_spin.valueChanged.connect(self._on_width_changed)
        self.height_spin.valueChanged.connect(self._on_height_changed)
        rc.addWidget(dim_card)

        # 3. Aspect-Ratio Handling & Resampling card
        opt_card = self._make_card("resizerOptBox")
        ol = QVBoxLayout(opt_card)
        ol.setContentsMargins(10, 8, 10, 8)
        ol.setSpacing(6)

        ar_hdr = QLabel("ASPECT-RATIO HANDLING")
        ar_hdr.setStyleSheet("color: #9ca3af; font-size: 10px; font-weight: 700;")
        ol.addWidget(ar_hdr)

        self.fit_mode_group = QButtonGroup(self)
        self.fit_mode_group.setExclusive(True)
        fit_row = QHBoxLayout()
        fit_row.setSpacing(5)
        self.mode_fit_btn = QPushButton("Fit")
        self.mode_fill_btn = QPushButton("Fill / Crop")
        self.mode_stretch_btn = QPushButton("Stretch")
        self.mode_fit_btn.setToolTip("Contain entire image inside target bounds (letterbox pad).")
        self.mode_fill_btn.setToolTip("Uniformly cover target bounds and crop overflow cleanly.")
        self.mode_stretch_btn.setToolTip("Scale width and height independently to exact target.")
        for btn, mode in (
            (self.mode_fit_btn, ResizeFitMode.FIT),
            (self.mode_fill_btn, ResizeFitMode.FILL),
            (self.mode_stretch_btn, ResizeFitMode.STRETCH),
        ):
            btn.setCheckable(True)
            self.fit_mode_group.addButton(btn)
            btn.clicked.connect(lambda _c=False, m=mode: self.set_fit_mode(m))
            fit_row.addWidget(btn, stretch=1)
        self.mode_fill_btn.setChecked(True)
        self._fit_mode: ResizeFitMode = ResizeFitMode.FILL
        ol.addLayout(fit_row)

        combo_style = (
            "QComboBox { background: #17191d; color: #f3f4f6; border: 1px solid #343842; "
            "border-radius: 4px; padding: 4px 8px; font-size: 12px; }"
            "QComboBox QAbstractItemView { background: #1c1f26; color: #f3f4f6; "
            "selection-background-color: #2563eb; }"
        )

        anc_row = QHBoxLayout()
        anc_lbl = QLabel("Align / Crop:")
        anc_lbl.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.anchor_combo = QComboBox()
        self.anchor_combo.setStyleSheet(combo_style)
        for label, val in (
            ("Center", CropAnchor.CENTER),
            ("Top", CropAnchor.TOP),
            ("Bottom", CropAnchor.BOTTOM),
            ("Left", CropAnchor.LEFT),
            ("Right", CropAnchor.RIGHT),
        ):
            self.anchor_combo.addItem(label, val.value)
        self.anchor_combo.currentIndexChanged.connect(lambda _i: self._recompute_preview())
        anc_row.addWidget(anc_lbl)
        anc_row.addWidget(self.anchor_combo, stretch=1)
        ol.addLayout(anc_row)

        pad_row = QHBoxLayout()
        pad_lbl = QLabel("Fit padding:")
        pad_lbl.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.pad_combo = QComboBox()
        self.pad_combo.setStyleSheet(combo_style)
        self.pad_combo.addItem("Transparent (0,0,0,0)", (0, 0, 0, 0))
        self.pad_combo.addItem("Opaque White", (255, 255, 255, 255))
        self.pad_combo.addItem("Opaque Black", (0, 0, 0, 255))
        self.pad_combo.currentIndexChanged.connect(lambda _i: self._recompute_preview())
        pad_row.addWidget(pad_lbl)
        pad_row.addWidget(self.pad_combo, stretch=1)
        ol.addLayout(pad_row)

        res_row = QHBoxLayout()
        res_lbl = QLabel("Resampling:")
        res_lbl.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.resampling_combo = QComboBox()
        self.resampling_combo.setStyleSheet(combo_style)
        for label, val in (
            ("Lanczos (High quality)", ResamplingMethod.LANCZOS),
            ("Bicubic (Smooth)", ResamplingMethod.BICUBIC),
            ("Bilinear (Fast)", ResamplingMethod.BILINEAR),
            ("Nearest (Pixel-exact)", ResamplingMethod.NEAREST),
            ("Box (Area)", ResamplingMethod.BOX),
        ):
            self.resampling_combo.addItem(label, val.value)
        self.resampling_combo.currentIndexChanged.connect(lambda _i: self._recompute_preview())
        res_row.addWidget(res_lbl)
        res_row.addWidget(self.resampling_combo, stretch=1)
        ol.addLayout(res_row)
        rc.addWidget(opt_card)

        # 4. Output & Replace Actions card
        act_card = self._make_card("resizerActBox")
        al = QVBoxLayout(act_card)
        al.setContentsMargins(10, 8, 10, 8)
        al.setSpacing(6)

        act_hdr = QLabel("EXPORT OR APPLY TO COMPOSITION")
        act_hdr.setStyleSheet("color: #9ca3af; font-size: 10px; font-weight: 700;")
        al.addWidget(act_hdr)

        self.save_png_btn = QPushButton("Save Resized PNG…")
        self.save_png_btn.clicked.connect(self.save_resized_requested.emit)
        al.addWidget(self.save_png_btn)

        self.replace_seg_btn = QPushButton("Replace Selected Segment")
        self.replace_seg_btn.setStyleSheet(
            "QPushButton { background: #1d4ed8; color: #ffffff; border-color: #3b82f6; }"
            "QPushButton:hover:enabled { background: #1e40af; }"
            "QPushButton:disabled { background: #212329; color: #636875; border-color: #2b2e36; }"
        )
        self.replace_seg_btn.clicked.connect(self._on_replace_clicked)
        al.addWidget(self.replace_seg_btn)

        self.return_after_replace_check = QCheckBox("Switch to Segments tab after replace")
        self.return_after_replace_check.setChecked(True)
        self.return_after_replace_check.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        al.addWidget(self.return_after_replace_check)

        note = QLabel(
            "Replacing preserves exact coordinates, shape, clipping mask, orientation, and layer "
            "z-order (undoable with Ctrl+Z)."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #7c8596; font-size: 10px;")
        al.addWidget(note)
        rc.addWidget(act_card)

        rc.addStretch(1)
        root.addWidget(right_frame)

        self._update_controls_state()

    @staticmethod
    def _make_card(obj_name: str) -> QFrame:
        box = QFrame()
        box.setObjectName(obj_name)
        box.setStyleSheet(
            f"QFrame#{obj_name} {{ background: #202228; border: 1px solid #30343e; "
            f"border-radius: 6px; }}"
        )
        return box

    # --- Public state properties & programmatic API ---

    @property
    def source_raster(self) -> CanonicalRaster | None:
        return self._source_raster

    @property
    def source_path(self) -> Path | None:
        return self._source_path

    @property
    def last_result(self) -> ResizeResult | None:
        return self._last_result

    @property
    def folder_path(self) -> Path | None:
        return self._folder_path

    @property
    def folder_matches(self) -> list[FolderImageMatch]:
        return list(self._folder_matches)

    @property
    def pad_rgba(self) -> tuple[int, int, int, int]:
        val = self.pad_combo.currentData()
        if isinstance(val, tuple) and len(val) == 4:
            return val
        return (0, 0, 0, 0)

    def set_folder_images(
        self,
        folder: Path | str,
        image_paths: list[Path],
    ) -> list[FolderImageMatch]:
        """Populate the Folder Browser drawer and auto-match filenames against project segments."""
        self._folder_path = Path(folder)
        self._folder_image_paths = list(image_paths)
        self.folder_path_label.setText(self._folder_path.name or str(self._folder_path))
        self.folder_path_label.setToolTip(str(self._folder_path))
        self.folder_panel.setVisible(True)
        self._rebuild_folder_match_list()
        return list(self._folder_matches)

    def clear_folder(self) -> None:
        """Close the Folder Browser drawer and return to single-image mode."""
        self._folder_path = None
        self._folder_image_paths = []
        self._folder_matches = []
        self._syncing_folder_list = True
        try:
            self.folder_list.clear()
        finally:
            self._syncing_folder_list = False
        self.batch_replace_card.setVisible(False)
        self.folder_panel.setVisible(False)

    def select_target_segment(self, seg_id: str) -> bool:
        """Programmatically select a project segment in the target dropdown and sync W×H."""
        idx = self.segment_combo.findData(seg_id)
        if idx < 0:
            return False
        self._syncing = True
        try:
            self.segment_combo.setCurrentIndex(idx)
            self._target_seg_id = seg_id
            seg = self._get_target_segment()
            if seg is not None and self.auto_match_check.isChecked():
                self.width_spin.setValue(seg.export_rect.w)
                self.height_spin.setValue(seg.export_rect.h)
        finally:
            self._syncing = False
        self._recompute_preview()
        return True

    def checked_batch_matches(self) -> list[tuple[str, Path]]:
        """Return ``(segment_id, image_path)`` pairs for all checked matched folder items."""
        pairs: list[tuple[str, Path]] = []
        for i in range(self.folder_list.count()):
            item = self.folder_list.item(i)
            seg_id = item.data(Qt.ItemDataRole.UserRole + 1)
            path_str = item.data(Qt.ItemDataRole.UserRole)
            if (
                seg_id
                and path_str
                and (item.flags() & Qt.ItemFlag.ItemIsUserCheckable)
                and item.checkState() == Qt.CheckState.Checked
            ):
                pairs.append((str(seg_id), Path(str(path_str))))
        return pairs

    def _rebuild_folder_match_list(self) -> None:
        if self._folder_path is None:
            return
        # Preserve unchecked state across segment re-syncs
        prev_unchecked: set[str] = set()
        for i in range(self.folder_list.count()):
            item = self.folder_list.item(i)
            p_str = str(item.data(Qt.ItemDataRole.UserRole) or "")
            if (
                p_str
                and (item.flags() & Qt.ItemFlag.ItemIsUserCheckable)
                and item.checkState() == Qt.CheckState.Unchecked
            ):
                prev_unchecked.add(p_str)

        self._folder_matches = match_image_files_to_segments(
            self._folder_image_paths, self._segments
        )
        seg_map = {s.id: s for s in self._segments}

        self._syncing_folder_list = True
        try:
            self.folder_list.clear()
            matched_count = 0
            for m in self._folder_matches:
                item = QListWidgetItem(self.folder_list)
                item.setData(Qt.ItemDataRole.UserRole, str(m.path))
                item.setData(Qt.ItemDataRole.UserRole + 1, m.matched_segment_id or "")
                item.setToolTip(str(m.path))

                if m.matched_segment_id is not None and m.matched_segment_id in seg_map:
                    matched_count += 1
                    seg = seg_map[m.matched_segment_id]
                    er = seg.export_rect
                    item.setText(f"{m.filename}\n  → {seg.id} · {seg.name} ({er.w}×{er.h})")
                    item.setForeground(QColor("#a7f3d0"))
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    checked = str(m.path) not in prev_unchecked
                    item.setCheckState(
                        Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
                    )
                elif m.match_reason == "duplicate":
                    item.setText(f"{m.filename}\n  ⚠ Duplicate match ({m.matched_segment_name})")
                    item.setForeground(QColor("#fcd34d"))
                elif m.match_reason == "ambiguous":
                    item.setText(f"{m.filename}\n  ⚠ Ambiguous segment name")
                    item.setForeground(QColor("#fcd34d"))
                else:
                    item.setText(f"{m.filename}\n  No matching segment")
                    item.setForeground(QColor("#9ca3af"))
                self.folder_list.addItem(item)
        finally:
            self._syncing_folder_list = False

        total = len(self._folder_matches)
        unmatched = total - matched_count
        self.folder_count_badge.setText(str(total))
        if matched_count > 0:
            self.folder_match_summary.setText(f"{matched_count} matched · {unmatched} unmatched")
            self.folder_match_summary.setStyleSheet(
                "background: #112e26; color: #6ee7b7; border: 1px solid #1e5c4a; "
                "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: 600;"
            )
            self.batch_info_label.setText(
                f"{matched_count} image(s) match project segments by ID or name. "
                "Each image resizes to its own segment's W×H using your current "
                "Aspect-Ratio & Resampling settings."
            )
            self.batch_replace_card.setVisible(True)
        else:
            self.folder_match_summary.setText(
                f"0 matched · {total} image(s)" if total else "No image files found"
            )
            self.folder_match_summary.setStyleSheet(
                "background: #242730; color: #9ca3af; border: 1px solid #383c47; "
                "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: 600;"
            )
            self.batch_replace_card.setVisible(False)
        self._update_batch_button_state()

    def _update_batch_button_state(self) -> None:
        checked = self.checked_batch_matches()
        n = len(checked)
        self.batch_replace_btn.setEnabled(n > 0)
        if n == 1:
            self.batch_replace_btn.setText("Batch Replace 1 Matched Segment")
        elif n > 1:
            self.batch_replace_btn.setText(f"Batch Replace {n} Matched Segments")
        else:
            self.batch_replace_btn.setText("Batch Replace Matched Segments")

    def _set_all_matched_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self._syncing_folder_list = True
        try:
            for i in range(self.folder_list.count()):
                item = self.folder_list.item(i)
                if item.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                    item.setCheckState(state)
        finally:
            self._syncing_folder_list = False
        self._update_batch_button_state()

    def _on_folder_item_selected(
        self,
        current: QListWidgetItem | None,
        _previous: QListWidgetItem | None,
    ) -> None:
        if self._syncing_folder_list or current is None:
            return
        path_str = str(current.data(Qt.ItemDataRole.UserRole) or "")
        seg_id = str(current.data(Qt.ItemDataRole.UserRole + 1) or "")
        if seg_id:
            self.select_target_segment(seg_id)
        if path_str:
            self.folder_image_selected.emit(path_str)

    def _on_folder_item_checked_changed(self, _item: QListWidgetItem) -> None:
        if self._syncing_folder_list:
            return
        self._update_batch_button_state()

    def _on_batch_replace_clicked(self) -> None:
        pairs = self.checked_batch_matches()
        if pairs:
            self.batch_replace_requested.emit(pairs)

    @property
    def target_segment_id(self) -> str | None:
        if self._target_seg_id == FOG_BG_TARGET_ID:
            return None
        return self._target_seg_id

    @property
    def is_fog_bg_target(self) -> bool:
        return self._target_seg_id == FOG_BG_TARGET_ID and self._canvas_size is not None

    @property
    def pending_fog_export_id(self) -> str | None:
        return self._pending_fog_export_id

    def sync_fog_context(
        self,
        *,
        canvas_size: tuple[int, int] | None,
        base_raster: np.ndarray | None,
        protection_mask: np.ndarray | None,
        blend_enabled: bool = False,
        blend_radius_px: int = 0,
    ) -> None:
        """Supply base canvas & active/export protection mask for Fog Background resizing."""
        self._canvas_size = canvas_size
        self._fog_base_raster = base_raster
        self._fog_protection_mask = protection_mask
        self._fog_blend_enabled = bool(blend_enabled)
        self._fog_blend_radius_px = int(blend_radius_px)
        if self.is_fog_bg_target and canvas_size is not None and self.auto_match_check.isChecked():
            self._syncing = True
            try:
                self.width_spin.setValue(canvas_size[0])
                self.height_spin.setValue(canvas_size[1])
            finally:
                self._syncing = False
        self._recompute_preview()

    def set_target_fog_background(self, *, export_id: str | None = None) -> bool:
        """Switch target mode to Full Canvas — Fog Background and snap to exact canvas W×H."""
        if self._canvas_size is None:
            return False
        self._pending_fog_export_id = export_id
        self._target_seg_id = FOG_BG_TARGET_ID
        self._syncing = True
        try:
            idx = self.segment_combo.findData(FOG_BG_TARGET_ID)
            if idx >= 0:
                self.segment_combo.setCurrentIndex(idx)
            self.width_spin.setValue(self._canvas_size[0])
            self.height_spin.setValue(self._canvas_size[1])
        finally:
            self._syncing = False
        self._recompute_preview()
        return True

    @property
    def fit_mode(self) -> ResizeFitMode:
        return self._fit_mode

    @property
    def resampling_method(self) -> ResamplingMethod:
        return ResamplingMethod(str(self.resampling_combo.currentData() or "lanczos"))

    @property
    def crop_anchor(self) -> CropAnchor:
        return CropAnchor(str(self.anchor_combo.currentData() or "center"))

    def set_source_image(self, raster: CanonicalRaster, path: Path | str) -> None:
        """Load decoded external canonical RGBA8 image into the resizer."""
        self._source_raster = raster
        self._source_path = Path(path)
        ratio = raster.width / max(1.0, float(raster.height))
        icc_tag = " · ICC" if raster.icc_profile else ""
        self.source_info_label.setText(
            f"<b>{self._source_path.name}</b><br>"
            f"Original: {raster.width}×{raster.height} px (AR {ratio:.2f}:1){icc_tag}"
        )
        # If no target is synced, default target dimensions to source size
        has_target = self.is_fog_bg_target or (self._get_target_segment() is not None)
        if not has_target or not self.auto_match_check.isChecked():
            self._syncing = True
            try:
                self.width_spin.setValue(min(MAX_RESIZE_DIM, raster.width))
                self.height_spin.setValue(min(MAX_RESIZE_DIM, raster.height))
            finally:
                self._syncing = False
        self._recompute_preview()

    def sync_segments(
        self,
        segments: list[SegmentRecord],
        selected_id: str | None,
        masks: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Synchronize available segments + Full Canvas Fog Background target."""
        self._segments = list(segments)
        self._masks = dict(masks) if masks is not None else {}
        was_fog_bg = self._target_seg_id == FOG_BG_TARGET_ID

        self._syncing = True
        try:
            self.segment_combo.clear()
            self.segment_combo.addItem("— Manual dimensions (standalone) —", "")
            sel_idx = 0
            if self._canvas_size is not None:
                cw, ch = self._canvas_size
                self.segment_combo.addItem(
                    f"Full Canvas · Fog Background ({cw}×{ch})",
                    FOG_BG_TARGET_ID,
                )
                if was_fog_bg:
                    sel_idx = 1

            for seg in self._segments:
                er = seg.export_rect
                kind_s = seg.kind.value if isinstance(seg.kind, SegmentKind) else str(seg.kind)
                label = f"{seg.id} · {seg.name} ({er.w}×{er.h} · {kind_s})"
                self.segment_combo.addItem(label, seg.id)
                if not was_fog_bg and selected_id and seg.id == selected_id:
                    sel_idx = self.segment_combo.count() - 1

            self.segment_combo.setCurrentIndex(sel_idx)
            chosen_data = str(self.segment_combo.currentData() or "")
            self._target_seg_id = chosen_data or None

            if self.is_fog_bg_target and self._canvas_size is not None:
                if self.auto_match_check.isChecked():
                    self.width_spin.setValue(self._canvas_size[0])
                    self.height_spin.setValue(self._canvas_size[1])
            else:
                seg = self._get_target_segment()
                if seg is not None and self.auto_match_check.isChecked():
                    self.width_spin.setValue(seg.export_rect.w)
                    self.height_spin.setValue(seg.export_rect.h)
        finally:
            self._syncing = False

        if self._folder_path is not None:
            self._rebuild_folder_match_list()
        self._recompute_preview()

    def set_fit_mode(self, mode: ResizeFitMode | str) -> None:
        m = ResizeFitMode(mode)
        self._fit_mode = m
        self.mode_fit_btn.setChecked(m == ResizeFitMode.FIT)
        self.mode_fill_btn.setChecked(m == ResizeFitMode.FILL)
        self.mode_stretch_btn.setChecked(m == ResizeFitMode.STRETCH)
        self._update_controls_state()
        self._recompute_preview()

    def set_resampling_method(self, method: ResamplingMethod | str) -> None:
        val = ResamplingMethod(method).value
        idx = self.resampling_combo.findData(val)
        if idx >= 0:
            self.resampling_combo.setCurrentIndex(idx)

    def set_crop_anchor(self, anchor: CropAnchor | str) -> None:
        val = CropAnchor(anchor).value
        idx = self.anchor_combo.findData(val)
        if idx >= 0:
            self.anchor_combo.setCurrentIndex(idx)

    def match_target_segment_dimensions(self) -> bool:
        """Snap target width & height to the exact selected segment or full canvas (Fog BG)."""
        if self.is_fog_bg_target and self._canvas_size is not None:
            self._syncing = True
            try:
                self.width_spin.setValue(self._canvas_size[0])
                self.height_spin.setValue(self._canvas_size[1])
            finally:
                self._syncing = False
            self._recompute_preview()
            return True
        seg = self._get_target_segment()
        if seg is None:
            return False
        self._syncing = True
        try:
            self.width_spin.setValue(seg.export_rect.w)
            self.height_spin.setValue(seg.export_rect.h)
        finally:
            self._syncing = False
        self._recompute_preview()
        return True

    def _get_target_segment(self) -> SegmentRecord | None:
        if not self._target_seg_id or self._target_seg_id == FOG_BG_TARGET_ID:
            return None
        for seg in self._segments:
            if seg.id == self._target_seg_id:
                return seg
        return None

    # --- Internal callbacks ---

    def _on_compare_toggled(self, side_by_side: bool) -> None:
        self.view_resized_btn.setChecked(not side_by_side)
        self.view_compare_btn.setChecked(side_by_side)
        self.preview_canvas.set_side_by_side(side_by_side)

    def _on_segment_combo_changed(self, _index: int) -> None:
        if self._syncing:
            return
        seg_id = str(self.segment_combo.currentData() or "")
        self._target_seg_id = seg_id or None
        if self._target_seg_id and self._target_seg_id != FOG_BG_TARGET_ID:
            self.segment_choice_changed.emit(self._target_seg_id)
        if self._target_seg_id and self.auto_match_check.isChecked():
            self.match_target_segment_dimensions()
            return
        self._recompute_preview()

    def _on_auto_match_toggled(self, checked: bool) -> None:
        if checked and not self._syncing:
            self.match_target_segment_dimensions()

    def _on_width_changed(self, val: int) -> None:
        if self._syncing:
            return
        if self.lock_aspect_check.isChecked() and self._source_raster is not None:
            ratio = self._source_raster.height / max(1.0, float(self._source_raster.width))
            new_h = max(1, min(MAX_RESIZE_DIM, int(round(val * ratio))))
            self._syncing = True
            try:
                self.height_spin.setValue(new_h)
            finally:
                self._syncing = False
        self._recompute_preview()

    def _on_height_changed(self, val: int) -> None:
        if self._syncing:
            return
        if self.lock_aspect_check.isChecked() and self._source_raster is not None:
            ratio = self._source_raster.width / max(1.0, float(self._source_raster.height))
            new_w = max(1, min(MAX_RESIZE_DIM, int(round(val * ratio))))
            self._syncing = True
            try:
                self.width_spin.setValue(new_w)
            finally:
                self._syncing = False
        self._recompute_preview()

    def _on_replace_clicked(self) -> None:
        if self.is_fog_bg_target:
            assert self._canvas_size is not None
            if self._last_result is None:
                self.resize_error.emit(
                    ComixError(
                        ErrorCode.E_CORRUPT_FILE,
                        "Import an external background image before applying.",
                    )
                )
                return
            cw, ch = self._canvas_size
            if (self._last_result.target_width, self._last_result.target_height) != (cw, ch):
                self.resize_error.emit(
                    ComixError(
                        ErrorCode.E_SIZE_MISMATCH,
                        f"Resized background is {self._last_result.target_width}×"
                        f"{self._last_result.target_height} px; original canvas expects "
                        f"{cw}×{ch} px. Click 'Match canvas size' first.",
                    )
                )
                return
            self.apply_fog_bg_requested.emit(self._pending_fog_export_id)
            return

        seg = self._get_target_segment()
        if seg is None:
            self.resize_error.emit(
                ComixError(
                    ErrorCode.E_UNKNOWN_ID,
                    "Select a segment (or Full Canvas Fog Background) before applying.",
                )
            )
            return
        if self._last_result is None:
            self.resize_error.emit(
                ComixError(
                    ErrorCode.E_CORRUPT_FILE,
                    "Import an external image before replacing the segment.",
                )
            )
            return
        er = seg.export_rect
        if (self._last_result.target_width, self._last_result.target_height) != (er.w, er.h):
            self.resize_error.emit(
                ComixError(
                    ErrorCode.E_SIZE_MISMATCH,
                    f"Resized image is {self._last_result.target_width}×"
                    f"{self._last_result.target_height} px; segment {seg.id} expects "
                    f"{er.w}×{er.h} px. Click 'Match selected segment' first.",
                )
            )
            return
        self.replace_segment_requested.emit(seg.id)

    def _update_controls_state(self) -> None:
        is_fog_bg = self.is_fog_bg_target
        seg = self._get_target_segment()
        has_src = self._source_raster is not None
        tw = int(self.width_spin.value())
        th = int(self.height_spin.value())

        self.match_segment_btn.setText(
            "Match canvas size" if is_fog_bg else "Match selected segment"
        )
        self.match_segment_btn.setEnabled(is_fog_bg or seg is not None)
        self.anchor_combo.setEnabled(self._fit_mode != ResizeFitMode.STRETCH)
        self.pad_combo.setEnabled(self._fit_mode == ResizeFitMode.FIT)
        self.save_png_btn.setEnabled(has_src and self._last_result is not None)

        if is_fog_bg:
            self.replace_seg_btn.setText("Apply as Fog Background")
            self.replace_seg_btn.setEnabled(has_src and self._last_result is not None)
            self.mask_preview_check.setText("Preview protected foreground")
            self.mask_preview_check.setEnabled(
                self._fog_base_raster is not None and self._fog_protection_mask is not None
            )
            self.return_after_replace_check.setText("Switch to Fog Mask tab after apply")
        else:
            self.replace_seg_btn.setText("Replace Selected Segment")
            self.replace_seg_btn.setEnabled(
                has_src and self._last_result is not None and seg is not None
            )
            self.mask_preview_check.setText("Preview segment mask")
            self.mask_preview_check.setEnabled(seg is not None and seg.kind != SegmentKind.RECT)
            self.return_after_replace_check.setText("Switch to Segments tab after replace")

        if is_fog_bg and self._canvas_size is not None:
            cw, ch = self._canvas_size
            if (tw, th) == (cw, ch):
                self.match_chip.setText(f"Matches canvas ({cw}×{ch})")
                self.match_chip.setStyleSheet(
                    "background: #112e26; color: #6ee7b7; border: 1px solid #1e5c4a; "
                    "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 600;"
                )
            else:
                self.match_chip.setText(f"≠ canvas ({cw}×{ch})")
                self.match_chip.setStyleSheet(
                    "background: #3a2610; color: #fcd34d; border: 1px solid #92400e; "
                    "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 600;"
                )
        elif seg is None:
            self.match_chip.setText("Standalone")
            self.match_chip.setStyleSheet(
                "background: #242730; color: #9ca3af; border: 1px solid #383c47; "
                "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 600;"
            )
        elif (tw, th) == (seg.export_rect.w, seg.export_rect.h):
            self.match_chip.setText(f"Matches {seg.id}")
            self.match_chip.setStyleSheet(
                "background: #112e26; color: #6ee7b7; border: 1px solid #1e5c4a; "
                "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 600;"
            )
        else:
            self.match_chip.setText(f"≠ {seg.id} ({seg.export_rect.w}×{seg.export_rect.h})")
            self.match_chip.setStyleSheet(
                "background: #3a2610; color: #fcd34d; border: 1px solid #92400e; "
                "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 600;"
            )

    def _recompute_preview(self) -> None:
        if self._source_raster is None:
            self._last_result = None
            self.preview_canvas.set_images(None, None)
            self.summary_badge.setText("No external image imported")
            self._update_controls_state()
            return

        tw = int(self.width_spin.value())
        th = int(self.height_spin.value())
        pad_rgba = self.pad_combo.currentData() or (0, 0, 0, 0)
        try:
            res = resize_rgba8(
                self._source_raster.data,
                tw,
                th,
                fit_mode=self._fit_mode,
                resampling=self.resampling_method,
                anchor=self.crop_anchor,
                pad_rgba=pad_rgba,
            )
        except ComixError as err:
            self._last_result = None
            self.resize_error.emit(err)
            self._update_controls_state()
            return

        self._last_result = res
        disp = res.raster
        resized_caption = f"Resized ({res.target_width}×{res.target_height} px)"
        if (
            self.is_fog_bg_target
            and self.mask_preview_check.isChecked()
            and self._fog_base_raster is not None
            and self._fog_protection_mask is not None
            and (res.target_width, res.target_height) == (
                self._fog_base_raster.shape[1],
                self._fog_base_raster.shape[0],
            )
        ):
            disp = reconstruct_with_fog_protection(
                self._fog_base_raster,
                res.raster,
                self._fog_protection_mask,
                blend_enabled=self._fog_blend_enabled,
                blend_radius_px=self._fog_blend_radius_px,
            )
            resized_caption = (
                f"Reconstructed Preview ({res.target_width}×{res.target_height} px · FG preserved)"
            )
        else:
            seg = self._get_target_segment()
            if seg is not None and self.mask_preview_check.isChecked():
                disp = _apply_mask_preview_overlay(disp, seg, self._masks.get(seg.id))

        mode_names = {
            ResizeFitMode.FIT: "Fit",
            ResizeFitMode.FILL: "Fill/Crop",
            ResizeFitMode.STRETCH: "Stretch",
        }
        res_name = self.resampling_method.value.capitalize()
        self.summary_badge.setText(
            f"Original: {res.source_width}×{res.source_height} px  →  "
            f"Target: {res.target_width}×{res.target_height} px "
            f"({mode_names[res.fit_mode]} · {res_name})"
        )
        self.preview_canvas.set_images(
            self._source_raster.data,
            disp,
            orig_label=f"Original ({res.source_width}×{res.source_height} px)",
            resized_label=resized_caption,
            nearest_display=(self.resampling_method == ResamplingMethod.NEAREST),
        )
        self._update_controls_state()
