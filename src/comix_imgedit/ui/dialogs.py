"""Phase 2 modal dialogs: Batch Import Summary and Reconstruction Coverage Report."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from comix_imgedit.contracts import BatchImportReport, CoverageReport, ErrorCode

DIALOG_DARK_STYLE = """
QDialog {
    background: #181a1e;
    color: #e5e7eb;
}
QFrame#dialogCard {
    background: #20232a;
    border: 1px solid #30343e;
    border-radius: 7px;
}
QTableWidget {
    background: #15171b;
    color: #e5e7eb;
    border: 1px solid #2e323c;
    border-radius: 6px;
    gridline-color: #262932;
    font-size: 12px;
}
QHeaderView::section {
    background: #22252d;
    color: #9ca3af;
    border: none;
    border-bottom: 1px solid #323641;
    padding: 6px 8px;
    font-size: 11px;
    font-weight: 700;
}
QListWidget {
    background: #15171b;
    color: #e5e7eb;
    border: 1px solid #2e323c;
    border-radius: 6px;
    font-size: 12px;
    padding: 4px;
}
QCheckBox {
    color: #e5e7eb;
    font-size: 12px;
    font-weight: 600;
    spacing: 8px;
}
QPushButton {
    background: #292c34;
    color: #e5e7eb;
    border: 1px solid #383c47;
    border-radius: 5px;
    padding: 7px 14px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton:hover:enabled {
    background: #333742;
    border-color: #484d5c;
}
QPushButton:disabled {
    background: #202228;
    color: #5f6470;
    border-color: #2a2d35;
}
QPushButton#primaryDialogBtn {
    background: #2563eb;
    color: #ffffff;
    border: 1px solid #3b82f6;
}
QPushButton#primaryDialogBtn:hover:enabled {
    background: #1d4ed8;
}
QPushButton#primaryDialogBtn:disabled {
    background: #1e2536;
    color: #5d6b8a;
    border-color: #27324a;
}
"""

_REJECT_ACTION_HINTS: dict[ErrorCode, str] = {
    ErrorCode.E_SIZE_MISMATCH: "Export a fresh piece or restore exact canvas dimensions in Krita.",
    ErrorCode.E_UNKNOWN_ID: "Name file with a valid project segment ID (e.g. s0001.png).",
    ErrorCode.E_PROJECT_MISMATCH: "Use a PNG exported from this project and segment.",
    ErrorCode.E_BIT_DEPTH: "Export as 8-bit RGBA PNG in your image editor.",
    ErrorCode.E_CORRUPT_FILE: "Re-save the PNG and verify file integrity.",
}


def render_coverage_thumbnail(
    report: CoverageReport,
    max_width: int = 380,
    max_height: int = 240,
) -> QPixmap:
    """Render green=covered / red=missing coverage mask preview thumbnail."""
    cw = max(1, int(report.canvas_width))
    ch = max(1, int(report.canvas_height))

    if report.coverage_mask is not None and report.coverage_mask.ndim == 2:
        mask = report.coverage_mask
        mh, mw = mask.shape
        rgb = np.empty((mh, mw, 4), dtype=np.uint8)
        cov = mask > 0
        # Muted rich green for covered, crisp coral-red for missing holes
        rgb[cov] = (34, 197, 94, 255)
        rgb[~cov] = (239, 68, 68, 255)
        # Subtle 32-px reference grid for spatial clarity
        rgb[::32, :, :3] = (rgb[::32, :, :3].astype(np.uint16) * 7 // 8).astype(np.uint8)
        rgb[:, ::32, :3] = (rgb[:, ::32, :3].astype(np.uint16) * 7 // 8).astype(np.uint8)
    else:
        th = min(ch, 240)
        tw = max(1, int(round(th * (cw / ch))))
        rgb = np.empty((th, tw, 4), dtype=np.uint8)
        if report.is_complete:
            rgb[...] = (34, 197, 94, 255)
        elif report.covered_pixels == 0:
            rgb[...] = (239, 68, 68, 255)
        else:
            split_x = int(round(tw * (report.covered_pixels / max(1, report.total_pixels))))
            rgb[:, :split_x] = (34, 197, 94, 255)
            rgb[:, split_x:] = (239, 68, 68, 255)

    contig = np.ascontiguousarray(rgb, dtype=np.uint8)
    ih, iw = contig.shape[:2]
    qimg = QImage(contig.data, iw, ih, int(contig.strides[0]), QImage.Format.Format_RGBA8888)
    raw_pm = QPixmap.fromImage(qimg.copy())

    card = QPixmap(max_width, max_height)
    card.fill(QColor("#14161a"))
    painter = QPainter(card)
    scaled = raw_pm.scaled(
        max_width - 16,
        max_height - 16,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.FastTransformation,
    )
    ox = (max_width - scaled.width()) // 2
    oy = (max_height - scaled.height()) // 2
    painter.drawPixmap(ox, oy, scaled)
    painter.setPen(QColor("#3b404d"))
    painter.drawRect(ox - 1, oy - 1, scaled.width() + 1, scaled.height() + 1)
    painter.end()
    return card


class BatchSummaryDialog(QDialog):
    """Modal summary displaying Matched, Unchanged, Unmatched, and Rejected batch files."""

    def __init__(
        self,
        report: BatchImportReport,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.report = report
        self.setWindowTitle("Batch Import Summary")
        self.resize(760, 480)
        self.setStyleSheet(DIALOG_DARK_STYLE)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("Batch Folder Import Summary")
        title.setStyleSheet("color: #f3f4f6; font-size: 16px; font-weight: 700;")
        root.addWidget(title)

        # Summary pills row
        pills_row = QHBoxLayout()
        pills_row.setSpacing(8)

        self.matched_count_label = self._make_stat_pill(
            f"Matched: {len(report.matched)}",
            "#112e26",
            "#6ee7b7",
            "#1e5c4a",
        )
        self.unchanged_count_label = self._make_stat_pill(
            f"Unchanged: {len(report.unchanged)}",
            "#1e2532",
            "#93c5fd",
            "#2e4366",
        )
        self.unmatched_count_label = self._make_stat_pill(
            f"Unmatched: {len(report.unmatched)}",
            "#332310",
            "#fcd34d",
            "#66481d",
        )
        self.rejected_count_label = self._make_stat_pill(
            f"Rejected: {len(report.rejected)}",
            "#361417",
            "#fca5a5",
            "#73242b",
        )

        for pill in (
            self.matched_count_label,
            self.unchanged_count_label,
            self.unmatched_count_label,
            self.rejected_count_label,
        ):
            pills_row.addWidget(pill)
        pills_row.addStretch(1)
        root.addLayout(pills_row)

        # Detailed table
        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(
            ["Category", "Filename", "Error Code", "Details & Action"]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)

        rows: list[tuple[str, str, str, str, str]] = []
        for fname in report.matched:
            rows.append(
                ("Matched", fname, "—", "Validated and applied to project canvas.", "#6ee7b7")
            )
        for fname in report.unchanged:
            rows.append(
                ("Unchanged", fname, "—", "Pixel-identical to existing piece; skipped.", "#93c5fd")
            )
        for fname in report.unmatched:
            rows.append(
                (
                    "Unmatched",
                    fname,
                    "—",
                    "Ignored: filename stem contains no unique segment ID (e.g. s0001).",
                    "#fcd34d",
                )
            )
        for fname, (code, msg) in sorted(report.rejected.items()):
            err_code = ErrorCode(code)
            hint = _REJECT_ACTION_HINTS.get(err_code, "")
            detail = f"{msg} {hint}".strip() if hint not in msg else msg
            rows.append(("Rejected", fname, err_code.value, detail, "#fca5a5"))

        self.table.setRowCount(len(rows))
        for r_idx, (cat, fname, code_txt, detail_txt, fg_hex) in enumerate(rows):
            cat_item = QTableWidgetItem(cat)
            cat_item.setForeground(QColor(fg_hex))
            file_item = QTableWidgetItem(fname)
            code_item = QTableWidgetItem(code_txt)
            if code_txt != "—":
                code_item.setForeground(QColor("#fca5a5"))
            detail_item = QTableWidgetItem(detail_txt)

            self.table.setItem(r_idx, 0, cat_item)
            self.table.setItem(r_idx, 1, file_item)
            self.table.setItem(r_idx, 2, code_item)
            self.table.setItem(r_idx, 3, detail_item)

        root.addWidget(self.table, stretch=1)

        footer = QHBoxLayout()
        note = QLabel("Rejected and unmatched files were never applied to the canvas.")
        note.setStyleSheet("color: #9ca3af; font-size: 11px;")
        footer.addWidget(note)
        footer.addStretch(1)

        self.close_btn = QPushButton("Close")
        self.close_btn.setObjectName("primaryDialogBtn")
        self.close_btn.clicked.connect(self.accept)
        footer.addWidget(self.close_btn)
        root.addLayout(footer)

    @staticmethod
    def _make_stat_pill(text: str, bg: str, fg: str, border: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(
            f"background: {bg}; color: {fg}; border: 1px solid {border}; "
            "border-radius: 5px; padding: 4px 10px; font-size: 12px; font-weight: 700;"
        )
        return lbl


class ReconstructionDialog(QDialog):
    """Modal coverage report & rebuild export dialog for manifest/piece reconstruction."""

    export_requested = Signal(bool)

    def __init__(
        self,
        report: CoverageReport,
        *,
        export_callback: Callable[[bool], Path | bool | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.report = report
        self._export_callback = export_callback
        self.exported: bool = False

        self.setWindowTitle("Canvas Reconstruction & Coverage Report")
        self.resize(780, 500)
        self.setStyleSheet(DIALOG_DARK_STYLE)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # Header banner
        header_row = QHBoxLayout()
        title = QLabel("Canvas Reconstruction Coverage Report")
        title.setStyleSheet("color: #f3f4f6; font-size: 16px; font-weight: 700;")
        header_row.addWidget(title)
        header_row.addStretch(1)

        self.status_badge = QLabel()
        if report.is_complete:
            self.status_badge.setText("COMPLETE · 100% COVERED")
            self.status_badge.setStyleSheet(
                "background: #112e26; color: #6ee7b7; border: 1px solid #1e5c4a; "
                "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: 700;"
            )
        else:
            self.status_badge.setText("E_INCOMPLETE_COVERAGE")
            self.status_badge.setStyleSheet(
                "background: #451216; color: #fca5a5; border: 1px solid #991b1b; "
                "border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: 700;"
            )
        header_row.addWidget(self.status_badge)
        root.addLayout(header_row)

        # Body: Left coverage preview thumbnail, Right metrics + missing IDs list
        body = QHBoxLayout()
        body.setSpacing(14)

        preview_card = QFrame()
        preview_card.setObjectName("dialogCard")
        preview_col = QVBoxLayout(preview_card)
        preview_col.setContentsMargins(12, 12, 12, 12)
        preview_col.setSpacing(8)

        prev_hdr = QLabel("COVERAGE MASK PREVIEW")
        prev_hdr.setStyleSheet(
            "color: #9ca3af; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;"
        )
        preview_col.addWidget(prev_hdr)

        self.coverage_preview_label = QLabel()
        self.coverage_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.coverage_preview_pixmap = render_coverage_thumbnail(report, 380, 250)
        self.coverage_preview_label.setPixmap(self.coverage_preview_pixmap)
        preview_col.addWidget(self.coverage_preview_label, stretch=1)

        legend_row = QHBoxLayout()
        green_leg = QLabel("■ Covered (255)")
        green_leg.setStyleSheet("color: #4ade80; font-size: 11px; font-weight: 600;")
        red_leg = QLabel("■ Missing / Uncovered (0)")
        red_leg.setStyleSheet("color: #f87171; font-size: 11px; font-weight: 600;")
        legend_row.addWidget(green_leg)
        legend_row.addSpacing(14)
        legend_row.addWidget(red_leg)
        legend_row.addStretch(1)
        preview_col.addLayout(legend_row)

        body.addWidget(preview_card, stretch=5)

        stats_card = QFrame()
        stats_card.setObjectName("dialogCard")
        stats_col = QVBoxLayout(stats_card)
        stats_col.setContentsMargins(12, 12, 12, 12)
        stats_col.setSpacing(10)

        stats_hdr = QLabel("COVERAGE METRICS")
        stats_hdr.setStyleSheet(
            "color: #9ca3af; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;"
        )
        stats_col.addWidget(stats_hdr)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        total = max(1, report.total_pixels)
        cov_pct = (report.covered_pixels / total) * 100.0
        self.canvas_size_label = QLabel(
            f"{report.canvas_width}×{report.canvas_height} px ({report.total_pixels:,} px)"
        )
        self.covered_pixels_label = QLabel(
            f"{report.covered_pixels:,} px ({cov_pct:.2f}%)"
        )
        self.covered_pixels_label.setStyleSheet("color: #6ee7b7; font-weight: 600;")

        self.missing_pixels_label = QLabel(f"{report.missing_pixels:,} px")
        self.missing_pixels_label.setStyleSheet(
            "color: #6ee7b7; font-weight: 600;"
            if report.missing_pixels == 0
            else "color: #fca5a5; font-weight: 700;"
        )

        grid.addWidget(self._key_lbl("Canvas size:"), 0, 0)
        grid.addWidget(self.canvas_size_label, 0, 1)
        grid.addWidget(self._key_lbl("Covered pixels:"), 1, 0)
        grid.addWidget(self.covered_pixels_label, 1, 1)
        grid.addWidget(self._key_lbl("Missing pixels:"), 2, 0)
        grid.addWidget(self.missing_pixels_label, 2, 1)
        stats_col.addLayout(grid)

        miss_hdr = QLabel(f"MISSING SEGMENTS ({len(report.missing_segment_ids)})")
        miss_hdr.setStyleSheet(
            "color: #9ca3af; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;"
        )
        stats_col.addWidget(miss_hdr)

        self.missing_ids_list = QListWidget()
        if report.missing_segment_ids:
            for sid in report.missing_segment_ids:
                px_cnt = report.missing_counts_by_id.get(sid, 0)
                self.missing_ids_list.addItem(f"{sid} — {px_cnt:,} missing px")
        else:
            self.missing_ids_list.addItem("None — all owned pixels are covered.")
        stats_col.addWidget(self.missing_ids_list, stretch=1)

        body.addWidget(stats_card, stretch=4)
        root.addLayout(body, stretch=1)

        # Explicit Allow Incomplete checkbox + action buttons
        self.allow_incomplete_checkbox = QCheckBox(
            "Allow incomplete (fill missing pixels with transparent RGBA 0, 0, 0, 0)"
        )
        self.allow_incomplete_checkbox.setChecked(False)
        self.allow_incomplete_checkbox.toggled.connect(self._sync_export_button)
        root.addWidget(self.allow_incomplete_checkbox)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)

        self.export_btn = QPushButton("Export rebuilt PNG")
        self.export_btn.setObjectName("primaryDialogBtn")
        self.export_btn.clicked.connect(self._on_export_clicked)

        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.export_btn)
        root.addLayout(btn_row)

        self._sync_export_button()

    @property
    def allow_incomplete(self) -> bool:
        return bool(self.allow_incomplete_checkbox.isChecked())

    @property
    def can_export(self) -> bool:
        return bool(self.report.is_complete or self.allow_incomplete_checkbox.isChecked())

    def try_export(self) -> bool:
        """Attempt export; returns False without exporting if incomplete and not allowed."""
        if not self.can_export:
            return False
        allow = self.allow_incomplete
        self.export_requested.emit(allow)
        if self._export_callback is not None:
            res = self._export_callback(allow)
            if res is False or res is None:
                return False
        self.exported = True
        self.accept()
        return True

    def _sync_export_button(self) -> None:
        self.export_btn.setEnabled(self.can_export)

    def _on_export_clicked(self) -> None:
        self.try_export()

    @staticmethod
    def _key_lbl(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("color: #9ca3af; font-size: 12px;")
        return lbl
